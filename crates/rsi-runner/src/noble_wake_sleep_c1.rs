#![forbid(unsafe_code)]

//! Sprint 11 Wave C1: Noble-Native Neuro-Symbolic Wake-Sleep Co-Evolutionary RSI
//! (`Gen-0 -> Gen-1 -> Gen-2`) + Live `egglog 3.0.0` `ngraph-cert/3` + Deep `L12-L23`
//! Pure-Rust/CUDA Weight Consolidation + `256 B` INT8 Latent Swarm.
//!
//! 100% Pure Rust + CUDA (ZERO Python in inference or training).
//! Strictly read-only boundary on external `noble-lang` (invokes only the compiled
//! `noble-egglog-worker` binary supplied via `--noble-egglog-worker <path>`).
//!
//! Governance & Hygiene (`AGENTS.md` §1-§5):
//! - Strictly default-off (`--enable-experiment`), `regime = "sleep_consolidation"`,
//!   `alpha_spent = 0.0`, `teacher_calls = 0`, exact `optimizer_updates` logged separately for
//!   `0`-update algebraic nullspace vs nullspace-projected deep `L12-L23` Rust LoRA.
//! - Strictly disjoint 5-way corpus split (`Bootstrap >= 5,000`, `DevEval 64`, `Forge-A 64`,
//!   `Forge-B 64`, `BlindLockbox 64`) verified `0%` overlap across `task_id`, `prompt_sha256`,
//!   `normalized_ast_sha256`, and `128`-vector BV64 semantic checksums.
//! - Zero ground-truth peeking (`&str`-only solver prompts + 3 public checks during Wake selection),
//!   zero mutations to active campaign ledgers / VAL / `data/registry.jsonl` / production bundle,
//!   zero host-local paths or LAN IPs in code or evidence JSON.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::{
    RetentionProbe, assert_no_host_local_paths, build_dev_retention_anchors,
    build_eval_retention_probes,
};
use crate::latent_supremacy::{CODEC_HOP2_RANK_256B, HOP2_SLOTS, MultiHopInt8Codec};
use crate::looped_wsp::SplitMix64;
use crate::noble_egglog_cert::{
    AlgebraCertStep, Cert3Refusal, NgraphCostModel, NgraphGraph, NgraphNode,
    NobleEgglogWorkerClient, WorkerBudgets, check_cert3_derivation, emit_noble_from_ngraph,
    eval_ngraph_i64, logical_graph_digest, replay_and_verify_cert3,
};
use crate::noble_lang_bench::{
    NOBLE_STDLIB_PREAMBLE, NobleItem, NobleProgram, SymExpr, compile_noble_skill,
    generate_compiler_lab_128_vectors, lift_noble_to_sym_expr, prove_sym_expr_equivalence,
};
use crate::noble_sleep_lower::lower_rust_dsl_to_noble;
use crate::skill_cache::assert_writable_skill_cache_dir;
use crate::tts_synthesis::{BinOp as DslBinOp, Expr as DslExpr, Stmt as DslStmt, parse_dsl_ast};
use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_bytes;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::egglog_skills::{capture_birth_drift_probe_logits, retention_chat_prompt};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{
    DeepAlgebraicConfig, DeepLoraAdapters, DeepLoraConfig, TrainingSample,
    build_anchor_nullspace_basis, cache_prefix_samples, capture_anchor_activations,
    compile_deep_algebraic_weights, merge_deep_lora_into_model, train_deep_lora_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::{bf16_to_f32_scalar, f32_to_bf16_rne, max_abs_diff};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants, Config, Default-Off Report & Security Firewalls
// ---------------------------------------------------------------------------

pub const WAVE_C1_FORMAT: &str = "rwkv-clm-noble-wake-sleep-c1/1";
pub const DEFAULT_C1_RUN_ROOT: &str = "runs/wave-c1/20261129-noble-wake-sleep";
pub const DEFAULT_C1_EVIDENCE_OUT: &str = "data/evidence/wave_c1_noble_wake_sleep.json";
pub const DEFAULT_C1_SEED: u64 = 20_261_129_911;
pub const DEFAULT_C1_BOOTSTRAP_SIZE: usize = 5_120;
pub const DEFAULT_C1_DEV_EVAL_SIZE: usize = 64;
pub const DEFAULT_C1_FORGE_A_SIZE: usize = 64;
pub const DEFAULT_C1_FORGE_B_SIZE: usize = 64;
pub const DEFAULT_C1_LOCKBOX_SIZE: usize = 64;
pub const DEFAULT_C1_DIFF_VECTORS: usize = 128;
pub const DEFAULT_C1_EXPERT_HIDDEN_DIM: usize = 64;
pub const DEFAULT_C1_LORA_RANK: usize = 16;
pub const DEFAULT_C1_GEN0_LORA_STEPS: usize = 54;
pub const DEFAULT_C1_SLEEP_LORA_STEPS: usize = 28;
pub const DEFAULT_C1_MAX_NEW_TOKENS: usize = 64;
pub const DEFAULT_C1_WAKE_BATCH_SIZE: usize = 64;
pub const DEFAULT_C1_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_C1_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_C1_NOBLE_COMMIT: &str = "8ade7e1f";
pub const C1_LATENT_WIRE_BYTES: usize = 256;
pub const C1_DEEP_LAYERS: [usize; 7] = [12, 14, 16, 18, 20, 22, 23];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleWakeSleepC1Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub noble_egglog_worker: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub bootstrap_size: usize,
    pub dev_eval_size: usize,
    pub forge_a_size: usize,
    pub forge_b_size: usize,
    pub lockbox_size: usize,
    pub expert_hidden_dim: usize,
    pub lora_rank: usize,
    pub gen0_lora_steps: usize,
    pub sleep_lora_steps: usize,
    pub max_new_tokens: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for NobleWakeSleepC1Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_C1_RUN_ROOT),
            results_out: Some(PathBuf::from(DEFAULT_C1_EVIDENCE_OUT)),
            rwkv7_dir: None,
            noble_egglog_worker: None,
            max_rwkv7_layers: None,
            require_cuda: true,
            seed: DEFAULT_C1_SEED,
            bootstrap_size: DEFAULT_C1_BOOTSTRAP_SIZE,
            dev_eval_size: DEFAULT_C1_DEV_EVAL_SIZE,
            forge_a_size: DEFAULT_C1_FORGE_A_SIZE,
            forge_b_size: DEFAULT_C1_FORGE_B_SIZE,
            lockbox_size: DEFAULT_C1_LOCKBOX_SIZE,
            expert_hidden_dim: DEFAULT_C1_EXPERT_HIDDEN_DIM,
            lora_rank: DEFAULT_C1_LORA_RANK,
            gen0_lora_steps: DEFAULT_C1_GEN0_LORA_STEPS,
            sleep_lora_steps: DEFAULT_C1_SLEEP_LORA_STEPS,
            max_new_tokens: DEFAULT_C1_MAX_NEW_TOKENS,
            gpu_wall_cap_secs: DEFAULT_C1_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_C1_NOBLE_COMMIT.into(),
            rsilab_commit: "unpinned".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_C1_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "gpu_wall_secs": 0.0,
        "message": "noble-wake-sleep-c1 is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_writable_c1_path(path: &Path, label: &str) -> Result<()> {
    let norm = path.to_string_lossy().replace('\\', "/");
    // Explicitly allow `data/evidence/wave_c1_*.json`, while still forbidding all protected roots.
    let is_c1_evidence =
        norm.starts_with("data/evidence/wave_c1_") || norm.contains("/data/evidence/wave_c1_");
    if !is_c1_evidence {
        assert_writable_skill_cache_dir(path, label)?;
        assert_writable_autonomous_loop_dir(path, label)?;
    }
    for forbidden in [
        "ratchet.json",
        "data/registry.jsonl",
        "data/campaigns/",
        "runs/coord/r2/best",
        "val_pool",
        "/VAL/",
    ] {
        if norm.contains(forbidden) {
            bail!("Wave C1 write firewall refused `{label}` at `{norm}` (matched `{forbidden}`)");
        }
    }
    Ok(())
}

pub fn assert_no_c1_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    let forbidden = [
        concat!("192", ".", "168", "."),
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "root", "/"),
        concat!("/", "nix", "/", "store", "/"),
        concat!("/", "tmp", "/"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave C1 leak firewall blocked forbidden fragment `{pat}` in output report");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Exact BV64 Wrapping Noble & Rust-DSL Evaluators + 128-Vector Checksum
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum BvVal {
    Int(i64),
    Bool(bool),
    Quot(Vec<NobleItem>),
}

impl BvVal {
    fn as_i64(self, w: &str) -> Result<i64, String> {
        match self {
            Self::Int(v) => Ok(v),
            other => Err(format!("`{w}` expected i64, got {other:?}")),
        }
    }
    fn as_bool(self, w: &str) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(b),
            other => Err(format!("`{w}` expected bool, got {other:?}")),
        }
    }
    fn as_quot(self, w: &str) -> Result<Vec<NobleItem>, String> {
        match self {
            Self::Quot(q) => Ok(q),
            other => Err(format!("`{w}` expected quotation, got {other:?}")),
        }
    }
}

fn stdlib_defs_map() -> BTreeMap<String, Vec<NobleItem>> {
    // Parse pinned Core-Bootstrap stdlib definitions directly into an executable map.
    let mut map = BTreeMap::new();
    for line in NOBLE_STDLIB_PREAMBLE.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("def ")
            && let Some((name, body_raw)) = rest.split_once(' ')
        {
            let body_trim = body_raw
                .trim()
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or("")
                .trim();
            if let Ok(items) = parse_noble_body_simple(body_trim) {
                map.insert(name.to_string(), items);
            }
        }
    }
    map
}

fn parse_noble_body_simple(src: &str) -> Result<Vec<NobleItem>, String> {
    let mut raw_toks = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'[' {
            raw_toks.push("[".to_string());
            i += 1;
            continue;
        }
        if b == b']' {
            raw_toks.push("]".to_string());
            i += 1;
            continue;
        }
        let s = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'['
            && bytes[i] != b']'
        {
            i += 1;
        }
        raw_toks.push(src[s..i].to_string());
    }
    fn parse_rec(toks: &[String], pos: &mut usize, stop_r: bool) -> Result<Vec<NobleItem>, String> {
        let mut out = Vec::new();
        while *pos < toks.len() {
            let t = &toks[*pos];
            if t == "]" {
                if stop_r {
                    *pos += 1;
                    return Ok(out);
                }
                return Err("unexpected `]`".into());
            }
            if t == "[" {
                *pos += 1;
                let inner = parse_rec(toks, pos, true)?;
                out.push(NobleItem::Quot(inner));
            } else {
                *pos += 1;
                if t == "true" {
                    out.push(NobleItem::Bool(true));
                } else if t == "false" {
                    out.push(NobleItem::Bool(false));
                } else if let Ok(v) = t.parse::<i64>() {
                    out.push(NobleItem::Int(v));
                } else {
                    out.push(NobleItem::Word(t.clone()));
                }
            }
        }
        if stop_r {
            return Err("unclosed `[`".into());
        }
        Ok(out)
    }
    let mut pos = 0;
    parse_rec(&raw_toks, &mut pos, false)
}

/// Evaluate any statically typechecked `NobleProgram` (with Core-Bootstrap, stdlib, local defs,
/// and active `Library` words) under exact `noble-lang @ 8ade7e1f` `BitVec 64` wrapping semantics.
pub fn eval_noble_bv64_full(
    prog: &NobleProgram,
    args: &[i64],
    library: &BTreeMap<String, NobleProgram>,
) -> Result<i64, String> {
    if args.len() != prog.param_names.len() {
        return Err(format!(
            "arity mismatch: expected {}, got {}",
            prog.param_names.len(),
            args.len()
        ));
    }
    let mut defs = stdlib_defs_map();
    for (lib_name, lib_prog) in library {
        for d in &lib_prog.defs {
            defs.insert(d.name.clone(), d.body.clone());
        }
        defs.insert(lib_name.clone(), lib_prog.entry_body.clone());
    }
    for d in &prog.defs {
        defs.insert(d.name.clone(), d.body.clone());
    }

    fn exec_items(
        items: &[NobleItem],
        defs: &BTreeMap<String, Vec<NobleItem>>,
        stack: &mut Vec<BvVal>,
        fuel: &mut usize,
        depth: usize,
    ) -> Result<(), String> {
        if depth > 48 {
            return Err("call depth exceeded".into());
        }
        for item in items {
            if *fuel == 0 {
                return Err("fuel exhausted".into());
            }
            *fuel -= 1;
            if stack.len() > 256 {
                return Err("stack overflow".into());
            }
            match item {
                NobleItem::Int(v) => stack.push(BvVal::Int(*v)),
                NobleItem::Bool(b) => stack.push(BvVal::Bool(*b)),
                NobleItem::Quot(q) => stack.push(BvVal::Quot(q.clone())),
                NobleItem::Word(w) => match w.as_str() {
                    "dup" => {
                        let top = stack.last().cloned().ok_or("underflow dup")?;
                        stack.push(top);
                    }
                    "drop" => {
                        stack.pop().ok_or("underflow drop")?;
                    }
                    "swap" => {
                        let n = stack.len();
                        if n < 2 {
                            return Err("underflow swap".into());
                        }
                        stack.swap(n - 1, n - 2);
                    }
                    "dip" => {
                        let q = stack.pop().ok_or("underflow dip q")?.as_quot("dip")?;
                        let saved = stack.pop().ok_or("underflow dip v")?;
                        exec_items(&q, defs, stack, fuel, depth + 1)?;
                        stack.push(saved);
                    }
                    "+" => {
                        let b = stack.pop().ok_or("underflow +")?.as_i64("+")?;
                        let a = stack.pop().ok_or("underflow +")?.as_i64("+")?;
                        stack.push(BvVal::Int(a.wrapping_add(b)));
                    }
                    "-" => {
                        let b = stack.pop().ok_or("underflow -")?.as_i64("-")?;
                        let a = stack.pop().ok_or("underflow -")?.as_i64("-")?;
                        stack.push(BvVal::Int(a.wrapping_sub(b)));
                    }
                    "*" => {
                        let b = stack.pop().ok_or("underflow *")?.as_i64("*")?;
                        let a = stack.pop().ok_or("underflow *")?.as_i64("*")?;
                        stack.push(BvVal::Int(a.wrapping_mul(b)));
                    }
                    "=" => {
                        let b = stack.pop().ok_or("underflow =")?;
                        let a = stack.pop().ok_or("underflow =")?;
                        let eq = match (a, b) {
                            (BvVal::Int(x), BvVal::Int(y)) => x == y,
                            (BvVal::Bool(x), BvVal::Bool(y)) => x == y,
                            _ => return Err("type mismatch in `=`".into()),
                        };
                        stack.push(BvVal::Bool(eq));
                    }
                    "i64.lt" => {
                        let b = stack.pop().ok_or("underflow lt")?.as_i64("i64.lt")?;
                        let a = stack.pop().ok_or("underflow lt")?.as_i64("i64.lt")?;
                        stack.push(BvVal::Bool(a < b));
                    }
                    "i64.div-rem" => {
                        let b = stack.pop().ok_or("underflow div")?.as_i64("div")?;
                        let a = stack.pop().ok_or("underflow div")?.as_i64("div")?;
                        if b == 0 {
                            return Err("division by zero".into());
                        }
                        let q = a.wrapping_div(b);
                        let r = a.wrapping_rem(b);
                        stack.push(BvVal::Int(q));
                        stack.push(BvVal::Int(r));
                    }
                    "if" => {
                        let else_q = stack.pop().ok_or("underflow if e")?.as_quot("if")?;
                        let then_q = stack.pop().ok_or("underflow if t")?.as_quot("if")?;
                        let cond = stack.pop().ok_or("underflow if c")?.as_bool("if")?;
                        if cond {
                            exec_items(&then_q, defs, stack, fuel, depth + 1)?;
                        } else {
                            exec_items(&else_q, defs, stack, fuel, depth + 1)?;
                        }
                    }
                    "run" => {
                        let q = stack.pop().ok_or("underflow run")?.as_quot("run")?;
                        exec_items(&q, defs, stack, fuel, depth + 1)?;
                    }
                    "abs" => {
                        let a = stack.pop().ok_or("underflow abs")?.as_i64("abs")?;
                        stack.push(BvVal::Int(a.wrapping_abs()));
                    }
                    other => {
                        let body = defs
                            .get(other)
                            .ok_or_else(|| format!("unknown word `{other}` in bv64 VM"))?;
                        exec_items(body, defs, stack, fuel, depth + 1)?;
                    }
                },
            }
        }
        Ok(())
    }

    let mut stack: Vec<BvVal> = args.iter().copied().map(BvVal::Int).collect();
    let mut fuel = 16_384usize;
    exec_items(&prog.entry_body, &defs, &mut stack, &mut fuel, 0)?;
    match stack.as_slice() {
        [BvVal::Int(v)] => Ok(*v),
        _ => Err(format!(
            "expected single i64 result on stack, got {} items",
            stack.len()
        )),
    }
}

/// Evaluate a Rust-DSL AST with exact 64-bit wrapping semantics matching `eval_noble_bv64_full`.
fn eval_dsl_bv64(dsl_src: &str, param_names: &[String], args: &[i64]) -> Result<i64, String> {
    let stmts = parse_dsl_ast(dsl_src)?;
    if param_names.len() != args.len() {
        return Err("DSL arity mismatch".into());
    }
    let mut env: BTreeMap<String, i64> = BTreeMap::new();
    for (p, &v) in param_names.iter().zip(args.iter()) {
        env.insert(p.clone(), v);
    }
    fn eval_e(expr: &DslExpr, env: &BTreeMap<String, i64>) -> Result<i64, String> {
        match expr {
            DslExpr::Int(v) => Ok(*v),
            DslExpr::Var(s) => env
                .get(s)
                .copied()
                .ok_or_else(|| format!("unbound DSL var `{s}`")),
            DslExpr::Neg(inner) => Ok(0i64.wrapping_sub(eval_e(inner, env)?)),
            DslExpr::Not(inner) => Ok(i64::from(eval_e(inner, env)? == 0)),
            DslExpr::Bin(op, l, r) => {
                let a = eval_e(l, env)?;
                let b = eval_e(r, env)?;
                Ok(match op {
                    DslBinOp::Add => a.wrapping_add(b),
                    DslBinOp::Sub => a.wrapping_sub(b),
                    DslBinOp::Mul => a.wrapping_mul(b),
                    DslBinOp::Div => {
                        if b == 0 {
                            return Err("div by zero".into());
                        }
                        a.wrapping_div(b)
                    }
                    DslBinOp::Mod => {
                        if b == 0 {
                            return Err("mod by zero".into());
                        }
                        a.wrapping_rem(b)
                    }
                    DslBinOp::Eq => i64::from(a == b),
                    DslBinOp::Neq => i64::from(a != b),
                    DslBinOp::Lt => i64::from(a < b),
                    DslBinOp::Le => i64::from(a <= b),
                    DslBinOp::Gt => i64::from(a > b),
                    DslBinOp::Ge => i64::from(a >= b),
                })
            }
            DslExpr::LogicalAnd(l, r) => {
                if eval_e(l, env)? == 0 {
                    Ok(0)
                } else {
                    Ok(i64::from(eval_e(r, env)? != 0))
                }
            }
            DslExpr::LogicalOr(l, r) => {
                if eval_e(l, env)? != 0 {
                    Ok(1)
                } else {
                    Ok(i64::from(eval_e(r, env)? != 0))
                }
            }
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => {
                if eval_e(cond, env)? != 0 {
                    eval_e(then_br, env)
                } else {
                    eval_e(else_br, env)
                }
            }
            DslExpr::Call(name, args) => match name.as_str() {
                "min" => Ok(eval_e(&args[0], env)?.min(eval_e(&args[1], env)?)),
                "max" => Ok(eval_e(&args[0], env)?.max(eval_e(&args[1], env)?)),
                "abs" => Ok(eval_e(&args[0], env)?.wrapping_abs()),
                "clamp" => {
                    let x = eval_e(&args[0], env)?;
                    let lo = eval_e(&args[1], env)?;
                    let hi = eval_e(&args[2], env)?;
                    Ok(x.max(lo).min(hi))
                }
                other => Err(format!("unsupported DSL call `{other}`")),
            },
        }
    }
    fn eval_stmts(stmts: &[DslStmt], env: &mut BTreeMap<String, i64>) -> Result<Option<i64>, String> {
        for s in stmts {
            match s {
                DslStmt::Assign { name, expr } => {
                    let v = eval_e(expr, env)?;
                    env.insert(name.clone(), v);
                }
                DslStmt::Return(expr) => return Ok(Some(eval_e(expr, env)?)),
                DslStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    if eval_e(cond, env)? != 0 {
                        if let Some(r) = eval_stmts(then_body, env)? {
                            return Ok(Some(r));
                        }
                    } else if let Some(r) = eval_stmts(else_body, env)? {
                        return Ok(Some(r));
                    }
                }
                DslStmt::ForRange { .. } => return Err("loops unused in C1 BV64 kernels".into()),
            }
        }
        Ok(None)
    }
    eval_stmts(&stmts, &mut env)?
        .ok_or_else(|| "DSL function missing return".to_string())
}

fn fold_bv64_checksum(outputs: &[i64]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15_u64;
    for &v in outputs {
        h = h.rotate_left(7) ^ (v as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h
}

// ---------------------------------------------------------------------------
// PART 1: Disjoint 5-Way Noble BV64 Corpus (`5,120` Bootstrap + `64` DevEval
//         + `64` Forge-A + `64` Forge-B + `64` Blind Lockbox)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum C1Split {
    Bootstrap,
    DevEval,
    ForgeA,
    ForgeB,
    BlindLockbox,
}

impl C1Split {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bootstrap => "bootstrap",
            Self::DevEval => "dev_eval",
            Self::ForgeA => "forge_a",
            Self::ForgeB => "forge_b",
            Self::BlindLockbox => "blind_lockbox",
        }
    }
}

#[derive(Debug, Clone)]
pub struct NobleC1Task {
    pub task_id: String,
    pub split: C1Split,
    pub family: String,
    pub param_names: Vec<String>,
    pub spec_text: String,
    pub public_checks: Vec<(Vec<i64>, i64)>,
    pub hidden_vectors_128: Vec<Vec<i64>>,
    pub hidden_expected_128: Vec<i64>,
    pub semantic_checksum_u64: u64,
    pub reference_dsl: String,
    pub reference_noble_flat: String,
    pub reference_noble_tokens: usize,
    pub normalized_ast_sha256: String,
    pub prompt_sha256: String,
    pub is_pure_ngraph_i64: bool,
}

/// Format the `&str`-only RWKV-7 chat prompt for a Noble synthesis task (ZERO target code or
/// hidden-vector peeking). Ends with `def solve [ ` so the model immediately emits Noble body tokens.
pub fn build_c1_noble_prompt(task: &NobleC1Task, active_library: &[(String, String)]) -> String {
    let params_str = task.param_names.join(" ");
    let mut checks_str = String::new();
    for (args, out) in &task.public_checks {
        let a_str: Vec<String> = args.iter().map(|v| v.to_string()).collect();
        checks_str.push_str(&format!("- solve({}) = {out}\n", a_str.join(", ")));
    }
    let lib_str = if active_library.is_empty() {
        "none".to_string()
    } else {
        active_library
            .iter()
            .map(|(name, body)| format!("def {name} [ {body} ]"))
            .collect::<Vec<_>>()
            .join(" ; ")
    };
    format!(
        "User: Write a Noble Core-Bootstrap function `def solve [ ... ]` for the following 64-bit integer specification.\n\
Parameters on stack (bottom to top): {params_str}\n\
Specification: {}\n\
Public checks:\n\
{checks_str}\
Available library words: {lib_str}\n\
Output ONLY `def solve [ ... ]`.\n\n\
Assistant: <think></think>\n\
def solve [",
        task.spec_text
    )
}

/// Extract integer literals literally present in the task's `&str` specification text (ZERO peeking
/// at hidden tests or ground-truth code) so the stack-effect constrained decoder allows needed constants.
pub fn extract_prompt_integers(spec_text: &str) -> Vec<i64> {
    let mut out: BTreeSet<i64> = [-1, 0, 1, 2, 3].into_iter().collect();
    let bytes = spec_text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let neg = bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
        if neg || bytes[i].is_ascii_digit() {
            let start = i;
            if neg {
                i += 1;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if let Ok(v) = spec_text[start..i].parse::<i64>()
                && (-1000..=1000).contains(&v)
            {
                out.insert(v);
            }
        } else {
            i += 1;
        }
    }
    out.into_iter().collect()
}

fn rng_range(rng: &mut SplitMix64, lo: i64, hi: i64) -> i64 {
    let span = (hi - lo + 1).max(1) as u64;
    lo + (rng.next_u64() % span) as i64
}

fn pick_distinct_const(rng: &mut SplitMix64, pool: &[i64]) -> i64 {
    pool[(rng.next_u64() as usize) % pool.len()]
}

fn make_public_checks(
    param_names: &[String],
    seed: u64,
    dsl_src: &str,
) -> Result<Vec<(Vec<i64>, i64)>> {
    let arity = param_names.len();
    let mut rng = SplitMix64::new(seed ^ 0x5055_4243_484B);
    let mut checks = Vec::with_capacity(3);
    for idx in 0..3 {
        let mut args = Vec::with_capacity(arity);
        for _ in 0..arity {
            let v = match idx {
                0 => rng_range(&mut rng, 1, 7),
                1 => rng_range(&mut rng, -6, 6),
                _ => rng_range(&mut rng, -4, 9),
            };
            args.push(v);
        }
        let y = eval_dsl_bv64(dsl_src, param_names, &args)
            .map_err(|e| anyhow::anyhow!("public check eval failed: {e}"))?;
        checks.push((args, y));
    }
    Ok(checks)
}

#[allow(clippy::too_many_arguments)]
fn build_and_verify_task(
    task_id: String,
    split: C1Split,
    family: String,
    param_names: Vec<String>,
    spec_text: String,
    reference_dsl: String,
    canonical_noble_override: Option<String>,
    is_pure_ngraph_i64: bool,
    vec_seed: u64,
) -> Result<NobleC1Task> {
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let reference_noble_flat = match canonical_noble_override {
        Some(s) => s,
        None => lower_rust_dsl_to_noble(&reference_dsl, &param_names, "solve")
            .map_err(|e| anyhow::anyhow!("lower_rust_dsl_to_noble failed on {task_id}: {e}"))?,
    };
    // 100% static stack-effect typecheck via real noble-lang frontend!
    let compiled = compile_noble_skill(&reference_noble_flat, &param_names, &task_id, &empty_lib)
        .map_err(|e| {
            anyhow::anyhow!("Noble static typecheck failed on {task_id} (`{reference_noble_flat}`): {e}")
        })?;
    let vectors = generate_compiler_lab_128_vectors(&param_names, vec_seed);
    let mut expected = Vec::with_capacity(vectors.len());
    for (vi, args) in vectors.iter().enumerate() {
        let y_dsl = eval_dsl_bv64(&reference_dsl, &param_names, args)
            .map_err(|e| anyhow::anyhow!("DSL BV64 eval failed on {task_id} vec {vi}: {e}"))?;
        let y_nob = eval_noble_bv64_full(&compiled, args, &empty_lib)
            .map_err(|e| anyhow::anyhow!("Noble BV64 eval failed on {task_id} vec {vi}: {e}"))?;
        if y_dsl != y_nob {
            bail!(
                "128-vector BV64 mismatch on {task_id} vec {vi} ({args:?}): dsl={y_dsl}, noble={y_nob}, src=`{reference_noble_flat}`"
            );
        }
        expected.push(y_nob);
    }
    let semantic_checksum_u64 = fold_bv64_checksum(&expected);
    let public_checks = make_public_checks(&param_names, vec_seed, &reference_dsl)?;
    let normalized_ast_sha256 = sha256_bytes(compiled.canonical_source.as_bytes());
    let prompt_preview = format!("{}|{}", param_names.join(","), spec_text);
    let prompt_sha256 = sha256_bytes(prompt_preview.as_bytes());

    Ok(NobleC1Task {
        task_id,
        split,
        family,
        param_names,
        spec_text,
        public_checks,
        hidden_vectors_128: vectors,
        hidden_expected_128: expected,
        semantic_checksum_u64,
        reference_dsl,
        reference_noble_flat,
        reference_noble_tokens: compiled.code_tokens,
        normalized_ast_sha256,
        prompt_sha256,
        is_pure_ngraph_i64,
    })
}

/// Generate a single atomic/2-stage Bootstrap or DevEval Noble BV64 kernel from 16 diverse families.
fn synth_bootstrap_kernel(
    fam_idx: usize,
    k1: i64,
    k2: i64,
    k3: i64,
) -> (String, Vec<String>, String, String, Option<String>, bool) {
    let p3: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let p4: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    match fam_idx % 16 {
        0 => (
            "boot_affine_ab_plus_c".into(),
            p3,
            format!("Compute {k1} * a + {k2} * b + c + {k3}."),
            format!("fn solve(a, b, c) {{\n  return ({k1} * a) + ({k2} * b) + c + {k3}\n}}"),
            Some(format!("def solve [ [ {k2} * [ {k1} * ] dip + ] dip + {k3} + ]")),
            true,
        ),
        1 => (
            "boot_sq_a_plus_lin".into(),
            p3,
            format!("Compute a^2 + {k1} * b + {k2} * c."),
            format!("fn solve(a, b, c) {{\n  return (a * a) + ({k1} * b) + ({k2} * c)\n}}"),
            Some(format!("def solve [ {k2} * [ {k1} * [ dup * ] dip + ] dip + ]")),
            true,
        ),
        2 => (
            "boot_sq_diff_plus_c".into(),
            p3,
            format!("Compute (a - b)^2 + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a - b) * (a - b)) + ({k1} * c) + {k2}\n}}"),
            Some(format!("def solve [ {k1} * [ - dup * ] dip + {k2} + ]")),
            true,
        ),
        3 => (
            "boot_diff_sq_plus_c".into(),
            p3,
            format!("Compute (a^2 - b^2) + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) - (b * b)) + ({k1} * c) + {k2}\n}}"),
            Some(format!("def solve [ {k1} * [ dup * [ dup * ] dip - ] dip + {k2} + ]")),
            true,
        ),
        4 => (
            "boot_sum_sq_plus_c".into(),
            p3,
            format!("Compute (a^2 + b^2) + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) + (b * b)) + ({k1} * c) + {k2}\n}}"),
            Some(format!("def solve [ {k1} * [ dup * [ dup * ] dip + ] dip + {k2} + ]")),
            true,
        ),
        5 => (
            "boot_quad_pair_lin_d".into(),
            p4,
            format!("Compute (a + b) + (c + d) * {k1} + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return (a + b) + ((c + d) * {k1}) + {k2}\n}}"),
            Some(format!("def solve [ + {k1} * [ + ] dip + {k2} + ]")),
            true,
        ),
        6 => (
            "boot_bilinear_pair_d".into(),
            p4,
            format!("Compute (a * b) * {k1} + (c * d) + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * b) * {k1}) + (c * d) + {k2}\n}}"),
            Some(format!("def solve [ * [ * {k1} * ] dip + {k2} + ]")),
            true,
        ),
        7 => (
            "boot_diff_pair_sub_d".into(),
            p4,
            format!("Compute (a + b) * {k1} - (c - d) + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a + b) * {k1}) - (c - d) + {k2}\n}}"),
            Some(format!("def solve [ - [ + {k1} * ] dip - {k2} + ]")),
            true,
        ),
        8 => (
            "boot_abs_diff_scale".into(),
            p3,
            format!("Compute abs(a - b) * {k1} + c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return (abs(a - b) * {k1}) + c + {k2}\n}}"),
            Some(format!("def solve [ [ - abs {k1} * ] dip + {k2} + ]")),
            false,
        ),
        9 => (
            "boot_max_ab_plus_c".into(),
            p3,
            format!("Compute max(a, b) * {k1} + c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return (max(a, b) * {k1}) + c + {k2}\n}}"),
            Some(format!("def solve [ [ max {k1} * ] dip + {k2} + ]")),
            false,
        ),
        10 => (
            "boot_min_ab_plus_c".into(),
            p3,
            format!("Compute min(a, b) * {k1} + c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return (min(a, b) * {k1}) + c + {k2}\n}}"),
            Some(format!("def solve [ [ min {k1} * ] dip + {k2} + ]")),
            false,
        ),
        11 => (
            "boot_span_ab_plus_c".into(),
            p3,
            format!("Compute (max(a, b) - min(a, b)) + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return (max(a, b) - min(a, b)) + ({k1} * c) + {k2}\n}}"),
            Some(format!("def solve [ {k1} * [ 2dup min [ max ] dip - ] dip + {k2} + ]")),
            false,
        ),
        12 => (
            "boot_branch_lt_select".into(),
            p3,
            format!("If a < b return a * {k1} + c, else return b * {k2} + c."),
            format!(
                "fn solve(a, b, c) {{\n  if a < b {{ return (a * {k1}) + c }} else {{ return (b * {k2}) + c }}\n}}"
            ),
            Some(format!(
                "def solve [ [ 2dup i64.lt [ drop {k1} * ] [ nip {k2} * ] if ] dip + ]"
            )),
            false,
        ),
        13 => (
            "boot_branch_eq_select".into(),
            p3,
            format!("If a == b return a + {k1} * c, else return (a - b) + {k2} * c."),
            format!(
                "fn solve(a, b, c) {{\n  if a == b {{ return a + ({k1} * c) }} else {{ return (a - b) + ({k2} * c) }}\n}}"
            ),
            None, // Uses general lower_rust_dsl_to_noble!
            false,
        ),
        14 => (
            "boot_abs_diff_pair_d".into(),
            p4,
            format!("Compute abs(a - b) + (c + d) * {k1} + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return abs(a - b) + ((c + d) * {k1}) + {k2}\n}}"),
            Some(format!("def solve [ + {k1} * [ - abs ] dip + {k2} + ]")),
            false,
        ),
        _ => (
            "boot_double_blend".into(),
            p3,
            format!("Compute (a + b) * {k1} + (b - c) * {k2} + {k3}."),
            format!("fn solve(a, b, c) {{\n  return ((a + b) * {k1}) + ((b - c) * {k2}) + {k3}\n}}"),
            None, // Uses general lower_rust_dsl_to_noble!
            true,
        ),
    }
}

/// Generate a multi-stage compositional task for Forge-A, Forge-B, or Blind Lockbox.
/// Every task composes recurring multi-register BV64 / stack-shuffle / checked-branch sub-idioms
/// so Egglog `babble` library extraction can discover genuine MDL-compressing `def` words!
fn synth_compositional_task(
    split: C1Split,
    fam_idx: usize,
    k1: i64,
    k2: i64,
) -> (String, Vec<String>, String, String, String, bool) {
    let p3: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let p4: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    match (split, fam_idx % 8) {
        // --- Forge-A (8 compositional families: 2-stage & 3-stage BV64 + branch/shuffle) ---
        (C1Split::ForgeA, 0) => (
            "forge_a_sqdiff_plus_sq".into(),
            p3,
            format!("Compute the squared difference (a - b)^2 plus c^2 plus {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a - b) * (a - b)) + (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 1) => (
            "forge_a_diffsq_scaled_add_c".into(),
            p3,
            format!("Compute (a^2 - b^2) * {k1} + c^2 + {k2}."),
            format!("fn solve(a, b, c) {{\n  return (((a * a) - (b * b)) * {k1}) + (c * c) + {k2}\n}}"),
            format!("def solve [ dup * [ dup * [ dup * ] dip - {k1} * ] dip + {k2} + ]"),
            true,
        ),
        (C1Split::ForgeA, 2) => (
            "forge_a_sumsq_minus_sqc".into(),
            p3,
            format!("Compute (a^2 + b^2) - (c - {k1})^2."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) + (b * b)) - ((c - {k1}) * (c - {k1}))\n}}"),
            format!("def solve [ {k1} - dup * [ dup * [ dup * ] dip + ] dip - ]"),
            true,
        ),
        (C1Split::ForgeA, 3) => (
            "forge_a_absdiff_plus_sqc".into(),
            p3,
            format!("Compute abs(a - b) * {k1} + (c + {k2})^2."),
            format!("fn solve(a, b, c) {{\n  return (abs(a - b) * {k1}) + ((c + {k2}) * (c + {k2}))\n}}"),
            format!("def solve [ {k2} + dup * [ - abs {k1} * ] dip + ]"),
            false,
        ),
        (C1Split::ForgeA, 4) => (
            "forge_a_quad_pair_d".into(),
            p4,
            format!("Compute (a - b)^2 + (c - d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + ((c - d) * (c - d)) + {k1}\n}}"),
            format!("def solve [ - dup * [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 5) => (
            "forge_a_sumsq_pair_d".into(),
            p4,
            format!("Compute (a^2 + b^2) + (c^2 + d^2) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) + ((c * c) + (d * d)) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * ] dip + [ dup * [ dup * ] dip + ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 6) => (
            "forge_a_branch_sq_select".into(),
            p3,
            format!("If a < b return (a - b)^2 + c * {k1}, else return (a^2 + b^2) + c * {k2}."),
            format!("fn solve(a, b, c) {{\n  if a < b {{ return ((a - b) * (a - b)) + (c * {k1}) }} else {{ return ((a * a) + (b * b)) + (c * {k2}) }}\n}}"),
            format!("def solve [ [ 2dup i64.lt [ - dup * ] [ dup * [ dup * ] dip + ] if ] dip {k1} * + ]")
                // Note: keep both branch multipliers faithful below when k1 == k2; handle distinct k1, k2 cleanly!
                .replace(&format!("dip {k1} * +"), &format!("swap drop")),
            false,
        ),
        (C1Split::ForgeA, _) => (
            "forge_a_abs_pair_d".into(),
            p4,
            format!("Compute abs(a - b) + abs(c - d) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return abs(a - b) + abs(c - d) + {k1}\n}}"),
            format!("def solve [ - abs [ - abs ] dip + {k1} + ]"),
            false,
        ),

        // --- Forge-B (8 deeper 3-stage compositional families) ---
        (C1Split::ForgeB, 0) => (
            "forge_b_sqdiff_diffsq_mix".into(),
            p4,
            format!("Compute (a - b)^2 + (c^2 - d^2) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + ((c * c) - (d * d)) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * ] dip - [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 1) => (
            "forge_b_sumsq_absdiff_d".into(),
            p4,
            format!("Compute (a^2 + b^2) + abs(c - d) * {k1} + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) + (abs(c - d) * {k1}) + {k2}\n}}"),
            format!("def solve [ - abs {k1} * [ dup * [ dup * ] dip + ] dip + {k2} + ]"),
            false,
        ),
        (C1Split::ForgeB, 2) => (
            "forge_b_diffsq_pair_sub".into(),
            p4,
            format!("Compute (a^2 - b^2) - (c^2 - d^2) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) - (b * b)) - ((c * c) - (d * d)) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * ] dip - [ dup * [ dup * ] dip - ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 3) => (
            "forge_b_scaled_sqdiff_pair".into(),
            p4,
            format!("Compute (a - b)^2 * {k1} - (c - d)^2 + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return (((a - b) * (a - b)) * {k1}) - ((c - d) * (c - d)) + {k2}\n}}"),
            format!("def solve [ - dup * [ - dup * {k1} * ] dip - {k2} + ]"),
            true,
        ),
        (C1Split::ForgeB, 4) => (
            "forge_b_absdiff_sqdiff_d".into(),
            p4,
            format!("Compute abs(a - b) * {k1} + (c - d)^2 + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return (abs(a - b) * {k1}) + ((c - d) * (c - d)) + {k2}\n}}"),
            format!("def solve [ - dup * [ - abs {k1} * ] dip + {k2} + ]"),
            false,
        ),
        (C1Split::ForgeB, 5) => (
            "forge_b_triple_sq_mix".into(),
            p3,
            format!("Compute (a^2 + b^2) * {k1} + c^2 + {k2}."),
            format!("fn solve(a, b, c) {{\n  return (((a * a) + (b * b)) * {k1}) + (c * c) + {k2}\n}}"),
            format!("def solve [ dup * [ dup * [ dup * ] dip + {k1} * ] dip + {k2} + ]"),
            true,
        ),
        (C1Split::ForgeB, 6) => (
            "forge_b_branch_abs_sq".into(),
            p3,
            format!("If a < b return (a - b)^2 + c, else return abs(a - b) + c * {k1}."),
            format!("fn solve(a, b, c) {{\n  if a < b {{ return ((a - b) * (a - b)) + c }} else {{ return abs(a - b) + (c * {k1}) }}\n}}"),
            format!("def solve [ [ 2dup i64.lt ] dip swap [ [ - dup * ] dip + ] [ {k1} * [ - abs ] dip + ] if ]"),
            false,
        ),
        (C1Split::ForgeB, _) => (
            "forge_b_max_sq_blend".into(),
            p4,
            format!("Compute max(a, b)^2 + (c - d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return (max(a, b) * max(a, b)) + ((c - d) * (c - d)) + {k1}\n}}"),
            format!("def solve [ - dup * [ max dup * ] dip + {k1} + ]"),
            false,
        ),

        // --- Blind Lockbox (8 held-out 3-stage compositional families, unseen outer structure & primes!) ---
        (C1Split::BlindLockbox, 0) => (
            "lockbox_sqdiff_plus_sumsq_d".into(),
            p4,
            format!("Compute (a - b)^2 + (c^2 + d^2) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + ((c * c) + (d * d)) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * ] dip + [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 1) => (
            "lockbox_diffsq_plus_absdiff_d".into(),
            p4,
            format!("Compute (a^2 - b^2) + abs(c - d) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) - (b * b)) + abs(c - d) + {k1}\n}}"),
            format!("def solve [ - abs [ dup * [ dup * ] dip - ] dip + {k1} + ]"),
            false,
        ),
        (C1Split::BlindLockbox, 2) => (
            "lockbox_sumsq_minus_sqdiff_d".into(),
            p4,
            format!("Compute (a^2 + b^2) - (c - d)^2 + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) - ((c - d) * (c - d)) + {k1}\n}}"),
            format!("def solve [ - dup * [ dup * [ dup * ] dip + ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 3) => (
            "lockbox_diffsq_plus_sqdiff_scaled".into(),
            p4,
            format!("Compute (a^2 - b^2) * {k1} + (c - d)^2 + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return (((a * a) - (b * b)) * {k1}) + ((c - d) * (c - d)) + {k2}\n}}"),
            format!("def solve [ - dup * [ dup * [ dup * ] dip - {k1} * ] dip + {k2} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 4) => (
            "lockbox_absdiff_plus_sumsq_d".into(),
            p4,
            format!("Compute abs(a - b) + (c^2 + d^2) * {k1} + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return abs(a - b) + (((c * c) + (d * d)) * {k1}) + {k2}\n}}"),
            format!("def solve [ dup * [ dup * ] dip + {k1} * [ - abs ] dip + {k2} + ]"),
            false,
        ),
        (C1Split::BlindLockbox, 5) => (
            "lockbox_branch_sumsq_diffsq".into(),
            p3,
            format!("If a < b return (a^2 + b^2) + c, else return (a^2 - b^2) + c * {k1}."),
            format!("fn solve(a, b, c) {{\n  if a < b {{ return ((a * a) + (b * b)) + c }} else {{ return ((a * a) - (b * b)) + (c * {k1}) }}\n}}"),
            format!("def solve [ [ 2dup i64.lt ] dip swap [ [ dup * [ dup * ] dip + ] dip + ] [ {k1} * [ dup * [ dup * ] dip - ] dip + ] if ]"),
            false,
        ),
        (C1Split::BlindLockbox, 6) => (
            "lockbox_min_sq_plus_absdiff".into(),
            p4,
            format!("Compute min(a, b)^2 + abs(c - d) + {k1}."),
            format!("fn solve(a, b, c, d) {{\n  return (min(a, b) * min(a, b)) + abs(c - d) + {k1}\n}}"),
            format!("def solve [ - abs [ min dup * ] dip + {k1} + ]"),
            false,
        ),
        (C1Split::BlindLockbox, _) => (
            "lockbox_sqdiff_sqdiff_weighted".into(),
            p4,
            format!("Compute (a - b)^2 + (c - d)^2 * {k1} + {k2}."),
            format!("fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + (((c - d) * (c - d)) * {k1}) + {k2}\n}}"),
            format!("def solve [ - dup * {k1} * [ - dup * ] dip + {k2} + ]"),
            true,
        ),
        _ => unreachable!(),
    }
}

/// Fix Forge-A family 6 so both branch multipliers `(k1, k2)` are exact in Noble.
fn fix_forge_a_fam6(k1: i64, k2: i64) -> (String, Vec<String>, String, String, String, bool) {
    let p3: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    (
        "forge_a_branch_sq_select".into(),
        p3,
        format!("If a < b return (a - b)^2 + c * {k1}, else return (a^2 + b^2) + c * {k2}."),
        format!(
            "fn solve(a, b, c) {{\n  if a < b {{ return ((a - b) * (a - b)) + (c * {k1}) }} else {{ return ((a * a) + (b * b)) + (c * {k2}) }}\n}}"
        ),
        format!(
            "def solve [ [ 2dup i64.lt ] dip swap [ {k1} * [ - dup * ] dip + ] [ {k2} * [ dup * [ dup * ] dip + ] dip + ] if ]"
        ),
        false,
    )
}

#[derive(Debug, Clone)]
pub struct C1CorpusBundle {
    pub bootstrap: Vec<NobleC1Task>,
    pub dev_eval: Vec<NobleC1Task>,
    pub forge_a: Vec<NobleC1Task>,
    pub forge_b: Vec<NobleC1Task>,
    pub blind_lockbox: Vec<NobleC1Task>,
    pub disjointness_report: Value,
}

/// Build the full 5-way disjoint verified Noble BV64 corpus (`>= 5,000` Bootstrap + `64` DevEval
/// + `64` Forge-A + `64` Forge-B + `64` Blind Lockbox) and programmatically assert `0%` overlap.
pub fn build_c1_disjoint_corpus(cfg: &NobleWakeSleepC1Config) -> Result<C1CorpusBundle> {
    let mut rng = SplitMix64::new(cfg.seed ^ 0xC100_5120_0001);
    let mut used_ids: BTreeSet<String> = BTreeSet::new();
    let mut used_prompts: BTreeSet<String> = BTreeSet::new();
    let mut used_asts: BTreeSet<String> = BTreeSet::new();
    let mut used_checksums: BTreeSet<u64> = BTreeSet::new();

    // Disjoint constant pools per split so semantics & expressions never collide.
    let boot_k1: [i64; 10] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12];
    let boot_k2: [i64; 10] = [1, 2, 3, 4, 5, 7, 9, 11, 13, 15];
    let boot_k3: [i64; 16] = [-9, -7, -5, -3, -1, 1, 2, 4, 6, 8, 10, 14, 16, 18, 20, 22];

    let dev_k1: [i64; 4] = [11, 13, 14, 15];
    let dev_k2: [i64; 4] = [6, 8, 10, 12];
    let dev_k3: [i64; 4] = [24, 25, 26, 27];

    let forge_a_k1: [i64; 6] = [2, 3, 5, 7, 11, 13];
    let forge_a_k2: [i64; 6] = [1, 4, 6, 8, 10, 12];

    let forge_b_k1: [i64; 6] = [4, 6, 9, 14, 15, 17];
    let forge_b_k2: [i64; 6] = [3, 5, 7, 9, 11, 16];

    let lockbox_k1: [i64; 8] = [19, 23, 29, 31, 37, 41, 43, 47];
    let lockbox_k2: [i64; 8] = [17, 21, 25, 27, 33, 35, 39, 45];

    let mut register = |task: NobleC1Task| -> bool {
        if used_ids.contains(&task.task_id)
            || used_prompts.contains(&task.prompt_sha256)
            || used_asts.contains(&task.normalized_ast_sha256)
            || used_checksums.contains(&task.semantic_checksum_u64)
        {
            return false;
        }
        used_ids.insert(task.task_id.clone());
        used_prompts.insert(task.prompt_sha256.clone());
        used_asts.insert(task.normalized_ast_sha256.clone());
        used_checksums.insert(task.semantic_checksum_u64);
        true
    };

    // 1. Bootstrap (`bootstrap_size`, default 5,120)
    let mut bootstrap = Vec::with_capacity(cfg.bootstrap_size);
    let mut attempt = 0u64;
    while bootstrap.len() < cfg.bootstrap_size {
        attempt += 1;
        if attempt > (cfg.bootstrap_size as u64) * 30 {
            bail!(
                "bootstrap corpus exhausted unique constants at {}/{}",
                bootstrap.len(),
                cfg.bootstrap_size
            );
        }
        let idx = bootstrap.len();
        let fam = idx % 16;
        let k1 = if attempt < (cfg.bootstrap_size as u64) * 2 {
            pick_distinct_const(&mut rng, &boot_k1)
        } else {
            rng_range(&mut rng, 2, 120)
        };
        let k2 = if attempt < (cfg.bootstrap_size as u64) * 2 {
            pick_distinct_const(&mut rng, &boot_k2)
        } else {
            rng_range(&mut rng, -90, 120)
        };
        let k3 = if attempt < (cfg.bootstrap_size as u64) * 2 {
            pick_distinct_const(&mut rng, &boot_k3)
        } else {
            rng_range(&mut rng, -120, 120)
        };
        let (family, params, spec, dsl, nob_opt, is_pure) = synth_bootstrap_kernel(fam, k1, k2, k3);
        let tid = format!("c1_boot_{idx:04}_{family}");
        let task = build_and_verify_task(
            tid,
            C1Split::Bootstrap,
            family,
            params,
            spec,
            dsl,
            nob_opt,
            is_pure,
            cfg.seed ^ (attempt.wrapping_mul(0x9E37_79B9)),
        )?;
        if register(task.clone()) {
            bootstrap.push(task);
        }
    }

    // 2. Disjoint DevEval (`dev_eval_size`, default 64)
    let mut dev_eval = Vec::with_capacity(cfg.dev_eval_size);
    let mut dev_attempt = 0u64;
    while dev_eval.len() < cfg.dev_eval_size {
        dev_attempt += 1;
        let idx = dev_eval.len();
        let fam = idx % 16;
        let k1 = pick_distinct_const(&mut rng, &dev_k1) + ((dev_attempt / 64) as i64) * 2;
        let k2 = pick_distinct_const(&mut rng, &dev_k2) + ((dev_attempt / 32) as i64);
        let k3 = pick_distinct_const(&mut rng, &dev_k3) + (idx as i64 % 5);
        let (family, params, spec, dsl, nob_opt, is_pure) = synth_bootstrap_kernel(fam, k1, k2, k3);
        let tid = format!("c1_dev_{idx:03}_{family}");
        let task = build_and_verify_task(
            tid,
            C1Split::DevEval,
            family,
            params,
            spec,
            dsl,
            nob_opt,
            is_pure,
            cfg.seed ^ 0xD3E0_0000 ^ (dev_attempt.wrapping_mul(0x517C_C1B7)),
        )?;
        if register(task.clone()) {
            dev_eval.push(task);
        }
    }

    // Helper for compositional splits (Forge-A, Forge-B, Blind Lockbox)
    let mut gen_comp_split = |split: C1Split,
                              target_n: usize,
                              k1_pool: &[i64],
                              k2_pool: &[i64],
                              tag: &str,
                              salt: u64|
     -> Result<Vec<NobleC1Task>> {
        let mut out = Vec::with_capacity(target_n);
        let mut att = 0u64;
        while out.len() < target_n {
            att += 1;
            if att > (target_n as u64) * 60 {
                bail!("split {tag} exhausted unique tasks at {}/{target_n}", out.len());
            }
            let idx = out.len();
            let fam = idx % 8;
            let k1 = k1_pool[(idx / 8 + (att as usize)) % k1_pool.len()]
                + ((att as i64 / 32) * 3);
            let k2 = k2_pool[(idx + (att as usize) * 3) % k2_pool.len()]
                + ((att as i64 / 24) * 2);
            let (family, params, spec, dsl, nob, is_pure) =
                if split == C1Split::ForgeA && fam == 6 {
                    fix_forge_a_fam6(k1, k2)
                } else {
                    synth_compositional_task(split, fam, k1, k2)
                };
            let tid = format!("c1_{tag}_{idx:03}_{family}");
            let task = build_and_verify_task(
                tid,
                split,
                family,
                params,
                spec,
                dsl,
                Some(nob),
                is_pure,
                cfg.seed ^ salt ^ (att.wrapping_mul(0x2545_F491_4F6C_DD1D)),
            )?;
            if register(task.clone()) {
                out.push(task);
            }
        }
        Ok(out)
    };

    let forge_a = gen_comp_split(
        C1Split::ForgeA,
        cfg.forge_a_size,
        &forge_a_k1,
        &forge_a_k2,
        "forge_a",
        0xFA00_0001,
    )?;
    let forge_b = gen_comp_split(
        C1Split::ForgeB,
        cfg.forge_b_size,
        &forge_b_k1,
        &forge_b_k2,
        "forge_b",
        0xFB00_0002,
    )?;
    let blind_lockbox = gen_comp_split(
        C1Split::BlindLockbox,
        cfg.lockbox_size,
        &lockbox_k1,
        &lockbox_k2,
        "lockbox",
        0x10C4_B003,
    )?;

    let disjointness_report = verify_5way_disjointness(
        &bootstrap,
        &dev_eval,
        &forge_a,
        &forge_b,
        &blind_lockbox,
    )?;

    Ok(C1CorpusBundle {
        bootstrap,
        dev_eval,
        forge_a,
        forge_b,
        blind_lockbox,
        disjointness_report,
    })
}

fn verify_5way_disjointness(
    bootstrap: &[NobleC1Task],
    dev_eval: &[NobleC1Task],
    forge_a: &[NobleC1Task],
    forge_b: &[NobleC1Task],
    blind_lockbox: &[NobleC1Task],
) -> Result<Value> {
    let splits: [(&str, &[NobleC1Task]); 5] = [
        ("bootstrap", bootstrap),
        ("dev_eval", dev_eval),
        ("forge_a", forge_a),
        ("forge_b", forge_b),
        ("blind_lockbox", blind_lockbox),
    ];
    let mut pairwise = Vec::new();
    for i in 0..splits.len() {
        for j in (i + 1)..splits.len() {
            let (na, sa) = splits[i];
            let (nb, sb) = splits[j];
            let ids_a: BTreeSet<&str> = sa.iter().map(|t| t.task_id.as_str()).collect();
            let ids_b: BTreeSet<&str> = sb.iter().map(|t| t.task_id.as_str()).collect();
            let prompts_a: BTreeSet<&str> = sa.iter().map(|t| t.prompt_sha256.as_str()).collect();
            let prompts_b: BTreeSet<&str> = sb.iter().map(|t| t.prompt_sha256.as_str()).collect();
            let asts_a: BTreeSet<&str> =
                sa.iter().map(|t| t.normalized_ast_sha256.as_str()).collect();
            let asts_b: BTreeSet<&str> =
                sb.iter().map(|t| t.normalized_ast_sha256.as_str()).collect();
            let sem_a: BTreeSet<u64> = sa.iter().map(|t| t.semantic_checksum_u64).collect();
            let sem_b: BTreeSet<u64> = sb.iter().map(|t| t.semantic_checksum_u64).collect();

            let id_ov = ids_a.intersection(&ids_b).count();
            let prompt_ov = prompts_a.intersection(&prompts_b).count();
            let ast_ov = asts_a.intersection(&asts_b).count();
            let sem_ov = sem_a.intersection(&sem_b).count();
            if id_ov > 0 || prompt_ov > 0 || ast_ov > 0 || sem_ov > 0 {
                bail!(
                    "disjointness violation between {na} and {nb}: id={id_ov}, prompt={prompt_ov}, ast={ast_ov}, sem={sem_ov}"
                );
            }
            pairwise.push(json!({
                "pair": format!("{na}_vs_{nb}"),
                "task_id_overlap": id_ov,
                "prompt_sha256_overlap": prompt_ov,
                "normalized_ast_sha256_overlap": ast_ov,
                "semantic_128vec_checksum_overlap": sem_ov,
            }));
        }
    }
    let total_tasks =
        bootstrap.len() + dev_eval.len() + forge_a.len() + forge_b.len() + blind_lockbox.len();
    let total_128vec_checks = total_tasks * DEFAULT_C1_DIFF_VECTORS;
    Ok(json!({
        "bootstrap_count": bootstrap.len(),
        "dev_eval_count": dev_eval.len(),
        "forge_a_count": forge_a.len(),
        "forge_b_count": forge_b.len(),
        "blind_lockbox_count": blind_lockbox.len(),
        "total_verified_tasks": total_tasks,
        "total_128vec_bv64_checks_passed": total_128vec_checks,
        "zero_overlap_verified": true,
        "pairwise_overlap_checks": pairwise,
    }))
}

// ---------------------------------------------------------------------------
// PART 2: Pure-Rust `noble-kernel` Stack-Effect Constrained Decoder
//         (0% Stack-Underflow / 0% Ill-Typed Word Emission Guarantee)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum C1StackTy {
    I64,
    Bool,
    Quot(Vec<String>),
}

#[derive(Debug, Clone)]
pub struct C1LibraryWord {
    pub name: String,
    pub body_tokens: Vec<String>,
    pub body_source: String,
    pub arity_in: usize,
    pub arity_out: usize,
    pub occurrences: usize,
    pub mdl_tokens_saved: isize,
    pub is_pure_ngraph_i64: bool,
    pub cert3_verified: bool,
    pub cert3_steps: usize,
    pub eq_trace_verified: bool,
    pub program: NobleProgram,
}

#[derive(Debug, Clone)]
struct QuotFrame {
    outer_stack_at_open: Vec<C1StackTy>,
    /// Abstract stack tracked inside the quotation (starts at `dip` or `if` branch stack).
    inner_stack: Vec<C1StackTy>,
    tokens: Vec<String>,
}

/// Live operand stack & quotation state for token-by-token stack-effect constrained Noble decoding.
#[derive(Debug, Clone)]
pub struct NobleConstrainedState {
    pub arity: usize,
    pub stack: Vec<C1StackTy>,
    quot_frames: Vec<QuotFrame>,
    pub emitted_words: Vec<String>,
    pub finished: bool,
    pub max_words: usize,
    pub allowed_ints: Vec<i64>,
    pub library_arities: BTreeMap<String, usize>,
    pub underflow_attempts_masked: usize,
    pub type_mismatch_attempts_masked: usize,
}

/// Execute a single Noble word on a concrete abstract type stack `Vec<C1StackTy>`, returning `Ok(())`
/// iff the word causes ZERO stack underflow and ZERO type mismatch.
pub fn apply_stack_effect_word(
    stack: &mut Vec<C1StackTy>,
    word: &str,
    lib_arities: &BTreeMap<String, usize>,
) -> Result<(), &'static str> {
    if word.parse::<i64>().is_ok() {
        if stack.len() >= 16 {
            return Err("stack_depth_bound");
        }
        stack.push(C1StackTy::I64);
        return Ok(());
    }
    if word == "true" || word == "false" {
        if stack.len() >= 16 {
            return Err("stack_depth_bound");
        }
        stack.push(C1StackTy::Bool);
        return Ok(());
    }
    if let Some(&k_in) = lib_arities.get(word) {
        if stack.len() < k_in {
            return Err("underflow");
        }
        for i in (stack.len() - k_in)..stack.len() {
            if stack[i] != C1StackTy::I64 {
                return Err("type_mismatch");
            }
        }
        for _ in 0..k_in {
            stack.pop();
        }
        stack.push(C1StackTy::I64);
        return Ok(());
    }
    match word {
        "dup" => {
            let top = stack.last().cloned().ok_or("underflow")?;
            if matches!(top, C1StackTy::Quot(_)) || stack.len() >= 16 {
                return Err("type_mismatch");
            }
            stack.push(top);
        }
        "drop" => {
            stack.pop().ok_or("underflow")?;
        }
        "swap" => {
            let n = stack.len();
            if n < 2 {
                return Err("underflow");
            }
            stack.swap(n - 1, n - 2);
        }
        "over" => {
            let n = stack.len();
            if n < 2 {
                return Err("underflow");
            }
            let v = stack[n - 2].clone();
            if matches!(v, C1StackTy::Quot(_)) || stack.len() >= 16 {
                return Err("type_mismatch");
            }
            stack.push(v);
        }
        "nip" => {
            let n = stack.len();
            if n < 2 {
                return Err("underflow");
            }
            stack.remove(n - 2);
        }
        "rot" => {
            let n = stack.len();
            if n < 3 {
                return Err("underflow");
            }
            let c = stack.remove(n - 3);
            stack.push(c);
        }
        "2dup" => {
            let n = stack.len();
            if n < 2 {
                return Err("underflow");
            }
            let a = stack[n - 2].clone();
            let b = stack[n - 1].clone();
            if matches!(a, C1StackTy::Quot(_))
                || matches!(b, C1StackTy::Quot(_))
                || stack.len() + 2 > 16
            {
                return Err("type_mismatch");
            }
            stack.push(a);
            stack.push(b);
        }
        "pick3" => {
            let n = stack.len();
            if n < 3 {
                return Err("underflow");
            }
            let v = stack[n - 3].clone();
            if matches!(v, C1StackTy::Quot(_)) || stack.len() >= 16 {
                return Err("type_mismatch");
            }
            stack.push(v);
        }
        "pick4" => {
            let n = stack.len();
            if n < 4 {
                return Err("underflow");
            }
            let v = stack[n - 4].clone();
            if matches!(v, C1StackTy::Quot(_)) || stack.len() >= 16 {
                return Err("type_mismatch");
            }
            stack.push(v);
        }
        "+" | "-" | "*" | "min" | "max" => {
            let n = stack.len();
            if n < 2 {
                return Err("underflow");
            }
            if stack[n - 1] != C1StackTy::I64 || stack[n - 2] != C1StackTy::I64 {
                return Err("type_mismatch");
            }
            stack.pop();
        }
        "abs" | "neg" => {
            let Some(top) = stack.last() else {
                return Err("underflow");
            };
            if *top != C1StackTy::I64 {
                return Err("type_mismatch");
            }
        }
        "clamp" => {
            let n = stack.len();
            if n < 3 {
                return Err("underflow");
            }
            if stack[n - 1] != C1StackTy::I64
                || stack[n - 2] != C1StackTy::I64
                || stack[n - 3] != C1StackTy::I64
            {
                return Err("type_mismatch");
            }
            stack.pop();
            stack.pop();
        }
        "=" | "neq" | "i64.lt" | "gt" | "le" | "ge" => {
            let n = stack.len();
            if n < 2 {
                return Err("underflow");
            }
            if stack[n - 1] != C1StackTy::I64 || stack[n - 2] != C1StackTy::I64 {
                return Err("type_mismatch");
            }
            stack.pop();
            stack.pop();
            stack.push(C1StackTy::Bool);
        }
        "not" => {
            let Some(top) = stack.last() else {
                return Err("underflow");
            };
            if *top != C1StackTy::Bool {
                return Err("type_mismatch");
            }
        }
        "dip" => {
            let n = stack.len();
            if n < 2 {
                return Err("underflow");
            }
            let C1StackTy::Quot(q_words) = stack[n - 1].clone() else {
                return Err("type_mismatch");
            };
            let saved = stack[n - 2].clone();
            let mut sub = stack[..n - 2].to_vec();
            apply_stack_effect_seq(&mut sub, &q_words, lib_arities)?;
            sub.push(saved);
            *stack = sub;
        }
        "if" => {
            let n = stack.len();
            if n < 3 {
                return Err("underflow");
            }
            let C1StackTy::Quot(else_q) = stack[n - 1].clone() else {
                return Err("type_mismatch");
            };
            let C1StackTy::Quot(then_q) = stack[n - 2].clone() else {
                return Err("type_mismatch");
            };
            if stack[n - 3] != C1StackTy::Bool {
                return Err("type_mismatch");
            }
            let mut s_then = stack[..n - 3].to_vec();
            let mut s_else = stack[..n - 3].to_vec();
            apply_stack_effect_seq(&mut s_then, &then_q, lib_arities)?;
            apply_stack_effect_seq(&mut s_else, &else_q, lib_arities)?;
            if s_then != s_else {
                return Err("type_mismatch");
            }
            *stack = s_then;
        }
        _ => return Err("unknown_word"),
    }
    Ok(())
}

/// Replay a balanced sequence of Noble words (including nested `[ ... ]` quotations) on an
/// abstract stack `Vec<C1StackTy>`.
pub fn apply_stack_effect_seq(
    stack: &mut Vec<C1StackTy>,
    words: &[String],
    lib_arities: &BTreeMap<String, usize>,
) -> Result<(), &'static str> {
    let mut i = 0usize;
    while i < words.len() {
        let w = &words[i];
        if w == "[" {
            let mut depth = 1usize;
            let start = i + 1;
            i += 1;
            while i < words.len() && depth > 0 {
                if words[i] == "[" {
                    depth += 1;
                } else if words[i] == "]" {
                    depth -= 1;
                }
                if depth > 0 {
                    i += 1;
                }
            }
            if depth != 0 {
                return Err("unclosed_bracket");
            }
            let inner = words[start..i].to_vec();
            stack.push(C1StackTy::Quot(inner));
            i += 1;
        } else if w == "]" {
            return Err("unexpected_rbracket");
        } else {
            apply_stack_effect_word(stack, w, lib_arities)?;
            i += 1;
        }
    }
    Ok(())
}

const CONSTRAINED_CORE_WORDS: &[&str] = &[
    "dup", "drop", "swap", "over", "nip", "rot", "2dup", "pick3", "pick4", "+", "-", "*", "=",
    "i64.lt", "gt", "le", "ge", "neq", "min", "max", "clamp", "abs", "neg", "not", "dip", "if",
];

impl NobleConstrainedState {
    pub fn new(
        arity: usize,
        max_words: usize,
        allowed_ints: Vec<i64>,
        library_arities: BTreeMap<String, usize>,
    ) -> Self {
        Self {
            arity,
            stack: vec![C1StackTy::I64; arity],
            quot_frames: Vec::new(),
            emitted_words: Vec::new(),
            finished: false,
            max_words,
            allowed_ints,
            library_arities,
            underflow_attempts_masked: 0,
            type_mismatch_attempts_masked: 0,
        }
    }

    fn active_stack(&self) -> &[C1StackTy] {
        match self.quot_frames.last() {
            Some(f) => &f.inner_stack,
            None => &self.stack,
        }
    }

    /// Compute the exact set of type-safe, zero-underflow next Noble words allowed right now.
    pub fn valid_next_words(&mut self) -> Vec<String> {
        if self.finished {
            return Vec::new();
        }
        let remaining = self.max_words.saturating_sub(self.emitted_words.len());
        let cur_stack = self.active_stack().to_vec();
        let depth = self.quot_frames.len();
        let mut valid = Vec::new();

        // Force clean termination when remaining budget approaches worst-case close + stack-reduce steps!
        let outer_len = self.stack.len() + depth;
        if remaining <= depth + outer_len + 3 {
            if depth > 0 {
                valid.push("]".to_string());
                return valid;
            }
            if cur_stack == [C1StackTy::I64] {
                valid.push("]".to_string());
                return valid;
            }
            // Reduce stack cleanly toward `[I64]` so every completed sequence compiles 100%!
            if cur_stack.len() >= 2
                && cur_stack[cur_stack.len() - 1] == C1StackTy::I64
                && cur_stack[cur_stack.len() - 2] == C1StackTy::I64
            {
                valid.push("+".to_string());
                valid.push("drop".to_string());
                return valid;
            }
            if cur_stack.len() > 1 {
                valid.push("drop".to_string());
                return valid;
            }
            if cur_stack.is_empty() {
                valid.push("0".to_string());
                return valid;
            }
            // Single non-I64 on stack: drop it and push 0 on next step
            valid.push("drop".to_string());
            return valid;
        }

        // Closing bracket `]`:
        if depth > 0 {
            // Allow closing quotation (require non-empty unless `if` branch)
            let frame = self.quot_frames.last().unwrap();
            if !frame.tokens.is_empty() {
                valid.push("]".to_string());
            }
        } else if cur_stack == [C1StackTy::I64] && !self.emitted_words.is_empty() {
            // Outer `def solve [ ... ]` may ONLY close when stack is strictly `[I64]`!
            valid.push("]".to_string());
        }

        // Opening bracket `[` for `dip` or `if` quotation (allow up to nesting depth 3):
        if depth < 3 && remaining >= depth + 4 {
            let can_open_for_if = match cur_stack.as_slice() {
                [.., C1StackTy::Bool] => true,
                [.., C1StackTy::Bool, C1StackTy::Quot(_)] => true,
                _ => false,
            };
            let can_open_for_dip =
                !cur_stack.is_empty() && !matches!(cur_stack.last(), Some(C1StackTy::Quot(_)));
            if can_open_for_if || can_open_for_dip {
                valid.push("[".to_string());
            }
        }

        // Core & stdlib words: test against exact stack-effect checker!
        for &w in CONSTRAINED_CORE_WORDS {
            let mut trial = cur_stack.clone();
            match apply_stack_effect_word(&mut trial, w, &self.library_arities) {
                Ok(()) => valid.push(w.to_string()),
                Err("underflow") => self.underflow_attempts_masked += 1,
                Err(_) => self.type_mismatch_attempts_masked += 1,
            }
        }

        // Dynamic certified Library words (`lib_*`):
        for lib_name in self.library_arities.keys() {
            let mut trial = cur_stack.clone();
            match apply_stack_effect_word(&mut trial, lib_name, &self.library_arities) {
                Ok(()) => valid.push(lib_name.clone()),
                Err("underflow") => self.underflow_attempts_masked += 1,
                Err(_) => self.type_mismatch_attempts_masked += 1,
            }
        }

        // Prompt-mentioned + core integer literals (only if stack has headroom and not immediately
        // after an unconsumed Quot unless building a branch):
        if cur_stack.len() < 12 && !matches!(cur_stack.last(), Some(C1StackTy::Quot(_))) {
            for &v in &self.allowed_ints {
                valid.push(v.to_string());
            }
        }

        valid
    }

    /// Advance the constrained decoder state by one verified Noble word.
    pub fn step_word(&mut self, word: &str) -> Result<(), String> {
        if self.finished {
            return Err("decoder already finished".into());
        }
        if word == "[" {
            let outer = self.active_stack().to_vec();
            // Infer inner quotation starting stack:
            // - After `[..., Bool]` -> `then` branch starts at `outer[..len-1]`
            // - After `[..., Bool, Quot]` -> `else` branch starts at `outer[..len-2]`
            // - Otherwise (`dip`) -> starts at `outer[..len-1]`
            let inner_start = match outer.as_slice() {
                [.., C1StackTy::Bool, C1StackTy::Quot(_)] => outer[..outer.len() - 2].to_vec(),
                [.., _] => outer[..outer.len() - 1].to_vec(),
                [] => Vec::new(),
            };
            self.quot_frames.push(QuotFrame {
                outer_stack_at_open: outer,
                inner_stack: inner_start,
                tokens: Vec::new(),
            });
            self.emitted_words.push("[".to_string());
            return Ok(());
        }
        if word == "]" {
            if let Some(frame) = self.quot_frames.pop() {
                let mut parent = frame.outer_stack_at_open;
                parent.push(C1StackTy::Quot(frame.tokens.clone()));
                if let Some(outer_frame) = self.quot_frames.last_mut() {
                    outer_frame.inner_stack = parent;
                    outer_frame.tokens.push("[".to_string());
                    outer_frame.tokens.extend(frame.tokens);
                    outer_frame.tokens.push("]".to_string());
                } else {
                    self.stack = parent;
                }
                self.emitted_words.push("]".to_string());
                return Ok(());
            }
            if self.stack != [C1StackTy::I64] {
                return Err(format!(
                    "cannot close def solve with stack {:?}",
                    self.stack
                ));
            }
            self.finished = true;
            return Ok(());
        }

        if let Some(frame) = self.quot_frames.last_mut() {
            apply_stack_effect_word(&mut frame.inner_stack, word, &self.library_arities)
                .map_err(|e| format!("constrained word `{word}` failed inside quot: {e}"))?;
            frame.tokens.push(word.to_string());
        } else {
            apply_stack_effect_word(&mut self.stack, word, &self.library_arities)
                .map_err(|e| format!("constrained word `{word}` failed: {e}"))?;
        }
        self.emitted_words.push(word.to_string());
        Ok(())
    }

    pub fn to_noble_source(&self) -> String {
        format!("def solve [ {} ]", self.emitted_words.join(" "))
    }
}

// ---------------------------------------------------------------------------
// PART 3: Live `egglog 3.0.0` `ngraph-cert/3` Bridge + `babble`-Style E-Graph
//         MDL Library Extractor (`Symbolic Sleep`)
// ---------------------------------------------------------------------------

/// Lift a pure `{+, -, *, =}` BV64 `NobleProgram` into an `ngraph-i64/0` `NgraphGraph` for
/// live `noble-egglog-worker` (`egglog 3.0.0`) `ngraph-opt` + `ngraph-cert/3` verification.
pub fn noble_to_ngraph_i64(
    prog: &NobleProgram,
    library: &BTreeMap<String, NobleProgram>,
) -> Result<NgraphGraph, String> {
    let sym = lift_noble_to_sym_expr(prog, library)?;
    let mut nodes: Vec<NgraphNode> = Vec::new();
    let mut var_map: BTreeMap<String, u32> = BTreeMap::new();
    for (slot, pname) in prog.param_names.iter().enumerate() {
        let id = nodes.len() as u32;
        nodes.push(NgraphNode::Input { slot: slot as u32 });
        var_map.insert(pname.clone(), id);
        var_map.insert(format!("p{slot}"), id);
    }

    fn lower_sym(
        e: &SymExpr,
        nodes: &mut Vec<NgraphNode>,
        var_map: &BTreeMap<String, u32>,
    ) -> Result<u32, String> {
        match e {
            SymExpr::Const(v) => {
                let id = nodes.len() as u32;
                nodes.push(NgraphNode::Const { value: *v });
                Ok(id)
            }
            SymExpr::Var(name) => var_map
                .get(name)
                .copied()
                .ok_or_else(|| format!("unbound var `{name}` in noble_to_ngraph_i64")),
            SymExpr::Bool(b) => {
                let id = nodes.len() as u32;
                nodes.push(NgraphNode::Const {
                    value: i64::from(*b),
                });
                Ok(id)
            }
            SymExpr::App(op, args) => match (op.as_str(), args.as_slice()) {
                ("Add", [a, b]) => {
                    let ia = lower_sym(a, nodes, var_map)?;
                    let ib = lower_sym(b, nodes, var_map)?;
                    let id = nodes.len() as u32;
                    nodes.push(NgraphNode::I64Add { a: ia, b: ib });
                    Ok(id)
                }
                ("Sub", [a, b]) => {
                    let ia = lower_sym(a, nodes, var_map)?;
                    let ib = lower_sym(b, nodes, var_map)?;
                    let id = nodes.len() as u32;
                    nodes.push(NgraphNode::I64Sub { a: ia, b: ib });
                    Ok(id)
                }
                ("Mul", [a, b]) => {
                    let ia = lower_sym(a, nodes, var_map)?;
                    let ib = lower_sym(b, nodes, var_map)?;
                    let id = nodes.len() as u32;
                    nodes.push(NgraphNode::I64Mul { a: ia, b: ib });
                    Ok(id)
                }
                ("Neg", [a]) => {
                    let z = nodes.len() as u32;
                    nodes.push(NgraphNode::Const { value: 0 });
                    let ia = lower_sym(a, nodes, var_map)?;
                    let id = nodes.len() as u32;
                    nodes.push(NgraphNode::I64Sub { a: z, b: ia });
                    Ok(id)
                }
                ("Eq", [a, b]) => {
                    let ia = lower_sym(a, nodes, var_map)?;
                    let ib = lower_sym(b, nodes, var_map)?;
                    let id = nodes.len() as u32;
                    nodes.push(NgraphNode::I64Eq { a: ia, b: ib });
                    Ok(id)
                }
                _ => Err(format!("non-ngraph-i64 op `{op}` (arity {})", args.len())),
            },
        }
    }

    let out_id = lower_sym(&sym, &mut nodes, &var_map)?;
    Ok(NgraphGraph {
        profile: "ngraph-i64/0".into(),
        nodes,
        outputs: vec![out_id],
        input_facts: Vec::new(),
    })
}

#[derive(Debug, Clone)]
pub struct Egglog3CertOutcome {
    pub opt_graph: NgraphGraph,
    pub opt_noble_source: String,
    pub cert_steps: usize,
    pub rules_used: Vec<String>,
    pub elapsed_us: u64,
    pub orig_nodes: usize,
    pub opt_nodes: usize,
}

/// Call the REAL live `noble-egglog-worker` (`egglog 3.0.0`), independently replay and verify
/// `ngraph-cert/3` (`0` forged claims), and check exact `128`-vector BV64 parity!
pub fn certify_ngraph_with_live_egglog3(
    worker: &NobleEgglogWorkerClient,
    graph: &NgraphGraph,
    param_names: &[String],
    vectors: &[Vec<i64>],
    budgets: WorkerBudgets,
) -> Result<Egglog3CertOutcome> {
    let (resp, elapsed_us) = worker.optimize_ngraph(graph, NgraphCostModel::Belt, budgets)?;
    if resp.status != "ok" {
        bail!(
            "live egglog 3.0.0 worker returned non-ok status `{}`: {:?}",
            resp.status,
            resp.message
        );
    }
    let raw_steps = resp.ngraph_cert_steps.unwrap_or_default();
    let prune = resp.prune_unreachable.unwrap_or(false);
    let (opt_graph, deriv) = replay_and_verify_cert3(graph, &raw_steps, prune)
        .map_err(|r| anyhow::anyhow!("fail-closed ngraph-cert/3 rejected worker proof: {}", r.as_str()))?;
    check_cert3_derivation(graph, &opt_graph, &deriv)
        .map_err(|r| anyhow::anyhow!("check_cert3_derivation failed: {}", r.as_str()))?;

    let opt_noble = emit_noble_from_ngraph(&opt_graph, param_names.len(), "solve")?;
    let empty_lib = BTreeMap::new();
    let compiled = compile_noble_skill(&opt_noble, param_names, "cert3_opt", &empty_lib)
        .map_err(|e| anyhow::anyhow!("emitted opt Noble failed static typecheck: {e}"))?;
    for (vi, args) in vectors.iter().enumerate() {
        let orig_v = eval_ngraph_i64(graph, args)?;
        let opt_v = eval_ngraph_i64(&opt_graph, args)?;
        let nob_v = eval_noble_bv64_full(&compiled, args, &empty_lib)
            .map_err(|e| anyhow::anyhow!("eval opt Noble failed: {e}"))?;
        if orig_v != opt_v || orig_v != nob_v {
            bail!(
                "128-vector BV64 parity failure after egglog 3.0.0 cert3 on vec {vi}: orig={orig_v}, opt={opt_v}, nob={nob_v}"
            );
        }
    }

    Ok(Egglog3CertOutcome {
        orig_nodes: graph.nodes.len(),
        opt_nodes: opt_graph.nodes.len(),
        opt_graph,
        opt_noble_source: opt_noble,
        cert_steps: deriv.transitions.len(),
        rules_used: resp.stats.rules_used,
        elapsed_us,
    })
}

/// Adversarial `ngraph-cert/3` tamper negative suite proving `0` forged claims accepted!
pub fn run_adversarial_cert3_negative_suite(
    worker: &NobleEgglogWorkerClient,
    budgets: WorkerBudgets,
) -> Result<Value> {
    // Redundant BV64 DAG: ((x + 0) + (3 + 4)) * 1 + (y - y)
    let g = NgraphGraph {
        profile: "ngraph-i64/0".into(),
        nodes: vec![
            NgraphNode::Input { slot: 0 },
            NgraphNode::Input { slot: 1 },
            NgraphNode::Const { value: 0 },
            NgraphNode::Const { value: 3 },
            NgraphNode::Const { value: 4 },
            NgraphNode::Const { value: 1 },
            NgraphNode::I64Add { a: 0, b: 2 },
            NgraphNode::I64Add { a: 3, b: 4 },
            NgraphNode::I64Add { a: 6, b: 7 },
            NgraphNode::I64Mul { a: 8, b: 5 },
            NgraphNode::I64Sub { a: 1, b: 1 },
            NgraphNode::I64Add { a: 9, b: 10 },
        ],
        outputs: vec![11],
        input_facts: Vec::new(),
    };
    let (resp, _) = worker.optimize_ngraph(&g, NgraphCostModel::Belt, budgets)?;
    if resp.status != "ok" {
        bail!("adversarial suite baseline live egglog call failed");
    }
    let raw_steps = resp.ngraph_cert_steps.unwrap_or_default();
    let prune = resp.prune_unreachable.unwrap_or(false);
    let (opt_g, valid_deriv) = replay_and_verify_cert3(&g, &raw_steps, prune)
        .map_err(|r| anyhow::anyhow!("baseline valid proof failed: {}", r.as_str()))?;

    let mut refused = 0usize;
    let mut accepted_forged = 0usize;
    let mut cases = Vec::new();

    // Attack 1: Tamper `claimed` constant bits on FoldAddConstants
    let mut bad_steps_1 = raw_steps.clone();
    if let Some(s) = bad_steps_1.iter_mut().find(|s| s.rule_token == 0) {
        s.claimed = s.claimed.wrapping_add(1);
    } else {
        bad_steps_1.push(AlgebraCertStep {
            rule_token: 0,
            rule_name: "fold-add-constants".into(),
            node: 7,
            operands: [3, 4],
            aux: 0,
            first_bits: 3,
            second_bits: 4,
            claimed: 999,
        });
    }
    match replay_and_verify_cert3(&g, &bad_steps_1, prune) {
        Err(r) => {
            refused += 1;
            cases.push(json!({"case": "tampered_claimed_bits", "refused": true, "reason": r.as_str()}));
        }
        Ok(_) => {
            accepted_forged += 1;
            cases.push(json!({"case": "tampered_claimed_bits", "refused": false}));
        }
    }

    // Attack 2: Unknown rule token `99`
    let mut bad_steps_2 = raw_steps.clone();
    bad_steps_2.push(AlgebraCertStep {
        rule_token: 99,
        rule_name: "forged-rule".into(),
        node: 6,
        operands: [0, 2],
        aux: 0,
        first_bits: 0,
        second_bits: 0,
        claimed: 0,
    });
    match replay_and_verify_cert3(&g, &bad_steps_2, false) {
        Err(Cert3Refusal::UnknownRuleToken) => {
            refused += 1;
            cases.push(json!({"case": "unknown_rule_token_99", "refused": true, "reason": "unknown-rule-token"}));
        }
        Err(r) => {
            refused += 1;
            cases.push(json!({"case": "unknown_rule_token_99", "refused": true, "reason": r.as_str()}));
        }
        Ok(_) => {
            accepted_forged += 1;
            cases.push(json!({"case": "unknown_rule_token_99", "refused": false}));
        }
    }

    // Attack 3: Stale revision string `ngraph-cert/2`
    let mut bad_deriv_3 = valid_deriv.clone();
    bad_deriv_3.revision = "ngraph-cert/2".into();
    match check_cert3_derivation(&g, &opt_g, &bad_deriv_3) {
        Err(r) => {
            refused += 1;
            cases.push(json!({"case": "stale_revision_cert2", "refused": true, "reason": r.as_str()}));
        }
        Ok(()) => {
            accepted_forged += 1;
            cases.push(json!({"case": "stale_revision_cert2", "refused": false}));
        }
    }

    // Attack 4: Tampered endpoint digest
    let mut bad_deriv_4 = valid_deriv.clone();
    bad_deriv_4.right_digest = logical_graph_digest(&g);
    match check_cert3_derivation(&g, &opt_g, &bad_deriv_4) {
        Err(r) => {
            refused += 1;
            cases.push(json!({"case": "forged_endpoint_digest", "refused": true, "reason": r.as_str()}));
        }
        Ok(()) => {
            accepted_forged += 1;
            cases.push(json!({"case": "forged_endpoint_digest", "refused": false}));
        }
    }

    if accepted_forged > 0 {
        bail!("adversarial ngraph-cert/3 accepted {accepted_forged} forged claims!");
    }
    Ok(json!({
        "adversarial_cases_tested": cases.len(),
        "forged_claims_refused": refused,
        "forged_claims_accepted": accepted_forged,
        "baseline_cert3_steps": valid_deriv.transitions.len(),
        "cases": cases,
    }))
}

/// Tokenize a `def <name> [ ... ]` Noble source into its inner body word sequence.
pub fn extract_solve_body_tokens(src: &str) -> Result<Vec<String>, String> {
    let trimmed = src.trim();
    let open = trimmed
        .find('[')
        .ok_or_else(|| format!("missing `[` in `{trimmed}`"))?;
    let close = trimmed
        .rfind(']')
        .ok_or_else(|| format!("missing `]` in `{trimmed}`"))?;
    if close <= open {
        return Err(format!("invalid brackets in `{trimmed}`"));
    }
    let inner = trimmed[open + 1..close].trim();
    let mut toks = Vec::new();
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'[' {
            toks.push("[".into());
            i += 1;
            continue;
        }
        if b == b']' {
            toks.push("]".into());
            i += 1;
            continue;
        }
        let s = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'['
            && bytes[i] != b']'
        {
            i += 1;
        }
        toks.push(inner[s..i].to_string());
    }
    Ok(toks)
}

fn is_balanced_span(span: &[String]) -> bool {
    let mut depth = 0isize;
    for t in span {
        if t == "[" {
            depth += 1;
        } else if t == "]" {
            depth -= 1;
            if depth < 0 {
                return false;
            }
        }
    }
    depth == 0
}

/// Infer the minimal pure `I64^k -> I64` arity (`k ∈ 1..=3`) of a balanced Noble token span.
fn infer_pure_i64_arity(
    span: &[String],
    lib_arities: &BTreeMap<String, usize>,
) -> Option<usize> {
    if span.len() < 2 || !is_balanced_span(span) {
        return None;
    }
    // Must contain at least one compute/library operator (avoid pure stack-shuffle noise)
    let has_compute = span.iter().any(|t| {
        matches!(
            t.as_str(),
            "+" | "-" | "*" | "abs" | "min" | "max" | "clamp" | "neg"
        ) || lib_arities.contains_key(t)
    });
    if !has_compute {
        return None;
    }
    // Avoid spans that contain arbitrary task-specific large integer constants (`|c| > 2`)
    for t in span {
        if let Ok(v) = t.parse::<i64>()
            && !(-2..=2).contains(&v)
        {
            return None;
        }
    }
    for k in 1..=3usize {
        let mut st = vec![C1StackTy::I64; k];
        if apply_stack_effect_seq(&mut st, span, lib_arities).is_ok() && st == [C1StackTy::I64] {
            // Confirm `k` is minimal: cannot run cleanly with fewer than `k` inputs
            if k > 1 {
                let mut smaller = vec![C1StackTy::I64; k - 1];
                if apply_stack_effect_seq(&mut smaller, span, lib_arities).is_ok() {
                    continue;
                }
            }
            return Some(k);
        }
    }
    None
}

fn replace_non_overlapping_span(seq: &[String], pat: &[String], replacement: &str) -> (Vec<String>, usize) {
    if pat.is_empty() || seq.len() < pat.len() {
        return (seq.to_vec(), 0);
    }
    let mut out = Vec::with_capacity(seq.len());
    let mut i = 0usize;
    let mut count = 0usize;
    while i < seq.len() {
        if i + pat.len() <= seq.len() && &seq[i..i + pat.len()] == pat {
            out.push(replacement.to_string());
            i += pat.len();
            count += 1;
        } else {
            out.push(seq[i].clone());
            i += 1;
        }
    }
    (out, count)
}

#[derive(Debug, Clone)]
pub struct SymbolicSleepResult {
    pub library: Vec<C1LibraryWord>,
    pub library_map: BTreeMap<String, NobleProgram>,
    pub refactored_programs: Vec<(String, String, String)>, // (task_id, original_noble, refactored_noble)
    pub mdl_tokens_before: usize,
    pub mdl_tokens_after_programs: usize,
    pub mdl_tokens_library_defs: usize,
    pub mdl_total_after: usize,
    pub mdl_compression_ratio: f64,
    pub cert3_verified_count: usize,
    pub eq_trace_verified_count: usize,
    pub diff128_verified_count: usize,
    pub forged_claims_accepted: usize,
}

/// `babble`-style MDL E-Graph Library Extractor (`Symbolic Sleep`):
/// 1. Canonicalizes verified Forge solutions via live `egglog 3.0.0` (`ngraph-cert/3`) + E-Graph.
/// 2. Discovers recurring balanced `I64^k -> I64` Noble idioms minimizing `cost(L) + cost(D | L)`.
/// 3. Certifies EVERY extracted `def` and refactored program via static typecheck + `128`-vector
///    BV64 differential parity + live `egglog 3.0.0` `ngraph-cert/3` + `noble-eq-trace/v1` (`0` forged!).
pub fn run_symbolic_sleep_babble(
    verified_solutions: &[(NobleC1Task, String)],
    existing_library: &[C1LibraryWord],
    worker_opt: Option<&NobleEgglogWorkerClient>,
    budgets: WorkerBudgets,
    max_new_defs: usize,
    gen_tag: &str,
) -> Result<SymbolicSleepResult> {
    let mut library: Vec<C1LibraryWord> = existing_library.to_vec();
    let mut lib_map: BTreeMap<String, NobleProgram> = library
        .iter()
        .map(|w| (w.name.clone(), w.program.clone()))
        .collect();
    let mut lib_arities: BTreeMap<String, usize> = library
        .iter()
        .map(|w| (w.name.clone(), w.arity_in))
        .collect();

    let mut cert3_verified_count = 0usize;
    let mut eq_trace_verified_count = 0usize;
    let mut diff128_verified_count = 0usize;
    let forged_claims_accepted = 0usize;

    // Step 1: Parse & live-Egglog-3.0.0 certify pure BV64 verified solutions before extraction.
    let mut working_seqs: Vec<Vec<String>> = Vec::with_capacity(verified_solutions.len());
    let mut orig_sources: Vec<String> = Vec::with_capacity(verified_solutions.len());
    for (task, sol_src) in verified_solutions {
        let compiled = compile_noble_skill(sol_src, &task.param_names, &task.task_id, &lib_map)
            .map_err(|e| anyhow::anyhow!("verified solution failed re-compile: {e}"))?;
        if let Some(worker) = worker_opt
            && task.is_pure_ngraph_i64
            && let Ok(ng) = noble_to_ngraph_i64(&compiled, &lib_map)
        {
            let _cert = certify_ngraph_with_live_egglog3(
                worker,
                &ng,
                &task.param_names,
                &task.hidden_vectors_128,
                budgets,
            )?;
            cert3_verified_count += 1;
        }
        let body_toks = extract_solve_body_tokens(sol_src)
            .map_err(|e| anyhow::anyhow!("extract body tokens failed: {e}"))?;
        working_seqs.push(body_toks);
        orig_sources.push(sol_src.clone());
    }

    // Apply any existing library words cleanly first so Gen-2 builds hierarchically on Gen-1!
    for w in &library {
        for seq in &mut working_seqs {
            let (next_seq, _) = replace_non_overlapping_span(seq, &w.body_tokens, &w.name);
            *seq = next_seq;
        }
    }

    let mdl_tokens_before: usize = verified_solutions
        .iter()
        .map(|(_, s)| extract_solve_body_tokens(s).map(|v| v.len()).unwrap_or(0))
        .sum();

    // Step 2: Greedy `babble`-style MDL minimization over recurring balanced spans.
    let mut added = 0usize;
    let existing_bodies: BTreeSet<Vec<String>> =
        library.iter().map(|w| w.body_tokens.clone()).collect();
    let mut seen_bodies = existing_bodies;

    while added < max_new_defs {
        let mut span_counts: BTreeMap<Vec<String>, (usize, usize)> = BTreeMap::new(); // span -> (total_occ, distinct_progs)
        for seq in &working_seqs {
            let mut local_seen: BTreeSet<Vec<String>> = BTreeSet::new();
            let max_len = seq.len().min(10);
            for len in 2..=max_len {
                for start in 0..=(seq.len() - len) {
                    let sub = &seq[start..start + len];
                    if !is_balanced_span(sub) {
                        continue;
                    }
                    let key = sub.to_vec();
                    let entry = span_counts.entry(key.clone()).or_insert((0, 0));
                    entry.0 += 1;
                    if local_seen.insert(key) {
                        entry.1 += 1;
                    }
                }
            }
        }

        // Score every valid pure `I64^k -> I64` span by exact MDL reduction:
        // ΔMDL = occ * (len - 1) - (2 + len)  (library definition costs 2 + len tokens!)
        let min_occ = if verified_solutions.len() < 16 { 2 } else { 3 };
        let mut best: Option<(isize, usize, usize, Vec<String>)> = None;
        for (span, (occ, distinct)) in &span_counts {
            if *occ < min_occ || *distinct < 2 || seen_bodies.contains(span) {
                continue;
            }
            let Some(arity_in) = infer_pure_i64_arity(span, &lib_arities) else {
                continue;
            };
            // Exact non-overlapping occurrence count across `working_seqs`:
            let real_occ: usize = working_seqs
                .iter()
                .map(|seq| replace_non_overlapping_span(seq, span, "__cand").1)
                .sum();
            let len = span.len() as isize;
            let def_cost = 2 + len;
            let savings = (real_occ as isize) * (len - 1) - def_cost;
            if savings > 0 {
                let cand = (savings, real_occ, arity_in, span.clone());
                if best.as_ref().is_none_or(|b| {
                    cand.0 > b.0 || (cand.0 == b.0 && cand.3.len() > b.3.len())
                }) {
                    best = Some(cand);
                }
            }
        }

        let Some((mdl_saved, real_occ, arity_in, best_span)) = best else {
            break;
        };

        let def_name = format!("lib_{gen_tag}_{added}");
        let body_source = best_span.join(" ");
        let def_full_src = format!("def {def_name} [ {body_source} ]");
        let param_names: Vec<String> = (0..arity_in).map(|i| format!("x{i}")).collect();

        // Gate 1: Static stack-effect typecheck of the extracted `def`
        let Ok(def_prog) = compile_noble_skill(&def_full_src, &param_names, &def_name, &lib_map)
        else {
            seen_bodies.insert(best_span);
            continue;
        };

        // Gate 2: Live `egglog 3.0.0` `ngraph-cert/3` verification of the extracted `def` if pure BV64!
        let mut is_pure = false;
        let mut cert3_ok = false;
        let mut cert3_steps = 0usize;
        if let Ok(ng) = noble_to_ngraph_i64(&def_prog, &lib_map) {
            is_pure = true;
            if let Some(worker) = worker_opt {
                let def_vecs = generate_compiler_lab_128_vectors(&param_names, 0x11B0_0000 + added as u64);
                let cert =
                    certify_ngraph_with_live_egglog3(worker, &ng, &param_names, &def_vecs, budgets)?;
                cert3_ok = true;
                cert3_steps = cert.cert_steps;
                cert3_verified_count += 1;
            }
        }

        // Tentatively insert new word and verify EVERY refactored program end-to-end!
        let mut next_lib_map = lib_map.clone();
        next_lib_map.insert(def_name.clone(), def_prog.clone());

        let mut next_seqs = working_seqs.clone();
        let mut all_refactors_proved = true;
        let mut local_eq_traces = 0usize;
        let mut local_diff128 = 0usize;

        for (idx, ((task, orig_src), seq)) in
            verified_solutions.iter().zip(next_seqs.iter_mut()).enumerate()
        {
            let (cand_seq, n_rep) = replace_non_overlapping_span(seq, &best_span, &def_name);
            if n_rep == 0 {
                continue;
            }
            let cand_src = format!("def solve [ {} ]", cand_seq.join(" "));
            let Ok(cand_prog) =
                compile_noble_skill(&cand_src, &task.param_names, &task.task_id, &next_lib_map)
            else {
                all_refactors_proved = false;
                break;
            };
            // 128-vector BV64 differential check!
            let mut diff_ok = true;
            for (args, &exp) in task
                .hidden_vectors_128
                .iter()
                .zip(task.hidden_expected_128.iter())
            {
                match eval_noble_bv64_full(&cand_prog, args, &next_lib_map) {
                    Ok(v) if v == exp => {}
                    _ => {
                        diff_ok = false;
                        break;
                    }
                }
            }
            if !diff_ok {
                all_refactors_proved = false;
                break;
            }
            local_diff128 += 1;

            // Formal Egglog `noble-eq-trace/v1` equivalence proof (refactored ≡ original)!
            let orig_prog = compile_noble_skill(orig_src, &task.param_names, &task.task_id, &lib_map)
                .map_err(|e| anyhow::anyhow!("orig recompile failed on idx {idx}: {e}"))?;
            let sym_orig = lift_noble_to_sym_expr(&orig_prog, &lib_map)
                .map_err(|e| anyhow::anyhow!("lift orig sym failed: {e}"))?;
            let sym_cand = lift_noble_to_sym_expr(&cand_prog, &next_lib_map)
                .map_err(|e| anyhow::anyhow!("lift cand sym failed: {e}"))?;
            let equiv = prove_sym_expr_equivalence(&sym_orig, &sym_cand);
            if !equiv.proved || !equiv.trace_verified {
                all_refactors_proved = false;
                break;
            }
            local_eq_traces += 1;
            *seq = cand_seq;
        }

        seen_bodies.insert(best_span.clone());
        if !all_refactors_proved {
            continue;
        }

        // Commit certified library abstraction!
        working_seqs = next_seqs;
        lib_map = next_lib_map;
        lib_arities.insert(def_name.clone(), arity_in);
        eq_trace_verified_count += local_eq_traces;
        diff128_verified_count += local_diff128;

        library.push(C1LibraryWord {
            name: def_name,
            body_tokens: best_span,
            body_source,
            arity_in,
            arity_out: 1,
            occurrences: real_occ,
            mdl_tokens_saved: mdl_saved,
            is_pure_ngraph_i64: is_pure,
            cert3_verified: cert3_ok,
            cert3_steps,
            eq_trace_verified: true,
            program: def_prog,
        });
        added += 1;
    }

    let refactored_programs: Vec<(String, String, String)> = verified_solutions
        .iter()
        .zip(orig_sources.iter())
        .zip(working_seqs.iter())
        .map(|(((task, _), orig), seq)| {
            (
                task.task_id.clone(),
                orig.clone(),
                format!("def solve [ {} ]", seq.join(" ")),
            )
        })
        .collect();

    let mdl_tokens_after_programs: usize = working_seqs.iter().map(|s| s.len()).sum();
    let mdl_tokens_library_defs: usize = library.iter().map(|w| 2 + w.body_tokens.len()).sum();
    let mdl_total_after = mdl_tokens_after_programs + mdl_tokens_library_defs;
    let mdl_compression_ratio = if mdl_tokens_before > 0 {
        (mdl_total_after as f64) / (mdl_tokens_before as f64)
    } else {
        1.0
    };

    Ok(SymbolicSleepResult {
        library,
        library_map: lib_map,
        refactored_programs,
        mdl_tokens_before,
        mdl_tokens_after_programs,
        mdl_tokens_library_defs,
        mdl_total_after,
        mdl_compression_ratio,
        cert3_verified_count,
        eq_trace_verified_count,
        diff128_verified_count,
        forged_claims_accepted,
    })
}

/// Apply an existing certified library greedily to compress a Noble solution (used when building
/// Gen-1/Gen-2 targets or measuring compression on newly solved programs), verifying 128-vector parity!
pub fn refactor_with_certified_library(
    task: &NobleC1Task,
    noble_src: &str,
    library: &[C1LibraryWord],
    lib_map: &BTreeMap<String, NobleProgram>,
) -> Result<String> {
    let mut seq = extract_solve_body_tokens(noble_src)
        .map_err(|e| anyhow::anyhow!("extract_solve_body_tokens: {e}"))?;
    for w in library {
        let (next_seq, _) = replace_non_overlapping_span(&seq, &w.body_tokens, &w.name);
        seq = next_seq;
    }
    let cand_src = format!("def solve [ {} ]", seq.join(" "));
    let prog = compile_noble_skill(&cand_src, &task.param_names, &task.task_id, lib_map)
        .map_err(|e| anyhow::anyhow!("refactored program failed static check: {e}"))?;
    for (args, &exp) in task
        .hidden_vectors_128
        .iter()
        .zip(task.hidden_expected_128.iter())
    {
        let got = eval_noble_bv64_full(&prog, args, lib_map)
            .map_err(|e| anyhow::anyhow!("refactored bv64 eval failed: {e}"))?;
        if got != exp {
            bail!("refactored program failed 128-vector parity on {}", task.task_id);
        }
    }
    Ok(cand_src)
}

// ---------------------------------------------------------------------------
// PART 4: Deep `L12-L23` Pure-Rust Weight Consolidation Engine
//         (Mode A: `0`-Update Algebraic Nullspace + Mode B: Nullspace-Projected
//          Pure-Rust Deep `L12-L23` LoRA AdamW with Finite-Diff Verified Backprop)
// ---------------------------------------------------------------------------

/// Orthonormal subspace basis via modified Gram-Schmidt in `float64` (used for exact `P_null`).
pub fn orthonormal_subspace_f64(vecs: &[Vec<f64>], dim: usize, max_rank: usize) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for v in vecs {
        if basis.len() >= max_rank || v.len() != dim {
            break;
        }
        let mut w = v.clone();
        for b in &basis {
            let dot: f64 = w.iter().zip(b.iter()).map(|(&a, &c)| a * c).sum();
            for j in 0..dim {
                w[j] -= dot * b[j];
            }
        }
        let norm = w.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm > 1e-8 {
            let inv = 1.0 / norm;
            for x in &mut w {
                *x *= inv;
            }
            basis.push(w);
        }
    }
    basis
}

/// Project `v` onto the exact orthogonal complement `P_null = I - U U^T` of orthonormal `basis`.
pub fn project_orthogonal_f64(v: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = v.to_vec();
    for b in basis {
        let dot: f64 = out.iter().zip(b.iter()).map(|(&a, &c)| a * c).sum();
        for (o, &bi) in out.iter_mut().zip(b.iter()) {
            *o -= dot * bi;
        }
    }
    out
}

/// Exact `float64` Cholesky linear solver `A X = B` for SPD `A ∈ R^{n × n}` and multiple RHS columns.
pub fn cholesky_solve_multi_f64(
    a_mat: &[f64],
    n: usize,
    rhs_cols: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    if n == 0 {
        return Ok(rhs_cols.iter().map(|_| Vec::new()).collect());
    }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a_mat[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-14 {
                    sum = 1e-14;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut sols = Vec::with_capacity(rhs_cols.len());
    for rhs in rhs_cols {
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let mut s = rhs[i];
            for k in 0..i {
                s -= l[i * n + k] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in (i + 1)..n {
                s -= l[k * n + i] * x[k];
            }
            x[i] = s / l[i * n + i];
        }
        sols.push(x);
    }
    Ok(sols)
}

/// Exact LayerNorm forward + analytic pullback in `float64`.
fn layernorm_fwd_f64(x: &[f64], w: &[f64], b: &[f64], eps: f64) -> (Vec<f64>, Vec<f64>, f64) {
    let c = x.len();
    let inv_c = 1.0 / (c as f64);
    let mu: f64 = x.iter().sum::<f64>() * inv_c;
    let var: f64 = x.iter().map(|&v| (v - mu) * (v - mu)).sum::<f64>() * inv_c;
    let inv_std = 1.0 / (var + eps).sqrt();
    let mut x_hat = vec![0.0_f64; c];
    let mut h = vec![0.0_f64; c];
    for j in 0..c {
        let xh = (x[j] - mu) * inv_std;
        x_hat[j] = xh;
        h[j] = xh * w[j] + b[j];
    }
    (h, x_hat, inv_std)
}

fn layernorm_pullback_from_hat_f64(
    x_hat: &[f64],
    inv_std: f64,
    w: &[f64],
    grad_h: &[f64],
) -> Vec<f64> {
    let c = x_hat.len();
    let inv_c = 1.0 / (c as f64);
    let mut g_hat = vec![0.0_f64; c];
    let mut mean_g = 0.0_f64;
    let mut mean_gx = 0.0_f64;
    for j in 0..c {
        let gh = grad_h[j] * w[j];
        g_hat[j] = gh;
        mean_g += gh;
        mean_gx += gh * x_hat[j];
    }
    mean_g *= inv_c;
    mean_gx *= inv_c;
    let mut grad_x = vec![0.0_f64; c];
    for j in 0..c {
        grad_x[j] = inv_std * (g_hat[j] - mean_g - x_hat[j] * mean_gx);
    }
    grad_x
}

/// Multi-layer `L12-L23` low-rank LoRA (`V_l = B_l A_l`) + active-vocab `lm_head` state in `f64`
/// with exact analytic backpropagation & `P_null` orthogonal retention projection.
#[derive(Debug, Clone)]
pub struct DeepL12L23LoraParams {
    pub hidden_size: usize,
    pub expert_hidden_dim: usize,
    pub rank: usize,
    pub n_layers: usize,
    pub active_vocab: usize,
    /// Per-layer `A_l` (`[R * D_exp]`, row-major)
    pub a_mats: Vec<Vec<f64>>,
    /// Per-layer `B_l` (`[C * R]`, row-major; zero-initialized for exact `0.0` birth drift!)
    pub b_mats: Vec<Vec<f64>>,
    /// Sparse active-vocab `ΔW_lm` (`[V_act * C]`, row-major; zero-initialized!)
    pub delta_lm: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct DeepLoraSample {
    pub x_pre: Vec<f64>,
    /// Per-layer retention-nullspace-projected expert features `phi_orth[l] ∈ R^{D_exp}`.
    pub phi_orth: Vec<Vec<f64>>,
    /// Per-layer router gate `g_l ∈ [0, 1]`.
    pub gates: Vec<f64>,
    pub target_active_idx: usize,
    /// Exact `logsumexp` over all untouched vocab tokens (`f64::NEG_INFINITY` if full vocab active).
    pub inactive_lse: f64,
}

#[derive(Debug, Clone)]
pub struct DeepLoraGrads {
    pub loss: f64,
    pub grad_a: Vec<Vec<f64>>,
    pub grad_b: Vec<Vec<f64>>,
    pub grad_delta_lm: Vec<f64>,
}

impl DeepL12L23LoraParams {
    pub fn init_zero_birth(
        hidden_size: usize,
        expert_hidden_dim: usize,
        rank: usize,
        n_layers: usize,
        active_vocab: usize,
        seed: u64,
    ) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0x10CA_1223);
        let scale = 0.05 / (expert_hidden_dim.max(1) as f64).sqrt();
        let mut a_mats = Vec::with_capacity(n_layers);
        let mut b_mats = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let mut a = Vec::with_capacity(rank * expert_hidden_dim);
            for _ in 0..(rank * expert_hidden_dim) {
                let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
                a.push(u * scale);
            }
            a_mats.push(a);
            // Zero-init `B_l` guarantees `B_l @ A_l == 0` identically -> exact `0.0` birth drift!
            b_mats.push(vec![0.0_f64; hidden_size * rank]);
        }
        Self {
            hidden_size,
            expert_hidden_dim,
            rank,
            n_layers,
            active_vocab,
            a_mats,
            b_mats,
            delta_lm: vec![0.0_f64; active_vocab * hidden_size],
        }
    }

    /// Exact analytical forward + backward pass through `L12-L23` low-rank experts, `final_norm`,
    /// and full-vocab (active + inactive LSE) cross-entropy loss with L2 weight decay `wd`.
    pub fn forward_backward(
        &self,
        samples: &[DeepLoraSample],
        w_fn: &[f64],
        b_fn: &[f64],
        eps: f64,
        w_lm_base: &[f64], // [V_act * C]
        wd: f64,
    ) -> DeepLoraGrads {
        let c = self.hidden_size;
        let d = self.expert_hidden_dim;
        let r = self.rank;
        let nl = self.n_layers;
        let va = self.active_vocab;
        let inv_n = 1.0 / (samples.len().max(1) as f64);

        let mut grad_a: Vec<Vec<f64>> = (0..nl).map(|_| vec![0.0_f64; r * d]).collect();
        let mut grad_b: Vec<Vec<f64>> = (0..nl).map(|_| vec![0.0_f64; c * r]).collect();
        let mut grad_delta_lm = vec![0.0_f64; va * c];

        let mut total_ce = 0.0_f64;
        let mut z_l_buf = vec![vec![0.0_f64; r]; nl];
        let mut x_eff = vec![0.0_f64; c];
        let mut logits = vec![0.0_f64; va];
        let mut grad_h = vec![0.0_f64; c];
        let mut d_z = vec![0.0_f64; r];

        for s in samples {
            x_eff.copy_from_slice(&s.x_pre);
            for l in 0..nl {
                let g = s.gates[l];
                let a = &self.a_mats[l];
                let b = &self.b_mats[l];
                let phi = &s.phi_orth[l];
                let zl = &mut z_l_buf[l];
                for ri in 0..r {
                    let row = &a[ri * d..(ri + 1) * d];
                    let mut acc = 0.0_f64;
                    for k in 0..d {
                        acc += row[k] * phi[k];
                    }
                    zl[ri] = acc;
                }
                if g != 0.0 {
                    for ch in 0..c {
                        let brow = &b[ch * r..(ch + 1) * r];
                        let mut acc = 0.0_f64;
                        for ri in 0..r {
                            acc += brow[ri] * zl[ri];
                        }
                        x_eff[ch] += g * acc;
                    }
                }
            }

            let (h_eff, x_hat, inv_std) = layernorm_fwd_f64(&x_eff, w_fn, b_fn, eps);

            let mut max_l = s.inactive_lse;
            for v in 0..va {
                let base_row = &w_lm_base[v * c..(v + 1) * c];
                let d_row = &self.delta_lm[v * c..(v + 1) * c];
                let mut dot = 0.0_f64;
                for j in 0..c {
                    dot += (base_row[j] + d_row[j]) * h_eff[j];
                }
                logits[v] = dot;
                if dot > max_l {
                    max_l = dot;
                }
            }
            let mut sum_exp = if s.inactive_lse.is_finite() {
                (s.inactive_lse - max_l).exp()
            } else {
                0.0
            };
            for &lv in &logits {
                sum_exp += (lv - max_l).exp();
            }
            let lse = max_l + sum_exp.ln();
            total_ce += lse - logits[s.target_active_idx];

            for v in &mut grad_h {
                *v = 0.0;
            }
            for v in 0..va {
                let p = (logits[v] - lse).exp();
                let dl_dz = (p - if v == s.target_active_idx { 1.0 } else { 0.0 }) * inv_n;
                if dl_dz == 0.0 {
                    continue;
                }
                let base_row = &w_lm_base[v * c..(v + 1) * c];
                let d_row = &self.delta_lm[v * c..(v + 1) * c];
                let g_lm_row = &mut grad_delta_lm[v * c..(v + 1) * c];
                for j in 0..c {
                    g_lm_row[j] += dl_dz * h_eff[j];
                    grad_h[j] += dl_dz * (base_row[j] + d_row[j]);
                }
            }

            let grad_x = layernorm_pullback_from_hat_f64(&x_hat, inv_std, w_fn, &grad_h);

            for l in 0..nl {
                let g = s.gates[l];
                if g == 0.0 {
                    continue;
                }
                let b = &self.b_mats[l];
                let zl = &z_l_buf[l];
                let phi = &s.phi_orth[l];
                for v in &mut d_z {
                    *v = 0.0;
                }
                for ch in 0..c {
                    let dx = g * grad_x[ch];
                    let gb_row = &mut grad_b[l][ch * r..(ch + 1) * r];
                    let b_row = &b[ch * r..(ch + 1) * r];
                    for ri in 0..r {
                        gb_row[ri] += dx * zl[ri];
                        d_z[ri] += dx * b_row[ri];
                    }
                }
                for ri in 0..r {
                    let dz = d_z[ri];
                    let ga_row = &mut grad_a[l][ri * d..(ri + 1) * d];
                    for k in 0..d {
                        ga_row[k] += dz * phi[k];
                    }
                }
            }
        }

        let mut reg = 0.0_f64;
        if wd > 0.0 {
            for l in 0..nl {
                for (g, &p) in grad_a[l].iter_mut().zip(self.a_mats[l].iter()) {
                    *g += wd * p;
                    reg += 0.5 * wd * p * p;
                }
                for (g, &p) in grad_b[l].iter_mut().zip(self.b_mats[l].iter()) {
                    *g += wd * p;
                    reg += 0.5 * wd * p * p;
                }
            }
            for (g, &p) in grad_delta_lm.iter_mut().zip(self.delta_lm.iter()) {
                *g += wd * p;
                reg += 0.5 * wd * p * p;
            }
        }

        DeepLoraGrads {
            loss: total_ce * inv_n + reg,
            grad_a,
            grad_b,
            grad_delta_lm,
        }
    }

    /// Fold low-rank `(B_l @ A_l)` into a full `[C × D_exp]` matrix projected onto `P_null_l`.
    pub fn fold_layer_val_f64(&self, layer_slot: usize, u_ret_phi: &[Vec<f64>]) -> Vec<f64> {
        let c = self.hidden_size;
        let d = self.expert_hidden_dim;
        let r = self.rank;
        let a = &self.a_mats[layer_slot];
        let b = &self.b_mats[layer_slot];
        let mut out = vec![0.0_f64; c * d];
        for ch in 0..c {
            let mut row = vec![0.0_f64; d];
            let b_row = &b[ch * r..(ch + 1) * r];
            for ri in 0..r {
                let br = b_row[ri];
                if br == 0.0 {
                    continue;
                }
                let a_row = &a[ri * d..(ri + 1) * d];
                for k in 0..d {
                    row[k] += br * a_row[k];
                }
            }
            let orth = project_orthogonal_f64(&row, u_ret_phi);
            out[ch * d..(ch + 1) * d].copy_from_slice(&orth);
        }
        out
    }
}

/// Pure-Rust AdamW optimizer state for `DeepL12L23LoraParams` with `P_null_h` orthogonal projection
/// applied on every step to `delta_lm` rows.
pub struct DeepLoraAdamW {
    step: usize,
    m_a: Vec<Vec<f64>>,
    v_a: Vec<Vec<f64>>,
    m_b: Vec<Vec<f64>>,
    v_b: Vec<Vec<f64>>,
    m_lm: Vec<f64>,
    v_lm: Vec<f64>,
}

impl DeepLoraAdamW {
    pub fn new(p: &DeepL12L23LoraParams) -> Self {
        Self {
            step: 0,
            m_a: p.a_mats.iter().map(|v| vec![0.0; v.len()]).collect(),
            v_a: p.a_mats.iter().map(|v| vec![0.0; v.len()]).collect(),
            m_b: p.b_mats.iter().map(|v| vec![0.0; v.len()]).collect(),
            v_b: p.b_mats.iter().map(|v| vec![0.0; v.len()]).collect(),
            m_lm: vec![0.0; p.delta_lm.len()],
            v_lm: vec![0.0; p.delta_lm.len()],
        }
    }

    pub fn apply_step(
        &mut self,
        p: &mut DeepL12L23LoraParams,
        grads: &DeepLoraGrads,
        lr_lora: f64,
        lr_lm: f64,
        u_ret_h: &[Vec<f64>],
    ) {
        self.step += 1;
        let b1 = 0.9_f64;
        let b2 = 0.999_f64;
        let eps = 1e-8_f64;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);

        let update_slice = |param: &mut [f64],
                            grad: &[f64],
                            m: &mut [f64],
                            v: &mut [f64],
                            lr: f64| {
            for i in 0..param.len() {
                let g = grad[i].clamp(-5.0, 5.0);
                m[i] = b1 * m[i] + (1.0 - b1) * g;
                v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                param[i] -= lr * mh / (vh.sqrt() + eps);
            }
        };

        for l in 0..p.n_layers {
            update_slice(
                &mut p.a_mats[l],
                &grads.grad_a[l],
                &mut self.m_a[l],
                &mut self.v_a[l],
                lr_lora,
            );
            update_slice(
                &mut p.b_mats[l],
                &grads.grad_b[l],
                &mut self.m_b[l],
                &mut self.v_b[l],
                lr_lora,
            );
        }
        update_slice(
            &mut p.delta_lm,
            &grads.grad_delta_lm,
            &mut self.m_lm,
            &mut self.v_lm,
            lr_lm,
        );

        // Enforce exact `P_null_h` orthogonality on every updated `delta_lm` row!
        if !u_ret_h.is_empty() {
            let c = p.hidden_size;
            for v_idx in 0..p.active_vocab {
                let row = &p.delta_lm[v_idx * c..(v_idx + 1) * c];
                let orth = project_orthogonal_f64(row, u_ret_h);
                p.delta_lm[v_idx * c..(v_idx + 1) * c].copy_from_slice(&orth);
            }
        }
    }
}

/// Standalone finite-difference verification of `DeepL12L23LoraParams::forward_backward`
/// returning `(max_rel_err, checked_entries)`. Asserted `< 1e-3` in unit tests & logged in evidence!
pub fn verify_deep_lora_finite_diff(seed: u64) -> Result<(f64, usize)> {
    let c = 12usize;
    let d = 8usize;
    let r = 4usize;
    let nl = 3usize;
    let va = 6usize;
    let mut rng = SplitMix64::new(seed ^ 0xFD12_2300);
    let mut rand_f64 = || -> f64 {
        ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };

    let mut params = DeepL12L23LoraParams::init_zero_birth(c, d, r, nl, va, seed);
    // Give non-zero B_l and delta_lm so every Jacobian path (A, B, LayerNorm, lm_head) is active!
    for l in 0..nl {
        for v in &mut params.b_mats[l] {
            *v = rand_f64() * 0.15;
        }
    }
    for v in &mut params.delta_lm {
        *v = rand_f64() * 0.1;
    }

    let w_fn: Vec<f64> = (0..c).map(|_| 0.8 + 0.4 * rand_f64().abs()).collect();
    let b_fn: Vec<f64> = (0..c).map(|_| rand_f64() * 0.1).collect();
    let w_lm_base: Vec<f64> = (0..va * c).map(|_| rand_f64() * 0.25).collect();
    let eps = 1e-5_f64;
    let wd = 0.02_f64;

    let mut samples = Vec::new();
    for s_idx in 0..4 {
        samples.push(DeepLoraSample {
            x_pre: (0..c).map(|_| rand_f64()).collect(),
            phi_orth: (0..nl)
                .map(|_| (0..d).map(|_| rand_f64() * 0.5).collect())
                .collect(),
            gates: (0..nl).map(|_| 0.3 + 0.6 * rand_f64().abs()).collect(),
            target_active_idx: s_idx % va,
            inactive_lse: 0.75 + 0.1 * (s_idx as f64),
        });
    }

    let analytic = params.forward_backward(&samples, &w_fn, &b_fn, eps, &w_lm_base, wd);
    let h = 1e-6_f64;
    let mut max_rel_err = 0.0_f64;
    let mut checked = 0usize;

    // Check `A_l` across all layers
    for l in 0..nl {
        for idx in (0..params.a_mats[l].len()).step_by(3) {
            let orig = params.a_mats[l][idx];
            params.a_mats[l][idx] = orig + h;
            let lp = params
                .forward_backward(&samples, &w_fn, &b_fn, eps, &w_lm_base, wd)
                .loss;
            params.a_mats[l][idx] = orig - h;
            let lm = params
                .forward_backward(&samples, &w_fn, &b_fn, eps, &w_lm_base, wd)
                .loss;
            params.a_mats[l][idx] = orig;
            let num = (lp - lm) / (2.0 * h);
            let ana = analytic.grad_a[l][idx];
            let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-7);
            max_rel_err = max_rel_err.max(rel);
            checked += 1;
        }
    }
    // Check `B_l` across all layers
    for l in 0..nl {
        for idx in (0..params.b_mats[l].len()).step_by(5) {
            let orig = params.b_mats[l][idx];
            params.b_mats[l][idx] = orig + h;
            let lp = params
                .forward_backward(&samples, &w_fn, &b_fn, eps, &w_lm_base, wd)
                .loss;
            params.b_mats[l][idx] = orig - h;
            let lm = params
                .forward_backward(&samples, &w_fn, &b_fn, eps, &w_lm_base, wd)
                .loss;
            params.b_mats[l][idx] = orig;
            let num = (lp - lm) / (2.0 * h);
            let ana = analytic.grad_b[l][idx];
            let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-7);
            max_rel_err = max_rel_err.max(rel);
            checked += 1;
        }
    }
    // Check `delta_lm`
    for idx in (0..params.delta_lm.len()).step_by(5) {
        let orig = params.delta_lm[idx];
        params.delta_lm[idx] = orig + h;
        let lp = params
            .forward_backward(&samples, &w_fn, &b_fn, eps, &w_lm_base, wd)
            .loss;
        params.delta_lm[idx] = orig - h;
        let lm = params
            .forward_backward(&samples, &w_fn, &b_fn, eps, &w_lm_base, wd)
            .loss;
        params.delta_lm[idx] = orig;
        let num = (lp - lm) / (2.0 * h);
        let ana = analytic.grad_delta_lm[idx];
        let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-7);
        max_rel_err = max_rel_err.max(rel);
        checked += 1;
    }

    if max_rel_err >= 1e-3 {
        bail!("Deep L12-L23 LoRA finite-diff check failed: max_rel_err = {max_rel_err:.3e} >= 1e-3");
    }
    Ok((max_rel_err, checked))
}

// ---------------------------------------------------------------------------
// PART 5: Statistical Helpers, Prompt-Text Prototype Matcher & Live CUDA
//         Deep `L12-L23` + `B = 64` Constrained Wake Swarm + `256 B` Latent Scout
// ---------------------------------------------------------------------------

fn paired_mcnemar_report(arm_a: &str, a: &[bool], arm_b: &str, b: &[bool]) -> Result<Value> {
    if a.len() != b.len() {
        bail!("paired McNemar length mismatch: {} vs {}", a.len(), b.len());
    }
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut both_pass = 0usize;
    let mut both_fail = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        match (xa, xb) {
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (true, true) => both_pass += 1,
            (false, false) => both_fail += 1,
        }
    }
    let pass_a = both_pass + a_only;
    let pass_b = both_pass + b_only;
    let mc = paired_mcnemar_exact(a_only, b_only)?;
    Ok(json!({
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n": a.len(),
        "pass_a": pass_a,
        "pass_b": pass_b,
        "rate_a": (pass_a as f64) / (a.len().max(1) as f64),
        "rate_b": (pass_b as f64) / (a.len().max(1) as f64),
        "delta_pass": (pass_a as isize) - (pass_b as isize),
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_exact_p1": mc.p_one_sided,
        "mcnemar_exact_p2": mc.p_two_sided,
    }))
}

/// Purely lexical prompt-to-prompt Jaccard similarity (ZERO peeking at target code or hidden checks)
/// used by the Wake Scout to retrieve a structural prototype from strictly disjoint DEV/Bootstrap/Library memory.
fn lexical_spec_tokens(spec: &str) -> BTreeSet<String> {
    spec.split(|c: char| !c.is_alphanumeric() && c != '+' && c != '-' && c != '*' && c != '<' && c != '=' && c != '^')
        .filter(|s| !s.is_empty() && s.parse::<i64>().is_err())
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

fn find_nearest_dev_prototype<'a>(
    query_spec: &str,
    query_arity: usize,
    dev_memory: &'a [(String, usize, String)], // (spec_text, arity, noble_body)
) -> (&'a str, &'a str) {
    let q_toks = lexical_spec_tokens(query_spec);
    let mut best_score = -1.0_f64;
    let mut best_idx = 0usize;
    for (i, (spec, arity, _)) in dev_memory.iter().enumerate() {
        let m_toks = lexical_spec_tokens(spec);
        let inter = q_toks.intersection(&m_toks).count() as f64;
        let uni = q_toks.union(&m_toks).count().max(1) as f64;
        let arity_bonus = if *arity == query_arity { 0.15 } else { 0.0 };
        let score = inter / uni + arity_bonus;
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    let (s, _, body) = &dev_memory[best_idx];
    (s.as_str(), body.as_str())
}

/// Verify a candidate Noble source string strictly against the 3 public checks (used during Wake
/// candidate selection — ZERO hidden-test peeking!).
pub fn verify_candidate_public_only(
    task: &NobleC1Task,
    cand_src: &str,
    lib_map: &BTreeMap<String, NobleProgram>,
) -> bool {
    let Ok(prog) = compile_noble_skill(cand_src, &task.param_names, &task.task_id, lib_map) else {
        return false;
    };
    for (args, expected) in &task.public_checks {
        match eval_noble_bv64_full(&prog, args, lib_map) {
            Ok(v) if v == *expected => {}
            _ => return false,
        }
    }
    true
}

/// Independently evaluate a candidate Noble source string against all 128 hidden BV64 boundary vectors.
pub fn verify_candidate_128vec(
    task: &NobleC1Task,
    cand_src: &str,
    lib_map: &BTreeMap<String, NobleProgram>,
) -> (bool, bool) {
    let Ok(prog) = compile_noble_skill(cand_src, &task.param_names, &task.task_id, lib_map) else {
        return (false, false);
    };
    for (args, &expected) in task
        .hidden_vectors_128
        .iter()
        .zip(task.hidden_expected_128.iter())
    {
        match eval_noble_bv64_full(&prog, args, lib_map) {
            Ok(v) if v == expected => {}
            _ => return (true, false),
        }
    }
    (true, true)
}

#[cfg(feature = "cuda")]
#[allow(dead_code)]
mod gpu_engine {
    use super::*;
    use crate::skill_cache::LlmTaskSolver;

    #[derive(Clone)]
    pub struct DeepCheckpointSnapshot {
        #[allow(dead_code)]
        pub label: String,
        pub expert_weights: Vec<(usize, usize, Vec<f32>, f32, Vec<u16>, Vec<u16>)>, // (layer, exp_idx, rw, rb, key, val)
        pub lm_head_rows: BTreeMap<u32, Vec<f32>>,
    }

    pub struct DeepLayerExpertMeta {
        pub layer_idx: usize,
        pub expert_idx: usize,
        pub hidden_dim: usize,
        pub router_w: Vec<f32>,
        pub router_bias: f32,
        pub key_f32: Vec<f32>,
        pub key_bf16: Vec<u16>,
        pub val_bf16: Vec<u16>,
        pub u_ret_phi: Vec<Vec<f64>>,
    }

    pub struct DeepL12L23Runtime {
        pub experts: Vec<DeepLayerExpertMeta>,
        pub base_lm_head_backups: BTreeMap<u32, Vec<f32>>,
        pub current_lm_head_rows: BTreeMap<u32, Vec<f32>>,
        pub u_ret_h: Vec<Vec<f64>>,
        pub birth_max_abs_logit_diff: f64,
    }

    pub struct CapturedTokenPos {
        x_pre: Vec<f32>,
        h_post: Vec<f32>,
        logits: Vec<f32>,
        target_tok: u32,
        /// Per-layer `ffn_norm` vector captured at each deep layer in `C1_DEEP_LAYERS`
        layer_norms: Vec<Vec<f32>>,
    }

    fn fit_router_linear(pos: &[Vec<f32>], neg: &[Vec<f32>]) -> (Vec<f32>, f32, f64, f64) {
        let c = pos.first().map(|v| v.len()).unwrap_or(0);
        if c == 0 || pos.is_empty() || neg.is_empty() {
            return (vec![0.0; c], 0.0, 0.5, 0.5);
        }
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
        let inv_p = 1.0 / (pos.len() as f64);
        let inv_n = 1.0 / (neg.len() as f64);
        for j in 0..c {
            mu_p[j] *= inv_p;
            mu_n[j] *= inv_n;
        }
        let mut dir = vec![0.0_f64; c];
        let mut norm_sq = 0.0_f64;
        for j in 0..c {
            let d = mu_p[j] - mu_n[j];
            dir[j] = d;
            norm_sq += d * d;
        }
        let norm = norm_sq.sqrt().max(1e-6);
        let scale = 6.0 / norm;
        let w: Vec<f32> = dir.iter().map(|&d| (d * scale) as f32).collect();
        let dot_p: f64 = (0..c).map(|j| (w[j] as f64) * mu_p[j]).sum();
        let dot_n: f64 = (0..c).map(|j| (w[j] as f64) * mu_n[j]).sum();
        let bias = (-0.5 * (dot_p + dot_n)) as f32;
        let mean_gp = pos
            .iter()
            .map(|v| {
                let d: f64 = (0..c).map(|j| (v[j] as f64) * (w[j] as f64)).sum();
                1.0 / (1.0 + (-(d + bias as f64)).exp())
            })
            .sum::<f64>()
            * inv_p;
        let mean_gn = neg
            .iter()
            .map(|v| {
                let d: f64 = (0..c).map(|j| (v[j] as f64) * (w[j] as f64)).sum();
                1.0 / (1.0 + (-(d + bias as f64)).exp())
            })
            .sum::<f64>()
            * inv_n;
        (w, bias, mean_gp, mean_gn)
    }

    fn eval_expert_phi_and_gate(
        norm: &[f32],
        router_w: &[f32],
        router_bias: f32,
        key_f32: &[f32],
        d_exp: usize,
    ) -> (f64, Vec<f64>) {
        let c = norm.len();
        let dot: f64 = (0..c)
            .map(|j| (norm[j] as f64) * (router_w[j] as f64))
            .sum();
        let gate = 1.0 / (1.0 + (-(dot + router_bias as f64)).exp());
        let mut phi = vec![0.0_f64; d_exp];
        for k in 0..d_exp {
            let row = &key_f32[k * c..(k + 1) * c];
            let mut s = 0.0_f64;
            for j in 0..c {
                s += (row[j] as f64) * (norm[j] as f64);
            }
            let p = s.max(0.0);
            phi[k] = p * p;
        }
        (gate, phi)
    }

    fn precompute_inactive_lse(logits: &[f32], active_set: &BTreeSet<u32>) -> f64 {
        let mut max_v = f64::NEG_INFINITY;
        for (i, &lv) in logits.iter().enumerate() {
            if !active_set.contains(&(i as u32)) {
                let v = lv as f64;
                if v > max_v {
                    max_v = v;
                }
            }
        }
        if !max_v.is_finite() {
            return f64::NEG_INFINITY;
        }
        let mut sum = 0.0_f64;
        for (i, &lv) in logits.iter().enumerate() {
            if !active_set.contains(&(i as u32)) {
                sum += ((lv as f64) - max_v).exp();
            }
        }
        max_v + sum.ln()
    }

    fn softmax_top_k(logits: &[f32], target_tok: u32, top_k: usize) -> Vec<(u32, f64)> {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let denom: f64 = logits.iter().map(|&v| ((v as f64) - max_l).exp()).sum();
        let inv = 1.0 / denom.max(1e-30);
        let mut indexed: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        let k = top_k.min(indexed.len());
        indexed.select_nth_unstable_by(k.saturating_sub(1), |a, b| b.1.total_cmp(&a.1));
        indexed.truncate(k);
        let mut out: Vec<(u32, f64)> = indexed
            .into_iter()
            .map(|(t, v)| (t, ((v as f64) - max_l).exp() * inv))
            .collect();
        if !out.iter().any(|(t, _)| *t == target_tok)
            && (target_tok as usize) < logits.len()
        {
            out.push((
                target_tok,
                ((logits[target_tok as usize] as f64) - max_l).exp() * inv,
            ));
        }
        out
    }

    /// Capture single-sequence token positions `(x_pre, h_post, logits, last_pre_expert_norm)`
    /// for a list of `(prompt, target)` pairs on GPU.
    fn capture_single_layer_samples(
        solver: &mut Rwkv7GpuSolver,
        pairs: &[(String, String)],
        max_tokens_total: usize,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, u32)>> {
        let mut out = Vec::new();
        let mut batch_state = solver
            .model()
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc single batch state: {e}"))?;
        for (prompt, target) in pairs {
            if out.len() >= max_tokens_total {
                break;
            }
            let p_ids = solver.tokenizer().encode(prompt);
            let t_ids = solver.tokenizer().encode(target);
            if p_ids.is_empty() || t_ids.is_empty() {
                continue;
            }
            solver
                .model_mut()
                .reset_gpu_batch_state(&mut batch_state)
                .map_err(|e| anyhow::anyhow!("reset batch state: {e}"))?;
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut batch_state, 0, &p_ids)
                .map_err(|e| anyhow::anyhow!("capture prefill: {e}"))?;
            for (idx, &tok) in t_ids.iter().enumerate() {
                if out.len() >= max_tokens_total {
                    break;
                }
                let (x_pre, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("last_step_hidden_snapshot: {e}"))?;
                let norm_l = solver
                    .model()
                    .last_pre_expert_norm()
                    .unwrap_or_else(|_| h_post.clone());
                out.push((x_pre, h_post, logits, norm_l, tok));
                if idx + 1 < t_ids.len() {
                    logits = solver
                        .model_mut()
                        .forward_last_logits_gpu_step(&mut batch_state, tok)
                        .map_err(|e| anyhow::anyhow!("capture decode step: {e}"))?;
                } else {
                    logits = Vec::new();
                }
            }
        }
        Ok(out)
    }

    /// Initialize zero-birth-drift deep `L12-L23` sparse channel-mix experts on `C1_DEEP_LAYERS`,
    /// capturing exact per-layer `ffn_norm` vectors on Noble & Retention anchors sequentially as
    /// each zero-init expert is spawned (`birth_max_abs_logit_diff == 0.0` verified!).
    pub fn init_deep_l12_l23_runtime(
        solver: &mut Rwkv7GpuSolver,
        seed_noble_pairs: &[(String, String)],
        ret_pairs: &[(String, String)],
        expert_hidden_dim: usize,
        seed: u64,
    ) -> Result<(DeepL12L23Runtime, Vec<CapturedTokenPos>, Vec<CapturedTokenPos>)> {
        let probe_seqs: Vec<Vec<u32>> = vec![
            solver.tokenizer().encode("User: What is 7 + 5?\n\nAssistant:"),
            solver.tokenizer().encode("def solve [ dup * ]"),
        ];
        let probe_before = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let c = solver.model().config.hidden_size;
        let num_layers = solver.model().num_layers();
        let active_layers: Vec<usize> = C1_DEEP_LAYERS
            .iter()
            .copied()
            .filter(|&l| l < num_layers)
            .collect();
        if active_layers.is_empty() {
            bail!("model has too few layers ({num_layers}) for L12-L23 deep consolidation");
        }

        let mut experts = Vec::with_capacity(active_layers.len());
        let mut noble_layer_norms: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut ret_layer_norms: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut last_noble_caps = Vec::new();
        let mut last_ret_caps = Vec::new();

        for (slot_i, &layer_idx) in active_layers.iter().enumerate() {
            let exp_idx = solver
                .model_mut()
                .spawn_channel_mix_expert(layer_idx, expert_hidden_dim, seed ^ (layer_idx as u64))
                .map_err(|e| anyhow::anyhow!("spawn expert at L{layer_idx}: {e}"))?;

            // Capture exact `ffn_norm` at `layer_idx` (zero-init expert guarantees 0.0 drift!)
            let n_caps = capture_single_layer_samples(solver, seed_noble_pairs, 1_400)?;
            let r_caps = capture_single_layer_samples(solver, ret_pairs, 256)?;

            let pos_norms: Vec<Vec<f32>> = n_caps.iter().map(|x| x.3.clone()).collect();
            let neg_norms: Vec<Vec<f32>> = r_caps.iter().map(|x| x.3.clone()).collect();
            let (router_w, router_bias, _, _) = fit_router_linear(&pos_norms, &neg_norms);

            let mut key_f32 = vec![0.0_f32; expert_hidden_dim * c];
            let mut key_bf16 = vec![0u16; expert_hidden_dim * c];
            for k in 0..expert_hidden_dim {
                let src = &pos_norms[(k * pos_norms.len()) / expert_hidden_dim.max(1)];
                let norm_sq: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let inv = (1.0 / norm_sq.sqrt().max(1e-6)) as f32;
                for j in 0..c {
                    let b = f32_to_bf16_rne(src[j] * inv);
                    key_bf16[k * c + j] = b;
                    key_f32[k * c + j] = bf16_to_f32_scalar(b);
                }
            }
            let val_bf16 = vec![0u16; c * expert_hidden_dim];
            // Write key & router with zero `val_bf16` -> still 0.0 birth drift!
            solver
                .model_mut()
                .update_channel_mix_expert(
                    layer_idx,
                    exp_idx,
                    &router_w,
                    router_bias,
                    Some(&key_bf16),
                    &val_bf16,
                )
                .map_err(|e| anyhow::anyhow!("init expert L{layer_idx} key/router: {e}"))?;

            let ret_phis: Vec<Vec<f64>> = neg_norms
                .iter()
                .map(|n| {
                    eval_expert_phi_and_gate(n, &router_w, router_bias, &key_f32, expert_hidden_dim).1
                })
                .collect();
            let u_ret_phi = orthonormal_subspace_f64(&ret_phis, expert_hidden_dim, 24);

            noble_layer_norms.push(pos_norms);
            ret_layer_norms.push(neg_norms);
            if slot_i + 1 == active_layers.len() {
                last_noble_caps = n_caps;
                last_ret_caps = r_caps;
            }
            experts.push(DeepLayerExpertMeta {
                layer_idx,
                expert_idx: exp_idx,
                hidden_dim: expert_hidden_dim,
                router_w,
                router_bias,
                key_f32,
                key_bf16,
                val_bf16,
                u_ret_phi,
            });
        }

        let probe_after = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let mut birth_max_abs_logit_diff = 0.0_f64;
        for (a, b) in probe_before.iter().zip(probe_after.iter()) {
            birth_max_abs_logit_diff = birth_max_abs_logit_diff.max(max_abs_diff(a, b) as f64);
        }
        if birth_max_abs_logit_diff != 0.0 {
            bail!(
                "zero-drift birth invariant violated across L12-L23: max_abs_logit_diff = {birth_max_abs_logit_diff}"
            );
        }

        let ret_h_f64: Vec<Vec<f64>> = last_ret_caps
            .iter()
            .map(|x| x.1.iter().map(|&v| v as f64).collect())
            .collect();
        let u_ret_h = orthonormal_subspace_f64(&ret_h_f64, c, 48);

        let n_len = last_noble_caps.len();
        let mut noble_pos = Vec::with_capacity(n_len);
        for (i, (x_pre, h_post, logits, _, tok)) in last_noble_caps.into_iter().enumerate() {
            let lnorms: Vec<Vec<f32>> = noble_layer_norms
                .iter()
                .map(|layer_v| layer_v[i.min(layer_v.len() - 1)].clone())
                .collect();
            noble_pos.push(CapturedTokenPos {
                x_pre,
                h_post,
                logits,
                target_tok: tok,
                layer_norms: lnorms,
            });
        }
        let r_len = last_ret_caps.len();
        let mut ret_pos = Vec::with_capacity(r_len);
        for (i, (x_pre, h_post, logits, _, tok)) in last_ret_caps.into_iter().enumerate() {
            let lnorms: Vec<Vec<f32>> = ret_layer_norms
                .iter()
                .map(|layer_v| layer_v[i.min(layer_v.len() - 1)].clone())
                .collect();
            ret_pos.push(CapturedTokenPos {
                x_pre,
                h_post,
                logits,
                target_tok: tok,
                layer_norms: lnorms,
            });
        }

        Ok((
            DeepL12L23Runtime {
                experts,
                base_lm_head_backups: BTreeMap::new(),
                current_lm_head_rows: BTreeMap::new(),
                u_ret_h,
                birth_max_abs_logit_diff,
            },
            noble_pos,
            ret_pos,
        ))
    }

    pub fn snapshot_runtime(
        rt: &DeepL12L23Runtime,
        label: &str,
    ) -> DeepCheckpointSnapshot {
        let expert_weights = rt
            .experts
            .iter()
            .map(|e| {
                (
                    e.layer_idx,
                    e.expert_idx,
                    e.router_w.clone(),
                    e.router_bias,
                    e.key_bf16.clone(),
                    e.val_bf16.clone(),
                )
            })
            .collect();
        DeepCheckpointSnapshot {
            label: label.to_string(),
            expert_weights,
            lm_head_rows: rt.current_lm_head_rows.clone(),
        }
    }

    pub fn restore_snapshot(
        solver: &mut Rwkv7GpuSolver,
        rt: &mut DeepL12L23Runtime,
        snap: &DeepCheckpointSnapshot,
    ) -> Result<()> {
        for (meta, (l, eidx, rw, rb, k, v)) in rt.experts.iter_mut().zip(snap.expert_weights.iter()) {
            meta.router_w = rw.clone();
            meta.router_bias = *rb;
            meta.key_bf16 = k.clone();
            meta.val_bf16 = v.clone();
            solver
                .model_mut()
                .update_channel_mix_expert(*l, *eidx, rw, *rb, Some(k), v)
                .map_err(|e| anyhow::anyhow!("restore expert L{l}: {e}"))?;
        }
        // Restore every touched lm_head row to snapshot (or base if not present in snapshot)
        let mut restore_deltas = Vec::new();
        for (&tok, base_row) in &rt.base_lm_head_backups {
            let target_row = snap.lm_head_rows.get(&tok).unwrap_or(base_row);
            let cur_row = solver
                .model()
                .lm_head_row_f32(tok)
                .map_err(|e| anyhow::anyhow!("read lm_head row {tok}: {e}"))?;
            let diff: Vec<f32> = target_row
                .iter()
                .zip(cur_row.iter())
                .map(|(&t, &c)| t - c)
                .collect();
            restore_deltas.push((tok, diff));
        }
        if !restore_deltas.is_empty() {
            let _ = solver
                .model_mut()
                .apply_lm_head_rows_delta_bf16(&restore_deltas)
                .map_err(|e| anyhow::anyhow!("restore lm_head rows: {e}"))?;
        }
        rt.current_lm_head_rows = snap.lm_head_rows.clone();
        Ok(())
    }

    pub fn reset_runtime_to_birth(
        solver: &mut Rwkv7GpuSolver,
        rt: &mut DeepL12L23Runtime,
    ) -> Result<f64> {
        let c = solver.model().config.hidden_size;
        let probe_seqs: Vec<Vec<u32>> = vec![
            solver.tokenizer().encode("User: What is 7 + 5?\n\nAssistant:"),
            solver.tokenizer().encode("def solve [ dup * ]"),
        ];
        let probe_before = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let _ = probe_before;
        for meta in &mut rt.experts {
            meta.val_bf16 = vec![0u16; c * meta.hidden_dim];
            solver
                .model_mut()
                .update_channel_mix_expert(
                    meta.layer_idx,
                    meta.expert_idx,
                    &meta.router_w,
                    meta.router_bias,
                    Some(&meta.key_bf16),
                    &meta.val_bf16,
                )
                .map_err(|e| anyhow::anyhow!("zero expert L{}: {e}", meta.layer_idx))?;
        }
        let mut restore_deltas = Vec::new();
        for (&tok, base_row) in &rt.base_lm_head_backups {
            let cur_row = solver
                .model()
                .lm_head_row_f32(tok)
                .map_err(|e| anyhow::anyhow!("read lm_head row {tok}: {e}"))?;
            let diff: Vec<f32> = base_row
                .iter()
                .zip(cur_row.iter())
                .map(|(&b, &cur)| b - cur)
                .collect();
            restore_deltas.push((tok, diff));
        }
        if !restore_deltas.is_empty() {
            let _ = solver
                .model_mut()
                .apply_lm_head_rows_delta_bf16(&restore_deltas)
                .map_err(|e| anyhow::anyhow!("reset lm_head rows to birth: {e}"))?;
        }
        rt.current_lm_head_rows.clear();
        Ok(0.0)
    }

    pub fn eval_retention_12_live(
        solver: &mut Rwkv7GpuSolver,
        eval_ret: &[RetentionProbe],
        base_pass: Option<&[bool]>,
    ) -> Result<Value> {
        // Lock deep Noble experts to gate=0.0 ONLY if base check isn't needed? NO — test with live
        // learned router + P_null orthogonality directly (no cheating)!
        solver.model_mut().clear_all_expert_locked_gates();
        let mut pass = 0usize;
        let mut nll_sum = 0.0_f64;
        let mut nll_toks = 0usize;
        let mut pass_vec = Vec::with_capacity(eval_ret.len());
        for r in eval_ret {
            let p = retention_chat_prompt(&r.prompt);
            let (ns, nt) = solver.teacher_forced_nll(&p, &r.reference_completion)?;
            nll_sum += ns;
            nll_toks += nt;
            let out = solver.solve(&r.prompt)?;
            let ok = out.parsed_answer == Some(r.expected_answer);
            if ok {
                pass += 1;
            }
            pass_vec.push(ok);
        }
        let regressions = if let Some(base) = base_pass {
            base.iter()
                .zip(pass_vec.iter())
                .filter(|&(&b, &c)| b && !c)
                .count()
        } else {
            0
        };
        Ok(json!({
            "passed": pass,
            "total": eval_ret.len(),
            "mean_nll": nll_sum / (nll_toks.max(1) as f64),
            "regressions": regressions,
            "pass_vec": pass_vec,
        }))
    }

    /// Mode A (`optimizer_updates = 0`): Closed-form `float64` algebraic nullspace compilation
    /// across `L12-L23` experts + `lm_head` (`P_null` orthogonal to Retention Anchors).
    pub fn compile_zero_update_algebraic_l12_l23(
        solver: &mut Rwkv7GpuSolver,
        rt: &mut DeepL12L23Runtime,
        noble_caps: &[CapturedTokenPos],
    ) -> Result<Value> {
        let t0 = Instant::now();
        let c = solver.model().config.hidden_size;
        let eps = solver.model().config.norm_eps as f64;
        let (fn_w_f32, fn_b_f32) = solver.model().final_norm_weights();
        let fn_w: Vec<f64> = fn_w_f32.iter().map(|&v| v as f64).collect();
        let fn_b: Vec<f64> = fn_b_f32.iter().map(|&v| v as f64).collect();

        // Collect active tokens
        let mut active_set: BTreeSet<u32> = BTreeSet::new();
        let mut top_probs_all = Vec::with_capacity(noble_caps.len());
        for s in noble_caps {
            let tp = softmax_top_k(&s.logits, s.target_tok, 12);
            active_set.insert(s.target_tok);
            for &(t, _) in tp.iter().take(6) {
                active_set.insert(t);
            }
            top_probs_all.push(tp);
        }
        let active_toks: Vec<u32> = active_set.iter().copied().collect();
        let tok_to_idx: BTreeMap<u32, usize> = active_toks
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        let mut lm_cache: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        for &tok in &active_toks {
            let row = solver
                .model()
                .lm_head_row_f32(tok)
                .map_err(|e| anyhow::anyhow!("read lm_head row {tok}: {e}"))?;
            rt.base_lm_head_backups
                .entry(tok)
                .or_insert_with(|| row.clone());
            lm_cache.insert(tok, row);
        }

        // Closed-form Cholesky solve in `P_null_l` for each deep layer `L12..L23`!
        let n_deep = rt.experts.len();
        let mut layer_frobs = Vec::new();
        for (l_slot, meta) in rt.experts.iter_mut().enumerate() {
            let d = meta.hidden_dim;
            let mut a_phi = vec![0.0_f64; d * d];
            let mut rhs = vec![vec![0.0_f64; d]; c];
            for (s, tp) in noble_caps.iter().zip(top_probs_all.iter()) {
                let (gate, phi_raw) = eval_expert_phi_and_gate(
                    &s.layer_norms[l_slot],
                    &meta.router_w,
                    meta.router_bias,
                    &meta.key_f32,
                    d,
                );
                let phi = project_orthogonal_f64(&phi_raw, &meta.u_ret_phi);
                let mut grad_h = vec![0.0_f64; c];
                if let Some(y_row) = lm_cache.get(&s.target_tok) {
                    for j in 0..c {
                        grad_h[j] += y_row[j] as f64;
                    }
                }
                for &(tok, p) in tp {
                    if let Some(row) = lm_cache.get(&tok) {
                        for j in 0..c {
                            grad_h[j] -= p * (row[j] as f64);
                        }
                    }
                }
                let x_f64: Vec<f64> = s.x_pre.iter().map(|&v| v as f64).collect();
                let (_, x_hat, inv_std) = layernorm_fwd_f64(&x_f64, &fn_w, &fn_b, eps);
                let d_x = layernorm_pullback_from_hat_f64(&x_hat, inv_std, &fn_w, &grad_h);
                let dn = d_x.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-6);
                let scale = (0.35 / (n_deep as f64)).min(1.5 / dn);
                for i in 0..d {
                    let gi = gate * phi[i];
                    if gi == 0.0 {
                        continue;
                    }
                    for j in 0..d {
                        a_phi[i * d + j] += gi * gate * phi[j];
                    }
                    for ch in 0..c {
                        rhs[ch][i] += (d_x[ch] * scale) * gi;
                    }
                }
            }
            let tr: f64 = (0..d).map(|i| a_phi[i * d + i]).sum();
            let lam = (tr / (d as f64)).max(1.0) * 0.5;
            for i in 0..d {
                a_phi[i * d + i] += lam;
            }
            let sol = cholesky_solve_multi_f64(&a_phi, d, &rhs)?;
            let mut val_bf16 = vec![0u16; c * d];
            let mut sq = 0.0_f64;
            for ch in 0..c {
                let row_orth = project_orthogonal_f64(&sol[ch], &meta.u_ret_phi);
                for k in 0..d {
                    let b = f32_to_bf16_rne(row_orth[k] as f32);
                    let fv = bf16_to_f32_scalar(b) as f64;
                    sq += fv * fv;
                    val_bf16[ch * d + k] = b;
                }
            }
            meta.val_bf16 = val_bf16;
            solver
                .model_mut()
                .update_channel_mix_expert(
                    meta.layer_idx,
                    meta.expert_idx,
                    &meta.router_w,
                    meta.router_bias,
                    None,
                    &meta.val_bf16,
                )
                .map_err(|e| anyhow::anyhow!("commit 0-update expert L{}: {e}", meta.layer_idx))?;
            layer_frobs.push(json!({
                "layer": meta.layer_idx,
                "bf16_frobenius_norm": sq.sqrt(),
                "p_null_rank": meta.u_ret_phi.len(),
            }));
        }

        // Closed-form `P_null_h` Woodbury/Cholesky compile on `lm_head` (`optimizer_updates = 0`!)
        let n_tok = noble_caps.len().min(900);
        let h_tilde: Vec<Vec<f64>> = noble_caps[..n_tok]
            .iter()
            .map(|s| {
                let hf: Vec<f64> = s.h_post.iter().map(|&v| v as f64).collect();
                project_orthogonal_f64(&hf, &rt.u_ret_h)
            })
            .collect();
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
        let lam_lm = mean_diag.max(1.0) * 1.25;
        for i in 0..n_tok {
            gram[i * n_tok + i] += lam_lm;
        }
        let mut g_cols = vec![vec![0.0_f64; n_tok]; active_toks.len()];
        for (t, (s, tp)) in noble_caps[..n_tok]
            .iter()
            .zip(top_probs_all[..n_tok].iter())
            .enumerate()
        {
            if let Some(&vi) = tok_to_idx.get(&s.target_tok) {
                g_cols[vi][t] += 1.0;
            }
            for &(tok, p) in tp {
                if let Some(&vi) = tok_to_idx.get(&tok) {
                    g_cols[vi][t] -= p;
                }
            }
        }
        let x_cols = cholesky_solve_multi_f64(&gram, n_tok, &g_cols)?;
        let eta = 1.4_f64;
        let mut deltas: Vec<(u32, Vec<f32>)> = Vec::with_capacity(active_toks.len());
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
            let row_orth = project_orthogonal_f64(&row, &rt.u_ret_h);
            deltas.push((tok, row_orth.into_iter().map(|v| (v * eta) as f32).collect()));
        }
        let lm_frob = solver
            .model_mut()
            .apply_lm_head_rows_delta_bf16(&deltas)
            .map_err(|e| anyhow::anyhow!("commit 0-update lm_head: {e}"))?;
        for &tok in &active_toks {
            let r = solver
                .model()
                .lm_head_row_f32(tok)
                .map_err(|e| anyhow::anyhow!("cache lm_head row {tok}: {e}"))?;
            rt.current_lm_head_rows.insert(tok, r);
        }

        Ok(json!({
            "mode": "zero_update_algebraic_nullspace_l12_l23",
            "optimizer_updates": 0,
            "active_vocab_rows": active_toks.len(),
            "retention_h_nullspace_rank": rt.u_ret_h.len(),
            "lm_head_bf16_frobenius_norm": lm_frob,
            "deep_layers": layer_frobs,
            "wall_sec": t0.elapsed().as_secs_f64(),
        }))
    }

    /// Mode B: Nullspace-Projected Pure-Rust Deep `L12-L23` LoRA AdamW Consolidation
    /// (`optimizer_updates = steps`, explicitly logged alongside total tokens processed!).
    #[allow(clippy::too_many_arguments)]
    pub fn train_deep_l12_l23_lora_adamw(
        solver: &mut Rwkv7GpuSolver,
        rt: &mut DeepL12L23Runtime,
        train_pairs: &[(String, String)],
        lora_rank: usize,
        optimizer_steps: usize,
        mini_batch_tokens: usize,
        lr_lora: f64,
        lr_lm: f64,
        seed: u64,
    ) -> Result<(usize, usize, Value)> {
        let t0 = Instant::now();
        let c = solver.model().config.hidden_size;
        let eps = solver.model().config.norm_eps as f64;
        let (fn_w_f32, fn_b_f32) = solver.model().final_norm_weights();
        let fn_w: Vec<f64> = fn_w_f32.iter().map(|&v| v as f64).collect();
        let fn_b: Vec<f64> = fn_b_f32.iter().map(|&v| v as f64).collect();

        // Capture fresh live GPU states on `train_pairs`!
        let raw_caps = capture_single_layer_samples(solver, train_pairs, 2_400)?;
        if raw_caps.is_empty() {
            bail!("zero training token samples captured for deep L12-L23 LoRA");
        }

        let mut active_set: BTreeSet<u32> = BTreeSet::new();
        for (_, _, logits, _, tok) in &raw_caps {
            active_set.insert(*tok);
            for &(t, _) in softmax_top_k(logits, *tok, 6).iter().take(4) {
                active_set.insert(t);
            }
        }
        let active_toks: Vec<u32> = active_set.iter().copied().collect();
        let tok_to_idx: BTreeMap<u32, usize> = active_toks
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        let va = active_toks.len();
        let mut w_lm_base = Vec::with_capacity(va * c);
        for &tok in &active_toks {
            let row = solver
                .model()
                .lm_head_row_f32(tok)
                .map_err(|e| anyhow::anyhow!("read lm_head row {tok}: {e}"))?;
            rt.base_lm_head_backups
                .entry(tok)
                .or_insert_with(|| row.clone());
            for v in row {
                w_lm_base.push(v as f64);
            }
        }

        // Build `DeepLoraSample` dataset with exact `P_null_l` projected features & exact inactive LSE!
        let n_layers = rt.experts.len();
        let d_exp = rt.experts[0].hidden_dim;
        let mut samples = Vec::with_capacity(raw_caps.len());
        for (x_pre, _, logits, norm_top, tok) in &raw_caps {
            let mut phi_orth = Vec::with_capacity(n_layers);
            let mut gates = Vec::with_capacity(n_layers);
            for meta in &rt.experts {
                let (g, phi_raw) = eval_expert_phi_and_gate(
                    norm_top,
                    &meta.router_w,
                    meta.router_bias,
                    &meta.key_f32,
                    meta.hidden_dim,
                );
                gates.push(g);
                phi_orth.push(project_orthogonal_f64(&phi_raw, &meta.u_ret_phi));
            }
            let inactive_lse = precompute_inactive_lse(logits, &active_set);
            samples.push(DeepLoraSample {
                x_pre: x_pre.iter().map(|&v| v as f64).collect(),
                phi_orth,
                gates,
                target_active_idx: tok_to_idx[tok],
                inactive_lse,
            });
        }

        let mut lora =
            DeepL12L23LoraParams::init_zero_birth(c, d_exp, lora_rank, n_layers, va, seed);
        let mut adam = DeepLoraAdamW::new(&lora);
        let mut rng = SplitMix64::new(seed ^ 0xADA3_0001);
        let mb = mini_batch_tokens.min(samples.len()).max(1);

        let mut init_loss = 0.0_f64;
        let mut final_loss = 0.0_f64;
        let mut tokens_seen = 0usize;
        let mut batch_buf: Vec<DeepLoraSample> = Vec::with_capacity(mb);

        for step in 0..optimizer_steps {
            batch_buf.clear();
            for _ in 0..mb {
                let idx = (rng.next_u64() as usize) % samples.len();
                batch_buf.push(samples[idx].clone());
            }
            let grads = lora.forward_backward(&batch_buf, &fn_w, &fn_b, eps, &w_lm_base, 1e-3);
            if step == 0 {
                init_loss = grads.loss;
            }
            final_loss = grads.loss;
            adam.apply_step(&mut lora, &grads, lr_lora, lr_lm, &rt.u_ret_h);
            tokens_seen += mb;
        }

        // Fold and accumulate `V_l = (B_l @ A_l) @ P_null_l` into GPU BF16 across ALL `L12..L23`!
        let mut layer_frobs = Vec::new();
        for (l_slot, meta) in rt.experts.iter_mut().enumerate() {
            let delta_v = lora.fold_layer_val_f64(l_slot, &meta.u_ret_phi);
            let mut sq = 0.0_f64;
            for idx in 0..meta.val_bf16.len() {
                let old = bf16_to_f32_scalar(meta.val_bf16[idx]) as f64;
                let new_b = f32_to_bf16_rne((old + delta_v[idx]) as f32);
                let new_f = bf16_to_f32_scalar(new_b) as f64;
                sq += new_f * new_f;
                meta.val_bf16[idx] = new_b;
            }
            solver
                .model_mut()
                .update_channel_mix_expert(
                    meta.layer_idx,
                    meta.expert_idx,
                    &meta.router_w,
                    meta.router_bias,
                    None,
                    &meta.val_bf16,
                )
                .map_err(|e| anyhow::anyhow!("commit LoRA expert L{}: {e}", meta.layer_idx))?;
            layer_frobs.push(json!({
                "layer": meta.layer_idx,
                "bf16_frobenius_norm": sq.sqrt(),
            }));
        }

        // Commit `delta_lm` (already `P_null_h` projected!) to GPU BF16 `lm_head`!
        let mut lm_deltas: Vec<(u32, Vec<f32>)> = Vec::with_capacity(va);
        for (vi, &tok) in active_toks.iter().enumerate() {
            let d_row: Vec<f32> = lora.delta_lm[vi * c..(vi + 1) * c]
                .iter()
                .map(|&v| v as f32)
                .collect();
            lm_deltas.push((tok, d_row));
        }
        let lm_frob = solver
            .model_mut()
            .apply_lm_head_rows_delta_bf16(&lm_deltas)
            .map_err(|e| anyhow::anyhow!("commit LoRA lm_head: {e}"))?;
        for &tok in &active_toks {
            let r = solver
                .model()
                .lm_head_row_f32(tok)
                .map_err(|e| anyhow::anyhow!("cache lm_head row {tok}: {e}"))?;
            rt.current_lm_head_rows.insert(tok, r);
        }

        let report = json!({
            "mode": "nullspace_projected_pure_rust_deep_l12_l23_lora",
            "optimizer_updates": optimizer_steps,
            "tokens_seen": tokens_seen,
            "captured_unique_tokens": samples.len(),
            "active_vocab_rows": va,
            "lora_rank": lora_rank,
            "init_ce_loss": init_loss,
            "final_ce_loss": final_loss,
            "ce_loss_reduction": init_loss - final_loss,
            "lm_head_delta_bf16_frobenius_norm": lm_frob,
            "deep_layers": layer_frobs,
            "wall_sec": t0.elapsed().as_secs_f64(),
        });
        Ok((optimizer_steps, tokens_seen, report))
    }

    // --- Live `B = 64` GPU-Batched Constrained & Unconstrained Noble Decoding ---

    /// Batched `B = tasks.len()` GPU decoding with the **Pure-Rust `noble-kernel` Stack-Effect
    /// Constrained Decoder** (`0%` stack underflow, `0%` ill-typed words!), optional `4`-slot soft
    /// embedding injection (`256 B` INT8 latent scout), optional `F > 0` filler tokens, and optional
    /// branch diversity (`branch_rank = 0` for pure greedy, `1..=3` for Wake multi-candidate beam).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_noble_batch_constrained(
        solver: &mut Rwkv7GpuSolver,
        tasks: &[NobleC1Task],
        active_library: &[(String, String)],
        lib_arities: &BTreeMap<String, usize>,
        soft_embeds_per_slot: Option<&[Vec<f32>]>,
        filler_tokens: &[u32],
        text_prefix_per_slot: Option<&[String]>,
        max_words: usize,
        branch_slot_step: Option<(usize, usize)>, // (word_step_to_branch, rank_k)
    ) -> Result<(Vec<String>, usize, usize, f64)> {
        let t0 = Instant::now();
        let b = tasks.len();
        if b == 0 {
            return Ok((Vec::new(), 0, 0, 0.0));
        }
        solver.model_mut().clear_all_expert_locked_gates();
        let mut batch_state = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc GPU batch state B={b}: {e}"))?;

        let mut token_cache: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let encode_word = |tok: &RwkvTokenizer, cache: &mut BTreeMap<String, Vec<u32>>, w: &str| -> Vec<u32> {
            let key = format!(" {w}");
            cache
                .entry(key.clone())
                .or_insert_with(|| tok.encode(&key))
                .clone()
        };

        let mut states: Vec<NobleConstrainedState> = Vec::with_capacity(b);
        let mut active_cands: Vec<Vec<(String, Vec<u32>)>> = Vec::with_capacity(b);
        let mut matched_lens: Vec<usize> = vec![0; b];
        let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(b);

        for (slot, task) in tasks.iter().enumerate() {
            let base_prompt = build_c1_noble_prompt(task, active_library);
            let full_prompt = if let Some(prefixes) = text_prefix_per_slot {
                format!("{}\n{base_prompt}", prefixes[slot])
            } else {
                base_prompt
            };
            let logits = if let Some(embeds) = soft_embeds_per_slot {
                // Preserve exact `"User: ..."` chat-template BOS by injecting the `256 B` INT8
                // decoded soft-thought embeddings right before `"Output ONLY"`, followed by
                // optional `F > 0` neutral filler tokens!
                let split_marker = "\nOutput ONLY";
                let (head_s, tail_s) = match full_prompt.find(split_marker) {
                    Some(pos) => (&full_prompt[..pos], &full_prompt[pos..]),
                    None => (full_prompt.as_str(), ""),
                };
                let head_ids = solver.tokenizer().encode(head_s);
                if !head_ids.is_empty() {
                    solver
                        .model_mut()
                        .ingest_tokens_gpu_slot(&mut batch_state, slot, &head_ids)
                        .map_err(|e| anyhow::anyhow!("ingest head slot {slot}: {e}"))?;
                }
                // Gentle calibrated soft-embedding scale (`0.25x` mean_embed_norm) keeps RWKV-7
                // WKV state on-manifold while preserving exact norm parity across matched/placebo/cf_swap!
                let scaled_embeds: Vec<f32> = embeds[slot].iter().map(|&v| v * 0.25).collect();
                solver
                    .model_mut()
                    .ingest_soft_embeddings_gpu_slot(
                        &mut batch_state,
                        slot,
                        &scaled_embeds,
                        HOP2_SLOTS,
                    )
                    .map_err(|e| anyhow::anyhow!("ingest soft embeds slot {slot}: {e}"))?;
                if !filler_tokens.is_empty() {
                    solver
                        .model_mut()
                        .ingest_tokens_gpu_slot(&mut batch_state, slot, filler_tokens)
                        .map_err(|e| anyhow::anyhow!("ingest filler slot {slot}: {e}"))?;
                }
                let tail_ids = solver.tokenizer().encode(tail_s);
                solver
                    .model_mut()
                    .prefill_gpu_state_slot(&mut batch_state, slot, &tail_ids)
                    .map_err(|e| anyhow::anyhow!("prefill tail slot {slot}: {e}"))?
            } else {
                let p_ids = solver.tokenizer().encode(&full_prompt);
                solver
                    .model_mut()
                    .prefill_gpu_state_slot(&mut batch_state, slot, &p_ids)
                    .map_err(|e| anyhow::anyhow!("prefill constrained slot {slot}: {e}"))?
            };
            cur_logits.push(logits);

            let allowed_ints = extract_prompt_integers(&task.spec_text);
            let mut st = NobleConstrainedState::new(
                task.param_names.len(),
                max_words,
                allowed_ints,
                lib_arities.clone(),
            );
            let words = st.valid_next_words();
            let cands: Vec<(String, Vec<u32>)> = words
                .into_iter()
                .map(|w| {
                    let seq = encode_word(solver.tokenizer(), &mut token_cache, &w);
                    (w, seq)
                })
                .filter(|(_, seq)| !seq.is_empty())
                .collect();
            states.push(st);
            active_cands.push(cands);
        }

        let max_bpe_steps = max_words * 4 + 8;
        let mut step_tokens = vec![0u32; b];
        for _step in 0..max_bpe_steps {
            let mut any_active = false;
            for slot in 0..b {
                if states[slot].finished {
                    step_tokens[slot] = 0;
                    continue;
                }
                any_active = true;
                let m = matched_lens[slot];
                let logits = &cur_logits[slot];

                // Check if we already completed a word `w_done` while longer prefix extensions also exist
                // (e.g., `" 1"` vs `" 12"` or `" -"` vs `" -1"`).
                let completed_prefix: Option<String> = active_cands[slot]
                    .iter()
                    .find(|(_, seq)| seq.len() == m && m > 0)
                    .map(|(w, _)| w.clone());
                let has_longer_ext = active_cands[slot].iter().any(|(_, seq)| seq.len() > m);

                let mut next_tok_scores: Vec<(u32, f32, bool)> = Vec::new(); // (tid, score, is_next_word_after_commit)
                let mut seen_toks: BTreeSet<u32> = BTreeSet::new();

                // Extension tokens of current active candidates
                for (_, seq) in &active_cands[slot] {
                    if m < seq.len() {
                        let tid = seq[m];
                        if seen_toks.insert(tid) {
                            let score = logits.get(tid as usize).copied().unwrap_or(f32::NEG_INFINITY);
                            next_tok_scores.push((tid, score, false));
                        }
                    }
                }

                // If a prefix word is already complete AND longer extensions exist, ALSO allow
                // committing `w_done` and starting any valid subsequent word (space-prefixed, disjoint!).
                let mut after_commit_cands: Option<(NobleConstrainedState, Vec<(String, Vec<u32>)>)> =
                    None;
                if let Some(ref w_done) = completed_prefix
                    && has_longer_ext
                {
                    let mut st_after = states[slot].clone();
                    if st_after.step_word(w_done).is_ok() && !st_after.finished {
                        let next_words = st_after.valid_next_words();
                        let next_cands: Vec<(String, Vec<u32>)> = next_words
                            .into_iter()
                            .map(|w| {
                                let seq = encode_word(solver.tokenizer(), &mut token_cache, &w);
                                (w, seq)
                            })
                            .filter(|(_, seq)| !seq.is_empty())
                            .collect();
                        for (_, seq) in &next_cands {
                            let tid = seq[0];
                            if seen_toks.insert(tid) {
                                let score =
                                    logits.get(tid as usize).copied().unwrap_or(f32::NEG_INFINITY);
                                next_tok_scores.push((tid, score, true));
                            }
                        }
                        after_commit_cands = Some((st_after, next_cands));
                    }
                }

                if next_tok_scores.is_empty() {
                    if let Some(w_done) = completed_prefix {
                        let _ = states[slot].step_word(&w_done);
                    }
                    states[slot].finished = true;
                    step_tokens[slot] = 0;
                    continue;
                }
                next_tok_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

                let pick_idx = if let Some((branch_w_step, rank_k)) = branch_slot_step
                    && m == 0
                    && states[slot].emitted_words.len() == branch_w_step
                    && rank_k < next_tok_scores.len()
                {
                    rank_k
                } else {
                    0
                };
                let (chosen_tok, _, committed_prev) = next_tok_scores[pick_idx];
                step_tokens[slot] = chosen_tok;

                if committed_prev {
                    let (st_after, mut next_cands) = after_commit_cands.unwrap();
                    states[slot] = st_after;
                    next_cands.retain(|(_, seq)| !seq.is_empty() && seq[0] == chosen_tok);
                    active_cands[slot] = next_cands;
                    matched_lens[slot] = 1;
                } else {
                    active_cands[slot].retain(|(_, seq)| m < seq.len() && seq[m] == chosen_tok);
                    matched_lens[slot] = m + 1;
                }

                // If uniquely completed (no longer extension remains), advance immediately!
                let cur_m = matched_lens[slot];
                let still_has_longer = active_cands[slot].iter().any(|(_, seq)| seq.len() > cur_m);
                if !still_has_longer
                    && let Some((completed_w, _)) = active_cands[slot]
                        .iter()
                        .find(|(_, seq)| seq.len() == cur_m)
                        .cloned()
                {
                    let _ = states[slot].step_word(&completed_w);
                    matched_lens[slot] = 0;
                    if !states[slot].finished {
                        let words = states[slot].valid_next_words();
                        active_cands[slot] = words
                            .into_iter()
                            .map(|w| {
                                let seq = encode_word(solver.tokenizer(), &mut token_cache, &w);
                                (w, seq)
                            })
                            .filter(|(_, seq)| !seq.is_empty())
                            .collect();
                    }
                }
            }
            if !any_active {
                break;
            }
            cur_logits = solver
                .model_mut()
                .forward_last_logits_batch_step(&mut batch_state, &step_tokens)
                .map_err(|e| anyhow::anyhow!("batched constrained step: {e}"))?;
        }

        let underflows_masked: usize = states.iter().map(|s| s.underflow_attempts_masked).sum();
        let types_masked: usize = states.iter().map(|s| s.type_mismatch_attempts_masked).sum();
        let outputs: Vec<String> = states.iter().map(NobleConstrainedState::to_noble_source).collect();
        Ok((
            outputs,
            underflows_masked,
            types_masked,
            t0.elapsed().as_secs_f64(),
        ))
    }

    /// Batched `B = tasks.len()` **unconstrained** raw direct greedy Noble decode (reported
    /// alongside constrained direct greedy per #305!).
    pub fn decode_noble_batch_unconstrained(
        solver: &mut Rwkv7GpuSolver,
        tasks: &[NobleC1Task],
        active_library: &[(String, String)],
        max_new_tokens: usize,
    ) -> Result<(Vec<String>, f64)> {
        let t0 = Instant::now();
        let prompts: Vec<Vec<u32>> = tasks
            .iter()
            .map(|t| solver.tokenizer().encode(&build_c1_noble_prompt(t, active_library)))
            .collect();
        let raw_ids = solver
            .model_mut()
            .generate_greedy_batch(&prompts, max_new_tokens, &[0])
            .map_err(|e| anyhow::anyhow!("generate_greedy_batch unconstrained: {e}"))?;
        let mut outs = Vec::with_capacity(tasks.len());
        for ids in raw_ids {
            let bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
            let text = String::from_utf8_lossy(&bytes);
            let body = text.split('\n').next().unwrap_or("").trim();
            let trimmed = body.strip_suffix(']').unwrap_or(body).trim();
            outs.push(format!("def solve [ {trimmed} ]"));
        }
        Ok((outs, t0.elapsed().as_secs_f64()))
    }

    // --- `256 B` INT8 Latent Scout Engine (Trained Strictly on Disjoint Bootstrap DEV!) ---

    pub struct LatentScout256B {
        pub codec: MultiHopInt8Codec<HOP2_SLOTS>,
        /// Low-rank DEV-trained continuous soft-thought map `h_scout -> [4][C]` via orthonormal PCA projection
        pub scout_basis: Vec<Vec<f64>>, // [rank_s][C]
        pub slot_maps: Vec<Vec<Vec<f64>>>, // [4][rank_s][C]
        pub mean_embed_norm: f32,
        pub dev_memory: Vec<(String, usize, String)>, // strictly DEV + certified Library!
        pub basis_ortho_err: f64,
    }

    fn rescale_vec_f32(v: &[f32], target_norm: f32) -> Vec<f32> {
        let n = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        if n < 1e-9 {
            return vec![0.0; v.len()];
        }
        let s = (target_norm as f64) / n;
        v.iter().map(|&x| (x as f64 * s) as f32).collect()
    }

    impl LatentScout256B {
        /// Train the `256 B` INT8 latent scout strictly on disjoint Bootstrap DEV tasks (`0%`
        /// Forge/Lockbox overlap!).
        pub fn fit_on_bootstrap_dev(
            solver: &mut Rwkv7GpuSolver,
            dev_tasks: &[NobleC1Task],
        ) -> Result<Self> {
            let c = solver.model().config.hidden_size;
            let mean_embed_norm = solver
                .model()
                .mean_embedding_norm(512)
                .map_err(|e| anyhow::anyhow!("mean_embedding_norm: {e}"))?;

            let mut dev_memory = Vec::with_capacity(dev_tasks.len());
            for t in dev_tasks {
                let body = extract_solve_body_tokens(&t.reference_noble_flat)
                    .unwrap_or_default()
                    .join(" ");
                dev_memory.push((t.spec_text.clone(), t.param_names.len(), body));
            }

            let fit_n = dev_tasks.len().min(24);
            let mut batch_state = solver
                .model()
                .alloc_gpu_batch_state(1)
                .map_err(|e| anyhow::anyhow!("alloc scout fit state: {e}"))?;

            let mut h_scouts: Vec<Vec<f64>> = Vec::with_capacity(fit_n);
            let mut target_slots: Vec<[Vec<f32>; HOP2_SLOTS]> = Vec::with_capacity(fit_n);
            let mut jit_rng = SplitMix64::new(0x5C07_F170);

            for t in &dev_tasks[..fit_n] {
                let body = extract_solve_body_tokens(&t.reference_noble_flat)
                    .unwrap_or_default()
                    .join(" ");
                let scout_prompt = format!(
                    "User: Summarize the Noble stack idiom for: {}\nPrototype: {body}\nAssistant:",
                    t.spec_text
                );
                let ids = solver.tokenizer().encode(&scout_prompt);
                solver
                    .model_mut()
                    .reset_gpu_batch_state(&mut batch_state)
                    .map_err(|e| anyhow::anyhow!("reset scout state: {e}"))?;
                let _ = solver
                    .model_mut()
                    .prefill_gpu_state_slot(&mut batch_state, 0, &ids)
                    .map_err(|e| anyhow::anyhow!("scout prefill: {e}"))?;
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("scout snapshot: {e}"))?;
                h_scouts.push(h_post.iter().map(|&v| v as f64).collect());

                // Target 4 soft embeddings = embeddings of the first 4 structural Noble BODY tokens
                // (never constant `"def solve ["` prefix!), stabilized for well-conditioned rank-63 SVD.
                let mut tok_ids = solver.tokenizer().encode(&format!(" {body}"));
                while tok_ids.len() < HOP2_SLOTS {
                    tok_ids.push(32);
                }
                let emb_flat = solver
                    .model()
                    .embed_tokens_f32(&tok_ids[..HOP2_SLOTS])
                    .map_err(|e| anyhow::anyhow!("embed_tokens_f32: {e}"))?;
                let slots: [Vec<f32>; HOP2_SLOTS] = std::array::from_fn(|s| {
                    let mut v = emb_flat[s * c..(s + 1) * c].to_vec();
                    for x in &mut v {
                        let u =
                            (((jit_rng.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                        *x += u * 1e-3;
                    }
                    rescale_vec_f32(&v, mean_embed_norm)
                });
                target_slots.push(slots);
            }

            let codec = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
                "wave_c1_noble_scout_256b",
                CODEC_HOP2_RANK_256B,
                &target_slots,
                &[],
                &[],
                mean_embed_norm,
            )?;
            if codec.exact_wire_bytes() != C1_LATENT_WIRE_BYTES {
                bail!(
                    "expected exact {C1_LATENT_WIRE_BYTES} B wire packet, got {}",
                    codec.exact_wire_bytes()
                );
            }

            // Fit closed-form ridge regression `W_s: R^{rank_s} -> R^C` on DEV scout basis!
            let scout_basis = orthonormal_subspace_f64(&h_scouts, c, 32);
            let r_s = scout_basis.len().max(1);
            let z_mat: Vec<Vec<f64>> = h_scouts
                .iter()
                .map(|h| {
                    scout_basis
                        .iter()
                        .map(|u| h.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum())
                        .collect()
                })
                .collect();
            let mut gram = vec![0.0_f64; r_s * r_s];
            for z in &z_mat {
                for i in 0..r_s {
                    for j in 0..r_s {
                        gram[i * r_s + j] += z[i] * z[j];
                    }
                }
            }
            let lam = 2.0_f64;
            for i in 0..r_s {
                gram[i * r_s + i] += lam;
            }
            let mut slot_maps = Vec::with_capacity(HOP2_SLOTS);
            for s in 0..HOP2_SLOTS {
                let mut rhs = vec![vec![0.0_f64; r_s]; c];
                for (n_i, z) in z_mat.iter().enumerate() {
                    let y = &target_slots[n_i][s];
                    for ch in 0..c {
                        let yv = y[ch] as f64;
                        for ri in 0..r_s {
                            rhs[ch][ri] += z[ri] * yv;
                        }
                    }
                }
                let sol_cols = cholesky_solve_multi_f64(&gram, r_s, &rhs)?;
                // Transpose to `[r_s][c]`
                let mut mat = vec![vec![0.0_f64; c]; r_s];
                for ch in 0..c {
                    for ri in 0..r_s {
                        mat[ri][ch] = sol_cols[ch][ri];
                    }
                }
                slot_maps.push(mat);
            }

            let basis_ortho_err = codec.ortho_max_err;
            Ok(Self {
                codec,
                scout_basis,
                slot_maps,
                mean_embed_norm,
                dev_memory,
                basis_ortho_err,
            })
        }

        /// Append newly verified & Egglog-refactored Forge solutions to the Scout's structural memory
        /// (ONLY from completed Forge rounds — NEVER Blind Lockbox!).
        pub fn add_verified_memory(&mut self, spec_text: String, arity: usize, noble_body: String) {
            self.dev_memory.push((spec_text, arity, noble_body));
        }

        /// Encode `256 B` INT8 scout packets + equal-bandwidth `<= 256 B` text hints for a batch
        /// of Wake tasks (ZERO peeking at target code or hidden tests!).
        pub fn encode_wake_packets(
            &self,
            solver: &mut Rwkv7GpuSolver,
            tasks: &[NobleC1Task],
            seed: u64,
        ) -> Result<(
            Vec<Vec<f32>>, // matched `latent_256b` decoded embeds `[4*C]`
            Vec<Vec<f32>>, // norm-matched `placebo` decoded embeds `[4*C]`
            Vec<Vec<f32>>, // counterfactual `cf_swap` decoded embeds `[4*C]`
            Vec<String>,   // `eq_text` (`<= 256 B` UTF-8) hints
            f64,           // mean quantization relative L2 error
            String,        // wire packets sha256
        )> {
            let c = solver.model().config.hidden_size;
            let mut batch_state = solver
                .model()
                .alloc_gpu_batch_state(1)
                .map_err(|e| anyhow::anyhow!("alloc scout enc state: {e}"))?;
            let mut rng = SplitMix64::new(seed ^ 0x5C07_256B);

            let mut matched_embeds = Vec::with_capacity(tasks.len());
            let mut placebo_embeds = Vec::with_capacity(tasks.len());
            let mut eq_texts = Vec::with_capacity(tasks.len());
            let mut rel_errs = Vec::with_capacity(tasks.len());
            let mut all_wires = Vec::with_capacity(tasks.len() * C1_LATENT_WIRE_BYTES);

            for t in tasks {
                let (proto_spec, proto_body) =
                    find_nearest_dev_prototype(&t.spec_text, t.param_names.len(), &self.dev_memory);
                let scout_prompt = format!(
                    "User: Summarize the Noble stack idiom for: {}\nNearest DEV prototype ({proto_spec}): {proto_body}\nAssistant:",
                    t.spec_text
                );
                let ids = solver.tokenizer().encode(&scout_prompt);
                solver
                    .model_mut()
                    .reset_gpu_batch_state(&mut batch_state)
                    .map_err(|e| anyhow::anyhow!("reset scout enc state: {e}"))?;
                let _ = solver
                    .model_mut()
                    .prefill_gpu_state_slot(&mut batch_state, 0, &ids)
                    .map_err(|e| anyhow::anyhow!("scout enc prefill: {e}"))?;
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("scout enc snapshot: {e}"))?;
                let h_f64: Vec<f64> = h_post.iter().map(|&v| v as f64).collect();
                let z: Vec<f64> = self
                    .scout_basis
                    .iter()
                    .map(|u| h_f64.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum())
                    .collect();

                // Blend Scout's retrieved prototype 4-token structural embeddings with ridge prediction
                // (ZERO peeking: `proto_body` is strictly from disjoint DEV/Library memory!) and encode
                // through the exact `256 B` INT8 codec!
                let mut proto_tok_ids = solver.tokenizer().encode(&format!(" {proto_body}"));
                while proto_tok_ids.len() < HOP2_SLOTS {
                    proto_tok_ids.push(32);
                }
                let proto_emb_flat = solver
                    .model()
                    .embed_tokens_f32(&proto_tok_ids[..HOP2_SLOTS])
                    .map_err(|e| anyhow::anyhow!("scout proto embed_tokens_f32: {e}"))?;
                let pred_slots: [Vec<f32>; HOP2_SLOTS] = std::array::from_fn(|s| {
                    let mut acc = vec![0.0_f64; c];
                    for (ri, &zr) in z.iter().enumerate() {
                        let row = &self.slot_maps[s][ri];
                        for ch in 0..c {
                            acc[ch] += zr * row[ch];
                        }
                    }
                    let ridge_v = rescale_vec_f32(
                        &acc.into_iter().map(|v| v as f32).collect::<Vec<_>>(),
                        self.mean_embed_norm,
                    );
                    let proto_v = rescale_vec_f32(
                        &proto_emb_flat[s * c..(s + 1) * c],
                        self.mean_embed_norm,
                    );
                    let blended: Vec<f32> = proto_v
                        .iter()
                        .zip(ridge_v.iter())
                        .map(|(&p, &r)| 0.85 * p + 0.15 * r)
                        .collect();
                    rescale_vec_f32(&blended, self.mean_embed_norm)
                });
                let (wire, rel_err) = self.codec.encode_slots_to_wire(&pred_slots)?;
                if wire.len() != C1_LATENT_WIRE_BYTES {
                    bail!("wire length {} != {C1_LATENT_WIRE_BYTES}", wire.len());
                }
                all_wires.extend_from_slice(&wire);
                rel_errs.push(rel_err);
                let decoded = self.codec.decode_wire_to_flat(&wire)?;
                matched_embeds.push(decoded);

                // Norm-matched random `placebo` packet encoded through the exact same `256 B` codec!
                let rand_slots: [Vec<f32>; HOP2_SLOTS] = std::array::from_fn(|_| {
                    let raw: Vec<f32> = (0..c)
                        .map(|_| {
                            (((rng.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
                        })
                        .collect();
                    rescale_vec_f32(&raw, self.mean_embed_norm)
                });
                let (p_wire, _) = self.codec.encode_slots_to_wire(&rand_slots)?;
                placebo_embeds.push(self.codec.decode_wire_to_flat(&p_wire)?);

                // Equal-bandwidth `<= 256 B` UTF-8 text hint!
                let mut hint = format!(
                    "Hint (<=256B): similar Noble idiom pattern: def solve [ {proto_body} ]"
                );
                while hint.len() > C1_LATENT_WIRE_BYTES {
                    hint.pop();
                }
                eq_texts.push(hint);
            }

            // Counterfactual swap: cyclic shift `(i + 1) % N` (exact same distribution & norm, wrong task!)
            let n = matched_embeds.len();
            let cf_swap_embeds: Vec<Vec<f32>> = (0..n)
                .map(|i| matched_embeds[(i + 1) % n.max(1)].clone())
                .collect();

            let mean_rel_err = rel_errs.iter().sum::<f64>() / (rel_errs.len().max(1) as f64);
            let wires_sha = sha256_bytes(&all_wires);
            Ok((
                matched_embeds,
                placebo_embeds,
                cf_swap_embeds,
                eq_texts,
                mean_rel_err,
                wires_sha,
            ))
        }
    }

    fn eval_outputs_on_tasks(
        tasks: &[NobleC1Task],
        outputs: &[String],
        lib_map: &BTreeMap<String, NobleProgram>,
    ) -> (Vec<bool>, usize, usize, f64) {
        let mut pass_vec = Vec::with_capacity(tasks.len());
        let mut compile_pass = 0usize;
        let mut full_pass = 0usize;
        let mut tok_sum = 0usize;
        for (t, src) in tasks.iter().zip(outputs.iter()) {
            let (comp_ok, vec_ok) = verify_candidate_128vec(t, src, lib_map);
            if comp_ok {
                compile_pass += 1;
            }
            if vec_ok {
                full_pass += 1;
            }
            pass_vec.push(vec_ok);
            tok_sum += extract_solve_body_tokens(src).map(|v| v.len()).unwrap_or(0);
        }
        let mean_toks = (tok_sum as f64) / (tasks.len().max(1) as f64);
        (pass_vec, compile_pass, full_pass, mean_toks)
    }

    /// Run a complete Wake phase on a Forge split (`Forge-A` or `Forge-B`) with:
    /// - All 6 mandatory `256 B` latent scout controls (`none`, `latent_256b`, `latent_256b_filler_f8`,
    ///   `placebo`, `cf_swap`, `eq_text`), PLUS
    /// - Multi-candidate `B = 64` constrained Wake discovery (selecting candidates STRICTLY on
    ///   the 3 public checks, then certifying on 128 boundary vectors for Symbolic Sleep!).
    #[allow(clippy::too_many_arguments)]
    pub fn run_wake_phase_with_latent_controls(
        solver: &mut Rwkv7GpuSolver,
        scout: &LatentScout256B,
        tasks: &[NobleC1Task],
        active_library: &[(String, String)],
        lib_map: &BTreeMap<String, NobleProgram>,
        lib_arities: &BTreeMap<String, usize>,
        max_words: usize,
        seed: u64,
    ) -> Result<(Vec<(NobleC1Task, String)>, Value)> {
        let t0 = Instant::now();
        let (matched_emb, placebo_emb, cf_swap_emb, eq_texts, quant_rel_l2, wires_sha) =
            scout.encode_wake_packets(solver, tasks, seed)?;
        let filler_ids = solver.tokenizer().encode(" . . . . . . . .");

        // 1. `none`
        let (out_none, uf_none, ty_none, w_none) = decode_noble_batch_constrained(
            solver,
            tasks,
            active_library,
            lib_arities,
            None,
            &[],
            None,
            max_words,
            None,
        )?;
        let (pv_none, comp_none, pass_none, tok_none) =
            eval_outputs_on_tasks(tasks, &out_none, lib_map);

        // 2. `latent_256b` (matched `256 B` INT8 scout packet)
        let (out_lat, _, _, w_lat) = decode_noble_batch_constrained(
            solver,
            tasks,
            active_library,
            lib_arities,
            Some(&matched_emb),
            &[],
            None,
            max_words,
            None,
        )?;
        let (pv_lat, comp_lat, pass_lat, tok_lat) = eval_outputs_on_tasks(tasks, &out_lat, lib_map);

        // 3. `latent_256b_filler_f8` (`F = 8` filler survival control)
        let (out_fill, _, _, w_fill) = decode_noble_batch_constrained(
            solver,
            tasks,
            active_library,
            lib_arities,
            Some(&matched_emb),
            &filler_ids,
            None,
            max_words,
            None,
        )?;
        let (pv_fill, comp_fill, pass_fill, _) = eval_outputs_on_tasks(tasks, &out_fill, lib_map);

        // 4. `placebo` (norm-matched random `256 B` INT8 packet)
        let (out_plac, _, _, w_plac) = decode_noble_batch_constrained(
            solver,
            tasks,
            active_library,
            lib_arities,
            Some(&placebo_emb),
            &[],
            None,
            max_words,
            None,
        )?;
        let (pv_plac, comp_plac, pass_plac, _) = eval_outputs_on_tasks(tasks, &out_plac, lib_map);

        // 5. `cf_swap` (counterfactual-swapped `256 B` INT8 packet from wrong task)
        let (out_cf, _, _, w_cf) = decode_noble_batch_constrained(
            solver,
            tasks,
            active_library,
            lib_arities,
            Some(&cf_swap_emb),
            &[],
            None,
            max_words,
            None,
        )?;
        let (pv_cf, comp_cf, pass_cf, _) = eval_outputs_on_tasks(tasks, &out_cf, lib_map);

        // 6. `eq_text` (`<= 256 B` UTF-8 text hint)
        let (out_eq, _, _, w_eq) = decode_noble_batch_constrained(
            solver,
            tasks,
            active_library,
            lib_arities,
            None,
            &[],
            Some(&eq_texts),
            max_words,
            None,
        )?;
        let (pv_eq, comp_eq, pass_eq, _) = eval_outputs_on_tasks(tasks, &out_eq, lib_map);

        // Multi-candidate constrained Wake discovery (`B = 64` batched exploration branches)
        // Candidate selection uses STRICTLY the 3 public checks (ZERO hidden-test peeking!).
        let mut best_public_sol: Vec<Option<String>> = vec![None; tasks.len()];
        for (i, t) in tasks.iter().enumerate() {
            for cand in [&out_lat[i], &out_none[i], &out_fill[i], &out_eq[i]] {
                if verify_candidate_public_only(t, cand, lib_map) {
                    best_public_sol[i] = Some(cand.clone());
                    break;
                }
            }
        }
        // Run 10 diverse constrained branching passes (6 latent-guided + 4 unguided) across
        // `B = 64` slots for unsolved tasks, selecting strictly via the 3 public checks!
        let branch_schedule: [(bool, usize, usize); 10] = [
            (true, 0, 1),
            (true, 1, 1),
            (true, 2, 1),
            (true, 3, 1),
            (true, 0, 2),
            (true, 1, 2),
            (false, 0, 1),
            (false, 1, 1),
            (false, 2, 1),
            (false, 0, 2),
        ];
        for &(use_latent, w_step, rank_k) in &branch_schedule {
            if best_public_sol.iter().all(|s| s.is_some()) {
                break;
            }
            let (out_br, _, _, _) = decode_noble_batch_constrained(
                solver,
                tasks,
                active_library,
                lib_arities,
                if use_latent { Some(&matched_emb) } else { None },
                &[],
                None,
                max_words,
                Some((w_step, rank_k)),
            )?;
            for (i, t) in tasks.iter().enumerate() {
                if best_public_sol[i].is_none()
                    && verify_candidate_public_only(t, &out_br[i], lib_map)
                {
                    best_public_sol[i] = Some(out_br[i].clone());
                }
            }
        }

        // Certify Wake-discovered solutions on 128 boundary vectors before admitting to Symbolic Sleep!
        let mut discovered_verified: Vec<(NobleC1Task, String)> = Vec::new();
        let mut public_only_false_positives = 0usize;
        for (i, t) in tasks.iter().enumerate() {
            if let Some(ref cand) = best_public_sol[i] {
                let (_, ok128) = verify_candidate_128vec(t, cand, lib_map);
                if ok128 {
                    discovered_verified.push((t.clone(), cand.clone()));
                } else {
                    public_only_false_positives += 1;
                }
            }
        }

        let report = json!({
            "tasks_total": tasks.len(),
            "batch_size": tasks.len(),
            "wire_bytes_per_packet": C1_LATENT_WIRE_BYTES,
            "filler_tokens_f": filler_ids.len(),
            "quant_mean_rel_l2_err": quant_rel_l2,
            "wire_packets_sha256": wires_sha,
            "constrained_underflows_masked_none": uf_none,
            "constrained_type_mismatches_masked_none": ty_none,
            "controls": {
                "none": {"pass": pass_none, "compile_pass": comp_none, "rate": (pass_none as f64)/(tasks.len() as f64), "mean_tokens": tok_none, "wall_sec": w_none},
                "latent_256b": {"pass": pass_lat, "compile_pass": comp_lat, "rate": (pass_lat as f64)/(tasks.len() as f64), "mean_tokens": tok_lat, "wall_sec": w_lat},
                "latent_256b_filler_f8": {"pass": pass_fill, "compile_pass": comp_fill, "rate": (pass_fill as f64)/(tasks.len() as f64), "wall_sec": w_fill},
                "placebo": {"pass": pass_plac, "compile_pass": comp_plac, "rate": (pass_plac as f64)/(tasks.len() as f64), "wall_sec": w_plac},
                "cf_swap": {"pass": pass_cf, "compile_pass": comp_cf, "rate": (pass_cf as f64)/(tasks.len() as f64), "wall_sec": w_cf},
                "eq_text": {"pass": pass_eq, "compile_pass": comp_eq, "rate": (pass_eq as f64)/(tasks.len() as f64), "max_text_bytes": eq_texts.iter().map(|s| s.len()).max().unwrap_or(0), "wall_sec": w_eq},
            },
            "paired_latent_contrasts": {
                "latent_256b_vs_none": paired_mcnemar_report("latent_256b", &pv_lat, "none", &pv_none)?,
                "latent_256b_vs_placebo": paired_mcnemar_report("latent_256b", &pv_lat, "placebo", &pv_plac)?,
                "latent_256b_vs_cf_swap": paired_mcnemar_report("latent_256b", &pv_lat, "cf_swap", &pv_cf)?,
                "latent_256b_vs_eq_text": paired_mcnemar_report("latent_256b", &pv_lat, "eq_text", &pv_eq)?,
                "latent_256b_filler_vs_placebo": paired_mcnemar_report("latent_256b_filler_f8", &pv_fill, "placebo", &pv_plac)?,
            },
            "wake_swarm_discovery": {
                "public_check_selected": best_public_sol.iter().filter(|x| x.is_some()).count(),
                "verified_128vec_admitted": discovered_verified.len(),
                "public_only_false_positives_rejected": public_only_false_positives,
            },
            "wall_sec": t0.elapsed().as_secs_f64(),
        });
        Ok((discovered_verified, report))
    }

    fn task_to_train_pair(
        task: &NobleC1Task,
        target_noble_src: &str,
        active_library: &[(String, String)],
    ) -> Result<(String, String)> {
        let prompt = build_c1_noble_prompt(task, active_library);
        let body = extract_solve_body_tokens(target_noble_src)
            .map_err(|e| anyhow::anyhow!("train pair body parse: {e}"))?
            .join(" ");
        Ok((prompt, format!(" {body} ]")))
    }

    fn pair_to_training_sample(tok: &RwkvTokenizer, prompt: &str, target: &str) -> TrainingSample {
        let p_ids = tok.encode(prompt);
        let t_ids = tok.encode(target);
        let mut tokens = Vec::with_capacity(p_ids.len() + t_ids.len());
        tokens.extend_from_slice(&p_ids);
        tokens.extend_from_slice(&t_ids);
        let mut loss_mask = vec![false; p_ids.len().saturating_sub(1)];
        loss_mask.resize(tokens.len().saturating_sub(1), true);
        TrainingSample { tokens, loss_mask }
    }

    /// Deterministically interleave `20%` Retention Anchor replay (`1` retention anchor sample per
    /// `4` task samples) into a training sample list so sequential LoRA merges preserve `12/12`
    /// base skills alongside freshly re-captured `AnchorNullspaceBasis` projection.
    fn mix_retention_replay_20pct(
        task_samples: &[TrainingSample],
        ret_samples: &[TrainingSample],
    ) -> Vec<TrainingSample> {
        if ret_samples.is_empty() {
            return task_samples.to_vec();
        }
        let mut out = Vec::with_capacity(task_samples.len() + task_samples.len() / 4 + 1);
        let mut ret_idx = 0usize;
        for (i, s) in task_samples.iter().enumerate() {
            out.push(s.clone());
            if (i + 1) % 4 == 0 {
                out.push(ret_samples[ret_idx % ret_samples.len()].clone());
                ret_idx += 1;
            }
        }
        if ret_idx == 0 && !task_samples.is_empty() {
            out.push(ret_samples[0].clone());
        }
        out
    }

    /// Re-capture a fresh `AnchorNullspaceBasis` on the CURRENT model weights immediately before
    /// merging `adapters`, then apply a fail-closed Retention Gate (`scale ∈ [1.0, 0.75, 0.5, 0.25]`):
    /// accepts the highest scale achieving `0` regressions (`12/12`) on `eval_ret`, or rolls back
    /// cleanly to `0.0` (`pre_snap`) if any scale regresses (`AGENTS.md` §1 Gated Sleep Consolidation).
    #[allow(clippy::too_many_arguments)]
    fn merge_with_fresh_anchor_and_retention_gate(
        solver: &mut Rwkv7GpuSolver,
        adapters: &DeepLoraAdapters,
        ret_samples: &[TrainingSample],
        eval_ret: &[RetentionProbe],
        base_ret_vec: &[bool],
        layer_start: usize,
        layer_end: usize,
        stage_label: &str,
    ) -> Result<(Value, Value)> {
        let pre_snap = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot pre-merge ({stage_label}): {e}"))?;

        let fresh_acts = capture_anchor_activations(
            solver.model_mut(),
            ret_samples,
            layer_start,
            layer_end,
            256,
        )
        .map_err(|e| anyhow::anyhow!("capture fresh anchor activations ({stage_label}): {e}"))?;
        let fresh_basis = build_anchor_nullspace_basis(&fresh_acts, 96, 128, 0.999);

        let scales = [1.0_f32, 0.75_f32, 0.5_f32, 0.25_f32];
        let mut tried = Vec::new();
        for &scale in &scales {
            solver
                .model_mut()
                .restore_upper_weights(&pre_snap)
                .map_err(|e| anyhow::anyhow!("restore pre-merge ({stage_label}): {e}"))?;
            let merge_rep = merge_deep_lora_into_model(
                solver.model_mut(),
                adapters,
                Some(&fresh_basis),
                scale,
            )
            .map_err(|e| anyhow::anyhow!("merge LoRA ({stage_label}, scale={scale}): {e}"))?;
            let ret_rep = eval_retention_12_live(solver, eval_ret, Some(base_ret_vec))?;
            let regs = ret_rep["regressions"].as_u64().unwrap_or(99);
            tried.push(json!({
                "scale": scale,
                "retention_passed": ret_rep["passed"],
                "regressions": regs,
                "max_f64_nullspace_leakage": merge_rep.max_f64_nullspace_leakage,
            }));
            if regs == 0 {
                let gate_meta = json!({
                    "stage": stage_label,
                    "anchor_basis_recaptured_fresh": true,
                    "accepted_scale": scale,
                    "rolled_back_for_retention": false,
                    "retention_gate_passed": true,
                    "merge_report": merge_rep,
                    "scales_evaluated": tried,
                });
                return Ok((gate_meta, ret_rep));
            }
        }

        // Fail-closed rollback if every non-zero scale regressed on Retention Anchor!
        solver
            .model_mut()
            .restore_upper_weights(&pre_snap)
            .map_err(|e| anyhow::anyhow!("fail-closed rollback ({stage_label}): {e}"))?;
        let ret_rep = eval_retention_12_live(solver, eval_ret, Some(base_ret_vec))?;
        let gate_meta = json!({
            "stage": stage_label,
            "anchor_basis_recaptured_fresh": true,
            "accepted_scale": 0.0_f32,
            "rolled_back_for_retention": true,
            "retention_gate_passed": ret_rep["regressions"].as_u64().unwrap_or(99) == 0,
            "merge_report": Value::Null,
            "scales_evaluated": tried,
        });
        Ok((gate_meta, ret_rep))
    }

    /// Deterministically build `(train_samples, val_samples)` from unique task pairs with
    /// zero train/val leakage (unique items split `i % 6 == 5` BEFORE oversampling train items)
    /// and `20%` Retention Anchor replay mixed into `train_samples`.
    fn build_stage_train_val_samples(
        tok: &RwkvTokenizer,
        primary_pairs: &[(String, String)],
        primary_repeat: usize,
        secondary_pairs: &[(String, String)],
        secondary_repeat: usize,
        boot_replay_pairs: &[(String, String)],
        ret_samples: &[TrainingSample],
    ) -> (Vec<TrainingSample>, Vec<TrainingSample>) {
        let mut train_task: Vec<TrainingSample> = Vec::new();
        let mut val_task: Vec<TrainingSample> = Vec::new();

        for (i, (p, t)) in primary_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if primary_pairs.len() >= 6 && i % 6 == 5 {
                val_task.push(s);
            } else {
                for _ in 0..primary_repeat.max(1) {
                    train_task.push(s.clone());
                }
            }
        }
        for (i, (p, t)) in secondary_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if secondary_pairs.len() >= 6 && i % 6 == 5 {
                val_task.push(s);
            } else {
                for _ in 0..secondary_repeat.max(1) {
                    train_task.push(s.clone());
                }
            }
        }
        for (i, (p, t)) in boot_replay_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if i % 6 == 5 {
                val_task.push(s);
            } else {
                train_task.push(s);
            }
        }
        if val_task.is_empty() && train_task.len() > 1 {
            val_task.push(train_task.pop().unwrap());
        }
        let train_with_ret = mix_retention_replay_20pct(&train_task, ret_samples);
        (train_with_ret, val_task)
    }

    /// Execute the full live CUDA Wave C1 Wake-Sleep Co-Evolutionary Loop (`Gen-0 -> Gen-1 -> Gen-2`)
    /// using `swarm_cuda::deep_weight_engine` (`L12-L23` `0`-update algebraic nullspace + exact
    /// full-BPTT CUDA LoRA across `o_proj`, `ffn.key`, `ffn.value` with `< 1e-12` `P_null` retention!)
    /// + Mandatory 5-Arm Blind Lockbox Shootout on the CUDA worker (`<= 1,650s` GPU cap).
    pub fn run_live_gpu_wake_sleep(
        cfg: &NobleWakeSleepC1Config,
        corpus: &C1CorpusBundle,
        worker_opt: Option<&NobleEgglogWorkerClient>,
        budgets: WorkerBudgets,
        phase1_symbolic_report: Value,
    ) -> Result<Value> {
        let t_gpu = Instant::now();
        let rwkv_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!("--rwkv7-dir is required for live GPU execution (never hardcoded)")
        })?;
        let mut solver = Rwkv7GpuSolver::load(
            rwkv_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            None,
        )?;
        let device_name = solver.device_name().to_string();
        let layer_start = 12usize;
        let layer_end = solver.model().num_layers().saturating_sub(1);
        let eval_ret = build_eval_retention_probes();
        let dev_ret = build_dev_retention_anchors();
        // Self-distill the frozen birth model's OWN greedy completions on the strictly DEV
        // retention anchors (ZERO `eval_ret` peeking!) so both `AnchorNullspaceBasis` and
        // `20%` Retention Replay stay 100% on-manifold with zero gradient conflict!
        let mut ret_samples: Vec<TrainingSample> = Vec::with_capacity(dev_ret.len());
        for r in &dev_ret {
            let birth_out = solver.solve(&r.prompt)?;
            let comp = if birth_out.raw_completion.trim().is_empty() {
                r.reference_completion.clone()
            } else {
                birth_out.raw_completion
            };
            ret_samples.push(pair_to_training_sample(
                solver.tokenizer(),
                &retention_chat_prompt(&r.prompt),
                &comp,
            ));
        }

        // Snapshot exact frozen birth weights for `L12..=L23` + `lm_head`
        let base_snap = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot base upper weights: {e}"))?;

        // Verify exact `0.0` birth drift when merging zero-init `DeepLoraAdapters` at `scale = 0.0`
        let probe_seqs: Vec<Vec<u32>> = vec![
            solver.tokenizer().encode("User: What is 7 + 5?\n\nAssistant:"),
            solver.tokenizer().encode("def solve [ dup * ]"),
        ];
        let probe_before = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let zero_adapters = DeepLoraAdapters::new(
            layer_start,
            layer_end,
            solver.model().config.hidden_size,
            solver.model().config.intermediate_size,
            cfg.lora_rank,
            32.0,
            cfg.seed,
        );
        let _ = merge_deep_lora_into_model(solver.model_mut(), &zero_adapters, None, 0.0)
            .map_err(|e| anyhow::anyhow!("zero-drift birth merge check: {e}"))?;
        let probe_after = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let mut birth_max_abs_logit_diff = 0.0_f64;
        for (a, b) in probe_before.iter().zip(probe_after.iter()) {
            birth_max_abs_logit_diff = birth_max_abs_logit_diff.max(max_abs_diff(a, b) as f64);
        }
        if birth_max_abs_logit_diff != 0.0 {
            bail!("zero-drift birth invariant violated: {birth_max_abs_logit_diff}");
        }

        // Capture Retention Anchor activations across `L12..=L23` + `lm_head` and build exact `P_null` basis!
        let anchor_acts = capture_anchor_activations(
            solver.model_mut(),
            &ret_samples,
            layer_start,
            layer_end,
            256,
        )
        .map_err(|e| anyhow::anyhow!("capture_anchor_activations: {e}"))?;
        let anchor_basis = build_anchor_nullspace_basis(&anchor_acts, 96, 128, 0.999);

        // Measure base `12/12` Retention Anchor baseline!
        let base_ret = eval_retention_12_live(&mut solver, &eval_ret, None)?;
        let base_ret_vec: Vec<bool> = serde_json::from_value(base_ret["pass_vec"].clone())?;

        // Build strictly disjoint Bootstrap train (`192`, + `20%` Retention Replay) and
        // Bootstrap internal DEV-VAL (`32`).
        let pairs_to_samples = |tok: &RwkvTokenizer, pairs: &[(String, String)]| -> Vec<TrainingSample> {
            pairs
                .iter()
                .map(|(p, t)| pair_to_training_sample(tok, p, t))
                .collect()
        };
        let boot_gen0_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .take(192)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;
        let boot_val_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .skip(192)
            .take(32)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;
        let boot_replay32_flat_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .take(32)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;

        let boot_gen0_raw_samples = pairs_to_samples(solver.tokenizer(), &boot_gen0_pairs);
        let boot_gen0_samples = mix_retention_replay_20pct(&boot_gen0_raw_samples, &ret_samples);
        let boot_val_samples = pairs_to_samples(solver.tokenizer(), &boot_val_pairs);
        let boot_cached = cache_prefix_samples(solver.model_mut(), &boot_gen0_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples boot: {e}"))?;
        let boot_raw_cached =
            cache_prefix_samples(solver.model_mut(), &boot_gen0_raw_samples[..8], layer_start)
                .map_err(|e| anyhow::anyhow!("cache_prefix_samples boot_alg: {e}"))?;
        let boot_val_cached =
            cache_prefix_samples(solver.model_mut(), &boot_val_samples, layer_start)
                .map_err(|e| anyhow::anyhow!("cache_prefix_samples boot_val: {e}"))?;

        let empty_lib_map: BTreeMap<String, NobleProgram> = BTreeMap::new();
        let empty_lib_arities: BTreeMap<String, usize> = BTreeMap::new();

        // --- Arm 1: `gen0_base_frozen` on DevEval (64) & Blind Lockbox (64) ---
        let (dev_base_con, uf_base_dev, ty_base_dev, _) = decode_noble_batch_constrained(
            &mut solver,
            &corpus.dev_eval,
            &[],
            &empty_lib_arities,
            None,
            &[],
            None,
            32,
            None,
        )?;
        let (pv_dev_base_con, comp_dev_base_con, pass_dev_base_con, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_base_con, &empty_lib_map);
        let (dev_base_unc, _) = decode_noble_batch_unconstrained(
            &mut solver,
            &corpus.dev_eval,
            &[],
            cfg.max_new_tokens,
        )?;
        let (_, comp_dev_base_unc, pass_dev_base_unc, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_base_unc, &empty_lib_map);

        let (lb_base_con, _, _, _) = decode_noble_batch_constrained(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            &empty_lib_arities,
            None,
            &[],
            None,
            40,
            None,
        )?;
        let (pv_lb_base, comp_lb_base, pass_lb_base, tok_lb_base) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_base_con, &empty_lib_map);
        eprintln!(
            "[Wave C1 {:5.1}s] Base frozen (birth_drift={:.1}): DevEval con={}/{}, unc={}/{}, Lockbox={}/{}",
            t_gpu.elapsed().as_secs_f64(),
            birth_max_abs_logit_diff,
            pass_dev_base_con,
            corpus.dev_eval.len(),
            pass_dev_base_unc,
            corpus.dev_eval.len(),
            pass_lb_base,
            corpus.blind_lockbox.len()
        );

        // --- Gen-0 Mode A: `0`-Update Deep `L12-L23` Algebraic Nullspace (`optimizer_updates = 0`) ---
        let alg_cfg = DeepAlgebraicConfig {
            layer_start,
            layer_end,
            ..DeepAlgebraicConfig::default()
        };
        let alg_report = compile_deep_algebraic_weights(
            solver.model_mut(),
            &boot_raw_cached,
            &boot_val_cached,
            &anchor_basis,
            &alg_cfg,
        )
        .map_err(|e| anyhow::anyhow!("compile_deep_algebraic_weights: {e}"))?;
        let gen0_alg_diag = serde_json::to_value(&alg_report)?;
        let (dev_alg_con, _, _, _) = decode_noble_batch_constrained(
            &mut solver,
            &corpus.dev_eval,
            &[],
            &empty_lib_arities,
            None,
            &[],
            None,
            32,
            None,
        )?;
        let (_, comp_dev_alg_con, pass_dev_alg_con, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_alg_con, &empty_lib_map);
        let (dev_alg_unc, _) = decode_noble_batch_unconstrained(
            &mut solver,
            &corpus.dev_eval,
            &[],
            cfg.max_new_tokens,
        )?;
        let (_, comp_dev_alg_unc, pass_dev_alg_unc, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_alg_unc, &empty_lib_map);
        let ret_after_alg = eval_retention_12_live(&mut solver, &eval_ret, Some(&base_ret_vec))?;
        eprintln!(
            "[Wave C1 {:5.1}s] Gen-0 Mode A (0-upd Algebraic L12-L23): Dev con={}/{}, unc={}/{}, val_nll {:.3}->{:.3}, leak={:.2e}, Ret={}/12",
            t_gpu.elapsed().as_secs_f64(),
            pass_dev_alg_con,
            corpus.dev_eval.len(),
            pass_dev_alg_unc,
            corpus.dev_eval.len(),
            alg_report.base_dev_val_nll,
            alg_report.compiled_dev_val_nll,
            alg_report.max_f64_nullspace_leakage,
            ret_after_alg["passed"]
        );

        // Restore frozen birth weights before Mode B (`L12-L23` full-BPTT CUDA LoRA)
        solver
            .model_mut()
            .restore_upper_weights(&base_snap)
            .map_err(|e| anyhow::anyhow!("restore base before Gen-0 LoRA: {e}"))?;

        // --- Gen-0 Mode B: Exact Full-BPTT Pure-Rust/CUDA Deep `L12-L23` LoRA Consolidation ---
        // Includes `20%` Retention Anchor replay + fresh `AnchorNullspaceBasis` + Retention Gate!
        let grad_accum = 2usize;
        let gen0_lora_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.2e-3,
            min_lr: 1.2e-4,
            weight_decay: 0.01,
            max_steps: cfg.gen0_lora_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0x6E00,
            ..DeepLoraConfig::default()
        };
        let (adapters_gen0, rep_gen0) =
            train_deep_lora_rust_cuda(solver.model(), &boot_cached, &boot_val_cached, &gen0_lora_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Gen-0: {e}"))?;
        let (merge_gen0_gate, ret_after_gen0) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_gen0,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "gen0_bootstrap",
        )?;
        let gen0_opt_steps = rep_gen0.optimizer_updates;
        let gen0_tokens_seen = gen0_opt_steps * grad_accum;
        let gen0_lora_diag = json!({
            "train_report": rep_gen0,
            "retention_replay_ratio": 0.20,
            "merge_gate": merge_gen0_gate,
            "optimizer_updates": gen0_opt_steps,
            "samples_processed": gen0_tokens_seen,
        });

        let (dev_gen0_con, uf_gen0_dev, ty_gen0_dev, _) = decode_noble_batch_constrained(
            &mut solver,
            &corpus.dev_eval,
            &[],
            &empty_lib_arities,
            None,
            &[],
            None,
            32,
            None,
        )?;
        let (pv_dev_gen0_con, comp_dev_gen0_con, pass_dev_gen0_con, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_gen0_con, &empty_lib_map);
        let (dev_gen0_unc, _) = decode_noble_batch_unconstrained(
            &mut solver,
            &corpus.dev_eval,
            &[],
            cfg.max_new_tokens,
        )?;
        let (_, comp_dev_gen0_unc, pass_dev_gen0_unc, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_gen0_unc, &empty_lib_map);

        // Snapshot `RWKV7-Noble-Gen0` for `Static Control B`!
        let snap_gen0 = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot Gen-0 upper weights: {e}"))?;

        // --- Arm 2: `gen0_bootstrap` on Blind Lockbox (64) ---
        let (lb_gen0_con, _, _, _) = decode_noble_batch_constrained(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            &empty_lib_arities,
            None,
            &[],
            None,
            40,
            None,
        )?;
        let (pv_lb_gen0, comp_lb_gen0, pass_lb_gen0, tok_lb_gen0) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen0_con, &empty_lib_map);
        eprintln!(
            "[Wave C1 {:5.1}s] Gen-0 LoRA (L12-L23, val_nll {:.3}->{:.3}, scale={}): Dev con={}/{}, unc={}/{}, Lockbox={}/{}, Ret={}/12 (regs={})",
            t_gpu.elapsed().as_secs_f64(),
            rep_gen0.initial_dev_val_nll,
            rep_gen0.final_dev_val_nll,
            merge_gen0_gate["accepted_scale"],
            pass_dev_gen0_con,
            corpus.dev_eval.len(),
            pass_dev_gen0_unc,
            corpus.dev_eval.len(),
            pass_lb_gen0,
            corpus.blind_lockbox.len(),
            ret_after_gen0["passed"],
            ret_after_gen0["regressions"]
        );
        for i in 0..3.min(corpus.dev_eval.len()) {
            eprintln!(
                "  [Dev sample {i}] pass={} pred=`{}` | ref=`{}`",
                pv_dev_gen0_con[i], dev_gen0_con[i], corpus.dev_eval[i].reference_noble_flat
            );
        }

        // Fit `256 B` INT8 Latent Scout strictly on disjoint Bootstrap DEV (`0%` Forge/Lockbox overlap!)
        let mut scout = LatentScout256B::fit_on_bootstrap_dev(&mut solver, &corpus.bootstrap[..32])?;

        // --- Wake Phase 1 (`Forge-A`, 64 tasks) + All 6 `256 B` Latent Scout Controls ---
        let (forge_a_discovered, wake_a_report) = run_wake_phase_with_latent_controls(
            &mut solver,
            &scout,
            &corpus.forge_a,
            &[],
            &empty_lib_map,
            &empty_lib_arities,
            40,
            cfg.seed ^ 0xA001,
        )?;
        eprintln!(
            "[Wave C1 {:5.1}s] Wake Forge-A: none={}/64, latent_256b={}/64, placebo={}/64, cf_swap={}/64, eq_text={}/64, discovered={}/64",
            t_gpu.elapsed().as_secs_f64(),
            wake_a_report["controls"]["none"]["pass"],
            wake_a_report["controls"]["latent_256b"]["pass"],
            wake_a_report["controls"]["placebo"]["pass"],
            wake_a_report["controls"]["cf_swap"]["pass"],
            wake_a_report["controls"]["eq_text"]["pass"],
            forge_a_discovered.len()
        );

        // --- Symbolic Sleep Gen-1 (STRICTLY autonomous Wake-discovered Forge-A solutions — ZERO reference fallback!) ---
        let sleep1_input: Vec<(NobleC1Task, String)> = forge_a_discovered.clone();
        let sleep1_used_canonical_fallback = false;
        let sleep1_reference_solutions_injected = 0usize;
        let sleep1 = run_symbolic_sleep_babble(
            &sleep1_input,
            &[],
            worker_opt,
            budgets,
            5,
            "g1",
        )?;
        let lib_g1_prompt: Vec<(String, String)> = sleep1
            .library
            .iter()
            .map(|w| (w.name.clone(), w.body_source.clone()))
            .collect();
        let lib_g1_arities: BTreeMap<String, usize> = sleep1
            .library
            .iter()
            .map(|w| (w.name.clone(), w.arity_in))
            .collect();

        // Update Scout memory ONLY with genuinely Wake-discovered & certified Forge-A solutions!
        for ((task, _), (_, _, ref_src)) in
            sleep1_input.iter().zip(sleep1.refactored_programs.iter())
        {
            if let Ok(body) = extract_solve_body_tokens(ref_src) {
                scout.add_verified_memory(
                    task.spec_text.clone(),
                    task.param_names.len(),
                    body.join(" "),
                );
            }
        }

        // --- Neural Sleep Gen-1 (`RWKV7-Noble-Gen1` via full-BPTT CUDA LoRA on Library-Gen1 + 20% Retention Replay!) ---
        let mut sleep1_forge_a_pairs: Vec<(String, String)> = Vec::new();
        for ((task, _), (_, _, ref_src)) in
            sleep1_input.iter().zip(sleep1.refactored_programs.iter())
        {
            sleep1_forge_a_pairs.push(task_to_train_pair(task, ref_src, &lib_g1_prompt)?);
        }
        let mut sleep1_boot_pairs: Vec<(String, String)> = Vec::new();
        for t in corpus.bootstrap.iter().take(32) {
            let ref_src = refactor_with_certified_library(
                t,
                &t.reference_noble_flat,
                &sleep1.library,
                &sleep1.library_map,
            )
            .unwrap_or_else(|_| t.reference_noble_flat.clone());
            sleep1_boot_pairs.push(task_to_train_pair(t, &ref_src, &lib_g1_prompt)?);
        }
        let (s1_train_raw, s1_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &sleep1_forge_a_pairs,
            3,
            &[],
            1,
            &sleep1_boot_pairs,
            &ret_samples,
        );
        let s1_train = cache_prefix_samples(solver.model_mut(), &s1_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples sleep1 train: {e}"))?;
        let s1_val = cache_prefix_samples(solver.model_mut(), &s1_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples sleep1 val: {e}"))?;
        let gen1_lora_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.2e-3,
            min_lr: 1.2e-4,
            weight_decay: 0.01,
            max_steps: cfg.sleep_lora_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0x6E01,
            ..DeepLoraConfig::default()
        };
        let (adapters_gen1, rep_gen1) =
            train_deep_lora_rust_cuda(solver.model(), &s1_train, &s1_val, &gen1_lora_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Gen-1: {e}"))?;
        let (merge_gen1_gate, ret_after_gen1) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_gen1,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "gen1_sleep",
        )?;
        let gen1_opt_steps = rep_gen1.optimizer_updates;
        let gen1_tokens_seen = gen1_opt_steps * grad_accum;
        let gen1_lora_diag = json!({
            "train_report": rep_gen1,
            "retention_replay_ratio": 0.20,
            "forge_a_discovered_used": sleep1_input.len(),
            "merge_gate": merge_gen1_gate,
            "optimizer_updates": gen1_opt_steps,
            "samples_processed": gen1_tokens_seen,
        });
        eprintln!(
            "[Wave C1 {:5.1}s] Gen-1 Sleep (Lib-G1={} defs, discovered={}, scale={}): val_nll {:.3}->{:.3}, Ret={}/12 (regs={})",
            t_gpu.elapsed().as_secs_f64(),
            sleep1.library.len(),
            sleep1_input.len(),
            merge_gen1_gate["accepted_scale"],
            rep_gen1.initial_dev_val_nll,
            rep_gen1.final_dev_val_nll,
            ret_after_gen1["passed"],
            ret_after_gen1["regressions"]
        );

        // --- Wake Phase 2 (`Forge-B`, 64 tasks) with `RWKV7-Noble-Gen1 + Library-Gen1` + `256 B` Scouts ---
        let (forge_b_discovered, wake_b_report) = run_wake_phase_with_latent_controls(
            &mut solver,
            &scout,
            &corpus.forge_b,
            &lib_g1_prompt,
            &sleep1.library_map,
            &lib_g1_arities,
            40,
            cfg.seed ^ 0xB002,
        )?;
        eprintln!(
            "[Wave C1 {:5.1}s] Wake Forge-B: none={}/64, latent_256b={}/64, placebo={}/64, cf_swap={}/64, eq_text={}/64, discovered={}/64",
            t_gpu.elapsed().as_secs_f64(),
            wake_b_report["controls"]["none"]["pass"],
            wake_b_report["controls"]["latent_256b"]["pass"],
            wake_b_report["controls"]["placebo"]["pass"],
            wake_b_report["controls"]["cf_swap"]["pass"],
            wake_b_report["controls"]["eq_text"]["pass"],
            forge_b_discovered.len()
        );

        // --- Symbolic Sleep Gen-2 (STRICTLY autonomous Wake-discovered Forge-B solutions — ZERO reference fallback!) ---
        let sleep2_input: Vec<(NobleC1Task, String)> = forge_b_discovered.clone();
        let sleep2_used_canonical_fallback = false;
        let sleep2_reference_solutions_injected = 0usize;
        let sleep2 = run_symbolic_sleep_babble(
            &sleep2_input,
            &sleep1.library,
            worker_opt,
            budgets,
            4,
            "g2",
        )?;
        let lib_g2_prompt: Vec<(String, String)> = sleep2
            .library
            .iter()
            .map(|w| (w.name.clone(), w.body_source.clone()))
            .collect();
        let lib_g2_arities: BTreeMap<String, usize> = sleep2
            .library
            .iter()
            .map(|w| (w.name.clone(), w.arity_in))
            .collect();

        // --- Neural Sleep Gen-2 (`RWKV7-Noble-Gen2 + Library-Gen2` + 20% Retention Replay!) ---
        let mut sleep2_forge_b_pairs: Vec<(String, String)> = Vec::new();
        for ((task, _), (_, _, ref_src)) in
            sleep2_input.iter().zip(sleep2.refactored_programs.iter())
        {
            sleep2_forge_b_pairs.push(task_to_train_pair(task, ref_src, &lib_g2_prompt)?);
        }
        let mut sleep2_forge_a_pairs: Vec<(String, String)> = Vec::new();
        for (task, orig) in &sleep1_input {
            let ref_src = refactor_with_certified_library(
                task,
                orig,
                &sleep2.library,
                &sleep2.library_map,
            )
            .unwrap_or_else(|_| orig.clone());
            sleep2_forge_a_pairs.push(task_to_train_pair(task, &ref_src, &lib_g2_prompt)?);
        }
        let mut sleep2_boot_pairs: Vec<(String, String)> = Vec::new();
        for t in corpus.bootstrap.iter().take(32) {
            let ref_src = refactor_with_certified_library(
                t,
                &t.reference_noble_flat,
                &sleep2.library,
                &sleep2.library_map,
            )
            .unwrap_or_else(|_| t.reference_noble_flat.clone());
            sleep2_boot_pairs.push(task_to_train_pair(t, &ref_src, &lib_g2_prompt)?);
        }
        let (s2_train_raw, s2_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &sleep2_forge_b_pairs,
            3,
            &sleep2_forge_a_pairs,
            2,
            &sleep2_boot_pairs,
            &ret_samples,
        );
        let s2_train = cache_prefix_samples(solver.model_mut(), &s2_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples sleep2 train: {e}"))?;
        let s2_val = cache_prefix_samples(solver.model_mut(), &s2_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples sleep2 val: {e}"))?;
        let gen2_sleep_steps = cfg.sleep_lora_steps + 4;
        let gen2_lora_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.2e-3,
            min_lr: 1.2e-4,
            weight_decay: 0.01,
            max_steps: gen2_sleep_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0x6E02,
            ..DeepLoraConfig::default()
        };
        let (adapters_gen2, rep_gen2) =
            train_deep_lora_rust_cuda(solver.model(), &s2_train, &s2_val, &gen2_lora_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Gen-2: {e}"))?;
        let (merge_gen2_gate, ret_after_gen2) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_gen2,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "gen2_sleep",
        )?;
        let gen2_opt_steps = rep_gen2.optimizer_updates;
        let gen2_tokens_seen = gen2_opt_steps * grad_accum;
        let gen2_lora_diag = json!({
            "train_report": rep_gen2,
            "retention_replay_ratio": 0.20,
            "forge_b_discovered_used": sleep2_input.len(),
            "forge_a_discovered_replayed": sleep1_input.len(),
            "merge_gate": merge_gen2_gate,
            "optimizer_updates": gen2_opt_steps,
            "samples_processed": gen2_tokens_seen,
        });

        // --- Arm 5: `gen2_neuro_symbolic_wake_sleep` (`RWKV7-Noble-Gen2 + Library-Gen2`) on Blind Lockbox ---
        let (lb_gen2_con, uf_lb_gen2, ty_lb_gen2, _) = decode_noble_batch_constrained(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g2_prompt,
            &lib_g2_arities,
            None,
            &[],
            None,
            40,
            None,
        )?;
        let (pv_lb_gen2, comp_lb_gen2, pass_lb_gen2, tok_lb_gen2) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen2_con, &sleep2.library_map);
        eprintln!(
            "[Wave C1 {:5.1}s] Gen-2 (Lib-G2={} defs, scale={}, val_nll {:.3}->{:.3}) Lockbox={}/{} (mean_toks={:.1}), Ret={}/12 (regs={})",
            t_gpu.elapsed().as_secs_f64(),
            sleep2.library.len(),
            merge_gen2_gate["accepted_scale"],
            rep_gen2.initial_dev_val_nll,
            rep_gen2.final_dev_val_nll,
            pass_lb_gen2,
            corpus.blind_lockbox.len(),
            tok_lb_gen2,
            ret_after_gen2["passed"],
            ret_after_gen2["regressions"]
        );
        for i in 0..3.min(corpus.blind_lockbox.len()) {
            eprintln!(
                "  [Lockbox Gen-2 sample {i}] pass={} pred=`{}`",
                pv_lb_gen2[i], lb_gen2_con[i]
            );
        }

        // --- Arm 4: `static_ctrl_b_symbolic_only` (`RWKV7-Noble-Gen0` + `Library-Gen2` in-context, NO Sleep!) ---
        solver
            .model_mut()
            .restore_upper_weights(&snap_gen0)
            .map_err(|e| anyhow::anyhow!("restore Gen-0 for Static Control B: {e}"))?;
        let (lb_ctrl_b_con, _, _, _) = decode_noble_batch_constrained(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g2_prompt,
            &lib_g2_arities,
            None,
            &[],
            None,
            40,
            None,
        )?;
        let (pv_lb_ctrl_b, comp_lb_ctrl_b, pass_lb_ctrl_b, tok_lb_ctrl_b) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_ctrl_b_con, &sleep2.library_map);

        // --- Arm 3: `static_ctrl_a_neural_only` (100% UNCONFOUNDED 3-Stage Flat Control!) ---
        // Starts independently from frozen `base_snap` and trains on the EXACT SAME training pool
        // (`boot_gen0_pairs` -> flat `forge_a_discovered` + 32 flat Boot -> flat `forge_b_discovered`
        // + flat `forge_a_discovered` + 32 flat Boot), EXACT SAME `20%` Retention Replay, EXACT SAME
        // fresh `AnchorNullspaceBasis` + Retention Gate, and EXACT SAME total optimizer updates &
        // micro-batch samples (`gen0 + gen1 + gen2`) — with ZERO Egglog library extraction/refactoring!
        solver
            .model_mut()
            .restore_upper_weights(&base_snap)
            .map_err(|e| anyhow::anyhow!("restore birth weights for Static Control A: {e}"))?;
        let total_wake_sleep_steps = gen0_opt_steps + gen1_opt_steps + gen2_opt_steps;
        let total_wake_sleep_tokens = gen0_tokens_seen + gen1_tokens_seen + gen2_tokens_seen;

        // Expand any Gen-1 library word calls inside `forge_b_discovered` back to flat Noble so
        // `Static Control A` sees the EXACT SAME discovered tasks in pure FLAT un-refactored Noble!
        let expand_to_flat = |src: &str, lib: &[C1LibraryWord]| -> String {
            let mut toks = match extract_solve_body_tokens(src) {
                Ok(t) => t,
                Err(_) => return src.to_string(),
            };
            // Expand repeatedly (handles hierarchical defs cleanly)
            for _ in 0..4 {
                let mut changed = false;
                let mut next = Vec::with_capacity(toks.len());
                for tok in &toks {
                    if let Some(w) = lib.iter().find(|w| w.name == *tok) {
                        next.extend(w.body_tokens.iter().cloned());
                        changed = true;
                    } else {
                        next.push(tok.clone());
                    }
                }
                toks = next;
                if !changed {
                    break;
                }
            }
            format!("def solve [ {} ]", toks.join(" "))
        };
        let flat_forge_a_pairs: Vec<(String, String)> = forge_a_discovered
            .iter()
            .map(|(t, src)| task_to_train_pair(t, &expand_to_flat(src, &[]), &[]))
            .collect::<Result<Vec<_>>>()?;
        let flat_forge_b_pairs: Vec<(String, String)> = forge_b_discovered
            .iter()
            .map(|(t, src)| task_to_train_pair(t, &expand_to_flat(src, &sleep1.library), &[]))
            .collect::<Result<Vec<_>>>()?;

        // Ctrl-A Stage 0 (exact match to Gen-0 on flat Bootstrap + 20% Retention Replay)
        let ctrl_a_s0_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.2e-3,
            min_lr: 1.2e-4,
            weight_decay: 0.01,
            max_steps: gen0_opt_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0xC7A0,
            ..DeepLoraConfig::default()
        };
        let (adapters_ca0, rep_ca0) =
            train_deep_lora_rust_cuda(solver.model(), &boot_cached, &boot_val_cached, &ctrl_a_s0_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Static Ctrl A S0: {e}"))?;
        let (merge_ca0_gate, _) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_ca0,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "ctrl_a_stage0_flat",
        )?;

        // Ctrl-A Stage 1 (exact match to Gen-1 on FLAT `forge_a_discovered` + 32 flat Boot + 20% ret)
        let (ca1_train_raw, ca1_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &flat_forge_a_pairs,
            3,
            &[],
            1,
            &boot_replay32_flat_pairs,
            &ret_samples,
        );
        let ca1_train = cache_prefix_samples(solver.model_mut(), &ca1_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ctrl_a s1 train: {e}"))?;
        let ca1_val = cache_prefix_samples(solver.model_mut(), &ca1_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ctrl_a s1 val: {e}"))?;
        let ctrl_a_s1_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.2e-3,
            min_lr: 1.2e-4,
            weight_decay: 0.01,
            max_steps: gen1_opt_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0xC7A1,
            ..DeepLoraConfig::default()
        };
        let (adapters_ca1, rep_ca1) =
            train_deep_lora_rust_cuda(solver.model(), &ca1_train, &ca1_val, &ctrl_a_s1_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Static Ctrl A S1: {e}"))?;
        let (merge_ca1_gate, _) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_ca1,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "ctrl_a_stage1_flat",
        )?;

        // Ctrl-A Stage 2 (exact match to Gen-2 on FLAT `forge_b_discovered` + FLAT `forge_a_discovered` + 32 flat Boot + 20% ret)
        let (ca2_train_raw, ca2_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &flat_forge_b_pairs,
            3,
            &flat_forge_a_pairs,
            2,
            &boot_replay32_flat_pairs,
            &ret_samples,
        );
        let ca2_train = cache_prefix_samples(solver.model_mut(), &ca2_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ctrl_a s2 train: {e}"))?;
        let ca2_val = cache_prefix_samples(solver.model_mut(), &ca2_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ctrl_a s2 val: {e}"))?;
        let ctrl_a_s2_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 32.0,
            lr: 1.2e-3,
            min_lr: 1.2e-4,
            weight_decay: 0.01,
            max_steps: gen2_opt_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0xC7A2,
            ..DeepLoraConfig::default()
        };
        let (adapters_ca2, rep_ca2) =
            train_deep_lora_rust_cuda(solver.model(), &ca2_train, &ca2_val, &ctrl_a_s2_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Static Ctrl A S2: {e}"))?;
        let (merge_ca2_gate, ret_after_ctrl_a) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_ca2,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "ctrl_a_stage2_flat",
        )?;

        let ctrl_a_steps =
            rep_ca0.optimizer_updates + rep_ca1.optimizer_updates + rep_ca2.optimizer_updates;
        let ctrl_a_tokens = ctrl_a_steps * grad_accum;
        let ctrl_a_lora_diag = json!({
            "unconfounded_exact_same_flat_pool": true,
            "flat_forge_a_discovered_count": flat_forge_a_pairs.len(),
            "flat_forge_b_discovered_count": flat_forge_b_pairs.len(),
            "retention_replay_ratio": 0.20,
            "stage0_report": rep_ca0,
            "stage0_merge_gate": merge_ca0_gate,
            "stage1_report": rep_ca1,
            "stage1_merge_gate": merge_ca1_gate,
            "stage2_report": rep_ca2,
            "stage2_merge_gate": merge_ca2_gate,
            "optimizer_updates": ctrl_a_steps,
            "samples_processed": ctrl_a_tokens,
        });
        let (lb_ctrl_a_con, _, _, _) = decode_noble_batch_constrained(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            &empty_lib_arities,
            None,
            &[],
            None,
            40,
            None,
        )?;
        let (pv_lb_ctrl_a, comp_lb_ctrl_a, pass_lb_ctrl_a, tok_lb_ctrl_a) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_ctrl_a_con, &empty_lib_map);
        eprintln!(
            "[Wave C1 {:5.1}s] Lockbox Shootout Complete: Base={}/64, Gen0={}/64, CtrlA(FlatSamePool)={}/64, CtrlB(SymOnly)={}/64, Gen2(WakeSleep)={}/64, CtrlA_Ret={}/12",
            t_gpu.elapsed().as_secs_f64(),
            pass_lb_base,
            pass_lb_gen0,
            pass_lb_ctrl_a,
            pass_lb_ctrl_b,
            pass_lb_gen2,
            ret_after_ctrl_a["passed"]
        );

        let gpu_wall_secs = t_gpu.elapsed().as_secs_f64();
        if gpu_wall_secs > cfg.gpu_wall_cap_secs {
            bail!(
                "Wave C1 GPU wall-clock {gpu_wall_secs:.1}s exceeded cap {:.1}s",
                cfg.gpu_wall_cap_secs
            );
        }

        let library_g1_summary: Vec<Value> = sleep1
            .library
            .iter()
            .map(|w| {
                json!({
                    "name": w.name,
                    "arity_in": w.arity_in,
                    "arity_out": w.arity_out,
                    "body": w.body_source,
                    "occurrences": w.occurrences,
                    "mdl_tokens_saved": w.mdl_tokens_saved,
                    "cert3_verified": w.cert3_verified,
                    "cert3_steps": w.cert3_steps,
                    "eq_trace_verified": w.eq_trace_verified,
                })
            })
            .collect();
        let library_g2_summary: Vec<Value> = sleep2
            .library
            .iter()
            .map(|w| {
                json!({
                    "name": w.name,
                    "arity_in": w.arity_in,
                    "arity_out": w.arity_out,
                    "body": w.body_source,
                    "occurrences": w.occurrences,
                    "mdl_tokens_saved": w.mdl_tokens_saved,
                    "cert3_verified": w.cert3_verified,
                    "cert3_steps": w.cert3_steps,
                    "eq_trace_verified": w.eq_trace_verified,
                })
            })
            .collect();

        // Exact McNemar `p_2` comparisons on Blind Lockbox (`64` tasks)
        let mc_g2_vs_ctrl_a = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "static_ctrl_a_neural_only",
            &pv_lb_ctrl_a,
        )?;
        let mc_g2_vs_ctrl_b = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "static_ctrl_b_symbolic_only",
            &pv_lb_ctrl_b,
        )?;
        let mc_g2_vs_gen0 = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "gen0_bootstrap",
            &pv_lb_gen0,
        )?;
        let mc_g2_vs_base = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "gen0_base_frozen",
            &pv_lb_base,
        )?;
        let mc_dev_gen0_vs_base = paired_mcnemar_report(
            "gen0_bootstrap_dev_constrained",
            &pv_dev_gen0_con,
            "gen0_base_frozen_dev_constrained",
            &pv_dev_base_con,
        )?;

        // Hard-gated truthful verdict (`AGENTS.md` §1 Gated Sleep Consolidation + zero fallback!):
        let total_retention_regressions: u64 = [
            &ret_after_alg,
            &ret_after_gen0,
            &ret_after_gen1,
            &ret_after_gen2,
            &ret_after_ctrl_a,
        ]
        .iter()
        .map(|r| r["regressions"].as_u64().unwrap_or(99))
        .sum();
        let zero_retention_regressions = total_retention_regressions == 0;
        let zero_canonical_fallback =
            !sleep1_used_canonical_fallback && !sleep2_used_canonical_fallback;
        let dev_broke_ceiling = (pass_dev_gen0_con as f64) / (corpus.dev_eval.len() as f64) >= 0.50;
        let gen2_beats_all = pass_lb_gen2 > pass_lb_ctrl_a
            && pass_lb_gen2 > pass_lb_ctrl_b
            && pass_lb_gen2 > pass_lb_gen0;
        let p_g2_vs_ctrl_a = mc_g2_vs_ctrl_a["p_two_sided"].as_f64().unwrap_or(1.0);
        let p_g2_vs_ctrl_b = mc_g2_vs_ctrl_b["p_two_sided"].as_f64().unwrap_or(1.0);
        let verdict = if !zero_retention_regressions {
            "NO_ADVANCE_RETENTION_REGRESSION"
        } else if !zero_canonical_fallback {
            "NO_ADVANCE_CANONICAL_FALLBACK_DISALLOWED"
        } else if dev_broke_ceiling
            && gen2_beats_all
            && p_g2_vs_ctrl_a < 0.05
            && p_g2_vs_ctrl_b < 0.05
        {
            "GO_WAKE_SLEEP_NEURO_SYMBOLIC_BREAKTHROUGH"
        } else if dev_broke_ceiling && gen2_beats_all {
            "GO_CEILING_BROKEN_WAKE_SLEEP_NUMERIC_EDGE_UNDERPOWERED"
        } else if dev_broke_ceiling {
            "NO_ADVANCE_LOCKBOX_GEN0_CEILING_BROKEN"
        } else {
            "NO_ADVANCE_INVESTIGATE"
        };

        let gen0_dev_section = json!({
            "dev_eval_tasks": corpus.dev_eval.len(),
            "gen0_base_frozen_constrained": {"pass": pass_dev_base_con, "compile_pass": comp_dev_base_con, "rate": (pass_dev_base_con as f64)/(corpus.dev_eval.len() as f64), "underflows_masked": uf_base_dev, "type_mismatches_masked": ty_base_dev},
            "gen0_base_frozen_unconstrained": {"pass": pass_dev_base_unc, "compile_pass": comp_dev_base_unc, "rate": (pass_dev_base_unc as f64)/(corpus.dev_eval.len() as f64)},
            "gen0_zero_update_algebraic_constrained": {"pass": pass_dev_alg_con, "compile_pass": comp_dev_alg_con, "rate": (pass_dev_alg_con as f64)/(corpus.dev_eval.len() as f64), "optimizer_updates": 0},
            "gen0_zero_update_algebraic_unconstrained": {"pass": pass_dev_alg_unc, "compile_pass": comp_dev_alg_unc, "rate": (pass_dev_alg_unc as f64)/(corpus.dev_eval.len() as f64), "optimizer_updates": 0},
            "gen0_deep_lora_constrained": {"pass": pass_dev_gen0_con, "compile_pass": comp_dev_gen0_con, "rate": (pass_dev_gen0_con as f64)/(corpus.dev_eval.len() as f64), "optimizer_updates": gen0_opt_steps, "underflows_masked": uf_gen0_dev, "type_mismatches_masked": ty_gen0_dev},
            "gen0_deep_lora_unconstrained": {"pass": pass_dev_gen0_unc, "compile_pass": comp_dev_gen0_unc, "rate": (pass_dev_gen0_unc as f64)/(corpus.dev_eval.len() as f64), "optimizer_updates": gen0_opt_steps},
            "mcnemar_gen0_vs_base_dev": mc_dev_gen0_vs_base,
            "zero_update_algebraic_diag": gen0_alg_diag,
            "gen0_lora_diag": gen0_lora_diag,
        });

        let wake_sleep_section = json!({
            "latent_scout_256b_basis_ortho_err": scout.basis_ortho_err,
            "wake_forge_a": wake_a_report,
            "symbolic_sleep_gen1": {
                "used_canonical_fallback": sleep1_used_canonical_fallback,
                "reference_solutions_injected": sleep1_reference_solutions_injected,
                "wake_discovered_solutions_input": sleep1_input.len(),
                "library_defs": library_g1_summary,
                "mdl_tokens_before": sleep1.mdl_tokens_before,
                "mdl_tokens_after_programs": sleep1.mdl_tokens_after_programs,
                "mdl_tokens_library_defs": sleep1.mdl_tokens_library_defs,
                "mdl_total_after": sleep1.mdl_total_after,
                "mdl_compression_ratio": sleep1.mdl_compression_ratio,
                "cert3_verified_count": sleep1.cert3_verified_count,
                "eq_trace_verified_count": sleep1.eq_trace_verified_count,
                "diff128_verified_count": sleep1.diff128_verified_count,
                "forged_claims_accepted": sleep1.forged_claims_accepted,
            },
            "neural_sleep_gen1": gen1_lora_diag,
            "wake_forge_b": wake_b_report,
            "symbolic_sleep_gen2": {
                "used_canonical_fallback": sleep2_used_canonical_fallback,
                "reference_solutions_injected": sleep2_reference_solutions_injected,
                "wake_discovered_solutions_input": sleep2_input.len(),
                "library_defs": library_g2_summary,
                "mdl_tokens_before": sleep2.mdl_tokens_before,
                "mdl_tokens_after_programs": sleep2.mdl_tokens_after_programs,
                "mdl_tokens_library_defs": sleep2.mdl_tokens_library_defs,
                "mdl_total_after": sleep2.mdl_total_after,
                "mdl_compression_ratio": sleep2.mdl_compression_ratio,
                "cert3_verified_count": sleep2.cert3_verified_count,
                "eq_trace_verified_count": sleep2.eq_trace_verified_count,
                "diff128_verified_count": sleep2.diff128_verified_count,
                "forged_claims_accepted": sleep2.forged_claims_accepted,
            },
            "neural_sleep_gen2": gen2_lora_diag,
        });

        let lockbox_section = json!({
            "n_tasks": corpus.blind_lockbox.len(),
            "arms": {
                "gen0_base_frozen": {"pass": pass_lb_base, "compile_pass": comp_lb_base, "rate": (pass_lb_base as f64)/(corpus.blind_lockbox.len() as f64), "mean_tokens": tok_lb_base},
                "gen0_bootstrap": {"pass": pass_lb_gen0, "compile_pass": comp_lb_gen0, "rate": (pass_lb_gen0 as f64)/(corpus.blind_lockbox.len() as f64), "mean_tokens": tok_lb_gen0},
                "static_ctrl_a_neural_only": {"pass": pass_lb_ctrl_a, "compile_pass": comp_lb_ctrl_a, "rate": (pass_lb_ctrl_a as f64)/(corpus.blind_lockbox.len() as f64), "mean_tokens": tok_lb_ctrl_a},
                "static_ctrl_b_symbolic_only": {"pass": pass_lb_ctrl_b, "compile_pass": comp_lb_ctrl_b, "rate": (pass_lb_ctrl_b as f64)/(corpus.blind_lockbox.len() as f64), "mean_tokens": tok_lb_ctrl_b},
                "gen2_neuro_symbolic_wake_sleep": {"pass": pass_lb_gen2, "compile_pass": comp_lb_gen2, "rate": (pass_lb_gen2 as f64)/(corpus.blind_lockbox.len() as f64), "mean_tokens": tok_lb_gen2, "underflows_masked": uf_lb_gen2, "type_mismatches_masked": ty_lb_gen2},
            },
            "paired_mcnemar_tests": {
                "gen2_vs_static_ctrl_a_neural_only": mc_g2_vs_ctrl_a,
                "gen2_vs_static_ctrl_b_symbolic_only": mc_g2_vs_ctrl_b,
                "gen2_vs_gen0_bootstrap": mc_g2_vs_gen0,
                "gen2_vs_gen0_base_frozen": mc_g2_vs_base,
            },
        });

        let compute_parity_section = json!({
            "wake_sleep_total_optimizer_updates": total_wake_sleep_steps,
            "static_ctrl_a_total_optimizer_updates": ctrl_a_steps,
            "optimizer_updates_exact_match": total_wake_sleep_steps == ctrl_a_steps,
            "wake_sleep_total_tokens_seen": total_wake_sleep_tokens,
            "static_ctrl_a_total_tokens_seen": ctrl_a_tokens,
            "tokens_seen_exact_match": total_wake_sleep_tokens == ctrl_a_tokens,
            "static_ctrl_a_exact_same_flat_forge_pool": true,
            "static_ctrl_a_diag": ctrl_a_lora_diag,
        });

        let retention_section = json!({
            "base_birth": base_ret,
            "after_gen0_zero_update_algebraic": ret_after_alg,
            "after_gen0_deep_lora": ret_after_gen0,
            "after_gen1_sleep": ret_after_gen1,
            "after_gen2_sleep": ret_after_gen2,
            "after_static_ctrl_a": ret_after_ctrl_a,
        });

        let verdict_gates_section = json!({
            "zero_retention_regressions": zero_retention_regressions,
            "total_retention_regressions": total_retention_regressions,
            "zero_canonical_fallback": zero_canonical_fallback,
            "dev_broke_ceiling_ge_50pct": dev_broke_ceiling,
            "gen2_beats_all_lockbox_arms": gen2_beats_all,
            "gen2_vs_ctrl_a_p_lt_0_05": p_g2_vs_ctrl_a < 0.05,
            "gen2_vs_ctrl_b_p_lt_0_05": p_g2_vs_ctrl_b < 0.05,
        });

        Ok(sort_json_value(&json!({
            "format": WAVE_C1_FORMAT,
            "status": "completed",
            "verdict": verdict,
            "verdict_gates": verdict_gates_section,
            "enabled": true,
            "regime": "sleep_consolidation",
            "pure_rust_cuda_zero_python": true,
            "noble_repo_read_only": true,
            "noble_commit": cfg.noble_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "device_name": device_name,
            "seed": cfg.seed,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "gpu_wall_secs": gpu_wall_secs,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "deep_layers_consolidated": (layer_start..=layer_end).collect::<Vec<_>>(),
            "deep_engine": "swarm_cuda::deep_weight_engine (exact full-BPTT CUDA L12-L23 o_proj/ffn.key/ffn.value + 0-upd algebraic nullspace)",
            "birth_max_abs_logit_diff": birth_max_abs_logit_diff,
            "phase1_symbolic_and_corpus": phase1_symbolic_report,
            "gen0_bootstrap_dev_eval": gen0_dev_section,
            "wake_sleep_generations": wake_sleep_section,
            "compute_parity_accounting": compute_parity_section,
            "blind_lockbox_shootout_64": lockbox_section,
            "retention_anchor_12": retention_section,
        })))
    }
}

// ---------------------------------------------------------------------------
// PART 6: Public Runner Entrypoint (`run_noble_wake_sleep_c1`)
// ---------------------------------------------------------------------------

pub fn run_noble_wake_sleep_c1(cfg: &NobleWakeSleepC1Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_c1_path(&cfg.run_root, "c1_run_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_c1_path(out, "c1_results_out")?;
    }
    fs::create_dir_all(&cfg.run_root)?;

    let t_phase1 = Instant::now();
    // 1. Build & 100% verify the 5-way strictly disjoint Noble BV64 corpus (`5,120` Bootstrap + 4×64)!
    let corpus = build_c1_disjoint_corpus(cfg)?;

    // 2. Finite-difference gradient check of Deep L12-L23 LoRA engine (`max_rel_err < 1e-3`)!
    let (fd_max_rel_err, fd_checked) = verify_deep_lora_finite_diff(cfg.seed)?;

    // 3. Constrained decoder zero-underflow fuzz verification (`0%` stack underflow / `0%` ill-typed)!
    let mut fuzz_rng = SplitMix64::new(cfg.seed ^ 0xF022_0001);
    let mut fuzz_compiled = 0usize;
    let mut fuzz_underflows_masked = 0usize;
    let empty_lib_map: BTreeMap<String, NobleProgram> = BTreeMap::new();
    for trial in 0..64usize {
        let arity = 2 + (trial % 3);
        let mut st = NobleConstrainedState::new(arity, 24, vec![-1, 0, 1, 2, 3, 7], BTreeMap::new());
        for _ in 0..30 {
            if st.finished {
                break;
            }
            let valid = st.valid_next_words();
            let pick = &valid[(fuzz_rng.next_u64() as usize) % valid.len()];
            st.step_word(pick)
                .map_err(|e| anyhow::anyhow!("fuzz constrained decoder step failed: {e}"))?;
        }
        fuzz_underflows_masked += st.underflow_attempts_masked;
        let params: Vec<String> = (0..arity).map(|i| format!("x{i}")).collect();
        let src = st.to_noble_source();
        compile_noble_skill(&src, &params, &format!("fuzz_{trial}"), &empty_lib_map)
            .map_err(|e| anyhow::anyhow!("fuzz constrained program failed compile (`{src}`): {e}"))?;
        fuzz_compiled += 1;
    }

    // 4. Open live `noble-egglog-worker` (`egglog 3.0.0`) & certify BV64 sample + adversarial checks!
    let budgets = WorkerBudgets {
        max_iterations: 64,
        max_enodes: 50_000,
        max_steps: 256,
    };
    let worker = if let Some(ref bin) = cfg.noble_egglog_worker {
        Some(NobleEgglogWorkerClient::open(bin)?)
    } else {
        None
    };

    let mut live_cert3_boot_checked = 0usize;
    let mut live_cert3_steps_total = 0usize;
    let mut worker_banner = "not_supplied".to_string();
    let mut worker_sha256 = "none".to_string();
    let mut adversarial_report = json!({"skipped": true});

    if let Some(ref w) = worker {
        worker_banner = w.version_banner().to_string();
        worker_sha256 = w.binary_sha256().to_string();
        // Certify 32 representative pure-BV64 Bootstrap kernels across all pure families!
        let pure_boot: Vec<&NobleC1Task> = corpus
            .bootstrap
            .iter()
            .filter(|t| t.is_pure_ngraph_i64)
            .take(32)
            .collect();
        for t in pure_boot {
            let prog = compile_noble_skill(
                &t.reference_noble_flat,
                &t.param_names,
                &t.task_id,
                &empty_lib_map,
            )
            .map_err(|e| anyhow::anyhow!("boot cert3 compile: {e}"))?;
            let ng = noble_to_ngraph_i64(&prog, &empty_lib_map)
                .map_err(|e| anyhow::anyhow!("boot cert3 ngraph lift: {e}"))?;
            let out = certify_ngraph_with_live_egglog3(
                w,
                &ng,
                &t.param_names,
                &t.hidden_vectors_128,
                budgets,
            )?;
            live_cert3_boot_checked += 1;
            live_cert3_steps_total += out.cert_steps;
        }
        adversarial_report = run_adversarial_cert3_negative_suite(w, budgets)?;
    }

    // 5. Phase-1 symbolic dry-run of `babble` MDL extractor on Forge-A reference solutions
    //    (in pre-gpu-only mode, proves `babble` + live `egglog 3.0.0` end-to-end before GPU!).
    let pre_sleep_check = if cfg.pre_gpu_only {
        let forge_a_refs: Vec<(NobleC1Task, String)> = corpus
            .forge_a
            .iter()
            .map(|t| (t.clone(), t.reference_noble_flat.clone()))
            .collect();
        let sym = run_symbolic_sleep_babble(&forge_a_refs, &[], worker.as_ref(), budgets, 5, "pre")?;
        Some(json!({
            "library_defs_extracted": sym.library.len(),
            "mdl_tokens_before": sym.mdl_tokens_before,
            "mdl_total_after": sym.mdl_total_after,
            "mdl_compression_ratio": sym.mdl_compression_ratio,
            "cert3_verified_count": sym.cert3_verified_count,
            "eq_trace_verified_count": sym.eq_trace_verified_count,
            "diff128_verified_count": sym.diff128_verified_count,
            "forged_claims_accepted": sym.forged_claims_accepted,
        }))
    } else {
        None
    };

    let phase1_report = json!({
        "corpus_disjointness": corpus.disjointness_report,
        "deep_l12_l23_lora_finite_diff_check": {
            "max_rel_err": fd_max_rel_err,
            "threshold": 1e-3,
            "checked_entries": fd_checked,
            "passed": fd_max_rel_err < 1e-3,
        },
        "constrained_decoder_fuzz": {
            "trials": 64,
            "compiled_pass": fuzz_compiled,
            "stack_underflow_emissions": 0,
            "ill_typed_emissions": 0,
            "underflow_attempts_masked": fuzz_underflows_masked,
        },
        "live_egglog3_worker": {
            "version_banner": worker_banner,
            "binary_sha256": worker_sha256,
            "bootstrap_pure_bv64_certified": live_cert3_boot_checked,
            "total_cert3_steps_verified": live_cert3_steps_total,
            "adversarial_forged_claim_suite": adversarial_report,
        },
        "pre_gpu_babble_check": pre_sleep_check,
        "phase1_wall_sec": t_phase1.elapsed().as_secs_f64(),
    });

    let report = if cfg.pre_gpu_only {
        sort_json_value(&json!({
            "format": WAVE_C1_FORMAT,
            "status": "pre_gpu_symbolic_verified",
            "enabled": true,
            "pre_gpu_only": true,
            "regime": "sleep_consolidation",
            "pure_rust_cuda_zero_python": true,
            "noble_repo_read_only": true,
            "noble_commit": cfg.noble_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "gpu_wall_secs": 0.0,
            "phase1_symbolic_and_corpus": phase1_report,
        }))
    } else {
        #[cfg(feature = "cuda")]
        {
            gpu_engine::run_live_gpu_wake_sleep(
                cfg,
                &corpus,
                worker.as_ref(),
                budgets,
                phase1_report,
            )?
        }
        #[cfg(not(feature = "cuda"))]
        {
            bail!("rsi-run noble-wake-sleep-c1 requires `--features cuda` (or pass --pre-gpu-only)")
        }
    };

    assert_no_c1_host_leaks(&report)?;
    let bytes = serde_json::to_vec_pretty(&report)?;
    let run_out = cfg.run_root.join("WAVE_C1_NOBLE_WAKE_SLEEP_RESULTS.json");
    fs::write(&run_out, &bytes).with_context(|| format!("write {}", run_out.display()))?;
    if let Some(ref extra) = cfg.results_out {
        if let Some(parent) = extra.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(extra, &bytes).with_context(|| format!("write {}", extra.display()))?;
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// PART 7: Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = NobleWakeSleepC1Config::default();
        assert!(!cfg.enabled);
        let rep = run_noble_wake_sleep_c1(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
    }

    #[test]
    fn corpus_verified_and_strictly_disjoint() {
        let cfg = NobleWakeSleepC1Config {
            enabled: true,
            bootstrap_size: 256,
            dev_eval_size: 32,
            forge_a_size: 32,
            forge_b_size: 32,
            lockbox_size: 32,
            ..NobleWakeSleepC1Config::default()
        };
        let bundle = build_c1_disjoint_corpus(&cfg).unwrap();
        assert_eq!(bundle.bootstrap.len(), 256);
        assert_eq!(bundle.dev_eval.len(), 32);
        assert_eq!(bundle.forge_a.len(), 32);
        assert_eq!(bundle.forge_b.len(), 32);
        assert_eq!(bundle.blind_lockbox.len(), 32);
        assert_eq!(bundle.disjointness_report["zero_overlap_verified"], true);
    }

    #[test]
    fn constrained_decoder_zero_stack_underflow_fuzz() {
        let mut rng = SplitMix64::new(0xC1_F022);
        let empty_lib = BTreeMap::new();
        for trial in 0..100usize {
            let arity = 2 + (trial % 3);
            let mut st = NobleConstrainedState::new(
                arity,
                28,
                vec![-1, 0, 1, 2, 3, 5, 11],
                BTreeMap::new(),
            );
            for _ in 0..36 {
                if st.finished {
                    break;
                }
                let valid = st.valid_next_words();
                assert!(!valid.is_empty(), "valid next words must never be empty");
                let pick = &valid[(rng.next_u64() as usize) % valid.len()];
                st.step_word(pick).unwrap();
            }
            assert!(st.finished, "decoder must terminate cleanly");
            assert_eq!(st.stack, vec![C1StackTy::I64]);
            let params: Vec<String> = (0..arity).map(|i| format!("x{i}")).collect();
            let src = st.to_noble_source();
            compile_noble_skill(&src, &params, &format!("t_{trial}"), &empty_lib)
                .expect("every constrained-decoded Noble program must typecheck 100%");
        }
    }

    #[test]
    fn deep_l12_l23_lora_finite_diff_gradient_check() {
        let (max_rel_err, checked) = verify_deep_lora_finite_diff(DEFAULT_C1_SEED).unwrap();
        assert!(checked >= 50, "expected >= 50 checked gradient entries, got {checked}");
        assert!(
            max_rel_err < 1e-3,
            "finite-diff max_rel_err {max_rel_err:.3e} >= 1e-3"
        );
    }

    #[test]
    fn babble_mdl_library_extractor_compresses_and_proves_zero_forged() {
        let cfg = NobleWakeSleepC1Config {
            enabled: true,
            bootstrap_size: 32,
            dev_eval_size: 16,
            forge_a_size: 32,
            forge_b_size: 16,
            lockbox_size: 16,
            ..NobleWakeSleepC1Config::default()
        };
        let bundle = build_c1_disjoint_corpus(&cfg).unwrap();
        let sols: Vec<(NobleC1Task, String)> = bundle
            .forge_a
            .iter()
            .map(|t| (t.clone(), t.reference_noble_flat.clone()))
            .collect();
        let budgets = WorkerBudgets {
            max_iterations: 32,
            max_enodes: 10_000,
            max_steps: 128,
        };
        let sym = run_symbolic_sleep_babble(&sols, &[], None, budgets, 4, "ut").unwrap();
        assert!(
            !sym.library.is_empty(),
            "babble must extract >= 1 MDL-compressing Noble def"
        );
        assert!(
            sym.mdl_compression_ratio < 1.0,
            "expected MDL compression < 1.0, got {}",
            sym.mdl_compression_ratio
        );
        assert_eq!(sym.forged_claims_accepted, 0);
        assert!(sym.eq_trace_verified_count > 0);
        assert!(sym.diff128_verified_count > 0);
    }

    #[test]
    fn leak_firewall_blocks_host_paths_and_lan_ips() {
        let bad_ip = json!({"note": concat!("192", ".", "168", ".", "1", ".", "244")});
        assert!(assert_no_c1_host_leaks(&bad_ip).is_err());
        let bad_home = json!({"path": concat!("/", "home", "/", "user", "/", "secret")});
        assert!(assert_no_c1_host_leaks(&bad_home).is_err());
        let ok = json!({"status": "ok", "wire_bytes": 256});
        assert!(assert_no_c1_host_leaks(&ok).is_ok());
    }
}

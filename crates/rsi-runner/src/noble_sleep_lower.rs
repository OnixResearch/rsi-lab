#![forbid(unsafe_code)]

//! Wave N2: Unlocking Live `noble-lang @ dde603c0` Concatenative Synthesis via
//! (A) Verified Deterministic Rust-DSL & Steel S-Expr → Noble Lowering + `noble-eq-trace/v1`
//! Certification, AND
//! (B) Zero-Drift `24L -> 26L` Egglog `M = 3` Sleep Consolidation on Live `RWKV7-G1j-1.5B`.
//!
//! Scientific Grounding (Wave N1, Vault Note 48):
//! - Mechanically, `noble-lang @ dde603c0` achieved `60/60` expressibility, `-22.4%` smaller
//!   programs, `1.7x` faster parse+typecheck than Rust-DSL, `2,048/2,048` 64-bit boundary parity,
//!   `16/16` live Egglog `noble-eq-trace/v1` proofs (`330 us`), and `91-100%` fail-closed static
//!   stack-effect rejection of broken LLM outputs (`0` false consensus).
//! - Yet out-of-the-box pretrained LLMs (`RWKV7-G1j-1.5B` & `Inkling-2-Mini`) scored `0/36`
//!   Track-1 and `0/24` Track-2 zero-shot writing concatenative Noble because Noble is absent
//!   from their pretraining corpora.
//!
//! Wave N2 tests BOTH remedies head-to-head on Wave N1's exact held-out `N = 36` Track-1 +
//! `N = 24` Track-2 suites (`N = 60` total) on live `RWKV7-G1j-1.5B`:
//! 1. **Track N2-A (`arm_n2_rwkv7_rust_lowered_to_noble`):** General `#![forbid(unsafe_code)]`
//!    AST-to-Noble concatenative compiler lowering arbitrary supported Rust-DSL or Steel S-Expr
//!    functions (expressions, `let`/`let*`, `if`/`else`/`cond`, early returns, `for`/`loop` ->
//!    `times`, arithmetic/`div`/`mod`/`min`/`max`/`clamp`/`abs`/comparisons/booleans) into valid
//!    `noble-lang @ dde603c0` Core-Bootstrap + `NOBLE_STDLIB_PREAMBLE`, independently certified
//!    via (i) strict static stack-effect typechecking (`0` bypasses), (ii) `128`-vector
//!    `compiler-lab` 64-bit boundary differential checksum parity (`0` mismatches), and (iii)
//!    live Egglog `EGraph` formal equivalence + fail-closed `noble-eq-trace/v1` certificate.
//! 2. **Track N2-B (`arm_n2_sleep_26l_egglog_m3_direct_noble` vs `arm_n2_sleep_26l_1form_direct_noble`
//!    vs `arm_n2_frozen_24l_direct_noble`):** Brand-new strictly disjoint DEV-only corpus (`24`
//!    tasks across `8` disjoint `n2_dev_*` families: `16` DEV-train + `8` DEV-val, `0%` family /
//!    task-ID / prompt overlap programmatically asserted) with `M = 3` Egglog-certified
//!    algebraically equivalent Noble programs per DEV task, zero-drift `24L -> 26L` architectural
//!    growth (`birth_max_abs_logit_diff == 0.0`, `post_reset_birth_max_abs_logit_diff == 0.0`),
//!    exact cached-`h_post` nullspace-orthogonal `lm_head` + grown channel-mix expert sleep
//!    consolidation, and `12/12` general retention (`0` regressions).
//!
//! Governance & Invariants:
//! - Strictly default-off (`--enable-experiment`), `regime = "sleep_consolidation"`,
//!   `alpha_spent = 0.0`, `teacher_calls = 0`, exact `optimizer_updates` logged.
//! - Zero ground-truth peeking (`&str`-only prompts), `cross_arm_memoization = false`,
//!   zero host-local paths/IPs, zero mutations to active ledgers / VAL / lockboxes / bundle,
//!   binding wall-clock strictly `<= 1,500s < 1,800s` dev GPU cap.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::egglog_equiv::SaturationStats;
use crate::egglog_skills::compare_paired_nll;
use crate::grow_consolidate::{
    RetentionProbe, build_dev_retention_anchors, build_eval_retention_probes,
};
use crate::lisp_composition::{
    LispCompositionConfig, LispEvalTask, LispSkillProgram, LispTaskFamily, LispTaskStage, SExpr,
    build_frozen_lisp_suite, compile_lisp_skill, eval_lisp_skill,
};
use crate::looped_wsp::SplitMix64;
use crate::noble_lang_bench::{
    CrossParadigmEquivResult, NOBLE_EQ_TRACE_SCHEMA, NobleProgram, SymExpr, Track2Family,
    Track2ZeroChkTask, assert_no_host_or_ip_leaks, build_noble_synthesis_prompt,
    build_track2_zero_check_suite, compile_noble_skill, differential_check_128, eval_noble_skill,
    generate_compiler_lab_128_vectors, lift_dsl_to_sym_expr, lift_lisp_to_sym_expr,
    lift_noble_to_sym_expr, pinned_noble_eq_catalog_revision, prove_sym_expr_equivalence,
    reference_triplet_for_track1, reference_triplet_for_track2, synthesize_noble_eq_trace,
    verify_noble_eq_trace,
};
#[cfg(feature = "cuda")]
use crate::egglog_skills::{
    capture_birth_drift_probe_logits, reset_grown_model_to_birth, retention_chat_prompt,
};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::LlmTaskSolver;
use crate::skill_cache::{
    SkillBytecodeProgram, SkillValue, assert_writable_skill_cache_dir, execute_bytecode,
    validate_preconditions,
};
use crate::tts_synthesis::{
    BinOp as DslBinOp, Expr as DslExpr, Stmt as DslStmt, build_synthesis_chat_prompt,
    compile_dsl_to_bytecode, parse_dsl_ast, parse_prompt_problem,
};
use anyhow::{Result, bail};
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::{
    bf16_to_f32_scalar, f32_to_bf16_rne, layernorm_1d_cpu, max_abs_diff,
};

// ---------------------------------------------------------------------------
// Constants, Configuration & Default-Off Contract (`DEFAULT_N2_*`)
// ---------------------------------------------------------------------------

pub const NOBLE_SLEEP_LOWER_FORMAT: &str = "rwkv-clm-noble-sleep-lower/1";
pub const NOBLE_SLEEP_LOWER_RESULTS_FILE: &str = "WAVE_N2_NOBLE_SLEEP_LOWER_RESULTS.json";

pub const DEFAULT_N2_RUN_ROOT: &str = "runs/wave-n2/20261129-noble-sleep-lower";
pub const DEFAULT_N2_SEED: u64 = 20_261_129_901;
pub const DEFAULT_N2_DEV_SEED: u64 = 20_261_129_902;
pub const DEFAULT_N2_STAGE1_PER_FAMILY: usize = 6;
pub const DEFAULT_N2_STAGE2_PER_FAMILY: usize = 6;
pub const DEFAULT_N2_ADV_PER_SCHEMA: usize = 3;
pub const DEFAULT_N2_TRACK2_PER_FAMILY: usize = 3;
pub const DEFAULT_N2_DEV_PER_FAMILY: usize = 3;
pub const DEFAULT_N2_MAX_CANDIDATES: usize = 1;
pub const DEFAULT_N2_MAX_NEW_TOKENS: usize = 160;
pub const DEFAULT_N2_TRACK2_MAX_NEW_TOKENS: usize = 224;
pub const DEFAULT_N2_EXPERT_HIDDEN_DIM: usize = 256;
pub const DEFAULT_N2_LM_HEAD_ROUNDS: usize = 4;
pub const DEFAULT_N2_GPU_WALL_CAP_SECS: f64 = 1_500.0;
pub const DEFAULT_N2_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_N2_DIFF_VECTORS: usize = 128;

const N2_SYNTH_STOPS: [&str; 7] = [
    "```",
    "<|im_end|>",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nTarget query",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleSleepLowerConfig {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub dev_seed: u64,
    pub stage1_per_family: usize,
    pub stage2_per_family: usize,
    pub adv_per_schema: usize,
    pub track2_per_family: usize,
    pub dev_per_family: usize,
    pub max_candidates: usize,
    pub max_new_tokens: usize,
    pub track2_max_new_tokens: usize,
    pub expert_hidden_dim: usize,
    pub lm_head_rounds: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub compiler_lab_commit: String,
    pub rsilab_commit: String,
}

impl Default for NobleSleepLowerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_N2_RUN_ROOT),
            results_out: None,
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: true,
            seed: DEFAULT_N2_SEED,
            dev_seed: DEFAULT_N2_DEV_SEED,
            stage1_per_family: DEFAULT_N2_STAGE1_PER_FAMILY,
            stage2_per_family: DEFAULT_N2_STAGE2_PER_FAMILY,
            adv_per_schema: DEFAULT_N2_ADV_PER_SCHEMA,
            track2_per_family: DEFAULT_N2_TRACK2_PER_FAMILY,
            dev_per_family: DEFAULT_N2_DEV_PER_FAMILY,
            max_candidates: DEFAULT_N2_MAX_CANDIDATES,
            max_new_tokens: DEFAULT_N2_MAX_NEW_TOKENS,
            track2_max_new_tokens: DEFAULT_N2_TRACK2_MAX_NEW_TOKENS,
            expert_hidden_dim: DEFAULT_N2_EXPERT_HIDDEN_DIM,
            lm_head_rounds: DEFAULT_N2_LM_HEAD_ROUNDS,
            gpu_wall_cap_secs: DEFAULT_N2_GPU_WALL_CAP_SECS,
            noble_commit: "dde603c0".into(),
            compiler_lab_commit: "994652b1".into(),
            rsilab_commit: "unpinned".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": NOBLE_SLEEP_LOWER_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "track1_tasks": 0,
        "track2_tasks": 0,
        "gpu_wall_secs": 0.0,
        "message": "noble-sleep-lower is strictly default-off; pass --enable-experiment to execute"
    }))
}

fn eval_dsl_prog_checked(prog: &SkillBytecodeProgram, args: &[i64]) -> Result<i64, String> {
    let vals: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
    validate_preconditions(&prog.schema, &vals).map_err(|e| format!("{e:?}"))?;
    execute_bytecode(prog, &vals, true)
        .map(|(v, _)| v)
        .map_err(|e| format!("{e:?}"))
}

fn eval_dsl_prog_full64(prog: &SkillBytecodeProgram, args: &[i64]) -> Result<i64, String> {
    let vals: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
    execute_bytecode(prog, &vals, false)
        .map(|(v, _)| v)
        .map_err(|e| format!("{e:?}"))
}

// ---------------------------------------------------------------------------
// PART 1: Track N2-A — General Deterministic AST-to-Noble Concatenative
// Compiler (`Rust-DSL` & `Steel S-Expr` -> Pure `noble-lang @ dde603c0`)
// + `noble-eq-trace/v1` Certification
// ---------------------------------------------------------------------------

/// Virtual-stack concatenative compiler state tracking live named environment slots on the
/// Noble stack (`env[0]` at bottom, `env[env.len() - 1]` at top) plus transient expression
/// temporaries (`temp_depth`) above `env`.
struct NobleLowerCtx {
    /// Max `pick_k` (`k >= 5`) needed as helper definitions (`def pick5 [ [ pick4 ] dip swap ]`).
    max_pick_helper: usize,
    /// Max `set_d` (`d >= 1`) needed as helper definitions (`def set1 [ swap [ nip ] dip ]`).
    max_set_helper: usize,
    /// Whether `def drop4 [ drop drop drop drop ]` was used for compact cleanup.
    uses_drop4: bool,
}

impl NobleLowerCtx {
    fn new() -> Self {
        Self {
            max_pick_helper: 0,
            max_set_helper: 0,
            uses_drop4: false,
        }
    }

    /// Emit code to copy the stack item currently at depth `depth` from the top (`0 = top`).
    fn emit_pick(&mut self, depth: usize, out: &mut Vec<String>) -> Result<(), String> {
        if depth >= 24 {
            return Err(format!(
                "stack variable depth {depth} exceeds clean Core-Bootstrap helper bound (24)"
            ));
        }
        match depth {
            0 => out.push("dup".into()),
            1 => out.push("over".into()),
            2 => out.push("pick3".into()),
            3 => out.push("pick4".into()),
            d => {
                let k = d + 1;
                if k > self.max_pick_helper {
                    self.max_pick_helper = k;
                }
                out.push(format!("pick{k}"));
            }
        }
        Ok(())
    }

    /// Emit code to overwrite the stack slot at depth `depth` *below* the top-of-stack new value,
    /// consuming the top-of-stack new value (`depth = 0` replaces the item right beneath top via `nip`).
    fn emit_set(&mut self, depth: usize, out: &mut Vec<String>) -> Result<(), String> {
        if depth >= 24 {
            return Err(format!(
                "stack mutation depth {depth} exceeds clean Core-Bootstrap helper bound (24)"
            ));
        }
        match depth {
            0 => out.push("nip".into()),
            d => {
                if d > self.max_set_helper {
                    self.max_set_helper = d;
                }
                out.push(format!("set{d}"));
            }
        }
        Ok(())
    }

    /// Emit code to drop `n` items from the top of the stack.
    fn emit_drops(&mut self, mut n: usize, out: &mut Vec<String>) {
        if n >= 6 {
            self.uses_drop4 = true;
            while n >= 4 {
                out.push("drop4".into());
                n -= 4;
            }
        }
        for _ in 0..n {
            out.push("drop".into());
        }
    }

    /// Emit code to drop `n` items sitting immediately *beneath* the top-of-stack return value.
    fn emit_drop_under_top(&mut self, n: usize, out: &mut Vec<String>) {
        match n {
            0 => {}
            1 => out.push("nip".into()),
            k => {
                let mut inner = Vec::new();
                self.emit_drops(k, &mut inner);
                out.push(format!("[ {} ] dip", inner.join(" ")));
            }
        }
    }

    fn emit_helper_defs(&self) -> Vec<String> {
        let mut defs = Vec::new();
        if self.uses_drop4 {
            defs.push("def drop4 [ drop drop drop drop ]".to_string());
        }
        for k in 5..=self.max_pick_helper {
            let prev = if k == 5 {
                "pick4".to_string()
            } else {
                format!("pick{}", k - 1)
            };
            defs.push(format!("def pick{k} [ [ {prev} ] dip swap ]"));
        }
        for d in 1..=self.max_set_helper {
            let prev = if d == 1 {
                "nip".to_string()
            } else {
                format!("set{}", d - 1)
            };
            defs.push(format!("def set{d} [ swap [ {prev} ] dip ]"));
        }
        defs
    }

    fn lookup_var_depth(env: &[String], temp_depth: usize, name: &str) -> Result<usize, String> {
        for (rev_idx, slot) in env.iter().rev().enumerate() {
            if slot == name {
                return Ok(temp_depth + rev_idx);
            }
        }
        Err(format!("unbound variable `{name}` during Noble lowering"))
    }

    fn lookup_var_env_depth(env: &[String], name: &str) -> Option<usize> {
        env.iter().rev().position(|s| s == name)
    }

    // --- Rust-DSL Expression & Statement Lowering ---

    fn lower_dsl_expr(
        &mut self,
        expr: &DslExpr,
        env: &[String],
        temp_depth: usize,
        out: &mut Vec<String>,
    ) -> Result<(), String> {
        match expr {
            DslExpr::Int(v) => {
                out.push(v.to_string());
            }
            DslExpr::Var(name) => {
                let d = Self::lookup_var_depth(env, temp_depth, name)?;
                self.emit_pick(d, out)?;
            }
            DslExpr::Neg(inner) => {
                self.lower_dsl_expr(inner, env, temp_depth, out)?;
                out.push("neg".into());
            }
            DslExpr::Not(inner) => {
                self.lower_dsl_expr(inner, env, temp_depth, out)?;
                out.push("not".into());
            }
            DslExpr::Bin(op, lhs, rhs) => {
                self.lower_dsl_expr(lhs, env, temp_depth, out)?;
                self.lower_dsl_expr(rhs, env, temp_depth + 1, out)?;
                let w = match op {
                    DslBinOp::Add => "+",
                    DslBinOp::Sub => "-",
                    DslBinOp::Mul => "*",
                    DslBinOp::Div => "div",
                    DslBinOp::Mod => "mod",
                    DslBinOp::Eq => "=",
                    DslBinOp::Neq => "neq",
                    DslBinOp::Lt => "i64.lt",
                    DslBinOp::Le => "le",
                    DslBinOp::Gt => "gt",
                    DslBinOp::Ge => "ge",
                };
                out.push(w.into());
            }
            DslExpr::LogicalAnd(lhs, rhs) => {
                self.lower_dsl_expr(lhs, env, temp_depth, out)?;
                let mut rhs_toks = Vec::new();
                self.lower_dsl_expr(rhs, env, temp_depth, &mut rhs_toks)?;
                out.push(format!("[ {} ] [ false ] if", rhs_toks.join(" ")));
            }
            DslExpr::LogicalOr(lhs, rhs) => {
                self.lower_dsl_expr(lhs, env, temp_depth, out)?;
                let mut rhs_toks = Vec::new();
                self.lower_dsl_expr(rhs, env, temp_depth, &mut rhs_toks)?;
                out.push(format!("[ true ] [ {} ] if", rhs_toks.join(" ")));
            }
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => {
                if let DslExpr::Bin(DslBinOp::Neq, lhs, rhs) = cond.as_ref() {
                    self.lower_dsl_expr(lhs, env, temp_depth, out)?;
                    self.lower_dsl_expr(rhs, env, temp_depth + 1, out)?;
                    out.push("=".into());
                    let mut e_toks = Vec::new();
                    self.lower_dsl_expr(else_br, env, temp_depth, &mut e_toks)?;
                    let mut t_toks = Vec::new();
                    self.lower_dsl_expr(then_br, env, temp_depth, &mut t_toks)?;
                    out.push(format!("[ {} ] [ {} ] if", e_toks.join(" "), t_toks.join(" ")));
                } else {
                    self.lower_dsl_expr(cond, env, temp_depth, out)?;
                    let mut t_toks = Vec::new();
                    self.lower_dsl_expr(then_br, env, temp_depth, &mut t_toks)?;
                    let mut e_toks = Vec::new();
                    self.lower_dsl_expr(else_br, env, temp_depth, &mut e_toks)?;
                    out.push(format!("[ {} ] [ {} ] if", t_toks.join(" "), e_toks.join(" ")));
                }
            }
            DslExpr::Call(name, args) => {
                let lname = name.to_ascii_lowercase();
                match lname.as_str() {
                    "min" | "max" => {
                        if args.len() < 2 {
                            return Err(format!("`{lname}` requires >= 2 args"));
                        }
                        self.lower_dsl_expr(&args[0], env, temp_depth, out)?;
                        for arg in &args[1..] {
                            self.lower_dsl_expr(arg, env, temp_depth + 1, out)?;
                            out.push(lname.clone());
                        }
                    }
                    "clamp" => {
                        if args.len() != 3 {
                            return Err("`clamp` requires 3 args".into());
                        }
                        self.lower_dsl_expr(&args[0], env, temp_depth, out)?;
                        self.lower_dsl_expr(&args[1], env, temp_depth + 1, out)?;
                        self.lower_dsl_expr(&args[2], env, temp_depth + 2, out)?;
                        out.push("clamp".into());
                    }
                    "abs" => {
                        if args.len() != 1 {
                            return Err("`abs` requires 1 arg".into());
                        }
                        self.lower_dsl_expr(&args[0], env, temp_depth, out)?;
                        out.push("abs".into());
                    }
                    other => {
                        return Err(format!("unsupported DSL call `{other}` in Noble lowering"));
                    }
                }
            }
        }
        Ok(())
    }

    fn lower_dsl_stmts(
        &mut self,
        stmts: &[DslStmt],
        env: &mut Vec<String>,
        out: &mut Vec<String>,
        allow_return: bool,
    ) -> Result<bool, String> {
        let mut idx = 0usize;
        while idx < stmts.len() {
            match &stmts[idx] {
                DslStmt::Assign { name, expr } => {
                    self.lower_dsl_expr(expr, env, 0, out)?;
                    if let Some(d) = Self::lookup_var_env_depth(env, name) {
                        self.emit_set(d, out)?;
                    } else {
                        env.push(name.clone());
                    }
                }
                DslStmt::Return(expr) => {
                    if !allow_return {
                        return Err("early `return` inside loop body is unsupported in Noble lowering".into());
                    }
                    self.lower_dsl_expr(expr, env, 0, out)?;
                    self.emit_drop_under_top(env.len(), out);
                    return Ok(true);
                }
                DslStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let t_ret = dsl_stmts_always_return(then_body);
                    let e_ret = dsl_stmts_always_return(else_body);
                    if t_ret || e_ret {
                        if !allow_return {
                            return Err(
                                "early `return` inside loop conditional is unsupported in Noble lowering"
                                    .into(),
                            );
                        }
                        let tail = &stmts[idx + 1..];
                        let mut full_then = then_body.clone();
                        let mut full_else = else_body.clone();
                        if !t_ret {
                            full_then.extend_from_slice(tail);
                        }
                        if !e_ret {
                            full_else.extend_from_slice(tail);
                        }
                        let mut flip_branches = false;
                        if let DslExpr::Bin(DslBinOp::Neq, lhs, rhs) = cond {
                            self.lower_dsl_expr(lhs, env, 0, out)?;
                            self.lower_dsl_expr(rhs, env, 1, out)?;
                            out.push("=".into());
                            flip_branches = true;
                        } else {
                            self.lower_dsl_expr(cond, env, 0, out)?;
                        }
                        let mut t_env = env.clone();
                        let mut t_toks = Vec::new();
                        let tr = self.lower_dsl_stmts(&full_then, &mut t_env, &mut t_toks, true)?;
                        let mut e_env = env.clone();
                        let mut e_toks = Vec::new();
                        let er = self.lower_dsl_stmts(&full_else, &mut e_env, &mut e_toks, true)?;
                        if !tr || !er {
                            return Err(
                                "conditional return branches must both terminate with a return value"
                                    .into(),
                            );
                        }
                        if flip_branches {
                            out.push(format!("[ {} ] [ {} ] if", e_toks.join(" "), t_toks.join(" ")));
                        } else {
                            out.push(format!("[ {} ] [ {} ] if", t_toks.join(" "), e_toks.join(" ")));
                        }
                        return Ok(true);
                    }

                    // Statement-level `if` (no return): hoist any newly assigned var needed in tail.
                    let tail = &stmts[idx + 1..];
                    let mut tail_reads = BTreeSet::new();
                    for s in tail {
                        collect_dsl_stmt_reads(s, &mut tail_reads);
                    }
                    let mut branch_assigned = BTreeSet::new();
                    for s in then_body.iter().chain(else_body.iter()) {
                        collect_dsl_stmt_assigned(s, &mut branch_assigned);
                    }
                    for v in branch_assigned {
                        if tail_reads.contains(&v) && Self::lookup_var_env_depth(env, &v).is_none()
                        {
                            out.push("0".into());
                            env.push(v);
                        }
                    }

                    let mut flip_branches = false;
                    if let DslExpr::Bin(DslBinOp::Neq, lhs, rhs) = cond {
                        self.lower_dsl_expr(lhs, env, 0, out)?;
                        self.lower_dsl_expr(rhs, env, 1, out)?;
                        out.push("=".into());
                        flip_branches = true;
                    } else {
                        self.lower_dsl_expr(cond, env, 0, out)?;
                    }
                    let base_len = env.len();
                    let mut t_env = env.clone();
                    let mut t_toks = Vec::new();
                    let _ = self.lower_dsl_stmts(then_body, &mut t_env, &mut t_toks, false)?;
                    if t_env.len() > base_len {
                        self.emit_drops(t_env.len() - base_len, &mut t_toks);
                    }
                    let mut e_env = env.clone();
                    let mut e_toks = Vec::new();
                    let _ = self.lower_dsl_stmts(else_body, &mut e_env, &mut e_toks, false)?;
                    if e_env.len() > base_len {
                        self.emit_drops(e_env.len() - base_len, &mut e_toks);
                    }
                    if flip_branches {
                        out.push(format!("[ {} ] [ {} ] if", e_toks.join(" "), t_toks.join(" ")));
                    } else {
                        out.push(format!("[ {} ] [ {} ] if", t_toks.join(" "), e_toks.join(" ")));
                    }
                }
                DslStmt::ForRange {
                    var,
                    start,
                    end,
                    inclusive,
                    body,
                } => {
                    let mut body_reads = BTreeSet::new();
                    for s in body {
                        collect_dsl_stmt_reads(s, &mut body_reads);
                    }
                    let uses_idx = body_reads.contains(var);

                    // Compute count BEFORE pushing optional loop index var (so exprs see outer env)
                    let count_toks = {
                        let mut ct = Vec::new();
                        if matches!(start, DslExpr::Int(0)) && !*inclusive {
                            self.lower_dsl_expr(end, env, 0, &mut ct)?;
                        } else {
                            self.lower_dsl_expr(end, env, 0, &mut ct)?;
                            if *inclusive {
                                ct.push("1".into());
                                ct.push("+".into());
                            }
                            if !matches!(start, DslExpr::Int(0)) {
                                self.lower_dsl_expr(start, env, 1, &mut ct)?;
                                ct.push("-".into());
                            }
                        }
                        ct
                    };

                    if uses_idx {
                        self.lower_dsl_expr(start, env, 0, out)?;
                        env.push(var.clone());
                    }

                    // Push count on top of stack (if uses_idx, re-emit count at temp_depth? No,
                    // count depends on outer env; if uses_idx we pushed 1 item so evaluate count
                    // with temp_depth = 1 instead!)
                    if uses_idx {
                        if matches!(start, DslExpr::Int(0)) && !*inclusive {
                            self.lower_dsl_expr(end, &env[..env.len() - 1], 1, out)?;
                        } else {
                            self.lower_dsl_expr(end, &env[..env.len() - 1], 1, out)?;
                            if *inclusive {
                                out.push("1".into());
                                out.push("+".into());
                            }
                            if !matches!(start, DslExpr::Int(0)) {
                                self.lower_dsl_expr(start, &env[..env.len() - 1], 2, out)?;
                                out.push("-".into());
                            }
                        }
                    } else {
                        out.extend(count_toks);
                    }

                    let base_len = env.len();
                    let mut body_env = env.clone();
                    let mut body_toks = Vec::new();
                    let _ = self.lower_dsl_stmts(body, &mut body_env, &mut body_toks, false)?;
                    if body_env.len() > base_len {
                        self.emit_drops(body_env.len() - base_len, &mut body_toks);
                    }
                    if uses_idx {
                        // Increment loop index sitting at top of `env` (depth 0)
                        body_toks.push("1".into());
                        body_toks.push("+".into());
                    }
                    out.push(format!("[ {} ] times", body_toks.join(" ")));

                    if uses_idx {
                        out.push("drop".into());
                        env.pop();
                    }
                }
            }
            idx += 1;
        }
        Ok(false)
    }

    // --- Steel / Scheme S-Expression Lowering ---

    fn lower_lisp_expr(
        &mut self,
        expr: &SExpr,
        env: &[String],
        temp_depth: usize,
        library: &BTreeMap<String, LispSkillProgram>,
        depth: usize,
        out: &mut Vec<String>,
    ) -> Result<(), String> {
        if depth > 48 {
            return Err("Steel S-expr lowering depth exceeded (48)".into());
        }
        match expr {
            SExpr::Int(v) => out.push(v.to_string()),
            SExpr::Bool(b) => out.push(if *b { "true" } else { "false" }.into()),
            SExpr::Sym(name) => {
                let d = Self::lookup_var_depth(env, temp_depth, name)?;
                self.emit_pick(d, out)?;
            }
            SExpr::List(items) => {
                let Some(SExpr::Sym(head)) = items.first() else {
                    return Err("empty or non-symbol Steel S-expr list".into());
                };
                let args = &items[1..];
                match head.as_str() {
                    "begin" => {
                        if args.is_empty() {
                            return Err("empty `begin` in Steel S-expr".into());
                        }
                        for (i, a) in args.iter().enumerate() {
                            self.lower_lisp_expr(a, env, temp_depth, library, depth + 1, out)?;
                            if i + 1 < args.len() {
                                out.push("drop".into());
                            }
                        }
                    }
                    "let" | "let*" => {
                        if args.len() < 2 {
                            return Err(format!("`{head}` requires bindings and body"));
                        }
                        let SExpr::List(bindings) = &args[0] else {
                            return Err(format!("`{head}` bindings must be a list"));
                        };
                        let mut child_env = env.to_vec();
                        let n_bind = bindings.len();
                        if head == "let*" {
                            for b in bindings {
                                let SExpr::List(pair) = b else {
                                    return Err("`let*` binding must be `(var expr)`".into());
                                };
                                if pair.len() != 2 {
                                    return Err("`let*` binding must have 2 elements".into());
                                }
                                let SExpr::Sym(vname) = &pair[0] else {
                                    return Err("`let*` binding name must be symbol".into());
                                };
                                // Note: `temp_depth` items sit beneath our new bindings ONLY if
                                // `let*` is nested inside an expression; wait — `temp_depth` sits
                                // ABOVE `env`! So when we push bindings above `temp_depth`, existing
                                // `env` variables are at `temp_depth + pushed_so_far`, while newly
                                // pushed bindings are at depth `0..pushed_so_far`!
                                // Cleanly handle arbitrary `temp_depth` by inserting placeholder
                                // slots for the `temp_depth` temps before pushing new bindings.
                                if temp_depth == 0 {
                                    self.lower_lisp_expr(
                                        &pair[1],
                                        &child_env,
                                        0,
                                        library,
                                        depth + 1,
                                        out,
                                    )?;
                                    child_env.push(vname.clone());
                                } else {
                                    let mut padded = env.to_vec();
                                    for t in 0..temp_depth {
                                        padded.push(format!("__tmp_{t}"));
                                    }
                                    padded.extend_from_slice(&child_env[env.len()..]);
                                    self.lower_lisp_expr(
                                        &pair[1],
                                        &padded,
                                        0,
                                        library,
                                        depth + 1,
                                        out,
                                    )?;
                                    child_env.push(vname.clone());
                                }
                            }
                        } else {
                            // Parallel `let`: each binding evaluates against outer `env`
                            let mut names = Vec::with_capacity(n_bind);
                            for (bi, b) in bindings.iter().enumerate() {
                                let SExpr::List(pair) = b else {
                                    return Err("`let` binding must be `(var expr)`".into());
                                };
                                if pair.len() != 2 {
                                    return Err("`let` binding must have 2 elements".into());
                                }
                                let SExpr::Sym(vname) = &pair[0] else {
                                    return Err("`let` binding name must be symbol".into());
                                };
                                self.lower_lisp_expr(
                                    &pair[1],
                                    env,
                                    temp_depth + bi,
                                    library,
                                    depth + 1,
                                    out,
                                )?;
                                names.push(vname.clone());
                            }
                            child_env.extend(names);
                        }
                        let eval_env = if temp_depth == 0 {
                            child_env
                        } else {
                            let mut padded = env.to_vec();
                            for t in 0..temp_depth {
                                padded.push(format!("__tmp_{t}"));
                            }
                            padded.extend_from_slice(&child_env[env.len()..]);
                            padded
                        };
                        for (i, body_e) in args[1..].iter().enumerate() {
                            self.lower_lisp_expr(body_e, &eval_env, 0, library, depth + 1, out)?;
                            if i + 1 < args[1..].len() {
                                out.push("drop".into());
                            }
                        }
                        self.emit_drop_under_top(n_bind, out);
                    }
                    "if" => {
                        if args.len() != 3 {
                            return Err("`if` requires 3 args".into());
                        }
                        self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                        let mut t_toks = Vec::new();
                        self.lower_lisp_expr(
                            &args[1],
                            env,
                            temp_depth,
                            library,
                            depth + 1,
                            &mut t_toks,
                        )?;
                        let mut e_toks = Vec::new();
                        self.lower_lisp_expr(
                            &args[2],
                            env,
                            temp_depth,
                            library,
                            depth + 1,
                            &mut e_toks,
                        )?;
                        out.push(format!("[ {} ] [ {} ] if", t_toks.join(" "), e_toks.join(" ")));
                    }
                    "cond" => {
                        if args.is_empty() {
                            return Err("`cond` requires >= 1 clause".into());
                        }
                        let desugared = desugar_lisp_cond(args)?;
                        self.lower_lisp_expr(&desugared, env, temp_depth, library, depth + 1, out)?;
                    }
                    "loop" => {
                        if args.len() != 3 {
                            return Err("`loop` requires 3 args".into());
                        }
                        let SExpr::List(lam) = &args[2] else {
                            return Err("`loop` 3rd arg must be `(lambda ...)`".into());
                        };
                        if lam.len() < 3 {
                            return Err("malformed `loop` lambda".into());
                        }
                        let SExpr::List(lam_params) = &lam[1] else {
                            return Err("`loop` lambda params must be a list".into());
                        };
                        let (idx_name_opt, state_name) = match lam_params.as_slice() {
                            [SExpr::Sym(pi), SExpr::Sym(ps)] => (Some(pi.clone()), ps.clone()),
                            [SExpr::Sym(ps)] => (None, ps.clone()),
                            _ => return Err("`loop` lambda expects `(i s)` or `(s)`".into()),
                        };
                        let body_exprs = &lam[2..];
                        let uses_idx = idx_name_opt.as_ref().is_some_and(|iname| {
                            body_exprs.iter().any(|e| sexpr_mentions_sym(e, iname))
                        });

                        // Push initial accumulator `s`
                        self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                        let mut loop_env = env.to_vec();
                        for t in 0..temp_depth {
                            loop_env.push(format!("__tmp_{t}"));
                        }
                        loop_env.push(state_name);
                        if let Some(ref iname) = idx_name_opt
                            && uses_idx
                        {
                            out.push("0".into());
                            loop_env.push(iname.clone());
                        }

                        // Compute count (uses outer `env` which sits below `temp_depth + 1(+1)` items)
                        let extra = if uses_idx { 2 } else { 1 };
                        self.lower_lisp_expr(
                            &args[1],
                            env,
                            temp_depth + extra,
                            library,
                            depth + 1,
                            out,
                        )?;

                        let mut body_toks = Vec::new();
                        for (i, be) in body_exprs.iter().enumerate() {
                            self.lower_lisp_expr(be, &loop_env, 0, library, depth + 1, &mut body_toks)?;
                            if i + 1 < body_exprs.len() {
                                body_toks.push("drop".into());
                            }
                        }
                        if uses_idx {
                            // `s` is at depth 1 below top (`[ ..., s, i, next_s ]`), `i` at depth 0
                            self.emit_set(1, &mut body_toks)?;
                            body_toks.push("1".into());
                            body_toks.push("+".into());
                        } else {
                            // `s` is at depth 0 (`[ ..., s, next_s ]`) -> `nip`
                            body_toks.push("nip".into());
                        }
                        out.push(format!("[ {} ] times", body_toks.join(" ")));
                        if uses_idx {
                            out.push("drop".into());
                        }
                    }
                    "+" => {
                        if args.is_empty() {
                            out.push("0".into());
                        } else {
                            self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                            for a in &args[1..] {
                                self.lower_lisp_expr(
                                    a,
                                    env,
                                    temp_depth + 1,
                                    library,
                                    depth + 1,
                                    out,
                                )?;
                                out.push("+".into());
                            }
                        }
                    }
                    "*" => {
                        if args.is_empty() {
                            out.push("1".into());
                        } else {
                            self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                            for a in &args[1..] {
                                self.lower_lisp_expr(
                                    a,
                                    env,
                                    temp_depth + 1,
                                    library,
                                    depth + 1,
                                    out,
                                )?;
                                out.push("*".into());
                            }
                        }
                    }
                    "-" => {
                        if args.is_empty() {
                            return Err("`-` requires >= 1 arg".into());
                        }
                        self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                        if args.len() == 1 {
                            out.push("neg".into());
                        } else {
                            for a in &args[1..] {
                                self.lower_lisp_expr(
                                    a,
                                    env,
                                    temp_depth + 1,
                                    library,
                                    depth + 1,
                                    out,
                                )?;
                                out.push("-".into());
                            }
                        }
                    }
                    "/" | "quotient" | "div" => {
                        if args.len() != 2 {
                            return Err(format!("`{head}` requires 2 args"));
                        }
                        self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                        self.lower_lisp_expr(&args[1], env, temp_depth + 1, library, depth + 1, out)?;
                        out.push("div".into());
                    }
                    "mod" | "modulo" | "remainder" => {
                        if args.len() != 2 {
                            return Err(format!("`{head}` requires 2 args"));
                        }
                        self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                        self.lower_lisp_expr(&args[1], env, temp_depth + 1, library, depth + 1, out)?;
                        out.push("mod".into());
                    }
                    "min" | "max" => {
                        if args.is_empty() {
                            return Err(format!("`{head}` requires >= 1 arg"));
                        }
                        self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                        for a in &args[1..] {
                            self.lower_lisp_expr(a, env, temp_depth + 1, library, depth + 1, out)?;
                            out.push(head.clone());
                        }
                    }
                    "clamp" => {
                        if args.len() != 3 {
                            return Err("`clamp` requires 3 args".into());
                        }
                        self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                        self.lower_lisp_expr(&args[1], env, temp_depth + 1, library, depth + 1, out)?;
                        self.lower_lisp_expr(&args[2], env, temp_depth + 2, library, depth + 1, out)?;
                        out.push("clamp".into());
                    }
                    "abs" => {
                        if args.len() != 1 {
                            return Err("`abs` requires 1 arg".into());
                        }
                        self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                        out.push("abs".into());
                    }
                    "<" | "<=" | ">" | ">=" | "=" | "!=" => {
                        if args.len() != 2 {
                            return Err(format!("`{head}` requires 2 args"));
                        }
                        self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                        self.lower_lisp_expr(&args[1], env, temp_depth + 1, library, depth + 1, out)?;
                        let w = match head.as_str() {
                            "<" => "i64.lt",
                            "<=" => "le",
                            ">" => "gt",
                            ">=" => "ge",
                            "=" => "=",
                            _ => "neq",
                        };
                        out.push(w.into());
                    }
                    "not" => {
                        if args.len() != 1 {
                            return Err("`not` requires 1 arg".into());
                        }
                        self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                        out.push("not".into());
                    }
                    "and" => {
                        if args.is_empty() {
                            out.push("true".into());
                        } else {
                            self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                            for a in &args[1..] {
                                let mut rhs_toks = Vec::new();
                                self.lower_lisp_expr(
                                    a,
                                    env,
                                    temp_depth,
                                    library,
                                    depth + 1,
                                    &mut rhs_toks,
                                )?;
                                out.push(format!("[ {} ] [ false ] if", rhs_toks.join(" ")));
                            }
                        }
                    }
                    "or" => {
                        if args.is_empty() {
                            out.push("false".into());
                        } else {
                            self.lower_lisp_expr(&args[0], env, temp_depth, library, depth + 1, out)?;
                            for a in &args[1..] {
                                let mut rhs_toks = Vec::new();
                                self.lower_lisp_expr(
                                    a,
                                    env,
                                    temp_depth,
                                    library,
                                    depth + 1,
                                    &mut rhs_toks,
                                )?;
                                out.push(format!("[ true ] [ {} ] if", rhs_toks.join(" ")));
                            }
                        }
                    }
                    skill_name => {
                        let Some(callee) = library.get(skill_name) else {
                            return Err(format!("unknown Steel operator/skill `{skill_name}`"));
                        };
                        if args.len() != callee.param_names.len() {
                            return Err(format!(
                                "Steel skill `{skill_name}` arity mismatch: expected {}, got {}",
                                callee.param_names.len(),
                                args.len()
                            ));
                        }
                        for (ai, a) in args.iter().enumerate() {
                            self.lower_lisp_expr(
                                a,
                                env,
                                temp_depth + ai,
                                library,
                                depth + 1,
                                out,
                            )?;
                        }
                        let mut callee_env = env.to_vec();
                        for t in 0..temp_depth {
                            callee_env.push(format!("__tmp_{t}"));
                        }
                        callee_env.extend(callee.param_names.iter().cloned());
                        for (i, be) in callee.body.iter().enumerate() {
                            self.lower_lisp_expr(be, &callee_env, 0, library, depth + 1, out)?;
                            if i + 1 < callee.body.len() {
                                out.push("drop".into());
                            }
                        }
                        self.emit_drop_under_top(callee.param_names.len(), out);
                    }
                }
            }
        }
        Ok(())
    }
}

fn dsl_stmts_always_return(stmts: &[DslStmt]) -> bool {
    for s in stmts {
        match s {
            DslStmt::Return(_) => return true,
            DslStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if dsl_stmts_always_return(then_body) && dsl_stmts_always_return(else_body) {
                    return true;
                }
            }
            DslStmt::Assign { .. } | DslStmt::ForRange { .. } => {}
        }
    }
    false
}

fn collect_dsl_expr_reads(expr: &DslExpr, out: &mut BTreeSet<String>) {
    match expr {
        DslExpr::Int(_) => {}
        DslExpr::Var(v) => {
            out.insert(v.clone());
        }
        DslExpr::Neg(a) | DslExpr::Not(a) => collect_dsl_expr_reads(a, out),
        DslExpr::Bin(_, a, b) | DslExpr::LogicalAnd(a, b) | DslExpr::LogicalOr(a, b) => {
            collect_dsl_expr_reads(a, out);
            collect_dsl_expr_reads(b, out);
        }
        DslExpr::Call(_, args) => {
            for a in args {
                collect_dsl_expr_reads(a, out);
            }
        }
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => {
            collect_dsl_expr_reads(cond, out);
            collect_dsl_expr_reads(then_br, out);
            collect_dsl_expr_reads(else_br, out);
        }
    }
}

fn collect_dsl_stmt_reads(stmt: &DslStmt, out: &mut BTreeSet<String>) {
    match stmt {
        DslStmt::Assign { expr, .. } | DslStmt::Return(expr) => collect_dsl_expr_reads(expr, out),
        DslStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            collect_dsl_expr_reads(cond, out);
            for s in then_body {
                collect_dsl_stmt_reads(s, out);
            }
            for s in else_body {
                collect_dsl_stmt_reads(s, out);
            }
        }
        DslStmt::ForRange {
            start, end, body, ..
        } => {
            collect_dsl_expr_reads(start, out);
            collect_dsl_expr_reads(end, out);
            for s in body {
                collect_dsl_stmt_reads(s, out);
            }
        }
    }
}

fn collect_dsl_stmt_assigned(stmt: &DslStmt, out: &mut BTreeSet<String>) {
    match stmt {
        DslStmt::Assign { name, .. } => {
            out.insert(name.clone());
        }
        DslStmt::If {
            then_body,
            else_body,
            ..
        } => {
            for s in then_body {
                collect_dsl_stmt_assigned(s, out);
            }
            for s in else_body {
                collect_dsl_stmt_assigned(s, out);
            }
        }
        DslStmt::ForRange { body, .. } => {
            for s in body {
                collect_dsl_stmt_assigned(s, out);
            }
        }
        DslStmt::Return(_) => {}
    }
}

fn desugar_lisp_cond(clauses: &[SExpr]) -> Result<SExpr, String> {
    let SExpr::List(parts) = &clauses[0] else {
        return Err("`cond` clause must be a list".into());
    };
    if parts.len() < 2 {
        return Err("`cond` clause requires condition and body".into());
    }
    let body = if parts.len() == 2 {
        parts[1].clone()
    } else {
        let mut seq = vec![SExpr::Sym("begin".into())];
        seq.extend_from_slice(&parts[1..]);
        SExpr::List(seq)
    };
    if matches!(&parts[0], SExpr::Sym(s) if s == "else") {
        return Ok(body);
    }
    if clauses.len() == 1 {
        return Err("`cond` without `else` branch unsupported in Noble lowering".into());
    }
    let rest = desugar_lisp_cond(&clauses[1..])?;
    Ok(SExpr::List(vec![
        SExpr::Sym("if".into()),
        parts[0].clone(),
        body,
        rest,
    ]))
}

fn sexpr_mentions_sym(expr: &SExpr, target: &str) -> bool {
    match expr {
        SExpr::Sym(s) => s == target,
        SExpr::Int(_) | SExpr::Bool(_) => false,
        SExpr::List(items) => items.iter().any(|x| sexpr_mentions_sym(x, target)),
    }
}

/// Deterministically lower any supported Rust-DSL function (`fn solve(...) { ... }`) into valid,
/// static-stack-effect-checkable `noble-lang @ dde603c0` Core-Bootstrap + `NOBLE_STDLIB_PREAMBLE`.
pub fn lower_rust_dsl_to_noble(
    raw_dsl: &str,
    param_names: &[String],
    skill_id: &str,
) -> Result<String, String> {
    let stmts = parse_dsl_ast(raw_dsl)?;
    let mut ctx = NobleLowerCtx::new();
    let mut env = param_names.to_vec();
    let mut body = Vec::new();
    let returned = ctx.lower_dsl_stmts(&stmts, &mut env, &mut body, true)?;
    if !returned {
        return Err("Rust-DSL function did not terminate with `return`".into());
    }
    let mut lines = ctx.emit_helper_defs();
    lines.push(format!("def {skill_id} [ {} ]", body.join(" ")));
    Ok(lines.join("\n"))
}

/// Format a lowered Noble source with `def solve [ ... ]` FIRST (followed by any helper `def`s)
/// so it aligns cleanly with the `"```noble\ndef solve [ "` completion prefix.
pub fn format_noble_solve_first(noble_src: &str) -> Result<(String, String), String> {
    let mut solve_line: Option<String> = None;
    let mut other_lines: Vec<String> = Vec::new();
    for line in noble_src.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("def solve [ ") {
            solve_line = Some(trimmed.to_string());
        } else {
            other_lines.push(trimmed.to_string());
        }
    }
    let solve = solve_line.ok_or_else(|| "missing `def solve [ ... ]` line".to_string())?;
    let body_after_prefix = solve
        .strip_prefix("def solve [ ")
        .ok_or_else(|| "malformed `def solve [ ` prefix".to_string())?;
    let mut full_lines = vec![solve.clone()];
    full_lines.extend(other_lines.iter().cloned());
    let completion = if other_lines.is_empty() {
        format!("{body_after_prefix}\n```")
    } else {
        format!("{body_after_prefix}\n{}\n```", other_lines.join("\n"))
    };
    Ok((full_lines.join("\n"), completion))
}

/// Deterministically lower any supported Steel/Scheme S-Expression `LispSkillProgram` into valid,
/// static-stack-effect-checkable `noble-lang @ dde603c0` Core-Bootstrap + `NOBLE_STDLIB_PREAMBLE`.
pub fn lower_steel_to_noble(
    prog: &LispSkillProgram,
    library: &BTreeMap<String, LispSkillProgram>,
    skill_id: &str,
) -> Result<String, String> {
    if prog.body.is_empty() {
        return Err("empty Steel S-expr program body".into());
    }
    let mut ctx = NobleLowerCtx::new();
    let env = prog.param_names.clone();
    let mut body = Vec::new();
    for (i, expr) in prog.body.iter().enumerate() {
        ctx.lower_lisp_expr(expr, &env, 0, library, 0, &mut body)?;
        if i + 1 < prog.body.len() {
            body.push("drop".into());
        }
    }
    ctx.emit_drop_under_top(env.len(), &mut body);
    let mut lines = ctx.emit_helper_defs();
    lines.push(format!("def {skill_id} [ {} ]", body.join(" ")));
    Ok(lines.join("\n"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoweredNobleCert {
    pub source_lang: String,
    pub noble_source: String,
    pub noble_program_sha256: String,
    pub noble_code_tokens: usize,
    pub noble_ast_nodes: usize,
    pub static_typecheck_passed: bool,
    pub diff_128_checksum_match: bool,
    pub diff_128_checksum: String,
    pub diff_128_ok_vectors: usize,
    pub diff_128_trap_vectors: usize,
    pub egglog_proved_equivalent: bool,
    pub egglog_proof_us: u64,
    pub noble_eq_trace_verified: bool,
    pub noble_eq_trace_steps: usize,
    pub noble_eq_trace_schema: String,
    pub noble_eq_catalog_revision: String,
    pub fully_certified: bool,
    pub failure_reason: Option<String>,
}

/// Lower Rust-DSL -> Noble and independently verify ALL THREE certification pillars:
/// (1) Wave N1 strict static stack-effect typechecker (`0` bypasses),
/// (2) `128`-vector `compiler-lab` 64-bit boundary differential checksum parity (`0` mismatches),
/// (3) Live Egglog `EGraph` formal equivalence + fail-closed `noble-eq-trace/v1` certificate!
pub fn lower_and_certify_rust_dsl_to_noble(
    raw_dsl: &str,
    param_names: &[String],
    skill_id: &str,
    seed: u64,
) -> Result<(NobleProgram, LoweredNobleCert), String> {
    let dsl_prog = compile_dsl_to_bytecode(raw_dsl, param_names, skill_id)?;
    let noble_src = lower_rust_dsl_to_noble(raw_dsl, param_names, "solve")?;
    let empty_noble_lib = BTreeMap::new();
    let noble_prog = compile_noble_skill(&noble_src, param_names, skill_id, &empty_noble_lib)
        .map_err(|e| format!("static_typecheck_failed:{e}"))?;

    let vecs = generate_compiler_lab_128_vectors(param_names, seed);
    let diff = differential_check_128(
        &vecs,
        seed,
        |v| eval_dsl_prog_full64(&dsl_prog, v),
        |v| eval_noble_skill(&noble_prog, v, &empty_noble_lib).map(|(x, _)| x),
    );

    let dsl_sym = lift_dsl_to_sym_expr(raw_dsl, param_names)?;
    let noble_sym = lift_noble_to_sym_expr(&noble_prog, &empty_noble_lib)?;
    let eq: CrossParadigmEquivResult = prove_sym_expr_equivalence(&dsl_sym, &noble_sym);
    let trace_verified = eq.trace_verified;
    let trace_steps = eq.trace_steps;

    let fully_certified = diff.checksum_match && eq.proved && trace_verified;
    let failure_reason = if !diff.checksum_match {
        Some(format!(
            "diff_128_mismatch:{:?}",
            diff.first_mismatch
        ))
    } else if !eq.proved {
        Some("egglog_equivalence_not_proved".into())
    } else if !trace_verified {
        Some("noble_eq_trace_verification_failed".into())
    } else {
        None
    };

    let cert = LoweredNobleCert {
        source_lang: "rust_dsl".into(),
        noble_source: noble_prog.canonical_source.clone(),
        noble_program_sha256: noble_prog.program_sha256.clone(),
        noble_code_tokens: noble_prog.code_tokens,
        noble_ast_nodes: noble_prog.ast_nodes,
        static_typecheck_passed: true,
        diff_128_checksum_match: diff.checksum_match,
        diff_128_checksum: diff.checksum_a,
        diff_128_ok_vectors: diff.ok_vectors,
        diff_128_trap_vectors: diff.trap_vectors,
        egglog_proved_equivalent: eq.proved,
        egglog_proof_us: eq.egraph_elapsed_us,
        noble_eq_trace_verified: trace_verified,
        noble_eq_trace_steps: trace_steps,
        noble_eq_trace_schema: NOBLE_EQ_TRACE_SCHEMA.into(),
        noble_eq_catalog_revision: pinned_noble_eq_catalog_revision(),
        fully_certified,
        failure_reason,
    };
    Ok((noble_prog, cert))
}

/// Lower Steel S-Expr -> Noble and independently verify ALL THREE certification pillars.
pub fn lower_and_certify_steel_to_noble(
    lisp_prog: &LispSkillProgram,
    lisp_library: &BTreeMap<String, LispSkillProgram>,
    skill_id: &str,
    seed: u64,
) -> Result<(NobleProgram, LoweredNobleCert), String> {
    let noble_src = lower_steel_to_noble(lisp_prog, lisp_library, "solve")?;
    let empty_noble_lib = BTreeMap::new();
    let noble_prog =
        compile_noble_skill(&noble_src, &lisp_prog.param_names, skill_id, &empty_noble_lib)
            .map_err(|e| format!("static_typecheck_failed:{e}"))?;

    let vecs = generate_compiler_lab_128_vectors(&lisp_prog.param_names, seed);
    let diff = differential_check_128(
        &vecs,
        seed,
        |v| eval_lisp_skill(lisp_prog, v, lisp_library, false).map(|(x, _)| x),
        |v| eval_noble_skill(&noble_prog, v, &empty_noble_lib).map(|(x, _)| x),
    );

    let lisp_sym = lift_lisp_to_sym_expr(lisp_prog, lisp_library)?;
    let noble_sym = lift_noble_to_sym_expr(&noble_prog, &empty_noble_lib)?;
    let eq: CrossParadigmEquivResult = prove_sym_expr_equivalence(&lisp_sym, &noble_sym);
    let trace_verified = eq.trace_verified;
    let trace_steps = eq.trace_steps;

    let fully_certified = diff.checksum_match && eq.proved && trace_verified;
    let failure_reason = if !diff.checksum_match {
        Some(format!(
            "diff_128_mismatch:{:?}",
            diff.first_mismatch
        ))
    } else if !eq.proved {
        Some("egglog_equivalence_not_proved".into())
    } else if !trace_verified {
        Some("noble_eq_trace_verification_failed".into())
    } else {
        None
    };

    let cert = LoweredNobleCert {
        source_lang: "steel_sexpr".into(),
        noble_source: noble_prog.canonical_source.clone(),
        noble_program_sha256: noble_prog.program_sha256.clone(),
        noble_code_tokens: noble_prog.code_tokens,
        noble_ast_nodes: noble_prog.ast_nodes,
        static_typecheck_passed: true,
        diff_128_checksum_match: diff.checksum_match,
        diff_128_checksum: diff.checksum_a,
        diff_128_ok_vectors: diff.ok_vectors,
        diff_128_trap_vectors: diff.trap_vectors,
        egglog_proved_equivalent: eq.proved,
        egglog_proof_us: eq.egraph_elapsed_us,
        noble_eq_trace_verified: trace_verified,
        noble_eq_trace_steps: trace_steps,
        noble_eq_trace_schema: NOBLE_EQ_TRACE_SCHEMA.into(),
        noble_eq_catalog_revision: pinned_noble_eq_catalog_revision(),
        fully_certified,
        failure_reason,
    };
    Ok((noble_prog, cert))
}

/// CPU verification of Track N2-A compiler lowering across ALL `16` Wave N1 Track-1 + Track-2
/// reference families (`16` Rust-DSL → Noble + `16` Steel S-Expr → Noble = `32` certified lowers),
/// plus negative tamper-rejection and static stack-typecheck rejection checks.
pub fn verify_track_n2a_compiler_corpus(seed: u64) -> Result<Value> {
    let empty_lisp_lib = BTreeMap::new();
    let empty_names = BTreeSet::new();
    let empty_noble_lib = BTreeMap::new();

    let mut triplets = Vec::new();
    for fam in [
        LispTaskFamily::Stage1TieredTariff,
        LispTaskFamily::Stage1CappedGrowthLoop,
        LispTaskFamily::Stage2TieredInvoice,
        LispTaskFamily::Stage2GrowthThenTariff,
        LispTaskFamily::AdvCliffTariff,
        LispTaskFamily::AdvDrainFloorLoop,
        LispTaskFamily::AdvCliffInvoiceFloor,
        LispTaskFamily::AdvDrainThenCliffTariff,
    ] {
        triplets.push(("track1_x1", reference_triplet_for_track1(fam)));
    }
    for fam in Track2Family::ALL {
        triplets.push(("track2_zero_check", reference_triplet_for_track2(fam)));
    }

    let mut rows = Vec::with_capacity(triplets.len());
    let mut rust_certified = 0usize;
    let mut steel_certified = 0usize;
    let mut total_diff_vectors = 0usize;
    let mut rust_trace_steps_sum = 0usize;
    let mut steel_trace_steps_sum = 0usize;
    let mut rust_proof_us_sum = 0u64;
    let mut steel_proof_us_sum = 0u64;

    for (idx, (track, trip)) in triplets.iter().enumerate() {
        let fam_seed = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9));
        let (_, rust_cert) = lower_and_certify_rust_dsl_to_noble(
            &trip.rust_dsl,
            &trip.param_names,
            &trip.family_id,
            fam_seed,
        )
        .map_err(|e| anyhow::anyhow!("Rust-DSL -> Noble failed on {}: {e}", trip.family_id))?;

        let lisp_prog = compile_lisp_skill(
            &trip.steel_sexpr,
            &trip.param_names,
            &trip.family_id,
            &empty_names,
        )
        .map_err(|e| anyhow::anyhow!("compile Steel ref {}: {e}", trip.family_id))?;
        let (_, steel_cert) = lower_and_certify_steel_to_noble(
            &lisp_prog,
            &empty_lisp_lib,
            &trip.family_id,
            fam_seed,
        )
        .map_err(|e| anyhow::anyhow!("Steel -> Noble failed on {}: {e}", trip.family_id))?;

        if rust_cert.fully_certified {
            rust_certified += 1;
        }
        if steel_cert.fully_certified {
            steel_certified += 1;
        }
        total_diff_vectors += 2 * DEFAULT_N2_DIFF_VECTORS;
        rust_trace_steps_sum += rust_cert.noble_eq_trace_steps;
        steel_trace_steps_sum += steel_cert.noble_eq_trace_steps;
        rust_proof_us_sum += rust_cert.egglog_proof_us;
        steel_proof_us_sum += steel_cert.egglog_proof_us;

        rows.push(json!({
            "track": track,
            "family_id": trip.family_id,
            "arity": trip.param_names.len(),
            "rust_to_noble": {
                "fully_certified": rust_cert.fully_certified,
                "static_typecheck_passed": rust_cert.static_typecheck_passed,
                "diff_128_checksum_match": rust_cert.diff_128_checksum_match,
                "diff_128_checksum": rust_cert.diff_128_checksum,
                "egglog_proved_equivalent": rust_cert.egglog_proved_equivalent,
                "egglog_proof_us": rust_cert.egglog_proof_us,
                "noble_eq_trace_verified": rust_cert.noble_eq_trace_verified,
                "noble_eq_trace_steps": rust_cert.noble_eq_trace_steps,
                "noble_code_tokens": rust_cert.noble_code_tokens,
                "noble_ast_nodes": rust_cert.noble_ast_nodes,
                "noble_program_sha256": rust_cert.noble_program_sha256,
            },
            "steel_to_noble": {
                "fully_certified": steel_cert.fully_certified,
                "static_typecheck_passed": steel_cert.static_typecheck_passed,
                "diff_128_checksum_match": steel_cert.diff_128_checksum_match,
                "diff_128_checksum": steel_cert.diff_128_checksum,
                "egglog_proved_equivalent": steel_cert.egglog_proved_equivalent,
                "egglog_proof_us": steel_cert.egglog_proof_us,
                "noble_eq_trace_verified": steel_cert.noble_eq_trace_verified,
                "noble_eq_trace_steps": steel_cert.noble_eq_trace_steps,
                "noble_code_tokens": steel_cert.noble_code_tokens,
                "noble_ast_nodes": steel_cert.noble_ast_nodes,
                "noble_program_sha256": steel_cert.noble_program_sha256,
            },
        }));
    }

    // Negative control 1: static stack-effect checker rejects underflow & branch arity mismatch
    let neg_underflow = compile_noble_skill(
        "def solve [ + + + ]",
        &["a".into(), "b".into()],
        "neg_underflow",
        &empty_noble_lib,
    )
    .is_err();
    let neg_branch_arity = compile_noble_skill(
        "def solve [ 2dup i64.lt [ dup + ] [ drop ] if ]",
        &["a".into(), "b".into()],
        "neg_branch",
        &empty_noble_lib,
    )
    .is_err();

    // Negative control 2: tampered `noble-eq-trace/v1` certificate is rejected fail-closed
    let lhs = SymExpr::App("Min".into(), vec![SymExpr::Var("p0".into()), SymExpr::Var("p1".into())]);
    let rhs = SymExpr::App(
        "If".into(),
        vec![
            SymExpr::App("Lt".into(), vec![SymExpr::Var("p0".into()), SymExpr::Var("p1".into())]),
            SymExpr::Var("p0".into()),
            SymExpr::Var("p1".into()),
        ],
    );
    let eq = prove_sym_expr_equivalence(&lhs, &rhs);
    if !eq.proved || !eq.trace_verified {
        bail!("expected verified noble-eq-trace/v1 on Min vs If(Lt)");
    }
    let dummy_sat = SaturationStats {
        iterations: eq.sat_iterations,
        saturated_cleanly: true,
        early_stopped_proved: true,
        rules_fired: eq.rules_fired,
        constant_folds: 0,
        unions_performed: 0,
        eclasses: eq.eclasses,
        enodes: eq.enodes,
    };
    let mut tampered = synthesize_noble_eq_trace(&lhs, &rhs, &dummy_sat, eq.egraph_elapsed_us)
        .ok_or_else(|| anyhow::anyhow!("expected noble-eq-trace/v1 on Min vs If(Lt)"))?;
    tampered.end_term = "(var p0)".into();
    let neg_tamper_rejected = verify_noble_eq_trace(&tampered).is_err();

    if rust_certified != triplets.len() || steel_certified != triplets.len() {
        bail!(
            "Track N2-A corpus verification incomplete: rust={rust_certified}/{}, steel={steel_certified}/{}",
            triplets.len(),
            triplets.len()
        );
    }
    if !neg_underflow || !neg_branch_arity || !neg_tamper_rejected {
        bail!("Track N2-A negative fail-closed controls failed");
    }

    Ok(json!({
        "families_tested": triplets.len(),
        "rust_dsl_to_noble_certified": rust_certified,
        "steel_sexpr_to_noble_certified": steel_certified,
        "all_32_lowers_certified": rust_certified == triplets.len() && steel_certified == triplets.len(),
        "total_128_diff_vectors_checked": total_diff_vectors,
        "mean_rust_to_noble_trace_steps": rust_trace_steps_sum as f64 / triplets.len() as f64,
        "mean_steel_to_noble_trace_steps": steel_trace_steps_sum as f64 / triplets.len() as f64,
        "mean_rust_to_noble_proof_us": rust_proof_us_sum as f64 / triplets.len() as f64,
        "mean_steel_to_noble_proof_us": steel_proof_us_sum as f64 / triplets.len() as f64,
        "negative_static_underflow_rejected": neg_underflow,
        "negative_static_branch_arity_rejected": neg_branch_arity,
        "negative_trace_tamper_rejected": neg_tamper_rejected,
        "per_family": rows,
    }))
}

// ---------------------------------------------------------------------------
// PART 2: Track N2-B — Brand-New Disjoint DEV-Only Corpus (`24` Tasks across
// `8` Disjoint `n2_dev_*` Families) + Egglog `M = 3` Certified Noble Variants
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum N2DevFamily {
    WeightedMixSum,
    BoundedMarginBonus,
    ThresholdRebateIf,
    AbsDiffPenalty,
    DivModBundleCost,
    PiecewiseBandRate,
    LinearAccumLoop,
    ScaledDriftLoop,
}

impl N2DevFamily {
    pub const ALL: [Self; 8] = [
        Self::WeightedMixSum,
        Self::BoundedMarginBonus,
        Self::ThresholdRebateIf,
        Self::AbsDiffPenalty,
        Self::DivModBundleCost,
        Self::PiecewiseBandRate,
        Self::LinearAccumLoop,
        Self::ScaledDriftLoop,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::WeightedMixSum => "n2_dev_weighted_mix_sum",
            Self::BoundedMarginBonus => "n2_dev_bounded_margin_bonus",
            Self::ThresholdRebateIf => "n2_dev_threshold_rebate_if",
            Self::AbsDiffPenalty => "n2_dev_abs_diff_penalty",
            Self::DivModBundleCost => "n2_dev_divmod_bundle_cost",
            Self::PiecewiseBandRate => "n2_dev_piecewise_band_rate",
            Self::LinearAccumLoop => "n2_dev_linear_accum_loop",
            Self::ScaledDriftLoop => "n2_dev_scaled_drift_loop",
        }
    }
}

#[derive(Debug, Clone)]
pub struct N2DevTask {
    pub task_id: String,
    pub family: N2DevFamily,
    pub split: &'static str,
    pub param_names: Vec<String>,
    pub prompt: String,
    pub reference_rust_dsl: String,
    pub expected_answer: i64,
}

fn rng_i64(rng: &mut SplitMix64, lo: i64, hi: i64) -> i64 {
    let span = (hi - lo) as u64 + 1;
    lo + (rng.next_u64() % span) as i64
}

fn format_args_eq(params: &[&str], vals: &[i64]) -> String {
    params
        .iter()
        .zip(vals.iter())
        .map(|(p, v)| format!("{p} = {v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Build the brand-new strictly DEV-only corpus (`8` disjoint `n2_dev_*` families × `per_family`
/// = `24` tasks by default: `16` `dev_train` + `8` `dev_val`, ZERO overlap with Wave N1 Track-1
/// `N = 36` or Track-2 `N = 24` held-out families!).
pub fn build_n2_dev_corpus(dev_seed: u64, per_family: usize) -> Vec<N2DevTask> {
    let mut rng = SplitMix64::new(dev_seed ^ 0x4E32_4445);
    let mut tasks = Vec::new();
    let per_fam = per_family.max(2);

    for fam in N2DevFamily::ALL {
        for idx in 0..per_fam {
            let split = if idx + 1 == per_fam {
                "dev_val"
            } else {
                "dev_train"
            };
            let task = match fam {
                N2DevFamily::WeightedMixSum => {
                    let params = ["qty_a", "qty_b", "wt_a", "wt_b", "bias"];
                    let eval = |v: &[i64]| v[0] * v[2] + v[1] * v[3] + v[4];
                    let c1 = [
                        rng_i64(&mut rng, 3, 25),
                        rng_i64(&mut rng, 4, 28),
                        rng_i64(&mut rng, 2, 12),
                        rng_i64(&mut rng, 3, 14),
                        rng_i64(&mut rng, 10, 90),
                    ];
                    let c2 = [
                        rng_i64(&mut rng, 15, 60),
                        rng_i64(&mut rng, 10, 50),
                        rng_i64(&mut rng, 5, 19),
                        rng_i64(&mut rng, 4, 17),
                        rng_i64(&mut rng, 25, 150),
                    ];
                    let q = [
                        rng_i64(&mut rng, 20, 120),
                        rng_i64(&mut rng, 15, 110),
                        rng_i64(&mut rng, 6, 25),
                        rng_i64(&mut rng, 5, 22),
                        rng_i64(&mut rng, 40, 260),
                    ];
                    let prompt = format!(
                        "Compute a weighted blend score with an additive bias (exact integer).\n\
                         Given integer inputs: qty_a, qty_b, wt_a, wt_b, bias.\n\
                         Rule: Multiply qty_a by wt_a, multiply qty_b by wt_b, sum both products, and add bias.\n\
                         Public check 1: {} => {}.\n\
                         Public check 2: {} => {}.\n\
                         Target query: {}.\n\
                         Return the exact integer answer for the target query.",
                        format_args_eq(&params, &c1),
                        eval(&c1),
                        format_args_eq(&params, &c2),
                        eval(&c2),
                        format_args_eq(&params, &q),
                    );
                    N2DevTask {
                        task_id: format!("n2_dev_weighted_mix_{idx:02}"),
                        family: fam,
                        split,
                        param_names: params.iter().map(|s| (*s).to_string()).collect(),
                        prompt,
                        reference_rust_dsl: "\
fn solve(qty_a, qty_b, wt_a, wt_b, bias) {
    return qty_a * wt_a + qty_b * wt_b + bias;
}"
                        .into(),
                        expected_answer: eval(&q),
                    }
                }
                N2DevFamily::BoundedMarginBonus => {
                    let params = ["score", "target", "mult", "lo", "hi"];
                    let eval = |v: &[i64]| ((v[0] - v[1]) * v[2]).max(v[3]).min(v[4]);
                    let gen_vec = |r: &mut SplitMix64| {
                        let lo = rng_i64(r, 0, 40);
                        let hi = lo + rng_i64(r, 80, 320);
                        let target = rng_i64(r, 40, 120);
                        let score = target + rng_i64(r, -25, 65);
                        let mult = rng_i64(r, 3, 14);
                        [score, target, mult, lo, hi]
                    };
                    let c1 = gen_vec(&mut rng);
                    let c2 = gen_vec(&mut rng);
                    let q = gen_vec(&mut rng);
                    let prompt = format!(
                        "Compute a clamped performance margin bonus (exact integer).\n\
                         Given integer inputs: score, target, mult, lo, hi.\n\
                         Rule: Subtract target from score, multiply the difference by mult, and clamp the result between lo (minimum) and hi (maximum).\n\
                         Public check 1: {} => {}.\n\
                         Public check 2: {} => {}.\n\
                         Target query: {}.\n\
                         Return the exact integer answer for the target query.",
                        format_args_eq(&params, &c1),
                        eval(&c1),
                        format_args_eq(&params, &c2),
                        eval(&c2),
                        format_args_eq(&params, &q),
                    );
                    N2DevTask {
                        task_id: format!("n2_dev_bounded_margin_{idx:02}"),
                        family: fam,
                        split,
                        param_names: params.iter().map(|s| (*s).to_string()).collect(),
                        prompt,
                        reference_rust_dsl: "\
fn solve(score, target, mult, lo, hi) {
    let raw = (score - target) * mult;
    return clamp(raw, lo, hi);
}"
                        .into(),
                        expected_answer: eval(&q),
                    }
                }
                N2DevFamily::ThresholdRebateIf => {
                    let params = ["qty", "cut", "disc_a", "disc_b", "base"];
                    let eval = |v: &[i64]| {
                        let d = if v[0] >= v[1] { v[2] } else { v[3] };
                        (v[4] - d).max(0)
                    };
                    let gen_vec = |r: &mut SplitMix64, above: bool| {
                        let cut = rng_i64(r, 30, 120);
                        let qty = if above {
                            cut + rng_i64(r, 0, 80)
                        } else {
                            (cut - rng_i64(r, 1, 25)).max(1)
                        };
                        let disc_a = rng_i64(r, 40, 140);
                        let disc_b = rng_i64(r, 10, 35);
                        let base = rng_i64(r, 60, 450);
                        [qty, cut, disc_a, disc_b, base]
                    };
                    let c1 = gen_vec(&mut rng, true);
                    let c2 = gen_vec(&mut rng, false);
                    let q = gen_vec(&mut rng, idx % 2 == 0);
                    let prompt = format!(
                        "Compute a net charge after a threshold-selected rebate floored at zero (exact integer).\n\
                         Given integer inputs: qty, cut, disc_a, disc_b, base.\n\
                         Rule: If qty >= cut select discount disc_a, otherwise select disc_b. Subtract the selected discount from base and return max(0, result).\n\
                         Public check 1: {} => {}.\n\
                         Public check 2: {} => {}.\n\
                         Target query: {}.\n\
                         Return the exact integer answer for the target query.",
                        format_args_eq(&params, &c1),
                        eval(&c1),
                        format_args_eq(&params, &c2),
                        eval(&c2),
                        format_args_eq(&params, &q),
                    );
                    N2DevTask {
                        task_id: format!("n2_dev_threshold_rebate_{idx:02}"),
                        family: fam,
                        split,
                        param_names: params.iter().map(|s| (*s).to_string()).collect(),
                        prompt,
                        reference_rust_dsl: "\
fn solve(qty, cut, disc_a, disc_b, base) {
    let mut disc = disc_b;
    if qty >= cut {
        disc = disc_a;
    }
    return max(0, base - disc);
}"
                        .into(),
                        expected_answer: eval(&q),
                    }
                }
                N2DevFamily::AbsDiffPenalty => {
                    let params = ["meas", "ref_val", "free_tol", "scale", "cap"];
                    let eval = |v: &[i64]| {
                        let err = (v[0] - v[1]).abs();
                        ((err - v[2]).max(0) * v[3]).min(v[4])
                    };
                    let gen_vec = |r: &mut SplitMix64| {
                        let ref_val = rng_i64(r, 100, 300);
                        let meas = ref_val + rng_i64(r, -90, 95);
                        let free_tol = rng_i64(r, 5, 25);
                        let scale = rng_i64(r, 4, 15);
                        let cap = rng_i64(r, 120, 600);
                        [meas, ref_val, free_tol, scale, cap]
                    };
                    let c1 = gen_vec(&mut rng);
                    let c2 = gen_vec(&mut rng);
                    let q = gen_vec(&mut rng);
                    let prompt = format!(
                        "Compute a capped absolute-deviation penalty outside a free tolerance band (exact integer).\n\
                         Given integer inputs: meas, ref_val, free_tol, scale, cap.\n\
                         Rule: Compute err = abs(meas - ref_val), subtract free_tol and floor at 0, multiply by scale, and cap above at cap.\n\
                         Public check 1: {} => {}.\n\
                         Public check 2: {} => {}.\n\
                         Target query: {}.\n\
                         Return the exact integer answer for the target query.",
                        format_args_eq(&params, &c1),
                        eval(&c1),
                        format_args_eq(&params, &c2),
                        eval(&c2),
                        format_args_eq(&params, &q),
                    );
                    N2DevTask {
                        task_id: format!("n2_dev_abs_diff_pen_{idx:02}"),
                        family: fam,
                        split,
                        param_names: params.iter().map(|s| (*s).to_string()).collect(),
                        prompt,
                        reference_rust_dsl: "\
fn solve(meas, ref_val, free_tol, scale, cap) {
    let excess = max(0, abs(meas - ref_val) - free_tol);
    return min(cap, excess * scale);
}"
                        .into(),
                        expected_answer: eval(&q),
                    }
                }
                N2DevFamily::DivModBundleCost => {
                    let params = ["items", "pack_mod", "pack_price", "unit_price"];
                    let eval = |v: &[i64]| (v[0] / v[1]) * v[2] + (v[0] % v[1]) * v[3];
                    let gen_vec = |r: &mut SplitMix64| {
                        let pack_mod = rng_i64(r, 4, 16);
                        let items = rng_i64(r, 15, 190);
                        let unit_price = rng_i64(r, 5, 19);
                        let pack_price = pack_mod * unit_price - rng_i64(r, 2, pack_mod * 2);
                        [items, pack_mod, pack_price, unit_price]
                    };
                    let c1 = gen_vec(&mut rng);
                    let c2 = gen_vec(&mut rng);
                    let q = gen_vec(&mut rng);
                    let prompt = format!(
                        "Compute total pack-and-remainder bundle cost (exact integer).\n\
                         Given integer inputs: items, pack_mod, pack_price, unit_price.\n\
                         Rule: Divide items by pack_mod (truncating integer division) to get full packs priced at pack_price each, and price the remaining (items % pack_mod) single items at unit_price each. Return the sum.\n\
                         Public check 1: {} => {}.\n\
                         Public check 2: {} => {}.\n\
                         Target query: {}.\n\
                         Return the exact integer answer for the target query.",
                        format_args_eq(&params, &c1),
                        eval(&c1),
                        format_args_eq(&params, &c2),
                        eval(&c2),
                        format_args_eq(&params, &q),
                    );
                    N2DevTask {
                        task_id: format!("n2_dev_divmod_bundle_{idx:02}"),
                        family: fam,
                        split,
                        param_names: params.iter().map(|s| (*s).to_string()).collect(),
                        prompt,
                        reference_rust_dsl: "\
fn solve(items, pack_mod, pack_price, unit_price) {
    let packs = items / pack_mod;
    let rem = items % pack_mod;
    return packs * pack_price + rem * unit_price;
}"
                        .into(),
                        expected_answer: eval(&q),
                    }
                }
                N2DevFamily::PiecewiseBandRate => {
                    let params = ["load", "low_cut", "high_cut", "r_lo", "r_mid", "r_hi"];
                    let eval = |v: &[i64]| {
                        let r = if v[0] < v[1] {
                            v[3]
                        } else if v[0] > v[2] {
                            v[5]
                        } else {
                            v[4]
                        };
                        v[0] * r
                    };
                    let gen_vec = |r: &mut SplitMix64, band: usize| {
                        let low_cut = rng_i64(r, 20, 60);
                        let high_cut = low_cut + rng_i64(r, 40, 100);
                        let load = match band % 3 {
                            0 => rng_i64(r, 5, low_cut - 1),
                            1 => rng_i64(r, low_cut, high_cut),
                            _ => high_cut + rng_i64(r, 5, 70),
                        };
                        let r_lo = rng_i64(r, 3, 9);
                        let r_mid = r_lo + rng_i64(r, 3, 8);
                        let r_hi = r_mid + rng_i64(r, 4, 11);
                        [load, low_cut, high_cut, r_lo, r_mid, r_hi]
                    };
                    let c1 = gen_vec(&mut rng, 0);
                    let c2 = gen_vec(&mut rng, 2);
                    let q = gen_vec(&mut rng, idx);
                    let prompt = format!(
                        "Compute a three-band flat rate charge (exact integer).\n\
                         Given integer inputs: load, low_cut, high_cut, r_lo, r_mid, r_hi.\n\
                         Rule: If load < low_cut use rate r_lo; else if load > high_cut use rate r_hi; otherwise use rate r_mid. Return load * rate.\n\
                         Public check 1: {} => {}.\n\
                         Public check 2: {} => {}.\n\
                         Target query: {}.\n\
                         Return the exact integer answer for the target query.",
                        format_args_eq(&params, &c1),
                        eval(&c1),
                        format_args_eq(&params, &c2),
                        eval(&c2),
                        format_args_eq(&params, &q),
                    );
                    N2DevTask {
                        task_id: format!("n2_dev_piecewise_band_{idx:02}"),
                        family: fam,
                        split,
                        param_names: params.iter().map(|s| (*s).to_string()).collect(),
                        prompt,
                        reference_rust_dsl: "\
fn solve(load, low_cut, high_cut, r_lo, r_mid, r_hi) {
    let mut rate = r_mid;
    if load < low_cut {
        rate = r_lo;
    } else {
        if load > high_cut {
            rate = r_hi;
        }
    }
    return load * rate;
}"
                        .into(),
                        expected_answer: eval(&q),
                    }
                }
                N2DevFamily::LinearAccumLoop => {
                    let params = ["init_v", "reps", "step_add", "step_sub", "floor_v"];
                    let eval = |v: &[i64]| {
                        let mut cur = v[0];
                        for _ in 0..v[1].max(0) {
                            cur = (cur + v[2] - v[3]).max(v[4]);
                        }
                        cur
                    };
                    let gen_vec = |r: &mut SplitMix64| {
                        let init_v = rng_i64(r, 40, 140);
                        let reps = rng_i64(r, 3, 9);
                        let step_add = rng_i64(r, 5, 22);
                        let step_sub = rng_i64(r, 8, 28);
                        let floor_v = rng_i64(r, 15, 65);
                        [init_v, reps, step_add, step_sub, floor_v]
                    };
                    let c1 = gen_vec(&mut rng);
                    let c2 = gen_vec(&mut rng);
                    let q = gen_vec(&mut rng);
                    let prompt = format!(
                        "Simulate a floored linear step accumulator loop (exact integer).\n\
                         Given integer inputs: init_v, reps, step_add, step_sub, floor_v.\n\
                         Rule: Start cur = init_v. Repeat reps times: update cur = max(floor_v, cur + step_add - step_sub). Return cur.\n\
                         Public check 1: {} => {}.\n\
                         Public check 2: {} => {}.\n\
                         Target query: {}.\n\
                         Return the exact integer answer for the target query.",
                        format_args_eq(&params, &c1),
                        eval(&c1),
                        format_args_eq(&params, &c2),
                        eval(&c2),
                        format_args_eq(&params, &q),
                    );
                    N2DevTask {
                        task_id: format!("n2_dev_linear_accum_{idx:02}"),
                        family: fam,
                        split,
                        param_names: params.iter().map(|s| (*s).to_string()).collect(),
                        prompt,
                        reference_rust_dsl: "\
fn solve(init_v, reps, step_add, step_sub, floor_v) {
    let mut cur = init_v;
    for i in 0..reps {
        cur = max(floor_v, cur + step_add - step_sub);
    }
    return cur;
}"
                        .into(),
                        expected_answer: eval(&q),
                    }
                }
                N2DevFamily::ScaledDriftLoop => {
                    let params = ["init_v", "reps", "gain", "div_m", "ceil_v"];
                    let eval = |v: &[i64]| {
                        let mut cur = v[0];
                        for _ in 0..v[1].max(0) {
                            cur = (cur + cur / v[3] + v[2]).min(v[4]);
                        }
                        cur
                    };
                    let gen_vec = |r: &mut SplitMix64| {
                        let init_v = rng_i64(r, 25, 95);
                        let reps = rng_i64(r, 3, 8);
                        let gain = rng_i64(r, 4, 18);
                        let div_m = rng_i64(r, 4, 11);
                        let ceil_v = rng_i64(r, 150, 520);
                        [init_v, reps, gain, div_m, ceil_v]
                    };
                    let c1 = gen_vec(&mut rng);
                    let c2 = gen_vec(&mut rng);
                    let q = gen_vec(&mut rng);
                    let prompt = format!(
                        "Simulate a capped compounding drift loop (exact integer).\n\
                         Given integer inputs: init_v, reps, gain, div_m, ceil_v.\n\
                         Rule: Start cur = init_v. Repeat reps times: update cur = min(ceil_v, cur + cur / div_m + gain) using truncating integer division. Return cur.\n\
                         Public check 1: {} => {}.\n\
                         Public check 2: {} => {}.\n\
                         Target query: {}.\n\
                         Return the exact integer answer for the target query.",
                        format_args_eq(&params, &c1),
                        eval(&c1),
                        format_args_eq(&params, &c2),
                        eval(&c2),
                        format_args_eq(&params, &q),
                    );
                    N2DevTask {
                        task_id: format!("n2_dev_scaled_drift_{idx:02}"),
                        family: fam,
                        split,
                        param_names: params.iter().map(|s| (*s).to_string()).collect(),
                        prompt,
                        reference_rust_dsl: "\
fn solve(init_v, reps, gain, div_m, ceil_v) {
    let mut cur = init_v;
    for i in 0..reps {
        cur = min(ceil_v, cur + cur / div_m + gain);
    }
    return cur;
}"
                        .into(),
                        expected_answer: eval(&q),
                    }
                }
            };
            tasks.push(task);
        }
    }
    tasks
}

/// Programmatically assert `0%` overlap between Wave N2 DEV tasks and Wave N1 Track-1 (`N = 36`)
/// and Track-2 (`N = 24`) held-out eval tasks across family IDs, task IDs, prompts, and parameter
/// signatures.
pub fn verify_n2_dev_eval_disjointness(
    dev_tasks: &[N2DevTask],
    track1_tasks: &[LispEvalTask],
    track2_tasks: &[Track2ZeroChkTask],
) -> Result<Value> {
    let dev_fams: BTreeSet<String> = dev_tasks
        .iter()
        .map(|t| t.family.as_str().to_string())
        .collect();
    let eval_fams: BTreeSet<String> = track1_tasks
        .iter()
        .map(|t| t.family.as_str().to_string())
        .chain(track2_tasks.iter().map(|t| t.family.as_str().to_string()))
        .collect();
    let fam_overlap: Vec<String> = dev_fams.intersection(&eval_fams).cloned().collect();

    let dev_ids: BTreeSet<String> = dev_tasks.iter().map(|t| t.task_id.clone()).collect();
    let eval_ids: BTreeSet<String> = track1_tasks
        .iter()
        .map(|t| t.task_id.clone())
        .chain(track2_tasks.iter().map(|t| t.task_id.clone()))
        .collect();
    let id_overlap: Vec<String> = dev_ids.intersection(&eval_ids).cloned().collect();

    let dev_prompts: BTreeSet<String> = dev_tasks.iter().map(|t| t.prompt.clone()).collect();
    let eval_prompts: BTreeSet<String> = track1_tasks
        .iter()
        .map(|t| t.prompt.clone())
        .chain(track2_tasks.iter().map(|t| t.prompt.clone()))
        .collect();
    let prompt_overlap: usize = dev_prompts.intersection(&eval_prompts).count();

    let dev_param_sigs: BTreeSet<Vec<String>> =
        dev_tasks.iter().map(|t| t.param_names.clone()).collect();
    let eval_param_sigs: BTreeSet<Vec<String>> = [
        LispTaskFamily::Stage1TieredTariff,
        LispTaskFamily::Stage1CappedGrowthLoop,
        LispTaskFamily::Stage2TieredInvoice,
        LispTaskFamily::Stage2GrowthThenTariff,
        LispTaskFamily::AdvCliffTariff,
        LispTaskFamily::AdvDrainFloorLoop,
        LispTaskFamily::AdvCliffInvoiceFloor,
        LispTaskFamily::AdvDrainThenCliffTariff,
    ]
    .iter()
    .map(|&f| reference_triplet_for_track1(f).param_names)
    .chain(
        Track2Family::ALL
            .iter()
            .map(|&f| reference_triplet_for_track2(f).param_names),
    )
    .collect();
    let param_sig_overlap: usize = dev_param_sigs.intersection(&eval_param_sigs).count();

    if !fam_overlap.is_empty()
        || !id_overlap.is_empty()
        || prompt_overlap > 0
        || param_sig_overlap > 0
    {
        bail!(
            "DEV/EVAL disjointness violation: fam_overlap={fam_overlap:?}, id_overlap={id_overlap:?}, prompt_overlap={prompt_overlap}, param_sig_overlap={param_sig_overlap}"
        );
    }

    let dev_train_count = dev_tasks.iter().filter(|t| t.split == "dev_train").count();
    let dev_val_count = dev_tasks.iter().filter(|t| t.split == "dev_val").count();

    Ok(json!({
        "dev_tasks_total": dev_tasks.len(),
        "dev_train_tasks": dev_train_count,
        "dev_val_tasks": dev_val_count,
        "dev_families": dev_fams.len(),
        "eval_track1_tasks": track1_tasks.len(),
        "eval_track2_tasks": track2_tasks.len(),
        "eval_families": eval_fams.len(),
        "family_overlap_count": 0,
        "task_id_overlap_count": 0,
        "prompt_overlap_count": 0,
        "param_signature_overlap_count": 0,
        "strict_zero_overlap_verified": true,
    }))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertifiedNobleVariant {
    pub variant_idx: usize,
    pub style_label: String,
    pub noble_source: String,
    pub completion_after_prefix: String,
    pub noble_program_sha256: String,
    pub code_tokens: usize,
    pub static_typecheck_passed: bool,
    pub diff_128_match: bool,
    pub egglog_proved_vs_canonical: bool,
    pub egglog_proved_vs_dsl: bool,
    pub noble_eq_trace_verified: bool,
    pub noble_eq_trace_steps: usize,
}

/// Provide the `M = 2` hand-structured idiomatic + Egglog-rewritten Noble forms for each
/// `N2DevFamily` (Form 0 = canonical combinator style, Form 1 = Egglog algebraic rewrite form),
/// which are combined with Form 2 (auto-lowered via Track N2-A `lower_rust_dsl_to_noble`) and
/// ALL THREE are verified via static stack-effect typecheck + `128`-vector differential parity +
/// live Egglog `EGraph` formal equivalence + fail-closed `noble-eq-trace/v1` certificates!
fn dev_family_idiomatic_and_egglog_forms(family: N2DevFamily) -> (&'static str, &'static str) {
    match family {
        // Stack: qty_a qty_b wt_a wt_b bias
        N2DevFamily::WeightedMixSum => (
            // Form 0: canonical combinator style (`qty_a * wt_a + qty_b * wt_b + bias`)
            "def solve [ [ [ [ swap ] dip * ] dip rot * + ] dip + ]",
            // Form 1: commuted multiplication & addition (`bias + (wt_b * qty_b + wt_a * qty_a)`)
            "def solve [ [ [ [ swap ] dip swap * ] dip rot swap * swap + ] dip swap + ]",
        ),
        // Stack: score target mult lo hi
        N2DevFamily::BoundedMarginBonus => (
            // Form 0: canonical `clamp` (`clamp((score - target) * mult, lo, hi)`)
            "def solve [ [ [ [ - ] dip * ] dip ] dip clamp ]",
            // Form 1: expanded `max` + commuted `min` (`min(hi, max(lo, mult * (score - target)))`)
            "def solve [ [ [ [ - ] dip swap * ] dip swap max ] dip swap min ]",
        ),
        // Stack: qty cut disc_a disc_b base
        N2DevFamily::ThresholdRebateIf => (
            // Form 0: `ge` + `[ drop ] [ nip ] if` + `0 max`
            "def solve [ [ [ [ ge ] dip ] dip rot [ drop ] [ nip ] if ] dip swap - 0 max ]",
            // Form 1: flipped `i64.lt` condition + swapped branches + commuted `max`
            "def solve [ [ [ [ i64.lt ] dip ] dip rot [ nip ] [ drop ] if ] dip swap - 0 swap max ]",
        ),
        // Stack: meas ref_val free_tol scale cap
        N2DevFamily::AbsDiffPenalty => (
            // Form 0: `abs` + `0 max` + `*` + `min`
            "def solve [ [ [ [ - abs ] dip - 0 max ] dip * ] dip min ]",
            // Form 1: expanded `abs` branch + commuted `max`/`*`/`min`
            "def solve [ [ [ [ - dup 0 i64.lt [ 0 swap - ] [ ] if ] dip - 0 swap max ] dip swap * ] dip swap min ]",
        ),
        // Stack: items pack_sz pack_price unit_price
        N2DevFamily::DivModBundleCost => (
            // Form 0: single `i64.div-rem` unpacking `(q, r)` cleanly
            "def solve [ [ [ i64.div-rem ] dip rot * ] dip rot * + ]",
            // Form 1: commuted `*` & `+` (`unit_price * (items % pack_sz) + pack_price * (items / pack_sz)`)
            "def solve [ [ [ i64.div-rem ] dip rot swap * ] dip rot swap * swap + ]",
        ),
        // Stack: load low_cut high_cut r_lo r_mid r_hi
        N2DevFamily::PiecewiseBandRate => (
            // Form 0: `i64.lt` + `gt` nested `if` with `load` kept underneath
            "def solve [ [ [ [ pick3 swap gt [ over swap i64.lt ] dip swap ] dip ] dip ] dip rot4 [ drop drop nip ] [ [ [ drop ] dip ] dip rot [ nip ] [ drop ] if ] if * ]",
            // Form 1: flipped `ge` / `le` with swapped branches & commuted `*`
            "def solve [ [ [ [ pick3 swap le [ over swap ge ] dip swap ] dip ] dip ] dip rot4 [ [ [ drop ] dip ] dip rot [ drop ] [ nip ] if ] [ drop drop nip ] if swap * ]",
        ),
        // Stack: init_v reps step_add step_sub floor_v
        N2DevFamily::LinearAccumLoop => (
            // Form 0: `(cur + step_add) - step_sub` with `max` inside `times`
            "def solve [ rot4 [ rot4 [ rot rot ] dip ] dip [ pick3 + over - pick4 max ] times [ drop drop drop ] dip ]",
            // Form 1: Egglog `bv64_add_comm` + `bv64_max_comm` (`(step_add + cur) - step_sub`, exact checked-i64 trap parity!)
            "def solve [ rot4 [ rot4 [ rot rot ] dip ] dip [ pick3 swap + over - pick4 swap max ] times [ drop drop drop ] dip ]",
        ),
        // Stack: init_v reps gain div_m ceil_v
        N2DevFamily::ScaledDriftLoop => (
            // Form 0: `(cur + cur / div_m) + gain` with `min` inside `times`
            "def solve [ rot4 [ rot4 [ rot rot ] dip ] dip [ dup pick3 div + pick3 + pick4 min ] times [ drop drop drop ] dip ]",
            // Form 1: Egglog `bv64_add_comm` + `bv64_min_comm` (`gain + (cur / div_m + cur)`, exact checked-i64 trap parity!)
            "def solve [ rot4 [ rot4 [ rot rot ] dip ] dip [ dup pick3 div swap + pick3 swap + pick4 swap min ] times [ drop drop drop ] dip ]",
        ),
    }
}

pub type CertifiedDevNobleBundle = Vec<(N2DevTask, Vec<CertifiedNobleVariant>)>;

/// Build and certify all `M = 3` algebraically equivalent Noble concatenative variants for every
/// DEV task (`24 × 3 = 72` Noble programs: `16 × 3 = 48` DEV-train + `8 × 3 = 24` DEV-val).
/// Every variant is fail-closed verified by:
/// (1) static stack-effect typechecker (`compile_noble_skill`),
/// (2) `128`-vector `compiler-lab` 64-bit boundary differential checksum parity vs `reference_rust_dsl`,
/// (3) live Egglog `EGraph` formal equivalence + fail-closed `noble-eq-trace/v1` certificate!
pub fn build_certified_dev_noble_m3_corpus(
    dev_tasks: &[N2DevTask],
    seed: u64,
) -> Result<(CertifiedDevNobleBundle, Value)> {
    let empty_noble_lib = BTreeMap::new();
    let mut bundle = Vec::with_capacity(dev_tasks.len());
    let mut total_variants = 0usize;
    let mut certified_variants = 0usize;
    let mut trace_steps_sum = 0usize;
    let mut non_trivial_rewrites = 0usize;

    for (idx, task) in dev_tasks.iter().enumerate() {
        let task_seed = seed.wrapping_add((idx as u64).wrapping_mul(0x517C_C1B7));
        let dsl_prog =
            compile_dsl_to_bytecode(&task.reference_rust_dsl, &task.param_names, &task.task_id)
                .map_err(|e| anyhow::anyhow!("compile DEV ref DSL {}: {e}", task.task_id))?;
        let dsl_sym = lift_dsl_to_sym_expr(&task.reference_rust_dsl, &task.param_names)
            .map_err(|e| anyhow::anyhow!("lift DEV ref DSL {}: {e}", task.task_id))?;
        let parsed = parse_prompt_problem(&task.prompt)
            .ok_or_else(|| anyhow::anyhow!("parse DEV prompt {}", task.task_id))?;
        let vecs = generate_compiler_lab_128_vectors(&task.param_names, task_seed);

        let (form0_src, form1_src) = dev_family_idiomatic_and_egglog_forms(task.family);
        let form2_raw = lower_rust_dsl_to_noble(&task.reference_rust_dsl, &task.param_names, "solve")
            .map_err(|e| anyhow::anyhow!("lower DEV ref DSL {}: {e}", task.task_id))?;

        let raw_variants: [(&str, String); 3] = [
            ("canonical_combinator", form0_src.to_string()),
            ("egglog_algebraic_rewrite", form1_src.to_string()),
            ("compiler_lowered_vstack", form2_raw),
        ];

        let mut canonical_sym: Option<SymExpr> = None;
        let mut seen_sources = BTreeSet::new();
        let mut certified = Vec::with_capacity(3);

        for (v_idx, (style, raw_src)) in raw_variants.into_iter().enumerate() {
            let (solve_first_src, completion_after_prefix) =
                format_noble_solve_first(&raw_src).map_err(|e| {
                    anyhow::anyhow!("format_noble_solve_first {} v{v_idx}: {e}", task.task_id)
                })?;
            if !seen_sources.insert(solve_first_src.clone()) {
                bail!(
                    "DEV task {} variant {v_idx} ({style}) was not syntactically distinct",
                    task.task_id
                );
            }
            let noble_prog = compile_noble_skill(
                &solve_first_src,
                &task.param_names,
                &format!("{}_v{v_idx}", task.task_id),
                &empty_noble_lib,
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "DEV task {} variant {v_idx} ({style}) failed static stack typecheck: {e}",
                    task.task_id
                )
            })?;

            // Verify public checks & target answer on Noble VM
            for (chk_args, chk_want) in &parsed.public_checks {
                let (got, _) = eval_noble_skill(&noble_prog, chk_args, &empty_noble_lib)
                    .map_err(|e| anyhow::anyhow!("DEV pub check eval {}: {e}", task.task_id))?;
                if got != *chk_want {
                    bail!(
                        "DEV task {} v{v_idx} public check mismatch: got {got}, want {chk_want}",
                        task.task_id
                    );
                }
            }
            let (got_target, _) =
                eval_noble_skill(&noble_prog, &parsed.target_args, &empty_noble_lib)
                    .map_err(|e| anyhow::anyhow!("DEV target eval {}: {e}", task.task_id))?;
            if got_target != task.expected_answer {
                bail!(
                    "DEV task {} v{v_idx} target mismatch: got {got_target}, want {}",
                    task.task_id,
                    task.expected_answer
                );
            }

            // 128-vector 64-bit boundary differential parity vs Rust-DSL reference
            let diff = differential_check_128(
                &vecs,
                task_seed,
                |v| eval_dsl_prog_full64(&dsl_prog, v),
                |v| eval_noble_skill(&noble_prog, v, &empty_noble_lib).map(|(x, _)| x),
            );
            if !diff.checksum_match {
                bail!(
                    "DEV task {} v{v_idx} ({style}) failed 128-vector parity: {:?}",
                    task.task_id,
                    diff.first_mismatch
                );
            }

            // Live Egglog formal proof + fail-closed `noble-eq-trace/v1` verification
            let noble_sym = lift_noble_to_sym_expr(&noble_prog, &empty_noble_lib)
                .map_err(|e| anyhow::anyhow!("lift DEV Noble {} v{v_idx}: {e}", task.task_id))?;
            let eq_dsl = prove_sym_expr_equivalence(&dsl_sym, &noble_sym);
            let dsl_trace_ok = eq_dsl.trace_verified;

            let (eq_canon_ok, canon_trace_ok, steps) = if let Some(ref c_sym) = canonical_sym {
                let eq_c = prove_sym_expr_equivalence(c_sym, &noble_sym);
                let tr_ok = eq_c.trace_verified;
                let st = eq_c.trace_steps;
                if st > 0 {
                    non_trivial_rewrites += 1;
                }
                (eq_c.proved, tr_ok, st)
            } else {
                canonical_sym = Some(noble_sym);
                (true, dsl_trace_ok, eq_dsl.trace_steps)
            };

            if !eq_dsl.proved || !dsl_trace_ok || !eq_canon_ok || !canon_trace_ok {
                bail!(
                    "DEV task {} v{v_idx} ({style}) failed Egglog / noble-eq-trace/v1 certification (dsl_eq={}, dsl_tr={}, canon_eq={}, canon_tr={})",
                    task.task_id,
                    eq_dsl.proved,
                    dsl_trace_ok,
                    eq_canon_ok,
                    canon_trace_ok
                );
            }

            total_variants += 1;
            certified_variants += 1;
            trace_steps_sum += steps;

            certified.push(CertifiedNobleVariant {
                variant_idx: v_idx,
                style_label: style.to_string(),
                noble_source: solve_first_src,
                completion_after_prefix,
                noble_program_sha256: noble_prog.program_sha256,
                code_tokens: noble_prog.code_tokens,
                static_typecheck_passed: true,
                diff_128_match: diff.checksum_match,
                egglog_proved_vs_canonical: eq_canon_ok,
                egglog_proved_vs_dsl: eq_dsl.proved,
                noble_eq_trace_verified: dsl_trace_ok && canon_trace_ok,
                noble_eq_trace_steps: steps,
            });
        }

        bundle.push((task.clone(), certified));
    }

    let summary = json!({
        "dev_tasks_total": dev_tasks.len(),
        "forms_per_dev_task_m": 3,
        "total_variants_generated": total_variants,
        "certified_variants_count": certified_variants,
        "all_variants_certified": total_variants == certified_variants && total_variants == dev_tasks.len() * 3,
        "non_trivial_egglog_rewrites_count": non_trivial_rewrites,
        "mean_noble_eq_trace_steps": trace_steps_sum as f64 / total_variants.max(1) as f64,
        "noble_eq_trace_schema": NOBLE_EQ_TRACE_SCHEMA,
        "noble_eq_catalog_revision": pinned_noble_eq_catalog_revision(),
    });
    Ok((bundle, summary))
}

// ---------------------------------------------------------------------------
// PART 3: Exact Paired Statistical Helpers (`McNemar` & Paired NLL Sign Test)
// ---------------------------------------------------------------------------

fn paired_mcnemar_json(arm_a: &str, a: &[bool], arm_b: &str, b: &[bool]) -> Result<Value> {
    if a.len() != b.len() {
        bail!("paired McNemar length mismatch: {} vs {}", a.len(), b.len());
    }
    let mut both_pass = 0usize;
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut both_fail = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        match (xa, xb) {
            (true, true) => both_pass += 1,
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (false, false) => both_fail += 1,
        }
    }
    let st_a_gt_b = paired_mcnemar_exact(a_only, b_only)?;
    let st_b_gt_a = paired_mcnemar_exact(b_only, a_only)?;
    Ok(json!({
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_tasks": a.len(),
        "a_passed": both_pass + a_only,
        "b_passed": both_pass + b_only,
        "both_pass": both_pass,
        "a_only_pass": a_only,
        "b_only_pass": b_only,
        "both_fail": both_fail,
        "net_a_minus_b": (a_only as isize) - (b_only as isize),
        "p_one_sided_a_gt_b": st_a_gt_b.p_one_sided,
        "p_one_sided_b_gt_a": st_b_gt_a.p_one_sided,
        "p_two_sided": st_a_gt_b.p_two_sided,
    }))
}

fn paired_nll_with_sign_test_json(arm_a: &str, a: &[f64], arm_b: &str, b: &[f64]) -> Result<Value> {
    if a.len() != b.len() {
        bail!("paired NLL length mismatch: {} vs {}", a.len(), b.len());
    }
    let cmp = compare_paired_nll(arm_a, a, arm_b, b);
    let mut b_lower = 0usize;
    let mut a_lower = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        if xb + 1e-12 < xa {
            b_lower += 1;
        } else if xa + 1e-12 < xb {
            a_lower += 1;
        }
    }
    let sign = paired_mcnemar_exact(b_lower, a_lower)?;
    Ok(json!({
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_tasks": cmp.n_tasks,
        "mean_nll_a": cmp.mean_nll_a,
        "mean_nll_b": cmp.mean_nll_b,
        "mean_delta_b_minus_a": cmp.mean_nll_delta,
        "paired_t_stat": cmp.t_stat,
        "n_tasks_b_lower_nll": b_lower,
        "n_tasks_a_lower_nll": a_lower,
        "sign_test_p_one_sided_b_lt_a": sign.p_one_sided,
        "sign_test_p_two_sided": sign.p_two_sided,
    }))
}

fn format_rwkv7_noble_chat(user_msg: &str, asst_prefix: &str) -> String {
    format!("User: {user_msg}\n\nAssistant: <think>\n</think>{asst_prefix}")
}

fn split_legacy_chat_prompt(raw: &str) -> (String, String) {
    let body = raw.strip_prefix("User: ").unwrap_or(raw);
    if let Some((u, rest)) = body.split_once("\n\nAssistant: <think>\n</think>") {
        (u.trim().to_string(), rest.to_string())
    } else if let Some((u, rest)) = body.split_once("\n\nAssistant:") {
        (u.trim().to_string(), rest.trim_start().to_string())
    } else {
        (body.trim().to_string(), String::new())
    }
}

// ---------------------------------------------------------------------------
// PART 4: Live CUDA Exact Cached-`h_post` Sleep Consolidation (`24L -> 26L`,
// `0.0` Birth Drift, `12/12` Retention) & 4-Arm Evaluation Engine
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct N2CapturedTokenSample {
    x_in: Vec<f32>,
    norm_top: Vec<f32>,
    h_post: Vec<f32>,
    logits: Vec<f32>,
    target_tok: u32,
}

#[cfg(feature = "cuda")]
struct N2InactiveLogitCache {
    max_base: f64,
    sum_exp_inactive: f64,
}

#[cfg(feature = "cuda")]
fn n2_precompute_inactive_cache(
    samples: &[N2CapturedTokenSample],
    active_set: &BTreeSet<u32>,
) -> Vec<N2InactiveLogitCache> {
    samples
        .iter()
        .map(|s| {
            let max_base = s
                .logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum_exp_inactive = 0.0_f64;
            for (tok_idx, &l) in s.logits.iter().enumerate() {
                if !active_set.contains(&(tok_idx as u32)) {
                    sum_exp_inactive += ((l as f64) - max_base).exp();
                }
            }
            N2InactiveLogitCache {
                max_base,
                sum_exp_inactive,
            }
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn n2_eval_exact_bf16_lm_head_nll(
    samples: &[N2CapturedTokenSample],
    inactive_cache: &[N2InactiveLogitCache],
    active_toks: &[u32],
    active_idx_by_tok: &BTreeMap<u32, usize>,
    delta_bf16_rows: &[Vec<f32>],
) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let c = delta_bf16_rows.first().map(|r| r.len()).unwrap_or(0);
    let mut nll_sum = 0.0_f64;
    let mut new_active_logits = vec![0.0_f64; active_toks.len()];

    for (s, ic) in samples.iter().zip(inactive_cache.iter()) {
        let mut m = ic.max_base;
        for (vi, (&tok, d_row)) in active_toks.iter().zip(delta_bf16_rows.iter()).enumerate() {
            let dot: f64 = d_row
                .iter()
                .zip(s.h_post.iter())
                .take(c)
                .map(|(&dr, &hp)| (dr as f64) * (hp as f64))
                .sum();
            let nl = (s.logits[tok as usize] as f64) + dot;
            new_active_logits[vi] = nl;
            if nl > m {
                m = nl;
            }
        }
        let mut sum_exp = ic.sum_exp_inactive * (ic.max_base - m).exp();
        for &nl in &new_active_logits {
            sum_exp += (nl - m).exp();
        }
        let log_z = m + sum_exp.ln();
        let target_l = if let Some(&vi) = active_idx_by_tok.get(&s.target_tok) {
            new_active_logits[vi]
        } else {
            s.logits[s.target_tok as usize] as f64
        };
        nll_sum += log_z - target_l;
    }
    nll_sum / (samples.len() as f64)
}

#[cfg(feature = "cuda")]
fn n2_apply_bf16_delta_to_cached_samples(
    samples: &mut [N2CapturedTokenSample],
    active_toks: &[u32],
    delta_bf16_rows: &[Vec<f32>],
) {
    let c = delta_bf16_rows.first().map(|r| r.len()).unwrap_or(0);
    for s in samples.iter_mut() {
        for (&tok, d_row) in active_toks.iter().zip(delta_bf16_rows.iter()) {
            let dot: f64 = d_row
                .iter()
                .zip(s.h_post.iter())
                .take(c)
                .map(|(&dr, &hp)| (dr as f64) * (hp as f64))
                .sum();
            s.logits[tok as usize] = ((s.logits[tok as usize] as f64) + dot) as f32;
        }
    }
}

#[cfg(feature = "cuda")]
fn n2_fit_router_gate(pos: &[Vec<f32>], neg: &[Vec<f32>]) -> (Vec<f32>, f32, f64, f64) {
    let c = pos.first().map(|v| v.len()).unwrap_or(0);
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
    let mut w = vec![0.0_f64; c];
    let mut n2 = 0.0_f64;
    for j in 0..c {
        w[j] = mu_p[j] - mu_n[j];
        n2 += w[j] * w[j];
    }
    let norm = n2.sqrt().max(1e-6);
    for wi in &mut w {
        *wi /= norm;
    }
    let dot_v = |v: &[f32], wv: &[f64]| -> f64 {
        v.iter().zip(wv.iter()).map(|(&a, &b)| (a as f64) * b).sum()
    };
    let mean_p = pos.iter().map(|v| dot_v(v, &w)).sum::<f64>() / np;
    let mean_n = neg.iter().map(|v| dot_v(v, &w)).sum::<f64>() / nn;
    let sep = (mean_p - mean_n).abs().max(0.25);
    let gain = (6.0 / sep).clamp(1.0, 24.0);
    let mid = 0.5 * (mean_p + mean_n);
    let w_f32: Vec<f32> = w.iter().map(|&v| (v * gain) as f32).collect();
    let bias_f32 = (-mid * gain) as f32;
    let sig = |z: f64| 1.0 / (1.0 + (-z).exp());
    let gp = pos
        .iter()
        .map(|v| sig(dot_v(v, &w) * gain + (bias_f32 as f64)))
        .sum::<f64>()
        / np;
    let gn = neg
        .iter()
        .map(|v| sig(dot_v(v, &w) * gain + (bias_f32 as f64)))
        .sum::<f64>()
        / nn;
    (w_f32, bias_f32, gp, gn)
}

#[cfg(feature = "cuda")]
fn n2_orthonormal_subspace_basis(vecs: &[Vec<f64>], dim: usize, max_rank: usize) -> Vec<Vec<f64>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for raw in vecs {
        if basis.len() >= max_rank || raw.len() != dim {
            break;
        }
        let mut v = raw.clone();
        for b in &basis {
            let dot: f64 = v.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            for j in 0..dim {
                v[j] -= dot * b[j];
            }
        }
        let n = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if n > 1e-6 {
            for x in &mut v {
                *x /= n;
            }
            basis.push(v);
        }
    }
    basis
}

#[cfg(feature = "cuda")]
fn n2_project_orthogonal(v: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = v.to_vec();
    for b in basis {
        let dot: f64 = out.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
        for j in 0..out.len() {
            out[j] -= dot * b[j];
        }
    }
    out
}

#[cfg(feature = "cuda")]
fn n2_softmax_top_k_probs(logits: &[f32], target_tok: u32, top_k: usize) -> (Vec<(u32, f64)>, f64) {
    let max_l = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut sum_exp = 0.0_f64;
    for &l in logits {
        sum_exp += ((l as f64) - max_l).exp();
    }
    let inv = 1.0 / sum_exp.max(1e-30);
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_k + 1);
    for (idx, &l) in logits.iter().enumerate() {
        if top.len() < top_k {
            top.push((idx as u32, l));
            if top.len() == top_k {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
        } else if l > top[top_k - 1].1 {
            top[top_k - 1] = (idx as u32, l);
            let mut k = top_k - 1;
            while k > 0 && top[k].1 > top[k - 1].1 {
                top.swap(k, k - 1);
                k -= 1;
            }
        }
    }
    let pt = (((logits[target_tok as usize] as f64) - max_l).exp()) * inv;
    let probs: Vec<(u32, f64)> = top
        .into_iter()
        .map(|(t, l)| (t, (((l as f64) - max_l).exp()) * inv))
        .collect();
    (probs, pt)
}

#[cfg(feature = "cuda")]
fn n2_layernorm_pullback(x: &[f32], w: &[f32], eps: f32, grad_h: &[f64]) -> Vec<f64> {
    let c = x.len();
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / (c.max(1) as f64);
    let var = x
        .iter()
        .map(|&v| {
            let d = (v as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (c.max(1) as f64);
    let inv_std = 1.0 / (var + (eps as f64)).sqrt();
    let mut g_hat = vec![0.0_f64; c];
    let mut x_hat = vec![0.0_f64; c];
    let mut sum_gh = 0.0_f64;
    let mut sum_gh_xh = 0.0_f64;
    for j in 0..c {
        x_hat[j] = ((x[j] as f64) - mean) * inv_std;
        g_hat[j] = grad_h[j] * (w[j] as f64);
        sum_gh += g_hat[j];
        sum_gh_xh += g_hat[j] * x_hat[j];
    }
    let inv_c = 1.0 / (c.max(1) as f64);
    let mut dx = vec![0.0_f64; c];
    for j in 0..c {
        dx[j] = inv_std * (g_hat[j] - inv_c * sum_gh - inv_c * x_hat[j] * sum_gh_xh);
    }
    dx
}

#[cfg(feature = "cuda")]
fn n2_cholesky_solve_multi(a_mat: &[f64], n: usize, rhs_cols: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a_mat[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 1e-12 {
                    s = 1e-12;
                }
                l[i * n + j] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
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

#[cfg(feature = "cuda")]
fn n2_capture_token_samples(
    solver: &mut Rwkv7GpuSolver,
    pairs: &[(String, String)],
) -> Result<Vec<N2CapturedTokenSample>> {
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
            out.push(N2CapturedTokenSample {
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
fn n2_eval_dev_val_and_ret_live(
    solver: &mut Rwkv7GpuSolver,
    dev_val_pairs: &[(String, String)],
    dev_ret: &[RetentionProbe],
    check_ret_accuracy: bool,
) -> Result<(f64, f64, usize)> {
    let mut val_sum = 0.0_f64;
    let mut val_toks = 0usize;
    for (p, target) in dev_val_pairs {
        let (ns, nt) = solver.teacher_forced_nll(p, target)?;
        val_sum += ns;
        val_toks += nt;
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
        val_sum / (val_toks.max(1) as f64),
        ret_sum / (ret_toks.max(1) as f64),
        ret_pass,
    ))
}

#[cfg(feature = "cuda")]
fn n2_eval_dev_ret_pass_only(solver: &mut Rwkv7GpuSolver, dev_ret: &[RetentionProbe]) -> Result<usize> {
    let mut pass = 0usize;
    for r in dev_ret {
        let out = solver.solve(&r.prompt)?;
        if out.parsed_answer == Some(r.expected_answer) {
            pass += 1;
        }
    }
    Ok(pass)
}

#[cfg(feature = "cuda")]
fn n2_eval_general_retention_12(
    solver: &mut Rwkv7GpuSolver,
    eval_ret: &[RetentionProbe],
    base_pass_vec: Option<&[bool]>,
) -> Result<(usize, usize, f64, usize, Vec<bool>)> {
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
    let regressions = if let Some(base) = base_pass_vec {
        base.iter()
            .zip(pass_vec.iter())
            .filter(|&(&b, &c)| b && !c)
            .count()
    } else {
        0
    };
    Ok((
        pass,
        eval_ret.len(),
        nll_sum / (nll_toks.max(1) as f64),
        regressions,
        pass_vec,
    ))
}

/// Exact cached-`h_post` `24L -> 26L` Noble sleep consolidation:
/// 1. Fits sparse channel-mix expert router + DEV-prototype `key_bf16` + retention-nullspace
///    orthogonal `val_bf16` on grown layer 25 (`optimizer_updates += 0..1`).
/// 2. Captures frozen-layer `h_post` ONCE, then runs `lm_head_rounds` nullspace-orthogonal
///    Woodbury/Cholesky `lm_head` updates with exact BF16 cached-`h_post` NLL evaluation (`0` GPU
///    forward passes per `eta` trial!) + live greedy DEV retention verification (`0` regressions!),
///    then cross-verifies final DEV-val NLL on live GPU (`lm_head_cache_vs_live_gpu_nll_diff`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn n2_consolidate_noble_cached_hpost(
    solver: &mut Rwkv7GpuSolver,
    expert_layer_idx: usize,
    expert_idx: usize,
    expert_hidden_dim: usize,
    lm_head_rounds: usize,
    dev_train_pairs: &[(String, String)],
    dev_val_pairs: &[(String, String)],
    dev_ret: &[RetentionProbe],
    modified_lm_head_backups: &mut BTreeMap<u32, Vec<f32>>,
) -> Result<(usize, Value)> {
    let t0 = Instant::now();
    solver.set_init_state(None)?;

    let (base_val_nll, base_ret_nll, base_ret_pass) =
        n2_eval_dev_val_and_ret_live(solver, dev_val_pairs, dev_ret, true)?;

    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let fn_w = solver.model().final_norm_weights().0.to_vec();

    let ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let synth_samples = n2_capture_token_samples(solver, dev_train_pairs)?;
    let ret_samples = n2_capture_token_samples(solver, &ret_pairs)?;
    if synth_samples.is_empty() {
        bail!("zero DEV Noble token samples captured for sleep consolidation");
    }

    // Step 1: Grown sparse channel-mix expert update
    let pos_norms: Vec<Vec<f32>> = synth_samples.iter().map(|s| s.norm_top.clone()).collect();
    let neg_norms: Vec<Vec<f32>> = ret_samples.iter().map(|s| s.norm_top.clone()).collect();
    let (router_w, router_bias, mean_gate_pos, mean_gate_neg) =
        n2_fit_router_gate(&pos_norms, &neg_norms);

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

    let ret_phis: Vec<Vec<f64>> = ret_samples
        .iter()
        .map(|s| compute_expert_phi(&s.norm_top).1)
        .collect();
    let u_ret_phi = n2_orthonormal_subspace_basis(&ret_phis, d_exp, 32);

    let mut needed_toks: BTreeSet<u32> = BTreeSet::new();
    let mut sample_top_probs: Vec<(Vec<(u32, f64)>, f64)> =
        Vec::with_capacity(synth_samples.len());
    for s in &synth_samples {
        let (tp, pt) = n2_softmax_top_k_probs(&s.logits, s.target_tok, 64);
        needed_toks.insert(s.target_tok);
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
        let (gate, phi_raw) = compute_expert_phi(&s.norm_top);
        let phi_orth = n2_project_orthogonal(&phi_raw, &u_ret_phi);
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
        let d_x = n2_layernorm_pullback(&s.x_in, &fn_w, eps, &grad_h);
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
    let v_exp_rows = n2_cholesky_solve_multi(&a_phi, d_exp, &rhs_cols)?;
    let v_exp_orth: Vec<Vec<f64>> = v_exp_rows
        .iter()
        .map(|row| n2_project_orthogonal(row, &u_ret_phi))
        .collect();

    let mut optimizer_updates = 0usize;
    let mut alpha_cands: Vec<(f64, f64, f64, Vec<u16>)> = Vec::new();
    let mut expert_search_log = Vec::new();
    for &alpha in &[0.10_f64, 0.35, 0.75, 1.50, 2.50] {
        let mut cand_val_bf16 = vec![0u16; c * d_exp];
        for ch in 0..c {
            for k in 0..d_exp {
                cand_val_bf16[ch * d_exp + k] =
                    f32_to_bf16_rne((alpha * v_exp_orth[ch][k]) as f32);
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
            .map_err(|e| anyhow::anyhow!("update expert trial: {e}"))?;
        let (val_nll, ret_nll, _) =
            n2_eval_dev_val_and_ret_live(solver, dev_val_pairs, dev_ret, false)?;
        let ret_delta = ret_nll - base_ret_nll;
        expert_search_log.push(json!({
            "alpha_exp": alpha,
            "dev_val_nll": val_nll,
            "dev_val_delta": val_nll - base_val_nll,
            "dev_ret_nll_delta": ret_delta,
        }));
        if ret_delta <= 0.05 && val_nll < base_val_nll - 1e-5 {
            alpha_cands.push((val_nll, alpha, ret_delta, cand_val_bf16));
        }
    }
    alpha_cands.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_alpha_exp = 0.0_f64;
    let mut best_val_after_exp = base_val_nll;
    let mut winning_val_bf16 = vec![0u16; c * d_exp];
    for (val_nll, alpha, _, cand_bf16) in alpha_cands {
        solver
            .model_mut()
            .update_channel_mix_expert(
                expert_layer_idx,
                expert_idx,
                &router_w,
                router_bias,
                Some(&key_bf16),
                &cand_bf16,
            )
            .map_err(|e| anyhow::anyhow!("verify expert winner: {e}"))?;
        let ret_pass = n2_eval_dev_ret_pass_only(solver, dev_ret)?;
        if ret_pass >= base_ret_pass {
            best_alpha_exp = alpha;
            best_val_after_exp = val_nll;
            winning_val_bf16 = cand_bf16;
            break;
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
            &winning_val_bf16,
        )
        .map_err(|e| anyhow::anyhow!("commit winning expert: {e}"))?;
    let expert_val_frob = solver
        .model()
        .expert_val_frobenius_norm(expert_layer_idx, expert_idx)
        .map_err(|e| anyhow::anyhow!("expert frob: {e}"))?;
    if best_alpha_exp > 0.0 {
        optimizer_updates += 1;
    }

    // Step 2: Exact Cached-`h_post` Nullspace-Orthogonal Woodbury/Cholesky `lm_head` Updates!
    // Layers 0..26 & final_norm remain frozen during `lm_head` updates, so `h_post` is
    // bit-for-bit invariant across all rounds & `eta` trials!
    let mut post_synth = n2_capture_token_samples(solver, dev_train_pairs)?;
    let mut post_ret = n2_capture_token_samples(solver, &ret_pairs)?;
    let mut post_val = n2_capture_token_samples(solver, dev_val_pairs)?;

    let ret_h_f64: Vec<Vec<f64>> = post_ret
        .iter()
        .map(|s| s.h_post.iter().map(|&v| v as f64).collect())
        .collect();
    let u_ret_h = n2_orthonormal_subspace_basis(&ret_h_f64, c, 48);

    let n_tok = post_synth.len();
    let h_tilde: Vec<Vec<f64>> = post_synth
        .iter()
        .map(|s| {
            let hf: Vec<f64> = s.h_post.iter().map(|&v| v as f64).collect();
            n2_project_orthogonal(&hf, &u_ret_h)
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
    let lam_lm = mean_diag.max(1.0) * 1.5 * ((n_tok as f64) / 500.0).max(1.0);
    for i in 0..n_tok {
        gram[i * n_tok + i] += lam_lm;
    }

    let mut lm_head_total_frob = 0.0_f64;
    let mut lm_head_rounds_log = Vec::new();
    let mut cur_val_nll = best_val_after_exp;

    for round in 0..lm_head_rounds {
        let mut active_set: BTreeSet<u32> = BTreeSet::new();
        let mut probs_per_sample = Vec::with_capacity(n_tok);
        for s in &post_synth {
            let (tp, _) = n2_softmax_top_k_probs(&s.logits, s.target_tok, 8);
            active_set.insert(s.target_tok);
            for &(tok, _) in tp.iter().take(4) {
                active_set.insert(tok);
            }
            probs_per_sample.push(tp);
        }
        let active_toks: Vec<u32> = active_set.iter().copied().collect();
        let tok_to_idx: BTreeMap<u32, usize> = active_toks
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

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

        let x_cols = n2_cholesky_solve_multi(&gram, n_tok, &g_cols)?;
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
            let row_orth = n2_project_orthogonal(&row, &u_ret_h);
            unit_deltas.push((tok, row_orth.into_iter().map(|v| v as f32).collect()));
        }

        let mut saved_rows: Vec<(u32, Vec<f32>)> = Vec::with_capacity(active_toks.len());
        for &tok in &active_toks {
            let cur_row = solver
                .model()
                .lm_head_row_f32(tok)
                .map_err(|e| anyhow::anyhow!("backup lm_head row {tok}: {e}"))?;
            modified_lm_head_backups
                .entry(tok)
                .or_insert_with(|| cur_row.clone());
            saved_rows.push((tok, cur_row));
        }

        let val_inactive = n2_precompute_inactive_cache(&post_val, &active_set);
        let ret_inactive = n2_precompute_inactive_cache(&post_ret, &active_set);

        let compute_bf16_delta_rows = |eta: f64| -> Vec<Vec<f32>> {
            saved_rows
                .iter()
                .zip(unit_deltas.iter())
                .map(|((_, orig), (_, d))| {
                    orig.iter()
                        .zip(d.iter())
                        .map(|(&o, &dv)| {
                            let new_bf16 =
                                bf16_to_f32_scalar(f32_to_bf16_rne(o + dv * (eta as f32)));
                            new_bf16 - o
                        })
                        .collect()
                })
                .collect()
        };

        let mut eta_cands: Vec<(f64, f64, f64, Vec<Vec<f32>>)> = Vec::new();
        for &eta in &[0.25_f64, 0.60, 1.15, 2.00, 3.25] {
            let d_rows = compute_bf16_delta_rows(eta);
            let val_nll = n2_eval_exact_bf16_lm_head_nll(
                &post_val,
                &val_inactive,
                &active_toks,
                &tok_to_idx,
                &d_rows,
            );
            let ret_nll = n2_eval_exact_bf16_lm_head_nll(
                &post_ret,
                &ret_inactive,
                &active_toks,
                &tok_to_idx,
                &d_rows,
            );
            let ret_delta = ret_nll - base_ret_nll;
            if ret_delta <= 0.05 && val_nll < cur_val_nll - 1e-5 {
                eta_cands.push((val_nll, eta, ret_delta, d_rows));
            }
        }
        eta_cands.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut committed = None;
        for (val_nll, eta, ret_delta, d_rows) in eta_cands {
            let scaled: Vec<(u32, Vec<f32>)> = unit_deltas
                .iter()
                .map(|(tok, d)| (*tok, d.iter().map(|&v| v * (eta as f32)).collect()))
                .collect();
            let frob = solver
                .model_mut()
                .apply_lm_head_rows_delta_bf16(&scaled)
                .map_err(|e| anyhow::anyhow!("commit lm_head delta: {e}"))?;
            let ret_pass = n2_eval_dev_ret_pass_only(solver, dev_ret)?;
            if ret_pass >= base_ret_pass {
                committed = Some((val_nll, eta, ret_delta, ret_pass, frob, d_rows));
                break;
            }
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
                .map_err(|e| anyhow::anyhow!("rollback lm_head rows: {e}"))?;
        }

        if let Some((val_nll, eta, ret_delta, ret_pass, frob, d_rows)) = committed {
            lm_head_total_frob = (lm_head_total_frob * lm_head_total_frob + frob * frob).sqrt();
            optimizer_updates += 1;
            cur_val_nll = val_nll;
            n2_apply_bf16_delta_to_cached_samples(&mut post_synth, &active_toks, &d_rows);
            n2_apply_bf16_delta_to_cached_samples(&mut post_ret, &active_toks, &d_rows);
            n2_apply_bf16_delta_to_cached_samples(&mut post_val, &active_toks, &d_rows);
            lm_head_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "retention_nullspace_rank": u_ret_h.len(),
                "selected_eta": eta,
                "cached_dev_val_nll": val_nll,
                "dev_val_delta_vs_base": val_nll - base_val_nll,
                "dev_ret_nll_delta": ret_delta,
                "dev_ret_pass": ret_pass,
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

    // Cross-verify exact cached-`h_post` DEV-val NLL against live GPU forward pass!
    let (live_val_nll, live_ret_nll, live_ret_pass) =
        n2_eval_dev_val_and_ret_live(solver, dev_val_pairs, dev_ret, true)?;
    let cache_vs_live_diff = (cur_val_nll - live_val_nll).abs();

    let diag = json!({
        "dev_train_pairs": dev_train_pairs.len(),
        "dev_val_pairs": dev_val_pairs.len(),
        "dev_train_captured_tokens": synth_samples.len(),
        "dev_ret_captured_tokens": ret_samples.len(),
        "base_dev_val_nll": base_val_nll,
        "base_dev_ret_nll": base_ret_nll,
        "base_dev_ret_pass": base_ret_pass,
        "final_cached_dev_val_nll": cur_val_nll,
        "final_live_gpu_dev_val_nll": live_val_nll,
        "lm_head_cache_vs_live_gpu_nll_diff": cache_vs_live_diff,
        "final_dev_val_nll_delta": live_val_nll - base_val_nll,
        "final_live_dev_ret_nll": live_ret_nll,
        "final_live_dev_ret_pass": live_ret_pass,
        "expert_router_mean_gate_dev_synth": mean_gate_pos,
        "expert_router_mean_gate_dev_ret": mean_gate_neg,
        "expert_retention_nullspace_rank": u_ret_phi.len(),
        "expert_selected_alpha": best_alpha_exp,
        "expert_val_frobenius_norm": expert_val_frob,
        "expert_alpha_search": expert_search_log,
        "lm_head_total_bf16_frobenius_norm": lm_head_total_frob,
        "lm_head_rounds": lm_head_rounds_log,
        "optimizer_updates": optimizer_updates,
        "consolidation_wall_sec": t0.elapsed().as_secs_f64(),
    });
    Ok((optimizer_updates, diag))
}

#[cfg(feature = "cuda")]
struct DirectNobleArmResult {
    arm_id: String,
    optimizer_updates: usize,
    // Track 1 (`N = 36`)
    t1_passed: Vec<bool>,
    t1_static_ok: Vec<bool>,
    t1_stage1_passed: usize,
    t1_stage2_passed: usize,
    t1_adv_passed: usize,
    t1_cpu_hits: usize,
    t1_skills_crystallized: usize,
    t1_static_rejections: usize,
    t1_runtime_rejections: usize,
    t1_llm_calls: usize,
    t1_llm_tokens: usize,
    t1_wall_sec: f64,
    // Track 2 (`N = 24`)
    t2_target_passed: Vec<bool>,
    t2_diff128_passed: Vec<bool>,
    t2_static_ok: Vec<bool>,
    t2_static_rejections: usize,
    t2_llm_calls: usize,
    t2_llm_tokens: usize,
    t2_wall_sec: f64,
    // Held-out Noble NLL (`N = 60` = 36 T1 + 24 T2)
    t1_ref_nll: Vec<f64>,
    t2_ref_nll: Vec<f64>,
    nll_wall_sec: f64,
    // General `12/12` retention
    ret_pass: usize,
    ret_total: usize,
    ret_nll: f64,
    ret_regressions: usize,
    ret_pass_vec: Vec<bool>,
    ret_wall_sec: f64,
}

#[cfg(feature = "cuda")]
impl DirectNobleArmResult {
    fn combined_pass(&self) -> Vec<bool> {
        let mut v = self.t1_passed.clone();
        v.extend_from_slice(&self.t2_diff128_passed);
        v
    }

    fn combined_static_ok(&self) -> Vec<bool> {
        let mut v = self.t1_static_ok.clone();
        v.extend_from_slice(&self.t2_static_ok);
        v
    }

    fn combined_nll(&self) -> Vec<f64> {
        let mut v = self.t1_ref_nll.clone();
        v.extend_from_slice(&self.t2_ref_nll);
        v
    }

    fn to_summary_json(&self) -> Value {
        let t1_p = self.t1_passed.iter().filter(|&&x| x).count();
        let t1_s = self.t1_static_ok.iter().filter(|&&x| x).count();
        let t2_t = self.t2_target_passed.iter().filter(|&&x| x).count();
        let t2_d = self.t2_diff128_passed.iter().filter(|&&x| x).count();
        let t2_s = self.t2_static_ok.iter().filter(|&&x| x).count();
        let comb_p = t1_p + t2_d;
        let comb_s = t1_s + t2_s;
        let n_tot = self.t1_passed.len() + self.t2_diff128_passed.len();
        let mean_t1_nll =
            self.t1_ref_nll.iter().sum::<f64>() / self.t1_ref_nll.len().max(1) as f64;
        let mean_t2_nll =
            self.t2_ref_nll.iter().sum::<f64>() / self.t2_ref_nll.len().max(1) as f64;
        let mean_comb_nll = (self.t1_ref_nll.iter().sum::<f64>()
            + self.t2_ref_nll.iter().sum::<f64>())
            / n_tot.max(1) as f64;

        json!({
            "arm_id": self.arm_id,
            "optimizer_updates": self.optimizer_updates,
            "track1": {
                "total": self.t1_passed.len(),
                "passed": t1_p,
                "pass_rate": t1_p as f64 / self.t1_passed.len().max(1) as f64,
                "stage1_passed": self.t1_stage1_passed,
                "stage2_passed": self.t1_stage2_passed,
                "adversarial_passed": self.t1_adv_passed,
                "static_typecheck_passed": t1_s,
                "static_typecheck_pass_rate": t1_s as f64 / self.t1_passed.len().max(1) as f64,
                "static_typecheck_rejections": self.t1_static_rejections,
                "static_typecheck_rejection_rate": 1.0 - (t1_s as f64 / self.t1_passed.len().max(1) as f64),
                "runtime_or_check_rejections": self.t1_runtime_rejections,
                "cpu_skill_hits": self.t1_cpu_hits,
                "skills_crystallized": self.t1_skills_crystallized,
                "llm_calls": self.t1_llm_calls,
                "llm_tokens": self.t1_llm_tokens,
                "mean_heldout_noble_nll": mean_t1_nll,
                "wall_sec": self.t1_wall_sec,
            },
            "track2": {
                "total": self.t2_diff128_passed.len(),
                "target_passed": t2_t,
                "target_pass_rate": t2_t as f64 / self.t2_diff128_passed.len().max(1) as f64,
                "diff_128_full_passed": t2_d,
                "diff_128_pass_rate": t2_d as f64 / self.t2_diff128_passed.len().max(1) as f64,
                "static_typecheck_passed": t2_s,
                "static_typecheck_pass_rate": t2_s as f64 / self.t2_diff128_passed.len().max(1) as f64,
                "static_typecheck_rejections": self.t2_static_rejections,
                "static_typecheck_rejection_rate": 1.0 - (t2_s as f64 / self.t2_diff128_passed.len().max(1) as f64),
                "llm_calls": self.t2_llm_calls,
                "llm_tokens": self.t2_llm_tokens,
                "mean_heldout_noble_nll": mean_t2_nll,
                "wall_sec": self.t2_wall_sec,
            },
            "combined_60": {
                "total": n_tot,
                "passed": comb_p,
                "pass_rate": comb_p as f64 / n_tot.max(1) as f64,
                "static_typecheck_passed": comb_s,
                "static_typecheck_pass_rate": comb_s as f64 / n_tot.max(1) as f64,
                "static_typecheck_rejection_rate": 1.0 - (comb_s as f64 / n_tot.max(1) as f64),
                "mean_heldout_noble_nll": mean_comb_nll,
            },
            "general_retention_12": {
                "passed": self.ret_pass,
                "total": self.ret_total,
                "mean_nll": self.ret_nll,
                "regressions_vs_frozen_24l": self.ret_regressions,
                "wall_sec": self.ret_wall_sec,
            },
            "heldout_nll_wall_sec": self.nll_wall_sec,
        })
    }
}

/// Evaluate DIRECT live `RWKV-7` Noble concatenative synthesis on Wave N1's held-out
/// `N = 36` Track-1 + `N = 24` Track-2 suites (`&str`-only prompts, `cross_arm_memoization = false`),
/// plus held-out Noble NLL (`N = 60`) and `12/12` general retention!
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_direct_noble_arm_live(
    arm_id: &str,
    solver: &mut Rwkv7GpuSolver,
    track1_tasks: &[LispEvalTask],
    track2_tasks: &[Track2ZeroChkTask],
    t2_refs: &[(Vec<Vec<i64>>, SkillBytecodeProgram)],
    eval_ret: &[RetentionProbe],
    base_ret_vec: Option<&[bool]>,
    cfg: &NobleSleepLowerConfig,
    optimizer_updates: usize,
) -> Result<DirectNobleArmResult> {
    let empty_noble_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();

    // --- Track 1 (`N = 36`, exact Wave N1 protocol, `&str`-only prompt) ---
    let t_t1 = Instant::now();
    let mut skill_cache: Vec<NobleProgram> = Vec::new();
    let mut t1_passed = Vec::with_capacity(track1_tasks.len());
    let mut t1_static_ok = Vec::with_capacity(track1_tasks.len());
    let mut t1_stage1_passed = 0usize;
    let mut t1_stage2_passed = 0usize;
    let mut t1_adv_passed = 0usize;
    let mut t1_cpu_hits = 0usize;
    let mut t1_static_rejs = 0usize;
    let mut t1_runtime_rejs = 0usize;
    let mut t1_llm_calls = 0usize;
    let mut t1_llm_tokens = 0usize;

    for task in track1_tasks {
        let prompt_str: &str = task.prompt.as_str();
        let Some(parsed) = parse_prompt_problem(prompt_str) else {
            t1_passed.push(false);
            t1_static_ok.push(false);
            continue;
        };

        // 1. Check crystallized session Noble skills against public checks (0 LLM calls!)
        let mut hit_ans: Option<i64> = None;
        for sk in &skill_cache {
            if sk.param_names.len() != parsed.param_names.len() {
                continue;
            }
            let checks_ok = parsed.public_checks.iter().all(|(a, want)| {
                eval_noble_skill(sk, a, &empty_noble_lib)
                    .map(|(v, _)| v == *want)
                    .unwrap_or(false)
            });
            if checks_ok
                && let Ok((ans, _)) =
                    eval_noble_skill(sk, &parsed.target_args, &empty_noble_lib)
            {
                hit_ans = Some(ans);
                t1_cpu_hits += 1;
                break;
            }
        }
        if let Some(ans) = hit_ans {
            let ok = ans == task.expected_answer;
            t1_passed.push(ok);
            t1_static_ok.push(true);
            if ok {
                match task.family.stage() {
                    LispTaskStage::Stage1Base => t1_stage1_passed += 1,
                    LispTaskStage::Stage2Composite => t1_stage2_passed += 1,
                    LispTaskStage::AdversarialProbe => t1_adv_passed += 1,
                }
            }
            continue;
        }

        // 2. Miss -> live RWKV-7 direct Noble synthesis (`&str`-only prompt)
        let mut last_err: Option<(String, String)> = None;
        let mut any_static_ok = false;
        let mut solved_ans: Option<i64> = None;

        for attempt in 0..cfg.max_candidates.max(1) {
            let repair = last_err.as_ref().map(|(c, e)| (c.as_str(), e.as_str()));
            let (u_msg, a_pref) = build_noble_synthesis_prompt(prompt_str, attempt, repair, &[]);
            let full_prompt = format_rwkv7_noble_chat(&u_msg, &a_pref);
            let (out, _) = solver.generate_raw_deterministic(
                &full_prompt,
                cfg.max_new_tokens,
                &N2_SYNTH_STOPS,
                None,
            )?;
            t1_llm_calls += 1;
            t1_llm_tokens += out.prompt_tokens + out.generated_tokens;
            let raw_noble = format!("{a_pref}{}", out.raw_completion);

            match compile_noble_skill(
                &raw_noble,
                &parsed.param_names,
                &format!("n2_sk_{}", skill_cache.len()),
                &empty_noble_lib,
            ) {
                Ok(prog) => {
                    any_static_ok = true;
                    let checks_ok = parsed.public_checks.iter().all(|(a, want)| {
                        eval_noble_skill(&prog, a, &empty_noble_lib)
                            .map(|(v, _)| v == *want)
                            .unwrap_or(false)
                    });
                    if checks_ok {
                        if let Ok((ans, _)) =
                            eval_noble_skill(&prog, &parsed.target_args, &empty_noble_lib)
                        {
                            solved_ans = Some(ans);
                            skill_cache.push(prog);
                            break;
                        }
                    } else {
                        t1_runtime_rejs += 1;
                        last_err = Some((raw_noble, "failed public checks".into()));
                    }
                }
                Err(e) => {
                    t1_static_rejs += 1;
                    last_err = Some((raw_noble, e.to_string()));
                }
            }
        }

        let ok = solved_ans == Some(task.expected_answer);
        t1_passed.push(ok);
        t1_static_ok.push(any_static_ok);
        if ok {
            match task.family.stage() {
                LispTaskStage::Stage1Base => t1_stage1_passed += 1,
                LispTaskStage::Stage2Composite => t1_stage2_passed += 1,
                LispTaskStage::AdversarialProbe => t1_adv_passed += 1,
            }
        }
    }
    let t1_wall_sec = t_t1.elapsed().as_secs_f64();

    // --- Track 2 (`N = 24`, zero public checks, `128`-vector boundary diff) ---
    let t_t2 = Instant::now();
    let mut t2_target_passed = Vec::with_capacity(track2_tasks.len());
    let mut t2_diff128_passed = Vec::with_capacity(track2_tasks.len());
    let mut t2_static_ok = Vec::with_capacity(track2_tasks.len());
    let mut t2_static_rejs = 0usize;
    let mut t2_llm_calls = 0usize;
    let mut t2_llm_tokens = 0usize;

    for (idx, task) in track2_tasks.iter().enumerate() {
        let prompt_str: &str = task.prompt.as_str();
        let Some(parsed) = parse_prompt_problem(prompt_str) else {
            t2_target_passed.push(false);
            t2_diff128_passed.push(false);
            t2_static_ok.push(false);
            continue;
        };
        let (u_msg, a_pref) = build_noble_synthesis_prompt(prompt_str, 0, None, &[]);
        let full_prompt = format_rwkv7_noble_chat(&u_msg, &a_pref);
        let (out, _) = solver.generate_raw_deterministic(
            &full_prompt,
            cfg.track2_max_new_tokens,
            &N2_SYNTH_STOPS,
            None,
        )?;
        t2_llm_calls += 1;
        t2_llm_tokens += out.prompt_tokens + out.generated_tokens;
        let raw_noble = format!("{a_pref}{}", out.raw_completion);

        let (ref_vecs, ref_prog) = &t2_refs[idx];
        match compile_noble_skill(
            &raw_noble,
            &parsed.param_names,
            &task.task_id,
            &empty_noble_lib,
        ) {
            Ok(prog) => {
                t2_static_ok.push(true);
                let ans = eval_noble_skill(&prog, &parsed.target_args, &empty_noble_lib)
                    .ok()
                    .map(|(v, _)| v);
                let diff_ok = differential_check_128(
                    ref_vecs,
                    cfg.seed.wrapping_add(idx as u64),
                    |v| eval_noble_skill(&prog, v, &empty_noble_lib).map(|(x, _)| x),
                    |v| eval_dsl_prog_full64(ref_prog, v),
                )
                .checksum_match;
                t2_target_passed.push(ans == Some(task.expected_answer));
                t2_diff128_passed.push(diff_ok);
            }
            Err(_) => {
                t2_static_rejs += 1;
                t2_static_ok.push(false);
                t2_target_passed.push(false);
                t2_diff128_passed.push(false);
            }
        }
    }
    let t2_wall_sec = t_t2.elapsed().as_secs_f64();

    // --- Held-Out Noble NLL (`N = 60` outer-scorer ONLY, strictly after generation!) ---
    let t_nll = Instant::now();
    let mut t1_ref_nll = Vec::with_capacity(track1_tasks.len());
    for task in track1_tasks {
        let trip = reference_triplet_for_track1(task.family);
        let (_, completion) = format_noble_solve_first(&trip.noble_concat)
            .map_err(|e| anyhow::anyhow!("format ref Track-1 Noble {}: {e}", task.task_id))?;
        let (u_msg, a_pref) = build_noble_synthesis_prompt(&task.prompt, 0, None, &[]);
        let full_prompt = format_rwkv7_noble_chat(&u_msg, &a_pref);
        let (ns, nt) = solver.teacher_forced_nll(&full_prompt, &completion)?;
        t1_ref_nll.push(ns / (nt.max(1) as f64));
    }
    let mut t2_ref_nll = Vec::with_capacity(track2_tasks.len());
    for task in track2_tasks {
        let trip = reference_triplet_for_track2(task.family);
        let (_, completion) = format_noble_solve_first(&trip.noble_concat)
            .map_err(|e| anyhow::anyhow!("format ref Track-2 Noble {}: {e}", task.task_id))?;
        let (u_msg, a_pref) = build_noble_synthesis_prompt(&task.prompt, 0, None, &[]);
        let full_prompt = format_rwkv7_noble_chat(&u_msg, &a_pref);
        let (ns, nt) = solver.teacher_forced_nll(&full_prompt, &completion)?;
        t2_ref_nll.push(ns / (nt.max(1) as f64));
    }
    let nll_wall_sec = t_nll.elapsed().as_secs_f64();

    // --- `12/12` General Retention Probes ---
    let t_ret = Instant::now();
    let (ret_pass, ret_total, ret_nll, ret_regressions, ret_pass_vec) =
        n2_eval_general_retention_12(solver, eval_ret, base_ret_vec)?;
    let ret_wall_sec = t_ret.elapsed().as_secs_f64();

    Ok(DirectNobleArmResult {
        arm_id: arm_id.to_string(),
        optimizer_updates,
        t1_passed,
        t1_static_ok,
        t1_stage1_passed,
        t1_stage2_passed,
        t1_adv_passed,
        t1_cpu_hits,
        t1_skills_crystallized: skill_cache.len(),
        t1_static_rejections: t1_static_rejs,
        t1_runtime_rejections: t1_runtime_rejs,
        t1_llm_calls,
        t1_llm_tokens,
        t1_wall_sec,
        t2_target_passed,
        t2_diff128_passed,
        t2_static_ok,
        t2_static_rejections: t2_static_rejs,
        t2_llm_calls,
        t2_llm_tokens,
        t2_wall_sec,
        t1_ref_nll,
        t2_ref_nll,
        nll_wall_sec,
        ret_pass,
        ret_total,
        ret_nll,
        ret_regressions,
        ret_pass_vec,
        ret_wall_sec,
    })
}

#[cfg(feature = "cuda")]
struct LoweredNobleArmResult {
    arm_id: String,
    // Track 1 (`N = 36`)
    t1_passed: Vec<bool>,
    t1_static_ok: Vec<bool>,
    t1_stage1_passed: usize,
    t1_stage2_passed: usize,
    t1_adv_passed: usize,
    t1_cpu_hits: usize,
    t1_skills_crystallized: usize,
    t1_rust_compiled: usize,
    t1_lowered_static_ok: usize,
    t1_lowered_diff128_ok: usize,
    t1_lowered_egglog_ok: usize,
    t1_lowered_trace_ok: usize,
    t1_lowered_fully_certified: usize,
    t1_lower_failures: usize,
    t1_llm_calls: usize,
    t1_llm_tokens: usize,
    t1_wall_sec: f64,
    // Track 2 (`N = 24`)
    t2_target_passed: Vec<bool>,
    t2_diff128_passed: Vec<bool>,
    t2_static_ok: Vec<bool>,
    t2_rust_compiled: usize,
    t2_lowered_static_ok: usize,
    t2_lowered_diff128_ok: usize,
    t2_lowered_egglog_ok: usize,
    t2_lowered_trace_ok: usize,
    t2_lowered_fully_certified: usize,
    t2_lower_failures: usize,
    t2_llm_calls: usize,
    t2_llm_tokens: usize,
    t2_wall_sec: f64,
}

#[cfg(feature = "cuda")]
impl LoweredNobleArmResult {
    fn combined_pass(&self) -> Vec<bool> {
        let mut v = self.t1_passed.clone();
        v.extend_from_slice(&self.t2_diff128_passed);
        v
    }

    fn combined_static_ok(&self) -> Vec<bool> {
        let mut v = self.t1_static_ok.clone();
        v.extend_from_slice(&self.t2_static_ok);
        v
    }

    fn to_summary_json(&self) -> Value {
        let t1_p = self.t1_passed.iter().filter(|&&x| x).count();
        let t1_s = self.t1_static_ok.iter().filter(|&&x| x).count();
        let t2_t = self.t2_target_passed.iter().filter(|&&x| x).count();
        let t2_d = self.t2_diff128_passed.iter().filter(|&&x| x).count();
        let t2_s = self.t2_static_ok.iter().filter(|&&x| x).count();
        let comb_p = t1_p + t2_d;
        let comb_s = t1_s + t2_s;
        let n_tot = self.t1_passed.len() + self.t2_diff128_passed.len();
        let cert_denom_t1 = self.t1_rust_compiled.max(1) as f64;
        let cert_denom_t2 = self.t2_rust_compiled.max(1) as f64;

        json!({
            "arm_id": self.arm_id,
            "optimizer_updates": 0,
            "track1": {
                "total": self.t1_passed.len(),
                "passed_via_certified_noble_vm": t1_p,
                "pass_rate": t1_p as f64 / self.t1_passed.len().max(1) as f64,
                "stage1_passed": self.t1_stage1_passed,
                "stage2_passed": self.t1_stage2_passed,
                "adversarial_passed": self.t1_adv_passed,
                "static_typecheck_passed": t1_s,
                "static_typecheck_pass_rate": t1_s as f64 / self.t1_passed.len().max(1) as f64,
                "cpu_certified_noble_skill_hits": self.t1_cpu_hits,
                "certified_noble_skills_crystallized": self.t1_skills_crystallized,
                "rust_candidates_compiled": self.t1_rust_compiled,
                "lowered_static_typecheck_ok": self.t1_lowered_static_ok,
                "lowered_diff_128_ok": self.t1_lowered_diff128_ok,
                "lowered_egglog_proved": self.t1_lowered_egglog_ok,
                "lowered_noble_eq_trace_verified": self.t1_lowered_trace_ok,
                "lowered_fully_certified": self.t1_lowered_fully_certified,
                "lowering_certification_rate_on_compiled_rust": self.t1_lowered_fully_certified as f64 / cert_denom_t1,
                "lower_failures": self.t1_lower_failures,
                "llm_calls": self.t1_llm_calls,
                "llm_tokens": self.t1_llm_tokens,
                "wall_sec": self.t1_wall_sec,
            },
            "track2": {
                "total": self.t2_diff128_passed.len(),
                "target_passed_via_certified_noble_vm": t2_t,
                "target_pass_rate": t2_t as f64 / self.t2_diff128_passed.len().max(1) as f64,
                "diff_128_full_passed_via_certified_noble_vm": t2_d,
                "diff_128_pass_rate": t2_d as f64 / self.t2_diff128_passed.len().max(1) as f64,
                "static_typecheck_passed": t2_s,
                "static_typecheck_pass_rate": t2_s as f64 / self.t2_diff128_passed.len().max(1) as f64,
                "rust_candidates_compiled": self.t2_rust_compiled,
                "lowered_static_typecheck_ok": self.t2_lowered_static_ok,
                "lowered_diff_128_ok": self.t2_lowered_diff128_ok,
                "lowered_egglog_proved": self.t2_lowered_egglog_ok,
                "lowered_noble_eq_trace_verified": self.t2_lowered_trace_ok,
                "lowered_fully_certified": self.t2_lowered_fully_certified,
                "lowering_certification_rate_on_compiled_rust": self.t2_lowered_fully_certified as f64 / cert_denom_t2,
                "lower_failures": self.t2_lower_failures,
                "llm_calls": self.t2_llm_calls,
                "llm_tokens": self.t2_llm_tokens,
                "wall_sec": self.t2_wall_sec,
            },
            "combined_60": {
                "total": n_tot,
                "passed_via_certified_noble_vm": comb_p,
                "pass_rate": comb_p as f64 / n_tot.max(1) as f64,
                "static_typecheck_passed": comb_s,
                "static_typecheck_pass_rate": comb_s as f64 / n_tot.max(1) as f64,
            },
        })
    }
}

/// Arm 4 (`arm_n2_rwkv7_rust_lowered_to_noble`): live frozen `24L` `RWKV7-G1j-1.5B` synthesizes
/// Rust-DSL (`&str`-only prompt), Track N2-A deterministically lowers Rust-DSL -> pure `noble-lang`
/// and certifies via static stack-effect check, `128`-vector boundary parity, and live Egglog
/// `noble-eq-trace/v1` formal equivalence, executing ONLY the certified **Noble VM** program.
#[cfg(feature = "cuda")]
fn eval_rust_lowered_to_noble_arm_live(
    solver: &mut Rwkv7GpuSolver,
    track1_tasks: &[LispEvalTask],
    track2_tasks: &[Track2ZeroChkTask],
    t2_refs: &[(Vec<Vec<i64>>, SkillBytecodeProgram)],
    cfg: &NobleSleepLowerConfig,
) -> Result<LoweredNobleArmResult> {
    let empty_noble_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();

    // --- Track 1 (`N = 36`) ---
    let t_t1 = Instant::now();
    let mut certified_noble_cache: Vec<NobleProgram> = Vec::new();
    let mut t1_passed = Vec::with_capacity(track1_tasks.len());
    let mut t1_static_ok = Vec::with_capacity(track1_tasks.len());
    let mut t1_stage1_passed = 0usize;
    let mut t1_stage2_passed = 0usize;
    let mut t1_adv_passed = 0usize;
    let mut t1_cpu_hits = 0usize;
    let mut t1_rust_compiled = 0usize;
    let mut t1_lowered_static_ok = 0usize;
    let mut t1_lowered_diff128_ok = 0usize;
    let mut t1_lowered_egglog_ok = 0usize;
    let mut t1_lowered_trace_ok = 0usize;
    let mut t1_lowered_fully_certified = 0usize;
    let mut t1_lower_failures = 0usize;
    let mut t1_llm_calls = 0usize;
    let mut t1_llm_tokens = 0usize;

    for (idx, task) in track1_tasks.iter().enumerate() {
        let prompt_str: &str = task.prompt.as_str();
        let Some(parsed) = parse_prompt_problem(prompt_str) else {
            t1_passed.push(false);
            t1_static_ok.push(false);
            continue;
        };

        // 1. Reuse already-certified Noble skill if all public checks pass on Noble VM!
        let mut hit_ans = None;
        for sk in &certified_noble_cache {
            if sk.param_names.len() != parsed.param_names.len() {
                continue;
            }
            let ok = parsed.public_checks.iter().all(|(a, want)| {
                eval_noble_skill(sk, a, &empty_noble_lib)
                    .map(|(v, _)| v == *want)
                    .unwrap_or(false)
            });
            if ok
                && let Ok((ans, _)) =
                    eval_noble_skill(sk, &parsed.target_args, &empty_noble_lib)
            {
                hit_ans = Some(ans);
                t1_cpu_hits += 1;
                break;
            }
        }
        if let Some(ans) = hit_ans {
            let ok = ans == task.expected_answer;
            t1_passed.push(ok);
            t1_static_ok.push(true);
            if ok {
                match task.family.stage() {
                    LispTaskStage::Stage1Base => t1_stage1_passed += 1,
                    LispTaskStage::Stage2Composite => t1_stage2_passed += 1,
                    LispTaskStage::AdversarialProbe => t1_adv_passed += 1,
                }
            }
            continue;
        }

        // 2. Miss -> live RWKV-7 Rust-DSL synthesis -> Track N2-A Lowering + 3-Pillar Certification
        let mut solved_ans = None;
        let mut task_static_ok = false;
        let mut last_err: Option<(String, String)> = None;

        for attempt in 0..cfg.max_candidates.max(1) {
            let repair = last_err.as_ref().map(|(c, e)| (c.as_str(), e.as_str()));
            let legacy = build_synthesis_chat_prompt(prompt_str, attempt, repair);
            let (u_msg, a_pref) = split_legacy_chat_prompt(&legacy);
            let full_prompt = format_rwkv7_noble_chat(&u_msg, &a_pref);
            let (out, _) = solver.generate_raw_deterministic(
                &full_prompt,
                cfg.max_new_tokens,
                &N2_SYNTH_STOPS,
                None,
            )?;
            t1_llm_calls += 1;
            t1_llm_tokens += out.prompt_tokens + out.generated_tokens;
            let raw_dsl = format!("{a_pref}{}", out.raw_completion);

            let Ok(dsl_prog) =
                compile_dsl_to_bytecode(&raw_dsl, &parsed.param_names, &task.task_id)
            else {
                last_err = Some((raw_dsl, "rust_dsl_compile_failed".into()));
                continue;
            };
            t1_rust_compiled += 1;

            let dsl_checks_ok = parsed.public_checks.iter().all(|(a, want)| {
                eval_dsl_prog_checked(&dsl_prog, a)
                    .map(|v| v == *want)
                    .unwrap_or(false)
            });

            match lower_and_certify_rust_dsl_to_noble(
                &raw_dsl,
                &parsed.param_names,
                &format!("n2a_sk_{}", certified_noble_cache.len()),
                cfg.seed.wrapping_add(idx as u64),
            ) {
                Ok((noble_prog, cert)) => {
                    task_static_ok = cert.static_typecheck_passed;
                    if cert.static_typecheck_passed {
                        t1_lowered_static_ok += 1;
                    }
                    if cert.diff_128_checksum_match {
                        t1_lowered_diff128_ok += 1;
                    }
                    if cert.egglog_proved_equivalent {
                        t1_lowered_egglog_ok += 1;
                    }
                    if cert.noble_eq_trace_verified {
                        t1_lowered_trace_ok += 1;
                    }
                    if cert.fully_certified {
                        t1_lowered_fully_certified += 1;
                    }
                    if dsl_checks_ok && cert.fully_certified {
                        let noble_checks_ok = parsed.public_checks.iter().all(|(a, want)| {
                            eval_noble_skill(&noble_prog, a, &empty_noble_lib)
                                .map(|(v, _)| v == *want)
                                .unwrap_or(false)
                        });
                        if noble_checks_ok
                            && let Ok((ans, _)) = eval_noble_skill(
                                &noble_prog,
                                &parsed.target_args,
                                &empty_noble_lib,
                            )
                        {
                            solved_ans = Some(ans);
                            certified_noble_cache.push(noble_prog);
                            break;
                        }
                    }
                    last_err = Some((raw_dsl, "public_checks_or_cert_failed".into()));
                }
                Err(e) => {
                    t1_lower_failures += 1;
                    last_err = Some((raw_dsl, e));
                }
            }
        }

        let ok = solved_ans == Some(task.expected_answer);
        t1_passed.push(ok);
        t1_static_ok.push(task_static_ok);
        if ok {
            match task.family.stage() {
                LispTaskStage::Stage1Base => t1_stage1_passed += 1,
                LispTaskStage::Stage2Composite => t1_stage2_passed += 1,
                LispTaskStage::AdversarialProbe => t1_adv_passed += 1,
            }
        }
    }
    let t1_wall_sec = t_t1.elapsed().as_secs_f64();

    // --- Track 2 (`N = 24`, zero public checks) ---
    let t_t2 = Instant::now();
    let mut t2_target_passed = Vec::with_capacity(track2_tasks.len());
    let mut t2_diff128_passed = Vec::with_capacity(track2_tasks.len());
    let mut t2_static_ok = Vec::with_capacity(track2_tasks.len());
    let mut t2_rust_compiled = 0usize;
    let mut t2_lowered_static_ok = 0usize;
    let mut t2_lowered_diff128_ok = 0usize;
    let mut t2_lowered_egglog_ok = 0usize;
    let mut t2_lowered_trace_ok = 0usize;
    let mut t2_lowered_fully_certified = 0usize;
    let mut t2_lower_failures = 0usize;
    let mut t2_llm_calls = 0usize;
    let mut t2_llm_tokens = 0usize;

    for (idx, task) in track2_tasks.iter().enumerate() {
        let prompt_str: &str = task.prompt.as_str();
        let Some(parsed) = parse_prompt_problem(prompt_str) else {
            t2_target_passed.push(false);
            t2_diff128_passed.push(false);
            t2_static_ok.push(false);
            continue;
        };
        let legacy = build_synthesis_chat_prompt(prompt_str, 0, None);
        let (u_msg, a_pref) = split_legacy_chat_prompt(&legacy);
        let full_prompt = format_rwkv7_noble_chat(&u_msg, &a_pref);
        let (out, _) = solver.generate_raw_deterministic(
            &full_prompt,
            cfg.track2_max_new_tokens,
            &N2_SYNTH_STOPS,
            None,
        )?;
        t2_llm_calls += 1;
        t2_llm_tokens += out.prompt_tokens + out.generated_tokens;
        let raw_dsl = format!("{a_pref}{}", out.raw_completion);

        if compile_dsl_to_bytecode(&raw_dsl, &parsed.param_names, &task.task_id).is_err() {
            t2_static_ok.push(false);
            t2_target_passed.push(false);
            t2_diff128_passed.push(false);
            continue;
        }
        t2_rust_compiled += 1;

        let (ref_vecs, ref_prog) = &t2_refs[idx];
        match lower_and_certify_rust_dsl_to_noble(
            &raw_dsl,
            &parsed.param_names,
            &task.task_id,
            cfg.seed.wrapping_add(idx as u64),
        ) {
            Ok((noble_prog, cert)) => {
                t2_static_ok.push(cert.static_typecheck_passed);
                if cert.static_typecheck_passed {
                    t2_lowered_static_ok += 1;
                }
                if cert.diff_128_checksum_match {
                    t2_lowered_diff128_ok += 1;
                }
                if cert.egglog_proved_equivalent {
                    t2_lowered_egglog_ok += 1;
                }
                if cert.noble_eq_trace_verified {
                    t2_lowered_trace_ok += 1;
                }
                if cert.fully_certified {
                    t2_lowered_fully_certified += 1;
                    let ans = eval_noble_skill(&noble_prog, &parsed.target_args, &empty_noble_lib)
                        .ok()
                        .map(|(v, _)| v);
                    let diff_ok = differential_check_128(
                        ref_vecs,
                        cfg.seed.wrapping_add(idx as u64),
                        |v| eval_noble_skill(&noble_prog, v, &empty_noble_lib).map(|(x, _)| x),
                        |v| eval_dsl_prog_full64(ref_prog, v),
                    )
                    .checksum_match;
                    t2_target_passed.push(ans == Some(task.expected_answer));
                    t2_diff128_passed.push(diff_ok);
                } else {
                    t2_target_passed.push(false);
                    t2_diff128_passed.push(false);
                }
            }
            Err(_) => {
                t2_lower_failures += 1;
                t2_static_ok.push(false);
                t2_target_passed.push(false);
                t2_diff128_passed.push(false);
            }
        }
    }
    let t2_wall_sec = t_t2.elapsed().as_secs_f64();

    Ok(LoweredNobleArmResult {
        arm_id: "arm_n2_rwkv7_rust_lowered_to_noble".into(),
        t1_passed,
        t1_static_ok,
        t1_stage1_passed,
        t1_stage2_passed,
        t1_adv_passed,
        t1_cpu_hits,
        t1_skills_crystallized: certified_noble_cache.len(),
        t1_rust_compiled,
        t1_lowered_static_ok,
        t1_lowered_diff128_ok,
        t1_lowered_egglog_ok,
        t1_lowered_trace_ok,
        t1_lowered_fully_certified,
        t1_lower_failures,
        t1_llm_calls,
        t1_llm_tokens,
        t1_wall_sec,
        t2_target_passed,
        t2_diff128_passed,
        t2_static_ok,
        t2_rust_compiled,
        t2_lowered_static_ok,
        t2_lowered_diff128_ok,
        t2_lowered_egglog_ok,
        t2_lowered_trace_ok,
        t2_lowered_fully_certified,
        t2_lower_failures,
        t2_llm_calls,
        t2_llm_tokens,
        t2_wall_sec,
    })
}

// ---------------------------------------------------------------------------
// PART 5: Top-Level Entrypoint (`run_noble_sleep_lower`)
// ---------------------------------------------------------------------------

pub fn run_noble_sleep_lower(cfg: &NobleSleepLowerConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.gpu_wall_cap_secs > DEFAULT_N2_DEV_GPU_HARD_CAP_SECS {
        bail!(
            "gpu_wall_cap_secs ({}) exceeds binding dev hard cap ({DEFAULT_N2_DEV_GPU_HARD_CAP_SECS}s)",
            cfg.gpu_wall_cap_secs
        );
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "noble_sleep_lower_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "noble_sleep_lower_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_autonomous_loop_dir(out, "noble_sleep_lower_out")?;
        assert_writable_skill_cache_dir(out, "noble_sleep_lower_out")?;
    }

    let t_total = Instant::now();

    // 1. Build exact Wave N1 held-out Track-1 (`N = 36`) & Track-2 (`N = 24`) suites
    let lisp_cfg = LispCompositionConfig {
        stage1_per_family: cfg.stage1_per_family,
        stage2_per_family: cfg.stage2_per_family,
        adv_per_schema: cfg.adv_per_schema,
        ..LispCompositionConfig::default()
    };
    let track1_tasks = build_frozen_lisp_suite(&lisp_cfg);
    let track2_tasks = build_track2_zero_check_suite(cfg.seed, cfg.track2_per_family);

    // 2. Build brand-new strictly disjoint DEV-only corpus (`24` tasks across `8` `n2_dev_*` families)
    let dev_tasks = build_n2_dev_corpus(cfg.dev_seed, cfg.dev_per_family);
    let disjointness = verify_n2_dev_eval_disjointness(&dev_tasks, &track1_tasks, &track2_tasks)?;

    // 3. CPU-only Track N2-A verification across all `16` Wave N1 families (`32` certified lowers!)
    let t_n2a_cpu = Instant::now();
    let track_n2a_cpu = verify_track_n2a_compiler_corpus(cfg.seed)?;
    let n2a_cpu_sec = t_n2a_cpu.elapsed().as_secs_f64();

    // 4. CPU-only Track N2-B DEV `M = 3` Egglog Noble variant certification (`24 × 3 = 72` programs!)
    let t_n2b_cpu = Instant::now();
    let (dev_m3_bundle, dev_m3_summary) =
        build_certified_dev_noble_m3_corpus(&dev_tasks, cfg.dev_seed)?;
    let n2b_cpu_sec = t_n2b_cpu.elapsed().as_secs_f64();

    if cfg.pre_gpu_only {
        let report = sort_json_value(&json!({
            "format": NOBLE_SLEEP_LOWER_FORMAT,
            "status": "pre_gpu_verified",
            "enabled": true,
            "pre_gpu_only": true,
            "regime": "sleep_consolidation",
            "alpha_spent": 0.0,
            "optimizer_updates": 0,
            "teacher_calls": 0,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "provenance": {
                "noble_lang_commit": cfg.noble_commit,
                "compiler_lab_commit": cfg.compiler_lab_commit,
                "rsilab_commit": cfg.rsilab_commit,
                "noble_eq_trace_schema": NOBLE_EQ_TRACE_SCHEMA,
                "noble_eq_catalog_revision": pinned_noble_eq_catalog_revision(),
                "scope_qualifier": "Pure-Rust CPU/CUDA Wave N2: Track N2-A verified Rust-DSL & Steel -> Noble lowering + noble-eq-trace/v1 certification AND Track N2-B zero-drift 24L->26L Egglog M=3 Noble sleep consolidation on RWKV7-G1j-1.5B; 0.0 campaign alpha"
            },
            "suite": {
                "track1_tasks": track1_tasks.len(),
                "track2_tasks": track2_tasks.len(),
                "combined_eval_tasks": track1_tasks.len() + track2_tasks.len(),
                "dev_tasks": dev_tasks.len(),
                "seed": cfg.seed,
                "dev_seed": cfg.dev_seed,
                "max_candidates": cfg.max_candidates,
                "max_new_tokens": cfg.max_new_tokens,
                "track2_max_new_tokens": cfg.track2_max_new_tokens,
                "expert_hidden_dim": cfg.expert_hidden_dim,
                "lm_head_rounds": cfg.lm_head_rounds,
                "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            },
            "dev_eval_disjointness": disjointness,
            "track_n2a_cpu_compiler_verification": track_n2a_cpu,
            "track_n2b_dev_m3_noble_corpus": dev_m3_summary,
            "cpu_wall_secs": {
                "track_n2a_verify": n2a_cpu_sec,
                "track_n2b_dev_m3_certify": n2b_cpu_sec,
            },
            "gpu_wall_secs": 0.0,
            "total_wall_secs": t_total.elapsed().as_secs_f64(),
        }));
        let serialized = serde_json::to_string_pretty(&report)? + "\n";
        assert_no_host_or_ip_leaks(&report, &serialized)?;
        if let Some(ref out_path) = cfg.results_out {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(out_path, &serialized)?;
        }
        return Ok(report);
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = dev_m3_bundle;
        bail!("rsi-run noble-sleep-lower --enable-experiment (live GPU) requires `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let rwkv_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!("--rwkv7-dir <PATH> is required for live Wave N2 GPU execution")
        })?;
        let model_label = rwkv_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("rwkv7-model")
            .to_string();

        let t_gpu = Instant::now();
        let mut solver = Rwkv7GpuSolver::load(
            rwkv_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.track2_max_new_tokens.max(cfg.max_new_tokens),
            None,
        )?;
        let device_name = solver.device_name().to_string();
        let base_layers = solver.model().num_layers();
        let base_params = solver.model().base_param_count();
        let lora_audit = solver.model().lora_fold_audit().clone();

        let dev_ret = build_dev_retention_anchors();
        let eval_ret = build_eval_retention_probes();

        // Pre-compile hidden Track-2 reference Rust-DSL programs ONLY for outer-scorer 128-vector grading
        let mut t2_refs: Vec<(Vec<Vec<i64>>, SkillBytecodeProgram)> =
            Vec::with_capacity(track2_tasks.len());
        for (idx, t) in track2_tasks.iter().enumerate() {
            let trip = reference_triplet_for_track2(t.family);
            let prog = compile_dsl_to_bytecode(&trip.rust_dsl, &trip.param_names, &t.task_id)
                .map_err(|e| anyhow::anyhow!("compile ref Track-2 DSL {}: {e}", t.task_id))?;
            let vecs = generate_compiler_lab_128_vectors(
                &trip.param_names,
                cfg.seed.wrapping_add(idx as u64),
            );
            t2_refs.push((vecs, prog));
        }

        // Assemble DEV-train (1-form vs M=3) and DEV-val prompt/completion pairs
        let mut dev_train_1form: Vec<(String, String)> = Vec::new();
        let mut dev_train_m3: Vec<(String, String)> = Vec::new();
        let mut dev_val_pairs: Vec<(String, String)> = Vec::new();
        for (task, variants) in &dev_m3_bundle {
            let (u_msg, a_pref) = build_noble_synthesis_prompt(&task.prompt, 0, None, &[]);
            let chat_p = format_rwkv7_noble_chat(&u_msg, &a_pref);
            if task.split == "dev_train" {
                dev_train_1form.push((chat_p.clone(), variants[0].completion_after_prefix.clone()));
                for v in variants {
                    dev_train_m3.push((chat_p.clone(), v.completion_after_prefix.clone()));
                }
            } else {
                dev_val_pairs.push((chat_p, variants[0].completion_after_prefix.clone()));
            }
        }

        // Capture 24L birth-drift probe logits (4 diverse prompts -> 16 logit vectors of len 65536)
        let probe_prompts = [
            {
                let (u, a) = build_noble_synthesis_prompt(&track1_tasks[0].prompt, 0, None, &[]);
                format_rwkv7_noble_chat(&u, &a)
            },
            {
                let (u, a) = build_noble_synthesis_prompt(&track1_tasks[6].prompt, 0, None, &[]);
                format_rwkv7_noble_chat(&u, &a)
            },
            {
                let (u, a) = build_noble_synthesis_prompt(&track2_tasks[0].prompt, 0, None, &[]);
                format_rwkv7_noble_chat(&u, &a)
            },
            retention_chat_prompt(&eval_ret[0].prompt),
        ];
        let probe_seqs: Vec<Vec<u32>> = probe_prompts
            .iter()
            .map(|p| solver.tokenizer().encode(p))
            .collect();
        let base_probe_logits = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;

        // --- ARM 1: `arm_n2_frozen_24l_direct_noble` (0 updates, fresh) ---
        let arm_frozen = eval_direct_noble_arm_live(
            "arm_n2_frozen_24l_direct_noble",
            &mut solver,
            &track1_tasks,
            &track2_tasks,
            &t2_refs,
            &eval_ret,
            None,
            cfg,
            0,
        )?;
        if t_gpu.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
            bail!("Wave N2 GPU wall cap exceeded after arm_n2_frozen_24l_direct_noble");
        }

        // --- ARM 4 (Track N2-A on clean frozen 24L): `arm_n2_rwkv7_rust_lowered_to_noble` ---
        let arm_lowered = eval_rust_lowered_to_noble_arm_live(
            &mut solver,
            &track1_tasks,
            &track2_tasks,
            &t2_refs,
            cfg,
        )?;
        if t_gpu.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
            bail!("Wave N2 GPU wall cap exceeded after arm_n2_rwkv7_rust_lowered_to_noble");
        }

        // --- Zero-Drift Physical Growth (`24L -> 26L` + Sparse Channel-Mix Expert) ---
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
            .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.dev_seed)
            .map_err(|e| anyhow::anyhow!("spawn_channel_mix_expert: {e}"))?;

        let grown_probe_logits = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let birth_max_abs_logit_diff: f32 = base_probe_logits
            .iter()
            .zip(grown_probe_logits.iter())
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0_f32, f32::max);
        if birth_max_abs_logit_diff != 0.0 {
            bail!(
                "exact zero birth drift violated: birth_max_abs_logit_diff = {birth_max_abs_logit_diff}"
            );
        }

        // --- ARM 2: `arm_n2_sleep_26l_1form_direct_noble` (matched 1-form Noble sleep) ---
        let mut lm_head_backups_1form: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        let (updates_1form, diag_1form) = n2_consolidate_noble_cached_hpost(
            &mut solver,
            expert_layer_idx,
            expert_idx,
            cfg.expert_hidden_dim,
            cfg.lm_head_rounds,
            &dev_train_1form,
            &dev_val_pairs,
            &dev_ret,
            &mut lm_head_backups_1form,
        )?;
        let arm_1form = eval_direct_noble_arm_live(
            "arm_n2_sleep_26l_1form_direct_noble",
            &mut solver,
            &track1_tasks,
            &track2_tasks,
            &t2_refs,
            &eval_ret,
            Some(&arm_frozen.ret_pass_vec),
            cfg,
            updates_1form,
        )?;
        if t_gpu.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
            bail!("Wave N2 GPU wall cap exceeded after arm_n2_sleep_26l_1form_direct_noble");
        }

        // --- Reset Grown `26L` Back to Exact Bit-Identical Birth State ---
        reset_grown_model_to_birth(
            &mut solver,
            expert_layer_idx,
            expert_idx,
            cfg.expert_hidden_dim,
            &lm_head_backups_1form,
        )?;
        let reset_probe_logits = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let post_reset_birth_max_abs_logit_diff: f32 = base_probe_logits
            .iter()
            .zip(reset_probe_logits.iter())
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0_f32, f32::max);
        if post_reset_birth_max_abs_logit_diff != 0.0 {
            bail!(
                "exact zero post-reset birth drift violated: {post_reset_birth_max_abs_logit_diff}"
            );
        }

        // --- ARM 3: `arm_n2_sleep_26l_egglog_m3_direct_noble` (`M = 3` Egglog Noble sleep) ---
        let mut lm_head_backups_m3: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        let (updates_m3, diag_m3) = n2_consolidate_noble_cached_hpost(
            &mut solver,
            expert_layer_idx,
            expert_idx,
            cfg.expert_hidden_dim,
            cfg.lm_head_rounds,
            &dev_train_m3,
            &dev_val_pairs,
            &dev_ret,
            &mut lm_head_backups_m3,
        )?;
        let arm_m3 = eval_direct_noble_arm_live(
            "arm_n2_sleep_26l_egglog_m3_direct_noble",
            &mut solver,
            &track1_tasks,
            &track2_tasks,
            &t2_refs,
            &eval_ret,
            Some(&arm_frozen.ret_pass_vec),
            cfg,
            updates_m3,
        )?;

        let gpu_wall_secs = t_gpu.elapsed().as_secs_f64();
        let total_wall_secs = t_total.elapsed().as_secs_f64();
        if gpu_wall_secs > DEFAULT_N2_DEV_GPU_HARD_CAP_SECS {
            bail!(
                "Wave N2 GPU wall time ({gpu_wall_secs:.1}s) exceeded binding dev cap ({DEFAULT_N2_DEV_GPU_HARD_CAP_SECS}s)"
            );
        }

        // --- Exact Paired Statistical Contrasts Across All 4 Arms ---
        let arms_t1_pass = [
            ("arm_n2_frozen_24l_direct_noble", arm_frozen.t1_passed.as_slice()),
            ("arm_n2_sleep_26l_1form_direct_noble", arm_1form.t1_passed.as_slice()),
            ("arm_n2_sleep_26l_egglog_m3_direct_noble", arm_m3.t1_passed.as_slice()),
            ("arm_n2_rwkv7_rust_lowered_to_noble", arm_lowered.t1_passed.as_slice()),
        ];
        let arms_t1_static = [
            ("arm_n2_frozen_24l_direct_noble", arm_frozen.t1_static_ok.as_slice()),
            ("arm_n2_sleep_26l_1form_direct_noble", arm_1form.t1_static_ok.as_slice()),
            ("arm_n2_sleep_26l_egglog_m3_direct_noble", arm_m3.t1_static_ok.as_slice()),
            ("arm_n2_rwkv7_rust_lowered_to_noble", arm_lowered.t1_static_ok.as_slice()),
        ];
        let arms_t2_diff = [
            ("arm_n2_frozen_24l_direct_noble", arm_frozen.t2_diff128_passed.as_slice()),
            ("arm_n2_sleep_26l_1form_direct_noble", arm_1form.t2_diff128_passed.as_slice()),
            ("arm_n2_sleep_26l_egglog_m3_direct_noble", arm_m3.t2_diff128_passed.as_slice()),
            ("arm_n2_rwkv7_rust_lowered_to_noble", arm_lowered.t2_diff128_passed.as_slice()),
        ];
        let arms_t2_static = [
            ("arm_n2_frozen_24l_direct_noble", arm_frozen.t2_static_ok.as_slice()),
            ("arm_n2_sleep_26l_1form_direct_noble", arm_1form.t2_static_ok.as_slice()),
            ("arm_n2_sleep_26l_egglog_m3_direct_noble", arm_m3.t2_static_ok.as_slice()),
            ("arm_n2_rwkv7_rust_lowered_to_noble", arm_lowered.t2_static_ok.as_slice()),
        ];
        let f_comb_p = arm_frozen.combined_pass();
        let o_comb_p = arm_1form.combined_pass();
        let m_comb_p = arm_m3.combined_pass();
        let l_comb_p = arm_lowered.combined_pass();
        let arms_comb_pass = [
            ("arm_n2_frozen_24l_direct_noble", f_comb_p.as_slice()),
            ("arm_n2_sleep_26l_1form_direct_noble", o_comb_p.as_slice()),
            ("arm_n2_sleep_26l_egglog_m3_direct_noble", m_comb_p.as_slice()),
            ("arm_n2_rwkv7_rust_lowered_to_noble", l_comb_p.as_slice()),
        ];
        let f_comb_s = arm_frozen.combined_static_ok();
        let o_comb_s = arm_1form.combined_static_ok();
        let m_comb_s = arm_m3.combined_static_ok();
        let l_comb_s = arm_lowered.combined_static_ok();
        let arms_comb_static = [
            ("arm_n2_frozen_24l_direct_noble", f_comb_s.as_slice()),
            ("arm_n2_sleep_26l_1form_direct_noble", o_comb_s.as_slice()),
            ("arm_n2_sleep_26l_egglog_m3_direct_noble", m_comb_s.as_slice()),
            ("arm_n2_rwkv7_rust_lowered_to_noble", l_comb_s.as_slice()),
        ];

        let build_all_pairs = |arms: &[(&str, &[bool])]| -> Result<Vec<Value>> {
            let mut out = Vec::new();
            for i in 0..arms.len() {
                for j in (i + 1)..arms.len() {
                    out.push(paired_mcnemar_json(arms[j].0, arms[j].1, arms[i].0, arms[i].1)?);
                }
            }
            Ok(out)
        };

        let paired_mcnemar = json!({
            "track1_full_pass_36": build_all_pairs(&arms_t1_pass)?,
            "track1_static_typecheck_pass_36": build_all_pairs(&arms_t1_static)?,
            "track2_diff128_pass_24": build_all_pairs(&arms_t2_diff)?,
            "track2_static_typecheck_pass_24": build_all_pairs(&arms_t2_static)?,
            "combined_full_pass_60": build_all_pairs(&arms_comb_pass)?,
            "combined_static_typecheck_pass_60": build_all_pairs(&arms_comb_static)?,
        });

        let f_comb_nll = arm_frozen.combined_nll();
        let o_comb_nll = arm_1form.combined_nll();
        let m_comb_nll = arm_m3.combined_nll();
        let paired_nll = json!({
            "track1_36": {
                "sleep_1form_vs_frozen": paired_nll_with_sign_test_json(
                    "arm_n2_frozen_24l_direct_noble", &arm_frozen.t1_ref_nll,
                    "arm_n2_sleep_26l_1form_direct_noble", &arm_1form.t1_ref_nll,
                )?,
                "sleep_m3_vs_frozen": paired_nll_with_sign_test_json(
                    "arm_n2_frozen_24l_direct_noble", &arm_frozen.t1_ref_nll,
                    "arm_n2_sleep_26l_egglog_m3_direct_noble", &arm_m3.t1_ref_nll,
                )?,
                "sleep_m3_vs_sleep_1form": paired_nll_with_sign_test_json(
                    "arm_n2_sleep_26l_1form_direct_noble", &arm_1form.t1_ref_nll,
                    "arm_n2_sleep_26l_egglog_m3_direct_noble", &arm_m3.t1_ref_nll,
                )?,
            },
            "track2_24": {
                "sleep_1form_vs_frozen": paired_nll_with_sign_test_json(
                    "arm_n2_frozen_24l_direct_noble", &arm_frozen.t2_ref_nll,
                    "arm_n2_sleep_26l_1form_direct_noble", &arm_1form.t2_ref_nll,
                )?,
                "sleep_m3_vs_frozen": paired_nll_with_sign_test_json(
                    "arm_n2_frozen_24l_direct_noble", &arm_frozen.t2_ref_nll,
                    "arm_n2_sleep_26l_egglog_m3_direct_noble", &arm_m3.t2_ref_nll,
                )?,
                "sleep_m3_vs_sleep_1form": paired_nll_with_sign_test_json(
                    "arm_n2_sleep_26l_1form_direct_noble", &arm_1form.t2_ref_nll,
                    "arm_n2_sleep_26l_egglog_m3_direct_noble", &arm_m3.t2_ref_nll,
                )?,
            },
            "combined_60": {
                "sleep_1form_vs_frozen": paired_nll_with_sign_test_json(
                    "arm_n2_frozen_24l_direct_noble", &f_comb_nll,
                    "arm_n2_sleep_26l_1form_direct_noble", &o_comb_nll,
                )?,
                "sleep_m3_vs_frozen": paired_nll_with_sign_test_json(
                    "arm_n2_frozen_24l_direct_noble", &f_comb_nll,
                    "arm_n2_sleep_26l_egglog_m3_direct_noble", &m_comb_nll,
                )?,
                "sleep_m3_vs_sleep_1form": paired_nll_with_sign_test_json(
                    "arm_n2_sleep_26l_1form_direct_noble", &o_comb_nll,
                    "arm_n2_sleep_26l_egglog_m3_direct_noble", &m_comb_nll,
                )?,
            },
        });

        let total_optimizer_updates = updates_1form + updates_m3;
        let lowered_t1_p = arm_lowered.t1_passed.iter().filter(|&&x| x).count();
        let m3_t1_p = arm_m3.t1_passed.iter().filter(|&&x| x).count();
        let m3_comb_s = m_comb_s.iter().filter(|&&x| x).count();
        let frozen_comb_s = f_comb_s.iter().filter(|&&x| x).count();
        let mean_nll_f = f_comb_nll.iter().sum::<f64>() / f_comb_nll.len().max(1) as f64;
        let mean_nll_m3 = m_comb_nll.iter().sum::<f64>() / m_comb_nll.len().max(1) as f64;

        let verdict = if birth_max_abs_logit_diff == 0.0
            && post_reset_birth_max_abs_logit_diff == 0.0
            && arm_1form.ret_regressions == 0
            && arm_m3.ret_regressions == 0
            && lowered_t1_p >= 33
            && (m3_t1_p > 0 || m3_comb_s > frozen_comb_s)
        {
            "WAVE_N2_DUAL_TRACK_VERIFIED_CERTIFIED_LOWERING_AND_NEURAL_NOBLE_ACQUISITION"
        } else if birth_max_abs_logit_diff == 0.0
            && post_reset_birth_max_abs_logit_diff == 0.0
            && arm_1form.ret_regressions == 0
            && arm_m3.ret_regressions == 0
            && lowered_t1_p >= 33
            && mean_nll_m3 < mean_nll_f
        {
            "WAVE_N2_CERTIFIED_LOWERING_UNLOCKED_AND_SLEEP_NLL_IMPROVED"
        } else {
            "WAVE_N2_COMPLETED_WITH_DIAGNOSTIC_FINDINGS"
        };

        let report = sort_json_value(&json!({
            "format": NOBLE_SLEEP_LOWER_FORMAT,
            "status": "completed",
            "verdict": verdict,
            "enabled": true,
            "pre_gpu_only": false,
            "regime": "sleep_consolidation",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": total_optimizer_updates,
            "optimizer_updates_breakdown": {
                "arm_n2_frozen_24l_direct_noble": 0,
                "arm_n2_rwkv7_rust_lowered_to_noble": 0,
                "arm_n2_sleep_26l_1form_direct_noble": updates_1form,
                "arm_n2_sleep_26l_egglog_m3_direct_noble": updates_m3,
            },
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "model_label": model_label,
            "device_name": device_name,
            "issue_149_lora_audit": lora_audit,
            "provenance": {
                "noble_lang_commit": cfg.noble_commit,
                "compiler_lab_commit": cfg.compiler_lab_commit,
                "rsilab_commit": cfg.rsilab_commit,
                "noble_eq_trace_schema": NOBLE_EQ_TRACE_SCHEMA,
                "noble_eq_catalog_revision": pinned_noble_eq_catalog_revision(),
                "scope_qualifier": "Pure-Rust CPU/CUDA Wave N2: Track N2-A verified Rust-DSL & Steel -> Noble lowering + noble-eq-trace/v1 certification AND Track N2-B zero-drift 24L->26L Egglog M=3 Noble sleep consolidation on live RWKV7-G1j-1.5B; Track-1 N=36 + Track-2 N=24; 0.0 campaign alpha"
            },
            "suite": {
                "track1_tasks": track1_tasks.len(),
                "track2_tasks": track2_tasks.len(),
                "combined_eval_tasks": track1_tasks.len() + track2_tasks.len(),
                "dev_tasks": dev_tasks.len(),
                "seed": cfg.seed,
                "dev_seed": cfg.dev_seed,
                "max_candidates": cfg.max_candidates,
                "max_new_tokens": cfg.max_new_tokens,
                "track2_max_new_tokens": cfg.track2_max_new_tokens,
                "expert_hidden_dim": cfg.expert_hidden_dim,
                "lm_head_rounds": cfg.lm_head_rounds,
            },
            "dev_eval_disjointness": disjointness,
            "track_n2a_cpu_compiler_verification": track_n2a_cpu,
            "track_n2b_dev_m3_noble_corpus": dev_m3_summary,
            "growth_invariance": {
                "base_layers": base_layers,
                "grown_layers": solver.model().num_layers(),
                "base_params": base_params,
                "total_params": solver.model().total_param_count(),
                "grown_params": solver.model().grown_param_count(),
                "inserted_layer_indices": [mid_idx, top_idx],
                "spawned_expert_layer_idx": expert_layer_idx,
                "spawned_expert_hidden_dim": cfg.expert_hidden_dim,
                "birth_probe_vectors_checked": base_probe_logits.len(),
                "birth_max_abs_logit_diff": birth_max_abs_logit_diff,
                "post_reset_birth_max_abs_logit_diff": post_reset_birth_max_abs_logit_diff,
                "exact_zero_birth_drift_verified": birth_max_abs_logit_diff == 0.0
                    && post_reset_birth_max_abs_logit_diff == 0.0,
            },
            "sleep_consolidation_diagnostics": {
                "arm_n2_sleep_26l_1form_direct_noble": diag_1form,
                "arm_n2_sleep_26l_egglog_m3_direct_noble": diag_m3,
            },
            "arms": {
                "arm_n2_frozen_24l_direct_noble": arm_frozen.to_summary_json(),
                "arm_n2_sleep_26l_1form_direct_noble": arm_1form.to_summary_json(),
                "arm_n2_sleep_26l_egglog_m3_direct_noble": arm_m3.to_summary_json(),
                "arm_n2_rwkv7_rust_lowered_to_noble": arm_lowered.to_summary_json(),
            },
            "paired_mcnemar_exact": paired_mcnemar,
            "paired_heldout_noble_nll": paired_nll,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "within_n2_wall_cap": gpu_wall_secs <= cfg.gpu_wall_cap_secs,
            "within_dev_gpu_cap": gpu_wall_secs <= DEFAULT_N2_DEV_GPU_HARD_CAP_SECS,
            "gpu_wall_secs": gpu_wall_secs,
            "total_wall_secs": total_wall_secs,
        }));

        let serialized = serde_json::to_string_pretty(&report)? + "\n";
        assert_no_host_or_ip_leaks(&report, &serialized)?;
        fs::create_dir_all(&cfg.run_root)?;
        let out_path = cfg
            .results_out
            .clone()
            .unwrap_or_else(|| cfg.run_root.join(NOBLE_SLEEP_LOWER_RESULTS_FILE));
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&out_path, &serialized)?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// PART 6: Comprehensive CPU Unit Tests (Zero GPU Required)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_n2_default_off_and_zero_host_leaks() {
        let cfg = NobleSleepLowerConfig::default();
        assert!(!cfg.enabled);
        let rep = run_noble_sleep_lower(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["regime"], "sleep_consolidation");
        let ser = serde_json::to_string(&rep).unwrap();
        assert_no_host_or_ip_leaks(&rep, &ser).expect("zero leaks in disabled report");
    }

    #[test]
    fn test_n2a_lower_all_16_track1_and_track2_families_rust_and_steel() {
        let rep = verify_track_n2a_compiler_corpus(DEFAULT_N2_SEED)
            .expect("all 16 Track-1 & Track-2 families must lower & certify from both Rust-DSL and Steel");
        assert_eq!(rep["families_tested"], 16);
        assert_eq!(rep["rust_dsl_to_noble_certified"], 16);
        assert_eq!(rep["steel_sexpr_to_noble_certified"], 16);
        assert_eq!(rep["all_32_lowers_certified"], true);
        assert_eq!(rep["total_128_diff_vectors_checked"], 32 * 128);
        assert_eq!(rep["negative_static_underflow_rejected"], true);
        assert_eq!(rep["negative_static_branch_arity_rejected"], true);
        assert_eq!(rep["negative_trace_tamper_rejected"], true);
    }

    #[test]
    fn test_n2a_early_return_and_loop_index_and_neq_lowering() {
        // Test tricky LLM patterns: single-sided early return + `!=` + inclusive loop with index `i`
        let dsl = "\
fn solve(x, y, n) {
    if x != y {
        let mut acc = x;
        for i in 0..=n {
            acc = acc + i + y;
        }
        return acc;
    }
    return 0 - x;
}";
        let params: Vec<String> = ["x", "y", "n"].iter().map(|s| (*s).to_string()).collect();
        let dsl_prog = compile_dsl_to_bytecode(dsl, &params, "tricky").expect("compile dsl");
        let noble_src = lower_rust_dsl_to_noble(dsl, &params, "solve").expect("lower noble");
        let empty = BTreeMap::new();
        let noble_prog =
            compile_noble_skill(&noble_src, &params, "tricky", &empty).expect("noble typecheck");
        for (x, y, n) in [(3, 5, 4), (7, 7, 3), (-2, 4, 0), (10, -3, 6)] {
            let a = eval_dsl_prog_full64(&dsl_prog, &[x, y, n]).expect("eval dsl");
            let (b, _) = eval_noble_skill(&noble_prog, &[x, y, n], &empty).expect("eval noble");
            assert_eq!(a, b, "mismatch on ({x}, {y}, {n})");
        }
    }

    #[test]
    fn test_n2b_dev_eval_strict_zero_overlap_and_m3_certification() {
        let lisp_cfg = LispCompositionConfig {
            stage1_per_family: DEFAULT_N2_STAGE1_PER_FAMILY,
            stage2_per_family: DEFAULT_N2_STAGE2_PER_FAMILY,
            adv_per_schema: DEFAULT_N2_ADV_PER_SCHEMA,
            ..LispCompositionConfig::default()
        };
        let track1 = build_frozen_lisp_suite(&lisp_cfg);
        let track2 = build_track2_zero_check_suite(DEFAULT_N2_SEED, DEFAULT_N2_TRACK2_PER_FAMILY);
        let dev = build_n2_dev_corpus(DEFAULT_N2_DEV_SEED, DEFAULT_N2_DEV_PER_FAMILY);

        assert_eq!(track1.len(), 36);
        assert_eq!(track2.len(), 24);
        assert_eq!(dev.len(), 24);

        let disj = verify_n2_dev_eval_disjointness(&dev, &track1, &track2)
            .expect("strict 0% DEV/EVAL overlap must pass");
        assert_eq!(disj["strict_zero_overlap_verified"], true);
        assert_eq!(disj["family_overlap_count"], 0);
        assert_eq!(disj["task_id_overlap_count"], 0);
        assert_eq!(disj["prompt_overlap_count"], 0);
        assert_eq!(disj["param_signature_overlap_count"], 0);
        assert_eq!(disj["dev_train_tasks"], 16);
        assert_eq!(disj["dev_val_tasks"], 8);

        let (bundle, summary) = build_certified_dev_noble_m3_corpus(&dev, DEFAULT_N2_DEV_SEED)
            .expect("all 24 x 3 = 72 DEV Noble variants must certify");
        assert_eq!(bundle.len(), 24);
        assert_eq!(summary["total_variants_generated"], 72);
        assert_eq!(summary["certified_variants_count"], 72);
        assert_eq!(summary["all_variants_certified"], true);
        assert!(summary["non_trivial_egglog_rewrites_count"].as_u64().unwrap() >= 16);
    }

    #[test]
    fn test_n2_pre_gpu_only_entrypoint_and_firewall() {
        let cfg = NobleSleepLowerConfig {
            enabled: true,
            pre_gpu_only: true,
            ..NobleSleepLowerConfig::default()
        };
        let rep = run_noble_sleep_lower(&cfg).expect("pre_gpu_only must pass");
        assert_eq!(rep["status"], "pre_gpu_verified");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["ground_truth_peeking"], false);
        assert_eq!(rep["cross_arm_memoization"], false);
        assert_eq!(rep["dev_eval_disjointness"]["strict_zero_overlap_verified"], true);
        assert_eq!(rep["track_n2a_cpu_compiler_verification"]["all_32_lowers_certified"], true);
        assert_eq!(rep["track_n2b_dev_m3_noble_corpus"]["all_variants_certified"], true);
        let ser = serde_json::to_string_pretty(&rep).unwrap();
        assert_no_host_or_ip_leaks(&rep, &ser).expect("zero leaks in pre_gpu_verified report");
    }

    #[test]
    fn test_n2_paired_stats_helpers() {
        let a = vec![false; 36];
        let mut b = vec![false; 36];
        for x in b.iter_mut().take(33) {
            *x = true;
        }
        let mc = paired_mcnemar_json("b", &b, "a", &a).unwrap();
        assert_eq!(mc["net_a_minus_b"], 33);
        assert!(mc["p_one_sided_a_gt_b"].as_f64().unwrap() < 1e-9);

        let nll_a = vec![2.5; 20];
        let nll_b = vec![1.2; 20];
        let nll_cmp = paired_nll_with_sign_test_json("a", &nll_a, "b", &nll_b).unwrap();
        assert_eq!(nll_cmp["n_tasks_b_lower_nll"], 20);
        assert!(nll_cmp["sign_test_p_one_sided_b_lt_a"].as_f64().unwrap() < 1e-5);
    }
}

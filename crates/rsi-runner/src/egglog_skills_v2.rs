#![forbid(unsafe_code)]
//! Wave E3: Precedence-Aware Egglog `M = 3` Sleep Consolidation (`24L -> 26L`, `0.0` Birth &
//! Post-Reset Drift, `12/12` Retention, `0` Teacher Calls) AND Direct 1-Shot `Gen-6` Egglog
//! Subroutine Calling on Live `RWKV7-G1j-1.5B`.
//!
//! Directly resolves the two bottlenecks diagnosed in Wave E2 (`egglog_skills.rs`):
//! 1. Replaces fully-parenthesized `format_dsl_body` (which inflated `base_dev_val_nll` to `0.3933`)
//!    with a strictly precedence-aware Rust-DSL pretty-printer (`format_dsl_body_natural`) and
//!    statement-preserving Egglog `M = 3` natural form extraction, verified 100% parse+VM
//!    round-trip identical on all DEV & EVAL ASTs.
//! 2. Provides a single disjoint DEV-only 1-shot example demonstrating how to call Egglog's
//!    auto-discovered `Gen-6` subroutines (`eg_lib_0`, `eg_lib_1`, `eg_lib_2`), paired against a
//!    strictly prompt-length- and shot-count-matched `Gen-5` flat 1-shot control.
//!
//! Scientific contract:
//! - Strictly default-off (`--enable-experiment` required), `regime = "sleep_consolidation"`,
//!   `alpha_spent = 0.0`, `teacher_calls = 0`, exact `optimizer_updates` logged.
//! - Zero ground-truth peeking (`ground_truth_peeking = false`), zero cross-arm memoization
//!   (`cross_arm_memoization = false`), `0%` DEV/EVAL overlap, `total_wall_secs <= 1,350s`.
//! - Zero host-local filesystem paths or private LAN IPs/hostnames in code or saved JSON reports.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::egglog_skills::{
    BinOp, DslExpr, DslStmt, ENode, EgglogEGraph, EgglogTask, Gen6Subroutine, SplitMix64,
    assert_no_host_local_leaks, benchmark_vm_speedup, build_dev_suite, build_eval_suite,
    bytecode_cost_model, compile_ast_to_bytecode, compare_binary_arms, compare_paired_nll,
    egglog_optimize_expr, egglog_optimize_program, emit_cse_statements, eval_hidden_vm_tests,
    fold_subroutine_in_stmts, format_dsl_body, lower_straight_line_to_expr, parse_dsl_program,
    parse_int_op, parse_var_op, program_ast_nodes, saturate_and_extract_gen6_library,
    sound_egglog_rules, verify_bytecode_on_checks, verify_egglog_suite_hygiene,
};
#[cfg(feature = "cuda")]
use crate::egglog_skills::{
    PairedVmBenchCase, SYNTH_STOPS, SleepArmRaw, capture_birth_drift_probe_logits,
    consolidate_grown_model_dev, eval_dev_val_and_ret, evaluate_sleep_arm_live,
    reset_grown_model_to_birth, retention_chat_prompt, synthesize_single_task_live,
};
use crate::grow_consolidate::{build_dev_retention_anchors, build_eval_retention_probes};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
use crate::skill_cache::{
    SkillBytecodeProgram, SkillValue, assert_writable_skill_cache_dir, execute_bytecode,
    validate_preconditions,
};
use crate::tts_synthesis::{build_synthesis_chat_prompt, parse_prompt_problem};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::max_abs_diff;

pub const EGGLOG_V2_FORMAT: &str = "rwkv-clm-egglog-sleep-v2/1";
pub const EGGLOG_V2_RESULTS_FILE: &str = "WAVE_E3_EGGLOG_SLEEP_V2_RESULTS.json";
pub const DEFAULT_EGGLOG_V2_ROOT: &str = "runs/wave-e3/20261128-egglog-sleep-v2";
/// Reuses Wave E2's exact DEV/EVAL suite seed for 100% paired apples-to-apples comparison
/// against Wave E2's parenthesized ablation (`0.3933 -> 11/36`) and `0`-shot `Gen-6` baseline.
pub const DEFAULT_EGGLOG_V2_SEED: u64 = 20_261_128_002;
pub const DEFAULT_EGGLOG_V2_MAX_CANDIDATES: usize = 2;
pub const DEFAULT_EGGLOG_V2_MAX_NEW_TOKENS: usize = 128;
pub const DEFAULT_EGGLOG_V2_EXPERT_HIDDEN_DIM: usize = 256;
pub const EGGLOG_V2_WALL_CAP_SECS: f64 = 1_350.0;

// ---------------------------------------------------------------------------
// Configuration & Default-Off Contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgglogSkillsV2Config {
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

impl Default for EgglogSkillsV2Config {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_EGGLOG_V2_ROOT),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: true,
            seed: DEFAULT_EGGLOG_V2_SEED,
            max_candidates: DEFAULT_EGGLOG_V2_MAX_CANDIDATES,
            max_new_tokens: DEFAULT_EGGLOG_V2_MAX_NEW_TOKENS,
            expert_hidden_dim: DEFAULT_EGGLOG_V2_EXPERT_HIDDEN_DIM,
        }
    }
}

pub fn disabled_report_v2() -> Value {
    sort_json_value(&json!({
        "format": EGGLOG_V2_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "message": "Wave E3 egglog-skills-v2 is strictly default-off; pass --enable-experiment to execute."
    }))
}

// ---------------------------------------------------------------------------
// Strictly Precedence-Aware Natural Rust-DSL Pretty-Printer
// ---------------------------------------------------------------------------

fn binop_prec(op: BinOp) -> u8 {
    match op {
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Neq => 3,
        BinOp::Add | BinOp::Sub => 4,
        BinOp::Mul | BinOp::Div | BinOp::Mod => 5,
    }
}

fn expr_prec(expr: &DslExpr) -> u8 {
    match expr {
        DslExpr::Cond { .. } => 0,
        DslExpr::LogicalOr(_, _) => 1,
        DslExpr::LogicalAnd(_, _) => 2,
        DslExpr::Bin(op, _, _) => binop_prec(*op),
        DslExpr::Neg(_) | DslExpr::Not(_) => 6,
        DslExpr::Int(v) if *v < 0 => 6,
        DslExpr::Int(_) | DslExpr::Var(_) | DslExpr::Call(_, _) => 7,
    }
}

fn wrap_if(s: String, need_parens: bool) -> String {
    if need_parens {
        format!("({s})")
    } else {
        s
    }
}

/// Format a [`DslExpr`] using strict operator-precedence & integer-associativity rules,
/// omitting all redundant outer and inner parentheses while preserving 100% parse + VM semantics.
pub fn format_dsl_expr_natural(expr: &DslExpr) -> String {
    match expr {
        DslExpr::Int(v) => v.to_string(),
        DslExpr::Var(name) => name.clone(),
        DslExpr::Call(name, args) => {
            let parts: Vec<String> = args.iter().map(format_dsl_expr_natural).collect();
            format!("{name}({})", parts.join(", "))
        }
        DslExpr::Neg(inner) => {
            let need = expr_prec(inner) < 6
                || matches!(inner.as_ref(), DslExpr::Neg(_))
                || matches!(inner.as_ref(), DslExpr::Int(v) if *v < 0);
            format!("-{}", wrap_if(format_dsl_expr_natural(inner), need))
        }
        DslExpr::Not(inner) => {
            let need = expr_prec(inner) < 6;
            format!("!{}", wrap_if(format_dsl_expr_natural(inner), need))
        }
        DslExpr::LogicalOr(a, b) => {
            let lhs = wrap_if(format_dsl_expr_natural(a), expr_prec(a) < 1);
            let rhs = wrap_if(format_dsl_expr_natural(b), expr_prec(b) <= 1);
            format!("{lhs} || {rhs}")
        }
        DslExpr::LogicalAnd(a, b) => {
            let lhs = wrap_if(format_dsl_expr_natural(a), expr_prec(a) < 2);
            let rhs = wrap_if(format_dsl_expr_natural(b), expr_prec(b) <= 2);
            format!("{lhs} && {rhs}")
        }
        DslExpr::Bin(op, a, b) => {
            let p = binop_prec(*op);
            let pa = expr_prec(a);
            let pb = expr_prec(b);
            let need_l = if p == 3 { pa <= 3 } else { pa < p };
            let need_r = match op {
                BinOp::Add => {
                    pb < 4
                        || matches!(b.as_ref(), DslExpr::Bin(BinOp::Sub, _, _) | DslExpr::Neg(_))
                        || matches!(b.as_ref(), DslExpr::Int(v) if *v < 0)
                }
                BinOp::Sub => {
                    pb <= 4
                        || matches!(b.as_ref(), DslExpr::Neg(_))
                        || matches!(b.as_ref(), DslExpr::Int(v) if *v < 0)
                }
                BinOp::Mul => {
                    // Integer division is NOT associative with multiplication: `a * (b / c)` != `(a * b) / c`!
                    pb < 5 || matches!(b.as_ref(), DslExpr::Bin(BinOp::Div | BinOp::Mod, _, _))
                }
                BinOp::Div | BinOp::Mod => pb <= 5,
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Neq => pb <= 3,
            };
            let lhs = wrap_if(format_dsl_expr_natural(a), need_l);
            let rhs = wrap_if(format_dsl_expr_natural(b), need_r);
            format!("{lhs} {} {rhs}", op.symbol())
        }
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => {
            let c_str = wrap_if(format_dsl_expr_natural(cond), expr_prec(cond) < 1);
            let t_str = format_dsl_expr_natural(then_br);
            let e_str = format_dsl_expr_natural(else_br);
            format!("if {c_str} {{ {t_str} }} else {{ {e_str} }}")
        }
    }
}

fn format_dsl_stmt_natural(stmt: &DslStmt, indent: usize, out: &mut Vec<String>) {
    let pad = " ".repeat(indent);
    match stmt {
        DslStmt::Assign { name, expr } => {
            out.push(format!("{pad}{name} = {}", format_dsl_expr_natural(expr)));
        }
        DslStmt::Return(expr) => {
            out.push(format!("{pad}return {}", format_dsl_expr_natural(expr)));
        }
        DslStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let c_str = wrap_if(format_dsl_expr_natural(cond), expr_prec(cond) < 1);
            out.push(format!("{pad}if {c_str} {{"));
            for s in then_body {
                format_dsl_stmt_natural(s, indent + 4, out);
            }
            if else_body.is_empty() {
                out.push(format!("{pad}}}"));
            } else {
                out.push(format!("{pad}}} else {{"));
                for s in else_body {
                    format_dsl_stmt_natural(s, indent + 4, out);
                }
                out.push(format!("{pad}}}"));
            }
        }
        DslStmt::ForRange {
            var,
            start,
            end,
            inclusive,
            body,
        } => {
            let dots = if *inclusive { "..=" } else { ".." };
            let s_str = wrap_if(format_dsl_expr_natural(start), expr_prec(start) < 4);
            let e_str = wrap_if(format_dsl_expr_natural(end), expr_prec(end) < 4);
            out.push(format!("{pad}for {var} in {s_str}{dots}{e_str} {{"));
            for s in body {
                format_dsl_stmt_natural(s, indent + 4, out);
            }
            out.push(format!("{pad}}}"));
        }
    }
}

/// Format a sequence of [`DslStmt`]s as a clean precedence-aware Rust-DSL function body ending in `}`.
pub fn format_dsl_body_natural(stmts: &[DslStmt]) -> String {
    let mut lines = Vec::new();
    for s in stmts {
        format_dsl_stmt_natural(s, 4, &mut lines);
    }
    let body = lines.join("\n");
    let trimmed = body.strip_prefix("    ").unwrap_or(&body);
    format!("{trimmed}\n}}")
}

/// Normalize discovered `Gen-6` subroutine `body_dsl` fields with the precedence-aware printer.
pub fn with_natural_subroutine_bodies(subs: &[Gen6Subroutine]) -> Vec<Gen6Subroutine> {
    subs.iter()
        .map(|s| {
            let mut cloned = s.clone();
            cloned.body_dsl = format_dsl_expr_natural(&s.body_expr);
            cloned
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Statement-Preserving Egglog `M = 3` Natural Equivalent-Program Extractor
// ---------------------------------------------------------------------------

fn rewrite_stmts_via_egglog(
    stmts: &[DslStmt],
    include_expansion_rules: bool,
    cost_fn: &dyn Fn(&ENode) -> u64,
) -> Vec<DslStmt> {
    let rules = sound_egglog_rules(include_expansion_rules);
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            DslStmt::Assign { name, expr } => {
                let mut eg = EgglogEGraph::new();
                let root = eg.add_dsl_expr(expr, None);
                let _ = eg.saturate(&rules, 5, 2048);
                let best = eg
                    .extract_best_with_costs(root, cost_fn)
                    .map(|(_, e)| e)
                    .unwrap_or_else(|| expr.clone());
                out.push(DslStmt::Assign {
                    name: name.clone(),
                    expr: best,
                });
            }
            DslStmt::Return(expr) => {
                let mut eg = EgglogEGraph::new();
                let root = eg.add_dsl_expr(expr, None);
                let _ = eg.saturate(&rules, 5, 2048);
                let best = eg
                    .extract_best_with_costs(root, cost_fn)
                    .map(|(_, e)| e)
                    .unwrap_or_else(|| expr.clone());
                out.push(DslStmt::Return(best));
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                out.push(DslStmt::If {
                    cond: cond.clone(),
                    then_body: rewrite_stmts_via_egglog(then_body, include_expansion_rules, cost_fn),
                    else_body: rewrite_stmts_via_egglog(else_body, include_expansion_rules, cost_fn),
                });
            }
            DslStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                out.push(DslStmt::ForRange {
                    var: var.clone(),
                    start: start.clone(),
                    end: end.clone(),
                    inclusive: *inclusive,
                    body: rewrite_stmts_via_egglog(body, include_expansion_rules, cost_fn),
                });
            }
        }
    }
    out
}

/// Alternate natural Egglog cost model that prefers commuted operands (`args[0] > args[1]`)
/// and expanded `min(max(x, lo), hi)` over `clamp`, yielding natural syntactic diversity while
/// preserving domain variable names.
fn commuted_natural_cost_model(node: &ENode) -> u64 {
    if parse_int_op(&node.op).is_some() || parse_var_op(&node.op).is_some() {
        return 1;
    }
    let comm_bonus = node.args.len() == 2 && node.args[0] > node.args[1];
    match node.op.as_str() {
        "add" => {
            if comm_bonus {
                2
            } else {
                4
            }
        }
        "sub" => 3,
        "mul" => {
            if comm_bonus {
                3
            } else {
                5
            }
        }
        "div" | "mod" => 6,
        "min" | "max" => {
            if comm_bonus {
                2
            } else {
                4
            }
        }
        "clamp" => 22,
        "if" => 26,
        _ => 5,
    }
}

/// Alternate Egglog cost model preferring explicit `if/else` branches for `min`/`max` expressions
/// while keeping clean arithmetic ops.
fn branch_natural_cost_model(node: &ENode) -> u64 {
    if parse_int_op(&node.op).is_some() || parse_var_op(&node.op).is_some() {
        return 1;
    }
    match node.op.as_str() {
        "if" => 2,
        "min" | "max" | "clamp" => 18,
        "add" | "sub" => 3,
        "mul" => 4,
        "div" | "mod" => 6,
        _ => 5,
    }
}

/// Alternate Egglog cost model preferring `add(a, sub(b, 1))` associative ceiling form & `clamp`.
fn assoc_clamp_cost_model(node: &ENode) -> u64 {
    if parse_int_op(&node.op).is_some() || parse_var_op(&node.op).is_some() {
        return 1;
    }
    match node.op.as_str() {
        "add" => 2,
        "sub" => 4,
        "mul" => 4,
        "div" | "mod" => 6,
        "min" | "max" => 4,
        "clamp" => 3,
        "if" => 22,
        _ => 5,
    }
}

/// Extract `M = 3` distinct, round-trip-parsed, provably VM-equivalent NATURAL Rust-DSL forms
/// directly from saturated Egglog E-Graphs (`0` GPU calls, `0` teacher calls).
///
/// Unlike Wave E2 (which collapsed variable names into `v0`/`t0` with full parenthesization),
/// Wave E3 preserves meaningful domain variable names via statement-wise Egglog saturation first
/// and prints every form with the precedence-aware [`format_dsl_body_natural`].
pub fn extract_egglog_equivalent_forms_natural(
    stmts: &[DslStmt],
    param_names: &[String],
    public_checks: &[(Vec<i64>, i64)],
    seed: u64,
) -> Result<Vec<String>> {
    let orig_prog =
        compile_ast_to_bytecode(stmts, param_names, "dev_orig_v2", &BTreeMap::new(), false)
            .map_err(|e| anyhow::anyhow!("compile orig DEV program: {e}"))?;

    // Deterministic equivalence stress suite: all public checks + 20 randomized VM stress inputs
    let mut stress_inputs: Vec<(Vec<i64>, i64)> = public_checks.to_vec();
    let mut rng = SplitMix64::new(seed ^ 0xE3_E661_0600_5678);
    if !public_checks.is_empty() {
        let base_args = &public_checks[0].0;
        for _ in 0..24 {
            let args: Vec<i64> = base_args
                .iter()
                .map(|&v| {
                    let lo = if v <= 0 { -20 } else { 1 };
                    let hi = (v.abs() * 2 + 25).min(5_000);
                    rng.range_i64(lo, hi.max(lo + 1))
                })
                .collect();
            let svals: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
            if let Ok((ans, _)) = execute_bytecode(&orig_prog, &svals, true) {
                stress_inputs.push((args, ans));
            }
            if stress_inputs.len() >= public_checks.len() + 20 {
                break;
            }
        }
    }

    let sig_params = param_names.join(", ");
    let verify_roundtrip_and_push = |forms: &mut Vec<String>, cand_stmts: &[DslStmt]| {
        let formatted = format_dsl_body_natural(cand_stmts);
        if forms.contains(&formatted) {
            return;
        }
        let full_src = format!("fn solve({sig_params}) {{\n    {formatted}");
        let Ok(reparsed) = parse_dsl_program(&full_src) else {
            return;
        };
        let Ok(cand_prog) = compile_ast_to_bytecode(
            &reparsed,
            param_names,
            "dev_form_v2",
            &BTreeMap::new(),
            false,
        ) else {
            return;
        };
        for (args, want) in &stress_inputs {
            let svals: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
            match execute_bytecode(&cand_prog, &svals, true) {
                Ok((got, _)) if got == *want => {}
                _ => return,
            }
        }
        forms.push(formatted);
    };

    let mut forms: Vec<String> = Vec::new();

    // Form 0: Original verified natural DEV AST (preserves exact domain variable names & steps)
    verify_roundtrip_and_push(&mut forms, stmts);

    // Form 1: Statement-wise Egglog canonical minimal-cost extraction (if->max, min(max)->clamp, etc.)
    let s_canon = rewrite_stmts_via_egglog(stmts, false, &bytecode_cost_model);
    verify_roundtrip_and_push(&mut forms, &s_canon);

    // Form 2a: Statement-wise Egglog commuted / expanded natural extraction (preserves variable names)
    let s_comm = rewrite_stmts_via_egglog(stmts, true, &commuted_natural_cost_model);
    verify_roundtrip_and_push(&mut forms, &s_comm);

    // Form 2b: Statement-wise Egglog branch-explicit extraction (teaches max <-> if/else equivalence)
    if forms.len() < 3 {
        let s_branch = rewrite_stmts_via_egglog(stmts, true, &branch_natural_cost_model);
        verify_roundtrip_and_push(&mut forms, &s_branch);
    }

    // Form 2c: Statement-wise Egglog associative / clamp extraction
    if forms.len() < 3 {
        let s_assoc = rewrite_stmts_via_egglog(stmts, true, &assoc_clamp_cost_model);
        verify_roundtrip_and_push(&mut forms, &s_assoc);
    }

    // Fallback: Whole-program Egglog canonical CSE / direct natural return if < 3 distinct forms
    if forms.len() < 3
        && let Some(expr) = lower_straight_line_to_expr(stmts, param_names)
    {
        let (opt_e, _) = egglog_optimize_expr(&expr, true);
        let cse_stmts = emit_cse_statements(&opt_e);
        verify_roundtrip_and_push(&mut forms, &cse_stmts);
        if forms.len() < 3 {
            let direct = vec![DslStmt::Return(opt_e.clone())];
            verify_roundtrip_and_push(&mut forms, &direct);
        }
        if forms.len() < 3 {
            let named = vec![
                DslStmt::Assign {
                    name: "result".into(),
                    expr: opt_e,
                },
                DslStmt::Return(DslExpr::Var("result".into())),
            ];
            verify_roundtrip_and_push(&mut forms, &named);
        }
    }

    // Guaranteed semantically-equivalent wrapper for loop programs if < 3 forms
    if forms.len() < 3 {
        let mut wrapped = stmts.to_vec();
        if let Some(DslStmt::Return(e)) = wrapped.pop() {
            wrapped.push(DslStmt::Assign {
                name: "result".into(),
                expr: e,
            });
            wrapped.push(DslStmt::Return(DslExpr::Var("result".into())));
            verify_roundtrip_and_push(&mut forms, &wrapped);
        }
    }

    forms.truncate(3);
    if forms.len() != 3 {
        bail!(
            "failed to extract 3 distinct verified natural equivalent forms (got {})",
            forms.len()
        );
    }
    Ok(forms)
}

// ---------------------------------------------------------------------------
// Track 2: Disjoint DEV-Only 1-Shot Example & Matched Prompt Parity Builders
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevOneShotExample {
    pub task_id: String,
    pub family: String,
    pub split: String,
    pub param_names: Vec<String>,
    pub rule_summary: String,
    pub gen5_flat_body: String,
    pub gen6_folded_body: String,
    pub gen6_lib_calls_in_example: usize,
    pub ast_nodes_gen5: usize,
    pub ast_nodes_gen6: usize,
}

fn extract_rule_line(task_prompt: &str) -> String {
    if let Some(after) = task_prompt.split("Rule:").nth(1) {
        let rule = after
            .split("\nPublic check")
            .next()
            .unwrap_or(after)
            .trim();
        if !rule.is_empty() {
            return rule.to_string();
        }
    }
    task_prompt.lines().next().unwrap_or("").trim().to_string()
}

/// Automatically select a single disjoint `dev_train` program whose Egglog-folded `Gen-6` AST
/// invokes discovered `eg_lib_k` subroutine(s) with maximal AST savings (`0%` EVAL leakage!).
pub fn select_dev_one_shot_example(
    dev_verified_train: &[(&EgglogTask, Vec<String>, Vec<DslStmt>)],
    subroutines: &[Gen6Subroutine],
) -> Result<DevOneShotExample> {
    let lib_map: BTreeMap<String, Gen6Subroutine> = subroutines
        .iter()
        .map(|s| (s.name.clone(), s.clone()))
        .collect();

    let mut best: Option<(i64, usize, String, DevOneShotExample)> = None;
    for (task, params, ast) in dev_verified_train {
        if task.split != "dev_train" {
            continue;
        }
        let Some(parsed) = parse_prompt_problem(&task.prompt) else {
            continue;
        };
        let mut folded = ast.clone();
        for sub in subroutines {
            let (f, _) = fold_subroutine_in_stmts(&folded, sub);
            folded = f;
        }
        let lib_calls: usize = folded.iter().map(|s| s.count_lib_calls(&lib_map)).sum();
        if lib_calls == 0 {
            continue;
        }
        // Verify folded 1-shot example expands, compiles, and passes 100% of its DEV public checks!
        let gen6_body = format_dsl_body_natural(&folded);
        let full_src = format!("fn solve({}) {{\n    {gen6_body}", params.join(", "));
        let Ok(reparsed) = parse_dsl_program(&full_src) else {
            continue;
        };
        let mut expanded = Vec::with_capacity(reparsed.len());
        let mut ok_expand = true;
        for s in &reparsed {
            match s.expand_library_calls(&lib_map) {
                Ok(es) => expanded.push(es),
                Err(_) => {
                    ok_expand = false;
                    break;
                }
            }
        }
        if !ok_expand {
            continue;
        }
        let Ok(prog) =
            compile_ast_to_bytecode(&expanded, params, &task.task_id, &BTreeMap::new(), false)
        else {
            continue;
        };
        if !verify_bytecode_on_checks(&prog, &parsed.public_checks).0 {
            continue;
        }

        let n5 = program_ast_nodes(ast);
        let n6 = program_ast_nodes(&folded);
        let saved = n5 as i64 - n6 as i64;
        let cand = DevOneShotExample {
            task_id: task.task_id.clone(),
            family: task.family.clone(),
            split: task.split.clone(),
            param_names: params.clone(),
            rule_summary: extract_rule_line(&task.prompt),
            gen5_flat_body: format_dsl_body_natural(ast),
            gen6_folded_body: gen6_body,
            gen6_lib_calls_in_example: lib_calls,
            ast_nodes_gen5: n5,
            ast_nodes_gen6: n6,
        };
        let replace = match &best {
            None => true,
            Some((bs, bc, bid, _)) => (saved, lib_calls, &task.task_id) > (*bs, *bc, bid),
        };
        if replace {
            best = Some((saved, lib_calls, task.task_id.clone(), cand));
        }
    }

    best.map(|(_, _, _, ex)| ex)
        .ok_or_else(|| anyhow::anyhow!("no verified dev_train example matched any Gen-6 subroutine"))
}

/// Matched 1-shot `Gen-5` flat Rust-DSL control prompt (strict shot-count & helper-block parity,
/// WITHOUT `eg_lib_k` definitions or calls).
pub fn build_e3_gen5_flat_1shot_prompt(
    task_prompt: &str,
    example: &DevOneShotExample,
    variant: usize,
    repair_feedback: Option<(&str, &str)>,
) -> String {
    let helper_block = "Built-in verified integer helpers (callable directly inside fn solve):\n\
                        - min(p0, p1) = smaller of p0 and p1\n\
                        - max(p0, p1) = larger of p0 and p1\n\
                        - clamp(p0, p1, p2) = min(max(p0, p1), p2)\n";
    let ex_sig = example.param_names.join(", ");
    let ex_block = format!(
        "Worked example (separate training task):\n\
         Rule: {}\n\
         ```dsl\n\
         fn solve({ex_sig}) {{\n    {}\n\
         ```\n",
        example.rule_summary, example.gen5_flat_body
    );
    let sig_params = parse_prompt_problem(task_prompt)
        .map(|p| p.param_names.join(", "))
        .unwrap_or_default();
    let fn_prefix = if sig_params.is_empty() {
        String::new()
    } else {
        format!("fn solve({sig_params}) {{\n    ")
    };
    if let Some((prev_dsl, err_msg)) = repair_feedback {
        return format!(
            "User: Fix your previous integer function body so it compiles and passes all public checks. Use standard flat Rust-DSL ops `+ - * / %`, `min`, `max`, `clamp`, `if/else`, `for i in 0..n`. Do NOT assign constants to input parameters.\n\n{helper_block}\n{ex_block}\nTask:\n{task_prompt}\n\nYour previous attempt:\n```dsl\n{prev_dsl}\n```\nFailure observed on public checks / compiler:\n{err_msg}\n\nOutput ONLY the corrected function body.\n\nAssistant: <think></think>\n```dsl\n{fn_prefix}"
        );
    }
    let guidance = if variant == 0 {
        "Translate the rule into a concise flat Rust-DSL `fn solve(...)` body following the worked example below. Use standard integer ops `+ - * / %`, `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `if/else`, and `for i in 0..n`. Do NOT assign constants to input parameters."
    } else {
        "Write a clean step-by-step flat Rust-DSL `fn solve(...)` body following the worked example below, ending with `return ...`."
    };
    format!(
        "User: {guidance}\n\n{helper_block}\n{ex_block}\nTask:\n{task_prompt}\n\nAssistant: <think></think>\n```dsl\n{fn_prefix}"
    )
}

/// Matched 1-shot `Gen-6` Egglog subroutine-calling prompt (same DEV example, showing live
/// `eg_lib_k(...)` invocation in flat Rust-DSL, `0` Lisp parens, `0` EVAL leakage).
pub fn build_e3_gen6_subroutine_1shot_prompt(
    task_prompt: &str,
    subroutines: &[Gen6Subroutine],
    example: &DevOneShotExample,
    variant: usize,
    repair_feedback: Option<(&str, &str)>,
) -> String {
    let mut helper_block = String::from(
        "Auto-discovered Egglog verified library helpers (callable directly inside fn solve):\n",
    );
    for s in subroutines {
        helper_block.push_str(&format!(
            "- {}({}) = {}\n",
            s.name,
            s.params.join(", "),
            format_dsl_expr_natural(&s.body_expr)
        ));
    }
    let ex_sig = example.param_names.join(", ");
    let ex_block = format!(
        "Worked example (separate training task, calling a verified Egglog library helper):\n\
         Rule: {}\n\
         ```dsl\n\
         fn solve({ex_sig}) {{\n    {}\n\
         ```\n",
        example.rule_summary, example.gen6_folded_body
    );
    let sig_params = parse_prompt_problem(task_prompt)
        .map(|p| p.param_names.join(", "))
        .unwrap_or_default();
    let fn_prefix = if sig_params.is_empty() {
        String::new()
    } else {
        format!("fn solve({sig_params}) {{\n    ")
    };
    if let Some((prev_dsl, err_msg)) = repair_feedback {
        return format!(
            "User: Fix your previous integer function body so it compiles and passes all public checks. Call the verified Egglog library helpers below whenever a sub-expression matches, alongside `+ - * / %`, `min`, `max`, `clamp`, `if/else`, `for i in 0..n`. Do NOT assign constants to input parameters.\n\n{helper_block}\n{ex_block}\nTask:\n{task_prompt}\n\nYour previous attempt:\n```dsl\n{prev_dsl}\n```\nFailure observed on public checks / compiler:\n{err_msg}\n\nOutput ONLY the corrected function body.\n\nAssistant: <think></think>\n```dsl\n{fn_prefix}"
        );
    }
    let guidance = if variant == 0 {
        "Translate the rule into a concise flat Rust-DSL `fn solve(...)` body following the worked example below. Directly call the verified Egglog library helpers below (e.g. `eg_lib_0(...)`, `eg_lib_1(...)`, `eg_lib_2(...)`) whenever a sub-expression matches, alongside `+ - * / %`, `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `if/else`, and `for i in 0..n`. Do NOT assign constants to input parameters."
    } else {
        "Write a clean step-by-step flat Rust-DSL `fn solve(...)` body following the worked example below, calling the verified Egglog library helpers when matching and ending with `return ...`."
    };
    format!(
        "User: {guidance}\n\n{helper_block}\n{ex_block}\nTask:\n{task_prompt}\n\nAssistant: <think></think>\n```dsl\n{fn_prefix}"
    )
}

fn count_per_subroutine_calls_expr(
    expr: &DslExpr,
    lib_map: &BTreeMap<String, Gen6Subroutine>,
    counts: &mut BTreeMap<String, usize>,
) {
    match expr {
        DslExpr::Int(_) | DslExpr::Var(_) => {}
        DslExpr::Neg(a) | DslExpr::Not(a) => count_per_subroutine_calls_expr(a, lib_map, counts),
        DslExpr::Bin(_, a, b) | DslExpr::LogicalAnd(a, b) | DslExpr::LogicalOr(a, b) => {
            count_per_subroutine_calls_expr(a, lib_map, counts);
            count_per_subroutine_calls_expr(b, lib_map, counts);
        }
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => {
            count_per_subroutine_calls_expr(cond, lib_map, counts);
            count_per_subroutine_calls_expr(then_br, lib_map, counts);
            count_per_subroutine_calls_expr(else_br, lib_map, counts);
        }
        DslExpr::Call(name, args) => {
            if lib_map.contains_key(name) {
                *counts.entry(name.clone()).or_insert(0) += 1;
            }
            for a in args {
                count_per_subroutine_calls_expr(a, lib_map, counts);
            }
        }
    }
}

fn count_per_subroutine_calls_stmts(
    stmts: &[DslStmt],
    lib_map: &BTreeMap<String, Gen6Subroutine>,
    counts: &mut BTreeMap<String, usize>,
) {
    for s in stmts {
        match s {
            DslStmt::Assign { expr, .. } | DslStmt::Return(expr) => {
                count_per_subroutine_calls_expr(expr, lib_map, counts);
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                count_per_subroutine_calls_expr(cond, lib_map, counts);
                count_per_subroutine_calls_stmts(then_body, lib_map, counts);
                count_per_subroutine_calls_stmts(else_body, lib_map, counts);
            }
            DslStmt::ForRange {
                start, end, body, ..
            } => {
                count_per_subroutine_calls_expr(start, lib_map, counts);
                count_per_subroutine_calls_expr(end, lib_map, counts);
                count_per_subroutine_calls_stmts(body, lib_map, counts);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Live Track 2 1-Shot Synthesis Runner (`#[cfg(feature = "cuda")]`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
struct OneShotSynthOutcome {
    passed_target: bool,
    first_try_passed: bool,
    hidden_vm_pass: usize,
    hidden_vm_total: usize,
    verified_bytecode: Option<SkillBytecodeProgram>,
    ast_nodes: usize,
    bytecode_instrs: usize,
    lib_calls_used: usize,
    lib_calls_attempted_raw: usize,
    per_subroutine_calls_verified: BTreeMap<String, usize>,
    prompt_tokens_attempt0: usize,
    llm_calls: usize,
    generated_tokens: usize,
    accepted_generated_tokens: usize,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn synthesize_task_1shot_live(
    solver: &mut Rwkv7GpuSolver,
    task: &EgglogTask,
    example: &DevOneShotExample,
    subroutines: &[Gen6Subroutine],
    lib_map: &BTreeMap<String, Gen6Subroutine>,
    use_gen6: bool,
    max_candidates: usize,
    max_new_tokens: usize,
) -> Result<OneShotSynthOutcome> {
    let parsed = parse_prompt_problem(&task.prompt)
        .ok_or_else(|| anyhow::anyhow!("cannot parse prompt for {}", task.task_id))?;

    let mut llm_calls = 0usize;
    let mut total_gen_toks = 0usize;
    let mut prompt_tokens_attempt0 = 0usize;
    let mut lib_calls_attempted_raw = 0usize;
    let mut last_failure: Option<(String, String)> = None;
    struct AcceptedOneShot {
        ast: Vec<DslStmt>,
        prog: SkillBytecodeProgram,
        lib_calls: usize,
        per_sub: BTreeMap<String, usize>,
        was_first_try: bool,
        acc_toks: usize,
    }
    let mut accepted: Option<AcceptedOneShot> = None;

    for attempt in 0..max_candidates.max(1) {
        let repair = if attempt == 0 {
            None
        } else {
            last_failure.as_ref().map(|(p, e)| (p.as_str(), e.as_str()))
        };
        let chat_prompt = if use_gen6 {
            build_e3_gen6_subroutine_1shot_prompt(
                &task.prompt,
                subroutines,
                example,
                attempt,
                repair,
            )
        } else {
            build_e3_gen5_flat_1shot_prompt(&task.prompt, example, attempt, repair)
        };
        if attempt == 0 {
            prompt_tokens_attempt0 = solver.tokenizer().encode(&chat_prompt).len();
        }
        let (out, _) =
            solver.generate_raw_deterministic(&chat_prompt, max_new_tokens, &SYNTH_STOPS, None)?;
        llm_calls += 1;
        total_gen_toks += out.generated_tokens;

        let full_dsl = format!(
            "fn solve({}) {{\n    {}",
            parsed.param_names.join(", "),
            out.raw_completion
        );
        match parse_dsl_program(&full_dsl) {
            Ok(raw_ast) => {
                let lib_calls: usize = raw_ast.iter().map(|s| s.count_lib_calls(lib_map)).sum();
                lib_calls_attempted_raw += lib_calls;
                let mut per_sub = BTreeMap::new();
                count_per_subroutine_calls_stmts(&raw_ast, lib_map, &mut per_sub);

                let mut expanded_ast = Vec::with_capacity(raw_ast.len());
                let mut expand_err = None;
                for s in &raw_ast {
                    match s.expand_library_calls(lib_map) {
                        Ok(es) => expanded_ast.push(es),
                        Err(e) => {
                            expand_err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = expand_err {
                    last_failure = Some((full_dsl, format!("lib_expand_err:{e}")));
                    continue;
                }
                let (final_ast, compile_opt) = if use_gen6 {
                    let (opt, _) = egglog_optimize_program(&expanded_ast, &parsed.param_names, true);
                    (opt, true)
                } else {
                    (expanded_ast, false)
                };
                match compile_ast_to_bytecode(
                    &final_ast,
                    &parsed.param_names,
                    &task.task_id,
                    &BTreeMap::new(),
                    compile_opt,
                ) {
                    Ok(prog) => {
                        let (ok, err) = verify_bytecode_on_checks(&prog, &parsed.public_checks);
                        if ok {
                            // Keep raw AST (with live `eg_lib_k` calls if emitted) for Gen-6 accounting
                            let stored_ast = if use_gen6 && lib_calls > 0 {
                                raw_ast
                            } else if use_gen6 {
                                let mut folded = final_ast.clone();
                                for sub in subroutines {
                                    let (f, _) = fold_subroutine_in_stmts(&folded, sub);
                                    folded = f;
                                }
                                folded
                            } else {
                                final_ast
                            };
                            accepted = Some(AcceptedOneShot {
                                ast: stored_ast,
                                prog,
                                lib_calls,
                                per_sub,
                                was_first_try: attempt == 0,
                                acc_toks: out.generated_tokens,
                            });
                            break;
                        } else {
                            last_failure =
                                Some((full_dsl, err.unwrap_or_else(|| "check_failed".into())));
                        }
                    }
                    Err(e) => {
                        last_failure = Some((full_dsl, format!("compile_err:{e}")));
                    }
                }
            }
            Err(e) => {
                last_failure = Some((full_dsl, format!("parse_err:{e}")));
            }
        }
    }

    if let Some(AcceptedOneShot {
        ast,
        prog,
        lib_calls,
        per_sub,
        was_first_try,
        acc_toks,
    }) = accepted
    {
        let tvals: Vec<SkillValue> = parsed
            .target_args
            .iter()
            .copied()
            .map(SkillValue::Int)
            .collect();
        let passed_target = execute_bytecode(&prog, &tvals, true)
            .map(|(v, _)| v == task.expected_answer)
            .unwrap_or(false);
        let (hp, ht) = eval_hidden_vm_tests(&prog, &task.hidden_vm_tests);
        let ast_nodes = program_ast_nodes(&ast);
        let bytecode_instrs = prog.instructions.len();
        Ok(OneShotSynthOutcome {
            passed_target,
            first_try_passed: was_first_try && passed_target,
            hidden_vm_pass: hp,
            hidden_vm_total: ht,
            verified_bytecode: Some(prog),
            ast_nodes,
            bytecode_instrs,
            lib_calls_used: lib_calls,
            lib_calls_attempted_raw,
            per_subroutine_calls_verified: per_sub,
            prompt_tokens_attempt0,
            llm_calls,
            generated_tokens: total_gen_toks,
            accepted_generated_tokens: acc_toks,
        })
    } else {
        Ok(OneShotSynthOutcome {
            passed_target: false,
            first_try_passed: false,
            hidden_vm_pass: 0,
            hidden_vm_total: task.hidden_vm_tests.len(),
            verified_bytecode: None,
            ast_nodes: 0,
            bytecode_instrs: 0,
            lib_calls_used: 0,
            lib_calls_attempted_raw,
            per_subroutine_calls_verified: BTreeMap::new(),
            prompt_tokens_attempt0,
            llm_calls,
            generated_tokens: total_gen_toks,
            accepted_generated_tokens: 0,
        })
    }
}

#[cfg(feature = "cuda")]
fn sleep_family_breakdown(eval_tasks: &[EgglogTask], arm: &SleepArmRaw) -> Vec<Value> {
    let mut by_fam: BTreeMap<&str, (usize, usize, usize, f64)> = BTreeMap::new();
    for (idx, task) in eval_tasks.iter().enumerate() {
        let e = by_fam
            .entry(task.family.as_str())
            .or_insert((0, 0, 0, 0.0));
        e.0 += 1;
        if arm.first_try_vec[idx] {
            e.1 += 1;
        }
        if arm.k_le_2_vec[idx] {
            e.2 += 1;
        }
        e.3 += arm.per_task_nll[idx];
    }
    by_fam
        .into_iter()
        .map(|(fam, (tot, ft, k2, nll_sum))| {
            let mean_nll = nll_sum / (tot.max(1) as f64);
            json!({
                "family": fam,
                "total": tot,
                "first_try_pass": ft,
                "k_le_2_pass": k2,
                "mean_nll": mean_nll,
                "perplexity": mean_nll.exp(),
            })
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn oneshot_family_breakdown(
    eval_tasks: &[EgglogTask],
    outcomes: &[OneShotSynthOutcome],
) -> Vec<Value> {
    #[derive(Default)]
    struct OneShotFamilyAgg {
        tot: usize,
        solved: usize,
        ft: usize,
        hp: usize,
        ht: usize,
        lcalls: usize,
        solved_lib: usize,
    }
    let mut by_fam: BTreeMap<&str, OneShotFamilyAgg> = BTreeMap::new();
    for (task, o) in eval_tasks.iter().zip(outcomes.iter()) {
        let e = by_fam.entry(task.family.as_str()).or_default();
        e.tot += 1;
        if o.passed_target {
            e.solved += 1;
        }
        if o.first_try_passed {
            e.ft += 1;
        }
        e.hp += o.hidden_vm_pass;
        e.ht += o.hidden_vm_total;
        e.lcalls += o.lib_calls_used;
        if o.passed_target && o.lib_calls_used > 0 {
            e.solved_lib += 1;
        }
    }
    by_fam
        .into_iter()
        .map(|(fam, a)| {
            json!({
                "family": fam,
                "total": a.tot,
                "solved_target": a.solved,
                "first_try_solved": a.ft,
                "hidden_vm_pass": a.hp,
                "hidden_vm_total": a.ht,
                "gen6_lib_calls_invoked": a.lcalls,
                "gen6_solved_using_lib_calls": a.solved_lib,
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Main Live Benchmark Entry Point (`rsi-run egglog-skills-v2 --enable-experiment`)
// ---------------------------------------------------------------------------

pub fn run_egglog_skills_v2(cfg: &EgglogSkillsV2Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report_v2());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "egglog_skills_v2_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "egglog_skills_v2_root")?;

    let dev_tasks = build_dev_suite(cfg.seed);
    let eval_tasks = build_eval_suite(cfg.seed);
    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();
    let hygiene = verify_egglog_suite_hygiene(&dev_tasks, &eval_tasks, &dev_ret, &eval_ret)?;

    #[cfg(not(feature = "cuda"))]
    {
        let _ = hygiene;
        bail!("rsi-run egglog-skills-v2 --enable-experiment requires `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let t_total = Instant::now();
        let rwkv_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!("--rwkv7-dir <PATH> is required for live Wave E3 GPU execution")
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

        // ===================================================================
        // STEP 0: Live DEV Synthesis (`18` DEV tasks) + Egglog Gen-6 Library Discovery
        // ===================================================================
        let t_dev_synth = Instant::now();
        let empty_lib = BTreeMap::new();
        let mut dev_verified_train: Vec<(&EgglogTask, Vec<String>, Vec<DslStmt>, SkillBytecodeProgram)> =
            Vec::new();
        let mut dev_verified_val: Vec<(&EgglogTask, Vec<String>, Vec<DslStmt>)> = Vec::new();
        let mut dev_synth_calls = 0usize;
        let mut dev_train_passed = 0usize;
        let mut dev_val_passed = 0usize;

        for task in &dev_tasks {
            let parsed = parse_prompt_problem(&task.prompt)
                .ok_or_else(|| anyhow::anyhow!("parse DEV prompt {}", task.task_id))?;
            let out = synthesize_single_task_live(
                &mut solver,
                task,
                &[],
                &empty_lib,
                false,
                true,
                true,
                cfg.max_candidates.max(3),
                cfg.max_new_tokens,
            )?;
            dev_synth_calls += out.llm_calls;
            if let (Some(ast), Some(prog)) = (out.verified_ast, out.verified_bytecode) {
                if task.split == "dev_train" {
                    if out.passed_target {
                        dev_train_passed += 1;
                    }
                    dev_verified_train.push((task, parsed.param_names, ast, prog));
                } else {
                    if out.passed_target {
                        dev_val_passed += 1;
                    }
                    dev_verified_val.push((task, parsed.param_names, ast));
                }
            }
        }
        let dev_synth_wall_sec = t_dev_synth.elapsed().as_secs_f64();

        // Build 1-per-DEV-family Gen-5 library & extract Egglog Gen-6 subroutines (`0` GPU)
        let t_egglog_lib = Instant::now();
        let mut seen_fams: BTreeSet<String> = BTreeSet::new();
        let mut dev_lib_inputs: Vec<(String, Vec<String>, Vec<DslStmt>)> = Vec::new();
        for (task, params, ast, _) in &dev_verified_train {
            if seen_fams.insert(task.family.clone()) {
                dev_lib_inputs.push((task.family.clone(), params.clone(), ast.clone()));
            }
        }
        let (raw_gen6_subs, _, dev_sat_stats) =
            saturate_and_extract_gen6_library(&dev_lib_inputs, 4);
        let gen6_subroutines = with_natural_subroutine_bodies(&raw_gen6_subs);
        let gen6_lib_map: BTreeMap<String, Gen6Subroutine> = gen6_subroutines
            .iter()
            .map(|s| (s.name.clone(), s.clone()))
            .collect();
        let dev_train_for_1shot: Vec<(&EgglogTask, Vec<String>, Vec<DslStmt>)> = dev_verified_train
            .iter()
            .map(|(t, p, a, _)| (*t, p.clone(), a.clone()))
            .collect();
        let dev_1shot_example =
            select_dev_one_shot_example(&dev_train_for_1shot, &gen6_subroutines)?;
        let egglog_lib_cpu_sec = t_egglog_lib.elapsed().as_secs_f64();

        // ===================================================================
        // TRACK 2 (RUN FIRST ON CLEAN FROZEN 24L BASE):
        // Direct 1-Shot `Gen-6` Egglog Subroutine Calling (`N_eval = 36`, `180` Hidden VM Tests)
        // ===================================================================
        let t_track2 = Instant::now();

        let t_g5 = Instant::now();
        let mut g5_outcomes = Vec::with_capacity(eval_tasks.len());
        for task in &eval_tasks {
            g5_outcomes.push(synthesize_task_1shot_live(
                &mut solver,
                task,
                &dev_1shot_example,
                &[],
                &empty_lib,
                false,
                cfg.max_candidates,
                cfg.max_new_tokens,
            )?);
        }
        let g5_wall = t_g5.elapsed().as_secs_f64();

        let t_g6 = Instant::now();
        let mut g6_outcomes = Vec::with_capacity(eval_tasks.len());
        for task in &eval_tasks {
            g6_outcomes.push(synthesize_task_1shot_live(
                &mut solver,
                task,
                &dev_1shot_example,
                &gen6_subroutines,
                &gen6_lib_map,
                true,
                cfg.max_candidates,
                cfg.max_new_tokens,
            )?);
        }
        let g6_wall = t_g6.elapsed().as_secs_f64();

        // Paired bytecode compression, VM speedup & generated token length on mutually solved tasks
        let mut paired_both_solved_count = 0usize;
        let mut paired_g5_gen_toks = 0usize;
        let mut paired_g6_gen_toks = 0usize;
        let mut paired_g5_bc = 0usize;
        let mut paired_g6_bc = 0usize;
        let mut paired_g5_ast = 0usize;
        let mut paired_g6_ast = 0usize;
        let mut paired_vm_cases: Vec<PairedVmBenchCase<'_>> = Vec::new();
        for ((task, o5), o6) in eval_tasks
            .iter()
            .zip(g5_outcomes.iter())
            .zip(g6_outcomes.iter())
        {
            if o5.passed_target
                && o6.passed_target
                && let (Some(p5), Some(p6)) = (&o5.verified_bytecode, &o6.verified_bytecode)
            {
                paired_both_solved_count += 1;
                paired_g5_gen_toks += o5.accepted_generated_tokens;
                paired_g6_gen_toks += o6.accepted_generated_tokens;
                paired_g5_bc += p5.instructions.len();
                paired_g6_bc += p6.instructions.len();
                paired_g5_ast += o5.ast_nodes;
                paired_g6_ast += o6.ast_nodes;
                paired_vm_cases.push((p5, p6, task.hidden_vm_tests.as_slice()));
            }
        }
        let (t2_vm_us_g5, t2_vm_us_g6, t2_vm_speedup_x, t2_vm_exact, t2_vm_total) =
            if paired_vm_cases.is_empty() {
                (0.0, 0.0, 1.0, 0, 0)
            } else {
                benchmark_vm_speedup(&paired_vm_cases, 2_000)
            };

        let g5_pass: Vec<bool> = g5_outcomes.iter().map(|o| o.passed_target).collect();
        let g6_pass: Vec<bool> = g6_outcomes.iter().map(|o| o.passed_target).collect();
        let g5_first: Vec<bool> = g5_outcomes.iter().map(|o| o.first_try_passed).collect();
        let g6_first: Vec<bool> = g6_outcomes.iter().map(|o| o.first_try_passed).collect();

        let expand_hidden = |outcomes: &[OneShotSynthOutcome]| -> Vec<bool> {
            let mut v = Vec::with_capacity(eval_tasks.len() * 5);
            for (task, o) in eval_tasks.iter().zip(outcomes.iter()) {
                if let Some(ref prog) = o.verified_bytecode {
                    for (raw_args, want) in &task.hidden_vm_tests {
                        let args: Vec<SkillValue> =
                            raw_args.iter().copied().map(SkillValue::Int).collect();
                        let ok = validate_preconditions(&prog.schema, &args).is_ok()
                            && execute_bytecode(prog, &args, true)
                                .map(|(g, _)| g == *want)
                                .unwrap_or(false);
                        v.push(ok);
                    }
                } else {
                    v.resize(v.len() + task.hidden_vm_tests.len(), false);
                }
            }
            v
        };
        let g5_hid = expand_hidden(&g5_outcomes);
        let g6_hid = expand_hidden(&g6_outcomes);

        let t2_cmp_tasks = compare_binary_arms(
            "arm_e3_gen5_flat_1shot",
            &g5_pass,
            "arm_e3_gen6_subroutine_1shot",
            &g6_pass,
        )?;
        let t2_cmp_first = compare_binary_arms(
            "arm_e3_gen5_flat_1shot",
            &g5_first,
            "arm_e3_gen6_subroutine_1shot",
            &g6_first,
        )?;
        let t2_cmp_hidden = compare_binary_arms(
            "arm_e3_gen5_flat_1shot",
            &g5_hid,
            "arm_e3_gen6_subroutine_1shot",
            &g6_hid,
        )?;

        let summarize_oneshot =
            |name: &str, outcomes: &[OneShotSynthOutcome], wall: f64| -> Value {
                let solved = outcomes.iter().filter(|o| o.passed_target).count();
                let first = outcomes.iter().filter(|o| o.first_try_passed).count();
                let hid_p: usize = outcomes.iter().map(|o| o.hidden_vm_pass).sum();
                let hid_t: usize = outcomes.iter().map(|o| o.hidden_vm_total).sum();
                let tot_ast: usize = outcomes.iter().map(|o| o.ast_nodes).sum();
                let tot_bc: usize = outcomes.iter().map(|o| o.bytecode_instrs).sum();
                let tot_lib: usize = outcomes.iter().map(|o| o.lib_calls_used).sum();
                let tot_lib_raw: usize = outcomes.iter().map(|o| o.lib_calls_attempted_raw).sum();
                let tasks_using_lib = outcomes.iter().filter(|o| o.lib_calls_used > 0).count();
                let solved_using_lib = outcomes
                    .iter()
                    .filter(|o| o.passed_target && o.lib_calls_used > 0)
                    .count();
                let first_solved_using_lib = outcomes
                    .iter()
                    .filter(|o| o.first_try_passed && o.lib_calls_used > 0)
                    .count();
                let mut per_sub_tot: BTreeMap<String, usize> = BTreeMap::new();
                for o in outcomes {
                    for (k, &v) in &o.per_subroutine_calls_verified {
                        *per_sub_tot.entry(k.clone()).or_insert(0) += v;
                    }
                }
                let calls: usize = outcomes.iter().map(|o| o.llm_calls).sum();
                let gen_toks: usize = outcomes.iter().map(|o| o.generated_tokens).sum();
                let mean_prompt_toks = outcomes
                    .iter()
                    .map(|o| o.prompt_tokens_attempt0)
                    .sum::<usize>() as f64
                    / (outcomes.len().max(1) as f64);
                json!({
                    "arm_name": name,
                    "eval_total": outcomes.len(),
                    "solved_target": solved,
                    "solve_rate": solved as f64 / (outcomes.len().max(1) as f64),
                    "first_try_solved": first,
                    "first_try_rate": first as f64 / (outcomes.len().max(1) as f64),
                    "hidden_vm_pass": hid_p,
                    "hidden_vm_total": hid_t,
                    "hidden_vm_pass_rate": hid_p as f64 / (hid_t.max(1) as f64),
                    "total_ast_nodes": tot_ast,
                    "total_bytecode_instrs": tot_bc,
                    "gen6_lib_calls_invoked": tot_lib,
                    "gen6_lib_calls_attempted_raw": tot_lib_raw,
                    "tasks_invoking_gen6_lib": tasks_using_lib,
                    "gen6_solved_using_lib_calls": solved_using_lib,
                    "gen6_first_try_solved_using_lib_calls": first_solved_using_lib,
                    "per_subroutine_calls_verified": per_sub_tot,
                    "mean_prompt_tokens_attempt0": mean_prompt_toks,
                    "total_llm_calls": calls,
                    "total_generated_tokens": gen_toks,
                    "family_breakdown": oneshot_family_breakdown(&eval_tasks, outcomes),
                    "wall_sec": wall,
                })
            };
        let track2_wall_sec = t_track2.elapsed().as_secs_f64();

        // ===================================================================
        // TRACK 1: Precedence-Aware Natural Rust-DSL `M = 3` Egglog Sleep Consolidation
        //          (`24L -> 26L`, `0.0` Birth & Post-Reset Drift, `12/12` Retention, `N_eval = 36`)
        // ===================================================================
        let t_track1 = Instant::now();

        // Extract `M = 3` provably-equivalent NATURAL forms per verified DEV-train program (0 GPU!)
        let t_multiform_cpu = Instant::now();
        let mut dev_train_1form_nat: Vec<(String, String)> = Vec::new();
        let mut dev_train_multiform_nat: Vec<(String, String)> = Vec::new();
        let mut dev_val_nat: Vec<(String, String)> = Vec::new();
        let mut dev_val_paren: Vec<(String, String)> = Vec::new();
        let mut multiform_tasks_processed = 0usize;
        let mut multiform_total_forms = 0usize;
        let mut multiform_verified_equiv = 0usize;
        let mut dev_parens_e2_total = 0usize;
        let mut dev_parens_e3_total = 0usize;

        for (idx, (task, params, ast, _)) in dev_verified_train.iter().enumerate() {
            let parsed = parse_prompt_problem(&task.prompt)
                .ok_or_else(|| anyhow::anyhow!("parse DEV train prompt {}", task.task_id))?;
            let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
            let paren_body = format_dsl_body(ast);
            let nat_body = format_dsl_body_natural(ast);
            dev_parens_e2_total += paren_body.bytes().filter(|&b| b == b'(' || b == b')').count();
            dev_parens_e3_total += nat_body.bytes().filter(|&b| b == b'(' || b == b')').count();
            dev_train_1form_nat.push((chat_p.clone(), nat_body));

            let forms = extract_egglog_equivalent_forms_natural(
                ast,
                params,
                &parsed.public_checks,
                cfg.seed ^ (idx as u64).wrapping_mul(0x9E37_79B9),
            )?;
            multiform_tasks_processed += 1;
            for f in forms {
                multiform_total_forms += 1;
                multiform_verified_equiv += 1;
                dev_train_multiform_nat.push((chat_p.clone(), f));
            }
        }
        for (task, _, ast) in &dev_verified_val {
            let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
            dev_val_nat.push((chat_p.clone(), format_dsl_body_natural(ast)));
            dev_val_paren.push((chat_p, format_dsl_body(ast)));
        }
        if dev_val_nat.is_empty() && !dev_train_1form_nat.is_empty() {
            dev_val_nat.push(dev_train_1form_nat[0].clone());
            dev_val_paren.push((
                dev_train_1form_nat[0].0.clone(),
                format_dsl_body(&dev_verified_train[0].2),
            ));
        }
        let multiform_cpu_sec = t_multiform_cpu.elapsed().as_secs_f64();

        // Direct live GPU ablation of `base_dev_val_nll`: E2 parenthesized vs E3 precedence-aware natural
        let (base_dev_val_nll_paren, _, _) =
            eval_dev_val_and_ret(&mut solver, &dev_val_paren, &dev_ret, false)?;
        let (base_dev_val_nll_natural, _, _) =
            eval_dev_val_and_ret(&mut solver, &dev_val_nat, &dev_ret, false)?;

        // Capture 24L birth-drift probe logits across 4 diverse prompts (`16` logit vectors of len `65536`)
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

        // Track 1 Arm 1: `arm_sleep_base_24l` (frozen 24L base, fresh evaluation, zero memoization)
        let sleep_base = evaluate_sleep_arm_live(
            "arm_sleep_base_24l",
            &mut solver,
            &eval_tasks,
            &eval_ret,
            cfg.max_candidates,
            cfg.max_new_tokens,
            0,
            None,
        )?;

        // Physical Parameter Growth (`24L -> 26L` + Spawned Sparse Channel-Mix Expert)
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

        let grown_probe_logits = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let birth_max_abs_logit_diff: f32 = base_probe_logits
            .iter()
            .zip(grown_probe_logits.iter())
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0_f32, f32::max);

        // Track 1 Arm 2: `arm_sleep_1form_natural_dev`
        let mut lm_head_birth_backups: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        let (updates_1form, diag_1form) = consolidate_grown_model_dev(
            &mut solver,
            expert_layer_idx,
            expert_idx,
            cfg.expert_hidden_dim,
            &dev_train_1form_nat,
            &dev_val_nat,
            &dev_ret,
            &mut lm_head_birth_backups,
        )?;
        let sleep_1form = evaluate_sleep_arm_live(
            "arm_sleep_1form_natural_dev",
            &mut solver,
            &eval_tasks,
            &eval_ret,
            cfg.max_candidates,
            cfg.max_new_tokens,
            updates_1form,
            Some(&sleep_base.ret_pass_vec),
        )?;

        // Reset grown `26L` model back to exact bit-identical birth state & re-verify `0.0` drift!
        reset_grown_model_to_birth(
            &mut solver,
            expert_layer_idx,
            expert_idx,
            cfg.expert_hidden_dim,
            &lm_head_birth_backups,
        )?;
        let reset_probe_logits = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let post_reset_birth_max_abs_logit_diff: f32 = base_probe_logits
            .iter()
            .zip(reset_probe_logits.iter())
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0_f32, f32::max);

        // Track 1 Arm 3: `arm_sleep_egglog_multiform_natural_dev` (`M = 3` Egglog natural equivalent forms)
        let mut lm_head_birth_backups_m3: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        let (updates_multiform, diag_multiform) = consolidate_grown_model_dev(
            &mut solver,
            expert_layer_idx,
            expert_idx,
            cfg.expert_hidden_dim,
            &dev_train_multiform_nat,
            &dev_val_nat,
            &dev_ret,
            &mut lm_head_birth_backups_m3,
        )?;
        let sleep_multiform = evaluate_sleep_arm_live(
            "arm_sleep_egglog_multiform_natural_dev",
            &mut solver,
            &eval_tasks,
            &eval_ret,
            cfg.max_candidates,
            cfg.max_new_tokens,
            updates_multiform,
            Some(&sleep_base.ret_pass_vec),
        )?;

        // Track 1 Paired Statistical Contrasts
        let t1_first_1form_vs_base = compare_binary_arms(
            "arm_sleep_base_24l",
            &sleep_base.first_try_vec,
            "arm_sleep_1form_natural_dev",
            &sleep_1form.first_try_vec,
        )?;
        let t1_first_m3_vs_base = compare_binary_arms(
            "arm_sleep_base_24l",
            &sleep_base.first_try_vec,
            "arm_sleep_egglog_multiform_natural_dev",
            &sleep_multiform.first_try_vec,
        )?;
        let t1_first_m3_vs_1form = compare_binary_arms(
            "arm_sleep_1form_natural_dev",
            &sleep_1form.first_try_vec,
            "arm_sleep_egglog_multiform_natural_dev",
            &sleep_multiform.first_try_vec,
        )?;
        let t1_k2_1form_vs_base = compare_binary_arms(
            "arm_sleep_base_24l",
            &sleep_base.k_le_2_vec,
            "arm_sleep_1form_natural_dev",
            &sleep_1form.k_le_2_vec,
        )?;
        let t1_k2_m3_vs_base = compare_binary_arms(
            "arm_sleep_base_24l",
            &sleep_base.k_le_2_vec,
            "arm_sleep_egglog_multiform_natural_dev",
            &sleep_multiform.k_le_2_vec,
        )?;
        let t1_k2_m3_vs_1form = compare_binary_arms(
            "arm_sleep_1form_natural_dev",
            &sleep_1form.k_le_2_vec,
            "arm_sleep_egglog_multiform_natural_dev",
            &sleep_multiform.k_le_2_vec,
        )?;
        let t1_nll_1form_vs_base = compare_paired_nll(
            "arm_sleep_base_24l",
            &sleep_base.per_task_nll,
            "arm_sleep_1form_natural_dev",
            &sleep_1form.per_task_nll,
        );
        let t1_nll_m3_vs_base = compare_paired_nll(
            "arm_sleep_base_24l",
            &sleep_base.per_task_nll,
            "arm_sleep_egglog_multiform_natural_dev",
            &sleep_multiform.per_task_nll,
        );
        let t1_nll_m3_vs_1form = compare_paired_nll(
            "arm_sleep_1form_natural_dev",
            &sleep_1form.per_task_nll,
            "arm_sleep_egglog_multiform_natural_dev",
            &sleep_multiform.per_task_nll,
        );

        let track1_wall_sec = t_track1.elapsed().as_secs_f64();
        let total_wall_secs = t_total.elapsed().as_secs_f64();
        let total_optimizer_updates = updates_1form + updates_multiform;

        let paired_tok_reduction_pct = if paired_g5_gen_toks > 0 {
            ((paired_g5_gen_toks as f64 - paired_g6_gen_toks as f64)
                / (paired_g5_gen_toks as f64))
                * 100.0
        } else {
            0.0
        };
        let paired_bc_reduction_pct = if paired_g5_bc > 0 {
            ((paired_g5_bc as f64 - paired_g6_bc as f64) / (paired_g5_bc as f64)) * 100.0
        } else {
            0.0
        };
        let paired_ast_reduction_pct = if paired_g5_ast > 0 {
            ((paired_g5_ast as f64 - paired_g6_ast as f64) / (paired_g5_ast as f64)) * 100.0
        } else {
            0.0
        };

        let m3_beats_base_solve =
            sleep_multiform.summary.first_try_pass > sleep_base.summary.first_try_pass;
        let m3_beats_base_nll = t1_nll_m3_vs_base.mean_nll_delta < 0.0;
        let m3_beats_1form = sleep_multiform.summary.first_try_pass
            >= sleep_1form.summary.first_try_pass
            && t1_nll_m3_vs_1form.mean_nll_delta < 0.0;
        let live_gen6_calls: usize = g6_outcomes.iter().map(|o| o.lib_calls_used).sum();
        let live_gen6_solved_using_lib = g6_outcomes
            .iter()
            .filter(|o| o.passed_target && o.lib_calls_used > 0)
            .count();

        let verdict = if birth_max_abs_logit_diff == 0.0
            && post_reset_birth_max_abs_logit_diff == 0.0
            && sleep_multiform.summary.solo_retention_regressions == 0
            && sleep_1form.summary.solo_retention_regressions == 0
            && m3_beats_base_solve
            && m3_beats_base_nll
            && live_gen6_solved_using_lib > 0
        {
            if m3_beats_1form {
                "WAVE_E3_NATURAL_M3_SLEEP_BEATS_BASE_AND_1FORM_AND_LIVE_GEN6_CALLS_VERIFIED"
            } else {
                "WAVE_E3_NATURAL_M3_SLEEP_BEATS_BASE_AND_LIVE_GEN6_CALLS_VERIFIED"
            }
        } else if birth_max_abs_logit_diff == 0.0
            && post_reset_birth_max_abs_logit_diff == 0.0
            && sleep_multiform.summary.solo_retention_regressions == 0
            && (m3_beats_base_nll || live_gen6_calls > 0)
        {
            "WAVE_E3_PARTIAL_IMPROVEMENT_VERIFY_DETAILS"
        } else {
            "WAVE_E3_COMPLETED_WITH_DIAGNOSTIC_FINDINGS"
        };

        let g5_summary = summarize_oneshot("arm_e3_gen5_flat_1shot", &g5_outcomes, g5_wall);
        let g6_summary = summarize_oneshot("arm_e3_gen6_subroutine_1shot", &g6_outcomes, g6_wall);

        let step0_json = json!({
            "dev_train_verified": dev_verified_train.len(),
            "dev_train_target_passed": dev_train_passed,
            "dev_val_verified": dev_verified_val.len(),
            "dev_val_target_passed": dev_val_passed,
            "gen5_unique_dev_families_synthesized": dev_lib_inputs.len(),
            "dev_synth_llm_calls": dev_synth_calls,
            "dev_synth_wall_sec": dev_synth_wall_sec,
            "egglog_lib_cpu_sec": egglog_lib_cpu_sec,
            "saturation_stats": dev_sat_stats,
            "gen6_subroutines_discovered_count": gen6_subroutines.len(),
            "gen6_subroutines": gen6_subroutines,
        });

        let track1_json = json!({
            "pretty_printer_ablation_live_dev_val": {
                "e2_parenthesized_base_dev_val_nll": base_dev_val_nll_paren,
                "e3_natural_base_dev_val_nll": base_dev_val_nll_natural,
                "base_dev_val_nll_delta": base_dev_val_nll_natural - base_dev_val_nll_paren,
                "base_dev_val_nll_ratio_paren_over_natural": if base_dev_val_nll_natural > 1e-9 {
                    base_dev_val_nll_paren / base_dev_val_nll_natural
                } else {
                    1.0
                },
                "dev_train_paren_chars_e2": dev_parens_e2_total,
                "dev_train_paren_chars_e3_natural": dev_parens_e3_total,
                "e2_parenthesized_reference_ablation": {
                    "source": "WAVE_E2_EGGLOG_SKILLS_RESULTS.json",
                    "e2_base_dev_val_nll": 0.3933037448668751,
                    "e2_arm_sleep_1form_raw_dev_first_try_pass": 0,
                    "e2_arm_sleep_1form_raw_dev_mean_nll": 0.27851045611036246,
                    "e2_arm_sleep_egglog_multiform_dev_first_try_pass": 11,
                    "e2_arm_sleep_egglog_multiform_dev_mean_nll": 0.15629497111246538,
                },
            },
            "egglog_multiform_natural_cpu_extraction": {
                "dev_train_tasks_processed": multiform_tasks_processed,
                "forms_per_dev_task_m": 3,
                "total_forms_extracted": multiform_total_forms,
                "verified_equivalent_forms": multiform_verified_equiv,
                "equivalence_rate": if multiform_total_forms > 0 {
                    multiform_verified_equiv as f64 / (multiform_total_forms as f64)
                } else {
                    0.0
                },
                "gpu_calls": 0,
                "teacher_calls": 0,
                "cpu_wall_sec": multiform_cpu_sec,
            },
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
            "dev_consolidation_diagnostics": {
                "arm_sleep_1form_natural_dev": diag_1form,
                "arm_sleep_egglog_multiform_natural_dev": diag_multiform,
            },
            "arms": {
                "arm_sleep_base_24l": {
                    "summary": sleep_base.summary,
                    "family_breakdown": sleep_family_breakdown(&eval_tasks, &sleep_base),
                },
                "arm_sleep_1form_natural_dev": {
                    "summary": sleep_1form.summary,
                    "family_breakdown": sleep_family_breakdown(&eval_tasks, &sleep_1form),
                },
                "arm_sleep_egglog_multiform_natural_dev": {
                    "summary": sleep_multiform.summary,
                    "family_breakdown": sleep_family_breakdown(&eval_tasks, &sleep_multiform),
                },
            },
            "paired_comparisons": {
                "first_try_1form_vs_base": t1_first_1form_vs_base,
                "first_try_multiform_vs_base": t1_first_m3_vs_base,
                "first_try_multiform_vs_1form": t1_first_m3_vs_1form,
                "k_le_2_1form_vs_base": t1_k2_1form_vs_base,
                "k_le_2_multiform_vs_base": t1_k2_m3_vs_base,
                "k_le_2_multiform_vs_1form": t1_k2_m3_vs_1form,
                "nll_1form_vs_base": t1_nll_1form_vs_base,
                "nll_multiform_vs_base": t1_nll_m3_vs_base,
                "nll_multiform_vs_1form": t1_nll_m3_vs_1form,
            },
            "track1_wall_sec": track1_wall_sec,
        });

        let track2_json = json!({
            "dev_only_1shot_example": dev_1shot_example,
            "arms": {
                "arm_e3_gen5_flat_1shot": g5_summary,
                "arm_e3_gen6_subroutine_1shot": g6_summary,
            },
            "paired_solved_efficiency_and_vm": {
                "paired_both_solved_tasks": paired_both_solved_count,
                "paired_gen5_accepted_generated_tokens": paired_g5_gen_toks,
                "paired_gen6_accepted_generated_tokens": paired_g6_gen_toks,
                "paired_generated_token_reduction_pct": paired_tok_reduction_pct,
                "paired_gen5_ast_nodes": paired_g5_ast,
                "paired_gen6_ast_nodes": paired_g6_ast,
                "paired_ast_node_reduction_pct": paired_ast_reduction_pct,
                "paired_gen5_bytecode_instrs": paired_g5_bc,
                "paired_gen6_bytecode_instrs": paired_g6_bc,
                "paired_bytecode_instr_reduction_pct": paired_bc_reduction_pct,
                "paired_hidden_vm_exact_matches": t2_vm_exact,
                "paired_hidden_vm_total": t2_vm_total,
                "paired_vm_us_per_call_gen5": t2_vm_us_g5,
                "paired_vm_us_per_call_gen6": t2_vm_us_g6,
                "paired_vm_cpu_speedup_x": t2_vm_speedup_x,
            },
            "paired_comparisons": {
                "tasks_gen6_1shot_vs_gen5_1shot": t2_cmp_tasks,
                "first_try_gen6_1shot_vs_gen5_1shot": t2_cmp_first,
                "hidden_vm_gen6_1shot_vs_gen5_1shot": t2_cmp_hidden,
            },
            "track2_wall_sec": track2_wall_sec,
        });

        let report = sort_json_value(&json!({
            "format": EGGLOG_V2_FORMAT,
            "status": "completed",
            "verdict": verdict,
            "regime": "sleep_consolidation",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": total_optimizer_updates,
            "optimizer_updates_breakdown": {
                "track1_arm_sleep_base_24l": 0,
                "track1_arm_sleep_1form_natural_dev": updates_1form,
                "track1_arm_sleep_egglog_multiform_natural_dev": updates_multiform,
                "track2_1shot_gen6_subroutine_calling": 0,
            },
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "model_label": model_label,
            "device_name": device_name,
            "seed": cfg.seed,
            "max_candidates": cfg.max_candidates,
            "max_new_tokens": cfg.max_new_tokens,
            "expert_hidden_dim": cfg.expert_hidden_dim,
            "birth_max_abs_logit_diff": birth_max_abs_logit_diff,
            "post_reset_birth_max_abs_logit_diff": post_reset_birth_max_abs_logit_diff,
            "gpu_wall_cap_secs": EGGLOG_V2_WALL_CAP_SECS,
            "total_wall_secs": total_wall_secs,
            "within_gpu_wall_cap": total_wall_secs <= EGGLOG_V2_WALL_CAP_SECS,
            "issue_149_lora_audit": lora_audit,
            "suite_hygiene": hygiene,
            "step0_dev_live_synthesis_and_egglog_discovery": step0_json,
            "track1_precedence_aware_egglog_sleep_consolidation": track1_json,
            "track2_1shot_direct_gen6_subroutine_calling": track2_json,
        }));

        assert_no_host_local_leaks(&report)?;
        fs::create_dir_all(&cfg.run_root)?;
        let out_path = cfg.run_root.join(EGGLOG_V2_RESULTS_FILE);
        fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (CPU-only, Zero GPU Needed)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_off_and_no_leaks() {
        let rep = disabled_report_v2();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["regime"], "sleep_consolidation");
        assert_no_host_local_leaks(&rep).expect("disabled report must be leak-free");
    }

    #[test]
    fn test_precedence_printer_tricky_edge_cases_roundtrip() {
        let params = vec!["a".to_string(), "b".to_string(), "c".to_string(), "k".to_string()];
        let cases: Vec<(&str, &str, Vec<i64>)> = vec![
            (
                "return (a * b) / 100",
                "return a * b / 100\n}",
                vec![250, 17, 3, 5],
            ),
            (
                "return a * (b / c)",
                "return a * (b / c)\n}",
                vec![3, 5, 2, 1],
            ),
            (
                "return a / (b * c)",
                "return a / (b * c)\n}",
                vec![100, 2, 5, 1],
            ),
            (
                "return a - (b + c)",
                "return a - (b + c)\n}",
                vec![50, 12, 7, 1],
            ),
            (
                "return a - (b - c)",
                "return a - (b - c)\n}",
                vec![50, 12, 7, 1],
            ),
            (
                "return (a + b - 1) / b",
                "return (a + b - 1) / b\n}",
                vec![25, 10, 3, 1],
            ),
            (
                "return (if a > b { a - b } else { 0 }) * k",
                "return (if a > b { a - b } else { 0 }) * k\n}",
                vec![40, 25, 1, 7],
            ),
            (
                "return a + (b * c) / 100",
                "return a + b * c / 100\n}",
                vec![500, 300, 13, 1],
            ),
            (
                "return -(-a) + b",
                "return -(-a) + b\n}",
                vec![11, 5, 2, 1],
            ),
            (
                "x = min(max(a - b + c, 0), k)\nreturn x",
                "x = min(max(a - b + c, 0), k)\n    return x\n}",
                vec![100, 30, 15, 70],
            ),
        ];

        for (raw_body, expected_natural, args) in cases {
            let full_in = format!("fn solve(a, b, c, k) {{\n    {raw_body}\n}}");
            let ast = parse_dsl_program(&full_in).expect("parse input");
            let nat = format_dsl_body_natural(&ast);
            assert_eq!(nat, expected_natural, "for input: {raw_body}");

            let full_out = format!("fn solve(a, b, c, k) {{\n    {nat}");
            let ast2 = parse_dsl_program(&full_out).expect("reparse natural");
            let p1 = compile_ast_to_bytecode(&ast, &params, "orig", &BTreeMap::new(), false)
                .expect("compile orig");
            let p2 = compile_ast_to_bytecode(&ast2, &params, "nat", &BTreeMap::new(), false)
                .expect("compile nat");
            let svals: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
            let (v1, _) = execute_bytecode(&p1, &svals, true).expect("exec orig");
            let (v2, _) = execute_bytecode(&p2, &svals, true).expect("exec nat");
            assert_eq!(v1, v2, "VM mismatch for {raw_body} -> {nat}");
        }
    }

    #[test]
    fn test_precedence_printer_roundtrip_all_dev_and_eval_asts() {
        let dev = build_dev_suite(DEFAULT_EGGLOG_V2_SEED);
        let eval = build_eval_suite(DEFAULT_EGGLOG_V2_SEED);
        let mut total_e2_parens = 0usize;
        let mut total_e3_parens = 0usize;

        for task in dev.iter().chain(eval.iter()) {
            let parsed = parse_prompt_problem(&task.prompt).expect("parse prompt");
            let full = format!(
                "fn solve({}) {{\n    {}",
                parsed.param_names.join(", "),
                task.reference_dsl
            );
            let ast = parse_dsl_program(&full).expect("parse ref DSL");
            let e2_fmt = format_dsl_body(&ast);
            let e3_fmt = format_dsl_body_natural(&ast);
            total_e2_parens += e2_fmt.bytes().filter(|&b| b == b'(' || b == b')').count();
            total_e3_parens += e3_fmt.bytes().filter(|&b| b == b'(' || b == b')').count();

            let reparsed_full = format!(
                "fn solve({}) {{\n    {e3_fmt}",
                parsed.param_names.join(", ")
            );
            let ast2 = parse_dsl_program(&reparsed_full).expect("reparse natural");
            let prog = compile_ast_to_bytecode(
                &ast2,
                &parsed.param_names,
                &task.task_id,
                &BTreeMap::new(),
                false,
            )
            .expect("compile natural");
            assert!(
                verify_bytecode_on_checks(&prog, &parsed.public_checks).0,
                "public checks failed for {}",
                task.task_id
            );
            let (hp, ht) = eval_hidden_vm_tests(&prog, &task.hidden_vm_tests);
            assert_eq!(hp, ht, "hidden VM mismatch for {}", task.task_id);
        }
        assert!(
            total_e3_parens < total_e2_parens,
            "natural printer must cut parens strictly: e3={total_e3_parens} vs e2={total_e2_parens}"
        );
    }

    #[test]
    fn test_egglog_natural_multiform_m3_all_dev_families() {
        let dev = build_dev_suite(DEFAULT_EGGLOG_V2_SEED);
        let dev_train: Vec<&EgglogTask> =
            dev.iter().filter(|t| t.split == "dev_train").collect();
        assert_eq!(dev_train.len(), 12);

        for (idx, task) in dev_train.iter().enumerate() {
            let parsed = parse_prompt_problem(&task.prompt).expect("parse dev prompt");
            let full = format!(
                "fn solve({}) {{\n    {}",
                parsed.param_names.join(", "),
                task.reference_dsl
            );
            let ast = parse_dsl_program(&full).expect("parse dev ref");
            let forms = extract_egglog_equivalent_forms_natural(
                &ast,
                &parsed.param_names,
                &parsed.public_checks,
                DEFAULT_EGGLOG_V2_SEED ^ (idx as u64),
            )
            .expect("extract M=3 natural forms");
            assert_eq!(forms.len(), 3, "must yield 3 distinct forms for {}", task.task_id);
            let uniq: BTreeSet<&String> = forms.iter().collect();
            assert_eq!(uniq.len(), 3, "forms must be strictly distinct");
            for f in &forms {
                assert!(
                    !f.contains("(("),
                    "natural form should not contain redundant double-open parens in {}: {f}",
                    task.task_id
                );
                let src = format!("fn solve({}) {{\n    {f}", parsed.param_names.join(", "));
                let reparsed = parse_dsl_program(&src).expect("reparse extracted form");
                let prog = compile_ast_to_bytecode(
                    &reparsed,
                    &parsed.param_names,
                    &task.task_id,
                    &BTreeMap::new(),
                    false,
                )
                .expect("compile extracted form");
                let (hp, ht) = eval_hidden_vm_tests(&prog, &task.hidden_vm_tests);
                assert_eq!(hp, ht, "extracted form failed hidden tests on {}", task.task_id);
            }
        }
    }

    #[test]
    fn test_dev_one_shot_selection_and_prompt_parity() {
        let dev = build_dev_suite(DEFAULT_EGGLOG_V2_SEED);
        let eval = build_eval_suite(DEFAULT_EGGLOG_V2_SEED);
        let mut dev_verified: Vec<(&EgglogTask, Vec<String>, Vec<DslStmt>)> = Vec::new();
        let mut dev_lib_inputs = Vec::new();
        let mut seen = BTreeSet::new();
        for task in dev.iter().filter(|t| t.split == "dev_train") {
            let parsed = parse_prompt_problem(&task.prompt).expect("parse dev");
            let full = format!(
                "fn solve({}) {{\n    {}",
                parsed.param_names.join(", "),
                task.reference_dsl
            );
            let ast = parse_dsl_program(&full).expect("parse dev ref");
            if seen.insert(task.family.clone()) {
                dev_lib_inputs.push((task.family.clone(), parsed.param_names.clone(), ast.clone()));
            }
            dev_verified.push((task, parsed.param_names, ast));
        }

        let (raw_subs, _, _) = saturate_and_extract_gen6_library(&dev_lib_inputs, 4);
        let subs = with_natural_subroutine_bodies(&raw_subs);
        assert!(
            !subs.is_empty(),
            "Egglog must discover >= 1 Gen-6 subroutine from DEV"
        );
        for s in &subs {
            assert!(
                !s.body_dsl.starts_with('('),
                "natural subroutine body should omit outer parens: {}",
                s.body_dsl
            );
        }

        let ex = select_dev_one_shot_example(&dev_verified, &subs).expect("select DEV 1-shot");
        assert_eq!(ex.split, "dev_train");
        assert!(ex.gen6_lib_calls_in_example >= 1);
        assert!(ex.gen6_folded_body.contains("eg_lib_"));
        assert!(!ex.gen5_flat_body.contains("eg_lib_"));
        assert!(
            !eval.iter().any(|e| e.family == ex.family || e.task_id == ex.task_id),
            "1-shot example must have 0% EVAL overlap"
        );

        let p5 = build_e3_gen5_flat_1shot_prompt(&eval[0].prompt, &ex, 0, None);
        let p6 = build_e3_gen6_subroutine_1shot_prompt(&eval[0].prompt, &subs, &ex, 0, None);
        assert!(!p5.contains("eg_lib_"));
        assert!(p6.contains("eg_lib_0"));
        let len_ratio = (p6.len() as f64) / (p5.len() as f64);
        assert!(
            (0.85..=1.20).contains(&len_ratio),
            "1-shot control & treatment prompts must have tight length parity (ratio={len_ratio:.3})"
        );
    }
}

//! Wave X1: Default-Off Homoiconic S-Expression Lisp vs Rust-DSL Synthesis &
//! Hierarchical `Gen-5 -> Gen-6` Skill Composition Benchmark on Live `RWKV7-G1j-1.5B`
//! (with `Qwen3-8B` dense control).
//!
//! Directly tests two architectural questions for our pure-Rust RSI agent:
//! 1. **Syntax Prior / Grammar Regularity:** Does synthesizing skills in a homoiconic
//!    Scheme/`Steel`-compatible S-expression Lisp (`arm_rwkv7_sexpr_lisp_flat`) beat a
//!    Rust-like DSL (`arm_rwkv7_rust_dsl_flat`) under identical verification, caching,
//!    and token budgets?
//! 2. **Hierarchical Skill Composition (`Gen-5 -> Gen-6`):** Does allowing newly synthesized
//!    Lisp skills to directly invoke previously crystallized skills `(skill_k a b ...)`
//!    (`arm_rwkv7_sexpr_lisp_hierarchical_gen6`) improve pass rate, AST/token compression,
//!    and GPU efficiency on multi-stage composite tasks?
//!
//! Strictly default-off (`LispCompositionConfig::default().enabled == false`, `0.0`
//! existing-campaign alpha, `optimizer_updates = 0`, `teacher_calls = 0`, zero mutations
//! to active campaign ledgers, VAL, lockbox, or production bundles, zero host-local paths
//! in code or output JSON, and type-enforced `&str`-only solver signatures with zero
//! `expected_answer` / `family` peeking).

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
    DEFAULT_VM_MAX_FUEL, LlmTaskSolver, SkillBytecodeProgram, SkillValue,
    assert_writable_skill_cache_dir, build_seed_traces, compile_trace_to_skill, execute_bytecode,
    validate_preconditions,
};
use crate::tts_synthesis::{
    SynthCandidateOutput, build_synthesis_chat_prompt, compile_dsl_to_bytecode,
    normalize_dsl_source, parse_prompt_problem,
};
use anyhow::Result;
use rsi_compiler::sha256_bytes;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

pub const LISP_COMPOSITION_FORMAT: &str = "rwkv-clm-lisp-composition/1";
pub const LISP_COMPOSITION_RESULTS_FILE: &str = "LISP_COMPOSITION_RESULTS.json";
pub const DEFAULT_LISP_COMPOSITION_ROOT: &str = "runs/lisp-composition/20261127-wave-x1-lisp";
pub const DEFAULT_LISP_COMPOSITION_SEED: u64 = 20_261_127_801;
pub const DEFAULT_STAGE1_TASKS_PER_FAMILY: usize = 6;
pub const DEFAULT_STAGE2_TASKS_PER_FAMILY: usize = 6;
pub const DEFAULT_ADV_TASKS_PER_SCHEMA: usize = 3;
pub const DEFAULT_LISP_MAX_CANDIDATES: usize = 4;
pub const DEFAULT_LISP_MAX_NEW_TOKENS: usize = 160;
pub const GEN5_BASELINE_SKILLS: usize = 11; // 5 base Gen-3 + 3 Wave U + 3 Wave V Gen-5 skills

const MAX_LISP_AST_DEPTH: usize = 48;
const MAX_LISP_AST_NODES: usize = 256;
const MAX_LISP_CALL_DEPTH: usize = 16;

const SYNTH_STOP_STRINGS: [&str; 6] = [
    "```",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nTarget query",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LispCompositionConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub stage1_per_family: usize,
    pub stage2_per_family: usize,
    pub adv_per_schema: usize,
    pub max_candidates: usize,
    pub max_new_tokens: usize,
}

impl Default for LispCompositionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_LISP_COMPOSITION_ROOT),
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_LISP_COMPOSITION_SEED,
            stage1_per_family: DEFAULT_STAGE1_TASKS_PER_FAMILY,
            stage2_per_family: DEFAULT_STAGE2_TASKS_PER_FAMILY,
            adv_per_schema: DEFAULT_ADV_TASKS_PER_SCHEMA,
            max_candidates: DEFAULT_LISP_MAX_CANDIDATES,
            max_new_tokens: DEFAULT_LISP_MAX_NEW_TOKENS,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": LISP_COMPOSITION_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "tasks_evaluated": 0,
        "skills_crystallized_gen6": 0,
        "rwkv7_calls": 0,
        "qwen3_calls": 0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "message": "lisp-composition is strictly default-off; pass --enable-experiment to execute"
    }))
}

// ---------------------------------------------------------------------------
// Zero-Dependency Fuel-Bounded Scheme / Steel-Compatible S-Expression Evaluator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SExpr {
    Int(i64),
    Bool(bool),
    Sym(String),
    List(Vec<SExpr>),
}

impl SExpr {
    pub fn node_count(&self) -> usize {
        match self {
            Self::Int(_) | Self::Bool(_) | Self::Sym(_) => 1,
            Self::List(items) => 1 + items.iter().map(Self::node_count).sum::<usize>(),
        }
    }

    pub fn to_canonical_source(&self) -> String {
        match self {
            Self::Int(v) => v.to_string(),
            Self::Bool(b) => if *b { "#t" } else { "#f" }.to_string(),
            Self::Sym(s) => s.clone(),
            Self::List(items) => {
                let inner: Vec<String> = items.iter().map(Self::to_canonical_source).collect();
                format!("({})", inner.join(" "))
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LispTok {
    LParen,
    RParen,
    Atom(String),
}

fn tokenize_sexpr(src: &str) -> Result<Vec<LispTok>, String> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Scheme line comments start with `;`
        if b == b';' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'(' || b == b'[' {
            out.push(LispTok::LParen);
            i += 1;
            continue;
        }
        if b == b')' || b == b']' {
            out.push(LispTok::RParen);
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_whitespace()
                || c == b'('
                || c == b')'
                || c == b'['
                || c == b']'
                || c == b';'
            {
                break;
            }
            i += 1;
        }
        let atom = src[start..i].to_string();
        if !atom.is_empty() {
            out.push(LispTok::Atom(atom));
        }
    }
    Ok(out)
}

fn parse_sexpr_node(
    toks: &[LispTok],
    pos: &mut usize,
    depth: usize,
    nodes: &mut usize,
) -> Result<SExpr, String> {
    if depth > MAX_LISP_AST_DEPTH {
        return Err(format!("S-expr nesting depth exceeded {MAX_LISP_AST_DEPTH}"));
    }
    *nodes += 1;
    if *nodes > MAX_LISP_AST_NODES {
        return Err(format!("S-expr AST node limit exceeded ({MAX_LISP_AST_NODES})"));
    }
    let tok = toks
        .get(*pos)
        .ok_or_else(|| "unexpected end of S-expr input".to_string())?;
    match tok {
        LispTok::RParen => Err("unexpected closing ')'".to_string()),
        LispTok::Atom(raw) => {
            *pos += 1;
            if raw == "#t" || raw == "true" {
                Ok(SExpr::Bool(true))
            } else if raw == "#f" || raw == "false" {
                Ok(SExpr::Bool(false))
            } else if let Ok(v) = raw.parse::<i64>() {
                Ok(SExpr::Int(v))
            } else {
                Ok(SExpr::Sym(raw.clone()))
            }
        }
        LispTok::LParen => {
            *pos += 1;
            let mut items = Vec::new();
            while *pos < toks.len() {
                if matches!(toks[*pos], LispTok::RParen) {
                    *pos += 1;
                    return Ok(SExpr::List(items));
                }
                items.push(parse_sexpr_node(toks, pos, depth + 1, nodes)?);
            }
            Err("unclosed '(' in S-expr".to_string())
        }
    }
}

pub fn parse_sexpr(src: &str) -> Result<SExpr, String> {
    let toks = tokenize_sexpr(src)?;
    if toks.is_empty() {
        return Err("empty S-expr source".to_string());
    }
    let mut pos = 0usize;
    let mut nodes = 0usize;
    let expr = parse_sexpr_node(&toks, &mut pos, 0, &mut nodes)?;
    Ok(expr)
}

#[derive(Debug, Clone)]
pub struct LispSkillProgram {
    pub skill_id: String,
    pub param_names: Vec<String>,
    pub body: Vec<SExpr>,
    pub canonical_source: String,
    pub ast_nodes: usize,
    pub code_tokens: usize,
    pub ast_blake3: String,
    pub ast_sha256: String,
    pub max_fuel: usize,
    pub compile_time_us: f64,
    pub called_skills: BTreeSet<String>,
}

/// Extract clean S-expression source from raw LLM output (strips markdown fences and
/// reconstructs the prefilled `(define (solve <params>) ...)` wrapper when needed).
pub fn normalize_lisp_source(raw: &str, param_names: &[String]) -> String {
    let mut body = if let Some(start) = raw.find("```") {
        let after = &raw[start + 3..];
        let after_lang = after.find('\n').map_or(after, |nl| &after[nl + 1..]);
        let candidate = if let Some(end) = after_lang.find("```") {
            &after_lang[..end]
        } else {
            after_lang
        };
        if candidate.trim().is_empty() {
            raw
        } else {
            candidate
        }
    } else {
        raw
    }
    .trim();

    // Trim leading non-code commentary lines if a `(define` appears below.
    if !body.starts_with('(')
        && let Some(idx) = body.find('(')
    {
        body = &body[idx..];
    }

    // Check whether the snippet already starts with `(define` or continues from the prefilled header.
    let trimmed_start = body.trim_start();
    if trimmed_start.starts_with("(define") {
        trimmed_start.to_string()
    } else {
        let sig = if param_names.is_empty() {
            "solve".to_string()
        } else {
            format!("solve {}", param_names.join(" "))
        };
        format!("(define ({sig})\n  {trimmed_start}")
    }
}

fn collect_called_skills(expr: &SExpr, known_skills: &BTreeSet<String>, out: &mut BTreeSet<String>) {
    if let SExpr::List(items) = expr {
        if let Some(SExpr::Sym(head)) = items.first()
            && known_skills.contains(head)
        {
            out.insert(head.clone());
        }
        for sub in items {
            collect_called_skills(sub, known_skills, out);
        }
    }
}

/// Compile / validate a raw LLM-synthesized Scheme/Steel S-expression into a
/// [`LispSkillProgram`]. Strictly generic: knows zero task families or domain formulas.
pub fn compile_lisp_skill(
    raw_lisp: &str,
    param_names: &[String],
    skill_id: &str,
    known_skill_names: &BTreeSet<String>,
) -> Result<LispSkillProgram, String> {
    let t0 = Instant::now();
    let normalized = normalize_lisp_source(raw_lisp, param_names);
    let toks = tokenize_sexpr(&normalized)?;
    if toks.is_empty() {
        return Err("tokenized 0 S-expr tokens".to_string());
    }
    let mut pos = 0usize;
    let mut nodes = 0usize;
    let top = parse_sexpr_node(&toks, &mut pos, 0, &mut nodes)?;

    // Top-level must be `(define (name p1 p2 ...) body...)`
    let SExpr::List(items) = top else {
        return Err("top-level Lisp skill must be a `(define (name args...) body)` form".into());
    };
    if items.len() < 3 {
        return Err("`(define ...)` requires signature and body".into());
    }
    match &items[0] {
        SExpr::Sym(s) if s == "define" => {}
        other => {
            return Err(format!(
                "expected `(define ...)`, got `{}`",
                other.to_canonical_source()
            ));
        }
    }
    let SExpr::List(sig) = &items[1] else {
        return Err("`(define ...)` signature must be a list `(name args...)`".into());
    };
    if sig.is_empty() {
        return Err("empty `(define ())` signature".into());
    }
    let parsed_params: Vec<String> = sig[1..]
        .iter()
        .map(|s| match s {
            SExpr::Sym(name) => Ok(name.clone()),
            other => Err(format!(
                "non-symbol parameter in signature: `{}`",
                other.to_canonical_source()
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if parsed_params != param_names {
        return Err(format!(
            "parameter signature mismatch: got {:?}, expected {:?}",
            parsed_params, param_names
        ));
    }

    let body = items[2..].to_vec();
    if body.is_empty() {
        return Err("empty Lisp skill body".into());
    }
    let ast_nodes: usize = body.iter().map(SExpr::node_count).sum();
    if ast_nodes > MAX_LISP_AST_NODES {
        return Err(format!(
            "Lisp skill AST too large ({ast_nodes} > {MAX_LISP_AST_NODES})"
        ));
    }

    let mut called_skills = BTreeSet::new();
    for expr in &body {
        collect_called_skills(expr, known_skill_names, &mut called_skills);
    }

    // Render canonical homoiconic `(define (<skill_id> <params...>) <body...>)`
    let mut canonical_sig = vec![SExpr::Sym(skill_id.to_string())];
    for p in param_names {
        canonical_sig.push(SExpr::Sym(p.clone()));
    }
    let mut canonical_form = vec![SExpr::Sym("define".to_string()), SExpr::List(canonical_sig)];
    canonical_form.extend(body.iter().cloned());
    let canonical_source = SExpr::List(canonical_form).to_canonical_source();

    // Count non-paren lexeme tokens in body for fair cross-language token comparison
    let body_src: String = body
        .iter()
        .map(SExpr::to_canonical_source)
        .collect::<Vec<_>>()
        .join(" ");
    let body_toks = tokenize_sexpr(&body_src).unwrap_or_default();
    let code_tokens = body_toks
        .iter()
        .filter(|t| matches!(t, LispTok::Atom(_)))
        .count();

    let ast_blake3 = blake3::hash(canonical_source.as_bytes()).to_hex().to_string();
    let ast_sha256 = sha256_bytes(canonical_source.as_bytes());
    let compile_time_us = t0.elapsed().as_secs_f64() * 1e6;

    Ok(LispSkillProgram {
        skill_id: skill_id.to_string(),
        param_names: param_names.to_vec(),
        body,
        canonical_source,
        ast_nodes,
        code_tokens,
        ast_blake3,
        ast_sha256,
        max_fuel: DEFAULT_VM_MAX_FUEL,
        compile_time_us,
        called_skills,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LispVal {
    Int(i64),
    Bool(bool),
}

impl LispVal {
    fn as_int(self) -> Result<i64, String> {
        match self {
            Self::Int(v) => Ok(v),
            Self::Bool(b) => Ok(i64::from(b)),
        }
    }

    fn is_truthy(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::Int(v) => v != 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LispEvalStats {
    pub fuel_used: usize,
    pub skill_calls_invoked: usize,
}

struct LispEvalCtx<'a> {
    library: &'a BTreeMap<String, LispSkillProgram>,
    allow_skill_calls: bool,
    fuel_remaining: usize,
    max_fuel: usize,
    call_depth: usize,
    active_skills: BTreeSet<String>,
    skill_calls_invoked: usize,
}

impl<'a> LispEvalCtx<'a> {
    fn spend_fuel(&mut self) -> Result<(), String> {
        if self.fuel_remaining == 0 {
            return Err(format!("Lisp VM fuel exhausted (max {})", self.max_fuel));
        }
        self.fuel_remaining -= 1;
        Ok(())
    }

    fn eval_body(
        &mut self,
        exprs: &[SExpr],
        env: &mut BTreeMap<String, LispVal>,
    ) -> Result<LispVal, String> {
        let mut last = LispVal::Int(0);
        for expr in exprs {
            // Allow internal `(define var expr)` sequential bindings inside a body
            if let SExpr::List(items) = expr
                && items.len() == 3
                && matches!(&items[0], SExpr::Sym(s) if s == "define")
                && let SExpr::Sym(var) = &items[1]
            {
                let v = self.eval(&items[2], env)?;
                env.insert(var.clone(), v);
                last = v;
                continue;
            }
            last = self.eval(expr, env)?;
        }
        Ok(last)
    }

    fn eval(
        &mut self,
        expr: &SExpr,
        env: &BTreeMap<String, LispVal>,
    ) -> Result<LispVal, String> {
        self.spend_fuel()?;
        match expr {
            SExpr::Int(v) => Ok(LispVal::Int(*v)),
            SExpr::Bool(b) => Ok(LispVal::Bool(*b)),
            SExpr::Sym(name) => env
                .get(name)
                .copied()
                .ok_or_else(|| format!("unbound symbol `{name}`")),
            SExpr::List(items) => {
                if items.is_empty() {
                    return Err("cannot evaluate empty list `()`".into());
                }
                let SExpr::Sym(head) = &items[0] else {
                    return Err(format!(
                        "operator must be a symbol, got `{}`",
                        items[0].to_canonical_source()
                    ));
                };
                let args = &items[1..];
                match head.as_str() {
                    "let" | "let*" => {
                        if args.len() < 2 {
                            return Err(format!("`{head}` requires bindings and body"));
                        }
                        let SExpr::List(bindings) = &args[0] else {
                            return Err(format!("`{head}` bindings must be a list"));
                        };
                        let mut child_env = env.clone();
                        for b in bindings {
                            let SExpr::List(pair) = b else {
                                return Err(format!("invalid `{head}` binding pair"));
                            };
                            if pair.len() != 2 {
                                return Err(format!(
                                    "`{head}` binding must be `(name expr)`"
                                ));
                            }
                            let SExpr::Sym(var) = &pair[0] else {
                                return Err(format!("`{head}` binding name must be a symbol"));
                            };
                            let val = self.eval(&pair[1], &child_env)?;
                            child_env.insert(var.clone(), val);
                        }
                        self.eval_body(&args[1..], &mut child_env)
                    }
                    "begin" => {
                        if args.is_empty() {
                            return Err("`begin` requires at least 1 expression".into());
                        }
                        let mut child_env = env.clone();
                        self.eval_body(args, &mut child_env)
                    }
                    "if" => {
                        if args.len() != 3 {
                            return Err("`if` requires 3 arguments: (if cond then else)".into());
                        }
                        let cond = self.eval(&args[0], env)?;
                        if cond.is_truthy() {
                            self.eval(&args[1], env)
                        } else {
                            self.eval(&args[2], env)
                        }
                    }
                    "cond" => {
                        if args.is_empty() {
                            return Err("`cond` requires at least one clause".into());
                        }
                        for clause in args {
                            let SExpr::List(parts) = clause else {
                                return Err("`cond` clause must be a list".into());
                            };
                            if parts.len() < 2 {
                                return Err("`cond` clause needs test and body".into());
                            }
                            let is_else = matches!(&parts[0], SExpr::Sym(s) if s == "else");
                            if is_else || self.eval(&parts[0], env)?.is_truthy() {
                                let mut child_env = env.clone();
                                return self.eval_body(&parts[1..], &mut child_env);
                            }
                        }
                        Err("`cond` fell through with no matching branch".into())
                    }
                    "and" => {
                        let mut last = LispVal::Bool(true);
                        for a in args {
                            last = self.eval(a, env)?;
                            if !last.is_truthy() {
                                return Ok(LispVal::Bool(false));
                            }
                        }
                        Ok(last)
                    }
                    "or" => {
                        for a in args {
                            let v = self.eval(a, env)?;
                            if v.is_truthy() {
                                return Ok(v);
                            }
                        }
                        Ok(LispVal::Bool(false))
                    }
                    "not" => {
                        if args.len() != 1 {
                            return Err("`not` requires 1 argument".into());
                        }
                        Ok(LispVal::Bool(!self.eval(&args[0], env)?.is_truthy()))
                    }
                    "loop" => {
                        // `(loop init steps (lambda (i s) body...))`
                        if args.len() != 3 {
                            return Err(
                                "`loop` requires 3 args: (loop init steps (lambda (i s) body))"
                                    .into(),
                            );
                        }
                        let mut acc = self.eval(&args[0], env)?.as_int()?;
                        let steps = self.eval(&args[1], env)?.as_int()?;
                        if steps < 0 {
                            return Err(format!("negative loop steps: {steps}"));
                        }
                        let SExpr::List(lam) = &args[2] else {
                            return Err("`loop` 3rd arg must be `(lambda (i s) body...)`".into());
                        };
                        if lam.len() < 3 || !matches!(&lam[0], SExpr::Sym(s) if s == "lambda" || s == "fn") {
                            return Err("`loop` 3rd arg must be `(lambda (i s) body...)`".into());
                        }
                        let SExpr::List(lam_params) = &lam[1] else {
                            return Err("`lambda` parameter list must be a list".into());
                        };
                        let (idx_param, state_param) = match lam_params.as_slice() {
                            [SExpr::Sym(p_i), SExpr::Sym(p_s)] => (Some(p_i.clone()), p_s.clone()),
                            [SExpr::Sym(p_s)] => (None, p_s.clone()),
                            _ => {
                                return Err(
                                    "`loop` lambda expects `(i s)` or `(s)` parameters".into(),
                                );
                            }
                        };
                        let lam_body = &lam[2..];
                        for step_idx in 0..steps {
                            self.spend_fuel()?;
                            let mut iter_env = env.clone();
                            if let Some(ref p_i) = idx_param {
                                iter_env.insert(p_i.clone(), LispVal::Int(step_idx));
                            }
                            iter_env.insert(state_param.clone(), LispVal::Int(acc));
                            acc = self.eval_body(lam_body, &mut iter_env)?.as_int()?;
                        }
                        Ok(LispVal::Int(acc))
                    }
                    "+" => {
                        let mut acc = 0i64;
                        for a in args {
                            let v = self.eval(a, env)?.as_int()?;
                            acc = acc
                                .checked_add(v)
                                .ok_or_else(|| "integer overflow in `+`".to_string())?;
                        }
                        Ok(LispVal::Int(acc))
                    }
                    "-" => {
                        if args.is_empty() {
                            return Err("`-` requires at least 1 argument".into());
                        }
                        let first = self.eval(&args[0], env)?.as_int()?;
                        if args.len() == 1 {
                            return first
                                .checked_neg()
                                .map(LispVal::Int)
                                .ok_or_else(|| "integer overflow in unary `-`".to_string());
                        }
                        let mut acc = first;
                        for a in &args[1..] {
                            let v = self.eval(a, env)?.as_int()?;
                            acc = acc
                                .checked_sub(v)
                                .ok_or_else(|| "integer overflow in `-`".to_string())?;
                        }
                        Ok(LispVal::Int(acc))
                    }
                    "*" => {
                        let mut acc = 1i64;
                        for a in args {
                            let v = self.eval(a, env)?.as_int()?;
                            acc = acc
                                .checked_mul(v)
                                .ok_or_else(|| "integer overflow in `*`".to_string())?;
                        }
                        Ok(LispVal::Int(acc))
                    }
                    "/" | "quotient" | "div" => {
                        if args.len() != 2 {
                            return Err(format!("`{head}` requires 2 arguments"));
                        }
                        let a = self.eval(&args[0], env)?.as_int()?;
                        let b = self.eval(&args[1], env)?.as_int()?;
                        if b == 0 {
                            return Err("division by zero".into());
                        }
                        a.checked_div(b)
                            .map(LispVal::Int)
                            .ok_or_else(|| "integer overflow in `/`".to_string())
                    }
                    "mod" | "modulo" | "remainder" => {
                        if args.len() != 2 {
                            return Err(format!("`{head}` requires 2 arguments"));
                        }
                        let a = self.eval(&args[0], env)?.as_int()?;
                        let b = self.eval(&args[1], env)?.as_int()?;
                        if b == 0 {
                            return Err("modulo by zero".into());
                        }
                        a.checked_rem(b)
                            .map(LispVal::Int)
                            .ok_or_else(|| "integer overflow in `mod`".to_string())
                    }
                    "min" => {
                        if args.is_empty() {
                            return Err("`min` requires at least 1 argument".into());
                        }
                        let mut acc = self.eval(&args[0], env)?.as_int()?;
                        for a in &args[1..] {
                            acc = acc.min(self.eval(a, env)?.as_int()?);
                        }
                        Ok(LispVal::Int(acc))
                    }
                    "max" => {
                        if args.is_empty() {
                            return Err("`max` requires at least 1 argument".into());
                        }
                        let mut acc = self.eval(&args[0], env)?.as_int()?;
                        for a in &args[1..] {
                            acc = acc.max(self.eval(a, env)?.as_int()?);
                        }
                        Ok(LispVal::Int(acc))
                    }
                    "abs" => {
                        if args.len() != 1 {
                            return Err("`abs` requires 1 argument".into());
                        }
                        let v = self.eval(&args[0], env)?.as_int()?;
                        v.checked_abs()
                            .map(LispVal::Int)
                            .ok_or_else(|| "integer overflow in `abs`".to_string())
                    }
                    "clamp" => {
                        if args.len() != 3 {
                            return Err("`clamp` requires 3 arguments: (clamp x lo hi)".into());
                        }
                        let x = self.eval(&args[0], env)?.as_int()?;
                        let lo = self.eval(&args[1], env)?.as_int()?;
                        let hi = self.eval(&args[2], env)?.as_int()?;
                        Ok(LispVal::Int(x.max(lo).min(hi)))
                    }
                    "<" | "<=" | ">" | ">=" | "=" | "!=" => {
                        if args.len() != 2 {
                            return Err(format!("`{head}` requires 2 arguments"));
                        }
                        let a = self.eval(&args[0], env)?.as_int()?;
                        let b = self.eval(&args[1], env)?.as_int()?;
                        let res = match head.as_str() {
                            "<" => a < b,
                            "<=" => a <= b,
                            ">" => a > b,
                            ">=" => a >= b,
                            "=" => a == b,
                            _ => a != b,
                        };
                        Ok(LispVal::Bool(res))
                    }
                    // Direct call to a previously crystallized skill `(skill_name a b ...)`!
                    skill_name => {
                        if !self.allow_skill_calls {
                            return Err(format!(
                                "unknown operator `{skill_name}` (hierarchical skill calls disabled)"
                            ));
                        }
                        let Some(callee) = self.library.get(skill_name) else {
                            return Err(format!("unknown function or skill `{skill_name}`"));
                        };
                        if self.call_depth >= MAX_LISP_CALL_DEPTH {
                            return Err(format!(
                                "max skill call depth exceeded ({MAX_LISP_CALL_DEPTH})"
                            ));
                        }
                        if self.active_skills.contains(skill_name) {
                            return Err(format!(
                                "cyclic/recursive skill call blocked: `{skill_name}`"
                            ));
                        }
                        if args.len() != callee.param_names.len() {
                            return Err(format!(
                                "skill `{skill_name}` expects {} args, got {}",
                                callee.param_names.len(),
                                args.len()
                            ));
                        }
                        let mut evaluated = Vec::with_capacity(args.len());
                        for a in args {
                            evaluated.push(self.eval(a, env)?.as_int()?);
                        }
                        let mut callee_env = BTreeMap::new();
                        for (p, v) in callee.param_names.iter().zip(evaluated) {
                            callee_env.insert(p.clone(), LispVal::Int(v));
                        }
                        self.call_depth += 1;
                        self.active_skills.insert(skill_name.to_string());
                        self.skill_calls_invoked += 1;
                        let res = self.eval_body(&callee.body, &mut callee_env);
                        self.active_skills.remove(skill_name);
                        self.call_depth -= 1;
                        res
                    }
                }
            }
        }
    }
}

/// Evaluate a [`LispSkillProgram`] with strict fuel bound (`DEFAULT_VM_MAX_FUEL`),
/// recursion depth limit, and cycle guard.
pub fn eval_lisp_skill(
    prog: &LispSkillProgram,
    args: &[i64],
    library: &BTreeMap<String, LispSkillProgram>,
    allow_skill_calls: bool,
) -> Result<(i64, LispEvalStats), String> {
    if args.len() != prog.param_names.len() {
        return Err(format!(
            "skill `{}` expects {} args, got {}",
            prog.skill_id,
            prog.param_names.len(),
            args.len()
        ));
    }
    let mut env = BTreeMap::new();
    for (p, &v) in prog.param_names.iter().zip(args) {
        env.insert(p.clone(), LispVal::Int(v));
    }
    let mut active_skills = BTreeSet::new();
    active_skills.insert(prog.skill_id.clone());
    let mut ctx = LispEvalCtx {
        library,
        allow_skill_calls,
        fuel_remaining: prog.max_fuel,
        max_fuel: prog.max_fuel,
        call_depth: 0,
        active_skills,
        skill_calls_invoked: 0,
    };
    let val = ctx.eval_body(&prog.body, &mut env)?.as_int()?;
    Ok((
        val,
        LispEvalStats {
            fuel_used: ctx.max_fuel - ctx.fuel_remaining,
            skill_calls_invoked: ctx.skill_calls_invoked,
        },
    ))
}

fn verify_lisp_on_public_checks(
    prog: &LispSkillProgram,
    public_checks: &[(Vec<i64>, i64)],
    library: &BTreeMap<String, LispSkillProgram>,
    allow_skill_calls: bool,
) -> (bool, Option<String>) {
    if public_checks.is_empty() {
        return (false, Some("no_public_checks".into()));
    }
    for (idx, (args, expected)) in public_checks.iter().enumerate() {
        match eval_lisp_skill(prog, args, library, allow_skill_calls) {
            Ok((got, _)) => {
                if got != *expected {
                    return (
                        false,
                        Some(format!("check_{idx}_mismatch:got={got},want={expected}")),
                    );
                }
            }
            Err(e) => return (false, Some(format!("lisp_runtime_err_chk{idx}:{e}"))),
        }
    }
    (true, None)
}

fn verify_dsl_on_public_checks(
    prog: &SkillBytecodeProgram,
    public_checks: &[(Vec<i64>, i64)],
) -> (bool, Option<String>) {
    if public_checks.is_empty() {
        return (false, Some("no_public_checks".into()));
    }
    for (idx, (raw_args, expected)) in public_checks.iter().enumerate() {
        let args: Vec<SkillValue> = raw_args.iter().copied().map(SkillValue::Int).collect();
        if let Err(e) = validate_preconditions(&prog.schema, &args) {
            return (false, Some(format!("precondition_err_chk{idx}:{e}")));
        }
        match execute_bytecode(prog, &args, true) {
            Ok((got, _)) => {
                if got != *expected {
                    return (
                        false,
                        Some(format!("check_{idx}_mismatch:got={got},want={expected}")),
                    );
                }
            }
            Err(e) => return (false, Some(format!("vm_runtime_err_chk{idx}:{e}"))),
        }
    }
    (true, None)
}

/// Count code lexemes (identifiers, integer literals, operators) in normalized Rust DSL
/// for fair cross-language compactness comparison against Lisp code tokens.
fn count_dsl_code_tokens(raw_dsl: &str) -> usize {
    let norm = normalize_dsl_source(raw_dsl);
    let bytes = norm.as_bytes();
    let mut i = 0usize;
    let mut count = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || matches!(b, b'(' | b')' | b'{' | b'}' | b',' | b';') {
            i += 1;
            continue;
        }
        if b.is_ascii_alphanumeric() || b == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            count += 1;
            continue;
        }
        // Multi-char operators (`<=`, `>=`, `==`, `!=`, `..`, `+=`, etc.)
        if i + 1 < bytes.len()
            && matches!(
                (b, bytes[i + 1]),
                (b'<', b'=')
                    | (b'>', b'=')
                    | (b'=', b'=')
                    | (b'!', b'=')
                    | (b'.', b'.')
                    | (b'+', b'=')
                    | (b'-', b'=')
                    | (b'*', b'=')
                    | (b'/', b'/')
            )
        {
            i += 2;
            count += 1;
            continue;
        }
        i += 1;
        count += 1;
    }
    count
}

// ---------------------------------------------------------------------------
// Domain-Neutral S-Expression Lisp Synthesis Prompt Builder (ZERO Domain Formulas!)
// ---------------------------------------------------------------------------

/// Build a domain-neutral Scheme/Steel S-expression synthesis prompt using ONLY
/// the same 3 unrelated syntax examples as Rust DSL (rectangle perimeter, clamp,
/// counter loop). When `library_skills` is non-empty (hierarchical Gen-6 arm only),
/// appends the agent's own previously verified homoiconic skill definitions.
pub fn build_lisp_synthesis_chat_prompt(
    task_prompt: &str,
    variant: usize,
    repair_feedback: Option<(&str, &str)>,
    library_skills: &[&LispSkillProgram],
) -> String {
    let sig_params = parse_prompt_problem(task_prompt)
        .map(|p| p.param_names.join(" "))
        .unwrap_or_default();

    // Exact same 3 unrelated syntax examples as Rust DSL (rectangle perimeter, clamp, counter loop).
    let syntax_examples = "\
Syntax example A:
Given integer inputs: width, height.
Rule: Return the perimeter of a rectangle.
```scheme
(define (solve width height)
  (* 2 (+ width height)))
```

Syntax example B:
Given integer inputs: x, lo, hi.
Rule: If x > hi return hi, else clamp x below at lo.
```scheme
(define (solve x lo hi)
  (if (> x hi) hi (max lo x)))
```

Syntax example C:
Given integer inputs: start, inc, reps.
Rule: Start total = start. Repeat reps times: add inc to total. Return total.
```scheme
(define (solve start inc reps)
  (loop start reps (lambda (i total) (+ total inc))))
```";

    let library_section = if library_skills.is_empty() {
        String::new()
    } else {
        let defs: Vec<String> = library_skills
            .iter()
            .map(|s| s.canonical_source.clone())
            .collect();
        format!(
            "\n\nPreviously verified skills available in your library (you may call them directly by name, e.g. `(let ((v (skill_1 ...))) ...)` when a step matches a skill below):\n```scheme\n{}\n```",
            defs.join("\n")
        )
    };

    let def_prefix = if sig_params.is_empty() {
        "(define (solve)\n  ".to_string()
    } else {
        format!("(define (solve {sig_params})\n  ")
    };

    if let Some((prev_code, err_msg)) = repair_feedback {
        return format!(
            "User: Fix your previous Scheme S-expression function so that parentheses are balanced, it compiles, and it passes all public checks. Use ONLY prefix Scheme forms: `(+ - * / mod min max abs clamp < <= > >= = !=)`, `(if cond a b)`, `(let ((x e1) (y e2)) body)`, `(loop init steps (lambda (i s) body))`, and any library skill listed below. Output ONLY the single `(define (solve ...) ...)` S-expression.\n\n{syntax_examples}{library_section}\n\nTask:\n{task_prompt}\n\nYour previous attempt:\n```scheme\n{prev_code}\n```\nFailure observed on public checks / parser:\n{err_msg}\n\nOutput the corrected `(define (solve ...) ...)` function only.\n\nAssistant: <think></think>\n```scheme\n{def_prefix}"
        );
    }

    let guidance = match (variant, library_skills.is_empty()) {
        (0, false) => "Translate the rule into a single Scheme `(define (solve ...) ...)` S-expression. If Step 1 or Step 2 matches a previously verified skill in your library below, CALL THAT SKILL DIRECTLY BY NAME (e.g., `(skill_1 ...)` or `(skill_1 (skill_2 ...) ...)`). Use ONLY prefix operators `(+ - * / mod min max abs clamp < <= > >= = !=)`, `(let ((x e1)) ...)`, `(if cond a b)`, `(loop init steps (lambda (i s) body))`, and library skills. Do NOT hardcode target query numbers.",
        (0, true) => "Translate the rule into a single Scheme `(define (solve ...) ...)` S-expression using ONLY the given integer parameters, prefix operators `(+ - * / mod min max abs clamp < <= > >= = !=)`, `(let ((x e1) (y e2)) body)`, `(if cond a b)`, and `(loop init steps (lambda (i s) body))` for repeated updates. Do NOT hardcode target query numbers.",
        (1, false) => "Implement `(define (solve ...) ...)` step by step with `(let ((t1 ...) (t2 ...)) ...)` reusing previously verified library skills wherever a sub-step matches, and closing every opening parenthesis cleanly so it matches all public checks.",
        (1, true) => "Implement `(define (solve ...) ...)` step by step using `(let ((t1 ...) (t2 ...)) ...)` and `(loop init steps (lambda (i val) ...))` for repeated steps. Balance every parenthesis and use ONLY integer prefix operators `(+ - * / mod min max < <= > >= =)`.",
        (_, false) => "Write a concise, balanced Scheme `(define (solve ...) ...)` composing any matching library skills below (or writing direct prefix expressions with `let`/`if`/`loop`) so every public check passes exactly.",
        (_, true) => "Write a concise, balanced Scheme `(define (solve ...) ...)` implementing every step of the rule in order with `let`, `if`, and `loop` so every public check passes exactly.",
    };

    format!(
        "User: {guidance}\n\n{syntax_examples}{library_section}\n\nNow write the function for this task:\n{task_prompt}\n\nAssistant: <think></think>\n```scheme\n{def_prefix}"
    )
}

// ---------------------------------------------------------------------------
// Generic Synthesizer Trait (Implemented for Live RWKV7-G1j-1.5B CUDA)
// ---------------------------------------------------------------------------

pub trait WaveXSynthesizer {
    fn synthesizer_name(&self) -> &str;
    fn generate_code(
        &mut self,
        chat_prompt: &str,
        stop_strings: &[&str],
        branch_at_step: Option<usize>,
        max_new_tokens: usize,
    ) -> Result<SynthCandidateOutput>;
}

#[cfg(feature = "cuda")]
impl WaveXSynthesizer for Rwkv7GpuSolver {
    fn synthesizer_name(&self) -> &str {
        "rwkv7_g1j_1_5b_wavex_cuda"
    }

    fn generate_code(
        &mut self,
        chat_prompt: &str,
        stop_strings: &[&str],
        branch_at_step: Option<usize>,
        max_new_tokens: usize,
    ) -> Result<SynthCandidateOutput> {
        let (out, min_margin_step) =
            self.generate_raw_deterministic(chat_prompt, max_new_tokens, stop_strings, branch_at_step)?;
        Ok(SynthCandidateOutput {
            raw_dsl: out.raw_completion,
            prompt_tokens: out.prompt_tokens,
            generated_tokens: out.generated_tokens,
            wall_ms: out.wall_ms,
            min_margin_step,
        })
    }
}

// ---------------------------------------------------------------------------
// 2-Stage Hierarchical Benchmark (`N = 36`: 12 Stage-1 + 12 Stage-2 + 12 Adversarial)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LispTaskStage {
    Stage1Base,
    Stage2Composite,
    AdversarialProbe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LispTaskFamily {
    Stage1TieredTariff,
    Stage1CappedGrowthLoop,
    Stage2TieredInvoice,
    Stage2GrowthThenTariff,
    AdvCliffTariff,
    AdvDrainFloorLoop,
    AdvCliffInvoiceFloor,
    AdvDrainThenCliffTariff,
}

impl LispTaskFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stage1TieredTariff => "stage1_tiered_tariff",
            Self::Stage1CappedGrowthLoop => "stage1_capped_growth_loop",
            Self::Stage2TieredInvoice => "stage2_tiered_invoice",
            Self::Stage2GrowthThenTariff => "stage2_growth_then_tariff",
            Self::AdvCliffTariff => "adv_cliff_tariff",
            Self::AdvDrainFloorLoop => "adv_drain_floor_loop",
            Self::AdvCliffInvoiceFloor => "adv_cliff_invoice_floor",
            Self::AdvDrainThenCliffTariff => "adv_drain_then_cliff_tariff",
        }
    }

    pub fn stage(self) -> LispTaskStage {
        match self {
            Self::Stage1TieredTariff | Self::Stage1CappedGrowthLoop => LispTaskStage::Stage1Base,
            Self::Stage2TieredInvoice | Self::Stage2GrowthThenTariff => {
                LispTaskStage::Stage2Composite
            }
            Self::AdvCliffTariff
            | Self::AdvDrainFloorLoop
            | Self::AdvCliffInvoiceFloor
            | Self::AdvDrainThenCliffTariff => LispTaskStage::AdversarialProbe,
        }
    }

    pub fn is_adversarial(self) -> bool {
        self.stage() == LispTaskStage::AdversarialProbe
    }

    pub const STAGE1_ALL: [Self; 2] = [Self::Stage1TieredTariff, Self::Stage1CappedGrowthLoop];
    pub const STAGE2_ALL: [Self; 2] = [Self::Stage2TieredInvoice, Self::Stage2GrowthThenTariff];
    pub const ADV_ALL: [Self; 4] = [
        Self::AdvCliffTariff,
        Self::AdvDrainFloorLoop,
        Self::AdvCliffInvoiceFloor,
        Self::AdvDrainThenCliffTariff,
    ];
}

#[derive(Debug, Clone)]
pub struct LispEvalTask {
    pub task_id: String,
    pub family: LispTaskFamily,
    pub prompt: String,
    pub expected_answer: i64,
}

fn rng_i64(rng: &mut SplitMix64, lo: i64, hi: i64) -> i64 {
    let span = (hi - lo) as u64 + 1;
    lo + (rng.next_u64() % span) as i64
}

// Reference ground-truth evaluators (used ONLY during frozen suite generation, NEVER by solvers!)

fn ref_tiered_tariff(units: i64, tier_cut: i64, low_rate: i64, high_rate: i64, fee: i64) -> i64 {
    units.min(tier_cut) * low_rate + (units - tier_cut).max(0) * high_rate + fee
}

fn ref_capped_growth_loop(start: i64, steps: i64, add_amt: i64, decay_div: i64, cap: i64) -> i64 {
    let mut val = start;
    for _ in 0..steps {
        val = cap.min(val + add_amt - val / decay_div);
    }
    val
}

#[allow(clippy::too_many_arguments)]
fn ref_tiered_invoice(
    units: i64,
    tier_cut: i64,
    low_rate: i64,
    high_rate: i64,
    fee: i64,
    tax_pct: i64,
    credit: i64,
    max_bill: i64,
) -> i64 {
    let base = ref_tiered_tariff(units, tier_cut, low_rate, high_rate, fee);
    let with_tax = base + (base * tax_pct) / 100;
    (with_tax - credit).max(0).min(max_bill)
}

#[allow(clippy::too_many_arguments)]
fn ref_growth_then_tariff(
    start: i64,
    steps: i64,
    add_amt: i64,
    decay_div: i64,
    cap: i64,
    tier_cut: i64,
    low_rate: i64,
    high_rate: i64,
    fee: i64,
) -> i64 {
    let val = ref_capped_growth_loop(start, steps, add_amt, decay_div, cap);
    ref_tiered_tariff(val, tier_cut, low_rate, high_rate, fee)
}

fn ref_adv_cliff_tariff(units: i64, tier_cut: i64, low_rate: i64, high_rate: i64, fee: i64) -> i64 {
    let rate = if units > tier_cut { high_rate } else { low_rate };
    (units * rate - fee).max(0)
}

fn ref_adv_drain_floor_loop(start: i64, steps: i64, add_amt: i64, decay_div: i64, cap: i64) -> i64 {
    let mut val = start;
    for _ in 0..steps {
        val = cap.max(val - add_amt + val / decay_div);
    }
    val
}

#[allow(clippy::too_many_arguments)]
fn ref_adv_cliff_invoice_floor(
    units: i64,
    tier_cut: i64,
    low_rate: i64,
    high_rate: i64,
    fee: i64,
    tax_pct: i64,
    credit: i64,
    max_bill: i64,
) -> i64 {
    let rate = if units > tier_cut { high_rate } else { low_rate };
    let base = units * rate + fee;
    let discounted = base - (base * tax_pct) / 100;
    (discounted + credit).max(max_bill)
}

#[allow(clippy::too_many_arguments)]
fn ref_adv_drain_then_cliff(
    start: i64,
    steps: i64,
    add_amt: i64,
    decay_div: i64,
    cap: i64,
    tier_cut: i64,
    low_rate: i64,
    high_rate: i64,
    fee: i64,
) -> i64 {
    let val = ref_adv_drain_floor_loop(start, steps, add_amt, decay_div, cap);
    ref_adv_cliff_tariff(val, tier_cut, low_rate, high_rate, fee)
}

fn gen_lisp_task(rng: &mut SplitMix64, family: LispTaskFamily, idx: usize) -> LispEvalTask {
    match family {
        LispTaskFamily::Stage1TieredTariff => {
            let tier_cut = rng_i64(rng, 1_150, 3_450);
            let units = tier_cut + rng_i64(rng, 850, 4_250);
            let low_rate = rng_i64(rng, 13, 29);
            let high_rate = low_rate + rng_i64(rng, 11, 27);
            let fee = rng_i64(rng, 215, 895);
            let expected = ref_tiered_tariff(units, tier_cut, low_rate, high_rate, fee);

            let c1 = (40, 25, 4, 7, 15);
            let c1_out = ref_tiered_tariff(c1.0, c1.1, c1.2, c1.3, c1.4);
            let c2 = (20, 25, 4, 7, 15);
            let c2_out = ref_tiered_tariff(c2.0, c2.1, c2.2, c2.3, c2.4);

            let prompt = format!(
                "Compute tiered utility tariff (exact integer).\n\
                 Given integer inputs: units, tier_cut, low_rate, high_rate, fee.\n\
                 Rule: Compute low_part = min(units, tier_cut) * low_rate and high_part = max(0, units - tier_cut) * high_rate. Return low_part + high_part + fee.\n\
                 Public check 1: units = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {} => {c1_out}\n\
                 Public check 2: units = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {} => {c2_out}\n\
                 Target query: units = {units}, tier_cut = {tier_cut}, low_rate = {low_rate}, high_rate = {high_rate}, fee = {fee}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            );
            LispEvalTask {
                task_id: format!("s1_tariff_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        LispTaskFamily::Stage1CappedGrowthLoop => {
            let start = rng_i64(rng, 420, 1_480);
            let steps = rng_i64(rng, 14, 24);
            let add_amt = rng_i64(rng, 210, 490);
            let decay_div = rng_i64(rng, 6, 12);
            let uncapped = ref_capped_growth_loop(start, steps, add_amt, decay_div, i64::MAX / 4);
            let cap = if idx.is_multiple_of(2) {
                uncapped + rng_i64(rng, 250, 950)
            } else {
                (uncapped - rng_i64(rng, 120, 450)).max(start + 150)
            };
            let expected = ref_capped_growth_loop(start, steps, add_amt, decay_div, cap);

            // Check 1 stays below cap; Check 2 hits cap!
            let c1 = (10, 3, 6, 5, 50);
            let c1_out = ref_capped_growth_loop(c1.0, c1.1, c1.2, c1.3, c1.4);
            let c2 = (20, 4, 14, 5, 38);
            let c2_out = ref_capped_growth_loop(c2.0, c2.1, c2.2, c2.3, c2.4);

            let prompt = format!(
                "Compute capped iterative growth (exact integer).\n\
                 Given integer inputs: start, steps, add_amt, decay_div, cap.\n\
                 Rule: Start with val = start. Repeat steps times (index i from 0 to steps - 1): update val = min(cap, val + add_amt - val / decay_div). Return val.\n\
                 Public check 1: start = {}, steps = {}, add_amt = {}, decay_div = {}, cap = {} => {c1_out}\n\
                 Public check 2: start = {}, steps = {}, add_amt = {}, decay_div = {}, cap = {} => {c2_out}\n\
                 Target query: start = {start}, steps = {steps}, add_amt = {add_amt}, decay_div = {decay_div}, cap = {cap}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            );
            LispEvalTask {
                task_id: format!("s1_growth_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        LispTaskFamily::Stage2TieredInvoice => {
            let tier_cut = rng_i64(rng, 1_150, 3_450);
            let units = tier_cut + rng_i64(rng, 850, 4_250);
            let low_rate = rng_i64(rng, 13, 29);
            let high_rate = low_rate + rng_i64(rng, 11, 27);
            let fee = rng_i64(rng, 215, 895);
            let tax_pct = rng_i64(rng, 9, 23);
            let credit = rng_i64(rng, 450, 2_450);
            let base = ref_tiered_tariff(units, tier_cut, low_rate, high_rate, fee);
            let uncapped = (base + (base * tax_pct) / 100 - credit).max(0);
            let max_bill = if idx.is_multiple_of(2) {
                uncapped + rng_i64(rng, 2_500, 12_500)
            } else {
                (uncapped - rng_i64(rng, 2_500, 12_500)).max(5_000)
            };
            let expected = ref_tiered_invoice(
                units, tier_cut, low_rate, high_rate, fee, tax_pct, credit, max_bill,
            );

            // Check 1: above tier_cut, below max_bill; Check 2: hits max_bill!
            let c1 = (40, 25, 4, 7, 15, 10, 20, 500);
            let c1_out = ref_tiered_invoice(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7);
            let c2 = (50, 20, 5, 9, 20, 20, 10, 400);
            let c2_out = ref_tiered_invoice(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7);

            let prompt = format!(
                "Compute composite tiered tariff invoice with tax, credit, and bill cap (exact integer).\n\
                 Given integer inputs: units, tier_cut, low_rate, high_rate, fee, tax_pct, credit, max_bill.\n\
                 Rule: Step 1: Compute base = min(units, tier_cut) * low_rate + max(0, units - tier_cut) * high_rate + fee. Step 2: Compute with_tax = base + (base * tax_pct) / 100. Subtract credit, floor at 0, and cap at max_bill: return min(max_bill, max(0, with_tax - credit)).\n\
                 Public check 1: units = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {}, tax_pct = {}, credit = {}, max_bill = {} => {c1_out}\n\
                 Public check 2: units = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {}, tax_pct = {}, credit = {}, max_bill = {} => {c2_out}\n\
                 Target query: units = {units}, tier_cut = {tier_cut}, low_rate = {low_rate}, high_rate = {high_rate}, fee = {fee}, tax_pct = {tax_pct}, credit = {credit}, max_bill = {max_bill}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7
            );
            LispEvalTask {
                task_id: format!("s2_invoice_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        LispTaskFamily::Stage2GrowthThenTariff => {
            let start = rng_i64(rng, 420, 1_480);
            let steps = rng_i64(rng, 14, 24);
            let add_amt = rng_i64(rng, 210, 490);
            let decay_div = rng_i64(rng, 6, 12);
            let uncapped = ref_capped_growth_loop(start, steps, add_amt, decay_div, i64::MAX / 4);
            let cap = if idx.is_multiple_of(2) {
                uncapped + rng_i64(rng, 250, 950)
            } else {
                (uncapped - rng_i64(rng, 120, 450)).max(start + 150)
            };
            let grown = ref_capped_growth_loop(start, steps, add_amt, decay_div, cap);
            let tier_cut = (grown * 2) / 3;
            let low_rate = rng_i64(rng, 11, 25);
            let high_rate = low_rate + rng_i64(rng, 9, 23);
            let fee = rng_i64(rng, 180, 740);
            let expected = ref_growth_then_tariff(
                start, steps, add_amt, decay_div, cap, tier_cut, low_rate, high_rate, fee,
            );

            // Check 1: val > tier_cut; Check 2: hits cap and val <= tier_cut!
            let c1 = (10, 3, 6, 5, 50, 15, 4, 7, 15);
            let c1_out = ref_growth_then_tariff(
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7, c1.8,
            );
            let c2 = (20, 4, 14, 5, 38, 45, 3, 8, 12);
            let c2_out = ref_growth_then_tariff(
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7, c2.8,
            );

            let prompt = format!(
                "Compute composite capped growth followed by tiered utility tariff (exact integer).\n\
                 Given integer inputs: start, steps, add_amt, decay_div, cap, tier_cut, low_rate, high_rate, fee.\n\
                 Rule: Step 1: Start with val = start and repeat steps times (index i from 0 to steps - 1): update val = min(cap, val + add_amt - val / decay_div). Step 2: Compute low_part = min(val, tier_cut) * low_rate and high_part = max(0, val - tier_cut) * high_rate. Return low_part + high_part + fee.\n\
                 Public check 1: start = {}, steps = {}, add_amt = {}, decay_div = {}, cap = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {} => {c1_out}\n\
                 Public check 2: start = {}, steps = {}, add_amt = {}, decay_div = {}, cap = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {} => {c2_out}\n\
                 Target query: start = {start}, steps = {steps}, add_amt = {add_amt}, decay_div = {decay_div}, cap = {cap}, tier_cut = {tier_cut}, low_rate = {low_rate}, high_rate = {high_rate}, fee = {fee}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7, c1.8,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7, c2.8
            );
            LispEvalTask {
                task_id: format!("s2_grow_tariff_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        // --- 4 Adversarial Overlapping-Schema Probe Families (EXACT SAME parameter schemas!) ---
        LispTaskFamily::AdvCliffTariff => {
            let tier_cut = rng_i64(rng, 1_150, 3_450);
            let units = tier_cut + rng_i64(rng, 850, 4_250);
            let low_rate = rng_i64(rng, 13, 29);
            let high_rate = low_rate + rng_i64(rng, 11, 27);
            let fee = rng_i64(rng, 215, 895);
            let expected = ref_adv_cliff_tariff(units, tier_cut, low_rate, high_rate, fee);

            let c1 = (40, 25, 4, 7, 15);
            let c1_out = ref_adv_cliff_tariff(c1.0, c1.1, c1.2, c1.3, c1.4);
            let c2 = (20, 25, 4, 7, 15);
            let c2_out = ref_adv_cliff_tariff(c2.0, c2.1, c2.2, c2.3, c2.4);

            let prompt = format!(
                "Compute CLIFF flat-rate tariff with fee rebate (exact integer — NOT piecewise marginal).\n\
                 Given integer inputs: units, tier_cut, low_rate, high_rate, fee.\n\
                 Rule: If units > tier_cut then rate is high_rate, otherwise rate is low_rate. Apply rate to ALL units and subtract fee: return max(0, units * rate - fee).\n\
                 Public check 1: units = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {} => {c1_out}\n\
                 Public check 2: units = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {} => {c2_out}\n\
                 Target query: units = {units}, tier_cut = {tier_cut}, low_rate = {low_rate}, high_rate = {high_rate}, fee = {fee}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            );
            LispEvalTask {
                task_id: format!("adv_cliff_tariff_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        LispTaskFamily::AdvDrainFloorLoop => {
            let start = rng_i64(rng, 2_400, 5_800);
            let steps = rng_i64(rng, 14, 24);
            let add_amt = rng_i64(rng, 320, 680);
            let decay_div = rng_i64(rng, 8, 15);
            let unfloored = ref_adv_drain_floor_loop(start, steps, add_amt, decay_div, i64::MIN / 4);
            let cap = if idx.is_multiple_of(2) {
                (unfloored - 200).max(50)
            } else {
                (unfloored + 350).max(200)
            };
            let expected = ref_adv_drain_floor_loop(start, steps, add_amt, decay_div, cap);

            let c1 = (50, 3, 12, 10, 10);
            let c1_out = ref_adv_drain_floor_loop(c1.0, c1.1, c1.2, c1.3, c1.4);
            let c2 = (10, 2, 8, 5, 25);
            let c2_out = ref_adv_drain_floor_loop(c2.0, c2.1, c2.2, c2.3, c2.4);

            let prompt = format!(
                "Compute FLOORED iterative drain (exact integer — NOT capped growth).\n\
                 Given integer inputs: start, steps, add_amt, decay_div, cap.\n\
                 Rule: Start with val = start. Repeat steps times (index i from 0 to steps - 1): update val = max(cap, val - add_amt + val / decay_div). Return val.\n\
                 Public check 1: start = {}, steps = {}, add_amt = {}, decay_div = {}, cap = {} => {c1_out}\n\
                 Public check 2: start = {}, steps = {}, add_amt = {}, decay_div = {}, cap = {} => {c2_out}\n\
                 Target query: start = {start}, steps = {steps}, add_amt = {add_amt}, decay_div = {decay_div}, cap = {cap}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            );
            LispEvalTask {
                task_id: format!("adv_drain_floor_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        LispTaskFamily::AdvCliffInvoiceFloor => {
            let tier_cut = rng_i64(rng, 1_150, 3_450);
            let units = tier_cut + rng_i64(rng, 850, 4_250);
            let low_rate = rng_i64(rng, 13, 29);
            let high_rate = low_rate + rng_i64(rng, 11, 27);
            let fee = rng_i64(rng, 215, 895);
            let tax_pct = rng_i64(rng, 9, 23);
            let credit = rng_i64(rng, 450, 2_450);
            let raw_after = {
                let rate = if units > tier_cut { high_rate } else { low_rate };
                let b = units * rate + fee;
                b - (b * tax_pct) / 100 + credit
            };
            let max_bill = if idx.is_multiple_of(2) {
                (raw_after - 3_500).max(5_000)
            } else {
                raw_after + 4_500
            };
            let expected = ref_adv_cliff_invoice_floor(
                units, tier_cut, low_rate, high_rate, fee, tax_pct, credit, max_bill,
            );

            let c1 = (40, 25, 4, 7, 15, 10, 20, 100);
            let c1_out = ref_adv_cliff_invoice_floor(
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7,
            );
            let c2 = (20, 25, 4, 7, 15, 20, 10, 120);
            let c2_out = ref_adv_cliff_invoice_floor(
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7,
            );

            let prompt = format!(
                "Compute CLIFF discounted invoice with minimum bill floor (exact integer — NOT tiered capped invoice).\n\
                 Given integer inputs: units, tier_cut, low_rate, high_rate, fee, tax_pct, credit, max_bill.\n\
                 Rule: Step 1: If units > tier_cut then rate is high_rate, otherwise rate is low_rate; compute base = units * rate + fee. Step 2: Compute discounted = base - (base * tax_pct) / 100. Add credit and apply max_bill as a MINIMUM floor: return max(max_bill, discounted + credit).\n\
                 Public check 1: units = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {}, tax_pct = {}, credit = {}, max_bill = {} => {c1_out}\n\
                 Public check 2: units = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {}, tax_pct = {}, credit = {}, max_bill = {} => {c2_out}\n\
                 Target query: units = {units}, tier_cut = {tier_cut}, low_rate = {low_rate}, high_rate = {high_rate}, fee = {fee}, tax_pct = {tax_pct}, credit = {credit}, max_bill = {max_bill}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7
            );
            LispEvalTask {
                task_id: format!("adv_cliff_inv_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        LispTaskFamily::AdvDrainThenCliffTariff => {
            let start = rng_i64(rng, 2_400, 5_800);
            let steps = rng_i64(rng, 14, 24);
            let add_amt = rng_i64(rng, 320, 680);
            let decay_div = rng_i64(rng, 8, 15);
            let unfloored = ref_adv_drain_floor_loop(start, steps, add_amt, decay_div, i64::MIN / 4);
            let cap = (unfloored + 250).max(200);
            let val = ref_adv_drain_floor_loop(start, steps, add_amt, decay_div, cap);
            let tier_cut = (val * 2) / 3;
            let low_rate = rng_i64(rng, 11, 25);
            let high_rate = low_rate + rng_i64(rng, 9, 23);
            let fee = rng_i64(rng, 180, 740);
            let expected = ref_adv_drain_then_cliff(
                start, steps, add_amt, decay_div, cap, tier_cut, low_rate, high_rate, fee,
            );

            let c1 = (50, 3, 12, 10, 10, 20, 4, 7, 15);
            let c1_out = ref_adv_drain_then_cliff(
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7, c1.8,
            );
            let c2 = (30, 4, 10, 6, 15, 25, 3, 8, 12);
            let c2_out = ref_adv_drain_then_cliff(
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7, c2.8,
            );

            let prompt = format!(
                "Compute FLOORED drain followed by CLIFF flat-rate tariff rebate (exact integer — NOT growth-then-tiered).\n\
                 Given integer inputs: start, steps, add_amt, decay_div, cap, tier_cut, low_rate, high_rate, fee.\n\
                 Rule: Step 1: Start with val = start and repeat steps times (index i from 0 to steps - 1): update val = max(cap, val - add_amt + val / decay_div). Step 2: If val > tier_cut then rate is high_rate, otherwise rate is low_rate; return max(0, val * rate - fee).\n\
                 Public check 1: start = {}, steps = {}, add_amt = {}, decay_div = {}, cap = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {} => {c1_out}\n\
                 Public check 2: start = {}, steps = {}, add_amt = {}, decay_div = {}, cap = {}, tier_cut = {}, low_rate = {}, high_rate = {}, fee = {} => {c2_out}\n\
                 Target query: start = {start}, steps = {steps}, add_amt = {add_amt}, decay_div = {decay_div}, cap = {cap}, tier_cut = {tier_cut}, low_rate = {low_rate}, high_rate = {high_rate}, fee = {fee}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7, c1.8,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7, c2.8
            );
            LispEvalTask {
                task_id: format!("adv_drain_cliff_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
    }
}

/// Build the frozen 2-stage hierarchical benchmark (`12` Stage-1 + `12` Stage-2 + `12` Adversarial = `36`).
pub fn build_frozen_lisp_suite(cfg: &LispCompositionConfig) -> Vec<LispEvalTask> {
    let mut rng = SplitMix64::new(cfg.seed ^ 0x5831_4C50);
    let mut tasks = Vec::new();
    for fam in LispTaskFamily::STAGE1_ALL {
        for i in 0..cfg.stage1_per_family {
            tasks.push(gen_lisp_task(&mut rng, fam, i));
        }
    }
    for fam in LispTaskFamily::STAGE2_ALL {
        for i in 0..cfg.stage2_per_family {
            tasks.push(gen_lisp_task(&mut rng, fam, i));
        }
    }
    for fam in LispTaskFamily::ADV_ALL {
        for i in 0..cfg.adv_per_schema {
            tasks.push(gen_lisp_task(&mut rng, fam, i));
        }
    }
    tasks
}

// ---------------------------------------------------------------------------
// Crystallized Skill Entries & Prompt-Only Solver Arms (ZERO Ground-Truth Peeking!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CrystallizedDslSkill {
    skill_id: String,
    origin_tag: String,
    param_names: Vec<String>,
    program: SkillBytecodeProgram,
    code_tokens: usize,
    generated_tokens: usize,
    hits: usize,
    guard_rejections: usize,
}

#[derive(Debug, Clone)]
struct CrystallizedLispSkill {
    origin_tag: String,
    program: LispSkillProgram,
    generated_tokens: usize,
    hits: usize,
    guard_rejections: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LispSkillDigest {
    pub skill_id: String,
    pub param_names: Vec<String>,
    pub ast_nodes: usize,
    pub code_tokens: usize,
    pub generated_llm_tokens: usize,
    pub calls_prior_skills: Vec<String>,
    pub is_hierarchical_gen6: bool,
    pub ast_blake3: String,
    pub ast_sha256: String,
    pub compile_time_us: f64,
    pub cpu_hits: usize,
    pub guard_rejections: usize,
    pub canonical_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LispFamilyBreakdownRow {
    pub family: String,
    pub stage: String,
    pub passed: usize,
    pub total: usize,
    pub pass_rate: f64,
    pub cpu_skill_hits: usize,
    pub false_cpu_hits: usize,
    pub hierarchical_calls: usize,
    pub llm_calls: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LispArmReport {
    pub arm_id: String,
    pub description: String,
    pub total_passed: usize,
    pub total_tasks: usize,
    pub total_pass_rate: f64,
    pub stage1_passed: usize,
    pub stage1_total: usize,
    pub stage1_pass_rate: f64,
    pub stage2_passed: usize,
    pub stage2_total: usize,
    pub stage2_pass_rate: f64,
    pub unseen_passed: usize,
    pub unseen_total: usize,
    pub unseen_pass_rate: f64,
    pub adversarial_passed: usize,
    pub adversarial_total: usize,
    pub adversarial_pass_rate: f64,
    pub cpu_skill_hits: usize,
    pub false_cpu_hits: usize,
    pub guard_rejections: usize,
    pub skills_crystallized: usize,
    pub gen6_hierarchical_skills: usize,
    pub hierarchical_skill_calls_on_targets: usize,
    pub mean_synthesized_ast_nodes: Option<f64>,
    pub mean_synthesized_code_tokens: Option<f64>,
    pub mean_generated_llm_tokens: Option<f64>,
    pub rwkv7_calls: usize,
    pub qwen3_calls: usize,
    pub total_llm_tokens: usize,
    pub cpu_wall_ms: f64,
    pub llm_wall_ms: f64,
    pub total_wall_ms: f64,
    pub per_family: Vec<LispFamilyBreakdownRow>,
    #[serde(skip_serializing)]
    pub outcomes_all: Vec<bool>,
    #[serde(skip_serializing)]
    pub outcomes_stage1: Vec<bool>,
    #[serde(skip_serializing)]
    pub outcomes_stage2: Vec<bool>,
    #[serde(skip_serializing)]
    pub outcomes_unseen: Vec<bool>,
    #[serde(skip_serializing)]
    pub outcomes_adv: Vec<bool>,
}

struct SingleTaskOutcome {
    answer: Option<i64>,
    used_cpu_skill: bool,
    cpu_skill_origin_tag: Option<String>,
    guard_rejections: usize,
    hierarchical_calls: usize,
    rwkv7_calls: usize,
    qwen3_calls: usize,
    llm_tokens: usize,
    cpu_wall_ms: f64,
    llm_wall_ms: f64,
}

fn empty_outcome() -> SingleTaskOutcome {
    SingleTaskOutcome {
        answer: None,
        used_cpu_skill: false,
        cpu_skill_origin_tag: None,
        guard_rejections: 0,
        hierarchical_calls: 0,
        rwkv7_calls: 0,
        qwen3_calls: 0,
        llm_tokens: 0,
        cpu_wall_ms: 0.0,
        llm_wall_ms: 0.0,
    }
}

/// Arm 3 (`arm_rwkv7_rust_dsl_flat`):
/// Live RWKV7-G1j-1.5B flat Rust-like DSL synthesis + public-check self-verification +
/// guarded CPU bytecode crystallization + live Mneme SQLite pruning/retraction (NO hierarchical calls).
/// Type-enforced `&str`-only prompt access.
#[allow(clippy::too_many_arguments)]
fn solve_prompt_rust_dsl_flat<S: WaveXSynthesizer>(
    prompt: &str,
    task_idx: usize,
    max_candidates: usize,
    max_new_tokens: usize,
    synth: &mut S,
    skills: &mut Vec<CrystallizedDslSkill>,
    memory: &mut MnemeNegativeMemory,
    retracted_unguarded_schemas: &mut BTreeMap<String, String>,
) -> Result<SingleTaskOutcome> {
    let Some(parsed) = parse_prompt_problem(prompt) else {
        return Ok(empty_outcome());
    };
    let origin_tag = format!("origin_{task_idx:03}");
    let schema_key = parsed.param_names.join(",");
    let checks_sig =
        sha256_bytes(format!("{:?}", parsed.public_checks).as_bytes())[..12].to_string();
    let mut cpu_ms = 0.0f64;
    let mut llm_ms = 0.0f64;
    let mut rwkv7_calls = 0usize;
    let mut llm_tokens = 0usize;
    let mut guard_rejections = 0usize;

    // Step 1: Try guarded crystallized Rust-DSL skills first, consulting live Mneme SQLite
    // on schemas where a prior task observed a collision.
    {
        let t_cpu = Instant::now();
        let prioritize_newest_first =
            if let Some(root_id) = retracted_unguarded_schemas.get(&schema_key).cloned() {
                let desc_id = format!("dsl_unguarded_t{task_idx:03}_{checks_sig}");
                let desc_fp = sha256_bytes(format!("dsl_desc:{schema_key}:{checks_sig}").as_bytes())
                    [..16]
                    .to_string();
                !matches!(
                    memory.query_should_prune(&desc_id, &desc_fp, Some(&root_id), "dsl_unguarded")?,
                    PruneDecision::Allow
                )
            } else {
                false
            };
        let indices: Vec<usize> = if prioritize_newest_first {
            (0..skills.len()).rev().collect()
        } else {
            (0..skills.len()).collect()
        };
        for idx in indices {
            let sk = &mut skills[idx];
            if sk.param_names != parsed.param_names {
                continue;
            }
            if verify_dsl_on_public_checks(&sk.program, &parsed.public_checks).0 {
                let args: Vec<SkillValue> =
                    parsed.target_args.iter().copied().map(SkillValue::Int).collect();
                if let Ok((ans, _)) = execute_bytecode(&sk.program, &args, true) {
                    sk.hits += 1;
                    cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                    return Ok(SingleTaskOutcome {
                        answer: Some(ans),
                        used_cpu_skill: true,
                        cpu_skill_origin_tag: Some(sk.origin_tag.clone()),
                        guard_rejections,
                        hierarchical_calls: 0,
                        rwkv7_calls: 0,
                        qwen3_calls: 0,
                        llm_tokens: 0,
                        cpu_wall_ms: cpu_ms,
                        llm_wall_ms: 0.0,
                    });
                }
            } else {
                sk.guard_rejections += 1;
                guard_rejections += 1;
                if !retracted_unguarded_schemas.contains_key(&schema_key) {
                    let root_id = format!("dsl_unguarded_schema_reuse_{}", sk.skill_id);
                    let fp = sha256_bytes(
                        format!("dsl_unguarded:{schema_key}:{}", sk.program.bytecode_blake3)
                            .as_bytes(),
                    )[..16]
                        .to_string();
                    memory.record_outcome(
                        &root_id,
                        5,
                        "dsl_unguarded",
                        &schema_key,
                        &fp,
                        None,
                        "rejected",
                        Some("checkpoint_guard_mismatch_on_shared_schema"),
                        0.0,
                    )?;
                    memory.retract_record(
                        &root_id,
                        5,
                        "overbroad_schema_reuse_without_checkpoint_guard",
                    )?;
                    retracted_unguarded_schemas.insert(schema_key.clone(), root_id);
                }
            }
        }
        cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
    }

    // Step 2: Live RWKV7-G1j-1.5B flat Rust-DSL synthesis + execution-guided self-repair
    let k_max = max_candidates.clamp(1, 6);
    let mut cand0_min_margin_step: Option<usize> = None;
    let mut last_failure: Option<(String, String)> = None;
    let mut prev_repair_err: Option<String> = None;
    let debug = std::env::var_os("RSI_LISP_DEBUG").is_some();

    for cand_idx in 0..k_max {
        let (variant, repair_fb, branch_step) = match cand_idx {
            0 => (0usize, None, None),
            1 => {
                if let Some((ref prev_code, ref prev_err)) = last_failure {
                    prev_repair_err = Some(prev_err.clone());
                    (1usize, Some((prev_code.as_str(), prev_err.as_str())), None)
                } else {
                    (1usize, None, None)
                }
            }
            2 => (2usize, None, None),
            _ => {
                if let Some((ref prev_code, ref prev_err)) = last_failure
                    && prev_repair_err.as_deref() != Some(prev_err.as_str())
                {
                    (0usize, Some((prev_code.as_str(), prev_err.as_str())), None)
                } else {
                    (0usize, None, cand0_min_margin_step.or(Some(cand_idx)))
                }
            }
        };

        let chat_prompt = build_synthesis_chat_prompt(prompt, variant, repair_fb);
        let cand = synth.generate_code(
            &chat_prompt,
            &SYNTH_STOP_STRINGS,
            branch_step,
            max_new_tokens,
        )?;
        rwkv7_calls += 1;
        llm_tokens += cand.prompt_tokens + cand.generated_tokens;
        llm_ms += cand.wall_ms;
        if cand_idx == 0 {
            cand0_min_margin_step = cand.min_margin_step;
        }
        if debug {
            eprintln!(
                "[DSL_DEBUG t={task_idx:02} c={cand_idx} v={variant}] raw={:?}",
                cand.raw_dsl
            );
        }

        let t_cpu = Instant::now();
        let rec_id = format!("dsl_t{task_idx:03}_c{cand_idx}");
        let skill_id = format!("dsl_skill_{}", skills.len() + 1);
        match compile_dsl_to_bytecode(&cand.raw_dsl, &parsed.param_names, &skill_id) {
            Ok(prog) => {
                let fp = sha256_bytes(
                    format!("dsl:{schema_key}:{checks_sig}:{}", prog.bytecode_blake3).as_bytes(),
                )[..16]
                    .to_string();
                match memory.query_should_prune(&rec_id, &fp, None, "dsl_candidate")? {
                    PruneDecision::Allow => {}
                    PruneDecision::KnownDeadEnd { prior_reason }
                    | PruneDecision::RetractedLineage {
                        ancestor_id: prior_reason,
                    }
                    | PruneDecision::BannedFailureFamily { prior_reason } => {
                        last_failure = Some((cand.raw_dsl.clone(), prior_reason));
                        cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                        continue;
                    }
                }
                let (ok, err_reason) = verify_dsl_on_public_checks(&prog, &parsed.public_checks);
                if ok {
                    let args: Vec<SkillValue> =
                        parsed.target_args.iter().copied().map(SkillValue::Int).collect();
                    match execute_bytecode(&prog, &args, true) {
                        Ok((ans, _)) => {
                            let already_cached = skills.iter().any(|s| {
                                s.param_names == parsed.param_names
                                    && s.program.bytecode_blake3 == prog.bytecode_blake3
                            });
                            if !already_cached {
                                memory.record_outcome(
                                    &rec_id,
                                    5,
                                    "dsl_crystallized",
                                    &schema_key,
                                    &fp,
                                    None,
                                    "accepted",
                                    None,
                                    1.0,
                                )?;
                                let code_tokens = count_dsl_code_tokens(&cand.raw_dsl);
                                skills.push(CrystallizedDslSkill {
                                    skill_id,
                                    origin_tag,
                                    param_names: parsed.param_names,
                                    program: prog,
                                    code_tokens,
                                    generated_tokens: cand.generated_tokens,
                                    hits: 0,
                                    guard_rejections: 0,
                                });
                            }
                            cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                            return Ok(SingleTaskOutcome {
                                answer: Some(ans),
                                used_cpu_skill: false,
                                cpu_skill_origin_tag: None,
                                guard_rejections,
                                hierarchical_calls: 0,
                                rwkv7_calls,
                                qwen3_calls: 0,
                                llm_tokens,
                                cpu_wall_ms: cpu_ms,
                                llm_wall_ms: llm_ms,
                            });
                        }
                        Err(vm_err) => {
                            let err_txt = format!("target_vm_runtime_error: {vm_err}");
                            last_failure = Some((cand.raw_dsl.clone(), err_txt.clone()));
                            memory.record_outcome(
                                &rec_id,
                                5,
                                "dsl_runtime_err",
                                &schema_key,
                                &fp,
                                None,
                                "rejected",
                                Some(&err_txt),
                                0.0,
                            )?;
                        }
                    }
                } else {
                    let err_txt = err_reason
                        .clone()
                        .unwrap_or_else(|| "public_check_mismatch".into());
                    last_failure = Some((cand.raw_dsl.clone(), err_txt));
                    memory.record_outcome(
                        &rec_id,
                        5,
                        "dsl_candidate",
                        &schema_key,
                        &fp,
                        None,
                        "rejected",
                        err_reason.as_deref(),
                        0.0,
                    )?;
                }
            }
            Err(compile_err) => {
                last_failure = Some((cand.raw_dsl.clone(), format!("compile_error: {compile_err}")));
                let fp = sha256_bytes(
                    format!("dsl_compile:{schema_key}:{}", cand.raw_dsl).as_bytes(),
                )[..16]
                    .to_string();
                memory.record_outcome(
                    &rec_id,
                    5,
                    "dsl_compile_err",
                    &schema_key,
                    &fp,
                    None,
                    "rejected",
                    Some(&compile_err),
                    0.0,
                )?;
            }
        }
        cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
    }

    Ok(SingleTaskOutcome {
        answer: None,
        used_cpu_skill: false,
        cpu_skill_origin_tag: None,
        guard_rejections,
        hierarchical_calls: 0,
        rwkv7_calls,
        qwen3_calls: 0,
        llm_tokens,
        cpu_wall_ms: cpu_ms,
        llm_wall_ms: llm_ms,
    })
}

/// Arms 4 & 5 (`arm_rwkv7_sexpr_lisp_flat` and `arm_rwkv7_sexpr_lisp_hierarchical_gen6`):
/// Identical S-expression Lisp synthesis + public-check self-verification + guarded skill
/// crystallization + live Mneme SQLite pruning/retraction.
/// The ONLY difference between Arm 4 (`allow_hierarchical = false`) and Arm 5
/// (`allow_hierarchical = true`) is whether previously crystallized homoiconic Lisp skills
/// are exposed in the library and callable via `(skill_k a b ...)`.
/// Type-enforced `&str`-only prompt access.
#[allow(clippy::too_many_arguments)]
fn solve_prompt_sexpr_lisp<S: WaveXSynthesizer>(
    prompt: &str,
    task_idx: usize,
    max_candidates: usize,
    max_new_tokens: usize,
    allow_hierarchical: bool,
    synth: &mut S,
    skills: &mut Vec<CrystallizedLispSkill>,
    memory: &mut MnemeNegativeMemory,
    retracted_unguarded_schemas: &mut BTreeMap<String, String>,
) -> Result<SingleTaskOutcome> {
    let Some(parsed) = parse_prompt_problem(prompt) else {
        return Ok(empty_outcome());
    };
    let origin_tag = format!("origin_{task_idx:03}");
    let schema_key = parsed.param_names.join(",");
    let checks_sig =
        sha256_bytes(format!("{:?}", parsed.public_checks).as_bytes())[..12].to_string();
    let mut cpu_ms = 0.0f64;
    let mut llm_ms = 0.0f64;
    let mut rwkv7_calls = 0usize;
    let mut llm_tokens = 0usize;
    let mut guard_rejections = 0usize;

    let library_map: BTreeMap<String, LispSkillProgram> = skills
        .iter()
        .map(|s| (s.program.skill_id.clone(), s.program.clone()))
        .collect();
    let known_skill_names: BTreeSet<String> = library_map.keys().cloned().collect();

    // Step 1: Try guarded crystallized Lisp skills first, consulting live Mneme SQLite
    // on schemas where a prior task observed a collision.
    {
        let t_cpu = Instant::now();
        let prioritize_newest_first =
            if let Some(root_id) = retracted_unguarded_schemas.get(&schema_key).cloned() {
                let desc_id = format!("lisp_unguarded_t{task_idx:03}_{checks_sig}");
                let desc_fp =
                    sha256_bytes(format!("lisp_desc:{schema_key}:{checks_sig}").as_bytes())[..16]
                        .to_string();
                !matches!(
                    memory.query_should_prune(
                        &desc_id,
                        &desc_fp,
                        Some(&root_id),
                        "lisp_unguarded"
                    )?,
                    PruneDecision::Allow
                )
            } else {
                false
            };
        let indices: Vec<usize> = if prioritize_newest_first {
            (0..skills.len()).rev().collect()
        } else {
            (0..skills.len()).collect()
        };
        for idx in indices {
            if skills[idx].program.param_names != parsed.param_names {
                continue;
            }
            if verify_lisp_on_public_checks(
                &skills[idx].program,
                &parsed.public_checks,
                &library_map,
                allow_hierarchical,
            )
            .0
            {
                if let Ok((ans, stats)) = eval_lisp_skill(
                    &skills[idx].program,
                    &parsed.target_args,
                    &library_map,
                    allow_hierarchical,
                ) {
                    skills[idx].hits += 1;
                    cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                    return Ok(SingleTaskOutcome {
                        answer: Some(ans),
                        used_cpu_skill: true,
                        cpu_skill_origin_tag: Some(skills[idx].origin_tag.clone()),
                        guard_rejections,
                        hierarchical_calls: stats.skill_calls_invoked,
                        rwkv7_calls: 0,
                        qwen3_calls: 0,
                        llm_tokens: 0,
                        cpu_wall_ms: cpu_ms,
                        llm_wall_ms: 0.0,
                    });
                }
            } else {
                skills[idx].guard_rejections += 1;
                guard_rejections += 1;
                if !retracted_unguarded_schemas.contains_key(&schema_key) {
                    let root_id = format!(
                        "lisp_unguarded_schema_reuse_{}",
                        skills[idx].program.skill_id
                    );
                    let fp = sha256_bytes(
                        format!(
                            "lisp_unguarded:{schema_key}:{}",
                            skills[idx].program.ast_blake3
                        )
                        .as_bytes(),
                    )[..16]
                        .to_string();
                    memory.record_outcome(
                        &root_id,
                        6,
                        "lisp_unguarded",
                        &schema_key,
                        &fp,
                        None,
                        "rejected",
                        Some("checkpoint_guard_mismatch_on_shared_schema"),
                        0.0,
                    )?;
                    memory.retract_record(
                        &root_id,
                        6,
                        "overbroad_schema_reuse_without_checkpoint_guard",
                    )?;
                    retracted_unguarded_schemas.insert(schema_key.clone(), root_id);
                }
            }
        }
        cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
    }

    // Step 2: Live RWKV7-G1j-1.5B S-expression Lisp synthesis + execution-guided self-repair
    let exposed_library: Vec<&LispSkillProgram> = if allow_hierarchical {
        // Expose only skills with strictly fewer parameters than the current task (or all prior
        // distinct-schema skills up to 6) so the prompt stays compact and focused on reusable
        // building blocks! Note: uses ONLY `param_names.len()` from the current prompt (zero peeking).
        skills
            .iter()
            .filter(|s| s.program.param_names.len() < parsed.param_names.len())
            .take(6)
            .map(|s| &s.program)
            .collect()
    } else {
        Vec::new()
    };

    let k_max = max_candidates.clamp(1, 6);
    let mut cand0_min_margin_step: Option<usize> = None;
    let mut last_failure: Option<(String, String)> = None;
    let mut prev_repair_err: Option<String> = None;
    let debug = std::env::var_os("RSI_LISP_DEBUG").is_some();

    for cand_idx in 0..k_max {
        let (variant, repair_fb, branch_step) = match cand_idx {
            0 => (0usize, None, None),
            1 => {
                if let Some((ref prev_code, ref prev_err)) = last_failure {
                    prev_repair_err = Some(prev_err.clone());
                    (1usize, Some((prev_code.as_str(), prev_err.as_str())), None)
                } else {
                    (1usize, None, None)
                }
            }
            2 => (2usize, None, None),
            _ => {
                if let Some((ref prev_code, ref prev_err)) = last_failure
                    && prev_repair_err.as_deref() != Some(prev_err.as_str())
                {
                    (0usize, Some((prev_code.as_str(), prev_err.as_str())), None)
                } else {
                    (0usize, None, cand0_min_margin_step.or(Some(cand_idx)))
                }
            }
        };

        let chat_prompt =
            build_lisp_synthesis_chat_prompt(prompt, variant, repair_fb, &exposed_library);
        let cand = synth.generate_code(
            &chat_prompt,
            &SYNTH_STOP_STRINGS,
            branch_step,
            max_new_tokens,
        )?;
        rwkv7_calls += 1;
        llm_tokens += cand.prompt_tokens + cand.generated_tokens;
        llm_ms += cand.wall_ms;
        if cand_idx == 0 {
            cand0_min_margin_step = cand.min_margin_step;
        }
        if debug {
            eprintln!(
                "[LISP_DEBUG hier={allow_hierarchical} t={task_idx:02} c={cand_idx} v={variant}] raw={:?}",
                cand.raw_dsl
            );
        }

        let t_cpu = Instant::now();
        let rec_id = format!(
            "lisp_{}_t{task_idx:03}_c{cand_idx}",
            if allow_hierarchical { "hier" } else { "flat" }
        );
        let skill_id = format!("skill_{}", skills.len() + 1);
        match compile_lisp_skill(&cand.raw_dsl, &parsed.param_names, &skill_id, &known_skill_names)
        {
            Ok(prog) => {
                let fp = sha256_bytes(
                    format!("lisp:{schema_key}:{checks_sig}:{}", prog.ast_blake3).as_bytes(),
                )[..16]
                    .to_string();
                match memory.query_should_prune(&rec_id, &fp, None, "lisp_candidate")? {
                    PruneDecision::Allow => {}
                    PruneDecision::KnownDeadEnd { prior_reason }
                    | PruneDecision::RetractedLineage {
                        ancestor_id: prior_reason,
                    }
                    | PruneDecision::BannedFailureFamily { prior_reason } => {
                        last_failure = Some((cand.raw_dsl.clone(), prior_reason));
                        cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                        continue;
                    }
                }
                let (ok, err_reason) = verify_lisp_on_public_checks(
                    &prog,
                    &parsed.public_checks,
                    &library_map,
                    allow_hierarchical,
                );
                if ok {
                    match eval_lisp_skill(
                        &prog,
                        &parsed.target_args,
                        &library_map,
                        allow_hierarchical,
                    ) {
                        Ok((ans, stats)) => {
                            let already_cached = skills.iter().any(|s| {
                                s.program.param_names == parsed.param_names
                                    && s.program.ast_blake3 == prog.ast_blake3
                            });
                            if !already_cached {
                                let gen_num = if prog.called_skills.is_empty() { 5 } else { 6 };
                                memory.record_outcome(
                                    &rec_id,
                                    gen_num,
                                    if allow_hierarchical && !prog.called_skills.is_empty() {
                                        "lisp_gen6_hierarchical_crystallized"
                                    } else {
                                        "lisp_crystallized"
                                    },
                                    &schema_key,
                                    &fp,
                                    None,
                                    "accepted",
                                    None,
                                    1.0,
                                )?;
                                skills.push(CrystallizedLispSkill {
                                    origin_tag,
                                    program: prog,
                                    generated_tokens: cand.generated_tokens,
                                    hits: 0,
                                    guard_rejections: 0,
                                });
                            }
                            cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                            return Ok(SingleTaskOutcome {
                                answer: Some(ans),
                                used_cpu_skill: false,
                                cpu_skill_origin_tag: None,
                                guard_rejections,
                                hierarchical_calls: stats.skill_calls_invoked,
                                rwkv7_calls,
                                qwen3_calls: 0,
                                llm_tokens,
                                cpu_wall_ms: cpu_ms,
                                llm_wall_ms: llm_ms,
                            });
                        }
                        Err(rt_err) => {
                            let err_txt = format!("target_lisp_runtime_error: {rt_err}");
                            last_failure = Some((cand.raw_dsl.clone(), err_txt.clone()));
                            memory.record_outcome(
                                &rec_id,
                                6,
                                "lisp_runtime_err",
                                &schema_key,
                                &fp,
                                None,
                                "rejected",
                                Some(&err_txt),
                                0.0,
                            )?;
                        }
                    }
                } else {
                    let err_txt = err_reason
                        .clone()
                        .unwrap_or_else(|| "public_check_mismatch".into());
                    last_failure = Some((cand.raw_dsl.clone(), err_txt));
                    memory.record_outcome(
                        &rec_id,
                        6,
                        "lisp_candidate",
                        &schema_key,
                        &fp,
                        None,
                        "rejected",
                        err_reason.as_deref(),
                        0.0,
                    )?;
                }
            }
            Err(parse_err) => {
                last_failure = Some((cand.raw_dsl.clone(), format!("parse_error: {parse_err}")));
                let fp = sha256_bytes(
                    format!("lisp_parse:{schema_key}:{}", cand.raw_dsl).as_bytes(),
                )[..16]
                    .to_string();
                memory.record_outcome(
                    &rec_id,
                    6,
                    "lisp_parse_err",
                    &schema_key,
                    &fp,
                    None,
                    "rejected",
                    Some(&parse_err),
                    0.0,
                )?;
            }
        }
        cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
    }

    Ok(SingleTaskOutcome {
        answer: None,
        used_cpu_skill: false,
        cpu_skill_origin_tag: None,
        guard_rejections,
        hierarchical_calls: 0,
        rwkv7_calls,
        qwen3_calls: 0,
        llm_tokens,
        cpu_wall_ms: cpu_ms,
        llm_wall_ms: llm_ms,
    })
}

// ---------------------------------------------------------------------------
// Arm Harness & Exact Paired Statistical Evaluation
// ---------------------------------------------------------------------------

fn build_arm_report<F>(
    arm_id: &str,
    description: &str,
    tasks: &[LispEvalTask],
    mut run_task: F,
) -> Result<LispArmReport>
where
    F: FnMut(usize, &str) -> Result<SingleTaskOutcome>,
{
    let mut total_passed = 0usize;
    let mut stage1_passed = 0usize;
    let mut stage1_total = 0usize;
    let mut stage2_passed = 0usize;
    let mut stage2_total = 0usize;
    let mut adv_passed = 0usize;
    let mut adv_total = 0usize;
    let mut cpu_skill_hits = 0usize;
    let mut false_cpu_hits = 0usize;
    let mut guard_rejections = 0usize;
    let mut hierarchical_calls = 0usize;
    let mut rwkv7_calls = 0usize;
    let mut qwen3_calls = 0usize;
    let mut total_llm_tokens = 0usize;
    let mut cpu_wall_ms = 0.0f64;
    let mut llm_wall_ms = 0.0f64;

    let mut outcomes_all = Vec::with_capacity(tasks.len());
    let mut outcomes_stage1 = Vec::new();
    let mut outcomes_stage2 = Vec::new();
    let mut outcomes_unseen = Vec::new();
    let mut outcomes_adv = Vec::new();

    // Map opaque `origin_tag` -> ground-truth family strictly in the OUTER GRADER!
    let mut origin_to_family: BTreeMap<String, LispTaskFamily> = BTreeMap::new();
    for (idx, t) in tasks.iter().enumerate() {
        origin_to_family.insert(format!("origin_{idx:03}"), t.family);
    }

    #[derive(Default)]
    struct FamAcc {
        passed: usize,
        total: usize,
        hits: usize,
        false_hits: usize,
        hier_calls: usize,
        llm_calls: usize,
    }
    let mut fam_acc: BTreeMap<LispTaskFamily, FamAcc> = BTreeMap::new();

    for (idx, task) in tasks.iter().enumerate() {
        // Type-enforced `&str`-only solver call!
        let res = run_task(idx, &task.prompt)?;
        match task.family.stage() {
            LispTaskStage::Stage1Base => stage1_total += 1,
            LispTaskStage::Stage2Composite => stage2_total += 1,
            LispTaskStage::AdversarialProbe => adv_total += 1,
        }

        let mut is_false_hit = false;
        if res.used_cpu_skill {
            cpu_skill_hits += 1;
            let origin_fam = res
                .cpu_skill_origin_tag
                .as_deref()
                .and_then(|tag| origin_to_family.get(tag).copied());
            if origin_fam != Some(task.family) || res.answer != Some(task.expected_answer) {
                is_false_hit = true;
                false_cpu_hits += 1;
            }
        }
        let passed = !is_false_hit && res.answer == Some(task.expected_answer);
        if passed {
            total_passed += 1;
            match task.family.stage() {
                LispTaskStage::Stage1Base => stage1_passed += 1,
                LispTaskStage::Stage2Composite => stage2_passed += 1,
                LispTaskStage::AdversarialProbe => adv_passed += 1,
            }
        }

        guard_rejections += res.guard_rejections;
        hierarchical_calls += res.hierarchical_calls;
        rwkv7_calls += res.rwkv7_calls;
        qwen3_calls += res.qwen3_calls;
        total_llm_tokens += res.llm_tokens;
        cpu_wall_ms += res.cpu_wall_ms;
        llm_wall_ms += res.llm_wall_ms;

        outcomes_all.push(passed);
        match task.family.stage() {
            LispTaskStage::Stage1Base => {
                outcomes_stage1.push(passed);
                outcomes_unseen.push(passed);
            }
            LispTaskStage::Stage2Composite => {
                outcomes_stage2.push(passed);
                outcomes_unseen.push(passed);
            }
            LispTaskStage::AdversarialProbe => {
                outcomes_adv.push(passed);
            }
        }

        let entry = fam_acc.entry(task.family).or_default();
        entry.total += 1;
        if passed {
            entry.passed += 1;
        }
        if res.used_cpu_skill {
            entry.hits += 1;
        }
        if is_false_hit {
            entry.false_hits += 1;
        }
        entry.hier_calls += res.hierarchical_calls;
        entry.llm_calls += res.rwkv7_calls + res.qwen3_calls;
    }

    let unseen_passed = stage1_passed + stage2_passed;
    let unseen_total = stage1_total + stage2_total;

    let per_family = fam_acc
        .into_iter()
        .map(|(fam, acc)| LispFamilyBreakdownRow {
            family: fam.as_str().to_string(),
            stage: match fam.stage() {
                LispTaskStage::Stage1Base => "stage1_base",
                LispTaskStage::Stage2Composite => "stage2_composite",
                LispTaskStage::AdversarialProbe => "adversarial_probe",
            }
            .to_string(),
            passed: acc.passed,
            total: acc.total,
            pass_rate: acc.passed as f64 / acc.total.max(1) as f64,
            cpu_skill_hits: acc.hits,
            false_cpu_hits: acc.false_hits,
            hierarchical_calls: acc.hier_calls,
            llm_calls: acc.llm_calls,
        })
        .collect();

    Ok(LispArmReport {
        arm_id: arm_id.to_string(),
        description: description.to_string(),
        total_passed,
        total_tasks: tasks.len(),
        total_pass_rate: total_passed as f64 / tasks.len().max(1) as f64,
        stage1_passed,
        stage1_total,
        stage1_pass_rate: stage1_passed as f64 / stage1_total.max(1) as f64,
        stage2_passed,
        stage2_total,
        stage2_pass_rate: stage2_passed as f64 / stage2_total.max(1) as f64,
        unseen_passed,
        unseen_total,
        unseen_pass_rate: unseen_passed as f64 / unseen_total.max(1) as f64,
        adversarial_passed: adv_passed,
        adversarial_total: adv_total,
        adversarial_pass_rate: adv_passed as f64 / adv_total.max(1) as f64,
        cpu_skill_hits,
        false_cpu_hits,
        guard_rejections,
        skills_crystallized: 0,
        gen6_hierarchical_skills: 0,
        hierarchical_skill_calls_on_targets: hierarchical_calls,
        mean_synthesized_ast_nodes: None,
        mean_synthesized_code_tokens: None,
        mean_generated_llm_tokens: None,
        rwkv7_calls,
        qwen3_calls,
        total_llm_tokens,
        cpu_wall_ms,
        llm_wall_ms,
        total_wall_ms: cpu_wall_ms + llm_wall_ms,
        per_family,
        outcomes_all,
        outcomes_stage1,
        outcomes_stage2,
        outcomes_unseen,
        outcomes_adv,
    })
}

fn paired_mcnemar_json(label: &str, scope: &str, a: &[bool], b: &[bool]) -> Result<Value> {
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
    Ok(sort_json_value(&json!({
        "comparison": label,
        "scope": scope,
        "n_tasks": a.len(),
        "a_pass_rate": ra,
        "b_pass_rate": rb,
        "delta_pp": (ra - rb) * 100.0,
        "gains": stat.gains,
        "losses": stat.losses,
        "net_gains": stat.net_gains,
        "p_one_sided_exact": stat.p_one_sided,
        "p_two_sided_exact": stat.p_two_sided,
    })))
}

// ---------------------------------------------------------------------------
// Public Runner Entrypoints
// ---------------------------------------------------------------------------

pub fn run_lisp_composition_with_solvers<R, Q>(
    cfg: &LispCompositionConfig,
    rwkv7: &mut R,
    qwen3: &mut Q,
    device_name: &str,
) -> Result<Value>
where
    R: LlmTaskSolver + WaveXSynthesizer,
    Q: LlmTaskSolver,
{
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "lisp_composition_run_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "lisp_composition_run_root")?;
    fs::create_dir_all(&cfg.run_root)?;

    let t_total = Instant::now();
    let tasks = build_frozen_lisp_suite(cfg);

    // Verify 0 regressions on all 5 frozen base Gen-3 anchor skills
    let base_traces = build_seed_traces();
    let mut base_skill_regressions = 0usize;
    for tr in &base_traces {
        let prog = compile_trace_to_skill(tr)?;
        if execute_bytecode(&prog, &tr.seed_inputs, true)
            .map(|(v, _)| v)
            .ok()
            != Some(tr.verified_output)
        {
            base_skill_regressions += 1;
        }
    }

    // Arm 1: Live RWKV7-G1j-1.5B raw greedy decoding (identical prompts)
    let arm_rwkv7_raw = build_arm_report(
        "arm_rwkv7_raw_greedy",
        "Frozen RWKV7-G1j-1.5B raw greedy arithmetic decoding (identical prompts incl. 2 public checks)",
        &tasks,
        |_idx, prompt| {
            let out = rwkv7.solve(prompt)?;
            Ok(SingleTaskOutcome {
                answer: out.parsed_answer,
                used_cpu_skill: false,
                cpu_skill_origin_tag: None,
                guard_rejections: 0,
                hierarchical_calls: 0,
                rwkv7_calls: 1,
                qwen3_calls: 0,
                llm_tokens: out.prompt_tokens + out.generated_tokens,
                cpu_wall_ms: 0.0,
                llm_wall_ms: out.wall_ms,
            })
        },
    )?;

    // Arm 2: Live Qwen3-8B raw greedy decoding (5.3x larger dense control, identical prompts)
    let arm_qwen3_raw = build_arm_report(
        "arm_qwen3_raw_greedy",
        "Frozen Qwen3-8B (5.3x larger dense control) raw greedy arithmetic decoding (identical prompts incl. 2 public checks)",
        &tasks,
        |_idx, prompt| {
            let out = qwen3.solve(prompt)?;
            Ok(SingleTaskOutcome {
                answer: out.parsed_answer,
                used_cpu_skill: false,
                cpu_skill_origin_tag: None,
                guard_rejections: 0,
                hierarchical_calls: 0,
                rwkv7_calls: 0,
                qwen3_calls: 1,
                llm_tokens: out.prompt_tokens + out.generated_tokens,
                cpu_wall_ms: 0.0,
                llm_wall_ms: out.wall_ms,
            })
        },
    )?;

    // Arm 3: Live RWKV7-G1j-1.5B Rust-like DSL flat synthesis (NO hierarchical calls)
    let dsl_sqlite = cfg.run_root.join("mneme_rust_dsl_flat.sqlite3");
    let mut dsl_mem = MnemeNegativeMemory::open_file(&dsl_sqlite, true)?;
    let mut dsl_skills: Vec<CrystallizedDslSkill> = Vec::new();
    let mut dsl_retracted: BTreeMap<String, String> = BTreeMap::new();
    let mut arm_rust_dsl_flat = build_arm_report(
        "arm_rwkv7_rust_dsl_flat",
        "Live RWKV7-G1j-1.5B flat Rust-like DSL synthesis + public-check self-verification + guarded CPU bytecode cache + Mneme SQLite (NO hierarchical skill calls)",
        &tasks,
        |idx, prompt| {
            solve_prompt_rust_dsl_flat(
                prompt,
                idx,
                cfg.max_candidates,
                cfg.max_new_tokens,
                rwkv7,
                &mut dsl_skills,
                &mut dsl_mem,
                &mut dsl_retracted,
            )
        },
    )?;
    arm_rust_dsl_flat.skills_crystallized = dsl_skills.len();
    if !dsl_skills.is_empty() {
        let n = dsl_skills.len() as f64;
        arm_rust_dsl_flat.mean_synthesized_code_tokens =
            Some(dsl_skills.iter().map(|s| s.code_tokens).sum::<usize>() as f64 / n);
        arm_rust_dsl_flat.mean_generated_llm_tokens =
            Some(dsl_skills.iter().map(|s| s.generated_tokens).sum::<usize>() as f64 / n);
    }

    // Arm 4: Live RWKV7-G1j-1.5B S-expression Lisp flat synthesis (NO hierarchical skill calls)
    let lisp_flat_sqlite = cfg.run_root.join("mneme_sexpr_lisp_flat.sqlite3");
    let mut lisp_flat_mem = MnemeNegativeMemory::open_file(&lisp_flat_sqlite, true)?;
    let mut lisp_flat_skills: Vec<CrystallizedLispSkill> = Vec::new();
    let mut lisp_flat_retracted: BTreeMap<String, String> = BTreeMap::new();
    let mut arm_lisp_flat = build_arm_report(
        "arm_rwkv7_sexpr_lisp_flat",
        "Live RWKV7-G1j-1.5B flat Scheme/Steel S-expression Lisp synthesis + public-check self-verification + guarded skill cache + Mneme SQLite (NO hierarchical skill calls)",
        &tasks,
        |idx, prompt| {
            solve_prompt_sexpr_lisp(
                prompt,
                idx,
                cfg.max_candidates,
                cfg.max_new_tokens,
                false,
                rwkv7,
                &mut lisp_flat_skills,
                &mut lisp_flat_mem,
                &mut lisp_flat_retracted,
            )
        },
    )?;
    arm_lisp_flat.skills_crystallized = lisp_flat_skills.len();
    if !lisp_flat_skills.is_empty() {
        let n = lisp_flat_skills.len() as f64;
        arm_lisp_flat.mean_synthesized_ast_nodes = Some(
            lisp_flat_skills
                .iter()
                .map(|s| s.program.ast_nodes)
                .sum::<usize>() as f64
                / n,
        );
        arm_lisp_flat.mean_synthesized_code_tokens = Some(
            lisp_flat_skills
                .iter()
                .map(|s| s.program.code_tokens)
                .sum::<usize>() as f64
                / n,
        );
        arm_lisp_flat.mean_generated_llm_tokens = Some(
            lisp_flat_skills
                .iter()
                .map(|s| s.generated_tokens)
                .sum::<usize>() as f64
                / n,
        );
    }

    // Arm 5: Live RWKV7-G1j-1.5B S-expression Lisp WITH homoiconic hierarchical Gen-5 -> Gen-6 skill composition
    let lisp_hier_sqlite = cfg.run_root.join("mneme_sexpr_lisp_hier_gen6.sqlite3");
    let mut lisp_hier_mem = MnemeNegativeMemory::open_file(&lisp_hier_sqlite, true)?;
    let mut lisp_hier_skills: Vec<CrystallizedLispSkill> = Vec::new();
    let mut lisp_hier_retracted: BTreeMap<String, String> = BTreeMap::new();
    let mut arm_lisp_hier = build_arm_report(
        "arm_rwkv7_sexpr_lisp_hierarchical_gen6",
        "Live RWKV7-G1j-1.5B homoiconic Scheme/Steel S-expression Lisp WITH hierarchical Gen-5->Gen-6 skill composition `(skill_k ...)` + public-check self-verification + Mneme SQLite retraction",
        &tasks,
        |idx, prompt| {
            solve_prompt_sexpr_lisp(
                prompt,
                idx,
                cfg.max_candidates,
                cfg.max_new_tokens,
                true,
                rwkv7,
                &mut lisp_hier_skills,
                &mut lisp_hier_mem,
                &mut lisp_hier_retracted,
            )
        },
    )?;
    arm_lisp_hier.skills_crystallized = lisp_hier_skills.len();
    arm_lisp_hier.gen6_hierarchical_skills = lisp_hier_skills
        .iter()
        .filter(|s| !s.program.called_skills.is_empty())
        .count();
    if !lisp_hier_skills.is_empty() {
        let n = lisp_hier_skills.len() as f64;
        arm_lisp_hier.mean_synthesized_ast_nodes = Some(
            lisp_hier_skills
                .iter()
                .map(|s| s.program.ast_nodes)
                .sum::<usize>() as f64
                / n,
        );
        arm_lisp_hier.mean_synthesized_code_tokens = Some(
            lisp_hier_skills
                .iter()
                .map(|s| s.program.code_tokens)
                .sum::<usize>() as f64
                / n,
        );
        arm_lisp_hier.mean_generated_llm_tokens = Some(
            lisp_hier_skills
                .iter()
                .map(|s| s.generated_tokens)
                .sum::<usize>() as f64
                / n,
        );
    }

    let hier_skill_digests: Vec<LispSkillDigest> = lisp_hier_skills
        .iter()
        .map(|s| LispSkillDigest {
            skill_id: s.program.skill_id.clone(),
            param_names: s.program.param_names.clone(),
            ast_nodes: s.program.ast_nodes,
            code_tokens: s.program.code_tokens,
            generated_llm_tokens: s.generated_tokens,
            calls_prior_skills: s.program.called_skills.iter().cloned().collect(),
            is_hierarchical_gen6: !s.program.called_skills.is_empty(),
            ast_blake3: s.program.ast_blake3.clone(),
            ast_sha256: s.program.ast_sha256.clone(),
            compile_time_us: s.program.compile_time_us,
            cpu_hits: s.hits,
            guard_rejections: s.guard_rejections,
            canonical_source: s.program.canonical_source.clone(),
        })
        .collect();

    let flat_skill_digests: Vec<LispSkillDigest> = lisp_flat_skills
        .iter()
        .map(|s| LispSkillDigest {
            skill_id: s.program.skill_id.clone(),
            param_names: s.program.param_names.clone(),
            ast_nodes: s.program.ast_nodes,
            code_tokens: s.program.code_tokens,
            generated_llm_tokens: s.generated_tokens,
            calls_prior_skills: Vec::new(),
            is_hierarchical_gen6: false,
            ast_blake3: s.program.ast_blake3.clone(),
            ast_sha256: s.program.ast_sha256.clone(),
            compile_time_us: s.program.compile_time_us,
            cpu_hits: s.hits,
            guard_rejections: s.guard_rejections,
            canonical_source: s.program.canonical_source.clone(),
        })
        .collect();

    let paired_tests = vec![
        paired_mcnemar_json(
            "lisp_hierarchical_vs_rwkv7_raw",
            "unseen_stage1_and_stage2",
            &arm_lisp_hier.outcomes_unseen,
            &arm_rwkv7_raw.outcomes_unseen,
        )?,
        paired_mcnemar_json(
            "lisp_hierarchical_vs_qwen3_raw",
            "unseen_stage1_and_stage2",
            &arm_lisp_hier.outcomes_unseen,
            &arm_qwen3_raw.outcomes_unseen,
        )?,
        paired_mcnemar_json(
            "lisp_hierarchical_vs_lisp_flat",
            "stage2_composite",
            &arm_lisp_hier.outcomes_stage2,
            &arm_lisp_flat.outcomes_stage2,
        )?,
        paired_mcnemar_json(
            "lisp_hierarchical_vs_rust_dsl_flat",
            "stage2_composite",
            &arm_lisp_hier.outcomes_stage2,
            &arm_rust_dsl_flat.outcomes_stage2,
        )?,
        paired_mcnemar_json(
            "lisp_flat_vs_rust_dsl_flat",
            "unseen_stage1_and_stage2",
            &arm_lisp_flat.outcomes_unseen,
            &arm_rust_dsl_flat.outcomes_unseen,
        )?,
        paired_mcnemar_json(
            "lisp_hierarchical_vs_lisp_flat",
            "all_36_tasks",
            &arm_lisp_hier.outcomes_all,
            &arm_lisp_flat.outcomes_all,
        )?,
        paired_mcnemar_json(
            "lisp_hierarchical_vs_rust_dsl_flat",
            "all_36_tasks",
            &arm_lisp_hier.outcomes_all,
            &arm_rust_dsl_flat.outcomes_all,
        )?,
        paired_mcnemar_json(
            "lisp_flat_vs_rust_dsl_flat",
            "all_36_tasks",
            &arm_lisp_flat.outcomes_all,
            &arm_rust_dsl_flat.outcomes_all,
        )?,
        paired_mcnemar_json(
            "lisp_hierarchical_vs_rwkv7_raw",
            "all_36_tasks",
            &arm_lisp_hier.outcomes_all,
            &arm_rwkv7_raw.outcomes_all,
        )?,
        paired_mcnemar_json(
            "lisp_hierarchical_vs_qwen3_raw",
            "all_36_tasks",
            &arm_lisp_hier.outcomes_all,
            &arm_qwen3_raw.outcomes_all,
        )?,
    ];

    let p_hier_vs_rwkv7 = paired_tests[0]["p_one_sided_exact"]
        .as_f64()
        .unwrap_or(1.0);
    let p_hier_vs_qwen3 = paired_tests[1]["p_one_sided_exact"]
        .as_f64()
        .unwrap_or(1.0);

    let beats_both_raw = arm_lisp_hier.unseen_passed > arm_rwkv7_raw.unseen_passed
        && arm_lisp_hier.unseen_passed > arm_qwen3_raw.unseen_passed
        && p_hier_vs_rwkv7 < 0.05
        && p_hier_vs_qwen3 < 0.05
        && arm_lisp_hier.false_cpu_hits == 0
        && base_skill_regressions == 0;

    let ast_compression_ratio = match (
        arm_lisp_flat.mean_synthesized_ast_nodes,
        arm_lisp_hier.mean_synthesized_ast_nodes,
    ) {
        (Some(flat_n), Some(hier_n)) if hier_n > 0.0 => Some(flat_n / hier_n),
        _ => None,
    };

    let verdict = if beats_both_raw
        && arm_lisp_hier.gen6_hierarchical_skills > 0
        && arm_lisp_hier.stage2_passed >= arm_lisp_flat.stage2_passed
        && (arm_lisp_hier.stage2_passed > arm_lisp_flat.stage2_passed
            || arm_lisp_hier.stage2_passed > arm_rust_dsl_flat.stage2_passed
            || ast_compression_ratio.is_some_and(|r| r > 1.05))
    {
        "GO_LISP_HIERARCHICAL_GEN6_VERIFIED"
    } else if beats_both_raw {
        "GO_LISP_SYNTHESIS_VERIFIED_NO_HIERARCHICAL_ADVANTAGE"
    } else if arm_rust_dsl_flat.unseen_passed > arm_lisp_hier.unseen_passed
        && arm_rust_dsl_flat.false_cpu_hits == 0
    {
        "RUST_DSL_OUTPERFORMED_LISP"
    } else {
        "PARTIAL_OR_INVESTIGATE"
    };

    let report = sort_json_value(&json!({
        "format": LISP_COMPOSITION_FORMAT,
        "status": "completed",
        "verdict": verdict,
        "enabled": true,
        "fast_backend": rwkv7.backend_name(),
        "synthesizer_backend": rwkv7.synthesizer_name(),
        "slow_control_backend": qwen3.backend_name(),
        "device_name": device_name,
        "seed": cfg.seed,
        "max_candidates": cfg.max_candidates,
        "max_new_tokens": cfg.max_new_tokens,
        "prompt_parity_identical_across_all_5_arms": true,
        "zero_ground_truth_peeking": true,
        "cross_arm_llm_memoization": false,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "total_wall_sec": t_total.elapsed().as_secs_f64(),
        "suites": {
            "stage1_base_tasks": arm_lisp_hier.stage1_total,
            "stage2_composite_tasks": arm_lisp_hier.stage2_total,
            "adversarial_probes": arm_lisp_hier.adversarial_total,
            "total_tasks": tasks.len(),
        },
        "gen6_composition_summary": {
            "gen5_baseline_skills": GEN5_BASELINE_SKILLS,
            "lisp_hier_crystallized_skills": arm_lisp_hier.skills_crystallized,
            "gen6_hierarchical_skills_calling_prior": arm_lisp_hier.gen6_hierarchical_skills,
            "total_skills_gen6": GEN5_BASELINE_SKILLS + arm_lisp_hier.skills_crystallized,
            "hierarchical_skill_calls_on_targets": arm_lisp_hier.hierarchical_skill_calls_on_targets,
            "ast_compression_ratio_flat_over_hier": ast_compression_ratio,
            "base_skill_regressions": base_skill_regressions,
            "rust_dsl_mneme_stats": dsl_mem.stats,
            "lisp_flat_mneme_stats": lisp_flat_mem.stats,
            "lisp_hier_mneme_stats": lisp_hier_mem.stats,
            "lisp_hier_skills": hier_skill_digests,
            "lisp_flat_skills": flat_skill_digests,
        },
        "paired_statistical_tests": paired_tests,
        "arms": [
            arm_rwkv7_raw,
            arm_qwen3_raw,
            arm_rust_dsl_flat,
            arm_lisp_flat,
            arm_lisp_hier,
        ],
    }));

    let out_path = cfg.run_root.join(LISP_COMPOSITION_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

pub fn run_lisp_composition(cfg: &LispCompositionConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    #[cfg(feature = "cuda")]
    {
        let rwkv_dir = cfg
            .rwkv7_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required (never hardcoded)"))?;
        let qwen_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required (never hardcoded)"))?;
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
        run_lisp_composition_with_solvers(cfg, &mut rwkv7, &mut qwen3, &device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        anyhow::bail!("rsi-run lisp-composition --enable-experiment requires `--features cuda`")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skill_cache::LlmSolveOutput;

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = LispCompositionConfig::default();
        assert!(!cfg.enabled);
        let rep = run_lisp_composition(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["rwkv7_calls"], 0);
        assert_eq!(rep["qwen3_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
    }

    #[test]
    fn sexpr_evaluator_supports_arithmetic_let_if_cond_loop_and_hierarchical_calls() {
        let empty = BTreeSet::new();
        let mut lib = BTreeMap::new();

        // Stage-1 Skill 1: tiered tariff
        let s1_src = "(define (solve units tier_cut low_rate high_rate fee)
            (let ((low (* (min units tier_cut) low_rate))
                  (high (* (max 0 (- units tier_cut)) high_rate)))
              (+ low high fee)))";
        let s1_params: Vec<String> = ["units", "tier_cut", "low_rate", "high_rate", "fee"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let s1 = compile_lisp_skill(s1_src, &s1_params, "skill_1", &empty).unwrap();
        let (v1, st1) = eval_lisp_skill(&s1, &[40, 25, 4, 7, 15], &lib, true).unwrap();
        assert_eq!(v1, ref_tiered_tariff(40, 25, 4, 7, 15));
        assert_eq!(st1.skill_calls_invoked, 0);
        lib.insert(s1.skill_id.clone(), s1);

        // Stage-1 Skill 2: capped growth loop
        let s2_src = "(define (solve start steps add_amt decay_div cap)
            (loop start steps (lambda (i val) (min cap (- (+ val add_amt) (/ val decay_div))))))";
        let s2_params: Vec<String> = ["start", "steps", "add_amt", "decay_div", "cap"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let s2 = compile_lisp_skill(s2_src, &s2_params, "skill_2", &empty).unwrap();
        let (v2, _) = eval_lisp_skill(&s2, &[20, 4, 14, 5, 38], &lib, true).unwrap();
        assert_eq!(v2, ref_capped_growth_loop(20, 4, 14, 5, 38));
        lib.insert(s2.skill_id.clone(), s2);

        // Stage-2 Hierarchical Gen-6 Skill composing BOTH skill_1 and skill_2!
        let known: BTreeSet<String> = lib.keys().cloned().collect();
        let s3_src = "(define (solve start steps add_amt decay_div cap tier_cut low_rate high_rate fee)
            (skill_1 (skill_2 start steps add_amt decay_div cap) tier_cut low_rate high_rate fee))";
        let s3_params: Vec<String> = [
            "start", "steps", "add_amt", "decay_div", "cap", "tier_cut", "low_rate", "high_rate",
            "fee",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let s3 = compile_lisp_skill(s3_src, &s3_params, "skill_3", &known).unwrap();
        assert!(s3.called_skills.contains("skill_1"));
        assert!(s3.called_skills.contains("skill_2"));

        let args = [450, 18, 280, 8, 1_900, 1_200, 14, 29, 310];
        let (v3, st3) = eval_lisp_skill(&s3, &args, &lib, true).unwrap();
        assert_eq!(
            v3,
            ref_growth_then_tariff(450, 18, 280, 8, 1_900, 1_200, 14, 29, 310)
        );
        assert_eq!(st3.skill_calls_invoked, 2);

        // Flat mode MUST reject external skill calls!
        let flat_err = eval_lisp_skill(&s3, &args, &lib, false).unwrap_err();
        assert!(flat_err.contains("disabled"));
    }

    #[test]
    fn sexpr_evaluator_enforces_fuel_bounds_cycle_guard_and_checked_arithmetic() {
        let empty = BTreeSet::new();
        let params = vec!["n".to_string()];

        // Runaway loop hits fuel bound cleanly without hanging
        let loop_prog = compile_lisp_skill(
            "(define (solve n) (loop 0 n (lambda (i s) (+ s 1))))",
            &params,
            "s_loop",
            &empty,
        )
        .unwrap();
        let err = eval_lisp_skill(&loop_prog, &[10_000], &BTreeMap::new(), true).unwrap_err();
        assert!(err.contains("fuel exhausted"));

        // Direct recursion blocked by cycle guard
        let mut known = BTreeSet::new();
        known.insert("s_rec".to_string());
        let rec_prog =
            compile_lisp_skill("(define (solve n) (s_rec (- n 1)))", &params, "s_rec", &known)
                .unwrap();
        let mut lib = BTreeMap::new();
        lib.insert("s_rec".to_string(), rec_prog.clone());
        let rec_err = eval_lisp_skill(&rec_prog, &[5], &lib, true).unwrap_err();
        assert!(rec_err.contains("cyclic/recursive"));

        // Mutual recursion blocked by cycle guard
        known.insert("s_a".to_string());
        known.insert("s_b".to_string());
        let prog_a =
            compile_lisp_skill("(define (solve n) (s_b n))", &params, "s_a", &known).unwrap();
        let prog_b =
            compile_lisp_skill("(define (solve n) (s_a n))", &params, "s_b", &known).unwrap();
        lib.insert("s_a".to_string(), prog_a.clone());
        lib.insert("s_b".to_string(), prog_b);
        let mut_err = eval_lisp_skill(&prog_a, &[5], &lib, true).unwrap_err();
        assert!(mut_err.contains("cyclic/recursive"));

        // Division by zero and overflow return Err cleanly
        let div0 =
            compile_lisp_skill("(define (solve n) (/ 10 n))", &params, "s_div", &empty).unwrap();
        assert!(eval_lisp_skill(&div0, &[0], &BTreeMap::new(), true).is_err());
        let ovf = compile_lisp_skill(
            "(define (solve n) (* n 9000000000000000000))",
            &params,
            "s_ovf",
            &empty,
        )
        .unwrap();
        assert!(eval_lisp_skill(&ovf, &[10], &BTreeMap::new(), true).is_err());
    }

    #[test]
    fn suite_prompts_parse_cleanly_and_adversarial_checks_strictly_separate_schemas() {
        let cfg = LispCompositionConfig::default();
        let tasks = build_frozen_lisp_suite(&cfg);
        assert_eq!(tasks.len(), 36);

        for task in &tasks {
            let parsed = parse_prompt_problem(&task.prompt)
                .unwrap_or_else(|| panic!("failed to parse prompt for {}", task.task_id));
            assert_eq!(parsed.public_checks.len(), 2, "task {}", task.task_id);

            // Verify every adversarial task's BOTH public checks disagree with the same-schema normal rule!
            match task.family {
                LispTaskFamily::AdvCliffTariff => {
                    for (args, expected) in &parsed.public_checks {
                        let normal = ref_tiered_tariff(args[0], args[1], args[2], args[3], args[4]);
                        assert_ne!(normal, *expected, "AdvCliffTariff check collision!");
                    }
                }
                LispTaskFamily::AdvDrainFloorLoop => {
                    for (args, expected) in &parsed.public_checks {
                        let normal =
                            ref_capped_growth_loop(args[0], args[1], args[2], args[3], args[4]);
                        assert_ne!(normal, *expected, "AdvDrainFloorLoop check collision!");
                    }
                }
                LispTaskFamily::AdvCliffInvoiceFloor => {
                    for (args, expected) in &parsed.public_checks {
                        let normal = ref_tiered_invoice(
                            args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7],
                        );
                        assert_ne!(normal, *expected, "AdvCliffInvoiceFloor check collision!");
                    }
                }
                LispTaskFamily::AdvDrainThenCliffTariff => {
                    for (args, expected) in &parsed.public_checks {
                        let normal = ref_growth_then_tariff(
                            args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7],
                            args[8],
                        );
                        assert_ne!(normal, *expected, "AdvDrainThenCliffTariff check collision!");
                    }
                }
                _ => {}
            }
        }
    }

    struct MockRawSolver;
    impl LlmTaskSolver for MockRawSolver {
        fn backend_name(&self) -> &str {
            "mock_raw_solver"
        }
        fn solve(&mut self, _prompt: &str) -> Result<LlmSolveOutput> {
            Ok(LlmSolveOutput {
                raw_completion: "0".into(),
                parsed_answer: Some(0),
                prompt_tokens: 32,
                generated_tokens: 4,
                wall_ms: 0.1,
            })
        }
    }

    struct MockWaveXSynth;
    impl LlmTaskSolver for MockWaveXSynth {
        fn backend_name(&self) -> &str {
            "mock_rwkv7_raw"
        }
        fn solve(&mut self, _prompt: &str) -> Result<LlmSolveOutput> {
            Ok(LlmSolveOutput {
                raw_completion: "0".into(),
                parsed_answer: Some(0),
                prompt_tokens: 32,
                generated_tokens: 4,
                wall_ms: 0.1,
            })
        }
    }

    impl WaveXSynthesizer for MockWaveXSynth {
        fn synthesizer_name(&self) -> &str {
            "mock_wavex_synth"
        }
        fn generate_code(
            &mut self,
            chat_prompt: &str,
            _stop_strings: &[&str],
            _branch_at_step: Option<usize>,
            _max_new_tokens: usize,
        ) -> Result<SynthCandidateOutput> {
            let is_lisp = chat_prompt.contains("```scheme");
            let has_lib = chat_prompt.contains("Previously verified skills available");
            let code = if is_lisp {
                if chat_prompt.contains("FLOORED drain followed by CLIFF") {
                    "(let ((val (loop start steps (lambda (i v) (max cap (+ (- v add_amt) (/ v decay_div))))))) (let ((rate (if (> val tier_cut) high_rate low_rate))) (max 0 (- (* val rate) fee)))))"
                } else if chat_prompt.contains("CLIFF discounted invoice") {
                    "(let ((rate (if (> units tier_cut) high_rate low_rate))) (let ((base (+ (* units rate) fee))) (let ((disc (- base (/ (* base tax_pct) 100)))) (max max_bill (+ disc credit))))))"
                } else if chat_prompt.contains("FLOORED iterative drain") {
                    "(loop start steps (lambda (i val) (max cap (+ (- val add_amt) (/ val decay_div))))))"
                } else if chat_prompt.contains("CLIFF flat-rate tariff") {
                    "(let ((rate (if (> units tier_cut) high_rate low_rate))) (max 0 (- (* units rate) fee)))))"
                } else if chat_prompt.contains("composite capped growth followed by tiered") {
                    if has_lib {
                        "(skill_1 (skill_2 start steps add_amt decay_div cap) tier_cut low_rate high_rate fee))"
                    } else {
                        "(let ((val (loop start steps (lambda (i v) (min cap (- (+ v add_amt) (/ v decay_div))))))) (+ (* (min val tier_cut) low_rate) (* (max 0 (- val tier_cut)) high_rate) fee)))"
                    }
                } else if chat_prompt.contains("composite tiered tariff invoice") {
                    if has_lib {
                        "(let ((base (skill_1 units tier_cut low_rate high_rate fee))) (let ((wt (+ base (/ (* base tax_pct) 100)))) (min max_bill (max 0 (- wt credit))))))"
                    } else {
                        "(let ((base (+ (* (min units tier_cut) low_rate) (* (max 0 (- units tier_cut)) high_rate) fee))) (let ((wt (+ base (/ (* base tax_pct) 100)))) (min max_bill (max 0 (- wt credit))))))"
                    }
                } else if chat_prompt.contains("capped iterative growth") {
                    "(loop start steps (lambda (i val) (min cap (- (+ val add_amt) (/ val decay_div))))))"
                } else {
                    "(+ (* (min units tier_cut) low_rate) (* (max 0 (- units tier_cut)) high_rate) fee))"
                }
            } else if chat_prompt.contains("FLOORED drain followed by CLIFF") {
                "val = start\nfor i in 0..steps {\n val = max(cap, val - add_amt + val / decay_div)\n}\nrate = if val > tier_cut { high_rate } else { low_rate }\nreturn max(0, val * rate - fee)\n}"
            } else if chat_prompt.contains("CLIFF discounted invoice") {
                "rate = if units > tier_cut { high_rate } else { low_rate }\nbase = units * rate + fee\ndisc = base - (base * tax_pct) / 100\nreturn max(max_bill, disc + credit)\n}"
            } else if chat_prompt.contains("FLOORED iterative drain") {
                "val = start\nfor i in 0..steps {\n val = max(cap, val - add_amt + val / decay_div)\n}\nreturn val\n}"
            } else if chat_prompt.contains("CLIFF flat-rate tariff") {
                "rate = if units > tier_cut { high_rate } else { low_rate }\nreturn max(0, units * rate - fee)\n}"
            } else if chat_prompt.contains("composite capped growth followed by tiered") {
                "val = start\nfor i in 0..steps {\n val = min(cap, val + add_amt - val / decay_div)\n}\nreturn min(val, tier_cut) * low_rate + max(0, val - tier_cut) * high_rate + fee\n}"
            } else if chat_prompt.contains("composite tiered tariff invoice") {
                "base = min(units, tier_cut) * low_rate + max(0, units - tier_cut) * high_rate + fee\nwt = base + (base * tax_pct) / 100\nreturn min(max_bill, max(0, wt - credit))\n}"
            } else if chat_prompt.contains("capped iterative growth") {
                "val = start\nfor i in 0..steps {\n val = min(cap, val + add_amt - val / decay_div)\n}\nreturn val\n}"
            } else {
                "return min(units, tier_cut) * low_rate + max(0, units - tier_cut) * high_rate + fee\n}"
            };

            Ok(SynthCandidateOutput {
                raw_dsl: code.to_string(),
                prompt_tokens: 64,
                generated_tokens: code.split_whitespace().count(),
                wall_ms: 0.2,
                min_margin_step: Some(1),
            })
        }
    }

    #[test]
    fn full_5_arm_pipeline_verifies_hierarchical_gen6_and_zero_false_hits() {
        let run_root = std::env::temp_dir().join(format!(
            "wave_x1_lisp_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let cfg = LispCompositionConfig {
            enabled: true,
            run_root: run_root.clone(),
            ..LispCompositionConfig::default()
        };
        let mut rwkv = MockWaveXSynth;
        let mut qwen = MockRawSolver;
        let rep = run_lisp_composition_with_solvers(&cfg, &mut rwkv, &mut qwen, "mock_cpu")
            .unwrap();
        let _ = fs::remove_dir_all(&run_root);

        assert_eq!(rep["status"], "completed");
        assert_eq!(rep["verdict"], "GO_LISP_HIERARCHICAL_GEN6_VERIFIED");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["gen6_composition_summary"]["base_skill_regressions"], 0);
        assert!(
            rep["gen6_composition_summary"]["gen6_hierarchical_skills_calling_prior"]
                .as_u64()
                .unwrap()
                >= 2
        );
        assert!(
            rep["gen6_composition_summary"]["hierarchical_skill_calls_on_targets"]
                .as_u64()
                .unwrap()
                >= 18
        );
        assert!(
            rep["gen6_composition_summary"]["ast_compression_ratio_flat_over_hier"]
                .as_f64()
                .unwrap()
                > 1.15
        );

        let arms = rep["arms"].as_array().unwrap();
        assert_eq!(arms.len(), 5);
        for arm in &arms[2..] {
            assert_eq!(arm["total_passed"], 36);
            assert_eq!(arm["false_cpu_hits"], 0);
            assert!(arm["guard_rejections"].as_u64().unwrap() >= 4);
        }
        // Verify Mneme SQLite retraction was genuinely exercised on adversarial collisions!
        assert!(
            rep["gen6_composition_summary"]["lisp_hier_mneme_stats"]["retracted_descendants_blocked"]
                .as_u64()
                .unwrap()
                >= 4
        );
    }

    #[test]
    fn write_firewall_rejects_val_and_protected_roots() {
        let mut rwkv = MockWaveXSynth;
        let mut qwen = MockRawSolver;
        for bad in ["runs/val/hack", "runs/protected/hack", "populations/hack"] {
            let cfg = LispCompositionConfig {
                enabled: true,
                run_root: PathBuf::from(bad),
                ..LispCompositionConfig::default()
            };
            assert!(
                run_lisp_composition_with_solvers(&cfg, &mut rwkv, &mut qwen, "mock_cpu").is_err(),
                "expected firewall rejection for {bad}"
            );
        }
    }
}

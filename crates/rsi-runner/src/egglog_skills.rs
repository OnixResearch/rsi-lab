#![forbid(unsafe_code)]
//! Wave E2: Live Pure-Rust Egglog E-Graph Bytecode Skill-Library Compression (`Gen-5 -> Gen-6`
//! "Babble/DreamCoder in Egglog" on `RWKV-7`) AND Verified E-Graph Equivalent-Program Sleep
//! Consolidation (`24L -> 26L`, `birth_max_abs_logit_diff == 0.0`, `12/12` retention, `0` teacher calls).
//!
//! Scientific contract:
//! - Strictly default-off (`--enable-experiment` required), `regime = "sleep_consolidation"`,
//!   `alpha_spent = 0.0`, `teacher_calls = 0`, exact `optimizer_updates` logged.
//! - Zero external crates for the Egglog E-Graph engine (`#![forbid(unsafe_code)]`, deterministic
//!   `BTreeMap`/`BTreeSet` internals, congruence-closure `rebuild`, Datalog fact lattice guards,
//!   bottom-up cost-minimal extraction, cross-skill e-class anti-unification, and diverse `M = 3`
//!   provably-equivalent AST extraction).
//! - Zero ground-truth peeking (`ground_truth_peeking = false`), zero cross-arm memoization
//!   (`cross_arm_memoization = false`), `0%` overlap between DEV (`6` families, `18` tasks) and
//!   HELD-OUT (`3` unseen compositional families, `N_eval = 36` tasks, `180` hidden VM tests).
//! - Zero host-local filesystem paths or IP addresses in code or saved aggregate JSON reports.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::{
    RetentionProbe, build_dev_retention_anchors, build_eval_retention_probes,
    exact_mcnemar_two_sided,
};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::LlmTaskSolver;
use crate::skill_cache::{
    DEFAULT_VM_MAX_FUEL, Instr, Precondition, SkillBytecodeProgram, SkillParamSchema,
    SkillParamSpec, SkillParamType, SkillValue, assert_writable_skill_cache_dir, execute_bytecode,
    validate_preconditions,
};
use crate::tts_synthesis::{
    build_synthesis_chat_prompt, normalize_dsl_source, parse_prompt_problem,
};
use anyhow::{Result, bail};
use rsi_compiler::sha256_bytes;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::{
    ResidentRwkv7G1jModel, bf16_to_f32_scalar, f32_to_bf16_rne, layernorm_1d_cpu, max_abs_diff,
};

pub const EGGLOG_SKILLS_FORMAT: &str = "rwkv-clm-egglog-skills/1";
pub const EGGLOG_SKILLS_RESULTS_FILE: &str = "WAVE_E2_EGGLOG_SKILLS_RESULTS.json";
pub const DEFAULT_EGGLOG_SKILLS_ROOT: &str = "runs/wave-e2/20261128-egglog-skill-compression";
pub const DEFAULT_EGGLOG_SKILLS_SEED: u64 = 20_261_128_002;
pub const DEFAULT_EGGLOG_MAX_CANDIDATES: usize = 2;
pub const DEFAULT_EGGLOG_MAX_NEW_TOKENS: usize = 128;
pub const DEFAULT_EGGLOG_EXPERT_HIDDEN_DIM: usize = 256;
pub const EGGLOG_WALL_CAP_SECS: f64 = 1_100.0;

const MAX_AST_DEPTH: usize = 28;
const MAX_AST_STMTS: usize = 48;
const MAX_LOOP_DEPTH: usize = 4;
const MAX_VM_REGS: u8 = 32;

// ---------------------------------------------------------------------------
// Configuration & Default-Off Contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgglogSkillsConfig {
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

impl Default for EgglogSkillsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_EGGLOG_SKILLS_ROOT),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: true,
            seed: DEFAULT_EGGLOG_SKILLS_SEED,
            max_candidates: DEFAULT_EGGLOG_MAX_CANDIDATES,
            max_new_tokens: DEFAULT_EGGLOG_MAX_NEW_TOKENS,
            expert_hidden_dim: DEFAULT_EGGLOG_EXPERT_HIDDEN_DIM,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": EGGLOG_SKILLS_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "message": "Wave E2 egglog-skills is strictly default-off; pass --enable-experiment to execute."
    }))
}

/// Reject any host-local absolute filesystem paths or private LAN IPs/hostnames in serialized JSON.
pub fn assert_no_host_local_leaks(report: &Value) -> Result<()> {
    let serialized = serde_json::to_string(report)?;
    for forbidden in [
        "/home/",
        "/tmp/",
        "/mnt/",
        "/Users/",
        "/var/",
        "192.168.",
        "10.0.",
        "spark-",
    ] {
        if serialized.contains(forbidden) {
            bail!("aggregate report contains forbidden host-local leak prefix '{forbidden}'");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Exact Statistics Helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn range_i64(&mut self, lo: i64, hi_inclusive: i64) -> i64 {
        let span = (hi_inclusive - lo) as u64 + 1;
        lo + (self.next_u64() % span) as i64
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedBinaryContrast {
    pub arm_a: String,
    pub arm_b: String,
    pub n: usize,
    pub a_pass: usize,
    pub b_pass: usize,
    pub b_wins_a_loses: usize,
    pub a_wins_b_loses: usize,
    pub delta_pp: f64,
    pub mcnemar_p_one_sided: f64,
    pub mcnemar_p_two_sided: f64,
}

pub(crate) fn compare_binary_arms(
    arm_a: &str,
    a: &[bool],
    arm_b: &str,
    b: &[bool],
) -> Result<PairedBinaryContrast> {
    if a.len() != b.len() {
        bail!("paired binary arm length mismatch: {} vs {}", a.len(), b.len());
    }
    let n = a.len();
    let mut a_pass = 0usize;
    let mut b_pass = 0usize;
    let mut gains = 0usize;
    let mut losses = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        if xa {
            a_pass += 1;
        }
        if xb {
            b_pass += 1;
        }
        if xb && !xa {
            gains += 1;
        } else if xa && !xb {
            losses += 1;
        }
    }
    let mc = paired_mcnemar_exact(gains, losses)?;
    let p2_check = exact_mcnemar_two_sided(gains, losses);
    let _ = p2_check;
    Ok(PairedBinaryContrast {
        arm_a: arm_a.to_string(),
        arm_b: arm_b.to_string(),
        n,
        a_pass,
        b_pass,
        b_wins_a_loses: gains,
        a_wins_b_loses: losses,
        delta_pp: if n > 0 {
            ((b_pass as f64 - a_pass as f64) / (n as f64)) * 100.0
        } else {
            0.0
        },
        mcnemar_p_one_sided: mc.p_one_sided,
        mcnemar_p_two_sided: mc.p_two_sided,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedNllContrast {
    pub arm_a: String,
    pub arm_b: String,
    pub n_tasks: usize,
    pub mean_nll_a: f64,
    pub mean_nll_b: f64,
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

pub(crate) fn compare_paired_nll(arm_a: &str, a: &[f64], arm_b: &str, b: &[f64]) -> PairedNllContrast {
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
    let t_crit = if n >= 36 { 2.0301 } else { 2.201 };
    let t_stat = if se > 1e-12 { mean_d / se } else { 0.0 };
    let tasks_improved = diffs.iter().filter(|&&d| d < -1e-9).count();
    let tasks_worsened = diffs.iter().filter(|&&d| d > 1e-9).count();
    let ppl_a = mean_a.exp();
    let ppl_b = mean_b.exp();
    PairedNllContrast {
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

// ---------------------------------------------------------------------------
// Rust-DSL AST, Parser, Pretty-Printer & Dual-Mode Bytecode Compiler
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Int(i64),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    PlusEq,
    MinusEq,
    StarEq,
    DotDot,
    DotDotEq,
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Colon,
    Eq,
    EqEq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Bang,
    Semi,
    Newline,
}

fn tokenize_dsl(src: &str) -> std::result::Result<Vec<Tok>, String> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            if !matches!(out.last(), Some(Tok::Newline)) {
                out.push(Tok::Newline);
            }
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'#' || (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') {
            if b == b'/'
                && matches!(out.last(), Some(Tok::Ident(_) | Tok::Int(_) | Tok::RParen))
            {
                out.push(Tok::Slash);
                i += 2;
                continue;
            }
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let v = src[start..i]
                .parse::<i64>()
                .map_err(|_| format!("integer literal out of range: {}", &src[start..i]))?;
            out.push(Tok::Int(v));
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_string()));
            continue;
        }
        match b {
            b'+' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::PlusEq);
                    i += 2;
                } else {
                    out.push(Tok::Plus);
                    i += 1;
                }
            }
            b'-' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::MinusEq);
                    i += 2;
                } else {
                    out.push(Tok::Minus);
                    i += 1;
                }
            }
            b'*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::StarEq);
                    i += 2;
                } else {
                    out.push(Tok::Star);
                    i += 1;
                }
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'%' => {
                out.push(Tok::Percent);
                i += 1;
            }
            b'.' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'.' {
                    if i + 2 < bytes.len() && bytes[i + 2] == b'=' {
                        out.push(Tok::DotDotEq);
                        i += 3;
                    } else {
                        out.push(Tok::DotDot);
                        i += 2;
                    }
                } else {
                    return Err("unexpected '.'".into());
                }
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b'{' => {
                out.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                out.push(Tok::RBrace);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b';' => {
                out.push(Tok::Semi);
                i += 1;
            }
            b':' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::Eq);
                    i += 2;
                } else {
                    out.push(Tok::Colon);
                    i += 1;
                }
            }
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::EqEq);
                    i += 2;
                } else {
                    out.push(Tok::Eq);
                    i += 1;
                }
            }
            b'!' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::Neq);
                    i += 2;
                } else {
                    out.push(Tok::Bang);
                    i += 1;
                }
            }
            b'&' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'&' {
                    out.push(Tok::AndAnd);
                    i += 2;
                } else {
                    return Err("unexpected '&'".into());
                }
            }
            b'|' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'|' {
                    out.push(Tok::OrOr);
                    i += 2;
                } else {
                    return Err("unexpected '|'".into());
                }
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::Le);
                    i += 2;
                } else {
                    out.push(Tok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::Ge);
                    i += 2;
                } else {
                    out.push(Tok::Gt);
                    i += 1;
                }
            }
            _ => return Err(format!("unexpected character {:?}", b as char)),
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Neq,
}

impl BinOp {
    fn op_tag(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Mod => "mod",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::Eq => "eq",
            Self::Neq => "neq",
        }
    }

    pub(crate) fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Mod => "%",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::Eq => "==",
            Self::Neq => "!=",
        }
    }

    fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "add" => Some(Self::Add),
            "sub" => Some(Self::Sub),
            "mul" => Some(Self::Mul),
            "div" => Some(Self::Div),
            "mod" => Some(Self::Mod),
            "lt" => Some(Self::Lt),
            "le" => Some(Self::Le),
            "gt" => Some(Self::Gt),
            "ge" => Some(Self::Ge),
            "eq" => Some(Self::Eq),
            "neq" => Some(Self::Neq),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum DslExpr {
    Int(i64),
    Var(String),
    Neg(Box<DslExpr>),
    Not(Box<DslExpr>),
    Bin(BinOp, Box<DslExpr>, Box<DslExpr>),
    LogicalAnd(Box<DslExpr>, Box<DslExpr>),
    LogicalOr(Box<DslExpr>, Box<DslExpr>),
    Call(String, Vec<DslExpr>),
    Cond {
        cond: Box<DslExpr>,
        then_br: Box<DslExpr>,
        else_br: Box<DslExpr>,
    },
}

impl Default for DslExpr {
    fn default() -> Self {
        Self::Int(0)
    }
}

impl DslExpr {
    pub fn node_count(&self) -> usize {
        match self {
            Self::Int(_) | Self::Var(_) => 1,
            Self::Neg(a) | Self::Not(a) => 1 + a.node_count(),
            Self::Bin(_, a, b) | Self::LogicalAnd(a, b) | Self::LogicalOr(a, b) => {
                1 + a.node_count() + b.node_count()
            }
            Self::Call(_, args) => 1 + args.iter().map(Self::node_count).sum::<usize>(),
            Self::Cond {
                cond,
                then_br,
                else_br,
            } => 1 + cond.node_count() + then_br.node_count() + else_br.node_count(),
        }
    }

    pub fn to_rust_dsl(&self) -> String {
        match self {
            Self::Int(v) => v.to_string(),
            Self::Var(name) => name.clone(),
            Self::Neg(inner) => format!("(-{})", inner.to_rust_dsl()),
            Self::Not(inner) => format!("(!{})", inner.to_rust_dsl()),
            Self::Bin(op, lhs, rhs) => {
                format!("({} {} {})", lhs.to_rust_dsl(), op.symbol(), rhs.to_rust_dsl())
            }
            Self::LogicalAnd(a, b) => format!("({} && {})", a.to_rust_dsl(), b.to_rust_dsl()),
            Self::LogicalOr(a, b) => format!("({} || {})", a.to_rust_dsl(), b.to_rust_dsl()),
            Self::Call(name, args) => {
                let parts: Vec<String> = args.iter().map(Self::to_rust_dsl).collect();
                format!("{name}({})", parts.join(", "))
            }
            Self::Cond {
                cond,
                then_br,
                else_br,
            } => format!(
                "if {} {{ {} }} else {{ {} }}",
                cond.to_rust_dsl(),
                then_br.to_rust_dsl(),
                else_br.to_rust_dsl()
            ),
        }
    }

    fn substitute(&self, env: &BTreeMap<String, DslExpr>) -> DslExpr {
        match self {
            Self::Int(v) => Self::Int(*v),
            Self::Var(name) => env.get(name).cloned().unwrap_or_else(|| Self::Var(name.clone())),
            Self::Neg(a) => Self::Neg(Box::new(a.substitute(env))),
            Self::Not(a) => Self::Not(Box::new(a.substitute(env))),
            Self::Bin(op, a, b) => {
                Self::Bin(*op, Box::new(a.substitute(env)), Box::new(b.substitute(env)))
            }
            Self::LogicalAnd(a, b) => {
                Self::LogicalAnd(Box::new(a.substitute(env)), Box::new(b.substitute(env)))
            }
            Self::LogicalOr(a, b) => {
                Self::LogicalOr(Box::new(a.substitute(env)), Box::new(b.substitute(env)))
            }
            Self::Call(name, args) => {
                Self::Call(name.clone(), args.iter().map(|x| x.substitute(env)).collect())
            }
            Self::Cond {
                cond,
                then_br,
                else_br,
            } => Self::Cond {
                cond: Box::new(cond.substitute(env)),
                then_br: Box::new(then_br.substitute(env)),
                else_br: Box::new(else_br.substitute(env)),
            },
        }
    }

    pub(crate) fn expand_library_calls(&self, lib: &BTreeMap<String, Gen6Subroutine>, depth: usize) -> std::result::Result<DslExpr, String> {
        if depth > 8 {
            return Err("library call expansion depth exceeded".into());
        }
        match self {
            Self::Int(v) => Ok(Self::Int(*v)),
            Self::Var(s) => Ok(Self::Var(s.clone())),
            Self::Neg(a) => Ok(Self::Neg(Box::new(a.expand_library_calls(lib, depth)?))),
            Self::Not(a) => Ok(Self::Not(Box::new(a.expand_library_calls(lib, depth)?))),
            Self::Bin(op, a, b) => Ok(Self::Bin(
                *op,
                Box::new(a.expand_library_calls(lib, depth)?),
                Box::new(b.expand_library_calls(lib, depth)?),
            )),
            Self::LogicalAnd(a, b) => Ok(Self::LogicalAnd(
                Box::new(a.expand_library_calls(lib, depth)?),
                Box::new(b.expand_library_calls(lib, depth)?),
            )),
            Self::LogicalOr(a, b) => Ok(Self::LogicalOr(
                Box::new(a.expand_library_calls(lib, depth)?),
                Box::new(b.expand_library_calls(lib, depth)?),
            )),
            Self::Cond {
                cond,
                then_br,
                else_br,
            } => Ok(Self::Cond {
                cond: Box::new(cond.expand_library_calls(lib, depth)?),
                then_br: Box::new(then_br.expand_library_calls(lib, depth)?),
                else_br: Box::new(else_br.expand_library_calls(lib, depth)?),
            }),
            Self::Call(name, args) => {
                let mut expanded_args = Vec::with_capacity(args.len());
                for a in args {
                    expanded_args.push(a.expand_library_calls(lib, depth)?);
                }
                if let Some(sub) = lib.get(name) {
                    if expanded_args.len() != sub.params.len() {
                        return Err(format!(
                            "library call `{name}` expected {} args, got {}",
                            sub.params.len(),
                            expanded_args.len()
                        ));
                    }
                    let mut env = BTreeMap::new();
                    for (p, arg) in sub.params.iter().zip(expanded_args) {
                        env.insert(p.clone(), arg);
                    }
                    let inlined = sub.body_expr.substitute(&env);
                    inlined.expand_library_calls(lib, depth + 1)
                } else {
                    Ok(Self::Call(name.clone(), expanded_args))
                }
            }
        }
    }

    pub(crate) fn count_lib_calls(&self, lib: &BTreeMap<String, Gen6Subroutine>) -> usize {
        match self {
            Self::Int(_) | Self::Var(_) => 0,
            Self::Neg(a) | Self::Not(a) => a.count_lib_calls(lib),
            Self::Bin(_, a, b) | Self::LogicalAnd(a, b) | Self::LogicalOr(a, b) => {
                a.count_lib_calls(lib) + b.count_lib_calls(lib)
            }
            Self::Cond {
                cond,
                then_br,
                else_br,
            } => cond.count_lib_calls(lib) + then_br.count_lib_calls(lib) + else_br.count_lib_calls(lib),
            Self::Call(name, args) => {
                usize::from(lib.contains_key(name))
                    + args.iter().map(|a| a.count_lib_calls(lib)).sum::<usize>()
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DslStmt {
    Assign {
        name: String,
        expr: DslExpr,
    },
    Return(DslExpr),
    If {
        cond: DslExpr,
        then_body: Vec<DslStmt>,
        else_body: Vec<DslStmt>,
    },
    ForRange {
        var: String,
        start: DslExpr,
        end: DslExpr,
        inclusive: bool,
        body: Vec<DslStmt>,
    },
}

impl DslStmt {
    pub fn node_count(&self) -> usize {
        match self {
            Self::Assign { expr, .. } => 1 + expr.node_count(),
            Self::Return(expr) => 1 + expr.node_count(),
            Self::If {
                cond,
                then_body,
                else_body,
            } => {
                1 + cond.node_count()
                    + then_body.iter().map(Self::node_count).sum::<usize>()
                    + else_body.iter().map(Self::node_count).sum::<usize>()
            }
            Self::ForRange {
                start, end, body, ..
            } => {
                1 + start.node_count()
                    + end.node_count()
                    + body.iter().map(Self::node_count).sum::<usize>()
            }
        }
    }

    pub(crate) fn expand_library_calls(&self, lib: &BTreeMap<String, Gen6Subroutine>) -> std::result::Result<DslStmt, String> {
        match self {
            Self::Assign { name, expr } => Ok(Self::Assign {
                name: name.clone(),
                expr: expr.expand_library_calls(lib, 0)?,
            }),
            Self::Return(expr) => Ok(Self::Return(expr.expand_library_calls(lib, 0)?)),
            Self::If {
                cond,
                then_body,
                else_body,
            } => {
                let mut tb = Vec::with_capacity(then_body.len());
                for s in then_body {
                    tb.push(s.expand_library_calls(lib)?);
                }
                let mut eb = Vec::with_capacity(else_body.len());
                for s in else_body {
                    eb.push(s.expand_library_calls(lib)?);
                }
                Ok(Self::If {
                    cond: cond.expand_library_calls(lib, 0)?,
                    then_body: tb,
                    else_body: eb,
                })
            }
            Self::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                let mut nb = Vec::with_capacity(body.len());
                for s in body {
                    nb.push(s.expand_library_calls(lib)?);
                }
                Ok(Self::ForRange {
                    var: var.clone(),
                    start: start.expand_library_calls(lib, 0)?,
                    end: end.expand_library_calls(lib, 0)?,
                    inclusive: *inclusive,
                    body: nb,
                })
            }
        }
    }

    pub(crate) fn count_lib_calls(&self, lib: &BTreeMap<String, Gen6Subroutine>) -> usize {
        match self {
            Self::Assign { expr, .. } | Self::Return(expr) => expr.count_lib_calls(lib),
            Self::If {
                cond,
                then_body,
                else_body,
            } => {
                cond.count_lib_calls(lib)
                    + then_body.iter().map(|s| s.count_lib_calls(lib)).sum::<usize>()
                    + else_body.iter().map(|s| s.count_lib_calls(lib)).sum::<usize>()
            }
            Self::ForRange {
                start, end, body, ..
            } => {
                start.count_lib_calls(lib)
                    + end.count_lib_calls(lib)
                    + body.iter().map(|s| s.count_lib_calls(lib)).sum::<usize>()
            }
        }
    }

    fn format_indented(&self, indent: usize, out: &mut Vec<String>) {
        let pad = " ".repeat(indent);
        match self {
            Self::Assign { name, expr } => {
                out.push(format!("{pad}{name} = {}", expr.to_rust_dsl()));
            }
            Self::Return(expr) => {
                out.push(format!("{pad}return {}", expr.to_rust_dsl()));
            }
            Self::If {
                cond,
                then_body,
                else_body,
            } => {
                out.push(format!("{pad}if {} {{", cond.to_rust_dsl()));
                for s in then_body {
                    s.format_indented(indent + 4, out);
                }
                if else_body.is_empty() {
                    out.push(format!("{pad}}}"));
                } else {
                    out.push(format!("{pad}}} else {{"));
                    for s in else_body {
                        s.format_indented(indent + 4, out);
                    }
                    out.push(format!("{pad}}}"));
                }
            }
            Self::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                let dots = if *inclusive { "..=" } else { ".." };
                out.push(format!(
                    "{pad}for {var} in {}{dots}{} {{",
                    start.to_rust_dsl(),
                    end.to_rust_dsl()
                ));
                for s in body {
                    s.format_indented(indent + 4, out);
                }
                out.push(format!("{pad}}}"));
            }
        }
    }
}

pub fn program_ast_nodes(stmts: &[DslStmt]) -> usize {
    stmts.iter().map(DslStmt::node_count).sum()
}

pub fn format_dsl_body(stmts: &[DslStmt]) -> String {
    let mut lines = Vec::new();
    for s in stmts {
        s.format_indented(4, &mut lines);
    }
    let body = lines.join("\n");
    let trimmed = body.strip_prefix("    ").unwrap_or(&body);
    format!("{trimmed}\n}}")
}

fn count_stmt_items(stmts: &[DslStmt]) -> usize {
    let mut n = 0usize;
    for s in stmts {
        n += 1;
        match s {
            DslStmt::If {
                then_body,
                else_body,
                ..
            } => n += count_stmt_items(then_body) + count_stmt_items(else_body),
            DslStmt::ForRange { body, .. } => n += count_stmt_items(body),
            DslStmt::Assign { .. } | DslStmt::Return(_) => {}
        }
    }
    n
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn new(toks: Vec<Tok>) -> Self {
        Self { toks, pos: 0 }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn peek_n(&self, offset: usize) -> Option<&Tok> {
        self.toks.get(self.pos + offset)
    }

    fn bump(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn skip_seps(&mut self) {
        while matches!(self.peek(), Some(Tok::Newline | Tok::Semi)) {
            self.bump();
        }
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek(), Some(Tok::Newline)) {
            self.bump();
        }
    }

    fn expect(&mut self, expected: &Tok) -> std::result::Result<(), String> {
        match self.bump() {
            Some(ref t) if t == expected => Ok(()),
            other => Err(format!("expected {expected:?}, got {other:?}")),
        }
    }

    fn parse_program(&mut self) -> std::result::Result<Vec<DslStmt>, String> {
        let mut stmts = Vec::new();
        loop {
            self.skip_seps();
            match self.peek() {
                None => break,
                Some(Tok::RBrace) => {
                    self.bump();
                    break;
                }
                _ => stmts.push(self.parse_stmt(0)?),
            }
        }
        Ok(stmts)
    }

    fn parse_block(&mut self, depth: usize) -> std::result::Result<Vec<DslStmt>, String> {
        if depth > MAX_AST_DEPTH {
            return Err("block nesting depth exceeded".into());
        }
        self.skip_newlines();
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        loop {
            self.skip_seps();
            match self.peek() {
                Some(Tok::RBrace) => {
                    self.bump();
                    break;
                }
                None => return Err("unterminated '{' block".into()),
                _ => stmts.push(self.parse_stmt(depth + 1)?),
            }
        }
        Ok(stmts)
    }

    fn parse_for_stmt(&mut self, depth: usize) -> std::result::Result<DslStmt, String> {
        self.bump(); // `for`
        let var = match self.bump() {
            Some(Tok::Ident(name)) => name,
            other => return Err(format!("expected loop variable, got {other:?}")),
        };
        match self.bump() {
            Some(Tok::Ident(ref s)) if s == "in" => {}
            other => return Err(format!("expected 'in', got {other:?}")),
        }
        let (start, end, inclusive) = if matches!(self.peek(), Some(Tok::Ident(s)) if s == "range")
            && self.peek_n(1) == Some(&Tok::LParen)
        {
            self.bump();
            self.bump();
            let first = self.parse_additive(depth + 1)?;
            if self.peek() == Some(&Tok::Comma) {
                self.bump();
                let second = self.parse_additive(depth + 1)?;
                self.expect(&Tok::RParen)?;
                (first, second, false)
            } else {
                self.expect(&Tok::RParen)?;
                (DslExpr::Int(0), first, false)
            }
        } else {
            let s_expr = self.parse_additive(depth + 1)?;
            let incl = match self.bump() {
                Some(Tok::DotDot) => false,
                Some(Tok::DotDotEq) => true,
                other => return Err(format!("expected '..' or '..=', got {other:?}")),
            };
            let e_expr = self.parse_additive(depth + 1)?;
            (s_expr, e_expr, incl)
        };
        let body = self.parse_block(depth + 1)?;
        Ok(DslStmt::ForRange {
            var,
            start,
            end,
            inclusive,
            body,
        })
    }

    fn parse_if_stmt(&mut self, depth: usize) -> std::result::Result<DslStmt, String> {
        self.bump(); // `if`
        let cond = self.parse_logical_or(depth + 1)?;
        let then_body = self.parse_block(depth + 1)?;
        let save = self.pos;
        self.skip_newlines();
        let else_body = if matches!(self.peek(), Some(Tok::Ident(s)) if s == "else") {
            self.bump();
            self.skip_newlines();
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "if") {
                vec![self.parse_if_stmt(depth + 1)?]
            } else {
                self.parse_block(depth + 1)?
            }
        } else {
            self.pos = save;
            Vec::new()
        };
        Ok(DslStmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_stmt(&mut self, depth: usize) -> std::result::Result<DslStmt, String> {
        if depth > MAX_AST_DEPTH {
            return Err("statement nesting depth exceeded".into());
        }
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "for") {
            return self.parse_for_stmt(depth);
        }
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "if") {
            let save = self.pos;
            self.bump();
            let is_block_if = if self.parse_logical_or(depth + 1).is_ok() {
                self.skip_newlines();
                self.peek() == Some(&Tok::LBrace)
            } else {
                false
            };
            self.pos = save;
            if is_block_if {
                return self.parse_if_stmt(depth);
            }
        }
        let has_let = if matches!(self.peek(), Some(Tok::Ident(s)) if s == "let") {
            self.bump();
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "mut") {
                self.bump();
            }
            true
        } else {
            false
        };
        if !has_let && matches!(self.peek(), Some(Tok::Ident(s)) if s == "return" || s == "ret") {
            self.bump();
            let expr = self.parse_expr(depth)?;
            if self.peek() == Some(&Tok::Semi) {
                self.bump();
            }
            return Ok(DslStmt::Return(expr));
        }
        if let Some(Tok::Ident(name)) = self.peek().cloned() {
            if self.peek_n(1) == Some(&Tok::Colon)
                && matches!(self.peek_n(2), Some(Tok::Ident(_)))
                && self.peek_n(3) == Some(&Tok::Eq)
            {
                self.bump();
                self.bump();
                self.bump();
                self.bump();
                let expr = self.parse_expr(depth)?;
                if self.peek() == Some(&Tok::Semi) {
                    self.bump();
                }
                return Ok(DslStmt::Assign { name, expr });
            }
            if self.peek_n(1) == Some(&Tok::Eq) {
                self.bump();
                self.bump();
                let expr = self.parse_expr(depth)?;
                if self.peek() == Some(&Tok::Semi) {
                    self.bump();
                }
                return Ok(DslStmt::Assign { name, expr });
            }
            if !has_let
                && matches!(self.peek_n(1), Some(Tok::PlusEq | Tok::MinusEq | Tok::StarEq))
            {
                self.bump();
                let op = match self.bump() {
                    Some(Tok::PlusEq) => BinOp::Add,
                    Some(Tok::MinusEq) => BinOp::Sub,
                    _ => BinOp::Mul,
                };
                let rhs = self.parse_expr(depth)?;
                if self.peek() == Some(&Tok::Semi) {
                    self.bump();
                }
                return Ok(DslStmt::Assign {
                    name: name.clone(),
                    expr: DslExpr::Bin(op, Box::new(DslExpr::Var(name)), Box::new(rhs)),
                });
            }
        }
        let expr = self.parse_expr(depth)?;
        if self.peek() == Some(&Tok::Semi) {
            self.bump();
        }
        Ok(DslStmt::Return(expr))
    }

    fn parse_expr(&mut self, depth: usize) -> std::result::Result<DslExpr, String> {
        if depth > MAX_AST_DEPTH {
            return Err("expression depth exceeded".into());
        }
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "if") {
            if self.peek_n(1) == Some(&Tok::LParen) {
                let save = self.pos;
                self.bump();
                self.bump();
                let first = self.parse_expr(depth + 1)?;
                if self.peek() == Some(&Tok::Comma) {
                    self.bump();
                    let then_br = self.parse_expr(depth + 1)?;
                    self.expect(&Tok::Comma)?;
                    let else_br = self.parse_expr(depth + 1)?;
                    self.expect(&Tok::RParen)?;
                    return Ok(DslExpr::Cond {
                        cond: Box::new(first),
                        then_br: Box::new(then_br),
                        else_br: Box::new(else_br),
                    });
                }
                self.pos = save;
            }
            self.bump();
            let cond = self.parse_logical_or(depth + 1)?;
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "then") {
                self.bump();
                let then_br = self.parse_expr(depth + 1)?;
                match self.bump() {
                    Some(Tok::Ident(s)) if s == "else" => {}
                    other => return Err(format!("expected 'else', got {other:?}")),
                }
                let else_br = self.parse_expr(depth + 1)?;
                return Ok(DslExpr::Cond {
                    cond: Box::new(cond),
                    then_br: Box::new(then_br),
                    else_br: Box::new(else_br),
                });
            }
            self.skip_newlines();
            self.expect(&Tok::LBrace)?;
            self.skip_newlines();
            let then_br = self.parse_expr(depth + 1)?;
            self.skip_seps();
            self.expect(&Tok::RBrace)?;
            self.skip_newlines();
            match self.bump() {
                Some(Tok::Ident(s)) if s == "else" => {}
                other => return Err(format!("expected 'else', got {other:?}")),
            }
            self.skip_newlines();
            let else_br = if matches!(self.peek(), Some(Tok::Ident(s)) if s == "if") {
                self.parse_expr(depth + 1)?
            } else {
                self.expect(&Tok::LBrace)?;
                self.skip_newlines();
                let e = self.parse_expr(depth + 1)?;
                self.skip_seps();
                self.expect(&Tok::RBrace)?;
                e
            };
            return Ok(DslExpr::Cond {
                cond: Box::new(cond),
                then_br: Box::new(then_br),
                else_br: Box::new(else_br),
            });
        }
        let left = self.parse_logical_or(depth)?;
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "if") {
            self.bump();
            let cond = self.parse_logical_or(depth + 1)?;
            match self.bump() {
                Some(Tok::Ident(s)) if s == "else" => {}
                other => return Err(format!("expected 'else' in ternary, got {other:?}")),
            }
            let else_br = self.parse_expr(depth + 1)?;
            return Ok(DslExpr::Cond {
                cond: Box::new(cond),
                then_br: Box::new(left),
                else_br: Box::new(else_br),
            });
        }
        Ok(left)
    }

    fn parse_logical_or(&mut self, depth: usize) -> std::result::Result<DslExpr, String> {
        let mut lhs = self.parse_logical_and(depth)?;
        while matches!(self.peek(), Some(Tok::OrOr))
            || matches!(self.peek(), Some(Tok::Ident(s)) if s == "or")
        {
            self.bump();
            let rhs = self.parse_logical_and(depth)?;
            lhs = DslExpr::LogicalOr(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_logical_and(&mut self, depth: usize) -> std::result::Result<DslExpr, String> {
        let mut lhs = self.parse_logical_not(depth)?;
        while matches!(self.peek(), Some(Tok::AndAnd))
            || matches!(self.peek(), Some(Tok::Ident(s)) if s == "and")
        {
            self.bump();
            let rhs = self.parse_logical_not(depth)?;
            lhs = DslExpr::LogicalAnd(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_logical_not(&mut self, depth: usize) -> std::result::Result<DslExpr, String> {
        if depth > MAX_AST_DEPTH {
            return Err("expression depth exceeded".into());
        }
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "not") {
            self.bump();
            return Ok(DslExpr::Not(Box::new(self.parse_logical_not(depth + 1)?)));
        }
        self.parse_comparison(depth)
    }

    fn parse_comparison(&mut self, depth: usize) -> std::result::Result<DslExpr, String> {
        let mut lhs = self.parse_additive(depth)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Lt) => BinOp::Lt,
                Some(Tok::Le) => BinOp::Le,
                Some(Tok::Gt) => BinOp::Gt,
                Some(Tok::Ge) => BinOp::Ge,
                Some(Tok::EqEq) => BinOp::Eq,
                Some(Tok::Neq) => BinOp::Neq,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_additive(depth)?;
            lhs = DslExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self, depth: usize) -> std::result::Result<DslExpr, String> {
        let mut lhs = self.parse_multiplicative(depth)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Plus) => BinOp::Add,
                Some(Tok::Minus) => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_multiplicative(depth)?;
            lhs = DslExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self, depth: usize) -> std::result::Result<DslExpr, String> {
        let mut lhs = self.parse_unary(depth)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Star) => BinOp::Mul,
                Some(Tok::Slash) => BinOp::Div,
                Some(Tok::Percent) => BinOp::Mod,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary(depth)?;
            lhs = DslExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> std::result::Result<DslExpr, String> {
        if depth > MAX_AST_DEPTH {
            return Err("expression depth exceeded".into());
        }
        match self.peek() {
            Some(Tok::Minus) => {
                self.bump();
                Ok(DslExpr::Neg(Box::new(self.parse_unary(depth + 1)?)))
            }
            Some(Tok::Plus) => {
                self.bump();
                self.parse_unary(depth + 1)
            }
            Some(Tok::Bang) => {
                self.bump();
                Ok(DslExpr::Not(Box::new(self.parse_unary(depth + 1)?)))
            }
            _ => self.parse_primary(depth),
        }
    }

    fn parse_primary(&mut self, depth: usize) -> std::result::Result<DslExpr, String> {
        match self.bump() {
            Some(Tok::Int(v)) => Ok(DslExpr::Int(v)),
            Some(Tok::LParen) => {
                self.skip_newlines();
                let inner = self.parse_expr(depth + 1)?;
                self.skip_newlines();
                self.expect(&Tok::RParen)?;
                Ok(inner)
            }
            Some(Tok::Ident(name)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.bump();
                    self.skip_newlines();
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            self.skip_newlines();
                            args.push(self.parse_expr(depth + 1)?);
                            self.skip_newlines();
                            if self.peek() == Some(&Tok::Comma) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(DslExpr::Call(name, args))
                } else if name == "true" {
                    Ok(DslExpr::Int(1))
                } else if name == "false" {
                    Ok(DslExpr::Int(0))
                } else {
                    Ok(DslExpr::Var(name))
                }
            }
            other => Err(format!("unexpected token in primary: {other:?}")),
        }
    }
}

pub fn parse_dsl_program(raw_dsl: &str) -> std::result::Result<Vec<DslStmt>, String> {
    let normalized = normalize_dsl_source(raw_dsl);
    if normalized.trim().is_empty() {
        return Err("no DSL statements found".into());
    }
    let toks = tokenize_dsl(&normalized)?;
    if toks.is_empty() {
        return Err("tokenized 0 DSL tokens".into());
    }
    let mut parser = Parser::new(toks);
    let stmts = parser.parse_program()?;
    parser.skip_seps();
    if parser.pos < parser.toks.len() {
        return Err(format!("trailing tokens at {:?}", &parser.toks[parser.pos..]));
    }
    if stmts.is_empty() {
        return Err("parsed 0 DSL statements".into());
    }
    let total = count_stmt_items(&stmts);
    if total > MAX_AST_STMTS {
        return Err(format!("too many statements ({total} > {MAX_AST_STMTS})"));
    }
    Ok(stmts)
}

/// Convert straight-line DSL statements (including `if { x = a } else { x = b }`) into a single
/// pure expression DAG (when no `for` loop is present), enabling full cross-statement Egglog
/// equality saturation, CSE, and anti-unification. Returns `None` if a loop is present.
pub fn lower_straight_line_to_expr(stmts: &[DslStmt], param_names: &[String]) -> Option<DslExpr> {
    let mut env: BTreeMap<String, DslExpr> = param_names
        .iter()
        .map(|p| (p.clone(), DslExpr::Var(p.clone())))
        .collect();
    let mut last_assigned: Option<DslExpr> = None;

    fn lower_block(
        stmts: &[DslStmt],
        env: &mut BTreeMap<String, DslExpr>,
        last_assigned: &mut Option<DslExpr>,
    ) -> Option<Option<DslExpr>> {
        for s in stmts {
            match s {
                DslStmt::Assign { name, expr } => {
                    let sub = expr.substitute(env);
                    env.insert(name.clone(), sub.clone());
                    *last_assigned = Some(sub);
                }
                DslStmt::Return(expr) => {
                    return Some(Some(expr.substitute(env)));
                }
                DslStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = cond.substitute(env);
                    let mut env_t = env.clone();
                    let mut last_t = last_assigned.clone();
                    let ret_t = lower_block(then_body, &mut env_t, &mut last_t)?;
                    let mut env_e = env.clone();
                    let mut last_e = last_assigned.clone();
                    let ret_e = lower_block(else_body, &mut env_e, &mut last_e)?;
                    match (ret_t, ret_e) {
                        (Some(rt), Some(re)) => {
                            return Some(Some(DslExpr::Cond {
                                cond: Box::new(c),
                                then_br: Box::new(rt),
                                else_br: Box::new(re),
                            }));
                        }
                        (None, None) => {
                            let mut all_vars: BTreeSet<String> = BTreeSet::new();
                            for k in env_t.keys().chain(env_e.keys()) {
                                all_vars.insert(k.clone());
                            }
                            for k in all_vars {
                                let vt = env_t.get(&k).cloned();
                                let ve = env_e.get(&k).cloned();
                                match (vt, ve) {
                                    (Some(a), Some(b)) if a == b => {
                                        env.insert(k, a);
                                    }
                                    (Some(a), Some(b)) => {
                                        let merged = DslExpr::Cond {
                                            cond: Box::new(c.clone()),
                                            then_br: Box::new(a),
                                            else_br: Box::new(b),
                                        };
                                        env.insert(k, merged.clone());
                                        *last_assigned = Some(merged);
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => return None,
                    }
                }
                DslStmt::ForRange { .. } => return None,
            }
        }
        Some(None)
    }

    match lower_block(stmts, &mut env, &mut last_assigned)? {
        Some(ret) => Some(ret),
        None => last_assigned,
    }
}

/// Emit bytecode from parsed AST. When `optimized == true`, uses register-direct emission
/// (no redundant temp `Mov` for variables/constants and no redundant assignment `Mov` when
/// emitting straight to permanent register), plus constant folding on simple ops.
struct AstBytecodeEmitter {
    instrs: Vec<Instr>,
    vars: BTreeMap<String, u8>,
    active_loop_vars: BTreeSet<String>,
    loop_depth: usize,
    next_perm_reg: u8,
    temp_top: u8,
    optimized: bool,
    const_regs: BTreeMap<i64, u8>,
}

impl AstBytecodeEmitter {
    fn new(param_names: &[String], optimized: bool) -> std::result::Result<Self, String> {
        if param_names.len() > 16 {
            return Err("too many parameters for 32-register VM".into());
        }
        let mut instrs = Vec::new();
        let mut vars = BTreeMap::new();
        for (idx, name) in param_names.iter().enumerate() {
            let reg = idx as u8;
            instrs.push(Instr::LoadScalar {
                dst: reg,
                param: idx,
            });
            vars.insert(name.clone(), reg);
        }
        Ok(Self {
            instrs,
            vars,
            active_loop_vars: BTreeSet::new(),
            loop_depth: 0,
            next_perm_reg: param_names.len() as u8,
            temp_top: MAX_VM_REGS,
            optimized,
            const_regs: BTreeMap::new(),
        })
    }

    fn alloc_perm(&mut self, name: &str) -> std::result::Result<u8, String> {
        if let Some(&r) = self.vars.get(name) {
            return Ok(r);
        }
        if self.next_perm_reg >= self.temp_top {
            return Err("VM register pressure exceeded (perm)".into());
        }
        let r = self.next_perm_reg;
        self.next_perm_reg += 1;
        self.vars.insert(name.to_string(), r);
        Ok(r)
    }

    fn alloc_temp(&mut self) -> std::result::Result<u8, String> {
        if self.temp_top <= self.next_perm_reg {
            return Err("VM register pressure exceeded (temp)".into());
        }
        self.temp_top -= 1;
        Ok(self.temp_top)
    }

    fn free_temp(&mut self, reg: u8) -> std::result::Result<(), String> {
        if reg != self.temp_top {
            return Err(format!(
                "internal compiler temp LIFO mismatch: freed r{reg}, top r{}",
                self.temp_top
            ));
        }
        self.temp_top += 1;
        Ok(())
    }

    fn get_or_load_const(&mut self, val: i64) -> std::result::Result<(u8, bool), String> {
        if self.optimized && self.loop_depth == 0 {
            if let Some(&r) = self.const_regs.get(&val) {
                return Ok((r, false));
            }
            if self.next_perm_reg + 6 < self.temp_top {
                let r = self.next_perm_reg;
                self.next_perm_reg += 1;
                self.instrs.push(Instr::LoadConst { dst: r, val });
                self.const_regs.insert(val, r);
                return Ok((r, false));
            }
        }
        let t = self.alloc_temp()?;
        self.instrs.push(Instr::LoadConst { dst: t, val });
        Ok((t, true))
    }

    /// Evaluate `expr` returning `(reg, is_temp_owned)`. In `optimized` mode, avoids copying
    /// existing variable registers or cached constant registers into temporary slots!
    fn emit_expr_val(&mut self, expr: &DslExpr) -> std::result::Result<(u8, bool), String> {
        if self.optimized {
            match expr {
                DslExpr::Var(name) => {
                    let &r = self
                        .vars
                        .get(name)
                        .ok_or_else(|| format!("undefined identifier `{name}`"))?;
                    return Ok((r, false));
                }
                DslExpr::Int(v) => {
                    return self.get_or_load_const(*v);
                }
                _ => {}
            }
        }
        let t = self.alloc_temp()?;
        self.emit_expr_into(expr, t)?;
        Ok((t, true))
    }

    fn emit_expr_into(&mut self, expr: &DslExpr, dst: u8) -> std::result::Result<(), String> {
        match expr {
            DslExpr::Int(v) => {
                self.instrs.push(Instr::LoadConst { dst, val: *v });
                Ok(())
            }
            DslExpr::Var(name) => {
                let &src = self
                    .vars
                    .get(name)
                    .ok_or_else(|| format!("undefined identifier `{name}`"))?;
                if src != dst {
                    self.instrs.push(Instr::Mov { dst, src });
                }
                Ok(())
            }
            DslExpr::Neg(inner) => {
                let (r0, own0) = self.get_or_load_const(0)?;
                let (r1, own1) = self.emit_expr_val(inner)?;
                self.instrs.push(Instr::Sub { dst, a: r0, b: r1 });
                if own1 {
                    self.free_temp(r1)?;
                }
                if own0 {
                    self.free_temp(r0)?;
                }
                Ok(())
            }
            DslExpr::Not(inner) => {
                let (rv, ownv) = self.emit_expr_val(inner)?;
                let (r0, own0) = self.get_or_load_const(0)?;
                self.instrs.push(Instr::CmpEq { dst, a: rv, b: r0 });
                if own0 {
                    self.free_temp(r0)?;
                }
                if ownv {
                    self.free_temp(rv)?;
                }
                Ok(())
            }
            DslExpr::LogicalAnd(lhs, rhs) => {
                let (ra, owna) = self.emit_expr_val(lhs)?;
                let jz_false = self.instrs.len();
                self.instrs.push(Instr::JumpIfZero {
                    cond: ra,
                    target: 0,
                });
                if owna {
                    self.free_temp(ra)?;
                }
                let rb = self.alloc_temp()?;
                self.emit_expr_into(rhs, rb)?;
                let r0 = self.alloc_temp()?;
                self.instrs.push(Instr::LoadConst { dst: r0, val: 0 });
                self.instrs.push(Instr::CmpEq {
                    dst: rb,
                    a: rb,
                    b: r0,
                });
                self.instrs.push(Instr::CmpEq {
                    dst,
                    a: rb,
                    b: r0,
                });
                self.free_temp(r0)?;
                self.free_temp(rb)?;
                let jmp_end = self.instrs.len();
                self.instrs.push(Instr::Jump { target: 0 });
                let false_pos = self.instrs.len();
                self.instrs.push(Instr::LoadConst { dst, val: 0 });
                let end_pos = self.instrs.len();
                if let Instr::JumpIfZero { target, .. } = &mut self.instrs[jz_false] {
                    *target = false_pos;
                }
                if let Instr::Jump { target } = &mut self.instrs[jmp_end] {
                    *target = end_pos;
                }
                Ok(())
            }
            DslExpr::LogicalOr(lhs, rhs) => {
                let (ra, owna) = self.emit_expr_val(lhs)?;
                let jnz_true = self.instrs.len();
                self.instrs.push(Instr::JumpIfNonZero {
                    cond: ra,
                    target: 0,
                });
                if owna {
                    self.free_temp(ra)?;
                }
                let rb = self.alloc_temp()?;
                self.emit_expr_into(rhs, rb)?;
                let r0 = self.alloc_temp()?;
                self.instrs.push(Instr::LoadConst { dst: r0, val: 0 });
                self.instrs.push(Instr::CmpEq {
                    dst: rb,
                    a: rb,
                    b: r0,
                });
                self.instrs.push(Instr::CmpEq {
                    dst,
                    a: rb,
                    b: r0,
                });
                self.free_temp(r0)?;
                self.free_temp(rb)?;
                let jmp_end = self.instrs.len();
                self.instrs.push(Instr::Jump { target: 0 });
                let true_pos = self.instrs.len();
                self.instrs.push(Instr::LoadConst { dst, val: 1 });
                let end_pos = self.instrs.len();
                if let Instr::JumpIfNonZero { target, .. } = &mut self.instrs[jnz_true] {
                    *target = true_pos;
                }
                if let Instr::Jump { target } = &mut self.instrs[jmp_end] {
                    *target = end_pos;
                }
                Ok(())
            }
            DslExpr::Bin(op, lhs, rhs) => {
                let (ra, owna) = self.emit_expr_val(lhs)?;
                let (rb, ownb) = self.emit_expr_val(rhs)?;
                match op {
                    BinOp::Add => self.instrs.push(Instr::Add { dst, a: ra, b: rb }),
                    BinOp::Sub => self.instrs.push(Instr::Sub { dst, a: ra, b: rb }),
                    BinOp::Mul => self.instrs.push(Instr::Mul { dst, a: ra, b: rb }),
                    BinOp::Div => self.instrs.push(Instr::Div { dst, a: ra, b: rb }),
                    BinOp::Mod => self.instrs.push(Instr::Mod { dst, a: ra, b: rb }),
                    BinOp::Lt => self.instrs.push(Instr::CmpLt { dst, a: ra, b: rb }),
                    BinOp::Gt => self.instrs.push(Instr::CmpGt { dst, a: ra, b: rb }),
                    BinOp::Ge => self.instrs.push(Instr::CmpGe { dst, a: ra, b: rb }),
                    BinOp::Eq => self.instrs.push(Instr::CmpEq { dst, a: ra, b: rb }),
                    BinOp::Le => self.instrs.push(Instr::CmpGe { dst, a: rb, b: ra }),
                    BinOp::Neq => {
                        let t_eq = self.alloc_temp()?;
                        let (r0, own0) = self.get_or_load_const(0)?;
                        self.instrs.push(Instr::CmpEq {
                            dst: t_eq,
                            a: ra,
                            b: rb,
                        });
                        self.instrs.push(Instr::CmpEq {
                            dst,
                            a: t_eq,
                            b: r0,
                        });
                        if own0 {
                            self.free_temp(r0)?;
                        }
                        self.free_temp(t_eq)?;
                    }
                }
                if ownb {
                    self.free_temp(rb)?;
                }
                if owna {
                    self.free_temp(ra)?;
                }
                Ok(())
            }
            DslExpr::Call(name, args) => {
                let lname = name.to_ascii_lowercase();
                match lname.as_str() {
                    "min" | "max" => {
                        if args.len() < 2 {
                            return Err(format!("{lname} requires >= 2 args"));
                        }
                        self.emit_expr_into(&args[0], dst)?;
                        for arg in &args[1..] {
                            let (rb, ownb) = self.emit_expr_val(arg)?;
                            if lname == "min" {
                                self.instrs.push(Instr::Min { dst, a: dst, b: rb });
                            } else {
                                self.instrs.push(Instr::Max { dst, a: dst, b: rb });
                            }
                            if ownb {
                                self.free_temp(rb)?;
                            }
                        }
                        Ok(())
                    }
                    "clamp" => {
                        if args.len() != 3 {
                            return Err("clamp requires 3 args".into());
                        }
                        self.emit_expr_into(&args[0], dst)?;
                        let (rlo, ownlo) = self.emit_expr_val(&args[1])?;
                        let (rhi, ownhi) = self.emit_expr_val(&args[2])?;
                        self.instrs.push(Instr::Max {
                            dst,
                            a: dst,
                            b: rlo,
                        });
                        self.instrs.push(Instr::Min {
                            dst,
                            a: dst,
                            b: rhi,
                        });
                        if ownhi {
                            self.free_temp(rhi)?;
                        }
                        if ownlo {
                            self.free_temp(rlo)?;
                        }
                        Ok(())
                    }
                    "abs" => {
                        if args.len() != 1 {
                            return Err("abs requires 1 arg".into());
                        }
                        self.emit_expr_into(&args[0], dst)?;
                        let (r0, own0) = self.get_or_load_const(0)?;
                        let rneg = self.alloc_temp()?;
                        self.instrs.push(Instr::Sub {
                            dst: rneg,
                            a: r0,
                            b: dst,
                        });
                        self.instrs.push(Instr::Max {
                            dst,
                            a: dst,
                            b: rneg,
                        });
                        self.free_temp(rneg)?;
                        if own0 {
                            self.free_temp(r0)?;
                        }
                        Ok(())
                    }
                    "floor" | "int" => {
                        if args.len() != 1 {
                            return Err(format!("{lname} requires 1 arg"));
                        }
                        self.emit_expr_into(&args[0], dst)
                    }
                    _ => Err(format!("unsupported function `{name}`")),
                }
            }
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => {
                let (rc, ownc) = self.emit_expr_val(cond)?;
                let jz_idx = self.instrs.len();
                self.instrs.push(Instr::JumpIfZero {
                    cond: rc,
                    target: 0,
                });
                if ownc {
                    self.free_temp(rc)?;
                }
                self.emit_expr_into(then_br, dst)?;
                let jmp_end = self.instrs.len();
                self.instrs.push(Instr::Jump { target: 0 });
                let else_start = self.instrs.len();
                self.emit_expr_into(else_br, dst)?;
                let end_pos = self.instrs.len();
                if let Instr::JumpIfZero { target, .. } = &mut self.instrs[jz_idx] {
                    *target = else_start;
                }
                if let Instr::Jump { target } = &mut self.instrs[jmp_end] {
                    *target = end_pos;
                }
                Ok(())
            }
        }
    }

    fn emit_stmt_list(
        &mut self,
        stmts: &[DslStmt],
        param_set: &BTreeSet<&str>,
        last_assigned: &mut Option<u8>,
    ) -> std::result::Result<bool, String> {
        for stmt in stmts {
            match stmt {
                DslStmt::Assign { name, expr } => {
                    if self.active_loop_vars.contains(name.as_str()) {
                        return Err(format!("cannot reassign loop var `{name}`"));
                    }
                    if param_set.contains(name.as_str()) && matches!(expr, DslExpr::Int(_)) {
                        return Err(format!("cannot overwrite param `{name}` with constant"));
                    }
                    let is_fresh = !self.vars.contains_key(name);
                    if self.optimized && is_fresh {
                        let dst = self.alloc_perm(name)?;
                        self.emit_expr_into(expr, dst)?;
                        *last_assigned = Some(dst);
                    } else {
                        let r_tmp = self.alloc_temp()?;
                        self.emit_expr_into(expr, r_tmp)?;
                        let dst = self.alloc_perm(name)?;
                        self.instrs.push(Instr::Mov { dst, src: r_tmp });
                        self.free_temp(r_tmp)?;
                        *last_assigned = Some(dst);
                    }
                }
                DslStmt::Return(expr) => {
                    let (r_ret, own) = self.emit_expr_val(expr)?;
                    self.instrs.push(Instr::Return { src: r_ret });
                    if own {
                        self.free_temp(r_ret)?;
                    }
                    return Ok(true);
                }
                DslStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let (rc, ownc) = self.emit_expr_val(cond)?;
                    let jz_idx = self.instrs.len();
                    self.instrs.push(Instr::JumpIfZero {
                        cond: rc,
                        target: 0,
                    });
                    if ownc {
                        self.free_temp(rc)?;
                    }
                    let then_ret = self.emit_stmt_list(then_body, param_set, last_assigned)?;
                    if else_body.is_empty() {
                        let end_pos = self.instrs.len();
                        if let Instr::JumpIfZero { target, .. } = &mut self.instrs[jz_idx] {
                            *target = end_pos;
                        }
                    } else {
                        let jmp_end = self.instrs.len();
                        self.instrs.push(Instr::Jump { target: 0 });
                        let else_start = self.instrs.len();
                        if let Instr::JumpIfZero { target, .. } = &mut self.instrs[jz_idx] {
                            *target = else_start;
                        }
                        let else_ret = self.emit_stmt_list(else_body, param_set, last_assigned)?;
                        let end_pos = self.instrs.len();
                        if let Instr::Jump { target } = &mut self.instrs[jmp_end] {
                            *target = end_pos;
                        }
                        if then_ret && else_ret {
                            return Ok(true);
                        }
                    }
                }
                DslStmt::ForRange {
                    var,
                    start,
                    end,
                    inclusive,
                    body,
                } => {
                    if self.loop_depth >= MAX_LOOP_DEPTH {
                        return Err("loop depth exceeded".into());
                    }
                    if var != "_" {
                        if param_set.contains(var.as_str()) {
                            return Err(format!("loop var `{var}` shadows input param"));
                        }
                        if self.active_loop_vars.contains(var.as_str()) {
                            return Err(format!("nested loop var `{var}` shadows outer"));
                        }
                    }
                    let r_idx = self.alloc_temp()?;
                    let r_end = self.alloc_temp()?;
                    self.emit_expr_into(start, r_idx)?;
                    self.emit_expr_into(end, r_end)?;
                    let loop_head = self.instrs.len();
                    let r_cond = self.alloc_temp()?;
                    if *inclusive {
                        self.instrs.push(Instr::CmpGe {
                            dst: r_cond,
                            a: r_end,
                            b: r_idx,
                        });
                    } else {
                        self.instrs.push(Instr::CmpLt {
                            dst: r_cond,
                            a: r_idx,
                            b: r_end,
                        });
                    }
                    let jz_exit = self.instrs.len();
                    self.instrs.push(Instr::JumpIfZero {
                        cond: r_cond,
                        target: 0,
                    });
                    self.free_temp(r_cond)?;
                    let prev = if var != "_" {
                        self.active_loop_vars.insert(var.clone());
                        self.vars.insert(var.clone(), r_idx)
                    } else {
                        None
                    };
                    self.loop_depth += 1;
                    let body_res = self.emit_stmt_list(body, param_set, last_assigned);
                    self.loop_depth -= 1;
                    if var != "_" {
                        self.active_loop_vars.remove(var.as_str());
                        if let Some(p) = prev {
                            self.vars.insert(var.clone(), p);
                        } else {
                            self.vars.remove(var.as_str());
                        }
                    }
                    body_res?;
                    let r_one = self.alloc_temp()?;
                    self.instrs.push(Instr::LoadConst { dst: r_one, val: 1 });
                    self.instrs.push(Instr::Add {
                        dst: r_idx,
                        a: r_idx,
                        b: r_one,
                    });
                    self.free_temp(r_one)?;
                    self.instrs.push(Instr::Jump { target: loop_head });
                    let loop_exit = self.instrs.len();
                    if let Instr::JumpIfZero { target, .. } = &mut self.instrs[jz_exit] {
                        *target = loop_exit;
                    }
                    self.free_temp(r_end)?;
                    self.free_temp(r_idx)?;
                }
            }
        }
        Ok(false)
    }
}

pub fn compile_ast_to_bytecode(
    stmts: &[DslStmt],
    param_names: &[String],
    skill_id: &str,
    lib: &BTreeMap<String, Gen6Subroutine>,
    optimized: bool,
) -> std::result::Result<SkillBytecodeProgram, String> {
    let t0 = Instant::now();
    let mut expanded = Vec::with_capacity(stmts.len());
    for s in stmts {
        expanded.push(s.expand_library_calls(lib)?);
    }
    let param_set: BTreeSet<&str> = param_names.iter().map(String::as_str).collect();
    let mut emitter = AstBytecodeEmitter::new(param_names, optimized)?;
    let mut last_assigned: Option<u8> = None;
    let definitely_returned = emitter.emit_stmt_list(&expanded, &param_set, &mut last_assigned)?;
    if emitter.temp_top != MAX_VM_REGS {
        return Err(format!("temp register leak: {}", emitter.temp_top));
    }
    if !definitely_returned {
        if let Some(r) = last_assigned {
            emitter.instrs.push(Instr::Return { src: r });
        } else {
            return Err("program has no return value".into());
        }
    }
    let schema = SkillParamSchema {
        family_id: skill_id.to_string(),
        params: param_names
            .iter()
            .map(|n| SkillParamSpec {
                name: n.clone(),
                param_type: SkillParamType::Int,
            })
            .collect(),
        preconditions: (0..param_names.len())
            .flat_map(|idx| {
                [
                    Precondition::ParamGe {
                        param: idx,
                        min: -1_000_000_000,
                    },
                    Precondition::ParamLe {
                        param: idx,
                        max: 1_000_000_000,
                    },
                ]
            })
            .collect(),
    };
    let encoded = serde_json::to_vec(&emitter.instrs).unwrap_or_default();
    let bytecode_blake3 = blake3::hash(&encoded).to_hex().to_string();
    let bytecode_sha256 = sha256_bytes(&encoded);
    let src = format_dsl_body(&expanded);
    let trace_digest_sha256 = sha256_bytes(src.as_bytes());
    Ok(SkillBytecodeProgram {
        skill_id: skill_id.to_string(),
        schema,
        instructions: emitter.instrs,
        max_fuel: DEFAULT_VM_MAX_FUEL,
        trace_digest_sha256,
        bytecode_blake3,
        bytecode_sha256,
        compile_time_us: t0.elapsed().as_secs_f64() * 1e6,
        compile_trace_tokens: src.split_whitespace().count(),
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust Egglog E-Graph Engine (`#![forbid(unsafe_code)]`, Zero External Deps)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EId(pub usize);

#[derive(Debug, Clone, Default)]
struct UnionFind {
    parents: Vec<usize>,
}

impl UnionFind {
    fn make_set(&mut self) -> EId {
        let id = self.parents.len();
        self.parents.push(id);
        EId(id)
    }

    fn find(&self, mut id: EId) -> EId {
        while self.parents[id.0] != id.0 {
            id = EId(self.parents[id.0]);
        }
        id
    }

    fn find_mut(&mut self, id: EId) -> EId {
        let root = self.find(id);
        let mut cur = id;
        while self.parents[cur.0] != root.0 {
            let next = EId(self.parents[cur.0]);
            self.parents[cur.0] = root.0;
            cur = next;
        }
        root
    }

    fn union(&mut self, a: EId, b: EId) -> EId {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return ra;
        }
        let (win, lose) = if ra.0 < rb.0 { (ra, rb) } else { (rb, ra) };
        self.parents[lose.0] = win.0;
        win
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ENode {
    pub op: String,
    pub args: Vec<EId>,
}

impl ENode {
    fn leaf(op: &str) -> Self {
        Self {
            op: op.to_string(),
            args: Vec::new(),
        }
    }

    fn app(op: &str, args: Vec<EId>) -> Self {
        Self {
            op: op.to_string(),
            args,
        }
    }

    fn canonicalize(&self, uf: &UnionFind) -> Self {
        Self {
            op: self.op.clone(),
            args: self.args.iter().map(|&c| uf.find(c)).collect(),
        }
    }
}

/// Datalog-style monotone analysis lattice carried on every e-class.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EClassFacts {
    pub const_val: Option<i64>,
    pub nonneg: bool,
    pub positive: bool,
    pub nonzero: bool,
    pub divisible_by_100: bool,
    pub origin_skills: BTreeSet<usize>,
}

impl EClassFacts {
    fn merge_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        if self.const_val.is_none() && other.const_val.is_some() {
            self.const_val = other.const_val;
            changed = true;
        }
        if !self.nonneg && other.nonneg {
            self.nonneg = true;
            changed = true;
        }
        if !self.positive && other.positive {
            self.positive = true;
            changed = true;
        }
        if !self.nonzero && other.nonzero {
            self.nonzero = true;
            changed = true;
        }
        if !self.divisible_by_100 && other.divisible_by_100 {
            self.divisible_by_100 = true;
            changed = true;
        }
        let before = self.origin_skills.len();
        self.origin_skills.extend(other.origin_skills.iter().copied());
        if self.origin_skills.len() > before {
            changed = true;
        }
        changed
    }
}

#[derive(Debug, Clone)]
struct EClass {
    nodes: BTreeSet<ENode>,
    parents: Vec<(ENode, EId)>,
    facts: EClassFacts,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EPat {
    Var(String),
    Const(i64),
    App(String, Vec<EPat>),
}

impl EPat {
    fn var(s: &str) -> Self {
        Self::Var(s.to_string())
    }
    fn int(v: i64) -> Self {
        Self::Const(v)
    }
    fn app(op: &str, args: Vec<EPat>) -> Self {
        Self::App(op.to_string(), args)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleGuard {
    Always,
    NonNeg(&'static str),
    NonZero(&'static str),
    BothConst(&'static str, &'static str),
    DivisibleBy100Prod(&'static str, &'static str),
}

#[derive(Debug, Clone)]
pub struct EgglogRule {
    pub name: &'static str,
    pub lhs: EPat,
    pub rhs: EPat,
    pub guard: RuleGuard,
    pub sound: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgglogSatStats {
    pub iterations: usize,
    pub saturated_cleanly: bool,
    pub rules_fired: usize,
    pub unions_performed: usize,
    pub const_folds: usize,
    pub eclasses: usize,
    pub enodes: usize,
}

#[derive(Debug, Clone, Default)]
pub struct EgglogEGraph {
    uf: UnionFind,
    hashcons: BTreeMap<ENode, EId>,
    classes: BTreeMap<EId, EClass>,
    worklist: Vec<EId>,
}

fn int_op_name(v: i64) -> String {
    format!("int:{v}")
}

pub(crate) fn parse_int_op(op: &str) -> Option<i64> {
    op.strip_prefix("int:").and_then(|s| s.parse::<i64>().ok())
}

fn var_op_name(name: &str) -> String {
    format!("var:{name}")
}

pub(crate) fn parse_var_op(op: &str) -> Option<&str> {
    op.strip_prefix("var:")
}

impl EgglogEGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn find(&self, id: EId) -> EId {
        self.uf.find(id)
    }

    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    pub fn node_count(&self) -> usize {
        self.classes.values().map(|c| c.nodes.len()).sum()
    }

    pub fn add_node(&mut self, node: ENode) -> EId {
        let canon = node.canonicalize(&self.uf);
        if let Some(&existing) = self.hashcons.get(&canon) {
            return self.uf.find(existing);
        }
        let id = self.uf.make_set();
        for &child in &canon.args {
            if let Some(cls) = self.classes.get_mut(&child) {
                cls.parents.push((canon.clone(), id));
            }
        }
        let facts = self.infer_node_facts(&canon);
        let mut nodes = BTreeSet::new();
        nodes.insert(canon.clone());
        self.classes.insert(
            id,
            EClass {
                nodes,
                parents: Vec::new(),
                facts,
            },
        );
        self.hashcons.insert(canon, id);
        id
    }

    fn infer_node_facts(&self, node: &ENode) -> EClassFacts {
        let mut f = EClassFacts::default();
        if let Some(v) = parse_int_op(&node.op) {
            f.const_val = Some(v);
            f.nonneg = v >= 0;
            f.positive = v > 0;
            f.nonzero = v != 0;
            f.divisible_by_100 = v % 100 == 0;
            return f;
        }
        let child_facts = |idx: usize| -> Option<&EClassFacts> {
            node.args
                .get(idx)
                .and_then(|&cid| self.classes.get(&self.uf.find(cid)))
                .map(|c| &c.facts)
        };
        match node.op.as_str() {
            "max" if node.args.len() == 2 => {
                if let (Some(a), Some(b)) = (child_facts(0), child_facts(1)) {
                    if a.nonneg || b.nonneg {
                        f.nonneg = true;
                    }
                    if a.positive || b.positive {
                        f.positive = true;
                        f.nonzero = true;
                    }
                }
            }
            "abs" if node.args.len() == 1 => {
                f.nonneg = true;
                if let Some(a) = child_facts(0)
                    && a.nonzero
                {
                    f.positive = true;
                    f.nonzero = true;
                }
            }
            "add" if node.args.len() == 2 => {
                if let (Some(a), Some(b)) = (child_facts(0), child_facts(1)) {
                    if a.nonneg && b.nonneg {
                        f.nonneg = true;
                    }
                    if (a.positive && b.nonneg) || (a.nonneg && b.positive) {
                        f.positive = true;
                        f.nonzero = true;
                    }
                    if a.divisible_by_100 && b.divisible_by_100 {
                        f.divisible_by_100 = true;
                    }
                }
            }
            "mul" if node.args.len() == 2 => {
                if let (Some(a), Some(b)) = (child_facts(0), child_facts(1)) {
                    if a.nonneg && b.nonneg {
                        f.nonneg = true;
                    }
                    if a.positive && b.positive {
                        f.positive = true;
                        f.nonzero = true;
                    }
                    if a.divisible_by_100 || b.divisible_by_100 {
                        f.divisible_by_100 = true;
                    }
                }
            }
            "clamp" if node.args.len() == 3 => {
                if let Some(lo) = child_facts(1) {
                    if lo.nonneg {
                        f.nonneg = true;
                    }
                    if lo.positive {
                        f.positive = true;
                        f.nonzero = true;
                    }
                }
            }
            _ => {}
        }
        f
    }

    pub fn add_dsl_expr(&mut self, expr: &DslExpr, origin_skill: Option<usize>) -> EId {
        let id = match expr {
            DslExpr::Int(v) => self.add_node(ENode::leaf(&int_op_name(*v))),
            DslExpr::Var(s) => self.add_node(ENode::leaf(&var_op_name(s))),
            DslExpr::Neg(a) => {
                let ia = self.add_dsl_expr(a, origin_skill);
                self.add_node(ENode::app("neg", vec![ia]))
            }
            DslExpr::Not(a) => {
                let ia = self.add_dsl_expr(a, origin_skill);
                self.add_node(ENode::app("not", vec![ia]))
            }
            DslExpr::Bin(op, a, b) => {
                let ia = self.add_dsl_expr(a, origin_skill);
                let ib = self.add_dsl_expr(b, origin_skill);
                self.add_node(ENode::app(op.op_tag(), vec![ia, ib]))
            }
            DslExpr::LogicalAnd(a, b) => {
                let ia = self.add_dsl_expr(a, origin_skill);
                let ib = self.add_dsl_expr(b, origin_skill);
                self.add_node(ENode::app("and", vec![ia, ib]))
            }
            DslExpr::LogicalOr(a, b) => {
                let ia = self.add_dsl_expr(a, origin_skill);
                let ib = self.add_dsl_expr(b, origin_skill);
                self.add_node(ENode::app("or", vec![ia, ib]))
            }
            DslExpr::Call(name, args) => {
                let lname = name.to_ascii_lowercase();
                if (lname == "min" || lname == "max") && args.len() > 2 {
                    let mut acc = self.add_dsl_expr(&args[0], origin_skill);
                    for arg in &args[1..] {
                        let ia = self.add_dsl_expr(arg, origin_skill);
                        acc = self.add_node(ENode::app(&lname, vec![acc, ia]));
                    }
                    acc
                } else {
                    let ids: Vec<EId> = args
                        .iter()
                        .map(|a| self.add_dsl_expr(a, origin_skill))
                        .collect();
                    self.add_node(ENode::app(&lname, ids))
                }
            }
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => {
                let ic = self.add_dsl_expr(cond, origin_skill);
                let it = self.add_dsl_expr(then_br, origin_skill);
                let ie = self.add_dsl_expr(else_br, origin_skill);
                self.add_node(ENode::app("if", vec![ic, it, ie]))
            }
        };
        if let Some(sk) = origin_skill {
            let r = self.uf.find_mut(id);
            if let Some(cls) = self.classes.get_mut(&r) {
                cls.facts.origin_skills.insert(sk);
            }
        }
        id
    }

    pub fn union(&mut self, a: EId, b: EId) -> bool {
        let ra = self.uf.find_mut(a);
        let rb = self.uf.find_mut(b);
        if ra == rb {
            return false;
        }
        let win = self.uf.union(ra, rb);
        let lose = if win == ra { rb } else { ra };
        if let Some(lose_cls) = self.classes.remove(&lose)
            && let Some(win_cls) = self.classes.get_mut(&win)
        {
            win_cls.nodes.extend(lose_cls.nodes);
            win_cls.parents.extend(lose_cls.parents);
            win_cls.facts.merge_from(&lose_cls.facts);
        }
        self.worklist.push(win);
        true
    }

    pub fn rebuild(&mut self) {
        while !self.worklist.is_empty() {
            let mut todo = BTreeSet::new();
            while let Some(id) = self.worklist.pop() {
                todo.insert(self.uf.find_mut(id));
            }
            for id in todo {
                self.repair(id);
            }
        }
        self.propagate_datalog_facts();
    }

    fn repair(&mut self, id: EId) {
        let root = self.uf.find_mut(id);
        let parents = match self.classes.get_mut(&root) {
            Some(cls) => std::mem::take(&mut cls.parents),
            None => return,
        };
        let mut new_parents: BTreeMap<ENode, EId> = BTreeMap::new();
        for (p_node, p_class) in parents {
            self.hashcons.remove(&p_node);
            let canon_p = p_node.canonicalize(&self.uf);
            let canon_cls = self.uf.find_mut(p_class);
            if let Some(&other_cls) = self.hashcons.get(&canon_p) {
                let other_root = self.uf.find_mut(other_cls);
                if other_root != canon_cls {
                    self.union(other_root, canon_cls);
                }
            }
            let merged_cls = self.uf.find_mut(canon_cls);
            self.hashcons.insert(canon_p.clone(), merged_cls);
            if let Some(&prev_cls) = new_parents.get(&canon_p)
                && self.uf.find(prev_cls) != merged_cls
            {
                self.union(prev_cls, merged_cls);
            }
            let final_cls = self.uf.find_mut(merged_cls);
            new_parents.insert(canon_p, final_cls);
        }
        let final_root = self.uf.find_mut(root);
        if let Some(cls) = self.classes.get_mut(&final_root) {
            let old_nodes = std::mem::take(&mut cls.nodes);
            for n in old_nodes {
                let cn = n.canonicalize(&self.uf);
                self.hashcons.insert(cn.clone(), final_root);
                cls.nodes.insert(cn);
            }
            cls.parents = new_parents.into_iter().collect();
        }
    }

    fn propagate_datalog_facts(&mut self) {
        for _ in 0..8 {
            let mut changed = false;
            let cids: Vec<EId> = self.classes.keys().copied().collect();
            for cid in cids {
                let nodes: Vec<ENode> = match self.classes.get(&cid) {
                    Some(c) => c.nodes.iter().cloned().collect(),
                    None => continue,
                };
                let mut joined = EClassFacts::default();
                for n in &nodes {
                    let nf = self.infer_node_facts(n);
                    joined.merge_from(&nf);
                }
                if let Some(cls) = self.classes.get_mut(&cid)
                    && cls.facts.merge_from(&joined)
                {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn ematch(&self, pat: &EPat) -> Vec<(EId, BTreeMap<String, EId>)> {
        let mut results = Vec::new();
        for &cid in self.classes.keys() {
            let mut substs = vec![BTreeMap::new()];
            self.match_in_class(pat, cid, &mut substs);
            for s in substs {
                results.push((cid, s));
            }
        }
        results
    }

    fn match_in_class(&self, pat: &EPat, cid: EId, substs: &mut Vec<BTreeMap<String, EId>>) {
        let root = self.uf.find(cid);
        match pat {
            EPat::Var(v) => {
                let mut next = Vec::new();
                for mut s in substs.drain(..) {
                    if let Some(&existing) = s.get(v) {
                        if self.uf.find(existing) == root {
                            next.push(s);
                        }
                    } else {
                        s.insert(v.clone(), root);
                        next.push(s);
                    }
                }
                *substs = next;
            }
            EPat::Const(val) => {
                let Some(cls) = self.classes.get(&root) else {
                    substs.clear();
                    return;
                };
                let target = int_op_name(*val);
                let matched = cls.facts.const_val == Some(*val)
                    || cls.nodes.iter().any(|n| n.op == target && n.args.is_empty());
                if !matched {
                    substs.clear();
                }
            }
            EPat::App(op, arg_pats) => {
                let Some(cls) = self.classes.get(&root) else {
                    substs.clear();
                    return;
                };
                let mut out = Vec::new();
                for node in &cls.nodes {
                    if node.op != *op || node.args.len() != arg_pats.len() {
                        continue;
                    }
                    let mut branch = substs.clone();
                    for (sub_pat, &arg_id) in arg_pats.iter().zip(node.args.iter()) {
                        self.match_in_class(sub_pat, arg_id, &mut branch);
                        if branch.is_empty() {
                            break;
                        }
                    }
                    out.extend(branch);
                }
                *substs = out;
            }
        }
    }

    fn check_guard(&self, guard: RuleGuard, subst: &BTreeMap<String, EId>) -> bool {
        let facts_of = |var: &str| -> Option<&EClassFacts> {
            subst
                .get(var)
                .and_then(|&id| self.classes.get(&self.uf.find(id)))
                .map(|c| &c.facts)
        };
        match guard {
            RuleGuard::Always => true,
            RuleGuard::NonNeg(v) => facts_of(v).is_some_and(|f| f.nonneg),
            RuleGuard::NonZero(v) => facts_of(v).is_some_and(|f| f.nonzero),
            RuleGuard::BothConst(a, b) => {
                facts_of(a).is_some_and(|f| f.const_val.is_some())
                    && facts_of(b).is_some_and(|f| f.const_val.is_some())
            }
            RuleGuard::DivisibleBy100Prod(a, b) => {
                match (
                    facts_of(a).and_then(|f| f.const_val),
                    facts_of(b).and_then(|f| f.const_val),
                ) {
                    (Some(va), Some(vb)) => va.checked_mul(vb).is_some_and(|p| p % 100 == 0),
                    _ => {
                        facts_of(a).is_some_and(|f| f.divisible_by_100)
                            || facts_of(b).is_some_and(|f| f.divisible_by_100)
                    }
                }
            }
        }
    }

    fn instantiate(&mut self, pat: &EPat, subst: &BTreeMap<String, EId>) -> Option<EId> {
        match pat {
            EPat::Var(v) => subst.get(v).map(|&id| self.uf.find(id)),
            EPat::Const(val) => Some(self.add_node(ENode::leaf(&int_op_name(*val)))),
            EPat::App(op, args) => {
                let mut child_ids = Vec::with_capacity(args.len());
                for a in args {
                    child_ids.push(self.instantiate(a, subst)?);
                }
                Some(self.add_node(ENode::app(op, child_ids)))
            }
        }
    }

    fn run_const_folding(&mut self) -> usize {
        let mut folded: Vec<(EId, i64)> = Vec::new();
        for (&cid, cls) in &self.classes {
            if cls.facts.const_val.is_some() {
                continue;
            }
            for node in &cls.nodes {
                let cval = |idx: usize| -> Option<i64> {
                    node.args
                        .get(idx)
                        .and_then(|&id| self.classes.get(&self.uf.find(id)))
                        .and_then(|c| c.facts.const_val)
                };
                let val = match node.op.as_str() {
                    "neg" if node.args.len() == 1 => cval(0).and_then(i64::checked_neg),
                    "abs" if node.args.len() == 1 => cval(0).and_then(i64::checked_abs),
                    "add" if node.args.len() == 2 => {
                        cval(0).and_then(|a| cval(1).and_then(|b| a.checked_add(b)))
                    }
                    "sub" if node.args.len() == 2 => {
                        cval(0).and_then(|a| cval(1).and_then(|b| a.checked_sub(b)))
                    }
                    "mul" if node.args.len() == 2 => {
                        cval(0).and_then(|a| cval(1).and_then(|b| a.checked_mul(b)))
                    }
                    "div" if node.args.len() == 2 => cval(0).and_then(|a| {
                        cval(1).and_then(|b| if b != 0 { a.checked_div(b) } else { None })
                    }),
                    "mod" if node.args.len() == 2 => cval(0).and_then(|a| {
                        cval(1).and_then(|b| if b != 0 { a.checked_rem(b) } else { None })
                    }),
                    "min" if node.args.len() == 2 => cval(0).and_then(|a| cval(1).map(|b| a.min(b))),
                    "max" if node.args.len() == 2 => cval(0).and_then(|a| cval(1).map(|b| a.max(b))),
                    "clamp" if node.args.len() == 3 => cval(0).and_then(|x| {
                        cval(1).and_then(|lo| cval(2).map(|hi| x.max(lo).min(hi)))
                    }),
                    _ => None,
                };
                if let Some(v) = val {
                    folded.push((cid, v));
                    break;
                }
            }
        }
        let mut count = 0usize;
        for (cid, v) in folded {
            let lit = self.add_node(ENode::leaf(&int_op_name(v)));
            if self.union(cid, lit) {
                count += 1;
            }
        }
        count
    }

    pub fn saturate(
        &mut self,
        rules: &[EgglogRule],
        max_iters: usize,
        max_nodes: usize,
    ) -> EgglogSatStats {
        let mut iterations = 0usize;
        let mut rules_fired = 0usize;
        let mut unions_performed = 0usize;
        let mut const_folds = 0usize;
        let mut saturated_cleanly = false;

        for _ in 0..max_iters {
            iterations += 1;
            let cf = self.run_const_folding();
            const_folds += cf;
            unions_performed += cf;

            let mut planned: Vec<(EId, EPat, BTreeMap<String, EId>, &'static str)> = Vec::new();
            for rule in rules {
                for (cid, subst) in self.ematch(&rule.lhs) {
                    if self.check_guard(rule.guard, &subst) {
                        planned.push((cid, rule.rhs.clone(), subst, rule.name));
                    }
                }
            }

            let mut changed = cf > 0;
            let mut fired_names = BTreeSet::new();
            for (lhs_id, rhs_pat, subst, rname) in planned {
                if self.node_count() >= max_nodes {
                    break;
                }
                let before_nodes = self.node_count();
                if let Some(rhs_id) = self.instantiate(&rhs_pat, &subst) {
                    if self.node_count() > before_nodes {
                        changed = true;
                    }
                    if self.union(lhs_id, rhs_id) {
                        unions_performed += 1;
                        changed = true;
                        fired_names.insert(rname);
                    }
                }
            }
            rules_fired += fired_names.len();
            self.rebuild();
            if !changed {
                saturated_cleanly = true;
                break;
            }
            if self.node_count() >= max_nodes {
                break;
            }
        }

        EgglogSatStats {
            iterations,
            saturated_cleanly,
            rules_fired,
            unions_performed,
            const_folds,
            eclasses: self.class_count(),
            enodes: self.node_count(),
        }
    }

    /// Bottom-up fixpoint minimal-cost AST extraction under custom per-operator costs.
    pub fn extract_best_with_costs(
        &self,
        root: EId,
        op_cost_fn: &dyn Fn(&ENode) -> u64,
    ) -> Option<(u64, DslExpr)> {
        let mut best: BTreeMap<EId, (u64, ENode)> = BTreeMap::new();
        for _ in 0..128 {
            let mut changed = false;
            for (&cid, cls) in &self.classes {
                for node in &cls.nodes {
                    let mut total = op_cost_fn(node);
                    let mut ready = true;
                    for &child in &node.args {
                        let croot = self.uf.find(child);
                        if let Some(&(ccost, _)) = best.get(&croot) {
                            total = total.saturating_add(ccost);
                        } else {
                            ready = false;
                            break;
                        }
                    }
                    if !ready {
                        continue;
                    }
                    let replace = match best.get(&cid) {
                        None => true,
                        Some((cur_cost, cur_node)) => {
                            total < *cur_cost || (total == *cur_cost && node < cur_node)
                        }
                    };
                    if replace {
                        best.insert(cid, (total, node.clone()));
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let target = self.uf.find(root);
        let (cost, _) = best.get(&target)?;
        let expr = self.reconstruct_expr(target, &best, 0)?;
        Some((*cost, expr))
    }

    fn reconstruct_expr(
        &self,
        cid: EId,
        best: &BTreeMap<EId, (u64, ENode)>,
        depth: usize,
    ) -> Option<DslExpr> {
        if depth > 48 {
            return None;
        }
        let root = self.uf.find(cid);
        let (_, node) = best.get(&root)?;
        if let Some(v) = parse_int_op(&node.op) {
            return Some(DslExpr::Int(v));
        }
        if let Some(v) = parse_var_op(&node.op) {
            return Some(DslExpr::Var(v.to_string()));
        }
        let mut children = Vec::with_capacity(node.args.len());
        for &c in &node.args {
            children.push(self.reconstruct_expr(c, best, depth + 1)?);
        }
        match node.op.as_str() {
            "neg" if children.len() == 1 => Some(DslExpr::Neg(Box::new(children.pop()?))),
            "not" if children.len() == 1 => Some(DslExpr::Not(Box::new(children.pop()?))),
            "and" if children.len() == 2 => {
                let b = children.pop()?;
                let a = children.pop()?;
                Some(DslExpr::LogicalAnd(Box::new(a), Box::new(b)))
            }
            "or" if children.len() == 2 => {
                let b = children.pop()?;
                let a = children.pop()?;
                Some(DslExpr::LogicalOr(Box::new(a), Box::new(b)))
            }
            "if" if children.len() == 3 => {
                let e = children.pop()?;
                let t = children.pop()?;
                let c = children.pop()?;
                Some(DslExpr::Cond {
                    cond: Box::new(c),
                    then_br: Box::new(t),
                    else_br: Box::new(e),
                })
            }
            op => {
                if let Some(bop) = BinOp::from_tag(op)
                    && children.len() == 2
                {
                    let b = children.pop()?;
                    let a = children.pop()?;
                    return Some(DslExpr::Bin(bop, Box::new(a), Box::new(b)));
                }
                Some(DslExpr::Call(op.to_string(), children))
            }
        }
    }
}

/// Canonical VM bytecode cost model: strongly prefers branchless `min`/`max`/`clamp` over `if`,
/// prefers factored expressions (fewer `mul`/`div`), and prefers strength-reduced ops.
pub(crate) fn bytecode_cost_model(node: &ENode) -> u64 {
    if parse_int_op(&node.op).is_some() || parse_var_op(&node.op).is_some() {
        return 1;
    }
    match node.op.as_str() {
        "add" | "sub" => 3,
        "mul" => 4,
        "div" | "mod" => 6,
        "min" | "max" => 3,
        "clamp" => 4,
        "abs" => 4,
        "neg" | "not" => 3,
        "lt" | "le" | "gt" | "ge" | "eq" | "neq" => 4,
        "if" => 18, // branching costs cmp + JumpIfZero + Jump + 2 branch blocks!
        _ => 5,
    }
}

/// Sound Egglog rewrite ruleset with explicit Datalog lattice guards.
pub fn sound_egglog_rules(include_expansion_rules: bool) -> Vec<EgglogRule> {
    let v = EPat::var;
    let c = EPat::int;
    let a = EPat::app;

    let mut rules = vec![
        // Algebraic identities & annihilators
        EgglogRule {
            name: "add-zero-r",
            lhs: a("add", vec![v("x"), c(0)]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "add-zero-l",
            lhs: a("add", vec![c(0), v("x")]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "sub-zero",
            lhs: a("sub", vec![v("x"), c(0)]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "sub-self",
            lhs: a("sub", vec![v("x"), v("x")]),
            rhs: c(0),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "mul-one-r",
            lhs: a("mul", vec![v("x"), c(1)]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "mul-one-l",
            lhs: a("mul", vec![c(1), v("x")]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "mul-zero-r",
            lhs: a("mul", vec![v("x"), c(0)]),
            rhs: c(0),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "mul-zero-l",
            lhs: a("mul", vec![c(0), v("x")]),
            rhs: c(0),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "div-one",
            lhs: a("div", vec![v("x"), c(1)]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "div-zero-num-guarded",
            lhs: a("div", vec![c(0), v("x")]),
            rhs: c(0),
            guard: RuleGuard::NonZero("x"),
            sound: true,
        },
        EgglogRule {
            name: "add-sub-cancel",
            lhs: a("sub", vec![a("add", vec![v("x"), v("y")]), v("y")]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "sub-add-cancel",
            lhs: a("add", vec![a("sub", vec![v("x"), v("y")]), v("y")]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        // Ceiling-division associativity bridge: (a + b) - 1 <-> a + (b - 1)
        EgglogRule {
            name: "ceil-assoc-l2r",
            lhs: a("sub", vec![a("add", vec![v("a"), v("b")]), c(1)]),
            rhs: a("add", vec![v("a"), a("sub", vec![v("b"), c(1)])]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "ceil-assoc-r2l",
            lhs: a("add", vec![v("a"), a("sub", vec![v("b"), c(1)])]),
            rhs: a("sub", vec![a("add", vec![v("a"), v("b")]), c(1)]),
            guard: RuleGuard::Always,
            sound: true,
        },
        // Commutativity
        EgglogRule {
            name: "add-comm",
            lhs: a("add", vec![v("x"), v("y")]),
            rhs: a("add", vec![v("y"), v("x")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "mul-comm",
            lhs: a("mul", vec![v("x"), v("y")]),
            rhs: a("mul", vec![v("y"), v("x")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "min-comm",
            lhs: a("min", vec![v("x"), v("y")]),
            rhs: a("min", vec![v("y"), v("x")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "max-comm",
            lhs: a("max", vec![v("x"), v("y")]),
            rhs: a("max", vec![v("y"), v("x")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        // Factoring & Strength Reduction
        EgglogRule {
            name: "factor-add-r",
            lhs: a(
                "add",
                vec![a("mul", vec![v("a"), v("c")]), a("mul", vec![v("b"), v("c")])],
            ),
            rhs: a("mul", vec![a("add", vec![v("a"), v("b")]), v("c")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "factor-sub-r",
            lhs: a(
                "sub",
                vec![a("mul", vec![v("a"), v("c")]), a("mul", vec![v("b"), v("c")])],
            ),
            rhs: a("mul", vec![a("sub", vec![v("a"), v("b")]), v("c")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "mul-two-strength-reduce",
            lhs: a("mul", vec![v("x"), c(2)]),
            rhs: a("add", vec![v("x"), v("x")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "mul-assoc-const",
            lhs: a("mul", vec![a("mul", vec![v("x"), v("a")]), v("b")]),
            rhs: a("mul", vec![v("x"), a("mul", vec![v("a"), v("b")])]),
            guard: RuleGuard::BothConst("a", "b"),
            sound: true,
        },
        EgglogRule {
            name: "add-assoc-const",
            lhs: a("add", vec![a("add", vec![v("x"), v("a")]), v("b")]),
            rhs: a("add", vec![v("x"), a("add", vec![v("a"), v("b")])]),
            guard: RuleGuard::BothConst("a", "b"),
            sound: true,
        },
        // Redundant-branch elimination & branchless min/max/clamp canonicalization
        EgglogRule {
            name: "if-same",
            lhs: a("if", vec![v("c"), v("x"), v("x")]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-true",
            lhs: a("if", vec![c(1), v("t"), v("e")]),
            rhs: v("t"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-false",
            lhs: a("if", vec![c(0), v("t"), v("e")]),
            rhs: v("e"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-gt-zero-to-max",
            lhs: a("if", vec![a("gt", vec![v("x"), c(0)]), v("x"), c(0)]),
            rhs: a("max", vec![c(0), v("x")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-ge-zero-to-max",
            lhs: a("if", vec![a("ge", vec![v("x"), c(0)]), v("x"), c(0)]),
            rhs: a("max", vec![c(0), v("x")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-lt-zero-to-max",
            lhs: a("if", vec![a("lt", vec![v("x"), c(0)]), c(0), v("x")]),
            rhs: a("max", vec![c(0), v("x")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-le-zero-to-max",
            lhs: a("if", vec![a("le", vec![v("x"), c(0)]), c(0), v("x")]),
            rhs: a("max", vec![c(0), v("x")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-gt-sub-to-max",
            lhs: a(
                "if",
                vec![a("gt", vec![v("a"), v("b")]), a("sub", vec![v("a"), v("b")]), c(0)],
            ),
            rhs: a("max", vec![c(0), a("sub", vec![v("a"), v("b")])]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-ge-sub-to-max",
            lhs: a(
                "if",
                vec![a("ge", vec![v("a"), v("b")]), a("sub", vec![v("a"), v("b")]), c(0)],
            ),
            rhs: a("max", vec![c(0), a("sub", vec![v("a"), v("b")])]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-le-sub-to-max",
            lhs: a(
                "if",
                vec![a("le", vec![v("a"), v("b")]), c(0), a("sub", vec![v("a"), v("b")])],
            ),
            rhs: a("max", vec![c(0), a("sub", vec![v("a"), v("b")])]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-lt-sub-to-max",
            lhs: a(
                "if",
                vec![a("lt", vec![v("a"), v("b")]), c(0), a("sub", vec![v("a"), v("b")])],
            ),
            rhs: a("max", vec![c(0), a("sub", vec![v("a"), v("b")])]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-lt-to-min",
            lhs: a("if", vec![a("lt", vec![v("a"), v("b")]), v("a"), v("b")]),
            rhs: a("min", vec![v("a"), v("b")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-le-to-min",
            lhs: a("if", vec![a("le", vec![v("a"), v("b")]), v("a"), v("b")]),
            rhs: a("min", vec![v("a"), v("b")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-gt-to-min",
            lhs: a("if", vec![a("gt", vec![v("a"), v("b")]), v("b"), v("a")]),
            rhs: a("min", vec![v("a"), v("b")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-ge-to-min",
            lhs: a("if", vec![a("ge", vec![v("a"), v("b")]), v("b"), v("a")]),
            rhs: a("min", vec![v("a"), v("b")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-gt-to-max",
            lhs: a("if", vec![a("gt", vec![v("a"), v("b")]), v("a"), v("b")]),
            rhs: a("max", vec![v("a"), v("b")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-ge-to-max",
            lhs: a("if", vec![a("ge", vec![v("a"), v("b")]), v("a"), v("b")]),
            rhs: a("max", vec![v("a"), v("b")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-lt-to-max",
            lhs: a("if", vec![a("lt", vec![v("a"), v("b")]), v("b"), v("a")]),
            rhs: a("max", vec![v("a"), v("b")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "if-le-to-max",
            lhs: a("if", vec![a("le", vec![v("a"), v("b")]), v("b"), v("a")]),
            rhs: a("max", vec![v("a"), v("b")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "min-idem",
            lhs: a("min", vec![v("x"), v("x")]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "max-idem",
            lhs: a("max", vec![v("x"), v("x")]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "max-zero-nonneg-guarded",
            lhs: a("max", vec![c(0), v("x")]),
            rhs: v("x"),
            guard: RuleGuard::NonNeg("x"),
            sound: true,
        },
        EgglogRule {
            name: "abs-nonneg-guarded",
            lhs: a("abs", vec![v("x")]),
            rhs: v("x"),
            guard: RuleGuard::NonNeg("x"),
            sound: true,
        },
        EgglogRule {
            name: "clamp-fold",
            lhs: a("min", vec![a("max", vec![v("x"), v("lo")]), v("hi")]),
            rhs: a("clamp", vec![v("x"), v("lo"), v("hi")]),
            guard: RuleGuard::Always,
            sound: true,
        },
        EgglogRule {
            name: "sub-pct-exact-guarded",
            lhs: a(
                "sub",
                vec![v("x"), a("div", vec![a("mul", vec![v("x"), v("p")]), c(100)])],
            ),
            rhs: a(
                "div",
                vec![a("mul", vec![v("x"), a("sub", vec![c(100), v("p")])]), c(100)],
            ),
            guard: RuleGuard::DivisibleBy100Prod("x", "p"),
            sound: true,
        },
    ];

    if include_expansion_rules {
        rules.extend([
            EgglogRule {
                name: "clamp-expand",
                lhs: a("clamp", vec![v("x"), v("lo"), v("hi")]),
                rhs: a("min", vec![a("max", vec![v("x"), v("lo")]), v("hi")]),
                guard: RuleGuard::Always,
                sound: true,
            },
            EgglogRule {
                name: "distribute-add-r",
                lhs: a("mul", vec![a("add", vec![v("a"), v("b")]), v("c")]),
                rhs: a(
                    "add",
                    vec![a("mul", vec![v("a"), v("c")]), a("mul", vec![v("b"), v("c")])],
                ),
                guard: RuleGuard::Always,
                sound: true,
            },
            EgglogRule {
                name: "max-to-if-ge",
                lhs: a("max", vec![v("a"), v("b")]),
                rhs: a("if", vec![a("ge", vec![v("a"), v("b")]), v("a"), v("b")]),
                guard: RuleGuard::Always,
                sound: true,
            },
            EgglogRule {
                name: "min-to-if-le",
                lhs: a("min", vec![v("a"), v("b")]),
                rhs: a("if", vec![a("le", vec![v("a"), v("b")]), v("a"), v("b")]),
                guard: RuleGuard::Always,
                sound: true,
            },
        ]);
    }
    rules
}

/// Ablation ruleset with Datalog soundness/divisibility/nonneg guards REMOVED!
/// Demonstrates real silent integer-truncation & negative-value semantic corruption when
/// Egglog guard discipline is disabled (`arm_e2_unverified_rewrite_ablation`).
pub fn unguarded_ablation_rules() -> Vec<EgglogRule> {
    let v = EPat::var;
    let c = EPat::int;
    let a = EPat::app;
    let mut rules = sound_egglog_rules(false);
    rules.extend([
        // UNSOUND: drops divisibility-by-100 guard on integer subtraction of percentage
        EgglogRule {
            name: "UNSAFE-sub-pct-unguarded",
            lhs: a(
                "sub",
                vec![v("x"), a("div", vec![a("mul", vec![v("x"), v("p")]), c(100)])],
            ),
            rhs: a(
                "div",
                vec![a("mul", vec![v("x"), a("sub", vec![c(100), v("p")])]), c(100)],
            ),
            guard: RuleGuard::Always,
            sound: false,
        },
        // UNSOUND: drops nonneg guard on max(0, x) -> x (corrupts whenever x < 0!)
        EgglogRule {
            name: "UNSAFE-drop-max-zero-unguarded",
            lhs: a("max", vec![c(0), v("x")]),
            rhs: v("x"),
            guard: RuleGuard::Always,
            sound: false,
        },
        // UNSOUND: distributes integer division over addition without remainder check
        EgglogRule {
            name: "UNSAFE-div-distrib-add-unguarded",
            lhs: a("div", vec![a("add", vec![v("a"), v("b")]), v("d")]),
            rhs: a("add", vec![a("div", vec![v("a"), v("d")]), a("div", vec![v("b"), v("d")])]),
            guard: RuleGuard::Always,
            sound: false,
        },
    ]);
    rules
}

/// Optimize a single `DslExpr` using the Egglog E-Graph engine.
pub fn egglog_optimize_expr(
    expr: &DslExpr,
    sound_guards: bool,
) -> (DslExpr, EgglogSatStats) {
    let mut eg = EgglogEGraph::new();
    let root = eg.add_dsl_expr(expr, None);
    let rules = if sound_guards {
        sound_egglog_rules(false)
    } else {
        unguarded_ablation_rules()
    };
    let stats = eg.saturate(&rules, 6, 2048);
    let best = eg
        .extract_best_with_costs(root, &bytecode_cost_model)
        .map(|(_, e)| e)
        .unwrap_or_else(|| expr.clone());
    (best, stats)
}

/// Optimize a full DSL program (`Vec<DslStmt>`):
/// - Straight-line programs (including `if/else` assignments) are lowered into a unified expression
///   DAG, saturated in Egglog, extracted at minimal VM cost, and emitted cleanly.
/// - Loop programs optimize every loop bound and loop body expression in Egglog while preserving
///   loop structure.
pub fn egglog_optimize_program(
    stmts: &[DslStmt],
    param_names: &[String],
    sound_guards: bool,
) -> (Vec<DslStmt>, EgglogSatStats) {
    if let Some(expr) = lower_straight_line_to_expr(stmts, param_names) {
        let (opt_expr, stats) = egglog_optimize_expr(&expr, sound_guards);
        let out_stmts = emit_cse_statements(&opt_expr);
        return (out_stmts, stats);
    }

    let mut total_stats = EgglogSatStats {
        iterations: 0,
        saturated_cleanly: true,
        rules_fired: 0,
        unions_performed: 0,
        const_folds: 0,
        eclasses: 0,
        enodes: 0,
    };
    let opt_stmts = optimize_stmt_list_rec(stmts, sound_guards, &mut total_stats);
    (opt_stmts, total_stats)
}

fn optimize_stmt_list_rec(
    stmts: &[DslStmt],
    sound_guards: bool,
    acc: &mut EgglogSatStats,
) -> Vec<DslStmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            DslStmt::Assign { name, expr } => {
                let (e, st) = egglog_optimize_expr(expr, sound_guards);
                merge_stats(acc, &st);
                out.push(DslStmt::Assign {
                    name: name.clone(),
                    expr: e,
                });
            }
            DslStmt::Return(expr) => {
                let (e, st) = egglog_optimize_expr(expr, sound_guards);
                merge_stats(acc, &st);
                out.push(DslStmt::Return(e));
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let (c, st) = egglog_optimize_expr(cond, sound_guards);
                merge_stats(acc, &st);
                let tb = optimize_stmt_list_rec(then_body, sound_guards, acc);
                let eb = optimize_stmt_list_rec(else_body, sound_guards, acc);
                out.push(DslStmt::If {
                    cond: c,
                    then_body: tb,
                    else_body: eb,
                });
            }
            DslStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                let (s0, st0) = egglog_optimize_expr(start, sound_guards);
                let (e0, st1) = egglog_optimize_expr(end, sound_guards);
                merge_stats(acc, &st0);
                merge_stats(acc, &st1);
                let nb = optimize_stmt_list_rec(body, sound_guards, acc);
                out.push(DslStmt::ForRange {
                    var: var.clone(),
                    start: s0,
                    end: e0,
                    inclusive: *inclusive,
                    body: nb,
                });
            }
        }
    }
    out
}

fn merge_stats(acc: &mut EgglogSatStats, st: &EgglogSatStats) {
    acc.iterations += st.iterations;
    acc.saturated_cleanly &= st.saturated_cleanly;
    acc.rules_fired += st.rules_fired;
    acc.unions_performed += st.unions_performed;
    acc.const_folds += st.const_folds;
    acc.eclasses += st.eclasses;
    acc.enodes += st.enodes;
}

/// Factor repeated non-trivial subexpressions (`node_count >= 3` appearing `>= 2` times)
/// into CSE local variables so straight-line Egglog expressions never recompute shared work!
pub(crate) fn emit_cse_statements(root: &DslExpr) -> Vec<DslStmt> {
    let mut counts: BTreeMap<DslExpr, usize> = BTreeMap::new();
    fn count_subexprs(e: &DslExpr, counts: &mut BTreeMap<DslExpr, usize>) {
        if e.node_count() >= 3 {
            *counts.entry(e.clone()).or_insert(0) += 1;
        }
        match e {
            DslExpr::Int(_) | DslExpr::Var(_) => {}
            DslExpr::Neg(a) | DslExpr::Not(a) => count_subexprs(a, counts),
            DslExpr::Bin(_, a, b) | DslExpr::LogicalAnd(a, b) | DslExpr::LogicalOr(a, b) => {
                count_subexprs(a, counts);
                count_subexprs(b, counts);
            }
            DslExpr::Call(_, args) => {
                for a in args {
                    count_subexprs(a, counts);
                }
            }
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => {
                count_subexprs(cond, counts);
                count_subexprs(then_br, counts);
                count_subexprs(else_br, counts);
            }
        }
    }
    count_subexprs(root, &mut counts);

    let mut repeated: Vec<DslExpr> = counts
        .into_iter()
        .filter(|(e, cnt)| *cnt >= 2 && e != root)
        .map(|(e, _)| e)
        .collect();
    // Bottom-up order: smallest repeated subexpressions first
    repeated.sort_by(|a, b| a.node_count().cmp(&b.node_count()).then_with(|| a.cmp(b)));

    fn replace_exact(e: &DslExpr, target: &DslExpr, var_name: &str) -> DslExpr {
        if e == target {
            return DslExpr::Var(var_name.to_string());
        }
        match e {
            DslExpr::Int(v) => DslExpr::Int(*v),
            DslExpr::Var(s) => DslExpr::Var(s.clone()),
            DslExpr::Neg(a) => DslExpr::Neg(Box::new(replace_exact(a, target, var_name))),
            DslExpr::Not(a) => DslExpr::Not(Box::new(replace_exact(a, target, var_name))),
            DslExpr::Bin(op, a, b) => DslExpr::Bin(
                *op,
                Box::new(replace_exact(a, target, var_name)),
                Box::new(replace_exact(b, target, var_name)),
            ),
            DslExpr::LogicalAnd(a, b) => DslExpr::LogicalAnd(
                Box::new(replace_exact(a, target, var_name)),
                Box::new(replace_exact(b, target, var_name)),
            ),
            DslExpr::LogicalOr(a, b) => DslExpr::LogicalOr(
                Box::new(replace_exact(a, target, var_name)),
                Box::new(replace_exact(b, target, var_name)),
            ),
            DslExpr::Call(name, args) => DslExpr::Call(
                name.clone(),
                args.iter()
                    .map(|a| replace_exact(a, target, var_name))
                    .collect(),
            ),
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => DslExpr::Cond {
                cond: Box::new(replace_exact(cond, target, var_name)),
                then_br: Box::new(replace_exact(then_br, target, var_name)),
                else_br: Box::new(replace_exact(else_br, target, var_name)),
            },
        }
    }

    let mut stmts = Vec::new();
    let mut cur = root.clone();
    let mut active_reps = repeated;
    let mut cse_idx = 0usize;
    while !active_reps.is_empty() {
        let cand = active_reps.remove(0);
        // Re-verify cand still occurs >= 2 times in `cur`
        let mut c2 = BTreeMap::new();
        count_subexprs(&cur, &mut c2);
        if c2.get(&cand).copied().unwrap_or(0) >= 2 {
            let vname = format!("_c{cse_idx}");
            cse_idx += 1;
            stmts.push(DslStmt::Assign {
                name: vname.clone(),
                expr: cand.clone(),
            });
            cur = replace_exact(&cur, &cand, &vname);
            for rem in &mut active_reps {
                *rem = replace_exact(rem, &cand, &vname);
            }
        }
    }
    stmts.push(DslStmt::Return(cur));
    stmts
}

// ---------------------------------------------------------------------------
// Cross-Skill E-Class Anti-Unification ("Babble/DreamCoder in Egglog")
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gen6Subroutine {
    pub name: String,
    pub params: Vec<String>,
    pub body_dsl: String,
    #[serde(skip)]
    pub body_expr: DslExpr,
    pub body_ast_nodes: usize,
    pub distinct_dev_families_matched: usize,
    pub total_corpus_matches: usize,
    pub net_ast_node_savings: i64,
}

/// Plotkin's deterministic Least General Generalization (anti-unification) of two ASTs.
/// Reuses the same parameter `p_k` whenever the identical pair `(u, v)` recurs (critical
/// for discovering `(a + b - 1) / b` where `b` appears twice!).
fn anti_unify_exprs(a: &DslExpr, b: &DslExpr) -> (DslExpr, usize) {
    let mut holes: BTreeMap<(DslExpr, DslExpr), String> = BTreeMap::new();

    fn rec(
        a: &DslExpr,
        b: &DslExpr,
        holes: &mut BTreeMap<(DslExpr, DslExpr), String>,
    ) -> DslExpr {
        if a == b {
            // Preserve shared integer constants (e.g. `0`, `1`, `100`), generalize identical var names
            if let DslExpr::Int(v) = a {
                return DslExpr::Int(*v);
            }
        }
        match (a, b) {
            (DslExpr::Bin(op1, l1, r1), DslExpr::Bin(op2, l2, r2)) if op1 == op2 => DslExpr::Bin(
                *op1,
                Box::new(rec(l1, l2, holes)),
                Box::new(rec(r1, r2, holes)),
            ),
            (DslExpr::Call(n1, a1), DslExpr::Call(n2, a2)) if n1 == n2 && a1.len() == a2.len() => {
                let args = a1
                    .iter()
                    .zip(a2.iter())
                    .map(|(x, y)| rec(x, y, holes))
                    .collect();
                DslExpr::Call(n1.clone(), args)
            }
            (DslExpr::Neg(x1), DslExpr::Neg(x2)) => DslExpr::Neg(Box::new(rec(x1, x2, holes))),
            (
                DslExpr::Cond {
                    cond: c1,
                    then_br: t1,
                    else_br: e1,
                },
                DslExpr::Cond {
                    cond: c2,
                    then_br: t2,
                    else_br: e2,
                },
            ) => DslExpr::Cond {
                cond: Box::new(rec(c1, c2, holes)),
                then_br: Box::new(rec(t1, t2, holes)),
                else_br: Box::new(rec(e1, e2, holes)),
            },
            _ => {
                let key = (a.clone(), b.clone());
                if let Some(existing) = holes.get(&key) {
                    DslExpr::Var(existing.clone())
                } else {
                    let pname = format!("p{}", holes.len());
                    holes.insert(key, pname.clone());
                    DslExpr::Var(pname)
                }
            }
        }
    }

    let pat = rec(a, b, &mut holes);
    (pat, holes.len())
}

fn collect_subexprs_rec(e: &DslExpr, out: &mut Vec<DslExpr>) {
    if e.node_count() >= 3 {
        out.push(e.clone());
    }
    match e {
        DslExpr::Int(_) | DslExpr::Var(_) => {}
        DslExpr::Neg(a) | DslExpr::Not(a) => collect_subexprs_rec(a, out),
        DslExpr::Bin(_, a, b) | DslExpr::LogicalAnd(a, b) | DslExpr::LogicalOr(a, b) => {
            collect_subexprs_rec(a, out);
            collect_subexprs_rec(b, out);
        }
        DslExpr::Call(_, args) => {
            for a in args {
                collect_subexprs_rec(a, out);
            }
        }
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => {
            collect_subexprs_rec(cond, out);
            collect_subexprs_rec(then_br, out);
            collect_subexprs_rec(else_br, out);
        }
    }
}

fn collect_stmt_subexprs(stmts: &[DslStmt], out: &mut Vec<DslExpr>) {
    for s in stmts {
        match s {
            DslStmt::Assign { expr, .. } | DslStmt::Return(expr) => {
                collect_subexprs_rec(expr, out)
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_subexprs_rec(cond, out);
                collect_stmt_subexprs(then_body, out);
                collect_stmt_subexprs(else_body, out);
            }
            DslStmt::ForRange {
                start, end, body, ..
            } => {
                collect_subexprs_rec(start, out);
                collect_subexprs_rec(end, out);
                collect_stmt_subexprs(body, out);
            }
        }
    }
}

fn match_pattern(pat: &DslExpr, target: &DslExpr, bindings: &mut BTreeMap<String, DslExpr>) -> bool {
    match pat {
        DslExpr::Var(p) if p.starts_with('p') && p[1..].bytes().all(|b| b.is_ascii_digit()) => {
            if let Some(existing) = bindings.get(p) {
                existing == target
            } else {
                bindings.insert(p.clone(), target.clone());
                true
            }
        }
        DslExpr::Int(v1) => matches!(target, DslExpr::Int(v2) if v1 == v2),
        DslExpr::Var(s1) => matches!(target, DslExpr::Var(s2) if s1 == s2),
        DslExpr::Neg(a1) => match target {
            DslExpr::Neg(a2) => match_pattern(a1, a2, bindings),
            _ => false,
        },
        DslExpr::Not(a1) => match target {
            DslExpr::Not(a2) => match_pattern(a1, a2, bindings),
            _ => false,
        },
        DslExpr::Bin(op1, l1, r1) => match target {
            DslExpr::Bin(op2, l2, r2) if op1 == op2 => {
                match_pattern(l1, l2, bindings) && match_pattern(r1, r2, bindings)
            }
            _ => false,
        },
        DslExpr::Call(n1, a1) => match target {
            DslExpr::Call(n2, a2) if n1 == n2 && a1.len() == a2.len() => a1
                .iter()
                .zip(a2.iter())
                .all(|(x, y)| match_pattern(x, y, bindings)),
            _ => false,
        },
        DslExpr::Cond {
            cond: c1,
            then_br: t1,
            else_br: e1,
        } => match target {
            DslExpr::Cond {
                cond: c2,
                then_br: t2,
                else_br: e2,
            } => {
                match_pattern(c1, c2, bindings)
                    && match_pattern(t1, t2, bindings)
                    && match_pattern(e1, e2, bindings)
            }
            _ => false,
        },
        _ => false,
    }
}

/// Rewrite all non-overlapping occurrences of `sub.body_expr` inside `expr` into `sub.name(...)`.
pub fn fold_subroutine_in_expr(expr: &DslExpr, sub: &Gen6Subroutine) -> (DslExpr, usize) {
    // Bottom-up fold children first so nested occurrences compress cleanly, or top-down for largest match!
    // Top-down finds maximal abstractions first (e.g., `tier_split` before inner `pos_excess`).
    let mut bindings = BTreeMap::new();
    if match_pattern(&sub.body_expr, expr, &mut bindings) && bindings.len() == sub.params.len() {
        let mut call_args = Vec::with_capacity(sub.params.len());
        let mut sub_matches = 1usize;
        for p in &sub.params {
            if let Some(bound) = bindings.get(p) {
                let (folded_arg, c) = fold_subroutine_in_expr(bound, sub);
                call_args.push(folded_arg);
                sub_matches += c;
            }
        }
        return (DslExpr::Call(sub.name.clone(), call_args), sub_matches);
    }
    match expr {
        DslExpr::Int(v) => (DslExpr::Int(*v), 0),
        DslExpr::Var(s) => (DslExpr::Var(s.clone()), 0),
        DslExpr::Neg(a) => {
            let (na, c) = fold_subroutine_in_expr(a, sub);
            (DslExpr::Neg(Box::new(na)), c)
        }
        DslExpr::Not(a) => {
            let (na, c) = fold_subroutine_in_expr(a, sub);
            (DslExpr::Not(Box::new(na)), c)
        }
        DslExpr::Bin(op, a, b) => {
            let (na, ca) = fold_subroutine_in_expr(a, sub);
            let (nb, cb) = fold_subroutine_in_expr(b, sub);
            (DslExpr::Bin(*op, Box::new(na), Box::new(nb)), ca + cb)
        }
        DslExpr::LogicalAnd(a, b) => {
            let (na, ca) = fold_subroutine_in_expr(a, sub);
            let (nb, cb) = fold_subroutine_in_expr(b, sub);
            (DslExpr::LogicalAnd(Box::new(na), Box::new(nb)), ca + cb)
        }
        DslExpr::LogicalOr(a, b) => {
            let (na, ca) = fold_subroutine_in_expr(a, sub);
            let (nb, cb) = fold_subroutine_in_expr(b, sub);
            (DslExpr::LogicalOr(Box::new(na), Box::new(nb)), ca + cb)
        }
        DslExpr::Call(name, args) => {
            let mut total = 0usize;
            let mut nargs = Vec::with_capacity(args.len());
            for a in args {
                let (na, c) = fold_subroutine_in_expr(a, sub);
                total += c;
                nargs.push(na);
            }
            (DslExpr::Call(name.clone(), nargs), total)
        }
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => {
            let (nc, cc) = fold_subroutine_in_expr(cond, sub);
            let (nt, ct) = fold_subroutine_in_expr(then_br, sub);
            let (ne, ce) = fold_subroutine_in_expr(else_br, sub);
            (
                DslExpr::Cond {
                    cond: Box::new(nc),
                    then_br: Box::new(nt),
                    else_br: Box::new(ne),
                },
                cc + ct + ce,
            )
        }
    }
}

pub fn fold_subroutine_in_stmts(stmts: &[DslStmt], sub: &Gen6Subroutine) -> (Vec<DslStmt>, usize) {
    let mut out = Vec::with_capacity(stmts.len());
    let mut count = 0usize;
    for s in stmts {
        match s {
            DslStmt::Assign { name, expr } => {
                let (ne, c) = fold_subroutine_in_expr(expr, sub);
                count += c;
                out.push(DslStmt::Assign {
                    name: name.clone(),
                    expr: ne,
                });
            }
            DslStmt::Return(expr) => {
                let (ne, c) = fold_subroutine_in_expr(expr, sub);
                count += c;
                out.push(DslStmt::Return(ne));
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let (nc, cc) = fold_subroutine_in_expr(cond, sub);
                let (nt, ct) = fold_subroutine_in_stmts(then_body, sub);
                let (ne, ce) = fold_subroutine_in_stmts(else_body, sub);
                count += cc + ct + ce;
                out.push(DslStmt::If {
                    cond: nc,
                    then_body: nt,
                    else_body: ne,
                });
            }
            DslStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                let (ns, cs) = fold_subroutine_in_expr(start, sub);
                let (ne, ce) = fold_subroutine_in_expr(end, sub);
                let (nb, cb) = fold_subroutine_in_stmts(body, sub);
                count += cs + ce + cb;
                out.push(DslStmt::ForRange {
                    var: var.clone(),
                    start: ns,
                    end: ne,
                    inclusive: *inclusive,
                    body: nb,
                });
            }
        }
    }
    (out, count)
}

fn count_op_nodes(e: &DslExpr) -> usize {
    match e {
        DslExpr::Int(_) | DslExpr::Var(_) => 0,
        DslExpr::Neg(a) | DslExpr::Not(a) => 1 + count_op_nodes(a),
        DslExpr::Bin(_, a, b) | DslExpr::LogicalAnd(a, b) | DslExpr::LogicalOr(a, b) => {
            1 + count_op_nodes(a) + count_op_nodes(b)
        }
        DslExpr::Call(_, args) => 1 + args.iter().map(count_op_nodes).sum::<usize>(),
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => 1 + count_op_nodes(cond) + count_op_nodes(then_br) + count_op_nodes(else_br),
    }
}

/// Insert all verified DEV `Gen-5` skill ASTs into a single joint Egglog E-Graph, run bounded
/// equality saturation, and perform cross-skill e-class anti-unification to automatically
/// extract named reusable `Gen-6` subroutines (`eg_lib_0`, `eg_lib_1`, ...).
pub fn saturate_and_extract_gen6_library(
    dev_skills: &[(String, Vec<String>, Vec<DslStmt>)],
    max_subroutines: usize,
) -> (Vec<Gen6Subroutine>, Vec<Vec<DslStmt>>, EgglogSatStats) {
    // Step 1: Joint Egglog saturation over all DEV skills
    let mut joint_eg = EgglogEGraph::new();
    let mut lowered_roots: Vec<Option<EId>> = Vec::with_capacity(dev_skills.len());
    for (idx, (_, params, stmts)) in dev_skills.iter().enumerate() {
        if let Some(expr) = lower_straight_line_to_expr(stmts, params) {
            let root = joint_eg.add_dsl_expr(&expr, Some(idx));
            lowered_roots.push(Some(root));
        } else {
            lowered_roots.push(None);
        }
    }
    let rules = sound_egglog_rules(false);
    let joint_stats = joint_eg.saturate(&rules, 6, 4096);

    // Step 2: Extract minimal-cost canonical AST for every DEV skill from the joint e-graph
    let mut working_corpus: Vec<Vec<DslStmt>> = Vec::with_capacity(dev_skills.len());
    for (idx, (_, params, raw_stmts)) in dev_skills.iter().enumerate() {
        if let Some(root) = lowered_roots[idx]
            && let Some((_, opt_expr)) = joint_eg.extract_best_with_costs(root, &bytecode_cost_model)
        {
            working_corpus.push(emit_cse_statements(&opt_expr));
        } else {
            let (opt_stmts, _) = egglog_optimize_program(raw_stmts, params, true);
            working_corpus.push(opt_stmts);
        }
    }

    // Step 3: Greedy cross-skill anti-unification library discovery
    let mut subroutines: Vec<Gen6Subroutine> = Vec::new();
    for lib_idx in 0..max_subroutines {
        let mut family_subexprs: Vec<(String, Vec<DslExpr>)> = Vec::new();
        for ((fam, _, _), stmts) in dev_skills.iter().zip(working_corpus.iter()) {
            let mut subs = Vec::new();
            collect_stmt_subexprs(stmts, &mut subs);
            family_subexprs.push((fam.clone(), subs));
        }

        // Collect unique anti-unifier candidates from pairs across DISTINCT DEV families
        let mut candidates: BTreeMap<DslExpr, usize> = BTreeMap::new();
        for i in 0..family_subexprs.len() {
            for j in (i + 1)..family_subexprs.len() {
                if family_subexprs[i].0 == family_subexprs[j].0 {
                    continue;
                }
                for e1 in &family_subexprs[i].1 {
                    for e2 in &family_subexprs[j].1 {
                        let (pat, arity) = anti_unify_exprs(e1, e2);
                        // Require genuine multi-operation abstraction (not a bare single op)
                        if (2..=4).contains(&arity)
                            && count_op_nodes(&pat) >= 2
                            && pat.node_count() >= 5
                        {
                            candidates.entry(pat).or_insert(arity);
                        }
                    }
                }
            }
        }

        // Score each candidate by exact corpus compression utility on `working_corpus`
        let mut best_cand: Option<(i64, usize, usize, DslExpr, usize)> = None;
        for (pat, arity) in candidates {
            let params: Vec<String> = (0..arity).map(|k| format!("p{k}")).collect();
            let probe_sub = Gen6Subroutine {
                name: format!("eg_lib_{lib_idx}"),
                params,
                body_dsl: pat.to_rust_dsl(),
                body_expr: pat.clone(),
                body_ast_nodes: pat.node_count(),
                distinct_dev_families_matched: 0,
                total_corpus_matches: 0,
                net_ast_node_savings: 0,
            };
            let mut matched_fams: BTreeSet<String> = BTreeSet::new();
            let mut total_matches = 0usize;
            let mut raw_nodes_before = 0usize;
            let mut raw_nodes_after = 0usize;
            for ((fam, _, _), stmts) in dev_skills.iter().zip(working_corpus.iter()) {
                let b_nodes = program_ast_nodes(stmts);
                let (folded, m) = fold_subroutine_in_stmts(stmts, &probe_sub);
                let a_nodes = program_ast_nodes(&folded);
                raw_nodes_before += b_nodes;
                raw_nodes_after += a_nodes;
                if m > 0 {
                    matched_fams.insert(fam.clone());
                    total_matches += m;
                }
            }
            if matched_fams.len() < 2 || total_matches < 2 {
                continue;
            }
            // Net corpus reduction (call-site reduction minus 1-time definition overhead)
            let callsite_saved = raw_nodes_before as i64 - raw_nodes_after as i64;
            let net_saved = callsite_saved - (pat.node_count() as i64);
            // Allow extracting shared cross-family idioms whenever callsite_saved >= 2 and
            // net_saved >= 0 (or callsite_saved > pat.node_count()/2 across >=2 families)
            if callsite_saved <= 0 {
                continue;
            }
            let score = (callsite_saved * 4) + (matched_fams.len() as i64 * 3) + net_saved;
            let better = match &best_cand {
                None => true,
                Some((bs, bf, bm, bp, _)) => {
                    (score, matched_fams.len(), total_matches, pat.node_count())
                        > (*bs, *bf, *bm, bp.node_count())
                }
            };
            if better {
                best_cand = Some((score, matched_fams.len(), total_matches, pat, arity));
            }
        }

        let Some((_, n_fams, n_matches, pat, arity)) = best_cand else {
            break;
        };
        let params: Vec<String> = (0..arity).map(|k| format!("p{k}")).collect();
        let mut sub = Gen6Subroutine {
            name: format!("eg_lib_{lib_idx}"),
            params,
            body_dsl: pat.to_rust_dsl(),
            body_expr: pat.clone(),
            body_ast_nodes: pat.node_count(),
            distinct_dev_families_matched: n_fams,
            total_corpus_matches: n_matches,
            net_ast_node_savings: 0,
        };
        let mut before_total = 0usize;
        let mut after_total = 0usize;
        for stmts in &mut working_corpus {
            before_total += program_ast_nodes(stmts);
            let (folded, _) = fold_subroutine_in_stmts(stmts, &sub);
            after_total += program_ast_nodes(&folded);
            *stmts = folded;
        }
        sub.net_ast_node_savings = before_total as i64 - after_total as i64;
        subroutines.push(sub);
    }

    (subroutines, working_corpus, joint_stats)
}

// ---------------------------------------------------------------------------
// Track 2: Egglog Diverse `M = 3` Equivalent-Program Extractor (0 GPU / 0 Teacher Calls)
// ---------------------------------------------------------------------------

/// Extract `M = 3` distinct, provably semantically-equivalent Rust-DSL forms directly from
/// a saturated Egglog E-Graph for a verified DEV program (`0` LLM calls, `0` teacher calls!).
pub fn extract_egglog_equivalent_forms(
    stmts: &[DslStmt],
    param_names: &[String],
    public_checks: &[(Vec<i64>, i64)],
    seed: u64,
) -> Result<Vec<String>> {
    let orig_prog = compile_ast_to_bytecode(stmts, param_names, "dev_orig", &BTreeMap::new(), false)
        .map_err(|e| anyhow::anyhow!("compile orig DEV program: {e}"))?;

    // Build deterministic stress test suite: all public checks + 20 randomized stress inputs
    let mut stress_inputs: Vec<(Vec<i64>, i64)> = public_checks.to_vec();
    let mut rng = SplitMix64::new(seed ^ 0xE661_0600_1234_5678);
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

    let verify_equiv = |cand_stmts: &[DslStmt]| -> bool {
        let Ok(cand_prog) =
            compile_ast_to_bytecode(cand_stmts, param_names, "dev_form", &BTreeMap::new(), false)
        else {
            return false;
        };
        for (args, want) in &stress_inputs {
            let svals: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
            match execute_bytecode(&cand_prog, &svals, true) {
                Ok((got, _)) if got == *want => {}
                _ => return false,
            }
        }
        true
    };

    let mut candidate_forms: Vec<String> = Vec::new();
    let push_unique = |forms: &mut Vec<String>, cand_stmts: &[DslStmt]| {
        if verify_equiv(cand_stmts) {
            let formatted = format_dsl_body(cand_stmts);
            if !forms.contains(&formatted) {
                forms.push(formatted);
            }
        }
    };

    if let Some(expr) = lower_straight_line_to_expr(stmts, param_names) {
        let mut eg = EgglogEGraph::new();
        let root = eg.add_dsl_expr(&expr, None);
        let rules = sound_egglog_rules(true);
        let _ = eg.saturate(&rules, 5, 3072);

        // Form 0: Minimal-cost canonical Egglog extraction (branchless, CSE-factored)
        if let Some((_, e0)) = eg.extract_best_with_costs(root, &bytecode_cost_model) {
            push_unique(&mut candidate_forms, &emit_cse_statements(&e0));
        }

        // Form 1: Step-by-step explicit let-decomposed form using alternate algebraic cost
        // (prefers expanded `min(max(x, lo), hi)`, commuted order / distributed products)
        let alt_cost = |node: &ENode| -> u64 {
            if parse_int_op(&node.op).is_some() || parse_var_op(&node.op).is_some() {
                return 1;
            }
            match node.op.as_str() {
                "clamp" => 22, // prefer min(max(..)) expansion
                "add" => 2,
                "sub" => 3,
                "mul" => 3,
                "min" | "max" => 4,
                "if" => 28,
                _ => 6,
            }
        };
        if let Some((_, e1)) = eg.extract_best_with_costs(root, &alt_cost) {
            let s1 = decompose_expr_to_step_stmts(&e1, "v");
            push_unique(&mut candidate_forms, &s1);
        }

        // Form 2: Branch-explicit Egglog form (prefers explicit `if/else` for `min`/`max`,
        // extracted directly from the saturated e-graph!)
        let branch_cost = |node: &ENode| -> u64 {
            if parse_int_op(&node.op).is_some() || parse_var_op(&node.op).is_some() {
                return 1;
            }
            match node.op.as_str() {
                "if" => 2,
                "min" | "max" | "clamp" => 15,
                "add" | "sub" | "mul" => 3,
                "div" | "mod" => 5,
                _ => 4,
            }
        };
        if let Some((_, e2)) = eg.extract_best_with_costs(root, &branch_cost) {
            let s2 = decompose_expr_to_step_stmts(&e2, "t");
            push_unique(&mut candidate_forms, &s2);
        }
    } else {
        // Loop program: optimize loop body in Egglog under 3 distinct cost models
        let (s0, _) = egglog_optimize_program(stmts, param_names, true);
        push_unique(&mut candidate_forms, &s0);
        // Form 1: expand clamp -> min(max(...)) inside loop
        let s1 = transform_loop_body_with_cost(stmts, true, &|n| match n.op.as_str() {
            "clamp" => 24,
            "min" | "max" => 3,
            "if" => 25,
            _ => bytecode_cost_model(n),
        });
        push_unique(&mut candidate_forms, &s1);
        // Form 2: explicit branch inside loop
        let s2 = transform_loop_body_with_cost(stmts, true, &|n| match n.op.as_str() {
            "if" => 2,
            "min" | "max" | "clamp" => 18,
            _ => bytecode_cost_model(n),
        });
        push_unique(&mut candidate_forms, &s2);
    }

    // Ensure original verified form and/or clean single-expression form fills up to M = 3 if needed
    push_unique(&mut candidate_forms, stmts);
    if candidate_forms.len() < 3
        && let Some(expr) = lower_straight_line_to_expr(stmts, param_names)
    {
        let (opt_e, _) = egglog_optimize_expr(&expr, true);
        let direct = vec![DslStmt::Return(opt_e.clone())];
        push_unique(&mut candidate_forms, &direct);
        let named = vec![
            DslStmt::Assign {
                name: "ans".into(),
                expr: opt_e,
            },
            DslStmt::Return(DslExpr::Var("ans".into())),
        ];
        push_unique(&mut candidate_forms, &named);
    }
    if candidate_forms.len() < 3 {
        // Guaranteed semantically-equivalent explicit `ans` binding wrapper for loops
        let mut wrapped = stmts.to_vec();
        if let Some(DslStmt::Return(e)) = wrapped.pop() {
            wrapped.push(DslStmt::Assign {
                name: "out_val".into(),
                expr: e,
            });
            wrapped.push(DslStmt::Return(DslExpr::Var("out_val".into())));
            push_unique(&mut candidate_forms, &wrapped);
        }
    }

    candidate_forms.truncate(3);
    if candidate_forms.len() != 3 {
        bail!(
            "failed to extract 3 distinct verified equivalent forms (got {})",
            candidate_forms.len()
        );
    }
    Ok(candidate_forms)
}

fn transform_loop_body_with_cost(
    stmts: &[DslStmt],
    include_exp: bool,
    cost_fn: &dyn Fn(&ENode) -> u64,
) -> Vec<DslStmt> {
    let rules = sound_egglog_rules(include_exp);
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s {
            DslStmt::Assign { name, expr } => {
                let mut eg = EgglogEGraph::new();
                let root = eg.add_dsl_expr(expr, None);
                let _ = eg.saturate(&rules, 5, 2048);
                let e = eg
                    .extract_best_with_costs(root, cost_fn)
                    .map(|(_, ex)| ex)
                    .unwrap_or_else(|| expr.clone());
                out.push(DslStmt::Assign {
                    name: name.clone(),
                    expr: e,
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
                    body: transform_loop_body_with_cost(body, include_exp, cost_fn),
                });
            }
            other => out.push(other.clone()),
        }
    }
    out
}

/// Decompose a nested expression into clean step-by-step imperative statements (`v0 = ...; v1 = ...; return ...`).
fn decompose_expr_to_step_stmts(expr: &DslExpr, prefix: &str) -> Vec<DslStmt> {
    let mut stmts = Vec::new();
    let mut idx = 0usize;

    fn lift(
        e: &DslExpr,
        prefix: &str,
        stmts: &mut Vec<DslStmt>,
        idx: &mut usize,
        depth: usize,
    ) -> DslExpr {
        if e.node_count() <= 4 || depth > 6 {
            return e.clone();
        }
        let rebuilt = match e {
            DslExpr::Bin(op, a, b) => {
                let la = lift(a, prefix, stmts, idx, depth + 1);
                let lb = lift(b, prefix, stmts, idx, depth + 1);
                DslExpr::Bin(*op, Box::new(la), Box::new(lb))
            }
            DslExpr::Call(name, args) => {
                let nargs = args
                    .iter()
                    .map(|a| lift(a, prefix, stmts, idx, depth + 1))
                    .collect();
                DslExpr::Call(name.clone(), nargs)
            }
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => DslExpr::Cond {
                cond: Box::new(lift(cond, prefix, stmts, idx, depth + 1)),
                then_br: Box::new(lift(then_br, prefix, stmts, idx, depth + 1)),
                else_br: Box::new(lift(else_br, prefix, stmts, idx, depth + 1)),
            },
            other => other.clone(),
        };
        if depth == 0 {
            return rebuilt;
        }
        let vname = format!("{prefix}{}", *idx);
        *idx += 1;
        stmts.push(DslStmt::Assign {
            name: vname.clone(),
            expr: rebuilt,
        });
        DslExpr::Var(vname)
    }

    let final_expr = lift(expr, prefix, &mut stmts, &mut idx, 0);
    stmts.push(DslStmt::Return(final_expr));
    stmts
}

// ---------------------------------------------------------------------------
// Disjoint DEV (`6` Families, `18` Tasks) & Unseen Compositional EVAL (`N = 36`, `180` Hidden VM Tests)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgglogTask {
    pub task_id: String,
    pub split: String,
    pub family: String,
    pub prompt: String,
    pub expected_answer: i64,
    pub hidden_vm_tests: Vec<(Vec<i64>, i64)>,
    /// Verified Rust-DSL reference body: used ONLY for suite hygiene unit tests & Track 2
    /// post-hoc teacher-forced NLL/perplexity on HELD-OUT (NEVER visible during generation!).
    pub reference_dsl: String,
}

// --- 6 DEV Families (`18` tasks = `12` dev_train + `6` dev_val) ---

fn eval_dev_overtime_wage(hrs: i64, cap_hrs: i64, reg_rate: i64, ot_rate: i64, stipend: i64) -> i64 {
    let reg = hrs.min(cap_hrs) * reg_rate;
    let ot = (if hrs > cap_hrs { hrs - cap_hrs } else { 0 }) * ot_rate;
    reg + ot + stipend
}

fn eval_dev_parcel_crates(units: i64, box_cap: i64, unit_fee: i64, box_fee: i64, tax_pct: i64) -> i64 {
    let boxes = (units + box_cap - 1) / box_cap;
    let sub = units * unit_fee + boxes * box_fee;
    sub + (sub * tax_pct) / 100
}

fn eval_dev_tiered_rebate(spend: i64, cut: i64, low_pct: i64, high_pct: i64, max_reb: i64) -> i64 {
    let low = (spend.min(cut) * low_pct) / 100;
    let high = ((spend - cut).max(0) * high_pct) / 100;
    (low + high).min(max_reb)
}

fn eval_dev_pallet_shipping(packs: i64, per_pal: i64, per_pack: i64, pal_cost: i64, disc_pct: i64) -> i64 {
    let pals = (packs + per_pal - 1) / per_pal;
    let gross = packs * per_pack + pals * pal_cost;
    gross - (gross * disc_pct) / 100
}

fn eval_dev_server_quota(req: i64, base_lim: i64, std_px: i64, surge_px: i64, credit_pct: i64) -> i64 {
    let base_cost = req.min(base_lim) * std_px;
    let surge_cost = (req - base_lim).max(0) * surge_px;
    let sub = base_cost + surge_cost;
    sub - (sub * credit_pct) / 100
}

fn eval_dev_thermostat_clamp(
    temp: i64,
    cool_step: i64,
    heat_step: i64,
    lo_bound: i64,
    hi_bound: i64,
    ticks: i64,
) -> i64 {
    let mut cur = temp;
    for _ in 0..ticks {
        cur = (cur - cool_step + heat_step).max(lo_bound).min(hi_bound);
    }
    cur
}

pub fn build_dev_suite(seed: u64) -> Vec<EgglogTask> {
    let mut rng = SplitMix64::new(seed ^ 0xD37E_2026_1128_0001);
    let mut tasks = Vec::with_capacity(18);

    for idx in 0..3usize {
        let split = if idx < 2 { "dev_train" } else { "dev_val" };

        // 1. dev_overtime_wage
        let cap_hrs = rng.range_i64(36, 44);
        let hrs = cap_hrs + rng.range_i64(6, 24);
        let reg_rate = rng.range_i64(22, 46);
        let ot_rate = reg_rate + rng.range_i64(12, 26);
        let stipend = rng.range_i64(120, 480);
        let exp = eval_dev_overtime_wage(hrs, cap_hrs, reg_rate, ot_rate, stipend);
        let c1 = (50, 40, 20, 30, 100);
        let c1o = eval_dev_overtime_wage(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (30, 40, 25, 40, 50);
        let c2o = eval_dev_overtime_wage(c2.0, c2.1, c2.2, c2.3, c2.4);
        let hidden = vec![
            (vec![20, 40, 18, 30, 75], eval_dev_overtime_wage(20, 40, 18, 30, 75)),
            (vec![40, 40, 24, 38, 120], eval_dev_overtime_wage(40, 40, 24, 38, 120)),
            (vec![65, 40, 21, 35, 90], eval_dev_overtime_wage(65, 40, 21, 35, 90)),
            (vec![15, 35, 30, 50, 0], eval_dev_overtime_wage(15, 35, 30, 50, 0)),
            (vec![hrs, cap_hrs, reg_rate, ot_rate, stipend], exp),
        ];
        tasks.push(EgglogTask {
            task_id: format!("dev_overtime_wage_{idx:02}"),
            split: split.into(),
            family: "dev_overtime_wage".into(),
            prompt: format!(
                "Compute worker wage with overtime and flat stipend (exact integer).\n\
                 Given integer inputs: hrs, cap_hrs, reg_rate, ot_rate, stipend.\n\
                 Rule: Compute reg = min(hrs, cap_hrs) * reg_rate and ot = (if hrs > cap_hrs {{ hrs - cap_hrs }} else {{ 0 }}) * ot_rate. Return reg + ot + stipend.\n\
                 Public check 1: hrs = {}, cap_hrs = {}, reg_rate = {}, ot_rate = {}, stipend = {} => {c1o}\n\
                 Public check 2: hrs = {}, cap_hrs = {}, reg_rate = {}, ot_rate = {}, stipend = {} => {c2o}\n\
                 Target query: hrs = {hrs}, cap_hrs = {cap_hrs}, reg_rate = {reg_rate}, ot_rate = {ot_rate}, stipend = {stipend}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            hidden_vm_tests: hidden,
            reference_dsl: "reg = min(hrs, cap_hrs) * reg_rate\n    ot = (if hrs > cap_hrs { hrs - cap_hrs } else { 0 }) * ot_rate\n    return reg + ot + stipend\n}".into(),
        });

        // 2. dev_parcel_crates
        let box_cap = rng.range_i64(11, 29);
        let units = rng.range_i64(165, 890);
        let unit_fee = rng.range_i64(5, 16);
        let box_fee = rng.range_i64(30, 95);
        let tax_pct = rng.range_i64(7, 19);
        let exp = eval_dev_parcel_crates(units, box_cap, unit_fee, box_fee, tax_pct);
        let c1 = (25, 10, 3, 20, 10);
        let c1o = eval_dev_parcel_crates(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (20, 10, 4, 15, 15);
        let c2o = eval_dev_parcel_crates(c2.0, c2.1, c2.2, c2.3, c2.4);
        let hidden = vec![
            (vec![17, 6, 4, 15, 13], eval_dev_parcel_crates(17, 6, 4, 15, 13)),
            (vec![24, 6, 5, 12, 9], eval_dev_parcel_crates(24, 6, 5, 12, 9)),
            (vec![53, 12, 7, 25, 17], eval_dev_parcel_crates(53, 12, 7, 25, 17)),
            (vec![1, 8, 9, 20, 11], eval_dev_parcel_crates(1, 8, 9, 20, 11)),
            (vec![units, box_cap, unit_fee, box_fee, tax_pct], exp),
        ];
        tasks.push(EgglogTask {
            task_id: format!("dev_parcel_crates_{idx:02}"),
            split: split.into(),
            family: "dev_parcel_crates".into(),
            prompt: format!(
                "Compute parcel crate packing invoice with tax (exact integer).\n\
                 Given integer inputs: units, box_cap, unit_fee, box_fee, tax_pct.\n\
                 Rule: Compute boxes = (units + box_cap - 1) / box_cap (ceiling integer division). Compute sub = units * unit_fee + boxes * box_fee. Return sub + (sub * tax_pct) / 100.\n\
                 Public check 1: units = {}, box_cap = {}, unit_fee = {}, box_fee = {}, tax_pct = {} => {c1o}\n\
                 Public check 2: units = {}, box_cap = {}, unit_fee = {}, box_fee = {}, tax_pct = {} => {c2o}\n\
                 Target query: units = {units}, box_cap = {box_cap}, unit_fee = {unit_fee}, box_fee = {box_fee}, tax_pct = {tax_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            hidden_vm_tests: hidden,
            reference_dsl: "boxes = (units + box_cap - 1) / box_cap\n    sub = units * unit_fee + boxes * box_fee\n    return sub + (sub * tax_pct) / 100\n}".into(),
        });

        // 3. dev_tiered_rebate
        let cut = rng.range_i64(900, 3_200);
        let spend = cut + rng.range_i64(500, 3_900);
        let low_pct = rng.range_i64(3, 7);
        let high_pct = low_pct + rng.range_i64(5, 11);
        let max_reb = rng.range_i64(300, 950);
        let exp = eval_dev_tiered_rebate(spend, cut, low_pct, high_pct, max_reb);
        let c1 = (500, 200, 5, 10, 100);
        let c1o = eval_dev_tiered_rebate(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (1000, 300, 5, 20, 100);
        let c2o = eval_dev_tiered_rebate(c2.0, c2.1, c2.2, c2.3, c2.4);
        let hidden = vec![
            (vec![150, 300, 5, 15, 200], eval_dev_tiered_rebate(150, 300, 5, 15, 200)),
            (vec![300, 300, 7, 13, 200], eval_dev_tiered_rebate(300, 300, 7, 13, 200)),
            (vec![875, 400, 4, 12, 60], eval_dev_tiered_rebate(875, 400, 4, 12, 60)),
            (vec![913, 250, 3, 11, 500], eval_dev_tiered_rebate(913, 250, 3, 11, 500)),
            (vec![spend, cut, low_pct, high_pct, max_reb], exp),
        ];
        tasks.push(EgglogTask {
            task_id: format!("dev_tiered_rebate_{idx:02}"),
            split: split.into(),
            family: "dev_tiered_rebate".into(),
            prompt: format!(
                "Compute capped two-tier customer rebate (exact integer).\n\
                 Given integer inputs: spend, cut, low_pct, high_pct, max_reb.\n\
                 Rule: Compute low = (min(spend, cut) * low_pct) / 100 and high = (max(0, spend - cut) * high_pct) / 100. Return min(low + high, max_reb).\n\
                 Public check 1: spend = {}, cut = {}, low_pct = {}, high_pct = {}, max_reb = {} => {c1o}\n\
                 Public check 2: spend = {}, cut = {}, low_pct = {}, high_pct = {}, max_reb = {} => {c2o}\n\
                 Target query: spend = {spend}, cut = {cut}, low_pct = {low_pct}, high_pct = {high_pct}, max_reb = {max_reb}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            hidden_vm_tests: hidden,
            reference_dsl: "low = (min(spend, cut) * low_pct) / 100\n    high = (max(0, spend - cut) * high_pct) / 100\n    return min(low + high, max_reb)\n}".into(),
        });

        // 4. dev_pallet_shipping
        let per_pal = rng.range_i64(13, 31);
        let packs = rng.range_i64(175, 860);
        let per_pack = rng.range_i64(4, 13);
        let pal_cost = rng.range_i64(40, 115);
        let disc_pct = rng.range_i64(7, 21);
        let exp = eval_dev_pallet_shipping(packs, per_pal, per_pack, pal_cost, disc_pct);
        let c1 = (27, 10, 5, 25, 12);
        let c1o = eval_dev_pallet_shipping(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (30, 10, 4, 20, 15);
        let c2o = eval_dev_pallet_shipping(c2.0, c2.1, c2.2, c2.3, c2.4);
        let hidden = vec![
            (vec![19, 7, 3, 17, 13], eval_dev_pallet_shipping(19, 7, 3, 17, 13)),
            (vec![21, 7, 5, 19, 11], eval_dev_pallet_shipping(21, 7, 5, 19, 11)),
            (vec![43, 9, 6, 31, 17], eval_dev_pallet_shipping(43, 9, 6, 31, 17)),
            (vec![11, 5, 7, 13, 9], eval_dev_pallet_shipping(11, 5, 7, 13, 9)),
            (vec![packs, per_pal, per_pack, pal_cost, disc_pct], exp),
        ];
        tasks.push(EgglogTask {
            task_id: format!("dev_pallet_shipping_{idx:02}"),
            split: split.into(),
            family: "dev_pallet_shipping".into(),
            prompt: format!(
                "Compute discounted pallet shipping charge (exact integer).\n\
                 Given integer inputs: packs, per_pal, per_pack, pal_cost, disc_pct.\n\
                 Rule: Compute pals = (packs + per_pal - 1) / per_pal (ceiling division). Compute gross = packs * per_pack + pals * pal_cost. Return gross - (gross * disc_pct) / 100.\n\
                 Public check 1: packs = {}, per_pal = {}, per_pack = {}, pal_cost = {}, disc_pct = {} => {c1o}\n\
                 Public check 2: packs = {}, per_pal = {}, per_pack = {}, pal_cost = {}, disc_pct = {} => {c2o}\n\
                 Target query: packs = {packs}, per_pal = {per_pal}, per_pack = {per_pack}, pal_cost = {pal_cost}, disc_pct = {disc_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            hidden_vm_tests: hidden,
            reference_dsl: "pals = (packs + per_pal - 1) / per_pal\n    gross = packs * per_pack + pals * pal_cost\n    return gross - (gross * disc_pct) / 100\n}".into(),
        });

        // 5. dev_server_quota
        let base_lim = rng.range_i64(120, 340);
        let req = base_lim + rng.range_i64(50, 320);
        let std_px = rng.range_i64(11, 29);
        let surge_px = std_px + rng.range_i64(9, 25);
        let credit_pct = rng.range_i64(7, 19);
        let exp = eval_dev_server_quota(req, base_lim, std_px, surge_px, credit_pct);
        let c1 = (80, 50, 10, 20, 15);
        let c1o = eval_dev_server_quota(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (30, 50, 12, 25, 10);
        let c2o = eval_dev_server_quota(c2.0, c2.1, c2.2, c2.3, c2.4);
        let hidden = vec![
            (vec![25, 60, 13, 27, 11], eval_dev_server_quota(25, 60, 13, 27, 11)),
            (vec![60, 60, 13, 27, 17], eval_dev_server_quota(60, 60, 13, 27, 17)),
            (vec![97, 50, 11, 23, 13], eval_dev_server_quota(97, 50, 11, 23, 13)),
            (vec![143, 80, 9, 19, 7], eval_dev_server_quota(143, 80, 9, 19, 7)),
            (vec![req, base_lim, std_px, surge_px, credit_pct], exp),
        ];
        tasks.push(EgglogTask {
            task_id: format!("dev_server_quota_{idx:02}"),
            split: split.into(),
            family: "dev_server_quota".into(),
            prompt: format!(
                "Compute server request quota bill with surge pricing and credit (exact integer).\n\
                 Given integer inputs: req, base_lim, std_px, surge_px, credit_pct.\n\
                 Rule: Compute base_cost = min(req, base_lim) * std_px and surge_cost = max(0, req - base_lim) * surge_px. Let sub = base_cost + surge_cost, and return sub - (sub * credit_pct) / 100.\n\
                 Public check 1: req = {}, base_lim = {}, std_px = {}, surge_px = {}, credit_pct = {} => {c1o}\n\
                 Public check 2: req = {}, base_lim = {}, std_px = {}, surge_px = {}, credit_pct = {} => {c2o}\n\
                 Target query: req = {req}, base_lim = {base_lim}, std_px = {std_px}, surge_px = {surge_px}, credit_pct = {credit_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            hidden_vm_tests: hidden,
            reference_dsl: "base_cost = min(req, base_lim) * std_px\n    surge_cost = max(0, req - base_lim) * surge_px\n    sub = base_cost + surge_cost\n    return sub - (sub * credit_pct) / 100\n}".into(),
        });

        // 6. dev_thermostat_clamp
        let lo_bound = rng.range_i64(150, 260);
        let hi_bound = lo_bound + rng.range_i64(180, 360);
        let temp = rng.range_i64(lo_bound, hi_bound);
        let cool_step = rng.range_i64(25, 75);
        let heat_step = rng.range_i64(20, 85);
        let ticks = rng.range_i64(4, 11);
        let exp = eval_dev_thermostat_clamp(temp, cool_step, heat_step, lo_bound, hi_bound, ticks);
        let c1 = (100, 30, 10, 50, 150, 4);
        let c1o = eval_dev_thermostat_clamp(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (120, 10, 40, 60, 160, 3);
        let c2o = eval_dev_thermostat_clamp(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        let hidden = vec![
            (vec![80, 50, 10, 40, 140, 5], eval_dev_thermostat_clamp(80, 50, 10, 40, 140, 5)),
            (vec![110, 10, 60, 40, 150, 4], eval_dev_thermostat_clamp(110, 10, 60, 40, 150, 4)),
            (vec![90, 20, 25, 50, 130, 6], eval_dev_thermostat_clamp(90, 20, 25, 50, 130, 6)),
            (vec![70, 15, 15, 50, 100, 3], eval_dev_thermostat_clamp(70, 15, 15, 50, 100, 3)),
            (vec![temp, cool_step, heat_step, lo_bound, hi_bound, ticks], exp),
        ];
        tasks.push(EgglogTask {
            task_id: format!("dev_thermostat_clamp_{idx:02}"),
            split: split.into(),
            family: "dev_thermostat_clamp".into(),
            prompt: format!(
                "Simulate bounded thermostat chamber temperature over discrete ticks (exact integer).\n\
                 Given integer inputs: temp, cool_step, heat_step, lo_bound, hi_bound, ticks.\n\
                 Rule: Start cur = temp. Repeat ticks times: update cur = min(max(cur - cool_step + heat_step, lo_bound), hi_bound). Return cur.\n\
                 Public check 1: temp = {}, cool_step = {}, heat_step = {}, lo_bound = {}, hi_bound = {}, ticks = {} => {c1o}\n\
                 Public check 2: temp = {}, cool_step = {}, heat_step = {}, lo_bound = {}, hi_bound = {}, ticks = {} => {c2o}\n\
                 Target query: temp = {temp}, cool_step = {cool_step}, heat_step = {heat_step}, lo_bound = {lo_bound}, hi_bound = {hi_bound}, ticks = {ticks}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            hidden_vm_tests: hidden,
            reference_dsl: "cur = temp\n    for i in 0..ticks {\n        cur = min(max(cur - cool_step + heat_step, lo_bound), hi_bound)\n    }\n    return cur\n}".into(),
        });
    }

    tasks
}

// --- 3 Strictly Unseen Compositional EVAL Families (`3 x 12 = 36` tasks, `180` hidden VM tests) ---

fn eval_cloud_burst_invoice(
    gpu_hrs: i64,
    free_hrs: i64,
    burst_cut: i64,
    rate_std: i64,
    rate_burst: i64,
    sla_pct: i64,
) -> i64 {
    let billable = (gpu_hrs - free_hrs).max(0);
    let std_cost = billable.min(burst_cut) * rate_std;
    let burst_cost = (billable - burst_cut).max(0) * rate_burst;
    let sub = std_cost + burst_cost;
    sub - (sub * sla_pct) / 100
}

fn eval_cargo_vessel_tariff(
    crates: i64,
    slot_cap: i64,
    crate_kg: i64,
    tare_kg: i64,
    rate_kg: i64,
    dock_fee: i64,
    duty_pct: i64,
) -> i64 {
    let containers = (crates + slot_cap - 1) / slot_cap;
    let gross_kg = crates * crate_kg + containers * tare_kg;
    let raw_cost = gross_kg * rate_kg + containers * dock_fee;
    raw_cost - (raw_cost * duty_pct) / 100
}

fn eval_grid_battery_dispatch(
    kwh: i64,
    free_kwh: i64,
    tier_lim: i64,
    lo_rate: i64,
    hi_rate: i64,
    min_bill: i64,
    max_bill: i64,
) -> i64 {
    let net_kwh = (kwh - free_kwh).max(0);
    let t1 = net_kwh.min(tier_lim) * lo_rate;
    let t2 = (net_kwh - tier_lim).max(0) * hi_rate;
    let bill = t1 + t2;
    bill.max(min_bill).min(max_bill)
}

pub fn build_eval_suite(seed: u64) -> Vec<EgglogTask> {
    let mut rng = SplitMix64::new(seed ^ 0xE7A1_2026_1128_0002);
    let mut tasks = Vec::with_capacity(36);

    for idx in 0..12usize {
        // Family 1: eval_cloud_burst_invoice (6 params)
        let free_hrs = rng.range_i64(45, 130);
        let burst_cut = rng.range_i64(160, 420);
        let gpu_hrs = free_hrs + burst_cut + rng.range_i64(95, 680);
        let rate_std = rng.range_i64(13, 33);
        let rate_burst = rate_std + rng.range_i64(11, 29);
        let sla_pct = rng.range_i64(7, 23);
        let exp =
            eval_cloud_burst_invoice(gpu_hrs, free_hrs, burst_cut, rate_std, rate_burst, sla_pct);
        let c1 = (100, 20, 50, 10, 20, 10);
        let c1o = eval_cloud_burst_invoice(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (15, 20, 40, 10, 25, 15);
        let c2o = eval_cloud_burst_invoice(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        let h_below = (free_hrs - 15).max(1);
        let h_mid = free_hrs + (burst_cut / 2);
        let h_odd = free_hrs + burst_cut + 37 + (idx as i64);
        let hidden = vec![
            (
                vec![h_below, free_hrs, burst_cut, rate_std, rate_burst, sla_pct],
                eval_cloud_burst_invoice(h_below, free_hrs, burst_cut, rate_std, rate_burst, sla_pct),
            ),
            (
                vec![h_mid, free_hrs, burst_cut, rate_std, rate_burst, 13],
                eval_cloud_burst_invoice(h_mid, free_hrs, burst_cut, rate_std, rate_burst, 13),
            ),
            (
                vec![h_odd, free_hrs, burst_cut, rate_std, rate_burst, 17],
                eval_cloud_burst_invoice(h_odd, free_hrs, burst_cut, rate_std, rate_burst, 17),
            ),
            (
                vec![free_hrs, free_hrs, burst_cut, rate_std, rate_burst, 9],
                eval_cloud_burst_invoice(free_hrs, free_hrs, burst_cut, rate_std, rate_burst, 9),
            ),
            (
                vec![gpu_hrs, free_hrs, burst_cut, rate_std, rate_burst, sla_pct],
                exp,
            ),
        ];
        tasks.push(EgglogTask {
            task_id: format!("eval_cloud_burst_{idx:02}"),
            split: "held_out_eval".into(),
            family: "eval_cloud_burst_invoice".into(),
            prompt: format!(
                "Compute monthly cloud GPU burst invoice with free allowance and SLA credit (exact integer).\n\
                 Given integer inputs: gpu_hrs, free_hrs, burst_cut, rate_std, rate_burst, sla_pct.\n\
                 Rule: Compute billable = (if gpu_hrs > free_hrs {{ gpu_hrs - free_hrs }} else {{ 0 }}). Compute std_cost = min(billable, burst_cut) * rate_std and burst_cost = (if billable > burst_cut {{ billable - burst_cut }} else {{ 0 }}) * rate_burst. Let sub = std_cost + burst_cost, and return sub - (sub * sla_pct) / 100.\n\
                 Public check 1: gpu_hrs = {}, free_hrs = {}, burst_cut = {}, rate_std = {}, rate_burst = {}, sla_pct = {} => {c1o}\n\
                 Public check 2: gpu_hrs = {}, free_hrs = {}, burst_cut = {}, rate_std = {}, rate_burst = {}, sla_pct = {} => {c2o}\n\
                 Target query: gpu_hrs = {gpu_hrs}, free_hrs = {free_hrs}, burst_cut = {burst_cut}, rate_std = {rate_std}, rate_burst = {rate_burst}, sla_pct = {sla_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            hidden_vm_tests: hidden,
            reference_dsl: "billable = max(0, gpu_hrs - free_hrs)\n    std_cost = min(billable, burst_cut) * rate_std\n    burst_cost = max(0, billable - burst_cut) * rate_burst\n    sub = std_cost + burst_cost\n    return sub - (sub * sla_pct) / 100\n}".into(),
        });

        // Family 2: eval_cargo_vessel_tariff (7 params)
        let slot_cap = rng.range_i64(13, 35);
        let crates = rng.range_i64(135, 740);
        let crate_kg = rng.range_i64(11, 31);
        let tare_kg = rng.range_i64(115, 360);
        let rate_kg = rng.range_i64(3, 11);
        let dock_fee = rng.range_i64(140, 490);
        let duty_pct = rng.range_i64(7, 23);
        let exp = eval_cargo_vessel_tariff(
            crates, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, duty_pct,
        );
        let c1 = (11, 5, 4, 10, 2, 15, 10);
        let c1o = eval_cargo_vessel_tariff(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (10, 5, 6, 10, 3, 20, 15);
        let c2o = eval_cargo_vessel_tariff(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        let exact_mult = slot_cap * 4;
        let non_mult = slot_cap * 3 + 1;
        let odd_cr = slot_cap * 5 + 3;
        let hidden = vec![
            (
                vec![exact_mult, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, 13],
                eval_cargo_vessel_tariff(exact_mult, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, 13),
            ),
            (
                vec![non_mult, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, 17],
                eval_cargo_vessel_tariff(non_mult, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, 17),
            ),
            (
                vec![odd_cr, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, 11],
                eval_cargo_vessel_tariff(odd_cr, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, 11),
            ),
            (
                vec![1, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, 19],
                eval_cargo_vessel_tariff(1, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, 19),
            ),
            (
                vec![crates, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, duty_pct],
                exp,
            ),
        ];
        tasks.push(EgglogTask {
            task_id: format!("eval_cargo_vessel_{idx:02}"),
            split: "held_out_eval".into(),
            family: "eval_cargo_vessel_tariff".into(),
            prompt: format!(
                "Compute cargo vessel container tariff after port duty credit (exact integer).\n\
                 Given integer inputs: crates, slot_cap, crate_kg, tare_kg, rate_kg, dock_fee, duty_pct.\n\
                 Rule: Compute containers = (crates + slot_cap - 1) / slot_cap (ceiling integer division). Compute gross_kg = crates * crate_kg + containers * tare_kg. Compute raw_cost = gross_kg * rate_kg + containers * dock_fee. Return raw_cost - (raw_cost * duty_pct) / 100.\n\
                 Public check 1: crates = {}, slot_cap = {}, crate_kg = {}, tare_kg = {}, rate_kg = {}, dock_fee = {}, duty_pct = {} => {c1o}\n\
                 Public check 2: crates = {}, slot_cap = {}, crate_kg = {}, tare_kg = {}, rate_kg = {}, dock_fee = {}, duty_pct = {} => {c2o}\n\
                 Target query: crates = {crates}, slot_cap = {slot_cap}, crate_kg = {crate_kg}, tare_kg = {tare_kg}, rate_kg = {rate_kg}, dock_fee = {dock_fee}, duty_pct = {duty_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6
            ),
            expected_answer: exp,
            hidden_vm_tests: hidden,
            reference_dsl: "containers = (crates + slot_cap - 1) / slot_cap\n    gross_kg = crates * crate_kg + containers * tare_kg\n    raw_cost = gross_kg * rate_kg + containers * dock_fee\n    return raw_cost - (raw_cost * duty_pct) / 100\n}".into(),
        });

        // Family 3: eval_grid_battery_dispatch (7 params, explicit branch phrasing + clamp!)
        let free_kwh = rng.range_i64(50, 140);
        let tier_lim = rng.range_i64(180, 420);
        let kwh = free_kwh + tier_lim + rng.range_i64(80, 520);
        let lo_rate = rng.range_i64(9, 21);
        let hi_rate = lo_rate + rng.range_i64(10, 24);
        let raw_bill = eval_grid_battery_dispatch(
            kwh,
            free_kwh,
            tier_lim,
            lo_rate,
            hi_rate,
            0,
            i64::MAX / 4,
        );
        let min_bill = rng.range_i64(350, 900);
        let max_bill = if idx % 2 == 0 {
            (raw_bill - rng.range_i64(200, 1_500)).max(min_bill + 200)
        } else {
            raw_bill + rng.range_i64(400, 2_500)
        };
        let exp = eval_grid_battery_dispatch(
            kwh, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill,
        );
        let c1 = (120, 20, 60, 10, 20, 200, 1500);
        let c1o = eval_grid_battery_dispatch(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (10, 20, 60, 10, 20, 200, 1500);
        let c2o = eval_grid_battery_dispatch(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        let k_low = (free_kwh - 20).max(1);
        let k_mid = free_kwh + tier_lim / 2;
        let k_high = free_kwh + tier_lim * 3;
        let hidden = vec![
            (
                vec![k_low, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill],
                eval_grid_battery_dispatch(k_low, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill),
            ),
            (
                vec![k_mid, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill],
                eval_grid_battery_dispatch(k_mid, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill),
            ),
            (
                vec![k_high, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill],
                eval_grid_battery_dispatch(k_high, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill),
            ),
            (
                vec![free_kwh, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill],
                eval_grid_battery_dispatch(free_kwh, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill),
            ),
            (
                vec![kwh, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill],
                exp,
            ),
        ];
        tasks.push(EgglogTask {
            task_id: format!("eval_grid_battery_{idx:02}"),
            split: "held_out_eval".into(),
            family: "eval_grid_battery_dispatch".into(),
            prompt: format!(
                "Compute bounded two-tier grid battery dispatch charge (exact integer).\n\
                 Given integer inputs: kwh, free_kwh, tier_lim, lo_rate, hi_rate, min_bill, max_bill.\n\
                 Rule: Compute net_kwh = (if kwh > free_kwh {{ kwh - free_kwh }} else {{ 0 }}). Compute t1 = min(net_kwh, tier_lim) * lo_rate and t2 = (if net_kwh > tier_lim {{ net_kwh - tier_lim }} else {{ 0 }}) * hi_rate. Let bill = t1 + t2. Return min(max(bill, min_bill), max_bill).\n\
                 Public check 1: kwh = {}, free_kwh = {}, tier_lim = {}, lo_rate = {}, hi_rate = {}, min_bill = {}, max_bill = {} => {c1o}\n\
                 Public check 2: kwh = {}, free_kwh = {}, tier_lim = {}, lo_rate = {}, hi_rate = {}, min_bill = {}, max_bill = {} => {c2o}\n\
                 Target query: kwh = {kwh}, free_kwh = {free_kwh}, tier_lim = {tier_lim}, lo_rate = {lo_rate}, hi_rate = {hi_rate}, min_bill = {min_bill}, max_bill = {max_bill}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6
            ),
            expected_answer: exp,
            hidden_vm_tests: hidden,
            reference_dsl: "net_kwh = max(0, kwh - free_kwh)\n    t1 = min(net_kwh, tier_lim) * lo_rate\n    t2 = max(0, net_kwh - tier_lim) * hi_rate\n    bill = t1 + t2\n    return clamp(bill, min_bill, max_bill)\n}".into(),
        });
    }

    tasks
}

pub(crate) fn verify_bytecode_on_checks(
    prog: &SkillBytecodeProgram,
    checks: &[(Vec<i64>, i64)],
) -> (bool, Option<String>) {
    if checks.is_empty() {
        return (false, Some("no_public_checks".into()));
    }
    for (idx, (raw_args, want)) in checks.iter().enumerate() {
        let args: Vec<SkillValue> = raw_args.iter().copied().map(SkillValue::Int).collect();
        if let Err(e) = validate_preconditions(&prog.schema, &args) {
            return (false, Some(format!("precondition_err_chk{idx}:{e}")));
        }
        match execute_bytecode(prog, &args, true) {
            Ok((got, _)) => {
                if got != *want {
                    return (false, Some(format!("check_{idx}_mismatch:got={got},want={want}")));
                }
            }
            Err(e) => return (false, Some(format!("vm_err_chk{idx}:{e}"))),
        }
    }
    (true, None)
}

pub(crate) fn eval_hidden_vm_tests(prog: &SkillBytecodeProgram, hidden: &[(Vec<i64>, i64)]) -> (usize, usize) {
    let mut pass = 0usize;
    for (raw_args, want) in hidden {
        let args: Vec<SkillValue> = raw_args.iter().copied().map(SkillValue::Int).collect();
        if validate_preconditions(&prog.schema, &args).is_ok()
            && let Ok((got, _)) = execute_bytecode(prog, &args, true)
            && got == *want
        {
            pass += 1;
        }
    }
    (pass, hidden.len())
}

/// Programmatic hygiene gate proving `0%` overlap between DEV and HELD-OUT suites AND verifying
/// every reference DSL passes 100% of public checks, target answers, and all `180/180` hidden VM tests.
pub fn verify_egglog_suite_hygiene(
    dev_tasks: &[EgglogTask],
    eval_tasks: &[EgglogTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
) -> Result<Value> {
    let dev_fams: BTreeSet<&str> = dev_tasks.iter().map(|t| t.family.as_str()).collect();
    let eval_fams: BTreeSet<&str> = eval_tasks.iter().map(|t| t.family.as_str()).collect();
    if dev_fams.intersection(&eval_fams).next().is_some() {
        bail!("DEV/EVAL family overlap detected");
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
    let mut dev_sigs: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut eval_sigs: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut total_eval_hidden_tests = 0usize;

    for (label, list, sigs) in [
        ("dev", dev_tasks, &mut dev_sigs),
        ("eval", eval_tasks, &mut eval_sigs),
    ] {
        for task in list {
            let parsed = parse_prompt_problem(&task.prompt)
                .ok_or_else(|| anyhow::anyhow!("failed to parse prompt {}", task.task_id))?;
            sigs.insert(parsed.param_names.clone());
            let full_dsl = format!(
                "fn solve({}) {{\n    {}",
                parsed.param_names.join(", "),
                task.reference_dsl
            );
            let ast = parse_dsl_program(&full_dsl)
                .map_err(|e| anyhow::anyhow!("parse ref DSL {label}/{}: {e}", task.task_id))?;
            let prog = compile_ast_to_bytecode(&ast, &parsed.param_names, &task.task_id, &BTreeMap::new(), false)
                .map_err(|e| anyhow::anyhow!("compile ref DSL {label}/{}: {e}", task.task_id))?;
            let (ok, err) = verify_bytecode_on_checks(&prog, &parsed.public_checks);
            if !ok {
                bail!("ref DSL failed public checks {label}/{}: {err:?}", task.task_id);
            }
            let tvals: Vec<SkillValue> = parsed.target_args.iter().copied().map(SkillValue::Int).collect();
            let (got, _) = execute_bytecode(&prog, &tvals, true)
                .map_err(|e| anyhow::anyhow!("ref DSL target exec {label}/{}: {e}", task.task_id))?;
            if got != task.expected_answer {
                bail!("ref DSL target mismatch {label}/{}: got={got} want={}", task.task_id, task.expected_answer);
            }
            let (hp, ht) = eval_hidden_vm_tests(&prog, &task.hidden_vm_tests);
            if hp != ht {
                bail!("ref DSL hidden VM mismatch {label}/{}: {hp}/{ht}", task.task_id);
            }
            if label == "eval" {
                total_eval_hidden_tests += ht;
            }
        }
    }
    if dev_sigs.intersection(&eval_sigs).next().is_some() {
        bail!("DEV/EVAL parameter signature overlap detected");
    }
    let dev_ret_p: BTreeSet<&str> = dev_ret.iter().map(|p| p.prompt.as_str()).collect();
    let eval_ret_p: BTreeSet<&str> = eval_ret.iter().map(|p| p.prompt.as_str()).collect();
    if dev_ret_p.intersection(&eval_ret_p).next().is_some() {
        bail!("DEV/EVAL retention probe overlap detected");
    }

    Ok(json!({
        "dev_families_count": dev_fams.len(),
        "dev_families": dev_fams.into_iter().collect::<Vec<_>>(),
        "dev_total_tasks": dev_tasks.len(),
        "dev_train_tasks": dev_tasks.iter().filter(|t| t.split == "dev_train").count(),
        "dev_val_tasks": dev_tasks.iter().filter(|t| t.split == "dev_val").count(),
        "eval_families_count": eval_fams.len(),
        "eval_families": eval_fams.into_iter().collect::<Vec<_>>(),
        "eval_total_tasks": eval_tasks.len(),
        "eval_hidden_vm_tests_total": total_eval_hidden_tests,
        "dev_retention_anchors": dev_ret.len(),
        "eval_retention_probes": eval_ret.len(),
        "dev_eval_family_overlap": 0,
        "dev_eval_param_signature_overlap": 0,
        "dev_eval_prompt_overlap": 0,
        "dev_eval_retention_overlap": 0,
        "all_reference_dsl_verified": true,
        "suite_digest_sha256": sha256_bytes(
            format!("{dev_tasks:?}|{eval_tasks:?}|{dev_ret:?}|{eval_ret:?}").as_bytes()
        ),
    }))
}

/// Build the flat Rust-DSL synthesis prompt augmented ONLY with auto-discovered DEV `Gen-6`
/// Egglog subroutines (`eg_lib_0`, `eg_lib_1`, ...). Zero knowledge of EVAL families!
pub fn build_gen6_library_synthesis_prompt(
    task_prompt: &str,
    subroutines: &[Gen6Subroutine],
    variant: usize,
    repair_feedback: Option<(&str, &str)>,
) -> String {
    if subroutines.is_empty() {
        return build_synthesis_chat_prompt(task_prompt, variant, repair_feedback);
    }
    let mut lib_lines = String::from(
        "Auto-discovered Egglog verified library helpers (callable directly inside fn solve):\n",
    );
    for s in subroutines {
        lib_lines.push_str(&format!(
            "- {}({}) = {}\n",
            s.name,
            s.params.join(", "),
            s.body_dsl
        ));
    }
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
            "User: Fix your previous integer function body so it compiles and passes all public checks. You may call the verified helpers below or standard `+ - * / %`, `min`, `max`, `clamp`, `abs`, `if/else`, `for i in 0..n`. Do NOT assign constants to input parameters.\n\n{lib_lines}\nTask:\n{task_prompt}\n\nYour previous attempt:\n```dsl\n{prev_dsl}\n```\nFailure observed on public checks / compiler:\n{err_msg}\n\nOutput ONLY the corrected function body.\n\nAssistant: <think></think>\n```dsl\n{fn_prefix}"
        );
    }
    let guidance = if variant == 0 {
        "Translate the rule into a concise `fn solve(...)` body. Reuse the verified Egglog library helpers below whenever they match a sub-calculation (using plain flat Rust-DSL syntax), alongside `+ - * / %`, `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `if/else`, and `for i in 0..n`. Do NOT assign constants to input parameters."
    } else {
        "Write a clean step-by-step `fn solve(...)` body using the verified helpers below or standard integer ops `+ - * / %`, `min`, `max`, `clamp`, `if/else`, ending with `return ...`."
    };
    format!(
        "User: {guidance}\n\n{lib_lines}\nTask:\n{task_prompt}\n\nAssistant: <think></think>\n```dsl\n{fn_prefix}"
    )
}

pub type PairedVmBenchCase<'a> = (
    &'a SkillBytecodeProgram,
    &'a SkillBytecodeProgram,
    &'a [(Vec<i64>, i64)],
);

type PreppedVmBenchCase<'a> = (
    &'a SkillBytecodeProgram,
    &'a SkillBytecodeProgram,
    Vec<(Vec<SkillValue>, i64)>,
);

/// Benchmark CPU VM execution throughput of `gen5_progs` vs `gen6_progs` over paired hidden tests.
pub fn benchmark_vm_speedup(
    paired_progs_and_tests: &[PairedVmBenchCase<'_>],
    rounds: usize,
) -> (f64, f64, f64, usize, usize) {
    let mut prepped: Vec<PreppedVmBenchCase<'_>> =
        Vec::with_capacity(paired_progs_and_tests.len());
    for (p5, p6, tests) in paired_progs_and_tests {
        let tv: Vec<(Vec<SkillValue>, i64)> = tests
            .iter()
            .map(|(args, want)| (args.iter().copied().map(SkillValue::Int).collect(), *want))
            .collect();
        prepped.push((*p5, *p6, tv));
    }

    // Exact semantic preservation check on 100% of paired tests first
    let mut exact_matches = 0usize;
    let mut total_tests = 0usize;
    for (p5, p6, tv) in &prepped {
        for (args, want) in tv {
            total_tests += 1;
            if let (Ok((g5, _)), Ok((g6, _))) = (
                execute_bytecode(p5, args, true),
                execute_bytecode(p6, args, true),
            ) && g5 == *want
                && g6 == g5
            {
                exact_matches += 1;
            }
        }
    }

    // Warmup
    let mut sink = 0i64;
    for (p5, p6, tv) in &prepped {
        for (args, _) in tv {
            if let Ok((v, _)) = execute_bytecode(p5, args, true) {
                sink = sink.wrapping_add(v);
            }
            if let Ok((v, _)) = execute_bytecode(p6, args, true) {
                sink = sink.wrapping_add(v);
            }
        }
    }

    let t5 = Instant::now();
    for _ in 0..rounds {
        for (p5, _, tv) in &prepped {
            for (args, _) in tv {
                if let Ok((v, _)) = execute_bytecode(p5, args, true) {
                    sink = sink.wrapping_add(v);
                }
            }
        }
    }
    let dt5_us = t5.elapsed().as_secs_f64() * 1e6;

    let t6 = Instant::now();
    for _ in 0..rounds {
        for (_, p6, tv) in &prepped {
            for (args, _) in tv {
                if let Ok((v, _)) = execute_bytecode(p6, args, true) {
                    sink = sink.wrapping_add(v);
                }
            }
        }
    }
    let dt6_us = t6.elapsed().as_secs_f64() * 1e6;
    std::hint::black_box(sink);

    let total_execs = (total_tests * rounds).max(1) as f64;
    let us_per_5 = dt5_us / total_execs;
    let us_per_6 = dt6_us / total_execs;
    let speedup = if dt6_us > 1e-9 { dt5_us / dt6_us } else { 1.0 };
    (us_per_5, us_per_6, speedup, exact_matches, total_tests)
}

// ---------------------------------------------------------------------------
// Exact f64 Linear Algebra Helpers for Track 2 Sleep Consolidation
// ---------------------------------------------------------------------------

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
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
                    bail!("Cholesky failed: not SPD at diag {i} (sum={sum:.3e})");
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

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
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
    let mut captured = 0.0_f64;
    for _ in 0..max_rank.min(dim) {
        let mut best_idx = None;
        let mut best_ns = 0.0_f64;
        for (idx, r) in residuals.iter().enumerate() {
            let ns: f64 = r.iter().map(|&v| v * v).sum();
            if ns > best_ns {
                best_ns = ns;
                best_idx = Some(idx);
            }
        }
        if best_ns <= 1e-12 {
            break;
        }
        let idx = best_idx.unwrap();
        let inv = 1.0 / best_ns.sqrt();
        let mut u: Vec<f64> = residuals[idx].iter().map(|&v| v * inv).collect();
        for b in &basis {
            let dot: f64 = u.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            for j in 0..dim {
                u[j] -= dot * b[j];
            }
        }
        let uns: f64 = u.iter().map(|&v| v * v).sum();
        if uns <= 1e-12 {
            break;
        }
        let uinv = 1.0 / uns.sqrt();
        for v in &mut u {
            *v *= uinv;
        }
        for r in &mut residuals {
            let dot: f64 = r.iter().zip(u.iter()).map(|(&x, &y)| x * y).sum();
            captured += dot * dot;
            for j in 0..dim {
                r[j] -= dot * u[j];
            }
        }
        basis.push(u);
        if captured >= 0.999 * total_energy {
            break;
        }
    }
    basis
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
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

#[cfg(feature = "cuda")]
fn softmax_top_k_probs(logits: &[f32], target_tok: u32, top_k: usize) -> (Vec<(u32, f64)>, f64) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut exp_sum = 0.0_f64;
    for &v in logits {
        exp_sum += ((v as f64) - max_l).exp();
    }
    let inv_z = 1.0 / exp_sum.max(1e-30);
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

// ---------------------------------------------------------------------------
// Live GPU Execution Helpers (`#[cfg(feature = "cuda")]`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
pub(crate) const SYNTH_STOPS: [&str; 6] = [
    "```",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nTarget query",
];

#[cfg(feature = "cuda")]
pub(crate) fn retention_chat_prompt(prompt: &str) -> String {
    format!(
        "User: {prompt}\nDo not restate inputs or use LaTeX/markdown. Write 1-3 short plain arithmetic lines and finish immediately with `Final Answer: <integer>`.\n\nAssistant: <think></think>\nCalculation:\n"
    )
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub(crate) struct LiveSynthOutcome {
    pub(crate) passed_target: bool,
    pub(crate) first_try_passed: bool,
    pub(crate) hidden_vm_pass: usize,
    pub(crate) hidden_vm_total: usize,
    pub(crate) verified_ast: Option<Vec<DslStmt>>,
    pub(crate) verified_bytecode: Option<SkillBytecodeProgram>,
    pub(crate) ast_nodes: usize,
    pub(crate) bytecode_instrs: usize,
    pub(crate) lib_calls_used: usize,
    pub(crate) llm_calls: usize,
    pub(crate) generated_tokens: usize,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_single_task_live(
    solver: &mut Rwkv7GpuSolver,
    task: &EgglogTask,
    subroutines: &[Gen6Subroutine],
    lib_map: &BTreeMap<String, Gen6Subroutine>,
    use_egglog_opt: bool,
    sound_guards: bool,
    verify_after_rewrite: bool,
    max_candidates: usize,
    max_new_tokens: usize,
) -> Result<LiveSynthOutcome> {
    // Strictly zero ground-truth peeking: parse ONLY `task.prompt`!
    let parsed = parse_prompt_problem(&task.prompt)
        .ok_or_else(|| anyhow::anyhow!("cannot parse prompt for {}", task.task_id))?;

    let mut llm_calls = 0usize;
    let mut total_gen_toks = 0usize;
    let mut last_failure: Option<(String, String)> = None;
    let mut accepted: Option<(Vec<DslStmt>, SkillBytecodeProgram, usize, bool)> = None;

    for attempt in 0..max_candidates.max(1) {
        let repair = if attempt == 0 {
            None
        } else {
            last_failure.as_ref().map(|(p, e)| (p.as_str(), e.as_str()))
        };
        let chat_prompt = if subroutines.is_empty() {
            build_synthesis_chat_prompt(&task.prompt, attempt, repair)
        } else {
            build_gen6_library_synthesis_prompt(&task.prompt, subroutines, attempt, repair)
        };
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
                let lib_calls = raw_ast
                    .iter()
                    .map(|s| s.count_lib_calls(lib_map))
                    .sum::<usize>();
                // First verify raw parsed program on public checks (before unverified ablation rewrite
                // OR via Egglog-optimized bytecode when sound+verified!)
                if use_egglog_opt && !verify_after_rewrite {
                    // Ablation mode: verify initial candidate on public checks, then blindly apply
                    // UNGUARDED Egglog rewrite WITHOUT post-rewrite verification!
                    match compile_ast_to_bytecode(&raw_ast, &parsed.param_names, &task.task_id, lib_map, false) {
                        Ok(raw_prog) => {
                            let (ok, err) = verify_bytecode_on_checks(&raw_prog, &parsed.public_checks);
                            if ok {
                                let (ab_ast, _) = egglog_optimize_program(&raw_ast, &parsed.param_names, sound_guards);
                                match compile_ast_to_bytecode(&ab_ast, &parsed.param_names, &task.task_id, lib_map, true) {
                                    Ok(ab_prog) => {
                                        accepted = Some((ab_ast, ab_prog, lib_calls, attempt == 0));
                                        break;
                                    }
                                    Err(e) => {
                                        last_failure = Some((full_dsl, format!("ablation_compile_err:{e}")));
                                    }
                                }
                            } else {
                                last_failure = Some((full_dsl, err.unwrap_or_else(|| "check_failed".into())));
                            }
                        }
                        Err(e) => {
                            last_failure = Some((full_dsl, format!("compile_err:{e}")));
                        }
                    }
                } else {
                    // Expand any Gen-6 library calls, optionally Egglog-optimize, compile, and verify on public checks!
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
                    let (final_ast, compile_opt) = if use_egglog_opt {
                        let (opt, _) = egglog_optimize_program(&expanded_ast, &parsed.param_names, sound_guards);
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
                                // Retain folded AST (with Gen-6 library calls) for AST compression accounting
                                let stored_ast = if use_egglog_opt && !subroutines.is_empty() {
                                    let mut folded = final_ast.clone();
                                    for sub in subroutines {
                                        let (f, _) = fold_subroutine_in_stmts(&folded, sub);
                                        folded = f;
                                    }
                                    folded
                                } else {
                                    final_ast
                                };
                                accepted = Some((stored_ast, prog, lib_calls, attempt == 0));
                                break;
                            } else {
                                last_failure = Some((full_dsl, err.unwrap_or_else(|| "check_failed".into())));
                            }
                        }
                        Err(e) => {
                            last_failure = Some((full_dsl, format!("compile_err:{e}")));
                        }
                    }
                }
            }
            Err(e) => {
                last_failure = Some((full_dsl, format!("parse_err:{e}")));
            }
        }
    }

    if let Some((ast, prog, lib_calls, was_first_try)) = accepted {
        let tvals: Vec<SkillValue> = parsed.target_args.iter().copied().map(SkillValue::Int).collect();
        let passed_target = execute_bytecode(&prog, &tvals, true)
            .map(|(v, _)| v == task.expected_answer)
            .unwrap_or(false);
        let (hp, ht) = eval_hidden_vm_tests(&prog, &task.hidden_vm_tests);
        let ast_nodes = program_ast_nodes(&ast);
        let bytecode_instrs = prog.instructions.len();
        Ok(LiveSynthOutcome {
            passed_target,
            first_try_passed: was_first_try && passed_target,
            hidden_vm_pass: hp,
            hidden_vm_total: ht,
            verified_ast: Some(ast),
            verified_bytecode: Some(prog),
            ast_nodes,
            bytecode_instrs,
            lib_calls_used: lib_calls,
            llm_calls,
            generated_tokens: total_gen_toks,
        })
    } else {
        Ok(LiveSynthOutcome {
            passed_target: false,
            first_try_passed: false,
            hidden_vm_pass: 0,
            hidden_vm_total: task.hidden_vm_tests.len(),
            verified_ast: None,
            verified_bytecode: None,
            ast_nodes: 0,
            bytecode_instrs: 0,
            lib_calls_used: 0,
            llm_calls,
            generated_tokens: total_gen_toks,
        })
    }
}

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
pub(crate) fn eval_dev_val_and_ret(
    solver: &mut Rwkv7GpuSolver,
    dev_val_pairs: &[(String, String)],
    dev_ret: &[RetentionProbe],
    check_ret_accuracy: bool,
) -> Result<(f64, f64, usize)> {
    let mut dsl_sum = 0.0_f64;
    let mut dsl_toks = 0usize;
    for (p, target) in dev_val_pairs {
        let (ns, nt) = solver.teacher_forced_nll(p, target)?;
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
pub(crate) fn capture_birth_drift_probe_logits(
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

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn consolidate_grown_model_dev(
    solver: &mut Rwkv7GpuSolver,
    expert_layer_idx: usize,
    expert_idx: usize,
    expert_hidden_dim: usize,
    dev_train_pairs: &[(String, String)],
    dev_val_pairs: &[(String, String)],
    dev_ret: &[RetentionProbe],
    modified_lm_head_backups: &mut BTreeMap<u32, Vec<f32>>,
) -> Result<(usize, Value)> {
    let t0 = Instant::now();
    solver.set_init_state(None)?;

    let (base_val_nll, base_ret_nll, base_ret_pass) =
        eval_dev_val_and_ret(solver, dev_val_pairs, dev_ret, true)?;

    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let fn_w = solver.model().final_norm_weights().0.to_vec();

    let ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let synth_samples = capture_dev_token_samples(solver, dev_train_pairs)?;
    let ret_samples = capture_dev_token_samples(solver, &ret_pairs)?;
    if synth_samples.is_empty() {
        bail!("zero DEV synthesis token samples captured for sleep consolidation");
    }

    // 1. Fit sparse channel_mix expert router + DEV-prototype key_bf16 + nullspace-projected val_bf16
    let pos_norms: Vec<Vec<f32>> = synth_samples.iter().map(|s| s.norm_top.clone()).collect();
    let neg_norms: Vec<Vec<f32>> = ret_samples.iter().map(|s| s.norm_top.clone()).collect();
    let (router_w, router_bias, mean_gate_pos, mean_gate_neg) =
        fit_router_gate(&pos_norms, &neg_norms);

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
        let (gate, phi_raw) = compute_expert_phi(&s.norm_top);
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

    // Fast alpha sweep (NLL-gated on DEV-val + DEV-ret, then greedy retention verified on winner)
    let mut optimizer_updates = 0usize;
    let mut alpha_cands: Vec<(f64, f64, f64, Vec<u16>)> = Vec::new();
    let mut expert_search_log = Vec::new();
    for &alpha in &[0.10_f64, 0.35, 0.75, 1.50] {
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
        let (val_nll, ret_nll, _) = eval_dev_val_and_ret(solver, dev_val_pairs, dev_ret, false)?;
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
        let (_, _, ret_pass) = eval_dev_val_and_ret(solver, dev_val_pairs, dev_ret, true)?;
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

    // 2. Nullspace-orthogonal Woodbury/Cholesky `lm_head` updates (`2` matched rounds)
    let mut lm_head_total_frob = 0.0_f64;
    let mut lm_head_rounds_log = Vec::new();
    let mut cur_val_nll = best_val_after_exp;

    for round in 0..2usize {
        let post_synth = capture_dev_token_samples(solver, dev_train_pairs)?;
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

        // Save birth backup for any newly touched lm_head row + round-local backup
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

        let mut eta_cands: Vec<(f64, f64, f64)> = Vec::new();
        for &eta in &[0.25_f64, 0.60, 1.15, 2.00] {
            let scaled: Vec<(u32, Vec<f32>)> = unit_deltas
                .iter()
                .map(|(tok, d)| (*tok, d.iter().map(|&v| v * (eta as f32)).collect()))
                .collect();
            let _ = solver
                .model_mut()
                .apply_lm_head_rows_delta_bf16(&scaled)
                .map_err(|e| anyhow::anyhow!("apply trial lm_head delta: {e}"))?;
            let (val_nll, ret_nll, _) =
                eval_dev_val_and_ret(solver, dev_val_pairs, dev_ret, false)?;
            let ret_delta = ret_nll - base_ret_nll;
            if ret_delta <= 0.05 && val_nll < cur_val_nll - 1e-5 {
                eta_cands.push((val_nll, eta, ret_delta));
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

        eta_cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut committed = None;
        for (val_nll, eta, ret_delta) in eta_cands {
            let scaled: Vec<(u32, Vec<f32>)> = unit_deltas
                .iter()
                .map(|(tok, d)| (*tok, d.iter().map(|&v| v * (eta as f32)).collect()))
                .collect();
            let frob = solver
                .model_mut()
                .apply_lm_head_rows_delta_bf16(&scaled)
                .map_err(|e| anyhow::anyhow!("commit lm_head delta: {e}"))?;
            let (_, _, ret_pass) = eval_dev_val_and_ret(solver, dev_val_pairs, dev_ret, true)?;
            if ret_pass >= base_ret_pass {
                committed = Some((val_nll, eta, ret_delta, ret_pass, frob));
                break;
            }
            // Roll back if retention accuracy dropped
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

        if let Some((val_nll, eta, ret_delta, ret_pass, frob)) = committed {
            lm_head_total_frob = (lm_head_total_frob * lm_head_total_frob + frob * frob).sqrt();
            optimizer_updates += 1;
            cur_val_nll = val_nll;
            lm_head_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "retention_nullspace_rank": u_ret_h.len(),
                "selected_eta": eta,
                "dev_val_nll": val_nll,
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

    let diag = json!({
        "dev_train_pairs": dev_train_pairs.len(),
        "dev_train_captured_tokens": synth_samples.len(),
        "dev_ret_captured_tokens": ret_samples.len(),
        "base_dev_val_nll": base_val_nll,
        "base_dev_ret_nll": base_ret_nll,
        "base_dev_ret_pass": base_ret_pass,
        "final_dev_val_nll": cur_val_nll,
        "final_dev_val_nll_delta": cur_val_nll - base_val_nll,
        "expert_router_mean_gate_dev_synth": mean_gate_pos,
        "expert_router_mean_gate_dev_ret": mean_gate_neg,
        "expert_retention_nullspace_rank": u_ret_phi.len(),
        "expert_selected_alpha": best_alpha_exp,
        "expert_val_frobenius_norm": expert_val_frob,
        "expert_search": expert_search_log,
        "lm_head_delta_frobenius_norm": lm_head_total_frob,
        "lm_head_rounds": lm_head_rounds_log,
        "optimizer_updates": optimizer_updates,
        "consolidation_wall_sec": t0.elapsed().as_secs_f64(),
    });
    Ok((optimizer_updates, diag))
}

#[cfg(feature = "cuda")]
pub(crate) fn reset_grown_model_to_birth(
    solver: &mut Rwkv7GpuSolver,
    expert_layer_idx: usize,
    expert_idx: usize,
    expert_hidden_dim: usize,
    modified_lm_head_backups: &BTreeMap<u32, Vec<f32>>,
) -> Result<()> {
    let c = solver.model().config.hidden_size;
    let zero_router = vec![0.0_f32; c];
    let zero_val = vec![0u16; c * expert_hidden_dim];
    solver
        .model_mut()
        .update_channel_mix_expert(
            expert_layer_idx,
            expert_idx,
            &zero_router,
            0.0,
            None,
            &zero_val,
        )
        .map_err(|e| anyhow::anyhow!("reset expert to birth zero: {e}"))?;
    if !modified_lm_head_backups.is_empty() {
        let mut restore = Vec::with_capacity(modified_lm_head_backups.len());
        for (&tok, orig) in modified_lm_head_backups {
            let cur = solver
                .model()
                .lm_head_row_f32(tok)
                .map_err(|e| anyhow::anyhow!("read lm_head row {tok} during reset: {e}"))?;
            let diff: Vec<f32> = orig.iter().zip(cur.iter()).map(|(&o, &v)| o - v).collect();
            restore.push((tok, diff));
        }
        let _ = solver
            .model_mut()
            .apply_lm_head_rows_delta_bf16(&restore)
            .map_err(|e| anyhow::anyhow!("restore lm_head birth rows: {e}"))?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SleepArmSummary {
    pub(crate) arm_name: String,
    pub(crate) num_layers: usize,
    pub(crate) total_params: usize,
    pub(crate) grown_params: usize,
    pub(crate) optimizer_updates: usize,
    pub(crate) teacher_calls: usize,
    pub(crate) eval_total: usize,
    pub(crate) first_try_pass: usize,
    pub(crate) first_try_rate: f64,
    pub(crate) k_le_2_pass: usize,
    pub(crate) k_le_2_rate: f64,
    pub(crate) mean_verified_dsl_nll: f64,
    pub(crate) verified_dsl_perplexity: f64,
    pub(crate) total_eval_target_tokens: usize,
    pub(crate) retention_total: usize,
    pub(crate) retention_pass: usize,
    pub(crate) retention_rate: f64,
    pub(crate) solo_retention_regressions: usize,
    pub(crate) retention_mean_nll: f64,
    pub(crate) total_llm_calls: usize,
    pub(crate) wall_sec: f64,
}

#[cfg(feature = "cuda")]
pub(crate) struct SleepArmRaw {
    pub(crate) summary: SleepArmSummary,
    pub(crate) first_try_vec: Vec<bool>,
    pub(crate) k_le_2_vec: Vec<bool>,
    pub(crate) per_task_nll: Vec<f64>,
    pub(crate) ret_pass_vec: Vec<bool>,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_sleep_arm_live(
    arm_name: &str,
    solver: &mut Rwkv7GpuSolver,
    eval_tasks: &[EgglogTask],
    eval_ret: &[RetentionProbe],
    max_candidates: usize,
    max_new_tokens: usize,
    optimizer_updates: usize,
    base_ret_pass: Option<&[bool]>,
) -> Result<SleepArmRaw> {
    let t0 = Instant::now();
    let empty_lib = BTreeMap::new();
    let mut first_try_vec = Vec::with_capacity(eval_tasks.len());
    let mut k_le_2_vec = Vec::with_capacity(eval_tasks.len());
    let mut per_task_nll = Vec::with_capacity(eval_tasks.len());
    let mut total_llm_calls = 0usize;
    let mut total_nll_sum = 0.0_f64;
    let mut total_nll_toks = 0usize;

    for task in eval_tasks {
        let out = synthesize_single_task_live(
            solver,
            task,
            &[],
            &empty_lib,
            false,
            true,
            true,
            max_candidates,
            max_new_tokens,
        )?;
        total_llm_calls += out.llm_calls;
        first_try_vec.push(out.first_try_passed);
        k_le_2_vec.push(out.passed_target);

        // Post-hoc teacher-forced NLL on `reference_dsl` (strictly independent of generation)
        let tf_prompt = build_synthesis_chat_prompt(&task.prompt, 0, None);
        let (ns, nt) = solver.teacher_forced_nll(&tf_prompt, &task.reference_dsl)?;
        per_task_nll.push(if nt > 0 { ns / (nt as f64) } else { 0.0 });
        total_nll_sum += ns;
        total_nll_toks += nt;
    }

    let mut ret_pass_vec = Vec::with_capacity(eval_ret.len());
    let mut ret_nll_sum = 0.0_f64;
    let mut ret_nll_toks = 0usize;
    for probe in eval_ret {
        let out = solver.solve(&probe.prompt)?;
        total_llm_calls += 1;
        ret_pass_vec.push(out.parsed_answer == Some(probe.expected_answer));
        let rp = retention_chat_prompt(&probe.prompt);
        let (ns, nt) = solver.teacher_forced_nll(&rp, &probe.reference_completion)?;
        ret_nll_sum += ns;
        ret_nll_toks += nt;
    }

    let first_try_pass = first_try_vec.iter().filter(|&&b| b).count();
    let k_le_2_pass = k_le_2_vec.iter().filter(|&&b| b).count();
    let retention_pass = ret_pass_vec.iter().filter(|&&b| b).count();
    let solo_retention_regressions = match base_ret_pass {
        Some(base) => base
            .iter()
            .zip(ret_pass_vec.iter())
            .filter(|&(&b, &c)| b && !c)
            .count(),
        None => 0,
    };
    let mean_nll = if total_nll_toks > 0 {
        total_nll_sum / (total_nll_toks as f64)
    } else {
        0.0
    };
    let ret_mean_nll = if ret_nll_toks > 0 {
        ret_nll_sum / (ret_nll_toks as f64)
    } else {
        0.0
    };

    let model = solver.model();
    let summary = SleepArmSummary {
        arm_name: arm_name.to_string(),
        num_layers: model.num_layers(),
        total_params: model.total_param_count(),
        grown_params: model.grown_param_count(),
        optimizer_updates,
        teacher_calls: 0,
        eval_total: eval_tasks.len(),
        first_try_pass,
        first_try_rate: first_try_pass as f64 / (eval_tasks.len().max(1) as f64),
        k_le_2_pass,
        k_le_2_rate: k_le_2_pass as f64 / (eval_tasks.len().max(1) as f64),
        mean_verified_dsl_nll: mean_nll,
        verified_dsl_perplexity: mean_nll.exp(),
        total_eval_target_tokens: total_nll_toks,
        retention_total: eval_ret.len(),
        retention_pass,
        retention_rate: retention_pass as f64 / (eval_ret.len().max(1) as f64),
        solo_retention_regressions,
        retention_mean_nll: ret_mean_nll,
        total_llm_calls,
        wall_sec: t0.elapsed().as_secs_f64(),
    };
    Ok(SleepArmRaw {
        summary,
        first_try_vec,
        k_le_2_vec,
        per_task_nll,
        ret_pass_vec,
    })
}

// ---------------------------------------------------------------------------
// Main Live Benchmark Entry Point (`rsi-run egglog-skills --enable-experiment`)
// ---------------------------------------------------------------------------

pub fn run_egglog_skills(cfg: &EgglogSkillsConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "egglog_skills_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "egglog_skills_root")?;

    let dev_tasks = build_dev_suite(cfg.seed);
    let eval_tasks = build_eval_suite(cfg.seed);
    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();
    let hygiene = verify_egglog_suite_hygiene(&dev_tasks, &eval_tasks, &dev_ret, &eval_ret)?;

    #[cfg(not(feature = "cuda"))]
    {
        let _ = hygiene;
        bail!("rsi-run egglog-skills --enable-experiment requires `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let t_total = Instant::now();
        let rwkv_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!("--rwkv7-dir <PATH> is required for live Wave E2 GPU execution")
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
        // TRACK 1: Live Gen-5 DEV Synthesis -> Egglog Saturation & Anti-Unification
        //          -> Gen-6 Compressed Skill Library + 4 Live Eval Arms (`N=36`, `180` VM tests)
        // ===================================================================
        let t_track1 = Instant::now();
        let empty_lib = BTreeMap::new();

        // Step 1: Live RWKV-7 synthesizes verified Gen-5 flat Rust-DSL programs on all 18 DEV tasks
        let t_dev_synth = Instant::now();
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

        // Build canonical 1-skill-per-DEV-family Gen-5 library from live verified DEV programs
        struct DevFamilySkill {
            family: String,
            params: Vec<String>,
            ast: Vec<DslStmt>,
            prog: SkillBytecodeProgram,
            hidden_tests: Vec<(Vec<i64>, i64)>,
        }
        let mut gen5_family_skills: Vec<DevFamilySkill> = Vec::new();
        let mut seen_fams: BTreeSet<String> = BTreeSet::new();
        for (task, params, ast, prog) in &dev_verified_train {
            if seen_fams.insert(task.family.clone()) {
                gen5_family_skills.push(DevFamilySkill {
                    family: task.family.clone(),
                    params: params.clone(),
                    ast: ast.clone(),
                    prog: prog.clone(),
                    hidden_tests: task.hidden_vm_tests.clone(),
                });
            }
        }
        // Step 2: Joint Egglog Saturation + Cross-Skill E-Class Anti-Unification (`Gen-5 -> Gen-6`)
        let t_egglog_cpu = Instant::now();
        let dev_lib_inputs: Vec<(String, Vec<String>, Vec<DslStmt>)> = gen5_family_skills
            .iter()
            .map(|s| (s.family.clone(), s.params.clone(), s.ast.clone()))
            .collect();
        let (gen6_subroutines, gen6_compressed_asts, dev_sat_stats) =
            saturate_and_extract_gen6_library(&dev_lib_inputs, 4);
        let gen6_lib_map: BTreeMap<String, Gen6Subroutine> = gen6_subroutines
            .iter()
            .map(|s| (s.name.clone(), s.clone()))
            .collect();

        // Compile Gen-6 DEV skills & verify 100% hidden-test semantic preservation + VM speedup
        let mut gen5_dev_ast_nodes = 0usize;
        let mut gen6_dev_callsite_ast_nodes = 0usize;
        let mut gen5_dev_bc_instrs = 0usize;
        let mut gen6_dev_bc_instrs = 0usize;
        let mut gen6_dev_progs: Vec<SkillBytecodeProgram> = Vec::with_capacity(gen5_family_skills.len());
        for (sk, comp_ast) in gen5_family_skills.iter().zip(gen6_compressed_asts.iter()) {
            gen5_dev_ast_nodes += program_ast_nodes(&sk.ast);
            gen6_dev_callsite_ast_nodes += program_ast_nodes(comp_ast);
            gen5_dev_bc_instrs += sk.prog.instructions.len();
            let comp_prog =
                compile_ast_to_bytecode(comp_ast, &sk.params, &sk.family, &gen6_lib_map, true)
                    .map_err(|e| anyhow::anyhow!("compile Gen-6 DEV skill {}: {e}", sk.family))?;
            gen6_dev_bc_instrs += comp_prog.instructions.len();
            gen6_dev_progs.push(comp_prog);
        }
        let gen6_defs_ast_nodes: usize = gen6_subroutines.iter().map(|s| s.body_ast_nodes).sum();
        let gen6_dev_total_ast_nodes = gen6_dev_callsite_ast_nodes + gen6_defs_ast_nodes;
        let dev_pairs: Vec<PairedVmBenchCase<'_>> = gen5_family_skills
            .iter()
            .zip(gen6_dev_progs.iter())
            .map(|(sk, p6)| (&sk.prog, p6, sk.hidden_tests.as_slice()))
            .collect();
        let (dev_vm_us_gen5, dev_vm_us_gen6, dev_vm_speedup_x, dev_vm_exact, dev_vm_total) =
            benchmark_vm_speedup(&dev_pairs, 5_000);
        let egglog_cpu_sec = t_egglog_cpu.elapsed().as_secs_f64();

        // Step 3: 4 Live Arms on `N_eval = 36` strictly unseen compositional tasks (`0` memoization, `0` GT peeking)
        // Arm 1: `arm_e2_rwkv7_raw_greedy`
        let t_a1 = Instant::now();
        let mut a1_pass = Vec::with_capacity(eval_tasks.len());
        let mut a1_calls = 0usize;
        for task in &eval_tasks {
            let out = solver.solve(&task.prompt)?;
            a1_calls += 1;
            a1_pass.push(out.parsed_answer == Some(task.expected_answer));
        }
        let a1_wall = t_a1.elapsed().as_secs_f64();
        let a1_pass_cnt = a1_pass.iter().filter(|&&b| b).count();

        // Arm 2: `arm_e2_gen5_flat_skills`
        let t_a2 = Instant::now();
        let mut a2_outcomes = Vec::with_capacity(eval_tasks.len());
        for task in &eval_tasks {
            a2_outcomes.push(synthesize_single_task_live(
                &mut solver,
                task,
                &[],
                &empty_lib,
                false,
                true,
                true,
                cfg.max_candidates,
                cfg.max_new_tokens,
            )?);
        }
        let a2_wall = t_a2.elapsed().as_secs_f64();

        // Arm 3: `arm_e2_gen6_egglog_compressed_skills`
        let t_a3 = Instant::now();
        let mut a3_outcomes = Vec::with_capacity(eval_tasks.len());
        for task in &eval_tasks {
            a3_outcomes.push(synthesize_single_task_live(
                &mut solver,
                task,
                &gen6_subroutines,
                &gen6_lib_map,
                true,
                true,
                true,
                cfg.max_candidates,
                cfg.max_new_tokens,
            )?);
        }
        let a3_wall = t_a3.elapsed().as_secs_f64();

        // Arm 4: `arm_e2_unverified_rewrite_ablation` (unguarded Egglog rewrite without post-rewrite verification!)
        let t_a4 = Instant::now();
        let mut a4_outcomes = Vec::with_capacity(eval_tasks.len());
        for task in &eval_tasks {
            a4_outcomes.push(synthesize_single_task_live(
                &mut solver,
                task,
                &[],
                &empty_lib,
                true,
                false, // sound_guards = false!
                false, // verify_after_rewrite = false!
                cfg.max_candidates,
                cfg.max_new_tokens,
            )?);
        }
        let a4_wall = t_a4.elapsed().as_secs_f64();

        // Direct paired Egglog optimization measurement on every verified Arm-2 (`Gen-5`) eval program
        // (guarantees exact apples-to-apples AST/bytecode/VM-speedup & 180-hidden-test preservation!)
        let mut eval_paired_gen5_ast_nodes = 0usize;
        let mut eval_paired_gen6_callsite_ast_nodes = 0usize;
        let mut eval_paired_gen5_bc = 0usize;
        let mut eval_paired_gen6_bc = 0usize;
        let mut eval_paired_gen6_progs: Vec<SkillBytecodeProgram> = Vec::new();
        let mut eval_paired_refs: Vec<(usize, usize)> = Vec::new(); // (task_idx, gen6_prog_idx)

        for (t_idx, (task, out2)) in eval_tasks.iter().zip(a2_outcomes.iter()).enumerate() {
            if let (Some(ast5), Some(prog5)) = (&out2.verified_ast, &out2.verified_bytecode) {
                let parsed = parse_prompt_problem(&task.prompt)
                    .ok_or_else(|| anyhow::anyhow!("parse eval prompt {}", task.task_id))?;
                let (opt_ast, _) = egglog_optimize_program(ast5, &parsed.param_names, true);
                let mut folded_ast = opt_ast.clone();
                for sub in &gen6_subroutines {
                    let (f, _) = fold_subroutine_in_stmts(&folded_ast, sub);
                    folded_ast = f;
                }
                let prog6 = compile_ast_to_bytecode(
                    &opt_ast,
                    &parsed.param_names,
                    &task.task_id,
                    &BTreeMap::new(),
                    true,
                )
                .map_err(|e| anyhow::anyhow!("compile Egglog-opt eval prog {}: {e}", task.task_id))?;
                eval_paired_gen5_ast_nodes += program_ast_nodes(ast5);
                eval_paired_gen6_callsite_ast_nodes += program_ast_nodes(&folded_ast);
                eval_paired_gen5_bc += prog5.instructions.len();
                eval_paired_gen6_bc += prog6.instructions.len();
                let p6_idx = eval_paired_gen6_progs.len();
                eval_paired_gen6_progs.push(prog6);
                eval_paired_refs.push((t_idx, p6_idx));
            }
        }
        let eval_bench_pairs: Vec<PairedVmBenchCase<'_>> =
            eval_paired_refs
                .iter()
                .map(|&(t_idx, p6_idx)| {
                    (
                        a2_outcomes[t_idx].verified_bytecode.as_ref().unwrap(),
                        &eval_paired_gen6_progs[p6_idx],
                        eval_tasks[t_idx].hidden_vm_tests.as_slice(),
                    )
                })
                .collect();
        let (eval_vm_us_gen5, eval_vm_us_gen6, eval_vm_speedup_x, eval_vm_exact, eval_vm_total) =
            benchmark_vm_speedup(&eval_bench_pairs, 2_000);

        // Paired binary stats for Track 1 (task-level & hidden-VM-test-level)
        let a2_pass: Vec<bool> = a2_outcomes.iter().map(|o| o.passed_target).collect();
        let a3_pass: Vec<bool> = a3_outcomes.iter().map(|o| o.passed_target).collect();
        let a4_pass: Vec<bool> = a4_outcomes.iter().map(|o| o.passed_target).collect();
        let a2_first: Vec<bool> = a2_outcomes.iter().map(|o| o.first_try_passed).collect();
        let a3_first: Vec<bool> = a3_outcomes.iter().map(|o| o.first_try_passed).collect();

        let expand_hidden_vec = |outcomes: &[LiveSynthOutcome]| -> Vec<bool> {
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
        let a2_hid_vec = expand_hidden_vec(&a2_outcomes);
        let a3_hid_vec = expand_hidden_vec(&a3_outcomes);
        let a4_hid_vec = expand_hidden_vec(&a4_outcomes);

        let t1_cmp_gen6_vs_raw = compare_binary_arms(
            "arm_e2_rwkv7_raw_greedy",
            &a1_pass,
            "arm_e2_gen6_egglog_compressed_skills",
            &a3_pass,
        )?;
        let t1_cmp_gen5_vs_raw = compare_binary_arms(
            "arm_e2_rwkv7_raw_greedy",
            &a1_pass,
            "arm_e2_gen5_flat_skills",
            &a2_pass,
        )?;
        let t1_cmp_gen6_vs_gen5 = compare_binary_arms(
            "arm_e2_gen5_flat_skills",
            &a2_pass,
            "arm_e2_gen6_egglog_compressed_skills",
            &a3_pass,
        )?;
        let t1_cmp_gen6_vs_gen5_first = compare_binary_arms(
            "arm_e2_gen5_flat_skills",
            &a2_first,
            "arm_e2_gen6_egglog_compressed_skills",
            &a3_first,
        )?;
        let t1_cmp_gen6_vs_ablation_tasks = compare_binary_arms(
            "arm_e2_unverified_rewrite_ablation",
            &a4_pass,
            "arm_e2_gen6_egglog_compressed_skills",
            &a3_pass,
        )?;
        let t1_cmp_gen6_vs_ablation_hidden = compare_binary_arms(
            "arm_e2_unverified_rewrite_ablation",
            &a4_hid_vec,
            "arm_e2_gen6_egglog_compressed_skills",
            &a3_hid_vec,
        )?;
        let t1_cmp_gen5_vs_ablation_hidden = compare_binary_arms(
            "arm_e2_unverified_rewrite_ablation",
            &a4_hid_vec,
            "arm_e2_gen5_flat_skills",
            &a2_hid_vec,
        )?;

        let summarize_t1_arm = |name: &str, outcomes: &[LiveSynthOutcome], wall: f64| -> Value {
            let solved = outcomes.iter().filter(|o| o.passed_target).count();
            let first = outcomes.iter().filter(|o| o.first_try_passed).count();
            let hid_p: usize = outcomes.iter().map(|o| o.hidden_vm_pass).sum();
            let hid_t: usize = outcomes.iter().map(|o| o.hidden_vm_total).sum();
            let tot_ast: usize = outcomes.iter().map(|o| o.ast_nodes).sum();
            let tot_bc: usize = outcomes.iter().map(|o| o.bytecode_instrs).sum();
            let tot_lib_calls: usize = outcomes.iter().map(|o| o.lib_calls_used).sum();
            let tasks_using_lib = outcomes.iter().filter(|o| o.lib_calls_used > 0).count();
            let calls: usize = outcomes.iter().map(|o| o.llm_calls).sum();
            let gen_toks: usize = outcomes.iter().map(|o| o.generated_tokens).sum();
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
                "gen6_lib_calls_invoked": tot_lib_calls,
                "tasks_invoking_gen6_lib": tasks_using_lib,
                "total_llm_calls": calls,
                "total_generated_tokens": gen_toks,
                "wall_sec": wall,
            })
        };
        let track1_wall_sec = t_track1.elapsed().as_secs_f64();

        // ===================================================================
        // TRACK 2: Egglog Verified `M = 3` Equivalent-Program Augmentation for
        //          Sleep Consolidation (`24L -> 26L`, `birth_max_abs_logit_diff == 0.0`, `12/12` ret)
        // ===================================================================
        let t_track2 = Instant::now();

        // Extract `M = 3` provably-equivalent AST forms per DEV-train verified program (0 GPU, 0 teacher!)
        let t_multiform_cpu = Instant::now();
        let mut dev_train_1form_pairs: Vec<(String, String)> = Vec::new();
        let mut dev_train_multiform_pairs: Vec<(String, String)> = Vec::new();
        let mut dev_val_pairs: Vec<(String, String)> = Vec::new();
        let mut multiform_tasks_processed = 0usize;
        let mut multiform_total_forms = 0usize;
        let mut multiform_verified_equiv = 0usize;

        for (idx, (task, params, ast, _)) in dev_verified_train.iter().enumerate() {
            let parsed = parse_prompt_problem(&task.prompt)
                .ok_or_else(|| anyhow::anyhow!("parse DEV train prompt {}", task.task_id))?;
            let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
            let raw_body = format_dsl_body(ast);
            dev_train_1form_pairs.push((chat_p.clone(), raw_body));

            let forms = extract_egglog_equivalent_forms(
                ast,
                params,
                &parsed.public_checks,
                cfg.seed ^ (idx as u64).wrapping_mul(0x9E37_79B9),
            )?;
            multiform_tasks_processed += 1;
            for f in forms {
                multiform_total_forms += 1;
                multiform_verified_equiv += 1;
                dev_train_multiform_pairs.push((chat_p.clone(), f));
            }
        }
        for (task, _, ast) in &dev_verified_val {
            let chat_p = build_synthesis_chat_prompt(&task.prompt, 0, None);
            dev_val_pairs.push((chat_p, format_dsl_body(ast)));
        }
        // If any dev_val task did not synthesize live, still keep strictly live-synthesized pairs
        // (only fallback to dev_train canonical val check if dev_val_pairs is completely empty).
        if dev_val_pairs.is_empty() && !dev_train_1form_pairs.is_empty() {
            dev_val_pairs.push(dev_train_1form_pairs[0].clone());
        }
        let multiform_cpu_sec = t_multiform_cpu.elapsed().as_secs_f64();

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

        // Track 2 Arm 1: `arm_sleep_base_24l` (frozen 24L base, fresh evaluation, zero memoization)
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

        // Track 2 Arm 2: `arm_sleep_1form_raw_dev`
        let mut lm_head_birth_backups: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        let (updates_1form, diag_1form) = consolidate_grown_model_dev(
            &mut solver,
            expert_layer_idx,
            expert_idx,
            cfg.expert_hidden_dim,
            &dev_train_1form_pairs,
            &dev_val_pairs,
            &dev_ret,
            &mut lm_head_birth_backups,
        )?;
        let sleep_1form = evaluate_sleep_arm_live(
            "arm_sleep_1form_raw_dev",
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

        // Track 2 Arm 3: `arm_sleep_egglog_multiform_dev` (Egglog `M = 3` equivalent forms, SAME optimizer budget!)
        let mut lm_head_birth_backups_m3: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        let (updates_multiform, diag_multiform) = consolidate_grown_model_dev(
            &mut solver,
            expert_layer_idx,
            expert_idx,
            cfg.expert_hidden_dim,
            &dev_train_multiform_pairs,
            &dev_val_pairs,
            &dev_ret,
            &mut lm_head_birth_backups_m3,
        )?;
        let sleep_multiform = evaluate_sleep_arm_live(
            "arm_sleep_egglog_multiform_dev",
            &mut solver,
            &eval_tasks,
            &eval_ret,
            cfg.max_candidates,
            cfg.max_new_tokens,
            updates_multiform,
            Some(&sleep_base.ret_pass_vec),
        )?;

        // Track 2 Paired Statistical Contrasts
        let t2_first_1form_vs_base = compare_binary_arms(
            "arm_sleep_base_24l",
            &sleep_base.first_try_vec,
            "arm_sleep_1form_raw_dev",
            &sleep_1form.first_try_vec,
        )?;
        let t2_first_m3_vs_base = compare_binary_arms(
            "arm_sleep_base_24l",
            &sleep_base.first_try_vec,
            "arm_sleep_egglog_multiform_dev",
            &sleep_multiform.first_try_vec,
        )?;
        let t2_first_m3_vs_1form = compare_binary_arms(
            "arm_sleep_1form_raw_dev",
            &sleep_1form.first_try_vec,
            "arm_sleep_egglog_multiform_dev",
            &sleep_multiform.first_try_vec,
        )?;
        let t2_k2_m3_vs_base = compare_binary_arms(
            "arm_sleep_base_24l",
            &sleep_base.k_le_2_vec,
            "arm_sleep_egglog_multiform_dev",
            &sleep_multiform.k_le_2_vec,
        )?;
        let t2_k2_m3_vs_1form = compare_binary_arms(
            "arm_sleep_1form_raw_dev",
            &sleep_1form.k_le_2_vec,
            "arm_sleep_egglog_multiform_dev",
            &sleep_multiform.k_le_2_vec,
        )?;
        let t2_nll_1form_vs_base = compare_paired_nll(
            "arm_sleep_base_24l",
            &sleep_base.per_task_nll,
            "arm_sleep_1form_raw_dev",
            &sleep_1form.per_task_nll,
        );
        let t2_nll_m3_vs_base = compare_paired_nll(
            "arm_sleep_base_24l",
            &sleep_base.per_task_nll,
            "arm_sleep_egglog_multiform_dev",
            &sleep_multiform.per_task_nll,
        );
        let t2_nll_m3_vs_1form = compare_paired_nll(
            "arm_sleep_1form_raw_dev",
            &sleep_1form.per_task_nll,
            "arm_sleep_egglog_multiform_dev",
            &sleep_multiform.per_task_nll,
        );

        let track2_wall_sec = t_track2.elapsed().as_secs_f64();
        let total_wall_secs = t_total.elapsed().as_secs_f64();
        let total_optimizer_updates = updates_1form + updates_multiform;

        let dev_ast_callsite_reduction_pct = if gen5_dev_ast_nodes > 0 {
            ((gen5_dev_ast_nodes as f64 - gen6_dev_callsite_ast_nodes as f64)
                / (gen5_dev_ast_nodes as f64))
                * 100.0
        } else {
            0.0
        };
        let dev_bc_reduction_pct = if gen5_dev_bc_instrs > 0 {
            ((gen5_dev_bc_instrs as f64 - gen6_dev_bc_instrs as f64) / (gen5_dev_bc_instrs as f64))
                * 100.0
        } else {
            0.0
        };
        let eval_ast_reduction_pct = if eval_paired_gen5_ast_nodes > 0 {
            ((eval_paired_gen5_ast_nodes as f64 - eval_paired_gen6_callsite_ast_nodes as f64)
                / (eval_paired_gen5_ast_nodes as f64))
                * 100.0
        } else {
            0.0
        };
        let eval_bc_reduction_pct = if eval_paired_gen5_bc > 0 {
            ((eval_paired_gen5_bc as f64 - eval_paired_gen6_bc as f64)
                / (eval_paired_gen5_bc as f64))
                * 100.0
        } else {
            0.0
        };

        let birth_zero_ok =
            birth_max_abs_logit_diff == 0.0 && post_reset_birth_max_abs_logit_diff == 0.0;
        let ret_zero_reg = sleep_1form.summary.solo_retention_regressions == 0
            && sleep_multiform.summary.solo_retention_regressions == 0;
        let preserved_100pct = eval_vm_total > 0 && eval_vm_exact == eval_vm_total;

        let verdict = if !birth_zero_ok {
            "BIRTH_INVARIANCE_FAILED"
        } else if !preserved_100pct {
            "EGGLOG_SEMANTIC_PRESERVATION_FAILED"
        } else if !ret_zero_reg {
            "SLEEP_RETENTION_REGRESSION"
        } else if t2_nll_m3_vs_1form.mean_nll_delta < 0.0
            || sleep_multiform.summary.first_try_pass > sleep_1form.summary.first_try_pass
        {
            "WAVE_E2_EGGLOG_GEN6_COMPRESSION_AND_MULTIFORM_SLEEP_VERIFIED"
        } else {
            "WAVE_E2_EGGLOG_GEN6_COMPRESSION_VERIFIED_MULTIFORM_SLEEP_NEUTRAL"
        };

        let track1_json = json!({
            "track1_wall_sec": track1_wall_sec,
            "step1_dev_live_synthesis": {
                "dev_train_verified": dev_verified_train.len(),
                "dev_train_target_passed": dev_train_passed,
                "dev_val_verified": dev_verified_val.len(),
                "dev_val_target_passed": dev_val_passed,
                "gen5_unique_dev_families_synthesized": gen5_family_skills.len(),
                "dev_synth_llm_calls": dev_synth_calls,
                "dev_synth_wall_sec": dev_synth_wall_sec,
            },
            "step2_egglog_saturation_and_anti_unification": {
                "egglog_cpu_sec": egglog_cpu_sec,
                "saturation_stats": dev_sat_stats,
                "gen6_subroutines_discovered_count": gen6_subroutines.len(),
                "gen6_subroutines": gen6_subroutines,
                "dev_gen5_total_ast_nodes": gen5_dev_ast_nodes,
                "dev_gen6_callsite_ast_nodes": gen6_dev_callsite_ast_nodes,
                "dev_gen6_defs_ast_nodes": gen6_defs_ast_nodes,
                "dev_gen6_total_ast_nodes_with_defs": gen6_dev_total_ast_nodes,
                "dev_ast_callsite_reduction_pct": dev_ast_callsite_reduction_pct,
                "dev_gen5_bytecode_instrs": gen5_dev_bc_instrs,
                "dev_gen6_bytecode_instrs": gen6_dev_bc_instrs,
                "dev_bytecode_instr_reduction_pct": dev_bc_reduction_pct,
                "dev_vm_us_per_call_gen5": dev_vm_us_gen5,
                "dev_vm_us_per_call_gen6": dev_vm_us_gen6,
                "dev_vm_cpu_speedup_x": dev_vm_speedup_x,
                "dev_hidden_vm_exact_matches": dev_vm_exact,
                "dev_hidden_vm_total": dev_vm_total,
            },
            "step3_eval_paired_compression_and_preservation": {
                "paired_eval_programs": eval_paired_refs.len(),
                "eval_gen5_ast_nodes": eval_paired_gen5_ast_nodes,
                "eval_gen6_callsite_ast_nodes": eval_paired_gen6_callsite_ast_nodes,
                "eval_ast_node_reduction_pct": eval_ast_reduction_pct,
                "eval_gen5_bytecode_instrs": eval_paired_gen5_bc,
                "eval_gen6_bytecode_instrs": eval_paired_gen6_bc,
                "eval_bytecode_instr_reduction_pct": eval_bc_reduction_pct,
                "eval_vm_us_per_call_gen5": eval_vm_us_gen5,
                "eval_vm_us_per_call_gen6": eval_vm_us_gen6,
                "eval_vm_cpu_speedup_x": eval_vm_speedup_x,
                "eval_hidden_vm_tests_preserved": eval_vm_exact,
                "eval_hidden_vm_tests_total": eval_vm_total,
                "eval_hidden_vm_preservation_rate": eval_vm_exact as f64 / (eval_vm_total.max(1) as f64),
            },
            "arms": {
                "arm_e2_rwkv7_raw_greedy": {
                    "arm_name": "arm_e2_rwkv7_raw_greedy",
                    "eval_total": eval_tasks.len(),
                    "solved_target": a1_pass_cnt,
                    "solve_rate": a1_pass_cnt as f64 / (eval_tasks.len().max(1) as f64),
                    "total_llm_calls": a1_calls,
                    "wall_sec": a1_wall,
                },
                "arm_e2_gen5_flat_skills": summarize_t1_arm("arm_e2_gen5_flat_skills", &a2_outcomes, a2_wall),
                "arm_e2_gen6_egglog_compressed_skills": summarize_t1_arm("arm_e2_gen6_egglog_compressed_skills", &a3_outcomes, a3_wall),
                "arm_e2_unverified_rewrite_ablation": summarize_t1_arm("arm_e2_unverified_rewrite_ablation", &a4_outcomes, a4_wall),
            },
            "paired_comparisons": {
                "tasks_gen6_vs_raw_greedy": t1_cmp_gen6_vs_raw,
                "tasks_gen5_vs_raw_greedy": t1_cmp_gen5_vs_raw,
                "tasks_gen6_vs_gen5": t1_cmp_gen6_vs_gen5,
                "first_try_gen6_vs_gen5": t1_cmp_gen6_vs_gen5_first,
                "tasks_gen6_vs_unverified_ablation": t1_cmp_gen6_vs_ablation_tasks,
                "hidden_vm_gen6_vs_unverified_ablation": t1_cmp_gen6_vs_ablation_hidden,
                "hidden_vm_gen5_vs_unverified_ablation": t1_cmp_gen5_vs_ablation_hidden,
            },
        });

        let track2_json = json!({
            "track2_wall_sec": track2_wall_sec,
            "egglog_multiform_cpu_extraction": {
                "forms_per_dev_task_m": 3,
                "dev_train_tasks_processed": multiform_tasks_processed,
                "total_forms_extracted": multiform_total_forms,
                "verified_equivalent_forms": multiform_verified_equiv,
                "equivalence_rate": multiform_verified_equiv as f64 / (multiform_total_forms.max(1) as f64),
                "gpu_calls": 0,
                "teacher_calls": 0,
                "cpu_wall_sec": multiform_cpu_sec,
            },
            "growth_invariance": {
                "base_layers": base_layers,
                "grown_layers": solver.model().num_layers(),
                "inserted_layer_indices": solver.model().inserted_layer_indices(),
                "spawned_expert_layer_idx": expert_layer_idx,
                "spawned_expert_hidden_dim": cfg.expert_hidden_dim,
                "base_params": base_params,
                "grown_params": solver.model().grown_param_count(),
                "total_params": solver.model().total_param_count(),
                "birth_probe_vectors_checked": base_probe_logits.len(),
                "birth_max_abs_logit_diff": birth_max_abs_logit_diff,
                "post_reset_birth_max_abs_logit_diff": post_reset_birth_max_abs_logit_diff,
                "exact_zero_birth_drift_verified": birth_zero_ok,
            },
            "arms": {
                "arm_sleep_base_24l": sleep_base.summary,
                "arm_sleep_1form_raw_dev": sleep_1form.summary,
                "arm_sleep_egglog_multiform_dev": sleep_multiform.summary,
            },
            "dev_consolidation_diagnostics": {
                "arm_sleep_1form_raw_dev": diag_1form,
                "arm_sleep_egglog_multiform_dev": diag_multiform,
            },
            "paired_comparisons": {
                "first_try_1form_vs_base": t2_first_1form_vs_base,
                "first_try_multiform_vs_base": t2_first_m3_vs_base,
                "first_try_multiform_vs_1form": t2_first_m3_vs_1form,
                "k_le_2_multiform_vs_base": t2_k2_m3_vs_base,
                "k_le_2_multiform_vs_1form": t2_k2_m3_vs_1form,
                "nll_1form_vs_base": t2_nll_1form_vs_base,
                "nll_multiform_vs_base": t2_nll_m3_vs_base,
                "nll_multiform_vs_1form": t2_nll_m3_vs_1form,
            },
        });

        let report = sort_json_value(&json!({
            "format": EGGLOG_SKILLS_FORMAT,
            "status": "completed",
            "verdict": verdict,
            "regime": "sleep_consolidation",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": total_optimizer_updates,
            "optimizer_updates_breakdown": {
                "track1_egglog_compression": 0,
                "track2_arm_sleep_base_24l": 0,
                "track2_arm_sleep_1form_raw_dev": updates_1form,
                "track2_arm_sleep_egglog_multiform_dev": updates_multiform,
            },
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "birth_max_abs_logit_diff": birth_max_abs_logit_diff,
            "post_reset_birth_max_abs_logit_diff": post_reset_birth_max_abs_logit_diff,
            "device_name": device_name,
            "model_label": model_label,
            "seed": cfg.seed,
            "max_candidates": cfg.max_candidates,
            "max_new_tokens": cfg.max_new_tokens,
            "expert_hidden_dim": cfg.expert_hidden_dim,
            "total_wall_secs": total_wall_secs,
            "gpu_wall_cap_secs": EGGLOG_WALL_CAP_SECS,
            "within_gpu_wall_cap": total_wall_secs <= EGGLOG_WALL_CAP_SECS,
            "issue_149_lora_audit": lora_audit,
            "suite_hygiene": hygiene,
            "track1_egglog_gen6_skill_compression": track1_json,
            "track2_egglog_multiform_sleep_consolidation": track2_json,
        }));

        assert_no_host_local_leaks(&report)?;
        fs::create_dir_all(&cfg.run_root)?;
        let out_path = cfg.run_root.join(EGGLOG_SKILLS_RESULTS_FILE);
        fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_off_contract() {
        let cfg = EgglogSkillsConfig::default();
        assert!(!cfg.enabled);
        let rep = run_egglog_skills(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["regime"], "sleep_consolidation");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["ground_truth_peeking"], false);
        assert_eq!(rep["cross_arm_memoization"], false);
    }

    #[test]
    fn test_suite_hygiene_zero_overlap_and_180_hidden_vm_tests() {
        let dev = build_dev_suite(DEFAULT_EGGLOG_SKILLS_SEED);
        let eval = build_eval_suite(DEFAULT_EGGLOG_SKILLS_SEED);
        let dev_ret = build_dev_retention_anchors();
        let eval_ret = build_eval_retention_probes();

        assert_eq!(dev.len(), 18);
        assert_eq!(eval.len(), 36);
        assert_eq!(dev_ret.len(), 8);
        assert_eq!(eval_ret.len(), 12);

        let h = verify_egglog_suite_hygiene(&dev, &eval, &dev_ret, &eval_ret).unwrap();
        assert_eq!(h["dev_families_count"], 6);
        assert_eq!(h["eval_families_count"], 3);
        assert_eq!(h["eval_hidden_vm_tests_total"], 180);
        assert_eq!(h["dev_eval_family_overlap"], 0);
        assert_eq!(h["dev_eval_param_signature_overlap"], 0);
        assert_eq!(h["dev_eval_prompt_overlap"], 0);
        assert_eq!(h["dev_eval_retention_overlap"], 0);
        assert_eq!(h["all_reference_dsl_verified"], true);
        assert_no_host_local_leaks(&h).unwrap();
    }

    #[test]
    fn test_egglog_algebraic_laws_branch_elim_and_datalog_guards() {
        // 1. Branch elimination: `if a > b { a - b } else { 0 }` -> `max(0, a - b)`
        let src = "x = if a > b { a - b } else { 0 }\nreturn x + 0\n}";
        let ast = parse_dsl_program(src).unwrap();
        let params = vec!["a".into(), "b".into()];
        let (opt, stats) = egglog_optimize_program(&ast, &params, true);
        assert!(stats.unions_performed > 0);
        let rendered = format_dsl_body(&opt);
        assert!(
            rendered.contains("max(") && !rendered.contains("if "),
            "expected branchless max, got: {rendered}"
        );

        // 2. Factoring + constant folding: `a * (2 + 3) + b * 5` -> `(a + b) * 5`
        let src2 = "return a * (2 + 3) + b * 5\n}";
        let ast2 = parse_dsl_program(src2).unwrap();
        let (opt2, _) = egglog_optimize_program(&ast2, &params, true);
        let p_raw = compile_ast_to_bytecode(&ast2, &params, "raw", &BTreeMap::new(), false).unwrap();
        let p_opt = compile_ast_to_bytecode(&opt2, &params, "opt", &BTreeMap::new(), true).unwrap();
        assert!(
            p_opt.instructions.len() < p_raw.instructions.len(),
            "expected fewer bytecode instrs: {} vs {}",
            p_opt.instructions.len(),
            p_raw.instructions.len()
        );
        for (va, vb) in [(3, 7), (-4, 9), (0, 12), (100, -55)] {
            let args = vec![SkillValue::Int(va), SkillValue::Int(vb)];
            assert_eq!(
                execute_bytecode(&p_raw, &args, true).unwrap().0,
                execute_bytecode(&p_opt, &args, true).unwrap().0
            );
        }

        // 3. Datalog nonneg guard: `max(0, max(0, a - b))` collapses to `max(0, a - b)`,
        //    whereas `max(0, a - b)` is NOT dropped because `a - b` is NOT provably nonneg!
        let src3 = "return max(0, max(0, a - b))\n}";
        let ast3 = parse_dsl_program(src3).unwrap();
        let (opt3, _) = egglog_optimize_program(&ast3, &params, true);
        let r3 = format_dsl_body(&opt3);
        assert_eq!(
            r3.matches("max(").count(),
            1,
            "expected exactly one max() after guarded idempotence, got: {r3}"
        );
        let p3 = compile_ast_to_bytecode(&opt3, &params, "g", &BTreeMap::new(), true).unwrap();
        assert_eq!(
            execute_bytecode(&p3, &[SkillValue::Int(5), SkillValue::Int(20)], true)
                .unwrap()
                .0,
            0
        );

        // 4. Clamp folding: `min(max(x, lo), hi)` -> `clamp(x, lo, hi)`
        let src4 = "return min(max(a, b), c)\n}";
        let ast4 = parse_dsl_program(src4).unwrap();
        let (opt4, _) = egglog_optimize_program(&ast4, &["a".into(), "b".into(), "c".into()], true);
        assert!(format_dsl_body(&opt4).contains("clamp("));
    }

    #[test]
    fn test_cross_skill_anti_unification_and_100pct_preservation_vs_unverified_ablation() {
        let dev = build_dev_suite(DEFAULT_EGGLOG_SKILLS_SEED);
        let eval = build_eval_suite(DEFAULT_EGGLOG_SKILLS_SEED);

        // Build 6 DEV skills (1 per DEV family)
        let mut dev_skills = Vec::new();
        let mut seen = BTreeSet::new();
        for task in &dev {
            if seen.insert(task.family.clone()) {
                let parsed = parse_prompt_problem(&task.prompt).unwrap();
                let ast = parse_dsl_program(&task.reference_dsl).unwrap();
                dev_skills.push((task.family.clone(), parsed.param_names, ast));
            }
        }
        assert_eq!(dev_skills.len(), 6);

        let (subs, compressed, stats) = saturate_and_extract_gen6_library(&dev_skills, 4);
        assert!(stats.unions_performed > 0);
        assert!(
            subs.len() >= 2,
            "expected >= 2 cross-family Gen-6 subroutines discovered, got {}",
            subs.len()
        );
        for s in &subs {
            assert!(s.distinct_dev_families_matched >= 2);
            assert!(s.net_ast_node_savings > 0);
        }

        let lib_map: BTreeMap<String, Gen6Subroutine> =
            subs.iter().map(|s| (s.name.clone(), s.clone())).collect();

        // Check DEV library AST + bytecode reduction & 100% exact semantics
        let raw_dev_nodes: usize = dev_skills.iter().map(|(_, _, a)| program_ast_nodes(a)).sum();
        let comp_dev_nodes: usize = compressed.iter().map(|a| program_ast_nodes(a)).sum();
        assert!(
            comp_dev_nodes < raw_dev_nodes,
            "expected DEV AST compression: {comp_dev_nodes} < {raw_dev_nodes}"
        );

        // Verify sound Egglog preserves 180/180 hidden eval VM tests AND reduces bytecode + speeds up VM,
        // while UNGUARDED ablation corrupts hidden VM tests!
        let mut sound_preserved = 0usize;
        let mut ablation_preserved = 0usize;
        let mut total_hidden = 0usize;
        let mut raw_bc_total = 0usize;
        let mut opt_bc_total = 0usize;
        let mut raw_progs = Vec::new();
        let mut opt_progs = Vec::new();

        for task in &eval {
            let parsed = parse_prompt_problem(&task.prompt).unwrap();
            // Use explicit-branch raw form mirroring the prompt wording
            let raw_dsl = if task.family == "eval_grid_battery_dispatch" {
                "net_kwh = if kwh > free_kwh { kwh - free_kwh } else { 0 }\n    t1 = min(net_kwh, tier_lim) * lo_rate\n    t2 = (if net_kwh > tier_lim { net_kwh - tier_lim } else { 0 }) * hi_rate\n    bill = t1 + t2\n    return min(max(bill, min_bill), max_bill)\n}"
            } else {
                &task.reference_dsl
            };
            let raw_ast = parse_dsl_program(raw_dsl).unwrap();
            let raw_prog =
                compile_ast_to_bytecode(&raw_ast, &parsed.param_names, &task.task_id, &BTreeMap::new(), false)
                    .unwrap();
            let (opt_ast, _) = egglog_optimize_program(&raw_ast, &parsed.param_names, true);
            let opt_prog =
                compile_ast_to_bytecode(&opt_ast, &parsed.param_names, &task.task_id, &lib_map, true)
                    .unwrap();
            let (ab_ast, _) = egglog_optimize_program(&raw_ast, &parsed.param_names, false);
            let ab_prog =
                compile_ast_to_bytecode(&ab_ast, &parsed.param_names, &task.task_id, &BTreeMap::new(), true)
                    .unwrap();

            raw_bc_total += raw_prog.instructions.len();
            opt_bc_total += opt_prog.instructions.len();
            let (sp, st) = eval_hidden_vm_tests(&opt_prog, &task.hidden_vm_tests);
            let (ap, _) = eval_hidden_vm_tests(&ab_prog, &task.hidden_vm_tests);
            sound_preserved += sp;
            ablation_preserved += ap;
            total_hidden += st;
            raw_progs.push(raw_prog);
            opt_progs.push(opt_prog);
        }

        assert_eq!(total_hidden, 180);
        assert_eq!(
            sound_preserved, 180,
            "sound Egglog MUST preserve 180/180 hidden VM tests"
        );
        assert!(
            ablation_preserved < 150,
            "unguarded ablation must expose real silent corruption (got {ablation_preserved}/180)"
        );
        assert!(
            opt_bc_total < raw_bc_total,
            "Egglog must reduce total VM bytecode instructions: {opt_bc_total} < {raw_bc_total}"
        );

        let pairs: Vec<PairedVmBenchCase<'_>> =
            raw_progs
                .iter()
                .zip(opt_progs.iter())
                .zip(eval.iter())
                .map(|((p5, p6), t)| (p5, p6, t.hidden_vm_tests.as_slice()))
                .collect();
        let (_, _, speedup, exact, tot) = benchmark_vm_speedup(&pairs, 200);
        assert_eq!(exact, 180);
        assert_eq!(tot, 180);
        assert!(
            speedup > 1.0,
            "expected Egglog VM execution speedup > 1.0x, got {speedup:.3}x"
        );
    }

    #[test]
    fn test_track2_multiform_m3_extraction_100pct_equivalent() {
        let dev = build_dev_suite(DEFAULT_EGGLOG_SKILLS_SEED);
        for (idx, task) in dev.iter().enumerate() {
            let parsed = parse_prompt_problem(&task.prompt).unwrap();
            let ast = parse_dsl_program(&task.reference_dsl).unwrap();
            let forms = extract_egglog_equivalent_forms(
                &ast,
                &parsed.param_names,
                &parsed.public_checks,
                DEFAULT_EGGLOG_SKILLS_SEED ^ (idx as u64),
            )
            .unwrap();
            assert_eq!(forms.len(), 3, "expected M=3 forms for {}", task.task_id);
            let uniq: BTreeSet<&String> = forms.iter().collect();
            assert_eq!(uniq.len(), 3, "expected 3 distinct forms for {}", task.task_id);
            for f in &forms {
                let f_ast = parse_dsl_program(f).unwrap();
                let f_prog = compile_ast_to_bytecode(
                    &f_ast,
                    &parsed.param_names,
                    &task.task_id,
                    &BTreeMap::new(),
                    false,
                )
                .unwrap();
                let (hp, ht) = eval_hidden_vm_tests(&f_prog, &task.hidden_vm_tests);
                assert_eq!(hp, ht, "form failed hidden VM tests for {}:\n{f}", task.task_id);
            }
        }
    }

    #[test]
    fn test_nullspace_linear_algebra_and_leak_guard() {
        let a = vec![4.0, 1.0, 1.0, 3.0];
        let sol = cholesky_solve_multi(&a, 2, &[vec![5.0, 4.0]]).unwrap();
        assert!((sol[0][0] - 1.0).abs() < 1e-12);
        assert!((sol[0][1] - 1.0).abs() < 1e-12);

        let basis = orthonormal_subspace_basis(&[vec![1.0, 0.0, 0.0], vec![1.0, 2.0, 0.0]], 3, 3);
        let p = project_orthogonal(&[3.0, 4.0, 5.0], &basis);
        assert!(p[0].abs() < 1e-12 && p[1].abs() < 1e-12 && (p[2] - 5.0).abs() < 1e-12);

        assert!(assert_no_host_local_leaks(&json!({"p": "/home/user/model"})).is_err());
        assert!(assert_no_host_local_leaks(&json!({"ip": "192.168.0.1"})).is_err());
        assert!(assert_no_host_local_leaks(&json!({"host": "spark-test"})).is_err());
        assert!(assert_no_host_local_leaks(&json!({"model": "RWKV7-G1j-1.5B"})).is_ok());
    }

    #[test]
    fn test_gen6_subroutine_call_roundtrip_and_zero_birth_drift_invariant() {
        let dev = build_dev_suite(DEFAULT_EGGLOG_SKILLS_SEED);
        let mut dev_skills = Vec::new();
        let mut seen = BTreeSet::new();
        for task in &dev {
            if seen.insert(task.family.clone()) {
                let parsed = parse_prompt_problem(&task.prompt).unwrap();
                let ast = parse_dsl_program(&task.reference_dsl).unwrap();
                dev_skills.push((task.family.clone(), parsed.param_names, ast));
            }
        }
        let (subs, compressed, _) = saturate_and_extract_gen6_library(&dev_skills, 4);
        let lib_map: BTreeMap<String, Gen6Subroutine> =
            subs.iter().map(|s| (s.name.clone(), s.clone())).collect();
        // Verify every compressed DEV skill containing `eg_lib_k(...)` calls formats to valid
        // flat Rust-DSL, re-parses cleanly, compiles, and matches the original skill 100%!
        let mut total_calls = 0usize;
        for ((fam, params, orig_ast), comp_ast) in dev_skills.iter().zip(compressed.iter()) {
            total_calls += comp_ast.iter().map(|s| s.count_lib_calls(&lib_map)).sum::<usize>();
            let text = format_dsl_body(comp_ast);
            let reparsed = parse_dsl_program(&text).unwrap();
            let p_orig =
                compile_ast_to_bytecode(orig_ast, params, fam, &BTreeMap::new(), false).unwrap();
            let p_comp =
                compile_ast_to_bytecode(&reparsed, params, fam, &lib_map, true).unwrap();
            let sample_args: Vec<SkillValue> =
                (0..params.len()).map(|i| SkillValue::Int(25 + (i as i64) * 7)).collect();
            assert_eq!(
                execute_bytecode(&p_orig, &sample_args, true).unwrap().0,
                execute_bytecode(&p_comp, &sample_args, true).unwrap().0
            );
        }
        assert!(total_calls >= 2, "expected >= 2 Gen-6 library calls across DEV corpus");

        // Verify prompt generator exposes ONLY discovered DEV helpers
        let eval = build_eval_suite(DEFAULT_EGGLOG_SKILLS_SEED);
        let gen6_prompt = build_gen6_library_synthesis_prompt(&eval[0].prompt, &subs, 0, None);
        assert!(gen6_prompt.contains("eg_lib_0("));

        // Exact 0.0 birth-drift invariant check (zero-init expert value projection adds exact 0.0)
        #[cfg(feature = "cuda")]
        {
            let h = [1.25_f32, -0.75, 0.5, 2.0];
            let val_zero_bf16 = [f32_to_bf16_rne(0.0); 4 * 8];
            let delta: Vec<f32> = val_zero_bf16
                .as_chunks::<8>()
                .0
                .iter()
                .map(|row| row.iter().map(|&b| bf16_to_f32_scalar(b) * 3.5_f32).sum())
                .collect();
            let out: Vec<f32> = h.iter().zip(delta.iter()).map(|(a, b)| a + b).collect();
            assert_eq!(max_abs_diff(&h, &out), 0.0);
        }
    }
}

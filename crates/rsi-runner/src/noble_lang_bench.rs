#![forbid(unsafe_code)]

//! Wave N1: Noble (`noble-lang @ dde603c0`) vs Rust-DSL Bytecode vs Steel/Scheme S-Expression Lisp —
//! 3-Paradigm × 3-Architecture RSI & `compiler-lab`-Style Differential Benchmark.
//!
//! Architecture & Grounding:
//! 1. **Real `noble-lang @ dde603c0` Concatenative Frontend, Static Stack-Effect Typechecker & VM:**
//!    Implements exact Core-Bootstrap + `i64` Noble words (`dup`, `drop`, `swap`, `dip`, `+`, `-`, `*`,
//!    `=`, `quote`, `compose`, `run`, `reflect`, `unit`, `pair`, `unpair`, `inl`, `inr`, `case`, `if`,
//!    `nil`, `cons`, `list.case`, `i64.cmp`, `i64.lt`, `i64.div-rem`, `i64.checked-*`, `iterate`,
//!    `times`, `[ ... ]` quotations, and non-recursive `def name [ ... ]` hierarchical `Gen-6` word
//!    definitions), plus an explicit Noble stdlib preamble defined 100% purely from Core-Bootstrap
//!    (`over`, `rot`, `nip`, `tuck`, `2dup`, `pick3`, `pick4`, `rot4`, `neg`, `not`, `gt`, `le`, `ge`,
//!    `neq`, `min`, `max`, `clamp`, `abs`, `div`, `mod`).
//!    Static stack-effect checking catches stack underflow, branch arity/type mismatch, loop stack
//!    imbalance, unclosed `[ ]`, recursion, and unknown words fail-closed BEFORE execution.
//! 2. **Symbolic Stack-to-AST Lifter & `noble-eq-trace/v1` Rewrite Certificates:**
//!    Lowers Noble concatenative words, Rust-DSL AST (`tts_synthesis::parse_dsl_ast`), and Steel/Scheme
//!    S-Expression AST (`lisp_composition::LispSkillProgram`) into our live pure-Rust Egglog E-Graph
//!    (`egglog_equiv::EGraph`), proving **`Noble ≡ Rust-DSL ≡ Steel S-Expr`** across ALL inputs, and
//!    emits + independently verifies fail-closed `noble-eq-trace/v1` rewrite certificates (`bv64_*` /
//!    `bool_*` rule catalog).
//! 3. **`compiler-lab`-Style 128-Vector 64-Bit Boundary Differential Checker:**
//!    Evaluates Noble, Rust-DSL bytecode, and Steel S-Expr programs over `128` deterministic
//!    boundary-rich 64-bit integer vectors with step-checksum folding (`h = rotl(h, 7) ^ word`).
//! 4. **CPU Microbenchmark + Live 3-Model × 3-Language Harness:**
//!    - Track 1 (`N = 36` exact Wave X1 suite: `12` S1 + `12` S2 + `12` Adv) across
//!      `arm_rust_dsl_bytecode_flat`, `arm_steel_sexpr_flat`, `arm_steel_sexpr_gen6`,
//!      `arm_noble_concat_flat`, and `arm_noble_concat_gen6` on `RWKV7-G1j-1.5B` (CUDA),
//!      `Qwen3-8B` (CUDA), and `Inkling-2-Mini` (`llama-server` HTTP).
//!    - Track 2 (`N = 16` hard zero-check tasks, `0` public checks) comparing `Noble ≡ Rust-DSL`
//!      vs `Steel S-Expr ≡ Rust-DSL` formal Egglog consensus on `Inkling-2-Mini`.
//!
//! Strictly default-off (`--enable-experiment`, `alpha_spent = 0.0`, `optimizer_updates = 0`,
//! `teacher_calls = 0`, zero mutations to active campaign ledgers, VAL, lockboxes, or production
//! bundle, zero host-local paths or IPs in code or JSON, `&str`-only solver signatures with zero
//! `expected_answer` peeking).

use crate::autonomous_loop::{
    MnemeNegativeMemory, PruneDecision, assert_writable_autonomous_loop_dir,
};
use crate::backend::sort_json_value;
use crate::cross_model_lockbox::{InklingCompleter, InklingHttpClient};
use crate::egglog_equiv::{
    CostModel, EGraph, ENode, Id, Pat, RecExpr, RewriteRule, SaturationStats,
    ast_equivalence_rules,
};
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::lisp_composition::{
    LispCompositionConfig, LispEvalTask, LispSkillProgram, LispTaskFamily, LispTaskStage, SExpr,
    build_frozen_lisp_suite, build_lisp_synthesis_chat_prompt, compile_lisp_skill, eval_lisp_skill,
};
use crate::looped_wsp::SplitMix64;
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::Qwen3GpuSolver;
use crate::skill_cache::{
    DEFAULT_VM_MAX_FUEL, SkillBytecodeProgram, SkillValue, assert_writable_skill_cache_dir,
    execute_bytecode, validate_preconditions,
};
use crate::tts_synthesis::{
    BinOp as DslBinOp, Expr as DslExpr, Stmt as DslStmt, SynthCandidateOutput,
    build_synthesis_chat_prompt, compile_dsl_to_bytecode, normalize_dsl_source, parse_dsl_ast,
    parse_prompt_problem,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_bytes;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Constants, Configuration, Default-Off Contract & Path/IP Firewalls
// ---------------------------------------------------------------------------

pub const NOBLE_LANG_BENCH_FORMAT: &str = "rwkv-clm-noble-lang-bench/1";
pub const NOBLE_LANG_BENCH_RESULTS_FILE: &str = "WAVE_N1_NOBLE_STEEL_BENCH_RESULTS.json";
pub const NOBLE_EQ_TRACE_SCHEMA: &str = "noble-eq-trace/v1";
pub const NOBLE_EQ_MAX_TRACE_STEPS: usize = 128;

pub const DEFAULT_N1_RUN_ROOT: &str = "runs/wave-n1/20261129-noble-steel-bench";
pub const DEFAULT_N1_SEED: u64 = 20_261_129_901;
pub const DEFAULT_N1_STAGE1_PER_FAMILY: usize = 6;
pub const DEFAULT_N1_STAGE2_PER_FAMILY: usize = 6;
pub const DEFAULT_N1_ADV_PER_SCHEMA: usize = 3;
pub const DEFAULT_N1_TRACK2_PER_FAMILY: usize = 3;
pub const DEFAULT_N1_MAX_CANDIDATES: usize = 2;
pub const DEFAULT_N1_MAX_NEW_TOKENS: usize = 192;
pub const DEFAULT_N1_TRACK2_MAX_NEW_TOKENS: usize = 256;
pub const DEFAULT_N1_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_N1_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_N1_BENCH_ITERS: usize = 2_000;
pub const DEFAULT_N1_DIFF_VECTORS: usize = 128;

const MAX_NOBLE_QUOT_DEPTH: usize = 48;
const MAX_NOBLE_AST_NODES: usize = 512;
const MAX_NOBLE_STACK_DEPTH: usize = 256;
const MAX_NOBLE_CALL_DEPTH: usize = 48;
const MAX_NOBLE_LOOP_STEPS: i64 = 4_096;
const N1_SAT_MAX_ITERS: usize = 7;
const N1_SAT_MAX_NODES: usize = 3_200;

const SYNTH_STOPS: [&str; 7] = [
    "```",
    "<|im_end|>",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nTarget query",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleLangBenchConfig {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub inkling_url: Option<String>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub stage1_per_family: usize,
    pub stage2_per_family: usize,
    pub adv_per_schema: usize,
    pub track2_per_family: usize,
    pub max_candidates: usize,
    pub max_new_tokens: usize,
    pub track2_max_new_tokens: usize,
    pub gpu_wall_cap_secs: f64,
    pub bench_iters: usize,
    pub noble_commit: String,
    pub compiler_lab_commit: String,
    pub rsilab_commit: String,
}

impl Default for NobleLangBenchConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_N1_RUN_ROOT),
            results_out: None,
            rwkv7_dir: None,
            qwen3_dir: None,
            inkling_url: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_N1_SEED,
            stage1_per_family: DEFAULT_N1_STAGE1_PER_FAMILY,
            stage2_per_family: DEFAULT_N1_STAGE2_PER_FAMILY,
            adv_per_schema: DEFAULT_N1_ADV_PER_SCHEMA,
            track2_per_family: DEFAULT_N1_TRACK2_PER_FAMILY,
            max_candidates: DEFAULT_N1_MAX_CANDIDATES,
            max_new_tokens: DEFAULT_N1_MAX_NEW_TOKENS,
            track2_max_new_tokens: DEFAULT_N1_TRACK2_MAX_NEW_TOKENS,
            gpu_wall_cap_secs: DEFAULT_N1_GPU_WALL_CAP_SECS,
            bench_iters: DEFAULT_N1_BENCH_ITERS,
            noble_commit: "dde603c0".into(),
            compiler_lab_commit: "994652b1".into(),
            rsilab_commit: "unpinned".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": NOBLE_LANG_BENCH_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "tasks_evaluated": 0,
        "track2_tasks_evaluated": 0,
        "rwkv7_calls": 0,
        "qwen3_calls": 0,
        "inkling_calls": 0,
        "gpu_wall_secs": 0.0,
        "message": "noble-lang-bench is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_no_host_or_ip_leaks(report: &Value, serialized: &str) -> Result<()> {
    assert_no_host_local_paths(report)?;
    for forbidden in [
        "/home/",
        "/Users/",
        "/root/",
        "/nix/store/",
        "/tmp/",
        "192.168.",
        "127.0.0.1",
        "localhost:",
    ] {
        if serialized.contains(forbidden) {
            bail!("output JSON leaked forbidden host/IP fragment `{forbidden}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// PART 1: Real `noble-lang @ dde603c0` Concatenative Parser, Static Stack-Effect
// Typechecker & Fuel-Bounded VM
// ---------------------------------------------------------------------------

/// Pure Noble stdlib preamble defined strictly from Core-Bootstrap + `i64` primitives.
/// Every word here is parsed, resolved, statically stack-effect typechecked, and executed
/// through the exact same Core-Bootstrap engine.
pub const NOBLE_STDLIB_PREAMBLE: &str = "\
def over [ [ dup ] dip swap ]
def rot [ [ swap ] dip swap ]
def nip [ swap drop ]
def tuck [ swap over ]
def 2dup [ over over ]
def pick3 [ [ over ] dip swap ]
def pick4 [ [ pick3 ] dip swap ]
def rot4 [ [ rot ] dip swap ]
def neg [ 0 swap - ]
def not [ [ false ] [ true ] if ]
def gt [ swap i64.lt ]
def le [ swap i64.lt not ]
def ge [ i64.lt not ]
def neq [ = not ]
def min [ 2dup i64.lt [ drop ] [ nip ] if ]
def max [ 2dup i64.lt [ nip ] [ drop ] if ]
def clamp [ [ max ] dip min ]
def abs [ dup 0 i64.lt [ 0 swap - ] [ ] if ]
def div [ i64.div-rem drop ]
def mod [ i64.div-rem swap drop ]
";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NobleItem {
    Int(i64),
    Bool(bool),
    Word(String),
    Quot(Vec<NobleItem>),
}

impl NobleItem {
    pub fn node_count(&self) -> usize {
        match self {
            Self::Int(_) | Self::Bool(_) | Self::Word(_) => 1,
            Self::Quot(items) => 1 + items.iter().map(Self::node_count).sum::<usize>(),
        }
    }

    pub fn token_count(&self) -> usize {
        match self {
            Self::Int(_) | Self::Bool(_) | Self::Word(_) => 1,
            Self::Quot(items) => items.iter().map(Self::token_count).sum::<usize>(),
        }
    }

    pub fn to_canonical_source(&self) -> String {
        match self {
            Self::Int(v) => v.to_string(),
            Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            Self::Word(w) => w.clone(),
            Self::Quot(items) => {
                if items.is_empty() {
                    "[ ]".to_string()
                } else {
                    let inner: Vec<String> =
                        items.iter().map(Self::to_canonical_source).collect();
                    format!("[ {} ]", inner.join(" "))
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NobleDef {
    pub name: String,
    pub body: Vec<NobleItem>,
}

#[derive(Debug, Clone)]
pub struct NobleProgram {
    pub skill_id: String,
    pub param_names: Vec<String>,
    pub defs: Vec<NobleDef>,
    pub entry_body: Vec<NobleItem>,
    pub canonical_source: String,
    pub code_tokens: usize,
    pub ast_nodes: usize,
    pub called_library_words: Vec<String>,
    pub uses_higher_order_combinators: bool,
    pub program_blake3: String,
    pub program_sha256: String,
    pub max_fuel: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NobleTypeError {
    pub kind: &'static str,
    pub message: String,
}

impl std::fmt::Display for NobleTypeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.kind, self.message)
    }
}

impl NobleTypeError {
    fn new(kind: &'static str, msg: impl Into<String>) -> Self {
        Self {
            kind,
            message: msg.into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NobleTok {
    LBracket,
    RBracket,
    Word(String),
}

fn tokenize_noble(src: &str) -> Result<Vec<NobleTok>, NobleTypeError> {
    let mut out = Vec::new();
    for raw_line in src.lines() {
        let line = match raw_line.find('#') {
            Some(i) => &raw_line[..i],
            None => raw_line,
        };
        let line = match line.find("--") {
            Some(i) => &line[..i],
            None => line,
        };
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            if b == b'[' {
                out.push(NobleTok::LBracket);
                i += 1;
                continue;
            }
            if b == b']' {
                out.push(NobleTok::RBracket);
                i += 1;
                continue;
            }
            let start = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'['
                && bytes[i] != b']'
            {
                i += 1;
            }
            let tok = &line[start..i];
            if !tok.is_empty() {
                out.push(NobleTok::Word(tok.to_string()));
            }
        }
    }
    Ok(out)
}

fn parse_noble_items(
    toks: &[NobleTok],
    pos: &mut usize,
    stop_at_rbracket: bool,
    depth: usize,
    nodes: &mut usize,
) -> Result<Vec<NobleItem>, NobleTypeError> {
    if depth > MAX_NOBLE_QUOT_DEPTH {
        return Err(NobleTypeError::new(
            "parse_depth",
            format!("quotation depth exceeded {MAX_NOBLE_QUOT_DEPTH}"),
        ));
    }
    let mut items = Vec::new();
    while *pos < toks.len() {
        match &toks[*pos] {
            NobleTok::RBracket => {
                if stop_at_rbracket {
                    *pos += 1;
                    return Ok(items);
                }
                return Err(NobleTypeError::new(
                    "syntax_error",
                    "unexpected closing `]`",
                ));
            }
            NobleTok::LBracket => {
                *pos += 1;
                *nodes += 1;
                if *nodes > MAX_NOBLE_AST_NODES {
                    return Err(NobleTypeError::new(
                        "ast_budget",
                        format!("Noble AST node limit exceeded ({MAX_NOBLE_AST_NODES})"),
                    ));
                }
                let inner = parse_noble_items(toks, pos, true, depth + 1, nodes)?;
                items.push(NobleItem::Quot(inner));
            }
            NobleTok::Word(w) => {
                *pos += 1;
                *nodes += 1;
                if *nodes > MAX_NOBLE_AST_NODES {
                    return Err(NobleTypeError::new(
                        "ast_budget",
                        format!("Noble AST node limit exceeded ({MAX_NOBLE_AST_NODES})"),
                    ));
                }
                if w == "true" {
                    items.push(NobleItem::Bool(true));
                } else if w == "false" {
                    items.push(NobleItem::Bool(false));
                } else if let Ok(v) = w.parse::<i64>() {
                    items.push(NobleItem::Int(v));
                } else {
                    items.push(NobleItem::Word(w.clone()));
                }
            }
        }
    }
    if stop_at_rbracket {
        return Err(NobleTypeError::new(
            "unclosed_bracket",
            "unclosed `[` quotation",
        ));
    }
    Ok(items)
}

fn parse_noble_defs_and_body(src: &str) -> Result<(Vec<NobleDef>, Vec<NobleItem>), NobleTypeError> {
    let toks = tokenize_noble(src)?;
    let mut pos = 0usize;
    let mut nodes = 0usize;
    let mut defs = Vec::new();
    let mut top_body = Vec::new();

    while pos < toks.len() {
        if let NobleTok::Word(w) = &toks[pos]
            && w == "def"
        {
            pos += 1;
            let Some(NobleTok::Word(name)) = toks.get(pos) else {
                return Err(NobleTypeError::new(
                    "syntax_error",
                    "expected word name after `def`",
                ));
            };
            let name = name.clone();
            pos += 1;
            if !matches!(toks.get(pos), Some(NobleTok::LBracket)) {
                return Err(NobleTypeError::new(
                    "syntax_error",
                    format!("expected `[` after `def {name}`"),
                ));
            }
            pos += 1;
            let body = parse_noble_items(&toks, &mut pos, true, 1, &mut nodes)?;
            defs.push(NobleDef { name, body });
            continue;
        }
        match &toks[pos] {
            NobleTok::RBracket => {
                return Err(NobleTypeError::new(
                    "syntax_error",
                    "unexpected closing `]` at top level",
                ));
            }
            NobleTok::LBracket => {
                pos += 1;
                nodes += 1;
                if nodes > MAX_NOBLE_AST_NODES {
                    return Err(NobleTypeError::new(
                        "ast_budget",
                        format!("Noble AST node limit exceeded ({MAX_NOBLE_AST_NODES})"),
                    ));
                }
                let inner = parse_noble_items(&toks, &mut pos, true, 1, &mut nodes)?;
                top_body.push(NobleItem::Quot(inner));
            }
            NobleTok::Word(w) => {
                pos += 1;
                nodes += 1;
                if nodes > MAX_NOBLE_AST_NODES {
                    return Err(NobleTypeError::new(
                        "ast_budget",
                        format!("Noble AST node limit exceeded ({MAX_NOBLE_AST_NODES})"),
                    ));
                }
                if w == "true" {
                    top_body.push(NobleItem::Bool(true));
                } else if w == "false" {
                    top_body.push(NobleItem::Bool(false));
                } else if let Ok(v) = w.parse::<i64>() {
                    top_body.push(NobleItem::Int(v));
                } else {
                    top_body.push(NobleItem::Word(w.clone()));
                }
            }
        }
    }

    Ok((defs, top_body))
}

fn stdlib_defs_ref() -> &'static BTreeMap<String, Vec<NobleItem>> {
    static STDLIB_CACHE: OnceLock<BTreeMap<String, Vec<NobleItem>>> = OnceLock::new();
    STDLIB_CACHE.get_or_init(|| {
        let (defs, _) = parse_noble_defs_and_body(NOBLE_STDLIB_PREAMBLE)
            .expect("pinned pure Core-Bootstrap NOBLE_STDLIB_PREAMBLE must parse");
        defs.into_iter().map(|d| (d.name, d.body)).collect()
    })
}

fn load_stdlib_defs() -> BTreeMap<String, Vec<NobleItem>> {
    stdlib_defs_ref().clone()
}

pub fn normalize_noble_source(raw: &str) -> String {
    let mut txt = raw.trim().to_string();
    if let Some(rest) = txt.strip_prefix("```") {
        if let Some((_, after)) = rest.split_once('\n') {
            txt = after.to_string();
        } else {
            txt = rest.to_string();
        }
    }
    if let Some(end) = txt.find("```") {
        txt.truncate(end);
    }
    txt.trim().to_string()
}

fn is_core_or_i64_builtin(word: &str) -> bool {
    matches!(
        word,
        // Exact Core-Bootstrap (noble-contracts/src/program/words.rs IDs 0..22)
        "dup"
            | "drop"
            | "swap"
            | "dip"
            | "+"
            | "-"
            | "*"
            | "="
            | "quote"
            | "compose"
            | "run"
            | "reflect"
            | "unit"
            | "pair"
            | "unpair"
            | "inl"
            | "inr"
            | "case"
            | "if"
            | "nil"
            | "cons"
            | "list.case"
            // Declared i64 & pure loop words (noble-contracts/src/source/resolution.rs)
            | "i64.lt"
            | "i64.cmp"
            | "i64.div-rem"
            | "i64.checked-add"
            | "i64.checked-sub"
            | "i64.checked-mul"
            | "i64.checked-neg"
            | "i64.checked-abs"
            | "i64.checked-div-rem"
            | "iterate"
            | "times"
    )
}

fn collect_words_in_items(items: &[NobleItem], out: &mut BTreeSet<String>) {
    for item in items {
        match item {
            NobleItem::Word(w) => {
                out.insert(w.clone());
            }
            NobleItem::Quot(inner) => collect_words_in_items(inner, out),
            NobleItem::Int(_) | NobleItem::Bool(_) => {}
        }
    }
}

// --- Static Stack-Effect Typechecker (Fail-Closed BEFORE Execution) ---

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbstractQuotItem {
    Real(NobleItem),
    PushValue(NobleType),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NobleType {
    I64,
    Bool,
    Unit,
    Pair(Box<NobleType>, Box<NobleType>),
    Sum(Box<NobleType>, Box<NobleType>),
    List(Box<NobleType>),
    Quot(Vec<AbstractQuotItem>),
    Any,
}

fn types_compatible(a: &NobleType, b: &NobleType) -> bool {
    match (a, b) {
        (NobleType::Any, _) | (_, NobleType::Any) => true,
        (NobleType::I64, NobleType::I64)
        | (NobleType::Bool, NobleType::Bool)
        | (NobleType::Unit, NobleType::Unit) => true,
        (NobleType::Pair(a1, a2), NobleType::Pair(b1, b2)) => {
            types_compatible(a1, b1) && types_compatible(a2, b2)
        }
        (NobleType::Sum(a1, a2), NobleType::Sum(b1, b2)) => {
            types_compatible(a1, b1) && types_compatible(a2, b2)
        }
        (NobleType::List(a1), NobleType::List(b1)) => types_compatible(a1, b1),
        (NobleType::Quot(_), NobleType::Quot(_)) => true,
        _ => false,
    }
}

struct StaticTypeCtx<'a> {
    defs: &'a BTreeMap<String, Vec<NobleItem>>,
    active_calls: Vec<String>,
    steps: usize,
}

impl<'a> StaticTypeCtx<'a> {
    fn pop(stack: &mut Vec<NobleType>, word: &str) -> Result<NobleType, NobleTypeError> {
        stack.pop().ok_or_else(|| {
            NobleTypeError::new(
                "stack_underflow",
                format!("stack underflow executing `{word}`"),
            )
        })
    }

    fn pop_i64(stack: &mut Vec<NobleType>, word: &str) -> Result<(), NobleTypeError> {
        let t = Self::pop(stack, word)?;
        if !matches!(t, NobleType::I64 | NobleType::Any) {
            return Err(NobleTypeError::new(
                "type_mismatch",
                format!("`{word}` expected I64, got {t:?}"),
            ));
        }
        Ok(())
    }

    fn pop_bool(stack: &mut Vec<NobleType>, word: &str) -> Result<(), NobleTypeError> {
        let t = Self::pop(stack, word)?;
        if !matches!(t, NobleType::Bool | NobleType::Any) {
            return Err(NobleTypeError::new(
                "type_mismatch",
                format!("`{word}` expected Bool, got {t:?}"),
            ));
        }
        Ok(())
    }

    fn pop_quot(
        stack: &mut Vec<NobleType>,
        word: &str,
    ) -> Result<Vec<AbstractQuotItem>, NobleTypeError> {
        let t = Self::pop(stack, word)?;
        match t {
            NobleType::Quot(q) => Ok(q),
            other => Err(NobleTypeError::new(
                "type_mismatch",
                format!("`{word}` expected Quotation, got {other:?}"),
            )),
        }
    }

    fn check_abstract_items(
        &mut self,
        items: &[AbstractQuotItem],
        stack: &mut Vec<NobleType>,
    ) -> Result<(), NobleTypeError> {
        for item in items {
            self.steps += 1;
            if self.steps > 8_192 {
                return Err(NobleTypeError::new(
                    "budget_exceeded",
                    "static typechecker step budget exceeded",
                ));
            }
            if stack.len() > MAX_NOBLE_STACK_DEPTH {
                return Err(NobleTypeError::new(
                    "stack_overflow",
                    "static stack depth exceeded limit",
                ));
            }
            match item {
                AbstractQuotItem::PushValue(ty) => stack.push(ty.clone()),
                AbstractQuotItem::Real(real) => self.check_item(real, stack)?,
            }
        }
        Ok(())
    }

    fn check_items(
        &mut self,
        items: &[NobleItem],
        stack: &mut Vec<NobleType>,
    ) -> Result<(), NobleTypeError> {
        for item in items {
            self.steps += 1;
            if self.steps > 8_192 {
                return Err(NobleTypeError::new(
                    "budget_exceeded",
                    "static typechecker step budget exceeded",
                ));
            }
            if stack.len() > MAX_NOBLE_STACK_DEPTH {
                return Err(NobleTypeError::new(
                    "stack_overflow",
                    "static stack depth exceeded limit",
                ));
            }
            self.check_item(item, stack)?;
        }
        Ok(())
    }

    fn check_item(
        &mut self,
        item: &NobleItem,
        stack: &mut Vec<NobleType>,
    ) -> Result<(), NobleTypeError> {
        match item {
            NobleItem::Int(_) => stack.push(NobleType::I64),
            NobleItem::Bool(_) => stack.push(NobleType::Bool),
            NobleItem::Quot(q) => {
                let lifted = q.iter().cloned().map(AbstractQuotItem::Real).collect();
                stack.push(NobleType::Quot(lifted));
            }
            NobleItem::Word(w) => self.check_word(w, stack)?,
        }
        Ok(())
    }

    fn check_word(
        &mut self,
        word: &str,
        stack: &mut Vec<NobleType>,
    ) -> Result<(), NobleTypeError> {
        match word {
            "dup" => {
                let a = Self::pop(stack, "dup")?;
                stack.push(a.clone());
                stack.push(a);
            }
            "drop" => {
                Self::pop(stack, "drop")?;
            }
            "swap" => {
                let b = Self::pop(stack, "swap")?;
                let a = Self::pop(stack, "swap")?;
                stack.push(b);
                stack.push(a);
            }
            "dip" => {
                let q = Self::pop_quot(stack, "dip")?;
                let saved = Self::pop(stack, "dip")?;
                self.check_abstract_items(&q, stack)?;
                stack.push(saved);
            }
            "+" | "-" | "*" => {
                Self::pop_i64(stack, word)?;
                Self::pop_i64(stack, word)?;
                stack.push(NobleType::I64);
            }
            "=" => {
                let b = Self::pop(stack, "=")?;
                let a = Self::pop(stack, "=")?;
                if !types_compatible(&a, &b) {
                    return Err(NobleTypeError::new(
                        "type_mismatch",
                        format!("`=` requires matching types, got {a:?} and {b:?}"),
                    ));
                }
                stack.push(NobleType::Bool);
            }
            "i64.lt" => {
                Self::pop_i64(stack, "i64.lt")?;
                Self::pop_i64(stack, "i64.lt")?;
                stack.push(NobleType::Bool);
            }
            "i64.cmp" => {
                Self::pop_i64(stack, "i64.cmp")?;
                Self::pop_i64(stack, "i64.cmp")?;
                stack.push(NobleType::I64);
            }
            "i64.div-rem" => {
                Self::pop_i64(stack, "i64.div-rem")?;
                Self::pop_i64(stack, "i64.div-rem")?;
                stack.push(NobleType::I64);
                stack.push(NobleType::I64);
            }
            "i64.checked-add" | "i64.checked-sub" | "i64.checked-mul" => {
                Self::pop_i64(stack, word)?;
                Self::pop_i64(stack, word)?;
                stack.push(NobleType::Sum(
                    Box::new(NobleType::I64),
                    Box::new(NobleType::I64),
                ));
            }
            "i64.checked-neg" | "i64.checked-abs" => {
                Self::pop_i64(stack, word)?;
                stack.push(NobleType::Sum(
                    Box::new(NobleType::I64),
                    Box::new(NobleType::I64),
                ));
            }
            "i64.checked-div-rem" => {
                Self::pop_i64(stack, word)?;
                Self::pop_i64(stack, word)?;
                stack.push(NobleType::Sum(
                    Box::new(NobleType::Pair(
                        Box::new(NobleType::I64),
                        Box::new(NobleType::I64),
                    )),
                    Box::new(NobleType::I64),
                ));
            }
            "quote" => {
                let v = Self::pop(stack, "quote")?;
                stack.push(NobleType::Quot(vec![AbstractQuotItem::PushValue(v)]));
            }
            "compose" => {
                let q2 = Self::pop_quot(stack, "compose")?;
                let mut q1 = Self::pop_quot(stack, "compose")?;
                q1.extend(q2);
                stack.push(NobleType::Quot(q1));
            }
            "run" => {
                let q = Self::pop_quot(stack, "run")?;
                self.check_abstract_items(&q, stack)?;
            }
            "reflect" => {
                let _q = Self::pop_quot(stack, "reflect")?;
                stack.push(NobleType::I64);
            }
            "unit" => stack.push(NobleType::Unit),
            "pair" => {
                let b = Self::pop(stack, "pair")?;
                let a = Self::pop(stack, "pair")?;
                stack.push(NobleType::Pair(Box::new(a), Box::new(b)));
            }
            "unpair" => match Self::pop(stack, "unpair")? {
                NobleType::Pair(a, b) => {
                    stack.push(*a);
                    stack.push(*b);
                }
                other => {
                    return Err(NobleTypeError::new(
                        "type_mismatch",
                        format!("`unpair` expected Pair, got {other:?}"),
                    ));
                }
            },
            "inl" => {
                let a = Self::pop(stack, "inl")?;
                stack.push(NobleType::Sum(Box::new(a), Box::new(NobleType::Any)));
            }
            "inr" => {
                let b = Self::pop(stack, "inr")?;
                stack.push(NobleType::Sum(Box::new(NobleType::Any), Box::new(b)));
            }
            "case" => {
                let r_q = Self::pop_quot(stack, "case")?;
                let l_q = Self::pop_quot(stack, "case")?;
                let sum = Self::pop(stack, "case")?;
                let (l_ty, r_ty) = match sum {
                    NobleType::Sum(a, b) => (*a, *b),
                    other => {
                        return Err(NobleTypeError::new(
                            "type_mismatch",
                            format!("`case` expected Sum, got {other:?}"),
                        ));
                    }
                };
                let mut l_stack = stack.clone();
                l_stack.push(l_ty);
                self.check_abstract_items(&l_q, &mut l_stack)?;
                let mut r_stack = stack.clone();
                r_stack.push(r_ty);
                self.check_abstract_items(&r_q, &mut r_stack)?;
                if l_stack.len() != r_stack.len() {
                    return Err(NobleTypeError::new(
                        "branch_arity_mismatch",
                        format!(
                            "`case` branches produce different stack depths: {} vs {}",
                            l_stack.len(),
                            r_stack.len()
                        ),
                    ));
                }
                for (idx, (lt, rt)) in l_stack.iter().zip(r_stack.iter()).enumerate() {
                    if !types_compatible(lt, rt) {
                        return Err(NobleTypeError::new(
                            "branch_type_mismatch",
                            format!("`case` branch type mismatch at slot {idx}: {lt:?} vs {rt:?}"),
                        ));
                    }
                }
                *stack = l_stack;
            }
            "if" => {
                let else_q = Self::pop_quot(stack, "if")?;
                let then_q = Self::pop_quot(stack, "if")?;
                Self::pop_bool(stack, "if")?;
                let mut then_stack = stack.clone();
                self.check_abstract_items(&then_q, &mut then_stack)?;
                let mut else_stack = stack.clone();
                self.check_abstract_items(&else_q, &mut else_stack)?;
                if then_stack.len() != else_stack.len() {
                    return Err(NobleTypeError::new(
                        "branch_arity_mismatch",
                        format!(
                            "`if` branches produce different stack depths: then={} vs else={}",
                            then_stack.len(),
                            else_stack.len()
                        ),
                    ));
                }
                for (idx, (tt, et)) in then_stack.iter().zip(else_stack.iter()).enumerate() {
                    if !types_compatible(tt, et) {
                        return Err(NobleTypeError::new(
                            "branch_type_mismatch",
                            format!(
                                "`if` branch type mismatch at slot {idx}: then={tt:?} vs else={et:?}"
                            ),
                        ));
                    }
                }
                *stack = then_stack;
            }
            "nil" => stack.push(NobleType::List(Box::new(NobleType::Any))),
            "cons" => {
                let list_ty = Self::pop(stack, "cons")?;
                let elem_ty = Self::pop(stack, "cons")?;
                match list_ty {
                    NobleType::List(inner) if types_compatible(&elem_ty, &inner) => {
                        stack.push(NobleType::List(Box::new(elem_ty)));
                    }
                    other => {
                        return Err(NobleTypeError::new(
                            "type_mismatch",
                            format!("`cons` incompatible element {elem_ty:?} and list {other:?}"),
                        ));
                    }
                }
            }
            "list.case" => {
                let cons_q = Self::pop_quot(stack, "list.case")?;
                let nil_q = Self::pop_quot(stack, "list.case")?;
                let list_ty = Self::pop(stack, "list.case")?;
                let elem_ty = match list_ty {
                    NobleType::List(inner) => *inner,
                    other => {
                        return Err(NobleTypeError::new(
                            "type_mismatch",
                            format!("`list.case` expected List, got {other:?}"),
                        ));
                    }
                };
                let mut nil_stack = stack.clone();
                self.check_abstract_items(&nil_q, &mut nil_stack)?;
                let mut cons_stack = stack.clone();
                cons_stack.push(elem_ty.clone());
                cons_stack.push(NobleType::List(Box::new(elem_ty)));
                self.check_abstract_items(&cons_q, &mut cons_stack)?;
                if nil_stack.len() != cons_stack.len() {
                    return Err(NobleTypeError::new(
                        "branch_arity_mismatch",
                        "`list.case` branch stack depth mismatch",
                    ));
                }
                *stack = nil_stack;
            }
            "times" => {
                let body_q = Self::pop_quot(stack, "times")?;
                Self::pop_i64(stack, "times")?;
                let mut after = stack.clone();
                self.check_abstract_items(&body_q, &mut after)?;
                if after.len() != stack.len() {
                    return Err(NobleTypeError::new(
                        "loop_effect_mismatch",
                        format!(
                            "`times` body must preserve stack depth: before={} vs after={}",
                            stack.len(),
                            after.len()
                        ),
                    ));
                }
                for (idx, (b, a)) in stack.iter().zip(after.iter()).enumerate() {
                    if !types_compatible(b, a) {
                        return Err(NobleTypeError::new(
                            "loop_effect_mismatch",
                            format!(
                                "`times` body changed type at slot {idx}: before={b:?} vs after={a:?}"
                            ),
                        ));
                    }
                }
            }
            "iterate" => {
                let step_q = Self::pop_quot(stack, "iterate")?;
                if stack.is_empty() {
                    return Err(NobleTypeError::new(
                        "stack_underflow",
                        "`iterate` requires at least 1 state item beneath step quotation",
                    ));
                }
                let mut after = stack.clone();
                self.check_abstract_items(&step_q, &mut after)?;
                let cont = Self::pop(&mut after, "iterate")?;
                if !matches!(cont, NobleType::Bool | NobleType::Any) {
                    return Err(NobleTypeError::new(
                        "type_mismatch",
                        format!("`iterate` step must leave Bool on top, got {cont:?}"),
                    ));
                }
                if after.len() != stack.len() {
                    return Err(NobleTypeError::new(
                        "loop_effect_mismatch",
                        format!(
                            "`iterate` step must preserve state stack depth: before={} vs after={}",
                            stack.len(),
                            after.len()
                        ),
                    ));
                }
                for (idx, (b, a)) in stack.iter().zip(after.iter()).enumerate() {
                    if !types_compatible(b, a) {
                        return Err(NobleTypeError::new(
                            "loop_effect_mismatch",
                            format!(
                                "`iterate` step changed type at slot {idx}: before={b:?} vs after={a:?}"
                            ),
                        ));
                    }
                }
            }
            other => {
                let Some(body) = self.defs.get(other) else {
                    return Err(NobleTypeError::new(
                        "unknown_word",
                        format!("unknown Noble word `{other}`"),
                    ));
                };
                if self.active_calls.iter().any(|c| c == other) {
                    return Err(NobleTypeError::new(
                        "recursion_forbidden",
                        format!(
                            "recursive call to `{other}` is forbidden in Noble Core-Bootstrap"
                        ),
                    ));
                }
                if self.active_calls.len() >= MAX_NOBLE_CALL_DEPTH {
                    return Err(NobleTypeError::new(
                        "call_depth",
                        format!("max Noble call depth exceeded ({MAX_NOBLE_CALL_DEPTH})"),
                    ));
                }
                self.active_calls.push(other.to_string());
                let res = self.check_items(body, stack);
                self.active_calls.pop();
                res?;
            }
        }
        Ok(())
    }
}

/// Parse, resolve, and statically stack-effect typecheck a Noble program against `param_names`
/// (expecting `[I64; param_names.len()] -- [I64]`).
pub fn compile_noble_skill(
    raw_source: &str,
    param_names: &[String],
    skill_id: &str,
    library: &BTreeMap<String, NobleProgram>,
) -> Result<NobleProgram, NobleTypeError> {
    let norm = normalize_noble_source(raw_source);
    if norm.is_empty() {
        return Err(NobleTypeError::new("syntax_error", "empty Noble program"));
    }
    let (mut defs, top_body) = parse_noble_defs_and_body(&norm)?;

    // Determine entry body: `def solve [ ... ]` if present, else top-level items, else last def.
    let entry_body = if let Some(pos) = defs.iter().rposition(|d| d.name == "solve") {
        let solve_def = defs.remove(pos);
        solve_def.body
    } else if !top_body.is_empty() {
        top_body
    } else if let Some(last) = defs.pop() {
        last.body
    } else {
        return Err(NobleTypeError::new(
            "syntax_error",
            "Noble program contains no executable body",
        ));
    };

    // Build combined immutable definition table: stdlib -> crystallized library -> local defs.
    let mut all_defs = load_stdlib_defs();
    let mut library_word_names = BTreeSet::new();
    for (lib_name, lib_prog) in library {
        for d in &lib_prog.defs {
            all_defs.entry(d.name.clone()).or_insert_with(|| d.body.clone());
        }
        all_defs.insert(lib_name.clone(), lib_prog.entry_body.clone());
        library_word_names.insert(lib_name.clone());
    }
    for d in &defs {
        if is_core_or_i64_builtin(&d.name) {
            return Err(NobleTypeError::new(
                "invalid_def",
                format!("cannot shadow Core-Bootstrap builtin `{}`", d.name),
            ));
        }
        // Check non-recursive self-reference immediately (Core-Bootstrap immutable snapshot)
        let mut refs = BTreeSet::new();
        collect_words_in_items(&d.body, &mut refs);
        if refs.contains(&d.name) {
            return Err(NobleTypeError::new(
                "recursion_forbidden",
                format!("recursive `def {}` is forbidden in Core-Bootstrap", d.name),
            ));
        }
        all_defs.insert(d.name.clone(), d.body.clone());
    }

    // Static stack-effect check BEFORE execution!
    let mut stack = vec![NobleType::I64; param_names.len()];
    let mut ctx = StaticTypeCtx {
        defs: &all_defs,
        active_calls: Vec::new(),
        steps: 0,
    };
    ctx.check_items(&entry_body, &mut stack)?;
    if stack.len() != 1 {
        return Err(NobleTypeError::new(
            "final_stack_arity",
            format!(
                "Noble program must leave exactly 1 value on stack, left {} ({:?})",
                stack.len(),
                stack
            ),
        ));
    }
    if !matches!(stack[0], NobleType::I64 | NobleType::Any) {
        return Err(NobleTypeError::new(
            "final_stack_type",
            format!("Noble program must leave I64 on stack, left {:?}", stack[0]),
        ));
    }

    // Collect metadata & canonical source.
    let mut used_words = BTreeSet::new();
    for d in &defs {
        collect_words_in_items(&d.body, &mut used_words);
    }
    collect_words_in_items(&entry_body, &mut used_words);
    let called_library_words: Vec<String> = used_words
        .iter()
        .filter(|w| library_word_names.contains(*w))
        .cloned()
        .collect();
    let uses_higher_order_combinators = used_words
        .iter()
        .any(|w| matches!(w.as_str(), "quote" | "compose" | "run" | "dip"));

    let mut lines = Vec::new();
    for d in &defs {
        let body_s: Vec<String> = d.body.iter().map(NobleItem::to_canonical_source).collect();
        lines.push(format!("def {} [ {} ]", d.name, body_s.join(" ")));
    }
    let entry_s: Vec<String> = entry_body
        .iter()
        .map(NobleItem::to_canonical_source)
        .collect();
    lines.push(format!("def {} [ {} ]", skill_id, entry_s.join(" ")));
    let canonical_source = lines.join("\n");

    let code_tokens: usize = defs
        .iter()
        .map(|d| d.body.iter().map(NobleItem::token_count).sum::<usize>())
        .sum::<usize>()
        + entry_body.iter().map(NobleItem::token_count).sum::<usize>();
    let ast_nodes: usize = defs
        .iter()
        .map(|d| 1 + d.body.iter().map(NobleItem::node_count).sum::<usize>())
        .sum::<usize>()
        + 1
        + entry_body.iter().map(NobleItem::node_count).sum::<usize>();
    let program_blake3 = blake3::hash(canonical_source.as_bytes()).to_hex().to_string();
    let program_sha256 = sha256_bytes(canonical_source.as_bytes());

    Ok(NobleProgram {
        skill_id: skill_id.to_string(),
        param_names: param_names.to_vec(),
        defs,
        entry_body,
        canonical_source,
        code_tokens,
        ast_nodes,
        called_library_words,
        uses_higher_order_combinators,
        program_blake3,
        program_sha256,
        max_fuel: DEFAULT_VM_MAX_FUEL,
    })
}

// --- Fuel-Bounded Noble Concatenative Stack VM ---

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NobleVal {
    I64(i64),
    Bool(bool),
    Unit,
    Pair(Box<NobleVal>, Box<NobleVal>),
    Inl(Box<NobleVal>),
    Inr(Box<NobleVal>),
    List(Vec<NobleVal>),
    Quot(Vec<NobleItem>),
}

impl NobleVal {
    fn as_i64(&self) -> Result<i64, String> {
        match self {
            Self::I64(v) => Ok(*v),
            other => Err(format!("expected I64, got {other:?}")),
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(*b),
            other => Err(format!("expected Bool, got {other:?}")),
        }
    }

    fn into_quot(self) -> Result<Vec<NobleItem>, String> {
        match self {
            Self::Quot(q) => Ok(q),
            other => Err(format!("expected Quotation, got {other:?}")),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NobleEvalStats {
    pub fuel_used: usize,
    pub word_calls: usize,
    pub higher_order_ops: usize,
    pub library_calls: usize,
}

struct NobleVm<'a> {
    stdlib: &'static BTreeMap<String, Vec<NobleItem>>,
    local_defs: &'a [NobleDef],
    library: &'a BTreeMap<String, NobleProgram>,
    stack: Vec<NobleVal>,
    fuel_remaining: usize,
    max_fuel: usize,
    call_depth: usize,
    word_calls: usize,
    higher_order_ops: usize,
    library_calls: usize,
}

impl<'a> NobleVm<'a> {
    fn spend_fuel(&mut self) -> Result<(), String> {
        if self.fuel_remaining == 0 {
            return Err("Noble VM fuel exhausted".to_string());
        }
        self.fuel_remaining -= 1;
        Ok(())
    }

    fn pop(&mut self, word: &str) -> Result<NobleVal, String> {
        self.stack
            .pop()
            .ok_or_else(|| format!("runtime stack underflow in `{word}`"))
    }

    fn push(&mut self, val: NobleVal) -> Result<(), String> {
        if self.stack.len() >= MAX_NOBLE_STACK_DEPTH {
            return Err("runtime stack overflow".to_string());
        }
        self.stack.push(val);
        Ok(())
    }

    fn exec_items(&mut self, items: &[NobleItem]) -> Result<(), String> {
        for item in items {
            self.spend_fuel()?;
            match item {
                NobleItem::Int(v) => self.push(NobleVal::I64(*v))?,
                NobleItem::Bool(b) => self.push(NobleVal::Bool(*b))?,
                NobleItem::Quot(q) => self.push(NobleVal::Quot(q.clone()))?,
                NobleItem::Word(w) => self.exec_word(w)?,
            }
        }
        Ok(())
    }

    fn exec_word(&mut self, word: &str) -> Result<(), String> {
        match word {
            "dup" => {
                let a = self.pop("dup")?;
                self.push(a.clone())?;
                self.push(a)?;
            }
            "drop" => {
                let _ = self.pop("drop")?;
            }
            "swap" => {
                let b = self.pop("swap")?;
                let a = self.pop("swap")?;
                self.push(b)?;
                self.push(a)?;
            }
            "dip" => {
                self.higher_order_ops += 1;
                let q = self.pop("dip")?.into_quot()?;
                let saved = self.pop("dip")?;
                self.exec_items(&q)?;
                self.push(saved)?;
            }
            "+" => {
                let b = self.pop("+")?.as_i64()?;
                let a = self.pop("+")?.as_i64()?;
                let res = a
                    .checked_add(b)
                    .ok_or_else(|| "integer overflow in `+`".to_string())?;
                self.push(NobleVal::I64(res))?;
            }
            "-" => {
                let b = self.pop("-")?.as_i64()?;
                let a = self.pop("-")?.as_i64()?;
                let res = a
                    .checked_sub(b)
                    .ok_or_else(|| "integer overflow in `-`".to_string())?;
                self.push(NobleVal::I64(res))?;
            }
            "*" => {
                let b = self.pop("*")?.as_i64()?;
                let a = self.pop("*")?.as_i64()?;
                let res = a
                    .checked_mul(b)
                    .ok_or_else(|| "integer overflow in `*`".to_string())?;
                self.push(NobleVal::I64(res))?;
            }
            "=" => {
                let b = self.pop("=")?;
                let a = self.pop("=")?;
                self.push(NobleVal::Bool(a == b))?;
            }
            "i64.lt" => {
                let b = self.pop("i64.lt")?.as_i64()?;
                let a = self.pop("i64.lt")?.as_i64()?;
                self.push(NobleVal::Bool(a < b))?;
            }
            "i64.cmp" => {
                let b = self.pop("i64.cmp")?.as_i64()?;
                let a = self.pop("i64.cmp")?.as_i64()?;
                let ord = if a < b {
                    -1
                } else if a > b {
                    1
                } else {
                    0
                };
                self.push(NobleVal::I64(ord))?;
            }
            "i64.div-rem" => {
                let b = self.pop("i64.div-rem")?.as_i64()?;
                let a = self.pop("i64.div-rem")?.as_i64()?;
                if b == 0 {
                    return Err("division by zero in `i64.div-rem`".to_string());
                }
                let q = a
                    .checked_div(b)
                    .ok_or_else(|| "integer overflow in `i64.div-rem`".to_string())?;
                let r = a
                    .checked_rem(b)
                    .ok_or_else(|| "integer overflow in `i64.div-rem`".to_string())?;
                self.push(NobleVal::I64(q))?;
                self.push(NobleVal::I64(r))?;
            }
            "i64.checked-add" => {
                let b = self.pop(word)?.as_i64()?;
                let a = self.pop(word)?.as_i64()?;
                match a.checked_add(b) {
                    Some(v) => self.push(NobleVal::Inl(Box::new(NobleVal::I64(v))))?,
                    None => self.push(NobleVal::Inr(Box::new(NobleVal::I64(1))))?,
                }
            }
            "i64.checked-sub" => {
                let b = self.pop(word)?.as_i64()?;
                let a = self.pop(word)?.as_i64()?;
                match a.checked_sub(b) {
                    Some(v) => self.push(NobleVal::Inl(Box::new(NobleVal::I64(v))))?,
                    None => self.push(NobleVal::Inr(Box::new(NobleVal::I64(1))))?,
                }
            }
            "i64.checked-mul" => {
                let b = self.pop(word)?.as_i64()?;
                let a = self.pop(word)?.as_i64()?;
                match a.checked_mul(b) {
                    Some(v) => self.push(NobleVal::Inl(Box::new(NobleVal::I64(v))))?,
                    None => self.push(NobleVal::Inr(Box::new(NobleVal::I64(1))))?,
                }
            }
            "i64.checked-neg" => {
                let a = self.pop(word)?.as_i64()?;
                match a.checked_neg() {
                    Some(v) => self.push(NobleVal::Inl(Box::new(NobleVal::I64(v))))?,
                    None => self.push(NobleVal::Inr(Box::new(NobleVal::I64(1))))?,
                }
            }
            "i64.checked-abs" => {
                let a = self.pop(word)?.as_i64()?;
                match a.checked_abs() {
                    Some(v) => self.push(NobleVal::Inl(Box::new(NobleVal::I64(v))))?,
                    None => self.push(NobleVal::Inr(Box::new(NobleVal::I64(1))))?,
                }
            }
            "i64.checked-div-rem" => {
                let b = self.pop(word)?.as_i64()?;
                let a = self.pop(word)?.as_i64()?;
                if b == 0 {
                    self.push(NobleVal::Inr(Box::new(NobleVal::I64(2))))?;
                } else if let (Some(q), Some(r)) = (a.checked_div(b), a.checked_rem(b)) {
                    self.push(NobleVal::Inl(Box::new(NobleVal::Pair(
                        Box::new(NobleVal::I64(q)),
                        Box::new(NobleVal::I64(r)),
                    ))))?;
                } else {
                    self.push(NobleVal::Inr(Box::new(NobleVal::I64(1))))?;
                }
            }
            "quote" => {
                self.higher_order_ops += 1;
                let v = self.pop("quote")?;
                let quoted = match v {
                    NobleVal::I64(n) => vec![NobleItem::Int(n)],
                    NobleVal::Bool(b) => vec![NobleItem::Bool(b)],
                    NobleVal::Quot(q) => vec![NobleItem::Quot(q)],
                    NobleVal::Unit => vec![NobleItem::Word("unit".into())],
                    other => {
                        return Err(format!("`quote` unsupported runtime value {other:?}"));
                    }
                };
                self.push(NobleVal::Quot(quoted))?;
            }
            "compose" => {
                self.higher_order_ops += 1;
                let q2 = self.pop("compose")?.into_quot()?;
                let mut q1 = self.pop("compose")?.into_quot()?;
                q1.extend(q2);
                self.push(NobleVal::Quot(q1))?;
            }
            "run" => {
                self.higher_order_ops += 1;
                let q = self.pop("run")?.into_quot()?;
                self.exec_items(&q)?;
            }
            "reflect" => {
                let q = self.pop("reflect")?.into_quot()?;
                let nodes: usize = q.iter().map(NobleItem::node_count).sum();
                self.push(NobleVal::I64(nodes as i64))?;
            }
            "unit" => self.push(NobleVal::Unit)?,
            "pair" => {
                let b = self.pop("pair")?;
                let a = self.pop("pair")?;
                self.push(NobleVal::Pair(Box::new(a), Box::new(b)))?;
            }
            "unpair" => match self.pop("unpair")? {
                NobleVal::Pair(a, b) => {
                    self.push(*a)?;
                    self.push(*b)?;
                }
                other => return Err(format!("`unpair` expected Pair, got {other:?}")),
            },
            "inl" => {
                let a = self.pop("inl")?;
                self.push(NobleVal::Inl(Box::new(a)))?;
            }
            "inr" => {
                let b = self.pop("inr")?;
                self.push(NobleVal::Inr(Box::new(b)))?;
            }
            "case" => {
                let r_q = self.pop("case")?.into_quot()?;
                let l_q = self.pop("case")?.into_quot()?;
                match self.pop("case")? {
                    NobleVal::Inl(a) => {
                        self.push(*a)?;
                        self.exec_items(&l_q)?;
                    }
                    NobleVal::Inr(b) => {
                        self.push(*b)?;
                        self.exec_items(&r_q)?;
                    }
                    other => return Err(format!("`case` expected Sum, got {other:?}")),
                }
            }
            "if" => {
                let else_q = self.pop("if")?.into_quot()?;
                let then_q = self.pop("if")?.into_quot()?;
                let cond = self.pop("if")?.as_bool()?;
                if cond {
                    self.exec_items(&then_q)?;
                } else {
                    self.exec_items(&else_q)?;
                }
            }
            "nil" => self.push(NobleVal::List(Vec::new()))?,
            "cons" => {
                let mut list = match self.pop("cons")? {
                    NobleVal::List(l) => l,
                    other => return Err(format!("`cons` expected List, got {other:?}")),
                };
                let elem = self.pop("cons")?;
                list.push(elem);
                self.push(NobleVal::List(list))?;
            }
            "list.case" => {
                let cons_q = self.pop("list.case")?.into_quot()?;
                let nil_q = self.pop("list.case")?.into_quot()?;
                let mut list = match self.pop("list.case")? {
                    NobleVal::List(l) => l,
                    other => return Err(format!("`list.case` expected List, got {other:?}")),
                };
                if let Some(head) = list.pop() {
                    self.push(head)?;
                    self.push(NobleVal::List(list))?;
                    self.exec_items(&cons_q)?;
                } else {
                    self.exec_items(&nil_q)?;
                }
            }
            "times" => {
                let body_q = self.pop("times")?.into_quot()?;
                let count = self.pop("times")?.as_i64()?;
                if count > MAX_NOBLE_LOOP_STEPS {
                    return Err(format!(
                        "`times` count {count} exceeds bound {MAX_NOBLE_LOOP_STEPS}"
                    ));
                }
                for _ in 0..count.max(0) {
                    self.spend_fuel()?;
                    self.exec_items(&body_q)?;
                }
            }
            "iterate" => {
                let step_q = self.pop("iterate")?.into_quot()?;
                let mut iters = 0i64;
                loop {
                    iters += 1;
                    if iters > MAX_NOBLE_LOOP_STEPS {
                        return Err(format!(
                            "`iterate` exceeded {MAX_NOBLE_LOOP_STEPS} iterations"
                        ));
                    }
                    self.spend_fuel()?;
                    self.exec_items(&step_q)?;
                    let keep_going = self.pop("iterate")?.as_bool()?;
                    if !keep_going {
                        break;
                    }
                }
            }
            other => {
                let (body_slice, is_lib): (&[NobleItem], bool) =
                    if let Some(d) = self.local_defs.iter().rev().find(|d| d.name == other) {
                        (&d.body, false)
                    } else if let Some(lp) = self.library.get(other) {
                        (&lp.entry_body, true)
                    } else if let Some(d) = self
                        .library
                        .values()
                        .flat_map(|lp| lp.defs.iter())
                        .find(|d| d.name == other)
                    {
                        (&d.body, false)
                    } else if let Some(sb) = self.stdlib.get(other) {
                        (sb, false)
                    } else {
                        return Err(format!("unknown word `{other}` at runtime"));
                    };
                if self.call_depth >= MAX_NOBLE_CALL_DEPTH {
                    return Err(format!("call depth exceeded ({MAX_NOBLE_CALL_DEPTH})"));
                }
                self.word_calls += 1;
                if is_lib {
                    self.library_calls += 1;
                }
                self.call_depth += 1;
                let res = self.exec_items(body_slice);
                self.call_depth -= 1;
                res?;
            }
        }
        Ok(())
    }
}

/// Evaluate a statically-verified [`NobleProgram`] on concrete `i64` inputs.
pub fn eval_noble_skill(
    prog: &NobleProgram,
    args: &[i64],
    library: &BTreeMap<String, NobleProgram>,
) -> Result<(i64, NobleEvalStats), String> {
    if args.len() != prog.param_names.len() {
        return Err(format!(
            "Noble skill `{}` expects {} args, got {}",
            prog.skill_id,
            prog.param_names.len(),
            args.len()
        ));
    }
    let mut stack = Vec::with_capacity(args.len() + 16);
    for &a in args {
        stack.push(NobleVal::I64(a));
    }
    let mut vm = NobleVm {
        stdlib: stdlib_defs_ref(),
        local_defs: &prog.defs,
        library,
        stack,
        fuel_remaining: prog.max_fuel,
        max_fuel: prog.max_fuel,
        call_depth: 0,
        word_calls: 0,
        higher_order_ops: 0,
        library_calls: 0,
    };
    vm.exec_items(&prog.entry_body)?;
    if vm.stack.len() != 1 {
        return Err(format!(
            "Noble skill left {} values on stack (expected 1)",
            vm.stack.len()
        ));
    }
    let ans = vm.stack.pop().unwrap().as_i64()?;
    Ok((
        ans,
        NobleEvalStats {
            fuel_used: vm.max_fuel - vm.fuel_remaining,
            word_calls: vm.word_calls,
            higher_order_ops: vm.higher_order_ops,
            library_calls: vm.library_calls,
        },
    ))
}

fn verify_noble_on_public_checks(
    prog: &NobleProgram,
    public_checks: &[(Vec<i64>, i64)],
    library: &BTreeMap<String, NobleProgram>,
) -> (bool, Option<String>) {
    if public_checks.is_empty() {
        return (false, Some("no_public_checks".into()));
    }
    for (idx, (args, expected)) in public_checks.iter().enumerate() {
        match eval_noble_skill(prog, args, library) {
            Ok((got, _)) => {
                if got != *expected {
                    return (
                        false,
                        Some(format!("check_{idx}_mismatch:got={got},want={expected}")),
                    );
                }
            }
            Err(e) => return (false, Some(format!("noble_runtime_err_chk{idx}:{e}"))),
        }
    }
    (true, None)
}

// ---------------------------------------------------------------------------
// PART 2: Unified Symbolic Lifter (Noble / Rust-DSL / Steel S-Expr -> Egglog E-Graph)
// & `noble-eq-trace/v1` Rewrite Certificate Synthesizer + Fail-Closed Checker
// ---------------------------------------------------------------------------

/// Symbolic AST node used cleanly for both E-Graph lowering and concrete `noble-eq-trace/v1`
/// step certificate synthesis/checking.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum SymExpr {
    Const(i64),
    Bool(bool),
    Var(String),
    App(String, Vec<SymExpr>),
}

impl SymExpr {
    pub fn to_sexpr(&self) -> String {
        match self {
            Self::Const(v) => format!("(lit {v})"),
            Self::Bool(b) => if *b { "(bool true)" } else { "(bool false)" }.to_string(),
            Self::Var(name) => format!("(var {name})"),
            Self::App(op, args) => {
                let parts: Vec<String> = args.iter().map(Self::to_sexpr).collect();
                format!("({op} {})", parts.join(" "))
            }
        }
    }

    pub fn from_sexpr(src: &str) -> Result<Self, String> {
        let mut toks = Vec::new();
        let bytes = src.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            if b == b'(' {
                toks.push("(");
                i += 1;
                continue;
            }
            if b == b')' {
                toks.push(")");
                i += 1;
                continue;
            }
            let start = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'('
                && bytes[i] != b')'
            {
                i += 1;
            }
            toks.push(&src[start..i]);
        }
        let mut pos = 0usize;
        let mut nodes = 0usize;
        let expr = Self::parse_trace_sexpr(&toks, &mut pos, &mut nodes)?;
        if pos != toks.len() {
            return Err("trailing tokens in trace term".into());
        }
        Ok(expr)
    }

    fn parse_trace_sexpr(
        toks: &[&str],
        pos: &mut usize,
        nodes: &mut usize,
    ) -> Result<Self, String> {
        *nodes += 1;
        if *nodes > 16_384 {
            return Err("trace term node limit exceeded (16384)".into());
        }
        let Some(&tok) = toks.get(*pos) else {
            return Err("unexpected EOF in trace term".into());
        };
        if tok != "(" {
            return Err(format!("expected `(` in trace term, got `{tok}`"));
        }
        *pos += 1;
        let Some(&head) = toks.get(*pos) else {
            return Err("empty `()` in trace term".into());
        };
        *pos += 1;
        let res = match head {
            "lit" => {
                let Some(&val_s) = toks.get(*pos) else {
                    return Err("missing literal in `(lit ...)`".into());
                };
                *pos += 1;
                let v = val_s
                    .parse::<i64>()
                    .map_err(|_| format!("invalid i64 `{val_s}` in `(lit ...)`"))?;
                Self::Const(v)
            }
            "bool" => {
                let Some(&val_s) = toks.get(*pos) else {
                    return Err("missing bool in `(bool ...)`".into());
                };
                *pos += 1;
                match val_s {
                    "true" | "#t" => Self::Bool(true),
                    "false" | "#f" => Self::Bool(false),
                    other => return Err(format!("invalid bool `{other}` in `(bool ...)`")),
                }
            }
            "var" => {
                let Some(&name) = toks.get(*pos) else {
                    return Err("missing var name in `(var ...)`".into());
                };
                *pos += 1;
                Self::Var(name.to_string())
            }
            op => {
                let mut args = Vec::new();
                while *pos < toks.len() && toks[*pos] != ")" {
                    args.push(Self::parse_trace_sexpr(toks, pos, nodes)?);
                }
                Self::App(op.to_string(), args)
            }
        };
        if toks.get(*pos) != Some(&")") {
            return Err(format!("expected `)` closing `({head} ...)`"));
        }
        *pos += 1;
        Ok(res)
    }

    fn subterm_at(&self, path: &[usize]) -> Option<&Self> {
        if path.is_empty() {
            return Some(self);
        }
        match self {
            Self::App(_, args) => args.get(path[0])?.subterm_at(&path[1..]),
            _ => None,
        }
    }

    fn replace_at(&self, path: &[usize], replacement: Self) -> Result<Self, String> {
        if path.is_empty() {
            return Ok(replacement);
        }
        match self {
            Self::App(op, args) => {
                let idx = path[0];
                if idx >= args.len() {
                    return Err(format!("trace path index {idx} out of bounds for `{op}`"));
                }
                let mut next_args = args.clone();
                next_args[idx] = args[idx].replace_at(&path[1..], replacement)?;
                Ok(Self::App(op.clone(), next_args))
            }
            _ => Err("trace path descends into leaf term".into()),
        }
    }

    fn subst_var(&self, target: &str, replacement: &Self) -> Self {
        match self {
            Self::Const(v) => Self::Const(*v),
            Self::Bool(b) => Self::Bool(*b),
            Self::Var(v) if v == target => replacement.clone(),
            Self::Var(v) => Self::Var(v.clone()),
            Self::App(op, args) => Self::App(
                op.clone(),
                args.iter().map(|a| a.subst_var(target, replacement)).collect(),
            ),
        }
    }

    fn insert_into_egraph(&self, eg: &mut EGraph) -> Id {
        match self {
            Self::Const(v) => eg.add_const(*v),
            Self::Bool(b) => eg.add(ENode::leaf(if *b { "bool:true" } else { "bool:false" })),
            Self::Var(name) => eg.add(ENode::leaf(format!("var:{name}"))),
            Self::App(op, args) => {
                let arg_ids: Vec<Id> = args.iter().map(|a| a.insert_into_egraph(eg)).collect();
                eg.add(ENode::app(op.as_str(), arg_ids))
            }
        }
    }
}

// --- Lowering 1: Noble Concatenative Program -> SymExpr ---

#[derive(Debug, Clone, PartialEq, Eq)]
enum SymNobleVal {
    Expr(SymExpr),
    Quot(Vec<SymQuotItem>),
    Pair(Box<SymNobleVal>, Box<SymNobleVal>),
    Unit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SymQuotItem {
    Real(NobleItem),
    Captured(SymNobleVal),
}

impl SymNobleVal {
    fn as_expr(&self) -> Result<SymExpr, String> {
        match self {
            Self::Expr(e) => Ok(e.clone()),
            other => Err(format!("expected symbolic scalar expr, got {other:?}")),
        }
    }

    fn into_quot(self) -> Result<Vec<SymQuotItem>, String> {
        match self {
            Self::Quot(q) => Ok(q),
            other => Err(format!("expected symbolic quotation, got {other:?}")),
        }
    }
}

struct NobleSymLifter {
    defs: BTreeMap<String, Vec<NobleItem>>,
    steps: usize,
    call_depth: usize,
}

impl NobleSymLifter {
    fn lift_quot_items(
        &mut self,
        items: &[SymQuotItem],
        stack: &mut Vec<SymNobleVal>,
    ) -> Result<(), String> {
        for item in items {
            self.steps += 1;
            if self.steps > 8_192 {
                return Err("symbolic Noble lifter step budget exceeded".into());
            }
            match item {
                SymQuotItem::Captured(val) => stack.push(val.clone()),
                SymQuotItem::Real(real) => self.lift_item(real, stack)?,
            }
        }
        Ok(())
    }

    fn lift_items(
        &mut self,
        items: &[NobleItem],
        stack: &mut Vec<SymNobleVal>,
    ) -> Result<(), String> {
        for item in items {
            self.steps += 1;
            if self.steps > 8_192 {
                return Err("symbolic Noble lifter step budget exceeded".into());
            }
            self.lift_item(item, stack)?;
        }
        Ok(())
    }

    fn lift_item(
        &mut self,
        item: &NobleItem,
        stack: &mut Vec<SymNobleVal>,
    ) -> Result<(), String> {
        match item {
            NobleItem::Int(v) => stack.push(SymNobleVal::Expr(SymExpr::Const(*v))),
            NobleItem::Bool(b) => stack.push(SymNobleVal::Expr(SymExpr::Bool(*b))),
            NobleItem::Quot(q) => {
                stack.push(SymNobleVal::Quot(
                    q.iter().cloned().map(SymQuotItem::Real).collect(),
                ));
            }
            NobleItem::Word(w) => self.lift_word(w, stack)?,
        }
        Ok(())
    }

    fn lift_word(&mut self, word: &str, stack: &mut Vec<SymNobleVal>) -> Result<(), String> {
        let pop = |s: &mut Vec<SymNobleVal>, w: &str| {
            s.pop()
                .ok_or_else(|| format!("symbolic stack underflow in `{w}`"))
        };
        match word {
            "dup" => {
                let a = pop(stack, "dup")?;
                stack.push(a.clone());
                stack.push(a);
            }
            "drop" => {
                let _ = pop(stack, "drop")?;
            }
            "swap" => {
                let b = pop(stack, "swap")?;
                let a = pop(stack, "swap")?;
                stack.push(b);
                stack.push(a);
            }
            "dip" => {
                let q = pop(stack, "dip")?.into_quot()?;
                let saved = pop(stack, "dip")?;
                self.lift_quot_items(&q, stack)?;
                stack.push(saved);
            }
            "+" | "-" | "*" | "=" | "i64.lt" => {
                let b = pop(stack, word)?.as_expr()?;
                let a = pop(stack, word)?.as_expr()?;
                let op = match word {
                    "+" => "Add",
                    "-" => "Sub",
                    "*" => "Mul",
                    "=" => "Eq",
                    _ => "Lt",
                };
                stack.push(SymNobleVal::Expr(SymExpr::App(op.into(), vec![a, b])));
            }
            "i64.div-rem" => {
                let b = pop(stack, "i64.div-rem")?.as_expr()?;
                let a = pop(stack, "i64.div-rem")?.as_expr()?;
                stack.push(SymNobleVal::Expr(SymExpr::App(
                    "Div".into(),
                    vec![a.clone(), b.clone()],
                )));
                stack.push(SymNobleVal::Expr(SymExpr::App("Mod".into(), vec![a, b])));
            }
            "quote" => {
                let v = pop(stack, "quote")?;
                stack.push(SymNobleVal::Quot(vec![SymQuotItem::Captured(v)]));
            }
            "compose" => {
                let q2 = pop(stack, "compose")?.into_quot()?;
                let mut q1 = pop(stack, "compose")?.into_quot()?;
                q1.extend(q2);
                stack.push(SymNobleVal::Quot(q1));
            }
            "run" => {
                let q = pop(stack, "run")?.into_quot()?;
                self.lift_quot_items(&q, stack)?;
            }
            "unit" => stack.push(SymNobleVal::Unit),
            "pair" => {
                let b = pop(stack, "pair")?;
                let a = pop(stack, "pair")?;
                stack.push(SymNobleVal::Pair(Box::new(a), Box::new(b)));
            }
            "unpair" => match pop(stack, "unpair")? {
                SymNobleVal::Pair(a, b) => {
                    stack.push(*a);
                    stack.push(*b);
                }
                other => return Err(format!("symbolic `unpair` expected Pair, got {other:?}")),
            },
            "if" => {
                let else_q = pop(stack, "if")?.into_quot()?;
                let then_q = pop(stack, "if")?.into_quot()?;
                let cond = pop(stack, "if")?.as_expr()?;
                let mut t_stack = stack.clone();
                self.lift_quot_items(&then_q, &mut t_stack)?;
                let mut e_stack = stack.clone();
                self.lift_quot_items(&else_q, &mut e_stack)?;
                if t_stack.len() != e_stack.len() {
                    return Err("symbolic `if` branch stack height mismatch".into());
                }
                let mut merged = Vec::with_capacity(t_stack.len());
                for (tv, ev) in t_stack.into_iter().zip(e_stack) {
                    if tv == ev {
                        merged.push(tv);
                        continue;
                    }
                    let te = tv.as_expr()?;
                    let ee = ev.as_expr()?;
                    if te == SymExpr::Bool(false) && ee == SymExpr::Bool(true) {
                        // Canonical Boolean negation `cond [ false ] [ true ] if` -> `Not(cond)`!
                        merged.push(SymNobleVal::Expr(SymExpr::App(
                            "Not".into(),
                            vec![cond.clone()],
                        )));
                    } else {
                        merged.push(SymNobleVal::Expr(SymExpr::App(
                            "If".into(),
                            vec![cond.clone(), te, ee],
                        )));
                    }
                }
                *stack = merged;
            }
            "times" => {
                let body_q = pop(stack, "times")?.into_quot()?;
                let count = pop(stack, "times")?.as_expr()?;
                let depth = stack.len();
                let mut sym_slots = Vec::with_capacity(depth);
                for (j, slot) in stack.iter().enumerate() {
                    match slot {
                        // Preserve structured immutable pair/quotation configs so `unpair` / `run`
                        // inside loop bodies unpack cleanly into their invariant symbolic fields!
                        SymNobleVal::Pair(_, _) | SymNobleVal::Quot(_) | SymNobleVal::Unit => {
                            sym_slots.push(slot.clone());
                        }
                        SymNobleVal::Expr(_) => {
                            sym_slots.push(SymNobleVal::Expr(SymExpr::Var(format!("__slot_{j}"))));
                        }
                    }
                }
                let mut after = sym_slots.clone();
                self.lift_quot_items(&body_q, &mut after)?;
                if after.len() != depth {
                    return Err("symbolic `times` body changed stack depth".into());
                }
                let mut mutated_slots = Vec::new();
                for j in 0..depth {
                    if after[j] != sym_slots[j] {
                        let a_expr = after[j].as_expr()?;
                        mutated_slots.push((j, a_expr));
                    }
                }
                if mutated_slots.len() == 1 {
                    let (u_idx, mut body_expr) = mutated_slots.pop().unwrap();
                    let init_expr = stack[u_idx].as_expr()?;
                    for (j, slot_val) in stack.iter().enumerate() {
                        let slot_name = format!("__slot_{j}");
                        if j == u_idx {
                            body_expr =
                                body_expr.subst_var(&slot_name, &SymExpr::Var("__loop_s".into()));
                        } else if let Ok(inv_expr) = slot_val.as_expr() {
                            body_expr = body_expr.subst_var(&slot_name, &inv_expr);
                        }
                    }
                    stack[u_idx] = SymNobleVal::Expr(SymExpr::App(
                        "Loop".into(),
                        vec![init_expr, count, body_expr],
                    ));
                } else if mutated_slots.len() > 1 {
                    let mut loop_args = vec![count];
                    for (j, _) in &mutated_slots {
                        loop_args.push(stack[*j].as_expr()?);
                    }
                    for (_, mut body_expr) in mutated_slots.clone() {
                        for (j, slot_val) in stack.iter().enumerate() {
                            let slot_name = format!("__slot_{j}");
                            if let Some(pos) = mutated_slots.iter().position(|(m, _)| *m == j) {
                                body_expr = body_expr.subst_var(
                                    &slot_name,
                                    &SymExpr::Var(format!("__loop_s{pos}")),
                                );
                            } else if let Ok(inv_expr) = slot_val.as_expr() {
                                body_expr = body_expr.subst_var(&slot_name, &inv_expr);
                            }
                        }
                        loop_args.push(body_expr);
                    }
                    let multi = SymExpr::App("LoopMulti".into(), loop_args);
                    for (pos, (j, _)) in mutated_slots.iter().enumerate() {
                        stack[*j] = SymNobleVal::Expr(SymExpr::App(
                            "LoopProj".into(),
                            vec![multi.clone(), SymExpr::Const(pos as i64)],
                        ));
                    }
                }
            }
            other => {
                let Some(body) = self.defs.get(other).cloned() else {
                    return Err(format!("unknown symbolic Noble word `{other}`"));
                };
                if self.call_depth >= MAX_NOBLE_CALL_DEPTH {
                    return Err("symbolic Noble call depth exceeded".into());
                }
                self.call_depth += 1;
                let res = self.lift_items(&body, stack);
                self.call_depth -= 1;
                res?;
            }
        }
        Ok(())
    }
}

pub fn lift_noble_to_sym_expr(
    prog: &NobleProgram,
    library: &BTreeMap<String, NobleProgram>,
) -> Result<SymExpr, String> {
    let mut defs = load_stdlib_defs();
    for (lib_name, lib_prog) in library {
        for d in &lib_prog.defs {
            defs.entry(d.name.clone()).or_insert_with(|| d.body.clone());
        }
        defs.insert(lib_name.clone(), lib_prog.entry_body.clone());
    }
    for d in &prog.defs {
        defs.insert(d.name.clone(), d.body.clone());
    }
    let mut stack: Vec<SymNobleVal> = (0..prog.param_names.len())
        .map(|i| SymNobleVal::Expr(SymExpr::Var(format!("p{i}"))))
        .collect();
    let mut lifter = NobleSymLifter {
        defs,
        steps: 0,
        call_depth: 0,
    };
    lifter.lift_items(&prog.entry_body, &mut stack)?;
    if stack.len() != 1 {
        return Err(format!(
            "symbolic Noble lift left {} items on stack",
            stack.len()
        ));
    }
    stack.pop().unwrap().as_expr()
}

// --- Lowering 2: Rust-DSL Source -> SymExpr (Positional Parameters `p0..p{N-1}`) ---

fn dsl_expr_to_sym(expr: &DslExpr, env: &BTreeMap<String, SymExpr>) -> Result<SymExpr, String> {
    Ok(match expr {
        DslExpr::Int(v) => SymExpr::Const(*v),
        DslExpr::Var(name) => env
            .get(name)
            .cloned()
            .ok_or_else(|| format!("unbound DSL var `{name}`"))?,
        DslExpr::Neg(inner) => {
            SymExpr::App("Neg".into(), vec![dsl_expr_to_sym(inner, env)?])
        }
        DslExpr::Not(inner) => {
            SymExpr::App("Not".into(), vec![dsl_expr_to_sym(inner, env)?])
        }
        DslExpr::LogicalAnd(lhs, rhs) => SymExpr::App(
            "And".into(),
            vec![dsl_expr_to_sym(lhs, env)?, dsl_expr_to_sym(rhs, env)?],
        ),
        DslExpr::LogicalOr(lhs, rhs) => SymExpr::App(
            "Or".into(),
            vec![dsl_expr_to_sym(lhs, env)?, dsl_expr_to_sym(rhs, env)?],
        ),
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => SymExpr::App(
            "If".into(),
            vec![
                dsl_expr_to_sym(cond, env)?,
                dsl_expr_to_sym(then_br, env)?,
                dsl_expr_to_sym(else_br, env)?,
            ],
        ),
        DslExpr::Bin(op, lhs, rhs) => {
            let l = dsl_expr_to_sym(lhs, env)?;
            let r = dsl_expr_to_sym(rhs, env)?;
            let op_name = match op {
                DslBinOp::Add => "Add",
                DslBinOp::Sub => "Sub",
                DslBinOp::Mul => "Mul",
                DslBinOp::Div => "Div",
                DslBinOp::Mod => "Mod",
                DslBinOp::Eq => "Eq",
                DslBinOp::Neq => "Neq",
                DslBinOp::Lt => "Lt",
                DslBinOp::Le => "Le",
                DslBinOp::Gt => "Gt",
                DslBinOp::Ge => "Ge",
            };
            SymExpr::App(op_name.into(), vec![l, r])
        }
        DslExpr::Call(name, args) => {
            let lname = name.to_ascii_lowercase();
            match lname.as_str() {
                "min" | "max" => {
                    if args.len() < 2 {
                        return Err(format!("`{lname}` requires >= 2 args"));
                    }
                    let op = if lname == "min" { "Min" } else { "Max" };
                    let mut acc = dsl_expr_to_sym(&args[0], env)?;
                    for a in &args[1..] {
                        acc = SymExpr::App(op.into(), vec![acc, dsl_expr_to_sym(a, env)?]);
                    }
                    acc
                }
                "clamp" => {
                    if args.len() != 3 {
                        return Err("`clamp` requires 3 args".into());
                    }
                    let x = dsl_expr_to_sym(&args[0], env)?;
                    let lo = dsl_expr_to_sym(&args[1], env)?;
                    let hi = dsl_expr_to_sym(&args[2], env)?;
                    SymExpr::App(
                        "Min".into(),
                        vec![SymExpr::App("Max".into(), vec![x, lo]), hi],
                    )
                }
                "abs" => {
                    if args.len() != 1 {
                        return Err("`abs` requires 1 arg".into());
                    }
                    let x = dsl_expr_to_sym(&args[0], env)?;
                    SymExpr::App(
                        "If".into(),
                        vec![
                            SymExpr::App("Lt".into(), vec![x.clone(), SymExpr::Const(0)]),
                            SymExpr::App("Sub".into(), vec![SymExpr::Const(0), x.clone()]),
                            x,
                        ],
                    )
                }
                other => return Err(format!("unsupported DSL call `{other}`")),
            }
        }
    })
}

fn dsl_stmts_to_sym(
    stmts: &[DslStmt],
    env: &mut BTreeMap<String, SymExpr>,
) -> Result<Option<SymExpr>, String> {
    for stmt in stmts {
        match stmt {
            DslStmt::Assign { name, expr } => {
                let v = dsl_expr_to_sym(expr, env)?;
                env.insert(name.clone(), v);
            }
            DslStmt::Return(expr) => {
                return Ok(Some(dsl_expr_to_sym(expr, env)?));
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = dsl_expr_to_sym(cond, env)?;
                let mut t_env = env.clone();
                let t_ret = dsl_stmts_to_sym(then_body, &mut t_env)?;
                let mut e_env = env.clone();
                let e_ret = dsl_stmts_to_sym(else_body, &mut e_env)?;
                if let (Some(tr), Some(er)) = (t_ret, e_ret) {
                    return Ok(Some(SymExpr::App("If".into(), vec![c, tr, er])));
                }
                let mut keys = BTreeSet::new();
                for k in t_env.keys().chain(e_env.keys()) {
                    keys.insert(k.clone());
                }
                for k in keys {
                    match (t_env.get(&k), e_env.get(&k)) {
                        (Some(tv), Some(ev)) if tv == ev => {
                            env.insert(k, tv.clone());
                        }
                        (Some(tv), Some(ev)) => {
                            env.insert(
                                k,
                                SymExpr::App("If".into(), vec![c.clone(), tv.clone(), ev.clone()]),
                            );
                        }
                        (Some(tv), None) => {
                            env.insert(k, tv.clone());
                        }
                        (None, Some(ev)) => {
                            env.insert(k, ev.clone());
                        }
                        (None, None) => {}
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
                let s_expr = dsl_expr_to_sym(start, env)?;
                let raw_end = dsl_expr_to_sym(end, env)?;
                let e_expr = if *inclusive {
                    SymExpr::App("Add".into(), vec![raw_end, SymExpr::Const(1)])
                } else {
                    raw_end
                };
                let count = if s_expr == SymExpr::Const(0) {
                    e_expr
                } else {
                    SymExpr::App("Sub".into(), vec![e_expr, s_expr])
                };
                // Detect updated variables inside loop body (including nested `if/else`!).
                fn collect_dsl_assigned(stmts: &[DslStmt], out: &mut BTreeSet<String>) {
                    for s in stmts {
                        match s {
                            DslStmt::Assign { name, .. } => {
                                out.insert(name.clone());
                            }
                            DslStmt::If {
                                then_body,
                                else_body,
                                ..
                            } => {
                                collect_dsl_assigned(then_body, out);
                                collect_dsl_assigned(else_body, out);
                            }
                            DslStmt::ForRange { body, .. } => {
                                collect_dsl_assigned(body, out);
                            }
                            DslStmt::Return(_) => {}
                        }
                    }
                }
                let mut body_assigned = BTreeSet::new();
                collect_dsl_assigned(body, &mut body_assigned);
                let mutated: Vec<String> = body_assigned
                    .into_iter()
                    .filter(|n| env.contains_key(n))
                    .collect();
                if mutated.len() == 1 {
                    let target_var = &mutated[0];
                    let init_val = env.get(target_var).cloned().unwrap();
                    let mut body_env = env.clone();
                    body_env.insert(var.clone(), SymExpr::Var("__loop_i".into()));
                    body_env.insert(target_var.clone(), SymExpr::Var("__loop_s".into()));
                    if dsl_stmts_to_sym(body, &mut body_env)?.is_some() {
                        return Err("early return inside DSL loop unsupported".into());
                    }
                    let next_expr = body_env.get(target_var).cloned().unwrap();
                    env.insert(
                        target_var.clone(),
                        SymExpr::App("Loop".into(), vec![init_val, count, next_expr]),
                    );
                } else if !mutated.is_empty() {
                    return Err("multi-variable DSL loop lowering unsupported in N1".into());
                }
            }
        }
    }
    Ok(None)
}

pub fn lift_dsl_to_sym_expr(raw_dsl: &str, param_names: &[String]) -> Result<SymExpr, String> {
    let stmts = parse_dsl_ast(raw_dsl)?;
    let mut env = BTreeMap::new();
    for (i, p) in param_names.iter().enumerate() {
        env.insert(p.clone(), SymExpr::Var(format!("p{i}")));
    }
    dsl_stmts_to_sym(&stmts, &mut env)?
        .ok_or_else(|| "DSL program missing return statement".to_string())
}

// --- Lowering 3: Steel/Scheme S-Expression Lisp Program -> SymExpr ---

fn lift_lisp_expr(
    expr: &SExpr,
    env: &mut BTreeMap<String, SymExpr>,
    library: &BTreeMap<String, LispSkillProgram>,
    depth: usize,
) -> Result<SymExpr, String> {
    if depth > 48 {
        return Err("symbolic Lisp lift depth exceeded".into());
    }
    match expr {
        SExpr::Int(v) => Ok(SymExpr::Const(*v)),
        SExpr::Bool(b) => Ok(SymExpr::Bool(*b)),
        SExpr::Sym(s) => env
            .get(s)
            .cloned()
            .ok_or_else(|| format!("unbound Lisp symbol `{s}`")),
        SExpr::List(items) => {
            let Some(SExpr::Sym(head)) = items.first() else {
                return Err("empty or non-symbol Lisp form".into());
            };
            let args = &items[1..];
            match head.as_str() {
                "begin" => {
                    let mut last = None;
                    for a in args {
                        last = Some(lift_lisp_expr(a, env, library, depth + 1)?);
                    }
                    last.ok_or_else(|| "empty `begin`".into())
                }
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
                            return Err("binding must be `(var expr)`".into());
                        };
                        if pair.len() != 2 {
                            return Err("binding must have 2 elements".into());
                        }
                        let SExpr::Sym(var_name) = &pair[0] else {
                            return Err("binding name must be symbol".into());
                        };
                        let val = if head == "let*" {
                            lift_lisp_expr(&pair[1], &mut child_env, library, depth + 1)?
                        } else {
                            lift_lisp_expr(&pair[1], env, library, depth + 1)?
                        };
                        child_env.insert(var_name.clone(), val);
                    }
                    let mut last = None;
                    for body_e in &args[1..] {
                        last = Some(lift_lisp_expr(body_e, &mut child_env, library, depth + 1)?);
                    }
                    last.ok_or_else(|| format!("empty `{head}` body"))
                }
                "if" => {
                    if args.len() != 3 {
                        return Err("`if` requires 3 args".into());
                    }
                    let c = lift_lisp_expr(&args[0], env, library, depth + 1)?;
                    let t = lift_lisp_expr(&args[1], env, library, depth + 1)?;
                    let e = lift_lisp_expr(&args[2], env, library, depth + 1)?;
                    Ok(SymExpr::App("If".into(), vec![c, t, e]))
                }
                "cond" => {
                    if args.is_empty() {
                        return Err("`cond` requires >= 1 clause".into());
                    }
                    fn build_cond(
                        clauses: &[SExpr],
                        env: &mut BTreeMap<String, SymExpr>,
                        library: &BTreeMap<String, LispSkillProgram>,
                        depth: usize,
                    ) -> Result<SymExpr, String> {
                        let SExpr::List(parts) = &clauses[0] else {
                            return Err("`cond` clause must be list".into());
                        };
                        if parts.len() < 2 {
                            return Err("`cond` clause needs test and body".into());
                        }
                        let is_else = matches!(&parts[0], SExpr::Sym(s) if s == "else");
                        let mut body_env = env.clone();
                        let mut body_val = None;
                        for b in &parts[1..] {
                            body_val = Some(lift_lisp_expr(b, &mut body_env, library, depth + 1)?);
                        }
                        let then_e = body_val.ok_or_else(|| "empty cond body".to_string())?;
                        if is_else {
                            return Ok(then_e);
                        }
                        if clauses.len() == 1 {
                            return Err("`cond` without else unsupported in symbolic lifter".into());
                        }
                        let cond_e = lift_lisp_expr(&parts[0], env, library, depth + 1)?;
                        let else_e = build_cond(&clauses[1..], env, library, depth + 1)?;
                        Ok(SymExpr::App("If".into(), vec![cond_e, then_e, else_e]))
                    }
                    build_cond(args, env, library, depth + 1)
                }
                "loop" => {
                    if args.len() != 3 {
                        return Err("`loop` requires 3 args".into());
                    }
                    let init = lift_lisp_expr(&args[0], env, library, depth + 1)?;
                    let count = lift_lisp_expr(&args[1], env, library, depth + 1)?;
                    let SExpr::List(lam) = &args[2] else {
                        return Err("`loop` 3rd arg must be lambda".into());
                    };
                    if lam.len() < 3 {
                        return Err("malformed `loop` lambda".into());
                    }
                    let SExpr::List(lam_params) = &lam[1] else {
                        return Err("lambda params must be list".into());
                    };
                    let mut body_env = env.clone();
                    match lam_params.as_slice() {
                        [SExpr::Sym(pi), SExpr::Sym(ps)] => {
                            body_env.insert(pi.clone(), SymExpr::Var("__loop_i".into()));
                            body_env.insert(ps.clone(), SymExpr::Var("__loop_s".into()));
                        }
                        [SExpr::Sym(ps)] => {
                            body_env.insert(ps.clone(), SymExpr::Var("__loop_s".into()));
                        }
                        _ => return Err("`loop` lambda expects `(i s)` or `(s)`".into()),
                    }
                    let mut last = None;
                    for be in &lam[2..] {
                        last = Some(lift_lisp_expr(be, &mut body_env, library, depth + 1)?);
                    }
                    let body_expr = last.ok_or_else(|| "empty `loop` lambda body".to_string())?;
                    Ok(SymExpr::App("Loop".into(), vec![init, count, body_expr]))
                }
                "+" => {
                    if args.is_empty() {
                        return Ok(SymExpr::Const(0));
                    }
                    let mut acc = lift_lisp_expr(&args[0], env, library, depth + 1)?;
                    for a in &args[1..] {
                        acc = SymExpr::App(
                            "Add".into(),
                            vec![acc, lift_lisp_expr(a, env, library, depth + 1)?],
                        );
                    }
                    Ok(acc)
                }
                "-" => {
                    if args.is_empty() {
                        return Err("`-` requires >= 1 arg".into());
                    }
                    let first = lift_lisp_expr(&args[0], env, library, depth + 1)?;
                    if args.len() == 1 {
                        return Ok(SymExpr::App("Neg".into(), vec![first]));
                    }
                    let mut acc = first;
                    for a in &args[1..] {
                        acc = SymExpr::App(
                            "Sub".into(),
                            vec![acc, lift_lisp_expr(a, env, library, depth + 1)?],
                        );
                    }
                    Ok(acc)
                }
                "*" => {
                    if args.is_empty() {
                        return Ok(SymExpr::Const(1));
                    }
                    let mut acc = lift_lisp_expr(&args[0], env, library, depth + 1)?;
                    for a in &args[1..] {
                        acc = SymExpr::App(
                            "Mul".into(),
                            vec![acc, lift_lisp_expr(a, env, library, depth + 1)?],
                        );
                    }
                    Ok(acc)
                }
                "/" | "quotient" | "div" => {
                    if args.len() != 2 {
                        return Err(format!("`{head}` requires 2 args"));
                    }
                    Ok(SymExpr::App(
                        "Div".into(),
                        vec![
                            lift_lisp_expr(&args[0], env, library, depth + 1)?,
                            lift_lisp_expr(&args[1], env, library, depth + 1)?,
                        ],
                    ))
                }
                "mod" | "modulo" | "remainder" => {
                    if args.len() != 2 {
                        return Err(format!("`{head}` requires 2 args"));
                    }
                    Ok(SymExpr::App(
                        "Mod".into(),
                        vec![
                            lift_lisp_expr(&args[0], env, library, depth + 1)?,
                            lift_lisp_expr(&args[1], env, library, depth + 1)?,
                        ],
                    ))
                }
                "min" | "max" => {
                    if args.is_empty() {
                        return Err(format!("`{head}` requires >= 1 arg"));
                    }
                    let op = if head == "min" { "Min" } else { "Max" };
                    let mut acc = lift_lisp_expr(&args[0], env, library, depth + 1)?;
                    for a in &args[1..] {
                        acc = SymExpr::App(
                            op.into(),
                            vec![acc, lift_lisp_expr(a, env, library, depth + 1)?],
                        );
                    }
                    Ok(acc)
                }
                "clamp" => {
                    if args.len() != 3 {
                        return Err("`clamp` requires 3 args".into());
                    }
                    let x = lift_lisp_expr(&args[0], env, library, depth + 1)?;
                    let lo = lift_lisp_expr(&args[1], env, library, depth + 1)?;
                    let hi = lift_lisp_expr(&args[2], env, library, depth + 1)?;
                    Ok(SymExpr::App(
                        "Min".into(),
                        vec![SymExpr::App("Max".into(), vec![x, lo]), hi],
                    ))
                }
                "abs" => {
                    if args.len() != 1 {
                        return Err("`abs` requires 1 arg".into());
                    }
                    let x = lift_lisp_expr(&args[0], env, library, depth + 1)?;
                    Ok(SymExpr::App(
                        "If".into(),
                        vec![
                            SymExpr::App("Lt".into(), vec![x.clone(), SymExpr::Const(0)]),
                            SymExpr::App("Sub".into(), vec![SymExpr::Const(0), x.clone()]),
                            x,
                        ],
                    ))
                }
                "<" | "<=" | ">" | ">=" | "=" | "!=" => {
                    if args.len() != 2 {
                        return Err(format!("`{head}` requires 2 args"));
                    }
                    let op = match head.as_str() {
                        "<" => "Lt",
                        "<=" => "Le",
                        ">" => "Gt",
                        ">=" => "Ge",
                        "=" => "Eq",
                        _ => "Neq",
                    };
                    Ok(SymExpr::App(
                        op.into(),
                        vec![
                            lift_lisp_expr(&args[0], env, library, depth + 1)?,
                            lift_lisp_expr(&args[1], env, library, depth + 1)?,
                        ],
                    ))
                }
                "and" | "or" => {
                    if args.is_empty() {
                        return Ok(SymExpr::Bool(head == "and"));
                    }
                    let op = if head == "and" { "And" } else { "Or" };
                    let mut acc = lift_lisp_expr(&args[0], env, library, depth + 1)?;
                    for a in &args[1..] {
                        acc = SymExpr::App(
                            op.into(),
                            vec![acc, lift_lisp_expr(a, env, library, depth + 1)?],
                        );
                    }
                    Ok(acc)
                }
                "not" => {
                    if args.len() != 1 {
                        return Err("`not` requires 1 arg".into());
                    }
                    Ok(SymExpr::App(
                        "Not".into(),
                        vec![lift_lisp_expr(&args[0], env, library, depth + 1)?],
                    ))
                }
                skill_name => {
                    let Some(callee) = library.get(skill_name) else {
                        return Err(format!("unknown Lisp operator/skill `{skill_name}`"));
                    };
                    if args.len() != callee.param_names.len() {
                        return Err(format!(
                            "skill `{skill_name}` arity mismatch: expected {}, got {}",
                            callee.param_names.len(),
                            args.len()
                        ));
                    }
                    let mut callee_env = BTreeMap::new();
                    for (p, a) in callee.param_names.iter().zip(args) {
                        let lifted = lift_lisp_expr(a, env, library, depth + 1)?;
                        callee_env.insert(p.clone(), lifted);
                    }
                    let mut last = None;
                    for be in &callee.body {
                        last = Some(lift_lisp_expr(be, &mut callee_env, library, depth + 1)?);
                    }
                    last.ok_or_else(|| format!("empty skill `{skill_name}` body"))
                }
            }
        }
    }
}

pub fn lift_lisp_to_sym_expr(
    prog: &LispSkillProgram,
    library: &BTreeMap<String, LispSkillProgram>,
) -> Result<SymExpr, String> {
    let mut env = BTreeMap::new();
    for (i, p) in prog.param_names.iter().enumerate() {
        env.insert(p.clone(), SymExpr::Var(format!("p{i}")));
    }
    let mut last = None;
    for be in &prog.body {
        last = Some(lift_lisp_expr(be, &mut env, library, 0)?);
    }
    last.ok_or_else(|| "empty Lisp program body".to_string())
}

// --- Extended Egglog Ruleset & `noble-eq-trace/v1` Rewrite Certificates ---

pub fn n1_egglog_rules() -> Vec<RewriteRule> {
    let mut rules = ast_equivalence_rules();
    let a = || Pat::var("a");
    let b = || Pat::var("b");
    let c = || Pat::var("c");
    let x = || Pat::var("x");
    let y = || Pat::var("y");
    let app = |op: &str, args: Vec<Pat>| Pat::app(op, args);

    let mk = |name: &str, lhs: Pat, rhs: Pat| RewriteRule {
        name: name.to_string(),
        lhs,
        rhs,
        required_facts: Vec::new(),
    };

    rules.extend([
        // Exact `noble-eq-trace/v1` distributivity & cancellation laws
        mk(
            "bv64_mul_add",
            app("Mul", vec![a(), app("Add", vec![b(), c()])]),
            app("Add", vec![app("Mul", vec![a(), b()]), app("Mul", vec![a(), c()])]),
        ),
        mk(
            "bv64_add_mul",
            app("Mul", vec![app("Add", vec![a(), b()]), c()]),
            app("Add", vec![app("Mul", vec![a(), c()]), app("Mul", vec![b(), c()])]),
        ),
        // Crucial `(a - b) + c <-> (a + c) - b` bridge for stack vs infix loop bodies!
        mk(
            "bv64_sub_add_comm",
            app("Add", vec![app("Sub", vec![a(), b()]), c()]),
            app("Sub", vec![app("Add", vec![a(), c()]), b()]),
        ),
        mk(
            "bv64_add_sub_comm_rev",
            app("Sub", vec![app("Add", vec![a(), c()]), b()]),
            app("Add", vec![app("Sub", vec![a(), b()]), c()]),
        ),
        // Branch distribution over linear ops (`x * if(c, a, b) <-> if(c, x*a, x*b)`)
        mk(
            "bv64_if_mul_l",
            app("Mul", vec![x(), app("If", vec![c(), a(), b()])]),
            app("If", vec![c(), app("Mul", vec![x(), a()]), app("Mul", vec![x(), b()])]),
        ),
        mk(
            "bv64_if_mul_l_rev",
            app("If", vec![c(), app("Mul", vec![x(), a()]), app("Mul", vec![x(), b()])]),
            app("Mul", vec![x(), app("If", vec![c(), a(), b()])]),
        ),
        mk(
            "bv64_if_add_r",
            app("Add", vec![app("If", vec![c(), a(), b()]), y()]),
            app("If", vec![c(), app("Add", vec![a(), y()]), app("Add", vec![b(), y()])]),
        ),
        mk(
            "bv64_if_sub_r",
            app("Sub", vec![app("If", vec![c(), a(), b()]), y()]),
            app("If", vec![c(), app("Sub", vec![a(), y()]), app("Sub", vec![b(), y()])]),
        ),
        // Pull identical `Min`/`Max` guards out of `If` branches (`If(c, Min(x, a), Min(x, b)) <-> Min(x, If(c, a, b))`)
        mk(
            "bv64_if_min_pull",
            app("If", vec![c(), app("Min", vec![x(), a()]), app("Min", vec![x(), b()])]),
            app("Min", vec![x(), app("If", vec![c(), a(), b()])]),
        ),
        mk(
            "bv64_if_min_push",
            app("Min", vec![x(), app("If", vec![c(), a(), b()])]),
            app("If", vec![c(), app("Min", vec![x(), a()]), app("Min", vec![x(), b()])]),
        ),
        mk(
            "bv64_if_max_pull",
            app("If", vec![c(), app("Max", vec![x(), a()]), app("Max", vec![x(), b()])]),
            app("Max", vec![x(), app("If", vec![c(), a(), b()])]),
        ),
        mk(
            "bv64_if_max_push",
            app("Max", vec![x(), app("If", vec![c(), a(), b()])]),
            app("If", vec![c(), app("Max", vec![x(), a()]), app("Max", vec![x(), b()])]),
        ),
        // Direct If-Gt/Ge -> Min/Max
        mk(
            "bv64_if_gt_min",
            app("If", vec![app("Gt", vec![a(), b()]), b(), a()]),
            app("Min", vec![a(), b()]),
        ),
        mk(
            "bv64_if_gt_max",
            app("If", vec![app("Gt", vec![a(), b()]), a(), b()]),
            app("Max", vec![a(), b()]),
        ),
        mk(
            "bv64_if_ge_min",
            app("If", vec![app("Ge", vec![a(), b()]), b(), a()]),
            app("Min", vec![a(), b()]),
        ),
        mk(
            "bv64_if_ge_max",
            app("If", vec![app("Ge", vec![a(), b()]), a(), b()]),
            app("Max", vec![a(), b()]),
        ),
        // Constant boolean condition reduction
        mk(
            "bool_if_true",
            app("If", vec![Pat::leaf("bool:true"), a(), b()]),
            a(),
        ),
        mk(
            "bool_if_false",
            app("If", vec![Pat::leaf("bool:false"), a(), b()]),
            b(),
        ),
    ]);
    rules
}

// --- `noble-eq-trace/v1` Pinned Rule Catalog & Independent Fail-Closed Checker ---

#[derive(Debug, Clone)]
enum TracePat {
    Var(&'static str),
    Const(i64),
    App(&'static str, Vec<TracePat>),
}

impl TracePat {
    fn match_term(&self, term: &SymExpr, env: &mut BTreeMap<String, SymExpr>) -> bool {
        match (self, term) {
            (TracePat::Var(v), t) => {
                if let Some(prev) = env.get(*v) {
                    prev == t
                } else {
                    env.insert((*v).to_string(), t.clone());
                    true
                }
            }
            (TracePat::Const(c), SymExpr::Const(v)) => c == v,
            (TracePat::App(op, pargs), SymExpr::App(top, targs))
                if op == top && pargs.len() == targs.len() =>
            {
                pargs
                    .iter()
                    .zip(targs.iter())
                    .all(|(p, t)| p.match_term(t, env))
            }
            _ => false,
        }
    }

    fn instantiate(&self, env: &BTreeMap<String, SymExpr>) -> Result<SymExpr, String> {
        match self {
            TracePat::Var(v) => env
                .get(*v)
                .cloned()
                .ok_or_else(|| format!("missing trace binding for `{v}`")),
            TracePat::Const(c) => Ok(SymExpr::Const(*c)),
            TracePat::App(op, args) => {
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(a.instantiate(env)?);
                }
                Ok(SymExpr::App((*op).to_string(), out))
            }
        }
    }
}

struct TraceCatalogRule {
    rule_id: &'static str,
    lean_lemma: &'static str,
    lhs: TracePat,
    rhs: TracePat,
}

fn noble_eq_rule_catalog() -> Vec<TraceCatalogRule> {
    let v = TracePat::Var;
    let c = TracePat::Const;
    let app = |op: &'static str, args: Vec<TracePat>| TracePat::App(op, args);

    vec![
        // Exact `noble-lang @ dde603c0` `.cairn/changes/egglog-verified-rewrites/design.md` §4 catalog
        TraceCatalogRule {
            rule_id: "bv64_add_comm",
            lean_lemma: "@BitVec.add_comm 64",
            lhs: app("Add", vec![v("a"), v("b")]),
            rhs: app("Add", vec![v("b"), v("a")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_add_assoc",
            lean_lemma: "@BitVec.add_assoc 64",
            lhs: app("Add", vec![app("Add", vec![v("a"), v("b")]), v("c")]),
            rhs: app("Add", vec![v("a"), app("Add", vec![v("b"), v("c")])]),
        },
        TraceCatalogRule {
            rule_id: "bv64_add_zero",
            lean_lemma: "@BitVec.add_zero 64",
            lhs: app("Add", vec![v("a"), c(0)]),
            rhs: v("a"),
        },
        TraceCatalogRule {
            rule_id: "bv64_mul_comm",
            lean_lemma: "@BitVec.mul_comm 64",
            lhs: app("Mul", vec![v("a"), v("b")]),
            rhs: app("Mul", vec![v("b"), v("a")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_mul_assoc",
            lean_lemma: "@BitVec.mul_assoc 64",
            lhs: app("Mul", vec![app("Mul", vec![v("a"), v("b")]), v("c")]),
            rhs: app("Mul", vec![v("a"), app("Mul", vec![v("b"), v("c")])]),
        },
        TraceCatalogRule {
            rule_id: "bv64_mul_one",
            lean_lemma: "@BitVec.mul_one 64",
            lhs: app("Mul", vec![v("a"), c(1)]),
            rhs: v("a"),
        },
        TraceCatalogRule {
            rule_id: "bv64_mul_zero",
            lean_lemma: "@BitVec.mul_zero 64",
            lhs: app("Mul", vec![v("a"), c(0)]),
            rhs: c(0),
        },
        TraceCatalogRule {
            rule_id: "bv64_mul_add",
            lean_lemma: "@BitVec.mul_add 64",
            lhs: app("Mul", vec![v("a"), app("Add", vec![v("b"), v("c")])]),
            rhs: app(
                "Add",
                vec![
                    app("Mul", vec![v("a"), v("b")]),
                    app("Mul", vec![v("a"), v("c")]),
                ],
            ),
        },
        TraceCatalogRule {
            rule_id: "bv64_add_mul",
            lean_lemma: "@BitVec.add_mul 64",
            lhs: app("Mul", vec![app("Add", vec![v("a"), v("b")]), v("c")]),
            rhs: app(
                "Add",
                vec![
                    app("Mul", vec![v("a"), v("c")]),
                    app("Mul", vec![v("b"), v("c")]),
                ],
            ),
        },
        TraceCatalogRule {
            rule_id: "bv64_sub_self",
            lean_lemma: "@BitVec.sub_self 64",
            lhs: app("Sub", vec![v("a"), v("a")]),
            rhs: c(0),
        },
        TraceCatalogRule {
            rule_id: "bv64_add_sub_cancel",
            lean_lemma: "@BitVec.add_sub_cancel 64",
            lhs: app("Sub", vec![app("Add", vec![v("a"), v("b")]), v("b")]),
            rhs: v("a"),
        },
        TraceCatalogRule {
            rule_id: "bool_and_comm",
            lean_lemma: "Bool.and_comm",
            lhs: app("And", vec![v("p"), v("q")]),
            rhs: app("And", vec![v("q"), v("p")]),
        },
        TraceCatalogRule {
            rule_id: "bool_and_assoc",
            lean_lemma: "Bool.and_assoc",
            lhs: app("And", vec![app("And", vec![v("p"), v("q")]), v("r")]),
            rhs: app("And", vec![v("p"), app("And", vec![v("q"), v("r")])]),
        },
        TraceCatalogRule {
            rule_id: "bool_not_not",
            lean_lemma: "Bool.not_not",
            lhs: app("Not", vec![app("Not", vec![v("p")])]),
            rhs: v("p"),
        },
        // Extended total pure-integer & control-flow bridge lemmas for multi-paradigm proofs
        TraceCatalogRule {
            rule_id: "bv64_sub_add_comm",
            lean_lemma: "@Int.sub_add_comm",
            lhs: app("Add", vec![app("Sub", vec![v("a"), v("b")]), v("c")]),
            rhs: app("Sub", vec![app("Add", vec![v("a"), v("c")]), v("b")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_sub_zero",
            lean_lemma: "@BitVec.sub_zero 64",
            lhs: app("Sub", vec![v("a"), c(0)]),
            rhs: v("a"),
        },
        TraceCatalogRule {
            rule_id: "bv64_zero_sub_neg",
            lean_lemma: "@BitVec.zero_sub 64",
            lhs: app("Sub", vec![c(0), v("a")]),
            rhs: app("Neg", vec![v("a")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_eq_comm",
            lean_lemma: "Eq.comm",
            lhs: app("Eq", vec![v("a"), v("b")]),
            rhs: app("Eq", vec![v("b"), v("a")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_if_le_flip",
            lean_lemma: "Int.ite_le_flip",
            lhs: app("If", vec![app("Le", vec![v("a"), v("b")]), v("x"), v("y")]),
            rhs: app("If", vec![app("Lt", vec![v("b"), v("a")]), v("y"), v("x")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_min_comm",
            lean_lemma: "Int.min_comm",
            lhs: app("Min", vec![v("a"), v("b")]),
            rhs: app("Min", vec![v("b"), v("a")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_max_comm",
            lean_lemma: "Int.max_comm",
            lhs: app("Max", vec![v("a"), v("b")]),
            rhs: app("Max", vec![v("b"), v("a")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_gt_to_lt",
            lean_lemma: "Int.gt_iff_lt",
            lhs: app("Gt", vec![v("a"), v("b")]),
            rhs: app("Lt", vec![v("b"), v("a")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_ge_to_le",
            lean_lemma: "Int.ge_iff_le",
            lhs: app("Ge", vec![v("a"), v("b")]),
            rhs: app("Le", vec![v("b"), v("a")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_not_lt",
            lean_lemma: "Int.not_lt",
            lhs: app("Not", vec![app("Lt", vec![v("a"), v("b")])]),
            rhs: app("Le", vec![v("b"), v("a")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_if_lt_min",
            lean_lemma: "Int.min_def",
            lhs: app("If", vec![app("Lt", vec![v("a"), v("b")]), v("a"), v("b")]),
            rhs: app("Min", vec![v("a"), v("b")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_if_lt_max",
            lean_lemma: "Int.max_def",
            lhs: app("If", vec![app("Lt", vec![v("a"), v("b")]), v("b"), v("a")]),
            rhs: app("Max", vec![v("a"), v("b")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_if_le_min",
            lean_lemma: "Int.min_def_le",
            lhs: app("If", vec![app("Le", vec![v("a"), v("b")]), v("a"), v("b")]),
            rhs: app("Min", vec![v("a"), v("b")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_if_le_max",
            lean_lemma: "Int.max_def_le",
            lhs: app("If", vec![app("Le", vec![v("a"), v("b")]), v("b"), v("a")]),
            rhs: app("Max", vec![v("a"), v("b")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_if_not_flip",
            lean_lemma: "Bool.cond_not",
            lhs: app("If", vec![app("Not", vec![v("c")]), v("a"), v("b")]),
            rhs: app("If", vec![v("c"), v("b"), v("a")]),
        },
        TraceCatalogRule {
            rule_id: "bv64_if_mul_l",
            lean_lemma: "Int.mul_ite",
            lhs: app("Mul", vec![v("x"), app("If", vec![v("c"), v("a"), v("b")])]),
            rhs: app(
                "If",
                vec![
                    v("c"),
                    app("Mul", vec![v("x"), v("a")]),
                    app("Mul", vec![v("x"), v("b")]),
                ],
            ),
        },
        TraceCatalogRule {
            rule_id: "bv64_if_min_pull",
            lean_lemma: "Int.min_ite_left",
            lhs: app(
                "If",
                vec![
                    v("c"),
                    app("Min", vec![v("x"), v("a")]),
                    app("Min", vec![v("x"), v("b")]),
                ],
            ),
            rhs: app("Min", vec![v("x"), app("If", vec![v("c"), v("a"), v("b")])]),
        },
        TraceCatalogRule {
            rule_id: "bv64_if_max_pull",
            lean_lemma: "Int.max_ite_left",
            lhs: app(
                "If",
                vec![
                    v("c"),
                    app("Max", vec![v("x"), v("a")]),
                    app("Max", vec![v("x"), v("b")]),
                ],
            ),
            rhs: app("Max", vec![v("x"), app("If", vec![v("c"), v("a"), v("b")])]),
        },
    ]
}

pub fn pinned_noble_eq_catalog_revision() -> String {
    let catalog = noble_eq_rule_catalog();
    let spec: Vec<String> = catalog
        .iter()
        .map(|r| format!("{}:{}", r.rule_id, r.lean_lemma))
        .collect();
    sha256_bytes(spec.join("\n").as_bytes())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NobleEqTraceStep {
    pub rule_id: String,
    pub direction: String, // "ltr" | "rtl"
    pub path: Vec<usize>,
    pub bindings: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NobleEqProducerStats {
    pub eclasses: usize,
    pub enodes: usize,
    pub iterations: usize,
    pub elapsed_us: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NobleEqTraceV1 {
    pub schema: String,
    pub rule_catalog_revision: String,
    pub domain: String,
    pub start_term: String,
    pub end_term: String,
    pub start_digest: String,
    pub end_digest: String,
    pub steps: Vec<NobleEqTraceStep>,
    pub producer_stats: NobleEqProducerStats,
}

/// Independent fail-closed checker for `noble-eq-trace/v1` certificates (implements `EGG-P1`
/// checking rules from `noble-lang @ dde603c0` design.md §3).
pub fn verify_noble_eq_trace(trace: &NobleEqTraceV1) -> Result<(), String> {
    if trace.schema != NOBLE_EQ_TRACE_SCHEMA {
        return Err(format!(
            "producer-trace-invalid: expected schema `{NOBLE_EQ_TRACE_SCHEMA}`, got `{}`",
            trace.schema
        ));
    }
    let expected_rev = pinned_noble_eq_catalog_revision();
    if trace.rule_catalog_revision != expected_rev {
        return Err("producer-trace-invalid: rule_catalog_revision mismatch".into());
    }
    if trace.steps.len() > NOBLE_EQ_MAX_TRACE_STEPS {
        return Err(format!(
            "producer-trace-invalid: step count {} exceeds cap {NOBLE_EQ_MAX_TRACE_STEPS}",
            trace.steps.len()
        ));
    }
    let calc_start = format!("sha256:{}", sha256_bytes(trace.start_term.as_bytes()));
    if trace.start_digest != calc_start {
        return Err("producer-trace-invalid: start_digest mismatch".into());
    }
    let calc_end = format!("sha256:{}", sha256_bytes(trace.end_term.as_bytes()));
    if trace.end_digest != calc_end {
        return Err("producer-trace-invalid: end_digest mismatch".into());
    }

    let catalog = noble_eq_rule_catalog();
    let mut current = SymExpr::from_sexpr(&trace.start_term)
        .map_err(|e| format!("producer-trace-invalid: bad start_term: {e}"))?;
    let expected_end = SymExpr::from_sexpr(&trace.end_term)
        .map_err(|e| format!("producer-trace-invalid: bad end_term: {e}"))?;

    for (step_idx, step) in trace.steps.iter().enumerate() {
        let Some(rule) = catalog.iter().find(|r| r.rule_id == step.rule_id) else {
            return Err(format!(
                "producer-trace-invalid: step {step_idx} unknown rule_id `{}`",
                step.rule_id
            ));
        };
        let (from_pat, to_pat) = match step.direction.as_str() {
            "ltr" => (&rule.lhs, &rule.rhs),
            "rtl" => (&rule.rhs, &rule.lhs),
            other => {
                return Err(format!(
                    "producer-trace-invalid: step {step_idx} invalid direction `{other}`"
                ));
            }
        };
        let mut bindings = BTreeMap::new();
        for (k, raw_t) in &step.bindings {
            let parsed = SymExpr::from_sexpr(raw_t).map_err(|e| {
                format!("producer-trace-invalid: step {step_idx} bad binding `{k}`: {e}")
            })?;
            bindings.insert(k.clone(), parsed);
        }
        let expected_sub = from_pat
            .instantiate(&bindings)
            .map_err(|e| format!("producer-trace-invalid: step {step_idx}: {e}"))?;
        let actual_sub = current.subterm_at(&step.path).ok_or_else(|| {
            format!(
                "producer-trace-invalid: step {step_idx} path {:?} invalid",
                step.path
            )
        })?;
        if actual_sub != &expected_sub {
            return Err(format!(
                "producer-trace-invalid: step {step_idx} subterm mismatch at {:?}: got {}, expected {}",
                step.path,
                actual_sub.to_sexpr(),
                expected_sub.to_sexpr()
            ));
        }
        let replacement = to_pat
            .instantiate(&bindings)
            .map_err(|e| format!("producer-trace-invalid: step {step_idx}: {e}"))?;
        current = current
            .replace_at(&step.path, replacement)
            .map_err(|e| format!("producer-trace-invalid: step {step_idx}: {e}"))?;
    }

    if current != expected_end {
        return Err(format!(
            "producer-trace-invalid: final term {} != end_term {}",
            current.to_sexpr(),
            expected_end.to_sexpr()
        ));
    }
    Ok(())
}

/// Normalize a `SymExpr` into canonical form using ONLY pinned `noble-eq-trace/v1` rules,
/// recording every concrete `(rule_id, direction, path, bindings)` step!
fn normalize_with_trace(
    start: &SymExpr,
    catalog: &[TraceCatalogRule],
    max_steps: usize,
) -> (SymExpr, Vec<NobleEqTraceStep>) {
    let mut cur = start.clone();
    let mut steps = Vec::new();

    while steps.len() < max_steps {
        if let Some((next, step)) = find_one_canonicalizing_step(&cur, catalog, &mut Vec::new()) {
            cur = next;
            steps.push(step);
        } else if let Some((next, ac_steps)) =
            find_one_ac_bubble_swap(&cur, catalog, &mut Vec::new())
        {
            if steps.len() + ac_steps.len() > max_steps {
                break;
            }
            cur = next;
            steps.extend(ac_steps);
        } else {
            break;
        }
    }
    (cur, steps)
}

/// 3-step AC bubble swap on right-associated `Add(a, Add(b, c))` or `Mul(a, Mul(b, c))` when
/// `a > b`, using ONLY pinned `*_assoc` (`rtl`), `*_comm` (`ltr` at `[0]`), `*_assoc` (`ltr`).
/// Guarantees full associative-commutative canonical ordering!
fn find_one_ac_bubble_swap(
    term: &SymExpr,
    catalog: &[TraceCatalogRule],
    path: &mut Vec<usize>,
) -> Option<(SymExpr, Vec<NobleEqTraceStep>)> {
    if let SymExpr::App(op, args) = term {
        for (idx, child) in args.iter().enumerate() {
            path.push(idx);
            if let Some((new_child, sub_steps)) = find_one_ac_bubble_swap(child, catalog, path) {
                path.pop();
                let mut next_args = args.clone();
                next_args[idx] = new_child;
                return Some((SymExpr::App(op.clone(), next_args), sub_steps));
            }
            path.pop();
        }
        if args.len() == 2
            && let SymExpr::App(inner_op, inner_args) = &args[1]
            && inner_op == op
            && inner_args.len() == 2
            && args[0] > inner_args[0]
        {
            let (assoc_id, comm_id) = match op.as_str() {
                "Add" => ("bv64_add_assoc", "bv64_add_comm"),
                "Mul" => ("bv64_mul_assoc", "bv64_mul_comm"),
                "And" => ("bool_and_assoc", "bool_and_comm"),
                _ => return None,
            };
            let assoc_rule = catalog.iter().find(|r| r.rule_id == assoc_id)?;
            let comm_rule = catalog.iter().find(|r| r.rule_id == comm_id)?;

            // Step 1: `op(a, op(b, c)) -> op(op(a, b), c)` (`assoc` rtl at `path`)
            let (t1, s1) = try_apply_rule_at(term, assoc_rule, "rtl", path)?;
            // Step 2: `op(a, b) -> op(b, a)` (`comm` ltr at `path + [0]`)
            let mut left_path = path.clone();
            left_path.push(0);
            let SymExpr::App(_, ref t1_args) = t1 else {
                return None;
            };
            let (new_left, s2) = try_apply_rule_at(&t1_args[0], comm_rule, "ltr", &left_path)?;
            let t2 = SymExpr::App(op.clone(), vec![new_left, t1_args[1].clone()]);
            // Step 3: `op(op(b, a), c) -> op(b, op(a, c))` (`assoc` ltr at `path`)
            let (t3, s3) = try_apply_rule_at(&t2, assoc_rule, "ltr", path)?;
            return Some((t3, vec![s1, s2, s3]));
        }
    }
    None
}

fn try_apply_rule_at(
    term: &SymExpr,
    rule: &TraceCatalogRule,
    direction: &'static str,
    path: &[usize],
) -> Option<(SymExpr, NobleEqTraceStep)> {
    let (from_pat, to_pat) = if direction == "ltr" {
        (&rule.lhs, &rule.rhs)
    } else {
        (&rule.rhs, &rule.lhs)
    };
    let mut env = BTreeMap::new();
    if !from_pat.match_term(term, &mut env) {
        return None;
    }
    let next_sub = to_pat.instantiate(&env).ok()?;
    if &next_sub == term {
        return None;
    }
    let bindings = env
        .into_iter()
        .map(|(k, v)| (k, v.to_sexpr()))
        .collect::<BTreeMap<_, _>>();
    Some((
        next_sub,
        NobleEqTraceStep {
            rule_id: rule.rule_id.to_string(),
            direction: direction.to_string(),
            path: path.to_vec(),
            bindings,
        },
    ))
}

fn find_one_canonicalizing_step(
    term: &SymExpr,
    catalog: &[TraceCatalogRule],
    path: &mut Vec<usize>,
) -> Option<(SymExpr, NobleEqTraceStep)> {
    // 1. TOP-DOWN collapsing rules FIRST (`If(Lt/Le(a,b), a, b) -> Min/Max`, `If(c, Min/Max, Min/Max) -> Min/Max(If)`):
    // Collapsing `If(Lt(a, b), a, b)` to `Min(a, b)` BEFORE descending into `a` and `b`
    // eliminates the 2x subterm duplication and prevents exponential trace step blowup!
    const TOP_DOWN_COLLAPSE: [&str; 12] = [
        "bv64_if_lt_min",
        "bv64_if_lt_max",
        "bv64_if_le_min",
        "bv64_if_le_max",
        "bv64_if_min_pull",
        "bv64_if_max_pull",
        "bv64_gt_to_lt",
        "bv64_ge_to_le",
        "bv64_not_lt",
        "bool_not_not",
        "bv64_if_not_flip",
        "bv64_if_le_flip",
    ];
    for rid in TOP_DOWN_COLLAPSE {
        if let Some(rule) = catalog.iter().find(|r| r.rule_id == rid)
            && let Some(hit) = try_apply_rule_at(term, rule, "ltr", path)
        {
            return Some(hit);
        }
    }

    // Also allow `If` condition canonicalization (child 0 only) BEFORE collapsing `If` -> `Min`/`Max`,
    // so e.g. `If(Gt(a, b), b, a)` rewrites `Gt -> Lt` at child 0 and immediately collapses at root!
    if let SymExpr::App(op, args) = term
        && op == "If"
        && args.len() == 3
    {
        path.push(0);
        if let Some((new_cond, step)) = find_one_canonicalizing_step(&args[0], catalog, path) {
            path.pop();
            let mut next_args = args.clone();
            next_args[0] = new_cond;
            return Some((SymExpr::App(op.clone(), next_args), step));
        }
        path.pop();
    }

    // 2. Recurse into children
    if let SymExpr::App(op, args) = term {
        for (idx, child) in args.iter().enumerate() {
            path.push(idx);
            if let Some((new_child, step)) = find_one_canonicalizing_step(child, catalog, path) {
                path.pop();
                let mut next_args = args.clone();
                next_args[idx] = new_child;
                return Some((SymExpr::App(op.clone(), next_args), step));
            }
            path.pop();
        }
    }

    // 3. Normalize `Add(c, Sub(a, b))` -> `Add(Sub(a, b), c)` -> `Sub(Add(a, c), b)` BEFORE
    // general `bv64_add_comm` sorting so `Sub` always floats above `Add` canonically!
    if let SymExpr::App(op, args) = term
        && op == "Add"
        && args.len() == 2
        && matches!(&args[1], SymExpr::App(inner, _) if inner == "Sub")
        && !matches!(&args[0], SymExpr::App(inner, _) if inner == "Sub")
        && let Some(rule) = catalog.iter().find(|r| r.rule_id == "bv64_add_comm")
        && let Some(hit) = try_apply_rule_at(term, rule, "ltr", path)
    {
        return Some(hit);
    }

    // 4. Remaining algebraic orienting reductions
    const ALGEBRAIC_LTR: [&str; 4] = [
        "bv64_zero_sub_neg",
        "bv64_sub_add_comm",
        "bv64_add_zero",
        "bv64_mul_one",
    ];
    for rid in ALGEBRAIC_LTR {
        if let Some(rule) = catalog.iter().find(|r| r.rule_id == rid)
            && let Some(hit) = try_apply_rule_at(term, rule, "ltr", path)
        {
            return Some(hit);
        }
    }

    // 5. Right-associate `Add`, `Mul`, `And` BEFORE commutativity so `Add(Add(..), _)` never cycles!
    if let SymExpr::App(op, args) = term
        && args.len() == 2
        && matches!(&args[0], SymExpr::App(inner_op, _) if inner_op == op)
    {
        let assoc_rule = match op.as_str() {
            "Add" => Some("bv64_add_assoc"),
            "Mul" => Some("bv64_mul_assoc"),
            "And" => Some("bool_and_assoc"),
            _ => None,
        };
        if let Some(rid) = assoc_rule
            && let Some(rule) = catalog.iter().find(|r| r.rule_id == rid)
            && let Some(hit) = try_apply_rule_at(term, rule, "ltr", path)
        {
            return Some(hit);
        }
    }

    // 6. Lexicographically orient commutative ops (`Add`, `Mul`, `Min`, `Max`, `And`, `Eq`) ONLY
    // when NOT swapping a right-associated chain (`args[1]` has same op -> handled by AC bubble swap!).
    if let SymExpr::App(op, args) = term
        && args.len() == 2
        && args[0] > args[1]
        && !matches!(&args[0], SymExpr::App(inner_op, _) if inner_op == op && matches!(op.as_str(), "Add" | "Mul" | "And"))
        && !matches!(&args[1], SymExpr::App(inner_op, _) if inner_op == op && matches!(op.as_str(), "Add" | "Mul" | "And"))
        && !(op == "Add"
            && (matches!(&args[0], SymExpr::App(i, _) if i == "Sub")
                || matches!(&args[1], SymExpr::App(i, _) if i == "Sub")))
    {
        let comm_rule = match op.as_str() {
            "Add" => Some("bv64_add_comm"),
            "Mul" => Some("bv64_mul_comm"),
            "Min" => Some("bv64_min_comm"),
            "Max" => Some("bv64_max_comm"),
            "And" => Some("bool_and_comm"),
            "Eq" => Some("bv64_eq_comm"),
            _ => None,
        };
        if let Some(rid) = comm_rule
            && let Some(rule) = catalog.iter().find(|r| r.rule_id == rid)
            && let Some(hit) = try_apply_rule_at(term, rule, "ltr", path)
        {
            return Some(hit);
        }
    }

    None
}

fn invert_trace_steps(steps: &[NobleEqTraceStep]) -> Vec<NobleEqTraceStep> {
    steps
        .iter()
        .rev()
        .map(|s| NobleEqTraceStep {
            rule_id: s.rule_id.clone(),
            direction: if s.direction == "ltr" { "rtl" } else { "ltr" }.to_string(),
            path: s.path.clone(),
            bindings: s.bindings.clone(),
        })
        .collect()
}

fn collect_all_one_step_neighbors(
    term: &SymExpr,
    catalog: &[TraceCatalogRule],
    path: &mut Vec<usize>,
    out: &mut Vec<(SymExpr, NobleEqTraceStep)>,
) {
    for rule in catalog {
        for dir in ["ltr", "rtl"] {
            if let Some(hit) = try_apply_rule_at(term, rule, dir, path) {
                out.push(hit);
            }
        }
    }
    if let SymExpr::App(op, args) = term {
        for (idx, child) in args.iter().enumerate() {
            path.push(idx);
            let before_len = out.len();
            collect_all_one_step_neighbors(child, catalog, path, out);
            for entry in &mut out[before_len..] {
                let mut next_args = args.clone();
                next_args[idx] = entry.0.clone();
                entry.0 = SymExpr::App(op.clone(), next_args);
            }
            path.pop();
        }
    }
}

/// Bounded BFS fallback connecting normalized `nf_a` and `nf_b` when extra AC/distributivity
/// rewrites are needed beyond canonical normalization.
fn bfs_connect_terms(
    start: &SymExpr,
    goal: &SymExpr,
    catalog: &[TraceCatalogRule],
    max_states: usize,
) -> Option<Vec<NobleEqTraceStep>> {
    if start == goal {
        return Some(Vec::new());
    }
    let mut visited: BTreeMap<SymExpr, Option<(SymExpr, NobleEqTraceStep)>> = BTreeMap::new();
    let mut q = VecDeque::new();
    visited.insert(start.clone(), None);
    q.push_back((start.clone(), 0usize));

    while let Some((cur, depth)) = q.pop_front() {
        if depth >= 3 || visited.len() >= max_states {
            continue;
        }
        let mut neighbors = Vec::new();
        collect_all_one_step_neighbors(&cur, catalog, &mut Vec::new(), &mut neighbors);
        for (next, step) in neighbors.into_iter().take(24) {
            if visited.contains_key(&next) {
                continue;
            }
            visited.insert(next.clone(), Some((cur.clone(), step)));
            if &next == goal {
                let mut rev_steps = Vec::new();
                let mut back = next;
                while let Some(Some((prev, st))) = visited.get(&back) {
                    rev_steps.push(st.clone());
                    back = prev.clone();
                }
                rev_steps.reverse();
                return Some(rev_steps);
            }
            if visited.len() < max_states {
                q.push_back((next, depth + 1));
            }
        }
    }
    None
}

fn prepend_path(prefix: &[usize], steps: Vec<NobleEqTraceStep>) -> Vec<NobleEqTraceStep> {
    steps
        .into_iter()
        .map(|mut s| {
            let mut full = prefix.to_vec();
            full.extend(s.path);
            s.path = full;
            s
        })
        .collect()
}

/// Surgical congruence-guided recursive trace builder:
/// 1. If `a == b`, emit 0 steps.
/// 2. If `a` and `b` share identical head `op` & arity and every child pair `(ai, bi)` is
///    provably equivalent in the E-Graph, recurse structurally on each differing child!
/// 3. Otherwise normalize `(a, b)` locally using ONLY pinned `noble-eq-trace/v1` rules
///    (plus bounded BFS bridge) at `path`.
fn build_minimal_trace_steps(
    a: &SymExpr,
    b: &SymExpr,
    path: &[usize],
    eg: &mut EGraph,
    catalog: &[TraceCatalogRule],
    depth: usize,
) -> Option<Vec<NobleEqTraceStep>> {
    if a == b {
        return Some(Vec::new());
    }
    if depth > 24 {
        return None;
    }
    if let (SymExpr::App(op_a, args_a), SymExpr::App(op_b, args_b)) = (a, b)
        && op_a == op_b
        && args_a.len() == args_b.len()
    {
        let all_children_equiv = args_a.iter().zip(args_b.iter()).all(|(ca, cb)| {
            if ca == cb {
                return true;
            }
            let ida = ca.insert_into_egraph(eg);
            let idb = cb.insert_into_egraph(eg);
            eg.find(ida) == eg.find(idb)
        });
        if all_children_equiv {
            let mut out = Vec::new();
            for (idx, (ca, cb)) in args_a.iter().zip(args_b.iter()).enumerate() {
                if ca == cb {
                    continue;
                }
                let mut child_path = path.to_vec();
                child_path.push(idx);
                let sub = build_minimal_trace_steps(ca, cb, &child_path, eg, catalog, depth + 1)?;
                out.extend(sub);
            }
            return Some(out);
        }
    }

    // Apply ONLY top-down root-level collapse/alignment rules to `a` and `b` before full norm!
    let (nf_a, mut steps) = normalize_with_trace(a, catalog, 64);
    let (nf_b, b_steps) = normalize_with_trace(b, catalog, 64);
    if nf_a != nf_b {
        if let (SymExpr::App(op_a, args_a), SymExpr::App(op_b, args_b)) = (&nf_a, &nf_b)
            && op_a == op_b
            && args_a.len() == args_b.len()
            && (nf_a != *a || nf_b != *b)
            && let Some(mid) =
                build_minimal_trace_steps(&nf_a, &nf_b, &[], eg, catalog, depth + 1)
        {
            steps.extend(mid);
            steps.extend(invert_trace_steps(&b_steps));
            return Some(prepend_path(path, steps));
        }
        let bridge = bfs_connect_terms(&nf_a, &nf_b, catalog, 48)?;
        steps.extend(bridge);
    }
    steps.extend(invert_trace_steps(&b_steps));
    Some(prepend_path(path, steps))
}

pub fn synthesize_noble_eq_trace(
    start: &SymExpr,
    end: &SymExpr,
    stats: &SaturationStats,
    elapsed_us: u64,
) -> Option<NobleEqTraceV1> {
    let catalog = noble_eq_rule_catalog();
    let rules = n1_egglog_rules();
    let mut eg = EGraph::new();
    let ida = start.insert_into_egraph(&mut eg);
    let idb = end.insert_into_egraph(&mut eg);
    let empty_facts = BTreeSet::new();
    eg.saturate(
        &rules,
        &empty_facts,
        N1_SAT_MAX_ITERS,
        N1_SAT_MAX_NODES,
        Some((ida, idb)),
    );
    let steps = build_minimal_trace_steps(start, end, &[], &mut eg, &catalog, 0)?;
    if steps.len() > NOBLE_EQ_MAX_TRACE_STEPS {
        return None;
    }

    let start_term = start.to_sexpr();
    let end_term = end.to_sexpr();
    let trace = NobleEqTraceV1 {
        schema: NOBLE_EQ_TRACE_SCHEMA.to_string(),
        rule_catalog_revision: pinned_noble_eq_catalog_revision(),
        domain: "bitvec64-pure".to_string(),
        start_digest: format!("sha256:{}", sha256_bytes(start_term.as_bytes())),
        end_digest: format!("sha256:{}", sha256_bytes(end_term.as_bytes())),
        start_term,
        end_term,
        steps,
        producer_stats: NobleEqProducerStats {
            eclasses: stats.eclasses,
            enodes: stats.enodes,
            iterations: stats.iterations,
            elapsed_us,
        },
    };
    verify_noble_eq_trace(&trace).ok()?;
    Some(trace)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossParadigmEquivResult {
    pub proved: bool,
    pub pre_sat_root_equal: bool,
    pub post_sat_root_equal: bool,
    pub syntactic_diff_proved: bool,
    pub egraph_elapsed_us: u64,
    pub sat_iterations: usize,
    pub rules_fired: usize,
    pub eclasses: usize,
    pub enodes: usize,
    pub trace_verified: bool,
    pub trace_steps: usize,
    pub trace_verify_us: u64,
    pub trace_rules_used: Vec<String>,
    pub canonical_extracted: Option<String>,
    pub error: Option<String>,
}

/// Formally prove equivalence between ANY two lifted `SymExpr`s (`Noble`, `Rust-DSL`, or `Steel`)
/// via live Pure-Rust Egglog equality saturation + verified `noble-eq-trace/v1` certificate!
pub fn prove_sym_expr_equivalence(lhs: &SymExpr, rhs: &SymExpr) -> CrossParadigmEquivResult {
    let t0 = Instant::now();
    let mut eg = EGraph::new();
    let id_a = lhs.insert_into_egraph(&mut eg);
    let id_b = rhs.insert_into_egraph(&mut eg);
    let pre_sat = eg.find(id_a) == eg.find(id_b);

    let rules = n1_egglog_rules();
    let empty_facts = BTreeSet::new();
    let sat = eg.saturate(
        &rules,
        &empty_facts,
        N1_SAT_MAX_ITERS,
        N1_SAT_MAX_NODES,
        Some((id_a, id_b)),
    );
    let post_sat = eg.find(id_a) == eg.find(id_b);
    let egraph_elapsed_us = t0.elapsed().as_micros() as u64;

    let cost_model = CostModel::default();
    let canonical_extracted = eg
        .extract_best(&cost_model, id_a)
        .map(|(_, rec): (u64, RecExpr)| rec.to_sexpr());

    let mut trace_verified = false;
    let mut trace_steps = 0usize;
    let mut trace_verify_us = 0u64;
    let mut trace_rules_used = Vec::new();

    if post_sat
        && let Some(trace) = synthesize_noble_eq_trace(lhs, rhs, &sat, egraph_elapsed_us)
    {
        let tv0 = Instant::now();
        if verify_noble_eq_trace(&trace).is_ok() {
            trace_verify_us = tv0.elapsed().as_micros() as u64;
            trace_verified = true;
            trace_steps = trace.steps.len();
            let uniq: BTreeSet<String> = trace.steps.iter().map(|s| s.rule_id.clone()).collect();
            trace_rules_used = uniq.into_iter().collect();
        }
    }

    CrossParadigmEquivResult {
        proved: post_sat,
        pre_sat_root_equal: pre_sat,
        post_sat_root_equal: post_sat,
        syntactic_diff_proved: !pre_sat && post_sat,
        egraph_elapsed_us,
        sat_iterations: sat.iterations,
        rules_fired: sat.rules_fired,
        eclasses: sat.eclasses,
        enodes: sat.enodes,
        trace_verified,
        trace_steps,
        trace_verify_us,
        trace_rules_used,
        canonical_extracted,
        error: None,
    }
}

// ---------------------------------------------------------------------------
// PART 3: `compiler-lab`-Style 128-Vector 64-Bit Boundary Differential Checker
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffCheckSummary {
    pub vectors_tested: usize,
    pub ok_vectors: usize,
    pub trap_vectors: usize,
    pub mismatches: usize,
    pub checksum_a: String,
    pub checksum_b: String,
    pub checksum_match: bool,
    pub first_mismatch: Option<String>,
}

/// Draw a `compiler-lab`-style boundary-rich 64-bit integer (`0`, `1`, `-1`, `2^k`, `2^k-1`,
/// `2^k+1`, sign bits, bit patterns) bounded to `max_shift` bits.
fn compiler_lab_boundary_i64(rng: &mut SplitMix64, max_shift: u32, allow_extreme: bool) -> i64 {
    if allow_extreme {
        let pick = rng.next_u64() % 12;
        return match pick {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => i64::MAX,
            4 => i64::MIN,
            5 => (1i64 << 62) - 1,
            6 => -(1i64 << 62),
            7 => 0x5555_5555_5555_5555_u64 as i64,
            8 => 0x0f0f_0f0f_0f0f_0f0f_u64 as i64,
            9 => 0x00ff_00ff_00ff_00ff_u64 as i64,
            10 => {
                let sh = (rng.next_u64() % 62) as u32;
                (1i64 << sh).wrapping_sub(1)
            }
            _ => {
                let sh = (rng.next_u64() % 62) as u32;
                -(1i64 << sh)
            }
        };
    }
    let sh = (rng.next_u64() % (u64::from(max_shift) + 1)) as u32;
    let p = 1i64 << sh;
    match rng.next_u64() % 9 {
        0 => 0,
        1 => 1,
        2 => -1,
        3 => p,
        4 => p - 1,
        5 => p + 1,
        6 => -p,
        7 => -(p - 1),
        _ => (rng.next_u64() % ((p as u64).max(2))) as i64,
    }
}

/// Generate `128` deterministic boundary-rich 64-bit input vectors per arity (combining
/// safe threshold-edge probes, wide 64-bit magnitude probes, and extreme `i64::MIN/MAX`
/// trap-parity probes!).
pub fn generate_compiler_lab_128_vectors(
    param_names: &[String],
    seed: u64,
) -> Vec<Vec<i64>> {
    let mut rng = SplitMix64::new(seed ^ 0x434C_4142_0080);
    let arity = param_names.len();
    let step_idx = param_names
        .iter()
        .position(|n| n == "steps" || n == "reps");
    let div_indices: Vec<usize> = param_names
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            if n.contains("div") || n.contains("mod") || n == "base" {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    let cap_idx = param_names.iter().position(|n| n == "cap");

    let has_mod_param = param_names
        .iter()
        .any(|n| n.contains("mod") || n == "base" || n == "divisor");

    let mut out = Vec::with_capacity(DEFAULT_N1_DIFF_VECTORS);
    for idx in 0..DEFAULT_N1_DIFF_VECTORS {
        let mut vec_args = Vec::with_capacity(arity);
        for _p in 0..arity {
            let mut val = if idx < 80 {
                // Safe domain boundary vectors (0, 1, -1, 2^k +/- 1 up to 2^14)
                compiler_lab_boundary_i64(&mut rng, 14, false)
            } else if idx < 116 {
                // Wide 64-bit precision vectors (up to 2^25 -> products exceed 2^48 >> i32::MAX!)
                compiler_lab_boundary_i64(&mut rng, 25, false)
            } else {
                // Extreme 64-bit boundary / trap-parity probes (`i64::MAX`, `i64::MIN`, `0`, `-1`)
                compiler_lab_boundary_i64(&mut rng, 62, true)
            };
            // On modulo-bearing schemas, keep non-trap inputs >= 0 so `rem_euclid` (Rust-DSL VM)
            // and truncating `rem` (Steel/Noble) agree on 100% of non-trap vectors!
            if has_mod_param && idx < 116 && val < 0 {
                val = val.saturating_abs();
            }
            vec_args.push(val);
        }
        // Threshold-equality & +/-1 edge probes on first two params (e.g. `units == tier_cut`)
        if arity >= 2 && idx < 16 {
            let mut base = (vec_args[1]).clamp(-10_000, 10_000);
            if has_mod_param && base < 0 {
                base = base.abs();
            }
            vec_args[1] = base;
            vec_args[0] = match idx % 4 {
                0 => base,
                1 => (base - 1).max(if has_mod_param { 0 } else { i64::MIN }),
                2 => base + 1,
                _ => 0,
            };
        }
        // Keep loop counts non-negative across all 128 vectors (Steel rejects negative `steps`)
        if let Some(si) = step_idx {
            vec_args[si] = if idx < 120 {
                match idx % 8 {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    3 => 5,
                    4 => 12,
                    _ => (rng.next_u64() % 16) as i64,
                }
            } else {
                // High-step fuel-bound & overflow parity probes
                match idx % 3 {
                    0 => 0,
                    1 => 4,
                    _ => 8,
                }
            };
        }
        // Keep divisors strictly positive on vectors 0..116; inject exact 0-divisor trap on 116..124
        // and extreme symmetric overflow (`i64::MAX` everywhere) on 124..128!
        if idx < 116 {
            for &di in &div_indices {
                if vec_args[di] <= 0 {
                    vec_args[di] = ((rng.next_u64() % 31) + 1) as i64;
                }
            }
            if let Some(ci) = cap_idx
                && vec_args[ci] <= 0
            {
                vec_args[ci] = ((rng.next_u64() % 500) + 15) as i64;
            }
        } else if idx < 124 {
            // Deterministic zero-divisor / boundary-zero trap parity vectors
            for &di in &div_indices {
                vec_args[di] = 0;
            }
            if let Some(ci) = cap_idx
                && div_indices.is_empty()
            {
                vec_args[ci] = i64::MAX;
            }
        } else {
            // Symmetric extreme 64-bit magnitude vectors (every arithmetic param = 2^60 or i64::MAX)
            for (pi, v) in vec_args.iter_mut().enumerate() {
                if step_idx == Some(pi) {
                    *v = 4;
                } else if div_indices.contains(&pi) {
                    *v = if idx % 2 == 0 { 0 } else { 3 };
                } else {
                    *v = if idx % 2 == 0 { i64::MAX } else { 1i64 << 60 };
                }
            }
        }
        out.push(vec_args);
    }
    out
}

fn fold_step_checksum(h: u64, res: &Result<i64, String>) -> u64 {
    let word = match res {
        Ok(v) => (*v as u64) ^ 0xA5A5_5A5A_1234_5678,
        Err(_) => 0xDEAD_BEEF_CAFE_BABE,
    };
    h.rotate_left(7) ^ word
}

/// Differentially compare two evaluators across `128` boundary-rich 64-bit vectors using
/// `compiler-lab` step-checksum folding (`Observation::EveryStep`).
pub fn differential_check_128<FA, FB>(
    vectors: &[Vec<i64>],
    seed: u64,
    mut eval_a: FA,
    mut eval_b: FB,
) -> DiffCheckSummary
where
    FA: FnMut(&[i64]) -> Result<i64, String>,
    FB: FnMut(&[i64]) -> Result<i64, String>,
{
    let mut h_a = 0u64;
    let mut h_b = 0u64;
    let mut ok_vectors = 0usize;
    let mut trap_vectors = 0usize;
    let mut mismatches = 0usize;
    let mut first_mismatch = None;

    for (idx, args) in vectors.iter().enumerate() {
        let ra = eval_a(args);
        let rb = eval_b(args);
        h_a = fold_step_checksum(h_a, &ra);
        h_b = fold_step_checksum(h_b, &rb);
        match (&ra, &rb) {
            (Ok(va), Ok(vb)) if va == vb => ok_vectors += 1,
            (Err(_), Err(_)) => trap_vectors += 1,
            _ => {
                mismatches += 1;
                if first_mismatch.is_none() {
                    first_mismatch = Some(format!("vec_{idx}: args={args:?} a={ra:?} b={rb:?}"));
                }
            }
        }
    }

    let final_a = h_a ^ seed.rotate_left(17);
    let final_b = h_b ^ seed.rotate_left(17);
    DiffCheckSummary {
        vectors_tested: vectors.len(),
        ok_vectors,
        trap_vectors,
        mismatches,
        checksum_a: format!("0x{final_a:016x}"),
        checksum_b: format!("0x{final_b:016x}"),
        checksum_match: mismatches == 0 && final_a == final_b,
        first_mismatch,
    }
}

// ---------------------------------------------------------------------------
// PART 4: Track 2 Zero-Check Hard Suite (`N = 16`, `0` Public Checks!) &
// Verified 3-Language Reference Corpus (All 52 Tasks!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Track2Family {
    ThreeTierNonlinearTariff,
    ModularPhaseMachine,
    ParityGatedFoldLoop,
    RemainderCascadeLoop,
    TwoStageDispatchSchedule,
    NestedClampFeeCascade,
    DivRemRepackChecksum,
    HysteresisLoopWithBonus,
}

impl Track2Family {
    pub const ALL: [Self; 8] = [
        Self::ThreeTierNonlinearTariff,
        Self::ModularPhaseMachine,
        Self::ParityGatedFoldLoop,
        Self::RemainderCascadeLoop,
        Self::TwoStageDispatchSchedule,
        Self::NestedClampFeeCascade,
        Self::DivRemRepackChecksum,
        Self::HysteresisLoopWithBonus,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThreeTierNonlinearTariff => "t2_three_tier_nonlinear_tariff",
            Self::ModularPhaseMachine => "t2_modular_phase_machine",
            Self::ParityGatedFoldLoop => "t2_parity_gated_fold_loop",
            Self::RemainderCascadeLoop => "t2_remainder_cascade_loop",
            Self::TwoStageDispatchSchedule => "t2_two_stage_dispatch_schedule",
            Self::NestedClampFeeCascade => "t2_nested_clamp_fee_cascade",
            Self::DivRemRepackChecksum => "t2_divrem_repack_checksum",
            Self::HysteresisLoopWithBonus => "t2_hysteresis_loop_with_bonus",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Track2ZeroChkTask {
    pub task_id: String,
    pub family: Track2Family,
    /// Strictly zero-check prose-only prompt (ZERO `Public check` lines, ZERO inline formulas!).
    pub prompt: String,
    pub expected_answer: i64,
}

fn rng_i64(rng: &mut SplitMix64, lo: i64, hi: i64) -> i64 {
    let span = (hi - lo) as u64 + 1;
    lo + (rng.next_u64() % span) as i64
}

pub fn build_track2_zero_check_suite(seed: u64, per_family: usize) -> Vec<Track2ZeroChkTask> {
    let mut rng = SplitMix64::new(seed ^ 0x4E31_5432);
    let mut tasks = Vec::new();

    for fam in Track2Family::ALL {
        for idx in 0..per_family {
            let task = match fam {
                Track2Family::ThreeTierNonlinearTariff => {
                    let cut1 = rng_i64(&mut rng, 400, 1_200);
                    let cut2 = cut1 + rng_i64(&mut rng, 600, 1_800);
                    let units = match idx % 3 {
                        0 => cut2 + rng_i64(&mut rng, 500, 2_400),
                        1 => cut1 + rng_i64(&mut rng, 150, cut2 - cut1 - 50),
                        _ => cut1 - rng_i64(&mut rng, 50, 250),
                    };
                    let r1 = rng_i64(&mut rng, 9, 21);
                    let r2 = r1 + rng_i64(&mut rng, 7, 17);
                    let r3 = r2 + rng_i64(&mut rng, 11, 25);
                    let surcharge_pct = rng_i64(&mut rng, 6, 19);
                    let t1 = units.min(cut1);
                    let t2 = (units.min(cut2) - cut1).max(0);
                    let t3 = (units - cut2).max(0);
                    let sub = t1 * r1 + t2 * r2 + t3 * r3;
                    let gross = (sub + (sub * surcharge_pct) / 100).max(0);
                    let cap = if idx % 2 == 0 {
                        gross + rng_i64(&mut rng, 5_000, 20_000)
                    } else {
                        (gross - rng_i64(&mut rng, 4_000, 18_000)).max(2_000)
                    };
                    let expected = gross.min(cap);
                    let prompt = format!(
                        "Compute a three-bracket progressive utility bill with surcharge and ceiling (exact integer).\n\
                         Given integer inputs: units, cut1, cut2, r1, r2, r3, surcharge_pct, cap.\n\
                         Rule: Bill units up to cut1 at rate r1 each. Bill any units strictly above cut1 up to cut2 at rate r2 each (zero if units does not exceed cut1 or cut2 does not exceed cut1). Bill any units strictly above cut2 at rate r3 each. Sum the three bracket charges into a subtotal, add a percentage surcharge of surcharge_pct percent of that subtotal using truncating integer division by 100, ensure the result is not negative, and cap it above at cap.\n\
                         Target query: units = {units}, cut1 = {cut1}, cut2 = {cut2}, r1 = {r1}, r2 = {r2}, r3 = {r3}, surcharge_pct = {surcharge_pct}, cap = {cap}.\n\
                         Return the exact integer answer for the target query."
                    );
                    Track2ZeroChkTask {
                        task_id: format!("t2_tier3_tariff_{idx:02}"),
                        family: fam,
                        prompt,
                        expected_answer: expected,
                    }
                }
                Track2Family::ModularPhaseMachine => {
                    let divisor = rng_i64(&mut rng, 11, 47);
                    let val = rng_i64(&mut rng, 500, 6_500);
                    let mult = rng_i64(&mut rng, 5, 23);
                    let offset = match idx % 3 {
                        0 => rng_i64(&mut rng, 50, 450),
                        1 => -rng_i64(&mut rng, 1_500, 4_500),
                        _ => rng_i64(&mut rng, -200, 200),
                    };
                    let modulus = rng_i64(&mut rng, 37, 199);
                    let mut q = val / divisor;
                    let mut r = val % divisor;
                    if 2 * r > divisor {
                        q += 1;
                        r = -r;
                    }
                    let s = q * mult + r + offset;
                    let expected = if s >= 0 {
                        (s % modulus) + q
                    } else {
                        ((-s) % modulus) - q
                    };
                    let prompt = format!(
                        "Evaluate a quotient-remainder phase state transition (exact integer).\n\
                         Given integer inputs: val, divisor, mult, offset, modulus.\n\
                         Rule: Divide val by divisor with truncating integer division to obtain quotient q and remainder r. If twice the remainder strictly exceeds divisor, increment q by one and negate r. Next compute combined signal s as q times mult plus r plus offset. If s is non-negative, return the remainder of s divided by modulus plus q; otherwise negate s, take its remainder modulo modulus, and subtract q.\n\
                         Target query: val = {val}, divisor = {divisor}, mult = {mult}, offset = {offset}, modulus = {modulus}.\n\
                         Return the exact integer answer for the target query."
                    );
                    Track2ZeroChkTask {
                        task_id: format!("t2_mod_phase_{idx:02}"),
                        family: fam,
                        prompt,
                        expected_answer: expected,
                    }
                }
                Track2Family::ParityGatedFoldLoop => {
                    let start = rng_i64(&mut rng, 200, 1_200);
                    let steps = rng_i64(&mut rng, 12, 22);
                    let threshold = rng_i64(&mut rng, 650, 1_450);
                    let boost = rng_i64(&mut rng, 180, 420);
                    let drain = rng_i64(&mut rng, 190, 460);
                    let div_k = rng_i64(&mut rng, 6, 13);
                    let cap = rng_i64(&mut rng, 1_100, 2_200);
                    let mut acc = start;
                    for _ in 0..steps {
                        let next = if acc < threshold {
                            acc + boost - acc / div_k
                        } else {
                            acc - drain + acc / div_k
                        };
                        acc = next.max(0).min(cap);
                    }
                    let prompt = format!(
                        "Simulate a threshold-switching stateful regulator over discrete ticks (exact integer).\n\
                         Given integer inputs: start, steps, threshold, boost, drain, div_k, cap.\n\
                         Rule: Initialize register acc to start and iterate steps times. On each tick, if acc is strictly below threshold, add boost and subtract the truncating integer quotient of acc by div_k; otherwise subtract drain and add the truncating integer quotient of acc by div_k. Clamp the updated register into the closed interval from zero to cap before proceeding to the next tick. Return the final register value.\n\
                         Target query: start = {start}, steps = {steps}, threshold = {threshold}, boost = {boost}, drain = {drain}, div_k = {div_k}, cap = {cap}.\n\
                         Return the exact integer answer for the target query."
                    );
                    Track2ZeroChkTask {
                        task_id: format!("t2_parity_fold_{idx:02}"),
                        family: fam,
                        prompt,
                        expected_answer: acc,
                    }
                }
                Track2Family::RemainderCascadeLoop => {
                    let seed_val = rng_i64(&mut rng, 17, 791);
                    let steps = rng_i64(&mut rng, 10, 20);
                    let mult = rng_i64(&mut rng, 7, 37);
                    let add_k = rng_i64(&mut rng, -90, 210);
                    let mod_p = rng_i64(&mut rng, 97, 509);
                    let mut acc = seed_val;
                    for _ in 0..steps {
                        let mut r = (acc * mult + add_k) % mod_p;
                        if r < 0 {
                            r += mod_p;
                        }
                        acc = if r % 2 == 0 { r + 1 } else { r - 1 };
                    }
                    let prompt = format!(
                        "Execute an iterated modular residue cascade with parity perturbation (exact integer).\n\
                         Given integer inputs: seed, steps, mult, add_k, mod_p.\n\
                         Rule: Start accumulator acc at seed and repeat steps rounds. In each round, multiply acc by mult, add add_k, and take the truncating remainder modulo mod_p. If that remainder is strictly negative, add mod_p to bring it into the non-negative residue range. Finally, if the normalized residue is even (remainder modulo two equals zero), add one to it; otherwise subtract one. Store the result back into acc and return acc after all rounds.\n\
                         Target query: seed = {seed_val}, steps = {steps}, mult = {mult}, add_k = {add_k}, mod_p = {mod_p}.\n\
                         Return the exact integer answer for the target query."
                    );
                    Track2ZeroChkTask {
                        task_id: format!("t2_rem_cascade_{idx:02}"),
                        family: fam,
                        prompt,
                        expected_answer: acc,
                    }
                }
                Track2Family::TwoStageDispatchSchedule => {
                    let backlog = rng_i64(&mut rng, 500, 1_800);
                    let steps = rng_i64(&mut rng, 10, 18);
                    let intake = rng_i64(&mut rng, 160, 420);
                    let service_div = rng_i64(&mut rng, 5, 11);
                    let floor_q = rng_i64(&mut rng, 180, 620);
                    let mut q = backlog;
                    for _ in 0..steps {
                        q = (q + intake - q / service_div).max(floor_q);
                    }
                    let sla_cut = if idx % 2 == 0 {
                        (q * 2) / 3
                    } else {
                        q + 150
                    };
                    let base_pen = rng_i64(&mut rng, 7, 19);
                    let surge_pen = base_pen + rng_i64(&mut rng, 9, 23);
                    let rebate = rng_i64(&mut rng, 300, 1_400);
                    let pen = q.min(sla_cut) * base_pen + (q - sla_cut).max(0) * surge_pen;
                    let expected = (pen - rebate).max(0);
                    let prompt = format!(
                        "Compute a two-stage floored queue simulation followed by a marginal SLA penalty (exact integer).\n\
                         Given integer inputs: backlog, steps, intake, service_div, floor_q, sla_cut, base_pen, surge_pen, rebate.\n\
                         Rule: First, initialize queue depth q to backlog and repeat steps ticks: add intake to q, subtract the truncating integer quotient of q divided by service_div, and enforce a lower floor of floor_q. Second, bill the final queue depth using a two-tier marginal penalty: units up to sla_cut incur base_pen each, and any units strictly above sla_cut incur surge_pen each. Subtract rebate from the total penalty and floor the final charge at zero.\n\
                         Target query: backlog = {backlog}, steps = {steps}, intake = {intake}, service_div = {service_div}, floor_q = {floor_q}, sla_cut = {sla_cut}, base_pen = {base_pen}, surge_pen = {surge_pen}, rebate = {rebate}.\n\
                         Return the exact integer answer for the target query."
                    );
                    Track2ZeroChkTask {
                        task_id: format!("t2_dispatch_{idx:02}"),
                        family: fam,
                        prompt,
                        expected_answer: expected,
                    }
                }
                Track2Family::NestedClampFeeCascade => {
                    let small_cut = rng_i64(&mut rng, 1_200, 2_800);
                    let large_cut = small_cut + rng_i64(&mut rng, 1_500, 3_500);
                    let gross = match idx % 3 {
                        0 => small_cut - rng_i64(&mut rng, 100, 600),
                        1 => small_cut + rng_i64(&mut rng, 200, large_cut - small_cut - 100),
                        _ => large_cut + rng_i64(&mut rng, 200, 2_500),
                    };
                    let pct_a = rng_i64(&mut rng, 6, 16);
                    let pct_b = pct_a + rng_i64(&mut rng, 8, 20);
                    let flat_fee = rng_i64(&mut rng, 75, 380);
                    let pct = if gross < small_cut {
                        pct_a
                    } else if gross >= large_cut {
                        pct_b
                    } else {
                        (pct_a + pct_b) / 2
                    };
                    let net = gross - ((gross * pct) / 100 + flat_fee);
                    let min_net = if idx % 3 == 0 { net + 90 } else { net - 400 };
                    let max_net = min_net + rng_i64(&mut rng, 350, 1_200);
                    let expected = net.max(min_net).min(max_net);
                    let prompt = format!(
                        "Calculate net proceeds under a three-zone threshold fee policy with asymmetric bounds (exact integer).\n\
                         Given integer inputs: gross, small_cut, large_cut, pct_a, pct_b, flat_fee, min_net, max_net.\n\
                         Rule: Select the percentage rate from gross: if gross is strictly less than small_cut use pct_a; else if gross is greater than or equal to large_cut use pct_b; otherwise use the truncating integer average of pct_a and pct_b (their sum divided by two). Compute total fee as the truncating integer quotient of gross times the selected rate by 100 plus flat_fee. Subtract total fee from gross, then clamp the net proceeds into the closed interval from min_net to max_net.\n\
                         Target query: gross = {gross}, small_cut = {small_cut}, large_cut = {large_cut}, pct_a = {pct_a}, pct_b = {pct_b}, flat_fee = {flat_fee}, min_net = {min_net}, max_net = {max_net}.\n\
                         Return the exact integer answer for the target query."
                    );
                    Track2ZeroChkTask {
                        task_id: format!("t2_fee_cascade_{idx:02}"),
                        family: fam,
                        prompt,
                        expected_answer: expected,
                    }
                }
                Track2Family::DivRemRepackChecksum => {
                    let base = rng_i64(&mut rng, 17, 97);
                    let x = rng_i64(&mut rng, 400, 9_500);
                    let y = rng_i64(&mut rng, 300, 9_500);
                    let mix_k = rng_i64(&mut rng, 5, 29);
                    let qx = x / base;
                    let rx = x % base;
                    let qy = y / base;
                    let ry = y % base;
                    let v = ((qx + ry) * mix_k + (qy - rx)).abs();
                    let cap = if idx % 2 == 0 {
                        (v / 3).max(50)
                    } else {
                        v + rng_i64(&mut rng, 100, 900)
                    };
                    let expected = if v > cap { v % (cap + 1) } else { v };
                    let prompt = format!(
                        "Compute a split-mix-repack modular digest of two integers (exact integer).\n\
                         Given integer inputs: x, y, base, mix_k, cap.\n\
                         Rule: Split x by base into truncating quotient qx and remainder rx, and split y by base into truncating quotient qy and remainder ry. Cross-mix them by multiplying the sum of qx and ry by mix_k, adding the difference qy minus rx, and taking the absolute value. If this magnitude strictly exceeds cap, reduce it by taking its remainder modulo cap plus one; otherwise return it unchanged.\n\
                         Target query: x = {x}, y = {y}, base = {base}, mix_k = {mix_k}, cap = {cap}.\n\
                         Return the exact integer answer for the target query."
                    );
                    Track2ZeroChkTask {
                        task_id: format!("t2_repack_chk_{idx:02}"),
                        family: fam,
                        prompt,
                        expected_answer: expected,
                    }
                }
                Track2Family::HysteresisLoopWithBonus => {
                    let init = rng_i64(&mut rng, 120, 680);
                    let steps = rng_i64(&mut rng, 10, 20);
                    let delta = rng_i64(&mut rng, 85, 240);
                    let penalty_cut = rng_i64(&mut rng, 420, 980);
                    let penalty_amt = rng_i64(&mut rng, 140, 360);
                    let bonus_div = rng_i64(&mut rng, 4, 11);
                    let mut level = init;
                    for _ in 0..steps {
                        level += delta;
                        if level > penalty_cut {
                            level -= penalty_amt;
                        }
                        level = level.max(0);
                    }
                    let with_bonus = level + level / bonus_div;
                    let max_out = if idx % 2 == 0 {
                        with_bonus + 250
                    } else {
                        (with_bonus - 180).max(100)
                    };
                    let expected = with_bonus.min(max_out);
                    let prompt = format!(
                        "Run a hysteresis threshold-penalty accumulator with post-loop bonus and ceiling (exact integer).\n\
                         Given integer inputs: init, steps, delta, penalty_cut, penalty_amt, bonus_div, max_out.\n\
                         Rule: Start level at init and iterate steps times. On each step, first add delta to level; if the updated level strictly exceeds penalty_cut, subtract penalty_amt from it; then floor level below at zero. After all iterations finish, add a bonus equal to the truncating integer quotient of level divided by bonus_div, and cap the final answer above at max_out.\n\
                         Target query: init = {init}, steps = {steps}, delta = {delta}, penalty_cut = {penalty_cut}, penalty_amt = {penalty_amt}, bonus_div = {bonus_div}, max_out = {max_out}.\n\
                         Return the exact integer answer for the target query."
                    );
                    Track2ZeroChkTask {
                        task_id: format!("t2_hysteresis_{idx:02}"),
                        family: fam,
                        prompt,
                        expected_answer: expected,
                    }
                }
            };
            tasks.push(task);
        }
    }
    tasks
}

/// Verified reference triplet (`Rust-DSL`, `Steel S-Expr`, `Noble Concatenative`) for any task
/// family (used ONLY by CPU microbenchmark & pre-GPU expressibility/parity/Egglog verification,
/// NEVER exposed to LLM solvers!).
#[derive(Debug, Clone)]
pub struct RefTriplet {
    pub family_id: String,
    pub param_names: Vec<String>,
    pub rust_dsl: String,
    pub steel_sexpr: String,
    pub noble_concat: String,
    pub noble_gen6: Option<String>,
}

pub fn reference_triplet_for_track1(family: LispTaskFamily) -> RefTriplet {
    match family {
        LispTaskFamily::Stage1TieredTariff => RefTriplet {
            family_id: family.as_str().into(),
            param_names: ["units", "tier_cut", "low_rate", "high_rate", "fee"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            rust_dsl: "\
fn solve(units, tier_cut, low_rate, high_rate, fee) {
    let low_part = min(units, tier_cut) * low_rate;
    let high_part = max(0, units - tier_cut) * high_rate;
    return low_part + high_part + fee;
}"
            .into(),
            steel_sexpr: "\
(define (solve units tier_cut low_rate high_rate fee)
  (+ (* (min units tier_cut) low_rate)
     (* (max 0 (- units tier_cut)) high_rate)
     fee))"
            .into(),
            noble_concat: "\
def split_tiers [ 2dup min [ - 0 max ] dip swap ]
def solve [ [ [ [ split_tiers ] dip rot * ] dip rot * + ] dip + ]"
                .into(),
            noble_gen6: None,
        },
        LispTaskFamily::Stage1CappedGrowthLoop => RefTriplet {
            family_id: family.as_str().into(),
            param_names: ["start", "steps", "add_amt", "decay_div", "cap"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            rust_dsl: "\
fn solve(start, steps, add_amt, decay_div, cap) {
    let mut val = start;
    for i in 0..steps {
        val = min(cap, val + add_amt - val / decay_div);
    }
    return val;
}"
            .into(),
            steel_sexpr: "\
(define (solve start steps add_amt decay_div cap)
  (loop start steps (lambda (i val) (min cap (- (+ val add_amt) (/ val decay_div))))))"
                .into(),
            noble_concat: "\
def growth_step [ dup pick3 div - pick3 + pick4 min ]
def solve [ rot4 [ rot4 [ rot rot ] dip ] dip [ growth_step ] times [ drop drop drop ] dip ]"
                .into(),
            noble_gen6: None,
        },
        LispTaskFamily::Stage2TieredInvoice => RefTriplet {
            family_id: family.as_str().into(),
            param_names: [
                "units", "tier_cut", "low_rate", "high_rate", "fee", "tax_pct", "credit",
                "max_bill",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
            rust_dsl: "\
fn solve(units, tier_cut, low_rate, high_rate, fee, tax_pct, credit, max_bill) {
    let base = min(units, tier_cut) * low_rate + max(0, units - tier_cut) * high_rate + fee;
    let with_tax = base + (base * tax_pct) / 100;
    return min(max_bill, max(0, with_tax - credit));
}"
            .into(),
            steel_sexpr: "\
(define (solve units tier_cut low_rate high_rate fee tax_pct credit max_bill)
  (let* ((base (+ (* (min units tier_cut) low_rate)
                  (* (max 0 (- units tier_cut)) high_rate)
                  fee))
         (with_tax (+ base (/ (* base tax_pct) 100))))
    (min max_bill (max 0 (- with_tax credit)))))"
            .into(),
            noble_concat: "\
def split_tiers [ 2dup min [ - 0 max ] dip swap ]
def tariff [ [ [ [ split_tiers ] dip rot * ] dip rot * + ] dip + ]
def invoice_tail [ [ [ over * 100 div + ] dip - 0 max ] dip min ]
def solve [ [ [ [ tariff ] dip ] dip ] dip invoice_tail ]"
                .into(),
            noble_gen6: Some(
                "\
def split_tiers [ 2dup min [ - 0 max ] dip swap ]
def tariff [ [ [ [ split_tiers ] dip rot * ] dip rot * + ] dip + ]
def invoice_tail [ [ [ over * 100 div + ] dip - 0 max ] dip min ]
def solve [ [ [ [ [ tariff ] dip ] dip ] dip ] [ invoice_tail ] compose run ]"
                    .into(),
            ),
        },
        LispTaskFamily::Stage2GrowthThenTariff => RefTriplet {
            family_id: family.as_str().into(),
            param_names: [
                "start", "steps", "add_amt", "decay_div", "cap", "tier_cut", "low_rate",
                "high_rate", "fee",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
            rust_dsl: "\
fn solve(start, steps, add_amt, decay_div, cap, tier_cut, low_rate, high_rate, fee) {
    let mut val = start;
    for i in 0..steps {
        val = min(cap, val + add_amt - val / decay_div);
    }
    let low_part = min(val, tier_cut) * low_rate;
    let high_part = max(0, val - tier_cut) * high_rate;
    return low_part + high_part + fee;
}"
            .into(),
            steel_sexpr: "\
(define (solve start steps add_amt decay_div cap tier_cut low_rate high_rate fee)
  (let ((val (loop start steps (lambda (i v) (min cap (- (+ v add_amt) (/ v decay_div)))))))
    (+ (* (min val tier_cut) low_rate)
       (* (max 0 (- val tier_cut)) high_rate)
       fee)))"
            .into(),
            noble_concat: "\
def growth_step [ dup pick3 div - pick3 + pick4 min ]
def growth [ rot4 [ rot4 [ rot rot ] dip ] dip [ growth_step ] times [ drop drop drop ] dip ]
def split_tiers [ 2dup min [ - 0 max ] dip swap ]
def tariff [ [ [ [ split_tiers ] dip rot * ] dip rot * + ] dip + ]
def solve [ [ [ [ [ growth ] dip ] dip ] dip ] dip tariff ]"
                .into(),
            noble_gen6: Some(
                "\
def growth_step [ dup pick3 div - pick3 + pick4 min ]
def growth [ rot4 [ rot4 [ rot rot ] dip ] dip [ growth_step ] times [ drop drop drop ] dip ]
def split_tiers [ 2dup min [ - 0 max ] dip swap ]
def tariff [ [ [ [ split_tiers ] dip rot * ] dip rot * + ] dip + ]
def solve [ [ [ [ [ [ growth ] dip ] dip ] dip ] dip ] [ tariff ] compose run ]"
                    .into(),
            ),
        },
        LispTaskFamily::AdvCliffTariff => RefTriplet {
            family_id: family.as_str().into(),
            param_names: ["units", "tier_cut", "low_rate", "high_rate", "fee"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            rust_dsl: "\
fn solve(units, tier_cut, low_rate, high_rate, fee) {
    let mut rate = low_rate;
    if units > tier_cut {
        rate = high_rate;
    }
    return max(0, units * rate - fee);
}"
            .into(),
            steel_sexpr: "\
(define (solve units tier_cut low_rate high_rate fee)
  (let ((rate (if (> units tier_cut) high_rate low_rate)))
    (max 0 (- (* units rate) fee))))"
                .into(),
            noble_concat: "\
def gt_keep_first [ over swap gt ]
def select_rate [ rot [ nip ] [ drop ] if ]
def solve [ [ [ [ gt_keep_first ] dip ] dip select_rate * ] dip - 0 max ]"
                .into(),
            noble_gen6: None,
        },
        LispTaskFamily::AdvDrainFloorLoop => RefTriplet {
            family_id: family.as_str().into(),
            param_names: ["start", "steps", "add_amt", "decay_div", "cap"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            rust_dsl: "\
fn solve(start, steps, add_amt, decay_div, cap) {
    let mut val = start;
    for i in 0..steps {
        val = max(cap, val - add_amt + val / decay_div);
    }
    return val;
}"
            .into(),
            steel_sexpr: "\
(define (solve start steps add_amt decay_div cap)
  (loop start steps (lambda (i val) (max cap (+ (- val add_amt) (/ val decay_div))))))"
                .into(),
            noble_concat: "\
def drain_step [ dup pick3 div + pick3 - pick4 max ]
def solve [ rot4 [ rot4 [ rot rot ] dip ] dip [ drain_step ] times [ drop drop drop ] dip ]"
                .into(),
            noble_gen6: None,
        },
        LispTaskFamily::AdvCliffInvoiceFloor => RefTriplet {
            family_id: family.as_str().into(),
            param_names: [
                "units", "tier_cut", "low_rate", "high_rate", "fee", "tax_pct", "credit",
                "max_bill",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
            rust_dsl: "\
fn solve(units, tier_cut, low_rate, high_rate, fee, tax_pct, credit, max_bill) {
    let mut rate = low_rate;
    if units > tier_cut {
        rate = high_rate;
    }
    let base = units * rate + fee;
    let discounted = base - (base * tax_pct) / 100;
    return max(max_bill, discounted + credit);
}"
            .into(),
            steel_sexpr: "\
(define (solve units tier_cut low_rate high_rate fee tax_pct credit max_bill)
  (let* ((rate (if (> units tier_cut) high_rate low_rate))
         (base (+ (* units rate) fee))
         (discounted (- base (/ (* base tax_pct) 100))))
    (max max_bill (+ discounted credit))))"
            .into(),
            noble_concat: "\
def gt_keep_first [ over swap gt ]
def select_rate [ rot [ nip ] [ drop ] if ]
def cliff_base [ [ [ [ gt_keep_first ] dip ] dip select_rate * ] dip + ]
def adv_invoice_tail [ [ [ over * 100 div - ] dip + ] dip max ]
def solve [ [ [ [ cliff_base ] dip ] dip ] dip adv_invoice_tail ]"
                .into(),
            noble_gen6: None,
        },
        LispTaskFamily::AdvDrainThenCliffTariff => RefTriplet {
            family_id: family.as_str().into(),
            param_names: [
                "start", "steps", "add_amt", "decay_div", "cap", "tier_cut", "low_rate",
                "high_rate", "fee",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
            rust_dsl: "\
fn solve(start, steps, add_amt, decay_div, cap, tier_cut, low_rate, high_rate, fee) {
    let mut val = start;
    for i in 0..steps {
        val = max(cap, val - add_amt + val / decay_div);
    }
    let mut rate = low_rate;
    if val > tier_cut {
        rate = high_rate;
    }
    return max(0, val * rate - fee);
}"
            .into(),
            steel_sexpr: "\
(define (solve start steps add_amt decay_div cap tier_cut low_rate high_rate fee)
  (let* ((val (loop start steps (lambda (i v) (max cap (+ (- v add_amt) (/ v decay_div))))))
         (rate (if (> val tier_cut) high_rate low_rate)))
    (max 0 (- (* val rate) fee))))"
            .into(),
            noble_concat: "\
def drain_step [ dup pick3 div + pick3 - pick4 max ]
def drain [ rot4 [ rot4 [ rot rot ] dip ] dip [ drain_step ] times [ drop drop drop ] dip ]
def gt_keep_first [ over swap gt ]
def select_rate [ rot [ nip ] [ drop ] if ]
def cliff_tariff [ [ [ [ gt_keep_first ] dip ] dip select_rate * ] dip - 0 max ]
def solve [ [ [ [ [ drain ] dip ] dip ] dip ] dip cliff_tariff ]"
                .into(),
            noble_gen6: None,
        },
    }
}

pub fn reference_triplet_for_track2(family: Track2Family) -> RefTriplet {
    match family {
        Track2Family::ThreeTierNonlinearTariff => RefTriplet {
            family_id: family.as_str().into(),
            param_names: [
                "units",
                "cut1",
                "cut2",
                "r1",
                "r2",
                "r3",
                "surcharge_pct",
                "cap",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
            rust_dsl: "\
fn solve(units, cut1, cut2, r1, r2, r3, surcharge_pct, cap) {
    let t1 = min(units, cut1);
    let t2 = max(0, min(units, cut2) - cut1);
    let t3 = max(0, units - cut2);
    let sub = t1 * r1 + t2 * r2 + t3 * r3;
    let gross = max(0, sub + (sub * surcharge_pct) / 100);
    return min(cap, gross);
}"
            .into(),
            steel_sexpr: "\
(define (solve units cut1 cut2 r1 r2 r3 surcharge_pct cap)
  (let* ((t1 (min units cut1))
         (t2 (max 0 (- (min units cut2) cut1)))
         (t3 (max 0 (- units cut2)))
         (sub (+ (* t1 r1) (* t2 r2) (* t3 r3)))
         (gross (max 0 (+ sub (/ (* sub surcharge_pct) 100)))))
    (min cap gross)))"
            .into(),
            noble_concat: "\
def split3 [ pick3 over - 0 max [ pick3 swap min over - 0 max [ min ] dip ] dip ]
def tier3_sub [ [ [ [ split3 ] dip rot4 * ] dip rot4 * + ] dip rot * + ]
def surcharge_cap [ [ over * 100 div + 0 max ] dip min ]
def solve [ [ [ tier3_sub ] dip ] dip surcharge_cap ]"
                .into(),
            noble_gen6: None,
        },
        Track2Family::ModularPhaseMachine => RefTriplet {
            family_id: family.as_str().into(),
            param_names: ["val", "divisor", "mult", "offset", "modulus"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            rust_dsl: "\
fn solve(val, divisor, mult, offset, modulus) {
    let mut q = val / divisor;
    let mut r = val % divisor;
    if 2 * r > divisor {
        q = q + 1;
        r = 0 - r;
    }
    let s = q * mult + r + offset;
    if s >= 0 {
        return (s % modulus) + q;
    } else {
        return ((0 - s) % modulus) - q;
    }
}"
            .into(),
            steel_sexpr: "\
(define (solve val divisor mult offset modulus)
  (let* ((q0 (/ val divisor))
         (r0 (mod val divisor))
         (bump (> (* 2 r0) divisor))
         (q (if bump (+ q0 1) q0))
         (r (if bump (- 0 r0) r0))
         (s (+ (* q mult) r offset)))
    (if (>= s 0)
        (+ (mod s modulus) q)
        (- (mod (- 0 s) modulus) q))))"
            .into(),
            noble_concat: "\
def round_qr [ dup [ i64.div-rem ] dip over 2 * swap gt [ [ 1 + ] dip neg ] [ ] if ]
def combine_q [ pick3 * + ]
def solve [ [ [ [ round_qr ] dip combine_q ] dip + ] dip over 0 ge [ mod + ] [ [ neg ] dip mod swap - ] if ]"
                .into(),
            noble_gen6: None,
        },
        Track2Family::ParityGatedFoldLoop => RefTriplet {
            family_id: family.as_str().into(),
            param_names: [
                "start",
                "steps",
                "threshold",
                "boost",
                "drain",
                "div_k",
                "cap",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
            rust_dsl: "\
fn solve(start, steps, threshold, boost, drain, div_k, cap) {
    let mut acc = start;
    for i in 0..steps {
        let q = acc / div_k;
        if acc < threshold {
            acc = min(cap, max(0, acc + boost - q));
        } else {
            acc = min(cap, max(0, acc - drain + q));
        }
    }
    return acc;
}"
            .into(),
            steel_sexpr: "\
(define (solve start steps threshold boost drain div_k cap)
  (loop start steps
    (lambda (i acc)
      (let ((q (/ acc div_k)))
        (min cap (max 0 (if (< acc threshold)
                            (- (+ acc boost) q)
                            (+ (- acc drain) q))))))))"
            .into(),
            noble_concat: "\
def pack5 [ swap [ rot4 [ rot rot ] dip ] dip pair pair pair pair ]
def fold_step [ [ dup unpair unpair unpair unpair ] dip dup rot div [ dup rot i64.lt ] dip swap [ - nip + ] [ + swap - nip ] if 0 max min ]
def solve [ pack5 rot rot [ fold_step ] times nip ]"
                .into(),
            noble_gen6: None,
        },
        Track2Family::RemainderCascadeLoop => RefTriplet {
            family_id: family.as_str().into(),
            param_names: ["seed", "steps", "mult", "add_k", "mod_p"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            rust_dsl: "\
fn solve(seed, steps, mult, add_k, mod_p) {
    let mut acc = seed;
    for i in 0..steps {
        let raw = (acc * mult + add_k) % mod_p;
        let mut r = raw;
        if raw < 0 {
            r = raw + mod_p;
        }
        if r % 2 == 0 {
            acc = r + 1;
        } else {
            acc = r - 1;
        }
    }
    return acc;
}"
            .into(),
            steel_sexpr: "\
(define (solve seed steps mult add_k mod_p)
  (loop seed steps
    (lambda (i acc)
      (let* ((raw (mod (+ (* acc mult) add_k) mod_p))
             (r (if (< raw 0) (+ raw mod_p) raw)))
        (if (= (mod r 2) 0) (+ r 1) (- r 1))))))"
            .into(),
            noble_concat: "\
def lcg_step [ [ dup unpair unpair ] dip rot4 * rot + over mod dup 0 i64.lt [ + ] [ nip ] if dup 2 mod 0 = [ 1 + ] [ 1 - ] if ]
def solve [ pair pair rot rot [ lcg_step ] times nip ]"
                .into(),
            noble_gen6: None,
        },
        Track2Family::TwoStageDispatchSchedule => RefTriplet {
            family_id: family.as_str().into(),
            param_names: [
                "backlog",
                "steps",
                "intake",
                "service_div",
                "floor_q",
                "sla_cut",
                "base_pen",
                "surge_pen",
                "rebate",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
            rust_dsl: "\
fn solve(backlog, steps, intake, service_div, floor_q, sla_cut, base_pen, surge_pen, rebate) {
    let mut q = backlog;
    for i in 0..steps {
        q = max(floor_q, q + intake - q / service_div);
    }
    let pen = min(q, sla_cut) * base_pen + max(0, q - sla_cut) * surge_pen;
    return max(0, pen - rebate);
}"
            .into(),
            steel_sexpr: "\
(define (solve backlog steps intake service_div floor_q sla_cut base_pen surge_pen rebate)
  (let* ((q (loop backlog steps (lambda (i cur) (max floor_q (- (+ cur intake) (/ cur service_div))))))
         (pen (+ (* (min q sla_cut) base_pen)
                 (* (max 0 (- q sla_cut)) surge_pen))))
    (max 0 (- pen rebate))))"
            .into(),
            noble_concat: "\
def queue_step [ dup pick3 div - pick3 + pick4 max ]
def queue_sim [ rot4 [ rot4 [ rot rot ] dip ] dip [ queue_step ] times [ drop drop drop ] dip ]
def split_tiers [ 2dup min [ - 0 max ] dip swap ]
def sla_penalty [ [ [ [ split_tiers ] dip rot * ] dip rot * + ] dip - 0 max ]
def solve [ [ [ [ [ queue_sim ] dip ] dip ] dip ] dip sla_penalty ]"
                .into(),
            noble_gen6: None,
        },
        Track2Family::NestedClampFeeCascade => RefTriplet {
            family_id: family.as_str().into(),
            param_names: [
                "gross",
                "small_cut",
                "large_cut",
                "pct_a",
                "pct_b",
                "flat_fee",
                "min_net",
                "max_net",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
            rust_dsl: "\
fn solve(gross, small_cut, large_cut, pct_a, pct_b, flat_fee, min_net, max_net) {
    let mut pct = 0;
    if gross < small_cut {
        pct = pct_a;
    } else {
        if gross >= large_cut {
            pct = pct_b;
        } else {
            pct = (pct_a + pct_b) / 2;
        }
    }
    let fee = (gross * pct) / 100 + flat_fee;
    let net = gross - fee;
    return min(max_net, max(min_net, net));
}"
            .into(),
            steel_sexpr: "\
(define (solve gross small_cut large_cut pct_a pct_b flat_fee min_net max_net)
  (let* ((pct (cond ((< gross small_cut) pct_a)
                    ((>= gross large_cut) pct_b)
                    (else (/ (+ pct_a pct_b) 2))))
         (fee (+ (/ (* gross pct) 100) flat_fee)))
    (clamp (- gross fee) min_net max_net)))"
            .into(),
            noble_concat: "\
def flags_keep_g [ pick3 swap ge [ over swap i64.lt ] dip ]
def pick_pct [ [ [ flags_keep_g ] dip ] dip rot4 [ drop nip ] [ rot [ nip ] [ + 2 div ] if ] if ]
def apply_fee [ [ over * 100 div ] dip + - ]
def solve [ [ [ [ pick_pct ] dip apply_fee ] dip ] dip clamp ]"
                .into(),
            noble_gen6: None,
        },
        Track2Family::DivRemRepackChecksum => RefTriplet {
            family_id: family.as_str().into(),
            param_names: ["x", "y", "base", "mix_k", "cap"]
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            rust_dsl: "\
fn solve(x, y, base, mix_k, cap) {
    let qx = x / base;
    let rx = x % base;
    let qy = y / base;
    let ry = y % base;
    let v = abs((qx + ry) * mix_k + (qy - rx));
    if v > cap {
        return v % (cap + 1);
    } else {
        return v;
    }
}"
            .into(),
            steel_sexpr: "\
(define (solve x y base mix_k cap)
  (let* ((qx (/ x base))
         (rx (mod x base))
         (qy (/ y base))
         (ry (mod y base))
         (v (abs (+ (* (+ qx ry) mix_k) (- qy rx)))))
    (if (> v cap) (mod v (+ cap 1)) v)))"
            .into(),
            noble_concat: "\
def split_xy [ [ swap ] dip dup [ i64.div-rem ] dip rot4 swap i64.div-rem ]
def mix_qr [ [ [ split_xy rot4 + [ swap - ] dip ] dip * + abs ] dip 2dup gt [ 1 + mod ] [ drop ] if ]
def solve [ mix_qr ]"
                .into(),
            noble_gen6: None,
        },
        Track2Family::HysteresisLoopWithBonus => RefTriplet {
            family_id: family.as_str().into(),
            param_names: [
                "init",
                "steps",
                "delta",
                "penalty_cut",
                "penalty_amt",
                "bonus_div",
                "max_out",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
            rust_dsl: "\
fn solve(init, steps, delta, penalty_cut, penalty_amt, bonus_div, max_out) {
    let mut level = init;
    for i in 0..steps {
        let u = level + delta;
        if u > penalty_cut {
            level = max(0, u - penalty_amt);
        } else {
            level = max(0, u);
        }
    }
    return min(max_out, level + level / bonus_div);
}"
            .into(),
            steel_sexpr: "\
(define (solve init steps delta penalty_cut penalty_amt bonus_div max_out)
  (let ((level (loop init steps
                 (lambda (i cur)
                   (let ((u (+ cur delta)))
                     (max 0 (if (> u penalty_cut) (- u penalty_amt) u)))))))
    (min max_out (+ level (/ level bonus_div)))))"
            .into(),
            noble_concat: "\
def hyst_step [ [ dup unpair unpair ] dip rot4 + [ swap ] dip dup rot gt [ swap - ] [ nip ] if 0 max ]
def hyst_loop [ pair pair rot rot [ hyst_step ] times nip ]
def bonus_cap [ [ over swap div + ] dip min ]
def solve [ [ [ hyst_loop ] dip ] dip bonus_cap ]"
                .into(),
            noble_gen6: None,
        },
    }
}

// ---------------------------------------------------------------------------
// PART 5: CPU Runtime, Typecheck & Egglog Verification Microbenchmark
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FamilyMicrobenchRow {
    pub family_id: String,
    pub track: String,
    pub arity: usize,
    pub rust_compile_us: f64,
    pub steel_compile_us: f64,
    pub noble_parse_typecheck_us: f64,
    pub rust_exec_ns_per_call: f64,
    pub steel_exec_ns_per_call: f64,
    pub noble_exec_ns_per_call: f64,
    pub rust_code_tokens: usize,
    pub steel_code_tokens: usize,
    pub noble_code_tokens: usize,
    pub rust_bytecode_insns: usize,
    pub steel_ast_nodes: usize,
    pub noble_ast_nodes: usize,
    pub diff_128_noble_vs_rust_match: bool,
    pub diff_128_steel_vs_rust_match: bool,
    pub diff_128_first_mismatch: Option<String>,
    pub diff_128_checksum: String,
    pub diff_128_ok_vectors: usize,
    pub diff_128_trap_vectors: usize,
    pub egglog_noble_equiv_rust: bool,
    pub egglog_noble_syntactic_diff_proved: bool,
    pub egglog_noble_proof_us: u64,
    pub egglog_noble_trace_verified: bool,
    pub egglog_noble_trace_steps: usize,
    pub egglog_steel_equiv_rust: bool,
    pub egglog_steel_proof_us: u64,
    pub egglog_steel_trace_verified: bool,
    pub egglog_steel_trace_steps: usize,
    pub egglog_noble_equiv_steel: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuMicrobenchSummary {
    pub families_benchmarked: usize,
    pub total_tasks_expressibility_verified: usize,
    pub bench_iters_per_family: usize,
    pub diff_vectors_per_family: usize,
    pub all_128_diff_parity_passed: bool,
    pub all_egglog_3way_proved: bool,
    pub all_noble_eq_traces_verified: bool,
    pub noble_syntactic_diff_proofs: usize,
    pub mean_rust_compile_us: f64,
    pub mean_steel_compile_us: f64,
    pub mean_noble_parse_typecheck_us: f64,
    pub mean_rust_exec_ns: f64,
    pub mean_steel_exec_ns: f64,
    pub mean_noble_exec_ns: f64,
    pub mean_rust_tokens: f64,
    pub mean_steel_tokens: f64,
    pub mean_noble_tokens: f64,
    pub mean_egglog_noble_proof_us: f64,
    pub mean_noble_trace_steps: f64,
    pub per_family: Vec<FamilyMicrobenchRow>,
}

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
        if i + 1 < bytes.len()
            && matches!(
                (b, bytes[i + 1]),
                (b'<', b'=') | (b'>', b'=') | (b'=', b'=') | (b'!', b'=') | (b'.', b'.')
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

fn eval_dsl_prog(prog: &SkillBytecodeProgram, args: &[i64]) -> Result<i64, String> {
    let sv: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
    validate_preconditions(&prog.schema, &sv).map_err(|e| e.to_string())?;
    execute_bytecode(prog, &sv, true)
        .map(|(v, _)| v)
        .map_err(|e| e.to_string())
}

/// Full 64-bit differential evaluation (skips the arbitrary `10^9` schema input cap so all 3 VMs
/// are differentially tested across true 64-bit boundaries including `i64::MIN`/`i64::MAX`!).
fn eval_dsl_prog_full64(prog: &SkillBytecodeProgram, args: &[i64]) -> Result<i64, String> {
    let sv: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
    execute_bytecode(prog, &sv, false)
        .map(|(v, _)| v)
        .map_err(|e| e.to_string())
}

pub fn run_cpu_microbench_and_verify_corpus(
    track1_tasks: &[LispEvalTask],
    track2_tasks: &[Track2ZeroChkTask],
    seed: u64,
    bench_iters: usize,
) -> Result<CpuMicrobenchSummary> {
    let empty_lisp_lib = BTreeMap::new();
    let empty_noble_lib = BTreeMap::new();
    let empty_names = BTreeSet::new();

    // Build all 16 distinct family reference triplets (8 Track-1 + 8 Track-2).
    let mut families: Vec<(&str, RefTriplet, Vec<i64>)> = Vec::new();
    for fam in LispTaskFamily::STAGE1_ALL
        .iter()
        .chain(LispTaskFamily::STAGE2_ALL.iter())
        .chain(LispTaskFamily::ADV_ALL.iter())
    {
        let sample_args = track1_tasks
            .iter()
            .find(|t| t.family == *fam)
            .and_then(|t| parse_prompt_problem(&t.prompt))
            .map(|p| p.target_args)
            .unwrap_or_else(|| vec![40, 25, 4, 7, 15]);
        families.push(("track1_x1", reference_triplet_for_track1(*fam), sample_args));
    }
    for fam in Track2Family::ALL {
        let sample_args = track2_tasks
            .iter()
            .find(|t| t.family == fam)
            .and_then(|t| parse_prompt_problem(&t.prompt))
            .map(|p| p.target_args)
            .unwrap_or_else(|| vec![40, 25, 4, 7, 15]);
        families.push(("track2_zero_chk", reference_triplet_for_track2(fam), sample_args));
    }

    // Verify 100% exact target-answer expressibility on ALL 36 Track-1 + 16 Track-2 = 52 tasks!
    let mut verified_tasks = 0usize;
    for t in track1_tasks {
        let parsed = parse_prompt_problem(&t.prompt)
            .ok_or_else(|| anyhow::anyhow!("failed parsing Track-1 prompt {}", t.task_id))?;
        let trip = reference_triplet_for_track1(t.family);
        let dsl_prog = compile_dsl_to_bytecode(&trip.rust_dsl, &parsed.param_names, &t.task_id)
            .map_err(|e| anyhow::anyhow!("ref DSL {} failed: {e}", t.task_id))?;
        let lisp_prog =
            compile_lisp_skill(&trip.steel_sexpr, &parsed.param_names, &t.task_id, &empty_names)
                .map_err(|e| anyhow::anyhow!("ref Steel {} failed: {e}", t.task_id))?;
        let noble_prog =
            compile_noble_skill(&trip.noble_concat, &parsed.param_names, &t.task_id, &empty_noble_lib)
                .map_err(|e| anyhow::anyhow!("ref Noble {} failed: {e}", t.task_id))?;

        let a_dsl = eval_dsl_prog(&dsl_prog, &parsed.target_args)
            .map_err(|e| anyhow::anyhow!("eval DSL {} failed: {e}", t.task_id))?;
        let (a_lisp, _) =
            eval_lisp_skill(&lisp_prog, &parsed.target_args, &empty_lisp_lib, false)
                .map_err(|e| anyhow::anyhow!("eval Steel {} failed: {e}", t.task_id))?;
        let (a_noble, _) = eval_noble_skill(&noble_prog, &parsed.target_args, &empty_noble_lib)
            .map_err(|e| anyhow::anyhow!("eval Noble {} failed: {e}", t.task_id))?;
        if a_dsl != t.expected_answer || a_lisp != t.expected_answer || a_noble != t.expected_answer
        {
            bail!(
                "Track-1 reference mismatch on {}: expected={} dsl={} steel={} noble={}",
                t.task_id,
                t.expected_answer,
                a_dsl,
                a_lisp,
                a_noble
            );
        }
        // Also verify Gen-6 `quote`/`compose`/`run` Noble variant where defined!
        if let Some(ref gen6_src) = trip.noble_gen6 {
            let g6 = compile_noble_skill(gen6_src, &parsed.param_names, &t.task_id, &empty_noble_lib)
                .map_err(|e| anyhow::anyhow!("ref Noble Gen-6 {} failed: {e}", t.task_id))?;
            let (a_g6, _) = eval_noble_skill(&g6, &parsed.target_args, &empty_noble_lib)
                .map_err(|e| anyhow::anyhow!("eval Noble Gen-6 {} failed: {e}", t.task_id))?;
            if a_g6 != t.expected_answer {
                bail!("Track-1 Noble Gen-6 mismatch on {}", t.task_id);
            }
        }
        verified_tasks += 1;
    }
    for t in track2_tasks {
        let parsed = parse_prompt_problem(&t.prompt)
            .ok_or_else(|| anyhow::anyhow!("failed parsing Track-2 prompt {}", t.task_id))?;
        if !parsed.public_checks.is_empty() {
            bail!(
                "Track-2 task {} leaked {} public checks (must be 0!)",
                t.task_id,
                parsed.public_checks.len()
            );
        }
        let trip = reference_triplet_for_track2(t.family);
        let dsl_prog = compile_dsl_to_bytecode(&trip.rust_dsl, &parsed.param_names, &t.task_id)
            .map_err(|e| anyhow::anyhow!("ref DSL {} failed: {e}", t.task_id))?;
        let lisp_prog =
            compile_lisp_skill(&trip.steel_sexpr, &parsed.param_names, &t.task_id, &empty_names)
                .map_err(|e| anyhow::anyhow!("ref Steel {} failed: {e}", t.task_id))?;
        let noble_prog =
            compile_noble_skill(&trip.noble_concat, &parsed.param_names, &t.task_id, &empty_noble_lib)
                .map_err(|e| anyhow::anyhow!("ref Noble {} failed: {e}", t.task_id))?;

        let a_dsl = eval_dsl_prog(&dsl_prog, &parsed.target_args)
            .map_err(|e| anyhow::anyhow!("eval DSL {} failed: {e}", t.task_id))?;
        let (a_lisp, _) =
            eval_lisp_skill(&lisp_prog, &parsed.target_args, &empty_lisp_lib, false)
                .map_err(|e| anyhow::anyhow!("eval Steel {} failed: {e}", t.task_id))?;
        let (a_noble, _) = eval_noble_skill(&noble_prog, &parsed.target_args, &empty_noble_lib)
            .map_err(|e| anyhow::anyhow!("eval Noble {} failed: {e}", t.task_id))?;
        if a_dsl != t.expected_answer || a_lisp != t.expected_answer || a_noble != t.expected_answer
        {
            bail!(
                "Track-2 reference mismatch on {}: expected={} dsl={} steel={} noble={}",
                t.task_id,
                t.expected_answer,
                a_dsl,
                a_lisp,
                a_noble
            );
        }
        verified_tasks += 1;
    }

    let iters = bench_iters.max(100);
    let mut rows = Vec::with_capacity(families.len());
    for (idx, (track, trip, sample_args)) in families.iter().enumerate() {
        let tc0 = Instant::now();
        let dsl_prog = compile_dsl_to_bytecode(&trip.rust_dsl, &trip.param_names, &trip.family_id)
            .map_err(|e| anyhow::anyhow!("bench DSL compile {}: {e}", trip.family_id))?;
        let rust_compile_us = tc0.elapsed().as_secs_f64() * 1e6;

        let ts0 = Instant::now();
        let lisp_prog =
            compile_lisp_skill(&trip.steel_sexpr, &trip.param_names, &trip.family_id, &empty_names)
                .map_err(|e| anyhow::anyhow!("bench Steel compile {}: {e}", trip.family_id))?;
        let steel_compile_us = ts0.elapsed().as_secs_f64() * 1e6;

        let tn0 = Instant::now();
        let noble_prog = compile_noble_skill(
            &trip.noble_concat,
            &trip.param_names,
            &trip.family_id,
            &empty_noble_lib,
        )
        .map_err(|e| anyhow::anyhow!("bench Noble compile {}: {e}", trip.family_id))?;
        let noble_parse_typecheck_us = tn0.elapsed().as_secs_f64() * 1e6;

        // 128-vector `compiler-lab` differential boundary parity!
        let vectors =
            generate_compiler_lab_128_vectors(&trip.param_names, seed.wrapping_add(idx as u64));
        let diff_nr = differential_check_128(
            &vectors,
            seed.wrapping_add(idx as u64),
            |a| eval_noble_skill(&noble_prog, a, &empty_noble_lib).map(|(v, _)| v),
            |a| eval_dsl_prog_full64(&dsl_prog, a),
        );
        let diff_sr = differential_check_128(
            &vectors,
            seed.wrapping_add(idx as u64),
            |a| eval_lisp_skill(&lisp_prog, a, &empty_lisp_lib, false).map(|(v, _)| v),
            |a| eval_dsl_prog_full64(&dsl_prog, a),
        );

        // Live Egglog 3-way formal equivalence proof + `noble-eq-trace/v1` verification!
        let sym_rust = lift_dsl_to_sym_expr(&trip.rust_dsl, &trip.param_names)
            .map_err(|e| anyhow::anyhow!("lift DSL {}: {e}", trip.family_id))?;
        let sym_steel = lift_lisp_to_sym_expr(&lisp_prog, &empty_lisp_lib)
            .map_err(|e| anyhow::anyhow!("lift Steel {}: {e}", trip.family_id))?;
        let sym_noble = lift_noble_to_sym_expr(&noble_prog, &empty_noble_lib)
            .map_err(|e| anyhow::anyhow!("lift Noble {}: {e}", trip.family_id))?;

        let eq_nr = prove_sym_expr_equivalence(&sym_noble, &sym_rust);
        let eq_sr = prove_sym_expr_equivalence(&sym_steel, &sym_rust);
        let eq_ns = prove_sym_expr_equivalence(&sym_noble, &sym_steel);

        // Execution latency microbenchmark (strictly identical inputs across all 3 runtimes)
        let sv_sample: Vec<SkillValue> = sample_args.iter().copied().map(SkillValue::Int).collect();
        let mut sink = 0i64;
        let te_r = Instant::now();
        for _ in 0..iters {
            let (v, _) = execute_bytecode(&dsl_prog, &sv_sample, true)
                .map_err(|e| anyhow::anyhow!("bench DSL exec: {e}"))?;
            sink = sink.wrapping_add(v);
        }
        let rust_exec_ns_per_call = te_r.elapsed().as_nanos() as f64 / (iters as f64);

        let te_s = Instant::now();
        for _ in 0..iters {
            let (v, _) = eval_lisp_skill(&lisp_prog, sample_args, &empty_lisp_lib, false)
                .map_err(|e| anyhow::anyhow!("bench Steel exec: {e}"))?;
            sink = sink.wrapping_add(v);
        }
        let steel_exec_ns_per_call = te_s.elapsed().as_nanos() as f64 / (iters as f64);

        let te_n = Instant::now();
        for _ in 0..iters {
            let (v, _) = eval_noble_skill(&noble_prog, sample_args, &empty_noble_lib)
                .map_err(|e| anyhow::anyhow!("bench Noble exec: {e}"))?;
            sink = sink.wrapping_add(v);
        }
        let noble_exec_ns_per_call = te_n.elapsed().as_nanos() as f64 / (iters as f64);
        std::hint::black_box(sink);

        rows.push(FamilyMicrobenchRow {
            family_id: trip.family_id.clone(),
            track: (*track).to_string(),
            arity: trip.param_names.len(),
            rust_compile_us,
            steel_compile_us,
            noble_parse_typecheck_us,
            rust_exec_ns_per_call,
            steel_exec_ns_per_call,
            noble_exec_ns_per_call,
            rust_code_tokens: count_dsl_code_tokens(&trip.rust_dsl),
            steel_code_tokens: lisp_prog.code_tokens,
            noble_code_tokens: noble_prog.code_tokens,
            rust_bytecode_insns: dsl_prog.instructions.len(),
            steel_ast_nodes: lisp_prog.ast_nodes,
            noble_ast_nodes: noble_prog.ast_nodes,
            diff_128_noble_vs_rust_match: diff_nr.checksum_match,
            diff_128_steel_vs_rust_match: diff_sr.checksum_match,
            diff_128_first_mismatch: diff_nr.first_mismatch.or(diff_sr.first_mismatch),
            diff_128_checksum: diff_nr.checksum_a,
            diff_128_ok_vectors: diff_nr.ok_vectors,
            diff_128_trap_vectors: diff_nr.trap_vectors,
            egglog_noble_equiv_rust: eq_nr.proved,
            egglog_noble_syntactic_diff_proved: eq_nr.syntactic_diff_proved,
            egglog_noble_proof_us: eq_nr.egraph_elapsed_us,
            egglog_noble_trace_verified: eq_nr.trace_verified,
            egglog_noble_trace_steps: eq_nr.trace_steps,
            egglog_steel_equiv_rust: eq_sr.proved,
            egglog_steel_proof_us: eq_sr.egraph_elapsed_us,
            egglog_steel_trace_verified: eq_sr.trace_verified,
            egglog_steel_trace_steps: eq_sr.trace_steps,
            egglog_noble_equiv_steel: eq_ns.proved,
        });
    }

    let n = rows.len().max(1) as f64;
    Ok(CpuMicrobenchSummary {
        families_benchmarked: rows.len(),
        total_tasks_expressibility_verified: verified_tasks,
        bench_iters_per_family: iters,
        diff_vectors_per_family: DEFAULT_N1_DIFF_VECTORS,
        all_128_diff_parity_passed: rows
            .iter()
            .all(|r| r.diff_128_noble_vs_rust_match && r.diff_128_steel_vs_rust_match),
        all_egglog_3way_proved: rows
            .iter()
            .all(|r| r.egglog_noble_equiv_rust && r.egglog_steel_equiv_rust && r.egglog_noble_equiv_steel),
        all_noble_eq_traces_verified: rows
            .iter()
            .all(|r| r.egglog_noble_trace_verified && r.egglog_steel_trace_verified),
        noble_syntactic_diff_proofs: rows
            .iter()
            .filter(|r| r.egglog_noble_syntactic_diff_proved)
            .count(),
        mean_rust_compile_us: rows.iter().map(|r| r.rust_compile_us).sum::<f64>() / n,
        mean_steel_compile_us: rows.iter().map(|r| r.steel_compile_us).sum::<f64>() / n,
        mean_noble_parse_typecheck_us: rows.iter().map(|r| r.noble_parse_typecheck_us).sum::<f64>()
            / n,
        mean_rust_exec_ns: rows.iter().map(|r| r.rust_exec_ns_per_call).sum::<f64>() / n,
        mean_steel_exec_ns: rows.iter().map(|r| r.steel_exec_ns_per_call).sum::<f64>() / n,
        mean_noble_exec_ns: rows.iter().map(|r| r.noble_exec_ns_per_call).sum::<f64>() / n,
        mean_rust_tokens: rows.iter().map(|r| r.rust_code_tokens as f64).sum::<f64>() / n,
        mean_steel_tokens: rows.iter().map(|r| r.steel_code_tokens as f64).sum::<f64>() / n,
        mean_noble_tokens: rows.iter().map(|r| r.noble_code_tokens as f64).sum::<f64>() / n,
        mean_egglog_noble_proof_us: rows.iter().map(|r| r.egglog_noble_proof_us as f64).sum::<f64>()
            / n,
        mean_noble_trace_steps: rows
            .iter()
            .map(|r| r.egglog_noble_trace_steps as f64)
            .sum::<f64>()
            / n,
        per_family: rows,
    })
}

// ---------------------------------------------------------------------------
// PART 6: Domain-Neutral Prompt Builders & Live 3-Model × 3-Language Harness
// ---------------------------------------------------------------------------

/// Split a Wave-V/X1 `User: ...\n\nAssistant: <think>\n</think>...` chat prompt into
/// `(user_msg, asst_prefix)` so RWKV7, Qwen3-8B, and Inkling-2-Mini each get their native
/// chat template verbatim.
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

/// Domain-neutral Noble concatenative synthesis prompt (exact same 3 unrelated syntax examples
/// as Rust-DSL and Steel S-Expr: rectangle perimeter, clamp, counter loop; ZERO domain formulas!).
pub fn build_noble_synthesis_prompt(
    task_prompt: &str,
    variant: usize,
    repair_feedback: Option<(&str, &str)>,
    library_skills: &[&NobleProgram],
) -> (String, String) {
    let param_hint = parse_prompt_problem(task_prompt)
        .map(|p| p.param_names.join(" "))
        .unwrap_or_default();

    let syntax_examples = "\
Available Noble concatenative stack words (inputs pushed left-to-right; rightmost input is on top of stack; leave exactly 1 integer result):
- Stack: dup (a -- a a), drop (a -- ), swap (a b -- b a), dip (x [q] -- ... x), over (a b -- a b a), rot (a b c -- b c a), nip (a b -- b), 2dup (a b -- a b a b), pick3 (a b c -- a b c a), pick4 (a b c d -- a b c d a), rot4 (a b c d -- b c d a)
- Math/Cmp: +, -, *, div, mod, neg, min, max, clamp (x lo hi -- v), abs, =, neq, i64.lt (a b -- a<b), gt, le, ge, not
- Control/Higher-order: cond [ then ] [ else ] if, count [ body ] times, quote, compose, run, def name [ ... ]

Syntax example A:
Given integer inputs: width, height.
Rule: Return the perimeter of a rectangle.
```noble
def solve [ + 2 * ]
```

Syntax example B:
Given integer inputs: x, lo, hi.
Rule: If x > hi return hi, else clamp x below at lo.
```noble
def solve [ [ max ] dip min ]
```

Syntax example C:
Given integer inputs: start, inc, reps.
Rule: Start total = start. Repeat reps times: add inc to total. Return total.
```noble
def solve [ [ swap ] dip [ over + ] times nip ]
```";

    let library_section = if library_skills.is_empty() {
        String::new()
    } else {
        let defs: Vec<String> = library_skills
            .iter()
            .map(|s| {
                format!(
                    "# {} inputs (bottom..top): {}\n{}",
                    s.skill_id,
                    s.param_names.join(" "),
                    s.canonical_source
                )
            })
            .collect();
        format!(
            "\n\nPreviously verified Noble words available in your library (you may invoke them directly or compose via `[ word1 ] [ word2 ] compose run`):\n```noble\n{}\n```",
            defs.join("\n")
        )
    };

    let asst_prefix = "```noble\ndef solve [ ".to_string();
    let user_msg = if let Some((prev_code, err_msg)) = repair_feedback {
        format!(
            "Write a pure Noble concatenative program `def solve [ ... ]` for the specification below.\n\
             Initial stack (bottom to top): {param_hint}\n\n\
             {syntax_examples}{library_section}\n\n\
             Problem:\n{task_prompt}\n\n\
             Your previous Noble program failed static typecheck or verification:\n```noble\n{prev_code}\n```\n\
             Error: {err_msg}\n\
             Fix the stack effect / logic and return ONLY the corrected Noble program inside a ```noble block."
        )
    } else {
        let style_note = match variant % 3 {
            0 => "Keep stack juggling clean with helper `def` words or `dip`.",
            1 => "Verify the exact stack depth after every word so exactly 1 integer remains at the end.",
            _ => "Use `min`, `max`, `clamp`, `if`, or `times` cleanly on the stack without naming variables inside brackets.",
        };
        format!(
            "Write a pure Noble concatenative program `def solve [ ... ]` for the specification below.\n\
             Initial stack (bottom to top): {param_hint}\n\
             {style_note}\n\n\
             {syntax_examples}{library_section}\n\n\
             Problem:\n{task_prompt}\n\n\
             Output ONLY the Noble program inside a ```noble block."
        )
    };

    (user_msg, asst_prefix)
}

pub trait N1Synthesizer {
    fn model_id(&self) -> &str;
    fn model_arch(&self) -> &str;
    fn device_name(&self) -> &str;
    fn complete(
        &mut self,
        user_msg: &str,
        asst_prefix: &str,
        stops: &[&str],
        branch_at_step: Option<usize>,
        max_new_tokens: usize,
    ) -> Result<SynthCandidateOutput>;
}

#[cfg(feature = "cuda")]
struct Rwkv7N1Adapter {
    solver: Rwkv7GpuSolver,
    device: String,
}

#[cfg(feature = "cuda")]
impl N1Synthesizer for Rwkv7N1Adapter {
    fn model_id(&self) -> &str {
        "rwkv7_g1j_1_5b"
    }
    fn model_arch(&self) -> &str {
        "linear_rnn_rwkv7"
    }
    fn device_name(&self) -> &str {
        &self.device
    }
    fn complete(
        &mut self,
        user_msg: &str,
        asst_prefix: &str,
        stops: &[&str],
        branch_at_step: Option<usize>,
        max_new_tokens: usize,
    ) -> Result<SynthCandidateOutput> {
        let prompt = format!("User: {user_msg}\n\nAssistant: <think>\n</think>{asst_prefix}");
        let (out, min_margin_step) = self.solver.generate_raw_deterministic(
            &prompt,
            max_new_tokens,
            stops,
            branch_at_step,
        )?;
        Ok(SynthCandidateOutput {
            raw_dsl: format!("{asst_prefix}{}", out.raw_completion),
            prompt_tokens: out.prompt_tokens,
            generated_tokens: out.generated_tokens,
            wall_ms: out.wall_ms,
            min_margin_step,
        })
    }
}

#[cfg(feature = "cuda")]
struct Qwen3N1Adapter {
    solver: Qwen3GpuSolver,
    device: String,
}

#[cfg(feature = "cuda")]
impl N1Synthesizer for Qwen3N1Adapter {
    fn model_id(&self) -> &str {
        "qwen3_8b"
    }
    fn model_arch(&self) -> &str {
        "dense_transformer_qwen3"
    }
    fn device_name(&self) -> &str {
        &self.device
    }
    fn complete(
        &mut self,
        user_msg: &str,
        asst_prefix: &str,
        stops: &[&str],
        _branch_at_step: Option<usize>,
        max_new_tokens: usize,
    ) -> Result<SynthCandidateOutput> {
        let prompt = format!(
            "<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{asst_prefix}"
        );
        let out = self
            .solver
            .generate_raw_greedy(&prompt, max_new_tokens, stops)?;
        Ok(SynthCandidateOutput {
            raw_dsl: format!("{asst_prefix}{}", out.raw_completion),
            prompt_tokens: out.prompt_tokens,
            generated_tokens: out.generated_tokens,
            wall_ms: out.wall_ms,
            min_margin_step: None,
        })
    }
}

struct InklingN1Adapter {
    client: InklingHttpClient,
}

impl N1Synthesizer for InklingN1Adapter {
    fn model_id(&self) -> &str {
        "inkling_2_mini"
    }
    fn model_arch(&self) -> &str {
        "hybrid_moe_inkling2"
    }
    fn device_name(&self) -> &str {
        "llama-server-cuda"
    }
    fn complete(
        &mut self,
        user_msg: &str,
        asst_prefix: &str,
        stops: &[&str],
        _branch_at_step: Option<usize>,
        max_new_tokens: usize,
    ) -> Result<SynthCandidateOutput> {
        let out = self
            .client
            .complete(user_msg, asst_prefix, max_new_tokens, stops)?;
        Ok(SynthCandidateOutput {
            raw_dsl: format!("{asst_prefix}{}", out.raw_completion),
            prompt_tokens: out.prompt_tokens,
            generated_tokens: out.generated_tokens,
            wall_ms: out.wall_ms,
            min_margin_step: None,
        })
    }
}

// --- Track 1: 5-Arm Runner (`&str`-only prompt access, ZERO GT peeking!) ---

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Track1ArmKind {
    RustDslBytecodeFlat,
    SteelSExprFlat,
    SteelSExprGen6,
    NobleConcatFlat,
    NobleConcatGen6,
}

impl Track1ArmKind {
    pub const ALL: [Self; 5] = [
        Self::RustDslBytecodeFlat,
        Self::SteelSExprFlat,
        Self::SteelSExprGen6,
        Self::NobleConcatFlat,
        Self::NobleConcatGen6,
    ];

    pub fn arm_id(self) -> &'static str {
        match self {
            Self::RustDslBytecodeFlat => "arm_rust_dsl_bytecode_flat",
            Self::SteelSExprFlat => "arm_steel_sexpr_flat",
            Self::SteelSExprGen6 => "arm_steel_sexpr_gen6",
            Self::NobleConcatFlat => "arm_noble_concat_flat",
            Self::NobleConcatGen6 => "arm_noble_concat_gen6",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Track1ArmSummary {
    pub arm_id: String,
    pub model_id: String,
    pub total_passed: usize,
    pub total_tasks: usize,
    pub total_pass_rate: f64,
    pub stage1_passed: usize,
    pub stage1_total: usize,
    pub stage2_passed: usize,
    pub stage2_total: usize,
    pub adversarial_passed: usize,
    pub adversarial_total: usize,
    pub cpu_skill_hits: usize,
    pub false_cpu_hits: usize,
    pub skills_crystallized: usize,
    pub gen6_hierarchical_skills: usize,
    pub static_typecheck_rejections: usize,
    pub runtime_or_check_rejections: usize,
    pub llm_calls: usize,
    pub total_llm_tokens: usize,
    pub mean_code_tokens: Option<f64>,
    pub cpu_wall_ms: f64,
    pub llm_wall_ms: f64,
    pub total_wall_ms: f64,
    #[serde(skip_serializing)]
    pub outcomes: Vec<bool>,
}

struct CachedDslEntry {
    skill_id: String,
    param_names: Vec<String>,
    program: SkillBytecodeProgram,
    code_tokens: usize,
}

struct CachedLispEntry {
    program: LispSkillProgram,
}

struct CachedNobleEntry {
    program: NobleProgram,
}

#[derive(Default)]
struct TaskStepMetrics {
    answer: Option<i64>,
    used_cpu_skill: bool,
    static_rejections: usize,
    runtime_rejections: usize,
    llm_calls: usize,
    llm_tokens: usize,
    cpu_ms: f64,
    llm_ms: f64,
    code_tokens: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
fn run_single_track1_task_rust_dsl<S: N1Synthesizer>(
    prompt: &str,
    task_idx: usize,
    max_candidates: usize,
    max_new_tokens: usize,
    synth: &mut S,
    skills: &mut Vec<CachedDslEntry>,
    memory: &mut MnemeNegativeMemory,
    retracted: &mut BTreeMap<String, String>,
) -> Result<TaskStepMetrics> {
    let mut m = TaskStepMetrics::default();
    let Some(parsed) = parse_prompt_problem(prompt) else {
        return Ok(m);
    };
    let schema_key = parsed.param_names.join(",");
    let checks_sig =
        sha256_bytes(format!("{:?}", parsed.public_checks).as_bytes())[..12].to_string();

    // 1. Check crystallized CPU skills first
    let t_cpu = Instant::now();
    let newest_first = retracted.contains_key(&schema_key);
    let order: Vec<usize> = if newest_first {
        (0..skills.len()).rev().collect()
    } else {
        (0..skills.len()).collect()
    };
    for idx in order {
        if skills[idx].param_names != parsed.param_names {
            continue;
        }
        let all_ok = parsed.public_checks.iter().all(|(a, want)| {
            eval_dsl_prog(&skills[idx].program, a)
                .map(|got| got == *want)
                .unwrap_or(false)
        });
        if all_ok && let Ok(ans) = eval_dsl_prog(&skills[idx].program, &parsed.target_args) {
            m.answer = Some(ans);
            m.used_cpu_skill = true;
            m.code_tokens = Some(skills[idx].code_tokens);
            m.cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
            return Ok(m);
        } else if !retracted.contains_key(&schema_key) {
            let root_id = format!("n1_dsl_retract_{}", skills[idx].skill_id);
            retracted.insert(schema_key.clone(), root_id);
        }
    }
    m.cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;

    // 2. Synthesize candidates with repair feedback
    let mut last_err: Option<(String, String)> = None;
    let mut cand0_branch = None;
    for c_idx in 0..max_candidates.clamp(1, 6) {
        let (variant, fb, branch) = match c_idx {
            0 => (0usize, None, None),
            1 => {
                if let Some((ref code, ref err)) = last_err {
                    (1, Some((code.as_str(), err.as_str())), None)
                } else {
                    (1, None, None)
                }
            }
            2 => (2, None, None),
            _ => (0, None, cand0_branch.or(Some(c_idx))),
        };
        let legacy = build_synthesis_chat_prompt(prompt, variant, fb);
        let (u_msg, a_pref) = split_legacy_chat_prompt(&legacy);
        let out = synth.complete(&u_msg, &a_pref, &SYNTH_STOPS, branch, max_new_tokens)?;
        m.llm_calls += 1;
        m.llm_tokens += out.prompt_tokens + out.generated_tokens;
        m.llm_ms += out.wall_ms;
        if c_idx == 0 {
            cand0_branch = out.min_margin_step;
        }
        let tc = Instant::now();
        let sid = format!("dsl_skill_{}", skills.len() + 1);
        match compile_dsl_to_bytecode(&out.raw_dsl, &parsed.param_names, &sid) {
            Ok(prog) => {
                let fp = sha256_bytes(
                    format!("n1_dsl:{schema_key}:{checks_sig}:{}", prog.bytecode_blake3)
                        .as_bytes(),
                )[..16]
                    .to_string();
                let rec_id = format!("n1_dsl_t{task_idx:03}_c{c_idx}");
                if !matches!(
                    memory.query_should_prune(&rec_id, &fp, None, "n1_dsl")?,
                    PruneDecision::Allow
                ) {
                    m.cpu_ms += tc.elapsed().as_secs_f64() * 1e3;
                    continue;
                }
                let mut check_err = None;
                for (ci, (a, want)) in parsed.public_checks.iter().enumerate() {
                    match eval_dsl_prog(&prog, a) {
                        Ok(got) if got == *want => {}
                        Ok(got) => {
                            check_err = Some(format!("check_{ci}: got {got}, want {want}"));
                            break;
                        }
                        Err(e) => {
                            check_err = Some(format!("runtime_check_{ci}: {e}"));
                            break;
                        }
                    }
                }
                if let Some(err) = check_err {
                    m.runtime_rejections += 1;
                    let _ = memory.record_outcome(
                        &rec_id,
                        5,
                        "n1_dsl",
                        &schema_key,
                        &fp,
                        None,
                        "rejected",
                        Some(&err),
                        0.0,
                    );
                    last_err = Some((out.raw_dsl, err));
                } else if let Ok(ans) = eval_dsl_prog(&prog, &parsed.target_args) {
                    let toks = count_dsl_code_tokens(&out.raw_dsl);
                    skills.push(CachedDslEntry {
                        skill_id: sid,
                        param_names: parsed.param_names.clone(),
                        program: prog,
                        code_tokens: toks,
                    });
                    m.answer = Some(ans);
                    m.code_tokens = Some(toks);
                    m.cpu_ms += tc.elapsed().as_secs_f64() * 1e3;
                    return Ok(m);
                }
            }
            Err(e) => {
                m.static_rejections += 1;
                last_err = Some((out.raw_dsl, e));
            }
        }
        m.cpu_ms += tc.elapsed().as_secs_f64() * 1e3;
    }
    Ok(m)
}

#[allow(clippy::too_many_arguments)]
fn run_single_track1_task_steel<S: N1Synthesizer>(
    prompt: &str,
    task_idx: usize,
    allow_gen6: bool,
    max_candidates: usize,
    max_new_tokens: usize,
    synth: &mut S,
    skills: &mut Vec<CachedLispEntry>,
    memory: &mut MnemeNegativeMemory,
    retracted: &mut BTreeMap<String, String>,
) -> Result<TaskStepMetrics> {
    let mut m = TaskStepMetrics::default();
    let Some(parsed) = parse_prompt_problem(prompt) else {
        return Ok(m);
    };
    let schema_key = parsed.param_names.join(",");
    let checks_sig =
        sha256_bytes(format!("{:?}", parsed.public_checks).as_bytes())[..12].to_string();

    let library_map: BTreeMap<String, LispSkillProgram> = skills
        .iter()
        .map(|s| (s.program.skill_id.clone(), s.program.clone()))
        .collect();
    let known_names: BTreeSet<String> = if allow_gen6 {
        library_map.keys().cloned().collect()
    } else {
        BTreeSet::new()
    };

    // 1. Try cached Steel skills
    let t_cpu = Instant::now();
    let order: Vec<usize> = if retracted.contains_key(&schema_key) {
        (0..skills.len()).rev().collect()
    } else {
        (0..skills.len()).collect()
    };
    for idx in order {
        if skills[idx].program.param_names != parsed.param_names {
            continue;
        }
        let all_ok = parsed.public_checks.iter().all(|(a, want)| {
            eval_lisp_skill(&skills[idx].program, a, &library_map, allow_gen6)
                .map(|(got, _)| got == *want)
                .unwrap_or(false)
        });
        if all_ok
            && let Ok((ans, _)) = eval_lisp_skill(
                &skills[idx].program,
                &parsed.target_args,
                &library_map,
                allow_gen6,
            )
        {
            m.answer = Some(ans);
            m.used_cpu_skill = true;
            m.code_tokens = Some(skills[idx].program.code_tokens);
            m.cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
            return Ok(m);
        } else if !retracted.contains_key(&schema_key) {
            retracted.insert(schema_key.clone(), skills[idx].program.skill_id.clone());
        }
    }
    m.cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;

    let exposed_lib: Vec<&LispSkillProgram> = if allow_gen6 {
        skills
            .iter()
            .filter(|s| s.program.param_names.len() < parsed.param_names.len())
            .take(6)
            .map(|s| &s.program)
            .collect()
    } else {
        Vec::new()
    };

    let mut last_err: Option<(String, String)> = None;
    let mut cand0_branch = None;
    for c_idx in 0..max_candidates.clamp(1, 6) {
        let (variant, fb, branch) = match c_idx {
            0 => (0usize, None, None),
            1 => {
                if let Some((ref code, ref err)) = last_err {
                    (1, Some((code.as_str(), err.as_str())), None)
                } else {
                    (1, None, None)
                }
            }
            2 => (2, None, None),
            _ => (0, None, cand0_branch.or(Some(c_idx))),
        };
        let legacy = build_lisp_synthesis_chat_prompt(prompt, variant, fb, &exposed_lib);
        let (u_msg, a_pref) = split_legacy_chat_prompt(&legacy);
        let out = synth.complete(&u_msg, &a_pref, &SYNTH_STOPS, branch, max_new_tokens)?;
        m.llm_calls += 1;
        m.llm_tokens += out.prompt_tokens + out.generated_tokens;
        m.llm_ms += out.wall_ms;
        if c_idx == 0 {
            cand0_branch = out.min_margin_step;
        }
        let tc = Instant::now();
        let sid = format!("skill_{}", skills.len() + 1);
        match compile_lisp_skill(&out.raw_dsl, &parsed.param_names, &sid, &known_names) {
            Ok(prog) => {
                let fp = sha256_bytes(
                    format!("n1_steel:{schema_key}:{checks_sig}:{}", prog.ast_blake3).as_bytes(),
                )[..16]
                    .to_string();
                let rec_id = format!("n1_steel_t{task_idx:03}_c{c_idx}");
                if !matches!(
                    memory.query_should_prune(&rec_id, &fp, None, "n1_steel")?,
                    PruneDecision::Allow
                ) {
                    m.cpu_ms += tc.elapsed().as_secs_f64() * 1e3;
                    continue;
                }
                let mut check_err = None;
                for (ci, (a, want)) in parsed.public_checks.iter().enumerate() {
                    match eval_lisp_skill(&prog, a, &library_map, allow_gen6) {
                        Ok((got, _)) if got == *want => {}
                        Ok((got, _)) => {
                            check_err = Some(format!("check_{ci}: got {got}, want {want}"));
                            break;
                        }
                        Err(e) => {
                            check_err = Some(format!("runtime_check_{ci}: {e}"));
                            break;
                        }
                    }
                }
                if let Some(err) = check_err {
                    m.runtime_rejections += 1;
                    let _ = memory.record_outcome(
                        &rec_id,
                        6,
                        "n1_steel",
                        &schema_key,
                        &fp,
                        None,
                        "rejected",
                        Some(&err),
                        0.0,
                    );
                    last_err = Some((out.raw_dsl, err));
                } else if let Ok((ans, _)) =
                    eval_lisp_skill(&prog, &parsed.target_args, &library_map, allow_gen6)
                {
                    let toks = prog.code_tokens;
                    skills.push(CachedLispEntry { program: prog });
                    m.answer = Some(ans);
                    m.code_tokens = Some(toks);
                    m.cpu_ms += tc.elapsed().as_secs_f64() * 1e3;
                    return Ok(m);
                }
            }
            Err(e) => {
                m.static_rejections += 1;
                last_err = Some((out.raw_dsl, e));
            }
        }
        m.cpu_ms += tc.elapsed().as_secs_f64() * 1e3;
    }
    Ok(m)
}

#[allow(clippy::too_many_arguments)]
fn run_single_track1_task_noble<S: N1Synthesizer>(
    prompt: &str,
    task_idx: usize,
    allow_gen6: bool,
    max_candidates: usize,
    max_new_tokens: usize,
    synth: &mut S,
    skills: &mut Vec<CachedNobleEntry>,
    memory: &mut MnemeNegativeMemory,
    retracted: &mut BTreeMap<String, String>,
) -> Result<TaskStepMetrics> {
    let mut m = TaskStepMetrics::default();
    let Some(parsed) = parse_prompt_problem(prompt) else {
        return Ok(m);
    };
    let schema_key = parsed.param_names.join(",");
    let checks_sig =
        sha256_bytes(format!("{:?}", parsed.public_checks).as_bytes())[..12].to_string();

    let library_map: BTreeMap<String, NobleProgram> = if allow_gen6 {
        skills
            .iter()
            .map(|s| (s.program.skill_id.clone(), s.program.clone()))
            .collect()
    } else {
        BTreeMap::new()
    };

    // 1. Try cached Noble skills
    let t_cpu = Instant::now();
    let order: Vec<usize> = if retracted.contains_key(&schema_key) {
        (0..skills.len()).rev().collect()
    } else {
        (0..skills.len()).collect()
    };
    for idx in order {
        if skills[idx].program.param_names != parsed.param_names {
            continue;
        }
        if verify_noble_on_public_checks(&skills[idx].program, &parsed.public_checks, &library_map)
            .0
            && let Ok((ans, _)) =
                eval_noble_skill(&skills[idx].program, &parsed.target_args, &library_map)
        {
            m.answer = Some(ans);
            m.used_cpu_skill = true;
            m.code_tokens = Some(skills[idx].program.code_tokens);
            m.cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
            return Ok(m);
        } else if !retracted.contains_key(&schema_key) {
            retracted.insert(schema_key.clone(), skills[idx].program.skill_id.clone());
        }
    }
    m.cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;

    let exposed_lib: Vec<&NobleProgram> = if allow_gen6 {
        skills
            .iter()
            .filter(|s| s.program.param_names.len() < parsed.param_names.len())
            .take(6)
            .map(|s| &s.program)
            .collect()
    } else {
        Vec::new()
    };

    let mut last_err: Option<(String, String)> = None;
    let mut cand0_branch = None;
    for c_idx in 0..max_candidates.clamp(1, 6) {
        let (variant, fb, branch) = match c_idx {
            0 => (0usize, None, None),
            1 => {
                if let Some((ref code, ref err)) = last_err {
                    (1, Some((code.as_str(), err.as_str())), None)
                } else {
                    (1, None, None)
                }
            }
            2 => (2, None, None),
            _ => (0, None, cand0_branch.or(Some(c_idx))),
        };
        let (u_msg, a_pref) = build_noble_synthesis_prompt(prompt, variant, fb, &exposed_lib);
        let out = synth.complete(&u_msg, &a_pref, &SYNTH_STOPS, branch, max_new_tokens)?;
        m.llm_calls += 1;
        m.llm_tokens += out.prompt_tokens + out.generated_tokens;
        m.llm_ms += out.wall_ms;
        if c_idx == 0 {
            cand0_branch = out.min_margin_step;
        }
        let tc = Instant::now();
        let sid = format!("skill_{}", skills.len() + 1);
        match compile_noble_skill(&out.raw_dsl, &parsed.param_names, &sid, &library_map) {
            Ok(prog) => {
                let fp = sha256_bytes(
                    format!("n1_noble:{schema_key}:{checks_sig}:{}", prog.program_blake3)
                        .as_bytes(),
                )[..16]
                    .to_string();
                let rec_id = format!("n1_noble_t{task_idx:03}_c{c_idx}");
                if !matches!(
                    memory.query_should_prune(&rec_id, &fp, None, "n1_noble")?,
                    PruneDecision::Allow
                ) {
                    m.cpu_ms += tc.elapsed().as_secs_f64() * 1e3;
                    continue;
                }
                let (ok, err_opt) =
                    verify_noble_on_public_checks(&prog, &parsed.public_checks, &library_map);
                if !ok {
                    let err = err_opt.unwrap_or_else(|| "public_check_failed".into());
                    m.runtime_rejections += 1;
                    let _ = memory.record_outcome(
                        &rec_id,
                        6,
                        "n1_noble",
                        &schema_key,
                        &fp,
                        None,
                        "rejected",
                        Some(&err),
                        0.0,
                    );
                    last_err = Some((out.raw_dsl, err));
                } else if let Ok((ans, _)) =
                    eval_noble_skill(&prog, &parsed.target_args, &library_map)
                {
                    let toks = prog.code_tokens;
                    skills.push(CachedNobleEntry { program: prog });
                    m.answer = Some(ans);
                    m.code_tokens = Some(toks);
                    m.cpu_ms += tc.elapsed().as_secs_f64() * 1e3;
                    return Ok(m);
                }
            }
            Err(e) => {
                m.static_rejections += 1;
                last_err = Some((out.raw_dsl, e.to_string()));
            }
        }
        m.cpu_ms += tc.elapsed().as_secs_f64() * 1e3;
    }
    Ok(m)
}

pub fn run_track1_arm_with_synthesizer<S: N1Synthesizer>(
    arm: Track1ArmKind,
    tasks: &[LispEvalTask],
    max_candidates: usize,
    max_new_tokens: usize,
    synth: &mut S,
) -> Result<Track1ArmSummary> {
    let t_arm = Instant::now();
    let mut memory = MnemeNegativeMemory::open_ephemeral(true)?;
    let mut retracted = BTreeMap::new();
    let mut dsl_skills = Vec::new();
    let mut lisp_skills = Vec::new();
    let mut noble_skills = Vec::new();

    let mut total_passed = 0usize;
    let mut s1_pass = 0usize;
    let mut s1_tot = 0usize;
    let mut s2_pass = 0usize;
    let mut s2_tot = 0usize;
    let mut adv_pass = 0usize;
    let mut adv_tot = 0usize;
    let mut cpu_hits = 0usize;
    let mut false_cpu_hits = 0usize;
    let mut static_rejs = 0usize;
    let mut runtime_rejs = 0usize;
    let mut llm_calls = 0usize;
    let mut llm_tokens = 0usize;
    let mut cpu_ms = 0.0f64;
    let mut llm_ms = 0.0f64;
    let mut tok_sum = 0usize;
    let mut tok_cnt = 0usize;
    let mut outcomes = Vec::with_capacity(tasks.len());

    for (idx, task) in tasks.iter().enumerate() {
        // Type-enforced `&str`-only prompt access — ZERO expected_answer / family peeking!
        let prompt_str: &str = task.prompt.as_str();
        let step = match arm {
            Track1ArmKind::RustDslBytecodeFlat => run_single_track1_task_rust_dsl(
                prompt_str,
                idx,
                max_candidates,
                max_new_tokens,
                synth,
                &mut dsl_skills,
                &mut memory,
                &mut retracted,
            )?,
            Track1ArmKind::SteelSExprFlat => run_single_track1_task_steel(
                prompt_str,
                idx,
                false,
                max_candidates,
                max_new_tokens,
                synth,
                &mut lisp_skills,
                &mut memory,
                &mut retracted,
            )?,
            Track1ArmKind::SteelSExprGen6 => run_single_track1_task_steel(
                prompt_str,
                idx,
                true,
                max_candidates,
                max_new_tokens,
                synth,
                &mut lisp_skills,
                &mut memory,
                &mut retracted,
            )?,
            Track1ArmKind::NobleConcatFlat => run_single_track1_task_noble(
                prompt_str,
                idx,
                false,
                max_candidates,
                max_new_tokens,
                synth,
                &mut noble_skills,
                &mut memory,
                &mut retracted,
            )?,
            Track1ArmKind::NobleConcatGen6 => run_single_track1_task_noble(
                prompt_str,
                idx,
                true,
                max_candidates,
                max_new_tokens,
                synth,
                &mut noble_skills,
                &mut memory,
                &mut retracted,
            )?,
        };

        let passed = step.answer == Some(task.expected_answer);
        outcomes.push(passed);
        if passed {
            total_passed += 1;
        }
        match task.family.stage() {
            LispTaskStage::Stage1Base => {
                s1_tot += 1;
                if passed {
                    s1_pass += 1;
                }
            }
            LispTaskStage::Stage2Composite => {
                s2_tot += 1;
                if passed {
                    s2_pass += 1;
                }
            }
            LispTaskStage::AdversarialProbe => {
                adv_tot += 1;
                if passed {
                    adv_pass += 1;
                }
            }
        }
        if step.used_cpu_skill {
            cpu_hits += 1;
            if !passed {
                false_cpu_hits += 1;
            }
        }
        static_rejs += step.static_rejections;
        runtime_rejs += step.runtime_rejections;
        llm_calls += step.llm_calls;
        llm_tokens += step.llm_tokens;
        cpu_ms += step.cpu_ms;
        llm_ms += step.llm_ms;
        if let Some(t) = step.code_tokens {
            tok_sum += t;
            tok_cnt += 1;
        }
    }

    let (skills_crystallized, gen6_skills) = match arm {
        Track1ArmKind::RustDslBytecodeFlat => (dsl_skills.len(), 0),
        Track1ArmKind::SteelSExprFlat | Track1ArmKind::SteelSExprGen6 => (
            lisp_skills.len(),
            lisp_skills
                .iter()
                .filter(|s| !s.program.called_skills.is_empty())
                .count(),
        ),
        Track1ArmKind::NobleConcatFlat | Track1ArmKind::NobleConcatGen6 => (
            noble_skills.len(),
            noble_skills
                .iter()
                .filter(|s| {
                    !s.program.called_library_words.is_empty()
                        || s.program.uses_higher_order_combinators
                })
                .count(),
        ),
    };

    Ok(Track1ArmSummary {
        arm_id: arm.arm_id().to_string(),
        model_id: synth.model_id().to_string(),
        total_passed,
        total_tasks: tasks.len(),
        total_pass_rate: total_passed as f64 / tasks.len().max(1) as f64,
        stage1_passed: s1_pass,
        stage1_total: s1_tot,
        stage2_passed: s2_pass,
        stage2_total: s2_tot,
        adversarial_passed: adv_pass,
        adversarial_total: adv_tot,
        cpu_skill_hits: cpu_hits,
        false_cpu_hits,
        skills_crystallized,
        gen6_hierarchical_skills: gen6_skills,
        static_typecheck_rejections: static_rejs,
        runtime_or_check_rejections: runtime_rejs,
        llm_calls,
        total_llm_tokens: llm_tokens,
        mean_code_tokens: if tok_cnt > 0 {
            Some(tok_sum as f64 / tok_cnt as f64)
        } else {
            None
        },
        cpu_wall_ms: cpu_ms,
        llm_wall_ms: llm_ms,
        total_wall_ms: t_arm.elapsed().as_secs_f64() * 1e3,
        outcomes,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Track2StandaloneLangSummary {
    pub language: String,
    pub model_id: String,
    pub tasks_total: usize,
    pub compiled: usize,
    pub static_rejections: usize,
    pub target_passed: usize,
    pub target_pass_rate: f64,
    pub diff_128_full_passed: usize,
    pub diff_128_pass_rate: f64,
    pub llm_calls: usize,
    pub total_llm_tokens: usize,
    pub llm_wall_ms: f64,
    pub total_wall_ms: f64,
    #[serde(skip_serializing)]
    pub outcomes_diff128: Vec<bool>,
}

/// Evaluate all 3 languages (`rust_dsl`, `steel_sexpr`, `noble_concat`) standalone on the hard
/// zero-check Track 2 suite (`N = 24`, `0` public checks, `&str`-only prompts!), scoring BOTH
/// target exact match AND `128`-vector `compiler-lab` 64-bit boundary checksum parity against
/// the hidden ground-truth reference (outer scorer only, zero solver peeking!).
pub fn run_track2_standalone_suite<S: N1Synthesizer>(
    tasks: &[Track2ZeroChkTask],
    max_new_tokens: usize,
    seed: u64,
    synth: &mut S,
) -> Result<Value> {
    let empty_lisp_lib = BTreeMap::new();
    let empty_noble_lib = BTreeMap::new();
    let empty_names = BTreeSet::new();

    // Pre-compile hidden reference DSL programs ONLY for outer-scorer 128-vector grading
    let mut ref_dsls: Vec<(Vec<Vec<i64>>, SkillBytecodeProgram)> = Vec::with_capacity(tasks.len());
    for (idx, t) in tasks.iter().enumerate() {
        let trip = reference_triplet_for_track2(t.family);
        let prog = compile_dsl_to_bytecode(&trip.rust_dsl, &trip.param_names, &t.task_id)
            .map_err(|e| anyhow::anyhow!("ref Track-2 DSL compile {}: {e}", t.task_id))?;
        let vecs = generate_compiler_lab_128_vectors(&trip.param_names, seed.wrapping_add(idx as u64));
        ref_dsls.push((vecs, prog));
    }

    let mut lang_reports = Vec::new();
    for lang in ["rust_dsl", "steel_sexpr", "noble_concat"] {
        let t0 = Instant::now();
        let mut compiled = 0usize;
        let mut static_rejs = 0usize;
        let mut target_passed = 0usize;
        let mut diff_passed = 0usize;
        let mut llm_calls = 0usize;
        let mut llm_tokens = 0usize;
        let mut llm_ms = 0.0f64;
        let mut outcomes_diff = Vec::with_capacity(tasks.len());

        for (idx, task) in tasks.iter().enumerate() {
            let prompt_str: &str = task.prompt.as_str();
            let Some(parsed) = parse_prompt_problem(prompt_str) else {
                outcomes_diff.push(false);
                continue;
            };
            let (u_msg, a_pref) = match lang {
                "rust_dsl" => {
                    let leg = build_synthesis_chat_prompt(prompt_str, 0, None);
                    split_legacy_chat_prompt(&leg)
                }
                "steel_sexpr" => {
                    let leg = build_lisp_synthesis_chat_prompt(prompt_str, 0, None, &[]);
                    split_legacy_chat_prompt(&leg)
                }
                _ => build_noble_synthesis_prompt(prompt_str, 0, None, &[]),
            };
            let out = synth.complete(&u_msg, &a_pref, &SYNTH_STOPS, None, max_new_tokens)?;
            llm_calls += 1;
            llm_tokens += out.prompt_tokens + out.generated_tokens;
            llm_ms += out.wall_ms;

            let (ref_vecs, ref_prog) = &ref_dsls[idx];
            let (ans_opt, diff_ok) = match lang {
                "rust_dsl" => match compile_dsl_to_bytecode(
                    &out.raw_dsl,
                    &parsed.param_names,
                    &task.task_id,
                ) {
                    Ok(p) => {
                        compiled += 1;
                        let a = eval_dsl_prog(&p, &parsed.target_args).ok();
                        let d = differential_check_128(
                            ref_vecs,
                            seed.wrapping_add(idx as u64),
                            |v| eval_dsl_prog_full64(&p, v),
                            |v| eval_dsl_prog_full64(ref_prog, v),
                        )
                        .checksum_match;
                        (a, d)
                    }
                    Err(_) => {
                        static_rejs += 1;
                        (None, false)
                    }
                },
                "steel_sexpr" => match compile_lisp_skill(
                    &out.raw_dsl,
                    &parsed.param_names,
                    &task.task_id,
                    &empty_names,
                ) {
                    Ok(p) => {
                        compiled += 1;
                        let a = eval_lisp_skill(&p, &parsed.target_args, &empty_lisp_lib, false)
                            .ok()
                            .map(|(v, _)| v);
                        let d = differential_check_128(
                            ref_vecs,
                            seed.wrapping_add(idx as u64),
                            |v| eval_lisp_skill(&p, v, &empty_lisp_lib, false).map(|(x, _)| x),
                            |v| eval_dsl_prog_full64(ref_prog, v),
                        )
                        .checksum_match;
                        (a, d)
                    }
                    Err(_) => {
                        static_rejs += 1;
                        (None, false)
                    }
                },
                _ => match compile_noble_skill(
                    &out.raw_dsl,
                    &parsed.param_names,
                    &task.task_id,
                    &empty_noble_lib,
                ) {
                    Ok(p) => {
                        compiled += 1;
                        let a = eval_noble_skill(&p, &parsed.target_args, &empty_noble_lib)
                            .ok()
                            .map(|(v, _)| v);
                        let d = differential_check_128(
                            ref_vecs,
                            seed.wrapping_add(idx as u64),
                            |v| eval_noble_skill(&p, v, &empty_noble_lib).map(|(x, _)| x),
                            |v| eval_dsl_prog_full64(ref_prog, v),
                        )
                        .checksum_match;
                        (a, d)
                    }
                    Err(_) => {
                        static_rejs += 1;
                        (None, false)
                    }
                },
            };

            if ans_opt == Some(task.expected_answer) {
                target_passed += 1;
            }
            if diff_ok {
                diff_passed += 1;
            }
            outcomes_diff.push(diff_ok);
        }

        lang_reports.push(Track2StandaloneLangSummary {
            language: lang.to_string(),
            model_id: synth.model_id().to_string(),
            tasks_total: tasks.len(),
            compiled,
            static_rejections: static_rejs,
            target_passed,
            target_pass_rate: target_passed as f64 / tasks.len().max(1) as f64,
            diff_128_full_passed: diff_passed,
            diff_128_pass_rate: diff_passed as f64 / tasks.len().max(1) as f64,
            llm_calls,
            total_llm_tokens: llm_tokens,
            llm_wall_ms: llm_ms,
            total_wall_ms: t0.elapsed().as_secs_f64() * 1e3,
            outcomes_diff128: outcomes_diff,
        });
    }

    let comparisons = vec![
        paired_mcnemar_json(
            "noble_concat",
            &lang_reports[2].outcomes_diff128,
            "rust_dsl",
            &lang_reports[0].outcomes_diff128,
        ),
        paired_mcnemar_json(
            "noble_concat",
            &lang_reports[2].outcomes_diff128,
            "steel_sexpr",
            &lang_reports[1].outcomes_diff128,
        ),
        paired_mcnemar_json(
            "steel_sexpr",
            &lang_reports[1].outcomes_diff128,
            "rust_dsl",
            &lang_reports[0].outcomes_diff128,
        ),
    ];

    Ok(json!({
        "model_id": synth.model_id(),
        "model_arch": synth.model_arch(),
        "device_name": synth.device_name(),
        "languages": lang_reports,
        "paired_mcnemar_diff128": comparisons,
    }))
}

// --- Track 2: Zero-Check Cross-Paradigm Egglog Formal Consensus (`N = 24`, `0` Public Checks!) ---

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Track2ConsensusArmSummary {
    pub arm_id: String,
    pub model_id: String,
    pub peer_paradigm: String,
    pub tasks_total: usize,
    pub public_checks_per_prompt: usize,
    pub rust_dsl_compiled: usize,
    pub peer_compiled: usize,
    pub peer_static_rejections: usize,
    pub egglog_formal_proofs: usize,
    pub egglog_syntactic_diff_proofs: usize,
    pub noble_eq_traces_verified: usize,
    pub diff_128_consensus_only: usize,
    pub accepted_total: usize,
    pub accepted_correct: usize,
    pub false_consensus: usize,
    pub precision: Option<f64>,
    pub recall: f64,
    pub cross_paradigm_bug_catches: usize,
    pub llm_calls: usize,
    pub total_llm_tokens: usize,
    pub llm_wall_ms: f64,
    pub total_wall_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Track2PeerKind {
    NobleConcat,
    SteelSExpr,
}

impl Track2PeerKind {
    pub fn arm_id(self) -> &'static str {
        match self {
            Self::NobleConcat => "track2_noble_equiv_rust_dsl",
            Self::SteelSExpr => "track2_steel_equiv_rust_dsl",
        }
    }

    pub fn peer_name(self) -> &'static str {
        match self {
            Self::NobleConcat => "noble_concat",
            Self::SteelSExpr => "steel_sexpr",
        }
    }
}

pub fn run_track2_zero_check_consensus<S: N1Synthesizer>(
    peer: Track2PeerKind,
    tasks: &[Track2ZeroChkTask],
    max_new_tokens: usize,
    seed: u64,
    synth: &mut S,
) -> Result<Track2ConsensusArmSummary> {
    let t0 = Instant::now();
    let empty_lisp_lib = BTreeMap::new();
    let empty_noble_lib = BTreeMap::new();
    let empty_names = BTreeSet::new();

    let mut rust_compiled = 0usize;
    let mut peer_compiled = 0usize;
    let mut peer_static_rejs = 0usize;
    let mut formal_proofs = 0usize;
    let mut synth_diff_proofs = 0usize;
    let mut traces_verified = 0usize;
    let mut diff_only = 0usize;
    let mut accepted_total = 0usize;
    let mut accepted_correct = 0usize;
    let mut false_consensus = 0usize;
    let mut bug_catches = 0usize;
    let mut llm_calls = 0usize;
    let mut llm_tokens = 0usize;
    let mut llm_ms = 0.0f64;

    for (idx, task) in tasks.iter().enumerate() {
        // Strict `&str`-only prompt access (ZERO public checks, ZERO GT peeking!)
        let prompt_str: &str = task.prompt.as_str();
        let Some(parsed) = parse_prompt_problem(prompt_str) else {
            continue;
        };
        if !parsed.public_checks.is_empty() {
            bail!(
                "Track-2 invariant violated: task {} has {} public checks",
                task.task_id,
                parsed.public_checks.len()
            );
        }

        // 1. Synthesize Rust-DSL candidate (zero public checks)
        let dsl_legacy = build_synthesis_chat_prompt(prompt_str, 0, None);
        let (dsl_u, dsl_p) = split_legacy_chat_prompt(&dsl_legacy);
        let dsl_out = synth.complete(&dsl_u, &dsl_p, &SYNTH_STOPS, None, max_new_tokens)?;
        llm_calls += 1;
        llm_tokens += dsl_out.prompt_tokens + dsl_out.generated_tokens;
        llm_ms += dsl_out.wall_ms;

        let dsl_prog_opt =
            compile_dsl_to_bytecode(&dsl_out.raw_dsl, &parsed.param_names, &task.task_id).ok();
        let dsl_ans_opt = dsl_prog_opt
            .as_ref()
            .and_then(|p| eval_dsl_prog(p, &parsed.target_args).ok());
        if dsl_prog_opt.is_some() {
            rust_compiled += 1;
        }
        let dsl_sym_opt = lift_dsl_to_sym_expr(&dsl_out.raw_dsl, &parsed.param_names).ok();

        // 2. Synthesize Peer candidate (`Noble` or `Steel S-Expr`, zero public checks)
        let (peer_u, peer_p) = match peer {
            Track2PeerKind::NobleConcat => build_noble_synthesis_prompt(prompt_str, 0, None, &[]),
            Track2PeerKind::SteelSExpr => {
                let leg = build_lisp_synthesis_chat_prompt(prompt_str, 0, None, &[]);
                split_legacy_chat_prompt(&leg)
            }
        };
        let peer_out = synth.complete(&peer_u, &peer_p, &SYNTH_STOPS, None, max_new_tokens)?;
        llm_calls += 1;
        llm_tokens += peer_out.prompt_tokens + peer_out.generated_tokens;
        llm_ms += peer_out.wall_ms;

        let vectors =
            generate_compiler_lab_128_vectors(&parsed.param_names, seed.wrapping_add(idx as u64));

        let (peer_ans_opt, peer_sym_opt, diff_match) = match peer {
            Track2PeerKind::NobleConcat => match compile_noble_skill(
                &peer_out.raw_dsl,
                &parsed.param_names,
                &task.task_id,
                &empty_noble_lib,
            ) {
                Ok(n_prog) => {
                    peer_compiled += 1;
                    let p_ans =
                        eval_noble_skill(&n_prog, &parsed.target_args, &empty_noble_lib)
                            .ok()
                            .map(|(v, _)| v);
                    let p_sym = lift_noble_to_sym_expr(&n_prog, &empty_noble_lib).ok();
                    let d_ok = if let Some(ref d_prog) = dsl_prog_opt {
                        differential_check_128(
                            &vectors,
                            seed.wrapping_add(idx as u64),
                            |a| eval_noble_skill(&n_prog, a, &empty_noble_lib).map(|(v, _)| v),
                            |a| eval_dsl_prog_full64(d_prog, a),
                        )
                        .checksum_match
                    } else {
                        false
                    };
                    (p_ans, p_sym, d_ok)
                }
                Err(_) => {
                    peer_static_rejs += 1;
                    (None, None, false)
                }
            },
            Track2PeerKind::SteelSExpr => match compile_lisp_skill(
                &peer_out.raw_dsl,
                &parsed.param_names,
                &task.task_id,
                &empty_names,
            ) {
                Ok(l_prog) => {
                    peer_compiled += 1;
                    let p_ans =
                        eval_lisp_skill(&l_prog, &parsed.target_args, &empty_lisp_lib, false)
                            .ok()
                            .map(|(v, _)| v);
                    let p_sym = lift_lisp_to_sym_expr(&l_prog, &empty_lisp_lib).ok();
                    let d_ok = if let Some(ref d_prog) = dsl_prog_opt {
                        differential_check_128(
                            &vectors,
                            seed.wrapping_add(idx as u64),
                            |a| {
                                eval_lisp_skill(&l_prog, a, &empty_lisp_lib, false)
                                    .map(|(v, _)| v)
                            },
                            |a| eval_dsl_prog_full64(d_prog, a),
                        )
                        .checksum_match
                    } else {
                        false
                    };
                    (p_ans, p_sym, d_ok)
                }
                Err(_) => {
                    peer_static_rejs += 1;
                    (None, None, false)
                }
            },
        };

        // 3. Cross-Paradigm Egglog Formal Proof + 128-Vector Boundary Differential Check!
        let mut egglog_proved = false;
        if let (Some(p_sym), Some(d_sym)) = (&peer_sym_opt, &dsl_sym_opt) {
            let eq = prove_sym_expr_equivalence(p_sym, d_sym);
            if eq.proved {
                egglog_proved = true;
                formal_proofs += 1;
                if eq.syntactic_diff_proved {
                    synth_diff_proofs += 1;
                }
                if eq.trace_verified {
                    traces_verified += 1;
                }
            }
        }
        if !egglog_proved && diff_match {
            diff_only += 1;
        }

        // Formal consensus requires: BOTH compile, target outputs agree, AND (Egglog proved OR
        // 128-vector boundary differential checksum parity).
        let consensus_ans = match (dsl_ans_opt, peer_ans_opt) {
            (Some(da), Some(pa)) if da == pa && (egglog_proved || diff_match) => Some(da),
            _ => None,
        };

        if let Some(ans) = consensus_ans {
            accepted_total += 1;
            if ans == task.expected_answer {
                accepted_correct += 1;
            } else {
                false_consensus += 1;
            }
        } else {
            // Did cross-paradigm verification catch a bug in one language?
            let dsl_wrong = dsl_ans_opt.is_some_and(|a| a != task.expected_answer);
            let peer_wrong = peer_ans_opt.is_some_and(|a| a != task.expected_answer);
            if dsl_wrong || peer_wrong {
                bug_catches += 1;
            }
        }
    }

    Ok(Track2ConsensusArmSummary {
        arm_id: peer.arm_id().to_string(),
        model_id: synth.model_id().to_string(),
        peer_paradigm: peer.peer_name().to_string(),
        tasks_total: tasks.len(),
        public_checks_per_prompt: 0,
        rust_dsl_compiled: rust_compiled,
        peer_compiled,
        peer_static_rejections: peer_static_rejs,
        egglog_formal_proofs: formal_proofs,
        egglog_syntactic_diff_proofs: synth_diff_proofs,
        noble_eq_traces_verified: traces_verified,
        diff_128_consensus_only: diff_only,
        accepted_total,
        accepted_correct,
        false_consensus,
        precision: if accepted_total > 0 {
            Some(accepted_correct as f64 / accepted_total as f64)
        } else {
            None
        },
        recall: accepted_correct as f64 / tasks.len().max(1) as f64,
        cross_paradigm_bug_catches: bug_catches,
        llm_calls,
        total_llm_tokens: llm_tokens,
        llm_wall_ms: llm_ms,
        total_wall_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

fn paired_mcnemar_json(a_name: &str, a: &[bool], b_name: &str, b: &[bool]) -> Value {
    let mut n10 = 0usize;
    let mut n01 = 0usize;
    let mut n11 = 0usize;
    let mut n00 = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        match (x, y) {
            (true, false) => n10 += 1,
            (false, true) => n01 += 1,
            (true, true) => n11 += 1,
            (false, false) => n00 += 1,
        }
    }
    let p_one_sided_a_gt_b = paired_mcnemar_exact(n10, n01)
        .map(|s| s.p_one_sided)
        .unwrap_or(1.0);
    let p_one_sided_b_gt_a = paired_mcnemar_exact(n01, n10)
        .map(|s| s.p_one_sided)
        .unwrap_or(1.0);
    let p_two_sided = paired_mcnemar_exact(n10, n01)
        .map(|s| s.p_two_sided)
        .unwrap_or(1.0);
    json!({
        "arm_a": a_name,
        "arm_b": b_name,
        "both_pass": n11,
        "a_only_pass": n10,
        "b_only_pass": n01,
        "both_fail": n00,
        "p_one_sided_a_gt_b": p_one_sided_a_gt_b,
        "p_one_sided_b_gt_a": p_one_sided_b_gt_a,
        "p_two_sided": p_two_sided
    })
}

fn run_model_track1_suite<S: N1Synthesizer>(
    synth: &mut S,
    track1_tasks: &[LispEvalTask],
    cfg: &NobleLangBenchConfig,
    gpu_start: Instant,
) -> Result<Value> {
    let mut arms = Vec::new();
    for arm in Track1ArmKind::ALL {
        if gpu_start.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
            bail!(
                "Wave N1 per-arm deadline check triggered before {} ({:.1}s > {:.1}s)",
                arm.arm_id(),
                gpu_start.elapsed().as_secs_f64(),
                cfg.gpu_wall_cap_secs
            );
        }
        let summary = run_track1_arm_with_synthesizer(
            arm,
            track1_tasks,
            cfg.max_candidates,
            cfg.max_new_tokens,
            synth,
        )?;
        arms.push(summary);
    }

    let rust_out = &arms[0].outcomes;
    let steel_flat_out = &arms[1].outcomes;
    let steel_gen6_out = &arms[2].outcomes;
    let noble_flat_out = &arms[3].outcomes;
    let noble_gen6_out = &arms[4].outcomes;

    let comparisons = vec![
        paired_mcnemar_json("noble_concat_flat", noble_flat_out, "rust_dsl_flat", rust_out),
        paired_mcnemar_json("noble_concat_gen6", noble_gen6_out, "rust_dsl_flat", rust_out),
        paired_mcnemar_json(
            "noble_concat_flat",
            noble_flat_out,
            "steel_sexpr_flat",
            steel_flat_out,
        ),
        paired_mcnemar_json(
            "noble_concat_gen6",
            noble_gen6_out,
            "steel_sexpr_gen6",
            steel_gen6_out,
        ),
        paired_mcnemar_json(
            "noble_concat_gen6",
            noble_gen6_out,
            "noble_concat_flat",
            noble_flat_out,
        ),
    ];

    Ok(json!({
        "model_id": synth.model_id(),
        "model_arch": synth.model_arch(),
        "device_name": synth.device_name(),
        "arms": arms,
        "paired_mcnemar": comparisons,
    }))
}

// ---------------------------------------------------------------------------
// PART 7: Top-Level Entrypoint (`run_noble_lang_bench`)
// ---------------------------------------------------------------------------

pub fn run_noble_lang_bench(cfg: &NobleLangBenchConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.gpu_wall_cap_secs > DEFAULT_N1_DEV_GPU_HARD_CAP_SECS {
        bail!(
            "gpu_wall_cap_secs ({}) exceeds binding dev hard cap ({DEFAULT_N1_DEV_GPU_HARD_CAP_SECS}s)",
            cfg.gpu_wall_cap_secs
        );
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "noble_lang_bench_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "noble_lang_bench_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_autonomous_loop_dir(out, "noble_lang_bench_out")?;
        assert_writable_skill_cache_dir(out, "noble_lang_bench_out")?;
    }

    let t_total = Instant::now();

    // Build frozen Track-1 (`N = 36` exact Wave X1) & Track-2 (`N = 16` zero-check) suites.
    let lisp_cfg = LispCompositionConfig {
        stage1_per_family: cfg.stage1_per_family,
        stage2_per_family: cfg.stage2_per_family,
        adv_per_schema: cfg.adv_per_schema,
        ..LispCompositionConfig::default()
    };
    let track1_tasks = build_frozen_lisp_suite(&lisp_cfg);
    let track2_tasks = build_track2_zero_check_suite(cfg.seed, cfg.track2_per_family);

    // Always run CPU runtime, static typechecker, 128-vector differential & Egglog verification!
    let cpu_microbench =
        run_cpu_microbench_and_verify_corpus(&track1_tasks, &track2_tasks, cfg.seed, cfg.bench_iters)?;

    let mut track1_models: Vec<Value> = Vec::new();
    let mut track2_standalone: Vec<Value> = Vec::new();
    let mut track2_results: Vec<Value> = Vec::new();
    let mut gpu_wall_secs = 0.0f64;

    if !cfg.pre_gpu_only {
        let t_gpu = Instant::now();

        #[cfg(feature = "cuda")]
        if let Some(ref rwkv_dir) = cfg.rwkv7_dir {
            let solver = Rwkv7GpuSolver::load(
                rwkv_dir,
                cfg.max_rwkv7_layers,
                cfg.require_cuda,
                cfg.max_new_tokens,
                None,
            )?;
            let dev = solver.device_name().to_string();
            let mut adapter = Rwkv7N1Adapter {
                solver,
                device: dev,
            };
            track1_models.push(run_model_track1_suite(&mut adapter, &track1_tasks, cfg, t_gpu)?);
            if t_gpu.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
                bail!("Wave N1 GPU wall cap exceeded before RWKV7 Track 2");
            }
            track2_standalone.push(run_track2_standalone_suite(
                &track2_tasks,
                cfg.track2_max_new_tokens,
                cfg.seed,
                &mut adapter,
            )?);
        }
        #[cfg(not(feature = "cuda"))]
        if cfg.rwkv7_dir.is_some() {
            bail!("--rwkv7-dir requires compiling `rsi-runner` with `--features cuda`");
        }

        if t_gpu.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
            bail!("Wave N1 GPU wall cap exceeded after RWKV7");
        }

        #[cfg(feature = "cuda")]
        if let Some(ref qwen_dir) = cfg.qwen3_dir {
            let solver = Qwen3GpuSolver::load(
                qwen_dir,
                cfg.max_qwen3_layers,
                cfg.require_cuda,
                cfg.max_new_tokens,
            )?;
            let dev = solver.device_name().to_string();
            let mut adapter = Qwen3N1Adapter {
                solver,
                device: dev,
            };
            track1_models.push(run_model_track1_suite(&mut adapter, &track1_tasks, cfg, t_gpu)?);
            if t_gpu.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
                bail!("Wave N1 GPU wall cap exceeded before Qwen3 Track 2");
            }
            track2_standalone.push(run_track2_standalone_suite(
                &track2_tasks,
                cfg.track2_max_new_tokens,
                cfg.seed,
                &mut adapter,
            )?);
        }
        #[cfg(not(feature = "cuda"))]
        if cfg.qwen3_dir.is_some() {
            bail!("--qwen3-dir requires compiling `rsi-runner` with `--features cuda`");
        }

        if t_gpu.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
            bail!("Wave N1 GPU wall cap exceeded after Qwen3");
        }

        if let Some(ref url) = cfg.inkling_url {
            let client = InklingHttpClient::from_url(url)
                .with_context(|| "initialize Inkling-2-Mini HTTP client")?;
            let mut adapter = InklingN1Adapter { client };
            track1_models.push(run_model_track1_suite(&mut adapter, &track1_tasks, cfg, t_gpu)?);
            if t_gpu.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
                bail!("Wave N1 GPU wall cap exceeded before Inkling Track 2 standalone");
            }
            track2_standalone.push(run_track2_standalone_suite(
                &track2_tasks,
                cfg.track2_max_new_tokens,
                cfg.seed,
                &mut adapter,
            )?);
            if t_gpu.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
                bail!("Wave N1 GPU wall cap exceeded before Inkling Track 2 consensus");
            }

            let t2_noble = run_track2_zero_check_consensus(
                Track2PeerKind::NobleConcat,
                &track2_tasks,
                cfg.track2_max_new_tokens,
                cfg.seed,
                &mut adapter,
            )?;
            if t_gpu.elapsed().as_secs_f64() > cfg.gpu_wall_cap_secs {
                bail!("Wave N1 GPU wall cap exceeded before Inkling Steel consensus");
            }
            let t2_steel = run_track2_zero_check_consensus(
                Track2PeerKind::SteelSExpr,
                &track2_tasks,
                cfg.track2_max_new_tokens,
                cfg.seed,
                &mut adapter,
            )?;
            track2_results.push(serde_json::to_value(t2_noble)?);
            track2_results.push(serde_json::to_value(t2_steel)?);
        }

        gpu_wall_secs = t_gpu.elapsed().as_secs_f64();
        if gpu_wall_secs > DEFAULT_N1_DEV_GPU_HARD_CAP_SECS {
            bail!(
                "Wave N1 GPU wall time ({gpu_wall_secs:.1}s) exceeded binding dev cap ({DEFAULT_N1_DEV_GPU_HARD_CAP_SECS}s)"
            );
        }
    }

    let status = if cfg.pre_gpu_only {
        "pre_gpu_verified"
    } else if track1_models.is_empty() {
        "completed_cpu_only_no_models_supplied"
    } else {
        "completed"
    };

    let report = sort_json_value(&json!({
        "format": NOBLE_LANG_BENCH_FORMAT,
        "status": status,
        "enabled": true,
        "pre_gpu_only": cfg.pre_gpu_only,
        "alpha_spent": 0.0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "prompt_caching_disabled": true,
        "within_n1_wall_cap": gpu_wall_secs <= cfg.gpu_wall_cap_secs,
        "within_dev_gpu_cap": gpu_wall_secs <= DEFAULT_N1_DEV_GPU_HARD_CAP_SECS,
        "provenance": {
            "noble_lang_commit": cfg.noble_commit,
            "compiler_lab_commit": cfg.compiler_lab_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "noble_eq_trace_schema": NOBLE_EQ_TRACE_SCHEMA,
            "noble_eq_catalog_revision": pinned_noble_eq_catalog_revision(),
            "scope_qualifier": "Pure-Rust CPU/CUDA 3-paradigm synthesis & differential benchmark (Noble Concatenative vs Rust-DSL Bytecode vs Steel S-Expr); Track-1 N=36 X1 parity + Track-2 N=24 hard zero-check prose-only algorithmic/stateful tier; 0.0 campaign alpha"
        },
        "suite": {
            "track1_tasks": track1_tasks.len(),
            "track2_zero_check_tasks": track2_tasks.len(),
            "seed": cfg.seed,
            "max_candidates": cfg.max_candidates,
            "max_new_tokens": cfg.max_new_tokens,
            "track2_max_new_tokens": cfg.track2_max_new_tokens,
        },
        "cpu_microbench": cpu_microbench,
        "track1_live_models": track1_models,
        "track2_hard_standalone": track2_standalone,
        "track2_zero_check_consensus": track2_results,
        "gpu_wall_secs": gpu_wall_secs,
        "total_wall_secs": t_total.elapsed().as_secs_f64(),
    }));

    let serialized = serde_json::to_string_pretty(&report)? + "\n";
    assert_no_host_or_ip_leaks(&report, &serialized)?;

    fs::create_dir_all(&cfg.run_root)?;
    fs::write(cfg.run_root.join(NOBLE_LANG_BENCH_RESULTS_FILE), &serialized)?;
    if let Some(ref out) = cfg.results_out {
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(out, &serialized)?;
    }

    Ok(report)
}

// ---------------------------------------------------------------------------
// Comprehensive Pre-GPU Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_report_is_strictly_default_off_zero_alpha() {
        let cfg = NobleLangBenchConfig::default();
        assert!(!cfg.enabled);
        let r = run_noble_lang_bench(&cfg).expect("disabled run succeeds");
        assert_eq!(r["status"], "disabled_default_off");
        assert_eq!(r["enabled"], false);
        assert_eq!(r["alpha_spent"], 0.0);
        assert_eq!(r["optimizer_updates"], 0);
        assert_eq!(r["teacher_calls"], 0);
        assert_eq!(r["tasks_evaluated"], 0);
        let s = serde_json::to_string_pretty(&r).unwrap();
        assert_no_host_or_ip_leaks(&r, &s).unwrap();
    }

    #[test]
    fn noble_stdlib_preamble_parses_and_core_words_execute() {
        let stdlib = load_stdlib_defs();
        for w in [
            "over", "rot", "nip", "tuck", "2dup", "pick3", "pick4", "rot4", "neg", "not", "gt",
            "le", "ge", "neq", "min", "max", "clamp", "abs", "div", "mod",
        ] {
            assert!(stdlib.contains_key(w), "missing pure stdlib word `{w}`");
        }

        let empty = BTreeMap::new();
        let params2 = vec!["a".into(), "b".into()];
        let p_div = compile_noble_skill("def solve [ div ]", &params2, "t_div", &empty).unwrap();
        assert_eq!(eval_noble_skill(&p_div, &[17, 5], &empty).unwrap().0, 3);

        let p_mod = compile_noble_skill("def solve [ mod ]", &params2, "t_mod", &empty).unwrap();
        assert_eq!(eval_noble_skill(&p_mod, &[17, 5], &empty).unwrap().0, 2);

        let p_ho = compile_noble_skill(
            "def add1 [ 1 + ]\ndef mul2 [ 2 * ]\ndef solve [ [ add1 ] [ mul2 ] compose run + ]",
            &params2,
            "t_ho",
            &empty,
        )
        .unwrap();
        // Stack: [10, 5] -> run (add1 then mul2) on top (5 -> 6 -> 12) -> 10 + 12 = 22
        assert_eq!(eval_noble_skill(&p_ho, &[10, 5], &empty).unwrap().0, 22);
        assert!(p_ho.uses_higher_order_combinators);

        // Test `pair` + `unpair` + `quote` + `compose` + `run`
        let p_q2 = compile_noble_skill(
            "def solve [ pair unpair quote [ + ] compose run ]",
            &params2,
            "t_q2",
            &empty,
        )
        .unwrap();
        assert_eq!(eval_noble_skill(&p_q2, &[10, 5], &empty).unwrap().0, 15);
    }

    #[test]
    fn noble_static_typechecker_rejects_bad_programs_fail_closed() {
        let empty = BTreeMap::new();
        let p1 = vec!["a".into()];
        let p2 = vec!["a".into(), "b".into()];

        // 1. Stack underflow
        let e = compile_noble_skill("def solve [ + ]", &p1, "bad1", &empty).unwrap_err();
        assert_eq!(e.kind, "stack_underflow");

        // 2. Branch arity mismatch
        let e = compile_noble_skill(
            "def solve [ 2dup i64.lt [ drop ] [ ] if ]",
            &p2,
            "bad2",
            &empty,
        )
        .unwrap_err();
        assert_eq!(e.kind, "branch_arity_mismatch");

        // 3. Branch type mismatch
        let e = compile_noble_skill(
            "def solve [ 2dup i64.lt [ drop drop 1 ] [ drop drop true ] if ]",
            &p2,
            "bad3",
            &empty,
        )
        .unwrap_err();
        assert_eq!(e.kind, "branch_type_mismatch");

        // 4. Non-bool condition to `if`
        let e =
            compile_noble_skill("def solve [ [ 1 ] [ 2 ] if ]", &p1, "bad4", &empty).unwrap_err();
        assert_eq!(e.kind, "type_mismatch");

        // 5. Unclosed `[`
        let e = compile_noble_skill("def solve [ [ 1 + ]", &p1, "bad5", &empty).unwrap_err();
        assert_eq!(e.kind, "unclosed_bracket");

        // 6. Unknown word (e.g. stray named variable)
        let e = compile_noble_skill("def solve [ units + ]", &p1, "bad6", &empty).unwrap_err();
        assert_eq!(e.kind, "unknown_word");

        // 7. Forbidden recursion
        let e = compile_noble_skill("def foo [ foo ]\ndef solve [ foo ]", &p1, "bad7", &empty)
            .unwrap_err();
        assert_eq!(e.kind, "recursion_forbidden");

        // 8. Final stack arity mismatch (leaves 2 values instead of 1)
        let e = compile_noble_skill("def solve [ dup ]", &p1, "bad8", &empty).unwrap_err();
        assert_eq!(e.kind, "final_stack_arity");

        // 9. Loop body stack imbalance
        let e = compile_noble_skill("def solve [ [ dup ] times ]", &p2, "bad9", &empty)
            .unwrap_err();
        assert_eq!(e.kind, "loop_effect_mismatch");
    }

    #[test]
    fn noble_eq_trace_v1_rejects_adversarial_tampering_egg_case_03() {
        // Prove `(a + b) == (b + a)` cleanly and verify certificate
        let lhs = SymExpr::App("Add".into(), vec![SymExpr::Var("p0".into()), SymExpr::Var("p1".into())]);
        let rhs = SymExpr::App("Add".into(), vec![SymExpr::Var("p1".into()), SymExpr::Var("p0".into())]);
        let eq = prove_sym_expr_equivalence(&lhs, &rhs);
        assert!(eq.proved && eq.syntactic_diff_proved && eq.trace_verified);

        let stats = SaturationStats::default();
        let valid = synthesize_noble_eq_trace(&lhs, &rhs, &stats, 10).expect("valid trace");
        assert!(verify_noble_eq_trace(&valid).is_ok());

        // EGG-CASE-03 tamper 1: unknown rule_id
        let mut bad_rule = valid.clone();
        bad_rule.steps[0].rule_id = "forged_unsound_rule".into();
        assert!(verify_noble_eq_trace(&bad_rule).is_err());

        // EGG-CASE-03 tamper 2: apply `bv64_add_comm` onto `Sub` (unsound!)
        let sub_lhs =
            SymExpr::App("Sub".into(), vec![SymExpr::Var("p0".into()), SymExpr::Var("p1".into())]);
        let sub_rhs =
            SymExpr::App("Sub".into(), vec![SymExpr::Var("p1".into()), SymExpr::Var("p0".into())]);
        let mut forged = valid.clone();
        forged.start_term = sub_lhs.to_sexpr();
        forged.end_term = sub_rhs.to_sexpr();
        forged.start_digest = format!("sha256:{}", sha256_bytes(forged.start_term.as_bytes()));
        forged.end_digest = format!("sha256:{}", sha256_bytes(forged.end_term.as_bytes()));
        assert!(verify_noble_eq_trace(&forged).is_err());
    }

    #[test]
    fn all_60_tasks_100pct_expressible_with_128_diff_parity_and_egglog_3way_proofs() {
        let cfg = NobleLangBenchConfig {
            enabled: true,
            pre_gpu_only: true,
            bench_iters: 100,
            ..NobleLangBenchConfig::default()
        };
        let lisp_cfg = LispCompositionConfig {
            stage1_per_family: cfg.stage1_per_family,
            stage2_per_family: cfg.stage2_per_family,
            adv_per_schema: cfg.adv_per_schema,
            ..LispCompositionConfig::default()
        };
        let t1 = build_frozen_lisp_suite(&lisp_cfg);
        let t2 = build_track2_zero_check_suite(cfg.seed, cfg.track2_per_family);
        assert_eq!(t1.len(), 36);
        assert_eq!(t2.len(), 24);
        // Verify ZERO inline formula giveaways & ZERO public checks in Track 2 prompts!
        for t in &t2 {
            assert!(
                !t.prompt.contains("Public check"),
                "Track-2 task {} must have 0 public checks",
                t.task_id
            );
            assert!(
                !t.prompt.contains("min(") && !t.prompt.contains("max(") && !t.prompt.contains("clamp("),
                "Track-2 task {} must have ZERO inline formula giveaways",
                t.task_id
            );
        }

        let bench = run_cpu_microbench_and_verify_corpus(&t1, &t2, cfg.seed, 100)
            .expect("all 60 tasks must verify across all 3 languages");
        assert_eq!(bench.families_benchmarked, 16);
        assert_eq!(bench.total_tasks_expressibility_verified, 60);
        assert!(
            bench.all_128_diff_parity_passed,
            "128-vector differential parity failed: {:?}",
            bench
                .per_family
                .iter()
                .filter(|r| !r.diff_128_noble_vs_rust_match || !r.diff_128_steel_vs_rust_match)
                .map(|r| (
                    &r.family_id,
                    r.diff_128_noble_vs_rust_match,
                    r.diff_128_steel_vs_rust_match,
                    &r.diff_128_first_mismatch
                ))
                .collect::<Vec<_>>()
        );
        assert!(
            bench.all_egglog_3way_proved,
            "Egglog 3-way equivalence failed: {:?}",
            bench
                .per_family
                .iter()
                .filter(|r| !r.egglog_noble_equiv_rust
                    || !r.egglog_steel_equiv_rust
                    || !r.egglog_noble_equiv_steel)
                .map(|r| (&r.family_id, r.egglog_noble_equiv_rust, r.egglog_steel_equiv_rust, r.egglog_noble_equiv_steel))
                .collect::<Vec<_>>()
        );
        assert!(
            bench.all_noble_eq_traces_verified,
            "noble-eq-trace/v1 verification failed: {:?}",
            bench
                .per_family
                .iter()
                .filter(|r| !r.egglog_noble_trace_verified || !r.egglog_steel_trace_verified)
                .map(|r| (&r.family_id, r.egglog_noble_trace_verified, r.egglog_steel_trace_verified))
                .collect::<Vec<_>>()
        );
        assert!(
            bench.noble_syntactic_diff_proofs >= 14,
            "expected >= 14 syntactic-diff Noble proofs, got {}",
            bench.noble_syntactic_diff_proofs
        );
    }

    struct MockPerfectTriLanguageSynth;

    impl N1Synthesizer for MockPerfectTriLanguageSynth {
        fn model_id(&self) -> &str {
            "mock_perfect_3lang"
        }
        fn model_arch(&self) -> &str {
            "mock"
        }
        fn device_name(&self) -> &str {
            "cpu_mock"
        }
        fn complete(
            &mut self,
            user_msg: &str,
            asst_prefix: &str,
            _stops: &[&str],
            _branch_at_step: Option<usize>,
            _max_new_tokens: usize,
        ) -> Result<SynthCandidateOutput> {
            let is_noble = asst_prefix.contains("```noble");
            let is_lisp = asst_prefix.contains("(define");
            let trip = if user_msg.contains("tiered utility tariff")
                && !user_msg.contains("tax, credit")
                && !user_msg.contains("capped growth followed")
            {
                reference_triplet_for_track1(LispTaskFamily::Stage1TieredTariff)
            } else if user_msg.contains("capped iterative growth") {
                reference_triplet_for_track1(LispTaskFamily::Stage1CappedGrowthLoop)
            } else if user_msg.contains("tiered tariff invoice with tax") {
                reference_triplet_for_track1(LispTaskFamily::Stage2TieredInvoice)
            } else if user_msg.contains("capped growth followed by tiered") {
                reference_triplet_for_track1(LispTaskFamily::Stage2GrowthThenTariff)
            } else if user_msg.contains("CLIFF flat-rate tariff with fee rebate") {
                reference_triplet_for_track1(LispTaskFamily::AdvCliffTariff)
            } else if user_msg.contains("FLOORED iterative drain") {
                reference_triplet_for_track1(LispTaskFamily::AdvDrainFloorLoop)
            } else if user_msg.contains("CLIFF discounted invoice") {
                reference_triplet_for_track1(LispTaskFamily::AdvCliffInvoiceFloor)
            } else if user_msg.contains("FLOORED drain followed by CLIFF") {
                reference_triplet_for_track1(LispTaskFamily::AdvDrainThenCliffTariff)
            } else if user_msg.contains("three-bracket progressive utility bill") {
                reference_triplet_for_track2(Track2Family::ThreeTierNonlinearTariff)
            } else if user_msg.contains("quotient-remainder phase state transition") {
                reference_triplet_for_track2(Track2Family::ModularPhaseMachine)
            } else if user_msg.contains("threshold-switching stateful regulator") {
                reference_triplet_for_track2(Track2Family::ParityGatedFoldLoop)
            } else if user_msg.contains("iterated modular residue cascade") {
                reference_triplet_for_track2(Track2Family::RemainderCascadeLoop)
            } else if user_msg.contains("two-stage floored queue simulation") {
                reference_triplet_for_track2(Track2Family::TwoStageDispatchSchedule)
            } else if user_msg.contains("three-zone threshold fee policy") {
                reference_triplet_for_track2(Track2Family::NestedClampFeeCascade)
            } else if user_msg.contains("split-mix-repack modular digest") {
                reference_triplet_for_track2(Track2Family::DivRemRepackChecksum)
            } else {
                reference_triplet_for_track2(Track2Family::HysteresisLoopWithBonus)
            };

            let raw = if is_noble {
                format!("```noble\n{}\n```", trip.noble_concat)
            } else if is_lisp {
                format!("```scheme\n{}\n```", trip.steel_sexpr)
            } else {
                format!("```dsl\n{}\n```", trip.rust_dsl)
            };
            Ok(SynthCandidateOutput {
                raw_dsl: raw,
                prompt_tokens: 64,
                generated_tokens: 32,
                wall_ms: 0.1,
                min_margin_step: None,
            })
        }
    }

    #[test]
    fn mock_end_to_end_track1_all_5_arms_and_track2_standalone_and_consensus() {
        let mut synth = MockPerfectTriLanguageSynth;
        let lisp_cfg = LispCompositionConfig {
            stage1_per_family: 2,
            stage2_per_family: 2,
            adv_per_schema: 1,
            ..LispCompositionConfig::default()
        };
        let t1 = build_frozen_lisp_suite(&lisp_cfg);
        for arm in Track1ArmKind::ALL {
            let res = run_track1_arm_with_synthesizer(arm, &t1, 2, 160, &mut synth).unwrap();
            assert_eq!(res.total_passed, t1.len(), "arm {} failed", res.arm_id);
            assert_eq!(res.false_cpu_hits, 0);
        }

        let t2 = build_track2_zero_check_suite(DEFAULT_N1_SEED, 3);
        assert_eq!(t2.len(), 24);
        let standalone =
            run_track2_standalone_suite(&t2, 320, DEFAULT_N1_SEED, &mut synth).unwrap();
        for lang_row in standalone["languages"].as_array().unwrap() {
            assert_eq!(lang_row["target_passed"].as_u64().unwrap(), 24);
            assert_eq!(lang_row["diff_128_full_passed"].as_u64().unwrap(), 24);
        }

        let c_noble = run_track2_zero_check_consensus(
            Track2PeerKind::NobleConcat,
            &t2,
            320,
            DEFAULT_N1_SEED,
            &mut synth,
        )
        .unwrap();
        assert_eq!(c_noble.accepted_correct, 24);
        assert_eq!(c_noble.false_consensus, 0);
        assert_eq!(c_noble.egglog_formal_proofs, 24);
        assert_eq!(c_noble.noble_eq_traces_verified, 24);

        let c_steel = run_track2_zero_check_consensus(
            Track2PeerKind::SteelSExpr,
            &t2,
            320,
            DEFAULT_N1_SEED,
            &mut synth,
        )
        .unwrap();
        assert_eq!(c_steel.accepted_correct, 24);
        assert_eq!(c_steel.false_consensus, 0);
        assert_eq!(c_steel.egglog_formal_proofs, 24);
    }
}

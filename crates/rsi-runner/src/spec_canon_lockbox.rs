//! Wave X7: Cross-Model Canonical Spec-IR Alignment (`Inkling-2-Mini` <-> `Qwen3-8B`)
//! on a Brand-New Blind Single-Use External `environment-lab` Lockbox
//! (`envlab-zero-chk-sym-lockbox-v3`), Targeting `0` False Consensus & Blind Zero-Check `ADVANCE`.
//!
//! Directly addresses Wave X6's `3/8` shared prose-ambiguity finding on deeply nested bulleted
//! dispatch specifications (`zchk_v2_hydro_reservoir_dispatch`) by introducing a deterministic,
//! machine-checked **Canonical Spec-IR (Ordered Guarded-Rule Table)** phase BEFORE code synthesis:
//!
//! - **Phase 1 (Dual Independent Spec Canonicalization, `<= 220` tok):** Both `Inkling-2-Mini`
//!   and `Qwen3-8B` independently compile raw prose into a flat, explicitly scoped Ordered
//!   Guarded-Rule Table (`INIT`, `LOOP`, `PRE`, `RULE 1..K`, `POST`, `FINAL 1..M`).
//! - **Phase 2 (Deterministic Spec-IR Parse + Symbolic Boundary Check + 1 Cross-Exam):**
//!   A pure-Rust Spec-IR parser & trace-recording evaluator executes BOTH Spec-IRs across 12
//!   deterministic boundary fuzz probes. On divergence, runs 1 targeted cross-examination step
//!   highlighting ONLY the exact divergent fuzz input + earliest divergent step outputs (zero
//!   ground-truth peeking, zero peer Spec-IR dumping); residual divergence fails closed (`abstain`).
//! - **Phase 3 (Aligned Cross-Language Synthesis + 3-Way Verification):** Given the aligned
//!   Spec-IR + original spec, `Inkling-2-Mini` synthesizes Rust-DSL and `Qwen3-8B` synthesizes
//!   Python-AST; all three (`Spec-IR === Rust-DSL === Python-AST`) must agree bit-for-bit across
//!   all 12 boundary probes (with at most 1 targeted repair on any disagreeing code arm), failing
//!   closed on any residual mismatch.
//!
//! Strictly default-off (`--enable-experiment`, `alpha_spent = 0.0`, `teacher_calls = 0`,
//! `optimizer_updates = 0`, `public_checks_per_prompt = 0`, `ground_truth_peeking = false`,
//! `cross_arm_memoization = false`, CLI-only model/server/lockbox paths, zero host-local paths
//! or IPs in code or JSON output, strict GPU wall-clock budget `<= 1,450s` < `1,800s` dev cap).

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::cross_model_lockbox::{
    BlindZeroChkTask, DEV_GPU_HARD_CAP_SECS, ENVLAB_ZERO_CHK_SUBMISSION_SCHEMA, InklingCompleter,
    ModelTelemetry, Qwen3BatchCompleter, assert_writable_cross_model_out_path,
    build_python_synthesis_prompt, compile_sandboxed_python_ast, eval_sandboxed_python_ast,
    format_qwen3_python_chat_prompt, load_and_verify_stripped_zero_chk_tasks,
    run_python_sandbox_security_tests, split_rust_chat_prompt,
    verify_rust_python_boolean_cross_vm_parity,
};
#[cfg(feature = "cuda")]
use crate::cross_model_lockbox::{InklingHttpClient, Qwen3LiveBatchClient};
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::skill_cache::{
    LlmSolveOutput, SkillValue, assert_writable_skill_cache_dir, execute_bytecode,
    parse_llm_integer_answer, validate_preconditions,
};
use crate::tts_synthesis::{build_synthesis_chat_prompt, compile_dsl_to_bytecode};
use anyhow::{Context, Result, bail};
use rsi_compiler::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;

pub const SPEC_CANON_LOCKBOX_FORMAT: &str = "rwkv-clm-spec-canon-zero-chk-lockbox/1";
pub const SPEC_CANON_LOCKBOX_RESULTS_FILE: &str = "WAVE_X7_SPEC_CANON_RESULTS.json";
pub const DEFAULT_SPEC_CANON_RUN_ROOT: &str = "runs/wave-x7/20261128-spec-canon-run";
pub const DEFAULT_SPEC_CANON_LOCKBOX_ID: &str = "envlab-zero-chk-sym-lockbox-v3";
pub const DEFAULT_SPEC_CANON_MAX_NEW_TOKENS: usize = 480;
pub const DEFAULT_SPEC_IR_MAX_NEW_TOKENS: usize = 220;
pub const DEFAULT_SPEC_CANON_MAX_ROUNDS: usize = 2;
pub const DEFAULT_SPEC_CANON_WALL_CAP_SECS: f64 = 1450.0;
pub const DEFAULT_X7_INKLING_PARALLEL_SLOTS: usize = 4;
pub const DEFAULT_X7_QWEN3_BATCH_SIZE: usize = 8;

const MAX_SPEC_AST_NODES: usize = 512;
const MAX_SPEC_LOOP_BOUND: usize = 512;
const MAX_SPEC_FUEL: usize = 4096;

const SPEC_STOPS: [&str; 7] = [
    "END_SPEC",
    "```",
    "<|im_end|>",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nTarget query",
];

const SYNTH_STOPS: [&str; 7] = [
    "```",
    "<|im_end|>",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nTarget query",
];

const RAW_STOPS: [&str; 2] = ["\n\n", "User:"];

// ---------------------------------------------------------------------------
// Configuration & Default-Off Contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecCanonLockboxConfig {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub llama_url: Option<String>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub envlab_bin: Option<PathBuf>,
    pub population_dir: Option<PathBuf>,
    pub sealed_dir: Option<PathBuf>,
    pub lockbox_ledger: Option<PathBuf>,
    pub attempt_id: String,
    pub max_new_tokens: usize,
    pub spec_max_new_tokens: usize,
    pub max_rounds: usize,
    pub gpu_wall_cap_secs: f64,
    pub inkling_parallel_slots: usize,
    pub qwen3_batch_size: usize,
    pub envlab_commit: String,
    pub rsilab_commit: String,
    pub inkling_model_name: String,
    pub inkling_model_sha256: String,
    pub qwen3_model_name: String,
    pub qwen3_model_sha256: String,
}

impl Default for SpecCanonLockboxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_SPEC_CANON_RUN_ROOT),
            results_out: None,
            llama_url: None,
            qwen3_dir: None,
            max_qwen3_layers: None,
            require_cuda: true,
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            attempt_id: "wave-x7-spec-canon-zero-chk-lockbox-v3".into(),
            max_new_tokens: DEFAULT_SPEC_CANON_MAX_NEW_TOKENS,
            spec_max_new_tokens: DEFAULT_SPEC_IR_MAX_NEW_TOKENS,
            max_rounds: DEFAULT_SPEC_CANON_MAX_ROUNDS,
            gpu_wall_cap_secs: DEFAULT_SPEC_CANON_WALL_CAP_SECS,
            inkling_parallel_slots: DEFAULT_X7_INKLING_PARALLEL_SLOTS,
            qwen3_batch_size: DEFAULT_X7_QWEN3_BATCH_SIZE,
            envlab_commit: "unpinned".into(),
            rsilab_commit: "unpinned".into(),
            inkling_model_name: "Inkling-2-Mini-UD-Q4_K_M.gguf".into(),
            inkling_model_sha256:
                "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae".into(),
            qwen3_model_name: "Qwen/Qwen3-8B (BF16 safetensors)".into(),
            qwen3_model_sha256:
                "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": SPEC_CANON_LOCKBOX_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "inkling_calls": 0,
        "qwen3_calls": 0,
        "tasks_evaluated": 0,
        "message": "spec-canon-lockbox is strictly default-off; pass --enable-experiment to execute"
    }))
}

fn assert_no_host_or_ip_leaks(report: &Value, serialized: &str) -> Result<()> {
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

fn telemetry_to_json(t: &ModelTelemetry) -> Value {
    let prompt_tok_s = if t.prompt_ms > 0.0 {
        t.prompt_tokens as f64 / (t.prompt_ms / 1e3)
    } else {
        0.0
    };
    let decode_tok_s = if t.decode_ms > 0.0 {
        t.generated_tokens as f64 / (t.decode_ms / 1e3)
    } else {
        0.0
    };
    json!({
        "calls": t.calls,
        "prompt_tokens": t.prompt_tokens,
        "generated_tokens": t.generated_tokens,
        "prompt_ms": (t.prompt_ms * 100.0).round() / 100.0,
        "decode_ms": (t.decode_ms * 100.0).round() / 100.0,
        "wall_ms": (t.wall_ms * 100.0).round() / 100.0,
        "prompt_tok_s": (prompt_tok_s * 100.0).round() / 100.0,
        "decode_tok_s": (decode_tok_s * 100.0).round() / 100.0,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust Canonical Spec-IR Parser & Deterministic Trace Evaluator (3rd VM!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecIrError {
    pub stage: &'static str,
    pub msg: String,
}

impl SpecIrError {
    fn compile(msg: impl Into<String>) -> Self {
        Self {
            stage: "compile",
            msg: msg.into(),
        }
    }
    fn runtime(msg: impl Into<String>) -> Self {
        Self {
            stage: "runtime",
            msg: msg.into(),
        }
    }
}

impl std::fmt::Display for SpecIrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[spec-ir:{}] {}", self.stage, self.msg)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SpecTok {
    Ident(String),
    Int(i64),
    Plus,
    Minus,
    Star,
    Div,
    Percent,
    PlusEq,
    MinusEq,
    StarEq,
    DivEq,
    PercentEq,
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
    LParen,
    RParen,
    Comma,
    Semi,
    Colon,
    DotDot,
    Eof,
}

#[derive(Debug, Clone, Copy)]
enum SpecBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Debug, Clone, Copy)]
enum SpecCmpOp {
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone)]
enum SpecExpr {
    Int(i64),
    Var(String),
    UnaryNeg(Box<SpecExpr>),
    UnaryNot(Box<SpecExpr>),
    BinOp(SpecBinOp, Box<SpecExpr>, Box<SpecExpr>),
    Compare {
        first: Box<SpecExpr>,
        rest: Vec<(SpecCmpOp, SpecExpr)>,
    },
    BoolAnd(Vec<SpecExpr>),
    BoolOr(Vec<SpecExpr>),
    Call {
        func: String,
        args: Vec<SpecExpr>,
    },
}

#[derive(Debug, Clone)]
enum SpecStmt {
    Noop,
    Assign { target: String, value: SpecExpr },
    AugAssign {
        target: String,
        op: SpecBinOp,
        value: SpecExpr,
    },
    Return(SpecExpr),
}

#[derive(Debug, Clone)]
struct SpecGuardedBranch {
    cond: Option<SpecExpr>, // None => ELSE
    stmts: Vec<SpecStmt>,
}

#[derive(Debug, Clone)]
struct SpecLoopBlock {
    var: String,
    start: SpecExpr,
    end: SpecExpr,
    pre: Vec<SpecStmt>,
    rule_groups: Vec<Vec<SpecGuardedBranch>>,
    post: Vec<SpecStmt>,
}

#[derive(Debug, Clone)]
pub struct CanonicalSpecIr {
    pub params: Vec<String>,
    pub normalized_text: String,
    init: Vec<SpecStmt>,
    loop_block: Option<SpecLoopBlock>,
    final_branches: Vec<SpecGuardedBranch>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecStepTrace {
    pub iter_idx: i64,
    pub fired_rules: Vec<Option<usize>>,
    pub after_pre: BTreeMap<String, i64>,
    pub after_rules: BTreeMap<String, i64>,
    pub after_post: BTreeMap<String, i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecExecTrace {
    pub return_value: i64,
    pub final_branch_idx: Option<usize>,
    pub steps: Vec<SpecStepTrace>,
}

pub fn extract_spec_ir_source(raw: &str) -> String {
    let mut txt = raw.replace('\r', "");
    // Strip leading markdown fence if present
    let trimmed = txt.trim_start();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after = rest.split_once('\n').map(|(_, b)| b).unwrap_or("");
        txt = after.to_string();
    }
    if let Some(pos) = txt.find("```") {
        txt.truncate(pos);
    }
    if let Some(pos) = txt.find("END_SPEC") {
        txt.truncate(pos);
    }
    let clean = txt.trim();
    if clean.is_empty() {
        return String::new();
    }
    let upper = clean.to_ascii_uppercase();
    if upper.starts_with("SPEC_IR:") {
        clean[8..].trim().to_string()
    } else if upper.starts_with("INIT:")
        || upper.starts_with("LOOP ")
        || upper.starts_with("FINAL")
    {
        clean.to_string()
    } else {
        // Model continued right after prefilled `SPEC_IR:\nINIT: `
        format!("INIT: {clean}")
    }
}

fn tokenize_spec_fragment(src: &str) -> std::result::Result<Vec<SpecTok>, SpecIrError> {
    let bytes = src.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'#' {
            break;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            // Reject float literals like 1.5, but allow range `0..steps`!
            if i < bytes.len()
                && ((bytes[i] == b'.' && !(i + 1 < bytes.len() && bytes[i + 1] == b'.'))
                    || bytes[i] == b'e'
                    || bytes[i] == b'E')
            {
                return Err(SpecIrError::compile("float literal forbidden in Spec-IR"));
            }
            let v = src[start..i]
                .parse::<i64>()
                .map_err(|_| SpecIrError::compile("integer literal out of i64 range"))?;
            toks.push(SpecTok::Int(v));
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &src[start..i];
            if ident.starts_with("__") {
                return Err(SpecIrError::compile(format!(
                    "dunder identifier forbidden: `{ident}`"
                )));
            }
            if matches!(
                ident.to_ascii_lowercase().as_str(),
                "import"
                    | "eval"
                    | "exec"
                    | "class"
                    | "lambda"
                    | "while"
                    | "try"
                    | "except"
                    | "def"
                    | "fn"
                    | "unsafe"
            ) {
                return Err(SpecIrError::compile(format!(
                    "forbidden keyword `{ident}` in Spec-IR"
                )));
            }
            toks.push(SpecTok::Ident(ident.to_string()));
            continue;
        }
        match b {
            b'+' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(SpecTok::PlusEq);
                    i += 2;
                } else {
                    toks.push(SpecTok::Plus);
                    i += 1;
                }
            }
            b'-' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(SpecTok::MinusEq);
                    i += 2;
                } else {
                    toks.push(SpecTok::Minus);
                    i += 1;
                }
            }
            b'*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    return Err(SpecIrError::compile("exponentiation `**` forbidden"));
                } else if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(SpecTok::StarEq);
                    i += 2;
                } else {
                    toks.push(SpecTok::Star);
                    i += 1;
                }
            }
            b'/' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    if i + 2 < bytes.len() && bytes[i + 2] == b'=' {
                        toks.push(SpecTok::DivEq);
                        i += 3;
                    } else {
                        toks.push(SpecTok::Div);
                        i += 2;
                    }
                } else if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(SpecTok::DivEq);
                    i += 2;
                } else {
                    toks.push(SpecTok::Div);
                    i += 1;
                }
            }
            b'%' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(SpecTok::PercentEq);
                    i += 2;
                } else {
                    toks.push(SpecTok::Percent);
                    i += 1;
                }
            }
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(SpecTok::EqEq);
                    i += 2;
                } else {
                    toks.push(SpecTok::Eq);
                    i += 1;
                }
            }
            b'!' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(SpecTok::Neq);
                    i += 2;
                } else {
                    toks.push(SpecTok::Bang);
                    i += 1;
                }
            }
            b'&' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'&' {
                    toks.push(SpecTok::AndAnd);
                    i += 2;
                } else {
                    return Err(SpecIrError::compile("single `&` forbidden (use `and`/`&&`)"));
                }
            }
            b'|' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'|' {
                    toks.push(SpecTok::OrOr);
                    i += 2;
                } else {
                    return Err(SpecIrError::compile("single `|` forbidden (use `or`/`||`)"));
                }
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(SpecTok::Le);
                    i += 2;
                } else {
                    toks.push(SpecTok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(SpecTok::Ge);
                    i += 2;
                } else {
                    toks.push(SpecTok::Gt);
                    i += 1;
                }
            }
            b'(' => {
                toks.push(SpecTok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(SpecTok::RParen);
                i += 1;
            }
            b',' => {
                toks.push(SpecTok::Comma);
                i += 1;
            }
            b';' => {
                toks.push(SpecTok::Semi);
                i += 1;
            }
            b':' => {
                toks.push(SpecTok::Colon);
                i += 1;
            }
            b'.' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'.' {
                    toks.push(SpecTok::DotDot);
                    i += 2;
                } else {
                    return Err(SpecIrError::compile("unexpected `.` in Spec-IR"));
                }
            }
            b'\'' | b'"' => {
                return Err(SpecIrError::compile("string literal forbidden in Spec-IR"));
            }
            _ => {
                return Err(SpecIrError::compile(format!(
                    "forbidden character {:?} in Spec-IR",
                    b as char
                )));
            }
        }
    }
    toks.push(SpecTok::Eof);
    Ok(toks)
}

struct SpecExprParser {
    toks: Vec<SpecTok>,
    pos: usize,
    nodes: usize,
}

impl SpecExprParser {
    fn new(toks: Vec<SpecTok>, nodes: usize) -> Self {
        Self { toks, pos: 0, nodes }
    }

    fn bump(&mut self) -> std::result::Result<(), SpecIrError> {
        self.nodes += 1;
        if self.nodes > MAX_SPEC_AST_NODES {
            return Err(SpecIrError::compile(format!(
                "Spec-IR AST exceeds max nodes ({MAX_SPEC_AST_NODES})"
            )));
        }
        Ok(())
    }

    fn peek(&self) -> &SpecTok {
        self.toks.get(self.pos).unwrap_or(&SpecTok::Eof)
    }

    fn next(&mut self) -> SpecTok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn is_kw_ci(&self, kw: &str) -> bool {
        matches!(self.peek(), SpecTok::Ident(s) if s.eq_ignore_ascii_case(kw))
    }

    fn expect(&mut self, want: &SpecTok) -> std::result::Result<(), SpecIrError> {
        let got = self.next();
        if &got == want {
            Ok(())
        } else {
            Err(SpecIrError::compile(format!(
                "expected {want:?}, got {got:?}"
            )))
        }
    }

    fn parse_stmt_list(&mut self) -> std::result::Result<Vec<SpecStmt>, SpecIrError> {
        let mut out = Vec::new();
        while !matches!(self.peek(), SpecTok::Eof) {
            if matches!(self.peek(), SpecTok::Semi) {
                self.next();
                continue;
            }
            out.push(self.parse_stmt()?);
            if matches!(self.peek(), SpecTok::Semi) {
                self.next();
            } else if matches!(self.peek(), SpecTok::Comma) {
                // Allow comma-separated assignments like `a = 1, b = 2`
                self.next();
            } else if !matches!(self.peek(), SpecTok::Eof) {
                return Err(SpecIrError::compile(format!(
                    "expected `;` or end of line, got {:?}",
                    self.peek()
                )));
            }
        }
        Ok(out)
    }

    fn parse_stmt(&mut self) -> std::result::Result<SpecStmt, SpecIrError> {
        self.bump()?;
        if self.is_kw_ci("none") || self.is_kw_ci("pass") || self.is_kw_ci("noop") {
            self.next();
            return Ok(SpecStmt::Noop);
        }
        if self.is_kw_ci("return") {
            self.next();
            let expr = self.parse_expr()?;
            return Ok(SpecStmt::Return(expr));
        }
        // Optional `let` or `set` prefix
        if self.is_kw_ci("let") || self.is_kw_ci("set") {
            self.next();
        }
        let target = match self.next() {
            SpecTok::Ident(name) => name,
            other => {
                return Err(SpecIrError::compile(format!(
                    "expected assignment target or RETURN, got {other:?}"
                )));
            }
        };
        match self.peek() {
            SpecTok::Eq => {
                self.next();
                let value = self.parse_expr()?;
                Ok(SpecStmt::Assign { target, value })
            }
            SpecTok::PlusEq
            | SpecTok::MinusEq
            | SpecTok::StarEq
            | SpecTok::DivEq
            | SpecTok::PercentEq => {
                let op = match self.next() {
                    SpecTok::PlusEq => SpecBinOp::Add,
                    SpecTok::MinusEq => SpecBinOp::Sub,
                    SpecTok::StarEq => SpecBinOp::Mul,
                    SpecTok::DivEq => SpecBinOp::Div,
                    SpecTok::PercentEq => SpecBinOp::Mod,
                    _ => unreachable!(),
                };
                let value = self.parse_expr()?;
                Ok(SpecStmt::AugAssign { target, op, value })
            }
            other => Err(SpecIrError::compile(format!(
                "expected `=` after `{target}`, got {other:?}"
            ))),
        }
    }

    fn parse_expr(&mut self) -> std::result::Result<SpecExpr, SpecIrError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> std::result::Result<SpecExpr, SpecIrError> {
        let first = self.parse_and()?;
        if !self.is_kw_ci("or") && !matches!(self.peek(), SpecTok::OrOr) {
            return Ok(first);
        }
        let mut vals = vec![first];
        while self.is_kw_ci("or") || matches!(self.peek(), SpecTok::OrOr) {
            self.bump()?;
            self.next();
            vals.push(self.parse_and()?);
        }
        Ok(SpecExpr::BoolOr(vals))
    }

    fn parse_and(&mut self) -> std::result::Result<SpecExpr, SpecIrError> {
        let first = self.parse_not()?;
        if !self.is_kw_ci("and") && !matches!(self.peek(), SpecTok::AndAnd) {
            return Ok(first);
        }
        let mut vals = vec![first];
        while self.is_kw_ci("and") || matches!(self.peek(), SpecTok::AndAnd) {
            self.bump()?;
            self.next();
            vals.push(self.parse_not()?);
        }
        Ok(SpecExpr::BoolAnd(vals))
    }

    fn parse_not(&mut self) -> std::result::Result<SpecExpr, SpecIrError> {
        if self.is_kw_ci("not") || matches!(self.peek(), SpecTok::Bang) {
            self.bump()?;
            self.next();
            let inner = self.parse_not()?;
            Ok(SpecExpr::UnaryNot(Box::new(inner)))
        } else {
            self.parse_cmp()
        }
    }

    fn parse_cmp(&mut self) -> std::result::Result<SpecExpr, SpecIrError> {
        let first = self.parse_add()?;
        let mut rest = Vec::new();
        loop {
            let op = match self.peek() {
                SpecTok::EqEq => SpecCmpOp::Eq,
                SpecTok::Neq => SpecCmpOp::Neq,
                SpecTok::Lt => SpecCmpOp::Lt,
                SpecTok::Le => SpecCmpOp::Le,
                SpecTok::Gt => SpecCmpOp::Gt,
                SpecTok::Ge => SpecCmpOp::Ge,
                _ => break,
            };
            self.bump()?;
            self.next();
            let rhs = self.parse_add()?;
            rest.push((op, rhs));
        }
        if rest.is_empty() {
            Ok(first)
        } else {
            Ok(SpecExpr::Compare {
                first: Box::new(first),
                rest,
            })
        }
    }

    fn parse_add(&mut self) -> std::result::Result<SpecExpr, SpecIrError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                SpecTok::Plus => SpecBinOp::Add,
                SpecTok::Minus => SpecBinOp::Sub,
                _ => break,
            };
            self.bump()?;
            self.next();
            let rhs = self.parse_mul()?;
            lhs = SpecExpr::BinOp(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> std::result::Result<SpecExpr, SpecIrError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                SpecTok::Star => SpecBinOp::Mul,
                SpecTok::Div => SpecBinOp::Div,
                SpecTok::Percent => SpecBinOp::Mod,
                _ => break,
            };
            self.bump()?;
            self.next();
            let rhs = self.parse_unary()?;
            lhs = SpecExpr::BinOp(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> std::result::Result<SpecExpr, SpecIrError> {
        match self.peek() {
            SpecTok::Plus => {
                self.bump()?;
                self.next();
                self.parse_unary()
            }
            SpecTok::Minus => {
                self.bump()?;
                self.next();
                Ok(SpecExpr::UnaryNeg(Box::new(self.parse_unary()?)))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> std::result::Result<SpecExpr, SpecIrError> {
        self.bump()?;
        match self.peek().clone() {
            SpecTok::Int(v) => {
                self.next();
                Ok(SpecExpr::Int(v))
            }
            SpecTok::Ident(name) => {
                self.next();
                if matches!(self.peek(), SpecTok::LParen) {
                    let lower = name.to_ascii_lowercase();
                    if lower != "min" && lower != "max" && lower != "clamp" {
                        return Err(SpecIrError::compile(format!(
                            "forbidden call `{name}` in Spec-IR (only min/max/clamp allowed)"
                        )));
                    }
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), SpecTok::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), SpecTok::Comma) {
                                self.next();
                                if matches!(self.peek(), SpecTok::RParen) {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&SpecTok::RParen)?;
                    if lower == "clamp" && args.len() != 3 {
                        return Err(SpecIrError::compile("clamp(x, lo, hi) requires 3 args"));
                    }
                    if (lower == "min" || lower == "max") && args.len() < 2 {
                        return Err(SpecIrError::compile(format!(
                            "`{lower}` requires >= 2 args"
                        )));
                    }
                    Ok(SpecExpr::Call { func: lower, args })
                } else {
                    Ok(SpecExpr::Var(name))
                }
            }
            SpecTok::LParen => {
                self.next();
                let inner = self.parse_expr()?;
                self.expect(&SpecTok::RParen)?;
                Ok(inner)
            }
            other => Err(SpecIrError::compile(format!(
                "unexpected token in Spec-IR expression: {other:?}"
            ))),
        }
    }
}

fn strip_optional_label<'a>(line: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    let trimmed = line.trim();
    let upper = trimmed.to_ascii_uppercase();
    for &p in prefixes {
        if upper.starts_with(p) {
            let rest = &trimmed[p.len()..];
            // Accept `RULE:` or `RULE 1:` or `RULE 1a:`
            if let Some(colon_idx) = rest.find(':') {
                let tag = rest[..colon_idx].trim();
                if tag.is_empty()
                    || tag
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                {
                    return Some(rest[colon_idx + 1..].trim());
                }
            }
        }
    }
    None
}

fn split_cond_and_body(text: &str) -> std::result::Result<(String, String), SpecIrError> {
    // Split on top-level `THEN` (case-insensitive word boundary) or `:`!
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b':' if depth == 0 => {
                return Ok((
                    text[..i].trim().to_string(),
                    text[i + 1..].trim().to_string(),
                ));
            }
            _ if depth == 0 => {
                if i + 4 <= bytes.len()
                    && text[i..i + 4].eq_ignore_ascii_case("THEN")
                    && (i == 0
                        || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
                    && (i + 4 == bytes.len()
                        || !(bytes[i + 4].is_ascii_alphanumeric() || bytes[i + 4] == b'_'))
                {
                    return Ok((
                        text[..i].trim().to_string(),
                        text[i + 4..].trim().to_string(),
                    ));
                }
            }
            _ => {}
        }
        i += 1;
    }
    Err(SpecIrError::compile(format!(
        "guarded rule missing `THEN` or `:` separator: `{text}`"
    )))
}

fn parse_guarded_clause(
    clause_raw: &str,
    nodes: &mut usize,
) -> std::result::Result<(bool, SpecGuardedBranch), SpecIrError> {
    // Returns `(is_new_if, branch)` where `is_new_if = true` for `IF ...`, false for `ELIF`/`ELSE`.
    let trimmed = clause_raw.trim().trim_end_matches('.');
    let upper = trimmed.to_ascii_uppercase();
    if upper.starts_with("ELSE IF ") || upper.starts_with("ELSE IF(") {
        let rest = trimmed[7..].trim();
        let (cond_s, body_s) = split_cond_and_body(rest)?;
        let cond = parse_single_expr(&cond_s, nodes)?;
        let stmts = parse_stmts_str(&body_s, nodes)?;
        Ok((
            false,
            SpecGuardedBranch {
                cond: Some(cond),
                stmts,
            },
        ))
    } else if upper.starts_with("ELIF ") || upper.starts_with("ELIF(") {
        let rest = trimmed[4..].trim();
        let (cond_s, body_s) = split_cond_and_body(rest)?;
        let cond = parse_single_expr(&cond_s, nodes)?;
        let stmts = parse_stmts_str(&body_s, nodes)?;
        Ok((
            false,
            SpecGuardedBranch {
                cond: Some(cond),
                stmts,
            },
        ))
    } else if upper.starts_with("IF ") || upper.starts_with("IF(") {
        let rest = trimmed[2..].trim();
        let (cond_s, body_s) = split_cond_and_body(rest)?;
        let cond = parse_single_expr(&cond_s, nodes)?;
        let stmts = parse_stmts_str(&body_s, nodes)?;
        Ok((
            true,
            SpecGuardedBranch {
                cond: Some(cond),
                stmts,
            },
        ))
    } else if upper == "ELSE" || upper.starts_with("ELSE ") || upper.starts_with("ELSE:") {
        let mut rest = trimmed[4..].trim();
        if let Some(after_colon) = rest.strip_prefix(':') {
            rest = after_colon.trim();
        } else if rest.len() >= 4
            && rest[..4].eq_ignore_ascii_case("THEN")
            && (rest.len() == 4 || rest.as_bytes()[4].is_ascii_whitespace())
        {
            rest = rest[4..].trim();
        }
        let stmts = parse_stmts_str(rest, nodes)?;
        Ok((false, SpecGuardedBranch { cond: None, stmts }))
    } else {
        // Unconditional statement(s) treated as ELSE / always-fire
        let stmts = parse_stmts_str(trimmed, nodes)?;
        Ok((false, SpecGuardedBranch { cond: None, stmts }))
    }
}

fn parse_single_expr(s: &str, nodes: &mut usize) -> std::result::Result<SpecExpr, SpecIrError> {
    let clean = s.trim().trim_end_matches('.');
    let toks = tokenize_spec_fragment(clean)?;
    let mut p = SpecExprParser::new(toks, *nodes);
    let e = p.parse_expr()?;
    if !matches!(p.peek(), SpecTok::Eof) {
        return Err(SpecIrError::compile(format!(
            "trailing tokens in expression `{clean}`: {:?}",
            p.peek()
        )));
    }
    *nodes = p.nodes;
    Ok(e)
}

fn parse_stmts_str(s: &str, nodes: &mut usize) -> std::result::Result<Vec<SpecStmt>, SpecIrError> {
    let clean = s.trim().trim_end_matches('.');
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    let toks = tokenize_spec_fragment(clean)?;
    let mut p = SpecExprParser::new(toks, *nodes);
    let stmts = p.parse_stmt_list()?;
    *nodes = p.nodes;
    Ok(stmts)
}

fn parse_loop_header(
    line: &str,
    nodes: &mut usize,
) -> std::result::Result<(String, SpecExpr, SpecExpr), SpecIrError> {
    // Accepts: `LOOP i = 0..steps:`, `LOOP i in 0..steps`, `LOOP i = 0..steps`
    let rest = line.trim()[4..].trim().trim_end_matches(':').trim();
    let toks = tokenize_spec_fragment(rest)?;
    let mut p = SpecExprParser::new(toks, *nodes);
    let var = match p.next() {
        SpecTok::Ident(v) => v,
        other => {
            return Err(SpecIrError::compile(format!(
                "expected loop variable after LOOP, got {other:?}"
            )));
        }
    };
    if matches!(p.peek(), SpecTok::Eq) || p.is_kw_ci("in") {
        p.next();
    } else {
        return Err(SpecIrError::compile(format!(
            "expected `=` or `in` in LOOP header `{line}`"
        )));
    }
    let start = p.parse_expr()?;
    p.expect(&SpecTok::DotDot)?;
    let end = p.parse_expr()?;
    if !matches!(p.peek(), SpecTok::Eof) {
        return Err(SpecIrError::compile(format!(
            "trailing tokens in LOOP header `{line}`: {:?}",
            p.peek()
        )));
    }
    *nodes = p.nodes;
    Ok((var, start, end))
}

pub fn compile_canonical_spec_ir(
    raw_src: &str,
    expected_params: &[String],
) -> std::result::Result<CanonicalSpecIr, SpecIrError> {
    let extracted = extract_spec_ir_source(raw_src);
    if extracted.is_empty() {
        return Err(SpecIrError::compile("empty Spec-IR"));
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Init,
        LoopPre,
        LoopRules,
        LoopPost,
        Final,
    }

    let mut section = Section::Init;
    let mut nodes = 0usize;
    let mut init: Vec<SpecStmt> = Vec::new();
    let mut loop_block: Option<SpecLoopBlock> = None;
    let mut final_branches: Vec<SpecGuardedBranch> = Vec::new();
    let mut norm_lines: Vec<String> = Vec::new();

    for raw_line in extracted.lines() {
        let mut line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        // Strip leading `- ` bullet if model accidentally prefixed bullets
        if let Some(rest) = line.strip_prefix("- ") {
            line = rest.trim();
        }
        let upper = line.to_ascii_uppercase();
        if upper == "SPEC_IR:" || upper == "END_SPEC" || upper == "END_LOOP" {
            if upper == "END_SPEC" {
                break;
            }
            continue;
        }
        norm_lines.push(line.to_string());

        if let Some(rest) = strip_optional_label(line, &["INIT"]) {
            section = Section::Init;
            init.extend(parse_stmts_str(rest, &mut nodes)?);
            continue;
        }
        if upper.starts_with("LOOP ") {
            if loop_block.is_some() {
                return Err(SpecIrError::compile(
                    "multiple LOOP blocks unsupported in flat Canonical Spec-IR",
                ));
            }
            let (var, start, end) = parse_loop_header(line, &mut nodes)?;
            loop_block = Some(SpecLoopBlock {
                var,
                start,
                end,
                pre: Vec::new(),
                rule_groups: Vec::new(),
                post: Vec::new(),
            });
            section = Section::LoopPre;
            continue;
        }
        if let Some(rest) = strip_optional_label(line, &["PRE"]) {
            let lb = loop_block
                .as_mut()
                .ok_or_else(|| SpecIrError::compile("PRE section appeared before LOOP"))?;
            section = Section::LoopPre;
            lb.pre.extend(parse_stmts_str(rest, &mut nodes)?);
            continue;
        }
        if let Some(rest) = strip_optional_label(line, &["POST"]) {
            let lb = loop_block
                .as_mut()
                .ok_or_else(|| SpecIrError::compile("POST section appeared before LOOP"))?;
            section = Section::LoopPost;
            lb.post.extend(parse_stmts_str(rest, &mut nodes)?);
            continue;
        }
        if let Some(rest) = strip_optional_label(line, &["FINAL"]) {
            section = Section::Final;
            if !rest.is_empty() {
                let (_, br) = parse_guarded_clause(rest, &mut nodes)?;
                final_branches.push(br);
            }
            continue;
        }
        if let Some(rest) = strip_optional_label(line, &["RULE", "STEP"]) {
            if section == Section::Final {
                let (_, br) = parse_guarded_clause(rest, &mut nodes)?;
                final_branches.push(br);
            } else {
                let lb = loop_block
                    .as_mut()
                    .ok_or_else(|| SpecIrError::compile("RULE appeared before LOOP"))?;
                section = Section::LoopRules;
                let (is_new_if, br) = parse_guarded_clause(rest, &mut nodes)?;
                if is_new_if || lb.rule_groups.is_empty() {
                    lb.rule_groups.push(vec![br]);
                } else {
                    lb.rule_groups.last_mut().unwrap().push(br);
                }
            }
            continue;
        }

        // Unlabeled continuation line
        let starts_guard = upper.starts_with("IF ")
            || upper.starts_with("IF(")
            || upper.starts_with("ELIF ")
            || upper.starts_with("ELIF(")
            || upper.starts_with("ELSE IF ")
            || upper.starts_with("ELSE ")
            || upper.starts_with("ELSE:");
        match section {
            Section::Init => {
                if starts_guard || upper.starts_with("RETURN ") {
                    section = Section::Final;
                    let (_, br) = parse_guarded_clause(line, &mut nodes)?;
                    final_branches.push(br);
                } else {
                    init.extend(parse_stmts_str(line, &mut nodes)?);
                }
            }
            Section::LoopPre => {
                let lb = loop_block.as_mut().unwrap();
                if starts_guard {
                    section = Section::LoopRules;
                    let (is_new_if, br) = parse_guarded_clause(line, &mut nodes)?;
                    if is_new_if || lb.rule_groups.is_empty() {
                        lb.rule_groups.push(vec![br]);
                    } else {
                        lb.rule_groups.last_mut().unwrap().push(br);
                    }
                } else {
                    lb.pre.extend(parse_stmts_str(line, &mut nodes)?);
                }
            }
            Section::LoopRules => {
                let lb = loop_block.as_mut().unwrap();
                if starts_guard {
                    let (is_new_if, br) = parse_guarded_clause(line, &mut nodes)?;
                    if is_new_if || lb.rule_groups.is_empty() {
                        lb.rule_groups.push(vec![br]);
                    } else {
                        lb.rule_groups.last_mut().unwrap().push(br);
                    }
                } else {
                    lb.post.extend(parse_stmts_str(line, &mut nodes)?);
                    section = Section::LoopPost;
                }
            }
            Section::LoopPost => {
                if starts_guard || upper.starts_with("RETURN ") {
                    section = Section::Final;
                    let (_, br) = parse_guarded_clause(line, &mut nodes)?;
                    final_branches.push(br);
                } else {
                    let lb = loop_block.as_mut().unwrap();
                    lb.post.extend(parse_stmts_str(line, &mut nodes)?);
                }
            }
            Section::Final => {
                let (_, br) = parse_guarded_clause(line, &mut nodes)?;
                final_branches.push(br);
            }
        }
    }

    if final_branches.is_empty() {
        return Err(SpecIrError::compile(
            "Spec-IR missing FINAL return rule(s)",
        ));
    }

    Ok(CanonicalSpecIr {
        params: expected_params.to_vec(),
        normalized_text: norm_lines.join("\n"),
        init,
        loop_block,
        final_branches,
    })
}

#[derive(Debug, Clone, Copy)]
enum SpecVal {
    Int(i64),
    Bool(bool),
}

impl SpecVal {
    fn as_int(self) -> std::result::Result<i64, SpecIrError> {
        match self {
            SpecVal::Int(v) => Ok(v),
            SpecVal::Bool(_) => Err(SpecIrError::runtime("expected integer, got bool")),
        }
    }
    fn is_truthy(self) -> bool {
        match self {
            SpecVal::Bool(b) => b,
            SpecVal::Int(v) => v != 0,
        }
    }
}

fn spec_floor_div(a: i64, b: i64) -> std::result::Result<i64, SpecIrError> {
    if b == 0 {
        return Err(SpecIrError::runtime("division by zero"));
    }
    let q = a
        .checked_div(b)
        .ok_or_else(|| SpecIrError::runtime("int64 overflow"))?;
    let r = a
        .checked_rem(b)
        .ok_or_else(|| SpecIrError::runtime("int64 overflow"))?;
    if r != 0 && ((r < 0) != (b < 0)) {
        q.checked_sub(1)
            .ok_or_else(|| SpecIrError::runtime("int64 overflow"))
    } else {
        Ok(q)
    }
}

fn spec_floor_mod(a: i64, b: i64) -> std::result::Result<i64, SpecIrError> {
    if b == 0 {
        return Err(SpecIrError::runtime("modulo by zero"));
    }
    let q = spec_floor_div(a, b)?;
    let qb = q
        .checked_mul(b)
        .ok_or_else(|| SpecIrError::runtime("int64 overflow"))?;
    a.checked_sub(qb)
        .ok_or_else(|| SpecIrError::runtime("int64 overflow"))
}

struct SpecEvalCtx {
    env: BTreeMap<String, i64>,
    param_set: BTreeSet<String>,
    fuel: usize,
}

impl SpecEvalCtx {
    fn tick(&mut self) -> std::result::Result<(), SpecIrError> {
        if self.fuel == 0 {
            return Err(SpecIrError::runtime("Spec-IR fuel exhausted"));
        }
        self.fuel -= 1;
        Ok(())
    }

    fn state_snapshot(&self) -> BTreeMap<String, i64> {
        self.env
            .iter()
            .filter(|(k, _)| !self.param_set.contains(k.as_str()))
            .map(|(k, &v)| (k.clone(), v))
            .collect()
    }

    fn eval_expr(&mut self, expr: &SpecExpr) -> std::result::Result<SpecVal, SpecIrError> {
        self.tick()?;
        match expr {
            SpecExpr::Int(v) => Ok(SpecVal::Int(*v)),
            SpecExpr::Var(name) => self
                .env
                .get(name)
                .copied()
                .map(SpecVal::Int)
                .ok_or_else(|| SpecIrError::runtime(format!("undefined variable `{name}`"))),
            SpecExpr::UnaryNeg(inner) => {
                let v = self.eval_expr(inner)?.as_int()?;
                v.checked_neg()
                    .map(SpecVal::Int)
                    .ok_or_else(|| SpecIrError::runtime("int64 overflow"))
            }
            SpecExpr::UnaryNot(inner) => Ok(SpecVal::Bool(!self.eval_expr(inner)?.is_truthy())),
            SpecExpr::BinOp(op, lhs, rhs) => {
                let l = self.eval_expr(lhs)?.as_int()?;
                let r = self.eval_expr(rhs)?.as_int()?;
                let res = match op {
                    SpecBinOp::Add => l
                        .checked_add(r)
                        .ok_or_else(|| SpecIrError::runtime("int64 overflow"))?,
                    SpecBinOp::Sub => l
                        .checked_sub(r)
                        .ok_or_else(|| SpecIrError::runtime("int64 overflow"))?,
                    SpecBinOp::Mul => l
                        .checked_mul(r)
                        .ok_or_else(|| SpecIrError::runtime("int64 overflow"))?,
                    SpecBinOp::Div => spec_floor_div(l, r)?,
                    SpecBinOp::Mod => spec_floor_mod(l, r)?,
                };
                Ok(SpecVal::Int(res))
            }
            SpecExpr::Compare { first, rest } => {
                let mut left = self.eval_expr(first)?.as_int()?;
                for (op, rhs_expr) in rest {
                    let right = self.eval_expr(rhs_expr)?.as_int()?;
                    let ok = match op {
                        SpecCmpOp::Eq => left == right,
                        SpecCmpOp::Neq => left != right,
                        SpecCmpOp::Lt => left < right,
                        SpecCmpOp::Le => left <= right,
                        SpecCmpOp::Gt => left > right,
                        SpecCmpOp::Ge => left >= right,
                    };
                    if !ok {
                        return Ok(SpecVal::Bool(false));
                    }
                    left = right;
                }
                Ok(SpecVal::Bool(true))
            }
            SpecExpr::BoolAnd(xs) => {
                for x in xs {
                    if !self.eval_expr(x)?.is_truthy() {
                        return Ok(SpecVal::Bool(false));
                    }
                }
                Ok(SpecVal::Bool(true))
            }
            SpecExpr::BoolOr(xs) => {
                for x in xs {
                    if self.eval_expr(x)?.is_truthy() {
                        return Ok(SpecVal::Bool(true));
                    }
                }
                Ok(SpecVal::Bool(false))
            }
            SpecExpr::Call { func, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.eval_expr(a)?.as_int()?);
                }
                let out = match func.as_str() {
                    "min" => vals.into_iter().min().unwrap(),
                    "max" => vals.into_iter().max().unwrap(),
                    "clamp" => vals[0].max(vals[1]).min(vals[2]),
                    other => {
                        return Err(SpecIrError::runtime(format!("unexpected call `{other}`")));
                    }
                };
                Ok(SpecVal::Int(out))
            }
        }
    }

    fn exec_stmts(
        &mut self,
        stmts: &[SpecStmt],
    ) -> std::result::Result<Option<i64>, SpecIrError> {
        for stmt in stmts {
            self.tick()?;
            match stmt {
                SpecStmt::Noop => {}
                SpecStmt::Assign { target, value } => {
                    let v = self.eval_expr(value)?.as_int()?;
                    self.env.insert(target.clone(), v);
                }
                SpecStmt::AugAssign { target, op, value } => {
                    let cur = self.env.get(target).copied().ok_or_else(|| {
                        SpecIrError::runtime(format!("undefined variable `{target}`"))
                    })?;
                    let rhs = self.eval_expr(value)?.as_int()?;
                    let next = match op {
                        SpecBinOp::Add => cur
                            .checked_add(rhs)
                            .ok_or_else(|| SpecIrError::runtime("int64 overflow"))?,
                        SpecBinOp::Sub => cur
                            .checked_sub(rhs)
                            .ok_or_else(|| SpecIrError::runtime("int64 overflow"))?,
                        SpecBinOp::Mul => cur
                            .checked_mul(rhs)
                            .ok_or_else(|| SpecIrError::runtime("int64 overflow"))?,
                        SpecBinOp::Div => spec_floor_div(cur, rhs)?,
                        SpecBinOp::Mod => spec_floor_mod(cur, rhs)?,
                    };
                    self.env.insert(target.clone(), next);
                }
                SpecStmt::Return(expr) => {
                    return Ok(Some(self.eval_expr(expr)?.as_int()?));
                }
            }
        }
        Ok(None)
    }
}

pub fn eval_canonical_spec_ir(
    ir: &CanonicalSpecIr,
    args: &[i64],
) -> std::result::Result<SpecExecTrace, SpecIrError> {
    if args.len() != ir.params.len() {
        return Err(SpecIrError::runtime("argument count mismatch"));
    }
    let mut env = BTreeMap::new();
    let mut param_set = BTreeSet::new();
    for (k, &v) in ir.params.iter().zip(args.iter()) {
        env.insert(k.clone(), v);
        param_set.insert(k.clone());
    }
    let mut ctx = SpecEvalCtx {
        env,
        param_set,
        fuel: MAX_SPEC_FUEL,
    };

    if let Some(ret) = ctx.exec_stmts(&ir.init)? {
        return Ok(SpecExecTrace {
            return_value: ret,
            final_branch_idx: None,
            steps: Vec::new(),
        });
    }

    let mut steps = Vec::new();
    if let Some(ref lb) = ir.loop_block {
        let start = ctx.eval_expr(&lb.start)?.as_int()?;
        let end = ctx.eval_expr(&lb.end)?.as_int()?;
        if end < start {
            // Zero iterations
        } else {
            let count = (end - start) as usize;
            if count > MAX_SPEC_LOOP_BOUND {
                return Err(SpecIrError::runtime(format!(
                    "loop bound {count} exceeds cap {MAX_SPEC_LOOP_BOUND}"
                )));
            }
            for cur in start..end {
                ctx.tick()?;
                ctx.env.insert(lb.var.clone(), cur);
                if let Some(ret) = ctx.exec_stmts(&lb.pre)? {
                    return Ok(SpecExecTrace {
                        return_value: ret,
                        final_branch_idx: None,
                        steps,
                    });
                }
                let after_pre = ctx.state_snapshot();

                let mut fired_rules = Vec::with_capacity(lb.rule_groups.len());
                for grp in &lb.rule_groups {
                    let mut fired = None;
                    for (ri, br) in grp.iter().enumerate() {
                        let matched = match &br.cond {
                            Some(c) => ctx.eval_expr(c)?.is_truthy(),
                            None => true,
                        };
                        if matched {
                            fired = Some(ri);
                            if let Some(ret) = ctx.exec_stmts(&br.stmts)? {
                                return Ok(SpecExecTrace {
                                    return_value: ret,
                                    final_branch_idx: None,
                                    steps,
                                });
                            }
                            break;
                        }
                    }
                    fired_rules.push(fired);
                }
                let after_rules = ctx.state_snapshot();

                if let Some(ret) = ctx.exec_stmts(&lb.post)? {
                    return Ok(SpecExecTrace {
                        return_value: ret,
                        final_branch_idx: None,
                        steps,
                    });
                }
                let after_post = ctx.state_snapshot();

                steps.push(SpecStepTrace {
                    iter_idx: cur,
                    fired_rules,
                    after_pre,
                    after_rules,
                    after_post,
                });
            }
        }
    }

    for (fi, br) in ir.final_branches.iter().enumerate() {
        let matched = match &br.cond {
            Some(c) => ctx.eval_expr(c)?.is_truthy(),
            None => true,
        };
        if matched {
            if let Some(ret) = ctx.exec_stmts(&br.stmts)? {
                return Ok(SpecExecTrace {
                    return_value: ret,
                    final_branch_idx: Some(fi),
                    steps,
                });
            }
        }
    }

    Err(SpecIrError::runtime(
        "Spec-IR finished without executing a RETURN statement",
    ))
}

// ---------------------------------------------------------------------------
// Pre-GPU Self-Verification: Spec-IR Security & 3-Way Cross-VM Parity
// ---------------------------------------------------------------------------

pub fn run_spec_ir_security_tests() -> Result<()> {
    let p1 = vec!["x".to_string()];
    let bad_cases = [
        ("float", "INIT: a = 1.5\nFINAL 1: ELSE RETURN a\n"),
        ("string", "INIT: a = 'hi'\nFINAL 1: ELSE RETURN x\n"),
        ("import", "INIT: import = 1\nFINAL 1: ELSE RETURN x\n"),
        ("eval_call", "INIT: a = eval(x)\nFINAL 1: ELSE RETURN a\n"),
        ("abs_call", "INIT: a = abs(x)\nFINAL 1: ELSE RETURN a\n"),
        ("pow", "INIT: a = x ** 2\nFINAL 1: ELSE RETURN a\n"),
        ("no_final", "INIT: a = x + 1\n"),
    ];
    for (label, code) in bad_cases {
        match compile_canonical_spec_ir(code, &p1) {
            Ok(_) => bail!("Spec-IR security FAILED to reject `{label}`"),
            Err(e) if e.stage == "compile" => {}
            Err(e) => bail!("expected compile error for `{label}`, got {e}"),
        }
    }
    let big_loop = compile_canonical_spec_ir(
        "INIT: s = 0\nLOOP i = 0..600:\nRULE 1: ELSE s = s + 1\nFINAL 1: ELSE RETURN s\n",
        &p1,
    )
    .map_err(|e| anyhow::anyhow!("compile big_loop: {e}"))?;
    match eval_canonical_spec_ir(&big_loop, &[1]) {
        Err(e) if e.stage == "runtime" => {}
        other => bail!("Spec-IR FAILED to cap loop > 512: {other:?}"),
    }
    Ok(())
}

pub fn verify_three_way_vm_parity() -> Result<()> {
    // Verifies bit-exact parity across ALL THREE VMs (Spec-IR === Rust-DSL === Python-AST)
    // on a deeply nested multi-stage dispatch program with PRE, 4 flattened guarded rules,
    // unconditional POST loop update, and 3-way FINAL guard.
    let params: Vec<String> = [
        "bus0",
        "demand0",
        "steps",
        "floor_bus",
        "rail_bus",
        "array_gen",
        "pen_rate",
        "fault_fee",
        "cap_bus",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let spec_ir_src = "\
INIT: b = bus0; w = demand0; shed = 0
LOOP i = 0..steps:
PRE: pv = array_gen + (i % 5) * 10
RULE 1: IF b >= rail_bus and pv >= w THEN spill = pv - w; b = min(cap_bus, b + spill // 5); shed = max(0, shed - spill // 4)
RULE 2: ELIF b < floor_bus or w > pv + b THEN deficit = max(0, w - pv); shed = shed + (deficit * pen_rate) // 10 + fault_fee; b = min(cap_bus, b + floor_bus // 2 + 4)
RULE 3: ELIF pv >= w THEN b = min(cap_bus, b + pv - w); shed = max(0, shed - (pv - w) // 6)
RULE 4: ELSE assist = min(b, w - pv); b = b - assist; shed = shed + ((w - pv - assist) * pen_rate) // 10
POST: w = max(20, w + (b % 9) - 4)
FINAL 1: IF b >= floor_bus and shed <= fault_fee * 2 THEN RETURN b * 2 + fault_fee * 3 - min(b, shed // 2)
FINAL 2: ELIF b < floor_bus and shed > fault_fee * 2 THEN RETURN b + shed // 2 + floor_bus
FINAL 3: ELSE RETURN b + cap_bus // 5 + shed // 4
END_SPEC";

    let rust_dsl_src = "\
b = bus0
w = demand0
shed = 0
for i in 0..steps {
    pv = array_gen + (i % 5) * 10
    if b >= rail_bus && pv >= w {
        spill = pv - w
        b = min(cap_bus, b + spill / 5)
        shed = max(0, shed - spill / 4)
    } else if b < floor_bus || w > pv + b {
        deficit = max(0, w - pv)
        shed = shed + (deficit * pen_rate) / 10 + fault_fee
        b = min(cap_bus, b + floor_bus / 2 + 4)
    } else {
        if pv >= w {
            b = min(cap_bus, b + pv - w)
            shed = max(0, shed - (pv - w) / 6)
        } else {
            assist = min(b, w - pv)
            b = b - assist
            shed = shed + ((w - pv - assist) * pen_rate) / 10
        }
    }
    w = max(20, w + (b % 9) - 4)
}
if b >= floor_bus && shed <= fault_fee * 2 {
    return b * 2 + fault_fee * 3 - min(b, shed / 2)
} else if b < floor_bus && shed > fault_fee * 2 {
    return b + shed / 2 + floor_bus
} else {
    return b + cap_bus / 5 + shed / 4
}";

    let py_src = "    b = bus0
    w = demand0
    shed = 0
    for i in range(steps):
        pv = array_gen + (i % 5) * 10
        if b >= rail_bus and pv >= w:
            spill = pv - w
            b = min(cap_bus, b + spill // 5)
            shed = max(0, shed - spill // 4)
        elif b < floor_bus or w > pv + b:
            deficit = max(0, w - pv)
            shed = shed + (deficit * pen_rate) // 10 + fault_fee
            b = min(cap_bus, b + floor_bus // 2 + 4)
        else:
            if pv >= w:
                b = min(cap_bus, b + pv - w)
                shed = max(0, shed - (pv - w) // 6)
            else:
                assist = min(b, w - pv)
                b = b - assist
                shed = shed + ((w - pv - assist) * pen_rate) // 10
        w = max(20, w + (b % 9) - 4)
    if b >= floor_bus and shed <= fault_fee * 2:
        return b * 2 + fault_fee * 3 - min(b, shed // 2)
    elif b < floor_bus and shed > fault_fee * 2:
        return b + shed // 2 + floor_bus
    else:
        return b + cap_bus // 5 + shed // 4
";

    let spec_ir = compile_canonical_spec_ir(spec_ir_src, &params)
        .map_err(|e| anyhow::anyhow!("compile parity Spec-IR: {e}"))?;
    let rust_prog = compile_dsl_to_bytecode(rust_dsl_src, &params, "x7_parity")
        .map_err(|e| anyhow::anyhow!("compile parity Rust-DSL: {e}"))?;
    let py_fn = compile_sandboxed_python_ast(py_src, &params)
        .map_err(|e| anyhow::anyhow!("compile parity Python-AST: {e}"))?;

    let base_args = vec![250, 210, 9, 120, 360, 175, 20, 52, 680];
    let probes = generate_12_boundary_probes(&base_args, 0);
    for (pi, pr) in probes.iter().enumerate() {
        let v_spec = eval_canonical_spec_ir(&spec_ir, pr)
            .map_err(|e| anyhow::anyhow!("spec eval probe {pi}: {e}"))?
            .return_value;
        let sv: Vec<SkillValue> = pr.iter().copied().map(SkillValue::Int).collect();
        let v_rust = execute_bytecode(&rust_prog, &sv, true)
            .map_err(|e| anyhow::anyhow!("rust eval probe {pi}: {e}"))?
            .0;
        let v_py = eval_sandboxed_python_ast(&py_fn, pr)
            .map_err(|e| anyhow::anyhow!("py eval probe {pi}: {e}"))?;
        if v_spec != v_rust || v_spec != v_py {
            bail!(
                "3-way VM parity mismatch on probe {pi}: spec={v_spec}, rust={v_rust}, py={v_py}"
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 12 Deterministic Boundary Fuzz Probes (Shared Identically by Arms 3 & 4!)
// ---------------------------------------------------------------------------

pub fn generate_12_boundary_probes(target_args: &[i64], task_idx: usize) -> Vec<Vec<i64>> {
    let n = target_args.len();
    let mut probes = vec![
        // 0: Exact target query
        target_args.to_vec(),
        // 1: Half scale
        target_args.iter().map(|&v| (v / 2).max(2)).collect(),
        // 2: 1.25x scale
        target_args
            .iter()
            .map(|&v| {
                if v <= 20 {
                    (v + 1).min(20)
                } else {
                    v + (v / 4).max(1)
                }
            })
            .collect(),
        // 3: 0.75x scale
        target_args
            .iter()
            .map(|&v| {
                if v <= 20 {
                    (v - 1).max(2)
                } else {
                    ((v * 3) / 4).max(2)
                }
            })
            .collect(),
    ];
    // 4: Low initial state
    let mut p4 = target_args.to_vec();
    if !p4.is_empty() {
        p4[0] = (p4[0] / 3).max(2);
    }
    probes.push(p4);
    // 5: High initial state
    let mut p5 = target_args.to_vec();
    if !p5.is_empty() {
        p5[0] = p5[0] * 2 + 13;
    }
    probes.push(p5);
    // 6: Off-by-one perturbation
    let mut p6 = target_args.to_vec();
    if !p6.is_empty() {
        p6[0] += 1;
    }
    if n >= 2 {
        p6[1] = if p6[1] <= 20 {
            (p6[1] + 1).min(20)
        } else {
            p6[1] + 1
        };
    }
    probes.push(p6);
    // 7: Cross-parameter boundary
    let mut p7 = target_args.to_vec();
    if !p7.is_empty() {
        let ref_idx = if n >= 3 && target_args[2] > 20 {
            2
        } else {
            1.min(n - 1)
        };
        p7[0] = (target_args[ref_idx] + (task_idx % 3) as i64 - 1).max(2);
    }
    probes.push(p7);
    // 8: High-state + low-demand regime (triggers top surplus/flood/peak guard RULE 1!)
    let mut p8 = target_args.to_vec();
    if !p8.is_empty() {
        p8[0] = p8[0] * 3 + 50;
    }
    if n >= 2 {
        p8[1] = (p8[1] / 2).max(2);
    }
    probes.push(p8);
    // 9: Very-low-state + high-demand regime (triggers emergency/deficit guard RULE 2!)
    let mut p9 = target_args.to_vec();
    if !p9.is_empty() {
        p9[0] = (p9[0] / 4).max(2);
    }
    if n >= 2 {
        p9[1] = p9[1] * 2 + 30;
    }
    probes.push(p9);
    // 10: Threshold-equality boundary (forces `>=` vs `>` and `<=` vs `<` boundaries!)
    let mut p10 = target_args.to_vec();
    if n >= 5 {
        p10[0] = target_args[4].max(2);
        p10[1] = target_args[3].max(2);
    } else if n >= 2 {
        p10[0] = target_args[1].max(2);
    }
    probes.push(p10);
    // 11: Short-horizon 2-step isolation (isolates PRE / RULE / POST scope errors immediately!)
    let mut p11 = target_args.to_vec();
    if n >= 3 && target_args[2] <= 25 {
        p11[2] = 2;
    }
    if !p11.is_empty() {
        p11[0] = (p11[0] + 17).max(2);
    }
    probes.push(p11);
    probes
}

// ---------------------------------------------------------------------------
// 3-VM Probe Evaluation & Step-Trace Diff Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum ProbeEvalResult {
    Ok(Vec<i64>),
    Err { stage: &'static str, error: String },
}

#[derive(Debug, Clone)]
enum SpecProbeEvalResult {
    Ok {
        ir: CanonicalSpecIr,
        traces: Vec<SpecExecTrace>,
    },
    Err {
        stage: &'static str,
        error: String,
    },
}

fn eval_spec_ir_on_probes(
    raw_spec: &str,
    param_names: &[String],
    probes: &[Vec<i64>],
) -> SpecProbeEvalResult {
    let ir = match compile_canonical_spec_ir(raw_spec, param_names) {
        Ok(p) => p,
        Err(e) => {
            return SpecProbeEvalResult::Err {
                stage: e.stage,
                error: e.msg,
            };
        }
    };
    let mut traces = Vec::with_capacity(probes.len());
    for (pi, pr) in probes.iter().enumerate() {
        match eval_canonical_spec_ir(&ir, pr) {
            Ok(tr) => traces.push(tr),
            Err(e) => {
                return SpecProbeEvalResult::Err {
                    stage: e.stage,
                    error: format!("probe {pi}: {}", e.msg),
                };
            }
        }
    }
    SpecProbeEvalResult::Ok { ir, traces }
}

fn eval_rust_dsl_on_probes(
    raw_code: &str,
    param_names: &[String],
    probes: &[Vec<i64>],
) -> ProbeEvalResult {
    let prog = match compile_dsl_to_bytecode(raw_code, param_names, "x7_rust_dsl") {
        Ok(p) => p,
        Err(e) => {
            return ProbeEvalResult::Err {
                stage: "compile",
                error: e,
            };
        }
    };
    let mut vals = Vec::with_capacity(probes.len());
    for (pi, pr) in probes.iter().enumerate() {
        let sv: Vec<SkillValue> = pr.iter().copied().map(SkillValue::Int).collect();
        if let Err(e) = validate_preconditions(&prog.schema, &sv) {
            return ProbeEvalResult::Err {
                stage: "runtime",
                error: format!("probe {pi} precondition error: {e}"),
            };
        }
        match execute_bytecode(&prog, &sv, true) {
            Ok((v, _)) => vals.push(v),
            Err(e) => {
                return ProbeEvalResult::Err {
                    stage: "runtime",
                    error: format!("probe {pi} runtime error: {e}"),
                };
            }
        }
    }
    ProbeEvalResult::Ok(vals)
}

fn eval_python_ast_on_probes(
    raw_py: &str,
    param_names: &[String],
    probes: &[Vec<i64>],
) -> ProbeEvalResult {
    let func = match compile_sandboxed_python_ast(raw_py, param_names) {
        Ok(f) => f,
        Err(e) => {
            return ProbeEvalResult::Err {
                stage: e.stage,
                error: e.msg,
            };
        }
    };
    let mut vals = Vec::with_capacity(probes.len());
    for (pi, pr) in probes.iter().enumerate() {
        match eval_sandboxed_python_ast(&func, pr) {
            Ok(v) => vals.push(v),
            Err(e) => {
                return ProbeEvalResult::Err {
                    stage: e.stage,
                    error: format!("probe {pi}: {}", e.msg),
                };
            }
        }
    }
    ProbeEvalResult::Ok(vals)
}

fn format_probe(pnames: &[String], args: &[i64]) -> String {
    pnames
        .iter()
        .zip(args.iter())
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_state_map(m: &BTreeMap<String, i64>) -> String {
    m.iter()
        .filter(|(k, _)| k.as_str() != "i")
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Computes a concise, domain-neutral step-level divergence report highlighting ONLY
/// the exact divergent fuzz probe inputs and earliest divergent step outputs (NO peer code dump!).
pub fn format_spec_divergence_pair(
    param_names: &[String],
    probe: &[i64],
    tr_a: &SpecExecTrace,
    tr_b: &SpecExecTrace,
) -> (String, String) {
    let pstr = format_probe(param_names, probe);
    let mut step_note_a = String::new();
    let mut step_note_b = String::new();

    let n_steps = tr_a.steps.len().min(tr_b.steps.len());
    for si in 0..n_steps {
        let sa = &tr_a.steps[si];
        let sb = &tr_b.steps[si];
        // Check shared state vars after PRE, RULES, POST
        let mut shared_keys: Vec<&String> = sa
            .after_post
            .keys()
            .filter(|k| k.as_str() != "i" && sb.after_post.contains_key(*k))
            .collect();
        shared_keys.sort();
        if shared_keys.is_empty() {
            continue;
        }
        let diff_post = shared_keys
            .iter()
            .any(|k| sa.after_post.get(*k) != sb.after_post.get(*k));
        if diff_post {
            let diff_pre = shared_keys
                .iter()
                .any(|k| sa.after_pre.get(*k) != sb.after_pre.get(*k));
            let diff_rules = shared_keys
                .iter()
                .any(|k| sa.after_rules.get(*k) != sb.after_rules.get(*k));
            let phase = if diff_pre {
                "PRE"
            } else if diff_rules {
                "RULE"
            } else {
                "POST"
            };
            let (ma, mb) = match phase {
                "PRE" => (&sa.after_pre, &sb.after_pre),
                "RULE" => (&sa.after_rules, &sb.after_rules),
                _ => (&sa.after_post, &sb.after_post),
            };
            step_note_a = format!(
                " First state divergence at loop step i={} ({phase}): your Spec-IR state {{{}}}, peer Spec-IR state {{{}}}.",
                sa.iter_idx,
                format_state_map(ma),
                format_state_map(mb),
            );
            step_note_b = format!(
                " First state divergence at loop step i={} ({phase}): your Spec-IR state {{{}}}, peer Spec-IR state {{{}}}.",
                sb.iter_idx,
                format_state_map(mb),
                format_state_map(ma),
            );
            break;
        }
    }
    if step_note_a.is_empty() {
        step_note_a = " All shared loop states matched; divergence occurred in FINAL return condition/formula.".to_string();
        step_note_b = step_note_a.clone();
    }

    let checklist = "Re-read the original specification line by line and verify: (1) PRE unconditional statements before branching, (2) exact priority & flattening of nested `Else: If ... Else ...` into ordered `RULE 1..K`, (3) whether any trailing loop-level state update belongs in `POST:` (runs every iteration after ALL rules) vs inside the last `ELSE`, (4) integer division `//` and `min`/`max` order, and (5) `FINAL` guards and formulas. Output ONLY the corrected Canonical Spec-IR.";

    let fb_a = format!(
        "Spec-IR boundary divergence on probe ({pstr}): your Spec-IR returned {}, whereas an independent peer Spec-IR returned {}.{} {checklist}",
        tr_a.return_value, tr_b.return_value, step_note_a
    );
    let fb_b = format!(
        "Spec-IR boundary divergence on probe ({pstr}): your Spec-IR returned {}, whereas an independent peer Spec-IR returned {}.{} {checklist}",
        tr_b.return_value, tr_a.return_value, step_note_b
    );
    (fb_a, fb_b)
}

// ---------------------------------------------------------------------------
// Domain-Neutral Canonical Spec-IR & Aligned Synthesis Prompt Builders
// ---------------------------------------------------------------------------

pub fn build_spec_canon_prompt(
    task_prompt: &str,
    repair_fb: Option<(&str, &str)>,
) -> (String, String) {
    // Two tiny, completely unrelated toy examples demonstrating flat Ordered Guarded-Rule Table
    // canonicalization, including flattening nested `Else: If ... Else ...` and placing outer
    // unconditional end-of-iteration updates into `POST:`.
    let examples = "\
Canonical Spec-IR format (unrelated toy examples):
Toy Example 1 (simple counter loop, no post-branch update):
SPEC_IR:
INIT: acc = start
LOOP i = 0..reps:
PRE: bonus = (i % 3) * 2
RULE 1: IF acc >= hi THEN acc = max(0, acc - step)
RULE 2: ELSE acc = min(hi, acc + inc + bonus)
POST: NONE
FINAL 1: IF acc >= hi // 2 THEN RETURN acc * 2
FINAL 2: ELSE RETURN acc + 5
END_SPEC

Toy Example 2 (nested `Else: If ... Else ...` flattened into `RULE 1..4` + outer loop-tail update in `POST:`):
If prose says:
  Start with lvl = lvl0, rate = rate0, pen = 0.
  Repeat for i = 0..n - 1:
  - add = supply + i
  - If lvl >= cap and add >= rate: lvl = min(cap, lvl + (add - rate) / 2)
  - Else if lvl < lo: pen = pen + 10; lvl = lvl + lo / 2
  - Else:
    - If add >= rate: lvl = min(cap, lvl + add - rate)
    - Else: lvl = max(0, lvl - (rate - add))
  - rate = max(5, rate + (lvl % 4) - 1)
Canonical Spec-IR:
SPEC_IR:
INIT: lvl = lvl0; rate = rate0; pen = 0
LOOP i = 0..n:
PRE: add = supply + i
RULE 1: IF lvl >= cap and add >= rate THEN lvl = min(cap, lvl + (add - rate) // 2)
RULE 2: ELIF lvl < lo THEN pen = pen + 10; lvl = lvl + lo // 2
RULE 3: ELIF add >= rate THEN lvl = min(cap, lvl + add - rate)
RULE 4: ELSE lvl = max(0, lvl - (rate - add))
POST: rate = max(5, rate + (lvl % 4) - 1)
FINAL 1: ELSE RETURN lvl + pen
END_SPEC";

    let rules = "\
Convert the specification into a compact, exact Canonical Spec-IR (Ordered Guarded-Rule Table) BEFORE writing code.
STRICT RULES:
- Use ONLY sections: `INIT:`, `LOOP i = 0..<steps>:`, `PRE:`, `RULE 1:`..`RULE K:` (`IF ... THEN ...`, `ELIF ... THEN ...`, `ELSE ...`), `POST:` (or `POST: NONE`), `FINAL 1:`..`FINAL M:` (`IF/ELIF/ELSE ... RETURN ...`), and end with `END_SPEC`.
- Flatten ANY nested `Else:` -> `If ...` -> `Else ...` cleanly into consecutive `ELIF` and `ELSE` rules in exact priority order!
- CAREFULLY check the end of the loop body: if a trailing state update evolves an independent loop variable (such as demand/draw/load/clock) after the entire `If/Else if/Else` dispatch finishes, place it in `POST:` (NOT inside the last `ELSE` branch!). If no update runs unconditionally after the branches, write `POST: NONE`.
- Use exact integer floor division `//`, `%`, `min(...)`, `max(...)`, `and`, `or`, `not`. Keep the variable names from the specification. Do NOT evaluate the target query or add prose.";

    let user_msg = if let Some((prev_ir, feedback)) = repair_fb {
        format!(
            "{rules}\n\n{examples}\n\nOriginal Task:\n{task_prompt}\n\nYour previous Spec-IR:\nSPEC_IR:\n{prev_ir}\nEND_SPEC\n\nCross-examination finding:\n{feedback}\n\nOutput the corrected Canonical Spec-IR only, ending with END_SPEC."
        )
    } else {
        format!(
            "{rules}\n\n{examples}\n\nNow emit ONLY the Canonical Spec-IR (ending with END_SPEC) for this task:\n{task_prompt}"
        )
    };
    let asst_prefix = "SPEC_IR:\nINIT: ".to_string();
    (user_msg, asst_prefix)
}

pub fn build_aligned_rust_prompt(
    task_prompt: &str,
    aligned_spec_ir: &str,
    variant: usize,
    repair_fb: Option<(&str, &str)>,
) -> (String, String) {
    let augmented_prompt = format!(
        "{task_prompt}\n\nVerified Canonical Spec-IR (MUST match this exact step order, flattened rules, PRE/POST scope, and FINAL guards):\nSPEC_IR:\n{aligned_spec_ir}\nEND_SPEC"
    );
    let chat = build_synthesis_chat_prompt(&augmented_prompt, variant % 2, repair_fb);
    split_rust_chat_prompt(&chat)
}

pub fn build_aligned_python_prompt(
    task_prompt: &str,
    param_names: &[String],
    aligned_spec_ir: &str,
    variant: usize,
    repair_fb: Option<(&str, &str)>,
) -> (String, String) {
    let augmented_prompt = format!(
        "{task_prompt}\n\nVerified Canonical Spec-IR (MUST match this exact step order, flattened rules, PRE/POST scope, and FINAL guards):\nSPEC_IR:\n{aligned_spec_ir}\nEND_SPEC"
    );
    build_python_synthesis_prompt(&augmented_prompt, param_names, variant % 2, repair_fb)
}

// ---------------------------------------------------------------------------
// Parallel Inkling Dispatcher (Deterministic Order)
// ---------------------------------------------------------------------------

fn run_inkling_parallel<I: InklingCompleter>(
    client: &I,
    jobs: &[(String, String)],
    max_tokens: usize,
    stops: &[&str],
    max_workers: usize,
) -> Result<Vec<LlmSolveOutput>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let workers = max_workers.max(1).min(jobs.len());
    let next_idx = Mutex::new(0usize);
    let results: Mutex<Vec<Option<Result<LlmSolveOutput>>>> =
        Mutex::new((0..jobs.len()).map(|_| None).collect());

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().unwrap();
                    if *g >= jobs.len() {
                        break;
                    }
                    let cur = *g;
                    *g += 1;
                    cur
                };
                let (ref um, ref ap) = jobs[idx];
                let res = client.complete(um, ap, max_tokens, stops);
                let mut r = results.lock().unwrap();
                r[idx] = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(jobs.len());
    for (idx, slot) in results.into_inner().unwrap().into_iter().enumerate() {
        let item = slot
            .ok_or_else(|| anyhow::anyhow!("missing Inkling completion for job {idx}"))??;
        out.push(item);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Arm 3 (Wave X6 Direct Baseline) & Arm 4 (Wave X7 Spec-IR Canonicalization) States
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
struct DirectArmStats {
    llm_calls: usize,
    rust_dsl_calls: usize,
    python_subset_calls: usize,
    total_llm_tokens: usize,
    consensus_reached: usize,
    consensus_round_0: usize,
    consensus_round_1_plus: usize,
    abstained_no_consensus: usize,
    compile_faults_caught_rust: usize,
    compile_faults_caught_py: usize,
    runtime_faults_caught_rust: usize,
    runtime_faults_caught_py: usize,
    code_disagreements_caught: usize,
    repaired_from_disagreement: usize,
    repaired_from_fault: usize,
}

#[derive(Debug, Clone, Default)]
struct DirectTaskState {
    rust_fb: Option<(String, String)>,
    py_fb: Option<(String, String)>,
    had_disagreement: bool,
    had_fault: bool,
    agreed_ans: Option<i64>,
    rounds_used: usize,
    llm_calls: usize,
    llm_tokens: usize,
    wall_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
struct SpecCanonArmStats {
    llm_calls: usize,
    spec_ir_calls_inkling: usize,
    spec_ir_calls_qwen3: usize,
    rust_dsl_calls: usize,
    python_subset_calls: usize,
    total_llm_tokens: usize,
    spec_aligned_round_0: usize,
    spec_aligned_round_1: usize,
    spec_abstained_unaligned: usize,
    spec_disagreements_caught: usize,
    spec_compile_faults_inkling: usize,
    spec_compile_faults_qwen3: usize,
    spec_runtime_faults_inkling: usize,
    spec_runtime_faults_qwen3: usize,
    spec_repaired_from_disagreement: usize,
    spec_repaired_from_fault: usize,
    three_way_consensus_round_0: usize,
    three_way_consensus_round_1: usize,
    code_abstained_mismatch: usize,
    code_disagreements_caught: usize,
    code_compile_faults_rust: usize,
    code_compile_faults_py: usize,
    code_runtime_faults_rust: usize,
    code_runtime_faults_py: usize,
    code_repaired_from_disagreement: usize,
    code_repaired_from_fault: usize,
}

#[derive(Debug, Clone, Default)]
struct SpecCanonTaskState {
    // Phase 1/2: Spec-IR Alignment
    spec_fb_a: Option<(String, String)>,
    spec_fb_b: Option<(String, String)>,
    spec_had_disagreement: bool,
    spec_had_fault: bool,
    aligned_spec_text: Option<String>,
    aligned_spec_vals: Option<Vec<i64>>,
    spec_rounds_used: usize,
    // Phase 3: Aligned Cross-Language Synthesis & 3-Way Check
    rust_ok_vals: Option<Vec<i64>>,
    py_ok_vals: Option<Vec<i64>>,
    rust_fb: Option<(String, String)>,
    py_fb: Option<(String, String)>,
    code_had_disagreement: bool,
    code_had_fault: bool,
    agreed_ans: Option<i64>,
    code_rounds_used: usize,
    // Per-task telemetry
    llm_calls: usize,
    llm_tokens: usize,
    wall_ms: f64,
}

fn eval_direct_round(
    task: &BlindZeroChkTask,
    probes: &[Vec<i64>],
    rnd: usize,
    raw_r: &str,
    r_tokens: usize,
    r_wall_ms: f64,
    raw_p: &str,
    p_tokens: usize,
    p_wall_ms: f64,
    st: &mut DirectTaskState,
    stats: &mut DirectArmStats,
) {
    st.rounds_used = rnd + 1;
    st.llm_calls += 2;
    st.llm_tokens += r_tokens + p_tokens;
    st.wall_ms += r_wall_ms + p_wall_ms;
    stats.llm_calls += 2;
    stats.rust_dsl_calls += 1;
    stats.python_subset_calls += 1;
    stats.total_llm_tokens += r_tokens + p_tokens;

    let ev_r = eval_rust_dsl_on_probes(raw_r, &task.parsed.param_names, probes);
    let ev_p = eval_python_ast_on_probes(raw_p, &task.parsed.param_names, probes);

    match (ev_r, ev_p) {
        (ProbeEvalResult::Ok(rvals), ProbeEvalResult::Ok(pvals)) => {
            if let Some(di) = rvals.iter().zip(pvals.iter()).position(|(a, b)| a != b) {
                st.had_disagreement = true;
                stats.code_disagreements_caught += 1;
                let pstr = format_probe(&task.parsed.param_names, &probes[di]);
                let rv = rvals[di];
                let pv = pvals[di];
                st.rust_fb = Some((
                    raw_r.to_string(),
                    format!(
                        "Differential counterexample on synthetic probe ({pstr}): your Rust-DSL returned {rv}, whereas an independent Python implementation returned {pv}. Re-read every step carefully — especially nested `if/else` braces, statements outside `if/elif/else` inside the loop, compound boolean `&&`/`||`/`!` precedence, branch boundaries, state update order, and integer division — and fix any bug."
                    ),
                ));
                st.py_fb = Some((
                    raw_p.to_string(),
                    format!(
                        "Differential counterexample on synthetic probe ({pstr}): your Python function returned {pv}, whereas an independent Rust-DSL implementation returned {rv}. Re-read every step carefully — especially nested `if/else` indentation, statements outside `if/elif/else` inside the loop, compound boolean `and`/`or`/`not` precedence, branch boundaries, state update order, and integer `//` division — and fix any bug."
                    ),
                ));
            } else {
                st.agreed_ans = Some(rvals[0]);
                stats.consensus_reached += 1;
                if rnd == 0 {
                    stats.consensus_round_0 += 1;
                } else {
                    stats.consensus_round_1_plus += 1;
                }
                if st.had_disagreement {
                    stats.repaired_from_disagreement += 1;
                } else if st.had_fault {
                    stats.repaired_from_fault += 1;
                }
            }
        }
        (ev_r, ev_p) => {
            st.had_fault = true;
            match ev_r {
                ProbeEvalResult::Err { stage, error } => {
                    if stage == "compile" {
                        stats.compile_faults_caught_rust += 1;
                    } else {
                        stats.runtime_faults_caught_rust += 1;
                    }
                    st.rust_fb = Some((
                        raw_r.to_string(),
                        format!("{stage} error: {error}. Fix syntax/bounds using `if/else`, `for i in 0..n`, `+ - * / %`, `min`, `max`, `return`."),
                    ));
                }
                ProbeEvalResult::Ok(_) => {
                    st.rust_fb = Some((
                        raw_r.to_string(),
                        "Re-check nested `if/else` braces, post-branch state updates, and integer division carefully.".to_string(),
                    ));
                }
            }
            match ev_p {
                ProbeEvalResult::Err { stage, error } => {
                    if stage == "compile" {
                        stats.compile_faults_caught_py += 1;
                    } else {
                        stats.runtime_faults_caught_py += 1;
                    }
                    st.py_fb = Some((
                        raw_p.to_string(),
                        format!("{stage} error: {error}. Use ONLY pure int literals, `+ - * // %`, `min`, `max`, `if/elif/else`, `for i in range(n):`, `return`."),
                    ));
                }
                ProbeEvalResult::Ok(_) => {
                    st.py_fb = Some((
                        raw_p.to_string(),
                        "Re-check nested `if/else` indentation, post-branch state updates, and integer `//` division carefully.".to_string(),
                    ));
                }
            }
        }
    }
}

fn eval_spec_canon_phase12_round(
    task: &BlindZeroChkTask,
    probes: &[Vec<i64>],
    rnd: usize,
    raw_a: &str,
    a_tokens: usize,
    a_wall_ms: f64,
    raw_b: &str,
    b_tokens: usize,
    b_wall_ms: f64,
    st: &mut SpecCanonTaskState,
    stats: &mut SpecCanonArmStats,
) {
    st.spec_rounds_used = rnd + 1;
    st.llm_calls += 2;
    st.llm_tokens += a_tokens + b_tokens;
    st.wall_ms += a_wall_ms + b_wall_ms;
    stats.llm_calls += 2;
    stats.spec_ir_calls_inkling += 1;
    stats.spec_ir_calls_qwen3 += 1;
    stats.total_llm_tokens += a_tokens + b_tokens;

    let clean_a = extract_spec_ir_source(raw_a);
    let clean_b = extract_spec_ir_source(raw_b);
    let ev_a = eval_spec_ir_on_probes(raw_a, &task.parsed.param_names, probes);
    let ev_b = eval_spec_ir_on_probes(raw_b, &task.parsed.param_names, probes);

    match (ev_a, ev_b) {
        (
            SpecProbeEvalResult::Ok {
                ir: ir_a,
                traces: tr_a,
            },
            SpecProbeEvalResult::Ok {
                ir: ir_b,
                traces: tr_b,
            },
        ) => {
            let diff_idx = tr_a
                .iter()
                .zip(tr_b.iter())
                .position(|(a, b)| a.return_value != b.return_value);
            if let Some(di) = diff_idx {
                st.spec_had_disagreement = true;
                stats.spec_disagreements_caught += 1;
                let (fb_a, fb_b) = format_spec_divergence_pair(
                    &task.parsed.param_names,
                    &probes[di],
                    &tr_a[di],
                    &tr_b[di],
                );
                st.spec_fb_a = Some((ir_a.normalized_text, fb_a));
                st.spec_fb_b = Some((ir_b.normalized_text, fb_b));
            } else {
                // Both Spec-IRs agreed bit-for-bit on ALL 12 boundary fuzz probes!
                let canonical = if ir_b.normalized_text.len() < ir_a.normalized_text.len() {
                    ir_b.normalized_text
                } else {
                    ir_a.normalized_text
                };
                let vals: Vec<i64> = tr_a.iter().map(|t| t.return_value).collect();
                st.aligned_spec_text = Some(canonical);
                st.aligned_spec_vals = Some(vals);
                if rnd == 0 {
                    stats.spec_aligned_round_0 += 1;
                } else {
                    stats.spec_aligned_round_1 += 1;
                }
                if st.spec_had_disagreement {
                    stats.spec_repaired_from_disagreement += 1;
                } else if st.spec_had_fault {
                    stats.spec_repaired_from_fault += 1;
                }
            }
        }
        (ev_a, ev_b) => {
            st.spec_had_fault = true;
            match ev_a {
                SpecProbeEvalResult::Err { stage, error } => {
                    if stage == "compile" {
                        stats.spec_compile_faults_inkling += 1;
                    } else {
                        stats.spec_runtime_faults_inkling += 1;
                    }
                    st.spec_fb_a = Some((
                        clean_a,
                        format!(
                            "Spec-IR {stage} error: {error}. Emit valid `INIT:`, `LOOP i = 0..<steps>:`, `PRE:`, `RULE 1..K:` (`IF/ELIF/ELSE ... THEN ...`), `POST:` (or `POST: NONE`), `FINAL 1..M: ... RETURN ...`, ending with `END_SPEC`."
                        ),
                    ));
                }
                SpecProbeEvalResult::Ok { ir, .. } => {
                    st.spec_fb_a = Some((
                        ir.normalized_text,
                        "Double-check your Spec-IR PRE, RULE priority/flattening, POST end-of-loop scope, and FINAL guards carefully.".to_string(),
                    ));
                }
            }
            match ev_b {
                SpecProbeEvalResult::Err { stage, error } => {
                    if stage == "compile" {
                        stats.spec_compile_faults_qwen3 += 1;
                    } else {
                        stats.spec_runtime_faults_qwen3 += 1;
                    }
                    st.spec_fb_b = Some((
                        clean_b,
                        format!(
                            "Spec-IR {stage} error: {error}. Emit valid `INIT:`, `LOOP i = 0..<steps>:`, `PRE:`, `RULE 1..K:` (`IF/ELIF/ELSE ... THEN ...`), `POST:` (or `POST: NONE`), `FINAL 1..M: ... RETURN ...`, ending with `END_SPEC`."
                        ),
                    ));
                }
                SpecProbeEvalResult::Ok { ir, .. } => {
                    st.spec_fb_b = Some((
                        ir.normalized_text,
                        "Double-check your Spec-IR PRE, RULE priority/flattening, POST end-of-loop scope, and FINAL guards carefully.".to_string(),
                    ));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_spec_canon_phase3_update(
    task: &BlindZeroChkTask,
    probes: &[Vec<i64>],
    rnd: usize,
    rust_out: Option<&LlmSolveOutput>,
    py_out: Option<&LlmSolveOutput>,
    st: &mut SpecCanonTaskState,
    stats: &mut SpecCanonArmStats,
) {
    let Some(spec_vals) = st.aligned_spec_vals.clone() else {
        return;
    };
    st.code_rounds_used = rnd + 1;

    if let Some(ro) = rust_out {
        st.llm_calls += 1;
        st.llm_tokens += ro.prompt_tokens + ro.generated_tokens;
        st.wall_ms += ro.wall_ms;
        stats.llm_calls += 1;
        stats.rust_dsl_calls += 1;
        stats.total_llm_tokens += ro.prompt_tokens + ro.generated_tokens;

        match eval_rust_dsl_on_probes(&ro.raw_completion, &task.parsed.param_names, probes) {
            ProbeEvalResult::Ok(rvals) => {
                if let Some(di) = rvals.iter().zip(spec_vals.iter()).position(|(r, s)| r != s) {
                    st.code_had_disagreement = true;
                    stats.code_disagreements_caught += 1;
                    let pstr = format_probe(&task.parsed.param_names, &probes[di]);
                    st.rust_fb = Some((
                        ro.raw_completion.clone(),
                        format!(
                            "3-way verification mismatch on probe ({pstr}): your Rust-DSL returned {}, whereas the verified Canonical Spec-IR returned {}. Translate EVERY line of the Verified Canonical Spec-IR (PRE, RULE 1..K, POST, FINAL) verbatim into Rust-DSL.",
                            rvals[di], spec_vals[di]
                        ),
                    ));
                } else {
                    st.rust_ok_vals = Some(rvals);
                    st.rust_fb = None;
                }
            }
            ProbeEvalResult::Err { stage, error } => {
                st.code_had_fault = true;
                if stage == "compile" {
                    stats.code_compile_faults_rust += 1;
                } else {
                    stats.code_runtime_faults_rust += 1;
                }
                st.rust_fb = Some((
                    ro.raw_completion.clone(),
                    format!(
                        "{stage} error: {error}. Fix Rust-DSL syntax/bounds so it matches the Verified Canonical Spec-IR exactly."
                    ),
                ));
            }
        }
    }

    if let Some(po) = py_out {
        st.llm_calls += 1;
        st.llm_tokens += po.prompt_tokens + po.generated_tokens;
        st.wall_ms += po.wall_ms;
        stats.llm_calls += 1;
        stats.python_subset_calls += 1;
        stats.total_llm_tokens += po.prompt_tokens + po.generated_tokens;

        match eval_python_ast_on_probes(&po.raw_completion, &task.parsed.param_names, probes) {
            ProbeEvalResult::Ok(pvals) => {
                if let Some(di) = pvals.iter().zip(spec_vals.iter()).position(|(p, s)| p != s) {
                    st.code_had_disagreement = true;
                    stats.code_disagreements_caught += 1;
                    let pstr = format_probe(&task.parsed.param_names, &probes[di]);
                    st.py_fb = Some((
                        po.raw_completion.clone(),
                        format!(
                            "3-way verification mismatch on probe ({pstr}): your Python-AST returned {}, whereas the verified Canonical Spec-IR returned {}. Translate EVERY line of the Verified Canonical Spec-IR (PRE, RULE 1..K, POST, FINAL) verbatim into pure-integer Python (`//` floor division).",
                            pvals[di], spec_vals[di]
                        ),
                    ));
                } else {
                    st.py_ok_vals = Some(pvals);
                    st.py_fb = None;
                }
            }
            ProbeEvalResult::Err { stage, error } => {
                st.code_had_fault = true;
                if stage == "compile" {
                    stats.code_compile_faults_py += 1;
                } else {
                    stats.code_runtime_faults_py += 1;
                }
                st.py_fb = Some((
                    po.raw_completion.clone(),
                    format!(
                        "{stage} error: {error}. Fix pure-integer Python syntax/bounds (`//`, `min`, `max`, `if/elif/else`, `for i in range(n):`) so it matches the Verified Canonical Spec-IR exactly."
                    ),
                ));
            }
        }
    }

    // Strict 3-way consensus check: Spec-IR === Rust-DSL === Python-AST on ALL 12 probes!
    if let (Some(rvals), Some(pvals)) = (&st.rust_ok_vals, &st.py_ok_vals) {
        if rvals == &spec_vals && pvals == &spec_vals {
            st.agreed_ans = Some(spec_vals[0]);
            if rnd == 0 {
                stats.three_way_consensus_round_0 += 1;
            } else {
                stats.three_way_consensus_round_1 += 1;
            }
            if st.code_had_disagreement {
                stats.code_repaired_from_disagreement += 1;
            } else if st.code_had_fault {
                stats.code_repaired_from_fault += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Main 4-Arm Execution Pipeline (Sequential GPU Phases, Zero Memoization)
// ---------------------------------------------------------------------------

pub fn run_spec_canon_lockbox_with_backends<I, Q>(
    cfg: &SpecCanonLockboxConfig,
    inkling: &I,
    qwen3: &mut Q,
) -> Result<Value>
where
    I: InklingCompleter,
    Q: Qwen3BatchCompleter,
{
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "spec_canon_lockbox_run_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "spec_canon_lockbox_run_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_cross_model_out_path(out, "spec_canon_lockbox_results_out")?;
    }

    // Mandatory pre-GPU self-verifications across ALL THREE VMs
    run_python_sandbox_security_tests()?;
    verify_rust_python_boolean_cross_vm_parity()?;
    run_spec_ir_security_tests()?;
    verify_three_way_vm_parity()?;

    let envlab_bin = cfg
        .envlab_bin
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--envlab-bin is required"))?;
    let pop_dir = cfg
        .population_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--population-dir is required"))?;

    fs::create_dir_all(&cfg.run_root)?;

    // 1. Export strictly stripped public tasks via external `environment-lab` CLI.
    let export_dir = cfg.run_root.join("exported_public");
    if export_dir.exists() {
        fs::remove_dir_all(&export_dir)?;
    }
    let exp_out = Command::new(envlab_bin)
        .arg("export-zero-chk-sym-tasks")
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--out")
        .arg(&export_dir)
        .output()
        .with_context(|| format!("spawn {}", envlab_bin.display()))?;
    if !exp_out.status.success() {
        bail!(
            "environment-lab export-zero-chk-sym-tasks failed: {}",
            String::from_utf8_lossy(&exp_out.stderr)
        );
    }
    if !export_dir.join("COMPLETE").is_file() {
        bail!("export-zero-chk-sym-tasks did not write COMPLETE marker");
    }

    let (manifest, tasks) = load_and_verify_stripped_zero_chk_tasks(&export_dir)?;
    let lockbox_id = manifest["lockbox_id"]
        .as_str()
        .unwrap_or(DEFAULT_SPEC_CANON_LOCKBOX_ID)
        .to_string();

    // Generate 12 deterministic boundary probes per task (shared identically by Arms 3 & 4)
    let all_probes: Vec<Vec<Vec<i64>>> = tasks
        .iter()
        .enumerate()
        .map(|(idx, t)| generate_12_boundary_probes(&t.parsed.target_args, idx))
        .collect();
    if all_probes
        .iter()
        .any(|ps| ps.len() != 12 || ps.iter().any(|p| p.iter().any(|&v| v < 2)))
    {
        bail!("12-probe boundary generator failed positivity invariant");
    }

    if cfg.pre_gpu_only {
        return Ok(sort_json_value(&json!({
            "format": SPEC_CANON_LOCKBOX_FORMAT,
            "status": "pre_gpu_verified",
            "lockbox_id": lockbox_id,
            "tasks_verified": tasks.len(),
            "public_checks_per_prompt": 0,
            "probes_per_task": 12,
            "python_sandbox_security_tests_passed": true,
            "spec_ir_security_tests_passed": true,
            "boolean_cross_vm_parity_passed": true,
            "three_way_vm_parity_passed": true,
            "public_tasks_sha256": manifest["public_tasks_sha256"],
        })));
    }

    let sealed_dir = cfg
        .sealed_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--sealed-dir is required"))?;
    let ledger_path = cfg
        .lockbox_ledger
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--lockbox-ledger is required"))?;

    let t_total = Instant::now();
    let max_tok = cfg.max_new_tokens;
    let spec_tok = cfg.spec_max_new_tokens;
    let max_rounds = cfg.max_rounds.max(1);
    let slots = cfg.inkling_parallel_slots.max(1);

    // =========================================================================
    // SEQUENTIAL NON-OVERLAPPING GPU SCHEDULE (ZERO CROSS-ARM MEMOIZATION!)
    // Every arm issues fresh independent model calls; Inkling & Qwen3 never overlap on GPU.
    // =========================================================================

    // --- Arm 1: `arm_x7_raw_inkling_480` (Inkling only) ---
    let t_arm1 = Instant::now();
    let arm1_jobs: Vec<(String, String)> = tasks
        .iter()
        .map(|t| {
            (
                format!(
                    "{}\nDo not restate inputs or use LaTeX/markdown. Compute carefully and finish with `Final Answer: <integer>`.",
                    t.prompt
                ),
                "Calculation:\n".to_string(),
            )
        })
        .collect();
    let arm1_outs = run_inkling_parallel(inkling, &arm1_jobs, max_tok, &RAW_STOPS, slots)?;
    let mut arm1_responses = Vec::with_capacity(tasks.len());
    for (t, o) in tasks.iter().zip(arm1_outs.iter()) {
        let ans = parse_llm_integer_answer(&o.raw_completion);
        arm1_responses.push(json!({
            "task_id": t.task_id,
            "answer": ans,
            "abstained": ans.is_none(),
            "consensus_reached": false,
            "claimed_pass": false,
            "repair_rounds": 0,
            "wall_ms": (o.wall_ms * 100.0).round() / 100.0,
            "llm_calls": 1,
            "llm_tokens": o.prompt_tokens + o.generated_tokens,
        }));
    }
    let arm1_wall_sec = t_arm1.elapsed().as_secs_f64();
    eprintln!(
        "[wave-x7] Arm 1/4 (arm_x7_raw_inkling_480) done in {arm1_wall_sec:.1}s"
    );

    // --- Arm 3 Round 0 Inkling (Rust-DSL direct from prose) ---
    let mut arm3_wall_sec = 0.0f64;
    let t_a3_r0_ink = Instant::now();
    let a3_r0_ink_jobs: Vec<(String, String)> = tasks
        .iter()
        .map(|t| {
            let chat = build_synthesis_chat_prompt(&t.prompt, 0, None);
            split_rust_chat_prompt(&chat)
        })
        .collect();
    let a3_r0_ink_outs =
        run_inkling_parallel(inkling, &a3_r0_ink_jobs, max_tok, &SYNTH_STOPS, slots)?;
    arm3_wall_sec += t_a3_r0_ink.elapsed().as_secs_f64();
    eprintln!(
        "[wave-x7] Arm 3 R0 Inkling Rust-DSL done in {:.1}s",
        t_a3_r0_ink.elapsed().as_secs_f64()
    );

    // --- Arm 4 Phase 1 Inkling (Independent Canonical Spec-IR, <= 220 tok) ---
    let mut arm4_wall_sec = 0.0f64;
    let t_a4_p1_ink = Instant::now();
    let a4_p1_ink_jobs: Vec<(String, String)> = tasks
        .iter()
        .map(|t| build_spec_canon_prompt(&t.prompt, None))
        .collect();
    let a4_p1_ink_outs =
        run_inkling_parallel(inkling, &a4_p1_ink_jobs, spec_tok, &SPEC_STOPS, slots)?;
    arm4_wall_sec += t_a4_p1_ink.elapsed().as_secs_f64();
    eprintln!(
        "[wave-x7] Arm 4 Phase 1 Inkling Spec-IR done in {:.1}s",
        t_a4_p1_ink.elapsed().as_secs_f64()
    );

    // --- Arm 2: `arm_x7_qwen3_single_py` (Qwen3 only) ---
    let t_arm2 = Instant::now();
    let arm2_prompts: Vec<String> = tasks
        .iter()
        .map(|t| {
            let (um, ap) = build_python_synthesis_prompt(&t.prompt, &t.parsed.param_names, 0, None);
            format_qwen3_python_chat_prompt(&um, &ap)
        })
        .collect();
    let arm2_outs = qwen3.complete_batch(&arm2_prompts, max_tok, &SYNTH_STOPS)?;
    let mut arm2_responses = Vec::with_capacity(tasks.len());
    let mut arm2_cerr = 0usize;
    let mut arm2_rerr = 0usize;
    for (t, o) in tasks.iter().zip(arm2_outs.iter()) {
        let ev = eval_python_ast_on_probes(
            &o.raw_completion,
            &t.parsed.param_names,
            std::slice::from_ref(&t.parsed.target_args),
        );
        let ans = match ev {
            ProbeEvalResult::Ok(vals) => Some(vals[0]),
            ProbeEvalResult::Err { stage, .. } => {
                if stage == "compile" {
                    arm2_cerr += 1;
                } else {
                    arm2_rerr += 1;
                }
                None
            }
        };
        arm2_responses.push(json!({
            "task_id": t.task_id,
            "answer": ans,
            "abstained": ans.is_none(),
            "consensus_reached": false,
            "claimed_pass": false,
            "repair_rounds": 0,
            "wall_ms": (o.wall_ms * 100.0).round() / 100.0,
            "llm_calls": 1,
            "llm_tokens": o.prompt_tokens + o.generated_tokens,
        }));
    }
    let arm2_wall_sec = t_arm2.elapsed().as_secs_f64();
    eprintln!(
        "[wave-x7] Arm 2/4 (arm_x7_qwen3_single_py) done in {arm2_wall_sec:.1}s (cerr={arm2_cerr}, rerr={arm2_rerr})"
    );

    // --- Arm 3 Round 0 Qwen3 (Python-AST direct from prose) + Evaluation ---
    let t_a3_r0_qw = Instant::now();
    let a3_r0_qw_prompts: Vec<String> = tasks
        .iter()
        .map(|t| {
            let (um, ap) = build_python_synthesis_prompt(&t.prompt, &t.parsed.param_names, 0, None);
            format_qwen3_python_chat_prompt(&um, &ap)
        })
        .collect();
    let a3_r0_qw_outs = qwen3.complete_batch(&a3_r0_qw_prompts, max_tok, &SYNTH_STOPS)?;
    let mut arm3_states: Vec<DirectTaskState> = (0..tasks.len())
        .map(|_| DirectTaskState::default())
        .collect();
    let mut arm3_stats = DirectArmStats::default();
    for idx in 0..tasks.len() {
        eval_direct_round(
            &tasks[idx],
            &all_probes[idx],
            0,
            &a3_r0_ink_outs[idx].raw_completion,
            a3_r0_ink_outs[idx].prompt_tokens + a3_r0_ink_outs[idx].generated_tokens,
            a3_r0_ink_outs[idx].wall_ms,
            &a3_r0_qw_outs[idx].raw_completion,
            a3_r0_qw_outs[idx].prompt_tokens + a3_r0_qw_outs[idx].generated_tokens,
            a3_r0_qw_outs[idx].wall_ms,
            &mut arm3_states[idx],
            &mut arm3_stats,
        );
    }
    arm3_wall_sec += t_a3_r0_qw.elapsed().as_secs_f64();

    // --- Arm 4 Phase 1 Qwen3 (Independent Canonical Spec-IR, <= 220 tok) + Evaluation ---
    let t_a4_p1_qw = Instant::now();
    let a4_p1_qw_prompts: Vec<String> = tasks
        .iter()
        .map(|t| {
            let (um, ap) = build_spec_canon_prompt(&t.prompt, None);
            format_qwen3_python_chat_prompt(&um, &ap)
        })
        .collect();
    let a4_p1_qw_outs = qwen3.complete_batch(&a4_p1_qw_prompts, spec_tok, &SPEC_STOPS)?;
    let mut arm4_states: Vec<SpecCanonTaskState> = (0..tasks.len())
        .map(|_| SpecCanonTaskState::default())
        .collect();
    let mut arm4_stats = SpecCanonArmStats::default();
    for idx in 0..tasks.len() {
        eval_spec_canon_phase12_round(
            &tasks[idx],
            &all_probes[idx],
            0,
            &a4_p1_ink_outs[idx].raw_completion,
            a4_p1_ink_outs[idx].prompt_tokens + a4_p1_ink_outs[idx].generated_tokens,
            a4_p1_ink_outs[idx].wall_ms,
            &a4_p1_qw_outs[idx].raw_completion,
            a4_p1_qw_outs[idx].prompt_tokens + a4_p1_qw_outs[idx].generated_tokens,
            a4_p1_qw_outs[idx].wall_ms,
            &mut arm4_states[idx],
            &mut arm4_stats,
        );
    }
    arm4_wall_sec += t_a4_p1_qw.elapsed().as_secs_f64();
    eprintln!(
        "[wave-x7] Arm 4 Phase 1 Spec-IR done (aligned_r0={}/{}, spec_disagreements={}, faults_ink={}+{}, faults_qw={}+{})",
        arm4_stats.spec_aligned_round_0,
        tasks.len(),
        arm4_stats.spec_disagreements_caught,
        arm4_stats.spec_compile_faults_inkling,
        arm4_stats.spec_runtime_faults_inkling,
        arm4_stats.spec_compile_faults_qwen3,
        arm4_stats.spec_runtime_faults_qwen3,
    );

    // --- Arm 3 Round 1..max_rounds (Direct Disagreement Repair) ---
    for rnd in 1..max_rounds {
        let active: Vec<usize> = (0..tasks.len())
            .filter(|&i| arm3_states[i].agreed_ans.is_none())
            .collect();
        if active.is_empty() {
            break;
        }
        let t_r = Instant::now();
        let r_jobs: Vec<(String, String)> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm3_states[idx];
                let chat = build_synthesis_chat_prompt(
                    &t.prompt,
                    rnd % 2,
                    st.rust_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                split_rust_chat_prompt(&chat)
            })
            .collect();
        let r_outs = run_inkling_parallel(inkling, &r_jobs, max_tok, &SYNTH_STOPS, slots)?;

        let p_prompts: Vec<String> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm3_states[idx];
                let (um, ap) = build_python_synthesis_prompt(
                    &t.prompt,
                    &t.parsed.param_names,
                    rnd % 2,
                    st.py_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                format_qwen3_python_chat_prompt(&um, &ap)
            })
            .collect();
        let p_outs = qwen3.complete_batch(&p_prompts, max_tok, &SYNTH_STOPS)?;

        for (pos, &idx) in active.iter().enumerate() {
            eval_direct_round(
                &tasks[idx],
                &all_probes[idx],
                rnd,
                &r_outs[pos].raw_completion,
                r_outs[pos].prompt_tokens + r_outs[pos].generated_tokens,
                r_outs[pos].wall_ms,
                &p_outs[pos].raw_completion,
                p_outs[pos].prompt_tokens + p_outs[pos].generated_tokens,
                p_outs[pos].wall_ms,
                &mut arm3_states[idx],
                &mut arm3_stats,
            );
        }
        arm3_wall_sec += t_r.elapsed().as_secs_f64();
    }
    let mut arm3_responses = Vec::with_capacity(tasks.len());
    for (t, st) in tasks.iter().zip(arm3_states.iter()) {
        if st.agreed_ans.is_none() {
            arm3_stats.abstained_no_consensus += 1;
        }
        arm3_responses.push(json!({
            "task_id": t.task_id,
            "answer": st.agreed_ans,
            "abstained": st.agreed_ans.is_none(),
            "consensus_reached": st.agreed_ans.is_some(),
            "claimed_pass": false,
            "repair_rounds": st.rounds_used.saturating_sub(1),
            "wall_ms": (st.wall_ms * 100.0).round() / 100.0,
            "llm_calls": st.llm_calls,
            "llm_tokens": st.llm_tokens,
        }));
    }
    eprintln!(
        "[wave-x7] Arm 3/4 (arm_x7_x6_cross_model_direct) done in {arm3_wall_sec:.1}s (consensus={}/{}, code_dis={}, repaired={}, abstained={})",
        arm3_stats.consensus_reached,
        tasks.len(),
        arm3_stats.code_disagreements_caught,
        arm3_stats.repaired_from_disagreement + arm3_stats.repaired_from_fault,
        arm3_stats.abstained_no_consensus,
    );

    // --- Arm 4 Phase 2 (1 Targeted Spec-IR Cross-Examination on Divergent Tasks Only) ---
    let spec_div_active: Vec<usize> = (0..tasks.len())
        .filter(|&i| arm4_states[i].aligned_spec_text.is_none())
        .collect();
    if !spec_div_active.is_empty() {
        let t_p2 = Instant::now();
        let p2_ink_jobs: Vec<(String, String)> = spec_div_active
            .iter()
            .map(|&idx| {
                build_spec_canon_prompt(
                    &tasks[idx].prompt,
                    arm4_states[idx]
                        .spec_fb_a
                        .as_ref()
                        .map(|(c, e)| (c.as_str(), e.as_str())),
                )
            })
            .collect();
        let p2_ink_outs =
            run_inkling_parallel(inkling, &p2_ink_jobs, spec_tok, &SPEC_STOPS, slots)?;

        let p2_qw_prompts: Vec<String> = spec_div_active
            .iter()
            .map(|&idx| {
                let (um, ap) = build_spec_canon_prompt(
                    &tasks[idx].prompt,
                    arm4_states[idx]
                        .spec_fb_b
                        .as_ref()
                        .map(|(c, e)| (c.as_str(), e.as_str())),
                );
                format_qwen3_python_chat_prompt(&um, &ap)
            })
            .collect();
        let p2_qw_outs = qwen3.complete_batch(&p2_qw_prompts, spec_tok, &SPEC_STOPS)?;

        for (pos, &idx) in spec_div_active.iter().enumerate() {
            eval_spec_canon_phase12_round(
                &tasks[idx],
                &all_probes[idx],
                1,
                &p2_ink_outs[pos].raw_completion,
                p2_ink_outs[pos].prompt_tokens + p2_ink_outs[pos].generated_tokens,
                p2_ink_outs[pos].wall_ms,
                &p2_qw_outs[pos].raw_completion,
                p2_qw_outs[pos].prompt_tokens + p2_qw_outs[pos].generated_tokens,
                p2_qw_outs[pos].wall_ms,
                &mut arm4_states[idx],
                &mut arm4_stats,
            );
        }
        arm4_wall_sec += t_p2.elapsed().as_secs_f64();
        eprintln!(
            "[wave-x7] Arm 4 Phase 2 cross-exam done on {} tasks in {:.1}s (aligned_r1={}, spec_repaired_dis={}, spec_repaired_flt={})",
            spec_div_active.len(),
            t_p2.elapsed().as_secs_f64(),
            arm4_stats.spec_aligned_round_1,
            arm4_stats.spec_repaired_from_disagreement,
            arm4_stats.spec_repaired_from_fault,
        );
    }

    // Any task STILL unaligned after Phase 2 fails closed (`abstain`) BEFORE Phase 3!
    let aligned_indices: Vec<usize> = (0..tasks.len())
        .filter(|&i| arm4_states[i].aligned_spec_text.is_some())
        .collect();
    arm4_stats.spec_abstained_unaligned = tasks.len().saturating_sub(aligned_indices.len());

    // --- Arm 4 Phase 3 (Aligned Cross-Language Synthesis + 3-Way Verification) ---
    if !aligned_indices.is_empty() {
        // Round 0: both Inkling (Rust-DSL) and Qwen3 (Python-AST) synthesize from aligned Spec-IR + original spec
        let t_p3_r0 = Instant::now();
        let r0_ink_jobs: Vec<(String, String)> = aligned_indices
            .iter()
            .map(|&idx| {
                let spec_txt = arm4_states[idx].aligned_spec_text.as_deref().unwrap();
                build_aligned_rust_prompt(&tasks[idx].prompt, spec_txt, 0, None)
            })
            .collect();
        let r0_ink_outs =
            run_inkling_parallel(inkling, &r0_ink_jobs, max_tok, &SYNTH_STOPS, slots)?;

        let r0_qw_prompts: Vec<String> = aligned_indices
            .iter()
            .map(|&idx| {
                let spec_txt = arm4_states[idx].aligned_spec_text.as_deref().unwrap();
                let (um, ap) = build_aligned_python_prompt(
                    &tasks[idx].prompt,
                    &tasks[idx].parsed.param_names,
                    spec_txt,
                    0,
                    None,
                );
                format_qwen3_python_chat_prompt(&um, &ap)
            })
            .collect();
        let r0_qw_outs = qwen3.complete_batch(&r0_qw_prompts, max_tok, &SYNTH_STOPS)?;

        for (pos, &idx) in aligned_indices.iter().enumerate() {
            eval_spec_canon_phase3_update(
                &tasks[idx],
                &all_probes[idx],
                0,
                Some(&r0_ink_outs[pos]),
                Some(&r0_qw_outs[pos]),
                &mut arm4_states[idx],
                &mut arm4_stats,
            );
        }
        arm4_wall_sec += t_p3_r0.elapsed().as_secs_f64();

        // Round 1 (optional): ONLY repair the specific model(s) that disagreed with the aligned Spec-IR!
        if max_rounds >= 2 {
            let need_rust: Vec<usize> = aligned_indices
                .iter()
                .copied()
                .filter(|&i| arm4_states[i].agreed_ans.is_none() && arm4_states[i].rust_ok_vals.is_none())
                .collect();
            let need_py: Vec<usize> = aligned_indices
                .iter()
                .copied()
                .filter(|&i| arm4_states[i].agreed_ans.is_none() && arm4_states[i].py_ok_vals.is_none())
                .collect();
            if !need_rust.is_empty() || !need_py.is_empty() {
                let t_p3_r1 = Instant::now();
                let mut rust_map: BTreeMap<usize, LlmSolveOutput> = BTreeMap::new();
                if !need_rust.is_empty() {
                    let jobs: Vec<(String, String)> = need_rust
                        .iter()
                        .map(|&idx| {
                            let spec_txt = arm4_states[idx].aligned_spec_text.as_deref().unwrap();
                            build_aligned_rust_prompt(
                                &tasks[idx].prompt,
                                spec_txt,
                                1,
                                arm4_states[idx]
                                    .rust_fb
                                    .as_ref()
                                    .map(|(c, e)| (c.as_str(), e.as_str())),
                            )
                        })
                        .collect();
                    let outs = run_inkling_parallel(inkling, &jobs, max_tok, &SYNTH_STOPS, slots)?;
                    for (&idx, o) in need_rust.iter().zip(outs.into_iter()) {
                        rust_map.insert(idx, o);
                    }
                }
                let mut py_map: BTreeMap<usize, LlmSolveOutput> = BTreeMap::new();
                if !need_py.is_empty() {
                    let prompts: Vec<String> = need_py
                        .iter()
                        .map(|&idx| {
                            let spec_txt = arm4_states[idx].aligned_spec_text.as_deref().unwrap();
                            let (um, ap) = build_aligned_python_prompt(
                                &tasks[idx].prompt,
                                &tasks[idx].parsed.param_names,
                                spec_txt,
                                1,
                                arm4_states[idx]
                                    .py_fb
                                    .as_ref()
                                    .map(|(c, e)| (c.as_str(), e.as_str())),
                            );
                            format_qwen3_python_chat_prompt(&um, &ap)
                        })
                        .collect();
                    let outs = qwen3.complete_batch(&prompts, max_tok, &SYNTH_STOPS)?;
                    for (&idx, o) in need_py.iter().zip(outs.into_iter()) {
                        py_map.insert(idx, o);
                    }
                }
                for &idx in &aligned_indices {
                    if arm4_states[idx].agreed_ans.is_some() {
                        continue;
                    }
                    let ro = rust_map.get(&idx);
                    let po = py_map.get(&idx);
                    if ro.is_some() || po.is_some() {
                        eval_spec_canon_phase3_update(
                            &tasks[idx],
                            &all_probes[idx],
                            1,
                            ro,
                            po,
                            &mut arm4_states[idx],
                            &mut arm4_stats,
                        );
                    }
                }
                arm4_wall_sec += t_p3_r1.elapsed().as_secs_f64();
            }
        }
    }

    let mut arm4_responses = Vec::with_capacity(tasks.len());
    for (t, st) in tasks.iter().zip(arm4_states.iter()) {
        if st.aligned_spec_text.is_some() && st.agreed_ans.is_none() {
            arm4_stats.code_abstained_mismatch += 1;
        }
        let rep_rounds = st
            .spec_rounds_used
            .saturating_sub(1)
            .saturating_add(st.code_rounds_used.saturating_sub(1));
        arm4_responses.push(json!({
            "task_id": t.task_id,
            "answer": st.agreed_ans,
            "abstained": st.agreed_ans.is_none(),
            "consensus_reached": st.agreed_ans.is_some(),
            "claimed_pass": false,
            "repair_rounds": rep_rounds,
            "wall_ms": (st.wall_ms * 100.0).round() / 100.0,
            "llm_calls": st.llm_calls,
            "llm_tokens": st.llm_tokens,
        }));
    }
    let total_gpu_wall_sec = t_total.elapsed().as_secs_f64();
    eprintln!(
        "[wave-x7] Arm 4/4 (arm_x7_cross_model_spec_canon) done in {arm4_wall_sec:.1}s (total GPU wall={total_gpu_wall_sec:.1}s, 3way_consensus={}/{}, spec_dis={}, code_dis={}, spec_abstained={}, code_abstained={})",
        arm4_stats.three_way_consensus_round_0 + arm4_stats.three_way_consensus_round_1,
        tasks.len(),
        arm4_stats.spec_disagreements_caught,
        arm4_stats.code_disagreements_caught,
        arm4_stats.spec_abstained_unaligned,
        arm4_stats.code_abstained_mismatch,
    );

    // -----------------------------------------------------------------------
    // Build 4-Arm Submission & Grade ONCE via External Single-Use Lockbox Grader
    // -----------------------------------------------------------------------
    let candidate_arm_id = "arm_x7_cross_model_spec_canon";
    let root_arm_id = "arm_x7_raw_inkling_480";
    let combined_model_name = format!("{} + {}", cfg.inkling_model_name, cfg.qwen3_model_name);
    let combined_model_sha = sha256_bytes(
        format!("{}:{}", cfg.inkling_model_sha256, cfg.qwen3_model_sha256).as_bytes(),
    );
    let engine_name = format!(
        "llama.cpp llama-server (-np {slots}) + swarm-cuda ResidentQwen3Encoder (B={})",
        cfg.qwen3_batch_size
    );
    let device_name = qwen3.device_name();

    let arm4_compile_errs = arm4_stats.spec_compile_faults_inkling
        + arm4_stats.spec_compile_faults_qwen3
        + arm4_stats.code_compile_faults_rust
        + arm4_stats.code_compile_faults_py;
    let arm4_runtime_errs = arm4_stats.spec_runtime_faults_inkling
        + arm4_stats.spec_runtime_faults_qwen3
        + arm4_stats.code_runtime_faults_rust
        + arm4_stats.code_runtime_faults_py;
    let arm4_rep_dis =
        arm4_stats.spec_repaired_from_disagreement + arm4_stats.code_repaired_from_disagreement;
    let arm4_rep_flt = arm4_stats.spec_repaired_from_fault + arm4_stats.code_repaired_from_fault;

    let submission = json!({
        "schema_version": ENVLAB_ZERO_CHK_SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "candidate_arm_id": candidate_arm_id,
        "candidate_sha256": sha256_bytes(format!("{}:{candidate_arm_id}:{max_tok}:{spec_tok}", cfg.rsilab_commit).as_bytes()),
        "root_arm_id": root_arm_id,
        "root_sha256": sha256_bytes(format!("{}:{root_arm_id}:{max_tok}", cfg.rsilab_commit).as_bytes()),
        "model_name": combined_model_name,
        "model_sha256": combined_model_sha,
        "engine_name": engine_name,
        "device_name": device_name,
        "max_new_tokens": max_tok,
        "arms": [
            {
                "arm_id": "arm_x7_raw_inkling_480",
                "state_sha256": sha256_bytes(format!("arm_x7_raw_inkling_480:{max_tok}").as_bytes()),
                "compile_errors": 0,
                "runtime_errors": 0,
                "differential_disagreements_caught": 0,
                "spec_disagreements_caught": 0,
                "code_disagreements_caught": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": arm1_responses,
            },
            {
                "arm_id": "arm_x7_qwen3_single_py",
                "state_sha256": sha256_bytes(format!("arm_x7_qwen3_single_py:{max_tok}").as_bytes()),
                "compile_errors": arm2_cerr,
                "runtime_errors": arm2_rerr,
                "differential_disagreements_caught": 0,
                "spec_disagreements_caught": 0,
                "code_disagreements_caught": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": arm2_responses,
            },
            {
                "arm_id": "arm_x7_x6_cross_model_direct",
                "state_sha256": sha256_bytes(format!("arm_x7_x6_cross_model_direct:{max_tok}:{max_rounds}").as_bytes()),
                "compile_errors": arm3_stats.compile_faults_caught_rust + arm3_stats.compile_faults_caught_py,
                "runtime_errors": arm3_stats.runtime_faults_caught_rust + arm3_stats.runtime_faults_caught_py,
                "differential_disagreements_caught": arm3_stats.code_disagreements_caught,
                "spec_disagreements_caught": 0,
                "code_disagreements_caught": arm3_stats.code_disagreements_caught,
                "repaired_from_disagreement": arm3_stats.repaired_from_disagreement,
                "repaired_from_fault": arm3_stats.repaired_from_fault,
                "responses": arm3_responses,
            },
            {
                "arm_id": "arm_x7_cross_model_spec_canon",
                "state_sha256": sha256_bytes(format!("arm_x7_cross_model_spec_canon:{max_tok}:{spec_tok}:{max_rounds}").as_bytes()),
                "compile_errors": arm4_compile_errs,
                "runtime_errors": arm4_runtime_errs,
                "differential_disagreements_caught": arm4_stats.spec_disagreements_caught + arm4_stats.code_disagreements_caught,
                "spec_disagreements_caught": arm4_stats.spec_disagreements_caught,
                "code_disagreements_caught": arm4_stats.code_disagreements_caught,
                "repaired_from_disagreement": arm4_rep_dis,
                "repaired_from_fault": arm4_rep_flt,
                "responses": arm4_responses,
            },
        ],
    });

    let sub_path = cfg.run_root.join("submission.json");
    let sub_str = serde_json::to_string_pretty(&submission)? + "\n";
    fs::write(&sub_path, sub_str.as_bytes())?;
    let sub_sha256 = sha256_file(&sub_path)?;

    let grade_dir = cfg.run_root.join("external_grade");
    if grade_dir.exists() {
        fs::remove_dir_all(&grade_dir)?;
    }
    let g1 = Command::new(envlab_bin)
        .arg("grade-zero-chk-sym-submission")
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
        .with_context(|| format!("spawn {} grade 1", envlab_bin.display()))?;
    if !g1.status.success() {
        bail!(
            "1st external grade failed (rc={:?}): {}",
            g1.status.code(),
            String::from_utf8_lossy(&g1.stderr)
        );
    }
    if !grade_dir.join("COMPLETE").is_file() {
        bail!("1st external grade missing COMPLETE marker");
    }

    // Strictly verify 2nd replay is REFUSED with rc = 1!
    let replay_dir = cfg.run_root.join("external_replay_check");
    if replay_dir.exists() {
        fs::remove_dir_all(&replay_dir)?;
    }
    let g2 = Command::new(envlab_bin)
        .arg("grade-zero-chk-sym-submission")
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
        .with_context(|| format!("spawn {} grade 2 replay check", envlab_bin.display()))?;
    let replay_rc = g2.status.code().unwrap_or(-1);
    let replay_stderr = String::from_utf8_lossy(&g2.stderr).to_string();
    if replay_rc != 1 || !replay_stderr.contains("ALREADY been consumed") || replay_dir.exists() {
        bail!(
            "2nd replay refusal invariant failed: rc={replay_rc}, dir_exists={}, stderr={replay_stderr}",
            replay_dir.exists()
        );
    }

    let verdict_bytes = fs::read(grade_dir.join("aggregate_verdict.json"))?;
    let receipt_bytes = fs::read(grade_dir.join("receipt.json"))?;
    let external_verdict: Value = serde_json::from_slice(&verdict_bytes)?;
    let external_receipt: Value = serde_json::from_slice(&receipt_bytes)?;

    let result = sort_json_value(&json!({
        "format": SPEC_CANON_LOCKBOX_FORMAT,
        "wave": "wave-x7",
        "title": "Wave X7: Cross-Model Canonical Spec-IR Alignment (Inkling-2-Mini <-> Qwen3-8B) + 3-Way Differential Verification on Blind Single-Use External Lockbox v3",
        "date_utc": "2026-11-28",
        "scope_qualifier": "Standalone blind single-use external `environment-lab` lockbox (`envlab-zero-chk-sym-lockbox-v3`, 4x8=32 stripped `expected=={}` tasks, 0 public checks, 100% disjoint from v1 and v2, including TWO deeply nested multi-stage stateful dispatch families) evaluated on Inkling-2-Mini-UD-Q4_K_M (llama.cpp CUDA) + Qwen3-8B (native swarm-cuda) on DGX Spark GB10; separate from Pure-Rust simulator VAL campaigns.",
        "target_provenance": {
            "regime": "cross_model_canonical_spec_ir_alignment_blind_external_lockbox",
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "retries_beyond_protocol": 0,
            "sidecar": Value::Null,
            "alpha_spent": 0.0,
            "public_checks_per_prompt": 0,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "prompt_caching_disabled": true,
            "decoding": {
                "temperature": 0.0,
                "seed": 42,
                "inkling_thinking_effort_level": 0,
                "qwen3_thinking_disabled": true,
                "max_new_tokens_synthesis_all_4_arms": max_tok,
                "spec_ir_max_new_tokens": spec_tok,
                "max_rounds": max_rounds,
                "boundary_probes_per_task": 12,
                "inkling_parallel_slots": slots,
                "qwen3_batch_size": cfg.qwen3_batch_size,
            },
        },
        "campaign_ledger_status": {
            "campaign_id": "continual-multitask-20261125",
            "status": "ACTIVE",
            "latest_verdict": "ADVANCE",
            "latest_promoted_checkpoint": "f5d0ef27",
            "remaining_alpha": 0.04,
            "no_advance_streak": "0/5",
            "wave_x7_alpha_spent": 0.0,
            "production_bundle_untouched": true,
        },
        "frozen_provenance_commits": {
            "environment_lab_pre_consumption_commit": cfg.envlab_commit,
            "rsi_lab_pre_consumption_commit": cfg.rsilab_commit,
        },
        "models_and_engines": {
            "model_a_rust_dsl": {
                "name": cfg.inkling_model_name,
                "sha256": cfg.inkling_model_sha256,
                "engine": format!("llama.cpp llama-server CUDA SM121a (-np {slots})"),
            },
            "model_b_python_ast": {
                "name": cfg.qwen3_model_name,
                "sha256": cfg.qwen3_model_sha256,
                "engine": format!("swarm-cuda ResidentQwen3Encoder (BF16 KV-cached greedy batch B={})", cfg.qwen3_batch_size),
            },
            "spec_ir_vm": "Pure-Rust Canonical Spec-IR Ordered Guarded-Rule Table parser & trace-recording evaluator (INIT/LOOP/PRE/RULE 1..K/POST/FINAL, checked i64, min/max/clamp, AST<=512, loop<=512, fuel<=4096)",
            "rust_dsl_vm": "Pure-Rust compile_dsl_to_bytecode (&&, ||, !, and/or/not, bounded for-loops, checked i64) + execute_bytecode",
            "python_ast_sandbox": "Independent pure-Rust indentation-sensitive Python-subset AST parser & tree-walking interpreter (0 eval/exec, 0 Python subprocess, whitelisted min/max/range only, floor-div // only, AST<=512, loop<=512, fuel<=4096, checked i64)",
        },
        "pre_gpu_verifications": {
            "python_sandbox_security_negative_tests_passed": true,
            "spec_ir_security_negative_tests_passed": true,
            "boolean_logic_cross_vm_parity_passed": true,
            "three_way_vm_parity_passed": true,
            "stripped_public_tasks_verified_zero_check_32_of_32": tasks.len() == 32,
            "all_384_boundary_probes_positive_verified": true,
        },
        "timing_and_cap_disclosure": {
            "total_gpu_wall_sec": (total_gpu_wall_sec * 1000.0).round() / 1000.0,
            "arm_wall_sec": {
                "arm_x7_raw_inkling_480": (arm1_wall_sec * 1000.0).round() / 1000.0,
                "arm_x7_qwen3_single_py": (arm2_wall_sec * 1000.0).round() / 1000.0,
                "arm_x7_x6_cross_model_direct": (arm3_wall_sec * 1000.0).round() / 1000.0,
                "arm_x7_cross_model_spec_canon": (arm4_wall_sec * 1000.0).round() / 1000.0,
            },
            "dev_gpu_cap_sec": DEV_GPU_HARD_CAP_SECS,
            "wave_x7_wall_cap_sec": cfg.gpu_wall_cap_secs,
            "within_dev_gpu_cap": total_gpu_wall_sec <= DEV_GPU_HARD_CAP_SECS,
            "within_wave_x7_wall_cap": total_gpu_wall_sec <= cfg.gpu_wall_cap_secs,
            "inkling_telemetry": telemetry_to_json(&inkling.telemetry()),
            "qwen3_telemetry": telemetry_to_json(&qwen3.telemetry()),
        },
        "arms_internal_telemetry": {
            "arm_x7_x6_cross_model_direct": arm3_stats,
            "arm_x7_cross_model_spec_canon": arm4_stats,
        },
        "external_lockbox_audit": {
            "lockbox_id": lockbox_id,
            "public_tasks_sha256": manifest["public_tasks_sha256"],
            "sealed_contracts_sha256": manifest["sealed_contracts_sha256"],
            "submission_sha256": sub_sha256,
            "aggregate_verdict_sha256": sha256_bytes(&verdict_bytes),
            "receipt_sha256": sha256_bytes(&receipt_bytes),
            "second_replay_refused_rc1": true,
            "second_replay_exit_code": replay_rc,
            "cohort_digests": manifest["cohort_digests"],
            "external_receipt": external_receipt,
            "external_aggregate_verdict": external_verdict,
        },
        "verdict": external_verdict["decision"],
    }));

    let serialized = serde_json::to_string_pretty(&result)? + "\n";
    assert_no_host_or_ip_leaks(&result, &serialized)?;

    let out_path = cfg
        .results_out
        .clone()
        .unwrap_or_else(|| cfg.run_root.join(SPEC_CANON_LOCKBOX_RESULTS_FILE));
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serialized.as_bytes())?;
    Ok(result)
}

pub fn run_spec_canon_lockbox(cfg: &SpecCanonLockboxConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.pre_gpu_only {
        struct DummyInkling;
        impl InklingCompleter for DummyInkling {
            fn complete(&self, _: &str, _: &str, _: usize, _: &[&str]) -> Result<LlmSolveOutput> {
                bail!("dummy inkling should not be called in --pre-gpu-only mode");
            }
            fn telemetry(&self) -> ModelTelemetry {
                ModelTelemetry::default()
            }
        }
        struct DummyQwen3;
        impl Qwen3BatchCompleter for DummyQwen3 {
            fn complete_batch(
                &mut self,
                _: &[String],
                _: usize,
                _: &[&str],
            ) -> Result<Vec<LlmSolveOutput>> {
                bail!("dummy qwen3 should not be called in --pre-gpu-only mode");
            }
            fn telemetry(&self) -> ModelTelemetry {
                ModelTelemetry::default()
            }
            fn device_name(&self) -> String {
                "pre_gpu_check".into()
            }
        }
        let mut q = DummyQwen3;
        return run_spec_canon_lockbox_with_backends(cfg, &DummyInkling, &mut q);
    }

    #[cfg(feature = "cuda")]
    {
        let llama_url = cfg
            .llama_url
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--llama-url is required for live GPU run"))?;
        let qwen3_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU run"))?;
        let inkling = InklingHttpClient::from_url(llama_url)?;
        let mut qwen3 = Qwen3LiveBatchClient::load(
            qwen3_dir,
            cfg.max_qwen3_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            cfg.qwen3_batch_size,
        )?;
        run_spec_canon_lockbox_with_backends(cfg, &inkling, &mut qwen3)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("spec-canon-lockbox live GPU mode requires `--features cuda`");
    }
}

// ---------------------------------------------------------------------------
// Comprehensive CPU Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = SpecCanonLockboxConfig::default();
        assert!(!cfg.enabled);
        let rep = run_spec_canon_lockbox(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["inkling_calls"], 0);
        assert_eq!(rep["qwen3_calls"], 0);
    }

    #[test]
    fn spec_ir_security_and_three_way_vm_parity_pass() {
        run_python_sandbox_security_tests().unwrap();
        verify_rust_python_boolean_cross_vm_parity().unwrap();
        run_spec_ir_security_tests().unwrap();
        verify_three_way_vm_parity().unwrap();
    }

    #[test]
    fn spec_ir_catches_post_vs_else_scoping_bug_with_exact_step_diff() {
        let params: Vec<String> = [
            "heat0",
            "draw0",
            "steps",
            "low_heat",
            "peak_heat",
            "intake",
            "tariff",
            "surcharge",
            "max_heat",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        // Correct Spec-IR: `d = max(18, d + (h % 13) - 6)` in `POST:`
        let good_spec = "\
INIT: h = heat0; d = draw0; tax = 0
LOOP i = 0..steps:
PRE: gain = intake + (i % 4) * 14
RULE 1: IF h >= peak_heat and gain >= d THEN extra = gain - d; h = min(max_heat, h + extra // 4); tax = max(0, tax - extra // 3)
RULE 2: ELIF h < low_heat or d > gain + h THEN gap = max(0, d - gain); tax = tax + (gap * tariff) // 9 + surcharge; h = min(max_heat, h + low_heat // 2)
RULE 3: ELIF gain >= d THEN h = min(max_heat, h + gain - d)
RULE 4: ELSE pull = min(h, d - gain); h = h - pull; tax = tax + ((d - gain - pull) * tariff) // 9
POST: d = max(18, d + (h % 13) - 6)
FINAL 1: IF h >= low_heat and tax <= surcharge * 3 THEN RETURN h * 2 + surcharge * 2 - min(h, tax // 2)
FINAL 2: ELSE RETURN h + max_heat // 4 + tax // 3
END_SPEC";

        // Buggy Spec-IR (exact Wave X5/X6 failure mode!): `d = ...` trapped inside `RULE 4`, `POST: NONE`!
        let buggy_spec = "\
INIT: h = heat0; d = draw0; tax = 0
LOOP i = 0..steps:
PRE: gain = intake + (i % 4) * 14
RULE 1: IF h >= peak_heat and gain >= d THEN extra = gain - d; h = min(max_heat, h + extra // 4); tax = max(0, tax - extra // 3)
RULE 2: ELIF h < low_heat or d > gain + h THEN gap = max(0, d - gain); tax = tax + (gap * tariff) // 9 + surcharge; h = min(max_heat, h + low_heat // 2)
RULE 3: ELIF gain >= d THEN h = min(max_heat, h + gain - d)
RULE 4: ELSE pull = min(h, d - gain); h = h - pull; tax = tax + ((d - gain - pull) * tariff) // 9; d = max(18, d + (h % 13) - 6)
POST: NONE
FINAL 1: IF h >= low_heat and tax <= surcharge * 3 THEN RETURN h * 2 + surcharge * 2 - min(h, tax // 2)
FINAL 2: ELSE RETURN h + max_heat // 4 + tax // 3
END_SPEC";

        let base = vec![230, 195, 9, 115, 340, 165, 19, 48, 640];
        let probes = generate_12_boundary_probes(&base, 0);
        assert_eq!(probes.len(), 12);

        let ev_good = eval_spec_ir_on_probes(good_spec, &params, &probes);
        let ev_buggy = eval_spec_ir_on_probes(buggy_spec, &params, &probes);
        let (tr_g, tr_b) = match (ev_good, ev_buggy) {
            (
                SpecProbeEvalResult::Ok { traces: tg, .. },
                SpecProbeEvalResult::Ok { traces: tb, .. },
            ) => (tg, tb),
            other => panic!("unexpected spec eval: {other:?}"),
        };
        let di = tr_g
            .iter()
            .zip(tr_b.iter())
            .position(|(a, b)| a.return_value != b.return_value)
            .expect("12 boundary probes MUST catch POST vs RULE 4 scoping bug");
        let (fb_g, fb_b) = format_spec_divergence_pair(&params, &probes[di], &tr_g[di], &tr_b[di]);
        assert!(
            fb_g.contains("(POST)"),
            "expected earliest divergence pinpointed to POST phase, got: {fb_g}"
        );
        assert!(
            fb_b.contains("(POST)"),
            "expected symmetric POST pinpointing, got: {fb_b}"
        );
    }

    #[test]
    fn spec_ir_handles_prefilled_continuation_and_compound_booleans() {
        let params: Vec<String> = [
            "cap0",
            "jobs0",
            "steps",
            "min_cap",
            "line_rate",
            "supply",
            "cycle_mod",
            "grid_max",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        // Simulated continuation right after prefilled `SPEC_IR:\nINIT: `
        let cont = "cap = cap0; jobs = jobs0; routed = 0; run = 0
LOOP i = 0..steps:
PRE: jobs = min(grid_max * 3, jobs + supply + (i % 5) * 6); slot = (i + cap) % cycle_mod
RULE 1: IF (slot == 0 or run >= 2) and cap >= min_cap THEN tx = min(jobs, line_rate + run * 7); jobs = jobs - tx; routed = routed + tx; cap = max(0, cap - min_cap // 2 - 4); run = run + 1
RULE 2: ELIF cap < min_cap and not (jobs == 0) THEN cap = min(grid_max, cap + min_cap + 10); trickle = min(jobs, line_rate // 4); jobs = jobs - trickle; routed = routed + trickle; run = 0
RULE 3: ELSE cap = min(grid_max, cap + min_cap // 3 + 5); run = 0
POST: NONE
FINAL 1: IF cap >= min_cap and jobs <= line_rate THEN RETURN routed * 2 + cap + run * 8.
FINAL 2: ELIF routed >= grid_max or run >= 2 THEN RETURN routed + cap // 3 + jobs // 4.
FINAL 3: ELSE RETURN routed + cap + jobs // 5.
";
        let ir = compile_canonical_spec_ir(cont, &params).expect("compile continuation");
        let args = [160, 240, 10, 95, 110, 65, 5, 460];
        let tr = eval_canonical_spec_ir(&ir, &args).expect("eval");
        assert!(tr.return_value > 0);
        assert_eq!(tr.steps.len(), 10);
    }

    #[test]
    fn leak_firewall_rejects_host_paths_and_ips() {
        let bad = json!({"info": "connected to 192.168.0.12"});
        let s = serde_json::to_string(&bad).unwrap();
        assert!(assert_no_host_or_ip_leaks(&bad, &s).is_err());

        let good = json!({"info": "spark-gb10", "verdict": "ADVANCE_BLIND_LOCKBOX"});
        let sg = serde_json::to_string(&good).unwrap();
        assert!(assert_no_host_or_ip_leaks(&good, &sg).is_ok());
    }
}

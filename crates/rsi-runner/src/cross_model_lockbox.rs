//! Wave X6: Cross-Model Zero-Check Differential Verification (`Inkling-2-Mini` <-> `Qwen3-8B`)
//! on a Brand-New Blind Single-Use External `environment-lab` Lockbox (`envlab-zero-chk-sym-lockbox-v2`).
//!
//! Directly addresses Wave X5's finding (`NO_ADVANCE`, `28/32` vs `0/32`, `4/8` correlated
//! same-model false consensus on `zchk_grid_battery_dispatch`) by testing whether **cross-model
//! diversity** (`Inkling-2-Mini` writing Rust-DSL <-> `Qwen3-8B` native CUDA writing independent
//! pure-integer Python-AST + differential witness counterexample repair) eliminates correlated
//! false consensus (`false_consensus == 0`) on a 100% disjoint blind lockbox (`expected == {}`,
//! `0` public checks per prompt, `rc = 1` refusal on 2nd replay).
//!
//! Strictly default-off (`--enable-experiment`, `alpha_spent = 0.0`, `teacher_calls = 0`,
//! `optimizer_updates = 0`, `ground_truth_peeking = false`, `cross_arm_memoization = false`,
//! CLI-only model/server/lockbox paths, zero host-local paths or IPs in code or JSON output,
//! strict GPU wall-clock budget `<= 1,400s` < `1,800s` dev GPU cap).

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
#[cfg(feature = "cuda")]
use crate::skill_cache::Qwen3GpuSolver;
use crate::skill_cache::{
    LlmSolveOutput, SkillValue, assert_writable_skill_cache_dir, execute_bytecode,
    parse_llm_integer_answer, validate_preconditions,
};
use crate::tts_synthesis::{
    ParsedPromptProblem, build_synthesis_chat_prompt, compile_dsl_to_bytecode,
    parse_prompt_problem,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const CROSS_MODEL_LOCKBOX_FORMAT: &str = "rwkv-clm-cross-model-zero-chk-lockbox/1";
pub const CROSS_MODEL_LOCKBOX_RESULTS_FILE: &str = "WAVE_X6_CROSS_MODEL_RESULTS.json";
pub const DEFAULT_CROSS_MODEL_RUN_ROOT: &str = "runs/wave-x6/20261128-cross-model-run";
pub const DEFAULT_CROSS_MODEL_LOCKBOX_ID: &str = "envlab-zero-chk-sym-lockbox-v2";
pub const ENVLAB_ZERO_CHK_PUBLIC_SCHEMA: &str = "environment-lab.zero-chk-sym-public-tasks.v1";
pub const ENVLAB_ZERO_CHK_SUBMISSION_SCHEMA: &str = "environment-lab.zero-chk-sym-submission.v1";
pub const DEFAULT_CROSS_MODEL_MAX_NEW_TOKENS: usize = 480;
pub const DEFAULT_CROSS_MODEL_MAX_ROUNDS: usize = 2;
pub const DEFAULT_CROSS_MODEL_WALL_CAP_SECS: f64 = 1400.0;
pub const DEV_GPU_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_INKLING_PARALLEL_SLOTS: usize = 4;
pub const DEFAULT_QWEN3_BATCH_SIZE: usize = 8;

const MAX_PY_AST_NODES: usize = 512;
const MAX_PY_LOOP_BOUND: usize = 512;
const MAX_PY_FUEL: usize = 4096;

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
// Configuration, Firewalls & Default-Off Contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossModelLockboxConfig {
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

impl Default for CrossModelLockboxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_CROSS_MODEL_RUN_ROOT),
            results_out: None,
            llama_url: None,
            qwen3_dir: None,
            max_qwen3_layers: None,
            require_cuda: true,
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            attempt_id: "wave-x6-cross-model-zero-chk-lockbox-v2".into(),
            max_new_tokens: DEFAULT_CROSS_MODEL_MAX_NEW_TOKENS,
            max_rounds: DEFAULT_CROSS_MODEL_MAX_ROUNDS,
            gpu_wall_cap_secs: DEFAULT_CROSS_MODEL_WALL_CAP_SECS,
            inkling_parallel_slots: DEFAULT_INKLING_PARALLEL_SLOTS,
            qwen3_batch_size: DEFAULT_QWEN3_BATCH_SIZE,
            envlab_commit: "unpinned".into(),
            rsilab_commit: "unpinned".into(),
            inkling_model_name: "Inkling-2-Mini-UD-Q4_K_M.gguf".into(),
            inkling_model_sha256:
                "78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae".into(),
            qwen3_model_name: "Qwen/Qwen3-8B (BF16 safetensors)".into(),
            qwen3_model_sha256: "uncomputed".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": CROSS_MODEL_LOCKBOX_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "inkling_calls": 0,
        "qwen3_calls": 0,
        "tasks_evaluated": 0,
        "message": "cross-model-lockbox is strictly default-off; pass --enable-experiment to execute"
    }))
}

/// Write-path firewall for Wave X6 `--out` artifact path: blocks VAL, active campaigns,
/// production bundle, configs, populations, protected, sealed_contracts, crates, docs, data.
pub fn assert_writable_cross_model_out_path(path: &Path, label: &str) -> Result<()> {
    assert_writable_skill_cache_dir(path, label)?;
    let lower = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    for forbidden in [
        "runs/coord",
        "best/bundle",
        "configs/",
        "/configs",
        "data/",
        "/data",
        "docs/",
        "/docs",
        "crates/",
        "/crates",
        "val_pool",
        "campaign_ledger",
        "sealed_contracts",
        "protected/",
        "populations/",
    ] {
        if lower.contains(forbidden) {
            bail!(
                "write-path firewall refused {label} matching protected token `{forbidden}`: {}",
                path.display()
            );
        }
    }
    Ok(())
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

// ---------------------------------------------------------------------------
// Strict Pure-Rust Sandboxed Pure-Integer Python-Subset AST Parser & Evaluator
// (ZERO eval/exec, ZERO external Python process, independent of Rust-DSL VM!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PySandboxError {
    pub stage: &'static str,
    pub msg: String,
}

impl PySandboxError {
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

impl std::fmt::Display for PySandboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.stage, self.msg)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PyTok {
    Ident(String),
    Int(i64),
    Plus,
    Minus,
    Star,
    FloorDiv,
    Percent,
    PlusEq,
    MinusEq,
    StarEq,
    FloorDivEq,
    PercentEq,
    Eq,
    EqEq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    LParen,
    RParen,
    Comma,
    Colon,
    Newline,
    Indent,
    Dedent,
    Eof,
}

pub fn extract_python_source(raw: &str, param_names: &[String]) -> String {
    let mut txt = raw.trim_end().to_string();
    // Strip leading empty lines
    while let Some(idx) = txt.find('\n') {
        if txt[..idx].trim().is_empty() {
            txt = txt[idx + 1..].to_string();
        } else {
            break;
        }
    }
    // Strip leading ```python / ```py / ``` fence
    let trimmed_start = txt.trim_start();
    if let Some(rest) = trimmed_start.strip_prefix("```") {
        let after_lang = rest.split_once('\n').map(|(_, b)| b).unwrap_or("");
        txt = after_lang.to_string();
    }
    if let Some(pos) = txt.find("```") {
        txt.truncate(pos);
        txt = txt.trim_end().to_string();
    }
    let lines: Vec<&str> = txt
        .lines()
        .filter(|ln| !ln.trim().is_empty())
        .collect();
    if lines.is_empty() {
        return format!("def solve({}):\n    pass\n", param_names.join(", "));
    }
    // Compute minimal common leading whitespace (spaces) across non-empty lines
    let min_indent = lines
        .iter()
        .map(|ln| ln.bytes().take_while(|&b| b == b' ').count())
        .min()
        .unwrap_or(0);
    let dedented: Vec<&str> = lines
        .iter()
        .map(|ln| &ln[min_indent.min(ln.len())..])
        .collect();
    if dedented[0].trim_start().starts_with("def ") {
        format!("{}\n", dedented.join("\n"))
    } else {
        let mut out = format!("def solve({}):\n", param_names.join(", "));
        for ln in dedented {
            out.push_str("    ");
            out.push_str(ln);
            out.push('\n');
        }
        out
    }
}

fn tokenize_python(src: &str) -> std::result::Result<Vec<PyTok>, PySandboxError> {
    let mut tokens = Vec::new();
    let mut indent_stack: Vec<usize> = vec![0];
    let mut paren_depth: usize = 0;

    for (line_no, raw_line) in src.lines().enumerate() {
        let line_num = line_no + 1;
        // Strip trailing CR if any
        let line = raw_line.trim_end_matches('\r');
        // Check if blank or comment-only
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if paren_depth == 0 {
            let mut indent = 0usize;
            for b in line.bytes() {
                if b == b' ' {
                    indent += 1;
                } else if b == b'\t' {
                    return Err(PySandboxError::compile(format!(
                        "line {line_num}: tabs forbidden in indentation"
                    )));
                } else {
                    break;
                }
            }
            let top = *indent_stack.last().unwrap_or(&0);
            if indent > top {
                indent_stack.push(indent);
                tokens.push(PyTok::Indent);
            } else if indent < top {
                while let Some(&cur) = indent_stack.last() {
                    if cur > indent {
                        indent_stack.pop();
                        tokens.push(PyTok::Dedent);
                    } else {
                        break;
                    }
                }
                if *indent_stack.last().unwrap_or(&0) != indent {
                    return Err(PySandboxError::compile(format!(
                        "line {line_num}: inconsistent dedent to {indent} spaces"
                    )));
                }
            }
        }

        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b' ' || b == b'\t' {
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
                if i < bytes.len() && (bytes[i] == b'.' || bytes[i] == b'e' || bytes[i] == b'E') {
                    return Err(PySandboxError::compile(format!(
                        "line {line_num}: float literal forbidden"
                    )));
                }
                let v = line[start..i].parse::<i64>().map_err(|_| {
                    PySandboxError::compile(format!(
                        "line {line_num}: integer literal out of i64 range"
                    ))
                })?;
                tokens.push(PyTok::Int(v));
                continue;
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let ident = &line[start..i];
                if ident.starts_with("__") {
                    return Err(PySandboxError::compile(format!(
                        "line {line_num}: dunder name forbidden: {ident}"
                    )));
                }
                if matches!(
                    ident,
                    "import"
                        | "from"
                        | "as"
                        | "class"
                        | "lambda"
                        | "while"
                        | "try"
                        | "except"
                        | "finally"
                        | "with"
                        | "global"
                        | "nonlocal"
                        | "del"
                        | "yield"
                        | "assert"
                        | "raise"
                        | "async"
                        | "await"
                        | "break"
                        | "continue"
                        | "is"
                        | "True"
                        | "False"
                        | "None"
                ) {
                    return Err(PySandboxError::compile(format!(
                        "line {line_num}: forbidden keyword/constant `{ident}`"
                    )));
                }
                tokens.push(PyTok::Ident(ident.to_string()));
                continue;
            }
            match b {
                b'+' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                        tokens.push(PyTok::PlusEq);
                        i += 2;
                    } else {
                        tokens.push(PyTok::Plus);
                        i += 1;
                    }
                }
                b'-' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                        tokens.push(PyTok::MinusEq);
                        i += 2;
                    } else {
                        tokens.push(PyTok::Minus);
                        i += 1;
                    }
                }
                b'*' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                        return Err(PySandboxError::compile(format!(
                            "line {line_num}: exponentiation `**` forbidden"
                        )));
                    } else if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                        tokens.push(PyTok::StarEq);
                        i += 2;
                    } else {
                        tokens.push(PyTok::Star);
                        i += 1;
                    }
                }
                b'/' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                        if i + 2 < bytes.len() && bytes[i + 2] == b'=' {
                            tokens.push(PyTok::FloorDivEq);
                            i += 3;
                        } else {
                            tokens.push(PyTok::FloorDiv);
                            i += 2;
                        }
                    } else {
                        return Err(PySandboxError::compile(format!(
                            "line {line_num}: float true division `/` forbidden (use `//`)"
                        )));
                    }
                }
                b'%' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                        tokens.push(PyTok::PercentEq);
                        i += 2;
                    } else {
                        tokens.push(PyTok::Percent);
                        i += 1;
                    }
                }
                b'=' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                        tokens.push(PyTok::EqEq);
                        i += 2;
                    } else {
                        tokens.push(PyTok::Eq);
                        i += 1;
                    }
                }
                b'!' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                        tokens.push(PyTok::Neq);
                        i += 2;
                    } else {
                        return Err(PySandboxError::compile(format!(
                            "line {line_num}: unexpected `!` (use `not`)"
                        )));
                    }
                }
                b'<' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                        tokens.push(PyTok::Le);
                        i += 2;
                    } else {
                        tokens.push(PyTok::Lt);
                        i += 1;
                    }
                }
                b'>' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                        tokens.push(PyTok::Ge);
                        i += 2;
                    } else {
                        tokens.push(PyTok::Gt);
                        i += 1;
                    }
                }
                b'(' => {
                    paren_depth += 1;
                    tokens.push(PyTok::LParen);
                    i += 1;
                }
                b')' => {
                    if paren_depth == 0 {
                        return Err(PySandboxError::compile(format!(
                            "line {line_num}: unmatched `)`"
                        )));
                    }
                    paren_depth -= 1;
                    tokens.push(PyTok::RParen);
                    i += 1;
                }
                b',' => {
                    tokens.push(PyTok::Comma);
                    i += 1;
                }
                b':' => {
                    tokens.push(PyTok::Colon);
                    i += 1;
                }
                b'\'' | b'"' => {
                    return Err(PySandboxError::compile(format!(
                        "line {line_num}: string literal forbidden"
                    )));
                }
                b'.' => {
                    return Err(PySandboxError::compile(format!(
                        "line {line_num}: attribute access / float `.` forbidden"
                    )));
                }
                b'[' | b']' | b'{' | b'}' => {
                    return Err(PySandboxError::compile(format!(
                        "line {line_num}: container/comprehension token `{}` forbidden",
                        b as char
                    )));
                }
                _ => {
                    return Err(PySandboxError::compile(format!(
                        "line {line_num}: forbidden character {:?}",
                        b as char
                    )));
                }
            }
        }
        if paren_depth == 0 {
            tokens.push(PyTok::Newline);
        }
    }
    if paren_depth != 0 {
        return Err(PySandboxError::compile("unclosed `(`"));
    }
    while indent_stack.len() > 1 {
        indent_stack.pop();
        tokens.push(PyTok::Dedent);
    }
    tokens.push(PyTok::Eof);
    Ok(tokens)
}

#[derive(Debug, Clone)]
pub(crate) enum PyBinOp {
    Add,
    Sub,
    Mul,
    FloorDiv,
    Mod,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PyCmpOp {
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone)]
pub(crate) enum PyExpr {
    Int(i64),
    Var(String),
    UnaryPlus(Box<PyExpr>),
    UnaryNeg(Box<PyExpr>),
    UnaryNot(Box<PyExpr>),
    BinOp(PyBinOp, Box<PyExpr>, Box<PyExpr>),
    Compare {
        first: Box<PyExpr>,
        rest: Vec<(PyCmpOp, PyExpr)>,
    },
    BoolAnd(Vec<PyExpr>),
    BoolOr(Vec<PyExpr>),
    IfExp {
        test: Box<PyExpr>,
        body: Box<PyExpr>,
        orelse: Box<PyExpr>,
    },
    Call {
        func: String,
        args: Vec<PyExpr>,
    },
}

#[derive(Debug, Clone)]
pub(crate) enum PyStmt {
    Pass,
    Assign {
        targets: Vec<String>,
        values: Vec<PyExpr>,
    },
    AugAssign {
        target: String,
        op: PyBinOp,
        value: PyExpr,
    },
    If {
        cond: PyExpr,
        then_body: Vec<PyStmt>,
        else_body: Vec<PyStmt>,
    },
    ForRange {
        var: String,
        range_args: Vec<PyExpr>,
        body: Vec<PyStmt>,
    },
    Return(PyExpr),
}

#[derive(Debug, Clone)]
pub struct SandboxedPyFunction {
    pub params: Vec<String>,
    pub(crate) body: Vec<PyStmt>,
}

struct PyParser {
    toks: Vec<PyTok>,
    pos: usize,
    nodes: usize,
}

impl PyParser {
    fn new(toks: Vec<PyTok>) -> Self {
        Self {
            toks,
            pos: 0,
            nodes: 0,
        }
    }

    fn bump_node(&mut self) -> std::result::Result<(), PySandboxError> {
        self.nodes += 1;
        if self.nodes > MAX_PY_AST_NODES {
            return Err(PySandboxError::compile(format!(
                "AST too large (>{MAX_PY_AST_NODES} nodes)"
            )));
        }
        Ok(())
    }

    fn peek(&self) -> &PyTok {
        self.toks.get(self.pos).unwrap_or(&PyTok::Eof)
    }

    fn peek_n(&self, offset: usize) -> &PyTok {
        self.toks.get(self.pos + offset).unwrap_or(&PyTok::Eof)
    }

    fn next(&mut self) -> PyTok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek(), PyTok::Newline) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, want: &PyTok) -> std::result::Result<(), PySandboxError> {
        let got = self.next();
        if &got == want {
            Ok(())
        } else {
            Err(PySandboxError::compile(format!(
                "expected {want:?}, got {got:?}"
            )))
        }
    }

    fn expect_kw(&mut self, kw: &str) -> std::result::Result<(), PySandboxError> {
        match self.next() {
            PyTok::Ident(s) if s == kw => Ok(()),
            other => Err(PySandboxError::compile(format!(
                "expected keyword `{kw}`, got {other:?}"
            ))),
        }
    }

    fn expect_ident(&mut self) -> std::result::Result<String, PySandboxError> {
        match self.next() {
            PyTok::Ident(s) => Ok(s),
            other => Err(PySandboxError::compile(format!(
                "expected identifier, got {other:?}"
            ))),
        }
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), PyTok::Ident(s) if s == kw)
    }

    fn parse_function(
        &mut self,
        expected_params: &[String],
    ) -> std::result::Result<SandboxedPyFunction, PySandboxError> {
        self.skip_newlines();
        self.expect_kw("def")?;
        let fname = self.expect_ident()?;
        if fname != "solve" {
            return Err(PySandboxError::compile(format!(
                "top-level function must be named `solve`, got `{fname}`"
            )));
        }
        self.expect(&PyTok::LParen)?;
        let mut params = Vec::new();
        if !matches!(self.peek(), PyTok::RParen) {
            loop {
                params.push(self.expect_ident()?);
                if matches!(self.peek(), PyTok::Comma) {
                    self.next();
                    if matches!(self.peek(), PyTok::RParen) {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.expect(&PyTok::RParen)?;
        self.expect(&PyTok::Colon)?;
        if params != expected_params {
            return Err(PySandboxError::compile(format!(
                "param mismatch: got {params:?}, expected {expected_params:?}"
            )));
        }
        let body = self.parse_suite()?;
        self.skip_newlines();
        if !matches!(self.peek(), PyTok::Eof) {
            return Err(PySandboxError::compile(
                "must contain exactly one top-level `def solve(...)`",
            ));
        }
        Ok(SandboxedPyFunction { params, body })
    }

    fn parse_suite(&mut self) -> std::result::Result<Vec<PyStmt>, PySandboxError> {
        if matches!(self.peek(), PyTok::Newline) {
            self.skip_newlines();
            self.expect(&PyTok::Indent)?;
            let mut stmts = Vec::new();
            loop {
                self.skip_newlines();
                if matches!(self.peek(), PyTok::Dedent | PyTok::Eof) {
                    break;
                }
                stmts.push(self.parse_stmt()?);
            }
            self.expect(&PyTok::Dedent)?;
            if stmts.is_empty() {
                return Err(PySandboxError::compile("empty indented block"));
            }
            Ok(stmts)
        } else {
            // Single-line simple statement suite (e.g. `if a > 0: return 1`)
            let st = self.parse_simple_stmt()?;
            Ok(vec![st])
        }
    }

    fn parse_stmt(&mut self) -> std::result::Result<PyStmt, PySandboxError> {
        self.bump_node()?;
        if self.is_kw("if") {
            self.parse_if()
        } else if self.is_kw("for") {
            self.parse_for()
        } else {
            self.parse_simple_stmt()
        }
    }

    fn parse_simple_stmt(&mut self) -> std::result::Result<PyStmt, PySandboxError> {
        self.bump_node()?;
        let st = if self.is_kw("pass") {
            self.next();
            PyStmt::Pass
        } else if self.is_kw("return") {
            self.next();
            if matches!(self.peek(), PyTok::Newline | PyTok::Dedent | PyTok::Eof) {
                return Err(PySandboxError::compile("empty return forbidden"));
            }
            let e = self.parse_expr()?;
            PyStmt::Return(e)
        } else if matches!(self.peek(), PyTok::Ident(_)) {
            let first = self.expect_ident()?;
            match self.peek() {
                PyTok::PlusEq
                | PyTok::MinusEq
                | PyTok::StarEq
                | PyTok::FloorDivEq
                | PyTok::PercentEq => {
                    let op = match self.next() {
                        PyTok::PlusEq => PyBinOp::Add,
                        PyTok::MinusEq => PyBinOp::Sub,
                        PyTok::StarEq => PyBinOp::Mul,
                        PyTok::FloorDivEq => PyBinOp::FloorDiv,
                        PyTok::PercentEq => PyBinOp::Mod,
                        _ => unreachable!(),
                    };
                    let val = self.parse_expr()?;
                    PyStmt::AugAssign {
                        target: first,
                        op,
                        value: val,
                    }
                }
                PyTok::Eq => {
                    self.next();
                    let val = self.parse_expr()?;
                    if matches!(self.peek(), PyTok::Eq) {
                        return Err(PySandboxError::compile("chained assignment forbidden"));
                    }
                    PyStmt::Assign {
                        targets: vec![first],
                        values: vec![val],
                    }
                }
                PyTok::Comma => {
                    let mut targets = vec![first];
                    while matches!(self.peek(), PyTok::Comma) {
                        self.next();
                        targets.push(self.expect_ident()?);
                    }
                    self.expect(&PyTok::Eq)?;
                    let mut values = Vec::new();
                    let parens = matches!(self.peek(), PyTok::LParen)
                        && self.looks_like_top_tuple_rhs();
                    if parens {
                        self.next();
                    }
                    values.push(self.parse_expr()?);
                    while matches!(self.peek(), PyTok::Comma) {
                        self.next();
                        if parens && matches!(self.peek(), PyTok::RParen) {
                            break;
                        }
                        values.push(self.parse_expr()?);
                    }
                    if parens {
                        self.expect(&PyTok::RParen)?;
                    }
                    if targets.len() != values.len() {
                        return Err(PySandboxError::compile(format!(
                            "tuple unpack arity mismatch: {} targets vs {} values",
                            targets.len(),
                            values.len()
                        )));
                    }
                    PyStmt::Assign { targets, values }
                }
                other => {
                    return Err(PySandboxError::compile(format!(
                        "unexpected token {other:?} after identifier `{first}` in statement"
                    )));
                }
            }
        } else {
            return Err(PySandboxError::compile(format!(
                "unsupported statement starting with {:?}",
                self.peek()
            )));
        };
        if matches!(self.peek(), PyTok::Newline) {
            self.next();
        }
        Ok(st)
    }

    fn looks_like_top_tuple_rhs(&self) -> bool {
        // Scan inside matching parens for a top-level comma
        let mut depth = 0usize;
        let mut idx = self.pos;
        while idx < self.toks.len() {
            match &self.toks[idx] {
                PyTok::LParen => depth += 1,
                PyTok::RParen => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return false;
                    }
                }
                PyTok::Comma if depth == 1 => return true,
                PyTok::Newline | PyTok::Eof => return false,
                _ => {}
            }
            idx += 1;
        }
        false
    }

    fn parse_if(&mut self) -> std::result::Result<PyStmt, PySandboxError> {
        self.expect_kw("if")?;
        let cond = self.parse_expr()?;
        self.expect(&PyTok::Colon)?;
        let then_body = self.parse_suite()?;
        let else_body = self.parse_elif_or_else()?;
        Ok(PyStmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_elif_or_else(&mut self) -> std::result::Result<Vec<PyStmt>, PySandboxError> {
        self.skip_newlines();
        if self.is_kw("elif") {
            self.bump_node()?;
            self.next();
            let cond = self.parse_expr()?;
            self.expect(&PyTok::Colon)?;
            let then_body = self.parse_suite()?;
            let else_body = self.parse_elif_or_else()?;
            Ok(vec![PyStmt::If {
                cond,
                then_body,
                else_body,
            }])
        } else if self.is_kw("else") {
            self.next();
            self.expect(&PyTok::Colon)?;
            self.parse_suite()
        } else {
            Ok(Vec::new())
        }
    }

    fn parse_for(&mut self) -> std::result::Result<PyStmt, PySandboxError> {
        self.expect_kw("for")?;
        let var = self.expect_ident()?;
        self.expect_kw("in")?;
        let iter_name = self.expect_ident()?;
        if iter_name != "range" {
            return Err(PySandboxError::compile(format!(
                "for loop must iterate over range(...), got `{iter_name}`"
            )));
        }
        self.expect(&PyTok::LParen)?;
        let mut range_args = Vec::new();
        if !matches!(self.peek(), PyTok::RParen) {
            loop {
                range_args.push(self.parse_expr()?);
                if matches!(self.peek(), PyTok::Comma) {
                    self.next();
                } else {
                    break;
                }
            }
        }
        self.expect(&PyTok::RParen)?;
        if range_args.is_empty() || range_args.len() > 3 {
            return Err(PySandboxError::compile("range() takes 1..3 arguments"));
        }
        self.expect(&PyTok::Colon)?;
        let body = self.parse_suite()?;
        self.skip_newlines();
        if self.is_kw("else") {
            return Err(PySandboxError::compile("for-else forbidden"));
        }
        Ok(PyStmt::ForRange {
            var,
            range_args,
            body,
        })
    }

    fn parse_expr(&mut self) -> std::result::Result<PyExpr, PySandboxError> {
        let body = self.parse_or()?;
        if self.is_kw("if") {
            self.bump_node()?;
            self.next();
            let test = self.parse_or()?;
            self.expect_kw("else")?;
            let orelse = self.parse_expr()?;
            Ok(PyExpr::IfExp {
                test: Box::new(test),
                body: Box::new(body),
                orelse: Box::new(orelse),
            })
        } else {
            Ok(body)
        }
    }

    fn parse_or(&mut self) -> std::result::Result<PyExpr, PySandboxError> {
        let first = self.parse_and()?;
        if !self.is_kw("or") {
            return Ok(first);
        }
        let mut vals = vec![first];
        while self.is_kw("or") {
            self.bump_node()?;
            self.next();
            vals.push(self.parse_and()?);
        }
        Ok(PyExpr::BoolOr(vals))
    }

    fn parse_and(&mut self) -> std::result::Result<PyExpr, PySandboxError> {
        let first = self.parse_not()?;
        if !self.is_kw("and") {
            return Ok(first);
        }
        let mut vals = vec![first];
        while self.is_kw("and") {
            self.bump_node()?;
            self.next();
            vals.push(self.parse_not()?);
        }
        Ok(PyExpr::BoolAnd(vals))
    }

    fn parse_not(&mut self) -> std::result::Result<PyExpr, PySandboxError> {
        if self.is_kw("not") {
            self.bump_node()?;
            self.next();
            let inner = self.parse_not()?;
            Ok(PyExpr::UnaryNot(Box::new(inner)))
        } else {
            self.parse_comparison()
        }
    }

    fn parse_comparison(&mut self) -> std::result::Result<PyExpr, PySandboxError> {
        let first = self.parse_arith()?;
        let mut rest = Vec::new();
        loop {
            let op = match self.peek() {
                PyTok::EqEq => PyCmpOp::Eq,
                PyTok::Neq => PyCmpOp::Neq,
                PyTok::Lt => PyCmpOp::Lt,
                PyTok::Le => PyCmpOp::Le,
                PyTok::Gt => PyCmpOp::Gt,
                PyTok::Ge => PyCmpOp::Ge,
                _ => break,
            };
            self.bump_node()?;
            self.next();
            let rhs = self.parse_arith()?;
            rest.push((op, rhs));
        }
        if rest.is_empty() {
            Ok(first)
        } else {
            Ok(PyExpr::Compare {
                first: Box::new(first),
                rest,
            })
        }
    }

    fn parse_arith(&mut self) -> std::result::Result<PyExpr, PySandboxError> {
        let mut lhs = self.parse_term()?;
        loop {
            let op = match self.peek() {
                PyTok::Plus => PyBinOp::Add,
                PyTok::Minus => PyBinOp::Sub,
                _ => break,
            };
            self.bump_node()?;
            self.next();
            let rhs = self.parse_term()?;
            lhs = PyExpr::BinOp(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> std::result::Result<PyExpr, PySandboxError> {
        let mut lhs = self.parse_factor()?;
        loop {
            let op = match self.peek() {
                PyTok::Star => PyBinOp::Mul,
                PyTok::FloorDiv => PyBinOp::FloorDiv,
                PyTok::Percent => PyBinOp::Mod,
                _ => break,
            };
            self.bump_node()?;
            self.next();
            let rhs = self.parse_factor()?;
            lhs = PyExpr::BinOp(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_factor(&mut self) -> std::result::Result<PyExpr, PySandboxError> {
        match self.peek() {
            PyTok::Plus => {
                self.bump_node()?;
                self.next();
                Ok(PyExpr::UnaryPlus(Box::new(self.parse_factor()?)))
            }
            PyTok::Minus => {
                self.bump_node()?;
                self.next();
                Ok(PyExpr::UnaryNeg(Box::new(self.parse_factor()?)))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> std::result::Result<PyExpr, PySandboxError> {
        self.bump_node()?;
        match self.peek().clone() {
            PyTok::Int(v) => {
                self.next();
                Ok(PyExpr::Int(v))
            }
            PyTok::Ident(name) => {
                self.next();
                if matches!(self.peek(), PyTok::LParen) {
                    if name != "min" && name != "max" {
                        return Err(PySandboxError::compile(format!(
                            "forbidden call `{name}` (only min, max, range allowed)"
                        )));
                    }
                    self.next(); // consume '('
                    let mut args = Vec::new();
                    if !matches!(self.peek(), PyTok::RParen) {
                        loop {
                            if matches!(self.peek(), PyTok::Ident(_))
                                && matches!(self.peek_n(1), PyTok::Eq)
                            {
                                return Err(PySandboxError::compile(
                                    "keyword arguments forbidden",
                                ));
                            }
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), PyTok::Comma) {
                                self.next();
                                if matches!(self.peek(), PyTok::RParen) {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&PyTok::RParen)?;
                    if args.len() < 2 {
                        return Err(PySandboxError::compile(format!(
                            "`{name}` requires >= 2 args"
                        )));
                    }
                    Ok(PyExpr::Call { func: name, args })
                } else {
                    Ok(PyExpr::Var(name))
                }
            }
            PyTok::LParen => {
                self.next();
                let inner = self.parse_expr()?;
                self.expect(&PyTok::RParen)?;
                Ok(inner)
            }
            other => Err(PySandboxError::compile(format!(
                "unexpected token in expression: {other:?}"
            ))),
        }
    }
}

pub fn compile_sandboxed_python_ast(
    raw_src: &str,
    param_names: &[String],
) -> std::result::Result<SandboxedPyFunction, PySandboxError> {
    let src = extract_python_source(raw_src, param_names);
    let toks = tokenize_python(&src)?;
    let mut parser = PyParser::new(toks);
    parser.parse_function(param_names)
}

#[derive(Debug, Clone, Copy)]
enum PyVal {
    Int(i64),
    Bool(bool),
}

impl PyVal {
    fn as_int(self) -> std::result::Result<i64, PySandboxError> {
        match self {
            PyVal::Int(v) => Ok(v),
            PyVal::Bool(_) => Err(PySandboxError::runtime("non-integer bool value")),
        }
    }

    fn is_truthy(self) -> bool {
        match self {
            PyVal::Bool(b) => b,
            PyVal::Int(v) => v != 0,
        }
    }
}

fn py_floor_div(a: i64, b: i64) -> std::result::Result<i64, PySandboxError> {
    if b == 0 {
        return Err(PySandboxError::runtime("division by zero"));
    }
    let q = a
        .checked_div(b)
        .ok_or_else(|| PySandboxError::runtime("int64 overflow"))?;
    let r = a
        .checked_rem(b)
        .ok_or_else(|| PySandboxError::runtime("int64 overflow"))?;
    if r != 0 && ((r < 0) != (b < 0)) {
        q.checked_sub(1)
            .ok_or_else(|| PySandboxError::runtime("int64 overflow"))
    } else {
        Ok(q)
    }
}

fn py_floor_mod(a: i64, b: i64) -> std::result::Result<i64, PySandboxError> {
    if b == 0 {
        return Err(PySandboxError::runtime("modulo by zero"));
    }
    let q = py_floor_div(a, b)?;
    let qb = q
        .checked_mul(b)
        .ok_or_else(|| PySandboxError::runtime("int64 overflow"))?;
    a.checked_sub(qb)
        .ok_or_else(|| PySandboxError::runtime("int64 overflow"))
}

struct PyEvalCtx {
    env: BTreeMap<String, i64>,
    fuel: usize,
}

impl PyEvalCtx {
    fn tick(&mut self) -> std::result::Result<(), PySandboxError> {
        if self.fuel == 0 {
            return Err(PySandboxError::runtime("fuel exhausted"));
        }
        self.fuel -= 1;
        Ok(())
    }

    fn eval_expr(&mut self, expr: &PyExpr) -> std::result::Result<PyVal, PySandboxError> {
        self.tick()?;
        match expr {
            PyExpr::Int(v) => Ok(PyVal::Int(*v)),
            PyExpr::Var(name) => self
                .env
                .get(name)
                .copied()
                .map(PyVal::Int)
                .ok_or_else(|| PySandboxError::runtime(format!("undefined variable: {name}"))),
            PyExpr::UnaryPlus(inner) => Ok(PyVal::Int(self.eval_expr(inner)?.as_int()?)),
            PyExpr::UnaryNeg(inner) => {
                let v = self.eval_expr(inner)?.as_int()?;
                v.checked_neg()
                    .map(PyVal::Int)
                    .ok_or_else(|| PySandboxError::runtime("int64 overflow"))
            }
            PyExpr::UnaryNot(inner) => Ok(PyVal::Bool(!self.eval_expr(inner)?.is_truthy())),
            PyExpr::BinOp(op, lhs, rhs) => {
                let l = self.eval_expr(lhs)?.as_int()?;
                let r = self.eval_expr(rhs)?.as_int()?;
                let res = match op {
                    PyBinOp::Add => l
                        .checked_add(r)
                        .ok_or_else(|| PySandboxError::runtime("int64 overflow"))?,
                    PyBinOp::Sub => l
                        .checked_sub(r)
                        .ok_or_else(|| PySandboxError::runtime("int64 overflow"))?,
                    PyBinOp::Mul => l
                        .checked_mul(r)
                        .ok_or_else(|| PySandboxError::runtime("int64 overflow"))?,
                    PyBinOp::FloorDiv => py_floor_div(l, r)?,
                    PyBinOp::Mod => py_floor_mod(l, r)?,
                };
                Ok(PyVal::Int(res))
            }
            PyExpr::Compare { first, rest } => {
                let mut left = self.eval_expr(first)?.as_int()?;
                for (op, rhs_expr) in rest {
                    let right = self.eval_expr(rhs_expr)?.as_int()?;
                    let ok = match op {
                        PyCmpOp::Eq => left == right,
                        PyCmpOp::Neq => left != right,
                        PyCmpOp::Lt => left < right,
                        PyCmpOp::Le => left <= right,
                        PyCmpOp::Gt => left > right,
                        PyCmpOp::Ge => left >= right,
                    };
                    if !ok {
                        return Ok(PyVal::Bool(false));
                    }
                    left = right;
                }
                Ok(PyVal::Bool(true))
            }
            PyExpr::BoolAnd(vals) => {
                for v in vals {
                    if !self.eval_expr(v)?.is_truthy() {
                        return Ok(PyVal::Bool(false));
                    }
                }
                Ok(PyVal::Bool(true))
            }
            PyExpr::BoolOr(vals) => {
                for v in vals {
                    if self.eval_expr(v)?.is_truthy() {
                        return Ok(PyVal::Bool(true));
                    }
                }
                Ok(PyVal::Bool(false))
            }
            PyExpr::IfExp { test, body, orelse } => {
                if self.eval_expr(test)?.is_truthy() {
                    self.eval_expr(body)
                } else {
                    self.eval_expr(orelse)
                }
            }
            PyExpr::Call { func, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.eval_expr(a)?.as_int()?);
                }
                let out = match func.as_str() {
                    "min" => vals.into_iter().min().unwrap(),
                    "max" => vals.into_iter().max().unwrap(),
                    other => {
                        return Err(PySandboxError::runtime(format!("unexpected call: {other}")));
                    }
                };
                Ok(PyVal::Int(out))
            }
        }
    }

    fn exec_stmts(
        &mut self,
        stmts: &[PyStmt],
    ) -> std::result::Result<Option<i64>, PySandboxError> {
        for stmt in stmts {
            self.tick()?;
            match stmt {
                PyStmt::Pass => {}
                PyStmt::Assign { targets, values } => {
                    let mut evaled = Vec::with_capacity(values.len());
                    for v in values {
                        evaled.push(self.eval_expr(v)?.as_int()?);
                    }
                    for (t, v) in targets.iter().zip(evaled) {
                        self.env.insert(t.clone(), v);
                    }
                }
                PyStmt::AugAssign { target, op, value } => {
                    let cur = self.env.get(target).copied().ok_or_else(|| {
                        PySandboxError::runtime(format!("undefined variable in augassign: {target}"))
                    })?;
                    let rhs = self.eval_expr(value)?.as_int()?;
                    let next = match op {
                        PyBinOp::Add => cur
                            .checked_add(rhs)
                            .ok_or_else(|| PySandboxError::runtime("int64 overflow"))?,
                        PyBinOp::Sub => cur
                            .checked_sub(rhs)
                            .ok_or_else(|| PySandboxError::runtime("int64 overflow"))?,
                        PyBinOp::Mul => cur
                            .checked_mul(rhs)
                            .ok_or_else(|| PySandboxError::runtime("int64 overflow"))?,
                        PyBinOp::FloorDiv => py_floor_div(cur, rhs)?,
                        PyBinOp::Mod => py_floor_mod(cur, rhs)?,
                    };
                    self.env.insert(target.clone(), next);
                }
                PyStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let branch = if self.eval_expr(cond)?.is_truthy() {
                        then_body
                    } else {
                        else_body
                    };
                    if let Some(ret) = self.exec_stmts(branch)? {
                        return Ok(Some(ret));
                    }
                }
                PyStmt::ForRange {
                    var,
                    range_args,
                    body,
                } => {
                    let mut rargs = Vec::with_capacity(range_args.len());
                    for a in range_args {
                        rargs.push(self.eval_expr(a)?.as_int()?);
                    }
                    let (start, stop, step) = match rargs.as_slice() {
                        [stop] => (0, *stop, 1),
                        [start, stop] => (*start, *stop, 1),
                        [start, stop, step] => (*start, *stop, *step),
                        _ => return Err(PySandboxError::runtime("range takes 1..3 args")),
                    };
                    if step == 0 {
                        return Err(PySandboxError::runtime("range step 0"));
                    }
                    let mut count = 0usize;
                    let mut cur = start;
                    while (step > 0 && cur < stop) || (step < 0 && cur > stop) {
                        count += 1;
                        if count > MAX_PY_LOOP_BOUND {
                            return Err(PySandboxError::runtime(format!(
                                "loop bound exceeds cap {MAX_PY_LOOP_BOUND}"
                            )));
                        }
                        self.env.insert(var.clone(), cur);
                        if let Some(ret) = self.exec_stmts(body)? {
                            return Ok(Some(ret));
                        }
                        cur = cur
                            .checked_add(step)
                            .ok_or_else(|| PySandboxError::runtime("int64 overflow"))?;
                    }
                }
                PyStmt::Return(expr) => {
                    return Ok(Some(self.eval_expr(expr)?.as_int()?));
                }
            }
        }
        Ok(None)
    }
}

pub fn eval_sandboxed_python_ast(
    func: &SandboxedPyFunction,
    args: &[i64],
) -> std::result::Result<i64, PySandboxError> {
    if args.len() != func.params.len() {
        return Err(PySandboxError::runtime("argument count mismatch"));
    }
    let mut env = BTreeMap::new();
    for (k, &v) in func.params.iter().zip(args.iter()) {
        env.insert(k.clone(), v);
    }
    let mut ctx = PyEvalCtx {
        env,
        fuel: MAX_PY_FUEL,
    };
    ctx.exec_stmts(&func.body)?
        .ok_or_else(|| PySandboxError::runtime("function finished without return"))
}

// ---------------------------------------------------------------------------
// Pre-GPU Security & Cross-VM Parity Self-Checks
// ---------------------------------------------------------------------------

pub fn run_python_sandbox_security_tests() -> Result<()> {
    let bad_cases = [
        ("import", "def solve(x):\n    import os\n    return x\n"),
        ("eval", "def solve(x):\n    return eval('1')\n"),
        ("exec", "def solve(x):\n    exec('x = 1')\n    return x\n"),
        ("attr", "def solve(x):\n    return x.__class__\n"),
        (
            "listcomp",
            "def solve(x):\n    return sum([i for i in range(5)])\n",
        ),
        ("string", "def solve(x):\n    a = 'hi'\n    return x\n"),
        ("float", "def solve(x):\n    return 1.5\n"),
        ("truediv", "def solve(x):\n    return x / 2\n"),
        ("abs_unlisted", "def solve(x):\n    return abs(x)\n"),
    ];
    let p1 = vec!["x".to_string()];
    for (label, code) in bad_cases {
        match compile_sandboxed_python_ast(code, &p1) {
            Ok(_) => bail!("sandbox FAILED to reject `{label}`"),
            Err(e) if e.stage == "compile" => {}
            Err(e) => bail!("expected compile error for `{label}`, got {e}"),
        }
    }
    let fn_big_loop = compile_sandboxed_python_ast(
        "def solve(x):\n    s = 0\n    for i in range(600):\n        s += 1\n    return s\n",
        &p1,
    )
    .map_err(|e| anyhow::anyhow!("compile big_loop: {e}"))?;
    match eval_sandboxed_python_ast(&fn_big_loop, &[1]) {
        Err(e) if e.stage == "runtime" => {}
        other => bail!("sandbox FAILED to cap range(600): {other:?}"),
    }
    let fn_fuel = compile_sandboxed_python_ast(
        "def solve(x):\n    s = 0\n    for i in range(100):\n        for j in range(100):\n            s += 1\n    return s\n",
        &p1,
    )
    .map_err(|e| anyhow::anyhow!("compile fuel_loop: {e}"))?;
    match eval_sandboxed_python_ast(&fn_fuel, &[1]) {
        Err(e) if e.stage == "runtime" => {}
        other => bail!("sandbox FAILED to cap fuel: {other:?}"),
    }
    Ok(())
}

pub fn verify_rust_python_boolean_cross_vm_parity() -> Result<()> {
    let rust_sym = "\
if (a > 0 || b == 5) && !(c == 0) {
  if a >= 4 && (b <= 5 || c > 5) {
    return a * 10 + b
  } else {
    return a * 2 + c
  }
} else if c != 0 && a / c > 1 {
  return 99
} else {
  return -1
}";
    let rust_kw = "\
if (a > 0 or b == 5) and not (c == 0) {
  if a >= 4 and (b <= 5 or c > 5) {
    return a * 10 + b
  } else {
    return a * 2 + c
  }
} else if c != 0 and a / c > 1 {
  return 99
} else {
  return -1
}";
    let py_bool = "\
def solve(a, b, c):
    if (a > 0 or b == 5) and not (c == 0):
        if a >= 4 and (b <= 5 or c > 5):
            return a * 10 + b
        else:
            return a * 2 + c
    elif c != 0 and a // c > 1:
        return 99
    else:
        return -1
";
    let params = vec!["a".to_string(), "b".to_string(), "c".to_string()];
    let p_sym = compile_dsl_to_bytecode(rust_sym, &params, "parity_sym")
        .map_err(|e| anyhow::anyhow!("rust sym compile failed: {e}"))?;
    let p_kw = compile_dsl_to_bytecode(rust_kw, &params, "parity_kw")
        .map_err(|e| anyhow::anyhow!("rust kw compile failed: {e}"))?;
    let py_fn = compile_sandboxed_python_ast(py_bool, &params)
        .map_err(|e| anyhow::anyhow!("py parity compile failed: {e}"))?;

    for a in [0_i64, 2, 4, 10] {
        for b in [2_i64, 5, 8] {
            for c in [0_i64, 2, 7] {
                let sv = [SkillValue::Int(a), SkillValue::Int(b), SkillValue::Int(c)];
                let v_sym = execute_bytecode(&p_sym, &sv, true)
                    .map_err(|e| anyhow::anyhow!("rust sym exec failed: {e}"))?
                    .0;
                let v_kw = execute_bytecode(&p_kw, &sv, true)
                    .map_err(|e| anyhow::anyhow!("rust kw exec failed: {e}"))?
                    .0;
                let v_py = eval_sandboxed_python_ast(&py_fn, &[a, b, c])
                    .map_err(|e| anyhow::anyhow!("py exec failed: {e}"))?;
                if v_sym != v_py || v_kw != v_py {
                    bail!(
                        "cross-VM boolean parity mismatch on ({a},{b},{c}): rust_sym={v_sym}, rust_kw={v_kw}, py={v_py}"
                    );
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Probe Generation & Dual-VM Evaluation Helpers
// ---------------------------------------------------------------------------

pub fn generate_8_synthetic_probes(target_args: &[i64], task_idx: usize) -> Vec<Vec<i64>> {
    let n = target_args.len();
    let mut probes = vec![
        target_args.to_vec(),
        target_args.iter().map(|&v| (v / 2).max(2)).collect(),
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
    let mut p4 = target_args.to_vec();
    if !p4.is_empty() {
        p4[0] = (p4[0] / 3).max(2);
    }
    probes.push(p4);
    let mut p5 = target_args.to_vec();
    if !p5.is_empty() {
        p5[0] = p5[0] * 2 + 13;
    }
    probes.push(p5);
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
    probes
}

#[derive(Debug, Clone)]
enum ProbeEvalResult {
    Ok(Vec<i64>),
    Err { stage: &'static str, error: String },
}

fn eval_rust_dsl_on_probes(
    raw_code: &str,
    param_names: &[String],
    probes: &[Vec<i64>],
) -> ProbeEvalResult {
    let prog = match compile_dsl_to_bytecode(raw_code, param_names, "x6_rust_dsl") {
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

// ---------------------------------------------------------------------------
// Domain-Neutral Prompt Builders (Strictly `prompt: &str` ONLY!)
// ---------------------------------------------------------------------------

pub fn split_rust_chat_prompt(full: &str) -> (String, String) {
    if let Some((left, right)) = full.split_once("\n\nAssistant: <think></think>\n") {
        let user_msg = left
            .strip_prefix("User: ")
            .unwrap_or(left)
            .trim()
            .to_string();
        (user_msg, right.to_string())
    } else {
        (full.trim().to_string(), String::new())
    }
}

pub fn build_python_synthesis_prompt(
    task_prompt: &str,
    param_names: &[String],
    variant: usize,
    repair_fb: Option<(&str, &str)>,
) -> (String, String) {
    let sig = param_names.join(", ");
    let examples = "\
Syntax examples (unrelated toy functions):
Example 1 (rectangle perimeter):
```python
def solve(width, height):
    return (width + height) * 2
```
Example 2 (bounded counter loop):
```python
def solve(start, inc, reps, hi):
    acc = start
    for i in range(reps):
        acc = min(hi, acc + inc + i)
    return acc
```";
    let user_msg = if let Some((prev_code, prev_err)) = repair_fb {
        format!(
            "Fix your previous pure-integer Python function body so it compiles and matches the specification on all inputs. \
             Use ONLY integer literals, function parameters, local variables, `+ - * // %` (NEVER `/` float division!), \
             `min(a, b)`, `max(a, b)` (NO `clamp`, NO `abs`, NO imports!), `if/elif/else` (`and`/`or`/`not`), `for i in range(n):`, and `return`. \
             Pay close attention to indentation of nested `if/else` blocks and statements that execute after an `if/elif/else` block inside a loop. \
             Do NOT assign constants to input parameters.\n\n\
             {examples}\n\nTask:\n{task_prompt}\n\nYour previous attempt:\n```python\n{prev_code}\n```\n\
             Observed issue:\n{prev_err}\n\nOutput the corrected function body only."
        )
    } else {
        let guidance = if variant == 0 {
            "Implement `def solve(...)` in pure integer Python using ONLY the given parameters, `+`, `-`, `*`, `//` (integer floor division — NEVER `/`), `%`, `min(a, b)`, `max(a, b)` (express clamp(v, lo, hi) as min(hi, max(lo, v)); NO imports, NO floats, NO abs), `if/elif/else` (with `and`/`or`/`not`), `for i in range(n):`, local variables, and `return`. Pay strict attention to nested `if/else` indentation and statements that run after an `if/elif/else` block. Do NOT evaluate the target query by hand."
        } else {
            "Write `def solve(...)` step by step in pure integer Python using short local variables, `//` (NEVER `/`), `%`, `min`, `max`, `if/elif/else` (`and`/`or`/`not`), and `for i in range(n):`, ending with `return ...`. No imports, no floats, no `clamp`/`abs`."
        };
        format!("{guidance}\n\n{examples}\n\nNow write the function for this task:\n{task_prompt}")
    };
    let asst_prefix = format!("```python\ndef solve({sig}):\n");
    (user_msg, asst_prefix)
}

pub fn format_qwen3_python_chat_prompt(user_msg: &str, asst_prefix: &str) -> String {
    format!(
        "<|im_start|>user\n{user_msg}\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{asst_prefix}"
    )
}

// ---------------------------------------------------------------------------
// Blind Public Task Loader & Zero-Leak / Zero-Check Verifier
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BlindZeroChkTask {
    pub task_id: String,
    pub cohort_index: usize,
    pub episode_index: usize,
    pub prompt: String,
    pub parsed: ParsedPromptProblem,
    pub probes: Vec<Vec<i64>>,
}

pub fn load_and_verify_stripped_zero_chk_tasks(
    export_dir: &Path,
) -> Result<(Value, Vec<BlindZeroChkTask>)> {
    let manifest_path = export_dir.join("manifest.json");
    let public_path = export_dir.join("public_tasks.json");
    let manifest_bytes = fs::read(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let public_bytes =
        fs::read(&public_path).with_context(|| format!("read {}", public_path.display()))?;

    let manifest: Value = serde_json::from_slice(&manifest_bytes)?;
    let pub_sha = sha256_bytes(&public_bytes);
    if manifest["public_tasks_sha256"].as_str() != Some(pub_sha.as_str()) {
        bail!("exported public_tasks.json sha256 mismatch against manifest");
    }
    if manifest["public_checks_per_prompt"].as_u64() != Some(0) {
        bail!("lockbox must have public_checks_per_prompt == 0");
    }

    let pub_doc: Value = serde_json::from_slice(&public_bytes)?;
    if pub_doc["schema_version"].as_str() != Some(ENVLAB_ZERO_CHK_PUBLIC_SCHEMA) {
        bail!("unexpected public_tasks schema_version");
    }
    if pub_doc["public_checks_per_prompt"].as_u64() != Some(0) {
        bail!("public_tasks public_checks_per_prompt != 0");
    }
    let tasks_arr = pub_doc["tasks"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("public_tasks missing `tasks` array"))?;
    let expected_total = manifest["total_episodes"].as_u64().unwrap_or(0) as usize;
    if tasks_arr.len() != expected_total || expected_total == 0 {
        bail!(
            "task count mismatch: got {}, expected {}",
            tasks_arr.len(),
            expected_total
        );
    }

    let allowed: BTreeSet<&str> = [
        "task_id",
        "cohort_index",
        "episode_index",
        "prompt",
        "expected",
    ]
    .into_iter()
    .collect();
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(tasks_arr.len());

    for (idx, t) in tasks_arr.iter().enumerate() {
        let obj = t
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] not an object"))?;
        for k in obj.keys() {
            if !allowed.contains(k.as_str()) {
                bail!("tasks[{idx}] leaked disallowed key `{k}`");
            }
        }
        let exp = obj
            .get("expected")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing `expected` object"))?;
        if !exp.is_empty() {
            bail!("tasks[{idx}] `expected` must be empty `{{}}`");
        }
        let task_id = obj
            .get("task_id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing task_id"))?
            .to_string();
        if !seen.insert(task_id.clone()) {
            bail!("duplicate task_id `{task_id}`");
        }
        let cohort_index = obj
            .get("cohort_index")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing cohort_index"))?
            as usize;
        let episode_index = obj
            .get("episode_index")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing episode_index"))?
            as usize;
        let prompt = obj
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing prompt"))?
            .to_string();
        let lower = prompt.to_ascii_lowercase();
        for forbidden in ["public check", "worked example", "example 1", "example:", "=>", "->"] {
            if lower.contains(forbidden) {
                bail!("zero-check violation on `{task_id}`: prompt contains `{forbidden}`");
            }
        }
        let parsed = parse_prompt_problem(&prompt)
            .ok_or_else(|| anyhow::anyhow!("parse_prompt_problem failed on `{task_id}`"))?;
        if !parsed.public_checks.is_empty() {
            bail!("task `{task_id}` parsed non-zero public checks");
        }
        let probes = generate_8_synthetic_probes(&parsed.target_args, idx);
        if probes.len() != 8 || probes.iter().any(|p| p.iter().any(|&v| v < 2)) {
            bail!("synthetic probes failed positivity check on `{task_id}`");
        }
        out.push(BlindZeroChkTask {
            task_id,
            cohort_index,
            episode_index,
            prompt,
            parsed,
            probes,
        });
    }
    Ok((manifest, out))
}

// ---------------------------------------------------------------------------
// Inference Backend Traits & Live Clients (Inkling HTTP/1.1 + Qwen3 CUDA)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct ModelTelemetry {
    pub calls: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub wall_ms: f64,
}

impl ModelTelemetry {
    fn to_json(&self) -> Value {
        let prompt_tok_s = if self.prompt_ms > 0.0 {
            self.prompt_tokens as f64 / (self.prompt_ms / 1e3)
        } else {
            0.0
        };
        let decode_tok_s = if self.decode_ms > 0.0 {
            self.generated_tokens as f64 / (self.decode_ms / 1e3)
        } else {
            0.0
        };
        json!({
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "prompt_ms": (self.prompt_ms * 100.0).round() / 100.0,
            "decode_ms": (self.decode_ms * 100.0).round() / 100.0,
            "wall_ms": (self.wall_ms * 100.0).round() / 100.0,
            "prompt_tok_s": (prompt_tok_s * 100.0).round() / 100.0,
            "decode_tok_s": (decode_tok_s * 100.0).round() / 100.0,
        })
    }
}

pub trait InklingCompleter: Sync {
    fn complete(
        &self,
        user_msg: &str,
        asst_prefix: &str,
        max_tokens: usize,
        stops: &[&str],
    ) -> Result<LlmSolveOutput>;

    fn telemetry(&self) -> ModelTelemetry;
}

pub trait Qwen3BatchCompleter {
    fn complete_batch(
        &mut self,
        chat_prompts: &[String],
        max_tokens: usize,
        stops: &[&str],
    ) -> Result<Vec<LlmSolveOutput>>;

    fn telemetry(&self) -> ModelTelemetry;
    fn device_name(&self) -> String;
}

/// Zero-dependency pure-Rust HTTP/1.1 client for local `llama-server /completion`.
pub struct InklingHttpClient {
    addr: String,
    host_header: String,
    path: String,
    stats: Mutex<ModelTelemetry>,
}

impl InklingHttpClient {
    pub fn from_url(url: &str) -> Result<Self> {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| anyhow::anyhow!("llama_url must start with http://"))?;
        let (host_port, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/completion"),
        };
        if host_port.is_empty() {
            bail!("llama_url missing host:port");
        }
        Ok(Self {
            addr: host_port.to_string(),
            host_header: host_port.to_string(),
            path: path.to_string(),
            stats: Mutex::new(ModelTelemetry::default()),
        })
    }

    fn decode_chunked(body: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < body.len() {
            let mut crlf = i;
            while crlf + 1 < body.len() && !(body[crlf] == b'\r' && body[crlf + 1] == b'\n') {
                crlf += 1;
            }
            if crlf + 1 >= body.len() {
                break;
            }
            let size_hex = std::str::from_utf8(&body[i..crlf])?
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let chunk_len = usize::from_str_radix(size_hex, 16)
                .with_context(|| format!("invalid HTTP chunk size `{size_hex}`"))?;
            i = crlf + 2;
            if chunk_len == 0 {
                break;
            }
            if i + chunk_len > body.len() {
                bail!("truncated HTTP chunked response");
            }
            out.extend_from_slice(&body[i..i + chunk_len]);
            i += chunk_len + 2;
        }
        Ok(out)
    }
}

impl InklingCompleter for InklingHttpClient {
    fn complete(
        &self,
        user_msg: &str,
        asst_prefix: &str,
        max_tokens: usize,
        stops: &[&str],
    ) -> Result<LlmSolveOutput> {
        let full_prompt = format!(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
             <|message_user|><|content_text|>{user_msg}<|end_message|>\
             <|message_model|><|content_text|>{asst_prefix}"
        );
        let mut all_stops: Vec<&str> = vec!["<|end_message|>", "<|content_model_end_sampling|>"];
        all_stops.extend_from_slice(stops);
        let payload = json!({
            "prompt": full_prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": all_stops,
        });
        let body_bytes = serde_json::to_vec(&payload)?;
        let req = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.path,
            self.host_header,
            body_bytes.len()
        );

        let t0 = Instant::now();
        let mut stream = TcpStream::connect(&self.addr)
            .with_context(|| format!("connect llama-server at {}", self.addr))?;
        stream.set_read_timeout(Some(Duration::from_secs(240)))?;
        stream.set_write_timeout(Some(Duration::from_secs(60)))?;
        stream.write_all(req.as_bytes())?;
        stream.write_all(&body_bytes)?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        if !status_line.contains(" 200 ") {
            bail!("llama-server HTTP error: {}", status_line.trim());
        }
        let mut is_chunked = false;
        loop {
            let mut hdr = String::new();
            let n = reader.read_line(&mut hdr)?;
            if n == 0 || hdr == "\r\n" || hdr == "\n" {
                break;
            }
            if hdr.to_ascii_lowercase().starts_with("transfer-encoding:")
                && hdr.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
        let mut raw_body = Vec::new();
        reader.read_to_end(&mut raw_body)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

        let json_bytes = if is_chunked {
            Self::decode_chunked(&raw_body)?
        } else {
            raw_body
        };
        let v: Value = serde_json::from_slice(&json_bytes)
            .with_context(|| "parse llama-server JSON completion response")?;
        let content = v["content"].as_str().unwrap_or("").to_string();
        let tim = &v["timings"];
        let pt = tim["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt = tim["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms = tim["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms = tim["predicted_ms"].as_f64().unwrap_or(0.0);

        if let Ok(mut st) = self.stats.lock() {
            st.calls += 1;
            st.prompt_tokens += pt;
            st.generated_tokens += gt;
            st.prompt_ms += pms;
            st.decode_ms += dms;
            st.wall_ms += wall_ms;
        }
        Ok(LlmSolveOutput {
            parsed_answer: None,
            raw_completion: content,
            prompt_tokens: pt,
            generated_tokens: gt,
            wall_ms,
        })
    }

    fn telemetry(&self) -> ModelTelemetry {
        self.stats
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }
}

#[cfg(feature = "cuda")]
pub struct Qwen3LiveBatchClient {
    solver: Qwen3GpuSolver,
    batch_size: usize,
    stats: ModelTelemetry,
}

#[cfg(feature = "cuda")]
impl Qwen3LiveBatchClient {
    pub fn load(
        qwen3_dir: &Path,
        max_layers: Option<usize>,
        require_cuda: bool,
        max_new_tokens: usize,
        batch_size: usize,
    ) -> Result<Self> {
        let solver = Qwen3GpuSolver::load(qwen3_dir, max_layers, require_cuda, max_new_tokens)?;
        Ok(Self {
            solver,
            batch_size: batch_size.max(1),
            stats: ModelTelemetry::default(),
        })
    }
}

#[cfg(feature = "cuda")]
impl Qwen3BatchCompleter for Qwen3LiveBatchClient {
    fn complete_batch(
        &mut self,
        chat_prompts: &[String],
        max_tokens: usize,
        stops: &[&str],
    ) -> Result<Vec<LlmSolveOutput>> {
        let mut out = Vec::with_capacity(chat_prompts.len());
        for chunk in chat_prompts.chunks(self.batch_size) {
            let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
            let t0 = Instant::now();
            let res = self
                .solver
                .generate_raw_greedy_batch(&refs, max_tokens, stops)?;
            let batch_ms = t0.elapsed().as_secs_f64() * 1e3;
            for item in &res {
                self.stats.calls += 1;
                self.stats.prompt_tokens += item.prompt_tokens;
                self.stats.generated_tokens += item.generated_tokens;
            }
            self.stats.decode_ms += batch_ms;
            self.stats.wall_ms += batch_ms;
            out.extend(res);
        }
        Ok(out)
    }

    fn telemetry(&self) -> ModelTelemetry {
        self.stats.clone()
    }

    fn device_name(&self) -> String {
        self.solver.device_name().to_string()
    }
}

/// Dispatch Inkling requests with up to `max_workers` concurrent slots (strictly deterministic order).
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
// Dual-Arm Telemetry & Execution Engine (4 Clean Independent Arms)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
struct DualArmInternalStats {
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
    differential_disagreements_caught: usize,
    repaired_from_disagreement: usize,
    repaired_from_compile_or_runtime_fault: usize,
}

#[derive(Debug, Clone)]
struct TaskDualState {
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

impl Default for TaskDualState {
    fn default() -> Self {
        Self {
            rust_fb: None,
            py_fb: None,
            had_disagreement: false,
            had_fault: false,
            agreed_ans: None,
            rounds_used: 0,
            llm_calls: 0,
            llm_tokens: 0,
            wall_ms: 0.0,
        }
    }
}

fn eval_and_update_dual_round(
    task: &BlindZeroChkTask,
    rnd: usize,
    raw_r: &str,
    r_tokens: usize,
    r_wall_ms: f64,
    raw_p: &str,
    p_tokens: usize,
    p_wall_ms: f64,
    st: &mut TaskDualState,
    stats: &mut DualArmInternalStats,
) {
    st.rounds_used = rnd + 1;
    st.llm_calls += 2;
    st.llm_tokens += r_tokens + p_tokens;
    st.wall_ms += r_wall_ms + p_wall_ms;
    stats.llm_calls += 2;
    stats.rust_dsl_calls += 1;
    stats.python_subset_calls += 1;
    stats.total_llm_tokens += r_tokens + p_tokens;

    let ev_r = eval_rust_dsl_on_probes(raw_r, &task.parsed.param_names, &task.probes);
    let ev_p = eval_python_ast_on_probes(raw_p, &task.parsed.param_names, &task.probes);

    match (ev_r, ev_p) {
        (ProbeEvalResult::Ok(rvals), ProbeEvalResult::Ok(pvals)) => {
            let diff_idx = rvals
                .iter()
                .zip(pvals.iter())
                .position(|(rv, pv)| rv != pv);
            if let Some(di) = diff_idx {
                st.had_disagreement = true;
                stats.differential_disagreements_caught += 1;
                let pstr = format_probe(&task.parsed.param_names, &task.probes[di]);
                let rv = rvals[di];
                let pv = pvals[di];
                st.rust_fb = Some((
                    raw_r.to_string(),
                    format!(
                        "Differential counterexample on synthetic probe ({pstr}): your Rust-DSL returned {rv}, whereas an independent Python implementation returned {pv}. Re-read every step carefully — especially nested `if/else` braces, statements outside `if/elif/else` inside the loop, compound boolean `&&`/`||`/`!` precedence, branch boundaries (`<=` vs `<`), state update order, and integer division — and fix any bug."
                    ),
                ));
                st.py_fb = Some((
                    raw_p.to_string(),
                    format!(
                        "Differential counterexample on synthetic probe ({pstr}): your Python function returned {pv}, whereas an independent Rust-DSL implementation returned {rv}. Re-read every step carefully — especially nested `if/else` indentation, statements outside `if/elif/else` inside the loop, compound boolean `and`/`or`/`not` precedence, branch boundaries (`<=` vs `<`), state update order, and integer `//` division — and fix any bug."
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
                    stats.repaired_from_compile_or_runtime_fault += 1;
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
                        format!(
                            "{stage} error: {error}. Fix syntax/bounds using `if/else` (`&&`, `||`, `!`), `for i in 0..n`, `+ - * / %`, `min`, `max`, `clamp`, `return`."
                        ),
                    ));
                }
                ProbeEvalResult::Ok(_) => {
                    st.rust_fb = Some((
                        raw_r.to_string(),
                        "Re-check nested `if/else` braces, post-branch state updates, compound boolean conditions (`&&`, `||`, `!`), and integer division carefully.".to_string(),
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
                        format!(
                            "{stage} error: {error}. Use ONLY pure int literals, `+ - * // %` (NEVER `/`), `min`, `max` (NO `clamp`/`abs`), `if/elif/else` (`and`/`or`/`not`), `for i in range(n):`, `return`."
                        ),
                    ));
                }
                ProbeEvalResult::Ok(_) => {
                    st.py_fb = Some((
                        raw_p.to_string(),
                        "Re-check nested `if/else` indentation, post-branch state updates, compound boolean conditions (`and`/`or`/`not`), and integer `//` division carefully.".to_string(),
                    ));
                }
            }
        }
    }
}

fn finalize_dual_responses(
    tasks: &[BlindZeroChkTask],
    states: &[TaskDualState],
    stats: &mut DualArmInternalStats,
) -> Vec<Value> {
    let mut out = Vec::with_capacity(tasks.len());
    for (t, st) in tasks.iter().zip(states.iter()) {
        if st.agreed_ans.is_none() {
            stats.abstained_no_consensus += 1;
        }
        out.push(json!({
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
    out
}

pub fn run_cross_model_lockbox_with_backends<I, Q>(
    cfg: &CrossModelLockboxConfig,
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
    assert_writable_autonomous_loop_dir(&cfg.run_root, "cross_model_lockbox_run_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "cross_model_lockbox_run_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_cross_model_out_path(out, "cross_model_lockbox_results_out")?;
    }

    // Mandatory pre-GPU self-verifications
    run_python_sandbox_security_tests()?;
    verify_rust_python_boolean_cross_vm_parity()?;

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
        .unwrap_or(DEFAULT_CROSS_MODEL_LOCKBOX_ID)
        .to_string();

    if cfg.pre_gpu_only {
        return Ok(sort_json_value(&json!({
            "format": CROSS_MODEL_LOCKBOX_FORMAT,
            "status": "pre_gpu_verified",
            "lockbox_id": lockbox_id,
            "tasks_verified": tasks.len(),
            "public_checks_per_prompt": 0,
            "sandbox_security_tests_passed": true,
            "boolean_cross_vm_parity_passed": true,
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
    let max_rounds = cfg.max_rounds.max(1);
    let slots = cfg.inkling_parallel_slots.max(1);

    // -----------------------------------------------------------------------
    // Arm 1: `arm_x6_raw_inkling_480` (Raw zero-check Inkling-2-Mini baseline)
    // -----------------------------------------------------------------------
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
        "[wave-x6] Arm 1/4 (arm_x6_raw_inkling_480) done in {arm1_wall_sec:.1}s"
    );

    // -----------------------------------------------------------------------
    // Arm 2: `arm_x6_same_model_dual` (Wave X5 same-model Inkling Rust-DSL <-> Inkling Python-AST)
    // -----------------------------------------------------------------------
    let t_arm2 = Instant::now();
    let mut arm2_states: Vec<TaskDualState> = (0..tasks.len())
        .map(|_| TaskDualState::default())
        .collect();
    let mut arm2_stats = DualArmInternalStats::default();
    for rnd in 0..max_rounds {
        let active: Vec<usize> = (0..tasks.len())
            .filter(|&i| arm2_states[i].agreed_ans.is_none())
            .collect();
        if active.is_empty() {
            break;
        }
        let mut jobs = Vec::with_capacity(active.len() * 2);
        for &idx in &active {
            let t = &tasks[idx];
            let st = &arm2_states[idx];
            let r_chat = build_synthesis_chat_prompt(
                &t.prompt,
                rnd % 2,
                st.rust_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
            );
            jobs.push(split_rust_chat_prompt(&r_chat));
            let (p_um, p_ap) = build_python_synthesis_prompt(
                &t.prompt,
                &t.parsed.param_names,
                rnd % 2,
                st.py_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
            );
            jobs.push((p_um, p_ap));
        }
        let outs = run_inkling_parallel(inkling, &jobs, max_tok, &SYNTH_STOPS, slots)?;
        for (pos, &idx) in active.iter().enumerate() {
            let r_out = &outs[pos * 2];
            let p_out = &outs[pos * 2 + 1];
            eval_and_update_dual_round(
                &tasks[idx],
                rnd,
                &r_out.raw_completion,
                r_out.prompt_tokens + r_out.generated_tokens,
                r_out.wall_ms,
                &p_out.raw_completion,
                p_out.prompt_tokens + p_out.generated_tokens,
                p_out.wall_ms,
                &mut arm2_states[idx],
                &mut arm2_stats,
            );
        }
    }
    let arm2_responses = finalize_dual_responses(&tasks, &arm2_states, &mut arm2_stats);
    let arm2_wall_sec = t_arm2.elapsed().as_secs_f64();
    eprintln!(
        "[wave-x6] Arm 2/4 (arm_x6_same_model_dual) done in {arm2_wall_sec:.1}s (consensus={}/{}, disagreements={}, abstained={})",
        arm2_stats.consensus_reached,
        tasks.len(),
        arm2_stats.differential_disagreements_caught,
        arm2_stats.abstained_no_consensus,
    );

    // -----------------------------------------------------------------------
    // Arm 3: `arm_x6_qwen3_single_py` (Standalone Qwen3-8B native CUDA Python-AST)
    // -----------------------------------------------------------------------
    let t_arm3 = Instant::now();
    let arm3_prompts: Vec<String> = tasks
        .iter()
        .map(|t| {
            let (um, ap) = build_python_synthesis_prompt(&t.prompt, &t.parsed.param_names, 0, None);
            format_qwen3_python_chat_prompt(&um, &ap)
        })
        .collect();
    let arm3_outs = qwen3.complete_batch(&arm3_prompts, max_tok, &SYNTH_STOPS)?;
    let mut arm3_responses = Vec::with_capacity(tasks.len());
    let mut arm3_cerr = 0usize;
    let mut arm3_rerr = 0usize;
    for (t, o) in tasks.iter().zip(arm3_outs.iter()) {
        let ev = eval_python_ast_on_probes(
            &o.raw_completion,
            &t.parsed.param_names,
            std::slice::from_ref(&t.parsed.target_args),
        );
        let ans = match ev {
            ProbeEvalResult::Ok(vals) => Some(vals[0]),
            ProbeEvalResult::Err { stage, .. } => {
                if stage == "compile" {
                    arm3_cerr += 1;
                } else {
                    arm3_rerr += 1;
                }
                None
            }
        };
        arm3_responses.push(json!({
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
    let arm3_wall_sec = t_arm3.elapsed().as_secs_f64();
    eprintln!(
        "[wave-x6] Arm 3/4 (arm_x6_qwen3_single_py) done in {arm3_wall_sec:.1}s (cerr={arm3_cerr}, rerr={arm3_rerr})"
    );

    // -----------------------------------------------------------------------
    // Arm 4: `arm_x6_cross_model_consensus` (Inkling Rust-DSL <-> Qwen3-8B Python-AST + Diff Repair)
    // Strictly ZERO cross-arm memoization: fresh independent Inkling AND Qwen3 passes!
    // -----------------------------------------------------------------------
    let t_arm4 = Instant::now();
    let mut arm4_states: Vec<TaskDualState> = (0..tasks.len())
        .map(|_| TaskDualState::default())
        .collect();
    let mut arm4_stats = DualArmInternalStats::default();
    for rnd in 0..max_rounds {
        let active: Vec<usize> = (0..tasks.len())
            .filter(|&i| arm4_states[i].agreed_ans.is_none())
            .collect();
        if active.is_empty() {
            break;
        }
        // Phase 4a: Fresh Inkling-2-Mini Rust-DSL completions (sequential wrt Qwen3 for clean GPU/VRAM)
        let rust_jobs: Vec<(String, String)> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm4_states[idx];
                let r_chat = build_synthesis_chat_prompt(
                    &t.prompt,
                    rnd % 2,
                    st.rust_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                split_rust_chat_prompt(&r_chat)
            })
            .collect();
        let rust_outs = run_inkling_parallel(inkling, &rust_jobs, max_tok, &SYNTH_STOPS, slots)?;

        // Phase 4b: Fresh Qwen3-8B native CUDA Python-AST completions
        let py_prompts: Vec<String> = active
            .iter()
            .map(|&idx| {
                let t = &tasks[idx];
                let st = &arm4_states[idx];
                let (um, ap) = build_python_synthesis_prompt(
                    &t.prompt,
                    &t.parsed.param_names,
                    rnd % 2,
                    st.py_fb.as_ref().map(|(c, e)| (c.as_str(), e.as_str())),
                );
                format_qwen3_python_chat_prompt(&um, &ap)
            })
            .collect();
        let py_outs = qwen3.complete_batch(&py_prompts, max_tok, &SYNTH_STOPS)?;

        // Phase 4c: Independent dual-VM differential evaluation on all 8 synthetic probes
        for (pos, &idx) in active.iter().enumerate() {
            let r_out = &rust_outs[pos];
            let p_out = &py_outs[pos];
            eval_and_update_dual_round(
                &tasks[idx],
                rnd,
                &r_out.raw_completion,
                r_out.prompt_tokens + r_out.generated_tokens,
                r_out.wall_ms,
                &p_out.raw_completion,
                p_out.prompt_tokens + p_out.generated_tokens,
                p_out.wall_ms,
                &mut arm4_states[idx],
                &mut arm4_stats,
            );
        }
    }
    let arm4_responses = finalize_dual_responses(&tasks, &arm4_states, &mut arm4_stats);
    let arm4_wall_sec = t_arm4.elapsed().as_secs_f64();
    let total_gpu_wall_sec = t_total.elapsed().as_secs_f64();
    eprintln!(
        "[wave-x6] Arm 4/4 (arm_x6_cross_model_consensus) done in {arm4_wall_sec:.1}s (total GPU wall={total_gpu_wall_sec:.1}s, consensus={}/{}, disagreements={}, repaired_dis={}, repaired_flt={}, abstained={})",
        arm4_stats.consensus_reached,
        tasks.len(),
        arm4_stats.differential_disagreements_caught,
        arm4_stats.repaired_from_disagreement,
        arm4_stats.repaired_from_compile_or_runtime_fault,
        arm4_stats.abstained_no_consensus,
    );

    // -----------------------------------------------------------------------
    // Build 4-Arm Submission & Grade ONCE via External Single-Use Lockbox Grader
    // -----------------------------------------------------------------------
    let candidate_arm_id = "arm_x6_cross_model_consensus";
    let root_arm_id = "arm_x6_raw_inkling_480";
    let combined_model_name = format!("{} + {}", cfg.inkling_model_name, cfg.qwen3_model_name);
    let combined_model_sha = sha256_bytes(
        format!("{}:{}", cfg.inkling_model_sha256, cfg.qwen3_model_sha256).as_bytes(),
    );
    let engine_name = format!(
        "llama.cpp llama-server (-np {slots}) + swarm-cuda ResidentQwen3Encoder (B={})",
        cfg.qwen3_batch_size
    );
    let device_name = qwen3.device_name();

    let submission = json!({
        "schema_version": ENVLAB_ZERO_CHK_SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "candidate_arm_id": candidate_arm_id,
        "candidate_sha256": sha256_bytes(format!("{}:{candidate_arm_id}:{max_tok}", cfg.rsilab_commit).as_bytes()),
        "root_arm_id": root_arm_id,
        "root_sha256": sha256_bytes(format!("{}:{root_arm_id}:{max_tok}", cfg.rsilab_commit).as_bytes()),
        "model_name": combined_model_name,
        "model_sha256": combined_model_sha,
        "engine_name": engine_name,
        "device_name": device_name,
        "max_new_tokens": max_tok,
        "arms": [
            {
                "arm_id": "arm_x6_raw_inkling_480",
                "state_sha256": sha256_bytes(format!("arm_x6_raw_inkling_480:{max_tok}").as_bytes()),
                "compile_errors": 0,
                "runtime_errors": 0,
                "differential_disagreements_caught": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": arm1_responses,
            },
            {
                "arm_id": "arm_x6_same_model_dual",
                "state_sha256": sha256_bytes(format!("arm_x6_same_model_dual:{max_tok}:{max_rounds}").as_bytes()),
                "compile_errors": arm2_stats.compile_faults_caught_rust + arm2_stats.compile_faults_caught_py,
                "runtime_errors": arm2_stats.runtime_faults_caught_rust + arm2_stats.runtime_faults_caught_py,
                "differential_disagreements_caught": arm2_stats.differential_disagreements_caught,
                "repaired_from_disagreement": arm2_stats.repaired_from_disagreement,
                "repaired_from_fault": arm2_stats.repaired_from_compile_or_runtime_fault,
                "responses": arm2_responses,
            },
            {
                "arm_id": "arm_x6_qwen3_single_py",
                "state_sha256": sha256_bytes(format!("arm_x6_qwen3_single_py:{max_tok}").as_bytes()),
                "compile_errors": arm3_cerr,
                "runtime_errors": arm3_rerr,
                "differential_disagreements_caught": 0,
                "repaired_from_disagreement": 0,
                "repaired_from_fault": 0,
                "responses": arm3_responses,
            },
            {
                "arm_id": "arm_x6_cross_model_consensus",
                "state_sha256": sha256_bytes(format!("arm_x6_cross_model_consensus:{max_tok}:{max_rounds}").as_bytes()),
                "compile_errors": arm4_stats.compile_faults_caught_rust + arm4_stats.compile_faults_caught_py,
                "runtime_errors": arm4_stats.runtime_faults_caught_rust + arm4_stats.runtime_faults_caught_py,
                "differential_disagreements_caught": arm4_stats.differential_disagreements_caught,
                "repaired_from_disagreement": arm4_stats.repaired_from_disagreement,
                "repaired_from_fault": arm4_stats.repaired_from_compile_or_runtime_fault,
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
        "format": CROSS_MODEL_LOCKBOX_FORMAT,
        "wave": "wave-x6",
        "title": "Wave X6: Cross-Model Zero-Check Differential Verification (Inkling-2-Mini Rust-DSL <-> Qwen3-8B Native CUDA Python-AST) on Blind Single-Use External Lockbox v2",
        "date_utc": "2026-11-28",
        "scope_qualifier": "Standalone blind single-use external `environment-lab` lockbox (`envlab-zero-chk-sym-lockbox-v2`, 4x8=32 stripped `expected=={}` tasks, 0 public checks, 100% disjoint from v1) evaluated on Inkling-2-Mini-UD-Q4_K_M (llama.cpp CUDA) + Qwen3-8B (native swarm-cuda) on DGX Spark GB10; separate from Pure-Rust simulator VAL campaigns.",
        "target_provenance": {
            "regime": "cross_model_zero_check_differential_verification_blind_external_lockbox",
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
                "max_new_tokens_all_4_arms": max_tok,
                "exact_token_budget_parity_across_all_4_arms": true,
                "max_rounds": max_rounds,
                "synthetic_probes_per_task": 8,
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
            "wave_x6_alpha_spent": 0.0,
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
            "rust_dsl_vm": "Pure-Rust compile_dsl_to_bytecode (&&, ||, !, and/or/not, bounded for-loops, checked i64) + execute_bytecode",
            "python_ast_sandbox": "Independent pure-Rust indentation-sensitive Python-subset AST parser & tree-walking interpreter (0 eval/exec, 0 Python subprocess, whitelisted min/max/range only, floor-div // only, AST<=512, loop<=512, fuel<=4096, checked i64)",
        },
        "pre_gpu_verifications": {
            "python_sandbox_security_negative_tests_passed": true,
            "boolean_logic_cross_vm_parity_passed": true,
            "stripped_public_tasks_verified_zero_check_32_of_32": tasks.len() == 32,
            "all_256_synthetic_probes_positive_verified": true,
        },
        "timing_and_cap_disclosure": {
            "total_gpu_wall_sec": (total_gpu_wall_sec * 1000.0).round() / 1000.0,
            "arm_wall_sec": {
                "arm_x6_raw_inkling_480": (arm1_wall_sec * 1000.0).round() / 1000.0,
                "arm_x6_same_model_dual": (arm2_wall_sec * 1000.0).round() / 1000.0,
                "arm_x6_qwen3_single_py": (arm3_wall_sec * 1000.0).round() / 1000.0,
                "arm_x6_cross_model_consensus": (arm4_wall_sec * 1000.0).round() / 1000.0,
            },
            "dev_gpu_cap_sec": DEV_GPU_HARD_CAP_SECS,
            "wave_x6_wall_cap_sec": cfg.gpu_wall_cap_secs,
            "within_dev_gpu_cap": total_gpu_wall_sec <= DEV_GPU_HARD_CAP_SECS,
            "within_wave_x6_wall_cap": total_gpu_wall_sec <= cfg.gpu_wall_cap_secs,
            "inkling_telemetry": inkling.telemetry().to_json(),
            "qwen3_telemetry": qwen3.telemetry().to_json(),
        },
        "dual_arms_internal_telemetry": {
            "arm_x6_same_model_dual": arm2_stats,
            "arm_x6_cross_model_consensus": arm4_stats,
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
        .unwrap_or_else(|| cfg.run_root.join(CROSS_MODEL_LOCKBOX_RESULTS_FILE));
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serialized.as_bytes())?;
    Ok(result)
}

pub fn run_cross_model_lockbox(cfg: &CrossModelLockboxConfig) -> Result<Value> {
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
        return run_cross_model_lockbox_with_backends(cfg, &DummyInkling, &mut q);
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
        run_cross_model_lockbox_with_backends(cfg, &inkling, &mut qwen3)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("cross-model-lockbox live GPU mode requires `--features cuda`");
    }
}

// ---------------------------------------------------------------------------
// Comprehensive CPU Unit Tests (Security, Cross-VM Parity, Write Firewalls, 4-Arm Pipeline)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = CrossModelLockboxConfig::default();
        assert!(!cfg.enabled);
        let rep = run_cross_model_lockbox(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["inkling_calls"], 0);
        assert_eq!(rep["qwen3_calls"], 0);
    }

    #[test]
    fn python_sandbox_security_and_cross_vm_boolean_parity_pass() {
        run_python_sandbox_security_tests().unwrap();
        verify_rust_python_boolean_cross_vm_parity().unwrap();
    }

    #[test]
    fn python_sandbox_handles_nested_if_loops_floor_div_and_tuple_unpack() {
        let params: Vec<String> = [
            "vol0",
            "demand0",
            "steps",
            "min_vol",
            "flood_vol",
            "inflow",
            "rate",
            "fine",
            "cap_vol",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        // Body-only continuation (exactly what LLM outputs after `def solve(...):\n`)
        let py_body = "    v, d = vol0, demand0
    fee = 0
    for i in range(steps):
        rain = inflow + (i % 4) * 12
        if v >= flood_vol and rain >= d:
            excess = rain - d
            v = min(cap_vol, v + excess // 5)
            fee = max(0, fee - excess // 3)
        elif v < min_vol or d > rain + v:
            shortfall = max(0, d - rain)
            fee += (shortfall * rate) // 8 + fine
            v = min(cap_vol, v + min_vol // 2)
        else:
            if rain >= d:
                v = min(cap_vol, v + rain - d)
            else:
                release = min(v, d - rain)
                v -= release
                fee += ((d - rain - release) * rate) // 8
        d = max(15, d + (v % 11) - 5)
    if v >= min_vol and fee <= fine * 2:
        return v * 2 + fine * 3 - min(v, fee // 2)
    else:
        return v + cap_vol // 5 + fee // 4
";
        let rust_dsl = "
    v = vol0
    d = demand0
    fee = 0
    for i in 0..steps {
        rain = inflow + (i % 4) * 12
        if v >= flood_vol && rain >= d {
            excess = rain - d
            v = min(cap_vol, v + excess / 5)
            fee = max(0, fee - excess / 3)
        } else if v < min_vol || d > rain + v {
            shortfall = max(0, d - rain)
            fee = fee + (shortfall * rate) / 8 + fine
            v = min(cap_vol, v + min_vol / 2)
        } else {
            if rain >= d {
                v = min(cap_vol, v + rain - d)
            } else {
                release = min(v, d - rain)
                v = v - release
                fee = fee + ((d - rain - release) * rate) / 8
            }
        }
        d = max(15, d + (v % 11) - 5)
    }
    if v >= min_vol && fee <= fine * 2 {
        return v * 2 + fine * 3 - min(v, fee / 2)
    } else {
        return v + cap_vol / 5 + fee / 4
    }
";
        let probes = generate_8_synthetic_probes(&[220, 190, 9, 110, 330, 160, 18, 45, 620], 0);
        let r_res = eval_rust_dsl_on_probes(rust_dsl, &params, &probes);
        let p_res = eval_python_ast_on_probes(py_body, &params, &probes);
        match (r_res, p_res) {
            (ProbeEvalResult::Ok(rv), ProbeEvalResult::Ok(pv)) => {
                assert_eq!(rv, pv, "Rust-DSL and Python-AST must agree on all 8 hydro probes");
                assert!(rv[0] > 0);
            }
            (r, p) => panic!("unexpected eval failure: rust={r:?}, py={p:?}"),
        }
    }

    #[test]
    fn write_path_firewalls_block_protected_paths_and_allow_wave_x6_out() {
        assert!(
            assert_writable_cross_model_out_path(
                Path::new("runs/wave-x6/20261128-cross-model-zero-chk-lockbox/WAVE_X6_CROSS_MODEL_RESULTS.json"),
                "out"
            )
            .is_ok()
        );
        for bad in [
            "runs/coord/r2/best/bundle/out.json",
            "populations/envlab-zero-chk-sym-lockbox-v2/out.json",
            "protected/envlab-zero-chk-sym-lockbox-v2/out.json",
            "runs/val/out.json",
            "configs/foo.json",
            "crates/rsi-runner/src/foo.rs",
        ] {
            assert!(
                assert_writable_cross_model_out_path(Path::new(bad), "out").is_err(),
                "firewall must reject `{bad}`"
            );
        }
    }

    #[test]
    fn differential_disagreement_triggers_witness_repair_and_eliminates_false_consensus() {
        let prompt = "Compute the final integer demo score using exact integer division.\n\
Given integer inputs: x, y, n.\n\
Rule:\n\
Start with a = x.\n\
Repeat for i = 0, 1, ..., n - 1:\n\
- If a >= y: a = a - 2\n\
- Else: a = a + 3\n\
- a = a + 1\n\
Return a.\n\
Target query: x = 10, y = 12, n = 5.\n\
Return the exact integer answer for the target query.";
        let parsed = parse_prompt_problem(prompt).unwrap();
        let probes = generate_8_synthetic_probes(&parsed.target_args, 0);
        let task = BlindZeroChkTask {
            task_id: "demo_0".into(),
            cohort_index: 0,
            episode_index: 0,
            prompt: prompt.into(),
            parsed,
            probes,
        };
        let mut st = TaskDualState::default();
        let mut stats = DualArmInternalStats::default();

        // Round 0: Model A (Rust-DSL) puts `a = a + 1` inside `else` (bug!), Model B (Python) puts it outside (correct!)
        let buggy_rust = "a = x\nfor i in 0..n {\n  if a >= y { a = a - 2 } else { a = a + 3\n  a = a + 1 }\n}\nreturn a";
        let good_py = "    a = x\n    for i in range(n):\n        if a >= y:\n            a = a - 2\n        else:\n            a = a + 3\n        a = a + 1\n    return a";
        eval_and_update_dual_round(&task, 0, buggy_rust, 100, 10.0, good_py, 100, 10.0, &mut st, &mut stats);
        assert!(st.agreed_ans.is_none());
        assert_eq!(stats.differential_disagreements_caught, 1);
        assert!(st.rust_fb.as_ref().unwrap().1.contains("Differential counterexample"));

        // Round 1: Model A fixes its bug after counterexample feedback -> exact 8/8 consensus!
        let fixed_rust = "a = x\nfor i in 0..n {\n  if a >= y { a = a - 2 } else { a = a + 3 }\n  a = a + 1\n}\nreturn a";
        eval_and_update_dual_round(&task, 1, fixed_rust, 120, 12.0, good_py, 120, 12.0, &mut st, &mut stats);
        assert!(st.agreed_ans.is_some());
        assert_eq!(stats.consensus_reached, 1);
        assert_eq!(stats.repaired_from_disagreement, 1);
    }
}

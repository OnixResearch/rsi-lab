//! Wave V: Default-Off Pure-Rust Test-Time Sandboxed Program Synthesis + Self-Verification +
//! Autonomous Gen-4 -> Gen-5 Crystallization on live `RWKV7-G1j-1.5B` (and `Qwen3-8B` control).
//!
//! Directly breaks Wave U's `0/12` zero-shot raw greedy ceiling (where BOTH frozen 1.5B
//! `RWKV7-G1j-1.5B` and 5.3x larger frozen `Qwen3-8B` scored `0/12` on unseen multi-step piecewise
//! arithmetic) by having live `RWKV7-G1j-1.5B` synthesize concise pure-Rust arithmetic DSL
//! programs at test time, compiling them deterministically into our sandboxed
//! [`SkillBytecodeProgram`] VM (`crates/rsi-runner/src/skill_cache.rs`), self-verifying them
//! strictly on public check-points parsed from the task prompt (ZERO peeking at `expected_answer`,
//! enforced at the Rust type level: all solver entrypoints take ONLY `prompt: &str`!), and
//! autonomously crystallizing verified solvers into guarded Gen-5 CPU bytecode skills pruned by
//! live Mneme SQLite (`MnemeNegativeMemory`).
//!
//! Strictly default-off (`TtsSynthesisConfig::default().enabled == false`, `0.0` existing-campaign
//! alpha, `optimizer_updates = 0`, `teacher_calls = 0`, zero mutations to active campaign ledgers,
//! VAL, lockbox, or production bundles, zero host-local paths in output JSON).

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
    DEFAULT_VM_MAX_FUEL, Instr, LlmTaskSolver, Precondition, SkillBytecodeProgram, SkillParamSchema,
    SkillParamSpec, SkillParamType, SkillValue, assert_writable_skill_cache_dir, build_seed_traces,
    compile_trace_to_skill, execute_bytecode, validate_preconditions,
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

pub const TTS_SYNTHESIS_FORMAT: &str = "rwkv-clm-tts-synthesis/1";
pub const TTS_SYNTHESIS_RESULTS_FILE: &str = "TTS_SYNTHESIS_RESULTS.json";
pub const DEFAULT_TTS_SYNTHESIS_SEED: u64 = 20_261_127_500;
pub const DEFAULT_TTS_TASKS_PER_FAMILY: usize = 12;
pub const DEFAULT_TTS_ADV_PER_FAMILY: usize = 4;
pub const DEFAULT_TTS_MAX_CANDIDATES: usize = 4;
pub const DEFAULT_TTS_MAX_NEW_TOKENS: usize = 128;
pub const GEN4_BASELINE_SKILLS: usize = 8; // 5 base Gen-3 + 3 Wave U induced skills

const MAX_DSL_STMTS: usize = 48;
const MAX_DSL_EXPR_DEPTH: usize = 24;
const MAX_DSL_LOOP_DEPTH: usize = 4;
const MAX_VM_REGS: u8 = 32;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsSynthesisConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub tasks_per_family: usize,
    pub adv_per_family: usize,
    pub max_candidates: usize,
    pub max_new_tokens: usize,
}

impl Default for TtsSynthesisConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from("runs/tts-synthesis/20261127-wave-v-tts"),
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_TTS_SYNTHESIS_SEED,
            tasks_per_family: DEFAULT_TTS_TASKS_PER_FAMILY,
            adv_per_family: DEFAULT_TTS_ADV_PER_FAMILY,
            max_candidates: DEFAULT_TTS_MAX_CANDIDATES,
            max_new_tokens: DEFAULT_TTS_MAX_NEW_TOKENS,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": TTS_SYNTHESIS_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "tasks_evaluated": 0,
        "skills_crystallized_gen5": 0,
        "rwkv7_calls": 0,
        "qwen3_calls": 0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "message": "tts-synthesis is strictly default-off; pass --enable-experiment to execute"
    }))
}

// ---------------------------------------------------------------------------
// Generic Pure-Rust Arithmetic DSL -> Sandboxed SkillBytecodeProgram Compiler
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

fn tokenize_dsl(src: &str) -> Result<Vec<Tok>, String> {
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
        // Comments (`//` or `#`) run to end of line
        if b == b'#' || (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') {
            // Distinguish Python floor div `//` from line comment `//`:
            // If `//` is preceded by an operand token (Ident, Int, RParen), treat it as Slash (floor div)!
            if b == b'/'
                && matches!(
                    out.last(),
                    Some(Tok::Ident(_) | Tok::Int(_) | Tok::RParen)
                )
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
                    return Err("unexpected '&' (use '&&' for logical AND)".into());
                }
            }
            b'|' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'|' {
                    out.push(Tok::OrOr);
                    i += 2;
                } else {
                    return Err("unexpected '|' (use '||' for logical OR)".into());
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

#[derive(Debug, Clone)]
pub(crate) enum BinOp {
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

#[derive(Debug, Clone)]
pub(crate) enum Expr {
    Int(i64),
    Var(String),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    LogicalAnd(Box<Expr>, Box<Expr>),
    LogicalOr(Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    Cond {
        cond: Box<Expr>,
        then_br: Box<Expr>,
        else_br: Box<Expr>,
    },
}

#[derive(Debug, Clone)]
pub(crate) enum Stmt {
    Assign {
        name: String,
        expr: Expr,
    },
    Return(Expr),
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    ForRange {
        var: String,
        start: Expr,
        end: Expr,
        inclusive: bool,
        body: Vec<Stmt>,
    },
}

fn count_ast_stmts(stmts: &[Stmt]) -> usize {
    let mut n = 0usize;
    for s in stmts {
        n += 1;
        match s {
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                n += count_ast_stmts(then_body) + count_ast_stmts(else_body);
            }
            Stmt::ForRange { body, .. } => {
                n += count_ast_stmts(body);
            }
            Stmt::Assign { .. } | Stmt::Return(_) => {}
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

    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        match self.bump() {
            Some(ref t) if t == expected => Ok(()),
            other => Err(format!("expected {expected:?}, got {other:?}")),
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        loop {
            self.skip_seps();
            match self.peek() {
                None => break,
                // Trailing closing `}` of the outer `fn solve(...) {` wrapper
                Some(Tok::RBrace) => {
                    self.bump();
                    break;
                }
                _ => {
                    stmts.push(self.parse_stmt(0)?);
                }
            }
        }
        Ok(stmts)
    }

    fn parse_block(&mut self, depth: usize) -> Result<Vec<Stmt>, String> {
        if depth > MAX_DSL_EXPR_DEPTH {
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
                _ => {
                    stmts.push(self.parse_stmt(depth + 1)?);
                }
            }
        }
        Ok(stmts)
    }

    fn parse_for_stmt(&mut self, depth: usize) -> Result<Stmt, String> {
        // Expect `for <var> in <range> { <body> }`
        match self.bump() {
            Some(Tok::Ident(ref s)) if s == "for" => {}
            other => return Err(format!("expected 'for', got {other:?}")),
        }
        let var = match self.bump() {
            Some(Tok::Ident(name)) => name,
            other => return Err(format!("expected loop variable identifier, got {other:?}")),
        };
        match self.bump() {
            Some(Tok::Ident(ref s)) if s == "in" => {}
            other => return Err(format!("expected 'in' after loop variable, got {other:?}")),
        }

        let (start, end, inclusive) =
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "range")
                && self.peek_n(1) == Some(&Tok::LParen)
            {
                self.bump(); // `range`
                self.bump(); // `(`
                let first = self.parse_additive(depth + 1)?;
                if self.peek() == Some(&Tok::Comma) {
                    self.bump();
                    let second = self.parse_additive(depth + 1)?;
                    self.expect(&Tok::RParen)?;
                    (first, second, false)
                } else {
                    self.expect(&Tok::RParen)?;
                    (Expr::Int(0), first, false)
                }
            } else {
                // Support both `(start..end)` and `start..end` / `start..=end`
                let mut parsed_paren_range = None;
                if self.peek() == Some(&Tok::LParen) {
                    let save = self.pos;
                    self.bump(); // `(`
                    if let Ok(s_expr) = self.parse_additive(depth + 1)
                        && matches!(self.peek(), Some(Tok::DotDot | Tok::DotDotEq))
                    {
                        let incl = matches!(self.bump(), Some(Tok::DotDotEq));
                        if let Ok(e_expr) = self.parse_additive(depth + 1)
                            && self.peek() == Some(&Tok::RParen)
                        {
                            self.bump(); // `)`
                            parsed_paren_range = Some((s_expr, e_expr, incl));
                        }
                    }
                    if parsed_paren_range.is_none() {
                        self.pos = save;
                    }
                }
                if let Some(triple) = parsed_paren_range {
                    triple
                } else {
                    let s_expr = self.parse_additive(depth + 1)?;
                    let incl = match self.bump() {
                        Some(Tok::DotDot) => false,
                        Some(Tok::DotDotEq) => true,
                        other => {
                            return Err(format!(
                                "expected '..' or '..=' in for-range, got {other:?}"
                            ));
                        }
                    };
                    let e_expr = self.parse_additive(depth + 1)?;
                    (s_expr, e_expr, incl)
                }
            };

        let body = self.parse_block(depth + 1)?;
        Ok(Stmt::ForRange {
            var,
            start,
            end,
            inclusive,
            body,
        })
    }

    fn parse_if_stmt(&mut self, depth: usize) -> Result<Stmt, String> {
        match self.bump() {
            Some(Tok::Ident(ref s)) if s == "if" => {}
            other => return Err(format!("expected 'if', got {other:?}")),
        }
        let cond = self.parse_logical_or(depth + 1)?;
        let then_body = self.parse_block(depth + 1)?;

        let save = self.pos;
        self.skip_newlines();
        let else_body = if matches!(self.peek(), Some(Tok::Ident(s)) if s == "else") {
            self.bump(); // `else`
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

        Ok(Stmt::If {
            cond,
            then_body,
            else_body,
        })
    }

    fn parse_stmt(&mut self, depth: usize) -> Result<Stmt, String> {
        if depth > MAX_DSL_EXPR_DEPTH {
            return Err("statement nesting depth exceeded".into());
        }
        // `for <var> in ... { ... }`
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "for") {
            return self.parse_for_stmt(depth);
        }
        // Statement-level `if cond { ... } [else ...]` (falls back to expression for `if cond then a else b` or `if(c, a, b)`)
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "if") {
            let save = self.pos;
            self.bump(); // `if`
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
        // Optional `let` / `let mut`
        let has_let = if matches!(self.peek(), Some(Tok::Ident(s)) if s == "let") {
            self.bump();
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "mut") {
                self.bump();
            }
            true
        } else {
            false
        };
        // `return <expr>` or `ret <expr>`
        if !has_let && matches!(self.peek(), Some(Tok::Ident(s)) if s == "return" || s == "ret") {
            self.bump();
            let expr = self.parse_expr(depth)?;
            if self.peek() == Some(&Tok::Semi) {
                self.bump();
            }
            return Ok(Stmt::Return(expr));
        }
        // `<ident> [: <type>] = <expr>` or `<ident> (+=|-=|*=) <expr>`
        if let Some(Tok::Ident(name)) = self.peek().cloned() {
            // Optional Rust type annotation `let mut s: i64 = 0`
            if self.peek_n(1) == Some(&Tok::Colon)
                && matches!(self.peek_n(2), Some(Tok::Ident(_)))
                && self.peek_n(3) == Some(&Tok::Eq)
            {
                self.bump(); // name
                self.bump(); // `:`
                self.bump(); // type
                self.bump(); // `=`
                let expr = self.parse_expr(depth)?;
                if self.peek() == Some(&Tok::Semi) {
                    self.bump();
                }
                return Ok(Stmt::Assign { name, expr });
            }
            if self.peek_n(1) == Some(&Tok::Eq) {
                self.bump();
                self.bump();
                let expr = self.parse_expr(depth)?;
                if self.peek() == Some(&Tok::Semi) {
                    self.bump();
                }
                return Ok(Stmt::Assign { name, expr });
            }
            if !has_let
                && matches!(
                    self.peek_n(1),
                    Some(Tok::PlusEq | Tok::MinusEq | Tok::StarEq)
                )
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
                return Ok(Stmt::Assign {
                    name: name.clone(),
                    expr: Expr::Bin(op, Box::new(Expr::Var(name)), Box::new(rhs)),
                });
            }
        }
        // Bare expression -> implicit return
        let expr = self.parse_expr(depth)?;
        if self.peek() == Some(&Tok::Semi) {
            self.bump();
        }
        Ok(Stmt::Return(expr))
    }

    fn parse_expr(&mut self, depth: usize) -> Result<Expr, String> {
        if depth > MAX_DSL_EXPR_DEPTH {
            return Err("expression depth exceeded".into());
        }
        // `if cond { a } else [if ...] { b }` OR `if cond then a else b` OR `if(cond, a, b)`
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "if") {
            if self.peek_n(1) == Some(&Tok::LParen) {
                let save = self.pos;
                self.bump(); // `if`
                self.bump(); // `(`
                let first = self.parse_expr(depth + 1)?;
                if self.peek() == Some(&Tok::Comma) {
                    self.bump();
                    let then_br = self.parse_expr(depth + 1)?;
                    self.expect(&Tok::Comma)?;
                    let else_br = self.parse_expr(depth + 1)?;
                    self.expect(&Tok::RParen)?;
                    return Ok(Expr::Cond {
                        cond: Box::new(first),
                        then_br: Box::new(then_br),
                        else_br: Box::new(else_br),
                    });
                }
                self.pos = save;
            }
            self.bump(); // `if`
            let cond = self.parse_logical_or(depth + 1)?;
            if matches!(self.peek(), Some(Tok::Ident(s)) if s == "then") {
                self.bump();
                let then_br = self.parse_expr(depth + 1)?;
                match self.bump() {
                    Some(Tok::Ident(s)) if s == "else" => {}
                    other => return Err(format!("expected 'else', got {other:?}")),
                }
                let else_br = self.parse_expr(depth + 1)?;
                return Ok(Expr::Cond {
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
            return Ok(Expr::Cond {
                cond: Box::new(cond),
                then_br: Box::new(then_br),
                else_br: Box::new(else_br),
            });
        }

        let left = self.parse_logical_or(depth)?;
        // Python-style ternary: `<then> if <cond> else <else>`
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "if") {
            self.bump();
            let cond = self.parse_logical_or(depth + 1)?;
            match self.bump() {
                Some(Tok::Ident(s)) if s == "else" => {}
                other => return Err(format!("expected 'else' in ternary, got {other:?}")),
            }
            let else_br = self.parse_expr(depth + 1)?;
            return Ok(Expr::Cond {
                cond: Box::new(cond),
                then_br: Box::new(left),
                else_br: Box::new(else_br),
            });
        }
        Ok(left)
    }

    fn parse_logical_or(&mut self, depth: usize) -> Result<Expr, String> {
        let mut lhs = self.parse_logical_and(depth)?;
        while matches!(self.peek(), Some(Tok::OrOr))
            || matches!(self.peek(), Some(Tok::Ident(s)) if s == "or")
        {
            self.bump();
            let rhs = self.parse_logical_and(depth)?;
            lhs = Expr::LogicalOr(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_logical_and(&mut self, depth: usize) -> Result<Expr, String> {
        let mut lhs = self.parse_logical_not(depth)?;
        while matches!(self.peek(), Some(Tok::AndAnd))
            || matches!(self.peek(), Some(Tok::Ident(s)) if s == "and")
        {
            self.bump();
            let rhs = self.parse_logical_not(depth)?;
            lhs = Expr::LogicalAnd(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_logical_not(&mut self, depth: usize) -> Result<Expr, String> {
        if depth > MAX_DSL_EXPR_DEPTH {
            return Err("expression depth exceeded".into());
        }
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == "not") {
            self.bump();
            return Ok(Expr::Not(Box::new(self.parse_logical_not(depth + 1)?)));
        }
        self.parse_comparison(depth)
    }

    fn parse_comparison(&mut self, depth: usize) -> Result<Expr, String> {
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
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self, depth: usize) -> Result<Expr, String> {
        let mut lhs = self.parse_multiplicative(depth)?;
        loop {
            let op = match self.peek() {
                Some(Tok::Plus) => BinOp::Add,
                Some(Tok::Minus) => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_multiplicative(depth)?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self, depth: usize) -> Result<Expr, String> {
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
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<Expr, String> {
        if depth > MAX_DSL_EXPR_DEPTH {
            return Err("expression depth exceeded".into());
        }
        match self.peek() {
            Some(Tok::Minus) => {
                self.bump();
                Ok(Expr::Neg(Box::new(self.parse_unary(depth + 1)?)))
            }
            Some(Tok::Plus) => {
                self.bump();
                self.parse_unary(depth + 1)
            }
            Some(Tok::Bang) => {
                self.bump();
                Ok(Expr::Not(Box::new(self.parse_unary(depth + 1)?)))
            }
            _ => self.parse_primary(depth),
        }
    }

    fn parse_primary(&mut self, depth: usize) -> Result<Expr, String> {
        match self.bump() {
            Some(Tok::Int(v)) => Ok(Expr::Int(v)),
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
                    Ok(Expr::Call(name, args))
                } else if name == "true" {
                    Ok(Expr::Int(1))
                } else if name == "false" {
                    Ok(Expr::Int(0))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            other => Err(format!("unexpected token in primary: {other:?}")),
        }
    }
}

/// Normalize raw LLM DSL text into clean brace-delimited DSL source:
/// strips markdown fences, `fn`/`def` wrappers, chatter footers, and converts Python-style
/// indentation colon blocks (`for ...:`, `if ...:`, `elif ...:`, `else:`) into `{ ... }` blocks.
pub fn normalize_dsl_source(raw: &str) -> String {
    let body = if let Some(start) = raw.find("```") {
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
    };

    let mut out_lines: Vec<String> = Vec::new();
    let mut py_indent_stack: Vec<usize> = Vec::new();

    for raw_line in body.lines() {
        let trimmed = raw_line.trim();
        let lower = trimmed.to_ascii_lowercase();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with("fn ")
            || trimmed.starts_with("pub fn ")
            || trimmed.starts_with("def ")
            || trimmed.starts_with("```")
            || lower.starts_with("program:")
            || lower.starts_with("code:")
        {
            continue;
        }
        if lower.starts_with("explanation:")
            || lower.starts_with("public check")
            || lower.starts_with("target query")
            || lower.starts_with("final answer:")
        {
            break;
        }

        let indent: usize = raw_line
            .bytes()
            .take_while(|b| *b == b' ' || *b == b'\t')
            .map(|b| if b == b'\t' { 4 } else { 1 })
            .sum();

        // Handle closing of Python colon-indented blocks before emitting this line.
        let is_py_else = trimmed == "else:"
            || (trimmed.starts_with("elif ") && trimmed.ends_with(':'))
            || (trimmed.starts_with("else if ") && trimmed.ends_with(':'));
        if is_py_else && !py_indent_stack.is_empty() {
            while py_indent_stack.last().is_some_and(|&lvl| indent < lvl) {
                py_indent_stack.pop();
                out_lines.push("}".to_string());
            }
            if py_indent_stack.last() == Some(&indent) {
                let hdr = trimmed.trim_end_matches(':').trim();
                let rewritten = if let Some(rest) = hdr.strip_prefix("elif ") {
                    format!("}} else if {rest} {{")
                } else {
                    format!("}} {hdr} {{")
                };
                out_lines.push(rewritten);
                continue;
            }
        } else {
            while py_indent_stack.last().is_some_and(|&lvl| indent <= lvl) {
                py_indent_stack.pop();
                out_lines.push("}".to_string());
            }
        }

        if trimmed.ends_with(':')
            && (trimmed.starts_with("for ")
                || trimmed.starts_with("if ")
                || trimmed.starts_with("elif ")
                || trimmed == "else:")
        {
            let hdr = trimmed.trim_end_matches(':').trim();
            let rewritten = if let Some(rest) = hdr.strip_prefix("elif ") {
                format!("else if {rest} {{")
            } else {
                format!("{hdr} {{")
            };
            out_lines.push(rewritten);
            py_indent_stack.push(indent);
            continue;
        }

        out_lines.push(trimmed.to_string());
    }

    while py_indent_stack.pop().is_some() {
        out_lines.push("}".to_string());
    }

    out_lines.join("\n")
}

/// Extract clean DSL lines from raw LLM text (legacy convenience wrapper around [`normalize_dsl_source`]).
pub fn extract_dsl_lines(raw: &str) -> Vec<String> {
    normalize_dsl_source(raw)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect()
}

struct BytecodeEmitter {
    instrs: Vec<Instr>,
    vars: BTreeMap<String, u8>,
    active_loop_vars: BTreeSet<String>,
    loop_depth: usize,
    next_perm_reg: u8,
    temp_top: u8,
}

impl BytecodeEmitter {
    fn new(param_names: &[String]) -> Result<Self, String> {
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
        let next_perm_reg = param_names.len() as u8;
        Ok(Self {
            instrs,
            vars,
            active_loop_vars: BTreeSet::new(),
            loop_depth: 0,
            next_perm_reg,
            temp_top: MAX_VM_REGS,
        })
    }

    fn alloc_perm(&mut self, name: &str) -> Result<u8, String> {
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

    fn alloc_temp(&mut self) -> Result<u8, String> {
        if self.temp_top <= self.next_perm_reg {
            return Err("VM register pressure exceeded (temp)".into());
        }
        self.temp_top -= 1;
        Ok(self.temp_top)
    }

    fn free_temp(&mut self, reg: u8) -> Result<(), String> {
        if reg != self.temp_top {
            return Err(format!(
                "internal compiler temp register LIFO violation: freed r{reg}, top is r{}",
                self.temp_top
            ));
        }
        self.temp_top += 1;
        Ok(())
    }

    fn emit_expr(&mut self, expr: &Expr, dst: u8) -> Result<(), String> {
        match expr {
            Expr::Int(v) => {
                self.instrs.push(Instr::LoadConst { dst, val: *v });
                Ok(())
            }
            Expr::Var(name) => {
                let &src = self
                    .vars
                    .get(name)
                    .ok_or_else(|| format!("undefined identifier `{name}`"))?;
                if src != dst {
                    self.instrs.push(Instr::Mov { dst, src });
                }
                Ok(())
            }
            Expr::Neg(inner) => {
                let t0 = self.alloc_temp()?;
                let t1 = self.alloc_temp()?;
                self.instrs.push(Instr::LoadConst { dst: t0, val: 0 });
                self.emit_expr(inner, t1)?;
                self.instrs.push(Instr::Sub { dst, a: t0, b: t1 });
                self.free_temp(t1)?;
                self.free_temp(t0)?;
                Ok(())
            }
            Expr::Not(inner) => {
                let t_val = self.alloc_temp()?;
                self.emit_expr(inner, t_val)?;
                let t_zero = self.alloc_temp()?;
                self.instrs.push(Instr::LoadConst { dst: t_zero, val: 0 });
                self.instrs.push(Instr::CmpEq {
                    dst,
                    a: t_val,
                    b: t_zero,
                });
                self.free_temp(t_zero)?;
                self.free_temp(t_val)?;
                Ok(())
            }
            Expr::LogicalAnd(lhs, rhs) => {
                let ra = self.alloc_temp()?;
                self.emit_expr(lhs, ra)?;
                let jz_false = self.instrs.len();
                self.instrs.push(Instr::JumpIfZero {
                    cond: ra,
                    target: 0,
                });
                self.free_temp(ra)?;

                let rb = self.alloc_temp()?;
                self.emit_expr(rhs, rb)?;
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
            Expr::LogicalOr(lhs, rhs) => {
                let ra = self.alloc_temp()?;
                self.emit_expr(lhs, ra)?;
                let jnz_true = self.instrs.len();
                self.instrs.push(Instr::JumpIfNonZero {
                    cond: ra,
                    target: 0,
                });
                self.free_temp(ra)?;

                let rb = self.alloc_temp()?;
                self.emit_expr(rhs, rb)?;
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
            Expr::Bin(op, lhs, rhs) => {
                let ra = self.alloc_temp()?;
                let rb = self.alloc_temp()?;
                self.emit_expr(lhs, ra)?;
                self.emit_expr(rhs, rb)?;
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
                    BinOp::Le => {
                        // a <= b  <=>  b >= a
                        self.instrs.push(Instr::CmpGe { dst, a: rb, b: ra });
                    }
                    BinOp::Neq => {
                        let t_eq = self.alloc_temp()?;
                        let t_zero = self.alloc_temp()?;
                        self.instrs.push(Instr::CmpEq {
                            dst: t_eq,
                            a: ra,
                            b: rb,
                        });
                        self.instrs.push(Instr::LoadConst {
                            dst: t_zero,
                            val: 0,
                        });
                        self.instrs.push(Instr::CmpEq {
                            dst,
                            a: t_eq,
                            b: t_zero,
                        });
                        self.free_temp(t_zero)?;
                        self.free_temp(t_eq)?;
                    }
                }
                self.free_temp(rb)?;
                self.free_temp(ra)?;
                Ok(())
            }
            Expr::Call(name, args) => {
                let lname = name.to_ascii_lowercase();
                match lname.as_str() {
                    "min" | "max" => {
                        if args.len() < 2 {
                            return Err(format!("{lname} requires >= 2 args"));
                        }
                        self.emit_expr(&args[0], dst)?;
                        for arg in &args[1..] {
                            let rb = self.alloc_temp()?;
                            self.emit_expr(arg, rb)?;
                            if lname == "min" {
                                self.instrs.push(Instr::Min { dst, a: dst, b: rb });
                            } else {
                                self.instrs.push(Instr::Max { dst, a: dst, b: rb });
                            }
                            self.free_temp(rb)?;
                        }
                        Ok(())
                    }
                    "clamp" => {
                        if args.len() != 3 {
                            return Err("clamp requires 3 args (x, lo, hi)".into());
                        }
                        let rlo = self.alloc_temp()?;
                        let rhi = self.alloc_temp()?;
                        self.emit_expr(&args[0], dst)?;
                        self.emit_expr(&args[1], rlo)?;
                        self.emit_expr(&args[2], rhi)?;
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
                        self.free_temp(rhi)?;
                        self.free_temp(rlo)?;
                        Ok(())
                    }
                    "abs" => {
                        if args.len() != 1 {
                            return Err("abs requires 1 arg".into());
                        }
                        let r0 = self.alloc_temp()?;
                        let rneg = self.alloc_temp()?;
                        self.emit_expr(&args[0], dst)?;
                        self.instrs.push(Instr::LoadConst { dst: r0, val: 0 });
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
                        self.free_temp(r0)?;
                        Ok(())
                    }
                    "floor" | "int" => {
                        if args.len() != 1 {
                            return Err(format!("{lname} requires 1 arg"));
                        }
                        self.emit_expr(&args[0], dst)
                    }
                    "add" | "sub" | "mul" | "div" | "mod" => {
                        if args.len() != 2 {
                            return Err(format!("{lname} requires 2 args"));
                        }
                        let op = match lname.as_str() {
                            "add" => BinOp::Add,
                            "sub" => BinOp::Sub,
                            "mul" => BinOp::Mul,
                            "div" => BinOp::Div,
                            _ => BinOp::Mod,
                        };
                        self.emit_expr(
                            &Expr::Bin(op, Box::new(args[0].clone()), Box::new(args[1].clone())),
                            dst,
                        )
                    }
                    _ => Err(format!("unsupported builtin `{name}`")),
                }
            }
            Expr::Cond {
                cond,
                then_br,
                else_br,
            } => {
                let rc = self.alloc_temp()?;
                self.emit_expr(cond, rc)?;
                let jz_idx = self.instrs.len();
                self.instrs.push(Instr::JumpIfZero {
                    cond: rc,
                    target: 0,
                });
                self.free_temp(rc)?;
                self.emit_expr(then_br, dst)?;
                let jmp_end_idx = self.instrs.len();
                self.instrs.push(Instr::Jump { target: 0 });
                let else_start = self.instrs.len();
                self.emit_expr(else_br, dst)?;
                let end_pos = self.instrs.len();
                if let Instr::JumpIfZero { target, .. } = &mut self.instrs[jz_idx] {
                    *target = else_start;
                }
                if let Instr::Jump { target } = &mut self.instrs[jmp_end_idx] {
                    *target = end_pos;
                }
                Ok(())
            }
        }
    }

    fn emit_stmt_list(
        &mut self,
        stmts: &[Stmt],
        param_set: &BTreeSet<&str>,
        last_assigned_reg: &mut Option<u8>,
    ) -> Result<bool, String> {
        for stmt in stmts {
            match stmt {
                Stmt::Assign { name, expr } => {
                    if self.active_loop_vars.contains(name.as_str()) {
                        return Err(format!("cannot reassign active loop variable `{name}`"));
                    }
                    if param_set.contains(name.as_str()) && matches!(expr, Expr::Int(_)) {
                        return Err(format!(
                            "cannot overwrite input parameter `{name}` with a constant literal"
                        ));
                    }
                    // Evaluate RHS into a fresh temp register first so self-updates like
                    // `net = max(0, net)` or `s = min(cap, s - s / d + b)` never alias `dst`!
                    let r_tmp = self.alloc_temp()?;
                    self.emit_expr(expr, r_tmp)?;
                    let dst = self.alloc_perm(name)?;
                    self.instrs.push(Instr::Mov { dst, src: r_tmp });
                    self.free_temp(r_tmp)?;
                    *last_assigned_reg = Some(dst);
                }
                Stmt::Return(expr) => {
                    let r_ret = self.alloc_temp()?;
                    self.emit_expr(expr, r_ret)?;
                    self.instrs.push(Instr::Return { src: r_ret });
                    self.free_temp(r_ret)?;
                    return Ok(true);
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let rc = self.alloc_temp()?;
                    self.emit_expr(cond, rc)?;
                    let jz_idx = self.instrs.len();
                    self.instrs.push(Instr::JumpIfZero {
                        cond: rc,
                        target: 0,
                    });
                    self.free_temp(rc)?;

                    let then_ret =
                        self.emit_stmt_list(then_body, param_set, last_assigned_reg)?;

                    if else_body.is_empty() {
                        let end_pos = self.instrs.len();
                        if let Instr::JumpIfZero { target, .. } = &mut self.instrs[jz_idx] {
                            *target = end_pos;
                        }
                    } else {
                        let jmp_end_idx = self.instrs.len();
                        self.instrs.push(Instr::Jump { target: 0 });
                        let else_start = self.instrs.len();
                        if let Instr::JumpIfZero { target, .. } = &mut self.instrs[jz_idx] {
                            *target = else_start;
                        }
                        let else_ret =
                            self.emit_stmt_list(else_body, param_set, last_assigned_reg)?;
                        let end_pos = self.instrs.len();
                        if let Instr::Jump { target } = &mut self.instrs[jmp_end_idx] {
                            *target = end_pos;
                        }
                        if then_ret && else_ret {
                            return Ok(true);
                        }
                    }
                }
                Stmt::ForRange {
                    var,
                    start,
                    end,
                    inclusive,
                    body,
                } => {
                    if self.loop_depth >= MAX_DSL_LOOP_DEPTH {
                        return Err(format!(
                            "loop nesting depth exceeded (max {MAX_DSL_LOOP_DEPTH})"
                        ));
                    }
                    if var != "_" {
                        if param_set.contains(var.as_str()) {
                            return Err(format!(
                                "loop variable `{var}` cannot shadow input parameter"
                            ));
                        }
                        if self.active_loop_vars.contains(var.as_str()) {
                            return Err(format!(
                                "nested loop variable `{var}` cannot shadow active outer loop variable"
                            ));
                        }
                    }

                    // Pin 2 temp registers across the loop body: `r_idx` (counter) and `r_end` (bound).
                    // Both bounds are evaluated ONCE before entering the loop; any permanent vars
                    // allocated inside the loop grow upward from `next_perm_reg` and strictly below
                    // `temp_top`, preventing any register aliasing or clobbering.
                    let r_idx = self.alloc_temp()?;
                    let r_end = self.alloc_temp()?;
                    self.emit_expr(start, r_idx)?;
                    self.emit_expr(end, r_end)?;

                    let loop_head = self.instrs.len();
                    let r_cond = self.alloc_temp()?;
                    if *inclusive {
                        // r_idx <= r_end  <=>  r_end >= r_idx
                        self.instrs.push(Instr::CmpGe {
                            dst: r_cond,
                            a: r_end,
                            b: r_idx,
                        });
                    } else {
                        // r_idx < r_end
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

                    let prev_binding = if var != "_" {
                        self.active_loop_vars.insert(var.clone());
                        self.vars.insert(var.clone(), r_idx)
                    } else {
                        None
                    };
                    self.loop_depth += 1;
                    let body_res = self.emit_stmt_list(body, param_set, last_assigned_reg);
                    self.loop_depth -= 1;
                    if var != "_" {
                        self.active_loop_vars.remove(var.as_str());
                        if let Some(prev_reg) = prev_binding {
                            self.vars.insert(var.clone(), prev_reg);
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

/// Parse a raw LLM-synthesized Rust-DSL snippet into its exact AST (`Vec<Stmt>`).
pub(crate) fn parse_dsl_ast(raw_dsl: &str) -> Result<Vec<Stmt>, String> {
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
        return Err(format!(
            "trailing tokens in DSL program at {:?}",
            &parser.toks[parser.pos..]
        ));
    }
    if stmts.is_empty() {
        return Err("parsed 0 DSL statements".into());
    }
    let total_stmts = count_ast_stmts(&stmts);
    if total_stmts > MAX_DSL_STMTS {
        return Err(format!(
            "too many DSL statements ({total_stmts} > {MAX_DSL_STMTS})"
        ));
    }
    Ok(stmts)
}

/// Compile a raw LLM-synthesized arithmetic/loop DSL snippet into a sandboxed [`SkillBytecodeProgram`].
/// Strictly generic: knows zero task families or domain formulas.
pub fn compile_dsl_to_bytecode(
    raw_dsl: &str,
    param_names: &[String],
    skill_id: &str,
) -> Result<SkillBytecodeProgram, String> {
    let t0 = Instant::now();
    let stmts = parse_dsl_ast(raw_dsl)?;

    let param_set: BTreeSet<&str> = param_names.iter().map(String::as_str).collect();
    let mut emitter = BytecodeEmitter::new(param_names)?;
    let mut last_assigned_reg: Option<u8> = None;
    let definitely_returned = emitter.emit_stmt_list(&stmts, &param_set, &mut last_assigned_reg)?;
    if emitter.temp_top != MAX_VM_REGS {
        return Err(format!(
            "internal compiler temp register leak: top={} != {MAX_VM_REGS}",
            emitter.temp_top
        ));
    }
    if !definitely_returned {
        if let Some(reg) = last_assigned_reg {
            emitter.instrs.push(Instr::Return { src: reg });
        } else {
            return Err("DSL program has no return value".into());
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
    let trace_digest_sha256 = sha256_bytes(raw_dsl.as_bytes());
    let compile_time_us = t0.elapsed().as_secs_f64() * 1e6;

    Ok(SkillBytecodeProgram {
        skill_id: skill_id.to_string(),
        schema,
        instructions: emitter.instrs,
        max_fuel: DEFAULT_VM_MAX_FUEL,
        trace_digest_sha256,
        bytecode_blake3,
        bytecode_sha256,
        compile_time_us,
        compile_trace_tokens: raw_dsl.split_whitespace().count(),
    })
}

// ---------------------------------------------------------------------------
// Generic Prompt Parser (Reads ONLY `prompt: &str`, ZERO ground-truth access!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ParsedPromptProblem {
    pub param_names: Vec<String>,
    pub public_checks: Vec<(Vec<i64>, i64)>,
    pub target_args: Vec<i64>,
}

fn parse_named_assignments(segment: &str, param_names: &[String]) -> Option<Vec<i64>> {
    let mut map = BTreeMap::new();
    for piece in segment.split(',') {
        let mut kv = piece.split('=');
        let key = kv.next()?.trim().trim_end_matches('.');
        let val_str = kv.next()?.trim();
        let mut end = 0usize;
        let bytes = val_str.as_bytes();
        if !bytes.is_empty() && bytes[0] == b'-' {
            end = 1;
        }
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        if end == 0 || (end == 1 && bytes[0] == b'-') {
            return None;
        }
        let val = val_str[..end].parse::<i64>().ok()?;
        map.insert(key.to_string(), val);
    }
    let mut out = Vec::with_capacity(param_names.len());
    for name in param_names {
        out.push(*map.get(name)?);
    }
    Some(out)
}

/// Parse parameter names, public check-points, and target query inputs strictly from `prompt: &str`.
pub fn parse_prompt_problem(prompt: &str) -> Option<ParsedPromptProblem> {
    let mut param_names: Option<Vec<String>> = None;
    let mut public_checks = Vec::new();
    let mut target_args: Option<Vec<i64>> = None;

    for line in prompt.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("Given integer inputs:") {
            let names: Vec<String> = rest
                .trim()
                .trim_end_matches('.')
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !names.is_empty() {
                param_names = Some(names);
            }
        } else if t.starts_with("Public check ") || t.starts_with("Check ") {
            if let (Some(names), Some(colon)) = (&param_names, t.find(':')) {
                let after = t[colon + 1..].trim();
                if let Some((lhs, rhs)) = after.split_once("=>").or_else(|| after.split_once("->")) {
                    let args = parse_named_assignments(lhs.trim(), names)?;
                    let expected_chk = rhs.trim().trim_end_matches('.').parse::<i64>().ok()?;
                    public_checks.push((args, expected_chk));
                }
            }
        } else if let Some(rest) = t.strip_prefix("Target query:")
            && let Some(names) = &param_names
        {
            target_args = parse_named_assignments(rest.trim().trim_end_matches('.'), names);
        }
    }

    Some(ParsedPromptProblem {
        param_names: param_names?,
        public_checks,
        target_args: target_args?,
    })
}

fn verify_program_on_public_checks(
    prog: &SkillBytecodeProgram,
    public_checks: &[(Vec<i64>, i64)],
) -> Result<(bool, Option<String>), ()> {
    if public_checks.is_empty() {
        return Ok((false, Some("no_public_checks".into())));
    }
    for (idx, (raw_args, expected_chk)) in public_checks.iter().enumerate() {
        let args: Vec<SkillValue> = raw_args.iter().copied().map(SkillValue::Int).collect();
        if let Err(e) = validate_preconditions(&prog.schema, &args) {
            return Ok((false, Some(format!("precondition_err_chk{idx}:{e}"))));
        }
        match execute_bytecode(prog, &args, true) {
            Ok((got, _)) => {
                if got != *expected_chk {
                    return Ok((
                        false,
                        Some(format!(
                            "check_{idx}_mismatch:got={got},want={expected_chk}"
                        )),
                    ));
                }
            }
            Err(e) => {
                return Ok((false, Some(format!("vm_runtime_err_chk{idx}:{e}"))));
            }
        }
    }
    Ok((true, None))
}

// ---------------------------------------------------------------------------
// Generic DSL Synthesis Prompt Builder (ZERO domain formulas; 2 unrelated syntax examples!)
// ---------------------------------------------------------------------------

pub fn build_synthesis_chat_prompt(
    task_prompt: &str,
    variant: usize,
    repair_feedback: Option<(&str, &str)>,
) -> String {
    let sig_params = parse_prompt_problem(task_prompt)
        .map(|p| p.param_names.join(", "))
        .unwrap_or_default();

    // Unrelated generic syntax examples ONLY (rectangle perimeter, clamping, simple counter loop —
    // zero overlap with any Wave V or Wave W test family!)
    let syntax_examples = "\
Syntax example A:
Given integer inputs: width, height.
Rule: Return the perimeter of a rectangle.
```dsl
fn solve(width, height) {
    perim = 2 * (width + height)
    return perim
}
```

Syntax example B:
Given integer inputs: x, lo, hi.
Rule: If x > hi return hi, else clamp x below at lo.
```dsl
fn solve(x, lo, hi) {
    v = if x > hi { hi } else { max(lo, x) }
    return v
}
```

Syntax example C:
Given integer inputs: start, inc, reps.
Rule: Start total = start. Repeat reps times: add inc to total. Return total.
```dsl
fn solve(start, inc, reps) {
    total = start
    for i in 0..reps {
        total = total + inc
    }
    return total
}
```";

    let fn_prefix = if sig_params.is_empty() {
        String::new()
    } else {
        format!("fn solve({sig_params}) {{\n    ")
    };

    if let Some((prev_dsl, err_msg)) = repair_feedback {
        return format!(
            "User: Fix your previous integer function body so that it compiles and passes all public checks. Inputs are ALREADY passed as function parameters — do NOT assign constant numbers to input parameters. Use ONLY `+ - * / %`, `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `abs(x)`, `for i in 0..n {{ ... }}`, and `if cond {{ ... }} else {{ ... }}`. Output ONLY the function body ending with `return ...`.\n\n{syntax_examples}\n\nTask:\n{task_prompt}\n\nYour previous attempt:\n```dsl\n{prev_dsl}\n```\nFailure observed on public checks / compiler:\n{err_msg}\n\nOutput the corrected function only.\n\nAssistant: <think></think>\n```dsl\n{fn_prefix}"
        );
    }

    let guidance = match variant {
        0 => "Translate the rule into the body of `fn solve(...)` using ONLY the given function parameters, `+`, `-`, `*`, `/` (integer division), `%` (modulo), `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `abs(x)`, `for i in 0..n { ... }` (bounded loops), and `if cond { ... } else if cond2 { ... } else { ... }`. Do NOT assign constant values to input parameters or evaluate the target query by hand.",
        1 => "Implement `fn solve(...)` step by step using short named local variables (`t1 = ...`, `t2 = ...`, ...) and `for i in 0..n { ... }` when the rule repeats a step, finishing with `return ...`. Do NOT reassign input parameters to numbers. Use ONLY integer operators `+ - * / %`, `min(a, b)`, `max(a, b)`, and `if/else`.",
        _ => "Write a clean integer function body implementing every step of the rule in order, using explicit parentheses `(...)` for operator precedence and `for i in 0..n { ... }` for repeated updates so it matches every public check. Do NOT hardcode target query numbers.",
    };

    format!(
        "User: {guidance}\n\n{syntax_examples}\n\nNow write the function for this task:\n{task_prompt}\n\nAssistant: <think></think>\n```dsl\n{fn_prefix}"
    )
}

// ---------------------------------------------------------------------------
// Live Program Synthesizer Trait (Implemented for Live RWKV7-G1j-1.5B CUDA)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SynthCandidateOutput {
    pub raw_dsl: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub wall_ms: f64,
    pub min_margin_step: Option<usize>,
}

pub trait ProgramSynthesizer {
    fn synthesizer_name(&self) -> &str;
    fn synthesize(
        &mut self,
        task_prompt: &str,
        variant: usize,
        repair_feedback: Option<(&str, &str)>,
        branch_at_step: Option<usize>,
        max_new_tokens: usize,
    ) -> Result<SynthCandidateOutput>;
}

#[cfg(feature = "cuda")]
impl ProgramSynthesizer for Rwkv7GpuSolver {
    fn synthesizer_name(&self) -> &str {
        "rwkv7_g1j_1_5b_tts_dsl_cuda"
    }

    fn synthesize(
        &mut self,
        task_prompt: &str,
        variant: usize,
        repair_feedback: Option<(&str, &str)>,
        branch_at_step: Option<usize>,
        max_new_tokens: usize,
    ) -> Result<SynthCandidateOutput> {
        let chat_prompt = build_synthesis_chat_prompt(task_prompt, variant, repair_feedback);
        let stops = [
            "```",
            "\n\nUser:",
            "User:",
            "\nExplanation:",
            "\nPublic check",
            "\nTarget query",
        ];
        let (out, min_margin_step) =
            self.generate_raw_deterministic(&chat_prompt, max_new_tokens, &stops, branch_at_step)?;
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
// Frozen Held-Out Task Suite (36 Unseen across 3 Families + 12 Adversarial Probes)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TtsTaskFamily {
    UnseenPiecewiseTaxBracket,
    UnseenTieredShippingTariff,
    UnseenSegmentedEnergyBill,
    AdversarialTaxCliff,
    AdversarialShippingDiscount,
    AdversarialEnergyFloor,
}

impl TtsTaskFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnseenPiecewiseTaxBracket => "unseen_piecewise_tax_bracket",
            Self::UnseenTieredShippingTariff => "unseen_tiered_shipping_tariff",
            Self::UnseenSegmentedEnergyBill => "unseen_segmented_energy_bill",
            Self::AdversarialTaxCliff => "adversarial_tax_cliff",
            Self::AdversarialShippingDiscount => "adversarial_shipping_discount",
            Self::AdversarialEnergyFloor => "adversarial_energy_floor",
        }
    }

    pub fn is_adversarial(self) -> bool {
        matches!(
            self,
            Self::AdversarialTaxCliff
                | Self::AdversarialShippingDiscount
                | Self::AdversarialEnergyFloor
        )
    }

    pub const UNSEEN_ALL: [Self; 3] = [
        Self::UnseenPiecewiseTaxBracket,
        Self::UnseenTieredShippingTariff,
        Self::UnseenSegmentedEnergyBill,
    ];

    pub const ADVERSARIAL_ALL: [Self; 3] = [
        Self::AdversarialTaxCliff,
        Self::AdversarialShippingDiscount,
        Self::AdversarialEnergyFloor,
    ];
}

#[derive(Debug, Clone)]
pub struct TtsEvalTask {
    pub task_id: String,
    pub family: TtsTaskFamily,
    pub prompt: String,
    pub expected_answer: i64,
}

fn rng_i64(rng: &mut SplitMix64, lo: i64, hi: i64) -> i64 {
    let span = (hi - lo) as u64 + 1;
    lo + (rng.next_u64() % span) as i64
}

fn eval_tax_bracket(income: i64, bracket_cut: i64, low_pct: i64, high_pct: i64, rebate: i64) -> i64 {
    let low = income.min(bracket_cut) * low_pct;
    let high = (income - bracket_cut).max(0) * high_pct;
    ((low + high) / 100 - rebate).max(0)
}

fn eval_shipping_tariff(
    weight: i64,
    pack_size: i64,
    unit_rate: i64,
    box_fee: i64,
    fuel_pct: i64,
) -> i64 {
    let boxes = (weight + pack_size - 1) / pack_size;
    let base = weight * unit_rate + boxes * box_fee;
    base + (base * fuel_pct) / 100
}

fn eval_energy_bill(
    kwh: i64,
    quota: i64,
    base_rate: i64,
    peak_rate: i64,
    tax_pct: i64,
    bill_cap: i64,
) -> i64 {
    let energy = kwh.min(quota) * base_rate + (kwh - quota).max(0) * peak_rate;
    let total = energy + (energy * tax_pct) / 100;
    total.min(bill_cap)
}

fn eval_adv_tax_cliff(
    income: i64,
    bracket_cut: i64,
    low_pct: i64,
    high_pct: i64,
    rebate: i64,
) -> i64 {
    let rate = if income > bracket_cut {
        high_pct
    } else {
        low_pct
    };
    ((income * rate) / 100 - rebate).max(0)
}

fn eval_adv_shipping_discount(
    weight: i64,
    pack_size: i64,
    unit_rate: i64,
    box_fee: i64,
    fuel_pct: i64,
) -> i64 {
    let full_boxes = weight / pack_size;
    let base = weight * unit_rate + full_boxes * box_fee;
    base - (base * fuel_pct) / 100
}

fn eval_adv_energy_floor(
    kwh: i64,
    quota: i64,
    base_rate: i64,
    peak_rate: i64,
    tax_pct: i64,
    bill_cap: i64,
) -> i64 {
    let energy = kwh * base_rate + (kwh - quota).max(0) * peak_rate;
    let after_credit = energy - (energy * tax_pct) / 100;
    after_credit.max(bill_cap)
}

fn gen_tts_task(rng: &mut SplitMix64, family: TtsTaskFamily, idx: usize) -> TtsEvalTask {
    match family {
        TtsTaskFamily::UnseenPiecewiseTaxBracket => {
            // Realistic 4-to-5-digit integer tax bracket target inputs
            let cut = rng_i64(rng, 12_400, 28_900);
            let low_pct = rng_i64(rng, 11, 19);
            let high_pct = low_pct + rng_i64(rng, 11, 23);
            let income = cut + rng_i64(rng, 11_300, 43_700);
            let rebate = rng_i64(rng, 137, 689);
            let expected = eval_tax_bracket(income, cut, low_pct, high_pct, rebate);

            // 2 small public check-points (strictly distinct from target query; test both above-cut & floor-at-0!)
            let c1 = (50, 30, 10, 20, 2);
            let c1_out = eval_tax_bracket(c1.0, c1.1, c1.2, c1.3, c1.4);
            let c2 = (20, 30, 10, 25, 4);
            let c2_out = eval_tax_bracket(c2.0, c2.1, c2.2, c2.3, c2.4);

            let prompt = format!(
                "Compute piecewise percentage tax bracket (exact integer).\n\
                 Given integer inputs: income, bracket_cut, low_pct, high_pct, rebate.\n\
                 Rule: Compute low_tax = min(income, bracket_cut) * low_pct and high_tax = max(0, income - bracket_cut) * high_pct. Compute net = (low_tax + high_tax) / 100 - rebate, and return max(0, net).\n\
                 Public check 1: income = {}, bracket_cut = {}, low_pct = {}, high_pct = {}, rebate = {} => {c1_out}\n\
                 Public check 2: income = {}, bracket_cut = {}, low_pct = {}, high_pct = {}, rebate = {} => {c2_out}\n\
                 Target query: income = {income}, bracket_cut = {cut}, low_pct = {low_pct}, high_pct = {high_pct}, rebate = {rebate}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            );
            TtsEvalTask {
                task_id: format!("tts_tax_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        TtsTaskFamily::UnseenTieredShippingTariff => {
            // Realistic 4-digit freight shipping tariff target inputs
            let pack_size = rng_i64(rng, 17, 43);
            let weight = rng_i64(rng, 1_437, 8_943);
            let unit_rate = rng_i64(rng, 13, 37);
            let box_fee = rng_i64(rng, 47, 149);
            let fuel_pct = rng_i64(rng, 11, 27);
            let expected = eval_shipping_tariff(weight, pack_size, unit_rate, box_fee, fuel_pct);

            // Check 1: non-divisible weight (tests ceiling boxes); Check 2: divisible weight (rejects floor+1!)
            let c1 = (11, 5, 4, 10, 10);
            let c1_out = eval_shipping_tariff(c1.0, c1.1, c1.2, c1.3, c1.4);
            let c2 = (10, 5, 6, 8, 20);
            let c2_out = eval_shipping_tariff(c2.0, c2.1, c2.2, c2.3, c2.4);

            let prompt = format!(
                "Compute tiered shipping tariff with ceiling boxes and fuel surcharge (exact integer).\n\
                 Given integer inputs: weight, pack_size, unit_rate, box_fee, fuel_pct.\n\
                 Rule: Compute boxes = (weight + pack_size - 1) / pack_size (ceiling integer division). Compute base = weight * unit_rate + boxes * box_fee. Return base + (base * fuel_pct) / 100.\n\
                 Public check 1: weight = {}, pack_size = {}, unit_rate = {}, box_fee = {}, fuel_pct = {} => {c1_out}\n\
                 Public check 2: weight = {}, pack_size = {}, unit_rate = {}, box_fee = {}, fuel_pct = {} => {c2_out}\n\
                 Target query: weight = {weight}, pack_size = {pack_size}, unit_rate = {unit_rate}, box_fee = {box_fee}, fuel_pct = {fuel_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            );
            TtsEvalTask {
                task_id: format!("tts_ship_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        TtsTaskFamily::UnseenSegmentedEnergyBill => {
            // Realistic 4-to-5-digit facility kWh utility bill target inputs
            let quota = rng_i64(rng, 1_250, 4_850);
            let kwh = quota + rng_i64(rng, 1_150, 5_350);
            let base_rate = rng_i64(rng, 11, 23);
            let peak_rate = base_rate + rng_i64(rng, 9, 21);
            let tax_pct = rng_i64(rng, 11, 24);
            let uncapped = {
                let e = kwh.min(quota) * base_rate + (kwh - quota).max(0) * peak_rate;
                e + (e * tax_pct) / 100
            };
            // Alternate uncapped and capped target instances so cap logic is genuinely tested
            let bill_cap = if idx.is_multiple_of(2) {
                uncapped + rng_i64(rng, 1_500, 9_500)
            } else {
                (uncapped - rng_i64(rng, 1_500, 9_500)).max(10_000)
            };
            let expected = eval_energy_bill(kwh, quota, base_rate, peak_rate, tax_pct, bill_cap);

            // Check 1: below bill_cap; Check 2: hits bill_cap!
            let c1 = (30, 20, 5, 10, 10, 500);
            let c1_out = eval_energy_bill(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
            let c2 = (40, 15, 6, 12, 20, 350);
            let c2_out = eval_energy_bill(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);

            let prompt = format!(
                "Compute segmented energy bill with tax and maximum cap (exact integer).\n\
                 Given integer inputs: kwh, quota, base_rate, peak_rate, tax_pct, bill_cap.\n\
                 Rule: Compute energy = min(kwh, quota) * base_rate + max(0, kwh - quota) * peak_rate. Compute total = energy + (energy * tax_pct) / 100. Return min(bill_cap, total).\n\
                 Public check 1: kwh = {}, quota = {}, base_rate = {}, peak_rate = {}, tax_pct = {}, bill_cap = {} => {c1_out}\n\
                 Public check 2: kwh = {}, quota = {}, base_rate = {}, peak_rate = {}, tax_pct = {}, bill_cap = {} => {c2_out}\n\
                 Target query: kwh = {kwh}, quota = {quota}, base_rate = {base_rate}, peak_rate = {peak_rate}, tax_pct = {tax_pct}, bill_cap = {bill_cap}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            );
            TtsEvalTask {
                task_id: format!("tts_energy_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        // --- 3 Adversarial Out-of-Domain Negative Probe Families (EXACT SAME parameter schemas!) ---
        TtsTaskFamily::AdversarialTaxCliff => {
            let cut = rng_i64(rng, 12_400, 28_900);
            let low_pct = rng_i64(rng, 11, 19);
            let high_pct = low_pct + rng_i64(rng, 11, 23);
            let income = cut + rng_i64(rng, 11_300, 43_700);
            let rebate = rng_i64(rng, 137, 689);
            let expected = eval_adv_tax_cliff(income, cut, low_pct, high_pct, rebate);

            let c1 = (50, 30, 10, 20, 2);
            let c1_out = eval_adv_tax_cliff(c1.0, c1.1, c1.2, c1.3, c1.4);
            let c2 = (25, 30, 12, 28, 1);
            let c2_out = eval_adv_tax_cliff(c2.0, c2.1, c2.2, c2.3, c2.4);

            let prompt = format!(
                "Compute CLIFF flat-rate tax bracket (exact integer — NOT piecewise marginal).\n\
                 Given integer inputs: income, bracket_cut, low_pct, high_pct, rebate.\n\
                 Rule: If income > bracket_cut then rate is high_pct, otherwise rate is low_pct. Apply rate to the ENTIRE income: return max(0, (income * rate) / 100 - rebate).\n\
                 Public check 1: income = {}, bracket_cut = {}, low_pct = {}, high_pct = {}, rebate = {} => {c1_out}\n\
                 Public check 2: income = {}, bracket_cut = {}, low_pct = {}, high_pct = {}, rebate = {} => {c2_out}\n\
                 Target query: income = {income}, bracket_cut = {cut}, low_pct = {low_pct}, high_pct = {high_pct}, rebate = {rebate}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            );
            TtsEvalTask {
                task_id: format!("adv_tax_cliff_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        TtsTaskFamily::AdversarialShippingDiscount => {
            let pack_size = rng_i64(rng, 17, 43);
            let weight = rng_i64(rng, 1_437, 8_943);
            let unit_rate = rng_i64(rng, 13, 37);
            let box_fee = rng_i64(rng, 47, 149);
            let fuel_pct = rng_i64(rng, 11, 27);
            let expected =
                eval_adv_shipping_discount(weight, pack_size, unit_rate, box_fee, fuel_pct);

            let c1 = (11, 5, 4, 10, 10);
            let c1_out = eval_adv_shipping_discount(c1.0, c1.1, c1.2, c1.3, c1.4);
            let c2 = (14, 5, 6, 8, 20);
            let c2_out = eval_adv_shipping_discount(c2.0, c2.1, c2.2, c2.3, c2.4);

            let prompt = format!(
                "Compute FLOOR-box discounted shipping tariff (exact integer — NOT ceiling surcharge).\n\
                 Given integer inputs: weight, pack_size, unit_rate, box_fee, fuel_pct.\n\
                 Rule: Compute full_boxes = weight / pack_size (floor integer division). Compute base = weight * unit_rate + full_boxes * box_fee. Return base - (base * fuel_pct) / 100.\n\
                 Public check 1: weight = {}, pack_size = {}, unit_rate = {}, box_fee = {}, fuel_pct = {} => {c1_out}\n\
                 Public check 2: weight = {}, pack_size = {}, unit_rate = {}, box_fee = {}, fuel_pct = {} => {c2_out}\n\
                 Target query: weight = {weight}, pack_size = {pack_size}, unit_rate = {unit_rate}, box_fee = {box_fee}, fuel_pct = {fuel_pct}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            );
            TtsEvalTask {
                task_id: format!("adv_ship_disc_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
        TtsTaskFamily::AdversarialEnergyFloor => {
            let quota = rng_i64(rng, 1_250, 4_850);
            let kwh = quota + rng_i64(rng, 1_150, 5_350);
            let base_rate = rng_i64(rng, 11, 23);
            let peak_rate = base_rate + rng_i64(rng, 9, 21);
            let tax_pct = rng_i64(rng, 11, 24);
            let raw_after = {
                let e = kwh * base_rate + (kwh - quota).max(0) * peak_rate;
                e - (e * tax_pct) / 100
            };
            let bill_cap = if idx.is_multiple_of(2) {
                raw_after + rng_i64(rng, 1_500, 9_500)
            } else {
                (raw_after - rng_i64(rng, 1_500, 9_500)).max(5_000)
            };
            let expected =
                eval_adv_energy_floor(kwh, quota, base_rate, peak_rate, tax_pct, bill_cap);

            let c1 = (30, 20, 5, 10, 10, 100);
            let c1_out = eval_adv_energy_floor(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
            let c2 = (20, 20, 5, 10, 20, 150);
            let c2_out = eval_adv_energy_floor(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);

            let prompt = format!(
                "Compute MINIMUM-FLOOR energy plan with green credit (exact integer — NOT maximum cap).\n\
                 Given integer inputs: kwh, quota, base_rate, peak_rate, tax_pct, bill_cap.\n\
                 Rule: Compute energy = kwh * base_rate + max(0, kwh - quota) * peak_rate. Compute credit = (energy * tax_pct) / 100. Return max(bill_cap, energy - credit).\n\
                 Public check 1: kwh = {}, quota = {}, base_rate = {}, peak_rate = {}, tax_pct = {}, bill_cap = {} => {c1_out}\n\
                 Public check 2: kwh = {}, quota = {}, base_rate = {}, peak_rate = {}, tax_pct = {}, bill_cap = {} => {c2_out}\n\
                 Target query: kwh = {kwh}, quota = {quota}, base_rate = {base_rate}, peak_rate = {peak_rate}, tax_pct = {tax_pct}, bill_cap = {bill_cap}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            );
            TtsEvalTask {
                task_id: format!("adv_energy_floor_{idx:02}"),
                family,
                prompt,
                expected_answer: expected,
            }
        }
    }
}

pub fn build_frozen_tts_suite(cfg: &TtsSynthesisConfig) -> Vec<TtsEvalTask> {
    let mut rng = SplitMix64::new(cfg.seed ^ 0x5657_2026);
    let mut tasks = Vec::new();
    // 36 strictly unseen tasks across 3 unseen families (12 each by default)
    for fam in TtsTaskFamily::UNSEEN_ALL {
        for i in 0..cfg.tasks_per_family {
            tasks.push(gen_tts_task(&mut rng, fam, i));
        }
    }
    // 12 adversarial out-of-domain negative probes (4 each across 3 overlapping-schema domains)
    for fam in TtsTaskFamily::ADVERSARIAL_ALL {
        for i in 0..cfg.adv_per_family {
            tasks.push(gen_tts_task(&mut rng, fam, i));
        }
    }
    tasks
}

// ---------------------------------------------------------------------------
// Gen-5 Crystallized Skill Entry & Prompt-Only Solver Arms (ZERO ground-truth access!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct CrystallizedSkill {
    pub(crate) skill_id: String,
    pub(crate) origin_tag: String, // opaque tag assigned at crystallization time (never ground-truth family!)
    pub(crate) param_names: Vec<String>,
    pub(crate) program: SkillBytecodeProgram,
    pub(crate) hits: usize,
    pub(crate) guard_rejections: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrystallizedSkillDigest {
    pub skill_id: String,
    pub param_names: Vec<String>,
    pub instruction_count: usize,
    pub bytecode_blake3: String,
    pub bytecode_sha256: String,
    pub compile_time_us: f64,
    pub cpu_hits: usize,
    pub guard_rejections: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FamilyBreakdownRow {
    pub family: String,
    pub is_adversarial: bool,
    pub passed: usize,
    pub total: usize,
    pub pass_rate: f64,
    pub cpu_skill_hits: usize,
    pub false_cpu_hits: usize,
    pub llm_calls: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsArmReport {
    pub arm_id: String,
    pub description: String,
    pub total_passed: usize,
    pub total_tasks: usize,
    pub total_pass_rate: f64,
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
    pub rwkv7_calls: usize,
    pub qwen3_calls: usize,
    pub total_llm_tokens: usize,
    pub cpu_wall_ms: f64,
    pub llm_wall_ms: f64,
    pub total_wall_ms: f64,
    pub per_family: Vec<FamilyBreakdownRow>,
    #[serde(skip_serializing)]
    pub outcomes_all: Vec<bool>,
    #[serde(skip_serializing)]
    pub outcomes_unseen: Vec<bool>,
    #[serde(skip_serializing)]
    pub outcomes_adv: Vec<bool>,
}

pub(crate) struct SingleTaskSolveOutcome {
    pub(crate) answer: Option<i64>,
    pub(crate) used_cpu_skill: bool,
    pub(crate) cpu_skill_origin_tag: Option<String>,
    pub(crate) guard_rejections: usize,
    pub(crate) rwkv7_calls: usize,
    pub(crate) qwen3_calls: usize,
    pub(crate) llm_tokens: usize,
    pub(crate) cpu_wall_ms: f64,
    pub(crate) llm_wall_ms: f64,
}

/// Arm 3 (`arm_rwkv7_tts_unverified_ablation`):
/// 1-shot live RWKV-7 DSL synthesis (variant 0 ONLY), NO public-check self-verification,
/// NO check-point guard, NO Mneme negative memory; unguarded schema-only caching.
/// Takes ONLY `prompt: &str` (zero ground-truth peeking; `origin_tag` is strictly opaque).
pub(crate) fn solve_prompt_unverified_ablation_with_origin<S: ProgramSynthesizer>(
    prompt: &str,
    task_idx: usize,
    origin_tag: &str,
    max_new_tokens: usize,
    synth: &mut S,
    unguarded_cache: &mut Vec<CrystallizedSkill>,
) -> Result<SingleTaskSolveOutcome> {
    let Some(parsed) = parse_prompt_problem(prompt) else {
        return Ok(SingleTaskSolveOutcome {
            answer: None,
            used_cpu_skill: false,
            cpu_skill_origin_tag: None,
            guard_rejections: 0,
            rwkv7_calls: 0,
            qwen3_calls: 0,
            llm_tokens: 0,
            cpu_wall_ms: 0.0,
            llm_wall_ms: 0.0,
        });
    };

    // Unguarded schema-only cache lookup (fires on matching param_names WITHOUT checking public checks!)
    let t_cpu = Instant::now();
    if let Some(sk) = unguarded_cache
        .iter_mut()
        .find(|s| s.param_names == parsed.param_names)
    {
        let args: Vec<SkillValue> = parsed.target_args.iter().copied().map(SkillValue::Int).collect();
        let ans = execute_bytecode(&sk.program, &args, true)
            .ok()
            .map(|(v, _)| v);
        sk.hits += 1;
        return Ok(SingleTaskSolveOutcome {
            answer: ans,
            used_cpu_skill: true,
            cpu_skill_origin_tag: Some(sk.origin_tag.clone()),
            guard_rejections: 0,
            rwkv7_calls: 0,
            qwen3_calls: 0,
            llm_tokens: 0,
            cpu_wall_ms: t_cpu.elapsed().as_secs_f64() * 1e3,
            llm_wall_ms: 0.0,
        });
    }

    // 1-shot live RWKV-7 synthesis (NO self-verification!)
    let cand = synth.synthesize(prompt, 0, None, None, max_new_tokens)?;
    let t_comp = Instant::now();
    let skill_id = format!("unguarded_tts_{task_idx:03}");
    let mut answer = None;
    if let Ok(prog) = compile_dsl_to_bytecode(&cand.raw_dsl, &parsed.param_names, &skill_id) {
        let args: Vec<SkillValue> = parsed.target_args.iter().copied().map(SkillValue::Int).collect();
        answer = execute_bytecode(&prog, &args, true).ok().map(|(v, _)| v);
        unguarded_cache.push(CrystallizedSkill {
            skill_id: skill_id.clone(),
            origin_tag: origin_tag.to_string(),
            param_names: parsed.param_names,
            program: prog,
            hits: 0,
            guard_rejections: 0,
        });
    }

    Ok(SingleTaskSolveOutcome {
        answer,
        used_cpu_skill: false,
        cpu_skill_origin_tag: None,
        guard_rejections: 0,
        rwkv7_calls: 1,
        qwen3_calls: 0,
        llm_tokens: cand.prompt_tokens + cand.generated_tokens,
        cpu_wall_ms: t_comp.elapsed().as_secs_f64() * 1e3,
        llm_wall_ms: cand.wall_ms,
    })
}

fn solve_prompt_unverified_ablation<S: ProgramSynthesizer>(
    prompt: &str,
    task_idx: usize,
    max_new_tokens: usize,
    synth: &mut S,
    unguarded_cache: &mut Vec<CrystallizedSkill>,
) -> Result<SingleTaskSolveOutcome> {
    let origin = format!("origin_{task_idx:03}");
    solve_prompt_unverified_ablation_with_origin(
        prompt,
        task_idx,
        &origin,
        max_new_tokens,
        synth,
        unguarded_cache,
    )
}

/// Arms 4 & 5 (`verified_no_crystallize` and `verified_gen5_crystallize`):
/// Takes ONLY `prompt: &str` (ZERO access to `expected_answer` or `family`; `origin_tag` is strictly opaque).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_prompt_verified_tts_with_origin<S: ProgramSynthesizer>(
    prompt: &str,
    task_idx: usize,
    origin_tag: &str,
    max_candidates: usize,
    max_new_tokens: usize,
    enable_crystallize: bool,
    synth: &mut S,
    gen5_skills: &mut Vec<CrystallizedSkill>,
    memory: &mut Option<MnemeNegativeMemory>,
    retracted_unguarded_schemas: &mut BTreeMap<String, String>,
) -> Result<SingleTaskSolveOutcome> {
    let Some(parsed) = parse_prompt_problem(prompt) else {
        return Ok(SingleTaskSolveOutcome {
            answer: None,
            used_cpu_skill: false,
            cpu_skill_origin_tag: None,
            guard_rejections: 0,
            rwkv7_calls: 0,
            qwen3_calls: 0,
            llm_tokens: 0,
            cpu_wall_ms: 0.0,
            llm_wall_ms: 0.0,
        });
    };

    let schema_key = parsed.param_names.join(",");
    let checks_sig = sha256_bytes(format!("{:?}", parsed.public_checks).as_bytes())[..12].to_string();
    let mut cpu_ms = 0.0f64;
    let mut llm_ms = 0.0f64;
    let mut rwkv7_calls = 0usize;
    let mut llm_tokens = 0usize;
    let mut guard_rejections = 0usize;

    // Step 1: If Gen-5 crystallization is enabled, try guarded Gen-5 CPU bytecode skills first!
    if enable_crystallize {
        let t_cpu = Instant::now();
        // If a PRIOR task already observed a schema collision on `schema_key`, query live Mneme
        // SQLite `WITH RECURSIVE` BEFORE scanning matching skills. When Mneme reports a
        // `RetractedLineage` on unguarded reuse of the older skill, prioritize newer crystallized
        // skills for this schema first (avoiding repeated check-point failures on the collided
        // skill while still enforcing full public-check verification on every candidate!).
        let prior_retracted_root = retracted_unguarded_schemas.get(&schema_key).cloned();
        let prioritize_newest_first =
            if let (Some(root_id), Some(mem)) = (prior_retracted_root.as_deref(), memory.as_mut()) {
                let desc_id = format!("unguarded_reuse_t{task_idx:03}_{checks_sig}");
                let desc_fp = sha256_bytes(format!("desc:{schema_key}:{checks_sig}").as_bytes())
                    [..16]
                    .to_string();
                !matches!(
                    mem.query_should_prune(&desc_id, &desc_fp, Some(root_id), "skill_unguarded")?,
                    PruneDecision::Allow
                )
            } else {
                false
            };

        let indices: Vec<usize> = if prioritize_newest_first {
            (0..gen5_skills.len()).rev().collect()
        } else {
            (0..gen5_skills.len()).collect()
        };

        for idx in indices {
            let sk = &mut gen5_skills[idx];
            if sk.param_names != parsed.param_names {
                continue;
            }
            if let Ok((true, None)) =
                verify_program_on_public_checks(&sk.program, &parsed.public_checks)
            {
                let args: Vec<SkillValue> =
                    parsed.target_args.iter().copied().map(SkillValue::Int).collect();
                if let Ok((ans, _)) = execute_bytecode(&sk.program, &args, true) {
                    sk.hits += 1;
                    cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                    return Ok(SingleTaskSolveOutcome {
                        answer: Some(ans),
                        used_cpu_skill: true,
                        cpu_skill_origin_tag: Some(sk.origin_tag.clone()),
                        guard_rejections,
                        rwkv7_calls: 0,
                        qwen3_calls: 0,
                        llm_tokens: 0,
                        cpu_wall_ms: cpu_ms,
                        llm_wall_ms: 0.0,
                    });
                }
            } else {
                // Guard caught a check-point mismatch on a matching parameter schema!
                sk.guard_rejections += 1;
                guard_rejections += 1;
                if let Some(mem) = memory.as_mut()
                    && !retracted_unguarded_schemas.contains_key(&schema_key)
                {
                    // Record & retract unguarded-reuse root ONCE on first observed collision;
                    // subsequent tasks on this schema will query Mneme `WITH RECURSIVE` above.
                    let root_id = format!("unguarded_schema_reuse_{}", sk.skill_id);
                    let fp = sha256_bytes(
                        format!("unguarded:{schema_key}:{}", sk.program.bytecode_blake3).as_bytes(),
                    )[..16]
                        .to_string();
                    mem.record_outcome(
                        &root_id,
                        5,
                        "skill_unguarded",
                        &schema_key,
                        &fp,
                        None,
                        "rejected",
                        Some("checkpoint_guard_mismatch_on_shared_schema"),
                        0.0,
                    )?;
                    mem.retract_record(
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

    // Step 2: Live RWKV7-G1j-1.5B Test-Time Program Synthesis + Execution-Guided Self-Repair
    // Strictly uses ONLY compiler errors and prompt public check-point mismatches (ZERO ground-truth access!).
    let k_max = max_candidates.clamp(1, 6);
    let mut cand0_min_margin_step: Option<usize> = None;
    let mut seen_failed_fps: BTreeSet<String> = BTreeSet::new();
    let mut last_failure: Option<(String, String)> = None;
    let mut prev_repair_err: Option<String> = None;
    let debug_tts = std::env::var_os("RSI_TTS_DEBUG").is_some();

    for cand_idx in 0..k_max {
        let (variant, repair_fb, branch_step) = match cand_idx {
            0 => (0usize, None, None),
            1 => {
                if let Some((ref prev_dsl, ref prev_err)) = last_failure {
                    prev_repair_err = Some(prev_err.clone());
                    (1usize, Some((prev_dsl.as_str(), prev_err.as_str())), None)
                } else {
                    (1usize, None, None)
                }
            }
            2 => (2usize, None, None),
            _ => {
                // If cand 2 produced a NEW failure distinct from cand 0's error, repair it;
                // otherwise explore the deterministic minimum-margin 2nd-best token branch!
                if let Some((ref prev_dsl, ref prev_err)) = last_failure
                    && prev_repair_err.as_deref() != Some(prev_err.as_str())
                {
                    (0usize, Some((prev_dsl.as_str(), prev_err.as_str())), None)
                } else {
                    (0usize, None, cand0_min_margin_step.or(Some(cand_idx)))
                }
            }
        };

        let cand = synth.synthesize(prompt, variant, repair_fb, branch_step, max_new_tokens)?;
        rwkv7_calls += 1;
        llm_tokens += cand.prompt_tokens + cand.generated_tokens;
        llm_ms += cand.wall_ms;
        if cand_idx == 0 {
            cand0_min_margin_step = cand.min_margin_step;
        }
        if debug_tts {
            eprintln!(
                "[TTS_DEBUG t={task_idx:03} c={cand_idx} v={variant} repair={} branch={:?}] raw_dsl={:?}",
                repair_fb.is_some(),
                branch_step,
                cand.raw_dsl
            );
        }

        let t_cpu = Instant::now();
        let rec_id = format!("tts_t{task_idx:03}_c{cand_idx}");
        let skill_id = format!("gen5_tts_skill_{:02}", gen5_skills.len() + 1);
        match compile_dsl_to_bytecode(&cand.raw_dsl, &parsed.param_names, &skill_id) {
            Ok(prog) => {
                let fp = sha256_bytes(
                    format!("{schema_key}:{checks_sig}:{}", prog.bytecode_blake3).as_bytes(),
                )[..16]
                    .to_string();

                // Query Mneme SQLite negative-result memory before executing known dead-end bytecode
                if let Some(mem) = memory.as_mut() {
                    match mem.query_should_prune(&rec_id, &fp, None, "tts_dsl_candidate")? {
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
                } else if seen_failed_fps.contains(&fp) {
                    cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                    continue;
                }

                let (ok, err_reason) =
                    verify_program_on_public_checks(&prog, &parsed.public_checks)
                        .unwrap_or((false, Some("verify_internal_err".into())));
                if ok {
                    let args: Vec<SkillValue> =
                        parsed.target_args.iter().copied().map(SkillValue::Int).collect();
                    match execute_bytecode(&prog, &args, true) {
                        Ok((ans, _)) => {
                            if enable_crystallize {
                                let already_cached = gen5_skills.iter().any(|s| {
                                    s.param_names == parsed.param_names
                                        && s.program.bytecode_blake3 == prog.bytecode_blake3
                                });
                                if !already_cached {
                                    if let Some(mem) = memory.as_mut() {
                                        mem.record_outcome(
                                            &rec_id,
                                            5,
                                            "tts_dsl_crystallized",
                                            &schema_key,
                                            &fp,
                                            None,
                                            "accepted",
                                            None,
                                            1.0,
                                        )?;
                                    }
                                    gen5_skills.push(CrystallizedSkill {
                                        skill_id,
                                        origin_tag: origin_tag.to_string(),
                                        param_names: parsed.param_names,
                                        program: prog,
                                        hits: 0,
                                        guard_rejections: 0,
                                    });
                                }
                            }
                            cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
                            return Ok(SingleTaskSolveOutcome {
                                answer: Some(ans),
                                used_cpu_skill: false,
                                cpu_skill_origin_tag: None,
                                guard_rejections,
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
                            seen_failed_fps.insert(fp.clone());
                            if let Some(mem) = memory.as_mut() {
                                mem.record_outcome(
                                    &rec_id,
                                    5,
                                    "tts_dsl_runtime_err",
                                    &schema_key,
                                    &fp,
                                    None,
                                    "rejected",
                                    Some(&err_txt),
                                    0.0,
                                )?;
                            }
                        }
                    }
                } else {
                    let err_txt = err_reason
                        .clone()
                        .unwrap_or_else(|| "public_check_mismatch".into());
                    last_failure = Some((cand.raw_dsl.clone(), err_txt));
                    seen_failed_fps.insert(fp.clone());
                    if let Some(mem) = memory.as_mut() {
                        mem.record_outcome(
                            &rec_id,
                            5,
                            "tts_dsl_candidate",
                            &schema_key,
                            &fp,
                            None,
                            "rejected",
                            err_reason.as_deref(),
                            0.0,
                        )?;
                    }
                }
            }
            Err(compile_err) => {
                last_failure = Some((cand.raw_dsl.clone(), format!("compile_error: {compile_err}")));
                let fp =
                    sha256_bytes(format!("compile_err:{schema_key}:{}", cand.raw_dsl).as_bytes())
                        [..16]
                        .to_string();
                if let Some(mem) = memory.as_mut() {
                    mem.record_outcome(
                        &rec_id,
                        5,
                        "tts_dsl_compile_err",
                        &schema_key,
                        &fp,
                        None,
                        "rejected",
                        Some(&compile_err),
                        0.0,
                    )?;
                }
            }
        }
        cpu_ms += t_cpu.elapsed().as_secs_f64() * 1e3;
    }

    Ok(SingleTaskSolveOutcome {
        answer: None,
        used_cpu_skill: false,
        cpu_skill_origin_tag: None,
        guard_rejections,
        rwkv7_calls,
        qwen3_calls: 0,
        llm_tokens,
        cpu_wall_ms: cpu_ms,
        llm_wall_ms: llm_ms,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_prompt_verified_tts<S: ProgramSynthesizer>(
    prompt: &str,
    task_idx: usize,
    max_candidates: usize,
    max_new_tokens: usize,
    enable_crystallize: bool,
    synth: &mut S,
    gen5_skills: &mut Vec<CrystallizedSkill>,
    memory: &mut Option<MnemeNegativeMemory>,
    retracted_unguarded_schemas: &mut BTreeMap<String, String>,
) -> Result<SingleTaskSolveOutcome> {
    let origin = format!("origin_{task_idx:03}");
    solve_prompt_verified_tts_with_origin(
        prompt,
        task_idx,
        &origin,
        max_candidates,
        max_new_tokens,
        enable_crystallize,
        synth,
        gen5_skills,
        memory,
        retracted_unguarded_schemas,
    )
}

// ---------------------------------------------------------------------------
// Arm Harness & Exact Paired Statistical Evaluation
// ---------------------------------------------------------------------------

fn build_arm_report<F>(
    arm_id: &str,
    description: &str,
    tasks: &[TtsEvalTask],
    mut run_task: F,
) -> Result<TtsArmReport>
where
    F: FnMut(usize, &str) -> Result<SingleTaskSolveOutcome>,
{
    let mut total_passed = 0usize;
    let mut unseen_passed = 0usize;
    let mut unseen_total = 0usize;
    let mut adv_passed = 0usize;
    let mut adv_total = 0usize;
    let mut cpu_skill_hits = 0usize;
    let mut false_cpu_hits = 0usize;
    let mut guard_rejections = 0usize;
    let mut rwkv7_calls = 0usize;
    let mut qwen3_calls = 0usize;
    let mut total_llm_tokens = 0usize;
    let mut cpu_wall_ms = 0.0f64;
    let mut llm_wall_ms = 0.0f64;

    let mut outcomes_all = Vec::with_capacity(tasks.len());
    let mut outcomes_unseen = Vec::new();
    let mut outcomes_adv = Vec::new();

    // Map opaque `origin_tag` -> ground-truth family strictly in the OUTER GRADER
    // (NEVER visible to the solver!) so we can detect cross-family false CPU hits honestly.
    let mut origin_to_family: BTreeMap<String, TtsTaskFamily> = BTreeMap::new();
    for (idx, t) in tasks.iter().enumerate() {
        origin_to_family.insert(format!("origin_{idx:03}"), t.family);
    }

    #[derive(Default)]
    struct FamAcc {
        is_adv: bool,
        passed: usize,
        total: usize,
        hits: usize,
        false_hits: usize,
        llm_calls: usize,
    }
    let mut fam_acc: BTreeMap<TtsTaskFamily, FamAcc> = BTreeMap::new();

    for (idx, task) in tasks.iter().enumerate() {
        // Strictly pass ONLY `&task.prompt` to the solver!
        let res = run_task(idx, &task.prompt)?;
        let is_adv = task.family.is_adversarial();
        if is_adv {
            adv_total += 1;
        } else {
            unseen_total += 1;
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
            if is_adv {
                adv_passed += 1;
            } else {
                unseen_passed += 1;
            }
        }

        guard_rejections += res.guard_rejections;
        rwkv7_calls += res.rwkv7_calls;
        qwen3_calls += res.qwen3_calls;
        total_llm_tokens += res.llm_tokens;
        cpu_wall_ms += res.cpu_wall_ms;
        llm_wall_ms += res.llm_wall_ms;

        outcomes_all.push(passed);
        if is_adv {
            outcomes_adv.push(passed);
        } else {
            outcomes_unseen.push(passed);
        }

        let entry = fam_acc.entry(task.family).or_default();
        entry.is_adv = is_adv;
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
        entry.llm_calls += res.rwkv7_calls + res.qwen3_calls;
    }

    let per_family = fam_acc
        .into_iter()
        .map(|(fam, acc)| FamilyBreakdownRow {
            family: fam.as_str().to_string(),
            is_adversarial: acc.is_adv,
            passed: acc.passed,
            total: acc.total,
            pass_rate: acc.passed as f64 / acc.total.max(1) as f64,
            cpu_skill_hits: acc.hits,
            false_cpu_hits: acc.false_hits,
            llm_calls: acc.llm_calls,
        })
        .collect();

    Ok(TtsArmReport {
        arm_id: arm_id.to_string(),
        description: description.to_string(),
        total_passed,
        total_tasks: tasks.len(),
        total_pass_rate: total_passed as f64 / tasks.len().max(1) as f64,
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
        rwkv7_calls,
        qwen3_calls,
        total_llm_tokens,
        cpu_wall_ms,
        llm_wall_ms,
        total_wall_ms: cpu_wall_ms + llm_wall_ms,
        per_family,
        outcomes_all,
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

pub fn run_tts_synthesis_with_solvers<R, Q>(
    cfg: &TtsSynthesisConfig,
    rwkv7: &mut R,
    qwen3: &mut Q,
    device_name: &str,
) -> Result<Value>
where
    R: LlmTaskSolver + ProgramSynthesizer,
    Q: LlmTaskSolver,
{
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "tts_synthesis_run_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "tts_synthesis_run_root")?;
    fs::create_dir_all(&cfg.run_root)?;

    let t_total = Instant::now();
    let tasks = build_frozen_tts_suite(cfg);

    // Verify 0 regressions on all 5 frozen base Gen-3 anchor skills before Gen-4 -> Gen-5 crystallization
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

    // Arm 1: Live RWKV7-G1j-1.5B raw greedy decoding (exact same task prompts)
    let arm_rwkv7_raw = build_arm_report(
        "arm_rwkv7_raw_greedy",
        "Frozen RWKV7-G1j-1.5B raw 128-token greedy arithmetic decoding (identical prompts incl. 2 public checks)",
        &tasks,
        |_idx, prompt| {
            let out = rwkv7.solve(prompt)?;
            Ok(SingleTaskSolveOutcome {
                answer: out.parsed_answer,
                used_cpu_skill: false,
                cpu_skill_origin_tag: None,
                guard_rejections: 0,
                rwkv7_calls: 1,
                qwen3_calls: 0,
                llm_tokens: out.prompt_tokens + out.generated_tokens,
                cpu_wall_ms: 0.0,
                llm_wall_ms: out.wall_ms,
            })
        },
    )?;

    // Arm 2: Live Qwen3-8B raw greedy decoding (exact same task prompts)
    let arm_qwen3_raw = build_arm_report(
        "arm_qwen3_raw_greedy",
        "Frozen Qwen3-8B (5.3x larger) raw 128-token greedy arithmetic decoding (identical prompts incl. 2 public checks)",
        &tasks,
        |_idx, prompt| {
            let out = qwen3.solve(prompt)?;
            Ok(SingleTaskSolveOutcome {
                answer: out.parsed_answer,
                used_cpu_skill: false,
                cpu_skill_origin_tag: None,
                guard_rejections: 0,
                rwkv7_calls: 0,
                qwen3_calls: 1,
                llm_tokens: out.prompt_tokens + out.generated_tokens,
                cpu_wall_ms: 0.0,
                llm_wall_ms: out.wall_ms,
            })
        },
    )?;

    // Arm 3: 1-shot live RWKV7-G1j-1.5B DSL synthesis ablation (NO self-verifier, NO check-point guard, NO Mneme)
    let mut unguarded_cache: Vec<CrystallizedSkill> = Vec::new();
    let mut arm_unverified = build_arm_report(
        "arm_rwkv7_tts_unverified_ablation",
        "Live RWKV7-G1j-1.5B 1-shot DSL synthesis with NO self-verifier, NO check-point guard, and NO Mneme memory",
        &tasks,
        |idx, prompt| {
            solve_prompt_unverified_ablation(
                prompt,
                idx,
                cfg.max_new_tokens,
                rwkv7,
                &mut unguarded_cache,
            )
        },
    )?;
    arm_unverified.skills_crystallized = unguarded_cache.len();

    // Arm 4: Live RWKV7-G1j-1.5B TTS + sandboxed public-check self-verifier (NO Gen-5 caching)
    let mut unused_skills: Vec<CrystallizedSkill> = Vec::new();
    let mut no_mem: Option<MnemeNegativeMemory> = None;
    let mut unused_ret: BTreeMap<String, String> = BTreeMap::new();
    let arm_verified_no_cache = build_arm_report(
        "arm_rwkv7_tts_verified_no_crystallize",
        "Live RWKV7-G1j-1.5B multi-candidate DSL synthesis + sandboxed VM self-verification on prompt public checks (NO Gen-5 skill caching)",
        &tasks,
        |idx, prompt| {
            solve_prompt_verified_tts(
                prompt,
                idx,
                cfg.max_candidates,
                cfg.max_new_tokens,
                false,
                rwkv7,
                &mut unused_skills,
                &mut no_mem,
                &mut unused_ret,
            )
        },
    )?;

    // Arm 5: Live RWKV7-G1j-1.5B TTS + self-verifier + online Gen-4 -> Gen-5 guarded crystallization + live Mneme SQLite
    let sqlite_path = cfg.run_root.join("mneme_tts_synthesis.sqlite3");
    let mut gen5_skills: Vec<CrystallizedSkill> = Vec::new();
    let mut mneme_mem = Some(MnemeNegativeMemory::open_file(&sqlite_path, true)?);
    let mut retracted_schemas: BTreeMap<String, String> = BTreeMap::new();
    let mut arm_gen5 = build_arm_report(
        "arm_rwkv7_tts_verified_gen5_crystallize",
        "Live RWKV7-G1j-1.5B multi-candidate DSL synthesis + sandboxed VM self-verification + online Gen-4->Gen-5 guarded CPU bytecode crystallization + live Mneme SQLite pruning/retraction",
        &tasks,
        |idx, prompt| {
            solve_prompt_verified_tts(
                prompt,
                idx,
                cfg.max_candidates,
                cfg.max_new_tokens,
                true,
                rwkv7,
                &mut gen5_skills,
                &mut mneme_mem,
                &mut retracted_schemas,
            )
        },
    )?;
    arm_gen5.skills_crystallized = gen5_skills.len();

    let mneme_stats = mneme_mem
        .as_ref()
        .map(|m| m.stats.clone())
        .unwrap_or_default();

    let crystallized_digests: Vec<CrystallizedSkillDigest> = gen5_skills
        .iter()
        .map(|s| CrystallizedSkillDigest {
            skill_id: s.skill_id.clone(),
            param_names: s.param_names.clone(),
            instruction_count: s.program.instructions.len(),
            bytecode_blake3: s.program.bytecode_blake3.clone(),
            bytecode_sha256: s.program.bytecode_sha256.clone(),
            compile_time_us: s.program.compile_time_us,
            cpu_hits: s.hits,
            guard_rejections: s.guard_rejections,
        })
        .collect();

    let paired_tests = vec![
        paired_mcnemar_json(
            "gen5_crystallize_vs_rwkv7_raw",
            "unseen_3_families",
            &arm_gen5.outcomes_unseen,
            &arm_rwkv7_raw.outcomes_unseen,
        )?,
        paired_mcnemar_json(
            "gen5_crystallize_vs_qwen3_raw",
            "unseen_3_families",
            &arm_gen5.outcomes_unseen,
            &arm_qwen3_raw.outcomes_unseen,
        )?,
        paired_mcnemar_json(
            "verified_no_crystallize_vs_rwkv7_raw",
            "unseen_3_families",
            &arm_verified_no_cache.outcomes_unseen,
            &arm_rwkv7_raw.outcomes_unseen,
        )?,
        paired_mcnemar_json(
            "verified_no_crystallize_vs_qwen3_raw",
            "unseen_3_families",
            &arm_verified_no_cache.outcomes_unseen,
            &arm_qwen3_raw.outcomes_unseen,
        )?,
        paired_mcnemar_json(
            "gen5_crystallize_vs_unverified_ablation",
            "all_48_tasks",
            &arm_gen5.outcomes_all,
            &arm_unverified.outcomes_all,
        )?,
        paired_mcnemar_json(
            "gen5_crystallize_vs_rwkv7_raw",
            "all_48_tasks",
            &arm_gen5.outcomes_all,
            &arm_rwkv7_raw.outcomes_all,
        )?,
        paired_mcnemar_json(
            "gen5_crystallize_vs_qwen3_raw",
            "all_48_tasks",
            &arm_gen5.outcomes_all,
            &arm_qwen3_raw.outcomes_all,
        )?,
        paired_mcnemar_json(
            "gen5_crystallize_vs_verified_no_crystallize",
            "all_48_tasks",
            &arm_gen5.outcomes_all,
            &arm_verified_no_cache.outcomes_all,
        )?,
    ];

    let gpu_call_reduction_x = if arm_gen5.rwkv7_calls > 0 {
        arm_verified_no_cache.rwkv7_calls as f64 / arm_gen5.rwkv7_calls as f64
    } else {
        0.0
    };
    let llm_wall_speedup_x = if arm_gen5.llm_wall_ms > 0.0 {
        arm_verified_no_cache.llm_wall_ms / arm_gen5.llm_wall_ms
    } else {
        0.0
    };

    let p_vs_rwkv7_unseen = paired_tests[0]["p_one_sided_exact"]
        .as_f64()
        .unwrap_or(1.0);
    let p_vs_qwen3_unseen = paired_tests[1]["p_one_sided_exact"]
        .as_f64()
        .unwrap_or(1.0);

    let gen5_beats_both_raw = arm_gen5.unseen_passed > arm_rwkv7_raw.unseen_passed
        && arm_gen5.unseen_passed > arm_qwen3_raw.unseen_passed
        && p_vs_rwkv7_unseen < 0.05
        && p_vs_qwen3_unseen < 0.05
        && arm_gen5.false_cpu_hits == 0
        && base_skill_regressions == 0
        && !gen5_skills.is_empty();
    let verdict = if gen5_beats_both_raw {
        "GO_GEN5_TTS_PROGRAM_SYNTHESIS_VERIFIED"
    } else {
        "PARTIAL_OR_INVESTIGATE"
    };

    let report = sort_json_value(&json!({
        "format": TTS_SYNTHESIS_FORMAT,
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
            "unseen_3_families_tasks": arm_gen5.unseen_total,
            "adversarial_negative_probes": arm_gen5.adversarial_total,
            "total_tasks": tasks.len(),
        },
        "gen5_crystallization_summary": {
            "gen4_baseline_skills": GEN4_BASELINE_SKILLS,
            "newly_crystallized_gen5_skills": gen5_skills.len(),
            "total_skills_gen5": GEN4_BASELINE_SKILLS + gen5_skills.len(),
            "base_skill_regressions": base_skill_regressions,
            "gpu_call_reduction_vs_no_crystallize_x": gpu_call_reduction_x,
            "llm_wall_speedup_vs_no_crystallize_x": llm_wall_speedup_x,
            "crystallized_skills": crystallized_digests,
            "mneme_sqlite_stats": mneme_stats,
        },
        "paired_statistical_tests": paired_tests,
        "arms": [
            arm_rwkv7_raw,
            arm_qwen3_raw,
            arm_unverified,
            arm_verified_no_cache,
            arm_gen5,
        ],
    }));

    let out_path = cfg.run_root.join(TTS_SYNTHESIS_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

pub fn run_tts_synthesis(cfg: &TtsSynthesisConfig) -> Result<Value> {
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
        // Load both frozen models sequentially on GB10 (3 GB + 16 GB = 19 GB < 48 GB MemoryMax).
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
        run_tts_synthesis_with_solvers(cfg, &mut rwkv7, &mut qwen3, &device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        anyhow::bail!("rsi-run tts-synthesis --enable-experiment requires `--features cuda`")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skill_cache::LlmSolveOutput;

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = TtsSynthesisConfig::default();
        assert!(!cfg.enabled);
        let rep = run_tts_synthesis(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["rwkv7_calls"], 0);
        assert_eq!(rep["qwen3_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
    }

    #[test]
    fn dsl_compiler_handles_all_operators_builtins_and_conditionals() {
        // Test piecewise arithmetic + min/max + division
        let params = vec![
            "income".into(),
            "bracket_cut".into(),
            "low_pct".into(),
            "high_pct".into(),
            "rebate".into(),
        ];
        let dsl = "
            let low = min(income, bracket_cut) * low_pct;
            let high = max(0, income - bracket_cut) * high_pct;
            let net = (low + high) // 100 - rebate;
            return max(0, net)
        ";
        let prog = compile_dsl_to_bytecode(dsl, &params, "test_tax").unwrap();
        let (ans, steps) = execute_bytecode(
            &prog,
            &[
                SkillValue::Int(137),
                SkillValue::Int(64),
                SkillValue::Int(13),
                SkillValue::Int(29),
                SkillValue::Int(4),
            ],
            true,
        )
        .unwrap();
        assert_eq!(ans, eval_tax_bracket(137, 64, 13, 29, 4));
        assert!(steps > 0 && steps < DEFAULT_VM_MAX_FUEL);

        // Test Rust-style if/else expression
        let cliff_dsl = "
            rate = if income > bracket_cut { high_pct } else { low_pct }
            return max(0, (income * rate) / 100 - rebate)
        ";
        let cliff_prog = compile_dsl_to_bytecode(cliff_dsl, &params, "test_cliff").unwrap();
        let (c_ans, _) = execute_bytecode(
            &cliff_prog,
            &[
                SkillValue::Int(50),
                SkillValue::Int(30),
                SkillValue::Int(10),
                SkillValue::Int(20),
                SkillValue::Int(2),
            ],
            true,
        )
        .unwrap();
        assert_eq!(c_ans, eval_adv_tax_cliff(50, 30, 10, 20, 2));

        // Test `if ... then ... else ...` and Python multi-line `if ...:\n ...\nelse:\n ...`
        let then_dsl = "
            rate = if income > bracket_cut then high_pct else low_pct
            return max(0, (income * rate) / 100 - rebate)
        ";
        let then_prog = compile_dsl_to_bytecode(then_dsl, &params, "test_then").unwrap();
        let (t_ans, _) = execute_bytecode(
            &then_prog,
            &[
                SkillValue::Int(25),
                SkillValue::Int(30),
                SkillValue::Int(12),
                SkillValue::Int(28),
                SkillValue::Int(1),
            ],
            true,
        )
        .unwrap();
        assert_eq!(t_ans, eval_adv_tax_cliff(25, 30, 12, 28, 1));

        let py_block_dsl = "
            if income > bracket_cut:
                rate = high_pct
            else:
                rate = low_pct
            return max(0, (income * rate) // 100 - rebate)
        ";
        let py_block_prog = compile_dsl_to_bytecode(py_block_dsl, &params, "test_py_block").unwrap();
        let (pb_ans, _) = execute_bytecode(
            &py_block_prog,
            &[
                SkillValue::Int(50),
                SkillValue::Int(30),
                SkillValue::Int(10),
                SkillValue::Int(20),
                SkillValue::Int(2),
            ],
            true,
        )
        .unwrap();
        assert_eq!(pb_ans, eval_adv_tax_cliff(50, 30, 10, 20, 2));

        // Verify overwriting an input parameter with a constant literal is rejected by the compiler
        assert!(
            compile_dsl_to_bytecode("income = 5000\nreturn income", &params, "bad_const").is_err()
        );

        // Verify register-aliasing safety on self-updates (`net = max(0, net)`, `total = min(bill_cap, total)`, `net = clamp(net, 0, 100)`)
        let alias_dsl = "
            low = min(income, bracket_cut) * low_pct
            high = max(0, income - bracket_cut) * high_pct
            net = (low + high) / 100 - rebate
            net = max(0, net)
            return net
        ";
        let alias_prog = compile_dsl_to_bytecode(alias_dsl, &params, "test_alias_max").unwrap();
        let (a1, _) = execute_bytecode(
            &alias_prog,
            &[
                SkillValue::Int(50),
                SkillValue::Int(30),
                SkillValue::Int(10),
                SkillValue::Int(20),
                SkillValue::Int(2),
            ],
            true,
        )
        .unwrap();
        assert_eq!(a1, eval_tax_bracket(50, 30, 10, 20, 2)); // must be 5, NOT 0!
        let (a2, _) = execute_bytecode(
            &alias_prog,
            &[
                SkillValue::Int(20),
                SkillValue::Int(30),
                SkillValue::Int(10),
                SkillValue::Int(25),
                SkillValue::Int(4),
            ],
            true,
        )
        .unwrap();
        assert_eq!(a2, 0);

        let cap_params = vec!["val".into(), "bill_cap".into()];
        let cap_alias_prog = compile_dsl_to_bytecode(
            "total = val * 2\ntotal = min(bill_cap, total)\nreturn total",
            &cap_params,
            "test_alias_min",
        )
        .unwrap();
        assert_eq!(
            execute_bytecode(
                &cap_alias_prog,
                &[SkillValue::Int(30), SkillValue::Int(100)],
                true
            )
            .unwrap()
            .0,
            60
        );
        assert_eq!(
            execute_bytecode(
                &cap_alias_prog,
                &[SkillValue::Int(80), SkillValue::Int(100)],
                true
            )
            .unwrap()
            .0,
            100
        );

        // Test Python-style ternary + clamp + abs
        let py_params = vec!["x".into(), "lo".into(), "hi".into()];
        let py_dsl = "v = clamp(abs(x), lo, hi)\nreturn v if v > 10 else 0";
        let py_prog = compile_dsl_to_bytecode(py_dsl, &py_params, "test_py").unwrap();
        let (p_ans, _) = execute_bytecode(
            &py_prog,
            &[SkillValue::Int(-15), SkillValue::Int(5), SkillValue::Int(20)],
            true,
        )
        .unwrap();
        assert_eq!(p_ans, 15);
    }

    #[test]
    fn frozen_suite_prompts_parse_cleanly_and_public_checks_reject_buggy_formulas() {
        let cfg = TtsSynthesisConfig::default();
        let tasks = build_frozen_tts_suite(&cfg);
        assert_eq!(tasks.len(), 48);
        assert_eq!(tasks.iter().filter(|t| !t.family.is_adversarial()).count(), 36);
        assert_eq!(tasks.iter().filter(|t| t.family.is_adversarial()).count(), 12);

        for t in &tasks {
            let parsed = parse_prompt_problem(&t.prompt)
                .unwrap_or_else(|| panic!("failed to parse prompt for {}", t.task_id));
            assert_eq!(parsed.public_checks.len(), 2);
            assert_eq!(parsed.target_args.len(), parsed.param_names.len());
            // Ensure target query inputs are strictly distinct from public check inputs
            for (chk_args, _) in &parsed.public_checks {
                assert_ne!(chk_args, &parsed.target_args);
            }
        }

        // Verify cross-family formulas fail each other's public checks!
        let tax_task = tasks
            .iter()
            .find(|t| t.family == TtsTaskFamily::UnseenPiecewiseTaxBracket)
            .unwrap();
        let adv_tax_task = tasks
            .iter()
            .find(|t| t.family == TtsTaskFamily::AdversarialTaxCliff)
            .unwrap();
        let p_tax = parse_prompt_problem(&tax_task.prompt).unwrap();
        let p_adv = parse_prompt_problem(&adv_tax_task.prompt).unwrap();
        assert_eq!(p_tax.param_names, p_adv.param_names);

        let tax_prog = compile_dsl_to_bytecode(
            "low = min(income, bracket_cut) * low_pct\nhigh = max(0, income - bracket_cut) * high_pct\nreturn max(0, (low + high) / 100 - rebate)",
            &p_tax.param_names,
            "tax",
        )
        .unwrap();
        assert_eq!(
            verify_program_on_public_checks(&tax_prog, &p_tax.public_checks).unwrap().0,
            true
        );
        // Must FAIL on adversarial tax cliff public checks despite identical parameter names!
        assert_eq!(
            verify_program_on_public_checks(&tax_prog, &p_adv.public_checks).unwrap().0,
            false
        );
    }

    struct MockRwkvSynthSolver;

    impl LlmTaskSolver for MockRwkvSynthSolver {
        fn backend_name(&self) -> &str {
            "mock_rwkv7_raw"
        }
        fn solve(&mut self, _prompt: &str) -> Result<LlmSolveOutput> {
            Ok(LlmSolveOutput {
                parsed_answer: Some(-999),
                raw_completion: "Final Answer: -999".into(),
                prompt_tokens: 90,
                generated_tokens: 18,
                wall_ms: 4.0,
            })
        }
    }

    impl ProgramSynthesizer for MockRwkvSynthSolver {
        fn synthesizer_name(&self) -> &str {
            "mock_rwkv7_synth"
        }
        fn synthesize(
            &mut self,
            task_prompt: &str,
            variant: usize,
            repair_feedback: Option<(&str, &str)>,
            _branch_at_step: Option<usize>,
            _max_new_tokens: usize,
        ) -> Result<SynthCandidateOutput> {
            // Variant 0 without repair feedback intentionally emits a buggy candidate for tax
            // to exercise self-verification, execution-guided repair, and Mneme pruning!
            let raw_dsl = if task_prompt.contains("piecewise percentage tax bracket") {
                if variant == 0 && repair_feedback.is_none() {
                    "return (income * low_pct) / 100".to_string()
                } else {
                    "low = min(income, bracket_cut) * low_pct\nhigh = max(0, income - bracket_cut) * high_pct\nreturn max(0, (low + high) / 100 - rebate)".to_string()
                }
            } else if task_prompt.contains("tiered shipping tariff") {
                "boxes = (weight + pack_size - 1) / pack_size\nbase = weight * unit_rate + boxes * box_fee\nreturn base + (base * fuel_pct) / 100".to_string()
            } else if task_prompt.contains("segmented energy bill") {
                "energy = min(kwh, quota) * base_rate + max(0, kwh - quota) * peak_rate\ntotal = energy + (energy * tax_pct) / 100\nreturn min(bill_cap, total)".to_string()
            } else if task_prompt.contains("CLIFF flat-rate tax") {
                "rate = if income > bracket_cut { high_pct } else { low_pct }\nreturn max(0, (income * rate) / 100 - rebate)".to_string()
            } else if task_prompt.contains("FLOOR-box discounted shipping") {
                "full_boxes = weight / pack_size\nbase = weight * unit_rate + full_boxes * box_fee\nreturn base - (base * fuel_pct) / 100".to_string()
            } else {
                "energy = kwh * base_rate + max(0, kwh - quota) * peak_rate\ncredit = (energy * tax_pct) / 100\nreturn max(bill_cap, energy - credit)".to_string()
            };
            Ok(SynthCandidateOutput {
                raw_dsl,
                prompt_tokens: 140,
                generated_tokens: 32,
                wall_ms: 8.0,
                min_margin_step: Some(4),
            })
        }
    }

    struct MockQwenRawSolver;
    impl LlmTaskSolver for MockQwenRawSolver {
        fn backend_name(&self) -> &str {
            "mock_qwen3_raw"
        }
        fn solve(&mut self, _prompt: &str) -> Result<LlmSolveOutput> {
            Ok(LlmSolveOutput {
                parsed_answer: Some(-888),
                raw_completion: "Final Answer: -888".into(),
                prompt_tokens: 90,
                generated_tokens: 20,
                wall_ms: 12.0,
            })
        }
    }

    #[test]
    fn end_to_end_tts_pipeline_crystallizes_gen5_with_zero_false_hits_and_no_host_paths() {
        let tmp = std::env::temp_dir().join(format!("rsi_test_tts_synth_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let cfg = TtsSynthesisConfig {
            enabled: true,
            run_root: tmp.clone(),
            tasks_per_family: 4,
            adv_per_family: 2,
            ..TtsSynthesisConfig::default()
        };
        let mut rwkv = MockRwkvSynthSolver;
        let mut qwen = MockQwenRawSolver;
        let rep = run_tts_synthesis_with_solvers(&cfg, &mut rwkv, &mut qwen, "cpu_unit_test")
            .unwrap();
        assert_eq!(rep["verdict"], "GO_GEN5_TTS_PROGRAM_SYNTHESIS_VERIFIED");
        assert_eq!(rep["zero_ground_truth_peeking"], true);
        assert_eq!(rep["prompt_parity_identical_across_all_5_arms"], true);
        assert_eq!(rep["cross_arm_llm_memoization"], false);
        assert_eq!(rep["alpha_spent"], 0.0);

        let arms = rep["arms"].as_array().unwrap();
        assert_eq!(arms.len(), 5);
        // Arm 3 (unverified ablation) must suffer false CPU hits on adversarial overlapping-schema probes!
        assert!(arms[2]["false_cpu_hits"].as_u64().unwrap() > 0);
        // Arm 5 (Gen-5 crystallized) must have 100% pass rate, 0 false CPU hits, and far fewer GPU calls than Arm 4!
        assert_eq!(arms[4]["total_passed"], arms[4]["total_tasks"]);
        assert_eq!(arms[4]["false_cpu_hits"], 0);
        assert!(arms[4]["guard_rejections"].as_u64().unwrap() > 0);
        assert!(
            arms[4]["rwkv7_calls"].as_u64().unwrap() < arms[3]["rwkv7_calls"].as_u64().unwrap()
        );
        // Mneme SQLite must have recorded retractions & blocked retracted descendants via WITH RECURSIVE!
        let mneme = &rep["gen5_crystallization_summary"]["mneme_sqlite_stats"];
        assert!(mneme["sqlite_retractions"].as_u64().unwrap() > 0);
        assert!(mneme["retracted_descendants_blocked"].as_u64().unwrap() > 0);

        // Zero host-local paths in output JSON
        let serialized = serde_json::to_string_pretty(&rep).unwrap();
        for forbidden in ["/home/", "/Users/", "/root/", "/nix/store/"] {
            assert!(
                !serialized.contains(forbidden),
                "output JSON leaked host-local path fragment {forbidden}"
            );
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dsl_compiler_handles_bounded_loops_modulo_nested_if_and_register_isolation() {
        use crate::skill_cache::SkillExecError;

        // 1. Self-update inside bounded `for _ in 0..n` loop (zero register aliasing)
        let params = vec!["init".into(), "cap".into(), "d".into(), "b".into(), "n".into()];
        let loop_dsl = "
            s = min(init, cap)
            for _ in 0..n {
                s = min(cap, s - s / d + b)
            }
            return s
        ";
        let prog = compile_dsl_to_bytecode(loop_dsl, &params, "test_loop_self_update").unwrap();
        let mut want = 100_i64.min(180);
        for _ in 0..6 {
            want = 180_i64.min(want - want / 5 + 37);
        }
        let (got, steps) = execute_bytecode(
            &prog,
            &[
                SkillValue::Int(100),
                SkillValue::Int(180),
                SkillValue::Int(5),
                SkillValue::Int(37),
                SkillValue::Int(6),
            ],
            true,
        )
        .unwrap();
        assert_eq!(got, want);
        assert!(steps > 0 && steps < DEFAULT_VM_MAX_FUEL);

        // 2. Modulo inside bounded `for i in 0..n` loop + Python `range(n):` parity
        let mod_params = vec!["x0".into(), "a".into(), "b".into(), "m".into(), "n".into()];
        let mod_dsl = "
            x = x0 % m
            for i in 0..n {
                x = (x * a + b) % m
            }
            return x
        ";
        let py_mod_dsl = "
            x = x0 % m
            for i in range(n):
                x = (x * a + b) % m
            return x
        ";
        let mod_prog = compile_dsl_to_bytecode(mod_dsl, &mod_params, "test_mod_loop").unwrap();
        let py_mod_prog =
            compile_dsl_to_bytecode(py_mod_dsl, &mod_params, "test_py_mod_loop").unwrap();
        let mut expected_x = 41_i64.rem_euclid(97);
        for _ in 0..7 {
            expected_x = (expected_x * 13 + 29).rem_euclid(97);
        }
        let mod_args = [
            SkillValue::Int(41),
            SkillValue::Int(13),
            SkillValue::Int(29),
            SkillValue::Int(97),
            SkillValue::Int(7),
        ];
        assert_eq!(
            execute_bytecode(&mod_prog, &mod_args, true).unwrap().0,
            expected_x
        );
        assert_eq!(
            execute_bytecode(&py_mod_prog, &mod_args, true).unwrap().0,
            expected_x
        );

        // Zero-divisor guard for `%` modulo
        let div0_args = [
            SkillValue::Int(41),
            SkillValue::Int(13),
            SkillValue::Int(29),
            SkillValue::Int(0),
            SkillValue::Int(3),
        ];
        assert_eq!(
            execute_bytecode(&mod_prog, &div0_args, true),
            Err(SkillExecError::DivisionByZero)
        );

        // 3. Nested `if / else if / else` inside `for i in 0..n` loop (using loop var `i` & `+=`)
        let nested_params = vec!["n".into(), "c1".into(), "c2".into()];
        let nested_dsl = "
            acc = 0
            for i in 0..n {
                if i >= c2 {
                    acc += 10
                } else if i >= c1 {
                    acc += 3
                } else {
                    acc += 1
                }
            }
            return acc
        ";
        let nested_prog =
            compile_dsl_to_bytecode(nested_dsl, &nested_params, "test_nested_if_for").unwrap();
        // i=0,1 (+1 each = 2); i=2,3 (+3 each = 6); i=4,5 (+10 each = 20) => 28
        assert_eq!(
            execute_bytecode(
                &nested_prog,
                &[SkillValue::Int(6), SkillValue::Int(2), SkillValue::Int(4)],
                true
            )
            .unwrap()
            .0,
            28
        );

        // Inclusive range `1..=n`
        let incl_prog = compile_dsl_to_bytecode(
            "s = 0\nfor k in 1..=n {\n    s = s + k\n}\nreturn s",
            &["n".into()],
            "test_inclusive",
        )
        .unwrap();
        assert_eq!(
            execute_bytecode(&incl_prog, &[SkillValue::Int(5)], true)
                .unwrap()
                .0,
            15
        );

        // 4. Loop variable isolation: out-of-scope after loop, cannot reassign, cannot shadow param
        assert!(
            compile_dsl_to_bytecode(
                "s = 0\nfor i in 0..n {\n s = s + i\n}\nreturn i",
                &["n".into()],
                "bad_scope"
            )
            .is_err()
        );
        assert!(
            compile_dsl_to_bytecode(
                "s = 0\nfor i in 0..n {\n i = i + 2\n}\nreturn s",
                &["n".into()],
                "bad_reassign_loop_var"
            )
            .is_err()
        );
        assert!(
            compile_dsl_to_bytecode(
                "s = 0\nfor n in 0..5 {\n s = s + n\n}\nreturn s",
                &["n".into()],
                "bad_shadow_param"
            )
            .is_err()
        );

        // Upper bound evaluated ONCE before loop (mutating `lim` inside loop does not alter iteration count)
        let bound_once_prog = compile_dsl_to_bytecode(
            "lim = n\ncnt = 0\nfor i in 0..lim {\n lim = lim + 100\n cnt = cnt + 1\n}\nreturn cnt",
            &["n".into()],
            "bound_once",
        )
        .unwrap();
        assert_eq!(
            execute_bytecode(&bound_once_prog, &[SkillValue::Int(4)], true)
                .unwrap()
                .0,
            4
        );

        // 5. Fuel safety on large loop bound
        let big_loop = compile_dsl_to_bytecode(
            "s = 0\nfor i in 0..n {\n s = s + 1\n}\nreturn s",
            &["n".into()],
            "fuel_guard",
        )
        .unwrap();
        assert!(matches!(
            execute_bytecode(&big_loop, &[SkillValue::Int(100_000)], true),
            Err(SkillExecError::MaxFuelExceeded(_))
        ));

        // 6. Domain-neutral grammar prompt includes loop example with ZERO Wave W family leakage
        let synth_prompt = build_synthesis_chat_prompt(
            "Given integer inputs: a, b.\nRule: Return a + b.\nPublic check 1: a = 1, b = 2 => 3\nTarget query: a = 5, b = 6.",
            0,
            None,
        );
        assert!(synth_prompt.contains("for i in 0..reps"));
        for forbidden in [
            "init_reserve",
            "decay_div",
            "step_deposit",
            "seed_val",
            "mult_a",
            "revenue",
            "zone_cut",
        ] {
            assert!(
                !synth_prompt.contains(forbidden),
                "domain-neutral synthesis prompt leaked family identifier {forbidden}"
            );
        }
    }

    #[test]
    fn dsl_compiler_handles_boolean_logic_precedence_negation_short_circuit_and_nested_loops() {
        // 1. Compound boolean condition `if a > 0 && (b <= 5 || c == 0)` across all 8 truth combinations
        let params3 = vec!["a".into(), "b".into(), "c".into()];
        let compound_dsl = "
            if a > 0 && (b <= 5 || c == 0) {
                return 100
            } else {
                return 7
            }
        ";
        let compound_prog =
            compile_dsl_to_bytecode(compound_dsl, &params3, "test_bool_compound").unwrap();
        for a in [-2_i64, 3] {
            for b in [5_i64, 6] {
                for c in [0_i64, 4] {
                    let want = if a > 0 && (b <= 5 || c == 0) { 100 } else { 7 };
                    let got = execute_bytecode(
                        &compound_prog,
                        &[SkillValue::Int(a), SkillValue::Int(b), SkillValue::Int(c)],
                        true,
                    )
                    .unwrap()
                    .0;
                    assert_eq!(got, want, "failed on a={a}, b={b}, c={c}");
                }
            }
        }

        // 2. Precedence: comparisons bind tighter than `&&`, which binds tighter than `||`
        // `a == 1 || b == 1 && c == 1` == `a == 1 || (b == 1 && c == 1)` (NOT `(a == 1 || b == 1) && c == 1`)
        let prec_dsl = "return a == 1 || b == 1 && c == 1";
        let prec_paren_dsl = "return (a == 1 || b == 1) && c == 1";
        let prec_prog = compile_dsl_to_bytecode(prec_dsl, &params3, "test_bool_prec").unwrap();
        let prec_paren_prog =
            compile_dsl_to_bytecode(prec_paren_dsl, &params3, "test_bool_prec_paren").unwrap();
        for a in [0_i64, 1] {
            for b in [0_i64, 1] {
                for c in [0_i64, 1] {
                    let args = [SkillValue::Int(a), SkillValue::Int(b), SkillValue::Int(c)];
                    let want_prec = i64::from(a == 1 || (b == 1 && c == 1));
                    let want_paren = i64::from((a == 1 || b == 1) && c == 1);
                    assert_eq!(
                        execute_bytecode(&prec_prog, &args, true).unwrap().0,
                        want_prec
                    );
                    assert_eq!(
                        execute_bytecode(&prec_paren_prog, &args, true).unwrap().0,
                        want_paren
                    );
                }
            }
        }

        // 3. Unary `!`, double negation `!!`, negated parenthesized expression, and `and`/`or`/`not` aliases
        let neg_dsl = "
            flag = a > 0 && !(b <= 5 || c == 0)
            if !flag {
                return !!a + 10
            } else {
                return 99
            }
        ";
        let neg_prog = compile_dsl_to_bytecode(neg_dsl, &params3, "test_bool_neg").unwrap();
        // a=5, b=8, c=2 -> flag=1 -> 99
        assert_eq!(
            execute_bytecode(
                &neg_prog,
                &[SkillValue::Int(5), SkillValue::Int(8), SkillValue::Int(2)],
                true
            )
            .unwrap()
            .0,
            99
        );
        // a=5, b=5, c=2 -> flag=0 -> !!5 + 10 = 11
        assert_eq!(
            execute_bytecode(
                &neg_prog,
                &[SkillValue::Int(5), SkillValue::Int(5), SkillValue::Int(2)],
                true
            )
            .unwrap()
            .0,
            11
        );
        // a=0, b=8, c=2 -> flag=0 -> !!0 + 10 = 10
        assert_eq!(
            execute_bytecode(
                &neg_prog,
                &[SkillValue::Int(0), SkillValue::Int(8), SkillValue::Int(2)],
                true
            )
            .unwrap()
            .0,
            10
        );

        let kw_dsl = "
            if a >= b and not (b < c or c == 0) {
                return 42
            } else {
                return 13
            }
        ";
        let kw_prog = compile_dsl_to_bytecode(kw_dsl, &params3, "test_bool_keywords").unwrap();
        assert_eq!(
            execute_bytecode(
                &kw_prog,
                &[SkillValue::Int(10), SkillValue::Int(7), SkillValue::Int(5)],
                true
            )
            .unwrap()
            .0,
            42
        );
        assert_eq!(
            execute_bytecode(
                &kw_prog,
                &[SkillValue::Int(10), SkillValue::Int(7), SkillValue::Int(0)],
                true
            )
            .unwrap()
            .0,
            13
        );

        // 4. Short-circuit safety: RHS division by zero MUST NOT execute when LHS decides result!
        let sc_params = vec!["d".into(), "x".into()];
        let sc_and_prog = compile_dsl_to_bytecode(
            "if d != 0 && x / d > 2 { return 1 } else { return 0 }",
            &sc_params,
            "test_sc_and",
        )
        .unwrap();
        assert_eq!(
            execute_bytecode(&sc_and_prog, &[SkillValue::Int(0), SkillValue::Int(10)], true)
                .unwrap()
                .0,
            0
        );
        assert_eq!(
            execute_bytecode(&sc_and_prog, &[SkillValue::Int(3), SkillValue::Int(10)], true)
                .unwrap()
                .0,
            1
        );

        let sc_or_prog = compile_dsl_to_bytecode(
            "if d == 0 || x / d > 2 { return 1 } else { return 0 }",
            &sc_params,
            "test_sc_or",
        )
        .unwrap();
        assert_eq!(
            execute_bytecode(&sc_or_prog, &[SkillValue::Int(0), SkillValue::Int(10)], true)
                .unwrap()
                .0,
            1
        );
        assert_eq!(
            execute_bytecode(&sc_or_prog, &[SkillValue::Int(5), SkillValue::Int(10)], true)
                .unwrap()
                .0,
            0
        );

        // 5. Parenthesized outer `if (cond)` + expression-level `if` + ternary + nested loops with compound booleans
        let loop_bool_params = vec!["n".into(), "k".into(), "lim".into()];
        let loop_bool_dsl = "
            acc = 0
            for i in 0..n {
                if (i % 2 == 0 && i >= k) || (i % 3 == 0 && !(i > lim)) {
                    acc += i + 1
                } else {
                    acc += 2 if i > k && i <= lim else 0
                }
            }
            return acc
        ";
        let loop_bool_prog =
            compile_dsl_to_bytecode(loop_bool_dsl, &loop_bool_params, "test_loop_bool").unwrap();
        let (n, k, lim) = (12_i64, 5_i64, 9_i64);
        let mut want_acc = 0_i64;
        for i in 0..n {
            if (i % 2 == 0 && i >= k) || (i % 3 == 0 && !(i > lim)) {
                want_acc += i + 1;
            } else {
                want_acc += if i > k && i <= lim { 2 } else { 0 };
            }
        }
        assert_eq!(
            execute_bytecode(
                &loop_bool_prog,
                &[SkillValue::Int(n), SkillValue::Int(k), SkillValue::Int(lim)],
                true
            )
            .unwrap()
            .0,
            want_acc
        );

        // 6. Malformed single `&` or `|` rejected cleanly
        assert!(compile_dsl_to_bytecode("return a & b", &["a".into(), "b".into()], "bad_amp").is_err());
        assert!(compile_dsl_to_bytecode("return a | b", &["a".into(), "b".into()], "bad_bar").is_err());
    }
}

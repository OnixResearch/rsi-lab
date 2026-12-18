#![forbid(unsafe_code)]

//! Sprint 19 Wave `U3` (`hw46-unified-attrib-u3`):
//! Unified-Harness `hw46` `T3–T5` Attribution & CEGIS vs. Think-Retry Shootout.
//!
//! Eliminates EVERY harness confound identified in Sprint 18 `U2` and `S7`:
//! 1. **`N = 64` Fresh Family-Separated `hw46` `T3–T5` `noble-ssa/0` Tasks (`noble-lang @ 1821024b`):**
//!    Balanced across `T3` (`21`), `T4` (`21`), `T5` (`22`) and straight-line (`40`) vs structured
//!    `if`/`yield` (`24`), round-robin across all `10` distinct `family_tag`s.
//! 2. **Strict `3`-Public / `125`-Hidden Firewall:**
//!    `Hw46PublicView` exposes ONLY the `3` public checks to prompts, CPU enumerator, spec parser,
//!    attempt selection, and CEGIS feedback. The `125` independent spec-oracle vectors are graded
//!    strictly post hoc after each arm freezes its final candidate.
//! 3. **ONE Unified Harness for ALL Models (Zero Asymmetry):**
//!    - Exact same system prompt, 1-line-per-op `noble-ssa/0` grammar template, signature, spec,
//!      and `3` public checks for both `Qwen3-8B` (`8.19B` dense BF16, `swarm-cuda`) and
//!      `Inkling-2-Mini` (`26.4B` total / `3.4B` active MoE Q4_K_M, mainline `llama-server`).
//!    - Live `noble-gpu-lower` (`lower-noble-ssa`) is the SOLE syntax/SSA/affine/LLVM gate.
//!    - Identical `max_think_tokens = 160` and `max_code_tokens = 256` across all thinking arms.
//!    - Full per-attempt audit logging (UTF-8-safe raw output preview, `stop_reason` `eos`/`length`,
//!      token counts, failure taxonomy, wall time) + automatic `VOID_HARNESS_DEFECT` guard
//!      (`> 5%` length-stopped outputs OR `> 50%` of failures at extract stage).
//! 4. **Clean 14-Arm Factorial Attribution:**
//!    - 0-GPU kill-controls: `arm_0a_cpu_enum_60s` (`60s`/task across CPU workers on public checks
//!      ONLY) and `arm_0b_spec_parser` (deterministic English-spec-to-SSA parser).
//!    - Per-model (`qwen3`, `inkling`): `a1_nothink`, `a1_think`, `a2_fresh_think_retry`,
//!      `a2_draft_only`, `a2_draft_plus_ce`.
//!    - Equal-attempt heterogeneous controls: `hetero_no_handoff_cascade` and
//!      `hetero_draft_ce_handoff`.
//!
//! Strictly default-off (`--enable-experiment`), `python_in_inference_or_training = false`,
//! `campaign_alpha_spent = 0.0`, `teacher_calls = 0`, `optimizer_updates = 0`,
//! `noble_repo_writes = 0`, fail-closed GPU wall-cap `bail!` at `1,620s < 1,650s < 1,800s`,
//! zero host/IP/path/username leaks.

use crate::backend::sort_json_value;
use crate::latent_killswitch_z16::{paired_cluster_mcnemar_report, percentile_f64};
use crate::noble_lang_bench::generate_compiler_lab_128_vectors;
use crate::swarm_frontier_b0::paired_mcnemar_report;
use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentQwen3Encoder, SwarmGpuEngine};

pub const WAVE_U3_FORMAT: &str = "rwkv-clm-hw46-unified-attrib-u3/1";
pub const DEFAULT_U3_OUT_PATH: &str = "data/evidence/wave_u3_hw46_unified_attrib.json";
pub const DEFAULT_U3_SEED: u64 = 0x5533_4857_3436_2026;
pub const DEFAULT_U3_NOBLE_COMMIT: &str = "1821024b";
pub const U3_NUM_TASKS: usize = 64;
pub const U3_PUBLIC_CHECKS: usize = 3;
pub const U3_HIDDEN_VECTORS: usize = 125;
pub const U3_TOTAL_VECTORS: usize = 128;
pub const DEFAULT_U3_MAX_THINK_TOKENS: usize = 160;
pub const DEFAULT_U3_MAX_CODE_TOKENS: usize = 256;
pub const DEFAULT_U3_MAX_PROMPT_TOKENS: usize = 2048;
pub const DEFAULT_U3_QWEN3_BATCH_SIZE: usize = 8;
pub const DEFAULT_U3_INKLING_SLOTS: usize = 4;
pub const DEFAULT_U3_CPU_ENUM_BUDGET_MS: u64 = 60_000;
pub const DEFAULT_U3_CPU_ENUM_THREADS: usize = 16;
pub const DEFAULT_U3_GPU_WALL_CAP_SECS: f64 = 1_620.0;
pub const U3_HARD_DEV_GPU_CAP_SECS: f64 = 1_650.0;
pub const U3_ABSOLUTE_DEV_CAP_SECS: f64 = 1_800.0;
pub const U3_VOID_LENGTH_STOP_MAX_RATE: f64 = 0.05;
pub const U3_VOID_EXTRACT_FAIL_MAX_SHARE: f64 = 0.50;

pub const U3_SYSTEM_PROMPT: &str = "You are a formal compiler synthesis assistant translating natural language specifications into valid `noble-ssa/0` functions. Output ONLY the `noble-ssa/0` function code.";

const U3_ALLOWED_OPS: [&str; 12] = [
    "i64.add", "i64.sub", "i64.mul", "i64.neg", "i64.xor", "i64.and", "i64.or", "i64.shl",
    "i64.shr", "i64.lt", "i64.eq", "if",
];

const U3_ENUM_DEFAULT_CONSTANTS: [i64; 17] = [
    0, 1, 2, 3, 4, 5, 7, 8, 11, 13, 16, 26, 31, 64, 255, 1024, 65536,
];

// ---------------------------------------------------------------------------
// Config, Default-Off Contract, Wall-Cap Bail & Leak Firewall
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hw46UnifiedAttribU3Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub out_path: PathBuf,
    pub qwen3_dir: Option<PathBuf>,
    pub llama_url: Option<String>,
    pub noble_gpu_lower_bin: Option<PathBuf>,
    pub hw46_corpus_json: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub qwen3_batch_size: usize,
    pub inkling_slots: usize,
    pub max_think_tokens: usize,
    pub max_code_tokens: usize,
    pub cpu_enum_budget_ms: u64,
    pub cpu_enum_threads: usize,
    pub smoke_limit: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for Hw46UnifiedAttribU3Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            out_path: PathBuf::from(DEFAULT_U3_OUT_PATH),
            qwen3_dir: None,
            llama_url: None,
            noble_gpu_lower_bin: None,
            hw46_corpus_json: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_U3_SEED,
            qwen3_batch_size: DEFAULT_U3_QWEN3_BATCH_SIZE,
            inkling_slots: DEFAULT_U3_INKLING_SLOTS,
            max_think_tokens: DEFAULT_U3_MAX_THINK_TOKENS,
            max_code_tokens: DEFAULT_U3_MAX_CODE_TOKENS,
            cpu_enum_budget_ms: DEFAULT_U3_CPU_ENUM_BUDGET_MS,
            cpu_enum_threads: DEFAULT_U3_CPU_ENUM_THREADS,
            smoke_limit: 0,
            gpu_wall_cap_secs: DEFAULT_U3_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_U3_NOBLE_COMMIT.to_string(),
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

pub fn hw46_unified_attrib_u3_disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_U3_FORMAT,
        "status": "disabled_default_off",
        "enable_experiment": false,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "message": "hw46-unified-attrib-u3 is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn utf8_safe_preview(s: &str, max_chars: usize) -> String {
    let char_count = s.chars().count();
    if char_count <= max_chars {
        s.to_string()
    } else {
        let prefix: String = s.chars().take(max_chars).collect();
        format!("{prefix}...[{}B]", s.len())
    }
}

pub fn assert_writable_u3_evidence_path(path: &Path) -> Result<()> {
    let lower = path
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    let forbidden = [
        "runs/coord",
        "best/bundle",
        "configs/",
        "data/campaigns",
        "data/registry.jsonl",
        "ratchet.json",
        "val_pool",
        "campaign_ledger",
        "crates/",
        "docs/",
        concat!("/", "git", "/", "noble"),
    ];
    for pat in forbidden {
        if lower.contains(pat) {
            bail!("Wave U3 firewall refused writing evidence to protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_u3_host_or_ip_leaks(serialized: &str) -> Result<()> {
    let forbidden = [
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "root", "/"),
        concat!("/", "nix", "/store/"),
        concat!("/", "tmp", "/"),
        concat!("100.", "64."),
        concat!("100.", "64."),
        concat!("192.", "168."),
        concat!("127.", "0.0.1"),
        concat!("local", "host:"),
        concat!("spark", "-0003"),
        concat!("spark", "-0001"),
        concat!("spark", "-0002"),
        concat!("cluster-host", "-a"),
        concat!("cluster-host", "-b"),
        concat!("workstation", "-local"),
        concat!("brit", "tonr"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave U3 leak firewall blocked forbidden token `{pat}` in JSON output");
        }
    }
    Ok(())
}

pub fn check_u3_gpu_wall_cap(elapsed_secs: f64, cap_secs: f64, phase: &str) -> Result<()> {
    let effective_cap = cap_secs.min(DEFAULT_U3_GPU_WALL_CAP_SECS);
    if elapsed_secs >= effective_cap {
        bail!(
            "Wave U3 hit in-code GPU wall-clock cap ({elapsed_secs:.1}s >= {effective_cap:.1}s < {U3_HARD_DEV_GPU_CAP_SECS:.1}s < {U3_ABSOLUTE_DEV_CAP_SECS:.1}s) during `{phase}`"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Corpus Structs & Strict 3-Public / 125-Hidden Firewall View
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct RawHw46CorpusFile {
    schema: String,
    tasks: Vec<RawHw46Task>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawHw46Task {
    id: String,
    tier: usize,
    family_tag: String,
    fn_name: String,
    params: Vec<String>,
    spec_english_dev: String,
    reference_ssa: String,
    ref_op_count: usize,
    ref_depth: usize,
    has_structured_if: bool,
    test_inputs: Vec<Vec<i64>>,
    expected_outputs: Vec<i64>,
    alpha_normalized_blake3: String,
}

#[derive(Debug, Clone)]
pub struct Hw46TaskU3 {
    pub id: String,
    pub tier: usize,
    pub family_tag: String,
    pub fn_name: String,
    pub params: Vec<String>,
    pub spec_english_dev: String,
    pub reference_ssa: String,
    pub ref_op_count: usize,
    pub ref_depth: usize,
    pub has_structured_if: bool,
    pub alpha_normalized_blake3: String,
    pub public_inputs: Vec<Vec<i64>>,
    pub public_expected: Vec<i64>,
    pub hidden_inputs: Vec<Vec<i64>>,
    pub hidden_expected: Vec<i64>,
}

/// Strict public-only view: contains ZERO hidden vectors and ZERO reference SSA.
/// All prompts, kill-controls, selection, and CEGIS feedback accept ONLY `&Hw46PublicView`.
#[derive(Debug, Clone, Copy)]
pub struct Hw46PublicView<'a> {
    pub id: &'a str,
    pub tier: usize,
    pub family_tag: &'a str,
    pub fn_name: &'a str,
    pub params: &'a [String],
    pub spec_english_dev: &'a str,
    pub public_inputs: &'a [Vec<i64>],
    pub public_expected: &'a [i64],
}

impl Hw46TaskU3 {
    pub fn public_view(&self) -> Hw46PublicView<'_> {
        Hw46PublicView {
            id: &self.id,
            tier: self.tier,
            family_tag: &self.family_tag,
            fn_name: &self.fn_name,
            params: &self.params,
            spec_english_dev: &self.spec_english_dev,
            public_inputs: &self.public_inputs,
            public_expected: &self.public_expected,
        }
    }
}

// ---------------------------------------------------------------------------
// BV64 `noble-ssa/0` Evaluator (Matching `noble-gpu-lower`'s `ssa_surface.rs`)
// Executed ONLY AFTER live `noble-gpu-lower` accepts syntax/SSA/affine/LLVM!
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum SsaOperand {
    Var(String),
    Int(i64),
}

#[derive(Debug, Clone)]
enum SsaStmt {
    Assign {
        dst: String,
        op: String,
        args: Vec<SsaOperand>,
    },
    If {
        dst: String,
        cond: SsaOperand,
        then_blk: SsaBlock,
        else_blk: SsaBlock,
    },
    Ret(SsaOperand),
}

#[derive(Debug, Clone)]
struct SsaBlock {
    stmts: Vec<SsaStmt>,
    yield_op: Option<SsaOperand>,
}

#[derive(Debug, Clone)]
pub struct ParsedSsaProgram {
    pub fn_name: String,
    pub params: Vec<String>,
    body: SsaBlock,
}

fn tokenize_ssa_matching_compiler(src: &str) -> Result<Vec<String>> {
    let mut toks = Vec::new();
    for line in src.lines() {
        // Match `noble-gpu-lower/src/ssa_surface.rs`: strip BOTH `//` and `#` comments
        let code = line.split("//").next().unwrap_or(line);
        let code = code.split('#').next().unwrap_or(code);
        let chars: Vec<char> = code.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let c = chars[i];
            if c.is_whitespace() {
                i += 1;
                continue;
            }
            if c == '-' && i + 1 < chars.len() && chars[i + 1] == '>' {
                toks.push("->".to_string());
                i += 2;
                continue;
            }
            if matches!(c, '(' | ')' | '{' | '}' | ',' | ':' | '=' | ';') {
                toks.push(c.to_string());
                i += 1;
                continue;
            }
            if c == '%' {
                let start = i;
                i += 1;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                if i == start + 1 {
                    bail!("empty SSA variable name after `%`");
                }
                toks.push(chars[start..i].iter().collect());
                continue;
            }
            if (c == '-' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit())
                || c.is_ascii_digit()
            {
                let start = i;
                if c == '-' {
                    i += 1;
                }
                if i + 1 < chars.len()
                    && chars[i] == '0'
                    && (chars[i + 1] == 'x' || chars[i + 1] == 'X')
                {
                    i += 2;
                    while i < chars.len() && chars[i].is_ascii_hexdigit() {
                        i += 1;
                    }
                } else {
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                toks.push(chars[start..i].iter().collect());
                continue;
            }
            if c.is_ascii_alphabetic() || c == '_' {
                let start = i;
                while i < chars.len()
                    && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.')
                {
                    i += 1;
                }
                toks.push(chars[start..i].iter().collect());
                continue;
            }
            bail!("unexpected character `{c}` in noble-ssa/0");
        }
    }
    Ok(toks)
}

fn parse_i64_literal(tok: &str) -> Result<i64> {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        let v = u64::from_str_radix(hex, 16)
            .map_err(|_| anyhow::anyhow!("invalid hex literal `{tok}`"))?;
        return Ok(v as i64);
    }
    if let Some(hex) = tok.strip_prefix("-0x").or_else(|| tok.strip_prefix("-0X")) {
        let v = u64::from_str_radix(hex, 16)
            .map_err(|_| anyhow::anyhow!("invalid negative hex literal `{tok}`"))?;
        return Ok((v as i64).wrapping_neg());
    }
    tok.parse::<i64>()
        .map_err(|_| anyhow::anyhow!("invalid i64 operand `{tok}`"))
}

struct SsaEvalParser<'a> {
    toks: &'a [String],
    pos: usize,
}

impl<'a> SsaEvalParser<'a> {
    fn peek(&self) -> Option<&str> {
        self.toks.get(self.pos).map(String::as_str)
    }
    fn next(&mut self) -> Result<&str> {
        let t = self
            .toks
            .get(self.pos)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF in noble-ssa/0"))?;
        self.pos += 1;
        Ok(t.as_str())
    }
    fn expect(&mut self, expected: &str) -> Result<()> {
        let got = self.next()?;
        if got != expected {
            bail!("expected `{expected}`, got `{got}`");
        }
        Ok(())
    }
    fn parse_operand(&mut self) -> Result<SsaOperand> {
        let tok = self.next()?.to_string();
        if tok.starts_with('%') {
            Ok(SsaOperand::Var(tok))
        } else {
            Ok(SsaOperand::Int(parse_i64_literal(&tok)?))
        }
    }
    fn parse_block(&mut self, expect_yield: bool) -> Result<SsaBlock> {
        self.expect("{")?;
        let mut stmts = Vec::new();
        let mut yield_op = None;
        loop {
            while self.peek() == Some(";") {
                self.next()?;
            }
            match self.peek() {
                Some("}") => {
                    self.next()?;
                    break;
                }
                Some("yield") => {
                    self.next()?;
                    yield_op = Some(self.parse_operand()?);
                    while self.peek() == Some(";") {
                        self.next()?;
                    }
                    self.expect("}")?;
                    break;
                }
                Some("ret") => {
                    self.next()?;
                    let op = self.parse_operand()?;
                    stmts.push(SsaStmt::Ret(op));
                }
                Some(t) if t.starts_with('%') => {
                    let dst = self.next()?.to_string();
                    self.expect("=")?;
                    if self.peek() == Some("if") {
                        self.next()?;
                        let cond = self.parse_operand()?;
                        let then_blk = self.parse_block(true)?;
                        self.expect("else")?;
                        let else_blk = self.parse_block(true)?;
                        stmts.push(SsaStmt::If {
                            dst,
                            cond,
                            then_blk,
                            else_blk,
                        });
                    } else {
                        let op = self.next()?.to_string();
                        let mut args = vec![self.parse_operand()?];
                        while self.peek() == Some(",") {
                            self.next()?;
                            args.push(self.parse_operand()?);
                        }
                        stmts.push(SsaStmt::Assign { dst, op, args });
                    }
                }
                other => bail!("unexpected token in block: {other:?}"),
            }
        }
        if expect_yield && yield_op.is_none() {
            bail!("expected `yield` in `if`/`else` branch");
        }
        Ok(SsaBlock { stmts, yield_op })
    }
}

pub fn parse_ssa_for_eval(src: &str) -> Result<ParsedSsaProgram> {
    let toks = tokenize_ssa_matching_compiler(src)?;
    let mut p = SsaEvalParser { toks: &toks, pos: 0 };
    p.expect("fn")?;
    let fn_name = p.next()?.to_string();
    p.expect("(")?;
    let mut params = Vec::new();
    while p.peek() != Some(")") {
        let pname = p.next()?.to_string();
        p.expect(":")?;
        p.expect("i64")?;
        params.push(pname);
        if p.peek() == Some(",") {
            p.next()?;
        }
    }
    p.expect(")")?;
    p.expect("->")?;
    p.expect("i64")?;
    let body = p.parse_block(false)?;
    while p.peek() == Some(";") {
        p.next()?;
    }
    if p.pos != p.toks.len() {
        bail!("trailing tokens after function body");
    }
    Ok(ParsedSsaProgram {
        fn_name,
        params,
        body,
    })
}

fn eval_ssa_op_bv64(op: &str, args: &[i64]) -> Result<i64> {
    match op {
        "i64.add" => Ok(args[0].wrapping_add(args[1])),
        "i64.sub" => Ok(args[0].wrapping_sub(args[1])),
        "i64.mul" => Ok(args[0].wrapping_mul(args[1])),
        "i64.neg" => Ok(args[0].wrapping_neg()),
        "i64.xor" => Ok(args[0] ^ args[1]),
        "i64.and" => Ok(args[0] & args[1]),
        "i64.or" => Ok(args[0] | args[1]),
        "i64.shl" => Ok(args[0].wrapping_shl((args[1] as u64 & 63) as u32)),
        "i64.shr" => Ok(((args[0] as u64) >> ((args[1] as u64 & 63) as u32)) as i64),
        "i64.lt" => Ok(if args[0] < args[1] { 1 } else { 0 }),
        "i64.eq" => Ok(if args[0] == args[1] { 1 } else { 0 }),
        other => bail!("unsupported op `{other}`"),
    }
}

fn eval_ssa_block_bv64(
    blk: &SsaBlock,
    env: &BTreeMap<String, i64>,
    steps: &mut usize,
) -> Result<i64> {
    let mut local = env.clone();
    let get_val = |opnd: &SsaOperand, map: &BTreeMap<String, i64>| -> Result<i64> {
        match opnd {
            SsaOperand::Int(v) => Ok(*v),
            SsaOperand::Var(name) => map
                .get(name)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("undefined SSA variable `{name}`")),
        }
    };
    for stmt in &blk.stmts {
        *steps += 1;
        if *steps > 512 {
            bail!("SSA evaluation step budget exceeded");
        }
        match stmt {
            SsaStmt::Assign { dst, op, args } => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(get_val(a, &local)?);
                }
                let res = eval_ssa_op_bv64(op, &vals)?;
                local.insert(dst.clone(), res);
            }
            SsaStmt::If {
                dst,
                cond,
                then_blk,
                else_blk,
            } => {
                let c = get_val(cond, &local)?;
                let res = if c != 0 {
                    eval_ssa_block_bv64(then_blk, &local, steps)?
                } else {
                    eval_ssa_block_bv64(else_blk, &local, steps)?
                };
                local.insert(dst.clone(), res);
            }
            SsaStmt::Ret(opnd) => return get_val(opnd, &local),
        }
    }
    if let Some(ref y) = blk.yield_op {
        return get_val(y, &local);
    }
    bail!("block ended without `ret` or `yield`")
}

pub fn eval_ssa_program(prog: &ParsedSsaProgram, inputs: &[i64]) -> Result<i64> {
    if inputs.len() != prog.params.len() {
        bail!(
            "input arity mismatch: expected {}, got {}",
            prog.params.len(),
            inputs.len()
        );
    }
    let mut env = BTreeMap::new();
    for (p, &v) in prog.params.iter().zip(inputs.iter()) {
        env.insert(p.clone(), v);
    }
    let mut steps = 0usize;
    eval_ssa_block_bv64(&prog.body, &env, &mut steps)
}

/// UTF-8 safe extraction of a `fn ... { ... }` `noble-ssa/0` candidate from raw model output.
pub fn extract_noble_ssa_u3(raw: &str, expected_fn_name: &str) -> Option<String> {
    let mut text = raw;
    for cut in ["\n\nUser:", "\nUser:", "\n\nSpecification:"] {
        if let Some(idx) = text.find(cut) {
            text = &text[..idx];
        }
    }
    // Strip optional <think>...</think> blocks
    let mut cleaned = text.to_string();
    while let Some(s) = cleaned.find("<think>") {
        if let Some(e_rel) = cleaned[s..].find("</think>") {
            let end = s + e_rel + "</think>".len();
            cleaned.replace_range(s..end, "");
        } else {
            cleaned.truncate(s);
            break;
        }
    }
    if let Some(end_th) = cleaned.rfind("</think>") {
        cleaned = cleaned[end_th + "</think>".len()..].to_string();
    }
    let mut candidate = cleaned.trim();

    // Unwrap optional markdown fence if present
    if let Some(fstart) = candidate.find("```") {
        let after = &candidate[fstart + 3..];
        if let Some(nl) = after.find('\n') {
            let body = &after[nl + 1..];
            if let Some(fend) = body.find("```") {
                candidate = body[..fend].trim();
            } else {
                candidate = body.trim();
            }
        }
    }

    let exact_hdr = format!("fn {expected_fn_name}");
    let start_byte = candidate
        .find(&exact_hdr)
        .or_else(|| candidate.find("fn "))?;
    let sub = &candidate[start_byte..];

    let mut depth = 0i32;
    let mut saw_open = false;
    let mut end_byte: Option<usize> = None;
    for (bidx, ch) in sub.char_indices() {
        if ch == '{' {
            depth += 1;
            saw_open = true;
        } else if ch == '}' {
            depth -= 1;
            if saw_open && depth == 0 {
                end_byte = Some(bidx + ch.len_utf8());
                break;
            }
        }
    }
    let slice = match end_byte {
        Some(eb) => &sub[..eb],
        None => return None,
    };
    let out = slice.trim();
    if out.is_empty() {
        None
    } else {
        Some(format!("{out}\n"))
    }
}

// ---------------------------------------------------------------------------
// Balanced `N = 64` `T3–T5` Family-Separated Corpus Loader
// ---------------------------------------------------------------------------

/// Round-robin selection across `family_tag`s inside a bucket so all families are evenly covered.
fn select_round_robin_by_family(mut bucket: Vec<RawHw46Task>, count: usize) -> Result<Vec<RawHw46Task>> {
    if bucket.len() < count {
        bail!(
            "insufficient tasks in bucket: have {}, need {count}",
            bucket.len()
        );
    }
    bucket.sort_by(|a, b| a.family_tag.cmp(&b.family_tag).then_with(|| a.id.cmp(&b.id)));
    let mut by_fam: BTreeMap<String, Vec<RawHw46Task>> = BTreeMap::new();
    for t in bucket {
        by_fam.entry(t.family_tag.clone()).or_default().push(t);
    }
    let fams: Vec<String> = by_fam.keys().cloned().collect();
    let mut out = Vec::with_capacity(count);
    let mut round = 0usize;
    while out.len() < count {
        let mut progressed = false;
        for f in &fams {
            if let Some(list) = by_fam.get(f)
                && round < list.len()
            {
                out.push(list[round].clone());
                progressed = true;
                if out.len() >= count {
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
        round += 1;
    }
    if out.len() != count {
        bail!("round-robin selected {} != {count}", out.len());
    }
    Ok(out)
}

/// Selects `N = 64` balanced `T3–T5` tasks (`T3: 21 = 13 straight + 8 if`,
/// `T4: 21 = 13 straight + 8 if`, `T5: 22 = 14 straight + 8 if`) across all `10` `family_tag`s,
/// verifying bit-exact parity of `reference_ssa` on all 12 corpus vectors and building
/// `3` public + `125` strictly disjoint hidden spec-oracle vectors.
pub fn load_hw46_u3_64_tasks(
    corpus_path: &Path,
    seed: u64,
    smoke_limit: usize,
) -> Result<(Vec<Hw46TaskU3>, String)> {
    let raw_bytes = fs::read(corpus_path)
        .with_context(|| format!("read hw46 corpus `{}`", corpus_path.display()))?;
    let corpus_sha256 = sha256_bytes(&raw_bytes);
    let parsed: RawHw46CorpusFile =
        serde_json::from_slice(&raw_bytes).context("parse hw46-dev-corpus-300.json")?;
    if parsed.schema != "noble-hw46-dev-corpus/1" {
        bail!("unexpected hw46 corpus schema: `{}`", parsed.schema);
    }

    let tier_plan: [(usize, usize, usize); 3] = [
        (3, 13, 8), // T3: 21
        (4, 13, 8), // T4: 21
        (5, 14, 8), // T5: 22
    ];
    let mut selected_raw: Vec<RawHw46Task> = Vec::with_capacity(U3_NUM_TASKS);
    for (tier, n_straight, n_if) in tier_plan {
        let straight: Vec<RawHw46Task> = parsed
            .tasks
            .iter()
            .filter(|t| t.tier == tier && !t.has_structured_if)
            .cloned()
            .collect();
        let with_if: Vec<RawHw46Task> = parsed
            .tasks
            .iter()
            .filter(|t| t.tier == tier && t.has_structured_if)
            .cloned()
            .collect();
        selected_raw.extend(select_round_robin_by_family(straight, n_straight)?);
        selected_raw.extend(select_round_robin_by_family(with_if, n_if)?);
    }
    if smoke_limit > 0 && smoke_limit < selected_raw.len() {
        selected_raw.truncate(smoke_limit);
    }

    let mut out = Vec::with_capacity(selected_raw.len());
    for (ti, rt) in selected_raw.into_iter().enumerate() {
        if rt.test_inputs.len() < U3_PUBLIC_CHECKS
            || rt.test_inputs.len() != rt.expected_outputs.len()
        {
            bail!("invalid corpus test_inputs on {}", rt.id);
        }
        let ref_prog = parse_ssa_for_eval(&rt.reference_ssa)
            .with_context(|| format!("parse reference_ssa on {}", rt.id))?;
        if ref_prog.fn_name != rt.fn_name || ref_prog.params != rt.params {
            bail!("reference_ssa signature mismatch on {}", rt.id);
        }
        for (vi, (inp, &exp)) in rt
            .test_inputs
            .iter()
            .zip(rt.expected_outputs.iter())
            .enumerate()
        {
            let got = eval_ssa_program(&ref_prog, inp)
                .with_context(|| format!("eval reference_ssa {} vec {vi}", rt.id))?;
            if got != exp {
                bail!(
                    "reference_ssa parity mismatch on {} vec {vi}: expected {exp}, got {got}",
                    rt.id
                );
            }
        }

        let public_inputs: Vec<Vec<i64>> = rt.test_inputs[..U3_PUBLIC_CHECKS].to_vec();
        let public_expected: Vec<i64> = rt.expected_outputs[..U3_PUBLIC_CHECKS].to_vec();
        let pub_set: BTreeSet<Vec<i64>> = public_inputs.iter().cloned().collect();

        let mut hidden_inputs: Vec<Vec<i64>> = Vec::with_capacity(U3_HIDDEN_VECTORS);
        let mut hidden_set: BTreeSet<Vec<i64>> = BTreeSet::new();
        for v in rt.test_inputs.iter().skip(U3_PUBLIC_CHECKS) {
            if !pub_set.contains(v) && hidden_set.insert(v.clone()) {
                hidden_inputs.push(v.clone());
            }
        }
        let arity = rt.params.len();
        let gen_params: Vec<String> = (0..arity).map(|i| format!("p{i}")).collect();
        let mut extra_seed = seed ^ 0x5533_4857 ^ ((ti as u64) << 12);
        while hidden_inputs.len() < U3_HIDDEN_VECTORS {
            let batch = generate_compiler_lab_128_vectors(&gen_params, extra_seed);
            extra_seed = extra_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            for v in batch {
                if !pub_set.contains(&v) && hidden_set.insert(v.clone()) {
                    hidden_inputs.push(v);
                    if hidden_inputs.len() >= U3_HIDDEN_VECTORS {
                        break;
                    }
                }
            }
        }
        let hidden_expected: Vec<i64> = hidden_inputs
            .iter()
            .map(|v| eval_ssa_program(&ref_prog, v))
            .collect::<Result<Vec<_>>>()?;

        out.push(Hw46TaskU3 {
            id: rt.id,
            tier: rt.tier,
            family_tag: rt.family_tag,
            fn_name: rt.fn_name,
            params: rt.params,
            spec_english_dev: rt.spec_english_dev,
            reference_ssa: rt.reference_ssa,
            ref_op_count: rt.ref_op_count,
            ref_depth: rt.ref_depth,
            has_structured_if: rt.has_structured_if,
            alpha_normalized_blake3: rt.alpha_normalized_blake3,
            public_inputs,
            public_expected,
            hidden_inputs,
            hidden_expected,
        });
    }
    Ok((out, corpus_sha256))
}

// ---------------------------------------------------------------------------
// Live External `noble-gpu-lower` Subprocess (SOLE Syntax/SSA/Affine/LLVM Gate)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct NobleCompilerOutcome {
    pub ok: bool,
    pub fn_name: String,
    pub affine_ok: bool,
    pub llvm_audit_ok: bool,
    pub alpha_blake3: String,
    pub error: Option<String>,
    pub lower_ms: f64,
}

pub fn run_live_noble_compiler(lower_bin: &Path, ssa_source: &str) -> Result<NobleCompilerOutcome> {
    let t0 = Instant::now();
    let req = json!({
        "mode": "lower-noble-ssa",
        "ssa_source": ssa_source,
    });
    let payload = serde_json::to_vec(&req)?;
    let mut child = Command::new(lower_bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawn noble-gpu-lower")?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&payload)?;
    }
    let out = child.wait_with_output()?;
    let lower_ms = t0.elapsed().as_secs_f64() * 1e3;
    if !out.status.success() {
        let mut msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if msg.is_empty() {
            msg = String::from_utf8_lossy(&out.stdout).trim().to_string();
        }
        if let Ok(v) = serde_json::from_slice::<Value>(&out.stdout)
            && let Some(e) = v["error"].as_str()
        {
            msg = e.to_string();
        }
        return Ok(NobleCompilerOutcome {
            ok: false,
            fn_name: String::new(),
            affine_ok: false,
            llvm_audit_ok: false,
            alpha_blake3: String::new(),
            error: Some(utf8_safe_preview(&msg, 280)),
            lower_ms,
        });
    }
    let resp: Value =
        serde_json::from_slice(&out.stdout).context("parse noble-gpu-lower JSON response")?;
    let fn_name = resp["fn_name"].as_str().unwrap_or("").to_string();
    let affine_ok = resp["affine_cert"]["proven_disjoint_buffers"]
        .as_bool()
        .unwrap_or(false);
    let llvm_audit_ok = resp["llvm_audit"]["passed"].as_bool().unwrap_or(false);
    let alpha_blake3 = resp["alpha_normalized_blake3"]
        .as_str()
        .unwrap_or("")
        .to_string();
    Ok(NobleCompilerOutcome {
        ok: true,
        fn_name,
        affine_ok,
        llvm_audit_ok,
        alpha_blake3,
        error: None,
        lower_ms,
    })
}

pub fn verify_u3_reference_oracles(tasks: &[Hw46TaskU3], lower_bin: &Path) -> Result<Value> {
    let t0 = Instant::now();
    let mut tier_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut family_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut if_count = 0usize;
    let mut hasher = Sha256::new();
    let mut task_ids = Vec::with_capacity(tasks.len());

    for tk in tasks {
        *tier_counts.entry(format!("T{}", tk.tier)).or_insert(0) += 1;
        *family_counts.entry(tk.family_tag.clone()).or_insert(0) += 1;
        if tk.has_structured_if {
            if_count += 1;
        }
        task_ids.push(tk.id.clone());
        let low = run_live_noble_compiler(lower_bin, &tk.reference_ssa)?;
        if !low.ok || low.fn_name != tk.fn_name || !low.affine_ok || !low.llvm_audit_ok {
            bail!(
                "reference_ssa failed live noble-gpu-lower on {}: ok={} fn={} affine={} audit={} err={:?}",
                tk.id,
                low.ok,
                low.fn_name,
                low.affine_ok,
                low.llvm_audit_ok,
                low.error
            );
        }
        hasher.update(low.alpha_blake3.as_bytes());
    }
    Ok(json!({
        "tasks_checked": tasks.len(),
        "reference_ssa_lowered_and_audited": tasks.len(),
        "tier_distribution": tier_counts,
        "family_distribution": family_counts,
        "distinct_families": family_counts.len(),
        "structured_if_yield_tasks": if_count,
        "straight_line_tasks": tasks.len() - if_count,
        "public_checks_per_task": U3_PUBLIC_CHECKS,
        "hidden_vectors_per_task": U3_HIDDEN_VECTORS,
        "total_vectors_per_task": U3_TOTAL_VECTORS,
        "selected_task_ids": task_ids,
        "reference_alpha_aggregate_sha256": format!("{:x}", hasher.finalize()),
        "verify_secs": t0.elapsed().as_secs_f64(),
    }))
}

// ---------------------------------------------------------------------------
// ONE Unified Prompt Builder (100% Identical Across Qwen3-8B & Inkling-2-Mini)
// Takes ONLY `&Hw46PublicView` — Strictly Zero Hidden Vector Access!
// ---------------------------------------------------------------------------

pub fn format_u3_signature(view: &Hw46PublicView<'_>) -> String {
    let ps: Vec<String> = view.params.iter().map(|p| format!("{p}: i64")).collect();
    format!("fn {}({}) -> i64", view.fn_name, ps.join(", "))
}

pub fn format_u3_public_checks(view: &Hw46PublicView<'_>) -> String {
    let mut lines = String::from("Public I/O checks (exact 64-bit wrapping outputs):\n");
    for (idx, (inp, &exp)) in view
        .public_inputs
        .iter()
        .zip(view.public_expected.iter())
        .enumerate()
    {
        let args: Vec<String> = inp.iter().map(ToString::to_string).collect();
        lines.push_str(&format!(
            "  Check {}: ({}) -> {}\n",
            idx + 1,
            args.join(", "),
            exp
        ));
    }
    lines
}

fn unified_grammar_block() -> &'static str {
    "Exact `noble-ssa/0` grammar & semantics (USE ONLY THESE 12 OPS):\n\
     - Function structure (MUST start with `fn <name>(...) -> i64 {` and end with `}`):\n\
         fn example(%a: i64, %b: i64) -> i64 {\n\
           %t = i64.add %a, %b\n\
           ret %t\n\
         }\n\
     - Two's-complement wrapping arithmetic (i64):\n\
         %r = i64.add <x>, <y>\n\
         %r = i64.sub <x>, <y>\n\
         %r = i64.mul <x>, <y>\n\
         %r = i64.neg <x>\n\
     - Bitwise ops (i64):\n\
         %r = i64.xor <x>, <y>\n\
         %r = i64.and <x>, <y>\n\
         %r = i64.or <x>, <y>\n\
     - Shifts (shift amount masked mod 64, i.e., y & 63):\n\
         %r = i64.shl <x>, <y>   (left shift)\n\
         %r = i64.shr <x>, <y>   (logical unsigned right shift)\n\
     - Comparisons (return i64: 1 if true, 0 if false; NO i64.gt — swap args with i64.lt):\n\
         %c = i64.lt <x>, <y>    (signed less-than)\n\
         %c = i64.eq <x>, <y>    (equality)\n\
     - Structured conditional (branches when %c != 0; BOTH branches MUST end with `yield <val>`):\n\
         %v = if %c {\n\
           ...\n\
           yield <then_val>\n\
         } else {\n\
           ...\n\
           yield <else_val>\n\
         }\n\
     - Return statement at end of function: `ret <val>`\n\
     - Operands `<x>`, `<y>`, `<val>` may be defined `%var` names or signed 64-bit decimal integer literals.\n\
     - Strict SSA: EVERY `%var` name must be unique across the entire function (never redefine a `%var`, even across `if`/`else` branches)."
}

pub fn build_u3_initial_prompt(view: &Hw46PublicView<'_>) -> String {
    let sig = format_u3_signature(view);
    let checks = format_u3_public_checks(view);
    format!(
        "Write a single valid `noble-ssa/0` function that exactly implements the specification.\n\
         Output ONLY the `noble-ssa/0` function code. No markdown fences, no commentary, no explanation.\n\n\
         {}\n\n\
         Specification: {}\n\
         Required signature: {sig}\n\n\
         {checks}",
        unified_grammar_block(),
        view.spec_english_dev
    )
}

/// Attempt 2 for `*_a2_fresh_think_retry`: fresh derivation from scratch (NO prior draft, NO feedback!).
pub fn build_u3_fresh_retry_prompt(view: &Hw46PublicView<'_>) -> String {
    format!(
        "Independent second derivation from scratch: carefully re-read every step of the specification and verify each operation against the public checks.\n\n{}",
        build_u3_initial_prompt(view)
    )
}

/// Attempt 2 for `*_a2_draft_only`: shows prior failed draft + `"Your previous attempt failed."`
/// WITHOUT any compiler diagnostic or counterexample!
pub fn build_u3_draft_only_prompt(view: &Hw46PublicView<'_>, prior_draft: &str) -> String {
    let sig = format_u3_signature(view);
    let checks = format_u3_public_checks(view);
    format!(
        "Your previous attempt failed.\n\
         Output ONLY the corrected `noble-ssa/0` function code. No markdown fences, no commentary.\n\n\
         {}\n\n\
         Specification: {}\n\
         Required signature: {sig}\n\n\
         {checks}\n\
         Previous candidate:\n{}",
        unified_grammar_block(),
        view.spec_english_dev,
        utf8_safe_preview(prior_draft.trim(), 700)
    )
}

/// Attempt 2 for `*_a2_draft_plus_ce` and `hetero_draft_ce_handoff`: shows prior failed draft +
/// exact compiler diagnostic OR failing public check counterexample (`0` hidden vectors!).
pub fn build_u3_draft_plus_ce_prompt(
    view: &Hw46PublicView<'_>,
    prior_draft: &str,
    public_diagnostic_or_ce: &str,
) -> String {
    let sig = format_u3_signature(view);
    let checks = format_u3_public_checks(view);
    format!(
        "Your previous `noble-ssa/0` attempt failed verification.\n\
         Fix the bug and output ONLY the corrected `noble-ssa/0` function code. No markdown fences, no commentary.\n\n\
         {}\n\n\
         Specification: {}\n\
         Required signature: {sig}\n\n\
         {checks}\n\
         Previous candidate:\n{}\n\n\
         Public verifier diagnostic:\n{}",
        unified_grammar_block(),
        view.spec_english_dev,
        utf8_safe_preview(prior_draft.trim(), 700),
        utf8_safe_preview(public_diagnostic_or_ce.trim(), 400)
    )
}

// ---------------------------------------------------------------------------
// Chat Formatters (Identical User/System Prompts, Native Chat Templates)
// ---------------------------------------------------------------------------

pub fn format_qwen3_nothink(system_prompt: &str, user_msg: &str) -> String {
    format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n"
    )
}

pub fn format_qwen3_stage1_think(system_prompt: &str, user_msg: &str) -> String {
    format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n"
    )
}

pub fn format_qwen3_stage2_answer(stage1_prompt: &str, thought: &str) -> String {
    let cleaned = thought
        .split("</think>")
        .next()
        .unwrap_or(thought)
        .split("<|im_end|>")
        .next()
        .unwrap_or(thought)
        .trim_end();
    format!("{stage1_prompt}{cleaned}\n</think>\n")
}

pub fn format_inkling_nothink(system_prompt: &str, user_msg: &str) -> String {
    format!(
        "<|message_system|><|content_text|>Thinking effort level: 0\n{system_prompt}<|end_message|>\
         <|message_user|><|content_text|>{user_msg}<|end_message|>\
         <|message_model|><|content_text|>"
    )
}

pub fn format_inkling_stage1_think(system_prompt: &str, user_msg: &str) -> String {
    format!(
        "<|message_system|><|content_text|>Thinking effort level: 0.1\n{system_prompt}<|end_message|>\
         <|message_user|><|content_text|>{user_msg}<|end_message|>\
         <|message_model|><|content_thinking|>"
    )
}

pub fn format_inkling_stage2_answer(stage1_prompt: &str, thought: &str) -> String {
    let cleaned = thought
        .split("<|end_message|>")
        .next()
        .unwrap_or(thought)
        .split("<|content_text|>")
        .next()
        .unwrap_or(thought)
        .split("<|content_model_end_sampling|>")
        .next()
        .unwrap_or(thought)
        .trim_end();
    format!("{stage1_prompt}{cleaned}<|end_message|><|message_model|><|content_text|>")
}

// ---------------------------------------------------------------------------
// Completion Record (With Explicit Stop Reason `eos` vs `length`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Eos,
    Length,
}

#[derive(Debug, Clone)]
pub struct U3Completion {
    pub raw_output: String,
    pub stop_reason: StopReason,
    pub thought_tokens: usize,
    pub output_tokens: usize,
    pub prompt_tokens: usize,
    pub wall_ms: f64,
}

// ---------------------------------------------------------------------------
// Live HTTP Client for `Inkling-2-Mini` (`llama-server`, Parallel Slots)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct U3InklingTelemetry {
    pub nothink_calls: usize,
    pub think_calls: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub server_prompt_ms: f64,
    pub server_decode_ms: f64,
    pub client_wall_ms: f64,
}

pub struct U3InklingClient {
    host: String,
    port: u16,
    timeout: Duration,
    stats: Mutex<U3InklingTelemetry>,
}

impl U3InklingClient {
    pub fn from_url(url: &str) -> Result<Self> {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| anyhow::anyhow!("expected http:// URL for llama-server"))?;
        let host_port = rest.split('/').next().unwrap_or(rest);
        let (host, port) = match host_port.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse::<u16>().context("parse llama port")?),
            None => (host_port.to_string(), 80),
        };
        Ok(Self {
            host,
            port,
            timeout: Duration::from_secs(240),
            stats: Mutex::new(U3InklingTelemetry::default()),
        })
    }

    fn decode_chunked(body: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < body.len() {
            let line_end = body[pos..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .ok_or_else(|| anyhow::anyhow!("malformed HTTP chunked response"))?;
            let size_str = std::str::from_utf8(&body[pos..pos + line_end])?
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let sz = usize::from_str_radix(size_str, 16)
                .with_context(|| format!("invalid HTTP chunk size `{size_str}`"))?;
            pos += line_end + 2;
            if sz == 0 {
                break;
            }
            if pos + sz > body.len() {
                bail!("truncated HTTP chunk");
            }
            out.extend_from_slice(&body[pos..pos + sz]);
            pos += sz + 2;
        }
        Ok(out)
    }

    fn post_json(&self, path: &str, body: &Value) -> Result<(Value, f64)> {
        let t0 = Instant::now();
        let payload = serde_json::to_vec(body)?;
        let addr = format!("{}:{}", self.host, self.port);
        let mut stream =
            TcpStream::connect(&addr).context("connect to llama-server HTTP endpoint")?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        stream.write_all(req.as_bytes())?;
        stream.write_all(&payload)?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        if !status_line.contains(" 200 ") {
            bail!("llama-server HTTP error on {path}: {}", status_line.trim());
        }
        let mut content_length: Option<usize> = None;
        let mut is_chunked = false;
        loop {
            let mut hline = String::new();
            let n = reader.read_line(&mut hline)?;
            if n == 0 || hline == "\r\n" || hline == "\n" {
                break;
            }
            let lower = hline.to_ascii_lowercase();
            if let Some(v) = lower.strip_prefix("content-length:") {
                content_length = v.trim().parse::<usize>().ok();
            } else if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
                is_chunked = true;
            }
        }
        let raw_body = if let Some(cl) = content_length {
            let mut buf = vec![0u8; cl];
            reader.read_exact(&mut buf)?;
            buf
        } else {
            let mut buf = Vec::new();
            reader.read_to_end(&mut buf)?;
            if is_chunked {
                Self::decode_chunked(&buf)?
            } else {
                buf
            }
        };
        let parsed: Value = serde_json::from_slice(&raw_body)
            .with_context(|| format!("parse llama-server JSON from {path}"))?;
        Ok((parsed, t0.elapsed().as_secs_f64() * 1e3))
    }

    pub fn verify_prompt_tokenization(&self, prompt: &str, expected_spec: &str) -> Result<usize> {
        let (tok_resp, _) = self.post_json(
            "/tokenize",
            &json!({ "content": prompt, "add_special": false }),
        )?;
        let tokens = tok_resp["tokens"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("llama-server /tokenize missing `tokens`"))?;
        let token_ids: Vec<u64> = tokens.iter().filter_map(Value::as_u64).collect();
        if token_ids.is_empty() || token_ids.len() > DEFAULT_U3_MAX_PROMPT_TOKENS {
            bail!(
                "Inkling prompt token length {} outside 1..={DEFAULT_U3_MAX_PROMPT_TOKENS}",
                token_ids.len()
            );
        }
        let (detok_resp, _) = self.post_json("/detokenize", &json!({ "tokens": token_ids }))?;
        let decoded = detok_resp["content"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("llama-server /detokenize missing `content`"))?;
        if !decoded.contains(expected_spec) {
            bail!("Inkling tokenization survival FAILED: detokenized prompt lost verbatim spec");
        }
        Ok(token_ids.len())
    }

    fn parse_stop_reason(resp: &Value, predicted_n: usize, max_tokens: usize) -> StopReason {
        let stopped_limit = resp["stopped_limit"].as_bool().unwrap_or(false);
        let stopped_eos = resp["stopped_eos"].as_bool().unwrap_or(false);
        let stopped_word = resp["stopped_word"].as_bool().unwrap_or(false);
        if stopped_limit || (!stopped_eos && !stopped_word && predicted_n >= max_tokens) {
            StopReason::Length
        } else {
            StopReason::Eos
        }
    }

    pub fn complete_one(
        &self,
        system_prompt: &str,
        user_msg: &str,
        think_max_tokens: Option<usize>,
        code_max_tokens: usize,
        id_slot: Option<usize>,
    ) -> Result<U3Completion> {
        let code_stops = [
            "<|end_message|>",
            "<|content_model_end_sampling|>",
            "\n\nUser:",
        ];
        match think_max_tokens {
            None => {
                let prompt = format_inkling_nothink(system_prompt, user_msg);
                let mut payload = json!({
                    "prompt": prompt,
                    "n_predict": code_max_tokens,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 1,
                    "seed": 42,
                    "cache_prompt": false,
                    "stop": code_stops,
                });
                if let Some(slot) = id_slot {
                    payload["id_slot"] = json!(slot);
                }
                let (v, wall_ms) = self.post_json("/completion", &payload)?;
                let raw_output = v["content"].as_str().unwrap_or("").to_string();
                let tim = &v["timings"];
                let pt = tim["prompt_n"].as_u64().unwrap_or(0) as usize;
                let gt = tim["predicted_n"].as_u64().unwrap_or(0) as usize;
                let pms = tim["prompt_ms"].as_f64().unwrap_or(0.0);
                let dms = tim["predicted_ms"].as_f64().unwrap_or(0.0);
                let stop_reason = Self::parse_stop_reason(&v, gt, code_max_tokens);
                if let Ok(mut st) = self.stats.lock() {
                    st.nothink_calls += 1;
                    st.prompt_tokens += pt;
                    st.generated_tokens += gt;
                    st.server_prompt_ms += pms;
                    st.server_decode_ms += dms;
                    st.client_wall_ms += wall_ms;
                }
                Ok(U3Completion {
                    raw_output,
                    stop_reason,
                    thought_tokens: 0,
                    output_tokens: gt,
                    prompt_tokens: pt,
                    wall_ms,
                })
            }
            Some(tk) => {
                let s1_prompt = format_inkling_stage1_think(system_prompt, user_msg);
                let mut s1_payload = json!({
                    "prompt": s1_prompt,
                    "n_predict": tk,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 1,
                    "seed": 42,
                    "cache_prompt": false,
                    "stop": ["<|end_message|>", "<|content_text|>", "<|content_model_end_sampling|>"],
                });
                if let Some(slot) = id_slot {
                    s1_payload["id_slot"] = json!(slot);
                }
                let (v1, w1_ms) = self.post_json("/completion", &s1_payload)?;
                let thought = v1["content"].as_str().unwrap_or("").to_string();
                let tim1 = &v1["timings"];
                let pt1 = tim1["prompt_n"].as_u64().unwrap_or(0) as usize;
                let gt1 = tim1["predicted_n"].as_u64().unwrap_or(0) as usize;
                let pms1 = tim1["prompt_ms"].as_f64().unwrap_or(0.0);
                let dms1 = tim1["predicted_ms"].as_f64().unwrap_or(0.0);

                let s2_prompt = format_inkling_stage2_answer(&s1_prompt, &thought);
                let mut s2_payload = json!({
                    "prompt": s2_prompt,
                    "n_predict": code_max_tokens,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 1,
                    "seed": 42,
                    "cache_prompt": id_slot.is_some(),
                    "stop": code_stops,
                });
                if let Some(slot) = id_slot {
                    s2_payload["id_slot"] = json!(slot);
                }
                let (v2, w2_ms) = self.post_json("/completion", &s2_payload)?;
                let raw_output = v2["content"].as_str().unwrap_or("").to_string();
                let tim2 = &v2["timings"];
                let pt2 = tim2["prompt_n"].as_u64().unwrap_or(0) as usize;
                let gt2 = tim2["predicted_n"].as_u64().unwrap_or(0) as usize;
                let pms2 = tim2["prompt_ms"].as_f64().unwrap_or(0.0);
                let dms2 = tim2["predicted_ms"].as_f64().unwrap_or(0.0);
                let stop_reason = Self::parse_stop_reason(&v2, gt2, code_max_tokens);
                let total_ms = w1_ms + w2_ms;
                if let Ok(mut st) = self.stats.lock() {
                    st.think_calls += 1;
                    st.prompt_tokens += pt1 + pt2;
                    st.generated_tokens += gt1 + gt2;
                    st.server_prompt_ms += pms1 + pms2;
                    st.server_decode_ms += dms1 + dms2;
                    st.client_wall_ms += total_ms;
                }
                Ok(U3Completion {
                    raw_output,
                    stop_reason,
                    thought_tokens: gt1,
                    output_tokens: gt2,
                    prompt_tokens: pt1,
                    wall_ms: total_ms,
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn complete_batch_parallel_timed(
        &self,
        system_prompt: &str,
        user_msgs: &[String],
        think_max_tokens: Option<usize>,
        code_max_tokens: usize,
        max_slots: usize,
        gpu_t0: Instant,
        gpu_wall_cap_secs: f64,
        phase_label: &str,
    ) -> Result<(Vec<U3Completion>, f64)> {
        if user_msgs.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        let t_batch = Instant::now();
        let n = user_msgs.len();
        let slots = max_slots.clamp(1, n);
        let results: Mutex<Vec<Option<U3Completion>>> = Mutex::new(vec![None; n]);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

        let results_ref = &results;
        let next_idx_ref = &next_idx;
        let first_err_ref = &first_err;
        std::thread::scope(|s| {
            for slot_idx in 0..slots {
                s.spawn(move || loop {
                    if first_err_ref.lock().map(|g| g.is_some()).unwrap_or(true) {
                        break;
                    }
                    if let Err(e) = check_u3_gpu_wall_cap(
                        gpu_t0.elapsed().as_secs_f64(),
                        gpu_wall_cap_secs,
                        phase_label,
                    ) {
                        if let Ok(mut g) = first_err_ref.lock()
                            && g.is_none()
                        {
                            *g = Some(e);
                        }
                        break;
                    }
                    let idx = next_idx_ref.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if idx >= n {
                        break;
                    }
                    match self.complete_one(
                        system_prompt,
                        &user_msgs[idx],
                        think_max_tokens,
                        code_max_tokens,
                        Some(slot_idx),
                    ) {
                        Ok(comp) => {
                            if let Ok(mut g) = results_ref.lock() {
                                g[idx] = Some(comp);
                            }
                        }
                        Err(e) => {
                            if let Ok(mut g) = first_err_ref.lock()
                                && g.is_none()
                            {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(e) = first_err.into_inner().ok().flatten() {
            return Err(e);
        }
        let out: Vec<U3Completion> = results
            .into_inner()
            .map_err(|_| anyhow::anyhow!("inkling mutex poisoned"))?
            .into_iter()
            .enumerate()
            .map(|(i, opt)| opt.ok_or_else(|| anyhow::anyhow!("missing inkling result at {i}")))
            .collect::<Result<Vec<_>>>()?;
        Ok((out, t_batch.elapsed().as_secs_f64()))
    }

    pub fn telemetry(&self) -> U3InklingTelemetry {
        self.stats.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

// ---------------------------------------------------------------------------
// Live CUDA `Qwen3-8B` Helper (`swarm-cuda`, Exact Stop-Reason Tracking)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn qwen3_stop_token_ids(qwen: &ResidentQwen3Encoder) -> Vec<u32> {
    let mut ids = Vec::new();
    for tok in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = qwen.tokenizer().token_id(tok) {
            ids.push(id);
        }
    }
    ids
}

#[cfg(feature = "cuda")]
fn qwen3_verify_prompt_tokenization(
    qwen: &ResidentQwen3Encoder,
    prompt: &str,
    expected_spec: &str,
) -> Result<usize> {
    let ids = qwen.tokenizer().encode_with_special(prompt);
    if ids.is_empty() || ids.len() > DEFAULT_U3_MAX_PROMPT_TOKENS {
        bail!(
            "Qwen3 prompt token length {} outside 1..={DEFAULT_U3_MAX_PROMPT_TOKENS}",
            ids.len()
        );
    }
    let decoded = qwen.tokenizer().decode(&ids, true);
    if !decoded.contains(expected_spec) {
        bail!("Qwen3 tokenization survival FAILED: decoded prompt lost verbatim spec");
    }
    Ok(ids.len())
}

#[cfg(feature = "cuda")]
fn qwen3_infer_stop_reason(
    gen_ids: &[u32],
    stop_tok_ids: &[u32],
    max_tokens: usize,
) -> StopReason {
    if gen_ids.len() < max_tokens {
        return StopReason::Eos;
    }
    if let Some(&last) = gen_ids.last()
        && stop_tok_ids.contains(&last)
    {
        return StopReason::Eos;
    }
    StopReason::Length
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn qwen3_complete_batch_timed(
    qwen: &mut ResidentQwen3Encoder,
    stop_tok_ids: &[u32],
    system_prompt: &str,
    user_msgs: &[String],
    think_max_tokens: Option<usize>,
    code_max_tokens: usize,
    batch_size: usize,
    gpu_t0: Instant,
    gpu_wall_cap_secs: f64,
    phase_label: &str,
) -> Result<(Vec<U3Completion>, f64)> {
    if user_msgs.is_empty() {
        return Ok((Vec::new(), 0.0));
    }
    let t_all = Instant::now();
    let mut out = Vec::with_capacity(user_msgs.len());
    let bs = batch_size.max(1);
    let code_stops = ["<|im_end|>", "\n\nUser:"];

    for chunk in user_msgs.chunks(bs) {
        check_u3_gpu_wall_cap(
            gpu_t0.elapsed().as_secs_f64(),
            gpu_wall_cap_secs,
            phase_label,
        )?;
        let t_chunk = Instant::now();
        match think_max_tokens {
            None => {
                let prompts: Vec<String> = chunk
                    .iter()
                    .map(|u| format_qwen3_nothink(system_prompt, u))
                    .collect();
                let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
                let gens = qwen
                    .generate_greedy_batch(&refs, code_max_tokens, stop_tok_ids, &code_stops)
                    .map_err(|e| anyhow::anyhow!("qwen3 nothink generate_greedy_batch: {e}"))?;
                let per_ms = (t_chunk.elapsed().as_secs_f64() * 1e3) / (chunk.len() as f64);
                for (txt, ids, pt) in gens {
                    let sr = qwen3_infer_stop_reason(&ids, stop_tok_ids, code_max_tokens);
                    out.push(U3Completion {
                        raw_output: txt,
                        stop_reason: sr,
                        thought_tokens: 0,
                        output_tokens: ids.len(),
                        prompt_tokens: pt,
                        wall_ms: per_ms,
                    });
                }
            }
            Some(think_cap) => {
                let s1_prompts: Vec<String> = chunk
                    .iter()
                    .map(|u| format_qwen3_stage1_think(system_prompt, u))
                    .collect();
                let s1_refs: Vec<&str> = s1_prompts.iter().map(String::as_str).collect();
                let s1_gens = qwen
                    .generate_greedy_batch(
                        &s1_refs,
                        think_cap,
                        stop_tok_ids,
                        &["</think>", "<|im_end|>"],
                    )
                    .map_err(|e| anyhow::anyhow!("qwen3 stage1 think: {e}"))?;

                let s2_prompts: Vec<String> = s1_prompts
                    .iter()
                    .zip(s1_gens.iter())
                    .map(|(p1, (thought, _, _))| format_qwen3_stage2_answer(p1, thought))
                    .collect();
                let s2_refs: Vec<&str> = s2_prompts.iter().map(String::as_str).collect();
                let s2_gens = qwen
                    .generate_greedy_batch(&s2_refs, code_max_tokens, stop_tok_ids, &code_stops)
                    .map_err(|e| anyhow::anyhow!("qwen3 stage2 answer: {e}"))?;

                let per_ms = (t_chunk.elapsed().as_secs_f64() * 1e3) / (chunk.len() as f64);
                for ((_, th_ids, pt1), (ans_txt, a_ids, _)) in
                    s1_gens.into_iter().zip(s2_gens.into_iter())
                {
                    let sr = qwen3_infer_stop_reason(&a_ids, stop_tok_ids, code_max_tokens);
                    out.push(U3Completion {
                        raw_output: ans_txt,
                        stop_reason: sr,
                        thought_tokens: th_ids.len(),
                        output_tokens: a_ids.len(),
                        prompt_tokens: pt1,
                        wall_ms: per_ms,
                    });
                }
            }
        }
    }
    Ok((out, t_all.elapsed().as_secs_f64()))
}

// ---------------------------------------------------------------------------
// 0-GPU Kill-Control `arm_0b_spec_parser`: Deterministic English Spec -> SSA
// Uses ONLY `&Hw46PublicView` (Zero Hidden Vectors, Zero GPU!)
// ---------------------------------------------------------------------------

fn resolve_spec_atom(raw: &str, vars: &BTreeMap<String, String>) -> Option<String> {
    let mut s = raw
        .trim()
        .trim_end_matches('.')
        .trim_end_matches(',')
        .trim_end_matches(';');
    if let Some(rest) = s.strip_prefix("the low-byte mask ") {
        s = rest.trim();
    }
    if let Some(rest) = s.strip_prefix("the constant ") {
        s = rest.trim();
    }
    if let Some(v) = vars.get(s) {
        return Some(v.clone());
    }
    if let Ok(n) = s.parse::<i64>() {
        return Some(n.to_string());
    }
    let lower = s.to_ascii_lowercase();
    let word_val: Option<i64> = match lower.as_str() {
        "zero" => Some(0),
        "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "twenty-six" => Some(26),
        "thirty-one" => Some(31),
        "sixty-four" => Some(64),
        "two hundred fifty-five" => Some(255),
        "one thousand twenty-four" => Some(1024),
        "sixty-five thousand five hundred thirty-six" => Some(65536),
        _ => None,
    };
    word_val.map(|n| n.to_string())
}

fn parse_rhs_op(expr: &str, vars: &BTreeMap<String, String>) -> Option<(String, Vec<String>)> {
    let mut e = expr.trim().trim_end_matches('.');
    // Strip trailing shift-masking parentheticals
    if let Some(idx) = e.find(" (using the shift count") {
        e = e[..idx].trim();
    }
    // Unary negation
    for pfx in [
        "the two's-complement negation of ",
        "the additive opposite of ",
        "negating ",
    ] {
        if let Some(rest) = e.strip_prefix(pfx) {
            let a = resolve_spec_atom(rest, vars)?;
            return Some(("i64.neg".to_string(), vec![a]));
        }
    }
    // Binary prefix patterns: `<prefix> <A> <sep> <B>`
    let prefix_patterns: [(&str, &str, &str, bool); 15] = [
        ("the wrapping sum of ", " and ", "i64.add", false),
        ("adding ", " to ", "i64.add", true),
        ("the difference obtained by subtracting ", " from ", "i64.sub", true),
        ("subtracting ", " from ", "i64.sub", true),
        ("the wrapping product of ", " and ", "i64.mul", false),
        ("the bitwise inclusive-or of ", " and ", "i64.or", false),
        ("the bitwise union of ", " and ", "i64.or", false),
        ("merging the set bits of ", " with ", "i64.or", false),
        ("the bitwise exclusive-or of ", " and ", "i64.xor", false),
        ("toggling the bits of ", " with ", "i64.xor", false),
        ("the bitwise AND of ", " and ", "i64.and", false),
        ("retaining only bits set in both ", " and ", "i64.and", false),
        ("displacing ", " leftward by ", "i64.shl", false),
        ("an unsigned logical right shift of ", " by ", "i64.shr", false),
        ("logical unsigned right shift of ", " by ", "i64.shr", false),
    ];
    for (pfx, sep, op, swap) in prefix_patterns {
        if let Some(rest) = e.strip_prefix(pfx)
            && let Some((lhs_raw, rhs_raw)) = rest.split_once(sep)
        {
            let rhs_clean = rhs_raw
                .trim_end_matches(" bit positions")
                .trim_end_matches(" bits")
                .trim();
            let a = resolve_spec_atom(lhs_raw, vars)?;
            let b = resolve_spec_atom(rhs_clean, vars)?;
            let args = if swap { vec![b, a] } else { vec![a, b] };
            return Some((op.to_string(), args));
        }
    }
    // Infix patterns: `<A> <infix> <B>`
    let infix_patterns: [(&str, &str); 10] = [
        (" shifted left by ", "i64.shl"),
        (" logically (unsigned) shifted right by ", "i64.shr"),
        (" unsigned right-shifted by ", "i64.shr"),
        (" combined via bitwise XOR with ", "i64.xor"),
        (" multiplied by ", "i64.mul"),
        (" scaled by ", "i64.mul"),
        (" decreased by ", "i64.sub"),
        (" minus ", "i64.sub"),
        (" plus ", "i64.add"),
        (" increased by ", "i64.add"),
    ];
    for (sep, op) in infix_patterns {
        if let Some((lhs_raw, rhs_raw)) = e.split_once(sep) {
            let rhs_clean = rhs_raw
                .trim_end_matches(" bit positions")
                .trim_end_matches(" bits")
                .trim();
            let a = resolve_spec_atom(lhs_raw, vars)?;
            let b = resolve_spec_atom(rhs_clean, vars)?;
            return Some((op.to_string(), vec![a, b]));
        }
    }
    None
}

fn parse_assign_clause(
    clause: &str,
    vars: &BTreeMap<String, String>,
) -> Option<(String, String, Vec<String>)> {
    let c = clause.trim().trim_end_matches('.');
    let prefixes = [
        ("Let ", " be "),
        ("let ", " be "),
        ("Set ", " equal to "),
        ("set ", " equal to "),
        ("Compute ", " as "),
        ("compute ", " as "),
        ("Form ", " as "),
        ("form ", " as "),
        ("Define ", " as "),
        ("define ", " as "),
    ];
    for (pfx, sep) in prefixes {
        if let Some(rest) = c.strip_prefix(pfx)
            && let Some((name, rhs)) = rest.split_once(sep)
        {
            let name = name.trim();
            let (op, args) = parse_rhs_op(rhs, vars)?;
            return Some((name.to_string(), op, args));
        }
    }
    None
}

fn parse_branch_clause(
    clause: &str,
    vars: &BTreeMap<String, String>,
    next_id: &mut usize,
    indent: &str,
) -> Option<String> {
    let c = clause.trim().trim_end_matches('.');
    if let Some((assign_part, take_part)) = c.split_once(", and take ") {
        let mut local_vars = vars.clone();
        let (vname, op, args) = parse_assign_clause(assign_part, &local_vars)?;
        let ssa_name = format!("%sp{}", *next_id);
        *next_id += 1;
        local_vars.insert(vname, ssa_name.clone());
        let yield_val = resolve_spec_atom(take_part.trim(), &local_vars)?;
        Some(format!(
            "{indent}{ssa_name} = {op} {}\n{indent}yield {yield_val}",
            args.join(", ")
        ))
    } else if let Some(rest) = c.strip_prefix("take ") {
        let yield_val = resolve_spec_atom(rest.trim(), vars)?;
        Some(format!("{indent}yield {yield_val}"))
    } else {
        None
    }
}

/// Deterministic 0-GPU English-spec-to-`noble-ssa/0` parser kill-control (`arm_0b_spec_parser`).
pub fn deterministic_spec_to_ssa(view: &Hw46PublicView<'_>) -> Option<String> {
    let body_text = view
        .spec_english_dev
        .split_once(": ")
        .map(|(_, rest)| rest)
        .unwrap_or(view.spec_english_dev);

    let mut vars: BTreeMap<String, String> = BTreeMap::new();
    for p in view.params {
        let bare = p.strip_prefix('%').unwrap_or(p);
        vars.insert(bare.to_string(), p.clone());
    }

    let mut lines: Vec<String> = Vec::new();
    lines.push(format!("{} {{", format_u3_signature(view)));
    let mut next_id = 0usize;
    let mut ret_var: Option<String> = None;

    for raw_sent in body_text.split(". ") {
        let sent = raw_sent.trim().trim_end_matches('.');
        if sent.is_empty() {
            continue;
        }
        // Return sentence
        if let Some(rest) = sent
            .strip_prefix("Produce ")
            .and_then(|r| r.strip_suffix(" as the function result"))
        {
            ret_var = resolve_spec_atom(rest, &vars);
            continue;
        }
        if let Some(rest) = sent.strip_prefix("The final answer is ") {
            ret_var = resolve_spec_atom(rest, &vars);
            continue;
        }
        if let Some(rest) = sent.strip_prefix("Finally, output ") {
            ret_var = resolve_spec_atom(rest, &vars);
            continue;
        }
        if let Some(rest) = sent.strip_prefix("Return ") {
            ret_var = resolve_spec_atom(rest, &vars);
            continue;
        }
        // Conditional `Select <dst> as follows: when <cond>, <then>; otherwise <else>`
        if let Some(rest) = sent.strip_prefix("Select ")
            && let Some((dst_name, cond_and_branches)) = rest.split_once(" as follows: when ")
            && let Some((then_full, else_part)) = cond_and_branches.split_once("; otherwise ")
            && let Some((cond_part, then_part)) = then_full.split_once(", ")
        {
            let (cmp_op, cmp_a, cmp_b) =
                if let Some((l, r)) = cond_part.split_once(" falls strictly below ") {
                    let r_clean = r.strip_suffix(" under signed comparison").unwrap_or(r);
                    (
                        "i64.lt",
                        resolve_spec_atom(l, &vars)?,
                        resolve_spec_atom(r_clean, &vars)?,
                    )
                } else if let Some((l, r)) = cond_part.split_once(" is strictly less than ") {
                    let r_clean = r.strip_suffix(" under signed comparison").unwrap_or(r);
                    (
                        "i64.lt",
                        resolve_spec_atom(l, &vars)?,
                        resolve_spec_atom(r_clean, &vars)?,
                    )
                } else if let Some((l, r)) = cond_part.split_once(" equals ") {
                    (
                        "i64.eq",
                        resolve_spec_atom(l, &vars)?,
                        resolve_spec_atom(r, &vars)?,
                    )
                } else if let Some((l, r)) = cond_part.split_once(" is equal to ") {
                    (
                        "i64.eq",
                        resolve_spec_atom(l, &vars)?,
                        resolve_spec_atom(r, &vars)?,
                    )
                } else {
                    return None;
                };
            let cond_ssa = format!("%sp{next_id}");
            next_id += 1;
            lines.push(format!("  {cond_ssa} = {cmp_op} {cmp_a}, {cmp_b}"));
            let then_body = parse_branch_clause(then_part, &vars, &mut next_id, "    ")?;
            let else_body = parse_branch_clause(else_part, &vars, &mut next_id, "    ")?;
            let sel_ssa = format!("%sp{next_id}");
            next_id += 1;
            lines.push(format!(
                "  {sel_ssa} = if {cond_ssa} {{\n{then_body}\n  }} else {{\n{else_body}\n  }}"
            ));
            vars.insert(dst_name.trim().to_string(), sel_ssa);
            continue;
        }
        // Regular assignment
        let (vname, op, args) = parse_assign_clause(sent, &vars)?;
        let ssa_name = format!("%sp{next_id}");
        next_id += 1;
        lines.push(format!("  {ssa_name} = {op} {}", args.join(", ")));
        vars.insert(vname, ssa_name);
    }

    let ret_operand = ret_var?;
    lines.push(format!("  ret {ret_operand}"));
    lines.push("}".to_string());
    Some(format!("{}\n", lines.join("\n")))
}

// ---------------------------------------------------------------------------
// Per-Attempt Audit Records, Failure Taxonomy & Harness Defect Guard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum U3FailureCategory {
    Solved,
    ExtractFail,
    CompileFail,
    PublicCheckFail,
    HiddenSpecFail,
}

#[derive(Debug, Clone, Serialize)]
pub struct U3AttemptRecord {
    pub attempt_idx: usize,
    pub model_label: String,
    pub prompt_mode: String,
    pub stop_reason: StopReason,
    pub prompt_tokens: usize,
    pub thought_tokens: usize,
    pub output_tokens: usize,
    pub wall_ms: f64,
    pub verify_ms: f64,
    pub public_passed: bool,
    pub public_matched_3: usize,
    pub category_public: U3FailureCategory,
    pub raw_output_preview: String,
    pub extracted_ssa_preview: String,
    pub public_diagnostic: String,
    #[serde(skip_serializing)]
    pub extracted_ssa_full: String,
    #[serde(skip_serializing)]
    pub alpha_blake3: String,
}

#[derive(Debug, Clone)]
pub struct U3ArmOutcome {
    pub arm_name: String,
    pub task_solved_128: Vec<bool>,
    pub solved_count: usize,
    pub raw_incremental_gpu_secs: f64,
    pub charged_qwen3_gpu_secs: f64,
    pub charged_inkling_gpu_secs: f64,
    pub charged_verify_secs: f64,
    pub charged_total_gpu_secs: f64,
    pub verified_tasks_per_gpu_sec: f64,
    pub harness_defect_void: bool,
    pub length_stop_rate: f64,
    pub extract_fail_share_of_failures: f64,
    pub summary_json: Value,
}

/// Evaluates ONE candidate output strictly against `&Hw46PublicView` (`3` public checks ONLY)
/// using live `noble-gpu-lower` as the SOLE syntax/SSA/affine/LLVM gate!
pub fn evaluate_u3_attempt_public(
    view: &Hw46PublicView<'_>,
    attempt_idx: usize,
    model_label: &str,
    prompt_mode: &str,
    comp: &U3Completion,
    lower_bin: &Path,
) -> Result<U3AttemptRecord> {
    let t_v = Instant::now();
    let raw_preview = utf8_safe_preview(&comp.raw_output, 1200);

    let (pub_pass, pub_matched, cat, diag, ssa_full, alpha_b3) =
        match extract_noble_ssa_u3(&comp.raw_output, view.fn_name) {
            None => (
                false,
                0usize,
                U3FailureCategory::ExtractFail,
                format!(
                    "No valid `fn {}` block found in output (output ONLY `noble-ssa/0` code).",
                    view.fn_name
                ),
                String::new(),
                String::new(),
            ),
            Some(cand_src) => {
                // SOLE SYNTAX GATE: live `noble-gpu-lower` (`lower-noble-ssa`)!
                let low = run_live_noble_compiler(lower_bin, &cand_src)?;
                if !low.ok || !low.affine_ok || !low.llvm_audit_ok {
                    let err_s = low
                        .error
                        .unwrap_or_else(|| "affine or LLVM provenance audit failed".into());
                    (
                        false,
                        0usize,
                        U3FailureCategory::CompileFail,
                        format!("noble-gpu-lower compile error: {err_s}"),
                        cand_src,
                        String::new(),
                    )
                } else if low.fn_name != view.fn_name {
                    (
                        false,
                        0usize,
                        U3FailureCategory::CompileFail,
                        format!(
                            "function name mismatch: expected `{}`, got `{}`",
                            view.fn_name, low.fn_name
                        ),
                        cand_src,
                        String::new(),
                    )
                } else {
                    match parse_ssa_for_eval(&cand_src) {
                        Err(e) => (
                            false,
                            0usize,
                            U3FailureCategory::CompileFail,
                            format!("post-compile evaluator error: {e}"),
                            cand_src,
                            low.alpha_blake3,
                        ),
                        Ok(prog) => {
                            if prog.params.len() != view.params.len() {
                                (
                                    false,
                                    0usize,
                                    U3FailureCategory::CompileFail,
                                    format!(
                                        "arity mismatch: expected {} params, got {}",
                                        view.params.len(),
                                        prog.params.len()
                                    ),
                                    cand_src,
                                    low.alpha_blake3,
                                )
                            } else {
                                let mut matched = 0usize;
                                let mut first_ce: Option<(Vec<i64>, i64, i64)> = None;
                                let mut eval_err: Option<String> = None;
                                for (inp, &exp) in
                                    view.public_inputs.iter().zip(view.public_expected.iter())
                                {
                                    match eval_ssa_program(&prog, inp) {
                                        Ok(got) => {
                                            if got == exp {
                                                matched += 1;
                                            } else if first_ce.is_none() {
                                                first_ce = Some((inp.clone(), exp, got));
                                            }
                                        }
                                        Err(e) => {
                                            eval_err = Some(e.to_string());
                                            break;
                                        }
                                    }
                                }
                                if let Some(ee) = eval_err {
                                    (
                                        false,
                                        0usize,
                                        U3FailureCategory::CompileFail,
                                        format!("runtime eval error: {ee}"),
                                        cand_src,
                                        low.alpha_blake3,
                                    )
                                } else if matched == U3_PUBLIC_CHECKS {
                                    (
                                        true,
                                        matched,
                                        U3FailureCategory::Solved,
                                        String::new(),
                                        cand_src,
                                        low.alpha_blake3,
                                    )
                                } else {
                                    let fb = if let Some((inp, exp, got)) = first_ce {
                                        let args: Vec<String> =
                                            inp.iter().map(ToString::to_string).collect();
                                        format!(
                                            "FAILED public check ({matched}/{U3_PUBLIC_CHECKS} matched): input ({}) -> expected {exp}, got {got}",
                                            args.join(", ")
                                        )
                                    } else {
                                        format!(
                                            "FAILED public check ({matched}/{U3_PUBLIC_CHECKS})"
                                        )
                                    };
                                    (
                                        false,
                                        matched,
                                        U3FailureCategory::PublicCheckFail,
                                        fb,
                                        cand_src,
                                        low.alpha_blake3,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        };

    let verify_ms = t_v.elapsed().as_secs_f64() * 1e3;
    let extracted_preview = utf8_safe_preview(&ssa_full, 1200);
    Ok(U3AttemptRecord {
        attempt_idx,
        model_label: model_label.to_string(),
        prompt_mode: prompt_mode.to_string(),
        stop_reason: comp.stop_reason,
        prompt_tokens: comp.prompt_tokens,
        thought_tokens: comp.thought_tokens,
        output_tokens: comp.output_tokens,
        wall_ms: comp.wall_ms,
        verify_ms,
        public_passed: pub_pass,
        public_matched_3: pub_matched,
        category_public: cat,
        raw_output_preview: raw_preview,
        extracted_ssa_preview: extracted_preview,
        public_diagnostic: diag,
        extracted_ssa_full: ssa_full,
        alpha_blake3: alpha_b3,
    })
}

/// Strictly post-hoc hidden 125-vector grading (called ONLY in `finalize_u3_arm`!).
fn grade_hidden_125_post_hoc(task: &Hw46TaskU3, cand_ssa: &str) -> (bool, usize) {
    let Ok(prog) = parse_ssa_for_eval(cand_ssa) else {
        return (false, 0);
    };
    let mut matched = 0usize;
    for (inp, &exp) in task.hidden_inputs.iter().zip(task.hidden_expected.iter()) {
        if let Ok(got) = eval_ssa_program(&prog, inp)
            && got == exp
        {
            matched += 1;
        }
    }
    (matched == task.hidden_inputs.len(), matched)
}

pub fn check_harness_hygiene(
    total_attempts: usize,
    length_stopped_attempts: usize,
    total_failed_tasks: usize,
    extract_fail_tasks: usize,
    is_llm_arm: bool,
) -> (bool, f64, f64) {
    let length_stop_rate = if total_attempts > 0 {
        (length_stopped_attempts as f64) / (total_attempts as f64)
    } else {
        0.0
    };
    let extract_fail_share = if total_failed_tasks > 0 {
        (extract_fail_tasks as f64) / (total_failed_tasks as f64)
    } else {
        0.0
    };
    let voided = is_llm_arm
        && (length_stop_rate > U3_VOID_LENGTH_STOP_MAX_RATE
            || (total_failed_tasks > 0 && extract_fail_share > U3_VOID_EXTRACT_FAIL_MAX_SHARE));
    (voided, length_stop_rate, extract_fail_share)
}

#[allow(clippy::too_many_arguments)]
fn finalize_u3_arm(
    arm_name: &str,
    description: &str,
    is_llm_arm: bool,
    tasks: &[Hw46TaskU3],
    task_attempts: &[Vec<U3AttemptRecord>],
    raw_incremental_gpu_secs: f64,
    charged_qwen3_gpu_secs: f64,
    charged_inkling_gpu_secs: f64,
    extra_meta: Option<Value>,
) -> U3ArmOutcome {
    let n = tasks.len();
    let mut task_solved_128 = vec![false; n];
    let mut solved_by_tier: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut solved_by_family: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut solved_if = 0usize;
    let mut total_if = 0usize;
    let mut solved_straight = 0usize;
    let mut total_straight = 0usize;
    let mut solved_att1 = 0usize;
    let mut solved_att2 = 0usize;
    let mut fail_extract = 0usize;
    let mut fail_compile = 0usize;
    let mut fail_public = 0usize;
    let mut fail_hidden = 0usize;
    let mut total_attempts = 0usize;
    let mut length_stopped_attempts = 0usize;
    let mut charged_verify_secs = 0.0_f64;
    let mut e2e_ms_vec = Vec::with_capacity(n);
    let mut per_example = Vec::with_capacity(n);

    for (idx, tk) in tasks.iter().enumerate() {
        let attempts = &task_attempts[idx];
        total_attempts += attempts.len();
        for a in attempts {
            if a.stop_reason == StopReason::Length {
                length_stopped_attempts += 1;
            }
            charged_verify_secs += a.verify_ms / 1e3;
        }
        let e2e_ms: f64 = attempts.iter().map(|a| a.wall_ms + a.verify_ms).sum();
        e2e_ms_vec.push(e2e_ms);

        let last = attempts.last().expect("at least one attempt per task");
        let (solved, final_cat, hidden_matched) = if last.public_passed {
            let (h_ok, h_m) = grade_hidden_125_post_hoc(tk, &last.extracted_ssa_full);
            if h_ok {
                (true, U3FailureCategory::Solved, h_m)
            } else {
                (false, U3FailureCategory::HiddenSpecFail, h_m)
            }
        } else {
            (false, last.category_public, 0usize)
        };

        task_solved_128[idx] = solved;
        let t_ent = solved_by_tier
            .entry(format!("T{}", tk.tier))
            .or_insert((0, 0));
        t_ent.1 += 1;
        let f_ent = solved_by_family
            .entry(tk.family_tag.clone())
            .or_insert((0, 0));
        f_ent.1 += 1;
        if tk.has_structured_if {
            total_if += 1;
        } else {
            total_straight += 1;
        }
        if solved {
            t_ent.0 += 1;
            f_ent.0 += 1;
            if tk.has_structured_if {
                solved_if += 1;
            } else {
                solved_straight += 1;
            }
            if attempts.len() == 1 {
                solved_att1 += 1;
            } else {
                solved_att2 += 1;
            }
        } else {
            match final_cat {
                U3FailureCategory::ExtractFail => fail_extract += 1,
                U3FailureCategory::CompileFail => fail_compile += 1,
                U3FailureCategory::PublicCheckFail => fail_public += 1,
                U3FailureCategory::HiddenSpecFail => fail_hidden += 1,
                U3FailureCategory::Solved => unreachable!(),
            }
        }

        per_example.push(json!({
            "id": tk.id,
            "tier": tk.tier,
            "family_tag": tk.family_tag,
            "has_structured_if": tk.has_structured_if,
            "ref_op_count": tk.ref_op_count,
            "attempts_used": attempts.len(),
            "final_category": final_cat,
            "solved_all_128": solved,
            "public_matched_3": last.public_matched_3,
            "hidden_matched_125": hidden_matched,
            "alpha_blake3": last.alpha_blake3,
            "e2e_ms": e2e_ms,
            "attempts": attempts,
        }));
    }

    let solved_count = task_solved_128.iter().filter(|&&b| b).count();
    let total_failed = n - solved_count;
    let (harness_defect_void, length_stop_rate, extract_fail_share) = check_harness_hygiene(
        total_attempts,
        length_stopped_attempts,
        total_failed,
        fail_extract,
        is_llm_arm,
    );

    let charged_total_gpu_secs = charged_qwen3_gpu_secs + charged_inkling_gpu_secs;
    let verified_tasks_per_gpu_sec = if charged_total_gpu_secs > 1e-9 {
        (solved_count as f64) / charged_total_gpu_secs
    } else {
        0.0
    };

    let tier_json: BTreeMap<String, Value> = solved_by_tier
        .iter()
        .map(|(k, &(s, t))| (k.clone(), json!({ "solved": s, "total": t })))
        .collect();
    let fam_json: BTreeMap<String, Value> = solved_by_family
        .iter()
        .map(|(k, &(s, t))| (k.clone(), json!({ "solved": s, "total": t })))
        .collect();

    let summary_json = json!({
        "arm_name": arm_name,
        "description": description,
        "is_llm_arm": is_llm_arm,
        "n_tasks": n,
        "solved_tasks_128": solved_count,
        "solved_rate": (solved_count as f64) / (n.max(1) as f64),
        "solved_by_attempt": {
            "attempt_1": solved_att1,
            "attempt_2": solved_att2,
        },
        "solved_by_tier": tier_json,
        "solved_by_family": fam_json,
        "solved_structured_if": { "solved": solved_if, "total": total_if },
        "solved_straight_line": { "solved": solved_straight, "total": total_straight },
        "failure_taxonomy_final": {
            "extract_fail": fail_extract,
            "compile_fail": fail_compile,
            "public_check_fail": fail_public,
            "hidden_spec_fail": fail_hidden,
            "total_failed": total_failed,
        },
        "harness_hygiene": {
            "total_attempts": total_attempts,
            "length_stopped_attempts": length_stopped_attempts,
            "length_stop_rate": length_stop_rate,
            "extract_fail_share_of_failures": extract_fail_share,
            "harness_defect_void": harness_defect_void,
            "status": if harness_defect_void { "VOID_HARNESS_DEFECT" } else { "CLEAN" },
        },
        "compute_and_efficiency": {
            "raw_incremental_gpu_secs": raw_incremental_gpu_secs,
            "charged_qwen3_gpu_secs": charged_qwen3_gpu_secs,
            "charged_inkling_gpu_secs": charged_inkling_gpu_secs,
            "charged_total_gpu_secs": charged_total_gpu_secs,
            "charged_verify_secs": charged_verify_secs,
            "verified_tasks_per_gpu_sec": verified_tasks_per_gpu_sec,
            "mean_e2e_ms": e2e_ms_vec.iter().sum::<f64>() / (n.max(1) as f64),
            "p95_e2e_ms": percentile_f64(&e2e_ms_vec, 0.95),
        },
        "extra_meta": extra_meta,
        "per_example": per_example,
    });

    U3ArmOutcome {
        arm_name: arm_name.to_string(),
        task_solved_128,
        solved_count,
        raw_incremental_gpu_secs,
        charged_qwen3_gpu_secs,
        charged_inkling_gpu_secs,
        charged_verify_secs,
        charged_total_gpu_secs,
        verified_tasks_per_gpu_sec,
        harness_defect_void,
        length_stop_rate,
        extract_fail_share_of_failures: extract_fail_share,
        summary_json,
    }
}

// ---------------------------------------------------------------------------
// 0-GPU Kill-Controls (`arm_0a_cpu_enum_60s` & `arm_0b_spec_parser`)
// ---------------------------------------------------------------------------

pub fn run_arm_0a_cpu_enum_60s(
    tasks: &[Hw46TaskU3],
    lower_bin: &Path,
    budget_ms: u64,
    threads: usize,
) -> Result<U3ArmOutcome> {
    let t_all = Instant::now();
    let n = tasks.len();
    let results: Mutex<Vec<Option<(String, f64, usize, bool)>>> = Mutex::new(vec![None; n]);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let workers = threads.clamp(1, n.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                if first_err.lock().map(|g| g.is_some()).unwrap_or(true) {
                    break;
                }
                let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if idx >= n {
                    break;
                }
                // STRICT FIREWALL: pass ONLY `Hw46PublicView` (`3` public checks!)
                let view = tasks[idx].public_view();
                let res = (|| -> Result<(String, f64, usize, bool)> {
                    let t0 = Instant::now();
                    let req = json!({
                        "mode": "crossover-search",
                        "fn_name": view.fn_name,
                        "param_names": view.params,
                        "test_inputs": view.public_inputs,
                        "expected_outputs": view.public_expected,
                        "constants": U3_ENUM_DEFAULT_CONSTANTS,
                        "ops": U3_ALLOWED_OPS,
                        "search_mode": "unguided",
                        "budget_ms": budget_ms,
                        "max_nodes": 30_000_000usize,
                        "max_heap": 10_000_000usize,
                    });
                    let payload = serde_json::to_vec(&req)?;
                    let mut child = Command::new(lower_bin)
                        .stdin(Stdio::piped())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .spawn()
                        .context("spawn noble-gpu-lower crossover-search")?;
                    if let Some(mut stdin) = child.stdin.take() {
                        stdin.write_all(&payload)?;
                    }
                    let out = child.wait_with_output()?;
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    if !out.status.success() {
                        return Ok((String::new(), ms, 0, true));
                    }
                    let resp: Value = serde_json::from_slice(&out.stdout)?;
                    let ssa = resp["ssa_source"].as_str().unwrap_or("").to_string();
                    let nodes = resp["nodes_popped"].as_u64().unwrap_or(0) as usize;
                    let timeout = resp["timeout"].as_bool().unwrap_or(false);
                    Ok((ssa, ms, nodes, timeout))
                })();
                match res {
                    Ok(v) => {
                        if let Ok(mut g) = results.lock() {
                            g[idx] = Some(v);
                        }
                    }
                    Err(e) => {
                        if let Ok(mut g) = first_err.lock()
                            && g.is_none()
                        {
                            *g = Some(e);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some(e) = first_err.into_inner().ok().flatten() {
        return Err(e);
    }
    let enum_outs: Vec<(String, f64, usize, bool)> = results
        .into_inner()
        .map_err(|_| anyhow::anyhow!("cpu enum mutex poisoned"))?
        .into_iter()
        .map(|o| o.expect("missing cpu enum output"))
        .collect();

    let mut attempts: Vec<Vec<U3AttemptRecord>> = Vec::with_capacity(n);
    let mut total_nodes = 0usize;
    let mut total_timeouts = 0usize;
    let mut total_cpu_task_secs = 0.0_f64;

    for (idx, (ssa, ms, nodes, timeout)) in enum_outs.into_iter().enumerate() {
        total_nodes += nodes;
        if timeout {
            total_timeouts += 1;
        }
        total_cpu_task_secs += ms / 1e3;
        let view = tasks[idx].public_view();
        let comp = U3Completion {
            raw_output: ssa,
            stop_reason: StopReason::Eos,
            thought_tokens: 0,
            output_tokens: 0,
            prompt_tokens: 0,
            wall_ms: ms,
        };
        let rec = evaluate_u3_attempt_public(
            &view,
            1,
            "cpu_enum_60s",
            "public_3_checks_only",
            &comp,
            lower_bin,
        )?;
        attempts.push(vec![rec]);
    }

    let wall_secs = t_all.elapsed().as_secs_f64();
    let nodes_per_sec = if total_cpu_task_secs > 1e-9 {
        (total_nodes as f64) / total_cpu_task_secs
    } else {
        0.0
    };
    Ok(finalize_u3_arm(
        "arm_0a_cpu_enum_60s",
        "0-GPU kill-control: 60s/task unguided CPU enumerator (noble-gpu-lower crossover-search on 3 public checks ONLY)",
        false,
        tasks,
        &attempts,
        0.0,
        0.0,
        0.0,
        Some(json!({
            "budget_ms_per_task": budget_ms,
            "worker_threads": workers,
            "cpu_wall_secs": wall_secs,
            "total_cpu_core_secs": total_cpu_task_secs,
            "total_nodes_popped": total_nodes,
            "nodes_per_cpu_sec": nodes_per_sec,
            "timeouts": total_timeouts,
        })),
    ))
}

pub fn run_arm_0b_spec_parser(tasks: &[Hw46TaskU3], lower_bin: &Path) -> Result<U3ArmOutcome> {
    let t0 = Instant::now();
    let mut attempts: Vec<Vec<U3AttemptRecord>> = Vec::with_capacity(tasks.len());
    for tk in tasks {
        let view = tk.public_view();
        let t_one = Instant::now();
        let ssa = deterministic_spec_to_ssa(&view).unwrap_or_default();
        let ms = t_one.elapsed().as_secs_f64() * 1e3;
        let comp = U3Completion {
            raw_output: ssa,
            stop_reason: StopReason::Eos,
            thought_tokens: 0,
            output_tokens: 0,
            prompt_tokens: 0,
            wall_ms: ms,
        };
        let rec = evaluate_u3_attempt_public(
            &view,
            1,
            "deterministic_spec_parser",
            "spec_english_only",
            &comp,
            lower_bin,
        )?;
        attempts.push(vec![rec]);
    }
    let wall_secs = t0.elapsed().as_secs_f64();
    Ok(finalize_u3_arm(
        "arm_0b_spec_parser",
        "0-GPU kill-control: deterministic rule-based English-spec-to-noble-ssa/0 parser (0 LLM calls, 0 GPU)",
        false,
        tasks,
        &attempts,
        0.0,
        0.0,
        0.0,
        Some(json!({ "cpu_wall_secs": wall_secs })),
    ))
}

// ---------------------------------------------------------------------------
// Pairwise Exact McNemar & Pre-Registered Verdicts (`u3_verdicts`)
// ---------------------------------------------------------------------------

pub fn build_u3_paired_comparison(
    a: &U3ArmOutcome,
    b: &U3ArmOutcome,
    family_ids: &[String],
) -> Value {
    let task_mc = paired_mcnemar_report(
        &a.arm_name,
        &a.task_solved_128,
        &b.arm_name,
        &b.task_solved_128,
    );
    let cluster_mc = paired_cluster_mcnemar_report(
        &a.arm_name,
        &a.task_solved_128,
        &b.arm_name,
        &b.task_solved_128,
        family_ids,
    );
    json!({
        "arm_a": a.arm_name,
        "arm_b": b.arm_name,
        "arm_a_solved_128": a.solved_count,
        "arm_b_solved_128": b.solved_count,
        "delta_b_minus_a": (b.solved_count as i64) - (a.solved_count as i64),
        "arm_a_charged_gpu_secs": a.charged_total_gpu_secs,
        "arm_b_charged_gpu_secs": b.charged_total_gpu_secs,
        "arm_a_tasks_per_gpu_sec": a.verified_tasks_per_gpu_sec,
        "arm_b_tasks_per_gpu_sec": b.verified_tasks_per_gpu_sec,
        "task_level_mcnemar": task_mc,
        "family_cluster_mcnemar": cluster_mc,
    })
}

pub fn compute_cegis_verdict(
    a2_fresh: &U3ArmOutcome,
    a2_ce: &U3ArmOutcome,
) -> (String, Value) {
    let mc = paired_mcnemar_report(
        &a2_fresh.arm_name,
        &a2_fresh.task_solved_128,
        &a2_ce.arm_name,
        &a2_ce.task_solved_128,
    );
    let p2 = mc["exact_mcnemar_two_sided_p"].as_f64().unwrap_or(1.0);
    let delta = (a2_ce.solved_count as i64) - (a2_fresh.solved_count as i64);
    let eff_ok = a2_ce.verified_tasks_per_gpu_sec >= a2_fresh.verified_tasks_per_gpu_sec;
    let voided = a2_fresh.harness_defect_void || a2_ce.harness_defect_void;
    let verdict = if voided {
        "VOID_HARNESS_DEFECT"
    } else if delta >= 6 && p2 <= 0.01 && eff_ok {
        "KEEP_CEGIS_FEEDBACK"
    } else {
        "USE_SIMPLE_THINK_RETRY"
    };
    (
        verdict.to_string(),
        json!({
            "verdict": verdict,
            "a2_draft_plus_ce_solved": a2_ce.solved_count,
            "a2_fresh_think_retry_solved": a2_fresh.solved_count,
            "delta_ce_minus_fresh": delta,
            "exact_mcnemar_p2": p2,
            "ce_tasks_per_gpu_sec": a2_ce.verified_tasks_per_gpu_sec,
            "fresh_tasks_per_gpu_sec": a2_fresh.verified_tasks_per_gpu_sec,
            "efficiency_clause_pass": eff_ok,
            "harness_voided": voided,
            "rule": "KEEP_CEGIS_FEEDBACK iff delta >= +6/64, p_2 <= 0.01, AND verified_tasks_per_gpu_sec >= a2_fresh_think_retry (and neither arm VOID_HARNESS_DEFECT); else USE_SIMPLE_THINK_RETRY",
        }),
    )
}

pub fn compute_hetero_verdict(
    hetero_ce: &U3ArmOutcome,
    hetero_cascade: &U3ArmOutcome,
    best_solo_2att: &U3ArmOutcome,
) -> (String, Value) {
    let mc_casc = paired_mcnemar_report(
        &hetero_cascade.arm_name,
        &hetero_cascade.task_solved_128,
        &hetero_ce.arm_name,
        &hetero_ce.task_solved_128,
    );
    let mc_solo = paired_mcnemar_report(
        &best_solo_2att.arm_name,
        &best_solo_2att.task_solved_128,
        &hetero_ce.arm_name,
        &hetero_ce.task_solved_128,
    );
    let p2_casc = mc_casc["exact_mcnemar_two_sided_p"].as_f64().unwrap_or(1.0);
    let p2_solo = mc_solo["exact_mcnemar_two_sided_p"].as_f64().unwrap_or(1.0);
    let d_casc = (hetero_ce.solved_count as i64) - (hetero_cascade.solved_count as i64);
    let d_solo = (hetero_ce.solved_count as i64) - (best_solo_2att.solved_count as i64);
    let voided = hetero_ce.harness_defect_void
        || hetero_cascade.harness_defect_void
        || best_solo_2att.harness_defect_void;
    let verdict = if voided {
        "VOID_HARNESS_DEFECT"
    } else if d_casc >= 4 && p2_casc <= 0.05 && d_solo >= 4 && p2_solo <= 0.05 {
        "KEEP_HETERO_HANDOFF"
    } else {
        "USE_SOLO_OR_CASCADE"
    };
    (
        verdict.to_string(),
        json!({
            "verdict": verdict,
            "hetero_draft_ce_handoff_solved": hetero_ce.solved_count,
            "hetero_no_handoff_cascade_solved": hetero_cascade.solved_count,
            "best_solo_2att_arm": best_solo_2att.arm_name,
            "best_solo_2att_solved": best_solo_2att.solved_count,
            "delta_vs_cascade": d_casc,
            "p2_vs_cascade": p2_casc,
            "delta_vs_best_solo": d_solo,
            "p2_vs_best_solo": p2_solo,
            "harness_voided": voided,
            "rule": "KEEP_HETERO_HANDOFF iff hetero_draft_ce_handoff beats BOTH best solo 2-attempt arm AND hetero_no_handoff_cascade by >= +4/64 (p_2 <= 0.05) at equal attempts (and not voided); else USE_SOLO_OR_CASCADE",
        }),
    )
}

// ---------------------------------------------------------------------------
// Main Live Runner (`run_hw46_unified_attrib_u3`)
// ---------------------------------------------------------------------------

pub fn run_hw46_unified_attrib_u3(cfg: &Hw46UnifiedAttribU3Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(hw46_unified_attrib_u3_disabled_report());
    }
    assert_writable_u3_evidence_path(&cfg.out_path)?;

    let corpus_path = cfg
        .hw46_corpus_json
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--hw46-corpus-json is required"))?;
    let lower_bin = cfg
        .noble_gpu_lower_bin
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--noble-gpu-lower-bin is required"))?;
    if !lower_bin.exists() {
        bail!("noble-gpu-lower binary not found at `{}`", lower_bin.display());
    }

    let (tasks, corpus_sha256) = load_hw46_u3_64_tasks(corpus_path, cfg.seed, cfg.smoke_limit)?;
    let n = tasks.len();
    let family_ids: Vec<String> = tasks.iter().map(|t| t.family_tag.clone()).collect();
    let oracle_audit = verify_u3_reference_oracles(&tasks, lower_bin)?;

    eprintln!(
        "[wave-u3] Verified {n} hw46 T3-T5 reference oracles via live noble-gpu-lower (corpus sha256={})",
        &corpus_sha256[..12]
    );

    if cfg.pre_gpu_only {
        let arm_0b = run_arm_0b_spec_parser(&tasks, lower_bin)?;
        let report = sort_json_value(&json!({
            "format": WAVE_U3_FORMAT,
            "status": "pre_gpu_verified",
            "rsilab_commit": cfg.rsilab_commit,
            "noble_commit": cfg.noble_commit,
            "corpus_sha256": corpus_sha256,
            "campaign_alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "python_in_inference_or_training": false,
            "noble_repo_writes": 0,
            "oracle_audit": oracle_audit,
            "arm_0b_spec_parser_pre_gpu": arm_0b.summary_json,
        }));
        let serialized = serde_json::to_string_pretty(&report)?;
        assert_no_u3_host_or_ip_leaks(&serialized)?;
        return Ok(report);
    }

    #[cfg(not(feature = "cuda"))]
    {
        bail!("Wave U3 live GPU execution requires compiling rsi-runner with `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let qwen3_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU run"))?;
        let llama_url = cfg
            .llama_url
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--llama-url is required for live GPU run"))?;

        // Phase 0: 0-GPU Kill-Controls FIRST (0.0 GPU-s)
        eprintln!("[wave-u3] Phase 0: running 0-GPU kill-controls (arm_0b_spec_parser + arm_0a_cpu_enum_60s)...");
        let arm_0b = run_arm_0b_spec_parser(&tasks, lower_bin)?;
        eprintln!(
            "[wave-u3] arm_0b_spec_parser: {}/{n}",
            arm_0b.solved_count
        );
        let arm_0a = run_arm_0a_cpu_enum_60s(
            &tasks,
            lower_bin,
            cfg.cpu_enum_budget_ms,
            cfg.cpu_enum_threads,
        )?;
        eprintln!(
            "[wave-u3] arm_0a_cpu_enum_60s: {}/{n}",
            arm_0a.solved_count
        );

        // Start strict GPU wall-clock timer (fail-closed bail! at 1,620s < 1,650s < 1,800s)
        let gpu_t0 = Instant::now();

        // Phase 1: Live CUDA `Qwen3-8B` (`8.19B` dense BF16, `swarm-cuda`)
        eprintln!("[wave-u3] Phase 1: loading Qwen3-8B on CUDA (swarm-cuda)...");
        let gpu_engine = SwarmGpuEngine::new(BackendMode::Cuda)
            .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine CUDA: {e}"))?;
        let mut qwen = ResidentQwen3Encoder::load_safetensors_dir(
            &gpu_engine,
            qwen3_dir,
            cfg.max_qwen3_layers,
        )
        .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
        qwen.load_lm_head(qwen3_dir)
            .map_err(|e| anyhow::anyhow!("load Qwen3 lm_head: {e}"))?;
        let qwen_stop_ids = qwen3_stop_token_ids(&qwen);

        // Tokenization survival check on task 0
        let init_prompts: Vec<String> = tasks
            .iter()
            .map(|t| build_u3_initial_prompt(&t.public_view()))
            .collect();
        let qwen_tok_len_0 = qwen3_verify_prompt_tokenization(
            &qwen,
            &format_qwen3_stage1_think(U3_SYSTEM_PROMPT, &init_prompts[0]),
            &tasks[0].spec_english_dev,
        )?;
        eprintln!("[wave-u3] Qwen3-8B tokenization survival PASS (task0 prompt={qwen_tok_len_0} toks)");

        // 1A. qwen3_a1_nothink
        let (q_nt_comps, q_nt_secs) = qwen3_complete_batch_timed(
            &mut qwen,
            &qwen_stop_ids,
            U3_SYSTEM_PROMPT,
            &init_prompts,
            None,
            cfg.max_code_tokens,
            cfg.qwen3_batch_size,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "qwen3_a1_nothink",
        )?;
        let q_nt_atts: Vec<Vec<U3AttemptRecord>> = q_nt_comps
            .iter()
            .enumerate()
            .map(|(i, c)| {
                Ok(vec![evaluate_u3_attempt_public(
                    &tasks[i].public_view(),
                    1,
                    "qwen3-8b",
                    "a1_nothink",
                    c,
                    lower_bin,
                )?])
            })
            .collect::<Result<Vec<_>>>()?;
        let arm_q_nt = finalize_u3_arm(
            "qwen3_a1_nothink",
            "Qwen3-8B (8.19B dense) Attempt 1, thinking OFF, unified prompt",
            true,
            &tasks,
            &q_nt_atts,
            q_nt_secs,
            q_nt_secs,
            0.0,
            None,
        );
        eprintln!(
            "[wave-u3] qwen3_a1_nothink: {}/{n} ({:.1}s, len_stop={:.1}%, ext_share={:.1}%)",
            arm_q_nt.solved_count,
            q_nt_secs,
            arm_q_nt.length_stop_rate * 100.0,
            arm_q_nt.extract_fail_share_of_failures * 100.0
        );

        // 1B. qwen3_a1_think (deterministic Attempt 1 reused identically across all qwen3_a2_* & hetero_*)
        let (q_th_comps, q_th_secs) = qwen3_complete_batch_timed(
            &mut qwen,
            &qwen_stop_ids,
            U3_SYSTEM_PROMPT,
            &init_prompts,
            Some(cfg.max_think_tokens),
            cfg.max_code_tokens,
            cfg.qwen3_batch_size,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "qwen3_a1_think",
        )?;
        let q_th_rec: Vec<U3AttemptRecord> = q_th_comps
            .iter()
            .enumerate()
            .map(|(i, c)| {
                evaluate_u3_attempt_public(
                    &tasks[i].public_view(),
                    1,
                    "qwen3-8b",
                    "a1_think",
                    c,
                    lower_bin,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let q_th_atts: Vec<Vec<U3AttemptRecord>> = q_th_rec.iter().cloned().map(|r| vec![r]).collect();
        let arm_q_th = finalize_u3_arm(
            "qwen3_a1_think",
            "Qwen3-8B (8.19B dense) Attempt 1, thinking ON (160 think / 256 code), unified prompt",
            true,
            &tasks,
            &q_th_atts,
            q_th_secs,
            q_th_secs,
            0.0,
            None,
        );
        let q_fail_idx: Vec<usize> = q_th_rec
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (!r.public_passed).then_some(i))
            .collect();
        eprintln!(
            "[wave-u3] qwen3_a1_think: {}/{n} (pub_fail={}, {:.1}s, len_stop={:.1}%)",
            arm_q_th.solved_count,
            q_fail_idx.len(),
            q_th_secs,
            arm_q_th.length_stop_rate * 100.0
        );

        // 1C. qwen3_a2_fresh_think_retry
        let q_fresh_prompts: Vec<String> = q_fail_idx
            .iter()
            .map(|&i| build_u3_fresh_retry_prompt(&tasks[i].public_view()))
            .collect();
        let (q_fresh_comps, q_fresh_secs) = qwen3_complete_batch_timed(
            &mut qwen,
            &qwen_stop_ids,
            U3_SYSTEM_PROMPT,
            &q_fresh_prompts,
            Some(cfg.max_think_tokens),
            cfg.max_code_tokens,
            cfg.qwen3_batch_size,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "qwen3_a2_fresh_think_retry",
        )?;
        let mut q_fresh_atts = q_th_atts.clone();
        for (pos, &i) in q_fail_idx.iter().enumerate() {
            q_fresh_atts[i].push(evaluate_u3_attempt_public(
                &tasks[i].public_view(),
                2,
                "qwen3-8b",
                "a2_fresh_think_retry",
                &q_fresh_comps[pos],
                lower_bin,
            )?);
        }
        let arm_q_fresh = finalize_u3_arm(
            "qwen3_a2_fresh_think_retry",
            "Qwen3-8B: a1_think -> on public fail, Attempt 2 thinking ON from scratch (NO prior draft, NO feedback)",
            true,
            &tasks,
            &q_fresh_atts,
            q_fresh_secs,
            q_th_secs + q_fresh_secs,
            0.0,
            None,
        );
        eprintln!(
            "[wave-u3] qwen3_a2_fresh_think_retry: {}/{n} (+{:.1}s)",
            arm_q_fresh.solved_count, q_fresh_secs
        );

        // 1D. qwen3_a2_draft_only
        let q_draft_prompts: Vec<String> = q_fail_idx
            .iter()
            .map(|&i| {
                let draft = if q_th_rec[i].extracted_ssa_full.is_empty() {
                    q_th_rec[i].raw_output_preview.as_str()
                } else {
                    q_th_rec[i].extracted_ssa_full.as_str()
                };
                build_u3_draft_only_prompt(&tasks[i].public_view(), draft)
            })
            .collect();
        let (q_draft_comps, q_draft_secs) = qwen3_complete_batch_timed(
            &mut qwen,
            &qwen_stop_ids,
            U3_SYSTEM_PROMPT,
            &q_draft_prompts,
            Some(cfg.max_think_tokens),
            cfg.max_code_tokens,
            cfg.qwen3_batch_size,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "qwen3_a2_draft_only",
        )?;
        let mut q_draft_atts = q_th_atts.clone();
        for (pos, &i) in q_fail_idx.iter().enumerate() {
            q_draft_atts[i].push(evaluate_u3_attempt_public(
                &tasks[i].public_view(),
                2,
                "qwen3-8b",
                "a2_draft_only",
                &q_draft_comps[pos],
                lower_bin,
            )?);
        }
        let arm_q_draft = finalize_u3_arm(
            "qwen3_a2_draft_only",
            "Qwen3-8B: a1_think -> on public fail, Attempt 2 thinking ON with prior draft + generic fail notice (NO diagnostic/CE)",
            true,
            &tasks,
            &q_draft_atts,
            q_draft_secs,
            q_th_secs + q_draft_secs,
            0.0,
            None,
        );
        eprintln!(
            "[wave-u3] qwen3_a2_draft_only: {}/{n} (+{:.1}s)",
            arm_q_draft.solved_count, q_draft_secs
        );

        // 1E. qwen3_a2_draft_plus_ce
        let q_ce_prompts: Vec<String> = q_fail_idx
            .iter()
            .map(|&i| {
                let draft = if q_th_rec[i].extracted_ssa_full.is_empty() {
                    q_th_rec[i].raw_output_preview.as_str()
                } else {
                    q_th_rec[i].extracted_ssa_full.as_str()
                };
                build_u3_draft_plus_ce_prompt(
                    &tasks[i].public_view(),
                    draft,
                    &q_th_rec[i].public_diagnostic,
                )
            })
            .collect();
        let (q_ce_comps, q_ce_secs) = qwen3_complete_batch_timed(
            &mut qwen,
            &qwen_stop_ids,
            U3_SYSTEM_PROMPT,
            &q_ce_prompts,
            Some(cfg.max_think_tokens),
            cfg.max_code_tokens,
            cfg.qwen3_batch_size,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "qwen3_a2_draft_plus_ce",
        )?;
        let mut q_ce_atts = q_th_atts.clone();
        for (pos, &i) in q_fail_idx.iter().enumerate() {
            q_ce_atts[i].push(evaluate_u3_attempt_public(
                &tasks[i].public_view(),
                2,
                "qwen3-8b",
                "a2_draft_plus_ce",
                &q_ce_comps[pos],
                lower_bin,
            )?);
        }
        let arm_q_ce = finalize_u3_arm(
            "qwen3_a2_draft_plus_ce",
            "Qwen3-8B: a1_think -> on public fail, Attempt 2 thinking ON with prior draft + exact public compiler diagnostic or CE",
            true,
            &tasks,
            &q_ce_atts,
            q_ce_secs,
            q_th_secs + q_ce_secs,
            0.0,
            None,
        );
        eprintln!(
            "[wave-u3] qwen3_a2_draft_plus_ce: {}/{n} (+{:.1}s, gpu_elapsed={:.1}s)",
            arm_q_ce.solved_count,
            q_ce_secs,
            gpu_t0.elapsed().as_secs_f64()
        );

        // Drop Qwen3-8B cleanly before Inkling-2-Mini phase to free VRAM cleanly
        drop(qwen);
        drop(gpu_engine);

        // Phase 2: Live `Inkling-2-Mini` (`26.4B` total / `3.4B` active MoE, mainline `llama-server`)
        eprintln!("[wave-u3] Phase 2: connecting Inkling-2-Mini llama-server...");
        let inkling = U3InklingClient::from_url(llama_url)?;
        let ink_tok_len_0 = inkling.verify_prompt_tokenization(
            &format_inkling_stage1_think(U3_SYSTEM_PROMPT, &init_prompts[0]),
            &tasks[0].spec_english_dev,
        )?;
        eprintln!("[wave-u3] Inkling-2-Mini tokenization survival PASS (task0 prompt={ink_tok_len_0} toks)");

        // 2A. inkling_a1_nothink
        let (i_nt_comps, i_nt_secs) = inkling.complete_batch_parallel_timed(
            U3_SYSTEM_PROMPT,
            &init_prompts,
            None,
            cfg.max_code_tokens,
            cfg.inkling_slots,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "inkling_a1_nothink",
        )?;
        let i_nt_atts: Vec<Vec<U3AttemptRecord>> = i_nt_comps
            .iter()
            .enumerate()
            .map(|(i, c)| {
                Ok(vec![evaluate_u3_attempt_public(
                    &tasks[i].public_view(),
                    1,
                    "inkling-2-mini",
                    "a1_nothink",
                    c,
                    lower_bin,
                )?])
            })
            .collect::<Result<Vec<_>>>()?;
        let arm_i_nt = finalize_u3_arm(
            "inkling_a1_nothink",
            "Inkling-2-Mini (26.4B total / 3.4B active MoE) Attempt 1, thinking OFF, unified prompt",
            true,
            &tasks,
            &i_nt_atts,
            i_nt_secs,
            0.0,
            i_nt_secs,
            None,
        );
        eprintln!(
            "[wave-u3] inkling_a1_nothink: {}/{n} ({:.1}s, len_stop={:.1}%)",
            arm_i_nt.solved_count,
            i_nt_secs,
            arm_i_nt.length_stop_rate * 100.0
        );

        // 2B. inkling_a1_think (deterministic Attempt 1 reused across inkling_a2_* & hetero_no_handoff_cascade)
        let (i_th_comps, i_th_secs) = inkling.complete_batch_parallel_timed(
            U3_SYSTEM_PROMPT,
            &init_prompts,
            Some(cfg.max_think_tokens),
            cfg.max_code_tokens,
            cfg.inkling_slots,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "inkling_a1_think",
        )?;
        let i_th_rec: Vec<U3AttemptRecord> = i_th_comps
            .iter()
            .enumerate()
            .map(|(i, c)| {
                evaluate_u3_attempt_public(
                    &tasks[i].public_view(),
                    1,
                    "inkling-2-mini",
                    "a1_think",
                    c,
                    lower_bin,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let i_th_atts: Vec<Vec<U3AttemptRecord>> = i_th_rec.iter().cloned().map(|r| vec![r]).collect();
        let arm_i_th = finalize_u3_arm(
            "inkling_a1_think",
            "Inkling-2-Mini (26.4B/3.4B active) Attempt 1, thinking ON (160 think / 256 code), unified prompt",
            true,
            &tasks,
            &i_th_atts,
            i_th_secs,
            0.0,
            i_th_secs,
            None,
        );
        let i_fail_idx: Vec<usize> = i_th_rec
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (!r.public_passed).then_some(i))
            .collect();
        eprintln!(
            "[wave-u3] inkling_a1_think: {}/{n} (pub_fail={}, {:.1}s, len_stop={:.1}%)",
            arm_i_th.solved_count,
            i_fail_idx.len(),
            i_th_secs,
            arm_i_th.length_stop_rate * 100.0
        );

        // 2C. inkling_a2_fresh_think_retry
        let i_fresh_prompts: Vec<String> = i_fail_idx
            .iter()
            .map(|&i| build_u3_fresh_retry_prompt(&tasks[i].public_view()))
            .collect();
        let (i_fresh_comps, i_fresh_secs) = inkling.complete_batch_parallel_timed(
            U3_SYSTEM_PROMPT,
            &i_fresh_prompts,
            Some(cfg.max_think_tokens),
            cfg.max_code_tokens,
            cfg.inkling_slots,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "inkling_a2_fresh_think_retry",
        )?;
        let mut i_fresh_atts = i_th_atts.clone();
        for (pos, &i) in i_fail_idx.iter().enumerate() {
            i_fresh_atts[i].push(evaluate_u3_attempt_public(
                &tasks[i].public_view(),
                2,
                "inkling-2-mini",
                "a2_fresh_think_retry",
                &i_fresh_comps[pos],
                lower_bin,
            )?);
        }
        let arm_i_fresh = finalize_u3_arm(
            "inkling_a2_fresh_think_retry",
            "Inkling-2-Mini: a1_think -> on public fail, Attempt 2 thinking ON from scratch (NO prior draft, NO feedback)",
            true,
            &tasks,
            &i_fresh_atts,
            i_fresh_secs,
            0.0,
            i_th_secs + i_fresh_secs,
            None,
        );
        eprintln!(
            "[wave-u3] inkling_a2_fresh_think_retry: {}/{n} (+{:.1}s)",
            arm_i_fresh.solved_count, i_fresh_secs
        );

        // 2D. inkling_a2_draft_only
        let i_draft_prompts: Vec<String> = i_fail_idx
            .iter()
            .map(|&i| {
                let draft = if i_th_rec[i].extracted_ssa_full.is_empty() {
                    i_th_rec[i].raw_output_preview.as_str()
                } else {
                    i_th_rec[i].extracted_ssa_full.as_str()
                };
                build_u3_draft_only_prompt(&tasks[i].public_view(), draft)
            })
            .collect();
        let (i_draft_comps, i_draft_secs) = inkling.complete_batch_parallel_timed(
            U3_SYSTEM_PROMPT,
            &i_draft_prompts,
            Some(cfg.max_think_tokens),
            cfg.max_code_tokens,
            cfg.inkling_slots,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "inkling_a2_draft_only",
        )?;
        let mut i_draft_atts = i_th_atts.clone();
        for (pos, &i) in i_fail_idx.iter().enumerate() {
            i_draft_atts[i].push(evaluate_u3_attempt_public(
                &tasks[i].public_view(),
                2,
                "inkling-2-mini",
                "a2_draft_only",
                &i_draft_comps[pos],
                lower_bin,
            )?);
        }
        let arm_i_draft = finalize_u3_arm(
            "inkling_a2_draft_only",
            "Inkling-2-Mini: a1_think -> on public fail, Attempt 2 thinking ON with prior draft + generic fail notice (NO diagnostic/CE)",
            true,
            &tasks,
            &i_draft_atts,
            i_draft_secs,
            0.0,
            i_th_secs + i_draft_secs,
            None,
        );
        eprintln!(
            "[wave-u3] inkling_a2_draft_only: {}/{n} (+{:.1}s)",
            arm_i_draft.solved_count, i_draft_secs
        );

        // 2E. inkling_a2_draft_plus_ce
        let i_ce_prompts: Vec<String> = i_fail_idx
            .iter()
            .map(|&i| {
                let draft = if i_th_rec[i].extracted_ssa_full.is_empty() {
                    i_th_rec[i].raw_output_preview.as_str()
                } else {
                    i_th_rec[i].extracted_ssa_full.as_str()
                };
                build_u3_draft_plus_ce_prompt(
                    &tasks[i].public_view(),
                    draft,
                    &i_th_rec[i].public_diagnostic,
                )
            })
            .collect();
        let (i_ce_comps, i_ce_secs) = inkling.complete_batch_parallel_timed(
            U3_SYSTEM_PROMPT,
            &i_ce_prompts,
            Some(cfg.max_think_tokens),
            cfg.max_code_tokens,
            cfg.inkling_slots,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "inkling_a2_draft_plus_ce",
        )?;
        let mut i_ce_atts = i_th_atts.clone();
        for (pos, &i) in i_fail_idx.iter().enumerate() {
            i_ce_atts[i].push(evaluate_u3_attempt_public(
                &tasks[i].public_view(),
                2,
                "inkling-2-mini",
                "a2_draft_plus_ce",
                &i_ce_comps[pos],
                lower_bin,
            )?);
        }
        let arm_i_ce = finalize_u3_arm(
            "inkling_a2_draft_plus_ce",
            "Inkling-2-Mini: a1_think -> on public fail, Attempt 2 thinking ON with prior draft + exact public compiler diagnostic or CE",
            true,
            &tasks,
            &i_ce_atts,
            i_ce_secs,
            0.0,
            i_th_secs + i_ce_secs,
            None,
        );
        eprintln!(
            "[wave-u3] inkling_a2_draft_plus_ce: {}/{n} (+{:.1}s)",
            arm_i_ce.solved_count, i_ce_secs
        );

        // Phase 3: Clean Equal-Attempt Heterogeneous vs. Cascade Controls
        // 3A. hetero_no_handoff_cascade: Qwen3 a1_think -> on public fail, Inkling a1_think from scratch
        let mut h_casc_atts = q_th_atts.clone();
        for &i in &q_fail_idx {
            let mut rec2 = i_th_rec[i].clone();
            rec2.attempt_idx = 2;
            rec2.prompt_mode = "hetero_no_handoff_cascade".to_string();
            h_casc_atts[i].push(rec2);
        }
        let casc_inkling_charged_secs = i_th_secs * ((q_fail_idx.len() as f64) / (n.max(1) as f64));
        let arm_h_casc = finalize_u3_arm(
            "hetero_no_handoff_cascade",
            "Equal-2-attempt cascade control: Attempt 1 = Qwen3 a1_think -> on public fail, Attempt 2 = Inkling a1_think from scratch (NO Qwen3 draft, NO feedback)",
            true,
            &tasks,
            &h_casc_atts,
            0.0,
            q_th_secs,
            casc_inkling_charged_secs,
            Some(json!({
                "reused_deterministic_attempt_1": "qwen3_a1_think",
                "reused_deterministic_attempt_2": "inkling_a1_think",
                "tasks_routed_to_attempt_2": q_fail_idx.len(),
            })),
        );
        eprintln!(
            "[wave-u3] hetero_no_handoff_cascade: {}/{n} (routed={})",
            arm_h_casc.solved_count,
            q_fail_idx.len()
        );

        // 3B. hetero_draft_ce_handoff: Qwen3 a1_think -> on public fail, Inkling with Qwen3 draft + public CE
        let (h_ce_comps, h_ce_secs) = inkling.complete_batch_parallel_timed(
            U3_SYSTEM_PROMPT,
            &q_ce_prompts,
            Some(cfg.max_think_tokens),
            cfg.max_code_tokens,
            cfg.inkling_slots,
            gpu_t0,
            cfg.gpu_wall_cap_secs,
            "hetero_draft_ce_handoff",
        )?;
        let mut h_ce_atts = q_th_atts.clone();
        for (pos, &i) in q_fail_idx.iter().enumerate() {
            h_ce_atts[i].push(evaluate_u3_attempt_public(
                &tasks[i].public_view(),
                2,
                "inkling-2-mini",
                "hetero_draft_ce_handoff",
                &h_ce_comps[pos],
                lower_bin,
            )?);
        }
        let arm_h_ce = finalize_u3_arm(
            "hetero_draft_ce_handoff",
            "Equal-2-attempt hetero handoff: Attempt 1 = Qwen3 a1_think -> on public fail, Attempt 2 = Inkling receiving Qwen3 draft + exact public diagnostic/CE",
            true,
            &tasks,
            &h_ce_atts,
            h_ce_secs,
            q_th_secs,
            h_ce_secs,
            Some(json!({
                "reused_deterministic_attempt_1": "qwen3_a1_think",
                "tasks_routed_to_attempt_2": q_fail_idx.len(),
            })),
        );
        let cum_gpu_secs = gpu_t0.elapsed().as_secs_f64();
        eprintln!(
            "[wave-u3] hetero_draft_ce_handoff: {}/{n} (+{:.1}s, cum_gpu_secs={:.1}s)",
            arm_h_ce.solved_count, h_ce_secs, cum_gpu_secs
        );

        // Phase 4: Pairwise Comparisons & Pre-Registered Verdicts (`u3_verdicts`)
        let (cegis_v_qwen, cegis_detail_qwen) = compute_cegis_verdict(&arm_q_fresh, &arm_q_ce);
        let (cegis_v_ink, cegis_detail_ink) = compute_cegis_verdict(&arm_i_fresh, &arm_i_ce);

        let solo_2att_arms = [
            &arm_q_fresh,
            &arm_q_draft,
            &arm_q_ce,
            &arm_i_fresh,
            &arm_i_draft,
            &arm_i_ce,
        ];
        let best_solo_2att = solo_2att_arms
            .iter()
            .copied()
            .max_by(|a, b| {
                a.solved_count.cmp(&b.solved_count).then_with(|| {
                    a.verified_tasks_per_gpu_sec
                        .total_cmp(&b.verified_tasks_per_gpu_sec)
                })
            })
            .expect("non-empty solo 2-attempt arms");
        let (hetero_v, hetero_detail) =
            compute_hetero_verdict(&arm_h_ce, &arm_h_casc, best_solo_2att);

        let all_llm_arms = [
            &arm_q_nt,
            &arm_q_th,
            &arm_q_fresh,
            &arm_q_draft,
            &arm_q_ce,
            &arm_i_nt,
            &arm_i_th,
            &arm_i_fresh,
            &arm_i_draft,
            &arm_i_ce,
            &arm_h_casc,
            &arm_h_ce,
        ];
        let any_arm_void = all_llm_arms.iter().any(|a| a.harness_defect_void);

        let paired_comparisons = json!({
            "qwen3_think_vs_nothink": build_u3_paired_comparison(&arm_q_nt, &arm_q_th, &family_ids),
            "qwen3_fresh_retry_vs_a1_think": build_u3_paired_comparison(&arm_q_th, &arm_q_fresh, &family_ids),
            "qwen3_draft_only_vs_fresh_retry": build_u3_paired_comparison(&arm_q_fresh, &arm_q_draft, &family_ids),
            "qwen3_draft_plus_ce_vs_fresh_retry": build_u3_paired_comparison(&arm_q_fresh, &arm_q_ce, &family_ids),
            "qwen3_draft_plus_ce_vs_draft_only": build_u3_paired_comparison(&arm_q_draft, &arm_q_ce, &family_ids),
            "inkling_think_vs_nothink": build_u3_paired_comparison(&arm_i_nt, &arm_i_th, &family_ids),
            "inkling_fresh_retry_vs_a1_think": build_u3_paired_comparison(&arm_i_th, &arm_i_fresh, &family_ids),
            "inkling_draft_only_vs_fresh_retry": build_u3_paired_comparison(&arm_i_fresh, &arm_i_draft, &family_ids),
            "inkling_draft_plus_ce_vs_fresh_retry": build_u3_paired_comparison(&arm_i_fresh, &arm_i_ce, &family_ids),
            "inkling_draft_plus_ce_vs_draft_only": build_u3_paired_comparison(&arm_i_draft, &arm_i_ce, &family_ids),
            "inkling_vs_qwen3_a1_think": build_u3_paired_comparison(&arm_q_th, &arm_i_th, &family_ids),
            "inkling_vs_qwen3_a2_draft_plus_ce": build_u3_paired_comparison(&arm_q_ce, &arm_i_ce, &family_ids),
            "hetero_ce_vs_hetero_cascade": build_u3_paired_comparison(&arm_h_casc, &arm_h_ce, &family_ids),
            "hetero_ce_vs_best_solo_2att": build_u3_paired_comparison(best_solo_2att, &arm_h_ce, &family_ids),
            "hetero_cascade_vs_best_solo_2att": build_u3_paired_comparison(best_solo_2att, &arm_h_casc, &family_ids),
        });

        let report = sort_json_value(&json!({
            "format": WAVE_U3_FORMAT,
            "status": "completed",
            "rsilab_commit": cfg.rsilab_commit,
            "noble_commit": cfg.noble_commit,
            "corpus_sha256": corpus_sha256,
            "seed": cfg.seed,
            "scope_qualifier": "Standalone Sprint 19 Wave U3 unified-harness hw46 T3-T5 (N=64, 40 straight-line + 24 if/yield, 10 families) strict 3-public / 125-hidden firewall attribution shootout on Qwen3-8B (8.19B dense BF16, swarm-cuda) + Inkling-2-Mini (26.4B total / 3.4B active MoE Q4_K_M, mainline llama-server CUDA) on DGX Spark GB10; separate from Pure-Rust simulator VAL campaigns.",
            "governance": {
                "enable_experiment": true,
                "campaign_alpha_spent": 0.0,
                "alpha_spent": 0.0,
                "teacher_calls": 0,
                "optimizer_updates": 0,
                "python_in_inference_or_training": false,
                "noble_repo_writes": 0,
                "production_bundle_untouched": true,
                "active_campaign_ledgers_untouched": true,
                "cum_gpu_secs": cum_gpu_secs,
                "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
                "hard_dev_gpu_cap_secs": U3_HARD_DEV_GPU_CAP_SECS,
            },
            "models_and_runtime": {
                "qwen3_8b": {
                    "model_name": "Qwen/Qwen3-8B",
                    "architecture": "dense",
                    "total_params_b": 8.19,
                    "active_params_b": 8.19,
                    "precision": "BF16 safetensors",
                    "runtime": "swarm-cuda (pure Rust + CUDA)",
                    "batch_size": cfg.qwen3_batch_size,
                    "tokenization_survival_task0_tokens": qwen_tok_len_0,
                },
                "inkling_2_mini": {
                    "model_name": "Inkling-2-Mini-UD-Q4_K_M.gguf",
                    "architecture": "MoE (looped)",
                    "total_params_b": 26.4,
                    "active_params_b": 3.4,
                    "precision": "UD-Q4_K_M GGUF",
                    "runtime": "mainline llama-server CUDA",
                    "parallel_slots": cfg.inkling_slots,
                    "tokenization_survival_task0_tokens": ink_tok_len_0,
                    "telemetry": inkling.telemetry(),
                },
                "unified_token_budgets": {
                    "max_think_tokens": cfg.max_think_tokens,
                    "max_code_tokens": cfg.max_code_tokens,
                    "max_prompt_tokens": DEFAULT_U3_MAX_PROMPT_TOKENS,
                    "sole_syntax_gate": "live noble-gpu-lower (lower-noble-ssa)",
                },
            },
            "oracle_audit": oracle_audit,
            "arms": {
                "arm_0a_cpu_enum_60s": arm_0a.summary_json,
                "arm_0b_spec_parser": arm_0b.summary_json,
                "qwen3_a1_nothink": arm_q_nt.summary_json,
                "qwen3_a1_think": arm_q_th.summary_json,
                "qwen3_a2_fresh_think_retry": arm_q_fresh.summary_json,
                "qwen3_a2_draft_only": arm_q_draft.summary_json,
                "qwen3_a2_draft_plus_ce": arm_q_ce.summary_json,
                "inkling_a1_nothink": arm_i_nt.summary_json,
                "inkling_a1_think": arm_i_th.summary_json,
                "inkling_a2_fresh_think_retry": arm_i_fresh.summary_json,
                "inkling_a2_draft_only": arm_i_draft.summary_json,
                "inkling_a2_draft_plus_ce": arm_i_ce.summary_json,
                "hetero_no_handoff_cascade": arm_h_casc.summary_json,
                "hetero_draft_ce_handoff": arm_h_ce.summary_json,
            },
            "paired_comparisons": paired_comparisons,
            "u3_verdicts": {
                "harness_status": if any_arm_void { "VOID_HARNESS_DEFECT" } else { "CLEAN" },
                "cegis_verdict_qwen3": cegis_v_qwen,
                "cegis_verdict_qwen3_detail": cegis_detail_qwen,
                "cegis_verdict_inkling": cegis_v_ink,
                "cegis_verdict_inkling_detail": cegis_detail_ink,
                "hetero_verdict": hetero_v,
                "hetero_verdict_detail": hetero_detail,
            },
        }));

        let serialized = serde_json::to_string_pretty(&report)?;
        assert_no_u3_host_or_ip_leaks(&serialized)?;
        if let Some(parent) = cfg.out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&cfg.out_path, &serialized)?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (Firewall, Parser, Hygiene Guard, Verdicts, Leaks)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_task_u3(hidden_val: i64) -> Hw46TaskU3 {
        Hw46TaskU3 {
            id: "D3_01".to_string(),
            tier: 3,
            family_tag: "affine_mix".to_string(),
            fn_name: "d3_01_affine_mix".to_string(),
            params: vec!["%m".to_string(), "%n".to_string()],
            spec_english_dev: "Given signed 64-bit integers m and n, perform the following 64-bit two's-complement wrapping computation: Compute theta as the bitwise inclusive-or of m and 1. Form lam as n minus theta. Let lane3 be the wrapping product of lam and 11. Define phi as the two's-complement negation of lam. Form beta as the difference obtained by subtracting phi from lane3. Produce beta as the function result.".to_string(),
            reference_ssa: "fn d3_01_affine_mix(%m: i64, %n: i64) -> i64 {\n  %v0 = i64.or %m, 1\n  %v1 = i64.sub %n, %v0\n  %v2 = i64.mul %v1, 11\n  %v3 = i64.neg %v1\n  %v4 = i64.sub %v2, %v3\n  ret %v4\n}\n".to_string(),
            ref_op_count: 5,
            ref_depth: 4,
            has_structured_if: false,
            alpha_normalized_blake3: "abc".to_string(),
            public_inputs: vec![vec![0, 0], vec![2, 5], vec![-1, 3]],
            public_expected: vec![-12, 24, 48],
            hidden_inputs: vec![vec![hidden_val, hidden_val.wrapping_add(1)]],
            hidden_expected: vec![hidden_val.wrapping_mul(12)],
        }
    }

    #[test]
    fn u3_default_off_report_is_strict() {
        let rep = hw46_unified_attrib_u3_disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enable_experiment"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_eq!(rep["noble_repo_writes"], 0);
    }

    #[test]
    fn u3_leak_firewall_blocks_forbidden_tokens() {
        assert!(assert_no_u3_host_or_ip_leaks(r#"{"ok":true,"n":64}"#).is_ok());
        assert!(assert_no_u3_host_or_ip_leaks(concat!("/", "home", "/user/file")).is_err());
        assert!(assert_no_u3_host_or_ip_leaks(concat!("100.", "64.0.10")).is_err());
        assert!(assert_no_u3_host_or_ip_leaks(concat!("spark", "-0003")).is_err());
        assert!(assert_no_u3_host_or_ip_leaks(concat!("brit", "tonr")).is_err());
    }

    #[test]
    fn u3_wall_cap_bails_before_hard_limit() {
        assert!(check_u3_gpu_wall_cap(1619.9, 1620.0, "ok").is_ok());
        assert!(check_u3_gpu_wall_cap(1620.0, 1620.0, "cap_hit").is_err());
        assert!(check_u3_gpu_wall_cap(1621.0, 1799.0, "clamped_to_1620").is_err());
    }

    #[test]
    fn u3_public_hidden_firewall_is_invariant_to_hidden_mutations() {
        let t1 = sample_task_u3(100);
        let t2 = sample_task_u3(999_999_999);
        let v1 = t1.public_view();
        let v2 = t2.public_view();

        assert_eq!(build_u3_initial_prompt(&v1), build_u3_initial_prompt(&v2));
        assert_eq!(
            build_u3_fresh_retry_prompt(&v1),
            build_u3_fresh_retry_prompt(&v2)
        );
        assert_eq!(
            build_u3_draft_only_prompt(&v1, "fn bad() {}"),
            build_u3_draft_only_prompt(&v2, "fn bad() {}")
        );
        assert_eq!(
            build_u3_draft_plus_ce_prompt(&v1, "fn bad() {}", "err"),
            build_u3_draft_plus_ce_prompt(&v2, "fn bad() {}", "err")
        );
        assert!(!build_u3_initial_prompt(&v1).contains("999999999"));
        assert!(!build_u3_initial_prompt(&v1).contains("100"));
    }

    #[test]
    fn u3_extractor_and_eval_handle_hash_comments_hex_and_if_yield() {
        let raw = "<think>reasoning...</think>\n```noble\nfn f(%a: i64, %b: i64) -> i64 {\n  # hash comment\n  %c = i64.lt %a, 0x10 // inline comment\n  %r = if %c {\n    %t = i64.add %b, 0xff\n    yield %t\n  } else {\n    yield -0x10\n  }\n  ret %r\n}\n```";
        let ext = extract_noble_ssa_u3(raw, "f").expect("extract fn f");
        let prog = parse_ssa_for_eval(&ext).expect("parse with # and hex");
        assert_eq!(eval_ssa_program(&prog, &[5, 10]).unwrap(), 265);
        assert_eq!(eval_ssa_program(&prog, &[20, 10]).unwrap(), -16);
    }

    #[test]
    fn u3_deterministic_spec_parser_handles_straight_and_if() {
        let t_straight = sample_task_u3(42);
        let ssa = deterministic_spec_to_ssa(&t_straight.public_view()).expect("parse straight");
        let prog = parse_ssa_for_eval(&ssa).expect("parse generated ssa");
        for (inp, &exp) in t_straight
            .public_inputs
            .iter()
            .zip(t_straight.public_expected.iter())
        {
            assert_eq!(eval_ssa_program(&prog, inp).unwrap(), exp);
        }

        let t_if = Hw46TaskU3 {
            id: "D5_01".to_string(),
            tier: 5,
            family_tag: "feistel_round".to_string(),
            fn_name: "d5_01_feistel_round".to_string(),
            params: vec!["%m".to_string(), "%n".to_string()],
            spec_english_dev: "Evaluate a 64-bit wrapping function of signed 64-bit integers m and n defined step by step: Let rho be n multiplied by 64. Set mu equal to m shifted left by 8 bit positions. Form theta as the wrapping product of rho and 8. Set zeta equal to toggling the bits of mu with 4. Set chi equal to zeta logically (unsigned) shifted right by 2 bit positions. Compute nu as the bitwise AND of chi and theta. Select guard as follows: when nu falls strictly below rho under signed comparison, compute lane1 as the bitwise union of rho and 255, and take lane1; otherwise take 1. Finally, output guard.".to_string(),
            reference_ssa: String::new(),
            ref_op_count: 9,
            ref_depth: 5,
            has_structured_if: true,
            alpha_normalized_blake3: String::new(),
            public_inputs: vec![vec![3, 2]],
            public_expected: vec![128 | 255],
            hidden_inputs: vec![],
            hidden_expected: vec![],
        };
        let ssa_if = deterministic_spec_to_ssa(&t_if.public_view()).expect("parse if/yield spec");
        let prog_if = parse_ssa_for_eval(&ssa_if).expect("parse generated if ssa");
        assert_eq!(eval_ssa_program(&prog_if, &[3, 2]).unwrap(), 128 | 255);
    }

    #[test]
    fn u3_harness_hygiene_guard_thresholds() {
        // Clean: 3% length stop, 20% extract fail share
        let (v, _, _) = check_harness_hygiene(100, 3, 20, 4, true);
        assert!(!v);
        // Void: >5% length stop
        let (v, _, _) = check_harness_hygiene(100, 6, 20, 0, true);
        assert!(v);
        // Void: >50% extract fail share
        let (v, _, _) = check_harness_hygiene(100, 0, 10, 6, true);
        assert!(v);
        // Non-LLM kill-control is never voided by LLM harness guard
        let (v, _, _) = check_harness_hygiene(64, 0, 64, 64, false);
        assert!(!v);
    }

    #[test]
    fn u3_preregistered_verdict_thresholds() {
        let mk_arm = |name: &str, solved: usize, secs: f64, voided: bool| -> U3ArmOutcome {
            let mut v = vec![false; 64];
            for item in v.iter_mut().take(solved) {
                *item = true;
            }
            U3ArmOutcome {
                arm_name: name.to_string(),
                task_solved_128: v,
                solved_count: solved,
                raw_incremental_gpu_secs: secs,
                charged_qwen3_gpu_secs: secs,
                charged_inkling_gpu_secs: 0.0,
                charged_verify_secs: 0.0,
                charged_total_gpu_secs: secs,
                verified_tasks_per_gpu_sec: (solved as f64) / secs.max(1.0),
                harness_defect_void: voided,
                length_stop_rate: 0.0,
                extract_fail_share_of_failures: 0.0,
                summary_json: json!({}),
            }
        };
        // +10/64 (p_2 = 0.00195 <= 0.01) AND higher tasks/GPU-s -> KEEP_CEGIS_FEEDBACK
        let fresh = mk_arm("a2_fresh", 30, 100.0, false);
        let ce_win = mk_arm("a2_ce", 40, 100.0, false);
        assert_eq!(compute_cegis_verdict(&fresh, &ce_win).0, "KEEP_CEGIS_FEEDBACK");

        // Same +10/64 but WORSE efficiency -> USE_SIMPLE_THINK_RETRY
        let ce_slow = mk_arm("a2_ce", 40, 200.0, false);
        assert_eq!(compute_cegis_verdict(&fresh, &ce_slow).0, "USE_SIMPLE_THINK_RETRY");

        // Hetero beats BOTH cascade and best solo by +8/64 (p_2 = 0.0078 <= 0.05) -> KEEP_HETERO_HANDOFF
        let casc = mk_arm("casc", 40, 100.0, false);
        let solo = mk_arm("solo", 40, 100.0, false);
        let h_win = mk_arm("hetero", 48, 100.0, false);
        assert_eq!(compute_hetero_verdict(&h_win, &casc, &solo).0, "KEEP_HETERO_HANDOFF");

        // Hetero beats solo by +8 but ties cascade -> USE_SOLO_OR_CASCADE
        let casc_tie = mk_arm("casc", 48, 100.0, false);
        assert_eq!(compute_hetero_verdict(&h_win, &casc_tie, &solo).0, "USE_SOLO_OR_CASCADE");
    }
}

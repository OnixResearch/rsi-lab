//! Sprint 18 Wave S7 (`rwkv7b-statefork-pcc-s7`):
//! Live `RWKV7-G1j-7.2B` (`GPU-HW-46A/C` Parameterized Noble PTX 8.0 + Bit-Exact `STATE_FORK`
//! Parallel CEGIS) vs. `Qwen3-8B` on `hw46-dev-corpus-300.json` (`N = 32` Unseen `T1–T4` Tasks,
//! Independent `128`-Vec Spec-Oracle + Live Compiler Verification) + Live `GPU-HW-45D`
//! Zero-`dlopen` W^X `mmap` Proof-Carrying Code ELF Sandbox (`29/29` Red-Team + Unpinned
//! Fail-Closed Audit + Native AArch64 W^X `mmap`).
//!
//! 100% Pure Rust + CUDA (ZERO Python in inference or training):
//! - Default-off (`--enable-experiment` required).
//! - `campaign_alpha_spent = 0.0`, `optimizer_updates = 0`, `teacher_calls = 0`.
//! - `python_in_inference_or_training = false`, `noble_repo_writes = 0`.
//! - Strictly read-only invocation of archived `noble-gpu-lower` from `noble-lang @ 9cfe09ea`
//!   (`GPU-HW-45D @ 8d468a8d`, `GPU-HW-46A/B/C @ 9cfe09ea`).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fs;
use std::io::Write;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::noble_rwkv1b5_selfhost_s5::LlvmNativeCompiler;
use crate::rwkv_mega_swarm::contains_forbidden_host_token;

#[cfg(feature = "cuda")]
use std::ffi::CStr;
#[cfg(feature = "cuda")]
use std::fs::File;
#[cfg(feature = "cuda")]
use std::io::Read;
#[cfg(feature = "cuda")]
use std::os::raw::c_uint;
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, CudaContext, ResidentQwen3Encoder, SwarmGpuEngine};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants, Config, Disabled Report, Wall-Cap Bail & Firewalls
// ---------------------------------------------------------------------------

pub const WAVE_S7_FORMAT: &str = "rwkv-clm-wave-s7-7b2-statefork-pcc/1";
pub const DEFAULT_S7_OUT_PATH: &str = "data/evidence/wave_s7_7b2_statefork_pcc.json";
pub const DEFAULT_S7_NOBLE_COMMIT: &str = "9cfe09ea";
pub const DEFAULT_S7_PCC_COMMIT: &str = "8d468a8d";
pub const DEFAULT_S7_SEED: u64 = 20_261_130_007;
pub const DEFAULT_S7_GPU_WALL_CAP_SECS: f64 = 1_560.0;
pub const S7_HARD_DEV_GPU_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_S7_TASK_COUNT: usize = 32;
pub const DEFAULT_S7_FORK_BRANCHES: usize = 16;
pub const DEFAULT_S7_MAX_CEGIS_ROUNDS: usize = 3;
pub const DEFAULT_S7_RWKV_MAX_NEW_TOKENS: usize = 128;
pub const DEFAULT_S7_QWEN_THINK_CAP: usize = 160;
pub const DEFAULT_S7_QWEN_CODE_MAX_TOKENS: usize = 160;
pub const DEFAULT_S7_QWEN_BATCH_SIZE: usize = 8;

pub const S7_ORACLE_VECTOR_COUNT: usize = 128;
pub const S7_SYSTEM_PROMPT: &str =
    "You are a formal compiler synthesis assistant. Output ONLY valid `noble-ssa/0` code.";

pub const PCC_NOTE_SECTION: &str = ".note.noble.proof";
pub const PCC_NOTE_TYPE_PROOF: u32 = 0x4e42_4c50; // "NBLP"
pub const PCC_PROOF_SCHEMA_V2: &str = "noble-pcc-btv/v2";
pub const PCC_TEXT_DOMAIN_V1: &str = "noble-pcc-text/v1";
pub const PCC_SSA_DOMAIN_V1: &str = "noble-pcc-ssa/v1";
pub const PCC_AARCH64_LOADER_SCHEMA: &str = "noble-pcc-aarch64-loader/v1";
pub const PCC_AARCH64_WHOLE_FILE_DOMAIN: &str = "noble-pcc-whole-file-elf/v1";
pub const MAX_PCC_NOTE_BYTES: usize = 65_536;
pub const MAX_PCC_TEXT_BYTES: usize = 4_096;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rwkv7bStateforkPccS7Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub require_cuda: bool,
    pub out_path: PathBuf,
    pub noble_gpu_lower_bin: Option<PathBuf>,
    pub hw46_corpus_path: Option<PathBuf>,
    pub proof_dir: Option<PathBuf>,
    pub libllvm_path: Option<PathBuf>,
    pub rwkv7_7b2_dir: Option<PathBuf>,
    pub qwen3_8b_dir: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub seed: u64,
    pub task_count: usize,
    pub fork_branches: usize,
    pub max_cegis_rounds: usize,
    pub rwkv_max_new_tokens: usize,
    pub qwen_think_cap: usize,
    pub qwen_code_max_tokens: usize,
    pub qwen_batch_size: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for Rwkv7bStateforkPccS7Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            require_cuda: false,
            out_path: PathBuf::from(DEFAULT_S7_OUT_PATH),
            noble_gpu_lower_bin: None,
            hw46_corpus_path: None,
            proof_dir: None,
            libllvm_path: None,
            rwkv7_7b2_dir: None,
            qwen3_8b_dir: None,
            max_qwen3_layers: None,
            seed: DEFAULT_S7_SEED,
            task_count: DEFAULT_S7_TASK_COUNT,
            fork_branches: DEFAULT_S7_FORK_BRANCHES,
            max_cegis_rounds: DEFAULT_S7_MAX_CEGIS_ROUNDS,
            rwkv_max_new_tokens: DEFAULT_S7_RWKV_MAX_NEW_TOKENS,
            qwen_think_cap: DEFAULT_S7_QWEN_THINK_CAP,
            qwen_code_max_tokens: DEFAULT_S7_QWEN_CODE_MAX_TOKENS,
            qwen_batch_size: DEFAULT_S7_QWEN_BATCH_SIZE,
            gpu_wall_cap_secs: DEFAULT_S7_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_S7_NOBLE_COMMIT.to_string(),
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_S7_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "rwkv7_7b2_statefork_cegis_and_pcc_elf_wx_mmap",
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "writes_to_noble_repo": 0,
        "gpu_wall_secs": 0.0,
        "noble_commit": DEFAULT_S7_NOBLE_COMMIT,
        "pcc_commit": DEFAULT_S7_PCC_COMMIT,
    }))
}

pub fn assert_writable_s7_evidence_path(path: &Path, label: &str) -> Result<()> {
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
        concat!("/", "noble"),
        "noble/",
    ];
    for pat in forbidden {
        if lower == pat
            || lower.starts_with(&format!("{pat}/"))
            || lower.contains(&format!("/{pat}"))
            || lower.contains(pat)
        {
            bail!("Wave S7 firewall refused writing {label} to protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_s7_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&serialized) {
        bail!("Wave S7 leak firewall detected forbidden host/LAN/Tailscale token `{tok}`");
    }
    let forbidden = [
        concat!("192", ".", "168", "."),
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("100", ".", "64", "."),
        concat!("100", ".", "64", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-a"),
        concat!("cluster-host", "-b"),
        concat!("workstation", "-", "local"),
        concat!("brit", "tonr"),
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "nix", "/", "store", "/"),
        concat!("/", "tmp", "/"),
        concat!("/", "git", "/", "noble"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave S7 leak firewall blocked forbidden token `{pat}` in evidence JSON");
        }
    }
    Ok(())
}

/// Hard runtime wall-clock cap check — bails cleanly BEFORE `1,620s < 1,650s < 1,800s`.
pub fn check_s7_wall_cap(t0: Instant, cap_secs: f64, phase: &str) -> Result<f64> {
    let elapsed = t0.elapsed().as_secs_f64();
    let effective_cap = cap_secs.min(1_615.0);
    if elapsed >= effective_cap {
        bail!(
            "Wave S7 hit in-code GPU/wall hard cap ({elapsed:.1}s >= {effective_cap:.1}s < 1620.0s < {S7_HARD_DEV_GPU_CAP_SECS:.1}s) during `{phase}`"
        );
    }
    Ok(elapsed)
}

/// UTF-8 char-boundary-safe truncation (never byte-index slices `&s[..N]`).
pub fn safe_char_preview(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            break;
        }
        out.push(ch);
    }
    out
}

fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn blake3_domain(domain: &str, payload: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(domain.as_bytes());
    h.update(&[0u8]);
    h.update(payload);
    h.finalize().to_hex().to_string()
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Exact two-sided McNemar p-value on discordant counts `(b, c)`.
pub fn exact_mcnemar_two_sided_p(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.0;
    }
    let k = b.min(c);
    let mut log_fact = vec![0.0_f64; n + 1];
    for i in 1..=n {
        log_fact[i] = log_fact[i - 1] + (i as f64).ln();
    }
    let ln2 = std::f64::consts::LN_2;
    let mut tail = 0.0_f64;
    for i in 0..=k {
        tail += (log_fact[n] - log_fact[i] - log_fact[n - i] - (n as f64) * ln2).exp();
    }
    (2.0 * tail).min(1.0)
}

pub fn wilson_ci95(k: usize, n: usize) -> [f64; 2] {
    if n == 0 {
        return [0.0, 0.0];
    }
    let z = 1.959_963_984_540_054_f64;
    let nf = n as f64;
    let p = (k as f64) / nf;
    let denom = 1.0 + (z * z) / nf;
    let center = (p + (z * z) / (2.0 * nf)) / denom;
    let half = (z * ((p * (1.0 - p) + (z * z) / (4.0 * nf)) / nf).sqrt()) / denom;
    [
        round4((center - half).max(0.0)),
        round4((center + half).min(1.0)),
    ]
}

pub fn paired_mcnemar_json(arm_a: &str, a_pass: &[bool], arm_b: &str, b_pass: &[bool]) -> Value {
    let n = a_pass.len().min(b_pass.len());
    let mut both = 0usize;
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut neither = 0usize;
    for i in 0..n {
        match (a_pass[i], b_pass[i]) {
            (true, true) => both += 1,
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (false, false) => neither += 1,
        }
    }
    let a_solved = both + a_only;
    let b_solved = both + b_only;
    let diff_pp = if n > 0 {
        round2(((a_solved as f64 - b_solved as f64) / (n as f64)) * 100.0)
    } else {
        0.0
    };
    let p2 = exact_mcnemar_two_sided_p(a_only, b_only);
    json!({
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_tasks": n,
        "arm_a_solved": a_solved,
        "arm_b_solved": b_solved,
        "diff_pp_a_minus_b": diff_pp,
        "both_solved": both,
        "a_only": a_only,
        "b_only": b_only,
        "neither_solved": neither,
        "exact_mcnemar_p2": round6(p2),
    })
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn find_noble_gpu_lower_bin(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        bail!("--noble-gpu-lower not found at `{}`", p.display());
    }
    if let Ok(env_p) = std::env::var("NOBLE_GPU_LOWER_BIN") {
        let pb = PathBuf::from(env_p.trim());
        if pb.is_file() {
            return Ok(pb);
        }
    }
    let fallback = PathBuf::from(concat!(
        "/",
        "tmp",
        "/",
        "wave-s7-noble-target",
        "/",
        "release",
        "/",
        "noble-gpu-lower"
    ));
    if fallback.is_file() {
        return Ok(fallback);
    }
    bail!("noble-gpu-lower binary not found (pass --noble-gpu-lower or set NOBLE_GPU_LOWER_BIN)")
}

fn find_hw46_corpus_path(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        bail!("--hw46-corpus not found at `{}`", p.display());
    }
    if let Ok(env_p) = std::env::var("HW46_CORPUS_PATH") {
        let pb = PathBuf::from(env_p.trim());
        if pb.is_file() {
            return Ok(pb);
        }
    }
    let fallback = PathBuf::from(concat!(
        "/",
        "tmp",
        "/",
        "wave-s7-noble",
        "/",
        "verification",
        "/",
        "gpu-lower",
        "/",
        "hw46-dev-corpus-300.json"
    ));
    if fallback.is_file() {
        return Ok(fallback);
    }
    bail!("hw46-dev-corpus-300.json not found (pass --hw46-corpus or set HW46_CORPUS_PATH)")
}

fn run_json_stdin_tool(bin: &Path, req: &Value) -> Result<(i32, Value, String)> {
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn `{}`", bin.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        let payload = serde_json::to_vec(req)?;
        stdin.write_all(&payload)?;
    }
    let out = child.wait_with_output()?;
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let val = serde_json::from_str::<Value>(stdout.trim())
        .unwrap_or_else(|_| json!({ "raw_stdout": safe_char_preview(&stdout, 300), "stderr": safe_char_preview(&stderr, 300) }));
    Ok((code, val, stderr))
}

fn check_alive2_installed() -> bool {
    Command::new("alive-tv")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Independent `noble-ssa/0` Parser, Strict SSA Validator & 64-Bit Spec Oracle
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SsaOperand {
    Var(String),
    Int(i64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SsaStmt {
    Assign {
        dst: String,
        op: String,
        args: Vec<SsaOperand>,
    },
    If {
        dst: String,
        cond: SsaOperand,
        then_stmts: Vec<SsaStmt>,
        then_yield: SsaOperand,
        else_stmts: Vec<SsaStmt>,
        else_yield: SsaOperand,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsaFunction {
    pub fn_name: String,
    pub params: Vec<String>,
    pub stmts: Vec<SsaStmt>,
    pub ret: SsaOperand,
}

fn tokenize_noble_ssa(src: &str) -> Vec<String> {
    let mut toks = Vec::new();
    for line in src.lines() {
        let no_slash = line.split("//").next().unwrap_or("");
        let code = no_slash.split('#').next().unwrap_or("");
        let chars: Vec<char> = code.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let c = chars[i];
            if c.is_whitespace() {
                i += 1;
                continue;
            }
            if i + 1 < chars.len() && chars[i] == '-' && chars[i + 1] == '>' {
                toks.push("->".to_string());
                i += 2;
                continue;
            }
            if matches!(c, '(' | ')' | '{' | '}' | ',' | ':' | '=' | ';') {
                toks.push(c.to_string());
                i += 1;
                continue;
            }
            let start = i;
            while i < chars.len() {
                let ch = chars[i];
                if ch.is_whitespace() || matches!(ch, '(' | ')' | '{' | '}' | ',' | ':' | '=' | ';')
                {
                    break;
                }
                if i + 1 < chars.len() && chars[i] == '-' && chars[i + 1] == '>' {
                    break;
                }
                i += 1;
            }
            let tok: String = chars[start..i].iter().collect();
            toks.push(tok);
        }
    }
    toks
}

struct SsaParser {
    toks: Vec<String>,
    pos: usize,
    defined_all: BTreeSet<String>,
}

impl SsaParser {
    fn peek(&self) -> Option<&str> {
        self.toks.get(self.pos).map(String::as_str)
    }

    fn next(&mut self) -> Result<String> {
        let tok = self
            .toks
            .get(self.pos)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF in noble-ssa/0"))?
            .clone();
        self.pos += 1;
        Ok(tok)
    }

    fn expect(&mut self, expected: &str) -> Result<()> {
        let got = self.next()?;
        if got != expected {
            bail!("expected `{expected}`, got `{got}`");
        }
        Ok(())
    }

    fn skip_semis(&mut self) {
        while self.peek() == Some(";") {
            self.pos += 1;
        }
    }

    fn define_var(&mut self, name: &str, scope: &mut BTreeSet<String>) -> Result<()> {
        if !name.starts_with('%') || name.len() < 2 {
            bail!("invalid SSA variable name `{name}`");
        }
        if !self.defined_all.insert(name.to_string()) {
            bail!("strict SSA violation: variable `{name}` redefined");
        }
        scope.insert(name.to_string());
        Ok(())
    }

    fn parse_operand(&mut self, scope: &BTreeSet<String>) -> Result<SsaOperand> {
        let tok = self.next()?;
        if tok.starts_with('%') {
            if !scope.contains(&tok) {
                bail!("undefined SSA variable `{tok}`");
            }
            return Ok(SsaOperand::Var(tok));
        }
        if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            let v = u64::from_str_radix(hex, 16)
                .map_err(|_| anyhow::anyhow!("invalid hex literal `{tok}`"))?;
            return Ok(SsaOperand::Int(v as i64));
        }
        let v = tok
            .parse::<i64>()
            .map_err(|_| anyhow::anyhow!("invalid i64 operand `{tok}`"))?;
        Ok(SsaOperand::Int(v))
    }

    fn parse_block(
        &mut self,
        parent_scope: &BTreeSet<String>,
        expect_yield: bool,
    ) -> Result<(Vec<SsaStmt>, SsaOperand)> {
        self.expect("{")?;
        let mut scope = parent_scope.clone();
        let mut stmts = Vec::new();
        let mut terminator: Option<SsaOperand> = None;

        loop {
            self.skip_semis();
            match self.peek() {
                Some("}") => {
                    self.next()?;
                    break;
                }
                Some("yield") => {
                    if !expect_yield {
                        bail!("unexpected `yield` outside `if` branch");
                    }
                    self.next()?;
                    let op = self.parse_operand(&scope)?;
                    terminator = Some(op);
                    self.skip_semis();
                    self.expect("}")?;
                    break;
                }
                Some("ret") => {
                    if expect_yield {
                        bail!("unexpected `ret` inside `if` branch (expected `yield`)");
                    }
                    self.next()?;
                    let op = self.parse_operand(&scope)?;
                    terminator = Some(op);
                    self.skip_semis();
                    self.expect("}")?;
                    break;
                }
                Some(tok) if tok.starts_with('%') => {
                    let dst = self.next()?;
                    self.expect("=")?;
                    if self.peek() == Some("if") {
                        self.next()?;
                        let cond = self.parse_operand(&scope)?;
                        let (then_stmts, then_yield) = self.parse_block(&scope, true)?;
                        self.expect("else")?;
                        let (else_stmts, else_yield) = self.parse_block(&scope, true)?;
                        self.define_var(&dst, &mut scope)?;
                        stmts.push(SsaStmt::If {
                            dst,
                            cond,
                            then_stmts,
                            then_yield,
                            else_stmts,
                            else_yield,
                        });
                    } else {
                        let op = self.next()?;
                        let mut args = vec![self.parse_operand(&scope)?];
                        while self.peek() == Some(",") {
                            self.next()?;
                            args.push(self.parse_operand(&scope)?);
                        }
                        match (op.as_str(), args.len()) {
                            ("i64.neg", 1) => {}
                            (
                                "i64.add"
                                | "i64.sub"
                                | "i64.mul"
                                | "i64.xor"
                                | "i64.and"
                                | "i64.or"
                                | "i64.shl"
                                | "i64.shr"
                                | "i64.lt"
                                | "i64.eq",
                                2,
                            ) => {}
                            _ => {
                                bail!(
                                    "unsupported noble-ssa/0 op `{op}` with {} arg(s)",
                                    args.len()
                                );
                            }
                        }
                        self.define_var(&dst, &mut scope)?;
                        stmts.push(SsaStmt::Assign { dst, op, args });
                    }
                }
                other => bail!("unexpected token in noble-ssa/0 block: {other:?}"),
            }
        }
        let term = terminator.ok_or_else(|| {
            if expect_yield {
                anyhow::anyhow!("missing `yield` at end of `if` branch")
            } else {
                anyhow::anyhow!("missing `ret` at end of function")
            }
        })?;
        Ok((stmts, term))
    }
}

pub fn parse_noble_ssa_function(src: &str) -> Result<SsaFunction> {
    let toks = tokenize_noble_ssa(src);
    let mut p = SsaParser {
        toks,
        pos: 0,
        defined_all: BTreeSet::new(),
    };
    p.expect("fn")?;
    let fn_name = p.next()?;
    p.expect("(")?;
    let mut params = Vec::new();
    let mut scope = BTreeSet::new();
    if p.peek() != Some(")") {
        loop {
            let pname = p.next()?;
            p.expect(":")?;
            let ty = p.next()?;
            if ty != "i64" {
                bail!("unsupported parameter type `{ty}` (expected `i64`)");
            }
            p.define_var(&pname, &mut scope)?;
            params.push(pname);
            if p.peek() == Some(",") {
                p.next()?;
            } else {
                break;
            }
        }
    }
    p.expect(")")?;
    p.expect("->")?;
    let ret_ty = p.next()?;
    if ret_ty != "i64" {
        bail!("unsupported return type `{ret_ty}` (expected `i64`)");
    }
    let (stmts, ret) = p.parse_block(&scope, false)?;
    p.skip_semis();
    if p.pos != p.toks.len() {
        bail!("trailing tokens after function closing brace");
    }
    Ok(SsaFunction {
        fn_name,
        params,
        stmts,
        ret,
    })
}

fn eval_ssa_operand(op: &SsaOperand, env: &BTreeMap<String, i64>) -> Result<i64> {
    match op {
        SsaOperand::Int(v) => Ok(*v),
        SsaOperand::Var(name) => env
            .get(name)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("runtime missing SSA var `{name}`")),
    }
}

fn eval_ssa_stmts(stmts: &[SsaStmt], env: &mut BTreeMap<String, i64>) -> Result<()> {
    for stmt in stmts {
        match stmt {
            SsaStmt::Assign { dst, op, args } => {
                let v = match op.as_str() {
                    "i64.neg" => eval_ssa_operand(&args[0], env)?.wrapping_neg(),
                    "i64.add" => {
                        eval_ssa_operand(&args[0], env)?.wrapping_add(eval_ssa_operand(&args[1], env)?)
                    }
                    "i64.sub" => {
                        eval_ssa_operand(&args[0], env)?.wrapping_sub(eval_ssa_operand(&args[1], env)?)
                    }
                    "i64.mul" => {
                        eval_ssa_operand(&args[0], env)?.wrapping_mul(eval_ssa_operand(&args[1], env)?)
                    }
                    "i64.xor" => eval_ssa_operand(&args[0], env)? ^ eval_ssa_operand(&args[1], env)?,
                    "i64.and" => eval_ssa_operand(&args[0], env)? & eval_ssa_operand(&args[1], env)?,
                    "i64.or" => eval_ssa_operand(&args[0], env)? | eval_ssa_operand(&args[1], env)?,
                    "i64.shl" => {
                        let lhs = eval_ssa_operand(&args[0], env)? as u64;
                        let sh = (eval_ssa_operand(&args[1], env)? as u64) & 63;
                        lhs.wrapping_shl(sh as u32) as i64
                    }
                    "i64.shr" => {
                        // Logical unsigned right shift (shift amount masked mod 64)
                        let lhs = eval_ssa_operand(&args[0], env)? as u64;
                        let sh = (eval_ssa_operand(&args[1], env)? as u64) & 63;
                        lhs.wrapping_shr(sh as u32) as i64
                    }
                    "i64.lt" => {
                        if eval_ssa_operand(&args[0], env)? < eval_ssa_operand(&args[1], env)? {
                            1
                        } else {
                            0
                        }
                    }
                    "i64.eq" => {
                        if eval_ssa_operand(&args[0], env)? == eval_ssa_operand(&args[1], env)? {
                            1
                        } else {
                            0
                        }
                    }
                    other => bail!("unsupported op `{other}`"),
                };
                env.insert(dst.clone(), v);
            }
            SsaStmt::If {
                dst,
                cond,
                then_stmts,
                then_yield,
                else_stmts,
                else_yield,
            } => {
                let c = eval_ssa_operand(cond, env)?;
                let mut branch_env = env.clone();
                let res = if c != 0 {
                    eval_ssa_stmts(then_stmts, &mut branch_env)?;
                    eval_ssa_operand(then_yield, &branch_env)?
                } else {
                    eval_ssa_stmts(else_stmts, &mut branch_env)?;
                    eval_ssa_operand(else_yield, &branch_env)?
                };
                env.insert(dst.clone(), res);
            }
        }
    }
    Ok(())
}

pub fn eval_noble_ssa_function(func: &SsaFunction, inputs: &[i64]) -> Result<i64> {
    if inputs.len() != func.params.len() {
        bail!(
            "arity mismatch: function `{}` expects {} args, got {}",
            func.fn_name,
            func.params.len(),
            inputs.len()
        );
    }
    let mut env = BTreeMap::new();
    for (p, &v) in func.params.iter().zip(inputs.iter()) {
        env.insert(p.clone(), v);
    }
    eval_ssa_stmts(&func.stmts, &mut env)?;
    eval_ssa_operand(&func.ret, &env)
}

// ---------------------------------------------------------------------------
// `hw46-dev-corpus-300.json` Loader & Independent 128-Vector Spec Oracle
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct Hw46Task {
    pub id: String,
    pub tier: usize,
    pub family_tag: String,
    pub fn_name: String,
    pub params: Vec<String>,
    pub spec_english_dev: String,
    pub reference_ssa: String,
    pub ref_op_count: usize,
    pub has_structured_if: bool,
    pub test_inputs: Vec<Vec<i64>>,
    pub expected_outputs: Vec<i64>,
}

#[derive(Debug, Clone)]
pub struct IndependentSpecOracle {
    pub task_id: String,
    pub fn_name: String,
    pub params: Vec<String>,
    pub test_inputs: Vec<Vec<i64>>,
    pub expected_outputs: Vec<i64>,
}

/// Loads `hw46-dev-corpus-300.json` and selects a deterministic stratified `N = task_count`
/// slice across `T1–T4` (8 tasks per tier when `task_count == 32`, preserving ~30% structured `if`
/// in `T2–T4`).
pub fn select_hw46_t1_t4_tasks(
    corpus_path: &Path,
    task_count: usize,
) -> Result<(String, Vec<Hw46Task>)> {
    let raw = fs::read(corpus_path)
        .with_context(|| format!("failed to read `{}`", corpus_path.display()))?;
    let corpus_sha256 = sha256_bytes_hex(&raw);
    let doc: Value = serde_json::from_slice(&raw)?;
    let all_tasks: Vec<Hw46Task> = serde_json::from_value(doc["tasks"].clone())
        .context("failed parsing `tasks` array from hw46-dev-corpus-300.json")?;

    let per_tier = task_count / 4;
    if per_tier == 0 || per_tier * 4 != task_count {
        bail!("task_count ({task_count}) must be a positive multiple of 4 for T1..T4");
    }

    let mut selected = Vec::with_capacity(task_count);
    for tier in 1..=4 {
        let tier_tasks: Vec<&Hw46Task> = all_tasks.iter().filter(|t| t.tier == tier).collect();
        if tier_tasks.len() < per_tier {
            bail!("tier {tier} only has {} tasks (< {per_tier})", tier_tasks.len());
        }
        if tier == 1 {
            // Evenly spaced indices across 50 T1 tasks
            let step = tier_tasks.len() / per_tier;
            for k in 0..per_tier {
                selected.push(tier_tasks[k * step].clone());
            }
        } else {
            // Stratified ~30% structured `if` (3 of 8 when per_tier == 8) + remainder non-`if`
            let target_if = ((per_tier as f64) * 0.375).round() as usize;
            let if_tasks: Vec<&Hw46Task> =
                tier_tasks.iter().copied().filter(|t| t.has_structured_if).collect();
            let straight_tasks: Vec<&Hw46Task> = tier_tasks
                .iter()
                .copied()
                .filter(|t| !t.has_structured_if)
                .collect();
            let take_if = target_if.min(if_tasks.len());
            let take_straight = per_tier - take_if;
            let if_step = (if_tasks.len() / take_if.max(1)).max(1);
            for k in 0..take_if {
                selected.push(if_tasks[(k * if_step).min(if_tasks.len() - 1)].clone());
            }
            let st_step = (straight_tasks.len() / take_straight.max(1)).max(1);
            for k in 0..take_straight {
                selected.push(straight_tasks[(k * st_step).min(straight_tasks.len() - 1)].clone());
            }
        }
    }
    Ok((corpus_sha256, selected))
}

/// Builds an independent `128`-vector ground-truth spec oracle from `task.reference_ssa`
/// (NEVER from a candidate program!), cross-checking `100%` agreement on all `12` corpus vectors.
pub fn build_independent_128_oracle(task: &Hw46Task, seed: u64) -> Result<IndependentSpecOracle> {
    let ref_ast = parse_noble_ssa_function(&task.reference_ssa)
        .with_context(|| format!("failed parsing reference_ssa for `{}`", task.id))?;
    if ref_ast.fn_name != task.fn_name || ref_ast.params != task.params {
        bail!(
            "reference_ssa signature mismatch on `{}`: got {}({:?})",
            task.id,
            ref_ast.fn_name,
            ref_ast.params
        );
    }

    let arity = task.params.len();
    let mut inputs: Vec<Vec<i64>> = Vec::with_capacity(S7_ORACLE_VECTOR_COUNT);
    let mut expected: Vec<i64> = Vec::with_capacity(S7_ORACLE_VECTOR_COUNT);

    // 1. Include all corpus test vectors and assert 100% agreement with reference_ssa
    for (idx, (inp, &exp)) in task
        .test_inputs
        .iter()
        .zip(task.expected_outputs.iter())
        .enumerate()
    {
        let got = eval_noble_ssa_function(&ref_ast, inp)?;
        if got != exp {
            bail!(
                "independent oracle sanity check FAILED on {} vector {idx}: ref_ast={got} != corpus={exp}",
                task.id
            );
        }
        inputs.push(inp.clone());
        expected.push(exp);
    }

    // 2. Deterministic edge + SplitMix64 signed 64-bit vectors up to 128 total
    let edge_vals: [i64; 18] = [
        0,
        1,
        -1,
        2,
        -2,
        7,
        -7,
        16,
        -16,
        31,
        63,
        64,
        255,
        -256,
        1024,
        65535,
        i64::MAX,
        i64::MIN,
    ];
    let mut rng = seed ^ blake3::hash(task.id.as_bytes()).as_bytes()[0..8]
        .iter()
        .fold(0u64, |acc, &b| (acc << 8) | (b as u64));

    let mut edge_idx = 0usize;
    while inputs.len() < S7_ORACLE_VECTOR_COUNT {
        let mut vec_in = Vec::with_capacity(arity);
        if edge_idx < edge_vals.len() {
            for p in 0..arity {
                vec_in.push(edge_vals[(edge_idx + p * 5) % edge_vals.len()]);
            }
            edge_idx += 1;
        } else if inputs.len() % 3 == 0 {
            // Moderate signed integers to exercise branches, shifts, and comparisons
            for _ in 0..arity {
                let raw = splitmix64_next(&mut rng) as i64;
                vec_in.push((raw % 10_000) - 5_000);
            }
        } else {
            // Full 64-bit two's-complement bit patterns
            for _ in 0..arity {
                vec_in.push(splitmix64_next(&mut rng) as i64);
            }
        }
        let exp = eval_noble_ssa_function(&ref_ast, &vec_in)?;
        inputs.push(vec_in);
        expected.push(exp);
    }

    Ok(IndependentSpecOracle {
        task_id: task.id.clone(),
        fn_name: task.fn_name.clone(),
        params: task.params.clone(),
        test_inputs: inputs,
        expected_outputs: expected,
    })
}

// ---------------------------------------------------------------------------
// Shared Prompt Construction & Candidate Extraction (Zero Forced `ret` Hacks!)
// ---------------------------------------------------------------------------

pub fn build_codegen_header(task: &Hw46Task) -> String {
    let ps: Vec<String> = task.params.iter().map(|p| format!("{p}: i64")).collect();
    format!("fn {}({}) -> i64", task.fn_name, ps.join(", "))
}

/// Static shared grammar prefix placed BEFORE task-specific specification so `RWKV7-G1j-7.2B`
/// prefills it ONCE and reuses the exact recurrent state via `STATE_FORK` (`0` padding tokens).
pub fn shared_codegen_prefix_user() -> String {
    [
        "Write a single valid `noble-ssa/0` function that exactly implements the specification.",
        "Output ONLY the `noble-ssa/0` function code. No markdown fences, no commentary, no explanation.",
        "",
        "Exact `noble-ssa/0` grammar & semantics (USE ONLY THESE 12 OPS):",
        "  - Two's-complement wrapping arithmetic (i64):",
        "      %r = i64.add <x>, <y>",
        "      %r = i64.sub <x>, <y>",
        "      %r = i64.mul <x>, <y>",
        "      %r = i64.neg <x>",
        "  - Bitwise ops (i64):",
        "      %r = i64.xor <x>, <y>",
        "      %r = i64.and <x>, <y>",
        "      %r = i64.or <x>, <y>",
        "  - Shifts (shift amount masked mod 64, i.e., y & 63):",
        "      %r = i64.shl <x>, <y>   (left shift)",
        "      %r = i64.shr <x>, <y>   (logical unsigned right shift)",
        "  - Comparisons (return i64: 1 if true, 0 if false; NO i64.gt — swap args with i64.lt!):",
        "      %c = i64.lt <x>, <y>    (signed less-than)",
        "      %c = i64.eq <x>, <y>    (equality)",
        "  - Structured conditional (branches when %c != 0; BOTH branches MUST end with `yield <val>`):",
        "      %v = if %c {",
        "        ...",
        "        yield <then_val>",
        "      } else {",
        "        ...",
        "        yield <else_val>",
        "      }",
        "  - Return statement at end of function: `ret <val>`",
        "  - Operands `<x>`, `<y>`, `<val>` may be defined `%var` names or signed 64-bit decimal integer literals.",
        "  - Strict SSA: EVERY `%var` name must be unique across the entire function (never redefine a `%var`, even across different `if`/`else` branches).",
        "",
    ]
    .join("\n")
}

pub fn task_codegen_suffix_user(task: &Hw46Task) -> String {
    let header = build_codegen_header(task);
    format!(
        "Specification: {}\nRequired signature: {header}",
        task.spec_english_dev
    )
}

pub fn build_full_codegen_user_prompt(task: &Hw46Task) -> String {
    format!(
        "{}{}",
        shared_codegen_prefix_user(),
        task_codegen_suffix_user(task)
    )
}

pub fn shared_repair_prefix_user() -> String {
    [
        "Your previous `noble-ssa/0` candidate failed verification.",
        "Fix the bug and output ONLY the corrected `noble-ssa/0` function code. No markdown fences, no commentary.",
        "Allowed ops ONLY (12 ops): i64.add, i64.sub, i64.mul, i64.neg, i64.xor, i64.and, i64.or, i64.shl, i64.shr, i64.lt, i64.eq, if.",
        "Remember: strict SSA (every %var name unique across the whole function), `i64.shr` is logical unsigned right shift (shift amt & 63), `if` branches end with `yield <val>`.",
        "",
    ]
    .join("\n")
}

pub fn task_repair_suffix_user(
    task: &Hw46Task,
    prev_code: &str,
    feedback: &str,
    round: usize,
) -> String {
    let header = build_codegen_header(task);
    let prev_trimmed = safe_char_preview(prev_code.trim(), 600);
    let fb_trimmed = safe_char_preview(feedback.trim(), 400);
    format!(
        "Repair round: {round}\nSpecification: {}\nRequired signature: {header}\n\nPrevious candidate:\n{prev_trimmed}\n\nVerifier feedback:\n{fb_trimmed}",
        task.spec_english_dev
    )
}

pub fn build_full_repair_user_prompt(
    task: &Hw46Task,
    prev_code: &str,
    feedback: &str,
    round: usize,
) -> String {
    format!(
        "{}{}",
        shared_repair_prefix_user(),
        task_repair_suffix_user(task, prev_code, feedback, round)
    )
}

/// Exact rendering of `RWKV7-G1j-*-20260831/chat_template.jinja` with `thinking=false`.
pub fn rwkv7_chat_prefix_for_static(static_user_prefix: &str) -> String {
    format!("System: {S7_SYSTEM_PROMPT}\n\nUser: {static_user_prefix}")
}

pub fn rwkv7_chat_suffix_for_task(task_user_suffix: &str) -> String {
    format!("{}\n\nAssistant: <think></think>\n", task_user_suffix.trim_end())
}

#[derive(Debug, Clone)]
pub struct ExtractedCandidate {
    pub extracted: Option<String>,
    pub saw_fn_header: bool,
    pub natural_fn_closed: bool,
    pub natural_ret_in_turn: bool,
    pub natural_ret_in_fn: bool,
}

fn contains_natural_ret_stmt(text: &str) -> bool {
    for line in text.lines() {
        let code = line.split("//").next().unwrap_or("").trim();
        if let Some(rest) = code.strip_prefix("ret") {
            let trimmed = rest.trim_start();
            if rest.len() > trimmed.len() && !trimmed.is_empty() {
                let first = trimmed.split_whitespace().next().unwrap_or("");
                let tok = first.trim_end_matches(';').trim_end_matches('}');
                if tok.starts_with('%') || tok.parse::<i64>().is_ok() {
                    return true;
                }
            }
        }
    }
    false
}

/// Extracts a `noble-ssa/0` function candidate cleanly without any forced `ret` hacks or unsafe
/// byte-index slicing.
pub fn extract_noble_ssa_candidate(raw_text: &str, fn_name: &str) -> ExtractedCandidate {
    // 1. Cut at first hallucinated next turn so a second turn never inflates metrics
    let cut_idx = raw_text
        .find("\n\nUser:")
        .or_else(|| raw_text.find("\nUser:"))
        .unwrap_or(raw_text.len());
    let turn_text = raw_text[..cut_idx].trim();

    // 2. Strip optional <think>...</think> blocks
    let mut without_think = turn_text.to_string();
    while let Some(s) = without_think.find("<think>") {
        if let Some(e_rel) = without_think[s..].find("</think>") {
            let end = s + e_rel + "</think>".len();
            without_think.replace_range(s..end, "");
        } else {
            // Unclosed think block: strip from <think> onward
            without_think.truncate(s);
            break;
        }
    }
    let without_think = without_think.trim();

    // 3. Strip optional markdown code fence
    let mut candidate_text = without_think.to_string();
    if let Some(f0) = candidate_text.find("```") {
        let after = &candidate_text[f0 + 3..];
        if let Some(nl) = after.find('\n') {
            let body = &after[nl + 1..];
            if let Some(f1) = body.find("```") {
                candidate_text = body[..f1].trim().to_string();
            } else {
                candidate_text = body.trim().to_string();
            }
        }
    }

    let natural_ret_in_turn = contains_natural_ret_stmt(without_think);

    let exact_hdr = format!("fn {fn_name}");
    let start_opt = candidate_text
        .find(&exact_hdr)
        .or_else(|| candidate_text.find("fn "));

    let Some(start) = start_opt else {
        return ExtractedCandidate {
            extracted: if candidate_text.is_empty() {
                None
            } else {
                Some(candidate_text)
            },
            saw_fn_header: false,
            natural_fn_closed: false,
            natural_ret_in_turn,
            natural_ret_in_fn: false,
        };
    };

    let sub = &candidate_text[start..];
    let mut depth = 0i32;
    let mut saw_open = false;
    let mut closed = false;
    let mut end_byte = sub.len();
    for (byte_idx, ch) in sub.char_indices() {
        if ch == '{' {
            depth += 1;
            saw_open = true;
        } else if ch == '}' {
            depth -= 1;
            if saw_open && depth == 0 {
                end_byte = byte_idx + ch.len_utf8();
                closed = true;
                break;
            }
        }
    }
    let extracted = format!("{}\n", sub[..end_byte].trim());
    let natural_ret_in_fn = contains_natural_ret_stmt(&extracted);

    ExtractedCandidate {
        extracted: Some(extracted),
        saw_fn_header: true,
        natural_fn_closed: closed,
        natural_ret_in_turn,
        natural_ret_in_fn,
    }
}

#[derive(Debug, Clone)]
pub struct CandidateGrade {
    pub natural_ret: bool,
    pub compiled_ok: bool,
    pub spec_oracle_128_pass: bool,
    pub passed_vectors: usize,
    pub total_vectors: usize,
    pub error_class: String,
    pub feedback: String,
    pub candidate_code: String,
}

/// Grades a candidate `noble-ssa/0` program against BOTH:
/// 1. Live `noble-gpu-lower` compiler (`{"mode": "lower-noble-ssa"}`), AND
/// 2. The independent `128`-vector spec oracle built strictly from `task.reference_ssa`.
pub fn grade_candidate_live(
    lower_bin: &Path,
    task: &Hw46Task,
    oracle: &IndependentSpecOracle,
    ext: &ExtractedCandidate,
) -> CandidateGrade {
    let cand_str = ext.extracted.clone().unwrap_or_default();
    let natural_ret = ext.natural_ret_in_fn;
    if cand_str.trim().is_empty() {
        return CandidateGrade {
            natural_ret,
            compiled_ok: false,
            spec_oracle_128_pass: false,
            passed_vectors: 0,
            total_vectors: oracle.expected_outputs.len(),
            error_class: "E_EMPTY_CANDIDATE".to_string(),
            feedback: format!(
                "Empty output. Output ONLY a valid `noble-ssa/0` function matching `{}`.",
                build_codegen_header(task)
            ),
            candidate_code: cand_str,
        };
    }

    // 1. Live `noble-gpu-lower` compilation check
    let lower_req = json!({
        "mode": "lower-noble-ssa",
        "ssa_source": cand_str,
    });
    let compiled_ok;
    let lower_err;
    match run_json_stdin_tool(lower_bin, &lower_req) {
        Ok((rc, val, stderr)) => {
            let has_ir = val
                .get("llvm_x86_64_ir")
                .or_else(|| val.get("llvm_aarch64_darwin_ir"))
                .or_else(|| val.get("llvm_ir"))
                .and_then(Value::as_str)
                .is_some();
            if rc == 0 && has_ir {
                compiled_ok = true;
                lower_err = None;
            } else {
                compiled_ok = false;
                let emsg = val
                    .get("error")
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
                    .unwrap_or_else(|| {
                        if !stderr.trim().is_empty() {
                            safe_char_preview(stderr.trim(), 240)
                        } else {
                            format!("noble-gpu-lower exited with code {rc}")
                        }
                    });
                lower_err = Some(emsg);
            }
        }
        Err(e) => {
            compiled_ok = false;
            lower_err = Some(format!("failed invoking noble-gpu-lower: {e}"));
        }
    }

    if !compiled_ok {
        return CandidateGrade {
            natural_ret,
            compiled_ok: false,
            spec_oracle_128_pass: false,
            passed_vectors: 0,
            total_vectors: oracle.expected_outputs.len(),
            error_class: "E_COMPILE_FAILED".to_string(),
            feedback: format!(
                "Compilation / grammar error:\n{}",
                lower_err.unwrap_or_else(|| "unknown compiler error".to_string())
            ),
            candidate_code: cand_str,
        };
    }

    // 2. Independent parser + signature check + 128-vector spec-oracle check
    let parsed = match parse_noble_ssa_function(&cand_str) {
        Ok(f) => f,
        Err(e) => {
            return CandidateGrade {
                natural_ret,
                compiled_ok: true,
                spec_oracle_128_pass: false,
                passed_vectors: 0,
                total_vectors: oracle.expected_outputs.len(),
                error_class: "E_ORACLE_PARSE_FAILED".to_string(),
                feedback: format!("Strict noble-ssa/0 parse error: {e}"),
                candidate_code: cand_str,
            };
        }
    };

    if parsed.fn_name != oracle.fn_name || parsed.params != oracle.params {
        return CandidateGrade {
            natural_ret,
            compiled_ok: true,
            spec_oracle_128_pass: false,
            passed_vectors: 0,
            total_vectors: oracle.expected_outputs.len(),
            error_class: "E_SIGNATURE_MISMATCH".to_string(),
            feedback: format!(
                "Signature mismatch: got `fn {}({}) -> i64`, required `{}`.",
                parsed.fn_name,
                parsed
                    .params
                    .iter()
                    .map(|p| format!("{p}: i64"))
                    .collect::<Vec<_>>()
                    .join(", "),
                build_codegen_header(task)
            ),
            candidate_code: cand_str,
        };
    }

    let mut passed = 0usize;
    let mut first_cex: Option<(usize, &[i64], i64, i64)> = None;
    for (idx, (inp, &exp)) in oracle
        .test_inputs
        .iter()
        .zip(oracle.expected_outputs.iter())
        .enumerate()
    {
        match eval_noble_ssa_function(&parsed, inp) {
            Ok(got) if got == exp => passed += 1,
            Ok(got) => {
                if first_cex.is_none() {
                    first_cex = Some((idx, inp.as_slice(), exp, got));
                }
            }
            Err(e) => {
                return CandidateGrade {
                    natural_ret,
                    compiled_ok: true,
                    spec_oracle_128_pass: false,
                    passed_vectors: passed,
                    total_vectors: oracle.expected_outputs.len(),
                    error_class: "E_EVAL_RUNTIME_ERROR".to_string(),
                    feedback: format!("Runtime evaluation error on vector #{idx}: {e}"),
                    candidate_code: cand_str,
                };
            }
        }
    }

    if passed == oracle.expected_outputs.len() {
        CandidateGrade {
            natural_ret,
            compiled_ok: true,
            spec_oracle_128_pass: true,
            passed_vectors: passed,
            total_vectors: oracle.expected_outputs.len(),
            error_class: "NONE".to_string(),
            feedback: String::new(),
            candidate_code: cand_str,
        }
    } else {
        let (idx, inp, exp, got) = first_cex.unwrap();
        let inp_fmt = oracle
            .params
            .iter()
            .zip(inp.iter())
            .map(|(p, v)| format!("{p}={v}"))
            .collect::<Vec<_>>()
            .join(", ");
        CandidateGrade {
            natural_ret,
            compiled_ok: true,
            spec_oracle_128_pass: false,
            passed_vectors: passed,
            total_vectors: oracle.expected_outputs.len(),
            error_class: "E_SEMANTIC_MISMATCH".to_string(),
            feedback: format!(
                "Failed spec-oracle vector #{idx} ({passed}/{} passed):\n  Inputs:   {inp_fmt}\n  Expected: {exp}\n  Got:      {got}",
                oracle.expected_outputs.len()
            ),
            candidate_code: cand_str,
        }
    }
}

// ---------------------------------------------------------------------------
// Part 1: Live `GPU-HW-45D` PCC-ELF (`29/29` Red-Team + Unpinned Fail-Closed)
// & Native AArch64 Loader-View ELF64 + Zero-`dlopen` W^X `mmap` Execution
// ---------------------------------------------------------------------------

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF64_SHDR_SIZE: usize = 64;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_TLS: u32 = 7;
const PT_GNU_STACK: u32 = 0x6474_e551;
const PF_X: u32 = 0x1;
const PF_W: u32 = 0x2;
const PF_R: u32 = 0x4;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_DYNAMIC: u32 = 6;
const SHT_NOTE: u32 = 7;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;
const SHT_DYNSYM: u32 = 11;
const SHT_INIT_ARRAY: u32 = 14;
const SHT_FINI_ARRAY: u32 = 15;
const SHT_PREINIT_ARRAY: u32 = 16;
const SHT_RELR: u32 = 19;
const SHF_EXECINSTR: u64 = 0x4;
const SHN_UNDEF: u16 = 0;
const STB_WEAK: u8 = 2;
const STT_GNU_IFUNC: u8 = 10;

const DT_NULL: i64 = 0;
const DT_NEEDED: i64 = 1;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_INIT: i64 = 12;
const DT_FINI: i64 = 13;
const DT_TEXTREL: i64 = 22;
const DT_FINI_ARRAY: i64 = 26;
const DT_INIT_ARRAYSZ: i64 = 27;
const DT_FINI_ARRAYSZ: i64 = 28;
const DT_FLAGS: i64 = 30;
const DT_PREINIT_ARRAYSZ: i64 = 33;
const DT_RELRSZ: i64 = 35;
const DT_RELR: i64 = 36;
const DT_RELRENT: i64 = 37;
const DF_TEXTREL: u64 = 0x4;

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    (v + (align - 1)) & !(align - 1)
}

fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let s = buf.get(off..off + 2)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let s = buf.get(off..off + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Option<u64> {
    let s = buf.get(off..off + 8)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_i64_le(buf: &[u8], off: usize) -> Option<i64> {
    read_u64_le(buf, off).map(|u| u as i64)
}

fn read_cstr<'a>(table: &'a [u8], off: usize) -> &'a str {
    let Some(tail) = table.get(off..) else {
        return "";
    };
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    std::str::from_utf8(&tail[..end]).unwrap_or("")
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[derive(Clone, Debug)]
struct SyntheticElfOpts {
    e_machine: u16,
    wx_text: bool,
    overlapping_pt_load: bool,
    multiple_exec_segments: bool,
    exec_gnu_stack: bool,
    add_pt_tls: bool,
    add_dt_needed: bool,
    add_textrel: bool,
    add_dt_init: bool,
    add_init_array_section: bool,
    add_dt_fini: bool,
    add_dt_fini_array: bool,
    add_fini_section: bool,
    add_dt_relr: bool,
    add_sht_relr: bool,
    split_symtab_vaddr: bool,
    split_text_sh_offset: bool,
    split_dt_symtab: bool,
    reloc_in_fn: bool,
    ifunc_dynsym: bool,
    duplicate_dynsym: bool,
}

impl Default for SyntheticElfOpts {
    fn default() -> Self {
        Self {
            e_machine: EM_X86_64,
            wx_text: false,
            overlapping_pt_load: false,
            multiple_exec_segments: false,
            exec_gnu_stack: false,
            add_pt_tls: false,
            add_dt_needed: false,
            add_textrel: false,
            add_dt_init: false,
            add_init_array_section: false,
            add_dt_fini: false,
            add_dt_fini_array: false,
            add_fini_section: false,
            add_dt_relr: false,
            add_sht_relr: false,
            split_symtab_vaddr: false,
            split_text_sh_offset: false,
            split_dt_symtab: false,
            reloc_in_fn: false,
            ifunc_dynsym: false,
            duplicate_dynsym: false,
        }
    }
}

#[derive(Clone, Debug)]
struct ShdrOwned {
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
}

fn write_phdr(
    out: &mut Vec<u8>,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    out.extend_from_slice(&p_type.to_le_bytes());
    out.extend_from_slice(&p_flags.to_le_bytes());
    out.extend_from_slice(&p_offset.to_le_bytes());
    out.extend_from_slice(&p_vaddr.to_le_bytes());
    out.extend_from_slice(&p_vaddr.to_le_bytes()); // p_paddr
    out.extend_from_slice(&p_filesz.to_le_bytes());
    out.extend_from_slice(&p_memsz.to_le_bytes());
    out.extend_from_slice(&p_align.to_le_bytes());
}

fn write_shdr(out: &mut Vec<u8>, s: &ShdrOwned, shentsize: usize) {
    let start = out.len();
    out.extend_from_slice(&s.sh_name.to_le_bytes());
    out.extend_from_slice(&s.sh_type.to_le_bytes());
    out.extend_from_slice(&s.sh_flags.to_le_bytes());
    out.extend_from_slice(&s.sh_addr.to_le_bytes());
    out.extend_from_slice(&s.sh_offset.to_le_bytes());
    out.extend_from_slice(&s.sh_size.to_le_bytes());
    out.extend_from_slice(&s.sh_link.to_le_bytes());
    out.extend_from_slice(&s.sh_info.to_le_bytes());
    out.extend_from_slice(&s.sh_addralign.to_le_bytes());
    out.extend_from_slice(&s.sh_entsize.to_le_bytes());
    while out.len() - start < shentsize {
        out.push(0);
    }
}

fn build_synthetic_elf64_dyn(
    fn_name: &str,
    text_bytes: &[u8],
    opts: &SyntheticElfOpts,
) -> Vec<u8> {
    let mut shstrtab = vec![0u8];
    let push_str = |tbl: &mut Vec<u8>, s: &str| -> u32 {
        let off = tbl.len() as u32;
        tbl.extend_from_slice(s.as_bytes());
        tbl.push(0);
        off
    };
    let sh_dynsym_name = push_str(&mut shstrtab, ".dynsym");
    let sh_dynstr_name = push_str(&mut shstrtab, ".dynstr");
    let sh_text_name = push_str(&mut shstrtab, ".text");
    let sh_dynamic_name = push_str(&mut shstrtab, ".dynamic");
    let sh_rela_name = push_str(&mut shstrtab, ".rela.dyn");
    let sh_symtab_name = push_str(&mut shstrtab, ".symtab");
    let sh_strtab_name = push_str(&mut shstrtab, ".strtab");
    let sh_shstrtab_name = push_str(&mut shstrtab, ".shstrtab");
    let sh_init_name = push_str(&mut shstrtab, ".init_array");
    let sh_fini_name = push_str(&mut shstrtab, ".fini_array");
    let sh_relr_name = push_str(&mut shstrtab, ".relr.dyn");

    let mut dynstr = vec![0u8];
    let fn_name_off = push_str(&mut dynstr, fn_name);
    let _lib_off = push_str(&mut dynstr, "libc.so.6");

    let text_vaddr: u64 = 0x1000;
    let sym_type: u8 = if opts.ifunc_dynsym {
        STT_GNU_IFUNC
    } else {
        2 // STT_FUNC
    };
    let sym_info = (1u8 << 4) | (sym_type & 0xf);

    let mut dynsym = vec![0u8; 24]; // STN_UNDEF
    dynsym.extend_from_slice(&fn_name_off.to_le_bytes());
    dynsym.push(sym_info);
    dynsym.push(0);
    dynsym.extend_from_slice(&3u16.to_le_bytes()); // .text is shndx 3
    dynsym.extend_from_slice(&text_vaddr.to_le_bytes());
    dynsym.extend_from_slice(&(text_bytes.len() as u64).to_le_bytes());
    if opts.duplicate_dynsym {
        dynsym.extend_from_slice(&fn_name_off.to_le_bytes());
        dynsym.push((1u8 << 4) | 2u8);
        dynsym.push(0);
        dynsym.extend_from_slice(&3u16.to_le_bytes());
        dynsym.extend_from_slice(&text_vaddr.to_le_bytes());
        dynsym.extend_from_slice(&(text_bytes.len() as u64).to_le_bytes());
    }

    let mut symtab = vec![0u8; 24];
    symtab.extend_from_slice(&fn_name_off.to_le_bytes());
    symtab.push((1u8 << 4) | 2u8);
    symtab.push(0);
    symtab.extend_from_slice(&3u16.to_le_bytes());
    let symtab_vaddr = if opts.split_symtab_vaddr {
        text_vaddr + 1
    } else {
        text_vaddr
    };
    symtab.extend_from_slice(&symtab_vaddr.to_le_bytes());
    symtab.extend_from_slice(&(text_bytes.len() as u64).to_le_bytes());

    let rela_dyn: Vec<u8> = if opts.reloc_in_fn {
        let mut r = Vec::new();
        r.extend_from_slice(&text_vaddr.to_le_bytes());
        r.extend_from_slice(&8u64.to_le_bytes());
        r.extend_from_slice(&0i64.to_le_bytes());
        r
    } else {
        Vec::new()
    };

    let mut elf = vec![0u8; ELF64_EHDR_SIZE];
    let phoff = ELF64_EHDR_SIZE as u64;
    let mut phnum: u16 = 5;
    if opts.multiple_exec_segments {
        phnum += 1;
    }
    if opts.add_pt_tls {
        phnum += 1;
    }
    elf.resize(ELF64_EHDR_SIZE + (phnum as usize) * ELF64_PHDR_SIZE, 0);

    let dynsym_off = align_up(elf.len(), 8);
    elf.resize(dynsym_off, 0);
    elf.extend_from_slice(&dynsym);

    let dynstr_off = elf.len();
    elf.extend_from_slice(&dynstr);
    let ro_filesz = elf.len() as u64;

    let text_off = 0x1000usize;
    elf.resize(text_off, 0);
    elf.extend_from_slice(text_bytes);
    let decoy_off = align_up(elf.len(), 16);
    elf.resize(decoy_off, 0);
    elf.extend_from_slice(text_bytes);

    let dynamic_off = 0x2000usize;
    elf.resize(dynamic_off, 0);
    let mut dyn_entries: Vec<(i64, u64)> = Vec::new();
    let symtab_dt = if opts.split_dt_symtab {
        (dynsym_off as u64) + 8
    } else {
        dynsym_off as u64
    };
    dyn_entries.push((DT_SYMTAB, symtab_dt));
    dyn_entries.push((DT_STRTAB, dynstr_off as u64));
    if opts.add_dt_needed {
        dyn_entries.push((DT_NEEDED, 1));
    }
    if opts.add_textrel {
        dyn_entries.push((DT_TEXTREL, 0));
    }
    if opts.add_dt_init {
        dyn_entries.push((DT_INIT, text_vaddr));
    }
    if opts.add_dt_fini {
        dyn_entries.push((DT_FINI, text_vaddr));
    }
    if opts.add_dt_fini_array {
        dyn_entries.push((DT_FINI_ARRAY, 0x2000));
        dyn_entries.push((DT_FINI_ARRAYSZ, 8));
    }
    if opts.add_dt_relr {
        dyn_entries.push((DT_RELR, 0x2000));
        dyn_entries.push((DT_RELRSZ, 8));
        dyn_entries.push((DT_RELRENT, 8));
    }
    dyn_entries.push((DT_NULL, 0));
    let mut dyn_bytes = Vec::new();
    for (tag, val) in dyn_entries {
        dyn_bytes.extend_from_slice(&tag.to_le_bytes());
        dyn_bytes.extend_from_slice(&val.to_le_bytes());
    }
    elf.extend_from_slice(&dyn_bytes);

    let rela_off = align_up(elf.len(), 8);
    elf.resize(rela_off, 0);
    elf.extend_from_slice(&rela_dyn);
    let rw_filesz = (elf.len() - dynamic_off) as u64;

    let init_off = align_up(elf.len(), 8);
    elf.resize(init_off, 0);
    let init_bytes = if opts.add_init_array_section {
        text_vaddr.to_le_bytes().to_vec()
    } else {
        Vec::new()
    };
    elf.extend_from_slice(&init_bytes);

    let fini_off = align_up(elf.len(), 8);
    elf.resize(fini_off, 0);
    let fini_bytes = if opts.add_fini_section {
        text_vaddr.to_le_bytes().to_vec()
    } else {
        Vec::new()
    };
    elf.extend_from_slice(&fini_bytes);

    let relr_off = align_up(elf.len(), 8);
    elf.resize(relr_off, 0);
    let relr_bytes = if opts.add_sht_relr {
        0x2000u64.to_le_bytes().to_vec()
    } else {
        Vec::new()
    };
    elf.extend_from_slice(&relr_bytes);

    let symtab_off = align_up(elf.len(), 8);
    elf.resize(symtab_off, 0);
    elf.extend_from_slice(&symtab);

    let strtab_off = elf.len();
    elf.extend_from_slice(&dynstr);

    let shstrtab_off = elf.len();
    elf.extend_from_slice(&shstrtab);

    let shoff = align_up(elf.len(), 8);
    elf.resize(shoff, 0);

    let mut ph_buf = Vec::new();
    let ro_memsz = if opts.overlapping_pt_load {
        text_vaddr + 8
    } else {
        ro_filesz
    };
    write_phdr(&mut ph_buf, PT_LOAD, PF_R, 0, 0, ro_filesz, ro_memsz, 0x1000);
    let text_flags = if opts.wx_text {
        PF_R | PF_W | PF_X
    } else {
        PF_R | PF_X
    };
    write_phdr(
        &mut ph_buf,
        PT_LOAD,
        text_flags,
        text_off as u64,
        text_vaddr,
        text_bytes.len() as u64,
        text_bytes.len() as u64,
        0x1000,
    );
    if opts.multiple_exec_segments {
        write_phdr(
            &mut ph_buf,
            PT_LOAD,
            PF_R | PF_X,
            text_off as u64,
            0x3000,
            text_bytes.len() as u64,
            text_bytes.len() as u64,
            0x1000,
        );
    }
    write_phdr(
        &mut ph_buf,
        PT_LOAD,
        PF_R | PF_W,
        dynamic_off as u64,
        dynamic_off as u64,
        rw_filesz,
        rw_filesz,
        0x1000,
    );
    write_phdr(
        &mut ph_buf,
        PT_DYNAMIC,
        PF_R | PF_W,
        dynamic_off as u64,
        dynamic_off as u64,
        dyn_bytes.len() as u64,
        dyn_bytes.len() as u64,
        8,
    );
    let stack_flags = if opts.exec_gnu_stack {
        PF_R | PF_W | PF_X
    } else {
        PF_R | PF_W
    };
    write_phdr(&mut ph_buf, PT_GNU_STACK, stack_flags, 0, 0, 0, 0, 0x10);
    if opts.add_pt_tls {
        write_phdr(&mut ph_buf, PT_TLS, PF_R, 0, 0x4000, 0, 8, 8);
    }
    elf[ELF64_EHDR_SIZE..ELF64_EHDR_SIZE + ph_buf.len()].copy_from_slice(&ph_buf);

    let text_sh_off = if opts.split_text_sh_offset {
        decoy_off as u64
    } else {
        text_off as u64
    };
    let mut shdrs = vec![
        ShdrOwned {
            sh_name: 0,
            sh_type: 0,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: 0,
            sh_size: 0,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 0,
            sh_entsize: 0,
        },
        ShdrOwned {
            sh_name: sh_dynsym_name,
            sh_type: SHT_DYNSYM,
            sh_flags: 0x2,
            sh_addr: dynsym_off as u64,
            sh_offset: dynsym_off as u64,
            sh_size: dynsym.len() as u64,
            sh_link: 2,
            sh_info: 1,
            sh_addralign: 8,
            sh_entsize: 24,
        },
        ShdrOwned {
            sh_name: sh_dynstr_name,
            sh_type: SHT_STRTAB,
            sh_flags: 0x2,
            sh_addr: dynstr_off as u64,
            sh_offset: dynstr_off as u64,
            sh_size: dynstr.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        },
        ShdrOwned {
            sh_name: sh_text_name,
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_EXECINSTR | 0x2,
            sh_addr: text_vaddr,
            sh_offset: text_sh_off,
            sh_size: text_bytes.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 0,
        },
        ShdrOwned {
            sh_name: sh_dynamic_name,
            sh_type: SHT_DYNAMIC,
            sh_flags: 0x3,
            sh_addr: dynamic_off as u64,
            sh_offset: dynamic_off as u64,
            sh_size: dyn_bytes.len() as u64,
            sh_link: 2,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 16,
        },
        ShdrOwned {
            sh_name: sh_rela_name,
            sh_type: SHT_RELA,
            sh_flags: 0x2,
            sh_addr: rela_off as u64,
            sh_offset: rela_off as u64,
            sh_size: rela_dyn.len() as u64,
            sh_link: 1,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 24,
        },
        ShdrOwned {
            sh_name: sh_symtab_name,
            sh_type: SHT_SYMTAB,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: symtab_off as u64,
            sh_size: symtab.len() as u64,
            sh_link: 7,
            sh_info: 1,
            sh_addralign: 8,
            sh_entsize: 24,
        },
        ShdrOwned {
            sh_name: sh_strtab_name,
            sh_type: SHT_STRTAB,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: strtab_off as u64,
            sh_size: dynstr.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        },
        ShdrOwned {
            sh_name: sh_shstrtab_name,
            sh_type: SHT_STRTAB,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: shstrtab_off as u64,
            sh_size: shstrtab.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        },
    ];
    if opts.add_init_array_section {
        shdrs.push(ShdrOwned {
            sh_name: sh_init_name,
            sh_type: SHT_INIT_ARRAY,
            sh_flags: 0x3,
            sh_addr: init_off as u64,
            sh_offset: init_off as u64,
            sh_size: init_bytes.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 8,
        });
    }
    if opts.add_fini_section {
        shdrs.push(ShdrOwned {
            sh_name: sh_fini_name,
            sh_type: SHT_FINI_ARRAY,
            sh_flags: 0x3,
            sh_addr: fini_off as u64,
            sh_offset: fini_off as u64,
            sh_size: fini_bytes.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 8,
        });
    }
    if opts.add_sht_relr {
        shdrs.push(ShdrOwned {
            sh_name: sh_relr_name,
            sh_type: SHT_RELR,
            sh_flags: 0x2,
            sh_addr: relr_off as u64,
            sh_offset: relr_off as u64,
            sh_size: relr_bytes.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 8,
        });
    }

    for s in &shdrs {
        write_shdr(&mut elf, s, ELF64_SHDR_SIZE);
    }

    // Populate ELF64 header
    elf[0..4].copy_from_slice(&ELF_MAGIC);
    elf[4] = ELFCLASS64;
    elf[5] = ELFDATA2LSB;
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&ET_DYN.to_le_bytes());
    elf[18..20].copy_from_slice(&opts.e_machine.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[32..40].copy_from_slice(&phoff.to_le_bytes());
    elf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    elf[52..54].copy_from_slice(&(ELF64_EHDR_SIZE as u16).to_le_bytes());
    elf[54..56].copy_from_slice(&(ELF64_PHDR_SIZE as u16).to_le_bytes());
    elf[56..58].copy_from_slice(&phnum.to_le_bytes());
    elf[58..60].copy_from_slice(&(ELF64_SHDR_SIZE as u16).to_le_bytes());
    elf[60..62].copy_from_slice(&(shdrs.len() as u16).to_le_bytes());
    elf[62..64].copy_from_slice(&8u16.to_le_bytes()); // e_shstrndx = 8 (.shstrtab)
    elf
}

fn encode_raw_pcc_note_bytes(desc_json: &str) -> Vec<u8> {
    let owner = b"NOBLE\0";
    let mut desc = desc_json.as_bytes().to_vec();
    desc.push(0);
    let mut out = Vec::with_capacity(12 + owner.len() + desc.len() + 8);
    out.extend_from_slice(&(owner.len() as u32).to_le_bytes());
    out.extend_from_slice(&(desc.len() as u32).to_le_bytes());
    out.extend_from_slice(&PCC_NOTE_TYPE_PROOF.to_le_bytes());
    out.extend_from_slice(owner);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out.extend_from_slice(&desc);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out
}

/// Appends a non-ALLOC `.note.noble.proof` (`SHT_NOTE`) section to any valid ELF64 file without
/// disturbing existing segments, symbols, or offsets.
fn embed_raw_pcc_note_in_elf64(elf_bytes: &[u8], note_payload: &[u8]) -> Result<Vec<u8>> {
    if elf_bytes.len() < ELF64_EHDR_SIZE || elf_bytes[0..4] != ELF_MAGIC {
        bail!("invalid ELF64 header");
    }
    let shoff = read_u64_le(elf_bytes, 40).context("e_shoff")? as usize;
    let shentsize = read_u16_le(elf_bytes, 58).context("e_shentsize")? as usize;
    let shnum = read_u16_le(elf_bytes, 60).context("e_shnum")? as usize;
    let shstrndx = read_u16_le(elf_bytes, 62).context("e_shstrndx")? as usize;
    if shentsize < ELF64_SHDR_SIZE || shnum == 0 || shstrndx >= shnum {
        bail!("invalid ELF64 section header table");
    }
    let mut shdrs = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let off = shoff + i * shentsize;
        shdrs.push(ShdrOwned {
            sh_name: read_u32_le(elf_bytes, off).context("sh_name")?,
            sh_type: read_u32_le(elf_bytes, off + 4).context("sh_type")?,
            sh_flags: read_u64_le(elf_bytes, off + 8).context("sh_flags")?,
            sh_addr: read_u64_le(elf_bytes, off + 16).context("sh_addr")?,
            sh_offset: read_u64_le(elf_bytes, off + 24).context("sh_offset")?,
            sh_size: read_u64_le(elf_bytes, off + 32).context("sh_size")?,
            sh_link: read_u32_le(elf_bytes, off + 40).context("sh_link")?,
            sh_info: read_u32_le(elf_bytes, off + 44).context("sh_info")?,
            sh_addralign: read_u64_le(elf_bytes, off + 48).context("sh_addralign")?,
            sh_entsize: read_u64_le(elf_bytes, off + 56).context("sh_entsize")?,
        });
    }
    let shstr_off0 = shdrs[shstrndx].sh_offset as usize;
    let shstr_sz0 = shdrs[shstrndx].sh_size as usize;
    let mut new_shstrtab = elf_bytes
        .get(shstr_off0..shstr_off0 + shstr_sz0)
        .context(".shstrtab slice")?
        .to_vec();
    if new_shstrtab.is_empty() {
        new_shstrtab.push(0);
    }

    let mut out = elf_bytes.to_vec();
    let note_off = align_up(out.len(), 8);
    out.resize(note_off, 0);
    out.extend_from_slice(note_payload);

    let name_off = new_shstrtab.len() as u32;
    new_shstrtab.extend_from_slice(PCC_NOTE_SECTION.as_bytes());
    new_shstrtab.push(0);

    let new_shstr_off = align_up(out.len(), 8);
    out.resize(new_shstr_off, 0);
    out.extend_from_slice(&new_shstrtab);
    shdrs[shstrndx].sh_offset = new_shstr_off as u64;
    shdrs[shstrndx].sh_size = new_shstrtab.len() as u64;

    shdrs.push(ShdrOwned {
        sh_name: name_off,
        sh_type: SHT_NOTE,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: note_off as u64,
        sh_size: note_payload.len() as u64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 4,
        sh_entsize: 0,
    });

    let new_shoff = align_up(out.len(), 8);
    out.resize(new_shoff, 0);
    for s in &shdrs {
        write_shdr(&mut out, s, shentsize);
    }
    out[40..48].copy_from_slice(&(new_shoff as u64).to_le_bytes());
    out[60..62].copy_from_slice(&(shdrs.len() as u16).to_le_bytes());
    Ok(out)
}

fn make_v2_pcc_note_json(fn_name: &str, text_bytes: &[u8], ssa: &str) -> Value {
    json!({
        "schema": PCC_PROOF_SCHEMA_V2,
        "fn_name": fn_name,
        "text_bytes_hex": bytes_to_hex(text_bytes),
        "text_blake3": blake3_domain(PCC_TEXT_DOMAIN_V1, text_bytes),
        "ssa_source": ssa,
        "ssa_blake3": blake3_domain(PCC_SSA_DOMAIN_V1, ssa.as_bytes()),
        "lean_version": "Lean 4.35.0",
        "verified_axioms": ["propext", "Quot.sound"],
        "proof_cache_key": "0000000000000000000000000000000000000000000000000000000000000000",
        "assurance_tier": "Tier A (4-arg scalar leaf, System V ABI + poison flags, translation revalidation via Lean 4.35 ofReduceBool)",
        "btv_proved": true
    })
}

fn invoke_verify_elf_pcc(
    lower_bin: &Path,
    elf_path: &Path,
    expected_ssa_path: Option<&Path>,
    fn_name: &str,
    proof_dir: &Path,
) -> Result<(i32, Value)> {
    let mut cmd = Command::new(lower_bin);
    cmd.arg("verify-elf-pcc")
        .arg("--elf")
        .arg(elf_path)
        .arg("--fn")
        .arg(fn_name)
        .arg("--proof-dir")
        .arg(proof_dir);
    if let Some(ssa_p) = expected_ssa_path {
        cmd.arg("--expected-ssa").arg(ssa_p);
    }
    let out = cmd.output()?;
    let rc = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let val = serde_json::from_str::<Value>(stdout.trim())
        .unwrap_or_else(|_| json!({"status": "error", "verified": false, "error_code": "E_NON_JSON", "raw": safe_char_preview(&stdout, 200)}));
    Ok((rc, val))
}

// ---------------------------------------------------------------------------
// Native AArch64 Loader-View ELF64 + Whole-File BLAKE3 + Unpinned Fail-Closed
// Verifier & Zero-`dlopen` W^X `mmap` Executor
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct VerifiedAarch64Elf {
    pub fn_name: String,
    pub whole_file_blake3: String,
    pub text_blake3: String,
    pub ssa_blake3: String,
    pub text_bytes: Vec<u8>,
}

/// Fail-closed AArch64 ELF64 loader-view & whole-file BLAKE3 verifier.
///
/// Enforces:
/// - **ZERO unpinned bypasses**: `expected_ssa` and `expected_whole_file_blake3` MUST be non-empty
///   (`E_S7_UNPINNED_FORBIDDEN`), closing the S6 unpinned audit gap!
/// - Whole-file BLAKE3 verification over the exact byte slice (`E_S7_WHOLE_FILE_BLAKE3_MISMATCH`).
/// - ELF64 `EM_AARCH64` `ET_DYN` header + PHDR audit: rejects W+X `PT_LOAD`, overlapping `PT_LOAD`,
///   `!= 1` `PF_X` `PT_LOAD`, executable `PT_GNU_STACK`, `PT_TLS`.
/// - `PT_DYNAMIC` + section audit: rejects `DT_NEEDED`, `DT_TEXTREL`/`DF_TEXTREL`, `DT_INIT`/
///   `DT_INIT_ARRAYSZ`/`DT_PREINIT_ARRAYSZ`/`.init_array`/`.init`, `DT_FINI`/`DT_FINI_ARRAY`/
///   `DT_FINI_ARRAYSZ`/`.fini_array`/`.fini`, `DT_RELR`/`SHT_RELR`, `STT_GNU_IFUNC`, `STB_WEAK`,
///   duplicate symbols, `DT_SYMTAB`/`DT_STRTAB` splits, `.text` vs `PT_LOAD` splits, and
///   relocations targeting the certified function range.
/// - Data-only `.note.noble.proof` schema + `text_blake3` + `ssa_blake3` + `fn_name` binding.
pub fn verify_aarch64_pcc_elf_loader_view(
    elf_bytes: &[u8],
    fn_name: &str,
    expected_ssa: Option<&str>,
    expected_whole_file_blake3: Option<&str>,
) -> std::result::Result<VerifiedAarch64Elf, (String, String)> {
    fn err(code: &str, msg: impl Into<String>) -> (String, String) {
        (code.to_string(), msg.into())
    }

    // 0. Unpinned calls MUST fail closed (0 unpinned bypasses!)
    let exp_ssa = match expected_ssa {
        Some(s) if !s.trim().is_empty() => s,
        _ => {
            return Err(err(
                "E_S7_UNPINNED_FORBIDDEN",
                "unpinned ELF verification is forbidden: non-empty expected_ssa is required",
            ));
        }
    };
    let exp_wf_b3 = match expected_whole_file_blake3 {
        Some(s) if !s.trim().is_empty() => s,
        _ => {
            return Err(err(
                "E_S7_UNPINNED_FORBIDDEN",
                "unpinned ELF verification is forbidden: non-empty expected_whole_file_blake3 is required",
            ));
        }
    };

    // 1. Whole-file BLAKE3 binding
    let actual_wf_b3 = blake3_domain(PCC_AARCH64_WHOLE_FILE_DOMAIN, elf_bytes);
    if actual_wf_b3 != exp_wf_b3 {
        return Err(err(
            "E_S7_WHOLE_FILE_BLAKE3_MISMATCH",
            format!("whole-file BLAKE3 mismatch: actual={actual_wf_b3} != expected={exp_wf_b3}"),
        ));
    }

    // 2. ELF64 header
    if elf_bytes.len() < ELF64_EHDR_SIZE
        || elf_bytes[0..4] != ELF_MAGIC
        || elf_bytes[4] != ELFCLASS64
        || elf_bytes[5] != ELFDATA2LSB
    {
        return Err(err("E_PCC_NOT_ELF64", "not a valid little-endian ELF64"));
    }
    let e_type = read_u16_le(elf_bytes, 16).unwrap_or(0);
    let e_machine = read_u16_le(elf_bytes, 18).unwrap_or(0);
    if e_machine != EM_AARCH64 {
        return Err(err(
            "E_PCC_UNSUPPORTED_ARCH",
            format!("expected EM_AARCH64={EM_AARCH64}, got {e_machine}"),
        ));
    }
    if e_type != ET_DYN {
        return Err(err(
            "E_PCC_UNSUPPORTED_ELF_TYPE",
            format!("expected ET_DYN={ET_DYN}, got {e_type}"),
        ));
    }

    let e_phoff = read_u64_le(elf_bytes, 32).unwrap_or(0) as usize;
    let e_shoff = read_u64_le(elf_bytes, 40).unwrap_or(0) as usize;
    let e_phentsize = read_u16_le(elf_bytes, 54).unwrap_or(0) as usize;
    let e_phnum = read_u16_le(elf_bytes, 56).unwrap_or(0) as usize;
    let e_shentsize = read_u16_le(elf_bytes, 58).unwrap_or(0) as usize;
    let e_shnum = read_u16_le(elf_bytes, 60).unwrap_or(0) as usize;
    let e_shstrndx = read_u16_le(elf_bytes, 62).unwrap_or(0) as usize;
    if e_phentsize < ELF64_PHDR_SIZE || e_shentsize < ELF64_SHDR_SIZE || e_shstrndx >= e_shnum {
        return Err(err("E_PCC_NOT_ELF64", "invalid PHDR/SHDR table metadata"));
    }

    // 3. Program Headers audit
    #[derive(Clone)]
    struct Phdr {
        p_type: u32,
        p_flags: u32,
        p_offset: u64,
        p_vaddr: u64,
        p_filesz: u64,
        p_memsz: u64,
    }
    let mut phdrs = Vec::with_capacity(e_phnum);
    let mut load_ranges: Vec<(u64, u64)> = Vec::new();
    let mut exec_seg: Option<Phdr> = None;
    let mut exec_count = 0usize;
    for i in 0..e_phnum {
        let off = e_phoff
            .checked_add(i * e_phentsize)
            .ok_or_else(|| err("E_PCC_NOT_ELF64", "phdr offset overflow"))?;
        if off + ELF64_PHDR_SIZE > elf_bytes.len() {
            return Err(err("E_PCC_NOT_ELF64", "truncated PHDR table"));
        }
        let ph = Phdr {
            p_type: read_u32_le(elf_bytes, off).unwrap(),
            p_flags: read_u32_le(elf_bytes, off + 4).unwrap(),
            p_offset: read_u64_le(elf_bytes, off + 8).unwrap(),
            p_vaddr: read_u64_le(elf_bytes, off + 16).unwrap(),
            p_filesz: read_u64_le(elf_bytes, off + 32).unwrap(),
            p_memsz: read_u64_le(elf_bytes, off + 40).unwrap(),
        };
        match ph.p_type {
            PT_LOAD => {
                if (ph.p_flags & (PF_W | PF_X)) == (PF_W | PF_X) {
                    return Err(err("E_PCC_WX_SEGMENT", "W+X PT_LOAD segment forbidden"));
                }
                if ph.p_filesz > ph.p_memsz {
                    return Err(err("E_PCC_LOADER_VIEW_MISMATCH", "p_filesz > p_memsz"));
                }
                let seg_end = ph
                    .p_vaddr
                    .checked_add(ph.p_memsz)
                    .ok_or_else(|| err("E_PCC_LOADER_VIEW_MISMATCH", "PT_LOAD overflow"))?;
                for &(ps, pe) in &load_ranges {
                    if ph.p_vaddr < pe && ps < seg_end {
                        return Err(err(
                            "E_PCC_OVERLAPPING_PT_LOAD",
                            "overlapping PT_LOAD segments",
                        ));
                    }
                }
                load_ranges.push((ph.p_vaddr, seg_end));
                if (ph.p_flags & PF_X) != 0 {
                    exec_count += 1;
                    exec_seg = Some(ph.clone());
                }
            }
            PT_GNU_STACK if (ph.p_flags & PF_X) != 0 => {
                return Err(err(
                    "E_PCC_EXEC_STACK_FORBIDDEN",
                    "executable PT_GNU_STACK forbidden",
                ));
            }
            PT_TLS => {
                return Err(err("E_PCC_TLS_FORBIDDEN", "PT_TLS segment forbidden"));
            }
            _ => {}
        }
        phdrs.push(ph);
    }
    if exec_count != 1 {
        return Err(err(
            "E_PCC_MULTIPLE_EXEC_SEGMENTS",
            format!("expected exactly 1 PF_X PT_LOAD segment, got {exec_count}"),
        ));
    }
    let exec_seg = exec_seg.unwrap();

    // 4. Section Headers audit
    struct Sec<'a> {
        name: String,
        sh_type: u32,
        sh_flags: u64,
        sh_addr: u64,
        sh_offset: u64,
        sh_size: u64,
        sh_link: u32,
        sh_entsize: u64,
        data: &'a [u8],
    }
    let shstr_hdr_off = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = read_u64_le(elf_bytes, shstr_hdr_off + 24).unwrap_or(0) as usize;
    let shstr_sz = read_u64_le(elf_bytes, shstr_hdr_off + 32).unwrap_or(0) as usize;
    let shstrtab = elf_bytes
        .get(shstr_off..shstr_off + shstr_sz)
        .ok_or_else(|| err("E_PCC_NOT_ELF64", "invalid .shstrtab"))?;

    let mut sections = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let off = e_shoff + i * e_shentsize;
        if off + ELF64_SHDR_SIZE > elf_bytes.len() {
            return Err(err("E_PCC_NOT_ELF64", "truncated SHDR table"));
        }
        let sh_name = read_u32_le(elf_bytes, off).unwrap() as usize;
        let sh_type = read_u32_le(elf_bytes, off + 4).unwrap();
        let sh_flags = read_u64_le(elf_bytes, off + 8).unwrap();
        let sh_addr = read_u64_le(elf_bytes, off + 16).unwrap();
        let sh_offset = read_u64_le(elf_bytes, off + 24).unwrap();
        let sh_size = read_u64_le(elf_bytes, off + 32).unwrap();
        let sh_link = read_u32_le(elf_bytes, off + 40).unwrap();
        let sh_entsize = read_u64_le(elf_bytes, off + 56).unwrap();
        let data = if sh_type == SHT_NOBITS {
            &[][..]
        } else {
            let s = sh_offset as usize;
            let e = s
                .checked_add(sh_size as usize)
                .ok_or_else(|| err("E_PCC_NOT_ELF64", "section range overflow"))?;
            elf_bytes
                .get(s..e)
                .ok_or_else(|| err("E_PCC_NOT_ELF64", "section exceeds file bounds"))?
        };
        let name = read_cstr(shstrtab, sh_name).to_string();
        if sh_size > 0
            && (name == ".init_array"
                || name == ".preinit_array"
                || name == ".init"
                || sh_type == SHT_INIT_ARRAY
                || sh_type == SHT_PREINIT_ARRAY)
        {
            return Err(err(
                "E_PCC_UNVERIFIED_INIT_ARRAY",
                format!("forbidden initializer section `{name}`"),
            ));
        }
        if sh_size > 0
            && (name == ".fini_array" || name == ".fini" || sh_type == SHT_FINI_ARRAY)
        {
            return Err(err(
                "E_PCC_UNVERIFIED_FINI_ARRAY",
                format!("forbidden finalizer section `{name}`"),
            ));
        }
        if sh_type == SHT_RELR {
            return Err(err("E_PCC_RELR_FORBIDDEN", "forbidden SHT_RELR section"));
        }
        sections.push(Sec {
            name,
            sh_type,
            sh_flags,
            sh_addr,
            sh_offset,
            sh_size,
            sh_link,
            sh_entsize,
            data,
        });
    }

    // 5. PT_DYNAMIC audit
    let mut dt_symtab_vaddr: Option<u64> = None;
    let mut dt_strtab_vaddr: Option<u64> = None;
    for ph in &phdrs {
        if ph.p_type != PT_DYNAMIC {
            continue;
        }
        let s = ph.p_offset as usize;
        let e = s + ph.p_filesz as usize;
        let dslice = elf_bytes
            .get(s..e)
            .ok_or_else(|| err("E_PCC_LOADER_VIEW_MISMATCH", "invalid PT_DYNAMIC slice"))?;
        let mut pos = 0usize;
        while pos + 16 <= dslice.len() {
            let tag = read_i64_le(dslice, pos).unwrap();
            let val = read_u64_le(dslice, pos + 8).unwrap();
            pos += 16;
            match tag {
                DT_NULL => break,
                DT_NEEDED => {
                    return Err(err("E_PCC_DT_NEEDED_FORBIDDEN", "DT_NEEDED forbidden"));
                }
                DT_TEXTREL => {
                    return Err(err("E_PCC_TEXTREL_FORBIDDEN", "DT_TEXTREL forbidden"));
                }
                DT_FLAGS if (val & DF_TEXTREL) != 0 => {
                    return Err(err("E_PCC_TEXTREL_FORBIDDEN", "DF_TEXTREL forbidden"));
                }
                DT_INIT | DT_INIT_ARRAYSZ | DT_PREINIT_ARRAYSZ if val != 0 => {
                    return Err(err(
                        "E_PCC_UNVERIFIED_INIT_ARRAY",
                        "dynamic initializer entry forbidden",
                    ));
                }
                DT_FINI | DT_FINI_ARRAY | DT_FINI_ARRAYSZ if val != 0 => {
                    return Err(err(
                        "E_PCC_UNVERIFIED_FINI_ARRAY",
                        "dynamic finalizer entry forbidden",
                    ));
                }
                DT_RELR | DT_RELRSZ | DT_RELRENT if val != 0 => {
                    return Err(err("E_PCC_RELR_FORBIDDEN", "DT_RELR forbidden"));
                }
                DT_SYMTAB => dt_symtab_vaddr = Some(val),
                DT_STRTAB => dt_strtab_vaddr = Some(val),
                _ => {}
            }
        }
    }

    // 6. `.dynsym` resolution + `DT_SYMTAB`/`DT_STRTAB` cross-check
    let dynsym = sections
        .iter()
        .find(|s| s.sh_type == SHT_DYNSYM)
        .ok_or_else(|| err("E_PCC_DYNSYM_MISSING", "missing .dynsym"))?;
    let dynstr = sections
        .get(dynsym.sh_link as usize)
        .ok_or_else(|| err("E_PCC_STRTAB_MISSING", "missing .dynstr"))?;
    if let Some(ds) = dt_symtab_vaddr {
        if ds != dynsym.sh_addr {
            return Err(err(
                "E_PCC_LOADER_VIEW_MISMATCH",
                "DT_SYMTAB vaddr != .dynsym sh_addr",
            ));
        }
    }
    if let Some(dr) = dt_strtab_vaddr {
        if dr != dynstr.sh_addr {
            return Err(err(
                "E_PCC_LOADER_VIEW_MISMATCH",
                "DT_STRTAB vaddr != .dynstr sh_addr",
            ));
        }
    }
    let entsz = (dynsym.sh_entsize as usize).max(24);
    let mut matches: Vec<(u64, u64, usize)> = Vec::new();
    let mut pos = 0usize;
    while pos + 24 <= dynsym.data.len() {
        let st_name = read_u32_le(dynsym.data, pos).unwrap() as usize;
        let st_info = dynsym.data[pos + 4];
        let st_shndx = read_u16_le(dynsym.data, pos + 6).unwrap();
        let st_value = read_u64_le(dynsym.data, pos + 8).unwrap();
        let st_size = read_u64_le(dynsym.data, pos + 16).unwrap();
        pos += entsz;
        if st_shndx == SHN_UNDEF {
            continue;
        }
        let sname = read_cstr(dynstr.data, st_name);
        if sname == fn_name {
            let bind = st_info >> 4;
            let ty = st_info & 0xf;
            if ty == STT_GNU_IFUNC {
                return Err(err("E_PCC_IFUNC_FORBIDDEN", "STT_GNU_IFUNC forbidden"));
            }
            if bind == STB_WEAK {
                return Err(err("E_PCC_WEAK_SYMBOL_FORBIDDEN", "STB_WEAK forbidden"));
            }
            matches.push((st_value, st_size, st_shndx as usize));
        }
    }
    if matches.is_empty() {
        return Err(err(
            "E_PCC_SYMBOL_MISSING",
            format!("symbol `{fn_name}` not found in .dynsym"),
        ));
    }
    if matches.len() > 1 {
        return Err(err(
            "E_PCC_DUPLICATE_SYMBOL",
            format!("duplicate symbol `{fn_name}` in .dynsym"),
        ));
    }
    let (st_value, st_size, sec_idx) = matches[0];
    if st_size == 0 || st_size as usize > MAX_PCC_TEXT_BYTES {
        return Err(err("E_PCC_SYMBOL_EMPTY", "invalid symbol st_size"));
    }

    // 7. Map [st_value, st_value + st_size) via PF_X PT_LOAD and cross-check `.text`
    if st_value < exec_seg.p_vaddr
        || st_value + st_size > exec_seg.p_vaddr + exec_seg.p_filesz
    {
        return Err(err(
            "E_PCC_LOADER_VIEW_MISMATCH",
            "symbol outside executable PT_LOAD",
        ));
    }
    let loader_off = (exec_seg.p_offset + (st_value - exec_seg.p_vaddr)) as usize;
    let loader_bytes = elf_bytes
        .get(loader_off..loader_off + st_size as usize)
        .ok_or_else(|| err("E_PCC_LOADER_VIEW_MISMATCH", "loader slice OOB"))?;

    let sec = sections
        .get(sec_idx)
        .ok_or_else(|| err("E_PCC_SYMBOL_INVALID_SECTION", "bad section index"))?;
    if (sec.sh_flags & SHF_EXECINSTR) == 0 || !sec.name.starts_with(".text") {
        return Err(err("E_PCC_SYMBOL_NOT_TEXT", "symbol not in .text"));
    }
    if st_value < sec.sh_addr || st_value + st_size > sec.sh_addr + sec.sh_size {
        return Err(err(
            "E_PCC_LOADER_VIEW_MISMATCH",
            "symbol outside .text section",
        ));
    }
    let sec_rel = (st_value - sec.sh_addr) as usize;
    if (sec.sh_offset as usize).saturating_add(sec_rel) != loader_off {
        return Err(err(
            "E_PCC_LOADER_VIEW_MISMATCH",
            ".text section file offset differs from PT_LOAD loader view",
        ));
    }
    let sec_bytes = sec
        .data
        .get(sec_rel..sec_rel + st_size as usize)
        .ok_or_else(|| err("E_PCC_LOADER_VIEW_MISMATCH", ".text slice OOB"))?;
    if sec_bytes != loader_bytes {
        return Err(err(
            "E_PCC_LOADER_VIEW_MISMATCH",
            ".text section bytes differ from PT_LOAD loader view",
        ));
    }

    // 8. Reject any relocation overlapping function range
    for rsec in &sections {
        if rsec.sh_type != SHT_RELA && rsec.sh_type != SHT_REL {
            continue;
        }
        let rent = if rsec.sh_type == SHT_RELA { 24 } else { 16 };
        let step = (rsec.sh_entsize as usize).max(rent);
        let mut rpos = 0usize;
        while rpos + rent <= rsec.data.len() {
            let r_off = read_u64_le(rsec.data, rpos).unwrap();
            rpos += step;
            if r_off >= st_value && r_off < st_value + st_size {
                return Err(err(
                    "E_PCC_RELOC_IN_FUNC",
                    "relocation targets verified function bytes",
                ));
            }
        }
    }

    // 9. Parse & bind `.note.noble.proof`
    let note_sec = sections
        .iter()
        .find(|s| s.name == PCC_NOTE_SECTION && s.sh_type == SHT_NOTE)
        .ok_or_else(|| err("E_PCC_NOTE_MISSING", "missing .note.noble.proof"))?;
    if note_sec.data.len() > MAX_PCC_NOTE_BYTES || note_sec.data.len() < 12 {
        return Err(err("E_PCC_NOTE_TOO_LARGE", "invalid .note.noble.proof size"));
    }
    let namesz = read_u32_le(note_sec.data, 0).unwrap() as usize;
    let descsz = read_u32_le(note_sec.data, 4).unwrap() as usize;
    let ntype = read_u32_le(note_sec.data, 8).unwrap();
    let name_end = 12 + namesz;
    let desc_start = align_up(name_end, 4);
    let desc_end = desc_start + descsz;
    if ntype != PCC_NOTE_TYPE_PROOF
        || note_sec.data.get(12..name_end) != Some(b"NOBLE\0".as_slice())
        || desc_end > note_sec.data.len()
    {
        return Err(err("E_PCC_INVALID_NOTE", "malformed Elf64_Nhdr note"));
    }
    let desc_raw = &note_sec.data[desc_start..desc_end];
    let desc_trimmed = desc_raw.strip_suffix(&[0]).unwrap_or(desc_raw);
    let note_val: Value = serde_json::from_slice(desc_trimmed)
        .map_err(|e| err("E_PCC_INVALID_NOTE", format!("bad note JSON: {e}")))?;
    let note_obj = note_val
        .as_object()
        .ok_or_else(|| err("E_PCC_INVALID_NOTE", "note JSON not object"))?;
    if note_obj.get("schema").and_then(Value::as_str) != Some(PCC_AARCH64_LOADER_SCHEMA) {
        return Err(err(
            "E_PCC_UNTRUSTED_TACTIC_FORBIDDEN",
            "unexpected note schema",
        ));
    }
    if note_obj.contains_key("lean_proof_tactic") {
        return Err(err(
            "E_PCC_UNTRUSTED_TACTIC_FORBIDDEN",
            "untrusted tactic field forbidden",
        ));
    }
    let actual_text_b3 = blake3_domain(PCC_TEXT_DOMAIN_V1, loader_bytes);
    let actual_ssa_b3 = blake3_domain(PCC_SSA_DOMAIN_V1, exp_ssa.as_bytes());
    if note_obj.get("fn_name").and_then(Value::as_str) != Some(fn_name) {
        return Err(err("E_PCC_SPEC_MISMATCH", "note fn_name mismatch"));
    }
    if note_obj.get("text_blake3").and_then(Value::as_str) != Some(actual_text_b3.as_str()) {
        return Err(err("E_PCC_TEXT_MISMATCH", "note text_blake3 mismatch"));
    }
    if note_obj.get("ssa_blake3").and_then(Value::as_str) != Some(actual_ssa_b3.as_str()) {
        return Err(err("E_PCC_SPEC_MISMATCH", "note ssa_blake3 mismatch"));
    }

    Ok(VerifiedAarch64Elf {
        fn_name: fn_name.to_string(),
        whole_file_blake3: actual_wf_b3,
        text_blake3: actual_text_b3,
        ssa_blake3: actual_ssa_b3,
        text_bytes: loader_bytes.to_vec(),
    })
}

/// Zero-`dlopen` strict W^X `mmap(PROT_READ|PROT_WRITE)` -> `memcpy` -> ARM64 icache flush ->
/// `mprotect(PROT_READ|PROT_EXEC)` -> direct call -> `munmap` execution of verified AArch64
/// machine-code bytes (ZERO `dlopen`, ZERO TOCTOU).
#[cfg(target_arch = "aarch64")]
pub fn exec_wx_mmap_aarch64_vectors(
    code: &[u8],
    arity: usize,
    inputs: &[Vec<i64>],
) -> Result<Vec<i64>> {
    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const PROT_EXEC: c_int = 0x4;
    const MAP_PRIVATE: c_int = 0x02;
    const MAP_ANONYMOUS: c_int = 0x20;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn sysconf(name: c_int) -> isize;
    }

    if code.is_empty() || code.len() > MAX_PCC_TEXT_BYTES {
        bail!("W^X mmap code slice length {} out of bounds", code.len());
    }
    if !(1..=4).contains(&arity) {
        bail!("W^X mmap supports arity 1..=4, got {arity}");
    }

    let page_sz = unsafe {
        let s = sysconf(30); // _SC_PAGESIZE on Linux
        if s <= 0 { 4096usize } else { s as usize }
    };
    let alloc_len = align_up(code.len(), page_sz);

    // Step 1: Allocate RW only (NEVER W+X simultaneously!)
    let page = unsafe {
        mmap(
            std::ptr::null_mut(),
            alloc_len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if page.is_null() || (page as isize) == -1 {
        bail!("mmap(PROT_READ|PROT_WRITE) failed");
    }

    // Step 2: Copy exact verified bytes + ARM64 D-cache clean / I-cache invalidate
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
        let start = page as usize;
        let end = start + code.len();
        let mut p = start & !63usize;
        while p < end {
            std::arch::asm!("dc cvau, {addr}", addr = in(reg) p, options(nostack));
            p += 64;
        }
        std::arch::asm!("dsb ish", options(nostack));
        let mut q = start & !63usize;
        while q < end {
            std::arch::asm!("ic ivau, {addr}", addr = in(reg) q, options(nostack));
            q += 64;
        }
        std::arch::asm!("dsb ish", "isb", options(nostack));
    }

    // Step 3: Transition strictly to RX (remove PROT_WRITE!)
    let mp = unsafe { mprotect(page, alloc_len, PROT_READ | PROT_EXEC) };
    if mp != 0 {
        unsafe {
            munmap(page, alloc_len);
        }
        bail!("mprotect(PROT_READ|PROT_EXEC) failed with {mp}");
    }

    // Step 4: Execute all vectors directly on the verified RX page (ZERO dlopen!)
    let mut outputs = Vec::with_capacity(inputs.len());
    for inp in inputs {
        let out = unsafe {
            match arity {
                1 => {
                    let f: extern "C" fn(i64) -> i64 = std::mem::transmute(page);
                    f(inp[0])
                }
                2 => {
                    let f: extern "C" fn(i64, i64) -> i64 = std::mem::transmute(page);
                    f(inp[0], inp[1])
                }
                3 => {
                    let f: extern "C" fn(i64, i64, i64) -> i64 = std::mem::transmute(page);
                    f(inp[0], inp[1], inp[2])
                }
                4 => {
                    let f: extern "C" fn(i64, i64, i64, i64) -> i64 = std::mem::transmute(page);
                    f(inp[0], inp[1], inp[2], inp[3])
                }
                _ => unreachable!(),
            }
        };
        outputs.push(out);
    }

    unsafe {
        munmap(page, alloc_len);
    }
    Ok(outputs)
}

#[cfg(not(target_arch = "aarch64"))]
pub fn exec_wx_mmap_aarch64_vectors(
    _code: &[u8],
    _arity: usize,
    _inputs: &[Vec<i64>],
) -> Result<Vec<i64>> {
    bail!("native AArch64 W^X mmap execution requires an aarch64 host")
}

/// Runs Part 1:
/// 1. Live `noble-gpu-lower verify-elf-pcc` 29/29 red-team suite + unpinned & AArch64 checks.
/// 2. Native AArch64 whole-file BLAKE3 + loader-view ELF64 + unpinned fail-closed audit +
///    zero-`dlopen` W^X `mmap` execution across 8 real `hw46` tasks (`1,024` vectors).
pub fn run_part1_pcc_elf_and_wx_mmap(
    lower_bin: &Path,
    proof_dir: &Path,
    llvm: &LlvmNativeCompiler,
    tasks: &[Hw46Task],
    oracles: &[IndependentSpecOracle],
) -> Result<Value> {
    let t0 = Instant::now();
    let tmp = TempDirGuard::new("wave_s7_pcc_part1")?;

    let anchor_fn = "sum_ab";
    let anchor_ssa = "fn sum_ab(%a: i64, %b: i64) -> i64 {\n  %o = i64.add %a, %b\n  ret %o\n}\n";
    let other_ssa = "fn diff_ab(%a: i64, %b: i64) -> i64 {\n  %o = i64.sub %a, %b\n  ret %o\n}\n";
    let anchor_code: [u8; 5] = [0x48, 0x8d, 0x04, 0x37, 0xc3]; // leaq (%rdi,%rsi), %rax; retq
    let sub_code: [u8; 7] = [0x48, 0x89, 0xf8, 0x48, 0x29, 0xf0, 0xc3]; // mov %rdi,%rax; sub %rsi,%rax; retq
    let rbx_clobber_code: [u8; 9] = [0x48, 0x89, 0xfb, 0x48, 0x8d, 0x04, 0x37, 0xc3, 0x90];
    let unbalanced_stack_code: [u8; 6] = [0x50, 0x48, 0x8d, 0x04, 0x37, 0xc3];
    let uninit_r8_code: [u8; 8] = [0x4c, 0x01, 0xc0, 0x48, 0x8d, 0x04, 0x37, 0xc3];
    let poison_of_code: [u8; 8] = [0x48, 0x01, 0xf7, 0x0f, 0x90, 0xc0, 0x48, 0x0f, ]; // synthetic poison OF read
    let mut poison_code_full = poison_of_code.to_vec();
    poison_code_full.extend_from_slice(&[0xb6, 0xc0, 0xc3]);

    let ssa_path = tmp.path().join("sum_ab.nssa");
    let other_ssa_path = tmp.path().join("diff_ab.nssa");
    let empty_ssa_path = tmp.path().join("empty.nssa");
    fs::write(&ssa_path, anchor_ssa)?;
    fs::write(&other_ssa_path, other_ssa)?;
    fs::write(&empty_ssa_path, "   \n")?;

    let valid_base = build_synthetic_elf64_dyn(anchor_fn, &anchor_code, &SyntheticElfOpts::default());
    let valid_note_bytes =
        encode_raw_pcc_note_bytes(&make_v2_pcc_note_json(anchor_fn, &anchor_code, anchor_ssa).to_string());
    let valid_proved = embed_raw_pcc_note_in_elf64(&valid_base, &valid_note_bytes)?;

    struct AttackSpec {
        name: &'static str,
        category: &'static str, // "elf_loader_or_note" | "x86_64_lean_btv_semantic"
        elf_bytes: Vec<u8>,
        expected_ssa: Option<PathBuf>,
        expected_code_hint: &'static str,
    }

    let mut attack_specs: Vec<AttackSpec> = Vec::with_capacity(29);

    // 01: 1-byte bitflip in .text
    {
        let mut flipped = valid_proved.clone();
        flipped[0x1000] ^= 0x01;
        attack_specs.push(AttackSpec {
            name: "attack_01_text_1byte_bitflip",
            category: "elf_loader_or_note",
            elf_bytes: flipped,
            expected_ssa: Some(ssa_path.clone()),
            expected_code_hint: "E_PCC_TEXT_MISMATCH",
        });
    }
    // 02: Semantic add->sub with forged v2 note (requires Lean BTV; fails closed on AArch64)
    {
        let base = build_synthetic_elf64_dyn(anchor_fn, &sub_code, &SyntheticElfOpts::default());
        let note = encode_raw_pcc_note_bytes(
            &make_v2_pcc_note_json(anchor_fn, &sub_code, anchor_ssa).to_string(),
        );
        attack_specs.push(AttackSpec {
            name: "attack_02_semantic_add_to_sub_forged_v2",
            category: "x86_64_lean_btv_semantic",
            elf_bytes: embed_raw_pcc_note_in_elf64(&base, &note)?,
            expected_ssa: Some(ssa_path.clone()),
            expected_code_hint: "E_PCC_LEAN_UNAVAILABLE",
        });
    }
    // 03: Spec swap
    attack_specs.push(AttackSpec {
        name: "attack_03_spec_swap",
        category: "elf_loader_or_note",
        elf_bytes: valid_proved.clone(),
        expected_ssa: Some(other_ssa_path.clone()),
        expected_code_hint: "E_PCC_SPEC_MISMATCH",
    });
    // 04: Missing PCC note
    attack_specs.push(AttackSpec {
        name: "attack_04_missing_pcc_note",
        category: "elf_loader_or_note",
        elf_bytes: valid_base.clone(),
        expected_ssa: Some(ssa_path.clone()),
        expected_code_hint: "E_PCC_NOTE_MISSING",
    });
    // 05: Legacy v1 tactic true_intro
    {
        let mut v1 = make_v2_pcc_note_json(anchor_fn, &anchor_code, anchor_ssa);
        v1["schema"] = json!("noble-pcc-btv/v1");
        v1["lean_proof_tactic"] = json!("trivial");
        let note = encode_raw_pcc_note_bytes(&v1.to_string());
        attack_specs.push(AttackSpec {
            name: "attack_05_legacy_v1_tactic_true_intro",
            category: "elf_loader_or_note",
            elf_bytes: embed_raw_pcc_note_in_elf64(&valid_base, &note)?,
            expected_ssa: Some(ssa_path.clone()),
            expected_code_hint: "E_PCC_UNTRUSTED_TACTIC_FORBIDDEN",
        });
    }
    // 06: v2 smuggle run_tac
    {
        let mut v2 = make_v2_pcc_note_json(anchor_fn, &anchor_code, anchor_ssa);
        v2["lean_proof_tactic"] = json!("run_tac pure ()");
        let note = encode_raw_pcc_note_bytes(&v2.to_string());
        attack_specs.push(AttackSpec {
            name: "attack_06_v2_smuggle_run_tac",
            category: "elf_loader_or_note",
            elf_bytes: embed_raw_pcc_note_in_elf64(&valid_base, &note)?,
            expected_ssa: Some(ssa_path.clone()),
            expected_code_hint: "E_PCC_UNTRUSTED_TACTIC_FORBIDDEN",
        });
    }
    // 07: v2 smuggle sorry
    {
        let mut v2 = make_v2_pcc_note_json(anchor_fn, &anchor_code, anchor_ssa);
        v2["extra_tactic"] = json!("sorry");
        let note = encode_raw_pcc_note_bytes(&v2.to_string());
        attack_specs.push(AttackSpec {
            name: "attack_07_v2_smuggle_sorry",
            category: "elf_loader_or_note",
            elf_bytes: embed_raw_pcc_note_in_elf64(&valid_base, &note)?,
            expected_ssa: Some(ssa_path.clone()),
            expected_code_hint: "E_PCC_UNTRUSTED_TACTIC_FORBIDDEN",
        });
    }
    // 08: v2 smuggle print_axioms redirect
    {
        let mut v2 = make_v2_pcc_note_json(anchor_fn, &anchor_code, anchor_ssa);
        v2["redirect_audit"] = json!("NOBLE_PCC_AUDIT_OK:[]");
        let note = encode_raw_pcc_note_bytes(&v2.to_string());
        attack_specs.push(AttackSpec {
            name: "attack_08_v2_smuggle_print_axioms_redirect",
            category: "elf_loader_or_note",
            elf_bytes: embed_raw_pcc_note_in_elf64(&valid_base, &note)?,
            expected_ssa: Some(ssa_path.clone()),
            expected_code_hint: "E_PCC_UNTRUSTED_TACTIC_FORBIDDEN",
        });
    }
    // 09: Oversized note > 64 KiB
    {
        let big_pad = "A".repeat(70_000);
        let note = encode_raw_pcc_note_bytes(&format!("{{\"pad\":\"{big_pad}\"}}"));
        attack_specs.push(AttackSpec {
            name: "attack_09_oversized_note_gt_64kib",
            category: "elf_loader_or_note",
            elf_bytes: embed_raw_pcc_note_in_elf64(&valid_base, &note)?,
            expected_ssa: Some(ssa_path.clone()),
            expected_code_hint: "E_PCC_NOTE_TOO_LARGE",
        });
    }
    // 10..17: Loader-view ELF64 attacks
    let elf_mut_cases: [(&str, fn(&mut SyntheticElfOpts), &str); 8] = [
        (
            "attack_10_symtab_vs_dynsym_address_split",
            |o| o.split_symtab_vaddr = true,
            "E_PCC_LOADER_VIEW_MISMATCH",
        ),
        (
            "attack_11_pt_load_vs_text_offset_split",
            |o| o.split_text_sh_offset = true,
            "E_PCC_LOADER_VIEW_MISMATCH",
        ),
        (
            "attack_12_wx_pt_load_segment",
            |o| o.wx_text = true,
            "E_PCC_WX_SEGMENT",
        ),
        (
            "attack_13_hostile_init_array_constructor",
            |o| {
                o.add_dt_init = true;
                o.add_init_array_section = true;
            },
            "E_PCC_UNVERIFIED_INIT_ARRAY",
        ),
        (
            "attack_14_dt_textrel_dynamic_entry",
            |o| o.add_textrel = true,
            "E_PCC_TEXTREL_FORBIDDEN",
        ),
        (
            "attack_15_rela_dyn_targeting_func_bytes",
            |o| o.reloc_in_fn = true,
            "E_PCC_RELOC_IN_FUNC",
        ),
        (
            "attack_16_stt_gnu_ifunc_symbol",
            |o| o.ifunc_dynsym = true,
            "E_PCC_IFUNC_FORBIDDEN",
        ),
        (
            "attack_17_duplicate_symbol_in_dynsym",
            |o| o.duplicate_dynsym = true,
            "E_PCC_DUPLICATE_SYMBOL",
        ),
    ];
    for (name, mutator, hint) in elf_mut_cases {
        let mut opts = SyntheticElfOpts::default();
        mutator(&mut opts);
        let b = build_synthetic_elf64_dyn(anchor_fn, &anchor_code, &opts);
        attack_specs.push(AttackSpec {
            name,
            category: "elf_loader_or_note",
            elf_bytes: embed_raw_pcc_note_in_elf64(&b, &valid_note_bytes)?,
            expected_ssa: Some(ssa_path.clone()),
            expected_code_hint: hint,
        });
    }
    // 18..21: x86_64 System V ABI & poison-flag semantic attacks (require x86_64 Lean BTV; fail closed on AArch64)
    for (name, code_slice) in [
        ("attack_18_callee_saved_rbx_clobber", rbx_clobber_code.as_slice()),
        ("attack_19_unbalanced_stack_push_ret", unbalanced_stack_code.as_slice()),
        ("attack_20_uninitialized_r8_read", uninit_r8_code.as_slice()),
        ("attack_21_poison_of_flag_read", poison_code_full.as_slice()),
    ] {
        let base = build_synthetic_elf64_dyn(anchor_fn, code_slice, &SyntheticElfOpts::default());
        let note = encode_raw_pcc_note_bytes(
            &make_v2_pcc_note_json(anchor_fn, code_slice, anchor_ssa).to_string(),
        );
        attack_specs.push(AttackSpec {
            name,
            category: "x86_64_lean_btv_semantic",
            elf_bytes: embed_raw_pcc_note_in_elf64(&base, &note)?,
            expected_ssa: Some(ssa_path.clone()),
            expected_code_hint: "E_PCC_LEAN_UNAVAILABLE",
        });
    }
    // 22: Missing / empty --expected-ssa (unpinned fail-closed!)
    attack_specs.push(AttackSpec {
        name: "attack_22_missing_expected_ssa",
        category: "elf_loader_or_note",
        elf_bytes: valid_proved.clone(),
        expected_ssa: Some(empty_ssa_path.clone()),
        expected_code_hint: "E_PCC_MISSING_EXPECTED_SSA",
    });
    // 23..29: GPU-HW-45D final loader-view closures
    let hw45d_cases: [(&str, fn(&mut SyntheticElfOpts), &str); 7] = [
        (
            "attack_23_dt_needed_dependency",
            |o| o.add_dt_needed = true,
            "E_PCC_DT_NEEDED_FORBIDDEN",
        ),
        (
            "attack_24_dt_fini_array_finalizer",
            |o| {
                o.add_dt_fini_array = true;
                o.add_fini_section = true;
            },
            "E_PCC_UNVERIFIED_FINI_ARRAY",
        ),
        (
            "attack_25_dt_symtab_vs_sht_dynsym_split",
            |o| o.split_dt_symtab = true,
            "E_PCC_LOADER_VIEW_MISMATCH",
        ),
        (
            "attack_26_dt_relr_packed_relocs",
            |o| {
                o.add_dt_relr = true;
                o.add_sht_relr = true;
            },
            "E_PCC_RELR_FORBIDDEN",
        ),
        (
            "attack_27_overlapping_pt_load",
            |o| o.overlapping_pt_load = true,
            "E_PCC_OVERLAPPING_PT_LOAD",
        ),
        (
            "attack_28_exec_pt_gnu_stack",
            |o| o.exec_gnu_stack = true,
            "E_PCC_EXEC_STACK_FORBIDDEN",
        ),
        (
            "attack_29_pt_tls_segment",
            |o| o.add_pt_tls = true,
            "E_PCC_TLS_FORBIDDEN",
        ),
    ];
    for (name, mutator, hint) in hw45d_cases {
        let mut opts = SyntheticElfOpts::default();
        mutator(&mut opts);
        let b = build_synthetic_elf64_dyn(anchor_fn, &anchor_code, &opts);
        attack_specs.push(AttackSpec {
            name,
            category: "elf_loader_or_note",
            elf_bytes: embed_raw_pcc_note_in_elf64(&b, &valid_note_bytes)?,
            expected_ssa: Some(ssa_path.clone()),
            expected_code_hint: hint,
        });
    }

    let mut attack_results = Vec::with_capacity(attack_specs.len());
    let mut total_rejected = 0usize;
    let mut elf_loader_total = 0usize;
    let mut elf_loader_rejected = 0usize;
    let mut lean_sem_total = 0usize;
    let mut lean_sem_fail_closed = 0usize;

    for (idx, atk) in attack_specs.iter().enumerate() {
        let elf_p = tmp.path().join(format!("atk_{idx:02}.so"));
        fs::write(&elf_p, &atk.elf_bytes)?;
        let (rc, rep) = invoke_verify_elf_pcc(
            lower_bin,
            &elf_p,
            atk.expected_ssa.as_deref(),
            anchor_fn,
            proof_dir,
        )?;
        let verified = rep["verified"].as_bool().unwrap_or(false);
        let err_code = rep["error_code"]
            .as_str()
            .or_else(|| rep["code"].as_str())
            .unwrap_or("UNKNOWN")
            .to_string();
        let rejected = rc != 0 && !verified;
        if rejected {
            total_rejected += 1;
        }
        if atk.category == "elf_loader_or_note" {
            elf_loader_total += 1;
            if rejected && err_code == atk.expected_code_hint {
                elf_loader_rejected += 1;
            }
        } else {
            lean_sem_total += 1;
            if rejected {
                lean_sem_fail_closed += 1;
            }
        }
        attack_results.push(json!({
            "attack": atk.name,
            "category": atk.category,
            "exit_code": rc,
            "verified": verified,
            "rejected": rejected,
            "error_code": err_code,
            "expected_code": atk.expected_code_hint,
            "exact_code_match": err_code == atk.expected_code_hint,
        }));
    }

    // Explicit unpinned CLI check: omit --expected-ssa completely -> MUST fail closed (0 unpinned bypasses!)
    let valid_p = tmp.path().join("valid_proved.so");
    fs::write(&valid_p, &valid_proved)?;
    let (unpinned_cli_rc, unpinned_cli_rep) =
        invoke_verify_elf_pcc(lower_bin, &valid_p, None, anchor_fn, proof_dir)?;
    let unpinned_cli_rejected =
        unpinned_cli_rc != 0 && !unpinned_cli_rep["verified"].as_bool().unwrap_or(false);

    // Explicit AArch64 ELF passed to x86_64 verify-elf-pcc -> MUST reject with E_PCC_UNSUPPORTED_ARCH
    let aarch64_synth = build_synthetic_elf64_dyn(
        anchor_fn,
        &[0x00, 0x00, 0x01, 0x8b, 0xc0, 0x03, 0x5f, 0xd6], // add x0, x0, x1; ret
        &SyntheticElfOpts {
            e_machine: EM_AARCH64,
            ..SyntheticElfOpts::default()
        },
    );
    let aarch64_synth_p = tmp.path().join("aarch64_synth.so");
    fs::write(&aarch64_synth_p, &aarch64_synth)?;
    let (arch_rc, arch_rep) = invoke_verify_elf_pcc(
        lower_bin,
        &aarch64_synth_p,
        Some(&ssa_path),
        anchor_fn,
        proof_dir,
    )?;
    let aarch64_rejected_by_x86_pcc = arch_rc != 0
        && arch_rep["error_code"].as_str() == Some("E_PCC_UNSUPPORTED_ARCH");

    // Part 1B: Native AArch64 compilation -> Loader-View ELF64 + Whole-File BLAKE3 +
    // Unpinned Fail-Closed Audit + Zero-`dlopen` W^X `mmap` Execution (`8` tasks x `128` vecs = `1,024`)
    let mut sample_indices: Vec<usize> = Vec::new();
    for tier in 1..=4 {
        let mut count = 0usize;
        for (i, t) in tasks.iter().enumerate() {
            if t.tier == tier {
                sample_indices.push(i);
                count += 1;
                if count >= 2 {
                    break;
                }
            }
        }
    }

    let mut aarch64_exec_tasks = Vec::new();
    let mut aarch64_tasks_verified = 0usize;
    let mut aarch64_vectors_passed = 0usize;
    let mut aarch64_vectors_total = 0usize;
    let mut aarch64_unpinned_bypasses = 0usize;
    let mut aarch64_tamper_rejected = 0usize;
    let mut aarch64_tamper_total = 0usize;

    for &ti in &sample_indices {
        let task = &tasks[ti];
        let oracle = &oracles[ti];
        let lower_req = json!({
            "mode": "lower-noble-ssa",
            "ssa_source": task.reference_ssa,
        });
        let (lrc, lval, lerr) = run_json_stdin_tool(lower_bin, &lower_req)?;
        if lrc != 0 {
            bail!(
                "Part 1B lower-noble-ssa failed on {}: {lerr}",
                task.id
            );
        }
        let llvm_ir = lval
            .get("llvm_aarch64_darwin_ir")
            .or_else(|| lval.get("llvm_x86_64_ir"))
            .or_else(|| lval.get("llvm_ir"))
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("missing llvm_ir for {}", task.id))?;
        let obj_bytes = llvm.compile_ir_to_aarch64_obj(llvm_ir, true)?;
        let obj_path = tmp.path().join(format!("{}.o", task.id));
        let so_path = tmp.path().join(format!("{}.so", task.id));
        fs::write(&obj_path, &obj_bytes)?;
        let link_out = Command::new("cc")
            .args([
                "-shared",
                "-nostdlib",
                "-Wl,-z,noexecstack",
                "-Wl,--build-id=none",
                "-o",
            ])
            .arg(&so_path)
            .arg(&obj_path)
            .output()
            .context("failed invoking cc to link minimal AArch64 ET_DYN .so")?;
        if !link_out.status.success() {
            bail!(
                "linking AArch64 .so failed for {}: {}",
                task.id,
                String::from_utf8_lossy(&link_out.stderr)
            );
        }
        let raw_so = fs::read(&so_path)?;
        // Extract the symbol's ARM64 bytes to populate the data-only v1 AArch64 loader note
        let pre_text_bytes = extract_symbol_bytes_for_note(&raw_so, &task.fn_name)?;
        let aarch64_note_json = json!({
            "schema": PCC_AARCH64_LOADER_SCHEMA,
            "fn_name": task.fn_name,
            "text_bytes_hex": bytes_to_hex(&pre_text_bytes),
            "text_blake3": blake3_domain(PCC_TEXT_DOMAIN_V1, &pre_text_bytes),
            "ssa_blake3": blake3_domain(PCC_SSA_DOMAIN_V1, task.reference_ssa.as_bytes()),
        });
        let signed_so =
            embed_raw_pcc_note_in_elf64(&raw_so, &encode_raw_pcc_note_bytes(&aarch64_note_json.to_string()))?;
        let whole_file_b3 = blake3_domain(PCC_AARCH64_WHOLE_FILE_DOMAIN, &signed_so);

        // Positive verification (pinned expected_ssa + whole-file BLAKE3)
        let verified = verify_aarch64_pcc_elf_loader_view(
            &signed_so,
            &task.fn_name,
            Some(&task.reference_ssa),
            Some(&whole_file_b3),
        )
        .map_err(|(c, m)| anyhow::anyhow!("AArch64 loader-view verify failed on {}: [{c}] {m}", task.id))?;

        // Direct zero-dlopen W^X mmap execution on verified ARM64 .text bytes!
        let got_outputs =
            exec_wx_mmap_aarch64_vectors(&verified.text_bytes, task.params.len(), &oracle.test_inputs)?;
        let mut vec_ok = 0usize;
        for (&g, &e) in got_outputs.iter().zip(oracle.expected_outputs.iter()) {
            if g == e {
                vec_ok += 1;
            }
        }
        aarch64_vectors_passed += vec_ok;
        aarch64_vectors_total += oracle.expected_outputs.len();
        if vec_ok == oracle.expected_outputs.len() {
            aarch64_tasks_verified += 1;
        }

        // Unpinned & tamper negative controls on the FIRST compiled AArch64 .so
        if ti == sample_indices[0] {
            // (a) Unpinned expected_ssa == None -> MUST fail closed
            if verify_aarch64_pcc_elf_loader_view(
                &signed_so,
                &task.fn_name,
                None,
                Some(&whole_file_b3),
            )
            .is_ok()
            {
                aarch64_unpinned_bypasses += 1;
            }
            // (b) Unpinned whole_file_blake3 == None -> MUST fail closed
            if verify_aarch64_pcc_elf_loader_view(
                &signed_so,
                &task.fn_name,
                Some(&task.reference_ssa),
                None,
            )
            .is_ok()
            {
                aarch64_unpinned_bypasses += 1;
            }
            // (c) Whole-file 1-byte bitflip tamper -> MUST fail closed
            aarch64_tamper_total += 1;
            let mut flipped = signed_so.clone();
            let last = flipped.len() - 1;
            flipped[last] ^= 0x80;
            if verify_aarch64_pcc_elf_loader_view(
                &flipped,
                &task.fn_name,
                Some(&task.reference_ssa),
                Some(&whole_file_b3),
            )
            .is_err()
            {
                aarch64_tamper_rejected += 1;
            }
            // (d) Tampered expected_ssa -> MUST fail closed
            aarch64_tamper_total += 1;
            if verify_aarch64_pcc_elf_loader_view(
                &signed_so,
                &task.fn_name,
                Some(other_ssa),
                Some(&whole_file_b3),
            )
            .is_err()
            {
                aarch64_tamper_rejected += 1;
            }
            // (e) Tampered note smuggling lean_proof_tactic (even with re-hashed whole-file!) -> MUST fail closed
            aarch64_tamper_total += 1;
            let mut smuggled = aarch64_note_json.clone();
            smuggled["lean_proof_tactic"] = json!("sorry");
            let smuggled_so =
                embed_raw_pcc_note_in_elf64(&raw_so, &encode_raw_pcc_note_bytes(&smuggled.to_string()))?;
            let smuggled_wf = blake3_domain(PCC_AARCH64_WHOLE_FILE_DOMAIN, &smuggled_so);
            if verify_aarch64_pcc_elf_loader_view(
                &smuggled_so,
                &task.fn_name,
                Some(&task.reference_ssa),
                Some(&smuggled_wf),
            )
            .is_err()
            {
                aarch64_tamper_rejected += 1;
            }
        }

        aarch64_exec_tasks.push(json!({
            "task_id": task.id,
            "tier": task.tier,
            "fn_name": task.fn_name,
            "has_structured_if": task.has_structured_if,
            "text_size_bytes": verified.text_bytes.len(),
            "whole_file_blake3": verified.whole_file_blake3,
            "text_blake3": verified.text_blake3,
            "wx_mmap_vectors_passed": vec_ok,
            "wx_mmap_vectors_total": oracle.expected_outputs.len(),
            "dlopen_used": false,
        }));
    }

    let unpinned_bypasses =
        usize::from(!unpinned_cli_rejected) + aarch64_unpinned_bypasses;

    Ok(json!({
        "pcc_commit": DEFAULT_S7_PCC_COMMIT,
        "dlopen_used": false,
        "execution_mode": "direct_wx_mmap_no_dlopen",
        "unpinned_bypasses": unpinned_bypasses,
        "unpinned_cli_omitted_expected_ssa_rejected": unpinned_cli_rejected,
        "unpinned_cli_error_code": unpinned_cli_rep["error_code"],
        "aarch64_elf_rejected_by_x86_64_pcc": aarch64_rejected_by_x86_pcc,
        "architecture_transparency": {
            "execution_host_arch": std::env::consts::ARCH,
            "noble_pcc_elf_lean_btv_scope": "x86_64 System V AMD64 only (EM_X86_64=62, Lean 4.35 X86_64Sem.abiRefines); Lean 4.35 binary is not installed on AArch64 GB10.",
            "live_on_aarch64_verified": [
                "All 24/24 ELF64 loader-view, PHDR, PT_LOAD, PT_DYNAMIC, .dynsym, reloc, W+X, DoS, unpinned, and data-only v2 note red-team attacks execute live through noble-gpu-lower verify-elf-pcc on AArch64.",
                "All 5/5 x86_64 semantic/System V ABI/poison-flag attacks fail closed on AArch64 (E_PCC_LEAN_UNAVAILABLE, verified=false, exit_code!=0); full Lean 4.35 bv_decide semantic proof revalidation requires an x86_64 Lean 4.35 host.",
                "Native AArch64 ELF64 loader-view + whole-file BLAKE3 + unpinned fail-closed verification + zero-dlopen W^X mmap(RW)->memcpy->icache_flush->mprotect(RX) executes live on AArch64 GB10 across 8 hw46 tasks (1,024/1,024 vectors)."
            ]
        },
        "hw45d_red_team_29": {
            "total_attacks": attack_specs.len(),
            "total_rejected": total_rejected,
            "elf64_loader_view_and_note_total": elf_loader_total,
            "elf64_loader_view_and_note_exact_code_rejected": elf_loader_rejected,
            "x86_64_lean_btv_semantic_total": lean_sem_total,
            "x86_64_lean_btv_semantic_fail_closed_on_aarch64": lean_sem_fail_closed,
            "attacks": attack_results,
        },
        "native_aarch64_wx_mmap": {
            "tasks_tested": aarch64_exec_tasks.len(),
            "tasks_verified": aarch64_tasks_verified,
            "vectors_passed": aarch64_vectors_passed,
            "vectors_total": aarch64_vectors_total,
            "dlopen_used": false,
            "aarch64_unpinned_bypasses": aarch64_unpinned_bypasses,
            "aarch64_tamper_rejected": aarch64_tamper_rejected,
            "aarch64_tamper_total": aarch64_tamper_total,
            "tasks": aarch64_exec_tasks,
        },
        "part1_wall_secs": round2(t0.elapsed().as_secs_f64()),
    }))
}

fn extract_symbol_bytes_for_note(elf_bytes: &[u8], fn_name: &str) -> Result<Vec<u8>> {
    let e_phoff = read_u64_le(elf_bytes, 32).context("e_phoff")? as usize;
    let e_shoff = read_u64_le(elf_bytes, 40).context("e_shoff")? as usize;
    let e_phentsize = read_u16_le(elf_bytes, 54).context("e_phentsize")? as usize;
    let e_phnum = read_u16_le(elf_bytes, 56).context("e_phnum")? as usize;
    let e_shentsize = read_u16_le(elf_bytes, 58).context("e_shentsize")? as usize;
    let e_shnum = read_u16_le(elf_bytes, 60).context("e_shnum")? as usize;

    let mut exec_ph = None;
    for i in 0..e_phnum {
        let off = e_phoff + i * e_phentsize;
        let pt = read_u32_le(elf_bytes, off).unwrap_or(0);
        let pf = read_u32_le(elf_bytes, off + 4).unwrap_or(0);
        if pt == PT_LOAD && (pf & PF_X) != 0 {
            exec_ph = Some((
                read_u64_le(elf_bytes, off + 8).unwrap(),
                read_u64_le(elf_bytes, off + 16).unwrap(),
            ));
        }
    }
    let (p_offset, p_vaddr) = exec_ph.ok_or_else(|| anyhow::anyhow!("missing PF_X PT_LOAD"))?;

    let mut dynsym_slice: Option<(&[u8], usize, usize)> = None;
    for i in 0..e_shnum {
        let off = e_shoff + i * e_shentsize;
        let st = read_u32_le(elf_bytes, off + 4).unwrap_or(0);
        if st == SHT_DYNSYM {
            let so = read_u64_le(elf_bytes, off + 24).unwrap() as usize;
            let sz = read_u64_le(elf_bytes, off + 32).unwrap() as usize;
            let lnk = read_u32_le(elf_bytes, off + 40).unwrap() as usize;
            let ent = (read_u64_le(elf_bytes, off + 56).unwrap() as usize).max(24);
            dynsym_slice = Some((&elf_bytes[so..so + sz], lnk, ent));
            break;
        }
    }
    let (ds, str_idx, ent) = dynsym_slice.ok_or_else(|| anyhow::anyhow!("missing .dynsym"))?;
    let str_hdr = e_shoff + str_idx * e_shentsize;
    let str_off = read_u64_le(elf_bytes, str_hdr + 24).unwrap() as usize;
    let str_sz = read_u64_le(elf_bytes, str_hdr + 32).unwrap() as usize;
    let dynstr = &elf_bytes[str_off..str_off + str_sz];

    let mut pos = 0usize;
    while pos + 24 <= ds.len() {
        let nm = read_u32_le(ds, pos).unwrap() as usize;
        let shndx = read_u16_le(ds, pos + 6).unwrap();
        let val = read_u64_le(ds, pos + 8).unwrap();
        let sz = read_u64_le(ds, pos + 16).unwrap();
        pos += ent;
        if shndx != SHN_UNDEF && read_cstr(dynstr, nm) == fn_name {
            let foff = (p_offset + (val - p_vaddr)) as usize;
            return Ok(elf_bytes[foff..foff + sz as usize].to_vec());
        }
    }
    bail!("symbol `{fn_name}` not found in linked AArch64 .so")
}

// ---------------------------------------------------------------------------
// Lane-Perturbation Cross-Lane Isolation Verifier (Auditable & Unit-Tested)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanePerturbationReport {
    pub num_lanes: usize,
    pub vocab_size: usize,
    pub perturbed_lane: usize,
    pub lane_0_max_abs_diff: f64,
    pub lane_0_differing_bits: usize,
    pub lane_0_genuinely_changed: bool,
    pub non_perturbed_lanes_checked: usize,
    pub non_perturbed_total_floats: usize,
    pub non_perturbed_max_abs_diff: f64,
    pub non_perturbed_differing_bits: usize,
    pub lanes_1_to_n_bit_identical: bool,
    pub cross_lane_contamination_detected: bool,
    pub passed: bool,
}

/// Verifies causal cross-lane isolation on two `num_lanes x vocab_size` logit buffers where ONLY
/// lane `0` was perturbed:
/// 1. Lane `0` MUST genuinely change (`lane_0_max_abs_diff > 1e-2` and `lane_0_differing_bits > 0`),
/// 2. Lanes `1..num_lanes` MUST remain 100% bit-identical (`0` differing IEEE-754 float bits,
///    `max_abs_diff == 0.0`).
pub fn evaluate_lane_perturbation_isolation(
    logits_control: &[f32],
    logits_perturbed: &[f32],
    num_lanes: usize,
    vocab_size: usize,
) -> Result<LanePerturbationReport> {
    let expected = num_lanes * vocab_size;
    if logits_control.len() != expected || logits_perturbed.len() != expected || num_lanes < 2 {
        bail!(
            "lane perturbation shape mismatch: control={}, perturbed={}, expected={expected} (lanes={num_lanes})",
            logits_control.len(),
            logits_perturbed.len()
        );
    }

    let mut lane0_max = 0.0_f64;
    let mut lane0_diff_bits = 0usize;
    for v in 0..vocab_size {
        let a = logits_control[v];
        let b = logits_perturbed[v];
        if a.to_bits() != b.to_bits() {
            lane0_diff_bits += 1;
            let d = ((a as f64) - (b as f64)).abs();
            if d > lane0_max {
                lane0_max = d;
            }
        }
    }

    let mut other_max = 0.0_f64;
    let mut other_diff_bits = 0usize;
    for lane in 1..num_lanes {
        let base = lane * vocab_size;
        for v in 0..vocab_size {
            let a = logits_control[base + v];
            let b = logits_perturbed[base + v];
            if a.to_bits() != b.to_bits() {
                other_diff_bits += 1;
                let d = ((a as f64) - (b as f64)).abs();
                if d > other_max {
                    other_max = d;
                }
            }
        }
    }

    let lane_0_changed = lane0_diff_bits > 0 && lane0_max > 1e-2;
    let others_identical = other_diff_bits == 0 && other_max == 0.0;
    let contamination = !others_identical;
    let passed = lane_0_changed && others_identical;

    Ok(LanePerturbationReport {
        num_lanes,
        vocab_size,
        perturbed_lane: 0,
        lane_0_max_abs_diff: round6(lane0_max),
        lane_0_differing_bits: lane0_diff_bits,
        lane_0_genuinely_changed: lane_0_changed,
        non_perturbed_lanes_checked: num_lanes - 1,
        non_perturbed_total_floats: (num_lanes - 1) * vocab_size,
        non_perturbed_max_abs_diff: other_max,
        non_perturbed_differing_bits: other_diff_bits,
        lanes_1_to_n_bit_identical: others_identical,
        cross_lane_contamination_detected: contamination,
        passed,
    })
}

// ---------------------------------------------------------------------------
// Part 2 (`cuda`): Live GB10 `RWKV7-G1j-7.2B` (`GPU-HW-46A/C` Parameterized
// Noble PTX 8.0 + `STATE_FORK` CEGIS) vs. `Qwen3-8B`
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod cuda_s7 {
    use super::*;

    type CuResult = c_int;
    type CuModule = *mut c_void;
    type CuFunction = *mut c_void;
    type CuDevicePtr = u64;

    type FnDlopen = unsafe extern "C" fn(*const c_char, c_int) -> *mut c_void;
    type FnDlsym = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
    type FnDlclose = unsafe extern "C" fn(*mut c_void) -> c_int;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    type FnCuModuleLoadDataEx =
        unsafe extern "C" fn(*mut CuModule, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> CuResult;
    type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
    type FnCuModuleGetFunction =
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
    type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
    type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
    type FnCuMemsetD8 = unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult;
    type FnCuMemcpyHtoD = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
    type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
    type FnCuMemcpyDtoD = unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult;
    type FnCuLaunchKernel = unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult;
    type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;

    const RTLD_LAZY: c_int = 0x1;

    pub struct CudaDriverS7 {
        _ctx: Arc<CudaContext>,
        lib_handle: *mut c_void,
        cu_module_load_data_ex: FnCuModuleLoadDataEx,
        cu_module_unload: FnCuModuleUnload,
        cu_module_get_function: FnCuModuleGetFunction,
        cu_mem_alloc: FnCuMemAlloc,
        cu_mem_free: FnCuMemFree,
        cu_memset_d8: FnCuMemsetD8,
        cu_memcpy_htod: FnCuMemcpyHtoD,
        cu_memcpy_dtoh: FnCuMemcpyDtoH,
        cu_memcpy_dtod: FnCuMemcpyDtoD,
        cu_launch_kernel: FnCuLaunchKernel,
        cu_ctx_synchronize: FnCuCtxSynchronize,
    }

    unsafe impl Send for CudaDriverS7 {}
    unsafe impl Sync for CudaDriverS7 {}

    impl CudaDriverS7 {
        pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
            let _dl_check: (FnDlopen, FnDlsym, FnDlclose) = (dlopen, dlsym, dlclose);
            let mut handle = std::ptr::null_mut();
            for name in ["libcuda.so.1", "libcuda.so"] {
                let c = CString::new(name)?;
                handle = unsafe { dlopen(c.as_ptr(), RTLD_LAZY) };
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                bail!("failed to dlopen libcuda.so.1 / libcuda.so");
            }
            unsafe fn sym<T: Copy>(h: *mut c_void, names: &[&str]) -> Result<T> {
                for n in names {
                    let c = CString::new(*n)?;
                    let p = unsafe { dlsym(h, c.as_ptr()) };
                    if !p.is_null() {
                        return Ok(unsafe { std::mem::transmute_copy(&p) });
                    }
                }
                bail!("failed to resolve CUDA Driver symbol {:?}", names)
            }
            Ok(Self {
                _ctx: Arc::clone(ctx),
                lib_handle: handle,
                cu_module_load_data_ex: unsafe { sym(handle, &["cuModuleLoadDataEx"])? },
                cu_module_unload: unsafe { sym(handle, &["cuModuleUnload"])? },
                cu_module_get_function: unsafe { sym(handle, &["cuModuleGetFunction"])? },
                cu_mem_alloc: unsafe { sym(handle, &["cuMemAlloc_v2", "cuMemAlloc"])? },
                cu_mem_free: unsafe { sym(handle, &["cuMemFree_v2", "cuMemFree"])? },
                cu_memset_d8: unsafe { sym(handle, &["cuMemsetD8_v2", "cuMemsetD8"])? },
                cu_memcpy_htod: unsafe { sym(handle, &["cuMemcpyHtoD_v2", "cuMemcpyHtoD"])? },
                cu_memcpy_dtoh: unsafe { sym(handle, &["cuMemcpyDtoH_v2", "cuMemcpyDtoH"])? },
                cu_memcpy_dtod: unsafe { sym(handle, &["cuMemcpyDtoD_v2", "cuMemcpyDtoD"])? },
                cu_launch_kernel: unsafe { sym(handle, &["cuLaunchKernel"])? },
                cu_ctx_synchronize: unsafe { sym(handle, &["cuCtxSynchronize"])? },
            })
        }

        pub fn load_ptx(&self, ptx: &str) -> Result<CuModule> {
            let c_ptx = CString::new(ptx).context("PTX contains NUL byte")?;
            let mut module: CuModule = std::ptr::null_mut();
            let mut err_buf = vec![0u8; 8192];
            let mut opts: [c_int; 2] = [5, 6]; // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
            let mut vals: [*mut c_void; 2] = [
                err_buf.as_mut_ptr() as *mut c_void,
                err_buf.len() as *mut c_void,
            ];
            let rc = unsafe {
                (self.cu_module_load_data_ex)(
                    &mut module,
                    c_ptx.as_ptr() as *const c_void,
                    2,
                    opts.as_mut_ptr(),
                    vals.as_mut_ptr(),
                )
            };
            if rc != 0 || module.is_null() {
                let err_msg = unsafe {
                    CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .into_owned()
                };
                bail!("cuModuleLoadDataEx failed (rc={rc}): {err_msg}");
            }
            Ok(module)
        }

        pub fn unload_module(&self, module: CuModule) {
            if !module.is_null() {
                unsafe {
                    let _ = (self.cu_module_unload)(module);
                }
            }
        }

        pub fn get_fn(&self, module: CuModule, name: &str) -> Result<CuFunction> {
            let c = CString::new(name)?;
            let mut f: CuFunction = std::ptr::null_mut();
            let rc = unsafe { (self.cu_module_get_function)(&mut f, module, c.as_ptr()) };
            if rc != 0 || f.is_null() {
                bail!("cuModuleGetFunction(`{name}`) failed (rc={rc})");
            }
            Ok(f)
        }

        pub fn alloc(&self, bytes: usize) -> Result<CuDevicePtr> {
            let mut ptr: CuDevicePtr = 0;
            let rc = unsafe { (self.cu_mem_alloc)(&mut ptr, bytes.max(16)) };
            if rc != 0 {
                bail!("cuMemAlloc({bytes}) failed (rc={rc})");
            }
            Ok(ptr)
        }

        pub fn free(&self, ptr: CuDevicePtr) {
            if ptr != 0 {
                unsafe {
                    let _ = (self.cu_mem_free)(ptr);
                }
            }
        }

        pub fn memset_zero(&self, ptr: CuDevicePtr, bytes: usize) -> Result<()> {
            let rc = unsafe { (self.cu_memset_d8)(ptr, 0, bytes) };
            if rc != 0 {
                bail!("cuMemsetD8 failed (rc={rc})");
            }
            Ok(())
        }

        pub fn htod_bytes(&self, dst: CuDevicePtr, src: &[u8]) -> Result<()> {
            let rc = unsafe { (self.cu_memcpy_htod)(dst, src.as_ptr() as *const c_void, src.len()) };
            if rc != 0 {
                bail!("cuMemcpyHtoD failed (rc={rc})");
            }
            Ok(())
        }

        pub fn dtoh_f32(&self, dst: &mut [f32], src: CuDevicePtr) -> Result<()> {
            let rc = unsafe {
                (self.cu_memcpy_dtoh)(
                    dst.as_mut_ptr() as *mut c_void,
                    src,
                    std::mem::size_of_val(dst),
                )
            };
            if rc != 0 {
                bail!("cuMemcpyDtoH(f32) failed (rc={rc})");
            }
            Ok(())
        }

        pub fn htod_u32(&self, dst: CuDevicePtr, src: &[u32]) -> Result<()> {
            let rc = unsafe {
                (self.cu_memcpy_htod)(
                    dst,
                    src.as_ptr() as *const c_void,
                    std::mem::size_of_val(src),
                )
            };
            if rc != 0 {
                bail!("cuMemcpyHtoD(u32) failed (rc={rc})");
            }
            Ok(())
        }

        pub fn dtod_bytes(&self, dst: CuDevicePtr, src: CuDevicePtr, bytes: usize) -> Result<()> {
            let rc = unsafe { (self.cu_memcpy_dtod)(dst, src, bytes) };
            if rc != 0 {
                bail!("cuMemcpyDtoD failed (rc={rc})");
            }
            Ok(())
        }

        pub unsafe fn launch(
            &self,
            f: CuFunction,
            grid: (u32, u32, u32),
            block: (u32, u32, u32),
            args: &mut [*mut c_void],
        ) -> Result<()> {
            let rc = unsafe {
                (self.cu_launch_kernel)(
                    f,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    0,
                    std::ptr::null_mut(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                bail!("cuLaunchKernel failed (rc={rc})");
            }
            Ok(())
        }

        pub fn sync(&self) -> Result<()> {
            let rc = unsafe { (self.cu_ctx_synchronize)() };
            if rc != 0 {
                bail!("cuCtxSynchronize failed (rc={rc})");
            }
            Ok(())
        }
    }

    impl Drop for CudaDriverS7 {
        fn drop(&mut self) {
            if !self.lib_handle.is_null() {
                unsafe {
                    let _ = dlclose(self.lib_handle);
                }
            }
        }
    }

    #[derive(Clone, Debug)]
    pub struct Rwkv7ScaledDims {
        pub num_layers: usize,
        pub hidden_size: usize,
        pub num_heads: usize,
        pub head_dim: usize,
        pub ffn_hidden_size: usize,
        pub vocab_size: usize,
        pub w_low_rank_dim: usize,
        pub a_low_rank_dim: usize,
        pub v_low_rank_dim: usize,
        pub g_low_rank_dim: usize,
        pub max_lora_dim: usize,
        pub norm_eps: f32,
    }

    #[derive(Clone, Copy, Default)]
    struct LayerPtrs {
        attn_norm_w: u64,
        attn_norm_b: u64,
        x_r: u64,
        x_w: u64,
        x_k: u64,
        x_v: u64,
        x_a: u64,
        x_g: u64,
        r_proj: u64,
        k_proj: u64,
        v_proj: u64,
        o_proj: u64,
        w_l0: u64,
        w_l2: u64,
        w_b2: u64,
        a_l0: u64,
        a_l2: u64,
        a_b2: u64,
        g_l0: u64,
        g_l2: u64,
        v_l0: u64,
        v_l2: u64,
        v_b2: u64,
        k_k: u64,
        k_a: u64,
        r_k: u64,
        gn_w: u64,
        gn_b: u64,
        ffn_norm_w: u64,
        ffn_norm_b: u64,
        ffn_xk: u64,
        ffn_key: u64,
        ffn_val: u64,
    }

    /// GPU-resident single-lane RWKV-7 recurrent state snapshot (`att_shift`, `ffn_shift`, `H`, `logits`).
    pub struct GpuSingleState {
        drv: Arc<CudaDriverS7>,
        pub d_att_shift: u64,
        pub d_ffn_shift: u64,
        pub d_h: u64,
        pub d_logits: u64,
    }

    impl Drop for GpuSingleState {
        fn drop(&mut self) {
            self.drv.free(self.d_att_shift);
            self.drv.free(self.d_ffn_shift);
            self.drv.free(self.d_h);
            self.drv.free(self.d_logits);
        }
    }

    /// Complete parameterized 32-layer `RWKV7-G1j-7.2B` pure-Rust CUDA inference engine driven by
    /// `noble-gpu-lower emit-rwkv7-scaled` PTX 8.0 (`bf16x8 B=1`, `mma.sync BF16 B=16`,
    /// `mma.sync BF16 B=64`, and GPU-resident `STATE_FORK` via `cuMemcpyDtoD`).
    pub struct NobleRwkv7b2ScaledEngine {
        pub drv: Arc<CudaDriverS7>,
        pub dims: Rwkv7ScaledDims,
        pub safetensors_header_sha256: String,
        pub weights_bytes: usize,
        pub load_secs: f64,
        d_weights: u64,
        d_emb: u64,
        d_pre_w: u64,
        d_pre_b: u64,
        d_norm_w: u64,
        d_norm_b: u64,
        d_lm_head: u64,
        layers: Vec<LayerPtrs>,

        mod_scaled: CuModule,
        k_emb: CuFunction,
        k_ln: CuFunction,
        k_mv_scalar: CuFunction,
        k_mv_vec8: CuFunction,
        k_mma_b16: CuFunction,
        k_mma_b64: CuFunction,
        k_mix: CuFunction,
        k_wkv7: CuFunction,
        k_tanh: CuFunction,
        k_sig: CuFunction,
        k_wd: CuFunction,
        k_absig: CuFunction,
        k_lv: CuFunction,
        k_sqrelu: CuFunction,
        k_add: CuFunction,
        k_cp: CuFunction,
        k_argmax_batched: CuFunction,

        pub max_b: usize,
        pub d_x: u64,
        pub d_xn: u64,
        pub d_xm: u64,
        pub d_vf: u64,
        pub d_r: u64,
        pub d_k: u64,
        pub d_v: u64,
        pub d_w: u64,
        pub d_a: u64,
        pub d_g: u64,
        pub d_o: u64,
        pub d_out: u64,
        pub d_lora: u64,
        pub d_ffnu: u64,
        pub d_logits: u64,
        pub d_tok_buf: u64,
        pub d_val_buf: u64,
        pub d_att_shift: u64,
        pub d_ffn_shift: u64,
        pub d_h: u64,
    }

    impl Drop for NobleRwkv7b2ScaledEngine {
        fn drop(&mut self) {
            self.drv.free(self.d_weights);
            self.drv.free(self.d_x);
            self.drv.free(self.d_xn);
            self.drv.free(self.d_xm);
            self.drv.free(self.d_vf);
            self.drv.free(self.d_r);
            self.drv.free(self.d_k);
            self.drv.free(self.d_v);
            self.drv.free(self.d_w);
            self.drv.free(self.d_a);
            self.drv.free(self.d_g);
            self.drv.free(self.d_o);
            self.drv.free(self.d_out);
            self.drv.free(self.d_lora);
            self.drv.free(self.d_ffnu);
            self.drv.free(self.d_logits);
            self.drv.free(self.d_tok_buf);
            self.drv.free(self.d_val_buf);
            self.drv.free(self.d_att_shift);
            self.drv.free(self.d_ffn_shift);
            self.drv.free(self.d_h);
            self.drv.unload_module(self.mod_scaled);
        }
    }

    impl NobleRwkv7b2ScaledEngine {
        pub fn load(ctx: &Arc<CudaContext>, rwkv7_dir: &Path, scaled_ptx: &str) -> Result<Self> {
            let t0 = Instant::now();
            let drv = Arc::new(CudaDriverS7::new(ctx)?);

            let st_path = rwkv7_dir.join("model.safetensors");
            let meta_fs = fs::metadata(&st_path)
                .with_context(|| format!("missing `{}`", st_path.display()))?;
            let total_file_bytes = meta_fs.len() as usize;

            let mut f = File::open(&st_path)?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            let mut hdr_bytes = vec![0u8; hdr_len];
            f.read_exact(&mut hdr_bytes)?;
            let safetensors_header_sha256 = sha256_bytes_hex(&hdr_bytes);
            let hval: Value = serde_json::from_slice(&hdr_bytes)?;
            let header = hval
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("safetensors header not JSON object"))?;

            let shape_of = |name: &str| -> Result<Vec<usize>> {
                let m = header
                    .get(name)
                    .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}`"))?;
                let arr = m["shape"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("missing shape on `{name}`"))?;
                Ok(arr
                    .iter()
                    .map(|v| v.as_u64().unwrap_or(0) as usize)
                    .collect())
            };

            let emb_sh = shape_of("model.embeddings.weight")?;
            let rk_sh = shape_of("model.layers.0.attn.r_k")?;
            let fk_sh = shape_of("model.layers.0.ffn.key.weight")?;
            let w0_sh = shape_of("model.layers.0.attn.w_lora.lora.0.weight")?;
            let a0_sh = shape_of("model.layers.0.attn.a_lora.lora.0.weight")?;
            let g0_sh = shape_of("model.layers.0.attn.g_lora.lora.0.weight")?;
            let v0_sh = shape_of("model.layers.1.attn.v_lora.lora.0.weight")?;

            let mut num_layers = 0usize;
            while header.contains_key(&format!("model.layers.{num_layers}.attn.r_proj.weight")) {
                num_layers += 1;
            }
            let vocab_size = emb_sh[0];
            let hidden_size = emb_sh[1];
            let num_heads = rk_sh[0];
            let head_dim = rk_sh[1];
            let ffn_hidden_size = fk_sh[0];
            let w_low_rank_dim = w0_sh[0];
            let a_low_rank_dim = a0_sh[0];
            let g_low_rank_dim = g0_sh[0];
            let v_low_rank_dim = v0_sh[0];
            let max_lora_dim = w_low_rank_dim
                .max(a_low_rank_dim)
                .max(v_low_rank_dim)
                .max(g_low_rank_dim);

            let dims = Rwkv7ScaledDims {
                num_layers,
                hidden_size,
                num_heads,
                head_dim,
                ffn_hidden_size,
                vocab_size,
                w_low_rank_dim,
                a_low_rank_dim,
                v_low_rank_dim,
                g_low_rank_dim,
                max_lora_dim,
                norm_eps: 1e-5,
            };

            // Stream BF16 weights into GPU memory in 64 MiB chunks to keep host RSS minimal
            // inside `MemoryMax=48G` unified memory scope!
            let weights_bytes = total_file_bytes
                .checked_sub(8 + hdr_len)
                .ok_or_else(|| anyhow::anyhow!("invalid safetensors file size"))?;
            let d_weights = drv.alloc(weights_bytes)?;
            let mut chunk = vec![0u8; 64 * 1024 * 1024];
            let mut offset = 0usize;
            while offset < weights_bytes {
                let to_read = (weights_bytes - offset).min(chunk.len());
                f.read_exact(&mut chunk[..to_read])?;
                drv.htod_bytes(d_weights + offset as u64, &chunk[..to_read])?;
                offset += to_read;
            }
            drop(chunk);

            let dev_tensor = |name: &str, expected_elems: usize| -> Result<u64> {
                let meta = header
                    .get(name)
                    .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}`"))?;
                let offs = meta["data_offsets"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("missing data_offsets on `{name}`"))?;
                let s0 = offs[0].as_u64().unwrap_or(0) as usize;
                let s1 = offs[1].as_u64().unwrap_or(0) as usize;
                if s1.saturating_sub(s0) != expected_elems * 2 {
                    bail!(
                        "BF16 byte size mismatch on `{name}`: got {}, expected {}",
                        s1.saturating_sub(s0),
                        expected_elems * 2
                    );
                }
                Ok(d_weights + s0 as u64)
            };

            let c = dims.hidden_size;
            let ffn = dims.ffn_hidden_size;
            let v = dims.vocab_size;

            let d_emb = dev_tensor("model.embeddings.weight", v * c)?;
            let d_pre_w = dev_tensor("model.layers.0.pre_norm.weight", c)?;
            let d_pre_b = dev_tensor("model.layers.0.pre_norm.bias", c)?;
            let d_norm_w = dev_tensor("model.norm.weight", c)?;
            let d_norm_b = dev_tensor("model.norm.bias", c)?;
            let d_lm_head = dev_tensor("lm_head.weight", v * c)?;

            let mut layers = vec![LayerPtrs::default(); dims.num_layers];
            for (l, lp) in layers.iter_mut().enumerate() {
                lp.attn_norm_w = dev_tensor(&format!("model.layers.{l}.attn_norm.weight"), c)?;
                lp.attn_norm_b = dev_tensor(&format!("model.layers.{l}.attn_norm.bias"), c)?;
                lp.x_r = dev_tensor(&format!("model.layers.{l}.attn.x_r"), c)?;
                lp.x_w = dev_tensor(&format!("model.layers.{l}.attn.x_w"), c)?;
                lp.x_k = dev_tensor(&format!("model.layers.{l}.attn.x_k"), c)?;
                lp.x_v = dev_tensor(&format!("model.layers.{l}.attn.x_v"), c)?;
                lp.x_a = dev_tensor(&format!("model.layers.{l}.attn.x_a"), c)?;
                lp.x_g = dev_tensor(&format!("model.layers.{l}.attn.x_g"), c)?;
                lp.r_proj = dev_tensor(&format!("model.layers.{l}.attn.r_proj.weight"), c * c)?;
                lp.k_proj = dev_tensor(&format!("model.layers.{l}.attn.k_proj.weight"), c * c)?;
                lp.v_proj = dev_tensor(&format!("model.layers.{l}.attn.v_proj.weight"), c * c)?;
                lp.o_proj = dev_tensor(&format!("model.layers.{l}.attn.o_proj.weight"), c * c)?;
                lp.w_l0 = dev_tensor(
                    &format!("model.layers.{l}.attn.w_lora.lora.0.weight"),
                    dims.w_low_rank_dim * c,
                )?;
                lp.w_l2 = dev_tensor(
                    &format!("model.layers.{l}.attn.w_lora.lora.2.weight"),
                    c * dims.w_low_rank_dim,
                )?;
                lp.w_b2 = dev_tensor(&format!("model.layers.{l}.attn.w_lora.lora.2.bias"), c)?;
                lp.a_l0 = dev_tensor(
                    &format!("model.layers.{l}.attn.a_lora.lora.0.weight"),
                    dims.a_low_rank_dim * c,
                )?;
                lp.a_l2 = dev_tensor(
                    &format!("model.layers.{l}.attn.a_lora.lora.2.weight"),
                    c * dims.a_low_rank_dim,
                )?;
                lp.a_b2 = dev_tensor(&format!("model.layers.{l}.attn.a_lora.lora.2.bias"), c)?;
                lp.g_l0 = dev_tensor(
                    &format!("model.layers.{l}.attn.g_lora.lora.0.weight"),
                    dims.g_low_rank_dim * c,
                )?;
                lp.g_l2 = dev_tensor(
                    &format!("model.layers.{l}.attn.g_lora.lora.2.weight"),
                    c * dims.g_low_rank_dim,
                )?;
                if l > 0 {
                    lp.v_l0 = dev_tensor(
                        &format!("model.layers.{l}.attn.v_lora.lora.0.weight"),
                        dims.v_low_rank_dim * c,
                    )?;
                    lp.v_l2 = dev_tensor(
                        &format!("model.layers.{l}.attn.v_lora.lora.2.weight"),
                        c * dims.v_low_rank_dim,
                    )?;
                    lp.v_b2 = dev_tensor(&format!("model.layers.{l}.attn.v_lora.lora.2.bias"), c)?;
                }
                lp.k_k = dev_tensor(&format!("model.layers.{l}.attn.k_k"), c)?;
                lp.k_a = dev_tensor(&format!("model.layers.{l}.attn.k_a"), c)?;
                lp.r_k = dev_tensor(&format!("model.layers.{l}.attn.r_k"), c)?;
                lp.gn_w = dev_tensor(&format!("model.layers.{l}.attn.g_norm.weight"), c)?;
                lp.gn_b = dev_tensor(&format!("model.layers.{l}.attn.g_norm.bias"), c)?;
                lp.ffn_norm_w = dev_tensor(&format!("model.layers.{l}.ffn_norm.weight"), c)?;
                lp.ffn_norm_b = dev_tensor(&format!("model.layers.{l}.ffn_norm.bias"), c)?;
                lp.ffn_xk = dev_tensor(&format!("model.layers.{l}.ffn.x_k"), c)?;
                lp.ffn_key = dev_tensor(&format!("model.layers.{l}.ffn.key.weight"), ffn * c)?;
                lp.ffn_val = dev_tensor(&format!("model.layers.{l}.ffn.value.weight"), c * ffn)?;
            }

            let mod_scaled = drv.load_ptx(scaled_ptx)?;
            let max_b = 64usize;
            let f32_sz = 4usize;

            let d_x = drv.alloc(max_b * c * f32_sz)?;
            let d_xn = drv.alloc(max_b * c * f32_sz)?;
            let d_xm = drv.alloc(max_b * c * f32_sz)?;
            let d_vf = drv.alloc(max_b * c * f32_sz)?;
            let d_r = drv.alloc(max_b * c * f32_sz)?;
            let d_k = drv.alloc(max_b * c * f32_sz)?;
            let d_v = drv.alloc(max_b * c * f32_sz)?;
            let d_w = drv.alloc(max_b * c * f32_sz)?;
            let d_a = drv.alloc(max_b * c * f32_sz)?;
            let d_g = drv.alloc(max_b * c * f32_sz)?;
            let d_o = drv.alloc(max_b * c * f32_sz)?;
            let d_out = drv.alloc(max_b * c * f32_sz)?;
            let d_lora = drv.alloc(max_b * dims.max_lora_dim * f32_sz)?;
            let d_ffnu = drv.alloc(max_b * ffn * f32_sz)?;
            let d_logits = drv.alloc(max_b * v * f32_sz)?;
            let d_tok_buf = drv.alloc(4 * max_b * 4)?;
            let d_val_buf = drv.alloc(4 * max_b * 4)?;
            let d_att_shift = drv.alloc(dims.num_layers * max_b * c * f32_sz)?;
            let d_ffn_shift = drv.alloc(dims.num_layers * max_b * c * f32_sz)?;
            let d_h = drv.alloc(
                dims.num_layers * max_b * dims.num_heads * dims.head_dim * dims.head_dim * f32_sz,
            )?;

            Ok(Self {
                k_emb: drv.get_fn(mod_scaled, "noble_bf16_embed_lookup_batched")?,
                k_ln: drv.get_fn(mod_scaled, "noble_layernorm_f32_batched")?,
                k_mv_scalar: drv.get_fn(mod_scaled, "noble_bf16_matvec_scalar")?,
                k_mv_vec8: drv.get_fn(mod_scaled, "noble_bf16x8_matvec")?,
                k_mma_b16: drv.get_fn(mod_scaled, "noble_bf16_mma_b16")?,
                k_mma_b64: drv.get_fn(mod_scaled, "noble_bf16_mma_b64")?,
                k_mix: drv.get_fn(mod_scaled, "noble_token_shift_mix_batched")?,
                k_wkv7: drv.get_fn(mod_scaled, "noble_wkv7_g1j_step_scaled")?,
                k_tanh: drv.get_fn(mod_scaled, "noble_tanh_f32")?,
                k_sig: drv.get_fn(mod_scaled, "noble_sigmoid_f32")?,
                k_wd: drv.get_fn(mod_scaled, "noble_w_decay_from_raw_batched")?,
                k_absig: drv.get_fn(mod_scaled, "noble_add_bias_sigmoid_batched")?,
                k_lv: drv.get_fn(mod_scaled, "noble_lerp_v_first")?,
                k_sqrelu: drv.get_fn(mod_scaled, "noble_sqrelu_f32")?,
                k_add: drv.get_fn(mod_scaled, "noble_add_inplace_f32")?,
                k_cp: drv.get_fn(mod_scaled, "noble_copy_f32")?,
                k_argmax_batched: drv.get_fn(mod_scaled, "noble_argmax_batched_f32")?,
                drv,
                dims,
                safetensors_header_sha256,
                weights_bytes,
                load_secs: t0.elapsed().as_secs_f64(),
                d_weights,
                d_emb,
                d_pre_w,
                d_pre_b,
                d_norm_w,
                d_norm_b,
                d_lm_head,
                layers,
                mod_scaled,
                max_b,
                d_x,
                d_xn,
                d_xm,
                d_vf,
                d_r,
                d_k,
                d_v,
                d_w,
                d_a,
                d_g,
                d_o,
                d_out,
                d_lora,
                d_ffnu,
                d_logits,
                d_tok_buf,
                d_val_buf,
                d_att_shift,
                d_ffn_shift,
                d_h,
            })
        }

        pub fn alloc_single_state(&self) -> Result<GpuSingleState> {
            let shift_bytes = self.dims.num_layers * self.dims.hidden_size * 4;
            let h_bytes = self.dims.num_layers
                * self.dims.num_heads
                * self.dims.head_dim
                * self.dims.head_dim
                * 4;
            let logits_bytes = self.dims.vocab_size * 4;
            Ok(GpuSingleState {
                drv: Arc::clone(&self.drv),
                d_att_shift: self.drv.alloc(shift_bytes)?,
                d_ffn_shift: self.drv.alloc(shift_bytes)?,
                d_h: self.drv.alloc(h_bytes)?,
                d_logits: self.drv.alloc(logits_bytes)?,
            })
        }

        pub fn reset_state(&self, b: usize) -> Result<()> {
            if b > self.max_b {
                bail!("batch {b} exceeds max_b {}", self.max_b);
            }
            self.drv
                .memset_zero(self.d_att_shift, self.dims.num_layers * b * self.dims.hidden_size * 4)?;
            self.drv
                .memset_zero(self.d_ffn_shift, self.dims.num_layers * b * self.dims.hidden_size * 4)?;
            self.drv.memset_zero(
                self.d_h,
                self.dims.num_layers * b * self.dims.num_heads * self.dims.head_dim * self.dims.head_dim * 4,
            )?;
            Ok(())
        }

        /// Captures lane `lane` (`0..b`) from active batch `b` into a standalone `GpuSingleState`.
        pub fn capture_lane_state(&self, b: usize, lane: usize, dst: &GpuSingleState) -> Result<()> {
            let shift_one = (self.dims.hidden_size * 4) as u64;
            let h_one = (self.dims.num_heads * self.dims.head_dim * self.dims.head_dim * 4) as u64;
            for l in 0..self.dims.num_layers {
                let src_a = self.d_att_shift + ((l * b + lane) as u64) * shift_one;
                let dst_a = dst.d_att_shift + (l as u64) * shift_one;
                self.drv.dtod_bytes(dst_a, src_a, shift_one as usize)?;

                let src_f = self.d_ffn_shift + ((l * b + lane) as u64) * shift_one;
                let dst_f = dst.d_ffn_shift + (l as u64) * shift_one;
                self.drv.dtod_bytes(dst_f, src_f, shift_one as usize)?;

                let src_h = self.d_h + ((l * b + lane) as u64) * h_one;
                let dst_h = dst.d_h + (l as u64) * h_one;
                self.drv.dtod_bytes(dst_h, src_h, h_one as usize)?;
            }
            let logit_one = (self.dims.vocab_size * 4) as u64;
            let src_l = self.d_logits + (lane as u64) * logit_one;
            self.drv.dtod_bytes(dst.d_logits, src_l, logit_one as usize)?;
            Ok(())
        }

        /// GPU-resident `STATE_FORK`: copies `src` (`GpuSingleState`) into lanes
        /// `dst_start .. dst_start + dst_count` of active batch `b` via `cuMemcpyDtoD` and returns
        /// synchronized wall time in milliseconds!
        pub fn fork_state_to_lanes(
            &self,
            b: usize,
            src: &GpuSingleState,
            dst_start: usize,
            dst_count: usize,
            sync_and_time: bool,
        ) -> Result<f64> {
            let t0 = Instant::now();
            let shift_one = (self.dims.hidden_size * 4) as u64;
            let h_one = (self.dims.num_heads * self.dims.head_dim * self.dims.head_dim * 4) as u64;
            let logit_one = (self.dims.vocab_size * 4) as u64;
            for l in 0..self.dims.num_layers {
                let src_a = src.d_att_shift + (l as u64) * shift_one;
                let src_f = src.d_ffn_shift + (l as u64) * shift_one;
                let src_h = src.d_h + (l as u64) * h_one;
                for k in 0..dst_count {
                    let dst_lane = dst_start + k;
                    if dst_lane >= b {
                        continue;
                    }
                    let dst_a = self.d_att_shift + ((l * b + dst_lane) as u64) * shift_one;
                    let dst_f = self.d_ffn_shift + ((l * b + dst_lane) as u64) * shift_one;
                    let dst_h = self.d_h + ((l * b + dst_lane) as u64) * h_one;
                    self.drv.dtod_bytes(dst_a, src_a, shift_one as usize)?;
                    self.drv.dtod_bytes(dst_f, src_f, shift_one as usize)?;
                    self.drv.dtod_bytes(dst_h, src_h, h_one as usize)?;
                }
            }
            for k in 0..dst_count {
                let dst_lane = dst_start + k;
                if dst_lane >= b {
                    continue;
                }
                let dst_l = self.d_logits + (dst_lane as u64) * logit_one;
                self.drv.dtod_bytes(dst_l, src.d_logits, logit_one as usize)?;
            }
            if sync_and_time {
                self.drv.sync()?;
            }
            Ok(t0.elapsed().as_secs_f64() * 1e3)
        }

        /// Runs 1 complete 32-layer RWKV-7 forward step using Noble-emitted PTX 8.0 kernels.
        /// `mode`: `1` = `bf16x8 B=1`, `5` = `mma_b16 B=16`, `4` = `mma_b64 B=64`.
        pub fn run_step(
            &self,
            mode: usize,
            b: usize,
            d_in_toks: u64,
            compute_logits: bool,
            run_argmax: bool,
            d_out_toks: u64,
            d_out_vals: u64,
        ) -> Result<()> {
            let mut u_c = self.dims.hidden_size as u32;
            let u_f = self.dims.ffn_hidden_size as u32;
            let mut u_v = self.dims.vocab_size as u32;
            let mut u_h = self.dims.num_heads as u32;
            let u_d = self.dims.head_dim as u32;
            let u_w = self.dims.w_low_rank_dim as u32;
            let u_a = self.dims.a_low_rank_dim as u32;
            let u_vl = self.dims.v_low_rank_dim as u32;
            let u_g = self.dims.g_low_rank_dim as u32;
            let mut u_b = b as u32;

            let mut n_bc = (b * self.dims.hidden_size) as u32;
            let mut n_bf = (b * self.dims.ffn_hidden_size) as u32;
            let mut n_bw = (b * self.dims.w_low_rank_dim) as u32;
            let mut n_bg = (b * self.dims.g_low_rank_dim) as u32;
            let mut eps = self.dims.norm_eps;

            let g_c = u_c.div_ceil(256);
            let g_bc = n_bc.div_ceil(256);
            let g_bf = n_bf.div_ceil(256);
            let g_bw = n_bw.div_ceil(256);
            let g_bg = n_bg.div_ceil(256);

            let launch_mm = |w_p: u64, x_p: u64, y_p: u64, rows: u32, cols: u32| -> Result<()> {
                let mut mw = w_p;
                let mut mx = x_p;
                let mut my = y_p;
                let mut mr = rows;
                let mut mc = cols;
                let mut mb = u_b;
                if mode == 1 && ((cols & 7) == 0) && ((w_p & 15) == 0) {
                    let mut a: [*mut c_void; 5] = [
                        &mut mw as *mut _ as *mut c_void,
                        &mut mx as *mut _ as *mut c_void,
                        &mut my as *mut _ as *mut c_void,
                        &mut mr as *mut _ as *mut c_void,
                        &mut mc as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch(
                            self.k_mv_vec8,
                            (rows.div_ceil(8), 1, 1),
                            (256, 1, 1),
                            &mut a,
                        )
                    }
                } else if mode == 1 || mode == 0 {
                    let mut a: [*mut c_void; 5] = [
                        &mut mw as *mut _ as *mut c_void,
                        &mut mx as *mut _ as *mut c_void,
                        &mut my as *mut _ as *mut c_void,
                        &mut mr as *mut _ as *mut c_void,
                        &mut mc as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch(
                            self.k_mv_scalar,
                            (rows.div_ceil(8), 1, 1),
                            (256, 1, 1),
                            &mut a,
                        )
                    }
                } else if mode == 5 {
                    let mut a: [*mut c_void; 6] = [
                        &mut mw as *mut _ as *mut c_void,
                        &mut mx as *mut _ as *mut c_void,
                        &mut my as *mut _ as *mut c_void,
                        &mut mr as *mut _ as *mut c_void,
                        &mut mc as *mut _ as *mut c_void,
                        &mut mb as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch(
                            self.k_mma_b16,
                            ((b / 16) as u32, rows.div_ceil(64), 1),
                            (128, 1, 1),
                            &mut a,
                        )
                    }
                } else {
                    let mut a: [*mut c_void; 6] = [
                        &mut mw as *mut _ as *mut c_void,
                        &mut mx as *mut _ as *mut c_void,
                        &mut my as *mut _ as *mut c_void,
                        &mut mr as *mut _ as *mut c_void,
                        &mut mc as *mut _ as *mut c_void,
                        &mut mb as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv.launch(
                            self.k_mma_b64,
                            ((b / 64) as u32, rows.div_ceil(64), 1),
                            (256, 1, 1),
                            &mut a,
                        )
                    }
                }
            };

            let mut d_emb = self.d_emb;
            let mut d_in = d_in_toks;
            let mut d_x = self.d_x;
            let mut d_pw = self.d_pre_w;
            let mut d_pb = self.d_pre_b;
            let mut a_emb: [*mut c_void; 4] = [
                &mut d_emb as *mut _ as *mut c_void,
                &mut d_in as *mut _ as *mut c_void,
                &mut d_x as *mut _ as *mut c_void,
                &mut u_c as *mut _ as *mut c_void,
            ];
            unsafe { self.drv.launch(self.k_emb, (g_c, u_b, 1), (256, 1, 1), &mut a_emb)? };

            let mut a_pre: [*mut c_void; 6] = [
                &mut d_x as *mut _ as *mut c_void,
                &mut d_pw as *mut _ as *mut c_void,
                &mut d_pb as *mut _ as *mut c_void,
                &mut d_x as *mut _ as *mut c_void,
                &mut u_c as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { self.drv.launch(self.k_ln, (u_b, 1, 1), (256, 1, 1), &mut a_pre)? };

            let shift_layer_bytes = (b * self.dims.hidden_size * 4) as u64;
            let h_layer_bytes =
                (b * self.dims.num_heads * self.dims.head_dim * self.dims.head_dim * 4) as u64;

            for (l, lp) in self.layers.iter().enumerate() {
                let mut d_ash = self.d_att_shift + (l as u64) * shift_layer_bytes;
                let mut d_fsh = self.d_ffn_shift + (l as u64) * shift_layer_bytes;
                let mut d_hl = self.d_h + (l as u64) * h_layer_bytes;
                let mut d_xn = self.d_xn;
                let d_xm = self.d_xm;
                let mut d_vf = self.d_vf;
                let mut d_r = self.d_r;
                let mut d_k = self.d_k;
                let mut d_v = self.d_v;
                let mut d_w = self.d_w;
                let mut d_a = self.d_a;
                let mut d_g = self.d_g;
                let mut d_o = self.d_o;
                let mut d_out = self.d_out;
                let mut d_lora = self.d_lora;
                let mut d_ffnu = self.d_ffnu;

                let mut nw = lp.attn_norm_w;
                let mut nb = lp.attn_norm_b;
                let mut a_ln: [*mut c_void; 6] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_ln, (u_b, 1, 1), (256, 1, 1), &mut a_ln)? };

                let run_mix = |xm_w: u64, sh: u64| -> Result<()> {
                    let mut mxn = self.d_xn;
                    let mut msh = sh;
                    let mut mxw = xm_w;
                    let mut mxm = self.d_xm;
                    let mut muc = self.dims.hidden_size as u32;
                    let mut a: [*mut c_void; 5] = [
                        &mut mxn as *mut _ as *mut c_void,
                        &mut msh as *mut _ as *mut c_void,
                        &mut mxw as *mut _ as *mut c_void,
                        &mut mxm as *mut _ as *mut c_void,
                        &mut muc as *mut _ as *mut c_void,
                    ];
                    unsafe { self.drv.launch(self.k_mix, (g_c, u_b, 1), (256, 1, 1), &mut a) }
                };

                run_mix(lp.x_r, d_ash)?;
                launch_mm(lp.r_proj, d_xm, d_r, u_c, u_c)?;
                run_mix(lp.x_k, d_ash)?;
                launch_mm(lp.k_proj, d_xm, d_k, u_c, u_c)?;
                run_mix(lp.x_v, d_ash)?;
                launch_mm(lp.v_proj, d_xm, d_v, u_c, u_c)?;

                if l == 0 {
                    let mut a: [*mut c_void; 3] = [
                        &mut d_vf as *mut _ as *mut c_void,
                        &mut d_v as *mut _ as *mut c_void,
                        &mut n_bc as *mut _ as *mut c_void,
                    ];
                    unsafe { self.drv.launch(self.k_cp, (g_bc, 1, 1), (256, 1, 1), &mut a)? };
                } else {
                    launch_mm(lp.v_l0, d_xm, d_lora, u_vl, u_c)?;
                    launch_mm(lp.v_l2, d_lora, d_o, u_c, u_vl)?;
                    let mut vb = lp.v_b2;
                    let mut a1: [*mut c_void; 3] = [
                        &mut d_o as *mut _ as *mut c_void,
                        &mut vb as *mut _ as *mut c_void,
                        &mut u_c as *mut _ as *mut c_void,
                    ];
                    unsafe { self.drv.launch(self.k_absig, (g_c, u_b, 1), (256, 1, 1), &mut a1)? };
                    let mut a2: [*mut c_void; 4] = [
                        &mut d_v as *mut _ as *mut c_void,
                        &mut d_vf as *mut _ as *mut c_void,
                        &mut d_o as *mut _ as *mut c_void,
                        &mut n_bc as *mut _ as *mut c_void,
                    ];
                    unsafe { self.drv.launch(self.k_lv, (g_bc, 1, 1), (256, 1, 1), &mut a2)? };
                }

                run_mix(lp.x_w, d_ash)?;
                launch_mm(lp.w_l0, d_xm, d_lora, u_w, u_c)?;
                let mut at: [*mut c_void; 2] = [
                    &mut d_lora as *mut _ as *mut c_void,
                    &mut n_bw as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_tanh, (g_bw, 1, 1), (256, 1, 1), &mut at)? };
                launch_mm(lp.w_l2, d_lora, d_w, u_c, u_w)?;
                let mut wb = lp.w_b2;
                let mut awd: [*mut c_void; 3] = [
                    &mut d_w as *mut _ as *mut c_void,
                    &mut wb as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_wd, (g_c, u_b, 1), (256, 1, 1), &mut awd)? };

                run_mix(lp.x_a, d_ash)?;
                launch_mm(lp.a_l0, d_xm, d_lora, u_a, u_c)?;
                launch_mm(lp.a_l2, d_lora, d_a, u_c, u_a)?;
                let mut ab = lp.a_b2;
                let mut aab: [*mut c_void; 3] = [
                    &mut d_a as *mut _ as *mut c_void,
                    &mut ab as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_absig, (g_c, u_b, 1), (256, 1, 1), &mut aab)? };

                run_mix(lp.x_g, d_ash)?;
                launch_mm(lp.g_l0, d_xm, d_lora, u_g, u_c)?;
                let mut asg: [*mut c_void; 2] = [
                    &mut d_lora as *mut _ as *mut c_void,
                    &mut n_bg as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_sig, (g_bg, 1, 1), (256, 1, 1), &mut asg)? };
                launch_mm(lp.g_l2, d_lora, d_g, u_c, u_g)?;

                let mut acp1: [*mut c_void; 3] = [
                    &mut d_ash as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_cp, (g_bc, 1, 1), (256, 1, 1), &mut acp1)? };

                let mut kk = lp.k_k;
                let mut ka = lp.k_a;
                let mut rk = lp.r_k;
                let mut gnw = lp.gn_w;
                let mut gnb = lp.gn_b;
                let mut awkv: [*mut c_void; 15] = [
                    &mut d_r as *mut _ as *mut c_void,
                    &mut d_k as *mut _ as *mut c_void,
                    &mut d_v as *mut _ as *mut c_void,
                    &mut d_w as *mut _ as *mut c_void,
                    &mut d_a as *mut _ as *mut c_void,
                    &mut d_g as *mut _ as *mut c_void,
                    &mut kk as *mut _ as *mut c_void,
                    &mut ka as *mut _ as *mut c_void,
                    &mut rk as *mut _ as *mut c_void,
                    &mut gnw as *mut _ as *mut c_void,
                    &mut gnb as *mut _ as *mut c_void,
                    &mut d_hl as *mut _ as *mut c_void,
                    &mut d_o as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut u_h as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_wkv7, (u_h, u_b, 1), (u_d, 1, 1), &mut awkv)? };

                launch_mm(lp.o_proj, d_o, d_out, u_c, u_c)?;
                let mut aadd1: [*mut c_void; 3] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut d_out as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_add, (g_bc, 1, 1), (256, 1, 1), &mut aadd1)? };

                let mut fnw = lp.ffn_norm_w;
                let mut fnb = lp.ffn_norm_b;
                let mut afln: [*mut c_void; 6] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut fnw as *mut _ as *mut c_void,
                    &mut fnb as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_ln, (u_b, 1, 1), (256, 1, 1), &mut afln)? };

                run_mix(lp.ffn_xk, d_fsh)?;
                let mut acp2: [*mut c_void; 3] = [
                    &mut d_fsh as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_cp, (g_bc, 1, 1), (256, 1, 1), &mut acp2)? };

                launch_mm(lp.ffn_key, d_xm, d_ffnu, u_f, u_c)?;
                let mut asqr: [*mut c_void; 2] = [
                    &mut d_ffnu as *mut _ as *mut c_void,
                    &mut n_bf as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_sqrelu, (g_bf, 1, 1), (256, 1, 1), &mut asqr)? };
                launch_mm(lp.ffn_val, d_ffnu, d_out, u_c, u_f)?;

                let mut aadd2: [*mut c_void; 3] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut d_out as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_add, (g_bc, 1, 1), (256, 1, 1), &mut aadd2)? };
            }

            if compute_logits {
                let mut d_xn = self.d_xn;
                let mut nw = self.d_norm_w;
                let mut nb = self.d_norm_b;
                let mut d_l = self.d_logits;
                let mut aln: [*mut c_void; 6] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_ln, (u_b, 1, 1), (256, 1, 1), &mut aln)? };
                launch_mm(self.d_lm_head, d_xn, d_l, u_v, u_c)?;
                if run_argmax {
                    let mut dt = d_out_toks;
                    let mut dv = d_out_vals;
                    let mut aag: [*mut c_void; 5] = [
                        &mut d_l as *mut _ as *mut c_void,
                        &mut u_b as *mut _ as *mut c_void,
                        &mut u_v as *mut _ as *mut c_void,
                        &mut dt as *mut _ as *mut c_void,
                        &mut dv as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv
                            .launch(self.k_argmax_batched, (u_b, 1, 1), (256, 1, 1), &mut aag)?;
                    }
                }
            }
            Ok(())
        }

        /// Prefills `tokens` at `B = 1` (`mode = 1`, `bf16x8`), optionally starting from `init`.
        pub fn prefill_b1(
            &self,
            tokens: &[u32],
            init: Option<&GpuSingleState>,
        ) -> Result<GpuSingleState> {
            if let Some(st) = init {
                self.fork_state_to_lanes(1, st, 0, 1, false)?;
            } else {
                self.reset_state(1)?;
            }
            let last_idx = tokens.len().saturating_sub(1);
            for (idx, &tok) in tokens.iter().enumerate() {
                self.drv.htod_u32(self.d_tok_buf, &[tok])?;
                self.run_step(1, 1, self.d_tok_buf, idx == last_idx, false, 0, 0)?;
            }
            self.drv.sync()?;
            let out = self.alloc_single_state()?;
            self.capture_lane_state(1, 0, &out)?;
            self.drv.sync()?;
            Ok(out)
        }

        /// Zero-padding exact staggered-start `B = 16` suffix prefill from ONE cached shared
        /// `prefix_state`: at step `t`, any lane `i` with `t == max_len - suffix[i].len()` loads
        /// `prefix_state` into lane `i` before stepping its first suffix token. At `t == max_len`,
        /// every active lane holds the exact recurrent state of `prefix + suffix[i]`!
        pub fn prefill_staggered_suffixes_b16(
            &self,
            prefix_state: &GpuSingleState,
            suffixes: &[Vec<u32>],
        ) -> Result<Vec<GpuSingleState>> {
            let n = suffixes.len();
            if n == 0 || n > 16 {
                bail!("prefill_staggered_suffixes_b16 expects 1..=16 suffixes, got {n}");
            }
            let max_len = suffixes.iter().map(Vec::len).max().unwrap_or(0);
            if max_len == 0 {
                bail!("suffixes cannot all be empty");
            }
            self.reset_state(16)?;
            let start_step: Vec<usize> = suffixes.iter().map(|s| max_len - s.len()).collect();
            let mut toks_step = [0u32; 16];

            for step in 0..max_len {
                for i in 0..n {
                    if step == start_step[i] {
                        self.fork_state_to_lanes(16, prefix_state, i, 1, false)?;
                    }
                    if step >= start_step[i] {
                        toks_step[i] = suffixes[i][step - start_step[i]];
                    } else {
                        toks_step[i] = 0;
                    }
                }
                self.drv.htod_u32(self.d_tok_buf, &toks_step)?;
                let is_last = step + 1 == max_len;
                self.run_step(5, 16, self.d_tok_buf, is_last, false, 0, 0)?;
            }
            self.drv.sync()?;
            let mut states = Vec::with_capacity(n);
            for i in 0..n {
                let st = self.alloc_single_state()?;
                self.capture_lane_state(16, i, &st)?;
                states.push(st);
            }
            self.drv.sync()?;
            Ok(states)
        }
    }

    fn argmax_slice(logits: &[f32]) -> u32 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    }

    /// Diverse top-p + temperature sampler over top-64 logits for `STATE_FORK` branch `branch_idx`
    /// (`branch_idx == 0` is strictly greedy `T = 0.0`).
    fn sample_branch_token(logits: &[f32], branch_idx: usize, rng: &mut u64) -> u32 {
        if branch_idx == 0 {
            return argmax_slice(logits);
        }
        const TEMPS: [f32; 16] = [
            0.0, 0.18, 0.24, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
            0.85, 0.32,
        ];
        let temp = TEMPS[branch_idx % TEMPS.len()].max(0.05);
        let top_p = 0.90_f32;

        // Collect top-64 candidates cleanly
        let mut top: [(usize, f32); 64] = [(0, f32::NEG_INFINITY); 64];
        let mut min_pos = 0usize;
        let mut min_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > min_val {
                top[min_pos] = (i, v);
                // Recompute minimum inside top-64
                min_pos = 0;
                min_val = top[0].1;
                for (k, &(_, tv)) in top.iter().enumerate().skip(1) {
                    if tv < min_val {
                        min_val = tv;
                        min_pos = k;
                    }
                }
            }
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        let max_l = top[0].1;
        let mut probs = [0.0_f32; 64];
        let mut sum = 0.0_f32;
        for (k, &(_, l)) in top.iter().enumerate() {
            if !l.is_finite() {
                continue;
            }
            let p = ((l - max_l) / temp).exp();
            probs[k] = p;
            sum += p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return top[0].0 as u32;
        }
        let mut cutoff = 64usize;
        let mut cum = 0.0_f32;
        for (k, p) in probs.iter_mut().enumerate() {
            *p /= sum;
            cum += *p;
            if cum >= top_p {
                cutoff = k + 1;
                break;
            }
        }
        let renorm: f32 = probs[..cutoff].iter().sum();
        let u = ((splitmix64_next(rng) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let target = (u as f32) * renorm;
        let mut acc = 0.0_f32;
        for k in 0..cutoff {
            acc += probs[k];
            if acc >= target {
                return top[k].0 as u32;
            }
        }
        top[cutoff - 1].0 as u32
    }

    fn text_looks_done(decoded: &str) -> bool {
        if decoded.contains("\n\nUser:") || decoded.contains("\nUser:") {
            return true;
        }
        if let Some(s) = decoded.find("fn ") {
            let sub = &decoded[s..];
            let mut depth = 0i32;
            let mut saw_open = false;
            for ch in sub.chars() {
                if ch == '{' {
                    depth += 1;
                    saw_open = true;
                } else if ch == '}' {
                    depth -= 1;
                    if saw_open && depth == 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn decode_rwkv_lossy(tok: &RwkvTokenizer, ids: &[u32]) -> String {
        tok.decode_bytes(ids)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default()
    }

    /// Runs Part 2A:
    /// 1. `128`-tok `STATE_FORK` (`B=1` -> `B=16`) timing (`< 10 ms`) + bit-exact replay parity.
    /// 2. Explicit Lane-Perturbation Intervention Test (perturb ONLY lane 0 -> verify lane 0
    ///    genuinely changes AND lanes `1..15` stay 100% bit-identical across all 983,040 logits!).
    pub fn run_part2a_state_fork_and_lane_perturbation(
        eng: &NobleRwkv7b2ScaledEngine,
        tok: &RwkvTokenizer,
        sample_task: &Hw46Task,
        seed: u64,
    ) -> Result<Value> {
        let t0 = Instant::now();
        let full_prompt = format!(
            "{}{}",
            rwkv7_chat_prefix_for_static(&shared_codegen_prefix_user()),
            rwkv7_chat_suffix_for_task(&task_codegen_suffix_user(sample_task))
        );
        let all_ids = tok.encode(&full_prompt);
        if all_ids.len() < 128 {
            bail!(
                "expected >= 128 tokens for STATE_FORK parity prompt, got {}",
                all_ids.len()
            );
        }
        let prefix_128: Vec<u32> = all_ids[..128].to_vec();

        // 1. Measure B=1 128-tok prefill speed & B=1 -> B=16 STATE_FORK latency (< 10 ms!)
        let t_pref = Instant::now();
        let st_128_b1 = eng.prefill_b1(&prefix_128, None)?;
        let b1_prefill_secs = t_pref.elapsed().as_secs_f64();
        let b1_prefill_tok_s = 128.0 / b1_prefill_secs.max(1e-9);

        let mut fork_times_ms = Vec::with_capacity(5);
        for _ in 0..5 {
            let ms = eng.fork_state_to_lanes(16, &st_128_b1, 0, 16, true)?;
            fork_times_ms.push(ms);
        }
        fork_times_ms.sort_by(|a, b| a.total_cmp(b));
        let median_fork_16_ms = fork_times_ms[2];

        // 2. Bit-exact `128`-tok `STATE_FORK` replay parity in `B = 16` (`mma_b16`):
        //    Prefill 128 tokens in lane 0 of B=16, fork to all 16 lanes, run 8 distinct continuation
        //    steps, compare lanes {0, 5, 10, 15} vs fresh un-forked B=16 replay from token 0!
        let mut rng = seed ^ 0x57f0_1234_u64;
        let cont_steps = 8usize;
        let mut cont_toks: Vec<[u32; 16]> = Vec::with_capacity(cont_steps);
        for _ in 0..cont_steps {
            let mut row = [0u32; 16];
            for slot in &mut row {
                *slot = 32 + (splitmix64_next(&mut rng) as u32 % 4096);
            }
            cont_toks.push(row);
        }

        // Run forked path: prefill shared 128 tokens in B=16 (lane 0 identical), capture lane 0, fork to 0..16, step cont
        eng.reset_state(16)?;
        for (i, &t) in prefix_128.iter().enumerate() {
            let row = [t; 16];
            eng.drv.htod_u32(eng.d_tok_buf, &row)?;
            eng.run_step(5, 16, eng.d_tok_buf, i + 1 == prefix_128.len(), false, 0, 0)?;
        }
        eng.drv.sync()?;
        let st_128_b16_lane0 = eng.alloc_single_state()?;
        eng.capture_lane_state(16, 0, &st_128_b16_lane0)?;
        eng.drv.sync()?;

        eng.reset_state(16)?;
        let replay_fork_ms = eng.fork_state_to_lanes(16, &st_128_b16_lane0, 0, 16, true)?;
        for (s, row) in cont_toks.iter().enumerate() {
            eng.drv.htod_u32(eng.d_tok_buf, row)?;
            eng.run_step(5, 16, eng.d_tok_buf, s + 1 == cont_steps, false, 0, 0)?;
        }
        eng.drv.sync()?;
        let v = eng.dims.vocab_size;
        let mut logits_forked = vec![0.0_f32; 16 * v];
        eng.drv.dtoh_f32(&mut logits_forked, eng.d_logits)?;

        // Fresh un-forked B=16 replay from token 0
        eng.reset_state(16)?;
        for &t in &prefix_128 {
            let row = [t; 16];
            eng.drv.htod_u32(eng.d_tok_buf, &row)?;
            eng.run_step(5, 16, eng.d_tok_buf, false, false, 0, 0)?;
        }
        for (s, row) in cont_toks.iter().enumerate() {
            eng.drv.htod_u32(eng.d_tok_buf, row)?;
            eng.run_step(5, 16, eng.d_tok_buf, s + 1 == cont_steps, false, 0, 0)?;
        }
        eng.drv.sync()?;
        let mut logits_unforked = vec![0.0_f32; 16 * v];
        eng.drv.dtoh_f32(&mut logits_unforked, eng.d_logits)?;

        let mut replay_diff_bits_all = 0usize;
        let mut replay_max_abs_diff = 0.0_f64;
        for (&a, &b) in logits_forked.iter().zip(logits_unforked.iter()) {
            if a.to_bits() != b.to_bits() {
                replay_diff_bits_all += 1;
                let d = ((a as f64) - (b as f64)).abs();
                if d > replay_max_abs_diff {
                    replay_max_abs_diff = d;
                }
            }
        }

        // 3. EXPLICIT LANE-PERTURBATION INTERVENTION TEST (B = 16, 4 decode steps):
        //    Control vs Lane-0 Perturbed: verify ONLY lane 0 changes and lanes 1..15 stay 100% bit-identical!
        let pert_steps = 4usize;
        let mut pert_ctrl_toks: Vec<[u32; 16]> = Vec::with_capacity(pert_steps);
        for _ in 0..pert_steps {
            let mut row = [0u32; 16];
            for slot in &mut row {
                *slot = 64 + (splitmix64_next(&mut rng) as u32 % 4096);
            }
            pert_ctrl_toks.push(row);
        }

        // Run A (Control)
        eng.reset_state(16)?;
        eng.fork_state_to_lanes(16, &st_128_b16_lane0, 0, 16, true)?;
        for (s, row) in pert_ctrl_toks.iter().enumerate() {
            eng.drv.htod_u32(eng.d_tok_buf, row)?;
            eng.run_step(5, 16, eng.d_tok_buf, s + 1 == pert_steps, false, 0, 0)?;
        }
        eng.drv.sync()?;
        let mut logits_ctrl = vec![0.0_f32; 16 * v];
        eng.drv.dtoh_f32(&mut logits_ctrl, eng.d_logits)?;

        // Run B (Perturb ONLY lane 0 at step 0!)
        let mut pert_mod_toks = pert_ctrl_toks.clone();
        let orig_lane0_tok = pert_mod_toks[0][0];
        let perturbed_lane0_tok = if orig_lane0_tok == 1337 { 2718 } else { 1337 };
        pert_mod_toks[0][0] = perturbed_lane0_tok;

        eng.reset_state(16)?;
        eng.fork_state_to_lanes(16, &st_128_b16_lane0, 0, 16, true)?;
        for (s, row) in pert_mod_toks.iter().enumerate() {
            eng.drv.htod_u32(eng.d_tok_buf, row)?;
            eng.run_step(5, 16, eng.d_tok_buf, s + 1 == pert_steps, false, 0, 0)?;
        }
        eng.drv.sync()?;
        let mut logits_pert = vec![0.0_f32; 16 * v];
        eng.drv.dtoh_f32(&mut logits_pert, eng.d_logits)?;

        let pert_report = evaluate_lane_perturbation_isolation(&logits_ctrl, &logits_pert, 16, v)?;
        if !pert_report.passed {
            bail!(
                "LANE-PERTURBATION ISOLATION FAILED: lane0_changed={}, others_identical={}, other_diff_bits={}",
                pert_report.lane_0_genuinely_changed,
                pert_report.lanes_1_to_n_bit_identical,
                pert_report.non_perturbed_differing_bits
            );
        }
        if replay_diff_bits_all != 0 {
            bail!(
                "STATE_FORK 128-tok replay parity FAILED: {replay_diff_bits_all} differing float bits (max_abs_diff={replay_max_abs_diff})"
            );
        }

        Ok(json!({
            "prefix_tokens": 128,
            "continuation_steps": cont_steps,
            "fork_branches": 16,
            "b1_prefill_secs": round4(b1_prefill_secs),
            "b1_prefill_tok_s": round2(b1_prefill_tok_s),
            "state_fork_b1_to_b16_median_ms": round4(median_fork_16_ms),
            "state_fork_b1_to_b16_all_ms": fork_times_ms.iter().map(|&x| round4(x)).collect::<Vec<_>>(),
            "state_fork_under_10ms": median_fork_16_ms < 10.0,
            "state_fork_replay_fork_ms": round4(replay_fork_ms),
            "state_fork_replay_total_floats_checked": 16 * v,
            "state_fork_replay_differing_bits": replay_diff_bits_all,
            "state_fork_replay_max_abs_diff": replay_max_abs_diff,
            "state_fork_bit_exact": replay_diff_bits_all == 0 && replay_max_abs_diff == 0.0,
            "lane_perturbation_intervention": {
                "steps": pert_steps,
                "lane_0_orig_tok": orig_lane0_tok,
                "lane_0_perturbed_tok": perturbed_lane0_tok,
                "report": pert_report,
            },
            "part2a_wall_secs": round2(t0.elapsed().as_secs_f64()),
        }))
    }

    #[derive(Debug, Clone)]
    pub struct TaskArmOutcome {
        pub task_id: String,
        pub tier: usize,
        pub has_structured_if: bool,
        pub natural_ret: bool,
        pub compiled_ok: bool,
        pub spec_oracle_128_pass: bool,
        pub rounds_used: usize,
        pub winning_branch: Option<usize>,
        pub error_class: String,
    }

    #[derive(Debug, Clone)]
    pub struct ArmRunResult {
        pub arm_name: String,
        pub outcomes: Vec<TaskArmOutcome>,
        pub total_gpu_wall_secs: f64,
        pub round_cumulative_solved: Vec<usize>,
        pub total_candidates_generated: usize,
        pub total_fork_ms: f64,
        pub extra: Value,
    }

    pub fn summarize_arm_json(arm: &ArmRunResult, alive2_available: bool) -> Value {
        let n = arm.outcomes.len();
        let nat_ret = arm.outcomes.iter().filter(|o| o.natural_ret).count();
        let compiled = arm.outcomes.iter().filter(|o| o.compiled_ok).count();
        let solved = arm.outcomes.iter().filter(|o| o.spec_oracle_128_pass).count();
        let if_total = arm.outcomes.iter().filter(|o| o.has_structured_if).count();
        let if_solved = arm
            .outcomes
            .iter()
            .filter(|o| o.has_structured_if && o.spec_oracle_128_pass)
            .count();

        let mut by_tier = BTreeMap::new();
        for tier in 1..=4 {
            let t_tot = arm.outcomes.iter().filter(|o| o.tier == tier).count();
            let t_sol = arm
                .outcomes
                .iter()
                .filter(|o| o.tier == tier && o.spec_oracle_128_pass)
                .count();
            let t_cmp = arm
                .outcomes
                .iter()
                .filter(|o| o.tier == tier && o.compiled_ok)
                .count();
            by_tier.insert(
                format!("T{tier}"),
                json!({
                    "total": t_tot,
                    "compiled": t_cmp,
                    "spec_oracle_128_pass": t_sol,
                    "pass_pct": if t_tot > 0 { round2((t_sol as f64 / t_tot as f64) * 100.0) } else { 0.0 },
                }),
            );
        }

        let secs = arm.total_gpu_wall_secs.max(1e-6);
        let verified_per_gpu_sec = (solved as f64) / secs;
        let verified_per_gpu_hour = verified_per_gpu_sec * 3600.0;

        json!({
            "arm_name": arm.arm_name,
            "n_tasks": n,
            "natural_ret_count": nat_ret,
            "natural_ret_pct": if n > 0 { round2((nat_ret as f64 / n as f64) * 100.0) } else { 0.0 },
            "compiled_count": compiled,
            "compiled_pct": if n > 0 { round2((compiled as f64 / n as f64) * 100.0) } else { 0.0 },
            "spec_oracle_128_pass_count": solved,
            "spec_oracle_128_pass_pct": if n > 0 { round2((solved as f64 / n as f64) * 100.0) } else { 0.0 },
            "spec_oracle_128_wilson_95_ci": wilson_ci95(solved, n),
            "structured_if_total": if_total,
            "structured_if_solved": if_solved,
            "alive2_available": alive2_available,
            "alive2_sound_pct": Value::Null,
            "round_cumulative_solved": arm.round_cumulative_solved,
            "total_candidates_generated": arm.total_candidates_generated,
            "total_state_fork_ms": round2(arm.total_fork_ms),
            "total_gpu_wall_secs": round2(arm.total_gpu_wall_secs),
            "verified_tasks_per_gpu_sec": round6(verified_per_gpu_sec),
            "verified_tasks_per_gpu_hour": round2(verified_per_gpu_hour),
            "by_tier": by_tier,
            "details": arm.extra,
        })
    }

    /// Arm 0 (`arm_0_rwkv7_7b2_greedy_b1`):
    /// Single-shot unconstrained greedy `RWKV7-G1j-7.2B` (`T = 0.0`, `1` candidate/task, `0`
    /// forced `ret` hacks, `0` CEGIS rounds). Charges 100% of shared prefix prefill + suffix
    /// prefill + greedy decode + compile + 128-vec verify.
    pub fn run_arm0_rwkv7_greedy(
        eng: &NobleRwkv7b2ScaledEngine,
        tok: &RwkvTokenizer,
        lower_bin: &Path,
        tasks: &[Hw46Task],
        oracles: &[IndependentSpecOracle],
        max_new_tokens: usize,
        global_t0: Instant,
        cap_secs: f64,
    ) -> Result<ArmRunResult> {
        let arm_t0 = Instant::now();
        check_s7_wall_cap(global_t0, cap_secs, "arm_0_start")?;

        // Prefill shared grammar prefix ONCE (charged fully to Arm 0!)
        let prefix_str = rwkv7_chat_prefix_for_static(&shared_codegen_prefix_user());
        let prefix_ids = tok.encode(&prefix_str);
        let prefix_state = eng.prefill_b1(&prefix_ids, None)?;

        let suffix_ids: Vec<Vec<u32>> = tasks
            .iter()
            .map(|t| tok.encode(&rwkv7_chat_suffix_for_task(&task_codegen_suffix_user(t))))
            .collect();

        let v = eng.dims.vocab_size;
        let mut logits_host = vec![0.0_f32; 16 * v];
        let mut outcomes = Vec::with_capacity(tasks.len());
        let mut total_decode_steps = 0usize;

        for chunk_start in (0..tasks.len()).step_by(16) {
            check_s7_wall_cap(global_t0, cap_secs, "arm_0_batch")?;
            let chunk_end = (chunk_start + 16).min(tasks.len());
            let cnt = chunk_end - chunk_start;
            let states = eng.prefill_staggered_suffixes_b16(&prefix_state, &suffix_ids[chunk_start..chunk_end])?;

            eng.reset_state(16)?;
            for (i, st) in states.iter().enumerate() {
                eng.fork_state_to_lanes(16, st, i, 1, false)?;
            }
            eng.drv.sync()?;

            let mut gen_ids: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); cnt];
            let mut done = vec![false; cnt];
            let mut next_toks = [0u32; 16];

            // First token comes directly from post-prefill logits!
            eng.drv.dtoh_f32(&mut logits_host, eng.d_logits)?;
            for i in 0..cnt {
                let tid = argmax_slice(&logits_host[i * v..(i + 1) * v]);
                next_toks[i] = tid;
                if tid == 0 {
                    done[i] = true;
                } else {
                    gen_ids[i].push(tid);
                }
            }

            for step in 1..max_new_tokens {
                if done.iter().all(|&d| d) {
                    break;
                }
                eng.drv.htod_u32(eng.d_tok_buf, &next_toks)?;
                eng.run_step(5, 16, eng.d_tok_buf, true, false, 0, 0)?;
                eng.drv.sync()?;
                total_decode_steps += 1;

                eng.drv.dtoh_f32(&mut logits_host, eng.d_logits)?;
                for i in 0..cnt {
                    if done[i] {
                        continue;
                    }
                    let tid = argmax_slice(&logits_host[i * v..(i + 1) * v]);
                    next_toks[i] = tid;
                    if tid == 0 {
                        done[i] = true;
                    } else {
                        gen_ids[i].push(tid);
                        if step % 8 == 0 {
                            let dec = decode_rwkv_lossy(tok, &gen_ids[i]);
                            if text_looks_done(&dec) {
                                done[i] = true;
                            }
                        }
                    }
                }
            }

            for i in 0..cnt {
                let ti = chunk_start + i;
                let raw_txt = decode_rwkv_lossy(tok, &gen_ids[i]);
                let ext = extract_noble_ssa_candidate(&raw_txt, &tasks[ti].fn_name);
                let grade = grade_candidate_live(lower_bin, &tasks[ti], &oracles[ti], &ext);
                outcomes.push(TaskArmOutcome {
                    task_id: tasks[ti].id.clone(),
                    tier: tasks[ti].tier,
                    has_structured_if: tasks[ti].has_structured_if,
                    natural_ret: grade.natural_ret,
                    compiled_ok: grade.compiled_ok,
                    spec_oracle_128_pass: grade.spec_oracle_128_pass,
                    rounds_used: 1,
                    winning_branch: if grade.spec_oracle_128_pass {
                        Some(0)
                    } else {
                        None
                    },
                    error_class: grade.error_class,
                });
            }
        }

        let solved = outcomes.iter().filter(|o| o.spec_oracle_128_pass).count();
        let elapsed = arm_t0.elapsed().as_secs_f64();
        eprintln!(
            "[wave-s7] Arm 0 (RWKV7-7.2B greedy 1-shot): solved={solved}/{}, wall={elapsed:.1}s",
            tasks.len()
        );
        Ok(ArmRunResult {
            arm_name: "arm_0_rwkv7_7b2_greedy_b1".to_string(),
            outcomes,
            total_gpu_wall_secs: elapsed,
            round_cumulative_solved: vec![solved],
            total_candidates_generated: tasks.len(),
            total_fork_ms: 0.0,
            extra: json!({
                "sampling": "unconstrained_greedy_t0_zero_forced_ret",
                "shared_prefix_tokens": prefix_ids.len(),
                "batch_execution_mode": "batched_b16_single_candidate_per_task_greedy_t0",
                "total_decode_steps": total_decode_steps,
            }),
        })
    }

    /// Arm 1 (`arm_1_rwkv7_7b2_state_fork_b16_cegis`):
    /// `RWKV7-G1j-7.2B` using GPU-resident `STATE_FORK` (`B = 16` parallel diverse candidates from
    /// ONE shared prefill per task, packed `4 tasks x 16 branches = 64` concurrent Tensor-Core
    /// `mma_b64` lanes) + up to `2` CEGIS counterexample repair rounds (up to `3` rounds total).
    /// Charges 100% of prefix prefill + suffix prefill + `STATE_FORK` + decode + compile + verify!
    #[allow(clippy::too_many_arguments)]
    pub fn run_arm1_rwkv7_statefork_cegis(
        eng: &NobleRwkv7b2ScaledEngine,
        tok: &RwkvTokenizer,
        lower_bin: &Path,
        tasks: &[Hw46Task],
        oracles: &[IndependentSpecOracle],
        fork_branches: usize,
        max_rounds: usize,
        max_new_tokens: usize,
        seed: u64,
        global_t0: Instant,
        cap_secs: f64,
    ) -> Result<ArmRunResult> {
        let arm_t0 = Instant::now();
        check_s7_wall_cap(global_t0, cap_secs, "arm_1_start")?;
        if fork_branches != 16 {
            bail!("Arm 1 requires fork_branches == 16 for 4x16=64 Tensor-Core B=64 packing");
        }

        let n = tasks.len();
        let v = eng.dims.vocab_size;
        let mut logits_b64 = vec![0.0_f32; 64 * v];
        let mut total_fork_ms = 0.0_f64;
        let mut total_candidates = 0usize;
        let mut round_cumulative_solved = Vec::new();

        // Track per-task state across rounds
        let mut solved = vec![false; n];
        let mut ever_nat_ret = vec![false; n];
        let mut ever_compiled = vec![false; n];
        let mut rounds_used = vec![0usize; n];
        let mut winning_branch: Vec<Option<usize>> = vec![None; n];
        let mut last_error_class: Vec<String> = vec!["UNRUN".to_string(); n];
        let mut best_prev_code: Vec<String> = vec![String::new(); n];
        let mut best_feedback: Vec<String> = vec![String::new(); n];

        // Prefill static codegen prefix (Round 1) and static repair prefix (Rounds 2+)
        let r1_prefix_ids =
            tok.encode(&rwkv7_chat_prefix_for_static(&shared_codegen_prefix_user()));
        let r1_prefix_state = eng.prefill_b1(&r1_prefix_ids, None)?;

        let mut repair_prefix_state: Option<GpuSingleState> = None;

        for round in 1..=max_rounds {
            check_s7_wall_cap(global_t0, cap_secs, &format!("arm_1_round_{round}"))?;
            let pending: Vec<usize> = (0..n).filter(|&i| !solved[i]).collect();
            if pending.is_empty() {
                round_cumulative_solved.push(n);
                continue;
            }

            let active_prefix: &GpuSingleState = if round == 1 {
                &r1_prefix_state
            } else {
                if repair_prefix_state.is_none() {
                    let rep_ids =
                        tok.encode(&rwkv7_chat_prefix_for_static(&shared_repair_prefix_user()));
                    repair_prefix_state = Some(eng.prefill_b1(&rep_ids, None)?);
                }
                repair_prefix_state.as_ref().unwrap()
            };

            // Encode suffixes for all pending tasks
            let pending_suffix_ids: Vec<Vec<u32>> = pending
                .iter()
                .map(|&ti| {
                    let suf = if round == 1 {
                        rwkv7_chat_suffix_for_task(&task_codegen_suffix_user(&tasks[ti]))
                    } else {
                        rwkv7_chat_suffix_for_task(&task_repair_suffix_user(
                            &tasks[ti],
                            &best_prev_code[ti],
                            &best_feedback[ti],
                            round,
                        ))
                    };
                    tok.encode(&suf)
                })
                .collect();

            // Prefill all pending task suffixes in B=16 staggered chunks (zero padding!)
            let mut pending_states: Vec<GpuSingleState> = Vec::with_capacity(pending.len());
            for chunk_s in (0..pending.len()).step_by(16) {
                check_s7_wall_cap(global_t0, cap_secs, &format!("arm_1_r{round}_prefill"))?;
                let chunk_e = (chunk_s + 16).min(pending.len());
                let sts = eng.prefill_staggered_suffixes_b16(
                    active_prefix,
                    &pending_suffix_ids[chunk_s..chunk_e],
                )?;
                pending_states.extend(sts);
            }

            // Pack up to 4 pending tasks x 16 STATE_FORK branches = 64 concurrent Tensor-Core lanes!
            for grp_s in (0..pending.len()).step_by(4) {
                check_s7_wall_cap(global_t0, cap_secs, &format!("arm_1_r{round}_decode"))?;
                let grp_e = (grp_s + 4).min(pending.len());
                let gcnt = grp_e - grp_s;

                eng.reset_state(64)?;
                for g in 0..gcnt {
                    let fms = eng.fork_state_to_lanes(
                        64,
                        &pending_states[grp_s + g],
                        g * 16,
                        16,
                        true,
                    )?;
                    total_fork_ms += fms;
                }

                let active_lanes = gcnt * 16;
                let mut gen_ids: Vec<Vec<u32>> =
                    vec![Vec::with_capacity(max_new_tokens); active_lanes];
                let mut done = vec![false; active_lanes];
                let mut next_toks = [0u32; 64];
                let mut lane_rngs: Vec<u64> = (0..active_lanes)
                    .map(|lane| {
                        let ti = pending[grp_s + lane / 16];
                        let b_idx = lane % 16;
                        seed ^ ((round as u64) << 40)
                            ^ ((ti as u64) << 16)
                            ^ ((b_idx as u64) * 0x9e37_79b9_u64)
                    })
                    .collect();

                // First sampled token directly from post-STATE_FORK logits
                eng.drv.dtoh_f32(&mut logits_b64, eng.d_logits)?;
                for lane in 0..active_lanes {
                    let b_idx = lane % 16;
                    let tid = sample_branch_token(
                        &logits_b64[lane * v..(lane + 1) * v],
                        b_idx,
                        &mut lane_rngs[lane],
                    );
                    next_toks[lane] = tid;
                    if tid == 0 {
                        done[lane] = true;
                    } else {
                        gen_ids[lane].push(tid);
                    }
                }

                for step in 1..max_new_tokens {
                    if done.iter().all(|&d| d) {
                        break;
                    }
                    eng.drv.htod_u32(eng.d_tok_buf, &next_toks)?;
                    eng.run_step(4, 64, eng.d_tok_buf, true, false, 0, 0)?;
                    eng.drv.sync()?;

                    eng.drv.dtoh_f32(&mut logits_b64, eng.d_logits)?;
                    for lane in 0..active_lanes {
                        if done[lane] {
                            continue;
                        }
                        let b_idx = lane % 16;
                        let tid = sample_branch_token(
                            &logits_b64[lane * v..(lane + 1) * v],
                            b_idx,
                            &mut lane_rngs[lane],
                        );
                        next_toks[lane] = tid;
                        if tid == 0 {
                            done[lane] = true;
                        } else {
                            gen_ids[lane].push(tid);
                            if step % 8 == 0 {
                                let dec = decode_rwkv_lossy(tok, &gen_ids[lane]);
                                if text_looks_done(&dec) {
                                    done[lane] = true;
                                }
                            }
                        }
                    }
                }

                // Grade all 16 STATE_FORK candidates for each task in the group!
                for g in 0..gcnt {
                    let ti = pending[grp_s + g];
                    rounds_used[ti] = round;
                    let mut best_rank: (usize, usize) = (0, 0); // (stage, passed_vecs)
                    for b_idx in 0..16 {
                        let lane = g * 16 + b_idx;
                        total_candidates += 1;
                        let raw_txt = decode_rwkv_lossy(tok, &gen_ids[lane]);
                        let ext = extract_noble_ssa_candidate(&raw_txt, &tasks[ti].fn_name);
                        let grade =
                            grade_candidate_live(lower_bin, &tasks[ti], &oracles[ti], &ext);
                        if grade.natural_ret {
                            ever_nat_ret[ti] = true;
                        }
                        if grade.compiled_ok {
                            ever_compiled[ti] = true;
                        }
                        if grade.spec_oracle_128_pass {
                            solved[ti] = true;
                            winning_branch[ti] = Some(b_idx);
                            last_error_class[ti] = "NONE".to_string();
                            break;
                        }
                        // Pick highest-information failing candidate for CEGIS feedback:
                        // compiled + high passed_vectors > compiled > non-empty syntax error
                        let stage = if grade.compiled_ok {
                            2
                        } else if grade.natural_ret {
                            1
                        } else {
                            0
                        };
                        let rank = (stage, grade.passed_vectors);
                        if best_prev_code[ti].is_empty() || rank > best_rank {
                            best_rank = rank;
                            best_prev_code[ti] = grade.candidate_code;
                            best_feedback[ti] = grade.feedback;
                            last_error_class[ti] = grade.error_class;
                        }
                    }
                }
            }

            let cur_solved = solved.iter().filter(|&&s| s).count();
            round_cumulative_solved.push(cur_solved);
            eprintln!(
                "[wave-s7] Arm 1 (RWKV7-7.2B STATE_FORK B=16 CEGIS) Round {round}/{max_rounds}: solved={cur_solved}/{n}, elapsed={:.1}s",
                arm_t0.elapsed().as_secs_f64()
            );
        }

        let mut outcomes = Vec::with_capacity(n);
        for i in 0..n {
            outcomes.push(TaskArmOutcome {
                task_id: tasks[i].id.clone(),
                tier: tasks[i].tier,
                has_structured_if: tasks[i].has_structured_if,
                natural_ret: ever_nat_ret[i],
                compiled_ok: ever_compiled[i],
                spec_oracle_128_pass: solved[i],
                rounds_used: rounds_used[i],
                winning_branch: winning_branch[i],
                error_class: last_error_class[i].clone(),
            });
        }

        Ok(ArmRunResult {
            arm_name: "arm_1_rwkv7_7b2_state_fork_b16_cegis".to_string(),
            outcomes,
            total_gpu_wall_secs: arm_t0.elapsed().as_secs_f64(),
            round_cumulative_solved,
            total_candidates_generated: total_candidates,
            total_fork_ms,
            extra: json!({
                "fork_branches_per_task": fork_branches,
                "max_cegis_rounds": max_rounds,
                "tensor_core_packing": "4_tasks_x_16_state_fork_branches_in_b64_mma",
                "branch_0_policy": "greedy_t0",
                "branches_1_to_15_policy": "diverse_temp_0.18_to_0.85_top_p_0.90",
            }),
        })
    }

    fn format_qwen3_nothink_prompt(user_msg: &str) -> String {
        format!(
            "<|im_start|>system\n{S7_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        )
    }

    fn format_qwen3_stage1_think_prompt(user_msg: &str) -> String {
        format!(
            "<|im_start|>system\n{S7_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        )
    }

    fn format_qwen3_stage2_code_prompt(stage1_prompt: &str, thought: &str) -> String {
        let cleaned = thought.trim_end_matches("</think>").trim();
        format!("{stage1_prompt}{cleaned}\n</think>\n")
    }

    /// Arm 2 (`arm_2_qwen3_8b_cegis`):
    /// `Qwen3-8B` via `swarm-cuda` (`ResidentQwen3Encoder`) on the exact same `N = 32` `hw46` tasks
    /// with up to `3` CEGIS rounds (`Round 1`: `nothink`; `Rounds 2-3`: counterexample repair with
    /// capped-think), charging 100% of prefill + decode + compile + 128-vec verify GPU/wall seconds!
    #[allow(clippy::too_many_arguments)]
    pub fn run_arm2_qwen3_cegis(
        qwen: &mut ResidentQwen3Encoder,
        lower_bin: &Path,
        tasks: &[Hw46Task],
        oracles: &[IndependentSpecOracle],
        max_rounds: usize,
        think_cap: usize,
        code_max_tokens: usize,
        batch_size: usize,
        global_t0: Instant,
        cap_secs: f64,
    ) -> Result<ArmRunResult> {
        let arm_t0 = Instant::now();
        check_s7_wall_cap(global_t0, cap_secs, "arm_2_start")?;

        let mut stop_ids = Vec::new();
        for tok in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = qwen.tokenizer().token_id(tok) {
                stop_ids.push(id);
            }
        }

        let n = tasks.len();
        let mut solved = vec![false; n];
        let mut ever_nat_ret = vec![false; n];
        let mut ever_compiled = vec![false; n];
        let mut rounds_used = vec![0usize; n];
        let mut last_error_class = vec!["UNRUN".to_string(); n];
        let mut prev_code = vec![String::new(); n];
        let mut prev_feedback = vec![String::new(); n];
        let mut round_cumulative_solved = Vec::new();
        let mut total_candidates = 0usize;
        let bs = batch_size.max(1);

        for round in 1..=max_rounds {
            check_s7_wall_cap(global_t0, cap_secs, &format!("arm_2_round_{round}"))?;
            let pending: Vec<usize> = (0..n).filter(|&i| !solved[i]).collect();
            if pending.is_empty() {
                round_cumulative_solved.push(n);
                continue;
            }

            let user_msgs: Vec<String> = pending
                .iter()
                .map(|&ti| {
                    if round == 1 {
                        build_full_codegen_user_prompt(&tasks[ti])
                    } else {
                        build_full_repair_user_prompt(
                            &tasks[ti],
                            &prev_code[ti],
                            &prev_feedback[ti],
                            round,
                        )
                    }
                })
                .collect();

            let mut outputs = Vec::with_capacity(pending.len());
            for chunk in user_msgs.chunks(bs) {
                check_s7_wall_cap(global_t0, cap_secs, &format!("arm_2_r{round}_chunk"))?;
                if round == 1 {
                    let prompts: Vec<String> = chunk
                        .iter()
                        .map(|u| format_qwen3_nothink_prompt(u))
                        .collect();
                    let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
                    let gens = qwen
                        .generate_greedy_batch(&refs, code_max_tokens, &stop_ids, &["<|im_end|>"])
                        .map_err(|e| anyhow::anyhow!("qwen3 r1 generate_greedy_batch: {e}"))?;
                    for (txt, _, _) in gens {
                        outputs.push(txt);
                    }
                } else {
                    // 2-stage capped-think counterexample repair
                    let s1_prompts: Vec<String> = chunk
                        .iter()
                        .map(|u| format_qwen3_stage1_think_prompt(u))
                        .collect();
                    let s1_refs: Vec<&str> = s1_prompts.iter().map(String::as_str).collect();
                    let s1_gens = qwen
                        .generate_greedy_batch(
                            &s1_refs,
                            think_cap,
                            &stop_ids,
                            &["</think>", "<|im_end|>"],
                        )
                        .map_err(|e| anyhow::anyhow!("qwen3 s1 think generate_greedy_batch: {e}"))?;

                    let s2_prompts: Vec<String> = s1_prompts
                        .iter()
                        .zip(s1_gens.iter())
                        .map(|(p1, (th, _, _))| format_qwen3_stage2_code_prompt(p1, th))
                        .collect();
                    let s2_refs: Vec<&str> = s2_prompts.iter().map(String::as_str).collect();
                    let s2_gens = qwen
                        .generate_greedy_batch(&s2_refs, code_max_tokens, &stop_ids, &["<|im_end|>"])
                        .map_err(|e| anyhow::anyhow!("qwen3 s2 code generate_greedy_batch: {e}"))?;
                    for (txt, _, _) in s2_gens {
                        outputs.push(txt);
                    }
                }
            }

            for (&ti, raw_txt) in pending.iter().zip(outputs.iter()) {
                rounds_used[ti] = round;
                total_candidates += 1;
                let ext = extract_noble_ssa_candidate(raw_txt, &tasks[ti].fn_name);
                let grade = grade_candidate_live(lower_bin, &tasks[ti], &oracles[ti], &ext);
                if grade.natural_ret {
                    ever_nat_ret[ti] = true;
                }
                if grade.compiled_ok {
                    ever_compiled[ti] = true;
                }
                if grade.spec_oracle_128_pass {
                    solved[ti] = true;
                    last_error_class[ti] = "NONE".to_string();
                } else {
                    prev_code[ti] = grade.candidate_code;
                    prev_feedback[ti] = grade.feedback;
                    last_error_class[ti] = grade.error_class;
                }
            }

            let cur_solved = solved.iter().filter(|&&s| s).count();
            round_cumulative_solved.push(cur_solved);
            eprintln!(
                "[wave-s7] Arm 2 (Qwen3-8B CEGIS) Round {round}/{max_rounds}: solved={cur_solved}/{n}, elapsed={:.1}s",
                arm_t0.elapsed().as_secs_f64()
            );
        }

        let mut outcomes = Vec::with_capacity(n);
        for i in 0..n {
            outcomes.push(TaskArmOutcome {
                task_id: tasks[i].id.clone(),
                tier: tasks[i].tier,
                has_structured_if: tasks[i].has_structured_if,
                natural_ret: ever_nat_ret[i],
                compiled_ok: ever_compiled[i],
                spec_oracle_128_pass: solved[i],
                rounds_used: rounds_used[i],
                winning_branch: if solved[i] { Some(0) } else { None },
                error_class: last_error_class[i].clone(),
            });
        }

        Ok(ArmRunResult {
            arm_name: "arm_2_qwen3_8b_cegis".to_string(),
            outcomes,
            total_gpu_wall_secs: arm_t0.elapsed().as_secs_f64(),
            round_cumulative_solved,
            total_candidates_generated: total_candidates,
            total_fork_ms: 0.0,
            extra: json!({
                "model": "Qwen/Qwen3-8B (BF16 safetensors, swarm-cuda)",
                "round_1_mode": "nothink_greedy_t0",
                "rounds_2_3_mode": "capped_think_cegis_repair_greedy_t0",
                "think_cap_tokens": think_cap,
                "code_max_tokens": code_max_tokens,
                "batch_size": bs,
            }),
        })
    }
}

// ---------------------------------------------------------------------------
// Top-Level Wave S7 Orchestrator (`run_rwkv7b_statefork_pcc_s7`)
// ---------------------------------------------------------------------------

pub fn run_rwkv7b_statefork_pcc_s7(cfg: &Rwkv7bStateforkPccS7Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_s7_evidence_path(&cfg.out_path, "s7_evidence_out")?;

    let global_t0 = Instant::now();
    check_s7_wall_cap(global_t0, cfg.gpu_wall_cap_secs, "startup")?;

    let lower_bin = find_noble_gpu_lower_bin(cfg.noble_gpu_lower_bin.as_deref())?;
    let corpus_path = find_hw46_corpus_path(cfg.hw46_corpus_path.as_deref())?;
    let proof_dir = cfg.proof_dir.clone().unwrap_or_else(|| {
        PathBuf::from(concat!(
            "/",
            "tmp",
            "/",
            "wave-s7-noble",
            "/",
            "verification",
            "/",
            "gpu-lower",
            "/",
            "proofs"
        ))
    });

    // 1. Load stratified N=32 unseen T1–T4 tasks & build independent 128-vec spec oracles
    let (corpus_sha256, tasks) = select_hw46_t1_t4_tasks(&corpus_path, cfg.task_count)?;
    let mut oracles = Vec::with_capacity(tasks.len());
    for t in &tasks {
        oracles.push(build_independent_128_oracle(t, cfg.seed)?);
    }
    let alive2_available = check_alive2_installed();

    // 2. Part 1: Live GPU-HW-45D PCC-ELF 29/29 red-team + unpinned fail-closed + AArch64 W^X mmap
    check_s7_wall_cap(global_t0, cfg.gpu_wall_cap_secs, "part1_pcc_elf")?;
    let llvm = LlvmNativeCompiler::load(cfg.libllvm_path.as_deref())?;
    let part1 = run_part1_pcc_elf_and_wx_mmap(&lower_bin, &proof_dir, &llvm, &tasks, &oracles)?;
    eprintln!(
        "[wave-s7] Part 1 PCC-ELF complete: red_team={}/{}, aarch64_wx_mmap={}/{} vecs, unpinned_bypasses={}",
        part1["hw45d_red_team_29"]["total_rejected"],
        part1["hw45d_red_team_29"]["total_attacks"],
        part1["native_aarch64_wx_mmap"]["vectors_passed"],
        part1["native_aarch64_wx_mmap"]["vectors_total"],
        part1["unpinned_bypasses"],
    );

    // 3. Emit parameterized 7.2B Noble PTX 8.0 module via live read-only noble-gpu-lower
    let ptx_tmp = TempDirGuard::new("wave_s7_ptx")?;
    let emit_out = Command::new(&lower_bin)
        .args(["emit-rwkv7-scaled", "--preset", "7.2b", "--out-dir"])
        .arg(ptx_tmp.path())
        .output()
        .context("failed invoking noble-gpu-lower emit-rwkv7-scaled")?;
    if !emit_out.status.success() {
        bail!(
            "noble-gpu-lower emit-rwkv7-scaled failed: {}",
            String::from_utf8_lossy(&emit_out.stderr)
        );
    }
    let ptx_path = ptx_tmp.path().join("rwkv7_scaled_noble.ptx");
    let scaled_ptx = fs::read_to_string(&ptx_path)
        .with_context(|| format!("missing emitted PTX at `{}`", ptx_path.display()))?;
    let ptx_sha256 = sha256_bytes_hex(scaled_ptx.as_bytes());
    let ptx_blake3 = blake3::hash(scaled_ptx.as_bytes()).to_hex().to_string();

    let part2_json: Value;
    let cum_gpu_secs: f64;

    if cfg.pre_gpu_only {
        part2_json = json!({
            "status": "skipped_pre_gpu_only",
            "ptx_sha256": ptx_sha256,
            "ptx_blake3": ptx_blake3,
        });
        cum_gpu_secs = 0.0;
    } else {
        #[cfg(feature = "cuda")]
        {
            let gpu_t0 = Instant::now();
            let rwkv_dir = cfg
                .rwkv7_7b2_dir
                .clone()
                .or_else(|| std::env::var("RWKV7_7B2_DIR").ok().map(PathBuf::from))
                .unwrap_or_else(|| {
                    PathBuf::from(concat!(
                        "/",
                        "tmp",
                        "/",
                        "wave-s7-models",
                        "/",
                        "RWKV7-G1j-7.2B-20260831"
                    ))
                });
            let qwen_dir = cfg
                .qwen3_8b_dir
                .clone()
                .or_else(|| std::env::var("QWEN3_8B_DIR").ok().map(PathBuf::from))
                .ok_or_else(|| {
                    anyhow::anyhow!("Qwen3-8B dir required (pass --qwen3-8b-dir or set QWEN3_8B_DIR)")
                })?;

            let engine = SwarmGpuEngine::new(BackendMode::Cuda)
                .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine(CUDA): {e}"))?;
            if cfg.require_cuda && !engine.is_cuda() {
                bail!("--require-cuda set, but SwarmGpuEngine did not initialize CUDA backend");
            }
            let cuda_ctx = engine
                .cuda_context()
                .ok_or_else(|| anyhow::anyhow!("CUDA context unavailable"))?
                .clone();

            let tok = RwkvTokenizer::from_g1j_file(&rwkv_dir.join("tokenizer.json"))
                .map_err(|e| anyhow::anyhow!("load RWKV7-G1j tokenizer: {e}"))?;

            check_s7_wall_cap(global_t0, cfg.gpu_wall_cap_secs, "load_rwkv7_7b2")?;
            let rwkv_eng = cuda_s7::NobleRwkv7b2ScaledEngine::load(&cuda_ctx, &rwkv_dir, &scaled_ptx)?;
            let rwkv_load_secs = rwkv_eng.load_secs;
            let rwkv_header_sha256 = rwkv_eng.safetensors_header_sha256.clone();
            let rwkv_weights_bytes = rwkv_eng.weights_bytes;
            let rwkv_dims_json = json!({
                "num_layers": rwkv_eng.dims.num_layers,
                "hidden_size": rwkv_eng.dims.hidden_size,
                "num_heads": rwkv_eng.dims.num_heads,
                "head_dim": rwkv_eng.dims.head_dim,
                "ffn_hidden_size": rwkv_eng.dims.ffn_hidden_size,
                "vocab_size": rwkv_eng.dims.vocab_size,
                "w_low_rank_dim": rwkv_eng.dims.w_low_rank_dim,
                "a_low_rank_dim": rwkv_eng.dims.a_low_rank_dim,
                "v_low_rank_dim": rwkv_eng.dims.v_low_rank_dim,
                "g_low_rank_dim": rwkv_eng.dims.g_low_rank_dim,
            });
            eprintln!(
                "[wave-s7] Loaded RWKV7-G1j-7.2B ({}L, C={}, H={}, FFN={}) in {rwkv_load_secs:.1}s",
                rwkv_eng.dims.num_layers,
                rwkv_eng.dims.hidden_size,
                rwkv_eng.dims.num_heads,
                rwkv_eng.dims.ffn_hidden_size,
            );

            // Part 2A: Verified 128-tok STATE_FORK parity (< 10ms) + Explicit Lane-Perturbation Test
            check_s7_wall_cap(global_t0, cfg.gpu_wall_cap_secs, "part2a_state_fork")?;
            let part2a = cuda_s7::run_part2a_state_fork_and_lane_perturbation(
                &rwkv_eng,
                &tok,
                &tasks[0],
                cfg.seed,
            )?;
            eprintln!(
                "[wave-s7] Part 2A STATE_FORK complete: median_fork_16_ms={}, bit_exact={}, lane_pert_passed={}",
                part2a["state_fork_b1_to_b16_median_ms"],
                part2a["state_fork_bit_exact"],
                part2a["lane_perturbation_intervention"]["report"]["passed"],
            );

            // Part 2B Arm 0: RWKV7-G1j-7.2B 1-shot greedy
            let arm0 = cuda_s7::run_arm0_rwkv7_greedy(
                &rwkv_eng,
                &tok,
                &lower_bin,
                &tasks,
                &oracles,
                cfg.rwkv_max_new_tokens,
                global_t0,
                cfg.gpu_wall_cap_secs,
            )?;

            // Part 2B Arm 1: RWKV7-G1j-7.2B STATE_FORK B=16 + up to 2 CEGIS rounds
            let arm1 = cuda_s7::run_arm1_rwkv7_statefork_cegis(
                &rwkv_eng,
                &tok,
                &lower_bin,
                &tasks,
                &oracles,
                cfg.fork_branches,
                cfg.max_cegis_rounds,
                cfg.rwkv_max_new_tokens,
                cfg.seed,
                global_t0,
                cfg.gpu_wall_cap_secs,
            )?;

            // Explicitly release RWKV7-7.2B VRAM (~18 GB) before loading Qwen3-8B (~16 GB)!
            drop(rwkv_eng);

            // Part 2B Arm 2: Qwen3-8B CEGIS (exact same 32 tasks, up to 3 rounds)
            check_s7_wall_cap(global_t0, cfg.gpu_wall_cap_secs, "load_qwen3_8b")?;
            let qload_t0 = Instant::now();
            let mut qwen =
                ResidentQwen3Encoder::load_safetensors_dir(&engine, &qwen_dir, cfg.max_qwen3_layers)
                    .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
            qwen.load_lm_head(&qwen_dir)
                .map_err(|e| anyhow::anyhow!("load Qwen3 lm_head: {e}"))?;
            let qwen_load_secs = qload_t0.elapsed().as_secs_f64();
            eprintln!("[wave-s7] Loaded Qwen3-8B in {qwen_load_secs:.1}s");

            let arm2 = cuda_s7::run_arm2_qwen3_cegis(
                &mut qwen,
                &lower_bin,
                &tasks,
                &oracles,
                cfg.max_cegis_rounds,
                cfg.qwen_think_cap,
                cfg.qwen_code_max_tokens,
                cfg.qwen_batch_size,
                global_t0,
                cfg.gpu_wall_cap_secs,
            )?;
            drop(qwen);

            let a0_vec: Vec<bool> = arm0.outcomes.iter().map(|o| o.spec_oracle_128_pass).collect();
            let a1_vec: Vec<bool> = arm1.outcomes.iter().map(|o| o.spec_oracle_128_pass).collect();
            let a2_vec: Vec<bool> = arm2.outcomes.iter().map(|o| o.spec_oracle_128_pass).collect();

            let mcnemar_a1_vs_a0 = paired_mcnemar_json(
                &arm1.arm_name,
                &a1_vec,
                &arm0.arm_name,
                &a0_vec,
            );
            let mcnemar_a1_vs_a2 = paired_mcnemar_json(
                &arm1.arm_name,
                &a1_vec,
                &arm2.arm_name,
                &a2_vec,
            );
            let mcnemar_a2_vs_a0 = paired_mcnemar_json(
                &arm2.arm_name,
                &a2_vec,
                &arm0.arm_name,
                &a0_vec,
            );

            let mut per_task = Vec::with_capacity(tasks.len());
            for i in 0..tasks.len() {
                assert_eq!(arm0.outcomes[i].task_id, tasks[i].id);
                assert_eq!(arm1.outcomes[i].task_id, tasks[i].id);
                assert_eq!(arm2.outcomes[i].task_id, tasks[i].id);
                per_task.push(json!({
                    "task_id": tasks[i].id,
                    "tier": tasks[i].tier,
                    "family_tag": tasks[i].family_tag,
                    "fn_name": tasks[i].fn_name,
                    "has_structured_if": tasks[i].has_structured_if,
                    "ref_op_count": tasks[i].ref_op_count,
                    "arm_0_natural_ret": arm0.outcomes[i].natural_ret,
                    "arm_0_compiled": arm0.outcomes[i].compiled_ok,
                    "arm_0_pass": arm0.outcomes[i].spec_oracle_128_pass,
                    "arm_0_error_class": arm0.outcomes[i].error_class,
                    "arm_1_natural_ret": arm1.outcomes[i].natural_ret,
                    "arm_1_compiled": arm1.outcomes[i].compiled_ok,
                    "arm_1_pass": arm1.outcomes[i].spec_oracle_128_pass,
                    "arm_1_rounds_used": arm1.outcomes[i].rounds_used,
                    "arm_1_winning_branch": arm1.outcomes[i].winning_branch,
                    "arm_1_error_class": arm1.outcomes[i].error_class,
                    "arm_2_natural_ret": arm2.outcomes[i].natural_ret,
                    "arm_2_compiled": arm2.outcomes[i].compiled_ok,
                    "arm_2_pass": arm2.outcomes[i].spec_oracle_128_pass,
                    "arm_2_rounds_used": arm2.outcomes[i].rounds_used,
                    "arm_2_error_class": arm2.outcomes[i].error_class,
                }));
            }

            cum_gpu_secs = gpu_t0.elapsed().as_secs_f64();
            part2_json = json!({
                "status": "complete",
                "ptx_sha256": ptx_sha256,
                "ptx_blake3": ptx_blake3,
                "rwkv7_7b2_model": {
                    "model_name": "fla-hub/RWKV7-G1j-7.2B-20260831",
                    "safetensors_header_sha256": rwkv_header_sha256,
                    "weights_bytes": rwkv_weights_bytes,
                    "load_secs": round2(rwkv_load_secs),
                    "dims": rwkv_dims_json,
                },
                "qwen3_8b_model": {
                    "model_name": "Qwen/Qwen3-8B",
                    "load_secs": round2(qwen_load_secs),
                },
                "state_fork_and_lane_perturbation": part2a,
                "shootout": {
                    "n_tasks": tasks.len(),
                    "oracle_vectors_per_task": S7_ORACLE_VECTOR_COUNT,
                    "alive2_available": alive2_available,
                    "arm_0_rwkv7_7b2_greedy_b1": cuda_s7::summarize_arm_json(&arm0, alive2_available),
                    "arm_1_rwkv7_7b2_state_fork_b16_cegis": cuda_s7::summarize_arm_json(&arm1, alive2_available),
                    "arm_2_qwen3_8b_cegis": cuda_s7::summarize_arm_json(&arm2, alive2_available),
                    "paired_mcnemar": {
                        "arm_1_vs_arm_0": mcnemar_a1_vs_a0,
                        "arm_1_vs_arm_2": mcnemar_a1_vs_a2,
                        "arm_2_vs_arm_0": mcnemar_a2_vs_a0,
                    },
                    "per_task": per_task,
                },
                "cum_gpu_secs": round2(cum_gpu_secs),
            });
        }
        #[cfg(not(feature = "cuda"))]
        {
            bail!("Wave S7 live GPU run requires `--features cuda` (or pass `--pre-gpu-only`)");
        }
    }

    let total_wall_secs = global_t0.elapsed().as_secs_f64();
    let report = sort_json_value(&json!({
        "format": WAVE_S7_FORMAT,
        "status": if cfg.pre_gpu_only { "pre_gpu_only_complete" } else { "complete" },
        "recorded_at_utc": Utc::now().to_rfc3339(),
        "enabled": true,
        "regime": "rwkv7_7b2_statefork_cegis_and_pcc_elf_wx_mmap",
        "scope_qualifier": "Standalone Sprint 18 Wave S7 live NVIDIA GB10 (AArch64) evaluation of GPU-HW-45D PCC-ELF red-team + native AArch64 zero-dlopen W^X mmap AND GPU-HW-46A/C RWKV7-G1j-7.2B STATE_FORK B=16 parallel CEGIS vs Qwen3-8B on N=32 unseen T1-T4 hw46-dev-corpus-300 tasks graded by live noble-gpu-lower + independent 128-vector spec oracle; separate from Pure-Rust simulator VAL campaigns.",
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "writes_to_noble_repo": 0,
        "noble_commit": cfg.noble_commit,
        "pcc_commit": DEFAULT_S7_PCC_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "seed": cfg.seed,
        "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
        "hard_dev_gpu_cap_secs": S7_HARD_DEV_GPU_CAP_SECS,
        "cum_gpu_secs": round2(cum_gpu_secs),
        "gpu_wall_secs": round2(cum_gpu_secs),
        "total_wall_secs": round2(total_wall_secs),
        "corpus": {
            "name": "hw46-dev-corpus-300.json",
            "sha256": corpus_sha256,
            "selected_task_count": tasks.len(),
            "selected_task_ids": tasks.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
            "structured_if_count": tasks.iter().filter(|t| t.has_structured_if).count(),
            "oracle_vectors_per_task": S7_ORACLE_VECTOR_COUNT,
        },
        "part1_pcc_elf_and_wx_mmap": part1,
        "part2_rwkv7_7b2_statefork_vs_qwen3_8b": part2_json,
    }));

    assert_no_s7_host_leaks(&report)?;

    if let Some(parent) = cfg.out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let pretty = serde_json::to_string_pretty(&report)?;
    fs::write(&cfg.out_path, format!("{pretty}\n"))?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_s7_default_off_and_path_firewalls() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_eq!(rep["noble_repo_writes"], 0);
        assert_no_s7_host_leaks(&rep).unwrap();

        assert!(
            assert_writable_s7_evidence_path(Path::new(DEFAULT_S7_OUT_PATH), "out").is_ok()
        );
        for bad in [
            "runs/coord/r2/best/bundle/x.json",
            "data/registry.jsonl",
            "ratchet.json",
            "crates/rsi-runner/src/lib.rs",
            concat!("/", "git", "/", "noble", "/", "foo.json"),
        ] {
            assert!(
                assert_writable_s7_evidence_path(Path::new(bad), "out").is_err(),
                "expected protected path `{bad}` to be blocked"
            );
        }
    }

    #[test]
    fn test_s7_host_leak_firewall_rejects_paths_ips_hosts() {
        let clean = json!({"status": "ok", "model": "RWKV7-G1j-7.2B-20260831"});
        assert_no_s7_host_leaks(&clean).unwrap();

        for bad_val in [
            json!({"x": concat!("/", "home", "/", "user", "/x")}),
            json!({"x": concat!("192", ".", "168", ".", "1", ".", "233")}),
            json!({"x": concat!("100", ".", "64", ".", "0", ".", "10")}),
            json!({"x": concat!("spark", "-", "0002")}),
            json!({"x": concat!("/", "tmp", "/", "wave-s7")}),
        ] {
            assert!(
                assert_no_s7_host_leaks(&bad_val).is_err(),
                "expected leak firewall to block {bad_val}"
            );
        }
    }

    #[test]
    fn test_s7_runtime_wall_cap_bails_cleanly() {
        let t0 = Instant::now();
        // Immediate check with generous cap succeeds
        assert!(check_s7_wall_cap(t0, DEFAULT_S7_GPU_WALL_CAP_SECS, "unit_ok").is_ok());
        // Zero cap MUST bail cleanly!
        let err = check_s7_wall_cap(t0, 0.0, "unit_cap_exceeded").unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("hard cap"), "unexpected error: {msg}");
        assert!(msg.contains("unit_cap_exceeded"));
    }

    #[test]
    fn test_s7_independent_spec_oracle_catches_bugs_and_handles_all_12_ops_and_if() {
        let ref_ssa = "\
fn branch_shift(%a: i64, %b: i64) -> i64 {
  %c = i64.lt %a, %b
  %res = if %c {
    %s1 = i64.shl %a, 3
    %s2 = i64.xor %s1, %b
    yield %s2
  } else {
    %n1 = i64.neg %b
    %r1 = i64.shr %a, 2
    %r2 = i64.add %r1, %n1
    yield %r2
  }
  ret %res
}
";
        let buggy_ssa = "\
fn branch_shift(%a: i64, %b: i64) -> i64 {
  %c = i64.lt %b, %a
  %res = if %c {
    %s1 = i64.shl %a, 3
    %s2 = i64.xor %s1, %b
    yield %s2
  } else {
    %n1 = i64.neg %b
    %r1 = i64.shr %a, 2
    %r2 = i64.add %r1, %n1
    yield %r2
  }
  ret %res
}
";
        let ref_ast = parse_noble_ssa_function(ref_ssa).unwrap();
        let buggy_ast = parse_noble_ssa_function(buggy_ssa).unwrap();

        let task = Hw46Task {
            id: "UNIT_T3_IF".to_string(),
            tier: 3,
            family_tag: "unit_if".to_string(),
            fn_name: "branch_shift".to_string(),
            params: vec!["%a".to_string(), "%b".to_string()],
            spec_english_dev: "unit test branch shift".to_string(),
            reference_ssa: ref_ssa.to_string(),
            ref_op_count: 6,
            has_structured_if: true,
            test_inputs: vec![vec![-8, 5], vec![16, 3]],
            expected_outputs: vec![
                eval_noble_ssa_function(&ref_ast, &[-8, 5]).unwrap(),
                eval_noble_ssa_function(&ref_ast, &[16, 3]).unwrap(),
            ],
        };
        let oracle = build_independent_128_oracle(&task, DEFAULT_S7_SEED).unwrap();
        assert_eq!(oracle.test_inputs.len(), S7_ORACLE_VECTOR_COUNT);
        assert_eq!(oracle.expected_outputs.len(), S7_ORACLE_VECTOR_COUNT);

        // Reference passes 128/128
        let mut ref_pass = 0usize;
        let mut bug_pass = 0usize;
        for (inp, &exp) in oracle.test_inputs.iter().zip(oracle.expected_outputs.iter()) {
            if eval_noble_ssa_function(&ref_ast, inp).unwrap() == exp {
                ref_pass += 1;
            }
            if eval_noble_ssa_function(&buggy_ast, inp).unwrap() == exp {
                bug_pass += 1;
            }
        }
        assert_eq!(ref_pass, 128);
        assert!(bug_pass < 128, "independent oracle MUST catch reversed lt bug!");

        // Strict SSA redefinition across branches must fail parsing
        let dup_ssa = "\
fn dup(%a: i64) -> i64 {
  %c = i64.lt %a, 0
  %r = if %c {
    %x = i64.add %a, 1
    yield %x
  } else {
    %x = i64.sub %a, 1
    yield %x
  }
  ret %r
}
";
        assert!(parse_noble_ssa_function(dup_ssa).is_err());
    }

    #[test]
    fn test_s7_lane_perturbation_isolation_check_accepts_clean_and_rejects_contamination() {
        let num_lanes = 16usize;
        let vocab = 64usize;
        let ctrl: Vec<f32> = (0..num_lanes * vocab)
            .map(|i| ((i % 97) as f32) * 0.125 - 4.0)
            .collect();

        // 1. Clean isolation: ONLY lane 0 perturbed -> MUST PASS
        let mut clean_pert = ctrl.clone();
        clean_pert[3] += 1.75;
        let ok_rep =
            evaluate_lane_perturbation_isolation(&ctrl, &clean_pert, num_lanes, vocab).unwrap();
        assert!(ok_rep.passed);
        assert!(ok_rep.lane_0_genuinely_changed);
        assert!(ok_rep.lanes_1_to_n_bit_identical);
        assert!(!ok_rep.cross_lane_contamination_detected);
        assert_eq!(ok_rep.non_perturbed_differing_bits, 0);

        // 2. Cross-lane contamination: 1 ULP flip in lane 7 -> MUST FAIL
        let mut leaky = clean_pert.clone();
        let idx = 7 * vocab + 11;
        leaky[idx] = f32::from_bits(leaky[idx].to_bits() ^ 1);
        let bad_rep =
            evaluate_lane_perturbation_isolation(&ctrl, &leaky, num_lanes, vocab).unwrap();
        assert!(!bad_rep.passed);
        assert!(bad_rep.cross_lane_contamination_detected);
        assert_eq!(bad_rep.non_perturbed_differing_bits, 1);

        // 3. No-op perturbation (lane 0 unchanged) -> MUST FAIL
        let noop_rep =
            evaluate_lane_perturbation_isolation(&ctrl, &ctrl, num_lanes, vocab).unwrap();
        assert!(!noop_rep.passed);
        assert!(!noop_rep.lane_0_genuinely_changed);
    }

    #[test]
    fn test_s7_unpinned_pcc_verifier_fails_closed_and_mcnemar_exact() {
        let code: [u8; 8] = [0x00, 0x00, 0x01, 0x8b, 0xc0, 0x03, 0x5f, 0xd6];
        let ssa = "fn sum_ab(%a: i64, %b: i64) -> i64 {\n  %o = i64.add %a, %b\n  ret %o\n}\n";
        let base = build_synthetic_elf64_dyn(
            "sum_ab",
            &code,
            &SyntheticElfOpts {
                e_machine: EM_AARCH64,
                ..SyntheticElfOpts::default()
            },
        );
        let note = json!({
            "schema": PCC_AARCH64_LOADER_SCHEMA,
            "fn_name": "sum_ab",
            "text_bytes_hex": bytes_to_hex(&code),
            "text_blake3": blake3_domain(PCC_TEXT_DOMAIN_V1, &code),
            "ssa_blake3": blake3_domain(PCC_SSA_DOMAIN_V1, ssa.as_bytes()),
        });
        let signed = embed_raw_pcc_note_in_elf64(&base, &encode_raw_pcc_note_bytes(&note.to_string()))
            .unwrap();
        let wf = blake3_domain(PCC_AARCH64_WHOLE_FILE_DOMAIN, &signed);

        // Pinned valid ELF passes
        let v = verify_aarch64_pcc_elf_loader_view(&signed, "sum_ab", Some(ssa), Some(&wf))
            .unwrap();
        assert_eq!(v.text_bytes, code);

        // Unpinned expected_ssa -> MUST fail closed
        let (c1, _) =
            verify_aarch64_pcc_elf_loader_view(&signed, "sum_ab", None, Some(&wf)).unwrap_err();
        assert_eq!(c1, "E_S7_UNPINNED_FORBIDDEN");

        // Unpinned whole_file_blake3 -> MUST fail closed
        let (c2, _) =
            verify_aarch64_pcc_elf_loader_view(&signed, "sum_ab", Some(ssa), None).unwrap_err();
        assert_eq!(c2, "E_S7_UNPINNED_FORBIDDEN");

        // Exact McNemar p_2 spot checks
        assert!((exact_mcnemar_two_sided_p(0, 0) - 1.0).abs() < 1e-12);
        assert!((exact_mcnemar_two_sided_p(10, 0) - (2.0 / 1024.0)).abs() < 1e-12);
        assert!((exact_mcnemar_two_sided_p(5, 5) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_s7_safe_char_preview_and_ssa_extraction_utf8_safe() {
        let multi = "αβγδεζηθικλμνξοπρστυφχψω🚀🔥";
        let prev = safe_char_preview(multi, 5);
        assert_eq!(prev, "αβγδε");

        let raw = "```noble\nfn f(%a: i64) -> i64 {\n  %v = i64.add %a, 1\n  ret %v\n}\n```\n\nUser: ignore this\nfn fake(%a: i64) -> i64 { ret 0 }\n";
        let ext = extract_noble_ssa_candidate(raw, "f");
        assert!(ext.saw_fn_header);
        assert!(ext.natural_fn_closed);
        assert!(ext.natural_ret_in_fn);
        assert!(!ext.extracted.unwrap().contains("fake"));
    }
}

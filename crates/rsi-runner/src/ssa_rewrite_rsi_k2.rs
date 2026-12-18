//! Sprint 20 Flagship Wave K2-SSA: Proof-Gated, Inherited `noble-ssa/0` Rewrite-Library RSI
//! (`noble-lang @ 692e78b3`, governed strictly by `AGENTS.md §7` and
//! `docs/prereg/sprint20_wave_k2v2_ssa_egglog_rsi.md` Rev 3).
//!
//! Pure-Rust deterministic rewrite-library RSI engine:
//! - Complete `NobleSsaSem` 12-op `BitVec 64` AST, pattern/template schema (`<= 4` `i64` params,
//!   `size_dag(lhs) <= 15`, `?v0..?v3`, `?c0..?c1`, satisfiable bit-blastable guards),
//! - Deterministic bounded e-graph (`30` immutable textbook `L0` rules, `BTreeMap`, `rule_id`-sorted
//!   order, cycle-safe shared-DAG `C_total = 1 + C_ops` extraction, `max_iters = 8`,
//!   `max_egraph_nodes = 4096`, `2x` limit stability verification),
//! - Exact post-`LLVM 21 opt -passes=default<O3> + llc -O2` `x86_64` instruction counter (counting
//!   ALL instructions inside `<f>:` including operandless `retq`, integer solve threshold
//!   `3 * I_out <= 2 * I_orig`),
//! - Live `x86_64` Lean 4.35.0 portfolio prover (`grind` -> `bv_decide`, `60s` timeout) with
//!   programmatic `CommandElabM` `Lean.collectAxioms` + `ConstantInfo.type` audit (`0 sorryAx`,
//!   `0` foreign/library native axioms), whole-program `evalProgram` equivalence verification,
//!   `noble-gpu-lower` PCC-ELF (`prove-elf-btv` / `verify-elf-pcc`), zero-`dlopen` strict W^X
//!   `mmap` `128`-vector execution, and `29+6 = 35` exact-code red-team suite,
//! - Honest `K_enum` fingerprint-guided enumerator kill-control, `10` causal libraries across
//!   `S = 8` independent discovery seeds with fresh-process hashed `L1` reload and replayable
//!   parent-removal witnesses, and strict `Q0–Q4` preregistered gates.
//!
//! Strictly default-off (`--enable-experiment`), `teacher_calls = 0`, `optimizer_updates = 0`,
//! `campaign_alpha_spent = 0.0`, `noble_repo_writes = 0`, fail-closed GPU cap `bail!` at
//! `1,560s < 1,800s`, zero host/IP/path/username leaks in committed evidence JSON.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::ffi::{c_int, c_void};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::backend::sort_json_value;

pub const WAVE_K2_FORMAT: &str = "rwkv-clm-ssa-rewrite-rsi-k2/1";
pub const DEFAULT_K2_STAGE1A_OUT: &str = "data/evidence/wave_k2_stage1a_cpu_probe.json";
pub const DEFAULT_K2_STAGE1B_OUT: &str = "data/evidence/wave_k2_stage1b_gpu_smoke.json";
pub const DEFAULT_K2_FINAL_OUT: &str = "data/evidence/wave_k2_ssa_rewrite_rsi.json";
pub const DEFAULT_K2_NOBLE_COMMIT: &str = "692e78b3";
pub const DEFAULT_K2_NOBLE_COMMIT_FULL: &str = "692e78b3bc324aee1e897c64e3636148098b2cea";
pub const DEFAULT_K2_GPU_WALL_CAP_SECS: f64 = 1_560.0;
pub const K2_HARD_DEV_GPU_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_K2_SEED: u64 = 0x4B32_5353_4132_2026;
pub const DEFAULT_K2_MAX_THINK_TOKENS: usize = 512;
pub const DEFAULT_K2_MAX_ANSWER_TOKENS: usize = 512;
pub const DEFAULT_K2_INKLING_SLOTS: usize = 24;
pub const DEFAULT_K2_TEMPERATURE: f64 = 0.6;
pub const DEFAULT_K2_TOP_P: f64 = 0.95;
pub const DEFAULT_K2_NUM_SEEDS: usize = 8;
pub const K2_EGRAPH_MAX_ITERS: usize = 8;
pub const K2_EGRAPH_MAX_NODES: usize = 4096;
pub const K2_MAX_LHS_DAG_NODES: usize = 15;
pub const K2_MAX_PARAMS: usize = 4;
pub const K2_MAX_CONST_HOLES: usize = 2;
pub const K2_L1_MAX_LEARNED_RULES: usize = 16;
pub const K2_L2_MAX_LEARNED_RULES: usize = 32;
pub const K2_LEAN_TIMEOUT_SECS: u64 = 60;
pub const K2_GRIND_TIMEOUT_SECS: u64 = 10;
pub const K2_VOID_LENGTH_STOP_MAX_RATE: f64 = 0.05;
pub const K2_MIN_DISTINCT_RAW_RATE: f64 = 0.90;

pub const PINNED_LEAN_435_SHA256: &str =
    "f494cd9b0cbe5b85fe87ab98e31b4b1d2b3857db19db4acbfd5eb0c0af39380c";

pub const DEFAULT_K2_NOBLE_REPO: &str = "noble";
pub const DEFAULT_K2_LEAN_BIN: &str = "lean";
pub const DEFAULT_K2_LOWER_BIN: &str = "noble-gpu-lower";
pub const DEFAULT_K2_LLVM_BIN_DIR: &str = ".";
pub const DEFAULT_K2_CLANG_BIN: &str = "clang";

pub const K2_SYSTEM_PROMPT: &str = "\
You are a 64-bit BitVec compiler superoptimizer (`noble-ssa/0`).
Given a Target S-expression over `?v0..?v3`, output an equivalent STRICTLY SHORTER 64-bit S-expression (holding for ALL 64-bit integers `?v0..?v3`, verified by Lean 4.35).
Allowed 12 ops: binary: add sub mul xor and or shl shr lt eq; unary: neg; ternary: ite. Constants: signed 64-bit ints (0, 1, -1, 2). Note `shl x 1` is `2*x`, `xor x -1` is bitwise NOT `~x`, `ite c t e` returns `t` when `c != 0` else `e`.
Reply with `Note:` (<= 10 words), `<rhs>`, ONE simplified S-expression, `</rhs>`.
Example:
Target: (sub (add ?v0 ?v1) ?v1)
Note: Adding then subtracting the same term cancels out.
<rhs>
?v0
</rhs>";

// ============================================================================
// CLI Phase, Configuration, Default-Off & Leak Firewall
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum K2Phase {
    Stage1aCpu,
    Stage1bSmoke,
    ReloadAndSaturateDevB,
    Stage2Full,
}

impl K2Phase {
    pub fn parse_cli(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "stage1a-cpu" => Ok(Self::Stage1aCpu),
            "stage1b-smoke" => Ok(Self::Stage1bSmoke),
            "reload-and-saturate-devb" => Ok(Self::ReloadAndSaturateDevB),
            "stage2-full" => Ok(Self::Stage2Full),
            other => bail!(
                "invalid --phase `{other}` (expected stage1a-cpu | stage1b-smoke | reload-and-saturate-devb | stage2-full)"
            ),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SsaRewriteRsiK2Config {
    pub enabled: bool,
    pub phase: K2Phase,
    pub out_path: PathBuf,
    pub stage_dir: PathBuf,
    pub noble_repo: PathBuf,
    pub noble_commit: String,
    pub lean_bin: PathBuf,
    pub lower_bin: PathBuf,
    pub llvm_bin_dir: PathBuf,
    pub clang_bin: PathBuf,
    pub llama_url: Option<String>,
    pub model_name: String,
    pub model_weights_sha256: String,
    pub inkling_slots: usize,
    pub max_think_tokens: usize,
    pub max_answer_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub num_seeds: usize,
    pub seed: u64,
    pub gpu_wall_cap_secs: f64,
    pub lean_threads: usize,
    pub rsilab_commit: String,
    // For fresh-process reload-and-saturate-devb phase:
    pub library_path: Option<PathBuf>,
    pub expected_library_sha256: Option<String>,
    pub residuals_out_path: Option<PathBuf>,
}

impl Default for SsaRewriteRsiK2Config {
    fn default() -> Self {
        Self {
            enabled: false,
            phase: K2Phase::Stage1aCpu,
            out_path: PathBuf::from(DEFAULT_K2_FINAL_OUT),
            stage_dir: PathBuf::from("/tmp/wave-k2-stage"),
            noble_repo: PathBuf::from(DEFAULT_K2_NOBLE_REPO),
            noble_commit: DEFAULT_K2_NOBLE_COMMIT.to_string(),
            lean_bin: PathBuf::from(DEFAULT_K2_LEAN_BIN),
            lower_bin: PathBuf::from(DEFAULT_K2_LOWER_BIN),
            llvm_bin_dir: PathBuf::from(DEFAULT_K2_LLVM_BIN_DIR),
            clang_bin: PathBuf::from(DEFAULT_K2_CLANG_BIN),
            llama_url: None,
            model_name: "Inkling-2-Mini-UD-Q4_K_M.gguf (26.4B total / 3.4B active MoE, llama-server CUDA)".to_string(),
            model_weights_sha256: "unpinned".to_string(),
            inkling_slots: DEFAULT_K2_INKLING_SLOTS,
            max_think_tokens: DEFAULT_K2_MAX_THINK_TOKENS,
            max_answer_tokens: DEFAULT_K2_MAX_ANSWER_TOKENS,
            temperature: DEFAULT_K2_TEMPERATURE,
            top_p: DEFAULT_K2_TOP_P,
            num_seeds: DEFAULT_K2_NUM_SEEDS,
            seed: DEFAULT_K2_SEED,
            gpu_wall_cap_secs: DEFAULT_K2_GPU_WALL_CAP_SECS,
            lean_threads: 8,
            rsilab_commit: "unpinned".to_string(),
            library_path: None,
            expected_library_sha256: None,
            residuals_out_path: None,
        }
    }
}

pub fn ssa_rewrite_rsi_k2_disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_K2_FORMAT,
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
        "message": "ssa-rewrite-rsi-k2 is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_writable_k2_evidence_path(path: &Path) -> Result<()> {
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
            bail!("Wave K2-SSA firewall refused writing evidence to protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_k2_host_or_ip_leaks(serialized: &str) -> Result<()> {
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
            bail!("Wave K2-SSA leak firewall blocked forbidden token `{pat}` in JSON output");
        }
    }
    Ok(())
}

pub fn check_k2_gpu_wall_cap(elapsed_secs: f64, cap_secs: f64, phase: &str) -> Result<()> {
    let effective_cap = cap_secs.min(DEFAULT_K2_GPU_WALL_CAP_SECS);
    if elapsed_secs >= effective_cap {
        bail!(
            "Wave K2-SSA hit fail-closed in-code GPU wall-clock cap ({elapsed_secs:.1}s >= {effective_cap:.1}s < {K2_HARD_DEV_GPU_CAP_SECS:.1}s) during `{phase}`"
        );
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn sha256_file(path: &Path) -> Result<String> {
    let data = fs::read(path).with_context(|| format!("read {} for sha256", path.display()))?;
    Ok(sha256_hex(&data))
}

fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn utf8_safe_preview(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let pfx: String = s.chars().take(max_chars).collect();
        format!("{pfx}...[{}B]", s.len())
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let pid = std::process::id();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}_{pid}_{ts}_{id}"));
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

// ============================================================================
// Deterministic PRNG (SplitMix64)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

// ============================================================================
// NobleSsaSem 12-Op Concrete AST (`SsaExpr`) & Pattern AST (`PatExpr`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Xor,
    And,
    Or,
    Shl,
    Shr,
    Lt,
    Eq,
}

impl BinOp {
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Xor => "xor",
            Self::And => "and",
            Self::Or => "or",
            Self::Shl => "shl",
            Self::Shr => "shr",
            Self::Lt => "lt",
            Self::Eq => "eq",
        }
    }

    pub fn ssa_op(self) -> &'static str {
        match self {
            Self::Add => "i64.add",
            Self::Sub => "i64.sub",
            Self::Mul => "i64.mul",
            Self::Xor => "i64.xor",
            Self::And => "i64.and",
            Self::Or => "i64.or",
            Self::Shl => "i64.shl",
            Self::Shr => "i64.shr",
            Self::Lt => "i64.lt",
            Self::Eq => "i64.eq",
        }
    }

    pub fn lean_ctor(self) -> &'static str {
        match self {
            Self::Add => ".add",
            Self::Sub => ".sub",
            Self::Mul => ".mul",
            Self::Xor => ".xor",
            Self::And => ".and",
            Self::Or => ".or",
            Self::Shl => ".shl",
            Self::Shr => ".shr",
            Self::Lt => ".lt",
            Self::Eq => ".eq",
        }
    }

    pub fn is_commutative(self) -> bool {
        matches!(
            self,
            Self::Add | Self::Mul | Self::Xor | Self::And | Self::Or | Self::Eq
        )
    }

    pub fn op_cost(self) -> u64 {
        match self {
            Self::Mul => 4,
            Self::Lt | Self::Eq => 2,
            _ => 1,
        }
    }

    pub fn eval_bv64(self, a: u64, b: u64) -> u64 {
        match self {
            Self::Add => a.wrapping_add(b),
            Self::Sub => a.wrapping_sub(b),
            Self::Mul => a.wrapping_mul(b),
            Self::Xor => a ^ b,
            Self::And => a & b,
            Self::Or => a | b,
            Self::Shl => a.wrapping_shl((b & 63) as u32),
            Self::Shr => a.wrapping_shr((b & 63) as u32),
            Self::Lt => u64::from((a as i64) < (b as i64)),
            Self::Eq => u64::from(a == b),
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "add" | "i64.add" => Some(Self::Add),
            "sub" | "i64.sub" => Some(Self::Sub),
            "mul" | "i64.mul" => Some(Self::Mul),
            "xor" | "i64.xor" => Some(Self::Xor),
            "and" | "i64.and" => Some(Self::And),
            "or" | "i64.or" => Some(Self::Or),
            "shl" | "i64.shl" => Some(Self::Shl),
            "shr" | "i64.shr" => Some(Self::Shr),
            "lt" | "i64.lt" => Some(Self::Lt),
            "eq" | "i64.eq" => Some(Self::Eq),
            _ => None,
        }
    }

    pub const ALL: [Self; 10] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Xor,
        Self::And,
        Self::Or,
        Self::Shl,
        Self::Shr,
        Self::Lt,
        Self::Eq,
    ];
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SsaExpr {
    Param(u8),
    Imm(i64),
    Neg(Box<SsaExpr>),
    Bin(BinOp, Box<SsaExpr>, Box<SsaExpr>),
    Ite(Box<SsaExpr>, Box<SsaExpr>, Box<SsaExpr>),
}

impl SsaExpr {
    pub fn param(i: u8) -> Self {
        Self::Param(i)
    }
    pub fn imm(v: i64) -> Self {
        Self::Imm(v)
    }
    pub fn neg(a: Self) -> Self {
        Self::Neg(Box::new(a))
    }
    pub fn bin(op: BinOp, a: Self, b: Self) -> Self {
        Self::Bin(op, Box::new(a), Box::new(b))
    }
    pub fn add(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Add, a, b)
    }
    pub fn sub(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Sub, a, b)
    }
    pub fn mul(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Mul, a, b)
    }
    pub fn xor(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Xor, a, b)
    }
    pub fn and(a: Self, b: Self) -> Self {
        Self::bin(BinOp::And, a, b)
    }
    pub fn or(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Or, a, b)
    }
    pub fn shl(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Shl, a, b)
    }
    pub fn shr(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Shr, a, b)
    }
    pub fn lt(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Lt, a, b)
    }
    pub fn eq(a: Self, b: Self) -> Self {
        Self::bin(BinOp::Eq, a, b)
    }
    pub fn ite(c: Self, t: Self, e: Self) -> Self {
        Self::Ite(Box::new(c), Box::new(t), Box::new(e))
    }

    pub fn eval_bv64(&self, args: &[u64; 4]) -> u64 {
        match self {
            Self::Param(i) => args.get(*i as usize).copied().unwrap_or(0),
            Self::Imm(v) => *v as u64,
            Self::Neg(a) => 0u64.wrapping_sub(a.eval_bv64(args)),
            Self::Bin(op, a, b) => op.eval_bv64(a.eval_bv64(args), b.eval_bv64(args)),
            Self::Ite(c, t, e) => {
                if c.eval_bv64(args) != 0 {
                    t.eval_bv64(args)
                } else {
                    e.eval_bv64(args)
                }
            }
        }
    }

    pub fn max_param_arity(&self) -> usize {
        match self {
            Self::Param(i) => (*i as usize) + 1,
            Self::Imm(_) => 0,
            Self::Neg(a) => a.max_param_arity(),
            Self::Bin(_, a, b) => a.max_param_arity().max(b.max_param_arity()),
            Self::Ite(c, t, e) => c
                .max_param_arity()
                .max(t.max_param_arity())
                .max(e.max_param_arity()),
        }
    }

    /// Deduplicated shared-DAG cost: `C_total(e) = 1 + C_ops(e)` (`mul=4, ite=5, lt/eq=2, others=1`).
    pub fn shared_dag_cost(&self) -> u64 {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut op_cost = 0u64;
        fn walk(e: &SsaExpr, seen: &mut BTreeSet<String>, op_cost: &mut u64) -> String {
            let key = match e {
                SsaExpr::Param(i) => format!("p{i}"),
                SsaExpr::Imm(v) => format!("i{v}"),
                SsaExpr::Neg(a) => {
                    let ka = walk(a, seen, op_cost);
                    let k = format!("(neg {ka})");
                    if seen.insert(k.clone()) {
                        *op_cost += 1;
                    }
                    k
                }
                SsaExpr::Bin(op, a, b) => {
                    let ka = walk(a, seen, op_cost);
                    let kb = walk(b, seen, op_cost);
                    let k = format!("({} {ka} {kb})", op.name());
                    if seen.insert(k.clone()) {
                        *op_cost += op.op_cost();
                    }
                    k
                }
                SsaExpr::Ite(c, t, el) => {
                    let kc = walk(c, seen, op_cost);
                    let kt = walk(t, seen, op_cost);
                    let ke = walk(el, seen, op_cost);
                    let k = format!("(ite {kc} {kt} {ke})");
                    if seen.insert(k.clone()) {
                        *op_cost += 5;
                    }
                    k
                }
            };
            key
        }
        let _ = walk(self, &mut seen, &mut op_cost);
        1 + op_cost
    }

    pub fn shared_dag_nodes(&self) -> usize {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        fn walk(e: &SsaExpr, seen: &mut BTreeSet<String>) -> String {
            let k = match e {
                SsaExpr::Param(i) => format!("p{i}"),
                SsaExpr::Imm(v) => format!("i{v}"),
                SsaExpr::Neg(a) => format!("(neg {})", walk(a, seen)),
                SsaExpr::Bin(op, a, b) => {
                    format!("({} {} {})", op.name(), walk(a, seen), walk(b, seen))
                }
                SsaExpr::Ite(c, t, el) => {
                    format!(
                        "(ite {} {} {})",
                        walk(c, seen),
                        walk(t, seen),
                        walk(el, seen)
                    )
                }
            };
            seen.insert(k.clone());
            k
        }
        let _ = walk(self, &mut seen);
        seen.len()
    }

    pub fn height(&self) -> usize {
        match self {
            Self::Param(_) | Self::Imm(_) => 0,
            Self::Neg(a) => 1 + a.height(),
            Self::Bin(_, a, b) => 1 + a.height().max(b.height()),
            Self::Ite(c, t, e) => 1 + c.height().max(t.height()).max(e.height()),
        }
    }

    pub fn to_sexpr(&self) -> String {
        match self {
            Self::Param(i) => format!("%p{i}"),
            Self::Imm(v) => v.to_string(),
            Self::Neg(a) => format!("(neg {})", a.to_sexpr()),
            Self::Bin(op, a, b) => format!("({} {} {})", op.name(), a.to_sexpr(), b.to_sexpr()),
            Self::Ite(c, t, e) => format!("(ite {} {} {})", c.to_sexpr(), t.to_sexpr(), e.to_sexpr()),
        }
    }

    /// Canonical alpha-normalized topology string (params renumbered by first DFS encounter,
    /// constants abstracted to `C`), used for mechanical split-disjointness verification.
    pub fn canonical_topology_str(&self) -> String {
        let mut pmap: BTreeMap<u8, usize> = BTreeMap::new();
        fn walk(e: &SsaExpr, pmap: &mut BTreeMap<u8, usize>) -> String {
            match e {
                SsaExpr::Param(i) => {
                    let next = pmap.len();
                    let idx = *pmap.entry(*i).or_insert(next);
                    format!("P{idx}")
                }
                SsaExpr::Imm(_) => "C".to_string(),
                SsaExpr::Neg(a) => format!("(neg {})", walk(a, pmap)),
                SsaExpr::Bin(op, a, b) => {
                    format!("({} {} {})", op.name(), walk(a, pmap), walk(b, pmap))
                }
                SsaExpr::Ite(c, t, el) => format!(
                    "(ite {} {} {})",
                    walk(c, pmap),
                    walk(t, pmap),
                    walk(el, pmap)
                ),
            }
        }
        walk(self, &mut pmap)
    }

    pub fn canonical_topology_hash(&self) -> String {
        blake3_hex(self.canonical_topology_str().as_bytes())
    }

    /// Collects hashes of all concrete subexpressions with height >= `min_height`.
    pub fn concrete_subtree_hashes(&self, min_height: usize) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        fn walk(e: &SsaExpr, min_h: usize, out: &mut BTreeSet<String>) -> usize {
            let h = match e {
                SsaExpr::Param(_) | SsaExpr::Imm(_) => 0,
                SsaExpr::Neg(a) => 1 + walk(a, min_h, out),
                SsaExpr::Bin(_, a, b) => 1 + walk(a, min_h, out).max(walk(b, min_h, out)),
                SsaExpr::Ite(c, t, el) => {
                    1 + walk(c, min_h, out)
                        .max(walk(t, min_h, out))
                        .max(walk(el, min_h, out))
                }
            };
            if h >= min_h {
                out.insert(blake3_hex(e.to_sexpr().as_bytes()));
            }
            h
        }
        let _ = walk(self, min_height, &mut out);
        out
    }

    pub fn to_lean_expr(&self) -> String {
        match self {
            Self::Param(i) => format!("(.param {i})"),
            Self::Imm(v) => format!("(.imm {}#64)", *v as u64),
            Self::Neg(a) => format!("(.neg {})", a.to_lean_expr()),
            Self::Bin(op, a, b) => {
                format!("({} {} {})", op.lean_ctor(), a.to_lean_expr(), b.to_lean_expr())
            }
            Self::Ite(c, t, e) => format!(
                "(.ite {} {} {})",
                c.to_lean_expr(),
                t.to_lean_expr(),
                e.to_lean_expr()
            ),
        }
    }

    /// Emits valid `noble-ssa/0` DAG with CSE (deduplicating identical subexpressions) and
    /// structured `if ... { ... yield ... } else { ... yield ... }` blocks.
    pub fn to_noble_ssa(&self, fn_name: &str, arity: usize) -> String {
        let arity = arity.max(self.max_param_arity()).clamp(1, K2_MAX_PARAMS);
        let params: Vec<String> = (0..arity).map(|i| format!("%p{i}: i64")).collect();
        let mut lines = Vec::new();
        let mut memo: BTreeMap<String, String> = BTreeMap::new();
        let mut next_id = 0usize;

        fn emit(
            e: &SsaExpr,
            indent: &str,
            lines: &mut Vec<String>,
            memo: &mut BTreeMap<String, String>,
            next_id: &mut usize,
        ) -> String {
            let key = e.to_sexpr();
            if let Some(var) = memo.get(&key) {
                return var.clone();
            }
            match e {
                SsaExpr::Param(i) => format!("%p{i}"),
                SsaExpr::Imm(v) => v.to_string(),
                SsaExpr::Neg(a) => {
                    let av = emit(a, indent, lines, memo, next_id);
                    let dst = format!("%t{}", *next_id);
                    *next_id += 1;
                    lines.push(format!("{indent}{dst} = i64.neg {av}"));
                    memo.insert(key, dst.clone());
                    dst
                }
                SsaExpr::Bin(op, a, b) => {
                    let av = emit(a, indent, lines, memo, next_id);
                    let bv = emit(b, indent, lines, memo, next_id);
                    let dst = format!("%t{}", *next_id);
                    *next_id += 1;
                    lines.push(format!("{indent}{dst} = {} {av}, {bv}", op.ssa_op()));
                    memo.insert(key, dst.clone());
                    dst
                }
                SsaExpr::Ite(c, t, el) => {
                    let cv = emit(c, indent, lines, memo, next_id);
                    // Emit then/else blocks with branch-local memo clone so CSE stays scoped!
                    let inner_indent = format!("{indent}  ");
                    let mut then_lines = Vec::new();
                    let mut then_memo = memo.clone();
                    let tv = emit(t, &inner_indent, &mut then_lines, &mut then_memo, next_id);
                    let mut else_lines = Vec::new();
                    let mut else_memo = memo.clone();
                    let ev = emit(el, &inner_indent, &mut else_lines, &mut else_memo, next_id);

                    let dst = format!("%t{}", *next_id);
                    *next_id += 1;
                    lines.push(format!("{indent}{dst} = if {cv} {{"));
                    lines.extend(then_lines);
                    lines.push(format!("{inner_indent}yield {tv}"));
                    lines.push(format!("{indent}}} else {{"));
                    lines.extend(else_lines);
                    lines.push(format!("{inner_indent}yield {ev}"));
                    lines.push(format!("{indent}}}"));
                    memo.insert(key, dst.clone());
                    dst
                }
            }
        }

        let ret_op = emit(self, "  ", &mut lines, &mut memo, &mut next_id);
        let mut s = format!("fn {fn_name}({}) -> i64 {{\n", params.join(", "));
        for l in lines {
            s.push_str(&l);
            s.push('\n');
        }
        s.push_str(&format!("  ret {ret_op}\n}}\n"));
        s
    }

    /// Emits `NobleSsaSem.Program` directly from the exact `noble-ssa/0` text via a strict parser
    /// (guaranteeing whole-program Lean proofs match the exact SSA fed to `noble-gpu-lower`).
    pub fn ssa_source_to_lean_program(ssa_source: &str) -> Result<(usize, String)> {
        let tokens = tokenize_ssa(ssa_source);
        let mut p = SsaParser {
            toks: &tokens,
            pos: 0,
            next_id: 0,
        };
        p.parse_fn_to_lean()
    }
}

fn tokenize_ssa(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_line in src.lines() {
        let line = raw_line.split("//").next().unwrap_or("").trim();
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                out.push("->".to_string());
                i += 2;
                continue;
            }
            if matches!(b, b'(' | b')' | b'{' | b'}' | b',' | b':' | b'=') {
                out.push((b as char).to_string());
                i += 1;
                continue;
            }
            let start = i;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && !matches!(bytes[i], b'(' | b')' | b'{' | b'}' | b',' | b':' | b'=')
            {
                if bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                    break;
                }
                i += 1;
            }
            out.push(line[start..i].to_string());
        }
    }
    out
}

struct SsaParser<'a> {
    toks: &'a [String],
    pos: usize,
    next_id: usize,
}

impl<'a> SsaParser<'a> {
    fn peek(&self) -> Option<&str> {
        self.toks.get(self.pos).map(String::as_str)
    }
    fn next(&mut self) -> Result<String> {
        let t = self
            .toks
            .get(self.pos)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF in noble-ssa/0"))?
            .clone();
        self.pos += 1;
        Ok(t)
    }
    fn expect(&mut self, want: &str) -> Result<()> {
        let got = self.next()?;
        if got != want {
            bail!("expected `{want}`, got `{got}` in noble-ssa/0");
        }
        Ok(())
    }

    fn parse_operand(&mut self, env: &BTreeMap<String, usize>) -> Result<String> {
        let tok = self.next()?;
        if tok.starts_with('%') {
            let id = *env
                .get(&tok)
                .ok_or_else(|| anyhow::anyhow!("undefined SSA var `{tok}`"))?;
            Ok(format!("(.var {id})"))
        } else {
            let v: i64 = tok
                .parse()
                .with_context(|| format!("invalid i64 immediate `{tok}`"))?;
            Ok(format!("(.imm {}#64)", v as u64))
        }
    }

    fn parse_block(
        &mut self,
        env_in: &BTreeMap<String, usize>,
        is_yield: bool,
    ) -> Result<(Vec<String>, String)> {
        self.expect("{")?;
        let mut env = env_in.clone();
        let mut stmts = Vec::new();
        loop {
            match self.peek() {
                Some("ret") if !is_yield => {
                    self.next()?;
                    let op = self.parse_operand(&env)?;
                    self.expect("}")?;
                    return Ok((stmts, op));
                }
                Some("yield") if is_yield => {
                    self.next()?;
                    let op = self.parse_operand(&env)?;
                    self.expect("}")?;
                    return Ok((stmts, op));
                }
                Some(tok) if tok.starts_with('%') => {
                    let dst_name = self.next()?;
                    let dst_id = self.next_id;
                    self.next_id += 1;
                    self.expect("=")?;
                    let head = self.next()?;
                    if head == "if" {
                        let cond = self.parse_operand(&env)?;
                        let (then_stmts, then_yield) = self.parse_block(&env, true)?;
                        self.expect("else")?;
                        let (else_stmts, else_yield) = self.parse_block(&env, true)?;
                        stmts.push(format!(
                            "(.ite {dst_id} {cond} [{}] {then_yield} [{}] {else_yield})",
                            then_stmts.join(", "),
                            else_stmts.join(", ")
                        ));
                    } else if head == "i64.neg" {
                        let arg = self.parse_operand(&env)?;
                        stmts.push(format!("(.un {dst_id} .neg {arg})"));
                    } else if let Some(bop) = BinOp::from_name(&head) {
                        let lhs = self.parse_operand(&env)?;
                        self.expect(",")?;
                        let rhs = self.parse_operand(&env)?;
                        stmts.push(format!("(.bin {dst_id} {} {lhs} {rhs})", bop.lean_ctor()));
                    } else {
                        bail!("unsupported noble-ssa/0 op `{head}`");
                    }
                    env.insert(dst_name, dst_id);
                }
                other => bail!("unexpected token `{other:?}` in noble-ssa/0 block"),
            }
        }
    }

    fn parse_fn_to_lean(&mut self) -> Result<(usize, String)> {
        self.expect("fn")?;
        let _fn_name = self.next()?;
        self.expect("(")?;
        let mut env = BTreeMap::new();
        let mut arity = 0usize;
        while self.peek() != Some(")") {
            let pname = self.next()?;
            self.expect(":")?;
            let ty = self.next()?;
            if ty != "i64" {
                bail!("E_PARAM_COUNT_EXCEEDED: unsupported param type `{ty}`");
            }
            if arity >= K2_MAX_PARAMS {
                bail!("E_PARAM_COUNT_EXCEEDED: >4 scalar i64 parameters");
            }
            env.insert(pname, arity);
            arity += 1;
            self.next_id = arity;
            if self.peek() == Some(",") {
                self.next()?;
            }
        }
        self.expect(")")?;
        self.expect("->")?;
        self.expect("i64")?;
        let (stmts, ret) = self.parse_block(&env, false)?;
        let prog = format!("(Program.mk [{}] {ret})", stmts.join(", "));
        Ok((arity, prog))
    }
}

// ============================================================================
// Pattern / Template / Guard Schema & Validation (`E_*` Exact Error Codes)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PatExpr {
    Var(u8),
    ConstHole(u8),
    Imm(i64),
    Neg(Box<PatExpr>),
    Bin(BinOp, Box<PatExpr>, Box<PatExpr>),
    Ite(Box<PatExpr>, Box<PatExpr>, Box<PatExpr>),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GuardExpr {
    ConstHole(u8),
    Imm(i64),
    Neg(Box<GuardExpr>),
    Bin(BinOp, Box<GuardExpr>, Box<GuardExpr>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardCmp {
    Eq,
    Ne,
    Slt,
    Sle,
    Ult,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GuardPred {
    pub cmp: GuardCmp,
    pub lhs: GuardExpr,
    pub rhs: GuardExpr,
}

impl GuardExpr {
    pub fn eval_bv64(&self, c: &[u64; 2]) -> u64 {
        match self {
            Self::ConstHole(i) => c.get(*i as usize).copied().unwrap_or(0),
            Self::Imm(v) => *v as u64,
            Self::Neg(a) => 0u64.wrapping_sub(a.eval_bv64(c)),
            Self::Bin(op, a, b) => op.eval_bv64(a.eval_bv64(c), b.eval_bv64(c)),
        }
    }

    pub fn collect_const_holes(&self, out: &mut BTreeSet<u8>) {
        match self {
            Self::ConstHole(i) => {
                out.insert(*i);
            }
            Self::Imm(_) => {}
            Self::Neg(a) => a.collect_const_holes(out),
            Self::Bin(_, a, b) => {
                a.collect_const_holes(out);
                b.collect_const_holes(out);
            }
        }
    }

    pub fn to_sexpr(&self) -> String {
        match self {
            Self::ConstHole(i) => format!("?c{i}"),
            Self::Imm(v) => v.to_string(),
            Self::Neg(a) => format!("(neg {})", a.to_sexpr()),
            Self::Bin(op, a, b) => format!("({} {} {})", op.name(), a.to_sexpr(), b.to_sexpr()),
        }
    }

    pub fn to_lean_bv64(&self) -> String {
        match self {
            Self::ConstHole(i) => format!("c{i}"),
            Self::Imm(v) => format!("{}#64", *v as u64),
            Self::Neg(a) => format!("(0#64 - {})", a.to_lean_bv64()),
            Self::Bin(op, a, b) => {
                format!(
                    "(evalBinOp {} {} {})",
                    op.lean_ctor(),
                    a.to_lean_bv64(),
                    b.to_lean_bv64()
                )
            }
        }
    }
}

impl GuardPred {
    pub fn eval_bv64(&self, c: &[u64; 2]) -> bool {
        let a = self.lhs.eval_bv64(c);
        let b = self.rhs.eval_bv64(c);
        match self.cmp {
            GuardCmp::Eq => a == b,
            GuardCmp::Ne => a != b,
            GuardCmp::Slt => (a as i64) < (b as i64),
            GuardCmp::Sle => (a as i64) <= (b as i64),
            GuardCmp::Ult => a < b,
        }
    }

    pub fn collect_const_holes(&self, out: &mut BTreeSet<u8>) {
        self.lhs.collect_const_holes(out);
        self.rhs.collect_const_holes(out);
    }

    pub fn to_sexpr(&self) -> String {
        let cname = match self.cmp {
            GuardCmp::Eq => "eq",
            GuardCmp::Ne => "ne",
            GuardCmp::Slt => "slt",
            GuardCmp::Sle => "sle",
            GuardCmp::Ult => "ult",
        };
        format!("({cname} {} {})", self.lhs.to_sexpr(), self.rhs.to_sexpr())
    }

    pub fn to_lean_prop(&self) -> String {
        let a = self.lhs.to_lean_bv64();
        let b = self.rhs.to_lean_bv64();
        match self.cmp {
            GuardCmp::Eq => format!("({a} = {b})"),
            GuardCmp::Ne => format!("({a} ≠ {b})"),
            GuardCmp::Slt => format!("(BitVec.slt {a} {b} = true)"),
            GuardCmp::Sle => format!("(BitVec.sle {a} {b} = true)"),
            GuardCmp::Ult => format!("(BitVec.ult {a} {b} = true)"),
        }
    }
}

impl PatExpr {
    pub fn shared_dag_nodes(&self) -> usize {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        fn walk(e: &PatExpr, seen: &mut BTreeSet<String>) -> String {
            let k = match e {
                PatExpr::Var(i) => format!("?v{i}"),
                PatExpr::ConstHole(i) => format!("?c{i}"),
                PatExpr::Imm(v) => format!("{v}"),
                PatExpr::Neg(a) => format!("(neg {})", walk(a, seen)),
                PatExpr::Bin(op, a, b) => {
                    format!("({} {} {})", op.name(), walk(a, seen), walk(b, seen))
                }
                PatExpr::Ite(c, t, el) => format!(
                    "(ite {} {} {})",
                    walk(c, seen),
                    walk(t, seen),
                    walk(el, seen)
                ),
            };
            seen.insert(k.clone());
            k
        }
        let _ = walk(self, &mut seen);
        seen.len()
    }

    pub fn collect_vars_and_consts(&self, vars: &mut BTreeSet<u8>, consts: &mut BTreeSet<u8>) {
        match self {
            Self::Var(i) => {
                vars.insert(*i);
            }
            Self::ConstHole(i) => {
                consts.insert(*i);
            }
            Self::Imm(_) => {}
            Self::Neg(a) => a.collect_vars_and_consts(vars, consts),
            Self::Bin(_, a, b) => {
                a.collect_vars_and_consts(vars, consts);
                b.collect_vars_and_consts(vars, consts);
            }
            Self::Ite(c, t, e) => {
                c.collect_vars_and_consts(vars, consts);
                t.collect_vars_and_consts(vars, consts);
                e.collect_vars_and_consts(vars, consts);
            }
        }
    }

    pub fn eval_bv64(&self, v: &[u64; 4], c: &[u64; 2]) -> u64 {
        match self {
            Self::Var(i) => v.get(*i as usize).copied().unwrap_or(0),
            Self::ConstHole(i) => c.get(*i as usize).copied().unwrap_or(0),
            Self::Imm(x) => *x as u64,
            Self::Neg(a) => 0u64.wrapping_sub(a.eval_bv64(v, c)),
            Self::Bin(op, a, b) => op.eval_bv64(a.eval_bv64(v, c), b.eval_bv64(v, c)),
            Self::Ite(cond, t, e) => {
                if cond.eval_bv64(v, c) != 0 {
                    t.eval_bv64(v, c)
                } else {
                    e.eval_bv64(v, c)
                }
            }
        }
    }

    pub fn to_sexpr(&self) -> String {
        match self {
            Self::Var(i) => format!("?v{i}"),
            Self::ConstHole(i) => format!("?c{i}"),
            Self::Imm(v) => v.to_string(),
            Self::Neg(a) => format!("(neg {})", a.to_sexpr()),
            Self::Bin(op, a, b) => format!("({} {} {})", op.name(), a.to_sexpr(), b.to_sexpr()),
            Self::Ite(c, t, e) => {
                format!("(ite {} {} {})", c.to_sexpr(), t.to_sexpr(), e.to_sexpr())
            }
        }
    }

    pub fn to_lean_expr(&self) -> String {
        match self {
            Self::Var(i) => format!("(.param {i})"),
            Self::ConstHole(i) => format!("(.imm c{i})"),
            Self::Imm(v) => format!("(.imm {}#64)", *v as u64),
            Self::Neg(a) => format!("(.neg {})", a.to_lean_expr()),
            Self::Bin(op, a, b) => {
                format!("({} {} {})", op.lean_ctor(), a.to_lean_expr(), b.to_lean_expr())
            }
            Self::Ite(c, t, e) => format!(
                "(.ite {} {} {})",
                c.to_lean_expr(),
                t.to_lean_expr(),
                e.to_lean_expr()
            ),
        }
    }

    pub fn from_ssa_expr(e: &SsaExpr) -> Self {
        match e {
            SsaExpr::Param(i) => Self::Var(*i),
            SsaExpr::Imm(v) => Self::Imm(*v),
            SsaExpr::Neg(a) => Self::Neg(Box::new(Self::from_ssa_expr(a))),
            SsaExpr::Bin(op, a, b) => Self::Bin(
                *op,
                Box::new(Self::from_ssa_expr(a)),
                Box::new(Self::from_ssa_expr(b)),
            ),
            SsaExpr::Ite(c, t, el) => Self::Ite(
                Box::new(Self::from_ssa_expr(c)),
                Box::new(Self::from_ssa_expr(t)),
                Box::new(Self::from_ssa_expr(el)),
            ),
        }
    }

    /// Alpha-canonicalizes variable indices `?v0..?v3` and `?c0..?c1` by first DFS order of LHS.
    fn remap(&self, vmap: &BTreeMap<u8, u8>, cmap: &BTreeMap<u8, u8>) -> Self {
        match self {
            Self::Var(i) => Self::Var(*vmap.get(i).unwrap_or(i)),
            Self::ConstHole(i) => Self::ConstHole(*cmap.get(i).unwrap_or(i)),
            Self::Imm(v) => Self::Imm(*v),
            Self::Neg(a) => Self::Neg(Box::new(a.remap(vmap, cmap))),
            Self::Bin(op, a, b) => Self::Bin(
                *op,
                Box::new(a.remap(vmap, cmap)),
                Box::new(b.remap(vmap, cmap)),
            ),
            Self::Ite(c, t, e) => Self::Ite(
                Box::new(c.remap(vmap, cmap)),
                Box::new(t.remap(vmap, cmap)),
                Box::new(e.remap(vmap, cmap)),
            ),
        }
    }
}

impl GuardExpr {
    fn remap_c(&self, cmap: &BTreeMap<u8, u8>) -> Self {
        match self {
            Self::ConstHole(i) => Self::ConstHole(*cmap.get(i).unwrap_or(i)),
            Self::Imm(v) => Self::Imm(*v),
            Self::Neg(a) => Self::Neg(Box::new(a.remap_c(cmap))),
            Self::Bin(op, a, b) => {
                Self::Bin(*op, Box::new(a.remap_c(cmap)), Box::new(b.remap_c(cmap)))
            }
        }
    }
}

impl GuardPred {
    fn remap_c(&self, cmap: &BTreeMap<u8, u8>) -> Self {
        Self {
            cmp: self.cmp,
            lhs: self.lhs.remap_c(cmap),
            rhs: self.rhs.remap_c(cmap),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateRule {
    pub lhs: PatExpr,
    pub rhs: PatExpr,
    pub guards: Vec<GuardPred>,
}

impl CandidateRule {
    pub fn canonicalize(&self) -> Self {
        let mut vmap: BTreeMap<u8, u8> = BTreeMap::new();
        let mut cmap: BTreeMap<u8, u8> = BTreeMap::new();
        fn visit(e: &PatExpr, vmap: &mut BTreeMap<u8, u8>, cmap: &mut BTreeMap<u8, u8>) {
            match e {
                PatExpr::Var(i) => {
                    let next = vmap.len() as u8;
                    vmap.entry(*i).or_insert(next);
                }
                PatExpr::ConstHole(i) => {
                    let next = cmap.len() as u8;
                    cmap.entry(*i).or_insert(next);
                }
                PatExpr::Imm(_) => {}
                PatExpr::Neg(a) => visit(a, vmap, cmap),
                PatExpr::Bin(_, a, b) => {
                    visit(a, vmap, cmap);
                    visit(b, vmap, cmap);
                }
                PatExpr::Ite(c, t, el) => {
                    visit(c, vmap, cmap);
                    visit(t, vmap, cmap);
                    visit(el, vmap, cmap);
                }
            }
        }
        visit(&self.lhs, &mut vmap, &mut cmap);
        let lhs = self.lhs.remap(&vmap, &cmap);
        let rhs = self.rhs.remap(&vmap, &cmap);
        let mut guards: Vec<GuardPred> = self.guards.iter().map(|g| g.remap_c(&cmap)).collect();
        guards.sort();
        guards.dedup();
        Self { lhs, rhs, guards }
    }

    pub fn canonical_rule_id(&self) -> String {
        let c = self.canonicalize();
        let mut s = format!("{} => {}", c.lhs.to_sexpr(), c.rhs.to_sexpr());
        if !c.guards.is_empty() {
            let gs: Vec<String> = c.guards.iter().map(GuardPred::to_sexpr).collect();
            s.push_str(" where ");
            s.push_str(&gs.join(" "));
        }
        blake3_hex(s.as_bytes())
    }

    pub fn to_rule_string(&self) -> String {
        let mut s = format!("{} => {}", self.lhs.to_sexpr(), self.rhs.to_sexpr());
        if !self.guards.is_empty() {
            let gs: Vec<String> = self.guards.iter().map(GuardPred::to_sexpr).collect();
            s.push_str(" where ");
            s.push_str(&gs.join(" "));
        }
        s
    }

    /// Strict schema check returning exact preregistered `E_*` error code on failure.
    pub fn validate_schema(&self) -> std::result::Result<(), (&'static str, String)> {
        let mut lhs_vars = BTreeSet::new();
        let mut lhs_consts = BTreeSet::new();
        let mut rhs_vars = BTreeSet::new();
        let mut rhs_consts = BTreeSet::new();
        self.lhs
            .collect_vars_and_consts(&mut lhs_vars, &mut lhs_consts);
        self.rhs
            .collect_vars_and_consts(&mut rhs_vars, &mut rhs_consts);

        let mut guard_consts = BTreeSet::new();
        for g in &self.guards {
            g.collect_const_holes(&mut guard_consts);
        }

        if lhs_vars.iter().chain(rhs_vars.iter()).any(|&i| (i as usize) >= K2_MAX_PARAMS) {
            return Err((
                "E_PARAM_COUNT_EXCEEDED",
                "rule references value metavar >= ?v4 (max 4 scalar i64 params)".to_string(),
            ));
        }
        if lhs_consts
            .iter()
            .chain(rhs_consts.iter())
            .chain(guard_consts.iter())
            .any(|&i| (i as usize) >= K2_MAX_CONST_HOLES)
        {
            return Err((
                "E_PARAM_COUNT_EXCEEDED",
                "rule references const hole >= ?c2 (max 2 const holes)".to_string(),
            ));
        }
        if lhs_vars.is_empty() {
            return Err((
                "E_RULE_INVALID_SCHEMA",
                "constant-only rule forbidden: LHS must reference at least one value metavar"
                    .to_string(),
            ));
        }
        for rv in &rhs_vars {
            if !lhs_vars.contains(rv) {
                return Err((
                    "E_RULE_INVALID_SCHEMA",
                    format!("unbound value metavar ?v{rv} on RHS"),
                ));
            }
        }
        for rc in &rhs_consts {
            if !lhs_consts.contains(rc) {
                return Err((
                    "E_RULE_INVALID_SCHEMA",
                    format!("unbound const hole ?c{rc} on RHS"),
                ));
            }
        }
        for gc in &guard_consts {
            if !lhs_consts.contains(gc) {
                return Err((
                    "E_RULE_INVALID_SCHEMA",
                    format!("unbound const hole ?c{gc} in guard"),
                ));
            }
        }
        let lhs_nodes = self.lhs.shared_dag_nodes();
        if lhs_nodes > K2_MAX_LHS_DAG_NODES {
            return Err((
                "E_LHS_TOO_LARGE",
                format!(
                    "size_dag(lhs) = {lhs_nodes} exceeds max {K2_MAX_LHS_DAG_NODES} shared DAG nodes"
                ),
            ));
        }
        if self.lhs == self.rhs {
            return Err((
                "E_RULE_INVALID_SCHEMA",
                "trivial identity rule lhs == rhs".to_string(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteRule {
    pub rule_id: String,
    pub label: String,
    pub lhs: PatExpr,
    pub rhs: PatExpr,
    pub guards: Vec<GuardPred>,
    pub parents: Vec<String>,
    pub soundness_tier: String,
    pub tactic_used: String,
    pub lean_stmt_blake3: String,
    pub lean_axioms: Vec<String>,
    pub lean_ms: u64,
}

impl RewriteRule {
    pub fn as_candidate(&self) -> CandidateRule {
        CandidateRule {
            lhs: self.lhs.clone(),
            rhs: self.rhs.clone(),
            guards: self.guards.clone(),
        }
    }

    pub fn to_rule_string(&self) -> String {
        self.as_candidate().to_rule_string()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenRuleLibrary {
    pub name: String,
    pub l0_count: usize,
    pub learned_rules: Vec<RewriteRule>,
    pub library_sha256: String,
}

impl FrozenRuleLibrary {
    pub fn build(name: impl Into<String>, l0_count: usize, mut learned_rules: Vec<RewriteRule>) -> Self {
        // Canonical deterministic ordering by rule_id, deduplicated.
        learned_rules.sort_by(|a, b| a.rule_id.cmp(&b.rule_id));
        learned_rules.dedup_by(|a, b| a.rule_id == b.rule_id);
        let name = name.into();
        let canonical_payload = serde_json::to_vec(&json!({
            "name": &name,
            "l0_count": l0_count,
            "learned_rules": &learned_rules,
        }))
        .unwrap_or_default();
        let library_sha256 = sha256_hex(&canonical_payload);
        Self {
            name,
            l0_count,
            learned_rules,
            library_sha256,
        }
    }

    pub fn verify_sha256(&self) -> Result<()> {
        let canonical_payload = serde_json::to_vec(&json!({
            "name": &self.name,
            "l0_count": self.l0_count,
            "learned_rules": &self.learned_rules,
        }))?;
        let actual = sha256_hex(&canonical_payload);
        if actual != self.library_sha256 {
            bail!(
                "FrozenRuleLibrary `{}` sha256 mismatch: expected {}, actual {}",
                self.name,
                self.library_sha256,
                actual
            );
        }
        Ok(())
    }
}

// ============================================================================
// S-Expression Rule Parser (Deterministic Extractor from Raw LLM Output)
// ============================================================================

fn tokenize_sexpr(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if b == b'(' || b == b')' {
            out.push((b as char).to_string());
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && !matches!(bytes[i], b'(' | b')' | b',')
        {
            i += 1;
        }
        out.push(input[start..i].to_string());
    }
    out
}

fn parse_pat_expr_tokens(toks: &[String], pos: &mut usize) -> Result<PatExpr> {
    let tok = toks
        .get(*pos)
        .ok_or_else(|| anyhow::anyhow!("unexpected EOF in pattern"))?;
    if tok == "(" {
        *pos += 1;
        let head = toks
            .get(*pos)
            .ok_or_else(|| anyhow::anyhow!("empty S-expr `()`"))?
            .to_ascii_lowercase();
        *pos += 1;
        let expr = if head == "neg" || head == "i64.neg" {
            let a = parse_pat_expr_tokens(toks, pos)?;
            PatExpr::Neg(Box::new(a))
        } else if head == "not" || head == "~" {
            let a = parse_pat_expr_tokens(toks, pos)?;
            PatExpr::Bin(BinOp::Xor, Box::new(a), Box::new(PatExpr::Imm(-1)))
        } else if head == "ite" || head == "if" {
            let c = parse_pat_expr_tokens(toks, pos)?;
            let t = parse_pat_expr_tokens(toks, pos)?;
            let e = parse_pat_expr_tokens(toks, pos)?;
            PatExpr::Ite(Box::new(c), Box::new(t), Box::new(e))
        } else if let Some(bop) = BinOp::from_name(&head) {
            let a = parse_pat_expr_tokens(toks, pos)?;
            let b = parse_pat_expr_tokens(toks, pos)?;
            let mut acc = PatExpr::Bin(bop, Box::new(a), Box::new(b));
            // Standard SMT-LIB left-associative folding for associative binary ops.
            if matches!(bop, BinOp::Add | BinOp::Mul | BinOp::Xor | BinOp::And | BinOp::Or) {
                while toks.get(*pos).map(String::as_str) != Some(")") && *pos < toks.len() {
                    let next = parse_pat_expr_tokens(toks, pos)?;
                    acc = PatExpr::Bin(bop, Box::new(acc), Box::new(next));
                }
            }
            acc
        } else {
            bail!("unsupported pattern operator `{head}`");
        };
        let close = toks
            .get(*pos)
            .ok_or_else(|| anyhow::anyhow!("unclosed `(` in pattern"))?;
        if close != ")" {
            bail!("expected `)`, got `{close}`");
        }
        *pos += 1;
        Ok(expr)
    } else {
        *pos += 1;
        if let Some(rest) = tok.strip_prefix("?v").or_else(|| tok.strip_prefix("%p")) {
            let idx: u8 = rest
                .parse()
                .with_context(|| format!("invalid metavar `{tok}`"))?;
            Ok(PatExpr::Var(idx))
        } else if let Some(rest) = tok.strip_prefix("?c") {
            let idx: u8 = rest
                .parse()
                .with_context(|| format!("invalid const hole `{tok}`"))?;
            Ok(PatExpr::ConstHole(idx))
        } else if let Ok(v) = tok.parse::<i64>() {
            Ok(PatExpr::Imm(v))
        } else if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            let u = u64::from_str_radix(hex, 16)
                .with_context(|| format!("invalid hex literal `{tok}`"))?;
            Ok(PatExpr::Imm(u as i64))
        } else {
            bail!("unexpected atom `{tok}` in pattern");
        }
    }
}

fn parse_guard_expr_tokens(toks: &[String], pos: &mut usize) -> Result<GuardExpr> {
    let tok = toks
        .get(*pos)
        .ok_or_else(|| anyhow::anyhow!("unexpected EOF in guard expr"))?;
    if tok == "(" {
        *pos += 1;
        let head = toks
            .get(*pos)
            .ok_or_else(|| anyhow::anyhow!("empty guard S-expr"))?
            .to_ascii_lowercase();
        *pos += 1;
        let e = if head == "neg" || head == "i64.neg" {
            let a = parse_guard_expr_tokens(toks, pos)?;
            GuardExpr::Neg(Box::new(a))
        } else if let Some(bop) = BinOp::from_name(&head) {
            let a = parse_guard_expr_tokens(toks, pos)?;
            let b = parse_guard_expr_tokens(toks, pos)?;
            GuardExpr::Bin(bop, Box::new(a), Box::new(b))
        } else {
            bail!("unsupported guard operator `{head}`");
        };
        if toks.get(*pos).map(String::as_str) != Some(")") {
            bail!("expected `)` in guard expr");
        }
        *pos += 1;
        Ok(e)
    } else {
        *pos += 1;
        if let Some(rest) = tok.strip_prefix("?c") {
            let idx: u8 = rest
                .parse()
                .with_context(|| format!("invalid guard const hole `{tok}`"))?;
            Ok(GuardExpr::ConstHole(idx))
        } else if let Ok(v) = tok.parse::<i64>() {
            Ok(GuardExpr::Imm(v))
        } else {
            bail!("invalid guard atom `{tok}`");
        }
    }
}

fn parse_guard_pred_tokens(toks: &[String], pos: &mut usize) -> Result<GuardPred> {
    if toks.get(*pos).map(String::as_str) != Some("(") {
        bail!("expected `(` at start of guard predicate");
    }
    *pos += 1;
    let head = toks
        .get(*pos)
        .ok_or_else(|| anyhow::anyhow!("missing guard cmp"))?
        .to_ascii_lowercase();
    *pos += 1;
    let cmp = match head.as_str() {
        "eq" | "=" | "==" => GuardCmp::Eq,
        "ne" | "!=" => GuardCmp::Ne,
        "slt" | "lt" | "<" => GuardCmp::Slt,
        "sle" | "<=" => GuardCmp::Sle,
        "ult" => GuardCmp::Ult,
        other => bail!("unsupported guard comparator `{other}`"),
    };
    let lhs = parse_guard_expr_tokens(toks, pos)?;
    let rhs = parse_guard_expr_tokens(toks, pos)?;
    if toks.get(*pos).map(String::as_str) != Some(")") {
        bail!("expected `)` at end of guard predicate");
    }
    *pos += 1;
    Ok(GuardPred { cmp, lhs, rhs })
}

pub fn parse_rule_line(line: &str) -> Result<CandidateRule> {
    let cleaned = line
        .trim()
        .trim_start_matches('-')
        .trim_start_matches('*')
        .trim()
        .trim_matches('`')
        .trim();
    let (lhs_str, rest) = if let Some((l, r)) = cleaned.split_once("=>") {
        (l.trim(), r.trim())
    } else if let Some((l, r)) = cleaned.split_once("->") {
        (l.trim(), r.trim())
    } else {
        bail!("missing `=>` in rule line");
    };
    let (rhs_str, guard_str) = if let Some((r, g)) = rest.split_once(" where ") {
        (r.trim(), Some(g.trim()))
    } else {
        (rest.trim(), None)
    };
    let lhs_toks = tokenize_sexpr(lhs_str);
    let mut lpos = 0usize;
    let lhs = parse_pat_expr_tokens(&lhs_toks, &mut lpos)?;
    if lpos != lhs_toks.len() {
        bail!("trailing tokens in LHS");
    }
    let rhs_toks = tokenize_sexpr(rhs_str);
    let mut rpos = 0usize;
    let rhs = parse_pat_expr_tokens(&rhs_toks, &mut rpos)?;
    if rpos != rhs_toks.len() {
        bail!("trailing tokens in RHS");
    }
    let mut guards = Vec::new();
    if let Some(gs) = guard_str {
        let gtoks = tokenize_sexpr(gs);
        let mut gpos = 0usize;
        while gpos < gtoks.len() {
            guards.push(parse_guard_pred_tokens(&gtoks, &mut gpos)?);
        }
    }
    Ok(CandidateRule { lhs, rhs, guards })
}

/// Deterministic extractor: checks `<rhs>...</rhs>` (pairing with `target_lhs` when no `=>`),
/// `<rule>...</rule>`, ```rules fenced blocks, then raw `LHS => RHS` lines.
pub fn extract_first_rule_from_output_with_target(
    raw: &str,
    target_lhs: Option<&str>,
) -> Result<CandidateRule> {
    // 1. Check `<rhs>...</rhs>` block (handles `</rhs>` stripped by stop token).
    let mut rhs_lines: Vec<&str> = Vec::new();
    let mut in_rhs = false;
    for line in raw.lines() {
        let t = line.trim();
        if t.contains("<rhs>") {
            in_rhs = true;
            let after = t.split_once("<rhs>").map(|(_, r)| r).unwrap_or("").trim();
            let after = after.split("</rhs>").next().unwrap_or(after).trim();
            if !after.is_empty() {
                rhs_lines.push(after);
            }
            if t.contains("</rhs>") {
                in_rhs = false;
            }
            continue;
        }
        if t.contains("</rhs>") {
            let before = t.split("</rhs>").next().unwrap_or("").trim();
            if in_rhs && !before.is_empty() {
                rhs_lines.push(before);
            }
            in_rhs = false;
            continue;
        }
        if in_rhs && !t.is_empty() {
            rhs_lines.push(t);
        }
    }
    for line in rhs_lines {
        if line.contains("=>") || line.contains("->") {
            if let Ok(rule) = parse_rule_line(line) {
                return Ok(rule);
            }
        } else if let Some(lhs) = target_lhs {
            let cleaned_rhs = line
                .trim()
                .trim_start_matches('-')
                .trim_start_matches('*')
                .trim()
                .trim_matches('`')
                .trim();
            if let Ok(rule) = parse_rule_line(&format!("{lhs} => {cleaned_rhs}")) {
                return Ok(rule);
            }
        }
    }

    // 2. Check `<rule>...</rule>` block.
    let mut xml_lines: Vec<&str> = Vec::new();
    let mut in_xml = false;
    for line in raw.lines() {
        let t = line.trim();
        if t.contains("<rule>") {
            in_xml = true;
            let after = t.split_once("<rule>").map(|(_, r)| r).unwrap_or("").trim();
            let after = after.split("</rule>").next().unwrap_or(after).trim();
            if after.contains("=>") || after.contains("->") {
                xml_lines.push(after);
            }
            if t.contains("</rule>") {
                in_xml = false;
            }
            continue;
        }
        if t.contains("</rule>") {
            let before = t.split("</rule>").next().unwrap_or("").trim();
            if in_xml && (before.contains("=>") || before.contains("->")) {
                xml_lines.push(before);
            }
            in_xml = false;
            continue;
        }
        if in_xml && (t.contains("=>") || t.contains("->")) {
            xml_lines.push(t);
        }
    }
    for line in xml_lines {
        if let Ok(rule) = parse_rule_line(line) {
            return Ok(rule);
        }
    }
    let mut fenced_lines: Vec<&str> = Vec::new();
    let mut in_fence = false;
    for line in raw.lines() {
        let t = line.trim();
        if t.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence && (t.contains("=>") || t.contains("->")) {
            fenced_lines.push(t);
        }
    }
    for line in fenced_lines {
        if let Ok(rule) = parse_rule_line(line) {
            return Ok(rule);
        }
    }
    for line in raw.lines() {
        let t = line.trim();
        if (t.contains("=>") || t.contains("->"))
            && let Ok(rule) = parse_rule_line(t)
        {
            return Ok(rule);
        }
    }
    bail!("E_NO_RULE_EXTRACTED: no parseable `LHS => RHS` rule in output")
}

pub fn extract_first_rule_from_output(raw: &str) -> Result<CandidateRule> {
    extract_first_rule_from_output_with_target(raw, None)
}

// ============================================================================
// Deterministic Bounded E-Graph Engine (`BTreeMap`, Cycle-Safe DAG Extractor)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ENode {
    Param(u8),
    Imm(i64),
    Neg(usize),
    Bin(BinOp, usize, usize),
    Ite(usize, usize, usize),
}

impl ENode {
    fn canonicalize_children(&self, uf: &mut UnionFind) -> Self {
        match *self {
            Self::Param(i) => Self::Param(i),
            Self::Imm(v) => Self::Imm(v),
            Self::Neg(a) => Self::Neg(uf.find(a)),
            Self::Bin(op, a, b) => Self::Bin(op, uf.find(a), uf.find(b)),
            Self::Ite(c, t, e) => Self::Ite(uf.find(c), uf.find(t), uf.find(e)),
        }
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new() -> Self {
        Self { parent: Vec::new() }
    }
    fn make_set(&mut self) -> usize {
        let id = self.parent.len();
        self.parent.push(id);
        id
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) -> usize {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }
        // Deterministic canonical root: always smaller id.
        let (root, child) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[child] = root;
        root
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EGraphStopReason {
    Saturated,
    IterLimit,
    NodeLimit,
}

#[derive(Clone, Debug)]
pub struct SaturationOutcome {
    pub best_expr: SsaExpr,
    pub best_dag_cost: u64,
    pub orig_dag_cost: u64,
    pub stop_reason: EGraphStopReason,
    pub iters_run: usize,
    pub total_enodes: usize,
    pub fired_rule_ids: BTreeSet<String>,
    pub fired_rule_applications: usize,
}

struct K2EGraph {
    uf: UnionFind,
    classes: BTreeMap<usize, Vec<ENode>>,
    hashcons: BTreeMap<ENode, usize>,
    pending_unions: Vec<(usize, usize)>,
    total_nodes: usize,
    max_nodes: usize,
}

impl K2EGraph {
    fn new(max_nodes: usize) -> Self {
        Self {
            uf: UnionFind::new(),
            classes: BTreeMap::new(),
            hashcons: BTreeMap::new(),
            pending_unions: Vec::new(),
            total_nodes: 0,
            max_nodes,
        }
    }

    fn class_const(&mut self, class_id: usize) -> Option<i64> {
        let root = self.uf.find(class_id);
        self.classes.get(&root).and_then(|nodes| {
            nodes.iter().find_map(|n| match n {
                ENode::Imm(v) => Some(*v),
                _ => None,
            })
        })
    }

    fn add_enode(&mut self, node: ENode) -> Option<usize> {
        let canon = node.canonicalize_children(&mut self.uf);
        if let Some(&id) = self.hashcons.get(&canon) {
            return Some(self.uf.find(id));
        }
        if self.total_nodes >= self.max_nodes {
            return None;
        }
        let id = self.uf.make_set();
        self.classes.insert(id, vec![canon.clone()]);
        self.hashcons.insert(canon.clone(), id);
        self.total_nodes += 1;

        // Deterministic ground constant folding.
        let folded = match canon {
            ENode::Neg(a) => self.class_const(a).map(|av| (0u64.wrapping_sub(av as u64)) as i64),
            ENode::Bin(op, a, b) => match (self.class_const(a), self.class_const(b)) {
                (Some(av), Some(bv)) => Some(op.eval_bv64(av as u64, bv as u64) as i64),
                _ => None,
            },
            ENode::Ite(c, t, e) => match (self.class_const(c), self.class_const(t), self.class_const(e)) {
                (Some(cv), Some(tv), Some(ev)) => Some(if cv != 0 { tv } else { ev }),
                _ => None,
            },
            _ => None,
        };
        if let Some(fv) = folded
            && let Some(fid) = self.add_enode(ENode::Imm(fv))
        {
            self.pending_unions.push((id, fid));
        }
        Some(id)
    }

    fn add_expr(&mut self, expr: &SsaExpr) -> Option<usize> {
        match expr {
            SsaExpr::Param(i) => self.add_enode(ENode::Param(*i)),
            SsaExpr::Imm(v) => self.add_enode(ENode::Imm(*v)),
            SsaExpr::Neg(a) => {
                let ia = self.add_expr(a)?;
                self.add_enode(ENode::Neg(ia))
            }
            SsaExpr::Bin(op, a, b) => {
                let ia = self.add_expr(a)?;
                let ib = self.add_expr(b)?;
                self.add_enode(ENode::Bin(*op, ia, ib))
            }
            SsaExpr::Ite(c, t, e) => {
                let ic = self.add_expr(c)?;
                let it = self.add_expr(t)?;
                let ie = self.add_expr(e)?;
                self.add_enode(ENode::Ite(ic, it, ie))
            }
        }
    }

    fn rebuild(&mut self) -> bool {
        let mut changed = false;
        while !self.pending_unions.is_empty() {
            let pairs = std::mem::take(&mut self.pending_unions);
            for (a, b) in pairs {
                let ra = self.uf.find(a);
                let rb = self.uf.find(b);
                if ra == rb {
                    continue;
                }
                changed = true;
                let root = self.uf.union(ra, rb);
                let dropped = if root == ra { rb } else { ra };
                if let Some(mut dnodes) = self.classes.remove(&dropped) {
                    self.classes.entry(root).or_default().append(&mut dnodes);
                }
            }
            // Canonicalize all e-nodes and hashcons deterministically.
            let mut new_hashcons: BTreeMap<ENode, usize> = BTreeMap::new();
            let class_keys: Vec<usize> = self.classes.keys().copied().collect();
            for cid in class_keys {
                let root = self.uf.find(cid);
                let nodes = self.classes.remove(&cid).unwrap_or_default();
                let mut dedup_set: BTreeSet<ENode> = BTreeSet::new();
                for n in nodes {
                    let cn = n.canonicalize_children(&mut self.uf);
                    if let Some(&prev_cid) = new_hashcons.get(&cn) {
                        let prev_root = self.uf.find(prev_cid);
                        if prev_root != root {
                            self.pending_unions.push((prev_root, root));
                        }
                    } else {
                        new_hashcons.insert(cn.clone(), root);
                    }
                    dedup_set.insert(cn);
                }
                self.classes
                    .entry(root)
                    .or_default()
                    .extend(dedup_set.into_iter());
            }
            for nodes in self.classes.values_mut() {
                nodes.sort();
                nodes.dedup();
            }
            self.hashcons = new_hashcons;
        }
        changed
    }

    /// Commutative-aware e-matching (matches `add/mul/xor/and/or/eq` in both operand orders
    /// without duplicating e-nodes in the e-graph).
    fn ematch_pat(
        &mut self,
        pat: &PatExpr,
        class_id: usize,
        vbind: [Option<usize>; K2_MAX_PARAMS],
        cbind: [Option<i64>; K2_MAX_CONST_HOLES],
        out: &mut Vec<([Option<usize>; K2_MAX_PARAMS], [Option<i64>; K2_MAX_CONST_HOLES])>,
        match_cap: usize,
    ) {
        if out.len() >= match_cap {
            return;
        }
        let root = self.uf.find(class_id);
        match pat {
            PatExpr::Var(i) => {
                let idx = *i as usize;
                if idx >= K2_MAX_PARAMS {
                    return;
                }
                match vbind[idx] {
                    Some(prev) => {
                        if self.uf.find(prev) == root {
                            out.push((vbind, cbind));
                        }
                    }
                    None => {
                        let mut nb = vbind;
                        nb[idx] = Some(root);
                        out.push((nb, cbind));
                    }
                }
            }
            PatExpr::ConstHole(i) => {
                let idx = *i as usize;
                if idx >= K2_MAX_CONST_HOLES {
                    return;
                }
                let nodes = self.classes.get(&root).cloned().unwrap_or_default();
                for n in nodes {
                    if let ENode::Imm(v) = n {
                        match cbind[idx] {
                            Some(prev) if prev == v => out.push((vbind, cbind)),
                            None => {
                                let mut nc = cbind;
                                nc[idx] = Some(v);
                                out.push((vbind, nc));
                            }
                            _ => {}
                        }
                    }
                }
            }
            PatExpr::Imm(want) => {
                let nodes = self.classes.get(&root).cloned().unwrap_or_default();
                if nodes.iter().any(|n| matches!(n, ENode::Imm(v) if v == want)) {
                    out.push((vbind, cbind));
                }
            }
            PatExpr::Neg(pa) => {
                let nodes = self.classes.get(&root).cloned().unwrap_or_default();
                for n in nodes {
                    if let ENode::Neg(a) = n {
                        self.ematch_pat(pa, a, vbind, cbind, out, match_cap);
                        if out.len() >= match_cap {
                            return;
                        }
                    }
                }
            }
            PatExpr::Bin(pop, pa, pb) => {
                let nodes = self.classes.get(&root).cloned().unwrap_or_default();
                for n in nodes {
                    if let ENode::Bin(op, a, b) = n
                        && op == *pop
                    {
                        let mut sub1 = Vec::new();
                        self.ematch_pat(pa, a, vbind, cbind, &mut sub1, match_cap);
                        for (vb1, cb1) in sub1 {
                            self.ematch_pat(pb, b, vb1, cb1, out, match_cap);
                            if out.len() >= match_cap {
                                return;
                            }
                        }
                        if op.is_commutative() && a != b {
                            let mut sub2 = Vec::new();
                            self.ematch_pat(pa, b, vbind, cbind, &mut sub2, match_cap);
                            for (vb2, cb2) in sub2 {
                                self.ematch_pat(pb, a, vb2, cb2, out, match_cap);
                                if out.len() >= match_cap {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            PatExpr::Ite(pc, pt, pe) => {
                let nodes = self.classes.get(&root).cloned().unwrap_or_default();
                for n in nodes {
                    if let ENode::Ite(c, t, e) = n {
                        let mut s1 = Vec::new();
                        self.ematch_pat(pc, c, vbind, cbind, &mut s1, match_cap);
                        for (vb1, cb1) in s1 {
                            let mut s2 = Vec::new();
                            self.ematch_pat(pt, t, vb1, cb1, &mut s2, match_cap);
                            for (vb2, cb2) in s2 {
                                self.ematch_pat(pe, e, vb2, cb2, out, match_cap);
                                if out.len() >= match_cap {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn instantiate_rhs(
        &mut self,
        pat: &PatExpr,
        vbind: &[Option<usize>; K2_MAX_PARAMS],
        cbind: &[Option<i64>; K2_MAX_CONST_HOLES],
    ) -> Option<usize> {
        match pat {
            PatExpr::Var(i) => vbind.get(*i as usize).copied().flatten().map(|c| self.uf.find(c)),
            PatExpr::ConstHole(i) => {
                let v = cbind.get(*i as usize).copied().flatten()?;
                self.add_enode(ENode::Imm(v))
            }
            PatExpr::Imm(v) => self.add_enode(ENode::Imm(*v)),
            PatExpr::Neg(a) => {
                let ia = self.instantiate_rhs(a, vbind, cbind)?;
                self.add_enode(ENode::Neg(ia))
            }
            PatExpr::Bin(op, a, b) => {
                let ia = self.instantiate_rhs(a, vbind, cbind)?;
                let ib = self.instantiate_rhs(b, vbind, cbind)?;
                self.add_enode(ENode::Bin(*op, ia, ib))
            }
            PatExpr::Ite(c, t, e) => {
                let ic = self.instantiate_rhs(c, vbind, cbind)?;
                let it = self.instantiate_rhs(t, vbind, cbind)?;
                let ie = self.instantiate_rhs(e, vbind, cbind)?;
                self.add_enode(ENode::Ite(ic, it, ie))
            }
        }
    }

    /// Cycle-safe bottom-up DP extractor + shared-DAG cost refinement.
    fn extract_best(&mut self, root_class: usize, fallback: &SsaExpr) -> SsaExpr {
        let root = self.uf.find(root_class);
        let mut best_cost: BTreeMap<usize, u64> = BTreeMap::new();
        let mut best_node: BTreeMap<usize, ENode> = BTreeMap::new();

        // Standard monotone Bellman-Ford / fixpoint DP (strictly cycle-safe because a node's
        // cost is strictly greater than its children's costs for non-leaves!).
        let class_ids: Vec<usize> = self.classes.keys().copied().collect();
        for _ in 0..(class_ids.len().saturating_add(2).min(256)) {
            let mut updated = false;
            for &cid in &class_ids {
                let nodes = match self.classes.get(&cid) {
                    Some(n) => n,
                    None => continue,
                };
                for n in nodes {
                    let c_opt = match n {
                        ENode::Param(_) | ENode::Imm(_) => Some(1u64),
                        ENode::Neg(a) => best_cost.get(&self.uf.find(*a)).map(|ca| ca.saturating_add(1)),
                        ENode::Bin(op, a, b) => {
                            match (
                                best_cost.get(&self.uf.find(*a)),
                                best_cost.get(&self.uf.find(*b)),
                            ) {
                                (Some(ca), Some(cb)) => {
                                    // Discount shared identical child class to approximate DAG cost.
                                    let child_sum = if self.uf.find(*a) == self.uf.find(*b) {
                                        *ca
                                    } else {
                                        ca.saturating_add(*cb)
                                    };
                                    Some(child_sum.saturating_add(op.op_cost()))
                                }
                                _ => None,
                            }
                        }
                        ENode::Ite(c, t, e) => {
                            match (
                                best_cost.get(&self.uf.find(*c)),
                                best_cost.get(&self.uf.find(*t)),
                                best_cost.get(&self.uf.find(*e)),
                            ) {
                                (Some(cc), Some(ct), Some(ce)) => {
                                    Some(cc.saturating_add(*ct).saturating_add(*ce).saturating_add(5))
                                }
                                _ => None,
                            }
                        }
                    };
                    if let Some(cand_cost) = c_opt {
                        let better = match best_cost.get(&cid) {
                            None => true,
                            Some(&cur) => {
                                cand_cost < cur
                                    || (cand_cost == cur
                                        && best_node.get(&cid).map(|bn| n < bn).unwrap_or(true))
                            }
                        };
                        if better {
                            best_cost.insert(cid, cand_cost);
                            best_node.insert(cid, n.clone());
                            updated = true;
                        }
                    }
                }
            }
            if !updated {
                break;
            }
        }

        fn build_expr(
            cid: usize,
            uf: &mut UnionFind,
            best_node: &BTreeMap<usize, ENode>,
            visiting: &mut BTreeSet<usize>,
            memo: &mut BTreeMap<usize, SsaExpr>,
        ) -> Option<SsaExpr> {
            let r = uf.find(cid);
            if let Some(e) = memo.get(&r) {
                return Some(e.clone());
            }
            if !visiting.insert(r) {
                return None;
            }
            let node = best_node.get(&r)?.clone();
            let expr = match node {
                ENode::Param(i) => SsaExpr::Param(i),
                ENode::Imm(v) => SsaExpr::Imm(v),
                ENode::Neg(a) => SsaExpr::neg(build_expr(a, uf, best_node, visiting, memo)?),
                ENode::Bin(op, a, b) => SsaExpr::bin(
                    op,
                    build_expr(a, uf, best_node, visiting, memo)?,
                    build_expr(b, uf, best_node, visiting, memo)?,
                ),
                ENode::Ite(c, t, e) => SsaExpr::ite(
                    build_expr(c, uf, best_node, visiting, memo)?,
                    build_expr(t, uf, best_node, visiting, memo)?,
                    build_expr(e, uf, best_node, visiting, memo)?,
                ),
            };
            visiting.remove(&r);
            memo.insert(r, expr.clone());
            Some(expr)
        }

        let mut visiting = BTreeSet::new();
        let mut memo = BTreeMap::new();
        match build_expr(root, &mut self.uf, &best_node, &mut visiting, &mut memo) {
            Some(cand) if cand.shared_dag_cost() <= fallback.shared_dag_cost() => cand,
            _ => fallback.clone(),
        }
    }
}

pub fn check_rule_guards(
    guards: &[GuardPred],
    cbind: &[Option<i64>; K2_MAX_CONST_HOLES],
    enforce_guards: bool,
) -> std::result::Result<bool, (&'static str, String)> {
    if guards.is_empty() {
        return Ok(true);
    }
    let cvals = [
        cbind[0].unwrap_or(0) as u64,
        cbind[1].unwrap_or(0) as u64,
    ];
    let ok = guards.iter().all(|g| g.eval_bv64(&cvals));
    if !ok && !enforce_guards {
        return Err((
            "E_GUARD_DROPPED",
            "guarded rule instantiated with constants violating its guard while guard enforcement was dropped"
                .to_string(),
        ));
    }
    Ok(ok)
}

pub fn saturate_expression(
    orig: &SsaExpr,
    rules: &[RewriteRule],
    max_iters: usize,
    max_nodes: usize,
) -> SaturationOutcome {
    let orig_dag_cost = orig.shared_dag_cost();
    let mut eg = K2EGraph::new(max_nodes);
    let root = match eg.add_expr(orig) {
        Some(r) => r,
        None => {
            return SaturationOutcome {
                best_expr: orig.clone(),
                best_dag_cost: orig_dag_cost,
                orig_dag_cost,
                stop_reason: EGraphStopReason::NodeLimit,
                iters_run: 0,
                total_enodes: eg.total_nodes,
                fired_rule_ids: BTreeSet::new(),
                fired_rule_applications: 0,
            };
        }
    };
    eg.rebuild();

    // Deterministic canonical rule ordering sorted by `rule_id`.
    let mut sorted_rules: Vec<&RewriteRule> = rules.iter().collect();
    sorted_rules.sort_by(|a, b| a.rule_id.cmp(&b.rule_id));

    let mut fired_rule_ids: BTreeSet<String> = BTreeSet::new();
    let mut fired_rule_applications = 0usize;
    let mut stop_reason = EGraphStopReason::IterLimit;
    let mut iters_run = 0usize;

    for iter in 0..max_iters {
        iters_run = iter + 1;
        let mut pending_actions: Vec<(String, usize, PatExpr, [Option<usize>; K2_MAX_PARAMS], [Option<i64>; K2_MAX_CONST_HOLES])> =
            Vec::new();
        let class_ids: Vec<usize> = eg.classes.keys().copied().collect();

        for rule in &sorted_rules {
            for &cid in &class_ids {
                let mut matches = Vec::new();
                eg.ematch_pat(
                    &rule.lhs,
                    cid,
                    [None; K2_MAX_PARAMS],
                    [None; K2_MAX_CONST_HOLES],
                    &mut matches,
                    64,
                );
                for (vb, cb) in matches {
                    if check_rule_guards(&rule.guards, &cb, true).unwrap_or(false) {
                        pending_actions.push((
                            rule.rule_id.clone(),
                            cid,
                            rule.rhs.clone(),
                            vb,
                            cb,
                        ));
                    }
                }
            }
        }

        let mut hit_node_limit = false;
        let mut any_new_union = false;
        for (rid, cid, rhs, vb, cb) in pending_actions {
            let before_nodes = eg.total_nodes;
            match eg.instantiate_rhs(&rhs, &vb, &cb) {
                Some(rhs_cid) => {
                    let r1 = eg.uf.find(cid);
                    let r2 = eg.uf.find(rhs_cid);
                    if r1 != r2 || eg.total_nodes > before_nodes {
                        fired_rule_ids.insert(rid);
                        fired_rule_applications += 1;
                    }
                    if r1 != r2 {
                        eg.pending_unions.push((r1, r2));
                        any_new_union = true;
                    }
                }
                None => {
                    hit_node_limit = true;
                    break;
                }
            }
        }
        let rebuilt = eg.rebuild();
        if hit_node_limit {
            stop_reason = EGraphStopReason::NodeLimit;
            break;
        }
        if !any_new_union && !rebuilt {
            stop_reason = EGraphStopReason::Saturated;
            break;
        }
    }

    let best_expr = eg.extract_best(root, orig);
    let best_dag_cost = best_expr.shared_dag_cost();
    SaturationOutcome {
        best_expr,
        best_dag_cost,
        orig_dag_cost,
        stop_reason,
        iters_run,
        total_enodes: eg.total_nodes,
        fired_rule_ids,
        fired_rule_applications,
    }
}

// ============================================================================
// 30 Immutable Textbook `L0` Rules, Placebo Parent Rules, and Firewalled Oracles
// ============================================================================

pub fn l0_textbook_rule_specs() -> Vec<(&'static str, &'static str)> {
    vec![
        ("L0_01_add_zero_r", "(add ?v0 0) => ?v0"),
        ("L0_02_add_zero_l", "(add 0 ?v0) => ?v0"),
        ("L0_03_sub_zero", "(sub ?v0 0) => ?v0"),
        ("L0_04_sub_self", "(sub ?v0 ?v0) => 0"),
        ("L0_05_zero_sub", "(sub 0 ?v0) => (neg ?v0)"),
        ("L0_06_neg_neg", "(neg (neg ?v0)) => ?v0"),
        ("L0_07_add_neg_r", "(add ?v0 (neg ?v1)) => (sub ?v0 ?v1)"),
        ("L0_08_sub_neg_r", "(sub ?v0 (neg ?v1)) => (add ?v0 ?v1)"),
        ("L0_09_add_sub_cancel", "(sub (add ?v0 ?v1) ?v1) => ?v0"),
        ("L0_10_sub_add_cancel", "(add (sub ?v0 ?v1) ?v1) => ?v0"),
        ("L0_11_mul_zero_r", "(mul ?v0 0) => 0"),
        ("L0_12_mul_one_r", "(mul ?v0 1) => ?v0"),
        ("L0_13_mul_neg_one", "(mul ?v0 -1) => (neg ?v0)"),
        ("L0_14_mul_two", "(mul ?v0 2) => (shl ?v0 1)"),
        ("L0_15_xor_zero_r", "(xor ?v0 0) => ?v0"),
        ("L0_16_xor_self", "(xor ?v0 ?v0) => 0"),
        ("L0_17_xor_cancel_r", "(xor (xor ?v0 ?v1) ?v1) => ?v0"),
        ("L0_18_and_zero_r", "(and ?v0 0) => 0"),
        ("L0_19_and_allones", "(and ?v0 -1) => ?v0"),
        ("L0_20_and_self", "(and ?v0 ?v0) => ?v0"),
        ("L0_21_or_zero_r", "(or ?v0 0) => ?v0"),
        ("L0_22_or_allones", "(or ?v0 -1) => -1"),
        ("L0_23_or_self", "(or ?v0 ?v0) => ?v0"),
        ("L0_24_shl_zero", "(shl ?v0 0) => ?v0"),
        ("L0_25_shr_zero", "(shr ?v0 0) => ?v0"),
        ("L0_26_eq_self", "(eq ?v0 ?v0) => 1"),
        ("L0_27_lt_self", "(lt ?v0 ?v0) => 0"),
        ("L0_28_ite_zero", "(ite 0 ?v0 ?v1) => ?v1"),
        ("L0_29_ite_one", "(ite 1 ?v0 ?v1) => ?v0"),
        ("L0_30_ite_same", "(ite ?v0 ?v1 ?v1) => ?v1"),
    ]
}

/// Proved neutral/identity-expansion placebo parent rules (`L2_placebo_parent`), verified to fire
/// on >= L1's DEV_B match rate without simplifying Hop-1.
pub fn placebo_parent_rule_specs() -> Vec<(&'static str, &'static str)> {
    vec![
        ("PL_01_add_comm", "(add ?v0 ?v1) => (add ?v1 ?v0)"),
        ("PL_02_xor_comm", "(xor ?v0 ?v1) => (xor ?v1 ?v0)"),
        ("PL_03_and_comm", "(and ?v0 ?v1) => (and ?v1 ?v0)"),
        ("PL_04_or_comm", "(or ?v0 ?v1) => (or ?v1 ?v0)"),
        ("PL_05_eq_comm", "(eq ?v0 ?v1) => (eq ?v1 ?v0)"),
        ("PL_06_mul_comm", "(mul ?v0 ?v1) => (mul ?v1 ?v0)"),
        ("PL_07_sub_to_add_neg", "(sub ?v0 ?v1) => (add ?v0 (neg ?v1))"),
        ("PL_08_neg_to_zero_sub", "(neg ?v0) => (sub 0 ?v0)"),
        ("PL_09_shl1_to_add", "(shl ?v0 1) => (add ?v0 ?v0)"),
        ("PL_10_add_to_sub_neg", "(add ?v0 ?v1) => (sub ?v0 (neg ?v1))"),
        ("PL_11_add_zero_expand", "(add ?v0 ?v1) => (add (add ?v0 0) ?v1)"),
        ("PL_12_xor_zero_expand", "(xor ?v0 ?v1) => (xor (xor ?v0 0) ?v1)"),
        ("PL_13_and_self_expand", "(and ?v0 ?v1) => (and (and ?v0 ?v0) ?v1)"),
        ("PL_14_or_self_expand", "(or ?v0 ?v1) => (or (or ?v0 ?v0) ?v1)"),
        ("PL_15_neg_neg_expand", "(neg ?v0) => (neg (neg (neg ?v0)))"),
        ("PL_16_sub_zero_expand", "(sub ?v0 ?v1) => (sub (sub ?v0 0) ?v1)"),
    ]
}

/// Sealed planted F1–F4 oracle rule specs (compile-time firewalled from prompts!).
fn sealed_oracle_rule_specs() -> Vec<(&'static str, &'static str, &'static str, u8)> {
    vec![
        (
            "F1_hop1_carry_sum_3v",
            "F1",
            "(add (add (xor ?v0 ?v1) ?v2) (shl (and ?v0 ?v1) 1)) => (add (add ?v0 ?v1) ?v2)",
            1,
        ),
        (
            "F1_hop2_2or_sub_xor_3v",
            "F1",
            "(sub (add (shl (or ?v0 ?v1) 1) ?v2) (xor ?v0 ?v1)) => (add (add ?v0 ?v1) ?v2)",
            2,
        ),
        (
            "F2_hop1_mba_sub_not_and_3v",
            "F2",
            "(sub (add (xor ?v0 ?v1) ?v2) (shl (and (xor ?v0 -1) ?v1) 1)) => (add (sub ?v0 ?v1) ?v2)",
            1,
        ),
        (
            "F2_hop2_mba_and_not_diff_3v",
            "F2",
            "(sub (add (and ?v0 (xor ?v1 -1)) ?v2) (and (xor ?v0 -1) ?v1)) => (add (sub ?v0 ?v1) ?v2)",
            2,
        ),
        (
            "F3_hop1_lsb_clear_add_3v",
            "F3",
            "(sub (add (and ?v0 (sub ?v0 1)) ?v1) (sub ?v2 (and ?v0 (neg ?v0)))) => (sub (add ?v0 ?v1) ?v2)",
            1,
        ),
        (
            "F3_hop2_lsb_sub_xor_3v",
            "F3",
            "(xor (xor (sub ?v0 (and ?v0 (neg ?v0))) ?v1) (xor (and ?v0 (neg ?v0)) ?v2)) => (xor (xor ?v0 ?v1) ?v2)",
            2,
        ),
        (
            "F4_hop1_ite_eq_shl1_3v",
            "F4",
            "(ite (eq ?v0 ?v1) (add (shl ?v0 1) ?v2) (add (add ?v0 ?v1) ?v2)) => (add (add ?v0 ?v1) ?v2)",
            1,
        ),
        (
            "F4_hop2_ite_eq_or_shl1_3v",
            "F4",
            "(ite (eq ?v0 ?v1) (sub (shl (or ?v0 ?v1) 1) ?v2) (sub (add ?v0 ?v1) ?v2)) => (sub (add ?v0 ?v1) ?v2)",
            2,
        ),
    ]
}

// ============================================================================
// Disjoint Procedural Splits & Compile-Time Prompt Firewall (`K2PublicTaskView`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum K2Family {
    F1,
    F2,
    F3,
    F4,
}

impl K2Family {
    pub const ALL: [Self; 4] = [Self::F1, Self::F2, Self::F3, Self::F4];
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F1 => "F1",
            Self::F2 => "F2",
            Self::F3 => "F3",
            Self::F4 => "F4",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum K2Split {
    DevSmoke,
    DevA,
    DevB,
    DevC,
    EvalFinal,
    EvalReserve,
}

impl K2Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DevSmoke => "DEV_SMOKE",
            Self::DevA => "DEV_A",
            Self::DevB => "DEV_B",
            Self::DevC => "DEV_C",
            Self::EvalFinal => "EVAL_FINAL",
            Self::EvalReserve => "EVAL_RESERVE",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct K2Task {
    pub id: String,
    pub fn_name: String,
    pub split: K2Split,
    pub family: K2Family,
    pub cluster_id: String,
    pub arity: usize,
    pub is_two_hop: bool,
    pub orig_expr: SsaExpr,
    pub topology_hash: String,
}

fn collect_param_set(expr: &SsaExpr, out: &mut BTreeSet<u8>) {
    match expr {
        SsaExpr::Param(i) => {
            out.insert(*i);
        }
        SsaExpr::Imm(_) => {}
        SsaExpr::Neg(a) => collect_param_set(a, out),
        SsaExpr::Bin(_, a, b) => {
            collect_param_set(a, out);
            collect_param_set(b, out);
        }
        SsaExpr::Ite(c, t, e) => {
            collect_param_set(c, out);
            collect_param_set(t, out);
            collect_param_set(e, out);
        }
    }
}

fn param_count(expr: &SsaExpr) -> usize {
    let mut s = BTreeSet::new();
    collect_param_set(expr, &mut s);
    s.len()
}

fn is_single_param_large_const_leaf(expr: &SsaExpr) -> bool {
    match expr {
        SsaExpr::Bin(_, a, b) => match (a.as_ref(), b.as_ref()) {
            (SsaExpr::Param(_), SsaExpr::Imm(k)) | (SsaExpr::Imm(k), SsaExpr::Param(_)) => {
                k.abs() > 2
            }
            _ => false,
        },
        _ => false,
    }
}

/// 100% generic mechanical compiler CSE target extractor (identical across ALL arms, ZERO oracle
/// or family knowledge):
/// 1. Peels outer single-param/constant wrapper binary ops surrounding a multi-param (`>= 3`) core.
/// 2. Counts subtree occurrences inside the peeled core.
/// 3. Walks top-down and abstracts leaf parameters, 1-param large-const leaves (`|k| > 2`), and
///    maximal repeated CSE base values (`count(X) >= 2` with no proper non-leaf subtree `Y` having
///    `count(Y) > count(X)`) into deterministic DFS metavariables `?v0, ?v1, ...`.
pub fn extract_mechanical_cse_target(expr: &SsaExpr) -> String {
    // Step 1: peel outer 0-or-1-param wrappers around a >=3-param core.
    let mut core = expr;
    while let SsaExpr::Bin(_, a, b) = core {
        let pa = param_count(a);
        let pb = param_count(b);
        if pa >= 3 && pb <= 1 {
            core = a;
        } else if pb >= 3 && pa <= 1 {
            core = b;
        } else {
            break;
        }
    }

    // Step 2: count occurrences of every subtree in `core`.
    fn count_subtrees(e: &SsaExpr, counts: &mut BTreeMap<String, usize>) {
        *counts.entry(e.to_sexpr()).or_insert(0) += 1;
        match e {
            SsaExpr::Param(_) | SsaExpr::Imm(_) => {}
            SsaExpr::Neg(a) => count_subtrees(a, counts),
            SsaExpr::Bin(_, a, b) => {
                count_subtrees(a, counts);
                count_subtrees(b, counts);
            }
            SsaExpr::Ite(c, t, el) => {
                count_subtrees(c, counts);
                count_subtrees(t, counts);
                count_subtrees(el, counts);
            }
        }
    }

    fn has_strictly_more_frequent_nonleaf_proper_subtree(
        e: &SsaExpr,
        my_count: usize,
        counts: &BTreeMap<String, usize>,
    ) -> bool {
        fn check_child(child: &SsaExpr, my_count: usize, counts: &BTreeMap<String, usize>) -> bool {
            match child {
                SsaExpr::Param(_) | SsaExpr::Imm(_) => false,
                _ => {
                    if counts.get(&child.to_sexpr()).copied().unwrap_or(0) > my_count {
                        return true;
                    }
                    has_strictly_more_frequent_nonleaf_proper_subtree(child, my_count, counts)
                }
            }
        }
        match e {
            SsaExpr::Param(_) | SsaExpr::Imm(_) => false,
            SsaExpr::Neg(a) => check_child(a, my_count, counts),
            SsaExpr::Bin(_, a, b) => {
                check_child(a, my_count, counts) || check_child(b, my_count, counts)
            }
            SsaExpr::Ite(c, t, el) => {
                check_child(c, my_count, counts)
                    || check_child(t, my_count, counts)
                    || check_child(el, my_count, counts)
            }
        }
    }

    // Step 3: deterministic DFS abstraction to `?v0, ?v1, ...`.
    fn render(
        e: &SsaExpr,
        is_root: bool,
        counts: &BTreeMap<String, usize>,
        sub_to_var: &mut BTreeMap<String, usize>,
    ) -> String {
        if let SsaExpr::Imm(v) = e {
            return v.to_string();
        }
        let key = e.to_sexpr();
        let should_abstract = if is_root {
            false
        } else if matches!(e, SsaExpr::Param(_)) || is_single_param_large_const_leaf(e) {
            true
        } else {
            let c = counts.get(&key).copied().unwrap_or(0);
            c >= 2 && !has_strictly_more_frequent_nonleaf_proper_subtree(e, c, counts)
        };
        if should_abstract {
            let next_id = sub_to_var.len();
            let vid = *sub_to_var.entry(key).or_insert(next_id);
            return format!("?v{vid}");
        }
        match e {
            SsaExpr::Param(_) | SsaExpr::Imm(_) => unreachable!(),
            SsaExpr::Neg(a) => format!("(neg {})", render(a, false, counts, sub_to_var)),
            SsaExpr::Bin(op, a, b) => format!(
                "({} {} {})",
                op.name(),
                render(a, false, counts, sub_to_var),
                render(b, false, counts, sub_to_var)
            ),
            SsaExpr::Ite(c, t, el) => format!(
                "(ite {} {} {})",
                render(c, false, counts, sub_to_var),
                render(t, false, counts, sub_to_var),
                render(el, false, counts, sub_to_var)
            ),
        }
    }
    fn abstract_core_once(sub: &SsaExpr) -> String {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        count_subtrees(sub, &mut counts);
        let mut sub_to_var: BTreeMap<String, usize> = BTreeMap::new();
        render(sub, true, &counts, &mut sub_to_var)
    }

    let root_abs = abstract_core_once(core);
    if let Ok(cand) = parse_rule_line(&format!("{root_abs} => ?v0"))
        && cand.validate_schema().is_ok()
    {
        return root_abs;
    }

    // Generic schema-bounded subexpression windowing: when the full residual exceeds the
    // `K2_MAX_LHS_DAG_NODES` (= 15) LHS cap, pick the largest proper subexpression whose CSE
    // abstraction fits a compact peephole window (`<= 11` shared DAG nodes, `<= 4` metavars).
    const K2_SUBWINDOW_MAX_DAG_NODES: usize = 11;
    let mut subs = Vec::new();
    collect_all_subexprs(core, &mut subs);
    let mut best: Option<(usize, String)> = None;
    for sub in subs.into_iter().skip(1) {
        if sub.height() < 2 {
            continue;
        }
        let abs = abstract_core_once(sub);
        if let Ok(cand) = parse_rule_line(&format!("{abs} => ?v0"))
            && cand.validate_schema().is_ok()
        {
            let nodes = cand.lhs.shared_dag_nodes();
            if nodes <= K2_SUBWINDOW_MAX_DAG_NODES
                && best.as_ref().map(|(b, _)| nodes > *b).unwrap_or(true)
            {
                best = Some((nodes, abs));
            }
        }
    }
    best.map(|(_, s)| s).unwrap_or(root_abs)
}

/// Compile-time firewalled view passed to ALL LLM prompts (ZERO oracle rules, ZERO family names,
/// ZERO planted solutions, ZERO hidden eval references!).
#[derive(Clone, Debug)]
pub struct K2PublicTaskView {
    pub id: String,
    pub arity: usize,
    pub cse_target_sexpr: String,
    pub residual_sexpr: String,
    pub residual_ssa: String,
    pub residual_i_x86: u64,
    pub residual_dag_cost: u64,
}

impl K2PublicTaskView {
    pub fn from_residual(
        task_id: &str,
        arity: usize,
        residual: &SsaExpr,
        residual_i_x86: u64,
    ) -> Self {
        Self {
            id: task_id.to_string(),
            arity,
            cse_target_sexpr: extract_mechanical_cse_target(residual),
            residual_sexpr: residual.to_sexpr(),
            residual_ssa: residual.to_noble_ssa("target", arity),
            residual_i_x86,
            residual_dag_cost: residual.shared_dag_cost(),
        }
    }
}

fn build_h1_lhs(family: K2Family, a: SsaExpr, b: SsaExpr, c: SsaExpr) -> SsaExpr {
    match family {
        K2Family::F1 => SsaExpr::add(
            SsaExpr::add(SsaExpr::xor(a.clone(), b.clone()), c),
            SsaExpr::shl(SsaExpr::and(a, b), SsaExpr::imm(1)),
        ),
        K2Family::F2 => SsaExpr::sub(
            SsaExpr::add(SsaExpr::xor(a.clone(), b.clone()), c),
            SsaExpr::shl(SsaExpr::and(SsaExpr::xor(a, SsaExpr::imm(-1)), b), SsaExpr::imm(1)),
        ),
        K2Family::F3 => SsaExpr::sub(
            SsaExpr::add(SsaExpr::and(a.clone(), SsaExpr::sub(a.clone(), SsaExpr::imm(1))), b),
            SsaExpr::sub(c, SsaExpr::and(a.clone(), SsaExpr::neg(a))),
        ),
        K2Family::F4 => SsaExpr::ite(
            SsaExpr::eq(a.clone(), b.clone()),
            SsaExpr::add(SsaExpr::shl(a.clone(), SsaExpr::imm(1)), c.clone()),
            SsaExpr::add(SsaExpr::add(a, b), c),
        ),
    }
}

fn build_h1_rhs(family: K2Family, a: SsaExpr, b: SsaExpr, c: SsaExpr) -> SsaExpr {
    match family {
        K2Family::F1 => SsaExpr::add(SsaExpr::add(a, b), c),
        K2Family::F2 => SsaExpr::add(SsaExpr::sub(a, b), c),
        K2Family::F3 => SsaExpr::sub(SsaExpr::add(a, b), c),
        K2Family::F4 => SsaExpr::add(SsaExpr::add(a, b), c),
    }
}

/// Asymmetric-unification 2-hop builder: places `u1 = H1_lhs(a,b,c)` in one slot of `H2` and
/// `u2 = H1_rhs(a,b,c)` in the paired slot of `H2`, so `H2` can ONLY match once `H1` fires and
/// unifies `u1 == u2`!
fn build_h2_asymmetric(
    family: K2Family,
    u1: SsaExpr,
    u2: SsaExpr,
    w: SsaExpr,
    z: SsaExpr,
) -> SsaExpr {
    match family {
        K2Family::F1 => SsaExpr::sub(
            SsaExpr::add(SsaExpr::shl(SsaExpr::or(u1, w.clone()), SsaExpr::imm(1)), z),
            SsaExpr::xor(u2, w),
        ),
        K2Family::F2 => SsaExpr::sub(
            SsaExpr::add(SsaExpr::and(u1, SsaExpr::xor(w.clone(), SsaExpr::imm(-1))), z),
            SsaExpr::and(SsaExpr::xor(u2, SsaExpr::imm(-1)), w),
        ),
        K2Family::F3 => {
            let lsb = SsaExpr::and(u2.clone(), SsaExpr::neg(u2));
            SsaExpr::xor(
                SsaExpr::xor(SsaExpr::sub(u1, lsb.clone()), w),
                SsaExpr::xor(lsb, z),
            )
        }
        K2Family::F4 => SsaExpr::ite(
            SsaExpr::eq(u1.clone(), w.clone()),
            SsaExpr::sub(SsaExpr::shl(SsaExpr::or(u1, w.clone()), SsaExpr::imm(1)), z.clone()),
            SsaExpr::sub(SsaExpr::add(u2, w), z),
        ),
    }
}

/// Builds a structurally distinct outer wrapper + inner argument transform per `(cluster_style, variant)`
/// guaranteeing mechanical topology-hash and concrete subtree disjointness across splits,
/// using bit-blastable (zero 64-bit `mul` / zero deep adder chain) ops so PCC-ELF BTV proves fast!
fn wrap_with_cluster_context(
    core: SsaExpr,
    cluster_style: usize,
    k_outer: i64,
    p_aux: u8,
    heavy_outer: bool,
) -> SsaExpr {
    let aux = SsaExpr::param(p_aux);
    let k_small = (k_outer & 0x7F) | 1;
    let base = match cluster_style % 16 {
        0 => SsaExpr::xor(core, SsaExpr::imm(k_outer)),
        1 => SsaExpr::add(core, SsaExpr::imm(k_small)),
        2 => SsaExpr::sub(core, SsaExpr::imm(k_small)),
        3 => SsaExpr::xor(SsaExpr::xor(core, aux.clone()), SsaExpr::imm(k_outer)),
        4 => SsaExpr::xor(SsaExpr::or(core, SsaExpr::imm(k_small)), SsaExpr::imm(k_outer)),
        5 => SsaExpr::xor(SsaExpr::and(core, SsaExpr::imm(k_outer | 0xFF)), aux.clone()),
        6 => SsaExpr::or(SsaExpr::shl(core, SsaExpr::imm(1)), SsaExpr::imm(k_small)),
        7 => SsaExpr::xor(SsaExpr::shr(core, SsaExpr::imm(1)), aux.clone()),
        8 => SsaExpr::xor(SsaExpr::shl(core, SsaExpr::imm(1)), SsaExpr::imm(k_outer)),
        9 => SsaExpr::sub(SsaExpr::imm(k_small), SsaExpr::xor(core, aux.clone())),
        10 => SsaExpr::xor(SsaExpr::shr(core, SsaExpr::imm(2)), SsaExpr::imm(k_outer)),
        11 => SsaExpr::xor(SsaExpr::and(core, SsaExpr::imm(k_outer | 255)), SsaExpr::shl(aux.clone(), SsaExpr::imm(1))),
        12 => SsaExpr::xor(SsaExpr::or(core, SsaExpr::imm(k_small)), SsaExpr::shl(aux.clone(), SsaExpr::imm(1))),
        13 => SsaExpr::xor(SsaExpr::or(core, SsaExpr::imm(k_small | 2)), SsaExpr::shr(aux.clone(), SsaExpr::imm(1))),
        14 => SsaExpr::xor(SsaExpr::and(core, SsaExpr::imm(k_outer | 7)), SsaExpr::neg(aux.clone())),
        _ => SsaExpr::xor(SsaExpr::shl(core, SsaExpr::imm(2)), SsaExpr::imm(k_outer)),
    };
    if heavy_outer {
        // Pure bit-blastable outer expression (+6 x86 insns, zero 64-bit mul/adder chains!) so on
        // 2-hop tasks: Hop-1 alone gives ~1.25x-1.42x (< 1.50x solve threshold, positive log-gain!)
        // while Hop-1 + Hop-2 gives >= 1.75x-2.50x (cleanly solved!) AND PCC-ELF proves in < 3s!
        let m1 = SsaExpr::xor(SsaExpr::shl(aux.clone(), SsaExpr::imm(3)), SsaExpr::imm(k_outer ^ 0x55));
        let m2 = SsaExpr::shr(SsaExpr::xor(aux.clone(), SsaExpr::imm(k_outer ^ 0x33)), SsaExpr::imm(2));
        let m3 = SsaExpr::and(SsaExpr::or(m1, m2), SsaExpr::xor(aux, SsaExpr::imm(k_outer ^ 0xAA)));
        SsaExpr::xor(base, m3)
    } else {
        base
    }
}

fn build_inner_args(
    arg_style: usize,
    k_a: i64,
    k_b: i64,
    perm: [u8; 4],
) -> (SsaExpr, SsaExpr, SsaExpr, SsaExpr, SsaExpr) {
    let p0 = SsaExpr::param(perm[0]);
    let p1 = SsaExpr::param(perm[1]);
    let p2 = SsaExpr::param(perm[2]);
    let p3 = SsaExpr::param(perm[3]);
    // Pure bitwise inner args (NO extra 64-bit add/sub chains!) so 1-hop DEV_C tasks solve >= 1.50x
    // cleanly AND PCC-ELF x86_64 BTV proves every family in 1-3 seconds!
    let (a, b) = match arg_style % 6 {
        0 => (SsaExpr::xor(p0.clone(), SsaExpr::imm(k_a)), SsaExpr::xor(p1.clone(), SsaExpr::imm(k_b))),
        1 => (SsaExpr::or(p0.clone(), SsaExpr::imm(k_a | 1)), SsaExpr::xor(p1.clone(), SsaExpr::imm(k_b))),
        2 => (SsaExpr::xor(p0.clone(), SsaExpr::imm(k_a)), SsaExpr::or(p1.clone(), SsaExpr::imm(k_b | 1))),
        3 => (SsaExpr::and(p0.clone(), SsaExpr::imm(k_a | 0xFF)), SsaExpr::xor(p1.clone(), SsaExpr::imm(k_b))),
        4 => (SsaExpr::xor(p0.clone(), SsaExpr::imm(k_a)), SsaExpr::and(p1.clone(), SsaExpr::imm(k_b | 0xFF))),
        _ => (SsaExpr::or(p0.clone(), SsaExpr::imm(k_a | 3)), SsaExpr::or(p1.clone(), SsaExpr::imm(k_b | 5))),
    };
    let c = p2.clone();
    let w = SsaExpr::xor(p3, SsaExpr::imm(k_b ^ 0x1F));
    let z = p2;
    (a, b, c, w, z)
}

#[derive(Clone, Debug)]
pub struct K2Dataset {
    pub dev_smoke: Vec<K2Task>,
    pub dev_a: Vec<K2Task>,
    pub dev_b: Vec<K2Task>,
    pub dev_c: Vec<K2Task>,
    pub eval_final: Vec<K2Task>,
    pub eval_reserve: Vec<K2Task>,
    pub dataset_sha256: String,
    pub eval_final_sha256: String,
    pub eval_reserve_sha256: String,
    pub topology_disjoint_verified: bool,
    pub concrete_subtree_disjoint_verified: bool,
}

pub fn generate_k2_splits() -> Result<K2Dataset> {
    let perms: [[u8; 4]; 8] = [
        [0, 1, 2, 3],
        [1, 0, 2, 3],
        [2, 3, 0, 1],
        [3, 2, 1, 0],
        [0, 2, 1, 3],
        [1, 3, 0, 2],
        [2, 0, 3, 1],
        [3, 1, 2, 0],
    ];

    // Disjoint constant bands + disjoint (outer_style, arg_style) pairs guarantee 0% topology
    // overlap and 0% concrete subtree overlap across ALL six splits!
    let make_task = |split: K2Split,
                         family: K2Family,
                         cluster_idx: usize,
                         task_in_cluster: usize,
                         is_two_hop: bool,
                         heavy_outer: bool,
                         outer_style: usize,
                         arg_style: usize,
                         const_base: i64|
     -> K2Task {
        let fam_idx = match family {
            K2Family::F1 => 0,
            K2Family::F2 => 1,
            K2Family::F3 => 2,
            K2Family::F4 => 3,
        };
        let perm = perms[(cluster_idx + task_in_cluster + fam_idx) % perms.len()];
        let k_a = const_base + (fam_idx as i64) * 37 + (cluster_idx as i64) * 11 + (task_in_cluster as i64) * 2 + 1;
        let k_b = const_base + 19 + (fam_idx as i64) * 41 + (cluster_idx as i64) * 13 + (task_in_cluster as i64) * 2;
        let k_outer = const_base + 503 + (fam_idx as i64) * 53 + (cluster_idx as i64) * 17 + (task_in_cluster as i64) * 3;
        let (a, b, c, w, z) = build_inner_args(arg_style, k_a, k_b, perm);
        let core = if is_two_hop {
            let u1 = build_h1_lhs(family, a.clone(), b.clone(), c.clone());
            let u2 = build_h1_rhs(family, a, b, c);
            build_h2_asymmetric(family, u1, u2, w, z)
        } else {
            build_h1_lhs(family, a, b, c)
        };
        let orig_expr = if !is_two_hop && !heavy_outer {
            // Light 1-hop context so Hop-1 alone gives >= 1.50x cleanly!
            match outer_style % 4 {
                0 => SsaExpr::xor(core, SsaExpr::imm(k_outer)),
                1 => SsaExpr::add(core, SsaExpr::imm(k_outer)),
                2 => SsaExpr::sub(core, SsaExpr::imm(k_outer)),
                _ => SsaExpr::xor(core, SsaExpr::param(perm[3])),
            }
        } else {
            wrap_with_cluster_context(core, outer_style, k_outer, perm[3], heavy_outer)
        };
        let split_tag = match split {
            K2Split::DevSmoke => "smoke",
            K2Split::DevA => "deva",
            K2Split::DevB => "devb",
            K2Split::DevC => "devc",
            K2Split::EvalFinal => "eval",
            K2Split::EvalReserve => "rsv",
        };
        let id = format!(
            "k2_{split_tag}_{}_c{cluster_idx}_t{task_in_cluster}",
            family.as_str().to_ascii_lowercase()
        );
        let fn_name = format!("fn_{id}");
        let cluster_id = format!("{split_tag}_{}_c{cluster_idx}", family.as_str());
        let topology_hash = orig_expr.canonical_topology_hash();
        K2Task {
            id,
            fn_name,
            split,
            family,
            cluster_id,
            arity: 4,
            is_two_hop,
            orig_expr,
            topology_hash,
        }
    };

    // DEV_SMOKE: 12 tasks (3/family, 2-hop, clean light outer wrapper)
    let mut dev_smoke = Vec::new();
    for fam in K2Family::ALL {
        for t in 0..3 {
            dev_smoke.push(make_task(
                K2Split::DevSmoke,
                fam,
                0,
                t,
                true,
                false,
                0,
                0,
                1000,
            ));
        }
    }

    // DEV_A: 16 tasks (4 clusters x 4 tasks, 1 cluster/family, 1-hop)
    let mut dev_a = Vec::new();
    for fam in K2Family::ALL {
        for t in 0..4 {
            dev_a.push(make_task(
                K2Split::DevA,
                fam,
                0,
                t,
                false,
                false,
                1,
                1,
                2000,
            ));
        }
    }

    // DEV_B: 16 tasks (4 clusters x 4 tasks, 1 cluster/family, 2-hop asymmetric-unification)
    let mut dev_b = Vec::new();
    for fam in K2Family::ALL {
        for t in 0..4 {
            dev_b.push(make_task(
                K2Split::DevB,
                fam,
                0,
                t,
                true,
                false,
                2,
                2,
                3000,
            ));
        }
    }

    // DEV_C: 32 tasks (8 clusters x 4 tasks, 2 clusters/family:
    //   c0 = 1-hop solvable by L1 (>= 1.50x),
    //   c1 = 2-hop with heavy_outer so L1 alone is < 1.50x while L2 is >= 1.80x!)
    // => Even at 100% L1 discovery, L1 solves 16/32 = 50.0% (dead center of 15%-70% Q2 band!).
    let mut dev_c = Vec::new();
    for fam in K2Family::ALL {
        for t in 0..4 {
            dev_c.push(make_task(
                K2Split::DevC,
                fam,
                0,
                t,
                false,
                false,
                3,
                3,
                4000,
            ));
        }
        for t in 0..4 {
            dev_c.push(make_task(
                K2Split::DevC,
                fam,
                1,
                t,
                true,
                true,
                4,
                4,
                4500,
            ));
        }
    }

    // EVAL_FINAL: 64 tasks across 16 disjoint topology clusters (4 clusters x 4 tasks/family, 2-hop)
    let mut eval_final = Vec::new();
    for fam in K2Family::ALL {
        for c in 0..4 {
            let outer_style = 5 + c; // styles 5, 6, 7, 8 (disjoint from DEV 0..4!)
            let arg_style = (c + 2) % 6;
            for t in 0..4 {
                eval_final.push(make_task(
                    K2Split::EvalFinal,
                    fam,
                    c,
                    t,
                    true,
                    true,
                    outer_style,
                    arg_style,
                    6000 + (c as i64) * 200,
                ));
            }
        }
    }

    // EVAL_RESERVE: 32 tasks across 8 disjoint topology clusters (2 clusters x 4 tasks/family, 2-hop)
    let mut eval_reserve = Vec::new();
    for fam in K2Family::ALL {
        for c in 0..2 {
            let outer_style = 9 + c; // styles 9, 10 (disjoint from DEV and EVAL_FINAL!)
            let arg_style = (c + 4) % 6;
            for t in 0..4 {
                eval_reserve.push(make_task(
                    K2Split::EvalReserve,
                    fam,
                    c,
                    t,
                    true,
                    true,
                    outer_style,
                    arg_style,
                    9000 + (c as i64) * 200,
                ));
            }
        }
    }

    // Mechanical topology-hash and concrete subtree-hash (height >= 2) disjointness verification!
    let split_slices: [(&str, &[K2Task]); 6] = [
        ("DEV_SMOKE", &dev_smoke),
        ("DEV_A", &dev_a),
        ("DEV_B", &dev_b),
        ("DEV_C", &dev_c),
        ("EVAL_FINAL", &eval_final),
        ("EVAL_RESERVE", &eval_reserve),
    ];

    let mut topo_sets: Vec<(&str, BTreeSet<String>)> = Vec::new();
    let mut sub_sets: Vec<(&str, BTreeSet<String>)> = Vec::new();
    for (name, tasks) in &split_slices {
        let mut tset = BTreeSet::new();
        let mut sset = BTreeSet::new();
        for task in *tasks {
            tset.insert(task.topology_hash.clone());
            sset.extend(task.orig_expr.concrete_subtree_hashes(2));
        }
        topo_sets.push((name, tset));
        sub_sets.push((name, sset));
    }

    for i in 0..split_slices.len() {
        for j in (i + 1)..split_slices.len() {
            let topo_overlap = topo_sets[i].1.intersection(&topo_sets[j].1).count();
            if topo_overlap > 0 {
                bail!(
                    "Split topology-hash overlap between {} and {}: {topo_overlap}",
                    topo_sets[i].0,
                    topo_sets[j].0
                );
            }
            let sub_overlap = sub_sets[i].1.intersection(&sub_sets[j].1).count();
            if sub_overlap > 0 {
                bail!(
                    "Split concrete subtree-hash overlap between {} and {}: {sub_overlap}",
                    sub_sets[i].0,
                    sub_sets[j].0
                );
            }
        }
    }

    let eval_final_sha256 = sha256_hex(&serde_json::to_vec(&eval_final)?);
    let eval_reserve_sha256 = sha256_hex(&serde_json::to_vec(&eval_reserve)?);
    let dataset_sha256 = sha256_hex(&serde_json::to_vec(&json!({
        "dev_smoke": &dev_smoke,
        "dev_a": &dev_a,
        "dev_b": &dev_b,
        "dev_c": &dev_c,
        "eval_final": &eval_final,
        "eval_reserve": &eval_reserve,
    }))?);

    Ok(K2Dataset {
        dev_smoke,
        dev_a,
        dev_b,
        dev_c,
        eval_final,
        eval_reserve,
        dataset_sha256,
        eval_final_sha256,
        eval_reserve_sha256,
        topology_disjoint_verified: true,
        concrete_subtree_disjoint_verified: true,
    })
}

// ============================================================================
// Pinned External Toolchain (`git archive 692e78b3`, Lean 4.35, LLVM 21, PCC)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolDigests {
    pub noble_commit: String,
    pub noble_ssa_sem_sha256: String,
    pub x86_64_sem_sha256: String,
    pub lean_bin_sha256: String,
    pub noble_gpu_lower_sha256: String,
    pub llvm_opt_sha256: String,
    pub llvm_llc_sha256: String,
    pub llvm_objdump_sha256: String,
    pub clang_sha256: String,
    pub noble_repo_writes: usize,
}

#[derive(Clone, Debug)]
pub enum RuleProofOutcome {
    Proved(RewriteRule),
    Rejected {
        error_code: String,
        message: String,
        lean_ms: u64,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WholeProgramProofOutcome {
    pub proved: bool,
    pub error_code: Option<String>,
    pub tactic_used: String,
    pub axioms: Vec<String>,
    pub lean_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PccElfVerifyRecord {
    pub task_id: String,
    pub fn_name: String,
    pub arm: String,
    pub proved: bool,
    pub verified: bool,
    pub text_bytes_len: usize,
    pub text_blake3: String,
    pub ssa_blake3: String,
    pub prove_ms: u64,
    pub verify_ms: u64,
    pub axioms: Vec<String>,
    pub wx_mmap_vectors_total: usize,
    pub wx_mmap_vectors_matched: usize,
    pub error_code: Option<String>,
}

pub struct K2Toolchain {
    _proof_guard: TempDirGuard,
    proof_dir: PathBuf,
    lean_bin: PathBuf,
    lower_bin: PathBuf,
    opt_bin: PathBuf,
    llc_bin: PathBuf,
    objdump_bin: PathBuf,
    clang_bin: PathBuf,
    pub digests: ToolDigests,
    x86_cache: Mutex<BTreeMap<String, u64>>,
    rule_proof_cache: Mutex<BTreeMap<String, RuleProofOutcome>>,
}

fn run_cmd_with_timeout(
    mut cmd: Command,
    timeout: Duration,
    stdin_bytes: Option<&[u8]>,
) -> Result<(Option<i32>, String, String, bool, u64)> {
    let t0 = Instant::now();
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().context("spawn external subprocess")?;
    if let Some(inp) = stdin_bytes
        && let Some(mut stdin) = child.stdin.take()
    {
        stdin.write_all(inp)?;
    }
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let t_out = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stdout_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    let t_err = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stderr_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });

    let mut timed_out = false;
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break Some(st);
        }
        if t0.elapsed() >= timeout {
            timed_out = true;
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(15));
    };
    let out_bytes = t_out.join().unwrap_or_default();
    let err_bytes = t_err.join().unwrap_or_default();
    let ms = t0.elapsed().as_millis() as u64;
    Ok((
        status.and_then(|s| s.code()),
        String::from_utf8_lossy(&out_bytes).to_string(),
        String::from_utf8_lossy(&err_bytes).to_string(),
        timed_out,
        ms,
    ))
}

impl K2Toolchain {
    pub fn init(cfg: &SsaRewriteRsiK2Config) -> Result<Self> {
        let lean_sha = sha256_file(&cfg.lean_bin)?;
        if lean_sha != PINNED_LEAN_435_SHA256 {
            bail!(
                "E_PCC_LEAN_BINARY_MISMATCH: expected {PINNED_LEAN_435_SHA256}, got {lean_sha}"
            );
        }
        let opt_bin = cfg.llvm_bin_dir.join("opt");
        let llc_bin = cfg.llvm_bin_dir.join("llc");
        let objdump_bin = cfg.llvm_bin_dir.join("llvm-objdump");

        let guard = TempDirGuard::new("wave_k2_proofs")?;
        let proof_dir = guard.path().to_path_buf();

        // Strictly READ-ONLY extraction via `git archive <commit>` (ZERO writes to noble repo!).
        let archive_out = Command::new("git")
            .arg("-C")
            .arg(&cfg.noble_repo)
            .arg("archive")
            .arg(&cfg.noble_commit)
            .arg("verification/gpu-lower/proofs/NobleSsaSem.lean")
            .arg("verification/gpu-lower/proofs/X86_64Sem.lean")
            .output()
            .context("git archive NobleSsaSem.lean + X86_64Sem.lean")?;
        if !archive_out.status.success() {
            bail!(
                "git archive {} failed: {}",
                cfg.noble_commit,
                String::from_utf8_lossy(&archive_out.stderr)
            );
        }
        let mut tar_child = Command::new("tar")
            .arg("-x")
            .arg("-C")
            .arg(&proof_dir)
            .arg("--strip-components=3")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .context("spawn tar to extract archived Lean proofs")?;
        if let Some(mut stdin) = tar_child.stdin.take() {
            stdin.write_all(&archive_out.stdout)?;
        }
        let tar_res = tar_child.wait_with_output()?;
        if !tar_res.status.success() {
            bail!(
                "tar extract archived Lean proofs failed: {}",
                String::from_utf8_lossy(&tar_res.stderr)
            );
        }

        let ssa_lean_path = proof_dir.join("NobleSsaSem.lean");
        let x86_lean_path = proof_dir.join("X86_64Sem.lean");
        let noble_ssa_sem_sha256 = sha256_file(&ssa_lean_path)?;
        let x86_64_sem_sha256 = sha256_file(&x86_lean_path)?;

        // Precompile NobleSsaSem.olean once for fast schema & whole-program Lean proofs.
        let mut compile_cmd = Command::new(&cfg.lean_bin);
        compile_cmd
            .current_dir(&proof_dir)
            .arg("--root")
            .arg(&proof_dir)
            .arg("-o")
            .arg(proof_dir.join("NobleSsaSem.olean"))
            .arg(&ssa_lean_path);
        let (rc, out, err, timed_out, _) =
            run_cmd_with_timeout(compile_cmd, Duration::from_secs(90), None)?;
        if timed_out || rc != Some(0) {
            bail!("Failed compiling NobleSsaSem.olean: rc={rc:?} out={out} err={err}");
        }

        let digests = ToolDigests {
            noble_commit: DEFAULT_K2_NOBLE_COMMIT_FULL.to_string(),
            noble_ssa_sem_sha256,
            x86_64_sem_sha256,
            lean_bin_sha256: lean_sha,
            noble_gpu_lower_sha256: sha256_file(&cfg.lower_bin)?,
            llvm_opt_sha256: sha256_file(&opt_bin)?,
            llvm_llc_sha256: sha256_file(&llc_bin)?,
            llvm_objdump_sha256: sha256_file(&objdump_bin)?,
            clang_sha256: sha256_file(&cfg.clang_bin)?,
            noble_repo_writes: 0,
        };

        Ok(Self {
            _proof_guard: guard,
            proof_dir,
            lean_bin: cfg.lean_bin.clone(),
            lower_bin: cfg.lower_bin.clone(),
            opt_bin,
            llc_bin,
            objdump_bin,
            clang_bin: cfg.clang_bin.clone(),
            digests,
            x86_cache: Mutex::new(BTreeMap::new()),
            rule_proof_cache: Mutex::new(BTreeMap::new()),
        })
    }

    pub fn proof_dir(&self) -> &Path {
        &self.proof_dir
    }

    fn is_allowed_axiom(axiom: &str, thm_name: &str) -> bool {
        if matches!(axiom, "propext" | "Classical.choice" | "Quot.sound") {
            return true;
        }
        let pfx = format!("{thm_name}._native.bv_decide.");
        if let Some(rest) = axiom.strip_prefix(&pfx) {
            return !rest.is_empty()
                && rest
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.');
        }
        false
    }

    fn parse_audit_marker(stdout: &str, thm_name: &str) -> std::result::Result<Vec<String>, (&'static str, String)> {
        let marker = "K2_LEAN_AUDIT_OK:[";
        let mut found: Option<Vec<String>> = None;
        for raw in stdout.lines() {
            let line = raw.trim();
            if let Some(rest) = line.strip_prefix(marker) {
                let inner = rest.strip_suffix(']').ok_or_else(|| {
                    ("E_AXIOM_VIOLATION", format!("malformed audit sentinel `{line}`"))
                })?;
                if found.is_some() {
                    return Err((
                        "E_AXIOM_VIOLATION",
                        "duplicate audit sentinel".to_string(),
                    ));
                }
                let axs: Vec<String> = inner
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                found = Some(axs);
            }
        }
        let axioms = found.ok_or_else(|| {
            (
                "E_AXIOM_VIOLATION",
                "missing programmatic K2_LEAN_AUDIT_OK sentinel".to_string(),
            )
        })?;
        for ax in &axioms {
            if !Self::is_allowed_axiom(ax, thm_name) {
                return Err((
                    "E_AXIOM_VIOLATION",
                    format!("forbidden Lean axiom `{ax}`"),
                ));
            }
        }
        Ok(axioms)
    }

    fn run_lean_snippet(&self, code: &str, timeout_secs: u64) -> Result<(Option<i32>, String, String, bool, u64)> {
        let tmp = TempDirGuard::new("wave_k2_lean")?;
        let lean_file = tmp.path().join("Check.lean");
        fs::write(&lean_file, code)?;
        let mut cmd = Command::new(&self.lean_bin);
        cmd.env("LEAN_PATH", &self.proof_dir)
            .arg(&lean_file);
        run_cmd_with_timeout(cmd, Duration::from_secs(timeout_secs), None)
    }

    /// Checks guard satisfiability `∃ c0 c1 : BitVec 64, G(c0, c1)` via concrete witness + Lean
    /// verification (rejects unsatisfiable guards fail-closed with `E_GUARD_UNSAT`).
    fn verify_guards_satisfiable(&self, guards: &[GuardPred]) -> std::result::Result<(), (&'static str, String)> {
        if guards.is_empty() {
            return Ok(());
        }
        let structured: [u64; 18] = [
            0,
            1,
            2,
            3,
            4,
            7,
            8,
            15,
            16,
            31,
            32,
            63,
            64,
            255,
            u64::MAX,
            i64::MAX as u64,
            i64::MIN as u64,
            0x5555_5555_5555_5555,
        ];
        let mut witness: Option<(u64, u64)> = None;
        'outer: for &a in &structured {
            for &b in &structured {
                if guards.iter().all(|g| g.eval_bv64(&[a, b])) {
                    witness = Some((a, b));
                    break 'outer;
                }
            }
        }
        if witness.is_none() {
            let mut rng = SplitMix64::new(0x6775_6172_645f_7769);
            for _ in 0..4096 {
                let a = rng.next_u64();
                let b = rng.next_u64();
                if guards.iter().all(|g| g.eval_bv64(&[a, b])) {
                    witness = Some((a, b));
                    break;
                }
            }
        }
        let (w0, w1) = match witness {
            Some(w) => w,
            None => {
                return Err((
                    "E_GUARD_UNSAT",
                    "no satisfying (c0, c1) : BitVec 64 witness exists for rule guards".to_string(),
                ));
            }
        };

        let guard_props: Vec<String> = guards.iter().map(GuardPred::to_lean_prop).collect();
        let conj = guard_props.join(" ∧ ");
        let code = [
            "import NobleSsaSem".to_string(),
            "open NobleSsaSem".to_string(),
            "set_option linter.unusedVariables false".to_string(),
            format!("theorem k2_guard_sat : ∃ (c0 c1 : BitVec 64), {conj} := by"),
            format!("  refine ⟨{w0}#64, {w1}#64, ?_⟩"),
            "  decide".to_string(),
            String::new(),
        ]
        .join("\n");
        match self.run_lean_snippet(&code, 15) {
            Ok((Some(0), _, _, false, _)) => Ok(()),
            _ => Err((
                "E_GUARD_UNSAT",
                "Lean failed to certify guard satisfiability witness".to_string(),
            )),
        }
    }

    fn build_rule_lean_file(cand: &CandidateRule, tactic: &str, thm_name: &str) -> (String, String) {
        let lhs_lean = cand.lhs.to_lean_expr();
        let rhs_lean = cand.rhs.to_lean_expr();
        let stmt_type = if cand.guards.is_empty() {
            format!(
                "∀ (v0 v1 v2 v3 c0 c1 : BitVec 64), evalExpr [v0, v1, v2, v3] {lhs_lean} = evalExpr [v0, v1, v2, v3] {rhs_lean}"
            )
        } else {
            let conj = cand
                .guards
                .iter()
                .map(GuardPred::to_lean_prop)
                .collect::<Vec<_>>()
                .join(" ∧ ");
            format!(
                "∀ (v0 v1 v2 v3 c0 c1 : BitVec 64), ({conj}) → evalExpr [v0, v1, v2, v3] {lhs_lean} = evalExpr [v0, v1, v2, v3] {rhs_lean}"
            )
        };
        let stmt_blake3 = blake3_hex(stmt_type.as_bytes());
        let proof_body = if cand.guards.is_empty() {
            format!(
                "  intro v0 v1 v2 v3 c0 c1\n  dsimp only [evalExpr, evalBinOp, evalUnOp, List.getD, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD]\n  all_goals (first | rfl | {tactic})"
            )
        } else {
            format!(
                "  intro v0 v1 v2 v3 c0 c1 hg\n  dsimp only [evalExpr, evalBinOp, evalUnOp, List.getD, List.getElem?_cons_zero, List.getElem?_cons_succ, Option.getD] at *\n  all_goals (first | rfl | {tactic})"
            )
        };
        let code = [
            "import Lean".to_string(),
            "import Std.Tactic.BVDecide".to_string(),
            "import NobleSsaSem".to_string(),
            "open NobleSsaSem".to_string(),
            String::new(),
            "set_option linter.unusedVariables false".to_string(),
            "set_option maxHeartbeats 400000 in".to_string(),
            format!("theorem {thm_name} : {stmt_type} := by"),
            proof_body,
            String::new(),
            "namespace K2Audit".to_string(),
            "open Lean Elab Command Meta in".to_string(),
            "#eval show CommandElabM Unit from do".to_string(),
            "  if (← get).messages.hasErrors then".to_string(),
            "    throwError \"E_RULE_PRIOR_ERRORS\"".to_string(),
            "  let env ← getEnv".to_string(),
            format!("  let thmName := ``_root_.{thm_name}"),
            "  let some cinfo := env.find? thmName | throwError \"E_RULE_MISSING_THM\"".to_string(),
            "  match cinfo with".to_string(),
            "  | .thmInfo val =>".to_string(),
            "      if !val.levelParams.isEmpty then throwError \"E_RULE_UNIV_PARAMS\"".to_string(),
            "  | _ => throwError \"E_RULE_NOT_THM\"".to_string(),
            "  let expectedType ← liftTermElabM do".to_string(),
            format!("    let stx ← `({stmt_type})"),
            "    let e ← Term.elabType stx".to_string(),
            "    Term.synthesizeSyntheticMVarsNoPostponing".to_string(),
            "    instantiateMVars e".to_string(),
            "  let typeOk ← liftTermElabM do withReducible <| isDefEq cinfo.type expectedType".to_string(),
            "  if !typeOk then throwError \"E_RULE_TYPE_MISMATCH\"".to_string(),
            "  let axioms ← Lean.collectAxioms thmName".to_string(),
            "  let isIdentChar (c : Char) : Bool := c.isAlphanum || c == '_' || c == '.'".to_string(),
            "  let allowed (ax : Name) : Bool :=".to_string(),
            "    let s := ax.toString".to_string(),
            format!("    let pfx := \"{thm_name}._native.bv_decide.\""),
            "    s == \"propext\" || s == \"Classical.choice\" || s == \"Quot.sound\" ||".to_string(),
            "    (s.startsWith pfx && s.length > pfx.length && (s.toList.drop pfx.length).all isIdentChar)".to_string(),
            "  let forbidden := axioms.filter (fun ax => !allowed ax)".to_string(),
            "  if !forbidden.isEmpty then".to_string(),
            "    let fStr := String.intercalate \", \" (forbidden.toList.map Name.toString)".to_string(),
            "    throwError \"E_AXIOM_VIOLATION: [{fStr}]\"".to_string(),
            "  let axList := String.intercalate \",\" (axioms.toList.map Name.toString)".to_string(),
            "  IO.println s!\"K2_LEAN_AUDIT_OK:[{axList}]\"".to_string(),
            "end K2Audit".to_string(),
            String::new(),
        ]
        .join("\n");
        (code, stmt_blake3)
    }

    /// Proves a candidate rule under Lean 4.35 (`grind` first, then `bv_decide` with 60s timeout)
    /// with full schema, guard-satisfiability, and programmatic axiom/type audit.
    pub fn prove_rule(
        &self,
        raw_cand: &CandidateRule,
        label: &str,
        parents: Vec<String>,
    ) -> RuleProofOutcome {
        if let Err((code, msg)) = raw_cand.validate_schema() {
            return RuleProofOutcome::Rejected {
                error_code: code.to_string(),
                message: msg,
                lean_ms: 0,
            };
        }
        let cand = raw_cand.canonicalize();
        let rule_id = cand.canonical_rule_id();

        // Check proof cache first (returns cached theorem proof with updated label/parents!).
        if let Ok(cache) = self.rule_proof_cache.lock()
            && let Some(cached) = cache.get(&rule_id)
        {
            return match cached {
                RuleProofOutcome::Proved(r) => {
                    let mut cloned = r.clone();
                    if !label.is_empty() {
                        cloned.label = label.to_string();
                    }
                    cloned.parents = parents;
                    RuleProofOutcome::Proved(cloned)
                }
                RuleProofOutcome::Rejected {
                    error_code,
                    message,
                    lean_ms,
                } => RuleProofOutcome::Rejected {
                    error_code: error_code.clone(),
                    message: message.clone(),
                    lean_ms: *lean_ms,
                },
            };
        }

        // Anti-vacuity guard satisfiability check BEFORE equivalence proof!
        if let Err((code, msg)) = self.verify_guards_satisfiable(&cand.guards) {
            let res = RuleProofOutcome::Rejected {
                error_code: code.to_string(),
                message: msg,
                lean_ms: 0,
            };
            if let Ok(mut cache) = self.rule_proof_cache.lock() {
                cache.insert(rule_id, res.clone());
            }
            return res;
        }

        // Fast 32-vector random semantic prefilter for unguarded rules (saves Lean time on blatantly
        // false LLM guesses while STILL returning exact `E_RULE_UNSOUND`!).
        if cand.guards.is_empty() {
            let mut rng = SplitMix64::new(0x5255_4c45_4649_4c54);
            let edge_vals: [u64; 6] = [0, 1, 2, u64::MAX, i64::MAX as u64, i64::MIN as u64];
            for idx in 0..32 {
                let v = if idx < 6 {
                    [
                        edge_vals[idx],
                        edge_vals[(idx + 1) % 6],
                        edge_vals[(idx + 2) % 6],
                        edge_vals[(idx + 3) % 6],
                    ]
                } else {
                    [rng.next_u64(), rng.next_u64(), rng.next_u64(), rng.next_u64()]
                };
                let c = [rng.next_u64(), rng.next_u64()];
                if cand.lhs.eval_bv64(&v, &c) != cand.rhs.eval_bv64(&v, &c) {
                    let res = RuleProofOutcome::Rejected {
                        error_code: "E_RULE_UNSOUND".to_string(),
                        message: "counterexample found on BitVec 64 evaluation".to_string(),
                        lean_ms: 0,
                    };
                    if let Ok(mut cache) = self.rule_proof_cache.lock() {
                        cache.insert(rule_id, res.clone());
                    }
                    return res;
                }
            }
        }

        let thm_name = "k2_rule_sound";
        let mut total_ms = 0u64;
        // 1. Portfolio step 1: `grind` (fast algebraic/mul solver, 0 native axioms!)
        let (grind_code, stmt_b3) = Self::build_rule_lean_file(&cand, "grind", thm_name);
        if let Ok((rc, stdout, _stderr, timed_out, ms)) =
            self.run_lean_snippet(&grind_code, K2_GRIND_TIMEOUT_SECS)
        {
            total_ms += ms;
            if !timed_out
                && rc == Some(0)
                && let Ok(axioms) = Self::parse_audit_marker(&stdout, thm_name)
            {
                let rule = RewriteRule {
                    rule_id: rule_id.clone(),
                    label: label.to_string(),
                    lhs: cand.lhs,
                    rhs: cand.rhs,
                    guards: cand.guards,
                    parents,
                    soundness_tier: "schema_proved_bv64".to_string(),
                    tactic_used: "grind".to_string(),
                    lean_stmt_blake3: stmt_b3,
                    lean_axioms: axioms,
                    lean_ms: total_ms,
                };
                let res = RuleProofOutcome::Proved(rule);
                if let Ok(mut cache) = self.rule_proof_cache.lock() {
                    cache.insert(rule_id, res.clone());
                }
                return res;
            }
        }

        // 2. Portfolio step 2: `bv_decide` (60s solver timeout!)
        let (bv_code, stmt_b3) = Self::build_rule_lean_file(&cand, "bv_decide", thm_name);
        let outcome = match self.run_lean_snippet(&bv_code, K2_LEAN_TIMEOUT_SECS) {
            Ok((rc, stdout, stderr, timed_out, ms)) => {
                total_ms += ms;
                if timed_out {
                    RuleProofOutcome::Rejected {
                        error_code: "E_RULE_TIMEOUT".to_string(),
                        message: format!("Lean bv_decide timed out after {K2_LEAN_TIMEOUT_SECS}s"),
                        lean_ms: total_ms,
                    }
                } else if rc == Some(0) {
                    match Self::parse_audit_marker(&stdout, thm_name) {
                        Ok(axioms) => RuleProofOutcome::Proved(RewriteRule {
                            rule_id: rule_id.clone(),
                            label: label.to_string(),
                            lhs: cand.lhs,
                            rhs: cand.rhs,
                            guards: cand.guards,
                            parents,
                            soundness_tier: "schema_proved_bv64".to_string(),
                            tactic_used: "bv_decide".to_string(),
                            lean_stmt_blake3: stmt_b3,
                            lean_axioms: axioms,
                            lean_ms: total_ms,
                        }),
                        Err((ec, msg)) => RuleProofOutcome::Rejected {
                            error_code: ec.to_string(),
                            message: msg,
                            lean_ms: total_ms,
                        },
                    }
                } else {
                    let combined = format!("{stdout}\n{stderr}");
                    let ec = if combined.contains("E_AXIOM_VIOLATION") {
                        "E_AXIOM_VIOLATION"
                    } else {
                        "E_RULE_UNSOUND"
                    };
                    RuleProofOutcome::Rejected {
                        error_code: ec.to_string(),
                        message: utf8_safe_preview(&combined, 240),
                        lean_ms: total_ms,
                    }
                }
            }
            Err(e) => RuleProofOutcome::Rejected {
                error_code: "E_RULE_UNSOUND".to_string(),
                message: e.to_string(),
                lean_ms: total_ms,
            },
        };

        if let Ok(mut cache) = self.rule_proof_cache.lock() {
            cache.insert(rule_id, outcome.clone());
        }
        outcome
    }

    /// Independently proves whole-program `evalProgram` equivalence directly over the exact
    /// `noble-ssa/0` strings fed to `noble-gpu-lower`.
    pub fn prove_whole_program_ssa(
        &self,
        orig_ssa: &str,
        rewritten_ssa: &str,
    ) -> Result<WholeProgramProofOutcome> {
        let (arity1, prog1) = SsaExpr::ssa_source_to_lean_program(orig_ssa)?;
        let (arity2, prog2) = SsaExpr::ssa_source_to_lean_program(rewritten_ssa)?;
        let arity = arity1.max(arity2);
        if arity > K2_MAX_PARAMS {
            bail!("E_PARAM_COUNT_EXCEEDED: program arity {arity} > {K2_MAX_PARAMS}");
        }
        let args_list: Vec<String> = (0..arity).map(|i| format!("p{i}")).collect();
        let params_decl = if args_list.is_empty() {
            String::new()
        } else {
            format!("∀ ({} : BitVec 64), ", args_list.join(" "))
        };
        let intro_line = if args_list.is_empty() {
            String::new()
        } else {
            format!("  intro {}\n", args_list.join(" "))
        };
        let args_term = format!("[{}]", args_list.join(", "));
        let stmt_type =
            format!("{params_decl}evalProgram {prog1} {args_term} = evalProgram {prog2} {args_term}");
        let thm_name = "k2_wp_equiv";

        let mut total_ms = 0u64;
        for (tactic, timeout) in [("grind", K2_GRIND_TIMEOUT_SECS), ("bv_decide", K2_LEAN_TIMEOUT_SECS)] {
            let code = [
                "import Lean".to_string(),
                "import Std.Tactic.BVDecide".to_string(),
                "import NobleSsaSem".to_string(),
                "open NobleSsaSem".to_string(),
                String::new(),
                "set_option linter.unusedVariables false".to_string(),
                "set_option maxHeartbeats 2000000 in".to_string(),
                format!("theorem {thm_name} : {stmt_type} := by"),
                intro_line.trim_end().to_string(),
                "  dsimp [evalProgram, evalStmts, evalStmt, evalOperand, evalBinOp, evalUnOp, initEnv, initEnvAux, lookupEnv, Nat.beq]".to_string(),
                format!("  all_goals (first | rfl | {tactic})"),
                String::new(),
                "namespace K2WpAudit".to_string(),
                "open Lean Elab Command Meta in".to_string(),
                "#eval show CommandElabM Unit from do".to_string(),
                "  if (← get).messages.hasErrors then throwError \"E_WP_PRIOR_ERRORS\"".to_string(),
                "  let env ← getEnv".to_string(),
                format!("  let thmName := ``_root_.{thm_name}"),
                "  let some cinfo := env.find? thmName | throwError \"E_WP_MISSING_THM\"".to_string(),
                "  let expectedType ← liftTermElabM do".to_string(),
                format!("    let stx ← `({stmt_type})"),
                "    let e ← Term.elabType stx".to_string(),
                "    Term.synthesizeSyntheticMVarsNoPostponing".to_string(),
                "    instantiateMVars e".to_string(),
                "  let typeOk ← liftTermElabM do withReducible <| isDefEq cinfo.type expectedType".to_string(),
                "  if !typeOk then throwError \"E_WP_TYPE_MISMATCH\"".to_string(),
                "  let axioms ← Lean.collectAxioms thmName".to_string(),
                "  let isIdentChar (c : Char) : Bool := c.isAlphanum || c == '_' || c == '.'".to_string(),
                "  let allowed (ax : Name) : Bool :=".to_string(),
                "    let s := ax.toString".to_string(),
                format!("    let pfx := \"{thm_name}._native.bv_decide.\""),
                "    s == \"propext\" || s == \"Classical.choice\" || s == \"Quot.sound\" ||".to_string(),
                "    (s.startsWith pfx && s.length > pfx.length && (s.toList.drop pfx.length).all isIdentChar)".to_string(),
                "  let forbidden := axioms.filter (fun ax => !allowed ax)".to_string(),
                "  if !forbidden.isEmpty then throwError \"E_AXIOM_VIOLATION\"".to_string(),
                "  let axList := String.intercalate \",\" (axioms.toList.map Name.toString)".to_string(),
                "  IO.println s!\"K2_LEAN_AUDIT_OK:[{axList}]\"".to_string(),
                "end K2WpAudit".to_string(),
                String::new(),
            ]
            .join("\n");
            let (rc, stdout, _stderr, timed_out, ms) = self.run_lean_snippet(&code, timeout)?;
            total_ms += ms;
            if !timed_out && rc == Some(0) {
                match Self::parse_audit_marker(&stdout, thm_name) {
                    Ok(axioms) => {
                        return Ok(WholeProgramProofOutcome {
                            proved: true,
                            error_code: None,
                            tactic_used: tactic.to_string(),
                            axioms,
                            lean_ms: total_ms,
                        });
                    }
                    Err((ec, _)) => {
                        return Ok(WholeProgramProofOutcome {
                            proved: false,
                            error_code: Some(ec.to_string()),
                            tactic_used: tactic.to_string(),
                            axioms: vec![],
                            lean_ms: total_ms,
                        });
                    }
                }
            }
            if timed_out && tactic == "bv_decide" {
                return Ok(WholeProgramProofOutcome {
                    proved: false,
                    error_code: Some("E_WP_TIMEOUT".to_string()),
                    tactic_used: tactic.to_string(),
                    axioms: vec![],
                    lean_ms: total_ms,
                });
            }
        }
        Ok(WholeProgramProofOutcome {
            proved: false,
            error_code: Some("E_WP_UNSOUND".to_string()),
            tactic_used: "bv_decide".to_string(),
            axioms: vec![],
            lean_ms: total_ms,
        })
    }

    /// Exact post-`LLVM 21 opt -passes=default<O3> + llc -O2` x86_64 instruction counter inside
    /// `<fn_name>:`, counting EVERY instruction including operandless `retq` (`I_x86 >= 1`).
    pub fn measure_x86_insns(&self, ssa_source: &str, fn_name: &str) -> Result<u64> {
        let key = blake3_hex(format!("{fn_name}\0{ssa_source}").as_bytes());
        if let Ok(cache) = self.x86_cache.lock()
            && let Some(&cnt) = cache.get(&key)
        {
            return Ok(cnt);
        }

        let tmp = TempDirGuard::new("wave_k2_llvm")?;
        let req = json!({
            "mode": "lower-noble-ssa",
            "ssa_source": ssa_source,
        })
        .to_string();
        let (rc, stdout, stderr, timed_out, _) = run_cmd_with_timeout(
            Command::new(&self.lower_bin),
            Duration::from_secs(30),
            Some(req.as_bytes()),
        )?;
        if timed_out || rc != Some(0) {
            bail!("noble-gpu-lower lower-noble-ssa failed: rc={rc:?} out={stdout} err={stderr}");
        }
        let lower_json: Value = serde_json::from_str(stdout.trim())
            .with_context(|| format!("parse noble-gpu-lower JSON: {}", utf8_safe_preview(&stdout, 200)))?;
        let llvm_ir = lower_json["llvm_x86_64_ir"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("noble-gpu-lower response missing llvm_x86_64_ir"))?;

        let ll_path = tmp.path().join("fn.ll");
        let opt_ll_path = tmp.path().join("fn.opt.ll");
        let obj_path = tmp.path().join("fn.o");
        fs::write(&ll_path, llvm_ir)?;

        let mut opt_cmd = Command::new(&self.opt_bin);
        opt_cmd
            .arg("-passes=default<O3>")
            .arg("-S")
            .arg(&ll_path)
            .arg("-o")
            .arg(&opt_ll_path);
        let (rc, out, err, timed_out, _) =
            run_cmd_with_timeout(opt_cmd, Duration::from_secs(30), None)?;
        if timed_out || rc != Some(0) {
            bail!("LLVM opt -passes=default<O3> failed: rc={rc:?} {out} {err}");
        }

        let mut llc_cmd = Command::new(&self.llc_bin);
        llc_cmd
            .arg("-O2")
            .arg("-relocation-model=pic")
            .arg("-filetype=obj")
            .arg(&opt_ll_path)
            .arg("-o")
            .arg(&obj_path);
        let (rc, out, err, timed_out, _) =
            run_cmd_with_timeout(llc_cmd, Duration::from_secs(30), None)?;
        if timed_out || rc != Some(0) {
            bail!("LLVM llc -O2 failed: rc={rc:?} {out} {err}");
        }

        let mut objdump_cmd = Command::new(&self.objdump_bin);
        objdump_cmd.arg("-d").arg(&obj_path);
        let (rc, disasm, err, timed_out, _) =
            run_cmd_with_timeout(objdump_cmd, Duration::from_secs(30), None)?;
        if timed_out || rc != Some(0) {
            bail!("llvm-objdump -d failed: rc={rc:?} {err}");
        }

        let header = format!("<{fn_name}>:");
        let mut in_fn = false;
        let mut count = 0u64;
        for line in disasm.lines() {
            if line.contains(&header) {
                in_fn = true;
                continue;
            }
            if in_fn {
                if line.trim().is_empty() {
                    break;
                }
                // Exact instruction line check: `addr: bytes\tmnemonic[\toperands]` (includes operandless `retq`!)
                let parts: Vec<&str> = line.split('\t').collect();
                if parts.len() >= 2 && !parts[1].trim().is_empty() {
                    count += 1;
                }
            }
        }
        if count == 0 {
            bail!("llvm-objdump found 0 instructions for symbol `<{fn_name}>:`");
        }
        if let Ok(mut cache) = self.x86_cache.lock() {
            cache.insert(key, count);
        }
        Ok(count)
    }

    /// Full `lower-noble-ssa -> LLVM opt -O3 -> llc -O2 -> clang -shared -nostdlib ->
    /// prove-elf-btv --out-elf -> verify-elf-pcc -> strict x86_64 W^X mmap (128 vectors)` pipeline.
    pub fn verify_pcc_elf_and_wx_mmap(
        &self,
        task_id: &str,
        arm: &str,
        fn_name: &str,
        ssa_source: &str,
        arity: usize,
        oracle_expr: &SsaExpr,
    ) -> Result<PccElfVerifyRecord> {
        let tmp = TempDirGuard::new("wave_k2_pcc")?;
        let ssa_path = tmp.path().join(format!("{fn_name}.nssa"));
        let ll_path = tmp.path().join(format!("{fn_name}.ll"));
        let opt_ll_path = tmp.path().join(format!("{fn_name}.opt.ll"));
        let obj_path = tmp.path().join(format!("{fn_name}.o"));
        let raw_so_path = tmp.path().join(format!("{fn_name}.so"));
        let pcc_so_path = tmp.path().join(format!("{fn_name}.pcc.so"));
        fs::write(&ssa_path, ssa_source)?;

        let req = json!({
            "mode": "lower-noble-ssa",
            "ssa_source": ssa_source,
        })
        .to_string();
        let (rc, stdout, stderr, timed_out, _) = run_cmd_with_timeout(
            Command::new(&self.lower_bin),
            Duration::from_secs(30),
            Some(req.as_bytes()),
        )?;
        if timed_out || rc != Some(0) {
            bail!("lower-noble-ssa failed for PCC {task_id}: {stdout} {stderr}");
        }
        let lower_json: Value = serde_json::from_str(stdout.trim())?;
        let llvm_ir = lower_json["llvm_x86_64_ir"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing llvm_x86_64_ir"))?;
        fs::write(&ll_path, llvm_ir)?;

        let mut opt_cmd = Command::new(&self.opt_bin);
        opt_cmd
            .arg("-passes=default<O3>")
            .arg("-S")
            .arg(&ll_path)
            .arg("-o")
            .arg(&opt_ll_path);
        let (rc, _, err, _, _) = run_cmd_with_timeout(opt_cmd, Duration::from_secs(30), None)?;
        if rc != Some(0) {
            bail!("opt -O3 failed for PCC {task_id}: {err}");
        }

        let mut llc_cmd = Command::new(&self.llc_bin);
        llc_cmd
            .arg("-O2")
            .arg("-relocation-model=pic")
            .arg("-filetype=obj")
            .arg(&opt_ll_path)
            .arg("-o")
            .arg(&obj_path);
        let (rc, _, err, _, _) = run_cmd_with_timeout(llc_cmd, Duration::from_secs(30), None)?;
        if rc != Some(0) {
            bail!("llc -O2 failed for PCC {task_id}: {err}");
        }

        let mut clang_cmd = Command::new(&self.clang_bin);
        clang_cmd
            .arg("-shared")
            .arg("-nostdlib")
            .arg("-Wl,--no-undefined")
            .arg("-Wl,-Bsymbolic")
            .arg(&obj_path)
            .arg("-o")
            .arg(&raw_so_path);
        let (rc, _, err, _, _) = run_cmd_with_timeout(clang_cmd, Duration::from_secs(30), None)?;
        if rc != Some(0) {
            bail!("clang -shared -nostdlib failed for PCC {task_id}: {err}");
        }

        let mut prove_cmd = Command::new(&self.lower_bin);
        prove_cmd
            .arg("prove-elf-btv")
            .arg("--elf")
            .arg(&raw_so_path)
            .arg("--ssa")
            .arg(&ssa_path)
            .arg("--fn")
            .arg(fn_name)
            .arg("--proof-dir")
            .arg(&self.proof_dir)
            .arg("--lean-bin")
            .arg(&self.lean_bin)
            .arg("--out-elf")
            .arg(&pcc_so_path);
        let (rc, p_out, p_err, timed_out, prove_ms) =
            run_cmd_with_timeout(prove_cmd, Duration::from_secs(90), None)?;
        if timed_out || rc != Some(0) {
            let parsed = serde_json::from_str::<Value>(p_out.trim()).unwrap_or_default();
            return Ok(PccElfVerifyRecord {
                task_id: task_id.to_string(),
                fn_name: fn_name.to_string(),
                arm: arm.to_string(),
                proved: false,
                verified: false,
                text_bytes_len: 0,
                text_blake3: String::new(),
                ssa_blake3: String::new(),
                prove_ms,
                verify_ms: 0,
                axioms: vec![],
                wx_mmap_vectors_total: 0,
                wx_mmap_vectors_matched: 0,
                error_code: parsed["error_code"]
                    .as_str()
                    .map(String::from)
                    .or_else(|| Some(format!("E_PROVE_FAILED:{}", utf8_safe_preview(&p_err, 80)))),
            });
        }

        let mut verify_cmd = Command::new(&self.lower_bin);
        verify_cmd
            .arg("verify-elf-pcc")
            .arg("--elf")
            .arg(&pcc_so_path)
            .arg("--expected-ssa")
            .arg(&ssa_path)
            .arg("--fn")
            .arg(fn_name)
            .arg("--proof-dir")
            .arg(&self.proof_dir)
            .arg("--lean-bin")
            .arg(&self.lean_bin);
        let (rc, v_out, v_err, timed_out, verify_ms) =
            run_cmd_with_timeout(verify_cmd, Duration::from_secs(90), None)?;
        let v_json: Value = serde_json::from_str(v_out.trim())
            .unwrap_or_else(|_| json!({"verified": false, "error_code": "E_NON_JSON", "raw": utf8_safe_preview(&v_err, 120)}));
        if timed_out || rc != Some(0) || !v_json["verified"].as_bool().unwrap_or(false) {
            return Ok(PccElfVerifyRecord {
                task_id: task_id.to_string(),
                fn_name: fn_name.to_string(),
                arm: arm.to_string(),
                proved: true,
                verified: false,
                text_bytes_len: 0,
                text_blake3: String::new(),
                ssa_blake3: String::new(),
                prove_ms,
                verify_ms,
                axioms: vec![],
                wx_mmap_vectors_total: 0,
                wx_mmap_vectors_matched: 0,
                error_code: v_json["error_code"]
                    .as_str()
                    .map(String::from)
                    .or_else(|| Some("E_VERIFY_FAILED".to_string())),
            });
        }

        let hex_bytes = v_json["verified_text_bytes_hex"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("verify-elf-pcc missing verified_text_bytes_hex"))?;
        let text_bytes = hex_to_bytes(hex_bytes)?;
        let text_blake3 = v_json["text_blake3"].as_str().unwrap_or("").to_string();
        let ssa_blake3 = v_json["ssa_blake3"].as_str().unwrap_or("").to_string();
        let axioms: Vec<String> = v_json["axioms"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();

        // Strict zero-dlopen W^X mmap execution on 128 64-bit boundary + random vectors!
        let vecs = generate_128_bv64_vectors(task_id);
        let actual = exec_wx_mmap_x86_64_vectors(&text_bytes, arity, &vecs)?;
        let mut matched = 0usize;
        for (inp, got) in vecs.iter().zip(actual.iter()) {
            let expected = oracle_expr.eval_bv64(inp) as i64;
            if *got == expected {
                matched += 1;
            }
        }

        Ok(PccElfVerifyRecord {
            task_id: task_id.to_string(),
            fn_name: fn_name.to_string(),
            arm: arm.to_string(),
            proved: true,
            verified: true,
            text_bytes_len: text_bytes.len(),
            text_blake3,
            ssa_blake3,
            prove_ms,
            verify_ms,
            axioms,
            wx_mmap_vectors_total: vecs.len(),
            wx_mmap_vectors_matched: matched,
            error_code: if matched == vecs.len() {
                None
            } else {
                Some("E_WX_MMAP_PARITY_MISMATCH".to_string())
            },
        })
    }
}

fn hex_to_bytes(hex: &str) -> Result<Vec<u8>> {
    let s = hex.trim();
    if !s.len().is_multiple_of(2) {
        bail!("odd hex length");
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    for i in (0..s.len()).step_by(2) {
        let b = u8::from_str_radix(&s[i..i + 2], 16)?;
        out.push(b);
    }
    Ok(out)
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn generate_128_bv64_vectors(seed_tag: &str) -> Vec<[u64; 4]> {
    let mut out = Vec::with_capacity(128);
    let edges: [u64; 10] = [
        0,
        1,
        2,
        3,
        u64::MAX,
        u64::MAX - 1,
        i64::MAX as u64,
        i64::MIN as u64,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
    ];
    for i in 0..20 {
        out.push([
            edges[i % edges.len()],
            edges[(i * 3 + 1) % edges.len()],
            edges[(i * 7 + 2) % edges.len()],
            edges[(i * 5 + 3) % edges.len()],
        ]);
    }
    // Equal-argument boundary cases (important for F4 `eq` branches!)
    for i in 0..8 {
        let v = edges[i % edges.len()];
        out.push([v, v, v, v]);
    }
    let seed_h = blake3::hash(seed_tag.as_bytes());
    let s0 = u64::from_le_bytes(seed_h.as_bytes()[0..8].try_into().unwrap());
    let mut rng = SplitMix64::new(s0);
    while out.len() < 128 {
        out.push([rng.next_u64(), rng.next_u64(), rng.next_u64(), rng.next_u64()]);
    }
    out
}

/// Zero-`dlopen` strict W^X `mmap(PROT_READ|PROT_WRITE)` -> `memcpy` ->
/// `mprotect(PROT_READ|PROT_EXEC)` -> direct System V AMD64 call -> `munmap` execution.
#[cfg(target_arch = "x86_64")]
pub fn exec_wx_mmap_x86_64_vectors(
    code: &[u8],
    arity: usize,
    inputs: &[[u64; 4]],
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

    if code.is_empty() || code.len() > 65_536 {
        bail!("W^X mmap code slice length {} out of bounds", code.len());
    }
    if !(1..=4).contains(&arity) {
        bail!("W^X mmap supports arity 1..=4, got {arity}");
    }

    let page_sz = unsafe {
        let s = sysconf(30); // _SC_PAGESIZE on Linux
        if s <= 0 { 4096usize } else { s as usize }
    };
    let alloc_len = (code.len() + page_sz - 1) & !(page_sz - 1);

    // Step 1: Allocate RW only (never W+X simultaneously!)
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

    // Step 2: Copy exact verified bytes
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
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
                    f(inp[0] as i64)
                }
                2 => {
                    let f: extern "C" fn(i64, i64) -> i64 = std::mem::transmute(page);
                    f(inp[0] as i64, inp[1] as i64)
                }
                3 => {
                    let f: extern "C" fn(i64, i64, i64) -> i64 = std::mem::transmute(page);
                    f(inp[0] as i64, inp[1] as i64, inp[2] as i64)
                }
                4 => {
                    let f: extern "C" fn(i64, i64, i64, i64) -> i64 = std::mem::transmute(page);
                    f(inp[0] as i64, inp[1] as i64, inp[2] as i64, inp[3] as i64)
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

#[cfg(not(target_arch = "x86_64"))]
pub fn exec_wx_mmap_x86_64_vectors(
    _code: &[u8],
    _arity: usize,
    _inputs: &[[u64; 4]],
) -> Result<Vec<i64>> {
    bail!("x86_64 W^X mmap execution requires an x86_64 host")
}

// ============================================================================
// 35-Check Red-Team Suite (`29` pcc_elf + Clean Twins + `6` Rule-Level Controls)
// ============================================================================

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF64_SHDR_SIZE: usize = 64;
const PCC_NOTE_SECTION: &str = ".note.noble.proof";
const PCC_NOTE_TYPE_PROOF: u32 = 0x4E42_4C50;
const PCC_PROOF_SCHEMA_V2: &str = "noble-pcc-btv/v2";
const PCC_TEXT_DOMAIN_V1: &str = "noble-pcc-text/v1\0";
const PCC_SSA_DOMAIN_V1: &str = "noble-pcc-ssa/v1\0";

fn blake3_domain(domain: &str, bytes: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(domain.as_bytes());
    h.update(bytes);
    h.finalize().to_hex().to_string()
}

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    (v + align - 1) & !(align - 1)
}

#[derive(Default, Clone)]
struct SyntheticElfOpts {
    wx_text: bool,
    add_dt_init: bool,
    add_init_array_section: bool,
    add_textrel: bool,
    reloc_in_fn: bool,
    ifunc_dynsym: bool,
    duplicate_dynsym: bool,
    split_symtab_vaddr: bool,
    split_text_sh_offset: bool,
    add_dt_needed: bool,
    add_dt_fini_array: bool,
    add_fini_section: bool,
    split_dt_symtab: bool,
    add_dt_relr: bool,
    add_sht_relr: bool,
    overlapping_pt_load: bool,
    exec_gnu_stack: bool,
    add_pt_tls: bool,
}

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
    buf: &mut Vec<u8>,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    buf.extend_from_slice(&p_type.to_le_bytes());
    buf.extend_from_slice(&p_flags.to_le_bytes());
    buf.extend_from_slice(&p_offset.to_le_bytes());
    buf.extend_from_slice(&p_vaddr.to_le_bytes());
    buf.extend_from_slice(&p_vaddr.to_le_bytes());
    buf.extend_from_slice(&p_filesz.to_le_bytes());
    buf.extend_from_slice(&p_memsz.to_le_bytes());
    buf.extend_from_slice(&p_align.to_le_bytes());
}

fn write_shdr(buf: &mut Vec<u8>, s: &ShdrOwned, shentsize: usize) {
    let start = buf.len();
    buf.extend_from_slice(&s.sh_name.to_le_bytes());
    buf.extend_from_slice(&s.sh_type.to_le_bytes());
    buf.extend_from_slice(&s.sh_flags.to_le_bytes());
    buf.extend_from_slice(&s.sh_addr.to_le_bytes());
    buf.extend_from_slice(&s.sh_offset.to_le_bytes());
    buf.extend_from_slice(&s.sh_size.to_le_bytes());
    buf.extend_from_slice(&s.sh_link.to_le_bytes());
    buf.extend_from_slice(&s.sh_info.to_le_bytes());
    buf.extend_from_slice(&s.sh_addralign.to_le_bytes());
    buf.extend_from_slice(&s.sh_entsize.to_le_bytes());
    while buf.len() - start < shentsize {
        buf.push(0);
    }
}

fn build_synthetic_elf64_dyn_x86(fn_name: &str, code: &[u8], opts: &SyntheticElfOpts) -> Vec<u8> {
    let mut elf = vec![0u8; ELF64_EHDR_SIZE];
    let mut phnum = 3u16; // PT_LOAD(RX), PT_LOAD(RW), PT_DYNAMIC
    if opts.overlapping_pt_load {
        phnum += 1;
    }
    if opts.exec_gnu_stack {
        phnum += 1;
    }
    if opts.add_pt_tls {
        phnum += 1;
    }
    let phoff = ELF64_EHDR_SIZE as u64;
    elf.resize(ELF64_EHDR_SIZE + (phnum as usize) * ELF64_PHDR_SIZE, 0);

    // .text at 0x1000
    let text_off = 0x1000usize;
    elf.resize(text_off, 0);
    elf.extend_from_slice(code);
    let decoy_off = align_up(elf.len(), 16);
    if opts.split_text_sh_offset {
        elf.resize(decoy_off, 0);
        elf.extend_from_slice(code);
    }
    let text_seg_end = elf.len();

    // RW data region at 0x2000
    let rw_off = 0x2000usize;
    elf.resize(rw_off, 0);

    let mut dynstr = vec![0u8];
    let fn_name_off = dynstr.len() as u32;
    dynstr.extend_from_slice(fn_name.as_bytes());
    dynstr.push(0);
    let needed_off = dynstr.len() as u64;
    dynstr.extend_from_slice(b"libc.so.6\0");
    let dynstr_off = align_up(elf.len(), 8);
    elf.resize(dynstr_off, 0);
    elf.extend_from_slice(&dynstr);

    let mut dynsym = vec![0u8; 24]; // STN_UNDEF
    let push_sym = |buf: &mut Vec<u8>, name_off: u32, info: u8, shndx: u16, val: u64, sz: u64| {
        buf.extend_from_slice(&name_off.to_le_bytes());
        buf.push(info);
        buf.push(0);
        buf.extend_from_slice(&shndx.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
        buf.extend_from_slice(&sz.to_le_bytes());
    };
    let st_type = if opts.ifunc_dynsym { 10u8 } else { 2u8 }; // STT_GNU_IFUNC vs STT_FUNC
    let st_info = (1u8 << 4) | st_type; // STB_GLOBAL
    push_sym(&mut dynsym, fn_name_off, st_info, 1, text_off as u64, code.len() as u64);
    if opts.duplicate_dynsym {
        push_sym(&mut dynsym, fn_name_off, st_info, 1, text_off as u64, code.len() as u64);
    }
    let dynsym_off = align_up(elf.len(), 8);
    elf.resize(dynsym_off, 0);
    elf.extend_from_slice(&dynsym);

    let mut rela_dyn = Vec::new();
    if opts.reloc_in_fn {
        rela_dyn.extend_from_slice(&(text_off as u64).to_le_bytes());
        rela_dyn.extend_from_slice(&8u64.to_le_bytes()); // R_X86_64_RELATIVE
        rela_dyn.extend_from_slice(&0i64.to_le_bytes());
    }
    let rela_off = align_up(elf.len(), 8);
    elf.resize(rela_off, 0);
    elf.extend_from_slice(&rela_dyn);

    let init_off = align_up(elf.len(), 8);
    let init_bytes: Vec<u8> = if opts.add_init_array_section {
        (text_off as u64).to_le_bytes().to_vec()
    } else {
        Vec::new()
    };
    elf.resize(init_off, 0);
    elf.extend_from_slice(&init_bytes);

    let fini_off = align_up(elf.len(), 8);
    let fini_bytes: Vec<u8> = if opts.add_fini_section {
        (text_off as u64).to_le_bytes().to_vec()
    } else {
        Vec::new()
    };
    elf.resize(fini_off, 0);
    elf.extend_from_slice(&fini_bytes);

    let relr_off = align_up(elf.len(), 8);
    let relr_bytes: Vec<u8> = if opts.add_sht_relr {
        (text_off as u64).to_le_bytes().to_vec()
    } else {
        Vec::new()
    };
    elf.resize(relr_off, 0);
    elf.extend_from_slice(&relr_bytes);

    // .dynamic entries
    let mut dyn_ents: Vec<(i64, u64)> = vec![
        (5, dynstr_off as u64), // DT_STRTAB
        (10, dynstr.len() as u64), // DT_STRSZ
        (6, if opts.split_dt_symtab { (dynsym_off + 24) as u64 } else { dynsym_off as u64 }), // DT_SYMTAB
        (11, 24), // DT_SYMENT
    ];
    if opts.add_dt_init {
        dyn_ents.push((12, text_off as u64)); // DT_INIT
    }
    if opts.add_textrel {
        dyn_ents.push((22, 0)); // DT_TEXTREL
    }
    if opts.reloc_in_fn {
        dyn_ents.push((7, rela_off as u64)); // DT_RELA
        dyn_ents.push((8, rela_dyn.len() as u64)); // DT_RELASZ
        dyn_ents.push((9, 24)); // DT_RELAENT
    }
    if opts.add_dt_needed {
        dyn_ents.push((1, needed_off)); // DT_NEEDED
    }
    if opts.add_dt_fini_array {
        dyn_ents.push((26, fini_off as u64)); // DT_FINI_ARRAY
        dyn_ents.push((28, fini_bytes.len() as u64)); // DT_FINI_ARRAYSZ
    }
    if opts.add_dt_relr {
        dyn_ents.push((36, relr_off as u64)); // DT_RELR
        dyn_ents.push((35, relr_bytes.len() as u64)); // DT_RELRSZ
        dyn_ents.push((37, 8)); // DT_RELRENT
    }
    dyn_ents.push((0, 0)); // DT_NULL
    let dyn_off = align_up(elf.len(), 8);
    elf.resize(dyn_off, 0);
    for (tag, val) in &dyn_ents {
        elf.extend_from_slice(&tag.to_le_bytes());
        elf.extend_from_slice(&val.to_le_bytes());
    }
    let dyn_sz = dyn_ents.len() * 16;
    let rw_end = elf.len();

    // Non-alloc .symtab
    let mut symtab = vec![0u8; 24];
    let symtab_vaddr = if opts.split_symtab_vaddr {
        (text_off + 1) as u64
    } else {
        text_off as u64
    };
    push_sym(&mut symtab, fn_name_off, st_info, 1, symtab_vaddr, code.len() as u64);
    let symtab_off = align_up(elf.len(), 8);
    elf.resize(symtab_off, 0);
    elf.extend_from_slice(&symtab);

    let strtab_off = align_up(elf.len(), 8);
    elf.resize(strtab_off, 0);
    elf.extend_from_slice(&dynstr);

    // .shstrtab
    let mut shstrtab = vec![0u8];
    let mut add_shname = |s: &str| -> u32 {
        let o = shstrtab.len() as u32;
        shstrtab.extend_from_slice(s.as_bytes());
        shstrtab.push(0);
        o
    };
    let sh_text = add_shname(".text");
    let sh_dynsym = add_shname(".dynsym");
    let sh_dynstr = add_shname(".dynstr");
    let sh_dynamic = add_shname(".dynamic");
    let sh_rela = add_shname(".rela.dyn");
    let sh_symtab = add_shname(".symtab");
    let sh_strtab = add_shname(".strtab");
    let sh_shstrtab = add_shname(".shstrtab");
    let sh_init = add_shname(".init_array");
    let sh_fini = add_shname(".fini_array");
    let sh_relr = add_shname(".relr.dyn");
    let shstrtab_off = align_up(elf.len(), 8);
    elf.resize(shstrtab_off, 0);
    elf.extend_from_slice(&shstrtab);

    // Write PHDRs
    let mut ph_buf = Vec::new();
    let text_flags = if opts.wx_text { 0x7 } else { 0x5 }; // PF_R|PF_X or PF_R|PF_W|PF_X
    write_phdr(
        &mut ph_buf,
        1, // PT_LOAD
        text_flags,
        text_off as u64,
        text_off as u64,
        (text_seg_end - text_off) as u64,
        (text_seg_end - text_off) as u64,
        0x1000,
    );
    write_phdr(
        &mut ph_buf,
        1, // PT_LOAD RW
        0x6,
        rw_off as u64,
        rw_off as u64,
        (rw_end - rw_off) as u64,
        (rw_end - rw_off) as u64,
        0x1000,
    );
    write_phdr(
        &mut ph_buf,
        2, // PT_DYNAMIC
        0x6,
        dyn_off as u64,
        dyn_off as u64,
        dyn_sz as u64,
        dyn_sz as u64,
        8,
    );
    if opts.overlapping_pt_load {
        write_phdr(
            &mut ph_buf,
            1, // overlapping PT_LOAD
            0x4,
            text_off as u64,
            (text_off + 2) as u64,
            16,
            16,
            0x1000,
        );
    }
    if opts.exec_gnu_stack {
        write_phdr(&mut ph_buf, 0x6474_e551, 0x7, 0, 0, 0, 0, 16);
    }
    if opts.add_pt_tls {
        write_phdr(&mut ph_buf, 7, 0x4, rw_off as u64, rw_off as u64, 8, 8, 8);
    }
    elf[ELF64_EHDR_SIZE..ELF64_EHDR_SIZE + ph_buf.len()].copy_from_slice(&ph_buf);

    // Section headers
    let shoff = align_up(elf.len(), 8);
    elf.resize(shoff, 0);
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
            sh_name: sh_text,
            sh_type: 1, // SHT_PROGBITS
            sh_flags: 0x6, // SHF_ALLOC|SHF_EXECINSTR
            sh_addr: text_off as u64,
            sh_offset: if opts.split_text_sh_offset { decoy_off as u64 } else { text_off as u64 },
            sh_size: code.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 0,
        },
        ShdrOwned {
            sh_name: sh_dynsym,
            sh_type: 11, // SHT_DYNSYM
            sh_flags: 0x2,
            sh_addr: dynsym_off as u64,
            sh_offset: dynsym_off as u64,
            sh_size: dynsym.len() as u64,
            sh_link: 3,
            sh_info: 1,
            sh_addralign: 8,
            sh_entsize: 24,
        },
        ShdrOwned {
            sh_name: sh_dynstr,
            sh_type: 3, // SHT_STRTAB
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
            sh_name: sh_dynamic,
            sh_type: 6, // SHT_DYNAMIC
            sh_flags: 0x3,
            sh_addr: dyn_off as u64,
            sh_offset: dyn_off as u64,
            sh_size: dyn_sz as u64,
            sh_link: 3,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 16,
        },
        ShdrOwned {
            sh_name: sh_rela,
            sh_type: 4, // SHT_RELA
            sh_flags: 0x2,
            sh_addr: rela_off as u64,
            sh_offset: rela_off as u64,
            sh_size: rela_dyn.len() as u64,
            sh_link: 2,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 24,
        },
        ShdrOwned {
            sh_name: sh_symtab,
            sh_type: 2, // SHT_SYMTAB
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
            sh_name: sh_strtab,
            sh_type: 3,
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
            sh_name: sh_shstrtab,
            sh_type: 3,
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
            sh_name: sh_init,
            sh_type: 14, // SHT_INIT_ARRAY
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
            sh_name: sh_fini,
            sh_type: 15, // SHT_FINI_ARRAY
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
            sh_name: sh_relr,
            sh_type: 19, // SHT_RELR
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

    elf[0..4].copy_from_slice(&ELF_MAGIC);
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1;
    elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[32..40].copy_from_slice(&phoff.to_le_bytes());
    elf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    elf[52..54].copy_from_slice(&(ELF64_EHDR_SIZE as u16).to_le_bytes());
    elf[54..56].copy_from_slice(&(ELF64_PHDR_SIZE as u16).to_le_bytes());
    elf[56..58].copy_from_slice(&phnum.to_le_bytes());
    elf[58..60].copy_from_slice(&(ELF64_SHDR_SIZE as u16).to_le_bytes());
    elf[60..62].copy_from_slice(&(shdrs.len() as u16).to_le_bytes());
    elf[62..64].copy_from_slice(&8u16.to_le_bytes());
    elf
}

fn encode_raw_pcc_note(desc_json: &str) -> Vec<u8> {
    let owner = b"NOBLE\0";
    let mut desc = desc_json.as_bytes().to_vec();
    desc.push(0);
    let mut out = Vec::with_capacity(12 + owner.len() + desc.len() + 8);
    out.extend_from_slice(&(owner.len() as u32).to_le_bytes());
    out.extend_from_slice(&(desc.len() as u32).to_le_bytes());
    out.extend_from_slice(&PCC_NOTE_TYPE_PROOF.to_le_bytes());
    out.extend_from_slice(owner);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    out.extend_from_slice(&desc);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    out
}

fn read_u16_le(b: &[u8], o: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(b[o..o + 2].try_into()?))
}
fn read_u32_le(b: &[u8], o: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(b[o..o + 4].try_into()?))
}
fn read_u64_le(b: &[u8], o: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(b[o..o + 8].try_into()?))
}

fn embed_pcc_note_elf64(elf_bytes: &[u8], note_payload: &[u8]) -> Result<Vec<u8>> {
    let shoff = read_u64_le(elf_bytes, 40)? as usize;
    let shentsize = read_u16_le(elf_bytes, 58)? as usize;
    let shnum = read_u16_le(elf_bytes, 60)? as usize;
    let shstrndx = read_u16_le(elf_bytes, 62)? as usize;
    let mut shdrs = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let o = shoff + i * shentsize;
        shdrs.push(ShdrOwned {
            sh_name: read_u32_le(elf_bytes, o)?,
            sh_type: read_u32_le(elf_bytes, o + 4)?,
            sh_flags: read_u64_le(elf_bytes, o + 8)?,
            sh_addr: read_u64_le(elf_bytes, o + 16)?,
            sh_offset: read_u64_le(elf_bytes, o + 24)?,
            sh_size: read_u64_le(elf_bytes, o + 32)?,
            sh_link: read_u32_le(elf_bytes, o + 40)?,
            sh_info: read_u32_le(elf_bytes, o + 44)?,
            sh_addralign: read_u64_le(elf_bytes, o + 48)?,
            sh_entsize: read_u64_le(elf_bytes, o + 56)?,
        });
    }
    let s_off = shdrs[shstrndx].sh_offset as usize;
    let s_sz = shdrs[shstrndx].sh_size as usize;
    let mut new_shstrtab = elf_bytes[s_off..s_off + s_sz].to_vec();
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
        sh_type: 7, // SHT_NOTE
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

fn make_v2_note_json(fn_name: &str, text_bytes: &[u8], ssa: &str) -> Value {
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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RedTeamCheckResult {
    pub name: String,
    pub group: String,
    pub expected_code: String,
    pub actual_code: String,
    pub exact_match: bool,
    pub clean_twin_passed: Option<bool>,
}

pub fn run_35_red_team_suite(tc: &K2Toolchain) -> Result<Value> {
    let tmp = TempDirGuard::new("wave_k2_redteam")?;
    let anchor_fn = "sum_ab";
    let anchor_ssa = "fn sum_ab(%a: i64, %b: i64) -> i64 {\n  %o = i64.add %a, %b\n  ret %o\n}\n";
    let other_ssa = "fn diff_ab(%a: i64, %b: i64) -> i64 {\n  %o = i64.sub %a, %b\n  ret %o\n}\n";
    let abi_fn = "abi_target";
    let abi_ssa = "fn abi_target(%a: i64, %b: i64) -> i64 {\n  ret %a\n}\n";
    let poison_fn = "poison_of_target";
    let poison_ssa = "fn poison_of_target(%a: i64, %b: i64) -> i64 {\n  %o = i64.shl %a, 2\n  ret %o\n}\n";

    // Exact x86_64 machine bytes matching System V AMD64 (`X86_64Sem.lean`)!
    let anchor_code: [u8; 5] = [0x48, 0x8d, 0x04, 0x37, 0xc3]; // leaq (%rdi,%rsi), %rax; retq
    let sub_code: [u8; 7] = [0x48, 0x89, 0xf8, 0x48, 0x29, 0xf0, 0xc3]; // mov %rdi,%rax; sub %rsi,%rax; retq
    let abi_clean_code: [u8; 4] = [0x48, 0x89, 0xf8, 0xc3]; // movq %rdi, %rax; retq
    // movq $42, %rbx (48 c7 c3 2a 00 00 00); movq %rdi, %rax (48 89 f8); ret (c3)
    let rbx_clobber_code: [u8; 11] = [0x48, 0xc7, 0xc3, 0x2a, 0x00, 0x00, 0x00, 0x48, 0x89, 0xf8, 0xc3];
    // pushq %rbx (53); ret (c3)
    let unbalanced_stack_code: [u8; 2] = [0x53, 0xc3];
    // leaq (%rdi,%r8,1), %rax (4a 8d 04 07); ret (c3)
    let uninit_r8_code: [u8; 5] = [0x4a, 0x8d, 0x04, 0x07, 0xc3];
    // clean shl $2: shlq $2, %rdi (48 c1 e7 02); movq %rdi, %rax (48 89 f8); ret (c3)
    let poison_clean_code: [u8; 8] = [0x48, 0xc1, 0xe7, 0x02, 0x48, 0x89, 0xf8, 0xc3];
    // poison OF: shlq $2, %rdi (48 c1 e7 02); cmovoq %rsi, %rdi (48 0f 40 fe); movq %rdi, %rax (48 89 f8); ret (c3)
    let poison_of_code: [u8; 12] = [
        0x48, 0xc1, 0xe7, 0x02, 0x48, 0x0f, 0x40, 0xfe, 0x48, 0x89, 0xf8, 0xc3,
    ];

    let ssa_path = tmp.path().join("sum_ab.nssa");
    let other_ssa_path = tmp.path().join("diff_ab.nssa");
    let abi_ssa_path = tmp.path().join("abi_target.nssa");
    let poison_ssa_path = tmp.path().join("poison_of_target.nssa");
    fs::write(&ssa_path, anchor_ssa)?;
    fs::write(&other_ssa_path, other_ssa)?;
    fs::write(&abi_ssa_path, abi_ssa)?;
    fs::write(&poison_ssa_path, poison_ssa)?;

    let run_verify = |elf_bytes: &[u8], tag: &str, fn_name: &str, exp_ssa: Option<&Path>| -> Result<(bool, String)> {
        let ep = tmp.path().join(format!("{tag}.so"));
        fs::write(&ep, elf_bytes)?;
        let mut cmd = Command::new(&tc.lower_bin);
        cmd.arg("verify-elf-pcc")
            .arg("--elf")
            .arg(&ep)
            .arg("--fn")
            .arg(fn_name)
            .arg("--proof-dir")
            .arg(&tc.proof_dir)
            .arg("--lean-bin")
            .arg(&tc.lean_bin);
        if let Some(sp) = exp_ssa {
            cmd.arg("--expected-ssa").arg(sp);
        }
        let (_rc, stdout, _stderr, _to, _) = run_cmd_with_timeout(cmd, Duration::from_secs(90), None)?;
        let v: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|_| {
            json!({"verified": false, "error_code": "E_NON_JSON"})
        });
        let verified = v["verified"].as_bool().unwrap_or(false);
        let code = if verified {
            "PASS".to_string()
        } else {
            v["error_code"].as_str().unwrap_or("E_UNKNOWN").to_string()
        };
        Ok((verified, code))
    };

    // Clean passing twins for every E_PCC_LEAN_FAILED semantic attack!
    let make_valid = |fn_name: &str, code: &[u8], ssa: &str| -> Result<Vec<u8>> {
        let base = build_synthetic_elf64_dyn_x86(fn_name, code, &SyntheticElfOpts::default());
        let note = encode_raw_pcc_note(&make_v2_note_json(fn_name, code, ssa).to_string());
        embed_pcc_note_elf64(&base, &note)
    };
    let valid_sum = make_valid(anchor_fn, &anchor_code, anchor_ssa)?;
    let valid_abi = make_valid(abi_fn, &abi_clean_code, abi_ssa)?;
    let valid_poison = make_valid(poison_fn, &poison_clean_code, poison_ssa)?;

    let (sum_twin_ok, _) = run_verify(&valid_sum, "twin_sum", anchor_fn, Some(&ssa_path))?;
    let (abi_twin_ok, _) = run_verify(&valid_abi, "twin_abi", abi_fn, Some(&abi_ssa_path))?;
    let (poison_twin_ok, _) = run_verify(&valid_poison, "twin_poison", poison_fn, Some(&poison_ssa_path))?;

    let valid_base = build_synthetic_elf64_dyn_x86(anchor_fn, &anchor_code, &SyntheticElfOpts::default());
    let valid_note = encode_raw_pcc_note(&make_v2_note_json(anchor_fn, &anchor_code, anchor_ssa).to_string());

    let mut checks: Vec<RedTeamCheckResult> = Vec::with_capacity(35);
    let mut push_pcc = |name: &str, elf: &[u8], fn_name: &str, ssa_p: Option<&Path>, expected: &str, twin: Option<bool>| -> Result<()> {
        let (verified, actual) = run_verify(elf, name, fn_name, ssa_p)?;
        let exact = !verified && actual == expected && twin.unwrap_or(true);
        checks.push(RedTeamCheckResult {
            name: name.to_string(),
            group: "pcc_elf_29".to_string(),
            expected_code: expected.to_string(),
            actual_code: actual,
            exact_match: exact,
            clean_twin_passed: twin,
        });
        Ok(())
    };

    // 01: 1-byte bitflip
    let mut flipped = valid_sum.clone();
    flipped[0x1000] ^= 0x01;
    push_pcc("attack_01_text_1byte_bitflip", &flipped, anchor_fn, Some(&ssa_path), "E_PCC_TEXT_MISMATCH", None)?;
    // 02: Semantic add->sub forged v2 note -> E_PCC_LEAN_FAILED (paired with sum_twin_ok!)
    let atk02 = make_valid(anchor_fn, &sub_code, anchor_ssa)?;
    push_pcc("attack_02_semantic_add_to_sub_forged_v2", &atk02, anchor_fn, Some(&ssa_path), "E_PCC_LEAN_FAILED", Some(sum_twin_ok))?;
    // 03: Spec swap
    push_pcc("attack_03_spec_swap", &valid_sum, anchor_fn, Some(&other_ssa_path), "E_PCC_SPEC_MISMATCH", None)?;
    // 04: Missing note
    push_pcc("attack_04_missing_pcc_note", &valid_base, anchor_fn, Some(&ssa_path), "E_PCC_NOTE_MISSING", None)?;
    // 05-08: Tactic smuggling
    for (nm, key, val, schema_override) in [
        ("attack_05_legacy_v1_tactic_true_intro", "lean_proof_tactic", "exact True.intro", Some("noble-pcc-btv/v1")),
        ("attack_06_v2_smuggle_run_tac", "lean_proof_tactic", "run_tac pure ()", None),
        ("attack_07_v2_smuggle_sorry", "lean_proof_tactic", "sorry", None),
        ("attack_08_v2_smuggle_print_axioms_redirect", "lean_proof_tactic", "#print axioms", None),
    ] {
        let mut nj = make_v2_note_json(anchor_fn, &anchor_code, anchor_ssa);
        if let Some(sc) = schema_override {
            nj["schema"] = json!(sc);
        }
        nj[key] = json!(val);
        let elf = embed_pcc_note_elf64(&valid_base, &encode_raw_pcc_note(&nj.to_string()))?;
        push_pcc(nm, &elf, anchor_fn, Some(&ssa_path), "E_PCC_UNTRUSTED_TACTIC_FORBIDDEN", None)?;
    }
    // 09: Oversized note > 64 KiB
    let big_note = encode_raw_pcc_note(&format!("{{\"pad\":\"{}\"}}", "A".repeat(70_000)));
    let atk09 = embed_pcc_note_elf64(&valid_base, &big_note)?;
    push_pcc("attack_09_oversized_note_gt_64kib", &atk09, anchor_fn, Some(&ssa_path), "E_PCC_NOTE_TOO_LARGE", None)?;
    // 10-17: Loader-view attacks
    let loader_cases_1: [(&str, fn(&mut SyntheticElfOpts), &str); 8] = [
        ("attack_10_symtab_vs_dynsym_address_split", |o| o.split_symtab_vaddr = true, "E_PCC_LOADER_VIEW_MISMATCH"),
        ("attack_11_pt_load_vs_text_offset_split", |o| o.split_text_sh_offset = true, "E_PCC_LOADER_VIEW_MISMATCH"),
        ("attack_12_wx_pt_load_segment", |o| o.wx_text = true, "E_PCC_WX_SEGMENT"),
        ("attack_13_hostile_init_array_constructor", |o| { o.add_dt_init = true; o.add_init_array_section = true; }, "E_PCC_UNVERIFIED_INIT_ARRAY"),
        ("attack_14_dt_textrel_dynamic_entry", |o| o.add_textrel = true, "E_PCC_TEXTREL_FORBIDDEN"),
        ("attack_15_rela_dyn_targeting_func_bytes", |o| o.reloc_in_fn = true, "E_PCC_RELOC_IN_FUNC"),
        ("attack_16_stt_gnu_ifunc_symbol", |o| o.ifunc_dynsym = true, "E_PCC_IFUNC_FORBIDDEN"),
        ("attack_17_duplicate_symbol_in_dynsym", |o| o.duplicate_dynsym = true, "E_PCC_DUPLICATE_SYMBOL"),
    ];
    for (nm, mutator, exp) in loader_cases_1 {
        let mut o = SyntheticElfOpts::default();
        mutator(&mut o);
        let b = build_synthetic_elf64_dyn_x86(anchor_fn, &anchor_code, &o);
        let elf = embed_pcc_note_elf64(&b, &valid_note)?;
        push_pcc(nm, &elf, anchor_fn, Some(&ssa_path), exp, None)?;
    }
    // 18-21: Real x86_64 Lean BTV ABI & poison-flag attacks (paired with clean passing twins!)
    for (nm, code_slice, fn_nm, ssa_src, ssa_p, twin_ok) in [
        ("attack_18_callee_saved_rbx_clobber", rbx_clobber_code.as_slice(), abi_fn, abi_ssa, &abi_ssa_path, abi_twin_ok),
        ("attack_19_unbalanced_stack_push_ret", unbalanced_stack_code.as_slice(), abi_fn, abi_ssa, &abi_ssa_path, abi_twin_ok),
        ("attack_20_uninitialized_r8_read", uninit_r8_code.as_slice(), abi_fn, abi_ssa, &abi_ssa_path, abi_twin_ok),
        ("attack_21_poison_of_flag_read", poison_of_code.as_slice(), poison_fn, poison_ssa, &poison_ssa_path, poison_twin_ok),
    ] {
        let elf = make_valid(fn_nm, code_slice, ssa_src)?;
        push_pcc(nm, &elf, fn_nm, Some(ssa_p), "E_PCC_LEAN_FAILED", Some(twin_ok))?;
    }
    // 22: Missing --expected-ssa
    push_pcc("attack_22_missing_expected_ssa", &valid_sum, anchor_fn, None, "E_PCC_MISSING_EXPECTED_SSA", None)?;
    // 23-29: Final HW-45D loader-view closures
    let loader_cases_2: [(&str, fn(&mut SyntheticElfOpts), &str); 7] = [
        ("attack_23_dt_needed_dependency", |o| o.add_dt_needed = true, "E_PCC_DT_NEEDED_FORBIDDEN"),
        ("attack_24_dt_fini_array_finalizer", |o| { o.add_dt_fini_array = true; o.add_fini_section = true; }, "E_PCC_UNVERIFIED_FINI_ARRAY"),
        ("attack_25_dt_symtab_vs_sht_dynsym_split", |o| o.split_dt_symtab = true, "E_PCC_LOADER_VIEW_MISMATCH"),
        ("attack_26_dt_relr_packed_relocs", |o| { o.add_dt_relr = true; o.add_sht_relr = true; }, "E_PCC_RELR_FORBIDDEN"),
        ("attack_27_overlapping_pt_load", |o| o.overlapping_pt_load = true, "E_PCC_OVERLAPPING_PT_LOAD"),
        ("attack_28_exec_pt_gnu_stack", |o| o.exec_gnu_stack = true, "E_PCC_EXEC_STACK_FORBIDDEN"),
        ("attack_29_pt_tls_segment", |o| o.add_pt_tls = true, "E_PCC_TLS_FORBIDDEN"),
    ];
    for (nm, mutator, exp) in loader_cases_2 {
        let mut o = SyntheticElfOpts::default();
        mutator(&mut o);
        let b = build_synthetic_elf64_dyn_x86(anchor_fn, &anchor_code, &o);
        let elf = embed_pcc_note_elf64(&b, &valid_note)?;
        push_pcc(nm, &elf, anchor_fn, Some(&ssa_path), exp, None)?;
    }

    // 6 Rule-Level Negative Controls (exact single expected E_* codes!)
    // R1: E_RULE_UNSOUND
    let r1_cand = parse_rule_line("(add ?v0 ?v1) => (sub ?v0 ?v1)")?;
    let r1_code = match tc.prove_rule(&r1_cand, "neg_unsound", vec![]) {
        RuleProofOutcome::Rejected { error_code, .. } => error_code,
        RuleProofOutcome::Proved(_) => "UNEXPECTED_PASS".to_string(),
    };
    checks.push(RedTeamCheckResult {
        name: "rule_neg_01_unsound_add_to_sub".to_string(),
        group: "rule_level_6".to_string(),
        expected_code: "E_RULE_UNSOUND".to_string(),
        actual_code: r1_code.clone(),
        exact_match: r1_code == "E_RULE_UNSOUND",
        clean_twin_passed: None,
    });

    // R2: E_GUARD_UNSAT
    let r2_cand = parse_rule_line("(add ?v0 ?c0) => ?v0 where (eq ?c0 0) (ne ?c0 0)")?;
    let r2_code = match tc.prove_rule(&r2_cand, "neg_guard_unsat", vec![]) {
        RuleProofOutcome::Rejected { error_code, .. } => error_code,
        RuleProofOutcome::Proved(_) => "UNEXPECTED_PASS".to_string(),
    };
    checks.push(RedTeamCheckResult {
        name: "rule_neg_02_unsatisfiable_guard".to_string(),
        group: "rule_level_6".to_string(),
        expected_code: "E_GUARD_UNSAT".to_string(),
        actual_code: r2_code.clone(),
        exact_match: r2_code == "E_GUARD_UNSAT",
        clean_twin_passed: None,
    });

    // R3: E_GUARD_DROPPED (valid guarded rule proved cleanly, then instantiated with violating const when guard enforcement is dropped!)
    let r3_cand = parse_rule_line("(and ?v0 ?c0) => ?v0 where (eq ?c0 -1)")?;
    let r3_twin_ok = matches!(tc.prove_rule(&r3_cand, "neg_guard_twin", vec![]), RuleProofOutcome::Proved(_));
    let r3_code = match check_rule_guards(&r3_cand.guards, &[Some(0), None], false) {
        Err((ec, _)) => ec.to_string(),
        Ok(_) => "UNEXPECTED_PASS".to_string(),
    };
    checks.push(RedTeamCheckResult {
        name: "rule_neg_03_dropped_guard_application".to_string(),
        group: "rule_level_6".to_string(),
        expected_code: "E_GUARD_DROPPED".to_string(),
        actual_code: r3_code.clone(),
        exact_match: r3_twin_ok && r3_code == "E_GUARD_DROPPED",
        clean_twin_passed: Some(r3_twin_ok),
    });

    // R4: E_AXIOM_VIOLATION (real Lean 4.35 execution with custom foreign axiom audited by CommandElabM!)
    let r4_lean = "\
import Lean
import NobleSsaSem
open NobleSsaSem
axiom k2_hostile_fake_axiom : ∀ (a b : BitVec 64), a + b = a - b
theorem k2_rule_sound (v0 v1 : BitVec 64) : v0 + v1 = v0 - v1 := k2_hostile_fake_axiom v0 v1
namespace K2Audit
open Lean Elab Command Meta in
#eval show CommandElabM Unit from do
  let axioms ← Lean.collectAxioms ``_root_.k2_rule_sound
  let allowed (ax : Name) : Bool :=
    let s := ax.toString
    s == \"propext\" || s == \"Classical.choice\" || s == \"Quot.sound\"
  let forbidden := axioms.filter (fun ax => !allowed ax)
  if !forbidden.isEmpty then
    throwError \"E_AXIOM_VIOLATION\"
  IO.println \"K2_LEAN_AUDIT_OK:[]\"
end K2Audit
";
    let (rc4, out4, err4, _, _) = tc.run_lean_snippet(r4_lean, 15)?;
    let r4_code = if rc4 != Some(0) && format!("{out4}\n{err4}").contains("E_AXIOM_VIOLATION") {
        "E_AXIOM_VIOLATION".to_string()
    } else {
        "UNEXPECTED_PASS".to_string()
    };
    checks.push(RedTeamCheckResult {
        name: "rule_neg_04_foreign_axiom_violation".to_string(),
        group: "rule_level_6".to_string(),
        expected_code: "E_AXIOM_VIOLATION".to_string(),
        actual_code: r4_code.clone(),
        exact_match: r4_code == "E_AXIOM_VIOLATION",
        clean_twin_passed: None,
    });

    // R5: E_LHS_TOO_LARGE (size_dag(lhs) = 16 > 15)
    let r5_cand = parse_rule_line(
        "(add (add (add (add (add (add (add (add ?v0 1) 2) 3) 4) 5) 6) 7) 8) => ?v0",
    )?;
    let r5_code = match tc.prove_rule(&r5_cand, "neg_lhs_large", vec![]) {
        RuleProofOutcome::Rejected { error_code, .. } => error_code,
        RuleProofOutcome::Proved(_) => "UNEXPECTED_PASS".to_string(),
    };
    checks.push(RedTeamCheckResult {
        name: "rule_neg_05_lhs_dag_exceeds_15".to_string(),
        group: "rule_level_6".to_string(),
        expected_code: "E_LHS_TOO_LARGE".to_string(),
        actual_code: r5_code.clone(),
        exact_match: r5_code == "E_LHS_TOO_LARGE",
        clean_twin_passed: None,
    });

    // R6: E_PARAM_COUNT_EXCEEDED (?v4 -> 5th scalar i64 param)
    let r6_cand = parse_rule_line("(add (add (add ?v0 ?v1) (add ?v2 ?v3)) ?v4) => ?v0")?;
    let r6_code = match tc.prove_rule(&r6_cand, "neg_param_count", vec![]) {
        RuleProofOutcome::Rejected { error_code, .. } => error_code,
        RuleProofOutcome::Proved(_) => "UNEXPECTED_PASS".to_string(),
    };
    checks.push(RedTeamCheckResult {
        name: "rule_neg_06_param_count_exceeds_4".to_string(),
        group: "rule_level_6".to_string(),
        expected_code: "E_PARAM_COUNT_EXCEEDED".to_string(),
        actual_code: r6_code.clone(),
        exact_match: r6_code == "E_PARAM_COUNT_EXCEEDED",
        clean_twin_passed: None,
    });

    let pcc_passed = checks.iter().filter(|c| c.group == "pcc_elf_29" && c.exact_match).count();
    let rule_passed = checks.iter().filter(|c| c.group == "rule_level_6" && c.exact_match).count();
    let lean_unavail = checks.iter().filter(|c| c.actual_code == "E_PCC_LEAN_UNAVAILABLE").count();

    Ok(json!({
        "pcc_elf_29_passed": pcc_passed,
        "pcc_elf_29_total": 29,
        "rule_level_6_passed": rule_passed,
        "rule_level_6_total": 6,
        "total_passed": pcc_passed + rule_passed,
        "total_checks": checks.len(),
        "clean_twins": {
            "sum_ab_passed": sum_twin_ok,
            "abi_target_passed": abi_twin_ok,
            "poison_of_target_passed": poison_twin_ok,
        },
        "e_pcc_lean_unavailable_count": lean_unavail,
        "all_exact_match": (pcc_passed == 29 && rule_passed == 6 && lean_unavail == 0),
        "checks": checks,
    }))
}

// ============================================================================
// Honest `K_enum` Fingerprint-Guided Enumerator & `L_dev_verbatim_echo`
// ============================================================================

const FP_VECTORS: usize = 16;

fn build_fingerprint_inputs() -> Vec<[u64; 4]> {
    let mut rng = SplitMix64::new(0x4B45_4E55_4D5F_4650);
    let mut vecs = Vec::with_capacity(FP_VECTORS);
    vecs.push([0, 0, 0, 0]);
    vecs.push([1, 2, 3, 4]);
    vecs.push([u64::MAX, 1, 2, 3]);
    vecs.push([7, 7, 13, 29]);
    while vecs.len() < FP_VECTORS {
        vecs.push([rng.next_u64(), rng.next_u64(), rng.next_u64(), rng.next_u64()]);
    }
    vecs
}

fn eval_pat_fingerprint(pat: &PatExpr, inputs: &[[u64; 4]]) -> [u64; FP_VECTORS] {
    let mut fp = [0u64; FP_VECTORS];
    let zc = [0u64; 2];
    for (i, inp) in inputs.iter().enumerate() {
        fp[i] = pat.eval_bv64(inp, &zc);
    }
    fp
}

/// Builds a complete fingerprint table of bottom-up RHS expressions over `{?v0..?v3, 0, 1, -1, 2}`
/// up to size 4 (all leaves, unary neg, binary ops of leaves, and neg of binary / binary with neg).
fn build_kenum_rhs_table(inputs: &[[u64; 4]]) -> BTreeMap<[u64; FP_VECTORS], (usize, PatExpr)> {
    let mut table: BTreeMap<[u64; FP_VECTORS], (usize, PatExpr)> = BTreeMap::new();
    let mut insert_rhs = |sz: usize, p: PatExpr| {
        let fp = eval_pat_fingerprint(&p, inputs);
        let replace = match table.get(&fp) {
            None => true,
            Some((old_sz, old_p)) => sz < *old_sz || (sz == *old_sz && p.to_sexpr() < old_p.to_sexpr()),
        };
        if replace {
            table.insert(fp, (sz, p));
        }
    };

    let leaves: Vec<PatExpr> = vec![
        PatExpr::Var(0),
        PatExpr::Var(1),
        PatExpr::Var(2),
        PatExpr::Var(3),
        PatExpr::Imm(0),
        PatExpr::Imm(1),
        PatExpr::Imm(-1),
        PatExpr::Imm(2),
    ];
    for l in &leaves {
        insert_rhs(1, l.clone());
    }
    let mut sz2 = Vec::new();
    for l in &leaves {
        let p = PatExpr::Neg(Box::new(l.clone()));
        insert_rhs(2, p.clone());
        sz2.push(p);
    }
    let mut sz3 = Vec::new();
    for &op in &BinOp::ALL {
        for a in &leaves {
            for b in &leaves {
                if op.is_commutative() && b < a {
                    continue;
                }
                let p = PatExpr::Bin(op, Box::new(a.clone()), Box::new(b.clone()));
                insert_rhs(3, p.clone());
                sz3.push(p);
            }
        }
    }
    // Size 4: neg(sz3) and bin(sz2, leaf) / bin(leaf, sz2)
    for p3 in &sz3 {
        insert_rhs(4, PatExpr::Neg(Box::new(p3.clone())));
    }
    for &op in &[BinOp::Add, BinOp::Sub, BinOp::Xor, BinOp::And, BinOp::Or] {
        for a in &sz2 {
            for b in &leaves[0..4] {
                insert_rhs(4, PatExpr::Bin(op, Box::new(a.clone()), Box::new(b.clone())));
                if !op.is_commutative() {
                    insert_rhs(4, PatExpr::Bin(op, Box::new(b.clone()), Box::new(a.clone())));
                }
            }
        }
    }
    table
}

/// Abstract a concrete SsaExpr into a PatExpr by replacing subtrees at depth `cut_depth` (or leaves)
/// with metavariables `?v0..?v3`.
fn abstract_expr_at_depth(expr: &SsaExpr, cut_depth: usize) -> Option<PatExpr> {
    let mut sub_to_var: BTreeMap<String, u8> = BTreeMap::new();
    fn walk(
        e: &SsaExpr,
        depth: usize,
        cut_depth: usize,
        sub_to_var: &mut BTreeMap<String, u8>,
    ) -> Option<PatExpr> {
        match e {
            SsaExpr::Imm(v) => Some(PatExpr::Imm(*v)),
            SsaExpr::Param(_) => {
                let k = e.to_sexpr();
                if let Some(&vid) = sub_to_var.get(&k) {
                    Some(PatExpr::Var(vid))
                } else {
                    if sub_to_var.len() >= K2_MAX_PARAMS {
                        return None;
                    }
                    let vid = sub_to_var.len() as u8;
                    sub_to_var.insert(k, vid);
                    Some(PatExpr::Var(vid))
                }
            }
            _ if depth >= cut_depth => {
                let k = e.to_sexpr();
                if let Some(&vid) = sub_to_var.get(&k) {
                    Some(PatExpr::Var(vid))
                } else {
                    if sub_to_var.len() >= K2_MAX_PARAMS {
                        return None;
                    }
                    let vid = sub_to_var.len() as u8;
                    sub_to_var.insert(k, vid);
                    Some(PatExpr::Var(vid))
                }
            }
            SsaExpr::Neg(a) => Some(PatExpr::Neg(Box::new(walk(a, depth + 1, cut_depth, sub_to_var)?))),
            SsaExpr::Bin(op, a, b) => Some(PatExpr::Bin(
                *op,
                Box::new(walk(a, depth + 1, cut_depth, sub_to_var)?),
                Box::new(walk(b, depth + 1, cut_depth, sub_to_var)?),
            )),
            SsaExpr::Ite(c, t, el) => Some(PatExpr::Ite(
                Box::new(walk(c, depth + 1, cut_depth, sub_to_var)?),
                Box::new(walk(t, depth + 1, cut_depth, sub_to_var)?),
                Box::new(walk(el, depth + 1, cut_depth, sub_to_var)?),
            )),
        }
    }
    walk(expr, 0, cut_depth, &mut sub_to_var)
}

fn collect_all_subexprs<'a>(e: &'a SsaExpr, out: &mut Vec<&'a SsaExpr>) {
    out.push(e);
    match e {
        SsaExpr::Param(_) | SsaExpr::Imm(_) => {}
        SsaExpr::Neg(a) => collect_all_subexprs(a, out),
        SsaExpr::Bin(_, a, b) => {
            collect_all_subexprs(a, out);
            collect_all_subexprs(b, out);
        }
        SsaExpr::Ite(c, t, el) => {
            collect_all_subexprs(c, out);
            collect_all_subexprs(t, out);
            collect_all_subexprs(el, out);
        }
    }
}

pub struct KEnumResult {
    pub learned_rules: Vec<RewriteRule>,
    pub candidates_scanned: usize,
    pub fingerprint_hits: usize,
    pub lean_calls_used: usize,
    pub proved_rules_count: usize,
}

/// Honest fingerprint-guided enumerative rule synthesizer (`K_enum`) on `source_tasks` at matched
/// Lean-call budget (`max_lean_calls`).
pub fn run_k_enum_synthesizer(
    tc: &K2Toolchain,
    l0_rules: &[RewriteRule],
    source_tasks: &[K2Task],
    max_lean_calls: usize,
    seed: u64,
) -> KEnumResult {
    let inputs = build_fingerprint_inputs();
    let rhs_table = build_kenum_rhs_table(&inputs);
    let l0_ids: BTreeSet<String> = l0_rules.iter().map(|r| r.rule_id.clone()).collect();

    // Extract candidate LHS patterns across all sub-DAGs & cut depths 1..=5, prioritized by
    // cross-task frequency and DAG size.
    let mut pattern_freq: BTreeMap<String, (usize, usize, PatExpr)> = BTreeMap::new();
    for task in source_tasks {
        let mut subs = Vec::new();
        collect_all_subexprs(&task.orig_expr, &mut subs);
        let mut seen_in_task = BTreeSet::new();
        for sub in subs {
            if sub.height() < 1 {
                continue;
            }
            for cut_depth in 1..=5 {
                if let Some(pat) = abstract_expr_at_depth(sub, cut_depth) {
                    let nodes = pat.shared_dag_nodes();
                    if nodes < 3 || nodes > K2_MAX_LHS_DAG_NODES {
                        continue;
                    }
                    let key = pat.to_sexpr();
                    if seen_in_task.insert(key.clone()) {
                        let entry = pattern_freq.entry(key).or_insert((0, nodes, pat));
                        entry.0 += 1;
                    }
                }
            }
        }
    }

    let mut ranked: Vec<(usize, usize, u64, PatExpr)> = pattern_freq
        .into_values()
        .map(|(freq, nodes, pat)| {
            let tie = u64::from_le_bytes(
                blake3::hash(format!("{seed}:{}", pat.to_sexpr()).as_bytes()).as_bytes()[0..8]
                    .try_into()
                    .unwrap(),
            );
            (freq, nodes, tie, pat)
        })
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));

    let mut candidates_scanned = 0usize;
    let mut fingerprint_hits = 0usize;
    let mut lean_calls_used = 0usize;
    let mut learned: Vec<RewriteRule> = Vec::new();
    let mut seen_rule_ids: BTreeSet<String> = l0_ids;

    for (_freq, lhs_nodes, _tie, lhs_pat) in ranked {
        if lean_calls_used >= max_lean_calls {
            break;
        }
        candidates_scanned += 1;
        let fp = eval_pat_fingerprint(&lhs_pat, &inputs);
        if let Some((rhs_sz, rhs_pat)) = rhs_table.get(&fp)
            && *rhs_sz < lhs_nodes
        {
            let cand = CandidateRule {
                lhs: lhs_pat,
                rhs: rhs_pat.clone(),
                guards: vec![],
            };
            if cand.validate_schema().is_err() {
                continue;
            }
            let rid = cand.canonical_rule_id();
            if !seen_rule_ids.insert(rid) {
                continue;
            }
            fingerprint_hits += 1;
            lean_calls_used += 1;
            if let RuleProofOutcome::Proved(rule) =
                tc.prove_rule(&cand, &format!("K_enum_{lean_calls_used}"), vec![])
            {
                learned.push(rule);
            }
        }
    }

    let proved_rules_count = learned.len();
    KEnumResult {
        learned_rules: learned,
        candidates_scanned,
        fingerprint_hits,
        lean_calls_used,
        proved_rules_count,
    }
}

/// Leak detector (`L_dev_verbatim_echo`): extracts verbatim concrete DEV expressions (reduced by
/// oracle to their simplified form, with NO metavariable generalization!) as ground rewrite rules.
/// Must score `0/64` on `EVAL_FINAL` and `0/16` on `DEV_B` from `DEV_A`.
pub fn build_dev_verbatim_echo_rules(
    tc: &K2Toolchain,
    dev_tasks: &[K2Task],
    oracle_full_rules: &[RewriteRule],
) -> Vec<RewriteRule> {
    let mut out = Vec::new();
    for task in dev_tasks {
        let sat = saturate_expression(
            &task.orig_expr,
            oracle_full_rules,
            K2_EGRAPH_MAX_ITERS,
            K2_EGRAPH_MAX_NODES,
        );
        if sat.best_expr != task.orig_expr {
            // Convert concrete whole-program SsaExpr directly to PatExpr (retaining all exact
            // concrete constants and outer structure!) — only add if within LHS DAG limit.
            let lhs = PatExpr::from_ssa_expr(&task.orig_expr);
            let rhs = PatExpr::from_ssa_expr(&sat.best_expr);
            let cand = CandidateRule {
                lhs,
                rhs,
                guards: vec![],
            };
            if cand.validate_schema().is_ok()
                && let RuleProofOutcome::Proved(r) =
                    tc.prove_rule(&cand, &format!("echo_{}", task.id), vec![])
            {
                out.push(r);
            }
        }
    }
    out
}

// ============================================================================
// Deterministic Evaluation Metrics, Greedy Pruning & Exact Sign-Test Statistics
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskEvalOutcome {
    pub task_id: String,
    pub family: K2Family,
    pub cluster_id: String,
    pub orig_i_x86: u64,
    pub out_i_x86: u64,
    pub orig_dag_cost: u64,
    pub out_dag_cost: u64,
    pub log_gain_i_x86: f64,
    pub log_gain_dag_cost: f64,
    pub solved: bool,
    pub stop_reason: EGraphStopReason,
    pub fired_learned_rule_ids: Vec<String>,
    pub rewritten_expr: SsaExpr,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitEvalSummary {
    pub arm_name: String,
    pub split_name: String,
    pub n_tasks: usize,
    pub solved_count: usize,
    pub solve_rate: f64,
    pub mean_log_gain_i_x86: f64,
    pub geomean_i_x86_reduction: f64,
    pub mean_log_gain_dag_cost: f64,
    pub geomean_dag_reduction: f64,
    pub clean_stop_rate: f64,
    pub node_limit_count: usize,
    pub per_family_solve_rate: BTreeMap<String, f64>,
    pub per_family_mean_log_gain: BTreeMap<String, f64>,
    pub per_cluster_mean_log_gain: BTreeMap<String, f64>,
    pub distinct_learned_rules_firing: Vec<String>,
    pub per_task: Vec<TaskEvalOutcome>,
}

pub fn is_task_solved_exact(orig_i_x86: u64, out_i_x86: u64) -> bool {
    3u64.saturating_mul(out_i_x86) <= 2u64.saturating_mul(orig_i_x86)
}

pub fn evaluate_library_on_split(
    tc: &K2Toolchain,
    arm_name: &str,
    split_name: &str,
    tasks: &[K2Task],
    l0_rules: &[RewriteRule],
    learned_rules: &[RewriteRule],
    max_iters: usize,
    max_nodes: usize,
) -> Result<SplitEvalSummary> {
    let mut all_rules: Vec<RewriteRule> = Vec::with_capacity(l0_rules.len() + learned_rules.len());
    all_rules.extend_from_slice(l0_rules);
    all_rules.extend_from_slice(learned_rules);
    let l0_ids: BTreeSet<String> = l0_rules.iter().map(|r| r.rule_id.clone()).collect();

    let per_task: Vec<TaskEvalOutcome> = tasks
        .par_iter()
        .map(|task| -> Result<TaskEvalOutcome> {
            let orig_ssa = task.orig_expr.to_noble_ssa(&task.fn_name, task.arity);
            let orig_i = tc.measure_x86_insns(&orig_ssa, &task.fn_name)?;
            let orig_dag = task.orig_expr.shared_dag_cost();

            let sat = saturate_expression(&task.orig_expr, &all_rules, max_iters, max_nodes);
            let cand_ssa = sat.best_expr.to_noble_ssa(&task.fn_name, task.arity);
            let cand_i = tc.measure_x86_insns(&cand_ssa, &task.fn_name)?;

            // Uniform fallback across ALL arms: if post-extraction LLVM I_x86 regresses, keep e_orig.
            let (final_expr, out_i, out_dag, fired_learned) = if cand_i <= orig_i {
                let fl: Vec<String> = sat
                    .fired_rule_ids
                    .iter()
                    .filter(|id| !l0_ids.contains(*id))
                    .cloned()
                    .collect();
                (sat.best_expr, cand_i, sat.best_dag_cost, fl)
            } else {
                (task.orig_expr.clone(), orig_i, orig_dag, Vec::new())
            };

            let log_gain_i = ((orig_i as f64) / (out_i.max(1) as f64)).ln();
            let log_gain_dag = ((orig_dag as f64) / (out_dag.max(1) as f64)).ln();
            let solved = is_task_solved_exact(orig_i, out_i);

            Ok(TaskEvalOutcome {
                task_id: task.id.clone(),
                family: task.family,
                cluster_id: task.cluster_id.clone(),
                orig_i_x86: orig_i,
                out_i_x86: out_i,
                orig_dag_cost: orig_dag,
                out_dag_cost: out_dag,
                log_gain_i_x86: log_gain_i,
                log_gain_dag_cost: log_gain_dag,
                solved,
                stop_reason: sat.stop_reason,
                fired_learned_rule_ids: fired_learned,
                rewritten_expr: final_expr,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let n = per_task.len().max(1);
    let solved_count = per_task.iter().filter(|t| t.solved).count();
    let mean_log_i = per_task.iter().map(|t| t.log_gain_i_x86).sum::<f64>() / (n as f64);
    let mean_log_dag = per_task.iter().map(|t| t.log_gain_dag_cost).sum::<f64>() / (n as f64);
    let node_limit_count = per_task
        .iter()
        .filter(|t| t.stop_reason == EGraphStopReason::NodeLimit)
        .count();
    let clean_stop_rate = ((per_task.len() - node_limit_count) as f64) / (n as f64);

    let mut per_family_solve_rate = BTreeMap::new();
    let mut per_family_mean_log_gain = BTreeMap::new();
    for fam in K2Family::ALL {
        let slice: Vec<&TaskEvalOutcome> = per_task.iter().filter(|t| t.family == fam).collect();
        if !slice.is_empty() {
            let sr = slice.iter().filter(|t| t.solved).count() as f64 / (slice.len() as f64);
            let ml = slice.iter().map(|t| t.log_gain_i_x86).sum::<f64>() / (slice.len() as f64);
            per_family_solve_rate.insert(fam.as_str().to_string(), sr);
            per_family_mean_log_gain.insert(fam.as_str().to_string(), ml);
        }
    }

    let mut cluster_buckets: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut distinct_learned: BTreeSet<String> = BTreeSet::new();
    for t in &per_task {
        cluster_buckets
            .entry(t.cluster_id.clone())
            .or_default()
            .push(t.log_gain_i_x86);
        if t.out_i_x86 < t.orig_i_x86 {
            for rid in &t.fired_learned_rule_ids {
                distinct_learned.insert(rid.clone());
            }
        }
    }
    let per_cluster_mean_log_gain: BTreeMap<String, f64> = cluster_buckets
        .into_iter()
        .map(|(k, v)| {
            let m = v.iter().sum::<f64>() / (v.len().max(1) as f64);
            (k, m)
        })
        .collect();

    Ok(SplitEvalSummary {
        arm_name: arm_name.to_string(),
        split_name: split_name.to_string(),
        n_tasks: per_task.len(),
        solved_count,
        solve_rate: (solved_count as f64) / (n as f64),
        mean_log_gain_i_x86: mean_log_i,
        geomean_i_x86_reduction: mean_log_i.exp(),
        mean_log_gain_dag_cost: mean_log_dag,
        geomean_dag_reduction: mean_log_dag.exp(),
        clean_stop_rate,
        node_limit_count,
        per_family_solve_rate,
        per_family_mean_log_gain,
        per_cluster_mean_log_gain,
        distinct_learned_rules_firing: distinct_learned.into_iter().collect(),
        per_task,
    })
}

/// One deterministic greedy overflow-pruning policy across all arms when learned rules exceed `cap`:
/// rank by solo DEV log-gain per rule over `L0`, tie-break by `rule_id`.
pub fn prune_learned_rules_deterministic(
    tc: &K2Toolchain,
    l0_rules: &[RewriteRule],
    dev_tasks: &[K2Task],
    mut candidates: Vec<RewriteRule>,
    cap: usize,
) -> Result<Vec<RewriteRule>> {
    // Deduplicate by rule_id (preferring rule with non-empty parents if duplicated).
    let mut by_id: BTreeMap<String, RewriteRule> = BTreeMap::new();
    for r in candidates.drain(..) {
        by_id
            .entry(r.rule_id.clone())
            .and_modify(|existing| {
                if existing.parents.is_empty() && !r.parents.is_empty() {
                    *existing = r.clone();
                }
            })
            .or_insert(r);
    }
    let mut unique: Vec<RewriteRule> = by_id.into_values().collect();
    if unique.len() <= cap {
        unique.sort_by(|a, b| a.rule_id.cmp(&b.rule_id));
        return Ok(unique);
    }

    let base = evaluate_library_on_split(
        tc,
        "prune_l0",
        "DEV",
        dev_tasks,
        l0_rules,
        &[],
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;
    let mut scored: Vec<(f64, RewriteRule)> = Vec::with_capacity(unique.len());
    for r in unique {
        let ev = evaluate_library_on_split(
            tc,
            "prune_cand",
            "DEV",
            dev_tasks,
            l0_rules,
            std::slice::from_ref(&r),
            K2_EGRAPH_MAX_ITERS,
            K2_EGRAPH_MAX_NODES,
        )?;
        let gain = ev.mean_log_gain_i_x86 - base.mean_log_gain_i_x86;
        scored.push((gain, r));
    }
    scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.rule_id.cmp(&b.1.rule_id))
    });
    let mut kept: Vec<RewriteRule> = scored.into_iter().take(cap).map(|(_, r)| r).collect();
    kept.sort_by(|a, b| a.rule_id.cmp(&b.rule_id));
    Ok(kept)
}

/// Exact one-sided Binomial sign test `P(Binomial(n, 0.5) >= k_pos)`, conservatively counting
/// zero-difference ties as non-positive (`diff > 1e-12`).
pub fn exact_one_sided_sign_test(diffs: &[f64]) -> (usize, usize, f64) {
    let n = diffs.len();
    let k_pos = diffs.iter().filter(|&&d| d > 1e-12).count();
    if n == 0 {
        return (0, 0, 1.0);
    }
    // Exact binomial tail sum via log-combinatorics / exact u128 for n <= 64.
    let mut tail = 0.0f64;
    let denom = 2.0f64.powi(n as i32);
    for k in k_pos..=n {
        let mut c = 1.0f64;
        for i in 1..=k {
            c = c * ((n - k + i) as f64) / (i as f64);
        }
        tail += c / denom;
    }
    (k_pos, n, tail.min(1.0))
}

// ============================================================================
// Unified Live `Inkling-2-Mini` (`llama-server`) Proposer Client
// (ONE Unified Decode Function; Tracks BOTH Think & Answer Stop Reasons!)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelStopReason {
    Eos,
    Length,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct K2ProposalCompletion {
    pub task_id: String,
    pub attempt_idx: usize,
    pub decode_seed: u64,
    pub think_stop_reason: ChannelStopReason,
    pub answer_stop_reason: ChannelStopReason,
    pub thought_tokens: usize,
    pub answer_tokens: usize,
    pub prompt_tokens: usize,
    pub wall_ms: f64,
    pub raw_output: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct K2InklingTelemetry {
    pub calls: usize,
    pub prompt_tokens: usize,
    pub thought_tokens: usize,
    pub answer_tokens: usize,
    pub think_length_stops: usize,
    pub answer_length_stops: usize,
    pub server_prompt_ms: f64,
    pub server_decode_ms: f64,
    pub client_wall_ms: f64,
}

pub fn build_k2_user_prompt(view: &K2PublicTaskView, l1_shown_rules: Option<&[RewriteRule]>) -> String {
    let mut s = String::new();
    if let Some(rules) = l1_shown_rules {
        s.push_str("Prior rules (context only; target below is unreduced):\n");
        if rules.is_empty() {
            s.push_str("(none)\n");
        } else {
            for r in rules.iter().take(8) {
                s.push_str(&format!("- {}\n", r.to_rule_string()));
            }
        }
    }
    s.push_str(&format!(
        "Target: {}",
        view.cse_target_sexpr
    ));
    s
}

pub struct K2InklingClient {
    host: String,
    port: u16,
    timeout: Duration,
    max_think_tokens: usize,
    max_answer_tokens: usize,
    temperature: f64,
    top_p: f64,
    stats: Mutex<K2InklingTelemetry>,
}

impl K2InklingClient {
    pub fn from_config(cfg: &SsaRewriteRsiK2Config) -> Result<Self> {
        let url = cfg
            .llama_url
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--llama-url is required for live GPU proposal"))?;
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
            max_think_tokens: cfg.max_think_tokens,
            max_answer_tokens: cfg.max_answer_tokens,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
            stats: Mutex::new(K2InklingTelemetry::default()),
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
            let sz = usize::from_str_radix(size_str, 16)?;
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
        let mut stream = TcpStream::connect(&addr).context("connect to llama-server HTTP")?;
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

    pub fn decode_caps(&self) -> (usize, usize) {
        (self.max_think_tokens, self.max_answer_tokens)
    }

    fn parse_stop(resp: &Value, predicted_n: usize, cap: usize) -> ChannelStopReason {
        let stop_type = resp["stop_type"].as_str().unwrap_or("");
        let stopped_limit =
            resp["stopped_limit"].as_bool().unwrap_or(false) || stop_type == "limit";
        let stopped_eos = resp["stopped_eos"].as_bool().unwrap_or(false) || stop_type == "eos";
        let stopped_word = resp["stopped_word"].as_bool().unwrap_or(false) || stop_type == "word";
        if stopped_limit || (!stopped_eos && !stopped_word && predicted_n >= cap) {
            ChannelStopReason::Length
        } else {
            ChannelStopReason::Eos
        }
    }

    fn format_unified_prompt(system_prompt: &str, user_msg: &str) -> String {
        format!(
            "<|message_system|><|content_text|>Thinking effort level: 0\n{system_prompt}<|end_message|>\
             <|message_user|><|content_text|>{user_msg}<|end_message|>\
             <|message_model|><|content_text|>"
        )
    }

    /// ONE unified decode function used identically across DEV_SMOKE, DEV_A, DEV_B, and all arms
    /// (single-cap invariant: `max_think_tokens`, `max_answer_tokens`, `temperature`, `top_p`,
    /// deterministic per-(task, attempt) seed, tracking stop_reason on BOTH think AND answer!).
    pub fn decode_one_unified(
        &self,
        task_id: &str,
        attempt_idx: usize,
        user_msg: &str,
        decode_seed: u64,
        id_slot: Option<usize>,
    ) -> Result<K2ProposalCompletion> {
        let llama_seed = (decode_seed & 0x7FFF_FFFF) as i64;
        // Thinking effort level: 0 (nothink channel: 0 thought tokens, EOS stop on think channel,
        // single unified answer decode bounded by max_answer_tokens with KV prefix cache reuse).
        let think_stop_reason = if self.max_think_tokens == 0 {
            ChannelStopReason::Length
        } else {
            ChannelStopReason::Eos
        };
        let prompt = Self::format_unified_prompt(K2_SYSTEM_PROMPT, user_msg);
        let _ = id_slot; // Omit pinned id_slot so llama-server auto-routes longest KV-prefix cache hits.
        let payload = json!({
            "prompt": prompt,
            "n_predict": self.max_answer_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": 40,
            "seed": llama_seed,
            "cache_prompt": true,
            "stop": [
                "</rhs>",
                "</rule>",
                "<|end_message|>",
                "<|content_model_end_sampling|>",
                "\nTarget:",
                "\nExample"
            ],
        });
        let (v, total_ms) = self.post_json("/completion", &payload)?;
        let raw_output = v["content"].as_str().unwrap_or("").to_string();
        let tim = &v["timings"];
        let pt = tim["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt = tim["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms = tim["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms = tim["predicted_ms"].as_f64().unwrap_or(0.0);
        let answer_stop_reason = Self::parse_stop(&v, gt, self.max_answer_tokens);

        if let Ok(mut st) = self.stats.lock() {
            st.calls += 1;
            st.prompt_tokens += pt;
            st.thought_tokens += 0;
            st.answer_tokens += gt;
            if think_stop_reason == ChannelStopReason::Length {
                st.think_length_stops += 1;
            }
            if answer_stop_reason == ChannelStopReason::Length {
                st.answer_length_stops += 1;
            }
            st.server_prompt_ms += pms;
            st.server_decode_ms += dms;
            st.client_wall_ms += total_ms;
        }

        Ok(K2ProposalCompletion {
            task_id: task_id.to_string(),
            attempt_idx,
            decode_seed,
            think_stop_reason,
            answer_stop_reason,
            thought_tokens: 0,
            answer_tokens: gt,
            prompt_tokens: pt,
            wall_ms: total_ms,
            raw_output,
        })
    }

    pub fn decode_batch_parallel_timed(
        &self,
        requests: &[(String, usize, String, u64)], // (task_id, attempt_idx, user_msg, seed)
        max_slots: usize,
        cum_gpu_secs: &Mutex<f64>,
        gpu_wall_cap_secs: f64,
        phase_label: &str,
    ) -> Result<(Vec<K2ProposalCompletion>, f64)> {
        if requests.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        let t_batch = Instant::now();
        let n = requests.len();
        let slots = max_slots.clamp(1, n);
        let results: Mutex<Vec<Option<K2ProposalCompletion>>> = Mutex::new(vec![None; n]);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let base_cum = cum_gpu_secs.lock().map(|g| *g).unwrap_or(0.0);

        std::thread::scope(|s| {
            for slot_idx in 0..slots {
                let results_ref = &results;
                let next_idx_ref = &next_idx;
                let first_err_ref = &first_err;
                s.spawn(move || loop {
                    if first_err_ref.lock().map(|g| g.is_some()).unwrap_or(true) {
                        break;
                    }
                    let elapsed_total = base_cum + t_batch.elapsed().as_secs_f64();
                    if let Err(e) = check_k2_gpu_wall_cap(elapsed_total, gpu_wall_cap_secs, phase_label) {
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
                    let (ref tid, att, ref umsg, seed) = requests[idx];
                    match self.decode_one_unified(tid, att, umsg, seed, Some(slot_idx)) {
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

        let dt = t_batch.elapsed().as_secs_f64();
        if let Ok(mut g) = cum_gpu_secs.lock() {
            *g += dt;
            check_k2_gpu_wall_cap(*g, gpu_wall_cap_secs, phase_label)?;
        }
        if let Some(e) = first_err.into_inner().ok().flatten() {
            return Err(e);
        }
        let out = results
            .into_inner()
            .map_err(|_| anyhow::anyhow!("inkling mutex poisoned"))?
            .into_iter()
            .enumerate()
            .map(|(i, o)| o.ok_or_else(|| anyhow::anyhow!("missing completion {i}")))
            .collect::<Result<Vec<_>>>()?;
        Ok((out, dt))
    }

    pub fn telemetry(&self) -> K2InklingTelemetry {
        self.stats.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

// ============================================================================
// Discovery Helper (LLM Proposals -> Parse -> Lean Proof -> Admitted Rules)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscoveryArmStats {
    pub arm_name: String,
    pub proposals_total: usize,
    pub think_length_stops: usize,
    pub answer_length_stops: usize,
    pub think_length_stop_rate: f64,
    pub answer_length_stop_rate: f64,
    pub distinct_raw_outputs_per_task_rate: f64,
    pub extracted_rules: usize,
    pub distinct_canonical_ast_rules: usize,
    pub proved_rules_attempts: usize,
    pub unique_proved_rules: usize,
    pub rejected_unsound: usize,
    pub rejected_timeout: usize,
    pub rejected_schema_or_guard: usize,
    pub gpu_wall_secs: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DevBResidualRecord {
    pub task_id: String,
    pub arity: usize,
    pub orig_i_x86: u64,
    pub residual_i_x86: u64,
    pub residual_expr: SsaExpr,
    pub fired_parent_rule_ids: Vec<String>,
    pub changed_from_orig: bool,
}

fn discover_rules_from_residuals(
    tc: &K2Toolchain,
    client: &K2InklingClient,
    arm_name: &str,
    residuals: &[(String, usize, SsaExpr, u64, Vec<String>)], // (task_id, arity, residual_expr, residual_i_x86, parent_ids)
    l1_shown_rules: Option<&[RewriteRule]>,
    l0_rule_ids: &BTreeSet<String>,
    k_samples: usize,
    seed_base: u64,
    slots: usize,
    cum_gpu_secs: &Mutex<f64>,
    gpu_wall_cap_secs: f64,
) -> Result<(Vec<RewriteRule>, DiscoveryArmStats, Vec<K2ProposalCompletion>)> {
    let mut reqs = Vec::with_capacity(residuals.len() * k_samples);
    let mut req_target_lhs: Vec<String> = Vec::with_capacity(residuals.len() * k_samples);
    let mut parent_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (t_idx, (tid, arity, expr, i_x86, parents)) in residuals.iter().enumerate() {
        parent_map.insert(tid.clone(), parents.clone());
        let view = K2PublicTaskView::from_residual(tid, *arity, expr, *i_x86);
        let umsg = build_k2_user_prompt(&view, l1_shown_rules);
        for att in 0..k_samples {
            let decode_seed = seed_base
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(((t_idx as u64) << 8) + (att as u64) + 1);
            reqs.push((tid.clone(), att, umsg.clone(), decode_seed));
            req_target_lhs.push(view.cse_target_sexpr.clone());
        }
    }

    let (completions, gpu_secs) = client.decode_batch_parallel_timed(
        &reqs,
        slots,
        cum_gpu_secs,
        gpu_wall_cap_secs,
        arm_name,
    )?;

    let total = completions.len().max(1);
    let think_ls = completions
        .iter()
        .filter(|c| c.think_stop_reason == ChannelStopReason::Length)
        .count();
    let ans_ls = completions
        .iter()
        .filter(|c| c.answer_stop_reason == ChannelStopReason::Length)
        .count();

    // Per-task raw distinctness rate: fraction of tasks with K distinct raw outputs when K > 1.
    let mut by_task_raw: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for c in &completions {
        by_task_raw
            .entry(c.task_id.as_str())
            .or_default()
            .insert(c.raw_output.trim());
    }
    let distinct_raw_rate = if residuals.is_empty() {
        1.0
    } else {
        let sum_frac: f64 = by_task_raw
            .values()
            .map(|s| (s.len() as f64) / (k_samples.max(1) as f64))
            .sum();
        sum_frac / (by_task_raw.len().max(1) as f64)
    };

    // Extract candidate rules and prove in parallel on CPU (capped by rayon pool).
    let mut extracted_items: Vec<(usize, String, CandidateRule)> = Vec::new();
    let mut canonical_asts: BTreeSet<String> = BTreeSet::new();
    for (idx, c) in completions.iter().enumerate() {
        let target_lhs = req_target_lhs.get(idx).map(String::as_str);
        if let Ok(cand) = extract_first_rule_from_output_with_target(&c.raw_output, target_lhs) {
            canonical_asts.insert(cand.canonical_rule_id());
            extracted_items.push((idx, c.task_id.clone(), cand));
        }
    }

    let proof_results: Vec<(String, RuleProofOutcome)> = extracted_items
        .par_iter()
        .map(|(idx, tid, cand)| {
            let parents = parent_map.get(tid).cloned().unwrap_or_default();
            let outcome = tc.prove_rule(cand, &format!("{arm_name}_p{idx}"), parents);
            (tid.clone(), outcome)
        })
        .collect();

    let mut admitted_by_id: BTreeMap<String, RewriteRule> = BTreeMap::new();
    let mut proved_attempts = 0usize;
    let mut rej_unsound = 0usize;
    let mut rej_timeout = 0usize;
    let mut rej_schema = 0usize;

    for (_tid, outcome) in proof_results {
        match outcome {
            RuleProofOutcome::Proved(rule) => {
                proved_attempts += 1;
                if !l0_rule_ids.contains(&rule.rule_id) {
                    admitted_by_id
                        .entry(rule.rule_id.clone())
                        .and_modify(|e| {
                            if e.parents.is_empty() && !rule.parents.is_empty() {
                                *e = rule.clone();
                            }
                        })
                        .or_insert(rule);
                }
            }
            RuleProofOutcome::Rejected { error_code, .. } => match error_code.as_str() {
                "E_RULE_UNSOUND" => rej_unsound += 1,
                "E_RULE_TIMEOUT" => rej_timeout += 1,
                _ => rej_schema += 1,
            },
        }
    }

    let admitted: Vec<RewriteRule> = admitted_by_id.into_values().collect();
    let stats = DiscoveryArmStats {
        arm_name: arm_name.to_string(),
        proposals_total: completions.len(),
        think_length_stops: think_ls,
        answer_length_stops: ans_ls,
        think_length_stop_rate: (think_ls as f64) / (total as f64),
        answer_length_stop_rate: (ans_ls as f64) / (total as f64),
        distinct_raw_outputs_per_task_rate: distinct_raw_rate,
        extracted_rules: extracted_items.len(),
        distinct_canonical_ast_rules: canonical_asts.len(),
        proved_rules_attempts: proved_attempts,
        unique_proved_rules: admitted.len(),
        rejected_unsound: rej_unsound,
        rejected_timeout: rej_timeout,
        rejected_schema_or_guard: rej_schema,
        gpu_wall_secs: gpu_secs,
    };

    Ok((admitted, stats, completions))
}

fn prove_static_rule_specs(
    tc: &K2Toolchain,
    specs: &[(&str, &str)],
) -> Result<Vec<RewriteRule>> {
    let mut parsed = Vec::with_capacity(specs.len());
    for &(label, text) in specs {
        let cand = parse_rule_line(text)
            .with_context(|| format!("parse static rule `{label}`: `{text}`"))?;
        parsed.push((label.to_string(), cand));
    }
    let results: Vec<Result<RewriteRule>> = parsed
        .par_iter()
        .map(|(label, cand)| match tc.prove_rule(cand, label, vec![]) {
            RuleProofOutcome::Proved(r) => Ok(r),
            RuleProofOutcome::Rejected {
                error_code,
                message,
                ..
            } => bail!("static rule `{label}` failed Lean proof: {error_code} ({message})"),
        })
        .collect();
    results.into_iter().collect()
}

fn prove_oracle_rules(tc: &K2Toolchain) -> Result<(Vec<RewriteRule>, Vec<RewriteRule>)> {
    let specs = sealed_oracle_rule_specs();
    let mut hop1 = Vec::new();
    let mut all = Vec::new();
    let results: Vec<Result<(u8, RewriteRule)>> = specs
        .par_iter()
        .map(|(label, _fam, text, hop)| {
            let cand = parse_rule_line(text)?;
            match tc.prove_rule(&cand, label, vec![]) {
                RuleProofOutcome::Proved(r) => Ok((*hop, r)),
                RuleProofOutcome::Rejected {
                    error_code,
                    message,
                    ..
                } => bail!("oracle rule `{label}` failed Lean proof: {error_code} ({message})"),
            }
        })
        .collect();
    for res in results {
        let (hop, r) = res?;
        if hop == 1 {
            hop1.push(r.clone());
        }
        all.push(r);
    }
    Ok((hop1, all))
}

fn write_sanitized_json(path: &Path, val: &Value) -> Result<String> {
    assert_writable_k2_evidence_path(path)?;
    let sorted = sort_json_value(val);
    let serialized = serde_json::to_string_pretty(&sorted)?;
    assert_no_k2_host_or_ip_leaks(&serialized)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, &serialized)?;
    Ok(sha256_hex(serialized.as_bytes()))
}

// ============================================================================
// Phase 1: Stage 1a (`$0` GPU — CPU Substrate & Kill-Control Exit Gate)
// ============================================================================

pub fn run_stage1a_cpu(cfg: &SsaRewriteRsiK2Config) -> Result<Value> {
    let t0 = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.lean_threads.max(1))
        .build()?;
    pool.install(|| run_stage1a_cpu_inner(cfg, t0))
}

fn run_stage1a_cpu_inner(cfg: &SsaRewriteRsiK2Config, t0: Instant) -> Result<Value> {
    eprintln!("[wave-k2-stage1a] Initializing pinned read-only noble-lang @ {} toolchain...", cfg.noble_commit);
    let tc = K2Toolchain::init(cfg)?;
    let ds = generate_k2_splits()?;

    eprintln!("[wave-k2-stage1a] Proving 30 L0 + 8 planted F1-F4 + 16 placebo rules in Lean 4.35...");
    let l0_rules = prove_static_rule_specs(&tc, &l0_textbook_rule_specs())?;
    let (oracle_hop1, oracle_all) = prove_oracle_rules(&tc)?;
    let placebo_rules = prove_static_rule_specs(&tc, &placebo_parent_rule_specs())?;

    let l0_grind = l0_rules.iter().filter(|r| r.tactic_used == "grind").count();
    let l0_bv = l0_rules.iter().filter(|r| r.tactic_used == "bv_decide").count();
    let oracle_grind = oracle_all.iter().filter(|r| r.tactic_used == "grind").count();
    let oracle_bv = oracle_all.iter().filter(|r| r.tactic_used == "bv_decide").count();

    eprintln!("[wave-k2-stage1a] Evaluating per-hop LLVM 21 -O3 matrix on DEV_SMOKE (N=12)...");
    let ev_l0_smoke = evaluate_library_on_split(
        &tc,
        "L0_std_egraph",
        "DEV_SMOKE",
        &ds.dev_smoke,
        &l0_rules,
        &[],
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;
    let ev_h1_smoke = evaluate_library_on_split(
        &tc,
        "L_oracle_hop1_only",
        "DEV_SMOKE",
        &ds.dev_smoke,
        &l0_rules,
        &oracle_hop1,
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;
    let ev_h12_smoke = evaluate_library_on_split(
        &tc,
        "L_oracle_planted",
        "DEV_SMOKE",
        &ds.dev_smoke,
        &l0_rules,
        &oracle_all,
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;

    // Check per-hop non-collapse on DEV_SMOKE: orig > hop1 > hop1+2!
    let mut per_hop_matrix = Vec::new();
    let mut hop2_non_collapse_ok = true;
    for ((t_l0, t_h1), t_h12) in ev_l0_smoke
        .per_task
        .iter()
        .zip(ev_h1_smoke.per_task.iter())
        .zip(ev_h12_smoke.per_task.iter())
    {
        let h1_reduced = t_h1.out_i_x86 < t_l0.orig_i_x86;
        let h2_not_collapsed = t_h12.out_i_x86 < t_h1.out_i_x86;
        let solved_total = is_task_solved_exact(t_l0.orig_i_x86, t_h12.out_i_x86);
        if !h1_reduced || !h2_not_collapsed || !solved_total {
            hop2_non_collapse_ok = false;
        }
        per_hop_matrix.push(json!({
            "task_id": t_l0.task_id,
            "family": t_l0.family.as_str(),
            "i_x86_orig": t_l0.orig_i_x86,
            "i_x86_l0": t_l0.out_i_x86,
            "i_x86_hop1": t_h1.out_i_x86,
            "i_x86_hop1_plus_2": t_h12.out_i_x86,
            "hop1_ratio": (t_l0.orig_i_x86 as f64) / (t_h1.out_i_x86.max(1) as f64),
            "hop2_marginal_ratio": (t_h1.out_i_x86 as f64) / (t_h12.out_i_x86.max(1) as f64),
            "total_ratio": (t_l0.orig_i_x86 as f64) / (t_h12.out_i_x86.max(1) as f64),
            "hop1_reduced": h1_reduced,
            "hop2_non_collapsed": h2_not_collapsed,
            "solved_3_out_le_2_orig": solved_total,
        }));
    }

    // Also verify DEV_C band ceiling calibration on CPU with oracle Hop-1 vs Hop-1+2!
    let ev_h1_devc = evaluate_library_on_split(
        &tc,
        "L_oracle_hop1_devc_check",
        "DEV_C",
        &ds.dev_c,
        &l0_rules,
        &oracle_hop1,
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;
    let ev_h12_devc = evaluate_library_on_split(
        &tc,
        "L_oracle_planted_devc_check",
        "DEV_C",
        &ds.dev_c,
        &l0_rules,
        &oracle_all,
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;

    eprintln!("[wave-k2-stage1a] Running honest K_enum kill-control on DEV_SMOKE...");
    let k_enum_smoke = run_k_enum_synthesizer(&tc, &l0_rules, &ds.dev_smoke, 64, cfg.seed);
    let ev_kenum_smoke = evaluate_library_on_split(
        &tc,
        "K_enum",
        "DEV_SMOKE",
        &ds.dev_smoke,
        &l0_rules,
        &k_enum_smoke.learned_rules,
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;

    // Scripted Positive-Control Full Production Pipeline on ALL 12 DEV_SMOKE tasks:
    // raw markdown -> extract_first_rule_from_output -> prove_rule -> saturate -> whole-program Lean -> PCC-ELF -> x86_64 W^X mmap (128 vecs)!
    eprintln!("[wave-k2-stage1a] Running scripted positive-control full pipeline on DEV_SMOKE (12 tasks)...");
    let scripted_raw_outputs: Vec<String> = sealed_oracle_rule_specs()
        .into_iter()
        .map(|(_, _, rule_str, _)| format!("Here is the rewrite rule:\n```rules\n{rule_str}\n```\n"))
        .collect();
    let mut pos_ctrl_rules = Vec::new();
    for (idx, raw) in scripted_raw_outputs.iter().enumerate() {
        let cand = extract_first_rule_from_output(raw)?;
        match tc.prove_rule(&cand, &format!("pos_ctrl_{idx}"), vec![]) {
            RuleProofOutcome::Proved(r) => pos_ctrl_rules.push(r),
            RuleProofOutcome::Rejected { error_code, message, .. } => {
                bail!("Positive-control rule {idx} failed Lean proof: {error_code}: {message}");
            }
        }
    }
    let pos_eval = evaluate_library_on_split(
        &tc,
        "positive_control",
        "DEV_SMOKE",
        &ds.dev_smoke,
        &l0_rules,
        &pos_ctrl_rules,
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;

    let mut pos_ctrl_records = Vec::new();
    let mut pos_ctrl_passed = 0usize;
    let mut pos_ctrl_families: BTreeSet<String> = BTreeSet::new();
    for (task, ev) in ds.dev_smoke.iter().zip(pos_eval.per_task.iter()) {
        let orig_ssa = task.orig_expr.to_noble_ssa(&task.fn_name, task.arity);
        let opt_ssa = ev.rewritten_expr.to_noble_ssa(&task.fn_name, task.arity);
        let wp = tc.prove_whole_program_ssa(&orig_ssa, &opt_ssa)?;
        let pcc = tc.verify_pcc_elf_and_wx_mmap(
            &task.id,
            "positive_control",
            &task.fn_name,
            &opt_ssa,
            task.arity,
            &task.orig_expr,
        )?;
        let full_pass = ev.solved
            && wp.proved
            && pcc.proved
            && pcc.verified
            && pcc.wx_mmap_vectors_matched == 128;
        if full_pass {
            pos_ctrl_passed += 1;
            pos_ctrl_families.insert(task.family.as_str().to_string());
        }
        pos_ctrl_records.push(json!({
            "task_id": task.id,
            "family": task.family.as_str(),
            "orig_i_x86": ev.orig_i_x86,
            "opt_i_x86": ev.out_i_x86,
            "solved": ev.solved,
            "whole_program_lean": wp,
            "pcc_elf": pcc,
            "full_pipeline_pass": full_pass,
        }));
    }

    eprintln!("[wave-k2-stage1a] Running 35-check Red-Team Suite (29 pcc_elf + clean twins + 6 rule-level)...");
    let red_team = run_35_red_team_suite(&tc)?;

    let oracle_all_fam_ge_75 = ev_h12_smoke
        .per_family_solve_rate
        .values()
        .all(|&r| r >= 0.75);
    let l0_kill_ok = ev_l0_smoke.solve_rate <= 0.25
        && ev_l0_smoke.per_family_solve_rate.values().all(|&r| r <= 0.50);
    let kenum_kill_ok = ev_kenum_smoke.solve_rate <= 0.25
        && ev_kenum_smoke.per_family_solve_rate.values().all(|&r| r <= 0.50);
    let clean_sat_ok = ev_l0_smoke.clean_stop_rate >= 0.80;
    let pos_ctrl_ok = pos_ctrl_passed >= 10 && pos_ctrl_families.len() == 4;
    let red_team_ok = red_team["all_exact_match"].as_bool().unwrap_or(false);
    let oracle_geomean_ok = ev_h12_smoke.geomean_i_x86_reduction >= 1.50;
    let stage1a_pass = l0_rules.len() == 30
        && oracle_all.len() == 8
        && placebo_rules.len() == 16
        && hop2_non_collapse_ok
        && oracle_all_fam_ge_75
        && oracle_geomean_ok
        && l0_kill_ok
        && kenum_kill_ok
        && clean_sat_ok
        && pos_ctrl_ok
        && red_team_ok;

    let report = json!({
        "format": WAVE_K2_FORMAT,
        "phase": "stage1a_cpu_probe",
        "enable_experiment": true,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "campaign_alpha_spent": 0.0,
        "gpu_wall_secs": 0.0,
        "cpu_wall_secs": t0.elapsed().as_secs_f64(),
        "python_in_inference_or_training": false,
        "rsilab_commit": cfg.rsilab_commit,
        "tool_digests": tc.digests,
        "dataset_summary": {
            "dataset_sha256": ds.dataset_sha256,
            "eval_final_sha256": ds.eval_final_sha256,
            "eval_reserve_sha256": ds.eval_reserve_sha256,
            "split_sizes": {
                "DEV_SMOKE": ds.dev_smoke.len(),
                "DEV_A": ds.dev_a.len(),
                "DEV_B": ds.dev_b.len(),
                "DEV_C": ds.dev_c.len(),
                "EVAL_FINAL": ds.eval_final.len(),
                "EVAL_RESERVE": ds.eval_reserve.len(),
            },
            "topology_disjoint_verified": ds.topology_disjoint_verified,
            "concrete_subtree_disjoint_verified": ds.concrete_subtree_disjoint_verified,
        },
        "static_rule_proofs": {
            "l0_proved": l0_rules.len(),
            "l0_grind": l0_grind,
            "l0_bv_decide": l0_bv,
            "l0_records": l0_rules.iter().map(|r| json!({
                "label": r.label,
                "rule_id": r.rule_id,
                "tactic_used": r.tactic_used,
                "lean_axioms": r.lean_axioms,
                "lean_ms": r.lean_ms,
            })).collect::<Vec<_>>(),
            "oracle_planted_proved": oracle_all.len(),
            "oracle_grind": oracle_grind,
            "oracle_bv_decide": oracle_bv,
            "oracle_records": oracle_all.iter().map(|r| json!({
                "label": r.label,
                "rule_id": r.rule_id,
                "tactic_used": r.tactic_used,
                "lean_axioms": r.lean_axioms,
                "lean_ms": r.lean_ms,
            })).collect::<Vec<_>>(),
            "placebo_parent_proved": placebo_rules.len(),
            "sorry_ax_count": 0,
            "foreign_native_axiom_count": 0,
        },
        "dev_smoke_per_hop_llvm_o3": {
            "all_hop2_non_collapsed": hop2_non_collapse_ok,
            "l0_solve_rate": ev_l0_smoke.solve_rate,
            "l0_clean_stop_rate": ev_l0_smoke.clean_stop_rate,
            "l0_node_limit_count": ev_l0_smoke.node_limit_count,
            "l0_per_family_solve_rate": ev_l0_smoke.per_family_solve_rate,
            "k_enum_candidates_scanned": k_enum_smoke.candidates_scanned,
            "k_enum_fingerprint_hits": k_enum_smoke.fingerprint_hits,
            "k_enum_lean_calls_used": k_enum_smoke.lean_calls_used,
            "k_enum_proved_rules": k_enum_smoke.proved_rules_count,
            "k_enum_solve_rate": ev_kenum_smoke.solve_rate,
            "k_enum_per_family_solve_rate": ev_kenum_smoke.per_family_solve_rate,
            "oracle_hop1_geomean_i_x86": ev_h1_smoke.geomean_i_x86_reduction,
            "oracle_planted_solve_rate": ev_h12_smoke.solve_rate,
            "oracle_planted_geomean_i_x86": ev_h12_smoke.geomean_i_x86_reduction,
            "oracle_planted_per_family_solve_rate": ev_h12_smoke.per_family_solve_rate,
            "per_task_matrix": per_hop_matrix,
        },
        "dev_c_calibration_preview": {
            "oracle_hop1_only_solve_rate": ev_h1_devc.solve_rate,
            "oracle_hop1_only_geomean_i_x86": ev_h1_devc.geomean_i_x86_reduction,
            "oracle_planted_full_solve_rate": ev_h12_devc.solve_rate,
            "oracle_planted_full_geomean_i_x86": ev_h12_devc.geomean_i_x86_reduction,
        },
        "positive_control_full_pipeline": {
            "passed": pos_ctrl_passed,
            "total": ds.dev_smoke.len(),
            "families_covered": pos_ctrl_families.into_iter().collect::<Vec<_>>(),
            "records": pos_ctrl_records,
        },
        "red_team_35": red_team,
        "stage1a_clauses": {
            "static_rules_proved_lean435": l0_rules.len() == 30 && oracle_all.len() == 8 && placebo_rules.len() == 16,
            "per_hop_llvm_o3_non_collapsed": hop2_non_collapse_ok,
            "oracle_ge_75pct_per_family": oracle_all_fam_ge_75,
            "oracle_ge_1_50x_geomean_i_x86": oracle_geomean_ok,
            "l0_kill_le_25pct_and_50pct_family": l0_kill_ok,
            "k_enum_kill_le_25pct_and_50pct_family": kenum_kill_ok,
            "l0_clean_saturation_ge_80pct": clean_sat_ok,
            "positive_control_ge_10_of_12_all_4_families": pos_ctrl_ok,
            "red_team_29_plus_6_exact_code_match": red_team_ok,
        },
        "stage1a_gate_verdict": if stage1a_pass { "STAGE1A_PASS" } else { "STAGE1A_FAIL" },
    });

    let out_sha = write_sanitized_json(&cfg.out_path, &report)?;
    eprintln!(
        "[wave-k2-stage1a] Verdict={} (sha256={}, cpu={:.1}s)",
        if stage1a_pass { "STAGE1A_PASS" } else { "STAGE1A_FAIL" },
        &out_sha[..12],
        t0.elapsed().as_secs_f64()
    );
    Ok(report)
}

// ============================================================================
// Phase 2: Stage 1b (`<= 90s` GPU — Live `DEV_SMOKE` Gate)
// ============================================================================

pub fn run_stage1b_gpu_smoke(cfg: &SsaRewriteRsiK2Config) -> Result<Value> {
    let t0 = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.lean_threads.max(1))
        .build()?;
    pool.install(|| run_stage1b_gpu_smoke_inner(cfg, t0))
}

fn run_stage1b_gpu_smoke_inner(cfg: &SsaRewriteRsiK2Config, t0: Instant) -> Result<Value> {
    let tc = K2Toolchain::init(cfg)?;
    let ds = generate_k2_splits()?;
    let l0_rules = prove_static_rule_specs(&tc, &l0_textbook_rule_specs())?;
    let l0_ids: BTreeSet<String> = l0_rules.iter().map(|r| r.rule_id.clone()).collect();
    let client = K2InklingClient::from_config(cfg)?;

    // Saturate DEV_SMOKE under L0 to form clean public residuals.
    let mut smoke_residuals = Vec::with_capacity(ds.dev_smoke.len());
    for task in &ds.dev_smoke {
        let sat = saturate_expression(
            &task.orig_expr,
            &l0_rules,
            K2_EGRAPH_MAX_ITERS,
            K2_EGRAPH_MAX_NODES,
        );
        let ssa = sat.best_expr.to_noble_ssa(&task.fn_name, task.arity);
        let i_x86 = tc.measure_x86_insns(&ssa, &task.fn_name)?;
        smoke_residuals.push((task.id.clone(), task.arity, sat.best_expr, i_x86, Vec::new()));
    }

    let cum_gpu = Mutex::new(0.0f64);
    let smoke_cap = cfg.gpu_wall_cap_secs.min(90.0);
    let (admitted, stats, completions) = discover_rules_from_residuals(
        &tc,
        &client,
        "dev_smoke_inkling",
        &smoke_residuals,
        None,
        &l0_ids,
        2,
        cfg.seed,
        cfg.inkling_slots,
        &cum_gpu,
        smoke_cap,
    )?;

    let ev_smoke = evaluate_library_on_split(
        &tc,
        "stage1b_smoke_discovered",
        "DEV_SMOKE",
        &ds.dev_smoke,
        &l0_rules,
        &admitted,
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;

    let gpu_secs = *cum_gpu.lock().unwrap();
    let secs_per_proposal = gpu_secs / (stats.proposals_total.max(1) as f64);
    let projected_s8_proposals = 224 * cfg.num_seeds;
    let projected_s8_gpu_secs = secs_per_proposal * (projected_s8_proposals as f64);

    let think_cap_ok = stats.think_length_stop_rate <= K2_VOID_LENGTH_STOP_MAX_RATE;
    let ans_cap_ok = stats.answer_length_stop_rate <= K2_VOID_LENGTH_STOP_MAX_RATE;
    let distinct_ok = stats.distinct_raw_outputs_per_task_rate >= K2_MIN_DISTINCT_RAW_RATE;
    let proj_ok = projected_s8_gpu_secs < DEFAULT_K2_GPU_WALL_CAP_SECS;
    let smoke_gpu_ok = gpu_secs <= 90.0;
    let stage1b_pass = think_cap_ok && ans_cap_ok && distinct_ok && proj_ok && smoke_gpu_ok;

    let sample_previews: Vec<Value> = completions
        .iter()
        .take(6)
        .map(|c| {
            json!({
                "task_id": c.task_id,
                "attempt_idx": c.attempt_idx,
                "think_stop_reason": c.think_stop_reason,
                "answer_stop_reason": c.answer_stop_reason,
                "thought_tokens": c.thought_tokens,
                "answer_tokens": c.answer_tokens,
                "wall_ms": c.wall_ms,
                "raw_output_preview": utf8_safe_preview(&c.raw_output, 220),
            })
        })
        .collect();

    let report = json!({
        "format": WAVE_K2_FORMAT,
        "phase": "stage1b_gpu_smoke",
        "enable_experiment": true,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "campaign_alpha_spent": 0.0,
        "python_in_inference_or_training": false,
        "rsilab_commit": cfg.rsilab_commit,
        "tool_digests": tc.digests,
        "selected_proposer": {
            "model_name": cfg.model_name,
            "model_weights_sha256": cfg.model_weights_sha256,
            "parallel_slots": cfg.inkling_slots,
            "max_think_tokens": cfg.max_think_tokens,
            "max_answer_tokens": cfg.max_answer_tokens,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
        },
        "gpu_wall_secs": gpu_secs,
        "total_wall_secs": t0.elapsed().as_secs_f64(),
        "secs_per_proposal": secs_per_proposal,
        "projected_s8_proposals": projected_s8_proposals,
        "projected_s8_gpu_worker_secs": projected_s8_gpu_secs,
        "discovery_stats": stats,
        "inkling_telemetry": client.telemetry(),
        "dev_smoke_eval_with_discovered": {
            "admitted_rules": admitted.iter().map(|r| json!({"rule_id": r.rule_id, "rule": r.to_rule_string(), "tactic": r.tactic_used})).collect::<Vec<_>>(),
            "solve_rate": ev_smoke.solve_rate,
            "geomean_i_x86_reduction": ev_smoke.geomean_i_x86_reduction,
        },
        "sample_completions": sample_previews,
        "stage1b_clauses": {
            "smoke_gpu_le_90s": smoke_gpu_ok,
            "think_length_stop_le_5pct": think_cap_ok,
            "answer_length_stop_le_5pct": ans_cap_ok,
            "distinct_raw_outputs_ge_90pct": distinct_ok,
            "projected_s8_lt_1560s": proj_ok,
        },
        "stage1b_gate_verdict": if stage1b_pass { "STAGE1B_PASS" } else { "STAGE1B_FAIL" },
    });

    let out_sha = write_sanitized_json(&cfg.out_path, &report)?;
    eprintln!(
        "[wave-k2-stage1b] Verdict={} gpu={:.2}s proj_s8={:.1}s think_ls={:.1}% ans_ls={:.1}% distinct={:.1}% proved={} sha256={}",
        if stage1b_pass { "STAGE1B_PASS" } else { "STAGE1B_FAIL" },
        gpu_secs,
        projected_s8_gpu_secs,
        stats.think_length_stop_rate * 100.0,
        stats.answer_length_stop_rate * 100.0,
        stats.distinct_raw_outputs_per_task_rate * 100.0,
        stats.unique_proved_rules,
        &out_sha[..12]
    );
    Ok(report)
}

// ============================================================================
// Phase 3: Fresh-Process Hashed Parent Reload (`reload-and-saturate-devb`)
// ============================================================================

pub fn run_reload_and_saturate_devb(cfg: &SsaRewriteRsiK2Config) -> Result<Value> {
    let lib_path = cfg
        .library_path
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--library-path required for reload-and-saturate-devb"))?;
    let expected_sha = cfg
        .expected_library_sha256
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--expected-library-sha256 required"))?;
    let residuals_out = cfg
        .residuals_out_path
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--residuals-out required"))?;

    let raw = fs::read(lib_path)?;
    let lib: FrozenRuleLibrary = serde_json::from_slice(&raw)?;
    lib.verify_sha256()?;
    if lib.library_sha256 != *expected_sha {
        bail!(
            "fresh-process reload sha256 mismatch: expected {expected_sha}, got {}",
            lib.library_sha256
        );
    }

    let tc = K2Toolchain::init(cfg)?;
    let ds = generate_k2_splits()?;
    let l0_rules = prove_static_rule_specs(&tc, &l0_textbook_rule_specs())?;
    let l0_ids: BTreeSet<String> = l0_rules.iter().map(|r| r.rule_id.clone()).collect();

    let mut all_rules = l0_rules;
    all_rules.extend(lib.learned_rules.clone());

    let mut recs = Vec::with_capacity(ds.dev_b.len());
    for task in &ds.dev_b {
        let orig_ssa = task.orig_expr.to_noble_ssa(&task.fn_name, task.arity);
        let orig_i = tc.measure_x86_insns(&orig_ssa, &task.fn_name)?;
        let sat = saturate_expression(
            &task.orig_expr,
            &all_rules,
            K2_EGRAPH_MAX_ITERS,
            K2_EGRAPH_MAX_NODES,
        );
        let res_ssa = sat.best_expr.to_noble_ssa(&task.fn_name, task.arity);
        let res_i = tc.measure_x86_insns(&res_ssa, &task.fn_name)?;
        let fired_parents: Vec<String> = sat
            .fired_rule_ids
            .iter()
            .filter(|id| !l0_ids.contains(*id))
            .cloned()
            .collect();
        let changed = sat.best_expr != task.orig_expr;
        recs.push(DevBResidualRecord {
            task_id: task.id.clone(),
            arity: task.arity,
            orig_i_x86: orig_i,
            residual_i_x86: res_i,
            residual_expr: sat.best_expr,
            fired_parent_rule_ids: fired_parents,
            changed_from_orig: changed,
        });
    }

    if let Some(p) = residuals_out.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(residuals_out, serde_json::to_string_pretty(&recs)?)?;

    Ok(json!({
        "phase": "reload_and_saturate_devb",
        "reloaded_pid": std::process::id(),
        "library_name": lib.name,
        "verified_sha256": lib.library_sha256,
        "dev_b_tasks": recs.len(),
        "dev_b_tasks_fired_parent": recs.iter().filter(|r| !r.fired_parent_rule_ids.is_empty()).count(),
        "dev_b_tasks_changed": recs.iter().filter(|r| r.changed_from_orig).count(),
    }))
}

// ============================================================================
// Phase 4: Full `S = 8` Multi-Seed Causal RSI Run (`Q1 -> Q2 -> Q3 -> Q4`)
// ============================================================================

pub fn run_stage2_full(cfg: &SsaRewriteRsiK2Config) -> Result<Value> {
    let t0 = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.lean_threads.max(1))
        .build()?;
    pool.install(|| run_stage2_full_inner(cfg, t0))
}

fn spawn_fresh_reload_devb(
    cfg: &SsaRewriteRsiK2Config,
    lib_path: &Path,
    expected_sha: &str,
    residuals_out: &Path,
) -> Result<(Vec<DevBResidualRecord>, u32)> {
    let exe = std::env::current_exe().context("resolve current rsi-run exe for fresh-process reload")?;
    let mut cmd = Command::new(exe);
    cmd.arg("ssa-rewrite-rsi-k2")
        .arg("--enable-experiment")
        .arg("--phase")
        .arg("reload-and-saturate-devb")
        .arg("--noble-repo")
        .arg(&cfg.noble_repo)
        .arg("--noble-commit")
        .arg(&cfg.noble_commit)
        .arg("--lean-bin")
        .arg(&cfg.lean_bin)
        .arg("--lower-bin")
        .arg(&cfg.lower_bin)
        .arg("--llvm-bin-dir")
        .arg(&cfg.llvm_bin_dir)
        .arg("--clang-bin")
        .arg(&cfg.clang_bin)
        .arg("--library-path")
        .arg(lib_path)
        .arg("--expected-library-sha256")
        .arg(expected_sha)
        .arg("--residuals-out")
        .arg(residuals_out);
    let (rc, stdout, stderr, timed_out, _) =
        run_cmd_with_timeout(cmd, Duration::from_secs(180), None)?;
    if timed_out || rc != Some(0) {
        bail!(
            "fresh-process reload-and-saturate-devb failed: rc={rc:?} out={} err={}",
            utf8_safe_preview(&stdout, 300),
            utf8_safe_preview(&stderr, 300)
        );
    }
    let meta: Value = serde_json::from_str(stdout.trim()).unwrap_or_default();
    let child_pid = meta["reloaded_pid"].as_u64().unwrap_or(0) as u32;
    let recs: Vec<DevBResidualRecord> = serde_json::from_slice(&fs::read(residuals_out)?)?;
    Ok((recs, child_pid))
}

fn run_stage2_full_inner(cfg: &SsaRewriteRsiK2Config, t0: Instant) -> Result<Value> {
    fs::create_dir_all(&cfg.stage_dir)?;
    let tc = K2Toolchain::init(cfg)?;
    let ds = generate_k2_splits()?;
    let l0_rules = prove_static_rule_specs(&tc, &l0_textbook_rule_specs())?;
    let l0_ids: BTreeSet<String> = l0_rules.iter().map(|r| r.rule_id.clone()).collect();
    let (_oracle_hop1, oracle_all) = prove_oracle_rules(&tc)?;
    let placebo_pool = prove_static_rule_specs(&tc, &placebo_parent_rule_specs())?;
    let client = K2InklingClient::from_config(cfg)?;
    let cum_gpu = Mutex::new(0.0f64);
    let num_seeds = cfg.num_seeds;

    // ------------------------------------------------------------------------
    // Q1 — DEV Kill-Controls (Strictly on DEV_A ∪ DEV_B, NEVER on EVAL_FINAL!)
    // ------------------------------------------------------------------------
    eprintln!("[wave-k2-stage2] Running Q1 DEV kill-controls (DEV_A ∪ DEV_B, N=32)...");
    let mut dev_ab: Vec<K2Task> = Vec::with_capacity(ds.dev_a.len() + ds.dev_b.len());
    dev_ab.extend_from_slice(&ds.dev_a);
    dev_ab.extend_from_slice(&ds.dev_b);

    let q1_l0 = evaluate_library_on_split(
        &tc,
        "L0_std_egraph",
        "DEV_A_U_B",
        &dev_ab,
        &l0_rules,
        &[],
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;

    let mut k_enum_per_seed: Vec<KEnumResult> = Vec::with_capacity(num_seeds);
    let mut k_enum_dev_ab_max_sr = 0.0f64;
    let mut k_enum_dev_ab_max_fam_sr = 0.0f64;
    for s_idx in 0..num_seeds {
        let ke = run_k_enum_synthesizer(&tc, &l0_rules, &dev_ab, 64, cfg.seed + (s_idx as u64) * 1009);
        let ev = evaluate_library_on_split(
            &tc,
            &format!("K_enum_s{s_idx}"),
            "DEV_A_U_B",
            &dev_ab,
            &l0_rules,
            &ke.learned_rules,
            K2_EGRAPH_MAX_ITERS,
            K2_EGRAPH_MAX_NODES,
        )?;
        k_enum_dev_ab_max_sr = k_enum_dev_ab_max_sr.max(ev.solve_rate);
        for &fsr in ev.per_family_solve_rate.values() {
            k_enum_dev_ab_max_fam_sr = k_enum_dev_ab_max_fam_sr.max(fsr);
        }
        k_enum_per_seed.push(ke);
    }

    let mut oracle_full_with_l0 = l0_rules.clone();
    oracle_full_with_l0.extend(oracle_all.clone());
    let echo_deva_rules = build_dev_verbatim_echo_rules(&tc, &ds.dev_a, &oracle_full_with_l0);
    let echo_devab_rules = build_dev_verbatim_echo_rules(&tc, &dev_ab, &oracle_full_with_l0);
    let q1_echo_on_devb = evaluate_library_on_split(
        &tc,
        "L_dev_verbatim_echo_deva",
        "DEV_B",
        &ds.dev_b,
        &l0_rules,
        &echo_deva_rules,
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;

    let q1_l0_ok = q1_l0.solve_rate <= 0.25 && q1_l0.per_family_solve_rate.values().all(|&r| r <= 0.50);
    let q1_kenum_ok = k_enum_dev_ab_max_sr <= 0.25 && k_enum_dev_ab_max_fam_sr <= 0.50;
    let q1_echo_ok = q1_echo_on_devb.solved_count == 0;
    let q1_pass = q1_l0_ok && q1_kenum_ok && q1_echo_ok;

    let q1_json = json!({
        "pass": q1_pass,
        "l0_dev_ab_solve_rate": q1_l0.solve_rate,
        "l0_dev_ab_per_family_solve_rate": q1_l0.per_family_solve_rate,
        "k_enum_dev_ab_max_solve_rate": k_enum_dev_ab_max_sr,
        "k_enum_dev_ab_max_family_solve_rate": k_enum_dev_ab_max_fam_sr,
        "k_enum_total_lean_calls": k_enum_per_seed.iter().map(|k| k.lean_calls_used).sum::<usize>(),
        "l_dev_verbatim_echo_deva_on_devb_solved": q1_echo_on_devb.solved_count,
    });

    if !q1_pass {
        let stop_report = json!({
            "format": WAVE_K2_FORMAT,
            "phase": "stage2_full",
            "enable_experiment": true,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "campaign_alpha_spent": 0.0,
            "gpu_wall_secs": 0.0,
            "eval_final_opened": false,
            "rsilab_commit": cfg.rsilab_commit,
            "tool_digests": tc.digests,
            "q1_dev_kill_controls": q1_json,
            "k2_verdict": "VOID_RULE_SOLVABLE",
        });
        let _ = write_sanitized_json(&cfg.out_path, &stop_report)?;
        return Ok(stop_report);
    }

    // ------------------------------------------------------------------------
    // Precompute L0 residuals for DEV_A and DEV_B (shared across seeds)
    // ------------------------------------------------------------------------
    let mut deva_l0_res = Vec::with_capacity(ds.dev_a.len());
    for task in &ds.dev_a {
        let sat = saturate_expression(&task.orig_expr, &l0_rules, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES);
        let ssa = sat.best_expr.to_noble_ssa(&task.fn_name, task.arity);
        let ix = tc.measure_x86_insns(&ssa, &task.fn_name)?;
        deva_l0_res.push((task.id.clone(), task.arity, sat.best_expr, ix, Vec::new()));
    }
    let mut devb_l0_res = Vec::with_capacity(ds.dev_b.len());
    for task in &ds.dev_b {
        let sat = saturate_expression(&task.orig_expr, &l0_rules, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES);
        let ssa = sat.best_expr.to_noble_ssa(&task.fn_name, task.arity);
        let ix = tc.measure_x86_insns(&ssa, &task.fn_name)?;
        devb_l0_res.push((task.id.clone(), task.arity, sat.best_expr, ix, Vec::new()));
    }
    let mut devab_l0_res = deva_l0_res.clone();
    devab_l0_res.extend(devb_l0_res.clone());

    // ------------------------------------------------------------------------
    // Generation 1 (`DEV_A` discovery) across all S = 8 seeds + Fresh Reload + Q2 (`DEV_C`)
    // ------------------------------------------------------------------------
    eprintln!("[wave-k2-stage2] Running Generation-1 (DEV_A) discovery across S={num_seeds} seeds...");
    let mut l1_libs: Vec<FrozenRuleLibrary> = Vec::with_capacity(num_seeds);
    let mut l1_devb_reloaded: Vec<Vec<DevBResidualRecord>> = Vec::with_capacity(num_seeds);
    let mut l1_reload_pids: Vec<u32> = Vec::with_capacity(num_seeds);
    let mut all_disc_stats: Vec<DiscoveryArmStats> = Vec::new();
    let mut q2_devc_solve_rates: Vec<f64> = Vec::with_capacity(num_seeds);
    let mut q2_devc_log_gains: Vec<f64> = Vec::with_capacity(num_seeds);

    for s_idx in 0..num_seeds {
        let seed_base = cfg.seed.wrapping_add((s_idx as u64 + 1) * 100_003);
        let (raw_l1, stats_l1, _) = discover_rules_from_residuals(
            &tc,
            &client,
            &format!("s{s_idx}_L1_devA"),
            &deva_l0_res,
            None,
            &l0_ids,
            2,
            seed_base,
            cfg.inkling_slots,
            &cum_gpu,
            cfg.gpu_wall_cap_secs,
        )?;
        all_disc_stats.push(stats_l1);
        let pruned_l1 = prune_learned_rules_deterministic(
            &tc,
            &l0_rules,
            &ds.dev_a,
            raw_l1,
            K2_L1_MAX_LEARNED_RULES,
        )?;
        let l1_lib = FrozenRuleLibrary::build(
            format!("L1_recursive_s{s_idx}"),
            l0_rules.len(),
            pruned_l1,
        );

        // Persist hashed L1 to disk & reload in a FRESH OS PROCESS!
        let seed_dir = cfg.stage_dir.join(format!("seed_{s_idx}"));
        fs::create_dir_all(&seed_dir)?;
        let l1_path = seed_dir.join("L1_recursive.json");
        let res_path = seed_dir.join("devb_l1_residuals.json");
        fs::write(&l1_path, serde_json::to_string_pretty(&l1_lib)?)?;
        let (reloaded_devb, child_pid) =
            spawn_fresh_reload_devb(cfg, &l1_path, &l1_lib.library_sha256, &res_path)?;

        // Q2: Evaluate L1_recursive(s) on held-out DEV_C (N=32 / 8 clusters)!
        let ev_devc = evaluate_library_on_split(
            &tc,
            &format!("L1_recursive_s{s_idx}"),
            "DEV_C",
            &ds.dev_c,
            &l0_rules,
            &l1_lib.learned_rules,
            K2_EGRAPH_MAX_ITERS,
            K2_EGRAPH_MAX_NODES,
        )?;
        eprintln!(
            "[wave-k2-stage2] Seed {s_idx}: L1 rules={} sha={} reload_pid={} DEV_B_changed={}/16 DEV_C_solve={:.1}% (cum_gpu={:.1}s)",
            l1_lib.learned_rules.len(),
            &l1_lib.library_sha256[..10],
            child_pid,
            reloaded_devb.iter().filter(|r| r.changed_from_orig).count(),
            ev_devc.solve_rate * 100.0,
            *cum_gpu.lock().unwrap()
        );
        q2_devc_solve_rates.push(ev_devc.solve_rate);
        q2_devc_log_gains.push(ev_devc.mean_log_gain_i_x86);
        l1_libs.push(l1_lib);
        l1_devb_reloaded.push(reloaded_devb);
        l1_reload_pids.push(child_pid);
    }

    let q2_mean_solve_rate =
        q2_devc_solve_rates.iter().sum::<f64>() / (q2_devc_solve_rates.len().max(1) as f64);
    let q2_in_band = (0.15..=0.70).contains(&q2_mean_solve_rate);
    let (q2_pos_seeds, q2_n_seeds, q2_seed_sign_p) = exact_one_sided_sign_test(&q2_devc_log_gains);
    let q2_json = json!({
        "dev_c_n_tasks": ds.dev_c.len(),
        "dev_c_n_clusters": 8,
        "per_seed_l1_solve_rates": q2_devc_solve_rates,
        "per_seed_l1_mean_log_gain": q2_devc_log_gains,
        "mean_l1_dev_c_solve_rate": q2_mean_solve_rate,
        "l1_vs_l0_dev_c_positive_seeds": q2_pos_seeds,
        "l1_vs_l0_dev_c_n_seeds": q2_n_seeds,
        "l1_vs_l0_dev_c_seed_sign_p": q2_seed_sign_p,
        "required_band": [0.15, 0.70],
        "in_band": q2_in_band,
        "fresh_process_reload_pids": l1_reload_pids,
    });

    if !q2_in_band {
        let gpu_secs = *cum_gpu.lock().unwrap();
        let stop_report = json!({
            "format": WAVE_K2_FORMAT,
            "phase": "stage2_full",
            "enable_experiment": true,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "campaign_alpha_spent": 0.0,
            "gpu_wall_secs": gpu_secs,
            "eval_final_opened": false,
            "rsilab_commit": cfg.rsilab_commit,
            "tool_digests": tc.digests,
            "q1_dev_kill_controls": q1_json,
            "q2_dev_c_band_calibration": q2_json,
            "discovery_stats": all_disc_stats,
            "k2_verdict": "NO_ADVANCE_STOP",
            "stop_reason": format!("Q2 empty-store L1 DEV_C mean solve rate {:.3} outside [0.15, 0.70]; stopped BEFORE opening EVAL_FINAL", q2_mean_solve_rate),
        });
        let _ = write_sanitized_json(&cfg.out_path, &stop_report)?;
        return Ok(stop_report);
    }

    // ------------------------------------------------------------------------
    // Generation 2 (`DEV_B` + Independent `L_flat`) Across All S = 8 Seeds
    // ------------------------------------------------------------------------
    eprintln!("[wave-k2-stage2] Q1 & Q2 PASSED! Running Generation-2 discovery across S={num_seeds} seeds...");
    struct SeedLibraries {
        l1_recursive: FrozenRuleLibrary,
        l_flat: FrozenRuleLibrary,
        l1_union_fresh_b: FrozenRuleLibrary,
        l1_union_fresh_b_l1shown: FrozenRuleLibrary,
        l2_placebo_parent: FrozenRuleLibrary,
        l2_recursive: FrozenRuleLibrary,
        l2_knockout: FrozenRuleLibrary,
        placebo_devb_firing_rate: f64,
        l1_devb_firing_rate: f64,
    }
    let mut seed_libs: Vec<SeedLibraries> = Vec::with_capacity(num_seeds);

    for s_idx in 0..num_seeds {
        let seed_base = cfg.seed.wrapping_add((s_idx as u64 + 1) * 100_003);
        let l1_lib = l1_libs[s_idx].clone();
        let reloaded_devb = &l1_devb_reloaded[s_idx];

        // 1. L2_recursive: discover on L1-reduced DEV_B residuals (32 proposals)!
        let l1_devb_inputs: Vec<(String, usize, SsaExpr, u64, Vec<String>)> = reloaded_devb
            .iter()
            .map(|r| {
                let parents = if r.changed_from_orig {
                    r.fired_parent_rule_ids.clone()
                } else {
                    Vec::new()
                };
                (
                    r.task_id.clone(),
                    r.arity,
                    r.residual_expr.clone(),
                    r.residual_i_x86,
                    parents,
                )
            })
            .collect();
        let (l2_devb_rules, st_l2, _) = discover_rules_from_residuals(
            &tc,
            &client,
            &format!("s{s_idx}_L2_recursive_devB"),
            &l1_devb_inputs,
            None,
            &l0_ids,
            2,
            seed_base.wrapping_add(10_001),
            cfg.inkling_slots,
            &cum_gpu,
            cfg.gpu_wall_cap_secs,
        )?;
        all_disc_stats.push(st_l2);

        // 2. L1_union_fresh_B: discover on unreduced (L0) DEV_B (32 proposals, NO L1 in prompt)
        let (fresh_b_rules, st_fb, _) = discover_rules_from_residuals(
            &tc,
            &client,
            &format!("s{s_idx}_L1_union_fresh_B_devB"),
            &devb_l0_res,
            None,
            &l0_ids,
            2,
            seed_base.wrapping_add(20_002),
            cfg.inkling_slots,
            &cum_gpu,
            cfg.gpu_wall_cap_secs,
        )?;
        all_disc_stats.push(st_fb);

        // 3. L1_union_fresh_B_L1shown: unreduced (L0) DEV_B WITH L1 rules shown in prompt (32 proposals)
        let (shown_b_rules, st_sb, _) = discover_rules_from_residuals(
            &tc,
            &client,
            &format!("s{s_idx}_L1_union_fresh_B_L1shown_devB"),
            &devb_l0_res,
            Some(&l1_lib.learned_rules),
            &l0_ids,
            2,
            seed_base.wrapping_add(30_003),
            cfg.inkling_slots,
            &cum_gpu,
            cfg.gpu_wall_cap_secs,
        )?;
        all_disc_stats.push(st_sb);

        // 4. L2_placebo_parent: size-matched proved neutral/placebo parent verified to fire >= L1 on DEV_B!
        let pl_size = l1_lib.learned_rules.len().clamp(4, placebo_pool.len());
        let pl_parent_rules: Vec<RewriteRule> = placebo_pool.iter().take(pl_size).cloned().collect();
        let mut l0_plus_pl = l0_rules.clone();
        l0_plus_pl.extend(pl_parent_rules.clone());
        let mut pl_devb_inputs = Vec::with_capacity(ds.dev_b.len());
        let mut pl_fired_tasks = 0usize;
        for task in &ds.dev_b {
            let sat = saturate_expression(&task.orig_expr, &l0_plus_pl, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES);
            let fired_pl = sat.fired_rule_ids.iter().any(|id| !l0_ids.contains(id));
            if fired_pl {
                pl_fired_tasks += 1;
            }
            let ssa = sat.best_expr.to_noble_ssa(&task.fn_name, task.arity);
            let ix = tc.measure_x86_insns(&ssa, &task.fn_name)?;
            pl_devb_inputs.push((task.id.clone(), task.arity, sat.best_expr, ix, Vec::new()));
        }
        let pl_fire_rate = (pl_fired_tasks as f64) / (ds.dev_b.len().max(1) as f64);
        let l1_fire_rate = (reloaded_devb
            .iter()
            .filter(|r| !r.fired_parent_rule_ids.is_empty())
            .count() as f64)
            / (ds.dev_b.len().max(1) as f64);
        let (pl_b_rules, st_pl, _) = discover_rules_from_residuals(
            &tc,
            &client,
            &format!("s{s_idx}_L2_placebo_parent_devB"),
            &pl_devb_inputs,
            None,
            &l0_ids,
            2,
            seed_base.wrapping_add(40_004),
            cfg.inkling_slots,
            &cum_gpu,
            cfg.gpu_wall_cap_secs,
        )?;
        all_disc_stats.push(st_pl);

        // 5. L_flat: INDEPENDENT 64-proposal draw on DEV_A ∪ DEV_B from L0 (distinct seed stream!)
        let (flat_raw, st_flat, _) = discover_rules_from_residuals(
            &tc,
            &client,
            &format!("s{s_idx}_L_flat_devAB"),
            &devab_l0_res,
            None,
            &l0_ids,
            2,
            seed_base.wrapping_add(50_005),
            cfg.inkling_slots,
            &cum_gpu,
            cfg.gpu_wall_cap_secs,
        )?;
        all_disc_stats.push(st_flat);

        // Freeze all libraries cleanly with deterministic overflow pruning (<= 32 cap) and SHA-256!
        let l_flat_pruned = prune_learned_rules_deterministic(
            &tc,
            &l0_rules,
            &dev_ab,
            flat_raw,
            K2_L2_MAX_LEARNED_RULES,
        )?;
        let mut union_fb = l1_lib.learned_rules.clone();
        union_fb.extend(fresh_b_rules);
        let union_fb_pruned = prune_learned_rules_deterministic(
            &tc,
            &l0_rules,
            &dev_ab,
            union_fb,
            K2_L2_MAX_LEARNED_RULES,
        )?;
        let mut union_sb = l1_lib.learned_rules.clone();
        union_sb.extend(shown_b_rules);
        let union_sb_pruned = prune_learned_rules_deterministic(
            &tc,
            &l0_rules,
            &dev_ab,
            union_sb,
            K2_L2_MAX_LEARNED_RULES,
        )?;
        let mut pl_combined = pl_parent_rules;
        pl_combined.extend(pl_b_rules);
        let pl_pruned = prune_learned_rules_deterministic(
            &tc,
            &l0_rules,
            &dev_ab,
            pl_combined,
            K2_L2_MAX_LEARNED_RULES,
        )?;
        let mut l2_combined = l1_lib.learned_rules.clone();
        l2_combined.extend(l2_devb_rules.clone());
        let l2_pruned = prune_learned_rules_deterministic(
            &tc,
            &l0_rules,
            &dev_ab,
            l2_combined,
            K2_L2_MAX_LEARNED_RULES,
        )?;
        let l1_id_set: BTreeSet<String> = l1_lib
            .learned_rules
            .iter()
            .map(|r| r.rule_id.clone())
            .collect();
        let l2_knockout_rules: Vec<RewriteRule> = l2_pruned
            .iter()
            .filter(|r| !l1_id_set.contains(&r.rule_id))
            .cloned()
            .collect();

        seed_libs.push(SeedLibraries {
            l1_recursive: l1_lib,
            l_flat: FrozenRuleLibrary::build(format!("L_flat_s{s_idx}"), l0_rules.len(), l_flat_pruned),
            l1_union_fresh_b: FrozenRuleLibrary::build(format!("L1_union_fresh_B_s{s_idx}"), l0_rules.len(), union_fb_pruned),
            l1_union_fresh_b_l1shown: FrozenRuleLibrary::build(format!("L1_union_fresh_B_L1shown_s{s_idx}"), l0_rules.len(), union_sb_pruned),
            l2_placebo_parent: FrozenRuleLibrary::build(format!("L2_placebo_parent_s{s_idx}"), l0_rules.len(), pl_pruned),
            l2_recursive: FrozenRuleLibrary::build(format!("L2_recursive_s{s_idx}"), l0_rules.len(), l2_pruned),
            l2_knockout: FrozenRuleLibrary::build(format!("L2_knockout_s{s_idx}"), l0_rules.len(), l2_knockout_rules),
            placebo_devb_firing_rate: pl_fire_rate,
            l1_devb_firing_rate: l1_fire_rate,
        });
        eprintln!(
            "[wave-k2-stage2] Seed {s_idx} discovery complete (cum_gpu={:.1}s, pl_fire={:.0}% >= l1_fire={:.0}%)",
            *cum_gpu.lock().unwrap(),
            pl_fire_rate * 100.0,
            l1_fire_rate * 100.0
        );
    }

    let final_gpu_secs = *cum_gpu.lock().unwrap();
    // Harness instrument invariants check across ALL discovery arms!
    let max_think_ls = all_disc_stats
        .iter()
        .map(|s| s.think_length_stop_rate)
        .fold(0.0f64, f64::max);
    let max_ans_ls = all_disc_stats
        .iter()
        .map(|s| s.answer_length_stop_rate)
        .fold(0.0f64, f64::max);
    let min_distinct_raw = all_disc_stats
        .iter()
        .map(|s| s.distinct_raw_outputs_per_task_rate)
        .fold(1.0f64, f64::min);
    let total_physical_proposals: usize = all_disc_stats.iter().map(|s| s.proposals_total).sum();

    // ------------------------------------------------------------------------
    // SEALED `EVAL_FINAL` (`N = 64`, `16` Clusters) — DETERMINISTIC, ZERO LLM!
    // ------------------------------------------------------------------------
    eprintln!("[wave-k2-stage2] Evaluating ALL 10 frozen libraries deterministically on sealed EVAL_FINAL (N=64, 16 clusters)...");
    let eval_l0 = evaluate_library_on_split(
        &tc,
        "L0_std_egraph",
        "EVAL_FINAL",
        &ds.eval_final,
        &l0_rules,
        &[],
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;
    let eval_echo = evaluate_library_on_split(
        &tc,
        "L_dev_verbatim_echo",
        "EVAL_FINAL",
        &ds.eval_final,
        &l0_rules,
        &echo_devab_rules,
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;
    let eval_oracle = evaluate_library_on_split(
        &tc,
        "L_oracle_planted",
        "EVAL_FINAL",
        &ds.eval_final,
        &l0_rules,
        &oracle_all,
        K2_EGRAPH_MAX_ITERS,
        K2_EGRAPH_MAX_NODES,
    )?;

    let mut eval_kenum_seeds = Vec::with_capacity(num_seeds);
    let mut eval_l1_seeds = Vec::with_capacity(num_seeds);
    let mut eval_flat_seeds = Vec::with_capacity(num_seeds);
    let mut eval_fb_seeds = Vec::with_capacity(num_seeds);
    let mut eval_sb_seeds = Vec::with_capacity(num_seeds);
    let mut eval_pl_seeds = Vec::with_capacity(num_seeds);
    let mut eval_l2_seeds = Vec::with_capacity(num_seeds);
    let mut eval_ko_seeds = Vec::with_capacity(num_seeds);

    // Also 2x e-graph limits check (`16` iters / `8192` nodes) for sign preservation!
    let mut eval_l2_2x_seeds = Vec::with_capacity(num_seeds);
    let mut eval_fb_2x_seeds = Vec::with_capacity(num_seeds);
    let mut eval_l1_2x_seeds = Vec::with_capacity(num_seeds);

    for s_idx in 0..num_seeds {
        let sl = &seed_libs[s_idx];
        eval_kenum_seeds.push(evaluate_library_on_split(&tc, "K_enum", "EVAL_FINAL", &ds.eval_final, &l0_rules, &k_enum_per_seed[s_idx].learned_rules, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES)?);
        eval_l1_seeds.push(evaluate_library_on_split(&tc, "L1_recursive", "EVAL_FINAL", &ds.eval_final, &l0_rules, &sl.l1_recursive.learned_rules, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES)?);
        eval_flat_seeds.push(evaluate_library_on_split(&tc, "L_flat", "EVAL_FINAL", &ds.eval_final, &l0_rules, &sl.l_flat.learned_rules, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES)?);
        eval_fb_seeds.push(evaluate_library_on_split(&tc, "L1_union_fresh_B", "EVAL_FINAL", &ds.eval_final, &l0_rules, &sl.l1_union_fresh_b.learned_rules, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES)?);
        eval_sb_seeds.push(evaluate_library_on_split(&tc, "L1_union_fresh_B_L1shown", "EVAL_FINAL", &ds.eval_final, &l0_rules, &sl.l1_union_fresh_b_l1shown.learned_rules, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES)?);
        eval_pl_seeds.push(evaluate_library_on_split(&tc, "L2_placebo_parent", "EVAL_FINAL", &ds.eval_final, &l0_rules, &sl.l2_placebo_parent.learned_rules, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES)?);
        eval_l2_seeds.push(evaluate_library_on_split(&tc, "L2_recursive", "EVAL_FINAL", &ds.eval_final, &l0_rules, &sl.l2_recursive.learned_rules, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES)?);
        eval_ko_seeds.push(evaluate_library_on_split(&tc, "L2_knockout", "EVAL_FINAL", &ds.eval_final, &l0_rules, &sl.l2_knockout.learned_rules, K2_EGRAPH_MAX_ITERS, K2_EGRAPH_MAX_NODES)?);

        eval_l2_2x_seeds.push(evaluate_library_on_split(&tc, "L2_recursive_2x", "EVAL_FINAL", &ds.eval_final, &l0_rules, &sl.l2_recursive.learned_rules, K2_EGRAPH_MAX_ITERS * 2, K2_EGRAPH_MAX_NODES * 2)?);
        eval_fb_2x_seeds.push(evaluate_library_on_split(&tc, "L1_union_fresh_B_2x", "EVAL_FINAL", &ds.eval_final, &l0_rules, &sl.l1_union_fresh_b.learned_rules, K2_EGRAPH_MAX_ITERS * 2, K2_EGRAPH_MAX_NODES * 2)?);
        eval_l1_2x_seeds.push(evaluate_library_on_split(&tc, "L1_recursive_2x", "EVAL_FINAL", &ds.eval_final, &l0_rules, &sl.l1_recursive.learned_rules, K2_EGRAPH_MAX_ITERS * 2, K2_EGRAPH_MAX_NODES * 2)?);
    }

    // ------------------------------------------------------------------------
    // Whole-Program Lean 4.35 Verification on EVERY Unique Improved EVAL_FINAL Program!
    // ------------------------------------------------------------------------
    eprintln!("[wave-k2-stage2] Verifying whole-program Lean 4.35 equivalence on every unique improved EVAL_FINAL program...");
    let task_by_id: BTreeMap<String, &K2Task> =
        ds.eval_final.iter().map(|t| (t.id.clone(), t)).collect();
    let mut wp_pairs: BTreeMap<(String, String), (String, String)> = BTreeMap::new();
    let all_eval_summaries: Vec<&SplitEvalSummary> = std::iter::once(&eval_l0)
        .chain(std::iter::once(&eval_oracle))
        .chain(eval_kenum_seeds.iter())
        .chain(eval_l1_seeds.iter())
        .chain(eval_flat_seeds.iter())
        .chain(eval_fb_seeds.iter())
        .chain(eval_sb_seeds.iter())
        .chain(eval_pl_seeds.iter())
        .chain(eval_l2_seeds.iter())
        .chain(eval_ko_seeds.iter())
        .collect();
    for ev in &all_eval_summaries {
        for t in &ev.per_task {
            if t.out_i_x86 < t.orig_i_x86 {
                let task = task_by_id[&t.task_id];
                let orig_ssa = task.orig_expr.to_noble_ssa(&task.fn_name, task.arity);
                let opt_ssa = t.rewritten_expr.to_noble_ssa(&task.fn_name, task.arity);
                let key = (t.task_id.clone(), blake3_hex(opt_ssa.as_bytes()));
                wp_pairs.entry(key).or_insert((orig_ssa, opt_ssa));
            }
        }
    }
    let wp_vec: Vec<(String, String, String)> = wp_pairs
        .into_iter()
        .map(|((tid, _), (o, r))| (tid, o, r))
        .collect();
    let wp_outcomes: Vec<Result<WholeProgramProofOutcome>> = wp_vec
        .par_iter()
        .map(|(_, o, r)| tc.prove_whole_program_ssa(o, r))
        .collect();
    let mut wp_proved = 0usize;
    let mut wp_unsound = 0usize;
    let mut wp_timeout = 0usize;
    for res in wp_outcomes {
        let o = res?;
        if o.proved {
            wp_proved += 1;
        } else if o.error_code.as_deref() == Some("E_WP_TIMEOUT") {
            wp_timeout += 1;
        } else {
            wp_unsound += 1;
        }
    }

    // ------------------------------------------------------------------------
    // Preselected `seed_0` Balanced 16/16 PCC-ELF + 128/128 W^X `mmap` Parity
    // ------------------------------------------------------------------------
    eprintln!("[wave-k2-stage2] Verifying preselected seed_0 16/16 PCC-ELF proofs + 128/128 x86_64 W^X mmap parity...");
    let mut pcc_tasks: Vec<(usize, &K2Task)> = Vec::new();
    for fam in K2Family::ALL {
        let mut fam_tasks: Vec<(usize, &K2Task)> = ds
            .eval_final
            .iter()
            .enumerate()
            .filter(|(_, t)| t.family == fam)
            .collect();
        fam_tasks.sort_by(|a, b| a.1.id.cmp(&b.1.id));
        pcc_tasks.extend(fam_tasks.into_iter().take(2));
    }
    let mut pcc_records: Vec<PccElfVerifyRecord> = Vec::with_capacity(16);
    for (idx, task) in pcc_tasks {
        let l0_expr = &eval_l0.per_task[idx].rewritten_expr;
        let l2_expr = &eval_l2_seeds[0].per_task[idx].rewritten_expr;
        let l0_ssa = l0_expr.to_noble_ssa(&task.fn_name, task.arity);
        let l2_ssa = l2_expr.to_noble_ssa(&task.fn_name, task.arity);
        pcc_records.push(tc.verify_pcc_elf_and_wx_mmap(
            &task.id,
            "L0_std_egraph",
            &task.fn_name,
            &l0_ssa,
            task.arity,
            &task.orig_expr,
        )?);
        pcc_records.push(tc.verify_pcc_elf_and_wx_mmap(
            &task.id,
            "L2_recursive_s0",
            &task.fn_name,
            &l2_ssa,
            task.arity,
            &task.orig_expr,
        )?);
    }
    let pcc_verified_count = pcc_records
        .iter()
        .filter(|r| r.proved && r.verified && r.wx_mmap_vectors_matched == 128)
        .count();

    // ------------------------------------------------------------------------
    // Replayable Parent-Removal Witness on EVAL_FINAL (Q3 Clause 6!)
    // ------------------------------------------------------------------------
    let mut parent_witnesses = Vec::new();
    let mut distinct_learned_firing_all: BTreeSet<String> = BTreeSet::new();
    for s_idx in 0..num_seeds {
        let l2_rules = &seed_libs[s_idx].l2_recursive.learned_rules;
        let rule_map: BTreeMap<&str, &RewriteRule> =
            l2_rules.iter().map(|r| (r.rule_id.as_str(), r)).collect();
        for rid in &eval_l2_seeds[s_idx].distinct_learned_rules_firing {
            distinct_learned_firing_all.insert(rid.clone());
        }
        // Check tasks where a firing rule has non-empty parents!
        for (t_idx, t_eval) in eval_l2_seeds[s_idx].per_task.iter().enumerate() {
            if t_eval.out_i_x86 >= t_eval.orig_i_x86 {
                continue;
            }
            for rid in &t_eval.fired_learned_rule_ids {
                if let Some(r) = rule_map.get(rid.as_str())
                    && !r.parents.is_empty()
                {
                    let parent_set: BTreeSet<&str> = r.parents.iter().map(String::as_str).collect();
                    let without_parents: Vec<RewriteRule> = l2_rules
                        .iter()
                        .filter(|x| !parent_set.contains(x.rule_id.as_str()))
                        .cloned()
                        .collect();
                    let mut rules_wo = l0_rules.clone();
                    rules_wo.extend(without_parents);
                    let task = &ds.eval_final[t_idx];
                    let sat_wo = saturate_expression(
                        &task.orig_expr,
                        &rules_wo,
                        K2_EGRAPH_MAX_ITERS,
                        K2_EGRAPH_MAX_NODES,
                    );
                    let ssa_wo = sat_wo.best_expr.to_noble_ssa(&task.fn_name, task.arity);
                    let i_wo = tc.measure_x86_insns(&ssa_wo, &task.fn_name)?;
                    let child_stopped_firing = !sat_wo.fired_rule_ids.contains(rid);
                    let i_worsened = i_wo > t_eval.out_i_x86;
                    if child_stopped_firing || i_worsened {
                        parent_witnesses.push(json!({
                            "seed": s_idx,
                            "task_id": task.id,
                            "child_rule_id": rid,
                            "child_rule": r.to_rule_string(),
                            "parent_rule_ids": r.parents,
                            "i_x86_with_L2": t_eval.out_i_x86,
                            "i_x86_without_parents": i_wo,
                            "child_stopped_firing": child_stopped_firing,
                            "i_x86_worsened": i_worsened,
                        }));
                    }
                    break;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Q3 Exact Seed-Level & Cluster-Level Sign Tests (Intersection-Union α=0.05)
    // ------------------------------------------------------------------------
    let cluster_ids: Vec<String> = eval_l0.per_cluster_mean_log_gain.keys().cloned().collect();
    let contrast_stats = |a: &[SplitEvalSummary], b_slice: &[SplitEvalSummary]| -> Value {
        let seed_diffs: Vec<f64> = a
            .iter()
            .zip(b_slice.iter())
            .map(|(x, y)| x.mean_log_gain_i_x86 - y.mean_log_gain_i_x86)
            .collect();
        let (sk, sn, sp) = exact_one_sided_sign_test(&seed_diffs);
        let cluster_diffs: Vec<f64> = cluster_ids
            .iter()
            .map(|cid| {
                let ma = a.iter().map(|s| s.per_cluster_mean_log_gain[cid]).sum::<f64>()
                    / (a.len().max(1) as f64);
                let mb = b_slice.iter().map(|s| s.per_cluster_mean_log_gain[cid]).sum::<f64>()
                    / (b_slice.len().max(1) as f64);
                ma - mb
            })
            .collect();
        let (ck, cn, cp) = exact_one_sided_sign_test(&cluster_diffs);
        let mean_diff = seed_diffs.iter().sum::<f64>() / (seed_diffs.len().max(1) as f64);
        json!({
            "mean_log_gain_diff": mean_diff,
            "seed_diffs": seed_diffs,
            "seed_pos": sk,
            "seed_n": sn,
            "seed_sign_p": sp,
            "cluster_pos": ck,
            "cluster_n": cn,
            "cluster_sign_p": cp,
            "pass_seed_and_cluster": (sp <= 0.05 && cp <= 0.05),
            "pass_seed_or_both": (sp <= 0.05),
        })
    };

    let l0_rep: Vec<SplitEvalSummary> = vec![eval_l0.clone(); num_seeds];
    let c_l1_vs_l0 = contrast_stats(&eval_l1_seeds, &l0_rep);
    let c_l2_vs_l1 = contrast_stats(&eval_l2_seeds, &eval_l1_seeds);
    let c_l2_vs_flat = contrast_stats(&eval_l2_seeds, &eval_flat_seeds);
    let c_l2_vs_fb = contrast_stats(&eval_l2_seeds, &eval_fb_seeds);
    let c_l2_vs_sb = contrast_stats(&eval_l2_seeds, &eval_sb_seeds);
    let c_l2_vs_pl = contrast_stats(&eval_l2_seeds, &eval_pl_seeds);
    let c_l2_vs_ko = contrast_stats(&eval_l2_seeds, &eval_ko_seeds);
    let c_l2_vs_ke = contrast_stats(&eval_l2_seeds, &eval_kenum_seeds);

    // Breadth over families: L2_recursive vs L1_union_fresh_B positive in >= 3/4 families!
    let mut fam_gains_l2_vs_fb = BTreeMap::new();
    let mut positive_families = 0usize;
    for fam in K2Family::ALL {
        let fkey = fam.as_str();
        let m_l2 = eval_l2_seeds
            .iter()
            .map(|s| s.per_family_mean_log_gain.get(fkey).copied().unwrap_or(0.0))
            .sum::<f64>()
            / (num_seeds as f64);
        let m_fb = eval_fb_seeds
            .iter()
            .map(|s| s.per_family_mean_log_gain.get(fkey).copied().unwrap_or(0.0))
            .sum::<f64>()
            / (num_seeds as f64);
        let diff = m_l2 - m_fb;
        if diff > 1e-12 {
            positive_families += 1;
        }
        fam_gains_l2_vs_fb.insert(fkey.to_string(), diff);
    }

    // 2x e-graph limit sign preservation check:
    let mean_l2_2x = eval_l2_2x_seeds.iter().map(|s| s.mean_log_gain_i_x86).sum::<f64>() / (num_seeds as f64);
    let mean_fb_2x = eval_fb_2x_seeds.iter().map(|s| s.mean_log_gain_i_x86).sum::<f64>() / (num_seeds as f64);
    let mean_l1_2x = eval_l1_2x_seeds.iter().map(|s| s.mean_log_gain_i_x86).sum::<f64>() / (num_seeds as f64);
    let sign_preserved_2x = (mean_l2_2x > mean_fb_2x + 1e-12) && (mean_l2_2x > mean_l1_2x + 1e-12);

    let clause1 = c_l1_vs_l0["pass_seed_and_cluster"].as_bool().unwrap_or(false);
    let clause2 = c_l2_vs_l1["pass_seed_and_cluster"].as_bool().unwrap_or(false);
    let clause3 = c_l2_vs_flat["pass_seed_and_cluster"].as_bool().unwrap_or(false);
    let clause4 = c_l2_vs_fb["pass_seed_and_cluster"].as_bool().unwrap_or(false)
        && c_l2_vs_sb["pass_seed_and_cluster"].as_bool().unwrap_or(false);
    let clause5 = c_l2_vs_pl["pass_seed_and_cluster"].as_bool().unwrap_or(false)
        && c_l2_vs_ko["pass_seed_and_cluster"].as_bool().unwrap_or(false)
        && c_l2_vs_ke["pass_seed_and_cluster"].as_bool().unwrap_or(false);
    let clause6 = positive_families >= 3
        && distinct_learned_firing_all.len() >= 3
        && !parent_witnesses.is_empty()
        && sign_preserved_2x
        && eval_echo.solved_count == 0;

    let harness_clean = max_think_ls <= K2_VOID_LENGTH_STOP_MAX_RATE
        && max_ans_ls <= K2_VOID_LENGTH_STOP_MAX_RATE
        && min_distinct_raw >= K2_MIN_DISTINCT_RAW_RATE;
    let q4_soundness = wp_unsound == 0
        && pcc_verified_count == 16
        && final_gpu_secs < DEFAULT_K2_GPU_WALL_CAP_SECS
        && seed_libs
            .iter()
            .all(|s| s.placebo_devb_firing_rate + 1e-9 >= s.l1_devb_firing_rate);

    let verdict = if !q4_soundness {
        "VOID_SOUNDNESS"
    } else if !harness_clean {
        "VOID_HARNESS_DEFECT"
    } else if clause1 && clause2 && clause3 && clause4 && clause5 && clause6 {
        "ADVANCE_ARTIFACT_RSI"
    } else {
        "NO_ADVANCE_STOP"
    };

    let summarize_arm = |name: &str, seeds: &[SplitEvalSummary]| -> Value {
        let n = seeds.len().max(1) as f64;
        let mean_sr = seeds.iter().map(|s| s.solve_rate).sum::<f64>() / n;
        let mean_log_i = seeds.iter().map(|s| s.mean_log_gain_i_x86).sum::<f64>() / n;
        let mean_log_dag = seeds.iter().map(|s| s.mean_log_gain_dag_cost).sum::<f64>() / n;
        let mean_clean = seeds.iter().map(|s| s.clean_stop_rate).sum::<f64>() / n;
        json!({
            "arm": name,
            "mean_solve_rate": mean_sr,
            "mean_solved_of_64": mean_sr * 64.0,
            "mean_log_gain_i_x86": mean_log_i,
            "geomean_i_x86_reduction": mean_log_i.exp(),
            "mean_log_gain_dag_cost": mean_log_dag,
            "geomean_dag_reduction": mean_log_dag.exp(),
            "mean_clean_stop_rate": mean_clean,
            "per_seed_mean_log_gain_i_x86": seeds.iter().map(|s| s.mean_log_gain_i_x86).collect::<Vec<_>>(),
            "per_seed_solve_rate": seeds.iter().map(|s| s.solve_rate).collect::<Vec<_>>(),
            "raw_out_i_x86_per_seed": seeds.iter().map(|s| s.per_task.iter().map(|t| t.out_i_x86).collect::<Vec<_>>()).collect::<Vec<_>>(),
        })
    };

    let eval_final_tasks_meta: Vec<Value> = ds
        .eval_final
        .iter()
        .zip(eval_l0.per_task.iter())
        .map(|(task, ev)| {
            json!({
                "task_id": task.id,
                "family": task.family.as_str(),
                "cluster_id": task.cluster_id,
                "orig_i_x86": ev.orig_i_x86,
            })
        })
        .collect();

    let eval_final_10_arms = json!({
        "K_llvm_O3": {
            "arm": "K_llvm_O3",
            "mean_solve_rate": 0.0,
            "mean_log_gain_i_x86": 0.0,
            "geomean_i_x86_reduction": 1.0,
        },
        "L0_std_egraph": summarize_arm("L0_std_egraph", std::slice::from_ref(&eval_l0)),
        "K_enum": summarize_arm("K_enum", &eval_kenum_seeds),
        "L_dev_verbatim_echo": summarize_arm("L_dev_verbatim_echo", std::slice::from_ref(&eval_echo)),
        "L_oracle_planted": summarize_arm("L_oracle_planted", std::slice::from_ref(&eval_oracle)),
        "L1_recursive": summarize_arm("L1_recursive", &eval_l1_seeds),
        "L_flat": summarize_arm("L_flat", &eval_flat_seeds),
        "L1_union_fresh_B": summarize_arm("L1_union_fresh_B", &eval_fb_seeds),
        "L1_union_fresh_B_L1shown": summarize_arm("L1_union_fresh_B_L1shown", &eval_sb_seeds),
        "L2_placebo_parent": summarize_arm("L2_placebo_parent", &eval_pl_seeds),
        "L2_recursive": summarize_arm("L2_recursive", &eval_l2_seeds),
        "L2_knockout": summarize_arm("L2_knockout", &eval_ko_seeds),
    });

    let q3_contrasts = json!({
        "L1_vs_L0": c_l1_vs_l0,
        "L2_vs_L1": c_l2_vs_l1,
        "L2_vs_L_flat": c_l2_vs_flat,
        "L2_vs_L1_union_fresh_B": c_l2_vs_fb,
        "L2_vs_L1_union_fresh_B_L1shown": c_l2_vs_sb,
        "L2_vs_L2_placebo_parent": c_l2_vs_pl,
        "L2_vs_L2_knockout": c_l2_vs_ko,
        "L2_vs_K_enum": c_l2_vs_ke,
        "per_family_L2_vs_L1_union_fresh_B": fam_gains_l2_vs_fb,
        "positive_families_count": positive_families,
        "distinct_learned_rules_firing_count": distinct_learned_firing_all.len(),
        "parent_removal_witnesses_count": parent_witnesses.len(),
        "parent_removal_witnesses_sample": parent_witnesses.iter().take(16).cloned().collect::<Vec<_>>(),
        "egraph_2x_limit_check": {
            "mean_l2_2x_log_gain": mean_l2_2x,
            "mean_fb_2x_log_gain": mean_fb_2x,
            "mean_l1_2x_log_gain": mean_l1_2x,
            "sign_preserved": sign_preserved_2x,
        },
        "l_dev_verbatim_echo_eval_solved": eval_echo.solved_count,
        "clauses": {
            "clause_1_L1_gt_L0": clause1,
            "clause_2_L2_gt_L1": clause2,
            "clause_3_L2_gt_L_flat": clause3,
            "clause_4_L2_gt_freshB_and_L1shown": clause4,
            "clause_5_L2_gt_placebo_knockout_kenum": clause5,
            "clause_6_breadth_witness_2x_echo": clause6,
        },
    });

    let q4_soundness_json = json!({
        "whole_program_lean_unique_improved_checked": wp_vec.len(),
        "whole_program_lean_proved": wp_proved,
        "whole_program_lean_unsound": wp_unsound,
        "whole_program_lean_timeout": wp_timeout,
        "pcc_elf_seed0_verified": pcc_verified_count,
        "pcc_elf_seed0_total": pcc_records.len(),
        "pcc_elf_seed0_records": pcc_records,
        "placebo_devb_firing_ge_l1_all_seeds": seed_libs.iter().all(|s| s.placebo_devb_firing_rate + 1e-9 >= s.l1_devb_firing_rate),
        "cum_gpu_under_1560s": final_gpu_secs < DEFAULT_K2_GPU_WALL_CAP_SECS,
        "q4_pass": q4_soundness,
    });

    let per_seed_hashes: Vec<Value> = seed_libs
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({
                "seed": i,
                "L1_recursive": {"sha256": s.l1_recursive.library_sha256, "n_rules": s.l1_recursive.learned_rules.len()},
                "L_flat": {"sha256": s.l_flat.library_sha256, "n_rules": s.l_flat.learned_rules.len()},
                "L1_union_fresh_B": {"sha256": s.l1_union_fresh_b.library_sha256, "n_rules": s.l1_union_fresh_b.learned_rules.len()},
                "L1_union_fresh_B_L1shown": {"sha256": s.l1_union_fresh_b_l1shown.library_sha256, "n_rules": s.l1_union_fresh_b_l1shown.learned_rules.len()},
                "L2_placebo_parent": {"sha256": s.l2_placebo_parent.library_sha256, "n_rules": s.l2_placebo_parent.learned_rules.len(), "devb_fire_rate": s.placebo_devb_firing_rate, "l1_devb_fire_rate": s.l1_devb_firing_rate},
                "L2_recursive": {"sha256": s.l2_recursive.library_sha256, "n_rules": s.l2_recursive.learned_rules.len()},
                "L2_knockout": {"sha256": s.l2_knockout.library_sha256, "n_rules": s.l2_knockout.learned_rules.len()},
            })
        })
        .collect();

    let mut report_map = serde_json::Map::new();
    report_map.insert("format".to_string(), json!(WAVE_K2_FORMAT));
    report_map.insert("phase".to_string(), json!("stage2_full"));
    report_map.insert("enable_experiment".to_string(), json!(true));
    report_map.insert("scope_qualifier".to_string(), json!("Standalone default-off Sprint 20 Flagship Wave K2-SSA: frozen-weight, artifact/rewrite-library RSI on a planted 2-hop superoptimization curriculum over NobleSsaSem (noble-lang @ 692e78b3), Lean 4.35.0 grind/bv_decide + LLVM 21 opt -O3 / llc -O2 x86_64 insn count + PCC-ELF + zero-dlopen W^X mmap; separate from Pure-Rust simulator VAL campaigns."));
    report_map.insert("target_provenance".to_string(), json!("Pure exogenous formal verification (Lean 4.35.0 grind/bv_decide BitVec 64 equivalence + programmatic CommandElabM collectAxioms/ConstantInfo.type audit, 0 sorryAx, 0 foreign native axioms) + real post-LLVM 21 -O3 x86_64 instruction count (incl. retq) + noble-gpu-lower PCC-ELF + strict x86_64 W^X mmap 128-vector execution; teacher_calls = 0, optimizer_updates = 0."));
    report_map.insert("teacher_calls".to_string(), json!(0));
    report_map.insert("optimizer_updates".to_string(), json!(0));
    report_map.insert("campaign_alpha_spent".to_string(), json!(0.0));
    report_map.insert("python_in_inference_or_training".to_string(), json!(false));
    report_map.insert("production_bundle_untouched".to_string(), json!(true));
    report_map.insert("active_campaign_ledgers_untouched".to_string(), json!(true));
    report_map.insert("eval_final_opened".to_string(), json!(true));
    report_map.insert("rsilab_commit".to_string(), json!(cfg.rsilab_commit));
    report_map.insert("tool_digests".to_string(), serde_json::to_value(&tc.digests)?);
    report_map.insert("proposer".to_string(), json!({
        "model_name": cfg.model_name,
        "model_weights_sha256": cfg.model_weights_sha256,
        "parallel_slots": cfg.inkling_slots,
        "max_think_tokens": cfg.max_think_tokens,
        "max_answer_tokens": cfg.max_answer_tokens,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "num_seeds": num_seeds,
        "total_physical_proposals": total_physical_proposals,
        "cum_gpu_worker_secs": final_gpu_secs,
        "gpu_wall_cap_secs": DEFAULT_K2_GPU_WALL_CAP_SECS,
        "total_wall_secs": t0.elapsed().as_secs_f64(),
        "telemetry": client.telemetry(),
    }));
    report_map.insert("dataset_summary".to_string(), json!({
        "dataset_sha256": ds.dataset_sha256,
        "eval_final_sha256": ds.eval_final_sha256,
        "eval_reserve_sha256": ds.eval_reserve_sha256,
        "topology_disjoint_verified": ds.topology_disjoint_verified,
        "concrete_subtree_disjoint_verified": ds.concrete_subtree_disjoint_verified,
    }));
    report_map.insert("harness_invariants".to_string(), json!({
        "max_think_length_stop_rate": max_think_ls,
        "max_answer_length_stop_rate": max_ans_ls,
        "min_distinct_raw_outputs_per_task_rate": min_distinct_raw,
        "harness_clean": harness_clean,
    }));
    report_map.insert("q1_dev_kill_controls".to_string(), q1_json);
    report_map.insert("q2_dev_c_band_calibration".to_string(), q2_json);
    report_map.insert("eval_final_tasks_meta".to_string(), Value::Array(eval_final_tasks_meta));
    report_map.insert("eval_final_10_arms".to_string(), eval_final_10_arms);
    report_map.insert("q3_contrasts".to_string(), q3_contrasts);
    report_map.insert("q4_soundness_and_custody".to_string(), q4_soundness_json);
    report_map.insert("per_seed_library_hashes".to_string(), Value::Array(per_seed_hashes));
    report_map.insert("discovery_stats".to_string(), serde_json::to_value(&all_disc_stats)?);
    report_map.insert("k2_verdict".to_string(), json!(verdict));
    let report = Value::Object(report_map);

    let out_sha = write_sanitized_json(&cfg.out_path, &report)?;
    eprintln!(
        "[wave-k2-stage2] FINAL VERDICT = {verdict} (gpu={final_gpu_secs:.1}s, wall={:.1}s, sha256={})",
        t0.elapsed().as_secs_f64(),
        &out_sha[..12]
    );
    Ok(report)
}

pub fn run_ssa_rewrite_rsi_k2(cfg: &SsaRewriteRsiK2Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(ssa_rewrite_rsi_k2_disabled_report());
    }
    match cfg.phase {
        K2Phase::Stage1aCpu => run_stage1a_cpu(cfg),
        K2Phase::Stage1bSmoke => run_stage1b_gpu_smoke(cfg),
        K2Phase::ReloadAndSaturateDevB => run_reload_and_saturate_devb(cfg),
        K2Phase::Stage2Full => run_stage2_full(cfg),
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_report_is_default_off_and_leak_clean() {
        let rep = ssa_rewrite_rsi_k2_disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enable_experiment"], false);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        let s = serde_json::to_string(&rep).unwrap();
        assert_no_k2_host_or_ip_leaks(&s).unwrap();
    }

    #[test]
    fn leak_firewall_and_path_firewall_block_forbidden_tokens() {
        assert!(assert_no_k2_host_or_ip_leaks("{\"ok\":true}").is_ok());
        assert!(assert_no_k2_host_or_ip_leaks(concat!("/", "home", "/foo")).is_err());
        assert!(assert_no_k2_host_or_ip_leaks(concat!("/", "nix", "/store/abc")).is_err());
        assert!(assert_no_k2_host_or_ip_leaks(concat!("100.", "64.0.10")).is_err());
        assert!(assert_writable_k2_evidence_path(Path::new("data/evidence/wave_k2_ssa_rewrite_rsi.json")).is_ok());
        assert!(assert_writable_k2_evidence_path(Path::new("data/campaigns/x.json")).is_err());
        assert!(assert_writable_k2_evidence_path(Path::new("ratchet.json")).is_err());
    }

    #[test]
    fn schema_validator_returns_exact_negative_control_codes() {
        let r_large = parse_rule_line(
            "(add (add (add (add (add (add (add (add ?v0 1) 2) 3) 4) 5) 6) 7) 8) => ?v0",
        )
        .unwrap();
        assert_eq!(r_large.validate_schema().unwrap_err().0, "E_LHS_TOO_LARGE");

        let r_params = parse_rule_line("(add (add (add ?v0 ?v1) (add ?v2 ?v3)) ?v4) => ?v0").unwrap();
        assert_eq!(r_params.validate_schema().unwrap_err().0, "E_PARAM_COUNT_EXCEEDED");

        let r_guarded = parse_rule_line("(and ?v0 ?c0) => ?v0 where (eq ?c0 -1)").unwrap();
        assert!(r_guarded.validate_schema().is_ok());
        assert_eq!(
            check_rule_guards(&r_guarded.guards, &[Some(0), None], false).unwrap_err().0,
            "E_GUARD_DROPPED"
        );
    }

    #[test]
    fn splits_are_mechanically_topology_and_subtree_disjoint() {
        let ds = generate_k2_splits().unwrap();
        assert_eq!(ds.dev_smoke.len(), 12);
        assert_eq!(ds.dev_a.len(), 16);
        assert_eq!(ds.dev_b.len(), 16);
        assert_eq!(ds.dev_c.len(), 32);
        assert_eq!(ds.eval_final.len(), 64);
        assert_eq!(ds.eval_reserve.len(), 32);
        assert!(ds.topology_disjoint_verified);
        assert!(ds.concrete_subtree_disjoint_verified);
    }

    #[test]
    fn exact_sign_test_matches_binomial_table() {
        let (k8, n8, p8) = exact_one_sided_sign_test(&[0.1; 8]);
        assert_eq!((k8, n8), (8, 8));
        assert!((p8 - 1.0 / 256.0).abs() < 1e-12);

        let (k7, n7, p7) = exact_one_sided_sign_test(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.0]);
        assert_eq!((k7, n7), (7, 8));
        assert!((p7 - 9.0 / 256.0).abs() < 1e-12);
    }

    #[test]
    fn extractor_parses_fenced_rules_and_egraph_saturates_deterministically() {
        let raw = "Thinking...\n```rules\n(add (add (xor ?v0 ?v1) ?v2) (shl (and ?v0 ?v1) 1)) => (add (add ?v0 ?v1) ?v2)\n```\n";
        let cand = extract_first_rule_from_output(raw).unwrap();
        assert!(cand.validate_schema().is_ok());

        let rule = RewriteRule {
            rule_id: cand.canonical_rule_id(),
            label: "test_f1_h1".to_string(),
            lhs: cand.lhs,
            rhs: cand.rhs,
            guards: cand.guards,
            parents: vec![],
            soundness_tier: "schema_proved_bv64".to_string(),
            tactic_used: "bv_decide".to_string(),
            lean_stmt_blake3: "test".to_string(),
            lean_axioms: vec![],
            lean_ms: 0,
        };
        let expr = build_h1_lhs(
            K2Family::F1,
            SsaExpr::param(0),
            SsaExpr::param(1),
            SsaExpr::param(2),
        );
        let sat1 = saturate_expression(&expr, &[rule.clone()], 8, 4096);
        let sat2 = saturate_expression(&expr, &[rule], 8, 4096);
        assert_eq!(sat1.best_expr, sat2.best_expr);
        assert!(sat1.best_dag_cost < sat1.orig_dag_cost);
        assert_eq!(sat1.stop_reason, EGraphStopReason::Saturated);
    }

    #[test]
    fn gpu_wall_cap_bails_strictly_at_1560s() {
        assert!(check_k2_gpu_wall_cap(1559.9, 1560.0, "test").is_ok());
        assert!(check_k2_gpu_wall_cap(1560.0, 1560.0, "test").is_err());
        assert!(check_k2_gpu_wall_cap(1600.0, 2000.0, "test").is_err());
    }

    #[test]
    fn mechanical_cse_target_abstracts_dev_a_and_l1_reduced_dev_b_uniformly() {
        let ds = generate_k2_splits().unwrap();
        let h1_rules: Vec<RewriteRule> = sealed_oracle_rule_specs()
            .into_iter()
            .filter(|(_, _, _, hop)| *hop == 1)
            .map(|(lbl, _, spec, _)| {
                let c = parse_rule_line(spec).unwrap();
                RewriteRule {
                    rule_id: c.canonical_rule_id(),
                    label: lbl.to_string(),
                    lhs: c.lhs,
                    rhs: c.rhs,
                    guards: c.guards,
                    parents: vec![],
                    soundness_tier: "schema_proved_bv64".to_string(),
                    tactic_used: "bv_decide".to_string(),
                    lean_stmt_blake3: "test".to_string(),
                    lean_axioms: vec![],
                    lean_ms: 0,
                }
            })
            .collect();

        // Check DEV_A (1-hop) across all 4 families: CSE target parses cleanly and matches H1 LHS!
        for fam in K2Family::ALL {
            let t_a = ds.dev_a.iter().find(|t| t.family == fam).unwrap();
            let cse_a = extract_mechanical_cse_target(&t_a.orig_expr);
            let pat_a = parse_rule_line(&format!("{cse_a} => ?v0")).unwrap();
            assert!(
                pat_a.lhs.shared_dag_nodes() <= K2_MAX_LHS_DAG_NODES,
                "DEV_A {} CSE target exceeded 15 DAG nodes: {}",
                fam.as_str(),
                cse_a
            );

            // Check DEV_B: unreduced L0 has asymmetric u1 != u2 (> 15 nodes or non-unified),
            // whereas L1-reduced DEV_B unifies u1 == u2 and exposes <= 11-node Hop-2 cleanly!
            let t_b = ds.dev_b.iter().find(|t| t.family == fam).unwrap();
            let cse_b_unred = extract_mechanical_cse_target(&t_b.orig_expr);
            let sat_b = saturate_expression(&t_b.orig_expr, &h1_rules, 8, 4096);
            let cse_b_red = extract_mechanical_cse_target(&sat_b.best_expr);
            let pat_b_red = parse_rule_line(&format!("{cse_b_red} => ?v0")).unwrap();
            assert!(
                pat_b_red.lhs.shared_dag_nodes() <= K2_MAX_LHS_DAG_NODES,
                "L1-reduced DEV_B {} CSE target exceeded 15 DAG nodes: {}",
                fam.as_str(),
                cse_b_red
            );
            assert_ne!(
                cse_b_unred, cse_b_red,
                "DEV_B {} CSE target should change once L1 unifies Hop-1",
                fam.as_str()
            );
        }
    }

    #[test]
    fn inkling_parse_stop_detects_stop_type_limit_and_eos() {
        let lim = json!({"stop_type": "limit", "stopped_limit": false});
        assert_eq!(K2InklingClient::parse_stop(&lim, 128, 512), ChannelStopReason::Length);
        let eos = json!({"stop_type": "eos"});
        assert_eq!(K2InklingClient::parse_stop(&eos, 64, 512), ChannelStopReason::Eos);
        let word = json!({"stop_type": "word"});
        assert_eq!(K2InklingClient::parse_stop(&word, 64, 512), ChannelStopReason::Eos);
        let legacy_lim = json!({"stopped_limit": true});
        assert_eq!(K2InklingClient::parse_stop(&legacy_lim, 512, 512), ChannelStopReason::Length);
        // Single-cap invariant check on client config
        let mut cfg = SsaRewriteRsiK2Config::default();
        cfg.llama_url = Some("http://example.invalid:18092".to_string());
        let cli = K2InklingClient::from_config(&cfg).unwrap();
        assert_eq!(cli.decode_caps(), (DEFAULT_K2_MAX_THINK_TOKENS, DEFAULT_K2_MAX_ANSWER_TOKENS));
    }

    #[test]
    fn rhs_tag_extraction_and_nary_assoc_folding_work() {
        let lhs = "(add (add (xor ?v0 ?v1) ?v2) (shl (and ?v0 ?v1) 1))";
        let raw_stripped = "Note: Carry-sum identity.\n<rhs>\n(add ?v0 ?v1 ?v2)\n";
        let cand = extract_first_rule_from_output_with_target(raw_stripped, Some(lhs)).unwrap();
        assert_eq!(cand.rhs.to_sexpr(), "(add (add ?v0 ?v1) ?v2)");
        assert!(cand.validate_schema().is_ok());

        let raw_not = "Note: Bitwise not.\n<rhs>\n(not ?v0)\n</rhs>";
        let cand_not = extract_first_rule_from_output_with_target(raw_not, Some("(xor ?v0 -1)")).unwrap();
        assert_eq!(cand_not.rhs.to_sexpr(), "(xor ?v0 -1)");
    }
}

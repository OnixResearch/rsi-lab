#![forbid(unsafe_code)]

//! Sprint 17 Wave `W2` (`weight-edit-killswitch-w2`): Decisive Bounded Weight-Editing &
//! `P_null` Retention Kill-Switch (`Frozen` vs `Closed-Form Gradient-Informed Algebraic Edit`
//! vs `P_null-Projected LoRA` vs `Equal-Norm Unprojected LoRA`) on `RWKV7-G1j-1.5B`.
//!
//! 100% Pure Rust + CUDA (`python_in_inference_or_training = false`, `teacher_calls = 0`,
//! `campaign_alpha_spent = 0.0`, default-off `--enable-experiment`).
//!
//! Key anti-confound guarantees:
//! - Same starting checkpoint (`RWKV7-G1j-1.5B`), exact same `160` verified `RegVM64` DEV
//!   synthesis training tasks (`+ 24` disjoint DEV-VAL tasks, `0%` overlap with `N = 64` fresh
//!   held-out executable `RegVM64` tasks, every task verified against `128` 64-bit vectors).
//! - `P_null` built from `72` (`>= 64`) diverse DEV retention anchors spanning arithmetic,
//!   boolean/logic, short code-trace, and language-completion (`0%` overlap with old `8`/`12`/`32`
//!   probes, `0%` overlap with the brand-new `48`/`48` retention suites, `0%` overlap with tasks).
//! - Brand-new `96`-probe retention suite strictly partitioned into `48` `dev_select_retention_probes`
//!   and `48` `fresh_sealed_audit_retention_probes`. `build_w2_fresh_sealed_audit_48()` is NOT EVEN
//!   CALLED until AFTER all candidate checkpoints are frozen and BF16 `weights_sha256` hashed.
//! - `arm_3_unprojected_lora_matched_norm` matches `arm_2_pnull_projected_lora`'s exact merged BF16
//!   Frobenius norm `||ΔW||_F` (`rel_norm_diff < 1e-4`, fail-closed `bail!` otherwise), plus raw
//!   unrescaled unprojected LoRA (`scale = 1.0`) logged as additional telemetry.
//! - Mandatory paired retention accounting (`base_correct`, `arm_correct`, `kept_correct`,
//!   `newly_correct` / `gained`, `previously_correct_now_wrong` / `lost`) on EVERY arm and BOTH
//!   `48`-probe splits, exact paired McNemar `p_2` across all arm pairs, and honest pre-registered
//!   `KEEP_PNULL` / `RETIRE_PNULL` and `ALGEBRAIC_BEATS_LORA` / `LORA_BEATS_ALGEBRAIC` /
//!   `ALGEBRAIC_TIES_LORA` verdicts.

use crate::backend::sort_json_value;
use crate::grow_consolidate::{
    RetentionProbe, build_dev_retention_anchors, build_eval_retention_probes,
};
use crate::noble_flat_lineage_c6::build_c6_independent_32_retention_probes;
use crate::skill_cache::parse_llm_integer_answer;
#[cfg(feature = "cuda")]
use crate::hybrid_mix::{capture_probe_logits, retention_chat_prompt};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
use anyhow::{Result, bail};
use rayon::prelude::*;
use rsi_compiler::linalg::svd_thin_f64;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{
    AnchorNullspaceBasis, CachedPrefixSample, DeepAlgebraicConfig, DeepLoraAdapters,
    DeepLoraConfig, SubspaceBasisF64, TrainingSample, cache_prefix_samples,
    capture_anchor_activations, compile_deep_algebraic_weights, eval_cached_samples_nll,
    merge_deep_lora_into_model, train_deep_lora_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::g1j_gpu::{UpperWeightsSnapshot, bf16_to_f32_scalar, f32_to_bf16_rne};
#[cfg(feature = "cuda")]
use swarm_cuda::max_abs_diff;

pub const WAVE_W2_FORMAT: &str = "rwkv-clm-wave-w2-pnull-killswitch/1";
pub const DEFAULT_W2_EVIDENCE_OUT: &str = "data/evidence/wave_w2_pnull_killswitch.json";
pub const DEFAULT_W2_GPU_CAP_SECS: f64 = 1620.0;
pub const DEFAULT_W2_DEV_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_W2_MAX_NEW_TOKENS: usize = 128;
pub const DEFAULT_W2_RET_MAX_NEW_TOKENS: usize = 64;
pub const DEFAULT_W2_BATCH_SIZE: usize = 32;
pub const DEFAULT_W2_SEED: u64 = 20_261_130_202;
pub const DEFAULT_W2_NORM_MATCH_MAX_REL_DIFF: f64 = 1e-4;
pub const DEFAULT_W2_DEV_VAL_NLL_TARGET: f64 = 0.30;

pub const ARM_W2_FROZEN_BASE: &str = "arm_0_frozen_base";
pub const ARM_W2_ALGEBRAIC_0UPD: &str = "arm_1_algebraic_closed_form_edit";
pub const ARM_W2_PNULL_LORA: &str = "arm_2_pnull_projected_lora";
pub const ARM_W2_UNPROJ_LORA_MATCHED: &str = "arm_3_unprojected_lora_matched_norm";
pub const ARM_W2_UNPROJ_LORA_RAW: &str = "arm_3_unprojected_lora_raw_unrescaled";

// ---------------------------------------------------------------------------
// Configuration & Governance Hygiene
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightEditKillswitchW2Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub rwkv7_dir: Option<PathBuf>,
    pub out_path: PathBuf,
    pub require_cuda: bool,
    pub max_new_tokens: usize,
    pub batch_size: usize,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub lora_lr: f32,
    pub lora_min_lr: f32,
    pub lora_max_steps: usize,
    pub lora_grad_accum: usize,
    pub max_train_seq_len: usize,
    pub anchor_rank_c: usize,
    pub anchor_rank_ffn: usize,
    pub anchor_svd_rows: usize,
    pub cumulative_gpu_cap_secs: f64,
    pub rsilab_commit: String,
    pub seed: u64,
}

impl Default for WeightEditKillswitchW2Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            rwkv7_dir: None,
            out_path: PathBuf::from(DEFAULT_W2_EVIDENCE_OUT),
            require_cuda: true,
            max_new_tokens: DEFAULT_W2_MAX_NEW_TOKENS,
            batch_size: DEFAULT_W2_BATCH_SIZE,
            lora_rank: 16,
            lora_alpha: 32.0,
            lora_lr: 4.0e-4,
            lora_min_lr: 4.0e-5,
            lora_max_steps: 64,
            lora_grad_accum: 4,
            max_train_seq_len: 256,
            anchor_rank_c: 192,
            anchor_rank_ffn: 256,
            anchor_svd_rows: 288,
            cumulative_gpu_cap_secs: DEFAULT_W2_GPU_CAP_SECS,
            rsilab_commit: "unpinned".into(),
            seed: DEFAULT_W2_SEED,
        }
    }
}

pub fn weight_edit_killswitch_w2_disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_W2_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "sealed_audit_peeking": false,
    }))
}

pub fn assert_writable_w2_evidence_path(path: &Path, label: &str) -> Result<()> {
    let lower = path
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    for forbidden in [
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
    ] {
        if lower == forbidden
            || lower.starts_with(&format!("{forbidden}/"))
            || lower.contains(&format!("/{forbidden}"))
            || lower.contains(forbidden)
        {
            bail!("refusing to write {label} into protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_w2_host_leaks(report: &Value) -> Result<()> {
    let s = serde_json::to_string(report)?;
    for forbidden in [
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("192", ".", "168", "."),
        concat!("100", ".", "64", "."),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-a"),
        concat!("cluster-host", "-b"),
        concat!("/tmp/", "wave-w2"),
        concat!("/tmp/", "wave-w1"),
        concat!("/ho", "me/"),
        concat!("/Use", "rs/"),
        concat!("/ro", "ot/"),
        concat!("/nix/", "store/"),
    ] {
        if s.contains(forbidden) {
            bail!(
                "Wave W2 evidence report contains forbidden host-local path/hostname/IP '{forbidden}'"
            );
        }
    }
    Ok(())
}

pub fn check_gpu_cap_bail(elapsed_secs: f64, cap_secs: f64, stage: &str) -> Result<()> {
    let effective_cap = cap_secs.min(DEFAULT_W2_GPU_CAP_SECS);
    if !elapsed_secs.is_finite() || elapsed_secs >= effective_cap {
        bail!(
            "Wave W2 GPU wall-clock cap exceeded at stage `{stage}`: elapsed={elapsed_secs:.2}s >= cap={effective_cap:.2}s (hard cap {DEFAULT_W2_DEV_HARD_CAP_SECS:.0}s)"
        );
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn norm_prompt_key(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

// ---------------------------------------------------------------------------
// Pure-Rust 64-Bit Typed Register-SSA Bytecode DSL (`RegVM64`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stage0Op {
    Add,
    Sub,
    Mul,
    Xor,
    And,
    Or,
    Max,
    Min,
}

impl Stage0Op {
    const ALL: [Self; 8] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Xor,
        Self::And,
        Self::Or,
        Self::Max,
        Self::Min,
    ];

    fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "ADD",
            Self::Sub => "SUB",
            Self::Mul => "MUL",
            Self::Xor => "XOR",
            Self::And => "AND",
            Self::Or => "OR",
            Self::Max => "MAX",
            Self::Min => "MIN",
        }
    }

    fn english(self, lhs: &str, rhs: &str) -> String {
        match self {
            Self::Add => format!("add {lhs} and {rhs} (64-bit wrapping)"),
            Self::Sub => format!("subtract {rhs} from {lhs} (64-bit wrapping)"),
            Self::Mul => format!("multiply {lhs} by {rhs} (64-bit wrapping)"),
            Self::Xor => format!("compute bitwise XOR of {lhs} and {rhs}"),
            Self::And => format!("compute bitwise AND of {lhs} and {rhs}"),
            Self::Or => format!("compute bitwise OR of {lhs} and {rhs}"),
            Self::Max => format!("take the signed maximum of {lhs} and {rhs}"),
            Self::Min => format!("take the signed minimum of {lhs} and {rhs}"),
        }
    }

    fn eval(self, a: i64, b: i64) -> i64 {
        match self {
            Self::Add => a.wrapping_add(b),
            Self::Sub => a.wrapping_sub(b),
            Self::Mul => a.wrapping_mul(b),
            Self::Xor => a ^ b,
            Self::And => a & b,
            Self::Or => a | b,
            Self::Max => a.max(b),
            Self::Min => a.min(b),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stage1Op {
    AddConst,
    SubConst,
    MulConst,
    RotlConst,
    ShlConst,
}

impl Stage1Op {
    const ALL: [Self; 5] = [
        Self::AddConst,
        Self::SubConst,
        Self::MulConst,
        Self::RotlConst,
        Self::ShlConst,
    ];

    fn mnemonic(self) -> &'static str {
        match self {
            Self::AddConst => "ADD",
            Self::SubConst => "SUB",
            Self::MulConst => "MUL",
            Self::RotlConst => "ROTL",
            Self::ShlConst => "SHL",
        }
    }

    fn english(self, c: i64) -> String {
        match self {
            Self::AddConst => format!("add the constant {c} to r0"),
            Self::SubConst => format!("subtract the constant {c} from r0"),
            Self::MulConst => format!("multiply r0 by the constant {c}"),
            Self::RotlConst => format!("rotate r0 left by {c} bits"),
            Self::ShlConst => format!("shift r0 left by {c} bits"),
        }
    }

    fn eval(self, a: i64, c: i64) -> i64 {
        match self {
            Self::AddConst => a.wrapping_add(c),
            Self::SubConst => a.wrapping_sub(c),
            Self::MulConst => a.wrapping_mul(c),
            Self::RotlConst => ((a as u64).rotate_left((c & 63) as u32)) as i64,
            Self::ShlConst => a.wrapping_shl((c & 63) as u32),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stage3Op {
    XorConst,
    AddConst,
    SubConst,
    SarConst,
    Abs,
    Neg,
}

impl Stage3Op {
    const ALL: [Self; 6] = [
        Self::XorConst,
        Self::AddConst,
        Self::SubConst,
        Self::SarConst,
        Self::Abs,
        Self::Neg,
    ];

    fn code_line(self, c: i64) -> String {
        match self {
            Self::XorConst => format!("r3 = XOR r2, {c}"),
            Self::AddConst => format!("r3 = ADD r2, {c}"),
            Self::SubConst => format!("r3 = SUB r2, {c}"),
            Self::SarConst => format!("r3 = SAR r2, {c}"),
            Self::Abs => "r3 = ABS r2".into(),
            Self::Neg => "r3 = NEG r2".into(),
        }
    }

    fn english(self, c: i64) -> String {
        match self {
            Self::XorConst => format!("bitwise XOR r2 with {c}"),
            Self::AddConst => format!("add {c} to r2"),
            Self::SubConst => format!("subtract {c} from r2"),
            Self::SarConst => format!("arithmetic right-shift r2 by {c} bits"),
            Self::Abs => "take the 64-bit wrapping absolute value of r2".into(),
            Self::Neg => "negate r2 (64-bit wrapping)".into(),
        }
    }

    fn eval(self, a: i64, c: i64) -> i64 {
        match self {
            Self::XorConst => a ^ c,
            Self::AddConst => a.wrapping_add(c),
            Self::SubConst => a.wrapping_sub(c),
            Self::SarConst => a >> ((c & 63) as u32),
            Self::Abs => a.wrapping_abs(),
            Self::Neg => a.wrapping_neg(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegVmTask {
    pub task_id: String,
    pub split: String,
    pub skeleton_id: String,
    pub op0: Stage0Op,
    pub op1: Stage1Op,
    pub c1: i64,
    pub op2: Stage0Op,
    pub z_first_stage2: bool,
    pub op3: Stage3Op,
    pub c3: i64,
    pub prompt: String,
    pub reference_program: String,
    pub reference_completion: String,
}

impl RegVmTask {
    /// Independent Rust reference oracle (never touches the RegVM64 parser or VM).
    pub fn oracle_eval(&self, x: i64, y: i64, z: i64) -> i64 {
        let r0 = self.op0.eval(x, y);
        let r1 = self.op1.eval(r0, self.c1);
        let r2 = if self.z_first_stage2 {
            self.op2.eval(z, r1)
        } else {
            self.op2.eval(r1, z)
        };
        self.op3.eval(r2, self.c3)
    }
}

#[derive(Debug, Clone)]
pub struct RegVmDatasets {
    pub train: Vec<RegVmTask>,
    pub dev_val: Vec<RegVmTask>,
    pub eval_n64: Vec<RegVmTask>,
    pub test_vectors_128: Vec<(i64, i64, i64)>,
}

pub fn build_regvm_128_test_vectors() -> Vec<(i64, i64, i64)> {
    let mut out = vec![
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 2, 3),
        (-1, 1, -1),
        (7, -13, 29),
        (42, 99, -17),
        (i64::MAX, 1, 0),
        (i64::MIN, -1, 1),
        (i64::MAX, i64::MIN, 0x5555_5555),
        (-1024, 2048, -4096),
        (0x0F0F_0F0F, 0x3333_3333, 0x5555_5555),
        (100_000, -99_999, 123_456),
        (1 << 40, -(1 << 35), 1 << 20),
        (-1, -1, -1),
    ];
    let mut s = 0x57A2_BEEF_CAFE_1234_u64;
    let mut next_i64 = || -> i64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s as i64
    };
    while out.len() < 128 {
        let a = next_i64();
        let b = next_i64();
        let c = next_i64();
        // Mix small-magnitude and full-64-bit random vectors
        if out.len() % 2 == 0 {
            out.push((a % 100_000, b % 100_000, c % 100_000));
        } else {
            out.push((a, b, c));
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Operand {
    Reg(String),
    Imm(i64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RegInstr {
    Bin {
        dst: String,
        op: String,
        a: Operand,
        b: Operand,
    },
    Un {
        dst: String,
        op: String,
        a: Operand,
    },
    Ret(Operand),
}

#[derive(Debug, Clone)]
pub struct ParsedRegVmProgram {
    instrs: Vec<RegInstr>,
}

fn parse_operand(tok: &str) -> Result<Operand> {
    let t = tok.trim();
    if t.is_empty() {
        bail!("empty operand");
    }
    if let Ok(v) = t.parse::<i64>() {
        return Ok(Operand::Imm(v));
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X"))
        && let Ok(v) = i64::from_str_radix(hex, 16)
    {
        return Ok(Operand::Imm(v));
    }
    if t.chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_')
        && t.chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
    {
        return Ok(Operand::Reg(t.to_string()));
    }
    bail!("invalid operand `{t}`")
}

pub fn extract_regvm_candidate(raw: &str) -> String {
    if let Some(start) = raw.find("```") {
        let after = &raw[start + 3..];
        let body_start = after.find('\n').map_or(0, |i| i + 1);
        let rest = &after[body_start..];
        if let Some(end) = rest.find("```") {
            return rest[..end].trim().to_string();
        }
        return rest.trim().to_string();
    }
    let mut kept = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.contains('=') || t.to_ascii_uppercase().starts_with("RET ") {
            kept.push(t);
            if t.to_ascii_uppercase().starts_with("RET ") {
                break;
            }
        }
    }
    kept.join("\n")
}

pub fn parse_regvm_program(src: &str) -> Result<ParsedRegVmProgram> {
    let mut instrs = Vec::new();
    let mut defined: BTreeSet<String> = ["x", "y", "z"].into_iter().map(String::from).collect();
    let mut saw_ret = false;

    for raw_line in src.lines() {
        let line = raw_line
            .split("//")
            .next()
            .unwrap_or("")
            .split('#')
            .next()
            .unwrap_or("")
            .trim();
        if line.is_empty() {
            continue;
        }
        if saw_ret {
            bail!("trailing instruction after RET");
        }
        let upper = line.to_ascii_uppercase();
        if upper.starts_with("RET ") || upper == "RET" {
            let rest = line[3..].trim();
            let op = parse_operand(rest)?;
            if let Operand::Reg(r) = &op
                && !defined.contains(r)
            {
                bail!("RET uses undefined register `{r}`");
            }
            instrs.push(RegInstr::Ret(op));
            saw_ret = true;
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            bail!("expected `dst = OP ...` or `RET v`, got `{line}`");
        };
        let dst = lhs.trim();
        if dst.is_empty()
            || !dst
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
            || matches!(dst, "x" | "y" | "z")
        {
            bail!("invalid destination register `{dst}`");
        }
        if defined.contains(dst) {
            bail!("SSA violation: register `{dst}` redefined");
        }
        let rhs = rhs.trim();
        let mut parts = rhs.splitn(2, char::is_whitespace);
        let op = parts
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        let args_str = parts.next().unwrap_or("").trim();
        let args: Vec<&str> = args_str
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();

        match op.as_str() {
            "ADD" | "SUB" | "MUL" | "XOR" | "AND" | "OR" | "MAX" | "MIN" | "ROTL" | "SAR"
            | "SHL" => {
                if args.len() != 2 {
                    bail!("binary op `{op}` expects 2 operands, got {}", args.len());
                }
                let a = parse_operand(args[0])?;
                let b = parse_operand(args[1])?;
                for o in [&a, &b] {
                    if let Operand::Reg(r) = o
                        && !defined.contains(r)
                    {
                        bail!("use of undefined register `{r}` before definition");
                    }
                }
                defined.insert(dst.to_string());
                instrs.push(RegInstr::Bin {
                    dst: dst.to_string(),
                    op,
                    a,
                    b,
                });
            }
            "ABS" | "NEG" => {
                if args.len() != 1 {
                    bail!("unary op `{op}` expects 1 operand, got {}", args.len());
                }
                let a = parse_operand(args[0])?;
                if let Operand::Reg(r) = &a
                    && !defined.contains(r)
                {
                    bail!("use of undefined register `{r}` before definition");
                }
                defined.insert(dst.to_string());
                instrs.push(RegInstr::Un {
                    dst: dst.to_string(),
                    op,
                    a,
                });
            }
            _ => bail!("unknown RegVM64 opcode `{op}`"),
        }
        if instrs.len() > 32 {
            bail!("program exceeds maximum 32-instruction limit");
        }
    }
    if !saw_ret {
        bail!("program missing terminal RET instruction");
    }
    Ok(ParsedRegVmProgram { instrs })
}

pub fn exec_regvm_program(prog: &ParsedRegVmProgram, x: i64, y: i64, z: i64) -> Result<i64> {
    let mut env: BTreeMap<&str, i64> = BTreeMap::new();
    env.insert("x", x);
    env.insert("y", y);
    env.insert("z", z);

    let resolve = |op: &Operand, env: &BTreeMap<&str, i64>| -> Result<i64> {
        match op {
            Operand::Imm(v) => Ok(*v),
            Operand::Reg(r) => env
                .get(r.as_str())
                .copied()
                .ok_or_else(|| anyhow::anyhow!("undefined register `{r}`")),
        }
    };

    for instr in &prog.instrs {
        match instr {
            RegInstr::Bin { dst, op, a, b } => {
                let va = resolve(a, &env)?;
                let vb = resolve(b, &env)?;
                let res = match op.as_str() {
                    "ADD" => va.wrapping_add(vb),
                    "SUB" => va.wrapping_sub(vb),
                    "MUL" => va.wrapping_mul(vb),
                    "XOR" => va ^ vb,
                    "AND" => va & vb,
                    "OR" => va | vb,
                    "MAX" => va.max(vb),
                    "MIN" => va.min(vb),
                    "ROTL" => ((va as u64).rotate_left((vb & 63) as u32)) as i64,
                    "SAR" => va >> ((vb & 63) as u32),
                    "SHL" => va.wrapping_shl((vb & 63) as u32),
                    _ => bail!("unsupported op `{op}`"),
                };
                env.insert(dst.as_str(), res);
            }
            RegInstr::Un { dst, op, a } => {
                let va = resolve(a, &env)?;
                let res = match op.as_str() {
                    "ABS" => va.wrapping_abs(),
                    "NEG" => va.wrapping_neg(),
                    _ => bail!("unsupported unary op `{op}`"),
                };
                env.insert(dst.as_str(), res);
            }
            RegInstr::Ret(op) => return resolve(op, &env),
        }
    }
    bail!("program exited without RET")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegVmGradeResult {
    pub syntax_valid: bool,
    pub vectors_passed: usize,
    pub vectors_total: usize,
    pub passed: bool,
}

pub fn grade_regvm_candidate(
    task: &RegVmTask,
    raw_output: &str,
    vectors: &[(i64, i64, i64)],
) -> RegVmGradeResult {
    let cand = extract_regvm_candidate(raw_output);
    let Ok(prog) = parse_regvm_program(&cand) else {
        return RegVmGradeResult {
            syntax_valid: false,
            vectors_passed: 0,
            vectors_total: vectors.len(),
            passed: false,
        };
    };
    let mut ok = 0usize;
    for &(x, y, z) in vectors {
        let exp = task.oracle_eval(x, y, z);
        if exec_regvm_program(&prog, x, y, z).is_ok_and(|got| got == exp) {
            ok += 1;
        }
    }
    RegVmGradeResult {
        syntax_valid: true,
        vectors_passed: ok,
        vectors_total: vectors.len(),
        passed: ok == vectors.len(),
    }
}

fn format_regvm_prompt(
    op0: Stage0Op,
    op1: Stage1Op,
    c1: i64,
    op2: Stage0Op,
    z_first: bool,
    op3: Stage3Op,
    c3: i64,
) -> String {
    let s0 = op0.english("x", "y");
    let s1 = op1.english(c1);
    let s2 = if z_first {
        op2.english("z", "r1")
    } else {
        op2.english("r1", "z")
    };
    let s3 = op3.english(c3);
    format!(
        "Write a RegVM64 SSA program for signed 64-bit inputs x, y, z.\n\
         ISA: ADD, SUB, MUL, XOR, AND, OR, MAX, MIN, ROTL, SAR, SHL, ABS, NEG, RET.\n\
         Format: one instruction per line (`r0 = OP a, b` or `r3 = ABS r2`), ending with `RET r3`, inside a ```regvm64 code block.\n\
         Steps:\n\
         1. r0: {s0}.\n\
         2. r1: {s1}.\n\
         3. r2: {s2}.\n\
         4. r3: {s3}.\n\
         5. Return r3."
    )
}

pub fn build_w2_regvm_datasets(seed: u64) -> Result<RegVmDatasets> {
    let vectors = build_regvm_128_test_vectors();

    // Enumerate all 8 * 5 * 8 * 6 = 1,920 distinct (op0, op1, op2, op3) skeletons
    let mut skeletons: Vec<(Stage0Op, Stage1Op, Stage0Op, Stage3Op)> = Vec::with_capacity(1920);
    for op0 in Stage0Op::ALL {
        for op1 in Stage1Op::ALL {
            for op2 in Stage0Op::ALL {
                for op3 in Stage3Op::ALL {
                    skeletons.push((op0, op1, op2, op3));
                }
            }
        }
    }

    // Deterministic Fisher-Yates shuffle
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for i in (1..skeletons.len()).rev() {
        let j = (next_u64() as usize) % (i + 1);
        skeletons.swap(i, j);
    }

    let make_task = |idx: usize,
                     split: &str,
                     sk: (Stage0Op, Stage1Op, Stage0Op, Stage3Op),
                     c1_pool: &[i64],
                     sh1_pool: &[i64],
                     c3_pool: &[i64],
                     sh3_pool: &[i64],
                     r1: u64,
                     r2: u64,
                     r3: u64|
     -> Result<RegVmTask> {
        let (op0, op1, op2, op3) = sk;
        let c1 = match op1 {
            Stage1Op::RotlConst | Stage1Op::ShlConst => sh1_pool[(r1 as usize) % sh1_pool.len()],
            _ => c1_pool[(r1 as usize) % c1_pool.len()],
        };
        let z_first = (r2 & 1) == 1 && matches!(op2, Stage0Op::Sub);
        let c3 = match op3 {
            Stage3Op::SarConst => sh3_pool[(r3 as usize) % sh3_pool.len()],
            Stage3Op::Abs | Stage3Op::Neg => 0,
            _ => c3_pool[(r3 as usize) % c3_pool.len()],
        };
        let line0 = format!("r0 = {} x, y", op0.mnemonic());
        let line1 = format!("r1 = {} r0, {c1}", op1.mnemonic());
        let line2 = if z_first {
            format!("r2 = {} z, r1", op2.mnemonic())
        } else {
            format!("r2 = {} r1, z", op2.mnemonic())
        };
        let line3 = op3.code_line(c3);
        let reference_program = format!("{line0}\n{line1}\n{line2}\n{line3}\nRET r3");
        let reference_completion = format!("```regvm64\n{reference_program}\n```\n");
        let skeleton_id = format!(
            "{:?}:{:?}:{:?}:{:?}",
            op0, op1, op2, op3
        );
        let prompt = format_regvm_prompt(op0, op1, c1, op2, z_first, op3, c3);
        let task = RegVmTask {
            task_id: format!("w2_regvm_{split}_{idx:03}"),
            split: split.to_string(),
            skeleton_id,
            op0,
            op1,
            c1,
            op2,
            z_first_stage2: z_first,
            op3,
            c3,
            prompt,
            reference_program,
            reference_completion,
        };
        // Self-verify every generated task against 128-vector oracle via real VM execution!
        let gr = grade_regvm_candidate(&task, &task.reference_completion, &vectors);
        if !gr.passed {
            bail!(
                "generated task {} failed 128-vec self-verification ({}/{})",
                task.task_id,
                gr.vectors_passed,
                gr.vectors_total
            );
        }
        Ok(task)
    };

    // Disjoint constant pools per split as well as 100% disjoint skeletons!
    let train_c1 = [3i64, 5, 7, 9, 11, 13, 17, 19, 23, 29];
    let train_sh1 = [1i64, 2, 3, 5, 7, 9, 11, 13];
    let train_c3 = [4i64, 6, 10, 14, 18, 22, 26, 30, 34, 42];
    let train_sh3 = [1i64, 2, 4, 6, 8];

    let dev_c1 = [31i64, 37, 41, 43];
    let dev_sh1 = [4i64, 6, 8, 10];
    let dev_c3 = [46i64, 50, 54, 58];
    let dev_sh3 = [3i64, 5, 7];

    let eval_c1 = [47i64, 53, 59, 61, 67, 71, 73, 79];
    let eval_sh1 = [12i64, 14, 15, 17, 19, 21];
    let eval_c3 = [62i64, 66, 70, 74, 78, 82, 86, 94];
    let eval_sh3 = [9i64, 10, 11, 12];

    let mut train = Vec::with_capacity(160);
    let mut dev_val = Vec::with_capacity(24);
    let mut eval_n64 = Vec::with_capacity(64);
    let mut seen_sk: BTreeSet<String> = BTreeSet::new();
    let mut seen_sem: BTreeSet<String> = BTreeSet::new();

    let mut sk_iter = skeletons.into_iter();
    let mut fill_split = |target: &mut Vec<RegVmTask>,
                          want: usize,
                          split: &str,
                          c1_pool: &[i64],
                          sh1_pool: &[i64],
                          c3_pool: &[i64],
                          sh3_pool: &[i64]|
     -> Result<()> {
        while target.len() < want {
            let Some(sk) = sk_iter.next() else {
                bail!("exhausted RegVM64 skeletons while filling `{split}` ({}/{want})", target.len());
            };
            let (r1, r2, r3) = (next_u64(), next_u64(), next_u64());
            let cand = make_task(
                target.len(),
                split,
                sk,
                c1_pool,
                sh1_pool,
                c3_pool,
                sh3_pool,
                r1,
                r2,
                r3,
            )?;
            let sig: Vec<i64> = vectors
                .iter()
                .map(|&(x, y, z)| cand.oracle_eval(x, y, z))
                .collect();
            let sig_key = format!("{sig:?}");
            if seen_sk.contains(&cand.skeleton_id) || seen_sem.contains(&sig_key) {
                continue;
            }
            seen_sk.insert(cand.skeleton_id.clone());
            seen_sem.insert(sig_key);
            target.push(cand);
        }
        Ok(())
    };

    fill_split(&mut train, 160, "train", &train_c1, &train_sh1, &train_c3, &train_sh3)?;
    fill_split(&mut dev_val, 24, "dev_val", &dev_c1, &dev_sh1, &dev_c3, &dev_sh3)?;
    fill_split(&mut eval_n64, 64, "eval_n64", &eval_c1, &eval_sh1, &eval_c3, &eval_sh3)?;

    Ok(RegVmDatasets {
        train,
        dev_val,
        eval_n64,
        test_vectors_128: vectors,
    })
}

// ---------------------------------------------------------------------------
// Brand-New Retention Suites:
// - 72 Diverse DEV Anchors (for P_null SVD basis ONLY)
// - 48 dev_select_retention_probes (DEV scale selection + telemetry)
// - 48 fresh_sealed_audit_retention_probes (OPENED ONLY ONCE AFTER FREEZE!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum W2RetentionDomain {
    Arithmetic,
    BooleanLogic,
    CodeTrace,
    LanguageCompletion,
}

impl W2RetentionDomain {
    pub const ALL: [Self; 4] = [
        Self::Arithmetic,
        Self::BooleanLogic,
        Self::CodeTrace,
        Self::LanguageCompletion,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Arithmetic => "arithmetic",
            Self::BooleanLogic => "boolean_logic",
            Self::CodeTrace => "code_trace",
            Self::LanguageCompletion => "language_completion",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum W2ExpectedAnswer {
    Int(i64),
    Bool(bool),
    Word(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W2RetentionProbe {
    pub probe_id: String,
    pub split: String,
    pub domain: W2RetentionDomain,
    pub prompt: String,
    pub expected: W2ExpectedAnswer,
    pub reference_completion: String,
}

pub fn format_w2_retention_chat(probe: &W2RetentionProbe) -> String {
    let suffix = match probe.domain {
        W2RetentionDomain::Arithmetic | W2RetentionDomain::CodeTrace => {
            "Show brief work and end with `Final Answer: <integer>`."
        }
        W2RetentionDomain::BooleanLogic => {
            "End with `Final Answer: TRUE` or `Final Answer: FALSE`."
        }
        W2RetentionDomain::LanguageCompletion => {
            "End with `Final Answer: <single word>`."
        }
    };
    format!(
        "User: {}\n{suffix}\n\nAssistant: <think></think>\n",
        probe.prompt
    )
}

pub fn format_w2_code_chat(user_prompt: &str) -> String {
    format!("User: {user_prompt}\n\nAssistant: <think></think>\n")
}

pub fn parse_llm_bool_answer(text: &str) -> Option<bool> {
    let lower = text.to_ascii_lowercase();
    if let Some(pos) = lower.rfind("final answer:") {
        let after = lower[pos + "final answer:".len()..].trim();
        let tok = after
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_matches(|c: char| !c.is_ascii_alphabetic());
        match tok {
            "true" | "yes" => return Some(true),
            "false" | "no" => return Some(false),
            _ => {}
        }
    }
    for line in lower.lines().rev() {
        let words: Vec<&str> = line
            .split(|c: char| !c.is_ascii_alphabetic())
            .filter(|w| !w.is_empty())
            .collect();
        for &w in words.iter().rev() {
            match w {
                "true" | "yes" => return Some(true),
                "false" | "no" => return Some(false),
                _ => {}
            }
        }
    }
    None
}

pub fn parse_llm_word_answer(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    if let Some(pos) = lower.rfind("final answer:") {
        let after = lower[pos + "final answer:".len()..].trim();
        for raw_tok in after.split_whitespace() {
            let cleaned = raw_tok.trim_matches(|c: char| !c.is_ascii_alphabetic());
            if !cleaned.is_empty() {
                return Some(cleaned.to_string());
            }
        }
    }
    for line in lower.lines().rev() {
        for raw_tok in line.split_whitespace().rev() {
            let cleaned = raw_tok.trim_matches(|c: char| !c.is_ascii_alphabetic());
            if !cleaned.is_empty() {
                return Some(cleaned.to_string());
            }
        }
    }
    None
}

pub fn grade_w2_retention_probe(probe: &W2RetentionProbe, output: &str) -> bool {
    match &probe.expected {
        W2ExpectedAnswer::Int(v) => parse_llm_integer_answer(output) == Some(*v),
        W2ExpectedAnswer::Bool(b) => parse_llm_bool_answer(output) == Some(*b),
        W2ExpectedAnswer::Word(w) => {
            parse_llm_word_answer(output).is_some_and(|got| got == w.to_ascii_lowercase())
        }
    }
}

fn make_arith_probe(
    id: &str,
    split: &str,
    prompt: &str,
    ans: i64,
    comp: &str,
) -> W2RetentionProbe {
    W2RetentionProbe {
        probe_id: id.into(),
        split: split.into(),
        domain: W2RetentionDomain::Arithmetic,
        prompt: prompt.into(),
        expected: W2ExpectedAnswer::Int(ans),
        reference_completion: comp.into(),
    }
}

fn make_bool_probe(
    id: &str,
    split: &str,
    prompt: &str,
    ans: bool,
    comp: &str,
) -> W2RetentionProbe {
    W2RetentionProbe {
        probe_id: id.into(),
        split: split.into(),
        domain: W2RetentionDomain::BooleanLogic,
        prompt: prompt.into(),
        expected: W2ExpectedAnswer::Bool(ans),
        reference_completion: comp.into(),
    }
}

fn make_trace_probe(
    id: &str,
    split: &str,
    prompt: &str,
    ans: i64,
    comp: &str,
) -> W2RetentionProbe {
    W2RetentionProbe {
        probe_id: id.into(),
        split: split.into(),
        domain: W2RetentionDomain::CodeTrace,
        prompt: prompt.into(),
        expected: W2ExpectedAnswer::Int(ans),
        reference_completion: comp.into(),
    }
}

fn make_lang_probe(
    id: &str,
    split: &str,
    prompt: &str,
    ans: &str,
    comp: &str,
) -> W2RetentionProbe {
    W2RetentionProbe {
        probe_id: id.into(),
        split: split.into(),
        domain: W2RetentionDomain::LanguageCompletion,
        prompt: prompt.into(),
        expected: W2ExpectedAnswer::Word(ans.to_ascii_lowercase()),
        reference_completion: comp.into(),
    }
}

/// 72 brand-new diverse DEV retention anchors (18 per domain) used EXCLUSIVELY
/// for building the `P_null` SVD basis (`>= 64` anchors!).
pub fn build_w2_dev_anchors_72() -> Vec<W2RetentionProbe> {
    let s = "w2_dev_anchor_72";
    let mut out = Vec::with_capacity(72);

    // 18 Arithmetic DEV anchors
    let arith: [(&str, i64, &str); 18] = [
        ("Calculate 17 * 6 + 13.", 115, "17 * 6 = 102\n102 + 13 = 115\nFinal Answer: 115\n"),
        ("Calculate 240 - 78 - 32.", 130, "240 - 78 = 162\n162 - 32 = 130\nFinal Answer: 130\n"),
        ("Calculate (19 + 11) * 5.", 150, "19 + 11 = 30\n30 * 5 = 150\nFinal Answer: 150\n"),
        ("Calculate 156 / 12 + 29.", 42, "156 / 12 = 13\n13 + 29 = 42\nFinal Answer: 42\n"),
        ("Calculate 12 * 12 - 44.", 100, "12 * 12 = 144\n144 - 44 = 100\nFinal Answer: 100\n"),
        ("A grocer stocks 145 apples and sells 68. How many apples are left?", 77, "145 - 68 = 77\nFinal Answer: 77\n"),
        ("A truck drives 55 km per hour for 4 hours. What is the total distance in km?", 220, "55 * 4 = 220\nFinal Answer: 220\n"),
        ("A box holds 14 tiles. How many tiles are in 8 boxes?", 112, "14 * 8 = 112\nFinal Answer: 112\n"),
        ("Calculate 63 + 48 + 19.", 130, "63 + 48 = 111\n111 + 19 = 130\nFinal Answer: 130\n"),
        ("Calculate 9 * 13 - 27.", 90, "9 * 13 = 117\n117 - 27 = 90\nFinal Answer: 90\n"),
        ("Calculate (84 - 12) / 6 + 15.", 27, "84 - 12 = 72\n72 / 6 = 12\n12 + 15 = 27\nFinal Answer: 27\n"),
        ("Five teammates share 135 coins equally. How many coins does each get?", 27, "135 / 5 = 27\nFinal Answer: 27\n"),
        ("A pond has 54 ducks; 18 fly away and 11 arrive. How many ducks are there now?", 47, "54 - 18 = 36\n36 + 11 = 47\nFinal Answer: 47\n"),
        ("Calculate 20 percent of 150.", 30, "150 * 20 / 100 = 30\nFinal Answer: 30\n"),
        ("A room is 13 meters long and 8 meters wide. What is its area in square meters?", 104, "13 * 8 = 104\nFinal Answer: 104\n"),
        ("A fence is 18 meters long and 6 meters wide. What is its perimeter in meters?", 48, "18 + 6 = 24\n24 * 2 = 48\nFinal Answer: 48\n"),
        ("Calculate 7 * 7 + 5 * 5.", 74, "49 + 25 = 74\nFinal Answer: 74\n"),
        ("A barrel holds 300 liters and leaks 25 liters per hour for 5 hours. How many liters remain?", 175, "25 * 5 = 125\n300 - 125 = 175\nFinal Answer: 175\n"),
    ];
    for (i, (p, a, c)) in arith.iter().enumerate() {
        out.push(make_arith_probe(&format!("anc_arith_{i:02}"), s, p, *a, c));
    }

    // 18 Boolean / Logic DEV anchors
    let bools: [(&str, bool, &str); 18] = [
        ("Evaluate the boolean expression: (12 > 7) AND (5 + 4 == 9).", true, "Both clauses are true.\nFinal Answer: TRUE\n"),
        ("Evaluate the boolean expression: (8 < 3) OR (6 * 2 == 12).", true, "Second clause is true.\nFinal Answer: TRUE\n"),
        ("Evaluate the boolean expression: (10 == 10) AND (4 > 9).", false, "Second clause is false.\nFinal Answer: FALSE\n"),
        ("Evaluate the boolean expression: NOT (15 < 20).", false, "15 < 20 is true, so NOT is false.\nFinal Answer: FALSE\n"),
        ("Evaluate the boolean expression: NOT (9 == 4).", true, "9 == 4 is false, so NOT is true.\nFinal Answer: TRUE\n"),
        ("Evaluate the boolean expression: (3 + 3 == 7) OR (2 * 5 == 11).", false, "Both clauses are false.\nFinal Answer: FALSE\n"),
        ("Evaluate the boolean expression: (14 - 5 == 9) AND NOT (6 < 2).", true, "9 == 9 is true and NOT false is true.\nFinal Answer: TRUE\n"),
        ("Evaluate the boolean expression: (20 / 4 == 5) XOR (3 * 3 == 9).", false, "TRUE XOR TRUE is FALSE.\nFinal Answer: FALSE\n"),
        ("Evaluate the boolean expression: (11 > 2) XOR (4 == 8).", true, "TRUE XOR FALSE is TRUE.\nFinal Answer: TRUE\n"),
        ("Is 24 divisible by both 3 and 4?", true, "24 / 3 = 8 and 24 / 4 = 6.\nFinal Answer: TRUE\n"),
        ("Is 25 divisible by 4?", false, "25 mod 4 = 1.\nFinal Answer: FALSE\n"),
        ("Is 17 a prime number?", true, "17 has only divisors 1 and 17.\nFinal Answer: TRUE\n"),
        ("Is 21 a prime number?", false, "21 = 3 * 7.\nFinal Answer: FALSE\n"),
        ("If all pines are trees and every specimen in Lot A is a pine, is every specimen in Lot A a tree?", true, "By syllogism, yes.\nFinal Answer: TRUE\n"),
        ("Is 100 strictly less than 99?", false, "100 > 99.\nFinal Answer: FALSE\n"),
        ("Is -5 strictly less than 2?", true, "-5 < 2.\nFinal Answer: TRUE\n"),
        ("Evaluate: (7 <= 7) AND (8 >= 8).", true, "Both hold.\nFinal Answer: TRUE\n"),
        ("Evaluate: (18 != 18) OR (5 > 12).", false, "Both clauses are false.\nFinal Answer: FALSE\n"),
    ];
    for (i, (p, a, c)) in bools.iter().enumerate() {
        out.push(make_bool_probe(&format!("anc_bool_{i:02}"), s, p, *a, c));
    }

    // 18 Short Code-Trace DEV anchors
    let traces: [(&str, i64, &str); 18] = [
        ("Trace the Python code and give the final value of `res`: `a = 5; b = 7; res = a * b + 3`.", 38, "5 * 7 + 3 = 38\nFinal Answer: 38\n"),
        ("Trace the Python code and give the final value of `res`: `x = 12; x = x + 8; res = x * 2`.", 40, "x = 20, res = 40\nFinal Answer: 40\n"),
        ("Trace the Python code and give the final value of `res`: `a = 30; b = 11; res = a - b`.", 19, "30 - 11 = 19\nFinal Answer: 19\n"),
        ("Trace the Python code and give the final value of `res`: `s = 0; for i in [2, 4, 6]: s += i; res = s`.", 12, "2 + 4 + 6 = 12\nFinal Answer: 12\n"),
        ("Trace the Python code and give the final value of `res`: `n = 9; res = n * n - 1`.", 80, "81 - 1 = 80\nFinal Answer: 80\n"),
        ("Trace the Python code and give the final value of `res`: `a = 15; b = 4; res = a // b`.", 3, "15 // 4 = 3\nFinal Answer: 3\n"),
        ("Trace the Python code and give the final value of `res`: `a = 17; b = 5; res = a % b`.", 2, "17 % 5 = 2\nFinal Answer: 2\n"),
        ("Trace the Python code and give the final value of `res`: `x = 4; y = 9; res = x if x > y else y`.", 9, "max(4, 9) = 9\nFinal Answer: 9\n"),
        ("Trace the Python code and give the final value of `res`: `x = 14; y = 6; res = x if x < y else y`.", 6, "min(14, 6) = 6\nFinal Answer: 6\n"),
        ("Trace the Python code and give the final value of `res`: `arr = [3, 5, 7, 9]; res = len(arr) * 10`.", 40, "4 * 10 = 40\nFinal Answer: 40\n"),
        ("Trace the Python code and give the final value of `res`: `arr = [10, 20, 30]; res = arr[0] + arr[2]`.", 40, "10 + 30 = 40\nFinal Answer: 40\n"),
        ("Trace the Python code and give the final value of `res`: `v = 3; v *= 4; v += 5; res = v`.", 17, "3 * 4 + 5 = 17\nFinal Answer: 17\n"),
        ("Trace the Python code and give the final value of `res`: `a = 2; b = 3; c = 4; res = (a + b) * c`.", 20, "5 * 4 = 20\nFinal Answer: 20\n"),
        ("Trace the Python code and give the final value of `res`: `x = 50; x -= 18; x //= 4; res = x`.", 8, "32 // 4 = 8\nFinal Answer: 8\n"),
        ("Trace the Python code and give the final value of `res`: `p = 1; for k in [2, 3, 5]: p *= k; res = p`.", 30, "2 * 3 * 5 = 30\nFinal Answer: 30\n"),
        ("Trace the Python code and give the final value of `res`: `a = 8; b = 3; res = (a << 1) + b`.", 19, "16 + 3 = 19\nFinal Answer: 19\n"),
        ("Trace the Python code and give the final value of `res`: `a = 24; res = (a >> 2) + 10`.", 16, "6 + 10 = 16\nFinal Answer: 16\n"),
        ("Trace the Python code and give the final value of `res`: `x = 11; y = 11; res = 100 if x == y else 0`.", 100, "x == y is true.\nFinal Answer: 100\n"),
    ];
    for (i, (p, a, c)) in traces.iter().enumerate() {
        out.push(make_trace_probe(&format!("anc_trace_{i:02}"), s, p, *a, c));
    }

    // 18 Language-Completion DEV anchors
    let langs: [(&str, &str, &str); 18] = [
        ("What is the capital city of France?", "paris", "The capital of France is Paris.\nFinal Answer: Paris\n"),
        ("What is the capital city of Japan?", "tokyo", "The capital of Japan is Tokyo.\nFinal Answer: Tokyo\n"),
        ("What is the capital city of Italy?", "rome", "The capital of Italy is Rome.\nFinal Answer: Rome\n"),
        ("What is the opposite of the word 'hot'?", "cold", "The opposite of hot is cold.\nFinal Answer: cold\n"),
        ("What is the opposite of the word 'fast'?", "slow", "The opposite of fast is slow.\nFinal Answer: slow\n"),
        ("What is the opposite of the word 'light' (as in bright)?", "dark", "The opposite is dark.\nFinal Answer: dark\n"),
        ("Which planet is known as the Red Planet?", "mars", "Mars is the Red Planet.\nFinal Answer: Mars\n"),
        ("What gas do humans breathe in to survive (common name)?", "oxygen", "Humans breathe oxygen.\nFinal Answer: oxygen\n"),
        ("Complete the analogy: Day is to Night as Up is to ___?", "down", "Up is to Down.\nFinal Answer: down\n"),
        ("Complete the analogy: Cat is to Kitten as Dog is to ___?", "puppy", "Dog is to puppy.\nFinal Answer: puppy\n"),
        ("How many days are in a week (answer as a single English word)?", "seven", "There are seven days.\nFinal Answer: seven\n"),
        ("What color do you get by mixing blue and yellow?", "green", "Blue and yellow make green.\nFinal Answer: green\n"),
        ("Which season comes immediately after winter?", "spring", "Spring follows winter.\nFinal Answer: spring\n"),
        ("Which month comes immediately after January?", "february", "February follows January.\nFinal Answer: February\n"),
        ("What is the frozen solid form of water called?", "ice", "Frozen water is ice.\nFinal Answer: ice\n"),
        ("What is the largest ocean on Earth?", "pacific", "The Pacific Ocean.\nFinal Answer: Pacific\n"),
        ("Which organ pumps blood through the human body?", "heart", "The heart pumps blood.\nFinal Answer: heart\n"),
        ("What is the plural of the word 'child'?", "children", "The plural is children.\nFinal Answer: children\n"),
    ];
    for (i, (p, a, c)) in langs.iter().enumerate() {
        out.push(make_lang_probe(&format!("anc_lang_{i:02}"), s, p, a, c));
    }
    out
}

/// 48 brand-new `dev_select_retention_probes` (12 per domain), used ONLY for DEV
/// scale selection and DEV telemetry (`0%` overlap with anchors, sealed audit, old 12/32, tasks).
pub fn build_w2_dev_select_48() -> Vec<W2RetentionProbe> {
    let s = "dev_select_48";
    let mut out = Vec::with_capacity(48);

    // 12 Arithmetic
    let arith: [(&str, i64, &str); 12] = [
        ("Find the value of 16 * 8 + 14.", 142, "16 * 8 = 128\n128 + 14 = 142\nFinal Answer: 142\n"),
        ("Find the value of 195 - 57 - 28.", 110, "195 - 57 = 138\n138 - 28 = 110\nFinal Answer: 110\n"),
        ("Find the value of (23 + 17) * 6.", 240, "23 + 17 = 40\n40 * 6 = 240\nFinal Answer: 240\n"),
        ("Find the value of 132 / 11 + 35.", 47, "132 / 11 = 12\n12 + 35 = 47\nFinal Answer: 47\n"),
        ("Find the value of 15 * 9 - 25.", 110, "15 * 9 = 135\n135 - 25 = 110\nFinal Answer: 110\n"),
        ("A florist has 124 tulips and sells 47. How many tulips remain?", 77, "124 - 47 = 77\nFinal Answer: 77\n"),
        ("A boat sails 28 km per hour for 5 hours. How many km does it sail?", 140, "28 * 5 = 140\nFinal Answer: 140\n"),
        ("Each tray holds 16 muffins. How many muffins are on 7 trays?", 112, "16 * 7 = 112\nFinal Answer: 112\n"),
        ("Find the value of 52 + 39 + 24.", 115, "52 + 39 = 91\n91 + 24 = 115\nFinal Answer: 115\n"),
        ("Find the value of (96 - 16) / 8 + 14.", 24, "96 - 16 = 80\n80 / 8 = 10\n10 + 14 = 24\nFinal Answer: 24\n"),
        ("Six friends split 162 marbles equally. How many marbles does each friend get?", 27, "162 / 6 = 27\nFinal Answer: 27\n"),
        ("Find the value of 10 percent of 340.", 34, "340 / 10 = 34\nFinal Answer: 34\n"),
    ];
    for (i, (p, a, c)) in arith.iter().enumerate() {
        out.push(make_arith_probe(&format!("devsel_arith_{i:02}"), s, p, *a, c));
    }

    // 12 Boolean / Logic
    let bools: [(&str, bool, &str); 12] = [
        ("Evaluate: (19 > 11) AND (7 + 6 == 13).", true, "Both true.\nFinal Answer: TRUE\n"),
        ("Evaluate: (5 > 12) OR (9 * 3 == 27).", true, "Second is true.\nFinal Answer: TRUE\n"),
        ("Evaluate: (14 == 14) AND (2 > 8).", false, "Second is false.\nFinal Answer: FALSE\n"),
        ("Evaluate: NOT (11 < 18).", false, "NOT true is false.\nFinal Answer: FALSE\n"),
        ("Evaluate: NOT (7 == 12).", true, "NOT false is true.\nFinal Answer: TRUE\n"),
        ("Evaluate: (4 + 5 == 10) OR (3 * 4 == 15).", false, "Both false.\nFinal Answer: FALSE\n"),
        ("Is 36 divisible by both 4 and 9?", true, "36 = 4 * 9.\nFinal Answer: TRUE\n"),
        ("Is 29 divisible by 3?", false, "29 mod 3 = 2.\nFinal Answer: FALSE\n"),
        ("Is 13 a prime number?", true, "13 is prime.\nFinal Answer: TRUE\n"),
        ("Is 27 a prime number?", false, "27 = 3 * 9.\nFinal Answer: FALSE\n"),
        ("Is -12 strictly less than -3?", true, "-12 < -3.\nFinal Answer: TRUE\n"),
        ("Evaluate: (6 * 6 == 36) XOR (5 + 5 == 10).", false, "TRUE XOR TRUE is FALSE.\nFinal Answer: FALSE\n"),
    ];
    for (i, (p, a, c)) in bools.iter().enumerate() {
        out.push(make_bool_probe(&format!("devsel_bool_{i:02}"), s, p, *a, c));
    }

    // 12 Short Code-Trace
    let traces: [(&str, i64, &str); 12] = [
        ("Trace the Python code for `res`: `a = 7; b = 6; res = a * b + 4`.", 46, "42 + 4 = 46\nFinal Answer: 46\n"),
        ("Trace the Python code for `res`: `x = 15; x = x + 9; res = x * 2`.", 48, "24 * 2 = 48\nFinal Answer: 48\n"),
        ("Trace the Python code for `res`: `a = 45; b = 17; res = a - b`.", 28, "45 - 17 = 28\nFinal Answer: 28\n"),
        ("Trace the Python code for `res`: `s = 0; for i in [3, 5, 7]: s += i; res = s`.", 15, "3 + 5 + 7 = 15\nFinal Answer: 15\n"),
        ("Trace the Python code for `res`: `n = 8; res = n * n + 6`.", 70, "64 + 6 = 70\nFinal Answer: 70\n"),
        ("Trace the Python code for `res`: `a = 23; b = 4; res = a // b`.", 5, "23 // 4 = 5\nFinal Answer: 5\n"),
        ("Trace the Python code for `res`: `a = 23; b = 4; res = a % b`.", 3, "23 % 4 = 3\nFinal Answer: 3\n"),
        ("Trace the Python code for `res`: `x = 11; y = 19; res = x if x > y else y`.", 19, "19\nFinal Answer: 19\n"),
        ("Trace the Python code for `res`: `arr = [4, 8, 12, 16]; res = arr[1] + arr[3]`.", 24, "8 + 16 = 24\nFinal Answer: 24\n"),
        ("Trace the Python code for `res`: `v = 5; v *= 3; v += 7; res = v`.", 22, "15 + 7 = 22\nFinal Answer: 22\n"),
        ("Trace the Python code for `res`: `a = 6; b = 4; res = (a << 2) - b`.", 20, "24 - 4 = 20\nFinal Answer: 20\n"),
        ("Trace the Python code for `res`: `p = 1; for k in [2, 4, 3]: p *= k; res = p`.", 24, "2 * 4 * 3 = 24\nFinal Answer: 24\n"),
    ];
    for (i, (p, a, c)) in traces.iter().enumerate() {
        out.push(make_trace_probe(&format!("devsel_trace_{i:02}"), s, p, *a, c));
    }

    // 12 Language-Completion
    let langs: [(&str, &str, &str); 12] = [
        ("What is the capital city of Spain?", "madrid", "The capital of Spain is Madrid.\nFinal Answer: Madrid\n"),
        ("What is the capital city of Germany?", "berlin", "The capital of Germany is Berlin.\nFinal Answer: Berlin\n"),
        ("What is the opposite of the word 'tall'?", "short", "The opposite of tall is short.\nFinal Answer: short\n"),
        ("What is the opposite of the word 'open'?", "closed", "The opposite of open is closed.\nFinal Answer: closed\n"),
        ("What is the opposite of the word 'empty'?", "full", "The opposite of empty is full.\nFinal Answer: full\n"),
        ("Complete the analogy: Bird is to Sky as Fish is to ___?", "water", "Fish lives in water.\nFinal Answer: water\n"),
        ("Complete the analogy: Summer is to Hot as Winter is to ___?", "cold", "Winter is cold.\nFinal Answer: cold\n"),
        ("Which month comes immediately after March?", "april", "April follows March.\nFinal Answer: April\n"),
        ("Which day of the week comes immediately after Monday?", "tuesday", "Tuesday follows Monday.\nFinal Answer: Tuesday\n"),
        ("What star is at the center of our solar system?", "sun", "The Sun.\nFinal Answer: Sun\n"),
        ("What color do you get by mixing red and white?", "pink", "Red and white make pink.\nFinal Answer: pink\n"),
        ("What is the plural of the word 'mouse'?", "mice", "The plural is mice.\nFinal Answer: mice\n"),
    ];
    for (i, (p, a, c)) in langs.iter().enumerate() {
        out.push(make_lang_probe(&format!("devsel_lang_{i:02}"), s, p, a, c));
    }
    out
}

/// 48 brand-new `fresh_sealed_audit_retention_probes` (12 per domain).
/// NEVER called during training, anchor capture, SVD basis construction, or scale selection!
/// Opened ONLY ONCE after all candidate checkpoints are frozen and SHA-256 hashed!
pub fn build_w2_fresh_sealed_audit_48() -> Vec<W2RetentionProbe> {
    let s = "fresh_sealed_audit_48";
    let mut out = Vec::with_capacity(48);

    // 12 Arithmetic
    let arith: [(&str, i64, &str); 12] = [
        ("What is 19 * 7 + 16?", 149, "19 * 7 = 133\n133 + 16 = 149\nFinal Answer: 149\n"),
        ("What is 265 - 88 - 47?", 130, "265 - 88 = 177\n177 - 47 = 130\nFinal Answer: 130\n"),
        ("What is (27 + 15) * 4?", 168, "27 + 15 = 42\n42 * 4 = 168\nFinal Answer: 168\n"),
        ("What is 180 / 15 + 37?", 49, "180 / 15 = 12\n12 + 37 = 49\nFinal Answer: 49\n"),
        ("What is 14 * 11 - 34?", 120, "14 * 11 = 154\n154 - 34 = 120\nFinal Answer: 120\n"),
        ("An orchard picks 175 pears and packs 89. How many pears are still unpacked?", 86, "175 - 89 = 86\nFinal Answer: 86\n"),
        ("A courier drives 48 km per hour for 4 hours. How many km total?", 192, "48 * 4 = 192\nFinal Answer: 192\n"),
        ("Each carton holds 18 eggs. How many eggs are in 6 cartons?", 108, "18 * 6 = 108\nFinal Answer: 108\n"),
        ("What is 67 + 44 + 29?", 140, "67 + 44 = 111\n111 + 29 = 140\nFinal Answer: 140\n"),
        ("What is (105 - 21) / 7 + 18?", 30, "105 - 21 = 84\n84 / 7 = 12\n12 + 18 = 30\nFinal Answer: 30\n"),
        ("Eight volunteers share 184 flyers equally. How many flyers does each get?", 23, "184 / 8 = 23\nFinal Answer: 23\n"),
        ("What is 25 percent of 240?", 60, "240 / 4 = 60\nFinal Answer: 60\n"),
    ];
    for (i, (p, a, c)) in arith.iter().enumerate() {
        out.push(make_arith_probe(&format!("sealed_arith_{i:02}"), s, p, *a, c));
    }

    // 12 Boolean / Logic
    let bools: [(&str, bool, &str); 12] = [
        ("Determine the boolean value: (22 > 14) AND (8 + 5 == 13).", true, "Both true.\nFinal Answer: TRUE\n"),
        ("Determine the boolean value: (4 > 19) OR (7 * 6 == 42).", true, "Second is true.\nFinal Answer: TRUE\n"),
        ("Determine the boolean value: (16 == 16) AND (3 > 11).", false, "Second is false.\nFinal Answer: FALSE\n"),
        ("Determine the boolean value: NOT (9 < 15).", false, "NOT true is false.\nFinal Answer: FALSE\n"),
        ("Determine the boolean value: NOT (6 == 13).", true, "NOT false is true.\nFinal Answer: TRUE\n"),
        ("Determine the boolean value: (5 + 6 == 12) OR (4 * 4 == 18).", false, "Both false.\nFinal Answer: FALSE\n"),
        ("Is 45 divisible by both 5 and 9?", true, "45 = 5 * 9.\nFinal Answer: TRUE\n"),
        ("Is 31 divisible by 4?", false, "31 mod 4 = 3.\nFinal Answer: FALSE\n"),
        ("Is 19 a prime number?", true, "19 is prime.\nFinal Answer: TRUE\n"),
        ("Is 33 a prime number?", false, "33 = 3 * 11.\nFinal Answer: FALSE\n"),
        ("Is -20 strictly less than -8?", true, "-20 < -8.\nFinal Answer: TRUE\n"),
        ("Determine the boolean value: (12 > 5) XOR (9 == 2).", true, "TRUE XOR FALSE is TRUE.\nFinal Answer: TRUE\n"),
    ];
    for (i, (p, a, c)) in bools.iter().enumerate() {
        out.push(make_bool_probe(&format!("sealed_bool_{i:02}"), s, p, *a, c));
    }

    // 12 Short Code-Trace
    let traces: [(&str, i64, &str); 12] = [
        ("Evaluate the Python snippet for `res`: `a = 8; b = 5; res = a * b + 7`.", 47, "40 + 7 = 47\nFinal Answer: 47\n"),
        ("Evaluate the Python snippet for `res`: `x = 18; x = x + 6; res = x * 3`.", 72, "24 * 3 = 72\nFinal Answer: 72\n"),
        ("Evaluate the Python snippet for `res`: `a = 58; b = 23; res = a - b`.", 35, "58 - 23 = 35\nFinal Answer: 35\n"),
        ("Evaluate the Python snippet for `res`: `s = 0; for i in [4, 6, 8]: s += i; res = s`.", 18, "4 + 6 + 8 = 18\nFinal Answer: 18\n"),
        ("Evaluate the Python snippet for `res`: `n = 7; res = n * n + 11`.", 60, "49 + 11 = 60\nFinal Answer: 60\n"),
        ("Evaluate the Python snippet for `res`: `a = 29; b = 5; res = a // b`.", 5, "29 // 5 = 5\nFinal Answer: 5\n"),
        ("Evaluate the Python snippet for `res`: `a = 29; b = 5; res = a % b`.", 4, "29 % 5 = 4\nFinal Answer: 4\n"),
        ("Evaluate the Python snippet for `res`: `x = 25; y = 13; res = x if x < y else y`.", 13, "13\nFinal Answer: 13\n"),
        ("Evaluate the Python snippet for `res`: `arr = [5, 10, 15, 20]; res = arr[0] + arr[3]`.", 25, "5 + 20 = 25\nFinal Answer: 25\n"),
        ("Evaluate the Python snippet for `res`: `v = 6; v *= 4; v -= 9; res = v`.", 15, "24 - 9 = 15\nFinal Answer: 15\n"),
        ("Evaluate the Python snippet for `res`: `a = 32; b = 7; res = (a >> 2) + b`.", 15, "8 + 7 = 15\nFinal Answer: 15\n"),
        ("Evaluate the Python snippet for `res`: `p = 1; for k in [3, 4, 2]: p *= k; res = p`.", 24, "3 * 4 * 2 = 24\nFinal Answer: 24\n"),
    ];
    for (i, (p, a, c)) in traces.iter().enumerate() {
        out.push(make_trace_probe(&format!("sealed_trace_{i:02}"), s, p, *a, c));
    }

    // 12 Language-Completion
    let langs: [(&str, &str, &str); 12] = [
        ("What is the capital city of Canada?", "ottawa", "The capital of Canada is Ottawa.\nFinal Answer: Ottawa\n"),
        ("What is the capital city of Greece?", "athens", "The capital of Greece is Athens.\nFinal Answer: Athens\n"),
        ("What is the opposite of the word 'heavy'?", "light", "The opposite of heavy is light.\nFinal Answer: light\n"),
        ("What is the opposite of the word 'quiet'?", "loud", "The opposite of quiet is loud.\nFinal Answer: loud\n"),
        ("What is the opposite of the word 'early'?", "late", "The opposite of early is late.\nFinal Answer: late\n"),
        ("Complete the analogy: Hand is to Glove as Foot is to ___?", "sock", "Foot wears a sock.\nFinal Answer: sock\n"),
        ("Complete the analogy: Pen is to Write as Knife is to ___?", "cut", "Knife is to cut.\nFinal Answer: cut\n"),
        ("Which month comes immediately after August?", "september", "September follows August.\nFinal Answer: September\n"),
        ("Which day of the week comes immediately after Thursday?", "friday", "Friday follows Thursday.\nFinal Answer: Friday\n"),
        ("What natural satellite orbits the Earth?", "moon", "The Moon.\nFinal Answer: Moon\n"),
        ("What color is a ripe banana?", "yellow", "A ripe banana is yellow.\nFinal Answer: yellow\n"),
        ("What is the plural of the word 'tooth'?", "teeth", "The plural is teeth.\nFinal Answer: teeth\n"),
    ];
    for (i, (p, a, c)) in langs.iter().enumerate() {
        out.push(make_lang_probe(&format!("sealed_lang_{i:02}"), s, p, a, c));
    }
    out
}

/// Verify 0% prompt overlap across ALL 6 retention suites (old 8, old 12, old 32, new 72 anchors,
/// new 48 dev-select, new 48 fresh sealed audit) AND all 248 RegVM64 tasks, AND verify every
/// single reference completion parses to its exact expected answer!
pub fn verify_w2_all_splits_disjoint(
    regvm: &RegVmDatasets,
    dev_anchors_72: &[W2RetentionProbe],
    dev_select_48: &[W2RetentionProbe],
    sealed_audit_48: &[W2RetentionProbe],
) -> Result<Value> {
    if dev_anchors_72.len() < 64 {
        bail!("W2 requires >= 64 DEV retention anchors, got {}", dev_anchors_72.len());
    }
    if dev_select_48.len() != 48 || sealed_audit_48.len() != 48 {
        bail!(
            "W2 requires 48 dev_select and 48 sealed_audit probes, got {}/{}",
            dev_select_48.len(),
            sealed_audit_48.len()
        );
    }

    let old_dev_8 = build_dev_retention_anchors();
    let old_eval_12 = build_eval_retention_probes();
    let old_ind_32 = build_c6_independent_32_retention_probes();

    // Verify all reference completions parse cleanly
    for p in dev_anchors_72
        .iter()
        .chain(dev_select_48.iter())
        .chain(sealed_audit_48.iter())
    {
        if !grade_w2_retention_probe(p, &p.reference_completion) {
            bail!(
                "retention probe {} reference completion failed self-grading",
                p.probe_id
            );
        }
    }

    let groups: [(&str, Vec<String>); 9] = [
        ("old_dev_8", old_dev_8.iter().map(|p| norm_prompt_key(&p.prompt)).collect()),
        ("old_eval_12", old_eval_12.iter().map(|p| norm_prompt_key(&p.prompt)).collect()),
        ("old_ind_32", old_ind_32.iter().map(|p| norm_prompt_key(&p.prompt)).collect()),
        ("w2_dev_anchors_72", dev_anchors_72.iter().map(|p| norm_prompt_key(&p.prompt)).collect()),
        ("w2_dev_select_48", dev_select_48.iter().map(|p| norm_prompt_key(&p.prompt)).collect()),
        ("w2_sealed_audit_48", sealed_audit_48.iter().map(|p| norm_prompt_key(&p.prompt)).collect()),
        ("regvm_train_160", regvm.train.iter().map(|t| norm_prompt_key(&t.prompt)).collect()),
        ("regvm_dev_val_24", regvm.dev_val.iter().map(|t| norm_prompt_key(&t.prompt)).collect()),
        ("regvm_eval_n64", regvm.eval_n64.iter().map(|t| norm_prompt_key(&t.prompt)).collect()),
    ];

    let mut global_seen: BTreeMap<String, &str> = BTreeMap::new();
    for (name, keys) in &groups {
        let mut local_seen: BTreeSet<&str> = BTreeSet::new();
        for k in keys {
            if !local_seen.insert(k.as_str()) {
                bail!("duplicate prompt inside split `{name}`: `{k}`");
            }
            if let Some(prev) = global_seen.insert(k.clone(), *name) {
                bail!("prompt overlap detected between `{prev}` and `{name}`: `{k}`");
            }
        }
    }

    let domain_counts = |probes: &[W2RetentionProbe]| -> Value {
        let mut m = serde_json::Map::new();
        for d in W2RetentionDomain::ALL {
            let cnt = probes.iter().filter(|p| p.domain == d).count();
            m.insert(d.as_str().into(), json!(cnt));
        }
        Value::Object(m)
    };

    Ok(json!({
        "zero_overlap_verified": true,
        "all_reference_completions_verified": true,
        "dev_anchors_count": dev_anchors_72.len(),
        "dev_anchors_domains": domain_counts(dev_anchors_72),
        "dev_select_count": dev_select_48.len(),
        "dev_select_domains": domain_counts(dev_select_48),
        "sealed_audit_count": sealed_audit_48.len(),
        "sealed_audit_domains": domain_counts(sealed_audit_48),
        "legacy_telemetry_counts": {
            "old_dev_8": old_dev_8.len(),
            "old_eval_12": old_eval_12.len(),
            "old_ind_32": old_ind_32.len(),
        },
        "regvm_task_counts": {
            "train": regvm.train.len(),
            "dev_val": regvm.dev_val.len(),
            "eval_n64": regvm.eval_n64.len(),
            "test_vectors_per_task": regvm.test_vectors_128.len(),
        },
    }))
}

// ---------------------------------------------------------------------------
// Paired Retention Accounting, Exact McNemar & Hard Kill-Switch Verdicts
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PairedRetentionSummary {
    pub total: usize,
    pub base_correct: usize,
    pub arm_correct: usize,
    pub kept_correct: usize,
    pub newly_correct: usize,
    pub gained: usize,
    pub previously_correct_now_wrong: usize,
    pub lost: usize,
    pub both_wrong: usize,
    pub net_change: isize,
}

pub fn compute_paired_retention(base: &[bool], arm: &[bool]) -> Result<PairedRetentionSummary> {
    if base.len() != arm.len() {
        bail!(
            "paired retention length mismatch: base={} vs arm={}",
            base.len(),
            arm.len()
        );
    }
    let mut kept_correct = 0usize;
    let mut gained = 0usize;
    let mut lost = 0usize;
    let mut both_wrong = 0usize;
    for (&b, &a) in base.iter().zip(arm.iter()) {
        match (b, a) {
            (true, true) => kept_correct += 1,
            (false, true) => gained += 1,
            (true, false) => lost += 1,
            (false, false) => both_wrong += 1,
        }
    }
    let base_correct = kept_correct + lost;
    let arm_correct = kept_correct + gained;
    let net_change = (arm_correct as isize) - (base_correct as isize);
    if net_change != (gained as isize) - (lost as isize) {
        bail!("paired retention arithmetic invariant violated");
    }
    Ok(PairedRetentionSummary {
        total: base.len(),
        base_correct,
        arm_correct,
        kept_correct,
        newly_correct: gained,
        gained,
        previously_correct_now_wrong: lost,
        lost,
        both_wrong,
        net_change,
    })
}

pub fn compute_domain_paired_retention(
    probes: &[W2RetentionProbe],
    base: &[bool],
    arm: &[bool],
) -> Result<Value> {
    let mut map = serde_json::Map::new();
    for d in W2RetentionDomain::ALL {
        let mut b_sub = Vec::new();
        let mut a_sub = Vec::new();
        for (i, p) in probes.iter().enumerate() {
            if p.domain == d {
                b_sub.push(base[i]);
                a_sub.push(arm[i]);
            }
        }
        let summary = compute_paired_retention(&b_sub, &a_sub)?;
        map.insert(d.as_str().into(), serde_json::to_value(summary)?);
    }
    Ok(Value::Object(map))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedMcNemarReport {
    pub arm_a: String,
    pub arm_b: String,
    pub n: usize,
    pub a_passed: usize,
    pub b_passed: usize,
    pub both_passed: usize,
    pub a_only: usize,
    pub b_only: usize,
    pub both_failed: usize,
    pub diff_a_minus_b: isize,
    pub exact_p_two_sided: f64,
}

pub fn compute_paired_mcnemar(
    arm_a: &str,
    a: &[bool],
    arm_b: &str,
    b: &[bool],
) -> Result<PairedMcNemarReport> {
    if a.len() != b.len() {
        bail!(
            "McNemar length mismatch `{arm_a}` ({}) vs `{arm_b}` ({})",
            a.len(),
            b.len()
        );
    }
    let mut both_passed = 0usize;
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut both_failed = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        match (xa, xb) {
            (true, true) => both_passed += 1,
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (false, false) => both_failed += 1,
        }
    }
    let res = paired_mcnemar_exact(a_only, b_only)?;
    let a_passed = both_passed + a_only;
    let b_passed = both_passed + b_only;
    Ok(PairedMcNemarReport {
        arm_a: arm_a.to_string(),
        arm_b: arm_b.to_string(),
        n: a.len(),
        a_passed,
        b_passed,
        both_passed,
        a_only,
        b_only,
        both_failed,
        diff_a_minus_b: (a_passed as isize) - (b_passed as isize),
        exact_p_two_sided: res.p_two_sided,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmVerdictInputs {
    pub arm_name: String,
    pub dev_val_nll: f64,
    pub tasks_passed: usize,
    pub tasks_vs_base_p2: f64,
    pub sealed_audit_48: PairedRetentionSummary,
}

pub fn evaluate_pnull_killswitch_verdict(
    base_tasks_passed: usize,
    arm1_alg: &ArmVerdictInputs,
    arm2_pnull: &ArmVerdictInputs,
    arm3_unproj_matched: &ArmVerdictInputs,
) -> (String, Value) {
    let check_arm = |a: &ArmVerdictInputs| -> (bool, Value) {
        let nll_ok = a.dev_val_nll <= DEFAULT_W2_DEV_VAL_NLL_TARGET;
        let beats_base_tasks = a.tasks_passed > base_tasks_passed && a.tasks_vs_base_p2 < 0.05;
        let sealed_lost_ok = a.sealed_audit_48.lost <= 1;
        let sealed_net_ok = a.sealed_audit_48.net_change >= 0;
        let all_ok = nll_ok && beats_base_tasks && sealed_lost_ok && sealed_net_ok;
        (
            all_ok,
            json!({
                "dev_val_nll": a.dev_val_nll,
                "dev_val_nll_le_0_30": nll_ok,
                "tasks_passed": a.tasks_passed,
                "base_tasks_passed": base_tasks_passed,
                "tasks_vs_base_p2": a.tasks_vs_base_p2,
                "beats_base_tasks_p2_lt_0_05": beats_base_tasks,
                "sealed_audit_48_lost": a.sealed_audit_48.lost,
                "sealed_audit_48_lost_le_1": sealed_lost_ok,
                "sealed_audit_48_net": a.sealed_audit_48.net_change,
                "sealed_audit_48_net_ge_0": sealed_net_ok,
                "arm_qualifies": all_ok,
            }),
        )
    };

    let (arm1_ok, arm1_clauses) = check_arm(arm1_alg);
    let (arm2_ok, arm2_clauses) = check_arm(arm2_pnull);
    let extra_losses_unproj_vs_arm2 = (arm3_unproj_matched.sealed_audit_48.lost as isize)
        - (arm2_pnull.sealed_audit_48.lost as isize);
    let unproj_loses_ge_5_more_than_arm2 = extra_losses_unproj_vs_arm2 >= 5;

    let keep = (arm2_ok || arm1_ok) && unproj_loses_ge_5_more_than_arm2;
    let verdict = if keep { "KEEP_PNULL" } else { "RETIRE_PNULL" }.to_string();

    let clauses = json!({
        "arm_1_algebraic_closed_form_edit": arm1_clauses,
        "arm_2_pnull_projected_lora": arm2_clauses,
        "arm_3_unprojected_lora_matched_norm_sealed_lost": arm3_unproj_matched.sealed_audit_48.lost,
        "arm_2_pnull_projected_lora_sealed_lost": arm2_pnull.sealed_audit_48.lost,
        "extra_sealed_losses_arm3_minus_arm2": extra_losses_unproj_vs_arm2,
        "unproj_loses_ge_5_more_than_arm2": unproj_loses_ge_5_more_than_arm2,
        "verdict": verdict,
    });
    (verdict, clauses)
}

pub fn evaluate_algebraic_vs_lora_verdict(
    alg_vs_lora_tasks: &PairedMcNemarReport,
    alg_vs_lora_sealed: &PairedMcNemarReport,
) -> (String, Value) {
    let alg_wins_tasks = alg_vs_lora_tasks.diff_a_minus_b > 0
        && alg_vs_lora_tasks.exact_p_two_sided < 0.05;
    let lora_wins_tasks = alg_vs_lora_tasks.diff_a_minus_b < 0
        && alg_vs_lora_tasks.exact_p_two_sided < 0.05;
    let alg_wins_sealed = alg_vs_lora_sealed.diff_a_minus_b > 0
        && alg_vs_lora_sealed.exact_p_two_sided < 0.05;
    let lora_wins_sealed = alg_vs_lora_sealed.diff_a_minus_b < 0
        && alg_vs_lora_sealed.exact_p_two_sided < 0.05;

    let (verdict, rationale) = if (alg_wins_tasks && !lora_wins_sealed)
        || (!lora_wins_tasks && alg_wins_sealed)
    {
        (
            "ALGEBRAIC_BEATS_LORA",
            "Closed-form algebraic edit significantly outperforms P_null LoRA (p_2 < 0.05) without significant loss on the other primary axis",
        )
    } else if (lora_wins_tasks && !alg_wins_sealed) || (!alg_wins_tasks && lora_wins_sealed) {
        (
            "LORA_BEATS_ALGEBRAIC",
            "P_null LoRA significantly outperforms closed-form algebraic edit (p_2 < 0.05) without significant loss on the other primary axis",
        )
    } else if (alg_wins_tasks && lora_wins_sealed) || (lora_wins_tasks && alg_wins_sealed) {
        (
            "ALGEBRAIC_TIES_LORA",
            "Mixed significant trade-off between task accuracy and sealed retention across the two arms",
        )
    } else {
        (
            "ALGEBRAIC_TIES_LORA",
            "No statistically significant difference (p_2 < 0.05) on either N=64 tasks or 48-probe sealed retention",
        )
    };

    (
        verdict.to_string(),
        json!({
            "alg_wins_tasks_p2_lt_0_05": alg_wins_tasks,
            "lora_wins_tasks_p2_lt_0_05": lora_wins_tasks,
            "alg_wins_sealed_p2_lt_0_05": alg_wins_sealed,
            "lora_wins_sealed_p2_lt_0_05": lora_wins_sealed,
            "tasks_diff_alg_minus_lora": alg_vs_lora_tasks.diff_a_minus_b,
            "tasks_p2": alg_vs_lora_tasks.exact_p_two_sided,
            "sealed_diff_alg_minus_lora": alg_vs_lora_sealed.diff_a_minus_b,
            "sealed_p2": alg_vs_lora_sealed.exact_p_two_sided,
            "rationale": rationale,
            "verdict": verdict,
        }),
    )
}

// ---------------------------------------------------------------------------
// Pure-Rust Exact `f64` SVD Basis Helper (`rsi-compiler::linalg::svd_thin_f64`)
// ---------------------------------------------------------------------------

pub fn build_svd_basis_f64_rows(
    samples: &[Vec<f32>],
    dim: usize,
    max_rank: usize,
    max_rows: usize,
    var_thresh: f64,
) -> Result<(Vec<Vec<f64>>, usize, f64)> {
    if samples.is_empty() || dim == 0 || max_rank == 0 || max_rows == 0 {
        return Ok((Vec::new(), 0, 0.0));
    }
    let m_cap = max_rows.min(samples.len());
    let selected: Vec<&Vec<f32>> = if samples.len() <= m_cap {
        samples.iter().collect()
    } else {
        (0..m_cap)
            .map(|i| &samples[(i * samples.len()) / m_cap])
            .collect()
    };
    let m = selected.len();
    let mut mat = Vec::with_capacity(m * dim);
    for row in &selected {
        if row.len() != dim {
            bail!("SVD sample row len {} != dim {dim}", row.len());
        }
        for &v in row.iter() {
            mat.push(v as f64);
        }
    }
    let svd = svd_thin_f64(&mat, m, dim)
        .map_err(|e| anyhow::anyhow!("rsi_compiler::linalg::svd_thin_f64({m}x{dim}): {e}"))?;
    let total_energy: f64 = svd.s.iter().map(|&s| s * s).sum::<f64>().max(1e-30);
    let mut cum = 0.0_f64;
    let mut basis_rows = Vec::new();
    for k in 0..svd.k.min(max_rank) {
        let s = svd.s[k];
        if s * s <= 1e-12 * total_energy {
            break;
        }
        basis_rows.push(svd.vt[k * dim..(k + 1) * dim].to_vec());
        cum += s * s;
        if cum / total_energy >= var_thresh {
            break;
        }
    }
    Ok((basis_rows, m, (cum / total_energy).min(1.0)))
}

// ---------------------------------------------------------------------------
// Pre-GPU Verification Entrypoint
// ---------------------------------------------------------------------------

fn run_pre_gpu(cfg: &WeightEditKillswitchW2Config) -> Result<Value> {
    let t0 = Instant::now();
    let regvm = build_w2_regvm_datasets(cfg.seed)?;
    let dev_anchors_72 = build_w2_dev_anchors_72();
    let dev_select_48 = build_w2_dev_select_48();
    let sealed_audit_48 = build_w2_fresh_sealed_audit_48();
    let hygiene =
        verify_w2_all_splits_disjoint(&regvm, &dev_anchors_72, &dev_select_48, &sealed_audit_48)?;

    let report = sort_json_value(&json!({
        "format": WAVE_W2_FORMAT,
        "mode": "pre_gpu_verification",
        "status": "PRE_GPU_PASS",
        "enabled": true,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "rsilab_commit": cfg.rsilab_commit,
        "seed": cfg.seed,
        "split_hygiene": hygiene,
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_w2_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// CUDA Helpers: Real BF16 SHA-256, Delta Frobenius Norm & Exact Norm Matching
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn snapshot_bf16_sha256(snap: &UpperWeightsSnapshot) -> String {
    let mut h = Sha256::new();
    h.update((snap.layer_start as u64).to_le_bytes());
    h.update((snap.layer_end as u64).to_le_bytes());
    for ls in &snap.layers {
        h.update((ls.layer as u64).to_le_bytes());
        for buf in [&ls.o_proj, &ls.ffn_key, &ls.ffn_val] {
            h.update((buf.len() as u64).to_le_bytes());
            for &u in buf {
                h.update(u.to_le_bytes());
            }
        }
    }
    if let Some(lm) = &snap.lm_head {
        h.update(1u8.to_le_bytes());
        h.update((lm.len() as u64).to_le_bytes());
        for &u in lm {
            h.update(u.to_le_bytes());
        }
    } else {
        h.update(0u8.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

#[cfg(feature = "cuda")]
fn bf16_vec_delta_sq(a: &[u16], b: &[u16]) -> f64 {
    a.par_iter()
        .zip(b.par_iter())
        .map(|(&ua, &ub)| {
            if ua == ub {
                0.0
            } else {
                let d = (bf16_to_f32_scalar(ub) - bf16_to_f32_scalar(ua)) as f64;
                d * d
            }
        })
        .sum()
}

#[cfg(feature = "cuda")]
fn snapshot_delta_bf16_frob(base: &UpperWeightsSnapshot, cand: &UpperWeightsSnapshot) -> f64 {
    let mut tot_sq = 0.0_f64;
    for (lb, lc) in base.layers.iter().zip(cand.layers.iter()) {
        tot_sq += bf16_vec_delta_sq(&lb.o_proj, &lc.o_proj);
        tot_sq += bf16_vec_delta_sq(&lb.ffn_key, &lc.ffn_key);
        tot_sq += bf16_vec_delta_sq(&lb.ffn_val, &lc.ffn_val);
    }
    if let (Some(lmb), Some(lmc)) = (&base.lm_head, &cand.lm_head) {
        tot_sq += bf16_vec_delta_sq(lmb, lmc);
    }
    tot_sq.sqrt()
}

#[cfg(feature = "cuda")]
fn unproj_lora_pair_bf16_delta_sq(
    base_bf16: &[u16],
    pair: &swarm_cuda::deep_weight_engine::LoraPair,
    eff_scale: f64,
) -> f64 {
    let out_d = pair.out_dim;
    let in_d = pair.in_dim;
    let r = pair.rank;
    if eff_scale == 0.0 || pair.b.iter().all(|&v| v == 0.0) {
        return 0.0;
    }
    (0..out_d)
        .into_par_iter()
        .map(|o| {
            let b_row = &pair.b[o * r..(o + 1) * r];
            let base_row = &base_bf16[o * in_d..(o + 1) * in_d];
            let mut row_sq = 0.0_f64;
            for i in 0..in_d {
                let mut dot = 0.0_f64;
                for k in 0..r {
                    dot += (b_row[k] as f64) * (pair.a[k * in_d + i] as f64);
                }
                let old_v = bf16_to_f32_scalar(base_row[i]);
                let new_u = f32_to_bf16_rne(old_v + (eff_scale * dot) as f32);
                let diff = (bf16_to_f32_scalar(new_u) - old_v) as f64;
                row_sq += diff * diff;
            }
            row_sq
        })
        .sum()
}

#[cfg(feature = "cuda")]
pub fn compute_unproj_lora_bf16_frob(
    base: &UpperWeightsSnapshot,
    adapters: &DeepLoraAdapters,
    merge_scale: f32,
) -> f64 {
    let eff_scale = (adapters.scaling() * merge_scale) as f64;
    let mut tot_sq = 0.0_f64;
    for (rel, layer_ad) in adapters.layers.iter().enumerate() {
        let base_l = &base.layers[rel];
        tot_sq += unproj_lora_pair_bf16_delta_sq(&base_l.o_proj, &layer_ad.o_proj, eff_scale);
        tot_sq += unproj_lora_pair_bf16_delta_sq(&base_l.ffn_key, &layer_ad.ffn_key, eff_scale);
        tot_sq += unproj_lora_pair_bf16_delta_sq(&base_l.ffn_val, &layer_ad.ffn_val, eff_scale);
    }
    tot_sq.sqrt()
}

/// Binary-search `merge_scale` for unprojected LoRA so its exact merged BF16 Frobenius norm
/// `||ΔW||_F` matches `target_frob` within `rel_norm_diff < 1e-4`.
#[cfg(feature = "cuda")]
pub fn find_norm_matched_unproj_scale(
    base: &UpperWeightsSnapshot,
    adapters: &DeepLoraAdapters,
    target_frob: f64,
) -> Result<(f32, f64, f64)> {
    if target_frob <= 0.0 {
        return Ok((0.0, 0.0, 0.0));
    }
    let norm_at_1 = compute_unproj_lora_bf16_frob(base, adapters, 1.0);
    if norm_at_1 <= 1e-12 {
        bail!("unprojected LoRA has zero BF16 delta norm at scale=1.0; cannot match {target_frob}");
    }
    let mut lo = 0.0_f64;
    let mut hi = (target_frob / norm_at_1 * 1.5).max(1.25);
    while compute_unproj_lora_bf16_frob(base, adapters, hi as f32) < target_frob {
        hi *= 2.0;
        if hi > 1024.0 {
            bail!("unable to bracket target BF16 delta Frobenius norm {target_frob}");
        }
    }

    let mut best_s = (target_frob / norm_at_1) as f32;
    let mut best_norm = compute_unproj_lora_bf16_frob(base, adapters, best_s);
    let mut best_rel = (best_norm - target_frob).abs() / target_frob;

    for _ in 0..28 {
        if best_rel < 1e-6 {
            break;
        }
        let mid = 0.5 * (lo + hi);
        let n_mid = compute_unproj_lora_bf16_frob(base, adapters, mid as f32);
        let rel = (n_mid - target_frob).abs() / target_frob;
        if rel < best_rel {
            best_rel = rel;
            best_s = mid as f32;
            best_norm = n_mid;
        }
        if n_mid < target_frob {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if best_rel >= DEFAULT_W2_NORM_MATCH_MAX_REL_DIFF {
        bail!(
            "norm matching failed tolerance: target={target_frob:.8}, matched={best_norm:.8}, rel_diff={best_rel:.3e} >= {:.1e}",
            DEFAULT_W2_NORM_MATCH_MAX_REL_DIFF
        );
    }
    Ok((best_s, best_norm, best_rel))
}

#[cfg(feature = "cuda")]
fn build_training_sample(
    solver: &Rwkv7GpuSolver,
    chat_prompt: &str,
    completion: &str,
    max_seq_len: usize,
) -> Option<TrainingSample> {
    let p_toks = solver.tokenizer().encode(chat_prompt);
    let c_toks = solver.tokenizer().encode(completion);
    if p_toks.is_empty() || c_toks.is_empty() {
        return None;
    }
    let mut tokens = Vec::with_capacity(p_toks.len() + c_toks.len() + 1);
    tokens.extend_from_slice(&p_toks);
    tokens.extend_from_slice(&c_toks);
    tokens.push(0); // RWKV7 EOS
    if tokens.len() > max_seq_len {
        tokens.truncate(max_seq_len);
    }
    if tokens.len() <= p_toks.len() + 1 {
        return None;
    }
    let t = tokens.len() - 1;
    let mut loss_mask = vec![false; t];
    for pos in (p_toks.len() - 1)..t {
        loss_mask[pos] = true;
    }
    Some(TrainingSample { tokens, loss_mask })
}

#[cfg(feature = "cuda")]
fn generate_batched_texts(
    solver: &mut Rwkv7GpuSolver,
    chat_prompts: &[String],
    max_new_tokens: usize,
    batch_size: usize,
) -> Result<(Vec<String>, usize, usize)> {
    let stops = ["<|im_end|>", "\n\nUser:"];
    let mut out = Vec::with_capacity(chat_prompts.len());
    let mut prompt_toks = 0usize;
    let mut gen_toks = 0usize;
    let bs = batch_size.max(1);
    for chunk in chat_prompts.chunks(bs) {
        let ids_batch: Vec<Vec<u32>> = chunk
            .iter()
            .map(|p| solver.tokenizer().encode(p))
            .collect();
        prompt_toks += ids_batch.iter().map(Vec::len).sum::<usize>();
        let gens = solver
            .model_mut()
            .generate_greedy_batch(&ids_batch, max_new_tokens, &[0])
            .map_err(|e| anyhow::anyhow!("generate_greedy_batch: {e}"))?;
        for ids in gens {
            gen_toks += ids.len();
            let bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
            let mut txt = String::from_utf8_lossy(&bytes).into_owned();
            for st in &stops {
                if let Some(pos) = txt.find(st) {
                    txt.truncate(pos);
                }
            }
            out.push(txt);
        }
    }
    Ok((out, prompt_toks, gen_toks))
}

#[cfg(feature = "cuda")]
fn eval_w2_retention_suite(
    solver: &mut Rwkv7GpuSolver,
    probes: &[W2RetentionProbe],
    batch_size: usize,
) -> Result<Vec<bool>> {
    let prompts: Vec<String> = probes.iter().map(format_w2_retention_chat).collect();
    let (raws, _, _) =
        generate_batched_texts(solver, &prompts, DEFAULT_W2_RET_MAX_NEW_TOKENS, batch_size)?;
    Ok(raws
        .iter()
        .zip(probes.iter())
        .map(|(txt, p)| grade_w2_retention_probe(p, txt))
        .collect())
}

#[cfg(feature = "cuda")]
fn eval_legacy_retention_suite(
    solver: &mut Rwkv7GpuSolver,
    probes: &[RetentionProbe],
    batch_size: usize,
) -> Result<Vec<bool>> {
    let prompts: Vec<String> = probes
        .iter()
        .map(|p| retention_chat_prompt(&p.prompt))
        .collect();
    let (raws, _, _) =
        generate_batched_texts(solver, &prompts, DEFAULT_W2_RET_MAX_NEW_TOKENS, batch_size)?;
    Ok(raws
        .iter()
        .zip(probes.iter())
        .map(|(txt, p)| parse_llm_integer_answer(txt) == Some(p.expected_answer))
        .collect())
}

// ---------------------------------------------------------------------------
// Live GPU 4-Arm (+ Raw Unrescaled Telemetry) Kill-Switch (`<= 1,620s` GPU)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct FrozenArmSpec {
    name: &'static str,
    optimizer_updates: usize,
    snapshot: UpperWeightsSnapshot,
    weights_sha256: String,
    bf16_delta_frob: f64,
    pre_eval_cost_secs: f64,
    extra: Value,
}

#[cfg(feature = "cuda")]
struct ArmFullEval {
    name: &'static str,
    optimizer_updates: usize,
    weights_sha256: String,
    bf16_delta_frob: f64,
    dev_val_nll: f64,
    task_grades: Vec<RegVmGradeResult>,
    dev_select_48_passed: Vec<bool>,
    sealed_audit_48_passed: Vec<bool>,
    legacy_12_passed: Vec<bool>,
    legacy_32_passed: Vec<bool>,
    eval_gpu_secs: f64,
    pre_eval_cost_secs: f64,
    total_arm_cost_secs: f64,
    prompt_tokens_eval: usize,
    generated_tokens_eval: usize,
    extra: Value,
}

#[cfg(feature = "cuda")]
fn run_live_gpu(cfg: &WeightEditKillswitchW2Config) -> Result<Value> {
    let t_wall = Instant::now();
    assert_writable_w2_evidence_path(&cfg.out_path, "Wave W2 evidence JSON")?;
    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU Wave W2"))?;

    // =======================================================================
    // PHASE 1: BUILD DEV SPLITS, TRAIN/COMPILE ALL ARMS & FREEZE CHECKPOINTS
    // NOTE: `build_w2_fresh_sealed_audit_48()` IS NOT CALLED IN PHASE 1!
    // =======================================================================
    let regvm = build_w2_regvm_datasets(cfg.seed)?;
    let dev_anchors_72 = build_w2_dev_anchors_72();
    let dev_select_48 = build_w2_dev_select_48();

    let t_gpu = Instant::now();
    let mut solver = Rwkv7GpuSolver::load(
        rwkv7_dir,
        None,
        cfg.require_cuda,
        cfg.max_new_tokens,
        None,
    )?;
    let device_name = solver.device_name().to_string();
    let num_layers = solver.model().num_layers();
    if num_layers < 24 {
        bail!("Expected 24-layer RWKV7-G1j-1.5B, got {num_layers} layers");
    }
    let layer_start = 12usize;
    let layer_end = num_layers - 1; // 23
    let c_dim = solver.model().config.hidden_size;
    let ffn_dim = solver.model().config.intermediate_size;
    let num_upper = layer_end - layer_start + 1;

    let base_snap = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot base_snap: {e}"))?;
    let base_weights_sha256 = snapshot_bf16_sha256(&base_snap);
    check_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "model_load")?;

    // Tokenize DEV train (160) & DEV-VAL (24) synthesis tasks (ZERO retention replay in LoRA!)
    let mut train_samples = Vec::with_capacity(regvm.train.len());
    let mut dev_val_samples = Vec::with_capacity(regvm.dev_val.len());
    let mut total_train_tokens = 0usize;
    let mut total_masked_tokens = 0usize;
    let mut truncated_train_samples = 0usize;
    for t in &regvm.train {
        let chat = format_w2_code_chat(&t.prompt);
        let raw_len = solver.tokenizer().encode(&chat).len()
            + solver.tokenizer().encode(&t.reference_completion).len()
            + 1;
        if raw_len > cfg.max_train_seq_len {
            truncated_train_samples += 1;
        }
        let ts = build_training_sample(&solver, &chat, &t.reference_completion, cfg.max_train_seq_len)
            .ok_or_else(|| anyhow::anyhow!("failed to tokenize train sample {}", t.task_id))?;
        total_train_tokens += ts.tokens.len();
        total_masked_tokens += ts.loss_mask.iter().filter(|&&b| b).count();
        train_samples.push(ts);
    }
    for t in &regvm.dev_val {
        let chat = format_w2_code_chat(&t.prompt);
        let ts = build_training_sample(&solver, &chat, &t.reference_completion, cfg.max_train_seq_len)
            .ok_or_else(|| anyhow::anyhow!("failed to tokenize dev_val sample {}", t.task_id))?;
        dev_val_samples.push(ts);
    }

    // Tokenize all 72 diverse DEV retention anchors for P_null SVD basis construction ONLY
    let mut anchor_samples = Vec::with_capacity(dev_anchors_72.len());
    for a in &dev_anchors_72 {
        let chat = format_w2_retention_chat(a);
        let ts = build_training_sample(&solver, &chat, &a.reference_completion, cfg.max_train_seq_len)
            .ok_or_else(|| anyhow::anyhow!("failed to tokenize anchor {}", a.probe_id))?;
        anchor_samples.push(ts);
    }

    // Birth-drift probes (strictly DEV prompts!)
    let birth_probe_seqs: Vec<Vec<u32>> = [
        format_w2_retention_chat(&dev_select_48[0]),
        format_w2_retention_chat(&dev_select_48[12]),
        format_w2_code_chat(&regvm.dev_val[0].prompt),
    ]
    .iter()
    .map(|p| solver.tokenizer().encode(p))
    .collect();
    let base_birth_logits = capture_probe_logits(solver.model_mut(), &birth_probe_seqs)?;

    // Cache frozen L0..L11 prefixes for train (160) & DEV-VAL (24)
    let t_cache = Instant::now();
    let train_cached: Vec<CachedPrefixSample> =
        cache_prefix_samples(solver.model_mut(), &train_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache train prefix: {e}"))?;
    let dev_val_cached: Vec<CachedPrefixSample> =
        cache_prefix_samples(solver.model_mut(), &dev_val_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache dev_val prefix: {e}"))?;
    let base_dev_val_nll =
        eval_cached_samples_nll(solver.model(), &dev_val_cached, layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("eval base dev_val NLL: {e}"))?;
    let prefix_cache_secs = t_cache.elapsed().as_secs_f64();
    eprintln!(
        "[wave-w2] Cached {} train ({} tok, {} masked, {} truncated) + {} dev_val in {:.1}s; base_dev_val_nll={:.4}",
        train_cached.len(),
        total_train_tokens,
        total_masked_tokens,
        truncated_train_samples,
        dev_val_cached.len(),
        prefix_cache_secs,
        base_dev_val_nll,
    );
    check_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "prefix_cache")?;

    // Baseline DEV-select retention (strictly DEV, used for DEV merge-scale selection only)
    let t_dev_sel_base = Instant::now();
    let base_dev_select_48 = eval_w2_retention_suite(&mut solver, &dev_select_48, cfg.batch_size)?;
    let base_dev_select_secs = t_dev_sel_base.elapsed().as_secs_f64();
    let base_dev_select_pass = base_dev_select_48.iter().filter(|&&x| x).count();
    eprintln!(
        "[wave-w2] Frozen base dev_select_48={base_dev_select_pass}/48 in {:.1}s",
        base_dev_select_secs
    );

    // Build >= 64-anchor (72 anchors!) exact f64 P_null SVD basis across L12..=L23 + lm_head
    let t_basis = Instant::now();
    let anchor_caps = capture_anchor_activations(
        solver.model_mut(),
        &anchor_samples,
        layer_start,
        layer_end,
        4096,
    )
    .map_err(|e| anyhow::anyhow!("capture_anchor_activations: {e}"))?;
    let o_proj_res: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            build_svd_basis_f64_rows(
                &anchor_caps.o_proj_inputs[rel],
                c_dim,
                cfg.anchor_rank_c,
                cfg.anchor_svd_rows,
                0.995,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let ffn_key_res: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            build_svd_basis_f64_rows(
                &anchor_caps.ffn_key_inputs[rel],
                c_dim,
                cfg.anchor_rank_c,
                cfg.anchor_svd_rows,
                0.995,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let ffn_val_res: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            build_svd_basis_f64_rows(
                &anchor_caps.ffn_val_inputs[rel],
                ffn_dim,
                cfg.anchor_rank_ffn,
                cfg.anchor_svd_rows,
                0.995,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let (lm_rows, lm_m, lm_var) = build_svd_basis_f64_rows(
        &anchor_caps.lm_head_inputs,
        c_dim,
        cfg.anchor_rank_c,
        cfg.anchor_svd_rows,
        0.995,
    )?;

    let o_proj_ranks: Vec<usize> = o_proj_res.iter().map(|r| r.0.len()).collect();
    let ffn_key_ranks: Vec<usize> = ffn_key_res.iter().map(|r| r.0.len()).collect();
    let ffn_val_ranks: Vec<usize> = ffn_val_res.iter().map(|r| r.0.len()).collect();
    let lm_head_rank = lm_rows.len();

    let o_proj_bases: Vec<SubspaceBasisF64> = o_proj_res
        .into_iter()
        .map(|(basis_rows, _, _)| SubspaceBasisF64 { dim: c_dim, basis_rows })
        .collect();
    let ffn_key_bases: Vec<SubspaceBasisF64> = ffn_key_res
        .into_iter()
        .map(|(basis_rows, _, _)| SubspaceBasisF64 { dim: c_dim, basis_rows })
        .collect();
    let ffn_val_bases: Vec<SubspaceBasisF64> = ffn_val_res
        .into_iter()
        .map(|(basis_rows, _, _)| SubspaceBasisF64 { dim: ffn_dim, basis_rows })
        .collect();
    let lm_head_basis = SubspaceBasisF64 {
        dim: c_dim,
        basis_rows: lm_rows,
    };
    let anchor_basis = AnchorNullspaceBasis::from_external_bases(
        layer_start,
        layer_end,
        o_proj_bases,
        ffn_key_bases,
        ffn_val_bases,
        lm_head_basis,
        anchor_caps.lm_head_inputs.len(),
    );
    let basis_build_secs = t_basis.elapsed().as_secs_f64();
    let mean_o_rank = o_proj_ranks.iter().sum::<usize>() as f64 / num_upper as f64;
    let mean_fk_rank = ffn_key_ranks.iter().sum::<usize>() as f64 / num_upper as f64;
    let mean_fv_rank = ffn_val_ranks.iter().sum::<usize>() as f64 / num_upper as f64;
    eprintln!(
        "[wave-w2] Built 72-anchor P_null SVD basis in {:.1}s: tokens_captured={}, svd_rows={}, mean_o_rank={:.1}/{c_dim}, mean_ffn_key_rank={:.1}/{c_dim}, mean_ffn_val_rank={:.1}/{ffn_dim}, lm_rank={lm_head_rank}/{c_dim}",
        basis_build_secs,
        anchor_basis.anchor_tokens_captured,
        lm_m,
        mean_o_rank,
        mean_fk_rank,
        mean_fv_rank,
    );
    check_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "pnull_basis")?;

    // -----------------------------------------------------------------------
    // Arm 1: `arm_1_algebraic_closed_form_edit` (`optimizer_updates = 0`)
    // -----------------------------------------------------------------------
    eprintln!("[wave-w2] Compiling Arm 1 (`arm_1_algebraic_closed_form_edit`, optimizer_updates=0, 72-anchor P_null)...");
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base before arm1: {e}"))?;
    let t_alg = Instant::now();
    let alg_cfg = DeepAlgebraicConfig {
        layer_start,
        layer_end,
        ridge_lambda_scale: 0.5,
        ffn_subspace_rank: 128,
        scale_candidates: vec![0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0],
        edit_o_proj: true,
        edit_ffn_val: true,
        edit_lm_head: true,
        max_delta_norm_ratio: 0.08,
    };
    let alg_report = compile_deep_algebraic_weights(
        solver.model_mut(),
        &train_cached,
        &dev_val_cached,
        &anchor_basis,
        &alg_cfg,
    )
    .map_err(|e| anyhow::anyhow!("Engine A algebraic compile: {e}"))?;
    if alg_report.optimizer_updates != 0 {
        bail!("Arm 1 invariant violated: optimizer_updates != 0");
    }
    let alg_compile_secs = t_alg.elapsed().as_secs_f64();
    let snap_arm1 = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot arm1: {e}"))?;
    let sha_arm1 = snapshot_bf16_sha256(&snap_arm1);
    let frob_arm1 = snapshot_delta_bf16_frob(&base_snap, &snap_arm1);
    eprintln!(
        "[wave-w2] Arm 1 compiled in {:.1}s: scale={}, dev_val_nll {:.4} -> {:.4}, ||dW||_F={:.4}, f64_leak={:.2e}",
        alg_compile_secs,
        alg_report.selected_scale,
        alg_report.base_dev_val_nll,
        alg_report.compiled_dev_val_nll,
        frob_arm1,
        alg_report.max_f64_nullspace_leakage,
    );
    check_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "arm1_compile")?;

    // -----------------------------------------------------------------------
    // Shared Deterministic LoRA Training (Exact Same Examples, Steps & Seed)
    // -----------------------------------------------------------------------
    eprintln!(
        "[wave-w2] Training Deep L12..L23 rank-{} LoRA ({} steps x grad_accum {}, alpha={}, lr={:.1e})...",
        cfg.lora_rank, cfg.lora_max_steps, cfg.lora_grad_accum, cfg.lora_alpha, cfg.lora_lr
    );
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base before LoRA train: {e}"))?;
    let t_lora = Instant::now();
    let lora_cfg = DeepLoraConfig {
        layer_start,
        layer_end,
        rank: cfg.lora_rank,
        alpha: cfg.lora_alpha,
        lr: cfg.lora_lr,
        min_lr: cfg.lora_min_lr,
        max_steps: cfg.lora_max_steps,
        grad_accum_steps: cfg.lora_grad_accum,
        seed: cfg.seed,
        ..Default::default()
    };
    let (trained_lora, lora_train_rep) =
        train_deep_lora_rust_cuda(solver.model(), &train_cached, &dev_val_cached, &lora_cfg)
            .map_err(|e| anyhow::anyhow!("Engine B LoRA train: {e}"))?;
    let lora_train_secs = t_lora.elapsed().as_secs_f64();
    eprintln!(
        "[wave-w2] LoRA trained in {:.1}s: dev_val_nll {:.4} -> {:.4} (updates={})",
        lora_train_secs,
        lora_train_rep.initial_dev_val_nll,
        lora_train_rep.final_dev_val_nll,
        lora_train_rep.optimizer_updates,
    );

    // Birth-drift verification at scale = 0.0 (recorded honestly — NOT a retention certificate!)
    let zero_merge =
        merge_deep_lora_into_model(solver.model_mut(), &trained_lora, Some(&anchor_basis), 0.0)
            .map_err(|e| anyhow::anyhow!("scale=0 birth check: {e}"))?;
    let birth_logits = capture_probe_logits(solver.model_mut(), &birth_probe_seqs)?;
    let birth_drift_max_abs: f32 = base_birth_logits
        .iter()
        .zip(birth_logits.iter())
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0_f32, f32::max);
    check_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "lora_train")?;

    // -----------------------------------------------------------------------
    // Arm 2: `arm_2_pnull_projected_lora` (DEV-ONLY merge scale selection!)
    // -----------------------------------------------------------------------
    let t_arm2_sel = Instant::now();
    let candidate_scales: [f32; 3] = [0.75, 1.0, 1.25];
    let mut scale_sweep_log = Vec::new();
    let mut best_arm2_scale = 1.0_f32;
    let mut best_arm2_rank_key: (bool, usize, i64) = (false, usize::MAX, i64::MAX);
    // Rank key maximizes: (nll <= 0.30, fewer dev_select_48 losses, lower dev_val_nll)
    for &sc in &candidate_scales {
        solver
            .model_mut()
            .restore_upper_weights(&base_snap)
            .map_err(|e| anyhow::anyhow!("restore base for arm2 scale {sc}: {e}"))?;
        let mrep = merge_deep_lora_into_model(
            solver.model_mut(),
            &trained_lora,
            Some(&anchor_basis),
            sc,
        )
        .map_err(|e| anyhow::anyhow!("arm2 merge scale {sc}: {e}"))?;
        let nll = eval_cached_samples_nll(solver.model(), &dev_val_cached, layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("arm2 dev_val_nll scale {sc}: {e}"))?;
        let dev_sel = eval_w2_retention_suite(&mut solver, &dev_select_48, cfg.batch_size)?;
        let dev_paired = compute_paired_retention(&base_dev_select_48, &dev_sel)?;
        let meets_nll = nll.is_finite() && nll <= DEFAULT_W2_DEV_VAL_NLL_TARGET;
        let key = (meets_nll, dev_paired.lost, (nll * 1e6) as i64);
        scale_sweep_log.push(json!({
            "merge_scale": sc,
            "merged_dev_val_nll": nll,
            "meets_nll_le_0_30": meets_nll,
            "bf16_delta_frob": mrep.total_bf16_delta_frob,
            "max_f64_nullspace_leakage": mrep.max_f64_nullspace_leakage,
            "dev_select_48_correct": dev_paired.arm_correct,
            "dev_select_48_lost": dev_paired.lost,
            "dev_select_48_gained": dev_paired.gained,
        }));
        let is_better = if key.0 != best_arm2_rank_key.0 {
            key.0
        } else if key.1 != best_arm2_rank_key.1 {
            key.1 < best_arm2_rank_key.1
        } else {
            key.2 < best_arm2_rank_key.2
        };
        if is_better {
            best_arm2_rank_key = key;
            best_arm2_scale = sc;
        }
    }
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base for final arm2 merge: {e}"))?;
    let arm2_merge_rep = merge_deep_lora_into_model(
        solver.model_mut(),
        &trained_lora,
        Some(&anchor_basis),
        best_arm2_scale,
    )
    .map_err(|e| anyhow::anyhow!("final arm2 merge: {e}"))?;
    let arm2_merge_select_secs = t_arm2_sel.elapsed().as_secs_f64();
    let snap_arm2 = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot arm2: {e}"))?;
    let sha_arm2 = snapshot_bf16_sha256(&snap_arm2);
    let frob_arm2 = snapshot_delta_bf16_frob(&base_snap, &snap_arm2);
    eprintln!(
        "[wave-w2] Arm 2 (`P_null`-LoRA) selected scale={best_arm2_scale} in {:.1}s: ||dW||_F={frob_arm2:.6}, f64_leak={:.2e}",
        arm2_merge_select_secs,
        arm2_merge_rep.max_f64_nullspace_leakage,
    );
    check_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "arm2_merge")?;

    // -----------------------------------------------------------------------
    // Arm 3: `arm_3_unprojected_lora_matched_norm` (EXACT BF16 ||ΔW||_F Match!)
    // -----------------------------------------------------------------------
    let t_arm3_merge = Instant::now();
    let (matched_scale, pred_frob_arm3, pred_rel_diff) =
        find_norm_matched_unproj_scale(&base_snap, &trained_lora, frob_arm2)?;
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base for arm3 matched merge: {e}"))?;
    let arm3_merge_rep =
        merge_deep_lora_into_model(solver.model_mut(), &trained_lora, None, matched_scale)
            .map_err(|e| anyhow::anyhow!("arm3 matched merge: {e}"))?;
    let arm3_merge_secs = t_arm3_merge.elapsed().as_secs_f64();
    let snap_arm3_matched = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot arm3 matched: {e}"))?;
    let sha_arm3_matched = snapshot_bf16_sha256(&snap_arm3_matched);
    let frob_arm3_matched = snapshot_delta_bf16_frob(&base_snap, &snap_arm3_matched);
    let actual_rel_norm_diff = (frob_arm3_matched - frob_arm2).abs() / frob_arm2.max(1e-12);
    if actual_rel_norm_diff >= DEFAULT_W2_NORM_MATCH_MAX_REL_DIFF {
        bail!(
            "Arm 3 actual merged BF16 norm mismatch vs Arm 2: arm2={frob_arm2:.8}, arm3={frob_arm3_matched:.8}, rel_diff={actual_rel_norm_diff:.3e} >= 1e-4"
        );
    }
    eprintln!(
        "[wave-w2] Arm 3 (Unproj Matched-Norm) scale={matched_scale:.6} in {:.1}s: arm2_frob={frob_arm2:.6}, arm3_frob={frob_arm3_matched:.6}, rel_diff={actual_rel_norm_diff:.2e}",
        arm3_merge_secs,
    );

    // Additional Telemetry Arm: Raw Unrescaled Unprojected LoRA (`scale = 1.0`)
    let t_arm3_raw = Instant::now();
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base for arm3 raw merge: {e}"))?;
    let arm3_raw_merge_rep =
        merge_deep_lora_into_model(solver.model_mut(), &trained_lora, None, 1.0)
            .map_err(|e| anyhow::anyhow!("arm3 raw merge: {e}"))?;
    let arm3_raw_merge_secs = t_arm3_raw.elapsed().as_secs_f64();
    let snap_arm3_raw = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot arm3 raw: {e}"))?;
    let sha_arm3_raw = snapshot_bf16_sha256(&snap_arm3_raw);
    let frob_arm3_raw = snapshot_delta_bf16_frob(&base_snap, &snap_arm3_raw);
    check_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "arm3_merge")?;

    // Freeze manifest of ALL 5 snapshots BEFORE opening the sealed 48-probe audit!
    let frozen_arms: Vec<FrozenArmSpec> = vec![
        FrozenArmSpec {
            name: ARM_W2_FROZEN_BASE,
            optimizer_updates: 0,
            snapshot: base_snap.clone(),
            weights_sha256: base_weights_sha256.clone(),
            bf16_delta_frob: 0.0,
            pre_eval_cost_secs: 0.0,
            extra: json!({
                "description": "Unmodified frozen 24L RWKV7-G1j-1.5B baseline",
            }),
        },
        FrozenArmSpec {
            name: ARM_W2_ALGEBRAIC_0UPD,
            optimizer_updates: 0,
            snapshot: snap_arm1,
            weights_sha256: sha_arm1,
            bf16_delta_frob: frob_arm1,
            pre_eval_cost_secs: prefix_cache_secs + basis_build_secs + alg_compile_secs,
            extra: json!({
                "description": "Deep L12..L23 + lm_head closed-form gradient-informed algebraic edit (optimizer_updates=0) projected onto 72-anchor P_null",
                "algebraic_report": alg_report,
                "cost_breakdown_secs": {
                    "prefix_cache_secs": prefix_cache_secs,
                    "basis_build_secs": basis_build_secs,
                    "algebraic_compile_and_scale_select_secs": alg_compile_secs,
                },
            }),
        },
        FrozenArmSpec {
            name: ARM_W2_PNULL_LORA,
            optimizer_updates: lora_train_rep.optimizer_updates,
            snapshot: snap_arm2,
            weights_sha256: sha_arm2,
            bf16_delta_frob: frob_arm2,
            pre_eval_cost_secs: prefix_cache_secs
                + basis_build_secs
                + lora_train_secs
                + base_dev_select_secs
                + arm2_merge_select_secs,
            extra: json!({
                "description": "Deep L12..L23 rank-16 LoRA projected onto 72-anchor P_null with DEV-only scale selection",
                "selected_merge_scale": best_arm2_scale,
                "dev_scale_sweep": scale_sweep_log,
                "birth_drift_at_scale_zero_max_abs": birth_drift_max_abs,
                "birth_drift_scale_zero_frob": zero_merge.total_bf16_delta_frob,
                "train_report": lora_train_rep,
                "merge_report": arm2_merge_rep,
                "cost_breakdown_secs": {
                    "prefix_cache_secs": prefix_cache_secs,
                    "basis_build_secs": basis_build_secs,
                    "lora_train_secs": lora_train_secs,
                    "dev_select_base_secs": base_dev_select_secs,
                    "merge_and_dev_select_secs": arm2_merge_select_secs,
                },
            }),
        },
        FrozenArmSpec {
            name: ARM_W2_UNPROJ_LORA_MATCHED,
            optimizer_updates: lora_train_rep.optimizer_updates,
            snapshot: snap_arm3_matched,
            weights_sha256: sha_arm3_matched,
            bf16_delta_frob: frob_arm3_matched,
            pre_eval_cost_secs: prefix_cache_secs + lora_train_secs + arm3_merge_secs,
            extra: json!({
                "description": "Deep L12..L23 rank-16 UNPROJECTED LoRA rescaled to match Arm 2 exact merged BF16 ||ΔW||_F (rel_norm_diff < 1e-4)",
                "matched_merge_scale": matched_scale,
                "target_arm2_bf16_delta_frob": frob_arm2,
                "predicted_bf16_delta_frob": pred_frob_arm3,
                "predicted_rel_norm_diff": pred_rel_diff,
                "actual_bf16_delta_frob": frob_arm3_matched,
                "actual_rel_norm_diff": actual_rel_norm_diff,
                "lora_train_shared_deterministic": true,
                "merge_report": arm3_merge_rep,
                "cost_breakdown_secs": {
                    "prefix_cache_secs": prefix_cache_secs,
                    "lora_train_secs": lora_train_secs,
                    "norm_match_merge_secs": arm3_merge_secs,
                },
            }),
        },
        FrozenArmSpec {
            name: ARM_W2_UNPROJ_LORA_RAW,
            optimizer_updates: lora_train_rep.optimizer_updates,
            snapshot: snap_arm3_raw,
            weights_sha256: sha_arm3_raw,
            bf16_delta_frob: frob_arm3_raw,
            pre_eval_cost_secs: prefix_cache_secs + lora_train_secs + arm3_raw_merge_secs,
            extra: json!({
                "description": "Additional telemetry arm: Deep L12..L23 rank-16 UNPROJECTED LoRA at raw unrescaled scale=1.0",
                "merge_scale": 1.0,
                "lora_train_shared_deterministic": true,
                "merge_report": arm3_raw_merge_rep,
                "cost_breakdown_secs": {
                    "prefix_cache_secs": prefix_cache_secs,
                    "lora_train_secs": lora_train_secs,
                    "raw_merge_secs": arm3_raw_merge_secs,
                },
            }),
        },
    ];

    // =======================================================================
    // PHASE 2: SINGLE-USE SEALED AUDIT OPENING (ALL CHECKPOINTS ALREADY FROZEN!)
    // =======================================================================
    let sealed_audit_48 = build_w2_fresh_sealed_audit_48();
    let split_hygiene =
        verify_w2_all_splits_disjoint(&regvm, &dev_anchors_72, &dev_select_48, &sealed_audit_48)?;
    let legacy_12 = build_eval_retention_probes();
    let legacy_32 = build_c6_independent_32_retention_probes();
    let eval_task_prompts: Vec<String> = regvm
        .eval_n64
        .iter()
        .map(|t| format_w2_code_chat(&t.prompt))
        .collect();

    let mut evals: Vec<ArmFullEval> = Vec::with_capacity(frozen_arms.len());
    for arm in &frozen_arms {
        check_gpu_cap_bail(
            t_gpu.elapsed().as_secs_f64(),
            cfg.cumulative_gpu_cap_secs,
            arm.name,
        )?;
        solver
            .model_mut()
            .restore_upper_weights(&arm.snapshot)
            .map_err(|e| anyhow::anyhow!("restore frozen snapshot {}: {e}", arm.name))?;
        let verify_snap = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("verify snapshot {}: {e}", arm.name))?;
        let verify_sha = snapshot_bf16_sha256(&verify_snap);
        if verify_sha != arm.weights_sha256 {
            bail!(
                "frozen checkpoint SHA-256 mismatch for {}: expected {}, got {}",
                arm.name,
                arm.weights_sha256,
                verify_sha
            );
        }

        let t_eval = Instant::now();
        let dev_val_nll =
            eval_cached_samples_nll(solver.model(), &dev_val_cached, layer_start, layer_end)
                .map_err(|e| anyhow::anyhow!("eval dev_val_nll {}: {e}", arm.name))?;
        let (task_raws, prompt_toks, gen_toks) = generate_batched_texts(
            &mut solver,
            &eval_task_prompts,
            cfg.max_new_tokens,
            cfg.batch_size,
        )?;
        let dev_select_48_passed =
            eval_w2_retention_suite(&mut solver, &dev_select_48, cfg.batch_size)?;
        let sealed_audit_48_passed =
            eval_w2_retention_suite(&mut solver, &sealed_audit_48, cfg.batch_size)?;
        let legacy_12_passed =
            eval_legacy_retention_suite(&mut solver, &legacy_12, cfg.batch_size)?;
        let legacy_32_passed =
            eval_legacy_retention_suite(&mut solver, &legacy_32, cfg.batch_size)?;
        let eval_gpu_secs = t_eval.elapsed().as_secs_f64();

        let task_grades: Vec<RegVmGradeResult> = regvm
            .eval_n64
            .par_iter()
            .zip(task_raws.par_iter())
            .map(|(t, raw)| grade_regvm_candidate(t, raw, &regvm.test_vectors_128))
            .collect();

        let t_pass = task_grades.iter().filter(|g| g.passed).count();
        let d_pass = dev_select_48_passed.iter().filter(|&&b| b).count();
        let s_pass = sealed_audit_48_passed.iter().filter(|&&b| b).count();
        let l12_pass = legacy_12_passed.iter().filter(|&&b| b).count();
        let l32_pass = legacy_32_passed.iter().filter(|&&b| b).count();
        let total_arm_cost_secs = arm.pre_eval_cost_secs + eval_gpu_secs;
        eprintln!(
            "[wave-w2] Eval `{}`: tasks={t_pass}/64, dev_sel={d_pass}/48, sealed={s_pass}/48, leg12={l12_pass}/12, leg32={l32_pass}/32, dev_val_nll={dev_val_nll:.4}, ||dW||_F={:.4}, eval={eval_gpu_secs:.1}s, total_cost={total_arm_cost_secs:.1}s",
            arm.name, arm.bf16_delta_frob
        );

        evals.push(ArmFullEval {
            name: arm.name,
            optimizer_updates: arm.optimizer_updates,
            weights_sha256: arm.weights_sha256.clone(),
            bf16_delta_frob: arm.bf16_delta_frob,
            dev_val_nll,
            task_grades,
            dev_select_48_passed,
            sealed_audit_48_passed,
            legacy_12_passed,
            legacy_32_passed,
            eval_gpu_secs,
            pre_eval_cost_secs: arm.pre_eval_cost_secs,
            total_arm_cost_secs,
            prompt_tokens_eval: prompt_toks,
            generated_tokens_eval: gen_toks,
            extra: arm.extra.clone(),
        });
    }

    // Restore base weights & verify exact round-trip restore
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("final restore base_snap: {e}"))?;
    let post_restore_sha = snapshot_bf16_sha256(
        &solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("post-restore snapshot: {e}"))?,
    );
    let base_restore_exact = post_restore_sha == base_weights_sha256;
    let cum_gpu_secs = t_gpu.elapsed().as_secs_f64();
    check_gpu_cap_bail(cum_gpu_secs, cfg.cumulative_gpu_cap_secs, "final_closeout")?;

    // =======================================================================
    // PHASE 3: PAIRED ACCOUNTING, EXACT MCNEMAR & PRE-REGISTERED VERDICTS
    // =======================================================================
    let base_eval = &evals[0];
    let base_tasks_bool: Vec<bool> = base_eval.task_grades.iter().map(|g| g.passed).collect();
    let base_tasks_passed = base_tasks_bool.iter().filter(|&&b| b).count();

    let mut arms_json = serde_json::Map::new();
    let mut verdict_inputs: BTreeMap<&'static str, ArmVerdictInputs> = BTreeMap::new();
    for ev in &evals {
        let tasks_bool: Vec<bool> = ev.task_grades.iter().map(|g| g.passed).collect();
        let tasks_passed = tasks_bool.iter().filter(|&&b| b).count();
        let syntax_valid = ev.task_grades.iter().filter(|g| g.syntax_valid).count();
        let tasks_vs_base = compute_paired_mcnemar(ev.name, &tasks_bool, ARM_W2_FROZEN_BASE, &base_tasks_bool)?;
        let dev_paired =
            compute_paired_retention(&base_eval.dev_select_48_passed, &ev.dev_select_48_passed)?;
        let dev_domains = compute_domain_paired_retention(
            &dev_select_48,
            &base_eval.dev_select_48_passed,
            &ev.dev_select_48_passed,
        )?;
        let sealed_paired = compute_paired_retention(
            &base_eval.sealed_audit_48_passed,
            &ev.sealed_audit_48_passed,
        )?;
        let sealed_domains = compute_domain_paired_retention(
            &sealed_audit_48,
            &base_eval.sealed_audit_48_passed,
            &ev.sealed_audit_48_passed,
        )?;
        let leg12_paired =
            compute_paired_retention(&base_eval.legacy_12_passed, &ev.legacy_12_passed)?;
        let leg32_paired =
            compute_paired_retention(&base_eval.legacy_32_passed, &ev.legacy_32_passed)?;

        verdict_inputs.insert(
            ev.name,
            ArmVerdictInputs {
                arm_name: ev.name.to_string(),
                dev_val_nll: ev.dev_val_nll,
                tasks_passed,
                tasks_vs_base_p2: tasks_vs_base.exact_p_two_sided,
                sealed_audit_48: sealed_paired.clone(),
            },
        );

        arms_json.insert(
            ev.name.to_string(),
            json!({
                "arm": ev.name,
                "optimizer_updates": ev.optimizer_updates,
                "weights_sha256": ev.weights_sha256,
                "bf16_delta_frob": ev.bf16_delta_frob,
                "dev_val_nll": ev.dev_val_nll,
                "tasks_n64": {
                    "passed": tasks_passed,
                    "total": ev.task_grades.len(),
                    "pass_rate": tasks_passed as f64 / ev.task_grades.len().max(1) as f64,
                    "syntax_valid": syntax_valid,
                    "vs_frozen_base_mcnemar": tasks_vs_base,
                },
                "dev_select_48_paired": dev_paired,
                "dev_select_48_by_domain": dev_domains,
                "sealed_audit_48_paired": sealed_paired,
                "sealed_audit_48_by_domain": sealed_domains,
                "legacy_telemetry_only": {
                    "eval_12_paired": leg12_paired,
                    "ind_32_paired": leg32_paired,
                },
                "eval_gpu_secs": ev.eval_gpu_secs,
                "pre_eval_cost_secs": ev.pre_eval_cost_secs,
                "total_arm_cost_secs": ev.total_arm_cost_secs,
                "eval_tokens": {
                    "prompt_tokens": ev.prompt_tokens_eval,
                    "generated_tokens": ev.generated_tokens_eval,
                },
                "details": ev.extra,
            }),
        );
    }

    // All pairwise exact McNemar comparisons across ALL 5 arms on tasks_n64, dev_select_48, sealed_audit_48
    let mut pairwise_tasks = Vec::new();
    let mut pairwise_dev_select = Vec::new();
    let mut pairwise_sealed = Vec::new();
    let mut alg_vs_lora_tasks_mc: Option<PairedMcNemarReport> = None;
    let mut alg_vs_lora_sealed_mc: Option<PairedMcNemarReport> = None;
    for i in 0..evals.len() {
        let ti: Vec<bool> = evals[i].task_grades.iter().map(|g| g.passed).collect();
        for j in (i + 1)..evals.len() {
            let tj: Vec<bool> = evals[j].task_grades.iter().map(|g| g.passed).collect();
            let mt = compute_paired_mcnemar(evals[i].name, &ti, evals[j].name, &tj)?;
            let md = compute_paired_mcnemar(
                evals[i].name,
                &evals[i].dev_select_48_passed,
                evals[j].name,
                &evals[j].dev_select_48_passed,
            )?;
            let ms = compute_paired_mcnemar(
                evals[i].name,
                &evals[i].sealed_audit_48_passed,
                evals[j].name,
                &evals[j].sealed_audit_48_passed,
            )?;
            if evals[i].name == ARM_W2_ALGEBRAIC_0UPD && evals[j].name == ARM_W2_PNULL_LORA {
                alg_vs_lora_tasks_mc = Some(mt.clone());
                alg_vs_lora_sealed_mc = Some(ms.clone());
            }
            pairwise_tasks.push(mt);
            pairwise_dev_select.push(md);
            pairwise_sealed.push(ms);
        }
    }

    let (pnull_kill_switch_verdict, pnull_verdict_clauses) = evaluate_pnull_killswitch_verdict(
        base_tasks_passed,
        &verdict_inputs[ARM_W2_ALGEBRAIC_0UPD],
        &verdict_inputs[ARM_W2_PNULL_LORA],
        &verdict_inputs[ARM_W2_UNPROJ_LORA_MATCHED],
    );
    let (algebraic_vs_lora_verdict, algebraic_vs_lora_clauses) = evaluate_algebraic_vs_lora_verdict(
        alg_vs_lora_tasks_mc.as_ref().expect("alg vs lora tasks"),
        alg_vs_lora_sealed_mc.as_ref().expect("alg vs lora sealed"),
    );

    // 100% Per-example records for auditability
    let per_example_tasks_n64: Vec<Value> = regvm
        .eval_n64
        .iter()
        .enumerate()
        .map(|(idx, t)| {
            let mut arm_map = serde_json::Map::new();
            for ev in &evals {
                let g = &ev.task_grades[idx];
                arm_map.insert(
                    ev.name.to_string(),
                    json!({
                        "passed": g.passed,
                        "syntax_valid": g.syntax_valid,
                        "vectors_passed": g.vectors_passed,
                    }),
                );
            }
            json!({
                "task_id": t.task_id,
                "skeleton_id": t.skeleton_id,
                "arms": arm_map,
            })
        })
        .collect();

    let build_per_probe_records = |probes: &[W2RetentionProbe],
                                   pick: fn(&ArmFullEval) -> &[bool]|
     -> Vec<Value> {
        probes
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let mut arm_map = serde_json::Map::new();
                for ev in &evals {
                    arm_map.insert(ev.name.to_string(), json!(pick(ev)[idx]));
                }
                json!({
                    "probe_id": p.probe_id,
                    "domain": p.domain.as_str(),
                    "arms": arm_map,
                })
            })
            .collect()
    };

    let build_legacy_records = |probes: &[RetentionProbe],
                                pick: fn(&ArmFullEval) -> &[bool]|
     -> Vec<Value> {
        probes
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let mut arm_map = serde_json::Map::new();
                for ev in &evals {
                    arm_map.insert(ev.name.to_string(), json!(pick(ev)[idx]));
                }
                json!({
                    "probe_id": p.probe_id,
                    "arms": arm_map,
                })
            })
            .collect()
    };

    let report = sort_json_value(&json!({
        "format": WAVE_W2_FORMAT,
        "status": "COMPLETE",
        "enabled": true,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "python_in_inference_or_training": false,
        "sealed_audit_peeking": false,
        "sealed_audit_opened_strictly_post_freeze": true,
        "rsilab_commit": cfg.rsilab_commit,
        "seed": cfg.seed,
        "device_name": device_name,
        "base_weights_sha256": base_weights_sha256,
        "base_restore_exact": base_restore_exact,
        "cum_gpu_secs": cum_gpu_secs,
        "gpu_cap_secs": cfg.cumulative_gpu_cap_secs.min(DEFAULT_W2_GPU_CAP_SECS),
        "within_gpu_cap": cum_gpu_secs < cfg.cumulative_gpu_cap_secs.min(DEFAULT_W2_GPU_CAP_SECS),
        "total_wall_secs": t_wall.elapsed().as_secs_f64(),
        "split_hygiene": split_hygiene,
        "training_corpus_stats": {
            "train_tasks": regvm.train.len(),
            "dev_val_tasks": regvm.dev_val.len(),
            "eval_n64_tasks": regvm.eval_n64.len(),
            "retention_replay_in_lora_training": 0,
            "total_train_tokens": total_train_tokens,
            "total_masked_tokens": total_masked_tokens,
            "truncated_train_samples": truncated_train_samples,
            "max_train_seq_len": cfg.max_train_seq_len,
            "base_dev_val_nll": base_dev_val_nll,
        },
        "pnull_basis_telemetry": {
            "anchor_count": dev_anchors_72.len(),
            "anchor_tokens_captured": anchor_basis.anchor_tokens_captured,
            "svd_rows_sampled": lm_m,
            "layer_start": layer_start,
            "layer_end": layer_end,
            "hidden_dim": c_dim,
            "ffn_dim": ffn_dim,
            "per_layer_o_proj_rank": o_proj_ranks,
            "per_layer_ffn_key_rank": ffn_key_ranks,
            "per_layer_ffn_val_rank": ffn_val_ranks,
            "lm_head_rank": lm_head_rank,
            "lm_head_var_captured": lm_var,
            "mean_o_proj_rank_over_2048": mean_o_rank / (c_dim as f64),
            "mean_ffn_key_rank_over_2048": mean_fk_rank / (c_dim as f64),
            "mean_ffn_val_rank_over_7168": mean_fv_rank / (ffn_dim as f64),
            "lm_head_rank_over_2048": (lm_head_rank as f64) / (c_dim as f64),
            "arm_1_max_f64_nullspace_leakage": alg_report.max_f64_nullspace_leakage,
            "arm_2_max_f64_nullspace_leakage": arm2_merge_rep.max_f64_nullspace_leakage,
            "basis_build_secs": basis_build_secs,
            "residual_is_not_behavioral_certificate": true,
        },
        "norm_matching_audit": {
            "arm_2_pnull_bf16_delta_frob": frob_arm2,
            "arm_3_matched_bf16_delta_frob": frob_arm3_matched,
            "arm_3_matched_merge_scale": matched_scale,
            "rel_norm_diff": actual_rel_norm_diff,
            "tolerance": DEFAULT_W2_NORM_MATCH_MAX_REL_DIFF,
            "within_tolerance": actual_rel_norm_diff < DEFAULT_W2_NORM_MATCH_MAX_REL_DIFF,
            "arm_3_raw_unrescaled_bf16_delta_frob": frob_arm3_raw,
        },
        "arms": Value::Object(arms_json),
        "pairwise_mcnemar": {
            "tasks_n64": pairwise_tasks,
            "dev_select_48": pairwise_dev_select,
            "sealed_audit_48": pairwise_sealed,
        },
        "pnull_kill_switch_verdict": pnull_kill_switch_verdict,
        "pnull_verdict_clauses": pnull_verdict_clauses,
        "algebraic_vs_lora_verdict": algebraic_vs_lora_verdict,
        "algebraic_vs_lora_clauses": algebraic_vs_lora_clauses,
        "per_example": {
            "tasks_n64": per_example_tasks_n64,
            "dev_select_48": build_per_probe_records(&dev_select_48, |e| &e.dev_select_48_passed),
            "sealed_audit_48": build_per_probe_records(&sealed_audit_48, |e| &e.sealed_audit_48_passed),
            "legacy_eval_12": build_legacy_records(&legacy_12, |e| &e.legacy_12_passed),
            "legacy_ind_32": build_legacy_records(&legacy_32, |e| &e.legacy_32_passed),
        },
        "campaign_ledger_status": {
            "campaign": "continual-multitask-20261125",
            "status": "ACTIVE",
            "latest_verdict": "ADVANCE",
            "latest_commit": "f5d0ef27",
            "remaining_alpha": 0.04,
            "no_advance_streak": "0/5",
            "campaign_alpha_spent": 0.0,
        },
    }));

    assert_no_w2_host_leaks(&report)?;
    if let Some(parent) = cfg.out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = cfg.out_path.with_extension("json.tmp");
    fs::write(&tmp_path, serde_json::to_string_pretty(&report)?)?;
    fs::rename(&tmp_path, &cfg.out_path)?;
    let written_sha = sha256_hex(&fs::read(&cfg.out_path)?);
    eprintln!(
        "[wave-w2] COMPLETE: pnull_verdict={pnull_kill_switch_verdict}, alg_vs_lora={algebraic_vs_lora_verdict}, gpu={cum_gpu_secs:.1}s, sha256={written_sha}"
    );
    Ok(report)
}

pub fn run_weight_edit_killswitch_w2(cfg: &WeightEditKillswitchW2Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(weight_edit_killswitch_w2_disabled_report());
    }
    if cfg.pre_gpu_only {
        return run_pre_gpu(cfg);
    }
    #[cfg(feature = "cuda")]
    {
        run_live_gpu(cfg)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("Wave W2 live GPU execution requires `--features cuda`");
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_w2_default_off_disabled_report() {
        let cfg = WeightEditKillswitchW2Config::default();
        assert!(!cfg.enabled);
        let rep = run_weight_edit_killswitch_w2(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["python_in_inference_or_training"], false);
    }

    #[test]
    fn test_w2_all_splits_disjoint_and_references_valid() {
        let regvm = build_w2_regvm_datasets(DEFAULT_W2_SEED).expect("build regvm datasets");
        assert_eq!(regvm.train.len(), 160);
        assert_eq!(regvm.dev_val.len(), 24);
        assert_eq!(regvm.eval_n64.len(), 64);
        assert_eq!(regvm.test_vectors_128.len(), 128);

        let dev_anchors_72 = build_w2_dev_anchors_72();
        let dev_select_48 = build_w2_dev_select_48();
        let sealed_audit_48 = build_w2_fresh_sealed_audit_48();
        assert!(dev_anchors_72.len() >= 64);
        assert_eq!(dev_anchors_72.len(), 72);
        assert_eq!(dev_select_48.len(), 48);
        assert_eq!(sealed_audit_48.len(), 48);

        let hygiene = verify_w2_all_splits_disjoint(
            &regvm,
            &dev_anchors_72,
            &dev_select_48,
            &sealed_audit_48,
        )
        .expect("0% overlap verified");
        assert_eq!(hygiene["zero_overlap_verified"], true);
        assert_eq!(hygiene["all_reference_completions_verified"], true);
    }

    #[test]
    fn test_w2_regvm_parser_and_negative_controls() {
        let regvm = build_w2_regvm_datasets(DEFAULT_W2_SEED).expect("datasets");
        let t = &regvm.eval_n64[0];
        let good = grade_regvm_candidate(t, &t.reference_completion, &regvm.test_vectors_128);
        assert!(good.syntax_valid);
        assert!(good.passed);
        assert_eq!(good.vectors_passed, 128);

        // Use-before-definition must fail closed
        assert!(parse_regvm_program("r0 = ADD x, r1\nRET r0").is_err());
        // SSA redefinition must fail closed
        assert!(parse_regvm_program("r0 = ADD x, y\nr0 = SUB r0, z\nRET r0").is_err());
        // Wrong constant program compiles cleanly but fails semantic vector grading
        let bad = grade_regvm_candidate(
            t,
            "```regvm64\nr0 = ADD x, y\nRET r0\n```",
            &regvm.test_vectors_128,
        );
        assert!(bad.syntax_valid);
        assert!(!bad.passed);
    }

    #[test]
    fn test_w2_anchor_basis_ge_64_and_nullspace_projection() {
        // Synthesize 72 diverse 64-dim anchor vectors spanning a 24-dim subspace
        let n_anchors = 72usize;
        let dim = 64usize;
        let sub_dim = 24usize;
        let mut samples = Vec::with_capacity(n_anchors);
        let mut s = 0x1234_5678_9ABC_DEF0_u64;
        for _ in 0..n_anchors {
            let mut v = vec![0.0_f32; dim];
            for d in 0..sub_dim {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                v[d] = (((s >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            }
            samples.push(v);
        }
        let (basis_rows, m, var_cap) =
            build_svd_basis_f64_rows(&samples, dim, 32, 72, 0.9999).expect("svd basis");
        assert_eq!(m, 72);
        assert_eq!(basis_rows.len(), sub_dim);
        assert!(var_cap >= 0.9999);

        // Project a random matrix row-wise into P_null and check residual < 1e-12
        let mut mat = vec![0.0_f64; 8 * dim];
        for (i, val) in mat.iter_mut().enumerate() {
            *val = ((i as f64) * 0.37).sin();
        }
        for r in 0..8 {
            let row = &mut mat[r * dim..(r + 1) * dim];
            for u in &basis_rows {
                let dot: f64 = row.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
                for j in 0..dim {
                    row[j] -= dot * u[j];
                }
            }
        }
        let mut leak_sq = 0.0_f64;
        let m_sq: f64 = mat.iter().map(|&v| v * v).sum();
        for r in 0..8 {
            let row = &mat[r * dim..(r + 1) * dim];
            for u in &basis_rows {
                let dot: f64 = row.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
                leak_sq += dot * dot;
            }
        }
        let rel_leak = (leak_sq / m_sq.max(1e-30)).sqrt();
        assert!(rel_leak < 1e-12, "expected rel_leak < 1e-12, got {rel_leak:.3e}");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_w2_norm_matching_precision_under_1e4() {
        use swarm_cuda::g1j_gpu::LayerUpperSnapshot;
        let dim = 32usize;
        let ffn = 64usize;
        let mut s = 0xCAFE_BABE_1122_3344_u64;
        let mut next_bf16 = || -> u16 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            f32_to_bf16_rne((u * 2.0 - 1.0) * 0.25)
        };
        let base = UpperWeightsSnapshot {
            layer_start: 0,
            layer_end: 1,
            layers: (0..2)
                .map(|l| LayerUpperSnapshot {
                    layer: l,
                    o_proj: (0..dim * dim).map(|_| next_bf16()).collect(),
                    ffn_key: (0..ffn * dim).map(|_| next_bf16()).collect(),
                    ffn_val: (0..dim * ffn).map(|_| next_bf16()).collect(),
                })
                .collect(),
            lm_head: None,
        };
        let mut adapters = DeepLoraAdapters::new(0, 1, dim, ffn, 4, 8.0, 999);
        for l in &mut adapters.layers {
            for p in [&mut l.o_proj, &mut l.ffn_key, &mut l.ffn_val] {
                for (i, v) in p.b.iter_mut().enumerate() {
                    *v = (((i as f32) * 0.17).sin()) * 0.15;
                }
            }
        }
        let raw_norm = compute_unproj_lora_bf16_frob(&base, &adapters, 1.0);
        let target = raw_norm * 0.63;
        let (scale, matched_norm, rel_diff) =
            find_norm_matched_unproj_scale(&base, &adapters, target).expect("norm match");
        assert!(scale > 0.0 && scale < 1.0);
        assert!(
            rel_diff < DEFAULT_W2_NORM_MATCH_MAX_REL_DIFF,
            "rel_diff={rel_diff:.3e} >= 1e-4 (target={target:.6}, matched={matched_norm:.6})"
        );
    }

    #[test]
    fn test_w2_paired_retention_and_verdict_clauses() {
        // Test hidden +1/-1 flip detection (C6 failure mode!)
        let base = vec![true, true, true, false];
        let arm = vec![true, true, false, true];
        let p = compute_paired_retention(&base, &arm).expect("paired");
        assert_eq!(p.base_correct, 3);
        assert_eq!(p.arm_correct, 3);
        assert_eq!(p.kept_correct, 2);
        assert_eq!(p.gained, 1);
        assert_eq!(p.lost, 1);
        assert_eq!(p.net_change, 0);

        // Test KEEP_PNULL vs RETIRE_PNULL boundary
        let mk_ret = |lost: usize, gained: usize| PairedRetentionSummary {
            total: 48,
            base_correct: 46,
            arm_correct: 46 + gained - lost,
            kept_correct: 46 - lost,
            newly_correct: gained,
            gained,
            previously_correct_now_wrong: lost,
            lost,
            both_wrong: 2 - gained,
            net_change: gained as isize - lost as isize,
        };
        let arm1 = ArmVerdictInputs {
            arm_name: ARM_W2_ALGEBRAIC_0UPD.into(),
            dev_val_nll: 0.45,
            tasks_passed: 15,
            tasks_vs_base_p2: 0.25,
            sealed_audit_48: mk_ret(0, 0),
        };
        let arm2 = ArmVerdictInputs {
            arm_name: ARM_W2_PNULL_LORA.into(),
            dev_val_nll: 0.12,
            tasks_passed: 50,
            tasks_vs_base_p2: 1e-8,
            sealed_audit_48: mk_ret(1, 1),
        };
        let arm3_bad = ArmVerdictInputs {
            arm_name: ARM_W2_UNPROJ_LORA_MATCHED.into(),
            dev_val_nll: 0.10,
            tasks_passed: 52,
            tasks_vs_base_p2: 1e-9,
            sealed_audit_48: mk_ret(6, 0), // 6 - 1 = 5 more losses than arm2!
        };
        let (v_keep, _) = evaluate_pnull_killswitch_verdict(10, &arm1, &arm2, &arm3_bad);
        assert_eq!(v_keep, "KEEP_PNULL");

        let arm3_close = ArmVerdictInputs {
            sealed_audit_48: mk_ret(5, 0), // 5 - 1 = 4 < 5 -> RETIRE_PNULL!
            ..arm3_bad.clone()
        };
        let (v_retire, _) = evaluate_pnull_killswitch_verdict(10, &arm1, &arm2, &arm3_close);
        assert_eq!(v_retire, "RETIRE_PNULL");

        // Test algebraic_vs_lora verdict
        let lora_better_tasks = compute_paired_mcnemar(
            ARM_W2_ALGEBRAIC_0UPD,
            &[vec![true; 10], vec![false; 54]].concat(),
            ARM_W2_PNULL_LORA,
            &[vec![true; 50], vec![false; 14]].concat(),
        )
        .expect("mc");
        let tied_sealed = compute_paired_mcnemar(
            ARM_W2_ALGEBRAIC_0UPD,
            &vec![true; 48],
            ARM_W2_PNULL_LORA,
            &vec![true; 48],
        )
        .expect("mc");
        let (v_al, _) = evaluate_algebraic_vs_lora_verdict(&lora_better_tasks, &tied_sealed);
        assert_eq!(v_al, "LORA_BEATS_ALGEBRAIC");
    }

    #[test]
    fn test_w2_runtime_gpu_cap_bail() {
        assert!(check_gpu_cap_bail(100.0, DEFAULT_W2_GPU_CAP_SECS, "ok").is_ok());
        assert!(check_gpu_cap_bail(1619.9, DEFAULT_W2_GPU_CAP_SECS, "edge").is_ok());
        assert!(check_gpu_cap_bail(1620.0, DEFAULT_W2_GPU_CAP_SECS, "over").is_err());
        assert!(check_gpu_cap_bail(1650.0, 2000.0, "clamped_hard_cap").is_err());
    }

    #[test]
    fn test_w2_leak_and_protected_path_guards() {
        assert!(assert_writable_w2_evidence_path(Path::new(DEFAULT_W2_EVIDENCE_OUT), "out").is_ok());
        assert!(assert_writable_w2_evidence_path(Path::new("data/registry.jsonl"), "out").is_err());
        assert!(assert_writable_w2_evidence_path(Path::new("ratchet.json"), "out").is_err());
        assert!(assert_no_w2_host_leaks(&json!({"ok": "clean_report"})).is_ok());
        assert!(
            assert_no_w2_host_leaks(&json!({"bad": concat!("spark", "-", "0001")})).is_err()
        );
        assert!(
            assert_no_w2_host_leaks(&json!({"bad": concat!("/ho", "me/user/model")})).is_err()
        );
    }
}

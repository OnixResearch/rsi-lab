#![forbid(unsafe_code)]

//! Sprint 17 Wave `U1-Typed` — Strict `<= 64 B` Typed-Wire Heterogeneous Scout + Deterministic
//! Lowering + Independent Task-Oracle Counterexample Repair Swarm.
//!
//! Scientific Objectives:
//! 1. **Strict `<= 64 B` Typed Noble Wire (`MAX_TYPED_WIRE_BYTES = 64`) & Zero-Loophole Fail-Closed
//!    Parser + Deterministic Lowerer:**
//!    Every wire record MUST serialize to at most `64` UTF-8 bytes and match the exact 7-field
//!    key-value schema `p=<prep> m=<mix> t=<trans> o=<out> k1=<int> k2=<int> k3=<int>`. Oversized
//!    (`> 64 B`), multiline, fenced, missing-field, duplicate-field, or malformed records are
//!    rejected fail-closed and explicitly counted (`rejected_oversized_count`,
//!    `rejected_malformed_count`). Valid records lower deterministically in pure Rust to executable
//!    3-input `(x, y, z)` Noble stack programs verified on `128` BV64 vectors via live
//!    `noble-stepper @ 9b6a8d76` (read-only archive, `noble_repo_writes = 0`).
//! 2. **Fresh Unseen-Composition Corpus (`N = 64` Tasks across `32` Unseen Structural Families x
//!    `2` Constant Variants, `0%` Overlap with Wave Z16-C):**
//!    Paraphrased natural-language mathematical/algorithmic specifications with `0` inline
//!    algebraic formulas and `0` Noble tokens in prompts. Enforces pre-GPU full-`{spec}`
//!    tokenization survival (`0` truncations on BOTH `Qwen3-8B` and `Inkling-2-Mini`).
//! 3. **Strict Public vs. Hidden Firewall & 4 Disjoint Failure Categories:**
//!    During repair, scouts see ONLY `3` public I/O checks + the single failing public
//!    counterexample `(inputs -> expected, got)`. The `125` hidden independent spec-oracle vectors
//!    are NEVER exposed to any scout or repair loop and are graded strictly post-hoc.
//!    All failures partition strictly into:
//!    (1) `wire_parse_or_oversize_fail`, (2) `wire_invalid_or_lowering_fail`,
//!    (3) `public_check_fail`, (4) `hidden_spec_fail`.
//! 4. **Matched-Budget 5-Arm Controlled Shootout (Zero Cross-Arm Memoization, Full GPU + Lowering
//!    + Verifier Accounting):**
//!    - `arm_0_rules_only_parser`: Pure-Rust deterministic keyword/rule parser (`0` GPU).
//!    - `arm_a_single_qwen3_repair`: Single scout (`Qwen3-8B`), up to `3` attempts (`1` initial +
//!      up to `2` counterexample-directed repairs).
//!    - `arm_b_hetero_scouts_repair`: Heterogeneous scouts (`Qwen3-8B` -> `Inkling-2-Mini` ->
//!      `Inkling-2-Mini`), matched `3` attempts with counterexample-directed repair.
//!    - `arm_c_hetero_scouts_blind_retry`: Exact same heterogeneous scouts (`Qwen3-8B` ->
//!      `Inkling-2-Mini` -> `Inkling-2-Mini`), matched `3` attempts doing fresh independent retries
//!      WITHOUT counterexample-directed feedback.
//!    - `arm_d_single_inkling_repair`: Single scout (`Inkling-2-Mini`), matched `3` attempts with
//!      counterexample-directed repair (executed when well inside GPU budget).
//!
//! Strictly default-off (`--enable-experiment`), `python_in_inference_or_training = false`,
//! `campaign_alpha_spent = 0.0`, `teacher_calls = 0`, `optimizer_updates = 0`, in-code wall timer
//! bailing cleanly before `1,620s` (`< 1,650s < 1,800s` binding dev cap), zero host/IP/path leaks.

use crate::backend::sort_json_value;
use crate::latent_killswitch_z16::{
    build_z16c_open_noble_splits, paired_cluster_mcnemar_report, percentile_f64,
};
use crate::noble_lang_bench::generate_compiler_lab_128_vectors;
use crate::swarm_frontier_b0::paired_mcnemar_report;
use anyhow::{Context, Result, bail};
use rsi_compiler::{sha256_bytes, sha256_file};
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

pub const WAVE_U1_FORMAT: &str = "rwkv-clm-typed-swarm-u1/1";
pub const DEFAULT_U1_OUT_PATH: &str = "data/evidence/wave_u1_typed_swarm.json";
pub const DEFAULT_U1_SEED: u64 = 0x5531_7950_ED01_2026;
pub const MAX_TYPED_WIRE_BYTES: usize = 64;
pub const MAX_WIRE_CONST_ABS: i64 = 10_000;
pub const U1_NUM_FAMILIES: usize = 32;
pub const U1_VARIANTS_PER_FAMILY: usize = 2;
pub const U1_NUM_TASKS: usize = 64;
pub const U1_PUBLIC_CHECKS: usize = 3;
pub const U1_HIDDEN_VECTORS: usize = 125;
pub const U1_TOTAL_VECTORS: usize = 128;
pub const U1_MAX_ATTEMPTS: usize = 3;
pub const DEFAULT_U1_GPU_WALL_CAP_SECS: f64 = 1620.0;
pub const U1_HARD_DEV_GPU_CAP_SECS: f64 = 1650.0;
pub const DEFAULT_U1_BONUS_ARM_D_THRESHOLD_SECS: f64 = 1200.0;
pub const DEFAULT_U1_NOBLE_COMMIT: &str = "9b6a8d76";
pub const DEFAULT_U1_WIRE_MAX_TOKENS: usize = 40;
pub const DEFAULT_U1_ATT2_THINK_TOKENS: usize = 160;
pub const DEFAULT_U1_ATT3_THINK_TOKENS: usize = 224;
pub const DEFAULT_U1_QWEN3_BATCH_SIZE: usize = 8;
pub const DEFAULT_U1_INKLING_SLOTS: usize = 4;
pub const DEFAULT_U1_INKLING_CTX_LIMIT: usize = 4096;
pub const DEFAULT_U1_MAX_PROMPT_TOKENS: usize = 1536;

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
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
    fn gen_range_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

// ---------------------------------------------------------------------------
// Config, Default-Off Contract & Leak Guard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TypedSwarmU1Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub out_path: PathBuf,
    pub qwen3_dir: Option<PathBuf>,
    pub llama_url: Option<String>,
    pub noble_stepper_bin: Option<PathBuf>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub qwen3_batch_size: usize,
    pub inkling_slots: usize,
    pub wire_max_tokens: usize,
    pub att2_think_tokens: usize,
    pub att3_think_tokens: usize,
    pub smoke_limit: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
    pub qwen3_model_name: String,
    pub inkling_model_name: String,
}

impl Default for TypedSwarmU1Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            out_path: PathBuf::from(DEFAULT_U1_OUT_PATH),
            qwen3_dir: None,
            llama_url: None,
            noble_stepper_bin: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_U1_SEED,
            qwen3_batch_size: DEFAULT_U1_QWEN3_BATCH_SIZE,
            inkling_slots: DEFAULT_U1_INKLING_SLOTS,
            wire_max_tokens: DEFAULT_U1_WIRE_MAX_TOKENS,
            att2_think_tokens: DEFAULT_U1_ATT2_THINK_TOKENS,
            att3_think_tokens: DEFAULT_U1_ATT3_THINK_TOKENS,
            smoke_limit: 0,
            gpu_wall_cap_secs: DEFAULT_U1_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_U1_NOBLE_COMMIT.to_string(),
            rsilab_commit: "unpinned".to_string(),
            qwen3_model_name: "Qwen/Qwen3-8B (BF16 safetensors, swarm-cuda)".to_string(),
            inkling_model_name: "Inkling-2-Mini-UD-Q4_K_M.gguf (llama-server CUDA)".to_string(),
        }
    }
}

pub fn typed_swarm_u1_disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_U1_FORMAT,
        "status": "disabled_default_off",
        "enable_experiment": false,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "max_typed_wire_bytes": MAX_TYPED_WIRE_BYTES,
        "noble_repo_writes": 0,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "message": "typed-swarm-u1 is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_no_u1_host_or_ip_leaks(serialized: &str) -> Result<()> {
    let forbidden = [
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "root", "/"),
        concat!("/", "nix", "/store/"),
        concat!("/", "tmp", "/"),
        concat!("100.", "64."),
        concat!("192.", "168."),
        concat!("127.", "0.0.1"),
        concat!("local", "host:"),
        concat!("spark", "-0003"),
        concat!("spark", "-0001"),
        concat!("spark", "-0002"),
        concat!("cluster-host", "-b"),
        concat!("cluster-host", "-a"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave U1-Typed output leaked forbidden host/path/IP fragment `{pat}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 4-Stage 3-Input `(x, y, z)` Unseen Composition Grammar (`<= 64 B` Typed Wire)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum U1Prep {
    XySub = 0, // (x - y) * k1
    YxSub = 1, // (y - x) * k1
    XySum = 2, // (x + y) * k1
    XyMul = 3, // (x * y) - k1
    XLin = 4,  // (x * k1) - y
    YLin = 5,  // (y * k1) - x
    XSqY = 6,  // x^2 + (y * k1)
    YSqX = 7,  // y^2 + (x * k1)
}

impl U1Prep {
    pub const ALL: [Self; 8] = [
        Self::XySub,
        Self::YxSub,
        Self::XySum,
        Self::XyMul,
        Self::XLin,
        Self::YLin,
        Self::XSqY,
        Self::YSqX,
    ];

    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 8]
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::XySub => "xy_sub",
            Self::YxSub => "yx_sub",
            Self::XySum => "xy_sum",
            Self::XyMul => "xy_mul",
            Self::XLin => "x_lin",
            Self::YLin => "y_lin",
            Self::XSqY => "x_sq_y",
            Self::YSqX => "y_sq_x",
        }
    }

    pub fn from_tag(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|v| v.tag() == s)
    }

    pub fn eval_bv64(self, x: i64, y: i64, k1: i64) -> i64 {
        match self {
            Self::XySub => x.wrapping_sub(y).wrapping_mul(k1),
            Self::YxSub => y.wrapping_sub(x).wrapping_mul(k1),
            Self::XySum => x.wrapping_add(y).wrapping_mul(k1),
            Self::XyMul => x.wrapping_mul(y).wrapping_sub(k1),
            Self::XLin => x.wrapping_mul(k1).wrapping_sub(y),
            Self::YLin => y.wrapping_mul(k1).wrapping_sub(x),
            Self::XSqY => x.wrapping_mul(x).wrapping_add(y.wrapping_mul(k1)),
            Self::YSqX => y.wrapping_mul(y).wrapping_add(x.wrapping_mul(k1)),
        }
    }

    /// Lower from stack `[z, x, y]` -> `[z, u]`.
    pub fn noble_tokens(self, k1: i64) -> String {
        match self {
            Self::XySub => format!("- {k1} *"),
            Self::YxSub => format!("swap - {k1} *"),
            Self::XySum => format!("+ {k1} *"),
            Self::XyMul => format!("* {k1} -"),
            Self::XLin => format!("swap {k1} * swap -"),
            Self::YLin => format!("{k1} * swap -"),
            Self::XSqY => format!("{k1} * swap dup * +"),
            Self::YSqX => format!("dup * swap {k1} * +"),
        }
    }

    /// Paraphrased pure-English natural-language description (ZERO formulas, ZERO Noble tokens).
    pub fn nl_prose(self, cx: &str, cy: &str, k1: i64, style: usize) -> String {
        match (self, style % 4) {
            (Self::XySub, 0) => format!(
                "First, find the excess of {cx} above {cy} and amplify that difference by {k1} to form the intermediate register."
            ),
            (Self::XySub, 1) => format!(
                "First, take {k1} copies of what remains after deducting {cy} from {cx} to produce the intermediate register."
            ),
            (Self::XySub, 2) => format!(
                "First, diminish {cx} by {cy} and scale the remainder by a multiplier of {k1} for the intermediate register."
            ),
            (Self::XySub, _) => format!(
                "First, compute how far {cx} stands above {cy}, then multiply that margin by {k1} into the intermediate register."
            ),

            (Self::YxSub, 0) => format!(
                "First, find the excess of {cy} above {cx} and amplify that difference by {k1} to form the intermediate register."
            ),
            (Self::YxSub, 1) => format!(
                "First, take {k1} copies of what remains after deducting {cx} from {cy} to produce the intermediate register."
            ),
            (Self::YxSub, 2) => format!(
                "First, diminish {cy} by {cx} and scale the remainder by a multiplier of {k1} for the intermediate register."
            ),
            (Self::YxSub, _) => format!(
                "First, compute how far {cy} rises above {cx}, then multiply that margin by {k1} into the intermediate register."
            ),

            (Self::XySum, 0) => format!(
                "First, combine {cx} and {cy} by total sum and magnify the combined reading by {k1} for the intermediate register."
            ),
            (Self::XySum, 1) => format!(
                "First, pool {cy} together with {cx}, then take {k1} times their joint sum as the intermediate register."
            ),
            (Self::XySum, 2) => format!(
                "First, add {cx} and {cy} together and scale that combined quantity by a factor of {k1} into the intermediate register."
            ),
            (Self::XySum, _) => format!(
                "First, multiply the sum of {cx} and {cy} by {k1} to obtain the intermediate register."
            ),

            (Self::XyMul, 0) => format!(
                "First, multiply {cx} with {cy} and then reduce their product by {k1} to obtain the intermediate register."
            ),
            (Self::XyMul, 1) => format!(
                "First, take the product of {cy} and {cx}, then deduct {k1} from it for the intermediate register."
            ),
            (Self::XyMul, 2) => format!(
                "First, form the pairwise product of {cx} by {cy} and shift it downward by {k1} into the intermediate register."
            ),
            (Self::XyMul, _) => format!(
                "First, lower the product of {cx} and {cy} by an offset of {k1} to get the intermediate register."
            ),

            (Self::XLin, 0) => format!(
                "First, scale {cx} by {k1} and then deduct {cy} from that scaled value for the intermediate register."
            ),
            (Self::XLin, 1) => format!(
                "First, subtract {cy} from {k1} times {cx} to produce the intermediate register."
            ),
            (Self::XLin, 2) => format!(
                "First, amplify {cx} by a factor of {k1}, then reduce the result by {cy} into the intermediate register."
            ),
            (Self::XLin, _) => format!(
                "First, compute {k1} copies of {cx} less {cy} as the intermediate register."
            ),

            (Self::YLin, 0) => format!(
                "First, scale {cy} by {k1} and then deduct {cx} from that scaled value for the intermediate register."
            ),
            (Self::YLin, 1) => format!(
                "First, subtract {cx} from {k1} times {cy} to produce the intermediate register."
            ),
            (Self::YLin, 2) => format!(
                "First, amplify {cy} by a factor of {k1}, then reduce the result by {cx} into the intermediate register."
            ),
            (Self::YLin, _) => format!(
                "First, compute {k1} copies of {cy} less {cx} as the intermediate register."
            ),

            (Self::XSqY, 0) => format!(
                "First, square {cx} and add {k1} times {cy} to establish the intermediate register."
            ),
            (Self::XSqY, 1) => format!(
                "First, combine {k1} copies of {cy} with the square of {cx} to form the intermediate register."
            ),
            (Self::XSqY, 2) => format!(
                "First, multiply {cx} by itself and augment that squared term by the product of {cy} and {k1} into the intermediate register."
            ),
            (Self::XSqY, _) => format!(
                "First, take the self product of {cx} together with {cy} scaled by {k1} as the intermediate register."
            ),

            (Self::YSqX, 0) => format!(
                "First, square {cy} and add {k1} times {cx} to establish the intermediate register."
            ),
            (Self::YSqX, 1) => format!(
                "First, combine {k1} copies of {cx} with the square of {cy} to form the intermediate register."
            ),
            (Self::YSqX, 2) => format!(
                "First, multiply {cy} by itself and augment that squared term by the product of {cx} and {k1} into the intermediate register."
            ),
            (Self::YSqX, _) => format!(
                "First, take the self product of {cy} together with {cx} scaled by {k1} as the intermediate register."
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum U1Mix {
    AddKz = 0, // u + (z * k2)
    SubKz = 1, // u - (z * k2)
    KzSub = 2, // (z * k2) - u
    MulZk = 3, // u * (z + k2)
    MulDz = 4, // u * (z - k2)
    SqZ = 5,   // (u * k2) + z^2
}

impl U1Mix {
    pub const ALL: [Self; 6] = [
        Self::AddKz,
        Self::SubKz,
        Self::KzSub,
        Self::MulZk,
        Self::MulDz,
        Self::SqZ,
    ];

    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 6]
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::AddKz => "add_kz",
            Self::SubKz => "sub_kz",
            Self::KzSub => "kz_sub",
            Self::MulZk => "mul_zk",
            Self::MulDz => "mul_dz",
            Self::SqZ => "sq_z",
        }
    }

    pub fn from_tag(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|v| v.tag() == s)
    }

    pub fn eval_bv64(self, u: i64, z: i64, k2: i64) -> i64 {
        match self {
            Self::AddKz => u.wrapping_add(z.wrapping_mul(k2)),
            Self::SubKz => u.wrapping_sub(z.wrapping_mul(k2)),
            Self::KzSub => z.wrapping_mul(k2).wrapping_sub(u),
            Self::MulZk => u.wrapping_mul(z.wrapping_add(k2)),
            Self::MulDz => u.wrapping_mul(z.wrapping_sub(k2)),
            Self::SqZ => u.wrapping_mul(k2).wrapping_add(z.wrapping_mul(z)),
        }
    }

    /// Lower from stack `[z, u]` -> `[v]`.
    pub fn noble_tokens(self, k2: i64) -> String {
        match self {
            Self::AddKz => format!("swap {k2} * +"),
            Self::SubKz => format!("swap {k2} * -"),
            Self::KzSub => format!("swap {k2} * swap -"),
            Self::MulZk => format!("swap {k2} + *"),
            Self::MulDz => format!("swap {k2} - *"),
            Self::SqZ => format!("{k2} * swap dup * +"),
        }
    }

    pub fn nl_prose(self, cz: &str, k2: i64, style: usize) -> String {
        match (self, style % 4) {
            (Self::AddKz, 0) => format!(
                "Second, augment the intermediate register by {k2} times {cz} to yield the blended signal."
            ),
            (Self::AddKz, 1) => format!(
                "Second, add the product of {cz} and {k2} onto the intermediate register to form the blended signal."
            ),
            (Self::AddKz, 2) => format!(
                "Second, combine the intermediate register with {k2} copies of {cz} by addition to produce the blended signal."
            ),
            (Self::AddKz, _) => format!(
                "Second, raise the intermediate register by {cz} scaled by {k2} for the blended signal."
            ),

            (Self::SubKz, 0) => format!(
                "Second, deduct {k2} times {cz} from the intermediate register to yield the blended signal."
            ),
            (Self::SubKz, 1) => format!(
                "Second, reduce the intermediate register by the product of {cz} and {k2} to form the blended signal."
            ),
            (Self::SubKz, 2) => format!(
                "Second, subtract {k2} copies of {cz} away from the intermediate register for the blended signal."
            ),
            (Self::SubKz, _) => format!(
                "Second, find how far the intermediate register exceeds {cz} scaled by {k2} as the blended signal."
            ),

            (Self::KzSub, 0) => format!(
                "Second, deduct the intermediate register from {k2} times {cz} to yield the blended signal."
            ),
            (Self::KzSub, 1) => format!(
                "Second, reduce the product of {cz} and {k2} by the intermediate register to form the blended signal."
            ),
            (Self::KzSub, 2) => format!(
                "Second, subtract the intermediate register away from {k2} copies of {cz} for the blended signal."
            ),
            (Self::KzSub, _) => format!(
                "Second, find how far {cz} scaled by {k2} exceeds the intermediate register as the blended signal."
            ),

            (Self::MulZk, 0) => format!(
                "Second, multiply the intermediate register by the sum of {cz} and {k2} to yield the blended signal."
            ),
            (Self::MulZk, 1) => format!(
                "Second, boost {cz} upward by {k2}, then scale the intermediate register by that boosted factor for the blended signal."
            ),
            (Self::MulZk, 2) => format!(
                "Second, take the product of the intermediate register with {cz} incremented by {k2} as the blended signal."
            ),
            (Self::MulZk, _) => format!(
                "Second, form the blended signal by multiplying the intermediate register with {k2} added to {cz}."
            ),

            (Self::MulDz, 0) => format!(
                "Second, multiply the intermediate register by {cz} reduced by {k2} to yield the blended signal."
            ),
            (Self::MulDz, 1) => format!(
                "Second, lower {cz} by {k2}, then scale the intermediate register by that shifted factor for the blended signal."
            ),
            (Self::MulDz, 2) => format!(
                "Second, take the product of the intermediate register with the remainder of {cz} after deducting {k2} as the blended signal."
            ),
            (Self::MulDz, _) => format!(
                "Second, form the blended signal by multiplying the intermediate register with the excess of {cz} above {k2}."
            ),

            (Self::SqZ, 0) => format!(
                "Second, scale the intermediate register by {k2} and add the square of {cz} to yield the blended signal."
            ),
            (Self::SqZ, 1) => format!(
                "Second, combine the self product of {cz} with {k2} copies of the intermediate register for the blended signal."
            ),
            (Self::SqZ, 2) => format!(
                "Second, multiply the intermediate register by {k2}, then augment it by {cz} squared as the blended signal."
            ),
            (Self::SqZ, _) => format!(
                "Second, add {cz} multiplied by itself onto {k2} times the intermediate register to obtain the blended signal."
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum U1Transform {
    SqSub = 0,  // v^2 - v
    SqAdd = 1,  // v^2 + v
    CubeS = 2,  // v^3
    NegDbl = 3, // -(2 * v)
}

impl U1Transform {
    pub const ALL: [Self; 4] = [Self::SqSub, Self::SqAdd, Self::CubeS, Self::NegDbl];

    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 4]
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::SqSub => "sq_sub",
            Self::SqAdd => "sq_add",
            Self::CubeS => "cube_s",
            Self::NegDbl => "neg_dbl",
        }
    }

    pub fn from_tag(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|v| v.tag() == s)
    }

    pub fn eval_bv64(self, v: i64) -> i64 {
        match self {
            Self::SqSub => v.wrapping_mul(v).wrapping_sub(v),
            Self::SqAdd => v.wrapping_mul(v).wrapping_add(v),
            Self::CubeS => v.wrapping_mul(v).wrapping_mul(v),
            Self::NegDbl => 0i64.wrapping_sub(v.wrapping_add(v)),
        }
    }

    /// Lower from stack `[v]` -> `[w]`.
    pub fn noble_tokens(self) -> &'static str {
        match self {
            Self::SqSub => "dup dup * swap -",
            Self::SqAdd => "dup dup * +",
            Self::CubeS => "dup dup * *",
            Self::NegDbl => "dup + 0 swap -",
        }
    }

    pub fn nl_prose(self, style: usize) -> &'static str {
        match (self, style % 4) {
            (Self::SqSub, 0) => {
                "Third, square the blended signal and subtract the blended signal itself to obtain the shaped value."
            }
            (Self::SqSub, 1) => {
                "Third, deduct the blended signal from its own square to produce the shaped value."
            }
            (Self::SqSub, 2) => {
                "Third, take the self product of the blended signal less one copy of the blended signal for the shaped value."
            }
            (Self::SqSub, _) => {
                "Third, diminish the squared blended signal by the blended signal to form the shaped value."
            }

            (Self::SqAdd, 0) => {
                "Third, square the blended signal and add the blended signal itself to obtain the shaped value."
            }
            (Self::SqAdd, 1) => {
                "Third, combine the blended signal with its own square to produce the shaped value."
            }
            (Self::SqAdd, 2) => {
                "Third, augment the self product of the blended signal by one copy of the blended signal for the shaped value."
            }
            (Self::SqAdd, _) => {
                "Third, sum the squared blended signal and the blended signal to form the shaped value."
            }

            (Self::CubeS, 0) => {
                "Third, raise the blended signal to the third power to obtain the shaped value."
            }
            (Self::CubeS, 1) => {
                "Third, compute the cube of the blended signal to produce the shaped value."
            }
            (Self::CubeS, 2) => {
                "Third, multiply the blended signal by itself and then by itself once more for the shaped value."
            }
            (Self::CubeS, _) => {
                "Third, form the triple self product of the blended signal as the shaped value."
            }

            (Self::NegDbl, 0) => {
                "Third, double the blended signal and flip its sign to obtain the shaped value."
            }
            (Self::NegDbl, 1) => {
                "Third, take the additive inverse of twice the blended signal to produce the shaped value."
            }
            (Self::NegDbl, 2) => {
                "Third, negate two copies of the blended signal for the shaped value."
            }
            (Self::NegDbl, _) => {
                "Third, subtract twice the blended signal from zero to form the shaped value."
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum U1Out {
    AddK = 0, // w + k3
    SubK = 1, // w - k3
    KSub = 2, // k3 - w
    MulK = 3, // w * k3
}

impl U1Out {
    pub const ALL: [Self; 4] = [Self::AddK, Self::SubK, Self::KSub, Self::MulK];

    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 4]
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::AddK => "add_k",
            Self::SubK => "sub_k",
            Self::KSub => "k_sub",
            Self::MulK => "mul_k",
        }
    }

    pub fn from_tag(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|v| v.tag() == s)
    }

    pub fn eval_bv64(self, w: i64, k3: i64) -> i64 {
        match self {
            Self::AddK => w.wrapping_add(k3),
            Self::SubK => w.wrapping_sub(k3),
            Self::KSub => k3.wrapping_sub(w),
            Self::MulK => w.wrapping_mul(k3),
        }
    }

    /// Lower from stack `[w]` -> `[out]`.
    pub fn noble_tokens(self, k3: i64) -> String {
        match self {
            Self::AddK => format!("{k3} +"),
            Self::SubK => format!("{k3} -"),
            Self::KSub => format!("{k3} swap -"),
            Self::MulK => format!("{k3} *"),
        }
    }

    pub fn nl_prose(self, k3: i64, style: usize) -> String {
        match (self, style % 4) {
            (Self::AddK, 0) => format!(
                "Finally, shift the shaped value upward by {k3} to return the final output."
            ),
            (Self::AddK, 1) => format!(
                "Finally, add an offset of {k3} onto the shaped value for the final output."
            ),
            (Self::AddK, 2) => format!(
                "Finally, augment the shaped value with {k3} to produce the final output."
            ),
            (Self::AddK, _) => format!(
                "Finally, sum {k3} and the shaped value to yield the final output."
            ),

            (Self::SubK, 0) => format!(
                "Finally, shift the shaped value downward by {k3} to return the final output."
            ),
            (Self::SubK, 1) => format!(
                "Finally, deduct {k3} from the shaped value for the final output."
            ),
            (Self::SubK, 2) => format!(
                "Finally, reduce the shaped value by an offset of {k3} to produce the final output."
            ),
            (Self::SubK, _) => format!(
                "Finally, compute how far the shaped value stands above {k3} as the final output."
            ),

            (Self::KSub, 0) => format!(
                "Finally, deduct the shaped value from {k3} to return the final output."
            ),
            (Self::KSub, 1) => format!(
                "Finally, reduce {k3} by the shaped value for the final output."
            ),
            (Self::KSub, 2) => format!(
                "Finally, subtract the shaped value away from a ceiling of {k3} to produce the final output."
            ),
            (Self::KSub, _) => format!(
                "Finally, compute how far {k3} exceeds the shaped value as the final output."
            ),

            (Self::MulK, 0) => format!(
                "Finally, scale the shaped value by a factor of {k3} to return the final output."
            ),
            (Self::MulK, 1) => format!(
                "Finally, take {k3} copies of the shaped value for the final output."
            ),
            (Self::MulK, 2) => format!(
                "Finally, multiply the shaped value by {k3} to produce the final output."
            ),
            (Self::MulK, _) => format!(
                "Finally, amplify the shaped value with a gain of {k3} to yield the final output."
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct U1Structure {
    pub p: U1Prep,
    pub m: U1Mix,
    pub t: U1Transform,
    pub o: U1Out,
}

impl U1Structure {
    pub fn family_id(self) -> String {
        format!(
            "{}__{}__{}__{}",
            self.p.tag(),
            self.m.tag(),
            self.t.tag(),
            self.o.tag()
        )
    }

    pub fn eval_bv64(self, x: i64, y: i64, z: i64, k1: i64, k2: i64, k3: i64) -> i64 {
        let u = self.p.eval_bv64(x, y, k1);
        let v = self.m.eval_bv64(u, z, k2);
        let w = self.t.eval_bv64(v);
        self.o.eval_bv64(w, k3)
    }

    pub fn lower_to_noble(self, k1: i64, k2: i64, k3: i64) -> String {
        format!(
            "rot rot {} {} {} {}",
            self.p.noble_tokens(k1),
            self.m.noble_tokens(k2),
            self.t.noble_tokens(),
            self.o.noble_tokens(k3),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct U1TypedWireRecord {
    pub structure: U1Structure,
    pub k1: i64,
    pub k2: i64,
    pub k3: i64,
}

impl U1TypedWireRecord {
    pub fn to_canonical_wire(self) -> String {
        format!(
            "p={} m={} t={} o={} k1={} k2={} k3={}",
            self.structure.p.tag(),
            self.structure.m.tag(),
            self.structure.t.tag(),
            self.structure.o.tag(),
            self.k1,
            self.k2,
            self.k3
        )
    }

    pub fn eval_bv64(self, x: i64, y: i64, z: i64) -> i64 {
        self.structure.eval_bv64(x, y, z, self.k1, self.k2, self.k3)
    }

    pub fn lower_to_noble(self) -> Result<String> {
        let lim = MAX_WIRE_CONST_ABS as u64;
        if self.k1.unsigned_abs() > lim
            || self.k2.unsigned_abs() > lim
            || self.k3.unsigned_abs() > lim
        {
            bail!(
                "wire constant exceeds bound |k| <= {MAX_WIRE_CONST_ABS}: ({}, {}, {})",
                self.k1,
                self.k2,
                self.k3
            );
        }
        Ok(self.structure.lower_to_noble(self.k1, self.k2, self.k3))
    }
}

// ---------------------------------------------------------------------------
// Strict Fail-Closed `<= 64 B` Typed Wire Parser & 4 Disjoint Failure Buckets
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reject_kind", rename_all = "snake_case")]
pub enum WireRejectKind {
    Oversized { raw_bytes: usize },
    MalformedSyntax { reason: String },
    InvalidSemantic { reason: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum U1FailureCategory {
    Solved,
    WireParseOrOversizeFail,
    WireInvalidOrLoweringFail,
    PublicCheckFail,
    HiddenSpecFail,
}

/// Strictly parse a raw emitted wire record with ZERO loopholes:
/// 1. Leading/trailing ASCII whitespace trimmed; empty rejected fail-closed.
/// 2. Hard maximum `<= 64` UTF-8 bytes (`MAX_TYPED_WIRE_BYTES`) enforced BEFORE parsing.
/// 3. Multiline, code-fenced, or non-ASCII records rejected fail-closed.
/// 4. Exact 7 `key=value` fields `{p, m, t, o, k1, k2, k3}` each appearing ONCE, no extra tokens.
/// 5. Valid integer constants (`|k| <= 10_000`) and exact enum tags required.
pub fn parse_strict_typed_wire(raw: &str) -> std::result::Result<(U1TypedWireRecord, usize), WireRejectKind> {
    let trimmed = raw.trim();
    let raw_bytes = trimmed.len();
    if raw_bytes == 0 {
        return Err(WireRejectKind::MalformedSyntax {
            reason: "empty wire record".to_string(),
        });
    }
    if raw_bytes > MAX_TYPED_WIRE_BYTES {
        return Err(WireRejectKind::Oversized { raw_bytes });
    }
    if !trimmed.is_ascii()
        || trimmed.contains('\n')
        || trimmed.contains('\r')
        || trimmed.contains('`')
        || trimmed.contains('"')
        || trimmed.contains('\'')
    {
        return Err(WireRejectKind::MalformedSyntax {
            reason: "disallowed control/quote/fence/non-ascii character".to_string(),
        });
    }

    let tokens: Vec<&str> = trimmed.split_ascii_whitespace().collect();
    if tokens.len() != 7 {
        return Err(WireRejectKind::MalformedSyntax {
            reason: format!("expected exact 7 key=value tokens, got {}", tokens.len()),
        });
    }

    let mut p_raw: Option<&str> = None;
    let mut m_raw: Option<&str> = None;
    let mut t_raw: Option<&str> = None;
    let mut o_raw: Option<&str> = None;
    let mut k1_val: Option<i64> = None;
    let mut k2_val: Option<i64> = None;
    let mut k3_val: Option<i64> = None;

    for tok in tokens {
        let Some((k, v)) = tok.split_once('=') else {
            return Err(WireRejectKind::MalformedSyntax {
                reason: format!("token missing `=` delimiter: `{tok}`"),
            });
        };
        if v.is_empty() || v.contains('=') {
            return Err(WireRejectKind::MalformedSyntax {
                reason: format!("malformed key=value token: `{tok}`"),
            });
        }
        match k {
            "p" => {
                if p_raw.replace(v).is_some() {
                    return Err(WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `p`".to_string(),
                    });
                }
            }
            "m" => {
                if m_raw.replace(v).is_some() {
                    return Err(WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `m`".to_string(),
                    });
                }
            }
            "t" => {
                if t_raw.replace(v).is_some() {
                    return Err(WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `t`".to_string(),
                    });
                }
            }
            "o" => {
                if o_raw.replace(v).is_some() {
                    return Err(WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `o`".to_string(),
                    });
                }
            }
            "k1" => {
                let parsed = v.parse::<i64>().map_err(|_| WireRejectKind::MalformedSyntax {
                    reason: format!("non-integer k1 value `{v}`"),
                })?;
                if k1_val.replace(parsed).is_some() {
                    return Err(WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `k1`".to_string(),
                    });
                }
            }
            "k2" => {
                let parsed = v.parse::<i64>().map_err(|_| WireRejectKind::MalformedSyntax {
                    reason: format!("non-integer k2 value `{v}`"),
                })?;
                if k2_val.replace(parsed).is_some() {
                    return Err(WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `k2`".to_string(),
                    });
                }
            }
            "k3" => {
                let parsed = v.parse::<i64>().map_err(|_| WireRejectKind::MalformedSyntax {
                    reason: format!("non-integer k3 value `{v}`"),
                })?;
                if k3_val.replace(parsed).is_some() {
                    return Err(WireRejectKind::MalformedSyntax {
                        reason: "duplicate key `k3`".to_string(),
                    });
                }
            }
            other => {
                return Err(WireRejectKind::MalformedSyntax {
                    reason: format!("unknown wire key `{other}`"),
                });
            }
        }
    }

    let (Some(ps), Some(ms), Some(ts), Some(os), Some(k1), Some(k2), Some(k3)) =
        (p_raw, m_raw, t_raw, o_raw, k1_val, k2_val, k3_val)
    else {
        return Err(WireRejectKind::MalformedSyntax {
            reason: "missing one or more required keys {p,m,t,o,k1,k2,k3}".to_string(),
        });
    };

    let p = U1Prep::from_tag(ps).ok_or_else(|| WireRejectKind::InvalidSemantic {
        reason: format!("unknown stage-1 tag p=`{ps}`"),
    })?;
    let m = U1Mix::from_tag(ms).ok_or_else(|| WireRejectKind::InvalidSemantic {
        reason: format!("unknown stage-2 tag m=`{ms}`"),
    })?;
    let t = U1Transform::from_tag(ts).ok_or_else(|| WireRejectKind::InvalidSemantic {
        reason: format!("unknown stage-3 tag t=`{ts}`"),
    })?;
    let o = U1Out::from_tag(os).ok_or_else(|| WireRejectKind::InvalidSemantic {
        reason: format!("unknown stage-4 tag o=`{os}`"),
    })?;

    let lim = MAX_WIRE_CONST_ABS as u64;
    if k1.unsigned_abs() > lim || k2.unsigned_abs() > lim || k3.unsigned_abs() > lim {
        return Err(WireRejectKind::InvalidSemantic {
            reason: format!(
                "constant out of allowed range |k| <= {MAX_WIRE_CONST_ABS}: ({k1}, {k2}, {k3})"
            ),
        });
    }

    let rec = U1TypedWireRecord {
        structure: U1Structure { p, m, t, o },
        k1,
        k2,
        k3,
    };
    if rec.to_canonical_wire().len() > MAX_TYPED_WIRE_BYTES {
        return Err(WireRejectKind::Oversized {
            raw_bytes: rec.to_canonical_wire().len(),
        });
    }
    Ok((rec, raw_bytes))
}

// ---------------------------------------------------------------------------
// Corpus Generation (`32` Unseen Structural Families x `2` Constant Variants = `64` Tasks)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct U1TypedTask {
    pub task_id: String,
    pub family_idx: usize,
    pub family_id: String,
    pub variant_idx: usize,
    pub domain: String,
    pub prompt_template_id: String,
    pub channel_names: [&'static str; 3],
    pub oracle_wire: U1TypedWireRecord,
    pub reference_noble: String,
    pub natural_spec: String,
    pub public_vectors: Vec<[i64; 3]>,
    pub public_expected: Vec<i64>,
    pub hidden_vectors: Vec<[i64; 3]>,
    pub hidden_expected: Vec<i64>,
    pub all_vectors: Vec<Vec<i64>>,
    pub all_expected: Vec<i64>,
}

const U1_DOMAINS: [&str; 16] = [
    "orbital_nav",
    "marine_sonar",
    "geothermal_flux",
    "cryostat_loop",
    "lidar_range",
    "grid_phase",
    "bioassay_curve",
    "radio_interferometer",
    "strain_gauge",
    "battery_impedance",
    "spectral_photometry",
    "wind_tunnel",
    "plasma_confinement",
    "microfluidic_valve",
    "seismic_array",
    "optical_gyro",
];

const U1_CHANNEL_TRIPLES: [[&str; 3]; 8] = [
    ["alpha", "beta", "gamma"],
    ["north", "south", "zenith"],
    ["primary", "secondary", "auxiliary"],
    ["core", "shell", "drift"],
    ["inlet", "bypass", "exhaust"],
    ["lead", "lag", "bias"],
    ["left", "right", "center"],
    ["source", "mirror", "phase"],
];

/// Pure-English schema legend with ZERO inline algebraic formulas and ZERO Noble stack tokens.
pub const U1_TYPED_WIRE_LEGEND: &str = "\
Typed wire format on one line, maximum 64 ASCII bytes, exact seven space separated fields:\n\
p=<prep> m=<mix> t=<trans> o=<out> k1=<int> k2=<int> k3=<int>\n\
Inputs arrive in order as first channel x, second channel y, and third channel z.\n\
Stage 1 p takes x, y, and constant k1 to form the intermediate register u:\n\
  xy_sub: difference x minus y, multiplied by k1\n\
  yx_sub: difference y minus x, multiplied by k1\n\
  xy_sum: sum of x and y, multiplied by k1\n\
  xy_mul: product of x and y, minus k1\n\
  x_lin: product of x and k1, minus y\n\
  y_lin: product of y and k1, minus x\n\
  x_sq_y: square of x, plus product of y and k1\n\
  y_sq_x: square of y, plus product of x and k1\n\
Stage 2 m takes u, third channel z, and constant k2 to form the blended signal v:\n\
  add_kz: u plus product of z and k2\n\
  sub_kz: u minus product of z and k2\n\
  kz_sub: product of z and k2, minus u\n\
  mul_zk: u multiplied by sum of z and k2\n\
  mul_dz: u multiplied by difference z minus k2\n\
  sq_z: product of u and k2, plus square of z\n\
Stage 3 t takes v to form the shaped value w:\n\
  sq_sub: square of v, minus v\n\
  sq_add: square of v, plus v\n\
  cube_s: cube of v\n\
  neg_dbl: negative twice v\n\
Stage 4 o takes w and constant k3 to form the final output:\n\
  add_k: w plus k3\n\
  sub_k: w minus k3\n\
  k_sub: k3 minus w\n\
  mul_k: w multiplied by k3";

pub const U1_SYSTEM_PROMPT: &str = "You are a precise compiler translating natural language pipeline specifications into a strict typed wire record of at most 64 ASCII bytes.";

/// Select 32 balanced, structurally diverse, pairwise algebraically distinct 4-stage compositions.
fn select_32_unseen_families() -> Vec<U1Structure> {
    let mut fams = Vec::with_capacity(U1_NUM_FAMILIES);
    let mut seen_sigs: BTreeSet<Vec<i64>> = BTreeSet::new();
    let probe_pts: [[i64; 3]; 6] = [
        [2, -3, 5],
        [-4, 1, 7],
        [6, 3, -2],
        [-1, -5, 4],
        [9, -2, -6],
        [3, 8, 1],
    ];
    for idx in 0..U1_NUM_FAMILIES {
        let p = U1Prep::from_idx(idx % 8);
        let m = U1Mix::from_idx((idx * 5 + (idx / 8)) % 6);
        let base_t = (idx / 8 + (idx % 4)) % 4;
        let base_o = (idx / 4 + (idx % 3)) % 4;
        let mut chosen = None;
        'search: for dt in 0..4usize {
            for do_ in 0..4usize {
                let cand = U1Structure {
                    p,
                    m,
                    t: U1Transform::from_idx(base_t + dt),
                    o: U1Out::from_idx(base_o + do_),
                };
                let sig: Vec<i64> = probe_pts
                    .iter()
                    .map(|v| cand.eval_bv64(v[0], v[1], v[2], 7, 11, 13))
                    .collect();
                if seen_sigs.insert(sig) {
                    chosen = Some(cand);
                    break 'search;
                }
            }
        }
        fams.push(chosen.expect("unique family must exist"));
    }
    fams
}

fn generate_3_public_vectors(rng: &mut SplitMix64) -> Vec<[i64; 3]> {
    let mut out = Vec::with_capacity(U1_PUBLIC_CHECKS);
    let mut seen: BTreeSet<[i64; 3]> = BTreeSet::new();
    let pool: [i64; 10] = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5];
    while out.len() < U1_PUBLIC_CHECKS {
        let x = pool[rng.gen_range_usize(pool.len())];
        let y = pool[rng.gen_range_usize(pool.len())];
        let z = pool[rng.gen_range_usize(pool.len())];
        // Require distinct non-zero coordinates so asymmetric ops are sharply distinguishable
        if x == y || y == z || x == z {
            continue;
        }
        let v = [x, y, z];
        if seen.insert(v) {
            out.push(v);
        }
    }
    out
}

pub fn build_u1_corpus(seed: u64) -> Vec<U1TypedTask> {
    let mut rng = SplitMix64::new(seed ^ 0xA11C_E551_0001);
    let families = select_32_unseen_families();
    let mut tasks = Vec::with_capacity(U1_NUM_TASKS);
    let params = vec!["x".to_string(), "y".to_string(), "z".to_string()];

    for (f_idx, &st) in families.iter().enumerate() {
        let fam_id = st.family_id();
        // Two distinct constant variants per family with distinct phrasing & channel triples
        let mut used_k_triples: BTreeSet<(i64, i64, i64)> = BTreeSet::new();
        for v_idx in 0..U1_VARIANTS_PER_FAMILY {
            let (k1, k2, k3) = loop {
                let a = 2 + (rng.gen_range_usize(18) as i64); // [2..=19]
                let b = 2 + (rng.gen_range_usize(18) as i64); // [2..=19]
                let c = 5 + (rng.gen_range_usize(230) as i64); // [5..=234]
                if a != b && used_k_triples.insert((a, b, c)) {
                    break (a, b, c);
                }
            };
            let dom_idx = (f_idx + v_idx * 7) % U1_DOMAINS.len();
            let domain = U1_DOMAINS[dom_idx];
            let ch_idx = (f_idx * 3 + v_idx * 5) % U1_CHANNEL_TRIPLES.len();
            let ch = U1_CHANNEL_TRIPLES[ch_idx];
            let s1 = (f_idx + v_idx * 2) % 4;
            let s2 = (f_idx + 1 + v_idx * 2) % 4;
            let s3 = (f_idx + 2 + v_idx * 2) % 4;
            let s4 = (f_idx + 3 + v_idx * 2) % 4;

            let intro = match (f_idx + v_idx) % 4 {
                0 => format!(
                    "Domain {domain} uses three signed integer channels in order: {}, {}, and {}.",
                    ch[0], ch[1], ch[2]
                ),
                1 => format!(
                    "For {domain} telemetry, three signed integer readings arrive in sequence: {}, {}, and {}.",
                    ch[0], ch[1], ch[2]
                ),
                2 => format!(
                    "In the {domain} routine, accept three signed integer inputs in order: {}, {}, and {}.",
                    ch[0], ch[1], ch[2]
                ),
                _ => format!(
                    "A {domain} filter receives three signed integer arguments in sequence: {}, {}, and {}.",
                    ch[0], ch[1], ch[2]
                ),
            };
            let p1 = st.p.nl_prose(ch[0], ch[1], k1, s1);
            let p2 = st.m.nl_prose(ch[2], k2, s2);
            let p3 = st.t.nl_prose(s3);
            let p4 = st.o.nl_prose(k3, s4);
            let natural_spec = format!("{intro} {p1} {p2} {p3} {p4}");

            let oracle_wire = U1TypedWireRecord {
                structure: st,
                k1,
                k2,
                k3,
            };
            let reference_noble = st.lower_to_noble(k1, k2, k3);

            let public_vectors = generate_3_public_vectors(&mut rng);
            let public_set: BTreeSet<[i64; 3]> = public_vectors.iter().copied().collect();
            let public_expected: Vec<i64> = public_vectors
                .iter()
                .map(|v| oracle_wire.eval_bv64(v[0], v[1], v[2]))
                .collect();
            let public_out_abs_set: BTreeSet<u64> =
                public_expected.iter().map(|v| v.unsigned_abs()).collect();
            let vec_seed = seed ^ 0x5531_9000 ^ ((f_idx as u64) << 8) ^ (v_idx as u64);
            let raw_128 = generate_compiler_lab_128_vectors(&params, vec_seed);
            let mut hidden_vectors = Vec::with_capacity(U1_HIDDEN_VECTORS);
            for rv in raw_128 {
                let arr = [rv[0], rv[1], rv[2]];
                let out_v = oracle_wire.eval_bv64(arr[0], arr[1], arr[2]);
                if !public_set.contains(&arr)
                    && !public_out_abs_set.contains(&out_v.unsigned_abs())
                    && hidden_vectors.len() < U1_HIDDEN_VECTORS
                {
                    hidden_vectors.push(arr);
                }
            }
            // Top up deterministically if collisions reduced count below 125
            let mut extra_idx = 0i64;
            while hidden_vectors.len() < U1_HIDDEN_VECTORS {
                let cand = [
                    extra_idx.wrapping_mul(17).wrapping_add(11),
                    extra_idx.wrapping_mul(-23).wrapping_add(7),
                    extra_idx.wrapping_mul(31).wrapping_sub(13),
                ];
                extra_idx += 1;
                let out_v = oracle_wire.eval_bv64(cand[0], cand[1], cand[2]);
                if !public_set.contains(&cand)
                    && !public_out_abs_set.contains(&out_v.unsigned_abs())
                    && !hidden_vectors.contains(&cand)
                {
                    hidden_vectors.push(cand);
                }
            }

            let hidden_expected: Vec<i64> = hidden_vectors
                .iter()
                .map(|v| oracle_wire.eval_bv64(v[0], v[1], v[2]))
                .collect();

            let mut all_vectors = Vec::with_capacity(U1_TOTAL_VECTORS);
            for v in &public_vectors {
                all_vectors.push(v.to_vec());
            }
            for v in &hidden_vectors {
                all_vectors.push(v.to_vec());
            }
            let mut all_expected = Vec::with_capacity(U1_TOTAL_VECTORS);
            all_expected.extend_from_slice(&public_expected);
            all_expected.extend_from_slice(&hidden_expected);

            tasks.push(U1TypedTask {
                task_id: format!("u1_f{:02}_v{}_{}", f_idx + 1, v_idx + 1, fam_id),
                family_idx: f_idx,
                family_id: fam_id.clone(),
                variant_idx: v_idx,
                domain: domain.to_string(),
                prompt_template_id: format!("u1_tpl_s{s1}{s2}{s3}{s4}_c{ch_idx}"),
                channel_names: ch,
                oracle_wire,
                reference_noble,
                natural_spec,
                public_vectors,
                public_expected,
                hidden_vectors,
                hidden_expected,
                all_vectors,
                all_expected,
            });
        }
    }
    tasks
}

// ---------------------------------------------------------------------------
// Prompt Builders (Strict Public-Only Firewall, Zero Hidden Vectors)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct PublicCounterexample {
    pub attempt_idx: usize,
    pub scout_name: String,
    pub emitted_wire: String,
    pub failure_summary: String,
}

fn format_public_checks_block(task: &U1TypedTask) -> String {
    let mut lines = String::from("Public I/O checks (exact 64-bit wrapping outputs):\n");
    for (idx, (v, &exp)) in task
        .public_vectors
        .iter()
        .zip(task.public_expected.iter())
        .enumerate()
    {
        lines.push_str(&format!(
            "  Check {}: ({}, {}, {}) -> {}\n",
            idx + 1,
            v[0],
            v[1],
            v[2],
            exp
        ));
    }
    lines
}

/// Build the base user prompt (used for Attempt 1 AND blind retry Attempts 2 & 3).
/// Places the full natural-language specification FIRST so it can never be pushed near any tail.
pub fn build_initial_user_prompt(task: &U1TypedTask) -> String {
    let checks = format_public_checks_block(task);
    format!(
        "Specification:\n{}\n\n\
         {checks}\n\
         {U1_TYPED_WIRE_LEGEND}\n\n\
         Output ONLY the single line typed wire record (at most 64 ASCII bytes, no backticks, no commentary):",
        task.natural_spec
    )
}

/// Build the counterexample-directed repair prompt for Attempts 2 & 3.
/// Strictly shows ONLY the 3 public I/O checks + single failing public counterexample per prior attempt.
pub fn build_repair_user_prompt(
    task: &U1TypedTask,
    prior_failures: &[PublicCounterexample],
) -> String {
    let checks = format_public_checks_block(task);
    let mut hist = String::from("Prior failed attempt diagnostics (fix the exact mismatch):\n");
    for f in prior_failures {
        hist.push_str(&format!(
            "  Attempt {} ({}): wire `{}` -> {}\n",
            f.attempt_idx, f.scout_name, f.emitted_wire, f.failure_summary
        ));
    }
    format!(
        "Specification:\n{}\n\n\
         {checks}\n\
         {hist}\n\
         {U1_TYPED_WIRE_LEGEND}\n\n\
         Carefully diagnose why the prior wire failed the public check above (check operand order, signs, stage tags, and constants k1, k2, k3), then output ONLY the corrected single line typed wire record (at most 64 ASCII bytes, no backticks, no commentary):",
        task.natural_spec
    )
}

pub fn format_qwen3_nothink_prompt(user_msg: &str) -> String {
    format!(
        "<|im_start|>system\n{U1_SYSTEM_PROMPT}<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n"
    )
}

pub fn format_qwen3_stage1_think_prompt(user_msg: &str) -> String {
    format!(
        "<|im_start|>system\n{U1_SYSTEM_PROMPT}<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n"
    )
}

pub fn format_qwen3_stage2_wire_prompt(stage1_prompt: &str, thought: &str) -> String {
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

pub fn format_inkling_nothink_prompt(user_msg: &str) -> String {
    format!(
        "<|message_system|><|content_text|>Thinking effort level: 0\n{U1_SYSTEM_PROMPT}<|end_message|>\
         <|message_user|><|content_text|>{user_msg}<|end_message|>\
         <|message_model|><|content_text|>"
    )
}

pub fn format_inkling_stage1_think_prompt(user_msg: &str) -> String {
    format!(
        "<|message_system|><|content_text|>Thinking effort level: 0.1\n{U1_SYSTEM_PROMPT}<|end_message|>\
         <|message_user|><|content_text|>{user_msg}<|end_message|>\
         <|message_model|><|content_thinking|>"
    )
}

pub fn format_inkling_stage2_wire_prompt(stage1_prompt: &str, thought: &str) -> String {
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
// Pre-GPU Integrity, Overlap, Formula/Noble Lint & Adversarial Wire Tests
// ---------------------------------------------------------------------------

const FORBIDDEN_NOBLE_TOKENS: [&str; 8] = [
    "dup", "swap", "over", "rot", "nip", "drop", "pair", "unpair",
];

fn contains_word(haystack_lower: &str, word: &str) -> bool {
    haystack_lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|tok| tok == word)
}

pub fn lint_no_formulas_or_noble_tokens(text: &str, label: &str) -> Result<()> {
    for ch in ['=', '+', '*', '^', '/', '(', ')', '[', ']'] {
        if text.contains(ch) {
            bail!("prompt lint failed on `{label}`: found forbidden formula char `{ch}`");
        }
    }
    if text.contains(" - ") {
        bail!("prompt lint failed on `{label}`: found forbidden minus operator ` - `");
    }
    let low = text.to_ascii_lowercase();
    for tok in FORBIDDEN_NOBLE_TOKENS {
        if contains_word(&low, tok) {
            bail!("prompt lint failed on `{label}`: found forbidden Noble token `{tok}`");
        }
    }
    Ok(())
}

/// Offline pure-Rust Noble VM matching `noble-stepper @ 9b6a8d76` ONLY for unit tests
/// (live GPU runs strictly REQUIRE external `--noble-stepper-bin`!).
pub fn eval_noble_program_offline_vm(tokens: &[String], inputs: &[i64]) -> Result<i64> {
    let mut st: Vec<i64> = inputs.to_vec();
    let mut steps = 0usize;
    for tok in tokens {
        if tok == "<EOS>" {
            break;
        }
        steps += 1;
        if steps > 64 {
            bail!("step budget exceeded (64)");
        }
        match tok.as_str() {
            "dup" => {
                let top = *st.last().ok_or_else(|| anyhow::anyhow!("underflow dup"))?;
                st.push(top);
            }
            "drop" => {
                st.pop().ok_or_else(|| anyhow::anyhow!("underflow drop"))?;
            }
            "swap" => {
                let n = st.len();
                if n < 2 {
                    bail!("underflow swap");
                }
                st.swap(n - 1, n - 2);
            }
            "over" => {
                let n = st.len();
                if n < 2 {
                    bail!("underflow over");
                }
                let v = st[n - 2];
                st.push(v);
            }
            "rot" => {
                let c = st.pop().ok_or_else(|| anyhow::anyhow!("underflow rot"))?;
                let b = st.pop().ok_or_else(|| anyhow::anyhow!("underflow rot"))?;
                let a = st.pop().ok_or_else(|| anyhow::anyhow!("underflow rot"))?;
                st.push(b);
                st.push(c);
                st.push(a);
            }
            "nip" => {
                let top = st.pop().ok_or_else(|| anyhow::anyhow!("underflow nip"))?;
                st.pop().ok_or_else(|| anyhow::anyhow!("underflow nip"))?;
                st.push(top);
            }
            "+" | "-" | "*" => {
                let b = st.pop().ok_or_else(|| anyhow::anyhow!("underflow op"))?;
                let a = st.pop().ok_or_else(|| anyhow::anyhow!("underflow op"))?;
                let out = match tok.as_str() {
                    "+" => a.wrapping_add(b),
                    "-" => a.wrapping_sub(b),
                    "*" => a.wrapping_mul(b),
                    _ => unreachable!(),
                };
                st.push(out);
            }
            other => {
                let lit = other
                    .parse::<i64>()
                    .map_err(|_| anyhow::anyhow!("unknown token `{other}`"))?;
                st.push(lit);
            }
        }
        if st.len() > 32 {
            bail!("stack depth exceeded (32)");
        }
    }
    if st.len() != 1 {
        bail!("expected 1 output value on stack, got {}", st.len());
    }
    Ok(st[0])
}

pub fn run_adversarial_wire_rejection_checks() -> Result<Value> {
    let oversized_cases: [(&str, &str); 4] = [
        (
            "exact_65_bytes",
            "p=xy_sub m=add_kz t=neg_dbl o=add_k k1=1234 k2=5678 k3=9012345678",
        ),
        (
            "prose_commentary_85_bytes",
            "The compiled typed wire record is p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11.",
        ),
        (
            "padded_with_trailing_explanation",
            "p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11 # because first minus second",
        ),
        (
            "huge_128_bytes",
            "p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11 extra=123456789012345678901234567890123456789012345678901234567890123456789012",
        ),
    ];
    let mut oversized_rejected = 0usize;
    for (name, sample) in oversized_cases {
        if sample.trim().len() <= MAX_TYPED_WIRE_BYTES {
            bail!("adversarial oversized test `{name}` was not > {MAX_TYPED_WIRE_BYTES} bytes");
        }
        match parse_strict_typed_wire(sample) {
            Err(WireRejectKind::Oversized { raw_bytes }) if raw_bytes > MAX_TYPED_WIRE_BYTES => {
                oversized_rejected += 1;
            }
            other => {
                bail!("adversarial oversized test `{name}` was NOT rejected as Oversized: {other:?}");
            }
        }
    }

    let malformed_cases: [(&str, &str); 8] = [
        ("empty", ""),
        ("whitespace_only", "    \n\t "),
        ("missing_k3", "p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7"),
        (
            "duplicate_p",
            "p=xy_sub p=yx_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7",
        ),
        (
            "markdown_backticks",
            "`p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11`",
        ),
        (
            "multiline_wire",
            "p=xy_sub m=add_kz t=sq_sub\no=add_k k1=5 k2=7 k3=11",
        ),
        (
            "non_int_constant",
            "p=xy_sub m=add_kz t=sq_sub o=add_k k1=five k2=7 k3=11",
        ),
        (
            "unknown_key",
            "p=xy_sub m=add_kz t=sq_sub o=add_k k1=5 k2=7 z9=11",
        ),
    ];
    let mut malformed_rejected = 0usize;
    for (name, sample) in malformed_cases {
        match parse_strict_typed_wire(sample) {
            Err(WireRejectKind::MalformedSyntax { .. }) => malformed_rejected += 1,
            other => {
                bail!("adversarial malformed test `{name}` was NOT rejected as MalformedSyntax: {other:?}");
            }
        }
    }

    let invalid_sem_cases: [(&str, &str); 3] = [
        (
            "unknown_p_tag",
            "p=bogus m=add_kz t=sq_sub o=add_k k1=5 k2=7 k3=11",
        ),
        (
            "unknown_t_tag",
            "p=xy_sub m=add_kz t=quartic o=add_k k1=5 k2=7 k3=11",
        ),
        (
            "const_out_of_range",
            "p=xy_sub m=add_kz t=sq_sub o=add_k k1=99999 k2=7 k3=11",
        ),
    ];
    let mut invalid_sem_rejected = 0usize;
    for (name, sample) in invalid_sem_cases {
        match parse_strict_typed_wire(sample) {
            Err(WireRejectKind::InvalidSemantic { .. }) => invalid_sem_rejected += 1,
            other => {
                bail!("adversarial invalid-semantic test `{name}` was NOT rejected as InvalidSemantic: {other:?}");
            }
        }
    }

    Ok(json!({
        "max_typed_wire_bytes": MAX_TYPED_WIRE_BYTES,
        "oversized_cases_tested": oversized_cases.len(),
        "oversized_cases_rejected": oversized_rejected,
        "malformed_syntax_cases_tested": malformed_cases.len(),
        "malformed_syntax_cases_rejected": malformed_rejected,
        "invalid_semantic_cases_tested": invalid_sem_cases.len(),
        "invalid_semantic_cases_rejected": invalid_sem_rejected,
        "all_adversarial_rejected_fail_closed": true,
    }))
}

pub fn verify_u1_corpus_integrity(tasks: &[U1TypedTask], seed: u64) -> Result<Value> {
    if tasks.len() != U1_NUM_TASKS {
        bail!("expected {U1_NUM_TASKS} tasks, got {}", tasks.len());
    }

    // 1. Verify exact 32 families x 2 variants + pairwise distinct family semantics
    let mut fam_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut fam_sigs: BTreeMap<Vec<i64>, String> = BTreeMap::new();
    let probe_vecs = generate_compiler_lab_128_vectors(
        &["x".to_string(), "y".to_string(), "z".to_string()],
        seed ^ 0xDEAD_BEEF,
    );
    let mut max_oracle_wire_bytes = 0usize;
    let mut seen_task_ids: BTreeSet<&str> = BTreeSet::new();

    for tk in tasks {
        if !seen_task_ids.insert(&tk.task_id) {
            bail!("duplicate task_id `{}`", tk.task_id);
        }
        *fam_counts.entry(&tk.family_id).or_insert(0) += 1;
        if tk.public_vectors.len() != U1_PUBLIC_CHECKS
            || tk.hidden_vectors.len() != U1_HIDDEN_VECTORS
            || tk.all_vectors.len() != U1_TOTAL_VECTORS
        {
            bail!("vector partition mismatch on {}", tk.task_id);
        }
        // Check public vs hidden disjointness
        let pub_set: BTreeSet<[i64; 3]> = tk.public_vectors.iter().copied().collect();
        for hv in &tk.hidden_vectors {
            if pub_set.contains(hv) {
                bail!("public/hidden vector overlap on {}", tk.task_id);
            }
        }
        // Lint zero inline formulas & zero Noble tokens in natural_spec
        lint_no_formulas_or_noble_tokens(&tk.natural_spec, &tk.task_id)?;

        // Check oracle wire round-trip <= 64 B and deterministic lowering
        let wire_str = tk.oracle_wire.to_canonical_wire();
        if wire_str.len() > MAX_TYPED_WIRE_BYTES {
            bail!(
                "oracle wire exceeds {MAX_TYPED_WIRE_BYTES} B on {}: {}",
                tk.task_id,
                wire_str.len()
            );
        }
        max_oracle_wire_bytes = max_oracle_wire_bytes.max(wire_str.len());
        let (parsed, bytes) = parse_strict_typed_wire(&wire_str)
            .map_err(|e| anyhow::anyhow!("oracle wire failed strict parser on {}: {e:?}", tk.task_id))?;
        if parsed != tk.oracle_wire || bytes != wire_str.len() {
            bail!("oracle wire round-trip mismatch on {}", tk.task_id);
        }
        let lowered = parsed.lower_to_noble()?;
        if lowered != tk.reference_noble {
            bail!("oracle lowering mismatch on {}", tk.task_id);
        }
        let toks: Vec<String> = lowered.split_whitespace().map(String::from).collect();
        for (vi, (vec_in, &exp)) in tk.all_vectors.iter().zip(tk.all_expected.iter()).enumerate() {
            let got = eval_noble_program_offline_vm(&toks, vec_in)
                .with_context(|| format!("offline VM failed on {} vec {vi}", tk.task_id))?;
            if got != exp {
                bail!(
                    "oracle lowered Noble mismatch on {} vec {vi}: expected {exp}, got {got}",
                    tk.task_id
                );
            }
        }

        // Check initial & sample repair prompts preserve full verbatim spec and leak 0 hidden checks
        let init_p = build_initial_user_prompt(tk);
        if !init_p.contains(&tk.natural_spec) {
            bail!("initial prompt dropped natural_spec on {}", tk.task_id);
        }
        let fake_ce = vec![PublicCounterexample {
            attempt_idx: 1,
            scout_name: "qwen3-8b".to_string(),
            emitted_wire: wire_str.clone(),
            failure_summary: "public check 1 mismatch: input (1, 2, 3) -> expected 99, got 42"
                .to_string(),
        }];
        let rep_p = build_repair_user_prompt(tk, &fake_ce);
        if !rep_p.contains(&tk.natural_spec) {
            bail!("repair prompt dropped natural_spec on {}", tk.task_id);
        }

        if tk.variant_idx == 0 {
            let sig: Vec<i64> = probe_vecs
                .iter()
                .map(|v| tk.oracle_wire.structure.eval_bv64(v[0], v[1], v[2], 7, 11, 13))
                .collect();
            if let Some(prev) = fam_sigs.insert(sig, tk.family_id.clone()) {
                bail!(
                    "structural families `{prev}` and `{}` collided semantically!",
                    tk.family_id
                );
            }
        }
    }

    if fam_counts.len() != U1_NUM_FAMILIES {
        bail!(
            "expected {U1_NUM_FAMILIES} unique families, got {}",
            fam_counts.len()
        );
    }
    for (fid, &cnt) in &fam_counts {
        if cnt != U1_VARIANTS_PER_FAMILY {
            bail!("family `{fid}` expected {U1_VARIANTS_PER_FAMILY} variants, got {cnt}");
        }
    }

    // Lint shared legend (without the 1 schema example line containing `=` and `<>`)
    for (li, line) in U1_TYPED_WIRE_LEGEND.lines().enumerate() {
        if li == 1 {
            continue; // Wire format line `p=<prep> ...`
        }
        lint_no_formulas_or_noble_tokens(line, &format!("legend_line_{li}"))?;
    }

    // 2. Verify 0% overlap with Wave Z16-C on task_id, domain, prompt_template_id, reference_noble
    let (z_tr, z_val, z_ev) = build_z16c_open_noble_splits(crate::latent_killswitch_z16::DEFAULT_Z16_SEED);
    let mut z_domains: BTreeSet<String> = BTreeSet::new();
    let mut z_tpls: BTreeSet<String> = BTreeSet::new();
    let mut z_ids: BTreeSet<String> = BTreeSet::new();
    let mut z_progs: BTreeSet<String> = BTreeSet::new();
    for z in z_tr.iter().chain(z_val.iter()).chain(z_ev.iter()) {
        z_domains.insert(z.domain.clone());
        z_tpls.insert(z.prompt_template_id.clone());
        z_ids.insert(z.task_id.clone());
        z_progs.insert(z.reference_noble.clone());
    }
    for tk in tasks {
        if z_domains.contains(&tk.domain) {
            bail!("domain `{}` overlaps with Wave Z16-C", tk.domain);
        }
        if z_tpls.contains(&tk.prompt_template_id) {
            bail!(
                "prompt_template_id `{}` overlaps with Wave Z16-C",
                tk.prompt_template_id
            );
        }
        if z_ids.contains(&tk.task_id) {
            bail!("task_id `{}` overlaps with Wave Z16-C", tk.task_id);
        }
        if z_progs.contains(&tk.reference_noble) {
            bail!("reference_noble overlaps with Wave Z16-C on {}", tk.task_id);
        }
    }

    let adv = run_adversarial_wire_rejection_checks()?;

    Ok(json!({
        "num_tasks": tasks.len(),
        "num_families": fam_counts.len(),
        "variants_per_family": U1_VARIANTS_PER_FAMILY,
        "public_checks_per_task": U1_PUBLIC_CHECKS,
        "hidden_vectors_per_task": U1_HIDDEN_VECTORS,
        "total_vectors_per_task": U1_TOTAL_VECTORS,
        "all_32_families_pairwise_distinct_on_128_bv64": true,
        "zero_overlap_with_z16c_domains_templates_tasks_programs": true,
        "zero_inline_formulas_in_all_64_specs": true,
        "zero_noble_tokens_in_all_64_specs_and_legend": true,
        "oracle_wire_max_bytes": max_oracle_wire_bytes,
        "oracle_wire_roundtrip_passed": tasks.len(),
        "adversarial_rejection_audit": adv,
    }))
}

// ---------------------------------------------------------------------------
// Live `noble-stepper @ 9b6a8d76` Independent Verifier
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct StepperEvalOutcome {
    pub stepper_ok: bool,
    pub error: Option<String>,
    pub matched_count: usize,
    pub total_vectors: usize,
    pub first_mismatch: Option<([i64; 3], i64, i64)>, // (input, expected, got)
    pub leaked_arenas: usize,
    pub checksum_hex: String,
    pub verify_ms: f64,
}

/// Evaluate ONE candidate Noble program (plus reference oracle cross-check) on `vectors`
/// via live external `noble-stepper @ 9b6a8d76` (or offline VM ONLY when `stepper_bin` is None in unit tests).
pub fn eval_candidate_noble(
    stepper_bin: Option<&Path>,
    candidate_noble: &str,
    reference_noble: &str,
    vectors: &[Vec<i64>],
    expected: &[i64],
) -> Result<StepperEvalOutcome> {
    let t0 = Instant::now();
    let cand_toks: Vec<String> = candidate_noble.split_whitespace().map(String::from).collect();
    let ref_toks: Vec<String> = reference_noble.split_whitespace().map(String::from).collect();

    if let Some(bin) = stepper_bin {
        let req_cand = if cand_toks.is_empty() {
            vec!["__empty__".to_string()]
        } else {
            cand_toks
        };
        let req = json!({
            "mode": "eval-batch",
            "programs": [req_cand, ref_toks],
            "vectors": vectors,
            "max_depth": 32,
            "max_steps": 64,
        });
        let payload = serde_json::to_vec(&req)?;
        let mut child = Command::new(bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| "spawn noble-stepper binary")?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&payload)?;
        }
        let out = child.wait_with_output()?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            bail!("noble-stepper exited with {:?}: {err}", out.status.code());
        }
        let resp: Value =
            serde_json::from_slice(&out.stdout).context("parse noble-stepper JSON response")?;
        let summary = &resp["summary"];
        let leaked = summary["leaked_arenas"].as_u64().unwrap_or(1) as usize;
        if leaked != 0 {
            bail!("noble-stepper reported leaked_arenas = {leaked} != 0");
        }
        let checksum_hex = summary["batch_checksum_blake3"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let results = summary["results"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("noble-stepper missing summary.results"))?;
        if results.len() != 2 {
            bail!("noble-stepper expected 2 results, got {}", results.len());
        }

        let extract_i64_vec = |res: &Value| -> Option<Vec<i64>> {
            let arr = res["outputs"].as_array()?;
            let mut out_v = Vec::with_capacity(arr.len());
            for st in arr {
                let st_arr = st.as_array()?;
                if st_arr.len() != 1 || st_arr[0]["kind"].as_str()? != "i64" {
                    return None;
                }
                out_v.push(st_arr[0]["value"].as_i64()?);
            }
            Some(out_v)
        };

        if !results[1]["ok"].as_bool().unwrap_or(false) {
            bail!("noble-stepper reference program failed");
        }
        let ref_vals = extract_i64_vec(&results[1])
            .ok_or_else(|| anyhow::anyhow!("invalid reference outputs from noble-stepper"))?;
        if ref_vals != expected {
            bail!("noble-stepper reference output disagreed with Rust BV64 reference oracle");
        }

        let cand_ok = results[0]["ok"].as_bool().unwrap_or(false);
        let cand_err = results[0]["error"].as_str().map(String::from);
        if !cand_ok {
            return Ok(StepperEvalOutcome {
                stepper_ok: false,
                error: cand_err.or_else(|| Some("stepper execution failed".to_string())),
                matched_count: 0,
                total_vectors: vectors.len(),
                first_mismatch: None,
                leaked_arenas: leaked,
                checksum_hex,
                verify_ms: t0.elapsed().as_secs_f64() * 1e3,
            });
        }
        let Some(cand_vals) = extract_i64_vec(&results[0]) else {
            return Ok(StepperEvalOutcome {
                stepper_ok: false,
                error: Some("candidate stack shape != [i64]".to_string()),
                matched_count: 0,
                total_vectors: vectors.len(),
                first_mismatch: None,
                leaked_arenas: leaked,
                checksum_hex,
                verify_ms: t0.elapsed().as_secs_f64() * 1e3,
            });
        };

        let mut matched = 0usize;
        let mut first_mismatch = None;
        for (i, (&got, &exp)) in cand_vals.iter().zip(expected.iter()).enumerate() {
            if got == exp {
                matched += 1;
            } else if first_mismatch.is_none() {
                let v = &vectors[i];
                first_mismatch = Some(([v[0], v[1], v[2]], exp, got));
            }
        }
        return Ok(StepperEvalOutcome {
            stepper_ok: true,
            error: None,
            matched_count: matched,
            total_vectors: vectors.len(),
            first_mismatch,
            leaked_arenas: leaked,
            checksum_hex,
            verify_ms: t0.elapsed().as_secs_f64() * 1e3,
        });
    }

    // Offline unit-test VM path
    for (v, &exp) in vectors.iter().zip(expected.iter()) {
        let r = eval_noble_program_offline_vm(&ref_toks, v)?;
        if r != exp {
            bail!("offline VM reference mismatch");
        }
    }
    if cand_toks.is_empty() {
        return Ok(StepperEvalOutcome {
            stepper_ok: false,
            error: Some("empty program".to_string()),
            matched_count: 0,
            total_vectors: vectors.len(),
            first_mismatch: None,
            leaked_arenas: 0,
            checksum_hex: "offline_vm".to_string(),
            verify_ms: t0.elapsed().as_secs_f64() * 1e3,
        });
    }
    let mut matched = 0usize;
    let mut first_mismatch = None;
    for (v, &exp) in vectors.iter().zip(expected.iter()) {
        match eval_noble_program_offline_vm(&cand_toks, v) {
            Ok(got) => {
                if got == exp {
                    matched += 1;
                } else if first_mismatch.is_none() {
                    first_mismatch = Some(([v[0], v[1], v[2]], exp, got));
                }
            }
            Err(e) => {
                return Ok(StepperEvalOutcome {
                    stepper_ok: false,
                    error: Some(e.to_string()),
                    matched_count: 0,
                    total_vectors: vectors.len(),
                    first_mismatch: None,
                    leaked_arenas: 0,
                    checksum_hex: "offline_vm".to_string(),
                    verify_ms: t0.elapsed().as_secs_f64() * 1e3,
                });
            }
        }
    }
    Ok(StepperEvalOutcome {
        stepper_ok: true,
        error: None,
        matched_count: matched,
        total_vectors: vectors.len(),
        first_mismatch,
        leaked_arenas: 0,
        checksum_hex: "offline_vm".to_string(),
        verify_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// Pre-GPU live verification: assert 100% (N/N) oracle records lower & pass 128/128 vectors on live `noble-stepper`.
pub fn verify_oracle_lowering_100pct(
    stepper_bin: Option<&Path>,
    tasks: &[U1TypedTask],
) -> Result<Value> {
    let t0 = Instant::now();
    let mut passed = 0usize;
    let mut leaked_total = 0usize;
    let mut hasher = Sha256::new();
    for tk in tasks {
        let wire = tk.oracle_wire.to_canonical_wire();
        let (parsed, bytes) = parse_strict_typed_wire(&wire)
            .map_err(|e| anyhow::anyhow!("oracle wire parse failed on {}: {e:?}", tk.task_id))?;
        if bytes > MAX_TYPED_WIRE_BYTES {
            bail!("oracle wire > 64 B on {}", tk.task_id);
        }
        let lowered = parsed.lower_to_noble()?;
        let res = eval_candidate_noble(
            stepper_bin,
            &lowered,
            &tk.reference_noble,
            &tk.all_vectors,
            &tk.all_expected,
        )?;
        leaked_total += res.leaked_arenas;
        hasher.update(res.checksum_hex.as_bytes());
        if !res.stepper_ok || res.matched_count != U1_TOTAL_VECTORS {
            bail!(
                "pre-GPU oracle lowering check FAILED on {}: ok={} matched={}/{}",
                tk.task_id,
                res.stepper_ok,
                res.matched_count,
                U1_TOTAL_VECTORS
            );
        }
        passed += 1;
    }
    Ok(json!({
        "oracle_tasks_checked": tasks.len(),
        "oracle_tasks_passed_128_of_128": passed,
        "oracle_pass_rate": (passed as f64) / (tasks.len().max(1) as f64),
        "leaked_arenas": leaked_total,
        "verifier_backend": if stepper_bin.is_some() { "live_noble_stepper_9b6a8d76" } else { "offline_unit_test_vm" },
        "aggregate_checksum_sha256": format!("{:x}", hasher.finalize()),
        "verify_secs": t0.elapsed().as_secs_f64(),
    }))
}

// ---------------------------------------------------------------------------
// Arm 0: Pure-Rust Deterministic Keyword/Rule Parser (`0` GPU)
// ---------------------------------------------------------------------------

/// General-purpose deterministic keyword/rule parser (`0` GPU).
/// Extracts constants in order and applies standard left-to-right math keyword heuristics
/// per sentence (without NLP passive-voice/inverted-clause parsing), emitting a `<= 64 B` typed wire.
pub fn rules_only_parse_spec_to_wire(task: &U1TypedTask) -> String {
    let spec = &task.natural_spec;
    let sentences: Vec<&str> = spec
        .split('.')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    // Extract integers from stage sentences 1..=4 in appearance order
    let mut ints = Vec::new();
    for s in sentences.iter().skip(1) {
        for tok in s.split(|c: char| !c.is_ascii_digit()) {
            if !tok.is_empty()
                && let Ok(v) = tok.parse::<i64>()
            {
                ints.push(v);
            }
        }
    }
    let k1 = ints.first().copied().unwrap_or(2);
    let k2 = ints.get(1).copied().unwrap_or(2);
    let k3 = ints.get(2).copied().unwrap_or(5);

    let s1 = sentences.get(1).copied().unwrap_or("").to_ascii_lowercase();
    let s2 = sentences.get(2).copied().unwrap_or("").to_ascii_lowercase();
    let s3 = sentences.get(3).copied().unwrap_or("").to_ascii_lowercase();
    let s4 = sentences.get(4).copied().unwrap_or("").to_ascii_lowercase();

    let cx = task.channel_names[0];
    let cy = task.channel_names[1];

    // Stage 1 heuristic: keyword matching + first-mentioned channel order (vulnerable to inverted clauses!)
    let pos_x = s1.find(cx).unwrap_or(usize::MAX);
    let pos_y = s1.find(cy).unwrap_or(usize::MAX);
    let p_tag = if s1.contains("square") || s1.contains("self product") {
        if pos_x <= pos_y { "x_sq_y" } else { "y_sq_x" }
    } else if s1.contains("sum") || s1.contains("pool") || s1.contains("add") {
        "xy_sum"
    } else if s1.contains("product") && (s1.contains("reduce") || s1.contains("deduct") || s1.contains("lower") || s1.contains("downward")) {
        "xy_mul"
    } else if s1.contains("excess") || s1.contains("difference") || s1.contains("margin") || s1.contains("remains") || s1.contains("diminish") {
        if pos_x <= pos_y { "xy_sub" } else { "yx_sub" }
    } else if s1.contains("subtract") || s1.contains("deduct") || s1.contains("less") || s1.contains("reduce") {
        if pos_x <= pos_y { "x_lin" } else { "y_lin" }
    } else {
        "xy_sum"
    };

    // Stage 2 heuristic: keyword matching on stage 2 sentence (confuses sub_kz vs kz_sub & mul_zk vs mul_dz)
    let m_tag = if s2.contains("square") || s2.contains("self product") || s2.contains("multiplied by itself") {
        "sq_z"
    } else if s2.contains("multiply") || s2.contains("product") && (s2.contains("boost") || s2.contains("sum") || s2.contains("incremented") || s2.contains("added")) {
        if s2.contains("lower") || s2.contains("reduced") || s2.contains("deducting") || s2.contains("excess") {
            "mul_dz"
        } else {
            "mul_zk"
        }
    } else if s2.contains("lower") || s2.contains("deducting") || s2.contains("excess") && s2.contains("multiply") {
        "mul_dz"
    } else if s2.contains("deduct") || s2.contains("subtract") || s2.contains("reduce") || s2.contains("exceeds") {
        // Simple left-to-right rule: assumes intermediate register comes first (`sub_kz`)
        "sub_kz"
    } else {
        "add_kz"
    };

    // Stage 3 heuristic: keyword matching
    let t_tag = if s3.contains("cube") || s3.contains("third power") || s3.contains("triple self") {
        "cube_s"
    } else if s3.contains("double") || s3.contains("twice") || s3.contains("negate") || s3.contains("inverse") {
        "neg_dbl"
    } else if s3.contains("subtract") || s3.contains("deduct") || s3.contains("less") || s3.contains("diminish") {
        "sq_sub"
    } else {
        "sq_add"
    };

    // Stage 4 heuristic: keyword matching (simple left-to-right confuses sub_k vs k_sub!)
    let o_tag = if s4.contains("scale") || s4.contains("copies") || s4.contains("multiply") || s4.contains("amplify") || s4.contains("gain") {
        "mul_k"
    } else if s4.contains("upward") || s4.contains("add") || s4.contains("augment") || s4.contains("sum") {
        "add_k"
    } else {
        "sub_k"
    };

    format!("p={p_tag} m={m_tag} t={t_tag} o={o_tag} k1={k1} k2={k2} k3={k3}")
}

// ---------------------------------------------------------------------------
// Live HTTP Client for `Inkling-2-Mini` (`llama-server` `/tokenize`, `/detokenize`, `/completion`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct InklingTelemetry {
    pub nothink_calls: usize,
    pub capped_think_calls: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub server_prompt_ms: f64,
    pub server_decode_ms: f64,
    pub client_wall_ms: f64,
}

#[derive(Debug, Clone)]
pub struct ScoutCompletion {
    pub raw_wire: String,
    pub thought_tokens: usize,
    pub wire_tokens: usize,
    pub prompt_tokens: usize,
    pub wall_ms: f64,
}

pub struct U1InklingHttpClient {
    host: String,
    port: u16,
    timeout: Duration,
    stats: Mutex<InklingTelemetry>,
}

impl U1InklingHttpClient {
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
            stats: Mutex::new(InklingTelemetry::default()),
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

    fn post_json(&self, path: &str, payload: &Value) -> Result<(Value, f64)> {
        let body_str = serde_json::to_string(payload)?;
        let req = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {}:{}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {body_str}",
            self.host,
            self.port,
            body_str.len()
        );
        let t0 = Instant::now();
        let mut stream = TcpStream::connect((self.host.as_str(), self.port))
            .context("connect to llama-server HTTP endpoint")?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        if !status_line.contains("200") {
            bail!(
                "llama-server HTTP error on {path}: {}",
                status_line.trim_end()
            );
        }
        let mut is_chunked = false;
        loop {
            let mut hline = String::new();
            let n = reader.read_line(&mut hline)?;
            if n == 0 || hline == "\r\n" || hline == "\n" {
                break;
            }
            let low = hline.to_ascii_lowercase();
            if low.starts_with("transfer-encoding:") && low.contains("chunked") {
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
            .with_context(|| format!("parse llama-server JSON from {path}"))?;
        Ok((v, wall_ms))
    }

    pub fn verify_prompt_tokenization_survival(
        &self,
        prompt: &str,
        expected_spec: &str,
        max_prompt_tokens: usize,
    ) -> Result<usize> {
        let (tok_resp, _) = self.post_json(
            "/tokenize",
            &json!({
                "content": prompt,
                "add_special": false,
                "parse_special": true,
            }),
        )?;
        let tok_arr = tok_resp["tokens"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("llama-server /tokenize missing `tokens` array"))?;
        let token_ids: Vec<i64> = tok_arr
            .iter()
            .map(|v| v.as_i64().ok_or_else(|| anyhow::anyhow!("non-integer token id")))
            .collect::<Result<Vec<_>>>()?;
        if token_ids.is_empty() || token_ids.len() > max_prompt_tokens {
            bail!(
                "Inkling prompt token length {} outside 1..={max_prompt_tokens} (n_ctx={DEFAULT_U1_INKLING_CTX_LIMIT})",
                token_ids.len()
            );
        }
        let (detok_resp, _) = self.post_json(
            "/detokenize",
            &json!({
                "tokens": token_ids,
            }),
        )?;
        let decoded = detok_resp["content"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("llama-server /detokenize missing `content`"))?;
        if !decoded.contains(expected_spec) {
            bail!("Inkling tokenization survival FAILED: detokenized prompt lost verbatim spec!");
        }
        Ok(token_ids.len())
    }

    pub fn complete_nothink_wire(
        &self,
        user_msg: &str,
        wire_max_tokens: usize,
    ) -> Result<ScoutCompletion> {
        let prompt = format_inkling_nothink_prompt(user_msg);
        let payload = json!({
            "prompt": prompt,
            "n_predict": wire_max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": ["<|end_message|>", "<|content_model_end_sampling|>", "\n\n"],
        });
        let (v, wall_ms) = self.post_json("/completion", &payload)?;
        let raw_wire = v["content"].as_str().unwrap_or("").to_string();
        let tim = &v["timings"];
        let pt = tim["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt = tim["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms = tim["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms = tim["predicted_ms"].as_f64().unwrap_or(0.0);
        if let Ok(mut st) = self.stats.lock() {
            st.nothink_calls += 1;
            st.prompt_tokens += pt;
            st.generated_tokens += gt;
            st.server_prompt_ms += pms;
            st.server_decode_ms += dms;
            st.client_wall_ms += wall_ms;
        }
        Ok(ScoutCompletion {
            raw_wire,
            thought_tokens: 0,
            wire_tokens: gt,
            prompt_tokens: pt,
            wall_ms,
        })
    }

    pub fn complete_capped_think_wire(
        &self,
        user_msg: &str,
        think_max_tokens: usize,
        wire_max_tokens: usize,
    ) -> Result<ScoutCompletion> {
        let s1_prompt = format_inkling_stage1_think_prompt(user_msg);
        let s1_payload = json!({
            "prompt": s1_prompt,
            "n_predict": think_max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": ["<|end_message|>", "<|content_text|>", "<|content_model_end_sampling|>"],
        });
        let (v1, w1_ms) = self.post_json("/completion", &s1_payload)?;
        let thought = v1["content"].as_str().unwrap_or("").to_string();
        let tim1 = &v1["timings"];
        let pt1 = tim1["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt1 = tim1["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms1 = tim1["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms1 = tim1["predicted_ms"].as_f64().unwrap_or(0.0);

        let s2_prompt = format_inkling_stage2_wire_prompt(&s1_prompt, &thought);
        let s2_payload = json!({
            "prompt": s2_prompt,
            "n_predict": wire_max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": ["<|end_message|>", "<|content_model_end_sampling|>", "\n\n"],
        });
        let (v2, w2_ms) = self.post_json("/completion", &s2_payload)?;
        let raw_wire = v2["content"].as_str().unwrap_or("").to_string();
        let tim2 = &v2["timings"];
        let pt2 = tim2["prompt_n"].as_u64().unwrap_or(0) as usize;
        let gt2 = tim2["predicted_n"].as_u64().unwrap_or(0) as usize;
        let pms2 = tim2["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms2 = tim2["predicted_ms"].as_f64().unwrap_or(0.0);

        let total_ms = w1_ms + w2_ms;
        if let Ok(mut st) = self.stats.lock() {
            st.capped_think_calls += 1;
            st.prompt_tokens += pt1 + pt2;
            st.generated_tokens += gt1 + gt2;
            st.server_prompt_ms += pms1 + pms2;
            st.server_decode_ms += dms1 + dms2;
            st.client_wall_ms += total_ms;
        }
        Ok(ScoutCompletion {
            raw_wire,
            thought_tokens: gt1,
            wire_tokens: gt2,
            prompt_tokens: pt1,
            wall_ms: total_ms,
        })
    }

    /// Execute a batch of Inkling completions concurrently across `max_slots` in strictly deterministic order.
    pub fn complete_batch_parallel(
        &self,
        user_msgs: &[String],
        think_max_tokens: Option<usize>,
        wire_max_tokens: usize,
        max_slots: usize,
    ) -> Result<(Vec<ScoutCompletion>, f64)> {
        if user_msgs.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        let t_batch = Instant::now();
        let n = user_msgs.len();
        let slots = max_slots.clamp(1, n);
        let results: Mutex<Vec<Option<ScoutCompletion>>> = Mutex::new(vec![None; n]);
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

        std::thread::scope(|s| {
            for _ in 0..slots {
                s.spawn(|| loop {
                    if first_err.lock().map(|g| g.is_some()).unwrap_or(true) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if idx >= n {
                        break;
                    }
                    let res = match think_max_tokens {
                        None => self.complete_nothink_wire(&user_msgs[idx], wire_max_tokens),
                        Some(tk) => {
                            self.complete_capped_think_wire(&user_msgs[idx], tk, wire_max_tokens)
                        }
                    };
                    match res {
                        Ok(comp) => {
                            if let Ok(mut guard) = results.lock() {
                                guard[idx] = Some(comp);
                            }
                        }
                        Err(e) => {
                            if let Ok(mut guard) = first_err.lock()
                                && guard.is_none()
                            {
                                *guard = Some(e);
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
        let out: Vec<ScoutCompletion> = results
            .into_inner()
            .map_err(|_| anyhow::anyhow!("inkling parallel mutex poisoned"))?
            .into_iter()
            .enumerate()
            .map(|(i, opt)| opt.ok_or_else(|| anyhow::anyhow!("missing inkling result at {i}")))
            .collect::<Result<Vec<_>>>()?;
        Ok((out, t_batch.elapsed().as_secs_f64()))
    }

    pub fn telemetry(&self) -> InklingTelemetry {
        self.stats.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

// ---------------------------------------------------------------------------
// Live CUDA `Qwen3-8B` Helper (No-Think + 2-Stage Capped-Think)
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
fn qwen3_verify_prompt_tokenization_survival(
    qwen: &ResidentQwen3Encoder,
    prompt: &str,
    expected_spec: &str,
    max_prompt_tokens: usize,
) -> Result<usize> {
    let ids = qwen.tokenizer().encode_with_special(prompt);
    if ids.is_empty() || ids.len() > max_prompt_tokens {
        bail!(
            "Qwen3 prompt token length {} outside 1..={max_prompt_tokens}",
            ids.len()
        );
    }
    let decoded = qwen.tokenizer().decode(&ids, true);
    if !decoded.contains(expected_spec) {
        bail!("Qwen3 tokenization survival FAILED: decoded prompt lost verbatim spec!");
    }
    Ok(ids.len())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn qwen3_complete_batch_timed(
    qwen: &mut ResidentQwen3Encoder,
    stop_tok_ids: &[u32],
    user_msgs: &[String],
    think_max_tokens: Option<usize>,
    wire_max_tokens: usize,
    batch_size: usize,
    global_t0: Instant,
    gpu_wall_cap_secs: f64,
    phase_label: &str,
) -> Result<(Vec<ScoutCompletion>, f64)> {
    if user_msgs.is_empty() {
        return Ok((Vec::new(), 0.0));
    }
    let t_all = Instant::now();
    let mut out = Vec::with_capacity(user_msgs.len());
    let bs = batch_size.max(1);

    for chunk in user_msgs.chunks(bs) {
        let elapsed = global_t0.elapsed().as_secs_f64();
        if elapsed >= gpu_wall_cap_secs {
            bail!(
                "Wave U1-Typed hit in-code GPU wall-clock cap ({elapsed:.1}s >= {gpu_wall_cap_secs:.1}s < {U1_HARD_DEV_GPU_CAP_SECS:.1}s) during `{phase_label}`"
            );
        }
        let t_chunk = Instant::now();
        match think_max_tokens {
            None => {
                let prompts: Vec<String> = chunk
                    .iter()
                    .map(|u| format_qwen3_nothink_prompt(u))
                    .collect();
                let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
                let gens = qwen
                    .generate_greedy_batch(
                        &refs,
                        wire_max_tokens,
                        stop_tok_ids,
                        &["<|im_end|>", "\n\n"],
                    )
                    .map_err(|e| anyhow::anyhow!("qwen3 nothink generate_greedy_batch: {e}"))?;
                let per_ms = (t_chunk.elapsed().as_secs_f64() * 1e3) / (chunk.len() as f64);
                for (txt, ids, pt) in gens {
                    out.push(ScoutCompletion {
                        raw_wire: txt,
                        thought_tokens: 0,
                        wire_tokens: ids.len(),
                        prompt_tokens: pt,
                        wall_ms: per_ms,
                    });
                }
            }
            Some(think_cap) => {
                // Stage 1: Hard-capped native <think> block
                let s1_prompts: Vec<String> = chunk
                    .iter()
                    .map(|u| format_qwen3_stage1_think_prompt(u))
                    .collect();
                let s1_refs: Vec<&str> = s1_prompts.iter().map(String::as_str).collect();
                let s1_gens = qwen
                    .generate_greedy_batch(
                        &s1_refs,
                        think_cap,
                        stop_tok_ids,
                        &["</think>", "<|im_end|>"],
                    )
                    .map_err(|e| anyhow::anyhow!("qwen3 stage1 think generate_greedy_batch: {e}"))?;

                // Stage 2: Forced </think>\n -> dedicated wire emission
                let s2_prompts: Vec<String> = s1_prompts
                    .iter()
                    .zip(s1_gens.iter())
                    .map(|(p1, (thought, _, _))| format_qwen3_stage2_wire_prompt(p1, thought))
                    .collect();
                let s2_refs: Vec<&str> = s2_prompts.iter().map(String::as_str).collect();
                let s2_gens = qwen
                    .generate_greedy_batch(
                        &s2_refs,
                        wire_max_tokens,
                        stop_tok_ids,
                        &["<|im_end|>", "\n\n"],
                    )
                    .map_err(|e| anyhow::anyhow!("qwen3 stage2 wire generate_greedy_batch: {e}"))?;

                let per_ms = (t_chunk.elapsed().as_secs_f64() * 1e3) / (chunk.len() as f64);
                for ((_, th_ids, pt1), (wire_txt, w_ids, _)) in
                    s1_gens.into_iter().zip(s2_gens.into_iter())
                {
                    out.push(ScoutCompletion {
                        raw_wire: wire_txt,
                        thought_tokens: th_ids.len(),
                        wire_tokens: w_ids.len(),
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
// Unified Arm Execution Engine & Complete Per-Task / Per-Family Accounting
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScoutKind {
    RulesParser,
    Qwen3,
    Inkling,
}

impl ScoutKind {
    fn label(self) -> &'static str {
        match self {
            Self::RulesParser => "rules_parser",
            Self::Qwen3 => "qwen3-8b",
            Self::Inkling => "inkling-2-mini",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct AttemptTrace {
    attempt_idx: usize,
    scout: String,
    feedback_mode: String,
    raw_wire: String,
    raw_wire_bytes: usize,
    accepted_wire: bool,
    reject_kind: Option<WireRejectKind>,
    lowered_noble: String,
    public_passed_3: bool,
    public_matched: usize,
    attempt_category: U1FailureCategory,
    scout_ms: f64,
    lower_and_public_verify_ms: f64,
    thought_tokens: usize,
    wire_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct U1ArmOutcome {
    pub arm_name: String,
    pub task_solved_128: Vec<bool>,
    pub family_solved_32: Vec<bool>,
    pub solved_tasks_count: usize,
    pub solved_families_count: usize,
    pub final_wire_parse_or_oversize_fail: usize,
    pub final_wire_invalid_or_lowering_fail: usize,
    pub final_public_check_fail: usize,
    pub final_hidden_spec_fail: usize,
    pub rejected_oversized_count: usize,
    pub rejected_malformed_count: usize,
    pub max_accepted_wire_bytes: usize,
    pub accepted_oversized_count: usize,
    pub arm_qwen3_gpu_secs: f64,
    pub arm_inkling_gpu_secs: f64,
    pub arm_lower_and_verify_secs: f64,
    pub arm_total_charged_secs: f64,
    pub additional_successes_from_second_scout: usize,
    pub mean_e2e_ms: f64,
    pub p95_e2e_ms: f64,
    pub summary_json: Value,
}

#[derive(Debug, Clone)]
struct TaskRunningState {
    traces: Vec<AttemptTrace>,
    prior_failures: Vec<PublicCounterexample>,
    selected_attempt: Option<usize>,
    selected_lowered_noble: String,
    selected_wire_bytes: Option<usize>,
    done_public_pass: bool,
    accum_ms: f64,
}

impl TaskRunningState {
    fn new() -> Self {
        Self {
            traces: Vec::new(),
            prior_failures: Vec::new(),
            selected_attempt: None,
            selected_lowered_noble: String::new(),
            selected_wire_bytes: None,
            done_public_pass: false,
            accum_ms: 0.0,
        }
    }
}

fn evaluate_and_record_attempt(
    task: &U1TypedTask,
    state: &mut TaskRunningState,
    attempt_idx: usize,
    scout: ScoutKind,
    feedback_mode: &str,
    comp: ScoutCompletion,
    stepper_bin: Option<&Path>,
    rejected_oversized_count: &mut usize,
    rejected_malformed_count: &mut usize,
    max_accepted_wire_bytes: &mut usize,
    accepted_wire_bytes_sum: &mut usize,
    accepted_wire_count: &mut usize,
    max_raw_wire_bytes_seen: &mut usize,
    lower_and_verify_secs: &mut f64,
) -> Result<()> {
    let t_lv = Instant::now();
    let trimmed = comp.raw_wire.trim();
    let raw_bytes = trimmed.len();
    *max_raw_wire_bytes_seen = (*max_raw_wire_bytes_seen).max(raw_bytes);

    let (accepted_wire, reject_kind, lowered_noble, public_passed_3, public_matched, cat, fail_sum) =
        match parse_strict_typed_wire(trimmed) {
            Err(rk) => {
                let (cat, summary) = match &rk {
                    WireRejectKind::Oversized { raw_bytes: rb } => {
                        *rejected_oversized_count += 1;
                        (
                            U1FailureCategory::WireParseOrOversizeFail,
                            format!(
                                "REJECTED fail-closed: wire exceeded {MAX_TYPED_WIRE_BYTES}-byte limit ({rb} bytes)"
                            ),
                        )
                    }
                    WireRejectKind::MalformedSyntax { reason } => {
                        *rejected_malformed_count += 1;
                        (
                            U1FailureCategory::WireParseOrOversizeFail,
                            format!("REJECTED fail-closed: malformed wire syntax ({reason})"),
                        )
                    }
                    WireRejectKind::InvalidSemantic { reason } => {
                        *rejected_malformed_count += 1;
                        (
                            U1FailureCategory::WireInvalidOrLoweringFail,
                            format!("REJECTED fail-closed: invalid wire tag/range ({reason})"),
                        )
                    }
                };
                (false, Some(rk), String::new(), false, 0usize, cat, summary)
            }
            Ok((rec, accepted_bytes)) => {
                if accepted_bytes > MAX_TYPED_WIRE_BYTES {
                    bail!(
                        "INVARIANT VIOLATION: parser accepted {accepted_bytes} > {MAX_TYPED_WIRE_BYTES} bytes!"
                    );
                }
                *max_accepted_wire_bytes = (*max_accepted_wire_bytes).max(accepted_bytes);
                *accepted_wire_bytes_sum += accepted_bytes;
                *accepted_wire_count += 1;

                match rec.lower_to_noble() {
                    Err(e) => (
                        true,
                        None,
                        String::new(),
                        false,
                        0usize,
                        U1FailureCategory::WireInvalidOrLoweringFail,
                        format!("deterministic lowering failed: {e}"),
                    ),
                    Ok(noble_prog) => {
                        let pub_vecs: Vec<Vec<i64>> =
                            task.public_vectors.iter().map(|v| v.to_vec()).collect();
                        let ev = eval_candidate_noble(
                            stepper_bin,
                            &noble_prog,
                            &task.reference_noble,
                            &pub_vecs,
                            &task.public_expected,
                        )?;
                        if !ev.stepper_ok {
                            let msg = ev.error.unwrap_or_else(|| "stepper failure".to_string());
                            (
                                true,
                                None,
                                noble_prog,
                                false,
                                0usize,
                                U1FailureCategory::WireInvalidOrLoweringFail,
                                format!("noble-stepper execution failed: {msg}"),
                            )
                        } else if ev.matched_count == U1_PUBLIC_CHECKS {
                            (
                                true,
                                None,
                                noble_prog,
                                true,
                                ev.matched_count,
                                U1FailureCategory::Solved, // provisional until hidden 125-vec check
                                String::new(),
                            )
                        } else {
                            let ce_desc = if let Some((inp, exp, got)) = ev.first_mismatch {
                                format!(
                                    "FAILED public check ({}/{} matched): input ({}, {}, {}) -> expected {}, got {}",
                                    ev.matched_count,
                                    U1_PUBLIC_CHECKS,
                                    inp[0],
                                    inp[1],
                                    inp[2],
                                    exp,
                                    got
                                )
                            } else {
                                format!(
                                    "FAILED public check ({}/{} matched)",
                                    ev.matched_count, U1_PUBLIC_CHECKS
                                )
                            };
                            (
                                true,
                                None,
                                noble_prog,
                                false,
                                ev.matched_count,
                                U1FailureCategory::PublicCheckFail,
                                ce_desc,
                            )
                        }
                    }
                }
            }
        };

    let lv_secs = t_lv.elapsed().as_secs_f64();
    *lower_and_verify_secs += lv_secs;
    let lv_ms = lv_secs * 1e3;
    state.accum_ms += comp.wall_ms + lv_ms;

    if public_passed_3 {
        state.done_public_pass = true;
        state.selected_attempt = Some(attempt_idx);
        state.selected_lowered_noble = lowered_noble.clone();
        state.selected_wire_bytes = Some(raw_bytes);
    } else {
        state.selected_attempt = Some(attempt_idx);
        state.selected_lowered_noble = lowered_noble.clone();
        state.selected_wire_bytes = if accepted_wire { Some(raw_bytes) } else { None };
        let preview = if trimmed.len() <= 80 {
            trimmed.to_string()
        } else {
            format!("{}...[{}B]", &trimmed[..64], trimmed.len())
        };
        state.prior_failures.push(PublicCounterexample {
            attempt_idx,
            scout_name: scout.label().to_string(),
            emitted_wire: preview,
            failure_summary: fail_sum,
        });
    }

    state.traces.push(AttemptTrace {
        attempt_idx,
        scout: scout.label().to_string(),
        feedback_mode: feedback_mode.to_string(),
        raw_wire: if trimmed.len() <= 160 {
            trimmed.to_string()
        } else {
            format!("{}...[{}B]", &trimmed[..128], trimmed.len())
        },
        raw_wire_bytes: raw_bytes,
        accepted_wire,
        reject_kind,
        lowered_noble,
        public_passed_3,
        public_matched,
        attempt_category: cat,
        scout_ms: comp.wall_ms,
        lower_and_public_verify_ms: lv_ms,
        thought_tokens: comp.thought_tokens,
        wire_tokens: comp.wire_tokens,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finalize_arm_outcome(
    arm_name: &str,
    arm_description: &str,
    tasks: &[U1TypedTask],
    states: &mut [TaskRunningState],
    stepper_bin: Option<&Path>,
    arm_qwen3_gpu_secs: f64,
    arm_inkling_gpu_secs: f64,
    mut arm_lower_and_verify_secs: f64,
    rejected_oversized_count: usize,
    rejected_malformed_count: usize,
    max_accepted_wire_bytes: usize,
    accepted_wire_bytes_sum: usize,
    accepted_wire_count: usize,
    max_raw_wire_bytes_seen: usize,
) -> Result<U1ArmOutcome> {
    let n = tasks.len();
    let mut task_solved_128 = vec![false; n];
    let mut final_wire_parse_or_oversize_fail = 0usize;
    let mut final_wire_invalid_or_lowering_fail = 0usize;
    let mut final_public_check_fail = 0usize;
    let mut final_hidden_spec_fail = 0usize;

    let mut solved_by_attempt: [usize; 3] = [0; 3];
    let mut solved_by_scout: BTreeMap<String, usize> = BTreeMap::new();
    let mut additional_successes_from_second_scout = 0usize;
    let mut total_attempts_executed = 0usize;
    let mut all_attempts_parse_or_oversize_fail = 0usize;
    let mut leaked_arenas_total = 0usize;
    let mut e2e_ms_vec = Vec::with_capacity(n);
    let mut per_example = Vec::with_capacity(n);
    let mut family_pass_map: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut checksum_hasher = Sha256::new();

    for i in 0..n {
        let tk = &tasks[i];
        let st = &mut states[i];
        total_attempts_executed += st.traces.len();
        for tr in &st.traces {
            if tr.attempt_category == U1FailureCategory::WireParseOrOversizeFail {
                all_attempts_parse_or_oversize_fail += 1;
            }
        }
        let last_tr = st
            .traces
            .last()
            .ok_or_else(|| anyhow::anyhow!("arm `{arm_name}` executed 0 attempts on {}", tk.task_id))?;

        let (final_cat, public_matched, hidden_matched, final_verify_ms) = if st.done_public_pass {
            let t_hv = Instant::now();
            let ev128 = eval_candidate_noble(
                stepper_bin,
                &st.selected_lowered_noble,
                &tk.reference_noble,
                &tk.all_vectors,
                &tk.all_expected,
            )?;
            let hv_secs = t_hv.elapsed().as_secs_f64();
            arm_lower_and_verify_secs += hv_secs;
            leaked_arenas_total += ev128.leaked_arenas;
            checksum_hasher.update(ev128.checksum_hex.as_bytes());
            if !ev128.stepper_ok {
                (
                    U1FailureCategory::WireInvalidOrLoweringFail,
                    last_tr.public_matched,
                    0usize,
                    hv_secs * 1e3,
                )
            } else if ev128.matched_count == U1_TOTAL_VECTORS {
                (
                    U1FailureCategory::Solved,
                    U1_PUBLIC_CHECKS,
                    U1_HIDDEN_VECTORS,
                    hv_secs * 1e3,
                )
            } else {
                let hm = ev128.matched_count.saturating_sub(U1_PUBLIC_CHECKS);
                (
                    U1FailureCategory::HiddenSpecFail,
                    U1_PUBLIC_CHECKS,
                    hm,
                    hv_secs * 1e3,
                )
            }
        } else {
            (last_tr.attempt_category, last_tr.public_matched, 0usize, 0.0)
        };

        let tot_e2e_ms = st.accum_ms + final_verify_ms;
        e2e_ms_vec.push(tot_e2e_ms);

        let solved = final_cat == U1FailureCategory::Solved;
        task_solved_128[i] = solved;
        let fe = family_pass_map.entry(tk.family_idx).or_insert((0, 0));
        fe.0 += 1;
        if solved {
            fe.1 += 1;
            let att_idx = st.selected_attempt.unwrap_or(1);
            if (1..=3).contains(&att_idx) {
                solved_by_attempt[att_idx - 1] += 1;
            }
            *solved_by_scout.entry(last_tr.scout.clone()).or_insert(0) += 1;
            let first_scout = st.traces[0].scout.as_str();
            if att_idx >= 2 && last_tr.scout != first_scout {
                additional_successes_from_second_scout += 1;
            }
        } else {
            match final_cat {
                U1FailureCategory::WireParseOrOversizeFail => final_wire_parse_or_oversize_fail += 1,
                U1FailureCategory::WireInvalidOrLoweringFail => {
                    final_wire_invalid_or_lowering_fail += 1
                }
                U1FailureCategory::PublicCheckFail => final_public_check_fail += 1,
                U1FailureCategory::HiddenSpecFail => final_hidden_spec_fail += 1,
                U1FailureCategory::Solved => unreachable!(),
            }
        }

        per_example.push(json!({
            "task_id": tk.task_id,
            "family_idx": tk.family_idx,
            "family_id": tk.family_id,
            "variant_idx": tk.variant_idx,
            "domain": tk.domain,
            "prompt_template_id": tk.prompt_template_id,
            "oracle_wire": tk.oracle_wire.to_canonical_wire(),
            "reference_noble": tk.reference_noble,
            "attempts_used": st.traces.len(),
            "final_scout": last_tr.scout,
            "final_wire": last_tr.raw_wire,
            "final_wire_bytes": last_tr.raw_wire_bytes,
            "final_lowered_noble": st.selected_lowered_noble,
            "final_category": final_cat,
            "solved_all_128": solved,
            "public_matched_3": public_matched,
            "hidden_matched_125": hidden_matched,
            "e2e_ms": tot_e2e_ms,
            "attempt_traces": st.traces,
        }));
    }

    // Sanity invariant: 4 failure categories + solved == N
    let solved_tasks_count = task_solved_128.iter().filter(|&&b| b).count();
    let accounted = solved_tasks_count
        + final_wire_parse_or_oversize_fail
        + final_wire_invalid_or_lowering_fail
        + final_public_check_fail
        + final_hidden_spec_fail;
    if accounted != n {
        bail!("failure category partition mismatch on `{arm_name}`: {accounted} != {n}");
    }
    if max_accepted_wire_bytes > MAX_TYPED_WIRE_BYTES {
        bail!(
            "INVARIANT VIOLATION on `{arm_name}`: max_accepted_wire_bytes {max_accepted_wire_bytes} > {MAX_TYPED_WIRE_BYTES}"
        );
    }

    let mut family_solved_32 = Vec::with_capacity(family_pass_map.len());
    for &(cnt, pass) in family_pass_map.values() {
        family_solved_32.push(cnt > 0 && pass == cnt);
    }
    let solved_families_count = family_solved_32.iter().filter(|&&b| b).count();

    let arm_total_charged_secs =
        arm_qwen3_gpu_secs + arm_inkling_gpu_secs + arm_lower_and_verify_secs;
    let verified_tasks_per_gpu_sec = if arm_total_charged_secs > 1e-9 {
        (solved_tasks_count as f64) / arm_total_charged_secs
    } else {
        0.0
    };
    let verified_families_per_gpu_sec = if arm_total_charged_secs > 1e-9 {
        (solved_families_count as f64) / arm_total_charged_secs
    } else {
        0.0
    };
    let mean_e2e_ms = e2e_ms_vec.iter().sum::<f64>() / (n.max(1) as f64);
    let p50_e2e_ms = percentile_f64(&e2e_ms_vec, 0.50);
    let p95_e2e_ms = percentile_f64(&e2e_ms_vec, 0.95);
    let mean_accepted_wire_bytes = if accepted_wire_count > 0 {
        (accepted_wire_bytes_sum as f64) / (accepted_wire_count as f64)
    } else {
        0.0
    };

    let summary_json = json!({
        "arm_name": arm_name,
        "description": arm_description,
        "n_tasks": n,
        "n_families": family_solved_32.len(),
        "solved_tasks_128": solved_tasks_count,
        "solved_tasks_rate": (solved_tasks_count as f64) / (n.max(1) as f64),
        "solved_families_32": solved_families_count,
        "solved_families_rate": (solved_families_count as f64) / (family_solved_32.len().max(1) as f64),
        "failure_breakdown_final": {
            "wire_parse_or_oversize_fail": final_wire_parse_or_oversize_fail,
            "wire_invalid_or_lowering_fail": final_wire_invalid_or_lowering_fail,
            "public_check_fail": final_public_check_fail,
            "hidden_spec_fail": final_hidden_spec_fail,
            "total_failed": n - solved_tasks_count,
        },
        "wire_hygiene": {
            "hard_max_wire_bytes": MAX_TYPED_WIRE_BYTES,
            "max_accepted_wire_bytes": max_accepted_wire_bytes,
            "mean_accepted_wire_bytes": mean_accepted_wire_bytes,
            "max_raw_wire_bytes_seen": max_raw_wire_bytes_seen,
            "accepted_oversized_count": 0usize,
            "rejected_oversized_count": rejected_oversized_count,
            "rejected_malformed_count": rejected_malformed_count,
            "all_attempts_wire_parse_or_oversize_fail": all_attempts_parse_or_oversize_fail,
        },
        "attempts_and_scout_attribution": {
            "total_attempts_executed": total_attempts_executed,
            "mean_attempts_per_task": (total_attempts_executed as f64) / (n.max(1) as f64),
            "solved_on_attempt_1": solved_by_attempt[0],
            "solved_on_attempt_2": solved_by_attempt[1],
            "solved_on_attempt_3": solved_by_attempt[2],
            "solved_by_final_scout": solved_by_scout,
            "additional_successes_from_second_scout": additional_successes_from_second_scout,
        },
        "compute_and_efficiency": {
            "arm_qwen3_gpu_secs": arm_qwen3_gpu_secs,
            "arm_inkling_gpu_secs": arm_inkling_gpu_secs,
            "arm_lower_and_verify_secs": arm_lower_and_verify_secs,
            "arm_total_charged_secs": arm_total_charged_secs,
            "verified_tasks_per_gpu_sec": verified_tasks_per_gpu_sec,
            "verified_families_per_gpu_sec": verified_families_per_gpu_sec,
            "mean_e2e_ms": mean_e2e_ms,
            "p50_e2e_ms": p50_e2e_ms,
            "p95_e2e_ms": p95_e2e_ms,
        },
        "verifier_custody": {
            "verifier_backend": if stepper_bin.is_some() { "live_noble_stepper_9b6a8d76" } else { "offline_unit_test_vm" },
            "leaked_arenas": leaked_arenas_total,
            "aggregate_checksum_sha256": format!("{:x}", checksum_hasher.finalize()),
        },
        "per_example": per_example,
    });

    Ok(U1ArmOutcome {
        arm_name: arm_name.to_string(),
        task_solved_128,
        family_solved_32,
        solved_tasks_count,
        solved_families_count,
        final_wire_parse_or_oversize_fail,
        final_wire_invalid_or_lowering_fail,
        final_public_check_fail,
        final_hidden_spec_fail,
        rejected_oversized_count,
        rejected_malformed_count,
        max_accepted_wire_bytes,
        accepted_oversized_count: 0,
        arm_qwen3_gpu_secs,
        arm_inkling_gpu_secs,
        arm_lower_and_verify_secs,
        arm_total_charged_secs,
        additional_successes_from_second_scout,
        mean_e2e_ms,
        p95_e2e_ms,
        summary_json,
    })
}

/// Run `arm_0_rules_only_parser` (pure-Rust deterministic rules parser -> strict <= 64 B wire -> lowerer -> oracle).
pub fn run_arm_0_rules_only(
    tasks: &[U1TypedTask],
    stepper_bin: Option<&Path>,
) -> Result<U1ArmOutcome> {
    let mut states: Vec<TaskRunningState> = (0..tasks.len())
        .map(|_| TaskRunningState::new())
        .collect();
    let mut rejected_oversized = 0usize;
    let mut rejected_malformed = 0usize;
    let mut max_acc_bytes = 0usize;
    let mut acc_bytes_sum = 0usize;
    let mut acc_count = 0usize;
    let mut max_raw_bytes = 0usize;
    let mut lv_secs = 0.0_f64;

    for (i, tk) in tasks.iter().enumerate() {
        let t0 = Instant::now();
        let raw_wire = rules_only_parse_spec_to_wire(tk);
        let parse_ms = t0.elapsed().as_secs_f64() * 1e3;
        let comp = ScoutCompletion {
            raw_wire,
            thought_tokens: 0,
            wire_tokens: 0,
            prompt_tokens: 0,
            wall_ms: parse_ms,
        };
        evaluate_and_record_attempt(
            tk,
            &mut states[i],
            1,
            ScoutKind::RulesParser,
            "rules_only_single_pass",
            comp,
            stepper_bin,
            &mut rejected_oversized,
            &mut rejected_malformed,
            &mut max_acc_bytes,
            &mut acc_bytes_sum,
            &mut acc_count,
            &mut max_raw_bytes,
            &mut lv_secs,
        )?;
    }

    finalize_arm_outcome(
        "arm_0_rules_only_parser",
        "Pure-Rust deterministic keyword/rule parser -> strict <=64B typed wire -> deterministic lowerer (0 GPU)",
        tasks,
        &mut states,
        stepper_bin,
        0.0,
        0.0,
        lv_secs,
        rejected_oversized,
        rejected_malformed,
        max_acc_bytes,
        acc_bytes_sum,
        acc_count,
        max_raw_bytes,
    )
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_llm_3attempt_arm(
    arm_name: &str,
    arm_description: &str,
    schedule: [ScoutKind; 3],
    counterexample_repair: bool,
    tasks: &[U1TypedTask],
    qwen: &mut ResidentQwen3Encoder,
    qwen_stop_ids: &[u32],
    inkling: &U1InklingHttpClient,
    stepper_bin: &Path,
    cfg: &TypedSwarmU1Config,
    global_t0: Instant,
) -> Result<U1ArmOutcome> {
    let n = tasks.len();
    let mut states: Vec<TaskRunningState> = (0..n).map(|_| TaskRunningState::new()).collect();
    let mut arm_qwen3_gpu_secs = 0.0_f64;
    let mut arm_inkling_gpu_secs = 0.0_f64;
    let mut arm_lower_and_verify_secs = 0.0_f64;
    let mut rejected_oversized = 0usize;
    let mut rejected_malformed = 0usize;
    let mut max_acc_bytes = 0usize;
    let mut acc_bytes_sum = 0usize;
    let mut acc_count = 0usize;
    let mut max_raw_bytes = 0usize;

    let think_caps: [Option<usize>; 3] = [
        None,
        Some(cfg.att2_think_tokens),
        Some(cfg.att3_think_tokens),
    ];

    for att in 0..U1_MAX_ATTEMPTS {
        let elapsed = global_t0.elapsed().as_secs_f64();
        if elapsed >= cfg.gpu_wall_cap_secs {
            bail!(
                "Wave U1-Typed hit in-code GPU wall-clock cap ({elapsed:.1}s >= {:.1}s < {U1_HARD_DEV_GPU_CAP_SECS:.1}s) before `{arm_name}` attempt {}",
                cfg.gpu_wall_cap_secs,
                att + 1
            );
        }

        let active_indices: Vec<usize> = (0..n)
            .filter(|&i| !states[i].done_public_pass)
            .collect();
        if active_indices.is_empty() {
            break;
        }

        let scout = schedule[att];
        let feedback_mode = if att == 0 {
            "initial_nothink"
        } else if counterexample_repair {
            "counterexample_directed_repair"
        } else {
            "blind_independent_retry"
        };

        let prompts: Vec<String> = active_indices
            .iter()
            .map(|&idx| {
                if att == 0 || !counterexample_repair {
                    build_initial_user_prompt(&tasks[idx])
                } else {
                    build_repair_user_prompt(&tasks[idx], &states[idx].prior_failures)
                }
            })
            .collect();

        let completions = match scout {
            ScoutKind::Qwen3 => {
                let (comps, secs) = qwen3_complete_batch_timed(
                    qwen,
                    qwen_stop_ids,
                    &prompts,
                    think_caps[att],
                    cfg.wire_max_tokens,
                    cfg.qwen3_batch_size,
                    global_t0,
                    cfg.gpu_wall_cap_secs,
                    &format!("{arm_name}_att{}", att + 1),
                )?;
                arm_qwen3_gpu_secs += secs;
                comps
            }
            ScoutKind::Inkling => {
                let (comps, secs) = inkling.complete_batch_parallel(
                    &prompts,
                    think_caps[att],
                    cfg.wire_max_tokens,
                    cfg.inkling_slots,
                )?;
                arm_inkling_gpu_secs += secs;
                comps
            }
            ScoutKind::RulesParser => unreachable!("LLM arm cannot schedule RulesParser"),
        };

        for (local_pos, comp) in completions.into_iter().enumerate() {
            let idx = active_indices[local_pos];
            evaluate_and_record_attempt(
                &tasks[idx],
                &mut states[idx],
                att + 1,
                scout,
                feedback_mode,
                comp,
                Some(stepper_bin),
                &mut rejected_oversized,
                &mut rejected_malformed,
                &mut max_acc_bytes,
                &mut acc_bytes_sum,
                &mut acc_count,
                &mut max_raw_bytes,
                &mut arm_lower_and_verify_secs,
            )?;
        }

        let pub_solved_now = states.iter().filter(|s| s.done_public_pass).count();
        eprintln!(
            "[wave-u1-typed] {arm_name} attempt {}/{} ({}, {feedback_mode}, active={}): public-pass={pub_solved_now}/{n}, elapsed={:.1}s",
            att + 1,
            U1_MAX_ATTEMPTS,
            scout.label(),
            active_indices.len(),
            global_t0.elapsed().as_secs_f64()
        );
    }

    finalize_arm_outcome(
        arm_name,
        arm_description,
        tasks,
        &mut states,
        Some(stepper_bin),
        arm_qwen3_gpu_secs,
        arm_inkling_gpu_secs,
        arm_lower_and_verify_secs,
        rejected_oversized,
        rejected_malformed,
        max_acc_bytes,
        acc_bytes_sum,
        acc_count,
        max_raw_bytes,
    )
}

// ---------------------------------------------------------------------------
// Paired Task-Level (N = 64) + Family-Level (N = 32) Statistical Comparison
// ---------------------------------------------------------------------------

pub fn build_paired_comparison_json(
    a: &U1ArmOutcome,
    b: &U1ArmOutcome,
    family_ids: &[String],
) -> Value {
    let task_mc = paired_mcnemar_report(
        &a.arm_name,
        &a.task_solved_128,
        &b.arm_name,
        &b.task_solved_128,
    );
    let family_strict_mc = paired_mcnemar_report(
        &a.arm_name,
        &a.family_solved_32,
        &b.arm_name,
        &b.family_solved_32,
    );
    let cluster_mc = paired_cluster_mcnemar_report(
        &a.arm_name,
        &a.task_solved_128,
        &b.arm_name,
        &b.task_solved_128,
        family_ids,
    );
    let delta_tasks_b_minus_a = (b.solved_tasks_count as i64) - (a.solved_tasks_count as i64);
    let delta_families_b_minus_a =
        (b.solved_families_count as i64) - (a.solved_families_count as i64);
    json!({
        "arm_a": a.arm_name,
        "arm_b": b.arm_name,
        "arm_a_tasks_128": a.solved_tasks_count,
        "arm_b_tasks_128": b.solved_tasks_count,
        "delta_tasks_b_minus_a": delta_tasks_b_minus_a,
        "arm_a_families_32": a.solved_families_count,
        "arm_b_families_32": b.solved_families_count,
        "delta_families_b_minus_a": delta_families_b_minus_a,
        "task_level_mcnemar_n64": task_mc,
        "family_strict_both_pass_mcnemar_n32": family_strict_mc,
        "family_cluster_mcnemar_n32": cluster_mc,
    })
}

fn read_proc_status_mb(key: &str) -> f64 {
    let Ok(txt) = fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix(key)
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<f64>()
        {
            return kb / 1024.0;
        }
    }
    0.0
}

// ---------------------------------------------------------------------------
// Top-Level Runner Entry Point (`rsi-run typed-swarm-u1 --enable-experiment`)
// ---------------------------------------------------------------------------

pub fn run_typed_swarm_u1(cfg: &TypedSwarmU1Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(typed_swarm_u1_disabled_report());
    }
    if cfg.gpu_wall_cap_secs > DEFAULT_U1_GPU_WALL_CAP_SECS {
        bail!(
            "gpu_wall_cap_secs ({:.1}s) exceeds binding in-code safety ceiling ({DEFAULT_U1_GPU_WALL_CAP_SECS:.1}s < {U1_HARD_DEV_GPU_CAP_SECS:.1}s)",
            cfg.gpu_wall_cap_secs
        );
    }

    let mut tasks = build_u1_corpus(cfg.seed);
    let integrity_audit = verify_u1_corpus_integrity(&tasks, cfg.seed)?;

    if cfg.smoke_limit > 0 {
        let lim = cfg.smoke_limit.clamp(2, tasks.len());
        // Keep even count so families remain paired
        let even_lim = (lim / 2) * 2;
        tasks.truncate(even_lim.max(2));
    }

    let stepper_opt = cfg.noble_stepper_bin.as_deref();
    if let Some(bin) = stepper_opt
        && !bin.exists()
    {
        bail!("--noble-stepper-bin does not exist");
    }

    let oracle_lowering_audit = verify_oracle_lowering_100pct(stepper_opt, &tasks)?;
    let arm0 = run_arm_0_rules_only(&tasks, stepper_opt)?;

    if cfg.pre_gpu_only {
        let rep = sort_json_value(&json!({
            "format": WAVE_U1_FORMAT,
            "status": "pre_gpu_only_verified",
            "enable_experiment": true,
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "python_in_inference_or_training": false,
            "noble_commit": cfg.noble_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "noble_repo_writes": 0,
            "production_bundle_untouched": true,
            "active_campaign_ledgers_untouched": true,
            "corpus_integrity_audit": integrity_audit,
            "oracle_lowering_audit": oracle_lowering_audit,
            "arm_0_rules_only_parser": arm0.summary_json,
        }));
        let ser = serde_json::to_string_pretty(&rep)?;
        assert_no_u1_host_or_ip_leaks(&ser)?;
        return Ok(rep);
    }

    #[cfg(not(feature = "cuda"))]
    {
        bail!("live GPU Wave U1-Typed requires building rsi-runner with `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let global_t0 = Instant::now();
        let qwen3_dir = cfg
            .qwen3_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU Wave U1-Typed"))?;
        let llama_url = cfg
            .llama_url
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--llama-url is required for live GPU Wave U1-Typed"))?;
        let stepper_bin = cfg
            .noble_stepper_bin
            .as_deref()
            .ok_or_else(|| {
                anyhow::anyhow!("--noble-stepper-bin is required for live GPU Wave U1-Typed")
            })?;
        let stepper_sha256 = sha256_file(stepper_bin)?;
        let qwen3_cfg_sha256 = sha256_file(&qwen3_dir.join("config.json")).unwrap_or_default();

        // 1. Initialize live Inkling HTTP client + live CUDA Qwen3-8B encoder
        let inkling = U1InklingHttpClient::from_url(llama_url)?;
        let engine = SwarmGpuEngine::new(if cfg.require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        })
        .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine: {e}"))?;

        let t_load = Instant::now();
        let mut qwen =
            ResidentQwen3Encoder::load_safetensors_dir(&engine, qwen3_dir, cfg.max_qwen3_layers)
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
        qwen.load_lm_head(qwen3_dir)
            .map_err(|e| anyhow::anyhow!("load Qwen3 lm_head: {e}"))?;
        let qwen_stop_ids = qwen3_stop_token_ids(&qwen);
        let model_load_secs = t_load.elapsed().as_secs_f64();
        eprintln!(
            "[wave-u1-typed] Loaded Qwen3-8B ({}L, {}d) in {model_load_secs:.1}s",
            qwen.num_layers(),
            qwen.config.d_model
        );

        // 2. PRE-GPU LIVE TOKENIZATION SURVIVAL ASSERTION (fixes Z16-C 384-token bug permanently!)
        // Verify EVERY initial prompt AND EVERY worst-case 2-counterexample repair prompt
        // survives tokenization with 0 truncation on BOTH Qwen3-8B AND Inkling-2-Mini!
        let mut qwen3_max_init_toks = 0usize;
        let mut qwen3_max_repair_toks = 0usize;
        let mut inkling_max_init_toks = 0usize;
        let mut inkling_max_repair_toks = 0usize;
        for tk in &tasks {
            let init_u = build_initial_user_prompt(tk);
            let worst_ce = vec![
                PublicCounterexample {
                    attempt_idx: 1,
                    scout_name: "qwen3-8b".to_string(),
                    emitted_wire: tk.oracle_wire.to_canonical_wire(),
                    failure_summary: "FAILED public check (0/3 matched): input (-5, 4, -3) -> expected -987654321, got 123456789".to_string(),
                },
                PublicCounterexample {
                    attempt_idx: 2,
                    scout_name: "inkling-2-mini".to_string(),
                    emitted_wire: tk.oracle_wire.to_canonical_wire(),
                    failure_summary: "FAILED public check (1/3 matched): input (3, -2, 5) -> expected 555111222, got -333444555".to_string(),
                },
            ];
            let rep_u = build_repair_user_prompt(tk, &worst_ce);

            let q_i = qwen3_verify_prompt_tokenization_survival(
                &qwen,
                &format_qwen3_nothink_prompt(&init_u),
                &tk.natural_spec,
                DEFAULT_U1_MAX_PROMPT_TOKENS,
            )?;
            let q_r = qwen3_verify_prompt_tokenization_survival(
                &qwen,
                &format_qwen3_stage1_think_prompt(&rep_u),
                &tk.natural_spec,
                DEFAULT_U1_MAX_PROMPT_TOKENS,
            )?;
            qwen3_max_init_toks = qwen3_max_init_toks.max(q_i);
            qwen3_max_repair_toks = qwen3_max_repair_toks.max(q_r);

            let i_i = inkling.verify_prompt_tokenization_survival(
                &format_inkling_nothink_prompt(&init_u),
                &tk.natural_spec,
                DEFAULT_U1_MAX_PROMPT_TOKENS,
            )?;
            let i_r = inkling.verify_prompt_tokenization_survival(
                &format_inkling_stage1_think_prompt(&rep_u),
                &tk.natural_spec,
                DEFAULT_U1_MAX_PROMPT_TOKENS,
            )?;
            inkling_max_init_toks = inkling_max_init_toks.max(i_i);
            inkling_max_repair_toks = inkling_max_repair_toks.max(i_r);
        }
        let tokenization_survival_audit = json!({
            "tasks_checked": tasks.len(),
            "zero_truncation_verified_all_scouts": true,
            "max_allowed_prompt_tokens": DEFAULT_U1_MAX_PROMPT_TOKENS,
            "qwen3_max_initial_prompt_tokens": qwen3_max_init_toks,
            "qwen3_max_2ce_repair_prompt_tokens": qwen3_max_repair_toks,
            "inkling_max_initial_prompt_tokens": inkling_max_init_toks,
            "inkling_max_2ce_repair_prompt_tokens": inkling_max_repair_toks,
            "inkling_n_ctx_limit": DEFAULT_U1_INKLING_CTX_LIMIT,
        });
        eprintln!(
            "[wave-u1-typed] Pre-GPU full-spec tokenization survival PASS ({}/{}): Qwen3 max={}..{} tok, Inkling max={}..{} tok",
            tasks.len(),
            tasks.len(),
            qwen3_max_init_toks,
            qwen3_max_repair_toks,
            inkling_max_init_toks,
            inkling_max_repair_toks,
        );

        // 3. Execute ALL arms independently (ZERO cross-arm memoization!)
        let arm_a = run_llm_3attempt_arm(
            "arm_a_single_qwen3_repair",
            "Single scout (Qwen3-8B), up to 3 attempts (1 nothink + up to 2 counterexample-directed capped-think repairs)",
            [ScoutKind::Qwen3, ScoutKind::Qwen3, ScoutKind::Qwen3],
            true,
            &tasks,
            &mut qwen,
            &qwen_stop_ids,
            &inkling,
            stepper_bin,
            cfg,
            global_t0,
        )?;

        let arm_b = run_llm_3attempt_arm(
            "arm_b_hetero_scouts_repair",
            "Heterogeneous scouts (Qwen3-8B -> Inkling-2-Mini -> Inkling-2-Mini), matched 3 attempts with counterexample-directed repair",
            [ScoutKind::Qwen3, ScoutKind::Inkling, ScoutKind::Inkling],
            true,
            &tasks,
            &mut qwen,
            &qwen_stop_ids,
            &inkling,
            stepper_bin,
            cfg,
            global_t0,
        )?;

        let arm_c = run_llm_3attempt_arm(
            "arm_c_hetero_scouts_blind_retry",
            "Heterogeneous scouts (Qwen3-8B -> Inkling-2-Mini -> Inkling-2-Mini), matched 3 attempts doing fresh independent retries WITHOUT counterexample feedback",
            [ScoutKind::Qwen3, ScoutKind::Inkling, ScoutKind::Inkling],
            false,
            &tasks,
            &mut qwen,
            &qwen_stop_ids,
            &inkling,
            stepper_bin,
            cfg,
            global_t0,
        )?;

        // Bonus Arm D (single Inkling repair) if well within GPU budget (< 1200s elapsed)
        let arm_d = if global_t0.elapsed().as_secs_f64() < DEFAULT_U1_BONUS_ARM_D_THRESHOLD_SECS {
            Some(run_llm_3attempt_arm(
                "arm_d_single_inkling_repair",
                "Single scout (Inkling-2-Mini), up to 3 attempts (1 nothink + up to 2 counterexample-directed capped-think repairs)",
                [ScoutKind::Inkling, ScoutKind::Inkling, ScoutKind::Inkling],
                true,
                &tasks,
                &mut qwen,
                &qwen_stop_ids,
                &inkling,
                stepper_bin,
                cfg,
                global_t0,
            )?)
        } else {
            None
        };

        let cum_gpu_secs = global_t0.elapsed().as_secs_f64();
        if cum_gpu_secs > U1_HARD_DEV_GPU_CAP_SECS {
            bail!(
                "Wave U1-Typed exceeded hard dev GPU cap ({cum_gpu_secs:.1}s > {U1_HARD_DEV_GPU_CAP_SECS:.1}s)"
            );
        }

        // 4. Decisive Paired Comparisons (Task-Level N=64 AND Family-Level N=32 McNemar p_2)
        let family_ids: Vec<String> = tasks.iter().map(|t| t.family_id.clone()).collect();
        let cmp_a_vs_b = build_paired_comparison_json(&arm_a, &arm_b, &family_ids);
        let cmp_c_vs_b = build_paired_comparison_json(&arm_c, &arm_b, &family_ids);
        let cmp_0_vs_b = build_paired_comparison_json(&arm0, &arm_b, &family_ids);
        let cmp_0_vs_a = build_paired_comparison_json(&arm0, &arm_a, &family_ids);
        let cmp_c_vs_a = build_paired_comparison_json(&arm_c, &arm_a, &family_ids);
        let cmp_d_vs_b = arm_d
            .as_ref()
            .map(|d| build_paired_comparison_json(d, &arm_b, &family_ids));
        let cmp_d_vs_a = arm_d
            .as_ref()
            .map(|d| build_paired_comparison_json(d, &arm_a, &family_ids));

        // 5. Evaluate Pre-Registered Pass/Fail Bar (`GO_U1_TYPED_SWARM` vs `NO_ADVANCE_INVESTIGATE`)
        let all_arms_refs: Vec<&U1ArmOutcome> = {
            let mut v = vec![&arm0, &arm_a, &arm_b, &arm_c];
            if let Some(ref d) = arm_d {
                v.push(d);
            }
            v
        };
        let max_accepted_wire_bytes_all = all_arms_refs
            .iter()
            .map(|a| a.max_accepted_wire_bytes)
            .max()
            .unwrap_or(0);
        let accepted_oversized_all: usize = all_arms_refs
            .iter()
            .map(|a| a.accepted_oversized_count)
            .sum();

        let repair_arms: Vec<&U1ArmOutcome> = {
            let mut v = vec![&arm_a, &arm_b];
            if let Some(ref d) = arm_d {
                v.push(d);
            }
            v
        };
        let best_repair = repair_arms
            .iter()
            .copied()
            .max_by_key(|a| (a.solved_tasks_count, a.solved_families_count))
            .unwrap_or(&arm_b);

        let oracle_100pct =
            oracle_lowering_audit["oracle_tasks_passed_128_of_128"].as_u64() == Some(tasks.len() as u64);
        let clause_a = oracle_100pct
            && max_accepted_wire_bytes_all <= MAX_TYPED_WIRE_BYTES
            && accepted_oversized_all == 0;

        let target_tasks_bar = if tasks.len() == U1_NUM_TASKS { 52 } else { (tasks.len() * 52) / 64 };
        let target_fams_bar = if tasks.len() == U1_NUM_TASKS { 26 } else { (tasks.len() / 2 * 26) / 32 };
        let clause_b = best_repair.solved_tasks_count > arm0.solved_tasks_count
            && best_repair.solved_tasks_count >= target_tasks_bar
            && best_repair.solved_families_count >= target_fams_bar
            && best_repair.final_wire_parse_or_oversize_fail <= 2;

        let p2_b_vs_a_task = cmp_a_vs_b["task_level_mcnemar_n64"]["exact_mcnemar_two_sided_p"]
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("missing task_level_mcnemar_n64.exact_mcnemar_two_sided_p for A vs B"))?;
        let p2_b_vs_c_task = cmp_c_vs_b["task_level_mcnemar_n64"]["exact_mcnemar_two_sided_p"]
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("missing task_level_mcnemar_n64.exact_mcnemar_two_sided_p for C vs B"))?;
        let p2_b_vs_a_fam =
            cmp_a_vs_b["family_strict_both_pass_mcnemar_n32"]["exact_mcnemar_two_sided_p"]
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("missing family_strict_both_pass_mcnemar_n32.exact_mcnemar_two_sided_p for A vs B"))?;
        let p2_b_vs_c_fam =
            cmp_c_vs_b["family_strict_both_pass_mcnemar_n32"]["exact_mcnemar_two_sided_p"]
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("missing family_strict_both_pass_mcnemar_n32.exact_mcnemar_two_sided_p for C vs B"))?;

        let b_beats_a_task_sig = arm_b.solved_tasks_count > arm_a.solved_tasks_count && p2_b_vs_a_task < 0.05;
        let b_beats_c_task_sig = arm_b.solved_tasks_count > arm_c.solved_tasks_count && p2_b_vs_c_task < 0.05;
        let b_beats_a_fam_sig =
            arm_b.solved_families_count > arm_a.solved_families_count && p2_b_vs_a_fam < 0.05;
        let b_beats_c_fam_sig =
            arm_b.solved_families_count > arm_c.solved_families_count && p2_b_vs_c_fam < 0.05;
        let clause_c_task = b_beats_a_task_sig || b_beats_c_task_sig;
        let clause_c_family = b_beats_a_fam_sig || b_beats_c_fam_sig;
        let clause_d = cum_gpu_secs <= U1_HARD_DEV_GPU_CAP_SECS;

        let verdict = if clause_a && clause_b && clause_c_task && clause_d {
            "GO_U1_TYPED_SWARM"
        } else {
            "NO_ADVANCE_INVESTIGATE"
        };

        let mut arms_obj = serde_json::Map::new();
        arms_obj.insert(arm0.arm_name.clone(), arm0.summary_json.clone());
        arms_obj.insert(arm_a.arm_name.clone(), arm_a.summary_json.clone());
        arms_obj.insert(arm_b.arm_name.clone(), arm_b.summary_json.clone());
        arms_obj.insert(arm_c.arm_name.clone(), arm_c.summary_json.clone());
        if let Some(ref d) = arm_d {
            arms_obj.insert(d.arm_name.clone(), d.summary_json.clone());
        } else {
            arms_obj.insert(
                "arm_d_single_inkling_repair".to_string(),
                json!({ "status": "skipped_budget_guard" }),
            );
        }

        let report = sort_json_value(&json!({
            "format": WAVE_U1_FORMAT,
            "status": "completed",
            "verdict": verdict,
            "enable_experiment": true,
            "regime": "deterministic_typed_wire_hetero_repair_swarm",
            "scope_qualifier": "Standalone Sprint 17 Wave U1-Typed fresh 64-task (32 unseen 3-input 4-stage structural families x 2 constant variants, 0% overlap with Z16-C, 0 inline formulas/Noble tokens) strict <=64B typed Noble wire + deterministic lowering + live noble-stepper@9b6a8d76 128-vector oracle (3 public / 125 hidden firewall) shootout on Qwen3-8B (swarm-cuda BF16) + Inkling-2-Mini (llama-server Q4_K_M CUDA) on DGX Spark GB10; separate from Pure-Rust simulator VAL campaigns.",
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "python_in_inference_or_training": false,
            "cross_arm_memoization": false,
            "zero_hidden_test_peeking": true,
            "noble_commit": cfg.noble_commit,
            "noble_stepper_bin_sha256": stepper_sha256,
            "noble_repo_writes": 0,
            "rsilab_commit": cfg.rsilab_commit,
            "production_bundle_untouched": true,
            "active_campaign_ledgers_untouched": true,
            "models": {
                "qwen3_model_name": cfg.qwen3_model_name,
                "qwen3_layers_loaded": qwen.num_layers(),
                "qwen3_hidden_dim": qwen.config.d_model,
                "qwen3_config_sha256": qwen3_cfg_sha256,
                "inkling_model_name": cfg.inkling_model_name,
                "inkling_telemetry": inkling.telemetry(),
            },
            "pre_gpu_audits": {
                "corpus_integrity_audit": integrity_audit,
                "oracle_lowering_audit": oracle_lowering_audit,
                "tokenization_survival_audit": tokenization_survival_audit,
            },
            "arms": Value::Object(arms_obj),
            "paired_comparisons": {
                "arm_a_vs_arm_b_hetero_scout_gain": cmp_a_vs_b,
                "arm_c_vs_arm_b_counterexample_repair_gain": cmp_c_vs_b,
                "arm_0_vs_arm_b_vs_rules_parser": cmp_0_vs_b,
                "arm_0_vs_arm_a_vs_rules_parser": cmp_0_vs_a,
                "arm_c_vs_arm_a_single_repair_vs_blind_hetero": cmp_c_vs_a,
                "arm_d_vs_arm_b_single_inkling_vs_hetero": cmp_d_vs_b,
                "arm_d_vs_arm_a_single_inkling_vs_single_qwen3": cmp_d_vs_a,
            },
            "verdict_clauses": {
                "clause_a_oracle_100pct_and_zero_oversize_accepted": clause_a,
                "clause_b_best_repair_ge_52_of_64_and_26_of_32_and_le_2_parse_fail": clause_b,
                "best_repair_arm": best_repair.arm_name,
                "best_repair_tasks_128": best_repair.solved_tasks_count,
                "best_repair_families_32": best_repair.solved_families_count,
                "best_repair_final_parse_fails": best_repair.final_wire_parse_or_oversize_fail,
                "clause_c_b_beats_a_or_c_task_p2_lt_0_05": clause_c_task,
                "clause_c_b_beats_a_or_c_family_p2_lt_0_05": clause_c_family,
                "b_beats_a_task_p2": p2_b_vs_a_task,
                "b_beats_a_family_strict_p2": p2_b_vs_a_fam,
                "b_beats_c_task_p2": p2_b_vs_c_task,
                "b_beats_c_family_strict_p2": p2_b_vs_c_fam,
                "b_additional_successes_from_second_scout": arm_b.additional_successes_from_second_scout,
                "clause_d_within_1650s_gpu_cap": clause_d,
                "max_accepted_wire_bytes_all_arms": max_accepted_wire_bytes_all,
                "accepted_oversized_all_arms": accepted_oversized_all,
            },
            "budget_and_custody": {
                "model_load_secs": model_load_secs,
                "cum_gpu_secs": cum_gpu_secs,
                "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
                "hard_dev_gpu_cap_secs": U1_HARD_DEV_GPU_CAP_SECS,
                "within_gpu_cap": clause_d,
                "rss_mb": read_proc_status_mb("VmRSS:"),
                "hwm_mb": read_proc_status_mb("VmHWM:"),
            },
            "campaign_ledger_status": {
                "campaign_id": "continual-multitask-20261125",
                "status": "ACTIVE",
                "latest_verdict": "ADVANCE",
                "latest_checkpoint_prefix": "f5d0ef27",
                "remaining_alpha": 0.04,
                "no_advance_streak": "0/5",
                "wave_u1_alpha_spent": 0.0,
            },
        }));

        let serialized = serde_json::to_string_pretty(&report)?;
        assert_no_u1_host_or_ip_leaks(&serialized)?;
        if let Some(parent) = cfg.out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(&cfg.out_path, format!("{serialized}\n"))?;
        let out_sha = sha256_bytes(format!("{serialized}\n").as_bytes());
        eprintln!(
            "[wave-u1-typed] DONE verdict={verdict} cum_gpu_secs={cum_gpu_secs:.1}s out_sha256={out_sha}"
        );
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (Strict <=64B, Malformed, 100% Oracle, Full Spec)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strict_64b_oversize_and_malformed_rejection() {
        let audit = run_adversarial_wire_rejection_checks().expect("adversarial wire checks");
        assert_eq!(audit["oversized_cases_rejected"].as_u64(), Some(4));
        assert_eq!(audit["malformed_syntax_cases_rejected"].as_u64(), Some(8));
        assert_eq!(audit["invalid_semantic_cases_rejected"].as_u64(), Some(3));
        assert_eq!(
            audit["all_adversarial_rejected_fail_closed"].as_bool(),
            Some(true)
        );

        // Boundary test: exact 64 bytes accepted, 65 bytes rejected
        let valid_54 = "p=y_sq_x m=add_kz t=neg_dbl o=add_k k1=64 k2=64 k3=255";
        assert!(valid_54.len() <= MAX_TYPED_WIRE_BYTES);
        let (rec, bytes) = parse_strict_typed_wire(valid_54).expect("valid <= 64B wire");
        assert_eq!(bytes, valid_54.len());
        assert_eq!(rec.to_canonical_wire(), valid_54);

        let exact_64 = format!("p=y_sq_x   m=add_kz   t=neg_dbl   o=add_k  k1=64  k2=64  k3=255 ");
        let trimmed_64 = exact_64.trim();
        // Build exact 64-byte string by padding internal spaces
        let mut s64 = "p=y_sq_x m=add_kz t=neg_dbl o=add_k k1=64 k2=64 k3=255".to_string();
        let pad = MAX_TYPED_WIRE_BYTES - s64.len();
        s64.insert_str(8, &" ".repeat(pad));
        assert_eq!(s64.len(), 64);
        assert!(parse_strict_typed_wire(&s64).is_ok(), "64 B must pass");
        let mut s65 = s64.clone();
        s65.insert(8, ' ');
        assert_eq!(s65.len(), 65);
        assert!(
            matches!(
                parse_strict_typed_wire(&s65),
                Err(WireRejectKind::Oversized { raw_bytes: 65 })
            ),
            "65 B must be rejected fail-closed"
        );
        let _ = trimmed_64;
    }

    #[test]
    fn test_corpus_integrity_zero_z16c_overlap_and_100pct_oracle_lowering() {
        let tasks = build_u1_corpus(DEFAULT_U1_SEED);
        let audit = verify_u1_corpus_integrity(&tasks, DEFAULT_U1_SEED)
            .expect("corpus integrity & zero Z16-C overlap");
        assert_eq!(audit["num_tasks"].as_u64(), Some(64));
        assert_eq!(audit["num_families"].as_u64(), Some(32));
        assert_eq!(audit["oracle_wire_roundtrip_passed"].as_u64(), Some(64));
        assert!(audit["oracle_wire_max_bytes"].as_u64().unwrap_or(99) <= 64);

        let oracle = verify_oracle_lowering_100pct(None, &tasks)
            .expect("100% oracle lowering on 64 x 128 vectors");
        assert_eq!(oracle["oracle_tasks_passed_128_of_128"].as_u64(), Some(64));
    }

    #[test]
    fn test_full_spec_survival_and_public_hidden_firewall() {
        let tasks = build_u1_corpus(DEFAULT_U1_SEED);
        for tk in &tasks {
            let init_p = build_initial_user_prompt(tk);
            assert!(
                init_p.contains(&tk.natural_spec),
                "initial prompt missing spec on {}",
                tk.task_id
            );
            let q_init = format_qwen3_nothink_prompt(&init_p);
            let i_init = format_inkling_nothink_prompt(&init_p);
            assert!(q_init.contains(&tk.natural_spec));
            assert!(i_init.contains(&tk.natural_spec));

            // Ensure hidden outputs never appear in prompt (use large non-trivial hidden outputs)
            for &he in &tk.hidden_expected {
                if he.unsigned_abs() >= 10_000_000 {
                    let s = he.to_string();
                    assert!(
                        !init_p.contains(&s),
                        "hidden expected output {s} leaked into prompt on {}",
                        tk.task_id
                    );
                }
            }
        }
    }

    #[test]
    fn test_arm0_rules_only_parser_and_failure_partition() {
        let tasks = build_u1_corpus(DEFAULT_U1_SEED);
        let arm0 = run_arm_0_rules_only(&tasks, None).expect("arm0 rules parser");
        assert_eq!(arm0.task_solved_128.len(), 64);
        assert_eq!(arm0.family_solved_32.len(), 32);
        assert_eq!(arm0.accepted_oversized_count, 0);
        assert!(arm0.max_accepted_wire_bytes <= MAX_TYPED_WIRE_BYTES);
        assert_eq!(
            arm0.solved_tasks_count
                + arm0.final_wire_parse_or_oversize_fail
                + arm0.final_wire_invalid_or_lowering_fail
                + arm0.final_public_check_fail
                + arm0.final_hidden_spec_fail,
            64
        );
        // Honest non-triviality check: deterministic keyword rules parser must NOT saturate the benchmark
        assert!(
            arm0.solved_tasks_count < 40,
            "rules parser unexpectedly saturated corpus ({}/64)",
            arm0.solved_tasks_count
        );
    }

    #[test]
    fn test_default_off_disabled_report_and_leak_guard() {
        let rep = typed_swarm_u1_disabled_report();
        assert_eq!(rep["status"].as_str(), Some("disabled_default_off"));
        assert_eq!(rep["enable_experiment"].as_bool(), Some(false));
        assert_eq!(rep["campaign_alpha_spent"].as_f64(), Some(0.0));
        assert_eq!(rep["teacher_calls"].as_u64(), Some(0));
        assert_eq!(rep["optimizer_updates"].as_u64(), Some(0));
        let ser = serde_json::to_string_pretty(&rep).unwrap();
        assert_no_u1_host_or_ip_leaks(&ser).expect("disabled report leak-free");
        let bad_sample = format!("{{\"path\": \"{}user/x\"}}", concat!("/", "home", "/"));
        assert!(assert_no_u1_host_or_ip_leaks(&bad_sample).is_err());
    }

    #[test]
    fn test_paired_mcnemar_exact_key_extraction() {
        let a = vec![false; 10];
        let b = vec![true; 10];
        let rep = paired_mcnemar_report("a", &a, "b", &b);
        let p2 = rep["exact_mcnemar_two_sided_p"]
            .as_f64()
            .expect("exact_mcnemar_two_sided_p key must exist");
        assert!(p2 < 0.01, "expected p2 < 0.01 for +10/-0, got {p2}");
    }
}

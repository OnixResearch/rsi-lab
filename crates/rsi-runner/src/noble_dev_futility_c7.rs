#![forbid(unsafe_code)]

//! Sprint 17 Wave `C7-Dev`: DEV-Only Difficulty Ladder (`L1 / L2 / L3`) + 100% Live
//! `noble-stepper @ 9b6a8d76` Positive Control + True Producer-Comparison Lineage
//! (`G0 -> G1 -> G2` vs `frozen_G0_producer_ctrl`) + Strict 4-Clause DEV Futility Gate
//! for Noble `1.5B` Flat Wake-Sleep (**ZERO External Lockbox Spent!**).
//!
//! Pure Rust + CUDA (`python_in_inference_or_training = false`, `noble_repo_writes = 0`,
//! `external_lockboxes_spent = 0`, `campaign_alpha_spent = 0.0`, `teacher_calls = 0`,
//! `used_canonical_fallback = false`, `reference_solutions_injected = 0`, strictly
//! default-off `--enable-experiment`, runtime GPU wall-time `bail!` at `1,620s`).

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::{
    RetentionProbe, assert_no_host_local_paths, build_dev_retention_anchors,
    build_eval_retention_probes,
};
use crate::looped_wsp::SplitMix64;
use crate::noble_flat_lineage_c6::build_c6_independent_32_retention_probes;
use crate::noble_lang_bench::{NobleProgram, compile_noble_skill};
use crate::noble_wake_sleep_c1::{
    C1Split, NobleC1Task, NobleConstrainedState, eval_noble_bv64_full, extract_solve_body_tokens,
    verify_candidate_public_only,
};
use crate::noble_wake_sleep_c3::LiveNobleStepperAdapter;
use crate::noble_wake_sleep_c5::{
    aggregate_word0_calibration, compute_word0_calibration_sample, extract_spec_ints_c5,
    word0_starter_tag,
};
use crate::skill_cache::{assert_writable_skill_cache_dir, parse_llm_integer_answer};
use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_bytes;
use rsi_governance::godel_corpus::{
    CanonicalRecipeCodec, StackEffectSignature, SwarmHashMemoTable, TermHash,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::egglog_skills::{capture_birth_drift_probe_logits, retention_chat_prompt};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::LlmTaskSolver;
#[cfg(feature = "cuda")]
use swarm_cuda::UpperWeightsSnapshot;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{
    AnchorNullspaceBasis, CachedPrefixSample, DeepLoraAdapters, DeepLoraConfig, TrainingSample,
    build_anchor_nullspace_basis, cache_prefix_samples, capture_anchor_activations,
    merge_deep_lora_into_model, train_deep_lora_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::max_abs_diff;
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants, Config, Default-Off Report & Security Firewalls
// ---------------------------------------------------------------------------

pub const WAVE_C7_FORMAT: &str = "rwkv-clm-noble-dev-futility-c7/1";
pub const DEFAULT_C7_RUN_ROOT: &str = "runs/wave-c7/20261130-noble-dev-futility";
pub const DEFAULT_C7_EVIDENCE_OUT: &str = "data/evidence/wave_c7_noble_dev_futility.json";
pub const DEFAULT_C7_SEEDS: [u64; 3] = [20_261_130_701, 20_261_130_702, 20_261_130_703];
pub const CANONICAL_COMMON_INPUT_SEED_C7: u64 = 0xC7CA_4012_8000_0001;
pub const DEFAULT_C7_NOBLE_COMMIT: &str = "9b6a8d76";
pub const DEFAULT_C7_LAYER_START: usize = 12;
pub const DEFAULT_C7_LORA_RANK: usize = 16;
pub const DEFAULT_C7_GRAD_ACCUM: usize = 4;
pub const DEFAULT_C7_GEN0_STEPS: usize = 100;
pub const DEFAULT_C7_STAGE_STEPS: usize = 12;
pub const DEFAULT_C7_WAKE_BATCH_SIZE: usize = 128;
pub const DEFAULT_C7_WAKE_PASSES: usize = 3;
pub const DEFAULT_C7_PROBE_WAKE_PASSES: usize = 2;
pub const DEFAULT_C7_TIER_WAKE_PASSES: usize = 1;
pub const DEFAULT_C7_MAX_NEW_TOKENS: usize = 64;
pub const DEFAULT_C7_GPU_BAIL_CAP_SECS: f64 = 1_620.0;
pub const DEFAULT_C7_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_C7_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_C7_WAKE_EARLY_WORD_STEPS: usize = 4;
pub const DEFAULT_C7_WAKE_EARLY_TOP_K: usize = 32;
pub const DEFAULT_C7_WAKE_LATE_TOP_K: usize = 8;
pub const DEFAULT_C7_WAKE_TOP_P: f64 = 0.96;
pub const DEFAULT_C7_WAKE_TEMP_LADDER: [f64; 4] = [0.80, 1.00, 1.25, 1.50];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleDevFutilityC7Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub noble_stepper_bin: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seeds: Vec<u64>,
    pub layer_start: usize,
    pub lora_rank: usize,
    pub grad_accum: usize,
    pub gen0_steps: usize,
    pub stage_steps: usize,
    pub wake_batch_size: usize,
    pub wake_passes: usize,
    pub probe_wake_passes: usize,
    pub tier_wake_passes: usize,
    pub max_new_tokens: usize,
    pub gpu_bail_cap_secs: f64,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for NobleDevFutilityC7Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_C7_RUN_ROOT),
            results_out: Some(PathBuf::from(DEFAULT_C7_EVIDENCE_OUT)),
            rwkv7_dir: None,
            noble_stepper_bin: None,
            max_rwkv7_layers: None,
            require_cuda: true,
            seeds: DEFAULT_C7_SEEDS.to_vec(),
            layer_start: DEFAULT_C7_LAYER_START,
            lora_rank: DEFAULT_C7_LORA_RANK,
            grad_accum: DEFAULT_C7_GRAD_ACCUM,
            gen0_steps: DEFAULT_C7_GEN0_STEPS,
            stage_steps: DEFAULT_C7_STAGE_STEPS,
            wake_batch_size: DEFAULT_C7_WAKE_BATCH_SIZE,
            wake_passes: DEFAULT_C7_WAKE_PASSES,
            probe_wake_passes: DEFAULT_C7_PROBE_WAKE_PASSES,
            tier_wake_passes: DEFAULT_C7_TIER_WAKE_PASSES,
            max_new_tokens: DEFAULT_C7_MAX_NEW_TOKENS,
            gpu_bail_cap_secs: DEFAULT_C7_GPU_BAIL_CAP_SECS,
            gpu_wall_cap_secs: DEFAULT_C7_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_C7_NOBLE_COMMIT.into(),
            rsilab_commit: "unpinned".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_C7_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "external_lockboxes_spent": 0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "ground_truth_peeking": false,
        "used_canonical_fallback": false,
        "reference_solutions_injected": 0,
        "gpu_wall_secs": 0.0,
        "noble_commit": DEFAULT_C7_NOBLE_COMMIT,
        "message": "noble-dev-futility-c7 is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_writable_c7_path(path: &Path, label: &str) -> Result<()> {
    let norm = path.to_string_lossy().replace('\\', "/");
    let is_c7_evidence =
        norm.starts_with("data/evidence/wave_c7_") || norm.contains("/data/evidence/wave_c7_");
    if !is_c7_evidence {
        assert_writable_skill_cache_dir(path, label)?;
        assert_writable_autonomous_loop_dir(path, label)?;
    }
    let lower = norm.to_ascii_lowercase();
    for forbidden in [
        "ratchet.json",
        "data/registry.jsonl",
        "data/campaigns/",
        "runs/coord/r2/best",
        "val_pool",
        "/val/",
        "/git/noble",
        "environment-lab",
    ] {
        if lower.contains(forbidden) {
            bail!("Wave C7-Dev write firewall refused `{label}` at `{norm}` (matched `{forbidden}`)");
        }
    }
    Ok(())
}

pub fn assert_no_c7_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    let forbidden = [
        concat!("192", ".", "168", "."),
        concat!("100", ".", "64", "."),
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-a"),
        concat!("cluster-host", "-b"),
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "root", "/"),
        concat!("/", "nix", "/", "store", "/"),
        concat!("/", "tmp", "/"),
        concat!("/", "mnt", "/"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave C7-Dev leak firewall blocked forbidden fragment `{pat}` in output report");
        }
    }
    Ok(())
}

/// Hard runtime GPU wall-clock guard: called BEFORE every seed and every GPU stage.
/// Immediately `bail!`s cleanly if elapsed or projected elapsed time would exceed `bail_cap_secs`.
pub fn check_gpu_wall_cap(
    elapsed_secs: f64,
    projected_stage_secs: f64,
    bail_cap_secs: f64,
    stage_label: &str,
) -> Result<()> {
    if !elapsed_secs.is_finite()
        || !projected_stage_secs.is_finite()
        || !bail_cap_secs.is_finite()
        || bail_cap_secs <= 0.0
    {
        bail!("Wave C7-Dev GPU wall-cap guard received non-finite/non-positive timing parameter");
    }
    if elapsed_secs >= bail_cap_secs {
        bail!(
            "Wave C7-Dev runtime GPU cap exceeded before `{stage_label}`: elapsed={elapsed_secs:.1}s >= bail_cap={bail_cap_secs:.1}s"
        );
    }
    let projected_total = elapsed_secs + projected_stage_secs.max(0.0);
    if projected_total > bail_cap_secs {
        bail!(
            "Wave C7-Dev projected GPU wall time exceeds cap before `{stage_label}`: elapsed={elapsed_secs:.1}s + projected={projected_stage_secs:.1}s = {projected_total:.1}s > bail_cap={bail_cap_secs:.1}s"
        );
    }
    Ok(())
}

/// Streaming SHA-256 over actual merged BF16 weight bytes (`o_proj`, `ffn_key`, `ffn_val`, and
/// optional `lm_head`). Never hashes metadata strings — every bit of BF16 weights is bound!
pub fn hash_bf16_layer_slices(
    layer_start: usize,
    layer_end: usize,
    layers: &[(usize, &[u16], &[u16], &[u16])],
    lm_head: Option<&[u16]>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"rwkv7-bf16-upper-weights-sha256/v1\0");
    hasher.update((layer_start as u64).to_le_bytes());
    hasher.update((layer_end as u64).to_le_bytes());
    hasher.update((layers.len() as u64).to_le_bytes());
    for &(layer_idx, o_proj, ffn_key, ffn_val) in layers {
        hasher.update((layer_idx as u64).to_le_bytes());
        hasher.update((o_proj.len() as u64).to_le_bytes());
        for &w in o_proj {
            hasher.update(w.to_le_bytes());
        }
        hasher.update((ffn_key.len() as u64).to_le_bytes());
        for &w in ffn_key {
            hasher.update(w.to_le_bytes());
        }
        hasher.update((ffn_val.len() as u64).to_le_bytes());
        for &w in ffn_val {
            hasher.update(w.to_le_bytes());
        }
    }
    if let Some(lm) = lm_head {
        hasher.update([1u8]);
        hasher.update((lm.len() as u64).to_le_bytes());
        for &w in lm {
            hasher.update(w.to_le_bytes());
        }
    } else {
        hasher.update([0u8]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

#[cfg(feature = "cuda")]
pub fn hash_upper_weights_snapshot(snap: &UpperWeightsSnapshot) -> String {
    let slices: Vec<(usize, &[u16], &[u16], &[u16])> = snap
        .layers
        .iter()
        .map(|l| {
            (
                l.layer,
                l.o_proj.as_slice(),
                l.ffn_key.as_slice(),
                l.ffn_val.as_slice(),
            )
        })
        .collect();
    hash_bf16_layer_slices(
        snap.layer_start,
        snap.layer_end,
        &slices,
        snap.lm_head.as_deref(),
    )
}

// ---------------------------------------------------------------------------
// Shared Canonical 128 x 4 Common-Input Matrix & Semantic Fingerprints
// ---------------------------------------------------------------------------

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn range_i64(&mut self, lo: i64, hi_inclusive: i64) -> i64 {
        let span = (hi_inclusive - lo) as u64 + 1;
        lo + (self.next_u64() % span) as i64
    }
}

/// ONE shared canonical `128 x 4` input matrix used identically for common-input semantic
/// fingerprinting, live `noble-stepper @ 9b6a8d76` Positive Control, Wake admission, and DEV eval.
pub fn canonical_common_128_inputs_c7() -> Vec<[i64; 4]> {
    let mut rng = Rng64::new(CANONICAL_COMMON_INPUT_SEED_C7);
    let mut out = Vec::with_capacity(128);
    let fixed: [[i64; 4]; 8] = [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, -1, 2, -2],
        [-3, 5, -7, 11],
        [13, -17, 19, -23],
    ];
    out.extend_from_slice(&fixed);
    while out.len() < 128 {
        let idx = out.len();
        let (lo, hi) = if idx < 64 {
            (-19, 19)
        } else if idx < 112 {
            (-127, 127)
        } else {
            (-4096, 4096)
        };
        out.push([
            rng.range_i64(lo, hi),
            rng.range_i64(lo, hi),
            rng.range_i64(lo, hi),
            rng.range_i64(lo, hi),
        ]);
    }
    out
}

pub fn semantic_128vec_checksum_from_outputs(outputs: &[i64]) -> (String, u64) {
    let mut bytes = Vec::with_capacity(outputs.len() * 8);
    let mut fold = 0x9E37_79B9_7F4A_7C15_u64;
    for &v in outputs {
        bytes.extend_from_slice(&v.to_le_bytes());
        fold = fold.rotate_left(7) ^ (v as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    (sha256_bytes(&bytes), fold)
}

pub fn compute_common_input_semantic_hash_c7(
    noble_src: &str,
    param_names: &[String],
) -> Result<(String, u64)> {
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let compiled = compile_noble_skill(noble_src, param_names, "sem_probe_c7", &empty_lib)
        .map_err(|e| anyhow::anyhow!("compile_noble_skill failed: {e}"))?;
    let common = canonical_common_128_inputs_c7();
    let k = param_names.len();
    let mut outs = Vec::with_capacity(128);
    for row in &common {
        let y = eval_noble_bv64_full(&compiled, &row[..k], &empty_lib)
            .map_err(|e| anyhow::anyhow!("eval_noble_bv64_full failed: {e}"))?;
        outs.push(y);
    }
    Ok(semantic_128vec_checksum_from_outputs(&outs))
}

// ---------------------------------------------------------------------------
// Pure Flat-Stack 4-Slot Compositional Noble Grammar (100% Native
// `noble-stepper @ 9b6a8d76`, ZERO `[` / `]` / `dip`, ZERO opaque `lib_*`!)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PairIdiomC7 {
    SqDiff = 0,
    SqSum = 1,
    Prod = 2,
    SumSq = 3,
    DiffSq = 4,
    SumMulX = 5,
}

impl PairIdiomC7 {
    pub fn name(self) -> &'static str {
        match self {
            Self::SqDiff => "sq_diff",
            Self::SqSum => "sq_sum",
            Self::Prod => "prod",
            Self::SumSq => "sum_sq",
            Self::DiffSq => "diff_sq",
            Self::SumMulX => "sum_mul_x",
        }
    }

    pub fn eval(self, x: i64, y: i64) -> i64 {
        match self {
            Self::SqDiff => {
                let d = x.wrapping_sub(y);
                d.wrapping_mul(d)
            }
            Self::SqSum => {
                let s = x.wrapping_add(y);
                s.wrapping_mul(s)
            }
            Self::Prod => x.wrapping_mul(y),
            Self::SumSq => x.wrapping_mul(x).wrapping_add(y.wrapping_mul(y)),
            Self::DiffSq => x.wrapping_mul(x).wrapping_sub(y.wrapping_mul(y)),
            Self::SumMulX => x.wrapping_mul(x.wrapping_add(y)),
        }
    }

    pub fn spec_str(self, vx: &str, vy: &str) -> String {
        match self {
            Self::SqDiff => format!("({vx} - {vy})^2"),
            Self::SqSum => format!("({vx} + {vy})^2"),
            Self::Prod => format!("({vx} * {vy})"),
            Self::SumSq => format!("({vx}^2 + {vy}^2)"),
            Self::DiffSq => format!("({vx}^2 - {vy}^2)"),
            Self::SumMulX => format!("{vx} * ({vx} + {vy})"),
        }
    }

    /// Pure flat-stack tokens natively executed by `noble-stepper @ 9b6a8d76` (`StatelessEvalPool`)
    /// AND identical under `compile_noble_skill` / `eval_noble_bv64_full`!
    pub fn flat_noble_tokens(self) -> &'static [&'static str] {
        match self {
            Self::SqDiff => &["-", "dup", "*"],
            Self::SqSum => &["+", "dup", "*"],
            Self::Prod => &["*"],
            Self::SumSq => &["dup", "*", "swap", "dup", "*", "+"],
            Self::DiffSq => &["dup", "*", "swap", "dup", "*", "swap", "-"],
            Self::SumMulX => &["over", "+", "*"],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OuterOpC7 {
    Add = 0,
    Sub = 1,
    Mul = 2,
}

impl OuterOpC7 {
    pub fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
        }
    }
    pub fn eval(self, l: i64, r: i64) -> i64 {
        match self {
            Self::Add => l.wrapping_add(r),
            Self::Sub => l.wrapping_sub(r),
            Self::Mul => l.wrapping_mul(r),
        }
    }
    pub fn sym(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
        }
    }
    /// Stack on entry is `[r, l]` (top = `l`, second = `r`).
    pub fn flat_noble_tokens(self) -> &'static [&'static str] {
        match self {
            Self::Add => &["+"],
            Self::Sub => &["swap", "-"],
            Self::Mul => &["*"],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TailOpC7 {
    AddK = 0,
    SubK = 1,
    DblAddK = 2,
}

impl TailOpC7 {
    pub fn name(self) -> &'static str {
        match self {
            Self::AddK => "add_k",
            Self::SubK => "sub_k",
            Self::DblAddK => "dbl_add_k",
        }
    }
    pub fn eval(self, z: i64, k: i64) -> i64 {
        match self {
            Self::AddK => z.wrapping_add(k),
            Self::SubK => z.wrapping_sub(k),
            Self::DblAddK => z.wrapping_add(z).wrapping_add(k),
        }
    }
    pub fn norm_tokens(self) -> &'static [&'static str] {
        match self {
            Self::AddK => &["<K>", "+"],
            Self::SubK => &["<K>", "-"],
            Self::DblAddK => &["dup", "+", "<K>", "+"],
        }
    }
}

pub type FamilySpecC7 = (PairIdiomC7, OuterOpC7, PairIdiomC7, TailOpC7);

pub fn idiom_edit_distance_c7(a: &[&str; 4], b: &[&str; 4]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
}

pub fn min_idiom_edit_distance_vs_pool(tup: &[&str; 4], pool: &[[String; 4]]) -> usize {
    pool.iter()
        .map(|b| {
            let b_ref = [b[0].as_str(), b[1].as_str(), b[2].as_str(), b[3].as_str()];
            idiom_edit_distance_c7(tup, &b_ref)
        })
        .min()
        .unwrap_or(4)
}

/// Filter `NobleConstrainedState::valid_next_words()` strictly to pure flat-stack BV64 words
/// supported natively by `noble-stepper @ 9b6a8d76` (`StatelessEvalPool`), PLUS `]` strictly as
/// the outer `def solve [ ... ]` closing terminator (because `[` is excluded, quotation depth is
/// always 0 and `]` only terminates a complete stack-valid `[I64]` program!). Removes `[`, `dip`,
/// boolean ops, and opaque `lib_*` tokens.
pub fn filter_flat_stepper_bv64_words(raw_valid: Vec<String>) -> Vec<String> {
    let filtered: Vec<String> = raw_valid
        .iter()
        .filter(|w| {
            matches!(
                w.as_str(),
                "]" | "+" | "-" | "*" | "dup" | "swap" | "over" | "rot"
            ) || w.parse::<i64>().is_ok()
        })
        .cloned()
        .collect();
    if filtered.is_empty() {
        raw_valid
    } else {
        filtered
    }
}

/// Compact flat Noble prompt (~62 tokens, preserving full spec + all 4 public checks + stack order)
/// used identically in training, greedy DEV eval, and B=128 Wake search.
pub fn build_c7_flat_noble_prompt(task: &NobleC1Task) -> String {
    let params_str = task.param_names.join(" ");
    let checks_str: String = task
        .public_checks
        .iter()
        .map(|(args, out)| {
            let a_str: Vec<String> = args.iter().map(|v| v.to_string()).collect();
            format!("({})->{out}", a_str.join(","))
        })
        .collect::<Vec<_>>()
        .join("; ");
    format!(
        "User: Noble 64-bit `def solve [ ... ]` (stack: {params_str}).\n\
Spec: {}\n\
Checks: {checks_str}.\n\
Assistant: def solve [",
        task.spec_text
    )
}

#[derive(Debug, Clone)]
pub struct C7Task {
    pub inner: NobleC1Task,
    pub tier_label: String,
    pub family_index: usize,
    pub variant_index: usize,
    pub idiom_tuple: [String; 4],
    pub norm_tokens: Vec<String>,
    pub min_edit_dist_vs_bootstrap: usize,
    pub semantic_128vec_sha256: String,
}

#[allow(clippy::type_complexity)]
fn synth_flat_4arg(
    left: PairIdiomC7,
    op: OuterOpC7,
    right: PairIdiomC7,
    tail: TailOpC7,
    k: i64,
) -> (
    String,
    [&'static str; 4],
    Vec<&'static str>,
    String,
    String,
    Box<dyn Fn(&[i64]) -> i64>,
) {
    let fam = format!(
        "{}_{}_{}_{}",
        left.name(),
        op.name(),
        right.name(),
        tail.name()
    );
    let tup = [left.name(), op.name(), right.name(), tail.name()];
    let mut norm = Vec::new();
    norm.extend_from_slice(right.flat_noble_tokens());
    norm.push("rot");
    norm.push("rot");
    norm.extend_from_slice(left.flat_noble_tokens());
    norm.extend_from_slice(op.flat_noble_tokens());
    norm.extend_from_slice(tail.norm_tokens());

    let l_s = left.spec_str("a", "b");
    let r_s = right.spec_str("c", "d");
    let o_s = op.sym();
    let spec = match tail {
        TailOpC7::AddK => format!("Compute {l_s} {o_s} {r_s} + {k}."),
        TailOpC7::SubK => format!("Compute {l_s} {o_s} {r_s} - {k}."),
        TailOpC7::DblAddK => format!("Compute 2 * ({l_s} {o_s} {r_s}) + {k}."),
    };

    let mut toks: Vec<String> = Vec::new();
    toks.extend(right.flat_noble_tokens().iter().map(|s| (*s).to_string()));
    toks.push("rot".into());
    toks.push("rot".into());
    toks.extend(left.flat_noble_tokens().iter().map(|s| (*s).to_string()));
    toks.extend(op.flat_noble_tokens().iter().map(|s| (*s).to_string()));
    match tail {
        TailOpC7::AddK => {
            toks.push(k.to_string());
            toks.push("+".into());
        }
        TailOpC7::SubK => {
            toks.push(k.to_string());
            toks.push("-".into());
        }
        TailOpC7::DblAddK => {
            toks.push("dup".into());
            toks.push("+".into());
            toks.push(k.to_string());
            toks.push("+".into());
        }
    }
    let noble = format!("def solve [ {} ]", toks.join(" "));
    let eval_fn = Box::new(move |args: &[i64]| {
        let l = left.eval(args[0], args[1]);
        let r = right.eval(args[2], args[3]);
        let z = op.eval(l, r);
        tail.eval(z, k)
    });
    (fam, tup, norm, spec, noble, eval_fn)
}

#[allow(clippy::too_many_arguments)]
fn build_verified_c7_task(
    task_id: String,
    split: C1Split,
    tier_label: &str,
    family: String,
    family_index: usize,
    variant_index: usize,
    idiom_tuple: [&str; 4],
    norm_tokens: &[&str],
    min_edit_dist_vs_bootstrap: usize,
    spec_text: String,
    reference_noble_flat: String,
    eval_ref_fn: impl Fn(&[i64]) -> i64,
    check_seed: u64,
) -> Result<C7Task> {
    let param_names: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let compiled = compile_noble_skill(&reference_noble_flat, &param_names, &task_id, &empty_lib)
        .map_err(|e| {
            anyhow::anyhow!("Noble typecheck failed on {task_id} (`{reference_noble_flat}`): {e}")
        })?;
    // Strictly verify ZERO `[`, `]`, `dip`, or `lib_` tokens in every flat-stack task!
    let body_toks = extract_solve_body_tokens(&reference_noble_flat)
        .map_err(|e| anyhow::anyhow!("body parse failed on {task_id}: {e}"))?;
    for w in &body_toks {
        if matches!(w.as_str(), "[" | "]" | "dip") || w.starts_with("lib_") {
            bail!("Wave C7-Dev flat-stack invariant violated on {task_id}: forbidden token `{w}`");
        }
    }
    let common_inputs = canonical_common_128_inputs_c7();
    let mut vectors = Vec::with_capacity(128);
    let mut expected = Vec::with_capacity(128);
    for (vi, row) in common_inputs.iter().enumerate() {
        let args = row.to_vec();
        let y_ref = eval_ref_fn(&args);
        let y_nob = eval_noble_bv64_full(&compiled, &args, &empty_lib)
            .map_err(|e| anyhow::anyhow!("Noble eval failed on {task_id} vec {vi}: {e}"))?;
        if y_ref != y_nob {
            bail!("128-vector BV64 mismatch on {task_id} vec {vi}: ref={y_ref}, noble={y_nob}");
        }
        vectors.push(args);
        expected.push(y_nob);
    }
    let (semantic_128vec_sha256, semantic_checksum_u64) =
        semantic_128vec_checksum_from_outputs(&expected);

    let mut rng = Rng64::new(check_seed ^ 0x5055_4243_C700);
    let mut public_checks = Vec::with_capacity(4);
    for p_i in 0..4 {
        let (lo, hi) = match p_i {
            0 => (1, 7),
            1 => (-6, 6),
            2 => (-9, 9),
            _ => (-13, 13),
        };
        let args: Vec<i64> = (0..4).map(|_| rng.range_i64(lo, hi)).collect();
        let y = eval_ref_fn(&args);
        public_checks.push((args, y));
    }

    let normalized_ast_sha256 = sha256_bytes(compiled.canonical_source.as_bytes());
    let prompt_preview = format!("{}|{}", param_names.join(","), spec_text);
    let prompt_sha256 = sha256_bytes(prompt_preview.as_bytes());

    let inner = NobleC1Task {
        task_id,
        split,
        family,
        param_names,
        spec_text,
        public_checks,
        hidden_vectors_128: vectors,
        hidden_expected_128: expected,
        semantic_checksum_u64,
        reference_dsl: String::new(),
        reference_noble_flat,
        reference_noble_tokens: compiled.code_tokens,
        normalized_ast_sha256,
        prompt_sha256,
        is_pure_ngraph_i64: true,
    };
    Ok(C7Task {
        inner,
        tier_label: tier_label.to_string(),
        family_index,
        variant_index,
        idiom_tuple: [
            idiom_tuple[0].into(),
            idiom_tuple[1].into(),
            idiom_tuple[2].into(),
            idiom_tuple[3].into(),
        ],
        norm_tokens: norm_tokens.iter().map(|s| (*s).to_string()).collect(),
        min_edit_dist_vs_bootstrap,
        semantic_128vec_sha256,
    })
}

#[derive(Debug, Clone)]
pub struct C7CorpusBundle {
    pub bootstrap: Vec<C7Task>,
    pub dev_eval: Vec<C7Task>,
    pub l1_eval: Vec<C7Task>,
    pub l2_eval: Vec<C7Task>,
    pub l3_eval: Vec<C7Task>,
    pub fixed_wake_probe: Vec<C7Task>,
    pub forge_1: Vec<C7Task>,
    pub forge_2: Vec<C7Task>,
    pub forge_3: Vec<C7Task>,
    pub hygiene_report: Value,
}

pub fn build_c7_corpus(seed: u64) -> Result<C7CorpusBundle> {
    use OuterOpC7::*;
    use PairIdiomC7::*;
    use TailOpC7::*;

    // 16 Bootstrap families teaching EVERY Left(6), Outer(3), Right(6), Tail(3) symbol & every word-0 starter
    let boot_specs: [FamilySpecC7; 16] = [
        (SqDiff, Add, SqDiff, AddK),
        (SqDiff, Add, SqSum, AddK),
        (SqSum, Add, Prod, AddK),
        (SqSum, Add, SqDiff, AddK),
        (Prod, Add, SqSum, AddK),
        (Prod, Add, Prod, AddK),
        (SumSq, Add, SqDiff, AddK),
        (DiffSq, Add, SqSum, AddK),
        (SumMulX, Add, Prod, AddK),
        (SqDiff, Add, SumSq, AddK),
        (SqSum, Add, DiffSq, AddK),
        (Prod, Add, SumMulX, AddK),
        (SqDiff, Sub, Prod, AddK),
        (SqSum, Mul, SqDiff, AddK),
        (Prod, Add, SqDiff, SubK),
        (SqDiff, Add, SqSum, DblAddK),
    ];
    let boot_tuples: Vec<[String; 4]> = boot_specs
        .iter()
        .map(|&(l, o, r, t)| [l.name().into(), o.name().into(), r.name().into(), t.name().into()])
        .collect();

    // 12 Forge-1 families (exact min edit_dist == 1 vs Bootstrap)
    let forge1_specs: [FamilySpecC7; 12] = [
        (SumSq, Add, SqSum, AddK),
        (DiffSq, Add, Prod, AddK),
        (SumMulX, Add, SqDiff, AddK),
        (SqSum, Add, SumSq, AddK),
        (Prod, Add, DiffSq, AddK),
        (SqDiff, Add, SumMulX, AddK),
        (SqSum, Sub, Prod, AddK),
        (Prod, Sub, SqSum, AddK),
        (SqDiff, Mul, SqSum, AddK),
        (Prod, Mul, Prod, AddK),
        (SqDiff, Add, SqDiff, SubK),
        (SqSum, Add, Prod, DblAddK),
    ];
    let forge1_tuples: Vec<[String; 4]> = forge1_specs
        .iter()
        .map(|&(l, o, r, t)| [l.name().into(), o.name().into(), r.name().into(), t.name().into()])
        .collect();

    // 12 Forge-2 families (exact min edit_dist == 2 vs Bootstrap AND == 1 vs Forge-1)
    let forge2_specs: [FamilySpecC7; 12] = [
        (SqDiff, Add, Prod, SubK),
        (SqDiff, Sub, SqDiff, SubK),
        (SqDiff, Mul, DiffSq, AddK),
        (SqSum, Add, SumSq, DblAddK),
        (SqSum, Sub, Prod, DblAddK),
        (SqSum, Mul, Prod, DblAddK),
        (Prod, Sub, SqSum, SubK),
        (Prod, Sub, DiffSq, AddK),
        (Prod, Mul, DiffSq, AddK),
        (SumSq, Sub, SqSum, AddK),
        (DiffSq, Add, Prod, SubK),
        (SumMulX, Add, SqDiff, DblAddK),
    ];
    let forge2_tuples: Vec<[String; 4]> = forge2_specs
        .iter()
        .map(|&(l, o, r, t)| [l.name().into(), o.name().into(), r.name().into(), t.name().into()])
        .collect();

    // 12 Forge-3 families (exact min edit_dist == 3 vs Bootstrap AND == 1 vs Forge-2)
    let forge3_specs: [FamilySpecC7; 12] = [
        (SqDiff, Mul, DiffSq, SubK),
        (SqSum, Sub, SqSum, SubK),
        (SqSum, Sub, SumSq, DblAddK),
        (SqSum, Sub, SumMulX, DblAddK),
        (Prod, Sub, DiffSq, DblAddK),
        (Prod, Mul, DiffSq, DblAddK),
        (SumSq, Sub, SqSum, SubK),
        (SumSq, Mul, Prod, DblAddK),
        (DiffSq, Mul, Prod, SubK),
        (DiffSq, Mul, Prod, DblAddK),
        (SumMulX, Sub, SqDiff, DblAddK),
        (SumMulX, Sub, SqSum, SubK),
    ];

    // 8 unseen L1 families (exact min edit_dist == 1 vs Bootstrap)
    let l1_specs: [FamilySpecC7; 8] = [
        (SqDiff, Add, SqDiff, DblAddK),
        (SqDiff, Sub, SqSum, DblAddK),
        (SqSum, Add, SqDiff, DblAddK),
        (SqSum, Mul, SqSum, AddK),
        (Prod, Add, SumSq, AddK),
        (Prod, Mul, SumMulX, AddK),
        (DiffSq, Add, SqDiff, AddK),
        (SumMulX, Add, SqDiff, SubK),
    ];

    // 8 unseen L2 families (exact min edit_dist == 2 vs Bootstrap)
    let l2_specs: [FamilySpecC7; 8] = [
        (SqDiff, Add, DiffSq, SubK),
        (SqDiff, Mul, DiffSq, DblAddK),
        (SqSum, Mul, SqSum, DblAddK),
        (Prod, Sub, SumMulX, SubK),
        (SumSq, Add, DiffSq, SubK),
        (SumSq, Mul, SumSq, AddK),
        (DiffSq, Sub, DiffSq, AddK),
        (SumMulX, Sub, SqDiff, AddK),
    ];

    // 8 unseen L3 families (exact min edit_dist == 3 >= 3 vs Bootstrap)
    let l3_specs: [FamilySpecC7; 8] = [
        (SqDiff, Mul, SumMulX, SubK),
        (SumSq, Sub, SumSq, SubK),
        (SumSq, Mul, SqSum, SubK),
        (SumSq, Mul, DiffSq, DblAddK),
        (DiffSq, Sub, DiffSq, SubK),
        (DiffSq, Mul, DiffSq, SubK),
        (SumMulX, Sub, SumSq, DblAddK),
        (SumMulX, Mul, SumSq, SubK),
    ];

    // 16 unseen FixedWakeProbe families: 8 L1 (edit_dist == 1) + 8 L2 (edit_dist == 2)
    let probe_l1_specs: [FamilySpecC7; 8] = [
        (SqDiff, Add, SumSq, DblAddK),
        (SqDiff, Sub, SumMulX, AddK),
        (SqSum, Add, DiffSq, DblAddK),
        (Prod, Add, SqDiff, AddK),
        (Prod, Sub, SqDiff, SubK),
        (SumSq, Add, SumSq, AddK),
        (DiffSq, Add, DiffSq, AddK),
        (SumMulX, Add, SumSq, AddK),
    ];
    let probe_l2_specs: [FamilySpecC7; 8] = [
        (SqDiff, Sub, SumMulX, SubK),
        (SqSum, Sub, SqSum, AddK),
        (Prod, Add, DiffSq, DblAddK),
        (Prod, Mul, SumSq, SubK),
        (SumSq, Sub, SumSq, AddK),
        (DiffSq, Add, SumMulX, SubK),
        (DiffSq, Mul, DiffSq, AddK),
        (SumMulX, Mul, SqDiff, SubK),
    ];

    let mut used_ids: BTreeSet<String> = BTreeSet::new();
    let mut used_prompts: BTreeSet<String> = BTreeSet::new();
    let mut used_asts: BTreeSet<String> = BTreeSet::new();
    let mut used_sem_shas: BTreeSet<String> = BTreeSet::new();

    let mut register = |task: &C7Task| -> Result<()> {
        if !used_ids.insert(task.inner.task_id.clone())
            || !used_prompts.insert(task.inner.prompt_sha256.clone())
            || !used_asts.insert(task.inner.normalized_ast_sha256.clone())
            || !used_sem_shas.insert(task.semantic_128vec_sha256.clone())
        {
            bail!("Wave C7-Dev corpus collision on task `{}`", task.inner.task_id);
        }
        Ok(())
    };

    // 1. Bootstrap (16 families x 16 constants k=2..=17 = 256 tasks)
    let mut bootstrap = Vec::with_capacity(256);
    for v in 0..16usize {
        let k = (v as i64) + 2;
        for (fi, &(l, o, r, tail)) in boot_specs.iter().enumerate() {
            let idx = v * 16 + fi;
            let (fname, tup, norm, spec, noble, eval_fn) = synth_flat_4arg(l, o, r, tail, k);
            let tid = format!("c7_boot_{idx:03}_f{fi:02}_v{v:02}_{fname}");
            let t = build_verified_c7_task(
                tid,
                C1Split::Bootstrap,
                "bootstrap",
                format!("c7_boot_{fname}"),
                fi,
                v,
                tup,
                &norm,
                0,
                spec,
                noble,
                |a| eval_fn(a),
                seed ^ ((idx as u64 + 1).wrapping_mul(0x9E37_79B9)),
            )?;
            register(&t)?;
            bootstrap.push(t);
        }
    }

    // 2. DevEval (16 Bootstrap families x 2 unseen constants k in {19, 23} = 32 tasks)
    let dev_ks: [i64; 2] = [19, 23];
    let mut dev_eval = Vec::with_capacity(32);
    for (v, &k) in dev_ks.iter().enumerate() {
        for (fi, &(l, o, r, tail)) in boot_specs.iter().enumerate() {
            let idx = v * 16 + fi;
            let (fname, tup, norm, spec, noble, eval_fn) = synth_flat_4arg(l, o, r, tail, k);
            let tid = format!("c7_dev_{idx:02}_f{fi:02}_v{v}_{fname}");
            let t = build_verified_c7_task(
                tid,
                C1Split::DevEval,
                "dev_eval",
                format!("c7_boot_{fname}"),
                fi,
                v,
                tup,
                &norm,
                0,
                spec,
                noble,
                |a| eval_fn(a),
                seed ^ 0xD3E0 ^ ((idx as u64 + 1).wrapping_mul(0x517C_C1B7)),
            )?;
            register(&t)?;
            dev_eval.push(t);
        }
    }

    // Helper to build a split of 2-variant unseen families with exact edit-distance enforcement
    let mut build_unseen_split = |specs: &[FamilySpecC7],
                                  variants: usize,
                                  k_base: i64,
                                  k_step: i64,
                                  prefix: &str,
                                  tier_label: &str,
                                  split: C1Split,
                                  seed_salt: u64,
                                  min_allowed_dist: usize,
                                  max_allowed_dist: usize|
     -> Result<Vec<C7Task>> {
        let mut out = Vec::with_capacity(specs.len() * variants);
        for (fi, &(l, o, r, tail)) in specs.iter().enumerate() {
            for v in 0..variants {
                let k = k_base + (fi as i64) + (v as i64) * k_step;
                let (fname, tup, norm, spec, noble, eval_fn) = synth_flat_4arg(l, o, r, tail, k);
                let dist = min_idiom_edit_distance_vs_pool(&tup, &boot_tuples);
                if dist < min_allowed_dist || dist > max_allowed_dist {
                    bail!(
                        "Split `{prefix}` family `{fname}` violated edit_dist in [{min_allowed_dist}, {max_allowed_dist}]: got {dist}"
                    );
                }
                let tid = format!("{prefix}_f{fi:02}_v{v}_{fname}");
                let t = build_verified_c7_task(
                    tid,
                    split,
                    tier_label,
                    format!("{prefix}_{fname}"),
                    fi,
                    v,
                    tup,
                    &norm,
                    dist,
                    spec,
                    noble,
                    |a| eval_fn(a),
                    seed ^ seed_salt ^ ((fi * variants + v + 1) as u64).wrapping_mul(0xBF58_476D),
                )?;
                register(&t)?;
                out.push(t);
            }
        }
        Ok(out)
    };

    let l1_eval = build_unseen_split(
        &l1_specs, 2, 3, 7, "c7_l1", "L1", C1Split::DevEval, 0x1100, 1, 1,
    )?;
    let l2_eval = build_unseen_split(
        &l2_specs, 2, 4, 7, "c7_l2", "L2", C1Split::DevEval, 0x2200, 2, 2,
    )?;
    let l3_eval = build_unseen_split(
        &l3_specs, 2, 5, 7, "c7_l3", "L3", C1Split::DevEval, 0x3300, 3, 4,
    )?;

    let mut fixed_wake_probe = build_unseen_split(
        &probe_l1_specs, 1, 6, 5, "c7_probe_l1", "L1", C1Split::DevEval, 0x4100, 1, 1,
    )?;
    let probe_l2 = build_unseen_split(
        &probe_l2_specs, 1, 7, 5, "c7_probe_l2", "L2", C1Split::DevEval, 0x4200, 2, 2,
    )?;
    fixed_wake_probe.extend(probe_l2);

    let forge_1 = build_unseen_split(
        &forge1_specs, 2, 3, 6, "c7_f1", "Forge1_L1", C1Split::ForgeA, 0xF100, 1, 1,
    )?;
    let forge_2 = build_unseen_split(
        &forge2_specs, 2, 4, 6, "c7_f2", "Forge2_L2", C1Split::ForgeB, 0xF200, 2, 2,
    )?;
    let forge_3 = build_unseen_split(
        &forge3_specs, 2, 5, 6, "c7_f3", "Forge3_L3", C1Split::ForgeB, 0xF300, 3, 4,
    )?;

    // Verify stepping-stone distances: Forge-2 == 1 edit from Forge-1, Forge-3 == 1 edit from Forge-2
    for t in &forge_2 {
        let tup = [
            t.idiom_tuple[0].as_str(),
            t.idiom_tuple[1].as_str(),
            t.idiom_tuple[2].as_str(),
            t.idiom_tuple[3].as_str(),
        ];
        let d_f1 = min_idiom_edit_distance_vs_pool(&tup, &forge1_tuples);
        if d_f1 != 1 {
            bail!("Forge-2 task `{}` not 1-edit from Forge-1: got {d_f1}", t.inner.task_id);
        }
    }
    for t in &forge_3 {
        let tup = [
            t.idiom_tuple[0].as_str(),
            t.idiom_tuple[1].as_str(),
            t.idiom_tuple[2].as_str(),
            t.idiom_tuple[3].as_str(),
        ];
        let d_f2 = min_idiom_edit_distance_vs_pool(&tup, &forge2_tuples);
        if d_f2 != 1 {
            bail!("Forge-3 task `{}` not 1-edit from Forge-2: got {d_f2}", t.inner.task_id);
        }
    }

    // Exhaustive pairwise disjointness across ALL 9 splits
    let splits: [(&str, &[C7Task]); 9] = [
        ("bootstrap", &bootstrap),
        ("dev_eval", &dev_eval),
        ("l1_eval", &l1_eval),
        ("l2_eval", &l2_eval),
        ("l3_eval", &l3_eval),
        ("fixed_wake_probe", &fixed_wake_probe),
        ("forge_1", &forge_1),
        ("forge_2", &forge_2),
        ("forge_3", &forge_3),
    ];
    let mut pairwise = Vec::new();
    for i in 0..splits.len() {
        for j in (i + 1)..splits.len() {
            let (na, sa) = splits[i];
            let (nb, sb) = splits[j];
            let s_id_a: BTreeSet<&str> = sa.iter().map(|t| t.inner.task_id.as_str()).collect();
            let s_id_b: BTreeSet<&str> = sb.iter().map(|t| t.inner.task_id.as_str()).collect();
            let s_pr_a: BTreeSet<&str> = sa.iter().map(|t| t.inner.prompt_sha256.as_str()).collect();
            let s_pr_b: BTreeSet<&str> = sb.iter().map(|t| t.inner.prompt_sha256.as_str()).collect();
            let s_sem_a: BTreeSet<&str> =
                sa.iter().map(|t| t.semantic_128vec_sha256.as_str()).collect();
            let s_sem_b: BTreeSet<&str> =
                sb.iter().map(|t| t.semantic_128vec_sha256.as_str()).collect();
            let s_tup_a: BTreeSet<&[String; 4]> = sa.iter().map(|t| &t.idiom_tuple).collect();
            let s_tup_b: BTreeSet<&[String; 4]> = sb.iter().map(|t| &t.idiom_tuple).collect();
            let id_ov = s_id_a.intersection(&s_id_b).count();
            let pr_ov = s_pr_a.intersection(&s_pr_b).count();
            let sem_ov = s_sem_a.intersection(&s_sem_b).count();
            let tup_ov = s_tup_a.intersection(&s_tup_b).count();
            if id_ov > 0 || pr_ov > 0 || sem_ov > 0 {
                bail!("C7 overlap {na} vs {nb}: id={id_ov}, prompt={pr_ov}, common_input_sem={sem_ov}");
            }
            if !(na == "bootstrap" && nb == "dev_eval") && tup_ov > 0 {
                bail!("C7 structural tuple leakage {na} vs {nb}: {tup_ov} shared tuples");
            }
            pairwise.push(json!({
                "pair": format!("{na}_vs_{nb}"),
                "task_id_overlap": id_ov,
                "prompt_sha256_overlap": pr_ov,
                "common_input_semantic_128vec_overlap": sem_ov,
                "idiom_tuple_overlap": tup_ov,
            }));
        }
    }

    let mut boot_w0: BTreeMap<String, usize> = BTreeMap::new();
    for t in &bootstrap {
        *boot_w0
            .entry(word0_starter_tag(&t.inner.reference_noble_flat))
            .or_insert(0) += 1;
    }
    for req in ["dup", "-", "+", "*", "over"] {
        if boot_w0.get(req).copied().unwrap_or(0) == 0 {
            bail!("C7 Bootstrap missing required flat word-0 starter `{req}`");
        }
    }

    let hygiene_report = json!({
        "common_input_128x4_seed": CANONICAL_COMMON_INPUT_SEED_C7,
        "common_input_semantic_hash_shared_matrix": true,
        "pure_flat_stack_dip_free_native_stepper": true,
        "opaque_lib_macro_tokens_dropped": true,
        "bootstrap_count": bootstrap.len(),
        "dev_eval_count": dev_eval.len(),
        "l1_eval_count": l1_eval.len(),
        "l2_eval_count": l2_eval.len(),
        "l3_eval_count": l3_eval.len(),
        "fixed_wake_probe_count": fixed_wake_probe.len(),
        "fixed_wake_probe_l1_count": 8,
        "fixed_wake_probe_l2_count": 8,
        "forge_1_count": forge_1.len(),
        "forge_2_count": forge_2.len(),
        "forge_3_count": forge_3.len(),
        "exact_edit_distances_verified": {
            "bootstrap": "0",
            "dev_eval": "0",
            "l1_eval": "1",
            "l2_eval": "2",
            "l3_eval": "3 (>= 3)",
            "fixed_wake_probe_l1": "1",
            "fixed_wake_probe_l2": "2",
            "forge_1_vs_bootstrap": "1",
            "forge_2_vs_bootstrap": "2 (1 vs forge_1)",
            "forge_3_vs_bootstrap": "3 (1 vs forge_2)",
        },
        "bootstrap_word0_prefix_distribution": boot_w0,
        "pairwise_overlap_checks_count": pairwise.len(),
        "max_pairwise_semantic_overlap": 0,
        "external_lockboxes_spent": 0,
    });

    Ok(C7CorpusBundle {
        bootstrap,
        dev_eval,
        l1_eval,
        l2_eval,
        l3_eval,
        fixed_wake_probe,
        forge_1,
        forge_2,
        forge_3,
        hygiene_report,
    })
}

// ---------------------------------------------------------------------------
// Fresh Untouched 32-Probe Independent Retention Suite (Disjoint from Dev
// Anchors, 12-Probe Merge Gate, AND Wave C6's 32-Probe Suite!)
// ---------------------------------------------------------------------------

pub fn build_c7_fresh_independent_32_retention_probes() -> Vec<RetentionProbe> {
    let specs: [(&str, &str, i64, &str); 32] = [
        ("c7_ret_00", "What is 19 + 36?", 55, "19 + 36 = 55\nFinal Answer: 55\n"),
        ("c7_ret_01", "What is 94 - 28?", 66, "94 - 28 = 66\nFinal Answer: 66\n"),
        ("c7_ret_02", "What is 14 * 8?", 112, "14 * 8 = 112\nFinal Answer: 112\n"),
        ("c7_ret_03", "What is 168 / 12?", 14, "168 / 12 = 14\nFinal Answer: 14\n"),
        ("c7_ret_04", "Compute (21 + 9) * 4.", 120, "21 + 9 = 30\n30 * 4 = 120\nFinal Answer: 120\n"),
        ("c7_ret_05", "Compute 12 * 7 - 19.", 65, "12 * 7 = 84\n84 - 19 = 65\nFinal Answer: 65\n"),
        ("c7_ret_06", "Compute 81 / 9 + 34.", 43, "81 / 9 = 9\n9 + 34 = 43\nFinal Answer: 43\n"),
        ("c7_ret_07", "Compute 6 * 15 + 23.", 113, "6 * 15 = 90\n90 + 23 = 113\nFinal Answer: 113\n"),
        ("c7_ret_08", "What is 150 - 63 + 17?", 104, "150 - 63 = 87\n87 + 17 = 104\nFinal Answer: 104\n"),
        ("c7_ret_09", "Compute (96 - 24) / 6.", 12, "96 - 24 = 72\n72 / 6 = 12\nFinal Answer: 12\n"),
        ("c7_ret_10", "A runner jogs 11 km per hour for 5 hours. How many km does she jog?", 55, "11 * 5 = 55\nFinal Answer: 55\n"),
        ("c7_ret_11", "A carton holds 18 eggs. How many eggs are in 7 cartons?", 126, "18 * 7 = 126\nFinal Answer: 126\n"),
        ("c7_ret_12", "A bookstore has 210 notebooks and sells 84 notebooks. How many notebooks remain?", 126, "210 - 84 = 126\nFinal Answer: 126\n"),
        ("c7_ret_13", "Five siblings share 135 dollars equally. How many dollars does each sibling get?", 27, "135 / 5 = 27\nFinal Answer: 27\n"),
        ("c7_ret_14", "A ferry carries 58 travelers. At a dock, 19 leave and 12 board. How many travelers are on the ferry now?", 51, "58 - 19 = 39\n39 + 12 = 51\nFinal Answer: 51\n"),
        ("c7_ret_15", "A painter buys 6 cans of paint at 14 dollars each and a brush for 11 dollars. What is the total cost in dollars?", 95, "6 * 14 = 84\n84 + 11 = 95\nFinal Answer: 95\n"),
        ("c7_ret_16", "A machine stamps 28 coins per minute. How many coins does it stamp in 6 minutes?", 168, "28 * 6 = 168\nFinal Answer: 168\n"),
        ("c7_ret_17", "A hallway is 19 meters long and 4 meters wide. What is its area in square meters?", 76, "19 * 4 = 76\nFinal Answer: 76\n"),
        ("c7_ret_18", "A courtyard is 17 meters long and 8 meters wide. What is its perimeter in meters?", 50, "17 + 8 = 25\n25 * 2 = 50\nFinal Answer: 50\n"),
        ("c7_ret_19", "What is 20 percent of 250?", 50, "250 * 20 / 100 = 50\nFinal Answer: 50\n"),
        ("c7_ret_20", "What is 10 percent of 340?", 34, "340 / 10 = 34\nFinal Answer: 34\n"),
        ("c7_ret_21", "A cabinet holds 9 trays of 12 mugs each, plus 5 spare mugs. How many mugs are in the cabinet?", 113, "9 * 12 = 108\n108 + 5 = 113\nFinal Answer: 113\n"),
        ("c7_ret_22", "A tank holds 500 liters and drains 35 liters per hour for 8 hours. How many liters remain?", 220, "35 * 8 = 280\n500 - 280 = 220\nFinal Answer: 220\n"),
        ("c7_ret_23", "Compute 13 * 13 - 29.", 140, "13 * 13 = 169\n169 - 29 = 140\nFinal Answer: 140\n"),
        ("c7_ret_24", "Compute (56 + 28) / 7 + 18.", 30, "56 + 28 = 84\n84 / 7 = 12\n12 + 18 = 30\nFinal Answer: 30\n"),
        ("c7_ret_25", "A tutor earns 26 dollars per hour for 5 hours and spends 42 dollars. How many dollars remain?", 88, "26 * 5 = 130\n130 - 42 = 88\nFinal Answer: 88\n"),
        ("c7_ret_26", "There are 6 rows of 14 desks in a room. If 17 desks are empty, how many desks are occupied?", 67, "6 * 14 = 84\n84 - 17 = 67\nFinal Answer: 67\n"),
        ("c7_ret_27", "A ship sails 54 km in the morning and 68 km in the afternoon. How many km total?", 122, "54 + 68 = 122\nFinal Answer: 122\n"),
        ("c7_ret_28", "Compute 4 * (15 + 7) - 18.", 70, "15 + 7 = 22\n4 * 22 = 88\n88 - 18 = 70\nFinal Answer: 70\n"),
        ("c7_ret_29", "What is the sum of 31, 45, and 27?", 103, "31 + 45 = 76\n76 + 27 = 103\nFinal Answer: 103\n"),
        ("c7_ret_30", "A depot stores 120 crates and ships 38 on Wednesday and 29 on Thursday. How many crates remain?", 53, "38 + 29 = 67\n120 - 67 = 53\nFinal Answer: 53\n"),
        ("c7_ret_31", "Compute 8 * 9 + 7 * 5.", 107, "8 * 9 = 72\n7 * 5 = 35\n72 + 35 = 107\nFinal Answer: 107\n"),
    ];
    specs
        .into_iter()
        .map(|(id, prompt, ans, comp)| RetentionProbe {
            probe_id: id.into(),
            split: "c7_fresh_independent_32".into(),
            prompt: prompt.into(),
            expected_answer: ans,
            reference_completion: comp.into(),
        })
        .collect()
}

pub fn verify_c7_retention_suites_disjoint() -> Result<Value> {
    let dev = build_dev_retention_anchors();
    let gate = build_eval_retention_probes();
    let c6_ind = build_c6_independent_32_retention_probes();
    let c7_ind = build_c7_fresh_independent_32_retention_probes();
    let dev_p: BTreeSet<&str> = dev.iter().map(|p| p.prompt.as_str()).collect();
    let gate_p: BTreeSet<&str> = gate.iter().map(|p| p.prompt.as_str()).collect();
    let c6_p: BTreeSet<&str> = c6_ind.iter().map(|p| p.prompt.as_str()).collect();
    let c7_p: BTreeSet<&str> = c7_ind.iter().map(|p| p.prompt.as_str()).collect();

    let ov_dg = dev_p.intersection(&gate_p).count();
    let ov_d7 = dev_p.intersection(&c7_p).count();
    let ov_g7 = gate_p.intersection(&c7_p).count();
    let ov_67 = c6_p.intersection(&c7_p).count();
    if ov_dg > 0 || ov_d7 > 0 || ov_g7 > 0 || ov_67 > 0 {
        bail!(
            "C7 retention suite overlap: dev_gate={ov_dg}, dev_c7={ov_d7}, gate_c7={ov_g7}, c6_c7={ov_67}"
        );
    }
    for p in dev.iter().chain(gate.iter()).chain(c7_ind.iter()) {
        if parse_llm_integer_answer(&p.reference_completion) != Some(p.expected_answer) {
            bail!(
                "retention probe {} reference does not parse to {}",
                p.probe_id,
                p.expected_answer
            );
        }
    }
    Ok(json!({
        "dev_anchor_count": dev.len(),
        "merge_gate_count": gate.len(),
        "fresh_independent_32_count": c7_ind.len(),
        "dev_vs_gate_overlap": ov_dg,
        "dev_vs_c7_independent_overlap": ov_d7,
        "gate_vs_c7_independent_overlap": ov_g7,
        "c6_vs_c7_independent_overlap": ov_67,
        "all_disjoint": true,
    }))
}

pub fn paired_retention_summary(base_pass: &[bool], cur_pass: &[bool]) -> Value {
    let total = cur_pass.len();
    let passed = cur_pass.iter().filter(|&&b| b).count();
    let mut kept = 0usize;
    let mut gained = 0usize;
    let mut lost = 0usize;
    let mut both_fail = 0usize;
    for (&b, &c) in base_pass.iter().zip(cur_pass.iter()) {
        match (b, c) {
            (true, true) => kept += 1,
            (false, true) => gained += 1,
            (true, false) => lost += 1,
            (false, false) => both_fail += 1,
        }
    }
    let net_delta = (gained as i64) - (lost as i64);
    json!({
        "passed": passed,
        "total": total,
        "rate": (passed as f64) / (total.max(1) as f64),
        "kept": kept,
        "gained": gained,
        "lost": lost,
        "both_fail": both_fail,
        "net_delta_vs_base": net_delta,
        "zero_paired_losses": lost == 0,
        "pass_vec": cur_pass,
    })
}

// ---------------------------------------------------------------------------
// Unified Live `noble-stepper @ 9b6a8d76` (`eval-batch`, 128 Canonical Vectors)
// Verifier + 100% Positive Control (Exact Same Verifier Used Everywhere!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LiveBatchVerifyOutcome {
    pub pass_mask: Vec<bool>,
    pub passed_count: usize,
    pub total_count: usize,
    pub eval_pool_checks_matched: usize,
    pub eval_pool_checks_total: usize,
    pub leaked_arenas: usize,
    pub batch_checksum_blake3: String,
}

#[derive(Debug, Clone)]
pub struct LiveNobleC7Verifier {
    adapter: LiveNobleStepperAdapter,
    common_vectors: Vec<Vec<i64>>,
    pub total_eval_batch_calls: usize,
    pub total_vector_checks: usize,
    pub total_leaked_arenas: usize,
}

impl LiveNobleC7Verifier {
    pub fn new(stepper_bin: PathBuf) -> Self {
        let common_vectors: Vec<Vec<i64>> = canonical_common_128_inputs_c7()
            .into_iter()
            .map(|r| r.to_vec())
            .collect();
        Self {
            adapter: LiveNobleStepperAdapter::new(Some(stepper_bin)),
            common_vectors,
            total_eval_batch_calls: 0,
            total_vector_checks: 0,
            total_leaked_arenas: 0,
        }
    }

    /// Execute `candidate_sources` for `tasks` through live `noble-stepper @ 9b6a8d76`
    /// (`mode: "eval-batch"`, all `128` canonical shared vectors) and certify exact 128-vector BV64
    /// equality AND `leaked_arenas == 0`.
    pub fn verify_batch_128vec(
        &mut self,
        tasks: &[C7Task],
        candidate_sources: &[String],
    ) -> Result<LiveBatchVerifyOutcome> {
        if tasks.len() != candidate_sources.len() {
            bail!(
                "verify_batch_128vec length mismatch: {} tasks vs {} candidates",
                tasks.len(),
                candidate_sources.len()
            );
        }
        let n = tasks.len();
        if n == 0 {
            return Ok(LiveBatchVerifyOutcome {
                pass_mask: Vec::new(),
                passed_count: 0,
                total_count: 0,
                eval_pool_checks_matched: 0,
                eval_pool_checks_total: 0,
                leaked_arenas: 0,
                batch_checksum_blake3: String::new(),
            });
        }

        let mut programs: Vec<Vec<String>> = Vec::with_capacity(n);
        let mut valid_idx_map: Vec<Option<usize>> = vec![None; n];
        for (i, src) in candidate_sources.iter().enumerate() {
            if let Ok(toks) = extract_solve_body_tokens(src)
                && !toks.is_empty()
                && !toks.iter().any(|w| matches!(w.as_str(), "[" | "]" | "dip") || w.starts_with("lib_"))
            {
                valid_idx_map[i] = Some(programs.len());
                programs.push(toks);
            }
        }

        if programs.is_empty() {
            return Ok(LiveBatchVerifyOutcome {
                pass_mask: vec![false; n],
                passed_count: 0,
                total_count: n,
                eval_pool_checks_matched: 0,
                eval_pool_checks_total: 0,
                leaked_arenas: 0,
                batch_checksum_blake3: String::new(),
            });
        }

        let eb = self
            .adapter
            .live_eval_batch(&programs, &self.common_vectors)
            .with_context(|| "live noble-stepper eval-batch failed")?;
        if eb["status"].as_str() != Some("ok") {
            bail!("live noble-stepper eval-batch returned non-ok status: {eb}");
        }
        let summary = &eb["summary"];
        let leaked_arenas = summary["leaked_arenas"].as_u64().unwrap_or(999) as usize;
        let batch_checksum_blake3 = summary["batch_checksum_blake3"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let results = summary["results"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("noble-stepper eval-batch missing summary.results"))?;
        if results.len() != programs.len() {
            bail!(
                "noble-stepper eval-batch returned {} results for {} programs",
                results.len(),
                programs.len()
            );
        }

        self.total_eval_batch_calls += 1;
        self.total_leaked_arenas += leaked_arenas;
        if leaked_arenas != 0 {
            bail!("noble-stepper StatelesEvalPool leaked_arenas = {leaked_arenas} != 0!");
        }

        let mut pass_mask = vec![false; n];
        let mut passed_count = 0usize;
        let mut checks_matched = 0usize;
        let mut checks_total = 0usize;

        for (i, task) in tasks.iter().enumerate() {
            let Some(p_idx) = valid_idx_map[i] else {
                continue;
            };
            let res_entry = &results[p_idx];
            if res_entry["ok"].as_bool() != Some(true) {
                continue;
            }
            let Some(outs) = res_entry["outputs"].as_array() else {
                continue;
            };
            if outs.len() != self.common_vectors.len()
                || task.inner.hidden_expected_128.len() != self.common_vectors.len()
            {
                continue;
            }
            let mut all_ok = true;
            for (vi, want) in task.inner.hidden_expected_128.iter().enumerate() {
                checks_total += 1;
                let stack_out = outs[vi].as_array();
                let exact_single_i64 = stack_out.is_some_and(|st| {
                    st.len() == 1
                        && st[0]["kind"].as_str() == Some("i64")
                        && st[0]["value"].as_i64() == Some(*want)
                });
                if exact_single_i64 {
                    checks_matched += 1;
                } else {
                    all_ok = false;
                }
            }
            if all_ok {
                pass_mask[i] = true;
                passed_count += 1;
            }
        }
        self.total_vector_checks += checks_total;

        Ok(LiveBatchVerifyOutcome {
            pass_mask,
            passed_count,
            total_count: n,
            eval_pool_checks_matched: checks_matched,
            eval_pool_checks_total: checks_total,
            leaked_arenas,
            batch_checksum_blake3,
        })
    }
}

/// Known-Correct Positive Control across ALL 3 difficulty tiers (`L1`, `L2`, `L3`) +
/// `FixedWakeProbe` through the **EXACT SAME live `noble-stepper @ 9b6a8d76` (`eval-batch`, 128
/// canonical shared vectors)** verifier used by Wake & DEV eval, plus a negative tamper control!
pub fn run_positive_control_and_parity(
    verifier: &mut LiveNobleC7Verifier,
    corpus: &C7CorpusBundle,
    noble_commit: &str,
) -> Result<Value> {
    let l1_refs: Vec<String> = corpus
        .l1_eval
        .iter()
        .map(|t| t.inner.reference_noble_flat.clone())
        .collect();
    let l2_refs: Vec<String> = corpus
        .l2_eval
        .iter()
        .map(|t| t.inner.reference_noble_flat.clone())
        .collect();
    let l3_refs: Vec<String> = corpus
        .l3_eval
        .iter()
        .map(|t| t.inner.reference_noble_flat.clone())
        .collect();
    let probe_refs: Vec<String> = corpus
        .fixed_wake_probe
        .iter()
        .map(|t| t.inner.reference_noble_flat.clone())
        .collect();

    let r_l1 = verifier.verify_batch_128vec(&corpus.l1_eval, &l1_refs)?;
    let r_l2 = verifier.verify_batch_128vec(&corpus.l2_eval, &l2_refs)?;
    let r_l3 = verifier.verify_batch_128vec(&corpus.l3_eval, &l3_refs)?;
    let r_pr = verifier.verify_batch_128vec(&corpus.fixed_wake_probe, &probe_refs)?;

    let tot_passed = r_l1.passed_count + r_l2.passed_count + r_l3.passed_count + r_pr.passed_count;
    let tot_tasks = r_l1.total_count + r_l2.total_count + r_l3.total_count + r_pr.total_count;
    let checks_matched = r_l1.eval_pool_checks_matched
        + r_l2.eval_pool_checks_matched
        + r_l3.eval_pool_checks_matched
        + r_pr.eval_pool_checks_matched;
    let checks_total = r_l1.eval_pool_checks_total
        + r_l2.eval_pool_checks_total
        + r_l3.eval_pool_checks_total
        + r_pr.eval_pool_checks_total;
    let leaked_arenas = r_l1.leaked_arenas + r_l2.leaked_arenas + r_l3.leaked_arenas + r_pr.leaked_arenas;

    // Negative tamper control: corrupt 4 reference programs (replace final `+`/`-` with opposite or append `1 +`)
    let neg_tasks = &corpus.l1_eval[..4];
    let neg_sources: Vec<String> = neg_tasks
        .iter()
        .map(|t| {
            let mut toks = extract_solve_body_tokens(&t.inner.reference_noble_flat).unwrap_or_default();
            toks.push("1".into());
            toks.push("+".into());
            format!("def solve [ {} ]", toks.join(" "))
        })
        .collect();
    let r_neg = verifier.verify_batch_128vec(neg_tasks, &neg_sources)?;
    let negative_tamper_rejected = r_neg.passed_count == 0 && r_neg.leaked_arenas == 0;

    let positive_control_100pct = tot_tasks > 0
        && tot_passed == tot_tasks
        && leaked_arenas == 0
        && negative_tamper_rejected;
    let live_noble_eval_pool_parity =
        checks_total > 0 && checks_matched == checks_total && leaked_arenas == 0;

    if !positive_control_100pct || !live_noble_eval_pool_parity {
        bail!(
            "Wave C7-Dev Positive Control FAILED: passed={tot_passed}/{tot_tasks}, checks={checks_matched}/{checks_total}, leaked_arenas={leaked_arenas}, neg_passed={}",
            r_neg.passed_count
        );
    }

    Ok(json!({
        "live_stepper_checked": true,
        "noble_commit": noble_commit,
        "noble_repo_writes": 0,
        "positive_control_100pct": positive_control_100pct,
        "positive_control_passed": tot_passed,
        "positive_control_total": tot_tasks,
        "l1_reference_pass": format!("{}/{}", r_l1.passed_count, r_l1.total_count),
        "l2_reference_pass": format!("{}/{}", r_l2.passed_count, r_l2.total_count),
        "l3_reference_pass": format!("{}/{}", r_l3.passed_count, r_l3.total_count),
        "fixed_wake_probe_reference_pass": format!("{}/{}", r_pr.passed_count, r_pr.total_count),
        "live_noble_eval_pool_parity": live_noble_eval_pool_parity,
        "eval_pool_checks_matched": checks_matched,
        "eval_pool_checks_total": checks_total,
        "leaked_arenas": leaked_arenas,
        "negative_tamper_control_passed": r_neg.passed_count,
        "negative_tamper_control_total": r_neg.total_count,
        "negative_tamper_control_rejected": negative_tamper_rejected,
        "l1_batch_checksum_blake3": r_l1.batch_checksum_blake3,
        "l2_batch_checksum_blake3": r_l2.batch_checksum_blake3,
        "l3_batch_checksum_blake3": r_l3.batch_checksum_blake3,
    }))
}

// ---------------------------------------------------------------------------
// Pre-Registered 4-Clause DEV Futility Gate
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct FutilityGateInputs {
    pub positive_control_100pct: bool,
    pub live_noble_eval_pool_parity: bool,
    pub eval_pool_checks_total: usize,
    pub leaked_arenas: usize,
    pub num_seeds: usize,
    pub g0_dev_ge_8_of_32_seeds: usize,
    pub fixed_probe_nonzero_and_rising_seeds: usize,
    pub producer_lineage_wins_with_ge4_and_zero_ret_losses_seeds: usize,
    pub gpu_wall_secs: f64,
    pub gpu_wall_cap_secs: f64,
}

pub fn evaluate_c7_futility_gate(inp: &FutilityGateInputs) -> (&'static str, Value) {
    let required_seeds = if inp.num_seeds >= 3 {
        2usize
    } else {
        inp.num_seeds.max(1)
    };
    let clause_1 = inp.positive_control_100pct
        && inp.live_noble_eval_pool_parity
        && inp.eval_pool_checks_total > 0
        && inp.leaked_arenas == 0;
    let clause_2 = inp.g0_dev_ge_8_of_32_seeds >= required_seeds;
    let clause_3 = inp.fixed_probe_nonzero_and_rising_seeds >= required_seeds;
    let clause_4 = inp.producer_lineage_wins_with_ge4_and_zero_ret_losses_seeds >= required_seeds;
    let gpu_cap_ok = inp.gpu_wall_secs <= inp.gpu_wall_cap_secs
        && inp.gpu_wall_secs < DEFAULT_C7_DEV_GPU_HARD_CAP_SECS;

    let verdict = if clause_1 && clause_2 && clause_3 && clause_4 && gpu_cap_ok {
        "PASS_PROCEED_TO_EXTERNAL_LOCKBOX"
    } else {
        "FAIL_CLOSE_NOBLE_1B5_SLEEP_LINE"
    };

    let report = json!({
        "required_seeds_threshold": format!("{required_seeds}/{}", inp.num_seeds),
        "clause_1_positive_control_100pct_and_live_parity": clause_1,
        "clause_2_g0_dev_eval_ge_8_of_32_majority_seeds": clause_2,
        "clause_2_passing_seeds": inp.g0_dev_ge_8_of_32_seeds,
        "clause_3_fixed_probe_wake_nonzero_and_g2_gt_g0_majority_seeds": clause_3,
        "clause_3_passing_seeds": inp.fixed_probe_nonzero_and_rising_seeds,
        "clause_4_producer_lineage_beats_frozen_g0_ge4_and_zero_ret32_losses": clause_4,
        "clause_4_passing_seeds": inp.producer_lineage_wins_with_ge4_and_zero_ret_losses_seeds,
        "gpu_wall_within_cap": gpu_cap_ok,
        "gpu_wall_secs": inp.gpu_wall_secs,
        "gpu_wall_cap_secs": inp.gpu_wall_cap_secs,
        "dev_futility_verdict": verdict,
    });
    (verdict, report)
}

// ---------------------------------------------------------------------------
// Live Pure-Rust + CUDA DEV Futility Engine (`G0 -> G1 -> G2` + Controls)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod live_gpu {
    use super::*;

    fn encode_word(
        tok: &RwkvTokenizer,
        cache: &mut BTreeMap<String, Vec<u32>>,
        word: &str,
    ) -> Vec<u32> {
        if let Some(v) = cache.get(word) {
            return v.clone();
        }
        let ids = tok.encode(&format!(" {word}"));
        cache.insert(word.to_string(), ids.clone());
        ids
    }

    fn valid_flat_bv64_words(st: &mut NobleConstrainedState) -> Vec<String> {
        let raw = st.valid_next_words();
        filter_flat_stepper_bv64_words(raw)
    }

    fn pick_constrained_token(
        sorted_scores: &[(u32, f32, bool)],
        temperature: f64,
        top_k: usize,
        top_p: f64,
        forced_rank: Option<usize>,
        rng: &mut SplitMix64,
    ) -> usize {
        if sorted_scores.len() <= 1 {
            return 0;
        }
        if let Some(rk) = forced_rank {
            return rk.min(sorted_scores.len() - 1);
        }
        if temperature <= 1e-4 {
            return 0;
        }
        let k_limit = if top_k == 0 {
            sorted_scores.len()
        } else {
            top_k.min(sorted_scores.len())
        };
        let pool = &sorted_scores[..k_limit];
        let max_l = pool[0].1 as f64;
        let inv_t = 1.0 / temperature;
        let mut probs: Vec<f64> = Vec::with_capacity(pool.len());
        let mut sum = 0.0_f64;
        for &(_, lv, _) in pool {
            let p = ((lv as f64 - max_l) * inv_t).exp();
            probs.push(p);
            sum += p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return 0;
        }
        let mut cum = 0.0_f64;
        let mut cut = probs.len();
        for (i, p) in probs.iter_mut().enumerate() {
            *p /= sum;
            cum += *p;
            if cum >= top_p {
                cut = i + 1;
                break;
            }
        }
        let norm: f64 = probs[..cut].iter().sum();
        let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * norm;
        let mut acc = 0.0_f64;
        for (i, &p) in probs[..cut].iter().enumerate() {
            acc += p;
            if acc >= u {
                return i;
            }
        }
        cut.saturating_sub(1)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_constrained_slot_c7(
        tok: &RwkvTokenizer,
        token_cache: &mut BTreeMap<String, Vec<u32>>,
        state: &mut NobleConstrainedState,
        active_cands: &mut Vec<(String, Vec<u32>)>,
        matched_len: &mut usize,
        logits: &[f32],
        out_step_tok: &mut u32,
        temperature: f64,
        early_top_k: usize,
        late_top_k: usize,
        top_p: f64,
        branch_override: Option<(usize, usize)>,
        rng: &mut SplitMix64,
    ) {
        let m = *matched_len;
        let completed_prefix: Option<String> = active_cands
            .iter()
            .find(|(_, seq)| seq.len() == m && m > 0)
            .map(|(w, _)| w.clone());
        let has_longer_ext = active_cands.iter().any(|(_, seq)| seq.len() > m);

        let mut next_tok_scores: Vec<(u32, f32, bool)> = Vec::new();
        let mut seen_toks: BTreeSet<u32> = BTreeSet::new();

        for (_, seq) in active_cands.iter() {
            if m < seq.len() {
                let tid = seq[m];
                if seen_toks.insert(tid) {
                    let score = logits
                        .get(tid as usize)
                        .copied()
                        .unwrap_or(f32::NEG_INFINITY);
                    next_tok_scores.push((tid, score, false));
                }
            }
        }

        let mut after_commit_cands: Option<(NobleConstrainedState, Vec<(String, Vec<u32>)>)> = None;
        if let Some(ref w_done) = completed_prefix
            && has_longer_ext
        {
            let mut st_after = state.clone();
            if st_after.step_word(w_done).is_ok() && !st_after.finished {
                let next_words = valid_flat_bv64_words(&mut st_after);
                let next_cands: Vec<(String, Vec<u32>)> = next_words
                    .into_iter()
                    .map(|w| {
                        let seq = encode_word(tok, token_cache, &w);
                        (w, seq)
                    })
                    .filter(|(_, seq)| !seq.is_empty())
                    .collect();
                for (_, seq) in &next_cands {
                    let tid = seq[0];
                    if seen_toks.insert(tid) {
                        let score = logits
                            .get(tid as usize)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY);
                        next_tok_scores.push((tid, score, true));
                    }
                }
                after_commit_cands = Some((st_after, next_cands));
            }
        }

        if next_tok_scores.is_empty() {
            if let Some(w_done) = completed_prefix {
                let _ = state.step_word(&w_done);
            }
            state.finished = true;
            *out_step_tok = 0;
            return;
        }
        next_tok_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        let forced_rank = if let Some((bw_step, rk)) = branch_override
            && m == 0
            && state.emitted_words.len() == bw_step
            && rk < next_tok_scores.len()
        {
            Some(rk)
        } else {
            None
        };
        let eff_top_k = if state.emitted_words.len() < DEFAULT_C7_WAKE_EARLY_WORD_STEPS {
            early_top_k
        } else {
            late_top_k
        };
        let pick_idx = pick_constrained_token(
            &next_tok_scores,
            temperature,
            eff_top_k,
            top_p,
            forced_rank,
            rng,
        );
        let (chosen_tok, _, committed_prev) = next_tok_scores[pick_idx];
        *out_step_tok = chosen_tok;

        if committed_prev {
            let (st_after, mut next_cands) = after_commit_cands.unwrap();
            *state = st_after;
            next_cands.retain(|(_, seq)| !seq.is_empty() && seq[0] == chosen_tok);
            *active_cands = next_cands;
            *matched_len = 1;
        } else {
            active_cands.retain(|(_, seq)| m < seq.len() && seq[m] == chosen_tok);
            *matched_len = m + 1;
        }

        let cur_m = *matched_len;
        let still_has_longer = active_cands.iter().any(|(_, seq)| seq.len() > cur_m);
        if !still_has_longer
            && let Some((completed_w, _)) = active_cands
                .iter()
                .find(|(_, seq)| seq.len() == cur_m)
                .cloned()
        {
            let _ = state.step_word(&completed_w);
            *matched_len = 0;
            if !state.finished {
                let words = valid_flat_bv64_words(state);
                *active_cands = words
                    .into_iter()
                    .map(|w| {
                        let seq = encode_word(tok, token_cache, &w);
                        (w, seq)
                    })
                    .filter(|(_, seq)| !seq.is_empty())
                    .collect();
            }
        }
    }

    fn decode_greedy_flat_tasks(
        solver: &mut Rwkv7GpuSolver,
        tasks: &[C7Task],
        max_words: usize,
    ) -> Result<(Vec<String>, Value)> {
        let b = tasks.len();
        if b == 0 {
            return Ok((Vec::new(), json!({})));
        }
        let mut batch_state = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc_gpu_batch_state({b}): {e}"))?;
        let mut token_cache: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut states: Vec<NobleConstrainedState> = Vec::with_capacity(b);
        let mut active_cands: Vec<Vec<(String, Vec<u32>)>> = Vec::with_capacity(b);
        let mut matched_lens: Vec<usize> = vec![0; b];
        let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(b);
        let empty_ar: BTreeMap<String, usize> = BTreeMap::new();
        let mut w0_samples = Vec::with_capacity(b);

        for (slot, task) in tasks.iter().enumerate() {
            let prompt = build_c7_flat_noble_prompt(&task.inner);
            let p_ids = solver.tokenizer().encode(&prompt);
            let logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut batch_state, slot, &p_ids)
                .map_err(|e| anyhow::anyhow!("prefill greedy slot {slot}: {e}"))?;

            let allowed_ints = extract_spec_ints_c5(&task.inner.spec_text);
            let mut st = NobleConstrainedState::new(
                task.inner.param_names.len(),
                max_words,
                allowed_ints,
                empty_ar.clone(),
            );
            let words = valid_flat_bv64_words(&mut st);
            let mut seen_tids: BTreeSet<u32> = BTreeSet::new();
            let mut wscores: Vec<(String, f32)> = Vec::new();
            let cands: Vec<(String, Vec<u32>)> = words
                .into_iter()
                .map(|w| {
                    let seq = encode_word(solver.tokenizer(), &mut token_cache, &w);
                    if let Some(&tid) = seq.first()
                        && seen_tids.insert(tid)
                    {
                        let sc = logits
                            .get(tid as usize)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY);
                        wscores.push((w.clone(), sc));
                    }
                    (w, seq)
                })
                .filter(|(_, seq)| !seq.is_empty())
                .collect();
            w0_samples.push(compute_word0_calibration_sample(&wscores));
            cur_logits.push(logits);
            states.push(st);
            active_cands.push(cands);
        }

        let max_bpe_steps = max_words * 3 + 8;
        let mut step_tokens = vec![0u32; b];
        let mut dummy_rng = SplitMix64::new(0);
        for _ in 0..max_bpe_steps {
            let mut any_active = false;
            for slot in 0..b {
                if states[slot].finished {
                    step_tokens[slot] = 0;
                    continue;
                }
                any_active = true;
                step_constrained_slot_c7(
                    solver.tokenizer(),
                    &mut token_cache,
                    &mut states[slot],
                    &mut active_cands[slot],
                    &mut matched_lens[slot],
                    &cur_logits[slot],
                    &mut step_tokens[slot],
                    0.0,
                    1,
                    1,
                    1.0,
                    None,
                    &mut dummy_rng,
                );
            }
            if !any_active {
                break;
            }
            cur_logits = solver
                .model_mut()
                .forward_last_logits_batch_step(&mut batch_state, &step_tokens)
                .map_err(|e| anyhow::anyhow!("batched greedy step: {e}"))?;
        }
        let outs: Vec<String> = states
            .iter()
            .map(NobleConstrainedState::to_noble_source)
            .collect();
        Ok((outs, aggregate_word0_calibration(&w0_samples)))
    }

    fn eval_tasks_greedy_live(
        solver: &mut Rwkv7GpuSolver,
        verifier: &mut LiveNobleC7Verifier,
        tasks: &[C7Task],
        max_words: usize,
    ) -> Result<(usize, usize, Value)> {
        let (cands, w0_cal) = decode_greedy_flat_tasks(solver, tasks, max_words)?;
        let res = verifier.verify_batch_128vec(tasks, &cands)?;
        let fams_hit: BTreeSet<usize> = tasks
            .iter()
            .zip(res.pass_mask.iter())
            .filter_map(|(t, &ok)| ok.then_some(t.family_index))
            .collect();
        let rep = json!({
            "passed": res.passed_count,
            "total": res.total_count,
            "rate": (res.passed_count as f64) / (res.total_count.max(1) as f64),
            "unique_families_hit": fams_hit.len(),
            "leaked_arenas": res.leaked_arenas,
            "word0_calibration": w0_cal,
        });
        Ok((res.passed_count, fams_hit.len(), rep))
    }

    fn eval_retention_batched(
        solver: &mut Rwkv7GpuSolver,
        probes: &[RetentionProbe],
        base_pass: Option<&[bool]>,
    ) -> Result<(Vec<bool>, Value)> {
        solver.model_mut().clear_all_expert_locked_gates();
        let prompts: Vec<Vec<u32>> = probes
            .iter()
            .map(|r| solver.tokenizer().encode(&retention_chat_prompt(&r.prompt)))
            .collect();
        let stop_ids: Vec<u32> = vec![0];
        let raw_ids = solver
            .model_mut()
            .generate_greedy_batch(&prompts, 64, &stop_ids)
            .map_err(|e| anyhow::anyhow!("generate_greedy_batch retention: {e}"))?;
        let mut pass_vec = Vec::with_capacity(probes.len());
        for (r, ids) in probes.iter().zip(raw_ids.iter()) {
            let bytes = solver.tokenizer().decode_bytes(ids).unwrap_or_default();
            let full_text = String::from_utf8_lossy(&bytes);
            let clipped = full_text
                .split("\n\n")
                .next()
                .unwrap_or(&full_text)
                .split("User:")
                .next()
                .unwrap_or(&full_text);
            pass_vec.push(parse_llm_integer_answer(clipped) == Some(r.expected_answer));
        }
        let summary = if let Some(base) = base_pass {
            paired_retention_summary(base, &pass_vec)
        } else {
            paired_retention_summary(&pass_vec, &pass_vec)
        };
        Ok((pass_vec, summary))
    }

    /// Flat Pure-BV64 `B = 128` Wake Search certified by the **EXACT SAME live
    /// `noble-stepper @ 9b6a8d76` (`eval-batch`, 128 canonical vectors)** verifier!
    #[allow(clippy::too_many_arguments)]
    fn run_flat_wake_search_live(
        solver: &mut Rwkv7GpuSolver,
        verifier: &mut LiveNobleC7Verifier,
        tasks: &[C7Task],
        wake_batch_size: usize,
        wake_passes: usize,
        max_words: usize,
        seed: u64,
    ) -> Result<(Vec<(C7Task, String)>, Vec<bool>, usize, usize, Value)> {
        let t0 = Instant::now();
        let n_tasks = tasks.len();
        let b_live = wake_batch_size.max(n_tasks).min(256);
        let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
        let empty_ar: BTreeMap<String, usize> = BTreeMap::new();

        let mut prompt_bank = solver
            .model()
            .alloc_gpu_batch_state(n_tasks)
            .map_err(|e| anyhow::anyhow!("alloc prompt_bank({n_tasks}): {e}"))?;
        let mut prompt_logits: Vec<Vec<f32>> = Vec::with_capacity(n_tasks);
        let mut allowed_ints_per_task: Vec<Vec<i64>> = Vec::with_capacity(n_tasks);
        for (ti, task) in tasks.iter().enumerate() {
            let prompt = build_c7_flat_noble_prompt(&task.inner);
            let p_ids = solver.tokenizer().encode(&prompt);
            let logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut prompt_bank, ti, &p_ids)
                .map_err(|e| anyhow::anyhow!("prefill wake prompt {ti}: {e}"))?;
            prompt_logits.push(logits);
            allowed_ints_per_task.push(extract_spec_ints_c5(&task.inner.spec_text));
        }

        let mut token_cache: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut decode_state = solver
            .model()
            .alloc_gpu_batch_state(b_live)
            .map_err(|e| anyhow::anyhow!("alloc decode_state({b_live}): {e}"))?;
        let recipe_codec = crate::noble_wake_sleep_c3::LiveNobleRecipeCodec::default();
        let memo_table: SwarmHashMemoTable<bool> = SwarmHashMemoTable::new();

        let mut best_public_sol: Vec<Option<String>> = vec![None; n_tasks];
        let mut greedy_pass_count = 0usize;
        let mut total_trajectories = 0usize;
        let mut total_unique_verifier_calls = 0usize;
        let temp_ladder = DEFAULT_C7_WAKE_TEMP_LADDER;

        for pass in 0..wake_passes {
            let unsolved: Vec<usize> = (0..n_tasks)
                .filter(|&i| best_public_sol[i].is_none())
                .collect();
            if unsolved.is_empty() {
                break;
            }
            let active_slots = b_live;
            let mut slot_task_idx: Vec<usize> = Vec::with_capacity(active_slots);
            let mut slot_temp: Vec<f64> = Vec::with_capacity(active_slots);
            let mut slot_branch: Vec<Option<(usize, usize)>> = Vec::with_capacity(active_slots);
            let mut slot_rngs: Vec<SplitMix64> = Vec::with_capacity(active_slots);
            let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(active_slots);
            let mut states: Vec<NobleConstrainedState> = Vec::with_capacity(active_slots);
            let mut active_cands: Vec<Vec<(String, Vec<u32>)>> = Vec::with_capacity(active_slots);
            let mut matched_lens: Vec<usize> = vec![0; active_slots];

            for slot in 0..active_slots {
                let ti = unsolved[slot % unsolved.len()];
                let replica = slot / unsolved.len();
                solver
                    .model()
                    .copy_gpu_batch_slot(&prompt_bank, ti, &mut decode_state, slot)
                    .map_err(|e| anyhow::anyhow!("copy_gpu_batch_slot({ti}->{slot}): {e}"))?;
                cur_logits.push(prompt_logits[ti].clone());
                slot_task_idx.push(ti);

                let (temp, br) = if pass == 0 && replica == 0 {
                    (0.0, None)
                } else if pass == 0 {
                    (temp_ladder[replica % temp_ladder.len()], None)
                } else if (pass + replica) % 4 == 0 {
                    let step_b = ((pass - 1) + (replica / 4)) % 3;
                    let rk = 1 + ((pass + replica + slot) % 5);
                    (0.55, Some((step_b, rk)))
                } else {
                    let t_idx = (pass + replica + (slot % temp_ladder.len())) % temp_ladder.len();
                    (temp_ladder[t_idx], None)
                };
                slot_temp.push(temp);
                slot_branch.push(br);
                slot_rngs.push(SplitMix64::new(
                    seed ^ ((pass as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((slot as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        ^ ((ti as u64).wrapping_mul(0x94D0_49BB_1331_11EB)),
                ));

                let mut st = NobleConstrainedState::new(
                    tasks[ti].inner.param_names.len(),
                    max_words,
                    allowed_ints_per_task[ti].clone(),
                    empty_ar.clone(),
                );
                let words = valid_flat_bv64_words(&mut st);
                let cands: Vec<(String, Vec<u32>)> = words
                    .into_iter()
                    .map(|w| {
                        let seq = encode_word(solver.tokenizer(), &mut token_cache, &w);
                        (w, seq)
                    })
                    .filter(|(_, seq)| !seq.is_empty())
                    .collect();
                states.push(st);
                active_cands.push(cands);
            }

            let max_bpe_steps = max_words * 3 + 8;
            let mut step_tokens = vec![0u32; active_slots];
            for _ in 0..max_bpe_steps {
                let mut any_active = false;
                for slot in 0..active_slots {
                    if states[slot].finished {
                        step_tokens[slot] = 0;
                        continue;
                    }
                    any_active = true;
                    step_constrained_slot_c7(
                        solver.tokenizer(),
                        &mut token_cache,
                        &mut states[slot],
                        &mut active_cands[slot],
                        &mut matched_lens[slot],
                        &cur_logits[slot],
                        &mut step_tokens[slot],
                        slot_temp[slot],
                        DEFAULT_C7_WAKE_EARLY_TOP_K,
                        DEFAULT_C7_WAKE_LATE_TOP_K,
                        DEFAULT_C7_WAKE_TOP_P,
                        slot_branch[slot],
                        &mut slot_rngs[slot],
                    );
                }
                if !any_active {
                    break;
                }
                cur_logits = solver
                    .model_mut()
                    .forward_last_logits_batch_step(&mut decode_state, &step_tokens)
                    .map_err(|e| anyhow::anyhow!("B=128 wake step: {e}"))?;
            }

            total_trajectories += active_slots;
            for slot in 0..active_slots {
                let ti = slot_task_idx[slot];
                let cand_src = states[slot].to_noble_source();
                let sig = StackEffectSignature {
                    inputs: vec!["i64".into(); tasks[ti].inner.param_names.len()],
                    outputs: vec!["i64".into()],
                    effects: BTreeSet::new(),
                };
                let tagged = format!("; task_{ti}\n{cand_src}");
                let hash = recipe_codec
                    .encode_canonical(
                        &tagged,
                        &[],
                        &sig,
                        states[slot].emitted_words.len() as u64,
                        None,
                    )
                    .map(|r| {
                        let mix = format!("{ti}:{}", recipe_codec.term_hash(&r).as_str());
                        TermHash::parse(format!("#t:{}", sha256_bytes(mix.as_bytes()))).unwrap()
                    })
                    .unwrap_or_else(|_| {
                        TermHash::parse(format!(
                            "#t:{}",
                            sha256_bytes(format!("{ti}:{cand_src}").as_bytes())
                        ))
                        .unwrap()
                    });
                let (pub_ok, _, was_hit) = memo_table
                    .get_or_insert_with::<_, std::convert::Infallible>(&hash, |_| {
                        Ok(verify_candidate_public_only(
                            &tasks[ti].inner,
                            &cand_src,
                            &empty_lib,
                        ))
                    })
                    .unwrap();
                if !was_hit {
                    total_unique_verifier_calls += 1;
                }
                if pass == 0 && slot < n_tasks && pub_ok {
                    greedy_pass_count += 1;
                }
                if pub_ok && best_public_sol[ti].is_none() {
                    best_public_sol[ti] = Some(cand_src);
                }
            }
        }

        // Certify ALL public-passing candidates via live `noble-stepper @ 9b6a8d76` 128-vector `eval-batch`!
        let mut check_tasks = Vec::new();
        let mut check_cands = Vec::new();
        let mut check_indices = Vec::new();
        for (ti, task) in tasks.iter().enumerate() {
            if let Some(ref cand) = best_public_sol[ti] {
                check_indices.push(ti);
                check_tasks.push(task.clone());
                check_cands.push(cand.clone());
            }
        }

        let mut discovered = Vec::new();
        let mut verified_mask = vec![false; n_tasks];
        let mut public_fps = 0usize;
        let mut fams_solved: BTreeSet<usize> = BTreeSet::new();
        if !check_tasks.is_empty() {
            let outcome = verifier.verify_batch_128vec(&check_tasks, &check_cands)?;
            for ((&orig_ti, ok128), cand) in check_indices
                .iter()
                .zip(outcome.pass_mask.iter())
                .zip(check_cands.iter())
            {
                if *ok128 {
                    verified_mask[orig_ti] = true;
                    fams_solved.insert(tasks[orig_ti].family_index);
                    discovered.push((tasks[orig_ti].clone(), cand.clone()));
                } else {
                    public_fps += 1;
                }
            }
        }

        let report = json!({
            "tasks_total": n_tasks,
            "verified_128vec_admitted": discovered.len(),
            "rate": (discovered.len() as f64) / (n_tasks.max(1) as f64),
            "unique_families_hit": fams_solved.len(),
            "greedy_pass0_public_solved": greedy_pass_count,
            "public_only_false_positives_rejected": public_fps,
            "total_trajectories_decoded": total_trajectories,
            "unique_verifier_calls": total_unique_verifier_calls,
            "wall_sec": t0.elapsed().as_secs_f64(),
        });
        Ok((
            discovered,
            verified_mask,
            total_trajectories,
            total_unique_verifier_calls,
            report,
        ))
    }

    /// Evaluate ONE checkpoint across ALL 3 DEV difficulty tiers (`L1`, `L2`, `L3`) +
    /// `FixedWakeProbe` (`L1` + `L2`) + `DevEval` (`32`), logging BOTH greedy AND matched `B = 128`
    /// Wake pass rates via the exact same live `noble-stepper @ 9b6a8d76` verifier!
    #[allow(clippy::too_many_arguments)]
    fn eval_checkpoint_ladder(
        solver: &mut Rwkv7GpuSolver,
        verifier: &mut LiveNobleC7Verifier,
        corpus: &C7CorpusBundle,
        cfg: &NobleDevFutilityC7Config,
        seed: u64,
        t_gpu: &Instant,
        label: &str,
    ) -> Result<(usize, usize, Value)> {
        check_gpu_wall_cap(t_gpu.elapsed().as_secs_f64(), 25.0, cfg.gpu_bail_cap_secs, label)?;

        let (dev_pass, _, dev_rep) = eval_tasks_greedy_live(solver, verifier, &corpus.dev_eval, 24)?;
        let (l1_g_pass, _, l1_g_rep) = eval_tasks_greedy_live(solver, verifier, &corpus.l1_eval, 24)?;
        let (l2_g_pass, _, l2_g_rep) = eval_tasks_greedy_live(solver, verifier, &corpus.l2_eval, 24)?;
        let (l3_g_pass, _, l3_g_rep) = eval_tasks_greedy_live(solver, verifier, &corpus.l3_eval, 24)?;
        let (pr_g_pass, _, pr_g_rep) =
            eval_tasks_greedy_live(solver, verifier, &corpus.fixed_wake_probe, 24)?;

        // Matched B=128 Wake search on FixedWakeProbe (exact same seed across G0/G1/G2/F2!)
        let (wp_disc, wp_mask, _, _, wp_rep) = run_flat_wake_search_live(
            solver,
            verifier,
            &corpus.fixed_wake_probe,
            cfg.wake_batch_size,
            cfg.probe_wake_passes,
            24,
            seed ^ 0xF901,
        )?;
        let wp_l1_hits = wp_mask[..8].iter().filter(|&&b| b).count();
        let wp_l2_hits = wp_mask[8..].iter().filter(|&&b| b).count();

        // Matched B=128 Wake search on L1, L2, L3 tiers (exact same seed across G0/G1/G2/F2!)
        let (l1_w, _, _, _, l1_w_rep) = run_flat_wake_search_live(
            solver,
            verifier,
            &corpus.l1_eval,
            cfg.wake_batch_size,
            cfg.tier_wake_passes,
            24,
            seed ^ 0x1101,
        )?;
        let (l2_w, _, _, _, l2_w_rep) = run_flat_wake_search_live(
            solver,
            verifier,
            &corpus.l2_eval,
            cfg.wake_batch_size,
            cfg.tier_wake_passes,
            24,
            seed ^ 0x2201,
        )?;
        let (l3_w, _, _, _, l3_w_rep) = run_flat_wake_search_live(
            solver,
            verifier,
            &corpus.l3_eval,
            cfg.wake_batch_size,
            cfg.tier_wake_passes,
            24,
            seed ^ 0x3301,
        )?;

        let ladder = json!({
            "dev_eval_greedy_32": dev_rep,
            "l1_greedy_16": l1_g_rep,
            "l2_greedy_16": l2_g_rep,
            "l3_greedy_16": l3_g_rep,
            "l1_wake_16": l1_w_rep,
            "l2_wake_16": l2_w_rep,
            "l3_wake_16": l3_w_rep,
            "fixed_wake_probe_greedy_16": pr_g_rep,
            "fixed_wake_probe_wake_16": wp_rep,
            "fixed_wake_probe_wake_l1_of_8": wp_l1_hits,
            "fixed_wake_probe_wake_l2_of_8": wp_l2_hits,
            "summary_counts": {
                "dev_greedy_of_32": dev_pass,
                "l1_greedy_of_16": l1_g_pass,
                "l2_greedy_of_16": l2_g_pass,
                "l3_greedy_of_16": l3_g_pass,
                "l1_wake_of_16": l1_w.len(),
                "l2_wake_of_16": l2_w.len(),
                "l3_wake_of_16": l3_w.len(),
                "fixed_probe_greedy_of_16": pr_g_pass,
                "fixed_probe_wake_of_16": wp_disc.len(),
            }
        });
        Ok((dev_pass, wp_disc.len(), ladder))
    }

    fn task_to_flat_pair(task: &NobleC1Task, target_src: &str) -> Result<(String, String)> {
        let prompt = build_c7_flat_noble_prompt(task);
        let body = extract_solve_body_tokens(target_src)
            .map_err(|e| anyhow::anyhow!("train pair body parse: {e}"))?
            .join(" ");
        Ok((prompt, format!(" {body} ]\n")))
    }

    fn pair_to_training_sample(tok: &RwkvTokenizer, prompt: &str, target: &str) -> TrainingSample {
        let p_ids = tok.encode(prompt);
        let t_ids = tok.encode(target);
        let mut tokens = Vec::with_capacity(p_ids.len() + t_ids.len());
        tokens.extend_from_slice(&p_ids);
        tokens.extend_from_slice(&t_ids);
        let mut loss_mask = vec![false; p_ids.len().saturating_sub(1)];
        loss_mask.resize(tokens.len().saturating_sub(1), true);
        TrainingSample { tokens, loss_mask }
    }

    fn mix_retention_replay_20pct(
        task_samples: &[TrainingSample],
        ret_samples: &[TrainingSample],
    ) -> Vec<TrainingSample> {
        if ret_samples.is_empty() {
            return task_samples.to_vec();
        }
        let mut out = Vec::with_capacity(task_samples.len() + task_samples.len() / 4 + 1);
        let mut ret_idx = 0usize;
        for (i, s) in task_samples.iter().enumerate() {
            out.push(s.clone());
            if (i + 1) % 4 == 0 {
                out.push(ret_samples[ret_idx % ret_samples.len()].clone());
                ret_idx += 1;
            }
        }
        if ret_idx == 0 && !task_samples.is_empty() {
            out.push(ret_samples[0].clone());
        }
        out
    }

    fn cached_prefixes_dedup(
        solver: &mut Rwkv7GpuSolver,
        samples: &[TrainingSample],
        layer_start: usize,
        cache: &mut BTreeMap<String, CachedPrefixSample>,
    ) -> Result<Vec<CachedPrefixSample>> {
        let mut missing_keys = Vec::new();
        let mut missing_samples = Vec::new();
        let mut keys = Vec::with_capacity(samples.len());
        let mut seen_missing: BTreeSet<String> = BTreeSet::new();
        for s in samples {
            let mut key_bytes = Vec::with_capacity(s.tokens.len() * 4 + s.loss_mask.len());
            for &t in &s.tokens {
                key_bytes.extend_from_slice(&t.to_le_bytes());
            }
            for &m in &s.loss_mask {
                key_bytes.push(u8::from(m));
            }
            let k = sha256_bytes(&key_bytes);
            if !cache.contains_key(&k) && seen_missing.insert(k.clone()) {
                missing_keys.push(k.clone());
                missing_samples.push(s.clone());
            }
            keys.push(k);
        }
        if !missing_samples.is_empty() {
            let computed = cache_prefix_samples(solver.model_mut(), &missing_samples, layer_start)
                .map_err(|e| anyhow::anyhow!("cache_prefix_samples: {e}"))?;
            for (k, c) in missing_keys.into_iter().zip(computed.into_iter()) {
                cache.insert(k, c);
            }
        }
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            if let Some(c) = cache.get(&k) {
                out.push(c.clone());
            }
        }
        Ok(out)
    }

    fn build_stage_samples(
        tok: &RwkvTokenizer,
        primary_pairs: &[(String, String)],
        secondary_pairs: &[(String, String)],
        boot_replay_pairs: &[(String, String)],
        ret_samples: &[TrainingSample],
    ) -> (Vec<TrainingSample>, Vec<TrainingSample>) {
        let primary_rep = if primary_pairs.len() <= 4 {
            6
        } else if primary_pairs.len() <= 10 {
            4
        } else if primary_pairs.len() <= 20 {
            3
        } else {
            2
        };
        let secondary_rep = if secondary_pairs.len() <= 8 { 2 } else { 1 };
        let mut train_task = Vec::new();
        for (p, t) in primary_pairs {
            let s = pair_to_training_sample(tok, p, t);
            for _ in 0..primary_rep {
                train_task.push(s.clone());
            }
        }
        for (p, t) in secondary_pairs {
            let s = pair_to_training_sample(tok, p, t);
            for _ in 0..secondary_rep {
                train_task.push(s.clone());
            }
        }
        for (p, t) in boot_replay_pairs {
            train_task.push(pair_to_training_sample(tok, p, t));
        }
        // Keep child-stage early-stop val empty so `train_deep_lora_rust_cuda` never silently
        // reverts to `step 0` (`B == 0`) on already-memorized `boot_replay` / prior-stage pairs!
        let train_mixed = mix_retention_replay_20pct(&train_task, ret_samples);
        (train_mixed, Vec::new())
    }

    #[allow(clippy::too_many_arguments)]
    fn merge_with_anchor_and_12probe_gate(
        solver: &mut Rwkv7GpuSolver,
        adapters: &DeepLoraAdapters,
        ret_samples: &[TrainingSample],
        cached_basis_opt: Option<&AnchorNullspaceBasis>,
        merge_gate_ret12: &[RetentionProbe],
        base_ret12_vec: &[bool],
        layer_start: usize,
        layer_end: usize,
        stage_label: &str,
    ) -> Result<(Value, Value, f64, AnchorNullspaceBasis)> {
        let pre_snap = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot pre-merge ({stage_label}): {e}"))?;
        let basis = if let Some(b) = cached_basis_opt {
            b.clone()
        } else {
            let fresh_acts = capture_anchor_activations(
                solver.model_mut(),
                ret_samples,
                layer_start,
                layer_end,
                128,
            )
            .map_err(|e| anyhow::anyhow!("capture anchor activations ({stage_label}): {e}"))?;
            build_anchor_nullspace_basis(&fresh_acts, 48, 64, 0.999)
        };

        let scales = [1.0_f32, 0.85_f32, 0.70_f32, 0.50_f32, 0.25_f32];
        let mut tried = Vec::new();
        for &scale in &scales {
            solver
                .model_mut()
                .restore_upper_weights(&pre_snap)
                .map_err(|e| anyhow::anyhow!("restore pre-merge ({stage_label}): {e}"))?;
            let merge_rep = merge_deep_lora_into_model(
                solver.model_mut(),
                adapters,
                Some(&basis),
                scale,
            )
            .map_err(|e| anyhow::anyhow!("merge LoRA ({stage_label}, scale={scale}): {e}"))?;
            let leakage = merge_rep.max_f64_nullspace_leakage;
            let (_, ret12) =
                eval_retention_batched(solver, merge_gate_ret12, Some(base_ret12_vec))?;
            let lost = ret12["lost"].as_u64().unwrap_or(99);
            tried.push(json!({
                "scale": scale,
                "merge_gate_12_passed": ret12["passed"],
                "lost": lost,
                "max_f64_nullspace_leakage": leakage,
            }));
            if lost == 0 {
                let meta = json!({
                    "stage": stage_label,
                    "accepted_scale": scale,
                    "rolled_back": false,
                    "max_f64_nullspace_leakage": leakage,
                    "scales_tried": tried,
                });
                return Ok((meta, ret12, leakage, basis));
            }
        }
        solver
            .model_mut()
            .restore_upper_weights(&pre_snap)
            .map_err(|e| anyhow::anyhow!("fail-closed rollback ({stage_label}): {e}"))?;
        let (_, ret12) = eval_retention_batched(solver, merge_gate_ret12, Some(base_ret12_vec))?;
        let meta = json!({
            "stage": stage_label,
            "accepted_scale": 0.0_f32,
            "rolled_back": true,
            "max_f64_nullspace_leakage": 0.0,
            "scales_tried": tried,
        });
        Ok((meta, ret12, 0.0, basis))
    }

    pub fn run_live_c7_gpu_experiment(
        cfg: &NobleDevFutilityC7Config,
        corpus: &C7CorpusBundle,
        verifier: &mut LiveNobleC7Verifier,
        pos_ctrl_report: Value,
        ret_hygiene: Value,
    ) -> Result<Value> {
        let t_gpu = Instant::now();
        let rwkv7_dir = cfg
            .rwkv7_dir
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU run"))?;

        check_gpu_wall_cap(0.0, 20.0, cfg.gpu_bail_cap_secs, "model_load")?;

        // STEP 1: Load frozen RWKV7-G1j-1.5B ONCE, verify 0.0 birth drift, measure base retentions
        let mut solver = Rwkv7GpuSolver::load(
            rwkv7_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            None,
        )?;
        let device_name = solver.device_name().to_string();
        let num_layers = solver.model().num_layers();
        let layer_start = cfg.layer_start.min(num_layers.saturating_sub(1));
        let layer_end = num_layers.saturating_sub(1);
        let grad_accum = cfg.grad_accum.max(1);

        let dev_ret = build_dev_retention_anchors();
        let merge_gate_ret12 = build_eval_retention_probes();
        let fresh_ind_ret32 = build_c7_fresh_independent_32_retention_probes();

        let mut ret_samples: Vec<TrainingSample> = Vec::with_capacity(dev_ret.len());
        for r in &dev_ret {
            let gen_out = solver.solve(&r.prompt)?;
            let comp = if gen_out.raw_completion.trim().is_empty() {
                r.reference_completion.clone()
            } else {
                gen_out.raw_completion.clone()
            };
            ret_samples.push(pair_to_training_sample(
                solver.tokenizer(),
                &retention_chat_prompt(&r.prompt),
                &comp,
            ));
        }

        // Exact 0.0 birth drift check
        let probe_seqs = vec![
            solver.tokenizer().encode("User: What is 7 + 5?\n\nAssistant:"),
            solver.tokenizer().encode("def solve [ - dup * rot rot + dup * + 3 + ]"),
        ];
        let probe_before = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let zero_adapters = DeepLoraAdapters::new(
            layer_start,
            layer_end,
            solver.model().config.hidden_size,
            solver.model().config.intermediate_size,
            cfg.lora_rank,
            24.0,
            cfg.seeds[0],
        );
        let _ = merge_deep_lora_into_model(solver.model_mut(), &zero_adapters, None, 0.0)
            .map_err(|e| anyhow::anyhow!("zero-drift birth check: {e}"))?;
        let probe_after = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let mut birth_max_abs_logit_diff = 0.0_f64;
        for (a, b) in probe_before.iter().zip(probe_after.iter()) {
            birth_max_abs_logit_diff = birth_max_abs_logit_diff.max(max_abs_diff(a, b) as f64);
        }
        if birth_max_abs_logit_diff != 0.0 {
            bail!("zero-drift birth invariant violated: {birth_max_abs_logit_diff}");
        }

        let (base_ret12_vec, base_ret12) = eval_retention_batched(&mut solver, &merge_gate_ret12, None)?;
        let (base_ret32_vec, base_ret32) = eval_retention_batched(&mut solver, &fresh_ind_ret32, None)?;

        let snap_base = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot base weights: {e}"))?;
        let base_weights_sha256 = hash_upper_weights_snapshot(&snap_base);

        let base_acts = capture_anchor_activations(
            solver.model_mut(),
            &ret_samples,
            layer_start,
            layer_end,
            128,
        )
        .map_err(|e| anyhow::anyhow!("capture base anchor activations: {e}"))?;
        let base_anchor_basis = build_anchor_nullspace_basis(&base_acts, 48, 64, 0.999);

        eprintln!(
            "[Wave C7-Dev {:5.1}s] Base loaded (L{}-L{}, base_sha={}..., birth_drift=0.0, Ret12={}/12, FreshIndRet32={}/32)",
            t_gpu.elapsed().as_secs_f64(),
            layer_start,
            layer_end,
            &base_weights_sha256[..12],
            base_ret12["passed"],
            base_ret32["passed"],
        );

        // Precompute Bootstrap pairs & shared frozen-prefix cache (L0..L11 NEVER change!)
        let boot_all_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .map(|t| task_to_flat_pair(&t.inner, &t.inner.reference_noble_flat))
            .collect::<Result<Vec<_>>>()?;
        // 128 train pairs (8 per family across all 16 families = 2.5 epochs at 400 micro-batches!),
        // 2 val pairs, 16 replay pairs (1 per family)
        let boot_train_pairs = &boot_all_pairs[0..128];
        let boot_val_pairs = &boot_all_pairs[128..130];
        let boot_replay16 = &boot_all_pairs[208..224];

        let mut prefix_cache: BTreeMap<String, CachedPrefixSample> = BTreeMap::new();
        let boot_raw_samples: Vec<TrainingSample> = boot_train_pairs
            .iter()
            .map(|(p, t)| pair_to_training_sample(solver.tokenizer(), p, t))
            .collect();
        let boot_mixed_samples = mix_retention_replay_20pct(&boot_raw_samples, &ret_samples);
        let boot_val_samples: Vec<TrainingSample> = boot_val_pairs
            .iter()
            .map(|(p, t)| pair_to_training_sample(solver.tokenizer(), p, t))
            .collect();
        let boot_cached =
            cached_prefixes_dedup(&mut solver, &boot_mixed_samples, layer_start, &mut prefix_cache)?;
        let boot_val_cached =
            cached_prefixes_dedup(&mut solver, &boot_val_samples, layer_start, &mut prefix_cache)?;

        // STEP 2: Run Seeds (`G0 -> G1 -> G2` + matched `frozen_G0_producer_ctrl`)
        let mut seed_reports: Vec<Value> = Vec::new();
        let mut max_pnull_leakage = 0.0_f64;
        let mut g0_dev_ge_8_seeds = 0usize;
        let mut fixed_probe_rising_seeds = 0usize;
        let mut producer_clause4_passing_seeds = 0usize;
        let mut total_optimizer_updates = 0usize;

        for (s_idx, &seed) in cfg.seeds.iter().enumerate() {
            let t_seed = Instant::now();
            check_gpu_wall_cap(
                t_gpu.elapsed().as_secs_f64(),
                180.0,
                cfg.gpu_bail_cap_secs,
                &format!("seed{s_idx}_start"),
            )?;

            // --- Stage 0: Train `G0` on flat Bootstrap (`L12-L23`, `grad_accum = 4`, `>= 100` steps) ---
            solver
                .model_mut()
                .restore_upper_weights(&snap_base)
                .map_err(|e| anyhow::anyhow!("restore base seed {s_idx}: {e}"))?;
            check_gpu_wall_cap(
                t_gpu.elapsed().as_secs_f64(),
                90.0,
                cfg.gpu_bail_cap_secs,
                &format!("seed{s_idx}_g0_train"),
            )?;
            let g0_cfg = DeepLoraConfig {
                layer_start,
                layer_end,
                rank: cfg.lora_rank,
                alpha: 24.0,
                lr: 8.5e-4,
                min_lr: 1.0e-4,
                weight_decay: 0.04,
                max_steps: cfg.gen0_steps,
                grad_accum_steps: grad_accum,
                seed: seed ^ 0x6E00,
                ..DeepLoraConfig::default()
            };
            let (ad_g0, rep_g0) =
                train_deep_lora_rust_cuda(solver.model(), &boot_cached, &boot_val_cached, &g0_cfg)
                    .map_err(|e| anyhow::anyhow!("train G0 seed {s_idx}: {e}"))?;
            total_optimizer_updates += rep_g0.optimizer_updates;
            let (gate_g0, ret12_g0, leak_g0, _) = merge_with_anchor_and_12probe_gate(
                &mut solver,
                &ad_g0,
                &ret_samples,
                Some(&base_anchor_basis),
                &merge_gate_ret12,
                &base_ret12_vec,
                layer_start,
                layer_end,
                &format!("seed{s_idx}_g0"),
            )?;
            max_pnull_leakage = max_pnull_leakage.max(leak_g0);
            let snap_g0 = solver
                .model()
                .snapshot_upper_weights(layer_start, layer_end)
                .map_err(|e| anyhow::anyhow!("snapshot G0 seed {s_idx}: {e}"))?;
            let g0_weights_sha256 = hash_upper_weights_snapshot(&snap_g0);

            let (_, ret32_g0) =
                eval_retention_batched(&mut solver, &fresh_ind_ret32, Some(&base_ret32_vec))?;
            let (dev_g0_pass, wp_g0_pass, ladder_g0) = eval_checkpoint_ladder(
                &mut solver,
                verifier,
                corpus,
                cfg,
                seed,
                &t_gpu,
                &format!("seed{s_idx}_g0_ladder"),
            )?;

            // G0 Wake on Forge-1 (lineage) + Forge-2 & Forge-3 (frozen_G0 producer controls!)
            check_gpu_wall_cap(
                t_gpu.elapsed().as_secs_f64(),
                45.0,
                cfg.gpu_bail_cap_secs,
                &format!("seed{s_idx}_g0_forge_wake"),
            )?;
            let (d1_g0, _, tr_f1_g0, uq_f1_g0, rep_w1_g0) = run_flat_wake_search_live(
                &mut solver,
                verifier,
                &corpus.forge_1,
                cfg.wake_batch_size,
                cfg.wake_passes,
                24,
                seed ^ 0xF101,
            )?;
            let (d2_g0, _, tr_f2_g0, uq_f2_g0, rep_w2_g0) = run_flat_wake_search_live(
                &mut solver,
                verifier,
                &corpus.forge_2,
                cfg.wake_batch_size,
                cfg.wake_passes,
                24,
                seed ^ 0xF201,
            )?;
            let (d3_g0, _, tr_f3_g0, uq_f3_g0, rep_w3_g0) = run_flat_wake_search_live(
                &mut solver,
                verifier,
                &corpus.forge_3,
                cfg.wake_batch_size,
                cfg.wake_passes,
                24,
                seed ^ 0xF301,
            )?;

            eprintln!(
                "[Wave C7-Dev {:5.1}s | Seed {}] G0 (sha={}..., scale={}): Dev={}/32, L1/L2/L3 g={}/{}/{} w={}/{}/{}, Probe w={}/16, Forge F1={} F2(G0)={} F3(G0)={}, Ret32={}/32 (lost={})",
                t_gpu.elapsed().as_secs_f64(),
                s_idx,
                &g0_weights_sha256[..10],
                gate_g0["accepted_scale"],
                dev_g0_pass,
                ladder_g0["summary_counts"]["l1_greedy_of_16"],
                ladder_g0["summary_counts"]["l2_greedy_of_16"],
                ladder_g0["summary_counts"]["l3_greedy_of_16"],
                ladder_g0["summary_counts"]["l1_wake_of_16"],
                ladder_g0["summary_counts"]["l2_wake_of_16"],
                ladder_g0["summary_counts"]["l3_wake_of_16"],
                wp_g0_pass,
                d1_g0.len(),
                d2_g0.len(),
                d3_g0.len(),
                ret32_g0["passed"],
                ret32_g0["lost"],
            );

            // --- Stage 1: Train `G1` from `G0` on `D1(G0)` ---
            check_gpu_wall_cap(
                t_gpu.elapsed().as_secs_f64(),
                60.0,
                cfg.gpu_bail_cap_secs,
                &format!("seed{s_idx}_g1_train"),
            )?;
            let d1_pairs: Vec<(String, String)> = d1_g0
                .iter()
                .map(|(t, src)| task_to_flat_pair(&t.inner, src))
                .collect::<Result<Vec<_>>>()?;
            let (s1_tr_raw, s1_va_raw) = build_stage_samples(
                solver.tokenizer(),
                &d1_pairs,
                &[],
                boot_replay16,
                &ret_samples,
            );
            let s1_tr =
                cached_prefixes_dedup(&mut solver, &s1_tr_raw, layer_start, &mut prefix_cache)?;
            let s1_va =
                cached_prefixes_dedup(&mut solver, &s1_va_raw, layer_start, &mut prefix_cache)?;
            let g1_cfg = DeepLoraConfig {
                layer_start,
                layer_end,
                rank: cfg.lora_rank,
                alpha: 24.0,
                lr: 6.5e-4,
                min_lr: 1.0e-4,
                weight_decay: 0.02,
                max_steps: cfg.stage_steps,
                grad_accum_steps: grad_accum,
                seed: seed ^ 0x6E01,
                ..DeepLoraConfig::default()
            };
            let (ad_g1, rep_g1) =
                train_deep_lora_rust_cuda(solver.model(), &s1_tr, &s1_va, &g1_cfg)
                    .map_err(|e| anyhow::anyhow!("train G1 seed {s_idx}: {e}"))?;
            total_optimizer_updates += rep_g1.optimizer_updates;
            let (gate_g1, ret12_g1, leak_g1, _) = merge_with_anchor_and_12probe_gate(
                &mut solver,
                &ad_g1,
                &ret_samples,
                None,
                &merge_gate_ret12,
                &base_ret12_vec,
                layer_start,
                layer_end,
                &format!("seed{s_idx}_g1"),
            )?;
            max_pnull_leakage = max_pnull_leakage.max(leak_g1);
            let snap_g1 = solver
                .model()
                .snapshot_upper_weights(layer_start, layer_end)
                .map_err(|e| anyhow::anyhow!("snapshot G1 seed {s_idx}: {e}"))?;
            let g1_weights_sha256 = hash_upper_weights_snapshot(&snap_g1);

            let (_, ret32_g1) =
                eval_retention_batched(&mut solver, &fresh_ind_ret32, Some(&base_ret32_vec))?;
            let (dev_g1_pass, wp_g1_pass, ladder_g1) = eval_checkpoint_ladder(
                &mut solver,
                verifier,
                corpus,
                cfg,
                seed,
                &t_gpu,
                &format!("seed{s_idx}_g1_ladder"),
            )?;

            // G1 runs Wake on the EXACT SAME Forge-2 as frozen G0!
            check_gpu_wall_cap(
                t_gpu.elapsed().as_secs_f64(),
                25.0,
                cfg.gpu_bail_cap_secs,
                &format!("seed{s_idx}_g1_forge2_wake"),
            )?;
            let (d2_g1, _, tr_f2_g1, uq_f2_g1, rep_w2_g1) = run_flat_wake_search_live(
                &mut solver,
                verifier,
                &corpus.forge_2,
                cfg.wake_batch_size,
                cfg.wake_passes,
                24,
                seed ^ 0xF201,
            )?;

            eprintln!(
                "[Wave C7-Dev {:5.1}s | Seed {}] G1 (sha={}..., scale={}): Dev={}/32, L1/L2/L3 g={}/{}/{} w={}/{}/{}, Probe w={}/16, F2(G1)={} vs F2(G0)={}, Ret32={}/32 (lost={})",
                t_gpu.elapsed().as_secs_f64(),
                s_idx,
                &g1_weights_sha256[..10],
                gate_g1["accepted_scale"],
                dev_g1_pass,
                ladder_g1["summary_counts"]["l1_greedy_of_16"],
                ladder_g1["summary_counts"]["l2_greedy_of_16"],
                ladder_g1["summary_counts"]["l3_greedy_of_16"],
                ladder_g1["summary_counts"]["l1_wake_of_16"],
                ladder_g1["summary_counts"]["l2_wake_of_16"],
                ladder_g1["summary_counts"]["l3_wake_of_16"],
                wp_g1_pass,
                d2_g1.len(),
                d2_g0.len(),
                ret32_g1["passed"],
                ret32_g1["lost"],
            );

            // --- Stage 2: Train `G2` from `G1` on `D2(G1) + D1(G0)` ---
            check_gpu_wall_cap(
                t_gpu.elapsed().as_secs_f64(),
                35.0,
                cfg.gpu_bail_cap_secs,
                &format!("seed{s_idx}_g2_train"),
            )?;
            let d2_g1_pairs: Vec<(String, String)> = d2_g1
                .iter()
                .map(|(t, src)| task_to_flat_pair(&t.inner, src))
                .collect::<Result<Vec<_>>>()?;
            let (s2_tr_raw, s2_va_raw) = build_stage_samples(
                solver.tokenizer(),
                &d2_g1_pairs,
                &d1_pairs,
                boot_replay16,
                &ret_samples,
            );
            let s2_tr =
                cached_prefixes_dedup(&mut solver, &s2_tr_raw, layer_start, &mut prefix_cache)?;
            let s2_va =
                cached_prefixes_dedup(&mut solver, &s2_va_raw, layer_start, &mut prefix_cache)?;
            let g2_cfg = DeepLoraConfig {
                layer_start,
                layer_end,
                rank: cfg.lora_rank,
                alpha: 24.0,
                lr: 6.5e-4,
                min_lr: 1.0e-4,
                weight_decay: 0.02,
                max_steps: cfg.stage_steps,
                grad_accum_steps: grad_accum,
                seed: seed ^ 0x6E02,
                ..DeepLoraConfig::default()
            };
            let (ad_g2, rep_g2) =
                train_deep_lora_rust_cuda(solver.model(), &s2_tr, &s2_va, &g2_cfg)
                    .map_err(|e| anyhow::anyhow!("train G2 seed {s_idx}: {e}"))?;
            total_optimizer_updates += rep_g2.optimizer_updates;
            let (gate_g2, ret12_g2, leak_g2, g1_anchor_basis) = merge_with_anchor_and_12probe_gate(
                &mut solver,
                &ad_g2,
                &ret_samples,
                None,
                &merge_gate_ret12,
                &base_ret12_vec,
                layer_start,
                layer_end,
                &format!("seed{s_idx}_g2"),
            )?;
            max_pnull_leakage = max_pnull_leakage.max(leak_g2);
            let snap_g2 = solver
                .model()
                .snapshot_upper_weights(layer_start, layer_end)
                .map_err(|e| anyhow::anyhow!("snapshot G2 seed {s_idx}: {e}"))?;
            let g2_weights_sha256 = hash_upper_weights_snapshot(&snap_g2);

            let (_, ret32_g2) =
                eval_retention_batched(&mut solver, &fresh_ind_ret32, Some(&base_ret32_vec))?;
            let (dev_g2_pass, wp_g2_pass, ladder_g2) = eval_checkpoint_ladder(
                &mut solver,
                verifier,
                corpus,
                cfg,
                seed,
                &t_gpu,
                &format!("seed{s_idx}_g2_ladder"),
            )?;

            // G2 runs Wake on the EXACT SAME Forge-3 as frozen G0!
            check_gpu_wall_cap(
                t_gpu.elapsed().as_secs_f64(),
                25.0,
                cfg.gpu_bail_cap_secs,
                &format!("seed{s_idx}_g2_forge3_wake"),
            )?;
            let (d3_g2, _, tr_f3_g2, uq_f3_g2, rep_w3_g2) = run_flat_wake_search_live(
                &mut solver,
                verifier,
                &corpus.forge_3,
                cfg.wake_batch_size,
                cfg.wake_passes,
                24,
                seed ^ 0xF301,
            )?;

            eprintln!(
                "[Wave C7-Dev {:5.1}s | Seed {}] G2 (sha={}..., scale={}): Dev={}/32, L1/L2/L3 g={}/{}/{} w={}/{}/{}, Probe w={}/16, F3(G2)={} vs F3(G0)={}, Ret32={}/32 (lost={})",
                t_gpu.elapsed().as_secs_f64(),
                s_idx,
                &g2_weights_sha256[..10],
                gate_g2["accepted_scale"],
                dev_g2_pass,
                ladder_g2["summary_counts"]["l1_greedy_of_16"],
                ladder_g2["summary_counts"]["l2_greedy_of_16"],
                ladder_g2["summary_counts"]["l3_greedy_of_16"],
                ladder_g2["summary_counts"]["l1_wake_of_16"],
                ladder_g2["summary_counts"]["l2_wake_of_16"],
                ladder_g2["summary_counts"]["l3_wake_of_16"],
                wp_g2_pass,
                d3_g2.len(),
                d3_g0.len(),
                ret32_g2["passed"],
                ret32_g2["lost"],
            );

            // --- Control: `frozen_G0_producer_ctrl` (`F2` from shared `snap_g1`, using `D2(G0) + D1(G0)`) ---
            check_gpu_wall_cap(
                t_gpu.elapsed().as_secs_f64(),
                35.0,
                cfg.gpu_bail_cap_secs,
                &format!("seed{s_idx}_frozen_g0_ctrl_train"),
            )?;
            solver
                .model_mut()
                .restore_upper_weights(&snap_g1)
                .map_err(|e| anyhow::anyhow!("restore G1 for frozen_G0_ctrl seed {s_idx}: {e}"))?;
            let d2_g0_pairs: Vec<(String, String)> = d2_g0
                .iter()
                .map(|(t, src)| task_to_flat_pair(&t.inner, src))
                .collect::<Result<Vec<_>>>()?;
            let (f2_tr_raw, f2_va_raw) = build_stage_samples(
                solver.tokenizer(),
                &d2_g0_pairs,
                &d1_pairs,
                boot_replay16,
                &ret_samples,
            );
            let f2_tr =
                cached_prefixes_dedup(&mut solver, &f2_tr_raw, layer_start, &mut prefix_cache)?;
            let f2_va =
                cached_prefixes_dedup(&mut solver, &f2_va_raw, layer_start, &mut prefix_cache)?;
            let f2_cfg = DeepLoraConfig {
                layer_start,
                layer_end,
                rank: cfg.lora_rank,
                alpha: 24.0,
                lr: 6.5e-4,
                min_lr: 1.0e-4,
                weight_decay: 0.02,
                max_steps: cfg.stage_steps,
                grad_accum_steps: grad_accum,
                seed: seed ^ 0xF002,
                ..DeepLoraConfig::default()
            };
            let (ad_f2, rep_f2) =
                train_deep_lora_rust_cuda(solver.model(), &f2_tr, &f2_va, &f2_cfg)
                    .map_err(|e| anyhow::anyhow!("train frozen_g0_ctrl F2 seed {s_idx}: {e}"))?;
            total_optimizer_updates += rep_f2.optimizer_updates;
            let (gate_f2, ret12_f2, leak_f2, _) = merge_with_anchor_and_12probe_gate(
                &mut solver,
                &ad_f2,
                &ret_samples,
                Some(&g1_anchor_basis),
                &merge_gate_ret12,
                &base_ret12_vec,
                layer_start,
                layer_end,
                &format!("seed{s_idx}_frozen_g0_f2"),
            )?;
            max_pnull_leakage = max_pnull_leakage.max(leak_f2);
            let snap_f2 = solver
                .model()
                .snapshot_upper_weights(layer_start, layer_end)
                .map_err(|e| anyhow::anyhow!("snapshot F2 seed {s_idx}: {e}"))?;
            let f2_weights_sha256 = hash_upper_weights_snapshot(&snap_f2);

            let (_, ret32_f2) =
                eval_retention_batched(&mut solver, &fresh_ind_ret32, Some(&base_ret32_vec))?;
            let (dev_f2_pass, wp_f2_pass, ladder_f2) = eval_checkpoint_ladder(
                &mut solver,
                verifier,
                corpus,
                cfg,
                seed,
                &t_gpu,
                &format!("seed{s_idx}_f2_ladder"),
            )?;

            // Evaluate per-seed futility clauses
            let seed_g0_dev_ok = dev_g0_pass >= 8;
            if seed_g0_dev_ok {
                g0_dev_ge_8_seeds += 1;
            }
            let seed_probe_rising_ok = wp_g2_pass > 0 && wp_g2_pass > wp_g0_pass;
            if seed_probe_rising_ok {
                fixed_probe_rising_seeds += 1;
            }
            let g0_lost = ret32_g0["lost"].as_u64().unwrap_or(99);
            let g1_lost = ret32_g1["lost"].as_u64().unwrap_or(99);
            let g2_lost = ret32_g2["lost"].as_u64().unwrap_or(99);
            let zero_paired_losses_lineage = g0_lost == 0 && g1_lost == 0 && g2_lost == 0;
            let producer_f2_beats_g0 = d2_g1.len() > d2_g0.len();
            let producer_f3_beats_g0 = d3_g2.len() > d3_g0.len();
            let ge4_per_transition = d1_g0.len() >= 4 && d2_g1.len() >= 4 && d3_g2.len() >= 4;
            let seed_clause4_ok = producer_f2_beats_g0
                && producer_f3_beats_g0
                && ge4_per_transition
                && zero_paired_losses_lineage;
            if seed_clause4_ok {
                producer_clause4_passing_seeds += 1;
            }

            let lineage_updates =
                rep_g0.optimizer_updates + rep_g1.optimizer_updates + rep_g2.optimizer_updates;
            let frozen_ctrl_updates =
                rep_g0.optimizer_updates + rep_g1.optimizer_updates + rep_f2.optimizer_updates;

            eprintln!(
                "[Wave C7-Dev {:5.1}s | Seed {} DONE in {:.1}s] F2(ctrl) Dev={}/32 Probe w={}/16 Ret32={}/32(lost={}) | Clauses: c2={}, c3={}, c4={}",
                t_gpu.elapsed().as_secs_f64(),
                s_idx,
                t_seed.elapsed().as_secs_f64(),
                dev_f2_pass,
                wp_f2_pass,
                ret32_f2["passed"],
                ret32_f2["lost"],
                seed_g0_dev_ok,
                seed_probe_rising_ok,
                seed_clause4_ok,
            );

            seed_reports.push(json!({
                "seed_index": s_idx,
                "seed": seed,
                "wall_secs": t_seed.elapsed().as_secs_f64(),
                "weights_sha256_receipts": {
                    "base_frozen": base_weights_sha256,
                    "g0": g0_weights_sha256,
                    "g1": g1_weights_sha256,
                    "g2": g2_weights_sha256,
                    "frozen_g0_producer_ctrl_f2": f2_weights_sha256,
                    "g0_changed_vs_base": g0_weights_sha256 != base_weights_sha256,
                    "g1_changed_vs_g0": g1_weights_sha256 != g0_weights_sha256,
                    "g2_changed_vs_g1": g2_weights_sha256 != g1_weights_sha256,
                    "f2_changed_vs_g1": f2_weights_sha256 != g1_weights_sha256,
                },
                "difficulty_ladder": {
                    "g0": ladder_g0,
                    "g1": ladder_g1,
                    "g2": ladder_g2,
                    "frozen_g0_producer_ctrl": ladder_f2,
                },
                "producer_comparison_wake": {
                    "forge_1_by_g0": rep_w1_g0,
                    "forge_2_by_g1": rep_w2_g1,
                    "forge_2_by_frozen_g0": rep_w2_g0,
                    "forge_3_by_g2": rep_w3_g2,
                    "forge_3_by_frozen_g0": rep_w3_g0,
                    "g1_beats_frozen_g0_on_forge_2": producer_f2_beats_g0,
                    "g2_beats_frozen_g0_on_forge_3": producer_f3_beats_g0,
                    "ge4_fresh_verified_per_transition": ge4_per_transition,
                    "lineage_wake_trajectories": tr_f1_g0 + tr_f2_g1 + tr_f3_g2,
                    "lineage_wake_unique_verifier_calls": uq_f1_g0 + uq_f2_g1 + uq_f3_g2,
                    "frozen_g0_wake_trajectories": tr_f1_g0 + tr_f2_g0 + tr_f3_g0,
                    "frozen_g0_wake_unique_verifier_calls": uq_f1_g0 + uq_f2_g0 + uq_f3_g0,
                    "fixed_probe_wake_curve_g0_g1_g2_f2": [wp_g0_pass, wp_g1_pass, wp_g2_pass, wp_f2_pass],
                },
                "sleep_consolidation": {
                    "grad_accum": grad_accum,
                    "g0": {
                        "updates": rep_g0.optimizer_updates,
                        "micro_batches": rep_g0.optimizer_updates * grad_accum,
                        "initial_val_nll": rep_g0.initial_dev_val_nll,
                        "final_val_nll": rep_g0.final_dev_val_nll,
                        "gate": gate_g0,
                        "merge_gate_ret12": ret12_g0,
                    },
                    "g1": {
                        "updates": rep_g1.optimizer_updates,
                        "micro_batches": rep_g1.optimizer_updates * grad_accum,
                        "initial_val_nll": rep_g1.initial_dev_val_nll,
                        "final_val_nll": rep_g1.final_dev_val_nll,
                        "gate": gate_g1,
                        "merge_gate_ret12": ret12_g1,
                    },
                    "g2": {
                        "updates": rep_g2.optimizer_updates,
                        "micro_batches": rep_g2.optimizer_updates * grad_accum,
                        "initial_val_nll": rep_g2.initial_dev_val_nll,
                        "final_val_nll": rep_g2.final_dev_val_nll,
                        "gate": gate_g2,
                        "merge_gate_ret12": ret12_g2,
                    },
                    "frozen_g0_producer_ctrl_f2": {
                        "shared_g1_branch_point": true,
                        "updates": rep_f2.optimizer_updates,
                        "micro_batches": rep_f2.optimizer_updates * grad_accum,
                        "initial_val_nll": rep_f2.initial_dev_val_nll,
                        "final_val_nll": rep_f2.final_dev_val_nll,
                        "gate": gate_f2,
                        "merge_gate_ret12": ret12_f2,
                    },
                    "compute_parity_exact_match": lineage_updates == frozen_ctrl_updates,
                    "lineage_total_updates": lineage_updates,
                    "frozen_ctrl_total_updates": frozen_ctrl_updates,
                },
                "fresh_independent_32_probe_retention": {
                    "g0": ret32_g0,
                    "g1": ret32_g1,
                    "g2": ret32_g2,
                    "frozen_g0_producer_ctrl": ret32_f2,
                    "zero_paired_losses_across_lineage": zero_paired_losses_lineage,
                },
                "seed_clause_verdicts": {
                    "g0_dev_eval_ge_8_of_32": seed_g0_dev_ok,
                    "fixed_probe_wake_nonzero_and_g2_gt_g0": seed_probe_rising_ok,
                    "clause_4_producer_and_retention": seed_clause4_ok,
                },
            }));
        }

        let gpu_wall_secs = t_gpu.elapsed().as_secs_f64();
        let gate_inputs = FutilityGateInputs {
            positive_control_100pct: pos_ctrl_report["positive_control_100pct"]
                .as_bool()
                .unwrap_or(false),
            live_noble_eval_pool_parity: pos_ctrl_report["live_noble_eval_pool_parity"]
                .as_bool()
                .unwrap_or(false),
            eval_pool_checks_total: pos_ctrl_report["eval_pool_checks_total"]
                .as_u64()
                .unwrap_or(0) as usize,
            leaked_arenas: verifier.total_leaked_arenas,
            num_seeds: cfg.seeds.len(),
            g0_dev_ge_8_of_32_seeds: g0_dev_ge_8_seeds,
            fixed_probe_nonzero_and_rising_seeds: fixed_probe_rising_seeds,
            producer_lineage_wins_with_ge4_and_zero_ret_losses_seeds:
                producer_clause4_passing_seeds,
            gpu_wall_secs,
            gpu_wall_cap_secs: cfg.gpu_wall_cap_secs,
        };
        let (verdict, gate_report) = evaluate_c7_futility_gate(&gate_inputs);

        let mut rm = serde_json::Map::new();
        rm.insert("format".into(), json!(WAVE_C7_FORMAT));
        rm.insert("status".into(), json!("completed_live_gpu"));
        rm.insert("enabled".into(), json!(true));
        rm.insert("regime".into(), json!("sleep_consolidation"));
        rm.insert("campaign_alpha_spent".into(), json!(0.0));
        rm.insert("alpha_spent".into(), json!(0.0));
        rm.insert("teacher_calls".into(), json!(0));
        rm.insert("optimizer_updates".into(), json!(total_optimizer_updates));
        rm.insert("external_lockboxes_spent".into(), json!(0));
        rm.insert("python_in_inference_or_training".into(), json!(false));
        rm.insert("pure_rust_cuda_zero_python".into(), json!(true));
        rm.insert("noble_repo_read_only".into(), json!(true));
        rm.insert("noble_repo_writes".into(), json!(0));
        rm.insert("ground_truth_peeking".into(), json!(false));
        rm.insert("used_canonical_fallback".into(), json!(false));
        rm.insert("reference_solutions_injected".into(), json!(0));
        rm.insert("opaque_lib_macro_tokens_dropped".into(), json!(true));
        rm.insert("seeds".into(), json!(cfg.seeds));
        rm.insert("noble_commit".into(), json!(cfg.noble_commit));
        rm.insert("rsilab_commit".into(), json!(cfg.rsilab_commit));
        rm.insert("device_name".into(), json!(device_name));
        rm.insert(
            "deep_layers_consolidated".into(),
            json!((layer_start..=layer_end).collect::<Vec<_>>()),
        );
        rm.insert("lora_rank".into(), json!(cfg.lora_rank));
        rm.insert("grad_accum".into(), json!(grad_accum));
        rm.insert("gen0_steps".into(), json!(cfg.gen0_steps));
        rm.insert("stage_steps".into(), json!(cfg.stage_steps));
        rm.insert("gpu_wall_secs".into(), json!(gpu_wall_secs));
        rm.insert("gpu_bail_cap_secs".into(), json!(cfg.gpu_bail_cap_secs));
        rm.insert("gpu_wall_cap_secs".into(), json!(cfg.gpu_wall_cap_secs));
        rm.insert("birth_max_abs_logit_diff".into(), json!(birth_max_abs_logit_diff));
        rm.insert("max_f64_nullspace_leakage".into(), json!(max_pnull_leakage));
        rm.insert("base_weights_sha256".into(), json!(base_weights_sha256));
        rm.insert("positive_control_and_live_stepper".into(), pos_ctrl_report);
        rm.insert(
            "live_stepper_runtime_totals".into(),
            json!({
                "total_eval_batch_calls": verifier.total_eval_batch_calls,
                "total_vector_checks": verifier.total_vector_checks,
                "total_leaked_arenas": verifier.total_leaked_arenas,
            }),
        );
        rm.insert("corpus_hygiene".into(), corpus.hygiene_report.clone());
        rm.insert("retention_suite_hygiene".into(), ret_hygiene);
        rm.insert(
            "base_retention".into(),
            json!({
                "merge_gate_12": base_ret12,
                "fresh_independent_32": base_ret32,
            }),
        );
        rm.insert("seeds_reports".into(), json!(seed_reports));
        rm.insert("futility_gate".into(), gate_report);
        rm.insert("dev_futility_verdict".into(), json!(verdict));
        Ok(sort_json_value(&Value::Object(rm)))
    }
}

// ---------------------------------------------------------------------------
// Top-Level Entry Point
// ---------------------------------------------------------------------------

pub fn run_noble_dev_futility_c7(cfg: &NobleDevFutilityC7Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_c7_path(&cfg.run_root, "c7_run_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_c7_path(out, "c7_results_out")?;
    }
    fs::create_dir_all(&cfg.run_root)?;

    let ret_hygiene = verify_c7_retention_suites_disjoint()?;
    let corpus = build_c7_corpus(cfg.seeds.first().copied().unwrap_or(DEFAULT_C7_SEEDS[0]))?;

    let stepper_bin = cfg
        .noble_stepper_bin
        .clone()
        .ok_or_else(|| anyhow::anyhow!("--noble-stepper-bin is required for live noble-stepper @ 9b6a8d76 verification"))?;
    let mut verifier = LiveNobleC7Verifier::new(stepper_bin);
    let pos_ctrl_report =
        run_positive_control_and_parity(&mut verifier, &corpus, &cfg.noble_commit)?;

    if cfg.pre_gpu_only {
        let report = sort_json_value(&json!({
            "format": WAVE_C7_FORMAT,
            "status": "completed_pre_gpu_only",
            "enabled": true,
            "regime": "sleep_consolidation",
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "external_lockboxes_spent": 0,
            "python_in_inference_or_training": false,
            "noble_repo_writes": 0,
            "gpu_wall_secs": 0.0,
            "noble_commit": cfg.noble_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "positive_control_and_live_stepper": pos_ctrl_report,
            "corpus_hygiene": corpus.hygiene_report,
            "retention_suite_hygiene": ret_hygiene,
        }));
        assert_no_c7_host_leaks(&report)?;
        if let Some(ref out) = cfg.results_out {
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
        }
        return Ok(report);
    }

    #[cfg(feature = "cuda")]
    {
        let report = live_gpu::run_live_c7_gpu_experiment(
            cfg,
            &corpus,
            &mut verifier,
            pos_ctrl_report,
            ret_hygiene,
        )?;
        assert_no_c7_host_leaks(&report)?;
        if let Some(ref out) = cfg.results_out {
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
        }
        Ok(report)
    }

    #[cfg(not(feature = "cuda"))]
    {
        bail!("noble-dev-futility-c7 live GPU execution requires `--features cuda`");
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_c7_default_off_and_firewalls() {
        let cfg = NobleDevFutilityC7Config::default();
        assert!(!cfg.enabled);
        let rep = run_noble_dev_futility_c7(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["external_lockboxes_spent"], 0);
        assert_eq!(rep["noble_repo_writes"], 0);
        assert_no_c7_host_leaks(&rep).expect("disabled report clean");

        // Leak firewall must reject forbidden path/IP/host fragments
        let bad_path = json!({"path": concat!("/", "home", "/user/file")});
        assert!(assert_no_c7_host_leaks(&bad_path).is_err());
        let bad_ip = json!({"host": concat!("192", ".", "168", ".1.233")});
        assert!(assert_no_c7_host_leaks(&bad_ip).is_err());
        let bad_host = json!({"host": concat!("spark", "-", "0002")});
        assert!(assert_no_c7_host_leaks(&bad_host).is_err());

        // Write firewall must reject protected paths & environment-lab
        assert!(assert_writable_c7_path(Path::new("ratchet.json"), "t").is_err());
        assert!(assert_writable_c7_path(Path::new("data/registry.jsonl"), "t").is_err());
        assert!(assert_writable_c7_path(Path::new("environment-lab/sealed"), "t").is_err());
        assert!(assert_writable_c7_path(Path::new("/git/noble/foo"), "t").is_err());
        assert!(
            assert_writable_c7_path(Path::new("data/evidence/wave_c7_noble_dev_futility.json"), "ok")
                .is_ok()
        );
    }

    #[test]
    fn test_c7_l1_l2_l3_exact_idiom_edit_distances_and_disjointness() {
        let corpus = build_c7_corpus(DEFAULT_C7_SEEDS[0]).expect("build c7 corpus");
        assert_eq!(corpus.bootstrap.len(), 256);
        assert_eq!(corpus.dev_eval.len(), 32);
        assert_eq!(corpus.l1_eval.len(), 16);
        assert_eq!(corpus.l2_eval.len(), 16);
        assert_eq!(corpus.l3_eval.len(), 16);
        assert_eq!(corpus.fixed_wake_probe.len(), 16);
        assert_eq!(corpus.forge_1.len(), 24);
        assert_eq!(corpus.forge_2.len(), 24);
        assert_eq!(corpus.forge_3.len(), 24);

        let boot_tups: Vec<[String; 4]> = corpus
            .bootstrap
            .iter()
            .map(|t| t.idiom_tuple.clone())
            .collect();

        for t in &corpus.l1_eval {
            let tup = [
                t.idiom_tuple[0].as_str(),
                t.idiom_tuple[1].as_str(),
                t.idiom_tuple[2].as_str(),
                t.idiom_tuple[3].as_str(),
            ];
            assert_eq!(min_idiom_edit_distance_vs_pool(&tup, &boot_tups), 1);
            assert_eq!(t.min_edit_dist_vs_bootstrap, 1);
        }
        for t in &corpus.l2_eval {
            let tup = [
                t.idiom_tuple[0].as_str(),
                t.idiom_tuple[1].as_str(),
                t.idiom_tuple[2].as_str(),
                t.idiom_tuple[3].as_str(),
            ];
            assert_eq!(min_idiom_edit_distance_vs_pool(&tup, &boot_tups), 2);
            assert_eq!(t.min_edit_dist_vs_bootstrap, 2);
        }
        for t in &corpus.l3_eval {
            let tup = [
                t.idiom_tuple[0].as_str(),
                t.idiom_tuple[1].as_str(),
                t.idiom_tuple[2].as_str(),
                t.idiom_tuple[3].as_str(),
            ];
            assert!(min_idiom_edit_distance_vs_pool(&tup, &boot_tups) >= 3);
            assert!(t.min_edit_dist_vs_bootstrap >= 3);
        }
        // FixedWakeProbe: first 8 are L1 (dist==1), last 8 are L2 (dist==2)
        for t in &corpus.fixed_wake_probe[..8] {
            assert_eq!(t.min_edit_dist_vs_bootstrap, 1);
            assert_eq!(t.tier_label, "L1");
        }
        for t in &corpus.fixed_wake_probe[8..] {
            assert_eq!(t.min_edit_dist_vs_bootstrap, 2);
            assert_eq!(t.tier_label, "L2");
        }
        // Verify 0 `dip` / `[` / `]` / `lib_` tokens anywhere in the entire corpus
        for t in corpus
            .bootstrap
            .iter()
            .chain(corpus.l1_eval.iter())
            .chain(corpus.l2_eval.iter())
            .chain(corpus.l3_eval.iter())
            .chain(corpus.fixed_wake_probe.iter())
            .chain(corpus.forge_1.iter())
            .chain(corpus.forge_2.iter())
            .chain(corpus.forge_3.iter())
        {
            let toks = extract_solve_body_tokens(&t.inner.reference_noble_flat).expect("body toks");
            for tok in &toks {
                assert!(!matches!(tok.as_str(), "[" | "]" | "dip"));
                assert!(!tok.starts_with("lib_"));
            }
        }
    }

    #[test]
    fn test_c7_common_input_semantic_hash_collision_and_separation() {
        let p2: Vec<String> = vec!["a".into(), "b".into()];
        // Equivalent flat-stack ASTs computing `a^2 - b^2` MUST produce identical common-input hash
        let (sha1, u1) = compute_common_input_semantic_hash_c7(
            "def solve [ dup * swap dup * swap - ]",
            &p2,
        )
        .expect("diffsq flat");
        let (sha2, u2) = compute_common_input_semantic_hash_c7(
            "def solve [ over over - rot rot + * ]",
            &p2,
        )
        .expect("factored flat");
        assert_eq!(sha1, sha2);
        assert_eq!(u1, u2);

        // Distinct function `a^2 + b^2` MUST NOT collide
        let (sha3, _) = compute_common_input_semantic_hash_c7(
            "def solve [ dup * swap dup * + ]",
            &p2,
        )
        .expect("sumsq flat");
        assert_ne!(sha1, sha3);
    }

    #[test]
    fn test_c7_runtime_gpu_cap_bail() {
        // Strictly under cap passes
        assert!(check_gpu_wall_cap(1_200.0, 300.0, DEFAULT_C7_GPU_BAIL_CAP_SECS, "stage_ok").is_ok());
        // Projected overflow above 1,620s MUST bail cleanly
        let err_proj = check_gpu_wall_cap(1_550.0, 90.0, DEFAULT_C7_GPU_BAIL_CAP_SECS, "stage_proj")
            .unwrap_err()
            .to_string();
        assert!(err_proj.contains("projected GPU wall time exceeds cap"));
        // Already at/over 1,620s MUST bail cleanly
        let err_el = check_gpu_wall_cap(1_620.0, 1.0, DEFAULT_C7_GPU_BAIL_CAP_SECS, "stage_el")
            .unwrap_err()
            .to_string();
        assert!(err_el.contains("runtime GPU cap exceeded"));
    }

    #[test]
    fn test_c7_real_weight_hash_changes_on_single_bf16_flip() {
        let o0: Vec<u16> = vec![0x3F80, 0x4000, 0xBF80, 0x0000];
        let k0: Vec<u16> = vec![0x3E80, 0x3F00, 0x4040, 0xC000];
        let v0: Vec<u16> = vec![0x3C00, 0x3D00, 0x3E00, 0x3F00];
        let h1 = hash_bf16_layer_slices(12, 12, &[(12, &o0, &k0, &v0)], None);
        let h2 = hash_bf16_layer_slices(12, 12, &[(12, &o0, &k0, &v0)], None);
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);

        let mut o1 = o0.clone();
        o1[2] ^= 0x0001; // flip 1 LSB in a single BF16 weight!
        let h3 = hash_bf16_layer_slices(12, 12, &[(12, &o1, &k0, &v0)], None);
        assert_ne!(h1, h3, "1-bit BF16 weight flip MUST change weights_sha256");
    }

    #[test]
    fn test_c7_fresh_32_retention_suite_disjoint_and_paired_accounting() {
        let rep = verify_c7_retention_suites_disjoint().expect("c7 retention suites disjoint");
        assert_eq!(rep["fresh_independent_32_count"], 32);
        assert_eq!(rep["c6_vs_c7_independent_overlap"], 0);
        assert_eq!(rep["all_disjoint"], true);

        let base = vec![true, true, false, false, true];
        let cur = vec![true, false, true, false, true];
        let paired = paired_retention_summary(&base, &cur);
        assert_eq!(paired["kept"], 2);
        assert_eq!(paired["gained"], 1);
        assert_eq!(paired["lost"], 1);
        assert_eq!(paired["both_fail"], 1);
        assert_eq!(paired["net_delta_vs_base"], 0);
        // Crucial Sprint 16 erratum catch: net_delta == 0 with +1/-1 MUST still fail zero_paired_losses!
        assert_eq!(paired["zero_paired_losses"], false);
    }

    #[test]
    fn test_c7_futility_gate_verdict_clauses() {
        let passing = FutilityGateInputs {
            positive_control_100pct: true,
            live_noble_eval_pool_parity: true,
            eval_pool_checks_total: 8192,
            leaked_arenas: 0,
            num_seeds: 3,
            g0_dev_ge_8_of_32_seeds: 2,
            fixed_probe_nonzero_and_rising_seeds: 2,
            producer_lineage_wins_with_ge4_and_zero_ret_losses_seeds: 2,
            gpu_wall_secs: 1_250.0,
            gpu_wall_cap_secs: 1_650.0,
        };
        let (v_ok, _) = evaluate_c7_futility_gate(&passing);
        assert_eq!(v_ok, "PASS_PROCEED_TO_EXTERNAL_LOCKBOX");

        // Failing ANY single clause MUST close the line!
        let mut fail_c1 = passing.clone();
        fail_c1.eval_pool_checks_total = 0;
        assert_eq!(evaluate_c7_futility_gate(&fail_c1).0, "FAIL_CLOSE_NOBLE_1B5_SLEEP_LINE");

        let mut fail_c2 = passing.clone();
        fail_c2.g0_dev_ge_8_of_32_seeds = 1;
        assert_eq!(evaluate_c7_futility_gate(&fail_c2).0, "FAIL_CLOSE_NOBLE_1B5_SLEEP_LINE");

        let mut fail_c3 = passing.clone();
        fail_c3.fixed_probe_nonzero_and_rising_seeds = 1;
        assert_eq!(evaluate_c7_futility_gate(&fail_c3).0, "FAIL_CLOSE_NOBLE_1B5_SLEEP_LINE");

        let mut fail_c4 = passing.clone();
        fail_c4.producer_lineage_wins_with_ge4_and_zero_ret_losses_seeds = 1;
        assert_eq!(evaluate_c7_futility_gate(&fail_c4).0, "FAIL_CLOSE_NOBLE_1B5_SLEEP_LINE");

        let mut fail_cap = passing;
        fail_cap.gpu_wall_secs = 1_651.0;
        assert_eq!(evaluate_c7_futility_gate(&fail_cap).0, "FAIL_CLOSE_NOBLE_1B5_SLEEP_LINE");
    }

    #[test]
    fn test_c7_flat_filter_allows_closing_bracket_termination() {
        let mut st = NobleConstrainedState::new(4, 24, vec![5], BTreeMap::new());
        // Step through a valid 4-arg flat program: `- dup * rot rot - dup * + 5 +`
        for w in ["-", "dup", "*", "rot", "rot", "-", "dup", "*", "+", "5", "+"] {
            let valid = filter_flat_stepper_bv64_words(st.valid_next_words());
            assert!(
                valid.iter().any(|x| x == w),
                "flat filter must allow `{w}` at step {:?}",
                st.emitted_words
            );
            assert!(!valid.iter().any(|x| x == "[" || x == "dip"));
            st.step_word(w).expect("step flat word");
        }
        // Now stack == [I64], so closing `]` MUST be permitted to terminate cleanly!
        let end_valid = filter_flat_stepper_bv64_words(st.valid_next_words());
        assert!(
            end_valid.iter().any(|x| x == "]"),
            "flat filter MUST allow `]` terminator when stack == [I64], got {end_valid:?}"
        );
        st.step_word("]").expect("terminate cleanly");
        assert!(st.finished);
        assert_eq!(st.to_noble_source(), "def solve [ - dup * rot rot - dup * + 5 + ]");
    }
}

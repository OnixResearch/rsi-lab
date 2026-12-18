#![forbid(unsafe_code)]

//! Sprint 16 Wave C6: Documented Flat Noble Wake-Sleep Lineage (`G0 -> G1 -> G2 -> G3`) at the
//! **24-Family Level** (`>= 2` idiom edits, `3` independent seeds, common-input semantic
//! fingerprints, independent `32`-probe held-out retention suite, equal-budget pure-Rust
//! bottom-up typed enumerative baseline, and external single-use `environment-lab` blind lockbox
//! `envlab-noble-lineage-lockbox-v1`).
//!
//! Pure Rust + CUDA (`python_in_inference_or_training = false`, `noble_repo_writes = 0`,
//! `campaign_alpha_spent = 0.0`, `teacher_calls = 0`, `used_canonical_fallback = false`,
//! `reference_solutions_injected = 0`, strictly default-off `--enable-experiment`).

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::{
    RetentionProbe, assert_no_host_local_paths, build_dev_retention_anchors,
    build_eval_retention_probes,
};
use crate::looped_wsp::SplitMix64;
use crate::noble_lang_bench::{NobleProgram, compile_noble_skill};
use crate::noble_wake_sleep_c1::{
    C1Split, NobleC1Task, NobleConstrainedState, build_c1_noble_prompt, eval_noble_bv64_full,
    extract_solve_body_tokens, verify_candidate_128vec, verify_candidate_public_only,
};
use crate::noble_wake_sleep_c3::LiveNobleStepperAdapter;
use crate::noble_wake_sleep_c4::extract_unconstrained_noble_body;
use crate::noble_wake_sleep_c5::{
    aggregate_word0_calibration, compute_word0_calibration_sample, extract_spec_ints_c5,
    filter_pure_bv64_valid_words, word0_starter_tag,
};
use crate::skill_cache::{assert_writable_skill_cache_dir, parse_llm_integer_answer};
use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_bytes;
use rsi_governance::godel_corpus::{
    CanonicalRecipeCodec, StackEffectSignature, SwarmHashMemoTable, TermHash,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::egglog_skills::{capture_birth_drift_probe_logits, retention_chat_prompt};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::LlmTaskSolver;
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

pub const WAVE_C6_FORMAT: &str = "rwkv-clm-noble-flat-lineage-c6/1";
pub const DEFAULT_C6_RUN_ROOT: &str = "runs/wave-c6/20261130-noble-flat-lineage";
pub const DEFAULT_C6_EVIDENCE_OUT: &str = "data/evidence/wave_c6_noble_flat_lineage.json";
pub const DEFAULT_C6_SEEDS: [u64; 3] = [20_261_130_601, 20_261_130_602, 20_261_130_603];
pub const CANONICAL_COMMON_INPUT_SEED_C6: u64 = 0xC6CA_4012_8000_0001;
pub const DEFAULT_C6_NOBLE_COMMIT: &str = "d44de366";
pub const DEFAULT_C6_LOCKBOX_ID: &str = "envlab-noble-lineage-lockbox-v1";
pub const DEFAULT_C6_LORA_RANK: usize = 16;
pub const DEFAULT_C6_LAYER_START: usize = 16;
pub const DEFAULT_C6_GEN0_STEPS: usize = 80;
pub const DEFAULT_C6_STAGE_STEPS: usize = 24;
pub const DEFAULT_C6_WAKE_BATCH_SIZE: usize = 128;
pub const DEFAULT_C6_WAKE_PASSES: usize = 8;
pub const DEFAULT_C6_PROBE_WAKE_PASSES: usize = 4;
pub const DEFAULT_C6_MAX_NEW_TOKENS: usize = 64;
pub const DEFAULT_C6_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_C6_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_C6_WAKE_EARLY_WORD_STEPS: usize = 4;
pub const DEFAULT_C6_WAKE_EARLY_TOP_K: usize = 32;
pub const DEFAULT_C6_WAKE_LATE_TOP_K: usize = 8;
pub const DEFAULT_C6_WAKE_TOP_P: f64 = 0.96;
pub const DEFAULT_C6_WAKE_TEMP_LADDER: [f64; 4] = [0.80, 1.00, 1.25, 1.50];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleFlatLineageC6Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub envlab_bin: Option<PathBuf>,
    pub population_dir: Option<PathBuf>,
    pub sealed_dir: Option<PathBuf>,
    pub lockbox_ledger: Option<PathBuf>,
    pub noble_stepper_bin: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seeds: Vec<u64>,
    pub layer_start: usize,
    pub lora_rank: usize,
    pub gen0_steps: usize,
    pub stage_steps: usize,
    pub wake_batch_size: usize,
    pub wake_passes: usize,
    pub probe_wake_passes: usize,
    pub max_new_tokens: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
    pub envlab_seal_commit: String,
}

impl Default for NobleFlatLineageC6Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_C6_RUN_ROOT),
            results_out: Some(PathBuf::from(DEFAULT_C6_EVIDENCE_OUT)),
            rwkv7_dir: None,
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            noble_stepper_bin: None,
            max_rwkv7_layers: None,
            require_cuda: true,
            seeds: DEFAULT_C6_SEEDS.to_vec(),
            layer_start: DEFAULT_C6_LAYER_START,
            lora_rank: DEFAULT_C6_LORA_RANK,
            gen0_steps: DEFAULT_C6_GEN0_STEPS,
            stage_steps: DEFAULT_C6_STAGE_STEPS,
            wake_batch_size: DEFAULT_C6_WAKE_BATCH_SIZE,
            wake_passes: DEFAULT_C6_WAKE_PASSES,
            probe_wake_passes: DEFAULT_C6_PROBE_WAKE_PASSES,
            max_new_tokens: DEFAULT_C6_MAX_NEW_TOKENS,
            gpu_wall_cap_secs: DEFAULT_C6_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_C6_NOBLE_COMMIT.into(),
            rsilab_commit: "unpinned".into(),
            envlab_seal_commit: "unpinned".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_C6_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "ground_truth_peeking": false,
        "used_canonical_fallback": false,
        "reference_solutions_injected": 0,
        "in_process_lockbox_reference_answers": 0,
        "gpu_wall_secs": 0.0,
        "noble_commit": DEFAULT_C6_NOBLE_COMMIT,
        "message": "noble-flat-lineage-c6 is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_writable_c6_path(path: &Path, label: &str) -> Result<()> {
    let norm = path.to_string_lossy().replace('\\', "/");
    let is_c6_evidence =
        norm.starts_with("data/evidence/wave_c6_") || norm.contains("/data/evidence/wave_c6_");
    if !is_c6_evidence {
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
    ] {
        if lower.contains(forbidden) {
            bail!("Wave C6 write firewall refused `{label}` at `{norm}` (matched `{forbidden}`)");
        }
    }
    Ok(())
}

pub fn assert_no_c6_host_leaks(report: &Value) -> Result<()> {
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
            bail!("Wave C6 leak firewall blocked forbidden fragment `{pat}` in output report");
        }
    }
    Ok(())
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(sha256_bytes(&bytes))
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

/// ONE shared canonical 128x4 input matrix (identical seed & rows to `environment-lab`!)
/// so semantically equivalent functions ALWAYS produce identical `semantic_128vec_checksum`s
/// regardless of syntactic AST form.
pub fn canonical_common_128_inputs_c6() -> Vec<[i64; 4]> {
    let mut rng = Rng64::new(CANONICAL_COMMON_INPUT_SEED_C6);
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

/// Evaluate any flat Noble program on the shared canonical 128-vector input matrix and return
/// `(semantic_128vec_sha256, semantic_128vec_u64)`.
pub fn compute_common_input_semantic_hash(
    noble_src: &str,
    param_names: &[String],
) -> Result<(String, u64)> {
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let compiled = compile_noble_skill(noble_src, param_names, "sem_probe", &empty_lib)
        .map_err(|e| anyhow::anyhow!("compile_noble_skill failed: {e}"))?;
    let common = canonical_common_128_inputs_c6();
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
// 4-Slot Compositional Family Grammar (Bootstrap + Forge-1/2/3 + FixedWakeProbe)
// ZERO Lockbox reference answers live in this module!
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairIdiom {
    SqDiff = 0,
    SqSum = 1,
    Prod = 2,
    SumSq = 3,
    DiffSq = 4,
    SumMulX = 5,
}

impl PairIdiom {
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

    pub fn noble_tokens(self) -> &'static [&'static str] {
        match self {
            Self::SqDiff => &["-", "dup", "*"],
            Self::SqSum => &["+", "dup", "*"],
            Self::Prod => &["*"],
            Self::SumSq => &["dup", "*", "[", "dup", "*", "]", "dip", "+"],
            Self::DiffSq => &["dup", "*", "[", "dup", "*", "]", "dip", "-"],
            Self::SumMulX => &["over", "+", "*"],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OuterOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
}

impl OuterOp {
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailOp {
    AddK = 0,
    SubK = 1,
    DblAddK = 2,
}

impl TailOp {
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

pub fn idiom_edit_distance_c6(a: &[&str; 4], b: &[&str; 4]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
}

pub fn token_levenshtein_c6(a: &[&str], b: &[&str]) -> usize {
    let n = a.len();
    let m = b.len();
    let mut dp: Vec<usize> = (0..=m).collect();
    for i in 1..=n {
        let mut prev = dp[0];
        dp[0] = i;
        for j in 1..=m {
            let cur = dp[j];
            let cost = usize::from(a[i - 1] != b[j - 1]);
            dp[j] = (dp[j] + 1).min(dp[j - 1] + 1).min(prev + cost);
            prev = cur;
        }
    }
    dp[m]
}

#[derive(Debug, Clone)]
pub struct C6Task {
    pub inner: NobleC1Task,
    pub family_index: usize,
    pub variant_index: usize,
    pub idiom_tuple: [String; 4],
    pub norm_tokens: Vec<String>,
    pub semantic_128vec_sha256: String,
}

/// Strictly blind external Lockbox task loaded ONLY from `environment-lab`'s stripped
/// `public_tasks.json` (`expected: {}`). Notice: ZERO reference Noble code, ZERO DSL,
/// ZERO hidden vectors, and ZERO hidden expected outputs exist in this struct!
#[derive(Debug, Clone)]
pub struct BlindLockboxTask {
    pub task_id: String,
    pub family_slot_id: String,
    pub family_index: usize,
    pub variant_index: usize,
    pub cohort_index: usize,
    pub episode_index: usize,
    pub param_names: Vec<String>,
    pub spec_text: String,
    pub public_checks: Vec<(Vec<i64>, i64)>,
}

impl BlindLockboxTask {
    pub fn to_prompt(&self) -> String {
        let params_str = self.param_names.join(" ");
        let mut checks_str = String::new();
        for (args, out) in &self.public_checks {
            let a_str: Vec<String> = args.iter().map(|v| v.to_string()).collect();
            checks_str.push_str(&format!("- solve({}) = {out}\n", a_str.join(", ")));
        }
        format!(
            "User: Write a Noble Core-Bootstrap function `def solve [ ... ]` for the following 64-bit integer specification.\n\
Parameters on stack (bottom to top): {params_str}\n\
Specification: {}\n\
Public checks:\n\
{checks_str}\
Available library words: none\n\
Output ONLY `def solve [ ... ]`.\n\n\
Assistant: <think></think>\n\
def solve [",
            self.spec_text
        )
    }

    pub fn verify_public_checks_only(&self, candidate_src: &str) -> bool {
        let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
        let Ok(compiled) =
            compile_noble_skill(candidate_src, &self.param_names, &self.task_id, &empty_lib)
        else {
            return false;
        };
        for (args, want) in &self.public_checks {
            match eval_noble_bv64_full(&compiled, args, &empty_lib) {
                Ok(got) if got == *want => {}
                _ => return false,
            }
        }
        true
    }
}

pub fn load_stripped_blind_lockbox_tasks(public_doc: &Value) -> Result<Vec<BlindLockboxTask>> {
    let tasks = public_doc["tasks"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("public_tasks.json missing `tasks` array"))?;
    if tasks.len() != 48 {
        bail!("expected 48 blind lockbox tasks (24 families x 2), got {}", tasks.len());
    }
    let mut out = Vec::with_capacity(tasks.len());
    for (idx, t) in tasks.iter().enumerate() {
        let exp = t["expected"]
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("lockbox task {idx} missing empty `expected` object"))?;
        if !exp.is_empty() {
            bail!("zero-leak violation: lockbox task {idx} has non-empty `expected`!");
        }
        let task_id = t["task_id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("task {idx} missing task_id"))?
            .to_string();
        let family_slot_id = t["family_slot_id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("task {idx} missing family_slot_id"))?
            .to_string();
        let family_index = t["family_index"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("task {idx} missing family_index"))?
            as usize;
        let variant_index = t["variant_index"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("task {idx} missing variant_index"))?
            as usize;
        let cohort_index = t["cohort_index"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("task {idx} missing cohort_index"))?
            as usize;
        let episode_index = t["episode_index"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("task {idx} missing episode_index"))?
            as usize;
        let param_names: Vec<String> = t["param_names"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("task {idx} missing param_names"))?
            .iter()
            .map(|v| v.as_str().unwrap_or("a").to_string())
            .collect();
        let spec_text = t["spec_text"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("task {idx} missing spec_text"))?
            .to_string();
        let mut public_checks = Vec::new();
        let pc_arr = t["public_checks"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("task {idx} missing public_checks"))?;
        for pc in pc_arr {
            let args: Vec<i64> = pc["args"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("public check missing args"))?
                .iter()
                .map(|v| v.as_i64().unwrap_or(0))
                .collect();
            let y = pc["output"]
                .as_i64()
                .ok_or_else(|| anyhow::anyhow!("public check missing output"))?;
            public_checks.push((args, y));
        }
        out.push(BlindLockboxTask {
            task_id,
            family_slot_id,
            family_index,
            variant_index,
            cohort_index,
            episode_index,
            param_names,
            spec_text,
            public_checks,
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn build_verified_c6_task(
    task_id: String,
    split: C1Split,
    family: String,
    family_index: usize,
    variant_index: usize,
    idiom_tuple: [&str; 4],
    norm_tokens: &[&str],
    param_names: Vec<String>,
    spec_text: String,
    reference_noble_flat: String,
    eval_ref_fn: impl Fn(&[i64]) -> i64,
    check_seed: u64,
) -> Result<C6Task> {
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let compiled = compile_noble_skill(&reference_noble_flat, &param_names, &task_id, &empty_lib)
        .map_err(|e| {
            anyhow::anyhow!("Noble typecheck failed on {task_id} (`{reference_noble_flat}`): {e}")
        })?;
    let common_inputs = canonical_common_128_inputs_c6();
    let k = param_names.len();
    let mut vectors = Vec::with_capacity(128);
    let mut expected = Vec::with_capacity(128);
    for (vi, row) in common_inputs.iter().enumerate() {
        let args = row[..k].to_vec();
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

    // 4 diverse deterministic public checks
    let mut rng = Rng64::new(check_seed ^ 0x5055_4243_C600);
    let mut public_checks = Vec::with_capacity(4);
    for p_i in 0..4 {
        let (lo, hi) = match p_i {
            0 => (1, 7),
            1 => (-6, 6),
            2 => (-9, 9),
            _ => (-13, 13),
        };
        let args: Vec<i64> = (0..k).map(|_| rng.range_i64(lo, hi)).collect();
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
    Ok(C6Task {
        inner,
        family_index,
        variant_index,
        idiom_tuple: [
            idiom_tuple[0].into(),
            idiom_tuple[1].into(),
            idiom_tuple[2].into(),
            idiom_tuple[3].into(),
        ],
        norm_tokens: norm_tokens.iter().map(|s| (*s).to_string()).collect(),
        semantic_128vec_sha256,
    })
}

fn synth_4arg_compositional(
    left: PairIdiom,
    op: OuterOp,
    right: PairIdiom,
    tail: TailOp,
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
    norm.extend_from_slice(right.noble_tokens());
    norm.push("[");
    norm.extend_from_slice(left.noble_tokens());
    norm.push("]");
    norm.push("dip");
    norm.push(op.sym());
    norm.extend_from_slice(tail.norm_tokens());

    let l_s = left.spec_str("a", "b");
    let r_s = right.spec_str("c", "d");
    let o_s = op.sym();
    let spec = match tail {
        TailOp::AddK => format!("Compute {l_s} {o_s} {r_s} + {k}."),
        TailOp::SubK => format!("Compute {l_s} {o_s} {r_s} - {k}."),
        TailOp::DblAddK => format!("Compute 2 * ({l_s} {o_s} {r_s}) + {k}."),
    };

    let mut toks: Vec<String> = Vec::new();
    toks.extend(right.noble_tokens().iter().map(|s| (*s).to_string()));
    toks.push("[".into());
    toks.extend(left.noble_tokens().iter().map(|s| (*s).to_string()));
    toks.push("]".into());
    toks.push("dip".into());
    toks.push(op.sym().into());
    match tail {
        TailOp::AddK => {
            toks.push(k.to_string());
            toks.push("+".into());
        }
        TailOp::SubK => {
            toks.push(k.to_string());
            toks.push("-".into());
        }
        TailOp::DblAddK => {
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

#[allow(clippy::type_complexity)]
fn synth_c6_bootstrap_family(
    fam_idx: usize,
    k1: i64,
    k2: i64,
) -> (
    String,
    [&'static str; 4],
    Vec<&'static str>,
    Vec<String>,
    String,
    String,
    Box<dyn Fn(&[i64]) -> i64>,
) {
    let p2: Vec<String> = vec!["a".into(), "b".into()];
    let p3: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let p4: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    match fam_idx % 16 {
        0 => (
            "c6_boot_00_lin_sum_plus_sqc".into(),
            ["boot_lin_sum", "add", "boot_sq_c", "add_k"],
            vec!["dup", "*", "[", "+", "<K>", "*", "]", "dip", "+", "<K>", "+"],
            p3,
            format!("Compute (a + b) * {k1} + c^2 + {k2}."),
            format!("def solve [ dup * [ + {k1} * ] dip + {k2} + ]"),
            Box::new(move |a| {
                a[0].wrapping_add(a[1])
                    .wrapping_mul(k1)
                    .wrapping_add(a[2].wrapping_mul(a[2]))
                    .wrapping_add(k2)
            }),
        ),
        1 => (
            "c6_boot_01_lin_diff_minus_sqc".into(),
            ["boot_lin_diff", "sub", "boot_sq_c", "sub_k"],
            vec!["dup", "*", "[", "-", "<K>", "*", "]", "dip", "-", "<K>", "-"],
            p3,
            format!("Compute (a - b) * {k1} - c^2 - {k2}."),
            format!("def solve [ dup * [ - {k1} * ] dip - {k2} - ]"),
            Box::new(move |a| {
                a[0].wrapping_sub(a[1])
                    .wrapping_mul(k1)
                    .wrapping_sub(a[2].wrapping_mul(a[2]))
                    .wrapping_sub(k2)
            }),
        ),
        2 => (
            "c6_boot_02_lin_sum_mul_sqc_dbl".into(),
            ["boot_lin_sum", "mul", "boot_sq_c", "dbl_add_k"],
            vec!["dup", "*", "[", "+", "<K>", "*", "]", "dip", "*", "dup", "+", "<K>", "+"],
            p3,
            format!("Compute 2 * ((a + b) * {k1} * c^2) + {k2}."),
            format!("def solve [ dup * [ + {k1} * ] dip * dup + {k2} + ]"),
            Box::new(move |a| {
                let z = a[0]
                    .wrapping_add(a[1])
                    .wrapping_mul(k1)
                    .wrapping_mul(a[2].wrapping_mul(a[2]));
                z.wrapping_add(z).wrapping_add(k2)
            }),
        ),
        3 => (
            "c6_boot_03_sumsq_2arg_scale_add".into(),
            ["sum_sq", "boot_2arg", "boot_none", "boot_scale_add"],
            vec!["dup", "*", "[", "dup", "*", "]", "dip", "+", "<K>", "*", "<K>", "+"],
            p2,
            format!("Compute (a^2 + b^2) * {k1} + {k2}."),
            format!("def solve [ dup * [ dup * ] dip + {k1} * {k2} + ]"),
            Box::new(move |a| {
                a[0].wrapping_mul(a[0])
                    .wrapping_add(a[1].wrapping_mul(a[1]))
                    .wrapping_mul(k1)
                    .wrapping_add(k2)
            }),
        ),
        4 => (
            "c6_boot_04_diffsq_2arg_scale_sub".into(),
            ["diff_sq", "boot_2arg", "boot_none", "boot_scale_sub"],
            vec!["dup", "*", "[", "dup", "*", "]", "dip", "-", "<K>", "*", "<K>", "-"],
            p2,
            format!("Compute (a^2 - b^2) * {k1} - {k2}."),
            format!("def solve [ dup * [ dup * ] dip - {k1} * {k2} - ]"),
            Box::new(move |a| {
                a[0].wrapping_mul(a[0])
                    .wrapping_sub(a[1].wrapping_mul(a[1]))
                    .wrapping_mul(k1)
                    .wrapping_sub(k2)
            }),
        ),
        5 => (
            "c6_boot_05_sqdiff_plus_linc".into(),
            ["sq_diff", "add", "boot_lin_c", "add_k"],
            vec!["<K>", "*", "[", "-", "dup", "*", "]", "dip", "+", "<K>", "+"],
            p3,
            format!("Compute (a - b)^2 + {k1} * c + {k2}."),
            format!("def solve [ {k1} * [ - dup * ] dip + {k2} + ]"),
            Box::new(move |a| {
                let d = a[0].wrapping_sub(a[1]);
                d.wrapping_mul(d)
                    .wrapping_add(k1.wrapping_mul(a[2]))
                    .wrapping_add(k2)
            }),
        ),
        6 => (
            "c6_boot_06_sqsum_minus_linc".into(),
            ["sq_sum", "sub", "boot_lin_c", "sub_k"],
            vec!["<K>", "*", "[", "+", "dup", "*", "]", "dip", "-", "<K>", "-"],
            p3,
            format!("Compute (a + b)^2 - {k1} * c - {k2}."),
            format!("def solve [ {k1} * [ + dup * ] dip - {k2} - ]"),
            Box::new(move |a| {
                let s = a[0].wrapping_add(a[1]);
                s.wrapping_mul(s)
                    .wrapping_sub(k1.wrapping_mul(a[2]))
                    .wrapping_sub(k2)
            }),
        ),
        7 => (
            "c6_boot_07_prod_mul_linc_dbl".into(),
            ["prod", "mul", "boot_lin_c", "dbl_add_k"],
            vec!["<K>", "*", "[", "*", "]", "dip", "*", "dup", "+", "<K>", "+"],
            p3,
            format!("Compute 2 * ((a * b) * ({k1} * c)) + {k2}."),
            format!("def solve [ {k1} * [ * ] dip * dup + {k2} + ]"),
            Box::new(move |a| {
                let z = a[0].wrapping_mul(a[1]).wrapping_mul(k1.wrapping_mul(a[2]));
                z.wrapping_add(z).wrapping_add(k2)
            }),
        ),
        8 => (
            "c6_boot_08_sumsq_plus_linc".into(),
            ["sum_sq", "add", "boot_lin_c", "add_k"],
            vec!["<K>", "*", "[", "dup", "*", "[", "dup", "*", "]", "dip", "+", "]", "dip", "+", "<K>", "+"],
            p3,
            format!("Compute (a^2 + b^2) + {k1} * c + {k2}."),
            format!("def solve [ {k1} * [ dup * [ dup * ] dip + ] dip + {k2} + ]"),
            Box::new(move |a| {
                a[0].wrapping_mul(a[0])
                    .wrapping_add(a[1].wrapping_mul(a[1]))
                    .wrapping_add(k1.wrapping_mul(a[2]))
                    .wrapping_add(k2)
            }),
        ),
        9 => (
            "c6_boot_09_diffsq_minus_linc".into(),
            ["diff_sq", "sub", "boot_lin_c", "sub_k"],
            vec!["<K>", "*", "[", "dup", "*", "[", "dup", "*", "]", "dip", "-", "]", "dip", "-", "<K>", "-"],
            p3,
            format!("Compute (a^2 - b^2) - {k1} * c - {k2}."),
            format!("def solve [ {k1} * [ dup * [ dup * ] dip - ] dip - {k2} - ]"),
            Box::new(move |a| {
                a[0].wrapping_mul(a[0])
                    .wrapping_sub(a[1].wrapping_mul(a[1]))
                    .wrapping_sub(k1.wrapping_mul(a[2]))
                    .wrapping_sub(k2)
            }),
        ),
        10 => (
            "c6_boot_10_summulx_plus_linc".into(),
            ["sum_mul_x", "add", "boot_lin_c", "add_k"],
            vec!["<K>", "*", "[", "over", "+", "*", "]", "dip", "+", "<K>", "+"],
            p3,
            format!("Compute a * (a + b) + {k1} * c + {k2}."),
            format!("def solve [ {k1} * [ over + * ] dip + {k2} + ]"),
            Box::new(move |a| {
                a[0].wrapping_mul(a[0].wrapping_add(a[1]))
                    .wrapping_add(k1.wrapping_mul(a[2]))
                    .wrapping_add(k2)
            }),
        ),
        11 => (
            "c6_boot_11_lin_sum_plus_sqdiff_cd".into(),
            ["boot_lin_sum", "add", "sq_diff", "add_k"],
            vec!["-", "dup", "*", "[", "+", "<K>", "*", "]", "dip", "+", "<K>", "+"],
            p4,
            format!("Compute (a + b) * {k1} + (c - d)^2 + {k2}."),
            format!("def solve [ - dup * [ + {k1} * ] dip + {k2} + ]"),
            Box::new(move |a| {
                let d = a[2].wrapping_sub(a[3]);
                a[0].wrapping_add(a[1])
                    .wrapping_mul(k1)
                    .wrapping_add(d.wrapping_mul(d))
                    .wrapping_add(k2)
            }),
        ),
        12 => (
            "c6_boot_12_lin_diff_minus_sqsum_cd".into(),
            ["boot_lin_diff", "sub", "sq_sum", "sub_k"],
            vec!["+", "dup", "*", "[", "-", "<K>", "*", "]", "dip", "-", "<K>", "-"],
            p4,
            format!("Compute (a - b) * {k1} - (c + d)^2 - {k2}."),
            format!("def solve [ + dup * [ - {k1} * ] dip - {k2} - ]"),
            Box::new(move |a| {
                let s = a[2].wrapping_add(a[3]);
                a[0].wrapping_sub(a[1])
                    .wrapping_mul(k1)
                    .wrapping_sub(s.wrapping_mul(s))
                    .wrapping_sub(k2)
            }),
        ),
        13 => (
            "c6_boot_13_lin_sum_plus_prod_cd".into(),
            ["boot_lin_sum", "add", "prod", "add_k"],
            vec!["*", "[", "+", "<K>", "*", "]", "dip", "+", "<K>", "+"],
            p4,
            format!("Compute (a + b) * {k1} + (c * d) + {k2}."),
            format!("def solve [ * [ + {k1} * ] dip + {k2} + ]"),
            Box::new(move |a| {
                a[0].wrapping_add(a[1])
                    .wrapping_mul(k1)
                    .wrapping_add(a[2].wrapping_mul(a[3]))
                    .wrapping_add(k2)
            }),
        ),
        14 => (
            "c6_boot_14_lin_diff_minus_summulx_cd_dbl".into(),
            ["boot_lin_diff", "sub", "sum_mul_x", "dbl_add_k"],
            vec!["over", "+", "*", "[", "-", "<K>", "*", "]", "dip", "-", "dup", "+", "<K>", "+"],
            p4,
            format!("Compute 2 * ((a - b) * {k1} - c * (c + d)) + {k2}."),
            format!("def solve [ over + * [ - {k1} * ] dip - dup + {k2} + ]"),
            Box::new(move |a| {
                let z = a[0]
                    .wrapping_sub(a[1])
                    .wrapping_mul(k1)
                    .wrapping_sub(a[2].wrapping_mul(a[2].wrapping_add(a[3])));
                z.wrapping_add(z).wrapping_add(k2)
            }),
        ),
        _ => (
            "c6_boot_15_lin_sum_plus_sumsq_cd".into(),
            ["boot_lin_sum", "add", "sum_sq", "add_k"],
            vec!["dup", "*", "[", "dup", "*", "]", "dip", "+", "[", "+", "<K>", "*", "]", "dip", "+", "<K>", "+"],
            p4,
            format!("Compute (a + b) * {k1} + (c^2 + d^2) + {k2}."),
            format!("def solve [ dup * [ dup * ] dip + [ + {k1} * ] dip + {k2} + ]"),
            Box::new(move |a| {
                a[0].wrapping_add(a[1])
                    .wrapping_mul(k1)
                    .wrapping_add(a[2].wrapping_mul(a[2]).wrapping_add(a[3].wrapping_mul(a[3])))
                    .wrapping_add(k2)
            }),
        ),
    }
}

#[derive(Debug, Clone)]
pub struct C6CorpusBundle {
    pub bootstrap: Vec<C6Task>,
    pub dev_eval: Vec<C6Task>,
    pub forge_1: Vec<C6Task>,
    pub forge_2: Vec<C6Task>,
    pub forge_3: Vec<C6Task>,
    pub fixed_wake_probe: Vec<C6Task>,
    pub hygiene_report: Value,
}

pub fn build_c6_corpus(seed: u64) -> Result<C6CorpusBundle> {
    use OuterOp::*;
    use PairIdiom::*;
    use TailOp::*;

    let mut rng = Rng64::new(seed ^ 0xC600_1234_5678);
    let mut used_ids: BTreeSet<String> = BTreeSet::new();
    let mut used_prompts: BTreeSet<String> = BTreeSet::new();
    let mut used_asts: BTreeSet<String> = BTreeSet::new();
    let mut used_sem_shas: BTreeSet<String> = BTreeSet::new();

    let mut register = |task: &C6Task| -> bool {
        if used_ids.contains(&task.inner.task_id)
            || used_prompts.contains(&task.inner.prompt_sha256)
            || used_asts.contains(&task.inner.normalized_ast_sha256)
            || used_sem_shas.contains(&task.semantic_128vec_sha256)
        {
            return false;
        }
        used_ids.insert(task.inner.task_id.clone());
        used_prompts.insert(task.inner.prompt_sha256.clone());
        used_asts.insert(task.inner.normalized_ast_sha256.clone());
        used_sem_shas.insert(task.semantic_128vec_sha256.clone());
        true
    };

    let boot_k1: [i64; 8] = [2, 3, 4, 5, 6, 7, 8, 9];
    let boot_k2: [i64; 8] = [1, 2, 3, 4, 5, 7, 9, 11];
    let dev_k1: [i64; 4] = [10, 11, 12, 13];
    let dev_k2: [i64; 4] = [6, 8, 10, 12];

    // 1. Bootstrap (16 balanced families x 16 = 256 tasks)
    let mut bootstrap = Vec::with_capacity(256);
    let mut att = 0u64;
    while bootstrap.len() < 256 {
        att += 1;
        let idx = bootstrap.len();
        let fam = idx % 16;
        let k1 = boot_k1[(rng.next_u64() as usize) % boot_k1.len()] + ((att / 256) as i64);
        let k2 = boot_k2[(rng.next_u64() as usize) % boot_k2.len()] + ((att / 128) as i64);
        let (fname, tup, norm, params, spec, noble, eval_fn) = synth_c6_bootstrap_family(fam, k1, k2);
        let tid = format!("c6_boot_{idx:03}_{fname}");
        let t = build_verified_c6_task(
            tid,
            C1Split::Bootstrap,
            fname,
            fam,
            idx / 16,
            tup,
            &norm,
            params,
            spec,
            noble,
            |a| eval_fn(a),
            seed ^ att.wrapping_mul(0x9E37_79B9),
        )?;
        if register(&t) {
            bootstrap.push(t);
        }
    }

    // 2. DevEval (16 Bootstrap families x 2 = 32 tasks, unseen constants)
    let mut dev_eval = Vec::with_capacity(32);
    let mut dev_att = 0u64;
    while dev_eval.len() < 32 {
        dev_att += 1;
        let idx = dev_eval.len();
        let fam = idx % 16;
        let k1 = dev_k1[(idx / 16 + dev_att as usize) % dev_k1.len()];
        let k2 = dev_k2[(idx + dev_att as usize) % dev_k2.len()];
        let (fname, tup, norm, params, spec, noble, eval_fn) = synth_c6_bootstrap_family(fam, k1, k2);
        let tid = format!("c6_dev_{idx:02}_{fname}");
        let t = build_verified_c6_task(
            tid,
            C1Split::DevEval,
            fname,
            fam,
            idx / 16,
            tup,
            &norm,
            params,
            spec,
            noble,
            |a| eval_fn(a),
            seed ^ 0xD3E0 ^ dev_att.wrapping_mul(0x517C_C1B7),
        )?;
        if register(&t) {
            dev_eval.push(t);
        }
    }

    let p3: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let p4: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];

    // 3. Forge-1 (12 families x 2 variants = 24 tasks: 9 of block 0000 + 3 of 3-arg L1 + sq_c + add_k)
    let mut forge_1 = Vec::with_capacity(24);
    let f1_k: [[i64; 2]; 12] = [
        [2, 5], [3, 6], [4, 7], [5, 8], [6, 9], [7, 10],
        [8, 11], [9, 12], [10, 13], [3, 8], [4, 9], [5, 10],
    ];
    let mut f1_idx = 0usize;
    for l in [SqDiff, SqSum, Prod] {
        for r in [SqDiff, SqSum, Prod] {
            for v in 0..2 {
                let k = f1_k[f1_idx][v];
                let (fname, tup, norm, spec, noble, eval_fn) =
                    synth_4arg_compositional(l, Add, r, AddK, k);
                let tid = format!("c6_f1_f{f1_idx:02}_v{v}_{fname}");
                let t = build_verified_c6_task(
                    tid,
                    C1Split::ForgeA,
                    format!("c6_f1_{fname}"),
                    f1_idx,
                    v,
                    tup,
                    &norm,
                    p4.clone(),
                    spec,
                    noble,
                    |a| eval_fn(a),
                    seed ^ 0xF100 ^ ((f1_idx * 2 + v) as u64).wrapping_mul(0x9E37_79B9),
                )?;
                if !register(&t) {
                    bail!("duplicate task in Forge-1: {}", t.inner.task_id);
                }
                forge_1.push(t);
            }
            f1_idx += 1;
        }
    }
    for l in [SumSq, DiffSq, SumMulX] {
        for v in 0..2 {
            let k = f1_k[f1_idx][v];
            let fname = format!("c6_f1_{}_add_sqc_addk", l.name());
            let tup = [l.name(), "add", "forge1_sq_c", "add_k"];
            let mut norm = vec!["dup", "*", "["];
            norm.extend_from_slice(l.noble_tokens());
            norm.extend_from_slice(&["]", "dip", "+", "<K>", "+"]);
            let spec = format!("Compute {} + c^2 + {k}.", l.spec_str("a", "b"));
            let noble = format!("def solve [ dup * [ {} ] dip + {k} + ]", l.noble_tokens().join(" "));
            let tid = format!("c6_f1_f{f1_idx:02}_v{v}_{fname}");
            let t = build_verified_c6_task(
                tid,
                C1Split::ForgeA,
                fname,
                f1_idx,
                v,
                tup,
                &norm,
                p3.clone(),
                spec,
                noble,
                move |a| l.eval(a[0], a[1]).wrapping_add(a[2].wrapping_mul(a[2])).wrapping_add(k),
                seed ^ 0xF130 ^ ((f1_idx * 2 + v) as u64).wrapping_mul(0x9E37_79B9),
            )?;
            if !register(&t) {
                bail!("duplicate 3-arg task in Forge-1: {}", t.inner.task_id);
            }
            forge_1.push(t);
        }
        f1_idx += 1;
    }

    // 4. Forge-2 (12 families x 2 variants = 24 tasks: 6 from 1100 + 6 from 0011)
    let f2_specs: [(PairIdiom, OuterOp, PairIdiom, TailOp); 12] = [
        (SumSq, Add, SumSq, AddK),
        (SumSq, Add, SumMulX, AddK),
        (DiffSq, Add, SumSq, AddK),
        (DiffSq, Add, DiffSq, AddK),
        (SumMulX, Add, DiffSq, AddK),
        (SumMulX, Add, SumMulX, AddK),
        (SqDiff, Sub, SqDiff, SubK),
        (SqDiff, Sub, SqSum, DblAddK),
        (SqSum, Sub, Prod, SubK),
        (SqSum, Mul, SqDiff, DblAddK),
        (Prod, Mul, SqSum, SubK),
        (Prod, Sub, Prod, DblAddK),
    ];
    let mut forge_2 = Vec::with_capacity(24);
    for (fi, &(l, o, r, tail)) in f2_specs.iter().enumerate() {
        for v in 0..2 {
            let k = 11 + (fi as i64) + (v as i64) * 5;
            let (fname, tup, norm, spec, noble, eval_fn) =
                synth_4arg_compositional(l, o, r, tail, k);
            let tid = format!("c6_f2_f{fi:02}_v{v}_{fname}");
            let t = build_verified_c6_task(
                tid,
                C1Split::ForgeB,
                format!("c6_f2_{fname}"),
                fi,
                v,
                tup,
                &norm,
                p4.clone(),
                spec,
                noble,
                |a| eval_fn(a),
                seed ^ 0xF200 ^ ((fi * 2 + v) as u64).wrapping_mul(0xBF58_476D),
            )?;
            if !register(&t) {
                bail!("duplicate task in Forge-2: {}", t.inner.task_id);
            }
            forge_2.push(t);
        }
    }

    // 5. Forge-3 (12 families x 2 variants = 24 tasks: 9 from 1111 + 3 remaining from 1100)
    let f3_specs: [(PairIdiom, OuterOp, PairIdiom, TailOp); 12] = [
        (SumSq, Sub, SumSq, SubK),
        (SumSq, Sub, DiffSq, DblAddK),
        (SumSq, Mul, SumMulX, SubK),
        (DiffSq, Sub, SumSq, DblAddK),
        (DiffSq, Mul, DiffSq, SubK),
        (DiffSq, Sub, SumMulX, DblAddK),
        (SumMulX, Mul, SumSq, SubK),
        (SumMulX, Sub, DiffSq, SubK),
        (SumMulX, Mul, SumMulX, DblAddK),
        (SumSq, Add, DiffSq, AddK),
        (DiffSq, Add, SumMulX, AddK),
        (SumMulX, Add, SumSq, AddK),
    ];
    let mut forge_3 = Vec::with_capacity(24);
    for (fi, &(l, o, r, tail)) in f3_specs.iter().enumerate() {
        for v in 0..2 {
            let k = 12 + (fi as i64) + (v as i64) * 4;
            let (fname, tup, norm, spec, noble, eval_fn) =
                synth_4arg_compositional(l, o, r, tail, k);
            let tid = format!("c6_f3_f{fi:02}_v{v}_{fname}");
            let t = build_verified_c6_task(
                tid,
                C1Split::ForgeB,
                format!("c6_f3_{fname}"),
                fi,
                v,
                tup,
                &norm,
                p4.clone(),
                spec,
                noble,
                |a| eval_fn(a),
                seed ^ 0xF300 ^ ((fi * 2 + v) as u64).wrapping_mul(0x94D0_49BB),
            )?;
            if !register(&t) {
                bail!("duplicate task in Forge-3: {}", t.inner.task_id);
            }
            forge_3.push(t);
        }
    }

    // 6. FixedWakeProbe (16 strictly unseen families from {0101, 0110, 1001, 1010},
    //    disjoint from ALL 24 External Blind Lockbox families and NEVER trained on!)
    let probe_specs: [(PairIdiom, OuterOp, PairIdiom, TailOp); 16] = [
        // 4 from 0101 (disjoint from Lockbox 0101)
        (SqDiff, Add, DiffSq, SubK),
        (SqSum, Add, SumMulX, DblAddK),
        (Prod, Add, SumSq, SubK),
        (SqDiff, Add, SumSq, DblAddK),
        // 4 from 0110 (disjoint from Lockbox 0110)
        (SqDiff, Sub, SumSq, AddK),
        (SqSum, Mul, SumMulX, AddK),
        (Prod, Sub, DiffSq, AddK),
        (SqSum, Sub, SumMulX, AddK),
        // 4 from 1001 (disjoint from Lockbox 1001)
        (SumSq, Add, SqSum, SubK),
        (DiffSq, Add, Prod, DblAddK),
        (SumMulX, Add, SqDiff, SubK),
        (SumSq, Add, SqDiff, DblAddK),
        // 4 from 1010 (disjoint from Lockbox 1010)
        (SumSq, Sub, SqDiff, AddK),
        (DiffSq, Mul, Prod, AddK),
        (SumMulX, Sub, SqSum, AddK),
        (DiffSq, Sub, Prod, AddK),
    ];
    let mut fixed_wake_probe = Vec::with_capacity(16);
    for (fi, &(l, o, r, tail)) in probe_specs.iter().enumerate() {
        let k = 14 + (fi as i64) * 2;
        let (fname, tup, norm, spec, noble, eval_fn) = synth_4arg_compositional(l, o, r, tail, k);
        let tid = format!("c6_probe_f{fi:02}_{fname}");
        let t = build_verified_c6_task(
            tid,
            C1Split::BlindLockbox,
            format!("c6_probe_{fname}"),
            fi,
            0,
            tup,
            &norm,
            p4.clone(),
            spec,
            noble,
            |a| eval_fn(a),
            seed ^ 0xF900 ^ (fi as u64).wrapping_mul(0x2545_F491),
        )?;
        if !register(&t) {
            bail!("duplicate task in FixedWakeProbe: {}", t.inner.task_id);
        }
        fixed_wake_probe.push(t);
    }

    // Verify 0 pairwise overlap across ALL 6 internal splits + word-0 balance in Bootstrap
    let splits: [(&str, &[C6Task]); 6] = [
        ("bootstrap", &bootstrap),
        ("dev_eval", &dev_eval),
        ("forge_1", &forge_1),
        ("forge_2", &forge_2),
        ("forge_3", &forge_3),
        ("fixed_wake_probe", &fixed_wake_probe),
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
            let s_sem_a: BTreeSet<&str> = sa
                .iter()
                .map(|t| t.semantic_128vec_sha256.as_str())
                .collect();
            let s_sem_b: BTreeSet<&str> = sb
                .iter()
                .map(|t| t.semantic_128vec_sha256.as_str())
                .collect();
            let s_tup_a: BTreeSet<&[String; 4]> = sa.iter().map(|t| &t.idiom_tuple).collect();
            let s_tup_b: BTreeSet<&[String; 4]> = sb.iter().map(|t| &t.idiom_tuple).collect();
            let id_ov = s_id_a.intersection(&s_id_b).count();
            let pr_ov = s_pr_a.intersection(&s_pr_b).count();
            let sem_ov = s_sem_a.intersection(&s_sem_b).count();
            let tup_ov = s_tup_a.intersection(&s_tup_b).count();
            if id_ov > 0 || pr_ov > 0 || sem_ov > 0 {
                bail!("C6 overlap {na} vs {nb}: id={id_ov}, prompt={pr_ov}, common_input_sem={sem_ov}");
            }
            if !(na == "bootstrap" && nb == "dev_eval") && tup_ov > 0 {
                bail!("C6 structural tuple leakage {na} vs {nb}: {tup_ov} shared tuples");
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

    // Verify FixedWakeProbe has >= 2 idiom edits AND >= 2 token Levenshtein edits from ALL Bootstrap + Forge-1/2/3!
    let train_all: Vec<&C6Task> = bootstrap
        .iter()
        .chain(forge_1.iter())
        .chain(forge_2.iter())
        .chain(forge_3.iter())
        .collect();
    let mut min_probe_idiom_dist = usize::MAX;
    let mut min_probe_tok_lev = usize::MAX;
    for pt in &fixed_wake_probe {
        let pt_tup = [
            pt.idiom_tuple[0].as_str(),
            pt.idiom_tuple[1].as_str(),
            pt.idiom_tuple[2].as_str(),
            pt.idiom_tuple[3].as_str(),
        ];
        let pt_toks: Vec<&str> = pt.norm_tokens.iter().map(String::as_str).collect();
        for tt in &train_all {
            let tt_tup = [
                tt.idiom_tuple[0].as_str(),
                tt.idiom_tuple[1].as_str(),
                tt.idiom_tuple[2].as_str(),
                tt.idiom_tuple[3].as_str(),
            ];
            let tt_toks: Vec<&str> = tt.norm_tokens.iter().map(String::as_str).collect();
            min_probe_idiom_dist = min_probe_idiom_dist.min(idiom_edit_distance_c6(&pt_tup, &tt_tup));
            min_probe_tok_lev = min_probe_tok_lev.min(token_levenshtein_c6(&pt_toks, &tt_toks));
        }
    }
    if min_probe_idiom_dist < 2 || min_probe_tok_lev < 2 {
        bail!(
            "FixedWakeProbe violated >=2 edit distance vs train/forge: idiom={min_probe_idiom_dist}, lev={min_probe_tok_lev}"
        );
    }

    let mut boot_w0: BTreeMap<String, usize> = BTreeMap::new();
    for t in &bootstrap {
        *boot_w0
            .entry(word0_starter_tag(&t.inner.reference_noble_flat))
            .or_insert(0) += 1;
    }
    for req in ["dup", "-", "+", "*", "over", "<int>"] {
        if boot_w0.get(req).copied().unwrap_or(0) == 0 {
            bail!("C6 Bootstrap missing required word-0 starter `{req}`");
        }
    }

    let hygiene_report = json!({
        "common_input_128x4_seed": CANONICAL_COMMON_INPUT_SEED_C6,
        "common_input_semantic_hash_shared_matrix": true,
        "bootstrap_count": bootstrap.len(),
        "dev_eval_count": dev_eval.len(),
        "forge_1_count": forge_1.len(),
        "forge_2_count": forge_2.len(),
        "forge_3_count": forge_3.len(),
        "fixed_wake_probe_count": fixed_wake_probe.len(),
        "fixed_wake_probe_min_idiom_edit_distance": min_probe_idiom_dist,
        "fixed_wake_probe_min_token_levenshtein": min_probe_tok_lev,
        "bootstrap_word0_prefix_distribution": boot_w0,
        "pairwise_overlap_checks": pairwise,
        "in_process_lockbox_reference_answers": 0,
    });

    Ok(C6CorpusBundle {
        bootstrap,
        dev_eval,
        forge_1,
        forge_2,
        forge_3,
        fixed_wake_probe,
        hygiene_report,
    })
}

// ---------------------------------------------------------------------------
// Independent 32-Probe Held-Out Retention Suite (NEVER inspected during
// training, anchor capture, or merge-scale selection!)
// ---------------------------------------------------------------------------

pub fn build_c6_independent_32_retention_probes() -> Vec<RetentionProbe> {
    let specs: [(&str, &str, i64, &str); 32] = [
        ("ind_ret_00", "What is 14 + 29?", 43, "14 + 29 = 43\nFinal Answer: 43\n"),
        ("ind_ret_01", "What is 83 - 37?", 46, "83 - 37 = 46\nFinal Answer: 46\n"),
        ("ind_ret_02", "What is 13 * 7?", 91, "13 * 7 = 91\nFinal Answer: 91\n"),
        ("ind_ret_03", "What is 144 / 12?", 12, "144 / 12 = 12\nFinal Answer: 12\n"),
        ("ind_ret_04", "Compute (18 + 6) * 3.", 72, "18 + 6 = 24\n24 * 3 = 72\nFinal Answer: 72\n"),
        ("ind_ret_05", "Compute 9 * 8 - 17.", 55, "9 * 8 = 72\n72 - 17 = 55\nFinal Answer: 55\n"),
        ("ind_ret_06", "Compute 64 / 8 + 27.", 35, "64 / 8 = 8\n8 + 27 = 35\nFinal Answer: 35\n"),
        ("ind_ret_07", "Compute 5 * 14 + 19.", 89, "5 * 14 = 70\n70 + 19 = 89\nFinal Answer: 89\n"),
        ("ind_ret_08", "What is 125 - 48 + 13?", 90, "125 - 48 = 77\n77 + 13 = 90\nFinal Answer: 90\n"),
        ("ind_ret_09", "Compute (75 - 15) / 5.", 12, "75 - 15 = 60\n60 / 5 = 12\nFinal Answer: 12\n"),
        ("ind_ret_10", "A cyclist rides 18 km per hour for 4 hours. How many km does she ride?", 72, "18 * 4 = 72\nFinal Answer: 72\n"),
        ("ind_ret_11", "A crate holds 24 bottles. How many bottles are in 6 crates?", 144, "24 * 6 = 144\nFinal Answer: 144\n"),
        ("ind_ret_12", "A baker has 160 rolls and sells 95 rolls. How many rolls remain?", 65, "160 - 95 = 65\nFinal Answer: 65\n"),
        ("ind_ret_13", "Four friends split 116 dollars equally. How many dollars does each friend get?", 29, "116 / 4 = 29\nFinal Answer: 29\n"),
        ("ind_ret_14", "A bus has 42 passengers. At a stop, 14 get off and 9 get on. How many passengers are on the bus now?", 37, "42 - 14 = 28\n28 + 9 = 37\nFinal Answer: 37\n"),
        ("ind_ret_15", "A carpenter buys 7 boards at 12 dollars each and a hammer for 18 dollars. What is the total cost in dollars?", 102, "7 * 12 = 84\n84 + 18 = 102\nFinal Answer: 102\n"),
        ("ind_ret_16", "A printer prints 35 pages per minute. How many pages does it print in 5 minutes?", 175, "35 * 5 = 175\nFinal Answer: 175\n"),
        ("ind_ret_17", "A garden is 16 meters long and 9 meters wide. What is its area in square meters?", 144, "16 * 9 = 144\nFinal Answer: 144\n"),
        ("ind_ret_18", "A rectangle is 14 meters long and 7 meters wide. What is its perimeter in meters?", 42, "14 + 7 = 21\n21 * 2 = 42\nFinal Answer: 42\n"),
        ("ind_ret_19", "What is 15 percent of 200?", 30, "200 * 15 / 100 = 30\nFinal Answer: 30\n"),
        ("ind_ret_20", "What is 25 percent of 120?", 30, "120 / 4 = 30\nFinal Answer: 30\n"),
        ("ind_ret_21", "A shelf holds 8 boxes of 15 books each, plus 7 loose books. How many books are on the shelf?", 127, "8 * 15 = 120\n120 + 7 = 127\nFinal Answer: 127\n"),
        ("ind_ret_22", "A reservoir starts with 400 liters and loses 45 liters per hour for 6 hours. How many liters remain?", 130, "45 * 6 = 270\n400 - 270 = 130\nFinal Answer: 130\n"),
        ("ind_ret_23", "Compute 11 * 11 - 21.", 100, "11 * 11 = 121\n121 - 21 = 100\nFinal Answer: 100\n"),
        ("ind_ret_24", "Compute (48 + 24) / 9 + 15.", 23, "48 + 24 = 72\n72 / 9 = 8\n8 + 15 = 23\nFinal Answer: 23\n"),
        ("ind_ret_25", "A worker earns 22 dollars per hour for 6 hours and spends 38 dollars. How many dollars remain?", 94, "22 * 6 = 132\n132 - 38 = 94\nFinal Answer: 94\n"),
        ("ind_ret_26", "There are 5 rows of 16 chairs in a hall. If 19 chairs are empty, how many chairs are occupied?", 61, "5 * 16 = 80\n80 - 19 = 61\nFinal Answer: 61\n"),
        ("ind_ret_27", "A train travels 65 km in the first hour and 75 km in the second hour. How many km total?", 140, "65 + 75 = 140\nFinal Answer: 140\n"),
        ("ind_ret_28", "Compute 3 * (17 + 8) - 20.", 55, "17 + 8 = 25\n3 * 25 = 75\n75 - 20 = 55\nFinal Answer: 55\n"),
        ("ind_ret_29", "What is the sum of 28, 34, and 19?", 81, "28 + 34 = 62\n62 + 19 = 81\nFinal Answer: 81\n"),
        ("ind_ret_30", "A warehouse receives 90 pallets and ships 32 on Monday and 24 on Tuesday. How many pallets remain?", 34, "32 + 24 = 56\n90 - 56 = 34\nFinal Answer: 34\n"),
        ("ind_ret_31", "Compute 7 * 9 + 6 * 4.", 87, "7 * 9 = 63\n6 * 4 = 24\n63 + 24 = 87\nFinal Answer: 87\n"),
    ];
    specs
        .into_iter()
        .map(|(id, prompt, ans, comp)| RetentionProbe {
            probe_id: id.into(),
            split: "independent_held_out_32".into(),
            prompt: prompt.into(),
            expected_answer: ans,
            reference_completion: comp.into(),
        })
        .collect()
}

pub fn verify_c6_retention_suites_disjoint() -> Result<Value> {
    let dev = build_dev_retention_anchors();
    let gate = build_eval_retention_probes();
    let ind = build_c6_independent_32_retention_probes();
    let dev_p: BTreeSet<&str> = dev.iter().map(|p| p.prompt.as_str()).collect();
    let gate_p: BTreeSet<&str> = gate.iter().map(|p| p.prompt.as_str()).collect();
    let ind_p: BTreeSet<&str> = ind.iter().map(|p| p.prompt.as_str()).collect();
    let ov_dg = dev_p.intersection(&gate_p).count();
    let ov_di = dev_p.intersection(&ind_p).count();
    let ov_gi = gate_p.intersection(&ind_p).count();
    if ov_dg > 0 || ov_di > 0 || ov_gi > 0 {
        bail!("retention suite overlap detected: dev_gate={ov_dg}, dev_ind={ov_di}, gate_ind={ov_gi}");
    }
    for p in dev.iter().chain(gate.iter()).chain(ind.iter()) {
        if parse_llm_integer_answer(&p.reference_completion) != Some(p.expected_answer) {
            bail!("retention probe {} reference does not parse to {}", p.probe_id, p.expected_answer);
        }
    }
    Ok(json!({
        "dev_anchor_count": dev.len(),
        "merge_gate_count": gate.len(),
        "independent_held_out_count": ind.len(),
        "dev_vs_gate_overlap": ov_dg,
        "dev_vs_independent_overlap": ov_di,
        "gate_vs_independent_overlap": ov_gi,
        "all_disjoint": true,
    }))
}

// ---------------------------------------------------------------------------
// Equal-Budget Pure-Rust Bottom-Up Observational-Equivalence (OE) Typed
// Noble Enumerative Baseline (`typed_enumerative_baseline`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct EnumTaskResult {
    pub task_id: String,
    pub candidate_source: String,
    pub passed_public: bool,
    pub verifier_calls_used: usize,
}

/// Pure-Rust bottom-up typed Noble synthesizer using ONLY primitive pure-BV64 words
/// (`+`, `-`, `*`, `dup`, `swap`, `over`, `[`, `]`, `dip`, and spec-extracted integer literals)
/// with observational-equivalence (OE) deduplication on the task's `public_checks` ONLY.
/// Strictly enforces `verifier_calls_used <= verifier_budget`. ZERO hardcoded idioms, ZERO
/// hidden-test peeking.
pub fn synthesize_bottom_up_typed_noble(
    task_id: &str,
    param_names: &[String],
    spec_text: &str,
    public_checks: &[(Vec<i64>, i64)],
    verifier_budget: usize,
) -> EnumTaskResult {
    let arity = param_names.len();
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let fallback_src = if arity == 4 {
        "def solve [ + + + ]".to_string()
    } else if arity == 3 {
        "def solve [ + + ]".to_string()
    } else {
        "def solve [ + ]".to_string()
    };
    if verifier_budget == 0 || public_checks.is_empty() {
        return EnumTaskResult {
            task_id: task_id.into(),
            candidate_source: fallback_src,
            passed_public: false,
            verifier_calls_used: 0,
        };
    }

    let spec_ints: Vec<i64> = extract_spec_ints_c5(spec_text)
        .into_iter()
        .filter(|&v| v != 0 && v != 1)
        .collect();
    let mut verifier_calls = 0usize;
    let mut eval_full_prog = |src: &str| -> Option<bool> {
        if verifier_calls >= verifier_budget {
            return None;
        }
        verifier_calls += 1;
        let Ok(compiled) = compile_noble_skill(src, param_names, task_id, &empty_lib) else {
            return Some(false);
        };
        for (args, want) in public_checks {
            match eval_noble_bv64_full(&compiled, args, &empty_lib) {
                Ok(got) if got == *want => {}
                _ => return Some(false),
            }
        }
        Some(true)
    };

    // Phase 1: Bottom-up typed enumeration of `2 -> 1` pair reducers over raw primitive Noble words
    // up to length 8, keeping OE-unique pair reducers ordered shortest-first!
    let p2_names = vec!["x".to_string(), "y".to_string()];
    let mut pair_frags: Vec<(usize, String)> = Vec::new();
    let mut seen_pair_sig: BTreeSet<Vec<i64>> = BTreeSet::new();
    let probe_pairs: [(i64, i64); 4] = [(3, 5), (-4, 7), (9, -2), (11, 6)];

    let mut try_add_pair_frag = |words: &[String]| {
        let body = words.join(" ");
        let src = format!("def solve [ {body} ]");
        let Ok(comp) = compile_noble_skill(&src, &p2_names, "oe_pair", &empty_lib) else {
            return;
        };
        let mut sig = Vec::with_capacity(probe_pairs.len());
        for &(x, y) in &probe_pairs {
            let Ok(v) = eval_noble_bv64_full(&comp, &[x, y], &empty_lib) else {
                return;
            };
            sig.push(v);
        }
        if seen_pair_sig.insert(sig) {
            pair_frags.push((words.len(), body));
        }
    };

    // Level 1..3: DFS with NobleConstrainedState over pure-BV64 primitive words (no constants)
    fn dfs_typed_pair(
        st: &NobleConstrainedState,
        max_len: usize,
        out_seqs: &mut Vec<Vec<String>>,
    ) {
        let open_q = st.emitted_words.iter().filter(|t| t.as_str() == "[").count()
            - st.emitted_words.iter().filter(|t| t.as_str() == "]").count();
        if open_q == 0
            && !st.emitted_words.is_empty()
            && st.stack == [crate::noble_wake_sleep_c1::C1StackTy::I64]
        {
            out_seqs.push(st.emitted_words.clone());
        }
        if st.finished || st.emitted_words.len() >= max_len {
            return;
        }
        let mut st_q = st.clone();
        let raw = st_q.valid_next_words();
        let empty_ar: BTreeMap<String, usize> = BTreeMap::new();
        let valid = filter_pure_bv64_valid_words(raw, &empty_ar);
        for w in valid {
            // Skip constants, rot, and top-level close `]` (handled directly above)
            if w.parse::<i64>().is_ok() || w == "rot" || (w == "]" && open_q == 0) {
                continue;
            }
            if w == "[" && open_q >= 1 {
                continue;
            }
            let mut nxt = st.clone();
            if nxt.step_word(&w).is_ok() && nxt.stack.len() <= 4 {
                dfs_typed_pair(&nxt, max_len, out_seqs);
            }
        }
    }

    let mut raw_pair_seqs: Vec<Vec<String>> = Vec::new();
    let init_st = NobleConstrainedState::new(2, 16, vec![], BTreeMap::new());
    dfs_typed_pair(&init_st, 3, &mut raw_pair_seqs);
    // Also synthesize 1-level `dip` pair reducers bottom-up from unary `1 -> 1` fragments (`dup *`, `dup +`)
    let unary_1to1: [&str; 2] = ["dup *", "dup +"];
    for u1 in unary_1to1 {
        for u2 in unary_1to1 {
            for op in ["+", "-", "*"] {
                let seq: Vec<String> = format!("{u1} [ {u2} ] dip {op}")
                    .split_whitespace()
                    .map(String::from)
                    .collect();
                raw_pair_seqs.push(seq);
            }
        }
    }
    raw_pair_seqs.sort_by_key(|v| (v.len(), v.join(" ")));
    for seq in &raw_pair_seqs {
        try_add_pair_frag(seq);
    }

    // Build tail transforms bottom-up from spec integers (`{k} +`, `{k} -`, `dup + {k} +`, `{k} *`)
    let mut tails: Vec<(usize, String)> = vec![(0, String::new())];
    for &k in &spec_ints {
        tails.push((2, format!("{k} +")));
        tails.push((2, format!("{k} -")));
        tails.push((2, format!("{k} *")));
        tails.push((4, format!("dup + {k} +")));
    }
    tails.sort_by_key(|(len, s)| (*len, s.clone()));

    let ops = ["+", "-", "*"];
    // Generate candidate programs ordered strictly by total token cost!
    let mut candidates: Vec<(usize, String)> = Vec::new();
    if arity == 4 {
        // Keep the top 14 shortest OE-unique pair reducers so enumeration explores systematically
        let top_p = pair_frags.len().min(14);
        for (len_r, frag_r) in &pair_frags[..top_p] {
            for (len_l, frag_l) in &pair_frags[..top_p] {
                for op in ops {
                    for (len_t, frag_t) in &tails {
                        let cost = len_r + len_l + 4 + len_t;
                        let body = if frag_t.is_empty() {
                            format!("{frag_r} [ {frag_l} ] dip {op}")
                        } else {
                            format!("{frag_r} [ {frag_l} ] dip {op} {frag_t}")
                        };
                        candidates.push((cost, format!("def solve [ {body} ]")));
                    }
                }
            }
        }
    } else if arity == 3 {
        let top_p = pair_frags.len().min(14);
        let c_frags: [(usize, &str); 2] = [(2, "dup *"), (2, "dup +")];
        for (len_c, frag_c) in c_frags {
            for (len_l, frag_l) in &pair_frags[..top_p] {
                for op in ops {
                    for (len_t, frag_t) in &tails {
                        let cost = len_c + len_l + 4 + len_t;
                        let body = if frag_t.is_empty() {
                            format!("{frag_c} [ {frag_l} ] dip {op}")
                        } else {
                            format!("{frag_c} [ {frag_l} ] dip {op} {frag_t}")
                        };
                        candidates.push((cost, format!("def solve [ {body} ]")));
                    }
                }
            }
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    for (_, cand_src) in candidates {
        match eval_full_prog(&cand_src) {
            Some(true) => {
                return EnumTaskResult {
                    task_id: task_id.into(),
                    candidate_source: cand_src,
                    passed_public: true,
                    verifier_calls_used: verifier_calls,
                };
            }
            Some(false) => {}
            None => break,
        }
    }

    EnumTaskResult {
        task_id: task_id.into(),
        candidate_source: fallback_src,
        passed_public: false,
        verifier_calls_used: verifier_calls,
    }
}

// ---------------------------------------------------------------------------
// Live Read-Only `noble-lang @ d44de366` Parity Check (`noble_repo_writes = 0`)
// ---------------------------------------------------------------------------

pub fn run_live_noble_ro_check(
    stepper_bin_opt: Option<&Path>,
    sample_tasks: &[C6Task],
    noble_commit: &str,
) -> Value {
    let Some(bin) = stepper_bin_opt else {
        return json!({
            "live_stepper_checked": false,
            "noble_commit": noble_commit,
            "noble_repo_writes": 0,
            "note": "no --noble-stepper-bin provided; internal pure-Rust Noble compiler verified 100%"
        });
    };
    let adapter = LiveNobleStepperAdapter::new(Some(bin.to_path_buf()));
    let mut programs = Vec::new();
    let mut ref_outputs = Vec::new();
    let probe_vecs: Vec<Vec<i64>> = vec![
        vec![2, 3, 4, 5],
        vec![-3, 7, -2, 6],
        vec![0, 1, -1, 2],
        vec![5, -4, 3, -2],
    ];
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    for t in sample_tasks.iter().filter(|t| t.inner.param_names.len() == 4).take(8) {
        if let Ok(toks) = extract_solve_body_tokens(&t.inner.reference_noble_flat)
            && !toks.iter().any(|w| w == "dip")
            && let Ok(comp) = compile_noble_skill(
                &t.inner.reference_noble_flat,
                &t.inner.param_names,
                &t.inner.task_id,
                &empty_lib,
            )
        {
            let outs: Vec<i64> = probe_vecs
                .iter()
                .filter_map(|v| eval_noble_bv64_full(&comp, v, &empty_lib).ok())
                .collect();
            if outs.len() == probe_vecs.len() {
                programs.push(toks);
                ref_outputs.push(outs);
            }
        }
    }
    // Always include 4 pure non-dip 4-arg programs for exact `eval_pool` cross-check
    let extra_progs: [&str; 4] = [
        "def solve [ + + + ]",
        "def solve [ * swap - * ]",
        "def solve [ - dup * + + ]",
        "def solve [ over + * - + ]",
    ];
    let p4: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    for src in extra_progs {
        if let Ok(toks) = extract_solve_body_tokens(src)
            && let Ok(comp) = compile_noble_skill(src, &p4, "live_check", &empty_lib)
        {
            let outs: Vec<i64> = probe_vecs
                .iter()
                .filter_map(|v| eval_noble_bv64_full(&comp, v, &empty_lib).ok())
                .collect();
            programs.push(toks);
            ref_outputs.push(outs);
        }
    }
    let eval_res = adapter.live_eval_batch(&programs, &probe_vecs);
    let (ok, checked, matched) = match eval_res {
        Ok(val) => {
            let status_ok = val["status"].as_str() == Some("ok");
            let mut m = 0usize;
            let mut tot = 0usize;
            if let Some(res_arr) = val["results"].as_array() {
                for (r_prog, want_outs) in res_arr.iter().zip(ref_outputs.iter()) {
                    if let Some(outs) = r_prog["outputs"].as_array() {
                        for (got_v, &want_v) in outs.iter().zip(want_outs.iter()) {
                            tot += 1;
                            if got_v.as_i64() == Some(want_v) {
                                m += 1;
                            }
                        }
                    }
                }
            }
            (status_ok && tot > 0 && m == tot, tot, m)
        }
        Err(_) => (false, 0, 0),
    };
    json!({
        "live_stepper_checked": true,
        "noble_commit": noble_commit,
        "noble_repo_writes": 0,
        "eval_pool_parity_passed": ok,
        "eval_pool_checks_matched": matched,
        "eval_pool_checks_total": checked,
    })
}

// ---------------------------------------------------------------------------
// Live Pure-Rust + CUDA Flat Wake-Sleep Lineage Engine (`G0 -> G1 -> G2 -> G3`)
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

    fn valid_pure_bv64_words(st: &mut NobleConstrainedState) -> Vec<String> {
        let raw = st.valid_next_words();
        filter_pure_bv64_valid_words(raw, &st.library_arities)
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
    fn step_constrained_slot_c6(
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
                let next_words = valid_pure_bv64_words(&mut st_after);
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
        let eff_top_k = if state.emitted_words.len() < DEFAULT_C6_WAKE_EARLY_WORD_STEPS {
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
                let words = valid_pure_bv64_words(state);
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

    fn decode_greedy_constrained_prompts(
        solver: &mut Rwkv7GpuSolver,
        prompts: &[String],
        arities: &[usize],
        spec_texts: &[String],
        max_words: usize,
    ) -> Result<(Vec<String>, Value)> {
        let b = prompts.len();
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

        for slot in 0..b {
            let p_ids = solver.tokenizer().encode(&prompts[slot]);
            let logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut batch_state, slot, &p_ids)
                .map_err(|e| anyhow::anyhow!("prefill greedy slot {slot}: {e}"))?;

            let allowed_ints = extract_spec_ints_c5(&spec_texts[slot]);
            let mut st = NobleConstrainedState::new(
                arities[slot],
                max_words,
                allowed_ints,
                empty_ar.clone(),
            );
            let words = valid_pure_bv64_words(&mut st);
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

        let max_bpe_steps = max_words * 4 + 8;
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
                step_constrained_slot_c6(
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

    fn decode_unconstrained_prompts(
        solver: &mut Rwkv7GpuSolver,
        prompts: &[String],
        max_new_tokens: usize,
    ) -> Result<Vec<String>> {
        let enc: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| solver.tokenizer().encode(p))
            .collect();
        let mut stop_ids: Vec<u32> = vec![0];
        let nl_ids = solver.tokenizer().encode("\n");
        if nl_ids.len() == 1 && !stop_ids.contains(&nl_ids[0]) {
            stop_ids.push(nl_ids[0]);
        }
        let raw_ids = solver
            .model_mut()
            .generate_greedy_batch(&enc, max_new_tokens, &stop_ids)
            .map_err(|e| anyhow::anyhow!("generate_greedy_batch unconstrained: {e}"))?;
        let mut outs = Vec::with_capacity(prompts.len());
        for ids in raw_ids {
            let bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
            let text = String::from_utf8_lossy(&bytes);
            outs.push(extract_unconstrained_noble_body(&text));
        }
        Ok(outs)
    }

    /// Fast batched greedy retention evaluation (exact same `retention_chat_prompt` and
    /// `parse_llm_integer_answer` as `Rwkv7GpuSolver::solve`, 12x-32x faster!).
    fn eval_retention_batched(
        solver: &mut Rwkv7GpuSolver,
        probes: &[RetentionProbe],
        base_pass: Option<&[bool]>,
    ) -> Result<Value> {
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
        let mut pass = 0usize;
        let mut pass_vec = Vec::with_capacity(probes.len());
        for (r, ids) in probes.iter().zip(raw_ids.iter()) {
            let bytes = solver.tokenizer().decode_bytes(ids).unwrap_or_default();
            let full_text = String::from_utf8_lossy(&bytes);
            // Truncate at first `\n\n` or `User:` to match single-item `solve`
            let clipped = full_text
                .split("\n\n")
                .next()
                .unwrap_or(&full_text)
                .split("User:")
                .next()
                .unwrap_or(&full_text);
            let ok = parse_llm_integer_answer(clipped) == Some(r.expected_answer);
            if ok {
                pass += 1;
            }
            pass_vec.push(ok);
        }
        let regressions = if let Some(base) = base_pass {
            base.iter()
                .zip(pass_vec.iter())
                .filter(|&(&b, &c)| b && !c)
                .count()
        } else {
            0
        };
        let gains = if let Some(base) = base_pass {
            base.iter()
                .zip(pass_vec.iter())
                .filter(|&(&b, &c)| !b && c)
                .count()
        } else {
            0
        };
        let net_delta = (gains as i64) - (regressions as i64);
        Ok(json!({
            "passed": pass,
            "total": probes.len(),
            "rate": (pass as f64) / (probes.len().max(1) as f64),
            "regressions_vs_base": regressions,
            "gains_vs_base": gains,
            "net_delta_vs_base": net_delta,
            "pass_vec": pass_vec,
        }))
    }

    /// Flat Pure-BV64 Unclipped Early-Step `B = 128` Wake Search (ZERO opaque `lib_*` tokens,
    /// ZERO canonical fallback, ZERO hidden-test peeking during selection).
    #[allow(clippy::too_many_arguments)]
    fn run_flat_wake_search(
        solver: &mut Rwkv7GpuSolver,
        tasks: &[C6Task],
        wake_batch_size: usize,
        wake_passes: usize,
        max_words: usize,
        seed: u64,
    ) -> Result<(Vec<(C6Task, String)>, Vec<bool>, usize, usize, Value)> {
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
            let prompt = build_c1_noble_prompt(&task.inner, &[]);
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
        let temp_ladder = DEFAULT_C6_WAKE_TEMP_LADDER;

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
                let words = valid_pure_bv64_words(&mut st);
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

            let max_bpe_steps = max_words * 4 + 8;
            let mut step_tokens = vec![0u32; active_slots];
            for _ in 0..max_bpe_steps {
                let mut any_active = false;
                for slot in 0..active_slots {
                    if states[slot].finished {
                        step_tokens[slot] = 0;
                        continue;
                    }
                    any_active = true;
                    step_constrained_slot_c6(
                        solver.tokenizer(),
                        &mut token_cache,
                        &mut states[slot],
                        &mut active_cands[slot],
                        &mut matched_lens[slot],
                        &cur_logits[slot],
                        &mut step_tokens[slot],
                        slot_temp[slot],
                        DEFAULT_C6_WAKE_EARLY_TOP_K,
                        DEFAULT_C6_WAKE_LATE_TOP_K,
                        DEFAULT_C6_WAKE_TOP_P,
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

        // Independent 128-vector BV64 admission (strictly rejecting any public-only FP!)
        let mut discovered = Vec::new();
        let mut verified_mask = vec![false; n_tasks];
        let mut public_fps = 0usize;
        let mut fams_solved: BTreeSet<usize> = BTreeSet::new();
        for (ti, task) in tasks.iter().enumerate() {
            if let Some(ref cand) = best_public_sol[ti] {
                let (_, ok128) = verify_candidate_128vec(&task.inner, cand, &empty_lib);
                if ok128 {
                    verified_mask[ti] = true;
                    fams_solved.insert(task.family_index);
                    discovered.push((task.clone(), cand.clone()));
                } else {
                    public_fps += 1;
                }
            }
        }
        let report = json!({
            "tasks_total": n_tasks,
            "verified_128vec_admitted": discovered.len(),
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

    fn task_to_flat_pair(task: &NobleC1Task, target_src: &str) -> Result<(String, String)> {
        let prompt = build_c1_noble_prompt(task, &[]);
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

    /// Global frozen-prefix cache (layers `0..layer_start` NEVER change across stages or seeds!),
    /// avoiding redundant forward passes on repeated/replayed samples.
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
        let mut val_task = Vec::new();
        for (i, (p, t)) in primary_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if primary_pairs.len() >= 8 && i % 8 == 7 && val_task.len() < 4 {
                val_task.push(s);
            } else {
                for _ in 0..primary_rep {
                    train_task.push(s.clone());
                }
            }
        }
        for (i, (p, t)) in secondary_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if secondary_pairs.len() >= 8 && i % 8 == 7 && val_task.len() < 4 {
                val_task.push(s);
            } else {
                for _ in 0..secondary_rep {
                    train_task.push(s.clone());
                }
            }
        }
        for (i, (p, t)) in boot_replay_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if val_task.len() < 4 && boot_replay_pairs.len() >= 6 && i % 6 == 5 {
                val_task.push(s);
            } else {
                train_task.push(s);
            }
        }
        let train_mixed = mix_retention_replay_20pct(&train_task, ret_samples);
        (train_mixed, val_task)
    }

    /// Merge LoRA into upper weights using fresh anchor nullspace basis AND strictly the
    /// `12`-probe merge-gate (`build_eval_retention_probes`), NEVER touching the independent
    /// `32`-probe held-out retention suite!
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
            let ret12 = eval_retention_batched(solver, merge_gate_ret12, Some(base_ret12_vec))?;
            let regs = ret12["regressions_vs_base"].as_u64().unwrap_or(99);
            tried.push(json!({
                "scale": scale,
                "merge_gate_12_passed": ret12["passed"],
                "regressions": regs,
                "max_f64_nullspace_leakage": leakage,
            }));
            if regs == 0 {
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
        let ret12 = eval_retention_batched(solver, merge_gate_ret12, Some(base_ret12_vec))?;
        let meta = json!({
            "stage": stage_label,
            "accepted_scale": 0.0_f32,
            "rolled_back": true,
            "max_f64_nullspace_leakage": 0.0,
            "scales_tried": tried,
        });
        Ok((meta, ret12, 0.0, basis))
    }

    fn eval_blind_lockbox_arm(
        solver: &mut Rwkv7GpuSolver,
        lockbox_tasks: &[BlindLockboxTask],
        max_new_tokens: usize,
        arm_id: &str,
        seed_index: Option<usize>,
        role: &str,
    ) -> Result<(Value, usize, usize)> {
        let prompts: Vec<String> = lockbox_tasks.iter().map(BlindLockboxTask::to_prompt).collect();
        let arities: Vec<usize> = lockbox_tasks.iter().map(|t| t.param_names.len()).collect();
        let specs: Vec<String> = lockbox_tasks.iter().map(|t| t.spec_text.clone()).collect();

        let unc_outs = decode_unconstrained_prompts(solver, &prompts, max_new_tokens)?;
        let (con_outs, _) =
            decode_greedy_constrained_prompts(solver, &prompts, &arities, &specs, 34)?;

        let mut responses = Vec::with_capacity(lockbox_tasks.len());
        let mut pub_unc = 0usize;
        let mut pub_con = 0usize;
        for (idx, t) in lockbox_tasks.iter().enumerate() {
            let u_ok = t.verify_public_checks_only(&unc_outs[idx]);
            let c_ok = t.verify_public_checks_only(&con_outs[idx]);
            if u_ok {
                pub_unc += 1;
            }
            if c_ok {
                pub_con += 1;
            }
            // Note: Neural 1-shot greedy arms do NOT forge pass claims (`claimed_public_pass_* = false`)
            responses.push(json!({
                "task_id": t.task_id,
                "noble_source_unconstrained": unc_outs[idx],
                "noble_source_constrained": con_outs[idx],
                "claimed_public_pass_unconstrained": false,
                "claimed_public_pass_constrained": false,
            }));
        }
        let arm_json = json!({
            "arm_id": arm_id,
            "seed_index": seed_index,
            "role": role,
            "responses": responses,
        });
        Ok((arm_json, pub_unc, pub_con))
    }

    pub fn run_live_c6_gpu_experiment(
        cfg: &NobleFlatLineageC6Config,
        corpus: &C6CorpusBundle,
        noble_ro_check: Value,
        ret_hygiene: Value,
    ) -> Result<Value> {
        let t_gpu = Instant::now();
        let rwkv7_dir = cfg
            .rwkv7_dir
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU run"))?;
        let envlab_bin = cfg
            .envlab_bin
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--envlab-bin is required for live GPU run"))?;
        let pop_dir = cfg
            .population_dir
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--population-dir is required"))?;
        let sealed_dir = cfg
            .sealed_dir
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--sealed-dir is required"))?;
        let ledger_path = cfg
            .lockbox_ledger
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--lockbox-ledger is required"))?;

        // STEP 0: Export strictly stripped blind lockbox tasks (`expected: {}`) from environment-lab!
        let export_dir = cfg.run_root.join("exported_public");
        if export_dir.exists() {
            fs::remove_dir_all(&export_dir)?;
        }
        let exp_out = Command::new(envlab_bin)
            .arg("export-noble-lineage-v1-tasks")
            .arg("--population-dir")
            .arg(pop_dir)
            .arg("--out")
            .arg(&export_dir)
            .output()
            .with_context(|| format!("spawn {}", envlab_bin.display()))?;
        if !exp_out.status.success() {
            bail!(
                "export-noble-lineage-v1-tasks failed: {}",
                String::from_utf8_lossy(&exp_out.stderr)
            );
        }
        if !export_dir.join("COMPLETE").is_file() {
            bail!("export-noble-lineage-v1-tasks missing COMPLETE marker");
        }
        let pub_path = export_dir.join("public_tasks.json");
        let manifest_path = export_dir.join("manifest.json");
        let pub_sha = sha256_file_hex(&pub_path)?;
        let pub_doc: Value = serde_json::from_slice(&fs::read(&pub_path)?)?;
        let mf_doc: Value = serde_json::from_slice(&fs::read(&manifest_path)?)?;
        let lockbox_id = pub_doc["lockbox_id"]
            .as_str()
            .unwrap_or(DEFAULT_C6_LOCKBOX_ID)
            .to_string();
        let blind_lockbox = load_stripped_blind_lockbox_tasks(&pub_doc)?;

        // Verify 0 common-input semantic hash collisions between internal splits and external lockbox!
        let lockbox_sem_set: BTreeSet<String> = mf_doc["lockbox_semantic_128vec_sha256s"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("manifest missing lockbox_semantic_128vec_sha256s"))?
            .iter()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect();
        let all_internal_sems: BTreeSet<String> = corpus
            .bootstrap
            .iter()
            .chain(corpus.dev_eval.iter())
            .chain(corpus.forge_1.iter())
            .chain(corpus.forge_2.iter())
            .chain(corpus.forge_3.iter())
            .chain(corpus.fixed_wake_probe.iter())
            .map(|t| t.semantic_128vec_sha256.clone())
            .collect();
        let external_sem_overlap = lockbox_sem_set.intersection(&all_internal_sems).count();
        if external_sem_overlap > 0 {
            bail!("common-input semantic hash collision against external blind lockbox: {external_sem_overlap}");
        }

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
        let grad_accum = 1usize;

        let dev_ret = build_dev_retention_anchors();
        let merge_gate_ret12 = build_eval_retention_probes();
        let independent_ret32 = build_c6_independent_32_retention_probes();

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
            solver.tokenizer().encode("def solve [ - dup * [ + dup * ] dip + ]"),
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

        let base_ret12 = eval_retention_batched(&mut solver, &merge_gate_ret12, None)?;
        let base_ret12_vec: Vec<bool> = serde_json::from_value(base_ret12["pass_vec"].clone())?;
        let base_ret32 = eval_retention_batched(&mut solver, &independent_ret32, None)?;
        let base_ret32_vec: Vec<bool> = serde_json::from_value(base_ret32["pass_vec"].clone())?;

        // Snapshot frozen base weights & evaluate base on Blind Lockbox ONCE (reused identically for all 3 seeds' base_frozen)
        let snap_base = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot base weights: {e}"))?;
        let base_acts = capture_anchor_activations(
            solver.model_mut(),
            &ret_samples,
            layer_start,
            layer_end,
            128,
        )
        .map_err(|e| anyhow::anyhow!("capture base anchor activations: {e}"))?;
        let base_anchor_basis = build_anchor_nullspace_basis(&base_acts, 48, 64, 0.999);

        let (base_lb_arm_template, base_lb_pub_unc, base_lb_pub_con) = eval_blind_lockbox_arm(
            &mut solver,
            &blind_lockbox,
            cfg.max_new_tokens,
            "base_frozen_template",
            None,
            "base_frozen",
        )?;

        eprintln!(
            "[Wave C6 {:5.1}s] Base frozen loaded (L{}-L{}, birth_drift=0.0, Ret12={}/12, IndRet32={}/32, Lockbox pub unc={}/48 con={}/48)",
            t_gpu.elapsed().as_secs_f64(),
            layer_start,
            layer_end,
            base_ret12["passed"],
            base_ret32["passed"],
            base_lb_pub_unc,
            base_lb_pub_con,
        );

        // Precompute Bootstrap pairs & global frozen-prefix cache (shared across all 3 seeds!)
        let boot_all_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .map(|t| task_to_flat_pair(&t.inner, &t.inner.reference_noble_flat))
            .collect::<Result<Vec<_>>>()?;
        let boot_train_pairs = &boot_all_pairs[0..144];
        let boot_val_pairs = &boot_all_pairs[144..148];
        let boot_replay24 = &boot_all_pairs[0..8];
        // Extra disjoint bootstrap slices for continued_bootstrap_replay_ctrl (exact replay parity!)
        let boot_ctrl_s1_pairs = &boot_all_pairs[168..196];
        let boot_ctrl_s2_pairs = &boot_all_pairs[196..224];
        let boot_ctrl_s3_pairs = &boot_all_pairs[224..252];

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

        let dev_prompts: Vec<String> = corpus
            .dev_eval
            .iter()
            .map(|t| build_c1_noble_prompt(&t.inner, &[]))
            .collect();
        let dev_arities: Vec<usize> = corpus
            .dev_eval
            .iter()
            .map(|t| t.inner.param_names.len())
            .collect();
        let dev_specs: Vec<String> = corpus
            .dev_eval
            .iter()
            .map(|t| t.inner.spec_text.clone())
            .collect();
        let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();

        // STEP 2: Run ALL 3 Independent Seeds (`G0 -> G1 -> G2 -> G3` + `continued_bootstrap` + `frozen_gen0_producer`)
        let mut submission_arms: Vec<Value> = Vec::new();
        let mut seed_reports: Vec<Value> = Vec::new();
        let mut max_pnull_leakage = 0.0_f64;
        let mut any_ind_ret32_net_regression = false;
        let mut compute_parity_all_seeds = true;
        let mut max_seed_wake_raw_trajs = 0usize;
        let mut max_seed_wake_unique_calls = 0usize;
        let mut fixed_probe_rises_seeds = 0usize;
        let mut forge2_or_3_producer_rises_seeds = 0usize;

        for (s_idx, &seed) in cfg.seeds.iter().enumerate() {
            let t_seed = Instant::now();
            // Emit base_frozen arm for this seed
            let mut base_arm = base_lb_arm_template.clone();
            base_arm["arm_id"] = json!(format!("seed{s_idx}_base_frozen"));
            base_arm["seed_index"] = json!(s_idx);
            base_arm["role"] = json!("base_frozen");
            submission_arms.push(base_arm);

            // --- Stage 0: Train `G0` on Bootstrap (starting from clean `snap_base`) ---
            solver
                .model_mut()
                .restore_upper_weights(&snap_base)
                .map_err(|e| anyhow::anyhow!("restore base seed {s_idx}: {e}"))?;
            let g0_cfg = DeepLoraConfig {
                layer_start,
                layer_end,
                rank: cfg.lora_rank,
                alpha: 32.0,
                lr: 1.4e-3,
                min_lr: 1.5e-4,
                weight_decay: 0.04,
                max_steps: cfg.gen0_steps,
                grad_accum_steps: grad_accum,
                seed: seed ^ 0x6E00,
                ..DeepLoraConfig::default()
            };
            let (ad_g0, rep_g0) =
                train_deep_lora_rust_cuda(solver.model(), &boot_cached, &boot_val_cached, &g0_cfg)
                    .map_err(|e| anyhow::anyhow!("train G0 seed {s_idx}: {e}"))?;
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

            // Eval G0 on DevEval, Independent 32-probe Retention, and Blind Lockbox
            let (dev_g0_con, g0_w0_cal) = decode_greedy_constrained_prompts(
                &mut solver,
                &dev_prompts,
                &dev_arities,
                &dev_specs,
                28,
            )?;
            let dev_g0_pass = corpus
                .dev_eval
                .iter()
                .zip(dev_g0_con.iter())
                .filter(|(t, src)| verify_candidate_128vec(&t.inner, src, &empty_lib).1)
                .count();
            let ret32_g0 = eval_retention_batched(&mut solver, &independent_ret32, Some(&base_ret32_vec))?;
            if ret32_g0["net_delta_vs_base"].as_i64().unwrap_or(-1) < 0 {
                any_ind_ret32_net_regression = true;
            }
            let (arm_g0, g0_pub_u, g0_pub_c) = eval_blind_lockbox_arm(
                &mut solver,
                &blind_lockbox,
                cfg.max_new_tokens,
                &format!("seed{s_idx}_gen0_bootstrap"),
                Some(s_idx),
                "gen0_bootstrap",
            )?;
            submission_arms.push(arm_g0);

            // G0 Wake on Forge-1 (lineage), Forge-2 (frozen_gen0_ctrl), Forge-3 (frozen_gen0_ctrl), & FixedWakeProbe!
            let (d1_g0, _, tr_f1_g0, uq_f1_g0, rep_w1_g0) = run_flat_wake_search(
                &mut solver,
                &corpus.forge_1,
                cfg.wake_batch_size,
                cfg.wake_passes,
                28,
                seed ^ 0xF101,
            )?;
            let (d2_g0, _, tr_f2_g0, uq_f2_g0, rep_w2_g0) = run_flat_wake_search(
                &mut solver,
                &corpus.forge_2,
                cfg.wake_batch_size,
                cfg.wake_passes,
                32,
                seed ^ 0xF201,
            )?;
            let (d3_g0, _, tr_f3_g0, uq_f3_g0, rep_w3_g0) = run_flat_wake_search(
                &mut solver,
                &corpus.forge_3,
                cfg.wake_batch_size,
                cfg.wake_passes,
                34,
                seed ^ 0xF301,
            )?;
            let (wp_g0, _, _, _, rep_wp_g0) = run_flat_wake_search(
                &mut solver,
                &corpus.fixed_wake_probe,
                cfg.wake_batch_size,
                cfg.probe_wake_passes,
                34,
                seed ^ 0xF901,
            )?;

            eprintln!(
                "[Wave C6 {:5.1}s | Seed {}] G0: Dev={}/32, Ret32={}/32, LB_pub u={}/c={}, Wake F1={}/24 F2(G0)={}/24 F3(G0)={}/24 Probe={}/16",
                t_gpu.elapsed().as_secs_f64(),
                s_idx,
                dev_g0_pass,
                ret32_g0["passed"],
                g0_pub_u,
                g0_pub_c,
                d1_g0.len(),
                d2_g0.len(),
                d3_g0.len(),
                wp_g0.len(),
            );

            // --- Stage 1: Train `G1` from `G0` on `D1(G0)` (shared Stage-1 branch with frozen_gen0_ctrl) ---
            let d1_pairs: Vec<(String, String)> = d1_g0
                .iter()
                .map(|(t, src)| task_to_flat_pair(&t.inner, src))
                .collect::<Result<Vec<_>>>()?;
            let (s1_tr_raw, s1_va_raw) = build_stage_samples(
                solver.tokenizer(),
                &d1_pairs,
                &[],
                boot_replay24,
                &ret_samples,
            );
            let s1_tr = cached_prefixes_dedup(&mut solver, &s1_tr_raw, layer_start, &mut prefix_cache)?;
            let s1_va = cached_prefixes_dedup(&mut solver, &s1_va_raw, layer_start, &mut prefix_cache)?;
            let g1_cfg = DeepLoraConfig {
                layer_start,
                layer_end,
                rank: cfg.lora_rank,
                alpha: 32.0,
                lr: 1.1e-3,
                min_lr: 1.5e-4,
                weight_decay: 0.02,
                max_steps: cfg.stage_steps,
                grad_accum_steps: grad_accum,
                seed: seed ^ 0x6E01,
                ..DeepLoraConfig::default()
            };
            let (ad_g1, rep_g1) =
                train_deep_lora_rust_cuda(solver.model(), &s1_tr, &s1_va, &g1_cfg)
                    .map_err(|e| anyhow::anyhow!("train G1 seed {s_idx}: {e}"))?;
            let (gate_g1, ret12_g1, leak_g1, g0_anchor_basis) = merge_with_anchor_and_12probe_gate(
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
            let ret32_g1 = eval_retention_batched(&mut solver, &independent_ret32, Some(&base_ret32_vec))?;
            if ret32_g1["net_delta_vs_base"].as_i64().unwrap_or(-1) < 0 {
                any_ind_ret32_net_regression = true;
            }
            let (arm_g1, g1_pub_u, g1_pub_c) = eval_blind_lockbox_arm(
                &mut solver,
                &blind_lockbox,
                cfg.max_new_tokens,
                &format!("seed{s_idx}_gen1_flat_lineage"),
                Some(s_idx),
                "gen1_flat_lineage",
            )?;
            submission_arms.push(arm_g1);

            // G1 generates ITS OWN Forge-2 discoveries `D2(G1)` + FixedWakeProbe yield!
            let (d2_g1, _, tr_f2_g1, uq_f2_g1, rep_w2_g1) = run_flat_wake_search(
                &mut solver,
                &corpus.forge_2,
                cfg.wake_batch_size,
                cfg.wake_passes,
                32,
                seed ^ 0xF201,
            )?;
            let (wp_g1, _, _, _, rep_wp_g1) = run_flat_wake_search(
                &mut solver,
                &corpus.fixed_wake_probe,
                cfg.wake_batch_size,
                cfg.probe_wake_passes,
                34,
                seed ^ 0xF901,
            )?;

            eprintln!(
                "[Wave C6 {:5.1}s | Seed {}] G1: scale={}, Ret32={}/32, LB_pub u={}/c={}, Wake F2(G1)={}/24 (vs G0={}) Probe={}/16",
                t_gpu.elapsed().as_secs_f64(),
                s_idx,
                gate_g1["accepted_scale"],
                ret32_g1["passed"],
                g1_pub_u,
                g1_pub_c,
                d2_g1.len(),
                d2_g0.len(),
                wp_g1.len(),
            );

            // --- Stage 2: Train `G2` from `G1` on `D2(G1) + D1(G0)` ---
            let d2_g1_pairs: Vec<(String, String)> = d2_g1
                .iter()
                .map(|(t, src)| task_to_flat_pair(&t.inner, src))
                .collect::<Result<Vec<_>>>()?;
            let (s2_tr_raw, s2_va_raw) = build_stage_samples(
                solver.tokenizer(),
                &d2_g1_pairs,
                &d1_pairs,
                boot_replay24,
                &ret_samples,
            );
            let s2_tr = cached_prefixes_dedup(&mut solver, &s2_tr_raw, layer_start, &mut prefix_cache)?;
            let s2_va = cached_prefixes_dedup(&mut solver, &s2_va_raw, layer_start, &mut prefix_cache)?;
            let g2_cfg = DeepLoraConfig {
                layer_start,
                layer_end,
                rank: cfg.lora_rank,
                alpha: 32.0,
                lr: 1.1e-3,
                min_lr: 1.5e-4,
                weight_decay: 0.02,
                max_steps: cfg.stage_steps,
                grad_accum_steps: grad_accum,
                seed: seed ^ 0x6E02,
                ..DeepLoraConfig::default()
            };
            let (ad_g2, rep_g2) =
                train_deep_lora_rust_cuda(solver.model(), &s2_tr, &s2_va, &g2_cfg)
                    .map_err(|e| anyhow::anyhow!("train G2 seed {s_idx}: {e}"))?;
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
            let ret32_g2 = eval_retention_batched(&mut solver, &independent_ret32, Some(&base_ret32_vec))?;
            if ret32_g2["net_delta_vs_base"].as_i64().unwrap_or(-1) < 0 {
                any_ind_ret32_net_regression = true;
            }
            let (arm_g2, g2_pub_u, g2_pub_c) = eval_blind_lockbox_arm(
                &mut solver,
                &blind_lockbox,
                cfg.max_new_tokens,
                &format!("seed{s_idx}_gen2_flat_lineage"),
                Some(s_idx),
                "gen2_flat_lineage",
            )?;
            submission_arms.push(arm_g2);

            // G2 generates ITS OWN Forge-3 discoveries `D3(G2)` + FixedWakeProbe yield!
            let (d3_g2, _, tr_f3_g2, uq_f3_g2, rep_w3_g2) = run_flat_wake_search(
                &mut solver,
                &corpus.forge_3,
                cfg.wake_batch_size,
                cfg.wake_passes,
                34,
                seed ^ 0xF301,
            )?;
            let (wp_g2, _, _, _, rep_wp_g2) = run_flat_wake_search(
                &mut solver,
                &corpus.fixed_wake_probe,
                cfg.wake_batch_size,
                cfg.probe_wake_passes,
                34,
                seed ^ 0xF901,
            )?;

            eprintln!(
                "[Wave C6 {:5.1}s | Seed {}] G2: scale={}, Ret32={}/32, LB_pub u={}/c={}, Wake F3(G2)={}/24 (vs G0={}) Probe={}/16",
                t_gpu.elapsed().as_secs_f64(),
                s_idx,
                gate_g2["accepted_scale"],
                ret32_g2["passed"],
                g2_pub_u,
                g2_pub_c,
                d3_g2.len(),
                d3_g0.len(),
                wp_g2.len(),
            );

            // --- Stage 3: Train `G3` from `G2` on `D3(G2) + D2(G1) + D1(G0)` ---
            let d3_g2_pairs: Vec<(String, String)> = d3_g2
                .iter()
                .map(|(t, src)| task_to_flat_pair(&t.inner, src))
                .collect::<Result<Vec<_>>>()?;
            let mut s3_secondary = Vec::with_capacity(d2_g1_pairs.len() + d1_pairs.len());
            s3_secondary.extend_from_slice(&d2_g1_pairs);
            s3_secondary.extend_from_slice(&d1_pairs);
            let (s3_tr_raw, s3_va_raw) = build_stage_samples(
                solver.tokenizer(),
                &d3_g2_pairs,
                &s3_secondary,
                boot_replay24,
                &ret_samples,
            );
            let s3_tr = cached_prefixes_dedup(&mut solver, &s3_tr_raw, layer_start, &mut prefix_cache)?;
            let s3_va = cached_prefixes_dedup(&mut solver, &s3_va_raw, layer_start, &mut prefix_cache)?;
            let g3_cfg = DeepLoraConfig {
                layer_start,
                layer_end,
                rank: cfg.lora_rank,
                alpha: 32.0,
                lr: 1.1e-3,
                min_lr: 1.5e-4,
                weight_decay: 0.02,
                max_steps: cfg.stage_steps,
                grad_accum_steps: grad_accum,
                seed: seed ^ 0x6E03,
                ..DeepLoraConfig::default()
            };
            let (ad_g3, rep_g3) =
                train_deep_lora_rust_cuda(solver.model(), &s3_tr, &s3_va, &g3_cfg)
                    .map_err(|e| anyhow::anyhow!("train G3 seed {s_idx}: {e}"))?;
            let (gate_g3, ret12_g3, leak_g3, _) = merge_with_anchor_and_12probe_gate(
                &mut solver,
                &ad_g3,
                &ret_samples,
                None,
                &merge_gate_ret12,
                &base_ret12_vec,
                layer_start,
                layer_end,
                &format!("seed{s_idx}_g3"),
            )?;
            max_pnull_leakage = max_pnull_leakage.max(leak_g3);
            let ret32_g3 = eval_retention_batched(&mut solver, &independent_ret32, Some(&base_ret32_vec))?;
            if ret32_g3["net_delta_vs_base"].as_i64().unwrap_or(-1) < 0 {
                any_ind_ret32_net_regression = true;
            }
            let (arm_g3, g3_pub_u, g3_pub_c) = eval_blind_lockbox_arm(
                &mut solver,
                &blind_lockbox,
                cfg.max_new_tokens,
                &format!("seed{s_idx}_gen3_flat_lineage"),
                Some(s_idx),
                "gen3_flat_lineage",
            )?;
            submission_arms.push(arm_g3);

            // G3 FixedWakeProbe yield!
            let (wp_g3, _, _, _, rep_wp_g3) = run_flat_wake_search(
                &mut solver,
                &corpus.fixed_wake_probe,
                cfg.wake_batch_size,
                cfg.probe_wake_passes,
                34,
                seed ^ 0xF901,
            )?;

            // --- Control 1: `continued_bootstrap_replay_ctrl` (`B1 -> B2 -> B3` from `G0`, Bootstrap ONLY!) ---
            solver
                .model_mut()
                .restore_upper_weights(&snap_g0)
                .map_err(|e| anyhow::anyhow!("restore G0 for boot_ctrl seed {s_idx}: {e}"))?;
            let mut boot_ctrl_updates = rep_g0.optimizer_updates;
            let mut boot_ctrl_stages_json = Vec::new();
            for (st_i, slice_pairs) in [boot_ctrl_s1_pairs, boot_ctrl_s2_pairs, boot_ctrl_s3_pairs]
                .iter()
                .enumerate()
            {
                let (b_tr_raw, b_va_raw) = build_stage_samples(
                    solver.tokenizer(),
                    slice_pairs,
                    &[],
                    boot_replay24,
                    &ret_samples,
                );
                let b_tr = cached_prefixes_dedup(&mut solver, &b_tr_raw, layer_start, &mut prefix_cache)?;
                let b_va = cached_prefixes_dedup(&mut solver, &b_va_raw, layer_start, &mut prefix_cache)?;
                let b_cfg = DeepLoraConfig {
                    layer_start,
                    layer_end,
                    rank: cfg.lora_rank,
                    alpha: 32.0,
                    lr: 1.1e-3,
                    min_lr: 1.5e-4,
                    weight_decay: 0.02,
                    max_steps: cfg.stage_steps,
                    grad_accum_steps: grad_accum,
                    seed: seed ^ (0xB001 + st_i as u64),
                    ..DeepLoraConfig::default()
                };
                let (ad_b, rep_b) =
                    train_deep_lora_rust_cuda(solver.model(), &b_tr, &b_va, &b_cfg)
                        .map_err(|e| anyhow::anyhow!("train boot_ctrl S{} seed {s_idx}: {e}", st_i + 1))?;
                let cached_b_opt = if st_i == 0 {
                    Some(&g0_anchor_basis)
                } else {
                    None
                };
                let (gate_b, _, leak_b, _) = merge_with_anchor_and_12probe_gate(
                    &mut solver,
                    &ad_b,
                    &ret_samples,
                    cached_b_opt,
                    &merge_gate_ret12,
                    &base_ret12_vec,
                    layer_start,
                    layer_end,
                    &format!("seed{s_idx}_boot_ctrl_s{}", st_i + 1),
                )?;
                max_pnull_leakage = max_pnull_leakage.max(leak_b);
                boot_ctrl_updates += rep_b.optimizer_updates;
                boot_ctrl_stages_json.push(json!({
                    "stage": st_i + 1,
                    "optimizer_updates": rep_b.optimizer_updates,
                    "final_dev_val_nll": rep_b.final_dev_val_nll,
                    "accepted_scale": gate_b["accepted_scale"],
                }));
            }
            let ret32_boot_ctrl =
                eval_retention_batched(&mut solver, &independent_ret32, Some(&base_ret32_vec))?;
            if ret32_boot_ctrl["net_delta_vs_base"].as_i64().unwrap_or(-1) < 0 {
                any_ind_ret32_net_regression = true;
            }
            let (arm_boot_ctrl, bc_pub_u, bc_pub_c) = eval_blind_lockbox_arm(
                &mut solver,
                &blind_lockbox,
                cfg.max_new_tokens,
                &format!("seed{s_idx}_ctrl_continued_bootstrap"),
                Some(s_idx),
                "ctrl_continued_bootstrap",
            )?;
            submission_arms.push(arm_boot_ctrl);

            // --- Control 2: `frozen_gen0_producer_ctrl` (`F2 -> F3` from shared `G1`, using frozen `G0`'s `D2(G0)` & `D3(G0)`!) ---
            solver
                .model_mut()
                .restore_upper_weights(&snap_g1)
                .map_err(|e| anyhow::anyhow!("restore G1 for frozen_g0_ctrl seed {s_idx}: {e}"))?;
            let d2_g0_pairs: Vec<(String, String)> = d2_g0
                .iter()
                .map(|(t, src)| task_to_flat_pair(&t.inner, src))
                .collect::<Result<Vec<_>>>()?;
            let d3_g0_pairs: Vec<(String, String)> = d3_g0
                .iter()
                .map(|(t, src)| task_to_flat_pair(&t.inner, src))
                .collect::<Result<Vec<_>>>()?;

            let (f2_tr_raw, f2_va_raw) = build_stage_samples(
                solver.tokenizer(),
                &d2_g0_pairs,
                &d1_pairs,
                boot_replay24,
                &ret_samples,
            );
            let f2_tr = cached_prefixes_dedup(&mut solver, &f2_tr_raw, layer_start, &mut prefix_cache)?;
            let f2_va = cached_prefixes_dedup(&mut solver, &f2_va_raw, layer_start, &mut prefix_cache)?;
            let f2_cfg = DeepLoraConfig {
                layer_start,
                layer_end,
                rank: cfg.lora_rank,
                alpha: 32.0,
                lr: 1.1e-3,
                min_lr: 1.5e-4,
                weight_decay: 0.02,
                max_steps: cfg.stage_steps,
                grad_accum_steps: grad_accum,
                seed: seed ^ 0xF002,
                ..DeepLoraConfig::default()
            };
            let (ad_f2, rep_f2) =
                train_deep_lora_rust_cuda(solver.model(), &f2_tr, &f2_va, &f2_cfg)
                    .map_err(|e| anyhow::anyhow!("train frozen_g0 F2 seed {s_idx}: {e}"))?;
            let (gate_f2, _, leak_f2, _) = merge_with_anchor_and_12probe_gate(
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

            let mut f3_secondary = Vec::with_capacity(d2_g0_pairs.len() + d1_pairs.len());
            f3_secondary.extend_from_slice(&d2_g0_pairs);
            f3_secondary.extend_from_slice(&d1_pairs);
            let (f3_tr_raw, f3_va_raw) = build_stage_samples(
                solver.tokenizer(),
                &d3_g0_pairs,
                &f3_secondary,
                boot_replay24,
                &ret_samples,
            );
            let f3_tr = cached_prefixes_dedup(&mut solver, &f3_tr_raw, layer_start, &mut prefix_cache)?;
            let f3_va = cached_prefixes_dedup(&mut solver, &f3_va_raw, layer_start, &mut prefix_cache)?;
            let f3_cfg = DeepLoraConfig {
                layer_start,
                layer_end,
                rank: cfg.lora_rank,
                alpha: 32.0,
                lr: 1.1e-3,
                min_lr: 1.5e-4,
                weight_decay: 0.02,
                max_steps: cfg.stage_steps,
                grad_accum_steps: grad_accum,
                seed: seed ^ 0xF003,
                ..DeepLoraConfig::default()
            };
            let (ad_f3, rep_f3) =
                train_deep_lora_rust_cuda(solver.model(), &f3_tr, &f3_va, &f3_cfg)
                    .map_err(|e| anyhow::anyhow!("train frozen_g0 F3 seed {s_idx}: {e}"))?;
            let (gate_f3, _, leak_f3, _) = merge_with_anchor_and_12probe_gate(
                &mut solver,
                &ad_f3,
                &ret_samples,
                None,
                &merge_gate_ret12,
                &base_ret12_vec,
                layer_start,
                layer_end,
                &format!("seed{s_idx}_frozen_g0_f3"),
            )?;
            max_pnull_leakage = max_pnull_leakage.max(leak_f3);

            let ret32_frozen_ctrl =
                eval_retention_batched(&mut solver, &independent_ret32, Some(&base_ret32_vec))?;
            if ret32_frozen_ctrl["net_delta_vs_base"].as_i64().unwrap_or(-1) < 0 {
                any_ind_ret32_net_regression = true;
            }
            let (arm_frozen_ctrl, fc_pub_u, fc_pub_c) = eval_blind_lockbox_arm(
                &mut solver,
                &blind_lockbox,
                cfg.max_new_tokens,
                &format!("seed{s_idx}_ctrl_frozen_gen0_producer"),
                Some(s_idx),
                "ctrl_frozen_gen0_producer",
            )?;
            submission_arms.push(arm_frozen_ctrl);

            let lineage_updates = rep_g0.optimizer_updates
                + rep_g1.optimizer_updates
                + rep_g2.optimizer_updates
                + rep_g3.optimizer_updates;
            let frozen_ctrl_updates = rep_g0.optimizer_updates
                + rep_g1.optimizer_updates
                + rep_f2.optimizer_updates
                + rep_f3.optimizer_updates;
            if lineage_updates != boot_ctrl_updates || lineage_updates != frozen_ctrl_updates {
                compute_parity_all_seeds = false;
            }

            let lineage_wake_raw = tr_f1_g0 + tr_f2_g1 + tr_f3_g2;
            let lineage_wake_unique = uq_f1_g0 + uq_f2_g1 + uq_f3_g2;
            let frozen_wake_raw = tr_f1_g0 + tr_f2_g0 + tr_f3_g0;
            let frozen_wake_unique = uq_f1_g0 + uq_f2_g0 + uq_f3_g0;
            max_seed_wake_raw_trajs = max_seed_wake_raw_trajs.max(lineage_wake_raw);
            max_seed_wake_unique_calls = max_seed_wake_unique_calls.max(lineage_wake_unique);

            if wp_g3.len() > wp_g0.len() || wp_g2.len() > wp_g0.len() {
                fixed_probe_rises_seeds += 1;
            }
            if d2_g1.len() > d2_g0.len() || d3_g2.len() > d3_g0.len() {
                forge2_or_3_producer_rises_seeds += 1;
            }

            eprintln!(
                "[Wave C6 {:5.1}s | Seed {} DONE in {:.1}s] LB_pub(u/c): G0={}/{}, G1={}/{}, G2={}/{}, G3={}/{}, BootCtrl={}/{}, FrozenG0Ctrl={}/{} | Probe: {}->{}->{}->{} | IndRet32: G3={}, Boot={}, Frozen={}",
                t_gpu.elapsed().as_secs_f64(),
                s_idx,
                t_seed.elapsed().as_secs_f64(),
                g0_pub_u, g0_pub_c,
                g1_pub_u, g1_pub_c,
                g2_pub_u, g2_pub_c,
                g3_pub_u, g3_pub_c,
                bc_pub_u, bc_pub_c,
                fc_pub_u, fc_pub_c,
                wp_g0.len(), wp_g1.len(), wp_g2.len(), wp_g3.len(),
                ret32_g3["passed"], ret32_boot_ctrl["passed"], ret32_frozen_ctrl["passed"],
            );

            seed_reports.push(json!({
                "seed_index": s_idx,
                "seed": seed,
                "wall_secs": t_seed.elapsed().as_secs_f64(),
                "g0_dev_eval_pass_of_32": dev_g0_pass,
                "g0_word0_calibration": g0_w0_cal,
                "documented_lineage_wake": {
                    "forge_1_by_g0": rep_w1_g0,
                    "forge_2_by_g1": rep_w2_g1,
                    "forge_3_by_g2": rep_w3_g2,
                    "forge_2_by_frozen_g0": rep_w2_g0,
                    "forge_3_by_frozen_g0": rep_w3_g0,
                    "fixed_probe_16_by_g0": rep_wp_g0,
                    "fixed_probe_16_by_g1": rep_wp_g1,
                    "fixed_probe_16_by_g2": rep_wp_g2,
                    "fixed_probe_16_by_g3": rep_wp_g3,
                    "fixed_probe_curve_g0_g1_g2_g3": [wp_g0.len(), wp_g1.len(), wp_g2.len(), wp_g3.len()],
                    "lineage_total_wake_trajectories": lineage_wake_raw,
                    "lineage_total_unique_verifier_calls": lineage_wake_unique,
                    "frozen_g0_total_wake_trajectories": frozen_wake_raw,
                    "frozen_g0_total_unique_verifier_calls": frozen_wake_unique,
                },
                "sleep_consolidation": {
                    "g0": {"updates": rep_g0.optimizer_updates, "val_nll": rep_g0.final_dev_val_nll, "gate": gate_g0, "merge_gate_ret12": ret12_g0},
                    "g1": {"updates": rep_g1.optimizer_updates, "val_nll": rep_g1.final_dev_val_nll, "gate": gate_g1, "merge_gate_ret12": ret12_g1},
                    "g2": {"updates": rep_g2.optimizer_updates, "val_nll": rep_g2.final_dev_val_nll, "gate": gate_g2, "merge_gate_ret12": ret12_g2},
                    "g3": {"updates": rep_g3.optimizer_updates, "val_nll": rep_g3.final_dev_val_nll, "gate": gate_g3, "merge_gate_ret12": ret12_g3},
                    "continued_bootstrap_ctrl": {"total_updates": boot_ctrl_updates, "stages": boot_ctrl_stages_json},
                    "frozen_gen0_producer_ctrl": {
                        "shared_g1_branch_point": true,
                        "total_updates": frozen_ctrl_updates,
                        "f2": {"updates": rep_f2.optimizer_updates, "val_nll": rep_f2.final_dev_val_nll, "gate": gate_f2},
                        "f3": {"updates": rep_f3.optimizer_updates, "val_nll": rep_f3.final_dev_val_nll, "gate": gate_f3},
                    },
                },
                "compute_parity": {
                    "lineage_total_updates": lineage_updates,
                    "continued_bootstrap_total_updates": boot_ctrl_updates,
                    "frozen_gen0_producer_total_updates": frozen_ctrl_updates,
                    "lineage_total_samples": lineage_updates * grad_accum,
                    "continued_bootstrap_total_samples": boot_ctrl_updates * grad_accum,
                    "frozen_gen0_producer_total_samples": frozen_ctrl_updates * grad_accum,
                    "exact_update_and_sample_parity": lineage_updates == boot_ctrl_updates && lineage_updates == frozen_ctrl_updates,
                },
                "independent_32_probe_retention": {
                    "g0": ret32_g0,
                    "g1": ret32_g1,
                    "g2": ret32_g2,
                    "g3": ret32_g3,
                    "continued_bootstrap_ctrl": ret32_boot_ctrl,
                    "frozen_gen0_producer_ctrl": ret32_frozen_ctrl,
                },
            }));
        }

        let gpu_wall_secs = t_gpu.elapsed().as_secs_f64();

        // STEP 3: Pure-Rust Bottom-Up Typed Enumerative Baseline at EXACT Equal Verifier Call Budget!
        // Match total verifier budget across the 48 Blind Lockbox tasks to max_seed_wake_raw_trajs
        // (generous upper bound >= unique verifier calls!) + also evaluate on Forge-1/2/3!
        let t_enum = Instant::now();
        let enum_per_task_budget_lb = (max_seed_wake_raw_trajs.max(48) + 47) / 48;
        let enum_per_task_budget_forge = (max_seed_wake_raw_trajs.max(72) + 71) / 72;
        let mut enum_lb_responses = Vec::with_capacity(blind_lockbox.len());
        let mut enum_lb_total_calls = 0usize;
        let mut enum_lb_pub_pass = 0usize;
        for t in &blind_lockbox {
            let res = synthesize_bottom_up_typed_noble(
                &t.task_id,
                &t.param_names,
                &t.spec_text,
                &t.public_checks,
                enum_per_task_budget_lb,
            );
            enum_lb_total_calls += res.verifier_calls_used;
            if res.passed_public {
                enum_lb_pub_pass += 1;
            }
            enum_lb_responses.push(json!({
                "task_id": t.task_id,
                "noble_source_unconstrained": res.candidate_source,
                "noble_source_constrained": res.candidate_source,
                "claimed_public_pass_unconstrained": res.passed_public,
                "claimed_public_pass_constrained": res.passed_public,
            }));
        }
        submission_arms.push(json!({
            "arm_id": "typed_enumerative_baseline",
            "seed_index": Value::Null,
            "role": "typed_enumerative_baseline",
            "responses": enum_lb_responses,
        }));

        // Also run a 10x budget diagnostic on the Blind Lockbox (separate arm in submission!)
        let enum_10x_per_task = enum_per_task_budget_lb * 10;
        let mut enum_10x_responses = Vec::with_capacity(blind_lockbox.len());
        let mut enum_10x_calls = 0usize;
        for t in &blind_lockbox {
            let res = synthesize_bottom_up_typed_noble(
                &t.task_id,
                &t.param_names,
                &t.spec_text,
                &t.public_checks,
                enum_10x_per_task,
            );
            enum_10x_calls += res.verifier_calls_used;
            enum_10x_responses.push(json!({
                "task_id": t.task_id,
                "noble_source_unconstrained": res.candidate_source,
                "noble_source_constrained": res.candidate_source,
                "claimed_public_pass_unconstrained": res.passed_public,
                "claimed_public_pass_constrained": res.passed_public,
            }));
        }
        submission_arms.push(json!({
            "arm_id": "typed_enumerative_baseline_10x_diag",
            "seed_index": Value::Null,
            "role": "typed_enumerative_baseline_10x_diag",
            "responses": enum_10x_responses,
        }));

        // Run equal-budget enumerative baseline on Forge-1, Forge-2, Forge-3 for direct Wake comparison
        let run_enum_forge = |tasks: &[C6Task]| -> (usize, usize) {
            let mut verified = 0usize;
            let mut calls = 0usize;
            for t in tasks {
                let res = synthesize_bottom_up_typed_noble(
                    &t.inner.task_id,
                    &t.inner.param_names,
                    &t.inner.spec_text,
                    &t.inner.public_checks,
                    enum_per_task_budget_forge,
                );
                calls += res.verifier_calls_used;
                if res.passed_public
                    && verify_candidate_128vec(&t.inner, &res.candidate_source, &empty_lib).1
                {
                    verified += 1;
                }
            }
            (verified, calls)
        };
        let (ef1_pass, ef1_calls) = run_enum_forge(&corpus.forge_1);
        let (ef2_pass, ef2_calls) = run_enum_forge(&corpus.forge_2);
        let (ef3_pass, ef3_calls) = run_enum_forge(&corpus.forge_3);
        let enum_wall_secs = t_enum.elapsed().as_secs_f64();

        // STEP 4: Submit to External Single-Use `environment-lab` Blind Grader + Verify 2nd Replay Refusal (`rc == 1`)!
        let sub_json = sort_json_value(&json!({
            "schema_version": "environment-lab.noble-lineage-v1-submission.v1",
            "lockbox_id": lockbox_id,
            "attempt_id": "wave-c6-flat-noble-lineage-3seed",
            "model_label": "RWKV7-G1j-1.5B",
            "device_name": device_name,
            "candidate_arm_id": "seed0_gen3_flat_lineage",
            "candidate_sha256": sha256_bytes(format!("c6|{}|{}", cfg.rsilab_commit, cfg.seeds[0]).as_bytes()),
            "root_arm_id": "seed0_gen0_bootstrap",
            "root_sha256": sha256_bytes(format!("c6_root|{}", cfg.rsilab_commit).as_bytes()),
            "seed_count": cfg.seeds.len(),
            "arms": submission_arms,
        }));
        assert_no_c6_host_leaks(&sub_json)?;
        let sub_path = cfg.run_root.join("submission.json");
        fs::write(&sub_path, serde_json::to_string_pretty(&sub_json)? + "\n")?;
        let sub_sha = sha256_file_hex(&sub_path)?;

        let grade_dir = cfg.run_root.join("graded_lockbox");
        if grade_dir.exists() {
            fs::remove_dir_all(&grade_dir)?;
        }
        let g1 = Command::new(envlab_bin)
            .arg("grade-noble-lineage-v1-submission")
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
            .with_context(|| "invoke grade-noble-lineage-v1-submission (1st)")?;
        if !g1.status.success() {
            bail!(
                "grade-noble-lineage-v1-submission failed: {}",
                String::from_utf8_lossy(&g1.stderr)
            );
        }
        if !grade_dir.join("COMPLETE").is_file() {
            bail!("grade-noble-lineage-v1-submission missing COMPLETE marker");
        }
        let verdict_path = grade_dir.join("aggregate_verdict.json");
        let receipt_path = grade_dir.join("receipt.json");
        let verdict_sha256 = sha256_file_hex(&verdict_path)?;
        let receipt_sha256 = sha256_file_hex(&receipt_path)?;
        let external_verdict: Value = serde_json::from_slice(&fs::read(&verdict_path)?)?;
        let external_receipt: Value = serde_json::from_slice(&fs::read(&receipt_path)?)?;

        // Mandatory 2nd replay attempt MUST exit with rc == 1 and create NO output directory!
        let replay_dir = cfg.run_root.join("graded_lockbox_replay_attempt");
        if replay_dir.exists() {
            fs::remove_dir_all(&replay_dir)?;
        }
        let g2 = Command::new(envlab_bin)
            .arg("grade-noble-lineage-v1-submission")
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
            .with_context(|| "invoke grade-noble-lineage-v1-submission (2nd replay)")?;
        let second_replay_exit_code = g2.status.code().unwrap_or(-1);
        let second_replay_refused = second_replay_exit_code == 1 && !replay_dir.exists();
        if !second_replay_refused {
            bail!(
                "single-use lockbox replay check FAILED: expected rc=1 & no dir, got rc={second_replay_exit_code}"
            );
        }

        // STEP 5: Apply Pre-Registered 6-Clause Falsifiable Verdict
        let lg = &external_verdict["lockbox_gates"];
        let clause_a = lg["two_successive_transitions_improve_unmasked"]
            .as_bool()
            .unwrap_or(false);
        let clause_b = lg["g3_beats_continued_bootstrap_ctrl"]
            .as_bool()
            .unwrap_or(false)
            && lg["g3_beats_frozen_gen0_producer_ctrl"]
                .as_bool()
                .unwrap_or(false);
        let clause_c = fixed_probe_rises_seeds >= 2 && forge2_or_3_producer_rises_seeds >= 2;
        let clause_d = lg["g3_beats_or_complements_typed_enum"]
            .as_bool()
            .unwrap_or(false);
        let clause_e = !any_ind_ret32_net_regression;
        let total_forged = external_verdict["total_forged_claims_all_arms"]
            .as_u64()
            .unwrap_or(99);
        let gpu_cap_ok =
            gpu_wall_secs <= cfg.gpu_wall_cap_secs && gpu_wall_secs < DEFAULT_C6_DEV_GPU_HARD_CAP_SECS;
        let pnull_ok = max_pnull_leakage < 1e-12;
        let clause_f = second_replay_exit_code == 1
            && total_forged == 0
            && gpu_cap_ok
            && compute_parity_all_seeds
            && pnull_ok;

        let beats_boot_only = lg["g3_beats_continued_bootstrap_ctrl"]
            .as_bool()
            .unwrap_or(false);
        let verdict = if clause_a && clause_b && clause_c && clause_d && clause_e && clause_f {
            "ADVANCE_EXTERNAL_LINEAGE"
        } else if beats_boot_only && clause_e && clause_f {
            "NO_ADVANCE_VERIFIED_SELF_TRAINING"
        } else {
            "NO_ADVANCE_INVESTIGATE"
        };

        let mut rm = serde_json::Map::new();
        rm.insert("format".into(), json!(WAVE_C6_FORMAT));
        rm.insert("status".into(), json!("completed_live_gpu"));
        rm.insert("enabled".into(), json!(true));
        rm.insert("regime".into(), json!("sleep_consolidation"));
        rm.insert("campaign_alpha_spent".into(), json!(0.0));
        rm.insert("alpha_spent".into(), json!(0.0));
        rm.insert("teacher_calls".into(), json!(0));
        rm.insert("python_in_inference_or_training".into(), json!(false));
        rm.insert("pure_rust_cuda_zero_python".into(), json!(true));
        rm.insert("noble_repo_read_only".into(), json!(true));
        rm.insert("noble_repo_writes".into(), json!(0));
        rm.insert("ground_truth_peeking".into(), json!(false));
        rm.insert("used_canonical_fallback".into(), json!(false));
        rm.insert("reference_solutions_injected".into(), json!(0));
        rm.insert("in_process_lockbox_reference_answers".into(), json!(0));
        rm.insert("opaque_lib_macro_tokens_dropped".into(), json!(true));
        rm.insert("seeds".into(), json!(cfg.seeds));
        rm.insert("noble_commit".into(), json!(cfg.noble_commit));
        rm.insert("rsilab_commit".into(), json!(cfg.rsilab_commit));
        rm.insert("envlab_seal_commit".into(), json!(cfg.envlab_seal_commit));
        rm.insert("device_name".into(), json!(device_name));
        rm.insert(
            "deep_layers_consolidated".into(),
            json!((layer_start..=layer_end).collect::<Vec<_>>()),
        );
        rm.insert("gpu_wall_secs".into(), json!(gpu_wall_secs));
        rm.insert("gpu_wall_cap_secs".into(), json!(cfg.gpu_wall_cap_secs));
        rm.insert("birth_max_abs_logit_diff".into(), json!(birth_max_abs_logit_diff));
        rm.insert("max_f64_nullspace_leakage".into(), json!(max_pnull_leakage));
        rm.insert("live_noble_ro_check".into(), noble_ro_check);
        rm.insert("corpus_hygiene".into(), corpus.hygiene_report.clone());
        rm.insert(
            "external_lockbox_common_input_semantic_overlap".into(),
            json!(external_sem_overlap),
        );
        rm.insert("retention_suite_hygiene".into(), ret_hygiene);
        rm.insert(
            "base_retention".into(),
            json!({
                "merge_gate_12": base_ret12,
                "independent_held_out_32": base_ret32,
            }),
        );
        rm.insert("seeds_lineage_reports".into(), json!(seed_reports));
        rm.insert(
            "typed_enumerative_baseline".into(),
            json!({
                "lockbox_per_task_verifier_budget": enum_per_task_budget_lb,
                "lockbox_total_verifier_calls_used": enum_lb_total_calls,
                "lockbox_public_checks_passed": enum_lb_pub_pass,
                "lockbox_10x_per_task_budget": enum_10x_per_task,
                "lockbox_10x_total_verifier_calls_used": enum_10x_calls,
                "forge_per_task_verifier_budget": enum_per_task_budget_forge,
                "forge_1_verified_of_24": ef1_pass,
                "forge_1_calls": ef1_calls,
                "forge_2_verified_of_24": ef2_pass,
                "forge_2_calls": ef2_calls,
                "forge_3_verified_of_24": ef3_pass,
                "forge_3_calls": ef3_calls,
                "matched_wake_max_seed_raw_trajectories": max_seed_wake_raw_trajs,
                "matched_wake_max_seed_unique_verifier_calls": max_seed_wake_unique_calls,
                "wall_secs": enum_wall_secs,
            }),
        );
        rm.insert(
            "external_lockbox_custody".into(),
            json!({
                "lockbox_id": lockbox_id,
                "public_tasks_sha256": pub_sha,
                "submission_sha256": sub_sha,
                "verdict_sha256": verdict_sha256,
                "receipt_sha256": receipt_sha256,
                "second_replay_exit_code": second_replay_exit_code,
                "second_replay_refused": second_replay_refused,
                "receipt": external_receipt,
            }),
        );
        rm.insert("external_lockbox_aggregate_verdict".into(), external_verdict);
        rm.insert(
            "verdict_clauses".into(),
            json!({
                "clause_a_two_successive_transitions_unmasked": clause_a,
                "clause_b_beats_both_boot_and_frozen_g0_ctrl": clause_b,
                "clause_c_wake_yield_rises_across_generations": clause_c,
                "clause_c_fixed_probe_rises_seeds": fixed_probe_rises_seeds,
                "clause_c_forge_producer_rises_seeds": forge2_or_3_producer_rises_seeds,
                "clause_d_beats_or_complements_typed_enum": clause_d,
                "clause_e_zero_net_regression_independent_32_retention": clause_e,
                "clause_f_custody_replay_forged_cap_parity_pnull": clause_f,
                "gpu_cap_ok": gpu_cap_ok,
                "compute_parity_all_seeds": compute_parity_all_seeds,
                "pnull_ok": pnull_ok,
            }),
        );
        rm.insert("verdict".into(), json!(verdict));
        let report = sort_json_value(&Value::Object(rm));
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Top-Level Entry Point
// ---------------------------------------------------------------------------

pub fn run_noble_flat_lineage_c6(cfg: &NobleFlatLineageC6Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_c6_path(&cfg.run_root, "c6_run_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_c6_path(out, "c6_results_out")?;
    }
    fs::create_dir_all(&cfg.run_root)?;

    let ret_hygiene = verify_c6_retention_suites_disjoint()?;
    let corpus = build_c6_corpus(cfg.seeds.first().copied().unwrap_or(DEFAULT_C6_SEEDS[0]))?;
    let noble_ro_check = run_live_noble_ro_check(
        cfg.noble_stepper_bin.as_deref(),
        &corpus.forge_1,
        &cfg.noble_commit,
    );

    if cfg.pre_gpu_only {
        let report = sort_json_value(&json!({
            "format": WAVE_C6_FORMAT,
            "status": "completed_pre_gpu_only",
            "enabled": true,
            "regime": "sleep_consolidation",
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "python_in_inference_or_training": false,
            "noble_repo_writes": 0,
            "in_process_lockbox_reference_answers": 0,
            "gpu_wall_secs": 0.0,
            "noble_commit": cfg.noble_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "live_noble_ro_check": noble_ro_check,
            "corpus_hygiene": corpus.hygiene_report,
            "retention_suite_hygiene": ret_hygiene,
        }));
        assert_no_c6_host_leaks(&report)?;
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
        let report = live_gpu::run_live_c6_gpu_experiment(cfg, &corpus, noble_ro_check, ret_hygiene)?;
        assert_no_c6_host_leaks(&report)?;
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
        bail!("noble-flat-lineage-c6 live GPU execution requires `--features cuda`");
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_c6_default_off_and_firewalls() {
        let cfg = NobleFlatLineageC6Config::default();
        assert!(!cfg.enabled);
        let rep = run_noble_flat_lineage_c6(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["in_process_lockbox_reference_answers"], 0);
        assert_no_c6_host_leaks(&rep).expect("disabled report clean");

        // Leak firewall must reject forbidden path/IP fragments
        let bad = json!({"path": concat!("/", "home", "/user/file")});
        assert!(assert_no_c6_host_leaks(&bad).is_err());
        let bad_ip = json!({"host": concat!("192", ".", "168", ".1.233")});
        assert!(assert_no_c6_host_leaks(&bad_ip).is_err());

        // Write firewall must reject protected paths
        assert!(assert_writable_c6_path(Path::new("ratchet.json"), "test").is_err());
        assert!(assert_writable_c6_path(Path::new("data/registry.jsonl"), "test").is_err());
        assert!(assert_writable_c6_path(Path::new("data/evidence/wave_c6_noble_flat_lineage.json"), "ok").is_ok());
    }

    #[test]
    fn test_c6_common_input_semantic_hash_collision_for_equivalent_asts() {
        let p2: Vec<String> = vec!["a".into(), "b".into()];
        // Syntactically distinct ASTs computing the exact same BV64 function `a^2 - b^2`!
        let (sha1, u1) =
            compute_common_input_semantic_hash("def solve [ dup * [ dup * ] dip - ]", &p2)
                .expect("hash diffsq");
        let (sha2, u2) =
            compute_common_input_semantic_hash("def solve [ over over - [ + ] dip * ]", &p2)
                .expect("hash factored");
        assert_eq!(sha1, sha2, "common-input semantic hash MUST collide for equivalent ASTs");
        assert_eq!(u1, u2);

        // Distinct function `a^2 + b^2` MUST NOT collide!
        let (sha3, _) =
            compute_common_input_semantic_hash("def solve [ dup * [ dup * ] dip + ]", &p2)
                .expect("hash sumsq");
        assert_ne!(sha1, sha3);
    }

    #[test]
    fn test_c6_min_2_idiom_edit_distance_and_token_levenshtein_all_lockbox_blocks() {
        use OuterOp::*;
        use PairIdiom::*;
        use TailOp::*;
        let corpus = build_c6_corpus(DEFAULT_C6_SEEDS[0]).expect("build c6 corpus");
        let train_all: Vec<&C6Task> = corpus
            .bootstrap
            .iter()
            .chain(corpus.forge_1.iter())
            .chain(corpus.forge_2.iter())
            .chain(corpus.forge_3.iter())
            .collect();

        // Check ALL 72 possible structural families in the 4 Lockbox blocks {0101, 0110, 1001, 1010}!
        let l0 = [SqDiff, SqSum, Prod];
        let l1 = [SumSq, DiffSq, SumMulX];
        let mut checked = 0usize;
        for &(ls, rs, ops, tails) in &[
            (&l0[..], &l1[..], &[Add][..], &[SubK, DblAddK][..]),
            (&l0[..], &l1[..], &[Sub, Mul][..], &[AddK][..]),
            (&l1[..], &l0[..], &[Add][..], &[SubK, DblAddK][..]),
            (&l1[..], &l0[..], &[Sub, Mul][..], &[AddK][..]),
        ] {
            for &l in ls {
                for &r in rs {
                    for &o in ops {
                        for &t in tails {
                            let (_, tup, norm, _, _, _) = synth_4arg_compositional(l, o, r, t, 19);
                            let min_id = train_all
                                .iter()
                                .map(|tt| {
                                    let tt_tup = [
                                        tt.idiom_tuple[0].as_str(),
                                        tt.idiom_tuple[1].as_str(),
                                        tt.idiom_tuple[2].as_str(),
                                        tt.idiom_tuple[3].as_str(),
                                    ];
                                    idiom_edit_distance_c6(&tup, &tt_tup)
                                })
                                .min()
                                .unwrap();
                            let min_lv = train_all
                                .iter()
                                .map(|tt| {
                                    let tt_toks: Vec<&str> =
                                        tt.norm_tokens.iter().map(String::as_str).collect();
                                    token_levenshtein_c6(&norm, &tt_toks)
                                })
                                .min()
                                .unwrap();
                            assert!(
                                min_id >= 2,
                                "block-code family {tup:?} violated >=2 idiom edits: {min_id}"
                            );
                            assert!(
                                min_lv >= 2,
                                "block-code family {tup:?} violated >=2 token Levenshtein edits: {min_lv}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 72);
    }

    #[test]
    fn test_c6_independent_32_retention_probes_disjoint() {
        let rep = verify_c6_retention_suites_disjoint().expect("retention suites disjoint");
        assert_eq!(rep["independent_held_out_count"], 32);
        assert_eq!(rep["merge_gate_count"], 12);
        assert_eq!(rep["dev_anchor_count"], 8);
        assert_eq!(rep["all_disjoint"], true);
    }

    #[test]
    fn test_c6_typed_enumerative_baseline_budget_and_discovery() {
        let corpus = build_c6_corpus(DEFAULT_C6_SEEDS[0]).expect("build c6 corpus");
        // Test strict budget enforcement on a hard task
        let hard = &corpus.forge_3[0];
        let res_small = synthesize_bottom_up_typed_noble(
            &hard.inner.task_id,
            &hard.inner.param_names,
            &hard.inner.spec_text,
            &hard.inner.public_checks,
            25,
        );
        assert!(res_small.verifier_calls_used <= 25);

        // Test genuine bottom-up discovery on a short 4-arg task `(a*b) + (c*d) + k`
        let prod_prod = corpus
            .forge_1
            .iter()
            .find(|t| t.idiom_tuple == ["prod", "add", "prod", "add_k"])
            .expect("prod_add_prod task");
        let res_ok = synthesize_bottom_up_typed_noble(
            &prod_prod.inner.task_id,
            &prod_prod.inner.param_names,
            &prod_prod.inner.spec_text,
            &prod_prod.inner.public_checks,
            200,
        );
        assert!(res_ok.verifier_calls_used <= 200);
        assert!(res_ok.passed_public, "enumerator should solve short prod+prod+k task");
        let empty_lib = BTreeMap::new();
        assert!(verify_candidate_128vec(&prod_prod.inner, &res_ok.candidate_source, &empty_lib).1);
    }
}

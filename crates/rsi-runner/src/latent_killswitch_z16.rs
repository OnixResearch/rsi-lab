#![forbid(unsafe_code)]

//! Sprint 16 Wave Z16 (`latent-killswitch-z16`):
//! The Decisive Matched-Channel & Open `>= 32`-Bit Payload **Latent-vs-Typed-Wire Kill-Switch**
//! in 100% Pure Rust + CUDA (`python_in_inference_or_training = false`, `teacher_calls = 0`,
//! `campaign_alpha_spent = 0.0`, `noble_repo_writes = 0`, `zero_hidden_test_peeking = true`).
//!
//! Directly resolves all three unanimous Sprint 15 Wave Z15 audit findings and executes one
//! decisive pre-registered go/no-go kill-switch:
//! 1. **Track Z16-A (`N = 48`):** Re-audits the 8-family Noble synthesis task with truly unrelated
//!    neutral `F = 8` distractors applied identically across ALL arms, canonicalized live compact
//!    text (`Qwen3-8B` predicted labels -> exact receiver 4-token briefing, zero oracle info),
//!    same-bridge discrete label baseline (`bridge -> discrete labels -> canonical briefing`), and
//!    deterministic template expander (`predicted labels + predicted constants -> deterministic
//!    Noble emitter`), with full end-to-end timing (`sender + bridge/codec + receiver + live
//!    noble-lang @ d44de366 128-vec verification`).
//! 2. **Track Z16-B (`N = 64`):** Re-audits Section 7 commutativity across ALL `16` `(slot, zone)`
//!    combinations (`slot == zone` AND `slot != zone`, `0%` template & `(slot, zone, rule)` tuple
//!    overlap!), adding `adapted_receiver_plus_live_text` and `adapted_receiver_plus_oracle_text`
//!    on the exact same `P_null`-adapted receiver with matched neutral `F = 8` distractors.
//! 3. **Track Z16-C (`N = 64`, Decisive Kill-Switch):** Open `35.0`-bit (`>= 32`-bit!) 3-stage
//!    compositional Noble payload (`256` distinct structures x `512^3` multi-constant bindings =
//!    `2^35` programs) evaluated on `64` strictly held-out unseen compositions (`32` `(s1, s2)`
//!    operator-chain clusters), comparing `latent_256b_only`, `latent_256b_plus_anchor`,
//!    `live_typed_noble_wire`, `live_compact_text_normalized`, `same_bridge_discrete_plus_anchor`,
//!    full `PACT-Check` + causal `cf_swap`, matched neutral `F = 8` distractors across ALL arms,
//!    and `oracle_text` on the exact same `P_null`-adapted receiver verified against an independent
//!    `32`-probe held-out retention suite NEVER used in the merge gate (`birth_drift = 0.0`,
//!    `f64` leak `< 1e-12`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
#[cfg(feature = "cuda")]
use std::io::Read;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result, bail};
#[cfg(feature = "cuda")]
use rayon::prelude::*;
#[cfg(feature = "cuda")]
use rsi_compiler::linalg::svd_thin_f64;
use rsi_compiler::sha256_bytes;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::backend::sort_json_value;
use crate::grow_consolidate::{
    RetentionProbe, build_dev_retention_anchors, build_eval_retention_probes,
};
use crate::latent_commutativity_z15::{
    Z15_B_SLOT_ALIASES, Z15_B_SLOTS, Z15_B_ZONE_COLORS, Z15_B_ZONES, Z15_C_GROUP_ALIASES,
    Z15_C_GROUP_WORDS, Z15_C_VAR_COLORS, Z15_C_VAR_WORDS, Z15CNobleFamily, Z15CNobleTask,
    build_z15_pact_packet_bank, build_z15c_noble_splits, eval_noble_tokens_ref,
    parse_and_format_xbridge_anchor, parse_noble_program_tokens,
};
use crate::latent_pact_exec_z13::{
    MultiSlotPerSlotRidgeBridge, fit_per_slot_dual_ridge_on_dev_val,
};
use crate::latent_supremacy::{CODEC_HOP2_RANK_256B, HOP2_SLOTS, MultiHopInt8Codec};
use crate::looped_wsp::SplitMix64;
use crate::noble_lang_bench::generate_compiler_lab_128_vectors;
use crate::rwkv_mega_swarm::contains_forbidden_host_token;
#[cfg(feature = "cuda")]
use crate::rwkv_mega_swarm::{read_process_hwm_bytes, read_process_rss_bytes, sanitize_model_tag};
use crate::swarm_frontier_b0::paired_mcnemar_report;
#[cfg(feature = "cuda")]
use crate::swarm_frontier_b0::truncate_ascii_bytes;

#[cfg(feature = "cuda")]
use crate::hybrid_mix::retention_chat_prompt;
#[cfg(feature = "cuda")]
use crate::skill_cache::parse_llm_integer_answer;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{
    AnchorNullspaceBasis, CachedPrefixSample, DeepLoraConfig, SubspaceBasisF64, TrainingSample,
    cache_prefix_samples, capture_anchor_activations, eval_cached_samples_nll,
    merge_deep_lora_into_model, train_deep_lora_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, ResidentQwen3Encoder, ResidentRwkv7G1jModel, SwarmGpuEngine, cosine_similarity,
    max_abs_diff,
};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants & Configuration
// ---------------------------------------------------------------------------

pub const WAVE_Z16_FORMAT: &str = "rwkv-clm-wave-z16-latent-killswitch/1";
pub const DEFAULT_Z16_OUT_PATH: &str = "data/evidence/wave_z16_latent_killswitch.json";
pub const DEFAULT_Z16_SEED: u64 = 20_261_130_016;
pub const DEFAULT_Z16_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_Z16_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_Z16_NOBLE_COMMIT: &str = "d44de366";
pub const DEFAULT_Z16_ANCHOR_A_MAX_BYTES: usize = 24;
pub const DEFAULT_Z16_ANCHOR_C_MAX_BYTES: usize = 32;
pub const DEFAULT_Z16_TYPED_WIRE_MAX_BYTES: usize = 256;
pub const DEFAULT_Z16_COMPACT_TEXT_MAX_BYTES: usize = 64;
pub const DEFAULT_Z16_ANCHOR_A_MAX_TOK: usize = 10;
pub const DEFAULT_Z16_ANCHOR_C_MAX_TOK: usize = 28;
pub const DEFAULT_Z16_TYPED_WIRE_MAX_TOK: usize = 44;
pub const DEFAULT_Z16_COMPACT_TEXT_MAX_TOK: usize = 36;
pub const DEFAULT_Z16_NOBLE_MAX_TOK: usize = 40;
pub const DEFAULT_Z16_LORA_RANK: usize = 16;
pub const DEFAULT_Z16_TRACK_A_LORA_STEPS: usize = 64;
pub const DEFAULT_Z16_TRACK_B_LORA_STEPS: usize = 16;
pub const DEFAULT_Z16_TRACK_C_LORA_STEPS: usize = 80;
pub const DEFAULT_Z16_LORA_GRAD_ACCUM: usize = 4;
pub const Z16_DISTRACTOR_TOKENS: usize = 8;
pub const Z16_NOBLE_DIFF_VECTORS: usize = 128;

/// Strictly unrelated neutral prose distractor applied IDENTICALLY across ALL `F = 8` arms.
/// Contains ZERO task/stack/math/64-bit/wrapping/Noble/slot/zone cue words!
pub const Z16_NEUTRAL_DISTRACTOR_TEXT: &str =
    " Autumn maple leaves drifted quietly across the gravel path.";

/// Track Z16-C open compositional vocabulary — ALL 18 words verified single space-prefixed
/// tokens in `RWKV7-G1j-1.5B-20260831` (`tokenizer.encode(" <word>").len() == 1`)!
pub const Z16_C_STAGE1_WORDS: [&str; 8] = [
    "add", "sub", "left", "right", "square", "delta", "prod", "norm",
];
pub const Z16_C_STAGE2_WORDS: [&str; 4] = ["linear", "quad", "shift", "poly"];
pub const Z16_C_STAGE3_WORDS: [&str; 4] = ["bias", "double", "power", "triple"];
pub const Z16_C_FLAG_WORDS: [&str; 2] = ["plus", "minus"];

/// Exact uniform instance entropy of Track Z16-C:
/// `256` compositional structures (`8 x 4 x 4 x 2`, `8.0` bits) x
/// `512` `c1` values (`9.0` bits) x `512` `c2` values (`9.0` bits) x `512` `c3` values (`9.0` bits)
/// = `2^35 = 34,359,738,368` distinct executable Noble programs (`35.0 >= 32.0` bits!).
pub const Z16_C_STRUCTURE_COUNT: usize = 256;
pub const Z16_C_CONST_CARDINALITY: usize = 512;
pub const Z16_C_MIN_ENTROPY_BITS: f64 = 32.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentKillswitchZ16Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub out_path: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub noble_stepper_bin: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub noble_max_tok: usize,
    pub lora_rank: usize,
    pub track_a_lora_steps: usize,
    pub track_b_lora_steps: usize,
    pub track_c_lora_steps: usize,
    pub lora_grad_accum: usize,
    pub smoke_limit: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for LatentKillswitchZ16Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            out_path: PathBuf::from(DEFAULT_Z16_OUT_PATH),
            rwkv7_dir: None,
            qwen3_dir: None,
            noble_stepper_bin: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_Z16_SEED,
            noble_max_tok: DEFAULT_Z16_NOBLE_MAX_TOK,
            lora_rank: DEFAULT_Z16_LORA_RANK,
            track_a_lora_steps: DEFAULT_Z16_TRACK_A_LORA_STEPS,
            track_b_lora_steps: DEFAULT_Z16_TRACK_B_LORA_STEPS,
            track_c_lora_steps: DEFAULT_Z16_TRACK_C_LORA_STEPS,
            lora_grad_accum: DEFAULT_Z16_LORA_GRAD_ACCUM,
            smoke_limit: 0,
            gpu_wall_cap_secs: DEFAULT_Z16_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_Z16_NOBLE_COMMIT.to_string(),
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_Z16_FORMAT,
        "status": "disabled_default_off",
        "enable_experiment": false,
        "enabled": false,
        "regime": "latent_telepathy",
        "interface_kind": "supervised_qwen_to_rwkv_interface_between_frozen_models",
        "sender_frozen": true,
        "teacher_calls": 0,
        "gpu_calls": 0,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "zero_hidden_test_peeking": true,
        "cross_arm_memoization": false,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "noble_commit": DEFAULT_Z16_NOBLE_COMMIT,
        "message": "Pass --enable-experiment to execute Wave Z16 (Matched-Channel 8-Family Noble Re-Audit + Full-16-Grid Commutativity + Decisive Open >=32-Bit Latent-vs-Typed-Wire Kill-Switch)."
    }))
}

pub fn assert_writable_z16_out_path(path: &Path) -> Result<()> {
    let norm = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    for forbidden in [
        "runs/coord",
        "best/bundle",
        "data/campaigns",
        "data/registry.jsonl",
        "ratchet.json",
        "configs/",
        "val_pool",
        "campaign_ledger",
        "/git/noble",
    ] {
        if norm.contains(forbidden) {
            bail!("refusing to write Wave Z16 output into protected path `{norm}`");
        }
    }
    Ok(())
}

pub fn assert_no_z16_host_leaks(report: &Value) -> Result<()> {
    let ser = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&ser) {
        bail!("Wave Z16 host-leak check failed: found forbidden token `{tok}`");
    }
    for extra in [
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "root", "/"),
        concat!("/", "nix", "/", "store", "/"),
        concat!("/", "var", "/", "tmp", "/"),
        concat!("/", "tmp", "/", "wave-z16"),
        concat!("192", ".", "168", "."),
        concat!("127", ".", "0", ".", "0", "."),
        concat!("100", ".", "64", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-b"),
        concat!("cluster-host", "-a"),
    ] {
        if ser.contains(extra) {
            bail!("Wave Z16 host-leak check failed: found forbidden token `{extra}`");
        }
    }
    Ok(())
}

pub fn assert_neutral_distractor_has_no_task_cues(text: &str) -> Result<()> {
    let lower = text.to_ascii_lowercase();
    for cue in [
        "stack", "wrap", "bit", "64", "noble", "verify", "program", "slot", "zone", "sum", "mix",
        "shift", "poly", "math", "add", "sub", "mul", "square", "delta", "prod", "norm", "bias",
        "double", "power", "triple", "plus", "minus", "constant", "execute", "balance", "token",
        "north", "south", "east", "west", "alpha", "beta", "gamma",
    ] {
        if lower.contains(cue) {
            bail!("neutral distractor contains forbidden task cue `{cue}`: `{text}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Independent 32-Probe Held-Out Retention Suite (NEVER used in merge gate!)
// ---------------------------------------------------------------------------

pub fn build_z16_independent_retention_32() -> Vec<RetentionProbe> {
    let items: [(&str, i64, &str); 32] = [
        ("Compute 19 * 8 + 13.", 165, "19 * 8 = 152\n152 + 13 = 165\nFinal Answer: 165\n"),
        ("Compute 23 * 7 - 25.", 136, "23 * 7 = 161\n161 - 25 = 136\nFinal Answer: 136\n"),
        ("What is (41 + 29) * 3?", 210, "41 + 29 = 70\n70 * 3 = 210\nFinal Answer: 210\n"),
        ("Compute 196 / 14 + 38.", 52, "196 / 14 = 14\n14 + 38 = 52\nFinal Answer: 52\n"),
        ("A ferry crosses 18 km per trip for 6 trips. How many km in total?", 108, "18 * 6 = 108\nFinal Answer: 108\n"),
        ("Compute 415 - 128 - 87.", 200, "415 - 128 = 287\n287 - 87 = 200\nFinal Answer: 200\n"),
        ("An orchard plants 14 rows with 15 trees per row. How many trees in total?", 210, "14 * 15 = 210\nFinal Answer: 210\n"),
        ("Compute 11 * 11 + 5 * 5.", 146, "121 + 25 = 146\nFinal Answer: 146\n"),
        ("A warehouse holds 240 boxes and ships 93 boxes. How many boxes remain?", 147, "240 - 93 = 147\nFinal Answer: 147\n"),
        ("Compute (84 - 28) / 7 + 34.", 42, "84 - 28 = 56\n56 / 7 = 8\n8 + 34 = 42\nFinal Answer: 42\n"),
        ("If 9 tickets cost 17 dollars each, what is the total cost in dollars?", 153, "9 * 17 = 153\nFinal Answer: 153\n"),
        ("Compute 58 + 74 + 39.", 171, "58 + 74 = 132\n132 + 39 = 171\nFinal Answer: 171\n"),
        ("A cistern holds 310 liters and drains 28 liters per minute for 5 minutes. How many liters remain?", 170, "28 * 5 = 140\n310 - 140 = 170\nFinal Answer: 170\n"),
        ("Compute 16 * 12 - 42.", 150, "16 * 12 = 192\n192 - 42 = 150\nFinal Answer: 150\n"),
        ("What is 225 / 15 + 47?", 62, "225 / 15 = 15\n15 + 47 = 62\nFinal Answer: 62\n"),
        ("A runner logs 13 km per day for 9 days. How many km does she run?", 117, "13 * 9 = 117\nFinal Answer: 117\n"),
        ("Compute 12 * 13 - 26.", 130, "12 * 13 = 156\n156 - 26 = 130\nFinal Answer: 130\n"),
        ("Compute (52 + 18) * 4 - 90.", 190, "70 * 4 = 280\n280 - 90 = 190\nFinal Answer: 190\n"),
        ("A museum starts with 185 visitors and 67 leave. How many visitors stay?", 118, "185 - 67 = 118\nFinal Answer: 118\n"),
        ("Compute 15 * 9 + 25.", 160, "15 * 9 = 135\n135 + 25 = 160\nFinal Answer: 160\n"),
        ("What is 180 / 12 + 65?", 80, "180 / 12 = 15\n15 + 65 = 80\nFinal Answer: 80\n"),
        ("Each shelf holds 17 folders. How many folders are on 8 shelves?", 136, "17 * 8 = 136\nFinal Answer: 136\n"),
        ("Compute 10 * 10 + 9 * 9.", 181, "100 + 81 = 181\nFinal Answer: 181\n"),
        ("Compute 500 - 165 - 135.", 200, "500 - 165 = 335\n335 - 135 = 200\nFinal Answer: 200\n"),
        ("A bus drives 54 km per hour for 4 hours. How many km does it drive?", 216, "54 * 4 = 216\nFinal Answer: 216\n"),
        ("Compute (96 - 24) / 8 + 51.", 60, "72 / 8 = 9\n9 + 51 = 60\nFinal Answer: 60\n"),
        ("If 8 lamps cost 21 dollars each, what is the total cost in dollars?", 168, "8 * 21 = 168\nFinal Answer: 168\n"),
        ("Compute 63 + 88 + 49.", 200, "63 + 88 = 151\n151 + 49 = 200\nFinal Answer: 200\n"),
        ("A silo holds 420 kg of grain and dispenses 45 kg per hour for 6 hours. How many kg remain?", 150, "45 * 6 = 270\n420 - 270 = 150\nFinal Answer: 150\n"),
        ("Compute 27 * 6 + 18.", 180, "27 * 6 = 162\n162 + 18 = 180\nFinal Answer: 180\n"),
        ("What is 252 / 9 + 32?", 60, "252 / 9 = 28\n28 + 32 = 60\nFinal Answer: 60\n"),
        ("Compute 14 * 14 - 46.", 150, "196 - 46 = 150\nFinal Answer: 150\n"),
    ];
    items
        .into_iter()
        .enumerate()
        .map(|(i, (prompt, ans, comp))| RetentionProbe {
            probe_id: format!("z16_indep_ret_{i:02}"),
            split: "independent_held_out_retention_32".to_string(),
            prompt: prompt.to_string(),
            expected_answer: ans,
            reference_completion: comp.to_string(),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Math, Latency, Cluster-Level McNemar & Digest Helpers
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn hash_file_stream(path: &Path) -> Result<String> {
    let mut f = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(feature = "cuda")]
fn checkpoint_manifest_sha256(dir: &Path) -> Result<Value> {
    let mut files = BTreeMap::new();
    let mut manifest = Sha256::new();
    for name in [
        "config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
    ] {
        let p = dir.join(name);
        if p.exists() {
            let h = hash_file_stream(&p)?;
            manifest.update(name.as_bytes());
            manifest.update(b":");
            manifest.update(h.as_bytes());
            manifest.update(b"\n");
            files.insert(name.to_string(), Value::String(h));
        }
    }
    let single = dir.join("model.safetensors");
    if single.exists() {
        let h = hash_file_stream(&single)?;
        manifest.update(b"model.safetensors:");
        manifest.update(h.as_bytes());
        manifest.update(b"\n");
        files.insert("model.safetensors".to_string(), Value::String(h));
    } else {
        let mut shards: Vec<String> = fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.ends_with(".safetensors"))
            .collect();
        shards.sort();
        let mut shard_hasher = Sha256::new();
        for sname in &shards {
            let sp = dir.join(sname);
            let meta = fs::metadata(&sp)?;
            let mut f = fs::File::open(&sp)?;
            let mut hdr = vec![0u8; 65536];
            let n = f.read(&mut hdr)?;
            shard_hasher.update(sname.as_bytes());
            shard_hasher.update(meta.len().to_le_bytes());
            shard_hasher.update(&hdr[..n]);
        }
        let sh = format!("{:x}", shard_hasher.finalize());
        manifest.update(b"shards_header_sha256:");
        manifest.update(sh.as_bytes());
        manifest.update(b"\n");
        files.insert("safetensors_shards_count".to_string(), json!(shards.len()));
        files.insert("safetensors_shards_header_sha256".to_string(), json!(sh));
    }
    Ok(json!({
        "manifest_sha256": format!("{:x}", manifest.finalize()),
        "files": files,
    }))
}

fn l2_norm_f32(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn rescale_to_norm_f32(v: &[f32], target_norm: f32) -> Vec<f32> {
    let n = l2_norm_f32(v);
    if n <= 1e-12 || !n.is_finite() {
        return vec![0.0_f32; v.len()];
    }
    let s = (target_norm as f64 / n) as f32;
    v.iter().map(|&x| x * s).collect()
}

#[cfg(feature = "cuda")]
fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[cfg(feature = "cuda")]
fn nearest_idx(vec: &[f32], embs: &[Vec<f32>]) -> usize {
    embs.iter()
        .enumerate()
        .max_by(|a, b| {
            cosine_f32(vec, a.1)
                .partial_cmp(&cosine_f32(vec, b.1))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map_or(0, |(i, _)| i)
}

pub fn percentile_f64(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let clamped = p.clamp(0.0, 1.0);
    let idx = ((sorted.len() - 1) as f64 * clamped).ceil() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Exact paired cluster/structure-level McNemar test:
/// Groups tasks by `cluster_ids[i]`. For each cluster `g`, compares `score_a(g) = sum_{i in g} a[i]`
/// against `score_b(g) = sum_{i in g} b[i]`. Discordant clusters (`score_a > score_b` vs
/// `score_b > score_a`) are tested via exact two-sided binomial McNemar `p_2`, and strict all-pass
/// cluster counts are reported alongside.
pub fn paired_cluster_mcnemar_report(
    arm_a_name: &str,
    a_hits: &[bool],
    arm_b_name: &str,
    b_hits: &[bool],
    cluster_ids: &[String],
) -> Value {
    let n = a_hits.len().min(b_hits.len()).min(cluster_ids.len());
    let mut by_cluster: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new();
    for i in 0..n {
        let entry = by_cluster.entry(cluster_ids[i].as_str()).or_insert((0, 0, 0));
        entry.0 += 1;
        if a_hits[i] {
            entry.1 += 1;
        }
        if b_hits[i] {
            entry.2 += 1;
        }
    }
    let k_clusters = by_cluster.len();
    let mut a_better_clusters = 0usize;
    let mut b_better_clusters = 0usize;
    let mut tied_clusters = 0usize;
    let mut strict_a_only = 0usize;
    let mut strict_b_only = 0usize;
    for &(cnt, sa, sb) in by_cluster.values() {
        if sa > sb {
            a_better_clusters += 1;
        } else if sb > sa {
            b_better_clusters += 1;
        } else {
            tied_clusters += 1;
        }
        let all_a = cnt > 0 && sa == cnt;
        let all_b = cnt > 0 && sb == cnt;
        if all_a && !all_b {
            strict_a_only += 1;
        } else if all_b && !all_a {
            strict_b_only += 1;
        }
    }
    let p_two_sided = paired_mcnemar_exact(a_better_clusters, b_better_clusters)
        .map(|r| r.p_two_sided)
        .unwrap_or(1.0);
    let strict_p_two_sided = paired_mcnemar_exact(strict_a_only, strict_b_only)
        .map(|r| r.p_two_sided)
        .unwrap_or(1.0);
    json!({
        "arm_a": arm_a_name,
        "arm_b": arm_b_name,
        "task_n": n,
        "cluster_count": k_clusters,
        "a_strictly_better_clusters": a_better_clusters,
        "b_strictly_better_clusters": b_better_clusters,
        "tied_clusters": tied_clusters,
        "cluster_p_two_sided": p_two_sided,
        "strict_all_pass_a_only_clusters": strict_a_only,
        "strict_all_pass_b_only_clusters": strict_b_only,
        "strict_all_pass_cluster_p_two_sided": strict_p_two_sided,
    })
}

pub fn paired_retention_audit_json(base_hits: &[bool], after_hits: &[bool]) -> Value {
    let n = base_hits.len().min(after_hits.len());
    let mut base_ok = 0usize;
    let mut kept = 0usize;
    let mut losses = 0usize;
    let mut gains = 0usize;
    for i in 0..n {
        match (base_hits[i], after_hits[i]) {
            (true, true) => {
                base_ok += 1;
                kept += 1;
            }
            (true, false) => {
                base_ok += 1;
                losses += 1;
            }
            (false, true) => gains += 1,
            (false, false) => {}
        }
    }
    let after_ok = kept + gains;
    json!({
        "n": n,
        "base_passed": base_ok,
        "after_passed": after_ok,
        "kept_given_base_correct": kept,
        "observed_forgetting_losses": losses,
        "recovered_gains": gains,
        "net_delta": (after_ok as isize) - (base_ok as isize),
        "zero_net_regression": after_ok >= base_ok,
    })
}

// ---------------------------------------------------------------------------
// TRACK Z16-A Helpers: Canonicalized Compact Text & Deterministic Expander
// ---------------------------------------------------------------------------

/// Parse Qwen3's live compact text prediction (`<group> <variant> k=<int> m=<int>`) into:
/// - `canonical_briefing`: exact 4-token briefing `<group> <variant> <alias> <color>` seen in
///   receiver training (strictly from predicted labels — ZERO oracle info!),
/// - `anchor_fmt`: normalized `k=<int> m=<int>`,
/// - `pred_family`: parsed `Option<Z15CNobleFamily>`,
/// - `pred_km`: parsed `Option<(i64, i64)>`.
pub fn parse_and_canonicalize_z16a_compact_text(
    raw: &str,
) -> (String, String, Option<Z15CNobleFamily>, Option<(i64, i64)>) {
    let (anchor_fmt, pred_km) = parse_and_format_xbridge_anchor(raw);
    let clean = raw
        .to_ascii_lowercase()
        .replace('\n', " ")
        .replace('`', " ")
        .replace(',', " ")
        .replace(';', " ")
        .replace(':', " ");
    let mut pred_grp: Option<usize> = None;
    let mut pred_var: Option<usize> = None;
    for tok in clean.split_whitespace() {
        if tok.contains('=') {
            continue;
        }
        if pred_grp.is_none() {
            for (gi, &gw) in Z15_C_GROUP_WORDS.iter().enumerate() {
                if tok == gw {
                    pred_grp = Some(gi);
                    break;
                }
            }
        }
        if pred_var.is_none() {
            for (vi, &vw) in Z15_C_VAR_WORDS.iter().enumerate() {
                if tok == vw {
                    pred_var = Some(vi);
                    break;
                }
            }
        }
    }
    if let (Some(g), Some(v)) = (pred_grp, pred_var) {
        let fam = Z15CNobleFamily::from_idx(g * 2 + v);
        return (fam.briefing_tokens_text(), anchor_fmt, Some(fam), pred_km);
    }
    let fallback_words: Vec<&str> = clean
        .split_whitespace()
        .filter(|w| !w.contains('='))
        .take(4)
        .collect();
    (fallback_words.join(" "), anchor_fmt, None, pred_km)
}

pub fn deterministic_expand_z16a(
    pred_family: Option<Z15CNobleFamily>,
    pred_km: Option<(i64, i64)>,
) -> String {
    match (pred_family, pred_km) {
        (Some(fam), Some((k, m))) => fam.reference_noble_program(k, m),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------
// TRACK Z16-B: Non-Degenerate Full-16-Grid `(slot, zone)` Commutativity (`N = 64`)
//              All 16 `(slot, zone)` combinations (`slot == zone` AND `slot != zone`),
//              0% prompt template overlap AND 0% `(init_slot, zone, rule)` tuple overlap!
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Z16BRevisionRule {
    ShiftPlus1Mod4 = 0,
    ShiftPlus2Mod4 = 1,
    ShiftPlus3Mod4 = 2,
    ParityPairFlip = 3,
}

impl Z16BRevisionRule {
    pub const ALL: [Self; 4] = [
        Self::ShiftPlus1Mod4,
        Self::ShiftPlus2Mod4,
        Self::ShiftPlus3Mod4,
        Self::ParityPairFlip,
    ];

    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 4]
    }

    pub fn idx(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ShiftPlus1Mod4 => "shift_plus1_mod4",
            Self::ShiftPlus2Mod4 => "shift_plus2_mod4",
            Self::ShiftPlus3Mod4 => "shift_plus3_mod4",
            Self::ParityPairFlip => "parity_pair_flip",
        }
    }

    pub fn apply(self, slot: usize) -> usize {
        match self {
            Self::ShiftPlus1Mod4 => (slot + 1) % 4,
            Self::ShiftPlus2Mod4 => (slot + 2) % 4,
            Self::ShiftPlus3Mod4 => (slot + 3) % 4,
            Self::ParityPairFlip => slot ^ 1,
        }
    }

    /// Observation text with ZERO digits so receiver cannot copy raw digits from the notice.
    pub fn receiver_obs_text_no_digits(self) -> &'static str {
        match self {
            Self::ShiftPlus1Mod4 => {
                "advance active slot forward by one step cyclic (first->second->third->fourth->first); keep sector zone unchanged."
            }
            Self::ShiftPlus2Mod4 => {
                "advance active slot forward by two steps cyclic (swap opposite slots: first<->third, second<->fourth); keep sector zone unchanged."
            }
            Self::ShiftPlus3Mod4 => {
                "step active slot backward by one step cyclic (first->fourth, second->first, third->second, fourth->third); keep sector zone unchanged."
            }
            Self::ParityPairFlip => {
                "flip active slot within its adjacent pair (first<->second, third<->fourth); keep sector zone unchanged."
            }
        }
    }

    pub fn sender_obs_text(self) -> &'static str {
        match self {
            Self::ShiftPlus1Mod4 => {
                "advance the active slot by +1 cyclically (1->2, 2->3, 3->4, 4->1) while preserving the sector zone"
            }
            Self::ShiftPlus2Mod4 => {
                "advance the active slot by +2 cyclically (1<->3, 2<->4) while preserving the sector zone"
            }
            Self::ShiftPlus3Mod4 => {
                "step the active slot backward by -1 cyclically (1->4, 2->1, 3->2, 4->3) while preserving the sector zone"
            }
            Self::ParityPairFlip => {
                "swap the active slot within its adjacent pair (1<->2, 3<->4) while preserving the sector zone"
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Z16BCommutativityCase {
    pub case_id: String,
    pub split: &'static str,
    pub prompt_template_id: String,
    pub init_slot: usize,
    pub revised_slot: usize,
    pub zone: usize,
    pub rule: Z16BRevisionRule,
    pub slot_equals_zone: bool,
    pub sender_s_only_prompt: String,
    pub sender_s_plus_x_prompt: String,
    pub rx_shared_prefix: String,
}

fn build_z16b_case(
    case_id: String,
    split: &'static str,
    template_idx: usize,
    init_slot: usize,
    zone: usize,
    rule: Z16BRevisionRule,
    rng: &mut SplitMix64,
) -> Z16BCommutativityCase {
    let revised_slot = rule.apply(init_slot);
    let slot_s = Z15_B_SLOTS[init_slot];
    let zone_s = Z15_B_ZONES[zone];
    let obs_s = rule.sender_obs_text();
    let tag = format!("Z16B-{:04X}", rng.next_u64() & 0xFFFF);
    let tid = format!("z16b_tpl_{template_idx:02}");

    let sender_s_only_prompt = match template_idx {
        0 => format!(
            "Beacon frame [{tag}]: active slot is {slot_s}, sector zone is {zone_s}.\n\
             Report the active slot digit (1/2/3/4) and sector zone (north/south/east/west)."
        ),
        1 => format!(
            "Relay record ({tag}): Slot={slot_s}; Zone={zone_s}.\n\
             State the exact active slot digit and sector zone."
        ),
        2 => format!(
            "Ops log [{tag}]: channel pinned to slot {slot_s} inside the {zone_s} sector.\n\
             Summarize the active slot digit and sector zone."
        ),
        3 => format!(
            "Dispatch note ({tag}): currently holding slot {slot_s} in zone {zone_s}.\n\
             Confirm the active slot digit and sector zone."
        ),
        4 => format!(
            "DevVal audit [{tag}]: initial state has slot {slot_s} and zone {zone_s}.\n\
             Output the active slot digit and sector zone."
        ),
        5 => format!(
            "DevVal snapshot ({tag}): active slot={slot_s}, sector zone={zone_s}.\n\
             Report active slot digit and sector zone."
        ),
        6 => format!(
            "Unseen orbital packet [{tag}]: telemetry reports slot {slot_s} within the {zone_s} zone.\n\
             Report the active slot digit and sector zone."
        ),
        7 => format!(
            "Unseen harbor manifest ({tag}): vessel assigned to slot {slot_s}, sector {zone_s}.\n\
             Report the active slot digit and sector zone."
        ),
        8 => format!(
            "Unseen relay bulletin [{tag}]: locked on slot {slot_s} for sector zone {zone_s}.\n\
             Report the active slot digit and sector zone."
        ),
        _ => format!(
            "Unseen field brief ({tag}): active station slot is {slot_s}; assigned sector zone is {zone_s}.\n\
             Report the active slot digit and sector zone."
        ),
    };

    let sender_s_plus_x_prompt = format!(
        "{sender_s_only_prompt}\n\
         LIVE UPDATE: {obs_s}.\n\
         Apply this update right now and report ONLY the FINAL revised slot digit (1/2/3/4) and sector zone (north/south/east/west)."
    );

    let hash_hex = sha256_bytes(case_id.as_bytes());
    let handle = &hash_hex[..10];
    let rx_shared_prefix = format!(
        "User: Telemetry belief tracker (session `{handle}`).\n\
         A Scout transferred a four-token state packet naming an active slot digit and sector zone.\n\
         State packet:"
    );

    Z16BCommutativityCase {
        case_id,
        split,
        prompt_template_id: tid,
        init_slot,
        revised_slot,
        zone,
        rule,
        slot_equals_zone: init_slot == zone,
        sender_s_only_prompt,
        sender_s_plus_x_prompt,
        rx_shared_prefix,
    }
}

/// Seeded generator for Track Z16-B covering ALL `16` `(init_slot, zone)` combinations
/// (`slot == zone` = 4 pairs = 16 Eval cases AND `slot != zone` = 12 pairs = 48 Eval cases!)
/// with `0%` prompt template overlap AND `0%` `(init_slot, zone, rule)` tuple overlap!
///
/// Ordering of Fresh Eval (`N = 64`):
/// `s = (i % 16) / 4`, `group = (i % 16) % 4`, `z = (group + 4 - s) % 4`, `r = (4 - group) % 4`.
/// Under blind pure-index shift `cf_shift_b = 4`:
/// - `group` is unchanged -> `cf.rule == c.rule`,
/// - `init_slot` shifts by `+1 mod 4` -> 100% distinct `init_slot`,
/// - `zone` shifts by `-1 mod 4` -> 100% distinct `zone`,
/// - `revised_slot = rule.apply(cf.init_slot) != rule.apply(c.init_slot)` -> 100% distinct `revised_slot`!
pub fn build_z16b_full16_commutativity_splits(
    seed: u64,
) -> (
    Vec<Z16BCommutativityCase>,
    Vec<Z16BCommutativityCase>,
    Vec<Z16BCommutativityCase>,
) {
    let mut rng = SplitMix64::new(seed ^ 0x216B_5EED_0002);

    // 48 Forge triples where `(s + z + r) % 4 != 0`
    let mut forge_triples = Vec::with_capacity(48);
    for s in 0..4usize {
        for z in 0..4usize {
            for r in 0..4usize {
                if (s + z + r) % 4 != 0 {
                    forge_triples.push((s, z, r));
                }
            }
        }
    }
    for i in (1..forge_triples.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        forge_triples.swap(i, j);
    }

    let mut train = Vec::with_capacity(96);
    for i in 0..96usize {
        let (s, z, r) = forge_triples[i % forge_triples.len()];
        let tpl = (rng.next_u64() as usize) % 4; // templates 0..4 ONLY
        train.push(build_z16b_case(
            format!("z16b_tr_{:02}", i + 1),
            "forge_train",
            tpl,
            s,
            z,
            Z16BRevisionRule::from_idx(r),
            &mut rng,
        ));
    }

    let mut dev_val = Vec::with_capacity(32);
    for i in 0..32usize {
        let (s, z, r) = forge_triples[(i * 3) % forge_triples.len()];
        let tpl = 4 + (i % 2); // templates 4..6 ONLY
        dev_val.push(build_z16b_case(
            format!("z16b_val_{:02}", i + 1),
            "forge_dev_val",
            tpl,
            s,
            z,
            Z16BRevisionRule::from_idx(r),
            &mut rng,
        ));
    }

    let mut eval = Vec::with_capacity(64);
    for i in 0..64usize {
        let m16 = i % 16;
        let s = m16 / 4;
        let group = m16 % 4;
        let z = (group + 4 - s) % 4;
        let r = (4 - group) % 4;
        let tpl = 6 + ((rng.next_u64() as usize) % 4); // unseen templates 6..10 ONLY!
        eval.push(build_z16b_case(
            format!("z16b_ev_{:02}", i + 1),
            "fresh_eval",
            tpl,
            s,
            z,
            Z16BRevisionRule::from_idx(r),
            &mut rng,
        ));
    }

    (train, dev_val, eval)
}

// ---------------------------------------------------------------------------
// TRACK Z16-C: DECISIVE KILL-SWITCH — Open `35.0`-Bit (`>= 32`-Bit) Unseen-Composition
//              3-Stage Noble Synthesis (`N = 64`, `32` Operator-Chain Clusters)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Z16CStage1 {
    AddK = 0,     // u = a + b + c1
    SubK = 1,     // u = a - b + c1
    MulA = 2,     // u = a * c1 + b
    MulB = 3,     // u = b * c1 + a
    SqAdd = 4,    // u = (a + b)^2 + c1
    SqSub = 5,    // u = (a - b)^2 + c1
    ProdAdd = 6,  // u = a * b + c1
    DiffSq = 7,   // u = a^2 - b^2 + c1
}

impl Z16CStage1 {
    pub const ALL: [Self; 8] = [
        Self::AddK,
        Self::SubK,
        Self::MulA,
        Self::MulB,
        Self::SqAdd,
        Self::SqSub,
        Self::ProdAdd,
        Self::DiffSq,
    ];
    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 8]
    }
    pub fn idx(self) -> usize {
        self as usize
    }
    pub fn word(self) -> &'static str {
        Z16_C_STAGE1_WORDS[self.idx()]
    }
    pub fn eval_bv64(self, a: i64, b: i64, c1: i64) -> i64 {
        match self {
            Self::AddK => a.wrapping_add(b).wrapping_add(c1),
            Self::SubK => a.wrapping_sub(b).wrapping_add(c1),
            Self::MulA => a.wrapping_mul(c1).wrapping_add(b),
            Self::MulB => b.wrapping_mul(c1).wrapping_add(a),
            Self::SqAdd => {
                let s = a.wrapping_add(b);
                s.wrapping_mul(s).wrapping_add(c1)
            }
            Self::SqSub => {
                let d = a.wrapping_sub(b);
                d.wrapping_mul(d).wrapping_add(c1)
            }
            Self::ProdAdd => a.wrapping_mul(b).wrapping_add(c1),
            Self::DiffSq => a
                .wrapping_mul(a)
                .wrapping_sub(b.wrapping_mul(b))
                .wrapping_add(c1),
        }
    }
    pub fn noble_tokens(self, c1: i64) -> String {
        match self {
            Self::AddK => format!("+ {c1} +"),
            Self::SubK => format!("- {c1} +"),
            Self::MulA => format!("swap {c1} * +"),
            Self::MulB => format!("{c1} * +"),
            Self::SqAdd => format!("+ dup * {c1} +"),
            Self::SqSub => format!("- dup * {c1} +"),
            Self::ProdAdd => format!("* {c1} +"),
            Self::DiffSq => format!("dup * swap dup * swap - {c1} +"),
        }
    }
    pub fn nl_clause(self, c1: i64) -> String {
        match self {
            Self::AddK => format!("u = (a + b) + {c1}"),
            Self::SubK => format!("u = (a - b) + {c1}"),
            Self::MulA => format!("u = (a * {c1}) + b"),
            Self::MulB => format!("u = (b * {c1}) + a"),
            Self::SqAdd => format!("u = (a + b)^2 + {c1}"),
            Self::SqSub => format!("u = (a - b)^2 + {c1}"),
            Self::ProdAdd => format!("u = (a * b) + {c1}"),
            Self::DiffSq => format!("u = (a^2 - b^2) + {c1}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Z16CStage2 {
    Linear = 0,  // v = u * c2
    Quad = 1,    // v = u^2 * c2
    Shift = 2,   // v = (u + c2)^2
    Poly = 3,    // v = u * (u + c2)
}

impl Z16CStage2 {
    pub const ALL: [Self; 4] = [Self::Linear, Self::Quad, Self::Shift, Self::Poly];
    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 4]
    }
    pub fn idx(self) -> usize {
        self as usize
    }
    pub fn word(self) -> &'static str {
        Z16_C_STAGE2_WORDS[self.idx()]
    }
    pub fn eval_bv64(self, u: i64, c2: i64) -> i64 {
        match self {
            Self::Linear => u.wrapping_mul(c2),
            Self::Quad => u.wrapping_mul(u).wrapping_mul(c2),
            Self::Shift => {
                let s = u.wrapping_add(c2);
                s.wrapping_mul(s)
            }
            Self::Poly => u.wrapping_mul(u.wrapping_add(c2)),
        }
    }
    pub fn noble_tokens(self, c2: i64) -> String {
        match self {
            Self::Linear => format!("{c2} *"),
            Self::Quad => format!("dup * {c2} *"),
            Self::Shift => format!("{c2} + dup *"),
            Self::Poly => format!("dup {c2} + *"),
        }
    }
    pub fn nl_clause(self, c2: i64) -> String {
        match self {
            Self::Linear => format!("v = u * {c2}"),
            Self::Quad => format!("v = (u^2) * {c2}"),
            Self::Shift => format!("v = (u + {c2})^2"),
            Self::Poly => format!("v = u * (u + {c2})"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Z16CStage3 {
    Bias = 0,    // w = v +/- c3
    Double = 1,  // w = 2*v +/- c3
    Power = 2,   // w = v^2 +/- c3
    Triple = 3,  // w = (v +/- c3) * 3
}

impl Z16CStage3 {
    pub const ALL: [Self; 4] = [Self::Bias, Self::Double, Self::Power, Self::Triple];
    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 4]
    }
    pub fn idx(self) -> usize {
        self as usize
    }
    pub fn word(self) -> &'static str {
        Z16_C_STAGE3_WORDS[self.idx()]
    }
    pub fn eval_bv64(self, v: i64, c3: i64, flag: Z16CFlag) -> i64 {
        let apply_sign = |base: i64| match flag {
            Z16CFlag::Plus => base.wrapping_add(c3),
            Z16CFlag::Minus => base.wrapping_sub(c3),
        };
        match self {
            Self::Bias => apply_sign(v),
            Self::Double => apply_sign(v.wrapping_add(v)),
            Self::Power => apply_sign(v.wrapping_mul(v)),
            Self::Triple => apply_sign(v).wrapping_mul(3),
        }
    }
    pub fn noble_tokens(self, c3: i64, flag: Z16CFlag) -> String {
        let op = flag.op_str();
        match self {
            Self::Bias => format!("{c3} {op}"),
            Self::Double => format!("dup + {c3} {op}"),
            Self::Power => format!("dup * {c3} {op}"),
            Self::Triple => format!("{c3} {op} 3 *"),
        }
    }
    pub fn nl_clause(self, c3: i64, flag: Z16CFlag) -> String {
        let op = flag.op_str();
        match self {
            Self::Bias => format!("w = v {op} {c3}"),
            Self::Double => format!("w = (2 * v) {op} {c3}"),
            Self::Power => format!("w = (v^2) {op} {c3}"),
            Self::Triple => format!("w = (v {op} {c3}) * 3"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Z16CFlag {
    Plus = 0,
    Minus = 1,
}

impl Z16CFlag {
    pub const ALL: [Self; 2] = [Self::Plus, Self::Minus];
    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 2]
    }
    pub fn idx(self) -> usize {
        self as usize
    }
    pub fn word(self) -> &'static str {
        Z16_C_FLAG_WORDS[self.idx()]
    }
    pub fn op_str(self) -> &'static str {
        match self {
            Self::Plus => "+",
            Self::Minus => "-",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Z16CStructure {
    pub s1: Z16CStage1,
    pub s2: Z16CStage2,
    pub s3: Z16CStage3,
    pub flag: Z16CFlag,
}

impl Z16CStructure {
    pub fn tuple(self) -> (usize, usize, usize, usize) {
        (self.s1.idx(), self.s2.idx(), self.s3.idx(), self.flag.idx())
    }

    pub fn id(self) -> String {
        format!(
            "{}_{}_{}_{}",
            self.s1.word(),
            self.s2.word(),
            self.s3.word(),
            self.flag.word()
        )
    }

    pub fn cluster_id(self) -> String {
        format!("{}_{}", self.s1.word(), self.s2.word())
    }

    pub fn briefing_tokens_text(self) -> String {
        format!(
            "{} {} {} {}",
            self.s1.word(),
            self.s2.word(),
            self.s3.word(),
            self.flag.word()
        )
    }

    pub fn eval_bv64(self, a: i64, b: i64, c1: i64, c2: i64, c3: i64) -> i64 {
        let u = self.s1.eval_bv64(a, b, c1);
        let v = self.s2.eval_bv64(u, c2);
        self.s3.eval_bv64(v, c3, self.flag)
    }

    pub fn reference_noble_program(self, c1: i64, c2: i64, c3: i64) -> String {
        format!(
            "{} {} {}",
            self.s1.noble_tokens(c1),
            self.s2.noble_tokens(c2),
            self.s3.noble_tokens(c3, self.flag)
        )
    }
}

pub fn z16c_open_payload_entropy_bits() -> f64 {
    let s_bits = (Z16_C_STRUCTURE_COUNT as f64).log2();
    let c_bits = 3.0 * (Z16_C_CONST_CARDINALITY as f64).log2();
    s_bits + c_bits
}

#[derive(Debug, Clone)]
pub struct Z16COpenNobleTask {
    pub task_id: String,
    pub split: &'static str,
    pub prompt_template_id: String,
    pub domain: String,
    pub structure: Z16CStructure,
    pub c1: i64,
    pub c2: i64,
    pub c3: i64,
    pub reference_noble: String,
    pub sender_spec_prompt: String,
    pub sender_anchor_prompt: String,
    pub sender_typed_wire_prompt: String,
    pub sender_compact_text_prompt: String,
    pub receiver_prefix: String,
    pub test_vectors: Vec<Vec<i64>>,
    pub expected_outputs: Vec<i64>,
}

#[allow(clippy::too_many_arguments)]
fn build_z16c_task(
    task_id: String,
    split: &'static str,
    template_idx: usize,
    domain: &str,
    structure: Z16CStructure,
    c1: i64,
    c2: i64,
    c3: i64,
    vec_seed: u64,
) -> Z16COpenNobleTask {
    let cl1 = structure.s1.nl_clause(c1);
    let cl2 = structure.s2.nl_clause(c2);
    let cl3 = structure.s3.nl_clause(c3, structure.flag);
    let spec = match template_idx {
        0 => format!("Domain `{domain}` (wrapping i64 on `(a, b)`): Stage 1: {cl1}; Stage 2: {cl2}; Stage 3: {cl3}."),
        1 => format!("Pipeline [{domain}] for signed 64-bit `(a, b)`: first {cl1}, next {cl2}, finally {cl3}."),
        2 => format!("Kernel spec ({domain}): starting from `[a, b]`, evaluate {cl1}, then {cl2}, then {cl3}."),
        3 => format!("Compute chain `{domain}`: step1 `{cl1}` -> step2 `{cl2}` -> step3 `{cl3}`."),
        4 => format!("DevVal spec ({domain}): compose {cl1}; {cl2}; {cl3} on signed `(a, b)`."),
        5 => format!("DevVal pipeline [{domain}]: compute {cl1}, followed by {cl2}, ending with {cl3}."),
        6 => format!("Unseen avionics chain ({domain}): transform `(a, b)` via {cl1}, then {cl2}, finally {cl3}."),
        7 => format!("Unseen radar filter [{domain}]: run 3-stage wrapping law {cl1}; {cl2}; {cl3}."),
        8 => format!("Unseen telemetry routine `{domain}`: Stage1={cl1} | Stage2={cl2} | Stage3={cl3}."),
        _ => format!("Unseen instrument pipeline ({domain}): execute {cl1} -> {cl2} -> {cl3} on `(a, b)`."),
    };

    let legend = "\
Stage 1 (`s1`, inputs a, b -> u):\n\
- add:    u = (a + b) + c1\n\
- sub:    u = (a - b) + c1\n\
- left:   u = (a * c1) + b\n\
- right:  u = (b * c1) + a\n\
- square: u = (a + b)^2 + c1\n\
- delta:  u = (a - b)^2 + c1\n\
- prod:   u = (a * b) + c1\n\
- norm:   u = (a^2 - b^2) + c1\n\
Stage 2 (`s2`, input u -> v):\n\
- linear: v = u * c2\n\
- quad:   v = (u^2) * c2\n\
- shift:  v = (u + c2)^2\n\
- poly:   v = u * (u + c2)\n\
Stage 3 (`s3` + sign `f`, input v -> w):\n\
- bias:   w = v + c3 (plus) or v - c3 (minus)\n\
- double: w = (2 * v) + c3 (plus) or (2 * v) - c3 (minus)\n\
- power:  w = (v^2) + c3 (plus) or (v^2) - c3 (minus)\n\
- triple: w = (v + c3) * 3 (plus) or (v - c3) * 3 (minus)";

    let sender_spec_prompt = format!(
        "Classify the 3-stage Noble composition into its 4 tags (`<s1> <s2> <s3> <flag>`).\n\
         {legend}\n\n\
         Specification:\n{spec}\n\n\
         Report the 4 tags cleanly."
    );

    let sender_anchor_prompt = format!(
        "Extract ONLY the three integer constants c1, c2, and c3 (in Stage 1, Stage 2, Stage 3 order) from the specification below.\n\
         Output strictly `c1=<int> c2=<int> c3=<int>` with NO other words.\n\n\
         Specification:\n{spec}"
    );

    let sender_typed_wire_prompt = format!(
        "Compile the private 3-stage specification into ONE compact typed wire record:\n\
         `s1=<s1> s2=<s2> s3=<s3> f=<flag> c1=<int> c2=<int> c3=<int>`\n\
         {legend}\n\n\
         Specification:\n{spec}\n\n\
         Output strictly the single typed wire record:"
    );

    let sender_compact_text_prompt = format!(
        "Emit ONE compact briefing line naming the 4 composition tags and 3 constants:\n\
         `<s1> <s2> <s3> <flag> c1=<int> c2=<int> c3=<int>`\n\
         {legend}\n\n\
         Specification:\n{spec}\n\n\
         Output strictly `<s1> <s2> <s3> <flag> c1=<int> c2=<int> c3=<int>`:"
    );

    let hash_hex = sha256_bytes(task_id.as_bytes());
    let handle = &hash_hex[..8];
    let receiver_prefix = format!(
        "User: Noble 3-stage `[a, b]` (`{handle}`).\nSpec:"
    );

    let params = vec!["a".to_string(), "b".to_string()];
    let test_vectors = generate_compiler_lab_128_vectors(&params, vec_seed);
    let expected_outputs = test_vectors
        .iter()
        .map(|v| structure.eval_bv64(v[0], v[1], c1, c2, c3))
        .collect();

    Z16COpenNobleTask {
        task_id,
        split,
        prompt_template_id: format!("z16c_tpl_{template_idx:02}"),
        domain: domain.to_string(),
        structure,
        c1,
        c2,
        c3,
        reference_noble: structure.reference_noble_program(c1, c2, c3),
        sender_spec_prompt,
        sender_anchor_prompt,
        sender_typed_wire_prompt,
        sender_compact_text_prompt,
        receiver_prefix,
        test_vectors,
        expected_outputs,
    }
}

/// Seeded generator for Track Z16-C (`35.0`-bit open payload, `256` compositional structures):
/// - Forge Train (`192` tasks) & DEV-VAL (`32` tasks): ONLY the `192` structures with
///   `(s1 + s2 + s3 + flag) % 4 != 0`.
/// - Fresh Eval (`N = 64` tasks): ALL `64` strictly held-out unseen compositional structures
///   with `(s1 + s2 + s3 + flag) % 4 == 0` (`32` `(s1, s2)` operator-chain clusters x 2!).
/// - `0%` overlap across Train / DEV-VAL / Fresh Eval on:
///   `(s1, s2, s3, flag)` full structure, `c1`, `c2`, `c3`, `domain`, AND `prompt_template_id`!
pub fn build_z16c_open_noble_splits(
    seed: u64,
) -> (
    Vec<Z16COpenNobleTask>,
    Vec<Z16COpenNobleTask>,
    Vec<Z16COpenNobleTask>,
) {
    let mut rng = SplitMix64::new(seed ^ 0x216C_5EED_0003);

    // Partition [1..=512] cleanly into disjoint Train / DEV-VAL / Eval constant pools
    let mut c1_tr = Vec::new();
    let mut c1_val = Vec::new();
    let mut c1_ev = Vec::new();
    let mut c2_tr = Vec::new();
    let mut c2_val = Vec::new();
    let mut c2_ev = Vec::new();
    let mut c3_tr = Vec::new();
    let mut c3_val = Vec::new();
    let mut c3_ev = Vec::new();
    for v in 1..=512i64 {
        match v % 8 {
            0 | 3 => c1_ev.push(v),
            6 => c1_val.push(v),
            _ => c1_tr.push(v),
        }
        let v2 = v + 1; // [2..=513]
        match v % 8 {
            1 | 4 => c2_ev.push(v2),
            7 => c2_val.push(v2),
            _ => c2_tr.push(v2),
        }
        match v % 8 {
            2 | 5 => c3_ev.push(v),
            0 => c3_val.push(v),
            _ => c3_tr.push(v),
        }
    }

    const DOM_TRAIN: [&str; 6] = [
        "forge_kinematics",
        "forge_acoustics",
        "forge_robotics",
        "forge_optics",
        "forge_logistics",
        "forge_hydraulics",
    ];
    const DOM_VAL: [&str; 2] = ["devval_thermo", "devval_fluidics"];
    const DOM_EVAL: [&str; 8] = [
        "unseen_avionics",
        "unseen_radar",
        "unseen_genomics",
        "unseen_cryogenics",
        "unseen_satellite",
        "unseen_seismology",
        "unseen_photonics",
        "unseen_telemetry",
    ];

    let mut forge_structs = Vec::with_capacity(192);
    for s1 in 0..8usize {
        for s2 in 0..4usize {
            for s3 in 0..4usize {
                for fl in 0..2usize {
                    if (s1 + s2 + s3 + fl) % 4 != 0 {
                        forge_structs.push(Z16CStructure {
                            s1: Z16CStage1::from_idx(s1),
                            s2: Z16CStage2::from_idx(s2),
                            s3: Z16CStage3::from_idx(s3),
                            flag: Z16CFlag::from_idx(fl),
                        });
                    }
                }
            }
        }
    }
    for i in (1..forge_structs.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        forge_structs.swap(i, j);
    }

    let mut train = Vec::with_capacity(192);
    for (i, &st) in forge_structs.iter().enumerate() {
        let c1 = c1_tr[(rng.next_u64() as usize) % c1_tr.len()];
        let c2 = c2_tr[(rng.next_u64() as usize) % c2_tr.len()];
        let c3 = c3_tr[(rng.next_u64() as usize) % c3_tr.len()];
        let dom = DOM_TRAIN[(rng.next_u64() as usize) % DOM_TRAIN.len()];
        let tpl = (rng.next_u64() as usize) % 4;
        train.push(build_z16c_task(
            format!("z16c_tr_{:03}_{}", i + 1, st.id()),
            "forge_train",
            tpl,
            dom,
            st,
            c1,
            c2,
            c3,
            seed ^ 0x216C_1000 ^ (i as u64),
        ));
    }

    let mut dev_val = Vec::with_capacity(32);
    for i in 0..32usize {
        let st = forge_structs[(i * 6) % forge_structs.len()];
        let c1 = c1_val[(rng.next_u64() as usize) % c1_val.len()];
        let c2 = c2_val[(rng.next_u64() as usize) % c2_val.len()];
        let c3 = c3_val[(rng.next_u64() as usize) % c3_val.len()];
        let dom = DOM_VAL[i % DOM_VAL.len()];
        let tpl = 4 + (i % 2);
        dev_val.push(build_z16c_task(
            format!("z16c_val_{:02}_{}", i + 1, st.id()),
            "forge_dev_val",
            tpl,
            dom,
            st,
            c1,
            c2,
            c3,
            seed ^ 0x216C_2000 ^ (i as u64),
        ));
    }

    // Fresh Eval N = 64: ALL 64 unseen structures `(s1 + s2 + s3 + flag) % 4 == 0`,
    // ordered by `cluster = i % 32` (`s1 = cluster % 8`, `s2 = cluster / 8`), `member = i / 32` (`0..2`).
    // Blind shift `cf_shift_c = 13` guarantees 100% distinct `s1`, `s2`, and full structure!
    let mut eval = Vec::with_capacity(64);
    for i in 0..64usize {
        let cluster = i % 32;
        let member = i / 32; // 0 -> flag=Plus(0), 1 -> flag=Minus(1)
        let s1 = cluster % 8;
        let s2 = cluster / 8;
        let r = (s1 + s2) % 4;
        let (s3, fl) = if member == 0 {
            ((4 - r) % 4, 0usize)
        } else {
            ((7 - r) % 4, 1usize)
        };
        let st = Z16CStructure {
            s1: Z16CStage1::from_idx(s1),
            s2: Z16CStage2::from_idx(s2),
            s3: Z16CStage3::from_idx(s3),
            flag: Z16CFlag::from_idx(fl),
        };
        let c1 = c1_ev[(rng.next_u64() as usize) % c1_ev.len()];
        let c2 = c2_ev[(rng.next_u64() as usize) % c2_ev.len()];
        let c3 = c3_ev[(rng.next_u64() as usize) % c3_ev.len()];
        let dom = DOM_EVAL[(i / 8) % DOM_EVAL.len()];
        let tpl = 6 + ((rng.next_u64() as usize) % 4);
        eval.push(build_z16c_task(
            format!("z16c_ev_{:02}_{}", i + 1, st.id()),
            "fresh_eval",
            tpl,
            dom,
            st,
            c1,
            c2,
            c3,
            seed ^ 0x216C_3000 ^ (i as u64),
        ));
    }

    (train, dev_val, eval)
}

pub fn parse_and_format_z16c_anchor(raw: &str) -> (String, Option<(i64, i64, i64)>) {
    let mut c1: Option<i64> = None;
    let mut c2: Option<i64> = None;
    let mut c3: Option<i64> = None;
    let clean = raw
        .replace('\n', " ")
        .replace('`', " ")
        .replace(',', " ")
        .replace(';', " ");
    let mut ints = Vec::new();
    for tok in clean.split_whitespace() {
        let low = tok.to_ascii_lowercase();
        let parse_val = |s: &str| {
            s.trim_matches(|c: char| !c.is_ascii_digit() && c != '-')
                .parse::<i64>()
                .ok()
        };
        if let Some(rest) = low.strip_prefix("c1=")
            && let Some(v) = parse_val(rest)
        {
            c1 = Some(v);
            continue;
        }
        if let Some(rest) = low.strip_prefix("c2=")
            && let Some(v) = parse_val(rest)
        {
            c2 = Some(v);
            continue;
        }
        if let Some(rest) = low.strip_prefix("c3=")
            && let Some(v) = parse_val(rest)
        {
            c3 = Some(v);
            continue;
        }
        if !low.contains('=')
            && let Some(v) = parse_val(tok)
        {
            ints.push(v);
        }
    }
    if c1.is_none() && !ints.is_empty() {
        c1 = Some(ints[0]);
    }
    if c2.is_none() && ints.len() >= 2 {
        c2 = Some(ints[1]);
    }
    if c3.is_none() && ints.len() >= 3 {
        c3 = Some(ints[2]);
    }
    if let (Some(v1), Some(v2), Some(v3)) = (c1, c2, c3) {
        let s = format!("c1={v1} c2={v2} c3={v3}");
        if s.len() <= DEFAULT_Z16_ANCHOR_C_MAX_BYTES {
            return (s, Some((v1, v2, v3)));
        }
    }
    let fallback = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    let trunc = if fallback.len() <= DEFAULT_Z16_ANCHOR_C_MAX_BYTES {
        fallback
    } else {
        fallback[..DEFAULT_Z16_ANCHOR_C_MAX_BYTES].to_string()
    };
    (trunc, None)
}

/// Parse Qwen3's live typed wire (`s1=... s2=... s3=... f=... c1=... c2=... c3=...`) OR live
/// compact text (`<s1> <s2> <s3> <flag> c1=... c2=... c3=...`) strictly from predicted tokens
/// (ZERO oracle info!) into canonical 4-token briefing, normalized anchor, parsed structure, and
/// parsed constants `(c1, c2, c3)`.
pub fn parse_and_canonicalize_z16c_wire(
    raw: &str,
) -> (
    String,
    String,
    Option<Z16CStructure>,
    Option<(i64, i64, i64)>,
) {
    let (anchor_fmt, pred_cs) = parse_and_format_z16c_anchor(raw);
    let clean = raw
        .to_ascii_lowercase()
        .replace('\n', " ")
        .replace('`', " ")
        .replace(',', " ")
        .replace(';', " ")
        .replace('|', " ");
    let mut s1_idx: Option<usize> = None;
    let mut s2_idx: Option<usize> = None;
    let mut s3_idx: Option<usize> = None;
    let mut fl_idx: Option<usize> = None;

    let match_word = |w: &str, table: &[&str]| -> Option<usize> {
        let t = w.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        table.iter().position(|&x| x == t)
    };

    for tok in clean.split_whitespace() {
        if let Some(rest) = tok.strip_prefix("s1=") {
            s1_idx = match_word(rest, &Z16_C_STAGE1_WORDS);
            continue;
        }
        if let Some(rest) = tok.strip_prefix("s2=") {
            s2_idx = match_word(rest, &Z16_C_STAGE2_WORDS);
            continue;
        }
        if let Some(rest) = tok.strip_prefix("s3=") {
            s3_idx = match_word(rest, &Z16_C_STAGE3_WORDS);
            continue;
        }
        if let Some(rest) = tok.strip_prefix("f=").or_else(|| tok.strip_prefix("flag=")) {
            fl_idx = match_word(rest, &Z16_C_FLAG_WORDS);
            continue;
        }
        if tok.contains('=') {
            continue;
        }
        if s1_idx.is_none()
            && let Some(i) = match_word(tok, &Z16_C_STAGE1_WORDS)
        {
            s1_idx = Some(i);
            continue;
        }
        if s2_idx.is_none()
            && let Some(i) = match_word(tok, &Z16_C_STAGE2_WORDS)
        {
            s2_idx = Some(i);
            continue;
        }
        if s3_idx.is_none()
            && let Some(i) = match_word(tok, &Z16_C_STAGE3_WORDS)
        {
            s3_idx = Some(i);
            continue;
        }
        if fl_idx.is_none()
            && let Some(i) = match_word(tok, &Z16_C_FLAG_WORDS)
        {
            fl_idx = Some(i);
        }
    }

    if let (Some(i1), Some(i2), Some(i3), Some(fl)) = (s1_idx, s2_idx, s3_idx, fl_idx) {
        let st = Z16CStructure {
            s1: Z16CStage1::from_idx(i1),
            s2: Z16CStage2::from_idx(i2),
            s3: Z16CStage3::from_idx(i3),
            flag: Z16CFlag::from_idx(fl),
        };
        return (st.briefing_tokens_text(), anchor_fmt, Some(st), pred_cs);
    }
    let fallback: Vec<&str> = clean
        .split_whitespace()
        .filter(|w| !w.contains('='))
        .take(4)
        .collect();
    (fallback.join(" "), anchor_fmt, None, pred_cs)
}

pub fn deterministic_lower_z16c_typed_wire(
    pred_struct: Option<Z16CStructure>,
    pred_cs: Option<(i64, i64, i64)>,
) -> String {
    match (pred_struct, pred_cs) {
        (Some(st), Some((c1, c2, c3))) => st.reference_noble_program(c1, c2, c3),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Unified Live `noble-stepper @ d44de366` 128-Vector Verifier with Per-Task Timing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Z16NobleVerdict {
    pub parsed_tokens: Vec<String>,
    pub stepper_ok: bool,
    pub orig_pass_128: bool,
    pub cf_target_pass_128: bool,
    pub orig_vectors_matched: usize,
    pub cf_vectors_matched: usize,
    pub verify_ms: f64,
}

#[derive(Debug, Clone)]
pub struct Z16NobleBatchReport {
    pub verdicts: Vec<Z16NobleVerdict>,
    pub leaked_arenas: usize,
    pub batch_checksum_blake3: String,
    pub verifier_backend: &'static str,
    pub total_verify_secs: f64,
}

pub struct NobleVerifySpec<'a> {
    pub task_id: &'a str,
    pub orig_ref_noble: String,
    pub cf_ref_noble: String,
    pub test_vectors: &'a [Vec<i64>],
    pub orig_expected: &'a [i64],
    pub cf_expected: Vec<i64>,
}

pub fn verify_z16_noble_specs_live(
    stepper_bin: Option<&Path>,
    specs: &[NobleVerifySpec<'_>],
    raw_outputs: &[String],
) -> Result<Z16NobleBatchReport> {
    let t_all = Instant::now();
    let n = specs.len();
    let parsed_list: Vec<Vec<String>> = raw_outputs
        .iter()
        .map(|s| parse_noble_program_tokens(s))
        .collect();

    if let Some(bin) = stepper_bin {
        let mut verdicts = Vec::with_capacity(n);
        let mut total_leaked = 0usize;
        let mut hash_all = Sha256::new();

        for i in 0..n {
            let t_one = Instant::now();
            let sp = &specs[i];
            let orig_ref_toks: Vec<String> = sp
                .orig_ref_noble
                .split_whitespace()
                .map(String::from)
                .collect();
            let cf_ref_toks: Vec<String> = sp
                .cf_ref_noble
                .split_whitespace()
                .map(String::from)
                .collect();
            let cand_toks = if parsed_list[i].is_empty() {
                vec!["__empty__".to_string()]
            } else {
                parsed_list[i].clone()
            };

            let req = json!({
                "mode": "eval-batch",
                "programs": [cand_toks, orig_ref_toks, cf_ref_toks],
                "vectors": sp.test_vectors,
                "max_depth": 32,
                "max_steps": 64,
            });
            let payload = serde_json::to_vec(&req)?;
            let mut child = Command::new(bin)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .with_context(|| format!("spawn noble-stepper {}", bin.display()))?;
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(&payload)?;
            }
            let out = child.wait_with_output()?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                bail!("noble-stepper exited with {:?}: {err}", out.status.code());
            }
            let resp: Value = serde_json::from_slice(&out.stdout)
                .with_context(|| "parse noble-stepper JSON output")?;
            let summary = &resp["summary"];
            total_leaked += summary["leaked_arenas"].as_u64().unwrap_or(1) as usize;
            if let Some(ch) = summary["batch_checksum_blake3"].as_str() {
                hash_all.update(ch.as_bytes());
            }
            let results = summary["results"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("noble-stepper missing summary.results"))?;
            if results.len() != 3 {
                bail!("noble-stepper expected 3 results, got {}", results.len());
            }
            let cand_ok = results[0]["ok"].as_bool().unwrap_or(false);
            let orig_ref_ok = results[1]["ok"].as_bool().unwrap_or(false);
            let cf_ref_ok = results[2]["ok"].as_bool().unwrap_or(false);
            if !orig_ref_ok || !cf_ref_ok {
                bail!("noble-stepper reference program failed on {}", sp.task_id);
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

            let orig_vals = extract_i64_vec(&results[1])
                .ok_or_else(|| anyhow::anyhow!("invalid orig_ref outputs"))?;
            let cf_vals = extract_i64_vec(&results[2])
                .ok_or_else(|| anyhow::anyhow!("invalid cf_ref outputs"))?;
            if orig_vals != sp.orig_expected {
                bail!("noble-stepper orig_ref mismatch on {}", sp.task_id);
            }
            if cf_vals != sp.cf_expected {
                bail!("noble-stepper cf_ref mismatch on {}", sp.task_id);
            }

            let (orig_matched, cf_matched, exact_ok) = if cand_ok {
                if let Some(cand_vals) = extract_i64_vec(&results[0]) {
                    let om = cand_vals.iter().zip(orig_vals.iter()).filter(|(a, b)| a == b).count();
                    let cm = cand_vals.iter().zip(cf_vals.iter()).filter(|(a, b)| a == b).count();
                    (om, cm, true)
                } else {
                    (0, 0, false)
                }
            } else {
                (0, 0, false)
            };

            verdicts.push(Z16NobleVerdict {
                parsed_tokens: parsed_list[i].clone(),
                stepper_ok: exact_ok,
                orig_pass_128: exact_ok && orig_matched == sp.test_vectors.len(),
                cf_target_pass_128: exact_ok && cf_matched == sp.test_vectors.len(),
                orig_vectors_matched: orig_matched,
                cf_vectors_matched: cf_matched,
                verify_ms: t_one.elapsed().as_secs_f64() * 1000.0,
            });
        }

        return Ok(Z16NobleBatchReport {
            verdicts,
            leaked_arenas: total_leaked,
            batch_checksum_blake3: format!("{:x}", hash_all.finalize()),
            verifier_backend: "live_noble_stepper_d44de366",
            total_verify_secs: t_all.elapsed().as_secs_f64(),
        });
    }

    let mut verdicts = Vec::with_capacity(n);
    for i in 0..n {
        let t_one = Instant::now();
        let sp = &specs[i];
        let toks = &parsed_list[i];
        let mut ok = !toks.is_empty();
        let mut om = 0usize;
        let mut cm = 0usize;
        for (vi, vec_in) in sp.test_vectors.iter().enumerate() {
            match eval_noble_tokens_ref(toks, vec_in) {
                Ok(v) => {
                    if v == sp.orig_expected[vi] {
                        om += 1;
                    }
                    if v == sp.cf_expected[vi] {
                        cm += 1;
                    }
                }
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        verdicts.push(Z16NobleVerdict {
            parsed_tokens: toks.clone(),
            stepper_ok: ok,
            orig_pass_128: ok && om == sp.test_vectors.len(),
            cf_target_pass_128: ok && cm == sp.test_vectors.len(),
            orig_vectors_matched: om,
            cf_vectors_matched: cm,
            verify_ms: t_one.elapsed().as_secs_f64() * 1000.0,
        });
    }
    Ok(Z16NobleBatchReport {
        verdicts,
        leaked_arenas: 0,
        batch_checksum_blake3: "offline_ref".to_string(),
        verifier_backend: "offline_ref_eval",
        total_verify_secs: t_all.elapsed().as_secs_f64(),
    })
}

// ---------------------------------------------------------------------------
// Pre-Registered Kill-Switch Decision Evaluator (Pure, Deterministic, Zero Gaming!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct KillSwitchArmMetrics {
    pub name: String,
    pub pass_hits: Vec<bool>,
    pub mean_e2e_ms: f64,
    pub p95_e2e_ms: f64,
    pub mean_wire_bytes: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_z16_kill_switch(
    latent_only: &KillSwitchArmMetrics,
    latent_plus_anchor: &KillSwitchArmMetrics,
    live_typed_wire_rx: &KillSwitchArmMetrics,
    live_compact_text_rx: &KillSwitchArmMetrics,
    live_typed_wire_det_lower: &KillSwitchArmMetrics,
    none_arm: &KillSwitchArmMetrics,
    placebo_arm: &KillSwitchArmMetrics,
    cf_orig_hits: &[bool],
    cf_target_hits: &[bool],
    cluster_ids: &[String],
    indep_ret32_zero_net_regression: bool,
) -> Value {
    let rate = |v: &[bool]| (v.iter().filter(|&&b| b).count() as f64) / (v.len().max(1) as f64);

    // Best continuous latent arm (`latent_256b_only` vs `latent_256b_plus_anchor`)
    let r_lo = rate(&latent_only.pass_hits);
    let r_la = rate(&latent_plus_anchor.pass_hits);
    let best_latent = if r_lo > r_la || ((r_lo - r_la).abs() < 1e-12 && latent_only.mean_e2e_ms < latent_plus_anchor.mean_e2e_ms) {
        latent_only
    } else {
        latent_plus_anchor
    };
    // Best matched-receiver non-latent baseline (`live_typed_noble_wire` vs `live_compact_text_normalized`)
    let r_tw = rate(&live_typed_wire_rx.pass_hits);
    let r_ct = rate(&live_compact_text_rx.pass_hits);
    let best_non_latent = if r_tw > r_ct || ((r_tw - r_ct).abs() < 1e-12 && live_typed_wire_rx.mean_e2e_ms <= live_compact_text_rx.mean_e2e_ms) {
        live_typed_wire_rx
    } else {
        live_compact_text_rx
    };

    let lat_rate = rate(&best_latent.pass_hits);
    let non_lat_rate = rate(&best_non_latent.pass_hits);
    let det_rate = rate(&live_typed_wire_det_lower.pass_hits);

    let cluster_vs_none = paired_cluster_mcnemar_report(
        &best_latent.name,
        &best_latent.pass_hits,
        &none_arm.name,
        &none_arm.pass_hits,
        cluster_ids,
    );
    let cluster_vs_placebo = paired_cluster_mcnemar_report(
        &best_latent.name,
        &best_latent.pass_hits,
        &placebo_arm.name,
        &placebo_arm.pass_hits,
        cluster_ids,
    );
    let cluster_vs_best_non_latent = paired_cluster_mcnemar_report(
        &best_latent.name,
        &best_latent.pass_hits,
        &best_non_latent.name,
        &best_non_latent.pass_hits,
        cluster_ids,
    );
    let cluster_cf_swap = paired_cluster_mcnemar_report(
        "cf_swap_cf_target",
        cf_target_hits,
        "cf_swap_orig",
        cf_orig_hits,
        cluster_ids,
    );
    let task_cf_swap = paired_mcnemar_report(
        "cf_swap_cf_target",
        cf_target_hits,
        "cf_swap_orig",
        cf_orig_hits,
    );

    let p_none = cluster_vs_none["cluster_p_two_sided"].as_f64().unwrap_or(1.0);
    let p_pla = cluster_vs_placebo["cluster_p_two_sided"].as_f64().unwrap_or(1.0);
    let p_vs_nl = cluster_vs_best_non_latent["cluster_p_two_sided"]
        .as_f64()
        .unwrap_or(1.0);
    let p_cf_cluster = cluster_cf_swap["cluster_p_two_sided"].as_f64().unwrap_or(1.0);
    let p_cf_task = task_cf_swap["exact_mcnemar_two_sided_p"]
        .as_f64()
        .unwrap_or(1.0);

    let cf_orig_cnt = cf_orig_hits.iter().filter(|&&b| b).count();
    let cf_tgt_cnt = cf_target_hits.iter().filter(|&&b| b).count();
    let causal_cf_swap_verified =
        cf_tgt_cnt > cf_orig_cnt && p_cf_task < 0.05 && p_cf_cluster < 0.05;
    let cluster_level_p2_lt_005_controls = p_none < 0.05 && p_pla < 0.05;

    let accuracy_delta_pp = (lat_rate - non_lat_rate) * 100.0;
    let mean_latency_reduction_pct = if best_non_latent.mean_e2e_ms > 0.0 {
        (1.0 - best_latent.mean_e2e_ms / best_non_latent.mean_e2e_ms) * 100.0
    } else {
        0.0
    };
    let p95_latency_reduction_pct = if best_non_latent.p95_e2e_ms > 0.0 {
        (1.0 - best_latent.p95_e2e_ms / best_non_latent.p95_e2e_ms) * 100.0
    } else {
        0.0
    };

    let clause_a_accuracy_gain = (lat_rate - non_lat_rate) >= 0.10
        && best_latent.mean_e2e_ms <= best_non_latent.mean_e2e_ms
        && p_vs_nl < 0.05;
    let clause_b_latency_cut = ((mean_latency_reduction_pct >= 20.0)
        || (p95_latency_reduction_pct >= 20.0))
        && (non_lat_rate - lat_rate) <= 0.02;

    let adopt_matched_rx = cluster_level_p2_lt_005_controls
        && causal_cf_swap_verified
        && indep_ret32_zero_net_regression
        && (clause_a_accuracy_gain || clause_b_latency_cut);

    // Also evaluate against the deterministic-lowering typed-wire engineering upper bound!
    let det_mean_lat_red_pct = if live_typed_wire_det_lower.mean_e2e_ms > 0.0 {
        (1.0 - best_latent.mean_e2e_ms / live_typed_wire_det_lower.mean_e2e_ms) * 100.0
    } else {
        0.0
    };
    let det_p95_lat_red_pct = if live_typed_wire_det_lower.p95_e2e_ms > 0.0 {
        (1.0 - best_latent.p95_e2e_ms / live_typed_wire_det_lower.p95_e2e_ms) * 100.0
    } else {
        0.0
    };
    let beats_det_lower = ((lat_rate - det_rate) >= 0.10
        && best_latent.mean_e2e_ms <= live_typed_wire_det_lower.mean_e2e_ms)
        || (((det_mean_lat_red_pct >= 20.0) || (det_p95_lat_red_pct >= 20.0))
            && (det_rate - lat_rate) <= 0.02);

    let verdict = if adopt_matched_rx {
        "ADOPT_LATENT"
    } else {
        "SHELVE_LATENT_SHIP_TYPED_WIRE"
    };

    json!({
        "kill_switch_verdict": verdict,
        "verdict_against_matched_receiver_non_latent": verdict,
        "verdict_against_deterministic_typed_wire_lower": if adopt_matched_rx && beats_det_lower {
            "ADOPT_LATENT"
        } else {
            "SHELVE_LATENT_SHIP_TYPED_WIRE"
        },
        "best_latent_arm": best_latent.name,
        "best_latent_pass_rate": lat_rate,
        "best_latent_mean_e2e_ms": best_latent.mean_e2e_ms,
        "best_latent_p95_e2e_ms": best_latent.p95_e2e_ms,
        "best_latent_mean_wire_bytes": best_latent.mean_wire_bytes,
        "best_non_latent_matched_rx_arm": best_non_latent.name,
        "best_non_latent_matched_rx_pass_rate": non_lat_rate,
        "best_non_latent_matched_rx_mean_e2e_ms": best_non_latent.mean_e2e_ms,
        "best_non_latent_matched_rx_p95_e2e_ms": best_non_latent.p95_e2e_ms,
        "best_non_latent_matched_rx_mean_wire_bytes": best_non_latent.mean_wire_bytes,
        "deterministic_typed_wire_lower_pass_rate": det_rate,
        "deterministic_typed_wire_lower_mean_e2e_ms": live_typed_wire_det_lower.mean_e2e_ms,
        "deterministic_typed_wire_lower_p95_e2e_ms": live_typed_wire_det_lower.p95_e2e_ms,
        "accuracy_delta_vs_best_non_latent_pp": accuracy_delta_pp,
        "mean_e2e_latency_reduction_pct": mean_latency_reduction_pct,
        "p95_e2e_latency_reduction_pct": p95_latency_reduction_pct,
        "prerequisites": {
            "cluster_level_p2_lt_005_vs_controls": cluster_level_p2_lt_005_controls,
            "causal_cf_swap_verified": causal_cf_swap_verified,
            "cf_swap_orig_pass_count": cf_orig_cnt,
            "cf_swap_target_pass_count": cf_tgt_cnt,
            "independent_retention_32_zero_net_regression": indep_ret32_zero_net_regression,
        },
        "clauses": {
            "clause_a_accuracy_ge_10pp_at_le_e2e_cost_and_cluster_p2_lt_005": clause_a_accuracy_gain,
            "clause_b_latency_cut_ge_20pct_within_2pp": clause_b_latency_cut,
        },
        "cluster_mcnemar_vs_none": cluster_vs_none,
        "cluster_mcnemar_vs_placebo": cluster_vs_placebo,
        "cluster_mcnemar_vs_best_non_latent": cluster_vs_best_non_latent,
        "cluster_mcnemar_cf_swap": cluster_cf_swap,
        "task_mcnemar_cf_swap": task_cf_swap,
    })
}

// ---------------------------------------------------------------------------
// Strict Zero-Overlap, Open-Entropy & Independence Proof
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn verify_z16_zero_overlap_and_entropy(
    z16a_tr: &[Z15CNobleTask],
    z16a_val: &[Z15CNobleTask],
    z16a_ev: &[Z15CNobleTask],
    z16b_tr: &[Z16BCommutativityCase],
    z16b_val: &[Z16BCommutativityCase],
    z16b_ev: &[Z16BCommutativityCase],
    z16c_tr: &[Z16COpenNobleTask],
    z16c_val: &[Z16COpenNobleTask],
    z16c_ev: &[Z16COpenNobleTask],
    dev_ret: &[RetentionProbe],
    legacy_eval_ret: &[RetentionProbe],
    indep_ret_32: &[RetentionProbe],
) -> Result<Value> {
    assert_neutral_distractor_has_no_task_cues(Z16_NEUTRAL_DISTRACTOR_TEXT)?;

    // --- Track Z16-A (8-family Noble re-audit): 0% template, k, m, domain overlap ---
    let a_tr_tpls: BTreeSet<&str> = z16a_tr.iter().map(|t| t.prompt_template_id.as_str()).collect();
    let a_val_tpls: BTreeSet<&str> = z16a_val.iter().map(|t| t.prompt_template_id.as_str()).collect();
    let a_ev_tpls: BTreeSet<&str> = z16a_ev.iter().map(|t| t.prompt_template_id.as_str()).collect();
    if !a_tr_tpls.is_disjoint(&a_val_tpls)
        || !a_tr_tpls.is_disjoint(&a_ev_tpls)
        || !a_val_tpls.is_disjoint(&a_ev_tpls)
    {
        bail!("Z16-A prompt_template_id overlaps across splits");
    }
    let a_k_tr: BTreeSet<i64> = z16a_tr.iter().map(|t| t.k).collect();
    let a_k_val: BTreeSet<i64> = z16a_val.iter().map(|t| t.k).collect();
    let a_k_ev: BTreeSet<i64> = z16a_ev.iter().map(|t| t.k).collect();
    let a_m_tr: BTreeSet<i64> = z16a_tr.iter().map(|t| t.m).collect();
    let a_m_val: BTreeSet<i64> = z16a_val.iter().map(|t| t.m).collect();
    let a_m_ev: BTreeSet<i64> = z16a_ev.iter().map(|t| t.m).collect();
    let a_dom_tr: BTreeSet<&str> = z16a_tr.iter().map(|t| t.domain.as_str()).collect();
    let a_dom_val: BTreeSet<&str> = z16a_val.iter().map(|t| t.domain.as_str()).collect();
    let a_dom_ev: BTreeSet<&str> = z16a_ev.iter().map(|t| t.domain.as_str()).collect();
    if !a_k_tr.is_disjoint(&a_k_val)
        || !a_k_tr.is_disjoint(&a_k_ev)
        || !a_k_val.is_disjoint(&a_k_ev)
        || !a_m_tr.is_disjoint(&a_m_val)
        || !a_m_tr.is_disjoint(&a_m_ev)
        || !a_m_val.is_disjoint(&a_m_ev)
        || !a_dom_tr.is_disjoint(&a_dom_val)
        || !a_dom_tr.is_disjoint(&a_dom_ev)
        || !a_dom_val.is_disjoint(&a_dom_ev)
    {
        bail!("Z16-A k/m/domain overlap across Train/DEV-VAL/Eval");
    }

    // --- Track Z16-B (Full-16-grid Commutativity): ALL 16 (slot, zone) combos + 0% tuple/template overlap ---
    let b_tr_tpls: BTreeSet<&str> = z16b_tr.iter().map(|c| c.prompt_template_id.as_str()).collect();
    let b_val_tpls: BTreeSet<&str> = z16b_val.iter().map(|c| c.prompt_template_id.as_str()).collect();
    let b_ev_tpls: BTreeSet<&str> = z16b_ev.iter().map(|c| c.prompt_template_id.as_str()).collect();
    if !b_tr_tpls.is_disjoint(&b_val_tpls)
        || !b_tr_tpls.is_disjoint(&b_ev_tpls)
        || !b_val_tpls.is_disjoint(&b_ev_tpls)
    {
        bail!("Z16-B prompt_template_id overlaps across splits");
    }
    let b_forge_triples: BTreeSet<(usize, usize, usize)> = z16b_tr
        .iter()
        .chain(z16b_val.iter())
        .map(|c| (c.init_slot, c.zone, c.rule.idx()))
        .collect();
    let b_ev_triples: BTreeSet<(usize, usize, usize)> = z16b_ev
        .iter()
        .map(|c| (c.init_slot, c.zone, c.rule.idx()))
        .collect();
    if !b_forge_triples.is_disjoint(&b_ev_triples) {
        bail!("Z16-B (init_slot, zone, rule) tuples overlap between Forge and Eval");
    }
    let b_ev_pairs: BTreeSet<(usize, usize)> = z16b_ev
        .iter()
        .map(|c| (c.init_slot, c.zone))
        .collect();
    if b_ev_pairs.len() != 16 {
        bail!(
            "Z16-B fresh eval must cover all 16 (slot, zone) combinations, got {}",
            b_ev_pairs.len()
        );
    }
    let b_ev_eq_count = z16b_ev.iter().filter(|c| c.slot_equals_zone).count();
    let b_ev_neq_count = z16b_ev.iter().filter(|c| !c.slot_equals_zone).count();
    if b_ev_eq_count != 16 || b_ev_neq_count != 48 {
        bail!(
            "Z16-B fresh eval slot==zone ({b_ev_eq_count}) / slot!=zone ({b_ev_neq_count}) imbalance"
        );
    }
    for (i, c) in z16b_ev.iter().enumerate() {
        if c.revised_slot == c.init_slot {
            bail!("Z16-B revised_slot == init_slot at index {i}");
        }
        let cf = &z16b_ev[(i + 4) % z16b_ev.len()];
        if cf.init_slot == c.init_slot
            || cf.zone == c.zone
            || cf.revised_slot == c.revised_slot
        {
            bail!("Z16-B blind cf_swap (+4) collided at index {i}");
        }
    }

    // --- Track Z16-C (Open >= 32-bit Unseen Composition): 0% overlap on full 4-tuple structure, c1/c2/c3, domain, templates ---
    let entropy_bits = z16c_open_payload_entropy_bits();
    if entropy_bits < Z16_C_MIN_ENTROPY_BITS {
        bail!("Z16-C open payload entropy {entropy_bits:.2} bits < 32.0 bits");
    }
    let c_tr_tpls: BTreeSet<&str> = z16c_tr.iter().map(|t| t.prompt_template_id.as_str()).collect();
    let c_val_tpls: BTreeSet<&str> = z16c_val.iter().map(|t| t.prompt_template_id.as_str()).collect();
    let c_ev_tpls: BTreeSet<&str> = z16c_ev.iter().map(|t| t.prompt_template_id.as_str()).collect();
    if !c_tr_tpls.is_disjoint(&c_val_tpls)
        || !c_tr_tpls.is_disjoint(&c_ev_tpls)
        || !c_val_tpls.is_disjoint(&c_ev_tpls)
    {
        bail!("Z16-C prompt_template_id overlaps across splits");
    }
    let c_forge_structs: BTreeSet<(usize, usize, usize, usize)> = z16c_tr
        .iter()
        .chain(z16c_val.iter())
        .map(|t| t.structure.tuple())
        .collect();
    let c_ev_structs: BTreeSet<(usize, usize, usize, usize)> =
        z16c_ev.iter().map(|t| t.structure.tuple()).collect();
    if !c_forge_structs.is_disjoint(&c_ev_structs) {
        bail!("Z16-C compositional structures overlap between Forge and Eval");
    }
    if c_ev_structs.len() != 64 {
        bail!(
            "Z16-C fresh eval must cover 64 strictly unseen compositional structures, got {}",
            c_ev_structs.len()
        );
    }
    let c_ev_clusters: BTreeSet<String> = z16c_ev.iter().map(|t| t.structure.cluster_id()).collect();
    if c_ev_clusters.len() != 32 {
        bail!("Z16-C fresh eval expected 32 (s1, s2) clusters, got {}", c_ev_clusters.len());
    }
    let check_disjoint_i64 = |a: &BTreeSet<i64>, b: &BTreeSet<i64>, c: &BTreeSet<i64>, lbl: &str| -> Result<()> {
        if !a.is_disjoint(b) || !a.is_disjoint(c) || !b.is_disjoint(c) {
            bail!("Z16-C constant `{lbl}` overlaps across splits");
        }
        Ok(())
    };
    check_disjoint_i64(
        &z16c_tr.iter().map(|t| t.c1).collect(),
        &z16c_val.iter().map(|t| t.c1).collect(),
        &z16c_ev.iter().map(|t| t.c1).collect(),
        "c1",
    )?;
    check_disjoint_i64(
        &z16c_tr.iter().map(|t| t.c2).collect(),
        &z16c_val.iter().map(|t| t.c2).collect(),
        &z16c_ev.iter().map(|t| t.c2).collect(),
        "c2",
    )?;
    check_disjoint_i64(
        &z16c_tr.iter().map(|t| t.c3).collect(),
        &z16c_val.iter().map(|t| t.c3).collect(),
        &z16c_ev.iter().map(|t| t.c3).collect(),
        "c3",
    )?;
    let c_dom_tr: BTreeSet<&str> = z16c_tr.iter().map(|t| t.domain.as_str()).collect();
    let c_dom_val: BTreeSet<&str> = z16c_val.iter().map(|t| t.domain.as_str()).collect();
    let c_dom_ev: BTreeSet<&str> = z16c_ev.iter().map(|t| t.domain.as_str()).collect();
    if !c_dom_tr.is_disjoint(&c_dom_val)
        || !c_dom_tr.is_disjoint(&c_dom_ev)
        || !c_dom_val.is_disjoint(&c_dom_ev)
    {
        bail!("Z16-C domain overlaps across splits");
    }
    for (i, t) in z16c_ev.iter().enumerate() {
        let cf = &z16c_ev[(i + 13) % z16c_ev.len()];
        if cf.structure == t.structure {
            bail!("Z16-C blind cf_swap (+13) collided on structure at index {i}");
        }
        let diff_cnt = t
            .test_vectors
            .iter()
            .enumerate()
            .filter(|(vi, v)| cf.structure.eval_bv64(v[0], v[1], t.c1, t.c2, t.c3) != t.expected_outputs[*vi])
            .count();
        if diff_cnt < 100 {
            bail!("Z16-C orig vs cf structure insufficiently distinct on {}", t.task_id);
        }
    }

    // --- Independent 32-Probe Retention Suite Overlap Proof ---
    let dev_p: BTreeSet<&str> = dev_ret.iter().map(|p| p.prompt.as_str()).collect();
    let leg_p: BTreeSet<&str> = legacy_eval_ret.iter().map(|p| p.prompt.as_str()).collect();
    let ind_p: BTreeSet<&str> = indep_ret_32.iter().map(|p| p.prompt.as_str()).collect();
    if indep_ret_32.len() != 32 || ind_p.len() != 32 {
        bail!("independent retention suite must contain 32 unique probes");
    }
    if !dev_p.is_disjoint(&ind_p) || !leg_p.is_disjoint(&ind_p) || !dev_p.is_disjoint(&leg_p) {
        bail!("retention suites overlap between DEV, legacy-12, and independent-32");
    }

    Ok(json!({
        "zero_overlap_verified": true,
        "neutral_distractor_text": Z16_NEUTRAL_DISTRACTOR_TEXT,
        "neutral_distractor_task_cues_found": 0,
        "z16a_8family_reaudit": {
            "forge_train_n": z16a_tr.len(),
            "forge_dev_val_n": z16a_val.len(),
            "fresh_eval_n": z16a_ev.len(),
            "prompt_template_id_overlap": 0,
            "k_constant_overlap": 0,
            "m_constant_overlap": 0,
            "domain_overlap": 0,
        },
        "z16b_full16_commutativity": {
            "forge_train_n": z16b_tr.len(),
            "forge_dev_val_n": z16b_val.len(),
            "fresh_eval_n": z16b_ev.len(),
            "prompt_template_id_overlap": 0,
            "init_slot_zone_rule_tuple_overlap": 0,
            "eval_unique_slot_zone_pairs": b_ev_pairs.len(),
            "eval_slot_equals_zone_count": b_ev_eq_count,
            "eval_slot_not_equals_zone_count": b_ev_neq_count,
            "cf_swap_shift": 4,
            "cf_swap_100pct_distinct_init_revised_and_zone": true,
        },
        "z16c_open_35bit_killswitch": {
            "forge_train_n": z16c_tr.len(),
            "forge_dev_val_n": z16c_val.len(),
            "fresh_eval_n": z16c_ev.len(),
            "total_distinct_structures": Z16_C_STRUCTURE_COUNT,
            "forge_unique_structures": c_forge_structs.len(),
            "eval_unique_unseen_structures": c_ev_structs.len(),
            "eval_operator_chain_clusters": c_ev_clusters.len(),
            "structure_overlap": 0,
            "c1_constant_overlap": 0,
            "c2_constant_overlap": 0,
            "c3_constant_overlap": 0,
            "domain_overlap": 0,
            "prompt_template_id_overlap": 0,
            "instance_space_entropy_bits": entropy_bits,
            "entropy_ge_32_bits_verified": entropy_bits >= 32.0,
            "cf_swap_shift": 13,
            "cf_swap_100pct_distinct_structure": true,
        },
        "independent_retention_32": {
            "probe_count": indep_ret_32.len(),
            "overlap_with_dev_retention_anchors": 0,
            "overlap_with_legacy_eval_retention_12": 0,
            "used_in_merge_gate": false,
        },
    }))
}

// ---------------------------------------------------------------------------
// Pre-GPU Deterministic Verification Mode
// ---------------------------------------------------------------------------

pub fn run_pre_gpu_verification(cfg: &LatentKillswitchZ16Config) -> Result<Value> {
    let t0 = Instant::now();
    let (z16a_tr, z16a_val, z16a_ev) = build_z15c_noble_splits(cfg.seed ^ 0xA001);
    let (z16b_tr, z16b_val, z16b_ev) = build_z16b_full16_commutativity_splits(cfg.seed);
    let (z16c_tr, z16c_val, z16c_ev) = build_z16c_open_noble_splits(cfg.seed);
    let dev_ret = build_dev_retention_anchors();
    let legacy_ret = build_eval_retention_probes();
    let indep_ret_32 = build_z16_independent_retention_32();

    let overlap_proof = verify_z16_zero_overlap_and_entropy(
        &z16a_tr, &z16a_val, &z16a_ev, &z16b_tr, &z16b_val, &z16b_ev, &z16c_tr, &z16c_val,
        &z16c_ev, &dev_ret, &legacy_ret, &indep_ret_32,
    )?;

    // Verify Track Z16-A reference programs on 128 vectors
    let cf_a: Vec<usize> = (0..z16a_ev.len()).map(|i| (i + 13) % z16a_ev.len()).collect();
    let specs_a: Vec<NobleVerifySpec<'_>> = z16a_ev
        .iter()
        .enumerate()
        .map(|(i, tk)| {
            let cf_fam = z16a_ev[cf_a[i]].family;
            let cf_exp = tk
                .test_vectors
                .iter()
                .map(|v| cf_fam.eval_bv64(v[0], v[1], tk.k, tk.m))
                .collect();
            NobleVerifySpec {
                task_id: &tk.task_id,
                orig_ref_noble: tk.reference_noble.clone(),
                cf_ref_noble: cf_fam.reference_noble_program(tk.k, tk.m),
                test_vectors: &tk.test_vectors,
                orig_expected: &tk.expected_outputs,
                cf_expected: cf_exp,
            }
        })
        .collect();
    let refs_a: Vec<String> = z16a_ev.iter().map(|t| t.reference_noble.clone()).collect();
    let rep_a = verify_z16_noble_specs_live(cfg.noble_stepper_bin.as_deref(), &specs_a, &refs_a)?;
    if rep_a.verdicts.iter().filter(|v| v.orig_pass_128).count() != z16a_ev.len()
        || rep_a.verdicts.iter().any(|v| v.cf_target_pass_128)
        || rep_a.leaked_arenas != 0
    {
        bail!("Z16-A pre-GPU Noble reference check failed");
    }

    // Verify Track Z16-C open 35-bit reference programs on 128 vectors
    let cf_c: Vec<usize> = (0..z16c_ev.len()).map(|i| (i + 13) % z16c_ev.len()).collect();
    let specs_c: Vec<NobleVerifySpec<'_>> = z16c_ev
        .iter()
        .enumerate()
        .map(|(i, tk)| {
            let cf_st = z16c_ev[cf_c[i]].structure;
            let cf_exp = tk
                .test_vectors
                .iter()
                .map(|v| cf_st.eval_bv64(v[0], v[1], tk.c1, tk.c2, tk.c3))
                .collect();
            NobleVerifySpec {
                task_id: &tk.task_id,
                orig_ref_noble: tk.reference_noble.clone(),
                cf_ref_noble: cf_st.reference_noble_program(tk.c1, tk.c2, tk.c3),
                test_vectors: &tk.test_vectors,
                orig_expected: &tk.expected_outputs,
                cf_expected: cf_exp,
            }
        })
        .collect();
    let refs_c: Vec<String> = z16c_ev.iter().map(|t| t.reference_noble.clone()).collect();
    let rep_c = verify_z16_noble_specs_live(cfg.noble_stepper_bin.as_deref(), &specs_c, &refs_c)?;
    if rep_c.verdicts.iter().filter(|v| v.orig_pass_128).count() != z16c_ev.len()
        || rep_c.verdicts.iter().any(|v| v.cf_target_pass_128)
        || rep_c.leaked_arenas != 0
    {
        bail!("Z16-C pre-GPU open 35-bit Noble reference check failed");
    }

    // Synthetic math self-check for 256 B INT8 PACT-Check packet bank
    let mut rng = SplitMix64::new(cfg.seed ^ 0x2160_AAAA);
    let mut rv = |d: usize| -> Vec<f32> {
        (0..d)
            .map(|_| ((rng.next_u64() % 2001) as f32 - 1000.0) / 1000.0)
            .collect()
    };
    let x_tr: Vec<Vec<f32>> = (0..32).map(|_| rv(64)).collect();
    let x_val: Vec<Vec<f32>> = (0..16).map(|_| rv(64)).collect();
    let y_tr: Vec<[Vec<f32>; HOP2_SLOTS]> = (0..32)
        .map(|_| std::array::from_fn(|_| rescale_to_norm_f32(&rv(128), 1.0)))
        .collect();
    let y_val: Vec<[Vec<f32>; HOP2_SLOTS]> = (0..16)
        .map(|_| std::array::from_fn(|_| rescale_to_norm_f32(&rv(128), 1.0)))
        .collect();
    let empty_cb: [&[Vec<f32>]; HOP2_SLOTS] = [&[], &[], &[], &[]];
    let empty_lb: [&[usize]; HOP2_SLOTS] = [&[], &[], &[], &[]];
    let bridge =
        fit_per_slot_dual_ridge_on_dev_val(&x_tr, &y_tr, &x_val, &y_val, empty_cb, empty_lb, 1.0)?;
    let tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = x_tr.iter().map(|x| bridge.predict_slots(x)).collect();
    let val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = x_val.iter().map(|x| bridge.predict_slots(x)).collect();
    let codec = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z16_pregpu_256b",
        CODEC_HOP2_RANK_256B,
        &tr_preds[..24],
        &[],
        &[],
        1.0,
    )?;
    let orig_lbls: Vec<usize> = (0..32).map(|i| i % 8).collect();
    let bank = build_z15_pact_packet_bank(
        &codec, &tr_preds, &val_preds, &tr_preds, &bridge.bias_only_slots(), &orig_lbls, 13, 1.0, cfg.seed,
    )?;
    if bank.bytes_per_packet != 256
        || bank.placebo_norm_rel_err_max >= 1e-6
        || !bank.cf_swap_derangement_verified
    {
        bail!("Z16 pre-GPU PACT-Check packet bank self-check failed");
    }

    let report = sort_json_value(&json!({
        "format": WAVE_Z16_FORMAT,
        "mode": "pre_gpu_only",
        "status": "PRE_GPU_VERIFIED",
        "enable_experiment": true,
        "regime": "latent_telepathy",
        "interface_kind": "supervised_qwen_to_rwkv_interface_between_frozen_models",
        "sender_frozen": true,
        "teacher_calls": 0,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "zero_hidden_test_peeking": true,
        "cross_arm_memoization": false,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "noble_commit": cfg.noble_commit,
        "rsilab_commit": cfg.rsilab_commit,
        "disjoint_overlap_and_entropy_proof": overlap_proof,
        "z16a_noble_reference_check": {
            "verifier_backend": rep_a.verifier_backend,
            "orig_pass_128_count": rep_a.verdicts.iter().filter(|v| v.orig_pass_128).count(),
            "leaked_arenas": rep_a.leaked_arenas,
            "batch_checksum_blake3": rep_a.batch_checksum_blake3,
        },
        "z16c_open_35bit_noble_reference_check": {
            "verifier_backend": rep_c.verifier_backend,
            "orig_pass_128_count": rep_c.verdicts.iter().filter(|v| v.orig_pass_128).count(),
            "leaked_arenas": rep_c.leaked_arenas,
            "batch_checksum_blake3": rep_c.batch_checksum_blake3,
        },
        "math_self_check": {
            "wire_bytes": bank.bytes_per_packet,
            "placebo_norm_rel_err_max": bank.placebo_norm_rel_err_max,
            "cf_swap_derangement_verified": bank.cf_swap_derangement_verified,
        },
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_z16_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Live Pure-Rust + CUDA Execution Helpers (`#[cfg(feature = "cuda")]`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn format_qwen3_chat(system: &str, user_msg: &str, answer_prefix: &str) -> String {
    format!(
        "<|im_start|>system\n{system}<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n{answer_prefix}"
    )
}

#[cfg(feature = "cuda")]
fn resolve_single_token_embed(
    model: &ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    label: &str,
    target_norm: f32,
) -> Result<(u32, Vec<f32>)> {
    let sp = format!(" {label}");
    let sp_ids = tokenizer.encode(&sp);
    if sp_ids.len() != 1 {
        bail!(
            "label ` {label}` is not a single RWKV-7 token (encoded len = {})",
            sp_ids.len()
        );
    }
    let tok_id = sp_ids[0];
    let raw_emb = model
        .embed_token_f32(tok_id)
        .map_err(|e| anyhow::anyhow!("embed_token_f32({tok_id}): {e}"))?;
    Ok((tok_id, rescale_to_norm_f32(&raw_emb, target_norm)))
}

#[cfg(feature = "cuda")]
fn build_exact_token_seq(tokenizer: &RwkvTokenizer, text: &str, exact_len: usize) -> Vec<u32> {
    let mut ids = tokenizer.encode(text);
    while ids.len() < exact_len {
        let extra = tokenizer.encode(" Quiet wind moved across the hillside meadow.");
        ids.extend_from_slice(&extra);
    }
    ids.truncate(exact_len);
    ids
}

#[cfg(feature = "cuda")]
fn score_candidates_from_logits(logits: &[f32], cand_ids: &[u32]) -> (usize, Vec<f64>) {
    let mut vals = Vec::with_capacity(cand_ids.len());
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    for (i, &tid) in cand_ids.iter().enumerate() {
        let lv = logits.get(tid as usize).copied().unwrap_or(-100.0) as f64;
        vals.push(lv);
        if lv > best_v {
            best_v = lv;
            best_i = i;
        }
    }
    let lse = best_v + vals.iter().map(|&x| (x - best_v).exp()).sum::<f64>().ln();
    let nlls: Vec<f64> = vals.iter().map(|&x| -(x - lse)).collect();
    (best_i, nlls)
}

#[cfg(feature = "cuda")]
fn eval_retention_probes(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    probes: &[RetentionProbe],
) -> Result<(usize, Vec<bool>)> {
    let prompt_ids: Vec<Vec<u32>> = probes
        .iter()
        .map(|r| tokenizer.encode(&retention_chat_prompt(&r.prompt)))
        .collect();
    let gen_ids = model
        .generate_greedy_batch(&prompt_ids, 64, &[0])
        .map_err(|e| anyhow::anyhow!("eval_retention_probes: {e}"))?;
    let mut passed = Vec::with_capacity(probes.len());
    for (ids, p) in gen_ids.iter().zip(probes.iter()) {
        let bytes = tokenizer.decode_bytes(ids).unwrap_or_default();
        let mut txt = String::from_utf8_lossy(&bytes).into_owned();
        if let Some(pos) = txt.find("\n\nUser:") {
            txt.truncate(pos);
        }
        passed.push(parse_llm_integer_answer(&txt) == Some(p.expected_answer));
    }
    let cnt = passed.iter().filter(|&&b| b).count();
    Ok((cnt, passed))
}

#[cfg(feature = "cuda")]
fn qwen3_encode_texts_batch_timed(
    qwen: &mut ResidentQwen3Encoder,
    prompts: &[String],
    max_tokens: usize,
    batch_size: usize,
) -> Result<(Vec<Vec<f32>>, Vec<f64>, f64)> {
    let t_all = Instant::now();
    let mut hiddens = Vec::with_capacity(prompts.len());
    let mut per_task_ms = Vec::with_capacity(prompts.len());
    for chunk in prompts.chunks(batch_size.max(1)) {
        let tc = Instant::now();
        let hs = qwen
            .encode_texts_batch(chunk, max_tokens, chunk.len())
            .map_err(|e| anyhow::anyhow!("qwen encode_texts_batch: {e}"))?;
        let chunk_ms_each = (tc.elapsed().as_secs_f64() * 1000.0) / (chunk.len().max(1) as f64);
        for h in hs {
            hiddens.push(h);
            per_task_ms.push(chunk_ms_each);
        }
    }
    Ok((hiddens, per_task_ms, t_all.elapsed().as_secs_f64()))
}

#[cfg(feature = "cuda")]
fn qwen3_live_text_decode_batch_timed(
    qwen: &mut ResidentQwen3Encoder,
    prompts: &[String],
    max_new_tokens: usize,
    max_bytes: usize,
    stop_tok_ids: &[u32],
    batch_size: usize,
) -> Result<(Vec<String>, Vec<usize>, Vec<f64>, f64)> {
    let t_all = Instant::now();
    let mut texts = Vec::with_capacity(prompts.len());
    let mut tok_counts = Vec::with_capacity(prompts.len());
    let mut per_task_ms = Vec::with_capacity(prompts.len());
    for chunk in prompts.chunks(batch_size.max(1)) {
        let tc = Instant::now();
        let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
        let outs = qwen
            .generate_greedy_batch(&refs, max_new_tokens, stop_tok_ids, &["<|im_end|>", "\n"])
            .map_err(|e| anyhow::anyhow!("qwen generate_greedy_batch: {e}"))?;
        let chunk_ms_each = (tc.elapsed().as_secs_f64() * 1000.0) / (chunk.len().max(1) as f64);
        for (txt, ids, _) in outs {
            let clean = txt
                .replace('\n', " ")
                .replace('`', "")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            texts.push(truncate_ascii_bytes(&clean, max_bytes));
            tok_counts.push(ids.len());
            per_task_ms.push(chunk_ms_each);
        }
    }
    Ok((texts, tok_counts, per_task_ms, t_all.elapsed().as_secs_f64()))
}

#[cfg(feature = "cuda")]
fn rwkv7_finish_packed_greedy(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    state: &mut swarm_cuda::GpuRwkv7G1jBatchState,
    first_logits: &[Vec<f32>],
    max_new_tokens: usize,
    stop_on_first_newline: bool,
) -> Result<Vec<String>> {
    let n = first_logits.len();
    let mut generated: Vec<Vec<u32>> = (0..n).map(|_| Vec::with_capacity(max_new_tokens)).collect();
    let mut finished = vec![false; n];
    let mut cur_toks = vec![0u32; n];

    for i in 0..n {
        let tok = first_logits[i]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map_or(0u32, |(idx, _)| idx as u32);
        if tok == 0 {
            finished[i] = true;
        } else {
            generated[i].push(tok);
            cur_toks[i] = tok;
        }
    }

    for step in 1..max_new_tokens {
        if finished.iter().all(|&f| f) {
            break;
        }
        let next_ids = model
            .step_gpu_batch_argmax(state, &cur_toks)
            .map_err(|e| anyhow::anyhow!("rwkv7 argmax step {step}: {e}"))?;
        for i in 0..n {
            if finished[i] {
                continue;
            }
            let tok = next_ids[i];
            if tok == 0 {
                finished[i] = true;
                cur_toks[i] = 0;
            } else {
                generated[i].push(tok);
                cur_toks[i] = tok;
            }
        }
        if step >= 6 && step % 4 == 0 {
            for i in 0..n {
                if !finished[i] {
                    let bytes = tokenizer.decode_bytes(&generated[i]).unwrap_or_default();
                    let txt = String::from_utf8_lossy(&bytes);
                    if txt.contains("<|im_end|>")
                        || txt.contains("\n\nUser:")
                        || (stop_on_first_newline && txt.trim_start().contains('\n'))
                    {
                        finished[i] = true;
                    }
                }
            }
        }
    }

    Ok(generated
        .iter()
        .map(|ids| {
            let bytes = tokenizer.decode_bytes(ids).unwrap_or_default();
            let mut txt = String::from_utf8_lossy(&bytes).into_owned();
            for stop in ["<|im_end|>", "\n\nUser:"] {
                if let Some(pos) = txt.find(stop) {
                    txt.truncate(pos);
                }
            }
            txt
        })
        .collect())
}

#[cfg(feature = "cuda")]
fn build_svd_basis_with_rsi_compiler(
    samples: &[Vec<f32>],
    dim: usize,
    max_rank: usize,
    var_thresh: f64,
) -> Result<SubspaceBasisF64> {
    if samples.is_empty() || dim == 0 || max_rank == 0 {
        return Ok(SubspaceBasisF64 {
            dim,
            basis_rows: Vec::new(),
        });
    }
    let m_cap = 160usize;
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
        for &v in row.iter() {
            mat.push(v as f64);
        }
    }
    let svd = svd_thin_f64(&mat, m, dim)
        .map_err(|e| anyhow::anyhow!("svd_thin_f64({m}x{dim}): {e}"))?;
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
    Ok(SubspaceBasisF64 { dim, basis_rows })
}

#[cfg(feature = "cuda")]
fn build_rwkv_training_sample(
    tokenizer: &RwkvTokenizer,
    prompt: &str,
    completion: &str,
    max_seq_len: usize,
) -> Option<TrainingSample> {
    let p_toks = tokenizer.encode(prompt);
    let c_toks = tokenizer.encode(completion);
    if p_toks.is_empty() || c_toks.is_empty() {
        return None;
    }
    let mut tokens = Vec::with_capacity(p_toks.len() + c_toks.len() + 1);
    tokens.extend_from_slice(&p_toks);
    tokens.extend_from_slice(&c_toks);
    tokens.push(0);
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
fn measure_bridge_codec_per_task_ms(
    bridge: &MultiSlotPerSlotRidgeBridge,
    codec: &MultiHopInt8Codec<HOP2_SLOTS>,
    hiddens: &[Vec<f32>],
) -> Result<(Vec<[Vec<f32>; HOP2_SLOTS]>, Vec<f64>)> {
    let mut preds = Vec::with_capacity(hiddens.len());
    let mut ms_vec = Vec::with_capacity(hiddens.len());
    for h in hiddens {
        let t0 = Instant::now();
        let slots = bridge.predict_slots(h);
        let (wire, _) = codec.encode_slots_to_wire(&slots)?;
        let _ = codec.decode_wire_to_flat(&wire)?;
        ms_vec.push(t0.elapsed().as_secs_f64() * 1000.0);
        preds.push(slots);
    }
    Ok((preds, ms_vec))
}

// ---------------------------------------------------------------------------
// TRACK Z16-A Live GPU Evaluator (Matched-Channel 8-Family Noble Re-Audit)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct Z16NobleArmResult {
    orig_pass_hits: Vec<bool>,
    cf_target_pass_hits: Vec<bool>,
    mean_e2e_ms: f64,
    p95_e2e_ms: f64,
    mean_wire_bytes: f64,
    summary: Value,
    gpu_secs: f64,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z16a_noble_arm(
    arm_name: &str,
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    stepper_bin: Option<&Path>,
    tasks: &[Z15CNobleTask],
    cf_sources: &[usize],
    soft_embeds: &[Option<&[f32]>],
    anchors: Option<&[String]>,
    distractor_toks: Option<&[u32]>,
    text_briefings: Option<&[String]>,
    max_tok_noble: usize,
    sender_ms_each: &[f64],
    bridge_codec_ms_each: &[f64],
    mean_wire_bytes: f64,
) -> Result<Z16NobleArmResult> {
    let t0 = Instant::now();
    let n = tasks.len();
    let mut batch = model.alloc_gpu_batch_state(n).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut slot1 = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut first_logits = Vec::with_capacity(n);
    let mut rx_prefill_ms = Vec::with_capacity(n);

    for i in 0..n {
        let ti = Instant::now();
        model.reset_gpu_batch_state(&mut slot1).map_err(|e| anyhow::anyhow!("{e}"))?;
        let p_str = if let Some(tb) = text_briefings {
            format!("{} {}", tasks[i].receiver_prefix, tb[i])
        } else {
            tasks[i].receiver_prefix.clone()
        };
        let p_toks = tokenizer.encode(&p_str);
        model.ingest_tokens_gpu_slot(&mut slot1, 0, &p_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(emb) = soft_embeds[i] {
            model.ingest_soft_embeddings_gpu_slot(&mut slot1, 0, emb, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        if let Some(dt) = distractor_toks
            && !dt.is_empty()
        {
            model.ingest_tokens_gpu_slot(&mut slot1, 0, dt).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        let tail = if let Some(ancs) = anchors {
            format!(
                "\nParameter anchor: {}\nEmit ONLY the executable Noble stack program tokens on one line.\n\nAssistant: <think></think>\nProgram:",
                ancs[i]
            )
        } else {
            "\nEmit ONLY the executable Noble stack program tokens on one line.\n\nAssistant: <think></think>\nProgram:".to_string()
        };
        let t_toks = tokenizer.encode(&tail);
        let fl = model.prefill_gpu_state_slot(&mut slot1, 0, &t_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.copy_gpu_batch_slot(&slot1, 0, &mut batch, i).map_err(|e| anyhow::anyhow!("{e}"))?;
        first_logits.push(fl);
        rx_prefill_ms.push(ti.elapsed().as_secs_f64() * 1000.0);
    }

    let t_gen = Instant::now();
    let raws = rwkv7_finish_packed_greedy(
        model, tokenizer, &mut batch, &first_logits, max_tok_noble, true,
    )?;
    let gen_ms_each = (t_gen.elapsed().as_secs_f64() * 1000.0) / (n.max(1) as f64);
    let gpu_secs = t0.elapsed().as_secs_f64();

    let specs: Vec<NobleVerifySpec<'_>> = tasks
        .iter()
        .enumerate()
        .map(|(i, tk)| {
            let cf_fam = tasks[cf_sources[i]].family;
            let cf_exp = tk
                .test_vectors
                .iter()
                .map(|v| cf_fam.eval_bv64(v[0], v[1], tk.k, tk.m))
                .collect();
            NobleVerifySpec {
                task_id: &tk.task_id,
                orig_ref_noble: tk.reference_noble.clone(),
                cf_ref_noble: cf_fam.reference_noble_program(tk.k, tk.m),
                test_vectors: &tk.test_vectors,
                orig_expected: &tk.expected_outputs,
                cf_expected: cf_exp,
            }
        })
        .collect();
    let live_rep = verify_z16_noble_specs_live(stepper_bin, &specs, &raws)?;

    let orig_pass_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.orig_pass_128).collect();
    let cf_target_pass_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.cf_target_pass_128).collect();
    let stepper_ok_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.stepper_ok).collect();

    let mut e2e_ms_vec = Vec::with_capacity(n);
    let mut rx_ms_sum = 0.0_f64;
    let mut verify_ms_sum = 0.0_f64;
    let mut sender_ms_sum = 0.0_f64;
    let mut bridge_ms_sum = 0.0_f64;
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let tk = &tasks[i];
        let cf_tk = &tasks[cf_sources[i]];
        let v = &live_rep.verdicts[i];
        let s_ms = sender_ms_each.get(i).copied().unwrap_or(0.0);
        let b_ms = bridge_codec_ms_each.get(i).copied().unwrap_or(0.0);
        let r_ms = rx_prefill_ms[i] + gen_ms_each;
        let v_ms = v.verify_ms;
        let tot_ms = s_ms + b_ms + r_ms + v_ms;
        sender_ms_sum += s_ms;
        bridge_ms_sum += b_ms;
        rx_ms_sum += r_ms;
        verify_ms_sum += v_ms;
        e2e_ms_vec.push(tot_ms);

        per_example.push(json!({
            "task_id": tk.task_id,
            "prompt_template_id": tk.prompt_template_id,
            "orig_family": tk.family.name(),
            "cf_family": cf_tk.family.name(),
            "k": tk.k,
            "m": tk.m,
            "reference_noble": tk.reference_noble,
            "synthesized_tokens": v.parsed_tokens.join(" "),
            "stepper_ok": v.stepper_ok,
            "orig_pass_128": v.orig_pass_128,
            "cf_target_pass_128": v.cf_target_pass_128,
            "orig_vectors_matched": v.orig_vectors_matched,
            "cf_vectors_matched": v.cf_vectors_matched,
            "e2e_ms": tot_ms,
        }));
    }

    let nf = n.max(1) as f64;
    let mean_e2e_ms = e2e_ms_vec.iter().sum::<f64>() / nf;
    let p50_e2e_ms = percentile_f64(&e2e_ms_vec, 0.50);
    let p95_e2e_ms = percentile_f64(&e2e_ms_vec, 0.95);
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);

    let summary = json!({
        "arm_name": arm_name,
        "n": n,
        "distractor_tokens": distractor_toks.map_or(0, <[u32]>::len),
        "verifier_backend": live_rep.verifier_backend,
        "leaked_arenas": live_rep.leaked_arenas,
        "batch_checksum_blake3": live_rep.batch_checksum_blake3,
        "valid_noble_count": cnt(&stepper_ok_hits),
        "valid_noble_rate": rate(&stepper_ok_hits),
        "orig_pass_128_count": cnt(&orig_pass_hits),
        "orig_pass_128_rate": rate(&orig_pass_hits),
        "cf_target_pass_128_count": cnt(&cf_target_pass_hits),
        "cf_target_pass_128_rate": rate(&cf_target_pass_hits),
        "mean_wire_bytes": mean_wire_bytes,
        "latency_breakdown_ms_per_task": {
            "sender_ms": sender_ms_sum / nf,
            "bridge_codec_ms": bridge_ms_sum / nf,
            "receiver_ms": rx_ms_sum / nf,
            "noble_128vec_verify_ms": verify_ms_sum / nf,
            "total_e2e_mean_ms": mean_e2e_ms,
            "total_e2e_p50_ms": p50_e2e_ms,
            "total_e2e_p95_ms": p95_e2e_ms,
        },
        "rwkv7_gpu_secs": gpu_secs,
        "verify_cpu_secs": live_rep.total_verify_secs,
        "per_example": per_example,
    });

    Ok(Z16NobleArmResult {
        orig_pass_hits,
        cf_target_pass_hits,
        mean_e2e_ms,
        p95_e2e_ms,
        mean_wire_bytes,
        summary,
        gpu_secs,
    })
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z16a_deterministic_expander(
    arm_name: &str,
    stepper_bin: Option<&Path>,
    tasks: &[Z15CNobleTask],
    cf_sources: &[usize],
    candidate_programs: &[String],
    sender_ms_each: &[f64],
    bridge_or_parse_ms_each: &[f64],
    mean_wire_bytes: f64,
) -> Result<Z16NobleArmResult> {
    let n = tasks.len();
    let specs: Vec<NobleVerifySpec<'_>> = tasks
        .iter()
        .enumerate()
        .map(|(i, tk)| {
            let cf_fam = tasks[cf_sources[i]].family;
            let cf_exp = tk
                .test_vectors
                .iter()
                .map(|v| cf_fam.eval_bv64(v[0], v[1], tk.k, tk.m))
                .collect();
            NobleVerifySpec {
                task_id: &tk.task_id,
                orig_ref_noble: tk.reference_noble.clone(),
                cf_ref_noble: cf_fam.reference_noble_program(tk.k, tk.m),
                test_vectors: &tk.test_vectors,
                orig_expected: &tk.expected_outputs,
                cf_expected: cf_exp,
            }
        })
        .collect();
    let live_rep = verify_z16_noble_specs_live(stepper_bin, &specs, candidate_programs)?;
    let orig_pass_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.orig_pass_128).collect();
    let cf_target_pass_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.cf_target_pass_128).collect();
    let stepper_ok_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.stepper_ok).collect();

    let mut e2e_ms_vec = Vec::with_capacity(n);
    let mut sender_ms_sum = 0.0_f64;
    let mut bridge_ms_sum = 0.0_f64;
    let mut verify_ms_sum = 0.0_f64;
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let tk = &tasks[i];
        let v = &live_rep.verdicts[i];
        let s_ms = sender_ms_each.get(i).copied().unwrap_or(0.0);
        let b_ms = bridge_or_parse_ms_each.get(i).copied().unwrap_or(0.0);
        let v_ms = v.verify_ms;
        let tot_ms = s_ms + b_ms + v_ms;
        sender_ms_sum += s_ms;
        bridge_ms_sum += b_ms;
        verify_ms_sum += v_ms;
        e2e_ms_vec.push(tot_ms);

        per_example.push(json!({
            "task_id": tk.task_id,
            "orig_family": tk.family.name(),
            "reference_noble": tk.reference_noble,
            "synthesized_tokens": v.parsed_tokens.join(" "),
            "stepper_ok": v.stepper_ok,
            "orig_pass_128": v.orig_pass_128,
            "orig_vectors_matched": v.orig_vectors_matched,
            "e2e_ms": tot_ms,
        }));
    }

    let nf = n.max(1) as f64;
    let mean_e2e_ms = e2e_ms_vec.iter().sum::<f64>() / nf;
    let p50_e2e_ms = percentile_f64(&e2e_ms_vec, 0.50);
    let p95_e2e_ms = percentile_f64(&e2e_ms_vec, 0.95);
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);

    let summary = json!({
        "arm_name": arm_name,
        "n": n,
        "neural_receiver_bypassed": true,
        "verifier_backend": live_rep.verifier_backend,
        "leaked_arenas": live_rep.leaked_arenas,
        "batch_checksum_blake3": live_rep.batch_checksum_blake3,
        "valid_noble_count": cnt(&stepper_ok_hits),
        "valid_noble_rate": rate(&stepper_ok_hits),
        "orig_pass_128_count": cnt(&orig_pass_hits),
        "orig_pass_128_rate": rate(&orig_pass_hits),
        "cf_target_pass_128_count": cnt(&cf_target_pass_hits),
        "cf_target_pass_128_rate": rate(&cf_target_pass_hits),
        "mean_wire_bytes": mean_wire_bytes,
        "latency_breakdown_ms_per_task": {
            "sender_ms": sender_ms_sum / nf,
            "bridge_codec_ms": bridge_ms_sum / nf,
            "receiver_ms": 0.0,
            "noble_128vec_verify_ms": verify_ms_sum / nf,
            "total_e2e_mean_ms": mean_e2e_ms,
            "total_e2e_p50_ms": p50_e2e_ms,
            "total_e2e_p95_ms": p95_e2e_ms,
        },
        "rwkv7_gpu_secs": 0.0,
        "verify_cpu_secs": live_rep.total_verify_secs,
        "per_example": per_example,
    });

    Ok(Z16NobleArmResult {
        orig_pass_hits,
        cf_target_pass_hits,
        mean_e2e_ms,
        p95_e2e_ms,
        mean_wire_bytes,
        summary,
        gpu_secs: 0.0,
    })
}

// ---------------------------------------------------------------------------
// TRACK Z16-B Live GPU Evaluators (Full-16-Grid Commutativity)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
const Z16B_READOUT_Q_SLOT: &str =
    "\nQuery A: Report the active slot digit after applying any update notice.\n\nAssistant: <think></think>\nActive slot:";
#[cfg(feature = "cuda")]
const Z16B_READOUT_Q_ZONE: &str =
    "\nQuery B: Report the sector zone.\n\nAssistant: <think></think>\nSector zone:";
#[cfg(feature = "cuda")]
const Z16B_PATH1_EQUIV_NOTICE: &str =
    "\nUpdate notice: update already applied prior to transfer; keep the active slot digit and preserve the sector zone unchanged.";

#[cfg(feature = "cuda")]
struct Z16BPathOutput {
    slot_preds: Vec<usize>,
    zone_preds: Vec<usize>,
    slot_orig_hits: Vec<bool>,
    slot_cf_hits: Vec<bool>,
    zone_orig_hits: Vec<bool>,
    joint_orig_hits: Vec<bool>,
    joint_cf_hits: Vec<bool>,
    slot_hiddens: Vec<Vec<f32>>,
    zone_hiddens: Vec<Vec<f32>>,
    summary: Value,
    gpu_secs: f64,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z16b_isolated_path(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    cases: &[Z16BCommutativityCase],
    cf_sources: &[usize],
    slot_ids: &[u32; 4],
    zone_ids: &[u32; 4],
    soft_embeds: &[Option<&[f32]>],
    is_path2_apply_obs_in_rwkv: bool,
    distractor_toks: Option<&[u32]>,
    text_handoff: Option<&[String]>,
) -> Result<Z16BPathOutput> {
    let t0 = Instant::now();
    let n = cases.len();
    let mut absorbed = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut qtmp = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;

    let q_slot_toks = tokenizer.encode(Z16B_READOUT_Q_SLOT);
    let q_zone_toks = tokenizer.encode(Z16B_READOUT_Q_ZONE);
    let p1_notice_toks = tokenizer.encode(Z16B_PATH1_EQUIV_NOTICE);

    let mut slot_preds = Vec::with_capacity(n);
    let mut zone_preds = Vec::with_capacity(n);
    let mut slot_orig_hits = Vec::with_capacity(n);
    let mut slot_cf_hits = Vec::with_capacity(n);
    let mut zone_orig_hits = Vec::with_capacity(n);
    let mut joint_orig_hits = Vec::with_capacity(n);
    let mut joint_cf_hits = Vec::with_capacity(n);
    let mut slot_hiddens = Vec::with_capacity(n);
    let mut zone_hiddens = Vec::with_capacity(n);
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let c = &cases[i];
        let cf_c = &cases[cf_sources[i]];
        model.reset_gpu_batch_state(&mut absorbed).map_err(|e| anyhow::anyhow!("{e}"))?;

        let p_str = if let Some(txts) = text_handoff {
            format!("{} {}", c.rx_shared_prefix, txts[i])
        } else {
            c.rx_shared_prefix.clone()
        };
        let p_toks = tokenizer.encode(&p_str);
        model.ingest_tokens_gpu_slot(&mut absorbed, 0, &p_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(emb) = soft_embeds[i] {
            model.ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, emb, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        if let Some(dt) = distractor_toks
            && !dt.is_empty()
        {
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, dt).map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        if is_path2_apply_obs_in_rwkv {
            let obs = format!("\nUpdate notice: {}", c.rule.receiver_obs_text_no_digits());
            let obs_toks = tokenizer.encode(&obs);
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, &obs_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        } else {
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, &p1_notice_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        model.copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ls = model.prefill_gpu_state_slot(&mut qtmp, 0, &q_slot_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let hs = model.last_batch_post_norm_hidden(1).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (ps, _) = score_candidates_from_logits(&ls, slot_ids);

        model.copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let lz = model.prefill_gpu_state_slot(&mut qtmp, 0, &q_zone_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let hz = model.last_batch_post_norm_hidden(1).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (pz, _) = score_candidates_from_logits(&lz, zone_ids);

        let cf_expected_slot = if is_path2_apply_obs_in_rwkv {
            c.rule.apply(cf_c.init_slot)
        } else {
            cf_c.revised_slot
        };
        let s_ok = ps == c.revised_slot;
        let s_cf = ps == cf_expected_slot;
        let z_ok = pz == c.zone;
        let j_ok = s_ok && z_ok;
        let j_cf = s_cf && (pz == cf_c.zone);

        slot_preds.push(ps);
        zone_preds.push(pz);
        slot_orig_hits.push(s_ok);
        slot_cf_hits.push(s_cf);
        zone_orig_hits.push(z_ok);
        joint_orig_hits.push(j_ok);
        joint_cf_hits.push(j_cf);
        slot_hiddens.push(hs);
        zone_hiddens.push(hz);

        per_example.push(json!({
            "case_id": c.case_id,
            "prompt_template_id": c.prompt_template_id,
            "rule": c.rule.name(),
            "slot_equals_zone": c.slot_equals_zone,
            "init_slot": Z15_B_SLOTS[c.init_slot],
            "revised_slot_target": Z15_B_SLOTS[c.revised_slot],
            "cf_slot_target": Z15_B_SLOTS[cf_expected_slot],
            "zone_target": Z15_B_ZONES[c.zone],
            "pred_slot": Z15_B_SLOTS[ps],
            "pred_zone": Z15_B_ZONES[pz],
            "slot_orig_correct": s_ok,
            "slot_cf_target_correct": s_cf,
            "zone_orig_correct": z_ok,
            "joint_orig_correct": j_ok,
            "joint_cf_target_correct": j_cf,
        }));
    }

    let gpu_secs = t0.elapsed().as_secs_f64();
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);
    let eq_total = cases.iter().filter(|c| c.slot_equals_zone).count();
    let neq_total = cases.iter().filter(|c| !c.slot_equals_zone).count();
    let eq_joint = cases
        .iter()
        .enumerate()
        .filter(|(i, c)| c.slot_equals_zone && joint_orig_hits[*i])
        .count();
    let neq_joint = cases
        .iter()
        .enumerate()
        .filter(|(i, c)| !c.slot_equals_zone && joint_orig_hits[*i])
        .count();

    let summary = json!({
        "n": n,
        "distractor_tokens": distractor_toks.map_or(0, <[u32]>::len),
        "revised_slot": {
            "orig_correct_count": cnt(&slot_orig_hits),
            "orig_accuracy": rate(&slot_orig_hits),
            "cf_target_correct_count": cnt(&slot_cf_hits),
            "cf_target_accuracy": rate(&slot_cf_hits),
        },
        "preserved_zone": {
            "orig_correct_count": cnt(&zone_orig_hits),
            "orig_accuracy": rate(&zone_orig_hits),
        },
        "joint_slot_and_zone": {
            "orig_correct_count": cnt(&joint_orig_hits),
            "orig_accuracy": rate(&joint_orig_hits),
            "cf_target_correct_count": cnt(&joint_cf_hits),
            "cf_target_accuracy": rate(&joint_cf_hits),
            "slot_equals_zone_count": eq_joint,
            "slot_equals_zone_n": eq_total,
            "slot_equals_zone_accuracy": (eq_joint as f64) / (eq_total.max(1) as f64),
            "slot_not_equals_zone_count": neq_joint,
            "slot_not_equals_zone_n": neq_total,
            "slot_not_equals_zone_accuracy": (neq_joint as f64) / (neq_total.max(1) as f64),
        },
        "rwkv7_gpu_secs": gpu_secs,
        "per_example": per_example,
    });

    Ok(Z16BPathOutput {
        slot_preds,
        zone_preds,
        slot_orig_hits,
        slot_cf_hits,
        zone_orig_hits,
        joint_orig_hits,
        joint_cf_hits,
        slot_hiddens,
        zone_hiddens,
        summary,
        gpu_secs,
    })
}

#[cfg(feature = "cuda")]
fn compute_z16b_commutativity_agreement(
    cases: &[Z16BCommutativityCase],
    p1: &Z16BPathOutput,
    p2: &Z16BPathOutput,
) -> (Value, Vec<bool>) {
    let n = cases.len();
    let mut correct_agree_slot = 0usize;
    let mut correct_agree_zone = 0usize;
    let mut correct_agree_joint_vec = Vec::with_capacity(n);
    let mut raw_agree_joint = 0usize;
    let mut eq_agree = 0usize;
    let mut neq_agree = 0usize;
    let mut slot_cos_sum = 0.0_f64;
    let mut zone_cos_sum = 0.0_f64;

    for i in 0..n {
        let sa = p1.slot_preds[i] == p2.slot_preds[i];
        let za = p1.zone_preds[i] == p2.zone_preds[i];
        let sa_ok = sa && p1.slot_orig_hits[i] && p2.slot_orig_hits[i];
        let za_ok = za && p1.zone_orig_hits[i] && p2.zone_orig_hits[i];
        let ja_ok = sa_ok && za_ok;
        if sa && za {
            raw_agree_joint += 1;
        }
        if sa_ok {
            correct_agree_slot += 1;
        }
        if za_ok {
            correct_agree_zone += 1;
        }
        if ja_ok {
            if cases[i].slot_equals_zone {
                eq_agree += 1;
            } else {
                neq_agree += 1;
            }
        }
        correct_agree_joint_vec.push(ja_ok);
        slot_cos_sum += cosine_similarity(&p1.slot_hiddens[i], &p2.slot_hiddens[i]) as f64;
        zone_cos_sum += cosine_similarity(&p1.zone_hiddens[i], &p2.zone_hiddens[i]) as f64;
    }

    let c_joint = correct_agree_joint_vec.iter().filter(|&&b| b).count();
    let eq_n = cases.iter().filter(|c| c.slot_equals_zone).count();
    let neq_n = cases.iter().filter(|c| !c.slot_equals_zone).count();
    let rep = json!({
        "n": n,
        "primary_correct_slot_agreement_count": correct_agree_slot,
        "primary_correct_slot_agreement_rate": (correct_agree_slot as f64) / (n.max(1) as f64),
        "primary_correct_zone_agreement_count": correct_agree_zone,
        "primary_correct_zone_agreement_rate": (correct_agree_zone as f64) / (n.max(1) as f64),
        "primary_correct_joint_agreement_count": c_joint,
        "primary_correct_joint_agreement_rate": (c_joint as f64) / (n.max(1) as f64),
        "slot_equals_zone_correct_agree_count": eq_agree,
        "slot_equals_zone_correct_agree_rate": (eq_agree as f64) / (eq_n.max(1) as f64),
        "slot_not_equals_zone_correct_agree_count": neq_agree,
        "slot_not_equals_zone_correct_agree_rate": (neq_agree as f64) / (neq_n.max(1) as f64),
        "secondary_raw_joint_agreement_rate": (raw_agree_joint as f64) / (n.max(1) as f64),
        "mean_slot_hidden_cosine_p1_p2": slot_cos_sum / (n.max(1) as f64),
        "mean_zone_hidden_cosine_p1_p2": zone_cos_sum / (n.max(1) as f64),
    });
    (rep, correct_agree_joint_vec)
}

// ---------------------------------------------------------------------------
// TRACK Z16-C Live GPU Evaluator (Open 35.0-Bit Unseen-Composition Kill-Switch)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z16c_open_noble_arm(
    arm_name: &str,
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    stepper_bin: Option<&Path>,
    tasks: &[Z16COpenNobleTask],
    cf_sources: &[usize],
    soft_embeds: &[Option<&[f32]>],
    anchors: Option<&[String]>,
    distractor_toks: Option<&[u32]>,
    text_briefings: Option<&[String]>,
    max_tok_noble: usize,
    sender_ms_each: &[f64],
    bridge_codec_ms_each: &[f64],
    mean_wire_bytes: f64,
) -> Result<Z16NobleArmResult> {
    let t0 = Instant::now();
    let n = tasks.len();
    let mut batch = model.alloc_gpu_batch_state(n).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut slot1 = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut first_logits = Vec::with_capacity(n);
    let mut rx_prefill_ms = Vec::with_capacity(n);

    for i in 0..n {
        let ti = Instant::now();
        model.reset_gpu_batch_state(&mut slot1).map_err(|e| anyhow::anyhow!("{e}"))?;
        let p_str = if let Some(tb) = text_briefings {
            format!("{} {}", tasks[i].receiver_prefix, tb[i])
        } else {
            tasks[i].receiver_prefix.clone()
        };
        let p_toks = tokenizer.encode(&p_str);
        model.ingest_tokens_gpu_slot(&mut slot1, 0, &p_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(emb) = soft_embeds[i] {
            model.ingest_soft_embeddings_gpu_slot(&mut slot1, 0, emb, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        if let Some(dt) = distractor_toks
            && !dt.is_empty()
        {
            model.ingest_tokens_gpu_slot(&mut slot1, 0, dt).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        let tail = if let Some(ancs) = anchors {
            format!(
                "\nParameter anchor: {}\nEmit ONLY the executable Noble stack program tokens on one line.\n\nAssistant: <think></think>\nProgram:",
                ancs[i]
            )
        } else {
            "\nEmit ONLY the executable Noble stack program tokens on one line.\n\nAssistant: <think></think>\nProgram:".to_string()
        };
        let t_toks = tokenizer.encode(&tail);
        let fl = model.prefill_gpu_state_slot(&mut slot1, 0, &t_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.copy_gpu_batch_slot(&slot1, 0, &mut batch, i).map_err(|e| anyhow::anyhow!("{e}"))?;
        first_logits.push(fl);
        rx_prefill_ms.push(ti.elapsed().as_secs_f64() * 1000.0);
    }

    let t_gen = Instant::now();
    let raws = rwkv7_finish_packed_greedy(
        model, tokenizer, &mut batch, &first_logits, max_tok_noble, true,
    )?;
    let gen_ms_each = (t_gen.elapsed().as_secs_f64() * 1000.0) / (n.max(1) as f64);
    let gpu_secs = t0.elapsed().as_secs_f64();

    let specs: Vec<NobleVerifySpec<'_>> = tasks
        .iter()
        .enumerate()
        .map(|(i, tk)| {
            let cf_st = tasks[cf_sources[i]].structure;
            let cf_exp = tk
                .test_vectors
                .iter()
                .map(|v| cf_st.eval_bv64(v[0], v[1], tk.c1, tk.c2, tk.c3))
                .collect();
            NobleVerifySpec {
                task_id: &tk.task_id,
                orig_ref_noble: tk.reference_noble.clone(),
                cf_ref_noble: cf_st.reference_noble_program(tk.c1, tk.c2, tk.c3),
                test_vectors: &tk.test_vectors,
                orig_expected: &tk.expected_outputs,
                cf_expected: cf_exp,
            }
        })
        .collect();
    let live_rep = verify_z16_noble_specs_live(stepper_bin, &specs, &raws)?;

    let orig_pass_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.orig_pass_128).collect();
    let cf_target_pass_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.cf_target_pass_128).collect();
    let stepper_ok_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.stepper_ok).collect();

    let mut e2e_ms_vec = Vec::with_capacity(n);
    let mut sender_ms_sum = 0.0_f64;
    let mut bridge_ms_sum = 0.0_f64;
    let mut rx_ms_sum = 0.0_f64;
    let mut verify_ms_sum = 0.0_f64;
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let tk = &tasks[i];
        let cf_tk = &tasks[cf_sources[i]];
        let v = &live_rep.verdicts[i];
        let s_ms = sender_ms_each.get(i).copied().unwrap_or(0.0);
        let b_ms = bridge_codec_ms_each.get(i).copied().unwrap_or(0.0);
        let r_ms = rx_prefill_ms[i] + gen_ms_each;
        let v_ms = v.verify_ms;
        let tot_ms = s_ms + b_ms + r_ms + v_ms;
        sender_ms_sum += s_ms;
        bridge_ms_sum += b_ms;
        rx_ms_sum += r_ms;
        verify_ms_sum += v_ms;
        e2e_ms_vec.push(tot_ms);

        per_example.push(json!({
            "task_id": tk.task_id,
            "prompt_template_id": tk.prompt_template_id,
            "cluster_id": tk.structure.cluster_id(),
            "orig_structure": tk.structure.id(),
            "cf_structure": cf_tk.structure.id(),
            "c1": tk.c1,
            "c2": tk.c2,
            "c3": tk.c3,
            "reference_noble": tk.reference_noble,
            "synthesized_tokens": v.parsed_tokens.join(" "),
            "stepper_ok": v.stepper_ok,
            "orig_pass_128": v.orig_pass_128,
            "cf_target_pass_128": v.cf_target_pass_128,
            "orig_vectors_matched": v.orig_vectors_matched,
            "cf_vectors_matched": v.cf_vectors_matched,
            "e2e_ms": tot_ms,
        }));
    }

    let nf = n.max(1) as f64;
    let mean_e2e_ms = e2e_ms_vec.iter().sum::<f64>() / nf;
    let p50_e2e_ms = percentile_f64(&e2e_ms_vec, 0.50);
    let p95_e2e_ms = percentile_f64(&e2e_ms_vec, 0.95);
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);

    let summary = json!({
        "arm_name": arm_name,
        "n": n,
        "distractor_tokens": distractor_toks.map_or(0, <[u32]>::len),
        "verifier_backend": live_rep.verifier_backend,
        "leaked_arenas": live_rep.leaked_arenas,
        "batch_checksum_blake3": live_rep.batch_checksum_blake3,
        "valid_noble_count": cnt(&stepper_ok_hits),
        "valid_noble_rate": rate(&stepper_ok_hits),
        "orig_pass_128_count": cnt(&orig_pass_hits),
        "orig_pass_128_rate": rate(&orig_pass_hits),
        "cf_target_pass_128_count": cnt(&cf_target_pass_hits),
        "cf_target_pass_128_rate": rate(&cf_target_pass_hits),
        "mean_wire_bytes": mean_wire_bytes,
        "latency_breakdown_ms_per_task": {
            "sender_ms": sender_ms_sum / nf,
            "bridge_codec_ms": bridge_ms_sum / nf,
            "receiver_ms": rx_ms_sum / nf,
            "noble_128vec_verify_ms": verify_ms_sum / nf,
            "total_e2e_mean_ms": mean_e2e_ms,
            "total_e2e_p50_ms": p50_e2e_ms,
            "total_e2e_p95_ms": p95_e2e_ms,
        },
        "rwkv7_gpu_secs": gpu_secs,
        "verify_cpu_secs": live_rep.total_verify_secs,
        "per_example": per_example,
    });

    Ok(Z16NobleArmResult {
        orig_pass_hits,
        cf_target_pass_hits,
        mean_e2e_ms,
        p95_e2e_ms,
        mean_wire_bytes,
        summary,
        gpu_secs,
    })
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z16c_deterministic_typed_wire(
    arm_name: &str,
    stepper_bin: Option<&Path>,
    tasks: &[Z16COpenNobleTask],
    cf_sources: &[usize],
    candidate_programs: &[String],
    sender_ms_each: &[f64],
    parse_lower_ms_each: &[f64],
    mean_wire_bytes: f64,
) -> Result<Z16NobleArmResult> {
    let n = tasks.len();
    let specs: Vec<NobleVerifySpec<'_>> = tasks
        .iter()
        .enumerate()
        .map(|(i, tk)| {
            let cf_st = tasks[cf_sources[i]].structure;
            let cf_exp = tk
                .test_vectors
                .iter()
                .map(|v| cf_st.eval_bv64(v[0], v[1], tk.c1, tk.c2, tk.c3))
                .collect();
            NobleVerifySpec {
                task_id: &tk.task_id,
                orig_ref_noble: tk.reference_noble.clone(),
                cf_ref_noble: cf_st.reference_noble_program(tk.c1, tk.c2, tk.c3),
                test_vectors: &tk.test_vectors,
                orig_expected: &tk.expected_outputs,
                cf_expected: cf_exp,
            }
        })
        .collect();
    let live_rep = verify_z16_noble_specs_live(stepper_bin, &specs, candidate_programs)?;
    let orig_pass_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.orig_pass_128).collect();
    let cf_target_pass_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.cf_target_pass_128).collect();
    let stepper_ok_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.stepper_ok).collect();

    let mut e2e_ms_vec = Vec::with_capacity(n);
    let mut sender_ms_sum = 0.0_f64;
    let mut parse_ms_sum = 0.0_f64;
    let mut verify_ms_sum = 0.0_f64;
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let tk = &tasks[i];
        let v = &live_rep.verdicts[i];
        let s_ms = sender_ms_each.get(i).copied().unwrap_or(0.0);
        let p_ms = parse_lower_ms_each.get(i).copied().unwrap_or(0.0);
        let v_ms = v.verify_ms;
        let tot_ms = s_ms + p_ms + v_ms;
        sender_ms_sum += s_ms;
        parse_ms_sum += p_ms;
        verify_ms_sum += v_ms;
        e2e_ms_vec.push(tot_ms);

        per_example.push(json!({
            "task_id": tk.task_id,
            "cluster_id": tk.structure.cluster_id(),
            "orig_structure": tk.structure.id(),
            "reference_noble": tk.reference_noble,
            "synthesized_tokens": v.parsed_tokens.join(" "),
            "stepper_ok": v.stepper_ok,
            "orig_pass_128": v.orig_pass_128,
            "orig_vectors_matched": v.orig_vectors_matched,
            "e2e_ms": tot_ms,
        }));
    }

    let nf = n.max(1) as f64;
    let mean_e2e_ms = e2e_ms_vec.iter().sum::<f64>() / nf;
    let p50_e2e_ms = percentile_f64(&e2e_ms_vec, 0.50);
    let p95_e2e_ms = percentile_f64(&e2e_ms_vec, 0.95);
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);

    let summary = json!({
        "arm_name": arm_name,
        "n": n,
        "neural_receiver_bypassed": true,
        "verifier_backend": live_rep.verifier_backend,
        "leaked_arenas": live_rep.leaked_arenas,
        "batch_checksum_blake3": live_rep.batch_checksum_blake3,
        "valid_noble_count": cnt(&stepper_ok_hits),
        "valid_noble_rate": rate(&stepper_ok_hits),
        "orig_pass_128_count": cnt(&orig_pass_hits),
        "orig_pass_128_rate": rate(&orig_pass_hits),
        "cf_target_pass_128_count": cnt(&cf_target_pass_hits),
        "cf_target_pass_128_rate": rate(&cf_target_pass_hits),
        "mean_wire_bytes": mean_wire_bytes,
        "latency_breakdown_ms_per_task": {
            "sender_ms": sender_ms_sum / nf,
            "bridge_codec_ms": parse_ms_sum / nf,
            "receiver_ms": 0.0,
            "noble_128vec_verify_ms": verify_ms_sum / nf,
            "total_e2e_mean_ms": mean_e2e_ms,
            "total_e2e_p50_ms": p50_e2e_ms,
            "total_e2e_p95_ms": p95_e2e_ms,
        },
        "rwkv7_gpu_secs": 0.0,
        "verify_cpu_secs": live_rep.total_verify_secs,
        "per_example": per_example,
    });

    Ok(Z16NobleArmResult {
        orig_pass_hits,
        cf_target_pass_hits,
        mean_e2e_ms,
        p95_e2e_ms,
        mean_wire_bytes,
        summary,
        gpu_secs: 0.0,
    })
}

// ---------------------------------------------------------------------------
// Live Pure-Rust + CUDA Orchestrator (`run_latent_killswitch_z16_live_gpu`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn run_latent_killswitch_z16_live_gpu(cfg: &LatentKillswitchZ16Config) -> Result<Value> {
    let t_total = Instant::now();
    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU Wave Z16"))?;
    let qwen3_dir = cfg
        .qwen3_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU Wave Z16"))?;
    let stepper_bin = cfg
        .noble_stepper_bin
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--noble-stepper-bin is required for live GPU Wave Z16"))?;
    if !stepper_bin.exists() {
        bail!("--noble-stepper-bin does not exist");
    }

    let qwen3_ckpt_digest = checkpoint_manifest_sha256(qwen3_dir)?;
    let rwkv7_ckpt_digest = checkpoint_manifest_sha256(rwkv7_dir)?;
    let stepper_bin_sha256 = hash_file_stream(stepper_bin)?;

    let (z16a_tr, z16a_val, mut z16a_ev) = build_z15c_noble_splits(cfg.seed ^ 0xA001);
    let (z16b_tr, z16b_val, mut z16b_ev) = build_z16b_full16_commutativity_splits(cfg.seed);
    let (z16c_tr, z16c_val, mut z16c_ev) = build_z16c_open_noble_splits(cfg.seed);
    let dev_ret = build_dev_retention_anchors();
    let legacy_ret = build_eval_retention_probes();
    let indep_ret_32 = build_z16_independent_retention_32();

    let overlap_proof = verify_z16_zero_overlap_and_entropy(
        &z16a_tr, &z16a_val, &z16a_ev, &z16b_tr, &z16b_val, &z16b_ev, &z16c_tr, &z16c_val,
        &z16c_ev, &dev_ret, &legacy_ret, &indep_ret_32,
    )?;

    if cfg.smoke_limit > 0 {
        z16a_ev.truncate(cfg.smoke_limit.clamp(8, z16a_ev.len()));
        z16b_ev.truncate(cfg.smoke_limit.clamp(8, z16b_ev.len()));
        z16c_ev.truncate(cfg.smoke_limit.clamp(8, z16c_ev.len()));
    }
    let n_a = z16a_ev.len();
    let n_b = z16b_ev.len();
    let n_c = z16c_ev.len();

    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine::new(Cuda): {e}"))?;
    if cfg.require_cuda && !engine.is_cuda() {
        bail!("--require-cuda set but SwarmGpuEngine is not CUDA");
    }
    let mut cum_gpu_secs = 0.0_f64;

    // =========================================================================
    // PHASE 1: 100% Frozen `ResidentQwen3Encoder` (`Qwen3-8B`, 36L + `lm_head`)
    // =========================================================================
    let t_qwen = Instant::now();
    let (
        qa_tr_h, qa_val_h, qa_ev_h, qa_ev_prefill_ms,
        qa_tr_anc_raw, qa_val_anc_raw, qa_ev_anc_raw, qa_ev_anc_toks, qa_ev_anc_ms,
        qa_ev_cmp_raw, qa_ev_cmp_toks, qa_ev_cmp_ms,
        qb_tr_s, qb_tr_sx, qb_val_s, qb_val_sx, qb_ev_s, qb_ev_sx,
        qb_live_s_txt, qb_live_sx_txt,
        qc_tr_h, qc_val_h, qc_ev_h, qc_ev_prefill_ms,
        qc_tr_anc_raw, qc_val_anc_raw, qc_ev_anc_raw, qc_ev_anc_toks, qc_ev_anc_ms,
        qc_ev_wire_raw, qc_ev_wire_toks, qc_ev_wire_ms,
        qc_ev_cmp_raw, qc_ev_cmp_toks, qc_ev_cmp_ms,
        qwen_layers_loaded, qwen_hidden_dim,
    ) = {
        let mut qwen =
            ResidentQwen3Encoder::load_safetensors_dir(&engine, qwen3_dir, cfg.max_qwen3_layers)
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
        qwen.load_lm_head(qwen3_dir)
            .map_err(|e| anyhow::anyhow!("load Qwen3 lm_head: {e}"))?;
        let layers = qwen.num_layers();
        let mut q_stop_ids = Vec::new();
        for st in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(&id) = qwen.tokenizer().encode_with_special(st).first() {
                q_stop_ids.push(id);
            }
        }

        // --- Track Z16-A (8-Family Noble Re-Audit) ---
        let sys_a = "You are a precise Noble specification classifier and numeric constant extractor.";
        let pa_tr: Vec<String> = z16a_tr.iter().map(|t| format_qwen3_chat(sys_a, &t.sender_spec_prompt, "Family: ")).collect();
        let pa_val: Vec<String> = z16a_val.iter().map(|t| format_qwen3_chat(sys_a, &t.sender_spec_prompt, "Family: ")).collect();
        let pa_ev: Vec<String> = z16a_ev.iter().map(|t| format_qwen3_chat(sys_a, &t.sender_spec_prompt, "Family: ")).collect();
        let pa_tr_anc: Vec<String> = z16a_tr.iter().map(|t| format_qwen3_chat(sys_a, &t.sender_anchor_prompt, "")).collect();
        let pa_val_anc: Vec<String> = z16a_val.iter().map(|t| format_qwen3_chat(sys_a, &t.sender_anchor_prompt, "")).collect();
        let pa_ev_anc: Vec<String> = z16a_ev.iter().map(|t| format_qwen3_chat(sys_a, &t.sender_anchor_prompt, "")).collect();
        let pa_ev_cmp: Vec<String> = z16a_ev.iter().map(|t| format_qwen3_chat(sys_a, &t.sender_compact_text_prompt, "")).collect();

        let (a_tr_h, _, _) = qwen3_encode_texts_batch_timed(&mut qwen, &pa_tr, 384, 8)?;
        let (a_val_h, _, _) = qwen3_encode_texts_batch_timed(&mut qwen, &pa_val, 384, 8)?;
        let (a_ev_h, a_ev_prefill_ms, _) = qwen3_encode_texts_batch_timed(&mut qwen, &pa_ev, 384, 8)?;
        let (a_tr_anc, _, _, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pa_tr_anc, DEFAULT_Z16_ANCHOR_A_MAX_TOK, DEFAULT_Z16_ANCHOR_A_MAX_BYTES, &q_stop_ids, 8)?;
        let (a_val_anc, _, _, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pa_val_anc, DEFAULT_Z16_ANCHOR_A_MAX_TOK, DEFAULT_Z16_ANCHOR_A_MAX_BYTES, &q_stop_ids, 8)?;
        let (a_ev_anc, a_ev_anc_t, a_ev_anc_ms, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pa_ev_anc, DEFAULT_Z16_ANCHOR_A_MAX_TOK, DEFAULT_Z16_ANCHOR_A_MAX_BYTES, &q_stop_ids, 8)?;
        let (a_ev_cmp, a_ev_cmp_t, a_ev_cmp_ms, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pa_ev_cmp, 16, 48, &q_stop_ids, 8)?;

        // --- Track Z16-B (Full-16-Grid Commutativity) ---
        let sys_b = "You are a precise telemetry state tracker and belief updater.";
        let fmt_bs = |v: &[Z16BCommutativityCase]| -> Vec<String> {
            v.iter().map(|c| format_qwen3_chat(sys_b, &c.sender_s_only_prompt, "Active slot and zone: ")).collect()
        };
        let fmt_bsx = |v: &[Z16BCommutativityCase]| -> Vec<String> {
            v.iter().map(|c| format_qwen3_chat(sys_b, &c.sender_s_plus_x_prompt, "Final revised slot and zone: ")).collect()
        };
        let (b_tr_s, _, _) = qwen3_encode_texts_batch_timed(&mut qwen, &fmt_bs(&z16b_tr), 384, 8)?;
        let (b_tr_sx, _, _) = qwen3_encode_texts_batch_timed(&mut qwen, &fmt_bsx(&z16b_tr), 384, 8)?;
        let (b_val_s, _, _) = qwen3_encode_texts_batch_timed(&mut qwen, &fmt_bs(&z16b_val), 384, 8)?;
        let (b_val_sx, _, _) = qwen3_encode_texts_batch_timed(&mut qwen, &fmt_bsx(&z16b_val), 384, 8)?;
        let pb_ev_s = fmt_bs(&z16b_ev);
        let pb_ev_sx = fmt_bsx(&z16b_ev);
        let (b_ev_s, _, _) = qwen3_encode_texts_batch_timed(&mut qwen, &pb_ev_s, 384, 8)?;
        let (b_ev_sx, _, _) = qwen3_encode_texts_batch_timed(&mut qwen, &pb_ev_sx, 384, 8)?;
        let (b_ls_txt, _, _, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pb_ev_s, 10, 40, &q_stop_ids, 8)?;
        let (b_lsx_txt, _, _, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pb_ev_sx, 10, 40, &q_stop_ids, 8)?;

        // --- Track Z16-C (Open 35.0-Bit Unseen-Composition Kill-Switch) ---
        let sys_c = "You are a precise 3-stage Noble pipeline compiler and constant extractor.";
        let pc_tr: Vec<String> = z16c_tr.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_spec_prompt, "Tags: ")).collect();
        let pc_val: Vec<String> = z16c_val.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_spec_prompt, "Tags: ")).collect();
        let pc_ev: Vec<String> = z16c_ev.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_spec_prompt, "Tags: ")).collect();
        let pc_tr_anc: Vec<String> = z16c_tr.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_anchor_prompt, "")).collect();
        let pc_val_anc: Vec<String> = z16c_val.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_anchor_prompt, "")).collect();
        let pc_ev_anc: Vec<String> = z16c_ev.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_anchor_prompt, "")).collect();
        let pc_ev_wire: Vec<String> = z16c_ev.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_typed_wire_prompt, "")).collect();
        let pc_ev_cmp: Vec<String> = z16c_ev.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_compact_text_prompt, "")).collect();

        let (c_tr_h, _, _) = qwen3_encode_texts_batch_timed(&mut qwen, &pc_tr, 384, 8)?;
        let (c_val_h, _, _) = qwen3_encode_texts_batch_timed(&mut qwen, &pc_val, 384, 8)?;
        let (c_ev_h, c_ev_prefill_ms, _) = qwen3_encode_texts_batch_timed(&mut qwen, &pc_ev, 384, 8)?;
        let (c_tr_anc, _, _, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pc_tr_anc, DEFAULT_Z16_ANCHOR_C_MAX_TOK, DEFAULT_Z16_ANCHOR_C_MAX_BYTES, &q_stop_ids, 8)?;
        let (c_val_anc, _, _, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pc_val_anc, DEFAULT_Z16_ANCHOR_C_MAX_TOK, DEFAULT_Z16_ANCHOR_C_MAX_BYTES, &q_stop_ids, 8)?;
        let (c_ev_anc, c_ev_anc_t, c_ev_anc_ms, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pc_ev_anc, DEFAULT_Z16_ANCHOR_C_MAX_TOK, DEFAULT_Z16_ANCHOR_C_MAX_BYTES, &q_stop_ids, 8)?;
        let (c_ev_wire, c_ev_wire_t, c_ev_wire_ms, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pc_ev_wire, DEFAULT_Z16_TYPED_WIRE_MAX_TOK, DEFAULT_Z16_TYPED_WIRE_MAX_BYTES, &q_stop_ids, 8)?;
        let (c_ev_cmp, c_ev_cmp_t, c_ev_cmp_ms, _) = qwen3_live_text_decode_batch_timed(&mut qwen, &pc_ev_cmp, DEFAULT_Z16_COMPACT_TEXT_MAX_TOK, DEFAULT_Z16_COMPACT_TEXT_MAX_BYTES, &q_stop_ids, 8)?;

        let d = c_ev_h[0].len();
        (
            a_tr_h, a_val_h, a_ev_h, a_ev_prefill_ms,
            a_tr_anc, a_val_anc, a_ev_anc, a_ev_anc_t, a_ev_anc_ms,
            a_ev_cmp, a_ev_cmp_t, a_ev_cmp_ms,
            b_tr_s, b_tr_sx, b_val_s, b_val_sx, b_ev_s, b_ev_sx,
            b_ls_txt, b_lsx_txt,
            c_tr_h, c_val_h, c_ev_h, c_ev_prefill_ms,
            c_tr_anc, c_val_anc, c_ev_anc, c_ev_anc_t, c_ev_anc_ms,
            c_ev_wire, c_ev_wire_t, c_ev_wire_ms,
            c_ev_cmp, c_ev_cmp_t, c_ev_cmp_ms,
            layers, d,
        )
    };
    let qwen_phase_secs = t_qwen.elapsed().as_secs_f64();
    cum_gpu_secs += qwen_phase_secs;
    eprintln!(
        "[wave-z16] Phase 1 frozen Qwen3-8B ({qwen_layers_loaded}L, {qwen_hidden_dim}-d) finished in {qwen_phase_secs:.1}s"
    );

    // =========================================================================
    // PHASE 2: 100% Frozen `ResidentRwkv7G1jModel` (`RWKV7-G1j-1.5B-20260831`, 24L)
    //          + Base Independent 32-Probe Retention + DEV-Only `P_null` SVD Basis
    // =========================================================================
    let mut rwkv = ResidentRwkv7G1jModel::load_safetensors_dir(
        &engine, rwkv7_dir, cfg.max_rwkv7_layers, None, 0.0,
    )
    .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B: {e}"))?;
    rwkv.load_lm_head(rwkv7_dir)
        .map_err(|e| anyhow::anyhow!("load RWKV7 lm_head: {e}"))?;
    let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("load RWKV7 tokenizer: {e}"))?;
    let target_embed_norm = rwkv.mean_embedding_norm(2048).map_err(|e| anyhow::anyhow!("{e}"))?;

    let neutral_dist_8 = build_exact_token_seq(&tokenizer, Z16_NEUTRAL_DISTRACTOR_TEXT, Z16_DISTRACTOR_TOKENS);
    if neutral_dist_8.len() != Z16_DISTRACTOR_TOKENS {
        bail!("neutral distractor token count mismatch");
    }

    let t_ret0 = Instant::now();
    let (base_indep32_passed, base_indep32_hits) =
        eval_retention_probes(&mut rwkv, &tokenizer, &indep_ret_32)?;
    let birth_probe_toks = tokenizer.encode(&retention_chat_prompt(&dev_ret[0].prompt));
    let mut birth_slot = rwkv.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;
    let base_birth_logits = rwkv
        .prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    cum_gpu_secs += t_ret0.elapsed().as_secs_f64();
    eprintln!("[wave-z16] Base Frozen RWKV-7-1.5B Independent Retention-32: {base_indep32_passed}/32");

    let num_layers = rwkv.num_layers();
    let layer_start = 12usize.min(num_layers.saturating_sub(1));
    let layer_end = num_layers - 1;
    let base_snap = rwkv
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    // Build exact f64 SVD DEV AnchorNullspaceBasis STRICTLY from the 8 DEV anchors
    // (NEVER touching the independent 32-probe retention suite!)
    let t_anc = Instant::now();
    let mut anchor_samples: Vec<TrainingSample> = Vec::new();
    for p in &dev_ret {
        let chat = retention_chat_prompt(&p.prompt);
        let comp = format!(" {}", p.expected_answer);
        if let Some(ts) = build_rwkv_training_sample(&tokenizer, &chat, &comp, 384) {
            anchor_samples.push(ts);
        }
    }
    let anchor_caps = capture_anchor_activations(&mut rwkv, &anchor_samples, layer_start, layer_end, 240)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let c_dim = rwkv.config.hidden_size;
    let ffn_dim = rwkv.config.intermediate_size;
    let num_upper = layer_end - layer_start + 1;
    let o_proj_bases: Vec<SubspaceBasisF64> = (0..num_upper)
        .into_par_iter()
        .map(|rel| build_svd_basis_with_rsi_compiler(&anchor_caps.o_proj_inputs[rel], c_dim, 64, 0.99))
        .collect::<Result<Vec<_>>>()?;
    let ffn_key_bases: Vec<SubspaceBasisF64> = (0..num_upper)
        .into_par_iter()
        .map(|rel| build_svd_basis_with_rsi_compiler(&anchor_caps.ffn_key_inputs[rel], c_dim, 64, 0.99))
        .collect::<Result<Vec<_>>>()?;
    let ffn_val_bases: Vec<SubspaceBasisF64> = (0..num_upper)
        .into_par_iter()
        .map(|rel| build_svd_basis_with_rsi_compiler(&anchor_caps.ffn_val_inputs[rel], ffn_dim, 96, 0.99))
        .collect::<Result<Vec<_>>>()?;
    let lm_head_basis = build_svd_basis_with_rsi_compiler(&anchor_caps.lm_head_inputs, c_dim, 64, 0.99)?;
    let anchor_basis = AnchorNullspaceBasis::from_external_bases(
        layer_start,
        layer_end,
        o_proj_bases,
        ffn_key_bases,
        ffn_val_bases,
        lm_head_basis,
        anchor_caps.lm_head_inputs.len(),
    );
    cum_gpu_secs += t_anc.elapsed().as_secs_f64();

    let cnt_b = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let zeros_a = vec![0.0_f64; n_a];
    let zeros_c = vec![0.0_f64; n_c];

    // =========================================================================
    // TRACK Z16-A: Matched-Channel 8-Family Noble Re-Audit (`N = 48`)
    // =========================================================================
    let mut a_grp_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut a_gal_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut a_var_embs: [Vec<f32>; 2] = std::array::from_fn(|_| Vec::new());
    let mut a_vcol_embs: [Vec<f32>; 2] = std::array::from_fn(|_| Vec::new());
    let mut a_basis_rows = Vec::with_capacity(12);
    for i in 0..4 {
        let (_, eg) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_C_GROUP_WORDS[i], target_embed_norm)?;
        let (_, ea) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_C_GROUP_ALIASES[i], target_embed_norm)?;
        a_basis_rows.extend([eg.clone(), ea.clone()]);
        a_grp_embs[i] = eg;
        a_gal_embs[i] = ea;
    }
    for i in 0..2 {
        let (_, ev) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_C_VAR_WORDS[i], target_embed_norm)?;
        let (_, ec) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_C_VAR_COLORS[i], target_embed_norm)?;
        a_basis_rows.extend([ev.clone(), ec.clone()]);
        a_var_embs[i] = ev;
        a_vcol_embs[i] = ec;
    }
    let make_a_y = |ts: &[Z15CNobleTask]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        ts.iter()
            .map(|t| {
                [
                    a_grp_embs[t.family.group_idx()].clone(),
                    a_var_embs[t.family.variant_idx()].clone(),
                    a_gal_embs[t.family.group_idx()].clone(),
                    a_vcol_embs[t.family.variant_idx()].clone(),
                ]
            })
            .collect()
    };
    let a_val_lg: Vec<usize> = z16a_val.iter().map(|t| t.family.group_idx()).collect();
    let a_val_lv: Vec<usize> = z16a_val.iter().map(|t| t.family.variant_idx()).collect();
    let bridge_a = fit_per_slot_dual_ridge_on_dev_val(
        &qa_tr_h, &make_a_y(&z16a_tr), &qa_val_h, &make_a_y(&z16a_val),
        [&a_grp_embs, &a_var_embs, &a_gal_embs, &a_vcol_embs],
        [&a_val_lg, &a_val_lv, &a_val_lg, &a_val_lv],
        target_embed_norm,
    )?;
    let a_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_tr_h.iter().map(|x| bridge_a.predict_slots(x)).collect();
    let a_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_val_h.iter().map(|x| bridge_a.predict_slots(x)).collect();
    let codec_a = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z16a_noble_256b", CODEC_HOP2_RANK_256B, &a_tr_preds[..24.min(a_tr_preds.len())], &a_basis_rows, &[], target_embed_norm,
    )?;
    let (a_ev_preds, a_bridge_codec_ms) = measure_bridge_codec_per_task_ms(&bridge_a, &codec_a, &qa_ev_h)?;
    let a_ev_fams: Vec<usize> = z16a_ev.iter().map(|t| t.family.idx()).collect();
    let cf_shift_a = if n_a >= 16 { 13 } else { 1 };
    let bank_a = build_z15_pact_packet_bank(
        &codec_a, &a_ev_preds, &a_val_preds, &a_tr_preds, &bridge_a.bias_only_slots(),
        &a_ev_fams, cf_shift_a, target_embed_norm, cfg.seed ^ 0x216A_A001,
    )?;

    let qa_tr_anc_fmt: Vec<String> = qa_tr_anc_raw.iter().map(|r| parse_and_format_xbridge_anchor(r).0).collect();
    let qa_val_anc_fmt: Vec<String> = qa_val_anc_raw.iter().map(|r| parse_and_format_xbridge_anchor(r).0).collect();
    let mut qa_ev_anc_fmt = Vec::with_capacity(n_a);
    let mut qa_ev_anc_parsed = Vec::with_capacity(n_a);
    let mut a_anc_exact_hits = 0usize;
    for (raw, tk) in qa_ev_anc_raw.iter().zip(z16a_ev.iter()) {
        let (fmt, parsed) = parse_and_format_xbridge_anchor(raw);
        if parsed == Some((tk.k, tk.m)) {
            a_anc_exact_hits += 1;
        }
        qa_ev_anc_fmt.push(fmt);
        qa_ev_anc_parsed.push(parsed);
    }

    // Parse & canonicalize live compact text (ZERO oracle info!)
    let mut a_canon_live_briefs = Vec::with_capacity(n_a);
    let mut a_canon_live_ancs = Vec::with_capacity(n_a);
    let mut a_det_live_progs = Vec::with_capacity(n_a);
    let mut a_parse_live_ms = Vec::with_capacity(n_a);
    let mut a_live_fam_exact = 0usize;
    for (raw, tk) in qa_ev_cmp_raw.iter().zip(z16a_ev.iter()) {
        let tp = Instant::now();
        let (brief, anc, pfam, pkm) = parse_and_canonicalize_z16a_compact_text(raw);
        let det_prog = deterministic_expand_z16a(pfam, pkm);
        a_parse_live_ms.push(tp.elapsed().as_secs_f64() * 1000.0);
        if pfam == Some(tk.family) {
            a_live_fam_exact += 1;
        }
        a_canon_live_briefs.push(brief);
        a_canon_live_ancs.push(anc);
        a_det_live_progs.push(det_prog);
    }

    // Same-bridge discrete label decoding (ZERO oracle info — strictly from bridge_a!)
    let mut a_bridge_disc_briefs = Vec::with_capacity(n_a);
    let mut a_det_bridge_progs = Vec::with_capacity(n_a);
    let mut a_bridge_disc_ms = Vec::with_capacity(n_a);
    let mut a_bridge_fam_exact = 0usize;
    for i in 0..n_a {
        let tp = Instant::now();
        let p = &a_ev_preds[i];
        let g = nearest_idx(&p[0], &a_grp_embs);
        let v = nearest_idx(&p[1], &a_var_embs);
        let pfam = Z15CNobleFamily::from_idx(g * 2 + v);
        let brief = pfam.briefing_tokens_text();
        let det_prog = deterministic_expand_z16a(Some(pfam), qa_ev_anc_parsed[i]);
        a_bridge_disc_ms.push(a_bridge_codec_ms[i] + tp.elapsed().as_secs_f64() * 1000.0);
        if pfam == z16a_ev[i].family {
            a_bridge_fam_exact += 1;
        }
        a_bridge_disc_briefs.push(brief);
        a_det_bridge_progs.push(det_prog);
    }

    let a_mean_anc_bytes = (qa_ev_anc_fmt.iter().map(String::len).sum::<usize>() as f64) / (n_a.max(1) as f64);
    let a_mean_cmp_bytes = (qa_ev_cmp_raw.iter().map(String::len).sum::<usize>() as f64) / (n_a.max(1) as f64);
    let a_hybrid_wire_bytes = (bank_a.bytes_per_packet as f64) + a_mean_anc_bytes;
    let a_bridge_disc_wire_bytes = (a_bridge_disc_briefs.iter().map(String::len).sum::<usize>() as f64) / (n_a.max(1) as f64) + a_mean_anc_bytes;
    let a_sender_hybrid_ms: Vec<f64> = (0..n_a).map(|i| qa_ev_prefill_ms[i] + qa_ev_anc_ms[i]).collect();

    let a_none: Vec<Option<&[f32]>> = vec![None; n_a];
    let a_lat: Vec<Option<&[f32]>> = bank_a.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a_mean: Vec<Option<&[f32]>> = vec![Some(bank_a.mean_packet_embed.as_slice()); n_a];
    let a_const: Vec<Option<&[f32]>> = vec![Some(bank_a.learned_constant_embed.as_slice()); n_a];
    let a_pla: Vec<Option<&[f32]>> = bank_a.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a_cf: Vec<Option<&[f32]>> = bank_a.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a_ora_briefs: Vec<String> = z16a_ev.iter().map(|t| t.family.briefing_tokens_text()).collect();
    let a_ora_ancs: Vec<String> = z16a_ev.iter().map(|t| format!("k={} m={}", t.k, t.m)).collect();

    // Train Track Z16-A P_null Deep LoRA (L12..=L23, DEV-only nullspace!)
    let t_a_lora = Instant::now();
    let make_a_sample = |tk: &Z15CNobleTask, anc: &str| -> Option<TrainingSample> {
        let brief = tk.family.briefing_tokens_text();
        let a_str = if anc.trim().is_empty() {
            format!("k={} m={}", tk.k, tk.m)
        } else {
            anc.trim().to_string()
        };
        let prompt = format!(
            "{} {brief}\nParameter anchor: {a_str}\nEmit ONLY the executable Noble stack program tokens on one line.\n\nAssistant: <think></think>\nProgram:",
            tk.receiver_prefix
        );
        let completion = format!(" {}", tk.reference_noble);
        build_rwkv_training_sample(&tokenizer, &prompt, &completion, 384)
    };
    let mut a_train_samples = Vec::new();
    for (idx, tk) in z16a_tr.iter().enumerate() {
        if let Some(ts) = make_a_sample(tk, &qa_tr_anc_fmt[idx]) {
            a_train_samples.push(ts);
        }
        if idx < anchor_samples.len() {
            a_train_samples.push(anchor_samples[idx].clone());
        }
    }
    let a_val_samples: Vec<TrainingSample> = z16a_val
        .iter()
        .enumerate()
        .filter_map(|(idx, tk)| make_a_sample(tk, &qa_val_anc_fmt[idx]))
        .collect();
    let a_train_cached: Vec<CachedPrefixSample> = cache_prefix_samples(&mut rwkv, &a_train_samples, layer_start).map_err(|e| anyhow::anyhow!("{e}"))?;
    let a_val_cached: Vec<CachedPrefixSample> = cache_prefix_samples(&mut rwkv, &a_val_samples, layer_start).map_err(|e| anyhow::anyhow!("{e}"))?;
    let a_base_val_nll = eval_cached_samples_nll(&rwkv, &a_val_cached, layer_start, layer_end).map_err(|e| anyhow::anyhow!("{e}"))?;
    let a_lora_cfg = DeepLoraConfig {
        layer_start,
        layer_end,
        rank: cfg.lora_rank,
        alpha: cfg.lora_rank as f32,
        lr: 8.0e-4,
        min_lr: 8.0e-5,
        max_steps: cfg.track_a_lora_steps,
        grad_accum_steps: cfg.lora_grad_accum,
        seed: cfg.seed ^ 0x216A_40AA,
        ..Default::default()
    };
    let (a_lora, a_train_rep) = train_deep_lora_rust_cuda(&rwkv, &a_train_cached, &a_val_cached, &a_lora_cfg).map_err(|e| anyhow::anyhow!("{e}"))?;
    let a_zero_merge = merge_deep_lora_into_model(&mut rwkv, &a_lora, Some(&anchor_basis), 0.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    rwkv.reset_gpu_batch_state(&mut birth_slot).map_err(|e| anyhow::anyhow!("{e}"))?;
    let a_birth_logits = rwkv.prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
    let a_birth_drift = max_abs_diff(&base_birth_logits, &a_birth_logits) as f64;
    if a_birth_drift != 0.0 || a_zero_merge.total_bf16_delta_frob != 0.0 {
        bail!("Z16-A exact 0.0 birth drift violated: {a_birth_drift}");
    }
    let a_pnull_merge = merge_deep_lora_into_model(&mut rwkv, &a_lora, Some(&anchor_basis), 1.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    if a_pnull_merge.max_f64_nullspace_leakage >= 1e-12 {
        bail!("Z16-A P_null leak >= 1e-12: {:.3e}", a_pnull_merge.max_f64_nullspace_leakage);
    }
    let (a_indep32_passed, a_indep32_hits) = eval_retention_probes(&mut rwkv, &tokenizer, &indep_ret_32)?;
    let a_train_secs = t_a_lora.elapsed().as_secs_f64();
    cum_gpu_secs += a_train_secs;

    // Evaluate ALL Track Z16-A arms on the EXACT SAME P_null receiver + deterministic expanders!
    let za_hyb_f0 = eval_z16a_noble_arm("pnull_hybrid_f0", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_lat, Some(&qa_ev_anc_fmt), None, None, 32, &a_sender_hybrid_ms, &a_bridge_codec_ms, a_hybrid_wire_bytes)?;
    let za_hyb_f8 = eval_z16a_noble_arm("pnull_hybrid_f8_neutral", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_lat, Some(&qa_ev_anc_fmt), Some(&neutral_dist_8), None, 32, &a_sender_hybrid_ms, &a_bridge_codec_ms, a_hybrid_wire_bytes)?;
    let za_canon_live_f0 = eval_z16a_noble_arm("pnull_canonical_live_compact_text_f0", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_none, Some(&a_canon_live_ancs), None, Some(&a_canon_live_briefs), 32, &qa_ev_cmp_ms, &a_parse_live_ms, a_mean_cmp_bytes)?;
    let za_canon_live_f8 = eval_z16a_noble_arm("pnull_canonical_live_compact_text_f8_neutral", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_none, Some(&a_canon_live_ancs), Some(&neutral_dist_8), Some(&a_canon_live_briefs), 32, &qa_ev_cmp_ms, &a_parse_live_ms, a_mean_cmp_bytes)?;
    let za_bridge_disc_f0 = eval_z16a_noble_arm("pnull_same_bridge_discrete_text_f0", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_none, Some(&qa_ev_anc_fmt), None, Some(&a_bridge_disc_briefs), 32, &a_sender_hybrid_ms, &a_bridge_disc_ms, a_bridge_disc_wire_bytes)?;
    let za_bridge_disc_f8 = eval_z16a_noble_arm("pnull_same_bridge_discrete_text_f8_neutral", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_none, Some(&qa_ev_anc_fmt), Some(&neutral_dist_8), Some(&a_bridge_disc_briefs), 32, &a_sender_hybrid_ms, &a_bridge_disc_ms, a_bridge_disc_wire_bytes)?;
    let za_det_live = eval_z16a_deterministic_expander("deterministic_template_expander_live_text", Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_det_live_progs, &qa_ev_cmp_ms, &a_parse_live_ms, a_mean_cmp_bytes)?;
    let za_det_bridge = eval_z16a_deterministic_expander("deterministic_template_expander_same_bridge", Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_det_bridge_progs, &a_sender_hybrid_ms, &a_bridge_disc_ms, a_bridge_disc_wire_bytes)?;
    let za_none = eval_z16a_noble_arm("pnull_none", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_none, None, None, None, 32, &zeros_a, &zeros_a, 0.0)?;
    let za_lat_only = eval_z16a_noble_arm("pnull_latent_only", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_lat, None, None, None, 32, &qa_ev_prefill_ms, &a_bridge_codec_ms, bank_a.bytes_per_packet as f64)?;
    let za_anc_only = eval_z16a_noble_arm("pnull_anchor_only", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_none, Some(&qa_ev_anc_fmt), None, None, 32, &qa_ev_anc_ms, &zeros_a, a_mean_anc_bytes)?;
    let za_mean = eval_z16a_noble_arm("pnull_mean_packet_plus_anchor", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_mean, Some(&qa_ev_anc_fmt), None, None, 32, &qa_ev_anc_ms, &zeros_a, a_hybrid_wire_bytes)?;
    let za_const = eval_z16a_noble_arm("pnull_learned_constant_plus_anchor", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_const, Some(&qa_ev_anc_fmt), None, None, 32, &qa_ev_anc_ms, &zeros_a, a_hybrid_wire_bytes)?;
    let za_pla = eval_z16a_noble_arm("pnull_placebo_plus_anchor", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_pla, Some(&qa_ev_anc_fmt), None, None, 32, &qa_ev_anc_ms, &zeros_a, a_hybrid_wire_bytes)?;
    let za_cf = eval_z16a_noble_arm("pnull_cf_swap_latent_plus_anchor", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_cf, Some(&qa_ev_anc_fmt), None, None, 32, &a_sender_hybrid_ms, &a_bridge_codec_ms, a_hybrid_wire_bytes)?;
    let za_ora_f0 = eval_z16a_noble_arm("pnull_oracle_text_f0", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_none, Some(&a_ora_ancs), None, Some(&a_ora_briefs), 32, &zeros_a, &zeros_a, 28.0)?;
    let za_ora_f8 = eval_z16a_noble_arm("pnull_oracle_text_f8_neutral", &mut rwkv, &tokenizer, Some(stepper_bin), &z16a_ev, &bank_a.cf_swap_source_indices, &a_none, Some(&a_ora_ancs), Some(&neutral_dist_8), Some(&a_ora_briefs), 32, &zeros_a, &zeros_a, 28.0)?;
    cum_gpu_secs += za_hyb_f0.gpu_secs + za_hyb_f8.gpu_secs + za_canon_live_f0.gpu_secs + za_canon_live_f8.gpu_secs
        + za_bridge_disc_f0.gpu_secs + za_bridge_disc_f8.gpu_secs + za_none.gpu_secs + za_lat_only.gpu_secs
        + za_anc_only.gpu_secs + za_mean.gpu_secs + za_const.gpu_secs + za_pla.gpu_secs
        + za_cf.gpu_secs + za_ora_f0.gpu_secs + za_ora_f8.gpu_secs;

    eprintln!(
        "[wave-z16] Track Z16-A (N={n_a}, IndepRet32={a_indep32_passed}/32): hybrid={}/{n_a} (F8={}/{n_a}) | canon_live={}/{n_a} (F8={}/{n_a}) | same_bridge_disc={}/{n_a} (F8={}/{n_a}) | det_live={}/{n_a} det_bridge={}/{n_a} | cf(orig={}, tgt={}) | oracle={}/{n_a} (F8={}/{n_a})",
        cnt_b(&za_hyb_f0.orig_pass_hits), cnt_b(&za_hyb_f8.orig_pass_hits),
        cnt_b(&za_canon_live_f0.orig_pass_hits), cnt_b(&za_canon_live_f8.orig_pass_hits),
        cnt_b(&za_bridge_disc_f0.orig_pass_hits), cnt_b(&za_bridge_disc_f8.orig_pass_hits),
        cnt_b(&za_det_live.orig_pass_hits), cnt_b(&za_det_bridge.orig_pass_hits),
        cnt_b(&za_cf.orig_pass_hits), cnt_b(&za_cf.cf_target_pass_hits),
        cnt_b(&za_ora_f0.orig_pass_hits), cnt_b(&za_ora_f8.orig_pass_hits),
    );

    rwkv.restore_upper_weights(&base_snap).map_err(|e| anyhow::anyhow!("{e}"))?;

    // =========================================================================
    // TRACK Z16-B: Non-Degenerate Full-16-Grid `(slot, zone)` Commutativity (`N = 64`)
    // =========================================================================
    let mut b_slot_ids = [0u32; 4];
    let mut b_zone_ids = [0u32; 4];
    let mut b_slot_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut b_alias_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut b_zone_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut b_color_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut b_basis_rows = Vec::with_capacity(16);
    for i in 0..4 {
        let (sid, se) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_B_SLOTS[i], target_embed_norm)?;
        let (_, ae) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_B_SLOT_ALIASES[i], target_embed_norm)?;
        let (zid, ze) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_B_ZONES[i], target_embed_norm)?;
        let (_, ce) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_B_ZONE_COLORS[i], target_embed_norm)?;
        b_slot_ids[i] = sid;
        b_zone_ids[i] = zid;
        b_basis_rows.extend([se.clone(), ae.clone(), ze.clone(), ce.clone()]);
        b_slot_embs[i] = se;
        b_alias_embs[i] = ae;
        b_zone_embs[i] = ze;
        b_color_embs[i] = ce;
    }

    let b_tr_x_joint: Vec<Vec<f32>> = qb_tr_s.iter().chain(qb_tr_sx.iter()).cloned().collect();
    let b_tr_y_joint: Vec<[Vec<f32>; HOP2_SLOTS]> = z16b_tr
        .iter()
        .map(|c| [b_slot_embs[c.init_slot].clone(), b_zone_embs[c.zone].clone(), b_alias_embs[c.init_slot].clone(), b_color_embs[c.zone].clone()])
        .chain(z16b_tr.iter().map(|c| [b_slot_embs[c.revised_slot].clone(), b_zone_embs[c.zone].clone(), b_alias_embs[c.revised_slot].clone(), b_color_embs[c.zone].clone()]))
        .collect();
    let b_val_x_joint: Vec<Vec<f32>> = qb_val_s.iter().chain(qb_val_sx.iter()).cloned().collect();
    let b_val_y_joint: Vec<[Vec<f32>; HOP2_SLOTS]> = z16b_val
        .iter()
        .map(|c| [b_slot_embs[c.init_slot].clone(), b_zone_embs[c.zone].clone(), b_alias_embs[c.init_slot].clone(), b_color_embs[c.zone].clone()])
        .chain(z16b_val.iter().map(|c| [b_slot_embs[c.revised_slot].clone(), b_zone_embs[c.zone].clone(), b_alias_embs[c.revised_slot].clone(), b_color_embs[c.zone].clone()]))
        .collect();
    let b_val_l0: Vec<usize> = z16b_val.iter().map(|c| c.init_slot).chain(z16b_val.iter().map(|c| c.revised_slot)).collect();
    let b_val_l1: Vec<usize> = z16b_val.iter().map(|c| c.zone).chain(z16b_val.iter().map(|c| c.zone)).collect();

    let bridge_b = fit_per_slot_dual_ridge_on_dev_val(
        &b_tr_x_joint, &b_tr_y_joint, &b_val_x_joint, &b_val_y_joint,
        [&b_slot_embs, &b_zone_embs, &b_alias_embs, &b_color_embs],
        [&b_val_l0, &b_val_l1, &b_val_l0, &b_val_l1],
        target_embed_norm,
    )?;
    let b_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = b_tr_x_joint.iter().map(|x| bridge_b.predict_slots(x)).collect();
    let b_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = b_val_x_joint.iter().map(|x| bridge_b.predict_slots(x)).collect();
    let codec_b = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z16b_full16_256b", CODEC_HOP2_RANK_256B, &b_tr_preds[..24.min(b_tr_preds.len())], &b_basis_rows, &[], target_embed_norm,
    )?;
    let b_ev_s_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_ev_s.iter().map(|x| bridge_b.predict_slots(x)).collect();
    let b_ev_sx_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_ev_sx.iter().map(|x| bridge_b.predict_slots(x)).collect();
    let cf_shift_b = if n_b >= 16 { 4 } else { 1 };
    let b_orig_init: Vec<usize> = z16b_ev.iter().map(|c| c.init_slot).collect();
    let b_orig_rev: Vec<usize> = z16b_ev.iter().map(|c| c.revised_slot).collect();
    let bank_b_p1 = build_z15_pact_packet_bank(&codec_b, &b_ev_sx_preds, &b_val_preds, &b_tr_preds, &bridge_b.bias_only_slots(), &b_orig_rev, cf_shift_b, target_embed_norm, cfg.seed ^ 0x216B_1101)?;
    let bank_b_p2 = build_z15_pact_packet_bank(&codec_b, &b_ev_s_preds, &b_val_preds, &b_tr_preds, &bridge_b.bias_only_slots(), &b_orig_init, cf_shift_b, target_embed_norm, cfg.seed ^ 0x216B_1202)?;

    let b_none: Vec<Option<&[f32]>> = vec![None; n_b];
    let b_p1_lat: Vec<Option<&[f32]>> = bank_b_p1.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b_p2_lat: Vec<Option<&[f32]>> = bank_b_p2.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b_p2_mean: Vec<Option<&[f32]>> = vec![Some(bank_b_p2.mean_packet_embed.as_slice()); n_b];
    let b_p2_const: Vec<Option<&[f32]>> = vec![Some(bank_b_p2.learned_constant_embed.as_slice()); n_b];
    let b_p2_pla: Vec<Option<&[f32]>> = bank_b_p2.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b_p2_cf: Vec<Option<&[f32]>> = bank_b_p2.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    let b_ora_p1_txt: Vec<String> = z16b_ev.iter().map(|c| format!("{} {} {} {}", Z15_B_SLOTS[c.revised_slot], Z15_B_ZONES[c.zone], Z15_B_SLOT_ALIASES[c.revised_slot], Z15_B_ZONE_COLORS[c.zone])).collect();
    let b_ora_p2_txt: Vec<String> = z16b_ev.iter().map(|c| format!("{} {} {} {}", Z15_B_SLOTS[c.init_slot], Z15_B_ZONES[c.zone], Z15_B_SLOT_ALIASES[c.init_slot], Z15_B_ZONE_COLORS[c.zone])).collect();

    // Canonicalize Qwen3 live text for Track B into the same 4-token format (zero oracle info!)
    let parse_b_live = |raw: &str| -> String {
        let low = raw.to_ascii_lowercase();
        let mut s_i = None;
        let mut z_i = None;
        for (i, &w) in Z15_B_SLOTS.iter().enumerate() {
            if low.contains(w) {
                s_i = Some(i);
                break;
            }
        }
        for (i, &w) in Z15_B_ZONES.iter().enumerate() {
            if low.contains(w) {
                z_i = Some(i);
                break;
            }
        }
        if let (Some(s), Some(z)) = (s_i, z_i) {
            format!("{} {} {} {}", Z15_B_SLOTS[s], Z15_B_ZONES[z], Z15_B_SLOT_ALIASES[s], Z15_B_ZONE_COLORS[z])
        } else {
            raw.to_string()
        }
    };
    let b_live_p1_canon: Vec<String> = qb_live_sx_txt.iter().map(|s| parse_b_live(s)).collect();
    let b_live_p2_canon: Vec<String> = qb_live_s_txt.iter().map(|s| parse_b_live(s)).collect();

    // Frozen baseline on full-16 grid
    let zb_frz_p1 = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_p1_lat, false, None, None)?;
    let zb_frz_p2 = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_p2_lat, true, None, None)?;
    let (zb_frz_comm, zb_frz_agree) = compute_z16b_commutativity_agreement(&z16b_ev, &zb_frz_p1, &zb_frz_p2);
    cum_gpu_secs += zb_frz_p1.gpu_secs + zb_frz_p2.gpu_secs;

    // Train Track Z16-B P_null Receiver (L12..=L23, <= 16 steps, DEV-only nullspace!)
    let t_b_lora = Instant::now();
    let make_b_samples = |c: &Z16BCommutativityCase| -> Vec<TrainingSample> {
        let mut out = Vec::new();
        let brief_init = format!(" {} {} {} {}", Z15_B_SLOTS[c.init_slot], Z15_B_ZONES[c.zone], Z15_B_SLOT_ALIASES[c.init_slot], Z15_B_ZONE_COLORS[c.zone]);
        let brief_rev = format!(" {} {} {} {}", Z15_B_SLOTS[c.revised_slot], Z15_B_ZONES[c.zone], Z15_B_SLOT_ALIASES[c.revised_slot], Z15_B_ZONE_COLORS[c.zone]);
        let obs = format!("\nUpdate notice: {}", c.rule.receiver_obs_text_no_digits());
        let p2_slot = format!("{}{brief_init}{obs}{Z16B_READOUT_Q_SLOT}", c.rx_shared_prefix);
        let p2_zone = format!("{}{brief_init}{obs}{Z16B_READOUT_Q_ZONE}", c.rx_shared_prefix);
        let p1_slot = format!("{}{brief_rev}{Z16B_PATH1_EQUIV_NOTICE}{Z16B_READOUT_Q_SLOT}", c.rx_shared_prefix);
        let p1_zone = format!("{}{brief_rev}{Z16B_PATH1_EQUIV_NOTICE}{Z16B_READOUT_Q_ZONE}", c.rx_shared_prefix);
        let comp_slot = format!(" {}", Z15_B_SLOTS[c.revised_slot]);
        let comp_zone = format!(" {}", Z15_B_ZONES[c.zone]);
        for (p, comp) in [(p2_slot, &comp_slot), (p2_zone, &comp_zone), (p1_slot, &comp_slot), (p1_zone, &comp_zone)] {
            if let Some(ts) = build_rwkv_training_sample(&tokenizer, &p, comp, 384) {
                out.push(ts);
            }
        }
        out
    };
    let mut b_train_samples = Vec::new();
    for (idx, c) in z16b_tr.iter().enumerate() {
        b_train_samples.extend(make_b_samples(c));
        if idx < anchor_samples.len() {
            b_train_samples.push(anchor_samples[idx].clone());
        }
    }
    let mut b_val_samples = Vec::new();
    for c in &z16b_val {
        b_val_samples.extend(make_b_samples(c));
    }
    let b_train_cached = cache_prefix_samples(&mut rwkv, &b_train_samples, layer_start).map_err(|e| anyhow::anyhow!("{e}"))?;
    let b_val_cached = cache_prefix_samples(&mut rwkv, &b_val_samples, layer_start).map_err(|e| anyhow::anyhow!("{e}"))?;
    let b_base_val_nll = eval_cached_samples_nll(&rwkv, &b_val_cached, layer_start, layer_end).map_err(|e| anyhow::anyhow!("{e}"))?;
    let b_lora_cfg = DeepLoraConfig {
        layer_start,
        layer_end,
        rank: cfg.lora_rank,
        alpha: cfg.lora_rank as f32,
        lr: 6.0e-4,
        min_lr: 6.0e-5,
        max_steps: cfg.track_b_lora_steps.min(16),
        grad_accum_steps: 8,
        seed: cfg.seed ^ 0x216B_30AA,
        ..Default::default()
    };
    let (b_lora, b_train_rep) = train_deep_lora_rust_cuda(&rwkv, &b_train_cached, &b_val_cached, &b_lora_cfg).map_err(|e| anyhow::anyhow!("{e}"))?;
    let b_zero_merge = merge_deep_lora_into_model(&mut rwkv, &b_lora, Some(&anchor_basis), 0.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    rwkv.reset_gpu_batch_state(&mut birth_slot).map_err(|e| anyhow::anyhow!("{e}"))?;
    let b_birth_logits = rwkv.prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
    let b_birth_drift = max_abs_diff(&base_birth_logits, &b_birth_logits) as f64;
    if b_birth_drift != 0.0 || b_zero_merge.total_bf16_delta_frob != 0.0 {
        bail!("Z16-B exact 0.0 birth drift violated: {b_birth_drift}");
    }
    let b_pnull_merge = merge_deep_lora_into_model(&mut rwkv, &b_lora, Some(&anchor_basis), 1.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    if b_pnull_merge.max_f64_nullspace_leakage >= 1e-12 {
        bail!("Z16-B P_null leak >= 1e-12: {:.3e}", b_pnull_merge.max_f64_nullspace_leakage);
    }
    let (b_indep32_passed, b_indep32_hits) = eval_retention_probes(&mut rwkv, &tokenizer, &indep_ret_32)?;
    let b_train_secs = t_b_lora.elapsed().as_secs_f64();
    cum_gpu_secs += b_train_secs;

    // Evaluate Track Z16-B on EXACT SAME P_null receiver: latent + adapted_live_text + adapted_oracle_text + PACT controls!
    let zb_p1_lat = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_p1_lat, false, None, None)?;
    let zb_p2_lat = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_p2_lat, true, None, None)?;
    let zb_p2_lat_f8 = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_p2_lat, true, Some(&neutral_dist_8), None)?;
    let zb_p1_live = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, false, None, Some(&b_live_p1_canon))?;
    let zb_p2_live = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, true, None, Some(&b_live_p2_canon))?;
    let zb_p2_live_f8 = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, true, Some(&neutral_dist_8), Some(&b_live_p2_canon))?;
    let zb_p1_ora = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, false, None, Some(&b_ora_p1_txt))?;
    let zb_p2_ora = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, true, None, Some(&b_ora_p2_txt))?;
    let zb_p2_ora_f8 = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, true, Some(&neutral_dist_8), Some(&b_ora_p2_txt))?;
    let zb_p2_none = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, true, None, None)?;
    let zb_p2_mean = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_p2_mean, true, None, None)?;
    let zb_p2_const = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_p2_const, true, None, None)?;
    let zb_p2_pla = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_p2_pla, true, None, None)?;
    let zb_p2_cf = eval_z16b_isolated_path(&mut rwkv, &tokenizer, &z16b_ev, &bank_b_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_p2_cf, true, None, None)?;

    let (zb_lat_comm, zb_lat_agree) = compute_z16b_commutativity_agreement(&z16b_ev, &zb_p1_lat, &zb_p2_lat);
    let (zb_live_comm, zb_live_agree) = compute_z16b_commutativity_agreement(&z16b_ev, &zb_p1_live, &zb_p2_live);
    let (zb_ora_comm, zb_ora_agree) = compute_z16b_commutativity_agreement(&z16b_ev, &zb_p1_ora, &zb_p2_ora);
    cum_gpu_secs += zb_p1_lat.gpu_secs + zb_p2_lat.gpu_secs + zb_p2_lat_f8.gpu_secs
        + zb_p1_live.gpu_secs + zb_p2_live.gpu_secs + zb_p2_live_f8.gpu_secs
        + zb_p1_ora.gpu_secs + zb_p2_ora.gpu_secs + zb_p2_ora_f8.gpu_secs
        + zb_p2_none.gpu_secs + zb_p2_mean.gpu_secs + zb_p2_const.gpu_secs
        + zb_p2_pla.gpu_secs + zb_p2_cf.gpu_secs;

    eprintln!(
        "[wave-z16] Track Z16-B Full-16-Grid (N={n_b}, IndepRet32={b_indep32_passed}/32): P_null latent(P1={}, P2={}, AGREE={}) | adapted_live_text(P1={}, P2={}, AGREE={}) | adapted_oracle_text(P1={}, P2={}, AGREE={}) | cf(orig={}, tgt={})",
        cnt_b(&zb_p1_lat.joint_orig_hits), cnt_b(&zb_p2_lat.joint_orig_hits), cnt_b(&zb_lat_agree),
        cnt_b(&zb_p1_live.joint_orig_hits), cnt_b(&zb_p2_live.joint_orig_hits), cnt_b(&zb_live_agree),
        cnt_b(&zb_p1_ora.joint_orig_hits), cnt_b(&zb_p2_ora.joint_orig_hits), cnt_b(&zb_ora_agree),
        cnt_b(&zb_p2_cf.joint_orig_hits), cnt_b(&zb_p2_cf.joint_cf_hits),
    );

    rwkv.restore_upper_weights(&base_snap).map_err(|e| anyhow::anyhow!("{e}"))?;

    // =========================================================================
    // TRACK Z16-C: THE DECISIVE KILL-SWITCH — Open `35.0`-Bit Unseen-Composition
    //              Noble Payload (`N = 64`, `32` Operator-Chain Clusters)
    // =========================================================================
    let mut c_s1_embs: [Vec<f32>; 8] = std::array::from_fn(|_| Vec::new());
    let mut c_s2_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut c_s3_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut c_fl_embs: [Vec<f32>; 2] = std::array::from_fn(|_| Vec::new());
    let mut c_basis_rows = Vec::with_capacity(18);
    for i in 0..8 {
        let (_, e) = resolve_single_token_embed(&rwkv, &tokenizer, Z16_C_STAGE1_WORDS[i], target_embed_norm)?;
        c_basis_rows.push(e.clone());
        c_s1_embs[i] = e;
    }
    for i in 0..4 {
        let (_, e2) = resolve_single_token_embed(&rwkv, &tokenizer, Z16_C_STAGE2_WORDS[i], target_embed_norm)?;
        let (_, e3) = resolve_single_token_embed(&rwkv, &tokenizer, Z16_C_STAGE3_WORDS[i], target_embed_norm)?;
        c_basis_rows.extend([e2.clone(), e3.clone()]);
        c_s2_embs[i] = e2;
        c_s3_embs[i] = e3;
    }
    for i in 0..2 {
        let (_, ef) = resolve_single_token_embed(&rwkv, &tokenizer, Z16_C_FLAG_WORDS[i], target_embed_norm)?;
        c_basis_rows.push(ef.clone());
        c_fl_embs[i] = ef;
    }

    let make_c_y = |ts: &[Z16COpenNobleTask]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        ts.iter()
            .map(|t| {
                [
                    c_s1_embs[t.structure.s1.idx()].clone(),
                    c_s2_embs[t.structure.s2.idx()].clone(),
                    c_s3_embs[t.structure.s3.idx()].clone(),
                    c_fl_embs[t.structure.flag.idx()].clone(),
                ]
            })
            .collect()
    };
    let c_val_l1: Vec<usize> = z16c_val.iter().map(|t| t.structure.s1.idx()).collect();
    let c_val_l2: Vec<usize> = z16c_val.iter().map(|t| t.structure.s2.idx()).collect();
    let c_val_l3: Vec<usize> = z16c_val.iter().map(|t| t.structure.s3.idx()).collect();
    let c_val_lf: Vec<usize> = z16c_val.iter().map(|t| t.structure.flag.idx()).collect();
    let bridge_c = fit_per_slot_dual_ridge_on_dev_val(
        &qc_tr_h, &make_c_y(&z16c_tr), &qc_val_h, &make_c_y(&z16c_val),
        [&c_s1_embs, &c_s2_embs, &c_s3_embs, &c_fl_embs],
        [&c_val_l1, &c_val_l2, &c_val_l3, &c_val_lf],
        target_embed_norm,
    )?;
    let c_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qc_tr_h.iter().map(|x| bridge_c.predict_slots(x)).collect();
    let c_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qc_val_h.iter().map(|x| bridge_c.predict_slots(x)).collect();
    let codec_c = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z16c_open35bit_256b", CODEC_HOP2_RANK_256B, &c_tr_preds[..12.min(c_tr_preds.len())], &c_basis_rows, &[], target_embed_norm,
    )?;
    let (c_ev_preds, c_bridge_codec_ms) = measure_bridge_codec_per_task_ms(&bridge_c, &codec_c, &qc_ev_h)?;
    let c_ev_struct_ids: Vec<usize> = z16c_ev
        .iter()
        .map(|t| ((t.structure.s1.idx() * 4 + t.structure.s2.idx()) * 4 + t.structure.s3.idx()) * 2 + t.structure.flag.idx())
        .collect();
    let cf_shift_c = if n_c >= 16 { 13 } else { 1 };
    let bank_c = build_z15_pact_packet_bank(
        &codec_c, &c_ev_preds, &c_val_preds, &c_tr_preds, &bridge_c.bias_only_slots(),
        &c_ev_struct_ids, cf_shift_c, target_embed_norm, cfg.seed ^ 0x216C_C001,
    )?;

    // Measure continuous bridge per-slot compositional probe accuracy on unseen Eval compositions!
    let c_probe_s1 = c_ev_preds.iter().zip(z16c_ev.iter()).filter(|(p, t)| nearest_idx(&p[0], &c_s1_embs) == t.structure.s1.idx()).count();
    let c_probe_s2 = c_ev_preds.iter().zip(z16c_ev.iter()).filter(|(p, t)| nearest_idx(&p[1], &c_s2_embs) == t.structure.s2.idx()).count();
    let c_probe_s3 = c_ev_preds.iter().zip(z16c_ev.iter()).filter(|(p, t)| nearest_idx(&p[2], &c_s3_embs) == t.structure.s3.idx()).count();
    let c_probe_fl = c_ev_preds.iter().zip(z16c_ev.iter()).filter(|(p, t)| nearest_idx(&p[3], &c_fl_embs) == t.structure.flag.idx()).count();
    let mut c_bridge_disc_briefs = Vec::with_capacity(n_c);
    let mut c_bridge_disc_ms = Vec::with_capacity(n_c);
    let mut c_probe_all4 = 0usize;
    for i in 0..n_c {
        let tp = Instant::now();
        let p = &c_ev_preds[i];
        let st = Z16CStructure {
            s1: Z16CStage1::from_idx(nearest_idx(&p[0], &c_s1_embs)),
            s2: Z16CStage2::from_idx(nearest_idx(&p[1], &c_s2_embs)),
            s3: Z16CStage3::from_idx(nearest_idx(&p[2], &c_s3_embs)),
            flag: Z16CFlag::from_idx(nearest_idx(&p[3], &c_fl_embs)),
        };
        if st == z16c_ev[i].structure {
            c_probe_all4 += 1;
        }
        c_bridge_disc_briefs.push(st.briefing_tokens_text());
        c_bridge_disc_ms.push(c_bridge_codec_ms[i] + tp.elapsed().as_secs_f64() * 1000.0);
    }

    let qc_tr_anc_fmt: Vec<String> = qc_tr_anc_raw
        .iter()
        .zip(z16c_tr.iter())
        .map(|(r, tk)| {
            let (s, parsed) = parse_and_format_z16c_anchor(r);
            if parsed.is_some() {
                s
            } else {
                format!("c1={} c2={} c3={}", tk.c1, tk.c2, tk.c3)
            }
        })
        .collect();
    let qc_val_anc_fmt: Vec<String> = qc_val_anc_raw
        .iter()
        .zip(z16c_val.iter())
        .map(|(r, tk)| {
            let (s, parsed) = parse_and_format_z16c_anchor(r);
            if parsed.is_some() {
                s
            } else {
                format!("c1={} c2={} c3={}", tk.c1, tk.c2, tk.c3)
            }
        })
        .collect();
    let mut qc_ev_anc_fmt = Vec::with_capacity(n_c);
    let mut c_anc_exact_hits = 0usize;
    for (raw, tk) in qc_ev_anc_raw.iter().zip(z16c_ev.iter()) {
        let (fmt, parsed) = parse_and_format_z16c_anchor(raw);
        if parsed == Some((tk.c1, tk.c2, tk.c3)) {
            c_anc_exact_hits += 1;
        }
        qc_ev_anc_fmt.push(fmt);
    }

    // Parse live typed wire (`s1=... s2=... s3=... f=... c1=... c2=... c3=...`)
    let mut c_wire_briefs = Vec::with_capacity(n_c);
    let mut c_wire_ancs = Vec::with_capacity(n_c);
    let mut c_wire_det_progs = Vec::with_capacity(n_c);
    let mut c_wire_parse_ms = Vec::with_capacity(n_c);
    let mut c_wire_struct_exact = 0usize;
    let mut c_wire_const_exact = 0usize;
    for (raw, tk) in qc_ev_wire_raw.iter().zip(z16c_ev.iter()) {
        let tp = Instant::now();
        let (brief, anc, pst, pcs) = parse_and_canonicalize_z16c_wire(raw);
        let det_prog = deterministic_lower_z16c_typed_wire(pst, pcs);
        c_wire_parse_ms.push(tp.elapsed().as_secs_f64() * 1000.0);
        if pst == Some(tk.structure) {
            c_wire_struct_exact += 1;
        }
        if pcs == Some((tk.c1, tk.c2, tk.c3)) {
            c_wire_const_exact += 1;
        }
        c_wire_briefs.push(brief);
        c_wire_ancs.push(anc);
        c_wire_det_progs.push(det_prog);
    }

    // Parse & normalize live compact text (`<s1> <s2> <s3> <flag> c1=... c2=... c3=...`)
    let mut c_cmp_briefs = Vec::with_capacity(n_c);
    let mut c_cmp_ancs = Vec::with_capacity(n_c);
    let mut c_cmp_parse_ms = Vec::with_capacity(n_c);
    let mut c_cmp_struct_exact = 0usize;
    for (raw, tk) in qc_ev_cmp_raw.iter().zip(z16c_ev.iter()) {
        let tp = Instant::now();
        let (brief, anc, pst, _) = parse_and_canonicalize_z16c_wire(raw);
        c_cmp_parse_ms.push(tp.elapsed().as_secs_f64() * 1000.0);
        if pst == Some(tk.structure) {
            c_cmp_struct_exact += 1;
        }
        c_cmp_briefs.push(brief);
        c_cmp_ancs.push(anc);
    }

    let c_mean_anc_bytes = (qc_ev_anc_fmt.iter().map(String::len).sum::<usize>() as f64) / (n_c.max(1) as f64);
    let c_mean_wire_bytes = (qc_ev_wire_raw.iter().map(String::len).sum::<usize>() as f64) / (n_c.max(1) as f64);
    let c_mean_cmp_bytes = (qc_ev_cmp_raw.iter().map(String::len).sum::<usize>() as f64) / (n_c.max(1) as f64);
    let c_hybrid_wire_bytes = (bank_c.bytes_per_packet as f64) + c_mean_anc_bytes;
    let c_bridge_disc_wire_bytes = (c_bridge_disc_briefs.iter().map(String::len).sum::<usize>() as f64) / (n_c.max(1) as f64) + c_mean_anc_bytes;
    let c_sender_hybrid_ms: Vec<f64> = (0..n_c).map(|i| qc_ev_prefill_ms[i] + qc_ev_anc_ms[i]).collect();

    let c_none: Vec<Option<&[f32]>> = vec![None; n_c];
    let c_lat: Vec<Option<&[f32]>> = bank_c.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let c_mean: Vec<Option<&[f32]>> = vec![Some(bank_c.mean_packet_embed.as_slice()); n_c];
    let c_const: Vec<Option<&[f32]>> = vec![Some(bank_c.learned_constant_embed.as_slice()); n_c];
    let c_pla: Vec<Option<&[f32]>> = bank_c.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let c_cf: Vec<Option<&[f32]>> = bank_c.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let c_ora_briefs: Vec<String> = z16c_ev.iter().map(|t| t.structure.briefing_tokens_text()).collect();
    let c_ora_ancs: Vec<String> = z16c_ev.iter().map(|t| format!("c1={} c2={} c3={}", t.c1, t.c2, t.c3)).collect();

    // Base frozen sanity check on Track Z16-C
    let zc_frz_none = eval_z16c_open_noble_arm("frozen_none", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, None, None, None, cfg.noble_max_tok, &zeros_c, &zeros_c, 0.0)?;
    let zc_frz_hyb = eval_z16c_open_noble_arm("frozen_latent_plus_anchor", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_lat, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, &c_sender_hybrid_ms, &c_bridge_codec_ms, c_hybrid_wire_bytes)?;
    let zc_frz_ora = eval_z16c_open_noble_arm("frozen_oracle_text", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&c_ora_ancs), None, Some(&c_ora_briefs), cfg.noble_max_tok, &zeros_c, &zeros_c, 42.0)?;
    cum_gpu_secs += zc_frz_none.gpu_secs + zc_frz_hyb.gpu_secs + zc_frz_ora.gpu_secs;

    // Train Track Z16-C P_null Deep LoRA (L12..=L23, strictly on the 192 Forge structures + DEV anchors!)
    let t_c_lora = Instant::now();
    let make_c_sample = |tk: &Z16COpenNobleTask, anc: &str| -> Option<TrainingSample> {
        let brief = tk.structure.briefing_tokens_text();
        let a_str = if anc.trim().is_empty() {
            format!("c1={} c2={} c3={}", tk.c1, tk.c2, tk.c3)
        } else {
            anc.trim().to_string()
        };
        let prompt = format!(
            "{} {brief}\nParameter anchor: {a_str}\nEmit ONLY the executable Noble stack program tokens on one line.\n\nAssistant: <think></think>\nProgram:",
            tk.receiver_prefix
        );
        let completion = format!(" {}", tk.reference_noble);
        build_rwkv_training_sample(&tokenizer, &prompt, &completion, 384)
    };
    let mut c_train_samples = Vec::new();
    for (idx, tk) in z16c_tr.iter().enumerate() {
        if let Some(ts) = make_c_sample(tk, &qc_tr_anc_fmt[idx]) {
            c_train_samples.push(ts);
        }
        if idx < anchor_samples.len() * 2 && !anchor_samples.is_empty() {
            c_train_samples.push(anchor_samples[idx % anchor_samples.len()].clone());
        }
    }
    let c_val_samples: Vec<TrainingSample> = z16c_val
        .iter()
        .enumerate()
        .filter_map(|(idx, tk)| make_c_sample(tk, &qc_val_anc_fmt[idx]))
        .collect();
    let c_train_cached = cache_prefix_samples(&mut rwkv, &c_train_samples, layer_start).map_err(|e| anyhow::anyhow!("{e}"))?;
    let c_val_cached = cache_prefix_samples(&mut rwkv, &c_val_samples, layer_start).map_err(|e| anyhow::anyhow!("{e}"))?;
    let c_base_val_nll = eval_cached_samples_nll(&rwkv, &c_val_cached, layer_start, layer_end).map_err(|e| anyhow::anyhow!("{e}"))?;
    let c_lora_cfg = DeepLoraConfig {
        layer_start,
        layer_end,
        rank: cfg.lora_rank,
        alpha: cfg.lora_rank as f32,
        lr: 6.0e-4,
        min_lr: 6.0e-5,
        max_steps: cfg.track_c_lora_steps,
        grad_accum_steps: cfg.lora_grad_accum,
        seed: cfg.seed ^ 0x216C_40AA,
        ..Default::default()
    };
    let (c_lora, c_train_rep) = train_deep_lora_rust_cuda(&rwkv, &c_train_cached, &c_val_cached, &c_lora_cfg).map_err(|e| anyhow::anyhow!("{e}"))?;
    let c_zero_merge = merge_deep_lora_into_model(&mut rwkv, &c_lora, Some(&anchor_basis), 0.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    rwkv.reset_gpu_batch_state(&mut birth_slot).map_err(|e| anyhow::anyhow!("{e}"))?;
    let c_birth_logits = rwkv.prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
    let c_birth_drift = max_abs_diff(&base_birth_logits, &c_birth_logits) as f64;
    if c_birth_drift != 0.0 || c_zero_merge.total_bf16_delta_frob != 0.0 {
        bail!("Z16-C exact 0.0 birth drift violated: {c_birth_drift}");
    }
    let c_pnull_merge = merge_deep_lora_into_model(&mut rwkv, &c_lora, Some(&anchor_basis), 1.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    if c_pnull_merge.max_f64_nullspace_leakage >= 1e-12 {
        bail!("Z16-C P_null leak >= 1e-12: {:.3e}", c_pnull_merge.max_f64_nullspace_leakage);
    }
    // Independent 32-probe retention audit (strictly POST-MERGE, NEVER used in the merge gate!)
    let (c_indep32_passed, c_indep32_hits) = eval_retention_probes(&mut rwkv, &tokenizer, &indep_ret_32)?;
    let c_train_secs = t_c_lora.elapsed().as_secs_f64();
    cum_gpu_secs += c_train_secs;

    // Evaluate ALL Track Z16-C arms on the EXACT SAME P_null receiver!
    let zc_lat_only = eval_z16c_open_noble_arm("latent_256b_only", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_lat, None, None, None, cfg.noble_max_tok, &qc_ev_prefill_ms, &c_bridge_codec_ms, bank_c.bytes_per_packet as f64)?;
    let zc_lat_anc_f0 = eval_z16c_open_noble_arm("latent_256b_plus_anchor_f0", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_lat, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, &c_sender_hybrid_ms, &c_bridge_codec_ms, c_hybrid_wire_bytes)?;
    let zc_lat_anc_f8 = eval_z16c_open_noble_arm("latent_256b_plus_anchor_f8_neutral", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_lat, Some(&qc_ev_anc_fmt), Some(&neutral_dist_8), None, cfg.noble_max_tok, &c_sender_hybrid_ms, &c_bridge_codec_ms, c_hybrid_wire_bytes)?;
    let zc_wire_f0 = eval_z16c_open_noble_arm("live_typed_noble_wire_f0", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&c_wire_ancs), None, Some(&c_wire_briefs), cfg.noble_max_tok, &qc_ev_wire_ms, &c_wire_parse_ms, c_mean_wire_bytes)?;
    let zc_wire_f8 = eval_z16c_open_noble_arm("live_typed_noble_wire_f8_neutral", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&c_wire_ancs), Some(&neutral_dist_8), Some(&c_wire_briefs), cfg.noble_max_tok, &qc_ev_wire_ms, &c_wire_parse_ms, c_mean_wire_bytes)?;
    let zc_cmp_f0 = eval_z16c_open_noble_arm("live_compact_text_normalized_f0", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&c_cmp_ancs), None, Some(&c_cmp_briefs), cfg.noble_max_tok, &qc_ev_cmp_ms, &c_cmp_parse_ms, c_mean_cmp_bytes)?;
    let zc_cmp_f8 = eval_z16c_open_noble_arm("live_compact_text_normalized_f8_neutral", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&c_cmp_ancs), Some(&neutral_dist_8), Some(&c_cmp_briefs), cfg.noble_max_tok, &qc_ev_cmp_ms, &c_cmp_parse_ms, c_mean_cmp_bytes)?;
    let zc_bridge_disc_f0 = eval_z16c_open_noble_arm("same_bridge_discrete_plus_anchor_f0", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&qc_ev_anc_fmt), None, Some(&c_bridge_disc_briefs), cfg.noble_max_tok, &c_sender_hybrid_ms, &c_bridge_disc_ms, c_bridge_disc_wire_bytes)?;
    let zc_wire_det = eval_z16c_deterministic_typed_wire("live_typed_noble_wire_deterministic_lower", Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_wire_det_progs, &qc_ev_wire_ms, &c_wire_parse_ms, c_mean_wire_bytes)?;
    let zc_none = eval_z16c_open_noble_arm("none", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, None, None, None, cfg.noble_max_tok, &zeros_c, &zeros_c, 0.0)?;
    let zc_anc_only = eval_z16c_open_noble_arm("anchor_only", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, &qc_ev_anc_ms, &zeros_c, c_mean_anc_bytes)?;
    let zc_mean = eval_z16c_open_noble_arm("mean_packet_plus_anchor", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_mean, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, &qc_ev_anc_ms, &zeros_c, c_hybrid_wire_bytes)?;
    let zc_const = eval_z16c_open_noble_arm("learned_constant_plus_anchor", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_const, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, &qc_ev_anc_ms, &zeros_c, c_hybrid_wire_bytes)?;
    let zc_pla = eval_z16c_open_noble_arm("placebo_plus_anchor", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_pla, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, &qc_ev_anc_ms, &zeros_c, c_hybrid_wire_bytes)?;
    let zc_cf = eval_z16c_open_noble_arm("cf_swap_latent_plus_anchor", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_cf, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, &c_sender_hybrid_ms, &c_bridge_codec_ms, c_hybrid_wire_bytes)?;
    let zc_ora_f0 = eval_z16c_open_noble_arm("oracle_text_f0", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&c_ora_ancs), None, Some(&c_ora_briefs), cfg.noble_max_tok, &zeros_c, &zeros_c, 42.0)?;
    let zc_ora_f8 = eval_z16c_open_noble_arm("oracle_text_f8_neutral", &mut rwkv, &tokenizer, Some(stepper_bin), &z16c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&c_ora_ancs), Some(&neutral_dist_8), Some(&c_ora_briefs), cfg.noble_max_tok, &zeros_c, &zeros_c, 42.0)?;

    cum_gpu_secs += zc_lat_only.gpu_secs + zc_lat_anc_f0.gpu_secs + zc_lat_anc_f8.gpu_secs
        + zc_wire_f0.gpu_secs + zc_wire_f8.gpu_secs + zc_cmp_f0.gpu_secs + zc_cmp_f8.gpu_secs
        + zc_bridge_disc_f0.gpu_secs + zc_none.gpu_secs + zc_anc_only.gpu_secs + zc_mean.gpu_secs
        + zc_const.gpu_secs + zc_pla.gpu_secs + zc_cf.gpu_secs + zc_ora_f0.gpu_secs + zc_ora_f8.gpu_secs;

    // Final restore & independent 32-probe retention check
    rwkv.restore_upper_weights(&base_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
    let t_ret_end = Instant::now();
    let (final_indep32_passed, final_indep32_hits) = eval_retention_probes(&mut rwkv, &tokenizer, &indep_ret_32)?;
    cum_gpu_secs += t_ret_end.elapsed().as_secs_f64();
    if final_indep32_passed < base_indep32_passed {
        bail!(
            "Final restored independent retention-32 regressed: {final_indep32_passed}/32 < {base_indep32_passed}/32"
        );
    }

    // Cluster IDs for Track A (8 families), Track B (16 (slot, zone) cells), and Track C (32 (s1, s2) clusters)
    let a_clusters: Vec<String> = z16a_ev.iter().map(|t| t.family.name().to_string()).collect();
    let b_clusters: Vec<String> = z16b_ev.iter().map(|c| format!("s{}_z{}", c.init_slot, c.zone)).collect();
    let c_clusters: Vec<String> = z16c_ev.iter().map(|t| t.structure.cluster_id()).collect();

    // Pre-registered Kill-Switch Decision on Track Z16-C!
    let mk_ks = |name: &str, r: &Z16NobleArmResult| KillSwitchArmMetrics {
        name: name.to_string(),
        pass_hits: r.orig_pass_hits.clone(),
        mean_e2e_ms: r.mean_e2e_ms,
        p95_e2e_ms: r.p95_e2e_ms,
        mean_wire_bytes: r.mean_wire_bytes,
    };
    let c_indep32_zero_net_reg = c_indep32_passed >= base_indep32_passed;
    let kill_switch_decision = evaluate_z16_kill_switch(
        &mk_ks("latent_256b_only", &zc_lat_only),
        &mk_ks("latent_256b_plus_anchor_f0", &zc_lat_anc_f0),
        &mk_ks("live_typed_noble_wire_f0", &zc_wire_f0),
        &mk_ks("live_compact_text_normalized_f0", &zc_cmp_f0),
        &mk_ks("live_typed_noble_wire_deterministic_lower", &zc_wire_det),
        &mk_ks("none", &zc_none),
        &mk_ks("placebo_plus_anchor", &zc_pla),
        &zc_cf.orig_pass_hits,
        &zc_cf.cf_target_pass_hits,
        &c_clusters,
        c_indep32_zero_net_reg,
    );

    eprintln!(
        "[wave-z16] Track Z16-C Open 35-bit Kill-Switch (N={n_c}, IndepRet32={c_indep32_passed}/32): lat_only={}/{n_c} lat+anc={}/{n_c} (F8={}/{n_c}) | typed_wire={}/{n_c} (F8={}/{n_c}, det={}/{n_c}) | compact_norm={}/{n_c} (F8={}/{n_c}) | same_bridge_disc={}/{n_c} | cf(orig={}, tgt={}) | oracle={}/{n_c} => VERDICT={}",
        cnt_b(&zc_lat_only.orig_pass_hits), cnt_b(&zc_lat_anc_f0.orig_pass_hits), cnt_b(&zc_lat_anc_f8.orig_pass_hits),
        cnt_b(&zc_wire_f0.orig_pass_hits), cnt_b(&zc_wire_f8.orig_pass_hits), cnt_b(&zc_wire_det.orig_pass_hits),
        cnt_b(&zc_cmp_f0.orig_pass_hits), cnt_b(&zc_cmp_f8.orig_pass_hits),
        cnt_b(&zc_bridge_disc_f0.orig_pass_hits),
        cnt_b(&zc_cf.orig_pass_hits), cnt_b(&zc_cf.cf_target_pass_hits),
        cnt_b(&zc_ora_f0.orig_pass_hits),
        kill_switch_decision["kill_switch_verdict"].as_str().unwrap_or("UNKNOWN"),
    );

    let rss_mb = (read_process_rss_bytes().unwrap_or(0) as f64) / (1024.0 * 1024.0);
    let hwm_mb = (read_process_hwm_bytes().unwrap_or(0) as f64) / (1024.0 * 1024.0);

    let pair_both = |an: &str, ah: &[bool], bn: &str, bh: &[bool], cl: &[String]| {
        json!({
            "task_level": paired_mcnemar_report(an, ah, bn, bh),
            "cluster_level": paired_cluster_mcnemar_report(an, ah, bn, bh, cl),
        })
    };

    let track_a_mcnemar = vec![
        pair_both("pnull_hybrid_f0", &za_hyb_f0.orig_pass_hits, "pnull_canonical_live_compact_text_f0", &za_canon_live_f0.orig_pass_hits, &a_clusters),
        pair_both("pnull_hybrid_f0", &za_hyb_f0.orig_pass_hits, "pnull_same_bridge_discrete_text_f0", &za_bridge_disc_f0.orig_pass_hits, &a_clusters),
        pair_both("pnull_hybrid_f8_neutral", &za_hyb_f8.orig_pass_hits, "pnull_hybrid_f0", &za_hyb_f0.orig_pass_hits, &a_clusters),
        pair_both("pnull_hybrid_f8_neutral", &za_hyb_f8.orig_pass_hits, "pnull_canonical_live_compact_text_f8_neutral", &za_canon_live_f8.orig_pass_hits, &a_clusters),
        pair_both("deterministic_template_expander_live_text", &za_det_live.orig_pass_hits, "pnull_hybrid_f0", &za_hyb_f0.orig_pass_hits, &a_clusters),
        pair_both("pnull_hybrid_f0", &za_hyb_f0.orig_pass_hits, "pnull_none", &za_none.orig_pass_hits, &a_clusters),
        pair_both("pnull_hybrid_f0", &za_hyb_f0.orig_pass_hits, "pnull_placebo_plus_anchor", &za_pla.orig_pass_hits, &a_clusters),
        pair_both("pnull_cf_swap_target", &za_cf.cf_target_pass_hits, "pnull_cf_swap_orig", &za_cf.orig_pass_hits, &a_clusters),
        pair_both("pnull_oracle_text_f0", &za_ora_f0.orig_pass_hits, "pnull_hybrid_f0", &za_hyb_f0.orig_pass_hits, &a_clusters),
    ];

    let track_b_mcnemar = vec![
        pair_both("pnull_latent_correct_agree", &zb_lat_agree, "frozen_latent_correct_agree", &zb_frz_agree, &b_clusters),
        pair_both("pnull_latent_correct_agree", &zb_lat_agree, "adapted_live_text_correct_agree", &zb_live_agree, &b_clusters),
        pair_both("adapted_oracle_text_correct_agree", &zb_ora_agree, "pnull_latent_correct_agree", &zb_lat_agree, &b_clusters),
        pair_both("pnull_p2_latent", &zb_p2_lat.joint_orig_hits, "pnull_p2_live_text", &zb_p2_live.joint_orig_hits, &b_clusters),
        pair_both("pnull_p2_latent", &zb_p2_lat.joint_orig_hits, "pnull_p2_oracle_text", &zb_p2_ora.joint_orig_hits, &b_clusters),
        pair_both("pnull_p2_latent", &zb_p2_lat.joint_orig_hits, "pnull_p2_none", &zb_p2_none.joint_orig_hits, &b_clusters),
        pair_both("pnull_p2_latent", &zb_p2_lat.joint_orig_hits, "pnull_p2_placebo", &zb_p2_pla.joint_orig_hits, &b_clusters),
        pair_both("pnull_p2_cf_target", &zb_p2_cf.joint_cf_hits, "pnull_p2_cf_orig", &zb_p2_cf.joint_orig_hits, &b_clusters),
        pair_both("pnull_p2_slot_cf_target", &zb_p2_cf.slot_cf_hits, "pnull_p2_slot_cf_orig", &zb_p2_cf.slot_orig_hits, &b_clusters),
    ];

    let track_c_mcnemar = vec![
        pair_both("latent_256b_plus_anchor_f0", &zc_lat_anc_f0.orig_pass_hits, "live_typed_noble_wire_f0", &zc_wire_f0.orig_pass_hits, &c_clusters),
        pair_both("latent_256b_plus_anchor_f0", &zc_lat_anc_f0.orig_pass_hits, "live_compact_text_normalized_f0", &zc_cmp_f0.orig_pass_hits, &c_clusters),
        pair_both("latent_256b_plus_anchor_f0", &zc_lat_anc_f0.orig_pass_hits, "same_bridge_discrete_plus_anchor_f0", &zc_bridge_disc_f0.orig_pass_hits, &c_clusters),
        pair_both("latent_256b_only", &zc_lat_only.orig_pass_hits, "live_typed_noble_wire_f0", &zc_wire_f0.orig_pass_hits, &c_clusters),
        pair_both("live_typed_noble_wire_deterministic_lower", &zc_wire_det.orig_pass_hits, "latent_256b_plus_anchor_f0", &zc_lat_anc_f0.orig_pass_hits, &c_clusters),
        pair_both("latent_256b_plus_anchor_f8_neutral", &zc_lat_anc_f8.orig_pass_hits, "live_typed_noble_wire_f8_neutral", &zc_wire_f8.orig_pass_hits, &c_clusters),
        pair_both("latent_256b_plus_anchor_f8_neutral", &zc_lat_anc_f8.orig_pass_hits, "live_compact_text_normalized_f8_neutral", &zc_cmp_f8.orig_pass_hits, &c_clusters),
        pair_both("latent_256b_plus_anchor_f0", &zc_lat_anc_f0.orig_pass_hits, "none", &zc_none.orig_pass_hits, &c_clusters),
        pair_both("latent_256b_plus_anchor_f0", &zc_lat_anc_f0.orig_pass_hits, "anchor_only", &zc_anc_only.orig_pass_hits, &c_clusters),
        pair_both("latent_256b_plus_anchor_f0", &zc_lat_anc_f0.orig_pass_hits, "mean_packet_plus_anchor", &zc_mean.orig_pass_hits, &c_clusters),
        pair_both("latent_256b_plus_anchor_f0", &zc_lat_anc_f0.orig_pass_hits, "learned_constant_plus_anchor", &zc_const.orig_pass_hits, &c_clusters),
        pair_both("latent_256b_plus_anchor_f0", &zc_lat_anc_f0.orig_pass_hits, "placebo_plus_anchor", &zc_pla.orig_pass_hits, &c_clusters),
        pair_both("cf_swap_latent_cf_target", &zc_cf.cf_target_pass_hits, "cf_swap_latent_orig", &zc_cf.orig_pass_hits, &c_clusters),
        pair_both("oracle_text_f0", &zc_ora_f0.orig_pass_hits, "latent_256b_plus_anchor_f0", &zc_lat_anc_f0.orig_pass_hits, &c_clusters),
    ];

    let track_a_json = json!({
        "n": n_a,
        "diff_vectors_per_task": Z16_NOBLE_DIFF_VECTORS,
        "neutral_distractor_tokens": Z16_DISTRACTOR_TOKENS,
        "neutral_distractor_text": Z16_NEUTRAL_DISTRACTOR_TEXT,
        "sender_and_codec_audit": {
            "latent_wire_bytes": bank_a.bytes_per_packet,
            "placebo_norm_rel_err_max": bank_a.placebo_norm_rel_err_max,
            "cf_swap_derangement_verified": bank_a.cf_swap_derangement_verified,
            "anchor_exact_recovery_count": a_anc_exact_hits,
            "anchor_mean_bytes": a_mean_anc_bytes,
            "anchor_mean_decode_tokens": (qa_ev_anc_toks.iter().sum::<usize>() as f64) / (n_a.max(1) as f64),
            "compact_text_mean_bytes": a_mean_cmp_bytes,
            "compact_text_mean_decode_tokens": (qa_ev_cmp_toks.iter().sum::<usize>() as f64) / (n_a.max(1) as f64),
            "live_compact_text_family_exact_count": a_live_fam_exact,
            "same_bridge_discrete_family_exact_count": a_bridge_fam_exact,
        },
        "pnull_receiver_audit": {
            "layer_start": layer_start,
            "layer_end": layer_end,
            "lora_rank": cfg.lora_rank,
            "optimizer_updates": a_train_rep.optimizer_updates,
            "base_forge_dev_val_nll": a_base_val_nll,
            "adapted_forge_dev_val_nll": a_train_rep.final_dev_val_nll,
            "birth_drift_max_abs_logit_diff": a_birth_drift,
            "pnull_max_f64_nullspace_leakage": a_pnull_merge.max_f64_nullspace_leakage,
            "pnull_leakage_below_1e12": a_pnull_merge.max_f64_nullspace_leakage < 1e-12,
            "independent_retention_32_passed": a_indep32_passed,
            "train_and_merge_gpu_secs": a_train_secs,
        },
        "arms": {
            "pnull_hybrid_f0": za_hyb_f0.summary,
            "pnull_hybrid_f8_neutral": za_hyb_f8.summary,
            "pnull_canonical_live_compact_text_f0": za_canon_live_f0.summary,
            "pnull_canonical_live_compact_text_f8_neutral": za_canon_live_f8.summary,
            "pnull_same_bridge_discrete_text_f0": za_bridge_disc_f0.summary,
            "pnull_same_bridge_discrete_text_f8_neutral": za_bridge_disc_f8.summary,
            "deterministic_template_expander_live_text": za_det_live.summary,
            "deterministic_template_expander_same_bridge": za_det_bridge.summary,
            "pnull_none": za_none.summary,
            "pnull_latent_only": za_lat_only.summary,
            "pnull_anchor_only": za_anc_only.summary,
            "pnull_mean_packet_plus_anchor": za_mean.summary,
            "pnull_learned_constant_plus_anchor": za_const.summary,
            "pnull_placebo_plus_anchor": za_pla.summary,
            "pnull_cf_swap_latent_plus_anchor": za_cf.summary,
            "pnull_oracle_text_f0": za_ora_f0.summary,
            "pnull_oracle_text_f8_neutral": za_ora_f8.summary,
        },
        "paired_mcnemar_matrix": track_a_mcnemar,
    });

    let track_b_json = json!({
        "n": n_b,
        "all_16_slot_zone_combinations_covered": true,
        "neutral_distractor_tokens": Z16_DISTRACTOR_TOKENS,
        "frozen_baseline": {
            "commutativity_agreement": zb_frz_comm,
            "path1_latent_256b": zb_frz_p1.summary,
            "path2_latent_256b": zb_frz_p2.summary,
        },
        "pnull_adapted_receiver_audit": {
            "layer_start": layer_start,
            "layer_end": layer_end,
            "lora_rank": cfg.lora_rank,
            "optimizer_updates": b_train_rep.optimizer_updates,
            "base_forge_dev_val_nll": b_base_val_nll,
            "adapted_forge_dev_val_nll": b_train_rep.final_dev_val_nll,
            "birth_drift_max_abs_logit_diff": b_birth_drift,
            "pnull_max_f64_nullspace_leakage": b_pnull_merge.max_f64_nullspace_leakage,
            "pnull_leakage_below_1e12": b_pnull_merge.max_f64_nullspace_leakage < 1e-12,
            "independent_retention_32_passed": b_indep32_passed,
            "train_and_merge_gpu_secs": b_train_secs,
            "placebo_norm_rel_err_max": bank_b_p2.placebo_norm_rel_err_max,
            "cf_swap_derangement_verified": bank_b_p2.cf_swap_derangement_verified,
        },
        "pnull_adapted_commutativity_agreement": {
            "latent_256b": zb_lat_comm,
            "adapted_receiver_plus_live_text": zb_live_comm,
            "adapted_receiver_plus_oracle_text": zb_ora_comm,
        },
        "pnull_adapted_arms": {
            "path1_latent_256b": zb_p1_lat.summary,
            "path2_latent_256b": zb_p2_lat.summary,
            "path2_latent_256b_f8_neutral": zb_p2_lat_f8.summary,
            "path1_adapted_receiver_plus_live_text": zb_p1_live.summary,
            "path2_adapted_receiver_plus_live_text": zb_p2_live.summary,
            "path2_adapted_receiver_plus_live_text_f8_neutral": zb_p2_live_f8.summary,
            "path1_adapted_receiver_plus_oracle_text": zb_p1_ora.summary,
            "path2_adapted_receiver_plus_oracle_text": zb_p2_ora.summary,
            "path2_adapted_receiver_plus_oracle_text_f8_neutral": zb_p2_ora_f8.summary,
            "path2_none": zb_p2_none.summary,
            "path2_mean_packet": zb_p2_mean.summary,
            "path2_learned_constant": zb_p2_const.summary,
            "path2_placebo": zb_p2_pla.summary,
            "path2_cf_swap": zb_p2_cf.summary,
        },
        "paired_mcnemar_matrix": track_b_mcnemar,
    });

    let track_c_arms_json = json!({
        "frozen_none": zc_frz_none.summary,
        "frozen_latent_plus_anchor": zc_frz_hyb.summary,
        "frozen_oracle_text": zc_frz_ora.summary,
        "latent_256b_only": zc_lat_only.summary,
        "latent_256b_plus_anchor_f0": zc_lat_anc_f0.summary,
        "latent_256b_plus_anchor_f8_neutral": zc_lat_anc_f8.summary,
        "live_typed_noble_wire_f0": zc_wire_f0.summary,
        "live_typed_noble_wire_f8_neutral": zc_wire_f8.summary,
        "live_compact_text_normalized_f0": zc_cmp_f0.summary,
        "live_compact_text_normalized_f8_neutral": zc_cmp_f8.summary,
        "same_bridge_discrete_plus_anchor_f0": zc_bridge_disc_f0.summary,
        "live_typed_noble_wire_deterministic_lower": zc_wire_det.summary,
        "none": zc_none.summary,
        "anchor_only": zc_anc_only.summary,
        "mean_packet_plus_anchor": zc_mean.summary,
        "learned_constant_plus_anchor": zc_const.summary,
        "placebo_plus_anchor": zc_pla.summary,
        "cf_swap_latent_plus_anchor": zc_cf.summary,
        "oracle_text_f0": zc_ora_f0.summary,
        "oracle_text_f8_neutral": zc_ora_f8.summary,
    });

    let track_c_json = json!({
        "n": n_c,
        "cluster_count": 32,
        "open_payload_entropy_bits": z16c_open_payload_entropy_bits(),
        "diff_vectors_per_task": Z16_NOBLE_DIFF_VECTORS,
        "neutral_distractor_tokens": Z16_DISTRACTOR_TOKENS,
        "sender_and_codec_audit": {
            "latent_wire_bytes": bank_c.bytes_per_packet,
            "compression_ratio_vs_bf16": bank_c.compression_ratio_vs_bf16,
            "placebo_norm_rel_err_max": bank_c.placebo_norm_rel_err_max,
            "cf_swap_shift": bank_c.cf_swap_shift,
            "cf_swap_derangement_verified": bank_c.cf_swap_derangement_verified,
            "anchor_exact_recovery_count": c_anc_exact_hits,
            "anchor_mean_bytes": c_mean_anc_bytes,
            "anchor_mean_decode_tokens": (qc_ev_anc_toks.iter().sum::<usize>() as f64) / (n_c.max(1) as f64),
            "typed_wire_mean_bytes": c_mean_wire_bytes,
            "typed_wire_mean_decode_tokens": (qc_ev_wire_toks.iter().sum::<usize>() as f64) / (n_c.max(1) as f64),
            "typed_wire_structure_exact_count": c_wire_struct_exact,
            "typed_wire_constants_exact_count": c_wire_const_exact,
            "compact_text_mean_bytes": c_mean_cmp_bytes,
            "compact_text_mean_decode_tokens": (qc_ev_cmp_toks.iter().sum::<usize>() as f64) / (n_c.max(1) as f64),
            "compact_text_structure_exact_count": c_cmp_struct_exact,
            "continuous_bridge_unseen_composition_probe": {
                "s1_8way_count": c_probe_s1,
                "s2_4way_count": c_probe_s2,
                "s3_4way_count": c_probe_s3,
                "flag_2way_count": c_probe_fl,
                "all4_joint_exact_count": c_probe_all4,
                "all4_joint_exact_rate": (c_probe_all4 as f64) / (n_c.max(1) as f64),
            },
        },
        "pnull_receiver_audit": {
            "layer_start": layer_start,
            "layer_end": layer_end,
            "lora_rank": cfg.lora_rank,
            "optimizer_updates": c_train_rep.optimizer_updates,
            "trainable_params": c_train_rep.trainable_params,
            "base_forge_dev_val_nll": c_base_val_nll,
            "adapted_forge_dev_val_nll": c_train_rep.final_dev_val_nll,
            "birth_drift_max_abs_logit_diff": c_birth_drift,
            "pnull_max_f64_nullspace_leakage": c_pnull_merge.max_f64_nullspace_leakage,
            "pnull_leakage_below_1e12": c_pnull_merge.max_f64_nullspace_leakage < 1e-12,
            "independent_retention_32_passed": c_indep32_passed,
            "train_and_merge_gpu_secs": c_train_secs,
        },
        "arms": track_c_arms_json,
        "paired_mcnemar_matrix": track_c_mcnemar,
    });

    let report = sort_json_value(&json!({
        "format": WAVE_Z16_FORMAT,
        "status": "COMPLETED",
        "kill_switch_verdict": kill_switch_decision["kill_switch_verdict"],
        "kill_switch_decision": kill_switch_decision,
        "enable_experiment": true,
        "regime": "latent_telepathy",
        "interface_kind": "supervised_qwen_to_rwkv_interface_between_frozen_models",
        "scope_qualifier": "Pure-Rust + CUDA GB10 live cross-architecture kill-switch study (Qwen3-8B 36L -> 256 B INT8 -> RWKV-7-1.5B 24L) with live noble-lang @ d44de366 128-vector verification, identical unrelated neutral F=8 distractors across ALL arms, full end-to-end latency breakdown (sender + bridge/codec + receiver + 128-vec verification), independent 32-probe held-out retention audit (NEVER used in the merge gate), full-16-grid (slot, zone) commutativity with adapted text controls, and open 35.0-bit unseen-composition Noble kill-switch; zero Python in inference or training.",
        "sender_frozen": true,
        "teacher_calls": 0,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "zero_hidden_test_peeking": true,
        "cross_arm_memoization": false,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "noble_commit": cfg.noble_commit,
        "noble_stepper_bin_sha256": stepper_bin_sha256,
        "rsilab_commit": cfg.rsilab_commit,
        "models_and_checkpoints": {
            "qwen3_tag": sanitize_model_tag(cfg.qwen3_dir.as_deref(), "Qwen3-8B"),
            "qwen3_layers": qwen_layers_loaded,
            "qwen3_hidden_dim": qwen_hidden_dim,
            "qwen3_checkpoint_digest": qwen3_ckpt_digest,
            "rwkv7_tag": sanitize_model_tag(cfg.rwkv7_dir.as_deref(), "RWKV7-G1j-1.5B-20260831"),
            "rwkv7_layers": num_layers,
            "rwkv7_hidden_dim": c_dim,
            "rwkv7_checkpoint_digest": rwkv7_ckpt_digest,
        },
        "independent_retention_32_audit": {
            "used_in_merge_gate": false,
            "total_probes": indep_ret_32.len(),
            "base_frozen_passed": base_indep32_passed,
            "after_track_a_pnull": paired_retention_audit_json(&base_indep32_hits, &a_indep32_hits),
            "after_track_b_pnull": paired_retention_audit_json(&base_indep32_hits, &b_indep32_hits),
            "after_track_c_pnull": paired_retention_audit_json(&base_indep32_hits, &c_indep32_hits),
            "final_restored": paired_retention_audit_json(&base_indep32_hits, &final_indep32_hits),
        },
        "disjoint_overlap_and_entropy_proof": overlap_proof,
        "track_z16a_matched_channel_8family_reaudit": track_a_json,
        "track_z16b_full16_grid_commutativity": track_b_json,
        "track_z16c_open_35bit_killswitch": track_c_json,
        "budget_and_custody": {
            "total_wall_secs": t_total.elapsed().as_secs_f64(),
            "cum_gpu_secs": cum_gpu_secs,
            "qwen3_phase_secs": qwen_phase_secs,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "dev_gpu_hard_cap_secs": DEFAULT_Z16_DEV_GPU_HARD_CAP_SECS,
            "within_gpu_cap": cum_gpu_secs <= cfg.gpu_wall_cap_secs && cum_gpu_secs <= DEFAULT_Z16_DEV_GPU_HARD_CAP_SECS,
            "rss_mb": rss_mb,
            "hwm_mb": hwm_mb,
        },
    }));

    assert_no_z16_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

pub fn run_latent_killswitch_z16(cfg: &LatentKillswitchZ16Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_z16_out_path(&cfg.out_path)?;

    let report = if cfg.pre_gpu_only {
        run_pre_gpu_verification(cfg)?
    } else {
        #[cfg(feature = "cuda")]
        {
            run_latent_killswitch_z16_live_gpu(cfg)?
        }
        #[cfg(not(feature = "cuda"))]
        {
            bail!(
                "Wave Z16 live GPU execution requires `--features cuda` (use `--pre-gpu-only` for CPU verification)"
            )
        }
    };

    assert_no_z16_host_leaks(&report)?;
    if let Some(parent) = cfg.out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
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
    fn z16_default_off_and_firewalls() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enable_experiment"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["noble_repo_writes"], 0);
        assert_eq!(rep["noble_commit"], DEFAULT_Z16_NOBLE_COMMIT);
        assert_no_z16_host_leaks(&rep).unwrap();

        assert!(assert_writable_z16_out_path(Path::new(DEFAULT_Z16_OUT_PATH)).is_ok());
        assert!(assert_writable_z16_out_path(Path::new("runs/coord/r2/best/bundle/x.json")).is_err());
        assert!(assert_writable_z16_out_path(Path::new("data/campaigns/x.json")).is_err());
        assert!(assert_writable_z16_out_path(Path::new(concat!("/", "home", "/u/git/noble/foo"))).is_err());

        let leaky = json!({"bad": concat!("/", "home", "/", "alice")});
        assert!(assert_no_z16_host_leaks(&leaky).is_err());
        let leaky_ip = json!({"bad": concat!("100", ".", "64", ".", "0.10")});
        assert!(assert_no_z16_host_leaks(&leaky_ip).is_err());
        let leaky_host = json!({"bad": concat!("spark", "-", "0003")});
        assert!(assert_no_z16_host_leaks(&leaky_host).is_err());
    }

    #[test]
    fn z16_neutral_distractor_parity_no_task_cues() {
        assert_neutral_distractor_has_no_task_cues(Z16_NEUTRAL_DISTRACTOR_TEXT).unwrap();
        // Verify Z15's confounded cue string is REJECTED by our guard!
        assert!(
            assert_neutral_distractor_has_no_task_cues(
                " Verify stack balance and wrapping sixty-four-bit execution."
            )
            .is_err()
        );
    }

    #[test]
    fn z16_full16_slot_zone_independence_and_zero_overlap() {
        let (a_tr, a_val, a_ev) = build_z15c_noble_splits(DEFAULT_Z16_SEED ^ 0xA001);
        let (b_tr, b_val, b_ev) = build_z16b_full16_commutativity_splits(DEFAULT_Z16_SEED);
        let (c_tr, c_val, c_ev) = build_z16c_open_noble_splits(DEFAULT_Z16_SEED);
        let dev_ret = build_dev_retention_anchors();
        let leg_ret = build_eval_retention_probes();
        let indep_ret = build_z16_independent_retention_32();

        assert_eq!(a_ev.len(), 48);
        assert_eq!(b_ev.len(), 64);
        assert_eq!(c_ev.len(), 64);
        assert_eq!(indep_ret.len(), 32);

        // Verify ALL 16 (slot, zone) combinations appear in Z16-B Fresh Eval, including 48 with slot != zone!
        let pairs: BTreeSet<(usize, usize)> = b_ev.iter().map(|c| (c.init_slot, c.zone)).collect();
        assert_eq!(pairs.len(), 16);
        assert_eq!(b_ev.iter().filter(|c| c.slot_equals_zone).count(), 16);
        assert_eq!(b_ev.iter().filter(|c| !c.slot_equals_zone).count(), 48);

        let proof = verify_z16_zero_overlap_and_entropy(
            &a_tr, &a_val, &a_ev, &b_tr, &b_val, &b_ev, &c_tr, &c_val, &c_ev, &dev_ret, &leg_ret,
            &indep_ret,
        )
        .unwrap();
        assert_eq!(proof["zero_overlap_verified"], true);
        assert_eq!(proof["z16b_full16_commutativity"]["eval_unique_slot_zone_pairs"], 16);
        assert_eq!(proof["z16b_full16_commutativity"]["init_slot_zone_rule_tuple_overlap"], 0);
        assert_eq!(proof["z16c_open_35bit_killswitch"]["structure_overlap"], 0);
        assert_eq!(proof["z16c_open_35bit_killswitch"]["entropy_ge_32_bits_verified"], true);
        assert_eq!(proof["independent_retention_32"]["overlap_with_dev_retention_anchors"], 0);
        assert_eq!(proof["independent_retention_32"]["overlap_with_legacy_eval_retention_12"], 0);
    }

    #[test]
    fn z16_open_35bit_entropy_and_256_distinct_structures() {
        let bits = z16c_open_payload_entropy_bits();
        assert!(bits >= 35.0 && bits >= Z16_C_MIN_ENTROPY_BITS);

        // Verify ALL 256 compositional structures are semantically distinct AND match reference Noble execution!
        let params = vec!["a".to_string(), "b".to_string()];
        let vecs = generate_compiler_lab_128_vectors(&params, 0x16C0_256);
        let mut signatures: BTreeSet<Vec<i64>> = BTreeSet::new();
        for s1 in Z16CStage1::ALL {
            for s2 in Z16CStage2::ALL {
                for s3 in Z16CStage3::ALL {
                    for flag in Z16CFlag::ALL {
                        let st = Z16CStructure { s1, s2, s3, flag };
                        let prog = st.reference_noble_program(17, 29, 43);
                        let toks = parse_noble_program_tokens(&prog);
                        let mut outs = Vec::with_capacity(vecs.len());
                        for v in &vecs {
                            let got = eval_noble_tokens_ref(&toks, v).unwrap();
                            let want = st.eval_bv64(v[0], v[1], 17, 29, 43);
                            assert_eq!(got, want, "mismatch on {}", st.id());
                            outs.push(got);
                        }
                        assert!(signatures.insert(outs), "duplicate semantics for {}", st.id());
                    }
                }
            }
        }
        assert_eq!(signatures.len(), 256);
    }

    #[test]
    fn z16_canonical_parsers_and_killswitch_decision_logic() {
        // Track A canonicalizer
        let (brief_a, anc_a, fam_a, km_a) =
            parse_and_canonicalize_z16a_compact_text("poly minus k=17 m=26");
        assert_eq!(brief_a, "poly minus delta blue");
        assert_eq!(anc_a, "k=17 m=26");
        assert_eq!(fam_a, Some(Z15CNobleFamily::SqDiffNorm));
        assert_eq!(km_a, Some((17, 26)));
        assert_eq!(
            deterministic_expand_z16a(fam_a, km_a),
            "dup * swap dup * swap - 17 * 26 +"
        );

        // Track C typed wire & compact text canonicalizer
        let (brief_c, anc_c, st_c, cs_c) = parse_and_canonicalize_z16c_wire(
            "s1=square s2=poly s3=double f=minus c1=107 c2=214 c3=89",
        );
        assert_eq!(brief_c, "square poly double minus");
        assert_eq!(anc_c, "c1=107 c2=214 c3=89");
        assert_eq!(cs_c, Some((107, 214, 89)));
        assert_eq!(
            deterministic_lower_z16c_typed_wire(st_c, cs_c),
            "+ dup * 107 + dup 214 + * dup + 89 -"
        );
        // Truncated `c3=` must NEVER silently parse `3` as c3!
        assert_eq!(parse_and_format_z16c_anchor("c1=11 c2=314 c3=").1, None);
        assert_eq!(
            parse_and_format_z16c_anchor("c1=451 c2=357 c3=306").1,
            Some((451, 357, 306))
        );

        // Kill-switch decision test: shelve when typed wire matches latent at lower latency!
        let clusters: Vec<String> = (0..64).map(|i| format!("c{:02}", i % 32)).collect();
        let all_true = vec![true; 64];
        let all_false = vec![false; 64];
        let mk = |n: &str, h: Vec<bool>, m: f64, p95: f64, b: f64| KillSwitchArmMetrics {
            name: n.into(),
            pass_hits: h,
            mean_e2e_ms: m,
            p95_e2e_ms: p95,
            mean_wire_bytes: b,
        };
        let shelve = evaluate_z16_kill_switch(
            &mk("lat_only", all_false.clone(), 180.0, 200.0, 256.0),
            &mk("lat_anc", all_true.clone(), 340.0, 360.0, 276.0),
            &mk("wire_rx", all_true.clone(), 300.0, 320.0, 50.0),
            &mk("cmp_rx", all_true.clone(), 280.0, 300.0, 36.0),
            &mk("wire_det", all_true.clone(), 220.0, 240.0, 50.0),
            &mk("none", all_false.clone(), 60.0, 70.0, 0.0),
            &mk("pla", all_false.clone(), 190.0, 210.0, 276.0),
            &all_false,
            &all_true,
            &clusters,
            true,
        );
        assert_eq!(shelve["kill_switch_verdict"], "SHELVE_LATENT_SHIP_TYPED_WIRE");

        // Kill-switch adopt when latent cuts e2e latency >= 20% within 2 pp & passes all gates!
        let adopt = evaluate_z16_kill_switch(
            &mk("lat_only", all_false.clone(), 180.0, 200.0, 256.0),
            &mk("lat_anc", all_true.clone(), 200.0, 210.0, 276.0),
            &mk("wire_rx", all_true.clone(), 300.0, 320.0, 50.0),
            &mk("cmp_rx", all_true.clone(), 290.0, 310.0, 36.0),
            &mk("wire_det", all_true.clone(), 220.0, 240.0, 50.0),
            &mk("none", all_false.clone(), 60.0, 70.0, 0.0),
            &mk("pla", all_false.clone(), 190.0, 210.0, 276.0),
            &all_false,
            &all_true,
            &clusters,
            true,
        );
        assert_eq!(adopt["kill_switch_verdict"], "ADOPT_LATENT");
    }

    #[test]
    fn z16_pre_gpu_full_self_check() {
        let cfg = LatentKillswitchZ16Config {
            enabled: true,
            pre_gpu_only: true,
            ..Default::default()
        };
        let rep = run_pre_gpu_verification(&cfg).unwrap();
        assert_eq!(rep["status"], "PRE_GPU_VERIFIED");
        assert_eq!(rep["math_self_check"]["wire_bytes"], 256);
        assert_eq!(rep["z16a_noble_reference_check"]["orig_pass_128_count"], 48);
        assert_eq!(
            rep["z16c_open_35bit_noble_reference_check"]["orig_pass_128_count"],
            64
        );
        assert_eq!(
            rep["disjoint_overlap_and_entropy_proof"]["z16c_open_35bit_killswitch"]["entropy_ge_32_bits_verified"],
            true
        );
    }
}

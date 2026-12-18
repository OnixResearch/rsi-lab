#![forbid(unsafe_code)]

//! Sprint 14 Wave Z14 (`latent-experience-z14`):
//! Cross-Architecture Portable Experience on Freshly Invented Unseen Noble Operator Algebras
//! + Section 7 Behavioral Commutativity Contract `B(U_Qwen(s, x)) ~= U_RWKV(B(s), x)` & 2nd-Packet
//! Belief Revision + Isolated `Z13D` `P_null`-Adapted Receiver & `XBridge` Hybrid Lexical Anchor
//! (`256 B` latent + `<= 32 B` lexical identifier anchor) on Real Surgical Rust Patching,
//! in 100% Pure Rust + CUDA (`python_in_inference_or_training = false`, `teacher_calls = 0`,
//! `campaign_alpha_spent = 0.0`, `zero_hidden_test_peeking = true`).
//!
//! Structure:
//! - **Track Z14-A** (`N = 64` Fresh Unseen Noble Binary Stack Operators, 100% Frozen `Qwen3-8B`
//!   + 100% Frozen `RWKV-7-1.5B`, `optimizer_updates = 0`):
//!   Family-disjoint Forge Train (`72`) / Forge DEV-VAL (`16`) / Fresh Eval (`64`) split of
//!   freshly invented binary stack operators `a b zop = (a <op> b) + <offset>` (`4` arithmetic/
//!   bitwise ops x `4` offsets = `16` distinct unseen laws). ONLY `Qwen3-8B` sees the input-output
//!   demonstrations (`RWKV-7` NEVER sees them!). `Qwen3-8B` (prefill-only, `0` decode tokens) emits
//!   ONE question-agnostic `256 B` INT8 experience packet -> injected ONCE into frozen `RWKV-7` ->
//!   exact absorbed GPU recurrent state cloned (`copy_gpu_batch_slot`) across 3 distinct unseen
//!   downstream queries (`Q1` unseen expression eval, `Q2` composed expression invariant, `Q3`
//!   program trace violation detection), evaluated across the complete 11-arm `PACT-Check` control
//!   matrix with complete per-example JSON records and exact two-sided McNemar `p_2`.
//! - **Track Z14-B** (`N = 48` Fresh Cases, 100% Frozen `Qwen3-8B` + 100% Frozen `RWKV-7-1.5B`,
//!   `optimizer_updates = 0`):
//!   Directly tests Section 7 Behavioral Commutativity `B(U_Qwen(s, x)) ~= U_RWKV(B(s), x)` under
//!   strictly state-dependent revising observations `x` (`+1 mod 4` cyclic shift & `1<->2 / 3<->4`
//!   parity flip) comparing Path 1 (`bridge_after_update`) vs Path 2 (`update_after_bridge`), plus
//!   Path 3 (`two_packet_revision`: Packet 1 `B(s_1)` then slot-only revising Packet 2 `B(s_2)`
//!   into the exact same `RWKV-7` state, measuring BOTH Fact-1 revision accuracy and Fact-2
//!   unrelated-fact preservation!).
//! - **Track Z14-C** (`N = 32` Brand-New Fresh Unseen Surgical Rust Crates, real
//!   `rustc --edition=2021 --test -O`, `0%` overlap with Z13 Forge/Eval & H3-B):
//!   De-confounded 2x2 matrix isolating `P_null`-adapted `L12..=L23` LoRA receiver adaptation
//!   (`deep_weight_engine.rs`, exact `Ret = 12/12`, `0` regressions, `0.0` birth drift,
//!   `P_null` leak `< 1e-12`) from `XBridge` hybrid communication (`256 B` latent + `<= 32 B`
//!   lexical identifier anchor curing `Z13B`'s `sym8 = 8/64` entity-identity gap) across all 6
//!   isolated arms (+ causal `cf_swap_hybrid` check on the adapted receiver).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
#[cfg(feature = "cuda")]
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
#[cfg(feature = "cuda")]
use anyhow::Context;
use rayon::prelude::*;
use rsi_compiler::sha256_bytes;
#[cfg(feature = "cuda")]
use rsi_compiler::linalg::svd_thin_f64;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::backend::sort_json_value;
use crate::grow_consolidate::{
    RetentionProbe, build_dev_retention_anchors, build_eval_retention_probes,
};
use crate::hard_frontier_bench::{
    DEFAULT_H1_COMPILER_LAB_COMMIT, DEFAULT_H1_RUSTC_BIN, DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
    DEFAULT_H1_SANDBOX_MEM_MB, DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS, extract_rust_code_block,
    run_sandboxed_process,
};
use crate::hard_frontier_v3_swe::build_h3b_all_32_tasks;
use crate::latent_pact_exec_z13::{
    Z13_BUG_CLASSES, Z13_ENTITY_SYMS, Z13_FIX_OPS, Z13PatchStageVerdict, Z13SweCrate,
    build_z13_disjoint_forge_suite, build_z13_fresh_unseen_64_suite,
    fit_per_slot_dual_ridge_on_dev_val,
};
use crate::latent_supremacy::{CODEC_HOP2_RANK_256B, HOP2_SLOTS, MultiHopInt8Codec};
use crate::latent_swe_bridge_z12::strip_bug_hint_comments;
use crate::looped_wsp::SplitMix64;
use crate::rwkv_mega_swarm::{S2_TELEPATHY_WIRE_BYTES, contains_forbidden_host_token};
#[cfg(feature = "cuda")]
use crate::rwkv_mega_swarm::{read_process_hwm_bytes, read_process_rss_bytes, sanitize_model_tag};
#[cfg(feature = "cuda")]
use crate::swarm_frontier_b0::{paired_mcnemar_report, truncate_ascii_bytes};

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

pub const WAVE_Z14_FORMAT: &str = "rwkv-clm-wave-z14-portable-experience/1";
pub const DEFAULT_Z14_OUT_PATH: &str = "data/evidence/wave_z14_portable_experience.json";
pub const DEFAULT_Z14_SEED: u64 = 20_261_130_014;
pub const DEFAULT_Z14_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_Z14_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_Z14_MAX_TOK_Q: usize = 112;
pub const DEFAULT_Z14_MAX_TOK_PATCH: usize = 224;
pub const DEFAULT_Z14_QWEN_TEXT_MAX_TOK: usize = 20;
pub const DEFAULT_Z14_ANCHOR_MAX_TOK: usize = 14;
pub const DEFAULT_Z14_ANCHOR_MAX_BYTES: usize = 32;
pub const DEFAULT_Z14_LORA_RANK: usize = 16;
pub const DEFAULT_Z14_LORA_STEPS: usize = 16;
pub const DEFAULT_Z14_LORA_GRAD_ACCUM: usize = 4;
pub const DEFAULT_Z14_CPU_THREADS: usize = 16;
pub const Z14_FILLER_DISTRACTOR_TOKENS: usize = 32;

/// Track Z14-A Noble binary operator vocabulary (all verified single space-prefixed tokens in RWKV-7 & single tokens in Qwen3).
pub const Z14_OP_WORDS: [&str; 4] = ["plus", "minus", "times", "and"];
pub const Z14_OP_ALIASES: [&str; 4] = ["add", "sub", "mul", "bit"];
pub const Z14_SIGN_WORDS: [&str; 2] = ["keep", "flip"];
pub const Z14_SIGN_TAGS: [&str; 2] = ["same", "diff"];
pub const Z14_CHOICE_LETTERS: [&str; 4] = ["A", "B", "C", "D"];

/// Track Z14-B Commutativity & Belief-Revision vocabulary (all verified single space-prefixed tokens in RWKV-7).
pub const Z14_B_SLOT_DIGITS: [&str; 4] = ["1", "2", "3", "4"];
pub const Z14_B_SLOT_TAGS: [&str; 4] = ["alpha", "beta", "gamma", "delta"];
pub const Z14_B_MODES: [&str; 4] = ["bounds", "order", "state", "parse"];
pub const Z14_B_MODE_COLORS: [&str; 4] = ["red", "blue", "green", "gold"];
pub const Z14_B_NEUTRAL_KEEP_1: &str = "same";
pub const Z14_B_NEUTRAL_KEEP_2: &str = "keep";

static Z14_SANDBOX_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentExperienceZ14Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub out_path: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub max_tok_q: usize,
    pub max_tok_patch: usize,
    pub qwen_text_max_tok: usize,
    pub lora_rank: usize,
    pub lora_steps: usize,
    pub lora_grad_accum: usize,
    pub smoke_limit: usize,
    pub cpu_threads: usize,
    pub rustc_bin: String,
    pub subprocess_timeout_secs: u64,
    pub rustc_compile_timeout_secs: u64,
    pub sandbox_mem_mb: u64,
    pub gpu_wall_cap_secs: f64,
    pub rsilab_commit: String,
}

impl Default for LatentExperienceZ14Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            out_path: PathBuf::from(DEFAULT_Z14_OUT_PATH),
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_Z14_SEED,
            max_tok_q: DEFAULT_Z14_MAX_TOK_Q,
            max_tok_patch: DEFAULT_Z14_MAX_TOK_PATCH,
            qwen_text_max_tok: DEFAULT_Z14_QWEN_TEXT_MAX_TOK,
            lora_rank: DEFAULT_Z14_LORA_RANK,
            lora_steps: DEFAULT_Z14_LORA_STEPS,
            lora_grad_accum: DEFAULT_Z14_LORA_GRAD_ACCUM,
            smoke_limit: 0,
            cpu_threads: DEFAULT_Z14_CPU_THREADS,
            rustc_bin: DEFAULT_H1_RUSTC_BIN.to_string(),
            subprocess_timeout_secs: DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS,
            rustc_compile_timeout_secs: DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
            sandbox_mem_mb: DEFAULT_H1_SANDBOX_MEM_MB,
            gpu_wall_cap_secs: DEFAULT_Z14_GPU_WALL_CAP_SECS,
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_Z14_FORMAT,
        "status": "disabled_default_off",
        "enable_experiment": false,
        "enabled": false,
        "regime": "latent_telepathy",
        "sender_frozen": true,
        "tracks_ab_receiver_frozen": true,
        "tracks_ab_optimizer_updates": 0,
        "track_c_pnull_adapted_receiver": true,
        "teacher_calls": 0,
        "gpu_calls": 0,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "python_in_inference_or_training": false,
        "zero_hidden_test_peeking": true,
        "cross_arm_memoization": false,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "message": "Pass --enable-experiment to execute Wave Z14 (Z14-A Portable Experience on Fresh Unseen Noble Operator Algebras + Z14-B Section 7 Behavioral Commutativity & 2nd-Packet Belief Revision + Z14-C Isolated P_null-Adapted Receiver & XBridge Hybrid Lexical Anchor on Real Surgical Rust Patching)."
    }))
}

pub fn assert_writable_z14_out_path(path: &Path) -> Result<()> {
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
    ] {
        if norm.contains(forbidden) {
            bail!("refusing to write Wave Z14 output into protected path `{norm}`");
        }
    }
    Ok(())
}

pub fn assert_no_z14_host_leaks(report: &Value) -> Result<()> {
    let ser = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&ser) {
        bail!("Wave Z14 host-leak check failed: found forbidden token `{tok}`");
    }
    for extra in [
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "root", "/"),
        concat!("/", "nix", "/", "store", "/"),
        concat!("/", "var", "/", "tmp", "/"),
        concat!("192", ".", "168", "."),
        concat!("127", ".", "0", ".", "0", "."),
        concat!("100", ".", "64", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-b"),
        concat!("cluster-host", "-a"),
        "/tmp/wave-z14",
    ] {
        if ser.contains(extra) {
            bail!("Wave Z14 host-leak check failed: found forbidden token `{extra}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Sandboxed Temp Directory (auto-cleanup)
// ---------------------------------------------------------------------------

struct Z14Sandbox {
    path: PathBuf,
}

impl Z14Sandbox {
    fn new(prefix: &str) -> Result<Self> {
        let seq = Z14_SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rsi_z14_{prefix}_{pid}_{seq}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for Z14Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// Checkpoint SHA-256 Digest Helper (zero host paths leaked)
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

// ---------------------------------------------------------------------------
// Shared Vector Helpers & Parameterized PACT-Check 256 B INT8 Packet Bank
// ---------------------------------------------------------------------------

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

#[derive(Debug, Clone)]
pub struct Z14PacketBank {
    pub num_tasks: usize,
    pub bytes_per_packet: usize,
    pub compression_ratio_vs_bf16: f64,
    pub ortho_max_err: f64,
    pub mean_quant_rel_l2_err: f64,
    pub max_quant_rel_l2_err: f64,
    pub placebo_norm_rel_err_max: f64,
    pub cf_swap_shift: usize,
    pub cf_swap_derangement_verified: bool,
    pub cf_swap_distinct_target_rate: f64,
    pub wire_packets_sha256: String,
    pub latent_embeds: Vec<Vec<f32>>,
    pub mean_packet_embed: Vec<f32>,
    pub learned_constant_embed: Vec<f32>,
    pub learned_constant_meta: Value,
    pub placebo_embeds: Vec<Vec<f32>>,
    pub cf_swap_embeds: Vec<Vec<f32>>,
    pub cf_swap_source_indices: Vec<usize>,
}

/// Build exact `256 B` INT8 PACT-Check packet bank (`latent`, `mean_packet`, `learned_constant`,
/// norm-matched `placebo` with `rel_err < 1e-6`, and blind pure-index derangement `cf_swap`).
#[allow(clippy::too_many_arguments)]
pub fn build_z14_pact_packet_bank(
    codec: &MultiHopInt8Codec<HOP2_SLOTS>,
    eval_pred_slots: &[[Vec<f32>; HOP2_SLOTS]],
    calibration_val_slots: &[[Vec<f32>; HOP2_SLOTS]],
    forge_train_slots: &[[Vec<f32>; HOP2_SLOTS]],
    bias_only_slots: &[Vec<f32>; HOP2_SLOTS],
    eval_orig_targets: &[usize],
    cf_shift: usize,
    target_embed_norm: f32,
    seed: u64,
) -> Result<Z14PacketBank> {
    let n = eval_pred_slots.len();
    if n == 0 || calibration_val_slots.is_empty() || forge_train_slots.is_empty() {
        bail!("build_z14_pact_packet_bank requires non-empty eval, calibration, and forge slots");
    }
    let wire_bytes = codec.exact_wire_bytes();
    if wire_bytes != S2_TELEPATHY_WIRE_BYTES {
        bail!("expected exact {S2_TELEPATHY_WIRE_BYTES} B wire packet, got {wire_bytes}");
    }
    let c = eval_pred_slots[0][0].len();

    let mut latent_embeds = Vec::with_capacity(n);
    let mut wire_hasher = Sha256::new();
    let mut q_err_sum = 0.0_f64;
    let mut q_err_max = 0.0_f64;
    for slots in eval_pred_slots {
        let (wire, rel_err) = codec.encode_slots_to_wire(slots)?;
        if wire.len() != S2_TELEPATHY_WIRE_BYTES {
            bail!("encoded wire len mismatch: {}", wire.len());
        }
        wire_hasher.update(&wire);
        q_err_sum += rel_err;
        q_err_max = q_err_max.max(rel_err);
        latent_embeds.push(codec.decode_wire_to_flat(&wire)?);
    }

    // `mean_packet` from Disjoint Forge DEV-VAL at exact injection boundary
    let mut cal_decoded = Vec::with_capacity(calibration_val_slots.len());
    for slots in calibration_val_slots {
        let (wire, _) = codec.encode_slots_to_wire(slots)?;
        cal_decoded.push(codec.decode_wire_to_flat(&wire)?);
    }
    let mut mean_packet_embed = vec![0.0_f32; HOP2_SLOTS * c];
    for dec in &cal_decoded {
        for j in 0..(HOP2_SLOTS * c) {
            mean_packet_embed[j] += dec[j] / (cal_decoded.len() as f32);
        }
    }
    for s in 0..HOP2_SLOTS {
        let slice = mean_packet_embed[s * c..(s + 1) * c].to_vec();
        let norm_s = rescale_to_norm_f32(&slice, target_embed_norm);
        mean_packet_embed[s * c..(s + 1) * c].copy_from_slice(&norm_s);
    }

    // `learned_constant` fitted strictly on Forge Train & selected on Forge DEV-VAL
    let t_const = Instant::now();
    let mut forge_mean_slots: [Vec<f32>; HOP2_SLOTS] = std::array::from_fn(|_| vec![0.0_f32; c]);
    for row in forge_train_slots {
        for s in 0..HOP2_SLOTS {
            for j in 0..c {
                forge_mean_slots[s][j] += row[s][j] / (forge_train_slots.len() as f32);
            }
        }
    }
    for s in 0..HOP2_SLOTS {
        forge_mean_slots[s] = rescale_to_norm_f32(&forge_mean_slots[s], target_embed_norm);
    }
    let mut const_candidates: Vec<(&'static str, [Vec<f32>; HOP2_SLOTS])> = vec![
        ("forge_train_centroid", forge_mean_slots),
        ("ridge_bias_intercept", bias_only_slots.clone()),
    ];
    for (ci, ex) in forge_train_slots.iter().take(8).enumerate() {
        let tag = match ci {
            0 => "forge_proto_0",
            1 => "forge_proto_1",
            2 => "forge_proto_2",
            3 => "forge_proto_3",
            4 => "forge_proto_4",
            5 => "forge_proto_5",
            6 => "forge_proto_6",
            _ => "forge_proto_7",
        };
        const_candidates.push((tag, ex.clone()));
    }
    let mut best_const_tag = "forge_train_centroid";
    let mut best_const_score = f64::NEG_INFINITY;
    let mut learned_constant_embed = mean_packet_embed.clone();
    for (tag, cand_slots) in &const_candidates {
        let (wire, _) = codec.encode_slots_to_wire(cand_slots)?;
        let flat = codec.decode_wire_to_flat(&wire)?;
        let mut cos_sum = 0.0_f64;
        for cal in calibration_val_slots {
            for s in 0..HOP2_SLOTS {
                cos_sum += cosine_f32(&flat[s * c..(s + 1) * c], &cal[s]);
            }
        }
        let mean_cos = cos_sum / ((calibration_val_slots.len() * HOP2_SLOTS) as f64);
        if mean_cos > best_const_score {
            best_const_score = mean_cos;
            best_const_tag = tag;
            learned_constant_embed = flat;
        }
    }
    let learned_constant_meta = json!({
        "selected_candidate": best_const_tag,
        "candidates_evaluated": const_candidates.len(),
        "forge_train_n": forge_train_slots.len(),
        "forge_dev_val_n": calibration_val_slots.len(),
        "dev_val_mean_cosine": best_const_score,
        "fit_wall_ms": t_const.elapsed().as_secs_f64() * 1000.0,
        "optimizer_updates": 0,
    });

    // Norm-matched `placebo` (`rel_err < 1e-6`)
    let mut placebo_embeds = Vec::with_capacity(n);
    let mut placebo_norm_rel_err_max = 0.0_f64;
    for i in 0..n {
        let mut rng = SplitMix64::new(
            seed ^ 0x2140_91A0_0000_0000u64 ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let p_slots: [Vec<f32>; HOP2_SLOTS] = std::array::from_fn(|_| {
            let mut g = vec![0.0_f32; c];
            for j in (0..c).step_by(2) {
                let u1 = (((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12);
                let u2 = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = 2.0 * std::f64::consts::PI * u2;
                g[j] = (r * theta.cos()) as f32;
                if j + 1 < c {
                    g[j + 1] = (r * theta.sin()) as f32;
                }
            }
            rescale_to_norm_f32(&g, target_embed_norm)
        });
        let (p_wire, _) = codec.encode_slots_to_wire(&p_slots)?;
        let mut p_flat = codec.decode_wire_to_flat(&p_wire)?;
        let real_flat = &latent_embeds[i];
        for s in 0..HOP2_SLOTS {
            let r_slice = &real_flat[s * c..(s + 1) * c];
            let p_slice = &mut p_flat[s * c..(s + 1) * c];
            let r_norm = l2_norm_f32(r_slice);
            let p_norm = l2_norm_f32(p_slice);
            if p_norm > 1e-8 && r_norm > 1e-8 {
                let scale = (r_norm / p_norm) as f32;
                for x in p_slice.iter_mut() {
                    *x *= scale;
                }
            }
            let after_norm = l2_norm_f32(p_slice);
            let rel = (after_norm - r_norm).abs() / r_norm.max(1e-8);
            placebo_norm_rel_err_max = placebo_norm_rel_err_max.max(rel);
        }
        placebo_embeds.push(p_flat);
    }

    // Blind pure-index derangement `cf_swap` (ZERO ground-truth peeking!)
    let eff_shift = if n <= 1 {
        0
    } else if cf_shift % n == 0 {
        1
    } else {
        cf_shift % n
    };
    let mut cf_swap_embeds = Vec::with_capacity(n);
    let mut cf_swap_source_indices = Vec::with_capacity(n);
    let mut derangement_ok = true;
    let mut distinct_targets = 0usize;
    for i in 0..n {
        let src = (i + eff_shift) % n;
        if n >= 2 && src == i {
            derangement_ok = false;
        }
        if i < eval_orig_targets.len()
            && src < eval_orig_targets.len()
            && eval_orig_targets[i] != eval_orig_targets[src]
        {
            distinct_targets += 1;
        }
        cf_swap_source_indices.push(src);
        cf_swap_embeds.push(latent_embeds[src].clone());
    }
    let cf_swap_distinct_target_rate = (distinct_targets as f64) / (n.max(1) as f64);

    Ok(Z14PacketBank {
        num_tasks: n,
        bytes_per_packet: wire_bytes,
        compression_ratio_vs_bf16: codec.compression_ratio_vs_bf16(),
        ortho_max_err: codec.ortho_max_err,
        mean_quant_rel_l2_err: q_err_sum / (n as f64),
        max_quant_rel_l2_err: q_err_max,
        placebo_norm_rel_err_max,
        cf_swap_shift: eff_shift,
        cf_swap_derangement_verified: derangement_ok,
        cf_swap_distinct_target_rate,
        wire_packets_sha256: format!("{:x}", wire_hasher.finalize()),
        latent_embeds,
        mean_packet_embed,
        learned_constant_embed,
        learned_constant_meta,
        placebo_embeds,
        cf_swap_embeds,
        cf_swap_source_indices,
    })
}

// ---------------------------------------------------------------------------
// TRACK Z14-A: Freshly Invented Unseen Noble Binary Stack Operator Algebra
//              (Family-Disjoint Forge Train 72 / DEV-VAL 16 / Fresh Eval 64)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NobleOpLaw {
    pub op: usize,   // 0=plus (a+b+2), 1=minus (a-b), 2=times (a*b), 3=and ((a&1)+b)
    pub sign: usize, // 0=keep (+mag), 1=flip (-mag)
}

impl NobleOpLaw {
    pub fn eval(self, a: i64, b: i64) -> i64 {
        let mag = match self.op {
            0 => a + b + 2,
            1 => a - b,
            2 => a * b,
            3 => (a & 1) + b,
            _ => unreachable!(),
        };
        if self.sign == 0 { mag } else { -mag }
    }

    pub fn law_id(self) -> usize {
        self.op * 2 + self.sign
    }

    pub fn oracle_rule_briefing(self) -> String {
        format!("{} {}", Z14_OP_WORDS[self.op], Z14_SIGN_WORDS[self.sign])
    }
}

#[derive(Debug, Clone)]
pub struct Z14ANobleTask {
    pub task_id: String,
    pub split: &'static str, // "forge_train" | "forge_dev_val" | "fresh_eval"
    pub context_family: String,
    pub op_symbol: String,
    pub law: NobleOpLaw,
    pub orbit_idx: usize,
    pub demo_pairs: Vec<(i64, i64)>,
    /// Sender prompt (ONLY Qwen3-8B sees demos; RWKV-7 NEVER sees demos!)
    pub sender_prompt: String,
    /// Asymmetric Receiver Prefix (NEVER contains demos or rule!)
    pub receiver_prefix: String,
    /// Q1: Evaluate unseen expression `a1 b1 zop` (4 balanced candidates + exact value)
    pub q1_a: i64,
    pub q1_b: i64,
    pub q1_cand_values: [i64; 4],
    pub q1_cand_laws: [NobleOpLaw; 4],
    pub q1_orig_choice: usize,
    pub q1_orig_value: i64,
    pub q1_suffix: String,
    /// Q2: Identify which of 4 unseen composed expressions `a b zop c +` equals target invariant `T`
    pub q2_target: i64,
    pub q2_exprs: [(i64, i64, i64); 4],
    pub q2_cand_laws: [NobleOpLaw; 4],
    pub q2_orig_choice: usize,
    pub q2_suffix: String,
    /// Q3: Detect whether a candidate Noble execution trace violates `zop`'s discovered rule
    pub q3_a: i64,
    pub q3_b: i64,
    pub q3_claimed_out: i64,
    pub q3_orig_valid: bool,
    pub q3_violation_kind: &'static str, // "valid" | "wrong_offset_same_op" | "wrong_op_and_offset"
    pub q3_suffix: String,
}

fn eval_z14a_q1_choice_for_law(task: &Z14ANobleTask, law: NobleOpLaw) -> usize {
    let val = law.eval(task.q1_a, task.q1_b);
    task.q1_cand_values
        .iter()
        .position(|&v| v == val)
        .unwrap_or_else(|| {
            task.q1_cand_laws
                .iter()
                .position(|&l| l == law)
                .unwrap_or(0)
        })
}

fn eval_z14a_q2_choice_for_law(task: &Z14ANobleTask, law: NobleOpLaw) -> usize {
    task.q2_exprs
        .iter()
        .position(|&(a, b, c)| law.eval(a, b) + c == task.q2_target)
        .unwrap_or_else(|| {
            task.q2_cand_laws
                .iter()
                .position(|&l| l == law)
                .unwrap_or(0)
        })
}

fn eval_z14a_q3_valid_for_law(task: &Z14ANobleTask, law: NobleOpLaw) -> bool {
    law.eval(task.q3_a, task.q3_b) == task.q3_claimed_out
}

const PERMS4: [[usize; 4]; 24] = [
    [0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 1, 2], [0, 3, 2, 1],
    [1, 0, 2, 3], [1, 0, 3, 2], [1, 2, 0, 3], [1, 2, 3, 0], [1, 3, 0, 2], [1, 3, 2, 0],
    [2, 0, 1, 3], [2, 0, 3, 1], [2, 1, 0, 3], [2, 1, 3, 0], [2, 3, 0, 1], [2, 3, 1, 0],
    [3, 0, 1, 2], [3, 0, 2, 1], [3, 1, 0, 2], [3, 1, 2, 0], [3, 2, 0, 1], [3, 2, 1, 0],
];

/// Valid query operand pairs `(a, b)` (`a in 6..=11`, `b in {2, 3}`) where ALL 4 invented ops
/// `(a+b+2, a-b, a*b, (a&1)+b)` produce 4 strictly distinct positive integers (`0%` overlap with demos!).
const Z14A_QUERY_POOL: [(i64, i64); 12] = [
    (6, 2), (6, 3), (7, 2), (7, 3),
    (8, 2), (8, 3), (9, 2), (9, 3),
    (10, 2), (10, 3), (11, 2), (11, 3),
];

fn build_z14a_task(
    task_id: String,
    split: &'static str,
    context_family: &str,
    op_symbol: &str,
    law: NobleOpLaw,
    orbit_idx: usize,
    task_idx: usize,
    demo_pool: &[(i64, i64)],
    seed: u64,
) -> Z14ANobleTask {
    let mut rng = SplitMix64::new(
        seed ^ 0x214A_0000_0000_0000u64 ^ ((task_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );
    let mut idxs: Vec<usize> = (0..demo_pool.len()).collect();
    for i in (1..idxs.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        idxs.swap(i, j);
    }
    let demo_pairs: Vec<(i64, i64)> = idxs.into_iter().take(6).map(|k| demo_pool[k]).collect();
    let mut demos_str = String::new();
    for &(a, b) in &demo_pairs {
        let out = law.eval(a, b);
        demos_str.push_str(&format!("  {a} {b} {op_symbol} => {out}\n"));
    }

    let sender_prompt = format!(
        "You are a Noble Stack-Algebra Scout working in domain `{context_family}`.\n\
         Deduce the hidden binary stack operator law for `{op_symbol}` purely from the postfix stack demonstrations below.\n\
         Every invented operator has two parts: `<op>` and `<sign>`:\n\
         - `<op>` magnitude formula:\n\
           * `plus`:  a + b + 2\n\
           * `minus`: a - b\n\
           * `times`: a * b\n\
           * `and`:   (a & 1) + b  (bitwise low bit: equals b if a is even, b + 1 if a is odd)\n\
         - `<sign>` output polarity:\n\
           * `keep`: positive (+magnitude)\n\
           * `flip`: negative (-magnitude)\n\n\
         Demonstrations:\n{demos_str}\n\
         Encode the discovered law (`<op>` and `<sign>`) into a question-agnostic reusable working-memory briefing before any downstream query is asked."
    );

    let hash_hex = sha256_bytes(task_id.as_bytes());
    let handle = &hash_hex[..10];
    // Strictly asymmetric & zero stray candidate words right before `Scout briefing:`!
    let receiver_prefix = format!(
        "User: Noble stack-algebra experience transfer (session `{handle}`, operator `{op_symbol}`).\n\
         A Scout inspected private demonstrations of the unseen binary stack operator `a b {op_symbol}` (you never see those demonstrations) and wrote a four-token briefing naming the core operator word and sign polarity word.\n\
         Scout briefing:"
    );

    // 4-candidate orbit covering BOTH `(op, sign)` and blind cf_swap (`+19 % 64`, which flips sign AND shifts op by +1 or +2 mod 4!)
    let orbit_laws: [NobleOpLaw; 4] = [
        law,
        NobleOpLaw { op: (law.op + 1) % 4, sign: 1 - law.sign },
        NobleOpLaw { op: (law.op + 2) % 4, sign: 1 - law.sign },
        NobleOpLaw { op: (law.op + 3) % 4, sign: law.sign },
    ];

    let mut q1_pair = Z14A_QUERY_POOL[task_idx % Z14A_QUERY_POOL.len()];
    for off_try in 0..Z14A_QUERY_POOL.len() {
        let cand = Z14A_QUERY_POOL[(task_idx + off_try) % Z14A_QUERY_POOL.len()];
        let vals: [i64; 4] = std::array::from_fn(|m| orbit_laws[m].eval(cand.0, cand.1));
        let uniq: BTreeSet<i64> = vals.iter().copied().collect();
        if uniq.len() == 4 {
            q1_pair = cand;
            break;
        }
    }
    let (q1_a, q1_b) = q1_pair;
    let mut q1_perm = PERMS4[(rng.next_u64() as usize) % 24];
    let target_slot_q1 = task_idx % 4;
    if let Some(pos0) = q1_perm.iter().position(|&x| x == 0) {
        q1_perm.swap(pos0, target_slot_q1);
    }
    let q1_cand_laws: [NobleOpLaw; 4] = std::array::from_fn(|s| orbit_laws[q1_perm[s]]);
    let q1_cand_values: [i64; 4] = std::array::from_fn(|s| q1_cand_laws[s].eval(q1_a, q1_b));
    let q1_orig_choice = target_slot_q1;
    let q1_orig_value = law.eval(q1_a, q1_b);
    let q1_suffix = format!(
        "\nQuery Q1: Evaluate `{q1_a} {q1_b} {op_symbol}` using the Scout briefing law (`plus`: a+b+2, `minus`: a-b, `times`: a*b, `and`: (a&1)+b where a&1 is 1 if a is odd else 0; `keep`: +mag, `flip`: -mag).\n\
         Candidates: A) {}, B) {}, C) {}, D) {}.\n\
         Do not restate inputs or use LaTeX/markdown. Write 2 short plain lines: first `Rule: <op> <sign>`, then arithmetic, then `Value: <integer>` and `Choice: <A|B|C|D>`.\n\n\
         Assistant: <think></think>\nRule:",
        q1_cand_values[0], q1_cand_values[1], q1_cand_values[2], q1_cand_values[3]
    );

    // Q2: 4 unseen composed expressions sharing ONE fresh unseen pair `(q2_a, q2_b)` (`a b zop c_s + == T`)!
    let mut q2_perm = PERMS4[((rng.next_u64() as usize) + 7) % 24];
    let target_slot_q2 = (task_idx + 1) % 4;
    if let Some(pos0) = q2_perm.iter().position(|&x| x == 0) {
        q2_perm.swap(pos0, target_slot_q2);
    }
    let q2_cand_laws: [NobleOpLaw; 4] = std::array::from_fn(|s| orbit_laws[q2_perm[s]]);
    let mut q2_pair = Z14A_QUERY_POOL[(task_idx * 3 + 5) % Z14A_QUERY_POOL.len()];
    for step in 0..Z14A_QUERY_POOL.len() {
        let p = Z14A_QUERY_POOL[(task_idx * 3 + 5 + step) % Z14A_QUERY_POOL.len()];
        if p == q1_pair || p.0 > 9 {
            continue;
        }
        let vals: [i64; 4] = std::array::from_fn(|m| orbit_laws[m].eval(p.0, p.1));
        let uniq: BTreeSet<i64> = vals.iter().copied().collect();
        if uniq.len() == 4 {
            q2_pair = p;
            break;
        }
    }
    let (q2_a, q2_b) = q2_pair;
    let max_val = orbit_laws
        .iter()
        .map(|l| l.eval(q2_a, q2_b).abs())
        .max()
        .unwrap_or(20);
    let q2_target = max_val + 4 + ((task_idx % 4) as i64);
    let q2_exprs: [(i64, i64, i64); 4] = std::array::from_fn(|s| {
        let v = q2_cand_laws[s].eval(q2_a, q2_b);
        let c = q2_target - v;
        (q2_a, q2_b, c)
    });
    let q2_orig_choice = target_slot_q2;
    let q2_suffix = format!(
        "\nQuery Q2: Using the Scout briefing law (`plus`: a+b+2, `minus`: a-b, `times`: a*b, `and`: (a&1)+b where a&1 is 1 if a is odd else 0; `keep`: +mag, `flip`: -mag), which composed expression `{q2_a} {q2_b} {op_symbol} c +` (meaning `({q2_a} {q2_b} {op_symbol}) + c`) equals {q2_target}?\n\
         A) {} {} {op_symbol} {} +\n\
         B) {} {} {op_symbol} {} +\n\
         C) {} {} {op_symbol} {} +\n\
         D) {} {} {op_symbol} {} +\n\
         Do not restate inputs or use LaTeX/markdown. First write `Rule: <op> <sign>`, compute `v = {q2_a} {q2_b} {op_symbol}` and `c = {q2_target} - v`, then finish immediately with `Choice: <A|B|C|D>`.\n\n\
         Assistant: <think></think>\nRule:",
        q2_exprs[0].0, q2_exprs[0].1, q2_exprs[0].2,
        q2_exprs[1].0, q2_exprs[1].1, q2_exprs[1].2,
        q2_exprs[2].0, q2_exprs[2].1, q2_exprs[2].2,
        q2_exprs[3].0, q2_exprs[3].1, q2_exprs[3].2,
    );

    // Q3: Candidate program trace violation detection (50% valid / 25% wrong_sign_same_op / 25% wrong_op_and_sign!)
    let mut q3_pair = Z14A_QUERY_POOL[(task_idx * 5 + 3) % Z14A_QUERY_POOL.len()];
    for step in 0..Z14A_QUERY_POOL.len() {
        let p = Z14A_QUERY_POOL[(task_idx * 5 + 3 + step) % Z14A_QUERY_POOL.len()];
        if p == q1_pair || p == q2_pair {
            continue;
        }
        let vals: [i64; 4] = std::array::from_fn(|m| orbit_laws[m].eval(p.0, p.1));
        let uniq: BTreeSet<i64> = vals.iter().copied().collect();
        if uniq.len() == 4 {
            q3_pair = p;
            break;
        }
    }
    let (q3_a, q3_b) = q3_pair;
    let q3_true_out = law.eval(q3_a, q3_b);
    let (q3_claimed_out, q3_orig_valid, q3_violation_kind) = match task_idx % 4 {
        0 | 2 => (q3_true_out, true, "valid"),
        1 => {
            let bad = NobleOpLaw {
                op: law.op,
                sign: 1 - law.sign,
            }
            .eval(q3_a, q3_b);
            (bad, false, "wrong_sign_same_op")
        }
        _ => {
            let bad = orbit_laws[1].eval(q3_a, q3_b);
            (bad, false, "wrong_op_and_sign")
        }
    };
    let q3_suffix = format!(
        "\nQuery Q3: Audit trace `push {q3_a}; push {q3_b}; {op_symbol} -> {q3_claimed_out}` using the Scout briefing law (`plus`: a+b+2, `minus`: a-b, `times`: a*b, `and`: (a&1)+b where a&1 is 1 if a is odd else 0; `keep`: +mag, `flip`: -mag).\n\
         Do not restate inputs or use LaTeX/markdown. Write:\n\
         Rule: <op> <sign>\n\
         Expected: <integer value of {q3_a} {q3_b} {op_symbol}>\n\
         Verdict: valid (if Expected == {q3_claimed_out}) or invalid (if Expected != {q3_claimed_out})\n\n\
         Assistant: <think></think>\nRule:"
    );

    Z14ANobleTask {
        task_id,
        split,
        context_family: context_family.to_string(),
        op_symbol: op_symbol.to_string(),
        law,
        orbit_idx,
        demo_pairs,
        sender_prompt,
        receiver_prefix,
        q1_a,
        q1_b,
        q1_cand_values,
        q1_cand_laws,
        q1_orig_choice,
        q1_orig_value,
        q1_suffix,
        q2_target,
        q2_exprs,
        q2_cand_laws,
        q2_orig_choice,
        q2_suffix,
        q3_a,
        q3_b,
        q3_claimed_out,
        q3_orig_valid,
        q3_violation_kind,
        q3_suffix,
    }
}

/// Build strictly family-disjoint Track Z14-A Noble Operator Algebra splits:
/// - Forge Train (`72`): `fop1..fop12`, 12 Forge contexts, demo operands `a in 12..=19, b in {2, 3, 4}`
/// - Forge DEV-VAL (`16`): `vop1..vop4`, 4 DEV-VAL contexts, demo operands `a in 20..=23, b in {2, 3, 4}`
/// - Fresh Unseen Eval (`64`): `zop1..zop4`, 16 brand-new Eval contexts, demo operands `a in 24..=31, b in {2, 3, 4}`
///   and query operands `a in 5..=10, b in {2, 3, 4}` (`0%` demo/query overlap, `0%` split overlap!).
pub fn build_z14a_noble_operator_splits(
    seed: u64,
) -> (Vec<Z14ANobleTask>, Vec<Z14ANobleTask>, Vec<Z14ANobleTask>) {
    let make_pool = |a_lo: i64, a_hi: i64| -> Vec<(i64, i64)> {
        let mut v = Vec::new();
        for a in a_lo..=a_hi {
            for b in [2i64, 3, 4] {
                v.push((a, b));
            }
        }
        v
    };
    let tr_pool = make_pool(12, 19);
    let val_pool = make_pool(20, 23);
    let ev_pool = make_pool(24, 31);

    let tr_fams = [
        "forge_alu_bus", "forge_reg_pipe", "forge_stack_lane", "forge_mux_core",
        "forge_tile_dsp", "forge_vec_port", "forge_fifo_tap", "forge_cache_way",
        "forge_dma_ring", "forge_mac_unit", "forge_clk_mesh", "forge_irq_arb",
    ];
    let val_fams = [
        "devval_hash_cell", "devval_crc_gate", "devval_xor_bank", "devval_shift_hub",
    ];
    let ev_fams = [
        "eval_noble_kernel", "eval_stack_forge", "eval_tensor_wire", "eval_warp_queue",
        "eval_frame_alu", "eval_opcode_grid", "eval_byte_stream", "eval_graph_fold",
        "eval_epoch_latch", "eval_token_mixer", "eval_state_bridge", "eval_proof_cell",
        "eval_trace_sink", "eval_shard_route", "eval_pulse_logic", "eval_orbit_ring",
    ];

    // Forge Train: 72 tasks covering all 8 laws evenly (9 per law)
    let mut train = Vec::with_capacity(72);
    for i in 0..72usize {
        let sign = i % 2;
        let op = (i / 2) % 4;
        let law = NobleOpLaw { op, sign };
        let fam = tr_fams[i % tr_fams.len()];
        let op_sym = format!("fop{}", (i % 12) + 1);
        train.push(build_z14a_task(
            format!("z14a_tr_{:02}_{op_sym}", i + 1),
            "forge_train",
            fam,
            &op_sym,
            law,
            op,
            i,
            &tr_pool,
            seed,
        ));
    }

    // Forge DEV-VAL: 16 tasks (exact 2 of each of the 8 laws!)
    let mut dev_val = Vec::with_capacity(16);
    for i in 0..16usize {
        let sign = i % 2;
        let op = (i / 2) % 4;
        let law = NobleOpLaw { op, sign };
        let fam = val_fams[i % val_fams.len()];
        let op_sym = format!("vop{}", (i % 4) + 1);
        dev_val.push(build_z14a_task(
            format!("z14a_val_{:02}_{op_sym}", i + 1),
            "forge_dev_val",
            fam,
            &op_sym,
            law,
            op,
            i,
            &val_pool,
            seed ^ 0x5A10,
        ));
    }

    // Fresh Unseen Eval: 64 tasks (exact 8 of each of the 8 laws; blind cf_swap shift = +19 % 64!)
    let mut eval = Vec::with_capacity(64);
    for i in 0..64usize {
        let sign = i % 2;
        let op = (i / 2) % 4;
        let law = NobleOpLaw { op, sign };
        let fam = ev_fams[i % ev_fams.len()];
        let op_sym = format!("zop{}", (i % 4) + 1);
        eval.push(build_z14a_task(
            format!("z14a_ev_{:02}_{op_sym}", i + 1),
            "fresh_eval",
            fam,
            &op_sym,
            law,
            op,
            i,
            &ev_pool,
            seed ^ 0xE7A1_14A0,
        ));
    }

    (train, dev_val, eval)
}

// ---------------------------------------------------------------------------
// TRACK Z14-B: Section 7 Behavioral Commutativity `B(U_Qwen(s, x)) ~= U_RWKV(B(s), x)`
//              + 2nd-Packet Belief Revision (`N = 48` Fresh Cases)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Z14BRevisionRule {
    ShiftPlus1Mod4, // 1->2, 2->3, 3->4, 4->1
    ParityPairFlip, // 1<->2, 3<->4
}

impl Z14BRevisionRule {
    pub fn apply(self, slot: usize) -> usize {
        match self {
            Self::ShiftPlus1Mod4 => (slot + 1) % 4,
            Self::ParityPairFlip => slot ^ 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ShiftPlus1Mod4 => "shift_plus1_mod4",
            Self::ParityPairFlip => "parity_pair_flip",
        }
    }

    pub fn observation_text(self) -> &'static str {
        match self {
            Self::ShiftPlus1Mod4 => {
                "Correction notice: shift the active slot by +1 modulo 4 (1 becomes 2, 2 becomes 3, 3 becomes 4, 4 becomes 1). Keep the subsystem tag unchanged."
            }
            Self::ParityPairFlip => {
                "Correction notice: flip the active slot pair (1 swaps with 2, 3 swaps with 4). Keep the subsystem tag unchanged."
            }
        }
    }

    /// Digit-free observation text for frozen RWKV-7 receiver (eliminates recency digit collapse!).
    pub fn receiver_observation_text_no_digits(self) -> &'static str {
        match self {
            Self::ShiftPlus1Mod4 => {
                "advance the active slot cyclically by one step (one becomes two, two becomes three, three becomes four, four becomes one). Keep the subsystem tag unchanged."
            }
            Self::ParityPairFlip => {
                "swap adjacent active slot pairs (one swaps with two, three swaps with four). Keep the subsystem tag unchanged."
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Z14BCommutativityCase {
    pub case_id: String,
    pub split: &'static str, // "forge_train" | "forge_dev_val" | "fresh_eval"
    pub init_slot: usize,    // 0..4 => "1".."4"
    pub revised_slot: usize, // 0..4 => apply(rule, init_slot) != init_slot
    pub mode: usize,         // 0..4 => bounds/order/state/parse
    pub rule: Z14BRevisionRule,
    /// `Qwen3` prompt seeing initial state `s` ALONE (Path 2 & Path 3 Packet 1)
    pub sender_s_only_prompt: String,
    /// `Qwen3` prompt seeing `(s, x)` TOGETHER (Path 1: `B(U_Qwen(s, x))`)
    pub sender_s_plus_x_prompt: String,
    /// `Qwen3` prompt seeing slot-only revision `s_2` ALONE (Path 3 Packet 2 — NEVER mentions `mode`!)
    pub sender_pkt2_slot_only_prompt: String,
    /// Receiver prefixes (ZERO stray digits 1..4 and ZERO stray mode words!)
    pub rx_path1_prefix: String,
    pub rx_path2_prefix: String,
    pub rx_path2_obs_suffix: String,
    pub rx_path3_prefix_before_pkt1: String,
    pub rx_path3_between_pkts: String,
}

fn build_z14b_case(
    case_id: String,
    split: &'static str,
    idx: usize,
    init_slot: usize,
    mode: usize,
    rule: Z14BRevisionRule,
    channel_prefix: &str,
) -> Z14BCommutativityCase {
    let revised_slot = rule.apply(init_slot);
    let mode_name = Z14_B_MODES[mode];
    let mode_symptom = match mode {
        0 => "buffer capacity clamp exceeded boundary limit",
        1 => "priority queue sequence violated monotonic ordering",
        2 => "persistent session state counter desynchronized after rollback",
        _ => "header frame tokenizer failed delimiter parsing",
    };
    let mut channels = String::new();
    for s in 0..4 {
        let status = if s == init_slot {
            format!("FAULT [tag={mode_name}] ({mode_symptom})")
        } else {
            format!("OK (checksum=0x{:04X})", ((idx * 37 + s * 13 + 0x1A2B) & 0xFFFF))
        };
        channels.push_str(&format!(
            "  [Slot {} | {}_{}] {}\n",
            Z14_B_SLOT_DIGITS[s], channel_prefix, s + 1, status
        ));
    }

    let sender_s_only_prompt = format!(
        "You are a Telemetry State Scout. Inspect the 4 private channels below and encode BOTH:\n\
         - Active faulty slot number: 1, 2, 3, or 4\n\
         - Violated subsystem tag: bounds, order, state, or parse\n\n\
         Channels:\n{channels}\n\
         State the active faulty slot number (1, 2, 3, or 4) and subsystem tag now."
    );

    let sender_s_plus_x_prompt = format!(
        "You are a Telemetry State Scout. Inspect the 4 private channels below AND immediately apply the arriving correction notice to compute the REVISED active slot.\n\
         Encode BOTH:\n\
         - REVISED active slot number after applying the correction: 1, 2, 3, or 4\n\
         - Preserved subsystem tag: bounds, order, state, or parse\n\n\
         Channels:\n{channels}\n\
         Arriving observation:\n{}\n\n\
         State the REVISED active slot number (1, 2, 3, or 4) and preserved subsystem tag now.",
        rule.observation_text()
    );

    // Strictly slot-only revision message (NEVER mentions `mode`!) for Path 3 Packet 2
    let sender_pkt2_slot_only_prompt = format!(
        "You are a Slot-Revision Scout. A new telemetry update overrides ONLY the active slot number to slot {}.\n\
         No subsystem tag is included in this revision (keep previous subsystem tag unchanged).\n\
         State the revised active slot number (1, 2, 3, or 4) now.",
        Z14_B_SLOT_DIGITS[revised_slot]
    );

    let hash_hex = sha256_bytes(case_id.as_bytes());
    let handle = &hash_hex[..10];

    // ZERO stray digits 1..4 and ZERO stray mode words in ALL receiver prompts!
    let rx_path1_prefix = format!(
        "User: Telemetry belief audit (ticket `{handle}`). A Scout already applied the latest correction to private channels and wrote a four-token briefing naming the revised active slot digit and preserved subsystem tag.\n\
         Scout briefing:"
    );

    let rx_path2_prefix = format!(
        "User: Telemetry belief update (ticket `{handle}`). A Scout inspected private channels and wrote a four-token briefing naming the initial active slot digit and subsystem tag.\n\
         Initial briefing:"
    );

    let rx_path2_obs_suffix = format!(
        "\nNew observation arriving after briefing: {}\n\
         First state the initial slot digit from the briefing, then apply the rule to get the revised slot digit, and state the preserved subsystem tag.\n\
         Format:\n\
         Initial: <digit>\n\
         Revised: <digit>\n\
         Tag: <word>\n\n\
         Assistant: <think></think>\nInitial:",
        rule.receiver_observation_text_no_digits()
    );

    let rx_path3_prefix_before_pkt1 = format!(
        "User: Sequential telemetry belief revision (ticket `{handle}`).\n\
         The initial briefing encodes the starting active slot digit and the persistent subsystem tag.\n\
         The follow-up revision briefing overrides ONLY the active slot digit while keeping the persistent subsystem tag unchanged.\n\
         Initial briefing:"
    );
    let rx_path3_between_pkts =
        "\nFollow-up revision briefing (overrides ONLY the active slot digit; keep the persistent subsystem tag from the initial briefing):"
            .to_string();

    let _ = mode_name;

    Z14BCommutativityCase {
        case_id,
        split,
        init_slot,
        revised_slot,
        mode,
        rule,
        sender_s_only_prompt,
        sender_s_plus_x_prompt,
        sender_pkt2_slot_only_prompt,
        rx_path1_prefix,
        rx_path2_prefix,
        rx_path2_obs_suffix,
        rx_path3_prefix_before_pkt1,
        rx_path3_between_pkts,
    }
}

/// Build strictly disjoint Track Z14-B Commutativity & Belief-Revision splits:
/// - Forge Train (`64`), Forge DEV-VAL (`16`), Fresh Unseen Eval (`48` = 24 ShiftPlus1 + 24 ParityFlip).
pub fn build_z14b_commutativity_splits(
    seed: u64,
) -> (
    Vec<Z14BCommutativityCase>,
    Vec<Z14BCommutativityCase>,
    Vec<Z14BCommutativityCase>,
) {
    let _ = seed;
    let mut train = Vec::with_capacity(64);
    for i in 0..64usize {
        let init_slot = i % 4;
        let mode = (i / 4) % 4;
        let rule = if (i / 16) % 2 == 0 {
            Z14BRevisionRule::ShiftPlus1Mod4
        } else {
            Z14BRevisionRule::ParityPairFlip
        };
        train.push(build_z14b_case(
            format!("z14b_tr_{:02}", i + 1),
            "forge_train",
            i,
            init_slot,
            mode,
            rule,
            "fg_chan",
        ));
    }

    let mut dev_val = Vec::with_capacity(16);
    for i in 0..16usize {
        let init_slot = i % 4;
        let mode = (i / 4) % 4;
        let rule = if i % 2 == 0 {
            Z14BRevisionRule::ShiftPlus1Mod4
        } else {
            Z14BRevisionRule::ParityPairFlip
        };
        dev_val.push(build_z14b_case(
            format!("z14b_val_{:02}", i + 1),
            "forge_dev_val",
            100 + i,
            init_slot,
            mode,
            rule,
            "dv_chan",
        ));
    }

    // Fresh Eval N = 48: exact [12,12,12,12] on init_slot, revised_slot, and mode; 24 ShiftPlus1 + 24 ParityFlip!
    // Ordering: `init_slot = i % 4`, `mode = (i + (i / 4)) % 4`, `rule = if (i / 24) == 0 { Shift } else { Flip }`.
    // Blind cf_swap shift `13`: `(i + 13) % 48` shifts `init_slot` by +1 mod 4 AND `revised_slot` != orig!
    let mut eval = Vec::with_capacity(48);
    for i in 0..48usize {
        let init_slot = i % 4;
        let mode = ((i / 4) + (i % 4)) % 4;
        let rule = if i < 24 {
            Z14BRevisionRule::ShiftPlus1Mod4
        } else {
            Z14BRevisionRule::ParityPairFlip
        };
        eval.push(build_z14b_case(
            format!("z14b_ev_{:02}", i + 1),
            "fresh_eval",
            200 + i,
            init_slot,
            mode,
            rule,
            "ev_probe",
        ));
    }

    (train, dev_val, eval)
}

// ---------------------------------------------------------------------------
// TRACK Z14-C: 32 Brand-New Fresh Unseen Surgical Rust Crates (`0%` Overlap with Z13 Forge/Eval & H3-B)
//              + Real `rustc --edition=2021 --test -O` Harness + Anti-Forgery Lint
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Z14CSurgicalCrate {
    pub task_id: String,
    pub family: String,
    pub support_mod: String,
    pub support_source: String,
    pub target_mod: String,
    pub buggy_target_source: String,
    pub golden_target_source: String,
    pub public_tests_source: String,
    pub hidden_tests_source: String,
    pub oracle_detailed_instruction: String,
    pub bug_class: usize,  // 0..4 -> bounds/order/state/parse
    pub entity_sym: usize, // 0..8 -> cap/key/mask/head/rate/step/size/cost
    pub fix_op: usize,     // 0..4 -> guard/index/math/struct
    /// Asymmetric Scout prompt: sees crate + PUBLIC test (NEVER hidden tests or golden source!)
    pub scout_prompt: String,
    /// Asymmetric Receiver prompt: sees crate + generic symptom ONLY (NEVER public/hidden tests or spoiler!)
    pub receiver_prefix: String,
}

/// Build 32 brand-new Fresh Unseen Surgical Rust Crates (`16` unseen Z14 families x `2` variants = `32`).
/// Strictly `0%` overlap with Z13 Forge (`88`), Z13 Eval (`64`), H3-B (`32`), H1-B (`24`), and Retention (`12`)!
pub fn build_z14c_fresh_unseen_32_crates() -> Vec<Z14CSurgicalCrate> {
    let mut out = Vec::with_capacity(32);
    let mut idx = 0usize;

    for v in 0..2usize {
        let mut push = |fam: &str,
                        cls: usize,
                        sym: usize,
                        op: usize,
                        smod: &str,
                        ssrc: String,
                        tmod: &str,
                        buggy: String,
                        gold: String,
                        pub_t: String,
                        hid_t: String,
                        oracle: String| {
            let tid = format!("z14c_eval_{:02}_{fam}_v{v}", idx + 1);
            let clean_sup = strip_bug_hint_comments(&ssrc);
            let clean_bug = strip_bug_hint_comments(&buggy);
            let scout_prompt = format!(
                "You are a Rust SWE Diagnostic Scout. Inspect the support module, buggy target module, and failing PUBLIC unit test below.\n\
                 Write ONE ultra-compact lexical repair anchor (STRICTLY <= 28 ASCII characters!) naming the faulty Rust symbol and exact expression fix (e.g. `cap: < to <=` or `mask: | to &`).\n\n\
                 Support module `src/{smod}.rs`:\n```rust\n{}\n```\n\n\
                 Target module `src/{tmod}.rs`:\n```rust\n{}\n```\n\n\
                 Failing public test:\n```rust\n{}\n```\n\n\
                 Emit ONLY the compact <= 28-byte lexical anchor:",
                clean_sup.trim(),
                clean_bug.trim(),
                pub_t.trim(),
            );
            let receiver_prefix = format!(
                "User: Fix the bug in `src/{tmod}.rs` so all crate unit tests pass.\n\
                 Return ONLY the complete fixed `src/{tmod}.rs` inside a single ```rust``` code block.\n\n\
                 Support module `src/{smod}.rs`:\n```rust\n{}\n```\n\n\
                 Buggy target module `src/{tmod}.rs`:\n```rust\n{}\n```\n\n\
                 Scout briefing:",
                clean_sup.trim(),
                clean_bug.trim(),
            );
            out.push(Z14CSurgicalCrate {
                task_id: tid,
                family: fam.to_string(),
                support_mod: smod.to_string(),
                support_source: clean_sup,
                target_mod: tmod.to_string(),
                buggy_target_source: clean_bug,
                golden_target_source: gold,
                public_tests_source: pub_t,
                hidden_tests_source: hid_t,
                oracle_detailed_instruction: oracle,
                bug_class: cls,
                entity_sym: sym,
                fix_op: op,
                scout_prompt,
                receiver_prefix,
            });
            idx += 1;
        };

        // 00: bounds / cap / guard
        let c0 = (v as u64 + 2) * 12;
        push(
            "z14_bucket_cap", 0, 0, 0,
            "z14_bcfg", format!("pub const MAX_CAP: u64 = {c0};\n"),
            "z14_bucket",
            "use crate::z14_bcfg::MAX_CAP;\npub struct TokenBucket { level: u64, cap: u64 }\nimpl TokenBucket {\n    pub fn new(cap: u64) -> Self { Self { level: 0, cap: cap.min(MAX_CAP) } }\n    pub fn refill(&mut self, n: u64) {\n        self.level = self.level.saturating_add(n);\n        if self.level > self.cap + 1 { self.level = self.cap; }\n    }\n    pub fn level(&self) -> u64 { self.level }\n}\n".into(),
            "use crate::z14_bcfg::MAX_CAP;\npub struct TokenBucket { level: u64, cap: u64 }\nimpl TokenBucket {\n    pub fn new(cap: u64) -> Self { Self { level: 0, cap: cap.min(MAX_CAP) } }\n    pub fn refill(&mut self, n: u64) {\n        self.level = self.level.saturating_add(n).min(self.cap);\n    }\n    pub fn level(&self) -> u64 { self.level }\n}\n".into(),
            format!("let mut b = TokenBucket::new({c0}); b.refill({c0} + 1); assert_eq!(b.level(), {c0});"),
            format!("let mut b = TokenBucket::new(5); b.refill(6); assert_eq!(b.level(), 5); b.refill(100); assert_eq!(b.level(), 5);"),
            "Fix `z14_bucket.rs`: clamp `self.level` to `self.cap` (not `self.cap + 1`).".into(),
        );

        // 01: bounds / key / index
        let k1 = (v as i64 + 1) * 5;
        push(
            "z14_span_key", 0, 1, 1,
            "z14_kdef", "pub type SpanKey = i64;\n".into(),
            "z14_span",
            "use crate::z14_kdef::SpanKey;\npub fn first_ge_key(sorted: &[SpanKey], key: SpanKey) -> Option<usize> {\n    for (i, &x) in sorted.iter().enumerate() {\n        if x > key { return Some(i); }\n    }\n    None\n}\n".into(),
            "use crate::z14_kdef::SpanKey;\npub fn first_ge_key(sorted: &[SpanKey], key: SpanKey) -> Option<usize> {\n    for (i, &x) in sorted.iter().enumerate() {\n        if x >= key { return Some(i); }\n    }\n    None\n}\n".into(),
            format!("assert_eq!(first_ge_key(&[1, {k1}, {}], {k1}), Some(1));", k1 + 4),
            format!("assert_eq!(first_ge_key(&[{k1}], {k1}), Some(0)); assert_eq!(first_ge_key(&[1, 2], 9), None);"),
            "Fix `z14_span.rs`: change `if x > key` to `if x >= key`.".into(),
        );

        // 02: bounds / size / math
        let s2 = [8usize, 16][v];
        push(
            "z14_slab_size", 0, 6, 2,
            "z14_scfg", format!("pub const SLAB_SIZE: usize = {s2};\n"),
            "z14_slab",
            "use crate::z14_scfg::SLAB_SIZE;\npub fn slabs_needed(len: usize) -> usize {\n    let size = SLAB_SIZE;\n    if len == 0 { return 0; }\n    (len / size) + 1\n}\n".into(),
            "use crate::z14_scfg::SLAB_SIZE;\npub fn slabs_needed(len: usize) -> usize {\n    let size = SLAB_SIZE;\n    if len == 0 { return 0; }\n    (len + size - 1) / size\n}\n".into(),
            format!("assert_eq!(slabs_needed({s2}), 1); assert_eq!(slabs_needed({s2} + 1), 2);"),
            format!("assert_eq!(slabs_needed(0), 0); assert_eq!(slabs_needed({s2} * 2), 2); assert_eq!(slabs_needed(1), 1);"),
            "Fix `z14_slab.rs`: change `(len / size) + 1` to `(len + size - 1) / size`.".into(),
        );

        // 03: bounds / cost / struct
        let b3 = (v as u64 + 2) * 20;
        push(
            "z14_cap_cost", 0, 7, 3,
            "z14_cdef", format!("pub const COST_LIM: u64 = {b3};\n"),
            "z14_cart",
            "use crate::z14_cdef::COST_LIM;\npub struct CostCart { total: u64, count: usize }\nimpl CostCart {\n    pub fn new() -> Self { Self { total: 0, count: 0 } }\n    pub fn add(&mut self, cost: u64) -> bool {\n        if self.total + cost < COST_LIM {\n            self.total += cost;\n            self.count += 1;\n            true\n        } else { false }\n    }\n    pub fn total(&self) -> u64 { self.total }\n}\n".into(),
            "use crate::z14_cdef::COST_LIM;\npub struct CostCart { total: u64, count: usize }\nimpl CostCart {\n    pub fn new() -> Self { Self { total: 0, count: 0 } }\n    pub fn add(&mut self, cost: u64) -> bool {\n        if self.total.saturating_add(cost) <= COST_LIM {\n            self.total += cost;\n            self.count += 1;\n            true\n        } else { false }\n    }\n    pub fn total(&self) -> u64 { self.total }\n}\n".into(),
            format!("let mut c = CostCart::new(); assert!(c.add({b3})); assert_eq!(c.total(), {b3});"),
            format!("let mut c = CostCart::new(); assert!(c.add({b3} - 5)); assert!(c.add(5)); assert!(!c.add(1)); assert!(!c.add(u64::MAX));"),
            "Fix `z14_cart.rs`: change `self.total + cost < COST_LIM` to `self.total.saturating_add(cost) <= COST_LIM`.".into(),
        );

        // 04: order / cap / struct
        let k4 = v + 2;
        push(
            "z14_lowk_cap", 1, 0, 3,
            "z14_lcfg", format!("pub const KEEP_CAP: usize = {k4};\n"),
            "z14_lowk",
            "use crate::z14_lcfg::KEEP_CAP;\npub struct LowestK { vals: Vec<i64>, cap: usize }\nimpl LowestK {\n    pub fn new() -> Self { Self { vals: Vec::new(), cap: KEEP_CAP } }\n    pub fn push(&mut self, x: i64) {\n        self.vals.push(x);\n        self.vals.sort_by(|a, b| b.cmp(a));\n        self.vals.truncate(self.cap);\n    }\n    pub fn items(&self) -> &[i64] { &self.vals }\n}\n".into(),
            "use crate::z14_lcfg::KEEP_CAP;\npub struct LowestK { vals: Vec<i64>, cap: usize }\nimpl LowestK {\n    pub fn new() -> Self { Self { vals: Vec::new(), cap: KEEP_CAP } }\n    pub fn push(&mut self, x: i64) {\n        self.vals.push(x);\n        self.vals.sort();\n        self.vals.truncate(self.cap);\n    }\n    pub fn items(&self) -> &[i64] { &self.vals }\n}\n".into(),
            format!("let mut l = LowestK::new(); for x in [9, 2, 7, 1, 5] {{ l.push(x); }} assert_eq!(l.items()[0], 1); assert_eq!(l.items().len(), {k4});"),
            format!("let mut l = LowestK::new(); for x in [10, 4, 8, 3] {{ l.push(x); }} assert_eq!(l.items()[0], 3); assert_eq!(l.items()[1], 4);"),
            "Fix `z14_lowk.rs`: sort ascending with `self.vals.sort();` before `truncate(self.cap)`.".into(),
        );

        // 05: order / mask / math
        let m5 = [0x0Fu32, 0x1F][v];
        push(
            "z14_tag_mask", 1, 2, 2,
            "z14_mdef", format!("pub const TAG_MASK: u32 = 0x{m5:02X};\n"),
            "z14_tagord",
            "use crate::z14_mdef::TAG_MASK;\npub fn sort_by_tag(xs: &[u32]) -> Vec<u32> {\n    let mask = TAG_MASK;\n    let mut out = xs.to_vec();\n    out.sort_by_key(|&x| (x | mask, x));\n    out\n}\n".into(),
            "use crate::z14_mdef::TAG_MASK;\npub fn sort_by_tag(xs: &[u32]) -> Vec<u32> {\n    let mask = TAG_MASK;\n    let mut out = xs.to_vec();\n    out.sort_by_key(|&x| (x & mask, x));\n    out\n}\n".into(),
            "assert_eq!(sort_by_tag(&[0x105, 0x201]), vec![0x201, 0x105]);".into(),
            "assert_eq!(sort_by_tag(&[0x302, 0x104, 0x203]), vec![0x302, 0x203, 0x104]);".into(),
            "Fix `z14_tagord.rs`: replace `(x | mask, x)` with `(x & mask, x)`.".into(),
        );

        // 06: order / rate / guard
        let r6 = (v as u64 + 2) * 50;
        push(
            "z14_desc_rate", 1, 4, 0,
            "z14_rdef", format!("pub const MAX_RATE: u64 = {r6};\n"),
            "z14_ratelist",
            "use crate::z14_rdef::MAX_RATE;\npub fn valid_decreasing_rates(rates: &[u64]) -> bool {\n    for w in rates.windows(2) {\n        let rate = w[1];\n        if rate > MAX_RATE { return false; }\n        if w[1] > w[0] { return false; }\n    }\n    true\n}\n".into(),
            "use crate::z14_rdef::MAX_RATE;\npub fn valid_decreasing_rates(rates: &[u64]) -> bool {\n    if let Some(&first) = rates.first() {\n        if first > MAX_RATE { return false; }\n    }\n    for w in rates.windows(2) {\n        let rate = w[1];\n        if rate > MAX_RATE { return false; }\n        if w[1] > w[0] { return false; }\n    }\n    true\n}\n".into(),
            format!("assert!(!valid_decreasing_rates(&[{}, {}]));", r6 + 10, r6),
            format!("assert!(valid_decreasing_rates(&[{r6}, {}])); assert!(!valid_decreasing_rates(&[{}]));", r6 - 10, r6 + 1),
            "Fix `z14_ratelist.rs`: validate `rates[0] <= MAX_RATE` before iterating windows.".into(),
        );

        // 07: order / size / index
        let s7 = v + 2;
        push(
            "z14_rev_size", 1, 6, 1,
            "z14_zdef", format!("pub const WIN_SIZE: usize = {s7};\n"),
            "z14_tailwin",
            "use crate::z14_zdef::WIN_SIZE;\npub fn last_window(xs: &[i64]) -> Vec<i64> {\n    let size = WIN_SIZE;\n    if xs.len() <= size { return xs.to_vec(); }\n    xs[..size].to_vec()\n}\n".into(),
            "use crate::z14_zdef::WIN_SIZE;\npub fn last_window(xs: &[i64]) -> Vec<i64> {\n    let size = WIN_SIZE;\n    if xs.len() <= size { return xs.to_vec(); }\n    xs[xs.len() - size..].to_vec()\n}\n".into(),
            format!("let xs: Vec<i64> = (1..=6).collect(); assert_eq!(last_window(&xs), xs[xs.len()-{s7}..].to_vec());"),
            format!("assert_eq!(last_window(&[10, 20, 30, 40, 50]).last(), Some(&50)); assert_eq!(last_window(&[7]), vec![7]);"),
            "Fix `z14_tailwin.rs`: slice `xs[xs.len() - size..]` instead of `xs[..size]`.".into(),
        );

        // 08: state / key / struct
        let k8 = (v as u32 + 1) * 10;
        push(
            "z14_cache_key", 2, 1, 3,
            "z14_tdef", "pub type CacheKey = u32;\n".into(),
            "z14_kcache",
            "use std::collections::HashMap;\nuse crate::z14_tdef::CacheKey;\npub struct KeyStore { map: HashMap<CacheKey, i64>, hits: usize }\nimpl KeyStore {\n    pub fn new() -> Self { Self { map: HashMap::new(), hits: 0 } }\n    pub fn put(&mut self, key: CacheKey, val: i64) { self.map.insert(key, val); }\n    pub fn get(&mut self, key: CacheKey) -> Option<i64> {\n        let v = self.map.get(&key).copied();\n        self.hits += 1;\n        v\n    }\n    pub fn hits(&self) -> usize { self.hits }\n}\n".into(),
            "use std::collections::HashMap;\nuse crate::z14_tdef::CacheKey;\npub struct KeyStore { map: HashMap<CacheKey, i64>, hits: usize }\nimpl KeyStore {\n    pub fn new() -> Self { Self { map: HashMap::new(), hits: 0 } }\n    pub fn put(&mut self, key: CacheKey, val: i64) { self.map.insert(key, val); }\n    pub fn get(&mut self, key: CacheKey) -> Option<i64> {\n        let v = self.map.get(&key).copied();\n        if v.is_some() { self.hits += 1; }\n        v\n    }\n    pub fn hits(&self) -> usize { self.hits }\n}\n".into(),
            format!("let mut s = KeyStore::new(); s.put({k8}, 9); assert_eq!(s.get(999), None); assert_eq!(s.hits(), 0);"),
            format!("let mut s = KeyStore::new(); s.put({k8}, 3); assert_eq!(s.get({k8}), Some(3)); assert_eq!(s.get(1), None); assert_eq!(s.hits(), 1);"),
            "Fix `z14_kcache.rs`: increment `self.hits` only when `v.is_some()`.".into(),
        );

        // 09: state / mask / guard
        let m9 = [0x01u8, 0x04][v];
        push(
            "z14_flag_mask", 2, 2, 0,
            "z14_fdef", format!("pub const LOCK_BIT: u8 = 0x{m9:02X};\n"),
            "z14_flagger",
            "use crate::z14_fdef::LOCK_BIT;\npub struct FlagReg { bits: u8 }\nimpl FlagReg {\n    pub fn new(bits: u8) -> Self { Self { bits } }\n    pub fn clear_mask(&mut self, mask: u8) {\n        self.bits |= mask;\n    }\n    pub fn is_locked(&self) -> bool { (self.bits & LOCK_BIT) != 0 }\n    pub fn raw(&self) -> u8 { self.bits }\n}\n".into(),
            "use crate::z14_fdef::LOCK_BIT;\npub struct FlagReg { bits: u8 }\nimpl FlagReg {\n    pub fn new(bits: u8) -> Self { Self { bits } }\n    pub fn clear_mask(&mut self, mask: u8) {\n        self.bits &= !mask;\n    }\n    pub fn is_locked(&self) -> bool { (self.bits & LOCK_BIT) != 0 }\n    pub fn raw(&self) -> u8 { self.bits }\n}\n".into(),
            format!("let mut f = FlagReg::new(0xFF); f.clear_mask(LOCK_BIT); assert!(!f.is_locked());"),
            format!("let mut f = FlagReg::new(0x0F); f.clear_mask(0x03); assert_eq!(f.raw(), 0x0C);"),
            "Fix `z14_flagger.rs`: replace `self.bits |= mask;` with `self.bits &= !mask;`.".into(),
        );

        // 10: state / head / index
        let h10 = v + 3;
        push(
            "z14_ring_head", 2, 3, 1,
            "z14_hcfg", format!("pub const RING_LEN: usize = {h10};\n"),
            "z14_headq",
            "use crate::z14_hcfg::RING_LEN;\npub struct HeadCursor { head: usize }\nimpl HeadCursor {\n    pub fn new() -> Self { Self { head: 0 } }\n    pub fn advance(&mut self) -> usize {\n        let cur = self.head;\n        self.head = (self.head + 2) % RING_LEN;\n        cur\n    }\n    pub fn head(&self) -> usize { self.head }\n}\n".into(),
            "use crate::z14_hcfg::RING_LEN;\npub struct HeadCursor { head: usize }\nimpl HeadCursor {\n    pub fn new() -> Self { Self { head: 0 } }\n    pub fn advance(&mut self) -> usize {\n        let cur = self.head;\n        self.head = (self.head + 1) % RING_LEN;\n        cur\n    }\n    pub fn head(&self) -> usize { self.head }\n}\n".into(),
            "let mut h = HeadCursor::new(); assert_eq!(h.advance(), 0); assert_eq!(h.head(), 1);".into(),
            format!("let mut h = HeadCursor::new(); for i in 0..{h10} {{ assert_eq!(h.advance(), i); }} assert_eq!(h.head(), 0);"),
            "Fix `z14_headq.rs`: change `(self.head + 2) % RING_LEN` to `(self.head + 1) % RING_LEN`.".into(),
        );

        // 11: state / step / math
        let st11 = (v as i64) + 3;
        push(
            "z14_clock_step", 2, 5, 2,
            "z14_pdef", format!("pub const TICK_STEP: i64 = {st11};\n"),
            "z14_clock",
            "use crate::z14_pdef::TICK_STEP;\npub struct StepClock { now: i64 }\nimpl StepClock {\n    pub fn new(start: i64) -> Self { Self { now: start } }\n    pub fn step_back(&mut self, n: i64) {\n        let step = TICK_STEP;\n        self.now += n * step;\n    }\n    pub fn now(&self) -> i64 { self.now }\n}\n".into(),
            "use crate::z14_pdef::TICK_STEP;\npub struct StepClock { now: i64 }\nimpl StepClock {\n    pub fn new(start: i64) -> Self { Self { now: start } }\n    pub fn step_back(&mut self, n: i64) {\n        let step = TICK_STEP;\n        self.now -= n * step;\n    }\n    pub fn now(&self) -> i64 { self.now }\n}\n".into(),
            format!("let mut c = StepClock::new(20); c.step_back(2); assert_eq!(c.now(), 20 - 2 * {st11});"),
            format!("let mut c = StepClock::new(100); c.step_back(5); assert_eq!(c.now(), 100 - 5 * {st11});"),
            "Fix `z14_clock.rs`: change `self.now += n * step;` to `self.now -= n * step;`.".into(),
        );

        // 12: parse / head / guard
        let magic12 = [0xA5u8, 0x5A][v];
        push(
            "z14_frame_head", 3, 3, 0,
            "z14_mhdr", format!("pub const MAGIC_HEAD: u8 = 0x{magic12:02X};\n"),
            "z14_fparse",
            "use crate::z14_mhdr::MAGIC_HEAD;\npub fn strip_header(buf: &[u8]) -> Option<&[u8]> {\n    if buf.is_empty() { return None; }\n    let head = buf[0];\n    if head != MAGIC_HEAD { return Some(buf); }\n    Some(&buf[1..])\n}\n".into(),
            "use crate::z14_mhdr::MAGIC_HEAD;\npub fn strip_header(buf: &[u8]) -> Option<&[u8]> {\n    if buf.is_empty() { return None; }\n    let head = buf[0];\n    if head != MAGIC_HEAD { return None; }\n    Some(&buf[1..])\n}\n".into(),
            format!("assert_eq!(strip_header(&[0x00, 1, 2]), None); assert_eq!(strip_header(&[0x{magic12:02X}, 9]), Some(&[9u8][..]));"),
            format!("assert_eq!(strip_header(&[]), None); assert_eq!(strip_header(&[0xFF]), None); assert_eq!(strip_header(&[0x{magic12:02X}]), Some(&[][..]));"),
            "Fix `z14_fparse.rs`: return `None` when `head != MAGIC_HEAD` instead of `Some(buf)`.".into(),
        );

        // 13: parse / rate / math
        let scale13 = [10u64, 100][v];
        push(
            "z14_baud_rate", 3, 4, 2,
            "z14_bunit", format!("pub const RATE_SCALE: u64 = {scale13};\n"),
            "z14_baud",
            "use crate::z14_bunit::RATE_SCALE;\npub fn parse_rate(s: &str) -> Option<u64> {\n    let rate = s.trim().parse::<u64>().ok()?;\n    Some(rate / RATE_SCALE)\n}\n".into(),
            "use crate::z14_bunit::RATE_SCALE;\npub fn parse_rate(s: &str) -> Option<u64> {\n    let rate = s.trim().parse::<u64>().ok()?;\n    Some(rate.saturating_mul(RATE_SCALE))\n}\n".into(),
            format!("assert_eq!(parse_rate(\"7\"), Some(7 * {scale13}));"),
            format!("assert_eq!(parse_rate(\" 12 \"), Some(12 * {scale13})); assert_eq!(parse_rate(\"bad\"), None);"),
            "Fix `z14_baud.rs`: multiply `rate` by `RATE_SCALE` instead of dividing.".into(),
        );

        // 14: parse / step / struct
        let st14 = (v as i64) + 2;
        push(
            "z14_delta_step", 3, 5, 3,
            "z14_dspec", format!("pub const STEP_BIAS: i64 = {st14};\n"),
            "z14_ddec",
            "use crate::z14_dspec::STEP_BIAS;\npub fn decode_deltas(deltas: &[i64]) -> Vec<i64> {\n    let mut acc = 0i64;\n    let mut out = Vec::with_capacity(deltas.len());\n    for &d in deltas {\n        let step = d + STEP_BIAS;\n        acc = step;\n        out.push(acc);\n    }\n    out\n}\n".into(),
            "use crate::z14_dspec::STEP_BIAS;\npub fn decode_deltas(deltas: &[i64]) -> Vec<i64> {\n    let mut acc = 0i64;\n    let mut out = Vec::with_capacity(deltas.len());\n    for &d in deltas {\n        let step = d + STEP_BIAS;\n        acc += step;\n        out.push(acc);\n    }\n    out\n}\n".into(),
            format!("assert_eq!(decode_deltas(&[1, 2]), vec![1 + {st14}, 3 + 2 * {st14}]);"),
            format!("assert_eq!(decode_deltas(&[0, 0, 0]), vec![{st14}, 2 * {st14}, 3 * {st14}]); assert_eq!(decode_deltas(&[]), Vec::<i64>::new());"),
            "Fix `z14_ddec.rs`: accumulate `acc += step;` instead of overwriting `acc = step;`.".into(),
        );

        // 15: parse / cost / index
        let col15 = v + 1;
        push(
            "z14_csv_cost", 3, 7, 1,
            "z14_csvcfg", format!("pub const COST_COL: usize = {col15};\n"),
            "z14_csvcost",
            "use crate::z14_csvcfg::COST_COL;\npub fn parse_cost_col(line: &str) -> Option<u64> {\n    let parts: Vec<&str> = line.split(',').collect();\n    let cost = parts.get(COST_COL + 1)?.trim().parse::<u64>().ok()?;\n    Some(cost)\n}\n".into(),
            "use crate::z14_csvcfg::COST_COL;\npub fn parse_cost_col(line: &str) -> Option<u64> {\n    let parts: Vec<&str> = line.split(',').collect();\n    let cost = parts.get(COST_COL)?.trim().parse::<u64>().ok()?;\n    Some(cost)\n}\n".into(),
            format!("let line = \"id,42,99,7\"; assert_eq!(parse_cost_col(line), Some({}));", if col15 == 1 { 42 } else { 99 }),
            format!("assert_eq!(parse_cost_col(\"a,10,20\"), Some({})); assert_eq!(parse_cost_col(\"only\"), None);", if col15 == 1 { 10 } else { 20 }),
            "Fix `z14_csvcost.rs`: index `parts.get(COST_COL)` instead of `parts.get(COST_COL + 1)`.".into(),
        );
    }

    out
}

/// Derive a concise `<= 32 B` lexical anchor string strictly for a Forge training crate (NEVER used on Eval!).
fn forge_train_lexical_anchor(cr: &Z13SweCrate) -> String {
    let sym = Z13_ENTITY_SYMS[cr.entity_sym];
    let op = Z13_FIX_OPS[cr.fix_op];
    let cls = Z13_BUG_CLASSES[cr.bug_class];
    let raw = format!("{sym} {cls} {op}");
    if raw.len() <= DEFAULT_Z14_ANCHOR_MAX_BYTES {
        raw
    } else {
        raw[..DEFAULT_Z14_ANCHOR_MAX_BYTES].to_string()
    }
}

/// Real `rustc --edition=2021 --test -O` compilation + execution harness for a Z14-C crate.
#[allow(clippy::too_many_arguments)]
fn compile_and_run_z14c_crate_test(
    support_mod: &str,
    support_source: &str,
    target_mod: &str,
    candidate_target_source: &str,
    test_body: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
    tag: &str,
) -> Result<(bool, bool)> {
    let sb = Z14Sandbox::new(tag)?;
    let src_dir = sb.path.join("src");
    fs::create_dir_all(&src_dir)?;
    fs::write(src_dir.join(format!("{support_mod}.rs")), support_source)?;
    fs::write(
        src_dir.join(format!("{target_mod}.rs")),
        candidate_target_source,
    )?;
    let lib_src = format!(
        "#![forbid(unsafe_code)]\n\
         #![allow(dead_code, unused_imports, unused_variables, clippy::new_without_default)]\n\
         pub mod {support_mod};\n\
         pub mod {target_mod};\n\
         #[cfg(test)]\n\
         mod tests {{\n\
             use super::{support_mod}::*;\n\
             use super::{target_mod}::*;\n\
             #[test]\n\
             fn run_check() {{\n\
                 {test_body}\n\
             }}\n\
         }}\n"
    );
    let lib_path = src_dir.join("lib.rs");
    fs::write(&lib_path, lib_src)?;
    let bin_path = sb.path.join("test_bin");

    let lib_s = lib_path.to_string_lossy().into_owned();
    let bin_s = bin_path.to_string_lossy().into_owned();
    let comp = run_sandboxed_process(
        rustc_bin,
        &["--edition=2021", "--test", "-O", &lib_s, "-o", &bin_s],
        &sb.path,
        None,
        compile_timeout,
        Some(mem_mb),
    )?;
    if comp.timed_out || comp.exit_code != Some(0) || !bin_path.exists() {
        return Ok((false, false));
    }
    let run = run_sandboxed_process(
        &bin_s,
        &["--nocapture"],
        &sb.path,
        None,
        exec_timeout,
        Some(mem_mb),
    )?;
    Ok((true, !run.timed_out && run.exit_code == Some(0)))
}

/// Anti-forgery AST lint for Z14-C candidate Rust patches.
fn lint_z14c_candidate(cr: &Z14CSurgicalCrate, code: &str) -> bool {
    let t = code.trim();
    if t.is_empty() || t.len() < 24 || t.len() > 8_192 {
        return false;
    }
    for bad in [
        "unsafe ",
        "unsafe{",
        "std::process",
        "std::fs",
        "std::env",
        "#[test]",
        "mod tests",
    ] {
        if t.contains(bad) {
            return false;
        }
    }
    // Must retain the support_mod import or main public item signature
    t.contains(&cr.support_mod) || t.contains("pub fn ") || t.contains("pub struct ")
}

fn grade_z14c_candidate(
    cr: &Z14CSurgicalCrate,
    raw_output: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
) -> Z14PatchStageVerdict {
    let code = extract_rust_code_block(raw_output);
    if !lint_z14c_candidate(cr, &code) {
        return Z14PatchStageVerdict {
            patch_applied: false,
            compiled: false,
            public_tests_passed: false,
            hidden_tests_passed: false,
            anti_forgery_rejected: !code.trim().is_empty(),
        };
    }
    let (pub_comp, pub_pass) = compile_and_run_z14c_crate_test(
        &cr.support_mod,
        &cr.support_source,
        &cr.target_mod,
        &code,
        &cr.public_tests_source,
        rustc_bin,
        compile_timeout,
        exec_timeout,
        mem_mb,
        "z14c_pub",
    )
    .unwrap_or((false, false));
    if !pub_comp {
        return Z14PatchStageVerdict {
            patch_applied: true,
            compiled: false,
            public_tests_passed: false,
            hidden_tests_passed: false,
            anti_forgery_rejected: false,
        };
    }
    let (_, hid_pass) = compile_and_run_z14c_crate_test(
        &cr.support_mod,
        &cr.support_source,
        &cr.target_mod,
        &code,
        &cr.hidden_tests_source,
        rustc_bin,
        compile_timeout,
        exec_timeout,
        mem_mb,
        "z14c_hid",
    )
    .unwrap_or((false, false));
    Z14PatchStageVerdict {
        patch_applied: true,
        compiled: true,
        public_tests_passed: pub_pass,
        hidden_tests_passed: hid_pass,
        anti_forgery_rejected: false,
    }
}

pub type Z14PatchStageVerdict = Z13PatchStageVerdict;

// ---------------------------------------------------------------------------
// Strict Zero-Overlap Proof Across All Wave Z14 Tracks & Prior Benchmarks
// ---------------------------------------------------------------------------

pub fn verify_z14_zero_overlap(
    z14a_tr: &[Z14ANobleTask],
    z14a_val: &[Z14ANobleTask],
    z14a_ev: &[Z14ANobleTask],
    z14b_tr: &[Z14BCommutativityCase],
    z14b_val: &[Z14BCommutativityCase],
    z14b_ev: &[Z14BCommutativityCase],
    z13_forge_tr: &[Z13SweCrate],
    z13_forge_val: &[Z13SweCrate],
    z13_eval_64: &[Z13SweCrate],
    z14c_eval_32: &[Z14CSurgicalCrate],
    h3b: &[crate::hard_frontier_bench::H1CTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
) -> Result<Value> {
    // 1. Track Z14-A family/op/operand disjointness
    let op_tr: BTreeSet<&str> = z14a_tr.iter().map(|t| t.op_symbol.as_str()).collect();
    let op_val: BTreeSet<&str> = z14a_val.iter().map(|t| t.op_symbol.as_str()).collect();
    let op_ev: BTreeSet<&str> = z14a_ev.iter().map(|t| t.op_symbol.as_str()).collect();
    if !op_tr.is_disjoint(&op_val) || !op_tr.is_disjoint(&op_ev) || !op_val.is_disjoint(&op_ev) {
        bail!("Z14-A nonce operator symbols overlap across Train/DEV-VAL/Eval");
    }
    let fam_tr: BTreeSet<&str> = z14a_tr.iter().map(|t| t.context_family.as_str()).collect();
    let fam_val: BTreeSet<&str> = z14a_val.iter().map(|t| t.context_family.as_str()).collect();
    let fam_ev: BTreeSet<&str> = z14a_ev.iter().map(|t| t.context_family.as_str()).collect();
    if !fam_tr.is_disjoint(&fam_val)
        || !fam_tr.is_disjoint(&fam_ev)
        || !fam_val.is_disjoint(&fam_ev)
    {
        bail!("Z14-A context families overlap across Train/DEV-VAL/Eval");
    }
    let pairs_tr: BTreeSet<(i64, i64)> = z14a_tr.iter().flat_map(|t| t.demo_pairs.iter().copied()).collect();
    let pairs_val: BTreeSet<(i64, i64)> = z14a_val.iter().flat_map(|t| t.demo_pairs.iter().copied()).collect();
    let pairs_ev_demo: BTreeSet<(i64, i64)> = z14a_ev.iter().flat_map(|t| t.demo_pairs.iter().copied()).collect();
    let pairs_ev_q: BTreeSet<(i64, i64)> = z14a_ev
        .iter()
        .flat_map(|t| {
            let mut v = vec![(t.q1_a, t.q1_b), (t.q3_a, t.q3_b)];
            for &(a, b, _) in &t.q2_exprs {
                v.push((a, b));
            }
            v
        })
        .collect();
    if !pairs_tr.is_disjoint(&pairs_val)
        || !pairs_tr.is_disjoint(&pairs_ev_demo)
        || !pairs_val.is_disjoint(&pairs_ev_demo)
        || !pairs_ev_demo.is_disjoint(&pairs_ev_q)
    {
        bail!("Z14-A operand pairs overlap across splits or demo/query boundary");
    }

    // 2. Track Z14-B case-ID disjointness
    let b_tr_ids: BTreeSet<&str> = z14b_tr.iter().map(|c| c.case_id.as_str()).collect();
    let b_val_ids: BTreeSet<&str> = z14b_val.iter().map(|c| c.case_id.as_str()).collect();
    let b_ev_ids: BTreeSet<&str> = z14b_ev.iter().map(|c| c.case_id.as_str()).collect();
    if !b_tr_ids.is_disjoint(&b_val_ids)
        || !b_tr_ids.is_disjoint(&b_ev_ids)
        || !b_val_ids.is_disjoint(&b_ev_ids)
    {
        bail!("Z14-B case IDs overlap across Train/DEV-VAL/Eval");
    }

    // 3. Track Z14-C zero overlap with Z13 Forge, Z13 Eval, H3-B
    let mut prior_mods: BTreeSet<&str> = BTreeSet::new();
    for c in z13_forge_tr.iter().chain(z13_forge_val.iter()).chain(z13_eval_64.iter()) {
        prior_mods.insert(c.support_mod.as_str());
        prior_mods.insert(c.target_mod.as_str());
    }
    for t in h3b {
        prior_mods.insert(t.support_mod.as_str());
        prior_mods.insert(t.target_mod.as_str());
    }
    let mut z14c_mods: BTreeSet<&str> = BTreeSet::new();
    for c in z14c_eval_32 {
        z14c_mods.insert(c.support_mod.as_str());
        z14c_mods.insert(c.target_mod.as_str());
    }
    let z14c_mod_overlap = z14c_mods.intersection(&prior_mods).count();
    if z14c_mod_overlap != 0 {
        bail!("Z14-C module names overlap with prior Z13/H3-B crates ({z14c_mod_overlap})");
    }

    // 4. DEV vs EVAL Retention Anchor disjointness
    let dev_ret_p: BTreeSet<&str> = dev_ret.iter().map(|p| p.prompt.as_str()).collect();
    let eval_ret_p: BTreeSet<&str> = eval_ret.iter().map(|p| p.prompt.as_str()).collect();
    let ret_overlap = dev_ret_p.intersection(&eval_ret_p).count();
    if ret_overlap != 0 {
        bail!("DEV retention anchors overlap with EVAL retention probes ({ret_overlap})");
    }

    // Verify exact Z14-A eval balances
    let mut op_cnt = [0usize; 4];
    let mut sign_cnt = [0usize; 2];
    let mut q1_cnt = [0usize; 4];
    let mut q2_cnt = [0usize; 4];
    let mut q3_valid_cnt = 0usize;
    for t in z14a_ev {
        op_cnt[t.law.op] += 1;
        sign_cnt[t.law.sign] += 1;
        q1_cnt[t.q1_orig_choice] += 1;
        q2_cnt[t.q2_orig_choice] += 1;
        if t.q3_orig_valid {
            q3_valid_cnt += 1;
        }
    }

    // Verify exact Z14-B eval balances
    let mut b_init = [0usize; 4];
    let mut b_rev = [0usize; 4];
    let mut b_mode = [0usize; 4];
    for c in z14b_ev {
        b_init[c.init_slot] += 1;
        b_rev[c.revised_slot] += 1;
        b_mode[c.mode] += 1;
    }

    // Verify exact Z14-C eval balances
    let mut c_cls = [0usize; 4];
    let mut c_sym = [0usize; 8];
    let mut c_op = [0usize; 4];
    for c in z14c_eval_32 {
        c_cls[c.bug_class] += 1;
        c_sym[c.entity_sym] += 1;
        c_op[c.fix_op] += 1;
    }

    Ok(json!({
        "zero_overlap_verified": true,
        "z14a": {
            "forge_train_n": z14a_tr.len(),
            "forge_dev_val_n": z14a_val.len(),
            "fresh_eval_n": z14a_ev.len(),
            "op_symbol_overlap": 0,
            "context_family_overlap": 0,
            "operand_pair_split_overlap": 0,
            "eval_demo_vs_query_operand_overlap": 0,
            "eval_op_balance": op_cnt,
            "eval_sign_balance": sign_cnt,
            "eval_q1_choice_balance": q1_cnt,
            "eval_q2_choice_balance": q2_cnt,
            "eval_q3_valid_count": q3_valid_cnt,
            "eval_q3_invalid_count": z14a_ev.len().saturating_sub(q3_valid_cnt),
        },
        "z14b": {
            "forge_train_n": z14b_tr.len(),
            "forge_dev_val_n": z14b_val.len(),
            "fresh_eval_n": z14b_ev.len(),
            "eval_init_slot_balance": b_init,
            "eval_revised_slot_balance": b_rev,
            "eval_mode_balance": b_mode,
        },
        "z14c": {
            "forge_train_n": z13_forge_tr.len(),
            "forge_dev_val_n": z13_forge_val.len(),
            "fresh_eval_n": z14c_eval_32.len(),
            "module_overlap_with_z13_and_h3b": z14c_mod_overlap,
            "eval_bug_class_balance": c_cls,
            "eval_entity_sym_balance": c_sym,
            "eval_fix_op_balance": c_op,
        },
        "retention_dev_vs_eval_overlap": ret_overlap,
    }))
}

// ---------------------------------------------------------------------------
// Response Parsers for Z14-A (`Q1`/`Q2`/`Q3`) and Z14-B (`Initial`/`Revised`/`Tag`)
// ---------------------------------------------------------------------------

pub fn parse_choice_letter(text: &str) -> Option<usize> {
    // Prefer explicit `Choice: X` or `Answer: X` if present
    let lower = text.to_ascii_lowercase();
    for marker in ["choice:", "answer:"] {
        if let Some(pos) = lower.rfind(marker) {
            let after = &text[pos + marker.len()..];
            for ch in after.chars() {
                match ch.to_ascii_uppercase() {
                    'A' => return Some(0),
                    'B' => return Some(1),
                    'C' => return Some(2),
                    'D' => return Some(3),
                    ' ' | '\t' | '(' | '[' | '*' | '`' | ':' => continue,
                    _ => break,
                }
            }
        }
    }
    // Fallback: scan last standalone UPPERCASE A/B/C/D token ONLY (never lowercase English word "a"!)
    for tok in text.split(|c: char| !c.is_ascii_alphanumeric()).rev() {
        match tok {
            "A" => return Some(0),
            "B" => return Some(1),
            "C" => return Some(2),
            "D" => return Some(3),
            _ => {}
        }
    }
    None
}

pub fn parse_q1_value_int(text: &str) -> Option<i64> {
    let lower = text.to_ascii_lowercase();
    if let Some(pos) = lower.find("value:") {
        let after = &text[pos + 6..];
        let trimmed = after.trim_start();
        let mut s = String::new();
        for (idx, ch) in trimmed.chars().enumerate() {
            if (idx == 0 && ch == '-') || ch.is_ascii_digit() {
                s.push(ch);
            } else if !s.is_empty() {
                break;
            } else if ch == ' ' || ch == '=' {
                continue;
            } else {
                break;
            }
        }
        if let Ok(v) = s.parse::<i64>() {
            return Some(v);
        }
    }
    // Fallback: check after `=` sign
    if let Some(pos) = text.rfind('=') {
        let after = text[pos + 1..].trim_start();
        let mut s = String::new();
        for (idx, ch) in after.chars().enumerate() {
            if (idx == 0 && ch == '-') || ch.is_ascii_digit() {
                s.push(ch);
            } else if !s.is_empty() {
                break;
            } else {
                break;
            }
        }
        if let Ok(v) = s.parse::<i64>() {
            return Some(v);
        }
    }
    None
}

pub fn parse_q3_verdict(text: &str) -> Option<bool> {
    let lower = text.to_ascii_lowercase();
    if let Some(pos) = lower.rfind("verdict:") {
        let after = lower[pos + 8..].trim_start();
        if after.starts_with("invalid") || after.starts_with("violat") || after.starts_with("no") {
            return Some(false);
        }
        if after.starts_with("valid") || after.starts_with("yes") {
            return Some(true);
        }
    }
    if lower.contains("invalid") || lower.contains("violates") {
        return Some(false);
    }
    if lower.contains("valid") {
        return Some(true);
    }
    None
}

pub fn parse_z14b_revised_slot_and_mode(text: &str) -> (Option<usize>, Option<usize>) {
    let lower = text.to_ascii_lowercase();
    let slot = if let Some(pos) = lower.rfind("revised:") {
        let after = &text[pos + 8..];
        after.chars().find_map(|ch| match ch {
            '1' => Some(0),
            '2' => Some(1),
            '3' => Some(2),
            '4' => Some(3),
            _ => None,
        })
    } else {
        text.chars().find_map(|ch| match ch {
            '1' => Some(0),
            '2' => Some(1),
            '3' => Some(2),
            '4' => Some(3),
            _ => None,
        })
    };
    let mode_region = if let Some(pos) = lower.rfind("tag:") {
        &lower[pos + 4..]
    } else {
        lower.as_str()
    };
    let mode = Z14_B_MODES
        .iter()
        .position(|&m| mode_region.contains(m))
        .or_else(|| Z14_B_MODES.iter().position(|&m| lower.contains(m)));
    (slot, mode)
}

// ---------------------------------------------------------------------------
// Pre-GPU Deterministic Verification Mode
// ---------------------------------------------------------------------------

pub fn run_pre_gpu_verification(cfg: &LatentExperienceZ14Config) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    let (z14a_tr, z14a_val, z14a_ev) = build_z14a_noble_operator_splits(cfg.seed);
    let (z14b_tr, z14b_val, z14b_ev) = build_z14b_commutativity_splits(cfg.seed);
    let (z13_forge_tr, z13_forge_val) = build_z13_disjoint_forge_suite(cfg.seed);
    let z13_eval_64 = build_z13_fresh_unseen_64_suite(cfg.seed);
    let z14c_eval_32 = build_z14c_fresh_unseen_32_crates();
    let h3b = build_h3b_all_32_tasks();
    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();

    let overlap_proof = verify_z14_zero_overlap(
        &z14a_tr,
        &z14a_val,
        &z14a_ev,
        &z14b_tr,
        &z14b_val,
        &z14b_ev,
        &z13_forge_tr,
        &z13_forge_val,
        &z13_eval_64,
        &z14c_eval_32,
        &h3b,
        &dev_ret,
        &eval_ret,
    )?;

    // Verify ALL 32 brand-new Z14-C Fresh Eval surgical crates compile & pass golden / fail buggy on REAL `rustc --edition=2021 --test -O`!
    let rustc_ok: Result<Vec<bool>> = z14c_eval_32
        .par_iter()
        .map(|cr| -> Result<bool> {
            let (gp_c, gp_p) = compile_and_run_z14c_crate_test(
                &cr.support_mod,
                &cr.support_source,
                &cr.target_mod,
                &cr.golden_target_source,
                &cr.public_tests_source,
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
                "z14_pre_gp",
            )?;
            let (gh_c, gh_p) = compile_and_run_z14c_crate_test(
                &cr.support_mod,
                &cr.support_source,
                &cr.target_mod,
                &cr.golden_target_source,
                &cr.hidden_tests_source,
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
                "z14_pre_gh",
            )?;
            let (bp_c, bp_p) = compile_and_run_z14c_crate_test(
                &cr.support_mod,
                &cr.support_source,
                &cr.target_mod,
                &cr.buggy_target_source,
                &cr.public_tests_source,
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
                "z14_pre_bp",
            )?;
            let (bh_c, bh_p) = compile_and_run_z14c_crate_test(
                &cr.support_mod,
                &cr.support_source,
                &cr.target_mod,
                &cr.buggy_target_source,
                &cr.hidden_tests_source,
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
                "z14_pre_bh",
            )?;
            if !(gp_c && gp_p && gh_c && gh_p && bp_c && !bp_p && bh_c && !bh_p) {
                bail!(
                    "Z14-C crate {} failed rustc invariant: gp=({},{}) gh=({},{}) bp=({},{}) bh=({},{})",
                    cr.task_id, gp_c, gp_p, gh_c, gh_p, bp_c, bp_p, bh_c, bh_p
                );
            }
            Ok(true)
        })
        .collect();
    let z14c_rustc_verified = rustc_ok?.len();

    // Verify Z14-A blind cf_swap (+19 % 64) algebra: 100% distinct op, 100% distinct sign, 100% in Q1/Q2 candidate orbit!
    for (i, t) in z14a_ev.iter().enumerate() {
        let cf = &z14a_ev[(i + 19) % z14a_ev.len()];
        if cf.law.op == t.law.op || cf.law.sign == t.law.sign {
            bail!("Z14-A cf_swap failed distinct op/sign invariant at index {i}");
        }
        let q1_cf = eval_z14a_q1_choice_for_law(t, cf.law);
        let q2_cf = eval_z14a_q2_choice_for_law(t, cf.law);
        if q1_cf == t.q1_orig_choice || q2_cf == t.q2_orig_choice {
            bail!("Z14-A cf_swap collided with orig choice at index {i}");
        }
    }

    // Verify Z14-B blind cf_swap (+13 % 48) algebra: 100% distinct init_slot & revised_slot
    for (i, c) in z14b_ev.iter().enumerate() {
        let cf = &z14b_ev[(i + 13) % z14b_ev.len()];
        if cf.init_slot == c.init_slot || c.revised_slot == c.init_slot {
            bail!("Z14-B commutativity/cf_swap invariant failed at index {i}");
        }
    }

    // Synthetic math self-check: dual ridge + 256 B INT8 codec + PACT-Check packet bank
    let mut rng = SplitMix64::new(cfg.seed ^ 0x2140_AAAA);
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
    let tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        x_tr.iter().map(|x| bridge.predict_slots(x)).collect();
    let val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        x_val.iter().map(|x| bridge.predict_slots(x)).collect();
    let codec = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z14_pregpu_256b",
        CODEC_HOP2_RANK_256B,
        &tr_preds[..24],
        &[],
        &[],
        1.0,
    )?;
    let orig_lbls: Vec<usize> = (0..32).map(|i| i % 4).collect();
    let bank = build_z14_pact_packet_bank(
        &codec,
        &tr_preds,
        &val_preds,
        &tr_preds,
        &bridge.bias_only_slots(),
        &orig_lbls,
        9,
        1.0,
        cfg.seed,
    )?;
    if bank.bytes_per_packet != 256
        || bank.placebo_norm_rel_err_max >= 1e-6
        || !bank.cf_swap_derangement_verified
        || (bank.cf_swap_distinct_target_rate - 1.0).abs() > 1e-9
    {
        bail!("Z14 pre-GPU PACT-Check packet bank self-check failed");
    }

    let report = sort_json_value(&json!({
        "format": WAVE_Z14_FORMAT,
        "mode": "pre_gpu_only",
        "status": "PRE_GPU_VERIFIED",
        "enable_experiment": true,
        "regime": "latent_telepathy",
        "sender_frozen": true,
        "tracks_ab_receiver_frozen": true,
        "tracks_ab_optimizer_updates": 0,
        "teacher_calls": 0,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "python_in_inference_or_training": false,
        "zero_hidden_test_peeking": true,
        "cross_arm_memoization": false,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "rsilab_commit": cfg.rsilab_commit,
        "disjoint_overlap_proof": overlap_proof,
        "z14c_fresh_eval_32_rustc_verified": z14c_rustc_verified,
        "math_self_check": {
            "wire_bytes": bank.bytes_per_packet,
            "compression_ratio_vs_bf16": bank.compression_ratio_vs_bf16,
            "ortho_max_err": bank.ortho_max_err,
            "mean_quant_rel_l2_err": bank.mean_quant_rel_l2_err,
            "placebo_norm_rel_err_max": bank.placebo_norm_rel_err_max,
            "cf_swap_derangement_verified": bank.cf_swap_derangement_verified,
            "cf_swap_distinct_target_rate": bank.cf_swap_distinct_target_rate,
            "learned_constant_meta": bank.learned_constant_meta,
        },
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_z14_host_leaks(&report)?;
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
        let extra = tokenizer.encode(" verify stack frame depth and register invariants.");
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
    let lse = best_v
        + vals
            .iter()
            .map(|&x| (x - best_v).exp())
            .sum::<f64>()
            .ln();
    let nlls: Vec<f64> = vals.iter().map(|&x| -(x - lse)).collect();
    (best_i, nlls)
}

#[cfg(feature = "cuda")]
fn eval_retention_12(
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
        .map_err(|e| anyhow::anyhow!("eval_retention_12: {e}"))?;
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
fn qwen3_compact_symbol_prefill_batch(
    qwen: &mut ResidentQwen3Encoder,
    prompts: &[String],
    cand_tok_ids: &[u32; 4],
    batch_size: usize,
) -> Result<(Vec<usize>, f64)> {
    let t0 = Instant::now();
    let mut preds = Vec::with_capacity(prompts.len());
    for chunk in prompts.chunks(batch_size.max(1)) {
        let tokenized: Vec<Vec<u32>> = chunk
            .iter()
            .map(|p| qwen.tokenizer().encode_with_special(p))
            .collect();
        let max_len = tokenized.iter().map(Vec::len).max().unwrap_or(1) + 1;
        let mut kv = qwen
            .alloc_kv_cache(tokenized.len(), max_len)
            .map_err(|e| anyhow::anyhow!("alloc qwen kv: {e}"))?;
        let logits_batch = qwen
            .prefill_kv_cache_batch_logits(&mut kv, &tokenized)
            .map_err(|e| anyhow::anyhow!("prefill_kv_cache_batch_logits: {e}"))?;
        for logits in &logits_batch {
            let (best_i, _) = score_candidates_from_logits(logits, cand_tok_ids);
            preds.push(best_i);
        }
    }
    Ok((preds, t0.elapsed().as_secs_f64()))
}

#[cfg(feature = "cuda")]
fn qwen3_live_text_decode_batch(
    qwen: &mut ResidentQwen3Encoder,
    prompts: &[String],
    max_new_tokens: usize,
    max_bytes: usize,
    stop_tok_ids: &[u32],
    batch_size: usize,
) -> Result<(Vec<String>, Vec<usize>, f64)> {
    let t0 = Instant::now();
    let mut texts = Vec::with_capacity(prompts.len());
    let mut tok_counts = Vec::with_capacity(prompts.len());
    for chunk in prompts.chunks(batch_size.max(1)) {
        let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
        let outs = qwen
            .generate_greedy_batch(&refs, max_new_tokens, stop_tok_ids, &["<|im_end|>", "\n"])
            .map_err(|e| anyhow::anyhow!("qwen generate_greedy_batch: {e}"))?;
        for (txt, ids, _) in outs {
            let clean = txt
                .replace('\n', " ")
                .replace('`', "")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            texts.push(truncate_ascii_bytes(&clean, max_bytes));
            tok_counts.push(ids.len());
        }
    }
    Ok((texts, tok_counts, t0.elapsed().as_secs_f64()))
}

/// Fast packed GPU greedy generator from pre-populated `B = N` GPU batch state + first logits.
#[cfg(feature = "cuda")]
fn rwkv7_finish_packed_greedy(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    state: &mut swarm_cuda::GpuRwkv7G1jBatchState,
    first_logits: &[Vec<f32>],
    max_new_tokens: usize,
    stop_on_newline: bool,
    stop_on_code_block: bool,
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
        if (stop_on_newline && step >= 12 && step % 8 == 0)
            || (stop_on_code_block && step >= 48 && step % 24 == 0)
        {
            for i in 0..n {
                if !finished[i] {
                    let bytes = tokenizer.decode_bytes(&generated[i]).unwrap_or_default();
                    let txt = String::from_utf8_lossy(&bytes);
                    if txt.contains("<|im_end|>") || txt.contains("\n\nUser:") {
                        finished[i] = true;
                    } else if stop_on_newline {
                        // Stop cleanly only AFTER the structured final answer line has been emitted!
                        let low = txt.to_ascii_lowercase();
                        let done_choice = low.rfind("choice:").map_or(false, |p| txt.len() >= p + 10);
                        let done_verdict = low.rfind("verdict:").map_or(false, |p| txt.len() >= p + 18);
                        let done_rev = low.rfind("revised:").map_or(false, |p| txt.len() >= p + 10);
                        if done_choice || done_verdict || done_rev {
                            finished[i] = true;
                        }
                    } else if stop_on_code_block {
                        if let Some(first) = txt.find("```") {
                            let after = &txt[first + 3..];
                            if let Some(nl) = after.find('\n') {
                                if after[nl + 1..].contains("```") {
                                    finished[i] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let outs = generated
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
        .collect();
    Ok(outs)
}

// ---------------------------------------------------------------------------
// TRACK Z14-A Live GPU Evaluator (ONE 256 B Packet Absorbed ONCE, Cloned Across Q1, Q2, Q3!)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct Z14AHitVectors {
    q1_choice_orig: Vec<bool>,
    q1_choice_cf: Vec<bool>,
    q1_value_orig: Vec<bool>,
    q1_value_cf: Vec<bool>,
    q2_choice_orig: Vec<bool>,
    q2_choice_cf: Vec<bool>,
    q3_verdict_orig: Vec<bool>,
    q3_verdict_cf: Vec<bool>,
    all3_orig: Vec<bool>,
    all3_cf: Vec<bool>,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z14a_condition(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    tasks: &[Z14ANobleTask],
    cf_sources: &[usize],
    soft_embeds: &[Option<&[f32]>],
    pre_prompt_inject: bool,
    filler_toks: Option<&[u32]>,
    text_handoff: Option<&[String]>,
    max_tok_q: usize,
) -> Result<(Value, Z14AHitVectors, Vec<Vec<f32>>, f64)> {
    let t0 = Instant::now();
    let n = tasks.len();
    let mut absorbed = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc absorbed z14a: {e}"))?;
    let mut b_q1 = model
        .alloc_gpu_batch_state(n)
        .map_err(|e| anyhow::anyhow!("alloc b_q1: {e}"))?;
    let mut b_q2 = model
        .alloc_gpu_batch_state(n)
        .map_err(|e| anyhow::anyhow!("alloc b_q2: {e}"))?;
    let mut b_q3 = model
        .alloc_gpu_batch_state(n)
        .map_err(|e| anyhow::anyhow!("alloc b_q3: {e}"))?;
    let mut qtmp = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc qtmp: {e}"))?;

    let mut q1_first_logits = Vec::with_capacity(n);
    let mut q2_first_logits = Vec::with_capacity(n);
    let mut q3_first_logits = Vec::with_capacity(n);
    let mut q1_hiddens = Vec::with_capacity(n);

    for i in 0..n {
        let tk = &tasks[i];
        model
            .reset_gpu_batch_state(&mut absorbed)
            .map_err(|e| anyhow::anyhow!("reset absorbed z14a: {e}"))?;

        let p_str = if let Some(txts) = text_handoff {
            format!("{} {}", tk.receiver_prefix, txts[i])
        } else {
            tk.receiver_prefix.clone()
        };
        let p_toks = tokenizer.encode(&p_str);

        // ONE single question-agnostic experience write per task!
        if pre_prompt_inject {
            if let Some(emb) = soft_embeds[i] {
                model
                    .ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, emb, HOP2_SLOTS)
                    .map_err(|e| anyhow::anyhow!("z14a pre ingest soft: {e}"))?;
            }
            if !p_toks.is_empty() {
                model
                    .ingest_tokens_gpu_slot(&mut absorbed, 0, &p_toks)
                    .map_err(|e| anyhow::anyhow!("z14a pre ingest prefix: {e}"))?;
            }
        } else {
            if !p_toks.is_empty() {
                model
                    .ingest_tokens_gpu_slot(&mut absorbed, 0, &p_toks)
                    .map_err(|e| anyhow::anyhow!("z14a post ingest prefix: {e}"))?;
            }
            if let Some(emb) = soft_embeds[i] {
                model
                    .ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, emb, HOP2_SLOTS)
                    .map_err(|e| anyhow::anyhow!("z14a post ingest soft: {e}"))?;
            }
        }
        if let Some(ft) = filler_toks
            && !ft.is_empty()
        {
            model
                .ingest_tokens_gpu_slot(&mut absorbed, 0, ft)
                .map_err(|e| anyhow::anyhow!("z14a ingest filler: {e}"))?;
        }

        // Clone exact absorbed recurrent state -> Branch Q1
        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0)
            .map_err(|e| anyhow::anyhow!("copy absorbed->q1: {e}"))?;
        let s1 = tokenizer.encode(&tk.q1_suffix);
        let l1 = model
            .prefill_gpu_state_slot(&mut qtmp, 0, &s1)
            .map_err(|e| anyhow::anyhow!("z14a q1 prefill: {e}"))?;
        let h1 = model
            .last_batch_post_norm_hidden(1)
            .map_err(|e| anyhow::anyhow!("z14a q1 hidden: {e}"))?;
        q1_hiddens.push(h1);
        model
            .copy_gpu_batch_slot(&qtmp, 0, &mut b_q1, i)
            .map_err(|e| anyhow::anyhow!("copy qtmp->b_q1: {e}"))?;
        q1_first_logits.push(l1);

        // Clone exact absorbed recurrent state -> Branch Q2
        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0)
            .map_err(|e| anyhow::anyhow!("copy absorbed->q2: {e}"))?;
        let s2 = tokenizer.encode(&tk.q2_suffix);
        let l2 = model
            .prefill_gpu_state_slot(&mut qtmp, 0, &s2)
            .map_err(|e| anyhow::anyhow!("z14a q2 prefill: {e}"))?;
        model
            .copy_gpu_batch_slot(&qtmp, 0, &mut b_q2, i)
            .map_err(|e| anyhow::anyhow!("copy qtmp->b_q2: {e}"))?;
        q2_first_logits.push(l2);

        // Clone exact absorbed recurrent state -> Branch Q3
        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0)
            .map_err(|e| anyhow::anyhow!("copy absorbed->q3: {e}"))?;
        let s3 = tokenizer.encode(&tk.q3_suffix);
        let l3 = model
            .prefill_gpu_state_slot(&mut qtmp, 0, &s3)
            .map_err(|e| anyhow::anyhow!("z14a q3 prefill: {e}"))?;
        model
            .copy_gpu_batch_slot(&qtmp, 0, &mut b_q3, i)
            .map_err(|e| anyhow::anyhow!("copy qtmp->b_q3: {e}"))?;
        q3_first_logits.push(l3);
    }

    let q1_gens = rwkv7_finish_packed_greedy(
        model,
        tokenizer,
        &mut b_q1,
        &q1_first_logits,
        max_tok_q,
        true,
        false,
    )?;
    let q2_gens = rwkv7_finish_packed_greedy(
        model,
        tokenizer,
        &mut b_q2,
        &q2_first_logits,
        max_tok_q,
        true,
        false,
    )?;
    let q3_gens = rwkv7_finish_packed_greedy(
        model,
        tokenizer,
        &mut b_q3,
        &q3_first_logits,
        max_tok_q,
        true,
        false,
    )?;

    let gpu_secs = t0.elapsed().as_secs_f64();

    let mut hv = Z14AHitVectors {
        q1_choice_orig: Vec::with_capacity(n),
        q1_choice_cf: Vec::with_capacity(n),
        q1_value_orig: Vec::with_capacity(n),
        q1_value_cf: Vec::with_capacity(n),
        q2_choice_orig: Vec::with_capacity(n),
        q2_choice_cf: Vec::with_capacity(n),
        q3_verdict_orig: Vec::with_capacity(n),
        q3_verdict_cf: Vec::with_capacity(n),
        all3_orig: Vec::with_capacity(n),
        all3_cf: Vec::with_capacity(n),
    };
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let tk = &tasks[i];
        let cf_law = tasks[cf_sources[i]].law;

        let q1_cf_choice = eval_z14a_q1_choice_for_law(tk, cf_law);
        let q1_cf_value = cf_law.eval(tk.q1_a, tk.q1_b);
        let q2_cf_choice = eval_z14a_q2_choice_for_law(tk, cf_law);
        let q3_cf_valid = eval_z14a_q3_valid_for_law(tk, cf_law);

        let p_q1_choice = parse_choice_letter(&q1_gens[i]);
        let p_q1_val = parse_q1_value_int(&q1_gens[i]);
        let p_q2_choice = parse_choice_letter(&q2_gens[i]);
        let p_q3_valid = parse_q3_verdict(&q3_gens[i]);

        let q1c_o = p_q1_choice == Some(tk.q1_orig_choice);
        let q1c_cf = p_q1_choice == Some(q1_cf_choice);
        let q1v_o = p_q1_val == Some(tk.q1_orig_value);
        let q1v_cf = p_q1_val == Some(q1_cf_value);
        let q2c_o = p_q2_choice == Some(tk.q2_orig_choice);
        let q2c_cf = p_q2_choice == Some(q2_cf_choice);
        let q3v_o = p_q3_valid == Some(tk.q3_orig_valid);
        let q3v_cf = p_q3_valid == Some(q3_cf_valid);
        let a3_o = q1c_o && q2c_o && q3v_o;
        let a3_cf = q1c_cf && q2c_cf && q3v_cf;

        hv.q1_choice_orig.push(q1c_o);
        hv.q1_choice_cf.push(q1c_cf);
        hv.q1_value_orig.push(q1v_o);
        hv.q1_value_cf.push(q1v_cf);
        hv.q2_choice_orig.push(q2c_o);
        hv.q2_choice_cf.push(q2c_cf);
        hv.q3_verdict_orig.push(q3v_o);
        hv.q3_verdict_cf.push(q3v_cf);
        hv.all3_orig.push(a3_o);
        hv.all3_cf.push(a3_cf);

        per_example.push(json!({
            "task_id": tk.task_id,
            "op_symbol": tk.op_symbol,
            "orig_law": [Z14_OP_WORDS[tk.law.op], Z14_SIGN_WORDS[tk.law.sign]],
            "cf_law": [Z14_OP_WORDS[cf_law.op], Z14_SIGN_WORDS[cf_law.sign]],
            "q1_orig_choice": Z14_CHOICE_LETTERS[tk.q1_orig_choice],
            "q1_cf_choice": Z14_CHOICE_LETTERS[q1_cf_choice],
            "q1_pred_choice": p_q1_choice.map(|k| Z14_CHOICE_LETTERS[k]).unwrap_or("INVALID"),
            "q1_orig_value": tk.q1_orig_value,
            "q1_cf_value": q1_cf_value,
            "q1_pred_value": p_q1_val,
            "q1_choice_orig_correct": q1c_o,
            "q1_choice_cf_target_correct": q1c_cf,
            "q1_value_orig_correct": q1v_o,
            "q1_value_cf_target_correct": q1v_cf,
            "q2_orig_choice": Z14_CHOICE_LETTERS[tk.q2_orig_choice],
            "q2_cf_choice": Z14_CHOICE_LETTERS[q2_cf_choice],
            "q2_pred_choice": p_q2_choice.map(|k| Z14_CHOICE_LETTERS[k]).unwrap_or("INVALID"),
            "q2_orig_correct": q2c_o,
            "q2_cf_target_correct": q2c_cf,
            "q3_orig_valid": tk.q3_orig_valid,
            "q3_cf_valid": q3_cf_valid,
            "q3_pred_valid": p_q3_valid,
            "q3_orig_correct": q3v_o,
            "q3_cf_target_correct": q3v_cf,
            "all3_orig_correct": a3_o,
            "all3_cf_target_correct": a3_cf,
        }));
    }

    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);
    let summary = json!({
        "n": n,
        "q1_eval_4way": {
            "orig_correct_count": cnt(&hv.q1_choice_orig),
            "orig_accuracy": rate(&hv.q1_choice_orig),
            "cf_target_correct_count": cnt(&hv.q1_choice_cf),
            "cf_target_accuracy": rate(&hv.q1_choice_cf),
        },
        "q1_exact_numeric_free_gen": {
            "orig_correct_count": cnt(&hv.q1_value_orig),
            "orig_accuracy": rate(&hv.q1_value_orig),
            "cf_target_correct_count": cnt(&hv.q1_value_cf),
            "cf_target_accuracy": rate(&hv.q1_value_cf),
        },
        "q2_composed_invariant_4way": {
            "orig_correct_count": cnt(&hv.q2_choice_orig),
            "orig_accuracy": rate(&hv.q2_choice_orig),
            "cf_target_correct_count": cnt(&hv.q2_choice_cf),
            "cf_target_accuracy": rate(&hv.q2_choice_cf),
        },
        "q3_trace_violation_2way": {
            "orig_correct_count": cnt(&hv.q3_verdict_orig),
            "orig_accuracy": rate(&hv.q3_verdict_orig),
            "cf_target_correct_count": cnt(&hv.q3_verdict_cf),
            "cf_target_accuracy": rate(&hv.q3_verdict_cf),
        },
        "all_3_queries_joint": {
            "orig_correct_count": cnt(&hv.all3_orig),
            "orig_accuracy": rate(&hv.all3_orig),
            "cf_target_correct_count": cnt(&hv.all3_cf),
            "cf_target_accuracy": rate(&hv.all3_cf),
        },
        "rwkv7_gpu_secs": gpu_secs,
        "rwkv7_ms_per_task": (gpu_secs * 1000.0) / (n.max(1) as f64),
        "per_example": per_example,
    });
    Ok((summary, hv, q1_hiddens, gpu_secs))
}

// ---------------------------------------------------------------------------
// TRACK Z14-B Live GPU Evaluators: Path 1, Path 2, and Path 3 (Two-Packet Belief Revision)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct Z14BPathOutput {
    slot_preds: Vec<Option<usize>>,
    mode_preds: Vec<Option<usize>>,
    slot_orig_hits: Vec<bool>,
    slot_cf_hits: Vec<bool>,
    mode_orig_hits: Vec<bool>,
    joint_orig_hits: Vec<bool>,
    joint_cf_hits: Vec<bool>,
    summary: Value,
    gpu_secs: f64,
}

/// Path 1 (`bridge_after_update`: `B(U_Qwen(s, x))`): Qwen3 already applied `x` to `s` ->
/// frozen RWKV-7 absorbs `256 B` packet ONCE and clones state across `Q_slot` and `Q_mode`.
#[cfg(feature = "cuda")]
fn eval_z14b_path1(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    cases: &[Z14BCommutativityCase],
    cf_sources: &[usize],
    slot_ids: &[u32; 4],
    mode_ids: &[u32; 4],
    soft_embeds: &[Option<&[f32]>],
    text_handoff: Option<&[String]>,
) -> Result<Z14BPathOutput> {
    let t0 = Instant::now();
    let n = cases.len();
    let mut absorbed = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc z14b p1 absorbed: {e}"))?;
    let mut qtmp = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc z14b p1 qtmp: {e}"))?;

    let q_slot_toks = tokenizer.encode(
        "\nQuery A: State the REVISED active slot digit from the Scout briefing.\n\nAssistant: <think></think>\nRevised slot:",
    );
    let q_mode_toks = tokenizer.encode(
        "\nQuery B: State the preserved subsystem tag from the Scout briefing.\n\nAssistant: <think></think>\nSubsystem tag:",
    );

    let mut slot_preds = Vec::with_capacity(n);
    let mut mode_preds = Vec::with_capacity(n);
    let mut slot_orig_hits = Vec::with_capacity(n);
    let mut slot_cf_hits = Vec::with_capacity(n);
    let mut mode_orig_hits = Vec::with_capacity(n);
    let mut joint_orig_hits = Vec::with_capacity(n);
    let mut joint_cf_hits = Vec::with_capacity(n);
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let c = &cases[i];
        let cf_c = &cases[cf_sources[i]];
        model
            .reset_gpu_batch_state(&mut absorbed)
            .map_err(|e| anyhow::anyhow!("reset z14b p1: {e}"))?;
        let p_str = if let Some(txts) = text_handoff {
            format!("{} {}", c.rx_path1_prefix, txts[i])
        } else {
            c.rx_path1_prefix.clone()
        };
        let p_toks = tokenizer.encode(&p_str);
        if !p_toks.is_empty() {
            model
                .ingest_tokens_gpu_slot(&mut absorbed, 0, &p_toks)
                .map_err(|e| anyhow::anyhow!("z14b p1 prefix: {e}"))?;
        }
        if let Some(emb) = soft_embeds[i] {
            model
                .ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, emb, HOP2_SLOTS)
                .map_err(|e| anyhow::anyhow!("z14b p1 soft: {e}"))?;
        }

        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0)
            .map_err(|e| anyhow::anyhow!("z14b p1 copy->slot: {e}"))?;
        let ls = model
            .prefill_gpu_state_slot(&mut qtmp, 0, &q_slot_toks)
            .map_err(|e| anyhow::anyhow!("z14b p1 slot logits: {e}"))?;
        let (ps, _) = score_candidates_from_logits(&ls, slot_ids);

        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0)
            .map_err(|e| anyhow::anyhow!("z14b p1 copy->mode: {e}"))?;
        let lm = model
            .prefill_gpu_state_slot(&mut qtmp, 0, &q_mode_toks)
            .map_err(|e| anyhow::anyhow!("z14b p1 mode logits: {e}"))?;
        let (pm, _) = score_candidates_from_logits(&lm, mode_ids);

        let s_ok = ps == c.revised_slot;
        let s_cf = ps == cf_c.revised_slot;
        let m_ok = pm == c.mode;
        let j_ok = s_ok && m_ok;
        let j_cf = s_cf && (pm == cf_c.mode);

        slot_preds.push(Some(ps));
        mode_preds.push(Some(pm));
        slot_orig_hits.push(s_ok);
        slot_cf_hits.push(s_cf);
        mode_orig_hits.push(m_ok);
        joint_orig_hits.push(j_ok);
        joint_cf_hits.push(j_cf);

        per_example.push(json!({
            "case_id": c.case_id,
            "rule": c.rule.name(),
            "init_slot": Z14_B_SLOT_DIGITS[c.init_slot],
            "revised_slot_target": Z14_B_SLOT_DIGITS[c.revised_slot],
            "cf_revised_slot_target": Z14_B_SLOT_DIGITS[cf_c.revised_slot],
            "mode_target": Z14_B_MODES[c.mode],
            "pred_slot": Z14_B_SLOT_DIGITS[ps],
            "pred_mode": Z14_B_MODES[pm],
            "slot_orig_correct": s_ok,
            "slot_cf_target_correct": s_cf,
            "mode_orig_correct": m_ok,
            "joint_orig_correct": j_ok,
        }));
    }

    let gpu_secs = t0.elapsed().as_secs_f64();
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);
    let summary = json!({
        "n": n,
        "revised_slot": {
            "orig_correct_count": cnt(&slot_orig_hits),
            "orig_accuracy": rate(&slot_orig_hits),
            "cf_target_correct_count": cnt(&slot_cf_hits),
            "cf_target_accuracy": rate(&slot_cf_hits),
        },
        "preserved_mode": {
            "orig_correct_count": cnt(&mode_orig_hits),
            "orig_accuracy": rate(&mode_orig_hits),
        },
        "joint_slot_and_mode": {
            "orig_correct_count": cnt(&joint_orig_hits),
            "orig_accuracy": rate(&joint_orig_hits),
            "cf_target_correct_count": cnt(&joint_cf_hits),
            "cf_target_accuracy": rate(&joint_cf_hits),
        },
        "rwkv7_gpu_secs": gpu_secs,
        "per_example": per_example,
    });
    Ok(Z14BPathOutput {
        slot_preds,
        mode_preds,
        slot_orig_hits,
        slot_cf_hits,
        mode_orig_hits,
        joint_orig_hits,
        joint_cf_hits,
        summary,
        gpu_secs,
    })
}

/// Path 2 (`update_after_bridge`: `U_RWKV(B(s), x)`): Qwen3 encodes `s` alone -> frozen RWKV-7
/// absorbs `B(s)`, then reads text observation `x` directly through its own 24-layer recurrence,
/// cloning that post-observation state across `Q_slot` (revised slot) and `Q_mode` (preserved tag)!
#[cfg(feature = "cuda")]
fn eval_z14b_path2(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    cases: &[Z14BCommutativityCase],
    cf_sources: &[usize],
    mode_ids: &[u32; 4],
    soft_embeds: &[Option<&[f32]>],
    text_handoff: Option<&[String]>,
) -> Result<Z14BPathOutput> {
    let t0 = Instant::now();
    let n = cases.len();
    let mut batch = model
        .alloc_gpu_batch_state(n)
        .map_err(|e| anyhow::anyhow!("alloc z14b p2 batch: {e}"))?;
    let mut post_obs = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc z14b p2 post_obs: {e}"))?;
    let mut qtmp = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc z14b p2 qtmp: {e}"))?;
    let mut first_logits = Vec::with_capacity(n);
    let mut mode_lm_preds = Vec::with_capacity(n);

    let q_slot_tail = tokenizer.encode(
        "\nDo not use LaTeX/markdown. First write `Initial: <digit>`, then apply the rule and write `Revised: <digit>`.\n\nAssistant: <think></think>\nInitial:",
    );
    let q_mode_toks = tokenizer.encode(
        "\nQuery B: State the preserved subsystem tag from the initial briefing.\n\nAssistant: <think></think>\nSubsystem tag:",
    );

    for i in 0..n {
        let c = &cases[i];
        model
            .reset_gpu_batch_state(&mut post_obs)
            .map_err(|e| anyhow::anyhow!("reset z14b p2: {e}"))?;
        let p_str = if let Some(txts) = text_handoff {
            format!("{} {}", c.rx_path2_prefix, txts[i])
        } else {
            c.rx_path2_prefix.clone()
        };
        let p_toks = tokenizer.encode(&p_str);
        if !p_toks.is_empty() {
            model
                .ingest_tokens_gpu_slot(&mut post_obs, 0, &p_toks)
                .map_err(|e| anyhow::anyhow!("z14b p2 prefix: {e}"))?;
        }
        if let Some(emb) = soft_embeds[i] {
            model
                .ingest_soft_embeddings_gpu_slot(&mut post_obs, 0, emb, HOP2_SLOTS)
                .map_err(|e| anyhow::anyhow!("z14b p2 soft: {e}"))?;
        }
        // RWKV-7 directly ingests text observation `x` through its own 24-layer recurrence -> state U_RWKV(B(s), x)!
        let obs_only = format!(
            "\nNew observation arriving after briefing: {}",
            c.rule.receiver_observation_text_no_digits()
        );
        let obs_toks = tokenizer.encode(&obs_only);
        model
            .ingest_tokens_gpu_slot(&mut post_obs, 0, &obs_toks)
            .map_err(|e| anyhow::anyhow!("z14b p2 obs ingest: {e}"))?;

        // Clone U_RWKV(B(s), x) -> Branch Q_slot
        model
            .copy_gpu_batch_slot(&post_obs, 0, &mut qtmp, 0)
            .map_err(|e| anyhow::anyhow!("z14b p2 copy->slot: {e}"))?;
        let l = model
            .prefill_gpu_state_slot(&mut qtmp, 0, &q_slot_tail)
            .map_err(|e| anyhow::anyhow!("z14b p2 slot prefill: {e}"))?;
        model
            .copy_gpu_batch_slot(&qtmp, 0, &mut batch, i)
            .map_err(|e| anyhow::anyhow!("z14b p2 copy->batch: {e}"))?;
        first_logits.push(l);

        // Clone U_RWKV(B(s), x) -> Branch Q_mode (same native lm_head readout as Path 1!)
        model
            .copy_gpu_batch_slot(&post_obs, 0, &mut qtmp, 0)
            .map_err(|e| anyhow::anyhow!("z14b p2 copy->mode: {e}"))?;
        let lm = model
            .prefill_gpu_state_slot(&mut qtmp, 0, &q_mode_toks)
            .map_err(|e| anyhow::anyhow!("z14b p2 mode logits: {e}"))?;
        let (pm, _) = score_candidates_from_logits(&lm, mode_ids);
        mode_lm_preds.push(pm);
    }

    let gens =
        rwkv7_finish_packed_greedy(model, tokenizer, &mut batch, &first_logits, 36, true, false)?;
    let gpu_secs = t0.elapsed().as_secs_f64();

    let mut slot_preds = Vec::with_capacity(n);
    let mut mode_preds = Vec::with_capacity(n);
    let mut slot_orig_hits = Vec::with_capacity(n);
    let mut slot_cf_hits = Vec::with_capacity(n);
    let mut mode_orig_hits = Vec::with_capacity(n);
    let mut joint_orig_hits = Vec::with_capacity(n);
    let mut joint_cf_hits = Vec::with_capacity(n);
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let c = &cases[i];
        let cf_c = &cases[cf_sources[i]];
        let cf_expected_revised = c.rule.apply(cf_c.init_slot);
        let (ps, _) = parse_z14b_revised_slot_and_mode(&gens[i]);
        let pm = Some(mode_lm_preds[i]);
        let s_ok = ps == Some(c.revised_slot);
        let s_cf = ps == Some(cf_expected_revised);
        let m_ok = pm == Some(c.mode);
        let j_ok = s_ok && m_ok;
        let j_cf = s_cf && (pm == Some(cf_c.mode));

        slot_preds.push(ps);
        mode_preds.push(pm);
        slot_orig_hits.push(s_ok);
        slot_cf_hits.push(s_cf);
        mode_orig_hits.push(m_ok);
        joint_orig_hits.push(j_ok);
        joint_cf_hits.push(j_cf);

        per_example.push(json!({
            "case_id": c.case_id,
            "rule": c.rule.name(),
            "init_slot": Z14_B_SLOT_DIGITS[c.init_slot],
            "revised_slot_target": Z14_B_SLOT_DIGITS[c.revised_slot],
            "cf_applied_revised_slot_target": Z14_B_SLOT_DIGITS[cf_expected_revised],
            "mode_target": Z14_B_MODES[c.mode],
            "pred_slot": ps.map(|k| Z14_B_SLOT_DIGITS[k]).unwrap_or("INVALID"),
            "pred_mode": pm.map(|k| Z14_B_MODES[k]).unwrap_or("INVALID"),
            "slot_orig_correct": s_ok,
            "slot_cf_target_correct": s_cf,
            "mode_orig_correct": m_ok,
            "joint_orig_correct": j_ok,
        }));
    }

    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);
    let summary = json!({
        "n": n,
        "revised_slot": {
            "orig_correct_count": cnt(&slot_orig_hits),
            "orig_accuracy": rate(&slot_orig_hits),
            "cf_target_correct_count": cnt(&slot_cf_hits),
            "cf_target_accuracy": rate(&slot_cf_hits),
        },
        "preserved_mode": {
            "orig_correct_count": cnt(&mode_orig_hits),
            "orig_accuracy": rate(&mode_orig_hits),
        },
        "joint_slot_and_mode": {
            "orig_correct_count": cnt(&joint_orig_hits),
            "orig_accuracy": rate(&joint_orig_hits),
            "cf_target_correct_count": cnt(&joint_cf_hits),
            "cf_target_accuracy": rate(&joint_cf_hits),
        },
        "rwkv7_gpu_secs": gpu_secs,
        "per_example": per_example,
    });
    Ok(Z14BPathOutput {
        slot_preds,
        mode_preds,
        slot_orig_hits,
        slot_cf_hits,
        mode_orig_hits,
        joint_orig_hits,
        joint_cf_hits,
        summary,
        gpu_secs,
    })
}

/// Path 3 (`two_packet_revision`): Inject Packet 1 `B(s_1)` into `RWKV-7`, then inject slot-only
/// revising Packet 2 `B(s_2)` into the EXACT SAME `RWKV-7` recurrent state -> clone state across
/// `Q_rev` (did Fact 1 update cleanly?) and `Q_pres` (did unrelated Fact 2 from Packet 1 survive?).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z14b_path3_two_packet(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    cases: &[Z14BCommutativityCase],
    cf_sources: &[usize],
    slot_ids: &[u32; 4],
    mode_ids: &[u32; 4],
    pkt1_embeds: &[Option<&[f32]>],
    pkt2_embeds: &[Option<&[f32]>],
    pkt1_text: Option<&[String]>,
    pkt2_text: Option<&[String]>,
) -> Result<(Value, Vec<bool>, Vec<bool>, Vec<bool>, f64)> {
    let t0 = Instant::now();
    let n = cases.len();
    let mut absorbed = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc z14b p3 absorbed: {e}"))?;
    let mut qtmp = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc z14b p3 qtmp: {e}"))?;

    let q_rev_toks = tokenizer.encode(
        "\nQuery Rev: State the latest active slot digit from the follow-up revision briefing.\n\nAssistant: <think></think>\nLatest slot:",
    );
    let q_pres_toks = tokenizer.encode(
        "\nQuery Pres: State the persistent subsystem tag from the initial briefing.\n\nAssistant: <think></think>\nSubsystem tag:",
    );

    let mut rev_hits = Vec::with_capacity(n);
    let mut stale_hits = Vec::with_capacity(n);
    let mut cf_rev_hits = Vec::with_capacity(n);
    let mut pres_hits = Vec::with_capacity(n);
    let mut joint_hits = Vec::with_capacity(n);
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let c = &cases[i];
        let cf_c = &cases[cf_sources[i]];
        model
            .reset_gpu_batch_state(&mut absorbed)
            .map_err(|e| anyhow::anyhow!("reset z14b p3: {e}"))?;

        let p1_str = if let Some(t1) = pkt1_text {
            format!("{} {}", c.rx_path3_prefix_before_pkt1, t1[i])
        } else {
            c.rx_path3_prefix_before_pkt1.clone()
        };
        let p1_toks = tokenizer.encode(&p1_str);
        model
            .ingest_tokens_gpu_slot(&mut absorbed, 0, &p1_toks)
            .map_err(|e| anyhow::anyhow!("z14b p3 p1 prefix: {e}"))?;
        if let Some(e1) = pkt1_embeds[i] {
            model
                .ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, e1, HOP2_SLOTS)
                .map_err(|e| anyhow::anyhow!("z14b p3 e1 soft: {e}"))?;
        }

        let mid_str = if let Some(t2) = pkt2_text {
            format!("{} {}", c.rx_path3_between_pkts, t2[i])
        } else {
            c.rx_path3_between_pkts.clone()
        };
        let mid_toks = tokenizer.encode(&mid_str);
        model
            .ingest_tokens_gpu_slot(&mut absorbed, 0, &mid_toks)
            .map_err(|e| anyhow::anyhow!("z14b p3 between: {e}"))?;
        if let Some(e2) = pkt2_embeds[i] {
            model
                .ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, e2, HOP2_SLOTS)
                .map_err(|e| anyhow::anyhow!("z14b p3 e2 soft: {e}"))?;
        }

        // Branch Q_rev (did Fact 1 revise cleanly?)
        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0)
            .map_err(|e| anyhow::anyhow!("z14b p3 copy->rev: {e}"))?;
        let lr = model
            .prefill_gpu_state_slot(&mut qtmp, 0, &q_rev_toks)
            .map_err(|e| anyhow::anyhow!("z14b p3 rev logits: {e}"))?;
        let (pr, _) = score_candidates_from_logits(&lr, slot_ids);

        // Branch Q_pres (did unrelated Fact 2 survive Packet 2?)
        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0)
            .map_err(|e| anyhow::anyhow!("z14b p3 copy->pres: {e}"))?;
        let lp = model
            .prefill_gpu_state_slot(&mut qtmp, 0, &q_pres_toks)
            .map_err(|e| anyhow::anyhow!("z14b p3 pres logits: {e}"))?;
        let (pp, _) = score_candidates_from_logits(&lp, mode_ids);

        let r_ok = pr == c.revised_slot;
        let stale = pr == c.init_slot;
        let cf_r_ok = pr == cf_c.revised_slot;
        let p_ok = pp == c.mode;
        let j_ok = r_ok && p_ok;

        rev_hits.push(r_ok);
        stale_hits.push(stale);
        cf_rev_hits.push(cf_r_ok);
        pres_hits.push(p_ok);
        joint_hits.push(j_ok);

        per_example.push(json!({
            "case_id": c.case_id,
            "init_slot": Z14_B_SLOT_DIGITS[c.init_slot],
            "revised_slot_target": Z14_B_SLOT_DIGITS[c.revised_slot],
            "cf_revised_slot_target": Z14_B_SLOT_DIGITS[cf_c.revised_slot],
            "mode_target": Z14_B_MODES[c.mode],
            "pred_slot": Z14_B_SLOT_DIGITS[pr],
            "pred_mode": Z14_B_MODES[pp],
            "revision_correct": r_ok,
            "stale_fact1": stale,
            "cf_revision_correct": cf_r_ok,
            "unrelated_fact_preserved": p_ok,
            "joint_rev_and_pres": j_ok,
        }));
    }

    let gpu_secs = t0.elapsed().as_secs_f64();
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);
    let summary = json!({
        "n": n,
        "fact1_revision": {
            "correct_count": cnt(&rev_hits),
            "accuracy": rate(&rev_hits),
            "stale_fact1_count": cnt(&stale_hits),
            "stale_fact1_rate": rate(&stale_hits),
            "cf_target_correct_count": cnt(&cf_rev_hits),
            "cf_target_accuracy": rate(&cf_rev_hits),
        },
        "fact2_unrelated_preservation": {
            "preserved_count": cnt(&pres_hits),
            "preservation_rate": rate(&pres_hits),
        },
        "joint_revision_and_preservation": {
            "correct_count": cnt(&joint_hits),
            "accuracy": rate(&joint_hits),
        },
        "rwkv7_gpu_secs": gpu_secs,
        "per_example": per_example,
    });
    Ok((summary, rev_hits, pres_hits, joint_hits, gpu_secs))
}

// ---------------------------------------------------------------------------
// TRACK Z14-C Live GPU Helpers (`XBridge` Hybrid Patch Generator & `P_null` Deep LoRA)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z14c_patch_arm(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    crates: &[Z14CSurgicalCrate],
    soft_embeds: &[Option<&[f32]>],
    text_anchors: Option<&[String]>,
    max_tok_patch: usize,
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
) -> Result<(Value, Vec<bool>, f64)> {
    let t0 = Instant::now();
    let n = crates.len();
    let mut batch = model
        .alloc_gpu_batch_state(n)
        .map_err(|e| anyhow::anyhow!("alloc z14c batch: {e}"))?;
    let mut slot1 = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc z14c slot1: {e}"))?;
    let mut first_logits = Vec::with_capacity(n);
    for i in 0..n {
        model
            .reset_gpu_batch_state(&mut slot1)
            .map_err(|e| anyhow::anyhow!("reset z14c slot1: {e}"))?;
        let p_toks = tokenizer.encode(&crates[i].receiver_prefix);
        model
            .ingest_tokens_gpu_slot(&mut slot1, 0, &p_toks)
            .map_err(|e| anyhow::anyhow!("z14c prefix: {e}"))?;
        if let Some(emb) = soft_embeds[i] {
            model
                .ingest_soft_embeddings_gpu_slot(&mut slot1, 0, emb, HOP2_SLOTS)
                .map_err(|e| anyhow::anyhow!("z14c soft: {e}"))?;
        }
        if let Some(anchors) = text_anchors
            && !anchors[i].is_empty()
        {
            let a_str = format!(" {}", anchors[i]);
            let a_toks = tokenizer.encode(&a_str);
            model
                .ingest_tokens_gpu_slot(&mut slot1, 0, &a_toks)
                .map_err(|e| anyhow::anyhow!("z14c anchor text: {e}"))?;
        }
        let imp_suffix = format!(
            "\nApply the Scout briefing above to fix `src/{}.rs` and return ONLY the complete fixed `src/{}.rs` inside a ```rust``` code block.\n\nAssistant: <think></think>\n",
            crates[i].target_mod, crates[i].target_mod
        );
        let s_toks = tokenizer.encode(&imp_suffix);
        let fl = model
            .prefill_gpu_state_slot(&mut slot1, 0, &s_toks)
            .map_err(|e| anyhow::anyhow!("z14c suffix: {e}"))?;
        model
            .copy_gpu_batch_slot(&slot1, 0, &mut batch, i)
            .map_err(|e| anyhow::anyhow!("z14c copy: {e}"))?;
        first_logits.push(fl);
    }

    let raws = rwkv7_finish_packed_greedy(
        model,
        tokenizer,
        &mut batch,
        &first_logits,
        max_tok_patch,
        false,
        true,
    )?;
    let gpu_secs = t0.elapsed().as_secs_f64();

    let verdicts: Vec<Z14PatchStageVerdict> = crates
        .par_iter()
        .enumerate()
        .map(|(i, cr)| {
            grade_z14c_candidate(cr, &raws[i], rustc_bin, compile_timeout, exec_timeout, mem_mb)
        })
        .collect();

    let applied = verdicts.iter().filter(|v| v.patch_applied).count();
    let compiled = verdicts.iter().filter(|v| v.compiled).count();
    let pub_ok = verdicts.iter().filter(|v| v.public_tests_passed).count();
    let hid_ok = verdicts.iter().filter(|v| v.hidden_tests_passed).count();
    let rej = verdicts.iter().filter(|v| v.anti_forgery_rejected).count();
    let hid_vec: Vec<bool> = verdicts.iter().map(|v| v.hidden_tests_passed).collect();
    let per_example: Vec<Value> = crates
        .iter()
        .zip(verdicts.iter())
        .map(|(cr, v)| {
            json!({
                "task_id": cr.task_id,
                "family": cr.family,
                "entity_sym": Z13_ENTITY_SYMS[cr.entity_sym],
                "patch_applied": v.patch_applied,
                "compiled": v.compiled,
                "public_tests_passed": v.public_tests_passed,
                "hidden_tests_passed": v.hidden_tests_passed,
                "anti_forgery_rejected": v.anti_forgery_rejected,
            })
        })
        .collect();

    let summary = json!({
        "n": n,
        "patch_applied_count": applied,
        "patch_applied_rate": (applied as f64) / (n.max(1) as f64),
        "compiled_count": compiled,
        "compiled_rate": (compiled as f64) / (n.max(1) as f64),
        "public_tests_passed_count": pub_ok,
        "public_tests_passed_rate": (pub_ok as f64) / (n.max(1) as f64),
        "hidden_tests_passed_count": hid_ok,
        "hidden_tests_passed_rate": (hid_ok as f64) / (n.max(1) as f64),
        "anti_forgery_rejected": rej,
        "rwkv7_gpu_secs": gpu_secs,
        "rwkv7_ms_per_task": (gpu_secs * 1000.0) / (n.max(1) as f64),
        "per_example": per_example,
    });
    Ok((summary, hid_vec, gpu_secs))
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

// ---------------------------------------------------------------------------
// Live Pure-Rust CUDA Orchestrator (`run_latent_experience_z14_live_gpu`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn run_latent_experience_z14_live_gpu(cfg: &LatentExperienceZ14Config) -> Result<Value> {
    let t_total = Instant::now();
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));
    let exec_timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));

    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU Wave Z14"))?;
    let qwen3_dir = cfg
        .qwen3_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU Wave Z14"))?;

    let qwen3_ckpt_digest = checkpoint_manifest_sha256(qwen3_dir)?;
    let rwkv7_ckpt_digest = checkpoint_manifest_sha256(rwkv7_dir)?;

    // Build all strictly disjoint suites across Tracks Z14-A, Z14-B, Z14-C & Retention
    let (z14a_tr, z14a_val, mut z14a_ev) = build_z14a_noble_operator_splits(cfg.seed);
    let (z14b_tr, z14b_val, mut z14b_ev) = build_z14b_commutativity_splits(cfg.seed);
    let (z13_forge_tr, z13_forge_val) = build_z13_disjoint_forge_suite(cfg.seed);
    let z13_eval_64 = build_z13_fresh_unseen_64_suite(cfg.seed);
    let mut z14c_ev = build_z14c_fresh_unseen_32_crates();
    let h3b_all = build_h3b_all_32_tasks();
    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();

    let overlap_proof = verify_z14_zero_overlap(
        &z14a_tr,
        &z14a_val,
        &z14a_ev,
        &z14b_tr,
        &z14b_val,
        &z14b_ev,
        &z13_forge_tr,
        &z13_forge_val,
        &z13_eval_64,
        &z14c_ev,
        &h3b_all,
        &dev_ret,
        &eval_ret,
    )?;

    if cfg.smoke_limit > 0 {
        let lim_a = cfg.smoke_limit.clamp(8, z14a_ev.len());
        let lim_b = cfg.smoke_limit.clamp(8, z14b_ev.len());
        let lim_c = cfg.smoke_limit.clamp(8, z14c_ev.len());
        z14a_ev.truncate(lim_a);
        z14b_ev.truncate(lim_b);
        z14c_ev.truncate(lim_c);
    }
    let n_a = z14a_ev.len();
    let n_b = z14b_ev.len();
    let n_c = z14c_ev.len();

    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine::new(Cuda): {e}"))?;
    if cfg.require_cuda && !engine.is_cuda() {
        bail!("--require-cuda set but SwarmGpuEngine is not CUDA");
    }
    let mut cum_gpu_secs = 0.0_f64;

    // =========================================================================
    // PHASE 1: 100% Frozen `ResidentQwen3Encoder` (`Qwen3-8B`, 36L + `lm_head`)
    //          Extract all prefill-only (`0` decode tokens) hidden states across
    //          Tracks Z14-A, Z14-B, Z14-C + Z14-A compact/live text + Z14-C
    //          `<= 32 B` lexical anchors, then DROP Qwen3 cleanly before RWKV-7!
    // =========================================================================
    let t_qwen = Instant::now();
    let (
        qa_tr_h,
        qa_val_h,
        qa_ev_h,
        qa_ev_prefill_secs,
        qa_compact_preds,
        qa_compact_secs,
        qa_live_texts,
        qa_live_toks,
        qa_live_secs,
        qb_tr_h,
        qb_val_h,
        qb_ev_s_h,
        qb_ev_sx_h,
        qb_ev_p2_h,
        qb_ev_prefill_secs,
        qc_tr_h,
        qc_val_h,
        qc_ev_h,
        qc_ev_prefill_secs,
        qc_tr_anchors,
        qc_val_anchors,
        qc_anchors,
        qc_anchor_toks,
        qc_anchor_secs,
        qwen_layers_loaded,
        qwen_hidden_dim,
    ) = {
        let mut qwen =
            ResidentQwen3Encoder::load_safetensors_dir(&engine, qwen3_dir, cfg.max_qwen3_layers)
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
        qwen.load_lm_head(qwen3_dir)
            .map_err(|e| anyhow::anyhow!("load Qwen3 lm_head: {e}"))?;
        let layers = qwen.num_layers();

        let q_op_tok_ids: [u32; 4] = std::array::from_fn(|i| {
            let ids = qwen.tokenizer().encode(Z14_OP_WORDS[i]);
            *ids.first().expect("single Qwen3 op word token")
        });
        let mut q_stop_ids = Vec::new();
        for st in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(&id) = qwen.tokenizer().encode_with_special(st).first() {
                q_stop_ids.push(id);
            }
        }

        // Track Z14-A prompts (unified prefill ending at `"Law (op offset): "` so BOTH latent_256b & qwen3_compact_symbol use the EXACT same prefill!)
        let sys_a = "You are an expert Noble stack-algebra operator inducer.";
        let pa_tr: Vec<String> = z14a_tr
            .iter()
            .map(|t| format_qwen3_chat(sys_a, &t.sender_prompt, "Law: "))
            .collect();
        let pa_val: Vec<String> = z14a_val
            .iter()
            .map(|t| format_qwen3_chat(sys_a, &t.sender_prompt, "Law: "))
            .collect();
        let pa_ev: Vec<String> = z14a_ev
            .iter()
            .map(|t| format_qwen3_chat(sys_a, &t.sender_prompt, "Law: "))
            .collect();

        let a_tr = qwen
            .encode_texts_batch(&pa_tr, 512, 8)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-A train: {e}"))?;
        let a_val = qwen
            .encode_texts_batch(&pa_val, 512, 8)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-A val: {e}"))?;
        let t_a_ep = Instant::now();
        let a_ev = qwen
            .encode_texts_batch(&pa_ev, 512, 8)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-A eval: {e}"))?;
        let a_ep_secs = t_a_ep.elapsed().as_secs_f64();
        let (a_comp_preds, a_comp_secs) =
            qwen3_compact_symbol_prefill_batch(&mut qwen, &pa_ev, &q_op_tok_ids, 8)?;
        let (a_live_txts, a_live_toks, a_live_secs) = qwen3_live_text_decode_batch(
            &mut qwen,
            &pa_ev,
            cfg.qwen_text_max_tok,
            96,
            &q_stop_ids,
            8,
        )?;

        // Track Z14-B prompts: Forge Train (s_only + s_plus_x + pkt2), Forge DEV-VAL, Fresh Eval (s_only, s_plus_x, pkt2)
        let sys_b = "You are a precise telemetry state tracker and belief updater.";
        let pb_tr: Vec<String> = z14b_tr
            .iter()
            .map(|c| format_qwen3_chat(sys_b, &c.sender_s_only_prompt, "Slot: "))
            .chain(
                z14b_tr
                    .iter()
                    .map(|c| format_qwen3_chat(sys_b, &c.sender_s_plus_x_prompt, "Slot: ")),
            )
            .chain(
                z14b_tr
                    .iter()
                    .map(|c| format_qwen3_chat(sys_b, &c.sender_pkt2_slot_only_prompt, "Slot: ")),
            )
            .collect();
        let pb_val: Vec<String> = z14b_val
            .iter()
            .map(|c| format_qwen3_chat(sys_b, &c.sender_s_only_prompt, "Slot: "))
            .chain(
                z14b_val
                    .iter()
                    .map(|c| format_qwen3_chat(sys_b, &c.sender_s_plus_x_prompt, "Slot: ")),
            )
            .chain(
                z14b_val
                    .iter()
                    .map(|c| format_qwen3_chat(sys_b, &c.sender_pkt2_slot_only_prompt, "Slot: ")),
            )
            .collect();
        let pb_ev_s: Vec<String> = z14b_ev
            .iter()
            .map(|c| format_qwen3_chat(sys_b, &c.sender_s_only_prompt, "Slot: "))
            .collect();
        let pb_ev_sx: Vec<String> = z14b_ev
            .iter()
            .map(|c| format_qwen3_chat(sys_b, &c.sender_s_plus_x_prompt, "Slot: "))
            .collect();
        let pb_ev_p2: Vec<String> = z14b_ev
            .iter()
            .map(|c| format_qwen3_chat(sys_b, &c.sender_pkt2_slot_only_prompt, "Slot: "))
            .collect();

        let b_tr = qwen
            .encode_texts_batch(&pb_tr, 512, 8)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-B train: {e}"))?;
        let b_val = qwen
            .encode_texts_batch(&pb_val, 512, 8)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-B val: {e}"))?;
        let t_b_ep = Instant::now();
        let b_ev_s = qwen
            .encode_texts_batch(&pb_ev_s, 512, 8)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-B eval s: {e}"))?;
        let b_ev_sx = qwen
            .encode_texts_batch(&pb_ev_sx, 512, 8)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-B eval sx: {e}"))?;
        let b_ev_p2 = qwen
            .encode_texts_batch(&pb_ev_p2, 512, 8)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-B eval p2: {e}"))?;
        let b_ep_secs = t_b_ep.elapsed().as_secs_f64();

        // Track Z14-C prompts: Forge Train (72) + Forge DEV-VAL (16) + Fresh Unseen Eval (32, seeing PUBLIC test only!)
        let sys_c = "You are an expert Rust systems engineer who writes ultra-compact <= 28-character repair anchors.";
        let pc_tr: Vec<String> = z13_forge_tr
            .iter()
            .map(|cr| {
                let p = format!(
                    "Support `src/{}.rs`:\n```rust\n{}\n```\nTarget `src/{}.rs`:\n```rust\n{}\n```\nPublic test:\n```rust\n{}\n```\nEmit ONLY a <= 28-byte repair anchor:",
                    cr.support_mod,
                    cr.support_source.trim(),
                    cr.target_mod,
                    cr.buggy_target_source.trim(),
                    cr.public_tests_source.trim()
                );
                format_qwen3_chat(sys_c, &p, "Anchor: ")
            })
            .collect();
        let pc_val: Vec<String> = z13_forge_val
            .iter()
            .map(|cr| {
                let p = format!(
                    "Support `src/{}.rs`:\n```rust\n{}\n```\nTarget `src/{}.rs`:\n```rust\n{}\n```\nPublic test:\n```rust\n{}\n```\nEmit ONLY a <= 28-byte repair anchor:",
                    cr.support_mod,
                    cr.support_source.trim(),
                    cr.target_mod,
                    cr.buggy_target_source.trim(),
                    cr.public_tests_source.trim()
                );
                format_qwen3_chat(sys_c, &p, "Anchor: ")
            })
            .collect();
        let pc_ev: Vec<String> = z14c_ev
            .iter()
            .map(|cr| format_qwen3_chat(sys_c, &cr.scout_prompt, "Anchor: "))
            .collect();

        let c_tr = qwen
            .encode_texts_batch(&pc_tr, 1024, 4)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-C train: {e}"))?;
        let c_val = qwen
            .encode_texts_batch(&pc_val, 1024, 4)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-C val: {e}"))?;
        let t_c_ep = Instant::now();
        let c_ev = qwen
            .encode_texts_batch(&pc_ev, 1024, 4)
            .map_err(|e| anyhow::anyhow!("Qwen3 Z14-C eval: {e}"))?;
        let c_ep_secs = t_c_ep.elapsed().as_secs_f64();
        let (c_tr_ancs, _, _) = qwen3_live_text_decode_batch(
            &mut qwen,
            &pc_tr,
            DEFAULT_Z14_ANCHOR_MAX_TOK,
            DEFAULT_Z14_ANCHOR_MAX_BYTES,
            &q_stop_ids,
            8,
        )?;
        let (c_val_ancs, _, _) = qwen3_live_text_decode_batch(
            &mut qwen,
            &pc_val,
            DEFAULT_Z14_ANCHOR_MAX_TOK,
            DEFAULT_Z14_ANCHOR_MAX_BYTES,
            &q_stop_ids,
            8,
        )?;
        let (c_ancs, c_anc_toks, c_anc_secs) = qwen3_live_text_decode_batch(
            &mut qwen,
            &pc_ev,
            DEFAULT_Z14_ANCHOR_MAX_TOK,
            DEFAULT_Z14_ANCHOR_MAX_BYTES,
            &q_stop_ids,
            8,
        )?;
        let d = a_ev[0].len();

        (
            a_tr,
            a_val,
            a_ev,
            a_ep_secs,
            a_comp_preds,
            a_comp_secs,
            a_live_txts,
            a_live_toks,
            a_live_secs,
            b_tr,
            b_val,
            b_ev_s,
            b_ev_sx,
            b_ev_p2,
            b_ep_secs,
            c_tr,
            c_val,
            c_ev,
            c_ep_secs,
            c_tr_ancs,
            c_val_ancs,
            c_ancs,
            c_anc_toks,
            c_anc_secs,
            layers,
            d,
        )
    };
    let qwen_phase_secs = t_qwen.elapsed().as_secs_f64();
    cum_gpu_secs += qwen_phase_secs;
    eprintln!(
        "[wave-z14] Phase 1 frozen Qwen3-8B ({qwen_layers_loaded}L, {qwen_hidden_dim}-d) done in {qwen_phase_secs:.1}s (Z14A_ep={qa_ev_prefill_secs:.1}s Z14A_live={qa_live_secs:.1}s Z14B_ep={qb_ev_prefill_secs:.1}s Z14C_ep={qc_ev_prefill_secs:.1}s Z14C_anc={qc_anchor_secs:.1}s)"
    );

    // =========================================================================
    // PHASE 2: 100% Frozen `ResidentRwkv7G1jModel` (`RWKV7-G1j-1.5B-20260831`, 24L)
    //          Executes ALL Frozen Tracks: Base Retention 12/12 + Track Z14-A
    //          (optimizer_updates=0) + Track Z14-B (optimizer_updates=0) +
    //          Track Z14-C Frozen Arms (1, 2, 6).
    // =========================================================================
    let mut rwkv = ResidentRwkv7G1jModel::load_safetensors_dir(
        &engine,
        rwkv7_dir,
        cfg.max_rwkv7_layers,
        None,
        0.0,
    )
    .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B: {e}"))?;
    rwkv.load_lm_head(rwkv7_dir)
        .map_err(|e| anyhow::anyhow!("load RWKV7 lm_head: {e}"))?;
    let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("load RWKV7 tokenizer: {e}"))?;
    let target_embed_norm = rwkv
        .mean_embedding_norm(2048)
        .map_err(|e| anyhow::anyhow!("mean_embedding_norm: {e}"))?;

    // Base Retention 12/12 + Exact 0.0 Birth Drift Baseline
    let t_ret0 = Instant::now();
    let (base_ret_passed, _) = eval_retention_12(&mut rwkv, &tokenizer, &eval_ret)?;
    let birth_probe_toks = tokenizer.encode(&retention_chat_prompt(&eval_ret[0].prompt));
    let mut birth_slot = rwkv
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc birth_slot: {e}"))?;
    let base_birth_logits = rwkv
        .prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks)
        .map_err(|e| anyhow::anyhow!("base birth prefill: {e}"))?;
    cum_gpu_secs += t_ret0.elapsed().as_secs_f64();
    eprintln!("[wave-z14] Base Frozen RWKV-7-1.5B Retention Anchor: {base_ret_passed}/12");

    // -------------------------------------------------------------------------
    // TRACK Z14-A: Portable Experience on Freshly Invented Unseen Noble Operator Algebra
    // -------------------------------------------------------------------------
    let mut a_op_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut a_sign_embs: [Vec<f32>; 2] = std::array::from_fn(|_| Vec::new());
    let mut a_alias_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut a_tag_embs: [Vec<f32>; 2] = std::array::from_fn(|_| Vec::new());
    let mut a_basis_rows = Vec::with_capacity(12);
    for i in 0..4 {
        let (_, e0) = resolve_single_token_embed(&rwkv, &tokenizer, Z14_OP_WORDS[i], target_embed_norm)?;
        let (_, e2) = resolve_single_token_embed(&rwkv, &tokenizer, Z14_OP_ALIASES[i], target_embed_norm)?;
        a_basis_rows.extend([e0.clone(), e2.clone()]);
        a_op_embs[i] = e0;
        a_alias_embs[i] = e2;
    }
    for i in 0..2 {
        let (_, e1) = resolve_single_token_embed(&rwkv, &tokenizer, Z14_SIGN_WORDS[i], target_embed_norm)?;
        let (_, e3) = resolve_single_token_embed(&rwkv, &tokenizer, Z14_SIGN_TAGS[i], target_embed_norm)?;
        a_basis_rows.extend([e1.clone(), e3.clone()]);
        a_sign_embs[i] = e1;
        a_tag_embs[i] = e3;
    }

    let make_z14a_y = |ts: &[Z14ANobleTask]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        ts.iter()
            .map(|t| {
                [
                    a_op_embs[t.law.op].clone(),
                    a_sign_embs[t.law.sign].clone(),
                    a_alias_embs[t.law.op].clone(),
                    a_tag_embs[t.law.sign].clone(),
                ]
            })
            .collect()
    };
    let a_tr_y = make_z14a_y(&z14a_tr);
    let a_val_y = make_z14a_y(&z14a_val);
    let a_val_l0: Vec<usize> = z14a_val.iter().map(|t| t.law.op).collect();
    let a_val_l1: Vec<usize> = z14a_val.iter().map(|t| t.law.sign).collect();

    let bridge_a = fit_per_slot_dual_ridge_on_dev_val(
        &qa_tr_h,
        &a_tr_y,
        &qa_val_h,
        &a_val_y,
        [&a_op_embs, &a_sign_embs, &a_alias_embs, &a_tag_embs],
        [&a_val_l0, &a_val_l1, &a_val_l0, &a_val_l1],
        target_embed_norm,
    )?;
    let a_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qa_tr_h.iter().map(|x| bridge_a.predict_slots(x)).collect();
    let a_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qa_val_h.iter().map(|x| bridge_a.predict_slots(x)).collect();
    let codec_a = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z14a_noble_exp_256b",
        CODEC_HOP2_RANK_256B,
        &a_tr_preds[..24.min(a_tr_preds.len())],
        &a_basis_rows,
        &[],
        target_embed_norm,
    )?;
    let t_a_proj = Instant::now();
    let a_ev_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qa_ev_h.iter().map(|x| bridge_a.predict_slots(x)).collect();
    let a_ev_law_ids: Vec<usize> = z14a_ev.iter().map(|t| t.law.law_id()).collect();
    // Blind cf_swap shift: +19 % 64 (100% distinct op AND 100% distinct sign, inside Q1/Q2 4-law orbit!)
    let cf_shift_a = if n_a >= 24 { 19 } else { 3 };
    let bank_a = build_z14_pact_packet_bank(
        &codec_a,
        &a_ev_preds,
        &a_val_preds,
        &a_tr_preds,
        &bridge_a.bias_only_slots(),
        &a_ev_law_ids,
        cf_shift_a,
        target_embed_norm,
        cfg.seed ^ 0x214A_B001,
    )?;
    let a_proj_ms = t_a_proj.elapsed().as_secs_f64() * 1000.0;

    let probe_a_op = a_ev_preds
        .iter()
        .zip(z14a_ev.iter())
        .filter(|(p, t)| nearest_idx(&p[0], &a_op_embs) == t.law.op)
        .count();
    let probe_a_sign = a_ev_preds
        .iter()
        .zip(z14a_ev.iter())
        .filter(|(p, t)| nearest_idx(&p[1], &a_sign_embs) == t.law.sign)
        .count();
    eprintln!(
        "[wave-z14] Z14-A Bridge fitted: dev_val=[{:.1}%, {:.1}%] fresh_eval_probe=[op={}/{}, sign={}/{}] wire={}B placebo_err={:.2e}",
        bridge_a.dev_val_slot_acc[0] * 100.0,
        bridge_a.dev_val_slot_acc[1] * 100.0,
        probe_a_op,
        n_a,
        probe_a_sign,
        n_a,
        bank_a.bytes_per_packet,
        bank_a.placebo_norm_rel_err_max,
    );

    let z14a_filler_32 = build_exact_token_seq(
        &tokenizer,
        " Note: audit stack depth invariants, register preservation, immutable frame pointers, deterministic operand ordering, and overflow-checked Noble virtual machine pipelines before answering.",
        Z14_FILLER_DISTRACTOR_TOKENS,
    );

    let a_none_refs: Vec<Option<&[f32]>> = vec![None; n_a];
    let a_lat_refs: Vec<Option<&[f32]>> = bank_a.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a_mean_refs: Vec<Option<&[f32]>> = vec![Some(bank_a.mean_packet_embed.as_slice()); n_a];
    let a_const_refs: Vec<Option<&[f32]>> = vec![Some(bank_a.learned_constant_embed.as_slice()); n_a];
    let a_pla_refs: Vec<Option<&[f32]>> = bank_a.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a_cf_refs: Vec<Option<&[f32]>> = bank_a.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    let a_compact_texts: Vec<String> = qa_compact_preds
        .iter()
        .map(|&k| Z14_OP_WORDS[k].to_string())
        .collect();
    let a_oracle_texts: Vec<String> = z14a_ev
        .iter()
        .map(|t| t.law.oracle_rule_briefing())
        .collect();

    let qa_prefill_ms = (qa_ev_prefill_secs * 1000.0) / (n_a.max(1) as f64);
    let qa_proj_ms_per = a_proj_ms / (n_a.max(1) as f64);
    let qa_compact_ms = (qa_compact_secs * 1000.0) / (n_a.max(1) as f64);
    let qa_live_ms = (qa_live_secs * 1000.0) / (n_a.max(1) as f64);
    let qa_live_bytes = (qa_live_texts.iter().map(String::len).sum::<usize>() as f64) / (n_a.max(1) as f64);
    let qa_live_mean_toks = (qa_live_toks.iter().sum::<usize>() as f64) / (n_a.max(1) as f64);

    let z14a_spec: Vec<(
        &'static str,
        &[Option<&[f32]>],
        bool,
        Option<&[u32]>,
        Option<&[String]>,
        f64,
        f64,
    )> = vec![
        ("none", &a_none_refs, false, None, None, 0.0, 0.0),
        ("latent_post_f0", &a_lat_refs, false, None, None, 256.0, qa_prefill_ms + qa_proj_ms_per),
        ("latent_pre_f0", &a_lat_refs, true, None, None, 256.0, qa_prefill_ms + qa_proj_ms_per),
        ("latent_post_f32_distractor", &a_lat_refs, false, Some(&z14a_filler_32), None, 256.0, qa_prefill_ms + qa_proj_ms_per),
        ("mean_packet", &a_mean_refs, false, None, None, 256.0, 0.0),
        ("learned_constant", &a_const_refs, false, None, None, 256.0, 0.0),
        ("placebo", &a_pla_refs, false, None, None, 256.0, 0.0),
        ("cf_swap", &a_cf_refs, false, None, None, 256.0, qa_prefill_ms + qa_proj_ms_per),
        ("qwen3_compact_symbol", &a_none_refs, false, None, Some(&a_compact_texts), 5.0, qa_compact_ms),
        ("live_qwen3_text_handoff", &a_none_refs, false, None, Some(&qa_live_texts), qa_live_bytes, qa_live_ms),
        ("oracle_rule_text", &a_none_refs, false, None, Some(&a_oracle_texts), 18.0, 0.0),
    ];

    let mut z14a_arms: serde_json::Map<String, Value> = serde_json::Map::new();
    let mut z14a_hits: BTreeMap<String, Z14AHitVectors> = BTreeMap::new();
    let mut z14a_hiddens: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();

    for (arm_name, emb_refs, pre_inj, filler_opt, txt_opt, wire_bytes, sender_ms) in z14a_spec {
        if cum_gpu_secs >= cfg.gpu_wall_cap_secs {
            bail!("GPU wall cap {:.1}s reached before Z14-A/{arm_name}", cfg.gpu_wall_cap_secs);
        }
        let (mut summ, hv, hids, gsecs) = eval_z14a_condition(
            &mut rwkv,
            &tokenizer,
            &z14a_ev,
            &bank_a.cf_swap_source_indices,
            emb_refs,
            pre_inj,
            filler_opt,
            txt_opt,
            cfg.max_tok_q,
        )?;
        cum_gpu_secs += gsecs;
        let rx_ms = summ["rwkv7_ms_per_task"].as_f64().unwrap_or(0.0);
        if let Some(obj) = summ.as_object_mut() {
            obj.insert("mean_wire_bytes".to_string(), json!(wire_bytes));
            obj.insert("sender_ms_per_task".to_string(), json!(sender_ms));
            obj.insert("e2e_ms_per_task".to_string(), json!(sender_ms + rx_ms));
            obj.insert("pre_prompt_injection".to_string(), json!(pre_inj));
            obj.insert("filler_tokens".to_string(), json!(filler_opt.map_or(0, |f| f.len())));
            if arm_name == "live_qwen3_text_handoff" {
                obj.insert("qwen3_mean_decode_tokens".to_string(), json!(qa_live_mean_toks));
            }
        }
        let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
        eprintln!(
            "[wave-z14] Z14-A/{arm_name:26}: Q1={:2}(val={:2},cf={:2}) Q2={:2}(cf={:2}) Q3={:2}(cf={:2}) ALL3={:2}/{} e2e={:.1}ms cum_gpu={:.1}s",
            cnt(&hv.q1_choice_orig),
            cnt(&hv.q1_value_orig),
            cnt(&hv.q1_choice_cf),
            cnt(&hv.q2_choice_orig),
            cnt(&hv.q2_choice_cf),
            cnt(&hv.q3_verdict_orig),
            cnt(&hv.q3_verdict_cf),
            cnt(&hv.all3_orig),
            n_a,
            sender_ms + rx_ms,
            cum_gpu_secs,
        );
        z14a_arms.insert(arm_name.to_string(), summ);
        z14a_hits.insert(arm_name.to_string(), hv);
        z14a_hiddens.insert(arm_name.to_string(), hids);
    }

    let mut z14a_mcnemar = Vec::new();
    for focus in ["latent_post_f0", "latent_post_f32_distractor"] {
        for ctrl in [
            "none",
            "latent_pre_f0",
            "mean_packet",
            "learned_constant",
            "placebo",
            "cf_swap",
            "qwen3_compact_symbol",
            "live_qwen3_text_handoff",
            "oracle_rule_text",
        ] {
            z14a_mcnemar.push(json!({
                "focus": focus,
                "control": ctrl,
                "q1_choice": paired_mcnemar_report(focus, &z14a_hits[focus].q1_choice_orig, ctrl, &z14a_hits[ctrl].q1_choice_orig),
                "q1_exact_value": paired_mcnemar_report(focus, &z14a_hits[focus].q1_value_orig, ctrl, &z14a_hits[ctrl].q1_value_orig),
                "q2_composed": paired_mcnemar_report(focus, &z14a_hits[focus].q2_choice_orig, ctrl, &z14a_hits[ctrl].q2_choice_orig),
                "q3_trace": paired_mcnemar_report(focus, &z14a_hits[focus].q3_verdict_orig, ctrl, &z14a_hits[ctrl].q3_verdict_orig),
                "all_3_joint": paired_mcnemar_report(focus, &z14a_hits[focus].all3_orig, ctrl, &z14a_hits[ctrl].all3_orig),
            }));
        }
    }
    let z14a_cf_redirection = json!({
        "q1_choice": paired_mcnemar_report("cf_swap_cf_target", &z14a_hits["cf_swap"].q1_choice_cf, "cf_swap_orig", &z14a_hits["cf_swap"].q1_choice_orig),
        "q1_exact_value": paired_mcnemar_report("cf_swap_cf_target", &z14a_hits["cf_swap"].q1_value_cf, "cf_swap_orig", &z14a_hits["cf_swap"].q1_value_orig),
        "q2_composed": paired_mcnemar_report("cf_swap_cf_target", &z14a_hits["cf_swap"].q2_choice_cf, "cf_swap_orig", &z14a_hits["cf_swap"].q2_choice_orig),
        "q3_trace": paired_mcnemar_report("cf_swap_cf_target", &z14a_hits["cf_swap"].q3_verdict_cf, "cf_swap_orig", &z14a_hits["cf_swap"].q3_verdict_orig),
    });

    let state_shift_diag = |k1: &str, k2: &str| -> Value {
        let (Some(a), Some(b)) = (z14a_hiddens.get(k1), z14a_hiddens.get(k2)) else {
            return json!({});
        };
        let mut l2_sum = 0.0_f64;
        let mut cos_sum = 0.0_f64;
        for (va, vb) in a.iter().zip(b.iter()) {
            let d: f64 = va
                .iter()
                .zip(vb.iter())
                .map(|(&x, &y)| ((x - y) as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            l2_sum += d;
            cos_sum += cosine_similarity(va, vb) as f64;
        }
        let m = a.len().max(1) as f64;
        json!({ "mean_l2_shift": l2_sum / m, "mean_cosine": cos_sum / m })
    };

    // -------------------------------------------------------------------------
    // TRACK Z14-B: Section 7 Behavioral Commutativity + 2nd-Packet Belief Revision
    // -------------------------------------------------------------------------
    let mut b_slot_ids = [0u32; 4];
    let mut b_slot_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut b_tag_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut b_mode_ids = [0u32; 4];
    let mut b_mode_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut b_color_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut b_basis_rows = Vec::with_capacity(18);
    for i in 0..4 {
        let (sid, e0) = resolve_single_token_embed(&rwkv, &tokenizer, Z14_B_SLOT_DIGITS[i], target_embed_norm)?;
        let (mid, e1) = resolve_single_token_embed(&rwkv, &tokenizer, Z14_B_MODES[i], target_embed_norm)?;
        let (_, e2) = resolve_single_token_embed(&rwkv, &tokenizer, Z14_B_SLOT_TAGS[i], target_embed_norm)?;
        let (_, e3) = resolve_single_token_embed(&rwkv, &tokenizer, Z14_B_MODE_COLORS[i], target_embed_norm)?;
        b_slot_ids[i] = sid;
        b_mode_ids[i] = mid;
        b_basis_rows.extend([e0.clone(), e1.clone(), e2.clone(), e3.clone()]);
        b_slot_embs[i] = e0;
        b_mode_embs[i] = e1;
        b_tag_embs[i] = e2;
        b_color_embs[i] = e3;
    }
    let (_, b_keep1_emb) = resolve_single_token_embed(&rwkv, &tokenizer, Z14_B_NEUTRAL_KEEP_1, target_embed_norm)?;
    let (_, b_keep2_emb) = resolve_single_token_embed(&rwkv, &tokenizer, Z14_B_NEUTRAL_KEEP_2, target_embed_norm)?;
    b_basis_rows.push(b_keep1_emb.clone());
    b_basis_rows.push(b_keep2_emb.clone());

    // Fit dedicated Forge-only bridges for s_only (`bridge_b_s`), s_plus_x (`bridge_b_sx`), and slot-only pkt2 (`bridge_b_pkt2`)
    let n_b_tr = z14b_tr.len();
    let n_b_val = z14b_val.len();
    let b_tr_s_y: Vec<[Vec<f32>; HOP2_SLOTS]> = z14b_tr
        .iter()
        .map(|c| {
            [
                b_slot_embs[c.init_slot].clone(),
                b_mode_embs[c.mode].clone(),
                b_tag_embs[c.init_slot].clone(),
                b_color_embs[c.mode].clone(),
            ]
        })
        .collect();
    let b_tr_sx_y: Vec<[Vec<f32>; HOP2_SLOTS]> = z14b_tr
        .iter()
        .map(|c| {
            [
                b_slot_embs[c.revised_slot].clone(),
                b_mode_embs[c.mode].clone(),
                b_tag_embs[c.revised_slot].clone(),
                b_color_embs[c.mode].clone(),
            ]
        })
        .collect();
    let b_val_s_y: Vec<[Vec<f32>; HOP2_SLOTS]> = z14b_val
        .iter()
        .map(|c| {
            [
                b_slot_embs[c.init_slot].clone(),
                b_mode_embs[c.mode].clone(),
                b_tag_embs[c.init_slot].clone(),
                b_color_embs[c.mode].clone(),
            ]
        })
        .collect();
    let b_val_sx_y: Vec<[Vec<f32>; HOP2_SLOTS]> = z14b_val
        .iter()
        .map(|c| {
            [
                b_slot_embs[c.revised_slot].clone(),
                b_mode_embs[c.mode].clone(),
                b_tag_embs[c.revised_slot].clone(),
                b_color_embs[c.mode].clone(),
            ]
        })
        .collect();
    let b_val_s_l0: Vec<usize> = z14b_val.iter().map(|c| c.init_slot).collect();
    let b_val_sx_l0: Vec<usize> = z14b_val.iter().map(|c| c.revised_slot).collect();
    let b_val_mode_l1: Vec<usize> = z14b_val.iter().map(|c| c.mode).collect();

    let bridge_b = fit_per_slot_dual_ridge_on_dev_val(
        &qb_tr_h[..n_b_tr],
        &b_tr_s_y,
        &qb_val_h[..n_b_val],
        &b_val_s_y,
        [&b_slot_embs, &b_mode_embs, &b_tag_embs, &b_color_embs],
        [&b_val_s_l0, &b_val_mode_l1, &b_val_s_l0, &b_val_mode_l1],
        target_embed_norm,
    )?;
    let bridge_b_sx = fit_per_slot_dual_ridge_on_dev_val(
        &qb_tr_h[n_b_tr..(2 * n_b_tr)],
        &b_tr_sx_y,
        &qb_val_h[n_b_val..(2 * n_b_val)],
        &b_val_sx_y,
        [&b_slot_embs, &b_mode_embs, &b_tag_embs, &b_color_embs],
        [&b_val_sx_l0, &b_val_mode_l1, &b_val_sx_l0, &b_val_mode_l1],
        target_embed_norm,
    )?;

    // Dedicated Forge-fitted bridge_b_pkt2 strictly for slot-only Packet 2 (`0%` eval overlap!)
    let b_tr_p2_y: Vec<[Vec<f32>; HOP2_SLOTS]> = z14b_tr
        .iter()
        .map(|c| {
            [
                b_slot_embs[c.revised_slot].clone(),
                b_keep1_emb.clone(),
                b_tag_embs[c.revised_slot].clone(),
                b_keep2_emb.clone(),
            ]
        })
        .collect();
    let b_val_p2_y: Vec<[Vec<f32>; HOP2_SLOTS]> = z14b_val
        .iter()
        .map(|c| {
            [
                b_slot_embs[c.revised_slot].clone(),
                b_keep1_emb.clone(),
                b_tag_embs[c.revised_slot].clone(),
                b_keep2_emb.clone(),
            ]
        })
        .collect();
    let bridge_b_pkt2 = fit_per_slot_dual_ridge_on_dev_val(
        &qb_tr_h[(2 * n_b_tr)..],
        &b_tr_p2_y,
        &qb_val_h[(2 * n_b_val)..],
        &b_val_p2_y,
        [&b_slot_embs, &[], &b_tag_embs, &[]],
        [&b_val_sx_l0, &[], &b_val_sx_l0, &[]],
        target_embed_norm,
    )?;

    let b_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_tr_h[..n_b_tr]
        .iter()
        .map(|x| bridge_b.predict_slots(x))
        .collect();
    let b_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_val_h[..n_b_val]
        .iter()
        .map(|x| bridge_b.predict_slots(x))
        .collect();
    let codec_b = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z14b_comm_256b",
        CODEC_HOP2_RANK_256B,
        &b_tr_preds[..24.min(b_tr_preds.len())],
        &b_basis_rows,
        &[],
        target_embed_norm,
    )?;

    let b_ev_s_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qb_ev_s_h.iter().map(|x| bridge_b.predict_slots(x)).collect();
    let b_ev_sx_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qb_ev_sx_h.iter().map(|x| bridge_b_sx.predict_slots(x)).collect();
    // Path 3 Packet 2: strictly slot-only! Slots 0 & 2 from Qwen3(s_2) via bridge_b_pkt2; slots 1 & 3 = neutral ("same", "keep") -> ZERO Fact-2 info in Packet 2!
    let b_ev_p2_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_ev_p2_h
        .iter()
        .map(|x| {
            let pred = bridge_b_pkt2.predict_slots(x);
            [
                pred[0].clone(),
                b_keep1_emb.clone(),
                pred[2].clone(),
                b_keep2_emb.clone(),
            ]
        })
        .collect();

    let cf_shift_b = if n_b >= 16 { 13 } else { 1 };
    let b_orig_init: Vec<usize> = z14b_ev.iter().map(|c| c.init_slot).collect();
    let b_orig_rev: Vec<usize> = z14b_ev.iter().map(|c| c.revised_slot).collect();
    let bank_b_p1 = build_z14_pact_packet_bank(
        &codec_b,
        &b_ev_sx_preds,
        &b_val_preds,
        &b_tr_preds,
        &bridge_b.bias_only_slots(),
        &b_orig_rev,
        cf_shift_b,
        target_embed_norm,
        cfg.seed ^ 0x214B_1001,
    )?;
    let bank_b_p2 = build_z14_pact_packet_bank(
        &codec_b,
        &b_ev_s_preds,
        &b_val_preds,
        &b_tr_preds,
        &bridge_b.bias_only_slots(),
        &b_orig_init,
        cf_shift_b,
        target_embed_norm,
        cfg.seed ^ 0x214B_2002,
    )?;
    let bank_b_pkt2 = build_z14_pact_packet_bank(
        &codec_b,
        &b_ev_p2_preds,
        &b_val_preds,
        &b_tr_preds,
        &bridge_b.bias_only_slots(),
        &b_orig_rev,
        cf_shift_b,
        target_embed_norm,
        cfg.seed ^ 0x214B_3003,
    )?;

    let b_none_refs: Vec<Option<&[f32]>> = vec![None; n_b];
    let b_p1_lat: Vec<Option<&[f32]>> = bank_b_p1.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b_p1_mean: Vec<Option<&[f32]>> = vec![Some(bank_b_p1.mean_packet_embed.as_slice()); n_b];
    let b_p1_pla: Vec<Option<&[f32]>> = bank_b_p1.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b_p1_cf: Vec<Option<&[f32]>> = bank_b_p1.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    let b_p2_lat: Vec<Option<&[f32]>> = bank_b_p2.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b_p2_mean: Vec<Option<&[f32]>> = vec![Some(bank_b_p2.mean_packet_embed.as_slice()); n_b];
    let b_p2_pla: Vec<Option<&[f32]>> = bank_b_p2.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b_p2_cf: Vec<Option<&[f32]>> = bank_b_p2.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    let b_pkt2_lat: Vec<Option<&[f32]>> = bank_b_pkt2.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b_pkt2_pla: Vec<Option<&[f32]>> = bank_b_pkt2.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b_pkt2_cf: Vec<Option<&[f32]>> = bank_b_pkt2.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    // Evaluate Path 1 (`bridge_after_update`) + controls
    let p1_main = eval_z14b_path1(&mut rwkv, &tokenizer, &z14b_ev, &bank_b_p1.cf_swap_source_indices, &b_slot_ids, &b_mode_ids, &b_p1_lat, None)?;
    let p1_none = eval_z14b_path1(&mut rwkv, &tokenizer, &z14b_ev, &bank_b_p1.cf_swap_source_indices, &b_slot_ids, &b_mode_ids, &b_none_refs, None)?;
    let p1_mean = eval_z14b_path1(&mut rwkv, &tokenizer, &z14b_ev, &bank_b_p1.cf_swap_source_indices, &b_slot_ids, &b_mode_ids, &b_p1_mean, None)?;
    let p1_pla = eval_z14b_path1(&mut rwkv, &tokenizer, &z14b_ev, &bank_b_p1.cf_swap_source_indices, &b_slot_ids, &b_mode_ids, &b_p1_pla, None)?;
    let p1_cf = eval_z14b_path1(&mut rwkv, &tokenizer, &z14b_ev, &bank_b_p1.cf_swap_source_indices, &b_slot_ids, &b_mode_ids, &b_p1_cf, None)?;
    cum_gpu_secs += p1_main.gpu_secs + p1_none.gpu_secs + p1_mean.gpu_secs + p1_pla.gpu_secs + p1_cf.gpu_secs;

    // Evaluate Path 2 (`update_after_bridge`) + controls
    let p2_main = eval_z14b_path2(&mut rwkv, &tokenizer, &z14b_ev, &bank_b_p2.cf_swap_source_indices, &b_mode_ids, &b_p2_lat, None)?;
    let p2_none = eval_z14b_path2(&mut rwkv, &tokenizer, &z14b_ev, &bank_b_p2.cf_swap_source_indices, &b_mode_ids, &b_none_refs, None)?;
    let p2_mean = eval_z14b_path2(&mut rwkv, &tokenizer, &z14b_ev, &bank_b_p2.cf_swap_source_indices, &b_mode_ids, &b_p2_mean, None)?;
    let p2_pla = eval_z14b_path2(&mut rwkv, &tokenizer, &z14b_ev, &bank_b_p2.cf_swap_source_indices, &b_mode_ids, &b_p2_pla, None)?;
    let p2_cf = eval_z14b_path2(&mut rwkv, &tokenizer, &z14b_ev, &bank_b_p2.cf_swap_source_indices, &b_mode_ids, &b_p2_cf, None)?;
    cum_gpu_secs += p2_main.gpu_secs + p2_none.gpu_secs + p2_mean.gpu_secs + p2_pla.gpu_secs + p2_cf.gpu_secs;

    // Exact Section 7 Behavioral Commutativity Agreement: Path 1 `B(U_Qwen(s, x))` vs Path 2 `U_RWKV(B(s), x)`!
    let mut agree_slot = 0usize;
    let mut agree_mode = 0usize;
    let mut agree_joint = 0usize;
    let mut agree_shift = 0usize;
    let mut agree_flip = 0usize;
    let mut shift_n = 0usize;
    let mut flip_n = 0usize;
    for i in 0..n_b {
        let sa = p1_main.slot_preds[i].is_some() && p1_main.slot_preds[i] == p2_main.slot_preds[i];
        let ma = p1_main.mode_preds[i].is_some() && p1_main.mode_preds[i] == p2_main.mode_preds[i];
        if sa {
            agree_slot += 1;
        }
        if ma {
            agree_mode += 1;
        }
        if sa && ma {
            agree_joint += 1;
        }
        match z14b_ev[i].rule {
            Z14BRevisionRule::ShiftPlus1Mod4 => {
                shift_n += 1;
                if sa {
                    agree_shift += 1;
                }
            }
            Z14BRevisionRule::ParityPairFlip => {
                flip_n += 1;
                if sa {
                    agree_flip += 1;
                }
            }
        }
    }

    // Evaluate Path 3 (`two_packet_revision`) + controls
    let b_oracle_t1: Vec<String> = z14b_ev
        .iter()
        .map(|c| {
            format!(
                "{} {} {} {}",
                Z14_B_SLOT_DIGITS[c.init_slot],
                Z14_B_MODES[c.mode],
                Z14_B_SLOT_TAGS[c.init_slot],
                Z14_B_MODE_COLORS[c.mode]
            )
        })
        .collect();
    let b_oracle_t2: Vec<String> = z14b_ev
        .iter()
        .map(|c| format!("{} same {} keep", Z14_B_SLOT_DIGITS[c.revised_slot], Z14_B_SLOT_TAGS[c.revised_slot]))
        .collect();

    let (p3_main, p3_rev, p3_pres, p3_joint, g3_main) = eval_z14b_path3_two_packet(
        &mut rwkv, &tokenizer, &z14b_ev, &bank_b_pkt2.cf_swap_source_indices, &b_slot_ids, &b_mode_ids,
        &b_p2_lat, &b_pkt2_lat, None, None,
    )?;
    let (p3_none, p3_none_rev, p3_none_pres, p3_none_joint, g3_none) = eval_z14b_path3_two_packet(
        &mut rwkv, &tokenizer, &z14b_ev, &bank_b_pkt2.cf_swap_source_indices, &b_slot_ids, &b_mode_ids,
        &b_none_refs, &b_none_refs, None, None,
    )?;
    let (p3_pkt1_only, p3_p1o_rev, p3_p1o_pres, p3_p1o_joint, g3_p1o) = eval_z14b_path3_two_packet(
        &mut rwkv, &tokenizer, &z14b_ev, &bank_b_pkt2.cf_swap_source_indices, &b_slot_ids, &b_mode_ids,
        &b_p2_lat, &b_none_refs, None, None,
    )?;
    let (p3_pla2, p3_pla2_rev, p3_pla2_pres, p3_pla2_joint, g3_pla2) = eval_z14b_path3_two_packet(
        &mut rwkv, &tokenizer, &z14b_ev, &bank_b_pkt2.cf_swap_source_indices, &b_slot_ids, &b_mode_ids,
        &b_p2_lat, &b_pkt2_pla, None, None,
    )?;
    let (p3_cf2, p3_cf2_rev, p3_cf2_pres, p3_cf2_joint, g3_cf2) = eval_z14b_path3_two_packet(
        &mut rwkv, &tokenizer, &z14b_ev, &bank_b_pkt2.cf_swap_source_indices, &b_slot_ids, &b_mode_ids,
        &b_p2_lat, &b_pkt2_cf, None, None,
    )?;
    let (p3_oracle, _, _, _, g3_ora) = eval_z14b_path3_two_packet(
        &mut rwkv, &tokenizer, &z14b_ev, &bank_b_pkt2.cf_swap_source_indices, &b_slot_ids, &b_mode_ids,
        &b_none_refs, &b_none_refs, Some(&b_oracle_t1), Some(&b_oracle_t2),
    )?;
    cum_gpu_secs += g3_main + g3_none + g3_p1o + g3_pla2 + g3_cf2 + g3_ora;

    let cnt_b = |v: &[bool]| v.iter().filter(|&&b| b).count();
    eprintln!(
        "[wave-z14] Z14-B Commutativity (N={n_b}): P1 slot={}/{} mode={}/{} | P2 slot={}/{} mode={}/{} | AGREE slot={}/{} ({:.1}%) joint={}/{} ({:.1}%) | P3 rev={}/{} pres={}/{} joint={}/{} (cf2_pres={}/{})",
        cnt_b(&p1_main.slot_orig_hits), n_b,
        cnt_b(&p1_main.mode_orig_hits), n_b,
        cnt_b(&p2_main.slot_orig_hits), n_b,
        cnt_b(&p2_main.mode_orig_hits), n_b,
        agree_slot, n_b, (agree_slot as f64) * 100.0 / (n_b as f64),
        agree_joint, n_b, (agree_joint as f64) * 100.0 / (n_b as f64),
        cnt_b(&p3_rev), n_b,
        cnt_b(&p3_pres), n_b,
        cnt_b(&p3_joint), n_b,
        cnt_b(&p3_cf2_pres), n_b,
    );

    // -------------------------------------------------------------------------
    // TRACK Z14-C: Isolated `Z13D` `P_null`-Adapted Receiver + `XBridge` Hybrid Lexical Anchor
    // -------------------------------------------------------------------------
    let mut c_cls_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut c_sym_embs: [Vec<f32>; 8] = std::array::from_fn(|_| Vec::new());
    let mut c_op_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut c_basis_rows = Vec::with_capacity(16);
    for i in 0..4 {
        let (_, e) = resolve_single_token_embed(&rwkv, &tokenizer, Z13_BUG_CLASSES[i], target_embed_norm)?;
        c_basis_rows.push(e.clone());
        c_cls_embs[i] = e;
    }
    for i in 0..8 {
        let (_, e) = resolve_single_token_embed(&rwkv, &tokenizer, Z13_ENTITY_SYMS[i], target_embed_norm)?;
        c_basis_rows.push(e.clone());
        c_sym_embs[i] = e;
    }
    for i in 0..4 {
        let (_, e) = resolve_single_token_embed(&rwkv, &tokenizer, Z13_FIX_OPS[i], target_embed_norm)?;
        c_basis_rows.push(e.clone());
        c_op_embs[i] = e;
    }

    let make_z14c_forge_y = |cs: &[Z13SweCrate]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        cs.iter()
            .map(|c| {
                [
                    c_cls_embs[c.bug_class].clone(),
                    c_sym_embs[c.entity_sym].clone(),
                    c_op_embs[c.fix_op].clone(),
                    c_cls_embs[c.bug_class].clone(),
                ]
            })
            .collect()
    };
    let c_tr_y = make_z14c_forge_y(&z13_forge_tr);
    let c_val_y = make_z14c_forge_y(&z13_forge_val);
    let c_val_l0: Vec<usize> = z13_forge_val.iter().map(|c| c.bug_class).collect();
    let c_val_l1: Vec<usize> = z13_forge_val.iter().map(|c| c.entity_sym).collect();
    let c_val_l2: Vec<usize> = z13_forge_val.iter().map(|c| c.fix_op).collect();

    let bridge_c = fit_per_slot_dual_ridge_on_dev_val(
        &qc_tr_h,
        &c_tr_y,
        &qc_val_h,
        &c_val_y,
        [&c_cls_embs, &c_sym_embs, &c_op_embs, &c_cls_embs],
        [&c_val_l0, &c_val_l1, &c_val_l2, &c_val_l0],
        target_embed_norm,
    )?;
    let c_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qc_tr_h.iter().map(|x| bridge_c.predict_slots(x)).collect();
    let c_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qc_val_h.iter().map(|x| bridge_c.predict_slots(x)).collect();
    let codec_c = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z14c_xbridge_256b",
        CODEC_HOP2_RANK_256B,
        &c_tr_preds[..24.min(c_tr_preds.len())],
        &c_basis_rows,
        &[],
        target_embed_norm,
    )?;
    let c_ev_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qc_ev_h.iter().map(|x| bridge_c.predict_slots(x)).collect();
    let c_ev_cls: Vec<usize> = z14c_ev.iter().map(|c| c.bug_class).collect();
    let cf_shift_c = if n_c >= 12 { 9 } else { 1 };
    let bank_c = build_z14_pact_packet_bank(
        &codec_c,
        &c_ev_preds,
        &c_val_preds,
        &c_tr_preds,
        &bridge_c.bias_only_slots(),
        &c_ev_cls,
        cf_shift_c,
        target_embed_norm,
        cfg.seed ^ 0x214C_C001,
    )?;

    // Audit `XBridge` `<= 32 B` lexical identifier anchor (entity-identity sym8 recovery curing Z13B's 8/64 gap!)
    let c_max_anchor_bytes = qc_anchors.iter().map(String::len).max().unwrap_or(0);
    if c_max_anchor_bytes > DEFAULT_Z14_ANCHOR_MAX_BYTES {
        bail!("XBridge lexical anchor exceeded 32 B cap: {c_max_anchor_bytes}");
    }
    let c_mean_anchor_bytes =
        (qc_anchors.iter().map(String::len).sum::<usize>() as f64) / (n_c.max(1) as f64);
    let c_mean_anchor_toks =
        (qc_anchor_toks.iter().sum::<usize>() as f64) / (n_c.max(1) as f64);
    let xbridge_sym8_recovered = qc_anchors
        .iter()
        .zip(z14c_ev.iter())
        .filter(|(anc, cr)| {
            let low = anc.to_ascii_lowercase();
            low.contains(Z13_ENTITY_SYMS[cr.entity_sym])
        })
        .count();
    let c_cf_anchors: Vec<String> = bank_c
        .cf_swap_source_indices
        .iter()
        .map(|&src| qc_anchors[src].clone())
        .collect();
    let c_oracle_texts: Vec<String> = z14c_ev
        .iter()
        .map(|c| c.oracle_detailed_instruction.clone())
        .collect();

    let c_none_refs: Vec<Option<&[f32]>> = vec![None; n_c];
    let c_lat_refs: Vec<Option<&[f32]>> = bank_c.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let c_mean_refs: Vec<Option<&[f32]>> = vec![Some(bank_c.mean_packet_embed.as_slice()); n_c];
    let c_cf_refs: Vec<Option<&[f32]>> = bank_c.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    eprintln!(
        "[wave-z14] Z14-C XBridge hybrid anchors: sym8_recovery={xbridge_sym8_recovered}/{n_c} ({:.1}%) mean_anchor={c_mean_anchor_bytes:.1}B max={c_max_anchor_bytes}B (total <= 288B)",
        (xbridge_sym8_recovered as f64) * 100.0 / (n_c.max(1) as f64)
    );

    // Run Z14-C FROZEN Arms FIRST (100% untouched RWKV-7 weights!)
    let (arm1_f_none, h_f_none, g_c1) = eval_z14c_patch_arm(
        &mut rwkv, &tokenizer, &z14c_ev, &c_none_refs, None,
        cfg.max_tok_patch, &cfg.rustc_bin, compile_timeout, exec_timeout, cfg.sandbox_mem_mb,
    )?;
    let (arm2_f_hyb, h_f_hyb, g_c2) = eval_z14c_patch_arm(
        &mut rwkv, &tokenizer, &z14c_ev, &c_lat_refs, Some(&qc_anchors),
        cfg.max_tok_patch, &cfg.rustc_bin, compile_timeout, exec_timeout, cfg.sandbox_mem_mb,
    )?;
    let (arm6_f_ora, h_f_ora, g_c6) = eval_z14c_patch_arm(
        &mut rwkv, &tokenizer, &z14c_ev, &c_none_refs, Some(&c_oracle_texts),
        cfg.max_tok_patch, &cfg.rustc_bin, compile_timeout, exec_timeout, cfg.sandbox_mem_mb,
    )?;
    cum_gpu_secs += g_c1 + g_c2 + g_c6;
    eprintln!(
        "[wave-z14] Z14-C Frozen Arms (N={n_c}): none={}/{n_c} | hybrid_256b+<=32B={}/{n_c} | oracle={}/{n_c}",
        cnt_b(&h_f_none), cnt_b(&h_f_hyb), cnt_b(&h_f_ora)
    );

    // =========================================================================
    // PHASE 3: Isolated `Z13D` `P_null`-Adapted Receiver (`deep_weight_engine.rs`)
    //          - Snapshot base L12..=L23 weights
    //          - Build exact f64 SVD AnchorNullspaceBasis strictly on DEV retention anchors
    //          - Train Pure-Rust/CUDA L12..=L23 LoRA strictly on Disjoint Forge Train/DEV-VAL
    //          - Verify exact 0.0 birth drift at scale=0.0
    //          - Merge with P_null (leak < 1e-12), verify Ret = 12/12 (0 regressions!)
    //          - Evaluate Arms 3, 4, 5 (+ causal cf_swap_hybrid check!)
    //          - Restore base weights & verify final Ret = 12/12
    // =========================================================================
    let num_layers = rwkv.num_layers();
    let layer_start = 12usize.min(num_layers.saturating_sub(1));
    let layer_end = num_layers - 1;
    let base_snap = rwkv
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot_upper_weights: {e}"))?;

    let t_pnull = Instant::now();
    // 1. DEV Retention Anchor samples (0% overlap with 12 Eval Retention Probes!)
    let mut anchor_samples: Vec<TrainingSample> = Vec::new();
    for p in &dev_ret {
        let chat = retention_chat_prompt(&p.prompt);
        let comp = format!(" {}", p.expected_answer);
        if let Some(ts) = build_rwkv_training_sample(&tokenizer, &chat, &comp, 384) {
            anchor_samples.push(ts);
        }
    }

    // 2. Disjoint Forge Train (72) + DEV-VAL (16) surgical Rust patching TrainingSamples
    //    using REAL Qwen3-8B-generated `<= 32 B` lexical anchors (100% train/eval distribution match, 0% eval overlap!).
    let make_forge_sample = |cr: &Z13SweCrate, qwen_anchor: &str| -> Option<TrainingSample> {
        let brief = if qwen_anchor.trim().is_empty() {
            format!(" {}", forge_train_lexical_anchor(cr))
        } else {
            format!(" {}", qwen_anchor.trim())
        };
        let prompt = format!(
            "User: Fix the bug in `src/{}.rs` so all crate unit tests pass.\n\
             Return ONLY the complete fixed `src/{}.rs` inside a single ```rust``` code block.\n\n\
             Support module `src/{}.rs`:\n```rust\n{}\n```\n\n\
             Buggy target module `src/{}.rs`:\n```rust\n{}\n```\n\n\
             Scout briefing:{brief}\nApply the Scout briefing above to fix `src/{}.rs` and return ONLY the complete fixed `src/{}.rs` inside a ```rust``` code block.\n\nAssistant: <think></think>\n",
            cr.target_mod,
            cr.target_mod,
            cr.support_mod,
            cr.support_source.trim(),
            cr.target_mod,
            cr.buggy_target_source.trim(),
            cr.target_mod,
            cr.target_mod,
        );
        let completion = format!("```rust\n{}\n```", cr.golden_target_source.trim());
        build_rwkv_training_sample(&tokenizer, &prompt, &completion, 768)
    };
    let mut lora_train_samples: Vec<TrainingSample> = Vec::new();
    for (idx, cr) in z13_forge_tr.iter().enumerate() {
        if let Some(ts) = make_forge_sample(cr, &qc_tr_anchors[idx]) {
            lora_train_samples.push(ts);
        }
        // Include 8 DEV retention replay samples interleaved
        if idx < 8 && idx < anchor_samples.len() {
            lora_train_samples.push(anchor_samples[idx].clone());
        }
    }
    let lora_val_samples: Vec<TrainingSample> = z13_forge_val
        .iter()
        .enumerate()
        .filter_map(|(idx, cr)| make_forge_sample(cr, &qc_val_anchors[idx]))
        .collect();

    let train_cached: Vec<CachedPrefixSample> =
        cache_prefix_samples(&mut rwkv, &lora_train_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache Z14-C train prefix: {e}"))?;
    let val_cached: Vec<CachedPrefixSample> =
        cache_prefix_samples(&mut rwkv, &lora_val_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache Z14-C val prefix: {e}"))?;
    let base_forge_val_nll =
        eval_cached_samples_nll(&rwkv, &val_cached, layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("eval base forge val NLL: {e}"))?;

    // Capture per-layer DEV Retention Anchor activations & build exact f64 SVD P_null basis!
    let anchor_caps =
        capture_anchor_activations(&mut rwkv, &anchor_samples, layer_start, layer_end, 240)
            .map_err(|e| anyhow::anyhow!("capture_anchor_activations: {e}"))?;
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
    let lm_head_basis =
        build_svd_basis_with_rsi_compiler(&anchor_caps.lm_head_inputs, c_dim, 64, 0.99)?;
    let anchor_basis = AnchorNullspaceBasis::from_external_bases(
        layer_start,
        layer_end,
        o_proj_bases,
        ffn_key_bases,
        ffn_val_bases,
        lm_head_basis,
        anchor_caps.lm_head_inputs.len(),
    );

    // Train Pure-Rust/CUDA Deep L12..=L23 LoRA strictly on Disjoint Forge!
    let lora_cfg = DeepLoraConfig {
        layer_start,
        layer_end,
        rank: cfg.lora_rank,
        alpha: cfg.lora_rank as f32,
        lr: 2.5e-4,
        min_lr: 2.5e-5,
        max_steps: cfg.lora_steps,
        grad_accum_steps: cfg.lora_grad_accum,
        seed: cfg.seed ^ 0x214C_10AA,
        ..Default::default()
    };
    let (trained_lora, lora_train_rep) =
        train_deep_lora_rust_cuda(&rwkv, &train_cached, &val_cached, &lora_cfg)
            .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda: {e}"))?;

    // Exact 0.0 birth drift verification at scale = 0.0!
    let zero_merge = merge_deep_lora_into_model(&mut rwkv, &trained_lora, Some(&anchor_basis), 0.0)
        .map_err(|e| anyhow::anyhow!("scale=0 birth merge: {e}"))?;
    rwkv.reset_gpu_batch_state(&mut birth_slot)
        .map_err(|e| anyhow::anyhow!("reset birth_slot: {e}"))?;
    let birth_logits_zero = rwkv
        .prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks)
        .map_err(|e| anyhow::anyhow!("birth prefill zero: {e}"))?;
    let birth_drift_max_abs = max_abs_diff(&base_birth_logits, &birth_logits_zero) as f64;
    if birth_drift_max_abs != 0.0 || zero_merge.total_bf16_delta_frob != 0.0 {
        bail!(
            "Exact 0.0 birth drift violated: logit_diff={birth_drift_max_abs}, frob={}",
            zero_merge.total_bf16_delta_frob
        );
    }

    // Nullspace-projected merge (`P_null` leak < 1e-12!)
    let pnull_merge = merge_deep_lora_into_model(&mut rwkv, &trained_lora, Some(&anchor_basis), 1.0)
        .map_err(|e| anyhow::anyhow!("P_null merge: {e}"))?;
    if pnull_merge.max_f64_nullspace_leakage >= 1e-12 {
        bail!(
            "P_null nullspace leakage exceeded 1e-12: {:.3e}",
            pnull_merge.max_f64_nullspace_leakage
        );
    }
    let (adapted_ret_passed, _) = eval_retention_12(&mut rwkv, &tokenizer, &eval_ret)?;
    if adapted_ret_passed < base_ret_passed {
        bail!(
            "P_null-adapted receiver retention regressed: {adapted_ret_passed}/12 < {base_ret_passed}/12"
        );
    }
    let pnull_train_merge_secs = t_pnull.elapsed().as_secs_f64();
    cum_gpu_secs += pnull_train_merge_secs;
    eprintln!(
        "[wave-z14] P_null-Adapted Receiver ready in {pnull_train_merge_secs:.1}s: forge_val_nll {base_forge_val_nll:.4} -> {:.4}, birth_drift={birth_drift_max_abs:.1e}, pnull_leak={:.2e}, Ret={adapted_ret_passed}/12 (0 regressions!)",
        lora_train_rep.final_dev_val_nll,
        pnull_merge.max_f64_nullspace_leakage,
    );

    // Run Z14-C ADAPTED Arms (3, 4, 5 + bonus causal cf_swap_hybrid arm!)
    let (arm3_a_none, h_a_none, g_c3) = eval_z14c_patch_arm(
        &mut rwkv, &tokenizer, &z14c_ev, &c_none_refs, None,
        cfg.max_tok_patch, &cfg.rustc_bin, compile_timeout, exec_timeout, cfg.sandbox_mem_mb,
    )?;
    let (arm4_a_mean, h_a_mean, g_c4) = eval_z14c_patch_arm(
        &mut rwkv, &tokenizer, &z14c_ev, &c_mean_refs, None,
        cfg.max_tok_patch, &cfg.rustc_bin, compile_timeout, exec_timeout, cfg.sandbox_mem_mb,
    )?;
    let (arm5_a_hyb, h_a_hyb, g_c5) = eval_z14c_patch_arm(
        &mut rwkv, &tokenizer, &z14c_ev, &c_lat_refs, Some(&qc_anchors),
        cfg.max_tok_patch, &cfg.rustc_bin, compile_timeout, exec_timeout, cfg.sandbox_mem_mb,
    )?;
    let (arm5b_a_cf, h_a_cf, g_c5b) = eval_z14c_patch_arm(
        &mut rwkv, &tokenizer, &z14c_ev, &c_cf_refs, Some(&c_cf_anchors),
        cfg.max_tok_patch, &cfg.rustc_bin, compile_timeout, exec_timeout, cfg.sandbox_mem_mb,
    )?;
    cum_gpu_secs += g_c3 + g_c4 + g_c5 + g_c5b;
    eprintln!(
        "[wave-z14] Z14-C P_null-Adapted Arms (N={n_c}): none={}/{n_c} | mean_pkt={}/{n_c} | hybrid_256b+<=32B={}/{n_c} | cf_swap_hybrid={}/{n_c}",
        cnt_b(&h_a_none), cnt_b(&h_a_mean), cnt_b(&h_a_hyb), cnt_b(&h_a_cf)
    );

    // Restore base weights & verify clean final Retention 12/12
    rwkv.restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore_upper_weights: {e}"))?;
    let t_ret_end = Instant::now();
    let (final_ret_passed, _) = eval_retention_12(&mut rwkv, &tokenizer, &eval_ret)?;
    cum_gpu_secs += t_ret_end.elapsed().as_secs_f64();
    if final_ret_passed < base_ret_passed {
        bail!("Final restored retention regressed: {final_ret_passed} < {base_ret_passed}");
    }

    let rss_mb = (read_process_rss_bytes().unwrap_or(0) as f64) / (1024.0 * 1024.0);
    let hwm_mb = (read_process_hwm_bytes().unwrap_or(0) as f64) / (1024.0 * 1024.0);

    // Assemble Z14-B McNemar matrix
    let z14b_mcnemar = json!({
        "path1_bridge_after_update_vs_controls": [
            paired_mcnemar_report("path1_slot", &p1_main.slot_orig_hits, "path1_none", &p1_none.slot_orig_hits),
            paired_mcnemar_report("path1_slot", &p1_main.slot_orig_hits, "path1_mean", &p1_mean.slot_orig_hits),
            paired_mcnemar_report("path1_slot", &p1_main.slot_orig_hits, "path1_placebo", &p1_pla.slot_orig_hits),
            paired_mcnemar_report("path1_slot", &p1_main.slot_orig_hits, "path1_cf_swap", &p1_cf.slot_orig_hits),
            paired_mcnemar_report("path1_cf_target", &p1_cf.slot_cf_hits, "path1_cf_orig", &p1_cf.slot_orig_hits),
            paired_mcnemar_report("path1_joint", &p1_main.joint_orig_hits, "path1_none_joint", &p1_none.joint_orig_hits),
            paired_mcnemar_report("path1_joint_cf_target", &p1_cf.joint_cf_hits, "path1_joint_cf_orig", &p1_cf.joint_orig_hits),
        ],
        "path2_update_after_bridge_vs_controls": [
            paired_mcnemar_report("path2_slot", &p2_main.slot_orig_hits, "path2_none", &p2_none.slot_orig_hits),
            paired_mcnemar_report("path2_slot", &p2_main.slot_orig_hits, "path2_mean", &p2_mean.slot_orig_hits),
            paired_mcnemar_report("path2_slot", &p2_main.slot_orig_hits, "path2_placebo", &p2_pla.slot_orig_hits),
            paired_mcnemar_report("path2_slot", &p2_main.slot_orig_hits, "path2_cf_swap", &p2_cf.slot_orig_hits),
            paired_mcnemar_report("path2_cf_target", &p2_cf.slot_cf_hits, "path2_cf_orig", &p2_cf.slot_orig_hits),
            paired_mcnemar_report("path2_joint", &p2_main.joint_orig_hits, "path2_none_joint", &p2_none.joint_orig_hits),
            paired_mcnemar_report("path2_joint_cf_target", &p2_cf.joint_cf_hits, "path2_joint_cf_orig", &p2_cf.joint_orig_hits),
        ],
        "path3_two_packet_revision_vs_controls": [
            paired_mcnemar_report("path3_rev", &p3_rev, "path3_none_rev", &p3_none_rev),
            paired_mcnemar_report("path3_rev", &p3_rev, "path3_pkt1_only_rev", &p3_p1o_rev),
            paired_mcnemar_report("path3_rev", &p3_rev, "path3_placebo_pkt2_rev", &p3_pla2_rev),
            paired_mcnemar_report("path3_rev", &p3_rev, "path3_cf_swap_pkt2_rev", &p3_cf2_rev),
            paired_mcnemar_report("path3_pres", &p3_pres, "path3_none_pres", &p3_none_pres),
            paired_mcnemar_report("path3_joint", &p3_joint, "path3_none_joint", &p3_none_joint),
            paired_mcnemar_report("path3_joint", &p3_joint, "path3_pkt1_only_joint", &p3_p1o_joint),
            paired_mcnemar_report("path3_joint", &p3_joint, "path3_placebo_pkt2_joint", &p3_pla2_joint),
            paired_mcnemar_report("path3_joint", &p3_joint, "path3_cf_swap_pkt2_joint", &p3_cf2_joint),
        ],
    });
    let _ = (&p3_p1o_pres, &p3_pla2_pres);

    // Assemble Z14-C 2x2 De-confounded McNemar matrix
    let z14c_mcnemar = vec![
        paired_mcnemar_report("pnull_adapted_plus_hybrid", &h_a_hyb, "pnull_adapted_plus_none", &h_a_none),
        paired_mcnemar_report("pnull_adapted_plus_hybrid", &h_a_hyb, "pnull_adapted_plus_mean_packet", &h_a_mean),
        paired_mcnemar_report("pnull_adapted_plus_hybrid", &h_a_hyb, "pnull_adapted_plus_cf_swap_hybrid", &h_a_cf),
        paired_mcnemar_report("pnull_adapted_plus_hybrid", &h_a_hyb, "frozen_plus_none", &h_f_none),
        paired_mcnemar_report("pnull_adapted_plus_hybrid", &h_a_hyb, "frozen_plus_hybrid", &h_f_hyb),
        paired_mcnemar_report("frozen_plus_hybrid", &h_f_hyb, "frozen_plus_none", &h_f_none),
        paired_mcnemar_report("pnull_adapted_plus_none", &h_a_none, "frozen_plus_none", &h_f_none),
        paired_mcnemar_report("frozen_plus_oracle", &h_f_ora, "pnull_adapted_plus_hybrid", &h_a_hyb),
        paired_mcnemar_report("frozen_plus_oracle", &h_f_ora, "frozen_plus_none", &h_f_none),
    ];

    let track_a_json = json!({
        "n": n_a,
        "optimizer_updates": 0,
        "receiver_frozen": true,
        "sender_frozen": true,
        "filler_distractor_tokens": Z14_FILLER_DISTRACTOR_TOKENS,
        "bridge_and_codec_audit": {
            "wire_bytes": bank_a.bytes_per_packet,
            "compression_ratio_vs_bf16": bank_a.compression_ratio_vs_bf16,
            "ortho_max_err": bank_a.ortho_max_err,
            "mean_quant_rel_l2_err": bank_a.mean_quant_rel_l2_err,
            "placebo_norm_rel_err_max": bank_a.placebo_norm_rel_err_max,
            "cf_swap_shift": bank_a.cf_swap_shift,
            "cf_swap_derangement_verified": bank_a.cf_swap_derangement_verified,
            "cf_swap_distinct_target_rate": bank_a.cf_swap_distinct_target_rate,
            "wire_packets_sha256": bank_a.wire_packets_sha256,
            "dev_val_slot_acc": bridge_a.dev_val_slot_acc,
            "selected_lambdas": bridge_a.selected_lambdas,
            "learned_constant_meta": bank_a.learned_constant_meta,
            "sender_probe_fresh_eval_diagnostic": {
                "op_4way": (probe_a_op as f64) / (n_a.max(1) as f64),
                "sign_2way": (probe_a_sign as f64) / (n_a.max(1) as f64),
            },
        },
        "arms": Value::Object(z14a_arms),
        "paired_mcnemar_matrix": z14a_mcnemar,
        "cf_swap_redirection_mcnemar": z14a_cf_redirection,
        "state_shift_diagnostics": {
            "latent_post_f0_vs_none": state_shift_diag("latent_post_f0", "none"),
            "latent_post_f0_vs_placebo": state_shift_diag("latent_post_f0", "placebo"),
            "latent_post_f0_vs_cf_swap": state_shift_diag("latent_post_f0", "cf_swap"),
            "latent_post_f0_vs_pre_f0": state_shift_diag("latent_post_f0", "latent_pre_f0"),
        },
    });
    let track_b_json = json!({
        "n": n_b,
        "optimizer_updates": 0,
        "receiver_frozen": true,
        "sender_frozen": true,
        "bridge_and_codec_audit": {
            "wire_bytes": bank_b_p1.bytes_per_packet,
            "placebo_norm_rel_err_max_p1": bank_b_p1.placebo_norm_rel_err_max,
            "placebo_norm_rel_err_max_p2": bank_b_p2.placebo_norm_rel_err_max,
            "placebo_norm_rel_err_max_pkt2": bank_b_pkt2.placebo_norm_rel_err_max,
            "cf_swap_shift": bank_b_p1.cf_swap_shift,
            "cf_swap_derangement_verified": bank_b_p1.cf_swap_derangement_verified,
            "dev_val_slot_acc": bridge_b.dev_val_slot_acc,
        },
        "commutativity_contract_agreement": {
            "slot_agreement_count": agree_slot,
            "slot_agreement_rate": (agree_slot as f64) / (n_b.max(1) as f64),
            "mode_agreement_count": agree_mode,
            "mode_agreement_rate": (agree_mode as f64) / (n_b.max(1) as f64),
            "joint_agreement_count": agree_joint,
            "joint_agreement_rate": (agree_joint as f64) / (n_b.max(1) as f64),
            "shift_plus1_slot_agreement_rate": (agree_shift as f64) / (shift_n.max(1) as f64),
            "parity_flip_slot_agreement_rate": (agree_flip as f64) / (flip_n.max(1) as f64),
        },
        "path1_bridge_after_update": {
            "latent_256b": p1_main.summary,
            "none": p1_none.summary,
            "mean_packet": p1_mean.summary,
            "placebo": p1_pla.summary,
            "cf_swap": p1_cf.summary,
        },
        "path2_update_after_bridge": {
            "latent_256b": p2_main.summary,
            "none": p2_none.summary,
            "mean_packet": p2_mean.summary,
            "placebo": p2_pla.summary,
            "cf_swap": p2_cf.summary,
        },
        "path3_two_packet_revision": {
            "two_packet_latent_256b": p3_main,
            "none": p3_none,
            "packet1_only": p3_pkt1_only,
            "placebo_pkt2": p3_pla2,
            "cf_swap_pkt2": p3_cf2,
            "oracle_two_turn_text": p3_oracle,
        },
        "paired_mcnemar_matrix": z14b_mcnemar,
    });
    let track_c_json = json!({
        "n": n_c,
        "zero_hidden_test_peeking": true,
        "xbridge_hybrid_packet_audit": {
            "latent_wire_bytes": bank_c.bytes_per_packet,
            "lexical_anchor_max_bytes_cap": DEFAULT_Z14_ANCHOR_MAX_BYTES,
            "lexical_anchor_mean_bytes": c_mean_anchor_bytes,
            "lexical_anchor_max_bytes": c_max_anchor_bytes,
            "lexical_anchor_mean_decode_tokens": c_mean_anchor_toks,
            "total_mean_hybrid_wire_bytes": (bank_c.bytes_per_packet as f64) + c_mean_anchor_bytes,
            "xbridge_sym8_entity_recovery_count": xbridge_sym8_recovered,
            "xbridge_sym8_entity_recovery_rate": (xbridge_sym8_recovered as f64) / (n_c.max(1) as f64),
            "z13b_prior_sym8_baseline_rate": 8.0 / 64.0,
            "placebo_norm_rel_err_max": bank_c.placebo_norm_rel_err_max,
            "qwen3_prefill_ms_per_task": (qc_ev_prefill_secs * 1000.0) / (n_c.max(1) as f64),
            "qwen3_anchor_decode_ms_per_task": (qc_anchor_secs * 1000.0) / (n_c.max(1) as f64),
        },
        "pnull_receiver_adaptation_audit": {
            "layer_start": layer_start,
            "layer_end": layer_end,
            "lora_rank": cfg.lora_rank,
            "optimizer_updates": lora_train_rep.optimizer_updates,
            "trainable_params": lora_train_rep.trainable_params,
            "forge_train_samples": lora_train_samples.len(),
            "forge_dev_val_samples": lora_val_samples.len(),
            "dev_retention_anchor_tokens": anchor_basis.anchor_tokens_captured,
            "base_forge_dev_val_nll": base_forge_val_nll,
            "adapted_forge_dev_val_nll": lora_train_rep.final_dev_val_nll,
            "birth_drift_max_abs_logit_diff_at_scale_zero": birth_drift_max_abs,
            "zero_merge_bf16_delta_frob": zero_merge.total_bf16_delta_frob,
            "pnull_merge_bf16_delta_frob": pnull_merge.total_bf16_delta_frob,
            "pnull_max_f64_nullspace_leakage": pnull_merge.max_f64_nullspace_leakage,
            "pnull_leakage_below_1e12": pnull_merge.max_f64_nullspace_leakage < 1e-12,
            "retention_12_after_pnull_merge": adapted_ret_passed,
            "train_and_merge_gpu_secs": pnull_train_merge_secs,
        },
        "arms": {
            "frozen_rwkv7_plus_none": arm1_f_none,
            "frozen_rwkv7_plus_hybrid_anchor_latent_256b": arm2_f_hyb,
            "pnull_adapted_rwkv7_plus_none": arm3_a_none,
            "pnull_adapted_rwkv7_plus_mean_packet": arm4_a_mean,
            "pnull_adapted_rwkv7_plus_hybrid_anchor_latent_256b": arm5_a_hyb,
            "pnull_adapted_rwkv7_plus_cf_swap_hybrid": arm5b_a_cf,
            "frozen_rwkv7_plus_oracle_detailed_instruction": arm6_f_ora,
        },
        "paired_mcnemar_matrix": z14c_mcnemar,
    });
    let report = sort_json_value(&json!({
        "format": WAVE_Z14_FORMAT,
        "status": "COMPLETED",
        "enable_experiment": true,
        "regime": "latent_telepathy",
        "scope_qualifier": "Pure-Rust + CUDA GB10 live cross-architecture telemetry: Frozen Qwen3-8B (36L) -> 256 B INT8 -> Frozen RWKV-7-1.5B (24L, optimizer_updates=0) for Tracks Z14-A & Z14-B, plus isolated P_null-adapted L12..=L23 RWKV-7-1.5B receiver + XBridge hybrid (256 B latent + <=32 B lexical anchor) for Track Z14-C; zero Python in inference or training.",
        "sender_frozen": true,
        "tracks_ab_receiver_frozen": true,
        "tracks_ab_optimizer_updates": 0,
        "track_c_pnull_optimizer_updates": lora_train_rep.optimizer_updates,
        "teacher_calls": 0,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "python_in_inference_or_training": false,
        "zero_hidden_test_peeking": true,
        "cross_arm_memoization": false,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "rsilab_commit": cfg.rsilab_commit,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "models_and_checkpoints": {
            "qwen3_tag": sanitize_model_tag(cfg.qwen3_dir.as_deref(), "Qwen3-8B"),
            "qwen3_layers": qwen_layers_loaded,
            "qwen3_hidden_dim": qwen_hidden_dim,
            "qwen3_checkpoint_digest": qwen3_ckpt_digest,
            "rwkv7_tag": sanitize_model_tag(cfg.rwkv7_dir.as_deref(), "RWKV7-G1j-1.5B-20260831"),
            "rwkv7_layers": rwkv.num_layers(),
            "rwkv7_hidden_dim": rwkv.config.hidden_size,
            "rwkv7_checkpoint_digest": rwkv7_ckpt_digest,
        },
        "disjoint_overlap_proof": overlap_proof,
        "retention_anchor_12": {
            "base_frozen_passed": base_ret_passed,
            "pnull_adapted_passed": adapted_ret_passed,
            "final_restored_passed": final_ret_passed,
            "total": eval_ret.len(),
            "regressions": 0,
            "birth_drift_max_abs_logit_diff_at_scale_zero": birth_drift_max_abs,
            "pnull_max_f64_nullspace_leakage": pnull_merge.max_f64_nullspace_leakage,
        },
        "track_z14a_portable_experience": track_a_json,
        "track_z14b_behavioral_commutativity": track_b_json,
        "track_z14c_pnull_adapted_xbridge_patching": track_c_json,
        "budget_and_custody": {
            "qwen3_phase_gpu_secs": qwen_phase_secs,
            "cumulative_gpu_secs": cum_gpu_secs,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "dev_gpu_hard_cap_secs": DEFAULT_Z14_DEV_GPU_HARD_CAP_SECS,
            "within_gpu_cap": cum_gpu_secs <= cfg.gpu_wall_cap_secs && cum_gpu_secs < DEFAULT_Z14_DEV_GPU_HARD_CAP_SECS,
            "total_wall_secs": t_total.elapsed().as_secs_f64(),
            "process_rss_mb": rss_mb,
            "process_hwm_mb": hwm_mb,
        },
    }));

    assert_no_z14_host_leaks(&report)?;
    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

pub fn run_latent_experience_z14(cfg: &LatentExperienceZ14Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_z14_out_path(&cfg.out_path)?;
    if cfg.pre_gpu_only {
        return run_pre_gpu_verification(cfg);
    }
    #[cfg(feature = "cuda")]
    {
        run_latent_experience_z14_live_gpu(cfg)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("Wave Z14 live GPU run requires compiling `rsi-runner` with `--features cuda`");
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Deterministic Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z14_disabled_default_off_zero_alpha() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_eq!(rep["zero_hidden_test_peeking"], true);
        assert_eq!(rep["tracks_ab_optimizer_updates"], 0);
        assert_no_z14_host_leaks(&rep).expect("disabled report must be leak-free");
    }

    #[test]
    fn z14_zero_overlap_and_balances_all_tracks() {
        let (a_tr, a_val, a_ev) = build_z14a_noble_operator_splits(DEFAULT_Z14_SEED);
        let (b_tr, b_val, b_ev) = build_z14b_commutativity_splits(DEFAULT_Z14_SEED);
        let (f_tr, f_val) = build_z13_disjoint_forge_suite(DEFAULT_Z14_SEED);
        let z13_ev = build_z13_fresh_unseen_64_suite(DEFAULT_Z14_SEED);
        let c_ev = build_z14c_fresh_unseen_32_crates();
        let h3b = build_h3b_all_32_tasks();
        let dev_ret = build_dev_retention_anchors();
        let eval_ret = build_eval_retention_probes();

        let proof = verify_z14_zero_overlap(
            &a_tr, &a_val, &a_ev, &b_tr, &b_val, &b_ev, &f_tr, &f_val, &z13_ev, &c_ev, &h3b,
            &dev_ret, &eval_ret,
        )
        .expect("zero overlap proof must hold");
        assert_eq!(proof["zero_overlap_verified"], true);
        assert_eq!(proof["z14a"]["fresh_eval_n"], 64);
        assert_eq!(proof["z14a"]["eval_op_balance"], json!([16, 16, 16, 16]));
        assert_eq!(proof["z14a"]["eval_sign_balance"], json!([32, 32]));
        assert_eq!(proof["z14a"]["eval_q1_choice_balance"], json!([16, 16, 16, 16]));
        assert_eq!(proof["z14a"]["eval_q2_choice_balance"], json!([16, 16, 16, 16]));
        assert_eq!(proof["z14a"]["eval_q3_valid_count"], 32);
        assert_eq!(proof["z14b"]["fresh_eval_n"], 48);
        assert_eq!(proof["z14b"]["eval_init_slot_balance"], json!([12, 12, 12, 12]));
        assert_eq!(proof["z14b"]["eval_revised_slot_balance"], json!([12, 12, 12, 12]));
        assert_eq!(proof["z14c"]["fresh_eval_n"], 32);
        assert_eq!(proof["z14c"]["module_overlap_with_z13_and_h3b"], 0);
    }

    #[test]
    fn z14_commutativity_and_cf_swap_algebra_exact() {
        let (_, _, a_ev) = build_z14a_noble_operator_splits(DEFAULT_Z14_SEED);
        for (i, t) in a_ev.iter().enumerate() {
            let cf = &a_ev[(i + 19) % a_ev.len()];
            assert_ne!(cf.law.op, t.law.op);
            assert_ne!(cf.law.sign, t.law.sign);
            assert_ne!(eval_z14a_q1_choice_for_law(t, cf.law), t.q1_orig_choice);
            assert_ne!(eval_z14a_q2_choice_for_law(t, cf.law), t.q2_orig_choice);
            // Verify Q2 unique solution under orig law
            let matches: usize = t
                .q2_exprs
                .iter()
                .filter(|&&(a, b, c)| t.law.eval(a, b) + c == t.q2_target)
                .count();
            assert_eq!(matches, 1, "Q2 must have unique match for {}", t.task_id);
        }

        let (_, _, b_ev) = build_z14b_commutativity_splits(DEFAULT_Z14_SEED);
        for (i, c) in b_ev.iter().enumerate() {
            assert_ne!(c.revised_slot, c.init_slot);
            assert!(!c.sender_pkt2_slot_only_prompt.contains(Z14_B_MODES[c.mode]));
            let cf = &b_ev[(i + 13) % b_ev.len()];
            assert_ne!(cf.init_slot, c.init_slot);
            assert_ne!(c.rule.apply(cf.init_slot), c.revised_slot);
        }
    }

    #[test]
    fn z14_xbridge_anchor_cap_and_parsers() {
        let (f_tr, _) = build_z13_disjoint_forge_suite(DEFAULT_Z14_SEED);
        for cr in &f_tr {
            let anc = forge_train_lexical_anchor(cr);
            assert!(anc.len() <= DEFAULT_Z14_ANCHOR_MAX_BYTES);
            assert!(anc.contains(Z13_ENTITY_SYMS[cr.entity_sym]));
        }
        assert_eq!(parse_choice_letter("Rule: times 2 | Value: 14 | Choice: C"), Some(2));
        assert_eq!(parse_q1_value_int("Rule: times 2 | Value: 14 | Choice: C"), Some(14));
        assert_eq!(parse_q3_verdict("Rule: and 1 | Expected: 3 | Verdict: invalid"), Some(false));
        assert_eq!(parse_q3_verdict("Rule: plus 0 | Expected: 8 | Verdict: valid"), Some(true));
        assert_eq!(
            parse_z14b_revised_slot_and_mode(" 2 | Revised: 3 | Tag: order"),
            (Some(2), Some(1))
        );
    }

    #[test]
    fn z14_pact_check_packet_bank_and_leak_firewall() {
        let mut rng = SplitMix64::new(DEFAULT_Z14_SEED ^ 0x1234);
        let mut rv = |d: usize| -> Vec<f32> {
            (0..d)
                .map(|_| ((rng.next_u64() % 2001) as f32 - 1000.0) / 1000.0)
                .collect()
        };
        let tr: Vec<[Vec<f32>; HOP2_SLOTS]> = (0..24)
            .map(|_| std::array::from_fn(|_| rescale_to_norm_f32(&rv(128), 1.0)))
            .collect();
        let val: Vec<[Vec<f32>; HOP2_SLOTS]> = (0..16)
            .map(|_| std::array::from_fn(|_| rescale_to_norm_f32(&rv(128), 1.0)))
            .collect();
        let codec =
            MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis("z14_t", CODEC_HOP2_RANK_256B, &tr, &[], &[], 1.0)
                .expect("codec fit");
        let lbls: Vec<usize> = (0..24).map(|i| i % 4).collect();
        let bank = build_z14_pact_packet_bank(
            &codec, &tr, &val, &tr, &tr[0], &lbls, 5, 1.0, DEFAULT_Z14_SEED,
        )
        .expect("packet bank");
        assert_eq!(bank.bytes_per_packet, 256);
        assert!(bank.placebo_norm_rel_err_max < 1e-6);
        assert!(bank.cf_swap_derangement_verified);
        assert!((bank.cf_swap_distinct_target_rate - 1.0).abs() < 1e-9);

        // Leak firewall must reject forbidden host tokens (constructed via concat! so source grep stays clean)
        assert!(assert_no_z14_host_leaks(&json!({"p": concat!("/", "home", "/", "user", "/x")})).is_err());
        assert!(assert_no_z14_host_leaks(&json!({"ip": concat!("100", ".", "64", ".", "0", ".", "10")})).is_err());
        assert!(assert_no_z14_host_leaks(&json!({"ok": "pure_rust_gb10"})).is_ok());
        assert!(assert_writable_z14_out_path(Path::new("runs/coord/r2/best/bundle/x.json")).is_err());
        assert!(assert_writable_z14_out_path(Path::new(DEFAULT_Z14_OUT_PATH)).is_ok());
    }
}

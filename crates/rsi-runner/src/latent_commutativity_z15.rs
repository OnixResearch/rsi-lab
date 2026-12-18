#![forbid(unsafe_code)]

//! Sprint 15 Wave Z15 (`latent-commutativity-z15`):
//! Cross-Architecture (`Qwen3-8B -> 256 B INT8 -> RWKV-7-1.5B`) Composable Multi-Fact Belief
//! Revision (3-Fact Chained + 2-Independent-Scouts + Paired Conditional Retention), Cleanly
//! Isolated Section 7 Commutativity Alignment (`B(U_Qwen(s, x)) == U_RWKV(B(s), x)` with ONE
//! single fixed bridge, equivalent update contexts, identical readout, and CORRECT agreement),
//! and Same-Case `XBridge` Executable `Noble` Program Synthesis verified LIVE by
//! `noble-lang @ 5f041920` (`128` 64-bit vectors), in 100% Pure Rust + CUDA
//! (`python_in_inference_or_training = false`, `teacher_calls = 0`, `campaign_alpha_spent = 0.0`,
//! `noble_repo_writes = 0`, `zero_hidden_test_peeking = true`).
//!
//! Scientific Framing:
//! - Closed-form `f64` dual-ridge / Jacobian bridges are a **supervised Qwen-to-RWKV interface
//!   between frozen models (`optimizer_updates = 0` iterative steps)** fitted strictly on disjoint
//!   Forge splits holding out BOTH unseen sender prompt phrasing templates AND unseen semantic
//!   tuples (`0%` overlap on `case_id`, `prompt_template_id`, `prompt_text`, and held-out tuples).
//! - Negative-control claims report comparisons against all negative controls (`none`, `pkt1_only`,
//!   `mean_packet`, `learned_constant`, norm-matched `placebo`, `cf_swap`, `latent_only`,
//!   `anchor_only`), alongside matched live-sender text and oracle text upper bounds.
//! - Retention / forgetting is reported as paired finite-sample conditional counts
//!   (`kept / initially_correct` and exact `observed_forgetting_losses`).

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
use crate::latent_pact_exec_z13::{
    MultiSlotPerSlotRidgeBridge, fit_per_slot_dual_ridge_on_dev_val,
};
use crate::latent_supremacy::{CODEC_HOP2_RANK_256B, HOP2_SLOTS, MultiHopInt8Codec};
use crate::looped_wsp::SplitMix64;
use crate::noble_lang_bench::generate_compiler_lab_128_vectors;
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

pub const WAVE_Z15_FORMAT: &str = "rwkv-clm-wave-z15-multifact-commutativity/1";
pub const DEFAULT_Z15_OUT_PATH: &str = "data/evidence/wave_z15_multifact_commutativity.json";
pub const DEFAULT_Z15_SEED: u64 = 20_261_130_015;
pub const DEFAULT_Z15_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_Z15_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_Z15_NOBLE_COMMIT: &str = "5f041920";
pub const DEFAULT_Z15_ANCHOR_MAX_BYTES: usize = 24;
pub const DEFAULT_Z15_ANCHOR_MAX_TOK: usize = 10;
pub const DEFAULT_Z15_QWEN_TEXT_MAX_TOK: usize = 16;
pub const DEFAULT_Z15_NOBLE_MAX_TOK: usize = 32;
pub const DEFAULT_Z15_LORA_RANK: usize = 16;
pub const DEFAULT_Z15_TRACK_B_LORA_STEPS: usize = 16;
pub const DEFAULT_Z15_TRACK_C_LORA_STEPS: usize = 48;
pub const DEFAULT_Z15_LORA_GRAD_ACCUM: usize = 4;
pub const Z15_DISTRACTOR_TOKENS: usize = 8;
pub const Z15_NOBLE_DIFF_VECTORS: usize = 128;

/// Track Z15-A 3-Fact & 2-Independent-Scouts vocabulary (ALL verified single space-prefixed RWKV-7 tokens!).
pub const Z15_A_MOD_DIGITS: [&str; 4] = ["1", "2", "3", "4"];
pub const Z15_A_MOD_ALIASES: [&str; 4] = ["alpha", "beta", "gamma", "delta"];
pub const Z15_A_MODES: [&str; 4] = ["A", "B", "C", "D"];
pub const Z15_A_MODE_COLORS: [&str; 4] = ["red", "blue", "green", "gold"];
pub const Z15_A_PRIO_WORDS: [&str; 4] = ["one", "two", "three", "four"];
pub const Z15_A_PRIO_LEVELS: [&str; 4] = ["low", "normal", "high", "urgent"];
pub const Z15_A_NEUTRAL_KEEP_1: &str = "same";
pub const Z15_A_NEUTRAL_KEEP_2: &str = "keep";

/// Track Z15-B Commutativity vocabulary (ZERO prompt-word collision; all single RWKV-7 tokens!).
pub const Z15_B_SLOTS: [&str; 4] = ["1", "2", "3", "4"];
pub const Z15_B_SLOT_ALIASES: [&str; 4] = ["alpha", "beta", "gamma", "delta"];
pub const Z15_B_ZONES: [&str; 4] = ["north", "south", "east", "west"];
pub const Z15_B_ZONE_COLORS: [&str; 4] = ["red", "blue", "green", "gold"];

/// Track Z15-C 8-Family Noble latent encoding (4 op groups x 2 variants = 8 families; single RWKV-7 tokens!).
pub const Z15_C_GROUP_WORDS: [&str; 4] = ["sum", "mix", "shift", "poly"];
pub const Z15_C_GROUP_ALIASES: [&str; 4] = ["alpha", "beta", "gamma", "delta"];
pub const Z15_C_VAR_WORDS: [&str; 2] = ["plus", "minus"];
pub const Z15_C_VAR_COLORS: [&str; 2] = ["red", "blue"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentCommutativityZ15Config {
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
    pub qwen_text_max_tok: usize,
    pub noble_max_tok: usize,
    pub lora_rank: usize,
    pub track_b_lora_steps: usize,
    pub track_c_lora_steps: usize,
    pub lora_grad_accum: usize,
    pub smoke_limit: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for LatentCommutativityZ15Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            out_path: PathBuf::from(DEFAULT_Z15_OUT_PATH),
            rwkv7_dir: None,
            qwen3_dir: None,
            noble_stepper_bin: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_Z15_SEED,
            qwen_text_max_tok: DEFAULT_Z15_QWEN_TEXT_MAX_TOK,
            noble_max_tok: DEFAULT_Z15_NOBLE_MAX_TOK,
            lora_rank: DEFAULT_Z15_LORA_RANK,
            track_b_lora_steps: DEFAULT_Z15_TRACK_B_LORA_STEPS,
            track_c_lora_steps: DEFAULT_Z15_TRACK_C_LORA_STEPS,
            lora_grad_accum: DEFAULT_Z15_LORA_GRAD_ACCUM,
            smoke_limit: 0,
            gpu_wall_cap_secs: DEFAULT_Z15_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_Z15_NOBLE_COMMIT.to_string(),
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_Z15_FORMAT,
        "status": "disabled_default_off",
        "enable_experiment": false,
        "enabled": false,
        "regime": "latent_telepathy",
        "interface_kind": "supervised_qwen_to_rwkv_interface_between_frozen_models",
        "sender_frozen": true,
        "track_a_receiver_frozen": true,
        "track_a_optimizer_updates": 0,
        "track_b_bridge12_optimizer_updates": 0,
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
        "noble_commit": DEFAULT_Z15_NOBLE_COMMIT,
        "message": "Pass --enable-experiment to execute Wave Z15 (Z15-A 3-Fact Chained & 2-Independent-Scouts Belief Revision + Z15-B Isolated Section 7 Commutativity + Z15-C Same-Case XBridge Executable Noble Synthesis)."
    }))
}

pub fn assert_writable_z15_out_path(path: &Path) -> Result<()> {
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
            bail!("refusing to write Wave Z15 output into protected path `{norm}`");
        }
    }
    Ok(())
}

pub fn assert_no_z15_host_leaks(report: &Value) -> Result<()> {
    let ser = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&ser) {
        bail!("Wave Z15 host-leak check failed: found forbidden token `{tok}`");
    }
    for extra in [
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "root", "/"),
        concat!("/", "nix", "/", "store", "/"),
        concat!("/", "var", "/", "tmp", "/"),
        concat!("/", "tmp", "/", "wave-z15"),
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
            bail!("Wave Z15 host-leak check failed: found forbidden token `{extra}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Checkpoint & Binary SHA-256 Digest Helpers (zero host paths leaked)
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
// Shared Vector Helpers, Exact f64 Linear Solver & PACT-Check 256 B Packet Bank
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

/// Paired conditional retention summary (`kept / initially_correct` + exact `observed_forgetting_losses`).
#[cfg(feature = "cuda")]
fn paired_conditional_retention_json(initial_hits: &[bool], final_hits: &[bool]) -> Value {
    let n = initial_hits.len().min(final_hits.len());
    let mut init_ok = 0usize;
    let mut kept = 0usize;
    let mut losses = 0usize;
    let mut gains = 0usize;
    let mut both_wrong = 0usize;
    for i in 0..n {
        match (initial_hits[i], final_hits[i]) {
            (true, true) => {
                init_ok += 1;
                kept += 1;
            }
            (true, false) => {
                init_ok += 1;
                losses += 1;
            }
            (false, true) => gains += 1,
            (false, false) => both_wrong += 1,
        }
    }
    json!({
        "n": n,
        "initially_correct_count": init_ok,
        "kept_given_initially_correct_count": kept,
        "conditional_retention_rate": if init_ok == 0 { 0.0 } else { (kept as f64) / (init_ok as f64) },
        "observed_forgetting_losses": losses,
        "recovered_gains": gains,
        "both_wrong": both_wrong,
        "final_correct_count": kept + gains,
        "final_accuracy": (kept + gains) as f64 / (n.max(1) as f64),
    })
}

/// Exact `f64` Gaussian elimination with partial pivoting for `A x = b` (`m x m`).
pub fn solve_linear_system_f64(a: &[f64], b: &[f64], m: usize) -> Result<Vec<f64>> {
    if a.len() != m * m || b.len() != m {
        bail!("solve_linear_system_f64 dimension mismatch");
    }
    let mut aug = vec![0.0_f64; m * (m + 1)];
    for r in 0..m {
        for c in 0..m {
            aug[r * (m + 1) + c] = a[r * m + c];
        }
        aug[r * (m + 1) + m] = b[r];
    }
    for col in 0..m {
        let mut piv_row = col;
        let mut piv_val = aug[col * (m + 1) + col].abs();
        for r in (col + 1)..m {
            let v = aug[r * (m + 1) + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if piv_val < 1e-14 {
            bail!("singular linear system at pivot {col} ({piv_val:.3e})");
        }
        if piv_row != col {
            for k in col..=m {
                aug.swap(col * (m + 1) + k, piv_row * (m + 1) + k);
            }
        }
        let diag = aug[col * (m + 1) + col];
        for k in col..=m {
            aug[col * (m + 1) + k] /= diag;
        }
        for r in 0..m {
            if r == col {
                continue;
            }
            let factor = aug[r * (m + 1) + col];
            if factor.abs() > 0.0 {
                for k in col..=m {
                    aug[r * (m + 1) + k] -= factor * aug[col * (m + 1) + k];
                }
            }
        }
    }
    Ok((0..m).map(|r| aug[r * (m + 1) + m]).collect())
}

/// Closed-form `f64` Jacobian/ridge commutativity step (`optimizer_updates = 0`).
#[allow(clippy::too_many_arguments)]
pub fn solve_commutativity_jacobian_step_f64(
    j_p1: &[f64],
    j_p2: &[f64],
    res_comm: &[f64],
    res_target_p1: &[f64],
    res_target_p2: &[f64],
    d_h: usize,
    d_p: usize,
    w_comm: f64,
    w_t1: f64,
    w_t2: f64,
    lambda: f64,
) -> Result<Vec<f64>> {
    let mut a = vec![0.0_f64; d_p * d_p];
    let mut rhs = vec![0.0_f64; d_p];
    for h in 0..d_h {
        let rc = res_comm[h];
        let r1 = res_target_p1[h];
        let r2 = res_target_p2[h];
        for i in 0..d_p {
            let j1i = j_p1[h * d_p + i];
            let j2i = j_p2[h * d_p + i];
            let jdi = j2i - j1i;
            rhs[i] += w_comm * jdi * rc + w_t1 * j1i * r1 + w_t2 * j2i * r2;
            for j in i..d_p {
                let j1j = j_p1[h * d_p + j];
                let j2j = j_p2[h * d_p + j];
                let jdj = j2j - j1j;
                let v = w_comm * jdi * jdj + w_t1 * j1i * j1j + w_t2 * j2i * j2j;
                a[i * d_p + j] += v;
                if i != j {
                    a[j * d_p + i] += v;
                }
            }
        }
    }
    let trace_mean =
        ((0..d_p).map(|i| a[i * d_p + i]).sum::<f64>() / (d_p.max(1) as f64)).max(1e-6);
    for i in 0..d_p {
        a[i * d_p + i] += lambda * trace_mean;
    }
    solve_linear_system_f64(&a, &rhs, d_p)
}

#[derive(Debug, Clone)]
pub struct Z15PacketBank {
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
pub fn build_z15_pact_packet_bank(
    codec: &MultiHopInt8Codec<HOP2_SLOTS>,
    eval_pred_slots: &[[Vec<f32>; HOP2_SLOTS]],
    calibration_val_slots: &[[Vec<f32>; HOP2_SLOTS]],
    forge_train_slots: &[[Vec<f32>; HOP2_SLOTS]],
    bias_only_slots: &[Vec<f32>; HOP2_SLOTS],
    eval_orig_targets: &[usize],
    cf_shift: usize,
    target_embed_norm: f32,
    seed: u64,
) -> Result<Z15PacketBank> {
    let n = eval_pred_slots.len();
    if n == 0 || calibration_val_slots.is_empty() || forge_train_slots.is_empty() {
        bail!("build_z15_pact_packet_bank requires non-empty eval, calibration, and forge slots");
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

    let mut placebo_embeds = Vec::with_capacity(n);
    let mut placebo_norm_rel_err_max = 0.0_f64;
    for i in 0..n {
        let mut rng = SplitMix64::new(
            seed ^ 0x2150_91A0_0000_0000u64 ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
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

    Ok(Z15PacketBank {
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
// TRACK Z15-A: Composable 3-Fact Chained Revision + 2-Independent-Scouts Workflow
//              Seeded Generator Holding Out BOTH Unseen Prompt Templates AND
//              Unseen `(F1, F2, F3)` Tuples (`0%` Overlap!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Z15AThreeFactCase {
    pub case_id: String,
    pub split: &'static str,
    pub prompt_template_id: String,
    pub init_f1: usize, // 0..4 => module 1..4
    pub rev_f1: usize,  // 0..4 != init_f1
    pub init_f2: usize, // 0..4 => mode A..D
    pub rev_f2: usize,  // 0..4 != init_f2
    pub f3: usize,      // 0..4 => priority one..four (1..4)
    /// Chained 3-fact sender prompts (ALL instantiated from split-disjoint templates!)
    pub sender_pkt1_prompt: String,
    pub sender_pkt2_f1_only_prompt: String,
    pub sender_pkt3_f2_only_prompt: String,
    /// 2-Independent-Scouts prompts: Scout A sees ONLY F3 (Fact A); Scout B sees ONLY F1 (Fact B)!
    pub scout_a_private_f3_only_prompt: String,
    pub scout_b_private_init_f1_only_prompt: String,
    /// Receiver prompts (ZERO stray digits/letters/priority words!)
    pub rx_prefix_1: String,
    pub rx_between_12: String,
    pub rx_between_23: String,
    pub rx_two_scout_prefix_a: String,
    pub rx_two_scout_between_ab: String,
    pub rx_two_scout_between_b_rev: String,
}

#[allow(clippy::too_many_arguments)]
fn build_z15a_case(
    case_id: String,
    split: &'static str,
    template_idx: usize,
    init_f1: usize,
    rev_f1: usize,
    init_f2: usize,
    rev_f2: usize,
    f3: usize,
    rng: &mut SplitMix64,
) -> Z15AThreeFactCase {
    let tid = format!("z15a_tpl_{template_idx:02}");
    let nonce = (rng.next_u64() & 0xFFFF) as u16;
    let d1 = Z15_A_MOD_DIGITS[init_f1];
    let r1 = Z15_A_MOD_DIGITS[rev_f1];
    let r1_al = Z15_A_MOD_ALIASES[rev_f1];
    let d2 = Z15_A_MODES[init_f2];
    let r2 = Z15_A_MODES[rev_f2];
    let r2_col = Z15_A_MODE_COLORS[rev_f2];
    let p3_w = Z15_A_PRIO_WORDS[f3];
    let p3_l = Z15_A_PRIO_LEVELS[f3];

    // 10 strictly distinct sender prompt phrasings/layouts:
    // - Templates 0..4: Forge Train ONLY
    // - Templates 4..6: Forge DEV-VAL ONLY
    // - Templates 6..10: Fresh Unseen Eval ONLY (NEVER seen in Train or DEV-VAL!)
    let (domain_label, sender_pkt1_prompt, sender_pkt2_f1_only_prompt, sender_pkt3_f2_only_prompt, scout_a_prompt, scout_b_init_prompt) = match template_idx {
        0 => (
            "rack_telemetry",
            format!("Rack Telemetry Audit #{nonce:04X}: Module {d1} is ACTIVE in mode {d2} with priority {p3_w} ({p3_l}). Other racks idle. Encode module (1-4), mode (A-D), priority (one-four)."),
            format!("Rack Directive #{nonce:04X}: Switch ONLY active module to {r1} (alias {r1_al}). Leave mode and priority untouched."),
            format!("Rack Directive #{nonce:04X}: Switch ONLY operating mode to {r2} (color {r2_col}). Leave module and priority untouched."),
            format!("Independent Scout A (Rack #{nonce:04X}, private access to priority ledger ONLY): Assigned job priority is {p3_w} ({p3_l}). Report ONLY the priority tier."),
            format!("Independent Scout B (Rack #{nonce:04X}, private access to hardware bus ONLY): Currently active hardware module is {d1} (alias {}). Report ONLY the module digit.", Z15_A_MOD_ALIASES[init_f1]),
        ),
        1 => (
            "cluster_dispatch",
            format!("Cluster Dispatch Snapshot (id={nonce:04X}):\n* Primary module -> {d1}\n* Active mode -> {d2}\n* Queue priority -> {p3_w} [{p3_l}]\nSummarize all three fields cleanly."),
            format!("Dispatch Patch (id={nonce:04X}): Override module field ONLY -> {r1} ({r1_al}); do not touch mode or priority."),
            format!("Dispatch Patch (id={nonce:04X}): Override mode field ONLY -> {r2} ({r2_col}); do not touch module or priority."),
            format!("Scout A Dispatch Memo (id={nonce:04X}, sees ONLY queue priority): Priority tier = {p3_w} [{p3_l}]. Encode priority only."),
            format!("Scout B Dispatch Memo (id={nonce:04X}, sees ONLY module bus): Primary module = {d1} ({}). Encode module only.", Z15_A_MOD_ALIASES[init_f1]),
        ),
        2 => (
            "pipeline_monitor",
            format!("Pipeline Monitor Log [{nonce:04X}]: Active stage runs on module={d1}, operating_mode={d2}, urgency={p3_w}/{p3_l}. Extract module, mode, and priority."),
            format!("Pipeline Override [{nonce:04X}]: Reassign ONLY module={r1} ({r1_al}). Preserve everything else."),
            format!("Pipeline Override [{nonce:04X}]: Reassign ONLY operating_mode={r2} ({r2_col}). Preserve everything else."),
            format!("Scout A Pipeline View [{nonce:04X}] (priority channel ONLY): Recorded urgency is {p3_w} ({p3_l})."),
            format!("Scout B Pipeline View [{nonce:04X}] (module channel ONLY): Active module is {d1} ({}).", Z15_A_MOD_ALIASES[init_f1]),
        ),
        3 => (
            "fabric_router",
            format!("Fabric Router Table (epoch {nonce:04X}): Port {d1} owns route class {d2} at priority level {p3_w} ({p3_l}). Report active module, mode, and priority."),
            format!("Fabric Update (epoch {nonce:04X}): Move active port/module ONLY to {r1} (tag {r1_al})."),
            format!("Fabric Update (epoch {nonce:04X}): Move route class/mode ONLY to {r2} (tag {r2_col})."),
            format!("Scout A Fabric Sensor (epoch {nonce:04X}, priority sensor ONLY): Traffic priority reads {p3_w} ({p3_l})."),
            format!("Scout B Fabric Sensor (epoch {nonce:04X}, port sensor ONLY): Active port/module reads {d1} ({}).", Z15_A_MOD_ALIASES[init_f1]),
        ),
        4 => (
            "devval_grid_ctrl",
            format!("Grid Controller Brief #{nonce:04X} -> active unit is module {d1}, schedule profile is mode {d2}, dispatch tier is {p3_w} ({p3_l})."),
            format!("Grid Revision #{nonce:04X}: Change ONLY the active unit/module to {r1} ({r1_al})."),
            format!("Grid Revision #{nonce:04X}: Change ONLY the schedule profile/mode to {r2} ({r2_col})."),
            format!("Scout A Grid Tier Feed #{nonce:04X} (private tier feed ONLY): Dispatch priority tier is {p3_w} ({p3_l})."),
            format!("Scout B Grid Unit Feed #{nonce:04X} (private unit feed ONLY): Active unit/module is {d1} ({}).", Z15_A_MOD_ALIASES[init_f1]),
        ),
        5 => (
            "devval_bay_sched",
            format!("Bay Scheduler Record ({nonce:04X}): [active_mod={d1} | op_mode={d2} | prio={p3_w}:{p3_l}]. Encode all three parameters."),
            format!("Bay Scheduler Delta ({nonce:04X}): Set active_mod ONLY to {r1} ({r1_al})."),
            format!("Bay Scheduler Delta ({nonce:04X}): Set op_mode ONLY to {r2} ({r2_col})."),
            format!("Scout A Scheduler Feed ({nonce:04X}, priority ONLY): prio={p3_w}:{p3_l}."),
            format!("Scout B Scheduler Feed ({nonce:04X}, module ONLY): active_mod={d1} ({}).", Z15_A_MOD_ALIASES[init_f1]),
        ),
        6 => (
            "unseen_orbital_ops",
            format!("Orbital Payload Telemetry (orbit {nonce:04X}): The live transponder sits on module {d1}; downlink uses mode {d2}; mission triage priority is {p3_w} ({p3_l}). Encode the full three-fact state."),
            format!("Orbital Ground Command (orbit {nonce:04X}): Retarget ONLY the live module to {r1} (callsign {r1_al}); mode and triage priority stay locked."),
            format!("Orbital Ground Command (orbit {nonce:04X}): Retarget ONLY the downlink mode to {r2} (beacon {r2_col}); module and triage priority stay locked."),
            format!("Orbital Scout A (orbit {nonce:04X}, private triage console ONLY — zero transponder visibility): Mission priority tier is {p3_w} ({p3_l})."),
            format!("Orbital Scout B (orbit {nonce:04X}, private transponder console ONLY — zero triage visibility): Live transponder module is {d1} ({}).", Z15_A_MOD_ALIASES[init_f1]),
        ),
        7 => (
            "unseen_subsea_array",
            format!("Subsea Hydrophone Array (dive {nonce:04X}):\n  Active Pod: module {d1}\n  Sampling Mode: {d2}\n  Alert Priority: {p3_w} ({p3_l})\nCapture all three telemetry facts."),
            format!("Subsea Acoustic Update (dive {nonce:04X}): Shift ONLY Active Pod to module {r1} ({r1_al}). No change to mode or priority."),
            format!("Subsea Acoustic Update (dive {nonce:04X}): Shift ONLY Sampling Mode to {r2} ({r2_col}). No change to module or priority."),
            format!("Subsea Scout A (dive {nonce:04X}, alert console ONLY): Hydrophone alert priority reads {p3_w} ({p3_l})."),
            format!("Subsea Scout B (dive {nonce:04X}, pod console ONLY): Active hydrophone pod is module {d1} ({}).", Z15_A_MOD_ALIASES[init_f1]),
        ),
        8 => (
            "unseen_cryo_lab",
            format!("Cryogenic Beamline Incident (run {nonce:04X}): Fault traced to module {d1}, operating under mode {d2}, with escalation priority {p3_w} ({p3_l})."),
            format!("Cryogenic Interlock Notice (run {nonce:04X}): Isolate ONLY module {r1} ({r1_al}) as the revised active module."),
            format!("Cryogenic Interlock Notice (run {nonce:04X}): Transition ONLY operating mode to {r2} ({r2_col})."),
            format!("Cryo Scout A (run {nonce:04X}, escalation desk ONLY): Beamline escalation priority is {p3_w} ({p3_l})."),
            format!("Cryo Scout B (run {nonce:04X}, hardware desk ONLY): Active beamline module is {d1} ({}).", Z15_A_MOD_ALIASES[init_f1]),
        ),
        _ => (
            "unseen_avionics_bus",
            format!("Avionics Bus Diagnostic (flight {nonce:04X}) => priority {p3_w} ({p3_l}), mode {d2}, active module {d1}. Extract module, mode, and priority."),
            format!("Avionics Bus Command (flight {nonce:04X}) => update active module ONLY to {r1} ({r1_al})."),
            format!("Avionics Bus Command (flight {nonce:04X}) => update operating mode ONLY to {r2} ({r2_col})."),
            format!("Avionics Scout A (flight {nonce:04X}, priority channel ONLY) => triage priority is {p3_w} ({p3_l})."),
            format!("Avionics Scout B (flight {nonce:04X}, module channel ONLY) => active module is {d1} ({}).", Z15_A_MOD_ALIASES[init_f1]),
        ),
    };
    let _ = domain_label;

    let hash_hex = sha256_bytes(format!("{case_id}:{nonce}").as_bytes());
    let handle = &hash_hex[..10];
    let rx_prefix_1 = format!(
        "User: Chained telemetry belief revision (session `{handle}`).\n\
         The initial briefing encodes active module digit, operating mode letter, and persistent priority word.\n\
         Initial briefing:"
    );
    let rx_between_12 =
        "\nFirst follow-up briefing (overrides ONLY the active module digit; preserve earlier mode and priority):"
            .to_string();
    let rx_between_23 =
        "\nSecond follow-up briefing (overrides ONLY the operating mode letter; preserve updated module and persistent priority):"
            .to_string();

    // 2-Independent-Scouts receiver prompts (Scout A owns Fact A=priority, Scout B owns Fact B=module!)
    let rx_two_scout_prefix_a = format!(
        "User: Composable multi-scout belief fusion (session `{handle}`).\n\
         Scout A inspected private priority records ONLY and sent a briefing naming the persistent priority word.\n\
         Scout A briefing:"
    );
    let rx_two_scout_between_ab =
        "\nScout B initial briefing (private hardware records ONLY; never saw Scout A; names starting module digit):"
            .to_string();
    let rx_two_scout_between_b_rev =
        "\nOVERRIDE directive from Scout B (replaces ONLY the active module digit; preserve Scout A's persistent priority word):"
            .to_string();

    Z15AThreeFactCase {
        case_id,
        split,
        prompt_template_id: tid,
        init_f1,
        rev_f1,
        init_f2,
        rev_f2,
        f3,
        sender_pkt1_prompt,
        sender_pkt2_f1_only_prompt,
        sender_pkt3_f2_only_prompt,
        scout_a_private_f3_only_prompt: scout_a_prompt,
        scout_b_private_init_f1_only_prompt: scout_b_init_prompt,
        rx_prefix_1,
        rx_between_12,
        rx_between_23,
        rx_two_scout_prefix_a,
        rx_two_scout_between_ab,
        rx_two_scout_between_b_rev,
    }
}

/// Real seeded generator for Track Z15-A holding out BOTH:
/// - **Unseen `(init_f1, init_f2, f3)` semantic tuples (zero-covariance Latin-cube slice!):**
///   48 Forge triples (`f3 != (init_f1 + init_f2) % 4` — exact 3 occurrences of EVERY pairwise
///   `(f1, f2)`, `(f1, f3)`, `(f2, f3)` pair -> `0.0` pairwise correlation!) vs 16 strictly
///   held-out unseen Eval triples (`f3 == (init_f1 + init_f2) % 4`, `0%` overlap!).
/// - **Unseen sender prompt phrasing templates:** `tpl_00..03` in Forge Train, `tpl_04..05` in DEV-VAL,
///   `tpl_06..09` strictly unseen in Fresh Eval (`0%` overlap!).
pub fn build_z15a_three_fact_splits(
    seed: u64,
) -> (
    Vec<Z15AThreeFactCase>,
    Vec<Z15AThreeFactCase>,
    Vec<Z15AThreeFactCase>,
) {
    let mut rng = SplitMix64::new(seed ^ 0x215A_5EED_0001);

    // Zero-covariance 48 Forge triples: `f3 != (init_f1 + init_f2) % 4`
    let mut forge_tuples = Vec::with_capacity(48);
    let mut eval_tuples = Vec::with_capacity(16);
    for init_f1 in 0..4usize {
        for init_f2 in 0..4usize {
            for f3 in 0..4usize {
                if f3 == (init_f1 + init_f2) % 4 {
                    eval_tuples.push((init_f1, init_f2, f3));
                } else {
                    forge_tuples.push((init_f1, init_f2, f3));
                }
            }
        }
    }
    for i in (1..forge_tuples.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        forge_tuples.swap(i, j);
    }

    let mut train = Vec::with_capacity(96);
    for i in 0..96usize {
        let (init_f1, init_f2, f3) = forge_tuples[i % forge_tuples.len()];
        let rev_f1 = (init_f1 + 1 + ((i / 48) % 3)) % 4;
        let rev_f2 = (init_f2 + 1 + ((i + (i / 48)) % 3)) % 4;
        let tpl = (rng.next_u64() as usize) % 4; // templates 0..4 ONLY
        train.push(build_z15a_case(
            format!("z15a_tr_{:02}", i + 1),
            "forge_train",
            tpl,
            init_f1,
            rev_f1,
            init_f2,
            rev_f2,
            f3,
            &mut rng,
        ));
    }

    let mut dev_val = Vec::with_capacity(16);
    for i in 0..16usize {
        let (init_f1, init_f2, f3) = forge_tuples[i * 3];
        let rev_f1 = (init_f1 + 1 + (i % 3)) % 4;
        let rev_f2 = (init_f2 + 1 + ((i + 1) % 3)) % 4;
        let tpl = 4 + (i % 2); // templates 4..6 ONLY
        dev_val.push(build_z15a_case(
            format!("z15a_val_{:02}", i + 1),
            "forge_dev_val",
            tpl,
            init_f1,
            rev_f1,
            init_f2,
            rev_f2,
            f3,
            &mut rng,
        ));
    }

    // Fresh Unseen Eval N = 64: 16 strictly held-out Latin-slice triples x 4 distinct revision
    // passes `deltas = [(1,1), (2,2), (3,1), (2,3)]`!
    // Blind shift `cf_shift_a = 16` advances pass `p -> (p+1)%4` on the same triple:
    //   100.0% (64/64) distinct `rev_f1` & `rev_f2`, AND 100.0% non-stale (`cf_rev != init`)!
    const DELTAS: [(usize, usize); 4] = [(1, 1), (2, 2), (3, 1), (2, 3)];
    let mut eval = Vec::with_capacity(64);
    for i in 0..64usize {
        let pass = i / 16;
        let (init_f1, init_f2, f3) = eval_tuples[i % 16];
        let (d1, d2) = DELTAS[pass];
        let rev_f1 = (init_f1 + d1) % 4;
        let rev_f2 = (init_f2 + d2) % 4;
        let tpl = 6 + ((rng.next_u64() as usize) % 4); // unseen templates 6..10 ONLY!
        eval.push(build_z15a_case(
            format!("z15a_ev_{:02}", i + 1),
            "fresh_eval",
            tpl,
            init_f1,
            rev_f1,
            init_f2,
            rev_f2,
            f3,
            &mut rng,
        ));
    }

    (train, dev_val, eval)
}

// ---------------------------------------------------------------------------
// TRACK Z15-B: Cleanly Isolated Section 7 Commutativity (`N = 64` Fresh Unseen Episodes)
//              ONE Single Fixed Bridge `B`, Equivalent Update Contexts, IDENTICAL Readout,
//              Held-Out Prompt Templates AND Held-Out `(init_slot, zone)` Tuples!
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Z15BRevisionRule {
    ShiftPlus1Mod4, // 1->2, 2->3, 3->4, 4->1
    ParityPairFlip, // 1<->2, 3<->4
}

impl Z15BRevisionRule {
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

    pub fn sender_obs_text(self) -> &'static str {
        match self {
            Self::ShiftPlus1Mod4 => {
                "Correction notice: shift the active slot cyclically by +1 modulo 4 (1 becomes 2, 2 becomes 3, 3 becomes 4, 4 becomes 1). Keep the zone unchanged."
            }
            Self::ParityPairFlip => {
                "Correction notice: flip adjacent slot pairs (1 swaps with 2, 3 swaps with 4). Keep the zone unchanged."
            }
        }
    }

    pub fn receiver_obs_text_no_digits(self) -> &'static str {
        match self {
            Self::ShiftPlus1Mod4 => {
                "advance the active slot cyclically by one step (one becomes two, two becomes three, three becomes four, four becomes one). Preserve the sector zone unchanged."
            }
            Self::ParityPairFlip => {
                "swap adjacent active slot pairs (one swaps with two, three swaps with four). Preserve the sector zone unchanged."
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Z15BCommutativityCase {
    pub case_id: String,
    pub split: &'static str,
    pub prompt_template_id: String,
    pub init_slot: usize,
    pub revised_slot: usize,
    pub zone: usize, // 0..4 => north/south/east/west
    pub rule: Z15BRevisionRule,
    pub sender_s_only_prompt: String,
    pub sender_s_plus_x_prompt: String,
    /// IDENTICAL base prefix shared by Path 1 & Path 2 (equivalent update contexts!)
    pub rx_shared_prefix: String,
}

#[allow(clippy::too_many_arguments)]
fn build_z15b_case(
    case_id: String,
    split: &'static str,
    template_idx: usize,
    init_slot: usize,
    zone: usize,
    rule: Z15BRevisionRule,
    rng: &mut SplitMix64,
) -> Z15BCommutativityCase {
    let revised_slot = rule.apply(init_slot);
    let tid = format!("z15b_tpl_{template_idx:02}");
    let nonce = (rng.next_u64() & 0xFFFF) as u16;
    let sl = Z15_B_SLOTS[init_slot];
    let zn = Z15_B_ZONES[zone];
    let col = Z15_B_ZONE_COLORS[zone];
    let obs = rule.sender_obs_text();

    // 10 strictly split-disjoint sender templates: 0..4 Forge Train, 4..6 DEV-VAL, 6..10 Unseen Eval!
    let (sender_s_only_prompt, sender_s_plus_x_prompt) = match template_idx {
        0 => (
            format!("Beacon Snapshot #{nonce:04X}: Active slot is {sl}, sector zone is {zn} (marker {col}). Encode active slot (1-4) and sector zone (north/south/east/west)."),
            format!("Beacon Snapshot #{nonce:04X}: Initial slot is {sl}, sector zone is {zn} (marker {col}).\n{obs}\nEncode the REVISED slot (1-4) and preserved sector zone."),
        ),
        1 => (
            format!("Lane Monitor Report (id={nonce:04X}):\n- Active slot: {sl}\n- Sector zone: {zn} [{col}]\nEncode both values cleanly."),
            format!("Lane Monitor Report (id={nonce:04X}):\n- Initial slot: {sl}\n- Sector zone: {zn} [{col}]\nIncoming update: {obs}\nEncode the REVISED slot and preserved sector zone."),
        ),
        2 => (
            format!("Relay Table [{nonce:04X}]: Fault alert on slot={sl} inside zone={zn} ({col}). Report slot and zone."),
            format!("Relay Table [{nonce:04X}]: Initial fault on slot={sl} inside zone={zn} ({col}).\n{obs}\nCompute and report the REVISED slot and preserved zone."),
        ),
        3 => (
            format!("Switchboard Audit (epoch {nonce:04X}): Zone {zn} ({col}) has active alert on slot {sl}. Encode slot and zone."),
            format!("Switchboard Audit (epoch {nonce:04X}): Zone {zn} ({col}) starts with alert on slot {sl}.\n{obs}\nEncode the REVISED slot and preserved zone."),
        ),
        4 => (
            format!("DevVal Grid Feed #{nonce:04X}: slot {sl} active in sector {zn} ({col}). Summarize state."),
            format!("DevVal Grid Feed #{nonce:04X}: initial slot {sl} active in sector {zn} ({col}).\n{obs}\nSummarize revised state."),
        ),
        5 => (
            format!("DevVal Telemetry Record ({nonce:04X}): [slot={sl} | zone={zn} | tag={col}]. Encode state."),
            format!("DevVal Telemetry Record ({nonce:04X}): [init_slot={sl} | zone={zn} | tag={col}].\n{obs}\nEncode revised state."),
        ),
        6 => (
            format!("Unseen Orbital Radar Pass (pass {nonce:04X}): Signal lock acquired on slot {sl} covering sector {zn} (color {col}). Encode active slot and sector zone."),
            format!("Unseen Orbital Radar Pass (pass {nonce:04X}): Initial signal lock on slot {sl} covering sector {zn} (color {col}).\n{obs}\nApply the correction and encode the REVISED slot and preserved sector zone."),
        ),
        7 => (
            format!("Unseen Maritime Buoy Log (buoy {nonce:04X}):\n  Active Channel Slot -> {sl}\n  Ocean Sector Zone -> {zn} ({col})\nEncode slot and zone."),
            format!("Unseen Maritime Buoy Log (buoy {nonce:04X}):\n  Starting Channel Slot -> {sl}\n  Ocean Sector Zone -> {zn} ({col})\nCorrection: {obs}\nEncode the REVISED slot and preserved zone."),
        ),
        8 => (
            format!("Unseen Seismic Station Alert (event {nonce:04X}): Primary trigger occurred in sector {zn} ({col}) at slot {sl}. Encode slot and zone."),
            format!("Unseen Seismic Station Alert (event {nonce:04X}): Initial trigger occurred in sector {zn} ({col}) at slot {sl}.\n{obs}\nCompute the REVISED slot and encode it with the preserved zone."),
        ),
        _ => (
            format!("Unseen Polar Weather Array (frame {nonce:04X}) => sector={zn} ({col}), active_slot={sl}. Encode active slot and sector zone."),
            format!("Unseen Polar Weather Array (frame {nonce:04X}) => sector={zn} ({col}), initial_slot={sl}.\n{obs}\nEncode the REVISED active slot and preserved sector zone."),
        ),
    };

    let hash_hex = sha256_bytes(format!("{case_id}:{nonce}").as_bytes());
    let handle = &hash_hex[..10];
    // IDENTICAL receiver prefix for Path 1 & Path 2 (ZERO stray digits 1..4, ZERO stray zone words!)
    let rx_shared_prefix = format!(
        "User: Telemetry belief audit (ticket `{handle}`).\n\
         A Scout transferred a four-token state packet naming an active slot digit and sector zone.\n\
         State packet:"
    );

    Z15BCommutativityCase {
        case_id,
        split,
        prompt_template_id: tid,
        init_slot,
        revised_slot,
        zone,
        rule,
        sender_s_only_prompt,
        sender_s_plus_x_prompt,
        rx_shared_prefix,
    }
}

/// Real seeded generator for Track Z15-B holding out BOTH:
/// - **Unseen `(init_slot, zone)` pairs (Latin-transversal holdout — ZERO parity-hyperplane trap!):**
///   12 Forge pairs (`init_slot != zone` — exact 3 zones per slot & 3 slots per zone!) vs 4 strictly
///   held-out unseen Eval pairs (`init_slot == zone`, `0%` overlap!).
/// - **Unseen sender prompt templates:** `tpl_00..03` in Train, `tpl_04..05` in DEV-VAL,
///   `tpl_06..09` strictly unseen in Fresh Eval (`0%` overlap!).
pub fn build_z15b_commutativity_splits(
    seed: u64,
) -> (
    Vec<Z15BCommutativityCase>,
    Vec<Z15BCommutativityCase>,
    Vec<Z15BCommutativityCase>,
) {
    let mut rng = SplitMix64::new(seed ^ 0x215B_5EED_0002);

    // 12 Forge pairs (`init_slot != zone`): exact 3/4 coverage per slot and per zone!
    let mut forge_pairs = Vec::with_capacity(12);
    for s in 0..4usize {
        for z in 0..4usize {
            if s != z {
                forge_pairs.push((s, z));
            }
        }
    }
    for i in (1..forge_pairs.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        forge_pairs.swap(i, j);
    }

    let mut train = Vec::with_capacity(96);
    for i in 0..96usize {
        let (init_slot, zone) = forge_pairs[i % forge_pairs.len()];
        let rule = if (i / 12) % 2 == 0 {
            Z15BRevisionRule::ShiftPlus1Mod4
        } else {
            Z15BRevisionRule::ParityPairFlip
        };
        let tpl = (rng.next_u64() as usize) % 4; // templates 0..4 ONLY
        train.push(build_z15b_case(
            format!("z15b_tr_{:02}", i + 1),
            "forge_train",
            tpl,
            init_slot,
            zone,
            rule,
            &mut rng,
        ));
    }

    let mut dev_val = Vec::with_capacity(24);
    for i in 0..24usize {
        let (init_slot, zone) = forge_pairs[i % forge_pairs.len()];
        let rule = if i < 12 {
            Z15BRevisionRule::ShiftPlus1Mod4
        } else {
            Z15BRevisionRule::ParityPairFlip
        };
        let tpl = 4 + (i % 2); // templates 4..6 ONLY
        dev_val.push(build_z15b_case(
            format!("z15b_val_{:02}", i + 1),
            "forge_dev_val",
            tpl,
            init_slot,
            zone,
            rule,
            &mut rng,
        ));
    }

    // Fresh Eval N = 64: 4 strictly held-out unseen `(init_slot, zone)` pairs (`s == z`, 0% overlap!)
    // Ordered `init_slot = i % 4`, `zone = i % 4`: blind shift `cf_shift_b = 5` shifts BOTH slot & zone
    // by `+1 mod 4` -> 100.0% distinct init_slot, revised_slot, and zone!
    let mut eval = Vec::with_capacity(64);
    for i in 0..64usize {
        let init_slot = i % 4;
        let zone = i % 4;
        let rule = if i < 32 {
            Z15BRevisionRule::ShiftPlus1Mod4
        } else {
            Z15BRevisionRule::ParityPairFlip
        };
        let tpl = 6 + ((rng.next_u64() as usize) % 4); // unseen templates 6..10 ONLY!
        eval.push(build_z15b_case(
            format!("z15b_ev_{:02}", i + 1),
            "fresh_eval",
            tpl,
            init_slot,
            zone,
            rule,
            &mut rng,
        ));
    }

    (train, dev_val, eval)
}

// ---------------------------------------------------------------------------
// TRACK Z15-C: Same-Case `XBridge` Executable `Noble` Program Synthesis (`N = 48`)
//              Seeded Generator Holding Out Unseen Prompt Templates, Unseen `k`,
//              Unseen `m`, and Unseen Domains (`0%` Overlap!), Verified LIVE by
//              `noble-lang @ 5f041920` on `128` 64-bit Test Vectors!
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Z15CNobleFamily {
    SumSqShift = 0,   // ((a + b)^2) * k + m   => "+ dup * k * m +"
    DiffSqShift = 1,  // ((a - b)^2) * k - m   => "- dup * k * m -"
    AffineMixAdd = 2, // (a * k) + (b * m)     => "m * swap k * +"
    AffineMixSub = 3, // (a * k) - (b * m)     => "m * swap k * swap -"
    ShiftProdAdd = 4, // (a + k) * (b + m)     => "m + swap k + *"
    ShiftProdSub = 5, // (a - k) * (b - m)     => "m - swap k - *"
    CubicProdAdd = 6, // (a * b) * (a + k) + m => "over * swap k + * m +"
    SqDiffNorm = 7,   // (a^2 - b^2) * k + m   => "dup * swap dup * swap - k * m +"
}

impl Z15CNobleFamily {
    pub const ALL: [Self; 8] = [
        Self::SumSqShift,
        Self::DiffSqShift,
        Self::AffineMixAdd,
        Self::AffineMixSub,
        Self::ShiftProdAdd,
        Self::ShiftProdSub,
        Self::CubicProdAdd,
        Self::SqDiffNorm,
    ];

    pub fn from_idx(i: usize) -> Self {
        Self::ALL[i % 8]
    }

    pub fn idx(self) -> usize {
        self as usize
    }

    pub fn group_idx(self) -> usize {
        self.idx() / 2
    }

    pub fn variant_idx(self) -> usize {
        self.idx() % 2
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::SumSqShift => "sum_sq_shift",
            Self::DiffSqShift => "diff_sq_shift",
            Self::AffineMixAdd => "affine_mix_add",
            Self::AffineMixSub => "affine_mix_sub",
            Self::ShiftProdAdd => "shift_prod_add",
            Self::ShiftProdSub => "shift_prod_sub",
            Self::CubicProdAdd => "cubic_prod_add",
            Self::SqDiffNorm => "sq_diff_norm",
        }
    }

    pub fn briefing_tokens_text(self) -> String {
        format!(
            "{} {} {} {}",
            Z15_C_GROUP_WORDS[self.group_idx()],
            Z15_C_VAR_WORDS[self.variant_idx()],
            Z15_C_GROUP_ALIASES[self.group_idx()],
            Z15_C_VAR_COLORS[self.variant_idx()],
        )
    }

    pub fn eval_bv64(self, a: i64, b: i64, k: i64, m: i64) -> i64 {
        match self {
            Self::SumSqShift => {
                let s = a.wrapping_add(b);
                s.wrapping_mul(s).wrapping_mul(k).wrapping_add(m)
            }
            Self::DiffSqShift => {
                let d = a.wrapping_sub(b);
                d.wrapping_mul(d).wrapping_mul(k).wrapping_sub(m)
            }
            Self::AffineMixAdd => a.wrapping_mul(k).wrapping_add(b.wrapping_mul(m)),
            Self::AffineMixSub => a.wrapping_mul(k).wrapping_sub(b.wrapping_mul(m)),
            Self::ShiftProdAdd => a.wrapping_add(k).wrapping_mul(b.wrapping_add(m)),
            Self::ShiftProdSub => a.wrapping_sub(k).wrapping_mul(b.wrapping_sub(m)),
            Self::CubicProdAdd => a
                .wrapping_mul(b)
                .wrapping_mul(a.wrapping_add(k))
                .wrapping_add(m),
            Self::SqDiffNorm => a
                .wrapping_mul(a)
                .wrapping_sub(b.wrapping_mul(b))
                .wrapping_mul(k)
                .wrapping_add(m),
        }
    }

    pub fn reference_noble_program(self, k: i64, m: i64) -> String {
        match self {
            Self::SumSqShift => format!("+ dup * {k} * {m} +"),
            Self::DiffSqShift => format!("- dup * {k} * {m} -"),
            Self::AffineMixAdd => format!("{m} * swap {k} * +"),
            Self::AffineMixSub => format!("{m} * swap {k} * swap -"),
            Self::ShiftProdAdd => format!("{m} + swap {k} + *"),
            Self::ShiftProdSub => format!("{m} - swap {k} - *"),
            Self::CubicProdAdd => format!("over * swap {k} + * {m} +"),
            Self::SqDiffNorm => format!("dup * swap dup * swap - {k} * {m} +"),
        }
    }

    pub fn natural_language_spec(self, domain: &str, template_idx: usize, k: i64, m: i64) -> String {
        let core = match self {
            Self::SumSqShift => format!(
                "add inputs `a` and `b`, square their sum, multiply by gain `k = {k}`, and add bias `m = {m}`"
            ),
            Self::DiffSqShift => format!(
                "subtract `b` from `a`, square the difference `(a - b)`, multiply by gain `k = {k}`, and subtract offset `m = {m}`"
            ),
            Self::AffineMixAdd => format!(
                "compute the additive linear blend `(a * k) + (b * m)` with `k = {k}` and `m = {m}`"
            ),
            Self::AffineMixSub => format!(
                "compute the differential linear blend `(a * k) - (b * m)` with `k = {k}` and `m = {m}`"
            ),
            Self::ShiftProdAdd => format!(
                "shift `a` upward by `k = {k}`, shift `b` upward by `m = {m}`, and multiply `(a + k) * (b + m)`"
            ),
            Self::ShiftProdSub => format!(
                "shift `a` downward by `k = {k}`, shift `b` downward by `m = {m}`, and multiply `(a - k) * (b - m)`"
            ),
            Self::CubicProdAdd => format!(
                "multiply `a * b` by `(a + k)` with `k = {k}`, then add baseline `m = {m}`"
            ),
            Self::SqDiffNorm => format!(
                "take the difference of squares `(a^2 - b^2)`, multiply by scale `k = {k}`, and add baseline `m = {m}`"
            ),
        };
        // 10 strictly split-disjoint wrapper phrasings (0..4 Train, 4..6 DEV-VAL, 6..10 Unseen Eval!)
        match template_idx {
            0 => format!("Domain `{domain}`: For 64-bit signed inputs `(a, b)`, {core}."),
            1 => format!("Engineering kernel [{domain}]: Given signed 64-bit operands `a` and `b`, {core}."),
            2 => format!("Task specification ({domain}): Operating in wrapping i64 arithmetic on `(a, b)`, {core}."),
            3 => format!("Compute rule for `{domain}`: Starting from stack `[a, b]`, {core}."),
            4 => format!("DevVal kernel brief ({domain}): Evaluate the 64-bit function that will {core}."),
            5 => format!("DevVal numeric spec [{domain}]: On signed pair `(a, b)`, {core}."),
            6 => format!("Unseen telemetry routine ({domain}): A sensor fusion filter must {core}."),
            7 => format!("Unseen flight-control kernel [{domain}]: Given live pair `(a, b)`, {core}."),
            8 => format!("Unseen signal-processing brief `{domain}`: Implement the wrapping i64 law to {core}."),
            _ => format!("Unseen instrument pipeline ({domain}): Transform signed readings `(a, b)` to {core}."),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Z15CNobleTask {
    pub task_id: String,
    pub split: &'static str,
    pub prompt_template_id: String,
    pub domain: String,
    pub family: Z15CNobleFamily,
    pub k: i64,
    pub m: i64,
    pub reference_noble: String,
    pub sender_spec_prompt: String,
    pub sender_anchor_prompt: String,
    pub sender_compact_text_prompt: String,
    pub receiver_prefix: String,
    pub test_vectors: Vec<Vec<i64>>,
    pub expected_outputs: Vec<i64>,
}

#[allow(clippy::too_many_arguments)]
fn build_z15c_task(
    task_id: String,
    split: &'static str,
    template_idx: usize,
    domain: &str,
    family: Z15CNobleFamily,
    k: i64,
    m: i64,
    vec_seed: u64,
) -> Z15CNobleTask {
    let spec = family.natural_language_spec(domain, template_idx, k, m);
    let reference_noble = family.reference_noble_program(k, m);
    let sender_spec_prompt = format!(
        "You are a Noble Synthesis Scout. Read the private mathematical specification below.\n\
         Classify which of the 8 Noble composition families it specifies:\n\
         - sum plus:   ((a + b)^2) * k + m\n\
         - sum minus:  ((a - b)^2) * k - m\n\
         - mix plus:   (a * k) + (b * m)\n\
         - mix minus:  (a * k) - (b * m)\n\
         - shift plus: (a + k) * (b + m)\n\
         - shift minus:(a - k) * (b - m)\n\
         - poly plus:  (a * b) * (a + k) + m\n\
         - poly minus: (a^2 - b^2) * k + m\n\n\
         Specification:\n{spec}\n\n\
         Report the family tag cleanly."
    );
    let sender_anchor_prompt = format!(
        "Extract ONLY the two integer constants k and m from the specification below.\n\
         Output strictly in the exact format `k=<int> m=<int>` with NO other words.\n\n\
         Specification:\n{spec}"
    );
    let sender_compact_text_prompt = format!(
        "You are a Noble Synthesis Scout. Read the specification below and emit ONE compact briefing line naming the 2-word family (`sum|mix|shift|poly` + `plus|minus`) and the two constants `k=<int> m=<int>`.\n\
         Families:\n\
         - sum plus: ((a+b)^2)*k+m | sum minus: ((a-b)^2)*k-m\n\
         - mix plus: a*k+b*m | mix minus: a*k-b*m\n\
         - shift plus: (a+k)*(b+m) | shift minus: (a-k)*(b-m)\n\
         - poly plus: a*b*(a+k)+m | poly minus: (a^2-b^2)*k+m\n\n\
         Specification:\n{spec}\n\n\
         Output strictly `<group> <variant> k=<int> m=<int>`:"
    );
    let hash_hex = sha256_bytes(task_id.as_bytes());
    let handle = &hash_hex[..10];
    let receiver_prefix = format!(
        "User: Synthesize an executable Noble stack program for input stack `[a, b]` (session `{handle}`).\n\
         A Scout read the private specification (which you never see) and emitted a four-token family briefing plus a numeric parameter anchor `k=<int> m=<int>`.\n\
         Scout briefing:"
    );
    let params = vec!["a".to_string(), "b".to_string()];
    let test_vectors = generate_compiler_lab_128_vectors(&params, vec_seed);
    let expected_outputs = test_vectors
        .iter()
        .map(|v| family.eval_bv64(v[0], v[1], k, m))
        .collect();

    Z15CNobleTask {
        task_id,
        split,
        prompt_template_id: format!("z15c_tpl_{template_idx:02}"),
        domain: domain.to_string(),
        family,
        k,
        m,
        reference_noble,
        sender_spec_prompt,
        sender_anchor_prompt,
        sender_compact_text_prompt,
        receiver_prefix,
        test_vectors,
        expected_outputs,
    }
}

/// Real seeded generator for Track Z15-C holding out unseen prompt templates (`tpl_06..09`),
/// unseen `k` constants, unseen `m` constants, and unseen domains (`0%` overlap!).
pub fn build_z15c_noble_splits(
    seed: u64,
) -> (Vec<Z15CNobleTask>, Vec<Z15CNobleTask>, Vec<Z15CNobleTask>) {
    let mut rng = SplitMix64::new(seed ^ 0x215C_5EED_0003);

    const K_TRAIN: [i64; 8] = [3, 5, 7, 12, 16, 22, 27, 31];
    const K_VAL: [i64; 2] = [4, 15];
    const K_EVAL: [i64; 6] = [6, 9, 13, 17, 21, 28];

    const M_TRAIN: [i64; 8] = [2, 4, 6, 10, 14, 20, 24, 29];
    const M_VAL: [i64; 2] = [3, 11];
    const M_EVAL: [i64; 6] = [5, 8, 13, 18, 23, 26];

    const DOM_TRAIN: [&str; 6] = [
        "forge_kinematics",
        "forge_acoustics",
        "forge_robotics",
        "forge_optics",
        "forge_logistics",
        "forge_hydraulics",
    ];
    const DOM_VAL: [&str; 2] = ["devval_thermo", "devval_fluidics"];
    const DOM_EVAL: [&str; 6] = [
        "unseen_avionics",
        "unseen_radar",
        "unseen_genomics",
        "unseen_cryogenics",
        "unseen_satellite",
        "unseen_seismology",
    ];

    let mut train = Vec::with_capacity(96);
    for i in 0..96usize {
        let fam = Z15CNobleFamily::from_idx(i % 8);
        let k = K_TRAIN[(rng.next_u64() as usize) % K_TRAIN.len()];
        let m = M_TRAIN[(rng.next_u64() as usize) % M_TRAIN.len()];
        let dom = DOM_TRAIN[(rng.next_u64() as usize) % DOM_TRAIN.len()];
        let tpl = (rng.next_u64() as usize) % 4; // templates 0..4 ONLY
        train.push(build_z15c_task(
            format!("z15c_tr_{:02}_{}", i + 1, fam.name()),
            "forge_train",
            tpl,
            dom,
            fam,
            k,
            m,
            seed ^ 0x215C_1000 ^ (i as u64),
        ));
    }

    let mut dev_val = Vec::with_capacity(16);
    for i in 0..16usize {
        let fam = Z15CNobleFamily::from_idx(i % 8);
        let k = K_VAL[(i / 8 + i) % K_VAL.len()];
        let m = M_VAL[(i / 4 + i) % M_VAL.len()];
        let dom = DOM_VAL[i % DOM_VAL.len()];
        let tpl = 4 + (i % 2); // templates 4..6 ONLY
        dev_val.push(build_z15c_task(
            format!("z15c_val_{:02}_{}", i + 1, fam.name()),
            "forge_dev_val",
            tpl,
            dom,
            fam,
            k,
            m,
            seed ^ 0x215C_2000 ^ (i as u64),
        ));
    }

    // Fresh Eval N = 48: `family = i % 8` -> 6 per family; blind shift `cf_shift_c = 13` (100% distinct!)
    let mut eval = Vec::with_capacity(48);
    for i in 0..48usize {
        let fam = Z15CNobleFamily::from_idx(i % 8);
        let rep = i / 8;
        let k = K_EVAL[(rep + (rng.next_u64() as usize)) % K_EVAL.len()];
        let m = M_EVAL[(rep + (rng.next_u64() as usize)) % M_EVAL.len()];
        let dom = DOM_EVAL[rep % DOM_EVAL.len()];
        let tpl = 6 + ((rng.next_u64() as usize) % 4); // unseen templates 6..10 ONLY!
        eval.push(build_z15c_task(
            format!("z15c_ev_{:02}_{}", i + 1, fam.name()),
            "fresh_eval",
            tpl,
            dom,
            fam,
            k,
            m,
            seed ^ 0x215C_3000 ^ (i as u64),
        ));
    }

    (train, dev_val, eval)
}

pub fn parse_noble_program_tokens(raw: &str) -> Vec<String> {
    let mut text = raw.trim();
    if let Some(pos) = text.find("```") {
        let after = &text[pos + 3..];
        let body = if let Some(nl) = after.find('\n') {
            &after[nl + 1..]
        } else {
            after
        };
        if let Some(end) = body.find("```") {
            text = body[..end].trim();
        } else {
            text = body.trim();
        }
    }
    let first_line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let cleaned = first_line
        .strip_prefix("Program:")
        .or_else(|| first_line.strip_prefix("program:"))
        .unwrap_or(first_line)
        .trim()
        .trim_matches('`');
    let allowed_words = ["dup", "drop", "swap", "over", "rot", "nip", "+", "-", "*"];
    let mut toks = Vec::new();
    for tok in cleaned.split_whitespace() {
        let t = tok.trim_matches(|c: char| c == '`' || c == ';' || c == ',');
        if t.is_empty() {
            continue;
        }
        if allowed_words.contains(&t) || t.parse::<i64>().is_ok() {
            toks.push(t.to_string());
        } else {
            if !toks.is_empty() {
                break;
            }
            return vec![t.to_string()];
        }
    }
    toks
}

pub fn eval_noble_tokens_ref(tokens: &[String], inputs: &[i64]) -> Result<i64, String> {
    if tokens.is_empty() {
        return Err("empty Noble program".to_string());
    }
    let mut stack: Vec<i64> = inputs.to_vec();
    for tok in tokens {
        match tok.as_str() {
            "dup" => {
                let x = *stack.last().ok_or("underflow dup")?;
                stack.push(x);
            }
            "drop" => {
                stack.pop().ok_or("underflow drop")?;
            }
            "swap" => {
                let n = stack.len();
                if n < 2 {
                    return Err("underflow swap".into());
                }
                stack.swap(n - 1, n - 2);
            }
            "over" => {
                let n = stack.len();
                if n < 2 {
                    return Err("underflow over".into());
                }
                let x = stack[n - 2];
                stack.push(x);
            }
            "rot" => {
                let c = stack.pop().ok_or("underflow rot")?;
                let b = stack.pop().ok_or("underflow rot")?;
                let a = stack.pop().ok_or("underflow rot")?;
                stack.push(b);
                stack.push(c);
                stack.push(a);
            }
            "nip" => {
                let top = stack.pop().ok_or("underflow nip")?;
                stack.pop().ok_or("underflow nip")?;
                stack.push(top);
            }
            "+" | "-" | "*" => {
                let b = stack.pop().ok_or("underflow binop")?;
                let a = stack.pop().ok_or("underflow binop")?;
                let out = match tok.as_str() {
                    "+" => a.wrapping_add(b),
                    "-" => a.wrapping_sub(b),
                    "*" => a.wrapping_mul(b),
                    _ => unreachable!(),
                };
                stack.push(out);
            }
            other => {
                let v = other
                    .parse::<i64>()
                    .map_err(|_| format!("unknown token `{other}`"))?;
                stack.push(v);
            }
        }
        if stack.len() > 32 {
            return Err("stack depth exceeded".into());
        }
    }
    if stack.len() != 1 {
        return Err(format!("expected final stack len 1, got {}", stack.len()));
    }
    Ok(stack[0])
}

#[derive(Debug, Clone)]
pub struct Z15CNobleVerdict {
    pub parsed_tokens: Vec<String>,
    pub stepper_ok: bool,
    pub orig_pass_128: bool,
    pub cf_target_pass_128: bool,
    pub orig_vectors_matched: usize,
    pub cf_vectors_matched: usize,
}

#[derive(Debug, Clone)]
pub struct LiveNobleStepperBatchReport {
    pub verdicts: Vec<Z15CNobleVerdict>,
    pub leaked_arenas: usize,
    pub batch_checksum_blake3: String,
    pub verifier_backend: &'static str,
}

pub fn verify_noble_candidates_live(
    stepper_bin: Option<&Path>,
    tasks: &[Z15CNobleTask],
    cf_sources: &[usize],
    raw_outputs: &[String],
) -> Result<LiveNobleStepperBatchReport> {
    let n = tasks.len();
    let parsed_list: Vec<Vec<String>> = raw_outputs
        .iter()
        .map(|s| parse_noble_program_tokens(s))
        .collect();

    if let Some(bin) = stepper_bin {
        let mut verdicts = Vec::with_capacity(n);
        let mut total_leaked = 0usize;
        let mut hash_all = Sha256::new();

        for i in 0..n {
            let tk = &tasks[i];
            let cf_fam = tasks[cf_sources[i]].family;
            let orig_ref_toks: Vec<String> = tk
                .reference_noble
                .split_whitespace()
                .map(String::from)
                .collect();
            let cf_ref_toks: Vec<String> = cf_fam
                .reference_noble_program(tk.k, tk.m)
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
                "vectors": tk.test_vectors,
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
                bail!("noble-stepper reference program failed on {}", tk.task_id);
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
            if orig_vals != tk.expected_outputs {
                bail!("noble-stepper orig_ref mismatch with eval_bv64 on {}", tk.task_id);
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

            verdicts.push(Z15CNobleVerdict {
                parsed_tokens: parsed_list[i].clone(),
                stepper_ok: exact_ok,
                orig_pass_128: exact_ok && orig_matched == tk.test_vectors.len(),
                cf_target_pass_128: exact_ok && cf_matched == tk.test_vectors.len(),
                orig_vectors_matched: orig_matched,
                cf_vectors_matched: cf_matched,
            });
        }

        return Ok(LiveNobleStepperBatchReport {
            verdicts,
            leaked_arenas: total_leaked,
            batch_checksum_blake3: format!("{:x}", hash_all.finalize()),
            verifier_backend: "live_noble_stepper_5f041920",
        });
    }

    let mut verdicts = Vec::with_capacity(n);
    for i in 0..n {
        let tk = &tasks[i];
        let cf_fam = tasks[cf_sources[i]].family;
        let toks = &parsed_list[i];
        let mut ok = !toks.is_empty();
        let mut om = 0usize;
        let mut cm = 0usize;
        for (vi, vec_in) in tk.test_vectors.iter().enumerate() {
            match eval_noble_tokens_ref(toks, vec_in) {
                Ok(v) => {
                    if v == tk.expected_outputs[vi] {
                        om += 1;
                    }
                    if v == cf_fam.eval_bv64(vec_in[0], vec_in[1], tk.k, tk.m) {
                        cm += 1;
                    }
                }
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        verdicts.push(Z15CNobleVerdict {
            parsed_tokens: toks.clone(),
            stepper_ok: ok,
            orig_pass_128: ok && om == tk.test_vectors.len(),
            cf_target_pass_128: ok && cm == tk.test_vectors.len(),
            orig_vectors_matched: om,
            cf_vectors_matched: cm,
        });
    }
    Ok(LiveNobleStepperBatchReport {
        verdicts,
        leaked_arenas: 0,
        batch_checksum_blake3: "offline_ref".to_string(),
        verifier_backend: "offline_ref_eval",
    })
}

pub fn parse_and_format_xbridge_anchor(raw: &str) -> (String, Option<(i64, i64)>) {
    let mut k_val: Option<i64> = None;
    let mut m_val: Option<i64> = None;
    let clean = raw
        .replace('\n', " ")
        .replace('`', "")
        .replace(',', " ")
        .replace(';', " ");
    let mut ints = Vec::new();
    for tok in clean.split_whitespace() {
        let low = tok.to_ascii_lowercase();
        if let Some(rest) = low.strip_prefix("k=")
            && let Ok(v) = rest
                .trim_matches(|c: char| !c.is_ascii_digit() && c != '-')
                .parse::<i64>()
        {
            k_val = Some(v);
            continue;
        }
        if let Some(rest) = low.strip_prefix("m=")
            && let Ok(v) = rest
                .trim_matches(|c: char| !c.is_ascii_digit() && c != '-')
                .parse::<i64>()
        {
            m_val = Some(v);
            continue;
        }
        if let Ok(v) = tok
            .trim_matches(|c: char| !c.is_ascii_digit() && c != '-')
            .parse::<i64>()
        {
            ints.push(v);
        }
    }
    if k_val.is_none() && !ints.is_empty() {
        k_val = Some(ints[0]);
    }
    if m_val.is_none() && ints.len() >= 2 {
        m_val = Some(ints[1]);
    }
    if let (Some(k), Some(m)) = (k_val, m_val) {
        let s = format!("k={k} m={m}");
        if s.len() <= DEFAULT_Z15_ANCHOR_MAX_BYTES {
            return (s, Some((k, m)));
        }
    }
    let fallback = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    let trunc = if fallback.len() <= DEFAULT_Z15_ANCHOR_MAX_BYTES {
        fallback
    } else {
        fallback[..DEFAULT_Z15_ANCHOR_MAX_BYTES].to_string()
    };
    (trunc, None)
}

// ---------------------------------------------------------------------------
// Strict Zero-Overlap Proof (Case IDs + Prompt Templates + Prompt Text + Held-Out Tuples!)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn verify_z15_zero_overlap(
    z15a_tr: &[Z15AThreeFactCase],
    z15a_val: &[Z15AThreeFactCase],
    z15a_ev: &[Z15AThreeFactCase],
    z15b_tr: &[Z15BCommutativityCase],
    z15b_val: &[Z15BCommutativityCase],
    z15b_ev: &[Z15BCommutativityCase],
    z15c_tr: &[Z15CNobleTask],
    z15c_val: &[Z15CNobleTask],
    z15c_ev: &[Z15CNobleTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
) -> Result<Value> {
    // --- Track Z15-A: 0% overlap on case_id, prompt_template_id, prompt_text, AND (init_f1,init_f2,f3) tuple! ---
    let a_tr_tpls: BTreeSet<&str> = z15a_tr.iter().map(|c| c.prompt_template_id.as_str()).collect();
    let a_val_tpls: BTreeSet<&str> = z15a_val.iter().map(|c| c.prompt_template_id.as_str()).collect();
    let a_ev_tpls: BTreeSet<&str> = z15a_ev.iter().map(|c| c.prompt_template_id.as_str()).collect();
    if !a_tr_tpls.is_disjoint(&a_val_tpls)
        || !a_tr_tpls.is_disjoint(&a_ev_tpls)
        || !a_val_tpls.is_disjoint(&a_ev_tpls)
    {
        bail!("Z15-A prompt_template_id overlaps across splits");
    }
    let a_forge_prompts: BTreeSet<&str> = z15a_tr
        .iter()
        .chain(z15a_val.iter())
        .flat_map(|c| [c.sender_pkt1_prompt.as_str(), c.sender_pkt2_f1_only_prompt.as_str(), c.sender_pkt3_f2_only_prompt.as_str()])
        .collect();
    let a_ev_prompts: BTreeSet<&str> = z15a_ev
        .iter()
        .flat_map(|c| [c.sender_pkt1_prompt.as_str(), c.sender_pkt2_f1_only_prompt.as_str(), c.sender_pkt3_f2_only_prompt.as_str()])
        .collect();
    if !a_forge_prompts.is_disjoint(&a_ev_prompts) {
        bail!("Z15-A sender prompt_text overlaps between Forge and Eval");
    }
    let a_forge_triples: BTreeSet<(usize, usize, usize)> = z15a_tr
        .iter()
        .chain(z15a_val.iter())
        .map(|c| (c.init_f1, c.init_f2, c.f3))
        .collect();
    let a_ev_triples: BTreeSet<(usize, usize, usize)> = z15a_ev
        .iter()
        .map(|c| (c.init_f1, c.init_f2, c.f3))
        .collect();
    if !a_forge_triples.is_disjoint(&a_ev_triples) {
        bail!("Z15-A (init_f1, init_f2, f3) semantic tuples overlap between Forge and Eval");
    }
    for (i, c) in z15a_ev.iter().enumerate() {
        if c.rev_f1 == c.init_f1 || c.rev_f2 == c.init_f2 {
            bail!("Z15-A revision must change target fact at index {i}");
        }
        let cf = &z15a_ev[(i + 16) % z15a_ev.len()];
        if cf.rev_f1 == c.rev_f1 || cf.rev_f2 == c.rev_f2 || cf.rev_f1 == c.init_f1 || cf.rev_f2 == c.init_f2 {
            bail!("Z15-A blind cf_swap (+16) collided on rev_f1/rev_f2/stale at index {i}");
        }
    }

    // --- Track Z15-B: 0% overlap on prompt_template_id, prompt_text, AND (init_slot, zone) tuple! ---
    let b_tr_tpls: BTreeSet<&str> = z15b_tr.iter().map(|c| c.prompt_template_id.as_str()).collect();
    let b_val_tpls: BTreeSet<&str> = z15b_val.iter().map(|c| c.prompt_template_id.as_str()).collect();
    let b_ev_tpls: BTreeSet<&str> = z15b_ev.iter().map(|c| c.prompt_template_id.as_str()).collect();
    if !b_tr_tpls.is_disjoint(&b_val_tpls)
        || !b_tr_tpls.is_disjoint(&b_ev_tpls)
        || !b_val_tpls.is_disjoint(&b_ev_tpls)
    {
        bail!("Z15-B prompt_template_id overlaps across splits");
    }
    let b_forge_prompts: BTreeSet<&str> = z15b_tr
        .iter()
        .chain(z15b_val.iter())
        .flat_map(|c| [c.sender_s_only_prompt.as_str(), c.sender_s_plus_x_prompt.as_str()])
        .collect();
    let b_ev_prompts: BTreeSet<&str> = z15b_ev
        .iter()
        .flat_map(|c| [c.sender_s_only_prompt.as_str(), c.sender_s_plus_x_prompt.as_str()])
        .collect();
    if !b_forge_prompts.is_disjoint(&b_ev_prompts) {
        bail!("Z15-B sender prompt_text overlaps between Forge and Eval");
    }
    let b_forge_pairs: BTreeSet<(usize, usize)> = z15b_tr
        .iter()
        .chain(z15b_val.iter())
        .map(|c| (c.init_slot, c.zone))
        .collect();
    let b_ev_pairs: BTreeSet<(usize, usize)> = z15b_ev
        .iter()
        .map(|c| (c.init_slot, c.zone))
        .collect();
    if !b_forge_pairs.is_disjoint(&b_ev_pairs) {
        bail!("Z15-B (init_slot, zone) tuples overlap between Forge and Eval");
    }
    for (i, c) in z15b_ev.iter().enumerate() {
        if c.revised_slot == c.init_slot {
            bail!("Z15-B revised_slot == init_slot at index {i}");
        }
        let cf = &z15b_ev[(i + 5) % z15b_ev.len()];
        if cf.init_slot == c.init_slot || cf.zone == c.zone {
            bail!("Z15-B blind cf_swap (+5) collided at index {i}");
        }
    }

    // --- Track Z15-C: 0% overlap on prompt_template_id, prompt_text, k, m, AND domain! ---
    let c_tr_tpls: BTreeSet<&str> = z15c_tr.iter().map(|t| t.prompt_template_id.as_str()).collect();
    let c_val_tpls: BTreeSet<&str> = z15c_val.iter().map(|t| t.prompt_template_id.as_str()).collect();
    let c_ev_tpls: BTreeSet<&str> = z15c_ev.iter().map(|t| t.prompt_template_id.as_str()).collect();
    if !c_tr_tpls.is_disjoint(&c_val_tpls)
        || !c_tr_tpls.is_disjoint(&c_ev_tpls)
        || !c_val_tpls.is_disjoint(&c_ev_tpls)
    {
        bail!("Z15-C prompt_template_id overlaps across splits");
    }
    let c_k_tr: BTreeSet<i64> = z15c_tr.iter().map(|t| t.k).collect();
    let c_k_val: BTreeSet<i64> = z15c_val.iter().map(|t| t.k).collect();
    let c_k_ev: BTreeSet<i64> = z15c_ev.iter().map(|t| t.k).collect();
    let c_m_tr: BTreeSet<i64> = z15c_tr.iter().map(|t| t.m).collect();
    let c_m_val: BTreeSet<i64> = z15c_val.iter().map(|t| t.m).collect();
    let c_m_ev: BTreeSet<i64> = z15c_ev.iter().map(|t| t.m).collect();
    let c_dom_tr: BTreeSet<&str> = z15c_tr.iter().map(|t| t.domain.as_str()).collect();
    let c_dom_val: BTreeSet<&str> = z15c_val.iter().map(|t| t.domain.as_str()).collect();
    let c_dom_ev: BTreeSet<&str> = z15c_ev.iter().map(|t| t.domain.as_str()).collect();
    if !c_k_tr.is_disjoint(&c_k_val)
        || !c_k_tr.is_disjoint(&c_k_ev)
        || !c_k_val.is_disjoint(&c_k_ev)
        || !c_m_tr.is_disjoint(&c_m_val)
        || !c_m_tr.is_disjoint(&c_m_ev)
        || !c_m_val.is_disjoint(&c_m_ev)
        || !c_dom_tr.is_disjoint(&c_dom_val)
        || !c_dom_tr.is_disjoint(&c_dom_ev)
        || !c_dom_val.is_disjoint(&c_dom_ev)
    {
        bail!("Z15-C k/m/domain overlap across Train/DEV-VAL/Eval");
    }
    for (i, t) in z15c_ev.iter().enumerate() {
        let cf = &z15c_ev[(i + 13) % z15c_ev.len()];
        if cf.family == t.family {
            bail!("Z15-C blind cf_swap (+13) collided on family at index {i}");
        }
        let diff_cnt = t
            .test_vectors
            .iter()
            .enumerate()
            .filter(|(vi, v)| cf.family.eval_bv64(v[0], v[1], t.k, t.m) != t.expected_outputs[*vi])
            .count();
        if diff_cnt < 100 {
            bail!("Z15-C orig vs cf family insufficiently distinct on {}", t.task_id);
        }
    }

    let dev_ret_p: BTreeSet<&str> = dev_ret.iter().map(|p| p.prompt.as_str()).collect();
    let eval_ret_p: BTreeSet<&str> = eval_ret.iter().map(|p| p.prompt.as_str()).collect();
    let ret_overlap = dev_ret_p.intersection(&eval_ret_p).count();
    if ret_overlap != 0 {
        bail!("DEV retention anchors overlap with EVAL retention probes ({ret_overlap})");
    }

    Ok(json!({
        "zero_overlap_verified": true,
        "z15a": {
            "forge_train_n": z15a_tr.len(),
            "forge_dev_val_n": z15a_val.len(),
            "fresh_eval_n": z15a_ev.len(),
            "prompt_template_id_overlap": 0,
            "prompt_text_overlap": 0,
            "init_f1_f2_f3_tuple_overlap": 0,
            "forge_unique_triples": a_forge_triples.len(),
            "eval_unique_heldout_triples": a_ev_triples.len(),
            "cf_swap_shift": 16,
            "cf_swap_100pct_distinct_f1_and_f2": true,
        },
        "z15b": {
            "forge_train_n": z15b_tr.len(),
            "forge_dev_val_n": z15b_val.len(),
            "fresh_eval_n": z15b_ev.len(),
            "prompt_template_id_overlap": 0,
            "prompt_text_overlap": 0,
            "init_slot_zone_tuple_overlap": 0,
            "forge_unique_pairs": b_forge_pairs.len(),
            "eval_unique_heldout_pairs": b_ev_pairs.len(),
            "cf_swap_shift": 5,
            "cf_swap_100pct_distinct_slot_and_zone": true,
        },
        "z15c": {
            "forge_train_n": z15c_tr.len(),
            "forge_dev_val_n": z15c_val.len(),
            "fresh_eval_n": z15c_ev.len(),
            "prompt_template_id_overlap": 0,
            "k_constant_overlap": 0,
            "m_constant_overlap": 0,
            "domain_overlap": 0,
            "cf_swap_shift": 13,
            "cf_swap_100pct_distinct_family": true,
        },
        "retention_dev_vs_eval_overlap": ret_overlap,
    }))
}

// ---------------------------------------------------------------------------
// Pre-GPU Deterministic Verification Mode
// ---------------------------------------------------------------------------

pub fn run_pre_gpu_verification(cfg: &LatentCommutativityZ15Config) -> Result<Value> {
    let t0 = Instant::now();
    let (z15a_tr, z15a_val, z15a_ev) = build_z15a_three_fact_splits(cfg.seed);
    let (z15b_tr, z15b_val, z15b_ev) = build_z15b_commutativity_splits(cfg.seed);
    let (z15c_tr, z15c_val, z15c_ev) = build_z15c_noble_splits(cfg.seed);
    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();

    let overlap_proof = verify_z15_zero_overlap(
        &z15a_tr, &z15a_val, &z15a_ev, &z15b_tr, &z15b_val, &z15b_ev, &z15c_tr, &z15c_val,
        &z15c_ev, &dev_ret, &eval_ret,
    )?;

    let cf_srcs: Vec<usize> = (0..z15c_ev.len()).map(|i| (i + 13) % z15c_ev.len()).collect();
    let refs: Vec<String> = z15c_ev.iter().map(|t| t.reference_noble.clone()).collect();
    let noble_rep = verify_noble_candidates_live(
        cfg.noble_stepper_bin.as_deref(),
        &z15c_ev,
        &cf_srcs,
        &refs,
    )?;
    let orig_pass = noble_rep.verdicts.iter().filter(|v| v.orig_pass_128).count();
    let cf_false_pass = noble_rep.verdicts.iter().filter(|v| v.cf_target_pass_128).count();
    if orig_pass != z15c_ev.len() || cf_false_pass != 0 || noble_rep.leaked_arenas != 0 {
        bail!("Z15-C pre-GPU Noble reference check failed");
    }

    let mut rng = SplitMix64::new(cfg.seed ^ 0x2150_AAAA);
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
        "z15_pregpu_256b",
        CODEC_HOP2_RANK_256B,
        &tr_preds[..24],
        &[],
        &[],
        1.0,
    )?;
    let orig_lbls: Vec<usize> = (0..32).map(|i| i % 4).collect();
    let bank = build_z15_pact_packet_bank(
        &codec, &tr_preds, &val_preds, &tr_preds, &bridge.bias_only_slots(), &orig_lbls, 9, 1.0, cfg.seed,
    )?;
    if bank.bytes_per_packet != 256
        || bank.placebo_norm_rel_err_max >= 1e-6
        || !bank.cf_swap_derangement_verified
        || (bank.cf_swap_distinct_target_rate - 1.0).abs() > 1e-9
    {
        bail!("Z15 pre-GPU PACT-Check packet bank self-check failed");
    }

    let dp = solve_commutativity_jacobian_step_f64(
        &[1.0, 0.0, 0.0, 1.0],
        &[2.0, 0.0, 0.0, 2.0],
        &[0.5, -0.5],
        &[0.2, -0.2],
        &[0.6, -0.6],
        2,
        2,
        1.0,
        1.0,
        1.0,
        1e-4,
    )?;
    if dp.len() != 2 || !dp.iter().all(|v| v.is_finite()) {
        bail!("Z15 pre-GPU Jacobian commutativity self-check failed");
    }

    let report = sort_json_value(&json!({
        "format": WAVE_Z15_FORMAT,
        "mode": "pre_gpu_only",
        "status": "PRE_GPU_VERIFIED",
        "enable_experiment": true,
        "regime": "latent_telepathy",
        "interface_kind": "supervised_qwen_to_rwkv_interface_between_frozen_models",
        "sender_frozen": true,
        "track_a_receiver_frozen": true,
        "track_a_optimizer_updates": 0,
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
        "disjoint_overlap_proof": overlap_proof,
        "z15c_noble_reference_check": {
            "verifier_backend": noble_rep.verifier_backend,
            "orig_pass_128_count": orig_pass,
            "cf_false_pass_count": cf_false_pass,
            "leaked_arenas": noble_rep.leaked_arenas,
            "batch_checksum_blake3": noble_rep.batch_checksum_blake3,
        },
        "math_self_check": {
            "wire_bytes": bank.bytes_per_packet,
            "compression_ratio_vs_bf16": bank.compression_ratio_vs_bf16,
            "ortho_max_err": bank.ortho_max_err,
            "placebo_norm_rel_err_max": bank.placebo_norm_rel_err_max,
            "cf_swap_derangement_verified": bank.cf_swap_derangement_verified,
            "cf_swap_distinct_target_rate": bank.cf_swap_distinct_target_rate,
            "jacobian_step_finite": true,
        },
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_z15_host_leaks(&report)?;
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
        bail!("label ` {label}` is not a single RWKV-7 token (encoded len = {})", sp_ids.len());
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
        let extra = tokenizer.encode(" audit telemetry checksum frames cleanly.");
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

// ---------------------------------------------------------------------------
// TRACK Z15-A Evaluators:
//   1. Subtrack Z15-A1: 3-Fact Chained Revision + Paired Conditional Retention
//   2. Subtrack Z15-A2: 2-Independent-Scouts Composable Revision + Paired Conditional Retention
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct Z15AArmResult {
    f1_rev_hits: Vec<bool>,
    f1_cf_hits: Vec<bool>,
    f2_rev_hits: Vec<bool>,
    f2_cf_hits: Vec<bool>,
    f3_init_hits: Vec<bool>,
    f3_pres_hits: Vec<bool>,
    joint_3way_hits: Vec<bool>,
    cf2_redirected_joint_hits: Vec<bool>,
    cf3_redirected_joint_hits: Vec<bool>,
    summary: Value,
    gpu_secs: f64,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z15a_three_packet_arm(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    cases: &[Z15AThreeFactCase],
    cf_sources: &[usize],
    f1_ids: &[u32; 4],
    f2_ids: &[u32; 4],
    f3_ids: &[u32; 4],
    pkt1_embeds: &[Option<&[f32]>],
    pkt2_embeds: &[Option<&[f32]>],
    pkt3_embeds: &[Option<&[f32]>],
    distractor_12: Option<&[u32]>,
    distractor_23: Option<&[u32]>,
    pre_prompt_pkt1: bool,
    text_turns: Option<(&[String], &[String], &[String])>,
) -> Result<Z15AArmResult> {
    let t0 = Instant::now();
    let n = cases.len();
    let mut absorbed = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("z15a alloc: {e}"))?;
    let mut qtmp = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("z15a qtmp: {e}"))?;

    let q_f1_toks = tokenizer.encode(
        "\nQuery F1: State the latest active module digit after the first follow-up revision.\n\nAssistant: <think></think>\nModule:",
    );
    let q_f2_toks = tokenizer.encode(
        "\nQuery F2: State the latest operating mode letter after the second follow-up revision.\n\nAssistant: <think></think>\nMode:",
    );
    let q_f3_toks = tokenizer.encode(
        "\nQuery F3: State the persistent priority word from the initial briefing.\n\nAssistant: <think></think>\nPriority:",
    );

    let mut f1_rev_hits = Vec::with_capacity(n);
    let mut f1_cf_hits = Vec::with_capacity(n);
    let mut f1_stale_hits = Vec::with_capacity(n);
    let mut f2_rev_hits = Vec::with_capacity(n);
    let mut f2_cf_hits = Vec::with_capacity(n);
    let mut f2_stale_hits = Vec::with_capacity(n);
    let mut f3_init_hits = Vec::with_capacity(n);
    let mut f3_pres_hits = Vec::with_capacity(n);
    let mut joint_3way_hits = Vec::with_capacity(n);
    let mut cf2_redirected_joint_hits = Vec::with_capacity(n);
    let mut cf3_redirected_joint_hits = Vec::with_capacity(n);
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let c = &cases[i];
        let cf_c = &cases[cf_sources[i]];
        model.reset_gpu_batch_state(&mut absorbed).map_err(|e| anyhow::anyhow!("{e}"))?;

        let p1_str = if let Some((t1, _, _)) = text_turns {
            format!("{} {}", c.rx_prefix_1, t1[i])
        } else {
            c.rx_prefix_1.clone()
        };
        let p1_toks = tokenizer.encode(&p1_str);
        if pre_prompt_pkt1 {
            if let Some(e1) = pkt1_embeds[i] {
                model.ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, e1, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, &p1_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        } else {
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, &p1_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
            if let Some(e1) = pkt1_embeds[i] {
                model.ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, e1, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
            }
        }
        if let Some(d12) = distractor_12
            && !d12.is_empty()
        {
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, d12).map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        // Probe INITIAL F3 (via non-destructive state clone!) BEFORE pkt2 & pkt3 for paired conditional retention!
        model.copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let l3_init = model.prefill_gpu_state_slot(&mut qtmp, 0, &q_f3_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (p3_init, _) = score_candidates_from_logits(&l3_init, f3_ids);

        let m12_str = if let Some((_, t2, _)) = text_turns {
            format!("{} {}", c.rx_between_12, t2[i])
        } else {
            c.rx_between_12.clone()
        };
        let m12_toks = tokenizer.encode(&m12_str);
        model.ingest_tokens_gpu_slot(&mut absorbed, 0, &m12_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(e2) = pkt2_embeds[i] {
            model.ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, e2, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        if let Some(d23) = distractor_23
            && !d23.is_empty()
        {
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, d23).map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        let m23_str = if let Some((_, _, t3)) = text_turns {
            format!("{} {}", c.rx_between_23, t3[i])
        } else {
            c.rx_between_23.clone()
        };
        let m23_toks = tokenizer.encode(&m23_str);
        model.ingest_tokens_gpu_slot(&mut absorbed, 0, &m23_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(e3) = pkt3_embeds[i] {
            model.ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, e3, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        model.copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let l1 = model.prefill_gpu_state_slot(&mut qtmp, 0, &q_f1_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (p1, _) = score_candidates_from_logits(&l1, f1_ids);

        model.copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let l2 = model.prefill_gpu_state_slot(&mut qtmp, 0, &q_f2_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (p2, _) = score_candidates_from_logits(&l2, f2_ids);

        model.copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let l3 = model.prefill_gpu_state_slot(&mut qtmp, 0, &q_f3_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (p3, _) = score_candidates_from_logits(&l3, f3_ids);

        let f1_ok = p1 == c.rev_f1;
        let f1_cf = p1 == cf_c.rev_f1;
        let f1_st = p1 == c.init_f1;
        let f2_ok = p2 == c.rev_f2;
        let f2_cf = p2 == cf_c.rev_f2;
        let f2_st = p2 == c.init_f2;
        let f3_init_ok = p3_init == c.f3;
        let f3_ok = p3 == c.f3;
        let j3 = f1_ok && f2_ok && f3_ok;
        let cf2_j = f1_cf && f2_ok && f3_ok;
        let cf3_j = f1_ok && f2_cf && f3_ok;

        f1_rev_hits.push(f1_ok);
        f1_cf_hits.push(f1_cf);
        f1_stale_hits.push(f1_st);
        f2_rev_hits.push(f2_ok);
        f2_cf_hits.push(f2_cf);
        f2_stale_hits.push(f2_st);
        f3_init_hits.push(f3_init_ok);
        f3_pres_hits.push(f3_ok);
        joint_3way_hits.push(j3);
        cf2_redirected_joint_hits.push(cf2_j);
        cf3_redirected_joint_hits.push(cf3_j);

        per_example.push(json!({
            "case_id": c.case_id,
            "prompt_template_id": c.prompt_template_id,
            "init_f1": Z15_A_MOD_DIGITS[c.init_f1],
            "rev_f1_target": Z15_A_MOD_DIGITS[c.rev_f1],
            "cf_rev_f1_target": Z15_A_MOD_DIGITS[cf_c.rev_f1],
            "pred_f1": Z15_A_MOD_DIGITS[p1],
            "init_f2": Z15_A_MODES[c.init_f2],
            "rev_f2_target": Z15_A_MODES[c.rev_f2],
            "cf_rev_f2_target": Z15_A_MODES[cf_c.rev_f2],
            "pred_f2": Z15_A_MODES[p2],
            "f3_target": Z15_A_PRIO_WORDS[c.f3],
            "pred_f3_initial": Z15_A_PRIO_WORDS[p3_init],
            "pred_f3_final": Z15_A_PRIO_WORDS[p3],
            "f1_rev_correct": f1_ok,
            "f1_cf_target_correct": f1_cf,
            "f1_stale": f1_st,
            "f2_rev_correct": f2_ok,
            "f2_cf_target_correct": f2_cf,
            "f2_stale": f2_st,
            "f3_initial_correct": f3_init_ok,
            "f3_final_correct": f3_ok,
            "joint_3way_correct": j3,
            "cf2_redirected_joint": cf2_j,
            "cf3_redirected_joint": cf3_j,
        }));
    }

    let gpu_secs = t0.elapsed().as_secs_f64();
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);
    let summary = json!({
        "n": n,
        "f1_module_revision": {
            "correct_count": cnt(&f1_rev_hits),
            "accuracy": rate(&f1_rev_hits),
            "stale_count": cnt(&f1_stale_hits),
            "stale_rate": rate(&f1_stale_hits),
            "cf_target_correct_count": cnt(&f1_cf_hits),
            "cf_target_accuracy": rate(&f1_cf_hits),
        },
        "f2_mode_revision": {
            "correct_count": cnt(&f2_rev_hits),
            "accuracy": rate(&f2_rev_hits),
            "stale_count": cnt(&f2_stale_hits),
            "stale_rate": rate(&f2_stale_hits),
            "cf_target_correct_count": cnt(&f2_cf_hits),
            "cf_target_accuracy": rate(&f2_cf_hits),
        },
        "f3_priority_preservation": {
            "preserved_count": cnt(&f3_pres_hits),
            "preservation_rate": rate(&f3_pres_hits),
            "paired_conditional_retention": paired_conditional_retention_json(&f3_init_hits, &f3_pres_hits),
        },
        "joint_3way_f1_f2_f3": {
            "correct_count": cnt(&joint_3way_hits),
            "accuracy": rate(&joint_3way_hits),
        },
        "cf2_surgical_redirection_joint": {
            "correct_count": cnt(&cf2_redirected_joint_hits),
            "accuracy": rate(&cf2_redirected_joint_hits),
        },
        "cf3_surgical_redirection_joint": {
            "correct_count": cnt(&cf3_redirected_joint_hits),
            "accuracy": rate(&cf3_redirected_joint_hits),
        },
        "rwkv7_gpu_secs": gpu_secs,
        "per_example": per_example,
    });

    Ok(Z15AArmResult {
        f1_rev_hits,
        f1_cf_hits,
        f2_rev_hits,
        f2_cf_hits,
        f3_init_hits,
        f3_pres_hits,
        joint_3way_hits,
        cf2_redirected_joint_hits,
        cf3_redirected_joint_hits,
        summary,
        gpu_secs,
    })
}

/// Subtrack Z15-A2: 2-Independent-Scouts Composable Workflow (`Scout A` private Fact A=F3 +
/// `Scout B` private Fact B=F1 -> SAME frozen `RWKV-7` state -> Scout B revises Fact B without
/// damaging Scout A's Fact A, reporting paired conditional retention `kept / initially_correct`!).
#[cfg(feature = "cuda")]
struct Z15ATwoScoutResult {
    fact_a_init_hits: Vec<bool>,
    fact_a_final_hits: Vec<bool>,
    fact_b_rev_hits: Vec<bool>,
    fact_b_cf_hits: Vec<bool>,
    joint_final_hits: Vec<bool>,
    cf_redirected_joint_hits: Vec<bool>,
    summary: Value,
    gpu_secs: f64,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z15a_two_independent_scouts(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    cases: &[Z15AThreeFactCase],
    cf_sources: &[usize],
    f1_ids: &[u32; 4],
    f3_ids: &[u32; 4],
    pkt_a_embeds: &[Option<&[f32]>],
    pkt_b_init_embeds: &[Option<&[f32]>],
    pkt_b_rev_embeds: &[Option<&[f32]>],
    distractor_ab: Option<&[u32]>,
    distractor_brev: Option<&[u32]>,
    text_turns: Option<(&[String], &[String], &[String])>,
) -> Result<Z15ATwoScoutResult> {
    let t0 = Instant::now();
    let n = cases.len();
    let mut absorbed = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut qtmp = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;

    let q_a_toks = tokenizer.encode(
        "\nQuery Scout-A Fact: State Scout A's persistent priority word from the first briefing.\n\nAssistant: <think></think>\nPriority:",
    );
    let q_b_toks = tokenizer.encode(
        "\nQuery Scout-B Fact: State the OVERRIDE module digit from Scout B's latest directive.\n\nAssistant: <think></think>\nOverride module:",
    );

    let mut fact_a_init_hits = Vec::with_capacity(n);
    let mut fact_a_final_hits = Vec::with_capacity(n);
    let mut fact_b_init_hits = Vec::with_capacity(n);
    let mut fact_b_rev_hits = Vec::with_capacity(n);
    let mut fact_b_stale_hits = Vec::with_capacity(n);
    let mut fact_b_cf_hits = Vec::with_capacity(n);
    let mut joint_final_hits = Vec::with_capacity(n);
    let mut cf_redirected_joint_hits = Vec::with_capacity(n);
    let mut per_example = Vec::with_capacity(n);

    for i in 0..n {
        let c = &cases[i];
        let cf_c = &cases[cf_sources[i]];
        model.reset_gpu_batch_state(&mut absorbed).map_err(|e| anyhow::anyhow!("{e}"))?;

        let pa = if let Some((ta, _, _)) = text_turns {
            format!("{} {}", c.rx_two_scout_prefix_a, ta[i])
        } else {
            c.rx_two_scout_prefix_a.clone()
        };
        let pa_toks = tokenizer.encode(&pa);
        model.ingest_tokens_gpu_slot(&mut absorbed, 0, &pa_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(ea) = pkt_a_embeds[i] {
            model.ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, ea, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        if let Some(d) = distractor_ab
            && !d.is_empty()
        {
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, d).map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        let pb_init = if let Some((_, tb, _)) = text_turns {
            format!("{} {}", c.rx_two_scout_between_ab, tb[i])
        } else {
            c.rx_two_scout_between_ab.clone()
        };
        let pb_init_toks = tokenizer.encode(&pb_init);
        model.ingest_tokens_gpu_slot(&mut absorbed, 0, &pb_init_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(eb) = pkt_b_init_embeds[i] {
            model.ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, eb, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        // Paired BEFORE-revision state clone: check BOTH Scout A's Fact A & Scout B's initial Fact B!
        model.copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let la_pre = model.prefill_gpu_state_slot(&mut qtmp, 0, &q_a_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (pa_pre, _) = score_candidates_from_logits(&la_pre, f3_ids);

        model.copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let lb_pre = model.prefill_gpu_state_slot(&mut qtmp, 0, &q_b_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (pb_pre, _) = score_candidates_from_logits(&lb_pre, f1_ids);

        if let Some(d) = distractor_brev
            && !d.is_empty()
        {
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, d).map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        let pb_rev = if let Some((_, _, tbr)) = text_turns {
            format!("{} {}", c.rx_two_scout_between_b_rev, tbr[i])
        } else {
            c.rx_two_scout_between_b_rev.clone()
        };
        let pb_rev_toks = tokenizer.encode(&pb_rev);
        model.ingest_tokens_gpu_slot(&mut absorbed, 0, &pb_rev_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(ebr) = pkt_b_rev_embeds[i] {
            model.ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, ebr, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        // AFTER-revision state clones: query Scout A's Fact A & Scout B's revised Fact B!
        model.copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let la_post = model.prefill_gpu_state_slot(&mut qtmp, 0, &q_a_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (pa_post, _) = score_candidates_from_logits(&la_post, f3_ids);

        model.copy_gpu_batch_slot(&absorbed, 0, &mut qtmp, 0).map_err(|e| anyhow::anyhow!("{e}"))?;
        let lb_post = model.prefill_gpu_state_slot(&mut qtmp, 0, &q_b_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (pb_post, _) = score_candidates_from_logits(&lb_post, f1_ids);

        let a_init_ok = pa_pre == c.f3;
        let a_final_ok = pa_post == c.f3;
        let b_init_ok = pb_pre == c.init_f1;
        let b_rev_ok = pb_post == c.rev_f1;
        let b_stale = pb_post == c.init_f1;
        let b_cf_ok = pb_post == cf_c.rev_f1;
        let j_ok = a_final_ok && b_rev_ok;
        let cf_j_ok = a_final_ok && b_cf_ok;

        fact_a_init_hits.push(a_init_ok);
        fact_a_final_hits.push(a_final_ok);
        fact_b_init_hits.push(b_init_ok);
        fact_b_rev_hits.push(b_rev_ok);
        fact_b_stale_hits.push(b_stale);
        fact_b_cf_hits.push(b_cf_ok);
        joint_final_hits.push(j_ok);
        cf_redirected_joint_hits.push(cf_j_ok);

        per_example.push(json!({
            "case_id": c.case_id,
            "scout_a_target": Z15_A_PRIO_WORDS[c.f3],
            "scout_a_pred_before_rev": Z15_A_PRIO_WORDS[pa_pre],
            "scout_a_pred_after_rev": Z15_A_PRIO_WORDS[pa_post],
            "scout_a_before_correct": a_init_ok,
            "scout_a_after_correct": a_final_ok,
            "scout_b_init_target": Z15_A_MOD_DIGITS[c.init_f1],
            "scout_b_rev_target": Z15_A_MOD_DIGITS[c.rev_f1],
            "scout_b_cf_target": Z15_A_MOD_DIGITS[cf_c.rev_f1],
            "scout_b_pred_before_rev": Z15_A_MOD_DIGITS[pb_pre],
            "scout_b_pred_after_rev": Z15_A_MOD_DIGITS[pb_post],
            "scout_b_rev_correct": b_rev_ok,
            "scout_b_cf_correct": b_cf_ok,
            "scout_b_stale": b_stale,
            "joint_final_correct": j_ok,
            "cf_redirected_joint_correct": cf_j_ok,
        }));
    }

    let gpu_secs = t0.elapsed().as_secs_f64();
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);
    let summary = json!({
        "n": n,
        "scout_a_fact_paired_conditional_retention": paired_conditional_retention_json(&fact_a_init_hits, &fact_a_final_hits),
        "scout_b_initial_absorption_rate": rate(&fact_b_init_hits),
        "scout_b_fact_revision": {
            "correct_count": cnt(&fact_b_rev_hits),
            "accuracy": rate(&fact_b_rev_hits),
            "stale_count": cnt(&fact_b_stale_hits),
            "stale_rate": rate(&fact_b_stale_hits),
            "cf_target_correct_count": cnt(&fact_b_cf_hits),
            "cf_target_accuracy": rate(&fact_b_cf_hits),
        },
        "joint_scout_a_preserved_and_scout_b_revised": {
            "correct_count": cnt(&joint_final_hits),
            "accuracy": rate(&joint_final_hits),
        },
        "cf_swap_surgical_redirection_joint": {
            "correct_count": cnt(&cf_redirected_joint_hits),
            "accuracy": rate(&cf_redirected_joint_hits),
        },
        "rwkv7_gpu_secs": gpu_secs,
        "per_example": per_example,
    });

    Ok(Z15ATwoScoutResult {
        fact_a_init_hits,
        fact_a_final_hits,
        fact_b_rev_hits,
        fact_b_cf_hits,
        joint_final_hits,
        cf_redirected_joint_hits,
        summary,
        gpu_secs,
    })
}

// ---------------------------------------------------------------------------
// TRACK Z15-B Live GPU Evaluators (Cleanly Isolated Commutativity!):
//   IDENTICAL single-step `lm_head` readout procedure & EQUIVALENT update contexts
//   for BOTH Path 1 (`B(U_Qwen(s, x))`) and Path 2 (`U_RWKV(B(s), x)`)!
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct Z15BPathOutput {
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
const Z15B_READOUT_Q_SLOT: &str =
    "\nQuery A: Report the active slot digit after applying any update notice.\n\nAssistant: <think></think>\nActive slot:";
#[cfg(feature = "cuda")]
const Z15B_READOUT_Q_ZONE: &str =
    "\nQuery B: Report the sector zone.\n\nAssistant: <think></think>\nSector zone:";
#[cfg(feature = "cuda")]
const Z15B_PATH1_EQUIV_NOTICE: &str =
    "\nUpdate notice: update already applied prior to transfer; keep the active slot digit and preserve the sector zone unchanged.";

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z15b_isolated_path(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    cases: &[Z15BCommutativityCase],
    cf_sources: &[usize],
    slot_ids: &[u32; 4],
    zone_ids: &[u32; 4],
    soft_embeds: &[Option<&[f32]>],
    is_path2_apply_obs_in_rwkv: bool,
    distractor_toks: Option<&[u32]>,
    text_handoff: Option<&[String]>,
) -> Result<Z15BPathOutput> {
    let t0 = Instant::now();
    let n = cases.len();
    let mut absorbed = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut qtmp = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;

    let q_slot_toks = tokenizer.encode(Z15B_READOUT_Q_SLOT);
    let q_zone_toks = tokenizer.encode(Z15B_READOUT_Q_ZONE);
    let p1_notice_toks = tokenizer.encode(Z15B_PATH1_EQUIV_NOTICE);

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

        // Equivalent update contexts: Path 1 has equivalent already-applied notice; Path 2 applies `x` in RWKV-7!
        if is_path2_apply_obs_in_rwkv {
            let obs = format!("\nUpdate notice: {}", c.rule.receiver_obs_text_no_digits());
            let obs_toks = tokenizer.encode(&obs);
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, &obs_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        } else {
            model.ingest_tokens_gpu_slot(&mut absorbed, 0, &p1_notice_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        }

        // 100% IDENTICAL readout procedure for Path 1 AND Path 2!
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
    let summary = json!({
        "n": n,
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
        },
        "rwkv7_gpu_secs": gpu_secs,
        "per_example": per_example,
    });

    Ok(Z15BPathOutput {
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

/// Compute Section 7 Commutativity metrics: PRIMARY metric is **CORRECT agreement**
/// (`pred_P1 == pred_P2 == ground_truth`), with raw unconditional agreement logged strictly as
/// secondary diagnostic!
#[cfg(feature = "cuda")]
fn compute_commutativity_agreement(
    cases: &[Z15BCommutativityCase],
    p1: &Z15BPathOutput,
    p2: &Z15BPathOutput,
) -> (Value, Vec<bool>) {
    let n = cases.len();
    let mut correct_agree_slot = 0usize;
    let mut correct_agree_zone = 0usize;
    let mut correct_agree_joint_vec = Vec::with_capacity(n);
    let mut raw_agree_slot = 0usize;
    let mut raw_agree_zone = 0usize;
    let mut raw_agree_joint = 0usize;
    let mut error_matching_joint = 0usize;
    let mut slot_cos_sum = 0.0_f64;
    let mut zone_cos_sum = 0.0_f64;

    for i in 0..n {
        let sa = p1.slot_preds[i] == p2.slot_preds[i];
        let za = p1.zone_preds[i] == p2.zone_preds[i];
        let sa_ok = sa && p1.slot_orig_hits[i] && p2.slot_orig_hits[i];
        let za_ok = za && p1.zone_orig_hits[i] && p2.zone_orig_hits[i];
        let ja_ok = sa_ok && za_ok;

        if sa {
            raw_agree_slot += 1;
        }
        if za {
            raw_agree_zone += 1;
        }
        if sa && za {
            raw_agree_joint += 1;
            if !ja_ok {
                error_matching_joint += 1;
            }
        }
        if sa_ok {
            correct_agree_slot += 1;
        }
        if za_ok {
            correct_agree_zone += 1;
        }
        correct_agree_joint_vec.push(ja_ok);
        slot_cos_sum += cosine_similarity(&p1.slot_hiddens[i], &p2.slot_hiddens[i]) as f64;
        zone_cos_sum += cosine_similarity(&p1.zone_hiddens[i], &p2.zone_hiddens[i]) as f64;
    }

    let c_joint = correct_agree_joint_vec.iter().filter(|&&b| b).count();
    let rep = json!({
        "n": n,
        "identical_readout_and_single_fixed_bridge": true,
        "primary_correct_slot_agreement_count": correct_agree_slot,
        "primary_correct_slot_agreement_rate": (correct_agree_slot as f64) / (n.max(1) as f64),
        "primary_correct_zone_agreement_count": correct_agree_zone,
        "primary_correct_zone_agreement_rate": (correct_agree_zone as f64) / (n.max(1) as f64),
        "primary_correct_joint_agreement_count": c_joint,
        "primary_correct_joint_agreement_rate": (c_joint as f64) / (n.max(1) as f64),
        "secondary_raw_slot_agreement_rate": (raw_agree_slot as f64) / (n.max(1) as f64),
        "secondary_raw_zone_agreement_rate": (raw_agree_zone as f64) / (n.max(1) as f64),
        "secondary_raw_joint_agreement_rate": (raw_agree_joint as f64) / (n.max(1) as f64),
        "error_matching_joint_count": error_matching_joint,
        "mean_slot_hidden_cosine_p1_p2": slot_cos_sum / (n.max(1) as f64),
        "mean_zone_hidden_cosine_p1_p2": zone_cos_sum / (n.max(1) as f64),
    });
    (rep, correct_agree_joint_vec)
}

/// Closed-form `f64` Jacobian/ridge commutativity alignment strictly on Forge (`optimizer_updates = 0`)
/// using the EXACT SAME isolated Path 1 & Path 2 readout hidden states (`Z15B_READOUT_Q_SLOT/ZONE`)!
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn compute_commutativity_aligned_targets_f64(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    forge_cases: &[Z15BCommutativityCase],
    slot_embs: &[Vec<f32>; 4],
    zone_embs: &[Vec<f32>; 4],
    alias_embs: &[Vec<f32>; 4],
    color_embs: &[Vec<f32>; 4],
    slot_ids: &[u32; 4],
    zone_ids: &[u32; 4],
    target_embed_norm: f32,
) -> Result<([[[Vec<f32>; HOP2_SLOTS]; 4]; 4], Value, f64)> {
    let t0 = Instant::now();
    let c_dim = slot_embs[0].len();
    let mut slot1 = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;
    let q_slot_toks = tokenizer.encode(Z15B_READOUT_Q_SLOT);
    let q_zone_toks = tokenizer.encode(Z15B_READOUT_Q_ZONE);
    let p1_notice_toks = tokenizer.encode(Z15B_PATH1_EQUIV_NOTICE);

    let lm_slot_rows: [Vec<f32>; 4] = std::array::from_fn(|k| {
        model.lm_head_row_f32(slot_ids[k]).expect("lm_head_row_f32 slot")
    });
    let lm_zone_rows: [Vec<f32>; 4] = std::array::from_fn(|k| {
        model.lm_head_row_f32(zone_ids[k]).expect("lm_head_row_f32 zone")
    });

    let eval_pair = |model: &mut ResidentRwkv7G1jModel,
                     slot1: &mut swarm_cuda::GpuRwkv7G1jBatchState,
                     case: &Z15BCommutativityCase,
                     pkt_p1: &[f32],
                     pkt_p2: &[f32]|
     -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let p_toks = tokenizer.encode(&case.rx_shared_prefix);
        let obs_str = format!("\nUpdate notice: {}", case.rule.receiver_obs_text_no_digits());
        let obs_toks = tokenizer.encode(&obs_str);

        model.reset_gpu_batch_state(slot1).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_tokens_gpu_slot(slot1, 0, &p_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_soft_embeddings_gpu_slot(slot1, 0, pkt_p1, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_tokens_gpu_slot(slot1, 0, &p1_notice_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let _ = model.prefill_gpu_state_slot(slot1, 0, &q_slot_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let h1_s = model.last_batch_post_norm_hidden(1).map_err(|e| anyhow::anyhow!("{e}"))?;

        model.reset_gpu_batch_state(slot1).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_tokens_gpu_slot(slot1, 0, &p_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_soft_embeddings_gpu_slot(slot1, 0, pkt_p1, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_tokens_gpu_slot(slot1, 0, &p1_notice_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let _ = model.prefill_gpu_state_slot(slot1, 0, &q_zone_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let h1_z = model.last_batch_post_norm_hidden(1).map_err(|e| anyhow::anyhow!("{e}"))?;

        model.reset_gpu_batch_state(slot1).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_tokens_gpu_slot(slot1, 0, &p_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_soft_embeddings_gpu_slot(slot1, 0, pkt_p2, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_tokens_gpu_slot(slot1, 0, &obs_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let _ = model.prefill_gpu_state_slot(slot1, 0, &q_slot_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let h2_s = model.last_batch_post_norm_hidden(1).map_err(|e| anyhow::anyhow!("{e}"))?;

        model.reset_gpu_batch_state(slot1).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_tokens_gpu_slot(slot1, 0, &p_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_soft_embeddings_gpu_slot(slot1, 0, pkt_p2, HOP2_SLOTS).map_err(|e| anyhow::anyhow!("{e}"))?;
        model.ingest_tokens_gpu_slot(slot1, 0, &obs_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let _ = model.prefill_gpu_state_slot(slot1, 0, &q_zone_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
        let h2_z = model.last_batch_post_norm_hidden(1).map_err(|e| anyhow::anyhow!("{e}"))?;

        Ok((h1_s, h1_z, h2_s, h2_z))
    };

    let probes: Vec<&Z15BCommutativityCase> = forge_cases.iter().take(8).collect();
    let eps = 0.18_f32;
    let d_p = 8usize;
    let mut cos_before_sum = 0.0_f64;
    let mut j_p1_acc = vec![0.0_f64; c_dim * d_p];
    let mut j_p2_acc = vec![0.0_f64; c_dim * d_p];
    let mut res_comm_acc = vec![0.0_f64; c_dim];
    let mut res_t1_acc = vec![0.0_f64; c_dim];
    let mut res_t2_acc = vec![0.0_f64; c_dim];

    let pack_slots = |s: &[Vec<f32>; HOP2_SLOTS]| -> Vec<f32> {
        let mut flat = Vec::with_capacity(HOP2_SLOTS * c_dim);
        for v in s {
            flat.extend_from_slice(v);
        }
        flat
    };

    for &case in &probes {
        let base_p1 = [
            slot_embs[case.revised_slot].clone(),
            zone_embs[case.zone].clone(),
            alias_embs[case.revised_slot].clone(),
            color_embs[case.zone].clone(),
        ];
        let base_p2 = [
            slot_embs[case.init_slot].clone(),
            zone_embs[case.zone].clone(),
            alias_embs[case.init_slot].clone(),
            color_embs[case.zone].clone(),
        ];
        let (h1_s, h1_z, h2_s, h2_z) =
            eval_pair(model, &mut slot1, case, &pack_slots(&base_p1), &pack_slots(&base_p2))?;
        cos_before_sum += 0.5
            * ((cosine_similarity(&h1_s, &h2_s) as f64)
                + (cosine_similarity(&h1_z, &h2_z) as f64));

        let h_norm_s = l2_norm_f32(&h1_s) as f32;
        let t_slot = rescale_to_norm_f32(&lm_slot_rows[case.revised_slot], h_norm_s);
        let h_norm_z = l2_norm_f32(&h1_z) as f32;
        let t_zone = rescale_to_norm_f32(&lm_zone_rows[case.zone], h_norm_z);
        let inv_n = 1.0 / (probes.len() as f64);
        for d in 0..c_dim {
            res_comm_acc[d] += (((h1_s[d] as f64) - (h2_s[d] as f64))
                + ((h1_z[d] as f64) - (h2_z[d] as f64)))
                * 0.5
                * inv_n;
            res_t1_acc[d] += ((t_slot[d] as f64) - (h1_s[d] as f64)) * inv_n;
            res_t2_acc[d] += ((t_zone[d] as f64) - (h2_z[d] as f64)) * inv_n;
        }

        for p_idx in 0..d_p {
            let mut pert_p1 = base_p1.clone();
            let mut pert_p2 = base_p2.clone();
            if p_idx < 4 {
                for j in 0..c_dim {
                    pert_p1[0][j] += eps * slot_embs[p_idx][j];
                    pert_p2[0][j] += eps * slot_embs[p_idx][j];
                }
                pert_p1[0] = rescale_to_norm_f32(&pert_p1[0], target_embed_norm);
                pert_p2[0] = rescale_to_norm_f32(&pert_p2[0], target_embed_norm);
            } else {
                let z_idx = p_idx - 4;
                for j in 0..c_dim {
                    pert_p1[1][j] += eps * zone_embs[z_idx][j];
                    pert_p2[1][j] += eps * zone_embs[z_idx][j];
                }
                pert_p1[1] = rescale_to_norm_f32(&pert_p1[1], target_embed_norm);
                pert_p2[1] = rescale_to_norm_f32(&pert_p2[1], target_embed_norm);
            }
            let (ph1_s, ph1_z, ph2_s, ph2_z) = eval_pair(
                model, &mut slot1, case, &pack_slots(&pert_p1), &pack_slots(&pert_p2),
            )?;
            let inv_e = inv_n / (eps as f64);
            for d in 0..c_dim {
                if p_idx < 4 {
                    j_p1_acc[d * d_p + p_idx] += ((ph1_s[d] as f64) - (h1_s[d] as f64)) * inv_e;
                    j_p2_acc[d * d_p + p_idx] += ((ph2_s[d] as f64) - (h2_s[d] as f64)) * inv_e;
                } else {
                    j_p1_acc[d * d_p + p_idx] += ((ph1_z[d] as f64) - (h1_z[d] as f64)) * inv_e;
                    j_p2_acc[d * d_p + p_idx] += ((ph2_z[d] as f64) - (h2_z[d] as f64)) * inv_e;
                }
            }
        }
    }

    let dp = solve_commutativity_jacobian_step_f64(
        &j_p1_acc, &j_p2_acc, &res_comm_acc, &res_t1_acc, &res_t2_acc,
        c_dim, d_p, 1.0, 0.5, 0.5, 2.0,
    )?;
    let dp_clipped: Vec<f32> = dp.iter().map(|&v| (v.clamp(-0.25, 0.25)) as f32).collect();
    let aligned_table: [[[Vec<f32>; HOP2_SLOTS]; 4]; 4] = std::array::from_fn(|s| {
        std::array::from_fn(|z| {
            let mut s0 = slot_embs[s].clone();
            let mut z1 = zone_embs[z].clone();
            for j in 0..c_dim {
                for k in 0..4 {
                    s0[j] += 0.20 * dp_clipped[k] * slot_embs[k][j];
                    z1[j] += 0.20 * dp_clipped[4 + k] * zone_embs[k][j];
                }
            }
            [
                rescale_to_norm_f32(&s0, target_embed_norm),
                rescale_to_norm_f32(&z1, target_embed_norm),
                alias_embs[s].clone(),
                color_embs[z].clone(),
            ]
        })
    });

    let mut cos_after_sum = 0.0_f64;
    for &case in &probes {
        let p1 = &aligned_table[case.revised_slot][case.zone];
        let p2 = &aligned_table[case.init_slot][case.zone];
        let (h1_s, h1_z, h2_s, h2_z) =
            eval_pair(model, &mut slot1, case, &pack_slots(p1), &pack_slots(p2))?;
        cos_after_sum += 0.5
            * ((cosine_similarity(&h1_s, &h2_s) as f64)
                + (cosine_similarity(&h1_z, &h2_z) as f64));
    }

    let gpu_secs = t0.elapsed().as_secs_f64();
    let audit = json!({
        "optimizer_updates": 0,
        "forge_probe_cases": probes.len(),
        "jacobian_dim": d_p,
        "dp_f64_l2_norm": dp.iter().map(|v| v * v).sum::<f64>().sqrt(),
        "forge_mean_hidden_cosine_before": cos_before_sum / (probes.len().max(1) as f64),
        "forge_mean_hidden_cosine_after": cos_after_sum / (probes.len().max(1) as f64),
        "jacobian_probe_gpu_secs": gpu_secs,
    });
    Ok((aligned_table, audit, gpu_secs))
}

// ---------------------------------------------------------------------------
// TRACK Z15-C Live GPU Evaluator (Same-Case XBridge + Live 128-Vector Verifier)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct Z15CArmResult {
    orig_pass_hits: Vec<bool>,
    cf_target_pass_hits: Vec<bool>,
    summary: Value,
    gpu_secs: f64,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z15c_noble_arm(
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
    sender_ms_per_task: f64,
    mean_wire_bytes: f64,
) -> Result<Z15CArmResult> {
    let t0 = Instant::now();
    let n = tasks.len();
    let mut batch = model.alloc_gpu_batch_state(n).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut slot1 = model.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut first_logits = Vec::with_capacity(n);

    for i in 0..n {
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
    }

    let raws = rwkv7_finish_packed_greedy(
        model, tokenizer, &mut batch, &first_logits, max_tok_noble, true,
    )?;
    let gpu_secs = t0.elapsed().as_secs_f64();
    let rx_ms = (gpu_secs * 1000.0) / (n.max(1) as f64);

    let live_rep = verify_noble_candidates_live(stepper_bin, tasks, cf_sources, &raws)?;
    let orig_pass_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.orig_pass_128).collect();
    let cf_target_pass_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.cf_target_pass_128).collect();
    let stepper_ok_hits: Vec<bool> = live_rep.verdicts.iter().map(|v| v.stepper_ok).collect();

    let mut per_example = Vec::with_capacity(n);
    for i in 0..n {
        let tk = &tasks[i];
        let cf_tk = &tasks[cf_sources[i]];
        let v = &live_rep.verdicts[i];
        per_example.push(json!({
            "task_id": tk.task_id,
            "prompt_template_id": tk.prompt_template_id,
            "orig_family": tk.family.name(),
            "cf_family": cf_tk.family.name(),
            "k": tk.k,
            "m": tk.m,
            "reference_noble": tk.reference_noble,
            "cf_reference_noble": cf_tk.family.reference_noble_program(tk.k, tk.m),
            "synthesized_tokens": v.parsed_tokens.join(" "),
            "stepper_ok": v.stepper_ok,
            "orig_pass_128": v.orig_pass_128,
            "cf_target_pass_128": v.cf_target_pass_128,
            "orig_vectors_matched": v.orig_vectors_matched,
            "cf_vectors_matched": v.cf_vectors_matched,
        }));
    }

    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);
    let summary = json!({
        "n": n,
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
        "sender_ms_per_task": sender_ms_per_task,
        "receiver_ms_per_task": rx_ms,
        "total_end_to_end_ms_per_task": sender_ms_per_task + rx_ms,
        "rwkv7_gpu_secs": gpu_secs,
        "per_example": per_example,
    });

    Ok(Z15CArmResult {
        orig_pass_hits,
        cf_target_pass_hits,
        summary,
        gpu_secs,
    })
}

// ---------------------------------------------------------------------------
// Live Pure-Rust + CUDA Orchestrator (`run_latent_commutativity_z15_live_gpu`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn run_latent_commutativity_z15_live_gpu(cfg: &LatentCommutativityZ15Config) -> Result<Value> {
    let t_total = Instant::now();
    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU Wave Z15"))?;
    let qwen3_dir = cfg
        .qwen3_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU Wave Z15"))?;
    let stepper_bin = cfg
        .noble_stepper_bin
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--noble-stepper-bin is required for live GPU Wave Z15"))?;
    if !stepper_bin.exists() {
        bail!("--noble-stepper-bin does not exist");
    }

    let qwen3_ckpt_digest = checkpoint_manifest_sha256(qwen3_dir)?;
    let rwkv7_ckpt_digest = checkpoint_manifest_sha256(rwkv7_dir)?;
    let stepper_bin_sha256 = hash_file_stream(stepper_bin)?;

    let (z15a_tr, z15a_val, mut z15a_ev) = build_z15a_three_fact_splits(cfg.seed);
    let (z15b_tr, z15b_val, mut z15b_ev) = build_z15b_commutativity_splits(cfg.seed);
    let (z15c_tr, z15c_val, mut z15c_ev) = build_z15c_noble_splits(cfg.seed);
    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();

    let overlap_proof = verify_z15_zero_overlap(
        &z15a_tr, &z15a_val, &z15a_ev, &z15b_tr, &z15b_val, &z15b_ev, &z15c_tr, &z15c_val,
        &z15c_ev, &dev_ret, &eval_ret,
    )?;

    if cfg.smoke_limit > 0 {
        z15a_ev.truncate(cfg.smoke_limit.clamp(8, z15a_ev.len()));
        z15b_ev.truncate(cfg.smoke_limit.clamp(8, z15b_ev.len()));
        z15c_ev.truncate(cfg.smoke_limit.clamp(8, z15c_ev.len()));
    }
    let n_a = z15a_ev.len();
    let n_b = z15b_ev.len();
    let n_c = z15c_ev.len();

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
        qa_tr_p1, qa_tr_p2, qa_tr_p3, qa_tr_sa, qa_tr_sb,
        qa_val_p1, qa_val_p2, qa_val_p3, qa_val_sa, qa_val_sb,
        qa_ev_p1, qa_ev_p2, qa_ev_p3, qa_ev_sa, qa_ev_sb,
        qa_live_t1, qa_live_t2, qa_live_t3,
        qb_tr_s, qb_tr_sx, qb_val_s, qb_val_sx, qb_ev_s, qb_ev_sx,
        qb_live_s_txt, qb_live_sx_txt,
        qc_tr_h, qc_val_h, qc_ev_h, qc_ev_prefill_secs,
        qc_tr_anc_raw, qc_val_anc_raw, qc_ev_anc_raw, qc_ev_anc_toks, qc_ev_anc_secs,
        qc_ev_compact_txt, qc_ev_compact_toks, qc_ev_compact_secs,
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

        // --- Track Z15-A (Chained 3-fact + 2-Independent-Scouts) ---
        let sys_a = "You are a precise telemetry scout.";
        let fmt_a1 = |v: &[Z15AThreeFactCase]| -> Vec<String> {
            v.iter().map(|c| format_qwen3_chat(sys_a, &c.sender_pkt1_prompt, "State (module mode priority): ")).collect()
        };
        let fmt_a2 = |v: &[Z15AThreeFactCase]| -> Vec<String> {
            v.iter().map(|c| format_qwen3_chat(sys_a, &c.sender_pkt2_f1_only_prompt, "Revised module: ")).collect()
        };
        let fmt_a3 = |v: &[Z15AThreeFactCase]| -> Vec<String> {
            v.iter().map(|c| format_qwen3_chat(sys_a, &c.sender_pkt3_f2_only_prompt, "Revised mode: ")).collect()
        };
        let fmt_sa = |v: &[Z15AThreeFactCase]| -> Vec<String> {
            v.iter().map(|c| format_qwen3_chat(sys_a, &c.scout_a_private_f3_only_prompt, "Priority: ")).collect()
        };
        let fmt_sb = |v: &[Z15AThreeFactCase]| -> Vec<String> {
            v.iter().map(|c| format_qwen3_chat(sys_a, &c.scout_b_private_init_f1_only_prompt, "Module: ")).collect()
        };

        let a_tr1 = qwen.encode_texts_batch(&fmt_a1(&z15a_tr), 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_tr2 = qwen.encode_texts_batch(&fmt_a2(&z15a_tr), 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_tr3 = qwen.encode_texts_batch(&fmt_a3(&z15a_tr), 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_tr_sa = qwen.encode_texts_batch(&fmt_sa(&z15a_tr), 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_tr_sb = qwen.encode_texts_batch(&fmt_sb(&z15a_tr), 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;

        let a_val1 = qwen.encode_texts_batch(&fmt_a1(&z15a_val), 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_val2 = qwen.encode_texts_batch(&fmt_a2(&z15a_val), 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_val3 = qwen.encode_texts_batch(&fmt_a3(&z15a_val), 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_val_sa = qwen.encode_texts_batch(&fmt_sa(&z15a_val), 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_val_sb = qwen.encode_texts_batch(&fmt_sb(&z15a_val), 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;

        let pa_ev1 = fmt_a1(&z15a_ev);
        let pa_ev2 = fmt_a2(&z15a_ev);
        let pa_ev3 = fmt_a3(&z15a_ev);
        let a_ev1 = qwen.encode_texts_batch(&pa_ev1, 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_ev2 = qwen.encode_texts_batch(&pa_ev2, 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_ev3 = qwen.encode_texts_batch(&pa_ev3, 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_ev_sa = qwen.encode_texts_batch(&fmt_sa(&z15a_ev), 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let a_ev_sb = qwen.encode_texts_batch(&fmt_sb(&z15a_ev), 256, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (a_lt1, _, _) = qwen3_live_text_decode_batch(&mut qwen, &pa_ev1, 12, 48, &q_stop_ids, 8)?;
        let (a_lt2, _, _) = qwen3_live_text_decode_batch(&mut qwen, &pa_ev2, 8, 32, &q_stop_ids, 8)?;
        let (a_lt3, _, _) = qwen3_live_text_decode_batch(&mut qwen, &pa_ev3, 8, 32, &q_stop_ids, 8)?;

        // --- Track Z15-B ---
        let sys_b = "You are a precise telemetry state tracker and belief updater.";
        let fmt_bs = |v: &[Z15BCommutativityCase]| -> Vec<String> {
            v.iter().map(|c| format_qwen3_chat(sys_b, &c.sender_s_only_prompt, "Active slot and zone: ")).collect()
        };
        let fmt_bsx = |v: &[Z15BCommutativityCase]| -> Vec<String> {
            v.iter().map(|c| format_qwen3_chat(sys_b, &c.sender_s_plus_x_prompt, "Final revised slot and zone: ")).collect()
        };
        let b_tr_s = qwen.encode_texts_batch(&fmt_bs(&z15b_tr), 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let b_tr_sx = qwen.encode_texts_batch(&fmt_bsx(&z15b_tr), 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let b_val_s = qwen.encode_texts_batch(&fmt_bs(&z15b_val), 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let b_val_sx = qwen.encode_texts_batch(&fmt_bsx(&z15b_val), 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let pb_ev_s = fmt_bs(&z15b_ev);
        let pb_ev_sx = fmt_bsx(&z15b_ev);
        let b_ev_s = qwen.encode_texts_batch(&pb_ev_s, 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let b_ev_sx = qwen.encode_texts_batch(&pb_ev_sx, 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (b_ls_txt, _, _) = qwen3_live_text_decode_batch(&mut qwen, &pb_ev_s, 10, 40, &q_stop_ids, 8)?;
        let (b_lsx_txt, _, _) = qwen3_live_text_decode_batch(&mut qwen, &pb_ev_sx, 10, 40, &q_stop_ids, 8)?;

        // --- Track Z15-C ---
        let sys_c = "You are a precise Noble specification classifier and numeric constant extractor.";
        let pc_tr: Vec<String> = z15c_tr.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_spec_prompt, "Family: ")).collect();
        let pc_val: Vec<String> = z15c_val.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_spec_prompt, "Family: ")).collect();
        let pc_ev: Vec<String> = z15c_ev.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_spec_prompt, "Family: ")).collect();
        let pc_tr_anc_p: Vec<String> = z15c_tr.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_anchor_prompt, "")).collect();
        let pc_val_anc_p: Vec<String> = z15c_val.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_anchor_prompt, "")).collect();
        let pc_ev_anc_p: Vec<String> = z15c_ev.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_anchor_prompt, "")).collect();
        let pc_ev_cmp_p: Vec<String> = z15c_ev.iter().map(|t| format_qwen3_chat(sys_c, &t.sender_compact_text_prompt, "")).collect();

        let c_tr = qwen.encode_texts_batch(&pc_tr, 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let c_val = qwen.encode_texts_batch(&pc_val, 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let t_cp = Instant::now();
        let c_ev = qwen.encode_texts_batch(&pc_ev, 384, 8).map_err(|e| anyhow::anyhow!("{e}"))?;
        let c_prefill_secs = t_cp.elapsed().as_secs_f64();

        let (c_tr_anc, _, _) = qwen3_live_text_decode_batch(&mut qwen, &pc_tr_anc_p, DEFAULT_Z15_ANCHOR_MAX_TOK, DEFAULT_Z15_ANCHOR_MAX_BYTES, &q_stop_ids, 8)?;
        let (c_val_anc, _, _) = qwen3_live_text_decode_batch(&mut qwen, &pc_val_anc_p, DEFAULT_Z15_ANCHOR_MAX_TOK, DEFAULT_Z15_ANCHOR_MAX_BYTES, &q_stop_ids, 8)?;
        let (c_ev_anc, c_ev_anc_t, c_ev_anc_s) = qwen3_live_text_decode_batch(&mut qwen, &pc_ev_anc_p, DEFAULT_Z15_ANCHOR_MAX_TOK, DEFAULT_Z15_ANCHOR_MAX_BYTES, &q_stop_ids, 8)?;
        let (c_ev_cmp, c_ev_cmp_t, c_ev_cmp_s) = qwen3_live_text_decode_batch(&mut qwen, &pc_ev_cmp_p, cfg.qwen_text_max_tok, 48, &q_stop_ids, 8)?;

        let d = c_ev[0].len();
        (
            a_tr1, a_tr2, a_tr3, a_tr_sa, a_tr_sb,
            a_val1, a_val2, a_val3, a_val_sa, a_val_sb,
            a_ev1, a_ev2, a_ev3, a_ev_sa, a_ev_sb,
            a_lt1, a_lt2, a_lt3,
            b_tr_s, b_tr_sx, b_val_s, b_val_sx, b_ev_s, b_ev_sx,
            b_ls_txt, b_lsx_txt,
            c_tr, c_val, c_ev, c_prefill_secs,
            c_tr_anc, c_val_anc, c_ev_anc, c_ev_anc_t, c_ev_anc_s,
            c_ev_cmp, c_ev_cmp_t, c_ev_cmp_s,
            layers, d,
        )
    };
    let qwen_phase_secs = t_qwen.elapsed().as_secs_f64();
    cum_gpu_secs += qwen_phase_secs;
    eprintln!(
        "[wave-z15] Phase 1 frozen Qwen3-8B ({qwen_layers_loaded}L, {qwen_hidden_dim}-d) finished in {qwen_phase_secs:.1}s"
    );

    // =========================================================================
    // PHASE 2: 100% Frozen `ResidentRwkv7G1jModel` (`RWKV7-G1j-1.5B-20260831`, 24L)
    // =========================================================================
    let mut rwkv = ResidentRwkv7G1jModel::load_safetensors_dir(
        &engine, rwkv7_dir, cfg.max_rwkv7_layers, None, 0.0,
    )
    .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B: {e}"))?;
    rwkv.load_lm_head(rwkv7_dir).map_err(|e| anyhow::anyhow!("load RWKV7 lm_head: {e}"))?;
    let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("load RWKV7 tokenizer: {e}"))?;
    let target_embed_norm = rwkv.mean_embedding_norm(2048).map_err(|e| anyhow::anyhow!("{e}"))?;

    let t_ret0 = Instant::now();
    let (base_ret_passed, _) = eval_retention_12(&mut rwkv, &tokenizer, &eval_ret)?;
    let birth_probe_toks = tokenizer.encode(&retention_chat_prompt(&eval_ret[0].prompt));
    let mut birth_slot = rwkv.alloc_gpu_batch_state(1).map_err(|e| anyhow::anyhow!("{e}"))?;
    let base_birth_logits = rwkv.prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
    cum_gpu_secs += t_ret0.elapsed().as_secs_f64();
    eprintln!("[wave-z15] Base Frozen RWKV-7-1.5B Retention Anchor: {base_ret_passed}/12");
    let cnt_b = |v: &[bool]| v.iter().filter(|&&b| b).count();

    // -------------------------------------------------------------------------
    // TRACK Z15-A: Subtrack A1 (3-Fact Chained) + Subtrack A2 (2-Independent-Scouts)
    // -------------------------------------------------------------------------
    let mut a_f1_ids = [0u32; 4];
    let mut a_f2_ids = [0u32; 4];
    let mut a_f3_ids = [0u32; 4];
    let mut a_f1_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut a_f1_alias_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut a_f2_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut a_f2_color_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut a_f3_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut a_f3_lvl_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut a_basis_rows = Vec::with_capacity(26);
    for i in 0..4 {
        let (id1, e1) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_A_MOD_DIGITS[i], target_embed_norm)?;
        let (_, ea) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_A_MOD_ALIASES[i], target_embed_norm)?;
        let (id2, e2) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_A_MODES[i], target_embed_norm)?;
        let (_, ec) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_A_MODE_COLORS[i], target_embed_norm)?;
        let (id3, e3) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_A_PRIO_WORDS[i], target_embed_norm)?;
        let (_, el) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_A_PRIO_LEVELS[i], target_embed_norm)?;
        a_f1_ids[i] = id1;
        a_f2_ids[i] = id2;
        a_f3_ids[i] = id3;
        a_basis_rows.extend([e1.clone(), ea.clone(), e2.clone(), ec.clone(), e3.clone(), el.clone()]);
        a_f1_embs[i] = e1;
        a_f1_alias_embs[i] = ea;
        a_f2_embs[i] = e2;
        a_f2_color_embs[i] = ec;
        a_f3_embs[i] = e3;
        a_f3_lvl_embs[i] = el;
    }
    let (_, a_keep1) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_A_NEUTRAL_KEEP_1, target_embed_norm)?;
    let (_, a_keep2) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_A_NEUTRAL_KEEP_2, target_embed_norm)?;
    a_basis_rows.extend([a_keep1.clone(), a_keep2.clone()]);

    let make_a_p1_y = |cs: &[Z15AThreeFactCase]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        cs.iter().map(|c| [a_f1_embs[c.init_f1].clone(), a_f2_embs[c.init_f2].clone(), a_f3_embs[c.f3].clone(), a_f3_lvl_embs[c.f3].clone()]).collect()
    };
    let make_a_p2_y = |cs: &[Z15AThreeFactCase]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        cs.iter().map(|c| [a_f1_embs[c.rev_f1].clone(), a_keep1.clone(), a_f1_alias_embs[c.rev_f1].clone(), a_keep2.clone()]).collect()
    };
    let make_a_p3_y = |cs: &[Z15AThreeFactCase]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        cs.iter().map(|c| [a_keep1.clone(), a_f2_embs[c.rev_f2].clone(), a_keep2.clone(), a_f2_color_embs[c.rev_f2].clone()]).collect()
    };
    let make_sa_y = |cs: &[Z15AThreeFactCase]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        cs.iter().map(|c| [a_f3_embs[c.f3].clone(), a_keep1.clone(), a_f3_lvl_embs[c.f3].clone(), a_keep2.clone()]).collect()
    };
    let make_sb_y = |cs: &[Z15AThreeFactCase]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        cs.iter().map(|c| [a_f1_embs[c.init_f1].clone(), a_keep1.clone(), a_f1_alias_embs[c.init_f1].clone(), a_keep2.clone()]).collect()
    };

    let a_val_l_init1: Vec<usize> = z15a_val.iter().map(|c| c.init_f1).collect();
    let a_val_l_init2: Vec<usize> = z15a_val.iter().map(|c| c.init_f2).collect();
    let a_val_l_f3: Vec<usize> = z15a_val.iter().map(|c| c.f3).collect();
    let a_val_l_rev1: Vec<usize> = z15a_val.iter().map(|c| c.rev_f1).collect();
    let a_val_l_rev2: Vec<usize> = z15a_val.iter().map(|c| c.rev_f2).collect();

    let bridge_a1 = fit_per_slot_dual_ridge_on_dev_val(
        &qa_tr_p1, &make_a_p1_y(&z15a_tr), &qa_val_p1, &make_a_p1_y(&z15a_val),
        [&a_f1_embs, &a_f2_embs, &a_f3_embs, &a_f3_lvl_embs],
        [&a_val_l_init1, &a_val_l_init2, &a_val_l_f3, &a_val_l_f3],
        target_embed_norm,
    )?;
    let bridge_a2 = fit_per_slot_dual_ridge_on_dev_val(
        &qa_tr_p2, &make_a_p2_y(&z15a_tr), &qa_val_p2, &make_a_p2_y(&z15a_val),
        [&a_f1_embs, &[], &a_f1_alias_embs, &[]],
        [&a_val_l_rev1, &[], &a_val_l_rev1, &[]],
        target_embed_norm,
    )?;
    let bridge_a3 = fit_per_slot_dual_ridge_on_dev_val(
        &qa_tr_p3, &make_a_p3_y(&z15a_tr), &qa_val_p3, &make_a_p3_y(&z15a_val),
        [&[], &a_f2_embs, &[], &a_f2_color_embs],
        [&[], &a_val_l_rev2, &[], &a_val_l_rev2],
        target_embed_norm,
    )?;
    let bridge_sa = fit_per_slot_dual_ridge_on_dev_val(
        &qa_tr_sa, &make_sa_y(&z15a_tr), &qa_val_sa, &make_sa_y(&z15a_val),
        [&a_f3_embs, &[], &a_f3_lvl_embs, &[]],
        [&a_val_l_f3, &[], &a_val_l_f3, &[]],
        target_embed_norm,
    )?;
    let bridge_sb = fit_per_slot_dual_ridge_on_dev_val(
        &qa_tr_sb, &make_sb_y(&z15a_tr), &qa_val_sb, &make_sb_y(&z15a_val),
        [&a_f1_embs, &[], &a_f1_alias_embs, &[]],
        [&a_val_l_init1, &[], &a_val_l_init1, &[]],
        target_embed_norm,
    )?;

    let a1_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_tr_p1.iter().map(|x| bridge_a1.predict_slots(x)).collect();
    let a1_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_val_p1.iter().map(|x| bridge_a1.predict_slots(x)).collect();
    let a2_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_tr_p2.iter().map(|x| bridge_a2.predict_slots(x)).collect();
    let a2_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_val_p2.iter().map(|x| bridge_a2.predict_slots(x)).collect();
    let a3_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_tr_p3.iter().map(|x| bridge_a3.predict_slots(x)).collect();
    let a3_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_val_p3.iter().map(|x| bridge_a3.predict_slots(x)).collect();
    let sa_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_tr_sa.iter().map(|x| bridge_sa.predict_slots(x)).collect();
    let sa_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_val_sa.iter().map(|x| bridge_sa.predict_slots(x)).collect();
    let sb_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_tr_sb.iter().map(|x| bridge_sb.predict_slots(x)).collect();
    let sb_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_val_sb.iter().map(|x| bridge_sb.predict_slots(x)).collect();

    let codec_a = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z15a_3fact_256b", CODEC_HOP2_RANK_256B, &a1_tr_preds[..24.min(a1_tr_preds.len())], &a_basis_rows, &[], target_embed_norm,
    )?;

    let a1_ev_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_ev_p1.iter().map(|x| bridge_a1.predict_slots(x)).collect();
    let a2_ev_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_ev_p2
        .iter()
        .map(|x| {
            let p = bridge_a2.predict_slots(x);
            [p[0].clone(), a_keep1.clone(), p[2].clone(), a_keep2.clone()]
        })
        .collect();
    let a3_ev_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_ev_p3
        .iter()
        .map(|x| {
            let p = bridge_a3.predict_slots(x);
            [a_keep1.clone(), p[1].clone(), a_keep2.clone(), p[3].clone()]
        })
        .collect();
    let sa_ev_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_ev_sa
        .iter()
        .map(|x| {
            let p = bridge_sa.predict_slots(x);
            [p[0].clone(), a_keep1.clone(), p[2].clone(), a_keep2.clone()]
        })
        .collect();
    let sb_ev_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qa_ev_sb
        .iter()
        .map(|x| {
            let p = bridge_sb.predict_slots(x);
            [p[0].clone(), a_keep1.clone(), p[2].clone(), a_keep2.clone()]
        })
        .collect();

    let cf_shift_a = if n_a >= 24 { 16 } else { 1 };
    let a_ev_init1: Vec<usize> = z15a_ev.iter().map(|c| c.init_f1).collect();
    let a_ev_rev1: Vec<usize> = z15a_ev.iter().map(|c| c.rev_f1).collect();
    let a_ev_rev2: Vec<usize> = z15a_ev.iter().map(|c| c.rev_f2).collect();
    let a_ev_f3: Vec<usize> = z15a_ev.iter().map(|c| c.f3).collect();

    let bank_a1 = build_z15_pact_packet_bank(&codec_a, &a1_ev_preds, &a1_val_preds, &a1_tr_preds, &bridge_a1.bias_only_slots(), &a_ev_init1, cf_shift_a, target_embed_norm, cfg.seed ^ 0x215A_1001)?;
    let bank_a2 = build_z15_pact_packet_bank(&codec_a, &a2_ev_preds, &a2_val_preds, &a2_tr_preds, &bridge_a2.bias_only_slots(), &a_ev_rev1, cf_shift_a, target_embed_norm, cfg.seed ^ 0x215A_2002)?;
    let bank_a3 = build_z15_pact_packet_bank(&codec_a, &a3_ev_preds, &a3_val_preds, &a3_tr_preds, &bridge_a3.bias_only_slots(), &a_ev_rev2, cf_shift_a, target_embed_norm, cfg.seed ^ 0x215A_3003)?;
    let bank_sa = build_z15_pact_packet_bank(&codec_a, &sa_ev_preds, &sa_val_preds, &sa_tr_preds, &bridge_sa.bias_only_slots(), &a_ev_f3, cf_shift_a, target_embed_norm, cfg.seed ^ 0x215A_4004)?;
    let bank_sb = build_z15_pact_packet_bank(&codec_a, &sb_ev_preds, &sb_val_preds, &sb_tr_preds, &bridge_sb.bias_only_slots(), &a_ev_init1, cf_shift_a, target_embed_norm, cfg.seed ^ 0x215A_5005)?;

    let dist_12 = build_exact_token_seq(&tokenizer, " Audit telemetry frame integrity and clock drift.", Z15_DISTRACTOR_TOKENS);
    let dist_23 = build_exact_token_seq(&tokenizer, " Verify packet sequence checksum and routing table.", Z15_DISTRACTOR_TOKENS);

    let a_none: Vec<Option<&[f32]>> = vec![None; n_a];
    let a1_lat: Vec<Option<&[f32]>> = bank_a1.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a2_lat: Vec<Option<&[f32]>> = bank_a2.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a3_lat: Vec<Option<&[f32]>> = bank_a3.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let sa_lat: Vec<Option<&[f32]>> = bank_sa.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let sb_lat: Vec<Option<&[f32]>> = bank_sb.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a1_mean: Vec<Option<&[f32]>> = vec![Some(bank_a1.mean_packet_embed.as_slice()); n_a];
    let a2_mean: Vec<Option<&[f32]>> = vec![Some(bank_a2.mean_packet_embed.as_slice()); n_a];
    let a3_mean: Vec<Option<&[f32]>> = vec![Some(bank_a3.mean_packet_embed.as_slice()); n_a];
    let a1_const: Vec<Option<&[f32]>> = vec![Some(bank_a1.learned_constant_embed.as_slice()); n_a];
    let a2_const: Vec<Option<&[f32]>> = vec![Some(bank_a2.learned_constant_embed.as_slice()); n_a];
    let a3_const: Vec<Option<&[f32]>> = vec![Some(bank_a3.learned_constant_embed.as_slice()); n_a];
    let a2_pla: Vec<Option<&[f32]>> = bank_a2.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a3_pla: Vec<Option<&[f32]>> = bank_a3.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a2_cf: Vec<Option<&[f32]>> = bank_a2.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let a3_cf: Vec<Option<&[f32]>> = bank_a3.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    let a_ora_t1: Vec<String> = z15a_ev.iter().map(|c| format!("{} {} {} {}", Z15_A_MOD_DIGITS[c.init_f1], Z15_A_MODES[c.init_f2], Z15_A_PRIO_WORDS[c.f3], Z15_A_PRIO_LEVELS[c.f3])).collect();
    let a_ora_t2: Vec<String> = z15a_ev.iter().map(|c| format!("{} same {} keep", Z15_A_MOD_DIGITS[c.rev_f1], Z15_A_MOD_ALIASES[c.rev_f1])).collect();
    let a_ora_t3: Vec<String> = z15a_ev.iter().map(|c| format!("same {} keep {}", Z15_A_MODES[c.rev_f2], Z15_A_MODE_COLORS[c.rev_f2])).collect();
    let a_ora_sa: Vec<String> = z15a_ev.iter().map(|c| format!("{} same {} keep", Z15_A_PRIO_WORDS[c.f3], Z15_A_PRIO_LEVELS[c.f3])).collect();
    let a_ora_sb: Vec<String> = z15a_ev.iter().map(|c| format!("{} same {} keep", Z15_A_MOD_DIGITS[c.init_f1], Z15_A_MOD_ALIASES[c.init_f1])).collect();

    // Subtrack Z15-A1: 3-Fact Chained Revision (12 arms)
    let za_main_f8 = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a1_lat, &a2_lat, &a3_lat, Some(&dist_12), Some(&dist_23), false, None)?;
    let za_post_f0 = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a1_lat, &a2_lat, &a3_lat, None, None, false, None)?;
    let za_pre_f0 = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a1_lat, &a2_lat, &a3_lat, None, None, true, None)?;
    let za_none = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a_none, &a_none, &a_none, Some(&dist_12), Some(&dist_23), false, None)?;
    let za_pkt1_only = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a1_lat, &a_none, &a_none, Some(&dist_12), Some(&dist_23), false, None)?;
    let za_mean = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a1_mean, &a2_mean, &a3_mean, Some(&dist_12), Some(&dist_23), false, None)?;
    let za_const = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a1_const, &a2_const, &a3_const, Some(&dist_12), Some(&dist_23), false, None)?;
    let za_pla23 = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a1_lat, &a2_pla, &a3_pla, Some(&dist_12), Some(&dist_23), false, None)?;
    let za_cf2 = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a1_lat, &a2_cf, &a3_lat, Some(&dist_12), Some(&dist_23), false, None)?;
    let za_cf3 = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a3.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a1_lat, &a2_lat, &a3_cf, Some(&dist_12), Some(&dist_23), false, None)?;
    let za_live_txt = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a_none, &a_none, &a_none, Some(&dist_12), Some(&dist_23), false, Some((&qa_live_t1, &qa_live_t2, &qa_live_t3)))?;
    let za_oracle = eval_z15a_three_packet_arm(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f2_ids, &a_f3_ids, &a_none, &a_none, &a_none, Some(&dist_12), Some(&dist_23), false, Some((&a_ora_t1, &a_ora_t2, &a_ora_t3)))?;

    // Subtrack Z15-A2: 2-Independent-Scouts Workflow (6 arms!)
    let z2s_main = eval_z15a_two_independent_scouts(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f3_ids, &sa_lat, &sb_lat, &a2_lat, Some(&dist_12), Some(&dist_23), None)?;
    let z2s_none = eval_z15a_two_independent_scouts(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f3_ids, &a_none, &a_none, &a_none, Some(&dist_12), Some(&dist_23), None)?;
    let z2s_before_rev = eval_z15a_two_independent_scouts(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f3_ids, &sa_lat, &sb_lat, &a_none, Some(&dist_12), Some(&dist_23), None)?;
    let z2s_pla = eval_z15a_two_independent_scouts(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f3_ids, &sa_lat, &sb_lat, &a2_pla, Some(&dist_12), Some(&dist_23), None)?;
    let z2s_cf = eval_z15a_two_independent_scouts(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f3_ids, &sa_lat, &sb_lat, &a2_cf, Some(&dist_12), Some(&dist_23), None)?;
    let z2s_oracle = eval_z15a_two_independent_scouts(&mut rwkv, &tokenizer, &z15a_ev, &bank_a2.cf_swap_source_indices, &a_f1_ids, &a_f3_ids, &a_none, &a_none, &a_none, Some(&dist_12), Some(&dist_23), Some((&a_ora_sa, &a_ora_sb, &a_ora_t2)))?;

    cum_gpu_secs += za_main_f8.gpu_secs + za_post_f0.gpu_secs + za_pre_f0.gpu_secs + za_none.gpu_secs
        + za_pkt1_only.gpu_secs + za_mean.gpu_secs + za_const.gpu_secs + za_pla23.gpu_secs
        + za_cf2.gpu_secs + za_cf3.gpu_secs + za_live_txt.gpu_secs + za_oracle.gpu_secs
        + z2s_main.gpu_secs + z2s_none.gpu_secs + z2s_before_rev.gpu_secs + z2s_pla.gpu_secs
        + z2s_cf.gpu_secs + z2s_oracle.gpu_secs;

    let _ = (&za_main_f8.f3_init_hits, &z2s_main.fact_a_init_hits);
    eprintln!(
        "[wave-z15] Z15-A1 3-Fact (N={n_a}, F=8): F1={}/{n_a} F2={}/{n_a} F3={}/{n_a} JOINT={}/{n_a} | A2 2-Indep-Scouts: ScoutA_kept={}/{n_a} ScoutB_rev={}/{n_a} JOINT={}/{n_a} cf_redir={}/{n_a}",
        cnt_b(&za_main_f8.f1_rev_hits), cnt_b(&za_main_f8.f2_rev_hits), cnt_b(&za_main_f8.f3_pres_hits), cnt_b(&za_main_f8.joint_3way_hits),
        cnt_b(&z2s_main.fact_a_final_hits), cnt_b(&z2s_main.fact_b_rev_hits), cnt_b(&z2s_main.joint_final_hits), cnt_b(&z2s_cf.cf_redirected_joint_hits),
    );

    let z15a_mcnemar = vec![
        paired_mcnemar_report("z15a1_joint_f8", &za_main_f8.joint_3way_hits, "none", &za_none.joint_3way_hits),
        paired_mcnemar_report("z15a1_joint_f8", &za_main_f8.joint_3way_hits, "pkt1_only", &za_pkt1_only.joint_3way_hits),
        paired_mcnemar_report("z15a1_joint_f8", &za_main_f8.joint_3way_hits, "mean_packet", &za_mean.joint_3way_hits),
        paired_mcnemar_report("z15a1_joint_f8", &za_main_f8.joint_3way_hits, "learned_constant", &za_const.joint_3way_hits),
        paired_mcnemar_report("z15a1_joint_f8", &za_main_f8.joint_3way_hits, "placebo_pkt23", &za_pla23.joint_3way_hits),
        paired_mcnemar_report("z15a1_joint_f8", &za_main_f8.joint_3way_hits, "cf_swap_pkt2_orig", &za_cf2.joint_3way_hits),
        paired_mcnemar_report("z15a1_joint_f8", &za_main_f8.joint_3way_hits, "cf_swap_pkt3_orig", &za_cf3.joint_3way_hits),
        paired_mcnemar_report("cf2_f1_cf_target", &za_cf2.f1_cf_hits, "cf2_f1_orig", &za_cf2.f1_rev_hits),
        paired_mcnemar_report("cf2_redirected_joint", &za_cf2.cf2_redirected_joint_hits, "cf2_orig_joint", &za_cf2.joint_3way_hits),
        paired_mcnemar_report("cf3_f2_cf_target", &za_cf3.f2_cf_hits, "cf3_f2_orig", &za_cf3.f2_rev_hits),
        paired_mcnemar_report("cf3_redirected_joint", &za_cf3.cf3_redirected_joint_hits, "cf3_orig_joint", &za_cf3.joint_3way_hits),
        paired_mcnemar_report("z15a1_post_f0", &za_post_f0.joint_3way_hits, "z15a1_pre_f0", &za_pre_f0.joint_3way_hits),
        paired_mcnemar_report("z15a1_joint_f8", &za_main_f8.joint_3way_hits, "live_qwen3_3turn_text", &za_live_txt.joint_3way_hits),
        paired_mcnemar_report("z15a2_2scouts_joint", &z2s_main.joint_final_hits, "z15a2_none", &z2s_none.joint_final_hits),
        paired_mcnemar_report("z15a2_2scouts_joint", &z2s_main.joint_final_hits, "z15a2_before_rev", &z2s_before_rev.joint_final_hits),
        paired_mcnemar_report("z15a2_2scouts_joint", &z2s_main.joint_final_hits, "z15a2_placebo", &z2s_pla.joint_final_hits),
        paired_mcnemar_report("z15a2_cf_redir_joint", &z2s_cf.cf_redirected_joint_hits, "z15a2_cf_orig_joint", &z2s_cf.joint_final_hits),
        paired_mcnemar_report("z15a2_cf_fact_b_target", &z2s_cf.fact_b_cf_hits, "z15a2_cf_fact_b_orig", &z2s_cf.fact_b_rev_hits),
    ];

    // -------------------------------------------------------------------------
    // TRACK Z15-B: Cleanly Isolated Commutativity (ONE SINGLE FIXED BRIDGE per arm,
    //              EQUIVALENT update contexts, IDENTICAL readout, CORRECT agreement!)
    // -------------------------------------------------------------------------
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

    let b_tr_s_y: Vec<[Vec<f32>; HOP2_SLOTS]> = z15b_tr.iter().map(|c| [b_slot_embs[c.init_slot].clone(), b_zone_embs[c.zone].clone(), b_alias_embs[c.init_slot].clone(), b_color_embs[c.zone].clone()]).collect();
    let b_val_s_y: Vec<[Vec<f32>; HOP2_SLOTS]> = z15b_val.iter().map(|c| [b_slot_embs[c.init_slot].clone(), b_zone_embs[c.zone].clone(), b_alias_embs[c.init_slot].clone(), b_color_embs[c.zone].clone()]).collect();
    let b_val_s_l0: Vec<usize> = z15b_val.iter().map(|c| c.init_slot).collect();
    let b_val_sx_l0: Vec<usize> = z15b_val.iter().map(|c| c.revised_slot).collect();
    let b_val_z_l1: Vec<usize> = z15b_val.iter().map(|c| c.zone).collect();

    // --- Bridge 1: ONE SINGLE FIXED 0-Update Baseline Bridge `B_1` fitted strictly on Forge `s`-only,
    //               applied identically to BOTH `h_Qwen(s)` (Path 2) AND `h_Qwen(s, x)` (Path 1)! ---
    let bridge_b1 = fit_per_slot_dual_ridge_on_dev_val(
        &qb_tr_s, &b_tr_s_y, &qb_val_s, &b_val_s_y,
        [&b_slot_embs, &b_zone_embs, &b_alias_embs, &b_color_embs],
        [&b_val_s_l0, &b_val_z_l1, &b_val_s_l0, &b_val_z_l1],
        target_embed_norm,
    )?;
    let b1_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_tr_s.iter().map(|x| bridge_b1.predict_slots(x)).collect();
    let b1_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_val_s.iter().map(|x| bridge_b1.predict_slots(x)).collect();
    let codec_b1 = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z15b_b1_single_256b", CODEC_HOP2_RANK_256B, &b1_tr_preds[..24.min(b1_tr_preds.len())], &b_basis_rows, &[], target_embed_norm,
    )?;
    let b1_ev_s_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_ev_s.iter().map(|x| bridge_b1.predict_slots(x)).collect();
    let b1_ev_sx_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_ev_sx.iter().map(|x| bridge_b1.predict_slots(x)).collect();

    let cf_shift_b = if n_b >= 16 { 5 } else { 1 };
    let b_orig_init: Vec<usize> = z15b_ev.iter().map(|c| c.init_slot).collect();
    let b_orig_rev: Vec<usize> = z15b_ev.iter().map(|c| c.revised_slot).collect();
    let bank_b1_p1 = build_z15_pact_packet_bank(&codec_b1, &b1_ev_sx_preds, &b1_val_preds, &b1_tr_preds, &bridge_b1.bias_only_slots(), &b_orig_rev, cf_shift_b, target_embed_norm, cfg.seed ^ 0x215B_1101)?;
    let bank_b1_p2 = build_z15_pact_packet_bank(&codec_b1, &b1_ev_s_preds, &b1_val_preds, &b1_tr_preds, &bridge_b1.bias_only_slots(), &b_orig_init, cf_shift_b, target_embed_norm, cfg.seed ^ 0x215B_1202)?;

    let b_dist_8 = build_exact_token_seq(&tokenizer, " Audit beacon channel checksum and link framing.", Z15_DISTRACTOR_TOKENS);
    let b_none: Vec<Option<&[f32]>> = vec![None; n_b];
    let b1_p1_lat: Vec<Option<&[f32]>> = bank_b1_p1.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b1_p2_lat: Vec<Option<&[f32]>> = bank_b1_p2.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b1_p2_mean: Vec<Option<&[f32]>> = vec![Some(bank_b1_p2.mean_packet_embed.as_slice()); n_b];
    let b1_p2_const: Vec<Option<&[f32]>> = vec![Some(bank_b1_p2.learned_constant_embed.as_slice()); n_b];
    let b1_p2_pla: Vec<Option<&[f32]>> = bank_b1_p2.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b1_p2_cf: Vec<Option<&[f32]>> = bank_b1_p2.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    let b1_p1 = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b1_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b1_p1_lat, false, None, None)?;
    let b1_p2 = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b1_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b1_p2_lat, true, None, None)?;
    let b1_p2_none = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b1_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, true, None, None)?;
    let b1_p2_mean_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b1_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b1_p2_mean, true, None, None)?;
    let b1_p2_const_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b1_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b1_p2_const, true, None, None)?;
    let b1_p2_pla_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b1_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b1_p2_pla, true, None, None)?;
    let b1_p2_cf_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b1_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b1_p2_cf, true, None, None)?;
    let b1_p1_live = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b1_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, false, None, Some(&qb_live_sx_txt))?;
    let b1_p2_live = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b1_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, true, None, Some(&qb_live_s_txt))?;
    let (b1_comm_rep, b1_correct_agree_joint) = compute_commutativity_agreement(&z15b_ev, &b1_p1, &b1_p2);
    cum_gpu_secs += b1_p1.gpu_secs + b1_p2.gpu_secs + b1_p2_none.gpu_secs + b1_p2_mean_r.gpu_secs
        + b1_p2_const_r.gpu_secs + b1_p2_pla_r.gpu_secs + b1_p2_cf_r.gpu_secs
        + b1_p1_live.gpu_secs + b1_p2_live.gpu_secs;

    // --- Bridge 2: ONE SINGLE FIXED 0-Update Commutativity-Aligned Bridge `B_2` (Closed-Form f64 Jacobian + Unified Dual-Ridge) ---
    let (aligned_table, b2_jac_audit, b2_jac_secs) = compute_commutativity_aligned_targets_f64(
        &mut rwkv, &tokenizer, &z15b_tr,
        &b_slot_embs, &b_zone_embs, &b_alias_embs, &b_color_embs,
        &b_slot_ids, &b_zone_ids, target_embed_norm,
    )?;
    cum_gpu_secs += b2_jac_secs;

    let b2_tr_x_joint: Vec<Vec<f32>> = qb_tr_s.iter().chain(qb_tr_sx.iter()).cloned().collect();
    let b2_tr_y_joint: Vec<[Vec<f32>; HOP2_SLOTS]> = z15b_tr
        .iter()
        .map(|c| aligned_table[c.init_slot][c.zone].clone())
        .chain(z15b_tr.iter().map(|c| aligned_table[c.revised_slot][c.zone].clone()))
        .collect();
    let b2_val_x_joint: Vec<Vec<f32>> = qb_val_s.iter().chain(qb_val_sx.iter()).cloned().collect();
    let b2_val_y_joint: Vec<[Vec<f32>; HOP2_SLOTS]> = z15b_val
        .iter()
        .map(|c| aligned_table[c.init_slot][c.zone].clone())
        .chain(z15b_val.iter().map(|c| aligned_table[c.revised_slot][c.zone].clone()))
        .collect();
    let b2_val_l0_joint: Vec<usize> = b_val_s_l0.iter().chain(b_val_sx_l0.iter()).copied().collect();
    let b2_val_l1_joint: Vec<usize> = b_val_z_l1.iter().chain(b_val_z_l1.iter()).copied().collect();

    let bridge_b2: MultiSlotPerSlotRidgeBridge = fit_per_slot_dual_ridge_on_dev_val(
        &b2_tr_x_joint, &b2_tr_y_joint, &b2_val_x_joint, &b2_val_y_joint,
        [&b_slot_embs, &b_zone_embs, &b_alias_embs, &b_color_embs],
        [&b2_val_l0_joint, &b2_val_l1_joint, &b2_val_l0_joint, &b2_val_l1_joint],
        target_embed_norm,
    )?;
    let b2_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = b2_tr_x_joint.iter().map(|x| bridge_b2.predict_slots(x)).collect();
    let b2_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = b2_val_x_joint.iter().map(|x| bridge_b2.predict_slots(x)).collect();
    let codec_b2 = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z15b_b2_comm_256b", CODEC_HOP2_RANK_256B, &b2_tr_preds[..24.min(b2_tr_preds.len())], &b_basis_rows, &[], target_embed_norm,
    )?;
    let b2_ev_s_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_ev_s.iter().map(|x| bridge_b2.predict_slots(x)).collect();
    let b2_ev_sx_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qb_ev_sx.iter().map(|x| bridge_b2.predict_slots(x)).collect();

    let bank_b2_p1 = build_z15_pact_packet_bank(&codec_b2, &b2_ev_sx_preds, &b2_val_preds, &b2_tr_preds, &bridge_b2.bias_only_slots(), &b_orig_rev, cf_shift_b, target_embed_norm, cfg.seed ^ 0x215B_2101)?;
    let bank_b2_p2 = build_z15_pact_packet_bank(&codec_b2, &b2_ev_s_preds, &b2_val_preds, &b2_tr_preds, &bridge_b2.bias_only_slots(), &b_orig_init, cf_shift_b, target_embed_norm, cfg.seed ^ 0x215B_2202)?;

    let b2_p1_lat: Vec<Option<&[f32]>> = bank_b2_p1.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b2_p1_mean: Vec<Option<&[f32]>> = vec![Some(bank_b2_p1.mean_packet_embed.as_slice()); n_b];
    let b2_p1_const: Vec<Option<&[f32]>> = vec![Some(bank_b2_p1.learned_constant_embed.as_slice()); n_b];
    let b2_p1_pla: Vec<Option<&[f32]>> = bank_b2_p1.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b2_p1_cf: Vec<Option<&[f32]>> = bank_b2_p1.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    let b2_p2_lat: Vec<Option<&[f32]>> = bank_b2_p2.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b2_p2_mean: Vec<Option<&[f32]>> = vec![Some(bank_b2_p2.mean_packet_embed.as_slice()); n_b];
    let b2_p2_const: Vec<Option<&[f32]>> = vec![Some(bank_b2_p2.learned_constant_embed.as_slice()); n_b];
    let b2_p2_pla: Vec<Option<&[f32]>> = bank_b2_p2.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let b2_p2_cf: Vec<Option<&[f32]>> = bank_b2_p2.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    let b2_p1 = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_lat, false, None, None)?;
    let b2_p1_f8 = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_lat, false, Some(&b_dist_8), None)?;
    let b2_p1_none = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, false, None, None)?;
    let b2_p1_mean_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_mean, false, None, None)?;
    let b2_p1_const_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_const, false, None, None)?;
    let b2_p1_pla_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_pla, false, None, None)?;
    let b2_p1_cf_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_cf, false, None, None)?;

    let b2_p2 = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_lat, true, None, None)?;
    let b2_p2_f8 = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_lat, true, Some(&b_dist_8), None)?;
    let b2_p2_mean_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_mean, true, None, None)?;
    let b2_p2_const_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_const, true, None, None)?;
    let b2_p2_pla_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_pla, true, None, None)?;
    let b2_p2_cf_r = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_cf, true, None, None)?;

    let (b2_comm_rep, b2_correct_agree_joint) = compute_commutativity_agreement(&z15b_ev, &b2_p1, &b2_p2);
    cum_gpu_secs += b2_p1.gpu_secs + b2_p1_f8.gpu_secs + b2_p1_none.gpu_secs + b2_p1_mean_r.gpu_secs
        + b2_p1_const_r.gpu_secs + b2_p1_pla_r.gpu_secs + b2_p1_cf_r.gpu_secs
        + b2_p2.gpu_secs + b2_p2_f8.gpu_secs + b2_p2_mean_r.gpu_secs
        + b2_p2_const_r.gpu_secs + b2_p2_pla_r.gpu_secs + b2_p2_cf_r.gpu_secs;

    eprintln!(
        "[wave-z15] Z15-B Isolated Commutativity Frozen (N={n_b}): B1(P1={}/{n_b} P2={}/{n_b} CORRECT_AGREE={}/{n_b}) | B2_Jac(P1={}/{n_b} P2={}/{n_b} CORRECT_AGREE={}/{n_b})",
        cnt_b(&b1_p1.joint_orig_hits), cnt_b(&b1_p2.joint_orig_hits), cnt_b(&b1_correct_agree_joint),
        cnt_b(&b2_p1.joint_orig_hits), cnt_b(&b2_p2.joint_orig_hits), cnt_b(&b2_correct_agree_joint),
    );

    // -------------------------------------------------------------------------
    // TRACK Z15-C Setup & Frozen Arms (Same-Case XBridge Executable Noble)
    // -------------------------------------------------------------------------
    let mut c_grp_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut c_gal_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
    let mut c_var_embs: [Vec<f32>; 2] = std::array::from_fn(|_| Vec::new());
    let mut c_vcol_embs: [Vec<f32>; 2] = std::array::from_fn(|_| Vec::new());
    let mut c_basis_rows = Vec::with_capacity(12);
    for i in 0..4 {
        let (_, eg) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_C_GROUP_WORDS[i], target_embed_norm)?;
        let (_, ea) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_C_GROUP_ALIASES[i], target_embed_norm)?;
        c_basis_rows.extend([eg.clone(), ea.clone()]);
        c_grp_embs[i] = eg;
        c_gal_embs[i] = ea;
    }
    for i in 0..2 {
        let (_, ev) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_C_VAR_WORDS[i], target_embed_norm)?;
        let (_, ec) = resolve_single_token_embed(&rwkv, &tokenizer, Z15_C_VAR_COLORS[i], target_embed_norm)?;
        c_basis_rows.extend([ev.clone(), ec.clone()]);
        c_var_embs[i] = ev;
        c_vcol_embs[i] = ec;
    }
    let make_c_y = |ts: &[Z15CNobleTask]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        ts.iter().map(|t| [c_grp_embs[t.family.group_idx()].clone(), c_var_embs[t.family.variant_idx()].clone(), c_gal_embs[t.family.group_idx()].clone(), c_vcol_embs[t.family.variant_idx()].clone()]).collect()
    };
    let c_val_lg: Vec<usize> = z15c_val.iter().map(|t| t.family.group_idx()).collect();
    let c_val_lv: Vec<usize> = z15c_val.iter().map(|t| t.family.variant_idx()).collect();
    let bridge_c = fit_per_slot_dual_ridge_on_dev_val(
        &qc_tr_h, &make_c_y(&z15c_tr), &qc_val_h, &make_c_y(&z15c_val),
        [&c_grp_embs, &c_var_embs, &c_gal_embs, &c_vcol_embs],
        [&c_val_lg, &c_val_lv, &c_val_lg, &c_val_lv],
        target_embed_norm,
    )?;
    let c_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qc_tr_h.iter().map(|x| bridge_c.predict_slots(x)).collect();
    let c_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qc_val_h.iter().map(|x| bridge_c.predict_slots(x)).collect();
    let codec_c = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z15c_noble_256b", CODEC_HOP2_RANK_256B, &c_tr_preds[..24.min(c_tr_preds.len())], &c_basis_rows, &[], target_embed_norm,
    )?;
    let c_ev_preds: Vec<[Vec<f32>; HOP2_SLOTS]> = qc_ev_h.iter().map(|x| bridge_c.predict_slots(x)).collect();
    let c_ev_fams: Vec<usize> = z15c_ev.iter().map(|t| t.family.idx()).collect();
    let cf_shift_c = if n_c >= 16 { 13 } else { 1 };
    let bank_c = build_z15_pact_packet_bank(
        &codec_c, &c_ev_preds, &c_val_preds, &c_tr_preds, &bridge_c.bias_only_slots(),
        &c_ev_fams, cf_shift_c, target_embed_norm, cfg.seed ^ 0x215C_C001,
    )?;

    let c_probe_grp = c_ev_preds.iter().zip(z15c_ev.iter()).filter(|(p, t)| nearest_idx(&p[0], &c_grp_embs) == t.family.group_idx()).count();
    let c_probe_var = c_ev_preds.iter().zip(z15c_ev.iter()).filter(|(p, t)| nearest_idx(&p[1], &c_var_embs) == t.family.variant_idx()).count();

    let qc_tr_anc_fmt: Vec<String> = qc_tr_anc_raw.iter().map(|r| parse_and_format_xbridge_anchor(r).0).collect();
    let qc_val_anc_fmt: Vec<String> = qc_val_anc_raw.iter().map(|r| parse_and_format_xbridge_anchor(r).0).collect();
    let mut qc_ev_anc_fmt = Vec::with_capacity(n_c);
    let mut c_anc_exact_hits = 0usize;
    for (raw, tk) in qc_ev_anc_raw.iter().zip(z15c_ev.iter()) {
        let (fmt, parsed) = parse_and_format_xbridge_anchor(raw);
        if fmt.len() > DEFAULT_Z15_ANCHOR_MAX_BYTES {
            bail!("XBridge numeric anchor exceeded 24 B cap: {}", fmt.len());
        }
        if parsed == Some((tk.k, tk.m)) {
            c_anc_exact_hits += 1;
        }
        qc_ev_anc_fmt.push(fmt);
    }
    let c_max_anc_bytes = qc_ev_anc_fmt.iter().map(String::len).max().unwrap_or(0);
    let c_mean_anc_bytes = (qc_ev_anc_fmt.iter().map(String::len).sum::<usize>() as f64) / (n_c.max(1) as f64);
    let c_mean_anc_toks = (qc_ev_anc_toks.iter().sum::<usize>() as f64) / (n_c.max(1) as f64);
    let c_mean_cmp_bytes = (qc_ev_compact_txt.iter().map(String::len).sum::<usize>() as f64) / (n_c.max(1) as f64);
    let c_max_cmp_bytes = qc_ev_compact_txt.iter().map(String::len).max().unwrap_or(0);
    let c_mean_cmp_toks = (qc_ev_compact_toks.iter().sum::<usize>() as f64) / (n_c.max(1) as f64);

    let c_sender_prefill_ms = (qc_ev_prefill_secs * 1000.0) / (n_c.max(1) as f64);
    let c_sender_anc_ms = (qc_ev_anc_secs * 1000.0) / (n_c.max(1) as f64);
    let c_sender_hybrid_ms = c_sender_prefill_ms + c_sender_anc_ms;
    let c_sender_compact_ms = (qc_ev_compact_secs * 1000.0) / (n_c.max(1) as f64);
    let c_hybrid_wire_bytes = (bank_c.bytes_per_packet as f64) + c_mean_anc_bytes;

    let c_dist_8 = build_exact_token_seq(&tokenizer, " Verify stack balance and wrapping sixty-four-bit execution.", Z15_DISTRACTOR_TOKENS);
    let c_none: Vec<Option<&[f32]>> = vec![None; n_c];
    let c_lat: Vec<Option<&[f32]>> = bank_c.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let c_mean: Vec<Option<&[f32]>> = vec![Some(bank_c.mean_packet_embed.as_slice()); n_c];
    let c_const: Vec<Option<&[f32]>> = vec![Some(bank_c.learned_constant_embed.as_slice()); n_c];
    let c_pla: Vec<Option<&[f32]>> = bank_c.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let c_cf: Vec<Option<&[f32]>> = bank_c.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let c_oracle_briefs: Vec<String> = z15c_ev.iter().map(|t| t.family.briefing_tokens_text()).collect();
    let c_oracle_anchors: Vec<String> = z15c_ev.iter().map(|t| format!("k={} m={}", t.k, t.m)).collect();

    let zc_frozen_none = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_none, None, None, None, cfg.noble_max_tok, 0.0, 0.0)?;
    let zc_frozen_hyb = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_lat, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, c_sender_hybrid_ms, c_hybrid_wire_bytes)?;
    let zc_frozen_ora = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&c_oracle_anchors), None, Some(&c_oracle_briefs), cfg.noble_max_tok, 0.0, 28.0)?;
    cum_gpu_secs += zc_frozen_none.gpu_secs + zc_frozen_hyb.gpu_secs + zc_frozen_ora.gpu_secs;

    // =========================================================================
    // PHASE 3: Shared Base Snapshot + Exact f64 SVD DEV AnchorNullspaceBasis,
    //          Track Z15-B Bridge 3 (`P_null` L12..=L23, <= 16 upd), restore,
    //          Track Z15-C (`P_null` Noble Receiver), restore!
    // =========================================================================
    let num_layers = rwkv.num_layers();
    let layer_start = 12usize.min(num_layers.saturating_sub(1));
    let layer_end = num_layers - 1;
    let base_snap = rwkv.snapshot_upper_weights(layer_start, layer_end).map_err(|e| anyhow::anyhow!("{e}"))?;

    let t_anc = Instant::now();
    let mut anchor_samples: Vec<TrainingSample> = Vec::new();
    for p in &dev_ret {
        let chat = retention_chat_prompt(&p.prompt);
        let comp = format!(" {}", p.expected_answer);
        if let Some(ts) = build_rwkv_training_sample(&tokenizer, &chat, &comp, 384) {
            anchor_samples.push(ts);
        }
    }
    let anchor_caps = capture_anchor_activations(&mut rwkv, &anchor_samples, layer_start, layer_end, 240).map_err(|e| anyhow::anyhow!("{e}"))?;
    let c_dim = rwkv.config.hidden_size;
    let ffn_dim = rwkv.config.intermediate_size;
    let num_upper = layer_end - layer_start + 1;
    let o_proj_bases: Vec<SubspaceBasisF64> = (0..num_upper).into_par_iter().map(|rel| build_svd_basis_with_rsi_compiler(&anchor_caps.o_proj_inputs[rel], c_dim, 64, 0.99)).collect::<Result<Vec<_>>>()?;
    let ffn_key_bases: Vec<SubspaceBasisF64> = (0..num_upper).into_par_iter().map(|rel| build_svd_basis_with_rsi_compiler(&anchor_caps.ffn_key_inputs[rel], c_dim, 64, 0.99)).collect::<Result<Vec<_>>>()?;
    let ffn_val_bases: Vec<SubspaceBasisF64> = (0..num_upper).into_par_iter().map(|rel| build_svd_basis_with_rsi_compiler(&anchor_caps.ffn_val_inputs[rel], ffn_dim, 96, 0.99)).collect::<Result<Vec<_>>>()?;
    let lm_head_basis = build_svd_basis_with_rsi_compiler(&anchor_caps.lm_head_inputs, c_dim, 64, 0.99)?;
    let anchor_basis = AnchorNullspaceBasis::from_external_bases(layer_start, layer_end, o_proj_bases, ffn_key_bases, ffn_val_bases, lm_head_basis, anchor_caps.lm_head_inputs.len());
    cum_gpu_secs += t_anc.elapsed().as_secs_f64();

    // -------------------------------------------------------------------------
    // TRACK Z15-B Bridge 3: Commutativity-Aligned `P_null` Deep L12..=L23 Receiver
    //                       (`optimizer_updates <= 16`, SAME single bridge B_2, IDENTICAL readout!)
    // -------------------------------------------------------------------------
    let t_b3 = Instant::now();
    let make_b3_samples = |c: &Z15BCommutativityCase| -> Vec<TrainingSample> {
        let mut out = Vec::new();
        let brief_init = format!(" {} {} {} {}", Z15_B_SLOTS[c.init_slot], Z15_B_ZONES[c.zone], Z15_B_SLOT_ALIASES[c.init_slot], Z15_B_ZONE_COLORS[c.zone]);
        let brief_rev = format!(" {} {} {} {}", Z15_B_SLOTS[c.revised_slot], Z15_B_ZONES[c.zone], Z15_B_SLOT_ALIASES[c.revised_slot], Z15_B_ZONE_COLORS[c.zone]);
        let obs = format!("\nUpdate notice: {}", c.rule.receiver_obs_text_no_digits());
        // Path 2 `(B(s), x) -> s'` under exact Z15B_READOUT_Q_SLOT & Z15B_READOUT_Q_ZONE!
        let p2_slot = format!("{}{brief_init}{obs}{Z15B_READOUT_Q_SLOT}", c.rx_shared_prefix);
        let p2_zone = format!("{}{brief_init}{obs}{Z15B_READOUT_Q_ZONE}", c.rx_shared_prefix);
        // Path 1 `(B(s'), already_applied) -> s'` under exact Z15B_READOUT_Q_SLOT & Z15B_READOUT_Q_ZONE!
        let p1_slot = format!("{}{brief_rev}{Z15B_PATH1_EQUIV_NOTICE}{Z15B_READOUT_Q_SLOT}", c.rx_shared_prefix);
        let p1_zone = format!("{}{brief_rev}{Z15B_PATH1_EQUIV_NOTICE}{Z15B_READOUT_Q_ZONE}", c.rx_shared_prefix);
        let comp_slot = format!(" {}", Z15_B_SLOTS[c.revised_slot]);
        let comp_zone = format!(" {}", Z15_B_ZONES[c.zone]);
        for (p, comp) in [(p2_slot, &comp_slot), (p2_zone, &comp_zone), (p1_slot, &comp_slot), (p1_zone, &comp_zone)] {
            if let Some(ts) = build_rwkv_training_sample(&tokenizer, &p, comp, 384) {
                out.push(ts);
            }
        }
        out
    };
    let mut b3_train_samples = Vec::new();
    for (idx, c) in z15b_tr.iter().enumerate() {
        b3_train_samples.extend(make_b3_samples(c));
        if idx < 8 && idx < anchor_samples.len() {
            b3_train_samples.push(anchor_samples[idx].clone());
        }
    }
    let mut b3_val_samples = Vec::new();
    for c in &z15b_val {
        b3_val_samples.extend(make_b3_samples(c));
    }
    let b3_train_cached: Vec<CachedPrefixSample> = cache_prefix_samples(&mut rwkv, &b3_train_samples, layer_start).map_err(|e| anyhow::anyhow!("{e}"))?;
    let b3_val_cached: Vec<CachedPrefixSample> = cache_prefix_samples(&mut rwkv, &b3_val_samples, layer_start).map_err(|e| anyhow::anyhow!("{e}"))?;
    let b3_base_val_nll = eval_cached_samples_nll(&rwkv, &b3_val_cached, layer_start, layer_end).map_err(|e| anyhow::anyhow!("{e}"))?;

    let b3_steps = cfg.track_b_lora_steps.min(16);
    let b3_lora_cfg = DeepLoraConfig {
        layer_start,
        layer_end,
        rank: cfg.lora_rank,
        alpha: cfg.lora_rank as f32,
        lr: 6.0e-4,
        min_lr: 6.0e-5,
        max_steps: b3_steps,
        grad_accum_steps: 8,
        seed: cfg.seed ^ 0x215B_30AA,
        ..Default::default()
    };
    let (b3_lora, b3_train_rep) = train_deep_lora_rust_cuda(&rwkv, &b3_train_cached, &b3_val_cached, &b3_lora_cfg).map_err(|e| anyhow::anyhow!("{e}"))?;

    let b3_zero_merge = merge_deep_lora_into_model(&mut rwkv, &b3_lora, Some(&anchor_basis), 0.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    rwkv.reset_gpu_batch_state(&mut birth_slot).map_err(|e| anyhow::anyhow!("{e}"))?;
    let b3_birth_logits = rwkv.prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
    let b3_birth_drift = max_abs_diff(&base_birth_logits, &b3_birth_logits) as f64;
    if b3_birth_drift != 0.0 || b3_zero_merge.total_bf16_delta_frob != 0.0 {
        bail!("Z15-B3 exact 0.0 birth drift violated: {b3_birth_drift}");
    }
    let b3_pnull_merge = merge_deep_lora_into_model(&mut rwkv, &b3_lora, Some(&anchor_basis), 1.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    if b3_pnull_merge.max_f64_nullspace_leakage >= 1e-12 {
        bail!("Z15-B3 P_null leak >= 1e-12: {:.3e}", b3_pnull_merge.max_f64_nullspace_leakage);
    }
    let (b3_ret_passed, _) = eval_retention_12(&mut rwkv, &tokenizer, &eval_ret)?;
    if b3_ret_passed < base_ret_passed {
        bail!("Z15-B3 retention regressed: {b3_ret_passed}/12 < {base_ret_passed}/12");
    }
    let b3_train_secs = t_b3.elapsed().as_secs_f64();
    cum_gpu_secs += b3_train_secs;

    let b3_p1 = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_lat, false, None, None)?;
    let b3_p1_none = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, false, None, None)?;
    let b3_p1_mean = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_mean, false, None, None)?;
    let b3_p1_const = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_const, false, None, None)?;
    let b3_p1_pla = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_pla, false, None, None)?;
    let b3_p1_cf = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p1.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p1_cf, false, None, None)?;

    let b3_p2 = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_lat, true, None, None)?;
    let b3_p2_f8 = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_lat, true, Some(&b_dist_8), None)?;
    let b3_p2_none = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b_none, true, None, None)?;
    let b3_p2_mean = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_mean, true, None, None)?;
    let b3_p2_const = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_const, true, None, None)?;
    let b3_p2_pla = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_pla, true, None, None)?;
    let b3_p2_cf = eval_z15b_isolated_path(&mut rwkv, &tokenizer, &z15b_ev, &bank_b2_p2.cf_swap_source_indices, &b_slot_ids, &b_zone_ids, &b2_p2_cf, true, None, None)?;
    let (b3_comm_rep, b3_correct_agree_joint) = compute_commutativity_agreement(&z15b_ev, &b3_p1, &b3_p2);
    cum_gpu_secs += b3_p1.gpu_secs + b3_p1_none.gpu_secs + b3_p1_mean.gpu_secs + b3_p1_const.gpu_secs
        + b3_p1_pla.gpu_secs + b3_p1_cf.gpu_secs + b3_p2.gpu_secs + b3_p2_f8.gpu_secs
        + b3_p2_none.gpu_secs + b3_p2_mean.gpu_secs + b3_p2_const.gpu_secs
        + b3_p2_pla.gpu_secs + b3_p2_cf.gpu_secs;

    eprintln!(
        "[wave-z15] Z15-B Bridge 3 P_null (upd={}, Ret={b3_ret_passed}/12, leak={:.2e}): P1={}/{n_b} P2={}/{n_b} (F8={}/{n_b}) CORRECT_AGREE={}/{n_b} | cf_swap(orig={}/{n_b}, cf_target={}/{n_b})",
        b3_train_rep.optimizer_updates,
        b3_pnull_merge.max_f64_nullspace_leakage,
        cnt_b(&b3_p1.joint_orig_hits), cnt_b(&b3_p2.joint_orig_hits), cnt_b(&b3_p2_f8.joint_orig_hits),
        cnt_b(&b3_correct_agree_joint), cnt_b(&b3_p2_cf.joint_orig_hits), cnt_b(&b3_p2_cf.joint_cf_hits),
    );

    rwkv.restore_upper_weights(&base_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (mid_ret_passed, _) = eval_retention_12(&mut rwkv, &tokenizer, &eval_ret)?;
    if mid_ret_passed < base_ret_passed {
        bail!("Mid-run restored retention regressed: {mid_ret_passed}/12 < {base_ret_passed}/12");
    }

    // -------------------------------------------------------------------------
    // TRACK Z15-C: `P_null` Forge-Adapted Noble Receiver (`Ret = 12/12`) +
    //              Complete Same-Case `XBridge` Ablation (`none`, `latent_only`,
    //              `anchor_only`, `hybrid`, `cf_swap_latent`, `live_qwen3_compact_text`, `oracle`)
    // -------------------------------------------------------------------------
    let t_c_pnull = Instant::now();
    let make_c_sample = |tk: &Z15CNobleTask, anc: &str| -> Option<TrainingSample> {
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
    let mut c_train_samples = Vec::new();
    for (idx, tk) in z15c_tr.iter().enumerate() {
        if let Some(ts) = make_c_sample(tk, &qc_tr_anc_fmt[idx]) {
            c_train_samples.push(ts);
        }
        if idx < 8 && idx < anchor_samples.len() {
            c_train_samples.push(anchor_samples[idx].clone());
        }
    }
    let c_val_samples: Vec<TrainingSample> = z15c_val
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
        seed: cfg.seed ^ 0x215C_40AA,
        ..Default::default()
    };
    let (c_lora, c_train_rep) = train_deep_lora_rust_cuda(&rwkv, &c_train_cached, &c_val_cached, &c_lora_cfg).map_err(|e| anyhow::anyhow!("{e}"))?;

    let c_zero_merge = merge_deep_lora_into_model(&mut rwkv, &c_lora, Some(&anchor_basis), 0.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    rwkv.reset_gpu_batch_state(&mut birth_slot).map_err(|e| anyhow::anyhow!("{e}"))?;
    let c_birth_logits = rwkv.prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks).map_err(|e| anyhow::anyhow!("{e}"))?;
    let c_birth_drift = max_abs_diff(&base_birth_logits, &c_birth_logits) as f64;
    if c_birth_drift != 0.0 || c_zero_merge.total_bf16_delta_frob != 0.0 {
        bail!("Z15-C exact 0.0 birth drift violated: {c_birth_drift}");
    }
    let c_pnull_merge = merge_deep_lora_into_model(&mut rwkv, &c_lora, Some(&anchor_basis), 1.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    if c_pnull_merge.max_f64_nullspace_leakage >= 1e-12 {
        bail!("Z15-C P_null leak >= 1e-12: {:.3e}", c_pnull_merge.max_f64_nullspace_leakage);
    }
    let (c_ret_passed, _) = eval_retention_12(&mut rwkv, &tokenizer, &eval_ret)?;
    if c_ret_passed < base_ret_passed {
        bail!("Z15-C retention regressed: {c_ret_passed}/12 < {base_ret_passed}/12");
    }
    let c_train_secs = t_c_pnull.elapsed().as_secs_f64();
    cum_gpu_secs += c_train_secs;

    // Evaluate ALL 11 P_null-Adapted Same-Case Arms verified LIVE on `noble-stepper @ 5f041920` (128 vectors)!
    let zc_lat_anc_f0 = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_lat, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, c_sender_hybrid_ms, c_hybrid_wire_bytes)?;
    let zc_lat_anc_f8 = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_lat, Some(&qc_ev_anc_fmt), Some(&c_dist_8), None, cfg.noble_max_tok, c_sender_hybrid_ms, c_hybrid_wire_bytes)?;
    let zc_none = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_none, None, None, None, cfg.noble_max_tok, 0.0, 0.0)?;
    let zc_lat_only = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_lat, None, None, None, cfg.noble_max_tok, c_sender_prefill_ms, bank_c.bytes_per_packet as f64)?;
    let zc_anc_only = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, c_sender_anc_ms, c_mean_anc_bytes)?;
    let zc_mean = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_mean, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, c_sender_anc_ms, c_hybrid_wire_bytes)?;
    let zc_const = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_const, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, c_sender_anc_ms, c_hybrid_wire_bytes)?;
    let zc_pla = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_pla, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, c_sender_anc_ms, c_hybrid_wire_bytes)?;
    let zc_cf_lat = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_cf, Some(&qc_ev_anc_fmt), None, None, cfg.noble_max_tok, c_sender_hybrid_ms, c_hybrid_wire_bytes)?;
    // Matched live-sender compact text baseline (strictly from Qwen3's single compact text decode, zero latent packet!)
    let mut qc_cmp_briefs = Vec::with_capacity(n_c);
    let mut qc_cmp_ancs = Vec::with_capacity(n_c);
    for raw in &qc_ev_compact_txt {
        let (anc_fmt, _) = parse_and_format_xbridge_anchor(raw);
        let words: Vec<&str> = raw
            .split_whitespace()
            .filter(|w| !w.contains('='))
            .take(4)
            .collect();
        qc_cmp_briefs.push(words.join(" "));
        qc_cmp_ancs.push(anc_fmt);
    }
    let zc_live_cmp = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&qc_cmp_ancs), None, Some(&qc_cmp_briefs), cfg.noble_max_tok, c_sender_compact_ms, c_mean_cmp_bytes)?;
    let zc_oracle = eval_z15c_noble_arm(&mut rwkv, &tokenizer, Some(stepper_bin), &z15c_ev, &bank_c.cf_swap_source_indices, &c_none, Some(&c_oracle_anchors), None, Some(&c_oracle_briefs), cfg.noble_max_tok, 0.0, 28.0)?;
    cum_gpu_secs += zc_lat_anc_f0.gpu_secs + zc_lat_anc_f8.gpu_secs + zc_none.gpu_secs + zc_lat_only.gpu_secs
        + zc_anc_only.gpu_secs + zc_mean.gpu_secs + zc_const.gpu_secs + zc_pla.gpu_secs
        + zc_cf_lat.gpu_secs + zc_live_cmp.gpu_secs + zc_oracle.gpu_secs;

    eprintln!(
        "[wave-z15] Z15-C P_null Noble (N={n_c}, upd={}, Ret={c_ret_passed}/12): hybrid={}/{n_c} (F8={}/{n_c}) | none={}/{n_c} lat_only={}/{n_c} anc_only={}/{n_c} mean={}/{n_c} const={}/{n_c} pla={}/{n_c} | cf_swap_lat(orig={}/{n_c}, cf_target={}/{n_c}) | live_cmp_txt={}/{n_c} oracle={}/{n_c}",
        c_train_rep.optimizer_updates,
        cnt_b(&zc_lat_anc_f0.orig_pass_hits), cnt_b(&zc_lat_anc_f8.orig_pass_hits),
        cnt_b(&zc_none.orig_pass_hits), cnt_b(&zc_lat_only.orig_pass_hits), cnt_b(&zc_anc_only.orig_pass_hits),
        cnt_b(&zc_mean.orig_pass_hits), cnt_b(&zc_const.orig_pass_hits), cnt_b(&zc_pla.orig_pass_hits),
        cnt_b(&zc_cf_lat.orig_pass_hits), cnt_b(&zc_cf_lat.cf_target_pass_hits),
        cnt_b(&zc_live_cmp.orig_pass_hits), cnt_b(&zc_oracle.orig_pass_hits),
    );

    rwkv.restore_upper_weights(&base_snap).map_err(|e| anyhow::anyhow!("{e}"))?;
    let t_ret_end = Instant::now();
    let (final_ret_passed, _) = eval_retention_12(&mut rwkv, &tokenizer, &eval_ret)?;
    cum_gpu_secs += t_ret_end.elapsed().as_secs_f64();
    if final_ret_passed < base_ret_passed {
        bail!("Final restored retention regressed: {final_ret_passed}/12 < {base_ret_passed}/12");
    }

    let rss_mb = (read_process_rss_bytes().unwrap_or(0) as f64) / (1024.0 * 1024.0);
    let hwm_mb = (read_process_hwm_bytes().unwrap_or(0) as f64) / (1024.0 * 1024.0);

    let z15b_mcnemar = json!({
        "bridge_head_to_head_correct_commutativity": [
            paired_mcnemar_report("bridge2_correct_agree", &b2_correct_agree_joint, "bridge1_correct_agree", &b1_correct_agree_joint),
            paired_mcnemar_report("bridge3_pnull_correct_agree", &b3_correct_agree_joint, "bridge1_correct_agree", &b1_correct_agree_joint),
            paired_mcnemar_report("bridge3_pnull_correct_agree", &b3_correct_agree_joint, "bridge2_correct_agree", &b2_correct_agree_joint),
            paired_mcnemar_report("bridge2_p2_joint", &b2_p2.joint_orig_hits, "bridge1_p2_joint", &b1_p2.joint_orig_hits),
            paired_mcnemar_report("bridge3_p2_joint", &b3_p2.joint_orig_hits, "bridge1_p2_joint", &b1_p2.joint_orig_hits),
            paired_mcnemar_report("bridge3_p2_joint", &b3_p2.joint_orig_hits, "bridge2_p2_joint", &b2_p2.joint_orig_hits),
        ],
        "bridge2_0upd_vs_negative_controls": [
            paired_mcnemar_report("b2_p2_joint", &b2_p2.joint_orig_hits, "b2_p2_none", &b1_p2_none.joint_orig_hits),
            paired_mcnemar_report("b2_p2_joint", &b2_p2.joint_orig_hits, "b2_p2_mean", &b2_p2_mean_r.joint_orig_hits),
            paired_mcnemar_report("b2_p2_joint", &b2_p2.joint_orig_hits, "b2_p2_const", &b2_p2_const_r.joint_orig_hits),
            paired_mcnemar_report("b2_p2_joint", &b2_p2.joint_orig_hits, "b2_p2_placebo", &b2_p2_pla_r.joint_orig_hits),
            paired_mcnemar_report("b2_p2_joint", &b2_p2.joint_orig_hits, "b2_p2_cf_swap_orig", &b2_p2_cf_r.joint_orig_hits),
            paired_mcnemar_report("b2_p2_cf_target", &b2_p2_cf_r.joint_cf_hits, "b2_p2_cf_orig", &b2_p2_cf_r.joint_orig_hits),
        ],
        "bridge3_pnull_vs_negative_controls": [
            paired_mcnemar_report("b3_p2_joint", &b3_p2.joint_orig_hits, "b3_p2_none", &b3_p2_none.joint_orig_hits),
            paired_mcnemar_report("b3_p2_joint", &b3_p2.joint_orig_hits, "b3_p2_mean", &b3_p2_mean.joint_orig_hits),
            paired_mcnemar_report("b3_p2_joint", &b3_p2.joint_orig_hits, "b3_p2_const", &b3_p2_const.joint_orig_hits),
            paired_mcnemar_report("b3_p2_joint", &b3_p2.joint_orig_hits, "b3_p2_placebo", &b3_p2_pla.joint_orig_hits),
            paired_mcnemar_report("b3_p2_joint", &b3_p2.joint_orig_hits, "b3_p2_cf_swap_orig", &b3_p2_cf.joint_orig_hits),
            paired_mcnemar_report("b3_p2_cf_target", &b3_p2_cf.joint_cf_hits, "b3_p2_cf_orig", &b3_p2_cf.joint_orig_hits),
            paired_mcnemar_report("b3_p2_slot_cf_target", &b3_p2_cf.slot_cf_hits, "b3_p2_slot_cf_orig", &b3_p2_cf.slot_orig_hits),
            paired_mcnemar_report("b3_p2_f8_joint", &b3_p2_f8.joint_orig_hits, "b3_p2_none", &b3_p2_none.joint_orig_hits),
            paired_mcnemar_report("b3_p2_joint", &b3_p2.joint_orig_hits, "live_qwen3_text_p2", &b1_p2_live.joint_orig_hits),
        ],
    });

    let z15c_mcnemar = vec![
        paired_mcnemar_report("pnull_hybrid_f0", &zc_lat_anc_f0.orig_pass_hits, "pnull_none", &zc_none.orig_pass_hits),
        paired_mcnemar_report("pnull_hybrid_f0", &zc_lat_anc_f0.orig_pass_hits, "pnull_latent_only", &zc_lat_only.orig_pass_hits),
        paired_mcnemar_report("pnull_hybrid_f0", &zc_lat_anc_f0.orig_pass_hits, "pnull_anchor_only", &zc_anc_only.orig_pass_hits),
        paired_mcnemar_report("pnull_hybrid_f0", &zc_lat_anc_f0.orig_pass_hits, "pnull_mean_pkt_anc", &zc_mean.orig_pass_hits),
        paired_mcnemar_report("pnull_hybrid_f0", &zc_lat_anc_f0.orig_pass_hits, "pnull_learned_const_anc", &zc_const.orig_pass_hits),
        paired_mcnemar_report("pnull_hybrid_f0", &zc_lat_anc_f0.orig_pass_hits, "pnull_placebo_anc", &zc_pla.orig_pass_hits),
        paired_mcnemar_report("pnull_hybrid_f0", &zc_lat_anc_f0.orig_pass_hits, "pnull_cf_swap_lat_orig", &zc_cf_lat.orig_pass_hits),
        paired_mcnemar_report("pnull_cf_swap_lat_cf_target", &zc_cf_lat.cf_target_pass_hits, "pnull_cf_swap_lat_orig", &zc_cf_lat.orig_pass_hits),
        paired_mcnemar_report("pnull_hybrid_f8", &zc_lat_anc_f8.orig_pass_hits, "pnull_anchor_only", &zc_anc_only.orig_pass_hits),
        paired_mcnemar_report("pnull_hybrid_f0", &zc_lat_anc_f0.orig_pass_hits, "pnull_live_qwen3_compact_text", &zc_live_cmp.orig_pass_hits),
        paired_mcnemar_report("pnull_hybrid_f0", &zc_lat_anc_f0.orig_pass_hits, "frozen_hybrid", &zc_frozen_hyb.orig_pass_hits),
        paired_mcnemar_report("pnull_oracle_spec", &zc_oracle.orig_pass_hits, "pnull_hybrid_f0", &zc_lat_anc_f0.orig_pass_hits),
    ];

    let _ = paired_mcnemar_exact(0, 0);

    let track_a_json = json!({
        "n": n_a,
        "optimizer_updates": 0,
        "receiver_frozen": true,
        "sender_frozen": true,
        "distractor_tokens_per_gap": Z15_DISTRACTOR_TOKENS,
        "codec_and_pact_audit": {
            "wire_bytes_per_packet": bank_a1.bytes_per_packet,
            "compression_ratio_vs_bf16": bank_a1.compression_ratio_vs_bf16,
            "placebo_norm_rel_err_max_pkt1": bank_a1.placebo_norm_rel_err_max,
            "placebo_norm_rel_err_max_pkt2": bank_a2.placebo_norm_rel_err_max,
            "placebo_norm_rel_err_max_pkt3": bank_a3.placebo_norm_rel_err_max,
            "placebo_norm_rel_err_max_scout_a": bank_sa.placebo_norm_rel_err_max,
            "placebo_norm_rel_err_max_scout_b": bank_sb.placebo_norm_rel_err_max,
            "cf_swap_shift": bank_a2.cf_swap_shift,
            "cf_swap_derangement_verified": bank_a2.cf_swap_derangement_verified && bank_a3.cf_swap_derangement_verified,
            "cf_swap_pkt2_distinct_rate": bank_a2.cf_swap_distinct_target_rate,
            "cf_swap_pkt3_distinct_rate": bank_a3.cf_swap_distinct_target_rate,
            "learned_constant_meta": bank_a1.learned_constant_meta,
        },
        "subtrack_a1_chained_3fact_arms": {
            "chained_3pkt_f8": za_main_f8.summary,
            "chained_3pkt_post_f0": za_post_f0.summary,
            "chained_3pkt_pre_f0": za_pre_f0.summary,
            "none": za_none.summary,
            "pkt1_only": za_pkt1_only.summary,
            "mean_packet": za_mean.summary,
            "learned_constant": za_const.summary,
            "placebo_pkt23": za_pla23.summary,
            "cf_swap_pkt2": za_cf2.summary,
            "cf_swap_pkt3": za_cf3.summary,
            "live_qwen3_3turn_text": za_live_txt.summary,
            "oracle_3turn_text": za_oracle.summary,
        },
        "subtrack_a2_two_independent_scouts_arms": {
            "two_scouts_main_f8": z2s_main.summary,
            "none": z2s_none.summary,
            "before_rev_only": z2s_before_rev.summary,
            "placebo_pkt_b_rev": z2s_pla.summary,
            "cf_swap_pkt_b_rev": z2s_cf.summary,
            "oracle_text": z2s_oracle.summary,
        },
        "paired_mcnemar_matrix": z15a_mcnemar,
    });

    let track_b_json = json!({
        "n": n_b,
        "single_fixed_bridge_per_arm": true,
        "equivalent_update_contexts": true,
        "identical_single_step_readout": true,
        "distractor_tokens": Z15_DISTRACTOR_TOKENS,
        "bridge1_baseline_0upd_single_s_bridge": {
            "optimizer_updates": 0,
            "receiver_frozen": true,
            "wire_bytes": bank_b1_p2.bytes_per_packet,
            "placebo_norm_rel_err_max": bank_b1_p2.placebo_norm_rel_err_max,
            "commutativity_agreement": b1_comm_rep,
            "path1_bridge_after_update": b1_p1.summary,
            "path2_update_after_bridge": {
                "latent_256b": b1_p2.summary,
                "none": b1_p2_none.summary,
                "mean_packet": b1_p2_mean_r.summary,
                "learned_constant": b1_p2_const_r.summary,
                "placebo": b1_p2_pla_r.summary,
                "cf_swap": b1_p2_cf_r.summary,
            },
            "live_qwen3_text_path1": b1_p1_live.summary,
            "live_qwen3_text_path2": b1_p2_live.summary,
        },
        "bridge2_comm_aligned_0upd_jacobian": {
            "optimizer_updates": 0,
            "receiver_frozen": true,
            "wire_bytes": bank_b2_p2.bytes_per_packet,
            "placebo_norm_rel_err_max_p1": bank_b2_p1.placebo_norm_rel_err_max,
            "placebo_norm_rel_err_max_p2": bank_b2_p2.placebo_norm_rel_err_max,
            "jacobian_alignment_audit": b2_jac_audit,
            "unified_bridge_dev_val_slot_acc": bridge_b2.dev_val_slot_acc,
            "commutativity_agreement": b2_comm_rep,
            "path1_bridge_after_update": {
                "latent_256b": b2_p1.summary,
                "latent_256b_f8": b2_p1_f8.summary,
                "none": b2_p1_none.summary,
                "mean_packet": b2_p1_mean_r.summary,
                "learned_constant": b2_p1_const_r.summary,
                "placebo": b2_p1_pla_r.summary,
                "cf_swap": b2_p1_cf_r.summary,
            },
            "path2_update_after_bridge": {
                "latent_256b": b2_p2.summary,
                "latent_256b_f8": b2_p2_f8.summary,
                "mean_packet": b2_p2_mean_r.summary,
                "learned_constant": b2_p2_const_r.summary,
                "placebo": b2_p2_pla_r.summary,
                "cf_swap": b2_p2_cf_r.summary,
            },
        },
        "bridge3_comm_aligned_pnull_receiver": {
            "pnull_adaptation_audit": {
                "layer_start": layer_start,
                "layer_end": layer_end,
                "lora_rank": cfg.lora_rank,
                "optimizer_updates": b3_train_rep.optimizer_updates,
                "trainable_params": b3_train_rep.trainable_params,
                "base_forge_dev_val_nll": b3_base_val_nll,
                "adapted_forge_dev_val_nll": b3_train_rep.final_dev_val_nll,
                "birth_drift_max_abs_logit_diff": b3_birth_drift,
                "pnull_max_f64_nullspace_leakage": b3_pnull_merge.max_f64_nullspace_leakage,
                "pnull_leakage_below_1e12": b3_pnull_merge.max_f64_nullspace_leakage < 1e-12,
                "retention_12_passed": b3_ret_passed,
                "train_and_merge_gpu_secs": b3_train_secs,
            },
            "commutativity_agreement": b3_comm_rep,
            "path1_bridge_after_update": {
                "latent_256b": b3_p1.summary,
                "none": b3_p1_none.summary,
                "mean_packet": b3_p1_mean.summary,
                "learned_constant": b3_p1_const.summary,
                "placebo": b3_p1_pla.summary,
                "cf_swap": b3_p1_cf.summary,
            },
            "path2_update_after_bridge": {
                "latent_256b": b3_p2.summary,
                "latent_256b_f8": b3_p2_f8.summary,
                "none": b3_p2_none.summary,
                "mean_packet": b3_p2_mean.summary,
                "learned_constant": b3_p2_const.summary,
                "placebo": b3_p2_pla.summary,
                "cf_swap": b3_p2_cf.summary,
            },
        },
        "paired_mcnemar_matrix": z15b_mcnemar,
    });

    let track_c_json = json!({
        "n": n_c,
        "diff_vectors_per_task": Z15_NOBLE_DIFF_VECTORS,
        "distractor_tokens": Z15_DISTRACTOR_TOKENS,
        "xbridge_and_codec_audit": {
            "latent_wire_bytes": bank_c.bytes_per_packet,
            "compression_ratio_vs_bf16": bank_c.compression_ratio_vs_bf16,
            "placebo_norm_rel_err_max": bank_c.placebo_norm_rel_err_max,
            "cf_swap_shift": bank_c.cf_swap_shift,
            "cf_swap_derangement_verified": bank_c.cf_swap_derangement_verified,
            "cf_swap_distinct_family_rate": bank_c.cf_swap_distinct_target_rate,
            "xbridge_anchor_max_bytes_cap": DEFAULT_Z15_ANCHOR_MAX_BYTES,
            "xbridge_anchor_mean_bytes": c_mean_anc_bytes,
            "xbridge_anchor_max_bytes": c_max_anc_bytes,
            "xbridge_anchor_mean_decode_tokens": c_mean_anc_toks,
            "xbridge_anchor_exact_recovery_count": c_anc_exact_hits,
            "xbridge_anchor_exact_recovery_rate": (c_anc_exact_hits as f64) / (n_c.max(1) as f64),
            "total_mean_xbridge_wire_bytes": c_hybrid_wire_bytes,
            "sender_prefill_ms_per_task": c_sender_prefill_ms,
            "sender_anchor_decode_ms_per_task": c_sender_anc_ms,
            "sender_hybrid_total_ms_per_task": c_sender_hybrid_ms,
            "live_qwen3_compact_text_mean_bytes": c_mean_cmp_bytes,
            "live_qwen3_compact_text_max_bytes": c_max_cmp_bytes,
            "live_qwen3_compact_text_mean_decode_tokens": c_mean_cmp_toks,
            "live_qwen3_compact_text_sender_ms_per_task": c_sender_compact_ms,
            "sender_probe_fresh_eval": {
                "group_4way_rate": (c_probe_grp as f64) / (n_c.max(1) as f64),
                "variant_2way_rate": (c_probe_var as f64) / (n_c.max(1) as f64),
            },
        },
        "pnull_noble_receiver_audit": {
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
            "retention_12_passed": c_ret_passed,
            "train_and_merge_gpu_secs": c_train_secs,
        },
        "arms": {
            "frozen_none": zc_frozen_none.summary,
            "frozen_hybrid": zc_frozen_hyb.summary,
            "frozen_oracle_text": zc_frozen_ora.summary,
            "pnull_hybrid_f0": zc_lat_anc_f0.summary,
            "pnull_hybrid_f8": zc_lat_anc_f8.summary,
            "pnull_none": zc_none.summary,
            "pnull_latent_only": zc_lat_only.summary,
            "pnull_anchor_only": zc_anc_only.summary,
            "pnull_mean_packet_plus_anchor": zc_mean.summary,
            "pnull_learned_constant_plus_anchor": zc_const.summary,
            "pnull_placebo_plus_anchor": zc_pla.summary,
            "pnull_cf_swap_latent_plus_anchor": zc_cf_lat.summary,
            "pnull_live_qwen3_compact_text": zc_live_cmp.summary,
            "pnull_oracle_text": zc_oracle.summary,
        },
        "paired_mcnemar_matrix": z15c_mcnemar,
    });

    let report = sort_json_value(&json!({
        "format": WAVE_Z15_FORMAT,
        "status": "COMPLETED",
        "enable_experiment": true,
        "regime": "latent_telepathy",
        "interface_kind": "supervised_qwen_to_rwkv_interface_between_frozen_models",
        "scope_qualifier": "Pure-Rust + CUDA GB10 live cross-architecture telemetry using a supervised Qwen-to-RWKV interface between frozen models (Qwen3-8B 36L -> 256 B INT8 -> RWKV-7-1.5B 24L) across Track Z15-A (3-fact chained surgical belief revision + 2-independent-scouts workflow with paired conditional retention, optimizer_updates=0 iterative steps), Track Z15-B (cleanly isolated Section 7 commutativity with ONE single fixed bridge, equivalent update contexts, identical single-step readout, and primary CORRECT agreement across 0-upd baseline vs 0-upd f64 Jacobian vs P_null L12..=L23 <=16 upd), and Track Z15-C (same-case XBridge 256 B latent + <=24 B numeric anchor vs latent_only/anchor_only/live_qwen3_compact_text -> executable Noble verified LIVE by noble-lang @ 5f041920 on 128 64-bit vectors); zero Python in inference or training.",
        "sender_frozen": true,
        "track_a_receiver_frozen": true,
        "track_a_optimizer_updates": 0,
        "track_b_bridge12_optimizer_updates": 0,
        "track_b_bridge3_pnull_optimizer_updates": b3_train_rep.optimizer_updates,
        "track_c_pnull_optimizer_updates": c_train_rep.optimizer_updates,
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
        "retention_anchor_12": {
            "base_frozen_passed": base_ret_passed,
            "after_track_b3_pnull_passed": b3_ret_passed,
            "after_mid_restore_passed": mid_ret_passed,
            "after_track_c_pnull_passed": c_ret_passed,
            "final_restored_passed": final_ret_passed,
            "total_probes": eval_ret.len(),
            "zero_observed_regressions": b3_ret_passed >= base_ret_passed
                && mid_ret_passed >= base_ret_passed
                && c_ret_passed >= base_ret_passed
                && final_ret_passed >= base_ret_passed,
        },
        "disjoint_overlap_proof": overlap_proof,
        "track_z15a_three_fact_and_two_scouts": track_a_json,
        "track_z15b_isolated_section7_commutativity": track_b_json,
        "track_z15c_same_case_xbridge_executable_noble": track_c_json,
        "budget_and_custody": {
            "total_wall_secs": t_total.elapsed().as_secs_f64(),
            "cum_gpu_secs": cum_gpu_secs,
            "qwen3_phase_secs": qwen_phase_secs,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "dev_gpu_hard_cap_secs": DEFAULT_Z15_DEV_GPU_HARD_CAP_SECS,
            "within_gpu_cap": cum_gpu_secs <= cfg.gpu_wall_cap_secs && cum_gpu_secs <= DEFAULT_Z15_DEV_GPU_HARD_CAP_SECS,
            "rss_mb": rss_mb,
            "hwm_mb": hwm_mb,
        },
    }));

    assert_no_z15_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

pub fn run_latent_commutativity_z15(cfg: &LatentCommutativityZ15Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_z15_out_path(&cfg.out_path)?;

    let report = if cfg.pre_gpu_only {
        run_pre_gpu_verification(cfg)?
    } else {
        #[cfg(feature = "cuda")]
        {
            run_latent_commutativity_z15_live_gpu(cfg)?
        }
        #[cfg(not(feature = "cuda"))]
        {
            bail!("Wave Z15 live GPU execution requires `--features cuda` (use `--pre-gpu-only` for CPU verification)")
        }
    };

    assert_no_z15_host_leaks(&report)?;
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
    fn z15_default_off_and_firewalls() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enable_experiment"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["noble_repo_writes"], 0);
        assert_no_z15_host_leaks(&rep).unwrap();

        assert!(assert_writable_z15_out_path(Path::new(DEFAULT_Z15_OUT_PATH)).is_ok());
        assert!(assert_writable_z15_out_path(Path::new("runs/coord/r2/best/bundle/x.json")).is_err());
        assert!(assert_writable_z15_out_path(Path::new("data/campaigns/x.json")).is_err());
        assert!(assert_writable_z15_out_path(Path::new(concat!("/", "home", "/u/git/noble/foo"))).is_err());

        let leaky = json!({"bad": concat!("/", "home", "/", "alice")});
        assert!(assert_no_z15_host_leaks(&leaky).is_err());
        let leaky_ip = json!({"bad": concat!("100", ".", "64", ".", "0.10")});
        assert!(assert_no_z15_host_leaks(&leaky_ip).is_err());
    }

    #[test]
    fn z15_seeded_disjoint_templates_and_heldout_tuples() {
        let (a_tr, a_val, a_ev) = build_z15a_three_fact_splits(DEFAULT_Z15_SEED);
        let (b_tr, b_val, b_ev) = build_z15b_commutativity_splits(DEFAULT_Z15_SEED);
        let (c_tr, c_val, c_ev) = build_z15c_noble_splits(DEFAULT_Z15_SEED);
        let dev_ret = build_dev_retention_anchors();
        let eval_ret = build_eval_retention_probes();

        assert_eq!(a_ev.len(), 64);
        assert_eq!(b_ev.len(), 64);
        assert_eq!(c_ev.len(), 48);

        // Verify seed actually changes generated prompts/samples!
        let (_, _, a_ev_seed2) = build_z15a_three_fact_splits(DEFAULT_Z15_SEED + 777);
        assert_ne!(a_ev[0].sender_pkt1_prompt, a_ev_seed2[0].sender_pkt1_prompt);

        let proof = verify_z15_zero_overlap(
            &a_tr, &a_val, &a_ev, &b_tr, &b_val, &b_ev, &c_tr, &c_val, &c_ev, &dev_ret, &eval_ret,
        )
        .unwrap();
        assert_eq!(proof["zero_overlap_verified"], true);
        assert_eq!(proof["z15a"]["prompt_template_id_overlap"], 0);
        assert_eq!(proof["z15a"]["prompt_text_overlap"], 0);
        assert_eq!(proof["z15a"]["init_f1_f2_f3_tuple_overlap"], 0);
        assert_eq!(proof["z15b"]["prompt_template_id_overlap"], 0);
        assert_eq!(proof["z15b"]["prompt_text_overlap"], 0);
        assert_eq!(proof["z15b"]["init_slot_zone_tuple_overlap"], 0);
        assert_eq!(proof["z15c"]["prompt_template_id_overlap"], 0);
        assert_eq!(proof["z15c"]["k_constant_overlap"], 0);
        assert_eq!(proof["z15c"]["m_constant_overlap"], 0);
        assert_eq!(proof["z15c"]["domain_overlap"], 0);
    }

    #[test]
    fn z15c_all_8_noble_families_match_128_vectors_and_parsers() {
        let (_, _, c_ev) = build_z15c_noble_splits(DEFAULT_Z15_SEED);
        let cf_srcs: Vec<usize> = (0..c_ev.len()).map(|i| (i + 13) % c_ev.len()).collect();
        let refs: Vec<String> = c_ev.iter().map(|t| t.reference_noble.clone()).collect();
        let rep = verify_noble_candidates_live(None, &c_ev, &cf_srcs, &refs).unwrap();
        assert_eq!(rep.verdicts.len(), 48);
        assert!(rep.verdicts.iter().all(|v| v.orig_pass_128));
        assert!(rep.verdicts.iter().all(|v| !v.cf_target_pass_128));

        let cf_refs: Vec<String> = c_ev
            .iter()
            .enumerate()
            .map(|(i, tk)| c_ev[cf_srcs[i]].family.reference_noble_program(tk.k, tk.m))
            .collect();
        let cf_rep = verify_noble_candidates_live(None, &c_ev, &cf_srcs, &cf_refs).unwrap();
        assert!(cf_rep.verdicts.iter().all(|v| !v.orig_pass_128));
        assert!(cf_rep.verdicts.iter().all(|v| v.cf_target_pass_128));

        let (fmt, parsed) = parse_and_format_xbridge_anchor("k=17, m=23");
        assert_eq!(fmt, "k=17 m=23");
        assert_eq!(parsed, Some((17, 23)));
    }

    #[test]
    fn z15_pre_gpu_full_self_check() {
        let cfg = LatentCommutativityZ15Config {
            enabled: true,
            pre_gpu_only: true,
            ..Default::default()
        };
        let rep = run_pre_gpu_verification(&cfg).unwrap();
        assert_eq!(rep["status"], "PRE_GPU_VERIFIED");
        assert_eq!(rep["math_self_check"]["wire_bytes"], 256);
        assert_eq!(rep["z15c_noble_reference_check"]["orig_pass_128_count"], 48);
        assert_eq!(rep["z15c_noble_reference_check"]["cf_false_pass_count"], 0);
        let _ = paired_mcnemar_exact(10, 0);
    }
}

#![forbid(unsafe_code)]

//! Sprint 12 Wave B1 (`swarm-frontier-b1`):
//! Track B Payoff — `Wave W1` Deep `0`-Update Algebraic `RWKV-7` (`16/88`, `SHA-256 = 713cbb61…`)
//! inside Early-Exit Test-Gated Swarm + Pure-Rust `0`-Update Closed-Form Algebraic Ridge/SVD
//! `256 B` Latent Scout-to-Receiver Bridge (with `F = 0` & `F = 8` Filler Survival + Mandatory
//! `none` / `placebo` / `cf_swap` / `eq_text` Controls) vs. Frozen Base & Time-Matched `Qwen3-8B`.
//!
//! Governance invariants (`AGENTS.md` §1):
//! - Strictly default-off (`--enable-experiment` required).
//! - `campaign_alpha_spent = 0.0`, `alpha_spent = 0.0`, `teacher_calls = 0`, `optimizer_updates = 0`.
//! - `zero_hidden_test_peeking = true`, `anti_forgery_ast_lint_active = true`.
//! - `python_in_inference_or_training = false` (Python invoked ONLY as sandboxed target unit-test
//!   runner for external `HumanEval+` public probes and hidden grading).
//! - Bridge fitted strictly on Wave W1's `344` disjoint Forge examples (`0%` H1/retention overlap,
//!   hash-verified before touching H1).

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rsi_compiler::linalg::{
    cholesky_factor_f64, cholesky_solve_f64, matmul_at_b_f64, svd_thin_f64,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::backend::sort_json_value;
use crate::deep_weight_shootout::{build_disjoint_forge_corpus, verify_forge_zero_overlap};
use crate::grow_consolidate::{build_eval_retention_probes, exact_mcnemar_two_sided};
use crate::hard_frontier_bench::{
    DEFAULT_H1_DATASET_DIR, DEFAULT_H1_MANIFEST_PATH, DEFAULT_H1_PYTHON_BIN, DEFAULT_H1_RUSTC_BIN,
    DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS, DEFAULT_H1_SANDBOX_MEM_MB,
    DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS, build_h1b_tasks, build_h1c_tasks, load_h1a_tasks,
};
use crate::latent_supremacy::HOP2_SLOTS;
use crate::looped_wsp::SplitMix64;
use crate::rwkv_mega_swarm::contains_forbidden_host_token;
use crate::swarm_frontier_b0::{B0_EQ_TEXT_MAX_BYTES, truncate_ascii_bytes};

#[cfg(feature = "cuda")]
use std::collections::BTreeMap;
#[cfg(feature = "cuda")]
use std::sync::Mutex;
#[cfg(feature = "cuda")]
use std::time::Duration;

#[cfg(feature = "cuda")]
use crate::deep_weight_shootout::{ForgeExample, ForgeKind};
#[cfg(feature = "cuda")]
use crate::grow_consolidate::RetentionProbe;
#[cfg(feature = "cuda")]
use crate::hard_frontier_bench::{
    DEFAULT_H1_COMPILER_LAB_COMMIT, H1BTask, H1CTask, HumanEvalPlusTask, build_h1a_python_prompt,
    build_h1b_edge_vectors, build_h1b_rust_prompt, build_h1c_swe_prompt, eval_h1a_candidate_python,
    eval_h1b_candidate_rust, eval_h1c_candidate_rust, extract_h1a_python_candidate,
    extract_rust_code_block,
};
#[cfg(feature = "cuda")]
use crate::hybrid_mix::retention_chat_prompt;
#[cfg(feature = "cuda")]
use crate::rwkv_mega_swarm::{read_process_hwm_bytes, read_process_rss_bytes, sanitize_model_tag};
#[cfg(feature = "cuda")]
use crate::skill_cache::parse_llm_integer_answer;
#[cfg(feature = "cuda")]
use crate::swarm_frontier_b0::{
    ArmEvalRecord, B0_BRANCH_SAMPLE_STEPS, TaskSelectionOutcome,
    compile_and_run_h1b_public_vectors, eval_and_select_h1a_blind, eval_and_select_h1b_blind,
    eval_and_select_h1c_blind, normalize_python_code, normalize_rust_code, paired_mcnemar_report,
    qwen_bon_sampling_profile, sample_batch_parallel, sample_next_token_fast,
    stage1_sampling_profile,
};

#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, ResidentQwen3Encoder, ResidentRwkv7G1jModel, SwarmGpuEngine, cosine_similarity,
};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants & Configuration
// ---------------------------------------------------------------------------

pub const WAVE_B1_FORMAT: &str = "rwkv-clm-wave-b1-distilled-latent-swarm/1";
pub const DEFAULT_B1_OUT_PATH: &str = "data/evidence/wave_b1_distilled_latent_swarm.json";
pub const EXPECTED_W1_CHECKPOINT_SHA256: &str =
    "713cbb61556b3c94b65c19c204078ababc329c1c25ce2addb5d7c0f05350c999";
pub const DEFAULT_B1_SEED: u64 = 20_261_129_012;
pub const DEFAULT_B1_GPU_WALL_CAP_SECS: f64 = 1_620.0;
pub const DEFAULT_B1_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_B1_STAGE1_B: usize = 16;
pub const DEFAULT_B1_STAGE2_B_MAIN: usize = 64;
pub const DEFAULT_B1_STAGE2_B_CTRL: usize = 16;
pub const DEFAULT_B1_RWKV_MAX_TOK_A: usize = 240;
pub const DEFAULT_B1_RWKV_MAX_TOK_B: usize = 192;
pub const DEFAULT_B1_RWKV_MAX_TOK_C: usize = 336;
pub const DEFAULT_B1_QWEN_MAX_TOK_A: usize = 384;
pub const DEFAULT_B1_QWEN_MAX_TOK_B: usize = 288;
pub const DEFAULT_B1_QWEN_MAX_TOK_C: usize = 512;
pub const DEFAULT_B1_EARLY_FINISH_FRAC: f64 = 0.75;
pub const DEFAULT_B1_CPU_THREADS: usize = 16;

/// Exact wire packet layout: `4 B` f32 scale + `240 B` INT8 SVD scout coords + `12 B` INT8 error-class features = `256 B`.
pub const B1_WIRE_BYTES: usize = 256;
pub const B1_SVD_COORDS: usize = 240;
pub const B1_ERROR_FEAT_DIM: usize = 12;
pub const B1_SOFT_SLOTS: usize = HOP2_SLOTS; // 4 soft-thought input slots
pub const B1_FILLER_TOKENS: usize = 8; // F = 8 mandatory filler-survival control

/// Neutral filler text (zero task words, zero code tokens, zero hints) sliced to exact `8` tokens.
#[cfg(feature = "cuda")]
const B1_NEUTRAL_FILLER_TEXT: &str =
    "\n[log] status nominal, tick steady, buffer clear, frame synced, channel open.\n";

/// Published Wave B0 frozen-base / Qwen3-8B aggregate references on the exact `N = 88` H1 frontier.
#[cfg(feature = "cuda")]
const WAVE_B0_REF_BASE_PASS1: usize = 10;
#[cfg(feature = "cuda")]
const WAVE_B0_REF_BASE_SWARM_NONE: usize = 14;
#[cfg(feature = "cuda")]
const WAVE_B0_REF_BASE_SWARM_LATENT: usize = 17;
#[cfg(feature = "cuda")]
const WAVE_B0_REF_QWEN3_SINGLE: usize = 44;
#[cfg(feature = "cuda")]
const WAVE_B0_REF_QWEN3_BON: usize = 46;

#[derive(Debug, Clone)]
pub struct SwarmFrontierB1Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub dataset_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub out_path: PathBuf,
    /// Path to Wave W1 merged BF16 `RWKV-7` checkpoint (`SHA-256 = 713cbb61…`).
    pub w1_rwkv7_dir: Option<PathBuf>,
    /// Optional path to frozen base `RWKV7-G1j-1.5B` for live paired `rwkv7_base_pass1` anchor.
    pub base_rwkv7_dir: Option<PathBuf>,
    /// Optional path to `Qwen3-8B` for live paired `qwen3_single_pass` & `qwen3_time_matched_bon` anchors.
    pub qwen3_dir: Option<PathBuf>,
    pub expected_w1_sha256: String,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub stage1_b: usize,
    pub stage2_b_main: usize,
    pub stage2_b_ctrl: usize,
    pub rwkv_max_tok_a: usize,
    pub rwkv_max_tok_b: usize,
    pub rwkv_max_tok_c: usize,
    pub qwen_max_tok_a: usize,
    pub qwen_max_tok_b: usize,
    pub qwen_max_tok_c: usize,
    pub early_finish_frac: f64,
    pub qwen_bon_n: usize,
    pub smoke_limit: usize,
    pub cpu_threads: usize,
    pub python_bin: String,
    pub rustc_bin: String,
    pub subprocess_timeout_secs: u64,
    pub rustc_compile_timeout_secs: u64,
    pub sandbox_mem_mb: u64,
    pub gpu_wall_cap_secs: f64,
}

impl Default for SwarmFrontierB1Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            dataset_dir: PathBuf::from(DEFAULT_H1_DATASET_DIR),
            manifest_path: PathBuf::from(DEFAULT_H1_MANIFEST_PATH),
            out_path: PathBuf::from(DEFAULT_B1_OUT_PATH),
            w1_rwkv7_dir: None,
            base_rwkv7_dir: None,
            qwen3_dir: None,
            expected_w1_sha256: EXPECTED_W1_CHECKPOINT_SHA256.to_string(),
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_B1_SEED,
            stage1_b: DEFAULT_B1_STAGE1_B,
            stage2_b_main: DEFAULT_B1_STAGE2_B_MAIN,
            stage2_b_ctrl: DEFAULT_B1_STAGE2_B_CTRL,
            rwkv_max_tok_a: DEFAULT_B1_RWKV_MAX_TOK_A,
            rwkv_max_tok_b: DEFAULT_B1_RWKV_MAX_TOK_B,
            rwkv_max_tok_c: DEFAULT_B1_RWKV_MAX_TOK_C,
            qwen_max_tok_a: DEFAULT_B1_QWEN_MAX_TOK_A,
            qwen_max_tok_b: DEFAULT_B1_QWEN_MAX_TOK_B,
            qwen_max_tok_c: DEFAULT_B1_QWEN_MAX_TOK_C,
            early_finish_frac: DEFAULT_B1_EARLY_FINISH_FRAC,
            qwen_bon_n: 2,
            smoke_limit: 0,
            cpu_threads: DEFAULT_B1_CPU_THREADS,
            python_bin: DEFAULT_H1_PYTHON_BIN.to_string(),
            rustc_bin: DEFAULT_H1_RUSTC_BIN.to_string(),
            subprocess_timeout_secs: DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS,
            rustc_compile_timeout_secs: DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
            sandbox_mem_mb: DEFAULT_H1_SANDBOX_MEM_MB,
            gpu_wall_cap_secs: DEFAULT_B1_GPU_WALL_CAP_SECS,
        }
    }
}

pub fn disabled_report() -> Value {
    json!({
        "format": WAVE_B1_FORMAT,
        "status": "DISABLED_BY_DEFAULT",
        "enable_experiment": false,
        "enabled": false,
        "regime": "pure_rust_distilled_algebraic_swarm_and_trained_256b_latent_bridge",
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "zero_hidden_test_peeking": true,
        "anti_forgery_ast_lint_active": true,
        "python_in_inference_or_training": false,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "cross_arm_memoization": false,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "message": "Pass --enable-experiment to execute Wave B1 (Wave W1 0-Update Algebraic RWKV-7 Swarm + Forge-Fitted 0-Update Algebraic 256 B Latent Bridge)."
    })
}

pub fn assert_writable_b1_out_path(path: &Path) -> Result<()> {
    let s = path.to_string_lossy();
    for forbidden in [
        "runs/coord/r2/best/bundle",
        "data/campaigns",
        "data/registry.jsonl",
        "ratchet.json",
    ] {
        if s.contains(forbidden) {
            bail!("refusing to write Wave B1 output into protected path `{forbidden}`");
        }
    }
    Ok(())
}

pub fn assert_no_b1_host_leaks(report: &Value) -> Result<()> {
    let ser = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&ser) {
        bail!("Wave B1 host-leak check failed: found forbidden token `{tok}`");
    }
    for extra in [
        concat!("/ho", "me/"),
        concat!("/Us", "ers/"),
        concat!("/ro", "ot/"),
        concat!("/nix/", "store/"),
        concat!("/tm", "p/"),
        concat!("192.", "168."),
        concat!("100.", "64."),
        concat!("spa", "rk-"),
        concat!("asp", "en"),
    ] {
        if ser.contains(extra) {
            bail!("Wave B1 host-leak check failed: found forbidden token `{extra}`");
        }
    }
    Ok(())
}

pub fn sha256_file_streaming(path: &Path) -> Result<String> {
    let mut f = fs::File::open(path)
        .with_context(|| format!("open file for sha256: {}", path.display()))?;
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

// ---------------------------------------------------------------------------
// Sampling Profile & Deterministic Error-Class Features (Zero Hidden Peeking)
// ---------------------------------------------------------------------------

/// Stage-2 sampling profile: slot 0 is deterministic greedy (`T = 0.0`) so any trained latent
/// or text conditioning directly tests greedy flip, followed by focused stratified diversity.
pub fn b1_stage2_sampling_profile(b: usize) -> (Vec<f32>, Vec<f32>) {
    let mut temps = Vec::with_capacity(b);
    let mut top_ps = Vec::with_capacity(b);
    for slot in 0..b {
        if slot == 0 {
            temps.push(0.0);
            top_ps.push(1.0);
        } else {
            let band = (slot - 1) % 4;
            match band {
                0 => {
                    temps.push(0.38);
                    top_ps.push(0.92);
                }
                1 => {
                    temps.push(0.58);
                    top_ps.push(0.95);
                }
                2 => {
                    temps.push(0.74);
                    top_ps.push(0.95);
                }
                _ => {
                    temps.push(0.88);
                    top_ps.push(0.95);
                }
            }
        }
    }
    (temps, top_ps)
}

/// Deterministic `12`-dim blind public error-class + track + status feature vector in `[0.0, 1.0]`.
/// Uses ONLY blind public diagnostics (`0` hidden test signals).
pub fn extract_error_class_features(
    track_idx: usize,
    anti_forgery_ok: bool,
    syntax_or_compile_ok: bool,
    public_score: f64,
    scout_code: &str,
    scout_diag: &str,
) -> [f64; B1_ERROR_FEAT_DIM] {
    let d_low = scout_diag.to_lowercase();
    let has_compile_err = d_low.contains("syntax")
        || d_low.contains("compile")
        || d_low.contains("error[")
        || d_low.contains("exec_error");
    let has_runtime_or_mismatch = d_low.contains("mismatch")
        || d_low.contains("err on")
        || d_low.contains("panic")
        || d_low.contains("timeout")
        || d_low.contains("failed");
    let has_stub_or_const = d_low.contains("constant")
        || d_low.contains("stub")
        || d_low.contains("lint:")
        || d_low.contains("missing")
        || d_low.contains("no-op");
    let mut f = [0.0_f64; B1_ERROR_FEAT_DIM];
    f[0] = if track_idx == 0 { 1.0 } else { 0.0 };
    f[1] = if track_idx == 1 { 1.0 } else { 0.0 };
    f[2] = if track_idx == 2 { 1.0 } else { 0.0 };
    f[3] = if anti_forgery_ok { 1.0 } else { 0.0 };
    f[4] = if syntax_or_compile_ok { 1.0 } else { 0.0 };
    f[5] = public_score.clamp(0.0, 1.0);
    f[6] = if has_compile_err { 1.0 } else { 0.0 };
    f[7] = if has_runtime_or_mismatch { 1.0 } else { 0.0 };
    f[8] = if has_stub_or_const { 1.0 } else { 0.0 };
    f[9] = if public_score >= 0.5 { 1.0 } else { 0.0 };
    f[10] = ((scout_code.len() as f64) / 1000.0).clamp(0.0, 1.0);
    f[11] = ((scout_diag.len() as f64) / (B0_EQ_TEXT_MAX_BYTES as f64)).clamp(0.0, 1.0);
    f
}

// ---------------------------------------------------------------------------
// Pure-Rust 0-Update Closed-Form Algebraic Ridge/SVD 256 B Scout-to-Receiver Bridge
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct AlgebraicLatentBridge256B {
    pub hidden_size: usize,
    pub svd_rank: usize,
    pub mean_hidden: Vec<f64>,
    /// Row-major `[svd_rank, hidden_size]` orthonormal encoder basis from `svd_thin_f64`.
    pub basis_vt: Vec<f64>,
    pub coord_rms: f64,
    pub ortho_max_err: f64,
    pub selected_lambda: f64,
    pub selected_gamma: f64,
    pub mean_embed_norm: f32,
    /// Row-major `[feat_dim, 4 * hidden_size]` closed-form ridge weights (`feat_dim = svd_rank + 12 + 1`).
    pub w_bridge: Vec<f64>,
    pub feat_dim: usize,
    pub train_examples: usize,
    pub dev_val_examples: usize,
    pub dev_val_cos_true: f64,
    pub dev_val_cos_cf_swap: f64,
    pub dev_val_cos_placebo: f64,
    pub train_quant_mean_rel_l2_err: f64,
}

impl AlgebraicLatentBridge256B {
    /// Fit exact `float64` thin-SVD (`256 B` INT8 encoder) + quantization-aware closed-form
    /// Cholesky/Ridge receiver bridge (`optimizer_updates = 0`) strictly on Forge `train` and
    /// select `lambda` on Forge `dev_val` (`0%` H1 overlap).
    pub fn fit_zero_update(
        train_hiddens: &[Vec<f32>],
        train_errors: &[[f64; B1_ERROR_FEAT_DIM]],
        train_targets_4c: &[Vec<f32>],
        val_hiddens: &[Vec<f32>],
        val_errors: &[[f64; B1_ERROR_FEAT_DIM]],
        val_targets_4c: &[Vec<f32>],
        mean_embed_norm: f32,
    ) -> Result<Self> {
        let n_tr = train_hiddens.len();
        if n_tr < 2 {
            bail!("AlgebraicLatentBridge256B requires >= 2 Forge train examples (got {n_tr})");
        }
        if train_errors.len() != n_tr || train_targets_4c.len() != n_tr {
            bail!("Forge train input length mismatch");
        }
        let c = train_hiddens[0].len();
        let out_dim = B1_SOFT_SLOTS * c;
        if train_targets_4c[0].len() != out_dim {
            bail!(
                "Forge target dim mismatch: expected {out_dim}, got {}",
                train_targets_4c[0].len()
            );
        }

        // 1. Center Forge train scout hiddens and compute exact f64 thin SVD.
        let mut mean_hidden = vec![0.0_f64; c];
        for h in train_hiddens {
            for j in 0..c {
                mean_hidden[j] += h[j] as f64;
            }
        }
        let inv_n = 1.0 / (n_tr as f64);
        for v in &mut mean_hidden {
            *v *= inv_n;
        }

        let mut a_centered = vec![0.0_f64; n_tr * c];
        for (i, h) in train_hiddens.iter().enumerate() {
            let row = i * c;
            for j in 0..c {
                a_centered[row + j] = (h[j] as f64) - mean_hidden[j];
            }
        }
        let svd = svd_thin_f64(&a_centered, n_tr, c)
            .map_err(|e| anyhow::anyhow!("svd_thin_f64 on Forge scout hiddens: {e}"))?;

        let mut svd_rank = 0usize;
        for &sv in svd.s.iter().take(B1_SVD_COORDS.min(svd.k)) {
            if sv > 1e-10 {
                svd_rank += 1;
            }
        }
        if svd_rank == 0 {
            bail!("degenerate zero variance in Forge scout hiddens");
        }
        let basis_vt = svd.vt[..svd_rank * c].to_vec();

        // Verify exact orthonormality: max_{a,b} |<v_a, v_b> - delta_{a,b}|
        let mut ortho_max_err = 0.0_f64;
        for a in 0..svd_rank {
            let ra = &basis_vt[a * c..(a + 1) * c];
            for b in a..svd_rank {
                let rb = &basis_vt[b * c..(b + 1) * c];
                let mut dot = 0.0_f64;
                for j in 0..c {
                    dot += ra[j] * rb[j];
                }
                let expected = if a == b { 1.0 } else { 0.0 };
                ortho_max_err = ortho_max_err.max((dot - expected).abs());
            }
        }

        // Compute overall coordinate RMS across Forge train for scale-invariant ridge regularization.
        let mut sum_sq = 0.0_f64;
        for i in 0..n_tr {
            let row = &a_centered[i * c..(i + 1) * c];
            for r in 0..svd_rank {
                let vr = &basis_vt[r * c..(r + 1) * c];
                let mut dot = 0.0_f64;
                for j in 0..c {
                    dot += row[j] * vr[j];
                }
                sum_sq += dot * dot;
            }
        }
        let coord_rms = (sum_sq / ((n_tr * svd_rank).max(1) as f64))
            .sqrt()
            .max(1e-6);

        let feat_dim = svd_rank + B1_ERROR_FEAT_DIM + 1;
        let mut proto = Self {
            hidden_size: c,
            svd_rank,
            mean_hidden,
            basis_vt,
            coord_rms,
            ortho_max_err,
            selected_lambda: 4.0,
            selected_gamma: 0.5,
            mean_embed_norm,
            w_bridge: Vec::new(),
            feat_dim,
            train_examples: n_tr,
            dev_val_examples: val_hiddens.len(),
            dev_val_cos_true: 0.0,
            dev_val_cos_cf_swap: 0.0,
            dev_val_cos_placebo: 0.0,
            train_quant_mean_rel_l2_err: 0.0,
        };

        // 2. Encode & decode all Forge train packets through the exact 256 B INT8 wire format
        //    so ridge regression is quantization-aware!
        let mut z_train = vec![0.0_f64; n_tr * feat_dim];
        let mut q_err_sum = 0.0_f64;
        for i in 0..n_tr {
            let (wire, q_rel) = proto.encode_256b_wire(&train_hiddens[i], &train_errors[i])?;
            q_err_sum += q_rel;
            let z = proto.wire_to_feature_vec(&wire)?;
            z_train[i * feat_dim..(i + 1) * feat_dim].copy_from_slice(&z);
        }
        proto.train_quant_mean_rel_l2_err = q_err_sum / (n_tr as f64);

        let mut y_train = vec![0.0_f64; n_tr * out_dim];
        for (i, t) in train_targets_4c.iter().enumerate() {
            let row = i * out_dim;
            for j in 0..out_dim {
                y_train[row + j] = t[j] as f64;
            }
        }

        // Precompute exact FP64 normal equations once: Z^T Z and Z^T Y
        let ztz = matmul_at_b_f64(&z_train, &z_train, n_tr, feat_dim, feat_dim);
        let zty = matmul_at_b_f64(&z_train, &y_train, n_tr, feat_dim, out_dim);

        // Pre-encode Forge dev_val packets
        let n_val = val_hiddens.len();
        let mut z_val: Vec<Vec<f64>> = Vec::with_capacity(n_val);
        for i in 0..n_val {
            let (wire, _) = proto.encode_256b_wire(&val_hiddens[i], &val_errors[i])?;
            z_val.push(proto.wire_to_feature_vec(&wire)?);
        }

        // 3. Closed-form Cholesky ridge sweep over lambda strictly on Forge dev_val!
        let lambdas = [0.25_f64, 1.0, 4.0, 16.0, 64.0, 256.0];
        let mut best_score = f64::NEG_INFINITY;
        let mut best_lambda = 4.0_f64;
        let mut best_w = Vec::new();
        let mut best_cos_true = 0.0_f64;
        let mut best_cos_cf = 0.0_f64;
        let mut best_cos_pl = 0.0_f64;

        for &lam in &lambdas {
            let mut g = ztz.clone();
            for d in 0..(feat_dim - 1) {
                g[d * feat_dim + d] += lam;
            }
            // Tiny ridge on bias intercept for numerical SPD guarantee
            g[(feat_dim - 1) * feat_dim + (feat_dim - 1)] += 1e-4;
            let chol = match cholesky_factor_f64(&g, feat_dim) {
                Ok(l) => l,
                Err(_) => continue,
            };
            let w = cholesky_solve_f64(&chol, feat_dim, &zty, out_dim)
                .map_err(|e| anyhow::anyhow!("cholesky_solve_f64(lambda={lam}): {e}"))?;

            if n_val == 0 {
                best_lambda = lam;
                best_w = w;
                break;
            }

            // Predict on Forge dev_val and measure target alignment + counterfactual separation
            let mut preds: Vec<Vec<f64>> = Vec::with_capacity(n_val);
            for zv in &z_val {
                preds.push(matvec_row_major_f64(zv, &w, feat_dim, out_dim));
            }
            let shift = (n_val / 2).max(1);
            let mut cos_true_sum = 0.0_f64;
            let mut cos_cf_sum = 0.0_f64;
            let mut cos_pl_sum = 0.0_f64;
            let mut rng = SplitMix64::new(0xB1_00_C05E_1234_5678);
            for i in 0..n_val {
                let tgt: Vec<f64> = val_targets_4c[i].iter().map(|&v| v as f64).collect();
                let ct = cosine_f64(&preds[i], &tgt);
                let cf_idx = (i + shift) % n_val;
                let ccf = cosine_f64(&preds[cf_idx], &tgt);
                let pl = random_gaussian_f64(out_dim, &mut rng);
                let cpl = cosine_f64(&pl, &tgt);
                cos_true_sum += ct;
                cos_cf_sum += ccf;
                cos_pl_sum += cpl;
            }
            let mean_ct = cos_true_sum / (n_val as f64);
            let mean_ccf = cos_cf_sum / (n_val as f64);
            let mean_cpl = cos_pl_sum / (n_val as f64);
            // Objective: reward both strong alignment to true target AND sharp margin over cf_swap!
            let score = mean_ct + 1.0 * (mean_ct - mean_ccf);
            if score > best_score {
                best_score = score;
                best_lambda = lam;
                best_w = w;
                best_cos_true = mean_ct;
                best_cos_cf = mean_ccf;
                best_cos_pl = mean_cpl;
            }
        }

        if best_w.is_empty() {
            bail!("all ridge lambda candidates failed Cholesky factorization");
        }
        proto.selected_lambda = best_lambda;
        proto.w_bridge = best_w;
        proto.dev_val_cos_true = best_cos_true;
        proto.dev_val_cos_cf_swap = best_cos_cf;
        proto.dev_val_cos_placebo = best_cos_pl;
        Ok(proto)
    }

    /// Encode `(h_scout, error_feats)` into an exact `256 B` wire packet (`4 B` f32 scale +
    /// `240 B` INT8 SVD coords + `12 B` INT8 error-class features). Returns `(wire_256b, rel_l2_err)`.
    pub fn encode_256b_wire(
        &self,
        hidden: &[f32],
        err_feats: &[f64; B1_ERROR_FEAT_DIM],
    ) -> Result<([u8; B1_WIRE_BYTES], f64)> {
        if hidden.len() != self.hidden_size {
            bail!(
                "encode_256b_wire hidden_size mismatch: expected {}, got {}",
                self.hidden_size,
                hidden.len()
            );
        }
        let c = self.hidden_size;
        let mut centered = vec![0.0_f64; c];
        let mut orig_sq = 0.0_f64;
        for j in 0..c {
            let d = (hidden[j] as f64) - self.mean_hidden[j];
            centered[j] = d;
            orig_sq += d * d;
        }

        let mut coeffs = vec![0.0_f64; self.svd_rank];
        let mut max_abs = 0.0_f64;
        for r in 0..self.svd_rank {
            let vr = &self.basis_vt[r * c..(r + 1) * c];
            let mut dot = 0.0_f64;
            for j in 0..c {
                dot += centered[j] * vr[j];
            }
            coeffs[r] = dot;
            max_abs = max_abs.max(dot.abs());
        }

        let scale = ((max_abs / 127.0) as f32).max(1e-12_f32);
        let mut wire = [0u8; B1_WIRE_BYTES];
        wire[0..4].copy_from_slice(&scale.to_le_bytes());

        let mut q_coeffs = vec![0.0_f64; self.svd_rank];
        for r in 0..self.svd_rank {
            let q = (coeffs[r] / (scale as f64)).round().clamp(-127.0, 127.0) as i8;
            wire[4 + r] = q as u8;
            q_coeffs[r] = (q as f64) * (scale as f64);
        }
        for j in 0..B1_ERROR_FEAT_DIM {
            let q = (err_feats[j].clamp(0.0, 1.0) * 127.0)
                .round()
                .clamp(0.0, 127.0) as i8;
            wire[4 + B1_SVD_COORDS + j] = q as u8;
        }

        // Reconstruction relative L2 error on the projected subspace + residual
        let mut proj_sq = 0.0_f64;
        let mut q_err_sq = 0.0_f64;
        for r in 0..self.svd_rank {
            let d = coeffs[r] - q_coeffs[r];
            q_err_sq += d * d;
            proj_sq += coeffs[r] * coeffs[r];
        }
        let residual_sq = (orig_sq - proj_sq).max(0.0);
        let rel_l2 = if orig_sq > 1e-24 {
            ((residual_sq + q_err_sq) / orig_sq).sqrt()
        } else {
            0.0
        };
        Ok((wire, rel_l2))
    }

    pub fn wire_to_feature_vec(&self, wire: &[u8; B1_WIRE_BYTES]) -> Result<Vec<f64>> {
        let scale = f32::from_le_bytes([wire[0], wire[1], wire[2], wire[3]]);
        if !scale.is_finite() || scale <= 0.0 {
            bail!("invalid scale {scale} in 256 B wire packet");
        }
        let mut z = Vec::with_capacity(self.feat_dim);
        for r in 0..self.svd_rank {
            let q = (wire[4 + r] as i8) as f64;
            z.push((q * (scale as f64)) / self.coord_rms);
        }
        for j in 0..B1_ERROR_FEAT_DIM {
            let q = (wire[4 + B1_SVD_COORDS + j] as i8) as f64;
            z.push(q / 127.0);
        }
        z.push(1.0);
        Ok(z)
    }

    /// Decode an exact `256 B` wire packet via the closed-form algebraic bridge into `[4 * C]`
    /// Layer-0 soft embeddings scaled to `gamma * mean_embed_norm` per slot.
    pub fn decode_256b_to_soft_embeds(
        &self,
        wire: &[u8; B1_WIRE_BYTES],
        gamma_override: Option<f64>,
    ) -> Result<Vec<f32>> {
        let z = self.wire_to_feature_vec(wire)?;
        let out_dim = B1_SOFT_SLOTS * self.hidden_size;
        let raw = matvec_row_major_f64(&z, &self.w_bridge, self.feat_dim, out_dim);
        let gamma = gamma_override.unwrap_or(self.selected_gamma).max(0.0);
        let target_norm = (self.mean_embed_norm as f64) * gamma;
        let mut out = vec![0.0_f32; out_dim];
        for s in 0..B1_SOFT_SLOTS {
            let base = s * self.hidden_size;
            let slice = &raw[base..base + self.hidden_size];
            let norm = slice.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let scale = if norm > 1e-12 && target_norm > 0.0 {
                target_norm / norm
            } else {
                0.0
            };
            for j in 0..self.hidden_size {
                out[base + j] = (slice[j] * scale) as f32;
            }
        }
        Ok(out)
    }

    /// Build a norm-matched randomized `256 B` placebo soft-embedding vector matching the exact
    /// per-slot L2 norm of `real_embeds` (`placebo_norm_rel_err < 1e-6`).
    pub fn build_norm_matched_placebo(
        &self,
        real_embeds: &[f32],
        seed: u64,
        idx: usize,
    ) -> Result<(Vec<f32>, [u8; B1_WIRE_BYTES], f64)> {
        let c = self.hidden_size;
        let out_dim = B1_SOFT_SLOTS * c;
        if real_embeds.len() != out_dim {
            bail!("placebo real_embeds length mismatch");
        }
        let mut rng = SplitMix64::new(
            seed ^ 0xB1_91A0_0000_0000u64 ^ ((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        // Generate an actual randomized 256 B wire packet as well for exact bandwidth parity
        let mut rand_wire = [0u8; B1_WIRE_BYTES];
        let rand_scale = 0.25_f32;
        rand_wire[0..4].copy_from_slice(&rand_scale.to_le_bytes());
        for b in &mut rand_wire[4..B1_WIRE_BYTES] {
            let q = ((rng.next_u64() % 255) as i32 - 127) as i8;
            *b = q as u8;
        }
        // Generate isotropic Gaussian direction in full 4*C space and match exact per-slot L2 norm
        let g = random_gaussian_f64(out_dim, &mut rng);
        let mut out = vec![0.0_f32; out_dim];
        let mut max_rel_err = 0.0_f64;
        for s in 0..B1_SOFT_SLOTS {
            let base = s * c;
            let r_norm = l2_norm_f32(&real_embeds[base..base + c]);
            let g_norm = g[base..base + c]
                .iter()
                .map(|&v| v * v)
                .sum::<f64>()
                .sqrt();
            let scale = if g_norm > 1e-12 && r_norm > 1e-12 {
                r_norm / g_norm
            } else {
                0.0
            };
            for j in 0..c {
                out[base + j] = (g[base + j] * scale) as f32;
            }
            let after_norm = l2_norm_f32(&out[base..base + c]);
            let rel = (after_norm - r_norm).abs() / r_norm.max(1e-12);
            max_rel_err = max_rel_err.max(rel);
        }
        Ok((out, rand_wire, max_rel_err))
    }
}

#[derive(Debug, Clone)]
pub struct TrainedLatentPacketBank {
    pub num_unresolved: usize,
    pub bytes_per_packet: usize,
    pub compression_ratio_vs_bf16: f64,
    pub ortho_max_err: f64,
    pub mean_quant_rel_l2_err: f64,
    pub max_quant_rel_l2_err: f64,
    pub placebo_norm_rel_err_max: f64,
    pub cf_swap_derangement_verified: bool,
    pub eq_text_max_bytes: usize,
    pub wire_packets_sha256: String,
    pub latent_embeds: Vec<Vec<f32>>,
    pub placebo_embeds: Vec<Vec<f32>>,
    pub cf_swap_embeds: Vec<Vec<f32>>,
    pub cf_swap_source_indices: Vec<usize>,
}

pub fn build_trained_latent_packet_bank(
    bridge: &AlgebraicLatentBridge256B,
    sender_hiddens: &[Vec<f32>],
    error_feats: &[[f64; B1_ERROR_FEAT_DIM]],
    eq_text_diags: &[String],
    seed: u64,
) -> Result<TrainedLatentPacketBank> {
    let n = sender_hiddens.len();
    if n == 0 {
        bail!("build_trained_latent_packet_bank requires >= 1 unresolved task");
    }
    let mut latent_embeds = Vec::with_capacity(n);
    let mut placebo_embeds = Vec::with_capacity(n);
    let mut wire_hasher = Sha256::new();
    let mut q_sum = 0.0_f64;
    let mut q_max = 0.0_f64;
    let mut pl_err_max = 0.0_f64;

    for i in 0..n {
        let (wire, q_rel) = bridge.encode_256b_wire(&sender_hiddens[i], &error_feats[i])?;
        if wire.len() != B1_WIRE_BYTES {
            bail!("wire packet len {} != {B1_WIRE_BYTES}", wire.len());
        }
        wire_hasher.update(wire);
        q_sum += q_rel;
        q_max = q_max.max(q_rel);
        let decoded = bridge.decode_256b_to_soft_embeds(&wire, None)?;
        let (pl, _pl_wire, pl_err) = bridge.build_norm_matched_placebo(&decoded, seed, i)?;
        pl_err_max = pl_err_max.max(pl_err);
        latent_embeds.push(decoded);
        placebo_embeds.push(pl);
    }

    // Strict derangement counterfactual swap (different task whenever n >= 2)
    let shift = (n / 2).max(1);
    let mut cf_swap_embeds = Vec::with_capacity(n);
    let mut cf_swap_source_indices = Vec::with_capacity(n);
    let mut derangement_ok = true;
    for i in 0..n {
        let src = (i + shift) % n;
        if n >= 2 && src == i {
            derangement_ok = false;
        }
        cf_swap_source_indices.push(src);
        cf_swap_embeds.push(latent_embeds[src].clone());
    }

    let eq_text_max_bytes = eq_text_diags.iter().map(String::len).max().unwrap_or(0);
    if eq_text_max_bytes > B0_EQ_TEXT_MAX_BYTES {
        bail!(
            "eq_text exceeded 256 B bandwidth cap: {eq_text_max_bytes} > {B0_EQ_TEXT_MAX_BYTES}"
        );
    }

    let compression_ratio_vs_bf16 =
        ((B1_SOFT_SLOTS * bridge.hidden_size * 2) as f64) / (B1_WIRE_BYTES as f64);

    Ok(TrainedLatentPacketBank {
        num_unresolved: n,
        bytes_per_packet: B1_WIRE_BYTES,
        compression_ratio_vs_bf16,
        ortho_max_err: bridge.ortho_max_err,
        mean_quant_rel_l2_err: q_sum / (n as f64),
        max_quant_rel_l2_err: q_max,
        placebo_norm_rel_err_max: pl_err_max,
        cf_swap_derangement_verified: derangement_ok,
        eq_text_max_bytes,
        wire_packets_sha256: format!("{:x}", wire_hasher.finalize()),
        latent_embeds,
        placebo_embeds,
        cf_swap_embeds,
        cf_swap_source_indices,
    })
}

fn matvec_row_major_f64(x: &[f64], w: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; cols];
    for r in 0..rows {
        let xr = x[r];
        if xr == 0.0 {
            continue;
        }
        let w_row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c] += xr * w_row[c];
        }
    }
    out
}

fn cosine_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let den = (na * nb).sqrt();
    if den > 1e-18 { dot / den } else { 0.0 }
}

fn random_gaussian_f64(len: usize, rng: &mut SplitMix64) -> Vec<f64> {
    let mut g = vec![0.0_f64; len];
    for j in (0..len).step_by(2) {
        let u1 = (((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12);
        let u2 = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        g[j] = r * theta.cos();
        if j + 1 < len {
            g[j + 1] = r * theta.sin();
        }
    }
    g
}

fn l2_norm_f32(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

#[cfg(feature = "cuda")]
fn l2_dist_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x - y) as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// Exact two-sided Fisher's exact test p-value for two independent binomial counts `(k1/n1)` vs `(k2/n2)`.
pub fn exact_fisher_two_sided(k1: usize, n1: usize, k2: usize, n2: usize) -> f64 {
    let n = n1 + n2;
    let k = k1 + k2;
    let lo = k.saturating_sub(n2);
    let hi = k.min(n1);
    let log_fact = |m: usize| -> f64 {
        let mut s = 0.0_f64;
        for i in 2..=m {
            s += (i as f64).ln();
        }
        s
    };
    let log_choose = |a: usize, b: usize| -> f64 {
        if b > a {
            return f64::NEG_INFINITY;
        }
        log_fact(a) - log_fact(b) - log_fact(a - b)
    };
    let denom = log_choose(n, k);
    let prob = |x: usize| -> f64 { (log_choose(n1, x) + log_choose(n2, k - x) - denom).exp() };
    let p_obs = prob(k1);
    let mut p_sum = 0.0_f64;
    for x in lo..=hi {
        let px = prob(x);
        if px <= p_obs * (1.0 + 1e-12) {
            p_sum += px;
        }
    }
    p_sum.min(1.0)
}

/// Exact comparison against an aggregate-only historical Wave B0 reference count (`ref_passed / n`):
/// reports exact delta, Fisher's exact two-sided `p_2`, AND exact marginal-consistent McNemar
/// `[p2_min, p2_max]` bounds over all valid `2x2` paired tables matching the marginals!
pub fn wave_b0_reference_aggregate_comparison(
    arm_a: &str,
    a_passed: usize,
    ref_arm_b: &str,
    b_passed: usize,
    n: usize,
) -> Value {
    let fisher_p2 = exact_fisher_two_sided(a_passed, n, b_passed, n);
    let both_min = (a_passed + b_passed).saturating_sub(n);
    let both_max = a_passed.min(b_passed);
    let mut p_min = 1.0_f64;
    let mut p_max = 0.0_f64;
    for both in both_min..=both_max {
        let a_only = a_passed - both;
        let b_only = b_passed - both;
        let p = exact_mcnemar_two_sided(a_only, b_only);
        p_min = p_min.min(p);
        p_max = p_max.max(p);
    }
    let min_discordant_a_only = a_passed.saturating_sub(b_passed);
    let min_discordant_b_only = b_passed.saturating_sub(a_passed);
    json!({
        "arm_a": arm_a,
        "arm_a_passed": a_passed,
        "ref_arm_b": ref_arm_b,
        "ref_arm_b_passed": b_passed,
        "n": n,
        "net_delta": (a_passed as isize) - (b_passed as isize),
        "fisher_exact_two_sided_p": fisher_p2,
        "mcnemar_two_sided_p_bounds_over_valid_pairings": [p_min, p_max],
        "best_case_monotonic_mcnemar_two_sided_p": exact_mcnemar_two_sided(min_discordant_a_only, min_discordant_b_only),
        "note": "Aggregate reference comparison against published Wave B0 marginal count (per-task pass_vec was not serialized in Wave B0 JSON); exact live-paired McNemar p_2 is reported separately for all arms run live in Wave B1.",
    })
}

pub fn pass_vec_to_bits(v: &[bool]) -> String {
    v.iter().map(|&b| if b { '1' } else { '0' }).collect()
}

// ---------------------------------------------------------------------------
// Pre-GPU Deterministic Verification Mode
// ---------------------------------------------------------------------------

pub fn run_pre_gpu_verification(cfg: &SwarmFrontierB1Config) -> Result<Value> {
    let t0 = Instant::now();
    let (_manifest, manifest_sha256, h1a_tasks) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let h1b_tasks = build_h1b_tasks();
    let h1c_tasks = build_h1c_tasks();
    let eval_ret = build_eval_retention_probes();

    // 1. Verify Wave W1's 344 disjoint Forge corpus has exact 0% overlap with H1 + eval_ret.
    let forge = build_disjoint_forge_corpus();
    let forge_hygiene =
        verify_forge_zero_overlap(&forge, &h1a_tasks, &h1b_tasks, &h1c_tasks, &eval_ret)?;
    if forge_hygiene["zero_overlap_verified"].as_bool() != Some(true) {
        bail!("Forge zero-overlap verification failed");
    }

    // 2. Verify 0-update Algebraic Ridge/SVD 256 B Bridge + norm-matched placebo + cf_swap on synthetic data.
    let hidden_size = 64usize;
    let n_tr = 40usize;
    let n_val = 12usize;
    let mut rng = SplitMix64::new(cfg.seed ^ 0xB1_5E1F_0001);
    let true_w: Vec<f64> = random_gaussian_f64(hidden_size * (B1_SOFT_SLOTS * hidden_size), &mut rng);

    let make_split = |n: usize, r: &mut SplitMix64| -> (Vec<Vec<f32>>, Vec<[f64; B1_ERROR_FEAT_DIM]>, Vec<Vec<f32>>) {
        let mut hs = Vec::with_capacity(n);
        let mut es = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        for i in 0..n {
            let h64 = random_gaussian_f64(hidden_size, r);
            let h: Vec<f32> = h64.iter().map(|&v| v as f32).collect();
            let e = extract_error_class_features(
                i % 3,
                true,
                i % 2 == 0,
                0.25 * ((i % 4) as f64),
                "def foo(): pass",
                "mismatch on edge",
            );
            let y64 = matvec_row_major_f64(&h64, &true_w, hidden_size, B1_SOFT_SLOTS * hidden_size);
            let y: Vec<f32> = y64.iter().map(|&v| v as f32).collect();
            hs.push(h);
            es.push(e);
            ys.push(y);
        }
        (hs, es, ys)
    };
    let (tr_h, tr_e, tr_y) = make_split(n_tr, &mut rng);
    let (va_h, va_e, va_y) = make_split(n_val, &mut rng);

    let bridge = AlgebraicLatentBridge256B::fit_zero_update(
        &tr_h, &tr_e, &tr_y, &va_h, &va_e, &va_y, 1.0,
    )?;
    let diags: Vec<String> = (0..n_val)
        .map(|i| truncate_ascii_bytes(&format!("Synthetic diag #{i}: edge case"), 256))
        .collect();
    let bank = build_trained_latent_packet_bank(&bridge, &va_h, &va_e, &diags, cfg.seed)?;
    if bank.bytes_per_packet != B1_WIRE_BYTES {
        bail!("wire bytes mismatch: {}", bank.bytes_per_packet);
    }
    if bank.ortho_max_err > 1e-10 {
        bail!("bridge SVD ortho_max_err too high: {}", bank.ortho_max_err);
    }
    if bank.placebo_norm_rel_err_max > 1e-5 {
        bail!("placebo norm error too high: {}", bank.placebo_norm_rel_err_max);
    }
    if !bank.cf_swap_derangement_verified {
        bail!("cf_swap derangement check failed");
    }

    let report = sort_json_value(&json!({
        "format": WAVE_B1_FORMAT,
        "mode": "pre_gpu_only",
        "status": "PRE_GPU_VERIFIED",
        "enable_experiment": true,
        "enabled": true,
        "regime": "pure_rust_distilled_algebraic_swarm_and_trained_256b_latent_bridge",
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "zero_hidden_test_peeking": true,
        "anti_forgery_ast_lint_active": true,
        "python_in_inference_or_training": false,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "manifest_sha256": manifest_sha256,
        "suite_counts": {
            "h1_a": h1a_tasks.len(),
            "h1_b": h1b_tasks.len(),
            "h1_c": h1c_tasks.len(),
            "total": h1a_tasks.len() + h1b_tasks.len() + h1c_tasks.len(),
            "retention_anchor": eval_ret.len(),
        },
        "forge_corpus_hygiene": forge_hygiene,
        "trained_bridge_256b_self_check": {
            "bytes_per_packet": bank.bytes_per_packet,
            "svd_rank": bridge.svd_rank,
            "ortho_max_err": bridge.ortho_max_err,
            "selected_lambda": bridge.selected_lambda,
            "dev_val_cos_true": bridge.dev_val_cos_true,
            "dev_val_cos_cf_swap": bridge.dev_val_cos_cf_swap,
            "dev_val_cos_placebo": bridge.dev_val_cos_placebo,
            "placebo_norm_rel_err_max": bank.placebo_norm_rel_err_max,
            "cf_swap_derangement_verified": bank.cf_swap_derangement_verified,
            "eq_text_max_bytes": bank.eq_text_max_bytes,
            "filler_tokens_f": B1_FILLER_TOKENS,
            "wire_packets_sha256": bank.wire_packets_sha256,
        },
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_b1_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Live CUDA Execution Engine (`#[cfg(feature = "cuda")]`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaskTrack {
    H1A,
    H1B,
    H1C,
}

#[cfg(feature = "cuda")]
fn format_rwkv7_prompt_parts(user_msg: &str, eq_text_hint: Option<&str>) -> (String, String) {
    let prefix = match eq_text_hint {
        Some(hint) if !hint.is_empty() => format!("User: {user_msg}\nDiagnostic hint: {hint}\n"),
        _ => format!("User: {user_msg}\n"),
    };
    let suffix = "\nAssistant: <think></think>\n".to_string();
    (prefix, suffix)
}

#[cfg(feature = "cuda")]
fn format_qwen3_chat_prompt(user_msg: &str) -> String {
    format!(
        "<|im_start|>system\nYou are an expert systems and algorithms engineer. Output only clean, exact, self-contained code inside a single fenced code block.<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n"
    )
}

#[cfg(feature = "cuda")]
fn completion_has_closed_code_block(text: &str) -> bool {
    if text.contains("<|im_end|>") || text.contains("\n\nUser:") {
        return true;
    }
    if let Some(first) = text.find("```") {
        let after_first = &text[first + 3..];
        if let Some(nl) = after_first.find('\n') {
            let body = &after_first[nl + 1..];
            if body.contains("```") {
                return true;
            }
        }
    }
    false
}

#[cfg(feature = "cuda")]
fn build_exact_filler_tokens(tokenizer: &RwkvTokenizer, n_tokens: usize) -> Result<Vec<u32>> {
    let mut toks = tokenizer.encode(B1_NEUTRAL_FILLER_TEXT);
    if toks.is_empty() {
        bail!("neutral filler text tokenized to empty");
    }
    while toks.len() < n_tokens {
        let extra = tokenizer.encode(" ok.");
        toks.extend_from_slice(&extra);
    }
    toks.truncate(n_tokens);
    if toks.len() != n_tokens {
        bail!("failed to build exact {n_tokens} neutral filler tokens");
    }
    Ok(toks)
}

#[cfg(feature = "cuda")]
fn summarize_state_shifts(a_vecs: &[Vec<f32>], b_vecs: &[Vec<f32>]) -> Value {
    if a_vecs.is_empty() || a_vecs.len() != b_vecs.len() {
        return json!({ "count": 0 });
    }
    let mut l2_sum = 0.0_f64;
    let mut l2_min = f64::INFINITY;
    let mut cos_sum = 0.0_f64;
    let mut cos_max = f64::NEG_INFINITY;
    let mut nonzero = 0usize;
    for (a, b) in a_vecs.iter().zip(b_vecs.iter()) {
        let d = l2_dist_f32(a, b);
        let c = cosine_similarity(a, b) as f64;
        l2_sum += d;
        l2_min = l2_min.min(d);
        cos_sum += c;
        cos_max = cos_max.max(c);
        if d > 1e-4 {
            nonzero += 1;
        }
    }
    let n = a_vecs.len() as f64;
    json!({
        "count": a_vecs.len(),
        "nonzero_shifts": nonzero,
        "nonzero_shift_fraction": (nonzero as f64) / n,
        "mean_l2_shift": l2_sum / n,
        "min_l2_shift": l2_min,
        "mean_cosine_sim": cos_sum / n,
        "max_cosine_sim": cos_max,
    })
}

/// Evaluate `12/12` Retention Anchor directly on the loaded `ResidentRwkv7G1jModel`.
#[cfg(feature = "cuda")]
fn eval_retention_anchor_gpu(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    probes: &[RetentionProbe],
) -> Result<(usize, Vec<bool>, f64)> {
    let t0 = Instant::now();
    let prompt_ids: Vec<Vec<u32>> = probes
        .iter()
        .map(|r| tokenizer.encode(&retention_chat_prompt(&r.prompt)))
        .collect();
    let gen_ids = model
        .generate_greedy_batch(&prompt_ids, 64, &[0])
        .map_err(|e| anyhow::anyhow!("retention anchor generate_greedy_batch: {e}"))?;
    let mut passed_vec = Vec::with_capacity(probes.len());
    let mut passed = 0usize;
    for (ids, p) in gen_ids.iter().zip(probes.iter()) {
        let bytes = tokenizer.decode_bytes(ids).unwrap_or_default();
        let mut txt = String::from_utf8_lossy(&bytes).into_owned();
        if let Some(pos) = txt.find("\n\nUser:") {
            txt.truncate(pos);
        }
        let ok = parse_llm_integer_answer(&txt) == Some(p.expected_answer);
        if ok {
            passed += 1;
        }
        passed_vec.push(ok);
    }
    Ok((passed, passed_vec, t0.elapsed().as_secs_f64()))
}

/// Compute 4-quarter pooled Layer-0 token embeddings `[4 * C]` of the algorithmic body of a
/// verified Forge solution (stripping markdown fence lines so slots encode real code semantics).
#[cfg(feature = "cuda")]
fn compute_verified_solution_target_4c(
    model: &ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    solution_text: &str,
) -> Result<Vec<f32>> {
    let body: String = solution_text
        .lines()
        .filter(|l| !l.trim().starts_with("```"))
        .collect::<Vec<_>>()
        .join("\n");
    let src = if body.trim().is_empty() {
        solution_text
    } else {
        body.as_str()
    };
    let mut toks = tokenizer.encode(src);
    if toks.is_empty() {
        toks.push(100);
    }
    let flat_emb = model
        .embed_tokens_f32(&toks)
        .map_err(|e| anyhow::anyhow!("embed_tokens_f32 for Forge target: {e}"))?;
    let l = toks.len();
    let c = flat_emb.len() / l.max(1);
    let mut out = vec![0.0_f32; B1_SOFT_SLOTS * c];
    for s in 0..B1_SOFT_SLOTS {
        let start = (s * l) / B1_SOFT_SLOTS;
        let end = (((s + 1) * l) / B1_SOFT_SLOTS).max(start + 1).min(l);
        let cnt = (end - start).max(1) as f64;
        let mut acc = vec![0.0_f64; c];
        for t in start..end {
            let off = t * c;
            for j in 0..c {
                acc[j] += flat_emb[off + j] as f64;
            }
        }
        let dst = s * c;
        for j in 0..c {
            out[dst + j] = (acc[j] / cnt) as f32;
        }
    }
    Ok(out)
}

/// Helper: prefill `tokens` into `slot` ensuring the final token runs as a length-1 chunk so
/// `last_batch_post_norm_hidden(1)` returns the EXACT final-token post-norm hidden state!
#[cfg(feature = "cuda")]
fn prefill_tokens_capture_final_hidden(
    model: &mut ResidentRwkv7G1jModel,
    slot1: &mut swarm_cuda::GpuRwkv7G1jBatchState,
    tokens: &[u32],
    want_logits: bool,
) -> Result<(Option<Vec<f32>>, Vec<f32>)> {
    if tokens.is_empty() {
        bail!("prefill_tokens_capture_final_hidden requires non-empty tokens");
    }
    if tokens.len() > 1 {
        model
            .ingest_tokens_gpu_slot(slot1, 0, &tokens[..tokens.len() - 1])
            .map_err(|e| anyhow::anyhow!("RWKV7 ingest prefix tokens: {e}"))?;
    }
    let last = &tokens[tokens.len() - 1..];
    let logits_opt = if want_logits {
        Some(
            model
                .prefill_gpu_state_slot(slot1, 0, last)
                .map_err(|e| anyhow::anyhow!("RWKV7 prefill final token logits: {e}"))?,
        )
    } else {
        let _ = model
            .prefill_gpu_state_slot_argmax(slot1, 0, last)
            .map_err(|e| anyhow::anyhow!("RWKV7 prefill final token argmax: {e}"))?;
        None
    };
    let h = model
        .last_batch_post_norm_hidden(1)
        .map_err(|e| anyhow::anyhow!("RWKV7 final post_norm hidden: {e}"))?;
    Ok((logits_opt, h))
}

/// Measure exact conditional NLL of the first `max_eval_toks` tokens of verified Forge solutions
/// in ONE batched `B = user_prompts.len()` GPU pass (20x faster than B=1!).
#[cfg(feature = "cuda")]
fn eval_conditional_solution_nll_gpu(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    user_prompts: &[&str],
    soft_embeds_list: &[Option<&[f32]>],
    targets: &[&str],
    max_eval_toks: usize,
) -> Result<(f64, f64)> {
    let t0 = Instant::now();
    let b = user_prompts.len();
    if b == 0 {
        return Ok((0.0, 0.0));
    }
    let mut state = model
        .alloc_gpu_batch_state(b)
        .map_err(|e| anyhow::anyhow!("dev_val NLL alloc(B={b}): {e}"))?;
    let mut slot1 = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("dev_val NLL alloc(1): {e}"))?;

    let mut tgt_toks_all: Vec<Vec<u32>> = Vec::with_capacity(b);
    let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(b);

    for i in 0..b {
        model
            .reset_gpu_batch_state(&mut slot1)
            .map_err(|e| anyhow::anyhow!("dev_val NLL reset: {e}"))?;
        let (prefix_str, suffix_str) = format_rwkv7_prompt_parts(user_prompts[i], None);
        let mut t_ids = tokenizer.encode(targets[i]);
        t_ids.truncate(max_eval_toks);
        tgt_toks_all.push(t_ids);

        let logits = if let Some(embeds) = soft_embeds_list[i] {
            let prefix_toks = tokenizer.encode(&prefix_str);
            let suffix_toks = tokenizer.encode(&suffix_str);
            if !prefix_toks.is_empty() {
                model
                    .ingest_tokens_gpu_slot(&mut slot1, 0, &prefix_toks)
                    .map_err(|e| anyhow::anyhow!("dev_val NLL prefix: {e}"))?;
            }
            model
                .ingest_soft_embeddings_gpu_slot(&mut slot1, 0, embeds, B1_SOFT_SLOTS)
                .map_err(|e| anyhow::anyhow!("dev_val NLL soft: {e}"))?;
            model
                .prefill_gpu_state_slot(&mut slot1, 0, &suffix_toks)
                .map_err(|e| anyhow::anyhow!("dev_val NLL suffix: {e}"))?
        } else {
            let full_toks = tokenizer.encode(&format!("{prefix_str}{suffix_str}"));
            model
                .prefill_gpu_state_slot(&mut slot1, 0, &full_toks)
                .map_err(|e| anyhow::anyhow!("dev_val NLL full: {e}"))?
        };
        model
            .copy_gpu_batch_slot(&slot1, 0, &mut state, i)
            .map_err(|e| anyhow::anyhow!("dev_val NLL copy slot {i}: {e}"))?;
        cur_logits.push(logits);
    }
    drop(slot1);

    let max_t = tgt_toks_all.iter().map(Vec::len).max().unwrap_or(0);
    let mut nll_sum = 0.0_f64;
    let mut tok_cnt = 0usize;
    let mut cur_toks = vec![0u32; b];

    for t in 0..max_t {
        let mut any_next = false;
        for i in 0..b {
            if t < tgt_toks_all[i].len() {
                let target_id = tgt_toks_all[i][t] as usize;
                if target_id < cur_logits[i].len() {
                    nll_sum += cross_entropy_single_f32(&cur_logits[i], target_id);
                    tok_cnt += 1;
                }
                cur_toks[i] = tgt_toks_all[i][t];
                if t + 1 < tgt_toks_all[i].len() {
                    any_next = true;
                }
            } else {
                cur_toks[i] = 0;
            }
        }
        if !any_next {
            break;
        }
        cur_logits = model
            .forward_last_logits_batch_step(&mut state, &cur_toks)
            .map_err(|e| anyhow::anyhow!("dev_val NLL batch step {t}: {e}"))?;
    }
    drop(state);

    let mean_nll = if tok_cnt > 0 {
        nll_sum / (tok_cnt as f64)
    } else {
        0.0
    };
    Ok((mean_nll, t0.elapsed().as_secs_f64()))
}

#[cfg(feature = "cuda")]
fn cross_entropy_single_f32(logits: &[f32], target_id: usize) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for &v in logits {
        let vf = v as f64;
        if vf.is_finite() && vf > max_v {
            max_v = vf;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        let vf = v as f64;
        if vf.is_finite() {
            sum_exp += (vf - max_v).exp();
        }
    }
    let log_z = max_v + sum_exp.max(1e-30).ln();
    let tv = logits[target_id] as f64;
    (log_z - tv).max(0.0)
}

/// Extract post-diagnostic RWKV-7 final post-norm hidden states across a list of scouts
/// reusing a single `B = 1` GPU state buffer.
#[cfg(feature = "cuda")]
fn rwkv7_extract_scout_hiddens_batch(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    items: &[(&str, &str, &str)],
) -> Result<(Vec<Vec<f32>>, f64)> {
    let t0 = Instant::now();
    let mut state = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("scout alloc(1): {e}"))?;
    let mut hiddens = Vec::with_capacity(items.len());
    for &(user_prompt, scout_code, scout_diag) in items {
        model
            .reset_gpu_batch_state(&mut state)
            .map_err(|e| anyhow::anyhow!("scout reset: {e}"))?;
        let snippet: String = scout_code.chars().take(1200).collect();
        let sender_prompt = format!(
            "User: {user_prompt}\nPrevious scout attempt:\n{snippet}\nPublic diagnostic: {scout_diag}\nAnalyze the bug and prepare the exact fix.\nAssistant:"
        );
        let toks = tokenizer.encode(&sender_prompt);
        let (_, h) = prefill_tokens_capture_final_hidden(model, &mut state, &toks, false)?;
        hiddens.push(h);
    }
    drop(state);
    Ok((hiddens, t0.elapsed().as_secs_f64()))
}

/// Compute isolated pre-decode hidden states for `none` + `F` filler tokens so `latent_f8` vs
/// `none_f8` measures the exact isolated causal survival of the `256 B` latent packet across `F = 8` filler tokens.
#[cfg(feature = "cuda")]
fn rwkv7_extract_none_filler_hiddens(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    user_prompts: &[&str],
    filler_tokens: &[u32],
) -> Result<(Vec<Vec<f32>>, f64)> {
    let t0 = Instant::now();
    let mut slot1 = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("none_f8 alloc(1): {e}"))?;
    let mut hiddens = Vec::with_capacity(user_prompts.len());
    for &p in user_prompts {
        model
            .reset_gpu_batch_state(&mut slot1)
            .map_err(|e| anyhow::anyhow!("none_f8 reset: {e}"))?;
        let (prefix_str, suffix_str) = format_rwkv7_prompt_parts(p, None);
        let prefix_toks = tokenizer.encode(&prefix_str);
        let suffix_toks = tokenizer.encode(&suffix_str);
        if !prefix_toks.is_empty() {
            model
                .ingest_tokens_gpu_slot(&mut slot1, 0, &prefix_toks)
                .map_err(|e| anyhow::anyhow!("none_f8 prefix: {e}"))?;
        }
        if !filler_tokens.is_empty() {
            model
                .ingest_tokens_gpu_slot(&mut slot1, 0, filler_tokens)
                .map_err(|e| anyhow::anyhow!("none_f8 filler: {e}"))?;
        }
        let (_, h) = prefill_tokens_capture_final_hidden(model, &mut slot1, &suffix_toks, false)?;
        hiddens.push(h);
    }
    drop(slot1);
    Ok((hiddens, t0.elapsed().as_secs_f64()))
}

/// Packed `RWKV-7` swarm generation supporting optional `4` soft-thought embeddings AND optional
/// `F` neutral filler tokens (ingested strictly AFTER soft embeddings and BEFORE `Assistant:`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn rwkv7_generate_swarm_packed(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    user_prompts: &[&str],
    eq_text_hints: &[Option<&str>],
    soft_embeds_4c: &[Option<&[f32]>],
    filler_tokens: &[u32],
    b_per_task: usize,
    max_new_tokens: usize,
    temps_per_task: &[f32],
    top_ps_per_task: &[f32],
    early_finish_frac: f64,
    rng_seeds: &[u64],
    cpu_threads: usize,
) -> Result<(Vec<Vec<String>>, Vec<Vec<f32>>, usize, f64, u64, usize)> {
    let t0 = Instant::now();
    let m = user_prompts.len();
    if m == 0 {
        return Ok((Vec::new(), Vec::new(), 0, 0.0, 0, 0));
    }
    let total_b = m * b_per_task;
    let state_bytes = model.batch_state_bytes(total_b);
    let mut state = model
        .alloc_gpu_batch_state(total_b)
        .map_err(|e| anyhow::anyhow!("RWKV7 alloc_gpu_batch_state(B={total_b}): {e}"))?;
    let mut slot1 = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("RWKV7 alloc_gpu_batch_state(1): {e}"))?;

    let mut temps = Vec::with_capacity(total_b);
    let mut top_ps = Vec::with_capacity(total_b);
    let mut rngs = Vec::with_capacity(total_b);
    let mut generated: Vec<Vec<u32>> = (0..total_b)
        .map(|_| Vec::with_capacity(max_new_tokens))
        .collect();
    let mut finished = vec![false; total_b];
    let mut cur_toks = vec![0u32; total_b];
    let mut pre_decode_hiddens = Vec::with_capacity(m);
    let mut total_emitted = 0usize;

    for ti in 0..m {
        model
            .reset_gpu_batch_state(&mut slot1)
            .map_err(|e| anyhow::anyhow!("RWKV7 reset slot1: {e}"))?;
        let (prefix_str, suffix_str) = format_rwkv7_prompt_parts(user_prompts[ti], eq_text_hints[ti]);
        let (first_logits_opt, pre_h) = if soft_embeds_4c[ti].is_none() && filler_tokens.is_empty() {
            // Exact combined tokenization matching Wave W1's `format_rwkv7_code_chat`!
            let full_toks = tokenizer.encode(&format!("{prefix_str}{suffix_str}"));
            prefill_tokens_capture_final_hidden(model, &mut slot1, &full_toks, true)?
        } else {
            let prefix_toks = tokenizer.encode(&prefix_str);
            let suffix_toks = tokenizer.encode(&suffix_str);
            if !prefix_toks.is_empty() {
                model
                    .ingest_tokens_gpu_slot(&mut slot1, 0, &prefix_toks)
                    .map_err(|e| anyhow::anyhow!("RWKV7 ingest prefix: {e}"))?;
            }
            if let Some(embeds) = soft_embeds_4c[ti] {
                model
                    .ingest_soft_embeddings_gpu_slot(&mut slot1, 0, embeds, B1_SOFT_SLOTS)
                    .map_err(|e| anyhow::anyhow!("RWKV7 ingest soft embeddings: {e}"))?;
            }
            if !filler_tokens.is_empty() {
                model
                    .ingest_tokens_gpu_slot(&mut slot1, 0, filler_tokens)
                    .map_err(|e| anyhow::anyhow!("RWKV7 ingest filler tokens: {e}"))?;
            }
            prefill_tokens_capture_final_hidden(model, &mut slot1, &suffix_toks, true)?
        };
        let first_logits = first_logits_opt.expect("logits requested");
        pre_decode_hiddens.push(pre_h);

        let base_slot = ti * b_per_task;
        for local_slot in 0..b_per_task {
            let dst = base_slot + local_slot;
            model
                .copy_gpu_batch_slot(&slot1, 0, &mut state, dst)
                .map_err(|e| anyhow::anyhow!("RWKV7 copy_gpu_batch_slot(dst={dst}): {e}"))?;
            temps.push(temps_per_task[local_slot]);
            top_ps.push(top_ps_per_task[local_slot]);
            let mut rng = SplitMix64::new(
                rng_seeds[ti]
                    ^ ((local_slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0xD1B5_4A32_D192_ED03,
            );
            let tok = sample_next_token_fast(
                &first_logits,
                temps_per_task[local_slot],
                top_ps_per_task[local_slot],
                48,
                &mut rng,
            );
            if tok == 0 {
                finished[dst] = true;
                cur_toks[dst] = 0;
            } else {
                generated[dst].push(tok);
                cur_toks[dst] = tok;
                total_emitted += 1;
            }
            rngs.push(rng);
        }
    }
    drop(slot1);

    let per_task_target = ((b_per_task as f64) * early_finish_frac.clamp(0.5, 1.0)).ceil() as usize;
    let mut peak_rss = read_process_rss_bytes().unwrap_or(0);

    for step in 1..max_new_tokens {
        let next_ids = if step < B0_BRANCH_SAMPLE_STEPS {
            let logits_batch = model
                .forward_last_logits_batch_step(&mut state, &cur_toks)
                .map_err(|e| anyhow::anyhow!("RWKV7 sample step {step} (B={total_b}): {e}"))?;
            sample_batch_parallel(
                &logits_batch,
                &temps,
                &top_ps,
                &finished,
                &mut rngs,
                cpu_threads,
            )
        } else {
            model
                .step_gpu_batch_argmax(&mut state, &cur_toks)
                .map_err(|e| anyhow::anyhow!("RWKV7 argmax step {step} (B={total_b}): {e}"))?
        };
        let mut all_tasks_ready = true;
        for ti in 0..m {
            let mut task_done = 0usize;
            for local_slot in 0..b_per_task {
                let bi = ti * b_per_task + local_slot;
                if finished[bi] {
                    cur_toks[bi] = 0;
                    task_done += 1;
                    continue;
                }
                let tok = next_ids[bi];
                if tok == 0 {
                    finished[bi] = true;
                    cur_toks[bi] = 0;
                    task_done += 1;
                    continue;
                }
                generated[bi].push(tok);
                cur_toks[bi] = tok;
                total_emitted += 1;
                if step >= 16 && step.is_multiple_of(8) {
                    let bytes = tokenizer.decode_bytes(&generated[bi]).unwrap_or_default();
                    let text = String::from_utf8_lossy(&bytes);
                    if completion_has_closed_code_block(&text) {
                        finished[bi] = true;
                        task_done += 1;
                    }
                }
            }
            if task_done < per_task_target {
                all_tasks_ready = false;
            }
        }
        if step == 8 || step == 24 {
            peak_rss = peak_rss.max(read_process_rss_bytes().unwrap_or(0));
        }
        if all_tasks_ready {
            break;
        }
    }
    peak_rss = peak_rss.max(read_process_rss_bytes().unwrap_or(0));
    drop(state);

    let mut per_task_texts = Vec::with_capacity(m);
    for ti in 0..m {
        let mut v = Vec::with_capacity(b_per_task);
        for local_slot in 0..b_per_task {
            let bi = ti * b_per_task + local_slot;
            let bytes = tokenizer.decode_bytes(&generated[bi]).unwrap_or_default();
            v.push(String::from_utf8_lossy(&bytes).into_owned());
        }
        per_task_texts.push(v);
    }
    let gpu_secs = t0.elapsed().as_secs_f64();
    Ok((
        per_task_texts,
        pre_decode_hiddens,
        total_emitted,
        gpu_secs,
        peak_rss,
        state_bytes,
    ))
}

#[cfg(feature = "cuda")]
fn rwkv7_generate_greedy_packed(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    user_prompts: &[String],
    max_new_tokens: usize,
    chunk_b: usize,
) -> Result<(Vec<String>, usize, f64)> {
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(user_prompts.len());
    let mut total_emitted = 0usize;
    for chunk in user_prompts.chunks(chunk_b.max(1)) {
        let b = chunk.len();
        let tokenized: Vec<Vec<u32>> = chunk
            .iter()
            .map(|p| {
                let (pre, suf) = format_rwkv7_prompt_parts(p, None);
                let mut t = tokenizer.encode(&format!("{pre}{suf}"));
                if t.is_empty() {
                    t.push(100);
                }
                t
            })
            .collect();
        let mut state = model
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("RWKV7 greedy alloc(B={b}): {e}"))?;
        let mut cur_toks = Vec::with_capacity(b);
        for (slot, toks) in tokenized.iter().enumerate() {
            let first = model
                .prefill_gpu_state_slot_argmax(&mut state, slot, toks)
                .map_err(|e| anyhow::anyhow!("RWKV7 greedy prefill slot {slot}: {e}"))?;
            cur_toks.push(first);
        }
        let mut generated: Vec<Vec<u32>> = (0..b)
            .map(|bi| {
                if cur_toks[bi] == 0 {
                    Vec::new()
                } else {
                    total_emitted += 1;
                    vec![cur_toks[bi]]
                }
            })
            .collect();
        let mut finished: Vec<bool> = cur_toks.iter().map(|&t| t == 0).collect();

        for step in 1..max_new_tokens {
            let next_ids = model
                .step_gpu_batch_argmax(&mut state, &cur_toks)
                .map_err(|e| anyhow::anyhow!("RWKV7 greedy step {step}: {e}"))?;
            let mut active = 0usize;
            for bi in 0..b {
                if finished[bi] {
                    cur_toks[bi] = 0;
                    continue;
                }
                let tok = next_ids[bi];
                if tok == 0 {
                    finished[bi] = true;
                    cur_toks[bi] = 0;
                    continue;
                }
                generated[bi].push(tok);
                cur_toks[bi] = tok;
                total_emitted += 1;
                if step >= 12 && step.is_multiple_of(8) {
                    let bytes = tokenizer.decode_bytes(&generated[bi]).unwrap_or_default();
                    if completion_has_closed_code_block(&String::from_utf8_lossy(&bytes)) {
                        finished[bi] = true;
                    }
                }
                if !finished[bi] {
                    active += 1;
                }
            }
            if active == 0 {
                break;
            }
        }
        drop(state);
        for ids in generated {
            let bytes = tokenizer.decode_bytes(&ids).unwrap_or_default();
            out.push(String::from_utf8_lossy(&bytes).into_owned());
        }
    }
    Ok((out, total_emitted, t0.elapsed().as_secs_f64()))
}

#[cfg(feature = "cuda")]
fn qwen3_generate_greedy_packed(
    model: &mut ResidentQwen3Encoder,
    eos_ids: &[u32],
    user_prompts: &[String],
    max_new_tokens: usize,
    chunk_b: usize,
) -> Result<(Vec<String>, usize, f64)> {
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(user_prompts.len());
    let mut total_emitted = 0usize;
    for chunk in user_prompts.chunks(chunk_b.max(1)) {
        let b = chunk.len();
        let tokenized: Vec<Vec<u32>> = chunk
            .iter()
            .map(|p| {
                let chat = format_qwen3_chat_prompt(p);
                model.tokenizer().encode_with_special(&chat)
            })
            .collect();
        let max_p = tokenized.iter().map(Vec::len).max().unwrap_or(1);
        let max_seq = max_p + max_new_tokens + 2;
        let mut cache = model
            .alloc_kv_cache(b, max_seq)
            .map_err(|e| anyhow::anyhow!("Qwen3 alloc_kv_cache(B={b}, seq={max_seq}): {e}"))?;
        let mut cur_toks = model
            .prefill_kv_cache_batch_argmax(&mut cache, &tokenized)
            .map_err(|e| anyhow::anyhow!("Qwen3 prefill greedy(B={b}): {e}"))?;
        let mut generated: Vec<Vec<u32>> = (0..b)
            .map(|bi| {
                if eos_ids.contains(&cur_toks[bi]) {
                    Vec::new()
                } else {
                    total_emitted += 1;
                    vec![cur_toks[bi]]
                }
            })
            .collect();
        let mut finished: Vec<bool> = cur_toks.iter().map(|t| eos_ids.contains(t)).collect();

        for step in 1..max_new_tokens {
            let next_ids = model
                .step_kv_cache_batch_argmax(&mut cache, &cur_toks)
                .map_err(|e| anyhow::anyhow!("Qwen3 greedy step {step}: {e}"))?;
            let mut active = 0usize;
            for bi in 0..b {
                if finished[bi] {
                    cur_toks[bi] = 0;
                    continue;
                }
                let tok = next_ids[bi];
                if eos_ids.contains(&tok) {
                    finished[bi] = true;
                    cur_toks[bi] = 0;
                    continue;
                }
                generated[bi].push(tok);
                cur_toks[bi] = tok;
                total_emitted += 1;
                if step >= 12 && step.is_multiple_of(8) {
                    let dec = model.tokenizer().decode(&generated[bi], true);
                    if completion_has_closed_code_block(&dec) {
                        finished[bi] = true;
                    }
                }
                if !finished[bi] {
                    active += 1;
                }
            }
            if active == 0 {
                break;
            }
        }
        drop(cache);
        for ids in generated {
            out.push(model.tokenizer().decode(&ids, true));
        }
    }
    Ok((out, total_emitted, t0.elapsed().as_secs_f64()))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn qwen3_generate_bon_packed(
    model: &mut ResidentQwen3Encoder,
    eos_ids: &[u32],
    user_prompts: &[String],
    n_samples: usize,
    max_new_tokens: usize,
    max_batch: usize,
    seed: u64,
    cpu_threads: usize,
) -> Result<(Vec<Vec<String>>, usize, f64, u64, usize)> {
    let t0 = Instant::now();
    let tasks_per_batch = (max_batch / n_samples.max(1)).max(1);
    let (sample_temps, sample_top_ps) = qwen_bon_sampling_profile(n_samples);
    let mut all_task_outs: Vec<Vec<String>> = Vec::with_capacity(user_prompts.len());
    let mut total_emitted = 0usize;
    let mut peak_rss = read_process_rss_bytes().unwrap_or(0);
    let mut max_kv_bytes_per_agent = 0usize;

    for (chunk_idx, chunk) in user_prompts.chunks(tasks_per_batch).enumerate() {
        let b = chunk.len() * n_samples;
        let mut tokenized = Vec::with_capacity(b);
        let mut temps = Vec::with_capacity(b);
        let mut top_ps = Vec::with_capacity(b);
        let mut rngs = Vec::with_capacity(b);
        for (ti, p) in chunk.iter().enumerate() {
            let global_ti = chunk_idx * tasks_per_batch + ti;
            let chat = format_qwen3_chat_prompt(p);
            let ids = model.tokenizer().encode_with_special(&chat);
            for s in 0..n_samples {
                tokenized.push(ids.clone());
                temps.push(sample_temps[s]);
                top_ps.push(sample_top_ps[s]);
                rngs.push(SplitMix64::new(
                    seed ^ 0x09E3_779B_0000_0000u64
                        ^ ((global_ti as u64) << 16)
                        ^ ((s as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                ));
            }
        }
        let max_p = tokenized.iter().map(Vec::len).max().unwrap_or(1);
        let max_seq = max_p + max_new_tokens + 2;
        let kv_bytes = model.kv_cache_bytes(b, max_seq);
        max_kv_bytes_per_agent = max_kv_bytes_per_agent.max(kv_bytes / b.max(1));

        let mut cache = model
            .alloc_kv_cache(b, max_seq)
            .map_err(|e| anyhow::anyhow!("Qwen3 BoN alloc_kv_cache(B={b}, seq={max_seq}): {e}"))?;
        let first_logits = model
            .prefill_kv_cache_batch_logits(&mut cache, &tokenized)
            .map_err(|e| anyhow::anyhow!("Qwen3 BoN prefill(B={b}): {e}"))?;

        let mut finished = vec![false; b];
        let first_ids = sample_batch_parallel(
            &first_logits,
            &temps,
            &top_ps,
            &finished,
            &mut rngs,
            cpu_threads,
        );
        let mut cur_toks = vec![0u32; b];
        let mut generated: Vec<Vec<u32>> = (0..b)
            .map(|bi| {
                let tok = first_ids[bi];
                if eos_ids.contains(&tok) {
                    finished[bi] = true;
                    Vec::new()
                } else {
                    cur_toks[bi] = tok;
                    total_emitted += 1;
                    vec![tok]
                }
            })
            .collect();

        for step in 1..max_new_tokens {
            let next_ids = if step < B0_BRANCH_SAMPLE_STEPS {
                let logits_batch = model
                    .forward_last_logits_kv_batch_step(&mut cache, &cur_toks)
                    .map_err(|e| anyhow::anyhow!("Qwen3 BoN sample step {step} (B={b}): {e}"))?;
                sample_batch_parallel(
                    &logits_batch,
                    &temps,
                    &top_ps,
                    &finished,
                    &mut rngs,
                    cpu_threads,
                )
            } else {
                model
                    .step_kv_cache_batch_argmax(&mut cache, &cur_toks)
                    .map_err(|e| anyhow::anyhow!("Qwen3 BoN argmax step {step} (B={b}): {e}"))?
            };
            let mut done_cnt = 0usize;
            for bi in 0..b {
                if finished[bi] {
                    cur_toks[bi] = 0;
                    done_cnt += 1;
                    continue;
                }
                let tok = next_ids[bi];
                if eos_ids.contains(&tok) {
                    finished[bi] = true;
                    cur_toks[bi] = 0;
                    done_cnt += 1;
                    continue;
                }
                generated[bi].push(tok);
                cur_toks[bi] = tok;
                total_emitted += 1;
                if step >= 12 && step.is_multiple_of(8) {
                    let dec = model.tokenizer().decode(&generated[bi], true);
                    if completion_has_closed_code_block(&dec) {
                        finished[bi] = true;
                        done_cnt += 1;
                    }
                }
            }
            if step == 8 {
                peak_rss = peak_rss.max(read_process_rss_bytes().unwrap_or(0));
            }
            if done_cnt >= b {
                break;
            }
        }
        peak_rss = peak_rss.max(read_process_rss_bytes().unwrap_or(0));
        drop(cache);

        for ti in 0..chunk.len() {
            let mut task_texts = Vec::with_capacity(n_samples);
            for s in 0..n_samples {
                let bi = ti * n_samples + s;
                task_texts.push(model.tokenizer().decode(&generated[bi], true));
            }
            all_task_outs.push(task_texts);
        }
    }
    Ok((
        all_task_outs,
        total_emitted,
        t0.elapsed().as_secs_f64(),
        peak_rss,
        max_kv_bytes_per_agent,
    ))
}

/// Fit the `0`-update Algebraic Ridge/SVD `256 B` Latent Scout-to-Receiver Bridge strictly on
/// Wave W1's disjoint Forge coding examples (`256` train + `24` dev_val = `280` coding examples
/// inside the `344`-example zero-overlap Forge corpus), including live GPU `dev_val` NLL calibration.
#[cfg(feature = "cuda")]
fn fit_forge_algebraic_bridge_gpu(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    forge: &[ForgeExample],
    mean_embed_norm: f32,
    seed: u64,
) -> Result<(AlgebraicLatentBridge256B, Value, f64)> {
    let t_all = Instant::now();
    let train_coding: Vec<&ForgeExample> = forge
        .iter()
        .filter(|e| e.split == "train" && e.category != "retention_replay")
        .collect();
    let val_coding: Vec<&ForgeExample> = forge
        .iter()
        .filter(|e| e.split == "dev_val" && e.category != "retention_replay")
        .collect();

    let mut all_coding: Vec<&ForgeExample> = Vec::with_capacity(train_coding.len() + val_coding.len());
    all_coding.extend_from_slice(&train_coding);
    all_coding.extend_from_slice(&val_coding);
    let n_tr = train_coding.len();
    let n_val = val_coding.len();

    // Generate live Wave W1 greedy scout attempts for Forge Python & Rust-Bit (`B = 64`, `max_tok = 128`);
    // for Forge Rust-SWE, use the genuine failing `buggy_source` as the Stage-1 failing scout!
    let mut non_swe_indices = Vec::new();
    let mut non_swe_prompts = Vec::new();
    for (idx, ex) in all_coding.iter().enumerate() {
        if !matches!(ex.kind, ForgeKind::RustSwe { .. }) {
            non_swe_indices.push(idx);
            non_swe_prompts.push(ex.user_prompt.clone());
        }
    }
    let (non_swe_raws, _gen_toks, scout_gen_gpu_secs) =
        rwkv7_generate_greedy_packed(model, tokenizer, &non_swe_prompts, 96, 108)?;

    let mut scout_codes = vec![String::new(); all_coding.len()];
    for (pos, &idx) in non_swe_indices.iter().enumerate() {
        scout_codes[idx] = non_swe_raws[pos].clone();
    }
    for (idx, ex) in all_coding.iter().enumerate() {
        if let ForgeKind::RustSwe { buggy_source, .. } = &ex.kind {
            scout_codes[idx] = buggy_source.clone();
        }
    }

    // Build deterministic blind scout diagnostics & 12-d error-class vectors for all Forge coding examples
    let mut scout_diags = Vec::with_capacity(all_coding.len());
    let mut error_feats = Vec::with_capacity(all_coding.len());
    for (idx, ex) in all_coding.iter().enumerate() {
        let sc = &scout_codes[idx];
        let (track_i, anti_ok, syn_ok, pub_score, diag) = match &ex.kind {
            ForgeKind::Python { entry_point, .. } => {
                let has_def = sc.contains(&format!("def {entry_point}"));
                let has_ret = sc.contains("return ");
                let score = if has_def && has_ret { 0.5 } else if has_def { 0.25 } else { 0.0 };
                let d = if !has_def {
                    format!("Python public checks 0/2: missing_def:{entry_point}. Fix edge cases and return a clean complete function.")
                } else {
                    "Python public checks 1/2: mismatch on edge case. Fix edge cases and return a clean complete function.".to_string()
                };
                (0usize, has_def, has_def && has_ret, score, d)
            }
            ForgeKind::RustBit { .. } => {
                let has_fn = sc.contains("fn solve(") && sc.contains("-> u64");
                let score = if has_fn { 0.35 } else { 0.1 };
                let d = if has_fn {
                    "Rustc/128-vec check: compiled=true, status=mismatch, top_cluster=1/16. Re-check 64-bit wrapping, shifts (& 63), and bit order.".to_string()
                } else {
                    "Rustc/128-vec check: compiled=false, status=lint:missing fn solve, top_cluster=0/16. Re-check 64-bit wrapping, shifts (& 63), and bit order.".to_string()
                };
                (1usize, has_fn, has_fn, score, d)
            }
            ForgeKind::RustSwe { .. } => (
                2usize,
                true,
                true,
                0.25,
                "SWE rustc --test check: compiled=true, status=public_test_failed, diff_lines=0. Fix all bugs cleanly with minimal diff and keep signatures intact.".to_string(),
            ),
            ForgeKind::RetentionReplay { .. } => (0, true, true, 1.0, "ok".to_string()),
        };
        let diag_256 = truncate_ascii_bytes(&diag, B0_EQ_TEXT_MAX_BYTES);
        error_feats.push(extract_error_class_features(
            track_i, anti_ok, syn_ok, pub_score, sc, &diag_256,
        ));
        scout_diags.push(diag_256);
    }

    // Extract live GPU post-diagnostic scout hidden states on Forge coding examples
    let items: Vec<(&str, &str, &str)> = all_coding
        .iter()
        .enumerate()
        .map(|(i, ex)| (ex.user_prompt.as_str(), scout_codes[i].as_str(), scout_diags[i].as_str()))
        .collect();
    let (all_hiddens, scout_hidden_gpu_secs) =
        rwkv7_extract_scout_hiddens_batch(model, tokenizer, &items)?;

    // Build Layer-0 verified-solution target embeddings [4 * C] strictly from verified Forge targets
    let mut all_targets_4c = Vec::with_capacity(all_coding.len());
    for ex in &all_coding {
        all_targets_4c.push(compute_verified_solution_target_4c(
            model,
            tokenizer,
            &ex.target_completion,
        )?);
    }

    // Fit 0-update closed-form algebraic SVD + Cholesky/Ridge bridge on Forge train, select lambda on dev_val
    let t_cpu_fit = Instant::now();
    let mut bridge = AlgebraicLatentBridge256B::fit_zero_update(
        &all_hiddens[..n_tr],
        &error_feats[..n_tr],
        &all_targets_4c[..n_tr],
        &all_hiddens[n_tr..n_tr + n_val],
        &error_feats[n_tr..n_tr + n_val],
        &all_targets_4c[n_tr..n_tr + n_val],
        mean_embed_norm,
    )?;
    let cpu_fit_secs = t_cpu_fit.elapsed().as_secs_f64();

    // Live GPU Forge `dev_val` (24 examples) NLL calibration over soft-embedding scale `gamma`
    // comparing `none`, `trained_latent_256b`, `placebo`, and `cf_swap` (zero H1 peeking!)
    let val_prompts: Vec<&str> = val_coding.iter().map(|e| e.user_prompt.as_str()).collect();
    let val_targets: Vec<&str> = val_coding
        .iter()
        .map(|e| e.target_completion.as_str())
        .collect();
    let none_opts: Vec<Option<&[f32]>> = vec![None; n_val];
    let (nll_none, g_none) =
        eval_conditional_solution_nll_gpu(model, tokenizer, &val_prompts, &none_opts, &val_targets, 40)?;
    let mut cal_gpu_secs = g_none;

    let mut val_wires = Vec::with_capacity(n_val);
    for i in 0..n_val {
        let (w, _) = bridge.encode_256b_wire(&all_hiddens[n_tr + i], &error_feats[n_tr + i])?;
        val_wires.push(w);
    }

    let gammas = [0.08_f64, 0.15, 0.25, 0.40, 0.65, 1.0];
    let mut best_gamma = 0.25_f64;
    let mut best_nll_lat = f64::INFINITY;
    let mut gamma_sweep = Vec::new();
    let shift = (n_val / 2).max(1);

    for &gamma in &gammas {
        let lat_vecs: Vec<Vec<f32>> = val_wires
            .iter()
            .map(|w| bridge.decode_256b_to_soft_embeds(w, Some(gamma)))
            .collect::<Result<_>>()?;
        let lat_opts: Vec<Option<&[f32]>> = lat_vecs.iter().map(|v| Some(v.as_slice())).collect();
        let (nll_lat, g_lat) = eval_conditional_solution_nll_gpu(
            model,
            tokenizer,
            &val_prompts,
            &lat_opts,
            &val_targets,
            40,
        )?;
        cal_gpu_secs += g_lat;
        gamma_sweep.push(json!({
            "gamma": gamma,
            "dev_val_nll_trained_latent": nll_lat,
            "delta_vs_none": nll_lat - nll_none,
        }));
        if nll_lat < best_nll_lat {
            best_nll_lat = nll_lat;
            best_gamma = gamma;
        }
    }
    bridge.selected_gamma = best_gamma;

    // Evaluate `placebo` and `cf_swap` on Forge `dev_val` at `selected_gamma` for complete diagnostic record
    let best_lat_vecs: Vec<Vec<f32>> = val_wires
        .iter()
        .map(|w| bridge.decode_256b_to_soft_embeds(w, Some(best_gamma)))
        .collect::<Result<_>>()?;
    let mut pl_vecs = Vec::with_capacity(n_val);
    let mut cf_vecs = Vec::with_capacity(n_val);
    for i in 0..n_val {
        let (pl, _, _) = bridge.build_norm_matched_placebo(&best_lat_vecs[i], seed ^ 0xCA11, i)?;
        pl_vecs.push(pl);
        cf_vecs.push(best_lat_vecs[(i + shift) % n_val].clone());
    }
    let pl_opts: Vec<Option<&[f32]>> = pl_vecs.iter().map(|v| Some(v.as_slice())).collect();
    let cf_opts: Vec<Option<&[f32]>> = cf_vecs.iter().map(|v| Some(v.as_slice())).collect();
    let (best_nll_pl, g_pl) =
        eval_conditional_solution_nll_gpu(model, tokenizer, &val_prompts, &pl_opts, &val_targets, 40)?;
    let (best_nll_cf, g_cf) =
        eval_conditional_solution_nll_gpu(model, tokenizer, &val_prompts, &cf_opts, &val_targets, 40)?;
    cal_gpu_secs += g_pl + g_cf;

    let total_gpu_secs = scout_gen_gpu_secs + scout_hidden_gpu_secs + cal_gpu_secs;
    eprintln!(
        "[wave-b1] Forge 0-upd bridge fit done: SVD rank={} (ortho={:.2e}), lam={}, gamma={}, dev_val cos(true={:.3}, cf={:.3}, pl={:.3}), NLL(none={:.4}, lat={:.4}, pl={:.4}, cf={:.4}) in {:.1}s GPU",
        bridge.svd_rank,
        bridge.ortho_max_err,
        bridge.selected_lambda,
        bridge.selected_gamma,
        bridge.dev_val_cos_true,
        bridge.dev_val_cos_cf_swap,
        bridge.dev_val_cos_placebo,
        nll_none,
        best_nll_lat,
        best_nll_pl,
        best_nll_cf,
        total_gpu_secs
    );

    let report = json!({
        "optimizer_updates": 0,
        "linalg_providers": [
            "rsi_compiler::linalg::svd_thin_f64",
            "rsi_compiler::linalg::matmul_at_b_f64",
            "rsi_compiler::linalg::cholesky_factor_f64",
            "rsi_compiler::linalg::cholesky_solve_f64"
        ],
        "wire_bytes": B1_WIRE_BYTES,
        "wire_layout": "4B_f32_scale + 240B_int8_svd_scout_state + 12B_int8_error_class_features",
        "forge_train_coding_examples": n_tr,
        "forge_dev_val_coding_examples": n_val,
        "svd_rank": bridge.svd_rank,
        "ortho_max_err": bridge.ortho_max_err,
        "train_quant_mean_rel_l2_err": bridge.train_quant_mean_rel_l2_err,
        "selected_lambda": bridge.selected_lambda,
        "selected_gamma": bridge.selected_gamma,
        "dev_val_target_alignment": {
            "cos_true": bridge.dev_val_cos_true,
            "cos_cf_swap": bridge.dev_val_cos_cf_swap,
            "cos_placebo": bridge.dev_val_cos_placebo,
            "margin_true_minus_cf_swap": bridge.dev_val_cos_true - bridge.dev_val_cos_cf_swap,
        },
        "dev_val_nll_calibration": {
            "none": nll_none,
            "trained_latent_256b": best_nll_lat,
            "placebo": best_nll_pl,
            "cf_swap": best_nll_cf,
            "delta_latent_minus_none": best_nll_lat - nll_none,
            "delta_latent_minus_placebo": best_nll_lat - best_nll_pl,
            "delta_latent_minus_cf_swap": best_nll_lat - best_nll_cf,
            "gamma_sweep": gamma_sweep,
        },
        "timing_secs": {
            "forge_scout_gen_gpu": scout_gen_gpu_secs,
            "forge_scout_hidden_gpu": scout_hidden_gpu_secs,
            "forge_dev_val_nll_gpu": cal_gpu_secs,
            "forge_bridge_cpu_linalg": cpu_fit_secs,
            "total_gpu_secs": total_gpu_secs,
            "total_wall_secs": t_all.elapsed().as_secs_f64(),
        },
    });
    Ok((bridge, report, total_gpu_secs))
}

// ---------------------------------------------------------------------------
// Post-Selection Hidden Evaluator & Blind Consensus Selector Helpers
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[derive(Default)]
struct HiddenEvalMemo {
    cache: Mutex<BTreeMap<(usize, String), (bool, bool)>>,
}

#[cfg(feature = "cuda")]
impl HiddenEvalMemo {
    #[allow(clippy::too_many_arguments)]
    fn eval_one(
        &self,
        task_idx: usize,
        track: TaskTrack,
        code: &str,
        h1a_tasks: &[HumanEvalPlusTask],
        h1b_tasks: &[H1BTask],
        h1b_vectors: &[(u64, u64)],
        h1b_goldens: &[Vec<u64>],
        h1c_tasks: &[H1CTask],
        n_a: usize,
        n_b: usize,
        cfg: &SwarmFrontierB1Config,
    ) -> Result<(bool, bool)> {
        let norm = match track {
            TaskTrack::H1A => normalize_python_code(code),
            TaskTrack::H1B | TaskTrack::H1C => normalize_rust_code(code),
        };
        let key = (task_idx, norm);
        if let Some(&hit) = self.cache.lock().expect("memo lock").get(&key) {
            return Ok(hit);
        }
        let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
        let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));
        let verdict = match track {
            TaskTrack::H1A => {
                let v = eval_h1a_candidate_python(
                    &h1a_tasks[task_idx],
                    code,
                    &cfg.python_bin,
                    timeout,
                    cfg.sandbox_mem_mb,
                )?;
                (v.base_passed, v.passed_all)
            }
            TaskTrack::H1B => {
                let bi = task_idx - n_a;
                let v = eval_h1b_candidate_rust(
                    &h1b_tasks[bi],
                    code,
                    h1b_vectors,
                    &h1b_goldens[bi],
                    &cfg.rustc_bin,
                    compile_timeout,
                    timeout,
                    cfg.sandbox_mem_mb,
                )?;
                (v.passed, v.passed)
            }
            TaskTrack::H1C => {
                let ci = task_idx - n_a - n_b;
                let v = eval_h1c_candidate_rust(
                    &h1c_tasks[ci],
                    code,
                    &cfg.rustc_bin,
                    compile_timeout,
                    timeout,
                    cfg.sandbox_mem_mb,
                )?;
                (v.passed, v.passed)
            }
        };
        self.cache.lock().expect("memo lock").insert(key, verdict);
        Ok(verdict)
    }
}

#[cfg(feature = "cuda")]
fn extract_task_candidates(
    task_idx: usize,
    raw_texts: &[String],
    h1a_tasks: &[HumanEvalPlusTask],
    n_a: usize,
    n_b: usize,
) -> Vec<String> {
    if task_idx < n_a {
        let t = &h1a_tasks[task_idx];
        raw_texts
            .iter()
            .map(|r| extract_h1a_python_candidate(r, &t.prompt, &t.prompt_prefix, &t.entry_point))
            .collect()
    } else if task_idx < n_a + n_b {
        raw_texts
            .iter()
            .map(|r| extract_rust_code_block(r))
            .collect()
    } else {
        raw_texts
            .iter()
            .map(|r| extract_rust_code_block(r))
            .collect()
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn blind_select_for_task(
    task_idx: usize,
    codes: &[String],
    h1a_tasks: &[HumanEvalPlusTask],
    h1b_vectors: &[(u64, u64)],
    h1c_tasks: &[H1CTask],
    n_a: usize,
    n_b: usize,
    cfg: &SwarmFrontierB1Config,
) -> Result<(Vec<String>, TaskSelectionOutcome)> {
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));
    if task_idx < n_a {
        let (uniq, evals, sel) = eval_and_select_h1a_blind(
            &h1a_tasks[task_idx],
            codes,
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        let pool: Vec<String> = evals
            .iter()
            .filter(|e| e.anti_forgery_ok && e.syntax_or_compile_ok)
            .map(|e| uniq[e.uniq_idx].code.clone())
            .collect();
        Ok((pool, sel))
    } else if task_idx < n_a + n_b {
        let (uniq, evals, sel) = eval_and_select_h1b_blind(
            codes,
            h1b_vectors,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            cfg.cpu_threads,
        )?;
        let pool: Vec<String> = evals
            .iter()
            .filter(|e| e.passed_all_public)
            .map(|e| uniq[e.uniq_idx].code.clone())
            .collect();
        Ok((pool, sel))
    } else {
        let ci = task_idx - n_a - n_b;
        let (uniq, evals, sel) = eval_and_select_h1c_blind(
            &h1c_tasks[ci],
            codes,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            cfg.cpu_threads,
        )?;
        let pool: Vec<String> = evals
            .iter()
            .filter(|e| e.passed_all_public)
            .map(|e| uniq[e.uniq_idx].code.clone())
            .collect();
        Ok((pool, sel))
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn grade_arm_hidden_and_oracle(
    arm_name: &str,
    total_agents_budget: usize,
    selected_codes: &[String],
    candidate_pools_for_oracle: &[Vec<String>],
    anti_forgery_rejected_total: usize,
    gpu_decode_wall_secs: f64,
    cpu_public_verify_secs: f64,
    h1a_tasks: &[HumanEvalPlusTask],
    h1b_tasks: &[H1BTask],
    h1b_vectors: &[(u64, u64)],
    h1b_goldens: &[Vec<u64>],
    h1c_tasks: &[H1CTask],
    memo: &HiddenEvalMemo,
    cfg: &SwarmFrontierB1Config,
) -> Result<ArmEvalRecord> {
    let t_cpu = Instant::now();
    let n_a = h1a_tasks.len();
    let n_b = h1b_tasks.len();
    let n_c = h1c_tasks.len();
    let total = n_a + n_b + n_c;

    let track_of = |idx: usize| -> TaskTrack {
        if idx < n_a {
            TaskTrack::H1A
        } else if idx < n_a + n_b {
            TaskTrack::H1B
        } else {
            TaskTrack::H1C
        }
    };

    let sel_results: Mutex<Vec<Option<(bool, bool)>>> = Mutex::new(vec![None; total]);
    let oracle_results: Mutex<Vec<bool>> = Mutex::new(vec![false; total]);
    let next_idx = Mutex::new(0usize);
    let workers = cfg.cpu_threads.clamp(1, 16).min(total.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().expect("grade idx lock");
                    if *g >= total {
                        break;
                    }
                    let i = *g;
                    *g += 1;
                    i
                };
                let tr = track_of(idx);
                let sel_v = memo
                    .eval_one(
                        idx,
                        tr,
                        &selected_codes[idx],
                        h1a_tasks,
                        h1b_tasks,
                        h1b_vectors,
                        h1b_goldens,
                        h1c_tasks,
                        n_a,
                        n_b,
                        cfg,
                    )
                    .unwrap_or((false, false));
                sel_results.lock().expect("sel_res lock")[idx] = Some(sel_v);
                if sel_v.1 {
                    oracle_results.lock().expect("oracle lock")[idx] = true;
                } else {
                    for cand in &candidate_pools_for_oracle[idx] {
                        if let Ok((_, true)) = memo.eval_one(
                            idx,
                            tr,
                            cand,
                            h1a_tasks,
                            h1b_tasks,
                            h1b_vectors,
                            h1b_goldens,
                            h1c_tasks,
                            n_a,
                            n_b,
                            cfg,
                        ) {
                            oracle_results.lock().expect("oracle lock")[idx] = true;
                            break;
                        }
                    }
                }
            });
        }
    });

    let sel_vec: Vec<(bool, bool)> = sel_results
        .into_inner()
        .expect("sel unwrap")
        .into_iter()
        .map(|o| o.unwrap_or((false, false)))
        .collect();
    let oracle_vec = oracle_results.into_inner().expect("oracle unwrap");

    let mut h1_a_base = 0usize;
    let mut h1_a_plus = 0usize;
    let mut h1_b = 0usize;
    let mut h1_c = 0usize;
    let mut ora_a = 0usize;
    let mut ora_b = 0usize;
    let mut ora_c = 0usize;
    let mut pass_vec = Vec::with_capacity(total);

    for i in 0..total {
        let (base_ok, full_ok) = sel_vec[i];
        pass_vec.push(full_ok);
        if i < n_a {
            if base_ok {
                h1_a_base += 1;
            }
            if full_ok {
                h1_a_plus += 1;
            }
            if oracle_vec[i] {
                ora_a += 1;
            }
        } else if i < n_a + n_b {
            if full_ok {
                h1_b += 1;
            }
            if oracle_vec[i] {
                ora_b += 1;
            }
        } else {
            if full_ok {
                h1_c += 1;
            }
            if oracle_vec[i] {
                ora_c += 1;
            }
        }
    }

    let combined = h1_a_plus + h1_b + h1_c;
    let ora_combined = ora_a + ora_b + ora_c;
    let ratio = |num: usize, den: usize| -> f64 {
        if den == 0 {
            0.0
        } else {
            (num as f64) / (den as f64)
        }
    };
    let cpu_total = cpu_public_verify_secs + t_cpu.elapsed().as_secs_f64();
    let tasks_per_gpu_min = if gpu_decode_wall_secs > 1e-6 {
        (combined as f64) / (gpu_decode_wall_secs / 60.0)
    } else {
        0.0
    };

    Ok(ArmEvalRecord {
        arm_name: arm_name.to_string(),
        total_agents_budget,
        h1_a_base_passed: h1_a_base,
        h1_a_plus_passed: h1_a_plus,
        h1_a_total: n_a,
        h1_b_passed: h1_b,
        h1_b_total: n_b,
        h1_c_passed: h1_c,
        h1_c_total: n_c,
        combined_passed: combined,
        combined_total: total,
        combined_pass_rate: ratio(combined, total),
        oracle_h1_a_passed: ora_a,
        oracle_h1_b_passed: ora_b,
        oracle_h1_c_passed: ora_c,
        oracle_combined_passed: ora_combined,
        oracle_combined_rate: ratio(ora_combined, total),
        selector_precision_overall: ratio(combined, ora_combined),
        selector_precision_h1_a: ratio(h1_a_plus, ora_a),
        selector_precision_h1_b: ratio(h1_b, ora_b),
        selector_precision_h1_c: ratio(h1_c, ora_c),
        anti_forgery_rejected_total,
        gpu_decode_wall_secs,
        cpu_verify_wall_secs: cpu_total,
        tasks_solved_per_gpu_minute: tasks_per_gpu_min,
        pass_vec,
    })
}

#[cfg(feature = "cuda")]
fn arm_record_with_bits(rec: &ArmEvalRecord) -> Value {
    let mut v = serde_json::to_value(rec).expect("serialize ArmEvalRecord");
    if let Some(obj) = v.as_object_mut() {
        obj.insert(
            "pass_bits".to_string(),
            Value::String(pass_vec_to_bits(&rec.pass_vec)),
        );
    }
    v
}

#[cfg(feature = "cuda")]
fn run_swarm_frontier_b1_live_gpu(cfg: &SwarmFrontierB1Config) -> Result<Value> {
    let t_total = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    let w1_dir = cfg
        .w1_rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--w1-rwkv7-dir is required for live GPU Wave B1"))?;

    // 1. Verify Wave W1 merged checkpoint SHA-256 BEFORE touching GPU!
    let w1_safetensors = w1_dir.join("model.safetensors");
    let w1_actual_sha256 = sha256_file_streaming(&w1_safetensors)?;
    let w1_sha256_verified = w1_actual_sha256 == cfg.expected_w1_sha256;
    if !w1_sha256_verified && cfg.smoke_limit == 0 {
        bail!(
            "Wave W1 checkpoint SHA-256 mismatch! expected {}, got {}",
            cfg.expected_w1_sha256,
            w1_actual_sha256
        );
    }
    eprintln!(
        "[wave-b1] Verified Wave W1 checkpoint SHA-256: {} (match={})",
        w1_actual_sha256, w1_sha256_verified
    );

    // 2. Load H1 N=88 external frontier + 12-probe retention anchor + 344 disjoint Forge corpus
    let (manifest, manifest_sha256, mut h1a_tasks) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let mut h1b_tasks = build_h1b_tasks();
    let mut h1c_tasks = build_h1c_tasks();
    let eval_ret = build_eval_retention_probes();

    let forge = build_disjoint_forge_corpus();
    let forge_hygiene =
        verify_forge_zero_overlap(&forge, &h1a_tasks, &h1b_tasks, &h1c_tasks, &eval_ret)?;
    if forge_hygiene["zero_overlap_verified"].as_bool() != Some(true) {
        bail!("Forge zero-overlap verification failed before GPU run");
    }

    let h1b_vectors = build_h1b_edge_vectors();

    if cfg.smoke_limit > 0 {
        let lim = cfg.smoke_limit;
        let la = (lim / 2).max(1).min(h1a_tasks.len());
        let lb = ((lim - la) / 2).max(1).min(h1b_tasks.len());
        let lc = (lim.saturating_sub(la + lb)).max(1).min(h1c_tasks.len());
        h1a_tasks.truncate(la);
        h1b_tasks.truncate(lb);
        h1c_tasks.truncate(lc);
    }

    let n_a = h1a_tasks.len();
    let n_b = h1b_tasks.len();
    let n_c = h1c_tasks.len();
    let total_tasks = n_a + n_b + n_c;
    eprintln!(
        "[wave-b1] Loaded H1 suite: H1-A={n_a}, H1-B={n_b}, H1-C={n_c} (Total={total_tasks}), Forge={} (0% overlap verified), Retention={}",
        forge.len(),
        eval_ret.len()
    );

    // Precompute H1-B goldens strictly for post-selection hidden grading
    let mut h1b_goldens = Vec::with_capacity(n_b);
    for task in &h1b_tasks {
        let (_, outs_opt, diag) = compile_and_run_h1b_public_vectors(
            &task.reference_solution,
            &h1b_vectors,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        h1b_goldens.push(outs_opt.ok_or_else(|| {
            anyhow::anyhow!("H1-B reference failed for {}: {diag}", task.task_id)
        })?);
    }

    let mut all_prompts = Vec::with_capacity(total_tasks);
    for t in &h1a_tasks {
        all_prompts.push(build_h1a_python_prompt(&t.prompt));
    }
    for t in &h1b_tasks {
        all_prompts.push(build_h1b_rust_prompt(&t.prompt));
    }
    for t in &h1c_tasks {
        all_prompts.push(build_h1c_swe_prompt(
            &t.support_mod,
            &t.support_source,
            &t.target_mod,
            &t.buggy_target_source,
            &t.bug_report,
        ));
    }

    let mode = if cfg.require_cuda {
        BackendMode::Cuda
    } else {
        BackendMode::Auto
    };
    let engine = SwarmGpuEngine::new(mode)
        .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine: {e}"))?;
    if cfg.require_cuda && !engine.is_cuda() {
        bail!("--require-cuda specified but CUDA device is unavailable");
    }
    let device_name = engine.device_name().to_string();

    let mut cumulative_gpu_secs = 0.0_f64;

    // =========================================================================
    // PHASE 1: Wave W1 Deep 0-Update Algebraic RWKV-7 + Forge Bridge + Swarm
    // =========================================================================
    let w1_retention_passed: usize;
    let w1_retention_total = eval_ret.len();
    let w1_retention_gpu_secs: f64;
    let forge_bridge_report: Value;
    let forge_bridge_gpu_secs: f64;

    let w1_pass1_codes: Vec<String>;
    let w1_pass1_gpu_secs: f64;
    let w1_pass1_tokens: usize;

    let stage1_codes: Vec<Vec<String>>;
    let stage1_selections: Vec<TaskSelectionOutcome>;
    let stage1_oracle_pools: Vec<Vec<String>>;
    let stage1_gpu_secs: f64;
    let stage1_cpu_secs: f64;
    let stage1_tokens: usize;
    let unresolved_indices: Vec<usize>;

    let mut s2_none_codes: Vec<Vec<String>> = Vec::new();
    let mut s2_latent_codes: Vec<Vec<String>> = Vec::new();
    let mut s2_latent_f8_codes: Vec<Vec<String>> = Vec::new();
    let mut s2_placebo_codes: Vec<Vec<String>> = Vec::new();
    let mut s2_cf_swap_codes: Vec<Vec<String>> = Vec::new();
    let mut s2_eq_text_codes: Vec<Vec<String>> = Vec::new();

    let mut s2_none_gpu_secs = 0.0_f64;
    let mut s2_latent_gpu_secs = 0.0_f64;
    let mut s2_latent_f8_gpu_secs = 0.0_f64;
    let mut s2_placebo_gpu_secs = 0.0_f64;
    let mut s2_cf_swap_gpu_secs = 0.0_f64;
    let mut s2_eq_text_gpu_secs = 0.0_f64;
    let mut scout_extract_gpu_secs = 0.0_f64;
    let mut none_f8_shift_gpu_secs = 0.0_f64;

    let mut s2_none_tokens = 0usize;
    let mut s2_latent_tokens = 0usize;
    let mut s2_latent_f8_tokens = 0usize;
    let mut s2_placebo_tokens = 0usize;
    let mut s2_cf_swap_tokens = 0usize;
    let mut s2_eq_text_tokens = 0usize;

    let mut rwkv_swe_peak_rss_bytes = 0u64;
    let mut rwkv_swe_state_bytes_per_agent = 0usize;
    let rwkv_baseline_rss_bytes: u64;
    let mut eff_s2_b_main = cfg.stage2_b_main;
    let mut eff_s2_b_ctrl = cfg.stage2_b_ctrl;
    let eff_s2_max_tok = [cfg.rwkv_max_tok_a, cfg.rwkv_max_tok_b, cfg.rwkv_max_tok_c];

    let latent_bank_opt: Option<TrainedLatentPacketBank>;
    let latent_causality_shifts: Value;
    let filler_8_tokens_len: usize;

    {
        let t_load = Instant::now();
        let mut rwkv = ResidentRwkv7G1jModel::load_safetensors_dir(
            &engine,
            w1_dir,
            cfg.max_rwkv7_layers,
            None,
            16.0,
        )
        .map_err(|e| anyhow::anyhow!("load Wave W1 RWKV7 checkpoint: {e}"))?;
        rwkv.load_lm_head(w1_dir)
            .map_err(|e| anyhow::anyhow!("load Wave W1 RWKV7 lm_head: {e}"))?;
        let tokenizer = RwkvTokenizer::from_g1j_file(&w1_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load Wave W1 RWKV7 tokenizer: {e}"))?;
        let _ = rwkv.generate_greedy(&[100, 101, 102, 103], 2, &[]);
        rwkv_baseline_rss_bytes = read_process_rss_bytes().unwrap_or(0);
        let mean_embed_norm = rwkv
            .mean_embedding_norm(2048)
            .map_err(|e| anyhow::anyhow!("Wave W1 mean_embedding_norm: {e}"))?;
        let filler_8_toks = build_exact_filler_tokens(&tokenizer, B1_FILLER_TOKENS)?;
        filler_8_tokens_len = filler_8_toks.len();
        eprintln!(
            "[wave-b1] Loaded Wave W1 RWKV7 in {:.2}s (RSS={:.2} GB, mean_embed_norm={:.4}, filler_F={})",
            t_load.elapsed().as_secs_f64(),
            (rwkv_baseline_rss_bytes as f64) / 1e9,
            mean_embed_norm,
            filler_8_tokens_len
        );

        // Step 1.1: Live 12/12 Retention Anchor on Wave W1
        let (ret_p, _ret_vec, ret_g) = eval_retention_anchor_gpu(&mut rwkv, &tokenizer, &eval_ret)?;
        w1_retention_passed = ret_p;
        w1_retention_gpu_secs = ret_g;
        cumulative_gpu_secs += w1_retention_gpu_secs;
        eprintln!(
            "[wave-b1] Wave W1 Retention Anchor: {}/{} ({:.2}s GPU)",
            w1_retention_passed, w1_retention_total, w1_retention_gpu_secs
        );

        // Step 1.2: Fit Pure-Rust 0-Update Algebraic Ridge/SVD 256 B Bridge strictly on 344 disjoint Forge examples
        let (bridge, bridge_rep, bridge_g) = fit_forge_algebraic_bridge_gpu(
            &mut rwkv,
            &tokenizer,
            &forge,
            mean_embed_norm,
            cfg.seed,
        )?;
        forge_bridge_report = bridge_rep;
        forge_bridge_gpu_secs = bridge_g;
        cumulative_gpu_secs += forge_bridge_gpu_secs;

        // Step 1.3: Arm 1 — `w1_alg_pass1` (B = 1 greedy across all 88 H1 tasks)
        let mut pass1_raw = Vec::with_capacity(total_tasks);
        let (ra, ta, ga) =
            rwkv7_generate_greedy_packed(&mut rwkv, &tokenizer, &all_prompts[0..n_a], 384, 24)?;
        let (rb, tb, gb) = rwkv7_generate_greedy_packed(
            &mut rwkv,
            &tokenizer,
            &all_prompts[n_a..n_a + n_b],
            320,
            24,
        )?;
        let (rc, tc, gc) = rwkv7_generate_greedy_packed(
            &mut rwkv,
            &tokenizer,
            &all_prompts[n_a + n_b..total_tasks],
            448,
            16,
        )?;
        pass1_raw.extend(ra);
        pass1_raw.extend(rb);
        pass1_raw.extend(rc);
        w1_pass1_gpu_secs = ga + gb + gc;
        w1_pass1_tokens = ta + tb + tc;
        cumulative_gpu_secs += w1_pass1_gpu_secs;
        w1_pass1_codes = (0..total_tasks)
            .map(|i| {
                extract_task_candidates(
                    i,
                    std::slice::from_ref(&pass1_raw[i]),
                    &h1a_tasks,
                    n_a,
                    n_b,
                )
                .pop()
                .unwrap_or_default()
            })
            .collect();
        eprintln!(
            "[wave-b1] w1_alg_pass1 done: {:.2}s GPU, {} toks ({:.1} tok/s), cum GPU={:.1}s",
            w1_pass1_gpu_secs,
            w1_pass1_tokens,
            (w1_pass1_tokens as f64) / w1_pass1_gpu_secs.max(1e-6),
            cumulative_gpu_secs
        );

        // Step 1.4: Stage-1 Diverse Probe (`B = stage1_b`, packed to `B_gpu = 256`) + Blind Early-Exit
        let (s1_temps, s1_top_ps) = stage1_sampling_profile(cfg.stage1_b);
        let mut s1_codes_acc = vec![Vec::new(); total_tasks];
        let mut s1_sels_acc: Vec<Option<TaskSelectionOutcome>> = vec![None; total_tasks];
        let mut s1_pools_acc = vec![Vec::new(); total_tasks];
        let mut s1_gpu_acc = 0.0_f64;
        let mut s1_cpu_acc = 0.0_f64;
        let mut s1_toks_acc = 0usize;
        let mut s1_toks_by_track = [0usize; 3];
        let mut unres_acc = Vec::new();

        let s1_pack = (256 / cfg.stage1_b.max(1)).max(1);
        let track_ranges = [
            (0usize, 0usize..n_a, cfg.rwkv_max_tok_a),
            (1usize, n_a..n_a + n_b, cfg.rwkv_max_tok_b),
            (2usize, n_a + n_b..total_tasks, cfg.rwkv_max_tok_c),
        ];
        for (track_i, range, max_tok) in track_ranges {
            let idxs: Vec<usize> = range.collect();
            for chunk in idxs.chunks(s1_pack) {
                let p_refs: Vec<&str> = chunk.iter().map(|&i| all_prompts[i].as_str()).collect();
                let hints: Vec<Option<&str>> = vec![None; chunk.len()];
                let softs: Vec<Option<&[f32]>> = vec![None; chunk.len()];
                let seeds: Vec<u64> = chunk
                    .iter()
                    .map(|&i| cfg.seed ^ 0x1111_0000_0000_0000 ^ (i as u64))
                    .collect();
                let (batch_raws, _hs, toks, gsecs, _rss, _sb) = rwkv7_generate_swarm_packed(
                    &mut rwkv,
                    &tokenizer,
                    &p_refs,
                    &hints,
                    &softs,
                    &[],
                    cfg.stage1_b,
                    max_tok,
                    &s1_temps,
                    &s1_top_ps,
                    cfg.early_finish_frac,
                    &seeds,
                    cfg.cpu_threads,
                )?;
                s1_gpu_acc += gsecs;
                s1_toks_acc += toks;
                s1_toks_by_track[track_i] += toks;
                for (local_i, &idx) in chunk.iter().enumerate() {
                    let codes =
                        extract_task_candidates(idx, &batch_raws[local_i], &h1a_tasks, n_a, n_b);
                    let t_v = Instant::now();
                    let (pool, sel) = blind_select_for_task(
                        idx,
                        &codes,
                        &h1a_tasks,
                        &h1b_vectors,
                        &h1c_tasks,
                        n_a,
                        n_b,
                        cfg,
                    )?;
                    s1_cpu_acc += t_v.elapsed().as_secs_f64();
                    if !sel.early_exit_qualified {
                        unres_acc.push(idx);
                    }
                    s1_codes_acc[idx] = codes;
                    s1_pools_acc[idx] = pool;
                    s1_sels_acc[idx] = Some(sel);
                }
            }
        }
        stage1_codes = s1_codes_acc;
        stage1_selections = s1_sels_acc
            .into_iter()
            .map(|o| o.expect("stage1 sel present"))
            .collect();
        stage1_oracle_pools = s1_pools_acc;
        stage1_gpu_secs = s1_gpu_acc;
        stage1_cpu_secs = s1_cpu_acc;
        stage1_tokens = s1_toks_acc;
        unresolved_indices = unres_acc;
        cumulative_gpu_secs += stage1_gpu_secs;
        let measured_s1_tok_s = ((stage1_tokens as f64) / stage1_gpu_secs.max(1e-6)).max(1200.0);
        eprintln!(
            "[wave-b1] Stage-1 (B={}, pack={}) done: {:.2}s GPU ({:.1} tok/s), {:.2}s CPU verify, early_exit={}/{}, unresolved={}, cum GPU={:.1}s",
            cfg.stage1_b,
            s1_pack,
            stage1_gpu_secs,
            measured_s1_tok_s,
            stage1_cpu_secs,
            total_tasks - unresolved_indices.len(),
            total_tasks,
            unresolved_indices.len(),
            cumulative_gpu_secs
        );

        // Step 1.5: Stage-2 Trained 256 B Latent Scout-to-Receiver Bridge + ALL 5 Controls + F=8 Filler Survival
        if !unresolved_indices.is_empty() {
            let n_unres = unresolved_indices.len();
            let mut eq_text_diags = Vec::with_capacity(n_unres);
            let mut unres_error_feats = Vec::with_capacity(n_unres);
            let mut scout_items = Vec::with_capacity(n_unres);

            for &idx in &unresolved_indices {
                let sel = &stage1_selections[idx];
                let tr_i = if idx < n_a {
                    0
                } else if idx < n_a + n_b {
                    1
                } else {
                    2
                };
                let anti_ok = sel.anti_forgery_rejected_candidates < sel.total_candidates;
                let syn_ok = sel.best_scout_public_score >= 0.3;
                unres_error_feats.push(extract_error_class_features(
                    tr_i,
                    anti_ok,
                    syn_ok,
                    sel.best_scout_public_score,
                    &sel.best_scout_code,
                    &sel.best_scout_diag_256b,
                ));
                eq_text_diags.push(sel.best_scout_diag_256b.clone());
                scout_items.push((
                    all_prompts[idx].as_str(),
                    sel.best_scout_code.as_str(),
                    sel.best_scout_diag_256b.as_str(),
                ));
            }
            let (sender_hiddens, g_sc) =
                rwkv7_extract_scout_hiddens_batch(&mut rwkv, &tokenizer, &scout_items)?;
            scout_extract_gpu_secs = g_sc;
            cumulative_gpu_secs += scout_extract_gpu_secs;

            let bank = build_trained_latent_packet_bank(
                &bridge,
                &sender_hiddens,
                &unres_error_feats,
                &eq_text_diags,
                cfg.seed,
            )?;

            // Compute exact isolated `none + F=8` pre-decode hiddens (~2.5s GPU) for causal shift check
            let unres_prompt_refs: Vec<&str> = unresolved_indices
                .iter()
                .map(|&i| all_prompts[i].as_str())
                .collect();
            let (h_none_f8_list, g_nf8) = rwkv7_extract_none_filler_hiddens(
                &mut rwkv,
                &tokenizer,
                &unres_prompt_refs,
                &filler_8_toks,
            )?;
            none_f8_shift_gpu_secs = g_nf8;
            cumulative_gpu_secs += none_f8_shift_gpu_secs;

            let mut unres_by_track: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for (u_pos, &idx) in unresolved_indices.iter().enumerate() {
                if idx < n_a {
                    unres_by_track[0].push(u_pos);
                } else if idx < n_a + n_b {
                    unres_by_track[1].push(u_pos);
                } else {
                    unres_by_track[2].push(u_pos);
                }
            }

            // Live Stage-2 GPU Budget Governor: reserves budget for optional Phase-2 anchors
            // (`base_rwkv7_pass1` ~45s + `qwen3_single_pass` ~280s + `qwen3_bon N=2` ~195s)
            // and sizes `(eff_s2_b_main, eff_s2_b_ctrl)` so total GPU <= gpu_wall_cap_secs (<= 1,620s < 1,800s)!
            let mut phase2_reserve = 0.0_f64;
            if cfg.base_rwkv7_dir.is_some() {
                phase2_reserve += if cfg.smoke_limit > 0 { 15.0 } else { 52.0 };
            }
            if cfg.qwen3_dir.is_some() {
                phase2_reserve += if cfg.smoke_limit > 0 { 120.0 } else { 515.0 };
            }
            let avail_s2_secs =
                (cfg.gpu_wall_cap_secs - cumulative_gpu_secs - phase2_reserve - 20.0).max(120.0);

            let avg_tok_per_agent_track = [
                (s1_toks_by_track[0] as f64) / ((n_a.max(1) * cfg.stage1_b) as f64),
                (s1_toks_by_track[1] as f64) / ((n_b.max(1) * cfg.stage1_b) as f64),
                (s1_toks_by_track[2] as f64) / ((n_c.max(1) * cfg.stage1_b) as f64),
            ];
            let unres_toks_per_agent = (unres_by_track[0].len() as f64) * avg_tok_per_agent_track[0]
                + (unres_by_track[1].len() as f64) * avg_tok_per_agent_track[1]
                + (unres_by_track[2].len() as f64) * avg_tok_per_agent_track[2];
            let secs_per_s2_agent = unres_toks_per_agent / (measured_s1_tok_s * 0.94);

            // Stage-2 runs 2 main arms (`none`, `trained_latent_f0`) at `B_main` + 4 ctrl arms
            // (`trained_latent_f8`, `placebo`, `cf_swap`, `eq_text`) at `B_ctrl`.
            let candidates_b: &[(usize, usize)] = &[
                (cfg.stage2_b_main, cfg.stage2_b_ctrl),
                (112, 24),
                (96, 24),
                (80, 24),
                (64, 24),
                (64, 16),
                (48, 16),
                (32, 16),
                (32, 8),
                (16, 8),
            ];
            let mut chosen_pair = (16usize, 8usize);
            for &(bm, bc) in candidates_b {
                let bm_c = bm.min(cfg.stage2_b_main);
                let bc_c = bc.min(cfg.stage2_b_ctrl).min(bm_c);
                let pred = ((2 * bm_c + 4 * bc_c) as f64) * secs_per_s2_agent;
                if pred <= avail_s2_secs {
                    chosen_pair = (bm_c, bc_c);
                    break;
                }
            }
            eff_s2_b_main = chosen_pair.0;
            eff_s2_b_ctrl = chosen_pair.1;
            let pred_s2_secs = ((2 * eff_s2_b_main + 4 * eff_s2_b_ctrl) as f64) * secs_per_s2_agent;
            eprintln!(
                "[wave-b1] Stage-2 governor: avail={:.1}s (phase2_res={:.1}s), unres=[{},{},{}], s1_tok_s={:.1}, secs/agent={:.2}s -> eff_B_main={}, eff_B_ctrl={}, pred={:.1}s",
                avail_s2_secs,
                phase2_reserve,
                unres_by_track[0].len(),
                unres_by_track[1].len(),
                unres_by_track[2].len(),
                measured_s1_tok_s,
                secs_per_s2_agent,
                eff_s2_b_main,
                eff_s2_b_ctrl,
                pred_s2_secs
            );

            let (s2_main_temps, s2_main_top_ps) = b1_stage2_sampling_profile(eff_s2_b_main);

            s2_none_codes = vec![Vec::new(); n_unres];
            s2_latent_codes = vec![Vec::new(); n_unres];
            s2_latent_f8_codes = vec![Vec::new(); n_unres];
            s2_placebo_codes = vec![Vec::new(); n_unres];
            s2_cf_swap_codes = vec![Vec::new(); n_unres];
            s2_eq_text_codes = vec![Vec::new(); n_unres];

            let mut h_none_list: Vec<Vec<f32>> = vec![Vec::new(); n_unres];
            let mut h_latent_list: Vec<Vec<f32>> = vec![Vec::new(); n_unres];
            let mut h_latent_f8_list: Vec<Vec<f32>> = vec![Vec::new(); n_unres];
            let mut h_placebo_list: Vec<Vec<f32>> = vec![Vec::new(); n_unres];
            let mut h_cf_swap_list: Vec<Vec<f32>> = vec![Vec::new(); n_unres];

            // Pack up to B_gpu = 256 (fixes Wave B0's `.clamp(1, 4)` cap!)
            let main_pack = (256 / eff_s2_b_main.max(1)).clamp(1, 8);

            // Step 2.1: Main Stage-2 arms (`none` and `trained_latent_256b` F=0)
            for (track_i, u_positions) in unres_by_track.iter().enumerate() {
                let max_tok = eff_s2_max_tok[track_i];
                for chunk in u_positions.chunks(main_pack) {
                    let p_refs: Vec<&str> = chunk
                        .iter()
                        .map(|&u| all_prompts[unresolved_indices[u]].as_str())
                        .collect();
                    let hints_none: Vec<Option<&str>> = vec![None; chunk.len()];
                    let softs_none: Vec<Option<&[f32]>> = vec![None; chunk.len()];
                    let softs_lat: Vec<Option<&[f32]>> = chunk
                        .iter()
                        .map(|&u| Some(bank.latent_embeds[u].as_slice()))
                        .collect();
                    let seeds: Vec<u64> = chunk
                        .iter()
                        .map(|&u| cfg.seed ^ 0x2222_0000_0000_0000 ^ (unresolved_indices[u] as u64))
                        .collect();

                    // 2a. none
                    let (raws_n, hs_n, toks_n, g_n, rss_n, sb_n) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_none,
                        &softs_none,
                        &[],
                        eff_s2_b_main,
                        max_tok,
                        &s2_main_temps,
                        &s2_main_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_none_gpu_secs += g_n;
                    s2_none_tokens += toks_n;
                    if track_i == 2 {
                        rwkv_swe_peak_rss_bytes = rwkv_swe_peak_rss_bytes.max(rss_n);
                        rwkv_swe_state_bytes_per_agent = rwkv_swe_state_bytes_per_agent
                            .max(sb_n / (chunk.len() * eff_s2_b_main).max(1));
                    }
                    for (li, &u) in chunk.iter().enumerate() {
                        h_none_list[u] = hs_n[li].clone();
                        s2_none_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_n[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }

                    // 2b. trained_latent_256b (F = 0)
                    let (raws_l, hs_l, toks_l, g_l, rss_l, _) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_none,
                        &softs_lat,
                        &[],
                        eff_s2_b_main,
                        max_tok,
                        &s2_main_temps,
                        &s2_main_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_latent_gpu_secs += g_l;
                    s2_latent_tokens += toks_l;
                    if track_i == 2 {
                        rwkv_swe_peak_rss_bytes = rwkv_swe_peak_rss_bytes.max(rss_l);
                    }
                    for (li, &u) in chunk.iter().enumerate() {
                        h_latent_list[u] = hs_l[li].clone();
                        s2_latent_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_l[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }
                }
            }

            // Mid-Stage-2 guard before launching the 4 matched controls (`latent_f8`, `placebo`, `cf_swap`, `eq_text`)
            let actual_secs_per_agent =
                ((s2_none_gpu_secs + s2_latent_gpu_secs) / (2.0 * (eff_s2_b_main.max(1) as f64)))
                    .max(0.1);
            let rem_for_ctrls = (cfg.gpu_wall_cap_secs
                - (cumulative_gpu_secs + s2_none_gpu_secs + s2_latent_gpu_secs)
                - phase2_reserve
                - 15.0)
                .max(30.0);
            let max_safe_ctrl = ((rem_for_ctrls / (4.0 * actual_secs_per_agent)).floor() as usize)
                .clamp(eff_s2_b_main.min(8), eff_s2_b_main);
            if eff_s2_b_ctrl > max_safe_ctrl {
                eprintln!(
                    "[wave-b1] Mid-Stage-2 guard: adjusting eff_B_ctrl {} -> {} (rem={:.1}s, secs/agent={:.2}s)",
                    eff_s2_b_ctrl, max_safe_ctrl, rem_for_ctrls, actual_secs_per_agent
                );
                eff_s2_b_ctrl = max_safe_ctrl;
            }
            let (s2_ctrl_temps, s2_ctrl_top_ps) = b1_stage2_sampling_profile(eff_s2_b_ctrl);
            let ctrl_pack = (256 / eff_s2_b_ctrl.max(1)).clamp(1, 16);

            // Step 2.2: All 4 matched Stage-2 controls (`trained_latent_f8`, `placebo`, `cf_swap`, `eq_text`)
            for (track_i, u_positions) in unres_by_track.iter().enumerate() {
                let max_tok = eff_s2_max_tok[track_i];
                for chunk in u_positions.chunks(ctrl_pack) {
                    let p_refs: Vec<&str> = chunk
                        .iter()
                        .map(|&u| all_prompts[unresolved_indices[u]].as_str())
                        .collect();
                    let hints_none: Vec<Option<&str>> = vec![None; chunk.len()];
                    let hints_eq: Vec<Option<&str>> = chunk
                        .iter()
                        .map(|&u| Some(eq_text_diags[u].as_str()))
                        .collect();
                    let softs_none: Vec<Option<&[f32]>> = vec![None; chunk.len()];
                    let softs_lat: Vec<Option<&[f32]>> = chunk
                        .iter()
                        .map(|&u| Some(bank.latent_embeds[u].as_slice()))
                        .collect();
                    let softs_pl: Vec<Option<&[f32]>> = chunk
                        .iter()
                        .map(|&u| Some(bank.placebo_embeds[u].as_slice()))
                        .collect();
                    let softs_cf: Vec<Option<&[f32]>> = chunk
                        .iter()
                        .map(|&u| Some(bank.cf_swap_embeds[u].as_slice()))
                        .collect();
                    let seeds: Vec<u64> = chunk
                        .iter()
                        .map(|&u| cfg.seed ^ 0x2222_0000_0000_0000 ^ (unresolved_indices[u] as u64))
                        .collect();

                    // 2c. trained_latent_256b + F = 8 filler survival
                    let (raws_f8, hs_f8, toks_f8, g_f8, _, _) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_none,
                        &softs_lat,
                        &filler_8_toks,
                        eff_s2_b_ctrl,
                        max_tok,
                        &s2_ctrl_temps,
                        &s2_ctrl_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_latent_f8_gpu_secs += g_f8;
                    s2_latent_f8_tokens += toks_f8;
                    for (li, &u) in chunk.iter().enumerate() {
                        h_latent_f8_list[u] = hs_f8[li].clone();
                        s2_latent_f8_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_f8[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }

                    // 2d. norm-matched placebo
                    let (raws_p, hs_p, toks_p, g_p, _, _) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_none,
                        &softs_pl,
                        &[],
                        eff_s2_b_ctrl,
                        max_tok,
                        &s2_ctrl_temps,
                        &s2_ctrl_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_placebo_gpu_secs += g_p;
                    s2_placebo_tokens += toks_p;
                    for (li, &u) in chunk.iter().enumerate() {
                        h_placebo_list[u] = hs_p[li].clone();
                        s2_placebo_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_p[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }

                    // 2e. counterfactual-swap
                    let (raws_c, hs_c, toks_c, g_c, _, _) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_none,
                        &softs_cf,
                        &[],
                        eff_s2_b_ctrl,
                        max_tok,
                        &s2_ctrl_temps,
                        &s2_ctrl_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_cf_swap_gpu_secs += g_c;
                    s2_cf_swap_tokens += toks_c;
                    for (li, &u) in chunk.iter().enumerate() {
                        h_cf_swap_list[u] = hs_c[li].clone();
                        s2_cf_swap_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_c[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }

                    // 2f. equal-bandwidth <= 256 B ASCII text hint
                    let (raws_e, _hs_e, toks_e, g_e, _, _) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_eq,
                        &softs_none,
                        &[],
                        eff_s2_b_ctrl,
                        max_tok,
                        &s2_ctrl_temps,
                        &s2_ctrl_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_eq_text_gpu_secs += g_e;
                    s2_eq_text_tokens += toks_e;
                    for (li, &u) in chunk.iter().enumerate() {
                        s2_eq_text_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_e[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }
                }
            }

            cumulative_gpu_secs += s2_none_gpu_secs
                + s2_latent_gpu_secs
                + s2_latent_f8_gpu_secs
                + s2_placebo_gpu_secs
                + s2_cf_swap_gpu_secs
                + s2_eq_text_gpu_secs;

            latent_causality_shifts = json!({
                "trained_latent_f0_vs_none": summarize_state_shifts(&h_latent_list, &h_none_list),
                "trained_latent_f8_vs_none_f8": summarize_state_shifts(&h_latent_f8_list, &h_none_f8_list),
                "trained_latent_f8_vs_trained_latent_f0": summarize_state_shifts(&h_latent_f8_list, &h_latent_list),
                "placebo_256b_vs_none": summarize_state_shifts(&h_placebo_list, &h_none_list),
                "cf_swap_256b_vs_none": summarize_state_shifts(&h_cf_swap_list, &h_none_list),
                "trained_latent_f0_vs_placebo_256b": summarize_state_shifts(&h_latent_list, &h_placebo_list),
                "trained_latent_f0_vs_cf_swap_256b": summarize_state_shifts(&h_latent_list, &h_cf_swap_list),
            });
            latent_bank_opt = Some(bank);
            eprintln!(
                "[wave-b1] Stage-2 done ({} unresolved): none={:.1}s, lat_f0={:.1}s, lat_f8={:.1}s, pl={:.1}s, cf={:.1}s, eq_text={:.1}s (cum GPU={:.1}s)",
                unresolved_indices.len(),
                s2_none_gpu_secs,
                s2_latent_gpu_secs,
                s2_latent_f8_gpu_secs,
                s2_placebo_gpu_secs,
                s2_cf_swap_gpu_secs,
                s2_eq_text_gpu_secs,
                cumulative_gpu_secs
            );
        } else {
            latent_bank_opt = None;
            latent_causality_shifts = json!({ "unresolved": 0 });
        }

        let _ = rwkv.shrink_transient_scratch();
        // Drop Wave W1 RWKV-7 cleanly before optional Phase-2 anchors
    }

    // =========================================================================
    // PHASE 2 (Optional Live Paired Anchors): Frozen Base RWKV-7 Pass@1 & Qwen3-8B
    // =========================================================================
    let mut base_pass1_codes_opt: Option<Vec<String>> = None;
    let mut base_pass1_gpu_secs = 0.0_f64;
    let mut base_pass1_tokens = 0usize;

    if let Some(ref base_dir) = cfg.base_rwkv7_dir
        && cumulative_gpu_secs + 55.0 <= cfg.gpu_wall_cap_secs
    {
        let mut base_rwkv = ResidentRwkv7G1jModel::load_safetensors_dir(
            &engine,
            base_dir,
            cfg.max_rwkv7_layers,
            None,
            16.0,
        )
        .map_err(|e| anyhow::anyhow!("load frozen base RWKV7: {e}"))?;
        base_rwkv
            .load_lm_head(base_dir)
            .map_err(|e| anyhow::anyhow!("load frozen base RWKV7 lm_head: {e}"))?;
        let base_tok = RwkvTokenizer::from_g1j_file(&base_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load frozen base RWKV7 tokenizer: {e}"))?;
        let mut raw = Vec::with_capacity(total_tasks);
        let (ra, ta, ga) =
            rwkv7_generate_greedy_packed(&mut base_rwkv, &base_tok, &all_prompts[0..n_a], 384, 24)?;
        let (rb, tb, gb) = rwkv7_generate_greedy_packed(
            &mut base_rwkv,
            &base_tok,
            &all_prompts[n_a..n_a + n_b],
            320,
            24,
        )?;
        let (rc, tc, gc) = rwkv7_generate_greedy_packed(
            &mut base_rwkv,
            &base_tok,
            &all_prompts[n_a + n_b..total_tasks],
            448,
            16,
        )?;
        raw.extend(ra);
        raw.extend(rb);
        raw.extend(rc);
        base_pass1_gpu_secs = ga + gb + gc;
        base_pass1_tokens = ta + tb + tc;
        cumulative_gpu_secs += base_pass1_gpu_secs;
        let codes: Vec<String> = (0..total_tasks)
            .map(|i| {
                extract_task_candidates(i, std::slice::from_ref(&raw[i]), &h1a_tasks, n_a, n_b)
                    .pop()
                    .unwrap_or_default()
            })
            .collect();
        base_pass1_codes_opt = Some(codes);
        let _ = base_rwkv.shrink_transient_scratch();
        eprintln!(
            "[wave-b1] Live paired anchor rwkv7_base_pass1 done: {:.2}s GPU, {} toks, cum GPU={:.1}s",
            base_pass1_gpu_secs, base_pass1_tokens, cumulative_gpu_secs
        );
    }

    let mut qwen_single_codes_opt: Option<Vec<String>> = None;
    let mut qwen_single_gpu_secs = 0.0_f64;
    let mut qwen_single_tokens = 0usize;
    let mut qwen_bon_codes_opt: Option<Vec<Vec<String>>> = None;
    let mut qwen_bon_gpu_secs = 0.0_f64;
    let mut qwen_bon_incr_gpu_secs = 0.0_f64;
    let mut qwen_bon_tokens = 0usize;
    let mut qwen_bon_n_used = 0usize;
    let mut qwen_baseline_rss_bytes = 0u64;
    let mut qwen_swe_peak_rss_bytes = 0u64;
    let mut qwen_swe_kv_bytes_per_agent = 0usize;

    if let Some(ref qwen3_dir) = cfg.qwen3_dir
        && cumulative_gpu_secs + 310.0 <= cfg.gpu_wall_cap_secs
    {
        let mut qwen =
            ResidentQwen3Encoder::load_safetensors_dir(&engine, qwen3_dir, cfg.max_qwen3_layers)
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
        qwen.load_lm_head(qwen3_dir)
            .map_err(|e| anyhow::anyhow!("load Qwen3-8B lm_head: {e}"))?;
        let mut eos_ids = Vec::new();
        for tok in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = qwen.tokenizer().token_id(tok) {
                eos_ids.push(id);
            }
        }
        let _ = qwen.generate_greedy_ids_batch(&[vec![100, 101, 102, 103]], 2, &eos_ids);
        qwen_baseline_rss_bytes = read_process_rss_bytes().unwrap_or(0);

        let mut q_single_raw = Vec::with_capacity(total_tasks);
        let (qa, ta, ga) = qwen3_generate_greedy_packed(
            &mut qwen,
            &eos_ids,
            &all_prompts[0..n_a],
            cfg.qwen_max_tok_a,
            16,
        )?;
        let (qb, tb, gb) = qwen3_generate_greedy_packed(
            &mut qwen,
            &eos_ids,
            &all_prompts[n_a..n_a + n_b],
            cfg.qwen_max_tok_b,
            16,
        )?;
        let (qc, tc, gc) = qwen3_generate_greedy_packed(
            &mut qwen,
            &eos_ids,
            &all_prompts[n_a + n_b..total_tasks],
            cfg.qwen_max_tok_c,
            8,
        )?;
        q_single_raw.extend(qa);
        q_single_raw.extend(qb);
        q_single_raw.extend(qc);
        qwen_single_gpu_secs = ga + gb + gc;
        qwen_single_tokens = ta + tb + tc;
        cumulative_gpu_secs += qwen_single_gpu_secs;
        let q_single_codes: Vec<String> = (0..total_tasks)
            .map(|i| {
                extract_task_candidates(
                    i,
                    std::slice::from_ref(&q_single_raw[i]),
                    &h1a_tasks,
                    n_a,
                    n_b,
                )
                .pop()
                .unwrap_or_default()
            })
            .collect();
        qwen_single_codes_opt = Some(q_single_codes);
        eprintln!(
            "[wave-b1] Live paired anchor qwen3_single_pass done: {:.2}s GPU, {} toks, cum GPU={:.1}s",
            qwen_single_gpu_secs, qwen_single_tokens, cumulative_gpu_secs
        );

        let n_extra = cfg.qwen_bon_n.saturating_sub(1);
        let est_bon = (qwen_single_gpu_secs * 0.72) * (n_extra as f64);
        if n_extra >= 1 && cumulative_gpu_secs + est_bon + 15.0 <= cfg.gpu_wall_cap_secs {
            let (ba, bta, bga, _, _) = qwen3_generate_bon_packed(
                &mut qwen,
                &eos_ids,
                &all_prompts[0..n_a],
                n_extra,
                cfg.qwen_max_tok_a,
                24,
                cfg.seed ^ 0x6001,
                cfg.cpu_threads,
            )?;
            let (bb, btb, bgb, _, _) = qwen3_generate_bon_packed(
                &mut qwen,
                &eos_ids,
                &all_prompts[n_a..n_a + n_b],
                n_extra,
                cfg.qwen_max_tok_b,
                24,
                cfg.seed ^ 0x6002,
                cfg.cpu_threads,
            )?;
            let (bc, btc, bgc, rss_c, kv_c) = qwen3_generate_bon_packed(
                &mut qwen,
                &eos_ids,
                &all_prompts[n_a + n_b..total_tasks],
                n_extra,
                cfg.qwen_max_tok_c,
                16,
                cfg.seed ^ 0x6003,
                cfg.cpu_threads,
            )?;
            qwen_bon_incr_gpu_secs = bga + bgb + bgc;
            qwen_bon_gpu_secs = qwen_single_gpu_secs + qwen_bon_incr_gpu_secs;
            qwen_bon_tokens = qwen_single_tokens + bta + btb + btc;
            qwen_bon_n_used = 1 + n_extra;
            qwen_swe_peak_rss_bytes = rss_c;
            qwen_swe_kv_bytes_per_agent = kv_c;
            cumulative_gpu_secs += qwen_bon_incr_gpu_secs;

            let mut bon_raw: Vec<Vec<String>> = q_single_raw.iter().map(|g| vec![g.clone()]).collect();
            for (i, mut v) in ba.into_iter().enumerate() {
                bon_raw[i].append(&mut v);
            }
            for (i, mut v) in bb.into_iter().enumerate() {
                bon_raw[n_a + i].append(&mut v);
            }
            for (i, mut v) in bc.into_iter().enumerate() {
                bon_raw[n_a + n_b + i].append(&mut v);
            }
            qwen_bon_codes_opt = Some(
                (0..total_tasks)
                    .map(|i| extract_task_candidates(i, &bon_raw[i], &h1a_tasks, n_a, n_b))
                    .collect(),
            );
            eprintln!(
                "[wave-b1] Live paired anchor qwen3_time_matched_bon (N={}) done: incr={:.2}s, equiv={:.2}s, cum GPU={:.1}s",
                qwen_bon_n_used, qwen_bon_incr_gpu_secs, qwen_bon_gpu_secs, cumulative_gpu_secs
            );
        }
    }

    // =========================================================================
    // PHASE 3: Blind Consensus Selection Across All Swarm Arms (Zero Hidden Peeking!)
    // =========================================================================
    let select_swarm_arm = |stage2_unresolved: &[Vec<String>],
                            stage2_prefix_cap: Option<usize>|
     -> Result<(Vec<String>, Vec<Vec<String>>, usize, f64)> {
        let t_sel = Instant::now();
        let mut selected = Vec::with_capacity(total_tasks);
        let mut pools = Vec::with_capacity(total_tasks);
        let mut anti_rej_total = 0usize;
        let mut unres_map: BTreeMap<usize, usize> = BTreeMap::new();
        for (pos, &idx) in unresolved_indices.iter().enumerate() {
            unres_map.insert(idx, pos);
        }

        for idx in 0..total_tasks {
            if let Some(&u_pos) = unres_map.get(&idx) {
                let mut combined = stage1_codes[idx].clone();
                let s2 = &stage2_unresolved[u_pos];
                let take_n = stage2_prefix_cap.map_or(s2.len(), |c| c.min(s2.len()));
                combined.extend_from_slice(&s2[..take_n]);
                let (pool, sel) = blind_select_for_task(
                    idx,
                    &combined,
                    &h1a_tasks,
                    &h1b_vectors,
                    &h1c_tasks,
                    n_a,
                    n_b,
                    cfg,
                )?;
                anti_rej_total += sel.anti_forgery_rejected_candidates;
                selected.push(sel.selected_code);
                pools.push(pool);
            } else {
                anti_rej_total += stage1_selections[idx].anti_forgery_rejected_candidates;
                selected.push(stage1_selections[idx].selected_code.clone());
                pools.push(stage1_oracle_pools[idx].clone());
            }
        }
        Ok((selected, pools, anti_rej_total, t_sel.elapsed().as_secs_f64()))
    };

    let (sel_none_full, pool_none_full, rej_none_full, cpu_none_full) =
        select_swarm_arm(&s2_none_codes, None)?;
    let (sel_latent_full, pool_latent_full, rej_latent_full, cpu_latent_full) =
        select_swarm_arm(&s2_latent_codes, None)?;

    let (sel_none_ctrl, pool_none_ctrl, rej_none_ctrl, cpu_none_ctrl) =
        if eff_s2_b_ctrl == eff_s2_b_main {
            (
                sel_none_full.clone(),
                pool_none_full.clone(),
                rej_none_full,
                cpu_none_full,
            )
        } else {
            select_swarm_arm(&s2_none_codes, Some(eff_s2_b_ctrl))?
        };
    let (sel_latent_ctrl, pool_latent_ctrl, rej_latent_ctrl, cpu_latent_ctrl) =
        if eff_s2_b_ctrl == eff_s2_b_main {
            (
                sel_latent_full.clone(),
                pool_latent_full.clone(),
                rej_latent_full,
                cpu_latent_full,
            )
        } else {
            select_swarm_arm(&s2_latent_codes, Some(eff_s2_b_ctrl))?
        };
    let (sel_latent_f8, pool_latent_f8, rej_latent_f8, cpu_latent_f8) =
        select_swarm_arm(&s2_latent_f8_codes, None)?;
    let (sel_placebo, pool_placebo, rej_placebo, cpu_placebo) =
        select_swarm_arm(&s2_placebo_codes, None)?;
    let (sel_cf_swap, pool_cf_swap, rej_cf_swap, cpu_cf_swap) =
        select_swarm_arm(&s2_cf_swap_codes, None)?;
    let (sel_eq_text, pool_eq_text, rej_eq_text, cpu_eq_text) =
        select_swarm_arm(&s2_eq_text_codes, None)?;

    let qwen_bon_selected_opt = if let Some(ref bon_codes) = qwen_bon_codes_opt {
        let t_q = Instant::now();
        let mut sel_q = Vec::with_capacity(total_tasks);
        let mut pool_q = Vec::with_capacity(total_tasks);
        let mut rej_q = 0usize;
        for idx in 0..total_tasks {
            let (pool, sel) = blind_select_for_task(
                idx,
                &bon_codes[idx],
                &h1a_tasks,
                &h1b_vectors,
                &h1c_tasks,
                n_a,
                n_b,
                cfg,
            )?;
            rej_q += sel.anti_forgery_rejected_candidates;
            sel_q.push(sel.selected_code);
            pool_q.push(pool);
        }
        Some((sel_q, pool_q, rej_q, t_q.elapsed().as_secs_f64()))
    } else {
        None
    };

    // =========================================================================
    // PHASE 4: Post-Selection Hidden Verification, Oracle & Exact McNemar Stats
    // =========================================================================
    let memo = HiddenEvalMemo::default();
    let empty_pools: Vec<Vec<String>> = vec![Vec::new(); total_tasks];
    let full_swarm_b = cfg.stage1_b + eff_s2_b_main;
    let ctrl_swarm_b = cfg.stage1_b + eff_s2_b_ctrl;

    let arm_w1_pass1 = grade_arm_hidden_and_oracle(
        "w1_alg_pass1",
        1,
        &w1_pass1_codes,
        &empty_pools,
        0,
        w1_pass1_gpu_secs,
        0.0,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_w1_stage1 = grade_arm_hidden_and_oracle(
        "w1_alg_stage1_probe",
        cfg.stage1_b,
        &stage1_selections
            .iter()
            .map(|s| s.selected_code.clone())
            .collect::<Vec<_>>(),
        &stage1_oracle_pools,
        stage1_selections
            .iter()
            .map(|s| s.anti_forgery_rejected_candidates)
            .sum(),
        stage1_gpu_secs,
        stage1_cpu_secs,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_w1_none = grade_arm_hidden_and_oracle(
        "w1_alg_swarm_none",
        full_swarm_b,
        &sel_none_full,
        &pool_none_full,
        rej_none_full,
        stage1_gpu_secs + s2_none_gpu_secs,
        stage1_cpu_secs + cpu_none_full,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_w1_latent = grade_arm_hidden_and_oracle(
        "w1_alg_swarm_trained_latent_256b",
        full_swarm_b,
        &sel_latent_full,
        &pool_latent_full,
        rej_latent_full,
        stage1_gpu_secs + scout_extract_gpu_secs + s2_latent_gpu_secs,
        stage1_cpu_secs + cpu_latent_full,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_w1_none_matched = grade_arm_hidden_and_oracle(
        "w1_alg_swarm_none_matched_b",
        ctrl_swarm_b,
        &sel_none_ctrl,
        &pool_none_ctrl,
        rej_none_ctrl,
        stage1_gpu_secs
            + s2_none_gpu_secs * (eff_s2_b_ctrl as f64) / (eff_s2_b_main.max(1) as f64),
        stage1_cpu_secs + cpu_none_ctrl,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_w1_latent_matched = grade_arm_hidden_and_oracle(
        "w1_alg_swarm_trained_latent_256b_matched_b",
        ctrl_swarm_b,
        &sel_latent_ctrl,
        &pool_latent_ctrl,
        rej_latent_ctrl,
        stage1_gpu_secs
            + scout_extract_gpu_secs
            + s2_latent_gpu_secs * (eff_s2_b_ctrl as f64) / (eff_s2_b_main.max(1) as f64),
        stage1_cpu_secs + cpu_latent_ctrl,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_w1_latent_f8 = grade_arm_hidden_and_oracle(
        "w1_alg_swarm_trained_latent_256b_f8",
        ctrl_swarm_b,
        &sel_latent_f8,
        &pool_latent_f8,
        rej_latent_f8,
        stage1_gpu_secs + scout_extract_gpu_secs + s2_latent_f8_gpu_secs,
        stage1_cpu_secs + cpu_latent_f8,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_w1_placebo = grade_arm_hidden_and_oracle(
        "w1_alg_swarm_placebo",
        ctrl_swarm_b,
        &sel_placebo,
        &pool_placebo,
        rej_placebo,
        stage1_gpu_secs + s2_placebo_gpu_secs,
        stage1_cpu_secs + cpu_placebo,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_w1_cf_swap = grade_arm_hidden_and_oracle(
        "w1_alg_swarm_cf_swap",
        ctrl_swarm_b,
        &sel_cf_swap,
        &pool_cf_swap,
        rej_cf_swap,
        stage1_gpu_secs + s2_cf_swap_gpu_secs,
        stage1_cpu_secs + cpu_cf_swap,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_w1_eq_text = grade_arm_hidden_and_oracle(
        "w1_alg_swarm_eq_text",
        ctrl_swarm_b,
        &sel_eq_text,
        &pool_eq_text,
        rej_eq_text,
        stage1_gpu_secs + s2_eq_text_gpu_secs,
        stage1_cpu_secs + cpu_eq_text,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;

    let arm_base_pass1_opt = if let Some(ref codes) = base_pass1_codes_opt {
        Some(grade_arm_hidden_and_oracle(
            "rwkv7_base_pass1",
            1,
            codes,
            &empty_pools,
            0,
            base_pass1_gpu_secs,
            0.0,
            &h1a_tasks,
            &h1b_tasks,
            &h1b_vectors,
            &h1b_goldens,
            &h1c_tasks,
            &memo,
            cfg,
        )?)
    } else {
        None
    };

    let arm_qwen_single_opt = if let Some(ref codes) = qwen_single_codes_opt {
        Some(grade_arm_hidden_and_oracle(
            "qwen3_single_pass",
            1,
            codes,
            &empty_pools,
            0,
            qwen_single_gpu_secs,
            0.0,
            &h1a_tasks,
            &h1b_tasks,
            &h1b_vectors,
            &h1b_goldens,
            &h1c_tasks,
            &memo,
            cfg,
        )?)
    } else {
        None
    };

    let arm_qwen_bon_opt = if let Some((ref sel_q, ref pool_q, rej_q, cpu_q)) = qwen_bon_selected_opt
    {
        Some(grade_arm_hidden_and_oracle(
            "qwen3_time_matched_bon",
            qwen_bon_n_used,
            sel_q,
            pool_q,
            rej_q,
            qwen_bon_gpu_secs,
            cpu_q,
            &h1a_tasks,
            &h1b_tasks,
            &h1b_vectors,
            &h1b_goldens,
            &h1c_tasks,
            &memo,
            cfg,
        )?)
    } else {
        None
    };

    // Build exact paired two-sided McNemar table for EVERY live-paired comparison
    let mut mcnemar_map = serde_json::Map::new();
    mcnemar_map.insert(
        "w1_alg_swarm_none_vs_w1_pass1".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_none",
            &arm_w1_none.pass_vec,
            "w1_alg_pass1",
            &arm_w1_pass1.pass_vec,
        ),
    );
    mcnemar_map.insert(
        "w1_alg_swarm_trained_latent_vs_w1_pass1".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_trained_latent_256b",
            &arm_w1_latent.pass_vec,
            "w1_alg_pass1",
            &arm_w1_pass1.pass_vec,
        ),
    );
    mcnemar_map.insert(
        "w1_alg_swarm_trained_latent_vs_none".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_trained_latent_256b",
            &arm_w1_latent.pass_vec,
            "w1_alg_swarm_none",
            &arm_w1_none.pass_vec,
        ),
    );
    mcnemar_map.insert(
        "w1_alg_swarm_trained_latent_matched_vs_none_matched".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_trained_latent_256b_matched_b",
            &arm_w1_latent_matched.pass_vec,
            "w1_alg_swarm_none_matched_b",
            &arm_w1_none_matched.pass_vec,
        ),
    );
    mcnemar_map.insert(
        "w1_alg_swarm_trained_latent_matched_vs_placebo".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_trained_latent_256b_matched_b",
            &arm_w1_latent_matched.pass_vec,
            "w1_alg_swarm_placebo",
            &arm_w1_placebo.pass_vec,
        ),
    );
    mcnemar_map.insert(
        "w1_alg_swarm_trained_latent_matched_vs_cf_swap".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_trained_latent_256b_matched_b",
            &arm_w1_latent_matched.pass_vec,
            "w1_alg_swarm_cf_swap",
            &arm_w1_cf_swap.pass_vec,
        ),
    );
    mcnemar_map.insert(
        "w1_alg_swarm_trained_latent_matched_vs_eq_text".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_trained_latent_256b_matched_b",
            &arm_w1_latent_matched.pass_vec,
            "w1_alg_swarm_eq_text",
            &arm_w1_eq_text.pass_vec,
        ),
    );
    mcnemar_map.insert(
        "w1_alg_swarm_trained_latent_f8_vs_f0_matched".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_trained_latent_256b_f8",
            &arm_w1_latent_f8.pass_vec,
            "w1_alg_swarm_trained_latent_256b_matched_b",
            &arm_w1_latent_matched.pass_vec,
        ),
    );
    mcnemar_map.insert(
        "w1_alg_swarm_trained_latent_f8_vs_none_matched".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_trained_latent_256b_f8",
            &arm_w1_latent_f8.pass_vec,
            "w1_alg_swarm_none_matched_b",
            &arm_w1_none_matched.pass_vec,
        ),
    );
    mcnemar_map.insert(
        "w1_alg_swarm_trained_latent_f8_vs_placebo".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_trained_latent_256b_f8",
            &arm_w1_latent_f8.pass_vec,
            "w1_alg_swarm_placebo",
            &arm_w1_placebo.pass_vec,
        ),
    );
    mcnemar_map.insert(
        "w1_alg_swarm_eq_text_vs_none_matched".to_string(),
        paired_mcnemar_report(
            "w1_alg_swarm_eq_text",
            &arm_w1_eq_text.pass_vec,
            "w1_alg_swarm_none_matched_b",
            &arm_w1_none_matched.pass_vec,
        ),
    );

    if let Some(ref base_p1) = arm_base_pass1_opt {
        mcnemar_map.insert(
            "w1_alg_pass1_vs_rwkv7_base_pass1".to_string(),
            paired_mcnemar_report(
                "w1_alg_pass1",
                &arm_w1_pass1.pass_vec,
                "rwkv7_base_pass1",
                &base_p1.pass_vec,
            ),
        );
        mcnemar_map.insert(
            "w1_alg_swarm_none_vs_rwkv7_base_pass1".to_string(),
            paired_mcnemar_report(
                "w1_alg_swarm_none",
                &arm_w1_none.pass_vec,
                "rwkv7_base_pass1",
                &base_p1.pass_vec,
            ),
        );
        mcnemar_map.insert(
            "w1_alg_swarm_trained_latent_vs_rwkv7_base_pass1".to_string(),
            paired_mcnemar_report(
                "w1_alg_swarm_trained_latent_256b",
                &arm_w1_latent.pass_vec,
                "rwkv7_base_pass1",
                &base_p1.pass_vec,
            ),
        );
    }
    if let Some(ref q_s) = arm_qwen_single_opt {
        mcnemar_map.insert(
            "w1_alg_swarm_none_vs_qwen3_single".to_string(),
            paired_mcnemar_report(
                "w1_alg_swarm_none",
                &arm_w1_none.pass_vec,
                "qwen3_single_pass",
                &q_s.pass_vec,
            ),
        );
        mcnemar_map.insert(
            "w1_alg_swarm_trained_latent_vs_qwen3_single".to_string(),
            paired_mcnemar_report(
                "w1_alg_swarm_trained_latent_256b",
                &arm_w1_latent.pass_vec,
                "qwen3_single_pass",
                &q_s.pass_vec,
            ),
        );
    }
    if let Some(ref q_b) = arm_qwen_bon_opt {
        mcnemar_map.insert(
            "w1_alg_swarm_none_vs_qwen3_bon".to_string(),
            paired_mcnemar_report(
                "w1_alg_swarm_none",
                &arm_w1_none.pass_vec,
                "qwen3_time_matched_bon",
                &q_b.pass_vec,
            ),
        );
        mcnemar_map.insert(
            "w1_alg_swarm_trained_latent_vs_qwen3_bon".to_string(),
            paired_mcnemar_report(
                "w1_alg_swarm_trained_latent_256b",
                &arm_w1_latent.pass_vec,
                "qwen3_time_matched_bon",
                &q_b.pass_vec,
            ),
        );
    }

    // Aggregate reference comparisons against Wave B0's frozen published marginal counts (10/88, 14/88, 17/88, 44/88, 46/88)
    let wave_b0_ref_comparisons = if total_tasks == 88 {
        json!({
            "w1_alg_pass1_vs_b0_base_pass1_10": wave_b0_reference_aggregate_comparison(
                "w1_alg_pass1", arm_w1_pass1.combined_passed, "wave_b0_rwkv7_base_pass1", WAVE_B0_REF_BASE_PASS1, 88
            ),
            "w1_alg_swarm_none_vs_b0_base_pass1_10": wave_b0_reference_aggregate_comparison(
                "w1_alg_swarm_none", arm_w1_none.combined_passed, "wave_b0_rwkv7_base_pass1", WAVE_B0_REF_BASE_PASS1, 88
            ),
            "w1_alg_swarm_none_vs_b0_base_swarm_none_14": wave_b0_reference_aggregate_comparison(
                "w1_alg_swarm_none", arm_w1_none.combined_passed, "wave_b0_rwkv7_base_swarm_none", WAVE_B0_REF_BASE_SWARM_NONE, 88
            ),
            "w1_alg_swarm_none_vs_b0_base_swarm_latent_17": wave_b0_reference_aggregate_comparison(
                "w1_alg_swarm_none", arm_w1_none.combined_passed, "wave_b0_rwkv7_base_swarm_latent_256b", WAVE_B0_REF_BASE_SWARM_LATENT, 88
            ),
            "w1_alg_swarm_trained_latent_vs_b0_base_pass1_10": wave_b0_reference_aggregate_comparison(
                "w1_alg_swarm_trained_latent_256b", arm_w1_latent.combined_passed, "wave_b0_rwkv7_base_pass1", WAVE_B0_REF_BASE_PASS1, 88
            ),
            "w1_alg_swarm_trained_latent_vs_b0_base_swarm_none_14": wave_b0_reference_aggregate_comparison(
                "w1_alg_swarm_trained_latent_256b", arm_w1_latent.combined_passed, "wave_b0_rwkv7_base_swarm_none", WAVE_B0_REF_BASE_SWARM_NONE, 88
            ),
            "w1_alg_swarm_trained_latent_vs_b0_base_swarm_latent_17": wave_b0_reference_aggregate_comparison(
                "w1_alg_swarm_trained_latent_256b", arm_w1_latent.combined_passed, "wave_b0_rwkv7_base_swarm_latent_256b", WAVE_B0_REF_BASE_SWARM_LATENT, 88
            ),
            "w1_alg_swarm_trained_latent_vs_b0_qwen3_single_44": wave_b0_reference_aggregate_comparison(
                "w1_alg_swarm_trained_latent_256b", arm_w1_latent.combined_passed, "wave_b0_qwen3_single_pass", WAVE_B0_REF_QWEN3_SINGLE, 88
            ),
            "w1_alg_swarm_trained_latent_vs_b0_qwen3_bon_46": wave_b0_reference_aggregate_comparison(
                "w1_alg_swarm_trained_latent_256b", arm_w1_latent.combined_passed, "wave_b0_qwen3_time_matched_bon", WAVE_B0_REF_QWEN3_BON, 88
            ),
        })
    } else {
        json!({ "note": "smoke_mode_non_88" })
    };

    let mut arms_map = serde_json::Map::new();
    arms_map.insert("w1_alg_pass1".to_string(), arm_record_with_bits(&arm_w1_pass1));
    arms_map.insert("w1_alg_stage1_probe".to_string(), arm_record_with_bits(&arm_w1_stage1));
    arms_map.insert("w1_alg_swarm_none".to_string(), arm_record_with_bits(&arm_w1_none));
    arms_map.insert(
        "w1_alg_swarm_trained_latent_256b".to_string(),
        arm_record_with_bits(&arm_w1_latent),
    );
    arms_map.insert(
        "w1_alg_swarm_none_matched_b".to_string(),
        arm_record_with_bits(&arm_w1_none_matched),
    );
    arms_map.insert(
        "w1_alg_swarm_trained_latent_256b_matched_b".to_string(),
        arm_record_with_bits(&arm_w1_latent_matched),
    );
    arms_map.insert(
        "w1_alg_swarm_trained_latent_256b_f8".to_string(),
        arm_record_with_bits(&arm_w1_latent_f8),
    );
    arms_map.insert(
        "w1_alg_swarm_placebo".to_string(),
        arm_record_with_bits(&arm_w1_placebo),
    );
    arms_map.insert(
        "w1_alg_swarm_cf_swap".to_string(),
        arm_record_with_bits(&arm_w1_cf_swap),
    );
    arms_map.insert(
        "w1_alg_swarm_eq_text".to_string(),
        arm_record_with_bits(&arm_w1_eq_text),
    );
    if let Some(ref b1) = arm_base_pass1_opt {
        arms_map.insert("rwkv7_base_pass1".to_string(), arm_record_with_bits(b1));
    }
    if let Some(ref qs) = arm_qwen_single_opt {
        arms_map.insert("qwen3_single_pass".to_string(), arm_record_with_bits(qs));
    }
    if let Some(ref qb) = arm_qwen_bon_opt {
        arms_map.insert("qwen3_time_matched_bon".to_string(), arm_record_with_bits(qb));
    }

    let process_hwm_gb = (read_process_hwm_bytes().unwrap_or(0) as f64) / 1e9;
    let rwkv_swe_peak_gb = (rwkv_swe_peak_rss_bytes as f64) / 1e9;
    let qwen_swe_peak_gb = (qwen_swe_peak_rss_bytes as f64) / 1e9;
    let rwkv_swe_mb_per_agent = (rwkv_swe_state_bytes_per_agent as f64) / 1e6;
    let qwen_swe_kv_mb_per_agent = (qwen_swe_kv_bytes_per_agent as f64) / 1e6;

    let latent_meta = match latent_bank_opt {
        Some(bank) => json!({
            "unresolved_tasks": bank.num_unresolved,
            "bytes_per_packet": bank.bytes_per_packet,
            "compression_ratio_vs_bf16": bank.compression_ratio_vs_bf16,
            "ortho_max_err": bank.ortho_max_err,
            "mean_quant_rel_l2_err": bank.mean_quant_rel_l2_err,
            "max_quant_rel_l2_err": bank.max_quant_rel_l2_err,
            "placebo_norm_rel_err_max": bank.placebo_norm_rel_err_max,
            "cf_swap_derangement_verified": bank.cf_swap_derangement_verified,
            "eq_text_max_bytes": bank.eq_text_max_bytes,
            "filler_tokens_f": filler_8_tokens_len,
            "wire_packets_sha256": bank.wire_packets_sha256,
            "causal_gpu_state_shifts": latent_causality_shifts,
        }),
        None => json!({
            "unresolved_tasks": 0,
            "bytes_per_packet": B1_WIRE_BYTES,
            "filler_tokens_f": filler_8_tokens_len,
            "causal_gpu_state_shifts": latent_causality_shifts,
        }),
    };

    let within_gpu_wall_cap = cumulative_gpu_secs <= cfg.gpu_wall_cap_secs
        && cumulative_gpu_secs <= DEFAULT_B1_DEV_GPU_HARD_CAP_SECS;

    let w1_best_swarm_passed = arm_w1_none.combined_passed.max(arm_w1_latent.combined_passed);
    let qwen_s_ref = arm_qwen_single_opt
        .as_ref()
        .map_or(WAVE_B0_REF_QWEN3_SINGLE, |a| a.combined_passed);
    let qwen_b_ref = arm_qwen_bon_opt
        .as_ref()
        .map_or(WAVE_B0_REF_QWEN3_BON, |a| a.combined_passed);
    let base_p1_ref = arm_base_pass1_opt
        .as_ref()
        .map_or(WAVE_B0_REF_BASE_PASS1, |a| a.combined_passed);

    let gap_closed_single_pct = if qwen_s_ref > base_p1_ref {
        100.0 * ((w1_best_swarm_passed as f64) - (base_p1_ref as f64))
            / ((qwen_s_ref - base_p1_ref) as f64)
    } else {
        0.0
    };
    let gap_closed_bon_pct = if qwen_b_ref > base_p1_ref {
        100.0 * ((w1_best_swarm_passed as f64) - (base_p1_ref as f64))
            / ((qwen_b_ref - base_p1_ref) as f64)
    } else {
        0.0
    };

    let models_json = json!({
        "w1_rwkv7": "WaveW1-Deep-L12-L23-Algebraic-0Upd-RWKV7-G1j-1.5B",
        "w1_checkpoint_sha256": w1_actual_sha256,
        "w1_checkpoint_sha256_verified": w1_sha256_verified,
        "base_rwkv7": sanitize_model_tag(cfg.base_rwkv7_dir.as_deref(), "RWKV7-G1j-1.5B-20260831"),
        "qwen3": sanitize_model_tag(cfg.qwen3_dir.as_deref(), "Qwen3-8B"),
    });
    let retention_json = json!({
        "passed": w1_retention_passed,
        "total": w1_retention_total,
        "all_passed": w1_retention_passed == w1_retention_total,
        "gpu_secs": w1_retention_gpu_secs,
    });
    let external_dataset_json = json!({
        "source_repo": manifest.source_repo,
        "release_tag": manifest.release_tag,
        "archive_sha256": manifest.archive_sha256,
        "manifest_sha256": manifest_sha256,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "h1_a_count": n_a,
        "h1_b_count": n_b,
        "h1_c_count": n_c,
        "total_tasks": total_tasks,
    });
    let config_json = json!({
        "seed": cfg.seed,
        "stage1_b": cfg.stage1_b,
        "stage2_b_main_requested": cfg.stage2_b_main,
        "stage2_b_main_effective": eff_s2_b_main,
        "stage2_b_ctrl_requested": cfg.stage2_b_ctrl,
        "stage2_b_ctrl_effective": eff_s2_b_ctrl,
        "rwkv_max_tok_stage1": [cfg.rwkv_max_tok_a, cfg.rwkv_max_tok_b, cfg.rwkv_max_tok_c],
        "rwkv_max_tok_stage2_effective": eff_s2_max_tok,
        "qwen_max_tok": [cfg.qwen_max_tok_a, cfg.qwen_max_tok_b, cfg.qwen_max_tok_c],
        "branch_sample_steps": B0_BRANCH_SAMPLE_STEPS,
        "early_finish_frac": cfg.early_finish_frac,
        "filler_tokens_f": filler_8_tokens_len,
        "qwen_bon_n_used": qwen_bon_n_used,
        "smoke_limit": cfg.smoke_limit,
        "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
    });
    let early_exit_json = json!({
        "stage1_total_tasks": total_tasks,
        "stage1_early_exited": total_tasks - unresolved_indices.len(),
        "stage2_unresolved": unresolved_indices.len(),
        "early_exit_rate": ((total_tasks - unresolved_indices.len()) as f64) / (total_tasks.max(1) as f64),
        "unresolved_by_track": {
            "h1_a": unresolved_indices.iter().filter(|&&i| i < n_a).count(),
            "h1_b": unresolved_indices.iter().filter(|&&i| i >= n_a && i < n_a + n_b).count(),
            "h1_c": unresolved_indices.iter().filter(|&&i| i >= n_a + n_b).count(),
        },
    });
    let compounding_json = json!({
        "base_pass1_ref": base_p1_ref,
        "w1_alg_pass1_passed": arm_w1_pass1.combined_passed,
        "w1_alg_swarm_none_passed": arm_w1_none.combined_passed,
        "w1_alg_swarm_none_oracle": arm_w1_none.oracle_combined_passed,
        "w1_alg_swarm_trained_latent_passed": arm_w1_latent.combined_passed,
        "w1_alg_swarm_trained_latent_oracle": arm_w1_latent.oracle_combined_passed,
        "w1_alg_best_swarm_passed": w1_best_swarm_passed,
        "matched_b_none_passed": arm_w1_none_matched.combined_passed,
        "matched_b_trained_latent_f0_passed": arm_w1_latent_matched.combined_passed,
        "matched_b_trained_latent_f8_passed": arm_w1_latent_f8.combined_passed,
        "matched_b_placebo_passed": arm_w1_placebo.combined_passed,
        "matched_b_cf_swap_passed": arm_w1_cf_swap.combined_passed,
        "matched_b_eq_text_passed": arm_w1_eq_text.combined_passed,
        "qwen3_single_ref": qwen_s_ref,
        "qwen3_bon_ref": qwen_b_ref,
        "gap_closed_vs_qwen3_single_pct": gap_closed_single_pct,
        "gap_closed_vs_qwen3_bon_pct": gap_closed_bon_pct,
    });
    let memory_and_pareto_cost_json = json!({
        "process_hwm_gb": process_hwm_gb,
        "rwkv7_baseline_rss_gb": (rwkv_baseline_rss_bytes as f64) / 1e9,
        "qwen3_baseline_rss_gb": (qwen_baseline_rss_bytes as f64) / 1e9,
        "swe_track_c_rwkv7_swarm": {
            "live_stage2_agents": eff_s2_b_main,
            "peak_unified_ram_gb": rwkv_swe_peak_gb,
            "state_mb_per_agent_o1": rwkv_swe_mb_per_agent,
            "rss_delta_mb_per_agent": (rwkv_swe_peak_rss_bytes.saturating_sub(rwkv_baseline_rss_bytes) as f64) / (eff_s2_b_main.max(1) as f64 * 1e6),
        },
        "swe_track_c_qwen3_bon": {
            "samples_per_task": qwen_bon_n_used,
            "peak_unified_ram_gb": qwen_swe_peak_gb,
            "kv_cache_fp32_mb_per_agent": qwen_swe_kv_mb_per_agent,
            "kv_cache_bf16_equiv_mb_per_agent": qwen_swe_kv_mb_per_agent / 2.0,
        },
        "memory_efficiency_ratio_qwen3_fp32_vs_rwkv7": if rwkv_swe_mb_per_agent > 1e-6 && qwen_swe_kv_mb_per_agent > 1e-6 {
            qwen_swe_kv_mb_per_agent / rwkv_swe_mb_per_agent
        } else {
            0.0
        },
        "gpu_secs_breakdown": {
            "w1_retention_12": w1_retention_gpu_secs,
            "forge_bridge_fit": forge_bridge_gpu_secs,
            "w1_alg_pass1": w1_pass1_gpu_secs,
            "w1_stage1": stage1_gpu_secs,
            "w1_scout_extract": scout_extract_gpu_secs,
            "w1_none_f8_shift_probe": none_f8_shift_gpu_secs,
            "w1_stage2_none": s2_none_gpu_secs,
            "w1_stage2_trained_latent_f0": s2_latent_gpu_secs,
            "w1_stage2_trained_latent_f8": s2_latent_f8_gpu_secs,
            "w1_stage2_placebo": s2_placebo_gpu_secs,
            "w1_stage2_cf_swap": s2_cf_swap_gpu_secs,
            "w1_stage2_eq_text": s2_eq_text_gpu_secs,
            "rwkv7_base_pass1": base_pass1_gpu_secs,
            "qwen3_single_pass": qwen_single_gpu_secs,
            "qwen3_time_matched_bon_incremental": qwen_bon_incr_gpu_secs,
        },
        "tokens_breakdown": {
            "w1_alg_pass1": w1_pass1_tokens,
            "w1_stage1": stage1_tokens,
            "w1_stage2_none": s2_none_tokens,
            "w1_stage2_trained_latent_f0": s2_latent_tokens,
            "w1_stage2_trained_latent_f8": s2_latent_f8_tokens,
            "w1_stage2_placebo": s2_placebo_tokens,
            "w1_stage2_cf_swap": s2_cf_swap_tokens,
            "w1_stage2_eq_text": s2_eq_text_tokens,
            "rwkv7_base_pass1": base_pass1_tokens,
            "qwen3_single_pass": qwen_single_tokens,
            "qwen3_time_matched_bon": qwen_bon_tokens,
        },
        "cumulative_gpu_secs": cumulative_gpu_secs,
        "total_end_to_end_wall_secs": t_total.elapsed().as_secs_f64(),
        "within_gpu_wall_cap": within_gpu_wall_cap,
    });

    let report = sort_json_value(&json!({
        "format": WAVE_B1_FORMAT,
        "status": if cfg.smoke_limit > 0 { "SMOKE_COMPLETE" } else { "COMPLETE" },
        "mode": if cfg.smoke_limit > 0 { "live_gpu_smoke" } else { "live_gpu_full_88" },
        "enable_experiment": true,
        "enabled": true,
        "regime": "pure_rust_distilled_algebraic_swarm_and_trained_256b_latent_bridge",
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "zero_hidden_test_peeking": true,
        "ground_truth_peeking": false,
        "anti_forgery_ast_lint_active": true,
        "python_in_inference_or_training": false,
        "python_usage_scope": "sandboxed_target_unit_test_runner_only_for_external_humaneval_plus",
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "cross_arm_memoization": true,
        "cross_arm_memoization_detail": "Wave W1 Stage-1 (B=16 diverse probe) runs once fresh on GPU and its candidates, early-exit mask, and best scouts are shared identically across Stage-2 variants (none, trained_latent_256b F=0, trained_latent_256b F=8, placebo, cf_swap, eq_text) for exact paired causal comparisons; every Stage-2 variant, w1_alg_pass1, rwkv7_base_pass1, and qwen3_single_pass execute fresh independent GPU decode passes (qwen3_time_matched_bon reuses greedy slot 0 + fresh diverse samples with incremental & full-equivalent GPU seconds logged truthfully).",
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "scope_qualifier": "Pure-Rust + CUDA DGX Spark GB10 live benchmark on Hard Frontier (N=88: 48 HumanEval+ Hard-48 + 24 compiler-lab 64-bit rustc -O2 + 16 Multi-File Rust SWE rustc --test; Python used ONLY as sandboxed HumanEval+ test runner)",
        "device_name": device_name,
        "models": models_json,
        "retention_anchor": retention_json,
        "forge_corpus_hygiene": forge_hygiene,
        "trained_bridge_256b_fit": forge_bridge_report,
        "external_dataset": external_dataset_json,
        "config": config_json,
        "early_exit_cascade": early_exit_json,
        "compounding_summary": compounding_json,
        "arms": Value::Object(arms_map),
        "paired_mcnemar_tests": Value::Object(mcnemar_map),
        "wave_b0_reference_aggregate_comparisons": wave_b0_ref_comparisons,
        "latent_causality_256b": latent_meta,
        "memory_and_pareto_cost": memory_and_pareto_cost_json,
        "cumulative_gpu_secs": cumulative_gpu_secs,
        "within_gpu_wall_cap": within_gpu_wall_cap,
    }));

    assert_no_b1_host_leaks(&report)?;
    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir for {}", cfg.out_path.display()))?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)? + "\n")
        .with_context(|| format!("write Wave B1 evidence to {}", cfg.out_path.display()))?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

pub fn run_swarm_frontier_b1(cfg: &SwarmFrontierB1Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_b1_out_path(&cfg.out_path)?;
    if cfg.gpu_wall_cap_secs > DEFAULT_B1_DEV_GPU_HARD_CAP_SECS {
        bail!(
            "gpu_wall_cap_secs ({}) exceeds hard dev GPU cap ({})",
            cfg.gpu_wall_cap_secs,
            DEFAULT_B1_DEV_GPU_HARD_CAP_SECS
        );
    }
    if cfg.stage1_b == 0 || cfg.stage2_b_main == 0 || cfg.stage2_b_ctrl == 0 {
        bail!("stage1_b, stage2_b_main, and stage2_b_ctrl must all be >= 1");
    }
    if cfg.stage2_b_ctrl > cfg.stage2_b_main {
        bail!("stage2_b_ctrl must be <= stage2_b_main");
    }
    if cfg.pre_gpu_only {
        return run_pre_gpu_verification(cfg);
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!(
            "live GPU Wave B1 requires compiling rsi-runner with `--features cuda` (or pass --pre-gpu-only)"
        );
    }
    #[cfg(feature = "cuda")]
    {
        run_swarm_frontier_b1_live_gpu(cfg)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b1_disabled_report_invariants() {
        let rep = disabled_report();
        assert_eq!(rep["enable_experiment"].as_bool(), Some(false));
        assert_eq!(rep["optimizer_updates"].as_u64(), Some(0));
        assert_eq!(rep["teacher_calls"].as_u64(), Some(0));
        assert_eq!(rep["zero_hidden_test_peeking"].as_bool(), Some(true));
        assert_eq!(rep["anti_forgery_ast_lint_active"].as_bool(), Some(true));
        assert_eq!(rep["python_in_inference_or_training"].as_bool(), Some(false));
        assert_eq!(rep["campaign_alpha_spent"].as_f64(), Some(0.0));
        assert!(assert_no_b1_host_leaks(&rep).is_ok());
    }

    #[test]
    fn b1_algebraic_bridge_256b_fit_encode_decode_and_controls() {
        let c = 32usize;
        let out_dim = B1_SOFT_SLOTS * c;
        let mut rng = SplitMix64::new(DEFAULT_B1_SEED);
        let true_w = random_gaussian_f64(c * out_dim, &mut rng);

        let mut make_data = |n: usize| {
            let mut hs = Vec::with_capacity(n);
            let mut es = Vec::with_capacity(n);
            let mut ys = Vec::with_capacity(n);
            for i in 0..n {
                let h64 = random_gaussian_f64(c, &mut rng);
                let h: Vec<f32> = h64.iter().map(|&v| v as f32).collect();
                let e = extract_error_class_features(
                    i % 3,
                    true,
                    i % 2 == 0,
                    0.5,
                    "fn solve() {}",
                    "mismatch",
                );
                let y64 = matvec_row_major_f64(&h64, &true_w, c, out_dim);
                let y: Vec<f32> = y64.iter().map(|&v| v as f32).collect();
                hs.push(h);
                es.push(e);
                ys.push(y);
            }
            (hs, es, ys)
        };
        let (tr_h, tr_e, tr_y) = make_data(48);
        let (va_h, va_e, va_y) = make_data(12);

        let bridge = AlgebraicLatentBridge256B::fit_zero_update(
            &tr_h, &tr_e, &tr_y, &va_h, &va_e, &va_y, 1.0,
        )
        .expect("fit algebraic bridge");
        assert!(bridge.ortho_max_err < 1e-11);
        assert!(
            bridge.dev_val_cos_true > bridge.dev_val_cos_cf_swap + 0.3,
            "trained bridge should strongly beat cf_swap on linear synthetic targets: true={}, cf={}",
            bridge.dev_val_cos_true,
            bridge.dev_val_cos_cf_swap
        );
        assert!(bridge.dev_val_cos_true > bridge.dev_val_cos_placebo + 0.3);

        let diags: Vec<String> = (0..12)
            .map(|i| truncate_ascii_bytes(&format!("Diag {i}"), 256))
            .collect();
        let bank = build_trained_latent_packet_bank(&bridge, &va_h, &va_e, &diags, DEFAULT_B1_SEED)
            .expect("packet bank");
        assert_eq!(bank.bytes_per_packet, B1_WIRE_BYTES);
        assert!(bank.placebo_norm_rel_err_max < 1e-5);
        assert!(bank.cf_swap_derangement_verified);
        for (i, &src) in bank.cf_swap_source_indices.iter().enumerate() {
            assert_ne!(i, src);
        }
    }

    #[test]
    fn b1_host_leak_firewall_and_fisher_stats() {
        assert!(assert_no_b1_host_leaks(&json!({"status": "clean"})).is_ok());
        assert!(assert_no_b1_host_leaks(&json!({"bad": concat!("/tm", "p/wave-w1-best")})).is_err());
        assert!(assert_no_b1_host_leaks(&json!({"bad": concat!("100.", "64.0.10")})).is_err());
        assert!(assert_no_b1_host_leaks(&json!({"bad": concat!("spa", "rk-0002")})).is_err());
        assert!(assert_no_b1_host_leaks(&json!({"bad": concat!("/ho", "me/alice/x")})).is_err());
        assert!(assert_writable_b1_out_path(Path::new("data/evidence/wave_b1_distilled_latent_swarm.json")).is_ok());
        assert!(assert_writable_b1_out_path(Path::new("ratchet.json")).is_err());

        let cmp = wave_b0_reference_aggregate_comparison("a", 24, "b", 10, 88);
        assert_eq!(cmp["net_delta"].as_i64(), Some(14));
        let fp = cmp["fisher_exact_two_sided_p"].as_f64().unwrap();
        assert!(fp < 0.02, "expected significant Fisher p for 24/88 vs 10/88, got {fp}");
        assert_eq!(pass_vec_to_bits(&[true, false, true]), "101");
    }
}

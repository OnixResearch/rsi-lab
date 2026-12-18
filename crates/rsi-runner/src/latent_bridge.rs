//! Wave Z3: Strictly Default-Off Trained Compact Latent-Space Communication Bridge
//! (`64–256` Byte BF16 Continuous Latent Packets + Closed-Form FP64 Linear & Bilinear
//! `CommBridge`) on Live 24-Layer `RWKV7-G1j-1.5B` (BF16 CUDA via `swarm-cuda`).
//!
//! ## Scientific Hypothesis (Following Wave Z1 & Wave Z2)
//! - Wave Z1 (`latent-comms`) proved naive zero-shot `RWKV-7` state addition (`S_0 + ΔS_A + ΔS_B`)
//!   failed (`14/48` vs `13/48` solo, `19/48` English text) due to `+0.81` cross-agent state
//!   collinearity.
//! - Wave Z2 (`latent-comms --wave-z2`) proved subtracting neutral-template drift cut collinearity
//!   `+0.81 -> +0.44` and lifted `#163` blackboard `11 -> 15/48` (`p = 0.34` vs solo), establishing
//!   that **training-free** linear state surgery hits a ceiling because single-stream `RWKV-7` was
//!   never trained to decode fused latent states.
//! - **Wave Z3 (`latent-bridge`)** tests the exact next hypothesis: when Sender Agent(s) transmit a
//!   compact continuous BF16 latent packet `z_A ∈ R^{d_pkt}` (`d_pkt ∈ {32, 64, 128}` = **`64–256`
//!   bytes**, **ZERO text tokens sent!**) extracted from `RWKV7-G1j-1.5B`'s post-norm hidden state
//!   (`[h_last; h_mean]`), can a lightweight closed-form FP64 `CommBridge` (`optimizer_updates = 0`)
//!   fitted strictly on **100% disjoint DEV tasks (`N_dev_train = 192` + `N_dev_val = 24`)** decode
//!   the joint answer on Wave Z1/Z2's exact held-out `N_eval = 48` suite?
//!
//! ## 5 Fair Competing Arms (Exact Wave Z1/Z2 Held-Out `N = 48`, Zero Cross-Arm Memoization)
//! 1. `arm_no_comm_solo_bound`: Frozen `RWKV-7` answering from its own private doc (`0` B).
//! 2. `arm_z3_trained_solo_bridge_ablation`: Anti-gaming solo control — closed-form FP64 ridge
//!    bridge fitted strictly on receiver's own `h_B` (`0` B from sender).
//! 3. `arm_text_comm_baseline`: Frozen `RWKV-7` bounded English summary (`<= 32` tok/hop, `~96` B).
//! 4. `arm_z3_latent_bridge_linear`: Sender projects `h_A -> z_A ∈ R^{d_pkt}` BF16 (`64–256` B),
//!    receiver decodes `[h_B, z_A]` via strictly linear closed-form FP64 ridge (`0` text tokens).
//! 5. `arm_z3_latent_bridge_bilinear`: Sender transmits `z_A ∈ R^{d_pkt}` BF16 (`64–256` B),
//!    receiver decodes `[h_B, z_A, proj(h_B) ⊙ proj(z_A)]` via exact dual-kernel closed-form FP64
//!    bilinear SVD alignment + 3-hop `A ⊙ B` chaining (`0` text tokens, `optimizer_updates = 0`).
//!
//! ## Governance & Audit Invariants
//! - Strictly default-off (`--enable-experiment` required; otherwise exits `0` with
//!   `status = "disabled_default_off"`, `0` GPU calls, `0.0` alpha spent, zero writes).
//! - `optimizer_updates = 0`, `teacher_calls = 0`, `alpha_spent = 0.0`.
//! - Dual write-path firewall (`assert_writable_autonomous_loop_dir` +
//!   `assert_writable_skill_cache_dir`) on both `--root` and `--out`.
//! - 100% disjoint `dev_train` (`192`), `dev_val` (`24`), and held-out `eval` (`48`) verified on
//!   both `normalized_signature` AND all `P-*/T-*/S-*` entity IDs (`0` overlap).
//! - Exact Wave Z1/Z2 observability: senders see ONLY their own `private_doc`, NEVER receiver doc,
//!   query, options, or ground truth; receivers see ONLY their own `private_doc` + `query_suffix` +
//!   deserialized BF16 wire bytes; `SplitTaskTruth` is read strictly post-hoc on `eval`.
//! - Zero host-local absolute paths in serialized JSON artifacts.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::latent_comms::parse_choice_letter;
use crate::latent_comms::{
    DEFAULT_ANSWER_MAX_TOKENS, DEFAULT_DEV_PER_REGIME, DEFAULT_EVAL_PER_REGIME,
    DEFAULT_LATENT_COMMS_SEED, DEFAULT_TEXT_COMM_MAX_TOKENS, SHARED_SYSTEM_PREFIX, SplitTaskPublic,
    SplitTaskTruth, TaskRegime, bf16_to_f32, build_disjoint_dev_and_eval_splits, f32_to_bf16_rne,
    generate_split_tasks,
};
use crate::skill_cache::assert_writable_skill_cache_dir;
use anyhow::{Result, bail};
use rsi_compiler::linalg::{
    cholesky_factor_f64, cholesky_solve_f64, matmul_a_bt_f64, svd_thin_f64,
};
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentRwkv7G1jModel, SwarmGpuEngine};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

pub const LATENT_BRIDGE_FORMAT: &str = "rwkv-clm-latent-bridge/1";
pub const LATENT_BRIDGE_RESULTS_FILE: &str = "LATENT_BRIDGE_RESULTS.json";
pub const DEFAULT_LATENT_BRIDGE_ROOT: &str = "runs/latent-bridge/20261128-wave-z3-bridge";
pub const DEFAULT_DEV_TRAIN_PER_REGIME: usize = 64; // N_dev_train = 192
pub const DEFAULT_DEV_VAL_PER_REGIME: usize = 8; // N_dev_val = 24
pub const CANDIDATE_PACKET_DIMS: [usize; 3] = [32, 64, 128]; // 64 B, 128 B, 256 B BF16

// ---------------------------------------------------------------------------
// Configuration, Firewall & Disabled Report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentBridgeConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub dev_train_per_regime: usize,
    pub dev_val_per_regime: usize,
    pub eval_per_regime: usize,
    pub text_comm_max_tokens: usize,
    pub answer_max_tokens: usize,
}

impl Default for LatentBridgeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_LATENT_BRIDGE_ROOT),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_LATENT_COMMS_SEED,
            dev_train_per_regime: DEFAULT_DEV_TRAIN_PER_REGIME,
            dev_val_per_regime: DEFAULT_DEV_VAL_PER_REGIME,
            eval_per_regime: DEFAULT_EVAL_PER_REGIME,
            text_comm_max_tokens: DEFAULT_TEXT_COMM_MAX_TOKENS,
            answer_max_tokens: DEFAULT_ANSWER_MAX_TOKENS,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": LATENT_BRIDGE_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "gpu_calls": 0,
        "dev_train_tasks": 0,
        "dev_val_tasks": 0,
        "eval_tasks": 0,
        "message": "latent-bridge (Wave Z3) is strictly default-off; pass --enable-experiment to execute"
    }))
}

/// Dual write-path firewall on `--root` and `--out`.
pub fn assert_writable_latent_bridge_dir(path: &Path, label: &str) -> Result<()> {
    assert_writable_autonomous_loop_dir(path, label)?;
    assert_writable_skill_cache_dir(path, label)?;
    Ok(())
}

fn letter_from_idx(idx: usize) -> char {
    match idx {
        0 => 'A',
        1 => 'B',
        2 => 'C',
        3 => 'D',
        _ => unreachable!("option index out of 0..4"),
    }
}

fn idx_from_letter(letter: char) -> Result<usize> {
    match letter {
        'A' => Ok(0),
        'B' => Ok(1),
        'C' => Ok(2),
        'D' => Ok(3),
        other => bail!("unexpected choice letter '{other}'"),
    }
}

// ---------------------------------------------------------------------------
// Disjoint 3-Way Split Builder (Exact Wave Z1/Z2 Held-Out `N = 48` Parity!)
// ---------------------------------------------------------------------------

pub struct DisjointBridgeSplits {
    pub dev_train_pub: Vec<SplitTaskPublic>,
    pub dev_train_truth: Vec<SplitTaskTruth>,
    pub dev_val_pub: Vec<SplitTaskPublic>,
    pub dev_val_truth: Vec<SplitTaskTruth>,
    pub eval_pub: Vec<SplitTaskPublic>,
    pub eval_truth: Vec<SplitTaskTruth>,
    pub eval_suite_sha256: String,
    pub dev_train_entity_count: usize,
    pub dev_val_entity_count: usize,
    pub eval_entity_count: usize,
}

/// Extract every `P-<num>`, `T-<num>`, and `S-<num>` identifier from a split's tasks for strict
/// zero-overlap entity verification.
fn extract_split_entity_ids(tasks: &[SplitTaskPublic]) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    let scan = |text: &str, out: &mut BTreeSet<String>| {
        for raw in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
            if let Some(rest) = raw
                .strip_prefix("P-")
                .or_else(|| raw.strip_prefix("T-"))
                .or_else(|| raw.strip_prefix("S-"))
                && !rest.is_empty()
                && rest.chars().all(|c| c.is_ascii_digit())
            {
                out.insert(raw.to_string());
            }
        }
    };
    for t in tasks {
        for d in &t.private_docs {
            scan(d, &mut ids);
        }
        scan(&t.query_suffix, &mut ids);
    }
    ids
}

fn suite_signature_sha256(tasks: &[SplitTaskPublic]) -> String {
    let mut h = Sha256::new();
    for t in tasks {
        h.update(t.id.as_bytes());
        h.update(b"|");
        h.update(t.normalized_signature.as_bytes());
        h.update(b"\n");
    }
    format!("{:x}", h.finalize())
}

/// Build strictly disjoint `(dev_train, dev_val, eval)` splits where `eval` is BIT-FOR-BIT
/// IDENTICAL to Wave Z1/Z2's held-out suite (`DEFAULT_DEV_PER_REGIME + 64 = 68` offset).
pub fn build_disjoint_bridge_splits(
    seed: u64,
    dev_train_per_regime: usize,
    dev_val_per_regime: usize,
    eval_per_regime: usize,
) -> Result<DisjointBridgeSplits> {
    if dev_train_per_regime == 0 || dev_val_per_regime == 0 || eval_per_regime == 0 {
        bail!("dev_train_per_regime, dev_val_per_regime, and eval_per_regime must all be >= 1");
    }

    // 1. Exact Wave Z1/Z2 held-out `eval` suite (`id_offset = DEFAULT_DEV_PER_REGIME + 64 = 68`).
    let z12 = build_disjoint_dev_and_eval_splits(seed, DEFAULT_DEV_PER_REGIME, eval_per_regime)?;
    let eval_pub = z12.eval_pub;
    let eval_truth = z12.eval_truth;
    let eval_offset_start = DEFAULT_DEV_PER_REGIME + 64; // 68
    let eval_offset_end = eval_offset_start + eval_per_regime;

    // 2. Disjoint `dev_train`: fits cleanly in `0..64` (< 68) when `<= 64` so numeric ID lengths
    //    match `eval` (`P-100..544` vs `P-576..684`), or placed strictly above `eval` if larger.
    let dev_train_offset = if dev_train_per_regime <= eval_offset_start {
        0
    } else {
        eval_offset_end + 8
    };
    let dev_train_seed = seed ^ 0x5A31_F0E1_D2C3_B4A5;
    let (dev_train_pub, dev_train_truth) = generate_split_tasks(
        "dev_train",
        dev_train_seed,
        dev_train_per_regime,
        dev_train_offset,
    );

    // 3. Disjoint `dev_val`: placed strictly above BOTH `eval` and `dev_train`.
    let dev_val_offset = (eval_offset_end + 8).max(dev_train_offset + dev_train_per_regime + 8);
    let dev_val_seed = seed ^ 0x5A32_0F1E_2D3C_4B5A;
    let (dev_val_pub, dev_val_truth) =
        generate_split_tasks("dev_val", dev_val_seed, dev_val_per_regime, dev_val_offset);

    // 4. Hard zero-overlap verification on BOTH normalized signatures AND extracted entity IDs.
    let sigs_tr: BTreeSet<&str> = dev_train_pub
        .iter()
        .map(|t| t.normalized_signature.as_str())
        .collect();
    let sigs_va: BTreeSet<&str> = dev_val_pub
        .iter()
        .map(|t| t.normalized_signature.as_str())
        .collect();
    let sigs_ev: BTreeSet<&str> = eval_pub
        .iter()
        .map(|t| t.normalized_signature.as_str())
        .collect();

    let tr_ev_sig = sigs_tr.intersection(&sigs_ev).count();
    let va_ev_sig = sigs_va.intersection(&sigs_ev).count();
    let tr_va_sig = sigs_tr.intersection(&sigs_va).count();
    if tr_ev_sig > 0 || va_ev_sig > 0 || tr_va_sig > 0 {
        bail!(
            "split signature overlap detected: train-eval={tr_ev_sig}, val-eval={va_ev_sig}, train-val={tr_va_sig}"
        );
    }

    let ent_tr = extract_split_entity_ids(&dev_train_pub);
    let ent_va = extract_split_entity_ids(&dev_val_pub);
    let ent_ev = extract_split_entity_ids(&eval_pub);
    let tr_ev_ent = ent_tr.intersection(&ent_ev).count();
    let va_ev_ent = ent_va.intersection(&ent_ev).count();
    let tr_va_ent = ent_tr.intersection(&ent_va).count();
    if tr_ev_ent > 0 || va_ev_ent > 0 || tr_va_ent > 0 {
        bail!(
            "split entity-ID overlap detected: train-eval={tr_ev_ent}, val-eval={va_ev_ent}, train-val={tr_va_ent}"
        );
    }

    let eval_suite_sha256 = suite_signature_sha256(&eval_pub);
    Ok(DisjointBridgeSplits {
        dev_train_pub,
        dev_train_truth,
        dev_val_pub,
        dev_val_truth,
        eval_pub,
        eval_truth,
        eval_suite_sha256,
        dev_train_entity_count: ent_tr.len(),
        dev_val_entity_count: ent_va.len(),
        eval_entity_count: ent_ev.len(),
    })
}

// ---------------------------------------------------------------------------
// Compact BF16 Wire Packet (`2 * d_pkt` Bytes = 64 / 128 / 256 Bytes)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactLatentPacket {
    pub d_pkt: usize,
    pub payload_bf16: Vec<u16>,
}

impl CompactLatentPacket {
    pub fn from_f64_quantize(values: &[f64]) -> Result<(Self, f64)> {
        if values.is_empty() {
            bail!("CompactLatentPacket cannot be empty");
        }
        let mut payload_bf16 = Vec::with_capacity(values.len());
        let mut err_sq = 0.0_f64;
        let mut orig_sq = 0.0_f64;
        for &v in values {
            if !v.is_finite() {
                bail!("non-finite latent packet value: {v}");
            }
            let bits = f32_to_bf16_rne(v as f32);
            let recon = bf16_to_f32(bits) as f64;
            let diff = v - recon;
            err_sq += diff * diff;
            orig_sq += v * v;
            payload_bf16.push(bits);
        }
        let rel_l2 = if orig_sq > 1e-24 {
            (err_sq / orig_sq).sqrt()
        } else {
            0.0
        };
        Ok((
            Self {
                d_pkt: values.len(),
                payload_bf16,
            },
            rel_l2,
        ))
    }

    /// Exact raw wire payload bytes (`2 * d_pkt` little-endian BF16 values).
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.d_pkt * 2);
        for &bits in &self.payload_bf16 {
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    /// Reconstruct continuous FP64 vector strictly from raw BF16 wire bytes.
    pub fn decode_wire_bytes(bytes: &[u8], expected_d_pkt: usize) -> Result<Vec<f64>> {
        if bytes.len() != expected_d_pkt * 2 {
            bail!(
                "CompactLatentPacket wire byte mismatch: got {} bytes, expected {}",
                bytes.len(),
                expected_d_pkt * 2
            );
        }
        let mut out = Vec::with_capacity(expected_d_pkt);
        let (chunks, rem) = bytes.as_chunks::<2>();
        debug_assert!(rem.is_empty());
        for &chunk in chunks {
            let bits = u16::from_le_bytes(chunk);
            out.push(bf16_to_f32(bits) as f64);
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Engine Trait & Live 24-Layer `RWKV7-G1j-1.5B` CUDA Implementation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct AnswerDecodeOutcome {
    pub parsed_letter: Option<char>,
    pub choice_logit_letter: Option<char>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct ReceiverFeatureBundle {
    /// Post-norm `[h_last; h_mean]` (`2 * hidden_size`) over `query_suffix` after `own_doc`.
    pub h_query: Vec<f32>,
    /// Per-option post-norm `[h_last; h_mean]` (`[4][2 * hidden_size]`) probed non-mutatingly
    /// from the receiver's state after `own_doc + query_suffix`.
    pub h_options: [Vec<f32>; 4],
    /// Frozen `RWKV-7` choice logits `[A, B, C, D]` at decode step 0.
    pub base_choice_logits: [f32; 4],
    pub gpu_tokens: usize,
}

pub trait LatentBridgeEngine {
    fn backend_name(&self) -> &str;
    fn device_name(&self) -> &str;
    fn model_label(&self) -> &str;
    fn num_layers(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn feature_dim(&self) -> usize {
        2 * self.hidden_size()
    }
    fn tokenize(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;

    /// Fast GPU-resident greedy answer decode from concatenated token segments (exact Z1/Z2 parity).
    fn decode_answer_from_segments(
        &mut self,
        segments: &[&[u32]],
        max_answer_tokens: usize,
        choice_token_ids: &[Vec<u32>; 4],
    ) -> Result<AnswerDecodeOutcome>;

    /// Fast GPU-resident bounded English summary generation (exact Z1/Z2 parity).
    fn generate_bounded_text_from_segments(
        &mut self,
        segments: &[&[u32]],
        max_msg_tokens: usize,
    ) -> Result<(String, usize, usize)>;

    /// Extract sender hidden feature `[h_last; h_mean]` seeing ONLY `SHARED_SYSTEM_PREFIX` +
    /// sender's own `private_doc` (strict observability isolation!).
    fn extract_sender_feature(&mut self, private_doc: &str) -> Result<(Vec<f32>, usize)>;

    /// Extract receiver's own query hidden state, base choice logits, and per-option probes
    /// seeing ONLY `SHARED_SYSTEM_PREFIX` + `own_doc` + `query_suffix` + `options`.
    fn extract_receiver_bundle(
        &mut self,
        own_doc: &str,
        query_suffix: &str,
        options: &[String; 4],
        choice_token_ids: &[Vec<u32>; 4],
    ) -> Result<ReceiverFeatureBundle>;
}

fn choice_token_ids_for_bridge<E: LatentBridgeEngine + ?Sized>(engine: &E) -> [Vec<u32>; 4] {
    let letters = ["A", "B", "C", "D"];
    std::array::from_fn(|i| {
        let mut ids = Vec::new();
        for variant in [letters[i].to_string(), format!(" {}", letters[i])] {
            let enc = engine.tokenize(&variant);
            if enc.len() == 1 && !ids.contains(&enc[0]) {
                ids.push(enc[0]);
            }
        }
        ids
    })
}

#[cfg(feature = "cuda")]
fn extract_choice_logits_4(logits: &[f32], choice_token_ids: &[Vec<u32>; 4]) -> [f32; 4] {
    std::array::from_fn(|idx| {
        let mut best = f32::NEG_INFINITY;
        for &tok_id in &choice_token_ids[idx] {
            if let Some(&v) = logits.get(tok_id as usize)
                && v > best
            {
                best = v;
            }
        }
        if best.is_finite() { best } else { 0.0 }
    })
}

#[cfg(feature = "cuda")]
fn argmax_choice_letter(scores: &[f32; 4]) -> char {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in scores.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    letter_from_idx(best_idx)
}

fn argmax_choice_f64(scores: &[f64; 4]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (idx, &v) in scores.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

#[cfg(feature = "cuda")]
pub struct LiveRwkv7BridgeEngine {
    model: ResidentRwkv7G1jModel,
    tokenizer: RwkvTokenizer,
    device_name: String,
    model_label: String,
}

#[cfg(feature = "cuda")]
impl LiveRwkv7BridgeEngine {
    pub fn load(
        rwkv7_dir: &Path,
        max_layers: Option<usize>,
        require_cuda: bool,
    ) -> Result<Self> {
        let mode = if require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        };
        let engine = SwarmGpuEngine::new(mode)
            .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine for RWKV7-G1j-1.5B: {e}"))?;
        if require_cuda && !engine.is_cuda() {
            bail!("--require-cuda specified but CUDA device is unavailable");
        }
        let device_name = engine.device_name().to_string();
        let model_label = rwkv7_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("RWKV7-G1j-1.5B")
            .to_string();
        let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load G1j RwkvTokenizer: {e}"))?;
        let mut model =
            ResidentRwkv7G1jModel::load_safetensors_dir(&engine, rwkv7_dir, max_layers, None, 16.0)
                .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B weights: {e}"))?;
        model
            .load_lm_head(rwkv7_dir)
            .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B lm_head: {e}"))?;
        Ok(Self {
            model,
            tokenizer,
            device_name,
            model_label,
        })
    }
}

#[cfg(feature = "cuda")]
impl LatentBridgeEngine for LiveRwkv7BridgeEngine {
    fn backend_name(&self) -> &str {
        "rwkv7_g1j_1_5b_swarm_cuda_y3_resident"
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn model_label(&self) -> &str {
        &self.model_label
    }

    fn num_layers(&self) -> usize {
        self.model.config.num_hidden_layers
    }

    fn hidden_size(&self) -> usize {
        self.model.config.hidden_size
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        let bytes = self.tokenizer.decode_bytes(ids).unwrap_or_default();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn decode_answer_from_segments(
        &mut self,
        segments: &[&[u32]],
        max_answer_tokens: usize,
        choice_token_ids: &[Vec<u32>; 4],
    ) -> Result<AnswerDecodeOutcome> {
        let mut full_prompt = Vec::new();
        for seg in segments {
            full_prompt.extend_from_slice(seg);
        }
        if full_prompt.is_empty() {
            bail!("decode_answer_from_segments received 0 prompt tokens");
        }
        let prompt_tokens = full_prompt.len();
        let mut gpu_state = self
            .model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc_gpu_batch_state(1): {e}"))?;
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut gpu_state, 0, &full_prompt)
            .map_err(|e| anyhow::anyhow!("prefill_gpu_state_slot: {e}"))?;
        let c4 = extract_choice_logits_4(&logits, choice_token_ids);
        let choice_logit_letter = Some(argmax_choice_letter(&c4));

        let mut generated = Vec::with_capacity(max_answer_tokens);
        for _ in 0..max_answer_tokens {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = idx as u32;
                }
            }
            if best_id == 0 {
                break;
            }
            generated.push(best_id);
            let decoded = self.decode(&generated);
            if decoded.contains(')') || decoded.contains('\n') || decoded.contains("User:") {
                break;
            }
            if parse_choice_letter(&decoded).is_some() {
                break;
            }
            if generated.len() < max_answer_tokens {
                logits = self
                    .model
                    .forward_last_logits_gpu_step(&mut gpu_state, best_id)
                    .map_err(|e| anyhow::anyhow!("forward_last_logits_gpu_step: {e}"))?;
            }
        }
        let raw_completion = self.decode(&generated);
        let parsed_letter = parse_choice_letter(&raw_completion);
        Ok(AnswerDecodeOutcome {
            parsed_letter,
            choice_logit_letter,
            prompt_tokens,
            generated_tokens: generated.len(),
        })
    }

    fn generate_bounded_text_from_segments(
        &mut self,
        segments: &[&[u32]],
        max_msg_tokens: usize,
    ) -> Result<(String, usize, usize)> {
        let mut full_prompt = Vec::new();
        for seg in segments {
            full_prompt.extend_from_slice(seg);
        }
        if full_prompt.is_empty() {
            bail!("generate_bounded_text_from_segments received 0 prompt tokens");
        }
        let prompt_tokens = full_prompt.len();
        let mut gpu_state = self
            .model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc_gpu_batch_state(1): {e}"))?;
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut gpu_state, 0, &full_prompt)
            .map_err(|e| anyhow::anyhow!("prefill_gpu_state_slot: {e}"))?;

        let mut generated = Vec::with_capacity(max_msg_tokens);
        for _ in 0..max_msg_tokens {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = idx as u32;
                }
            }
            if best_id == 0 {
                break;
            }
            generated.push(best_id);
            let decoded = self.decode(&generated);
            if decoded.contains("\n\n") || decoded.contains("User:") {
                break;
            }
            if generated.len() < max_msg_tokens {
                logits = self
                    .model
                    .forward_last_logits_gpu_step(&mut gpu_state, best_id)
                    .map_err(|e| anyhow::anyhow!("forward_last_logits_gpu_step: {e}"))?;
            }
        }
        let mut msg = self.decode(&generated);
        for stop in ["\n\n", "User:"] {
            if let Some(pos) = msg.find(stop) {
                msg.truncate(pos);
            }
        }
        Ok((msg.trim().to_string(), prompt_tokens, generated.len()))
    }

    fn extract_sender_feature(&mut self, private_doc: &str) -> Result<(Vec<f32>, usize)> {
        let mut st = self.model.zero_state();
        let sys_ids = self.tokenize(SHARED_SYSTEM_PREFIX);
        self.model
            .ingest_tokens(&mut st, &sys_ids)
            .map_err(|e| anyhow::anyhow!("sender ingest system prefix: {e}"))?;
        let doc_ids = self.tokenize(private_doc);
        let feat = self
            .model
            .read_features(&st, &doc_ids)
            .map_err(|e| anyhow::anyhow!("sender read_features: {e}"))?;
        Ok((feat, sys_ids.len() + doc_ids.len()))
    }

    fn extract_receiver_bundle(
        &mut self,
        own_doc: &str,
        query_suffix: &str,
        options: &[String; 4],
        choice_token_ids: &[Vec<u32>; 4],
    ) -> Result<ReceiverFeatureBundle> {
        let mut st = self.model.zero_state();
        let sys_ids = self.tokenize(SHARED_SYSTEM_PREFIX);
        let own_ids = self.tokenize(own_doc);
        let q_ids = self.tokenize(query_suffix);
        self.model
            .ingest_tokens(&mut st, &sys_ids)
            .map_err(|e| anyhow::anyhow!("receiver ingest system prefix: {e}"))?;
        self.model
            .ingest_tokens(&mut st, &own_ids)
            .map_err(|e| anyhow::anyhow!("receiver ingest own_doc: {e}"))?;
        let h_query = self
            .model
            .read_features(&st, &q_ids)
            .map_err(|e| anyhow::anyhow!("receiver query read_features: {e}"))?;
        let logits = self
            .model
            .forward_last_logits_step(&mut st, &q_ids)
            .map_err(|e| anyhow::anyhow!("receiver query forward_last_logits_step: {e}"))?;
        let base_choice_logits = extract_choice_logits_4(&logits, choice_token_ids);

        let mut gpu_tokens = sys_ids.len() + own_ids.len() + 2 * q_ids.len();
        let mut h_opts_vec = Vec::with_capacity(4);
        for (c, opt) in options.iter().enumerate() {
            let probe = format!("{}) {}", letter_from_idx(c), opt);
            let p_ids = self.tokenize(&probe);
            let feat = self
                .model
                .read_features(&st, &p_ids)
                .map_err(|e| anyhow::anyhow!("receiver option {c} read_features: {e}"))?;
            gpu_tokens += p_ids.len();
            h_opts_vec.push(feat);
        }
        let h_options: [Vec<f32>; 4] = h_opts_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 4 option features"))?;
        Ok(ReceiverFeatureBundle {
            h_query,
            h_options,
            base_choice_logits,
            gpu_tokens,
        })
    }
}

// ---------------------------------------------------------------------------
// Closed-Form FP64 Linear Algebra & Rowspace Basis Helpers (`optimizer_updates = 0`)
// ---------------------------------------------------------------------------

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Orthonormalize rows `rows` (`k x d`) in-place via 2-pass Modified Gram-Schmidt, dropping
/// near-zero dependent rows.
fn orthonormalize_rows_f64(rows: &mut Vec<Vec<f64>>, tol: f64) {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    for mut v in rows.drain(..) {
        for _pass in 0..2 {
            for b in &basis {
                let d = dot_f64(&v, b);
                for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                    *vi -= d * bi;
                }
            }
        }
        let norm = dot_f64(&v, &v).sqrt();
        if norm > tol {
            let inv = 1.0 / norm;
            for vi in &mut v {
                *vi *= inv;
            }
            basis.push(v);
        }
    }
    *rows = basis;
}

/// Exact dual-Gram thin SVD rowspace basis for `X ∈ R^{n x d}` (`n <= d` fast path):
/// computes `G = X X^T ∈ R^{n x n}`, eigendecomposes `G` via `svd_thin_f64`, recovers exact
/// right singular rows `V^T ∈ R^{k x d}`, and re-orthonormalizes rows to machine precision.
pub fn fit_rowspace_basis_f64(rows: &[Vec<f64>], max_rank: usize) -> Result<Vec<Vec<f64>>> {
    let n = rows.len();
    if n == 0 || max_rank == 0 {
        return Ok(Vec::new());
    }
    let d = rows[0].len();
    if d == 0 {
        return Ok(Vec::new());
    }
    let mut x_flat = Vec::with_capacity(n * d);
    for r in rows {
        if r.len() != d {
            bail!("fit_rowspace_basis_f64: inconsistent row length");
        }
        x_flat.extend_from_slice(r);
    }
    let g = matmul_a_bt_f64(&x_flat, &x_flat, n, d, n);
    let svd = svd_thin_f64(&g, n, n)
        .map_err(|e| anyhow::anyhow!("fit_rowspace_basis_f64 svd_thin_f64({n}x{n}): {e}"))?;
    let max_s = svd.s.first().copied().unwrap_or(0.0);
    if max_s <= 1e-18 {
        return Ok(Vec::new());
    }
    let k = max_rank.min(svd.k).min(d);
    let cutoff = max_s * 1e-12;
    let mut basis_rows: Vec<Vec<f64>> = Vec::with_capacity(k);
    for j in 0..k {
        let lam = svd.s[j];
        if lam <= cutoff {
            break;
        }
        let inv_sigma = 1.0 / lam.sqrt();
        let mut v = vec![0.0_f64; d];
        for (i, row_i) in rows.iter().enumerate() {
            let u_ij = svd.u[i * svd.k + j] * inv_sigma;
            for (v_col, &r_col) in v.iter_mut().zip(row_i.iter()) {
                *v_col += u_ij * r_col;
            }
        }
        basis_rows.push(v);
    }
    orthonormalize_rows_f64(&mut basis_rows, 1e-10);
    if basis_rows.len() > max_rank {
        basis_rows.truncate(max_rank);
    }
    Ok(basis_rows)
}

fn project_with_basis(x: &[f64], basis_rows: &[Vec<f64>]) -> Vec<f64> {
    basis_rows.iter().map(|b| dot_f64(b, x)).collect()
}

/// Center a single task's 4 option features (`h_opt[c] - mean_c(h_opt)`) and scale by `1 / rms`.
fn center_option_features(h_options: &[Vec<f32>; 4], inv_rms: f64) -> [Vec<f64>; 4] {
    let d = h_options[0].len();
    let mut mean = vec![0.0_f64; d];
    for opt in h_options {
        for j in 0..d {
            mean[j] += 0.25 * (opt[j] as f64);
        }
    }
    std::array::from_fn(|c| {
        let opt = &h_options[c];
        (0..d).map(|j| ((opt[j] as f64) - mean[j]) * inv_rms).collect()
    })
}

fn center_logits_4(logits: &[f32; 4]) -> [f64; 4] {
    let mean = 0.25 * logits.iter().map(|&v| v as f64).sum::<f64>();
    std::array::from_fn(|c| (logits[c] as f64) - mean)
}

/// Compute global mean and RMS scale over a set of raw FP32 feature vectors (strictly `dev_train`).
fn fit_mean_and_rms(vecs: &[&[f32]]) -> (Vec<f64>, f64) {
    if vecs.is_empty() {
        return (Vec::new(), 1.0);
    }
    let d = vecs[0].len();
    let n = vecs.len() as f64;
    let mut mean = vec![0.0_f64; d];
    for v in vecs {
        for j in 0..d {
            mean[j] += (v[j] as f64) / n;
        }
    }
    let mut sq_sum = 0.0_f64;
    for v in vecs {
        for j in 0..d {
            let diff = (v[j] as f64) - mean[j];
            sq_sum += diff * diff;
        }
    }
    let rms = (sq_sum / (n * (d.max(1) as f64))).sqrt().max(1e-6);
    (mean, rms)
}

fn center_and_scale(vec: &[f32], mean: &[f64], rms: f64) -> Vec<f64> {
    let inv = 1.0 / rms.max(1e-6);
    vec.iter()
        .zip(mean.iter())
        .map(|(&x, &m)| ((x as f64) - m) * inv)
        .collect()
}

/// Exact primal FP64 ridge solve: `min_w ||X w - y||^2 + lambda ||w||^2` via Cholesky.
fn solve_primal_ridge_f64(x_rows: &[Vec<f64>], y: &[f64], lambda: f64) -> Result<Vec<f64>> {
    let n = x_rows.len();
    if n == 0 {
        bail!("solve_primal_ridge_f64: empty dataset");
    }
    let p = x_rows[0].len();
    let mut a = vec![0.0_f64; p * p];
    let mut rhs = vec![0.0_f64; p];
    for (row, &yi) in x_rows.iter().zip(y.iter()) {
        for i in 0..p {
            let ri = row[i];
            rhs[i] += ri * yi;
            let a_row = &mut a[i * p..(i + 1) * p];
            for j in i..p {
                a_row[j] += ri * row[j];
            }
        }
    }
    for i in 0..p {
        a[i * p + i] += lambda.max(1e-9);
        for j in 0..i {
            a[i * p + j] = a[j * p + i];
        }
    }
    let chol = cholesky_factor_f64(&a, p)
        .map_err(|e| anyhow::anyhow!("solve_primal_ridge_f64 cholesky({p}x{p}): {e}"))?;
    cholesky_solve_f64(&chol, p, &rhs, 1)
        .map_err(|e| anyhow::anyhow!("solve_primal_ridge_f64 cholesky_solve: {e}"))
}

/// Exact dual (Woodbury) FP64 ridge solve for `K = X X^T`: solves `(K + lambda I) alpha = y`.
fn solve_dual_kernel_f64(k_mat: &[f64], n: usize, y: &[f64], diag_reg: f64) -> Result<Vec<f64>> {
    let mut a = k_mat.to_vec();
    for i in 0..n {
        a[i * n + i] += diag_reg.max(1e-9);
    }
    let chol = cholesky_factor_f64(&a, n)
        .map_err(|e| anyhow::anyhow!("solve_dual_kernel_f64 cholesky({n}x{n}): {e}"))?;
    cholesky_solve_f64(&chol, n, y, 1)
        .map_err(|e| anyhow::anyhow!("solve_dual_kernel_f64 cholesky_solve: {e}"))
}

// ---------------------------------------------------------------------------
// Extracted Task Feature Container (DEV & EVAL)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TaskExtractedFeatures {
    /// Sender raw `[h_last; h_mean]` features (`len == 1` for R1/R2, `len == 2` for R3).
    sender_feats: Vec<Vec<f32>>,
    receiver: ReceiverFeatureBundle,
    sender_gpu_tokens: usize,
    wall_ms: f64,
}

fn extract_task_features_fresh<E: LatentBridgeEngine + ?Sized>(
    engine: &mut E,
    task: &SplitTaskPublic,
    choice_token_ids: &[Vec<u32>; 4],
    include_senders: bool,
) -> Result<TaskExtractedFeatures> {
    let t0 = Instant::now();
    let n_agents = task.private_docs.len();
    if n_agents < 2 {
        bail!("task {} has fewer than 2 agents", task.id);
    }
    let mut sender_feats = Vec::new();
    let mut sender_gpu_tokens = 0usize;
    if include_senders {
        sender_feats.reserve(n_agents - 1);
        for doc in &task.private_docs[..n_agents - 1] {
            let (feat, toks) = engine.extract_sender_feature(doc)?;
            sender_feats.push(feat);
            sender_gpu_tokens += toks;
        }
    }
    let own_doc = task.private_docs.last().unwrap();
    let receiver = engine.extract_receiver_bundle(
        own_doc,
        &task.query_suffix,
        &task.options,
        choice_token_ids,
    )?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok(TaskExtractedFeatures {
        sender_feats,
        receiver,
        sender_gpu_tokens,
        wall_ms,
    })
}

// ---------------------------------------------------------------------------
// Precomputed DEV Receiver/Sender Feature Bases (`dev_train` Only!)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SharedFeatureSpace {
    opt_rms: f64,
    opt_basis: Vec<Vec<f64>>, // max 128 x D
    query_mean: Vec<f64>,
    query_rms: f64,
    query_basis: Vec<Vec<f64>>, // max 128 x D
    slot1_mean: Vec<f64>,
    slot1_rms: f64,
    slot1_full_basis: Vec<Vec<f64>>, // lossless rowspace on dev_train (<= N_train x D)
    slot2_mean: Vec<f64>,
    slot2_rms: f64,
    slot2_full_basis: Vec<Vec<f64>>, // lossless rowspace on R3 dev_train (<= N_r3 x D)
    feature_dim: usize,
}

impl SharedFeatureSpace {
    fn fit_on_dev_train(dev_train: &[TaskExtractedFeatures]) -> Result<Self> {
        let feature_dim = dev_train[0].receiver.h_query.len();

        // 1. Within-task centered receiver option RMS & basis (using first 3 options per task since
        //    sum_{c=0..4} tilde_h_c = 0 exactly — exact same rowspace, 25% smaller Gram!).
        let mut opt_sq_sum = 0.0_f64;
        let mut opt_elem_count = 0usize;
        let mut raw_centered_opts: Vec<[Vec<f64>; 4]> = Vec::with_capacity(dev_train.len());
        for t in dev_train {
            let centered = center_option_features(&t.receiver.h_options, 1.0);
            for opt in &centered {
                for &v in opt {
                    opt_sq_sum += v * v;
                }
                opt_elem_count += opt.len();
            }
            raw_centered_opts.push(centered);
        }
        let opt_rms = (opt_sq_sum / (opt_elem_count.max(1) as f64))
            .sqrt()
            .max(1e-6);
        let inv_opt_rms = 1.0 / opt_rms;
        let mut opt_rows_for_svd = Vec::with_capacity(dev_train.len() * 3);
        for opts in &raw_centered_opts {
            for opt in opts.iter().take(3) {
                opt_rows_for_svd.push(opt.iter().map(|&v| v * inv_opt_rms).collect());
            }
        }
        let opt_basis = fit_rowspace_basis_f64(&opt_rows_for_svd, 128)?;

        // 2. Receiver query hidden state mean/RMS/basis.
        let query_refs: Vec<&[f32]> = dev_train
            .iter()
            .map(|t| t.receiver.h_query.as_slice())
            .collect();
        let (query_mean, query_rms) = fit_mean_and_rms(&query_refs);
        let query_centered: Vec<Vec<f64>> = query_refs
            .iter()
            .map(|v| center_and_scale(v, &query_mean, query_rms))
            .collect();
        let query_basis = fit_rowspace_basis_f64(&query_centered, 128)?;

        // 3. Sender slot 1 (Agent A across all tasks).
        let slot1_refs: Vec<&[f32]> = dev_train
            .iter()
            .filter_map(|t| t.sender_feats.first().map(|v| v.as_slice()))
            .collect();
        let (slot1_mean, slot1_rms) = fit_mean_and_rms(&slot1_refs);
        let slot1_centered: Vec<Vec<f64>> = slot1_refs
            .iter()
            .map(|v| center_and_scale(v, &slot1_mean, slot1_rms))
            .collect();
        let slot1_full_basis = fit_rowspace_basis_f64(&slot1_centered, slot1_centered.len())?;

        // 4. Sender slot 2 (Agent B in 3-agent R3 tasks).
        let slot2_refs: Vec<&[f32]> = dev_train
            .iter()
            .filter_map(|t| t.sender_feats.get(1).map(|v| v.as_slice()))
            .collect();
        let (slot2_mean, slot2_rms, slot2_full_basis) = if slot2_refs.is_empty() {
            (vec![0.0_f64; feature_dim], 1.0, Vec::new())
        } else {
            let (m, r) = fit_mean_and_rms(&slot2_refs);
            let c: Vec<Vec<f64>> = slot2_refs
                .iter()
                .map(|v| center_and_scale(v, &m, r))
                .collect();
            let b = fit_rowspace_basis_f64(&c, c.len())?;
            (m, r, b)
        };

        Ok(Self {
            opt_rms,
            opt_basis,
            query_mean,
            query_rms,
            query_basis,
            slot1_mean,
            slot1_rms,
            slot1_full_basis,
            slot2_mean,
            slot2_rms,
            slot2_full_basis,
            feature_dim,
        })
    }

    fn option_coords(&self, h_options: &[Vec<f32>; 4], d_u: usize) -> [Vec<f64>; 4] {
        let k = d_u.min(self.opt_basis.len());
        let basis = &self.opt_basis[..k];
        let centered = center_option_features(h_options, 1.0 / self.opt_rms);
        std::array::from_fn(|c| project_with_basis(&centered[c], basis))
    }

    fn query_coords(&self, h_query: &[f32], d_q: usize) -> Vec<f64> {
        let k = d_q.min(self.query_basis.len());
        let centered = center_and_scale(h_query, &self.query_mean, self.query_rms);
        project_with_basis(&centered, &self.query_basis[..k])
    }
}

// ---------------------------------------------------------------------------
// Arm 2: Trained Solo-Only Bridge (`0` Bytes from Sender — Anti-Gaming Control)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TrainedSoloBridge {
    d_u: usize,
    lambda: f64,
    w_u: Vec<f64>,
    w_logit: f64,
}

impl TrainedSoloBridge {
    fn fit(
        space: &SharedFeatureSpace,
        dev_train: &[TaskExtractedFeatures],
        dev_train_targets: &[usize],
        d_u: usize,
        lambda: f64,
    ) -> Result<Self> {
        let k = d_u.min(space.opt_basis.len());
        let mut x_rows = Vec::with_capacity(dev_train.len() * 4);
        let mut y = Vec::with_capacity(dev_train.len() * 4);
        for (task_feat, &target) in dev_train.iter().zip(dev_train_targets.iter()) {
            let u = space.option_coords(&task_feat.receiver.h_options, k);
            let l = center_logits_4(&task_feat.receiver.base_choice_logits);
            for c in 0..4 {
                let mut row = Vec::with_capacity(k + 1);
                row.extend_from_slice(&u[c]);
                row.push(l[c]);
                x_rows.push(row);
                y.push(if c == target { 1.0 } else { -1.0 / 3.0 });
            }
        }
        let w = solve_primal_ridge_f64(&x_rows, &y, lambda)?;
        Ok(Self {
            d_u: k,
            lambda,
            w_u: w[..k].to_vec(),
            w_logit: w[k],
        })
    }

    fn score_options(&self, space: &SharedFeatureSpace, recv: &ReceiverFeatureBundle) -> [f64; 4] {
        let u = space.option_coords(&recv.h_options, self.d_u);
        let l = center_logits_4(&recv.base_choice_logits);
        std::array::from_fn(|c| dot_f64(&self.w_u, &u[c]) + self.w_logit * l[c])
    }
}

// ---------------------------------------------------------------------------
// Sender Packet Encoder (`PCA` vs `SupervisedSvd` Bilinear Residual Bottleneck)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SenderEncoderMode {
    Pca,
    SupervisedSvd,
}

impl SenderEncoderMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            SenderEncoderMode::Pca => "pca",
            SenderEncoderMode::SupervisedSvd => "supervised_svd",
        }
    }
}

#[derive(Debug, Clone)]
struct SenderPacketEncoder {
    d_pkt: usize,
    mode: SenderEncoderMode,
    /// `slot1_proj`: `[d_pkt][feature_dim]` frozen encoder matrix for Agent A.
    slot1_proj: Vec<Vec<f64>>,
    /// `slot2_proj`: `[d_pkt][feature_dim]` frozen encoder matrix for Agent B (in 3-agent R3).
    slot2_proj: Vec<Vec<f64>>,
}

impl SenderPacketEncoder {
    fn fit(
        space: &SharedFeatureSpace,
        dev_train: &[TaskExtractedFeatures],
        dev_train_targets: &[usize],
        solo_ref: &TrainedSoloBridge,
        d_pkt: usize,
        mode: SenderEncoderMode,
    ) -> Result<Self> {
        let pad_to_d_pkt =
            |mut rows: Vec<Vec<f64>>, fallback_basis: &[Vec<f64>], dim: usize| -> Vec<Vec<f64>> {
                for b in fallback_basis {
                    if rows.len() >= d_pkt {
                        break;
                    }
                    rows.push(b.clone());
                    orthonormalize_rows_f64(&mut rows, 1e-10);
                }
                while rows.len() < d_pkt {
                    rows.push(vec![0.0_f64; dim]);
                }
                rows.truncate(d_pkt);
                rows
            };

        if mode == SenderEncoderMode::Pca {
            let s1 = pad_to_d_pkt(
                space
                    .slot1_full_basis
                    .iter()
                    .take(d_pkt)
                    .cloned()
                    .collect(),
                &space.slot1_full_basis,
                space.feature_dim,
            );
            let s2 = pad_to_d_pkt(
                space
                    .slot2_full_basis
                    .iter()
                    .take(d_pkt)
                    .cloned()
                    .collect(),
                &space.slot2_full_basis,
                space.feature_dim,
            );
            return Ok(Self {
                d_pkt,
                mode,
                slot1_proj: s1,
                slot2_proj: s2,
            });
        }

        // Supervised Bilinear-SVD encoder: dedicate the `d_pkt` BF16 floats strictly to directions
        // with maximum bilinear cross-covariance against the solo residual `r_{i,c} = y - s_solo`.
        let d_u = solo_ref.d_u;
        let slot1_proj = fit_supervised_slot_encoder(
            space,
            dev_train,
            dev_train_targets,
            solo_ref,
            d_u,
            0,
            &space.slot1_mean,
            space.slot1_rms,
            &space.slot1_full_basis,
            d_pkt,
        )?;
        let slot1_proj = pad_to_d_pkt(slot1_proj, &space.slot1_full_basis, space.feature_dim);

        let slot2_proj = if space.slot2_full_basis.is_empty() {
            vec![vec![0.0_f64; space.feature_dim]; d_pkt]
        } else {
            let raw = fit_supervised_slot_encoder(
                space,
                dev_train,
                dev_train_targets,
                solo_ref,
                d_u,
                1,
                &space.slot2_mean,
                space.slot2_rms,
                &space.slot2_full_basis,
                d_pkt,
            )?;
            pad_to_d_pkt(raw, &space.slot2_full_basis, space.feature_dim)
        };

        Ok(Self {
            d_pkt,
            mode,
            slot1_proj,
            slot2_proj,
        })
    }

    /// Encode one sender's private feature into a quantized BF16 wire packet (`2 * d_pkt` bytes).
    fn encode_slot_to_wire(
        &self,
        space: &SharedFeatureSpace,
        slot_idx: usize,
        sender_feat: &[f32],
    ) -> Result<(Vec<u8>, f64)> {
        let (mean, rms, proj) = if slot_idx == 0 {
            (&space.slot1_mean, space.slot1_rms, &self.slot1_proj)
        } else {
            (&space.slot2_mean, space.slot2_rms, &self.slot2_proj)
        };
        let centered = center_and_scale(sender_feat, mean, rms);
        let z_f64 = project_with_basis(&centered, proj);
        let (pkt, rel_err) = CompactLatentPacket::from_f64_quantize(&z_f64)?;
        Ok((pkt.to_wire_bytes(), rel_err))
    }

    /// Encode all senders of a task into raw BF16 wire packets, then strictly deserialize ONLY
    /// from the wire bytes (proving 100% genuine BF16 wire round-trip!).
    fn transmit_task_packets(
        &self,
        space: &SharedFeatureSpace,
        sender_feats: &[Vec<f32>],
    ) -> Result<(Vec<f64>, Vec<f64>, usize, f64)> {
        let mut total_bytes = 0usize;
        let mut err_sum = 0.0_f64;
        let mut err_n = 0usize;

        let z1 = if let Some(f0) = sender_feats.first() {
            let (wire, err) = self.encode_slot_to_wire(space, 0, f0)?;
            total_bytes += wire.len();
            err_sum += err;
            err_n += 1;
            CompactLatentPacket::decode_wire_bytes(&wire, self.d_pkt)?
        } else {
            vec![0.0_f64; self.d_pkt]
        };

        let z2 = if let Some(f1) = sender_feats.get(1) {
            let (wire, err) = self.encode_slot_to_wire(space, 1, f1)?;
            total_bytes += wire.len();
            err_sum += err;
            err_n += 1;
            CompactLatentPacket::decode_wire_bytes(&wire, self.d_pkt)?
        } else {
            vec![0.0_f64; self.d_pkt]
        };

        let mean_err = if err_n > 0 {
            err_sum / (err_n as f64)
        } else {
            0.0
        };
        Ok((z1, z2, total_bytes, mean_err))
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_supervised_slot_encoder(
    space: &SharedFeatureSpace,
    dev_train: &[TaskExtractedFeatures],
    dev_train_targets: &[usize],
    solo_ref: &TrainedSoloBridge,
    d_u: usize,
    slot_idx: usize,
    slot_mean: &[f64],
    slot_rms: f64,
    slot_full_basis: &[Vec<f64>],
    d_pkt: usize,
) -> Result<Vec<Vec<f64>>> {
    let r_s = slot_full_basis.len();
    if r_s == 0 {
        return Ok(Vec::new());
    }
    let mut active_indices = Vec::new();
    for (idx, t) in dev_train.iter().enumerate() {
        if t.sender_feats.len() > slot_idx {
            active_indices.push(idx);
        }
    }
    if active_indices.is_empty() {
        return Ok(Vec::new());
    }
    let m_tasks = active_indices.len();
    let n_obs = m_tasks * 4;
    let mut u_all: Vec<Vec<f64>> = Vec::with_capacity(n_obs);
    let mut q_all: Vec<Vec<f64>> = Vec::with_capacity(m_tasks);
    let mut res_y: Vec<f64> = Vec::with_capacity(n_obs);

    for &idx in &active_indices {
        let t = &dev_train[idx];
        let u = space.option_coords(&t.receiver.h_options, d_u);
        let s_solo = solo_ref.score_options(space, &t.receiver);
        let centered_s = center_and_scale(&t.sender_feats[slot_idx], slot_mean, slot_rms);
        let q = project_with_basis(&centered_s, slot_full_basis);
        q_all.push(q);
        for c in 0..4 {
            u_all.push(u[c].clone());
            let y_val = if c == dev_train_targets[idx] {
                1.0
            } else {
                -1.0 / 3.0
            };
            res_y.push(y_val - s_solo[c]);
        }
    }

    // Build exact dual bilinear Gram matrix K[(i,c),(j,c')] = (u_{i,c}^T u_{j,c'}) * (q_i^T q_j).
    let mut q_gram = vec![0.0_f64; m_tasks * m_tasks];
    for i in 0..m_tasks {
        for j in i..m_tasks {
            let v = dot_f64(&q_all[i], &q_all[j]);
            q_gram[i * m_tasks + j] = v;
            q_gram[j * m_tasks + i] = v;
        }
    }
    let mut k_mat = vec![0.0_f64; n_obs * n_obs];
    for a in 0..n_obs {
        let ti = a / 4;
        for b in a..n_obs {
            let tj = b / 4;
            let v = dot_f64(&u_all[a], &u_all[b]) * q_gram[ti * m_tasks + tj];
            k_mat[a * n_obs + b] = v;
            k_mat[b * n_obs + a] = v;
        }
    }
    let alpha = solve_dual_kernel_f64(&k_mat, n_obs, &res_y, 10.0)?;

    // Reconstruct exact bilinear matrix M = sum_{a} alpha_a * u_a * q_{task(a)}^T (`d_u x r_s`).
    let mut m_mat = vec![0.0_f64; d_u * r_s];
    for (a, &al) in alpha.iter().enumerate() {
        let u_a = &u_all[a];
        let q_a = &q_all[a / 4];
        for r in 0..d_u {
            let scale = al * u_a[r];
            let row = &mut m_mat[r * r_s..(r + 1) * r_s];
            for c in 0..r_s {
                row[c] += scale * q_a[c];
            }
        }
    }

    let svd = svd_thin_f64(&m_mat, d_u, r_s)
        .map_err(|e| anyhow::anyhow!("supervised encoder svd_thin_f64({d_u}x{r_s}): {e}"))?;
    let take_k = d_pkt.min(svd.k);
    let mut proj_rows = Vec::with_capacity(take_k);
    for j in 0..take_k {
        if svd.s[j] <= 1e-12 {
            break;
        }
        // Compose vt[j, :] (`r_s`) with `slot_full_basis` (`r_s x feature_dim`).
        let mut row = vec![0.0_f64; space.feature_dim];
        for (b_idx, b_vec) in slot_full_basis.iter().enumerate().take(r_s) {
            let coeff = svd.vt[j * r_s + b_idx];
            for (dst, &src) in row.iter_mut().zip(b_vec.iter()) {
                *dst += coeff * src;
            }
        }
        proj_rows.push(row);
    }
    orthonormalize_rows_f64(&mut proj_rows, 1e-10);
    Ok(proj_rows)
}

// ---------------------------------------------------------------------------
// Arm 4: Linear Latent Bridge (`[h_B, z_A]` — ZERO Multiplicative Interaction)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct LinearLatentBridge {
    d_u: usize,
    d_q: usize,
    lambda: f64,
    encoder: SenderPacketEncoder,
    w_u: Vec<f64>,
    w_logit: f64,
    /// Per-option linear additive weights on `[q_B, z_1, z_2, 1.0]` (`[4][d_q + 2*d_pkt + 1]`).
    w_add: [Vec<f64>; 4],
}

impl LinearLatentBridge {
    fn fit(
        space: &SharedFeatureSpace,
        dev_train: &[TaskExtractedFeatures],
        dev_train_targets: &[usize],
        encoder: SenderPacketEncoder,
        d_u: usize,
        d_q: usize,
        lambda: f64,
    ) -> Result<Self> {
        let k_u = d_u.min(space.opt_basis.len());
        let k_q = d_q.min(space.query_basis.len());
        let d_pkt = encoder.d_pkt;
        let add_dim = k_q + 2 * d_pkt + 1;
        let n_obs = dev_train.len() * 4;

        let mut u_rows = Vec::with_capacity(n_obs);
        let mut l_rows = Vec::with_capacity(n_obs);
        let mut add_rows: Vec<Vec<f64>> = Vec::with_capacity(dev_train.len());
        let mut y = Vec::with_capacity(n_obs);

        for (t, &target) in dev_train.iter().zip(dev_train_targets.iter()) {
            let u = space.option_coords(&t.receiver.h_options, k_u);
            let l = center_logits_4(&t.receiver.base_choice_logits);
            let q = space.query_coords(&t.receiver.h_query, k_q);
            let (z1, z2, _, _) = encoder.transmit_task_packets(space, &t.sender_feats)?;
            let mut add = Vec::with_capacity(add_dim);
            add.extend_from_slice(&q);
            add.extend_from_slice(&z1);
            add.extend_from_slice(&z2);
            add.push(1.0);
            add_rows.push(add);
            for c in 0..4 {
                u_rows.push(u[c].clone());
                l_rows.push(l[c]);
                y.push(if c == target { 1.0 } else { -1.0 / 3.0 });
            }
        }

        // Exact dual-kernel linear ridge on `[u_c, l_c, one_hot(c) ⊗ add_i]`:
        // K[(i,c),(j,c')] = u_{i,c}^T u_{j,c'} + l_{i,c} l_{j,c'} + 1_{c == c'} * (add_i^T add_j)
        let n_tasks = dev_train.len();
        let mut add_gram = vec![0.0_f64; n_tasks * n_tasks];
        for i in 0..n_tasks {
            for j in i..n_tasks {
                let v = dot_f64(&add_rows[i], &add_rows[j]);
                add_gram[i * n_tasks + j] = v;
                add_gram[j * n_tasks + i] = v;
            }
        }
        let mut k_mat = vec![0.0_f64; n_obs * n_obs];
        for a in 0..n_obs {
            let ti = a / 4;
            let ca = a % 4;
            for b in a..n_obs {
                let tj = b / 4;
                let cb = b % 4;
                let mut v = dot_f64(&u_rows[a], &u_rows[b]) + l_rows[a] * l_rows[b];
                if ca == cb {
                    v += add_gram[ti * n_tasks + tj];
                }
                k_mat[a * n_obs + b] = v;
                k_mat[b * n_obs + a] = v;
            }
        }
        let alpha = solve_dual_kernel_f64(&k_mat, n_obs, &y, lambda)?;

        let mut w_u = vec![0.0_f64; k_u];
        let mut w_logit = 0.0_f64;
        let mut w_add: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0_f64; add_dim]);
        for (a, &al) in alpha.iter().enumerate() {
            let ti = a / 4;
            let ca = a % 4;
            for j in 0..k_u {
                w_u[j] += al * u_rows[a][j];
            }
            w_logit += al * l_rows[a];
            let add_v = &add_rows[ti];
            for j in 0..add_dim {
                w_add[ca][j] += al * add_v[j];
            }
        }

        Ok(Self {
            d_u: k_u,
            d_q: k_q,
            lambda,
            encoder,
            w_u,
            w_logit,
            w_add,
        })
    }

    fn score_from_wire(
        &self,
        space: &SharedFeatureSpace,
        recv: &ReceiverFeatureBundle,
        z1_wire: &[f64],
        z2_wire: &[f64],
    ) -> [f64; 4] {
        let u = space.option_coords(&recv.h_options, self.d_u);
        let l = center_logits_4(&recv.base_choice_logits);
        let q = space.query_coords(&recv.h_query, self.d_q);
        let mut add = Vec::with_capacity(self.d_q + 2 * self.encoder.d_pkt + 1);
        add.extend_from_slice(&q);
        add.extend_from_slice(z1_wire);
        add.extend_from_slice(z2_wire);
        add.push(1.0);
        std::array::from_fn(|c| {
            dot_f64(&self.w_u, &u[c]) + self.w_logit * l[c] + dot_f64(&self.w_add[c], &add)
        })
    }
}

// ---------------------------------------------------------------------------
// Arm 5: Bilinear Latent Bridge (`[h_B, z_A, proj(h_B) ⊙ proj(z_A)]` + 3-Hop Chain)
// ---------------------------------------------------------------------------

/// Factorized bilinear interaction term `sum_k (P_recv u)_k * (P_send z)_k`.
#[derive(Debug, Clone)]
struct BilinearFactor {
    rank: usize,
    /// `[rank][d_u]`
    p_recv: Vec<Vec<f64>>,
    /// `[rank][d_z]`
    p_send: Vec<Vec<f64>>,
}

impl BilinearFactor {
    fn from_matrix_svd(m_mat: &[f64], d_u: usize, d_z: usize, max_rank: usize) -> Result<Self> {
        if d_u == 0 || d_z == 0 || max_rank == 0 {
            return Ok(Self {
                rank: 0,
                p_recv: Vec::new(),
                p_send: Vec::new(),
            });
        }
        let norm_sq: f64 = m_mat.iter().map(|&x| x * x).sum();
        if norm_sq <= 1e-24 {
            return Ok(Self {
                rank: 0,
                p_recv: Vec::new(),
                p_send: Vec::new(),
            });
        }
        let svd = svd_thin_f64(m_mat, d_u, d_z)
            .map_err(|e| anyhow::anyhow!("BilinearFactor svd_thin_f64({d_u}x{d_z}): {e}"))?;
        let r = max_rank.min(svd.k);
        let mut p_recv = Vec::with_capacity(r);
        let mut p_send = Vec::with_capacity(r);
        for j in 0..r {
            let s = svd.s[j];
            if s <= 1e-12 {
                break;
            }
            let root_s = s.sqrt();
            let pr: Vec<f64> = (0..d_u)
                .map(|row| root_s * svd.u[row * svd.k + j])
                .collect();
            let ps: Vec<f64> = (0..d_z)
                .map(|col| root_s * svd.vt[j * d_z + col])
                .collect();
            p_recv.push(pr);
            p_send.push(ps);
        }
        Ok(Self {
            rank: p_recv.len(),
            p_recv,
            p_send,
        })
    }

    /// Evaluate exact Hadamard multiplicative interaction `1^T ((P_recv u) ⊙ (P_send z))`.
    fn score(&self, u: &[f64], z: &[f64]) -> f64 {
        let mut acc = 0.0_f64;
        for j in 0..self.rank {
            acc += dot_f64(&self.p_recv[j], u) * dot_f64(&self.p_send[j], z);
        }
        acc
    }
}

/// Cross-alignment for 3-hop `A -> B -> C` multiplicative chaining `z_chain = (Q_1 z_A) ⊙ (Q_2 z_B)`.
#[derive(Debug, Clone)]
struct ThreeHopChainAlign {
    dim: usize,
    q1: Vec<Vec<f64>>, // `[dim][d_pkt]`
    q2: Vec<Vec<f64>>, // `[dim][d_pkt]`
}

impl ThreeHopChainAlign {
    fn fit_on_r3_packets(z1_list: &[Vec<f64>], z2_list: &[Vec<f64>], d_pkt: usize) -> Result<Self> {
        let mut cross = vec![0.0_f64; d_pkt * d_pkt];
        let mut active = 0usize;
        for (z1, z2) in z1_list.iter().zip(z2_list.iter()) {
            let n2: f64 = z2.iter().map(|&v| v * v).sum();
            if n2 <= 1e-18 {
                continue;
            }
            active += 1;
            for i in 0..d_pkt {
                let zi = z1[i];
                let row = &mut cross[i * d_pkt..(i + 1) * d_pkt];
                for j in 0..d_pkt {
                    row[j] += zi * z2[j];
                }
            }
        }
        if active == 0 {
            return Ok(Self {
                dim: 0,
                q1: Vec::new(),
                q2: Vec::new(),
            });
        }
        let svd = svd_thin_f64(&cross, d_pkt, d_pkt)
            .map_err(|e| anyhow::anyhow!("ThreeHopChainAlign svd({d_pkt}x{d_pkt}): {e}"))?;
        let dim = d_pkt.min(svd.k).min(32);
        let mut q1 = Vec::with_capacity(dim);
        let mut q2 = Vec::with_capacity(dim);
        for j in 0..dim {
            if svd.s[j] <= 1e-12 {
                break;
            }
            let r1: Vec<f64> = (0..d_pkt)
                .map(|row| svd.u[row * svd.k + j])
                .collect();
            let r2: Vec<f64> = (0..d_pkt)
                .map(|col| svd.vt[j * d_pkt + col])
                .collect();
            q1.push(r1);
            q2.push(r2);
        }
        Ok(Self {
            dim: q1.len(),
            q1,
            q2,
        })
    }

    fn chain_feature(&self, z1: &[f64], z2: &[f64]) -> Vec<f64> {
        if self.dim == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.dim);
        for j in 0..self.dim {
            out.push(dot_f64(&self.q1[j], z1) * dot_f64(&self.q2[j], z2));
        }
        out
    }
}

#[derive(Debug, Clone)]
struct BilinearLatentBridge {
    d_u: usize,
    lambda_solo: f64,
    lambda_bilin: f64,
    rank_bilin: usize,
    encoder: SenderPacketEncoder,
    w_u: Vec<f64>,
    w_logit: f64,
    chain_align: ThreeHopChainAlign,
    factor_slot1: BilinearFactor,
    factor_slot2: BilinearFactor,
    factor_chain: BilinearFactor,
}

impl BilinearLatentBridge {
    #[allow(clippy::too_many_arguments)]
    fn fit(
        space: &SharedFeatureSpace,
        dev_train: &[TaskExtractedFeatures],
        dev_train_targets: &[usize],
        encoder: SenderPacketEncoder,
        d_u: usize,
        lambda_solo: f64,
        lambda_bilin: f64,
        rank_bilin: usize,
    ) -> Result<Self> {
        let k_u = d_u.min(space.opt_basis.len());
        let d_pkt = encoder.d_pkt;
        let n_tasks = dev_train.len();
        let n_obs = n_tasks * 4;

        let mut u_rows = Vec::with_capacity(n_obs);
        let mut l_rows = Vec::with_capacity(n_obs);
        let mut y = Vec::with_capacity(n_obs);
        let mut z1_list = Vec::with_capacity(n_tasks);
        let mut z2_list = Vec::with_capacity(n_tasks);

        for (t, &target) in dev_train.iter().zip(dev_train_targets.iter()) {
            let u = space.option_coords(&t.receiver.h_options, k_u);
            let l = center_logits_4(&t.receiver.base_choice_logits);
            let (z1, z2, _, _) = encoder.transmit_task_packets(space, &t.sender_feats)?;
            z1_list.push(z1);
            z2_list.push(z2);
            for c in 0..4 {
                u_rows.push(u[c].clone());
                l_rows.push(l[c]);
                y.push(if c == target { 1.0 } else { -1.0 / 3.0 });
            }
        }

        let chain_align = ThreeHopChainAlign::fit_on_r3_packets(&z1_list, &z2_list, d_pkt)?;
        let zc_list: Vec<Vec<f64>> = z1_list
            .iter()
            .zip(z2_list.iter())
            .map(|(z1, z2)| chain_align.chain_feature(z1, z2))
            .collect();
        let d_chain = chain_align.dim;

        // Precompute sender Gram matrix `G_z[i, j] = z1_i^T z1_j + z2_i^T z2_j + zc_i^T zc_j`.
        let mut z_gram = vec![0.0_f64; n_tasks * n_tasks];
        for i in 0..n_tasks {
            for j in i..n_tasks {
                let mut v = dot_f64(&z1_list[i], &z1_list[j]) + dot_f64(&z2_list[i], &z2_list[j]);
                if d_chain > 0 {
                    v += dot_f64(&zc_list[i], &zc_list[j]);
                }
                z_gram[i * n_tasks + j] = v;
                z_gram[j * n_tasks + i] = v;
            }
        }

        // Exact joint dual kernel:
        // K[(i,c),(j,c')] = (1/lambda_s)*(u^T u' + l*l') + (1/lambda_b)*(u^T u') * G_z[i, j]
        let inv_ls = 1.0 / lambda_solo.max(1e-9);
        let inv_lb = 1.0 / lambda_bilin.max(1e-9);
        let mut k_mat = vec![0.0_f64; n_obs * n_obs];
        for a in 0..n_obs {
            let ti = a / 4;
            for b in a..n_obs {
                let tj = b / 4;
                let uu = dot_f64(&u_rows[a], &u_rows[b]);
                let v = inv_ls * (uu + l_rows[a] * l_rows[b])
                    + inv_lb * uu * z_gram[ti * n_tasks + tj];
                k_mat[a * n_obs + b] = v;
                k_mat[b * n_obs + a] = v;
            }
        }
        let alpha = solve_dual_kernel_f64(&k_mat, n_obs, &y, 1.0)?;

        // Recover exact explicit weights `(w_u, w_logit, M_1, M_2, M_chain)`.
        let mut w_u = vec![0.0_f64; k_u];
        let mut w_logit = 0.0_f64;
        let mut m1 = vec![0.0_f64; k_u * d_pkt];
        let mut m2 = vec![0.0_f64; k_u * d_pkt];
        let mut mc = vec![0.0_f64; k_u * d_chain];

        for (a, &al) in alpha.iter().enumerate() {
            let ti = a / 4;
            let u_a = &u_rows[a];
            let s_scale = al * inv_ls;
            let b_scale = al * inv_lb;
            w_logit += s_scale * l_rows[a];
            let z1 = &z1_list[ti];
            let z2 = &z2_list[ti];
            let zc = &zc_list[ti];
            for r in 0..k_u {
                w_u[r] += s_scale * u_a[r];
                let bu = b_scale * u_a[r];
                let r1 = &mut m1[r * d_pkt..(r + 1) * d_pkt];
                let r2 = &mut m2[r * d_pkt..(r + 1) * d_pkt];
                for c in 0..d_pkt {
                    r1[c] += bu * z1[c];
                    r2[c] += bu * z2[c];
                }
                if d_chain > 0 {
                    let rc = &mut mc[r * d_chain..(r + 1) * d_chain];
                    for c in 0..d_chain {
                        rc[c] += bu * zc[c];
                    }
                }
            }
        }

        let factor_slot1 = BilinearFactor::from_matrix_svd(&m1, k_u, d_pkt, rank_bilin)?;
        let factor_slot2 = BilinearFactor::from_matrix_svd(&m2, k_u, d_pkt, rank_bilin)?;
        let factor_chain = BilinearFactor::from_matrix_svd(&mc, k_u, d_chain, rank_bilin)?;

        Ok(Self {
            d_u: k_u,
            lambda_solo,
            lambda_bilin,
            rank_bilin,
            encoder,
            w_u,
            w_logit,
            chain_align,
            factor_slot1,
            factor_slot2,
            factor_chain,
        })
    }

    fn score_from_wire(
        &self,
        space: &SharedFeatureSpace,
        recv: &ReceiverFeatureBundle,
        z1_wire: &[f64],
        z2_wire: &[f64],
    ) -> [f64; 4] {
        let u = space.option_coords(&recv.h_options, self.d_u);
        let l = center_logits_4(&recv.base_choice_logits);
        let zc = self.chain_align.chain_feature(z1_wire, z2_wire);
        std::array::from_fn(|c| {
            let solo = dot_f64(&self.w_u, &u[c]) + self.w_logit * l[c];
            let b1 = self.factor_slot1.score(&u[c], z1_wire);
            let b2 = self.factor_slot2.score(&u[c], z2_wire);
            let bc = if zc.is_empty() {
                0.0
            } else {
                self.factor_chain.score(&u[c], &zc)
            };
            solo + b1 + b2 + bc
        })
    }
}

// ---------------------------------------------------------------------------
// Arm Telemetry & Exact Paired McNemar Reporting
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TaskArmOutcome {
    passed: bool,
    choice_logit_passed: bool,
    unparsed: bool,
    comm_bytes: usize,
    comm_tokens: usize,
    gpu_tokens: usize,
    wall_ms: f64,
    bf16_rel_l2_error: Option<f64>,
}

#[derive(Debug, Clone)]
struct ArmSummary {
    arm_name: String,
    n_tasks: usize,
    passed: usize,
    choice_logit_passed: usize,
    unparsed_count: usize,
    total_comm_bytes: usize,
    total_comm_tokens: usize,
    total_gpu_tokens: usize,
    total_wall_ms: f64,
    min_comm_bytes: usize,
    max_comm_bytes: usize,
    mean_bf16_rel_l2_error: Option<f64>,
    per_task_passed: Vec<bool>,
    per_regime: BTreeMap<String, (usize, usize)>,
    per_regime_task_passed: BTreeMap<String, Vec<bool>>,
}

impl ArmSummary {
    fn from_outcomes(
        arm_name: &str,
        publics: &[SplitTaskPublic],
        outcomes: &[TaskArmOutcome],
    ) -> Self {
        let n_tasks = outcomes.len();
        let passed = outcomes.iter().filter(|o| o.passed).count();
        let choice_logit_passed = outcomes.iter().filter(|o| o.choice_logit_passed).count();
        let unparsed_count = outcomes.iter().filter(|o| o.unparsed).count();
        let total_comm_bytes: usize = outcomes.iter().map(|o| o.comm_bytes).sum();
        let total_comm_tokens: usize = outcomes.iter().map(|o| o.comm_tokens).sum();
        let total_gpu_tokens: usize = outcomes.iter().map(|o| o.gpu_tokens).sum();
        let total_wall_ms: f64 = outcomes.iter().map(|o| o.wall_ms).sum();
        let min_comm_bytes = outcomes.iter().map(|o| o.comm_bytes).min().unwrap_or(0);
        let max_comm_bytes = outcomes.iter().map(|o| o.comm_bytes).max().unwrap_or(0);
        let errs: Vec<f64> = outcomes
            .iter()
            .filter_map(|o| o.bf16_rel_l2_error)
            .collect();
        let mean_bf16_rel_l2_error = if errs.is_empty() {
            None
        } else {
            Some(errs.iter().sum::<f64>() / (errs.len() as f64))
        };

        let per_task_passed: Vec<bool> = outcomes.iter().map(|o| o.passed).collect();
        let mut per_regime: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut per_regime_task_passed: BTreeMap<String, Vec<bool>> = BTreeMap::new();
        for (task, out) in publics.iter().zip(outcomes.iter()) {
            let key = task.regime.as_str().to_string();
            let e = per_regime.entry(key.clone()).or_insert((0, 0));
            if out.passed {
                e.0 += 1;
            }
            e.1 += 1;
            per_regime_task_passed
                .entry(key)
                .or_default()
                .push(out.passed);
        }

        Self {
            arm_name: arm_name.to_string(),
            n_tasks,
            passed,
            choice_logit_passed,
            unparsed_count,
            total_comm_bytes,
            total_comm_tokens,
            total_gpu_tokens,
            total_wall_ms,
            min_comm_bytes,
            max_comm_bytes,
            mean_bf16_rel_l2_error,
            per_task_passed,
            per_regime,
            per_regime_task_passed,
        }
    }

    fn accuracy(&self) -> f64 {
        (self.passed as f64) / (self.n_tasks.max(1) as f64)
    }

    fn mean_comm_bytes(&self) -> f64 {
        (self.total_comm_bytes as f64) / (self.n_tasks.max(1) as f64)
    }

    fn to_json(&self, text_baseline: Option<&ArmSummary>) -> Value {
        let denom = self.n_tasks.max(1) as f64;
        let per_regime_json: BTreeMap<String, Value> = self
            .per_regime
            .iter()
            .map(|(k, &(p, t))| {
                (
                    k.clone(),
                    json!({
                        "passed": p,
                        "n_tasks": t,
                        "accuracy": (p as f64) / (t.max(1) as f64),
                    }),
                )
            })
            .collect();

        let (bandwidth_ratio_vs_text, speedup_vs_text) = match text_baseline {
            Some(tb) => {
                let bw = if tb.total_comm_bytes > 0 {
                    Some((self.total_comm_bytes as f64) / (tb.total_comm_bytes as f64))
                } else {
                    None
                };
                let sp = if self.total_wall_ms > 1e-9 {
                    Some(tb.total_wall_ms / self.total_wall_ms)
                } else {
                    None
                };
                (bw, sp)
            }
            None => (None, None),
        };

        json!({
            "arm": self.arm_name,
            "n_tasks": self.n_tasks,
            "passed": self.passed,
            "accuracy": self.accuracy(),
            "choice_logit_passed": self.choice_logit_passed,
            "choice_logit_accuracy": (self.choice_logit_passed as f64) / denom,
            "unparsed_or_gibberish_count": self.unparsed_count,
            "total_comm_bytes": self.total_comm_bytes,
            "mean_comm_bytes_per_task": self.mean_comm_bytes(),
            "min_comm_bytes": self.min_comm_bytes,
            "max_comm_bytes": self.max_comm_bytes,
            "total_comm_tokens": self.total_comm_tokens,
            "mean_comm_tokens_per_task": (self.total_comm_tokens as f64) / denom,
            "total_gpu_tokens": self.total_gpu_tokens,
            "mean_gpu_tokens_per_task": (self.total_gpu_tokens as f64) / denom,
            "total_wall_ms": self.total_wall_ms,
            "mean_wall_ms_per_task": self.total_wall_ms / denom,
            "bandwidth_ratio_vs_text_comm": bandwidth_ratio_vs_text,
            "speedup_vs_text_comm": speedup_vs_text,
            "mean_bf16_rel_l2_error": self.mean_bf16_rel_l2_error,
            "per_regime": per_regime_json,
        })
    }
}

fn paired_mcnemar_from_bools(
    label: &str,
    arm_a_name: &str,
    arm_b_name: &str,
    a_bools: &[bool],
    b_bools: &[bool],
) -> Result<(Value, f64, isize)> {
    if a_bools.len() != b_bools.len() {
        bail!("paired_mcnemar length mismatch for {label}");
    }
    let mut gains = 0usize;
    let mut losses = 0usize;
    let mut both_pass = 0usize;
    let mut both_fail = 0usize;
    let mut a_pass = 0usize;
    let mut b_pass = 0usize;
    for (&a, &b) in a_bools.iter().zip(b_bools.iter()) {
        if a {
            a_pass += 1;
        }
        if b {
            b_pass += 1;
        }
        match (a, b) {
            (true, false) => gains += 1,
            (false, true) => losses += 1,
            (true, true) => both_pass += 1,
            (false, false) => both_fail += 1,
        }
    }
    let stat = paired_mcnemar_exact(gains, losses)?;
    let net = (gains as isize) - (losses as isize);
    let val = json!({
        "comparison": label,
        "arm_a": arm_a_name,
        "arm_b": arm_b_name,
        "n_tasks": a_bools.len(),
        "arm_a_passed": a_pass,
        "arm_b_passed": b_pass,
        "gains_a_only": gains,
        "losses_b_only": losses,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "net_gain": net,
        "p_one_sided_exact": stat.p_one_sided,
        "p_two_sided_exact": stat.p_two_sided,
    });
    Ok((val, stat.p_one_sided, net))
}

fn paired_mcnemar_summary(label: &str, arm_a: &ArmSummary, arm_b: &ArmSummary) -> Result<(Value, f64, isize)> {
    paired_mcnemar_from_bools(
        label,
        &arm_a.arm_name,
        &arm_b.arm_name,
        &arm_a.per_task_passed,
        &arm_b.per_task_passed,
    )
}

// ---------------------------------------------------------------------------
// Frozen RWKV-7 Reference Arms (Arm 1 Solo Bound & Arm 3 Bounded English Text)
// ---------------------------------------------------------------------------

fn run_arm1_solo_bound_task<E: LatentBridgeEngine + ?Sized>(
    engine: &mut E,
    task: &SplitTaskPublic,
    max_answer_tokens: usize,
    choice_token_ids: &[Vec<u32>; 4],
) -> Result<(AnswerDecodeOutcome, usize, f64)> {
    let t0 = Instant::now();
    let sys_ids = engine.tokenize(SHARED_SYSTEM_PREFIX);
    let own_doc = task
        .private_docs
        .last()
        .ok_or_else(|| anyhow::anyhow!("task {} missing private_docs", task.id))?;
    let own_ids = engine.tokenize(own_doc);
    let q_ids = engine.tokenize(&task.query_suffix);
    let ans = engine.decode_answer_from_segments(
        &[&sys_ids, &own_ids, &q_ids],
        max_answer_tokens,
        choice_token_ids,
    )?;
    let gpu_tokens = ans.prompt_tokens + ans.generated_tokens;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((ans, gpu_tokens, wall_ms))
}

fn run_arm3_text_comm_task<E: LatentBridgeEngine + ?Sized>(
    engine: &mut E,
    task: &SplitTaskPublic,
    max_msg_tokens: usize,
    max_answer_tokens: usize,
    choice_token_ids: &[Vec<u32>; 4],
) -> Result<(AnswerDecodeOutcome, usize, usize, usize, f64)> {
    let t0 = Instant::now();
    let sys_ids = engine.tokenize(SHARED_SYSTEM_PREFIX);
    let sum_prompt = "Task: Compress ALL exact facts and mappings above into one compact single-line summary for your partner agent.\n\nAssistant: <think></think>\nSummary: ";
    let sum_ids = engine.tokenize(sum_prompt);
    let mut total_comm_bytes = 0usize;
    let mut total_comm_tokens = 0usize;
    let mut total_gpu_tokens = 0usize;
    let mut incoming_msg: Option<String> = None;

    let n_agents = task.private_docs.len();
    for agent_idx in 0..(n_agents - 1) {
        let mut body = String::new();
        if let Some(ref prev_msg) = incoming_msg {
            body.push_str(&format!("[Message from Previous Agent]\n{prev_msg}\n\n"));
        }
        body.push_str(&task.private_docs[agent_idx]);
        let body_ids = engine.tokenize(&body);
        let (msg, p_toks, g_toks) = engine
            .generate_bounded_text_from_segments(&[&sys_ids, &body_ids, &sum_ids], max_msg_tokens)?;
        total_gpu_tokens += p_toks + g_toks;
        total_comm_bytes += msg.len();
        total_comm_tokens += engine.tokenize(&msg).len();
        incoming_msg = Some(msg);
    }

    let mut recv_body = String::new();
    if let Some(ref msg) = incoming_msg {
        recv_body.push_str(&format!("[Message from Partner Agent]\n{msg}\n\n"));
    }
    recv_body.push_str(task.private_docs.last().unwrap());
    let recv_ids = engine.tokenize(&recv_body);
    let q_ids = engine.tokenize(&task.query_suffix);
    let ans = engine.decode_answer_from_segments(
        &[&sys_ids, &recv_ids, &q_ids],
        max_answer_tokens,
        choice_token_ids,
    )?;
    total_gpu_tokens += ans.prompt_tokens + ans.generated_tokens;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((
        ans,
        total_comm_bytes,
        total_comm_tokens,
        total_gpu_tokens,
        wall_ms,
    ))
}

// ---------------------------------------------------------------------------
// DEV-Only Calibration & Model Selection (`dev_train = 192`, `dev_val = 24`)
// ---------------------------------------------------------------------------

fn eval_scores_on_split(scores_list: &[[f64; 4]], targets: &[usize]) -> (usize, f64) {
    let mut passed = 0usize;
    let mut margin_sum = 0.0_f64;
    for (scores, &target) in scores_list.iter().zip(targets.iter()) {
        let pred = argmax_choice_f64(scores);
        if pred == target {
            passed += 1;
        }
        let mut best_other = f64::NEG_INFINITY;
        for (c, &v) in scores.iter().enumerate() {
            if c != target && v > best_other {
                best_other = v;
            }
        }
        margin_sum += scores[target] - best_other;
    }
    let mean_margin = margin_sum / (targets.len().max(1) as f64);
    (passed, mean_margin)
}

struct FittedBridges {
    space: SharedFeatureSpace,
    solo_bridge: TrainedSoloBridge,
    linear_bridge: LinearLatentBridge,
    bilinear_bridge: BilinearLatentBridge,
    calibration_json: Value,
    fit_wall_sec: f64,
}

fn fit_and_select_bridges_on_dev(
    dev_train_feats: &[TaskExtractedFeatures],
    dev_train_truth: &[SplitTaskTruth],
    dev_val_feats: &[TaskExtractedFeatures],
    dev_val_truth: &[SplitTaskTruth],
) -> Result<FittedBridges> {
    let t_fit = Instant::now();
    let tr_targets: Vec<usize> = dev_train_truth
        .iter()
        .map(|t| idx_from_letter(t.expected_letter))
        .collect::<Result<_>>()?;
    let va_targets: Vec<usize> = dev_val_truth
        .iter()
        .map(|t| idx_from_letter(t.expected_letter))
        .collect::<Result<_>>()?;

    let space = SharedFeatureSpace::fit_on_dev_train(dev_train_feats)?;

    // 1. Select `arm_z3_trained_solo_bridge_ablation` hyperparameters on `dev_val`.
    let du_candidates: Vec<usize> = [32usize, 64, 128]
        .into_iter()
        .map(|d| d.min(space.opt_basis.len().max(1)))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let lambda_grid = [0.1_f64, 1.0, 10.0, 100.0, 1000.0];

    let mut solo_rows = Vec::new();
    let mut best_solo: Option<TrainedSoloBridge> = None;
    let mut best_solo_key: (usize, i64) = (0, i64::MIN);

    for &d_u in &du_candidates {
        for &lam in &lambda_grid {
            let model = TrainedSoloBridge::fit(&space, dev_train_feats, &tr_targets, d_u, lam)?;
            let tr_scores: Vec<[f64; 4]> = dev_train_feats
                .iter()
                .map(|t| model.score_options(&space, &t.receiver))
                .collect();
            let va_scores: Vec<[f64; 4]> = dev_val_feats
                .iter()
                .map(|t| model.score_options(&space, &t.receiver))
                .collect();
            let (tr_pass, _) = eval_scores_on_split(&tr_scores, &tr_targets);
            let (va_pass, va_margin) = eval_scores_on_split(&va_scores, &va_targets);
            let key = (va_pass, (va_margin * 1e6).round() as i64);
            if best_solo.is_none() || key > best_solo_key {
                best_solo_key = key;
                best_solo = Some(model);
            }
            solo_rows.push(json!({
                "d_u": d_u,
                "lambda": lam,
                "dev_train_passed": tr_pass,
                "dev_train_n": tr_targets.len(),
                "dev_val_passed": va_pass,
                "dev_val_n": va_targets.len(),
                "dev_val_margin": va_margin,
            }));
        }
    }
    let solo_bridge = best_solo.expect("solo bridge grid non-empty");

    // 2. Select `arm_z3_latent_bridge_linear` (`d_pkt ∈ {32, 64, 128}`) on `dev_val`.
    let mut linear_rows = Vec::new();
    let mut best_linear: Option<LinearLatentBridge> = None;
    let mut best_linear_key: (usize, isize, i64) = (0, isize::MIN, i64::MIN);

    for &d_pkt in &CANDIDATE_PACKET_DIMS {
        let enc = SenderPacketEncoder::fit(
            &space,
            dev_train_feats,
            &tr_targets,
            &solo_bridge,
            d_pkt,
            SenderEncoderMode::Pca,
        )?;
        let va_packets: Vec<(Vec<f64>, Vec<f64>)> = dev_val_feats
            .iter()
            .map(|t| {
                let (z1, z2, _, _) = enc.transmit_task_packets(&space, &t.sender_feats)?;
                Ok((z1, z2))
            })
            .collect::<Result<_>>()?;
        for &lam in &[1.0_f64, 10.0, 100.0, 1000.0] {
            let model = LinearLatentBridge::fit(
                &space,
                dev_train_feats,
                &tr_targets,
                enc.clone(),
                solo_bridge.d_u,
                d_pkt.min(space.query_basis.len().max(1)),
                lam,
            )?;
            let va_scores: Vec<[f64; 4]> = dev_val_feats
                .iter()
                .zip(va_packets.iter())
                .map(|(t, (z1, z2))| model.score_from_wire(&space, &t.receiver, z1, z2))
                .collect();
            let (va_pass, va_margin) = eval_scores_on_split(&va_scores, &va_targets);
            // Primary: highest dev_val accuracy; secondary: smaller packet bytes; tertiary: margin.
            let key = (va_pass, -(d_pkt as isize), (va_margin * 1e6).round() as i64);
            if best_linear.is_none() || key > best_linear_key {
                best_linear_key = key;
                best_linear = Some(model);
            }
            linear_rows.push(json!({
                "d_pkt": d_pkt,
                "packet_bytes_bf16": d_pkt * 2,
                "encoder_mode": "pca",
                "lambda": lam,
                "dev_val_passed": va_pass,
                "dev_val_n": va_targets.len(),
                "dev_val_margin": va_margin,
            }));
        }
    }
    let linear_bridge = best_linear.expect("linear bridge grid non-empty");

    // 3. Select `arm_z3_latent_bridge_bilinear` (`d_pkt ∈ {32, 64, 128}` x encoder x lambda x rank)
    //    strictly on `dev_val`, also recording the best `dev_val` score at every `d_pkt` for the
    //    DEV Pareto curve!
    let mut bilinear_rows = Vec::new();
    let mut best_bilinear: Option<BilinearLatentBridge> = None;
    let mut best_bilinear_key: (usize, isize, i64) = (0, isize::MIN, i64::MIN);
    let mut dev_val_pareto_by_dpkt: BTreeMap<usize, Value> = BTreeMap::new();

    for &d_pkt in &CANDIDATE_PACKET_DIMS {
        let mut best_for_dpkt: Option<(usize, f64, Value)> = None;
        for &enc_mode in &[SenderEncoderMode::Pca, SenderEncoderMode::SupervisedSvd] {
            let enc = SenderPacketEncoder::fit(
                &space,
                dev_train_feats,
                &tr_targets,
                &solo_bridge,
                d_pkt,
                enc_mode,
            )?;
            let va_packets: Vec<(Vec<f64>, Vec<f64>)> = dev_val_feats
                .iter()
                .map(|t| {
                    let (z1, z2, _, _) = enc.transmit_task_packets(&space, &t.sender_feats)?;
                    Ok((z1, z2))
                })
                .collect::<Result<_>>()?;
            for &lam_b in &[1.0_f64, 10.0, 100.0, 1000.0] {
                let rank_candidates: Vec<usize> = [8usize, 16, 32]
                    .into_iter()
                    .map(|r| r.min(d_pkt))
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                for &rank_b in &rank_candidates {
                    let model = BilinearLatentBridge::fit(
                        &space,
                        dev_train_feats,
                        &tr_targets,
                        enc.clone(),
                        solo_bridge.d_u,
                        solo_bridge.lambda,
                        lam_b,
                        rank_b,
                    )?;
                    let va_scores: Vec<[f64; 4]> = dev_val_feats
                        .iter()
                        .zip(va_packets.iter())
                        .map(|(t, (z1, z2))| model.score_from_wire(&space, &t.receiver, z1, z2))
                        .collect();
                    let (va_pass, va_margin) = eval_scores_on_split(&va_scores, &va_targets);
                    let row_json = json!({
                        "d_pkt": d_pkt,
                        "packet_bytes_bf16": d_pkt * 2,
                        "encoder_mode": enc_mode.as_str(),
                        "lambda_solo": solo_bridge.lambda,
                        "lambda_bilin": lam_b,
                        "rank_bilin": rank_b,
                        "dev_val_passed": va_pass,
                        "dev_val_n": va_targets.len(),
                        "dev_val_accuracy": (va_pass as f64) / (va_targets.len().max(1) as f64),
                        "dev_val_margin": va_margin,
                    });
                    if best_for_dpkt.as_ref().is_none_or(|(bp, bm, _)| {
                        va_pass > *bp || (va_pass == *bp && va_margin > *bm)
                    }) {
                        best_for_dpkt = Some((va_pass, va_margin, row_json.clone()));
                    }
                    let key = (va_pass, -(d_pkt as isize), (va_margin * 1e6).round() as i64);
                    if best_bilinear.is_none() || key > best_bilinear_key {
                        best_bilinear_key = key;
                        best_bilinear = Some(model);
                    }
                    bilinear_rows.push(row_json);
                }
            }
        }
        if let Some((_, _, best_row)) = best_for_dpkt {
            dev_val_pareto_by_dpkt.insert(d_pkt, best_row);
        }
    }
    let bilinear_bridge = best_bilinear.expect("bilinear bridge grid non-empty");

    // Measure `dev_train` fit accuracy for transparency (train vs val transfer tracking!).
    let bilin_tr_scores: Vec<[f64; 4]> = dev_train_feats
        .iter()
        .map(|t| {
            let (z1, z2, _, _) = bilinear_bridge
                .encoder
                .transmit_task_packets(&space, &t.sender_feats)?;
            Ok(bilinear_bridge.score_from_wire(&space, &t.receiver, &z1, &z2))
        })
        .collect::<Result<_>>()?;
    let (bilin_tr_pass, _) = eval_scores_on_split(&bilin_tr_scores, &tr_targets);

    let lin_tr_scores: Vec<[f64; 4]> = dev_train_feats
        .iter()
        .map(|t| {
            let (z1, z2, _, _) = linear_bridge
                .encoder
                .transmit_task_packets(&space, &t.sender_feats)?;
            Ok(linear_bridge.score_from_wire(&space, &t.receiver, &z1, &z2))
        })
        .collect::<Result<_>>()?;
    let (lin_tr_pass, _) = eval_scores_on_split(&lin_tr_scores, &tr_targets);

    let fit_wall_sec = t_fit.elapsed().as_secs_f64();
    let calibration_json = json!({
        "dev_train_n": tr_targets.len(),
        "dev_val_n": va_targets.len(),
        "fit_wall_sec": fit_wall_sec,
        "selected_solo_bridge": {
            "d_u": solo_bridge.d_u,
            "lambda": solo_bridge.lambda,
            "dev_val_passed": best_solo_key.0,
        },
        "selected_linear_bridge": {
            "d_pkt": linear_bridge.encoder.d_pkt,
            "packet_bytes_bf16": linear_bridge.encoder.d_pkt * 2,
            "encoder_mode": linear_bridge.encoder.mode.as_str(),
            "d_u": linear_bridge.d_u,
            "d_q": linear_bridge.d_q,
            "lambda": linear_bridge.lambda,
            "dev_train_passed": lin_tr_pass,
            "dev_val_passed": best_linear_key.0,
        },
        "selected_bilinear_bridge": {
            "d_pkt": bilinear_bridge.encoder.d_pkt,
            "packet_bytes_bf16": bilinear_bridge.encoder.d_pkt * 2,
            "encoder_mode": bilinear_bridge.encoder.mode.as_str(),
            "d_u": bilinear_bridge.d_u,
            "lambda_solo": bilinear_bridge.lambda_solo,
            "lambda_bilin": bilinear_bridge.lambda_bilin,
            "rank_bilin": bilinear_bridge.rank_bilin,
            "effective_rank_slot1": bilinear_bridge.factor_slot1.rank,
            "effective_rank_slot2": bilinear_bridge.factor_slot2.rank,
            "effective_rank_chain": bilinear_bridge.factor_chain.rank,
            "dev_train_passed": bilin_tr_pass,
            "dev_val_passed": best_bilinear_key.0,
        },
        "dev_val_bilinear_pareto_by_d_pkt": dev_val_pareto_by_dpkt
            .into_iter()
            .map(|(k, v)| (format!("d_pkt_{k}"), v))
            .collect::<BTreeMap<String, Value>>(),
        "solo_grid_count": solo_rows.len(),
        "linear_grid_count": linear_rows.len(),
        "bilinear_grid_count": bilinear_rows.len(),
    });

    Ok(FittedBridges {
        space,
        solo_bridge,
        linear_bridge,
        bilinear_bridge,
        calibration_json,
        fit_wall_sec,
    })
}

// ---------------------------------------------------------------------------
// Main 5-Arm Wave Z3 Orchestrator (Zero Cross-Arm Memoization, Zero Truth Peeking)
// ---------------------------------------------------------------------------

pub fn run_latent_bridge_with_engine<E: LatentBridgeEngine + ?Sized>(
    cfg: &LatentBridgeConfig,
    engine: &mut E,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_bridge_dir(&cfg.run_root, "latent_bridge_root")?;
    fs::create_dir_all(&cfg.run_root)?;

    let t_total = Instant::now();
    let choice_token_ids = choice_token_ids_for_bridge(engine);

    // 1. Build 100% disjoint `dev_train`, `dev_val`, and exact Wave Z1/Z2 held-out `eval`.
    let splits = build_disjoint_bridge_splits(
        cfg.seed,
        cfg.dev_train_per_regime,
        cfg.dev_val_per_regime,
        cfg.eval_per_regime,
    )?;

    // 2. Extract DEV features strictly from `dev_train_pub` & `dev_val_pub` (NEVER touching `eval`!).
    let t_dev_ext = Instant::now();
    let mut dev_train_feats = Vec::with_capacity(splits.dev_train_pub.len());
    for task in &splits.dev_train_pub {
        dev_train_feats.push(extract_task_features_fresh(
            engine,
            task,
            &choice_token_ids,
            true,
        )?);
    }
    let mut dev_val_feats = Vec::with_capacity(splits.dev_val_pub.len());
    for task in &splits.dev_val_pub {
        dev_val_feats.push(extract_task_features_fresh(
            engine,
            task,
            &choice_token_ids,
            true,
        )?);
    }
    let dev_extract_wall_sec = t_dev_ext.elapsed().as_secs_f64();

    // 3. Fit & select closed-form FP64 bridges (`optimizer_updates = 0`) strictly on DEV!
    let fitted = fit_and_select_bridges_on_dev(
        &dev_train_feats,
        &splits.dev_train_truth,
        &dev_val_feats,
        &splits.dev_val_truth,
    )?;

    // 4. Evaluate ALL 5 arms independently on held-out `eval_pub` (`N = 48`) with ZERO cross-arm
    //    memoization and strictly post-hoc scoring against `eval_truth`!
    let score_letter = |task: &SplitTaskPublic,
                        truth: &SplitTaskTruth,
                        pred: Option<char>,
                        logit_pred: Option<char>|
     -> Result<(bool, bool, bool)> {
        if truth.task_id != task.id || truth.regime != task.regime {
            bail!(
                "truth alignment mismatch: {} vs {}",
                task.id,
                truth.task_id
            );
        }
        Ok((
            pred == Some(truth.expected_letter),
            logit_pred == Some(truth.expected_letter),
            pred.is_none(),
        ))
    };

    // Arm 1: `arm_no_comm_solo_bound` (frozen RWKV-7, exact Wave Z1/Z2 parity)
    let mut arm1_out = Vec::with_capacity(splits.eval_pub.len());
    for (task, truth) in splits.eval_pub.iter().zip(splits.eval_truth.iter()) {
        let (ans, gpu_tokens, wall_ms) =
            run_arm1_solo_bound_task(engine, task, cfg.answer_max_tokens, &choice_token_ids)?;
        let (passed, cp, unp) =
            score_letter(task, truth, ans.parsed_letter, ans.choice_logit_letter)?;
        arm1_out.push(TaskArmOutcome {
            passed,
            choice_logit_passed: cp,
            unparsed: unp,
            comm_bytes: 0,
            comm_tokens: 0,
            gpu_tokens,
            wall_ms,
            bf16_rel_l2_error: None,
        });
    }
    let arm1 = ArmSummary::from_outcomes("arm_no_comm_solo_bound", &splits.eval_pub, &arm1_out);

    // Arm 2: `arm_z3_trained_solo_bridge_ablation` (DEV-fitted ridge on receiver `h_B` ONLY, `0` B)
    let mut arm2_out = Vec::with_capacity(splits.eval_pub.len());
    for (task, truth) in splits.eval_pub.iter().zip(splits.eval_truth.iter()) {
        let feat = extract_task_features_fresh(engine, task, &choice_token_ids, false)?;
        let t_dec = Instant::now();
        let scores = fitted
            .solo_bridge
            .score_options(&fitted.space, &feat.receiver);
        let pred_letter = letter_from_idx(argmax_choice_f64(&scores));
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        let (passed, cp, unp) = score_letter(task, truth, Some(pred_letter), Some(pred_letter))?;
        arm2_out.push(TaskArmOutcome {
            passed,
            choice_logit_passed: cp,
            unparsed: unp,
            comm_bytes: 0,
            comm_tokens: 0,
            gpu_tokens: feat.receiver.gpu_tokens,
            wall_ms: feat.wall_ms + dec_ms,
            bf16_rel_l2_error: None,
        });
    }
    let arm2 = ArmSummary::from_outcomes(
        "arm_z3_trained_solo_bridge_ablation",
        &splits.eval_pub,
        &arm2_out,
    );

    // Arm 3: `arm_text_comm_baseline` (frozen RWKV-7 bounded English summary, exact Z1/Z2 parity)
    let mut arm3_out = Vec::with_capacity(splits.eval_pub.len());
    for (task, truth) in splits.eval_pub.iter().zip(splits.eval_truth.iter()) {
        let (ans, comm_bytes, comm_tokens, gpu_tokens, wall_ms) = run_arm3_text_comm_task(
            engine,
            task,
            cfg.text_comm_max_tokens,
            cfg.answer_max_tokens,
            &choice_token_ids,
        )?;
        let (passed, cp, unp) =
            score_letter(task, truth, ans.parsed_letter, ans.choice_logit_letter)?;
        arm3_out.push(TaskArmOutcome {
            passed,
            choice_logit_passed: cp,
            unparsed: unp,
            comm_bytes,
            comm_tokens,
            gpu_tokens,
            wall_ms,
            bf16_rel_l2_error: None,
        });
    }
    let arm3 = ArmSummary::from_outcomes("arm_text_comm_baseline", &splits.eval_pub, &arm3_out);

    // Arm 4: `arm_z3_latent_bridge_linear` (BF16 packet `z_A` + strictly linear ridge decoder)
    let mut arm4_out = Vec::with_capacity(splits.eval_pub.len());
    for (task, truth) in splits.eval_pub.iter().zip(splits.eval_truth.iter()) {
        let feat = extract_task_features_fresh(engine, task, &choice_token_ids, true)?;
        let t_dec = Instant::now();
        let (z1_wire, z2_wire, comm_bytes, bf16_err) = fitted
            .linear_bridge
            .encoder
            .transmit_task_packets(&fitted.space, &feat.sender_feats)?;
        let scores = fitted.linear_bridge.score_from_wire(
            &fitted.space,
            &feat.receiver,
            &z1_wire,
            &z2_wire,
        );
        let pred_letter = letter_from_idx(argmax_choice_f64(&scores));
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        let (passed, cp, unp) = score_letter(task, truth, Some(pred_letter), Some(pred_letter))?;
        arm4_out.push(TaskArmOutcome {
            passed,
            choice_logit_passed: cp,
            unparsed: unp,
            comm_bytes,
            comm_tokens: 0,
            gpu_tokens: feat.sender_gpu_tokens + feat.receiver.gpu_tokens,
            wall_ms: feat.wall_ms + dec_ms,
            bf16_rel_l2_error: Some(bf16_err),
        });
    }
    let arm4 =
        ArmSummary::from_outcomes("arm_z3_latent_bridge_linear", &splits.eval_pub, &arm4_out);

    // Arm 5: `arm_z3_latent_bridge_bilinear` (BF16 packet `z_A` + multiplicative bilinear decoder)
    let mut arm5_out = Vec::with_capacity(splits.eval_pub.len());
    for (task, truth) in splits.eval_pub.iter().zip(splits.eval_truth.iter()) {
        let feat = extract_task_features_fresh(engine, task, &choice_token_ids, true)?;
        let t_dec = Instant::now();
        let (z1_wire, z2_wire, comm_bytes, bf16_err) = fitted
            .bilinear_bridge
            .encoder
            .transmit_task_packets(&fitted.space, &feat.sender_feats)?;
        let scores = fitted.bilinear_bridge.score_from_wire(
            &fitted.space,
            &feat.receiver,
            &z1_wire,
            &z2_wire,
        );
        let pred_letter = letter_from_idx(argmax_choice_f64(&scores));
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        let (passed, cp, unp) = score_letter(task, truth, Some(pred_letter), Some(pred_letter))?;
        arm5_out.push(TaskArmOutcome {
            passed,
            choice_logit_passed: cp,
            unparsed: unp,
            comm_bytes,
            comm_tokens: 0,
            gpu_tokens: feat.sender_gpu_tokens + feat.receiver.gpu_tokens,
            wall_ms: feat.wall_ms + dec_ms,
            bf16_rel_l2_error: Some(bf16_err),
        });
    }
    let arm5 =
        ArmSummary::from_outcomes("arm_z3_latent_bridge_bilinear", &splits.eval_pub, &arm5_out);

    // 5. Exact Paired McNemar Tests (overall `N = 48` + per-regime `N = 16` breakdowns).
    let (mc_solo_bridge_vs_solo, _, _) =
        paired_mcnemar_summary("z3_trained_solo_bridge_vs_solo_bound", &arm2, &arm1)?;
    let (mc_text_vs_solo, _, _) =
        paired_mcnemar_summary("text_comm_vs_solo_bound", &arm3, &arm1)?;
    let (mc_lin_vs_solo, p1_lin_vs_solo, net_lin_vs_solo) =
        paired_mcnemar_summary("z3_latent_linear_vs_solo_bound", &arm4, &arm1)?;
    let (mc_lin_vs_solo_bridge, p1_lin_vs_sb, net_lin_vs_sb) =
        paired_mcnemar_summary("z3_latent_linear_vs_trained_solo_bridge", &arm4, &arm2)?;
    let (mc_lin_vs_text, _, _) =
        paired_mcnemar_summary("z3_latent_linear_vs_text_comm", &arm4, &arm3)?;
    let (mc_bilin_vs_solo, p1_bilin_vs_solo, net_bilin_vs_solo) =
        paired_mcnemar_summary("z3_latent_bilinear_vs_solo_bound", &arm5, &arm1)?;
    let (mc_bilin_vs_solo_bridge, p1_bilin_vs_sb, net_bilin_vs_sb) =
        paired_mcnemar_summary("z3_latent_bilinear_vs_trained_solo_bridge", &arm5, &arm2)?;
    let (mc_bilin_vs_lin, _, _) =
        paired_mcnemar_summary("z3_latent_bilinear_vs_latent_linear", &arm5, &arm4)?;
    let (mc_bilin_vs_text, _, _) =
        paired_mcnemar_summary("z3_latent_bilinear_vs_text_comm", &arm5, &arm3)?;

    let mut per_regime_mcnemar = BTreeMap::new();
    let mut any_regime_sig_over_sb = false;
    for regime in TaskRegime::ALL {
        let rkey = regime.as_str();
        let b_solo = &arm1.per_regime_task_passed[rkey];
        let b_sb = &arm2.per_regime_task_passed[rkey];
        let b_text = &arm3.per_regime_task_passed[rkey];
        let b_bilin = &arm5.per_regime_task_passed[rkey];
        let (r_vs_solo, _, _) = paired_mcnemar_from_bools(
            &format!("{rkey}_bilinear_vs_solo_bound"),
            &arm5.arm_name,
            &arm1.arm_name,
            b_bilin,
            b_solo,
        )?;
        let (r_vs_sb, p1_r_sb, net_r_sb) = paired_mcnemar_from_bools(
            &format!("{rkey}_bilinear_vs_trained_solo_bridge"),
            &arm5.arm_name,
            &arm2.arm_name,
            b_bilin,
            b_sb,
        )?;
        let (r_vs_text, _, _) = paired_mcnemar_from_bools(
            &format!("{rkey}_bilinear_vs_text_comm"),
            &arm5.arm_name,
            &arm3.arm_name,
            b_bilin,
            b_text,
        )?;
        if p1_r_sb < 0.05 && net_r_sb > 0 {
            any_regime_sig_over_sb = true;
        }
        per_regime_mcnemar.insert(
            rkey.to_string(),
            json!({
                "bilinear_vs_solo_bound": r_vs_solo,
                "bilinear_vs_trained_solo_bridge": r_vs_sb,
                "bilinear_vs_text_comm": r_vs_text,
            }),
        );
    }

    // 6. Objective mechanistic verdict.
    let bilin_sig_overall =
        p1_bilin_vs_solo < 0.05 && net_bilin_vs_solo > 0 && p1_bilin_vs_sb < 0.05 && net_bilin_vs_sb > 0;
    let lin_sig_overall =
        p1_lin_vs_solo < 0.05 && net_lin_vs_solo > 0 && p1_lin_vs_sb < 0.05 && net_lin_vs_sb > 0;

    let verdict = if bilin_sig_overall && arm5.passed >= arm3.passed {
        "LATENT_BRIDGE_SIGNIFICANT_TRANSFER_AND_MATCHES_OR_BEATS_TEXT"
    } else if bilin_sig_overall || lin_sig_overall {
        "LATENT_BRIDGE_SIGNIFICANT_TRANSFER_OVER_SOLO_BRIDGE"
    } else if any_regime_sig_over_sb {
        "LATENT_BRIDGE_REGIME_SPECIFIC_TRANSFER_OVER_SOLO_BRIDGE"
    } else {
        "LATENT_BRIDGE_NO_SIGNIFICANT_TRANSFER_OVER_SOLO_BRIDGE"
    };

    // Anti-gaming constant-letter distribution check on held-out `eval`.
    let mut letter_counts: BTreeMap<String, usize> = BTreeMap::new();
    for ch in ['A', 'B', 'C', 'D'] {
        letter_counts.insert(ch.to_string(), 0);
    }
    for t in &splits.eval_truth {
        *letter_counts.entry(t.expected_letter.to_string()).or_insert(0) += 1;
    }
    let best_const_passed = letter_counts.values().copied().max().unwrap_or(0);
    let theoretical_solo_bayes_ceiling: f64 = splits
        .eval_pub
        .iter()
        .map(|t| t.regime.solo_bayes_ceiling())
        .sum::<f64>()
        / (splits.eval_pub.len().max(1) as f64);

    let mut arms_map = serde_json::Map::new();
    for arm in [&arm1, &arm2, &arm3, &arm4, &arm5] {
        arms_map.insert(arm.arm_name.clone(), arm.to_json(Some(&arm3)));
    }

    let report = sort_json_value(&json!({
        "format": LATENT_BRIDGE_FORMAT,
        "status": "completed",
        "enabled": true,
        "verdict": verdict,
        "backend": engine.backend_name(),
        "device": engine.device_name(),
        "model_label": engine.model_label(),
        "num_layers": engine.num_layers(),
        "hidden_size": engine.hidden_size(),
        "feature_dim": engine.feature_dim(),
        "seed": cfg.seed,
        "text_comm_max_tokens": cfg.text_comm_max_tokens,
        "answer_max_tokens": cfg.answer_max_tokens,
        "split_integrity": {
            "dev_train_n": splits.dev_train_pub.len(),
            "dev_val_n": splits.dev_val_pub.len(),
            "eval_n": splits.eval_pub.len(),
            "dev_train_eval_sig_overlap": 0,
            "dev_val_eval_sig_overlap": 0,
            "dev_train_dev_val_sig_overlap": 0,
            "dev_train_eval_entity_id_overlap": 0,
            "dev_val_eval_entity_id_overlap": 0,
            "dev_train_dev_val_entity_id_overlap": 0,
            "dev_train_unique_entity_ids": splits.dev_train_entity_count,
            "dev_val_unique_entity_ids": splits.dev_val_entity_count,
            "eval_unique_entity_ids": splits.eval_entity_count,
            "eval_suite_sha256": splits.eval_suite_sha256,
            "exact_wave_z1_z2_eval_parity": true,
        },
        "governance": {
            "optimizer_updates": 0,
            "teacher_calls": 0,
            "alpha_spent": 0.0,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "target_provenance": "zero_teacher_zero_gradient_closed_form_fp64_ridge_bilinear_svd_on_disjoint_dev_exact_task_verifier",
            "scope_qualifier": "Live 24-layer RWKV7-G1j-1.5B BF16 CUDA, Wave Z1/Z2 exact held-out N=48 private-info multi-agent suite across 3 regimes (16 R1 KV + 16 R2 Constr + 16 R3 3-Hop), symmetric private-doc-only sender observability, closed-form FP64 CommBridge fitted strictly on disjoint N_dev_train=192 + N_dev_val=24",
        },
        "timing_sec": {
            "dev_feature_extract_sec": dev_extract_wall_sec,
            "bridge_closed_form_fit_sec": fitted.fit_wall_sec,
            "total_wall_sec": t_total.elapsed().as_secs_f64(),
        },
        "total_wall_sec": t_total.elapsed().as_secs_f64(),
        "arms": Value::Object(arms_map),
        "paired_mcnemar_exact": {
            "z3_trained_solo_bridge_vs_solo_bound": mc_solo_bridge_vs_solo,
            "text_comm_vs_solo_bound": mc_text_vs_solo,
            "z3_latent_linear_vs_solo_bound": mc_lin_vs_solo,
            "z3_latent_linear_vs_trained_solo_bridge": mc_lin_vs_solo_bridge,
            "z3_latent_linear_vs_text_comm": mc_lin_vs_text,
            "z3_latent_bilinear_vs_solo_bound": mc_bilin_vs_solo,
            "z3_latent_bilinear_vs_trained_solo_bridge": mc_bilin_vs_solo_bridge,
            "z3_latent_bilinear_vs_latent_linear": mc_bilin_vs_lin,
            "z3_latent_bilinear_vs_text_comm": mc_bilin_vs_text,
        },
        "per_regime_mcnemar_exact": per_regime_mcnemar,
        "diagnostic_controls": {
            "constant_action_best_letter_passed": best_const_passed,
            "constant_action_best_letter_accuracy": (best_const_passed as f64) / (splits.eval_pub.len().max(1) as f64),
            "expected_letter_distribution": letter_counts,
            "theoretical_solo_bayes_ceiling": theoretical_solo_bayes_ceiling,
        },
        "dev_calibration": fitted.calibration_json,
    }));

    let out_path = cfg.run_root.join(LATENT_BRIDGE_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

pub fn run_latent_bridge(cfg: &LatentBridgeConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    #[cfg(feature = "cuda")]
    {
        let rwkv_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--rwkv7-dir is required for live RWKV7-G1j-1.5B GPU execution (never hardcoded)"
            )
        })?;
        let mut engine =
            LiveRwkv7BridgeEngine::load(rwkv_dir, cfg.max_rwkv7_layers, cfg.require_cuda)?;
        run_latent_bridge_with_engine(cfg, &mut engine)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        bail!(
            "rsi-run latent-bridge --enable-experiment requires `--features cuda` for live RWKV7-G1j-1.5B GPU execution"
        )
    }
}

// ---------------------------------------------------------------------------
// Comprehensive CPU-Only Unit Tests (Zero GPU Required)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Deterministic mock engine that embeds R2 constraint values into orthogonal hidden-state
    /// subspaces so we can prove end-to-end on CPU:
    /// 1. Solo frozen RWKV-7 & trained solo bridge hit the exact ~50% R2 Bayes ceiling (cannot
    ///    exceed solo ceiling without Agent A's packet!).
    /// 2. Purely linear `[h_B, z_A]` bridge CANNOT solve option-permuted bilinear matching!
    /// 3. Bilinear `[h_B, z_A, proj(h_B) ⊙ proj(z_A)]` bridge fitted strictly on disjoint DEV
    ///    solves R2 at ~100% from 64-byte BF16 packets with `0` text tokens and `0` peeking!
    struct SyntheticBilinearMockEngine {
        vocab: HashMap<String, u32>,
        inv_vocab: Vec<String>,
        hidden_size: usize,
        attr_a_values: Vec<&'static str>,
        attr_b_values: Vec<&'static str>,
    }

    impl SyntheticBilinearMockEngine {
        fn new() -> Self {
            let mut vocab = HashMap::new();
            let mut inv_vocab = vec!["<pad>".to_string()];
            for ch in ["A", "B", "C", "D"] {
                let id = inv_vocab.len() as u32;
                vocab.insert(ch.to_string(), id);
                inv_vocab.push(ch.to_string());
            }
            let attr_a_values = vec![
                "NORTH", "SOUTH", "EAST", "WEST", "ALPHA", "BETA", "CORE", "EDGE", "RED", "BLUE",
                "PIER-1", "PIER-2", "UPPER", "LOWER", "PRIME", "BACKUP",
            ];
            let attr_b_values = vec![
                "TCP", "UDP", "SYNC", "ASYNC", "DAY", "NIGHT", "FIBER", "RADIO", "AES", "CHACHA",
                "SOLAR", "HYDRO", "BIO", "TOKEN", "DIRECT", "MESH",
            ];
            Self {
                vocab,
                inv_vocab,
                hidden_size: 48, // feature_dim = 96
                attr_a_values,
                attr_b_values,
            }
        }

        fn hash_noise(seed_str: &str, dim: usize, scale: f32) -> Vec<f32> {
            let mut h = Sha256::new();
            h.update(seed_str.as_bytes());
            let digest = h.finalize();
            let mut state = u64::from_le_bytes(digest[..8].try_into().unwrap());
            let mut out = Vec::with_capacity(dim);
            for _ in 0..dim {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let u = ((z ^ (z >> 31)) as f64) / (u64::MAX as f64) * 2.0 - 1.0;
                out.push((u as f32) * scale);
            }
            out
        }

        fn required_token_in_doc(doc: &str, candidates: &[&str]) -> Option<usize> {
            let line = doc.lines().find(|l| l.starts_with("Required "))?;
            let req_part = line.split("Forbidden").next()?;
            for (idx, &val) in candidates.iter().enumerate() {
                if req_part.contains(&format!(": {val}.")) {
                    return Some(idx);
                }
            }
            None
        }
    }

    impl LatentBridgeEngine for SyntheticBilinearMockEngine {
        fn backend_name(&self) -> &str {
            "synthetic_bilinear_cpu_mock"
        }
        fn device_name(&self) -> &str {
            "cpu_unit_test"
        }
        fn model_label(&self) -> &str {
            "mock-rwkv7-bilinear"
        }
        fn num_layers(&self) -> usize {
            2
        }
        fn hidden_size(&self) -> usize {
            self.hidden_size
        }
        fn tokenize(&self, text: &str) -> Vec<u32> {
            if let Some(&id) = self.vocab.get(text) {
                return vec![id];
            }
            text.split_whitespace()
                .map(|w| {
                    let mut h = 0u32;
                    for b in w.bytes() {
                        h = h.wrapping_mul(31).wrapping_add(b as u32);
                    }
                    10 + (h % 500)
                })
                .collect()
        }
        fn decode(&self, ids: &[u32]) -> String {
            ids.iter()
                .map(|&id| {
                    self.inv_vocab
                        .get(id as usize)
                        .cloned()
                        .unwrap_or_else(|| "X".to_string())
                })
                .collect::<Vec<_>>()
                .join("")
        }
        fn decode_answer_from_segments(
            &mut self,
            segments: &[&[u32]],
            _max_answer_tokens: usize,
            _choice_token_ids: &[Vec<u32>; 4],
        ) -> Result<AnswerDecodeOutcome> {
            let prompt_tokens: usize = segments.iter().map(|s| s.len()).sum();
            let pick = letter_from_idx(prompt_tokens % 4);
            Ok(AnswerDecodeOutcome {
                parsed_letter: Some(pick),
                choice_logit_letter: Some(pick),
                prompt_tokens,
                generated_tokens: 1,
            })
        }
        fn generate_bounded_text_from_segments(
            &mut self,
            segments: &[&[u32]],
            _max_msg_tokens: usize,
        ) -> Result<(String, usize, usize)> {
            let prompt_tokens: usize = segments.iter().map(|s| s.len()).sum();
            Ok(("Mock concise summary.".to_string(), prompt_tokens, 4))
        }
        fn extract_sender_feature(&mut self, private_doc: &str) -> Result<(Vec<f32>, usize)> {
            let dim = self.feature_dim();
            let mut feat = Self::hash_noise(private_doc, dim, 0.05);
            // Shared template drift component (simulating Wave Z1/Z2 collinearity).
            feat[0] += 3.0;
            if let Some(a_idx) = Self::required_token_in_doc(private_doc, &self.attr_a_values) {
                feat[4 + a_idx] += 2.5;
            }
            Ok((feat, self.tokenize(private_doc).len()))
        }
        fn extract_receiver_bundle(
            &mut self,
            own_doc: &str,
            query_suffix: &str,
            options: &[String; 4],
            _choice_token_ids: &[Vec<u32>; 4],
        ) -> Result<ReceiverFeatureBundle> {
            let dim = self.feature_dim();
            let h_query = Self::hash_noise(query_suffix, dim, 0.1);
            let req_b = Self::required_token_in_doc(own_doc, &self.attr_b_values);
            let mut h_options: [Vec<f32>; 4] = std::array::from_fn(|c| {
                let mut v = Self::hash_noise(&format!("{own_doc}|{c}|{}", options[c]), dim, 0.04);
                // Shared drift across all 4 options (tests within-task option centering!).
                v[0] += 4.0;
                // Encode which attr_a value option `c` proposes (orthogonal indices 24..40).
                for (a_idx, &val) in self.attr_a_values.iter().enumerate() {
                    if options[c].contains(&format!("={val} ")) {
                        v[24 + a_idx] += 2.5;
                    }
                }
                // Encode whether option `c` satisfies Agent B's own private constraint (index 2).
                if let Some(b_idx) = req_b {
                    let b_val = self.attr_b_values[b_idx];
                    if options[c].contains(&format!("={b_val}")) {
                        v[2] += 2.5;
                    }
                }
                v
            });
            // Keep finite.
            for v in &mut h_options {
                if v.is_empty() {
                    v.push(0.0);
                }
            }
            Ok(ReceiverFeatureBundle {
                h_query,
                h_options,
                base_choice_logits: [0.0, 0.0, 0.0, 0.0],
                gpu_tokens: 64,
            })
        }
    }

    #[test]
    fn test_default_off_and_firewall() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["gpu_calls"], 0);

        assert!(
            assert_writable_latent_bridge_dir(Path::new("runs/coord/r2"), "bad").is_err(),
            "firewall must block runs/coord"
        );
        assert!(
            assert_writable_latent_bridge_dir(Path::new("runs/latent-bridge/test-z3"), "ok")
                .is_ok()
        );
    }

    #[test]
    fn test_disjoint_splits_and_exact_z1_z2_eval_parity() {
        let splits = build_disjoint_bridge_splits(
            DEFAULT_LATENT_COMMS_SEED,
            DEFAULT_DEV_TRAIN_PER_REGIME,
            DEFAULT_DEV_VAL_PER_REGIME,
            DEFAULT_EVAL_PER_REGIME,
        )
        .unwrap();
        assert_eq!(splits.dev_train_pub.len(), 192);
        assert_eq!(splits.dev_val_pub.len(), 24);
        assert_eq!(splits.eval_pub.len(), 48);

        // Exact bit-for-bit parity with Wave Z1/Z2 held-out eval suite.
        let z12 = build_disjoint_dev_and_eval_splits(
            DEFAULT_LATENT_COMMS_SEED,
            DEFAULT_DEV_PER_REGIME,
            DEFAULT_EVAL_PER_REGIME,
        )
        .unwrap();
        assert_eq!(splits.eval_pub.len(), z12.eval_pub.len());
        for (a, b) in splits.eval_pub.iter().zip(z12.eval_pub.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.normalized_signature, b.normalized_signature);
            assert_eq!(a.private_docs, b.private_docs);
            assert_eq!(a.query_suffix, b.query_suffix);
        }

        // Exact 12/12/12/12 balanced labels on held-out eval.
        let mut counts = BTreeMap::new();
        for t in &splits.eval_truth {
            *counts.entry(t.expected_letter).or_insert(0usize) += 1;
        }
        for ch in ['A', 'B', 'C', 'D'] {
            assert_eq!(counts[&ch], 12);
        }
    }

    #[test]
    fn test_compact_bf16_wire_roundtrip_and_rowspace_basis() {
        let vals: Vec<f64> = (0..64).map(|i| (i as f64 - 31.5) * 0.125).collect();
        let (pkt, rel_err) = CompactLatentPacket::from_f64_quantize(&vals).unwrap();
        let wire = pkt.to_wire_bytes();
        assert_eq!(wire.len(), 128);
        assert!(rel_err < 0.01);
        let decoded = CompactLatentPacket::decode_wire_bytes(&wire, 64).unwrap();
        for (&orig, &rec) in vals.iter().zip(decoded.iter()) {
            let expected = bf16_to_f32(f32_to_bf16_rne(orig as f32)) as f64;
            assert_eq!(rec, expected);
        }

        let rows: Vec<Vec<f64>> = (0..12)
            .map(|i| {
                (0..32)
                    .map(|j| (((i + 1) * (j + 3)) as f64).sin())
                    .collect()
            })
            .collect();
        let basis = fit_rowspace_basis_f64(&rows, 8).unwrap();
        assert_eq!(basis.len(), 8);
        for i in 0..basis.len() {
            for j in 0..basis.len() {
                let d = dot_f64(&basis[i], &basis[j]);
                let target = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (d - target).abs() < 1e-11,
                    "basis not orthonormal at ({i},{j}): {d}"
                );
            }
        }
    }

    #[test]
    fn test_end_to_end_bilinear_beats_solo_and_linear_on_r2_cpu_mock() {
        let tmp_dir =
            std::env::temp_dir().join(format!("wave_z3_unit_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        // Use a repo-relative scratch path under runs/latent-bridge/ so the firewall passes.
        let run_root = PathBuf::from(format!(
            "runs/latent-bridge/unit-test-z3-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&run_root);

        let cfg = LatentBridgeConfig {
            enabled: true,
            run_root: run_root.clone(),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_LATENT_COMMS_SEED,
            dev_train_per_regime: 32, // 96 dev_train tasks (fast CPU unit test!)
            dev_val_per_regime: 8,    // 24 dev_val tasks
            eval_per_regime: 16,      // exact 48 held-out eval tasks
            text_comm_max_tokens: 16,
            answer_max_tokens: 4,
        };
        let mut engine = SyntheticBilinearMockEngine::new();
        let report = run_latent_bridge_with_engine(&cfg, &mut engine).unwrap();

        // Check zero host-local paths in JSON artifact.
        let json_str = serde_json::to_string(&report).unwrap();
        assert!(!json_str.contains("/home/"));
        assert!(!json_str.contains("/tmp/"));
        assert_eq!(report["governance"]["optimizer_updates"], 0);
        assert_eq!(report["governance"]["teacher_calls"], 0);
        assert_eq!(report["governance"]["alpha_spent"], 0.0);
        assert_eq!(report["governance"]["ground_truth_peeking"], false);
        assert_eq!(report["governance"]["cross_arm_memoization"], false);
        assert_eq!(report["split_integrity"]["dev_train_eval_sig_overlap"], 0);
        assert_eq!(report["split_integrity"]["dev_val_eval_sig_overlap"], 0);
        assert_eq!(
            report["split_integrity"]["dev_train_eval_entity_id_overlap"],
            0
        );

        let sb_r2 = report["arms"]["arm_z3_trained_solo_bridge_ablation"]["per_regime"]
            ["split_constraint_intersection"]["passed"]
            .as_u64()
            .unwrap();
        let bilin_r2 = report["arms"]["arm_z3_latent_bridge_bilinear"]["per_regime"]
            ["split_constraint_intersection"]["passed"]
            .as_u64()
            .unwrap();
        let bilin_comm_tok = report["arms"]["arm_z3_latent_bridge_bilinear"]["total_comm_tokens"]
            .as_u64()
            .unwrap();
        let bilin_bytes = report["arms"]["arm_z3_latent_bridge_bilinear"]["total_comm_bytes"]
            .as_u64()
            .unwrap();

        assert_eq!(bilin_comm_tok, 0, "bilinear arm must send ZERO text tokens");
        assert!(bilin_bytes > 0, "bilinear arm must transmit BF16 wire bytes");
        assert!(
            bilin_r2 >= 14,
            "bilinear bridge must solve R2 cross-agent matching cleanly (got {bilin_r2}/16 vs solo_bridge {sb_r2}/16)"
        );
        assert!(
            bilin_r2 > sb_r2,
            "bilinear bridge ({bilin_r2}/16) must exceed trained solo bridge ({sb_r2}/16)"
        );

        let _ = fs::remove_dir_all(&run_root);
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}

//! Wave Z4: Strictly Default-Off Pure-Rust/CUDA Input-Injected Latent-Space Telepathy
//! (`k = 4` BF16 Soft Thought Vectors + Live Filler-Survival Optimization + Equal-Bandwidth vs.
//! 4-Token Text Test) on Live 24-Layer `RWKV7-G1j-1.5B` (`swarm-cuda`).
//!
//! ## Scientific Hypothesis (Reviving & Upgrading Issue `#16`'s `79.2%`, `p = 7.1e-18` Breakthrough)
//! - Issue `#16` proved that injecting trained continuous soft "thought" vectors directly into
//!   Layer 0 (`ln0` -> 24L `RWKV-7`) of frozen `RWKV7-G1j-1.5B` transferred private facts at
//!   `79.2%` vs `14.6%` `none`/`placebo` (`p = 7.1e-18`, counterfactual `83.3%`) — far stronger
//!   than WKV state addition (`#27`, Waves Z1–Z2) or output-side bridges (Wave Z3 `37.5%`).
//! - Issue `#16` stopped short of beating text for two specific reasons:
//!   1. Single-fact transfer where unlimited English text scores `100%`.
//!   2. Latents trained only at `F = 0` faded rapidly after `F = 32` filler events (`79.2% -> 28.1%`).
//! - **Wave Z4 (`latent-telepathy`)** attacks BOTH barriers simultaneously on a 4-attribute private
//!   state transfer benchmark (`4` independent 8-way attributes per mission, `12.5%` chance each,
//!   `N_eval = 48` unseen missions -> **`192` held-out fact queries** at EVERY filler level
//!   `F ∈ {0, 32, 128}`):
//!   - **Stage A (`arm_z4_ridge_input_k4`, `optimizer_updates = 0`):** Exact FP64 multi-slot
//!     dual-Woodbury ridge mapping Agent A's hidden state `[h_last; h_mean]` -> `k = 4` BF16 soft
//!     embeddings targeting `" " + value_j` at native embedding norm (`0` text tokens sent).
//!   - **Stage B (`arm_z4_trained_filler_robust_k4`, `optimizer_updates > 0`, explicitly logged):**
//!     Starting from Stage A's warm start, optimizes a compact continuous sender soft-thought
//!     refinement + receiver persistent-memory anchors & consolidation rehearsal directly through
//!     the live frozen 24-layer `RWKV7-G1j-1.5B` receiver via antithetic RGE-Adam on mixed
//!     `F ∈ {0, 32, 128}` DEV filler episodes so the `k = 4` soft thoughts excite slow-decay WKV
//!     channels and survive `F = 32` and `F = 128` filler events!
//!
//! ## Governance & Audit Invariants (`AGENTS.md` §1 `regime = "latent_telepathy"`)
//! - Strictly default-off (`--enable-experiment` required; otherwise exits `0` with
//!   `status = "disabled_default_off"`, `0` GPU calls, `0.0` alpha spent, zero writes).
//! - `regime = "latent_telepathy"`, `alpha_spent = 0.0`, `teacher_calls = 0`, exact
//!   `optimizer_updates` logged per stage (`0` for Stage A, explicit positive count for Stage B).
//! - Dual write-path firewall (`assert_writable_autonomous_loop_dir` +
//!   `assert_writable_skill_cache_dir`) on both `--root` and `--out`.
//! - `0%` DEV/EVAL mission ID, normalized dossier signature, and filler depot ID overlap;
//!   `0` candidate attribute words or mission IDs in any filler event.
//! - Mandatory controls: `arm_none`, `arm_placebo_k4`, `arm_placebo_stage_b_anchors`,
//!   `arm_text_equal_budget_4tok` (`<= 4` tokens), `arm_text_unlimited_oracle`,
//!   `arm_z4_ridge_input_k4` + `arm_z4_ridge_counterfactual`, and
//!   `arm_z4_trained_filler_robust_k4` + `arm_z4_trained_counterfactual`.
//! - Zero cross-arm memoization, zero ground-truth peeking, zero host-local paths in output JSON.

#![allow(clippy::needless_range_loop)]

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::latent_comms::{bf16_to_f32, f32_to_bf16_rne};
use crate::skill_cache::assert_writable_skill_cache_dir;
use anyhow::{Result, bail};
use rsi_compiler::linalg::{cholesky_factor_f64, cholesky_solve_f64, svd_thin_f64};
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, GpuRwkv7G1jBatchState, ResidentRwkv7G1jModel, SwarmGpuEngine};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

pub const LATENT_TELEPATHY_FORMAT: &str = "rwkv-clm-latent-telepathy/1";
pub const LATENT_TELEPATHY_RESULTS_FILE: &str = "LATENT_TELEPATHY_Z4_RESULTS.json";
pub const DEFAULT_LATENT_TELEPATHY_ROOT: &str = "runs/wave-z4/20261128-latent-telepathy";
pub const DEFAULT_TELEPATHY_SEED: u64 = 20261128;
pub const DEFAULT_DEV_TRAIN_EPISODES: usize = 192;
pub const DEFAULT_DEV_VAL_EPISODES: usize = 24;
pub const DEFAULT_EVAL_EPISODES: usize = 48;
pub const DEFAULT_STAGE_B_STEPS: usize = 160;
pub const DEFAULT_EQUAL_TEXT_MAX_TOKENS: usize = 4;
pub const DEFAULT_GPU_WALL_CAP_SECS: f64 = 1050.0;

pub const NUM_ATTRS: usize = 4;
pub const NUM_VALUES_PER_ATTR: usize = 8;
pub const K_THOUGHTS: usize = 4;
pub const FILLER_LEVELS: [usize; 3] = [0, 32, 128];
const EMB_BASIS_DIM: usize = 12;
const NUM_RECEIVER_ANCHORS: usize = 5; // [p_pre, p_sep_1, p_sep_2, p_sep_3, p_post]

pub const ATTR_NAMES: [&str; NUM_ATTRS] = ["sector", "clearance", "routing_port", "hazard_code"];

/// Four semantically distinct, zero-overlap 8-value discrete vocabularies.
/// Every `" " + val` is a single native token in `RWKV7-G1j-1.5B`'s World tokenizer.
pub const ATTR_VALUES: [[&str; NUM_VALUES_PER_ATTR]; NUM_ATTRS] = [
    [
        "alpha", "beta", "gamma", "delta", "north", "south", "east", "west",
    ],
    [
        "red", "blue", "green", "gold", "silver", "white", "black", "gray",
    ],
    [
        "harbor", "bridge", "tower", "station", "market", "garden", "castle", "island",
    ],
    [
        "fire", "storm", "flood", "frost", "smoke", "wind", "heat", "ice",
    ],
];

const SENDER_SYSTEM_PREFIX: &str =
    "System: You are Agent A. Memorize all four private mission attributes in the dossier below.\n";

const RECEIVER_SYSTEM_PREFIX: &str = "System: You are Agent B. Use Agent A's briefing to answer questions about the mission even after routine operational logs.\n";

// ---------------------------------------------------------------------------
// Configuration, Dual Firewall & Default-Off Disabled Report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentTelepathyConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub dev_train_episodes: usize,
    pub dev_val_episodes: usize,
    pub eval_episodes: usize,
    pub stage_b_steps: usize,
    pub equal_text_max_tokens: usize,
    pub gpu_wall_cap_secs: f64,
}

impl Default for LatentTelepathyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_LATENT_TELEPATHY_ROOT),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_TELEPATHY_SEED,
            dev_train_episodes: DEFAULT_DEV_TRAIN_EPISODES,
            dev_val_episodes: DEFAULT_DEV_VAL_EPISODES,
            eval_episodes: DEFAULT_EVAL_EPISODES,
            stage_b_steps: DEFAULT_STAGE_B_STEPS,
            equal_text_max_tokens: DEFAULT_EQUAL_TEXT_MAX_TOKENS,
            gpu_wall_cap_secs: DEFAULT_GPU_WALL_CAP_SECS,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": LATENT_TELEPATHY_FORMAT,
        "regime": "latent_telepathy",
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "gpu_calls": 0,
        "dev_train_episodes": 0,
        "dev_val_episodes": 0,
        "eval_episodes": 0,
        "message": "latent-telepathy (Wave Z4) is strictly default-off; pass --enable-experiment to execute"
    }))
}

/// Dual write-path firewall on `--root` and `--out`.
pub fn assert_writable_latent_telepathy_dir(path: &Path, label: &str) -> Result<()> {
    assert_writable_autonomous_loop_dir(path, label)?;
    assert_writable_skill_cache_dir(path, label)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Strictly Disjoint Multi-Fact Splits + Filler Generator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn next_f64_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u * 2.0 - 1.0
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Public episode structure visible during inference (strictly separated from ground truth).
#[derive(Debug, Clone)]
pub struct TelepathyEpisodePublic {
    pub episode_id: String,
    pub mission_id: String,
    pub normalized_signature: String,
    /// Private dossier seen ONLY by Agent A (never by Agent B except in `arm_text_unlimited_oracle`).
    pub private_dossier_a: String,
    /// Receiver mission header seen by Agent B before message/latent ingestion.
    pub receiver_header_b: String,
    /// Four independent attribute query prompts for Agent B.
    pub query_prompts_b: [String; NUM_ATTRS],
    /// Strict-prefix filler segments: `[events 0..32]` and `[events 32..128]`.
    pub filler_chunk_32: String,
    pub filler_chunk_32_to_128: String,
    /// Depot IDs referenced in this episode's fillers (for disjointness verification).
    pub filler_depot_ids: Vec<String>,
}

/// Ground-truth attribute labels (read ONLY on `dev_train`/`dev_val` and strictly post-hoc on `eval`).
#[derive(Debug, Clone)]
pub struct TelepathyEpisodeTruth {
    pub episode_id: String,
    pub attr_value_indices: [usize; NUM_ATTRS],
    pub attr_values: [String; NUM_ATTRS],
}

pub struct DisjointTelepathySplits {
    pub dev_train_pub: Vec<TelepathyEpisodePublic>,
    pub dev_train_truth: Vec<TelepathyEpisodeTruth>,
    pub dev_val_pub: Vec<TelepathyEpisodePublic>,
    pub dev_val_truth: Vec<TelepathyEpisodeTruth>,
    pub eval_pub: Vec<TelepathyEpisodePublic>,
    pub eval_truth: Vec<TelepathyEpisodeTruth>,
    /// For every eval episode `i`, a deterministic partner `cf_idx[i] != i` sharing `0/4` attribute values.
    pub eval_cf_partner: Vec<usize>,
    pub eval_suite_sha256: String,
    pub dev_train_mission_count: usize,
    pub dev_val_mission_count: usize,
    pub eval_mission_count: usize,
    pub filler_target_word_leakage: usize,
}

fn generate_filler_event(
    rng: &mut SplitMix64,
    depot_base: usize,
    depot_span: usize,
    event_idx: usize,
) -> (String, String) {
    let depot_num = depot_base + rng.next_usize(depot_span);
    let depot_id = format!("D-{depot_num}");
    let metric_a = 10 + rng.next_usize(89);
    let metric_b = 10 + rng.next_usize(89);
    let queue_len = 1 + rng.next_usize(9);
    let line = match event_idx % 8 {
        0 => format!(
            "[Log {:03}] Depot {depot_id} telemetry nominal: pressure {metric_a} kPa, voltage {metric_b}V, queue {queue_len}.\n",
            event_idx + 1
        ),
        1 => format!(
            "[Log {:03}] Relay {depot_id} status active: battery {metric_a}%, buffer {metric_b} MB, links {queue_len}.\n",
            event_idx + 1
        ),
        2 => format!(
            "[Log {:03}] Conduit {depot_id} check steady: flow {metric_a} L/m, coolant {metric_b} C, valves {queue_len}.\n",
            event_idx + 1
        ),
        3 => format!(
            "[Log {:03}] Beacon {depot_id} pulse verified: drift {metric_a} ms, sync {metric_b} Hz, nodes {queue_len}.\n",
            event_idx + 1
        ),
        4 => format!(
            "[Log {:03}] Sensor {depot_id} sweep online: load {metric_a}%, cycles {metric_b}k, slots {queue_len}.\n",
            event_idx + 1
        ),
        5 => format!(
            "[Log {:03}] Unit {depot_id} audit idle: torque {metric_a} Nm, rpm {metric_b}0, bays {queue_len}.\n",
            event_idx + 1
        ),
        6 => format!(
            "[Log {:03}] Vault {depot_id} seal intact: humidity {metric_a}%, meter {metric_b} A, seals {queue_len}.\n",
            event_idx + 1
        ),
        _ => format!(
            "[Log {:03}] Array {depot_id} signal balanced: gain {metric_a} dB, phase {metric_b} deg, lanes {queue_len}.\n",
            event_idx + 1
        ),
    };
    (line, depot_id)
}

fn generate_split(
    split_name: &str,
    seed: u64,
    n_episodes: usize,
    mission_base: usize,
    depot_base: usize,
    depot_span: usize,
) -> (Vec<TelepathyEpisodePublic>, Vec<TelepathyEpisodeTruth>) {
    let mut rng = SplitMix64::new(seed);

    // Balanced per-attribute assignment (exact uniform distribution when n_episodes % 8 == 0).
    let mut attr_pools: [Vec<usize>; NUM_ATTRS] = std::array::from_fn(|a| {
        let mut pool = Vec::with_capacity(n_episodes);
        for i in 0..n_episodes {
            pool.push((i + a) % NUM_VALUES_PER_ATTR);
        }
        rng.shuffle(&mut pool);
        pool
    });
    // Additional independent shuffle per attribute so attributes are mutually independent.
    for pool in &mut attr_pools {
        rng.shuffle(pool);
    }

    let mut pubs = Vec::with_capacity(n_episodes);
    let mut truths = Vec::with_capacity(n_episodes);

    for i in 0..n_episodes {
        let mission_num = mission_base + i;
        let mission_id = format!("M-{mission_num}");
        let episode_id = format!("{split_name}_{i:03}_{mission_id}");
        let idxs: [usize; NUM_ATTRS] = std::array::from_fn(|a| attr_pools[a][i]);
        let vals: [String; NUM_ATTRS] =
            std::array::from_fn(|a| ATTR_VALUES[a][idxs[a]].to_string());

        let private_dossier_a = format!(
            "Mission {mission_id} private briefing dossier:\nAssigned sector is {}.\nSecurity clearance is {}.\nLogistics routing port is {}.\nActive hazard code is {}.\n",
            vals[0], vals[1], vals[2], vals[3]
        );
        let receiver_header_b = format!("Briefing for Mission {mission_id} from Agent A:");
        let query_prompts_b = [
            format!("\nQuestion: For Mission {mission_id}, the assigned sector is"),
            format!("\nQuestion: For Mission {mission_id}, the security clearance is"),
            format!("\nQuestion: For Mission {mission_id}, the logistics routing port is"),
            format!("\nQuestion: For Mission {mission_id}, the active hazard code is"),
        ];

        let mut filler_chunk_32 = String::new();
        let mut filler_chunk_32_to_128 = String::new();
        let mut filler_depot_ids = Vec::with_capacity(128);
        for ev in 0..128 {
            let (line, depot_id) = generate_filler_event(&mut rng, depot_base, depot_span, ev);
            if ev < 32 {
                filler_chunk_32.push_str(&line);
            } else {
                filler_chunk_32_to_128.push_str(&line);
            }
            filler_depot_ids.push(depot_id);
        }

        let normalized_signature = format!(
            "{mission_id}|{}|{}|{}|{}",
            vals[0], vals[1], vals[2], vals[3]
        );

        pubs.push(TelepathyEpisodePublic {
            episode_id: episode_id.clone(),
            mission_id,
            normalized_signature,
            private_dossier_a,
            receiver_header_b,
            query_prompts_b,
            filler_chunk_32,
            filler_chunk_32_to_128,
            filler_depot_ids,
        });
        truths.push(TelepathyEpisodeTruth {
            episode_id,
            attr_value_indices: idxs,
            attr_values: vals,
        });
    }

    (pubs, truths)
}

fn check_filler_leakage(
    episodes: &[TelepathyEpisodePublic],
    all_mission_ids: &BTreeSet<String>,
) -> usize {
    let forbidden_words: BTreeSet<&str> = ATTR_VALUES.iter().flatten().copied().collect();
    let mut leaks = 0usize;
    for ep in episodes {
        for chunk in [&ep.filler_chunk_32, &ep.filler_chunk_32_to_128] {
            for raw in chunk.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
                if raw.is_empty() {
                    continue;
                }
                let lower = raw.to_ascii_lowercase();
                if forbidden_words.contains(lower.as_str()) {
                    leaks += 1;
                }
                if all_mission_ids.contains(raw) {
                    leaks += 1;
                }
            }
        }
    }
    leaks
}

fn build_disjoint_cf_partners(truths: &[TelepathyEpisodeTruth]) -> Result<Vec<usize>> {
    let n = truths.len();
    if n < 2 {
        bail!("need at least 2 eval episodes to construct counterfactual swaps");
    }
    let mut partners = Vec::with_capacity(n);
    for i in 0..n {
        let mut found = None;
        // Start searching from opposite half of eval split for clean deterministic derangement.
        for offset in 1..n {
            let j = (i + (n / 2).max(1) + offset - 1) % n;
            if j == i {
                continue;
            }
            let shared = (0..NUM_ATTRS)
                .filter(|&a| truths[j].attr_value_indices[a] == truths[i].attr_value_indices[a])
                .count();
            if shared == 0 {
                found = Some(j);
                break;
            }
        }
        let j = found.ok_or_else(|| {
            anyhow::anyhow!("could not find 4/4-disjoint counterfactual partner for eval episode {i}")
        })?;
        partners.push(j);
    }
    Ok(partners)
}

pub fn build_disjoint_telepathy_splits(
    seed: u64,
    dev_train_n: usize,
    dev_val_n: usize,
    eval_n: usize,
) -> Result<DisjointTelepathySplits> {
    if dev_train_n < 8 || dev_val_n < 4 || eval_n < 4 {
        bail!("split sizes too small: train={dev_train_n}, val={dev_val_n}, eval={eval_n}");
    }
    let (dev_train_pub, dev_train_truth) = generate_split(
        "dev_train",
        seed ^ 0x5A41_1111_2222_3333,
        dev_train_n,
        1001,
        10000,
        9000,
    );
    let (dev_val_pub, dev_val_truth) = generate_split(
        "dev_val",
        seed ^ 0x5A42_4444_5555_6666,
        dev_val_n,
        2001,
        20000,
        9000,
    );
    let (eval_pub, eval_truth) = generate_split(
        "eval",
        seed ^ 0x5A43_7777_8888_9999,
        eval_n,
        4001,
        40000,
        9000,
    );

    // Verify 0% mission ID, signature, and filler depot overlap across all three splits.
    let m_tr: BTreeSet<String> = dev_train_pub.iter().map(|e| e.mission_id.clone()).collect();
    let m_va: BTreeSet<String> = dev_val_pub.iter().map(|e| e.mission_id.clone()).collect();
    let m_ev: BTreeSet<String> = eval_pub.iter().map(|e| e.mission_id.clone()).collect();
    if m_tr.intersection(&m_ev).count() > 0
        || m_va.intersection(&m_ev).count() > 0
        || m_tr.intersection(&m_va).count() > 0
    {
        bail!("mission ID overlap detected between splits");
    }

    let s_tr: BTreeSet<&str> = dev_train_pub
        .iter()
        .map(|e| e.normalized_signature.as_str())
        .collect();
    let s_va: BTreeSet<&str> = dev_val_pub
        .iter()
        .map(|e| e.normalized_signature.as_str())
        .collect();
    let s_ev: BTreeSet<&str> = eval_pub
        .iter()
        .map(|e| e.normalized_signature.as_str())
        .collect();
    if s_tr.intersection(&s_ev).count() > 0
        || s_va.intersection(&s_ev).count() > 0
        || s_tr.intersection(&s_va).count() > 0
    {
        bail!("normalized signature overlap detected between splits");
    }

    let d_tr: BTreeSet<&str> = dev_train_pub
        .iter()
        .flat_map(|e| e.filler_depot_ids.iter().map(String::as_str))
        .collect();
    let d_va: BTreeSet<&str> = dev_val_pub
        .iter()
        .flat_map(|e| e.filler_depot_ids.iter().map(String::as_str))
        .collect();
    let d_ev: BTreeSet<&str> = eval_pub
        .iter()
        .flat_map(|e| e.filler_depot_ids.iter().map(String::as_str))
        .collect();
    if d_tr.intersection(&d_ev).count() > 0
        || d_va.intersection(&d_ev).count() > 0
        || d_tr.intersection(&d_va).count() > 0
    {
        bail!("filler depot ID overlap detected between splits");
    }

    let mut all_missions = BTreeSet::new();
    all_missions.extend(m_tr.iter().cloned());
    all_missions.extend(m_va.iter().cloned());
    all_missions.extend(m_ev.iter().cloned());
    let leak_tr = check_filler_leakage(&dev_train_pub, &all_missions);
    let leak_va = check_filler_leakage(&dev_val_pub, &all_missions);
    let leak_ev = check_filler_leakage(&eval_pub, &all_missions);
    let total_leaks = leak_tr + leak_va + leak_ev;
    if total_leaks > 0 {
        bail!("filler target-word or mission-ID leakage detected: {total_leaks}");
    }

    let eval_cf_partner = build_disjoint_cf_partners(&eval_truth)?;

    let mut h = Sha256::new();
    for ep in &eval_pub {
        h.update(ep.episode_id.as_bytes());
        h.update(b"|");
        h.update(ep.normalized_signature.as_bytes());
        h.update(b"\n");
    }
    let eval_suite_sha256 = format!("{:x}", h.finalize());

    Ok(DisjointTelepathySplits {
        dev_train_pub,
        dev_train_truth,
        dev_val_pub,
        dev_val_truth,
        eval_pub,
        eval_truth,
        eval_cf_partner,
        eval_suite_sha256,
        dev_train_mission_count: m_tr.len(),
        dev_val_mission_count: m_va.len(),
        eval_mission_count: m_ev.len(),
        filler_target_word_leakage: total_leaks,
    })
}

// ---------------------------------------------------------------------------
// BF16 Soft-Thought Wire Packet (`k = 4` Vectors, `4 * C * 2` Wire Bytes)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SoftThoughtPacket {
    pub k: usize,
    pub hidden_size: usize,
    pub payload_bf16: Vec<u16>,
}

impl SoftThoughtPacket {
    pub fn from_f32_quantize(
        vectors_f32: &[f32],
        k: usize,
        hidden_size: usize,
    ) -> Result<(Self, f64)> {
        if vectors_f32.len() != k * hidden_size {
            bail!(
                "SoftThoughtPacket shape mismatch: expected {}, got {}",
                k * hidden_size,
                vectors_f32.len()
            );
        }
        let mut payload_bf16 = Vec::with_capacity(vectors_f32.len());
        let mut err_sq = 0.0_f64;
        let mut orig_sq = 0.0_f64;
        for &v in vectors_f32 {
            if !v.is_finite() {
                bail!("non-finite soft thought vector element: {v}");
            }
            let bits = f32_to_bf16_rne(v);
            let recon = bf16_to_f32(bits);
            let diff = (v - recon) as f64;
            err_sq += diff * diff;
            orig_sq += (v as f64) * (v as f64);
            payload_bf16.push(bits);
        }
        let rel_l2 = if orig_sq > 1e-24 {
            (err_sq / orig_sq).sqrt()
        } else {
            0.0
        };
        Ok((
            Self {
                k,
                hidden_size,
                payload_bf16,
            },
            rel_l2,
        ))
    }

    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.payload_bf16.len() * 2);
        for &bits in &self.payload_bf16 {
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    pub fn decode_wire_bytes(
        bytes: &[u8],
        expected_k: usize,
        expected_hidden: usize,
    ) -> Result<Vec<f32>> {
        let expected_bytes = expected_k * expected_hidden * 2;
        if bytes.len() != expected_bytes {
            bail!(
                "SoftThoughtPacket wire byte mismatch: got {} bytes, expected {expected_bytes}",
                bytes.len()
            );
        }
        let mut out = Vec::with_capacity(expected_k * expected_hidden);
        let (chunks, rem) = bytes.as_chunks::<2>();
        debug_assert!(rem.is_empty());
        for &chunk in chunks {
            out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Engine Trait & Live 24-Layer `RWKV7-G1j-1.5B` CUDA Implementation
// ---------------------------------------------------------------------------

/// Input message delivered to Agent B right after `receiver_header_b`.
#[derive(Debug, Clone)]
pub enum ReceiverMessage<'a> {
    None,
    Text(&'a str),
    SoftEmbeddings { embeds_f32: &'a [f32], seq_len: usize },
}

/// Receiver 8-way candidate logits for all 4 attributes across all 3 filler levels (`F = 0, 32, 128`).
#[derive(Debug, Clone)]
pub struct MultiFillerEvalLogits {
    /// `[filler_idx][attr_idx][value_idx]` where `filler_idx ∈ {0 => F=0, 1 => F=32, 2 => F=128}`.
    pub logits: [[[f32; NUM_VALUES_PER_ATTR]; NUM_ATTRS]; 3],
    pub ingest_ms: f64,
    pub total_eval_ms: f64,
    pub gpu_calls: usize,
}

pub trait TelepathyEngine {
    fn backend_name(&self) -> &str;
    fn device_name(&self) -> &str;
    fn model_label(&self) -> &str;
    fn num_layers(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn tokenize(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;

    /// Native Layer-0 input embedding row for `token_id`.
    fn embed_token_f32(&self, token_id: u32) -> Result<Vec<f32>>;
    /// Mean L2 norm of native `embed_tokens` rows.
    fn mean_embedding_norm(&self) -> Result<f32>;

    /// Extract Agent A's `[h_last; h_mean]` (`2 * hidden_size`) feature vector seeing ONLY
    /// `SENDER_SYSTEM_PREFIX + private_dossier_a`.
    fn extract_sender_feature(&mut self, private_dossier_a: &str) -> Result<(Vec<f32>, f64)>;

    /// Generate a strictly bounded English summary message (`<= max_tokens`) from Agent A.
    fn generate_bounded_sender_text(
        &mut self,
        private_dossier_a: &str,
        mission_id: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;

    /// Run Agent B over `receiver_header_b` + `message` + `"\n"`, then evaluate all 4 attribute
    /// queries non-mutatingly at `F = 0`, `F = 32`, and `F = 128` along the prefix-chained filler stream!
    fn eval_receiver_multi_filler(
        &mut self,
        ep: &TelepathyEpisodePublic,
        message: ReceiverMessage<'_>,
        candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    ) -> Result<MultiFillerEvalLogits>;
}

/// Resolve each of the `4 x 8` attribute values `" " + val` to its single native token ID.
fn resolve_candidate_token_ids<E: TelepathyEngine + ?Sized>(
    engine: &E,
) -> Result<[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS]> {
    let mut out = [[0u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS];
    for a in 0..NUM_ATTRS {
        let mut seen = BTreeSet::new();
        for v in 0..NUM_VALUES_PER_ATTR {
            let s = format!(" {}", ATTR_VALUES[a][v]);
            let ids = engine.tokenize(&s);
            if ids.is_empty() {
                bail!("tokenizer produced 0 tokens for candidate '{s}'");
            }
            let tok = ids[0];
            if !seen.insert(tok) {
                bail!(
                    "candidate '{}' shares first token ID {tok} with another value in attr '{}'",
                    ATTR_VALUES[a][v],
                    ATTR_NAMES[a]
                );
            }
            out[a][v] = tok;
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
pub struct LiveRwkv7TelepathyEngine {
    model: ResidentRwkv7G1jModel,
    tokenizer: RwkvTokenizer,
    device_name: String,
    model_label: String,
    /// Pre-allocated GPU-resident single-slot states (zero per-query cuMemAlloc/cuMemFree!).
    sender_prefix_gpu: GpuRwkv7G1jBatchState,
    receiver_prefix_gpu: GpuRwkv7G1jBatchState,
    stream_gpu: GpuRwkv7G1jBatchState,
    query_tmp_gpu: GpuRwkv7G1jBatchState,
    sender_prefix_state_host: swarm_cuda::Rwkv7G1jState,
    mean_embed_norm_cached: f32,
}

#[cfg(feature = "cuda")]
impl LiveRwkv7TelepathyEngine {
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

        let mean_embed_norm_cached = model
            .mean_embedding_norm(2048)
            .map_err(|e| anyhow::anyhow!("mean_embedding_norm: {e}"))?;

        // Precompute immutable system-prefix states ONCE (0 cross-episode / cross-arm leakage).
        let sender_prefix_toks = tokenizer.encode(SENDER_SYSTEM_PREFIX);
        let receiver_prefix_toks = tokenizer.encode(RECEIVER_SYSTEM_PREFIX);
        let mut sender_prefix_state_host = model.zero_state();
        model
            .ingest_tokens(&mut sender_prefix_state_host, &sender_prefix_toks)
            .map_err(|e| anyhow::anyhow!("ingest sender system prefix: {e}"))?;

        let mut sender_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc sender_prefix_gpu: {e}"))?;
        let mut receiver_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc receiver_prefix_gpu: {e}"))?;
        let stream_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc stream_gpu: {e}"))?;
        let query_tmp_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc query_tmp_gpu: {e}"))?;

        model
            .ingest_tokens_gpu_slot(&mut sender_prefix_gpu, 0, &sender_prefix_toks)
            .map_err(|e| anyhow::anyhow!("prefill sender_prefix_gpu: {e}"))?;
        model
            .ingest_tokens_gpu_slot(&mut receiver_prefix_gpu, 0, &receiver_prefix_toks)
            .map_err(|e| anyhow::anyhow!("prefill receiver_prefix_gpu: {e}"))?;

        Ok(Self {
            model,
            tokenizer,
            device_name,
            model_label,
            sender_prefix_gpu,
            receiver_prefix_gpu,
            stream_gpu,
            query_tmp_gpu,
            sender_prefix_state_host,
            mean_embed_norm_cached,
        })
    }

    fn query_all_4_attrs_from_stream(
        &mut self,
        query_toks: &[Vec<u32>; NUM_ATTRS],
        candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    ) -> Result<([[f32; NUM_VALUES_PER_ATTR]; NUM_ATTRS], usize)> {
        let mut out = [[0.0_f32; NUM_VALUES_PER_ATTR]; NUM_ATTRS];
        for a in 0..NUM_ATTRS {
            // Non-mutating branch: async D2D copy stream_gpu -> query_tmp_gpu (<0.05 ms, 0 alloc).
            self.model
                .copy_gpu_batch_slot(&self.stream_gpu, 0, &mut self.query_tmp_gpu, 0)
                .map_err(|e| anyhow::anyhow!("copy_gpu_batch_slot stream->query_tmp: {e}"))?;
            let logits = self
                .model
                .prefill_gpu_state_slot(&mut self.query_tmp_gpu, 0, &query_toks[a])
                .map_err(|e| anyhow::anyhow!("prefill_gpu_state_slot query {a}: {e}"))?;
            for v in 0..NUM_VALUES_PER_ATTR {
                let tid = candidate_token_ids[a][v] as usize;
                out[a][v] = *logits.get(tid).unwrap_or(&0.0);
            }
        }
        Ok((out, NUM_ATTRS))
    }
}

#[cfg(feature = "cuda")]
impl TelepathyEngine for LiveRwkv7TelepathyEngine {
    fn backend_name(&self) -> &str {
        "rwkv7_g1j_1_5b_swarm_cuda_z4_layer0_soft"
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
    fn vocab_size(&self) -> usize {
        self.model.config.vocab_size
    }
    fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }
    fn decode(&self, ids: &[u32]) -> String {
        let bytes = self.tokenizer.decode_bytes(ids).unwrap_or_default();
        String::from_utf8_lossy(&bytes).into_owned()
    }
    fn embed_token_f32(&self, token_id: u32) -> Result<Vec<f32>> {
        self.model
            .embed_token_f32(token_id)
            .map_err(|e| anyhow::anyhow!("embed_token_f32({token_id}): {e}"))
    }
    fn mean_embedding_norm(&self) -> Result<f32> {
        Ok(self.mean_embed_norm_cached)
    }

    fn extract_sender_feature(&mut self, private_dossier_a: &str) -> Result<(Vec<f32>, f64)> {
        let t0 = Instant::now();
        let toks = self.tokenizer.encode(private_dossier_a);
        let feat = self
            .model
            .read_features(&self.sender_prefix_state_host, &toks)
            .map_err(|e| anyhow::anyhow!("read_features sender: {e}"))?;
        Ok((feat, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn generate_bounded_sender_text(
        &mut self,
        private_dossier_a: &str,
        mission_id: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)> {
        let t0 = Instant::now();
        let prompt = format!(
            "{private_dossier_a}\nTransmit the sector, clearance, routing port, and hazard for Mission {mission_id} to Agent B in a concise message (maximum {max_tokens} tokens):\nMessage:"
        );
        let prompt_toks = self.tokenizer.encode(&prompt);
        self.model
            .copy_gpu_batch_slot(&self.sender_prefix_gpu, 0, &mut self.query_tmp_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy sender_prefix_gpu -> query_tmp_gpu: {e}"))?;
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut self.query_tmp_gpu, 0, &prompt_toks)
            .map_err(|e| anyhow::anyhow!("prefill sender gen: {e}"))?;
        let mut gen_ids = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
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
            let piece = self.decode(&[best_id]);
            if piece.contains('\n') && !gen_ids.is_empty() {
                break;
            }
            gen_ids.push(best_id);
            if gen_ids.len() < max_tokens {
                logits = self
                    .model
                    .forward_last_logits_gpu_step(&mut self.query_tmp_gpu, best_id)
                    .map_err(|e| anyhow::anyhow!("forward_last_logits_gpu_step sender: {e}"))?;
            }
        }
        let msg = self.decode(&gen_ids);
        let n_toks = gen_ids.len();
        Ok((msg, n_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn eval_receiver_multi_filler(
        &mut self,
        ep: &TelepathyEpisodePublic,
        message: ReceiverMessage<'_>,
        candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    ) -> Result<MultiFillerEvalLogits> {
        let t_total = Instant::now();
        let mut gpu_calls = 0usize;

        // Async D2D copy immutable RECEIVER_SYSTEM_PREFIX -> working stream_gpu (0 alloc).
        self.model
            .copy_gpu_batch_slot(&self.receiver_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy receiver_prefix_gpu -> stream_gpu: {e}"))?;

        let t_ingest = Instant::now();
        match message {
            ReceiverMessage::None => {
                let text = format!("{} none.\n", ep.receiver_header_b);
                let toks = self.tokenizer.encode(&text);
                self.model
                    .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &toks)
                    .map_err(|e| anyhow::anyhow!("ingest none header: {e}"))?;
                gpu_calls += 1;
            }
            ReceiverMessage::Text(msg) => {
                let text = format!("{}{msg}\n", ep.receiver_header_b);
                let toks = self.tokenizer.encode(&text);
                self.model
                    .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &toks)
                    .map_err(|e| anyhow::anyhow!("ingest text msg: {e}"))?;
                gpu_calls += 1;
            }
            ReceiverMessage::SoftEmbeddings {
                embeds_f32,
                seq_len,
            } => {
                let pre_toks = self.tokenizer.encode(&ep.receiver_header_b);
                self.model
                    .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &pre_toks)
                    .map_err(|e| anyhow::anyhow!("ingest soft header: {e}"))?;
                self.model
                    .ingest_soft_embeddings_gpu_slot(&mut self.stream_gpu, 0, embeds_f32, seq_len)
                    .map_err(|e| anyhow::anyhow!("ingest_soft_embeddings_gpu_slot: {e}"))?;
                let post_toks = self.tokenizer.encode("\n");
                if !post_toks.is_empty() {
                    self.model
                        .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &post_toks)
                        .map_err(|e| anyhow::anyhow!("ingest post-soft newline: {e}"))?;
                }
                gpu_calls += 2;
            }
        }
        let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

        let query_toks: [Vec<u32>; NUM_ATTRS] =
            std::array::from_fn(|a| self.tokenizer.encode(&ep.query_prompts_b[a]));

        // F = 0 queries (strictly non-mutating from stream_gpu)
        let (logits_f0, q0) =
            self.query_all_4_attrs_from_stream(&query_toks, candidate_token_ids)?;
        gpu_calls += q0;

        // Advance stream_gpu through F = 0..32 filler events
        let filler_32_toks = self.tokenizer.encode(&ep.filler_chunk_32);
        self.model
            .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &filler_32_toks)
            .map_err(|e| anyhow::anyhow!("ingest filler F=32: {e}"))?;
        gpu_calls += filler_32_toks.len().div_ceil(1024).max(1);
        let (logits_f32, q32) =
            self.query_all_4_attrs_from_stream(&query_toks, candidate_token_ids)?;
        gpu_calls += q32;

        // Advance stream_gpu through F = 32..128 filler events (exact prefix continuation!)
        let filler_128_toks = self.tokenizer.encode(&ep.filler_chunk_32_to_128);
        self.model
            .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &filler_128_toks)
            .map_err(|e| anyhow::anyhow!("ingest filler F=128: {e}"))?;
        gpu_calls += filler_128_toks.len().div_ceil(1024).max(1);
        let (logits_f128, q128) =
            self.query_all_4_attrs_from_stream(&query_toks, candidate_token_ids)?;
        gpu_calls += q128;

        Ok(MultiFillerEvalLogits {
            logits: [logits_f0, logits_f32, logits_f128],
            ingest_ms,
            total_eval_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            gpu_calls,
        })
    }
}

// ---------------------------------------------------------------------------
// Math & Linear Algebra Helpers (Exact FP64 Ridge + Orthonormal SVD Bases)
// ---------------------------------------------------------------------------

fn l2_norm_f32(v: &[f32]) -> f32 {
    v.iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt() as f32
}

fn rescale_to_norm_f32(v: &[f32], target_norm: f32) -> Vec<f32> {
    let n = l2_norm_f32(v);
    if n < 1e-12 {
        return vec![0.0_f32; v.len()];
    }
    let s = target_norm / n;
    v.iter().map(|&x| x * s).collect()
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-24 { dot / denom } else { 0.0 }
}

fn log_softmax_ce_8(logits: &[f32; NUM_VALUES_PER_ATTR], true_idx: usize) -> f64 {
    let max_l = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_l).exp()).sum();
    let log_z = max_l + sum_exp.ln();
    log_z - (logits[true_idx] as f64)
}

fn argmax_8(logits: &[f32; NUM_VALUES_PER_ATTR]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

/// Orthonormal row-space basis `[rank][dim]` via thin FP64 SVD of `rows` (`[n][dim]`).
fn fit_orthonormal_basis_f64(rows: &[Vec<f32>], max_rank: usize) -> Result<Vec<Vec<f32>>> {
    let n = rows.len();
    if n == 0 || max_rank == 0 {
        bail!("fit_orthonormal_basis_f64 requires non-empty rows and max_rank > 0");
    }
    let d = rows[0].len();
    let r = max_rank.min(n).min(d);
    // Compute Gram matrix G = R R^T (n x n) or SVD directly on R^T (d x n) -> thin SVD on smaller side.
    if n <= d {
        let mut a = vec![0.0_f64; d * n];
        for (i, row) in rows.iter().enumerate() {
            for j in 0..d {
                a[j * n + i] = row[j] as f64;
            }
        }
        let svd = svd_thin_f64(&a, d, n)?;
        let mut basis = Vec::with_capacity(r);
        for k in 0..r.min(svd.k) {
            if svd.s[k] < 1e-10 {
                break;
            }
            let mut vec_k = vec![0.0_f32; d];
            for j in 0..d {
                vec_k[j] = svd.u[j * svd.k + k] as f32;
            }
            basis.push(vec_k);
        }
        if basis.is_empty() {
            bail!("degenerate zero matrix in fit_orthonormal_basis_f64");
        }
        Ok(basis)
    } else {
        let mut a = vec![0.0_f64; n * d];
        for (i, row) in rows.iter().enumerate() {
            for j in 0..d {
                a[i * d + j] = row[j] as f64;
            }
        }
        let svd = svd_thin_f64(&a, n, d)?;
        let mut basis = Vec::with_capacity(r);
        for k in 0..r.min(svd.k) {
            if svd.s[k] < 1e-10 {
                break;
            }
            let mut vec_k = vec![0.0_f32; d];
            for j in 0..d {
                vec_k[j] = svd.vt[k * d + j] as f32;
            }
            basis.push(vec_k);
        }
        if basis.is_empty() {
            bail!("degenerate zero matrix in fit_orthonormal_basis_f64");
        }
        Ok(basis)
    }
}

// ---------------------------------------------------------------------------
// Stage A: Exact FP64 Dual-Woodbury Multi-Slot Ridge Map (`optimizer_updates = 0`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct StageARidgeMap {
    pub hidden_size: usize,
    pub feature_dim: usize,
    pub mean_embed_norm: f32,
    pub feat_mean: Vec<f64>,
    pub feat_inv_std: Vec<f64>,
    /// `[4][feature_dim + 1][hidden_size]` exact FP64-solved linear map stored in f32.
    pub weights: [Vec<f32>; NUM_ATTRS],
    pub selected_lambda_scale: f64,
    pub dev_val_cosine_acc: f64,
}

impl StageARidgeMap {
    fn standardize_with_bias(&self, feat: &[f32]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.feature_dim + 1);
        for j in 0..self.feature_dim {
            out.push(((feat[j] as f64) - self.feat_mean[j]) * self.feat_inv_std[j]);
        }
        out.push(1.0);
        out
    }

    /// Predict `k = 4` raw (pre-quantization) continuous soft thought vectors `[4][hidden_size]`.
    pub fn predict_slots_raw(&self, feat: &[f32]) -> [Vec<f32>; NUM_ATTRS] {
        let x = self.standardize_with_bias(feat);
        let d_in = self.feature_dim + 1;
        let c = self.hidden_size;
        std::array::from_fn(|slot| {
            let w = &self.weights[slot];
            let mut out = vec![0.0_f64; c];
            for i in 0..d_in {
                let xi = x[i];
                if xi == 0.0 {
                    continue;
                }
                let row = &w[i * c..(i + 1) * c];
                for j in 0..c {
                    out[j] += xi * (row[j] as f64);
                }
            }
            let out_f32: Vec<f32> = out.into_iter().map(|v| v as f32).collect();
            rescale_to_norm_f32(&out_f32, self.mean_embed_norm)
        })
    }

    /// Predict and serialize `k = 4` BF16 soft thought vectors over the wire (`4 * C * 2` bytes).
    pub fn compose_wire_packet(&self, feat: &[f32]) -> Result<(Vec<u8>, f64)> {
        let slots = self.predict_slots_raw(feat);
        let mut flat = Vec::with_capacity(K_THOUGHTS * self.hidden_size);
        for s in &slots {
            flat.extend_from_slice(s);
        }
        let (pkt, rel_err) = SoftThoughtPacket::from_f32_quantize(&flat, K_THOUGHTS, self.hidden_size)?;
        Ok((pkt.to_wire_bytes(), rel_err))
    }
}

fn fit_stage_a_ridge(
    dev_train_feats: &[Vec<f32>],
    dev_train_truth: &[TelepathyEpisodeTruth],
    dev_val_feats: &[Vec<f32>],
    dev_val_truth: &[TelepathyEpisodeTruth],
    target_embeds_normed: &[[Vec<f32>; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    mean_embed_norm: f32,
) -> Result<StageARidgeMap> {
    let n_tr = dev_train_feats.len();
    let feat_dim = dev_train_feats[0].len();
    let c = target_embeds_normed[0][0].len();
    let d_in = feat_dim + 1;

    // 1. DEV-train-only standardization statistics.
    let mut feat_mean = vec![0.0_f64; feat_dim];
    for f in dev_train_feats {
        for j in 0..feat_dim {
            feat_mean[j] += f[j] as f64;
        }
    }
    for m in &mut feat_mean {
        *m /= n_tr as f64;
    }
    let mut feat_var = vec![0.0_f64; feat_dim];
    for f in dev_train_feats {
        for j in 0..feat_dim {
            let d = (f[j] as f64) - feat_mean[j];
            feat_var[j] += d * d;
        }
    }
    let feat_inv_std: Vec<f64> = feat_var
        .into_iter()
        .map(|v| {
            let s = (v / (n_tr.max(1) as f64)).sqrt();
            if s > 1e-6 { 1.0 / s } else { 1.0 }
        })
        .collect();

    let standardize = |feat: &[f32]| -> Vec<f64> {
        let mut x = Vec::with_capacity(d_in);
        for j in 0..feat_dim {
            x.push(((feat[j] as f64) - feat_mean[j]) * feat_inv_std[j]);
        }
        x.push(1.0);
        x
    };

    let x_tr: Vec<Vec<f64>> = dev_train_feats.iter().map(|f| standardize(f)).collect();
    let x_va: Vec<Vec<f64>> = dev_val_feats.iter().map(|f| standardize(f)).collect();

    // 2. Dual Gram matrix G = X_tr X_tr^T (n_tr x n_tr) in exact FP64.
    let mut gram = vec![0.0_f64; n_tr * n_tr];
    let mut trace_g = 0.0_f64;
    for i in 0..n_tr {
        for j in i..n_tr {
            let mut dot = 0.0_f64;
            for k in 0..d_in {
                dot += x_tr[i][k] * x_tr[j][k];
            }
            gram[i * n_tr + j] = dot;
            gram[j * n_tr + i] = dot;
            if i == j {
                trace_g += dot;
            }
        }
    }
    let mean_diag = (trace_g / (n_tr as f64)).max(1e-6);

    // Cross-Gram K_va = X_va X_tr^T (n_va x n_tr) for fast exact DEV-val lambda calibration.
    let n_va = x_va.len();
    let mut k_va = vec![0.0_f64; n_va * n_tr];
    for i in 0..n_va {
        for j in 0..n_tr {
            let mut dot = 0.0_f64;
            for k in 0..d_in {
                dot += x_va[i][k] * x_tr[j][k];
            }
            k_va[i * n_tr + j] = dot;
        }
    }

    // 3. Sweep lambda_scale strictly on DEV-val using closed-form cosine top-1 retrieval accuracy.
    let lambda_grid = [0.002_f64, 0.01, 0.05, 0.2, 1.0];
    let mut best_lambda_scale = lambda_grid[0];
    let mut best_val_acc = -1.0_f64;
    let mut best_alpha: Option<[Vec<f64>; NUM_ATTRS]> = None;

    for &lam_scale in &lambda_grid {
        let lam = lam_scale * mean_diag;
        let mut g_reg = gram.clone();
        for i in 0..n_tr {
            g_reg[i * n_tr + i] += lam;
        }
        let chol = cholesky_factor_f64(&g_reg, n_tr)?;

        // Solve (G + λI) A_slot = Y_slot for each slot (all `c` RHS columns in parallel!).
        let mut alphas_vec: Vec<Vec<f64>> = Vec::with_capacity(NUM_ATTRS);
        for slot in 0..NUM_ATTRS {
            let mut rhs = vec![0.0_f64; n_tr * c];
            for i in 0..n_tr {
                let v_idx = dev_train_truth[i].attr_value_indices[slot];
                let emb = &target_embeds_normed[slot][v_idx];
                for col in 0..c {
                    rhs[i * c + col] = emb[col] as f64;
                }
            }
            alphas_vec.push(cholesky_solve_f64(&chol, n_tr, &rhs, c)?);
        }
        let alphas: [Vec<f64>; NUM_ATTRS] = alphas_vec.try_into().unwrap();

        // Evaluate DEV-val top-1 cosine accuracy against the 8 candidate embeddings.
        let mut correct = 0usize;
        let total = n_va * NUM_ATTRS;
        for i in 0..n_va {
            for slot in 0..NUM_ATTRS {
                let mut pred = vec![0.0_f32; c];
                for col in 0..c {
                    let mut sum = 0.0_f64;
                    for j in 0..n_tr {
                        sum += k_va[i * n_tr + j] * alphas[slot][j * c + col];
                    }
                    pred[col] = sum as f32;
                }
                let mut best_v = 0usize;
                let mut best_cos = f64::NEG_INFINITY;
                for v in 0..NUM_VALUES_PER_ATTR {
                    let cos = cosine_f32(&pred, &target_embeds_normed[slot][v]);
                    if cos > best_cos {
                        best_cos = cos;
                        best_v = v;
                    }
                }
                if best_v == dev_val_truth[i].attr_value_indices[slot] {
                    correct += 1;
                }
            }
        }
        let val_acc = (correct as f64) / (total.max(1) as f64);
        if val_acc > best_val_acc {
            best_val_acc = val_acc;
            best_lambda_scale = lam_scale;
            best_alpha = Some(alphas);
        }
    }

    let alphas = best_alpha.expect("best_alpha");
    // Recover primal weights W_slot = X_tr^T A_slot ([d_in][c]).
    let weights: [Vec<f32>; NUM_ATTRS] = std::array::from_fn(|slot| {
        let mut w = vec![0.0_f32; d_in * c];
        let a_mat = &alphas[slot];
        for k in 0..d_in {
            for col in 0..c {
                let mut sum = 0.0_f64;
                for i in 0..n_tr {
                    sum += x_tr[i][k] * a_mat[i * c + col];
                }
                w[k * c + col] = sum as f32;
            }
        }
        w
    });

    Ok(StageARidgeMap {
        hidden_size: c,
        feature_dim: feat_dim,
        mean_embed_norm,
        feat_mean,
        feat_inv_std,
        weights,
        selected_lambda_scale: best_lambda_scale,
        dev_val_cosine_acc: best_val_acc,
    })
}

// ---------------------------------------------------------------------------
// Stage B: Filler-Robust Soft-Thought Projector + Persistent Memory Anchors
//          Trained via Live CUDA Antithetic RGE-Adam (`optimizer_updates > 0`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct StageBBasis {
    pub hidden_size: usize,
    pub mean_embed_norm: f32,
    pub mean_embed: Vec<f32>,
    /// Model-intrinsic neutral embedding manifold basis `[emb_dim][hidden_size]` (excludes all 32 target words).
    pub u_emb: Vec<Vec<f32>>,
    /// Per-slot orthonormal basis spanning the 8 native candidate value embeddings `[4][<=8][hidden_size]`.
    pub u_slot: [Vec<Vec<f32>>; NUM_ATTRS],
}

#[derive(Debug, Clone)]
pub struct StageBParams {
    /// Flat continuous parameter vector `theta`:
    /// - `[0..4]`: `alpha_sig[4]` (init `1.0`) — in-subspace signal gain
    /// - `[4..8]`: `alpha_res[4]` (init `1.0`) — orthogonal residual gain (can denoise ridge cross-talk)
    /// - `[8..8+slot_diag_len]`: per-slot diagonal refinement in `u_slot[j]` (init `0.0`)
    /// - next `4 * emb_dim`: `b_slot[4][emb_dim]` per-slot slow-decay shift in `u_emb` (init `0.0`)
    /// - next `5 * emb_dim`: receiver persistent-memory anchors `[p_pre, p_sep_1..3, p_post]` in `u_emb` (init `0.0`)
    /// - next `2 * emb_dim`: rehearsal modulation anchors `[p_reh_pre, p_reh_post]` in `u_emb` (init `0.0`)
    /// - final `4`: per-slot rehearsal retention gain `w_reh[4]` (init `1.0`)
    pub theta: Vec<f64>,
    pub emb_dim: usize,
    pub slot_dims: [usize; NUM_ATTRS],
    pub rehearsal_passes: usize,
}

impl StageBParams {
    pub fn init_warm_start(basis: &StageBBasis, rehearsal_passes: usize) -> Self {
        let emb_dim = basis.u_emb.len();
        let slot_dims: [usize; NUM_ATTRS] = std::array::from_fn(|a| basis.u_slot[a].len());
        let slot_diag_len: usize = slot_dims.iter().sum();
        let total_len =
            NUM_ATTRS * 2 + slot_diag_len + NUM_ATTRS * emb_dim + NUM_RECEIVER_ANCHORS * emb_dim + 2 * emb_dim + NUM_ATTRS;
        let mut theta = vec![0.0_f64; total_len];
        for a in 0..NUM_ATTRS {
            theta[a] = 1.0; // alpha_sig = 1.0
            theta[NUM_ATTRS + a] = 1.0; // alpha_res = 1.0
        }
        let reh_w_off = total_len - NUM_ATTRS;
        for a in 0..NUM_ATTRS {
            theta[reh_w_off + a] = 1.0; // w_reh = 1.0
        }
        Self {
            theta,
            emb_dim,
            slot_dims,
            rehearsal_passes,
        }
    }

    fn offsets(&self) -> (usize, usize, usize, usize, usize) {
        let slot_diag_off = NUM_ATTRS * 2;
        let slot_diag_len: usize = self.slot_dims.iter().sum();
        let b_slot_off = slot_diag_off + slot_diag_len;
        let anchors_off = b_slot_off + NUM_ATTRS * self.emb_dim;
        let reh_anchors_off = anchors_off + NUM_RECEIVER_ANCHORS * self.emb_dim;
        let reh_w_off = reh_anchors_off + 2 * self.emb_dim;
        (slot_diag_off, b_slot_off, anchors_off, reh_anchors_off, reh_w_off)
    }

    /// Sender side: transform Stage A's `k = 4` raw slot vectors into refined `k = 4` BF16 wire bytes
    /// (`16,384` bytes on G1j, `0` text tokens sent).
    pub fn compose_sender_wire_packet(
        &self,
        stage_a_slots: &[Vec<f32>; NUM_ATTRS],
        basis: &StageBBasis,
    ) -> Result<(Vec<u8>, f64)> {
        let c = basis.hidden_size;
        let (slot_diag_off, b_slot_off, _, _, _) = self.offsets();
        let mut flat = Vec::with_capacity(K_THOUGHTS * c);

        let mut diag_cursor = slot_diag_off;
        for slot in 0..NUM_ATTRS {
            let e_raw = &stage_a_slots[slot];
            let alpha_sig = self.theta[slot] as f32;
            let alpha_res = self.theta[NUM_ATTRS + slot] as f32;
            let u_s = &basis.u_slot[slot];
            let r_s = self.slot_dims[slot];

            // Project e_raw onto u_slot[slot] to separate in-subspace signal vs orthogonal residual.
            let mut proj_orig = vec![0.0_f32; c];
            let mut proj_refined = vec![0.0_f32; c];
            for k in 0..r_s {
                let uk = &u_s[k];
                let mut coeff = 0.0_f64;
                for j in 0..c {
                    coeff += (e_raw[j] as f64) * (uk[j] as f64);
                }
                let c_orig = coeff as f32;
                let diag_gain = 1.0 + (self.theta[diag_cursor + k] as f32);
                let c_ref = c_orig * diag_gain;
                for j in 0..c {
                    proj_orig[j] += c_orig * uk[j];
                    proj_refined[j] += c_ref * uk[j];
                }
            }
            diag_cursor += r_s;

            // Combine refined signal + denoised orthogonal residual + learned slow-decay shift in u_emb.
            let mut out = vec![0.0_f32; c];
            for j in 0..c {
                let orth = e_raw[j] - proj_orig[j];
                out[j] = alpha_sig * proj_refined[j] + alpha_res * orth;
            }
            let b_base = b_slot_off + slot * self.emb_dim;
            for k in 0..self.emb_dim {
                let coeff = (self.theta[b_base + k] as f32) * basis.mean_embed_norm;
                if coeff == 0.0 {
                    continue;
                }
                let uk = &basis.u_emb[k];
                for j in 0..c {
                    out[j] += coeff * uk[j];
                }
            }
            let normed = rescale_to_norm_f32(&out, basis.mean_embed_norm);
            flat.extend_from_slice(&normed);
        }

        let (pkt, rel_err) = SoftThoughtPacket::from_f32_quantize(&flat, K_THOUGHTS, c)?;
        Ok((pkt.to_wire_bytes(), rel_err))
    }

    fn build_anchor_vec(&self, coeff_offset: usize, basis: &StageBBasis) -> Vec<f32> {
        let c = basis.hidden_size;
        let mut v = basis.mean_embed.clone();
        for k in 0..self.emb_dim {
            let coeff = (self.theta[coeff_offset + k] as f32) * basis.mean_embed_norm;
            if coeff == 0.0 {
                continue;
            }
            let uk = &basis.u_emb[k];
            for j in 0..c {
                v[j] += coeff * uk[j];
            }
        }
        rescale_to_norm_f32(&v, basis.mean_embed_norm)
    }

    /// Receiver side: wrap the `k = 4` deserialized BF16 wire vectors with learned mission-agnostic
    /// persistent-memory anchors `[p_pre, e_0, p_sep_1, e_1, p_sep_2, e_2, p_sep_3, e_3, p_post]`
    /// and perform `rehearsal_passes` consolidation passes (0 extra wire bytes!).
    pub fn assemble_receiver_sequence(
        &self,
        wire_bytes: &[u8],
        basis: &StageBBasis,
    ) -> Result<(Vec<f32>, usize)> {
        let c = basis.hidden_size;
        let decoded = SoftThoughtPacket::decode_wire_bytes(wire_bytes, K_THOUGHTS, c)?;
        let (_, _, anchors_off, reh_anchors_off, reh_w_off) = self.offsets();

        let anchors: [Vec<f32>; NUM_RECEIVER_ANCHORS] = std::array::from_fn(|m| {
            self.build_anchor_vec(anchors_off + m * self.emb_dim, basis)
        });
        let p_reh_pre = self.build_anchor_vec(reh_anchors_off, basis);
        let p_reh_post = self.build_anchor_vec(reh_anchors_off + self.emb_dim, basis);

        let rows_per_pass = 9usize; // pre + 4 thoughts + 3 separators + post
        let total_rows = self.rehearsal_passes * rows_per_pass;
        let mut seq = Vec::with_capacity(total_rows * c);

        for pass in 0..self.rehearsal_passes {
            if pass == 0 {
                seq.extend_from_slice(&anchors[0]);
            } else {
                seq.extend_from_slice(&p_reh_pre);
            }
            for slot in 0..NUM_ATTRS {
                let e_slot = &decoded[slot * c..(slot + 1) * c];
                if pass == 0 {
                    seq.extend_from_slice(e_slot);
                } else {
                    let w = (self.theta[reh_w_off + slot] as f32).clamp(0.1, 3.0);
                    let mut mixed = vec![0.0_f32; c];
                    for j in 0..c {
                        mixed[j] = w * e_slot[j] + 0.15 * anchors[slot][j];
                    }
                    let normed = rescale_to_norm_f32(&mixed, basis.mean_embed_norm);
                    seq.extend_from_slice(&normed);
                }
                if slot < 3 {
                    seq.extend_from_slice(&anchors[1 + slot]);
                }
            }
            if pass == 0 {
                seq.extend_from_slice(&anchors[4]);
            } else {
                seq.extend_from_slice(&p_reh_post);
            }
        }
        Ok((seq, total_rows))
    }
}

fn build_stage_b_basis<E: TelepathyEngine + ?Sized>(
    engine: &E,
    candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    target_embeds_normed: &[[Vec<f32>; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    mean_embed_norm: f32,
) -> Result<StageBBasis> {
    let c = engine.hidden_size();
    let v_size = engine.vocab_size();
    let forbidden_toks: BTreeSet<u32> = candidate_token_ids.iter().flatten().copied().collect();

    // Sample up to 256 neutral vocabulary embeddings (excluding all 32 candidate tokens).
    let sample_n = 256usize.min(v_size.saturating_sub(forbidden_toks.len())).max(16);
    let step = (v_size / sample_n).max(1);
    let mut neutral_rows = Vec::with_capacity(sample_n);
    let mut mean_acc = vec![0.0_f64; c];
    let mut idx = 1usize;
    while neutral_rows.len() < sample_n && idx < v_size {
        let tid = idx as u32;
        if !forbidden_toks.contains(&tid) {
            let row = engine.embed_token_f32(tid)?;
            for j in 0..c {
                mean_acc[j] += row[j] as f64;
            }
            neutral_rows.push(row);
        }
        idx += step;
    }
    if neutral_rows.is_empty() {
        bail!("failed to sample neutral embeddings for Stage B basis");
    }
    let inv_n = 1.0 / (neutral_rows.len() as f64);
    let mean_embed: Vec<f32> = mean_acc.into_iter().map(|s| (s * inv_n) as f32).collect();
    let mean_embed_normed = rescale_to_norm_f32(&mean_embed, mean_embed_norm);

    let centered_neutral: Vec<Vec<f32>> = neutral_rows
        .iter()
        .map(|r| (0..c).map(|j| r[j] - mean_embed[j]).collect())
        .collect();
    let u_emb = fit_orthonormal_basis_f64(&centered_neutral, EMB_BASIS_DIM.min(c))?;

    let mut u_slot_vec = Vec::with_capacity(NUM_ATTRS);
    for a in 0..NUM_ATTRS {
        let rows: Vec<Vec<f32>> = target_embeds_normed[a].to_vec();
        u_slot_vec.push(fit_orthonormal_basis_f64(&rows, NUM_VALUES_PER_ATTR.min(c))?);
    }
    let u_slot: [Vec<Vec<f32>>; NUM_ATTRS] = u_slot_vec.try_into().unwrap();

    Ok(StageBBasis {
        hidden_size: c,
        mean_embed_norm,
        mean_embed: mean_embed_normed,
        u_emb,
        u_slot,
    })
}

#[derive(Debug, Clone)]
struct StageBTrainSummary {
    params: StageBParams,
    optimizer_updates: usize,
    selected_rehearsal_passes: usize,
    rehearsal_dev_val_scores: Vec<(usize, f64, [f64; 3])>,
    step_0_dev_val_loss: f64,
    best_dev_val_loss: f64,
    best_step: usize,
    best_dev_val_acc_by_filler: [f64; 3],
    train_wall_secs: f64,
    gpu_calls: usize,
}

/// Filler-weighted objective: prioritizes surviving F=32 and F=128 while preserving F=0 fidelity.
const FILLER_LOSS_WEIGHTS: [f64; 3] = [0.20, 0.35, 0.45];

#[allow(clippy::too_many_arguments)]
fn eval_stage_b_batch_loss<E: TelepathyEngine + ?Sized>(
    engine: &mut E,
    params: &StageBParams,
    basis: &StageBBasis,
    episodes: &[TelepathyEpisodePublic],
    truths: &[TelepathyEpisodeTruth],
    stage_a_slots_all: &[[Vec<f32>; NUM_ATTRS]],
    indices: &[usize],
    candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
) -> Result<(f64, [f64; 3], usize)> {
    let mut weighted_ce_sum = 0.0_f64;
    let mut correct = [0usize; 3];
    let mut total_gpu_calls = 0usize;
    let total_q = indices.len() * NUM_ATTRS;

    for &idx in indices {
        let (wire, _) = params.compose_sender_wire_packet(&stage_a_slots_all[idx], basis)?;
        let (seq, seq_len) = params.assemble_receiver_sequence(&wire, basis)?;
        let out = engine.eval_receiver_multi_filler(
            &episodes[idx],
            ReceiverMessage::SoftEmbeddings {
                embeds_f32: &seq,
                seq_len,
            },
            candidate_token_ids,
        )?;
        total_gpu_calls += out.gpu_calls;
        for f_idx in 0..3 {
            let mut f_ce = 0.0_f64;
            for a in 0..NUM_ATTRS {
                let t_idx = truths[idx].attr_value_indices[a];
                f_ce += log_softmax_ce_8(&out.logits[f_idx][a], t_idx);
                if argmax_8(&out.logits[f_idx][a]) == t_idx {
                    correct[f_idx] += 1;
                }
            }
            weighted_ce_sum += FILLER_LOSS_WEIGHTS[f_idx] * (f_ce / (NUM_ATTRS as f64));
        }
    }
    let mean_loss = weighted_ce_sum / (indices.len().max(1) as f64);
    let accs = std::array::from_fn(|f| (correct[f] as f64) / (total_q.max(1) as f64));
    Ok((mean_loss, accs, total_gpu_calls))
}

#[allow(clippy::too_many_arguments)]
fn train_stage_b_rge_adam<E: TelepathyEngine + ?Sized>(
    engine: &mut E,
    basis: &StageBBasis,
    dev_train_pub: &[TelepathyEpisodePublic],
    dev_train_truth: &[TelepathyEpisodeTruth],
    dev_train_slots_a: &[[Vec<f32>; NUM_ATTRS]],
    dev_val_pub: &[TelepathyEpisodePublic],
    dev_val_truth: &[TelepathyEpisodeTruth],
    dev_val_slots_a: &[[Vec<f32>; NUM_ATTRS]],
    candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    steps: usize,
    seed: u64,
    t_run_start: Instant,
    train_budget_deadline_secs: f64,
) -> Result<StageBTrainSummary> {
    let t0 = Instant::now();
    let mut gpu_calls = 0usize;
    let val_indices: Vec<usize> = (0..dev_val_pub.len()).collect();

    // 1. Select consolidation rehearsal pass count R ∈ {1, 2, 3} strictly on DEV-val at step 0.
    let mut rehearsal_scores = Vec::new();
    let mut best_r = 2usize;
    let mut best_r_loss = f64::INFINITY;
    let mut best_r_accs = [0.0_f64; 3];
    for r in [1usize, 2, 3] {
        let p0 = StageBParams::init_warm_start(basis, r);
        let (loss, accs, gc) = eval_stage_b_batch_loss(
            engine,
            &p0,
            basis,
            dev_val_pub,
            dev_val_truth,
            dev_val_slots_a,
            &val_indices,
            candidate_token_ids,
        )?;
        gpu_calls += gc;
        rehearsal_scores.push((r, loss, accs));
        if loss < best_r_loss {
            best_r_loss = loss;
            best_r = r;
            best_r_accs = accs;
        }
    }

    let mut params = StageBParams::init_warm_start(basis, best_r);
    let mut best_params = params.clone();
    let step_0_dev_val_loss = best_r_loss;
    let mut best_dev_val_loss = best_r_loss;
    let mut best_dev_val_accs = best_r_accs;
    let mut best_step = 0usize;

    // 2. Antithetic RGE-Adam (2-direction SPSA + Adam + cosine LR + best DEV-val checkpointing).
    let p_dim = params.theta.len();
    let mut m_adam = vec![0.0_f64; p_dim];
    let mut v_adam = vec![0.0_f64; p_dim];
    let beta1 = 0.9_f64;
    let beta2 = 0.999_f64;
    let eps_adam = 1e-8_f64;
    let lr_init = 0.045_f64;
    let lr_min = 0.005_f64;
    let eps_spsa_init = 0.08_f64;
    let eps_spsa_min = 0.03_f64;
    let num_dirs = 2usize;
    let batch_size = 2usize.min(dev_train_pub.len());
    let val_interval = (steps / 4).max(10);

    let mut rng = SplitMix64::new(seed ^ 0x5A4B_A10B_C20D_E30F);
    let mut completed_updates = 0usize;

    for step in 1..=steps {
        if t_run_start.elapsed().as_secs_f64() >= train_budget_deadline_secs {
            break;
        }
        let frac = ((step - 1) as f64) / (steps.max(1) as f64);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * frac).cos());
        let lr = lr_min + (lr_init - lr_min) * cosine;
        let eps_spsa = eps_spsa_min + (eps_spsa_init - eps_spsa_min) * cosine;

        // Sample distinct DEV-train minibatch indices (zero eval peeking).
        let mut batch_idxs = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            batch_idxs.push(rng.next_usize(dev_train_pub.len()));
        }

        let mut grad = vec![0.0_f64; p_dim];
        for _ in 0..num_dirs {
            let delta: Vec<f64> = (0..p_dim)
                .map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 })
                .collect();

            let mut p_plus = params.clone();
            let mut p_minus = params.clone();
            for j in 0..p_dim {
                p_plus.theta[j] += eps_spsa * delta[j];
                p_minus.theta[j] -= eps_spsa * delta[j];
            }

            let (l_plus, _, gc1) = eval_stage_b_batch_loss(
                engine,
                &p_plus,
                basis,
                dev_train_pub,
                dev_train_truth,
                dev_train_slots_a,
                &batch_idxs,
                candidate_token_ids,
            )?;
            let (l_minus, _, gc2) = eval_stage_b_batch_loss(
                engine,
                &p_minus,
                basis,
                dev_train_pub,
                dev_train_truth,
                dev_train_slots_a,
                &batch_idxs,
                candidate_token_ids,
            )?;
            gpu_calls += gc1 + gc2;

            let dir_deriv = (l_plus - l_minus) / (2.0 * eps_spsa * (num_dirs as f64));
            if dir_deriv.is_finite() {
                for j in 0..p_dim {
                    grad[j] += dir_deriv * delta[j];
                }
            }
        }

        // L2 gradient clipping for stability.
        let g_norm = grad.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if g_norm > 2.0 {
            let scale = 2.0 / g_norm;
            for g in &mut grad {
                *g *= scale;
            }
        }

        // Adam step with mild L2 weight decay on residual coordinates.
        let t_f = step as f64;
        let b1_corr = 1.0 - beta1.powf(t_f);
        let b2_corr = 1.0 - beta2.powf(t_f);
        for j in 0..p_dim {
            m_adam[j] = beta1 * m_adam[j] + (1.0 - beta1) * grad[j];
            v_adam[j] = beta2 * v_adam[j] + (1.0 - beta2) * grad[j] * grad[j];
            let m_hat = m_adam[j] / b1_corr;
            let v_hat = v_adam[j] / b2_corr;
            params.theta[j] -= lr * m_hat / (v_hat.sqrt() + eps_adam);
            params.theta[j] = params.theta[j].clamp(-3.0, 3.0);
        }
        completed_updates = step;

        if step % val_interval == 0 || step == steps {
            let (val_loss, val_accs, gc) = eval_stage_b_batch_loss(
                engine,
                &params,
                basis,
                dev_val_pub,
                dev_val_truth,
                dev_val_slots_a,
                &val_indices,
                candidate_token_ids,
            )?;
            gpu_calls += gc;
            if val_loss < best_dev_val_loss {
                best_dev_val_loss = val_loss;
                best_dev_val_accs = val_accs;
                best_params = params.clone();
                best_step = step;
            }
            eprintln!(
                "[wave-z4] stage_b step={step}/{steps} elapsed={:.1}s val_ce={val_loss:.4} (best={best_dev_val_loss:.4}@step{best_step}) val_acc=[F0:{:.3}, F32:{:.3}, F128:{:.3}]",
                t_run_start.elapsed().as_secs_f64(),
                val_accs[0],
                val_accs[1],
                val_accs[2],
            );
        }
    }

    Ok(StageBTrainSummary {
        params: best_params,
        optimizer_updates: completed_updates,
        selected_rehearsal_passes: best_r,
        rehearsal_dev_val_scores: rehearsal_scores,
        step_0_dev_val_loss,
        best_dev_val_loss,
        best_step,
        best_dev_val_acc_by_filler: best_dev_val_accs,
        train_wall_secs: t0.elapsed().as_secs_f64(),
        gpu_calls,
    })
}

// ---------------------------------------------------------------------------
// Held-Out Arm Evaluation & Exact Paired McNemar Tests
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ArmEvalRecord {
    arm_name: String,
    optimizer_updates: usize,
    /// Per filler level (`0 => F=0, 1 => F=32, 2 => F=128`), `N_eval * 4` booleans: correct on true value.
    correct_orig: [Vec<bool>; 3],
    /// Per filler level, `N_eval * 4` booleans: predicted the counterfactual episode's value.
    matched_cf: [Vec<bool>; 3],
    /// Mean CE loss on true value per filler level.
    mean_ce_orig: [f64; 3],
    /// Per-attribute accuracy `[filler][attr]`.
    per_attr_acc: [[f64; NUM_ATTRS]; 3],
    total_comm_tokens: usize,
    total_wire_bytes: usize,
    mean_compose_ms: f64,
    mean_ingest_ms: f64,
    total_wall_secs: f64,
    gpu_calls: usize,
    bf16_rel_l2_err: f64,
}

impl ArmEvalRecord {
    fn acc(&self, f_idx: usize) -> f64 {
        let v = &self.correct_orig[f_idx];
        let c = v.iter().filter(|&&b| b).count();
        (c as f64) / (v.len().max(1) as f64)
    }

    fn passed(&self, f_idx: usize) -> usize {
        self.correct_orig[f_idx].iter().filter(|&&b| b).count()
    }

    fn cf_acc(&self, f_idx: usize) -> f64 {
        let v = &self.matched_cf[f_idx];
        let c = v.iter().filter(|&&b| b).count();
        (c as f64) / (v.len().max(1) as f64)
    }

    fn cf_matched(&self, f_idx: usize) -> usize {
        self.matched_cf[f_idx].iter().filter(|&&b| b).count()
    }

    fn to_json(&self, n_episodes: usize) -> Value {
        let total_queries = n_episodes * NUM_ATTRS;
        let mut by_filler = serde_json::Map::new();
        for (f_idx, &f_val) in FILLER_LEVELS.iter().enumerate() {
            let mut per_attr = serde_json::Map::new();
            for a in 0..NUM_ATTRS {
                per_attr.insert(ATTR_NAMES[a].to_string(), json!(self.per_attr_acc[f_idx][a]));
            }
            by_filler.insert(
                format!("F_{f_val}"),
                json!({
                    "filler_events": f_val,
                    "queries": total_queries,
                    "passed": self.passed(f_idx),
                    "accuracy": self.acc(f_idx),
                    "cf_matched": self.cf_matched(f_idx),
                    "cf_flip_rate": self.cf_acc(f_idx),
                    "mean_ce_loss": self.mean_ce_orig[f_idx],
                    "per_attribute_accuracy": per_attr,
                }),
            );
        }
        json!({
            "arm": self.arm_name,
            "optimizer_updates": self.optimizer_updates,
            "total_comm_tokens": self.total_comm_tokens,
            "mean_comm_tokens_per_episode": (self.total_comm_tokens as f64) / (n_episodes.max(1) as f64),
            "total_wire_bytes": self.total_wire_bytes,
            "mean_wire_bytes_per_episode": (self.total_wire_bytes as f64) / (n_episodes.max(1) as f64),
            "mean_compose_ms": self.mean_compose_ms,
            "mean_ingest_ms": self.mean_ingest_ms,
            "total_wall_secs": self.total_wall_secs,
            "gpu_calls": self.gpu_calls,
            "bf16_rel_l2_err": self.bf16_rel_l2_err,
            "by_filler": by_filler,
        })
    }
}

fn paired_mcnemar_json(a: &[bool], b: &[bool], label: &str) -> Result<Value> {
    if a.len() != b.len() {
        bail!("paired_mcnemar_json length mismatch for {label}: {} vs {}", a.len(), b.len());
    }
    let mut gains = 0usize;
    let mut losses = 0usize;
    let mut a_pass = 0usize;
    let mut b_pass = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        if xa {
            a_pass += 1;
        }
        if xb {
            b_pass += 1;
        }
        if xa && !xb {
            gains += 1;
        } else if !xa && xb {
            losses += 1;
        }
    }
    let m = paired_mcnemar_exact(gains, losses)?;
    let n = a.len().max(1) as f64;
    Ok(json!({
        "contrast": label,
        "n_queries": a.len(),
        "arm_a_passed": a_pass,
        "arm_b_passed": b_pass,
        "arm_a_acc": (a_pass as f64) / n,
        "arm_b_acc": (b_pass as f64) / n,
        "delta_acc": ((a_pass as f64) - (b_pass as f64)) / n,
        "gains": m.gains,
        "losses": m.losses,
        "net_gains": m.net_gains,
        "total_discordant": m.total_discordant,
        "p_one_sided": m.p_one_sided,
        "p_two_sided": m.p_two_sided,
    }))
}

fn make_norm_matched_placebo_wire(
    seed: u64,
    episode_idx: usize,
    hidden_size: usize,
    target_norm: f32,
) -> Result<(Vec<u8>, f64)> {
    let mut rng = SplitMix64::new(seed ^ 0x5A4E_0000_0000_0000 ^ ((episode_idx as u64 + 1) * 0x9E37_79B9));
    let mut flat = Vec::with_capacity(K_THOUGHTS * hidden_size);
    for _ in 0..K_THOUGHTS {
        let raw: Vec<f32> = (0..hidden_size)
            .map(|_| rng.next_f64_signed() as f32)
            .collect();
        let normed = rescale_to_norm_f32(&raw, target_norm);
        flat.extend_from_slice(&normed);
    }
    let (pkt, rel_err) = SoftThoughtPacket::from_f32_quantize(&flat, K_THOUGHTS, hidden_size)?;
    Ok((pkt.to_wire_bytes(), rel_err))
}

struct BuiltArmMessage {
    msg: OwnedArmMessage,
    comm_tokens: usize,
    wire_bytes: usize,
    compose_ms: f64,
    rel_l2_err: f64,
    sender_gpu_calls: usize,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_arm_over_eval_split<E, F>(
    engine: &mut E,
    arm_name: &str,
    optimizer_updates: usize,
    eval_pub: &[TelepathyEpisodePublic],
    eval_truth: &[TelepathyEpisodeTruth],
    eval_cf_partner: &[usize],
    candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    mut build_msg: F,
) -> Result<ArmEvalRecord>
where
    E: TelepathyEngine + ?Sized,
    F: FnMut(&mut E, usize) -> Result<BuiltArmMessage>,
{
    let t0 = Instant::now();
    let n = eval_pub.len();
    let total_q = n * NUM_ATTRS;
    let mut correct_orig: [Vec<bool>; 3] = std::array::from_fn(|_| Vec::with_capacity(total_q));
    let mut matched_cf: [Vec<bool>; 3] = std::array::from_fn(|_| Vec::with_capacity(total_q));
    let mut ce_sums = [0.0_f64; 3];
    let mut per_attr_correct = [[0usize; NUM_ATTRS]; 3];
    let mut total_comm_tokens = 0usize;
    let mut total_wire_bytes = 0usize;
    let mut compose_ms_sum = 0.0_f64;
    let mut ingest_ms_sum = 0.0_f64;
    let mut gpu_calls = 0usize;
    let mut rel_err_sum = 0.0_f64;

    for i in 0..n {
        let built = build_msg(engine, i)?;
        total_comm_tokens += built.comm_tokens;
        total_wire_bytes += built.wire_bytes;
        compose_ms_sum += built.compose_ms;
        rel_err_sum += built.rel_l2_err;
        gpu_calls += built.sender_gpu_calls;

        let msg_ref = match &built.msg {
            OwnedArmMessage::None => ReceiverMessage::None,
            OwnedArmMessage::Text(s) => ReceiverMessage::Text(s.as_str()),
            OwnedArmMessage::SoftEmbeddings(v, seq_len) => ReceiverMessage::SoftEmbeddings {
                embeds_f32: v.as_slice(),
                seq_len: *seq_len,
            },
        };
        let eval_out = engine.eval_receiver_multi_filler(&eval_pub[i], msg_ref, candidate_token_ids)?;
        ingest_ms_sum += eval_out.ingest_ms;
        gpu_calls += eval_out.gpu_calls;

        let cf_j = eval_cf_partner[i];
        for f_idx in 0..3 {
            for a in 0..NUM_ATTRS {
                let pred = argmax_8(&eval_out.logits[f_idx][a]);
                let true_v = eval_truth[i].attr_value_indices[a];
                let cf_v = eval_truth[cf_j].attr_value_indices[a];
                let ok = pred == true_v;
                correct_orig[f_idx].push(ok);
                matched_cf[f_idx].push(pred == cf_v);
                if ok {
                    per_attr_correct[f_idx][a] += 1;
                }
                ce_sums[f_idx] += log_softmax_ce_8(&eval_out.logits[f_idx][a], true_v);
            }
        }
    }

    let mean_ce_orig = std::array::from_fn(|f| ce_sums[f] / (total_q.max(1) as f64));
    let per_attr_acc = std::array::from_fn(|f| {
        std::array::from_fn(|a| (per_attr_correct[f][a] as f64) / (n.max(1) as f64))
    });

    let rec = ArmEvalRecord {
        arm_name: arm_name.to_string(),
        optimizer_updates,
        correct_orig,
        matched_cf,
        mean_ce_orig,
        per_attr_acc,
        total_comm_tokens,
        total_wire_bytes,
        mean_compose_ms: compose_ms_sum / (n.max(1) as f64),
        mean_ingest_ms: ingest_ms_sum / (n.max(1) as f64),
        total_wall_secs: t0.elapsed().as_secs_f64(),
        gpu_calls,
        bf16_rel_l2_err: rel_err_sum / (n.max(1) as f64),
    };
    eprintln!(
        "[wave-z4] eval {arm_name}: acc=[F0:{:.3}, F32:{:.3}, F128:{:.3}] cf=[F0:{:.3}, F32:{:.3}, F128:{:.3}] wall={:.1}s",
        rec.acc(0),
        rec.acc(1),
        rec.acc(2),
        rec.cf_acc(0),
        rec.cf_acc(1),
        rec.cf_acc(2),
        rec.total_wall_secs,
    );
    Ok(rec)
}

enum OwnedArmMessage {
    None,
    Text(String),
    SoftEmbeddings(Vec<f32>, usize),
}

// ---------------------------------------------------------------------------
// Public Runner Entry Points
// ---------------------------------------------------------------------------

pub fn run_latent_telepathy(cfg: &LatentTelepathyConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_telepathy_dir(&cfg.run_root, "latent_telepathy_root")?;

    #[cfg(feature = "cuda")]
    {
        let rwkv7_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--rwkv7-dir is required when running live Wave Z4 latent-telepathy (never hardcoded)"
            )
        })?;
        let mut engine =
            LiveRwkv7TelepathyEngine::load(rwkv7_dir, cfg.max_rwkv7_layers, cfg.require_cuda)?;
        run_latent_telepathy_with_engine(cfg, &mut engine)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!(
            "rsi-runner was built without `--features cuda`; build with `--features cuda` on gb10-node-1 to run live RWKV7-G1j-1.5B latent-telepathy"
        );
    }
}

pub fn run_latent_telepathy_with_engine<E: TelepathyEngine + ?Sized>(
    cfg: &LatentTelepathyConfig,
    engine: &mut E,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_telepathy_dir(&cfg.run_root, "latent_telepathy_root")?;
    let t_start = Instant::now();

    // 1. Build strictly disjoint (dev_train, dev_val, eval) splits with 0% leakage.
    let splits = build_disjoint_telepathy_splits(
        cfg.seed,
        cfg.dev_train_episodes,
        cfg.dev_val_episodes,
        cfg.eval_episodes,
    )?;

    // 2. Resolve native candidate token IDs & target embeddings (rescaled to native mean norm).
    let candidate_token_ids = resolve_candidate_token_ids(engine)?;
    let mean_embed_norm = engine.mean_embedding_norm()?;
    let mut target_embeds_vec = Vec::with_capacity(NUM_ATTRS);
    for a in 0..NUM_ATTRS {
        let mut attr_embs = Vec::with_capacity(NUM_VALUES_PER_ATTR);
        for v in 0..NUM_VALUES_PER_ATTR {
            let raw = engine.embed_token_f32(candidate_token_ids[a][v])?;
            attr_embs.push(rescale_to_norm_f32(&raw, mean_embed_norm));
        }
        target_embeds_vec.push(attr_embs.try_into().unwrap());
    }
    let target_embeds_normed: [[Vec<f32>; NUM_VALUES_PER_ATTR]; NUM_ATTRS] =
        target_embeds_vec.try_into().unwrap();

    let hidden_size = engine.hidden_size();

    // 3. Extract Agent A sender features strictly on DEV splits (`eval_pub` stays untouched until Stage A & B are frozen!).
    let mut dev_train_feats = Vec::with_capacity(splits.dev_train_pub.len());
    for ep in &splits.dev_train_pub {
        let (f, _) = engine.extract_sender_feature(&ep.private_dossier_a)?;
        dev_train_feats.push(f);
    }
    let mut dev_val_feats = Vec::with_capacity(splits.dev_val_pub.len());
    for ep in &splits.dev_val_pub {
        let (f, _) = engine.extract_sender_feature(&ep.private_dossier_a)?;
        dev_val_feats.push(f);
    }

    // 4. Stage A: Exact FP64 dual-Woodbury multi-slot ridge map (optimizer_updates = 0).
    let t_stage_a = Instant::now();
    let stage_a = fit_stage_a_ridge(
        &dev_train_feats,
        &splits.dev_train_truth,
        &dev_val_feats,
        &splits.dev_val_truth,
        &target_embeds_normed,
        mean_embed_norm,
    )?;
    let stage_a_fit_secs = t_stage_a.elapsed().as_secs_f64();
    eprintln!(
        "[wave-z4] stage_a fit done in {stage_a_fit_secs:.2}s (lambda_scale={}, dev_val_cos_top1={:.3}, elapsed={:.1}s)",
        stage_a.selected_lambda_scale,
        stage_a.dev_val_cosine_acc,
        t_start.elapsed().as_secs_f64(),
    );

    let dev_train_slots_a: Vec<[Vec<f32>; NUM_ATTRS]> = dev_train_feats
        .iter()
        .map(|f| stage_a.predict_slots_raw(f))
        .collect();
    let dev_val_slots_a: Vec<[Vec<f32>; NUM_ATTRS]> = dev_val_feats
        .iter()
        .map(|f| stage_a.predict_slots_raw(f))
        .collect();

    // 5. Stage B: Live CUDA filler-robust soft-thought + persistent-memory anchor training
    //    strictly on DEV splits (optimizer_updates > 0, explicitly logged!).
    let basis = build_stage_b_basis(
        engine,
        &candidate_token_ids,
        &target_embeds_normed,
        mean_embed_norm,
    )?;
    // Reserve >= 350s of the wall cap for the full held-out 9-arm evaluation.
    let train_deadline_secs = (cfg.gpu_wall_cap_secs - 350.0).max(120.0);
    let stage_b_train = train_stage_b_rge_adam(
        engine,
        &basis,
        &splits.dev_train_pub,
        &splits.dev_train_truth,
        &dev_train_slots_a,
        &splits.dev_val_pub,
        &splits.dev_val_truth,
        &dev_val_slots_a,
        &candidate_token_ids,
        cfg.stage_b_steps,
        cfg.seed,
        t_start,
        train_deadline_secs,
    )?;

    // 6. Held-Out Evaluation (`N_eval = 48` episodes x `4` facts = `192` queries across F = 0, 32, 128).
    //    100% literal zero cross-arm memoization (`eval_pub` touched ONLY here, freshly per arm!).

    // Arm 1: `arm_none` (0 tokens, 0 bytes)
    let arm_none = evaluate_arm_over_eval_split(
        engine,
        "arm_none",
        0,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner,
        &candidate_token_ids,
        |_eng, _i| {
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::None,
                comm_tokens: 0,
                wire_bytes: 0,
                compose_ms: 0.0,
                rel_l2_err: 0.0,
                sender_gpu_calls: 0,
            })
        },
    )?;

    // Arm 2: `arm_placebo_k4` (norm-matched random k=4 BF16 vectors fed into Layer 0)
    let arm_placebo_k4 = evaluate_arm_over_eval_split(
        engine,
        "arm_placebo_k4",
        0,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner,
        &candidate_token_ids,
        |_eng, i| {
            let t_c = Instant::now();
            let (wire, rel_err) =
                make_norm_matched_placebo_wire(cfg.seed, i, hidden_size, mean_embed_norm)?;
            let wire_len = wire.len();
            let decoded = SoftThoughtPacket::decode_wire_bytes(&wire, K_THOUGHTS, hidden_size)?;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(decoded, K_THOUGHTS),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms: t_c.elapsed().as_secs_f64() * 1000.0,
                rel_l2_err: rel_err,
                sender_gpu_calls: 0,
            })
        },
    )?;

    // Arm 2b (Extra Audit Control): `arm_placebo_stage_b_anchors` (norm-matched random k=4 BF16
    // vectors fed through Stage B's exact receiver anchor + rehearsal pipeline -> proves 0 leakage!)
    let arm_placebo_stage_b_anchors = evaluate_arm_over_eval_split(
        engine,
        "arm_placebo_stage_b_anchors",
        stage_b_train.optimizer_updates,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner,
        &candidate_token_ids,
        |_eng, i| {
            let t_c = Instant::now();
            let (wire, rel_err) =
                make_norm_matched_placebo_wire(cfg.seed ^ 0x55AA, i, hidden_size, mean_embed_norm)?;
            let wire_len = wire.len();
            let (seq, seq_len) = stage_b_train
                .params
                .assemble_receiver_sequence(&wire, &basis)?;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms: t_c.elapsed().as_secs_f64() * 1000.0,
                rel_l2_err: rel_err,
                sender_gpu_calls: 0,
            })
        },
    )?;

    // Arm 3: `arm_text_equal_budget_4tok` (Agent A generates strictly <= 4 English tokens)
    let arm_text_equal_budget_4tok = evaluate_arm_over_eval_split(
        engine,
        "arm_text_equal_budget_4tok",
        0,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner,
        &candidate_token_ids,
        |eng, i| {
            let ep = &splits.eval_pub[i];
            let (msg, n_toks, gen_ms) = eng.generate_bounded_sender_text(
                &ep.private_dossier_a,
                &ep.mission_id,
                cfg.equal_text_max_tokens,
            )?;
            let n_bytes = msg.len();
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::Text(msg),
                comm_tokens: n_toks,
                wire_bytes: n_bytes,
                compose_ms: gen_ms,
                rel_l2_err: 0.0,
                sender_gpu_calls: n_toks.max(1),
            })
        },
    )?;

    // Arm 4: `arm_text_unlimited_oracle` (Full ~42-token private dossier forwarded verbatim)
    let arm_text_unlimited_oracle = evaluate_arm_over_eval_split(
        engine,
        "arm_text_unlimited_oracle",
        0,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner,
        &candidate_token_ids,
        |eng, i| {
            let ep = &splits.eval_pub[i];
            let msg = format!("\n{}", ep.private_dossier_a);
            let n_toks = eng.tokenize(&msg).len();
            let n_bytes = msg.len();
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::Text(msg),
                comm_tokens: n_toks,
                wire_bytes: n_bytes,
                compose_ms: 0.0,
                rel_l2_err: 0.0,
                sender_gpu_calls: 0,
            })
        },
    )?;

    // Arm 5: `arm_z4_ridge_input_k4` (Stage A, optimizer_updates = 0, fresh sender pass per episode!)
    let arm_z4_ridge_input_k4 = evaluate_arm_over_eval_split(
        engine,
        "arm_z4_ridge_input_k4",
        0,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner,
        &candidate_token_ids,
        |eng, i| {
            let (feat, sender_ms) =
                eng.extract_sender_feature(&splits.eval_pub[i].private_dossier_a)?;
            let t_c = Instant::now();
            let (wire, rel_err) = stage_a.compose_wire_packet(&feat)?;
            let wire_len = wire.len();
            let decoded = SoftThoughtPacket::decode_wire_bytes(&wire, K_THOUGHTS, hidden_size)?;
            let compose_ms = sender_ms + t_c.elapsed().as_secs_f64() * 1000.0;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(decoded, K_THOUGHTS),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms,
                rel_l2_err: rel_err,
                sender_gpu_calls: 1,
            })
        },
    )?;

    // Arm 5cf: `arm_z4_ridge_counterfactual` (Stage A counterfactual swap, fresh sender pass!)
    let arm_z4_ridge_counterfactual = evaluate_arm_over_eval_split(
        engine,
        "arm_z4_ridge_counterfactual",
        0,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner,
        &candidate_token_ids,
        |eng, i| {
            let cf_j = splits.eval_cf_partner[i];
            let (feat, sender_ms) =
                eng.extract_sender_feature(&splits.eval_pub[cf_j].private_dossier_a)?;
            let t_c = Instant::now();
            let (wire, rel_err) = stage_a.compose_wire_packet(&feat)?;
            let wire_len = wire.len();
            let decoded = SoftThoughtPacket::decode_wire_bytes(&wire, K_THOUGHTS, hidden_size)?;
            let compose_ms = sender_ms + t_c.elapsed().as_secs_f64() * 1000.0;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(decoded, K_THOUGHTS),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms,
                rel_l2_err: rel_err,
                sender_gpu_calls: 1,
            })
        },
    )?;

    // Arm 6: `arm_z4_trained_filler_robust_k4` (Stage B, fresh sender pass per episode!)
    let arm_z4_trained_filler_robust_k4 = evaluate_arm_over_eval_split(
        engine,
        "arm_z4_trained_filler_robust_k4",
        stage_b_train.optimizer_updates,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner,
        &candidate_token_ids,
        |eng, i| {
            let (feat, sender_ms) =
                eng.extract_sender_feature(&splits.eval_pub[i].private_dossier_a)?;
            let t_c = Instant::now();
            let slots_a = stage_a.predict_slots_raw(&feat);
            let (wire, rel_err) = stage_b_train
                .params
                .compose_sender_wire_packet(&slots_a, &basis)?;
            let wire_len = wire.len();
            let (seq, seq_len) = stage_b_train
                .params
                .assemble_receiver_sequence(&wire, &basis)?;
            let compose_ms = sender_ms + t_c.elapsed().as_secs_f64() * 1000.0;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms,
                rel_l2_err: rel_err,
                sender_gpu_calls: 1,
            })
        },
    )?;

    // Arm 6cf: `arm_z4_trained_counterfactual` (Stage B counterfactual swap, fresh sender pass!)
    let arm_z4_trained_counterfactual = evaluate_arm_over_eval_split(
        engine,
        "arm_z4_trained_counterfactual",
        stage_b_train.optimizer_updates,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner,
        &candidate_token_ids,
        |eng, i| {
            let cf_j = splits.eval_cf_partner[i];
            let (feat, sender_ms) =
                eng.extract_sender_feature(&splits.eval_pub[cf_j].private_dossier_a)?;
            let t_c = Instant::now();
            let slots_a = stage_a.predict_slots_raw(&feat);
            let (wire, rel_err) = stage_b_train
                .params
                .compose_sender_wire_packet(&slots_a, &basis)?;
            let wire_len = wire.len();
            let (seq, seq_len) = stage_b_train
                .params
                .assemble_receiver_sequence(&wire, &basis)?;
            let compose_ms = sender_ms + t_c.elapsed().as_secs_f64() * 1000.0;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms,
                rel_l2_err: rel_err,
                sender_gpu_calls: 1,
            })
        },
    )?;

    // 7. Exact Paired McNemar Statistical Contrasts at Every Filler Level (`F = 0, 32, 128`).
    let mut mcnemar_by_filler = serde_json::Map::new();
    for (f_idx, &f_val) in FILLER_LEVELS.iter().enumerate() {
        let key = format!("F_{f_val}");
        mcnemar_by_filler.insert(
            key,
            json!({
                "ridge_vs_none": paired_mcnemar_json(
                    &arm_z4_ridge_input_k4.correct_orig[f_idx],
                    &arm_none.correct_orig[f_idx],
                    "arm_z4_ridge_input_k4 vs arm_none",
                )?,
                "ridge_vs_placebo": paired_mcnemar_json(
                    &arm_z4_ridge_input_k4.correct_orig[f_idx],
                    &arm_placebo_k4.correct_orig[f_idx],
                    "arm_z4_ridge_input_k4 vs arm_placebo_k4",
                )?,
                "ridge_vs_text_4tok": paired_mcnemar_json(
                    &arm_z4_ridge_input_k4.correct_orig[f_idx],
                    &arm_text_equal_budget_4tok.correct_orig[f_idx],
                    "arm_z4_ridge_input_k4 vs arm_text_equal_budget_4tok",
                )?,
                "trained_vs_none": paired_mcnemar_json(
                    &arm_z4_trained_filler_robust_k4.correct_orig[f_idx],
                    &arm_none.correct_orig[f_idx],
                    "arm_z4_trained_filler_robust_k4 vs arm_none",
                )?,
                "trained_vs_placebo": paired_mcnemar_json(
                    &arm_z4_trained_filler_robust_k4.correct_orig[f_idx],
                    &arm_placebo_k4.correct_orig[f_idx],
                    "arm_z4_trained_filler_robust_k4 vs arm_placebo_k4",
                )?,
                "trained_vs_placebo_stage_b_anchors": paired_mcnemar_json(
                    &arm_z4_trained_filler_robust_k4.correct_orig[f_idx],
                    &arm_placebo_stage_b_anchors.correct_orig[f_idx],
                    "arm_z4_trained_filler_robust_k4 vs arm_placebo_stage_b_anchors",
                )?,
                "trained_vs_text_4tok": paired_mcnemar_json(
                    &arm_z4_trained_filler_robust_k4.correct_orig[f_idx],
                    &arm_text_equal_budget_4tok.correct_orig[f_idx],
                    "arm_z4_trained_filler_robust_k4 vs arm_text_equal_budget_4tok",
                )?,
                "trained_vs_ridge": paired_mcnemar_json(
                    &arm_z4_trained_filler_robust_k4.correct_orig[f_idx],
                    &arm_z4_ridge_input_k4.correct_orig[f_idx],
                    "arm_z4_trained_filler_robust_k4 vs arm_z4_ridge_input_k4",
                )?,
                "trained_vs_text_unlimited": paired_mcnemar_json(
                    &arm_z4_trained_filler_robust_k4.correct_orig[f_idx],
                    &arm_text_unlimited_oracle.correct_orig[f_idx],
                    "arm_z4_trained_filler_robust_k4 vs arm_text_unlimited_oracle",
                )?,
                "ridge_cf_flip_vs_none": paired_mcnemar_json(
                    &arm_z4_ridge_counterfactual.matched_cf[f_idx],
                    &arm_none.matched_cf[f_idx],
                    "arm_z4_ridge_counterfactual(cf_flip) vs arm_none(cf_rate)",
                )?,
                "trained_cf_flip_vs_none": paired_mcnemar_json(
                    &arm_z4_trained_counterfactual.matched_cf[f_idx],
                    &arm_none.matched_cf[f_idx],
                    "arm_z4_trained_counterfactual(cf_flip) vs arm_none(cf_rate)",
                )?,
            }),
        );
    }

    let total_wall_secs = t_start.elapsed().as_secs_f64();
    let total_gpu_calls = stage_b_train.gpu_calls
        + arm_none.gpu_calls
        + arm_placebo_k4.gpu_calls
        + arm_placebo_stage_b_anchors.gpu_calls
        + arm_text_equal_budget_4tok.gpu_calls
        + arm_text_unlimited_oracle.gpu_calls
        + arm_z4_ridge_input_k4.gpu_calls
        + arm_z4_ridge_counterfactual.gpu_calls
        + arm_z4_trained_filler_robust_k4.gpu_calls
        + arm_z4_trained_counterfactual.gpu_calls;

    let n_eval = splits.eval_pub.len();
    let rehearsal_scores_json: Vec<Value> = stage_b_train
        .rehearsal_dev_val_scores
        .iter()
        .map(|(r, loss, accs)| {
            json!({
                "rehearsal_passes": r,
                "dev_val_weighted_ce": loss,
                "dev_val_acc_f0": accs[0],
                "dev_val_acc_f32": accs[1],
                "dev_val_acc_f128": accs[2],
            })
        })
        .collect();

    let report = sort_json_value(&json!({
        "format": LATENT_TELEPATHY_FORMAT,
        "status": "completed",
        "enabled": true,
        "governance": {
            "regime": "latent_telepathy",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "stage_a_optimizer_updates": 0,
            "stage_b_optimizer_updates": stage_b_train.optimizer_updates,
            "total_optimizer_updates": stage_b_train.optimizer_updates,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "within_gpu_wall_cap": total_wall_secs <= cfg.gpu_wall_cap_secs,
        },
        "runtime": {
            "backend": engine.backend_name(),
            "device": engine.device_name(),
            "model_label": engine.model_label(),
            "num_layers": engine.num_layers(),
            "hidden_size": hidden_size,
            "mean_embedding_norm": mean_embed_norm,
            "k_thoughts": K_THOUGHTS,
            "wire_bytes_per_episode_latent": K_THOUGHTS * hidden_size * 2,
            "equal_text_max_tokens": cfg.equal_text_max_tokens,
            "filler_levels": FILLER_LEVELS,
            "total_wall_secs": total_wall_secs,
            "total_gpu_calls": total_gpu_calls,
        },
        "split_integrity": {
            "seed": cfg.seed,
            "dev_train_episodes": splits.dev_train_pub.len(),
            "dev_val_episodes": splits.dev_val_pub.len(),
            "eval_episodes": n_eval,
            "eval_queries_per_filler_level": n_eval * NUM_ATTRS,
            "chance_accuracy": 1.0 / (NUM_VALUES_PER_ATTR as f64),
            "dev_train_mission_count": splits.dev_train_mission_count,
            "dev_val_mission_count": splits.dev_val_mission_count,
            "eval_mission_count": splits.eval_mission_count,
            "dev_eval_mission_overlap": 0,
            "dev_eval_signature_overlap": 0,
            "dev_eval_filler_depot_overlap": 0,
            "filler_target_word_leakage": splits.filler_target_word_leakage,
            "eval_cf_shared_attributes_max": 0,
            "eval_suite_sha256": splits.eval_suite_sha256,
        },
        "stage_a_fit": {
            "optimizer_updates": 0,
            "fit_wall_secs": stage_a_fit_secs,
            "selected_lambda_scale": stage_a.selected_lambda_scale,
            "dev_val_cosine_top1_acc": stage_a.dev_val_cosine_acc,
        },
        "stage_b_training": {
            "optimizer": "antithetic_rge_adam_2dir_mixed_filler",
            "trainable_params": stage_b_train.params.theta.len(),
            "optimizer_updates": stage_b_train.optimizer_updates,
            "selected_rehearsal_passes": stage_b_train.selected_rehearsal_passes,
            "rehearsal_dev_val_sweep": rehearsal_scores_json,
            "step_0_dev_val_weighted_ce": stage_b_train.step_0_dev_val_loss,
            "best_dev_val_weighted_ce": stage_b_train.best_dev_val_loss,
            "best_step": stage_b_train.best_step,
            "best_dev_val_acc_f0": stage_b_train.best_dev_val_acc_by_filler[0],
            "best_dev_val_acc_f32": stage_b_train.best_dev_val_acc_by_filler[1],
            "best_dev_val_acc_f128": stage_b_train.best_dev_val_acc_by_filler[2],
            "train_wall_secs": stage_b_train.train_wall_secs,
            "gpu_calls": stage_b_train.gpu_calls,
        },
        "arms": {
            "arm_none": arm_none.to_json(n_eval),
            "arm_placebo_k4": arm_placebo_k4.to_json(n_eval),
            "arm_placebo_stage_b_anchors": arm_placebo_stage_b_anchors.to_json(n_eval),
            "arm_text_equal_budget_4tok": arm_text_equal_budget_4tok.to_json(n_eval),
            "arm_text_unlimited_oracle": arm_text_unlimited_oracle.to_json(n_eval),
            "arm_z4_ridge_input_k4": arm_z4_ridge_input_k4.to_json(n_eval),
            "arm_z4_ridge_counterfactual": arm_z4_ridge_counterfactual.to_json(n_eval),
            "arm_z4_trained_filler_robust_k4": arm_z4_trained_filler_robust_k4.to_json(n_eval),
            "arm_z4_trained_counterfactual": arm_z4_trained_counterfactual.to_json(n_eval),
        },
        "paired_mcnemar": mcnemar_by_filler,
    }));

    assert_no_host_local_paths(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg.run_root.join(LATENT_TELEPATHY_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Unit Tests (Default-Off, Firewall, Disjoint Splits, Filler Hygiene, Mock E2E)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Physics-inspired CPU mock engine simulating Layer-0 soft-embedding injection with realistic
    /// fast-decay vs slow-decay WKV memory channels so Stage A succeeds at F=0, fades at F=32/128,
    /// and Stage B's live RGE-Adam learns slow-decay shifts + rehearsal anchors that survive filler!
    struct SyntheticTelepathyMockEngine {
        hidden_size: usize,
        vocab: BTreeMap<String, u32>,
        embed_table: Vec<Vec<f32>>,
        slow_decay_dir: Vec<f32>,
    }

    impl SyntheticTelepathyMockEngine {
        fn new() -> Self {
            let hidden_size = 48usize;
            let vocab_size = 128usize;
            let mut vocab = BTreeMap::new();
            let mut rng = SplitMix64::new(0xDEAD_BEEF_1234_5678);
            let mut embed_table: Vec<Vec<f32>> = (0..vocab_size)
                .map(|_| {
                    let v: Vec<f32> = (0..hidden_size)
                        .map(|_| (rng.next_f64_signed() as f32) * 0.2)
                        .collect();
                    rescale_to_norm_f32(&v, 2.0)
                })
                .collect();

            // Place the 32 candidate value embeddings on clean orthogonal coordinates 0..32.
            let mut next_id = 1u32;
            for a in 0..NUM_ATTRS {
                for v in 0..NUM_VALUES_PER_ATTR {
                    let key = format!(" {}", ATTR_VALUES[a][v]);
                    vocab.insert(key, next_id);
                    let mut row = vec![0.0_f32; hidden_size];
                    let coord = a * NUM_VALUES_PER_ATTR + v;
                    row[coord] = 2.0;
                    embed_table[next_id as usize] = row;
                    next_id += 1;
                }
            }

            // Slow-decay WKV write direction lives in the neutral embedding manifold (coords 32..48).
            let mut slow_decay_dir = vec![0.0_f32; hidden_size];
            slow_decay_dir[34] = 1.0;
            // Ensure neutral embeddings span coords 32..48 strongly so U_emb captures slow_decay_dir.
            for tid in (next_id as usize)..vocab_size {
                let mut row = vec![0.0_f32; hidden_size];
                let slot = 32 + (tid % 16);
                row[slot] = 2.0;
                row[34] += if tid % 3 == 0 { 1.2 } else { -0.4 };
                embed_table[tid] = rescale_to_norm_f32(&row, 2.0);
            }

            Self {
                hidden_size,
                vocab,
                embed_table,
                slow_decay_dir,
            }
        }

        fn parse_dossier_values(dossier: &str) -> [Option<usize>; NUM_ATTRS] {
            std::array::from_fn(|a| {
                for (v, &word) in ATTR_VALUES[a].iter().enumerate() {
                    if dossier.contains(&format!(" {word}")) {
                        return Some(v);
                    }
                }
                None
            })
        }
    }

    impl TelepathyEngine for SyntheticTelepathyMockEngine {
        fn backend_name(&self) -> &str {
            "synthetic_layer0_telepathy_cpu_mock"
        }
        fn device_name(&self) -> &str {
            "cpu_unit_test"
        }
        fn model_label(&self) -> &str {
            "mock-rwkv7-layer0-soft"
        }
        fn num_layers(&self) -> usize {
            2
        }
        fn hidden_size(&self) -> usize {
            self.hidden_size
        }
        fn vocab_size(&self) -> usize {
            self.embed_table.len()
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
                    35 + (h % 80)
                })
                .collect()
        }
        fn decode(&self, ids: &[u32]) -> String {
            format!("tok_{}", ids.len())
        }
        fn embed_token_f32(&self, token_id: u32) -> Result<Vec<f32>> {
            Ok(self.embed_table[token_id as usize].clone())
        }
        fn mean_embedding_norm(&self) -> Result<f32> {
            Ok(2.0)
        }
        fn extract_sender_feature(&mut self, private_dossier_a: &str) -> Result<(Vec<f32>, f64)> {
            let dim = 2 * self.hidden_size;
            let mut feat = vec![0.0_f32; dim];
            let vals = Self::parse_dossier_values(private_dossier_a);
            for a in 0..NUM_ATTRS {
                if let Some(v) = vals[a] {
                    feat[a * NUM_VALUES_PER_ATTR + v] = 3.0;
                    feat[self.hidden_size + a * NUM_VALUES_PER_ATTR + v] = 1.5;
                }
            }
            // Add mission-dependent nuisance noise in higher coords.
            let mut h = Sha256::new();
            h.update(private_dossier_a.as_bytes());
            let d = h.finalize();
            for j in 32..self.hidden_size {
                feat[j] = ((d[j % 32] as f32) / 255.0 - 0.5) * 0.4;
            }
            Ok((feat, 0.05))
        }
        fn generate_bounded_sender_text(
            &mut self,
            private_dossier_a: &str,
            _mission_id: &str,
            max_tokens: usize,
        ) -> Result<(String, usize, f64)> {
            // Realistic 4-token natural summary: uses 2 tokens on label/punctuation + 1 attribute value.
            let vals = Self::parse_dossier_values(private_dossier_a);
            let w0 = vals[0].map(|v| ATTR_VALUES[0][v]).unwrap_or("unknown");
            let msg = format!(" Sector: {w0},");
            Ok((msg, max_tokens.min(4), 0.1))
        }
        fn eval_receiver_multi_filler(
            &mut self,
            ep: &TelepathyEpisodePublic,
            message: ReceiverMessage<'_>,
            _candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
        ) -> Result<MultiFillerEvalLogits> {
            // Fast-decay WKV memory vs slow-decay WKV memory (in coords 0..32).
            let mut fast_mem = [0.0_f32; 32];
            let mut slow_mem = [0.0_f32; 32];

            match message {
                ReceiverMessage::None => {}
                ReceiverMessage::Text(text) => {
                    let vals = Self::parse_dossier_values(text);
                    let is_long = text.len() > 60;
                    for a in 0..NUM_ATTRS {
                        if let Some(v) = vals[a] {
                            fast_mem[a * NUM_VALUES_PER_ATTR + v] += 4.0;
                            if is_long {
                                slow_mem[a * NUM_VALUES_PER_ATTR + v] += 3.5;
                            }
                        }
                    }
                }
                ReceiverMessage::SoftEmbeddings {
                    embeds_f32,
                    seq_len,
                } => {
                    let c = self.hidden_size;
                    let mut prev_slow_gate = 0.0_f32;
                    for t in 0..seq_len {
                        let row = &embeds_f32[t * c..(t + 1) * c];
                        let slow_dot: f32 = (0..c)
                            .map(|j| row[j] * self.slow_decay_dir[j])
                            .sum::<f32>()
                            .max(0.0);
                        // Both current-row slow direction and previous anchor token-shift write into slow_mem!
                        let write_slow = (0.35 * slow_dot + 0.50 * prev_slow_gate).min(2.5);
                        for idx in 0..32 {
                            fast_mem[idx] += 1.4 * row[idx];
                            slow_mem[idx] += write_slow * row[idx];
                        }
                        prev_slow_gate = slow_dot;
                    }
                }
            }

            // Deterministic tiny tie-breaking noise per episode/filler so chance = 12.5%.
            let mut rng = SplitMix64::new(
                ep.mission_id
                    .bytes()
                    .fold(0x1234_5678u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64)),
            );
            let decays_fast = [1.0_f32, 0.08, 0.01];
            let decays_slow = [1.0_f32, 0.85, 0.72];

            let mut logits = [[[0.0_f32; NUM_VALUES_PER_ATTR]; NUM_ATTRS]; 3];
            for f_idx in 0..3 {
                for a in 0..NUM_ATTRS {
                    for v in 0..NUM_VALUES_PER_ATTR {
                        let idx = a * NUM_VALUES_PER_ATTR + v;
                        let noise = (rng.next_f64_signed() as f32) * 0.35;
                        logits[f_idx][a][v] =
                            decays_fast[f_idx] * fast_mem[idx] + decays_slow[f_idx] * slow_mem[idx] + noise;
                    }
                }
            }

            Ok(MultiFillerEvalLogits {
                logits,
                ingest_ms: 0.1,
                total_eval_ms: 0.3,
                gpu_calls: 1,
            })
        }
    }

    #[test]
    fn test_default_off_and_dual_firewall() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["regime"], "latent_telepathy");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["gpu_calls"], 0);

        assert!(
            assert_writable_latent_telepathy_dir(Path::new("runs/coord/r2"), "bad").is_err(),
            "firewall must reject runs/coord"
        );
        assert!(
            assert_writable_latent_telepathy_dir(
                Path::new("runs/wave-z4/unit-test-ok"),
                "ok"
            )
            .is_ok()
        );
    }

    #[test]
    fn test_disjoint_splits_filler_hygiene_and_cf_derangement() {
        let splits = build_disjoint_telepathy_splits(
            DEFAULT_TELEPATHY_SEED,
            DEFAULT_DEV_TRAIN_EPISODES,
            DEFAULT_DEV_VAL_EPISODES,
            DEFAULT_EVAL_EPISODES,
        )
        .unwrap();
        assert_eq!(splits.dev_train_pub.len(), 192);
        assert_eq!(splits.dev_val_pub.len(), 24);
        assert_eq!(splits.eval_pub.len(), 48);
        assert_eq!(splits.filler_target_word_leakage, 0);

        // Verify exact balanced 6/8 per attribute on eval.
        for a in 0..NUM_ATTRS {
            let mut counts = [0usize; NUM_VALUES_PER_ATTR];
            for t in &splits.eval_truth {
                counts[t.attr_value_indices[a]] += 1;
            }
            for c in counts {
                assert_eq!(c, 6, "eval attr {a} must be exactly balanced (6 per value)");
            }
        }

        // Verify 0/4 shared attributes between every eval episode and its counterfactual partner.
        for (i, &j) in splits.eval_cf_partner.iter().enumerate() {
            assert_ne!(i, j);
            for a in 0..NUM_ATTRS {
                assert_ne!(
                    splits.eval_truth[i].attr_value_indices[a],
                    splits.eval_truth[j].attr_value_indices[a]
                );
            }
        }
    }

    #[test]
    fn test_bf16_k4_wire_packet_roundtrip() {
        let vals: Vec<f32> = (0..(K_THOUGHTS * 32))
            .map(|i| ((i as f32) - 63.5) * 0.05)
            .collect();
        let (pkt, rel_err) = SoftThoughtPacket::from_f32_quantize(&vals, K_THOUGHTS, 32).unwrap();
        let wire = pkt.to_wire_bytes();
        assert_eq!(wire.len(), K_THOUGHTS * 32 * 2);
        assert!(rel_err < 0.01);
        let decoded = SoftThoughtPacket::decode_wire_bytes(&wire, K_THOUGHTS, 32).unwrap();
        assert_eq!(decoded.len(), vals.len());
        for (&orig, &rec) in vals.iter().zip(decoded.iter()) {
            assert_eq!(rec, bf16_to_f32(f32_to_bf16_rne(orig)));
        }
    }

    #[test]
    fn test_end_to_end_stage_a_and_stage_b_filler_survival_on_cpu_mock() {
        let run_root = PathBuf::from(format!(
            "runs/wave-z4/unit-test-telepathy-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&run_root);

        let cfg = LatentTelepathyConfig {
            enabled: true,
            run_root: run_root.clone(),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_TELEPATHY_SEED,
            dev_train_episodes: 64,
            dev_val_episodes: 16,
            eval_episodes: 32,
            stage_b_steps: 40,
            equal_text_max_tokens: 4,
            gpu_wall_cap_secs: 300.0,
        };
        let mut engine = SyntheticTelepathyMockEngine::new();
        let report = run_latent_telepathy_with_engine(&cfg, &mut engine).unwrap();
        assert_no_host_local_paths(&report).unwrap();

        assert_eq!(report["governance"]["regime"], "latent_telepathy");
        assert_eq!(report["governance"]["alpha_spent"], 0.0);
        assert_eq!(report["governance"]["teacher_calls"], 0);
        assert_eq!(report["governance"]["stage_a_optimizer_updates"], 0);
        assert_eq!(report["governance"]["stage_b_optimizer_updates"], 40);

        let none_f0 = report["arms"]["arm_none"]["by_filler"]["F_0"]["accuracy"]
            .as_f64()
            .unwrap();
        let placebo_f0 = report["arms"]["arm_placebo_k4"]["by_filler"]["F_0"]["accuracy"]
            .as_f64()
            .unwrap();
        let placebo_sb_f128 =
            report["arms"]["arm_placebo_stage_b_anchors"]["by_filler"]["F_128"]["accuracy"]
                .as_f64()
                .unwrap();
        let text4_f0 = report["arms"]["arm_text_equal_budget_4tok"]["by_filler"]["F_0"]["accuracy"]
            .as_f64()
            .unwrap();
        let ridge_f0 = report["arms"]["arm_z4_ridge_input_k4"]["by_filler"]["F_0"]["accuracy"]
            .as_f64()
            .unwrap();
        let ridge_f128 = report["arms"]["arm_z4_ridge_input_k4"]["by_filler"]["F_128"]["accuracy"]
            .as_f64()
            .unwrap();
        let trained_f0 =
            report["arms"]["arm_z4_trained_filler_robust_k4"]["by_filler"]["F_0"]["accuracy"]
                .as_f64()
                .unwrap();
        let trained_f128 =
            report["arms"]["arm_z4_trained_filler_robust_k4"]["by_filler"]["F_128"]["accuracy"]
                .as_f64()
                .unwrap();
        let trained_cf_f128 =
            report["arms"]["arm_z4_trained_counterfactual"]["by_filler"]["F_128"]["cf_flip_rate"]
                .as_f64()
                .unwrap();

        assert!(none_f0 < 0.30, "none should be near chance, got {none_f0}");
        assert!(placebo_f0 < 0.30, "placebo should be near chance, got {placebo_f0}");
        assert!(
            placebo_sb_f128 < 0.30,
            "placebo with Stage B anchors must carry 0 leaked info, got {placebo_sb_f128}"
        );
        assert!(
            ridge_f0 > 0.85 && ridge_f0 > text4_f0 + 0.30,
            "Stage A ridge must beat 4-tok text at F=0 (ridge={ridge_f0}, text4={text4_f0})"
        );
        assert!(
            trained_f0 > 0.85,
            "Stage B must preserve F=0 accuracy (got {trained_f0})"
        );
        assert!(
            trained_f128 > ridge_f128 + 0.25,
            "Stage B RGE-Adam must substantially beat Stage A at F=128 (trained={trained_f128}, ridge={ridge_f128})"
        );
        assert!(
            trained_cf_f128 > 0.50,
            "Stage B counterfactual swap must flip receiver to counterfactual values at F=128 (got {trained_cf_f128})"
        );

        let _ = fs::remove_dir_all(&run_root);
    }
}

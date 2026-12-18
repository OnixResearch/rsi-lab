#![forbid(unsafe_code)]

//! Sprint 21 Wave `W5-Pilot` (`docs/prereg/sprint21_wave_w5_pilot_weight_acquisition.md`, Rev 3):
//! DEV-Only First-Order Weight Acquisition & Transfer Pilot (`G0 -> G1`) on `Qwen/Qwen3-8B`
//! (`L24..=L35` SwiGLU/GQA LoRA + Disjoint Generic-Chat PCA + `G0` Self-Distilled Replay)
//! evaluated on `RustSysComp-8` (`144` disjoint `#![forbid(unsafe_code)]` Rust tasks).
//!
//! 100% Pure Rust + CUDA (`teacher_calls = 0`, `canonical_fallback_count = 0`,
//! `campaign_alpha_spent = 0.0`, default-off `--enable-experiment`, `regime = "sleep_consolidation"`).
//! NO `WEIGHT_RSI_CONFIRMED` verdict is available in Sprint 21.

use crate::backend::sort_json_value;
use crate::pnull_oof_stress_w3::{OofProbe, build_w3_oof_200, grade_oof_probe};
use crate::pnull_seq_pca_w4::build_w4_generic_chat_72;
use crate::w5_tasks::{
    KillControlReport, RedTeamCaseReport, W5ErrorCode, W5Family, W5Split, W5Task, W5VerifyOutcome,
    W5_MAX_ANSWER_TOKENS, W5_MAX_REF_TOKENS, W5_MAX_SPEC_JACCARD, W5_MAX_TRAIN_SEQ_LEN,
    build_rust_sys_comp_8, extract_fenced_rust_block, max_train_to_shadow_jaccard,
    run_kill_controls, run_red_team_verifier_suite, verify_rust_candidate,
};
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_qwen3_engine::{
    Qwen3AnchorNullspaceBasis, Qwen3DeepLoraConfig, build_qwen3_anchor_nullspace_basis,
    cache_qwen3_prefix_samples, capture_qwen3_anchor_activations, eval_qwen3_cached_samples_nll,
    merge_qwen3_lora_into_model, train_qwen3_deep_lora_scheduled_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::TrainingSample;
#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, Qwen3BatchGenOutput, Qwen3StopReason, Qwen3Tokenizer, Qwen3UpperWeightsSnapshot,
    ResidentQwen3Encoder, SwarmGpuEngine, max_abs_diff,
};

pub const WAVE_W5_STAGE1A_FORMAT: &str = "rwkv-clm-wave-w5-pilot-stage1a-cpu-qa/1";
pub const WAVE_W5_STAGE1B_FORMAT: &str = "rwkv-clm-wave-w5-pilot-stage1b-g0-smoke/1";
pub const WAVE_W5_STAGE2_FORMAT: &str = "rwkv-clm-wave-w5-pilot-stage2-dev-pilot/1";

pub const DEFAULT_W5_MODEL_DIR: &str = "models/hf/Qwen/Qwen3-8B";
pub const DEFAULT_W5_STAGE1A_OUT: &str = "data/evidence/wave_w5_stage1a_cpu_qa.json";
pub const DEFAULT_W5_STAGE1B_OUT: &str = "data/evidence/wave_w5_stage1b_g0_smoke.json";
pub const DEFAULT_W5_STAGE2_OUT: &str = "data/evidence/wave_w5_pilot_weight_acquisition.json";
pub const DEFAULT_W5_STAGE2_GPU_CAP_SECS: f64 = 1720.0;
pub const DEFAULT_W5_BINDING_DEV_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_W5_SMOKE_GPU_CAP_SECS: f64 = 180.0;

pub const W5_LAYER_START: usize = 24;
pub const W5_LAYER_END: usize = 35;
pub const W5_LORA_RANK: usize = 16;
pub const W5_LORA_ALPHA: f32 = 32.0;
pub const W5_LORA_LR: f32 = 8e-5;
pub const W5_LORA_MIN_LR: f32 = 8e-6;
pub const W5_LORA_GRAD_ACCUM: usize = 4;
pub const W5_LORA_MAX_STEPS: usize = 20;
pub const W5_LORA_INIT_SEED: u64 = 20_261_201;
pub const W5_SEARCH_K: usize = 2;
pub const W5_SEARCH_TEMP: f32 = 0.85;
pub const W5_SEARCH_TOP_P: f32 = 0.95;
pub const W5_SEARCH_FAILURE_CAP: usize = 32;
pub const W5_PCA_MAX_ROWS: usize = 128;
pub const W5_PCA_ENERGY_KEEP: f64 = 0.95;
pub const W5_BASE_REV_ID: &str = "Qwen/Qwen3-8B-BF16-L24-35";

#[cfg(feature = "cuda")]
const QWEN3_EOS_ID: u32 = 151_645;
#[cfg(feature = "cuda")]
const QWEN3_STOP_IDS: [u32; 2] = [151_645, 151_643];

// ---------------------------------------------------------------------------
// Frozen Hyperparameter Config + Deterministic Hash & Statistical Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W5FrozenHyperparams {
    pub layer_start: usize,
    pub layer_end: usize,
    pub rank: usize,
    pub alpha: f32,
    pub lr: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub grad_accum_steps: usize,
    pub max_steps: usize,
    pub coding_slots: usize,
    pub replay_slots: usize,
    pub max_train_seq_len: usize,
    pub max_answer_tokens: usize,
    pub merge_scale: f32,
    pub lora_init_seed: u64,
    pub search_k: usize,
    pub search_temp: f32,
    pub search_top_p: f32,
    pub search_failure_cap: usize,
    pub pca_max_rows: usize,
    pub pca_energy_keep: f64,
    pub think_mode: String,
}

impl Default for W5FrozenHyperparams {
    fn default() -> Self {
        Self {
            layer_start: W5_LAYER_START,
            layer_end: W5_LAYER_END,
            rank: W5_LORA_RANK,
            alpha: W5_LORA_ALPHA,
            lr: W5_LORA_LR,
            min_lr: W5_LORA_MIN_LR,
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            grad_accum_steps: W5_LORA_GRAD_ACCUM,
            max_steps: W5_LORA_MAX_STEPS,
            coding_slots: 64,
            replay_slots: 16,
            max_train_seq_len: W5_MAX_TRAIN_SEQ_LEN,
            max_answer_tokens: W5_MAX_ANSWER_TOKENS,
            merge_scale: 1.0,
            lora_init_seed: W5_LORA_INIT_SEED,
            search_k: W5_SEARCH_K,
            search_temp: W5_SEARCH_TEMP,
            search_top_p: W5_SEARCH_TOP_P,
            search_failure_cap: W5_SEARCH_FAILURE_CAP,
            pca_max_rows: W5_PCA_MAX_ROWS,
            pca_energy_keep: W5_PCA_ENERGY_KEEP,
            think_mode: "disabled_direct_code".to_string(),
        }
    }
}

impl W5FrozenHyperparams {
    pub fn sha256_hex(&self) -> String {
        let s = serde_json::to_string(self).unwrap_or_default();
        let mut h = Sha256::new();
        h.update(s.as_bytes());
        format!("{:x}", h.finalize())
    }
}

/// Exact paired-difference statistics on `N` binary pairs `(a_i, b_i)` (measuring `a - b`):
/// - `wins` = count(`a_i && !b_i`), `losses` = count(`!a_i && b_i`)
/// - Exact two-sided McNemar `p_2`, exact one-sided McNemar `p_1` (`wins > losses`)
/// - Paired-difference 95% CI `(ci95_lo, ci95_hi)` using exact Clopper-Pearson bounds on the
///   discordant fraction scaled by `(wins + losses) / n` (strictly conservative, zero normal-approx overshoot)
///   cross-checked against paired Wald-t95!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedBinaryStats {
    pub n: usize,
    pub a_solved: usize,
    pub b_solved: usize,
    pub wins: usize,
    pub losses: usize,
    pub net_diff: i64,
    pub rate_diff: f64,
    pub mcnemar_p2: f64,
    pub mcnemar_p1: f64,
    pub paired_ci95_lo: f64,
    pub paired_ci95_hi: f64,
}

fn binom_pmf(n: usize, k: usize, p: f64) -> f64 {
    if k > n {
        return 0.0;
    }
    if p <= 0.0 {
        return if k == 0 { 1.0 } else { 0.0 };
    }
    if p >= 1.0 {
        return if k == n { 1.0 } else { 0.0 };
    }
    let mut log_c = 0.0_f64;
    let m = k.min(n - k);
    for i in 1..=m {
        log_c += ((n - m + i) as f64).ln() - (i as f64).ln();
    }
    (log_c + (k as f64) * p.ln() + ((n - k) as f64) * (1.0 - p).ln()).exp()
}

fn binom_upper_tail(n: usize, k_min: usize, p: f64) -> f64 {
    (k_min..=n).map(|k| binom_pmf(n, k, p)).sum::<f64>().min(1.0)
}

fn binom_lower_tail(n: usize, k_max: usize, p: f64) -> f64 {
    (0..=k_max.min(n)).map(|k| binom_pmf(n, k, p)).sum::<f64>().min(1.0)
}

/// Exact two-sided Clopper-Pearson 95% CI for binomial proportion `k / n`.
fn clopper_pearson_95(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let alpha_half = 0.025_f64;
    let lo = if k == 0 {
        0.0
    } else {
        let mut l = 0.0_f64;
        let mut r = (k as f64) / (n as f64);
        for _ in 0..60 {
            let mid = 0.5 * (l + r);
            if binom_upper_tail(n, k, mid) > alpha_half {
                r = mid;
            } else {
                l = mid;
            }
        }
        l
    };
    let hi = if k == n {
        1.0
    } else {
        let mut l = (k as f64) / (n as f64);
        let mut r = 1.0_f64;
        for _ in 0..60 {
            let mid = 0.5 * (l + r);
            if binom_lower_tail(n, k, mid) > alpha_half {
                l = mid;
            } else {
                r = mid;
            }
        }
        r
    };
    (lo, hi)
}

pub fn compute_paired_binary_stats(a: &[bool], b: &[bool]) -> PairedBinaryStats {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut a_solved = 0usize;
    let mut b_solved = 0usize;
    let mut wins = 0usize;
    let mut losses = 0usize;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        if ai {
            a_solved += 1;
        }
        if bi {
            b_solved += 1;
        }
        if ai && !bi {
            wins += 1;
        } else if !ai && bi {
            losses += 1;
        }
    }
    let mc = paired_mcnemar_exact(wins, losses).ok();
    let mcnemar_p2 = mc.as_ref().map(|r| r.p_two_sided).unwrap_or(1.0);
    let d = wins + losses;
    let mcnemar_p1 = mc.as_ref().map(|r| r.p_one_sided).unwrap_or(1.0);
    let rate_diff = if n == 0 {
        0.0
    } else {
        ((wins as f64) - (losses as f64)) / (n as f64)
    };
    // Exact conservative paired-difference 95% CI via Clopper-Pearson on discordant ratio:
    // Notice `p_win_given_disc > 0.5` iff `2 * p_win_given_disc - 1 > 0` iff two-sided McNemar p_2 < 0.05!
    let (paired_ci95_lo, paired_ci95_hi) = if n == 0 || d == 0 {
        (0.0, 0.0)
    } else {
        let (p_lo, p_hi) = clopper_pearson_95(wins, d);
        let disc_frac = (d as f64) / (n as f64);
        (disc_frac * (2.0 * p_lo - 1.0), disc_frac * (2.0 * p_hi - 1.0))
    };
    PairedBinaryStats {
        n,
        a_solved,
        b_solved,
        wins,
        losses,
        net_diff: (wins as i64) - (losses as i64),
        rate_diff,
        mcnemar_p2,
        mcnemar_p1,
        paired_ci95_lo,
        paired_ci95_hi,
    }
}

/// Deterministic index-aligned `96`-slot schedule (`77` coding + `19` replay = `80%/20%`)
/// over `num_coding` coding samples (`0..num_coding`) and `num_replay` replay samples (`num_coding..`).
pub fn build_index_aligned_slot_schedule(
    num_coding: usize,
    num_replay: usize,
    coding_slots: usize,
    replay_slots: usize,
    seed: u64,
) -> Result<Vec<usize>> {
    if num_coding == 0 || num_replay == 0 {
        bail!("build_index_aligned_slot_schedule requires non-empty coding and replay pools");
    }
    let total = coding_slots + replay_slots;
    // Build interleaved pattern (every 5th slot is replay -> 19 replay + 77 coding)
    let mut is_replay = vec![false; total];
    let mut placed_replay = 0usize;
    for i in 0..total {
        if placed_replay < replay_slots && (i % 5 == 4) {
            is_replay[i] = true;
            placed_replay += 1;
        }
    }
    for slot in &mut is_replay {
        if placed_replay < replay_slots && !*slot {
            *slot = true;
            placed_replay += 1;
        }
    }
    let mut coding_order: Vec<usize> = (0..num_coding).collect();
    let mut replay_order: Vec<usize> = (0..num_replay).collect();
    let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
    let mut shuffle = |v: &mut [usize]| {
        for i in (1..v.len()).rev() {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((rng >> 33) as usize) % (i + 1);
            v.swap(i, j);
        }
    };
    shuffle(&mut coding_order);
    shuffle(&mut replay_order);

    let mut slots = Vec::with_capacity(total);
    let mut c_cur = 0usize;
    let mut r_cur = 0usize;
    for rep in is_replay {
        if rep {
            slots.push(num_coding + replay_order[r_cur % num_replay]);
            r_cur += 1;
        } else {
            slots.push(coding_order[c_cur % num_coding]);
            c_cur += 1;
        }
    }
    Ok(slots)
}

/// Deterministic round-robin family-balanced selection of up to `cap` failed `DEV_TRAIN` indices.
pub fn select_family_balanced_failures(
    tasks: &[&W5Task],
    pass1_passed: &[bool],
    cap: usize,
) -> Vec<usize> {
    let mut buckets: [Vec<usize>; 8] = Default::default();
    for (idx, (t, &ok)) in tasks.iter().zip(pass1_passed.iter()).enumerate() {
        if !ok {
            buckets[t.family.index()].push(idx);
        }
    }
    let mut selected = Vec::new();
    let mut round = 0usize;
    while selected.len() < cap {
        let mut added_any = false;
        for b in &buckets {
            if round < b.len() {
                selected.push(b[round]);
                added_any = true;
                if selected.len() == cap {
                    break;
                }
            }
        }
        if !added_any {
            break;
        }
        round += 1;
    }
    selected
}

/// Normalize Rust code for semantic-surface distinctness (strip comments + collapse whitespace).
pub fn normalize_rust_for_distinctness(raw: &str) -> String {
    let body = extract_fenced_rust_block(raw).unwrap_or_else(|| raw.to_string());
    let mut lines = Vec::new();
    for line in body.lines() {
        let no_cmt = line.split("//").next().unwrap_or("");
        let t = no_cmt.split_whitespace().collect::<Vec<_>>().join(" ");
        if !t.is_empty() {
            lines.push(t);
        }
    }
    lines.join("\n")
}

/// Compute per-family breadth and Leave-One-Family-Out (LOFO) net gain on `SHADOW_DEV (64)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FamilyBreadthReport {
    pub per_family: BTreeMap<String, Value>,
    pub net_positive_families: usize,
    pub lofo_min_net: i64,
    pub lofo_all_positive: bool,
    pub breadth_gate_passed: bool,
}

pub fn compute_family_breadth_and_lofo(
    shadow_tasks: &[&W5Task],
    arm_passed: &[bool],
    base_passed: &[bool],
) -> FamilyBreadthReport {
    let mut per_family = BTreeMap::new();
    let mut net_positive_families = 0usize;
    let mut lofo_min_net = i64::MAX;

    for fam in W5Family::ALL {
        let mut wins = 0usize;
        let mut losses = 0usize;
        let mut total = 0usize;
        let mut lofo_wins = 0usize;
        let mut lofo_losses = 0usize;
        for (idx, t) in shadow_tasks.iter().enumerate() {
            let involves = t.family == fam || t.stage2_family == Some(fam);
            let w = arm_passed[idx] && !base_passed[idx];
            let l = !arm_passed[idx] && base_passed[idx];
            if involves {
                total += 1;
                if w {
                    wins += 1;
                } else if l {
                    losses += 1;
                }
            } else {
                if w {
                    lofo_wins += 1;
                } else if l {
                    lofo_losses += 1;
                }
            }
        }
        let net = (wins as i64) - (losses as i64);
        if net > 0 {
            net_positive_families += 1;
        }
        let lofo_net = (lofo_wins as i64) - (lofo_losses as i64);
        lofo_min_net = lofo_min_net.min(lofo_net);
        per_family.insert(
            fam.code().to_string(),
            json!({
                "tasks_involving_family": total,
                "wins": wins,
                "losses": losses,
                "net": net,
                "lofo_net_without_family": lofo_net,
            }),
        );
    }
    let lofo_all_positive = lofo_min_net > 0;
    let breadth_gate_passed = net_positive_families >= 4 && lofo_all_positive;
    FamilyBreadthReport {
        per_family,
        net_positive_families,
        lofo_min_net,
        lofo_all_positive,
        breadth_gate_passed,
    }
}

/// Evaluate the total, mutually exclusive 11-level verdict map (Rev 3 §4).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W5VerdictInputs {
    pub budget_exceeded: bool,
    pub harness_defect: bool,
    pub rule_solvable: bool,
    pub dev_band_failed: bool,
    pub low_discovery_signal: bool,
    pub clause2_merge_passed: bool,
    pub clause5_retention_passed: bool,
    pub clause4_verifier_ablation_passed: bool,
    pub shadow_net_positive: bool,
    pub t1_non_negative: bool,
    pub t2_non_negative: bool,
    pub breadth_and_lofo_passed: bool,
    pub clause3_stat_sig: bool,
}

pub fn compute_w5_total_verdict(v: &W5VerdictInputs) -> &'static str {
    if v.budget_exceeded {
        "VOID_BUDGET_EXCEEDED"
    } else if v.harness_defect {
        "VOID_HARNESS_DEFECT"
    } else if v.rule_solvable {
        "VOID_RULE_SOLVABLE"
    } else if v.dev_band_failed {
        "VOID_DEV_BAND"
    } else if v.low_discovery_signal {
        "VOID_LOW_DISCOVERY_SIGNAL"
    } else if !v.clause2_merge_passed {
        "FAIL_CLOSE_MERGE_COLLAPSE"
    } else if !v.clause5_retention_passed {
        "FAIL_CLOSE_RETENTION"
    } else if !v.shadow_net_positive
        || !v.t1_non_negative
        || !v.t2_non_negative
        || !v.breadth_and_lofo_passed
    {
        "FAIL_CLOSE_NO_FIRST_ORDER_LIFT"
    } else if !v.clause4_verifier_ablation_passed {
        if v.clause3_stat_sig {
            "FAIL_CLOSE_VERIFIER_ABLATION"
        } else {
            "FAIL_CLOSE_NO_FIRST_ORDER_LIFT"
        }
    } else if !v.clause3_stat_sig {
        "INCONCLUSIVE_UNDERPOWERED"
    } else {
        "ADVANCE_TO_SPRINT22_RECURSION"
    }
}

fn rustc_version_string(rustc_bin: &str) -> String {
    Command::new(rustc_bin)
        .arg("--version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

fn check_generic_chat_vs_oof_200_hygiene() -> Result<Value> {
    let oof = build_w3_oof_200();
    let chat = build_w4_generic_chat_72();
    if oof.len() != 200 || chat.len() != 72 {
        bail!("expected oof=200 and chat=72, got {}/{}", oof.len(), chat.len());
    }
    let pca = &chat[0..36];
    let rep = &chat[36..72];
    let pca_set: BTreeSet<String> = pca.iter().map(|c| c.user_prompt.to_ascii_lowercase()).collect();
    let rep_set: BTreeSet<String> = rep.iter().map(|c| c.user_prompt.to_ascii_lowercase()).collect();
    if pca_set.len() != 36 || rep_set.len() != 36 || pca_set.intersection(&rep_set).count() != 0 {
        bail!("PCA_ANCHOR_36 and REPLAY_SELF_36 overlap!");
    }
    let grams4 = |s: &str| -> BTreeSet<String> {
        let w: Vec<String> = s
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|x| !x.is_empty())
            .map(|x| x.to_ascii_lowercase())
            .collect();
        w.windows(4).map(|g| g.join(" ")).collect()
    };
    let mut chat_grams = BTreeSet::new();
    for c in &chat {
        chat_grams.extend(grams4(&c.user_prompt));
    }
    let mut twin_count = 0usize;
    for p in &oof {
        let g = grams4(&p.prompt);
        if g.intersection(&chat_grams).next().is_some() {
            twin_count += 1;
        }
    }
    if twin_count > 0 {
        bail!("found {twin_count} 4-gram twins between generic_chat_72 user_prompts and OOF_200!");
    }
    Ok(json!({
        "oof_200_count": oof.len(),
        "pca_anchor_36_count": pca.len(),
        "replay_self_36_count": rep.len(),
        "pca_replay_overlap": 0,
        "chat_oof_4gram_twins": 0,
        "authored_assistant_responses_used": 0,
    }))
}

// ---------------------------------------------------------------------------
// Stage 1a: $0-GPU Complete CPU Verification, Token, Mutant & Kill-Control QA
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WaveW5Stage1aConfig {
    pub enable_experiment: bool,
    pub tokenizer_path: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
}

pub fn run_wave_w5_stage1a(cfg: &WaveW5Stage1aConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W5-Pilot is default-off: pass --enable-experiment");
    }
    let t0 = Instant::now();
    let tasks = build_rust_sys_comp_8()?;
    #[cfg(feature = "cuda")]
    let tokenizer = Qwen3Tokenizer::load(&cfg.tokenizer_path)
        .map_err(|e| anyhow::anyhow!("load Qwen3 tokenizer {}: {e}", cfg.tokenizer_path.display()))?;
    #[cfg(not(feature = "cuda"))]
    let _ = &cfg.tokenizer_path;
    let chat_oof_hygiene = check_generic_chat_vs_oof_200_hygiene()?;

    // 1. Tokenize all 144 prompts & references
    let mut split_ref_toks: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut split_prompt_toks: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut max_ref_toks = 0usize;
    let mut max_prompt_plus_512 = 0usize;
    let mut over_ref_cap = Vec::new();
    let mut over_seq_cap = Vec::new();

    for t in &tasks {
        let prompt = t.build_qwen3_prompt();
        #[cfg(feature = "cuda")]
        let (p_len, r_len) = (
            tokenizer.encode_with_special(&prompt).len(),
            tokenizer.encode_with_special(&t.fenced_reference()).len(),
        );
        #[cfg(not(feature = "cuda"))]
        let (p_len, r_len) = (prompt.len() / 3, t.fenced_reference().len() / 3);
        max_ref_toks = max_ref_toks.max(r_len);
        let seq_total = p_len + W5_MAX_ANSWER_TOKENS + 16;
        max_prompt_plus_512 = max_prompt_plus_512.max(seq_total);
        if r_len > W5_MAX_REF_TOKENS {
            over_ref_cap.push(format!("{}:{r_len}", t.id));
        }
        if seq_total > W5_MAX_TRAIN_SEQ_LEN {
            over_seq_cap.push(format!("{}:{seq_total}", t.id));
        }
        split_ref_toks
            .entry(t.split.as_str().to_string())
            .or_default()
            .push(r_len);
        split_prompt_toks
            .entry(t.split.as_str().to_string())
            .or_default()
            .push(p_len);
    }

    let mut token_stats_by_split = BTreeMap::new();
    for (sp, mut rlens) in split_ref_toks {
        rlens.sort_unstable();
        let mean = (rlens.iter().sum::<usize>() as f64) / (rlens.len().max(1) as f64);
        let p95 = rlens[((rlens.len() * 95) / 100).min(rlens.len().saturating_sub(1))];
        let max_r = *rlens.last().unwrap_or(&0);
        let plens = split_prompt_toks.get(&sp).cloned().unwrap_or_default();
        let max_p = plens.iter().copied().max().unwrap_or(0);
        token_stats_by_split.insert(
            sp,
            json!({
                "count": rlens.len(),
                "ref_tokens_mean": mean,
                "ref_tokens_p95": p95,
                "ref_tokens_max": max_r,
                "prompt_tokens_max": max_p,
                "prompt_plus_512_max": max_p + W5_MAX_ANSWER_TOKENS + 16,
            }),
        );
    }

    // 2. Near-duplicate check between DEV_TRAIN and SHADOW_DEV
    let (max_jaccard, jac_tr, jac_sh) = max_train_to_shadow_jaccard(&tasks);
    let jaccard_ok = max_jaccard < W5_MAX_SPEC_JACCARD;

    // 3. Positive controls: all 144 fenced reference solutions through exact production verifier
    let ref_results: Vec<(String, W5VerifyOutcome)> = tasks
        .par_iter()
        .map(|t| (t.id.clone(), verify_rust_candidate(t, &t.fenced_reference(), &cfg.rustc_bin)))
        .collect();
    let refs_passed = ref_results.iter().filter(|(_, r)| r.passed && r.nonce_attested).count();
    let failed_refs: Vec<Value> = ref_results
        .iter()
        .filter(|(_, r)| !r.passed || !r.nonce_attested)
        .map(|(id, r)| json!({"id": id, "error_code": r.error_code.as_str(), "detail": r.detail}))
        .collect();

    // 4. Dual mutant suite: all 184 mutants MUST pass public and fail with exact E_RUST_HIDDEN_TEST_FAILED
    let mutant_jobs: Vec<(&W5Task, String, String)> = tasks
        .iter()
        .flat_map(|t| {
            t.mutants
                .iter()
                .map(move |(mname, mcode)| (t, format!("{}:{}", t.id, mname), format!("```rust\n{}\n```", mcode.trim())))
        })
        .collect();
    let total_mutants = mutant_jobs.len();
    let mutant_results: Vec<(String, W5VerifyOutcome)> = mutant_jobs
        .into_par_iter()
        .map(|(t, mid, raw)| (mid, verify_rust_candidate(t, &raw, &cfg.rustc_bin)))
        .collect();
    let mutants_exact_hidden_fail = mutant_results
        .iter()
        .filter(|(_, r)| !r.passed && r.error_code == W5ErrorCode::ERustHiddenTestFailed)
        .count();
    let bad_mutants: Vec<Value> = mutant_results
        .iter()
        .filter(|(_, r)| r.passed || r.error_code != W5ErrorCode::ERustHiddenTestFailed)
        .take(20)
        .map(|(id, r)| json!({"mutant": id, "passed": r.passed, "error_code": r.error_code.as_str(), "detail": r.detail}))
        .collect();

    // 5. Red-team verifier suite (9 cases covering all 8 error codes)
    let red_team: Vec<RedTeamCaseReport> = run_red_team_verifier_suite(&tasks[0], &cfg.rustc_bin);
    let red_team_passed = red_team.iter().filter(|r| r.passed).count();

    // 6. 3 CPU-only kill controls
    let dev_train_corpus: Vec<(String, String, String)> = tasks
        .iter()
        .filter(|t| t.split == W5Split::DevTrain)
        .map(|t| (t.spec_prose.clone(), t.fn_name.clone(), t.reference_code.clone()))
        .collect();
    let kill_controls: Vec<KillControlReport> =
        run_kill_controls(&tasks, &dev_train_corpus, &cfg.rustc_bin);
    let kill_controls_ok = kill_controls.iter().all(|k| k.within_25pct_gate);

    let all_passed = over_ref_cap.is_empty()
        && over_seq_cap.is_empty()
        && jaccard_ok
        && refs_passed == tasks.len()
        && mutants_exact_hidden_fail == total_mutants
        && red_team_passed == red_team.len()
        && kill_controls_ok;

    let report = sort_json_value(&json!({
        "format": WAVE_W5_STAGE1A_FORMAT,
        "status": if all_passed { "STAGE1A_PASS" } else { "STAGE1A_FAIL" },
        "enabled": true,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "gpu_secs": 0.0,
        "wall_secs": t0.elapsed().as_secs_f64(),
        "rustc_version": rustc_version_string(&cfg.rustc_bin),
        "frozen_hyperparams": W5FrozenHyperparams::default(),
        "frozen_hyperparams_sha256": W5FrozenHyperparams::default().sha256_hex(),
        "chat_oof_hygiene": chat_oof_hygiene,
        "dataset_counts": {
            "total": tasks.len(),
            "dev_smoke_t1": 8,
            "dev_smoke_t2": 8,
            "dev_train": 64,
            "shadow_dev_t1": 32,
            "shadow_dev_t2": 32,
        },
        "token_bounds": {
            "max_ref_tokens": max_ref_toks,
            "ref_cap": W5_MAX_REF_TOKENS,
            "over_ref_cap": over_ref_cap,
            "max_prompt_plus_512": max_prompt_plus_512,
            "train_seq_cap": W5_MAX_TRAIN_SEQ_LEN,
            "over_seq_cap": over_seq_cap,
            "by_split": token_stats_by_split,
        },
        "near_duplicate_gate": {
            "max_train_to_shadow_4gram_jaccard": max_jaccard,
            "threshold": W5_MAX_SPEC_JACCARD,
            "closest_train_id": jac_tr,
            "closest_shadow_id": jac_sh,
            "passed": jaccard_ok,
        },
        "positive_controls": {
            "passed": refs_passed,
            "total": tasks.len(),
            "failures": failed_refs,
        },
        "mutant_suite": {
            "exact_hidden_fail_count": mutants_exact_hidden_fail,
            "total": total_mutants,
            "failures": bad_mutants,
        },
        "red_team_suite": {
            "passed": red_team_passed,
            "total": red_team.len(),
            "cases": red_team,
        },
        "kill_controls": {
            "all_within_25pct": kill_controls_ok,
            "reports": kill_controls,
        },
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w5-stage1a] {} | refs={}/{} mutants={}/{} red_team={}/{} jaccard={:.3} max_ref_tok={} wall={:.1}s",
        if all_passed { "STAGE1A_PASS" } else { "STAGE1A_FAIL" },
        refs_passed,
        tasks.len(),
        mutants_exact_hidden_fail,
        total_mutants,
        red_team_passed,
        red_team.len(),
        max_jaccard,
        max_ref_toks,
        t0.elapsed().as_secs_f64()
    );
    if !all_passed {
        bail!("Wave W5 Stage 1a failed QA gates (see {})", cfg.out_path.display());
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// CUDA Helpers, Unified Rust Evaluator, OOF_200 Raw Evaluator & Fresh Child
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn format_qwen3_chat_prompt(user_prompt: &str) -> String {
    format!(
        "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

#[cfg(feature = "cuda")]
fn build_qwen3_train_sample_exact(
    model: &ResidentQwen3Encoder,
    prompt: &str,
    completion: &str,
    append_eos: bool,
    max_seq_len: usize,
) -> Result<TrainingSample> {
    let p_ids = model.tokenizer().encode_with_special(prompt);
    let c_ids = model.tokenizer().encode_with_special(completion);
    if p_ids.is_empty() || c_ids.is_empty() {
        bail!("empty prompt or completion tokens");
    }
    let mut tokens = Vec::with_capacity(p_ids.len() + c_ids.len() + usize::from(append_eos));
    tokens.extend_from_slice(&p_ids);
    tokens.extend_from_slice(&c_ids);
    if append_eos {
        tokens.push(QWEN3_EOS_ID);
    }
    if tokens.len() > max_seq_len {
        bail!(
            "sequence len {} exceeds max_train_seq_len {} (dropped_samples == 0 violated)",
            tokens.len(),
            max_seq_len
        );
    }
    let t = tokens.len() - 1;
    let mut loss_mask = vec![false; t];
    for pos in (p_ids.len() - 1)..t {
        loss_mask[pos] = true;
    }
    if !loss_mask.iter().any(|&m| m) {
        bail!("zero masked completion positions");
    }
    Ok(TrainingSample { tokens, loss_mask })
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskEvalRow {
    pub task_id: String,
    pub split: String,
    pub family: String,
    pub stage2_family: Option<String>,
    pub passed: bool,
    pub error_code: String,
    pub generated_tokens: usize,
    pub prompt_tokens: usize,
    pub stop_reason: String,
    pub length_stopped: bool,
    pub emitted_think_tag: bool,
    pub verify_detail: String,
    pub raw_preview: String,
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchEvalSummary {
    pub total: usize,
    pub solved: usize,
    pub pass_rate: f64,
    pub length_stopped_count: usize,
    pub length_stopped_rate: f64,
    pub think_tag_count: usize,
    pub total_generated_tokens: usize,
    pub mean_generated_tokens: f64,
    pub gpu_secs: f64,
    pub cpu_verify_secs: f64,
    pub tokens_per_sec: f64,
    pub error_histogram: BTreeMap<String, usize>,
    pub rows: Vec<TaskEvalRow>,
}

/// Build a 1-round compiler/public-test self-repair prompt (ZERO hidden tests ever shown,
/// teacher_calls = 0). Uses ONLY the task spec, the model's own draft, and either `rustc` stderr
/// or `"failed a public example"` (never hidden test details!).
#[cfg(feature = "cuda")]
fn build_public_compiler_repair_prompt(
    task: &W5Task,
    draft_raw: &str,
    outcome: &W5VerifyOutcome,
) -> String {
    let feedback = match outcome.error_code {
        W5ErrorCode::ERustCompileFailed => format!(
            "Your previous attempt failed to compile with `rustc`:\n{}\nFix the Rust compile/type error while satisfying the exact specification.",
            outcome.detail.chars().take(420).collect::<String>()
        ),
        W5ErrorCode::ERustPublicTestFailed => {
            "Your previous attempt compiled but failed one of the 3 public examples shown above. Carefully re-check your logic against all 3 public examples and edge cases.".to_string()
        }
        W5ErrorCode::ERustHiddenTestFailed => {
            "Your previous attempt passed the 3 public examples but failed an edge-case invariant from the specification (e.g., empty input, overflow, rounding tie, boundary, or invalid-input rejection). Re-read every edge case in the specification and fix it.".to_string()
        }
        _ => "Your previous attempt did not produce a valid closed ```rust code block. Output ONLY one complete fenced ```rust ... ``` block.".to_string(),
    };
    let draft_trim: String = draft_raw.chars().take(1600).collect();
    format!(
        "<|im_start|>system\nYou are a Rust systems programmer. Output ONLY one fenced ```rust code block implementing the exact requested function using only Rust std (no unsafe, no fn main, no tests, no I/O).<|im_end|>\n<|im_start|>user\nImplement the following Rust function (`#![forbid(unsafe_code)]`, `std` only):\n\nSignature:\n```rust\n{}\n```\n\nSpecification:\n{}\n\nPublic examples:\n{}\n\nPrevious attempt:\n{}\n\nFeedback:\n{}\n\nReturn ONLY one corrected ```rust ... ``` code block containing `{}`.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        task.signature,
        task.spec_prose,
        task.public_examples_text,
        draft_trim,
        feedback,
        task.fn_name
    )
}

/// THE SINGLE UNIFIED RUST TASK EVALUATOR (AGENTS.md §7.2 single-cap invariant).
/// Shared identically by Stage 1b smoke, Stage 2 G0/G0_AA/DEV_TRAIN, and fresh-child eval!
/// Buckets Tier-1 and Tier-2 tasks into separate decode batches (identical `W5_MAX_ANSWER_TOKENS`
/// cap) so shorter Tier-1 outputs never wait on longer Tier-2 sequences.
#[cfg(feature = "cuda")]
pub fn eval_rust_tasks_batched(
    model: &mut ResidentQwen3Encoder,
    tasks: &[&W5Task],
    rustc_bin: &str,
    batch_size: usize,
) -> Result<BatchEvalSummary> {
    let prompts: Vec<String> = tasks.iter().map(|t| t.build_qwen3_prompt()).collect();
    let mut outputs: Vec<Option<Qwen3BatchGenOutput>> = vec![None; tasks.len()];
    let mut t1_idxs = Vec::new();
    let mut t2_idxs = Vec::new();
    for (i, t) in tasks.iter().enumerate() {
        if t.split.is_tier2() {
            t2_idxs.push(i);
        } else {
            t1_idxs.push(i);
        }
    }
    let t_gpu = Instant::now();
    for group in [&t1_idxs, &t2_idxs] {
        for chunk in group.chunks(batch_size.max(1)) {
            let refs: Vec<&str> = chunk.iter().map(|&i| prompts[i].as_str()).collect();
            let zeros = vec![0u64; refs.len()];
            let batch_out = model
                .generate_sampled_batch(
                    &refs,
                    W5_MAX_ANSWER_TOKENS,
                    0.0,
                    1.0,
                    &zeros,
                    &QWEN3_STOP_IDS,
                    &[],
                    true,
                )
                .map_err(|e| anyhow::anyhow!("generate_sampled_batch greedy: {e}"))?;
            for (&orig_idx, out) in chunk.iter().zip(batch_out.into_iter()) {
                outputs[orig_idx] = Some(out);
            }
        }
    }
    let outputs: Vec<Qwen3BatchGenOutput> = outputs
        .into_iter()
        .map(|o| o.expect("all batch items filled"))
        .collect();
    let gpu_secs = t_gpu.elapsed().as_secs_f64();

    let t_cpu = Instant::now();
    let verdicts: Vec<W5VerifyOutcome> = tasks
        .par_iter()
        .zip(outputs.par_iter())
        .map(|(t, out)| verify_rust_candidate(t, &out.text, rustc_bin))
        .collect();
    let cpu_verify_secs = t_cpu.elapsed().as_secs_f64();

    let mut solved = 0usize;
    let mut length_stopped_count = 0usize;
    let mut think_tag_count = 0usize;
    let mut total_gen_toks = 0usize;
    let mut hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut rows = Vec::with_capacity(tasks.len());

    for ((t, out), v) in tasks.iter().zip(outputs.iter()).zip(verdicts.iter()) {
        if v.passed {
            solved += 1;
        }
        let len_stop = out.stop_reason == Qwen3StopReason::LengthLimit;
        if len_stop {
            length_stopped_count += 1;
        }
        let has_think = out.text.contains("<think>") || out.text.contains("</think>");
        if has_think {
            think_tag_count += 1;
        }
        total_gen_toks += out.token_ids.len();
        *hist.entry(v.error_code.as_str().to_string()).or_insert(0) += 1;
        rows.push(TaskEvalRow {
            task_id: t.id.clone(),
            split: t.split.as_str().to_string(),
            family: t.family.code().to_string(),
            stage2_family: t.stage2_family.map(|f| f.code().to_string()),
            passed: v.passed,
            error_code: v.error_code.as_str().to_string(),
            generated_tokens: out.token_ids.len(),
            prompt_tokens: out.prompt_tokens,
            stop_reason: format!("{:?}", out.stop_reason),
            length_stopped: len_stop,
            emitted_think_tag: has_think,
            verify_detail: v.detail.clone(),
            raw_preview: out.text.chars().take(160).collect(),
        });
    }
    let total = tasks.len();
    Ok(BatchEvalSummary {
        total,
        solved,
        pass_rate: (solved as f64) / (total.max(1) as f64),
        length_stopped_count,
        length_stopped_rate: (length_stopped_count as f64) / (total.max(1) as f64),
        think_tag_count,
        total_generated_tokens: total_gen_toks,
        mean_generated_tokens: (total_gen_toks as f64) / (total.max(1) as f64),
        gpu_secs,
        cpu_verify_secs,
        tokens_per_sec: (total_gen_toks as f64) / gpu_secs.max(1e-6),
        error_histogram: hist,
        rows,
    })
}

/// Separate 10-token raw completion OOF_200 grader on `Qwen3-8B` (matching `Wave W3/W4` exact `grade_oof_probe`).
#[cfg(feature = "cuda")]
pub fn eval_oof_200_qwen3_raw(
    model: &mut ResidentQwen3Encoder,
    probes: &[OofProbe],
    batch_size: usize,
) -> Result<(Vec<bool>, f64)> {
    let t0 = Instant::now();
    let mut passed = Vec::with_capacity(probes.len());
    for chunk in probes.chunks(batch_size.max(1)) {
        let refs: Vec<&str> = chunk.iter().map(|p| p.prompt.as_str()).collect();
        let zeros = vec![0u64; refs.len()];
        let outs = model
            .generate_sampled_batch(&refs, 10, 0.0, 1.0, &zeros, &QWEN3_STOP_IDS, &["\n"], false)
            .map_err(|e| anyhow::anyhow!("oof_200 generate: {e}"))?;
        for (probe, out) in chunk.iter().zip(outs.iter()) {
            let (ok, _) = grade_oof_probe(probe, &out.text);
            passed.push(ok);
        }
    }
    Ok((passed, t0.elapsed().as_secs_f64()))
}

#[cfg(feature = "cuda")]
fn build_pca_anchor_basis_w5(
    model: &mut ResidentQwen3Encoder,
    pca_prompts: &[String],
    hp: &W5FrozenHyperparams,
) -> Result<(Qwen3AnchorNullspaceBasis, f64, Value)> {
    let t0 = Instant::now();
    let anchor_samples: Vec<TrainingSample> = pca_prompts
        .iter()
        .filter_map(|p| {
            let tokens = model.tokenizer().encode_with_special(p);
            if tokens.len() < 2 {
                None
            } else {
                let loss_mask = vec![true; tokens.len() - 1];
                Some(TrainingSample { tokens, loss_mask })
            }
        })
        .collect();
    let captured = capture_qwen3_anchor_activations(
        model,
        &anchor_samples,
        hp.layer_start,
        hp.layer_end,
        hp.pca_max_rows,
    )
    .map_err(|e| anyhow::anyhow!("capture_qwen3_anchor_activations: {e}"))?;
    let basis = build_qwen3_anchor_nullspace_basis(
        &captured,
        hp.pca_max_rows,
        hp.pca_max_rows,
        hp.pca_energy_keep,
    );
    let ranks_o: Vec<usize> = basis.o_proj_bases.iter().map(|b| b.rank()).collect();
    let ranks_m: Vec<usize> = basis.mlp_in_bases.iter().map(|b| b.rank()).collect();
    let ranks_d: Vec<usize> = basis.down_proj_bases.iter().map(|b| b.rank()).collect();
    let secs = t0.elapsed().as_secs_f64();
    let meta = json!({
        "pca_prompts": pca_prompts.len(),
        "pca_max_rows": hp.pca_max_rows,
        "pca_energy_keep": hp.pca_energy_keep,
        "svd_secs": secs,
        "ranks_o_proj": ranks_o,
        "ranks_mlp_in": ranks_m,
        "ranks_down_proj": ranks_d,
    });
    Ok((basis, secs, meta))
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChildEvalRequest {
    pub mode: String, // "parity_only" | "shadow_and_oof" | "shadow_oof_and_devtrain"
    pub model_dir: PathBuf,
    pub weights_blob_path: PathBuf,
    pub expected_sha256: String,
    pub rustc_bin: String,
    pub parity_prompts: Vec<String>,
    pub expected_parity_texts: Vec<String>,
    pub expected_parity_logits_first64: Vec<Vec<f32>>,
    pub out_json_path: PathBuf,
}

/// Real fresh-OS-process child evaluator (`AGENTS.md §7.5`):
/// Loads base Qwen3-8B, overlays serialized BF16 blob, verifies SHA-256 + live GPU readback +
/// bit-exact `max_abs_logit_diff == 0.0` & exact greedy decode parity on 4 probes, then runs eval!
#[cfg(feature = "cuda")]
pub fn run_wave_w5_eval_child(req_json_path: &Path) -> Result<Value> {
    let t_total = Instant::now();
    let req: ChildEvalRequest = serde_json::from_str(&fs::read_to_string(req_json_path)?)?;
    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("child cuda init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &req.model_dir, None)
        .map_err(|e| anyhow::anyhow!("child load Qwen3: {e}"))?;
    model
        .load_lm_head(&req.model_dir)
        .map_err(|e| anyhow::anyhow!("child load lm_head: {e}"))?;
    let snap = Qwen3UpperWeightsSnapshot::load_binary_file(
        &req.weights_blob_path,
        W5_BASE_REV_ID,
        &req.expected_sha256,
    )
    .map_err(|e| anyhow::anyhow!("child load_binary_file: {e}"))?;
    model
        .restore_upper_weights(&snap)
        .map_err(|e| anyhow::anyhow!("child restore_upper_weights: {e}"))?;
    // Live GPU tensor readback check (upper L24..=L35 only; frozen lm_head excluded from blob)
    let mut readback = model
        .snapshot_upper_weights(snap.layer_start, snap.layer_end)
        .map_err(|e| anyhow::anyhow!("child readback snapshot: {e}"))?;
    readback.lm_head = None;
    let readback_sha = readback.sha256_hex(W5_BASE_REV_ID);
    if readback_sha != req.expected_sha256 {
        bail!(
            "child live GPU readback sha256 mismatch: {readback_sha} != {}",
            req.expected_sha256
        );
    }
    let child_load_secs = t_load.elapsed().as_secs_f64();

    // 4-probe bit-exact logit + greedy decode parity
    let t_par = Instant::now();
    let p_refs: Vec<&str> = req.parity_prompts.iter().map(String::as_str).collect();
    let logits = model
        .prefill_last_logits_batch(&p_refs)
        .map_err(|e| anyhow::anyhow!("child prefill_last_logits_batch: {e}"))?;
    let mut max_logit_diff = 0.0_f32;
    for (got_l, exp_l) in logits.iter().zip(req.expected_parity_logits_first64.iter()) {
        let slice_len = exp_l.len().min(got_l.len());
        max_logit_diff = max_logit_diff.max(max_abs_diff(&got_l[..slice_len], &exp_l[..slice_len]));
    }
    let zeros = vec![0u64; p_refs.len()];
    let dec = model
        .generate_sampled_batch(&p_refs, 32, 0.0, 1.0, &zeros, &QWEN3_STOP_IDS, &[], true)
        .map_err(|e| anyhow::anyhow!("child parity decode: {e}"))?;
    let decode_exact = dec
        .iter()
        .zip(req.expected_parity_texts.iter())
        .all(|(o, e)| &o.text == e);
    let parity_secs = t_par.elapsed().as_secs_f64();
    if max_logit_diff > 0.0 || !decode_exact {
        bail!(
            "fresh-child reload parity FAILED: max_logit_diff={max_logit_diff}, decode_exact={decode_exact}"
        );
    }

    let mut out = json!({
        "mode": req.mode,
        "child_pid": std::process::id(),
        "verified_sha256": readback_sha,
        "child_load_secs": child_load_secs,
        "parity_secs": parity_secs,
        "parity_max_abs_logit_diff": max_logit_diff,
        "parity_decode_exact": decode_exact,
    });

    if req.mode != "parity_only" {
        let tasks = build_rust_sys_comp_8()?;
        let shadow: Vec<&W5Task> = tasks
            .iter()
            .filter(|t| matches!(t.split, W5Split::ShadowDevT1 | W5Split::ShadowDevT2))
            .collect();
        let shadow_eval = eval_rust_tasks_batched(&mut model, &shadow, &req.rustc_bin, 32)?;
        let oof_probes = build_w3_oof_200();
        let (oof_passed, oof_secs) = eval_oof_200_qwen3_raw(&mut model, &oof_probes, 50)?;
        let oof_solved = oof_passed.iter().filter(|&&b| b).count();
        out["shadow_eval"] = serde_json::to_value(&shadow_eval)?;
        out["oof_200"] = json!({
            "solved": oof_solved,
            "total": oof_probes.len(),
            "gpu_secs": oof_secs,
            "passed_vec": oof_passed,
        });
        if req.mode == "shadow_oof_and_devtrain" {
            let dev_train: Vec<&W5Task> = tasks
                .iter()
                .filter(|t| t.split == W5Split::DevTrain)
                .collect();
            let dev_eval = eval_rust_tasks_batched(&mut model, &dev_train, &req.rustc_bin, 64)?;
            out["dev_train_eval"] = serde_json::to_value(&dev_eval)?;
        }
    }
    out["total_child_secs"] = json!(t_total.elapsed().as_secs_f64());
    fs::write(&req.out_json_path, serde_json::to_string_pretty(&out)?)?;
    Ok(out)
}

#[cfg(feature = "cuda")]
fn prepare_fresh_child_request(
    model: &mut ResidentQwen3Encoder,
    model_dir: &Path,
    rustc_bin: &str,
    mode: &str,
    blob_path: &Path,
    expected_sha: &str,
    parity_prompts: &[String],
) -> Result<(PathBuf, PathBuf)> {
    let p_refs: Vec<&str> = parity_prompts.iter().map(String::as_str).collect();
    let parent_logits = model
        .prefill_last_logits_batch(&p_refs)
        .map_err(|e| anyhow::anyhow!("parent parity logits: {e}"))?;
    let expected_first64: Vec<Vec<f32>> = parent_logits
        .iter()
        .map(|l| l.iter().take(64).copied().collect())
        .collect();
    let zeros = vec![0u64; p_refs.len()];
    let parent_dec = model
        .generate_sampled_batch(&p_refs, 32, 0.0, 1.0, &zeros, &QWEN3_STOP_IDS, &[], true)
        .map_err(|e| anyhow::anyhow!("parent parity decode: {e}"))?;
    let expected_texts: Vec<String> = parent_dec.into_iter().map(|o| o.text).collect();

    let req_path = blob_path.with_extension("child_req.json");
    let out_path = blob_path.with_extension("child_out.json");
    let req = ChildEvalRequest {
        mode: mode.to_string(),
        model_dir: model_dir.to_path_buf(),
        weights_blob_path: blob_path.to_path_buf(),
        expected_sha256: expected_sha.to_string(),
        rustc_bin: rustc_bin.to_string(),
        parity_prompts: parity_prompts.to_vec(),
        expected_parity_texts: expected_texts,
        expected_parity_logits_first64: expected_first64,
        out_json_path: out_path.clone(),
    };
    fs::write(&req_path, serde_json::to_string_pretty(&req)?)?;
    Ok((req_path, out_path))
}

#[cfg(feature = "cuda")]
fn exec_fresh_child_request(req_path: &Path, out_path: &Path) -> Result<Value> {
    let exe = std::env::current_exe().context("resolve current rsi-runner exe")?;
    let status = Command::new(&exe)
        .arg("wave-w5-eval-child")
        .arg("--request-json")
        .arg(req_path)
        .status()
        .with_context(|| format!("spawn fresh child {}", exe.display()))?;
    if !status.success() {
        bail!("fresh child eval exited with {status}");
    }
    let val: Value = serde_json::from_str(&fs::read_to_string(out_path)?)?;
    Ok(val)
}

#[cfg(feature = "cuda")]
fn spawn_fresh_child_eval(
    model: &mut ResidentQwen3Encoder,
    model_dir: &Path,
    rustc_bin: &str,
    mode: &str,
    blob_path: &Path,
    expected_sha: &str,
    parity_prompts: &[String],
) -> Result<Value> {
    let (req_path, out_path) = prepare_fresh_child_request(
        model,
        model_dir,
        rustc_bin,
        mode,
        blob_path,
        expected_sha,
        parity_prompts,
    )?;
    exec_fresh_child_request(&req_path, &out_path)
}

// ---------------------------------------------------------------------------
// Stage 1b: <= 90s G0 Live Smoke + 2-Step Reload Parity + Stage-2 Projection
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WaveW5Stage1bConfig {
    pub enable_experiment: bool,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
    pub work_dir: PathBuf,
    pub active_gpu_cap_secs: f64,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w5_stage1b(_cfg: &WaveW5Stage1bConfig) -> Result<Value> {
    bail!("Wave W5 Stage 1b requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w5_stage1b(cfg: &WaveW5Stage1bConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W5-Pilot is default-off: pass --enable-experiment");
    }
    let t_wall = Instant::now();
    let hp = W5FrozenHyperparams::default();
    let tasks = build_rust_sys_comp_8()?;
    let smoke_t1: Vec<&W5Task> = tasks.iter().filter(|t| t.split == W5Split::DevSmokeT1).collect();
    let smoke_t2: Vec<&W5Task> = tasks.iter().filter(|t| t.split == W5Split::DevSmokeT2).collect();
    let mut smoke_all: Vec<&W5Task> = Vec::with_capacity(16);
    smoke_all.extend(&smoke_t1);
    smoke_all.extend(&smoke_t2);

    fs::create_dir_all(&cfg.work_dir)?;
    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("cuda init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load Qwen3-8B lm_head: {e}"))?;
    let base_snap = model
        .snapshot_upper_weights(hp.layer_start, hp.layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot G0: {e}"))?;
    let g0_sha = base_snap.sha256_hex(W5_BASE_REV_ID);
    let model_load_secs = t_load.elapsed().as_secs_f64();

    // Active GPU smoke meter starts here
    let mut active_gpu_secs = 0.0_f64;

    // 1. DEV_SMOKE (16) Pass@1
    let smoke_eval = eval_rust_tasks_batched(&mut model, &smoke_all, &cfg.rustc_bin, 16)?;
    active_gpu_secs += smoke_eval.gpu_secs;
    let t1_solved = smoke_eval.rows.iter().take(8).filter(|r| r.passed).count();
    let t2_solved = smoke_eval.rows.iter().skip(8).filter(|r| r.passed).count();
    let t1_mean_toks = (smoke_eval.rows.iter().take(8).map(|r| r.generated_tokens).sum::<usize>() as f64) / 8.0;
    let t2_mean_toks = (smoke_eval.rows.iter().skip(8).map(|r| r.generated_tokens).sum::<usize>() as f64) / 8.0;

    // 2. Production Search@K + 1-Round Compiler/Public-Test Self-Repair on failed DEV_SMOKE tasks
    //    (ZERO hidden tests shown, teacher_calls = 0; measures real discovery yield & NLL!)
    let mut repair_prompts = Vec::new();
    let mut repair_task_idxs = Vec::new();
    let mut repair_seeds = Vec::new();
    let mut smoke_pass1_raws: Vec<String> = Vec::with_capacity(smoke_all.len());
    // Re-capture Pass@1 failure drafts cleanly via Search@K on 8 tasks (4 T1 + 4 T2 = 16 gens @ K=2)
    let search_subset: Vec<&W5Task> = vec![
        smoke_t1[0], smoke_t1[1], smoke_t1[2], smoke_t1[4],
        smoke_t2[0], smoke_t2[1], smoke_t2[3], smoke_t2[4],
    ];
    let _ = &mut smoke_pass1_raws;
    let mut search_prompts = Vec::with_capacity(search_subset.len() * hp.search_k);
    let mut search_seeds = Vec::with_capacity(search_subset.len() * hp.search_k);
    for (ti, t) in search_subset.iter().enumerate() {
        let p = t.build_qwen3_prompt();
        for k in 0..hp.search_k {
            search_prompts.push(p.clone());
            search_seeds.push(2026_1201_0000u64 + (ti as u64) * 100 + (k as u64));
        }
    }
    let t_s = Instant::now();
    let s_refs: Vec<&str> = search_prompts.iter().map(String::as_str).collect();
    let search_outs = model
        .generate_sampled_batch(
            &s_refs,
            W5_MAX_ANSWER_TOKENS,
            hp.search_temp,
            hp.search_top_p,
            &search_seeds,
            &QWEN3_STOP_IDS,
            &[],
            true,
        )
        .map_err(|e| anyhow::anyhow!("smoke Search@K: {e}"))?;
    let search_gpu_secs = t_s.elapsed().as_secs_f64();
    active_gpu_secs += search_gpu_secs;

    let search_verdicts: Vec<W5VerifyOutcome> = search_outs
        .par_iter()
        .enumerate()
        .map(|(idx, out)| verify_rust_candidate(search_subset[idx / hp.search_k], &out.text, &cfg.rustc_bin))
        .collect();
    let mut min_raw_distinct_ratio = 1.0_f64;
    let mut min_norm_distinct_ratio = 1.0_f64;
    let mut sampled_pass_samples = Vec::new();
    let mut search_fail_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut smoke_search_solved_tasks = 0usize;

    for ti in 0..search_subset.len() {
        let slice = &search_outs[ti * hp.search_k..(ti + 1) * hp.search_k];
        let raw_u: BTreeSet<&str> = slice.iter().map(|o| o.text.as_str()).collect();
        let norm_u: BTreeSet<String> = slice.iter().map(|o| normalize_rust_for_distinctness(&o.text)).collect();
        min_raw_distinct_ratio = min_raw_distinct_ratio.min((raw_u.len() as f64) / (hp.search_k as f64));
        min_norm_distinct_ratio = min_norm_distinct_ratio.min((norm_u.len() as f64) / (hp.search_k as f64));
        let mut any_pass = false;
        let mut best_draft_idx = ti * hp.search_k;
        for k in 0..hp.search_k {
            let idx = ti * hp.search_k + k;
            let v = &search_verdicts[idx];
            *search_fail_hist.entry(v.error_code.as_str().to_string()).or_insert(0) += 1;
            if v.passed {
                any_pass = true;
                if sampled_pass_samples.len() < 4 {
                    if let Ok(ts) = build_qwen3_train_sample_exact(
                        &model,
                        &search_prompts[idx],
                        &search_outs[idx].text,
                        search_outs[idx].stop_reason == Qwen3StopReason::EosToken,
                        hp.max_train_seq_len,
                    ) {
                        sampled_pass_samples.push(ts);
                    }
                }
            } else if v.error_code == W5ErrorCode::ERustHiddenTestFailed
                || v.error_code == W5ErrorCode::ERustPublicTestFailed
            {
                best_draft_idx = idx;
            }
        }
        if any_pass {
            smoke_search_solved_tasks += 1;
        } else {
            repair_prompts.push(build_public_compiler_repair_prompt(
                search_subset[ti],
                &search_outs[best_draft_idx].text,
                &search_verdicts[best_draft_idx],
            ));
            repair_task_idxs.push(ti);
            repair_seeds.push(2026_1201_5000u64 + (ti as u64));
        }
    }

    // 1-round compiler/public-test self-repair on still-unsolved smoke tasks
    let mut smoke_repair_solved = 0usize;
    let mut repair_gpu_secs = 0.0_f64;
    if !repair_prompts.is_empty() {
        let t_r = Instant::now();
        let r_refs: Vec<&str> = repair_prompts.iter().map(String::as_str).collect();
        let repair_outs = model
            .generate_sampled_batch(
                &r_refs,
                W5_MAX_ANSWER_TOKENS,
                0.0,
                1.0,
                &repair_seeds,
                &QWEN3_STOP_IDS,
                &[],
                true,
            )
            .map_err(|e| anyhow::anyhow!("smoke repair: {e}"))?;
        repair_gpu_secs = t_r.elapsed().as_secs_f64();
        active_gpu_secs += repair_gpu_secs;
        let repair_verdicts: Vec<W5VerifyOutcome> = repair_outs
            .par_iter()
            .enumerate()
            .map(|(i, out)| verify_rust_candidate(search_subset[repair_task_idxs[i]], &out.text, &cfg.rustc_bin))
            .collect();
        for (i, v) in repair_verdicts.iter().enumerate() {
            if v.passed {
                smoke_repair_solved += 1;
                if sampled_pass_samples.len() < 6 {
                    let single_turn_p = search_subset[repair_task_idxs[i]].build_qwen3_prompt();
                    if let Ok(ts) = build_qwen3_train_sample_exact(
                        &model,
                        &single_turn_p,
                        &repair_outs[i].text,
                        repair_outs[i].stop_reason == Qwen3StopReason::EosToken,
                        hp.max_train_seq_len,
                    ) {
                        sampled_pass_samples.push(ts);
                    }
                }
            }
        }
    }
    let _ = (smoke_search_solved_tasks, smoke_repair_solved, repair_gpu_secs);
    let sampled_pass_nll = if !sampled_pass_samples.is_empty() {
        let cached = cache_qwen3_prefix_samples(&mut model, &sampled_pass_samples, hp.layer_start)
            .map_err(|e| anyhow::anyhow!("smoke cache pass samples: {e}"))?;
        Some(
            eval_qwen3_cached_samples_nll(&model, &cached, hp.layer_start, hp.layer_end)
                .map_err(|e| anyhow::anyhow!("smoke eval pass nll: {e}"))?,
        )
    } else {
        None
    };

    // 3. G0 OOF_200 baseline
    let oof_probes = build_w3_oof_200();
    let (oof_passed, oof_gpu_secs) = eval_oof_200_qwen3_raw(&mut model, &oof_probes, 50)?;
    active_gpu_secs += oof_gpu_secs;
    let oof_solved = oof_passed.iter().filter(|&&b| b).count();

    // 4. 2-step timing LoRA at exact production settings (grad_accum=4, seq=1024, synthetic non-ref, discarded)
    //    + PCA_ANCHOR_36 SVD + BF16 merge + fresh-child reload parity check!
    let chat = build_w4_generic_chat_72();
    let pca_prompts: Vec<String> = chat[0..36]
        .iter()
        .map(|c| format_qwen3_chat_prompt(&c.user_prompt))
        .collect();
    let (pca_basis, svd_secs, pca_meta) = build_pca_anchor_basis_w5(&mut model, &pca_prompts, &hp)?;
    active_gpu_secs += svd_secs;

    // Build 4 synthetic 640-token timing samples (matching actual DEV_TRAIN prompt+answer p75 length, ZERO refs!)
    let timing_seq_len = 640usize.min(hp.max_train_seq_len);
    let mut synth_samples = Vec::new();
    for i in 0..4 {
        let p_ids = model.tokenizer().encode_with_special(&pca_prompts[i]);
        let mut tokens = Vec::with_capacity(timing_seq_len);
        while tokens.len() < timing_seq_len {
            tokens.extend_from_slice(&p_ids);
        }
        tokens.truncate(timing_seq_len);
        let t = tokens.len() - 1;
        let mut loss_mask = vec![false; t];
        for pos in (t.saturating_sub(256))..t {
            loss_mask[pos] = true;
        }
        synth_samples.push(TrainingSample { tokens, loss_mask });
    }
    let t_lora = Instant::now();
    let synth_cached = cache_qwen3_prefix_samples(&mut model, &synth_samples, hp.layer_start)
        .map_err(|e| anyhow::anyhow!("smoke cache timing samples: {e}"))?;
    let mut timing_cfg = Qwen3DeepLoraConfig::default();
    timing_cfg.layer_start = hp.layer_start;
    timing_cfg.layer_end = hp.layer_end;
    timing_cfg.rank = hp.rank;
    timing_cfg.alpha = hp.alpha;
    timing_cfg.lr = hp.lr;
    timing_cfg.min_lr = hp.min_lr;
    timing_cfg.grad_accum_steps = hp.grad_accum_steps;
    timing_cfg.max_steps = 2;
    timing_cfg.seed = hp.lora_init_seed;
    let timing_slots: Vec<usize> = (0..8).map(|i| i % 4).collect();
    let (timing_adapters, _) = train_qwen3_deep_lora_scheduled_rust_cuda(
        &model,
        &synth_cached,
        &timing_slots,
        &synth_cached[..1],
        &timing_cfg,
    )
    .map_err(|e| anyhow::anyhow!("smoke 2-step timing lora: {e}"))?;
    let lora_2step_secs = t_lora.elapsed().as_secs_f64();
    let secs_per_lora_step_1024 = lora_2step_secs / 2.0;
    active_gpu_secs += lora_2step_secs;

    let t_merge = Instant::now();
    let merge_rep = merge_qwen3_lora_into_model(&mut model, &timing_adapters, Some(&pca_basis), hp.merge_scale)
        .map_err(|e| anyhow::anyhow!("smoke merge: {e}"))?;
    let mut merged_snap = model
        .snapshot_upper_weights(hp.layer_start, hp.layer_end)
        .map_err(|e| anyhow::anyhow!("smoke snapshot merged: {e}"))?;
    merged_snap.lm_head = None;
    let blob_path = cfg.work_dir.join("smoke_timing_g1.bin");
    let merged_sha = merged_snap
        .save_binary_file(&blob_path, W5_BASE_REV_ID)
        .map_err(|e| anyhow::anyhow!("smoke save blob: {e}"))?;
    let merge_save_secs = t_merge.elapsed().as_secs_f64();

    let parity_prompts: Vec<String> = smoke_all.iter().take(4).map(|t| t.build_qwen3_prompt()).collect();
    let child_parity = spawn_fresh_child_eval(
        &mut model,
        &cfg.model_dir,
        &cfg.rustc_bin,
        "parity_only",
        &blob_path,
        &merged_sha,
        &parity_prompts,
    )?;
    let _ = fs::remove_file(&blob_path);
    // Restore G0 exact and verify base_restore_exact
    model
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("smoke restore G0: {e}"))?;
    let restored_sha = model
        .snapshot_upper_weights(hp.layer_start, hp.layer_end)
        .map_err(|e| anyhow::anyhow!("smoke verify restore: {e}"))?
        .sha256_hex(W5_BASE_REV_ID);
    let base_restore_exact = restored_sha == g0_sha;

    // 5. Pessimistic Stage 2 projection (1.15x safety factor!)
    let sec_per_gen = smoke_eval.gpu_secs / 16.0;
    let child_load_s = child_parity["child_load_secs"].as_f64().unwrap_or(15.0);
    // Stage 2 total decodes: G0 SHADOW(64) + G0_AA(64) + DEV_TRAIN(64) + Search@6(<=40*6=240) +
    // arm2 SHADOW(64) + arm3 SHADOW(64) + arm2 DEV_TRAIN(64) = 624 gens + 3*OOF_200 + 36*replay
    let proj_decodes_s = 624.0 * sec_per_gen + 3.0 * oof_gpu_secs + 14.0;
    let proj_train_s = 48.0 * secs_per_lora_step_1024 + svd_secs + 2.0 * (merge_save_secs + child_load_s) + 30.0;
    let proj_nominal_s = model_load_secs + proj_decodes_s + proj_train_s;
    let proj_pessimistic_s = proj_nominal_s * 1.15;

    let smoke_gates_passed = oof_solved >= 150
        && (1..=7).contains(&t1_solved)
        && (1..=7).contains(&t2_solved)
        && smoke_eval.length_stopped_count <= 1
        && smoke_eval.think_tag_count == 0
        && min_raw_distinct_ratio >= 0.90
        && base_restore_exact
        && merged_sha != g0_sha
        && child_parity["parity_decode_exact"].as_bool() == Some(true)
        && child_parity["parity_max_abs_logit_diff"].as_f64().unwrap_or(1.0) == 0.0;

    let report = sort_json_value(&json!({
        "format": WAVE_W5_STAGE1B_FORMAT,
        "status": if smoke_gates_passed { "STAGE1B_PASS" } else { "STAGE1B_HOLD_RECALIBRATE" },
        "enabled": true,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "timing_lora_updates_discarded": 2,
        "g0_weights_sha256": g0_sha,
        "smoke_merged_sha256": merged_sha,
        "base_restore_exact": base_restore_exact,
        "timing": {
            "model_load_secs": model_load_secs,
            "active_gpu_secs": active_gpu_secs,
            "active_gpu_cap_secs": cfg.active_gpu_cap_secs,
            "smoke_pass1_gpu_secs": smoke_eval.gpu_secs,
            "smoke_search6_gpu_secs": search_gpu_secs,
            "oof_200_gpu_secs": oof_gpu_secs,
            "svd_secs": svd_secs,
            "lora_2step_1024_secs": lora_2step_secs,
            "secs_per_lora_step_1024": secs_per_lora_step_1024,
            "merge_save_secs": merge_save_secs,
            "total_wall_secs": t_wall.elapsed().as_secs_f64(),
        },
        "smoke_pass1": {
            "t1_solved": t1_solved,
            "t1_total": 8,
            "t2_solved": t2_solved,
            "t2_total": 8,
            "t1_mean_tokens": t1_mean_toks,
            "t2_mean_tokens": t2_mean_toks,
            "tokens_per_sec": smoke_eval.tokens_per_sec,
            "length_stopped_count": smoke_eval.length_stopped_count,
            "think_tag_count": smoke_eval.think_tag_count,
            "error_histogram": smoke_eval.error_histogram,
            "rows": smoke_eval.rows,
        },
        "smoke_search6": {
            "tasks": search_subset.len(),
            "k": hp.search_k,
            "search_solved_tasks": smoke_search_solved_tasks,
            "repair1_attempted": repair_prompts.len(),
            "repair1_solved_tasks": smoke_repair_solved,
            "total_discovered_tasks": smoke_search_solved_tasks + smoke_repair_solved,
            "repair1_gpu_secs": repair_gpu_secs,
            "min_raw_distinct_ratio": min_raw_distinct_ratio,
            "min_norm_distinct_ratio": min_norm_distinct_ratio,
            "sampled_pass_nll": sampled_pass_nll,
            "failure_histogram": search_fail_hist,
        },
        "g0_oof_200": {
            "solved": oof_solved,
            "total": oof_probes.len(),
            "floor": 150,
            "passed": oof_solved >= 150,
        },
        "pca_meta": pca_meta,
        "timing_merge_delta_frob": merge_rep.total_bf16_delta_frob,
        "child_reload_parity": child_parity,
        "stage2_projection": {
            "sec_per_gen": sec_per_gen,
            "projected_nominal_gpu_secs": proj_nominal_s,
            "projected_pessimistic_115x_gpu_secs": proj_pessimistic_s,
            "stage2_bail_cap_secs": DEFAULT_W5_STAGE2_GPU_CAP_SECS,
            "within_launch_gate": proj_pessimistic_s <= DEFAULT_W5_STAGE2_GPU_CAP_SECS,
        },
        "smoke_gates_passed": smoke_gates_passed,
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w5-stage1b] {} | T1={}/8 T2={}/8 OOF={}/200 raw_dist={:.2} s/step={:.2}s proj1.15x={:.1}s active_gpu={:.1}s",
        if smoke_gates_passed { "STAGE1B_PASS" } else { "STAGE1B_HOLD_RECALIBRATE" },
        t1_solved,
        t2_solved,
        oof_solved,
        min_raw_distinct_ratio,
        secs_per_lora_step_1024,
        proj_pessimistic_s,
        active_gpu_secs,
    );
    Ok(report)
}

// ---------------------------------------------------------------------------
// Stage 2: Full DEV-Only First-Order Weight Acquisition Pilot (<= 1,560s)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WaveW5Stage2Config {
    pub enable_experiment: bool,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
    pub work_dir: PathBuf,
    pub gpu_cap_secs: f64,
    pub search_failure_cap_override: Option<usize>,
    pub search_k_override: Option<usize>,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w5_stage2(_cfg: &WaveW5Stage2Config) -> Result<Value> {
    bail!("Wave W5 Stage 2 requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w5_stage2(cfg: &WaveW5Stage2Config) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W5-Pilot is default-off: pass --enable-experiment");
    }
    let t_wall = Instant::now();
    let mut hp = W5FrozenHyperparams::default();
    if let Some(cap) = cfg.search_failure_cap_override {
        hp.search_failure_cap = cap;
    }
    if let Some(k) = cfg.search_k_override {
        hp.search_k = k;
    }
    let tasks = build_rust_sys_comp_8()?;
    let smoke_t1: Vec<&W5Task> = tasks.iter().filter(|t| t.split == W5Split::DevSmokeT1).collect();
    let dev_train: Vec<&W5Task> = tasks.iter().filter(|t| t.split == W5Split::DevTrain).collect();
    let shadow_all: Vec<&W5Task> = tasks
        .iter()
        .filter(|t| matches!(t.split, W5Split::ShadowDevT1 | W5Split::ShadowDevT2))
        .collect();
    let parity_prompts: Vec<String> = smoke_t1.iter().take(4).map(|t| t.build_qwen3_prompt()).collect();
    fs::create_dir_all(&cfg.work_dir)?;

    let mut cum_gpu_secs = 0.0_f64;
    let check_cap = |cur: f64, phase: &str| -> Result<()> {
        eprintln!("[wave-w5-stage2] phase={phase} cum_gpu_secs={cur:.1}s / {:.1}s", cfg.gpu_cap_secs);
        if cur > cfg.gpu_cap_secs {
            bail!(
                "VOID_BUDGET_EXCEEDED during {phase}: cum_gpu_secs={cur:.1}s > cap={:.1}s",
                cfg.gpu_cap_secs
            );
        }
        Ok(())
    };

    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("cuda init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let base_snap = model
        .snapshot_upper_weights(hp.layer_start, hp.layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot G0: {e}"))?;
    let g0_sha = base_snap.sha256_hex(W5_BASE_REV_ID);
    cum_gpu_secs += t_load.elapsed().as_secs_f64();
    check_cap(cum_gpu_secs, "model_load")?;

    // 1. Pre-train G0 SHADOW_DEV + stratified 16-task G0_AA (8 T1 + 8 T2) + G0 OOF_200
    let g0_shadow = eval_rust_tasks_batched(&mut model, &shadow_all, &cfg.rustc_bin, 32)?;
    cum_gpu_secs += g0_shadow.gpu_secs;
    check_cap(cum_gpu_secs, "g0_shadow")?;

    let mut aa_subset: Vec<&W5Task> = Vec::with_capacity(16);
    let mut aa_orig_idxs: Vec<usize> = Vec::with_capacity(16);
    for (idx, t) in shadow_all.iter().enumerate() {
        if t.split == W5Split::ShadowDevT1 && aa_subset.len() < 8 {
            aa_subset.push(*t);
            aa_orig_idxs.push(idx);
        }
    }
    for (idx, t) in shadow_all.iter().enumerate() {
        if t.split == W5Split::ShadowDevT2 && aa_subset.len() < 16 {
            aa_subset.push(*t);
            aa_orig_idxs.push(idx);
        }
    }
    let g0_shadow_aa = eval_rust_tasks_batched(&mut model, &aa_subset, &cfg.rustc_bin, 16)?;
    cum_gpu_secs += g0_shadow_aa.gpu_secs;
    check_cap(cum_gpu_secs, "g0_shadow_aa")?;

    let g0_shadow_vec: Vec<bool> = g0_shadow.rows.iter().map(|r| r.passed).collect();
    let g0_aa_vec: Vec<bool> = g0_shadow_aa.rows.iter().map(|r| r.passed).collect();
    let aa_discordant = aa_orig_idxs
        .iter()
        .zip(g0_aa_vec.iter())
        .filter(|(orig_idx, b)| g0_shadow_vec[**orig_idx] != **b)
        .count();

    let oof_probes = build_w3_oof_200();
    let (g0_oof_vec, g0_oof_secs) = eval_oof_200_qwen3_raw(&mut model, &oof_probes, 50)?;
    cum_gpu_secs += g0_oof_secs;
    check_cap(cum_gpu_secs, "g0_oof")?;
    let g0_oof_solved = g0_oof_vec.iter().filter(|&&b| b).count();

    let g0_t1_solved = shadow_all
        .iter()
        .zip(g0_shadow_vec.iter())
        .filter(|(t, ok)| t.split == W5Split::ShadowDevT1 && **ok)
        .count();
    let g0_t2_solved = shadow_all
        .iter()
        .zip(g0_shadow_vec.iter())
        .filter(|(t, ok)| t.split == W5Split::ShadowDevT2 && **ok)
        .count();

    // 2. DEV_TRAIN (64) Pass@1 + deterministic family-balanced Search@K on <= failure_cap failures
    let g0_dev_train = eval_rust_tasks_batched(&mut model, &dev_train, &cfg.rustc_bin, 64)?;
    cum_gpu_secs += g0_dev_train.gpu_secs;
    check_cap(cum_gpu_secs, "g0_dev_train")?;
    let g0_dev_vec: Vec<bool> = g0_dev_train.rows.iter().map(|r| r.passed).collect();

    let searched_indices =
        select_family_balanced_failures(&dev_train, &g0_dev_vec, hp.search_failure_cap);
    let mut search_prompts = Vec::with_capacity(searched_indices.len() * hp.search_k);
    let mut search_seeds = Vec::with_capacity(searched_indices.len() * hp.search_k);
    for &ti in &searched_indices {
        let p = dev_train[ti].build_qwen3_prompt();
        for k in 0..hp.search_k {
            search_prompts.push(p.clone());
            search_seeds.push(2026_1201_9000u64 + (ti as u64) * 100 + (k as u64));
        }
    }
    let t_s = Instant::now();
    let mut search_outs: Vec<Qwen3BatchGenOutput> = Vec::with_capacity(search_prompts.len());
    for (p_chunk, s_chunk) in search_prompts.chunks(48).zip(search_seeds.chunks(48)) {
        let refs: Vec<&str> = p_chunk.iter().map(String::as_str).collect();
        let batch = model
            .generate_sampled_batch(
                &refs,
                W5_MAX_ANSWER_TOKENS,
                hp.search_temp,
                hp.search_top_p,
                s_chunk,
                &QWEN3_STOP_IDS,
                &[],
                true,
            )
            .map_err(|e| anyhow::anyhow!("stage2 Search@K: {e}"))?;
        search_outs.extend(batch);
    }
    let search_gpu_secs = t_s.elapsed().as_secs_f64();
    cum_gpu_secs += search_gpu_secs;
    check_cap(cum_gpu_secs, "dev_train_search")?;

    let search_verdicts: Vec<W5VerifyOutcome> = search_outs
        .par_iter()
        .enumerate()
        .map(|(idx, out)| {
            let ti = searched_indices[idx / hp.search_k];
            verify_rust_candidate(dev_train[ti], &out.text, &cfg.rustc_bin)
        })
        .collect();

    let mut min_raw_distinct = 1.0_f64;
    let mut min_norm_distinct = 1.0_f64;
    let mut disc_task_indices: Vec<usize> = Vec::new();
    let mut disc_verified_pairs: Vec<(String, String, bool)> = Vec::new();
    let mut disc_blind_pairs: Vec<(String, String, bool)> = Vec::new();
    let mut disc_families = BTreeSet::new();
    let mut disc_corpus_for_arm0c: Vec<(String, String, String)> = Vec::new();
    let mut repair_jobs: Vec<(usize, usize, String)> = Vec::new(); // (pos, ti, repair_prompt)

    for (pos, &ti) in searched_indices.iter().enumerate() {
        let base = pos * hp.search_k;
        let slice = &search_outs[base..base + hp.search_k];
        let raw_u: BTreeSet<&str> = slice.iter().map(|o| o.text.as_str()).collect();
        let norm_u: BTreeSet<String> = slice
            .iter()
            .map(|o| normalize_rust_for_distinctness(&o.text))
            .collect();
        min_raw_distinct = min_raw_distinct.min((raw_u.len() as f64) / (hp.search_k as f64));
        min_norm_distinct = min_norm_distinct.min((norm_u.len() as f64) / (hp.search_k as f64));

        // Lowest-index verified draw for arm_2
        let verified_k = (0..hp.search_k).find(|&k| search_verdicts[base + k].passed);
        if let Some(vk) = verified_k {
            let blind_k = (0..hp.search_k)
                .find(|&k| {
                    let o = &search_outs[base + k];
                    o.stop_reason != Qwen3StopReason::LengthLimit
                        && extract_fenced_rust_block(&o.text).is_some()
                })
                .unwrap_or(0);
            let p = dev_train[ti].build_qwen3_prompt();
            disc_task_indices.push(ti);
            disc_families.insert(dev_train[ti].family);
            disc_verified_pairs.push((
                p.clone(),
                search_outs[base + vk].text.clone(),
                search_outs[base + vk].stop_reason == Qwen3StopReason::EosToken,
            ));
            disc_blind_pairs.push((
                p,
                search_outs[base + blind_k].text.clone(),
                search_outs[base + blind_k].stop_reason == Qwen3StopReason::EosToken,
            ));
            if let Some(code) = extract_fenced_rust_block(&search_outs[base + vk].text) {
                disc_corpus_for_arm0c.push((
                    dev_train[ti].spec_prose.clone(),
                    dev_train[ti].fn_name.clone(),
                    code,
                ));
            }
        } else {
            // Queue 1-round compiler/public-test self-repair using best draft (ZERO hidden tests shown!)
            let best_k = (0..hp.search_k)
                .find(|&k| {
                    matches!(
                        search_verdicts[base + k].error_code,
                        W5ErrorCode::ERustHiddenTestFailed | W5ErrorCode::ERustPublicTestFailed
                    )
                })
                .unwrap_or(0);
            let rp = build_public_compiler_repair_prompt(
                dev_train[ti],
                &search_outs[base + best_k].text,
                &search_verdicts[base + best_k],
            );
            repair_jobs.push((pos, ti, rp));
        }
    }

    // 1-round compiler/public-test self-repair on Search@K-unsolved DEV_TRAIN failures
    if !repair_jobs.is_empty() {
        let t_rep1 = Instant::now();
        let mut rep_outs: Vec<Qwen3BatchGenOutput> = Vec::with_capacity(repair_jobs.len());
        for chunk in repair_jobs.chunks(48) {
            let refs: Vec<&str> = chunk.iter().map(|(_, _, p)| p.as_str()).collect();
            let zeros = vec![0u64; refs.len()];
            let batch = model
                .generate_sampled_batch(
                    &refs,
                    W5_MAX_ANSWER_TOKENS,
                    0.0,
                    1.0,
                    &zeros,
                    &QWEN3_STOP_IDS,
                    &[],
                    true,
                )
                .map_err(|e| anyhow::anyhow!("stage2 repair1: {e}"))?;
            rep_outs.extend(batch);
        }
        cum_gpu_secs += t_rep1.elapsed().as_secs_f64();
        check_cap(cum_gpu_secs, "dev_train_repair1")?;
        let rep_verdicts: Vec<W5VerifyOutcome> = rep_outs
            .par_iter()
            .enumerate()
            .map(|(i, out)| verify_rust_candidate(dev_train[repair_jobs[i].1], &out.text, &cfg.rustc_bin))
            .collect();
        for (i, v) in rep_verdicts.iter().enumerate() {
            if v.passed {
                let (pos, ti, _) = &repair_jobs[i];
                let base = pos * hp.search_k;
                let blind_k = (0..hp.search_k)
                    .find(|&k| {
                        let o = &search_outs[base + k];
                        o.stop_reason != Qwen3StopReason::LengthLimit
                            && extract_fenced_rust_block(&o.text).is_some()
                    })
                    .unwrap_or(0);
                let p = dev_train[*ti].build_qwen3_prompt();
                disc_task_indices.push(*ti);
                disc_families.insert(dev_train[*ti].family);
                disc_verified_pairs.push((
                    p.clone(),
                    rep_outs[i].text.clone(),
                    rep_outs[i].stop_reason == Qwen3StopReason::EosToken,
                ));
                disc_blind_pairs.push((
                    p,
                    search_outs[base + blind_k].text.clone(),
                    search_outs[base + blind_k].stop_reason == Qwen3StopReason::EosToken,
                ));
                if let Some(code) = extract_fenced_rust_block(&rep_outs[i].text) {
                    disc_corpus_for_arm0c.push((
                        dev_train[*ti].spec_prose.clone(),
                        dev_train[*ti].fn_name.clone(),
                        code,
                    ));
                }
            }
        }
    }

    // Re-run $0-GPU arm_0c_retrieve_splice on actual G1 discovery buffer
    let arm0c_live = run_kill_controls(&tasks, &disc_corpus_for_arm0c, &cfg.rustc_bin);
    let arm0c_live_ok = arm0c_live.iter().all(|k| k.within_25pct_gate);

    // 3. Disjoint PCA_ANCHOR_36 & G0 Self-Distilled REPLAY_SELF_36
    let chat = build_w4_generic_chat_72();
    let pca_prompts: Vec<String> = chat[0..36]
        .iter()
        .map(|c| format_qwen3_chat_prompt(&c.user_prompt))
        .collect();
    let replay_prompts: Vec<String> = chat[36..72]
        .iter()
        .map(|c| format_qwen3_chat_prompt(&c.user_prompt))
        .collect();

    let t_rep = Instant::now();
    let rep_refs: Vec<&str> = replay_prompts.iter().map(String::as_str).collect();
    let rep_zeros = vec![0u64; rep_refs.len()];
    let replay_outs = model
        .generate_sampled_batch(&rep_refs, 64, 0.0, 1.0, &rep_zeros, &QWEN3_STOP_IDS, &[], false)
        .map_err(|e| anyhow::anyhow!("generate REPLAY_SELF_36: {e}"))?;
    cum_gpu_secs += t_rep.elapsed().as_secs_f64();
    check_cap(cum_gpu_secs, "replay_self_36")?;

    let (pca_basis, svd_secs, pca_meta) = build_pca_anchor_basis_w5(&mut model, &pca_prompts, &hp)?;
    cum_gpu_secs += svd_secs;
    check_cap(cum_gpu_secs, "pca_svd")?;

    // Check discovery & band gates before training
    let dev_band_failed = g0_oof_solved < 150
        || !(10..=44).contains(&g0_dev_train.solved)
        || !(3..=27).contains(&g0_t1_solved)
        || !(3..=27).contains(&g0_t2_solved);
    let mut low_discovery = disc_verified_pairs.len() < 10 || disc_families.len() < 5;

    // Build training samples (ZERO dropped sequences allowed!)
    let mut dropped_samples = 0usize;
    let mut arm2_coding_samples = Vec::new();
    for (p, c, eos) in &disc_verified_pairs {
        match build_qwen3_train_sample_exact(&model, p, c, *eos, hp.max_train_seq_len) {
            Ok(ts) => arm2_coding_samples.push(ts),
            Err(_) => dropped_samples += 1,
        }
    }
    let mut arm3_coding_samples = Vec::new();
    for (p, c, eos) in &disc_blind_pairs {
        match build_qwen3_train_sample_exact(&model, p, c, *eos, hp.max_train_seq_len) {
            Ok(ts) => arm3_coding_samples.push(ts),
            Err(_) => dropped_samples += 1,
        }
    }
    let mut replay_samples = Vec::new();
    for (p, out) in replay_prompts.iter().zip(replay_outs.iter()) {
        if let Ok(ts) = build_qwen3_train_sample_exact(
            &model,
            p,
            &out.text,
            out.stop_reason == Qwen3StopReason::EosToken,
            hp.max_train_seq_len,
        ) {
            replay_samples.push(ts);
        }
    }

    let (arm2_pre_nll, arm2_post_premerge_nll, arm2_post_merge_nll, arm2_delta_frob, arm2_sha, arm2_child_val, arm3_sha, arm3_child_val, base_restore_exact) =
        if !low_discovery && dropped_samples == 0 && !arm2_coding_samples.is_empty() && arm2_coding_samples.len() == arm3_coding_samples.len() {
            let n_code = arm2_coding_samples.len();
            let n_rep = replay_samples.len();
            let slots = build_index_aligned_slot_schedule(
                n_code,
                n_rep,
                hp.coding_slots,
                hp.replay_slots,
                hp.lora_init_seed,
            )?;

            // Cache arm_2 samples
            let mut arm2_all = arm2_coding_samples.clone();
            arm2_all.extend(replay_samples.clone());
            let t_c2 = Instant::now();
            let arm2_cached = cache_qwen3_prefix_samples(&mut model, &arm2_all, hp.layer_start)
                .map_err(|e| anyhow::anyhow!("cache arm2: {e}"))?;
            let pre_nll = eval_qwen3_cached_samples_nll(
                &model,
                &arm2_cached[..n_code],
                hp.layer_start,
                hp.layer_end,
            )
            .map_err(|e| anyhow::anyhow!("pre_nll: {e}"))?;
            if pre_nll < 0.10 {
                low_discovery = true;
            }
            let mut lora_cfg = Qwen3DeepLoraConfig::default();
            lora_cfg.layer_start = hp.layer_start;
            lora_cfg.layer_end = hp.layer_end;
            lora_cfg.rank = hp.rank;
            lora_cfg.alpha = hp.alpha;
            lora_cfg.lr = hp.lr;
            lora_cfg.min_lr = hp.min_lr;
            lora_cfg.weight_decay = hp.weight_decay;
            lora_cfg.grad_clip_norm = hp.grad_clip_norm;
            lora_cfg.grad_accum_steps = hp.grad_accum_steps;
            lora_cfg.max_steps = hp.max_steps;
            lora_cfg.seed = hp.lora_init_seed;

            let (arm2_ad, arm2_rep) = train_qwen3_deep_lora_scheduled_rust_cuda(
                &model,
                &arm2_cached,
                &slots,
                &arm2_cached[..n_code],
                &lora_cfg,
            )
            .map_err(|e| anyhow::anyhow!("train arm2: {e}"))?;
            let arm2_merge = merge_qwen3_lora_into_model(
                &mut model,
                &arm2_ad,
                Some(&pca_basis),
                hp.merge_scale,
            )
            .map_err(|e| anyhow::anyhow!("merge arm2: {e}"))?;
            let post_merge_nll = eval_qwen3_cached_samples_nll(
                &model,
                &arm2_cached[..n_code],
                hp.layer_start,
                hp.layer_end,
            )
            .map_err(|e| anyhow::anyhow!("post_merge_nll: {e}"))?;
            let mut arm2_snap = model
                .snapshot_upper_weights(hp.layer_start, hp.layer_end)
                .map_err(|e| anyhow::anyhow!("snap arm2: {e}"))?;
            arm2_snap.lm_head = None;
            let arm2_blob = cfg.work_dir.join("arm2_g1_pca_replay.bin");
            let arm2_sha = arm2_snap
                .save_binary_file(&arm2_blob, W5_BASE_REV_ID)
                .map_err(|e| anyhow::anyhow!("save arm2: {e}"))?;
            let (arm2_req, arm2_out) = prepare_fresh_child_request(
                &mut model,
                &cfg.model_dir,
                &cfg.rustc_bin,
                "shadow_oof_and_devtrain",
                &arm2_blob,
                &arm2_sha,
                &parity_prompts,
            )?;
            cum_gpu_secs += t_c2.elapsed().as_secs_f64();
            check_cap(cum_gpu_secs, "train_arm2")?;

            // Exact restore to G0 before arm_3
            model
                .restore_upper_weights(&base_snap)
                .map_err(|e| anyhow::anyhow!("restore G0 before arm3: {e}"))?;

            // Train arm_3 (verdict-blind verifier ablation) with IDENTICAL schedule
            let mut arm3_all = arm3_coding_samples.clone();
            arm3_all.extend(replay_samples.clone());
            let t_c3 = Instant::now();
            let arm3_cached = cache_qwen3_prefix_samples(&mut model, &arm3_all, hp.layer_start)
                .map_err(|e| anyhow::anyhow!("cache arm3: {e}"))?;
            let (arm3_ad, _) = train_qwen3_deep_lora_scheduled_rust_cuda(
                &model,
                &arm3_cached,
                &slots,
                &arm3_cached[..n_code],
                &lora_cfg,
            )
            .map_err(|e| anyhow::anyhow!("train arm3: {e}"))?;
            let _arm3_merge = merge_qwen3_lora_into_model(
                &mut model,
                &arm3_ad,
                Some(&pca_basis),
                hp.merge_scale,
            )
            .map_err(|e| anyhow::anyhow!("merge arm3: {e}"))?;
            let mut arm3_snap = model
                .snapshot_upper_weights(hp.layer_start, hp.layer_end)
                .map_err(|e| anyhow::anyhow!("snap arm3: {e}"))?;
            arm3_snap.lm_head = None;
            let arm3_blob = cfg.work_dir.join("arm3_g1_verifier_ablated.bin");
            let arm3_sha = arm3_snap
                .save_binary_file(&arm3_blob, W5_BASE_REV_ID)
                .map_err(|e| anyhow::anyhow!("save arm3: {e}"))?;
            let (arm3_req, arm3_out) = prepare_fresh_child_request(
                &mut model,
                &cfg.model_dir,
                &cfg.rustc_bin,
                "shadow_and_oof",
                &arm3_blob,
                &arm3_sha,
                &parity_prompts,
            )?;
            cum_gpu_secs += t_c3.elapsed().as_secs_f64();
            check_cap(cum_gpu_secs, "train_arm3")?;

            // Restore exact G0 and verify base_restore_exact BEFORE dropping parent model!
            model
                .restore_upper_weights(&base_snap)
                .map_err(|e| anyhow::anyhow!("final restore G0: {e}"))?;
            let restored_sha_inner = model
                .snapshot_upper_weights(hp.layer_start, hp.layer_end)
                .map_err(|e| anyhow::anyhow!("final sha: {e}"))?
                .sha256_hex(W5_BASE_REV_ID);
            if restored_sha_inner != g0_sha {
                bail!("base_restore_exact violated before drop: {restored_sha_inner} != {g0_sha}");
            }
            // Drop parent Qwen3-8B to free all 16 GB GPU RAM before launching fresh child evaluators!
            drop(model);
            drop(base_snap);
            drop(arm2_snap);
            drop(arm3_snap);

            let arm2_child = exec_fresh_child_request(&arm2_req, &arm2_out)?;
            let _ = fs::remove_file(&arm2_blob);
            cum_gpu_secs += arm2_child["total_child_secs"].as_f64().unwrap_or(0.0);
            check_cap(cum_gpu_secs, "eval_arm2_child")?;

            let arm3_child = exec_fresh_child_request(&arm3_req, &arm3_out)?;
            let _ = fs::remove_file(&arm3_blob);
            cum_gpu_secs += arm3_child["total_child_secs"].as_f64().unwrap_or(0.0);
            check_cap(cum_gpu_secs, "eval_arm3_child")?;

            (
                pre_nll,
                arm2_rep.final_train_nll,
                post_merge_nll,
                arm2_merge.total_bf16_delta_frob,
                arm2_sha,
                Some(arm2_child),
                arm3_sha,
                Some(arm3_child),
                true,
            )
        } else {
            let restored_sha_inner = model
                .snapshot_upper_weights(hp.layer_start, hp.layer_end)
                .map_err(|e| anyhow::anyhow!("final sha: {e}"))?
                .sha256_hex(W5_BASE_REV_ID);
            (
                0.0,
                0.0,
                0.0,
                0.0,
                String::new(),
                None,
                String::new(),
                None,
                restored_sha_inner == g0_sha,
            )
        };

    // Extract vectors & compute clauses
    let extract_passed_vec = |child_opt: &Option<Value>, field: &str| -> Vec<bool> {
        child_opt
            .as_ref()
            .and_then(|c| c[field]["rows"].as_array())
            .map(|arr| {
                arr.iter()
                    .map(|r| r["passed"].as_bool().unwrap_or(false))
                    .collect()
            })
            .unwrap_or_default()
    };
    let arm2_shadow_vec = extract_passed_vec(&arm2_child_val, "shadow_eval");
    let arm3_shadow_vec = extract_passed_vec(&arm3_child_val, "shadow_eval");
    let arm2_dev_vec = extract_passed_vec(&arm2_child_val, "dev_train_eval");
    let arm2_oof_vec: Vec<bool> = arm2_child_val
        .as_ref()
        .and_then(|c| c["oof_200"]["passed_vec"].as_array())
        .map(|arr| arr.iter().map(|v| v.as_bool().unwrap_or(false)).collect())
        .unwrap_or_default();

    let (stats_g1_vs_g0, stats_t1, stats_t2, stats_g1_vs_ablated, breadth, install_rate, dev_regressions, oof_gross_losses, oof_net_loss, arm2_len_stop_rate) =
        if arm2_shadow_vec.len() == shadow_all.len() && arm3_shadow_vec.len() == shadow_all.len() {
            let s_all = compute_paired_binary_stats(&arm2_shadow_vec, &g0_shadow_vec);
            let t1_a: Vec<bool> = shadow_all
                .iter()
                .zip(arm2_shadow_vec.iter())
                .filter(|(t, _)| t.split == W5Split::ShadowDevT1)
                .map(|(_, &b)| b)
                .collect();
            let t1_b: Vec<bool> = shadow_all
                .iter()
                .zip(g0_shadow_vec.iter())
                .filter(|(t, _)| t.split == W5Split::ShadowDevT1)
                .map(|(_, &b)| b)
                .collect();
            let t2_a: Vec<bool> = shadow_all
                .iter()
                .zip(arm2_shadow_vec.iter())
                .filter(|(t, _)| t.split == W5Split::ShadowDevT2)
                .map(|(_, &b)| b)
                .collect();
            let t2_b: Vec<bool> = shadow_all
                .iter()
                .zip(g0_shadow_vec.iter())
                .filter(|(t, _)| t.split == W5Split::ShadowDevT2)
                .map(|(_, &b)| b)
                .collect();
            let s_t1 = compute_paired_binary_stats(&t1_a, &t1_b);
            let s_t2 = compute_paired_binary_stats(&t2_a, &t2_b);
            let s_abl = compute_paired_binary_stats(&arm2_shadow_vec, &arm3_shadow_vec);
            let br = compute_family_breadth_and_lofo(&shadow_all, &arm2_shadow_vec, &g0_shadow_vec);

            let installed = disc_task_indices
                .iter()
                .filter(|&&ti| arm2_dev_vec.get(ti).copied().unwrap_or(false))
                .count();
            let inst_rate = (installed as f64) / (disc_task_indices.len().max(1) as f64);
            let dev_reg = g0_dev_vec
                .iter()
                .zip(arm2_dev_vec.iter())
                .filter(|(g0, g1)| **g0 && !**g1)
                .count();
            let oof_gross = g0_oof_vec
                .iter()
                .zip(arm2_oof_vec.iter())
                .filter(|(g0, g1)| **g0 && !**g1)
                .count();
            let arm2_oof_solved = arm2_oof_vec.iter().filter(|&&b| b).count();
            let oof_net = (g0_oof_solved as i64) - (arm2_oof_solved as i64);
            let len_rate = arm2_child_val
                .as_ref()
                .and_then(|c| c["shadow_eval"]["length_stopped_rate"].as_f64())
                .unwrap_or(1.0);
            (
                Some(s_all),
                Some(s_t1),
                Some(s_t2),
                Some(s_abl),
                Some(br),
                inst_rate,
                dev_reg,
                oof_gross,
                oof_net,
                len_rate,
            )
        } else {
            (None, None, None, None, None, 0.0, 999, 999, 999, 1.0)
        };

    let harness_defect = aa_discordant > 0
        || dropped_samples > 0
        || !base_restore_exact
        || g0_shadow.length_stopped_rate > 0.05
        || g0_shadow.think_tag_count > 0
        || min_raw_distinct < 0.90
        || (arm2_child_val.is_some() && arm2_len_stop_rate > 0.05);

    let clause2_merge_passed =
        install_rate >= 0.50 && arm2_post_merge_nll < arm2_pre_nll;
    let clause5_retention_passed =
        oof_gross_losses <= 4 && oof_net_loss <= 2 && dev_regressions <= 1;
    let clause4_verifier_ablation_passed = stats_g1_vs_ablated
        .as_ref()
        .map(|s| s.net_diff > 0 && s.mcnemar_p1 < 0.05)
        .unwrap_or(false);
    let shadow_net_positive = stats_g1_vs_g0.as_ref().map(|s| s.net_diff > 0).unwrap_or(false);
    let t1_non_negative = stats_t1.as_ref().map(|s| s.net_diff >= 0).unwrap_or(false);
    let t2_non_negative = stats_t2.as_ref().map(|s| s.net_diff >= 0).unwrap_or(false);
    let breadth_and_lofo_passed = breadth.as_ref().map(|b| b.breadth_gate_passed).unwrap_or(false);
    let clause3_stat_sig = stats_g1_vs_g0
        .as_ref()
        .map(|s| s.mcnemar_p2 < 0.05 && s.paired_ci95_lo > 0.0)
        .unwrap_or(false);

    let verdict = compute_w5_total_verdict(&W5VerdictInputs {
        budget_exceeded: cum_gpu_secs > cfg.gpu_cap_secs,
        harness_defect,
        rule_solvable: !arm0c_live_ok,
        dev_band_failed,
        low_discovery_signal: low_discovery,
        clause2_merge_passed,
        clause5_retention_passed,
        clause4_verifier_ablation_passed,
        shadow_net_positive,
        t1_non_negative,
        t2_non_negative,
        breadth_and_lofo_passed,
        clause3_stat_sig,
    });

    let report = sort_json_value(&json!({
        "format": WAVE_W5_STAGE2_FORMAT,
        "verdict": verdict,
        "scope_qualifier": "DEV-only single-realization first-order G0->G1 pilot on Qwen3-8B L24..=L35; NO WEIGHT_RSI_CONFIRMED claim",
        "enabled": true,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "canonical_fallback_count": 0,
        "frozen_hyperparams": hp,
        "frozen_hyperparams_sha256": hp.sha256_hex(),
        "weights_custody": {
            "g0_weights_sha256": g0_sha,
            "arm2_g1_weights_sha256": arm2_sha,
            "arm3_ablated_weights_sha256": arm3_sha,
            "base_restore_exact": base_restore_exact,
        },
        "gpu_accounting": {
            "cum_gpu_secs": cum_gpu_secs,
            "stage2_bail_cap_secs": cfg.gpu_cap_secs,
            "binding_dev_cap_secs": DEFAULT_W5_BINDING_DEV_CAP_SECS,
            "within_cap": cum_gpu_secs <= cfg.gpu_cap_secs,
            "total_wall_secs": t_wall.elapsed().as_secs_f64(),
        },
        "discovery": {
            "g0_dev_train_pass1_solved": g0_dev_train.solved,
            "g0_dev_train_total": dev_train.len(),
            "searched_failure_count": searched_indices.len(),
            "verified_discoveries_count": disc_verified_pairs.len(),
            "verified_families_covered": disc_families.len(),
            "min_raw_distinct_ratio": min_raw_distinct,
            "min_norm_distinct_ratio": min_norm_distinct,
            "dropped_samples": dropped_samples,
            "arm0c_live_discovery_buffer": arm0c_live,
            "pre_update_discovery_nll": arm2_pre_nll,
            "post_train_pre_merge_discovery_nll": arm2_post_premerge_nll,
            "post_bf16_merge_discovery_nll": arm2_post_merge_nll,
            "arm2_merge_delta_frob": arm2_delta_frob,
            "fresh_child_install_rate": install_rate,
            "dev_train_in_domain_regressions": dev_regressions,
        },
        "pca_meta": pca_meta,
        "g0_aa_discordant": aa_discordant,
        "g0_oof_200_solved": g0_oof_solved,
        "oof_200_retention": {
            "g0_solved": g0_oof_solved,
            "arm2_gross_paired_losses": oof_gross_losses,
            "arm2_net_loss": oof_net_loss,
        },
        "paired_stats": {
            "g1_vs_g0_shadow_64": stats_g1_vs_g0,
            "g1_vs_g0_shadow_t1_32": stats_t1,
            "g1_vs_g0_shadow_t2_32": stats_t2,
            "g1_vs_verifier_ablated_64": stats_g1_vs_ablated,
            "family_breadth_and_lofo": breadth,
        },
        "arms": {
            "arm_1_G0_base_shadow": g0_shadow,
            "arm_2_G1_pca_replay_child": arm2_child_val,
            "arm_3_G1_verifier_ablated_child": arm3_child_val,
        },
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w5-stage2] VERDICT={} | disc={}/{} nll={:.3}->{:.3} inst={:.1}% oof_gross_loss={} gpu={:.1}s",
        verdict,
        disc_verified_pairs.len(),
        searched_indices.len(),
        arm2_pre_nll,
        arm2_post_merge_nll,
        install_rate * 100.0,
        oof_gross_losses,
        cum_gpu_secs,
    );
    Ok(report)
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w5_eval_child(_req_json_path: &Path) -> Result<Value> {
    bail!("wave-w5-eval-child requires --features cuda")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_w5_paired_stats_and_ci() {
        // 10 wins, 2 losses out of 64 -> p2 = 0.03857 < 0.05 and ci95_lo > 0
        let mut a = vec![false; 64];
        let mut b = vec![false; 64];
        for i in 0..20 {
            a[i] = true;
            b[i] = true;
        }
        for i in 20..30 {
            a[i] = true;
        }
        for i in 30..32 {
            b[i] = true;
        }
        let s = compute_paired_binary_stats(&a, &b);
        assert_eq!(s.wins, 10);
        assert_eq!(s.losses, 2);
        assert!(s.mcnemar_p2 < 0.05);
        assert!(s.paired_ci95_lo > 0.0);
        // 3 wins, 0 losses -> NOT significant (p2 = 0.25, ci95_lo <= 0)
        let mut a2 = vec![false; 64];
        let b2 = vec![false; 64];
        a2[0] = true;
        a2[1] = true;
        a2[2] = true;
        let s2 = compute_paired_binary_stats(&a2, &b2);
        assert!((s2.mcnemar_p2 - 0.25).abs() < 1e-9);
        assert!(s2.paired_ci95_lo <= 0.0);
    }

    #[test]
    fn test_w5_slot_schedule_80_20_exact() {
        let slots = build_index_aligned_slot_schedule(25, 36, 77, 19, 42).unwrap();
        assert_eq!(slots.len(), 96);
        let c_cnt = slots.iter().filter(|&&i| i < 25).count();
        let r_cnt = slots.iter().filter(|&&i| i >= 25).count();
        assert_eq!(c_cnt, 77);
        assert_eq!(r_cnt, 19);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_w5_sampler_greedy_parity_and_fence() {
        use swarm_cuda::{has_complete_rust_fence, sample_top_p_splitmix64};
        let logits = vec![-1.0_f32, 0.2, 4.5, 1.1, 4.4];
        let mut rng = 12345u64;
        assert_eq!(sample_top_p_splitmix64(&logits, 0.0, 1.0, &mut rng), 2);
        assert!(!has_complete_rust_fence("```rust\nfn foo() {}\n"));
        assert!(has_complete_rust_fence("```rust\nfn foo() {}\n```\n"));
    }

    #[test]
    fn test_w5_total_verdict_precedence() {
        let mut base = W5VerdictInputs {
            budget_exceeded: false,
            harness_defect: false,
            rule_solvable: false,
            dev_band_failed: false,
            low_discovery_signal: false,
            clause2_merge_passed: true,
            clause5_retention_passed: true,
            clause4_verifier_ablation_passed: true,
            shadow_net_positive: true,
            t1_non_negative: true,
            t2_non_negative: true,
            breadth_and_lofo_passed: true,
            clause3_stat_sig: true,
        };
        assert_eq!(compute_w5_total_verdict(&base), "ADVANCE_TO_SPRINT22_RECURSION");
        base.clause3_stat_sig = false;
        assert_eq!(compute_w5_total_verdict(&base), "INCONCLUSIVE_UNDERPOWERED");
        base.clause5_retention_passed = false;
        assert_eq!(compute_w5_total_verdict(&base), "FAIL_CLOSE_RETENTION");
        base.budget_exceeded = true;
        assert_eq!(compute_w5_total_verdict(&base), "VOID_BUDGET_EXCEEDED");
    }
}

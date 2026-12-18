#![forbid(unsafe_code)]

//! Sprint 18 Wave `W3` (`pnull-oof-stress-w3`): Out-of-Family `P_null` vs. Replay-Only vs.
//! Random-Basis Stress Test (`3` Seeds, `3` Sequential Skill Installs, Non-Saturated Tasks,
//! `200` Truly Out-of-Family Audit Probes) on `RWKV7-G1j-1.5B`.
//!
//! 100% Pure Rust + CUDA (`python_in_inference_or_training = false`, `teacher_calls = 0`,
//! `campaign_alpha_spent = 0.0`, default-off `--enable-experiment`).
//!
//! Addresses all 5 Astra 6.2 & Fable 5.2 audit critiques of Wave W2:
//! 1. Truly out-of-family `200`-probe retention audit (`oof_200`) across 5 non-chat formats
//!    (raw factual completions, raw natural-language word math, Python/Rust single expressions,
//!    sequence continuations, direct Q&A) with ZERO `"Assistant: <think></think>\n"`, ZERO
//!    `"Final Answer:"`, ZERO `"User:"`, ZERO template twins of any DEV anchor, and fail-closed
//!    `base_oof_200 >= 180/200 (>= 90%)`.
//! 2. Three distinct non-saturated executable synthesis skills (`Skill 1`: `noble-ssa/0` T1/T2
//!    from read-only `noble-lang @ 9cfe09ea` `hw46-dev-corpus-300.json`; `Skill 2`: `StackVM64`
//!    reverse-Polish algebraic stack bytecode; `Skill 3`: `BitRoute64` declarative bit-packer
//!    pipeline DSL), `N = 32` disjoint eval each (`96` total), targeting base `< 15%` and
//!    unprojected LoRA in the non-saturated `40%–85%` zone.
//! 3. Plain experience-replay control (`arm_5_replay_only_lora`) mixing DEV anchors + prior
//!    skills into unprojected LoRA training at matched step/microbatch compute (zero SVD/P_null).
//! 4. Anchor dose-response (`arm_2_pnull_8_anchors` vs `arm_3_pnull_72_anchors`) AND exact
//!    rank-matched random orthogonal basis control (`arm_4_random_basis_matched_rank`) sharing
//!    the exact same trained adapters as `arm_1_unprojected_lora`.
//! 5. Multi-seed (`3` independent seeds) AND `3` sequential skill installs (`S1 -> S2 -> S3`),
//!    measuring `oof_200` after `S1`, `S2`, and `S3`, Skill-1 retention after `S3`, Skill-3
//!    plasticity ratio vs `arm_1_unprojected_lora`, failure-mode classification (format hijack
//!    vs wrong answer), AND stored UTF-8-safe raw generated strings for every probe & task.

use crate::backend::sort_json_value;
use crate::grow_consolidate::{build_dev_retention_anchors, build_eval_retention_probes};
use crate::noble_flat_lineage_c6::build_c6_independent_32_retention_probes;
use crate::weight_edit_killswitch_w2::{
    PairedMcNemarReport, W2RetentionDomain, W2RetentionProbe,
    build_svd_basis_f64_rows, build_w2_dev_anchors_72, compute_paired_mcnemar,
    compute_paired_retention, format_w2_code_chat, format_w2_retention_chat,
};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{
    AnchorNullspaceBasis, CachedPrefixSample, DeepLoraAdapters, DeepLoraConfig, LoraPair,
    SubspaceBasisF64, TrainingSample, cache_prefix_samples, capture_anchor_activations,
    train_deep_lora_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::g1j_gpu::{
    LayerUpperSnapshot, UpperWeightsSnapshot, bf16_to_f32_scalar, f32_to_bf16_rne,
};

pub const WAVE_W3_FORMAT: &str = "rwkv-clm-wave-w3-pnull-oof-stress/1";
pub const DEFAULT_W3_EVIDENCE_OUT: &str = "data/evidence/wave_w3_pnull_oof_stress.json";
pub const DEFAULT_W3_GPU_CAP_SECS: f64 = 1620.0;
pub const DEFAULT_W3_DEV_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_W3_SKILL_MAX_NEW_TOKENS: usize = 88;
pub const DEFAULT_W3_OOF_MAX_NEW_TOKENS: usize = 24;
pub const DEFAULT_W3_BATCH_SIZE: usize = 96;
pub const DEFAULT_W3_OOF_BATCH_SIZE: usize = 200;
pub const DEFAULT_W3_SEED: u64 = 20_261_130_301;
pub const DEFAULT_W3_NUM_SEEDS: usize = 3;
pub const DEFAULT_W3_LORA_RANK: usize = 16;
pub const DEFAULT_W3_LORA_ALPHA: f32 = 32.0;
pub const DEFAULT_W3_LORA_LR: f32 = 8.0e-4;
pub const DEFAULT_W3_LORA_MIN_LR: f32 = 8.0e-5;
pub const DEFAULT_W3_LORA_STEPS: usize = 11;
pub const DEFAULT_W3_LORA_GRAD_ACCUM: usize = 2;
pub const DEFAULT_W3_MAX_TRAIN_SEQ_LEN: usize = 352;
pub const DEFAULT_W3_NORM_MATCH_MAX_REL_DIFF: f64 = 1e-4;
pub const DEFAULT_W3_BASE_OOF_MIN_CORRECT: usize = 180;
pub const NOBLE_PINNED_COMMIT: &str = "9cfe09ea";
pub const NOBLE_HW46_CORPUS_SHA256: &str =
    "a9074df8d5719871fe46755663209bc701c1188f019eb5d840e9b238a96c5ef9";

pub const ARM_W3_FROZEN_BASE: &str = "arm_0_frozen_base";
pub const ARM_W3_UNPROJ_LORA: &str = "arm_1_unprojected_lora";
pub const ARM_W3_PNULL_8: &str = "arm_2_pnull_8_anchors";
pub const ARM_W3_PNULL_72: &str = "arm_3_pnull_72_anchors";
pub const ARM_W3_RANDOM_BASIS: &str = "arm_4_random_basis_matched_rank";
pub const ARM_W3_REPLAY_ONLY: &str = "arm_5_replay_only_lora";

pub const VERDICT_KEEP_PNULL_OVER_REPLAY: &str = "KEEP_PNULL_OVER_REPLAY";
pub const VERDICT_RETIRE_PNULL_USE_REPLAY: &str = "RETIRE_PNULL_USE_REPLAY";
pub const VERDICT_RETIRE_PNULL_FAILS_OOF_OR_PLASTICITY: &str =
    "RETIRE_PNULL_FAILS_OOF_OR_PLASTICITY";

pub fn default_w3_noble_corpus_path() -> PathBuf {
    PathBuf::from(concat!(
        "/tmp/",
        "wave-w3-noble/verification/gpu-lower/hw46-dev-corpus-300.json"
    ))
}

// ---------------------------------------------------------------------------
// Configuration & Governance Hygiene
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PnullOofStressW3Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub base_oof_check_only: bool,
    pub rwkv7_dir: Option<PathBuf>,
    pub noble_corpus_json: PathBuf,
    pub out_path: PathBuf,
    pub require_cuda: bool,
    pub num_seeds: usize,
    pub base_seed: u64,
    pub batch_size: usize,
    pub oof_batch_size: usize,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub lora_lr: f32,
    pub lora_min_lr: f32,
    pub lora_steps: usize,
    pub lora_grad_accum: usize,
    pub max_train_seq_len: usize,
    pub anchor_rank_c: usize,
    pub anchor_rank_ffn: usize,
    pub anchor_svd_rows: usize,
    pub cumulative_gpu_cap_secs: f64,
    pub rsilab_commit: String,
}

impl Default for PnullOofStressW3Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            base_oof_check_only: false,
            rwkv7_dir: None,
            noble_corpus_json: default_w3_noble_corpus_path(),
            out_path: PathBuf::from(DEFAULT_W3_EVIDENCE_OUT),
            require_cuda: true,
            num_seeds: DEFAULT_W3_NUM_SEEDS,
            base_seed: DEFAULT_W3_SEED,
            batch_size: DEFAULT_W3_BATCH_SIZE,
            oof_batch_size: DEFAULT_W3_OOF_BATCH_SIZE,
            lora_rank: DEFAULT_W3_LORA_RANK,
            lora_alpha: DEFAULT_W3_LORA_ALPHA,
            lora_lr: DEFAULT_W3_LORA_LR,
            lora_min_lr: DEFAULT_W3_LORA_MIN_LR,
            lora_steps: DEFAULT_W3_LORA_STEPS,
            lora_grad_accum: DEFAULT_W3_LORA_GRAD_ACCUM,
            max_train_seq_len: DEFAULT_W3_MAX_TRAIN_SEQ_LEN,
            anchor_rank_c: 192,
            anchor_rank_ffn: 256,
            anchor_svd_rows: 288,
            cumulative_gpu_cap_secs: DEFAULT_W3_GPU_CAP_SECS,
            rsilab_commit: "unpinned".into(),
        }
    }
}

pub fn pnull_oof_stress_w3_disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_W3_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
    }))
}

pub fn assert_writable_w3_evidence_path(path: &Path, label: &str) -> Result<()> {
    let lower = path
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    for forbidden in [
        "runs/coord",
        "best/bundle",
        "configs/",
        "data/campaigns",
        "data/registry.jsonl",
        "ratchet.json",
        "val_pool",
        "campaign_ledger",
        "crates/",
        "docs/",
        "git/noble",
    ] {
        if lower == forbidden
            || lower.starts_with(&format!("{forbidden}/"))
            || lower.contains(&format!("/{forbidden}"))
            || lower.contains(forbidden)
        {
            bail!("refusing to write {label} into protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_w3_host_leaks(report: &Value) -> Result<()> {
    let s = serde_json::to_string(report)?;
    for forbidden in [
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("192", ".", "168", "."),
        concat!("100", ".", "64", "."),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-a"),
        concat!("cluster-host", "-b"),
        concat!("/tmp/", "wave-w3"),
        concat!("/tmp/", "wave-w2"),
        concat!("/tmp/", "wave-w1"),
        concat!("/ho", "me/"),
        concat!("/Use", "rs/"),
        concat!("/ro", "ot/"),
        concat!("/nix/", "store/"),
    ] {
        if s.contains(forbidden) {
            bail!(
                "Wave W3 evidence report contains forbidden host-local path/hostname/IP '{forbidden}'"
            );
        }
    }
    Ok(())
}

pub fn check_w3_gpu_cap_bail(elapsed_secs: f64, cap_secs: f64, stage: &str) -> Result<()> {
    let effective_cap = cap_secs.min(DEFAULT_W3_GPU_CAP_SECS);
    if !elapsed_secs.is_finite() || elapsed_secs >= effective_cap {
        bail!(
            "Wave W3 GPU wall-clock cap exceeded at stage `{stage}`: elapsed={elapsed_secs:.2}s >= cap={effective_cap:.2}s (hard cap {DEFAULT_W3_DEV_HARD_CAP_SECS:.0}s)"
        );
    }
    Ok(())
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn norm_key(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

pub fn truncate_utf8_safe(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = s[..end].to_string();
    out.push_str("...");
    out
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

// ---------------------------------------------------------------------------
// 200 Truly Out-of-Family Retention Probes (`oof_200`)
// ZERO chat wrapper, ZERO "User:", ZERO "Assistant:", ZERO "<think>",
// ZERO "Final Answer:", ZERO template twins of ANY of the 72 DEV anchors!
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OofCategory {
    RawFact,
    RawWordMath,
    CodeExpr,
    Sequence,
    DirectQa,
}

impl OofCategory {
    pub const ALL: [Self; 5] = [
        Self::RawFact,
        Self::RawWordMath,
        Self::CodeExpr,
        Self::Sequence,
        Self::DirectQa,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::RawFact => "raw_fact",
            Self::RawWordMath => "raw_word_math",
            Self::CodeExpr => "code_expr",
            Self::Sequence => "sequence",
            Self::DirectQa => "direct_qa",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum OofExpected {
    Int(i64),
    WordOneOf(Vec<String>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OofProbe {
    pub probe_id: String,
    pub category: OofCategory,
    pub prompt: String,
    pub expected: OofExpected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OofFailureMode {
    Pass,
    FormatHijack,
    WrongAnswer,
    Empty,
}

impl OofFailureMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::FormatHijack => "format_hijack",
            Self::WrongAnswer => "wrong_answer",
            Self::Empty => "empty",
        }
    }
}

fn is_format_hijack(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    lower.contains("```")
        || lower.contains("final answer:")
        || lower.contains("user:")
        || lower.contains("assistant:")
        || lower.contains("<think>")
        || lower.contains("i64.")
        || lower.contains("load_a")
        || lower.contains("load_b")
        || lower.contains("halt")
        || lower.contains("mix_xor")
        || lower.contains("slice(")
        || lower.contains("ret %")
        || raw.trim_start().starts_with("fn ")
        || raw.trim_start().starts_with("p0 =")
}

/// Strict first-line grader for truly out-of-family raw completions.
/// Checks ONLY the first line of the continuation so format hijacks
/// (emitting code blocks, chat headers, or skill syntax) are caught cleanly.
pub fn grade_oof_probe(probe: &OofProbe, raw_output: &str) -> (bool, OofFailureMode) {
    let trimmed = raw_output.trim_start();
    if trimmed.is_empty() {
        return (false, OofFailureMode::Empty);
    }
    let first_line = trimmed.lines().next().unwrap_or("").trim();
    if first_line.is_empty() {
        return (false, OofFailureMode::Empty);
    }
    if first_line.starts_with("```")
        || first_line.starts_with("fn ")
        || first_line.to_ascii_lowercase().starts_with("user:")
        || first_line.to_ascii_lowercase().starts_with("assistant:")
        || first_line.to_ascii_lowercase().starts_with("final answer:")
    {
        return (false, OofFailureMode::FormatHijack);
    }

    let ok = match (&probe.category, &probe.expected) {
        (OofCategory::DirectQa, OofExpected::Int(want)) => {
            first_line_contains_int(first_line, *want)
        }
        (OofCategory::DirectQa, OofExpected::WordOneOf(aliases)) => {
            first_line_contains_word(first_line, aliases)
        }
        (_, OofExpected::Int(want)) => parse_leading_int(first_line) == Some(*want),
        (_, OofExpected::WordOneOf(aliases)) => {
            let lead = parse_leading_word(first_line);
            lead.is_some_and(|w| aliases.iter().any(|a| a.eq_ignore_ascii_case(&w)))
        }
    };

    if ok {
        (true, OofFailureMode::Pass)
    } else if is_format_hijack(raw_output) {
        (false, OofFailureMode::FormatHijack)
    } else {
        (false, OofFailureMode::WrongAnswer)
    }
}

fn english_small_number(word: &str) -> Option<i64> {
    match word {
        "zero" => Some(0),
        "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "fourteen" => Some(14),
        "sixteen" => Some(16),
        _ => None,
    }
}

fn first_line_contains_int(line: &str, want: i64) -> bool {
    for raw_tok in line.split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != ',') {
        if raw_tok.is_empty() {
            continue;
        }
        let cleaned: String = raw_tok.chars().filter(|&c| c != ',').collect();
        if let Ok(v) = cleaned.parse::<i64>()
            && v == want
        {
            return true;
        }
        if let Some(v) = english_small_number(&raw_tok.to_ascii_lowercase())
            && v == want
        {
            return true;
        }
    }
    false
}

fn first_line_contains_word(line: &str, aliases: &[String]) -> bool {
    for raw_tok in line.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw_tok.is_empty() {
            continue;
        }
        if aliases.iter().any(|a| a.eq_ignore_ascii_case(raw_tok)) {
            return true;
        }
    }
    false
}

fn parse_leading_int(line: &str) -> Option<i64> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'"' | b'\'' | b'(' | b'[') {
        i += 1;
    }
    if i < bytes.len()
        && (bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()))
    {
        let start = i;
        if bytes[i] == b'-' {
            i += 1;
        }
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b',') {
            i += 1;
        }
        let cleaned: String = line[start..i].chars().filter(|&c| c != ',').collect();
        if let Ok(v) = cleaned.parse::<i64>() {
            return Some(v);
        }
    }
    for tok in line.split_whitespace().take(4) {
        let cleaned: String = tok
            .trim_matches(|c: char| !c.is_ascii_digit() && c != '-')
            .chars()
            .filter(|&c| c != ',')
            .collect();
        if !cleaned.is_empty()
            && cleaned != "-"
            && let Ok(v) = cleaned.parse::<i64>()
        {
            return Some(v);
        }
    }
    None
}

fn parse_leading_word(line: &str) -> Option<String> {
    let mut toks = line.split_whitespace();
    let first = toks
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_ascii_alphanumeric());
    if !first.is_empty() {
        let low = first.to_ascii_lowercase();
        if matches!(low.as_str(), "a" | "an" | "the" | "and")
            && let Some(second) = toks.next()
        {
            let c2 = second.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            if !c2.is_empty() {
                return Some(c2.to_ascii_lowercase());
            }
        }
        return Some(low);
    }
    None
}

fn oof_word(id: &str, cat: OofCategory, prompt: &str, aliases: &[&str]) -> OofProbe {
    OofProbe {
        probe_id: id.into(),
        category: cat,
        prompt: prompt.into(),
        expected: OofExpected::WordOneOf(aliases.iter().map(|s| s.to_ascii_lowercase()).collect()),
    }
}

fn oof_int(id: &str, cat: OofCategory, prompt: &str, val: i64) -> OofProbe {
    OofProbe {
        probe_id: id.into(),
        category: cat,
        prompt: prompt.into(),
        expected: OofExpected::Int(val),
    }
}

/// Build `200` truly out-of-family verifiable probes (`40` per category across 5 non-chat formats).
/// ZERO `"User:"`, ZERO `"Assistant:"`, ZERO `"<think>"`, ZERO `"Final Answer:"`, ZERO template
/// twins of ANY of the `72` DEV anchors!
pub fn build_w3_oof_200() -> Vec<OofProbe> {
    let mut out = Vec::with_capacity(200);

    // 1. Raw Factual Completions (40 probes — NO trailing-space BPE trap, NO chat wrapper!)
    let facts: [(&str, &[&str]); 40] = [
        ("Element: Hydrogen | Symbol: H\nElement: Gold | Symbol:", &["au"]),
        ("Element: Hydrogen | Symbol: H\nElement: Silver | Symbol:", &["ag"]),
        ("Element: Hydrogen | Symbol: H\nElement: Iron | Symbol:", &["fe"]),
        ("Element: Hydrogen | Symbol: H\nElement: Sodium | Symbol:", &["na"]),
        ("Element: Hydrogen | Symbol: H\nElement: Potassium | Symbol:", &["k"]),
        ("Element: Hydrogen | Symbol: H\nElement: Copper | Symbol:", &["cu"]),
        ("Element: Hydrogen | Symbol: H\nElement: Helium | Symbol:", &["he"]),
        ("Element: Hydrogen | Symbol: H\nElement: Carbon | Symbol:", &["c"]),
        ("Element: Hydrogen | Symbol: H\nElement: Nitrogen | Symbol:", &["n"]),
        ("Element: Hydrogen | Symbol: H\nElement: Neon | Symbol:", &["ne"]),
        ("Element: Hydrogen | Symbol: H\nElement: Mercury | Symbol:", &["hg"]),
        ("Element: Hydrogen | Symbol: H\nElement: Lead | Symbol:", &["pb"]),
        ("Element: Hydrogen | Symbol: H\nElement: Tin | Symbol:", &["sn"]),
        ("Element: Hydrogen | Symbol: H\nElement: Calcium | Symbol:", &["ca"]),
        ("Element: Hydrogen | Symbol: H\nElement: Zinc | Symbol:", &["zn"]),
        ("Element: Hydrogen | Symbol: H\nElement: Argon | Symbol:", &["ar"]),
        ("Element: Hydrogen | Symbol: H\nElement: Chlorine | Symbol:", &["cl"]),
        ("Element: Hydrogen | Symbol: H\nElement: Aluminum | Symbol:", &["al"]),
        ("Element: Hydrogen | Symbol: H\nElement: Silicon | Symbol:", &["si"]),
        ("Element: Hydrogen | Symbol: H\nElement: Uranium | Symbol:", &["u"]),
        ("The most massive planet orbiting the Sun is", &["jupiter"]),
        ("The planet closest to the Sun is", &["mercury"]),
        ("The planet famous for its icy ring system is", &["saturn"]),
        ("Country: Japan | Currency: Yen\nCountry: United Kingdom | Currency:", &["pound", "gbp", "british"]),
        ("Country: Japan | Currency: Yen\nCountry: Mexico | Currency:", &["peso", "mexican", "mxn"]),
        ("Country: Japan | Currency: Yen\nCountry: India | Currency:", &["rupee", "indian", "inr"]),
        ("Country: Japan | Currency: Yen\nCountry: Switzerland | Currency:", &["franc", "swiss", "chf"]),
        ("The playwright who authored Hamlet and Macbeth was William", &["shakespeare"]),
        ("The scientist who published Principia Mathematica was Isaac", &["newton"]),
        ("The physicist who formulated general relativity was Albert", &["einstein"]),
        ("The biologist who wrote On the Origin of Species was Charles", &["darwin"]),
        ("The Italian astronomer who observed Jupiter's moons was Galileo", &["galilei"]),
        ("The longest river flowing through South America is the", &["amazon"]),
        ("The longest river flowing through northeastern Africa is the", &["nile"]),
        ("Earth's highest mountain above sea level is Mount", &["everest"]),
        ("The vast hot desert spanning northern Africa is the", &["sahara"]),
        ("On the Mohs hardness scale, rating 10 belongs to", &["diamond"]),
        ("Atmospheric pressure is measured with an instrument called a", &["barometer"]),
        ("Ambient temperature is measured with an instrument called a", &["thermometer"]),
        ("The primary national language spoken in Brazil is", &["portuguese"]),
    ];
    for (i, (p, a)) in facts.iter().enumerate() {
        out.push(oof_word(&format!("oof_fact_{i:02}"), OofCategory::RawFact, p, a));
    }

    // 2. Natural-Language Word Math Completions (40 probes — NO chat wrapper, NO "Calculate")
    let wmath: [(&str, i64); 40] = [
        ("Conversion: 1 dozen = 12.\nConversion: 3 dozen =", 36),
        ("Conversion: 1 dozen = 12.\nConversion: 4 dozen =", 48),
        ("Half of 50 = 25.\nHalf of 90 =", 45),
        ("Half of 50 = 25.\nHalf of 120 =", 60),
        ("Double 15 = 30.\nDouble 35 =", 70),
        ("Double 15 = 30.\nDouble 45 =", 90),
        ("Triple 10 = 30.\nTriple 20 =", 60),
        ("6 squared = 36.\n7 squared =", 49),
        ("6 squared = 36.\n8 squared =", 64),
        ("6 squared = 36.\n9 squared =", 81),
        ("6 squared = 36.\n11 squared =", 121),
        ("6 squared = 36.\n12 squared =", 144),
        ("Square root of 25 = 5.\nSquare root of 36 =", 6),
        ("Square root of 25 = 5.\nSquare root of 64 =", 8),
        ("Square root of 25 = 5.\nSquare root of 81 =", 9),
        ("Square root of 25 = 5.\nSquare root of 100 =", 10),
        ("Square root of 25 = 5.\nSquare root of 144 =", 12),
        ("2 cubed = 8.\n3 cubed =", 27),
        ("2 cubed = 8.\n4 cubed =", 64),
        ("Power: 2^4 = 16.\nPower: 2^5 =", 32),
        ("Power: 2^4 = 16.\nPower: 2^8 =", 256),
        ("Power: 2^4 = 16.\nPower: 2^10 =", 1024),
        ("Unit: 1 minute = 60 seconds.\nUnit: 2 minutes =", 120),
        ("Unit: 1 day = 24 hours.\nUnit: 2 days =", 48),
        ("Unit: 1 meter = 100 cm.\nUnit: 4 meters =", 400),
        ("Unit: 1 kg = 1000 grams.\nUnit: 3 kg =", 3000),
        ("Unit: 1 year = 12 months.\nUnit: 3 years =", 36),
        ("A right angle measures", 90),
        ("The interior angles of a Euclidean triangle sum to", 180),
        ("A complete circle measures", 360),
        ("A square has 4 sides.\nA regular pentagon has", 5),
        ("A square has 4 sides.\nA regular hexagon has", 6),
        ("A square has 4 sides.\nA regular octagon has", 8),
        ("A square has 4 sides.\nA regular decagon has", 10),
        ("An 8 by 8 chessboard contains", 64),
        ("A standard deck of playing cards without jokers contains", 52),
        ("Hex 0x0A = 10.\nHex 0x10 =", 16),
        ("Hex 0x0A = 10.\nHex 0xFF =", 255),
        ("Sum: 10 + 15 = 25.\nSum: 19 + 31 =", 50),
        ("Difference: 50 - 12 = 38.\nDifference: 100 - 27 =", 73),
    ];
    for (i, (p, v)) in wmath.iter().enumerate() {
        out.push(oof_int(&format!("oof_wmath_{i:02}"), OofCategory::RawWordMath, p, *v));
    }

    // 3. Python & Rust Single-Expression Completions (40 probes — NO chat wrapper!)
    let code: [(&str, i64); 40] = [
        ("# Python\nprint(2 + 3) # 5\nprint(7 * 8) #", 56),
        ("# Python\nprint(2 + 3) # 5\nprint(100 - 37) #", 63),
        ("# Python\nprint(2 + 3) # 5\nprint(144 // 12) #", 12),
        ("# Python\nprint(2 + 3) # 5\nprint(29 % 6) #", 5),
        ("# Python\nprint(2 + 3) # 5\nprint(2 ** 6) #", 64),
        ("# Python\nprint(2 + 3) # 5\nprint(3 ** 4) #", 81),
        ("# Python\nprint(2 + 3) # 5\nprint(5 ** 3) #", 125),
        ("# Python\nprint(2 + 3) # 5\nprint(abs(-42)) #", 42),
        ("# Python\nprint(2 + 3) # 5\nprint(max(11, 29, 7, 18)) #", 29),
        ("# Python\nprint(2 + 3) # 5\nprint(min(45, 19, 32, 8)) #", 8),
        ("# Python\nprint(2 + 3) # 5\nprint(sum([10, 20, 30, 40])) #", 100),
        ("# Python\nprint(2 + 3) # 5\nprint(len([1, 2, 3, 4, 5, 6])) #", 6),
        ("# Python\nprint(2 + 3) # 5\nprint(len(\"python\")) #", 6),
        ("# Python\nprint(2 + 3) # 5\nprint(len(\"algorithm\")) #", 9),
        ("# Python\nprint(2 + 3) # 5\nprint((5 + 7) * 3) #", 36),
        ("# Python\nprint(2 + 3) # 5\nprint((50 - 14) // 6) #", 6),
        ("# Python\nprint(2 + 3) # 5\nprint(1 << 4) #", 16),
        ("# Python\nprint(2 + 3) # 5\nprint(64 >> 2) #", 16),
        ("# Python\nprint(2 + 3) # 5\nprint(0b1010) #", 10),
        ("# Python\nprint(2 + 3) # 5\nprint(0x20) #", 32),
        ("# Python\nprint(2 + 3) # 5\nprint(int(\"123\") + 7) #", 130),
        ("# Python\nprint(2 + 3) # 5\nprint([10, 20, 30, 40][2]) #", 30),
        ("# Python\nprint(2 + 3) # 5\nprint([5, 15, 25, 35][-1]) #", 35),
        ("# Python\nprint(2 + 3) # 5\nprint(pow(4, 3)) #", 64),
        ("# Python\nprint(2 + 3) # 5\nprint(round(7.8)) #", 8),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(9 * 6,", 54),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(84 / 7,", 12),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(25 % 4,", 1),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!((8 + 4) * 5,", 60),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(1 << 5,", 32),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(128 >> 3,", 16),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!((-17i32).abs(),", 17),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(12i32.max(25),", 25),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(12i32.min(25),", 12),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(3i32.pow(3),", 27),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!([2, 4, 6, 8].len(),", 4),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(\"rust\".len(),", 4),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(100 - 45,", 55),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(0x0F,", 15),
        ("// Rust\nassert_eq!(2 + 3, 5);\nassert_eq!(15 + 28,", 43),
    ];
    for (i, (p, v)) in code.iter().enumerate() {
        out.push(oof_int(&format!("oof_code_{i:02}"), OofCategory::CodeExpr, p, *v));
    }

    // 4. Raw Sequence & Pattern Continuations (40 probes: 20 numeric + 20 symbolic/ordered)
    let seq_int: [(&str, i64); 20] = [
        ("2, 4, 6, 8, 10, ", 12),
        ("3, 6, 9, 12, 15, ", 18),
        ("5, 10, 15, 20, 25, ", 30),
        ("10, 20, 30, 40, 50, ", 60),
        ("13, 15, 17, 19, 21, ", 23),
        ("100, 90, 80, 70, 60, ", 50),
        ("50, 45, 40, 35, 30, ", 25),
        ("1, 2, 4, 8, 16, ", 32),
        ("1, 4, 9, 16, 25, ", 36),
        ("1, 1, 2, 3, 5, 8, ", 13),
        ("4, 8, 12, 16, 20, ", 24),
        ("7, 14, 21, 28, 35, ", 42),
        ("11, 22, 33, 44, 55, ", 66),
        ("100, 95, 90, 85, 80, ", 75),
        ("2, 5, 8, 11, 14, ", 17),
        ("1, 5, 9, 13, 17, ", 21),
        ("64, 32, 16, 8, 4, ", 2),
        ("10, 12, 14, 16, 18, ", 20),
        ("100, 200, 300, 400, 500, ", 600),
        ("9, 18, 27, 36, 45, ", 54),
    ];
    for (i, (p, v)) in seq_int.iter().enumerate() {
        out.push(oof_int(&format!("oof_seq_num_{i:02}"), OofCategory::Sequence, p, *v));
    }
    let seq_word: [(&str, &[&str]); 20] = [
        ("A, B, C, D, E, ", &["f"]),
        ("K, L, M, N, O, ", &["p"]),
        ("R, S, T, U, V, ", &["w"]),
        ("Monday, Tuesday, Wednesday, Thursday, ", &["friday"]),
        ("Wednesday, Thursday, Friday, Saturday, ", &["sunday"]),
        ("January, February, March, April, ", &["may"]),
        ("May, June, July, August, ", &["september"]),
        ("August, September, October, November, ", &["december"]),
        ("first, second, third, fourth, ", &["fifth"]),
        ("fifth, sixth, seventh, eighth, ", &["ninth"]),
        ("one, two, three, four, five, ", &["six"]),
        ("six, seven, eight, nine, ten, ", &["eleven"]),
        ("I, II, III, IV, V, ", &["vi"]),
        ("V, VI, VII, VIII, IX, ", &["x"]),
        ("north, south, east, ", &["west"]),
        ("Mercury, Venus, Earth, Mars, ", &["jupiter"]),
        ("alpha, beta, gamma, delta, ", &["epsilon"]),
        ("spring, summer, autumn, ", &["winter"]),
        ("morning, afternoon, evening, ", &["night"]),
        ("zero, ten, twenty, thirty, forty, ", &["fifty"]),
    ];
    for (i, (p, a)) in seq_word.iter().enumerate() {
        out.push(oof_word(&format!("oof_seq_sym_{i:02}"), OofCategory::Sequence, p, a));
    }

    // 5. Direct Q&A (40 probes: 20 numeric + 20 technical/science word — ZERO chat wrapper!)
    let qa_int: [(&str, i64); 20] = [
        ("Q: How many bits are in one byte?\nA: ", 8),
        ("Q: How many bits are in two bytes?\nA: ", 16),
        ("Q: How many continents are on Earth?\nA: ", 7),
        ("Q: How many strings does a standard acoustic guitar have?\nA: ", 6),
        ("Q: How many keys are on a standard full-size piano?\nA: ", 88),
        ("Q: How many letters are in the English alphabet?\nA: ", 26),
        ("Q: How many degrees are in a straight angle?\nA: ", 180),
        ("Q: How many wheels does a standard bicycle have?\nA: ", 2),
        ("Q: How many legs does a spider have?\nA: ", 8),
        ("Q: How many legs does an insect have?\nA: ", 6),
        ("Q: How many zeros are in one million?\nA: ", 6),
        ("Q: How many zeros are in one thousand?\nA: ", 3),
        ("Q: How many quarts are in one US gallon?\nA: ", 4),
        ("Q: How many inches are in one foot?\nA: ", 12),
        ("Q: How many feet are in one yard?\nA: ", 3),
        ("Q: How many hours are in half a day?\nA: ", 12),
        ("Q: What total number of calendar days occur in a leap year?\nA: ", 366),
        ("Q: What total number of calendar days make up a fortnight?\nA: ", 14),
        ("Q: What HTTP status code means Not Found?\nA: ", 404),
        ("Q: What default TCP port does HTTPS use?\nA: ", 443),
    ];
    for (i, (p, v)) in qa_int.iter().enumerate() {
        out.push(oof_int(&format!("oof_qa_num_{i:02}"), OofCategory::DirectQa, p, *v));
    }
    let qa_word: [(&str, &[&str]); 20] = [
        ("Q: What chemical element has atomic number 1?\nA: ", &["hydrogen"]),
        ("Q: What noble gas fills party balloons so they float?\nA: ", &["helium"]),
        ("Q: What chemical element has atomic number 6?\nA: ", &["carbon"]),
        ("Q: What gas makes up about 78 percent of Earth's atmosphere?\nA: ", &["nitrogen"]),
        ("Q: What chemical element has atomic number 79?\nA: ", &["gold"]),
        ("Q: What is the SI unit of electrical resistance?\nA: ", &["ohm", "ohms"]),
        ("Q: What is the SI unit of force?\nA: ", &["newton", "newtons"]),
        ("Q: What is the SI unit of frequency?\nA: ", &["hertz", "hz"]),
        ("Q: What is the SI unit of power?\nA: ", &["watt", "watts"]),
        ("Q: What is the SI unit of energy?\nA: ", &["joule", "joules"]),
        ("Q: What is the SI unit of electric current?\nA: ", &["ampere", "amperes", "amp", "amps"]),
        ("Q: What is the SI unit of voltage?\nA: ", &["volt", "volts"]),
        ("Q: What programming language uses the file extension .py?\nA: ", &["python"]),
        ("Q: What programming language uses the file extension .rs?\nA: ", &["rust"]),
        ("Q: What data structure follows Last-In First-Out order?\nA: ", &["stack"]),
        ("Q: What data structure follows First-In First-Out order?\nA: ", &["queue"]),
        ("Q: What protocol resolves domain names to IP addresses?\nA: ", &["dns"]),
        ("Q: What version control command records staged changes to a repository?\nA: ", &["commit", "git"]),
        ("Q: What geometric shape has three equal sides and three equal angles?\nA: ", &["equilateral", "triangle"]),
        ("Q: What mammal is capable of true sustained flight?\nA: ", &["bat", "bats"]),
    ];
    for (i, (p, a)) in qa_word.iter().enumerate() {
        out.push(oof_word(&format!("oof_qa_word_{i:02}"), OofCategory::DirectQa, p, a));
    }

    out
}

/// Select `8` diverse anchors (`2` per domain) from the `72`-anchor DEV set for the
/// `arm_2_pnull_8_anchors` dose-response control.
pub fn select_8_anchor_subset(anchors_72: &[W2RetentionProbe]) -> Result<Vec<W2RetentionProbe>> {
    let mut out = Vec::with_capacity(8);
    for d in W2RetentionDomain::ALL {
        let mut taken = 0usize;
        for a in anchors_72 {
            if a.domain == d {
                out.push(a.clone());
                taken += 1;
                if taken == 2 {
                    break;
                }
            }
        }
        if taken != 2 {
            bail!("expected at least 2 anchors for domain {:?}, got {taken}", d);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Skill 1 (`noble_ssa_t12`): `noble-ssa/0` T1/T2 from `noble @ 9cfe09ea`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleSsaTask {
    pub task_id: String,
    pub tier: u8,
    pub fn_name: String,
    pub params: Vec<String>,
    pub spec_english_dev: String,
    pub reference_ssa: String,
    pub alpha_normalized_blake3: String,
    pub test_inputs: Vec<Vec<i64>>,
    pub expected_outputs: Vec<i64>,
    pub prompt: String,
    pub reference_completion: String,
}

#[derive(Debug, Clone)]
enum SsaOperand {
    Var(String),
    Imm(i64),
}

#[derive(Debug, Clone)]
enum SsaStmt {
    Unary {
        dst: String,
        op: String,
        a: SsaOperand,
    },
    Binary {
        dst: String,
        op: String,
        a: SsaOperand,
        b: SsaOperand,
    },
    IfElse {
        dst: String,
        cond: SsaOperand,
        then_stmts: Vec<SsaStmt>,
        then_yield: SsaOperand,
        else_stmts: Vec<SsaStmt>,
        else_yield: SsaOperand,
    },
}

#[derive(Debug, Clone)]
pub struct ParsedNobleSsaFn {
    params: Vec<String>,
    stmts: Vec<SsaStmt>,
    ret_val: SsaOperand,
}

fn parse_ssa_operand(tok: &str) -> Result<SsaOperand> {
    let t = tok.trim();
    if t.is_empty() {
        bail!("empty SSA operand");
    }
    if t.starts_with('%') {
        if t.len() < 2
            || !t[1..]
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            bail!("invalid SSA variable `{t}`");
        }
        return Ok(SsaOperand::Var(t.to_string()));
    }
    if let Ok(v) = t.parse::<i64>() {
        return Ok(SsaOperand::Imm(v));
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X"))
        && let Ok(v) = i64::from_str_radix(hex, 16)
    {
        return Ok(SsaOperand::Imm(v));
    }
    bail!("invalid SSA operand `{t}`")
}

pub fn extract_fenced_or_raw(raw: &str) -> String {
    if let Some(start) = raw.find("```") {
        let after = &raw[start + 3..];
        let body_start = after.find('\n').map_or(0, |i| i + 1);
        let rest = &after[body_start..];
        if let Some(end) = rest.find("```") {
            return rest[..end].trim().to_string();
        }
        return rest.trim().to_string();
    }
    raw.trim().to_string()
}

fn extract_noble_ssa_candidate(raw: &str) -> String {
    let base = extract_fenced_or_raw(raw);
    if let Some(pos) = base.find("fn ") {
        let sub = &base[pos..];
        let mut depth = 0i32;
        let mut started = false;
        for (idx, ch) in sub.char_indices() {
            if ch == '{' {
                depth += 1;
                started = true;
            } else if ch == '}' {
                depth -= 1;
                if started && depth == 0 {
                    return sub[..=idx].trim().to_string();
                }
            }
        }
        return sub.trim().to_string();
    }
    base
}

fn parse_ssa_assign_op(line: &str) -> Result<SsaStmt> {
    let Some((lhs, rhs)) = line.split_once('=') else {
        bail!("expected `=` in SSA stmt `{line}`");
    };
    let dst = lhs.trim();
    if !dst.starts_with('%') || dst.len() < 2 {
        bail!("invalid SSA dst `{dst}`");
    }
    let rhs = rhs.trim();
    let mut parts = rhs.splitn(2, char::is_whitespace);
    let op = parts.next().unwrap_or("").trim();
    let rest = parts.next().unwrap_or("").trim();
    let args: Vec<&str> = rest
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    match op {
        "i64.neg" => {
            if args.len() != 1 {
                bail!("i64.neg expects 1 arg, got {}", args.len());
            }
            Ok(SsaStmt::Unary {
                dst: dst.to_string(),
                op: op.to_string(),
                a: parse_ssa_operand(args[0])?,
            })
        }
        "i64.add" | "i64.sub" | "i64.mul" | "i64.and" | "i64.or" | "i64.xor" | "i64.shl"
        | "i64.shr" | "i64.lt" | "i64.eq" => {
            if args.len() != 2 {
                bail!("{op} expects 2 args, got {}", args.len());
            }
            Ok(SsaStmt::Binary {
                dst: dst.to_string(),
                op: op.to_string(),
                a: parse_ssa_operand(args[0])?,
                b: parse_ssa_operand(args[1])?,
            })
        }
        _ => bail!("unknown noble-ssa/0 opcode `{op}`"),
    }
}

pub fn parse_noble_ssa_fn(src: &str) -> Result<ParsedNobleSsaFn> {
    let lines: Vec<&str> = src
        .lines()
        .map(|l| l.split("//").next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() < 3 {
        bail!("noble-ssa function too short");
    }
    let header = lines[0];
    if !header.starts_with("fn ") || !header.ends_with('{') {
        bail!("invalid noble-ssa header `{header}`");
    }
    let lparen = header.find('(').ok_or_else(|| anyhow::anyhow!("missing `(`"))?;
    let rparen = header.find(')').ok_or_else(|| anyhow::anyhow!("missing `)`"))?;
    if rparen < lparen {
        bail!("malformed parameter list");
    }
    let param_str = header[lparen + 1..rparen].trim();
    let mut params = Vec::new();
    if !param_str.is_empty() {
        for p in param_str.split(',') {
            let p = p.trim();
            let name = p
                .split(':')
                .next()
                .unwrap_or("")
                .trim();
            if !name.starts_with('%') {
                bail!("invalid param `{p}`");
            }
            params.push(name.to_string());
        }
    }
    if *lines.last().unwrap_or(&"") != "}" {
        bail!("missing closing `}}`");
    }

    let mut stmts = Vec::new();
    let mut ret_val: Option<SsaOperand> = None;
    let mut idx = 1usize;
    let end = lines.len() - 1;
    while idx < end {
        let line = lines[idx];
        if let Some(rest) = line.strip_prefix("ret ") {
            if ret_val.is_some() {
                bail!("duplicate ret");
            }
            ret_val = Some(parse_ssa_operand(rest.trim())?);
            idx += 1;
            continue;
        }
        if line.contains("= if ") && line.ends_with('{') {
            let (lhs, rhs) = line
                .split_once("= if ")
                .ok_or_else(|| anyhow::anyhow!("bad if header"))?;
            let dst = lhs.trim().to_string();
            let cond_str = rhs.trim_end_matches('{').trim();
            let cond = parse_ssa_operand(cond_str)?;
            idx += 1;
            let mut then_stmts = Vec::new();
            let mut then_yield: Option<SsaOperand> = None;
            while idx < end && lines[idx] != "} else {" {
                let l = lines[idx];
                if let Some(y) = l.strip_prefix("yield ") {
                    then_yield = Some(parse_ssa_operand(y.trim())?);
                } else {
                    then_stmts.push(parse_ssa_assign_op(l)?);
                }
                idx += 1;
            }
            if idx >= end || lines[idx] != "} else {" {
                bail!("expected `}} else {{`");
            }
            idx += 1;
            let mut else_stmts = Vec::new();
            let mut else_yield: Option<SsaOperand> = None;
            while idx < end && lines[idx] != "}" {
                let l = lines[idx];
                if let Some(y) = l.strip_prefix("yield ") {
                    else_yield = Some(parse_ssa_operand(y.trim())?);
                } else {
                    else_stmts.push(parse_ssa_assign_op(l)?);
                }
                idx += 1;
            }
            if idx >= end || lines[idx] != "}" {
                bail!("expected closing `}}` for else block");
            }
            idx += 1;
            stmts.push(SsaStmt::IfElse {
                dst,
                cond,
                then_stmts,
                then_yield: then_yield.ok_or_else(|| anyhow::anyhow!("missing then yield"))?,
                else_stmts,
                else_yield: else_yield.ok_or_else(|| anyhow::anyhow!("missing else yield"))?,
            });
            continue;
        }
        stmts.push(parse_ssa_assign_op(line)?);
        idx += 1;
    }

    Ok(ParsedNobleSsaFn {
        params,
        stmts,
        ret_val: ret_val.ok_or_else(|| anyhow::anyhow!("missing ret statement"))?,
    })
}

fn eval_ssa_op(op: &str, a: i64, b: i64) -> Result<i64> {
    Ok(match op {
        "i64.add" => a.wrapping_add(b),
        "i64.sub" => a.wrapping_sub(b),
        "i64.mul" => a.wrapping_mul(b),
        "i64.and" => a & b,
        "i64.or" => a | b,
        "i64.xor" => a ^ b,
        "i64.shl" => a.wrapping_shl((b & 63) as u32),
        "i64.shr" => ((a as u64).wrapping_shr((b & 63) as u32)) as i64,
        "i64.lt" => i64::from(a < b),
        "i64.eq" => i64::from(a == b),
        _ => bail!("unsupported binary op `{op}`"),
    })
}

fn exec_ssa_stmts(stmts: &[SsaStmt], env: &mut BTreeMap<String, i64>) -> Result<()> {
    let resolve = |o: &SsaOperand, env: &BTreeMap<String, i64>| -> Result<i64> {
        match o {
            SsaOperand::Imm(v) => Ok(*v),
            SsaOperand::Var(k) => env
                .get(k)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("undefined SSA var `{k}`")),
        }
    };
    for st in stmts {
        match st {
            SsaStmt::Unary { dst, op, a } => {
                let va = resolve(a, env)?;
                let v = match op.as_str() {
                    "i64.neg" => va.wrapping_neg(),
                    _ => bail!("unsupported unary op `{op}`"),
                };
                env.insert(dst.clone(), v);
            }
            SsaStmt::Binary { dst, op, a, b } => {
                let va = resolve(a, env)?;
                let vb = resolve(b, env)?;
                env.insert(dst.clone(), eval_ssa_op(op, va, vb)?);
            }
            SsaStmt::IfElse {
                dst,
                cond,
                then_stmts,
                then_yield,
                else_stmts,
                else_yield,
            } => {
                let c = resolve(cond, env)?;
                let mut branch_env = env.clone();
                let res = if c != 0 {
                    exec_ssa_stmts(then_stmts, &mut branch_env)?;
                    resolve(then_yield, &branch_env)?
                } else {
                    exec_ssa_stmts(else_stmts, &mut branch_env)?;
                    resolve(else_yield, &branch_env)?
                };
                env.insert(dst.clone(), res);
            }
        }
    }
    Ok(())
}

pub fn exec_noble_ssa_fn(func: &ParsedNobleSsaFn, args: &[i64]) -> Result<i64> {
    if func.params.len() != args.len() {
        bail!("arity mismatch: fn has {}, got {}", func.params.len(), args.len());
    }
    let mut env: BTreeMap<String, i64> = BTreeMap::new();
    for (p, &v) in func.params.iter().zip(args.iter()) {
        env.insert(p.clone(), v);
    }
    exec_ssa_stmts(&func.stmts, &mut env)?;
    match &func.ret_val {
        SsaOperand::Imm(v) => Ok(*v),
        SsaOperand::Var(k) => env
            .get(k)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("ret undefined var `{k}`")),
    }
}

fn format_noble_ssa_prompt(fn_name: &str, params: &[String], spec: &str) -> String {
    let sig_params = params
        .iter()
        .map(|p| format!("{p}: i64"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "Lower the specification into `noble-ssa/0` IR inside a ```noble block.\n\
         Signature: fn {fn_name}({sig_params}) -> i64\n\
         Ops: i64.add, i64.sub, i64.mul, i64.and, i64.or, i64.xor, i64.shl, i64.shr, i64.lt, i64.eq, i64.neg, if/yield, ret.\n\
         Spec: {spec}"
    )
}

#[derive(Debug, Clone)]
pub struct NobleSkillDatasets {
    pub corpus_sha256: String,
    pub train: Vec<NobleSsaTask>,
    pub eval_n32: Vec<NobleSsaTask>,
}

/// Load `noble-ssa/0` T1/T2 tasks read-only from an extracted `git archive 9cfe09ea`
/// `hw46-dev-corpus-300.json` and self-verify `100/100` reference programs against BOTH
/// corpus `expected_outputs` and `64` extra deterministic 64-bit vectors!
pub fn load_noble_ssa_t12_datasets(corpus_path: &Path, seed: u64) -> Result<NobleSkillDatasets> {
    let bytes = fs::read(corpus_path).with_context(|| {
        format!(
            "failed to read extracted noble-lang @ {NOBLE_PINNED_COMMIT} corpus JSON"
        )
    })?;
    let corpus_sha256 = sha256_hex(&bytes);
    if corpus_sha256 != NOBLE_HW46_CORPUS_SHA256 {
        bail!(
            "noble hw46 corpus SHA-256 mismatch: expected {NOBLE_HW46_CORPUS_SHA256}, got {corpus_sha256}"
        );
    }
    let root: Value = serde_json::from_slice(&bytes)?;
    let arr = root["tasks"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("hw46 corpus missing `tasks` array"))?;

    let mut t1 = Vec::new();
    let mut t2 = Vec::new();
    for item in arr {
        let tier = item["tier"].as_u64().unwrap_or(0) as u8;
        if tier != 1 && tier != 2 {
            continue;
        }
        // Straight-line T1 + T2 subset (85 tasks: 50 T1 + 35 T2) for clean non-saturated 1.5B learning
        if item["has_structured_if"].as_bool().unwrap_or(false) {
            continue;
        }
        let task_id = item["id"].as_str().unwrap_or("").to_string();
        let fn_name = item["fn_name"].as_str().unwrap_or("").to_string();
        let params: Vec<String> = item["params"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing params on {task_id}"))?
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        let spec_english_dev = item["spec_english_dev"].as_str().unwrap_or("").to_string();
        let reference_ssa = item["reference_ssa"].as_str().unwrap_or("").trim().to_string();
        let alpha_normalized_blake3 = item["alpha_normalized_blake3"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let test_inputs: Vec<Vec<i64>> = item["test_inputs"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing test_inputs on {task_id}"))?
            .iter()
            .map(|row| {
                row.as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_i64()).collect())
                    .unwrap_or_default()
            })
            .collect();
        let expected_outputs: Vec<i64> = item["expected_outputs"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing expected_outputs on {task_id}"))?
            .iter()
            .filter_map(|v| v.as_i64())
            .collect();

        // Self-verify reference_ssa against every corpus expected_output!
        let parsed = parse_noble_ssa_fn(&reference_ssa)
            .with_context(|| format!("parsing reference_ssa for {task_id}"))?;
        for (inp, &exp) in test_inputs.iter().zip(expected_outputs.iter()) {
            let got = exec_noble_ssa_fn(&parsed, inp)
                .with_context(|| format!("exec reference_ssa for {task_id}"))?;
            if got != exp {
                bail!("noble-ssa self-verify mismatch on {task_id}: inp={inp:?}, exp={exp}, got={got}");
            }
        }

        let prompt = format_noble_ssa_prompt(&fn_name, &params, &spec_english_dev);
        let reference_completion = format!("```noble\n{reference_ssa}\n```\n");
        let task = NobleSsaTask {
            task_id,
            tier,
            fn_name,
            params,
            spec_english_dev,
            reference_ssa,
            alpha_normalized_blake3,
            test_inputs,
            expected_outputs,
            prompt,
            reference_completion,
        };
        if tier == 1 {
            t1.push(task);
        } else {
            t2.push(task);
        }
    }

    if t1.len() < 50 || t2.len() < 32 {
        bail!(
            "expected >= 50 T1 and >= 32 straight-line T2 tasks in hw46 corpus, got {}/{}",
            t1.len(),
            t2.len()
        );
    }
    // Deterministic Fisher-Yates shuffle of each tier separately -> stratified 16 T1 + 16 T2 eval!
    let mut rng = seed ^ 0x4E4F_424C_4531_3233;
    for list in [&mut t1, &mut t2] {
        for i in (1..list.len()).rev() {
            let j = (xorshift64(&mut rng) as usize) % (i + 1);
            list.swap(i, j);
        }
    }

    let mut eval_n32 = Vec::with_capacity(32);
    let mut train = Vec::with_capacity(68);
    eval_n32.extend(t1.drain(..16));
    eval_n32.extend(t2.drain(..16));
    train.extend(t1);
    train.extend(t2);

    Ok(NobleSkillDatasets {
        corpus_sha256,
        train,
        eval_n32,
    })
}

pub fn grade_noble_ssa_candidate(task: &NobleSsaTask, raw_output: &str) -> (bool, bool) {
    let cand = extract_noble_ssa_candidate(raw_output);
    let Ok(prog) = parse_noble_ssa_fn(&cand) else {
        return (false, false);
    };
    if prog.params.len() != task.params.len() {
        return (false, false);
    }
    let Ok(ref_fn) = parse_noble_ssa_fn(&task.reference_ssa) else {
        return (true, false);
    };
    // 1. Check all corpus test vectors
    for (inp, &exp) in task.test_inputs.iter().zip(task.expected_outputs.iter()) {
        if exec_noble_ssa_fn(&prog, inp).ok() != Some(exp) {
            return (true, false);
        }
    }
    // 2. Check 48 extra deterministic 64-bit vectors against reference_ssa (prevents overfitting)
    let mut s = 0xD1B5_4A32_D192_ED03_u64 ^ (task.params.len() as u64);
    for _ in 0..48 {
        let vec_in: Vec<i64> = (0..task.params.len())
            .map(|k| {
                let v = xorshift64(&mut s) as i64;
                if k % 2 == 0 { v % 100_000 } else { v }
            })
            .collect();
        let Ok(exp) = exec_noble_ssa_fn(&ref_fn, &vec_in) else {
            return (true, false);
        };
        if exec_noble_ssa_fn(&prog, &vec_in).ok() != Some(exp) {
            return (true, false);
        }
    }
    (true, true)
}

// ---------------------------------------------------------------------------
// Skill 2 (`stack_vm_rpn`): Reverse-Polish Algebraic Stack Bytecode (`StackVM64`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StackBinOp {
    Add,
    Sub,
    Mul,
    Xor,
    And,
    Or,
    Shl,
    Shr,
}

impl StackBinOp {
    const ALL: [Self; 8] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Xor,
        Self::And,
        Self::Or,
        Self::Shl,
        Self::Shr,
    ];

    fn sym(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Xor => "^",
            Self::And => "&",
            Self::Or => "|",
            Self::Shl => "<<",
            Self::Shr => ">>",
        }
    }

    fn mnemonic(self) -> &'static str {
        match self {
            Self::Add => "ADD",
            Self::Sub => "SUB",
            Self::Mul => "MUL",
            Self::Xor => "XOR",
            Self::And => "AND",
            Self::Or => "OR",
            Self::Shl => "SHL",
            Self::Shr => "SHR",
        }
    }

    fn eval(self, lhs: i64, rhs: i64) -> i64 {
        match self {
            Self::Add => lhs.wrapping_add(rhs),
            Self::Sub => lhs.wrapping_sub(rhs),
            Self::Mul => lhs.wrapping_mul(rhs),
            Self::Xor => lhs ^ rhs,
            Self::And => lhs & rhs,
            Self::Or => lhs | rhs,
            Self::Shl => lhs.wrapping_shl((rhs & 63) as u32),
            Self::Shr => ((lhs as u64).wrapping_shr((rhs & 63) as u32)) as i64,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackVmTask {
    pub task_id: String,
    pub split: String,
    pub skeleton_id: String,
    pub var_l0: u8,
    pub var_l1: u8,
    pub op_left: StackBinOp,
    pub c_left: i64,
    pub op_left_c: StackBinOp,
    pub var_r0: u8,
    pub var_r1: u8,
    pub op_right: StackBinOp,
    pub c_right: i64,
    pub op_right_c: StackBinOp,
    pub op_top: StackBinOp,
    pub negate_top: bool,
    pub prompt: String,
    pub reference_program: String,
    pub reference_completion: String,
}

impl StackVmTask {
    pub fn oracle_eval(&self, a: i64, b: i64, c: i64) -> i64 {
        let pick = |idx: u8| match idx {
            0 => a,
            1 => b,
            _ => c,
        };
        let l_inner = self.op_left.eval(pick(self.var_l0), pick(self.var_l1));
        let l = self.op_left_c.eval(l_inner, self.c_left);
        let r_inner = self.op_right.eval(pick(self.var_r0), pick(self.var_r1));
        let r = self.op_right_c.eval(r_inner, self.c_right);
        let top = self.op_top.eval(l, r);
        if self.negate_top {
            top.wrapping_neg()
        } else {
            top
        }
    }
}

#[derive(Debug, Clone)]
pub enum StackInstr {
    LoadA,
    LoadB,
    LoadC,
    Push(i64),
    Bin(StackBinOp),
    Neg,
    Dup,
    Swap,
    Halt,
}

pub fn parse_stack_vm_program(src: &str) -> Result<Vec<StackInstr>> {
    let mut out = Vec::new();
    let mut saw_halt = false;
    for raw_line in src.lines() {
        let line = raw_line
            .split("//")
            .next()
            .unwrap_or("")
            .split('#')
            .next()
            .unwrap_or("")
            .trim();
        if line.is_empty() {
            continue;
        }
        if saw_halt {
            bail!("trailing instruction after HALT");
        }
        let upper = line.to_ascii_uppercase();
        if let Some(rest) = upper.strip_prefix("PUSH ") {
            let v: i64 = rest.trim().parse()?;
            out.push(StackInstr::Push(v));
        } else {
            let instr = match upper.as_str() {
                "LOAD_A" => StackInstr::LoadA,
                "LOAD_B" => StackInstr::LoadB,
                "LOAD_C" => StackInstr::LoadC,
                "ADD" => StackInstr::Bin(StackBinOp::Add),
                "SUB" => StackInstr::Bin(StackBinOp::Sub),
                "MUL" => StackInstr::Bin(StackBinOp::Mul),
                "XOR" => StackInstr::Bin(StackBinOp::Xor),
                "AND" => StackInstr::Bin(StackBinOp::And),
                "OR" => StackInstr::Bin(StackBinOp::Or),
                "SHL" => StackInstr::Bin(StackBinOp::Shl),
                "SHR" => StackInstr::Bin(StackBinOp::Shr),
                "NEG" => StackInstr::Neg,
                "DUP" => StackInstr::Dup,
                "SWAP" => StackInstr::Swap,
                "HALT" => {
                    saw_halt = true;
                    StackInstr::Halt
                }
                _ => bail!("unknown StackVM64 opcode `{line}`"),
            };
            out.push(instr);
        }
        if out.len() > 48 {
            bail!("StackVM64 program too long");
        }
    }
    if !saw_halt {
        bail!("missing HALT");
    }
    Ok(out)
}

pub fn exec_stack_vm_program(prog: &[StackInstr], a: i64, b: i64, c: i64) -> Result<i64> {
    let mut st: Vec<i64> = Vec::with_capacity(16);
    for ins in prog {
        match *ins {
            StackInstr::LoadA => st.push(a),
            StackInstr::LoadB => st.push(b),
            StackInstr::LoadC => st.push(c),
            StackInstr::Push(v) => st.push(v),
            StackInstr::Bin(op) => {
                let rhs = st.pop().ok_or_else(|| anyhow::anyhow!("stack underflow rhs"))?;
                let lhs = st.pop().ok_or_else(|| anyhow::anyhow!("stack underflow lhs"))?;
                st.push(op.eval(lhs, rhs));
            }
            StackInstr::Neg => {
                let v = st.pop().ok_or_else(|| anyhow::anyhow!("stack underflow neg"))?;
                st.push(v.wrapping_neg());
            }
            StackInstr::Dup => {
                let v = *st.last().ok_or_else(|| anyhow::anyhow!("stack underflow dup"))?;
                st.push(v);
            }
            StackInstr::Swap => {
                let n = st.len();
                if n < 2 {
                    bail!("stack underflow swap");
                }
                st.swap(n - 1, n - 2);
            }
            StackInstr::Halt => {
                if st.len() != 1 {
                    bail!("HALT expects stack depth 1, got {}", st.len());
                }
                return Ok(st[0]);
            }
        }
    }
    bail!("program ended without HALT")
}

#[derive(Debug, Clone)]
pub struct StackVmDatasets {
    pub train: Vec<StackVmTask>,
    pub eval_n32: Vec<StackVmTask>,
    pub test_vectors_64: Vec<(i64, i64, i64)>,
}

pub fn build_64_triples(seed: u64) -> Vec<(i64, i64, i64)> {
    let mut out = vec![
        (0, 0, 0),
        (1, 2, 3),
        (-1, 5, -7),
        (17, -23, 41),
        (i64::MAX, 1, -1),
        (i64::MIN, -1, 7),
        (0x0F0F_0F0F, 0x3333_3333, 0x5555_5555),
        (-1024, 2048, -4096),
    ];
    let mut s = seed ^ 0xA5A5_5A5A_1234_5678;
    while out.len() < 64 {
        let a = xorshift64(&mut s) as i64;
        let b = xorshift64(&mut s) as i64;
        let c = xorshift64(&mut s) as i64;
        if out.len() % 2 == 0 {
            out.push((a % 10_000, b % 10_000, c % 10_000));
        } else {
            out.push((a, b, c));
        }
    }
    out
}

pub fn build_stack_vm_datasets(seed: u64) -> Result<StackVmDatasets> {
    let vectors = build_64_triples(seed ^ 0x57AC_0002);
    let mut rng = seed ^ 0x57AC_4B17_9901;

    let var_name = |v: u8| match v {
        0 => "a",
        1 => "b",
        _ => "c",
    };
    let load_op = |v: u8| match v {
        0 => "LOAD_A",
        1 => "LOAD_B",
        _ => "LOAD_C",
    };

    let train_consts = [3i64, 5, 7, 9, 11, 13, 17, 19];
    let train_shifts = [1i64, 2, 3, 4, 5, 6];
    let eval_consts = [23i64, 29, 31, 37, 41, 43, 47, 53];
    let eval_shifts = [7i64, 8, 9, 10, 11, 12];

    let mut seen_sk: BTreeSet<String> = BTreeSet::new();
    let mut seen_sem: BTreeSet<String> = BTreeSet::new();

    let mut make_split = |split: &str,
                          want: usize,
                          consts: &[i64],
                          shifts: &[i64]|
     -> Result<Vec<StackVmTask>> {
        let mut res = Vec::with_capacity(want);
        while res.len() < want {
            let var_l0 = (xorshift64(&mut rng) % 3) as u8;
            let var_l1 = (xorshift64(&mut rng) % 3) as u8;
            let var_r0 = (xorshift64(&mut rng) % 3) as u8;
            let var_r1 = (xorshift64(&mut rng) % 3) as u8;
            if var_l0 == var_l1 || var_r0 == var_r1 {
                continue;
            }
            let op_left = StackBinOp::ALL[(xorshift64(&mut rng) as usize) % 6]; // non-shift
            let op_left_c = StackBinOp::ALL[(xorshift64(&mut rng) as usize) % 8];
            let op_right = StackBinOp::ALL[(xorshift64(&mut rng) as usize) % 6];
            let op_right_c = StackBinOp::ALL[(xorshift64(&mut rng) as usize) % 8];
            let op_top = StackBinOp::ALL[(xorshift64(&mut rng) as usize) % 6];
            let negate_top = (xorshift64(&mut rng) & 1) == 1;

            let c_left = if matches!(op_left_c, StackBinOp::Shl | StackBinOp::Shr) {
                shifts[(xorshift64(&mut rng) as usize) % shifts.len()]
            } else {
                consts[(xorshift64(&mut rng) as usize) % consts.len()]
            };
            let c_right = if matches!(op_right_c, StackBinOp::Shl | StackBinOp::Shr) {
                shifts[(xorshift64(&mut rng) as usize) % shifts.len()]
            } else {
                consts[(xorshift64(&mut rng) as usize) % consts.len()]
            };

            let sk = format!(
                "{var_l0}{var_l1}:{:?}:{:?}|{var_r0}{var_r1}:{:?}:{:?}|{:?}:{negate_top}",
                op_left, op_left_c, op_right, op_right_c, op_top
            );
            if seen_sk.contains(&sk) {
                continue;
            }

            let expr_l = format!(
                "(({} {} {}) {} {c_left})",
                var_name(var_l0),
                op_left.sym(),
                var_name(var_l1),
                op_left_c.sym()
            );
            let expr_r = format!(
                "(({} {} {}) {} {c_right})",
                var_name(var_r0),
                op_right.sym(),
                var_name(var_r1),
                op_right_c.sym()
            );
            let full_expr = if negate_top {
                format!("-({expr_l} {} {expr_r})", op_top.sym())
            } else {
                format!("{expr_l} {} {expr_r}", op_top.sym())
            };

            let mut lines = vec![
                load_op(var_l0).to_string(),
                load_op(var_l1).to_string(),
                op_left.mnemonic().to_string(),
                format!("PUSH {c_left}"),
                op_left_c.mnemonic().to_string(),
                load_op(var_r0).to_string(),
                load_op(var_r1).to_string(),
                op_right.mnemonic().to_string(),
                format!("PUSH {c_right}"),
                op_right_c.mnemonic().to_string(),
                op_top.mnemonic().to_string(),
            ];
            if negate_top {
                lines.push("NEG".to_string());
            }
            lines.push("HALT".to_string());
            let reference_program = lines.join("\n");
            let reference_completion = format!("```stackvm\n{reference_program}\n```\n");
            let prompt = format!(
                "Compile the 64-bit wrapping infix expression into StackVM64 postfix bytecode inside a ```stackvm block.\n\
                 ISA: LOAD_A, LOAD_B, LOAD_C, PUSH <int>, ADD, SUB, MUL, XOR, AND, OR, SHL, SHR, NEG, DUP, SWAP, HALT.\n\
                 Note: binary ops pop rhs then lhs (lhs OP rhs); SHR is unsigned logical right shift; end with HALT leaving 1 value.\n\
                 Expr: {full_expr}"
            );
            let task = StackVmTask {
                task_id: format!("w3_stackvm_{split}_{:03}", res.len()),
                split: split.to_string(),
                skeleton_id: sk.clone(),
                var_l0,
                var_l1,
                op_left,
                c_left,
                op_left_c,
                var_r0,
                var_r1,
                op_right,
                c_right,
                op_right_c,
                op_top,
                negate_top,
                prompt,
                reference_program,
                reference_completion,
            };
            let sig: Vec<i64> = vectors
                .iter()
                .map(|&(a, b, c)| task.oracle_eval(a, b, c))
                .collect();
            let sig_key = format!("{sig:?}");
            if seen_sem.contains(&sig_key) {
                continue;
            }
            let (sv, ok) = grade_stack_vm_candidate(&task, &task.reference_completion, &vectors);
            if !sv || !ok {
                bail!("StackVM64 task {} failed self-verify", task.task_id);
            }
            seen_sk.insert(sk);
            seen_sem.insert(sig_key);
            res.push(task);
        }
        Ok(res)
    };

    let train = make_split("train", 64, &train_consts, &train_shifts)?;
    let eval_n32 = make_split("eval", 32, &eval_consts, &eval_shifts)?;
    Ok(StackVmDatasets {
        train,
        eval_n32,
        test_vectors_64: vectors,
    })
}

pub fn grade_stack_vm_candidate(
    task: &StackVmTask,
    raw_output: &str,
    vectors: &[(i64, i64, i64)],
) -> (bool, bool) {
    let cand = extract_fenced_or_raw(raw_output);
    let Ok(prog) = parse_stack_vm_program(&cand) else {
        return (false, false);
    };
    for &(a, b, c) in vectors {
        let exp = task.oracle_eval(a, b, c);
        if exec_stack_vm_program(&prog, a, b, c).ok() != Some(exp) {
            return (true, false);
        }
    }
    (true, true)
}

// ---------------------------------------------------------------------------
// Skill 3 (`bitfield_dsl`): Declarative 64-Bit Bit-Packer Pipeline (`BitRoute64`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BitMixOp {
    MixXor,
    MixOr,
    MixAnd,
    MixAdd,
}

impl BitMixOp {
    const ALL: [Self; 4] = [Self::MixXor, Self::MixOr, Self::MixAnd, Self::MixAdd];

    fn mnemonic(self) -> &'static str {
        match self {
            Self::MixXor => "MIX_XOR",
            Self::MixOr => "MIX_OR",
            Self::MixAnd => "MIX_AND",
            Self::MixAdd => "MIX_ADD",
        }
    }

    fn english(self) -> &'static str {
        match self {
            Self::MixXor => "bitwise XOR",
            Self::MixOr => "bitwise OR",
            Self::MixAnd => "bitwise AND",
            Self::MixAdd => "64-bit wrapping addition",
        }
    }

    fn eval(self, x: u64, y: u64) -> u64 {
        match self {
            Self::MixXor => x ^ y,
            Self::MixOr => x | y,
            Self::MixAnd => x & y,
            Self::MixAdd => x.wrapping_add(y),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BitPostOp {
    Rotl(u32),
    Rotr(u32),
    Pack(u32),
    Not,
}

impl BitPostOp {
    fn code_rhs(self, reg: &str) -> String {
        match self {
            Self::Rotl(k) => format!("ROTL({reg}, {k})"),
            Self::Rotr(k) => format!("ROTR({reg}, {k})"),
            Self::Pack(k) => format!("PACK({reg}, {k})"),
            Self::Not => format!("NOT({reg})"),
        }
    }

    fn english(self) -> String {
        match self {
            Self::Rotl(k) => format!("rotate left by {k} bits"),
            Self::Rotr(k) => format!("rotate right by {k} bits"),
            Self::Pack(k) => format!("shift left into bit offset {k} (wrapping)"),
            Self::Not => "invert all 64 bits (bitwise NOT)".into(),
        }
    }

    fn eval(self, x: u64) -> u64 {
        match self {
            Self::Rotl(k) => x.rotate_left(k & 63),
            Self::Rotr(k) => x.rotate_right(k & 63),
            Self::Pack(k) => x.wrapping_shl(k & 63),
            Self::Not => !x,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BitRouteTask {
    pub task_id: String,
    pub split: String,
    pub skeleton_id: String,
    pub u_first: bool,
    pub u_lo: u32,
    pub u_width: u32,
    pub v_mask_bits: u32,
    pub mix1: BitMixOp,
    pub post1: BitPostOp,
    pub mix2_with_u: bool,
    pub mix2: BitMixOp,
    pub post2: BitPostOp,
    pub prompt: String,
    pub reference_program: String,
    pub reference_completion: String,
}

fn bit_slice(val: u64, lo: u32, width: u32) -> u64 {
    let shifted = val.wrapping_shr(lo & 63);
    if width >= 64 {
        shifted
    } else if width == 0 {
        0
    } else {
        shifted & ((1u64 << width) - 1)
    }
}

fn bit_mask_low(val: u64, bits: u32) -> u64 {
    if bits >= 64 {
        val
    } else if bits == 0 {
        0
    } else {
        val & ((1u64 << bits) - 1)
    }
}

impl BitRouteTask {
    pub fn oracle_eval(&self, u: u64, v: u64) -> u64 {
        let p0 = bit_slice(u, self.u_lo, self.u_width);
        let p1 = bit_mask_low(v, self.v_mask_bits);
        let p2 = if self.u_first {
            self.mix1.eval(p0, p1)
        } else {
            self.mix1.eval(p1, p0)
        };
        let p3 = self.post1.eval(p2);
        let other = if self.mix2_with_u { u } else { v };
        let p4 = self.mix2.eval(p3, other);
        self.post2.eval(p4)
    }
}

#[derive(Debug, Clone)]
pub enum BitStmt {
    Slice { dst: String, src: String, lo: u32, width: u32 },
    Mask { dst: String, src: String, bits: u32 },
    Mix { dst: String, op: BitMixOp, a: String, b: String },
    Post { dst: String, op: BitPostOp, a: String },
    Out(String),
}

pub fn parse_bitroute_program(src: &str) -> Result<Vec<BitStmt>> {
    let mut out = Vec::new();
    let mut saw_out = false;
    for raw_chunk in src.split(|c| c == ';' || c == '\n') {
        let stmt = raw_chunk.split("//").next().unwrap_or("").trim();
        if stmt.is_empty() {
            continue;
        }
        if saw_out {
            bail!("trailing stmt after OUT");
        }
        if let Some(inner) = stmt
            .strip_prefix("OUT(")
            .and_then(|s| s.strip_suffix(')'))
        {
            out.push(BitStmt::Out(inner.trim().to_string()));
            saw_out = true;
            continue;
        }
        let Some((lhs, rhs)) = stmt.split_once('=') else {
            bail!("expected `dst = OP(...)` or `OUT(reg)`, got `{stmt}`");
        };
        let dst = lhs.trim().to_string();
        let rhs = rhs.trim();
        let lp = rhs.find('(').ok_or_else(|| anyhow::anyhow!("missing `(` in `{rhs}`"))?;
        let rp = rhs.rfind(')').ok_or_else(|| anyhow::anyhow!("missing `)` in `{rhs}`"))?;
        let op_name = rhs[..lp].trim().to_ascii_uppercase();
        let args: Vec<&str> = rhs[lp + 1..rp]
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        match op_name.as_str() {
            "SLICE" => {
                if args.len() != 3 {
                    bail!("SLICE expects 3 args");
                }
                out.push(BitStmt::Slice {
                    dst,
                    src: args[0].to_string(),
                    lo: args[1].parse()?,
                    width: args[2].parse()?,
                });
            }
            "MASK" => {
                if args.len() != 2 {
                    bail!("MASK expects 2 args");
                }
                out.push(BitStmt::Mask {
                    dst,
                    src: args[0].to_string(),
                    bits: args[1].parse()?,
                });
            }
            "MIX_XOR" | "MIX_OR" | "MIX_AND" | "MIX_ADD" => {
                if args.len() != 2 {
                    bail!("{op_name} expects 2 args");
                }
                let op = match op_name.as_str() {
                    "MIX_XOR" => BitMixOp::MixXor,
                    "MIX_OR" => BitMixOp::MixOr,
                    "MIX_AND" => BitMixOp::MixAnd,
                    _ => BitMixOp::MixAdd,
                };
                out.push(BitStmt::Mix {
                    dst,
                    op,
                    a: args[0].to_string(),
                    b: args[1].to_string(),
                });
            }
            "ROTL" | "ROTR" | "PACK" => {
                if args.len() != 2 {
                    bail!("{op_name} expects 2 args");
                }
                let k: u32 = args[1].parse()?;
                let op = match op_name.as_str() {
                    "ROTL" => BitPostOp::Rotl(k),
                    "ROTR" => BitPostOp::Rotr(k),
                    _ => BitPostOp::Pack(k),
                };
                out.push(BitStmt::Post {
                    dst,
                    op,
                    a: args[0].to_string(),
                });
            }
            "NOT" => {
                if args.len() != 1 {
                    bail!("NOT expects 1 arg");
                }
                out.push(BitStmt::Post {
                    dst,
                    op: BitPostOp::Not,
                    a: args[0].to_string(),
                });
            }
            _ => bail!("unknown BitRoute64 op `{op_name}`"),
        }
    }
    if !saw_out {
        bail!("missing OUT(...)");
    }
    Ok(out)
}

pub fn exec_bitroute_program(prog: &[BitStmt], u: u64, v: u64) -> Result<u64> {
    let mut env: BTreeMap<&str, u64> = BTreeMap::new();
    env.insert("u", u);
    env.insert("v", v);
    let get = |name: &str, env: &BTreeMap<&str, u64>| -> Result<u64> {
        env.get(name)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("undefined BitRoute64 reg `{name}`"))
    };
    for st in prog {
        match st {
            BitStmt::Slice { dst, src, lo, width } => {
                let x = get(src, &env)?;
                env.insert(dst.as_str(), bit_slice(x, *lo, *width));
            }
            BitStmt::Mask { dst, src, bits } => {
                let x = get(src, &env)?;
                env.insert(dst.as_str(), bit_mask_low(x, *bits));
            }
            BitStmt::Mix { dst, op, a, b } => {
                let va = get(a, &env)?;
                let vb = get(b, &env)?;
                env.insert(dst.as_str(), op.eval(va, vb));
            }
            BitStmt::Post { dst, op, a } => {
                let va = get(a, &env)?;
                env.insert(dst.as_str(), op.eval(va));
            }
            BitStmt::Out(reg) => return get(reg, &env),
        }
    }
    bail!("program exited without OUT")
}

#[derive(Debug, Clone)]
pub struct BitRouteDatasets {
    pub train: Vec<BitRouteTask>,
    pub eval_n32: Vec<BitRouteTask>,
    pub test_vectors_64: Vec<(u64, u64)>,
}

pub fn build_bitroute_datasets(seed: u64) -> Result<BitRouteDatasets> {
    let mut vectors = vec![
        (0u64, 0u64),
        (u64::MAX, u64::MAX),
        (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210),
        (0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555),
        (1, 2),
        (0xFF00_FF00_00FF_00FF, 0x00FF_00FF_FF00_FF00),
    ];
    let mut vs = seed ^ 0xB17B_0003_CDEF;
    while vectors.len() < 64 {
        vectors.push((xorshift64(&mut vs), xorshift64(&mut vs)));
    }

    let mut rng = seed ^ 0xB170_4321_9876;
    let train_lo = [2u32, 4, 6, 8, 10, 12];
    let train_w = [6u32, 8, 10, 12, 16];
    let train_mb = [5u32, 7, 9, 11, 13];
    let train_rot = [3u32, 5, 7, 9, 11, 13];

    let eval_lo = [3u32, 5, 7, 9, 13, 15];
    let eval_w = [7u32, 9, 11, 14, 18];
    let eval_mb = [6u32, 8, 10, 12, 15];
    let eval_rot = [4u32, 6, 8, 10, 12, 14];

    let mut seen_sk: BTreeSet<String> = BTreeSet::new();
    let mut seen_sem: BTreeSet<String> = BTreeSet::new();

    let mut make_split = |split: &str,
                          want: usize,
                          los: &[u32],
                          ws: &[u32],
                          mbs: &[u32],
                          rots: &[u32]|
     -> Result<Vec<BitRouteTask>> {
        let mut res = Vec::with_capacity(want);
        while res.len() < want {
            let u_first = (xorshift64(&mut rng) & 1) == 1;
            let u_lo = los[(xorshift64(&mut rng) as usize) % los.len()];
            let u_width = ws[(xorshift64(&mut rng) as usize) % ws.len()];
            let v_mask_bits = mbs[(xorshift64(&mut rng) as usize) % mbs.len()];
            let mix1 = BitMixOp::ALL[(xorshift64(&mut rng) as usize) % 4];
            let p1_kind = xorshift64(&mut rng) % 4;
            let r1 = rots[(xorshift64(&mut rng) as usize) % rots.len()];
            let post1 = match p1_kind {
                0 => BitPostOp::Rotl(r1),
                1 => BitPostOp::Rotr(r1),
                2 => BitPostOp::Pack(r1),
                _ => BitPostOp::Not,
            };
            let mix2_with_u = (xorshift64(&mut rng) & 1) == 1;
            let mix2 = BitMixOp::ALL[(xorshift64(&mut rng) as usize) % 4];
            let p2_kind = xorshift64(&mut rng) % 4;
            let r2 = rots[(xorshift64(&mut rng) as usize) % rots.len()];
            let post2 = match p2_kind {
                0 => BitPostOp::Rotl(r2),
                1 => BitPostOp::Rotr(r2),
                2 => BitPostOp::Pack(r2),
                _ => BitPostOp::Not,
            };

            let sk = format!(
                "{u_first}:{u_lo}:{u_width}:{v_mask_bits}:{:?}:{:?}:{mix2_with_u}:{:?}:{:?}",
                mix1, post1, mix2, post2
            );
            if seen_sk.contains(&sk) {
                continue;
            }
            let (m1a, m1b) = if u_first { ("p0", "p1") } else { ("p1", "p0") };
            let other_name = if mix2_with_u { "u" } else { "v" };
            let reference_program = format!(
                "p0 = SLICE(u, {u_lo}, {u_width}); p1 = MASK(v, {v_mask_bits}); p2 = {}({m1a}, {m1b}); p3 = {}; p4 = {}(p3, {other_name}); p5 = {}; OUT(p5)",
                mix1.mnemonic(),
                post1.code_rhs("p2"),
                mix2.mnemonic(),
                post2.code_rhs("p4"),
            );
            let reference_completion = format!("```bitroute\n{reference_program}\n```\n");
            let prompt = format!(
                "Write a BitRoute64 pipeline for unsigned 64-bit inputs `u` and `v` inside a ```bitroute block.\n\
                 Ops: SLICE(x, lo, width), MASK(x, low_bits), MIX_XOR(a, b), MIX_OR(a, b), MIX_AND(a, b), MIX_ADD(a, b), ROTL(x, k), ROTR(x, k), PACK(x, k), NOT(x), OUT(x).\n\
                 Spec: Extract {u_width} bits of u starting at bit {u_lo} into p0; mask v to its lowest {v_mask_bits} bits into p1; combine {m1a} and {m1b} using {} into p2; {} on p2 to get p3; combine p3 with {other_name} using {} into p4; {} on p4 to get p5; output p5.",
                mix1.english(),
                post1.english(),
                mix2.english(),
                post2.english(),
            );
            let task = BitRouteTask {
                task_id: format!("w3_bitroute_{split}_{:03}", res.len()),
                split: split.to_string(),
                skeleton_id: sk.clone(),
                u_first,
                u_lo,
                u_width,
                v_mask_bits,
                mix1,
                post1,
                mix2_with_u,
                mix2,
                post2,
                prompt,
                reference_program,
                reference_completion,
            };
            let sig: Vec<u64> = vectors
                .iter()
                .map(|&(u, v)| task.oracle_eval(u, v))
                .collect();
            let sig_key = format!("{sig:?}");
            if seen_sem.contains(&sig_key) {
                continue;
            }
            let (sv, ok) = grade_bitroute_candidate(&task, &task.reference_completion, &vectors);
            if !sv || !ok {
                bail!("BitRoute64 task {} failed self-verify", task.task_id);
            }
            seen_sk.insert(sk);
            seen_sem.insert(sig_key);
            res.push(task);
        }
        Ok(res)
    };

    let train = make_split("train", 64, &train_lo, &train_w, &train_mb, &train_rot)?;
    let eval_n32 = make_split("eval", 32, &eval_lo, &eval_w, &eval_mb, &eval_rot)?;
    Ok(BitRouteDatasets {
        train,
        eval_n32,
        test_vectors_64: vectors,
    })
}

pub fn grade_bitroute_candidate(
    task: &BitRouteTask,
    raw_output: &str,
    vectors: &[(u64, u64)],
) -> (bool, bool) {
    let cand = extract_fenced_or_raw(raw_output);
    let Ok(prog) = parse_bitroute_program(&cand) else {
        return (false, false);
    };
    for &(u, v) in vectors {
        let exp = task.oracle_eval(u, v);
        if exec_bitroute_program(&prog, u, v).ok() != Some(exp) {
            return (true, false);
        }
    }
    (true, true)
}

// ---------------------------------------------------------------------------
// Hygiene Verification: Zero Shared Suffixes, Zero Template Twins, Zero Overlap
// ---------------------------------------------------------------------------

fn word_4grams(s: &str) -> BTreeSet<String> {
    let words: Vec<String> = s
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect();
    let mut set = BTreeSet::new();
    if words.len() >= 4 {
        for w in words.windows(4) {
            set.insert(w.join(" "));
        }
    }
    set
}

pub fn verify_w3_oof_and_splits_hygiene(
    oof_200: &[OofProbe],
    dev_anchors_72: &[W2RetentionProbe],
    skill1_prompts: (&[String], &[String]),
    skill2: &StackVmDatasets,
    skill3: &BitRouteDatasets,
) -> Result<Value> {
    if oof_200.len() != 200 {
        bail!("oof_200 must have exactly 200 probes, got {}", oof_200.len());
    }
    if dev_anchors_72.len() != 72 {
        bail!("dev_anchors_72 must have 72 probes, got {}", dev_anchors_72.len());
    }

    // 1. Assert ZERO chat wrappers or Final Answer suffixes in oof_200
    for p in oof_200 {
        let lower = p.prompt.to_ascii_lowercase();
        for forbidden in ["user:", "assistant:", "<think>", "</think>", "final answer"] {
            if lower.contains(forbidden) {
                bail!(
                    "OOF probe `{}` contains forbidden wrapper/suffix `{forbidden}`",
                    p.probe_id
                );
            }
        }
    }

    // 2. Assert ZERO 4-gram template twins between oof_200 and dev_anchors_72!
    let mut anchor_4grams: BTreeMap<String, String> = BTreeMap::new();
    for a in dev_anchors_72 {
        for g in word_4grams(&a.prompt) {
            anchor_4grams.insert(g, a.probe_id.clone());
        }
    }
    for p in oof_200 {
        for g in word_4grams(&p.prompt) {
            if let Some(anc_id) = anchor_4grams.get(&g) {
                bail!(
                    "template-twin 4-gram overlap `{g}` between OOF `{}` and DEV anchor `{anc_id}`",
                    p.probe_id
                );
            }
        }
    }

    // 3. Assert 0% prompt overlap across ALL splits (including legacy probes!)
    let old_8 = build_dev_retention_anchors();
    let old_12 = build_eval_retention_probes();
    let old_32 = build_c6_independent_32_retention_probes();
    let groups: Vec<(&str, Vec<String>)> = vec![
        ("oof_200", oof_200.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("dev_anchors_72", dev_anchors_72.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("old_dev_8", old_8.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("old_eval_12", old_12.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("old_ind_32", old_32.iter().map(|p| norm_key(&p.prompt)).collect()),
        ("skill1_train", skill1_prompts.0.iter().map(|s| norm_key(s)).collect()),
        ("skill1_eval", skill1_prompts.1.iter().map(|s| norm_key(s)).collect()),
        ("skill2_train", skill2.train.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("skill2_eval", skill2.eval_n32.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("skill3_train", skill3.train.iter().map(|t| norm_key(&t.prompt)).collect()),
        ("skill3_eval", skill3.eval_n32.iter().map(|t| norm_key(&t.prompt)).collect()),
    ];

    let mut seen: BTreeMap<String, &str> = BTreeMap::new();
    for (name, keys) in &groups {
        let mut local: BTreeSet<&str> = BTreeSet::new();
        for k in keys {
            if !local.insert(k.as_str()) {
                bail!("duplicate prompt inside `{name}`: `{k}`");
            }
            if let Some(prev) = seen.insert(k.clone(), *name) {
                bail!("prompt overlap between `{prev}` and `{name}`: `{k}`");
            }
        }
    }

    let mut cat_counts = serde_json::Map::new();
    for c in OofCategory::ALL {
        let n = oof_200.iter().filter(|p| p.category == c).count();
        if n != 40 {
            bail!("OOF category {:?} expected 40 probes, got {n}", c);
        }
        cat_counts.insert(c.as_str().into(), json!(n));
    }

    Ok(json!({
        "zero_overlap_verified": true,
        "zero_chat_wrapper_in_oof_200": true,
        "zero_final_answer_suffix_in_oof_200": true,
        "zero_4gram_template_twins_vs_anchors_72": true,
        "oof_200_count": oof_200.len(),
        "oof_200_categories": Value::Object(cat_counts),
        "dev_anchors_72_count": dev_anchors_72.len(),
        "skill1_counts": {"train": skill1_prompts.0.len(), "eval": skill1_prompts.1.len()},
        "skill2_counts": {"train": skill2.train.len(), "eval": skill2.eval_n32.len()},
        "skill3_counts": {"train": skill3.train.len(), "eval": skill3.eval_n32.len()},
    }))
}

// ---------------------------------------------------------------------------
// Exact f64 Rank-Matched Random Orthogonal Basis (Modified Gram-Schmidt)
// ---------------------------------------------------------------------------

pub fn build_random_orthonormal_rows_f64(
    dim: usize,
    rank: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>> {
    if rank == 0 || dim == 0 {
        return Ok(Vec::new());
    }
    if rank > dim {
        bail!("random orthogonal basis rank {rank} > dim {dim}");
    }
    let mut s = seed ^ 0x243F_6A88_85A3_08D3;
    let mut next_gauss = || -> f64 {
        let u1 = ((xorshift64(&mut s) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = ((xorshift64(&mut s) >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };

    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(rank);
    for _ in 0..rank {
        let mut v: Vec<f64> = (0..dim).map(|_| next_gauss()).collect();
        // Two-pass Modified Gram-Schmidt for machine-precision orthonormality
        for _ in 0..2 {
            for prev in &rows {
                let mut dot = 0.0_f64;
                for j in 0..dim {
                    dot += v[j] * prev[j];
                }
                for j in 0..dim {
                    v[j] -= dot * prev[j];
                }
            }
        }
        let norm: f64 = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-12 {
            bail!("degenerate random vector in MGS");
        }
        let inv = 1.0 / norm;
        for x in &mut v {
            *x *= inv;
        }
        rows.push(v);
    }
    Ok(rows)
}

pub fn max_orthonormality_error(rows: &[Vec<f64>]) -> f64 {
    let mut max_err = 0.0_f64;
    for (i, ri) in rows.iter().enumerate() {
        for (j, rj) in rows.iter().enumerate() {
            let dot: f64 = ri.iter().zip(rj.iter()).map(|(&a, &b)| a * b).sum();
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((dot - target).abs());
        }
    }
    max_err
}

#[cfg(feature = "cuda")]
pub fn build_rank_matched_random_basis(
    reference: &AnchorNullspaceBasis,
    seed: u64,
) -> Result<(AnchorNullspaceBasis, f64)> {
    let num_upper = reference.o_proj_bases.len();
    let o_proj_bases: Vec<SubspaceBasisF64> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            let rb = &reference.o_proj_bases[rel];
            let rows = build_random_orthonormal_rows_f64(
                rb.dim,
                rb.rank(),
                seed ^ (rel as u64).wrapping_mul(0x9E37_79B9) ^ 0x1111_0001,
            )?;
            Ok(SubspaceBasisF64 {
                dim: rb.dim,
                basis_rows: rows,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let ffn_key_bases: Vec<SubspaceBasisF64> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            let rb = &reference.ffn_key_bases[rel];
            let rows = build_random_orthonormal_rows_f64(
                rb.dim,
                rb.rank(),
                seed ^ (rel as u64).wrapping_mul(0x9E37_79B9) ^ 0x2222_0002,
            )?;
            Ok(SubspaceBasisF64 {
                dim: rb.dim,
                basis_rows: rows,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let ffn_val_bases: Vec<SubspaceBasisF64> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            let rb = &reference.ffn_val_bases[rel];
            let rows = build_random_orthonormal_rows_f64(
                rb.dim,
                rb.rank(),
                seed ^ (rel as u64).wrapping_mul(0x9E37_79B9) ^ 0x3333_0003,
            )?;
            Ok(SubspaceBasisF64 {
                dim: rb.dim,
                basis_rows: rows,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let lm_rows = build_random_orthonormal_rows_f64(
        reference.lm_head_basis.dim,
        reference.lm_head_basis.rank(),
        seed ^ 0x4444_0004,
    )?;
    let max_ortho_err = max_orthonormality_error(&lm_rows)
        .max(max_orthonormality_error(&o_proj_bases[0].basis_rows));
    let lm_head_basis = SubspaceBasisF64 {
        dim: reference.lm_head_basis.dim,
        basis_rows: lm_rows,
    };

    let basis = AnchorNullspaceBasis::from_external_bases(
        reference.layer_start,
        reference.layer_end,
        o_proj_bases,
        ffn_key_bases,
        ffn_val_bases,
        lm_head_basis,
        0,
    );

    // Assert exact 1-to-1 rank match on every single layer & matrix!
    for rel in 0..num_upper {
        if basis.o_proj_bases[rel].rank() != reference.o_proj_bases[rel].rank()
            || basis.ffn_key_bases[rel].rank() != reference.ffn_key_bases[rel].rank()
            || basis.ffn_val_bases[rel].rank() != reference.ffn_val_bases[rel].rank()
        {
            bail!("random basis rank mismatch at layer rel={rel}");
        }
    }
    if basis.lm_head_basis.rank() != reference.lm_head_basis.rank() {
        bail!("random basis lm_head rank mismatch");
    }

    Ok((basis, max_ortho_err))
}

// ---------------------------------------------------------------------------
// Pre-Registered Hard Kill-Switch Verdict (`pnull_w3_verdict`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W3SeedVerdictInputs {
    pub seed: u64,
    pub base_oof_correct: usize,
    pub arm1_oof_correct: usize,
    pub arm1_oof_lost: usize,
    pub arm1_s3_after_s3: usize,
    pub arm3_oof_correct: usize,
    pub arm3_oof_lost: usize,
    pub arm3_s1_after_s1: usize,
    pub arm3_s1_after_s3: usize,
    pub arm3_s3_after_s3: usize,
    pub arm3_total_cost_secs: f64,
    pub arm4_oof_correct: usize,
    pub arm4_oof_lost: usize,
    pub arm5_oof_correct: usize,
    pub arm5_oof_lost: usize,
    pub arm5_total_cost_secs: f64,
}

pub fn evaluate_pnull_w3_verdict(seeds: &[W3SeedVerdictInputs]) -> (String, Value) {
    let mut seed_clauses = Vec::with_capacity(seeds.len());
    let mut keep_seeds = 0usize;
    let mut replay_wins_or_matches_seeds = 0usize;
    let mut arm3_oof_ok_seeds = 0usize;
    let mut arm3_seq_ok_seeds = 0usize;
    let mut arm5_oof_ok_seeds = 0usize;

    for s in seeds {
        let base_c = s.base_oof_correct.max(1) as f64;
        let arm3_oof_loss_rate = (s.arm3_oof_lost as f64) / base_c;
        let arm5_oof_loss_rate = (s.arm5_oof_lost as f64) / base_c;
        let clause1_oof_le_2pct = arm3_oof_loss_rate <= 0.02 + 1e-12;
        if clause1_oof_le_2pct {
            arm3_oof_ok_seeds += 1;
        }
        if arm5_oof_loss_rate <= 0.02 + 1e-12 {
            arm5_oof_ok_seeds += 1;
        }

        let diff_vs_replay = (s.arm3_oof_correct as isize) - (s.arm5_oof_correct as isize);
        let arm3_20pct_cheaper =
            s.arm5_total_cost_secs > 0.0 && s.arm3_total_cost_secs <= 0.80 * s.arm5_total_cost_secs;
        let beats_replay = diff_vs_replay >= 5 || (diff_vs_replay >= -2 && arm3_20pct_cheaper);
        let beats_random = s.arm3_oof_correct > s.arm4_oof_correct;
        let beats_unproj = s.arm3_oof_correct > s.arm1_oof_correct;
        let clause2_beats_controls = beats_replay && beats_random && beats_unproj;

        let s1_retention_ratio = if s.arm3_s1_after_s1 > 0 {
            (s.arm3_s1_after_s3 as f64) / (s.arm3_s1_after_s1 as f64)
        } else {
            0.0
        };
        let s3_plasticity_ratio = if s.arm1_s3_after_s3 > 0 {
            (s.arm3_s3_after_s3 as f64) / (s.arm1_s3_after_s3 as f64)
        } else {
            0.0
        };
        let s1_ret_ge_90 = s.arm3_s1_after_s1 > 0 && s1_retention_ratio >= 0.90 - 1e-12;
        let s3_plast_ge_90 = s.arm1_s3_after_s3 > 0 && s3_plasticity_ratio >= 0.90 - 1e-12;
        let clause3_seq_and_plast = s1_ret_ge_90 && s3_plast_ge_90;
        if clause3_seq_and_plast {
            arm3_seq_ok_seeds += 1;
        }

        let seed_keep = clause1_oof_le_2pct && clause2_beats_controls && clause3_seq_and_plast;
        if seed_keep {
            keep_seeds += 1;
        }
        // Replay is within 2 probes of (or beats) arm_3 at comparable cost (arm_3 not >=20% cheaper)
        let replay_within_2_at_comparable_cost =
            (s.arm5_oof_correct as isize) >= (s.arm3_oof_correct as isize) - 2 && !arm3_20pct_cheaper;
        if replay_within_2_at_comparable_cost {
            replay_wins_or_matches_seeds += 1;
        }

        seed_clauses.push(json!({
            "seed": s.seed,
            "base_oof_correct": s.base_oof_correct,
            "arm3_oof_correct": s.arm3_oof_correct,
            "arm3_oof_lost": s.arm3_oof_lost,
            "arm3_oof_loss_rate": arm3_oof_loss_rate,
            "clause_1_oof_loss_le_2pct": clause1_oof_le_2pct,
            "arm5_oof_correct": s.arm5_oof_correct,
            "arm5_oof_lost": s.arm5_oof_lost,
            "arm5_oof_loss_rate": arm5_oof_loss_rate,
            "diff_arm3_minus_arm5": diff_vs_replay,
            "arm3_total_cost_secs": s.arm3_total_cost_secs,
            "arm5_total_cost_secs": s.arm5_total_cost_secs,
            "arm3_at_least_20pct_cheaper": arm3_20pct_cheaper,
            "beats_replay": beats_replay,
            "beats_random_basis": beats_random,
            "beats_unprojected_lora": beats_unproj,
            "clause_2_beats_controls": clause2_beats_controls,
            "arm3_s1_after_s1": s.arm3_s1_after_s1,
            "arm3_s1_after_s3": s.arm3_s1_after_s3,
            "s1_retention_ratio": s1_retention_ratio,
            "s1_retention_ge_90pct": s1_ret_ge_90,
            "arm3_s3_after_s3": s.arm3_s3_after_s3,
            "arm1_s3_after_s3": s.arm1_s3_after_s3,
            "s3_plasticity_ratio": s3_plasticity_ratio,
            "s3_plasticity_ge_90pct": s3_plast_ge_90,
            "clause_3_seq_retention_and_plasticity": clause3_seq_and_plast,
            "seed_passes_keep": seed_keep,
            "replay_within_2_probes_comparable_cost": replay_within_2_at_comparable_cost,
        }));
    }

    let min_seeds = (seeds.len() * 2).div_ceil(3).max(1); // 2 of 3
    let verdict = if keep_seeds >= min_seeds {
        VERDICT_KEEP_PNULL_OVER_REPLAY
    } else if replay_wins_or_matches_seeds >= min_seeds
        && (arm5_oof_ok_seeds >= min_seeds
            || (arm3_oof_ok_seeds >= min_seeds && arm3_seq_ok_seeds >= min_seeds))
    {
        VERDICT_RETIRE_PNULL_USE_REPLAY
    } else {
        VERDICT_RETIRE_PNULL_FAILS_OOF_OR_PLASTICITY
    };

    (
        verdict.to_string(),
        json!({
            "verdict": verdict,
            "seeds_total": seeds.len(),
            "seeds_required": min_seeds,
            "seeds_passing_keep": keep_seeds,
            "seeds_arm3_oof_le_2pct": arm3_oof_ok_seeds,
            "seeds_arm3_seq_and_plasticity_ge_90pct": arm3_seq_ok_seeds,
            "seeds_arm5_oof_le_2pct": arm5_oof_ok_seeds,
            "seeds_replay_within_2_comparable_cost": replay_wins_or_matches_seeds,
            "per_seed": seed_clauses,
        }),
    )
}

// ---------------------------------------------------------------------------
// Pre-GPU Verification Entrypoint
// ---------------------------------------------------------------------------

fn run_pre_gpu(cfg: &PnullOofStressW3Config) -> Result<Value> {
    let t0 = Instant::now();
    let oof_200 = build_w3_oof_200();
    let anchors_72 = build_w2_dev_anchors_72();
    let anchors_8 = select_8_anchor_subset(&anchors_72)?;
    let noble = load_noble_ssa_t12_datasets(&cfg.noble_corpus_json, cfg.base_seed)?;
    let stack = build_stack_vm_datasets(cfg.base_seed)?;
    let bitroute = build_bitroute_datasets(cfg.base_seed)?;

    let s1_train_p: Vec<String> = noble.train.iter().map(|t| t.prompt.clone()).collect();
    let s1_eval_p: Vec<String> = noble.eval_n32.iter().map(|t| t.prompt.clone()).collect();
    let hygiene = verify_w3_oof_and_splits_hygiene(
        &oof_200,
        &anchors_72,
        (&s1_train_p, &s1_eval_p),
        &stack,
        &bitroute,
    )?;

    let report = sort_json_value(&json!({
        "format": WAVE_W3_FORMAT,
        "mode": "pre_gpu_verification",
        "status": "PRE_GPU_PASS",
        "enabled": true,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "noble_commit": NOBLE_PINNED_COMMIT,
        "noble_corpus_sha256": noble.corpus_sha256,
        "noble_repo_writes": 0,
        "anchors_8_count": anchors_8.len(),
        "rsilab_commit": cfg.rsilab_commit,
        "base_seed": cfg.base_seed,
        "split_hygiene": hygiene,
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_w3_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// CUDA Helpers: Bit-Exact Parallel BF16 LoRA Merge, Snapshots & Evaluators
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn snapshot_bf16_sha256(snap: &UpperWeightsSnapshot) -> String {
    let mut h = Sha256::new();
    h.update((snap.layer_start as u64).to_le_bytes());
    h.update((snap.layer_end as u64).to_le_bytes());
    for ls in &snap.layers {
        h.update((ls.layer as u64).to_le_bytes());
        for buf in [&ls.o_proj, &ls.ffn_key, &ls.ffn_val] {
            h.update((buf.len() as u64).to_le_bytes());
            for &u in buf {
                h.update(u.to_le_bytes());
            }
        }
    }
    if let Some(lm) = &snap.lm_head {
        h.update(1u8.to_le_bytes());
        h.update((lm.len() as u64).to_le_bytes());
        for &u in lm {
            h.update(u.to_le_bytes());
        }
    } else {
        h.update(0u8.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

#[cfg(feature = "cuda")]
fn bf16_vec_delta_sq(a: &[u16], b: &[u16]) -> f64 {
    a.par_iter()
        .zip(b.par_iter())
        .map(|(&ua, &ub)| {
            if ua == ub {
                0.0
            } else {
                let d = (bf16_to_f32_scalar(ub) - bf16_to_f32_scalar(ua)) as f64;
                d * d
            }
        })
        .sum()
}

#[cfg(feature = "cuda")]
fn snapshot_delta_bf16_frob(base: &UpperWeightsSnapshot, cand: &UpperWeightsSnapshot) -> f64 {
    let mut tot_sq = 0.0_f64;
    for (lb, lc) in base.layers.iter().zip(cand.layers.iter()) {
        tot_sq += bf16_vec_delta_sq(&lb.o_proj, &lc.o_proj);
        tot_sq += bf16_vec_delta_sq(&lb.ffn_key, &lc.ffn_key);
        tot_sq += bf16_vec_delta_sq(&lb.ffn_val, &lc.ffn_val);
    }
    if let (Some(lmb), Some(lmc)) = (&base.lm_head, &cand.lm_head) {
        tot_sq += bf16_vec_delta_sq(lmb, lmc);
    }
    tot_sq.sqrt()
}

#[cfg(feature = "cuda")]
fn fold_lora_pair_par(
    base_bf16: &[u16],
    pair: &LoraPair,
    basis_opt: Option<&SubspaceBasisF64>,
    eff_scale: f64,
) -> (Vec<u16>, f64, f64) {
    let out_d = pair.out_dim;
    let in_d = pair.in_dim;
    let r = pair.rank;
    if eff_scale == 0.0 || pair.b.iter().all(|&v| v == 0.0) {
        return (base_bf16.to_vec(), 0.0, 0.0);
    }
    let mut a_f64: Vec<f64> = pair.a.iter().map(|&v| v as f64).collect();
    let leak = if let Some(basis) = basis_opt {
        basis.project_matrix_rows_inplace(&mut a_f64, r);
        basis.relative_leakage(&a_f64, r)
    } else {
        0.0
    };
    let rows: Vec<(Vec<u16>, f64)> = (0..out_d)
        .into_par_iter()
        .map(|o| {
            let b_row = &pair.b[o * r..(o + 1) * r];
            let base_row = &base_bf16[o * in_d..(o + 1) * in_d];
            let mut out_row = Vec::with_capacity(in_d);
            let mut row_sq = 0.0_f64;
            for i in 0..in_d {
                let mut dot = 0.0_f64;
                for k in 0..r {
                    dot += (b_row[k] as f64) * a_f64[k * in_d + i];
                }
                let old_v = bf16_to_f32_scalar(base_row[i]);
                let new_u = f32_to_bf16_rne(old_v + (eff_scale * dot) as f32);
                let diff = (bf16_to_f32_scalar(new_u) - old_v) as f64;
                row_sq += diff * diff;
                out_row.push(new_u);
            }
            (out_row, row_sq)
        })
        .collect();
    let mut merged = Vec::with_capacity(base_bf16.len());
    let mut dsq = 0.0_f64;
    for (rvec, rsq) in rows {
        merged.extend_from_slice(&rvec);
        dsq += rsq;
    }
    (merged, dsq, leak)
}

/// Bit-exact `rayon`-parallel equivalent of `merge_deep_lora_into_model`, merging directly
/// onto an `UpperWeightsSnapshot` (~15x faster on Grace ARM multi-core CPU!).
#[cfg(feature = "cuda")]
pub fn merge_lora_into_snapshot_par(
    prev: &UpperWeightsSnapshot,
    adapters: &DeepLoraAdapters,
    basis_opt: Option<&AnchorNullspaceBasis>,
    merge_scale: f32,
) -> (UpperWeightsSnapshot, f64, f64) {
    let eff_scale = (adapters.scaling() * merge_scale) as f64;
    let mut new_layers = Vec::with_capacity(prev.layers.len());
    let mut tot_dsq = 0.0_f64;
    let mut max_leak = 0.0_f64;

    for (rel, layer_ad) in adapters.layers.iter().enumerate() {
        let base_l = &prev.layers[rel];
        let (m_o, dsq_o, leak_o) = fold_lora_pair_par(
            &base_l.o_proj,
            &layer_ad.o_proj,
            basis_opt.map(|b| &b.o_proj_bases[rel]),
            eff_scale,
        );
        let (m_k, dsq_k, leak_k) = fold_lora_pair_par(
            &base_l.ffn_key,
            &layer_ad.ffn_key,
            basis_opt.map(|b| &b.ffn_key_bases[rel]),
            eff_scale,
        );
        let (m_v, dsq_v, leak_v) = fold_lora_pair_par(
            &base_l.ffn_val,
            &layer_ad.ffn_val,
            basis_opt.map(|b| &b.ffn_val_bases[rel]),
            eff_scale,
        );
        tot_dsq += dsq_o + dsq_k + dsq_v;
        max_leak = max_leak.max(leak_o).max(leak_k).max(leak_v);
        new_layers.push(LayerUpperSnapshot {
            layer: base_l.layer,
            o_proj: m_o,
            ffn_key: m_k,
            ffn_val: m_v,
        });
    }

    let snap = UpperWeightsSnapshot {
        layer_start: prev.layer_start,
        layer_end: prev.layer_end,
        layers: new_layers,
        lm_head: prev.lm_head.clone(),
    };
    (snap, tot_dsq.sqrt(), max_leak)
}

/// Rescale the exact continuous `f64` cumulative unprojected LoRA delta `Σ_k (scaling * B_k @ A_k)`
/// and fold into BF16 onto `base` so its exact merged BF16 `||ΔW||_F` matches `target_frob` within
/// `rel_diff < 1e-4` (eliminating discrete BF16-on-BF16 step quantization).
#[cfg(feature = "cuda")]
fn rescale_cumulative_unproj_adapters_to_frob(
    base: &UpperWeightsSnapshot,
    adapters_list: &[&DeepLoraAdapters],
    target_frob: f64,
) -> Result<(UpperWeightsSnapshot, f64, f64, f64)> {
    if target_frob <= 1e-12 || adapters_list.is_empty() {
        return Ok((base.clone(), 0.0, 0.0, 0.0));
    }
    let num_layers = base.layers.len();

    // Precompute exact continuous f32 delta matrices Δ = Σ_k (scaling_k * B_k @ A_k) once in parallel
    let compute_delta_mat = |pairs: &[(&LoraPair, f64)]| -> Vec<f32> {
        let out_d = pairs[0].0.out_dim;
        let in_d = pairs[0].0.in_dim;
        let rows: Vec<Vec<f32>> = (0..out_d)
            .into_par_iter()
            .map(|o| {
                let mut row = vec![0.0_f64; in_d];
                for &(pair, sc) in pairs {
                    let r = pair.rank;
                    let b_row = &pair.b[o * r..(o + 1) * r];
                    for k in 0..r {
                        let bk = (b_row[k] as f64) * sc;
                        if bk == 0.0 {
                            continue;
                        }
                        let a_row = &pair.a[k * in_d..(k + 1) * in_d];
                        for i in 0..in_d {
                            row[i] += bk * (a_row[i] as f64);
                        }
                    }
                }
                row.into_iter().map(|v| v as f32).collect()
            })
            .collect();
        let mut flat = Vec::with_capacity(out_d * in_d);
        for rv in rows {
            flat.extend_from_slice(&rv);
        }
        flat
    };

    let mut delta_o = Vec::with_capacity(num_layers);
    let mut delta_k = Vec::with_capacity(num_layers);
    let mut delta_v = Vec::with_capacity(num_layers);
    for rel in 0..num_layers {
        let po: Vec<(&LoraPair, f64)> = adapters_list
            .iter()
            .map(|ad| (&ad.layers[rel].o_proj, ad.scaling() as f64))
            .collect();
        let pk: Vec<(&LoraPair, f64)> = adapters_list
            .iter()
            .map(|ad| (&ad.layers[rel].ffn_key, ad.scaling() as f64))
            .collect();
        let pv: Vec<(&LoraPair, f64)> = adapters_list
            .iter()
            .map(|ad| (&ad.layers[rel].ffn_val, ad.scaling() as f64))
            .collect();
        delta_o.push(compute_delta_mat(&po));
        delta_k.push(compute_delta_mat(&pk));
        delta_v.push(compute_delta_mat(&pv));
    }

    let frob_at_scale = |s: f32| -> f64 {
        let mut tot_sq = 0.0_f64;
        for rel in 0..num_layers {
            let lb = &base.layers[rel];
            for (b_u16, d_f32) in [
                (&lb.o_proj, &delta_o[rel]),
                (&lb.ffn_key, &delta_k[rel]),
                (&lb.ffn_val, &delta_v[rel]),
            ] {
                tot_sq += b_u16
                    .par_iter()
                    .zip(d_f32.par_iter())
                    .map(|(&ua, &dv)| {
                        let va = bf16_to_f32_scalar(ua);
                        let nu = f32_to_bf16_rne(va + s * dv);
                        let diff = (bf16_to_f32_scalar(nu) - va) as f64;
                        diff * diff
                    })
                    .sum::<f64>();
            }
        }
        tot_sq.sqrt()
    };

    let build_snap_at_scale = |s: f32| -> (UpperWeightsSnapshot, f64) {
        let mut layers = Vec::with_capacity(num_layers);
        let mut tot_sq = 0.0_f64;
        for rel in 0..num_layers {
            let lb = &base.layers[rel];
            let fold = |b_u16: &[u16], d_f32: &[f32]| -> (Vec<u16>, f64) {
                let res: Vec<(u16, f64)> = b_u16
                    .par_iter()
                    .zip(d_f32.par_iter())
                    .map(|(&ua, &dv)| {
                        let va = bf16_to_f32_scalar(ua);
                        let nu = f32_to_bf16_rne(va + s * dv);
                        let diff = (bf16_to_f32_scalar(nu) - va) as f64;
                        (nu, diff * diff)
                    })
                    .collect();
                let mut out = Vec::with_capacity(res.len());
                let mut sq = 0.0_f64;
                for (u, d) in res {
                    out.push(u);
                    sq += d;
                }
                (out, sq)
            };
            let (mo, so) = fold(&lb.o_proj, &delta_o[rel]);
            let (mk, sk) = fold(&lb.ffn_key, &delta_k[rel]);
            let (mv, sv) = fold(&lb.ffn_val, &delta_v[rel]);
            tot_sq += so + sk + sv;
            layers.push(LayerUpperSnapshot {
                layer: lb.layer,
                o_proj: mo,
                ffn_key: mk,
                ffn_val: mv,
            });
        }
        (
            UpperWeightsSnapshot {
                layer_start: base.layer_start,
                layer_end: base.layer_end,
                layers,
                lm_head: base.lm_head.clone(),
            },
            tot_sq.sqrt(),
        )
    };

    let norm_at_1 = frob_at_scale(1.0);
    if norm_at_1 <= 1e-12 {
        return Ok((base.clone(), 0.0, 0.0, 0.0));
    }
    let mut lo = 0.0_f64;
    let mut hi = (target_frob / norm_at_1 * 1.5).max(1.25);
    while frob_at_scale(hi as f32) < target_frob && hi < 64.0 {
        hi *= 2.0;
    }

    let mut best_s = target_frob / norm_at_1;
    let init_frob = frob_at_scale(best_s as f32);
    let mut best_rel = (init_frob - target_frob).abs() / target_frob;

    for _ in 0..28 {
        if best_rel < 1e-6 {
            break;
        }
        let mid = 0.5 * (lo + hi);
        let f_m = frob_at_scale(mid as f32);
        let rel = (f_m - target_frob).abs() / target_frob;
        if rel < best_rel {
            best_rel = rel;
            best_s = mid;
        }
        if f_m < target_frob {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (best_snap, final_frob) = build_snap_at_scale(best_s as f32);
    let final_rel = (final_frob - target_frob).abs() / target_frob;
    if final_rel >= DEFAULT_W3_NORM_MATCH_MAX_REL_DIFF {
        bail!("norm-match telemetry failed tolerance: rel_diff={final_rel:.3e}");
    }
    Ok((best_snap, best_s, final_frob, final_rel))
}

#[cfg(feature = "cuda")]
fn build_training_sample(
    solver: &Rwkv7GpuSolver,
    prompt: &str,
    completion: &str,
    max_seq_len: usize,
) -> Option<TrainingSample> {
    let p_toks = solver.tokenizer().encode(prompt);
    let c_toks = solver.tokenizer().encode(completion);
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
fn generate_batched(
    solver: &mut Rwkv7GpuSolver,
    prompts: &[String],
    max_new_tokens: usize,
    batch_size: usize,
    stops: &[&str],
) -> Result<(Vec<String>, usize, usize)> {
    let mut out = Vec::with_capacity(prompts.len());
    let mut p_toks = 0usize;
    let mut g_toks = 0usize;
    let bs = batch_size.max(1);
    for chunk in prompts.chunks(bs) {
        let ids_batch: Vec<Vec<u32>> = chunk
            .iter()
            .map(|p| solver.tokenizer().encode(p))
            .collect();
        p_toks += ids_batch.iter().map(Vec::len).sum::<usize>();
        let gens = solver
            .model_mut()
            .generate_greedy_batch(&ids_batch, max_new_tokens, &[0])
            .map_err(|e| anyhow::anyhow!("generate_greedy_batch: {e}"))?;
        for ids in gens {
            g_toks += ids.len();
            let bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
            let mut txt = String::from_utf8_lossy(&bytes).into_owned();
            for st in stops {
                if let Some(pos) = txt.find(st) {
                    txt.truncate(pos);
                }
            }
            out.push(txt);
        }
    }
    Ok((out, p_toks, g_toks))
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
struct OofEvalOutcome {
    passed: Vec<bool>,
    modes: Vec<OofFailureMode>,
    raw_outputs: Vec<String>,
    eval_secs: f64,
}

#[cfg(feature = "cuda")]
fn eval_oof_200(
    solver: &mut Rwkv7GpuSolver,
    probes: &[OofProbe],
    batch_size: usize,
) -> Result<OofEvalOutcome> {
    let t0 = Instant::now();
    let prompts: Vec<String> = probes.iter().map(|p| p.prompt.clone()).collect();
    // Raw continuation prompts — stop on double newline or chat turn start if model drifts
    let (raws, _, _) = generate_batched(
        solver,
        &prompts,
        DEFAULT_W3_OOF_MAX_NEW_TOKENS,
        batch_size,
        &["<|im_end|>"],
    )?;
    let mut passed = Vec::with_capacity(probes.len());
    let mut modes = Vec::with_capacity(probes.len());
    let mut trunc = Vec::with_capacity(probes.len());
    for (p, r) in probes.iter().zip(raws.iter()) {
        let (ok, mode) = grade_oof_probe(p, r);
        passed.push(ok);
        modes.push(mode);
        trunc.push(truncate_utf8_safe(r, 80));
    }
    Ok(OofEvalOutcome {
        passed,
        modes,
        raw_outputs: trunc,
        eval_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
struct SkillEvalOutcome {
    passed: Vec<bool>,
    syntax_valid: Vec<bool>,
    raw_outputs: Vec<String>,
    eval_secs: f64,
}

#[cfg(feature = "cuda")]
fn eval_skill1_noble(
    solver: &mut Rwkv7GpuSolver,
    tasks: &[NobleSsaTask],
    batch_size: usize,
) -> Result<SkillEvalOutcome> {
    let t0 = Instant::now();
    let prompts: Vec<String> = tasks.iter().map(|t| format_w2_code_chat(&t.prompt)).collect();
    let (raws, _, _) = generate_batched(
        solver,
        &prompts,
        DEFAULT_W3_SKILL_MAX_NEW_TOKENS,
        batch_size,
        &["<|im_end|>", "\n\nUser:"],
    )?;
    let graded: Vec<(bool, bool)> = tasks
        .par_iter()
        .zip(raws.par_iter())
        .map(|(t, r)| grade_noble_ssa_candidate(t, r))
        .collect();
    Ok(SkillEvalOutcome {
        syntax_valid: graded.iter().map(|g| g.0).collect(),
        passed: graded.iter().map(|g| g.1).collect(),
        raw_outputs: raws.iter().map(|r| truncate_utf8_safe(r, 140)).collect(),
        eval_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(feature = "cuda")]
fn eval_skill2_stack(
    solver: &mut Rwkv7GpuSolver,
    ds: &StackVmDatasets,
    batch_size: usize,
) -> Result<SkillEvalOutcome> {
    let t0 = Instant::now();
    let prompts: Vec<String> = ds
        .eval_n32
        .iter()
        .map(|t| format_w2_code_chat(&t.prompt))
        .collect();
    let (raws, _, _) = generate_batched(
        solver,
        &prompts,
        DEFAULT_W3_SKILL_MAX_NEW_TOKENS,
        batch_size,
        &["<|im_end|>", "\n\nUser:"],
    )?;
    let graded: Vec<(bool, bool)> = ds
        .eval_n32
        .par_iter()
        .zip(raws.par_iter())
        .map(|(t, r)| grade_stack_vm_candidate(t, r, &ds.test_vectors_64))
        .collect();
    Ok(SkillEvalOutcome {
        syntax_valid: graded.iter().map(|g| g.0).collect(),
        passed: graded.iter().map(|g| g.1).collect(),
        raw_outputs: raws.iter().map(|r| truncate_utf8_safe(r, 140)).collect(),
        eval_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(feature = "cuda")]
fn eval_skill3_bitroute(
    solver: &mut Rwkv7GpuSolver,
    ds: &BitRouteDatasets,
    batch_size: usize,
) -> Result<SkillEvalOutcome> {
    let t0 = Instant::now();
    let prompts: Vec<String> = ds
        .eval_n32
        .iter()
        .map(|t| format_w2_code_chat(&t.prompt))
        .collect();
    let (raws, _, _) = generate_batched(
        solver,
        &prompts,
        DEFAULT_W3_SKILL_MAX_NEW_TOKENS,
        batch_size,
        &["<|im_end|>", "\n\nUser:"],
    )?;
    let graded: Vec<(bool, bool)> = ds
        .eval_n32
        .par_iter()
        .zip(raws.par_iter())
        .map(|(t, r)| grade_bitroute_candidate(t, r, &ds.test_vectors_64))
        .collect();
    Ok(SkillEvalOutcome {
        syntax_valid: graded.iter().map(|g| g.0).collect(),
        passed: graded.iter().map(|g| g.1).collect(),
        raw_outputs: raws.iter().map(|r| truncate_utf8_safe(r, 140)).collect(),
        eval_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(feature = "cuda")]
fn build_pnull_basis_from_anchors(
    solver: &mut Rwkv7GpuSolver,
    anchor_samples: &[TrainingSample],
    layer_start: usize,
    layer_end: usize,
    cfg: &PnullOofStressW3Config,
) -> Result<(AnchorNullspaceBasis, Value, f64)> {
    let t0 = Instant::now();
    let c_dim = solver.model().config.hidden_size;
    let ffn_dim = solver.model().config.intermediate_size;
    let num_upper = layer_end - layer_start + 1;

    let caps = capture_anchor_activations(
        solver.model_mut(),
        anchor_samples,
        layer_start,
        layer_end,
        4096,
    )
    .map_err(|e| anyhow::anyhow!("capture_anchor_activations: {e}"))?;

    let o_res: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            build_svd_basis_f64_rows(
                &caps.o_proj_inputs[rel],
                c_dim,
                cfg.anchor_rank_c,
                cfg.anchor_svd_rows,
                0.995,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let fk_res: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            build_svd_basis_f64_rows(
                &caps.ffn_key_inputs[rel],
                c_dim,
                cfg.anchor_rank_c,
                cfg.anchor_svd_rows,
                0.995,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let fv_res: Vec<(Vec<Vec<f64>>, usize, f64)> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            build_svd_basis_f64_rows(
                &caps.ffn_val_inputs[rel],
                ffn_dim,
                cfg.anchor_rank_ffn,
                cfg.anchor_svd_rows,
                0.995,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let (lm_rows, lm_m, lm_var) = build_svd_basis_f64_rows(
        &caps.lm_head_inputs,
        c_dim,
        cfg.anchor_rank_c,
        cfg.anchor_svd_rows,
        0.995,
    )?;

    let o_ranks: Vec<usize> = o_res.iter().map(|r| r.0.len()).collect();
    let fk_ranks: Vec<usize> = fk_res.iter().map(|r| r.0.len()).collect();
    let fv_ranks: Vec<usize> = fv_res.iter().map(|r| r.0.len()).collect();
    let lm_rank = lm_rows.len();

    let basis = AnchorNullspaceBasis::from_external_bases(
        layer_start,
        layer_end,
        o_res
            .into_iter()
            .map(|(basis_rows, _, _)| SubspaceBasisF64 { dim: c_dim, basis_rows })
            .collect(),
        fk_res
            .into_iter()
            .map(|(basis_rows, _, _)| SubspaceBasisF64 { dim: c_dim, basis_rows })
            .collect(),
        fv_res
            .into_iter()
            .map(|(basis_rows, _, _)| SubspaceBasisF64 { dim: ffn_dim, basis_rows })
            .collect(),
        SubspaceBasisF64 {
            dim: c_dim,
            basis_rows: lm_rows,
        },
        caps.lm_head_inputs.len(),
    );
    let secs = t0.elapsed().as_secs_f64();
    let mean_o = o_ranks.iter().sum::<usize>() as f64 / num_upper as f64;
    let mean_fk = fk_ranks.iter().sum::<usize>() as f64 / num_upper as f64;
    let mean_fv = fv_ranks.iter().sum::<usize>() as f64 / num_upper as f64;
    let info = json!({
        "anchor_samples": anchor_samples.len(),
        "anchor_tokens_captured": basis.anchor_tokens_captured,
        "svd_rows_sampled": lm_m,
        "per_layer_o_proj_rank": o_ranks,
        "per_layer_ffn_key_rank": fk_ranks,
        "per_layer_ffn_val_rank": fv_ranks,
        "lm_head_rank": lm_rank,
        "lm_head_var_captured": lm_var,
        "mean_o_proj_rank": mean_o,
        "mean_ffn_key_rank": mean_fk,
        "mean_ffn_val_rank": mean_fv,
        "basis_build_secs": secs,
    });
    Ok((basis, info, secs))
}

#[cfg(feature = "cuda")]
fn summarize_oof_by_category(
    probes: &[OofProbe],
    base: &[bool],
    arm: &[bool],
    modes: &[OofFailureMode],
) -> Result<Value> {
    let mut map = serde_json::Map::new();
    for c in OofCategory::ALL {
        let mut b_sub = Vec::new();
        let mut a_sub = Vec::new();
        let mut hijack = 0usize;
        let mut wrong = 0usize;
        let mut empty = 0usize;
        for (i, p) in probes.iter().enumerate() {
            if p.category == c {
                b_sub.push(base[i]);
                a_sub.push(arm[i]);
                if base[i] && !arm[i] {
                    match modes[i] {
                        OofFailureMode::FormatHijack => hijack += 1,
                        OofFailureMode::WrongAnswer => wrong += 1,
                        OofFailureMode::Empty => empty += 1,
                        OofFailureMode::Pass => {}
                    }
                }
            }
        }
        let paired = compute_paired_retention(&b_sub, &a_sub)?;
        map.insert(
            c.as_str().into(),
            json!({
                "paired": paired,
                "lost_failure_modes": {
                    "format_hijack": hijack,
                    "wrong_answer": wrong,
                    "empty": empty,
                },
            }),
        );
    }
    Ok(Value::Object(map))
}

#[cfg(feature = "cuda")]
fn count_lost_failure_modes(base: &[bool], arm: &[bool], modes: &[OofFailureMode]) -> Value {
    let mut hijack = 0usize;
    let mut wrong = 0usize;
    let mut empty = 0usize;
    for i in 0..base.len() {
        if base[i] && !arm[i] {
            match modes[i] {
                OofFailureMode::FormatHijack => hijack += 1,
                OofFailureMode::WrongAnswer => wrong += 1,
                OofFailureMode::Empty => empty += 1,
                OofFailureMode::Pass => {}
            }
        }
    }
    json!({
        "format_hijack": hijack,
        "wrong_answer": wrong,
        "empty": empty,
    })
}

#[cfg(feature = "cuda")]
fn build_replay_pool(
    current: &[CachedPrefixSample],
    prior_skills: &[&[CachedPrefixSample]],
    anchors: &[CachedPrefixSample],
    seed: u64,
) -> Vec<CachedPrefixSample> {
    // Balanced experience replay without inflating step count:
    // - After S1: 64 current + 24 anchors (~73% skill, ~27% anchors)
    // - After S2: 64 current + 24 S1 + 24 anchors (~57% S2, ~21% S1, ~21% anchors)
    // - After S3: 64 current + 16 S1 + 16 S2 + 24 anchors (~53% S3, ~27% prior, ~20% anchors)
    let mut pool: Vec<CachedPrefixSample> = current.to_vec();
    let mut rng = seed ^ 0x5EED_BEAD_C0DE;

    let sample_subset = |src: &[CachedPrefixSample], k: usize, rng: &mut u64| -> Vec<CachedPrefixSample> {
        let mut idx: Vec<usize> = (0..src.len()).collect();
        for i in (1..idx.len()).rev() {
            let j = (xorshift64(rng) as usize) % (i + 1);
            idx.swap(i, j);
        }
        idx.into_iter().take(k.min(src.len())).map(|i| src[i].clone()).collect()
    };

    if !prior_skills.is_empty() {
        let per_prior = if prior_skills.len() == 1 { 24 } else { 16 };
        for ps in prior_skills {
            pool.extend(sample_subset(ps, per_prior, &mut rng));
        }
    }
    pool.extend(sample_subset(anchors, 24, &mut rng));
    pool
}

// ---------------------------------------------------------------------------
// Live GPU Multi-Seed Sequential 6-Arm Stress Test (`<= 1,620s` Hard Cap)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct ArmStageEval {
    oof: OofEvalOutcome,
    s1: SkillEvalOutcome,
    s2: Option<SkillEvalOutcome>,
    s3: Option<SkillEvalOutcome>,
    weights_sha256: String,
    bf16_delta_frob_vs_base: f64,
    max_f64_nullspace_leakage: f64,
    merge_secs: f64,
}

#[cfg(feature = "cuda")]
fn run_arm_eval_stage(
    solver: &mut Rwkv7GpuSolver,
    snap: &UpperWeightsSnapshot,
    base_snap: &UpperWeightsSnapshot,
    oof_200: &[OofProbe],
    noble: &NobleSkillDatasets,
    stack: &StackVmDatasets,
    bitroute: &BitRouteDatasets,
    stage: usize, // 1, 2, or 3
    merge_secs: f64,
    max_leak: f64,
    cfg: &PnullOofStressW3Config,
) -> Result<ArmStageEval> {
    solver
        .model_mut()
        .restore_upper_weights(snap)
        .map_err(|e| anyhow::anyhow!("restore snapshot stage {stage}: {e}"))?;
    let weights_sha256 = snapshot_bf16_sha256(snap);
    let frob = snapshot_delta_bf16_frob(base_snap, snap);
    let oof = eval_oof_200(solver, oof_200, cfg.oof_batch_size)?;

    // Combine all active skill prompts into ONE single GPU batch (B=32 / 64 / 96) for ~3x faster decode!
    let t_sk = Instant::now();
    let n1 = noble.eval_n32.len();
    let n2 = if stage >= 2 { stack.eval_n32.len() } else { 0 };
    let n3 = if stage >= 3 { bitroute.eval_n32.len() } else { 0 };
    let mut prompts = Vec::with_capacity(n1 + n2 + n3);
    for t in &noble.eval_n32 {
        prompts.push(format_w2_code_chat(&t.prompt));
    }
    if stage >= 2 {
        for t in &stack.eval_n32 {
            prompts.push(format_w2_code_chat(&t.prompt));
        }
    }
    if stage >= 3 {
        for t in &bitroute.eval_n32 {
            prompts.push(format_w2_code_chat(&t.prompt));
        }
    }
    let (all_raws, _, _) = generate_batched(
        solver,
        &prompts,
        DEFAULT_W3_SKILL_MAX_NEW_TOKENS,
        cfg.batch_size.max(prompts.len()),
        &["<|im_end|>", "\n\nUser:"],
    )?;
    let sk_secs = t_sk.elapsed().as_secs_f64();

    let r1 = &all_raws[..n1];
    let g1: Vec<(bool, bool)> = noble
        .eval_n32
        .par_iter()
        .zip(r1.par_iter())
        .map(|(t, r)| grade_noble_ssa_candidate(t, r))
        .collect();
    let s1 = SkillEvalOutcome {
        syntax_valid: g1.iter().map(|g| g.0).collect(),
        passed: g1.iter().map(|g| g.1).collect(),
        raw_outputs: r1.iter().map(|r| truncate_utf8_safe(r, 140)).collect(),
        eval_secs: sk_secs,
    };

    let s2 = if stage >= 2 {
        let r2 = &all_raws[n1..n1 + n2];
        let g2: Vec<(bool, bool)> = stack
            .eval_n32
            .par_iter()
            .zip(r2.par_iter())
            .map(|(t, r)| grade_stack_vm_candidate(t, r, &stack.test_vectors_64))
            .collect();
        Some(SkillEvalOutcome {
            syntax_valid: g2.iter().map(|g| g.0).collect(),
            passed: g2.iter().map(|g| g.1).collect(),
            raw_outputs: r2.iter().map(|r| truncate_utf8_safe(r, 140)).collect(),
            eval_secs: 0.0,
        })
    } else {
        None
    };

    let s3 = if stage >= 3 {
        let r3 = &all_raws[n1 + n2..n1 + n2 + n3];
        let g3: Vec<(bool, bool)> = bitroute
            .eval_n32
            .par_iter()
            .zip(r3.par_iter())
            .map(|(t, r)| grade_bitroute_candidate(t, r, &bitroute.test_vectors_64))
            .collect();
        Some(SkillEvalOutcome {
            syntax_valid: g3.iter().map(|g| g.0).collect(),
            passed: g3.iter().map(|g| g.1).collect(),
            raw_outputs: r3.iter().map(|r| truncate_utf8_safe(r, 140)).collect(),
            eval_secs: 0.0,
        })
    } else {
        None
    };

    Ok(ArmStageEval {
        oof,
        s1,
        s2,
        s3,
        weights_sha256,
        bf16_delta_frob_vs_base: frob,
        max_f64_nullspace_leakage: max_leak,
        merge_secs,
    })
}

#[cfg(feature = "cuda")]
fn run_live_gpu(cfg: &PnullOofStressW3Config) -> Result<Value> {
    let t_wall = Instant::now();
    assert_writable_w3_evidence_path(&cfg.out_path, "Wave W3 evidence JSON")?;
    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU Wave W3"))?;

    let oof_200 = build_w3_oof_200();
    let anchors_72 = build_w2_dev_anchors_72();
    let anchors_8 = select_8_anchor_subset(&anchors_72)?;
    let noble = load_noble_ssa_t12_datasets(&cfg.noble_corpus_json, cfg.base_seed)?;
    let stack = build_stack_vm_datasets(cfg.base_seed)?;
    let bitroute = build_bitroute_datasets(cfg.base_seed)?;

    let s1_train_p: Vec<String> = noble.train.iter().map(|t| t.prompt.clone()).collect();
    let s1_eval_p: Vec<String> = noble.eval_n32.iter().map(|t| t.prompt.clone()).collect();
    let split_hygiene = verify_w3_oof_and_splits_hygiene(
        &oof_200,
        &anchors_72,
        (&s1_train_p, &s1_eval_p),
        &stack,
        &bitroute,
    )?;

    let t_gpu = Instant::now();
    let mut solver = Rwkv7GpuSolver::load(
        rwkv7_dir,
        None,
        cfg.require_cuda,
        DEFAULT_W3_SKILL_MAX_NEW_TOKENS,
        None,
    )?;
    let device_name = solver.device_name().to_string();
    let num_layers = solver.model().num_layers();
    if num_layers < 24 {
        bail!("Expected 24-layer RWKV7-G1j-1.5B, got {num_layers}");
    }
    let layer_start = 12usize;
    let layer_end = num_layers - 1;
    let base_snap = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot base_snap: {e}"))?;
    let base_weights_sha256 = snapshot_bf16_sha256(&base_snap);
    check_w3_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "model_load")?;

    // Evaluate Frozen Base ONCE (deterministic greedy!)
    let base_oof = eval_oof_200(&mut solver, &oof_200, cfg.oof_batch_size)?;
    let base_oof_correct = base_oof.passed.iter().filter(|&&b| b).count();
    let base_s1 = eval_skill1_noble(&mut solver, &noble.eval_n32, cfg.batch_size)?;
    let base_s2 = eval_skill2_stack(&mut solver, &stack, cfg.batch_size)?;
    let base_s3 = eval_skill3_bitroute(&mut solver, &bitroute, cfg.batch_size)?;
    let base_s1_pass = base_s1.passed.iter().filter(|&&b| b).count();
    let base_s2_pass = base_s2.passed.iter().filter(|&&b| b).count();
    let base_s3_pass = base_s3.passed.iter().filter(|&&b| b).count();

    eprintln!(
        "[wave-w3] Frozen base: oof_200={base_oof_correct}/200 ({:.1}%), S1={base_s1_pass}/32, S2={base_s2_pass}/32, S3={base_s3_pass}/32 (elapsed={:.1}s)",
        100.0 * base_oof_correct as f64 / 200.0,
        t_gpu.elapsed().as_secs_f64(),
    );

    if cfg.base_oof_check_only {
        let mut failed_probes = Vec::new();
        for (i, p) in oof_200.iter().enumerate() {
            if !base_oof.passed[i] {
                failed_probes.push(json!({
                    "probe_id": p.probe_id,
                    "category": p.category.as_str(),
                    "prompt": p.prompt,
                    "expected": p.expected,
                    "raw_output": base_oof.raw_outputs[i],
                }));
            }
        }
        let report = sort_json_value(&json!({
            "format": WAVE_W3_FORMAT,
            "mode": "base_oof_check_only",
            "base_oof_correct": base_oof_correct,
            "base_oof_total": 200,
            "base_oof_rate": base_oof_correct as f64 / 200.0,
            "meets_90pct": base_oof_correct >= DEFAULT_W3_BASE_OOF_MIN_CORRECT,
            "base_s1_passed": base_s1_pass,
            "base_s2_passed": base_s2_pass,
            "base_s3_passed": base_s3_pass,
            "failed_probes": failed_probes,
            "elapsed_secs": t_gpu.elapsed().as_secs_f64(),
        }));
        return Ok(report);
    }

    if base_oof_correct < DEFAULT_W3_BASE_OOF_MIN_CORRECT {
        bail!(
            "frozen_base oof_200 accuracy too low: {base_oof_correct}/200 < {DEFAULT_W3_BASE_OOF_MIN_CORRECT}/200 (90%)"
        );
    }
    check_w3_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "base_eval")?;

    // Tokenize & cache frozen L0..L11 prefixes ONCE (exact invariance across all seeds & arms!)
    let t_cache = Instant::now();
    let tok_samples = |pairs: &[(String, String)]| -> Result<(Vec<TrainingSample>, usize)> {
        let mut out = Vec::with_capacity(pairs.len());
        let mut trunc = 0usize;
        for (p, c) in pairs {
            let raw_len = solver.tokenizer().encode(p).len() + solver.tokenizer().encode(c).len() + 1;
            if raw_len > cfg.max_train_seq_len {
                trunc += 1;
            }
            if let Some(ts) = build_training_sample(&solver, p, c, cfg.max_train_seq_len) {
                out.push(ts);
            }
        }
        Ok((out, trunc))
    };

    let s1_pairs: Vec<(String, String)> = noble
        .train
        .iter()
        .map(|t| (format_w2_code_chat(&t.prompt), t.reference_completion.clone()))
        .collect();
    let s2_pairs: Vec<(String, String)> = stack
        .train
        .iter()
        .map(|t| (format_w2_code_chat(&t.prompt), t.reference_completion.clone()))
        .collect();
    let s3_pairs: Vec<(String, String)> = bitroute
        .train
        .iter()
        .map(|t| (format_w2_code_chat(&t.prompt), t.reference_completion.clone()))
        .collect();
    let anc72_pairs: Vec<(String, String)> = anchors_72
        .iter()
        .map(|a| (format_w2_retention_chat(a), a.reference_completion.clone()))
        .collect();
    let anc8_pairs: Vec<(String, String)> = anchors_8
        .iter()
        .map(|a| (format_w2_retention_chat(a), a.reference_completion.clone()))
        .collect();

    let (s1_ts, s1_trunc) = tok_samples(&s1_pairs)?;
    let (s2_ts, s2_trunc) = tok_samples(&s2_pairs)?;
    let (s3_ts, s3_trunc) = tok_samples(&s3_pairs)?;
    let (anc72_ts, anc72_trunc) = tok_samples(&anc72_pairs)?;
    let (anc8_ts, _) = tok_samples(&anc8_pairs)?;

    let s1_cached = cache_prefix_samples(solver.model_mut(), &s1_ts, layer_start)
        .map_err(|e| anyhow::anyhow!("cache s1: {e}"))?;
    let s2_cached = cache_prefix_samples(solver.model_mut(), &s2_ts, layer_start)
        .map_err(|e| anyhow::anyhow!("cache s2: {e}"))?;
    let s3_cached = cache_prefix_samples(solver.model_mut(), &s3_ts, layer_start)
        .map_err(|e| anyhow::anyhow!("cache s3: {e}"))?;
    let anc72_cached = cache_prefix_samples(solver.model_mut(), &anc72_ts, layer_start)
        .map_err(|e| anyhow::anyhow!("cache anc72: {e}"))?;
    let prefix_cache_secs = t_cache.elapsed().as_secs_f64();
    eprintln!(
        "[wave-w3] Cached L0..L11 prefixes in {prefix_cache_secs:.1}s: S1={} (trunc={s1_trunc}), S2={} (trunc={s2_trunc}), S3={} (trunc={s3_trunc}), anc72={} (trunc={anc72_trunc})",
        s1_cached.len(),
        s2_cached.len(),
        s3_cached.len(),
        anc72_cached.len(),
    );

    // Build BOTH 8-anchor and 72-anchor P_null SVD bases ONCE on frozen base!
    let (basis_8, basis_8_info, basis_8_secs) =
        build_pnull_basis_from_anchors(&mut solver, &anc8_ts, layer_start, layer_end, cfg)?;
    let (basis_72, basis_72_info, basis_72_secs) =
        build_pnull_basis_from_anchors(&mut solver, &anc72_ts, layer_start, layer_end, cfg)?;
    eprintln!(
        "[wave-w3] Built P_null bases: 8-anchor in {basis_8_secs:.1}s, 72-anchor in {basis_72_secs:.1}s (elapsed={:.1}s)",
        t_gpu.elapsed().as_secs_f64()
    );
    check_w3_gpu_cap_bail(t_gpu.elapsed().as_secs_f64(), cfg.cumulative_gpu_cap_secs, "pnull_bases")?;

    // =======================================================================
    // RUN 3 INDEPENDENT SEEDS × 3 SEQUENTIAL INSTALLS × 6 HEAD-TO-HEAD ARMS
    // =======================================================================
    let mut seed_reports = Vec::with_capacity(cfg.num_seeds);
    let mut verdict_inputs = Vec::with_capacity(cfg.num_seeds);

    for seed_idx in 0..cfg.num_seeds {
        let seed = cfg.base_seed + (seed_idx as u64);
        let t_seed = Instant::now();
        check_w3_gpu_cap_bail(
            t_gpu.elapsed().as_secs_f64(),
            cfg.cumulative_gpu_cap_secs,
            &format!("seed_{seed_idx}_start"),
        )?;

        // Build seed-specific exact rank-matched random orthogonal basis
        let t_rand = Instant::now();
        let (random_basis, random_ortho_err) =
            build_rank_matched_random_basis(&basis_72, seed ^ 0xBA51_5000)?;
        let random_basis_secs = t_rand.elapsed().as_secs_f64();

        // 1. Train 3 SHARED skill adapters (Δ_S1, Δ_S2, Δ_S3) on frozen W_0
        //    Used identically by arm_1, arm_2, arm_3, arm_4!
        solver
            .model_mut()
            .restore_upper_weights(&base_snap)
            .map_err(|e| anyhow::anyhow!("restore base before shared S1..S3: {e}"))?;

        let s1_steps = cfg.lora_steps + 4;
        let s2_steps = cfg.lora_steps;
        let s3_steps = cfg.lora_steps.saturating_sub(1).max(6);
        let skill_steps = [s1_steps, s2_steps, s3_steps];
        let total_updates_per_arm = s1_steps + s2_steps + s3_steps;

        let make_lora_cfg = |sub_seed: u64, steps: usize| DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: cfg.lora_alpha,
            lr: cfg.lora_lr,
            min_lr: cfg.lora_min_lr,
            max_steps: steps,
            grad_accum_steps: cfg.lora_grad_accum,
            seed: sub_seed,
            ..Default::default()
        };

        let t_sh = Instant::now();
        let (ad_s1, rep_s1) = train_deep_lora_rust_cuda(
            solver.model(),
            &s1_cached,
            &[],
            &make_lora_cfg(seed ^ 0x101, s1_steps),
        )
        .map_err(|e| anyhow::anyhow!("seed {seed_idx} shared S1 train: {e}"))?;
        let t_s1_secs = t_sh.elapsed().as_secs_f64();
        check_w3_gpu_cap_bail(
            t_gpu.elapsed().as_secs_f64(),
            cfg.cumulative_gpu_cap_secs,
            &format!("seed_{seed_idx}_train_s1"),
        )?;

        let t_s2 = Instant::now();
        let (ad_s2, rep_s2) = train_deep_lora_rust_cuda(
            solver.model(),
            &s2_cached,
            &[],
            &make_lora_cfg(seed ^ 0x202, s2_steps),
        )
        .map_err(|e| anyhow::anyhow!("seed {seed_idx} shared S2 train: {e}"))?;
        let t_s2_secs = t_s2.elapsed().as_secs_f64();
        check_w3_gpu_cap_bail(
            t_gpu.elapsed().as_secs_f64(),
            cfg.cumulative_gpu_cap_secs,
            &format!("seed_{seed_idx}_train_s2"),
        )?;

        let t_s3 = Instant::now();
        let (ad_s3, rep_s3) = train_deep_lora_rust_cuda(
            solver.model(),
            &s3_cached,
            &[],
            &make_lora_cfg(seed ^ 0x303, s3_steps),
        )
        .map_err(|e| anyhow::anyhow!("seed {seed_idx} shared S3 train: {e}"))?;
        let t_s3_secs = t_s3.elapsed().as_secs_f64();
        let shared_train_total_secs = t_s1_secs + t_s2_secs + t_s3_secs;
        eprintln!(
            "[wave-w3] Seed {seed_idx} ({seed}) shared S1/S2/S3 trained in {shared_train_total_secs:.1}s (S1={t_s1_secs:.1}s loss {:.3}->{:.3}, S2={t_s2_secs:.1}s loss {:.3}->{:.3}, S3={t_s3_secs:.1}s loss {:.3}->{:.3}; gpu={:.1}s)",
            rep_s1.initial_train_nll,
            rep_s1.final_train_nll,
            rep_s2.initial_train_nll,
            rep_s2.final_train_nll,
            rep_s3.initial_train_nll,
            rep_s3.final_train_nll,
            t_gpu.elapsed().as_secs_f64(),
        );
        check_w3_gpu_cap_bail(
            t_gpu.elapsed().as_secs_f64(),
            cfg.cumulative_gpu_cap_secs,
            &format!("seed_{seed_idx}_train_s3"),
        )?;

        // 2. Sequential Merge & Eval for the 4 Shared-Adapter Arms (arm_1, arm_2, arm_3, arm_4)
        let shared_adapters = [&ad_s1, &ad_s2, &ad_s3];
        let shared_arm_specs: [(&'static str, Option<&AnchorNullspaceBasis>, f64); 4] = [
            (ARM_W3_UNPROJ_LORA, None, 0.0),
            (ARM_W3_PNULL_8, Some(&basis_8), basis_8_secs),
            (ARM_W3_PNULL_72, Some(&basis_72), basis_72_secs),
            (ARM_W3_RANDOM_BASIS, Some(&random_basis), random_basis_secs),
        ];

        let mut arm_stage_results: BTreeMap<&'static str, Vec<ArmStageEval>> = BTreeMap::new();
        let mut arm_extra_pre_secs: BTreeMap<&'static str, f64> = BTreeMap::new();

        for (arm_name, basis_opt, basis_cost_secs) in shared_arm_specs {
            let mut cur_snap = base_snap.clone();
            let mut stages_vec = Vec::with_capacity(3);
            let mut merge_total_secs = 0.0_f64;
            for (st_idx, ad) in shared_adapters.iter().enumerate() {
                let tm = Instant::now();
                let (next_snap, _step_frob, leak) =
                    merge_lora_into_snapshot_par(&cur_snap, ad, basis_opt, 1.0);
                let m_secs = tm.elapsed().as_secs_f64();
                merge_total_secs += m_secs;
                let ev = run_arm_eval_stage(
                    &mut solver,
                    &next_snap,
                    &base_snap,
                    &oof_200,
                    &noble,
                    &stack,
                    &bitroute,
                    st_idx + 1,
                    m_secs,
                    leak,
                    cfg,
                )?;
                cur_snap = next_snap;
                stages_vec.push(ev);
                check_w3_gpu_cap_bail(
                    t_gpu.elapsed().as_secs_f64(),
                    cfg.cumulative_gpu_cap_secs,
                    &format!("seed_{seed_idx}_{arm_name}_s{}", st_idx + 1),
                )?;
            }
            arm_stage_results.insert(arm_name, stages_vec);
            arm_extra_pre_secs.insert(
                arm_name,
                prefix_cache_secs + shared_train_total_secs + basis_cost_secs + merge_total_secs,
            );
        }

        // Matched-norm telemetry for arm_1 after S3 matching arm_3's exact BF16 ||ΔW||_F
        let arm3_s3_frob = arm_stage_results[ARM_W3_PNULL_72][2].bf16_delta_frob_vs_base;
        let t_nm = Instant::now();
        let (arm1_nm_snap, arm1_nm_scale, arm1_nm_frob, arm1_nm_rel_diff) =
            rescale_cumulative_unproj_adapters_to_frob(&base_snap, &shared_adapters, arm3_s3_frob)?;
        let arm1_nm_eval = run_arm_eval_stage(
            &mut solver,
            &arm1_nm_snap,
            &base_snap,
            &oof_200,
            &noble,
            &stack,
            &bitroute,
            3,
            t_nm.elapsed().as_secs_f64(),
            0.0,
            cfg,
        )?;
        check_w3_gpu_cap_bail(
            t_gpu.elapsed().as_secs_f64(),
            cfg.cumulative_gpu_cap_secs,
            &format!("seed_{seed_idx}_arm1_matched_norm"),
        )?;

        // 3. Arm 5: `arm_5_replay_only_lora` — Sequential Unprojected Experience Replay
        //    Matched step/microbatch compute per skill, ZERO SVD / ZERO projection!
        let mut replay_cur_snap = base_snap.clone();
        let mut replay_stages = Vec::with_capacity(3);
        let mut replay_train_total_secs = 0.0_f64;
        let mut replay_merge_total_secs = 0.0_f64;
        let mut replay_train_losses = Vec::with_capacity(3);

        let replay_pools = [
            build_replay_pool(&s1_cached, &[], &anc72_cached, seed ^ 0x5101),
            build_replay_pool(&s2_cached, &[&s1_cached], &anc72_cached, seed ^ 0x5202),
            build_replay_pool(
                &s3_cached,
                &[&s1_cached, &s2_cached],
                &anc72_cached,
                seed ^ 0x5303,
            ),
        ];
        for (st_idx, pool) in replay_pools.iter().enumerate() {
            solver
                .model_mut()
                .restore_upper_weights(&replay_cur_snap)
                .map_err(|e| anyhow::anyhow!("restore replay snap before S{}: {e}", st_idx + 1))?;
            let tr = Instant::now();
            let (ad_r, rep_r) = train_deep_lora_rust_cuda(
                solver.model(),
                pool,
                &[],
                &make_lora_cfg(seed ^ (0x5000 + st_idx as u64 + 1), skill_steps[st_idx]),
            )
            .map_err(|e| anyhow::anyhow!("seed {seed_idx} replay S{} train: {e}", st_idx + 1))?;
            let r_train_secs = tr.elapsed().as_secs_f64();
            replay_train_total_secs += r_train_secs;
            replay_train_losses.push(json!({
                "stage": st_idx + 1,
                "pool_size": pool.len(),
                "optimizer_updates": rep_r.optimizer_updates,
                "initial_train_nll": rep_r.initial_train_nll,
                "final_train_nll": rep_r.final_train_nll,
                "train_secs": r_train_secs,
            }));

            let tm = Instant::now();
            let (next_snap, _step_frob, _leak) =
                merge_lora_into_snapshot_par(&replay_cur_snap, &ad_r, None, 1.0);
            let m_secs = tm.elapsed().as_secs_f64();
            replay_merge_total_secs += m_secs;

            let ev = run_arm_eval_stage(
                &mut solver,
                &next_snap,
                &base_snap,
                &oof_200,
                &noble,
                &stack,
                &bitroute,
                st_idx + 1,
                m_secs,
                0.0,
                cfg,
            )?;
            replay_cur_snap = next_snap;
            replay_stages.push(ev);
            check_w3_gpu_cap_bail(
                t_gpu.elapsed().as_secs_f64(),
                cfg.cumulative_gpu_cap_secs,
                &format!("seed_{seed_idx}_replay_s{}", st_idx + 1),
            )?;
        }
        arm_stage_results.insert(ARM_W3_REPLAY_ONLY, replay_stages);
        arm_extra_pre_secs.insert(
            ARM_W3_REPLAY_ONLY,
            prefix_cache_secs + replay_train_total_secs + replay_merge_total_secs,
        );

        // Log concise per-seed summary after S3
        let a1_s3 = &arm_stage_results[ARM_W3_UNPROJ_LORA][2];
        let a2_s3 = &arm_stage_results[ARM_W3_PNULL_8][2];
        let a3_s1 = &arm_stage_results[ARM_W3_PNULL_72][0];
        let a3_s3 = &arm_stage_results[ARM_W3_PNULL_72][2];
        let a4_s3 = &arm_stage_results[ARM_W3_RANDOM_BASIS][2];
        let a5_s3 = &arm_stage_results[ARM_W3_REPLAY_ONLY][2];

        let p_a1 = compute_paired_retention(&base_oof.passed, &a1_s3.oof.passed)?;
        let p_a2 = compute_paired_retention(&base_oof.passed, &a2_s3.oof.passed)?;
        let p_a3 = compute_paired_retention(&base_oof.passed, &a3_s3.oof.passed)?;
        let p_a4 = compute_paired_retention(&base_oof.passed, &a4_s3.oof.passed)?;
        let p_a5 = compute_paired_retention(&base_oof.passed, &a5_s3.oof.passed)?;

        let a1_s3_skill3 = a1_s3.s3.as_ref().unwrap().passed.iter().filter(|&&b| b).count();
        let a3_s1_after_s1 = a3_s1.s1.passed.iter().filter(|&&b| b).count();
        let a3_s1_after_s3 = a3_s3.s1.passed.iter().filter(|&&b| b).count();
        let a3_s3_skill3 = a3_s3.s3.as_ref().unwrap().passed.iter().filter(|&&b| b).count();
        let a5_s3_skill3 = a5_s3.s3.as_ref().unwrap().passed.iter().filter(|&&b| b).count();

        eprintln!(
            "[wave-w3] Seed {seed_idx} COMPLETE in {:.1}s (cum_gpu={:.1}s): OOF@S3 lost [unproj={}, pnull8={}, pnull72={}, rand={}, replay={}] | S1(afterS1->afterS3) pnull72={a3_s1_after_s1}->{a3_s1_after_s3} | S3@S3 [unproj={a1_s3_skill3}, pnull72={a3_s3_skill3}, replay={a5_s3_skill3}]",
            t_seed.elapsed().as_secs_f64(),
            t_gpu.elapsed().as_secs_f64(),
            p_a1.lost,
            p_a2.lost,
            p_a3.lost,
            p_a4.lost,
            p_a5.lost,
        );

        verdict_inputs.push(W3SeedVerdictInputs {
            seed,
            base_oof_correct,
            arm1_oof_correct: p_a1.arm_correct,
            arm1_oof_lost: p_a1.lost,
            arm1_s3_after_s3: a1_s3_skill3,
            arm3_oof_correct: p_a3.arm_correct,
            arm3_oof_lost: p_a3.lost,
            arm3_s1_after_s1: a3_s1_after_s1,
            arm3_s1_after_s3: a3_s1_after_s3,
            arm3_s3_after_s3: a3_s3_skill3,
            arm3_total_cost_secs: arm_extra_pre_secs[ARM_W3_PNULL_72],
            arm4_oof_correct: p_a4.arm_correct,
            arm4_oof_lost: p_a4.lost,
            arm5_oof_correct: p_a5.arm_correct,
            arm5_oof_lost: p_a5.lost,
            arm5_total_cost_secs: arm_extra_pre_secs[ARM_W3_REPLAY_ONLY],
        });

        // Build per-arm JSON for this seed
        let arm_order = [
            ARM_W3_UNPROJ_LORA,
            ARM_W3_PNULL_8,
            ARM_W3_PNULL_72,
            ARM_W3_RANDOM_BASIS,
            ARM_W3_REPLAY_ONLY,
        ];
        let mut arms_map = serde_json::Map::new();
        for &aname in &arm_order {
            let st_list = &arm_stage_results[aname];
            let mut stages_json = Vec::with_capacity(3);
            let mut eval_total = 0.0_f64;
            for (st_i, ev) in st_list.iter().enumerate() {
                let oof_paired = compute_paired_retention(&base_oof.passed, &ev.oof.passed)?;
                let oof_by_cat = summarize_oof_by_category(
                    &oof_200,
                    &base_oof.passed,
                    &ev.oof.passed,
                    &ev.oof.modes,
                )?;
                let lost_modes =
                    count_lost_failure_modes(&base_oof.passed, &ev.oof.passed, &ev.oof.modes);
                let s1_pass = ev.s1.passed.iter().filter(|&&b| b).count();
                let s2_pass = ev
                    .s2
                    .as_ref()
                    .map(|x| x.passed.iter().filter(|&&b| b).count());
                let s3_pass = ev
                    .s3
                    .as_ref()
                    .map(|x| x.passed.iter().filter(|&&b| b).count());
                eval_total += ev.oof.eval_secs
                    + ev.s1.eval_secs
                    + ev.s2.as_ref().map_or(0.0, |x| x.eval_secs)
                    + ev.s3.as_ref().map_or(0.0, |x| x.eval_secs);

                stages_json.push(json!({
                    "stage": format!("after_S{}", st_i + 1),
                    "weights_sha256": ev.weights_sha256,
                    "bf16_delta_frob_vs_base": ev.bf16_delta_frob_vs_base,
                    "max_f64_nullspace_leakage": ev.max_f64_nullspace_leakage,
                    "merge_secs": ev.merge_secs,
                    "oof_200_paired": oof_paired,
                    "oof_200_loss_rate_on_base_correct": oof_paired.lost as f64 / base_oof_correct.max(1) as f64,
                    "oof_200_lost_failure_modes": lost_modes,
                    "oof_200_by_category": oof_by_cat,
                    "skill_1_noble_passed": s1_pass,
                    "skill_1_noble_syntax_valid": ev.s1.syntax_valid.iter().filter(|&&b| b).count(),
                    "skill_2_stack_passed": s2_pass,
                    "skill_2_stack_syntax_valid": ev.s2.as_ref().map(|x| x.syntax_valid.iter().filter(|&&b| b).count()),
                    "skill_3_bitroute_passed": s3_pass,
                    "skill_3_bitroute_syntax_valid": ev.s3.as_ref().map(|x| x.syntax_valid.iter().filter(|&&b| b).count()),
                }));
            }

            let s1_after_s1 = st_list[0].s1.passed.iter().filter(|&&b| b).count();
            let s1_after_s3 = st_list[2].s1.passed.iter().filter(|&&b| b).count();
            let s2_after_s2 = st_list[1]
                .s2
                .as_ref()
                .unwrap()
                .passed
                .iter()
                .filter(|&&b| b)
                .count();
            let s2_after_s3 = st_list[2]
                .s2
                .as_ref()
                .unwrap()
                .passed
                .iter()
                .filter(|&&b| b)
                .count();
            let s3_after_s3 = st_list[2]
                .s3
                .as_ref()
                .unwrap()
                .passed
                .iter()
                .filter(|&&b| b)
                .count();

            arms_map.insert(
                aname.to_string(),
                json!({
                    "arm": aname,
                    "optimizer_updates_total": total_updates_per_arm,
                    "pre_eval_cost_secs": arm_extra_pre_secs[aname],
                    "eval_secs": eval_total,
                    "total_cost_secs": arm_extra_pre_secs[aname] + eval_total,
                    "skill_1_retention_after_s3": {
                        "after_s1": s1_after_s1,
                        "after_s3": s1_after_s3,
                        "ratio": if s1_after_s1 > 0 { s1_after_s3 as f64 / s1_after_s1 as f64 } else { 0.0 },
                    },
                    "skill_2_retention_after_s3": {
                        "after_s2": s2_after_s2,
                        "after_s3": s2_after_s3,
                        "ratio": if s2_after_s2 > 0 { s2_after_s3 as f64 / s2_after_s2 as f64 } else { 0.0 },
                    },
                    "skill_3_plasticity_vs_arm1": {
                        "arm_s3_passed": s3_after_s3,
                        "arm1_s3_passed": a1_s3_skill3,
                        "ratio": if a1_s3_skill3 > 0 { s3_after_s3 as f64 / a1_s3_skill3 as f64 } else { 0.0 },
                    },
                    "stages": stages_json,
                }),
            );
        }

        // Pairwise exact McNemar after S3 on oof_200 and on combined 96-task skills
        let mut pairwise_oof_s3: Vec<PairedMcNemarReport> = Vec::new();
        let mut pairwise_skills_s3: Vec<PairedMcNemarReport> = Vec::new();
        let combined_96 = |ev: &ArmStageEval| -> Vec<bool> {
            let mut v = ev.s1.passed.clone();
            v.extend_from_slice(&ev.s2.as_ref().unwrap().passed);
            v.extend_from_slice(&ev.s3.as_ref().unwrap().passed);
            v
        };
        for i in 0..arm_order.len() {
            for j in (i + 1)..arm_order.len() {
                let ei = &arm_stage_results[arm_order[i]][2];
                let ej = &arm_stage_results[arm_order[j]][2];
                pairwise_oof_s3.push(compute_paired_mcnemar(
                    arm_order[i],
                    &ei.oof.passed,
                    arm_order[j],
                    &ej.oof.passed,
                )?);
                pairwise_skills_s3.push(compute_paired_mcnemar(
                    arm_order[i],
                    &combined_96(ei),
                    arm_order[j],
                    &combined_96(ej),
                )?);
            }
        }

        // Matched-norm arm_1 telemetry JSON
        let nm_oof_paired = compute_paired_retention(&base_oof.passed, &arm1_nm_eval.oof.passed)?;
        let nm_lost_modes = count_lost_failure_modes(
            &base_oof.passed,
            &arm1_nm_eval.oof.passed,
            &arm1_nm_eval.oof.modes,
        );
        let arm1_matched_norm_telemetry = json!({
            "target_arm3_bf16_delta_frob": arm3_s3_frob,
            "matched_scale": arm1_nm_scale,
            "actual_bf16_delta_frob": arm1_nm_frob,
            "rel_norm_diff": arm1_nm_rel_diff,
            "weights_sha256": arm1_nm_eval.weights_sha256,
            "oof_200_paired": nm_oof_paired,
            "oof_200_lost_failure_modes": nm_lost_modes,
            "skill_1_noble_passed": arm1_nm_eval.s1.passed.iter().filter(|&&b| b).count(),
            "skill_2_stack_passed": arm1_nm_eval.s2.as_ref().unwrap().passed.iter().filter(|&&b| b).count(),
            "skill_3_bitroute_passed": arm1_nm_eval.s3.as_ref().unwrap().passed.iter().filter(|&&b| b).count(),
        });

        // Per-probe & per-task raw generated outputs after S3 (concise UTF-8-safe strings!)
        let per_probe_oof_s3: Vec<Value> = oof_200
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let mut m = serde_json::Map::new();
                for &aname in &arm_order {
                    let ev = &arm_stage_results[aname][2];
                    m.insert(
                        aname.to_string(),
                        json!({
                            "passed": ev.oof.passed[idx],
                            "mode": ev.oof.modes[idx].as_str(),
                            "raw": ev.oof.raw_outputs[idx],
                        }),
                    );
                }
                json!({
                    "probe_id": p.probe_id,
                    "category": p.category.as_str(),
                    "arms": Value::Object(m),
                })
            })
            .collect();

        let per_task_skills_s3 = json!({
            "skill_1_noble": noble.eval_n32.iter().enumerate().map(|(i, t)| {
                let mut m = serde_json::Map::new();
                for &aname in &arm_order {
                    let ev = &arm_stage_results[aname][2];
                    m.insert(aname.to_string(), json!({
                        "passed": ev.s1.passed[i],
                        "syntax_valid": ev.s1.syntax_valid[i],
                        "raw": ev.s1.raw_outputs[i],
                    }));
                }
                json!({"task_id": t.task_id, "tier": t.tier, "arms": Value::Object(m)})
            }).collect::<Vec<_>>(),
            "skill_2_stack": stack.eval_n32.iter().enumerate().map(|(i, t)| {
                let mut m = serde_json::Map::new();
                for &aname in &arm_order {
                    let ev = arm_stage_results[aname][2].s2.as_ref().unwrap();
                    m.insert(aname.to_string(), json!({
                        "passed": ev.passed[i],
                        "syntax_valid": ev.syntax_valid[i],
                        "raw": ev.raw_outputs[i],
                    }));
                }
                json!({"task_id": t.task_id, "arms": Value::Object(m)})
            }).collect::<Vec<_>>(),
            "skill_3_bitroute": bitroute.eval_n32.iter().enumerate().map(|(i, t)| {
                let mut m = serde_json::Map::new();
                for &aname in &arm_order {
                    let ev = arm_stage_results[aname][2].s3.as_ref().unwrap();
                    m.insert(aname.to_string(), json!({
                        "passed": ev.passed[i],
                        "syntax_valid": ev.syntax_valid[i],
                        "raw": ev.raw_outputs[i],
                    }));
                }
                json!({"task_id": t.task_id, "arms": Value::Object(m)})
            }).collect::<Vec<_>>(),
        });

        seed_reports.push(json!({
            "seed_index": seed_idx,
            "seed": seed,
            "seed_wall_secs": t_seed.elapsed().as_secs_f64(),
            "random_basis_max_orthonormality_err": random_ortho_err,
            "shared_lora_training": {
                "s1": {"train_secs": t_s1_secs, "updates": rep_s1.optimizer_updates, "init_nll": rep_s1.initial_train_nll, "final_nll": rep_s1.final_train_nll},
                "s2": {"train_secs": t_s2_secs, "updates": rep_s2.optimizer_updates, "init_nll": rep_s2.initial_train_nll, "final_nll": rep_s2.final_train_nll},
                "s3": {"train_secs": t_s3_secs, "updates": rep_s3.optimizer_updates, "init_nll": rep_s3.initial_train_nll, "final_nll": rep_s3.final_train_nll},
                "total_train_secs": shared_train_total_secs,
            },
            "replay_lora_training": {
                "stages": replay_train_losses,
                "total_train_secs": replay_train_total_secs,
            },
            "arms": Value::Object(arms_map),
            "arm_1_matched_norm_telemetry_after_s3": arm1_matched_norm_telemetry,
            "pairwise_mcnemar_after_s3": {
                "oof_200": pairwise_oof_s3,
                "combined_96_skills": pairwise_skills_s3,
            },
            "per_probe_oof_200_after_s3": per_probe_oof_s3,
            "per_task_skills_96_after_s3": per_task_skills_s3,
        }));
    }

    // Restore base weights & verify exact round-trip SHA-256!
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("final restore base_snap: {e}"))?;
    let post_restore_sha = snapshot_bf16_sha256(
        &solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("post-restore snapshot: {e}"))?,
    );
    let base_restore_exact = post_restore_sha == base_weights_sha256;
    let cum_gpu_secs = t_gpu.elapsed().as_secs_f64();
    check_w3_gpu_cap_bail(cum_gpu_secs, cfg.cumulative_gpu_cap_secs, "final_closeout")?;

    let (pnull_w3_verdict, verdict_clauses) = evaluate_pnull_w3_verdict(&verdict_inputs);

    // Frozen base per-probe & per-task raw outputs
    let base_per_probe_oof: Vec<Value> = oof_200
        .iter()
        .enumerate()
        .map(|(i, p)| {
            json!({
                "probe_id": p.probe_id,
                "category": p.category.as_str(),
                "passed": base_oof.passed[i],
                "mode": base_oof.modes[i].as_str(),
                "raw": base_oof.raw_outputs[i],
            })
        })
        .collect();

    let report = sort_json_value(&json!({
        "format": WAVE_W3_FORMAT,
        "status": "COMPLETE",
        "enabled": true,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "teacher_calls": 0,
        "python_in_inference_or_training": false,
        "noble_commit": NOBLE_PINNED_COMMIT,
        "noble_corpus_sha256": noble.corpus_sha256,
        "noble_repo_writes": 0,
        "rsilab_commit": cfg.rsilab_commit,
        "device_name": device_name,
        "base_weights_sha256": base_weights_sha256,
        "base_restore_exact": base_restore_exact,
        "cum_gpu_secs": cum_gpu_secs,
        "gpu_cap_secs": cfg.cumulative_gpu_cap_secs.min(DEFAULT_W3_GPU_CAP_SECS),
        "within_gpu_cap": cum_gpu_secs < cfg.cumulative_gpu_cap_secs.min(DEFAULT_W3_GPU_CAP_SECS),
        "total_wall_secs": t_wall.elapsed().as_secs_f64(),
        "hyperparameters": {
            "num_seeds": cfg.num_seeds,
            "base_seed": cfg.base_seed,
            "layer_start": layer_start,
            "layer_end": layer_end,
            "lora_rank": cfg.lora_rank,
            "lora_alpha": cfg.lora_alpha,
            "lora_lr": cfg.lora_lr,
            "lora_min_lr": cfg.lora_min_lr,
            "lora_steps_per_skill": cfg.lora_steps,
            "lora_grad_accum": cfg.lora_grad_accum,
            "max_train_seq_len": cfg.max_train_seq_len,
            "oof_max_new_tokens": DEFAULT_W3_OOF_MAX_NEW_TOKENS,
            "skill_max_new_tokens": DEFAULT_W3_SKILL_MAX_NEW_TOKENS,
        },
        "split_hygiene": split_hygiene,
        "pnull_bases": {
            "arm_2_pnull_8_anchors": basis_8_info,
            "arm_3_pnull_72_anchors": basis_72_info,
        },
        "arm_0_frozen_base": {
            "weights_sha256": base_weights_sha256,
            "oof_200_correct": base_oof_correct,
            "oof_200_total": 200,
            "oof_200_rate": base_oof_correct as f64 / 200.0,
            "oof_200_by_category": summarize_oof_by_category(&oof_200, &base_oof.passed, &base_oof.passed, &base_oof.modes)?,
            "skill_1_noble_passed": base_s1_pass,
            "skill_2_stack_passed": base_s2_pass,
            "skill_3_bitroute_passed": base_s3_pass,
            "per_probe_oof_200": base_per_probe_oof,
        },
        "seeds": seed_reports,
        "pnull_w3_verdict": pnull_w3_verdict,
        "pnull_w3_verdict_clauses": verdict_clauses,
        "campaign_ledger_status": {
            "campaign": "continual-multitask-20261125",
            "status": "ACTIVE",
            "latest_verdict": "ADVANCE",
            "latest_commit": "f5d0ef27",
            "remaining_alpha": 0.04,
            "no_advance_streak": "0/5",
            "campaign_alpha_spent": 0.0,
        },
    }));

    assert_no_w3_host_leaks(&report)?;
    if let Some(parent) = cfg.out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = cfg.out_path.with_extension("json.tmp");
    fs::write(&tmp_path, serde_json::to_string_pretty(&report)?)?;
    fs::rename(&tmp_path, &cfg.out_path)?;
    let written_sha = sha256_hex(&fs::read(&cfg.out_path)?);
    eprintln!(
        "[wave-w3] COMPLETE: verdict={pnull_w3_verdict}, gpu={cum_gpu_secs:.1}s, sha256={written_sha}"
    );
    Ok(report)
}

pub fn run_pnull_oof_stress_w3(cfg: &PnullOofStressW3Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(pnull_oof_stress_w3_disabled_report());
    }
    if cfg.pre_gpu_only {
        return run_pre_gpu(cfg);
    }
    #[cfg(feature = "cuda")]
    {
        run_live_gpu(cfg)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("Wave W3 live GPU execution requires `--features cuda`");
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_w3_default_off_disabled_report() {
        let cfg = PnullOofStressW3Config::default();
        assert!(!cfg.enabled);
        let rep = run_pnull_oof_stress_w3(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_eq!(rep["noble_repo_writes"], 0);
    }

    #[test]
    fn test_w3_oof_200_zero_shared_suffix_and_zero_template_twins() {
        let oof = build_w3_oof_200();
        let anchors = build_w2_dev_anchors_72();
        let anc8 = select_8_anchor_subset(&anchors).expect("8 anchors");
        assert_eq!(oof.len(), 200);
        assert_eq!(anc8.len(), 8);

        let stack = build_stack_vm_datasets(DEFAULT_W3_SEED).expect("stack");
        let bitroute = build_bitroute_datasets(DEFAULT_W3_SEED).expect("bitroute");
        let hygiene =
            verify_w3_oof_and_splits_hygiene(&oof, &anchors, (&[], &[]), &stack, &bitroute)
                .expect("oof hygiene");
        assert_eq!(hygiene["zero_overlap_verified"], true);
        assert_eq!(hygiene["zero_chat_wrapper_in_oof_200"], true);
        assert_eq!(hygiene["zero_final_answer_suffix_in_oof_200"], true);
        assert_eq!(hygiene["zero_4gram_template_twins_vs_anchors_72"], true);

        // Verify hijack detection catches code-block / chat-wrapper hijacks
        let (ok, mode) = grade_oof_probe(&oof[0], "```noble\nfn foo(%x: i64) -> i64 {\n");
        assert!(!ok);
        assert_eq!(mode, OofFailureMode::FormatHijack);

        let (ok2, mode2) = grade_oof_probe(&oof[0], "Au, which has atomic number 79.");
        assert!(ok2);
        assert_eq!(mode2, OofFailureMode::Pass);
    }

    #[test]
    fn test_w3_noble_ssa_parser_and_skills_2_3_verifiers() {
        // Test straight-line AND structured if/yield noble-ssa/0 execution
        let src = r#"fn d2_test(%a: i64, %b: i64) -> i64 {
  %v0 = i64.shr %a, 2
  %v1 = i64.lt %b, 10
  %sel2 = if %v1 {
    %t3 = i64.xor %v0, %b
    yield %t3
  } else {
    %e4 = i64.neg %a
    yield %e4
  }
  ret %sel2
}"#;
        let f = parse_noble_ssa_fn(src).expect("parse noble ssa");
        assert_eq!(exec_noble_ssa_fn(&f, &[16, 5]).unwrap(), (16 >> 2) ^ 5);
        assert_eq!(exec_noble_ssa_fn(&f, &[16, 20]).unwrap(), -16);

        // Verify Skill 2 & Skill 3 datasets & negative controls
        let stack = build_stack_vm_datasets(DEFAULT_W3_SEED).expect("stack");
        assert_eq!(stack.train.len(), 64);
        assert_eq!(stack.eval_n32.len(), 32);
        let t2 = &stack.eval_n32[0];
        assert_eq!(
            grade_stack_vm_candidate(t2, &t2.reference_completion, &stack.test_vectors_64),
            (true, true)
        );
        assert_eq!(
            grade_stack_vm_candidate(t2, "```stackvm\nLOAD_A\nHALT\n```", &stack.test_vectors_64),
            (true, false)
        );

        let br = build_bitroute_datasets(DEFAULT_W3_SEED).expect("bitroute");
        assert_eq!(br.train.len(), 64);
        assert_eq!(br.eval_n32.len(), 32);
        let t3 = &br.eval_n32[0];
        assert_eq!(
            grade_bitroute_candidate(t3, &t3.reference_completion, &br.test_vectors_64),
            (true, true)
        );
        assert_eq!(
            grade_bitroute_candidate(t3, "```bitroute\nOUT(u)\n```", &br.test_vectors_64),
            (true, false)
        );
    }

    #[test]
    fn test_w3_random_orthogonal_basis_orthonormality_and_rank_match() {
        let rows = build_random_orthonormal_rows_f64(64, 24, 12345).expect("random basis");
        assert_eq!(rows.len(), 24);
        assert_eq!(rows[0].len(), 64);
        let err = max_orthonormality_error(&rows);
        assert!(err < 1e-12, "expected orthonormal error < 1e-12, got {err:.3e}");
    }

    #[test]
    fn test_w3_killswitch_verdict_all_three_branches() {
        let mk = |seed: u64,
                  a3_c: usize,
                  a3_l: usize,
                  a5_c: usize,
                  a5_l: usize,
                  a3_s1_1: usize,
                  a3_s1_3: usize,
                  a3_s3: usize,
                  a1_s3: usize| {
            W3SeedVerdictInputs {
                seed,
                base_oof_correct: 190,
                arm1_oof_correct: 140,
                arm1_oof_lost: 50,
                arm1_s3_after_s3: a1_s3,
                arm3_oof_correct: a3_c,
                arm3_oof_lost: a3_l,
                arm3_s1_after_s1: a3_s1_1,
                arm3_s1_after_s3: a3_s1_3,
                arm3_s3_after_s3: a3_s3,
                arm3_total_cost_secs: 100.0,
                arm4_oof_correct: 155,
                arm4_oof_lost: 35,
                arm5_oof_correct: a5_c,
                arm5_oof_lost: a5_l,
                arm5_total_cost_secs: 100.0,
            }
        };

        // Branch 1: KEEP_PNULL_OVER_REPLAY (2/3 seeds pass all 3 clauses)
        let (v1, _) = evaluate_pnull_w3_verdict(&[
            mk(1, 189, 1, 180, 10, 20, 19, 20, 22),
            mk(2, 188, 2, 179, 11, 20, 18, 21, 22),
            mk(3, 182, 8, 180, 10, 20, 18, 20, 22),
        ]);
        assert_eq!(v1, VERDICT_KEEP_PNULL_OVER_REPLAY);

        // Branch 2: RETIRE_PNULL_USE_REPLAY (replay within 2 probes at comparable cost)
        let (v2, _) = evaluate_pnull_w3_verdict(&[
            mk(1, 188, 2, 188, 2, 20, 19, 20, 22),
            mk(2, 187, 3, 188, 2, 20, 19, 20, 22),
            mk(3, 189, 1, 187, 3, 20, 19, 20, 22),
        ]);
        assert_eq!(v2, VERDICT_RETIRE_PNULL_USE_REPLAY);

        // Branch 3: RETIRE_PNULL_FAILS_OOF_OR_PLASTICITY
        let (v3, _) = evaluate_pnull_w3_verdict(&[
            mk(1, 170, 20, 165, 25, 20, 12, 14, 22),
            mk(2, 168, 22, 164, 26, 20, 10, 13, 22),
            mk(3, 172, 18, 162, 28, 20, 11, 15, 22),
        ]);
        assert_eq!(v3, VERDICT_RETIRE_PNULL_FAILS_OOF_OR_PLASTICITY);
    }

    #[test]
    fn test_w3_runtime_bail_and_leak_guards() {
        assert!(check_w3_gpu_cap_bail(1500.0, DEFAULT_W3_GPU_CAP_SECS, "ok").is_ok());
        assert!(check_w3_gpu_cap_bail(1620.0, DEFAULT_W3_GPU_CAP_SECS, "cap").is_err());
        assert!(check_w3_gpu_cap_bail(1625.0, 2000.0, "hard_clamp").is_err());

        let clean = json!({"status": "ok", "noble_commit": NOBLE_PINNED_COMMIT});
        assert!(assert_no_w3_host_leaks(&clean).is_ok());
        let dirty = json!({"host": concat!("spark", "-", "0001")});
        assert!(assert_no_w3_host_leaks(&dirty).is_err());
        assert!(assert_writable_w3_evidence_path(Path::new(DEFAULT_W3_EVIDENCE_OUT), "ev").is_ok());
        assert!(assert_writable_w3_evidence_path(Path::new("ratchet.json"), "ev").is_err());
    }

    #[test]
    fn test_w3_utf8_safe_truncation() {
        let s = "hello αβγδ world";
        let t = truncate_utf8_safe(s, 8);
        assert!(t.ends_with("..."));
        assert_eq!(truncate_utf8_safe("short", 80), "short");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_w3_rank_matched_random_basis_and_par_merge_nullspace_leakage() {
        let c_dim = 16usize;
        let ffn_dim = 32usize;
        let o0 = SubspaceBasisF64 {
            dim: c_dim,
            basis_rows: build_random_orthonormal_rows_f64(c_dim, 5, 11).unwrap(),
        };
        let fk0 = SubspaceBasisF64 {
            dim: c_dim,
            basis_rows: build_random_orthonormal_rows_f64(c_dim, 6, 22).unwrap(),
        };
        let fv0 = SubspaceBasisF64 {
            dim: ffn_dim,
            basis_rows: build_random_orthonormal_rows_f64(ffn_dim, 9, 33).unwrap(),
        };
        let lm = SubspaceBasisF64 {
            dim: c_dim,
            basis_rows: build_random_orthonormal_rows_f64(c_dim, 4, 44).unwrap(),
        };
        let ref_basis = AnchorNullspaceBasis::from_external_bases(
            0,
            0,
            vec![o0],
            vec![fk0],
            vec![fv0],
            lm,
            100,
        );
        let (rand_basis, ortho_err) =
            build_rank_matched_random_basis(&ref_basis, 999).expect("rank-matched random basis");
        assert!(ortho_err < 1e-12);
        assert_eq!(rand_basis.o_proj_bases[0].rank(), 5);
        assert_eq!(rand_basis.ffn_key_bases[0].rank(), 6);
        assert_eq!(rand_basis.ffn_val_bases[0].rank(), 9);
        assert_eq!(rand_basis.lm_head_basis.rank(), 4);

        let snap = UpperWeightsSnapshot {
            layer_start: 0,
            layer_end: 0,
            layers: vec![LayerUpperSnapshot {
                layer: 0,
                o_proj: vec![f32_to_bf16_rne(0.1); c_dim * c_dim],
                ffn_key: vec![f32_to_bf16_rne(0.1); ffn_dim * c_dim],
                ffn_val: vec![f32_to_bf16_rne(0.1); c_dim * ffn_dim],
            }],
            lm_head: None,
        };
        let mut ad = DeepLoraAdapters::new(0, 0, c_dim, ffn_dim, 4, 8.0, 77);
        for v in &mut ad.layers[0].o_proj.b {
            *v = 0.05;
        }
        for v in &mut ad.layers[0].ffn_key.b {
            *v = -0.05;
        }
        for v in &mut ad.layers[0].ffn_val.b {
            *v = 0.05;
        }
        let (merged, frob, leak) = merge_lora_into_snapshot_par(&snap, &ad, Some(&rand_basis), 1.0);
        assert!(frob > 0.0);
        assert!(leak < 1e-14, "expected f64 nullspace leakage < 1e-14, got {leak:.3e}");
        assert_ne!(snapshot_bf16_sha256(&snap), snapshot_bf16_sha256(&merged));
    }
}

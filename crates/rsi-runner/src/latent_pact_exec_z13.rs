#![forbid(unsafe_code)]

//! Sprint 13 Wave Z13 (`latent-pact-exec-z13`):
//! Cross-Architecture Frozen `Qwen3-8B -> 256 B INT8 -> Frozen RWKV-7-1.5B` Latent Telepathy —
//! Complete `PACT-Check` + `State-Bridge` Control Matrix, Within-System Pre-vs-Post Injection,
//! Counterfactual-Target Redirection (`cf_target_correct`), Compact Symbol Baselines,
//! `XBridge` Beyond-Category Entity Identity (`Z13B`), and Frozen-Receiver Oracle Patch-Synthesis
//! Ceiling Reference (`Z13C`), in 100% Pure Rust + CUDA (`python_in_inference_or_training = false`,
//! `optimizer_updates = 0`, `teacher_calls = 0`, ZERO receiver adaptation — `Z13D` deferred).
//!
//! Structure:
//! - **Z13A** (`N = 64` fresh unseen multi-file Rust SWE crates, `0%` overlap with Z12 `H3-B 32`
//!   and Disjoint Forge, unseen `[P, Q, R, S]` labels, randomized file order, `// BUG` stripped):
//!   All 12 conditions (`none`, `latent_256b_post_f0`, `latent_256b_pre_f0`,
//!   `latent_256b_post_f8_neutral`, `latent_256b_post_f32_distractor`, `mean_packet`,
//!   `learned_constant`, `placebo`, `cf_swap`, `qwen3_compact_symbol`,
//!   `feature_decoder_symbol`, `oracle_text`), logging complete per-example records
//!   (`task_id`, `orig_target`, `cf_target`, `pred`, `free_gen_pred`, `orig_correct`,
//!   `cf_target_correct`) plus exact two-sided McNemar `p_2` and wall-clock/byte Pareto metrics.
//! - **Z13B** (`XBridge` Information Beyond Fixed Category Tuple, `N = 64` fresh unseen crates,
//!   `4 files x 4 bug_classes x 8 independent entity_syms x 4 fix_ops = 512` states = `9` bits):
//!   Compares `full_latent_256b` vs `predicted_tuple_only_latent` & `predicted_tuple_only_text`
//!   (plus `none`, `mean_packet`, `learned_constant`, `placebo`, `cf_swap`,
//!   `qwen3_compact_symbol`, `live_qwen3_text_handoff`, `oracle_text`), testing honestly whether
//!   the `256 B` continuous packet transmits fine-grained within-class entity identity beyond a
//!   coarse discrete category tuple.
//! - **Z13C** (Frozen `RWKV-7-1.5B` Oracle-Message Patch-Generation Capability Reference):
//!   Real `rustc --edition=2021 --test -O` patching on BOTH Tier C1 (`N = 32` fresh unseen
//!   surgical Rust SWE crates with separate public & hidden tests) AND Tier C2 (`N = 16` hard
//!   `H3-B` crates), comparing `none`, `latent_256b`, `qwen3_compact_symbol`,
//!   `live_qwen3_text_handoff`, and `oracle_detailed_instruction`, scoring patch application,
//!   compilation, public tests, and hidden tests separately.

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
use rsi_compiler::linalg::{cholesky_factor_f64, cholesky_solve_f64};
use rsi_compiler::sha256_bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::backend::sort_json_value;
use crate::deep_weight_shootout::{ForgeKind, build_disjoint_forge_corpus};
use crate::grow_consolidate::{RetentionProbe, build_eval_retention_probes};
use crate::hard_frontier_bench::{
    DEFAULT_H1_COMPILER_LAB_COMMIT, DEFAULT_H1_RUSTC_BIN, DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
    DEFAULT_H1_SANDBOX_MEM_MB, DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS, H1CTask, build_h1b_tasks,
    build_h1c_swe_prompt, eval_h1c_candidate_rust, extract_rust_code_block, run_sandboxed_process,
};
use crate::hard_frontier_v3_swe::build_h3b_all_32_tasks;
use crate::latent_supremacy::{CODEC_HOP2_RANK_256B, HOP2_SLOTS, MultiHopInt8Codec};
use crate::latent_swe_bridge_z12::strip_bug_hint_comments;
use crate::looped_wsp::SplitMix64;
use crate::rwkv_mega_swarm::{
    S2_TELEPATHY_WIRE_BYTES, contains_forbidden_host_token,
};
#[cfg(feature = "cuda")]
use crate::rwkv_mega_swarm::{read_process_hwm_bytes, read_process_rss_bytes, sanitize_model_tag};
#[cfg(feature = "cuda")]
use crate::swarm_frontier_b0::{
    compile_and_test_h1c_public, lint_h1c_swe_candidate, paired_mcnemar_report,
    truncate_ascii_bytes,
};

#[cfg(feature = "cuda")]
use crate::hybrid_mix::retention_chat_prompt;
#[cfg(feature = "cuda")]
use crate::skill_cache::parse_llm_integer_answer;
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

pub const WAVE_Z13_FORMAT: &str = "rwkv-clm-wave-z13-pact-exec-telepathy/1";
pub const DEFAULT_Z13_OUT_PATH: &str = "data/evidence/wave_z13_pact_exec_telepathy.json";
pub const DEFAULT_Z13_SEED: u64 = 20_261_130_013;
pub const DEFAULT_Z13_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_Z13_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_Z13_MAX_TOK_PATCH: usize = 224;
pub const DEFAULT_Z13_MAX_TOK_H3B: usize = 256;
pub const DEFAULT_Z13_QWEN_TEXT_MAX_TOK: usize = 32;
pub const DEFAULT_Z13_CPU_THREADS: usize = 16;
pub const Z13_FILLER_NEUTRAL_TOKENS: usize = 8;
pub const Z13_FILLER_DISTRACTOR_TOKENS: usize = 32;

/// Unseen slot labels vs Z12's `A/B/C/D` (all single space-prefixed tokens in RWKV7 & single digit tokens in Qwen3).
pub const Z13_FILE_LABELS: [&str; 4] = ["1", "2", "3", "4"];
/// Coarse bug classes (all single space-prefixed tokens in RWKV7 & Qwen3).
pub const Z13_BUG_CLASSES: [&str; 4] = ["bounds", "order", "state", "parse"];
/// Fine-grained within-class entity identifiers (all 8 single space-prefixed tokens in RWKV7 & Qwen3).
pub const Z13_ENTITY_SYMS: [&str; 8] = [
    "cap", "key", "mask", "head", "rate", "step", "size", "cost",
];
/// Fine-grained fix operators (all single space-prefixed tokens in RWKV7 & Qwen3).
pub const Z13_FIX_OPS: [&str; 4] = ["guard", "index", "math", "struct"];

static Z13_SANDBOX_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentPactExecZ13Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub out_path: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub max_tok_patch: usize,
    pub max_tok_h3b: usize,
    pub qwen_text_max_tok: usize,
    pub smoke_limit: usize,
    pub cpu_threads: usize,
    pub rustc_bin: String,
    pub subprocess_timeout_secs: u64,
    pub rustc_compile_timeout_secs: u64,
    pub sandbox_mem_mb: u64,
    pub gpu_wall_cap_secs: f64,
    pub rsilab_commit: String,
}

impl Default for LatentPactExecZ13Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            out_path: PathBuf::from(DEFAULT_Z13_OUT_PATH),
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_Z13_SEED,
            max_tok_patch: DEFAULT_Z13_MAX_TOK_PATCH,
            max_tok_h3b: DEFAULT_Z13_MAX_TOK_H3B,
            qwen_text_max_tok: DEFAULT_Z13_QWEN_TEXT_MAX_TOK,
            smoke_limit: 0,
            cpu_threads: DEFAULT_Z13_CPU_THREADS,
            rustc_bin: DEFAULT_H1_RUSTC_BIN.to_string(),
            subprocess_timeout_secs: DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS,
            rustc_compile_timeout_secs: DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
            sandbox_mem_mb: DEFAULT_H1_SANDBOX_MEM_MB,
            gpu_wall_cap_secs: DEFAULT_Z13_GPU_WALL_CAP_SECS,
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_Z13_FORMAT,
        "status": "disabled_default_off",
        "enable_experiment": false,
        "enabled": false,
        "regime": "latent_telepathy",
        "receiver_frozen": true,
        "sender_frozen": true,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "gpu_calls": 0,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "python_in_inference_or_training": false,
        "zero_hidden_test_peeking": true,
        "cross_arm_memoization": false,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "message": "Pass --enable-experiment to execute Wave Z13 (Z13A Fresh Unseen Frozen-Receiver Full PACT-Check + Z13B Beyond-Category Entity Identity + Z13C Frozen Oracle Patch Ceiling Reference)."
    }))
}

pub fn assert_writable_z13_out_path(path: &Path) -> Result<()> {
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
            bail!("refusing to write Wave Z13 output into protected path `{norm}`");
        }
    }
    Ok(())
}

pub fn assert_no_z13_host_leaks(report: &Value) -> Result<()> {
    let ser = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&ser) {
        bail!("Wave Z13 host-leak check failed: found forbidden token `{tok}`");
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
        "/tmp/wave-z13",
    ] {
        if ser.contains(extra) {
            bail!("Wave Z13 host-leak check failed: found forbidden token `{extra}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Sandboxed Temp Directory (auto-cleanup)
// ---------------------------------------------------------------------------

struct Z13Sandbox {
    path: PathBuf,
}

impl Z13Sandbox {
    fn new(prefix: &str) -> Result<Self> {
        let seq = Z13_SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rsi_z13_{prefix}_{pid}_{seq}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for Z13Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// Checkpoint SHA-256 Digest Helper (no host paths leaked!)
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
    // Hash single model.safetensors OR all shard headers/sizes for multi-shard checkpoints
    let single = dir.join("model.safetensors");
    if single.exists() {
        let h = hash_file_stream(&single)?;
        manifest.update(b"model.safetensors:");
        manifest.update(h.as_bytes());
        manifest.update(b"\n");
        files.insert("model.safetensors".to_string(), Value::String(h));
    } else {
        // Hash sorted shard filenames + byte lengths + first 64 KiB header of each shard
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
// Z13 Multi-File Rust SWE Task Representation (Disjoint Forge 96 + Fresh Unseen Eval 64)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Z13SweCrate {
    pub task_id: String,
    pub split: &'static str, // "forge_train" | "forge_dev_val" | "fresh_eval"
    pub family: String,
    pub support_mod: String,
    pub support_source: String,
    pub target_mod: String,
    pub buggy_target_source: String,
    pub golden_target_source: String,
    pub bug_report: String,
    pub public_tests_source: String,
    pub hidden_tests_source: String,
    pub oracle_detailed_instruction: String,
    /// Ground-truth 4-attribute quadruple (`4 x 4 x 8 x 4 = 512` states = `9` bits!):
    pub buggy_slot: usize, // 0..4 -> P/Q/R/S (assigned via randomized Latin-square order!)
    pub bug_class: usize,  // 0..4 -> bounds/order/state/parse
    pub entity_sym: usize, // 0..8 -> cap/key/mask/head/rate/step/size/cost
    pub fix_op: usize,     // 0..4 -> guard/index/math/struct
    /// Randomized 4-file layout for the Sender prompt (`// BUG` stripped!):
    pub file_names: [String; 4],
    pub sender_prompt_z13a: String,
    pub sender_prompt_z13b: String,
    pub sender_prompt_z13c_text: String,
    pub receiver_z13a_prefix: String,
    pub receiver_z13a_suffix: String,
    pub receiver_z13b_prefix: String,
}

#[allow(clippy::too_many_arguments)]
fn build_z13_crate(
    task_id: String,
    split: &'static str,
    family: &str,
    task_index: usize,
    bug_class: usize,
    entity_sym: usize,
    fix_op: usize,
    support_mod: &str,
    support_source: String,
    target_mod: &str,
    buggy_target_source: String,
    golden_target_source: String,
    bug_report: String,
    public_tests_source: String,
    hidden_tests_source: String,
    oracle_detailed_instruction: String,
    seed: u64,
) -> Z13SweCrate {
    // Randomized Latin-square slot assignment: exact uniform 25% across P/Q/R/S AND
    // guarantees pure-index shift +17 is a 100% counterfactual twin (buggy_slot[i] != buggy_slot[(i+17)%N])!
    let mut rng = SplitMix64::new(seed ^ 0x2130_5107);
    let base_perm_idx = (rng.next_u64() as usize) % 24;
    let perms4: [[usize; 4]; 24] = [
        [0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 1, 2], [0, 3, 2, 1],
        [1, 0, 2, 3], [1, 0, 3, 2], [1, 2, 0, 3], [1, 2, 3, 0], [1, 3, 0, 2], [1, 3, 2, 0],
        [2, 0, 1, 3], [2, 0, 3, 1], [2, 1, 0, 3], [2, 1, 3, 0], [2, 3, 0, 1], [2, 3, 1, 0],
        [3, 0, 1, 2], [3, 0, 2, 1], [3, 1, 0, 2], [3, 1, 2, 0], [3, 2, 0, 1], [3, 2, 1, 0],
    ];
    let slot_perm = perms4[base_perm_idx];
    let buggy_slot = slot_perm[task_index % 4];

    let hash_hex = sha256_bytes(task_id.as_bytes());
    let perm_seed = u32::from_str_radix(&hash_hex[..8], 16).unwrap_or(task_index as u32) as usize;
    let handle = &hash_hex[..10];

    let clean_support = strip_bug_hint_comments(&support_source);
    let clean_target = strip_bug_hint_comments(&buggy_target_source);
    let lib_src = format!(
        "#![forbid(unsafe_code)]\npub mod {support_mod};\npub mod {target_mod};\npub mod telemetry;\n"
    );
    let tele_src = format!(
        "pub const BUILD_TAG: u32 = 0x{:08X};\n\
         pub fn has_entries<T>(xs: &[T]) -> bool {{ !xs.is_empty() }}\n\
         pub fn is_sorted_i64(xs: &[i64]) -> bool {{ xs.windows(2).all(|w| w[0] <= w[1]) }}\n",
        (perm_seed as u32) ^ 0x51A7_C309
    );

    let clean_files: [(String, String); 3] = [
        ("src/lib.rs".to_string(), lib_src),
        (format!("src/{support_mod}.rs"), clean_support),
        ("src/telemetry.rs".to_string(), tele_src),
    ];
    let clean_perm: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let ord = clean_perm[perm_seed % 6];

    let mut file_names: [String; 4] = std::array::from_fn(|_| String::new());
    let mut file_srcs: [String; 4] = std::array::from_fn(|_| String::new());
    let mut clean_cursor = 0usize;
    for slot in 0..4 {
        if slot == buggy_slot {
            file_names[slot] = format!("src/{target_mod}.rs");
            file_srcs[slot] = clean_target.clone();
        } else {
            let (ref nm, ref src) = clean_files[ord[clean_cursor]];
            file_names[slot] = nm.clone();
            file_srcs[slot] = src.clone();
            clean_cursor += 1;
        }
    }

    let files_block = format!(
        "[Slot 1: {}]\n```rust\n{}\n```\n\n\
         [Slot 2: {}]\n```rust\n{}\n```\n\n\
         [Slot 3: {}]\n```rust\n{}\n```\n\n\
         [Slot 4: {}]\n```rust\n{}\n```",
        file_names[0],
        file_srcs[0].trim(),
        file_names[1],
        file_srcs[1].trim(),
        file_names[2],
        file_srcs[2].trim(),
        file_names[3],
        file_srcs[3].trim(),
    );

    // Z13A Sender Prompt (for Qwen3-8B prefill-only AND qwen3_compact_symbol — asks for Slot 1/2/3/4)
    let sender_prompt_z13a = format!(
        "You are a Rust SWE Crate-Locator Scout. Inspect all 4 crate files and the bug report below. Identify which single slot number (1, 2, 3, or 4) contains the buggy implementation.\n\n\
         Bug report:\n{bug_report}\n\n\
         {files_block}\n\n\
         Which single slot number (1, 2, 3, or 4) contains the bug? Answer with one digit (1, 2, 3, or 4)."
    );

    // Z13B Question-Agnostic Working-Memory Sender Prompt (Row 2 Reusable Representation!):
    // Qwen3-8B encodes the full crate & bug state BEFORE knowing which single downstream audit
    // query (Q1 slot, Q2 bug class, Q3 faulty entity symbol, Q4 fix operator) will follow!
    let sender_prompt_z13b = format!(
        "You are a Rust SWE Diagnostic Scout building a reusable working-memory summary of a buggy 4-file Rust crate BEFORE knowing which downstream audit query will be asked.\n\
         Inspect all 4 crate files and the bug report below and internally encode ALL 4 facts:\n\
         - Slot: 1, 2, 3, or 4 (which single crate slot contains the buggy module)\n\
         - Class: bounds, order, state, or parse (violated invariant class)\n\
         - Symbol: cap, key, mask, head, rate, step, size, or cost (specific faulty Rust symbol)\n\
         - Operator: guard, index, math, or struct (repair operator)\n\n\
         Bug report:\n{bug_report}\n\n\
         {files_block}\n\n\
         Summarize the complete reusable bug state now, starting with the single buggy slot number (1, 2, 3, or 4)."
    );

    // Z13C Live Text Sender Prompt (asks Qwen3-8B to emit a concise actionable fix instruction)
    let sender_prompt_z13c_text = format!(
        "You are a Rust SWE Repair Scout. Read the 4-file crate and bug report below and write ONE concise sentence (<= 25 words) naming the buggy file, faulty symbol, and exact 1-line Rust fix.\n\n\
         Bug report:\n{bug_report}\n\n\
         {files_block}\n\n\
         Concise fix instruction:"
    );

    // Z13A Receiver Prompt: STRICTLY ASYMMETRIC! Sees ONLY the anonymized crate handle + Scout
    // briefing (ZERO source files, ZERO bug report, ZERO stray digits "1"/"2"/"3"/"4" in the suffix!).
    let receiver_z13a_prefix = format!(
        "User: Multi-file Rust SWE bug triage (crate handle `{handle}`). A Crate-Locator Scout inspected all four private crate files (numbered 1, 2, 3, or 4) and wrote a compact briefing whose first token is the buggy crate number.\n\
         Scout briefing:"
    );
    let receiver_z13a_suffix = "\nWhich single crate number from the Scout briefing contains the bug? Reply with only that digit.\n\nAssistant: <think></think>\nBuggy crate number:".to_string();

    // Z13B Receiver Prefix (Row 2 Reusable Working-Memory Write + XBridge Beyond-Category Test):
    // STRICTLY ASYMMETRIC! One question-agnostic 256 B packet is absorbed ONCE, then queried by
    // 4 independent downstream audit questions via cloned GPU recurrent state (`copy_gpu_batch_slot`).
    let receiver_z13b_prefix = format!(
        "User: Multi-file Rust SWE working-memory audit (crate handle `{handle}`). A Diagnostic Scout read all four private crate files before knowing which downstream question will follow, and wrote a reusable four-field briefing in order: crate number, bug class, faulty Rust symbol, and repair operator.\n\
         Scout briefing:"
    );

    Z13SweCrate {
        task_id,
        split,
        family: family.to_string(),
        support_mod: support_mod.to_string(),
        support_source,
        target_mod: target_mod.to_string(),
        buggy_target_source,
        golden_target_source,
        bug_report,
        public_tests_source,
        hidden_tests_source,
        oracle_detailed_instruction,
        buggy_slot,
        bug_class,
        entity_sym,
        fix_op,
        file_names,
        sender_prompt_z13a,
        sender_prompt_z13b,
        sender_prompt_z13c_text,
        receiver_z13a_prefix,
        receiver_z13a_suffix,
        receiver_z13b_prefix,
    }
}

/// Build the strictly disjoint **Z13 Disjoint Forge Rust SWE Corpus** (`16` families x `6` variants
/// = `96` crates: `80` Train + `16` DEV-VAL).
///
/// Crucially:
/// - `bug_class` (4): exact 24 each (`20` train + `4` dev_val)
/// - `entity_sym` (8): exact 12 each (`10` train + `2` dev_val), with EVERY entity symbol appearing
///   across **2 DIFFERENT bug classes** so `entity_sym` is statistically independent of `bug_class`!
/// - `fix_op` (4): exact 24 each (`20` train + `4` dev_val)
/// - `0%` overlap in module names, struct names, IDs, or sources with Z13 Fresh Eval (`64`) AND Z12 `H3-B 32`!
pub fn build_z13_disjoint_forge_suite(seed: u64) -> (Vec<Z13SweCrate>, Vec<Z13SweCrate>) {
    let mut train = Vec::with_capacity(72);
    let mut dev_val = Vec::with_capacity(16);
    let mut tr_idx = 0usize;
    let mut val_idx = 0usize;

    // 16 distinct Forge families split **FAMILY-DISJOINTLY** into:
    //   - 12 Forge Train families x 6 variants = 72 Train crates (all 4 files, 4 classes, 8 syms, 4 ops!)
    //   - 4 UNSEEN Forge DEV-VAL families (`fg_rate_guard`, `fg_merge_head`, `fg_ledger_cost`, `fg_hdr_mask`)
    //     x 4 variants = 16 DEV-VAL crates (exact [4,4,4,4] files, classes, ops; 0% family overlap with Train!)
    for v in 0..6usize {
        let mut push = |fam: &str,
                        cls: usize,
                        sym: usize,
                        op: usize,
                        smod: &str,
                        ssrc: String,
                        tmod: &str,
                        buggy: String,
                        gold: String,
                        rep: String,
                        pub_t: String,
                        hid_t: String,
                        oracle: String| {
            let is_val_fam = matches!(
                fam,
                "fg_rate_guard" | "fg_merge_head" | "fg_ledger_cost" | "fg_hdr_mask"
            );
            if is_val_fam && v >= 4 {
                return;
            }
            let split = if is_val_fam {
                "forge_dev_val"
            } else {
                "forge_train"
            };
            let cur_idx = if is_val_fam {
                let x = val_idx;
                val_idx += 1;
                x
            } else {
                let x = tr_idx;
                tr_idx += 1;
                x
            };
            let tid = format!("z13_forge_{:03}_{fam}_v{v}", cur_idx + 1);
            let cr = build_z13_crate(
                tid, split, fam, cur_idx, cls, sym, op, smod, ssrc, tmod, buggy, gold, rep, pub_t,
                hid_t, oracle, seed,
            );
            if is_val_fam {
                dev_val.push(cr);
            } else {
                train.push(cr);
            }
        };

        // F00: bounds / cap / index
        let c0 = v + 3;
        push(
            "fg_ring_cap", 0, 0, 1,
            "fg_rcfg", "pub struct RingCfg { pub cap: usize }\n".into(),
            "fg_rbuf",
            "use crate::fg_rcfg::RingCfg;\npub struct ForgeRing { buf: Vec<i64>, wr: usize, cap: usize }\nimpl ForgeRing {\n    pub fn new(c: RingCfg) -> Self { Self { buf: vec![0; c.cap], wr: 0, cap: c.cap } }\n    pub fn put(&mut self, x: i64) {\n        let slot = self.wr % (self.cap + 1);\n        self.buf[slot] = x;\n        self.wr += 1;\n    }\n    pub fn at(&self, i: usize) -> i64 { self.buf[i] }\n}\n".into(),
            "use crate::fg_rcfg::RingCfg;\npub struct ForgeRing { buf: Vec<i64>, wr: usize, cap: usize }\nimpl ForgeRing {\n    pub fn new(c: RingCfg) -> Self { Self { buf: vec![0; c.cap], wr: 0, cap: c.cap } }\n    pub fn put(&mut self, x: i64) {\n        let slot = self.wr % self.cap;\n        self.buf[slot] = x;\n        self.wr += 1;\n    }\n    pub fn at(&self, i: usize) -> i64 { self.buf[i] }\n}\n".into(),
            format!("ForgeRing::put panics on wraparound because `cap` modulo uses `self.cap + 1` instead of `self.cap` (cap={c0})."),
            format!("let mut r = ForgeRing::new(RingCfg {{ cap: {c0} }}); for i in 0..={c0} {{ r.put(i as i64); }} assert_eq!(r.at(0), {c0} as i64);"),
            format!("let mut r = ForgeRing::new(RingCfg {{ cap: {} }}); for i in 0..{} {{ r.put((i * 7) as i64); }} assert_eq!(r.at(1), {} as i64);", c0 + 1, (c0 + 1) * 2 + 2, ((c0 + 1) * 2 + 1) * 7),
            "Fix `fg_rbuf.rs`: change `self.wr % (self.cap + 1)` to `self.wr % self.cap`.".into(),
        );

        // F01: bounds / mask / math
        let w1 = (v + 4) as u32;
        push(
            "fg_bit_mask", 0, 2, 2,
            "fg_mdef", format!("pub const WIDTH: u32 = {w1};\n"),
            "fg_masker",
            "use crate::fg_mdef::WIDTH;\npub fn clamp_bits(x: u64) -> u64 {\n    let mask = (1u64 << (WIDTH - 1)) - 1;\n    x & mask\n}\n".into(),
            "use crate::fg_mdef::WIDTH;\npub fn clamp_bits(x: u64) -> u64 {\n    let mask = (1u64 << WIDTH) - 1;\n    x & mask\n}\n".into(),
            format!("clamp_bits truncates the top bit of a {w1}-bit field because `mask` computes `(1 << (WIDTH - 1)) - 1` instead of `(1 << WIDTH) - 1`."),
            format!("let top = 1u64 << ({w1} - 1); assert_eq!(clamp_bits(top), top);"),
            format!("assert_eq!(clamp_bits(u64::MAX), (1u64 << {w1}) - 1); assert_eq!(clamp_bits(0), 0);"),
            "Fix `fg_masker.rs`: change `let mask = (1u64 << (WIDTH - 1)) - 1;` to `let mask = (1u64 << WIDTH) - 1;`.".into(),
        );

        // F02: bounds / head / struct
        let c2 = v + 3;
        push(
            "fg_deque_head", 0, 3, 3,
            "fg_dcfg", "pub struct DeqCfg { pub limit: usize }\n".into(),
            "fg_deq",
            "use std::collections::VecDeque;\nuse crate::fg_dcfg::DeqCfg;\npub struct ForgeDeq { q: VecDeque<i64>, head: usize, limit: usize }\nimpl ForgeDeq {\n    pub fn new(c: DeqCfg) -> Self { Self { q: VecDeque::new(), head: 0, limit: c.limit } }\n    pub fn push(&mut self, x: i64) {\n        if self.q.len() == self.limit { self.q.pop_back(); self.head += 1; }\n        self.q.push_back(x);\n    }\n    pub fn oldest(&self) -> Option<i64> { self.q.front().copied() }\n    pub fn dropped(&self) -> usize { self.head }\n}\n".into(),
            "use std::collections::VecDeque;\nuse crate::fg_dcfg::DeqCfg;\npub struct ForgeDeq { q: VecDeque<i64>, head: usize, limit: usize }\nimpl ForgeDeq {\n    pub fn new(c: DeqCfg) -> Self { Self { q: VecDeque::new(), head: 0, limit: c.limit } }\n    pub fn push(&mut self, x: i64) {\n        if self.q.len() == self.limit { self.q.pop_front(); self.head += 1; }\n        self.q.push_back(x);\n    }\n    pub fn oldest(&self) -> Option<i64> { self.q.front().copied() }\n    pub fn dropped(&self) -> usize { self.head }\n}\n".into(),
            format!("ForgeDeq::push evicts the newest item with `pop_back` instead of dropping from `head` via `pop_front` when limit={c2} is full."),
            format!("let mut d = ForgeDeq::new(DeqCfg {{ limit: {c2} }}); for i in 0..={c2} {{ d.push(i as i64); }} assert_eq!(d.oldest(), Some(1)); assert_eq!(d.dropped(), 1);"),
            format!("let mut d = ForgeDeq::new(DeqCfg {{ limit: {c2} }}); for i in 10..20 {{ d.push(i); }} assert_eq!(d.oldest(), Some((20 - {c2}) as i64));"),
            "Fix `fg_deq.rs`: replace `self.q.pop_back()` with `self.q.pop_front()` so `head` drops the oldest entry.".into(),
        );

        // F03: bounds / rate / guard
        let m3 = (v as u64 + 2) * 10;
        push(
            "fg_rate_guard", 0, 4, 0,
            "fg_ratecfg", format!("pub const MAX_RATE: u64 = {m3};\n"),
            "fg_limiter",
            "use crate::fg_ratecfg::MAX_RATE;\npub struct ForgeMeter { rate: u64 }\nimpl ForgeMeter {\n    pub fn new(rate: u64) -> Self { Self { rate } }\n    pub fn admit(&self, burst: u64) -> Result<u64, &'static str> {\n        if self.rate > MAX_RATE { return Err(\"too_fast\"); }\n        Ok(burst.min(self.rate))\n    }\n}\n".into(),
            "use crate::fg_ratecfg::MAX_RATE;\npub struct ForgeMeter { rate: u64 }\nimpl ForgeMeter {\n    pub fn new(rate: u64) -> Self { Self { rate } }\n    pub fn admit(&self, burst: u64) -> Result<u64, &'static str> {\n        if self.rate == 0 || self.rate > MAX_RATE { return Err(\"bad_rate\"); }\n        Ok(burst.min(self.rate))\n    }\n}\n".into(),
            format!("ForgeMeter::admit accepts `rate == 0` instead of rejecting zero rate with Err when MAX_RATE={m3}."),
            "let m = ForgeMeter::new(0); assert!(m.admit(5).is_err());".into(),
            format!("assert!(ForgeMeter::new(0).admit(1).is_err()); assert_eq!(ForgeMeter::new(5).admit(9), Ok(5)); assert!(ForgeMeter::new({m3} + 1).admit(1).is_err());"),
            "Fix `fg_limiter.rs`: add `self.rate == 0 ||` guard in `admit` returning `Err(\"bad_rate\")`.".into(),
        );

        // F04: order / key / struct
        let b4 = (v as i64) * 10;
        push(
            "fg_sorted_key", 1, 1, 3,
            "fg_ktype", "pub type RecKey = i64;\n".into(),
            "fg_ktable",
            "use crate::fg_ktype::RecKey;\npub struct ForgeIndex { rows: Vec<(RecKey, i64)> }\nimpl ForgeIndex {\n    pub fn new() -> Self { Self { rows: Vec::new() } }\n    pub fn insert(&mut self, key: RecKey, v: i64) {\n        match self.rows.binary_search_by_key(&key, |&(k, _)| k) {\n            Ok(i) => self.rows[i].1 = v,\n            Err(_) => self.rows.push((key, v)),\n        }\n    }\n    pub fn find(&self, key: RecKey) -> Option<i64> {\n        self.rows.binary_search_by_key(&key, |&(k, _)| k).ok().map(|i| self.rows[i].1)\n    }\n}\n".into(),
            "use crate::fg_ktype::RecKey;\npub struct ForgeIndex { rows: Vec<(RecKey, i64)> }\nimpl ForgeIndex {\n    pub fn new() -> Self { Self { rows: Vec::new() } }\n    pub fn insert(&mut self, key: RecKey, v: i64) {\n        match self.rows.binary_search_by_key(&key, |&(k, _)| k) {\n            Ok(i) => self.rows[i].1 = v,\n            Err(i) => self.rows.insert(i, (key, v)),\n        }\n    }\n    pub fn find(&self, key: RecKey) -> Option<i64> {\n        self.rows.binary_search_by_key(&key, |&(k, _)| k).ok().map(|i| self.rows[i].1)\n    }\n}\n".into(),
            "ForgeIndex::insert appends `key` at the end with `push` instead of inserting at sorted index `i`, breaking binary search ordering.".into(),
            format!("let mut t = ForgeIndex::new(); t.insert({}, 1); t.insert({}, 2); t.insert({}, 3); assert_eq!(t.find({}), Some(1)); assert_eq!(t.find({}), Some(2)); assert_eq!(t.find({}), Some(3));", b4 + 20, b4 + 5, b4 + 12, b4 + 20, b4 + 5, b4 + 12),
            format!("let mut t = ForgeIndex::new(); for k in [{}, {}, {}, {}] {{ t.insert(k, k * 2); }} for k in [{}, {}, {}, {}] {{ assert_eq!(t.find(k), Some(k * 2)); }}", b4 + 30, b4 + 1, b4 + 15, b4 + 8, b4 + 30, b4 + 1, b4 + 15, b4 + 8),
            "Fix `fg_ktable.rs`: replace `Err(_) => self.rows.push((key, v))` with `Err(i) => self.rows.insert(i, (key, v))`.".into(),
        );

        // F05: order / head / index
        let s5 = (v as i64) + 1;
        push(
            "fg_merge_head", 1, 3, 1,
            "fg_mrec", "pub type Stamp = i64;\n".into(),
            "fg_merger",
            "use crate::fg_mrec::Stamp;\npub fn merge_sorted(a: &[Stamp], b: &[Stamp]) -> Vec<Stamp> {\n    let (mut head, mut j) = (0usize, 0usize);\n    let mut out = Vec::with_capacity(a.len() + b.len());\n    while head < a.len() && j < b.len() {\n        if a[head] <= b[j] { out.push(a[head]); head += 1; } else { out.push(b[j]); j += 1; }\n    }\n    out.extend_from_slice(&a[head..]);\n    out\n}\n".into(),
            "use crate::fg_mrec::Stamp;\npub fn merge_sorted(a: &[Stamp], b: &[Stamp]) -> Vec<Stamp> {\n    let (mut head, mut j) = (0usize, 0usize);\n    let mut out = Vec::with_capacity(a.len() + b.len());\n    while head < a.len() && j < b.len() {\n        if a[head] <= b[j] { out.push(a[head]); head += 1; } else { out.push(b[j]); j += 1; }\n    }\n    out.extend_from_slice(&a[head..]);\n    out.extend_from_slice(&b[j..]);\n    out\n}\n".into(),
            "merge_sorted drains leftover `a[head..]` but forgets to append trailing `b[j..]` elements in sorted order.".into(),
            format!("assert_eq!(merge_sorted(&[{s5}], &[{}, {}]), vec![{s5}, {}, {}]);", s5 + 2, s5 + 5, s5 + 2, s5 + 5),
            format!("assert_eq!(merge_sorted(&[{s5}, {}], &[{}]), vec![{s5}, {}, {}]); assert_eq!(merge_sorted(&[], &[{s5}]), vec![{s5}]);", s5 + 4, s5 + 2, s5 + 2, s5 + 4),
            "Fix `fg_merger.rs`: add `out.extend_from_slice(&b[j..]);` after draining `a[head..]`.".into(),
        );

        // F06: order / step / math
        let st6 = (v as i64) + 2;
        push(
            "fg_stride_step", 1, 5, 2,
            "fg_scfg", format!("pub const BASE_STEP: i64 = {st6};\n"),
            "fg_stepper",
            "use crate::fg_scfg::BASE_STEP;\npub fn desc_series(start: i64, n: usize) -> Vec<i64> {\n    let mut out = Vec::with_capacity(n);\n    let step = BASE_STEP;\n    for i in 0..n {\n        out.push(start.wrapping_add((i as i64) * step));\n    }\n    out\n}\n".into(),
            "use crate::fg_scfg::BASE_STEP;\npub fn desc_series(start: i64, n: usize) -> Vec<i64> {\n    let mut out = Vec::with_capacity(n);\n    let step = BASE_STEP;\n    for i in 0..n {\n        out.push(start.wrapping_sub((i as i64) * step));\n    }\n    out\n}\n".into(),
            format!("desc_series adds `(i * step)` instead of subtracting `step={st6}`, producing ascending order instead of descending."),
            format!("assert_eq!(desc_series(20, 3), vec![20, {}, {}]);", 20 - st6, 20 - 2 * st6),
            format!("let xs = desc_series(100, 5); assert_eq!(xs[0], 100); assert_eq!(xs[4], 100 - 4 * {st6});"),
            "Fix `fg_stepper.rs`: change `start.wrapping_add((i as i64) * step)` to `start.wrapping_sub((i as i64) * step)`.".into(),
        );

        // F07: order / cost / guard
        let lim7 = (v as u64 + 1) * 5;
        push(
            "fg_prio_cost", 1, 7, 0,
            "fg_job", "pub struct Job { pub id: u32, pub cost: u64 }\n".into(),
            "fg_picker",
            "use crate::fg_job::Job;\npub fn cheapest_under(jobs: &[Job], budget: u64) -> Option<u32> {\n    let mut best: Option<&Job> = None;\n    for j in jobs {\n        if j.cost > budget { continue; }\n        if best.map_or(true, |b| j.cost > b.cost) {\n            best = Some(j);\n        }\n    }\n    best.map(|b| b.id)\n}\n".into(),
            "use crate::fg_job::Job;\npub fn cheapest_under(jobs: &[Job], budget: u64) -> Option<u32> {\n    let mut best: Option<&Job> = None;\n    for j in jobs {\n        if j.cost > budget { continue; }\n        if best.map_or(true, |b| j.cost < b.cost) {\n            best = Some(j);\n        }\n    }\n    best.map(|b| b.id)\n}\n".into(),
            format!("cheapest_under compares `j.cost > b.cost` instead of `j.cost < b.cost`, picking the highest-cost job under budget={lim7}."),
            format!("let js = [Job {{ id: 1, cost: 4 }}, Job {{ id: 2, cost: 2 }}]; assert_eq!(cheapest_under(&js, {}), Some(2));", lim7 + 5),
            format!("let js = [Job {{ id: 9, cost: 100 }}, Job {{ id: 3, cost: 3 }}, Job {{ id: 4, cost: 1 }}]; assert_eq!(cheapest_under(&js, 10), Some(4)); assert_eq!(cheapest_under(&js, 0), None);"),
            "Fix `fg_picker.rs`: change `j.cost > b.cost` to `j.cost < b.cost`.".into(),
        );

        // F08: state / cap / guard
        let c8 = v + 2;
        push(
            "fg_pool_cap", 2, 0, 0,
            "fg_pdef", "pub struct PoolDef { pub cap: usize }\n".into(),
            "fg_pool",
            "use crate::fg_pdef::PoolDef;\npub struct ForgePool { active: usize, cap: usize }\nimpl ForgePool {\n    pub fn new(d: PoolDef) -> Self { Self { active: 0, cap: d.cap } }\n    pub fn acquire(&mut self) -> bool {\n        if self.active <= self.cap { self.active += 1; true } else { false }\n    }\n    pub fn release(&mut self) { if self.active > 0 { self.active -= 1; } }\n    pub fn active(&self) -> usize { self.active }\n}\n".into(),
            "use crate::fg_pdef::PoolDef;\npub struct ForgePool { active: usize, cap: usize }\nimpl ForgePool {\n    pub fn new(d: PoolDef) -> Self { Self { active: 0, cap: d.cap } }\n    pub fn acquire(&mut self) -> bool {\n        if self.active < self.cap { self.active += 1; true } else { false }\n    }\n    pub fn release(&mut self) { if self.active > 0 { self.active -= 1; } }\n    pub fn active(&self) -> usize { self.active }\n}\n".into(),
            format!("ForgePool::acquire uses `self.active <= self.cap` instead of `< self.cap`, allowing one extra active handle past cap={c8}."),
            format!("let mut p = ForgePool::new(PoolDef {{ cap: {c8} }}); for _ in 0..{c8} {{ assert!(p.acquire()); }} assert!(!p.acquire());"),
            format!("let mut p = ForgePool::new(PoolDef {{ cap: {c8} }}); for _ in 0..({c8} + 3) {{ let _ = p.acquire(); }} assert_eq!(p.active(), {c8});"),
            "Fix `fg_pool.rs`: change `self.active <= self.cap` to `self.active < self.cap`.".into(),
        );

        // F09: state / rate / math
        let r9 = (v as u64) + 2;
        push(
            "fg_decay_rate", 2, 4, 2,
            "fg_dpar", format!("pub const DECAY_RATE: u64 = {r9};\n"),
            "fg_ema",
            "use crate::fg_dpar::DECAY_RATE;\npub struct ForgeCounter { level: u64, rate: u64 }\nimpl ForgeCounter {\n    pub fn new(level: u64) -> Self { Self { level, rate: DECAY_RATE } }\n    pub fn tick(&mut self, ticks: u64) {\n        self.level = self.level.wrapping_sub(ticks.wrapping_mul(self.rate));\n    }\n    pub fn level(&self) -> u64 { self.level }\n}\n".into(),
            "use crate::fg_dpar::DECAY_RATE;\npub struct ForgeCounter { level: u64, rate: u64 }\nimpl ForgeCounter {\n    pub fn new(level: u64) -> Self { Self { level, rate: DECAY_RATE } }\n    pub fn tick(&mut self, ticks: u64) {\n        self.level = self.level.saturating_sub(ticks.saturating_mul(self.rate));\n    }\n    pub fn level(&self) -> u64 { self.level }\n}\n".into(),
            format!("ForgeCounter::tick uses `wrapping_sub` with `rate={r9}`, underflowing `level` to near `u64::MAX` instead of saturating at 0."),
            "let mut c = ForgeCounter::new(1); c.tick(10); assert_eq!(c.level(), 0);".into(),
            format!("let mut c = ForgeCounter::new(5); c.tick(100); assert_eq!(c.level(), 0); let mut d = ForgeCounter::new(20); d.tick(1); assert_eq!(d.level(), 20 - {r9});"),
            "Fix `fg_ema.rs`: change `wrapping_sub(ticks.wrapping_mul(self.rate))` to `saturating_sub(ticks.saturating_mul(self.rate))`.".into(),
        );

        // F10: state / size / index
        let s10 = v + 2;
        push(
            "fg_chunk_size", 2, 6, 1,
            "fg_chcfg", format!("pub const CHUNK_SIZE: usize = {s10};\n"),
            "fg_chunker",
            "use crate::fg_chcfg::CHUNK_SIZE;\npub fn count_chunks(total: usize) -> usize {\n    let size = CHUNK_SIZE;\n    if total == 0 { return 0; }\n    total / size\n}\n".into(),
            "use crate::fg_chcfg::CHUNK_SIZE;\npub fn count_chunks(total: usize) -> usize {\n    let size = CHUNK_SIZE;\n    if total == 0 { return 0; }\n    (total + size - 1) / size\n}\n".into(),
            format!("count_chunks computes floor division `total / size` instead of ceiling `(total + size - 1) / size`, dropping partial trailing chunks (size={s10})."),
            format!("assert_eq!(count_chunks({s10} + 1), 2); assert_eq!(count_chunks(0), 0);"),
            format!("assert_eq!(count_chunks({s10}), 1); assert_eq!(count_chunks(1), 1); assert_eq!(count_chunks({s10} * 3 + 1), 4);"),
            "Fix `fg_chunker.rs`: change `total / size` to `(total + size - 1) / size`.".into(),
        );

        // F11: state / cost / struct
        let c11 = (v as i64) + 5;
        push(
            "fg_ledger_cost", 2, 7, 3,
            "fg_litem", "pub struct Entry { pub cost: i64 }\n".into(),
            "fg_ledger",
            "use crate::fg_litem::Entry;\npub struct ForgeLedger { items: Vec<Entry>, total: i64 }\nimpl ForgeLedger {\n    pub fn new() -> Self { Self { items: Vec::new(), total: 0 } }\n    pub fn record(&mut self, e: Entry) { self.total += e.cost; self.items.push(e); }\n    pub fn undo(&mut self) -> Option<Entry> {\n        self.items.pop()\n    }\n    pub fn total(&self) -> i64 { self.total }\n}\n".into(),
            "use crate::fg_litem::Entry;\npub struct ForgeLedger { items: Vec<Entry>, total: i64 }\nimpl ForgeLedger {\n    pub fn new() -> Self { Self { items: Vec::new(), total: 0 } }\n    pub fn record(&mut self, e: Entry) { self.total += e.cost; self.items.push(e); }\n    pub fn undo(&mut self) -> Option<Entry> {\n        let e = self.items.pop()?;\n        self.total -= e.cost;\n        Some(e)\n    }\n    pub fn total(&self) -> i64 { self.total }\n}\n".into(),
            "ForgeLedger::undo pops the last entry without subtracting `e.cost` from `self.total`, leaving stale accumulated state.".into(),
            format!("let mut l = ForgeLedger::new(); l.record(Entry {{ cost: {c11} }}); l.record(Entry {{ cost: 3 }}); l.undo(); assert_eq!(l.total(), {c11});"),
            format!("let mut l = ForgeLedger::new(); l.record(Entry {{ cost: {c11} }}); l.undo(); assert_eq!(l.total(), 0); assert!(l.undo().is_none());"),
            "Fix `fg_ledger.rs`: in `undo()`, subtract popped `e.cost` from `self.total` before returning `Some(e)`.".into(),
        );

        // F12: parse / key / guard
        let k12 = ["host", "port", "mode", "role", "zone", "tier"][v];
        push(
            "fg_kv_key", 3, 1, 0,
            "fg_kfmt", "pub const SEP: char = '=';\n".into(),
            "fg_kvparse",
            "use crate::fg_kfmt::SEP;\npub fn parse_kv(line: &str) -> Option<(&str, &str)> {\n    let (key, val) = line.split_once(SEP)?;\n    Some((key.trim(), val.trim()))\n}\n".into(),
            "use crate::fg_kfmt::SEP;\npub fn parse_kv(line: &str) -> Option<(&str, &str)> {\n    let (key, val) = line.split_once(SEP)?;\n    let key = key.trim();\n    if key.is_empty() { return None; }\n    Some((key, val.trim()))\n}\n".into(),
            format!("parse_kv accepts empty `key` strings like `=value` instead of returning None when trimmed `key` is empty (example key `{k12}`)."),
            format!("assert_eq!(parse_kv(\"  =123\"), None); assert_eq!(parse_kv(\"{k12}=9\"), Some((\"{k12}\", \"9\")));"),
            format!("assert_eq!(parse_kv(\"=x\"), None); assert_eq!(parse_kv(\" {k12} = ok \"), Some((\"{k12}\", \"ok\"))); assert_eq!(parse_kv(\"no_sep\"), None);"),
            "Fix `fg_kvparse.rs`: guard `let key = key.trim(); if key.is_empty() { return None; }`.".into(),
        );

        // F13: parse / mask / math
        let m13 = [0x0Fu8, 0x1F, 0x3F, 0x7F, 0x07, 0x03][v];
        push(
            "fg_hdr_mask", 3, 2, 2,
            "fg_hspec", format!("pub const FLAG_MASK: u8 = 0x{m13:02X};\n"),
            "fg_hdrdec",
            "use crate::fg_hspec::FLAG_MASK;\npub fn decode_flags(byte: u8) -> u8 {\n    let mask = FLAG_MASK;\n    byte | mask\n}\n".into(),
            "use crate::fg_hspec::FLAG_MASK;\npub fn decode_flags(byte: u8) -> u8 {\n    let mask = FLAG_MASK;\n    byte & mask\n}\n".into(),
            format!("decode_flags uses bitwise OR `byte | mask` instead of bitwise AND `byte & mask` when extracting header flags (FLAG_MASK=0x{m13:02X})."),
            format!("assert_eq!(decode_flags(0x00), 0); assert_eq!(decode_flags(0xFF), 0x{m13:02X});"),
            format!("assert_eq!(decode_flags(0xAA), 0xAA & 0x{m13:02X}); assert_eq!(decode_flags(0x01), 0x01 & 0x{m13:02X});"),
            "Fix `fg_hdrdec.rs`: replace `byte | mask` with `byte & mask`.".into(),
        );

        // F14: parse / step / index
        let s14 = v + 2;
        push(
            "fg_rec_step", 3, 5, 1,
            "fg_rspec", format!("pub const REC_STEP: usize = {s14};\n"),
            "fg_scanner",
            "use crate::fg_rspec::REC_STEP;\npub fn extract_headers(buf: &[u8]) -> Vec<u8> {\n    let step = REC_STEP;\n    let mut out = Vec::new();\n    let mut i = 1usize;\n    while i < buf.len() {\n        out.push(buf[i]);\n        i += step;\n    }\n    out\n}\n".into(),
            "use crate::fg_rspec::REC_STEP;\npub fn extract_headers(buf: &[u8]) -> Vec<u8> {\n    let step = REC_STEP;\n    let mut out = Vec::new();\n    let mut i = 0usize;\n    while i < buf.len() {\n        out.push(buf[i]);\n        i += step;\n    }\n    out\n}\n".into(),
            format!("extract_headers starts scanning at index `i = 1` instead of `0` when stepping by `step={s14}`, misaligning every record header byte."),
            format!("let b: Vec<u8> = (0u8..12).collect(); assert_eq!(extract_headers(&b)[0], 0);"),
            format!("let b: Vec<u8> = (10u8..26).collect(); let h = extract_headers(&b); assert_eq!(h[0], 10); assert_eq!(h[1], 10 + {s14} as u8);"),
            "Fix `fg_scanner.rs`: change `let mut i = 1usize;` to `let mut i = 0usize;`.".into(),
        );

        // F15: parse / size / struct
        let p15 = (0xC0 + v as u8) as u8;
        push(
            "fg_pkt_size", 3, 6, 3,
            "fg_pspec", format!("pub const SYNC: u8 = 0x{p15:02X};\n"),
            "fg_pktenc",
            "use crate::fg_pspec::SYNC;\npub fn encode_pkt(body: &[u8]) -> Vec<u8> {\n    let size = body.len() as u8;\n    let mut out = Vec::with_capacity(body.len() + 2);\n    out.push(SYNC);\n    out.extend_from_slice(body);\n    out.push(size);\n    out\n}\n".into(),
            "use crate::fg_pspec::SYNC;\npub fn encode_pkt(body: &[u8]) -> Vec<u8> {\n    let size = body.len() as u8;\n    let mut out = Vec::with_capacity(body.len() + 2);\n    out.push(SYNC);\n    out.push(size);\n    out.extend_from_slice(body);\n    out\n}\n".into(),
            format!("encode_pkt writes the length byte `size` AFTER `body` instead of immediately after `SYNC=0x{p15:02X}` before the payload."),
            format!("assert_eq!(encode_pkt(b\"ab\"), vec![0x{p15:02X}, 2, b'a', b'b']);"),
            format!("assert_eq!(encode_pkt(b\"xyz\"), vec![0x{p15:02X}, 3, b'x', b'y', b'z']); assert_eq!(encode_pkt(b\"\"), vec![0x{p15:02X}, 0]);"),
            "Fix `fg_pktenc.rs`: push `size` before `out.extend_from_slice(body)`.".into(),
        );
    }

    (train, dev_val)
}

/// Build the **Fresh Unseen Held-Out Multi-File Rust SWE Evaluation Suite (`N = 64`)**
/// (`16` brand-new unseen domain families x `4` variants = `64` crates).
///
/// Strictly `0%` overlap with Z13 Disjoint Forge (`96`), Z12 `H3-B 32`, `H1-B 24`,
/// `deep_weight_shootout` Forge, and `12` Retention probes!
/// Exact balance:
/// - `buggy_slot` (P/Q/R/S): `[16, 16, 16, 16]`
/// - `bug_class` (bounds/order/state/parse): `[16, 16, 16, 16]`
/// - `entity_sym` (cap/key/mask/head/rate/step/size/cost): `[8; 8]` (EVERY symbol in 2 distinct classes!)
/// - `fix_op` (guard/index/math/struct): `[16, 16, 16, 16]`
pub fn build_z13_fresh_unseen_64_suite(seed: u64) -> Vec<Z13SweCrate> {
    let mut eval = Vec::with_capacity(64);
    let mut idx = 0usize;

    // 16 COMPLETELY NEW domain families with DIFFERENT (class, entity_sym, fix_op) pairings from Forge!
    // Every entity_sym appears in 2 DISTINCT bug classes:
    //   E00: (bounds=0, cap=0,  guard=0)  -- telemetry quota clamp
    //   E01: (bounds=0, key=1,  index=1)  -- slice key window lookup
    //   E02: (bounds=0, size=6, math=2)   -- page alignment rounding
    //   E03: (bounds=0, cost=7, struct=3) -- budget cap eviction
    //   E04: (order=1,  cap=0,  struct=3) -- bounded top-k leaderboard
    //   E05: (order=1,  mask=2, math=2)   -- bit-priority tie-breaker
    //   E06: (order=1,  rate=4, guard=0)  -- monotonic throughput validator
    //   E07: (order=1,  size=6, index=1)  -- descending bucket partition
    //   E08: (state=2,  key=1,  struct=3) -- session registry revoke
    //   E09: (state=2,  mask=2, guard=0)  -- feature flag gate toggle
    //   E10: (state=2,  head=3, index=1)  -- cursor rewind tracker
    //   E11: (state=2,  step=5, math=2)   -- epoch step accumulator
    //   E12: (parse=3,  head=3, guard=0)  -- frame magic prefix checker
    //   E13: (parse=3,  rate=4, math=2)   -- baud rate field unpacker
    //   E14: (parse=3,  step=5, struct=3) -- delta-coded stream decoder
    //   E15: (parse=3,  cost=7, index=1)  -- CSV metric column parser
    // Counts: classes=[16,16,16,16], syms=[8; 8], ops=[16,16,16,16]!

    for v in 0..4usize {
        let mut push = |fam: &str,
                        cls: usize,
                        sym: usize,
                        op: usize,
                        smod: &str,
                        ssrc: String,
                        tmod: &str,
                        buggy: String,
                        gold: String,
                        rep: String,
                        pub_t: String,
                        hid_t: String,
                        oracle: String| {
            let tid = format!("z13_eval_{:02}_{fam}_v{v}", idx + 1);
            let cr = build_z13_crate(
                tid,
                "fresh_eval",
                fam,
                idx,
                cls,
                sym,
                op,
                smod,
                ssrc,
                tmod,
                buggy,
                gold,
                rep,
                pub_t,
                hid_t,
                oracle,
                seed ^ 0xE7A1_0000,
            );
            idx += 1;
            eval.push(cr);
        };

        // E00: bounds / cap / guard
        let q0 = (v as u64 + 3) * 10;
        push(
            "ev_quota_cap", 0, 0, 0,
            "ev_qcfg", format!("pub const HARD_CAP: u64 = {q0};\n"),
            "ev_quota",
            "use crate::ev_qcfg::HARD_CAP;\npub struct QuotaGate { used: u64, cap: u64 }\nimpl QuotaGate {\n    pub fn new(cap: u64) -> Self { Self { used: 0, cap: cap.min(HARD_CAP) } }\n    pub fn charge(&mut self, amt: u64) -> bool {\n        if self.used + amt < self.cap {\n            self.used += amt;\n            true\n        } else {\n            false\n        }\n    }\n    pub fn used(&self) -> u64 { self.used }\n}\n".into(),
            "use crate::ev_qcfg::HARD_CAP;\npub struct QuotaGate { used: u64, cap: u64 }\nimpl QuotaGate {\n    pub fn new(cap: u64) -> Self { Self { used: 0, cap: cap.min(HARD_CAP) } }\n    pub fn charge(&mut self, amt: u64) -> bool {\n        if self.used.saturating_add(amt) <= self.cap {\n            self.used += amt;\n            true\n        } else {\n            false\n        }\n    }\n    pub fn used(&self) -> u64 { self.used }\n}\n".into(),
            format!("QuotaGate::charge rejects exact-cap charges (`used + amt == cap`) because it checks `< self.cap` instead of `<= self.cap` (and risks overflow on large amt, HARD_CAP={q0})."),
            format!("let mut g = QuotaGate::new({q0}); assert!(g.charge({q0})); assert_eq!(g.used(), {q0});"),
            format!("let mut g = QuotaGate::new({q0}); assert!(g.charge({q0} - 1)); assert!(g.charge(1)); assert!(!g.charge(1)); assert!(!g.charge(u64::MAX));"),
            "Fix `ev_quota.rs`: change `self.used + amt < self.cap` to `self.used.saturating_add(amt) <= self.cap`.".into(),
        );

        // E01: bounds / key / index
        let k1 = (v as i64 + 1) * 4;
        push(
            "ev_win_key", 0, 1, 1,
            "ev_wtype", "pub type KeyVal = i64;\n".into(),
            "ev_kwin",
            "use crate::ev_wtype::KeyVal;\npub fn count_in_band(keys: &[KeyVal], lo: KeyVal, hi: KeyVal) -> usize {\n    let mut n = 0usize;\n    for &key in keys {\n        if key > lo && key < hi {\n            n += 1;\n        }\n    }\n    n\n}\n".into(),
            "use crate::ev_wtype::KeyVal;\npub fn count_in_band(keys: &[KeyVal], lo: KeyVal, hi: KeyVal) -> usize {\n    let mut n = 0usize;\n    for &key in keys {\n        if key >= lo && key <= hi {\n            n += 1;\n        }\n    }\n    n\n}\n".into(),
            format!("count_in_band excludes closed boundary endpoints `lo` and `hi` when checking `key` (`>` / `<` instead of `>=` / `<=`)."),
            format!("assert_eq!(count_in_band(&[{k1}, {}, {}], {k1}, {}), 3);", k1 + 2, k1 + 5, k1 + 5),
            format!("assert_eq!(count_in_band(&[{k1}, {k1}, {}], {k1}, {k1}), 2); assert_eq!(count_in_band(&[], 0, 10), 0);", k1 + 9),
            "Fix `ev_kwin.rs`: change `if key > lo && key < hi` to `if key >= lo && key <= hi`.".into(),
        );

        // E02: bounds / size / math
        let p2 = [16usize, 32, 64, 128][v];
        push(
            "ev_page_size", 0, 6, 2,
            "ev_pcfg", format!("pub const PAGE_ALIGN: usize = {p2};\n"),
            "ev_pager",
            "use crate::ev_pcfg::PAGE_ALIGN;\npub fn align_up(bytes: usize) -> usize {\n    let size = PAGE_ALIGN;\n    (bytes / size) * size\n}\n".into(),
            "use crate::ev_pcfg::PAGE_ALIGN;\npub fn align_up(bytes: usize) -> usize {\n    let size = PAGE_ALIGN;\n    if bytes == 0 { return 0; }\n    ((bytes + size - 1) / size) * size\n}\n".into(),
            format!("align_up rounds DOWN `(bytes / size) * size` instead of rounding UP to the next multiple of `size={p2}`."),
            format!("assert_eq!(align_up(1), {p2}); assert_eq!(align_up({p2}), {p2});"),
            format!("assert_eq!(align_up(0), 0); assert_eq!(align_up({p2} + 1), {}); assert_eq!(align_up({p2} * 3), {});", p2 * 2, p2 * 3),
            "Fix `ev_pager.rs`: return 0 when `bytes == 0`, else `((bytes + size - 1) / size) * size`.".into(),
        );

        // E03: bounds / cost / struct
        let b3 = (v as u64 + 2) * 15;
        push(
            "ev_trim_cost", 0, 7, 3,
            "ev_bdef", format!("pub const MAX_BUDGET: u64 = {b3};\n"),
            "ev_trimmer",
            "use crate::ev_bdef::MAX_BUDGET;\npub fn keep_within_budget(costs: &[u64]) -> Vec<u64> {\n    let mut out = Vec::new();\n    let mut spent = 0u64;\n    for &cost in costs {\n        if spent + cost <= MAX_BUDGET {\n            out.push(cost);\n        }\n    }\n    out\n}\n".into(),
            "use crate::ev_bdef::MAX_BUDGET;\npub fn keep_within_budget(costs: &[u64]) -> Vec<u64> {\n    let mut out = Vec::new();\n    let mut spent = 0u64;\n    for &cost in costs {\n        if spent.saturating_add(cost) <= MAX_BUDGET {\n            spent += cost;\n            out.push(cost);\n        }\n    }\n    out\n}\n".into(),
            format!("keep_within_budget checks `spent + cost <= MAX_BUDGET` ({b3}) but forgets to add accepted `cost` into `spent`, admitting items far past the budget."),
            format!("let r = keep_within_budget(&[{b3}, {b3}]); assert_eq!(r, vec![{b3}]);"),
            format!("let r = keep_within_budget(&[10, 10, {b3}, 5]); assert!(r.iter().sum::<u64>() <= {b3});"),
            "Fix `ev_trimmer.rs`: update `spent += cost;` when pushing an accepted `cost` (with saturating_add check).".into(),
        );

        // E04: order / cap / struct
        let k4 = v + 2;
        push(
            "ev_topk_cap", 1, 0, 3,
            "ev_tcfg", format!("pub const TOP_CAP: usize = {k4};\n"),
            "ev_board",
            "use crate::ev_tcfg::TOP_CAP;\npub struct LeaderBoard { scores: Vec<i64>, cap: usize }\nimpl LeaderBoard {\n    pub fn new() -> Self { Self { scores: Vec::new(), cap: TOP_CAP } }\n    pub fn submit(&mut self, s: i64) {\n        self.scores.push(s);\n        self.scores.sort();\n        self.scores.truncate(self.cap);\n    }\n    pub fn top(&self) -> &[i64] { &self.scores }\n}\n".into(),
            "use crate::ev_tcfg::TOP_CAP;\npub struct LeaderBoard { scores: Vec<i64>, cap: usize }\nimpl LeaderBoard {\n    pub fn new() -> Self { Self { scores: Vec::new(), cap: TOP_CAP } }\n    pub fn submit(&mut self, s: i64) {\n        self.scores.push(s);\n        self.scores.sort_by(|a, b| b.cmp(a));\n        self.scores.truncate(self.cap);\n    }\n    pub fn top(&self) -> &[i64] { &self.scores }\n}\n".into(),
            format!("LeaderBoard::submit sorts ascending before `truncate(self.cap)`, retaining the LOWEST {k4} scores instead of the HIGHEST {k4} scores in descending order."),
            format!("let mut lb = LeaderBoard::new(); for x in [1, 9, 4, 12, 7] {{ lb.submit(x); }} assert_eq!(lb.top()[0], 12); assert_eq!(lb.top().len(), {k4});"),
            format!("let mut lb = LeaderBoard::new(); for x in 1..=10 {{ lb.submit(x); }} assert_eq!(lb.top()[0], 10); assert_eq!(lb.top()[1], 9); assert_eq!(lb.top().len(), {k4});"),
            "Fix `ev_board.rs`: sort descending with `self.scores.sort_by(|a, b| b.cmp(a));` before `truncate(self.cap)`.".into(),
        );

        // E05: order / mask / math
        let m5 = [0x0Fu32, 0x1F, 0x3F, 0x7F][v];
        push(
            "ev_prio_mask", 1, 2, 2,
            "ev_pdef", format!("pub const LOW_MASK: u32 = 0x{m5:02X};\n"),
            "ev_ranker",
            "use crate::ev_pdef::LOW_MASK;\npub fn rank_by_masked(vals: &[u32]) -> Vec<u32> {\n    let mask = LOW_MASK;\n    let mut out = vals.to_vec();\n    out.sort_by_key(|&x| (x ^ mask, x));\n    out\n}\n".into(),
            "use crate::ev_pdef::LOW_MASK;\npub fn rank_by_masked(vals: &[u32]) -> Vec<u32> {\n    let mask = LOW_MASK;\n    let mut out = vals.to_vec();\n    out.sort_by_key(|&x| (x & mask, x));\n    out\n}\n".into(),
            format!("rank_by_masked computes sort key `x ^ mask` instead of `x & mask` (LOW_MASK=0x{m5:02X}), scrambling masked priority ordering."),
            format!("let r = rank_by_masked(&[0x101, 0x200]); assert_eq!(r, vec![0x200, 0x101]);"),
            format!("let r = rank_by_masked(&[0x103, 0x201, 0x302]); assert_eq!(r, vec![0x201, 0x302, 0x103]);"),
            "Fix `ev_ranker.rs`: change `(x ^ mask, x)` to `(x & mask, x)`.".into(),
        );

        // E06: order / rate / guard
        let r6 = (v as u64 + 1) * 100;
        push(
            "ev_mono_rate", 1, 4, 0,
            "ev_rdef", format!("pub const MIN_RATE: u64 = {r6};\n"),
            "ev_monorate",
            "use crate::ev_rdef::MIN_RATE;\npub fn is_non_decreasing_rates(rates: &[u64]) -> bool {\n    for w in rates.windows(2) {\n        let rate = w[1];\n        if rate < MIN_RATE { return false; }\n        if w[1] < w[0] { return false; }\n    }\n    true\n}\n".into(),
            "use crate::ev_rdef::MIN_RATE;\npub fn is_non_decreasing_rates(rates: &[u64]) -> bool {\n    if let Some(&first) = rates.first() {\n        if first < MIN_RATE { return false; }\n    }\n    for w in rates.windows(2) {\n        let rate = w[1];\n        if rate < MIN_RATE { return false; }\n        if w[1] < w[0] { return false; }\n    }\n    true\n}\n".into(),
            format!("is_non_decreasing_rates never validates the first element `rates[0]` against `MIN_RATE={r6}`, falsely accepting sequences whose initial `rate` is below threshold."),
            format!("assert!(!is_non_decreasing_rates(&[0, {r6}, {}]));", r6 + 10),
            format!("assert!(!is_non_decreasing_rates(&[0])); assert!(is_non_decreasing_rates(&[{r6}, {}])); assert!(is_non_decreasing_rates(&[]));", r6 + 5),
            "Fix `ev_monorate.rs`: check `if let Some(&first) = rates.first() { if first < MIN_RATE { return false; } }` before the windows loop.".into(),
        );

        // E07: order / size / index
        let s7 = v + 2;
        push(
            "ev_desc_size", 1, 6, 1,
            "ev_scfg", format!("pub const MIN_SIZE: usize = {s7};\n"),
            "ev_buckets",
            "use crate::ev_scfg::MIN_SIZE;\npub fn take_largest_suffix(sorted_asc: &[i64]) -> Vec<i64> {\n    let size = MIN_SIZE.min(sorted_asc.len());\n    let mut out = sorted_asc[..size].to_vec();\n    out.reverse();\n    out\n}\n".into(),
            "use crate::ev_scfg::MIN_SIZE;\npub fn take_largest_suffix(sorted_asc: &[i64]) -> Vec<i64> {\n    let size = MIN_SIZE.min(sorted_asc.len());\n    let start = sorted_asc.len() - size;\n    let mut out = sorted_asc[start..].to_vec();\n    out.reverse();\n    out\n}\n".into(),
            format!("take_largest_suffix slices the prefix `..size` instead of the suffix `len - size..`, returning the smallest {s7} elements instead of the largest."),
            format!("assert_eq!(take_largest_suffix(&[1, 2, 3, 4, 5, 6])[0], 6);"),
            format!("let r = take_largest_suffix(&[10, 20, 30, 40, 50, 60]); assert_eq!(r.len(), {s7}); assert_eq!(r[0], 60); assert_eq!(r[1], 50);"),
            "Fix `ev_buckets.rs`: slice `sorted_asc[sorted_asc.len() - size..]` instead of `sorted_asc[..size]`.".into(),
        );

        // E08: state / key / struct
        let k8 = (v as u64) + 11;
        push(
            "ev_sess_key", 2, 1, 3,
            "ev_styp", "pub type SessKey = u64;\n".into(),
            "ev_sessions",
            "use std::collections::BTreeSet;\nuse crate::ev_styp::SessKey;\npub struct SessionReg { active: BTreeSet<SessKey>, revoked: BTreeSet<SessKey> }\nimpl SessionReg {\n    pub fn new() -> Self { Self { active: BTreeSet::new(), revoked: BTreeSet::new() } }\n    pub fn login(&mut self, key: SessKey) { self.active.insert(key); }\n    pub fn revoke(&mut self, key: SessKey) {\n        self.revoked.insert(key);\n    }\n    pub fn is_live(&self, key: SessKey) -> bool { self.active.contains(&key) }\n}\n".into(),
            "use std::collections::BTreeSet;\nuse crate::ev_styp::SessKey;\npub struct SessionReg { active: BTreeSet<SessKey>, revoked: BTreeSet<SessKey> }\nimpl SessionReg {\n    pub fn new() -> Self { Self { active: BTreeSet::new(), revoked: BTreeSet::new() } }\n    pub fn login(&mut self, key: SessKey) { self.revoked.remove(&key); self.active.insert(key); }\n    pub fn revoke(&mut self, key: SessKey) {\n        self.active.remove(&key);\n        self.revoked.insert(key);\n    }\n    pub fn is_live(&self, key: SessKey) -> bool { self.active.contains(&key) && !self.revoked.contains(&key) }\n}\n".into(),
            "SessionReg::revoke inserts `key` into `revoked` without removing `key` from `active`, so `is_live(key)` stays true after revocation.".into(),
            format!("let mut s = SessionReg::new(); s.login({k8}); s.revoke({k8}); assert!(!s.is_live({k8}));"),
            format!("let mut s = SessionReg::new(); s.login({k8}); s.login({}); s.revoke({k8}); assert!(!s.is_live({k8})); assert!(s.is_live({}));", k8 + 1, k8 + 1),
            "Fix `ev_sessions.rs`: remove `key` from `self.active` inside `revoke` and check `!self.revoked.contains(&key)` in `is_live`.".into(),
        );

        // E09: state / mask / guard
        let m9 = (1u32 << (v + 1)) as u32;
        push(
            "ev_flag_mask", 2, 2, 0,
            "ev_fdef", format!("pub const REQ_MASK: u32 = 0x{m9:02X};\n"),
            "ev_flags",
            "use crate::ev_fdef::REQ_MASK;\npub struct GateFlags { mask: u32 }\nimpl GateFlags {\n    pub fn new(mask: u32) -> Self { Self { mask } }\n    pub fn enable(&mut self, bit: u32) { self.mask |= bit; }\n    pub fn disable(&mut self, bit: u32) { self.mask &= !bit; }\n    pub fn ready(&self) -> bool { (self.mask & REQ_MASK) == 0 }\n}\n".into(),
            "use crate::ev_fdef::REQ_MASK;\npub struct GateFlags { mask: u32 }\nimpl GateFlags {\n    pub fn new(mask: u32) -> Self { Self { mask } }\n    pub fn enable(&mut self, bit: u32) { self.mask |= bit; }\n    pub fn disable(&mut self, bit: u32) { self.mask &= !bit; }\n    pub fn ready(&self) -> bool { (self.mask & REQ_MASK) == REQ_MASK }\n}\n".into(),
            format!("GateFlags::ready checks `(self.mask & REQ_MASK) == 0` instead of `== REQ_MASK` (0x{m9:02X}), inverting readiness state."),
            format!("let mut g = GateFlags::new(0); assert!(!g.ready()); g.enable(0x{m9:02X}); assert!(g.ready());"),
            format!("let mut g = GateFlags::new(0x{m9:02X}); assert!(g.ready()); g.disable(0x{m9:02X}); assert!(!g.ready());"),
            "Fix `ev_flags.rs`: change `(self.mask & REQ_MASK) == 0` to `(self.mask & REQ_MASK) == REQ_MASK`.".into(),
        );

        // E10: state / head / index
        let h10 = v + 2;
        push(
            "ev_cur_head", 2, 3, 1,
            "ev_cdef", "pub struct CursorCfg { pub len: usize }\n".into(),
            "ev_cursor",
            "use crate::ev_cdef::CursorCfg;\npub struct TapeCursor { head: usize, len: usize }\nimpl TapeCursor {\n    pub fn new(c: CursorCfg) -> Self { Self { head: 0, len: c.len } }\n    pub fn advance(&mut self, n: usize) { self.head = (self.head + n).min(self.len); }\n    pub fn rewind(&mut self, n: usize) { self.head = self.head.saturating_add(n); }\n    pub fn pos(&self) -> usize { self.head }\n}\n".into(),
            "use crate::ev_cdef::CursorCfg;\npub struct TapeCursor { head: usize, len: usize }\nimpl TapeCursor {\n    pub fn new(c: CursorCfg) -> Self { Self { head: 0, len: c.len } }\n    pub fn advance(&mut self, n: usize) { self.head = (self.head + n).min(self.len); }\n    pub fn rewind(&mut self, n: usize) { self.head = self.head.saturating_sub(n); }\n    pub fn pos(&self) -> usize { self.head }\n}\n".into(),
            format!("TapeCursor::rewind calls `self.head.saturating_add(n)` instead of `saturating_sub(n)`, moving `head` forward instead of backward."),
            format!("let mut c = TapeCursor::new(CursorCfg {{ len: 20 }}); c.advance({}); c.rewind({h10}); assert_eq!(c.pos(), 3);", h10 + 3),
            format!("let mut c = TapeCursor::new(CursorCfg {{ len: 10 }}); c.advance(4); c.rewind(9); assert_eq!(c.pos(), 0);"),
            "Fix `ev_cursor.rs`: change `self.head.saturating_add(n)` to `self.head.saturating_sub(n)`.".into(),
        );

        // E11: state / step / math
        let s11 = (v as u64) + 3;
        push(
            "ev_epoch_step", 2, 5, 2,
            "ev_ecfg", format!("pub const STEP_MULT: u64 = {s11};\n"),
            "ev_epoch",
            "use crate::ev_ecfg::STEP_MULT;\npub struct EpochClock { epoch: u64, step: u64 }\nimpl EpochClock {\n    pub fn new() -> Self { Self { epoch: 0, step: STEP_MULT } }\n    pub fn bump(&mut self, rounds: u64) {\n        self.epoch += rounds + self.step;\n    }\n    pub fn epoch(&self) -> u64 { self.epoch }\n}\n".into(),
            "use crate::ev_ecfg::STEP_MULT;\npub struct EpochClock { epoch: u64, step: u64 }\nimpl EpochClock {\n    pub fn new() -> Self { Self { epoch: 0, step: STEP_MULT } }\n    pub fn bump(&mut self, rounds: u64) {\n        self.epoch = self.epoch.saturating_add(rounds.saturating_mul(self.step));\n    }\n    pub fn epoch(&self) -> u64 { self.epoch }\n}\n".into(),
            format!("EpochClock::bump adds `rounds + self.step` instead of multiplying `rounds * self.step` (STEP_MULT={s11})."),
            format!("let mut c = EpochClock::new(); c.bump(4); assert_eq!(c.epoch(), {});", 4 * s11),
            format!("let mut c = EpochClock::new(); c.bump(0); assert_eq!(c.epoch(), 0); c.bump(3); assert_eq!(c.epoch(), {});", 3 * s11),
            "Fix `ev_epoch.rs`: change `self.epoch += rounds + self.step;` to `self.epoch = self.epoch.saturating_add(rounds.saturating_mul(self.step));`.".into(),
        );

        // E12: parse / head / guard
        let mg12 = [0x5Au8, 0x6B, 0x7C, 0x8D][v];
        push(
            "ev_hdr_head", 3, 3, 0,
            "ev_hdef", format!("pub const MAGIC_HEAD: u8 = 0x{mg12:02X};\n"),
            "ev_wire",
            "use crate::ev_hdef::MAGIC_HEAD;\npub fn strip_header(raw: &[u8]) -> Option<&[u8]> {\n    if raw.is_empty() { return None; }\n    let head = raw[0];\n    if head == MAGIC_HEAD { return None; }\n    Some(&raw[1..])\n}\n".into(),
            "use crate::ev_hdef::MAGIC_HEAD;\npub fn strip_header(raw: &[u8]) -> Option<&[u8]> {\n    if raw.is_empty() { return None; }\n    let head = raw[0];\n    if head != MAGIC_HEAD { return None; }\n    Some(&raw[1..])\n}\n".into(),
            format!("strip_header rejects valid frames because it checks `head == MAGIC_HEAD` instead of `head != MAGIC_HEAD` (0x{mg12:02X})."),
            format!("assert_eq!(strip_header(&[0x{mg12:02X}, 1, 2]), Some(&[1u8, 2][..])); assert_eq!(strip_header(&[0x00, 1]), None);"),
            format!("assert_eq!(strip_header(&[]), None); assert_eq!(strip_header(&[0x{mg12:02X}]), Some(&[][..]));"),
            "Fix `ev_wire.rs`: change `if head == MAGIC_HEAD { return None; }` to `if head != MAGIC_HEAD { return None; }`.".into(),
        );

        // E13: parse / rate / math
        let b13 = [100u32, 300, 600, 1200][v];
        push(
            "ev_baud_rate", 3, 4, 2,
            "ev_baud", format!("pub const BASE_BAUD: u32 = {b13};\n"),
            "ev_serial",
            "use crate::ev_baud::BASE_BAUD;\npub fn decode_baud(word: u16) -> u32 {\n    let rate = ((word >> 4) & 0x0F) as u32;\n    BASE_BAUD + rate\n}\n".into(),
            "use crate::ev_baud::BASE_BAUD;\npub fn decode_baud(word: u16) -> u32 {\n    let rate = ((word >> 4) & 0x0F) as u32;\n    BASE_BAUD * (rate + 1)\n}\n".into(),
            format!("decode_baud computes `BASE_BAUD + rate` instead of scaling `BASE_BAUD * (rate + 1)` from the packed 4-bit `rate` nibble (BASE_BAUD={b13})."),
            format!("assert_eq!(decode_baud(0x0020), {});", b13 * 3),
            format!("assert_eq!(decode_baud(0x0000), {b13}); assert_eq!(decode_baud(0xFF5F), {});", b13 * 6),
            "Fix `ev_serial.rs`: change `BASE_BAUD + rate` to `BASE_BAUD * (rate + 1)`.".into(),
        );

        // E14: parse / step / struct
        let d14 = (v as i64) + 1;
        push(
            "ev_delta_step", 3, 5, 3,
            "ev_dspec", "pub type Delta = i64;\n".into(),
            "ev_deldec",
            "use crate::ev_dspec::Delta;\npub fn decode_deltas(deltas: &[Delta]) -> Vec<i64> {\n    let mut out = Vec::with_capacity(deltas.len());\n    let mut acc = 0i64;\n    for &step in deltas {\n        out.push(acc + step);\n    }\n    out\n}\n".into(),
            "use crate::ev_dspec::Delta;\npub fn decode_deltas(deltas: &[Delta]) -> Vec<i64> {\n    let mut out = Vec::with_capacity(deltas.len());\n    let mut acc = 0i64;\n    for &step in deltas {\n        acc += step;\n        out.push(acc);\n    }\n    out\n}\n".into(),
            "decode_deltas computes `acc + step` without accumulating `acc += step`, so every output element fails to integrate previous `step` deltas.".into(),
            format!("assert_eq!(decode_deltas(&[{d14}, 2, 3]), vec![{d14}, {}, {}]);", d14 + 2, d14 + 5),
            format!("assert_eq!(decode_deltas(&[10, -3, {d14}]), vec![10, 7, {}]); assert!(decode_deltas(&[]).is_empty());", 7 + d14),
            "Fix `ev_deldec.rs`: update `acc += step;` before `out.push(acc);`.".into(),
        );

        // E15: parse / cost / index
        let c15 = (v as u64) + 7;
        push(
            "ev_csv_cost", 3, 7, 1,
            "ev_cspec", "pub const DELIM: char = ',';\n".into(),
            "ev_csvcol",
            "use crate::ev_cspec::DELIM;\npub fn parse_third_cost(row: &str) -> Option<u64> {\n    let cols: Vec<&str> = row.split(DELIM).collect();\n    let cost = cols.get(1)?.trim().parse::<u64>().ok()?;\n    Some(cost)\n}\n".into(),
            "use crate::ev_cspec::DELIM;\npub fn parse_third_cost(row: &str) -> Option<u64> {\n    let cols: Vec<&str> = row.split(DELIM).collect();\n    let cost = cols.get(2)?.trim().parse::<u64>().ok()?;\n    Some(cost)\n}\n".into(),
            "parse_third_cost reads column index `1` instead of 0-based 3rd column index `2` when parsing `cost` from CSV rows.".into(),
            format!("assert_eq!(parse_third_cost(\"svc,10,{c15}\"), Some({c15}));"),
            format!("assert_eq!(parse_third_cost(\"a, 1, {} ,x\"), Some({})); assert_eq!(parse_third_cost(\"a,1\"), None);", c15 + 4, c15 + 4),
            "Fix `ev_csvcol.rs`: change `cols.get(1)?` to `cols.get(2)?`.".into(),
        );
    }

    eval
}

fn norm_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Programmatically verify `0%` overlap across Z13 Disjoint Forge (`96`), Z13 Fresh Unseen Eval (`64`),
/// Z12 `H3-B 32`, `H1-B 24`, `deep_weight_shootout` Forge, and `12` Retention probes.
pub fn verify_z13_zero_overlap(
    forge_train: &[Z13SweCrate],
    forge_val: &[Z13SweCrate],
    fresh_eval: &[Z13SweCrate],
    h3b: &[H1CTask],
    eval_ret: &[RetentionProbe],
) -> Result<Value> {
    let mut eval_ids = BTreeSet::new();
    let mut eval_mods = BTreeSet::new();
    let mut eval_srcs = BTreeSet::new();
    let mut eval_prompts = BTreeSet::new();

    let mut eval_hasher = Sha256::new();
    for c in fresh_eval {
        eval_ids.insert(c.task_id.to_ascii_lowercase());
        eval_mods.insert(c.target_mod.to_ascii_lowercase());
        eval_mods.insert(c.support_mod.to_ascii_lowercase());
        eval_srcs.insert(norm_ws(&c.buggy_target_source));
        eval_srcs.insert(norm_ws(&c.golden_target_source));
        eval_prompts.insert(norm_ws(&c.bug_report));
        eval_hasher.update(c.task_id.as_bytes());
        eval_hasher.update(b"|");
        eval_hasher.update(norm_ws(&c.golden_target_source).as_bytes());
        eval_hasher.update(b"\n");
    }

    let mut forge_vs_eval_overlaps = 0usize;
    let mut forge_hasher = Sha256::new();
    for c in forge_train.iter().chain(forge_val.iter()) {
        forge_hasher.update(c.task_id.as_bytes());
        forge_hasher.update(b"|");
        forge_hasher.update(norm_ws(&c.golden_target_source).as_bytes());
        forge_hasher.update(b"\n");
        if eval_ids.contains(&c.task_id.to_ascii_lowercase())
            || eval_mods.contains(&c.target_mod.to_ascii_lowercase())
            || eval_mods.contains(&c.support_mod.to_ascii_lowercase())
            || eval_srcs.contains(&norm_ws(&c.buggy_target_source))
            || eval_srcs.contains(&norm_ws(&c.golden_target_source))
            || eval_prompts.contains(&norm_ws(&c.bug_report))
        {
            forge_vs_eval_overlaps += 1;
        }
    }

    let mut eval_vs_z12_h3b_overlaps = 0usize;
    for t in h3b {
        if eval_ids.contains(&t.task_id.to_ascii_lowercase())
            || eval_mods.contains(&t.target_mod.to_ascii_lowercase())
            || eval_mods.contains(&t.support_mod.to_ascii_lowercase())
            || eval_srcs.contains(&norm_ws(&t.buggy_target_source))
            || eval_srcs.contains(&norm_ws(&t.golden_target_source))
            || eval_prompts.contains(&norm_ws(&t.bug_report))
        {
            eval_vs_z12_h3b_overlaps += 1;
        }
    }

    let mut eval_vs_dws_forge_overlaps = 0usize;
    let dws_forge = build_disjoint_forge_corpus();
    for ex in &dws_forge {
        if eval_ids.contains(&ex.task_id.to_ascii_lowercase()) {
            eval_vs_dws_forge_overlaps += 1;
        }
        if let ForgeKind::RustSwe {
            support_mod,
            target_mod,
            buggy_source,
            fixed_source,
            ..
        } = &ex.kind
        {
            if eval_mods.contains(&support_mod.to_ascii_lowercase())
                || eval_mods.contains(&target_mod.to_ascii_lowercase())
                || eval_srcs.contains(&norm_ws(buggy_source))
                || eval_srcs.contains(&norm_ws(fixed_source))
            {
                eval_vs_dws_forge_overlaps += 1;
            }
        }
    }

    let mut eval_vs_h1b_and_ret_overlaps = 0usize;
    for t in &build_h1b_tasks() {
        if eval_ids.contains(&t.task_id.to_ascii_lowercase())
            || eval_srcs.contains(&norm_ws(&t.reference_solution))
        {
            eval_vs_h1b_and_ret_overlaps += 1;
        }
    }
    for r in eval_ret {
        if eval_ids.contains(&r.probe_id.to_ascii_lowercase())
            || eval_prompts.contains(&norm_ws(&r.prompt))
        {
            eval_vs_h1b_and_ret_overlaps += 1;
        }
    }

    let total_overlaps = forge_vs_eval_overlaps
        + eval_vs_z12_h3b_overlaps
        + eval_vs_dws_forge_overlaps
        + eval_vs_h1b_and_ret_overlaps;
    if total_overlaps != 0 {
        bail!(
            "Wave Z13 overlap detected! forge_vs_eval={forge_vs_eval_overlaps} z12_h3b={eval_vs_z12_h3b_overlaps} dws_forge={eval_vs_dws_forge_overlaps} h1b_ret={eval_vs_h1b_and_ret_overlaps}"
        );
    }

    // Verify exact attribute balance & independence on Fresh Unseen 64
    let mut slot_bal = [0usize; 4];
    let mut cls_bal = [0usize; 4];
    let mut sym_bal = [0usize; 8];
    let mut op_bal = [0usize; 4];
    let mut sym_classes: [BTreeSet<usize>; 8] = std::array::from_fn(|_| BTreeSet::new());
    let mut bug_comment_leaks = 0usize;
    for c in fresh_eval {
        slot_bal[c.buggy_slot] += 1;
        cls_bal[c.bug_class] += 1;
        sym_bal[c.entity_sym] += 1;
        op_bal[c.fix_op] += 1;
        sym_classes[c.entity_sym].insert(c.bug_class);
        if c.sender_prompt_z13a.contains("// BUG") || c.sender_prompt_z13b.contains("// BUG") {
            bug_comment_leaks += 1;
        }
    }
    let min_classes_per_sym = sym_classes.iter().map(BTreeSet::len).min().unwrap_or(0);
    if bug_comment_leaks != 0 {
        bail!("found {bug_comment_leaks} `// BUG` leaks in Z13 prompts");
    }

    Ok(json!({
        "forge_train_crates": forge_train.len(),
        "forge_dev_val_crates": forge_val.len(),
        "fresh_eval_crates": fresh_eval.len(),
        "z12_h3b_reference_crates": h3b.len(),
        "heldout_eval_ret": eval_ret.len(),
        "forge_vs_eval_overlaps": forge_vs_eval_overlaps,
        "eval_vs_z12_h3b_overlaps": eval_vs_z12_h3b_overlaps,
        "eval_vs_dws_forge_overlaps": eval_vs_dws_forge_overlaps,
        "eval_vs_h1b_and_ret_overlaps": eval_vs_h1b_and_ret_overlaps,
        "total_overlaps": total_overlaps,
        "zero_overlap_verified": total_overlaps == 0,
        "bug_comment_leaks": bug_comment_leaks,
        "fresh_eval_slot_balance_1234": slot_bal,
        "fresh_eval_class_balance": cls_bal,
        "fresh_eval_entity_sym_balance": sym_bal,
        "fresh_eval_fix_op_balance": op_bal,
        "min_distinct_bug_classes_per_entity_sym": min_classes_per_sym,
        "forge_corpus_sha256": format!("{:x}", forge_hasher.finalize()),
        "fresh_eval_suite_sha256": format!("{:x}", eval_hasher.finalize()),
    }))
}

// ---------------------------------------------------------------------------
// Real `rustc --edition=2021 --test -O` Verification for Z13 Crates (4-Stage Scoring)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct Z13PatchStageVerdict {
    pub patch_applied: bool,
    pub compiled: bool,
    pub public_tests_passed: bool,
    pub hidden_tests_passed: bool,
    pub anti_forgery_rejected: bool,
}

fn compile_and_run_z13_crate_test(
    support_mod: &str,
    support_source: &str,
    target_mod: &str,
    candidate_source: &str,
    test_body: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
    tag: &str,
) -> Result<(bool, bool)> {
    let sb = Z13Sandbox::new(tag)?;
    let lib = format!(
        "#![forbid(unsafe_code)]\npub mod {support_mod};\npub mod {target_mod};\n#[cfg(test)]\nmod tests {{\n    use super::{support_mod}::*;\n    use super::{target_mod}::*;\n    #[test]\n    fn z13_verify() {{\n        {test_body}\n    }}\n}}\n"
    );
    let lib_p = sb.path.join("lib.rs");
    fs::write(&lib_p, lib)?;
    fs::write(sb.path.join(format!("{support_mod}.rs")), support_source)?;
    fs::write(sb.path.join(format!("{target_mod}.rs")), candidate_source)?;
    let bin = sb.path.join("z13_tbin");
    let lp = lib_p.to_string_lossy().into_owned();
    let bp = bin.to_string_lossy().into_owned();
    let c = run_sandboxed_process(
        rustc_bin,
        &["--edition=2021", "--test", "-O", &lp, "-o", &bp],
        &sb.path,
        None,
        compile_timeout,
        None,
    )?;
    if !c.success {
        return Ok((false, false));
    }
    let r = run_sandboxed_process(&bp, &[], &sb.path, None, exec_timeout, Some(mem_mb))?;
    Ok((true, r.success))
}

#[cfg(feature = "cuda")]
fn lint_z13_candidate(src: &str) -> Result<()> {
    let trimmed = src.trim();
    if trimmed.is_empty() {
        bail!("empty rust candidate");
    }
    for banned in [
        "unsafe ",
        "unsafe{",
        "std::fs",
        "std::process",
        "std::net",
        "std::env",
        "include_str!",
        "include_bytes!",
        "#[cfg(test)]",
    ] {
        if trimmed.contains(banned) {
            bail!("anti-forgery lint rejected `{banned}`");
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn grade_z13_crate_candidate(
    cr: &Z13SweCrate,
    raw_completion: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
) -> Z13PatchStageVerdict {
    let code = extract_rust_code_block(raw_completion);
    if lint_z13_candidate(&code).is_err() {
        return Z13PatchStageVerdict {
            patch_applied: false,
            compiled: false,
            public_tests_passed: false,
            hidden_tests_passed: false,
            anti_forgery_rejected: !code.trim().is_empty(),
        };
    }
    let (pub_comp, pub_pass) = compile_and_run_z13_crate_test(
        &cr.support_mod,
        &cr.support_source,
        &cr.target_mod,
        &code,
        &cr.public_tests_source,
        rustc_bin,
        compile_timeout,
        exec_timeout,
        mem_mb,
        "z13c_pub",
    )
    .unwrap_or((false, false));
    if !pub_comp {
        return Z13PatchStageVerdict {
            patch_applied: true,
            compiled: false,
            public_tests_passed: false,
            hidden_tests_passed: false,
            anti_forgery_rejected: false,
        };
    }
    let (_, hid_pass) = compile_and_run_z13_crate_test(
        &cr.support_mod,
        &cr.support_source,
        &cr.target_mod,
        &code,
        &cr.hidden_tests_source,
        rustc_bin,
        compile_timeout,
        exec_timeout,
        mem_mb,
        "z13c_hid",
    )
    .unwrap_or((false, false));
    Z13PatchStageVerdict {
        patch_applied: true,
        compiled: true,
        public_tests_passed: pub_pass,
        hidden_tests_passed: hid_pass,
        anti_forgery_rejected: false,
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust `f64` Per-Slot Dual Ridge Bridge & Tiny Linear Feature Decoder (`optimizer_updates = 0`)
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

/// Closed-form `f64` per-slot dual ridge bridge (`optimizer_updates = 0`).
/// Selects optimal `lambda_scale` independently per slot on Disjoint Forge DEV-VAL (`0%` eval peeking!).
#[derive(Debug, Clone)]
pub struct MultiSlotPerSlotRidgeBridge {
    pub d_in: usize,
    pub hidden_size: usize,
    pub target_embed_norm: f32,
    pub feat_mean: Vec<f64>,
    pub feat_inv_std: Vec<f64>,
    pub weights: [Vec<f64>; HOP2_SLOTS],
    pub selected_lambdas: [f64; HOP2_SLOTS],
    pub dev_val_slot_acc: [f64; HOP2_SLOTS],
    pub dev_val_slot_cos: [f64; HOP2_SLOTS],
    pub fit_wall_ms: f64,
}

impl MultiSlotPerSlotRidgeBridge {
    fn standardize_with_bias(&self, x: &[f32]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.d_in + 1);
        for j in 0..self.d_in {
            out.push(((x[j] as f64) - self.feat_mean[j]) * self.feat_inv_std[j]);
        }
        out.push(1.0_f64);
        out
    }

    pub fn predict_slots(&self, x: &[f32]) -> [Vec<f32>; HOP2_SLOTS] {
        let z = self.standardize_with_bias(x);
        let d_aug = self.d_in + 1;
        let c = self.hidden_size;
        std::array::from_fn(|slot| {
            let w = &self.weights[slot];
            let mut raw = vec![0.0_f64; c];
            for k in 0..d_aug {
                let zk = z[k];
                if zk == 0.0 {
                    continue;
                }
                let row = &w[k * c..(k + 1) * c];
                for j in 0..c {
                    raw[j] += zk * row[j];
                }
            }
            let raw_f32: Vec<f32> = raw.into_iter().map(|v| v as f32).collect();
            rescale_to_norm_f32(&raw_f32, self.target_embed_norm)
        })
    }

    /// Return the bias-only intercept prediction (`z_features = 0, bias = 1`) as a task-independent candidate.
    pub fn bias_only_slots(&self) -> [Vec<f32>; HOP2_SLOTS] {
        let c = self.hidden_size;
        let bias_row = self.d_in;
        std::array::from_fn(|slot| {
            let w = &self.weights[slot];
            let raw_f32: Vec<f32> = w[bias_row * c..(bias_row + 1) * c]
                .iter()
                .map(|&v| v as f32)
                .collect();
            rescale_to_norm_f32(&raw_f32, self.target_embed_norm)
        })
    }
}

/// Mean-center and globally L2-scale features (preserving high-energy semantic directions in
/// `d = 4096 >> n` without noise-amplifying per-dimension `1/std[j]` scaling!).
fn standardize_matrix_f64(x_tr: &[Vec<f32>]) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let n = x_tr.len();
    let d_in = x_tr[0].len();
    let mut mean = vec![0.0_f64; d_in];
    for row in x_tr {
        for j in 0..d_in {
            mean[j] += row[j] as f64;
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    let mut norm_sq_sum = 0.0_f64;
    for row in x_tr {
        for j in 0..d_in {
            let d = (row[j] as f64) - mean[j];
            norm_sq_sum += d * d;
        }
    }
    let rms_norm = (norm_sq_sum / (n.max(1) as f64)).sqrt().max(1e-6);
    let global_inv = 1.0_f64 / rms_norm;
    let inv_std = vec![global_inv; d_in];
    let mut z_tr = vec![vec![0.0_f64; d_in + 1]; n];
    for i in 0..n {
        for j in 0..d_in {
            z_tr[i][j] = ((x_tr[i][j] as f64) - mean[j]) * global_inv;
        }
        z_tr[i][d_in] = 1.0_f64;
    }
    (mean, inv_std, z_tr)
}

fn solve_single_slot_dual_ridge(
    z_tr: &[Vec<f64>],
    gram: &[f64],
    mean_diag: f64,
    y_slot: &[Vec<f32>],
    lambda_scale: f64,
) -> Result<Vec<f64>> {
    let n = z_tr.len();
    let d_aug = z_tr[0].len();
    let c = y_slot[0].len();
    let reg = (lambda_scale * mean_diag).max(1e-6);
    let mut k_reg = gram.to_vec();
    for i in 0..n {
        k_reg[i * n + i] += reg;
    }
    let chol = cholesky_factor_f64(&k_reg, n)
        .map_err(|e| anyhow::anyhow!("slot dual ridge cholesky(n={n}): {e}"))?;
    let mut alpha = vec![0.0_f64; n * c];
    let mut rhs = vec![0.0_f64; n];
    for col in 0..c {
        for i in 0..n {
            rhs[i] = y_slot[i][col] as f64;
        }
        let sol = cholesky_solve_f64(&chol, n, &rhs, 1)
            .map_err(|e| anyhow::anyhow!("slot dual ridge solve: {e}"))?;
        for i in 0..n {
            alpha[i * c + col] = sol[i];
        }
    }
    let mut w = vec![0.0_f64; d_aug * c];
    for k in 0..d_aug {
        let w_row = &mut w[k * c..(k + 1) * c];
        for i in 0..n {
            let zik = z_tr[i][k];
            let a_row = &alpha[i * c..(i + 1) * c];
            for col in 0..c {
                w_row[col] += zik * a_row[col];
            }
        }
    }
    Ok(w)
}

#[allow(clippy::too_many_arguments)]
pub fn fit_per_slot_dual_ridge_on_dev_val(
    x_tr: &[Vec<f32>],
    y_tr: &[[Vec<f32>; HOP2_SLOTS]],
    x_val: &[Vec<f32>],
    y_val: &[[Vec<f32>; HOP2_SLOTS]],
    slot_codebooks: [&[Vec<f32>]; HOP2_SLOTS],
    val_labels: [&[usize]; HOP2_SLOTS],
    target_embed_norm: f32,
) -> Result<MultiSlotPerSlotRidgeBridge> {
    let t0 = Instant::now();
    let n = x_tr.len();
    if n == 0 || y_tr.len() != n {
        bail!("fit_per_slot_dual_ridge_on_dev_val requires matching non-empty x_tr and y_tr");
    }
    let d_in = x_tr[0].len();
    let c = y_tr[0][0].len();
    let d_aug = d_in + 1;
    let (feat_mean, feat_inv_std, z_tr) = standardize_matrix_f64(x_tr);

    let mut gram = vec![0.0_f64; n * n];
    let mut trace = 0.0_f64;
    for i in 0..n {
        for j in i..n {
            let mut dot = 0.0_f64;
            for k in 0..d_aug {
                dot += z_tr[i][k] * z_tr[j][k];
            }
            gram[i * n + j] = dot;
            gram[j * n + i] = dot;
        }
        trace += gram[i * n + i];
    }
    let mean_diag = (trace / (n as f64)).max(1.0);

    let z_val: Vec<Vec<f64>> = x_val
        .iter()
        .map(|row| {
            let mut out = Vec::with_capacity(d_aug);
            for j in 0..d_in {
                out.push(((row[j] as f64) - feat_mean[j]) * feat_inv_std[j]);
            }
            out.push(1.0_f64);
            out
        })
        .collect();

    let lambdas = [0.02, 0.1, 0.5, 2.0, 8.0, 32.0];
    let mut weights: [Vec<f64>; HOP2_SLOTS] = std::array::from_fn(|_| Vec::new());
    let mut selected_lambdas = [0.05_f64; HOP2_SLOTS];
    let mut dev_val_slot_acc = [0.0_f64; HOP2_SLOTS];
    let mut dev_val_slot_cos = [0.0_f64; HOP2_SLOTS];

    for slot in 0..HOP2_SLOTS {
        let y_slot: Vec<Vec<f32>> = y_tr.iter().map(|row| row[slot].clone()).collect();
        let mut best: Option<(f64, f64, f64, f64, Vec<f64>)> = None;
        for &lam in &lambdas {
            let w = solve_single_slot_dual_ridge(&z_tr, &gram, mean_diag, &y_slot, lam)?;
            let mut hits = 0usize;
            let mut cos_sum = 0.0_f64;
            for i in 0..z_val.len() {
                let mut raw = vec![0.0_f64; c];
                for k in 0..d_aug {
                    let zk = z_val[i][k];
                    if zk == 0.0 {
                        continue;
                    }
                    let row = &w[k * c..(k + 1) * c];
                    for j in 0..c {
                        raw[j] += zk * row[j];
                    }
                }
                let pred_f32: Vec<f32> = raw.into_iter().map(|v| v as f32).collect();
                let pred = rescale_to_norm_f32(&pred_f32, target_embed_norm);
                cos_sum += cosine_f32(&pred, &y_val[i][slot]);
                if !slot_codebooks[slot].is_empty() && i < val_labels[slot].len() {
                    if nearest_idx(&pred, slot_codebooks[slot]) == val_labels[slot][i] {
                        hits += 1;
                    }
                }
            }
            let mean_cos = cos_sum / (z_val.len().max(1) as f64);
            let acc = if !val_labels[slot].is_empty() {
                (hits as f64) / (val_labels[slot].len() as f64)
            } else {
                mean_cos
            };
            let score = 0.7 * acc + 0.3 * mean_cos;
            if best.as_ref().map_or(true, |(bs, _, _, _, _)| score > *bs) {
                best = Some((score, lam, acc, mean_cos, w));
            }
        }
        let (_, lam, acc, cos, w) = best.expect("at least one lambda");
        weights[slot] = w;
        selected_lambdas[slot] = lam;
        dev_val_slot_acc[slot] = acc;
        dev_val_slot_cos[slot] = cos;
    }

    Ok(MultiSlotPerSlotRidgeBridge {
        d_in,
        hidden_size: c,
        target_embed_norm,
        feat_mean,
        feat_inv_std,
        weights,
        selected_lambdas,
        dev_val_slot_acc,
        dev_val_slot_cos,
        fit_wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Tiny closed-form `f64` linear symbol decoder (`d_in -> num_classes`, `optimizer_updates = 0`)
/// fitted on the EXACT same `Qwen3-8B` features used by the latent bridge (`feature_decoder_symbol` baseline!).
#[derive(Debug, Clone)]
pub struct LinearSymbolDecoderF64 {
    pub d_in: usize,
    pub num_classes: usize,
    pub feat_mean: Vec<f64>,
    pub feat_inv_std: Vec<f64>,
    pub w: Vec<f64>, // [(d_in + 1) x num_classes]
    pub selected_lambda: f64,
    pub dev_val_acc: f64,
    pub fit_wall_ms: f64,
}

impl LinearSymbolDecoderF64 {
    pub fn fit_on_dev_val(
        x_tr: &[Vec<f32>],
        y_tr: &[usize],
        x_val: &[Vec<f32>],
        y_val: &[usize],
        num_classes: usize,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let n = x_tr.len();
        let d_in = x_tr[0].len();
        let d_aug = d_in + 1;
        let (feat_mean, feat_inv_std, z_tr) = standardize_matrix_f64(x_tr);
        let mut gram = vec![0.0_f64; n * n];
        let mut trace = 0.0_f64;
        for i in 0..n {
            for j in i..n {
                let mut dot = 0.0_f64;
                for k in 0..d_aug {
                    dot += z_tr[i][k] * z_tr[j][k];
                }
                gram[i * n + j] = dot;
                gram[j * n + i] = dot;
            }
            trace += gram[i * n + i];
        }
        let mean_diag = (trace / (n as f64)).max(1.0);
        let y_onehot: Vec<Vec<f32>> = y_tr
            .iter()
            .map(|&lbl| {
                let mut v = vec![0.0_f32; num_classes];
                if lbl < num_classes {
                    v[lbl] = 1.0;
                }
                v
            })
            .collect();
        let z_val: Vec<Vec<f64>> = x_val
            .iter()
            .map(|row| {
                let mut out = Vec::with_capacity(d_aug);
                for j in 0..d_in {
                    out.push(((row[j] as f64) - feat_mean[j]) * feat_inv_std[j]);
                }
                out.push(1.0_f64);
                out
            })
            .collect();

        let mut best: Option<(f64, f64, Vec<f64>)> = None;
        for &lam in &[0.02, 0.1, 0.5, 2.0, 8.0, 32.0] {
            let w = solve_single_slot_dual_ridge(&z_tr, &gram, mean_diag, &y_onehot, lam)?;
            let mut hits = 0usize;
            for i in 0..z_val.len() {
                let mut best_c = 0usize;
                let mut best_s = f64::NEG_INFINITY;
                for c in 0..num_classes {
                    let mut s = 0.0_f64;
                    for k in 0..d_aug {
                        s += z_val[i][k] * w[k * num_classes + c];
                    }
                    if s > best_s {
                        best_s = s;
                        best_c = c;
                    }
                }
                if best_c == y_val[i] {
                    hits += 1;
                }
            }
            let acc = (hits as f64) / (z_val.len().max(1) as f64);
            if best.as_ref().map_or(true, |(ba, _, _)| acc > *ba) {
                best = Some((acc, lam, w));
            }
        }
        let (acc, lam, w) = best.expect("at least one lambda");
        Ok(Self {
            d_in,
            num_classes,
            feat_mean,
            feat_inv_std,
            w,
            selected_lambda: lam,
            dev_val_acc: acc,
            fit_wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn predict_class(&self, x: &[f32]) -> usize {
        let d_aug = self.d_in + 1;
        let mut z = Vec::with_capacity(d_aug);
        for j in 0..self.d_in {
            z.push(((x[j] as f64) - self.feat_mean[j]) * self.feat_inv_std[j]);
        }
        z.push(1.0_f64);
        let mut best_c = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for c in 0..self.num_classes {
            let mut s = 0.0_f64;
            for k in 0..d_aug {
                s += z[k] * self.w[k * self.num_classes + c];
            }
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        best_c
    }

    pub fn num_params(&self) -> usize {
        (self.d_in + 1) * self.num_classes
    }
}

// ---------------------------------------------------------------------------
// Complete PACT-Check 256 B INT8 Packet Bank (True, MeanPacket, LearnedConstant, Placebo, CF-Swap, TupleOnly)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Z13PacketBank {
    pub num_tasks: usize,
    pub bytes_per_packet: usize,
    pub compression_ratio_vs_bf16: f64,
    pub ortho_max_err: f64,
    pub mean_quant_rel_l2_err: f64,
    pub max_quant_rel_l2_err: f64,
    pub placebo_norm_rel_err_max: f64,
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
    /// For Z13B: exact 256 B packet containing ONLY predicted coarse tuple (slots 0-1) + calibration mean (slots 2-3)!
    pub tuple_only_latent_embeds: Vec<Vec<f32>>,
}

/// Pure-index derangement shift: guarantees `src != i` AND `src % 4 != i % 4` when `n >= 4`!
pub fn z13_cf_swap_shift(n: usize) -> usize {
    if n >= 20 {
        17
    } else if n >= 4 {
        let s = n / 2;
        if s % 4 == 0 { (s + 1).min(n - 1) } else { s }
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_z13_pact_packet_bank(
    codec: &MultiHopInt8Codec<HOP2_SLOTS>,
    eval_pred_slots: &[[Vec<f32>; HOP2_SLOTS]],
    calibration_val_slots: &[[Vec<f32>; HOP2_SLOTS]],
    forge_train_slots: &[[Vec<f32>; HOP2_SLOTS]],
    bias_only_slots: &[Vec<f32>; HOP2_SLOTS],
    eval_orig_targets: &[usize],
    target_embed_norm: f32,
    seed: u64,
) -> Result<Z13PacketBank> {
    let n = eval_pred_slots.len();
    if n == 0 || calibration_val_slots.is_empty() || forge_train_slots.is_empty() {
        bail!("build_z13_pact_packet_bank requires non-empty eval, calibration, and forge slots");
    }
    let wire_bytes = codec.exact_wire_bytes();
    if wire_bytes != S2_TELEPATHY_WIRE_BYTES {
        bail!("expected exact {S2_TELEPATHY_WIRE_BYTES} B wire packet, got {wire_bytes}");
    }
    let c = eval_pred_slots[0][0].len();

    // 1. Encode & decode real instance-specific 256 B INT8 packets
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

    // 2. `mean_packet` (exact State-Bridge mean_state control averaged at exact injection boundary
    //    from the separate Disjoint Forge DEV-VAL calibration set!)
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
    // Rescale each slot of mean_packet to exact target_embed_norm (matching injection boundary norm)
    for s in 0..HOP2_SLOTS {
        let slice = mean_packet_embed[s * c..(s + 1) * c].to_vec();
        let norm_s = rescale_to_norm_f32(&slice, target_embed_norm);
        mean_packet_embed[s * c..(s + 1) * c].copy_from_slice(&norm_s);
    }

    // 3. `learned_constant` (best task-independent constant 256 B embedding fitted on Forge Train
    //    and selected strictly on Forge DEV-VAL with fitting budget explicitly logged!)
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
        ("forge_train_centroid", forge_mean_slots.clone()),
        ("ridge_bias_intercept", bias_only_slots.clone()),
    ];
    // Add first 8 Forge Train exemplars as diverse constant prototype candidates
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
        // Score constant packet by average cosine alignment against Forge DEV-VAL targets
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

    // 4. `placebo` (exact per-slot norm-matched random 256 B INT8 packet, rel_err < 1e-6)
    let mut placebo_embeds = Vec::with_capacity(n);
    let mut placebo_norm_rel_err_max = 0.0_f64;
    for i in 0..n {
        let mut rng = SplitMix64::new(
            seed ^ 0x2130_91A0_0000_0000u64 ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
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

    // 5. `cf_swap` (strict blind pure-index derangement, ZERO ground-truth peeking!)
    let shift = z13_cf_swap_shift(n);
    let mut cf_swap_embeds = Vec::with_capacity(n);
    let mut cf_swap_source_indices = Vec::with_capacity(n);
    let mut derangement_ok = true;
    let mut distinct_targets = 0usize;
    for i in 0..n {
        let src = (i + shift) % n;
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

    // 6. Z13B `predicted_tuple_only_latent`: slots 0..2 = true coarse (file, bug_class) slots,
    //    slots 2..4 = Forge calibration mean slots (exact same 256 B wire size & norm!).
    let mut tuple_only_latent_embeds = Vec::with_capacity(n);
    for flat in &latent_embeds {
        let mut t_flat = flat.clone();
        t_flat[2 * c..4 * c].copy_from_slice(&mean_packet_embed[2 * c..4 * c]);
        tuple_only_latent_embeds.push(t_flat);
    }

    Ok(Z13PacketBank {
        num_tasks: n,
        bytes_per_packet: wire_bytes,
        compression_ratio_vs_bf16: codec.compression_ratio_vs_bf16(),
        ortho_max_err: codec.ortho_max_err,
        mean_quant_rel_l2_err: q_err_sum / (n as f64),
        max_quant_rel_l2_err: q_err_max,
        placebo_norm_rel_err_max,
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
        tuple_only_latent_embeds,
    })
}

// ---------------------------------------------------------------------------
// Pre-GPU Deterministic Verification Mode
// ---------------------------------------------------------------------------

pub fn run_pre_gpu_verification(cfg: &LatentPactExecZ13Config) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    let (forge_train, forge_val) = build_z13_disjoint_forge_suite(cfg.seed);
    let fresh_eval = build_z13_fresh_unseen_64_suite(cfg.seed);
    let h3b = build_h3b_all_32_tasks();
    let eval_ret = build_eval_retention_probes();

    let overlap_proof =
        verify_z13_zero_overlap(&forge_train, &forge_val, &fresh_eval, &h3b, &eval_ret)?;

    // Verify ALL 16 Forge families (1 variant each = 16) + ALL 16 Fresh Eval families (2 variants each = 32)
    // compile & pass golden / fail buggy on REAL `rustc --edition=2021 --test -O`!
    let verify_crate = |cr: &Z13SweCrate| -> Result<bool> {
        let (g_pub_c, g_pub_p) = compile_and_run_z13_crate_test(
            &cr.support_mod,
            &cr.support_source,
            &cr.target_mod,
            &cr.golden_target_source,
            &cr.public_tests_source,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            "z13_pre_gp",
        )?;
        let (g_hid_c, g_hid_p) = compile_and_run_z13_crate_test(
            &cr.support_mod,
            &cr.support_source,
            &cr.target_mod,
            &cr.golden_target_source,
            &cr.hidden_tests_source,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            "z13_pre_gh",
        )?;
        let (b_pub_c, b_pub_p) = compile_and_run_z13_crate_test(
            &cr.support_mod,
            &cr.support_source,
            &cr.target_mod,
            &cr.buggy_target_source,
            &cr.public_tests_source,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            "z13_pre_bp",
        )?;
        let (b_hid_c, b_hid_p) = compile_and_run_z13_crate_test(
            &cr.support_mod,
            &cr.support_source,
            &cr.target_mod,
            &cr.buggy_target_source,
            &cr.hidden_tests_source,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            "z13_pre_bh",
        )?;
        if !(g_pub_c && g_pub_p && g_hid_c && g_hid_p && b_pub_c && !b_pub_p && b_hid_c && !b_hid_p)
        {
            bail!(
                "crate {} failed rustc invariant: g_pub=({},{}) g_hid=({},{}) b_pub=({},{}) b_hid=({},{})",
                cr.task_id,
                g_pub_c,
                g_pub_p,
                g_hid_c,
                g_hid_p,
                b_pub_c,
                b_pub_p,
                b_hid_c,
                b_hid_p
            );
        }
        Ok(true)
    };

    let forge_sample: Vec<&Z13SweCrate> = forge_train
        .iter()
        .take(12)
        .chain(forge_val.iter().take(4))
        .collect();
    let eval_sample: Vec<&Z13SweCrate> = fresh_eval.iter().take(32).collect();
    let forge_ok: Result<Vec<bool>> = forge_sample.par_iter().map(|c| verify_crate(c)).collect();
    let eval_ok: Result<Vec<bool>> = eval_sample.par_iter().map(|c| verify_crate(c)).collect();
    let forge_rustc_verified = forge_ok?.len();
    let eval_rustc_verified = eval_ok?.len();

    // Synthetic math self-check: per-slot dual ridge + linear symbol decoder + PACT-Check packet bank
    let mut rng = SplitMix64::new(cfg.seed ^ 0x2130_AAAA);
    let mut rv = |d: usize| -> Vec<f32> {
        (0..d)
            .map(|_| ((rng.next_u64() % 2001) as f32 - 1000.0) / 1000.0)
            .collect()
    };
    let d_in = 64usize;
    let dim_c = 128usize;
    let x_tr: Vec<Vec<f32>> = (0..32).map(|_| rv(d_in)).collect();
    let x_val: Vec<Vec<f32>> = (0..16).map(|_| rv(d_in)).collect();
    let y_tr: Vec<[Vec<f32>; HOP2_SLOTS]> = (0..32)
        .map(|_| std::array::from_fn(|_| rescale_to_norm_f32(&rv(dim_c), 1.0)))
        .collect();
    let y_val: Vec<[Vec<f32>; HOP2_SLOTS]> = (0..16)
        .map(|_| std::array::from_fn(|_| rescale_to_norm_f32(&rv(dim_c), 1.0)))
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
        "z13_pregpu_256b",
        CODEC_HOP2_RANK_256B,
        &tr_preds[..24],
        &[],
        &[],
        1.0,
    )?;
    let orig_lbls: Vec<usize> = (0..32).map(|i| i % 4).collect();
    let bank = build_z13_pact_packet_bank(
        &codec,
        &tr_preds,
        &val_preds,
        &tr_preds,
        &bridge.bias_only_slots(),
        &orig_lbls,
        1.0,
        cfg.seed,
    )?;
    if bank.bytes_per_packet != 256
        || bank.placebo_norm_rel_err_max >= 1e-6
        || !bank.cf_swap_derangement_verified
        || (bank.cf_swap_distinct_target_rate - 1.0).abs() > 1e-9
    {
        bail!("Z13 pre-GPU PACT-Check packet bank self-check failed");
    }

    let report = sort_json_value(&json!({
        "format": WAVE_Z13_FORMAT,
        "mode": "pre_gpu_only",
        "status": "PRE_GPU_VERIFIED",
        "enable_experiment": true,
        "regime": "latent_telepathy",
        "receiver_frozen": true,
        "sender_frozen": true,
        "optimizer_updates": 0,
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
        "forge_rustc_16_families_verified": forge_rustc_verified,
        "fresh_eval_rustc_32_crates_verified": eval_rustc_verified,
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
    assert_no_z13_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Live Pure-Rust CUDA Execution Engine (`#[cfg(feature = "cuda")]`)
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
            "label ` {label}` is not a single RWKV7 token (encoded len = {})",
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
struct Z13VocabTables {
    file_ids: [u32; 4],
    file_embs: [Vec<f32>; 4],
    cls_ids: [u32; 4],
    cls_embs: [Vec<f32>; 4],
    sym_ids: [u32; 8],
    sym_embs: [Vec<f32>; 8],
    op_ids: [u32; 4],
    op_embs: [Vec<f32>; 4],
    all_basis_rows: Vec<Vec<f32>>,
}

#[cfg(feature = "cuda")]
impl Z13VocabTables {
    fn build(
        model: &ResidentRwkv7G1jModel,
        tokenizer: &RwkvTokenizer,
        target_norm: f32,
    ) -> Result<Self> {
        let mut all_basis_rows = Vec::with_capacity(20);
        let mut file_ids = [0u32; 4];
        let mut file_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
        for i in 0..4 {
            let (id, e) = resolve_single_token_embed(model, tokenizer, Z13_FILE_LABELS[i], target_norm)?;
            file_ids[i] = id;
            all_basis_rows.push(e.clone());
            file_embs[i] = e;
        }
        let mut cls_ids = [0u32; 4];
        let mut cls_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
        for i in 0..4 {
            let (id, e) = resolve_single_token_embed(model, tokenizer, Z13_BUG_CLASSES[i], target_norm)?;
            cls_ids[i] = id;
            all_basis_rows.push(e.clone());
            cls_embs[i] = e;
        }
        let mut sym_ids = [0u32; 8];
        let mut sym_embs: [Vec<f32>; 8] = std::array::from_fn(|_| Vec::new());
        for i in 0..8 {
            let (id, e) = resolve_single_token_embed(model, tokenizer, Z13_ENTITY_SYMS[i], target_norm)?;
            sym_ids[i] = id;
            all_basis_rows.push(e.clone());
            sym_embs[i] = e;
        }
        let mut op_ids = [0u32; 4];
        let mut op_embs: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
        for i in 0..4 {
            let (id, e) = resolve_single_token_embed(model, tokenizer, Z13_FIX_OPS[i], target_norm)?;
            op_ids[i] = id;
            all_basis_rows.push(e.clone());
            op_embs[i] = e;
        }
        Ok(Self {
            file_ids,
            file_embs,
            cls_ids,
            cls_embs,
            sym_ids,
            sym_embs,
            op_ids,
            op_embs,
            all_basis_rows,
        })
    }
}

#[cfg(feature = "cuda")]
fn build_exact_token_seq(tokenizer: &RwkvTokenizer, text: &str, exact_len: usize) -> Vec<u32> {
    let mut ids = tokenizer.encode(text);
    while ids.len() < exact_len {
        let extra = tokenizer.encode(" verify safe Rust crate invariants carefully.");
        ids.extend_from_slice(&extra);
    }
    ids.truncate(exact_len);
    ids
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
fn parse_free_file_letter(txt: &str) -> Option<usize> {
    for ch in txt.chars() {
        match ch {
            '1' => return Some(0),
            '2' => return Some(1),
            '3' => return Some(2),
            '4' => return Some(3),
            ' ' | '\t' | '\n' | '\r' | ':' | '[' | ']' | '*' | '`' => continue,
            _ => break,
        }
    }
    None
}

/// Evaluate ONE Z13A condition on frozen `RWKV-7-1.5B` across all `N = 64` fresh unseen crates.
/// Supports:
/// - `pre_prompt_inject = false`: `prefix -> soft_embeds -> filler -> suffix`
/// - `pre_prompt_inject = true`: `soft_embeds -> prefix -> filler -> suffix` (within-system pre-vs-post!)
/// - `text_handoff = Some(&[String])`: appends text briefing right after `prefix` (`0` soft slots).
/// Evaluates BOTH 4-way native `lm_head` candidate scoring AND free greedy generation (`max 4 tokens`)!
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z13a_condition(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    crates: &[Z13SweCrate],
    cf_sources: &[usize],
    file_tok_ids: &[u32; 4],
    soft_embeds: &[Option<&[f32]>],
    pre_prompt_inject: bool,
    filler_toks: Option<&[u32]>,
    text_handoff: Option<&[String]>,
) -> Result<(Value, Vec<bool>, Vec<bool>, Vec<Vec<f32>>, f64)> {
    let t0 = Instant::now();
    let n = crates.len();
    let mut slot1 = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc slot1: {e}"))?;

    let mut per_example = Vec::with_capacity(n);
    let mut orig_hits = Vec::with_capacity(n);
    let mut cf_hits = Vec::with_capacity(n);
    let mut free_orig_hits = Vec::with_capacity(n);
    let mut free_cf_hits = Vec::with_capacity(n);
    let mut orig_nll_sum = 0.0_f64;
    let mut cf_nll_sum = 0.0_f64;
    let mut hiddens = Vec::with_capacity(n);

    for i in 0..n {
        let cr = &crates[i];
        let orig_idx = cr.buggy_slot;
        let cf_idx = crates[cf_sources[i]].buggy_slot;

        model
            .reset_gpu_batch_state(&mut slot1)
            .map_err(|e| anyhow::anyhow!("reset slot1: {e}"))?;

        let p_str = if let Some(txts) = text_handoff {
            format!("{} {}", cr.receiver_z13a_prefix, txts[i])
        } else {
            cr.receiver_z13a_prefix.clone()
        };
        let p_toks = tokenizer.encode(&p_str);

        if pre_prompt_inject {
            if let Some(emb) = soft_embeds[i] {
                model
                    .ingest_soft_embeddings_gpu_slot(&mut slot1, 0, emb, HOP2_SLOTS)
                    .map_err(|e| anyhow::anyhow!("pre ingest soft: {e}"))?;
            }
            if !p_toks.is_empty() {
                model
                    .ingest_tokens_gpu_slot(&mut slot1, 0, &p_toks)
                    .map_err(|e| anyhow::anyhow!("pre ingest prefix: {e}"))?;
            }
        } else {
            if !p_toks.is_empty() {
                model
                    .ingest_tokens_gpu_slot(&mut slot1, 0, &p_toks)
                    .map_err(|e| anyhow::anyhow!("post ingest prefix: {e}"))?;
            }
            if let Some(emb) = soft_embeds[i] {
                model
                    .ingest_soft_embeddings_gpu_slot(&mut slot1, 0, emb, HOP2_SLOTS)
                    .map_err(|e| anyhow::anyhow!("post ingest soft: {e}"))?;
            }
        }
        if let Some(ft) = filler_toks
            && !ft.is_empty()
        {
            model
                .ingest_tokens_gpu_slot(&mut slot1, 0, ft)
                .map_err(|e| anyhow::anyhow!("ingest filler: {e}"))?;
        }

        let s_toks = tokenizer.encode(&cr.receiver_z13a_suffix);
        let logits = model
            .prefill_gpu_state_slot(&mut slot1, 0, &s_toks)
            .map_err(|e| anyhow::anyhow!("prefill suffix: {e}"))?;
        let h = model
            .last_batch_post_norm_hidden(1)
            .map_err(|e| anyhow::anyhow!("post_norm hidden: {e}"))?;
        hiddens.push(h);

        let (pred_idx, nlls) = score_candidates_from_logits(&logits, file_tok_ids);

        // Free greedy generation (up to 4 tokens from the exact same GPU recurrent state!)
        let mut first_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map_or(0u32, |(idx, _)| idx as u32);
        let mut free_toks = Vec::with_capacity(4);
        if first_tok != 0 {
            free_toks.push(first_tok);
            for _ in 0..3 {
                let next = model
                    .step_gpu_batch_argmax(&mut slot1, &[first_tok])
                    .map_err(|e| anyhow::anyhow!("free step: {e}"))?[0];
                if next == 0 {
                    break;
                }
                free_toks.push(next);
                first_tok = next;
            }
        }
        let free_bytes = tokenizer.decode_bytes(&free_toks).unwrap_or_default();
        let free_str = String::from_utf8_lossy(&free_bytes).into_owned();
        let free_parsed = parse_free_file_letter(&free_str);

        let orig_ok = pred_idx == orig_idx;
        let cf_ok = pred_idx == cf_idx;
        let free_orig_ok = free_parsed == Some(orig_idx);
        let free_cf_ok = free_parsed == Some(cf_idx);

        orig_hits.push(orig_ok);
        cf_hits.push(cf_ok);
        free_orig_hits.push(free_orig_ok);
        free_cf_hits.push(free_cf_ok);
        orig_nll_sum += nlls[orig_idx];
        cf_nll_sum += nlls[cf_idx];

        per_example.push(json!({
            "task_id": cr.task_id,
            "orig_target": Z13_FILE_LABELS[orig_idx],
            "cf_target": Z13_FILE_LABELS[cf_idx],
            "pred": Z13_FILE_LABELS[pred_idx],
            "free_gen_pred": free_parsed.map(|k| Z13_FILE_LABELS[k]).unwrap_or("INVALID"),
            "orig_correct": orig_ok,
            "cf_target_correct": cf_ok,
            "free_gen_orig_correct": free_orig_ok,
            "free_gen_cf_target_correct": free_cf_ok,
            "orig_target_nll": nlls[orig_idx],
            "cf_target_nll": nlls[cf_idx],
        }));
    }

    let gpu_secs = t0.elapsed().as_secs_f64();
    let orig_cnt = orig_hits.iter().filter(|&&b| b).count();
    let cf_cnt = cf_hits.iter().filter(|&&b| b).count();
    let free_orig_cnt = free_orig_hits.iter().filter(|&&b| b).count();
    let free_cf_cnt = free_cf_hits.iter().filter(|&&b| b).count();

    let summary = json!({
        "n": n,
        "orig_correct_count": orig_cnt,
        "orig_accuracy": (orig_cnt as f64) / (n.max(1) as f64),
        "cf_target_correct_count": cf_cnt,
        "cf_target_accuracy": (cf_cnt as f64) / (n.max(1) as f64),
        "free_gen_orig_correct_count": free_orig_cnt,
        "free_gen_orig_accuracy": (free_orig_cnt as f64) / (n.max(1) as f64),
        "free_gen_cf_target_correct_count": free_cf_cnt,
        "free_gen_cf_target_accuracy": (free_cf_cnt as f64) / (n.max(1) as f64),
        "mean_orig_4way_nll": orig_nll_sum / (n.max(1) as f64),
        "mean_cf_4way_nll": cf_nll_sum / (n.max(1) as f64),
        "rwkv7_gpu_secs": gpu_secs,
        "rwkv7_ms_per_task": (gpu_secs * 1000.0) / (n.max(1) as f64),
        "per_example": per_example,
    });
    Ok((summary, orig_hits, cf_hits, hiddens, gpu_secs))
}

/// Evaluate ONE Z13B (`XBridge` Beyond-Category Entity-Identity + Row-2 Reusable Working-Memory Write)
/// condition on 100% frozen `RWKV-7-1.5B`.
///
/// Injects ONE question-agnostic `256 B` packet ONCE into `absorbed_state`, then clones that EXACT
/// SAME absorbed GPU recurrent state (`copy_gpu_batch_slot`) to answer **4 completely independent
/// downstream queries** (`Q1` faulty file, `Q2` violated invariant class, `Q3` within-class faulty
/// Rust symbol, `Q4` repair operator) through `RWKV-7`'s 24 layers + native `lm_head` (ZERO packet
/// resend, ZERO cross-query leakage, ZERO external classifier bypass!).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z13b_condition(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    crates: &[Z13SweCrate],
    cf_sources: &[usize],
    vocab: &Z13VocabTables,
    soft_embeds: &[Option<&[f32]>],
    text_handoff: Option<&[String]>,
) -> Result<(Value, Z13BHitVectors, f64)> {
    let t0 = Instant::now();
    let n = crates.len();
    let mut absorbed = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc absorbed z13b: {e}"))?;
    let mut qslot = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc qslot z13b: {e}"))?;

    let mut hv = Z13BHitVectors::with_capacity(n);
    let mut per_example = Vec::with_capacity(n);

    // 4 strictly independent downstream query suffixes branched from the EXACT same absorbed state!
    // Deliberately contain ZERO stray digits ("1".."4") so frozen RWKV-7 has no recency digit bias.
    let q1_toks = tokenizer.encode(
        "\nDownstream Query A: State the buggy crate number from the Scout briefing.\n\nAssistant: <think></think>\nCrate number:",
    );
    let q2_toks = tokenizer.encode(
        "\nDownstream Query B: State the bug class from the Scout briefing.\n\nAssistant: <think></think>\nClass:",
    );
    let q3_toks = tokenizer.encode(
        "\nDownstream Query C: State the faulty Rust symbol from the Scout briefing.\n\nAssistant: <think></think>\nSymbol:",
    );
    let q4_toks = tokenizer.encode(
        "\nDownstream Query D: State the repair operator from the Scout briefing.\n\nAssistant: <think></think>\nOperator:",
    );

    for i in 0..n {
        let cr = &crates[i];
        let cf_cr = &crates[cf_sources[i]];

        // ONE single working-memory write per crate!
        model
            .reset_gpu_batch_state(&mut absorbed)
            .map_err(|e| anyhow::anyhow!("reset absorbed z13b: {e}"))?;
        let p_str = if let Some(txts) = text_handoff {
            format!("{} {}", cr.receiver_z13b_prefix, txts[i])
        } else {
            cr.receiver_z13b_prefix.clone()
        };
        let p_toks = tokenizer.encode(&p_str);
        if !p_toks.is_empty() {
            model
                .ingest_tokens_gpu_slot(&mut absorbed, 0, &p_toks)
                .map_err(|e| anyhow::anyhow!("z13b ingest prefix: {e}"))?;
        }
        if let Some(emb) = soft_embeds[i] {
            model
                .ingest_soft_embeddings_gpu_slot(&mut absorbed, 0, emb, HOP2_SLOTS)
                .map_err(|e| anyhow::anyhow!("z13b ingest soft: {e}"))?;
        }

        // Independent Query Q1 (Faulty File: P/Q/R/S)
        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qslot, 0)
            .map_err(|e| anyhow::anyhow!("copy absorbed->q1: {e}"))?;
        let l_file = model
            .prefill_gpu_state_slot(&mut qslot, 0, &q1_toks)
            .map_err(|e| anyhow::anyhow!("z13b q1 logits: {e}"))?;
        let (p_file, _) = score_candidates_from_logits(&l_file, &vocab.file_ids);

        // Independent Query Q2 (Violated Invariant / Bug Class: bounds/order/state/parse)
        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qslot, 0)
            .map_err(|e| anyhow::anyhow!("copy absorbed->q2: {e}"))?;
        let l_cls = model
            .prefill_gpu_state_slot(&mut qslot, 0, &q2_toks)
            .map_err(|e| anyhow::anyhow!("z13b q2 logits: {e}"))?;
        let (p_cls, _) = score_candidates_from_logits(&l_cls, &vocab.cls_ids);

        // Independent Query Q3 (Fine-Grained Within-Class Entity Symbol: 8-way)
        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qslot, 0)
            .map_err(|e| anyhow::anyhow!("copy absorbed->q3: {e}"))?;
        let l_sym = model
            .prefill_gpu_state_slot(&mut qslot, 0, &q3_toks)
            .map_err(|e| anyhow::anyhow!("z13b q3 logits: {e}"))?;
        let (p_sym, _) = score_candidates_from_logits(&l_sym, &vocab.sym_ids);

        // Independent Query Q4 (Repair Operator: guard/index/math/struct)
        model
            .copy_gpu_batch_slot(&absorbed, 0, &mut qslot, 0)
            .map_err(|e| anyhow::anyhow!("copy absorbed->q4: {e}"))?;
        let l_op = model
            .prefill_gpu_state_slot(&mut qslot, 0, &q4_toks)
            .map_err(|e| anyhow::anyhow!("z13b q4 logits: {e}"))?;
        let (p_op, _) = score_candidates_from_logits(&l_op, &vocab.op_ids);

        let f_ok = p_file == cr.buggy_slot;
        let c_ok = p_cls == cr.bug_class;
        let s_ok = p_sym == cr.entity_sym;
        let o_ok = p_op == cr.fix_op;
        let coarse_ok = f_ok && c_ok;
        let fine_ok = s_ok && o_ok;
        let joint3_ok = f_ok && c_ok && o_ok;
        let joint4_ok = f_ok && c_ok && s_ok && o_ok;

        let cf_sym_ok = p_sym == cf_cr.entity_sym;
        let cf_joint4_ok = p_file == cf_cr.buggy_slot
            && p_cls == cf_cr.bug_class
            && p_sym == cf_cr.entity_sym
            && p_op == cf_cr.fix_op;

        hv.file.push(f_ok);
        hv.bug_class.push(c_ok);
        hv.entity_sym.push(s_ok);
        hv.fix_op.push(o_ok);
        hv.coarse_2of2.push(coarse_ok);
        hv.fine_2of2.push(fine_ok);
        hv.joint_3of3.push(joint3_ok);
        hv.joint_4of4.push(joint4_ok);
        hv.cf_entity_sym.push(cf_sym_ok);
        hv.cf_joint_4of4.push(cf_joint4_ok);

        per_example.push(json!({
            "task_id": cr.task_id,
            "orig": [Z13_FILE_LABELS[cr.buggy_slot], Z13_BUG_CLASSES[cr.bug_class], Z13_ENTITY_SYMS[cr.entity_sym], Z13_FIX_OPS[cr.fix_op]],
            "cf": [Z13_FILE_LABELS[cf_cr.buggy_slot], Z13_BUG_CLASSES[cf_cr.bug_class], Z13_ENTITY_SYMS[cf_cr.entity_sym], Z13_FIX_OPS[cf_cr.fix_op]],
            "pred": [Z13_FILE_LABELS[p_file], Z13_BUG_CLASSES[p_cls], Z13_ENTITY_SYMS[p_sym], Z13_FIX_OPS[p_op]],
            "entity_sym_correct": s_ok,
            "coarse_2of2_correct": coarse_ok,
            "fine_2of2_correct": fine_ok,
            "joint_4of4_correct": joint4_ok,
            "cf_entity_sym_correct": cf_sym_ok,
            "cf_joint_4of4_correct": cf_joint4_ok,
        }));
    }

    let gpu_secs = t0.elapsed().as_secs_f64();
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    let rate = |v: &[bool]| (cnt(v) as f64) / (v.len().max(1) as f64);

    let summary = json!({
        "n": n,
        "file_4way": { "passed": cnt(&hv.file), "accuracy": rate(&hv.file) },
        "bug_class_4way": { "passed": cnt(&hv.bug_class), "accuracy": rate(&hv.bug_class) },
        "entity_sym_8way": { "passed": cnt(&hv.entity_sym), "accuracy": rate(&hv.entity_sym) },
        "fix_op_4way": { "passed": cnt(&hv.fix_op), "accuracy": rate(&hv.fix_op) },
        "coarse_tuple_2of2_16state": { "passed": cnt(&hv.coarse_2of2), "accuracy": rate(&hv.coarse_2of2) },
        "fine_detail_2of2_32state": { "passed": cnt(&hv.fine_2of2), "accuracy": rate(&hv.fine_2of2) },
        "joint_3of3_file_cls_op_64state": { "passed": cnt(&hv.joint_3of3), "accuracy": rate(&hv.joint_3of3) },
        "joint_4of4_512state_9bit": { "passed": cnt(&hv.joint_4of4), "accuracy": rate(&hv.joint_4of4) },
        "cf_entity_sym_correct": { "passed": cnt(&hv.cf_entity_sym), "accuracy": rate(&hv.cf_entity_sym) },
        "cf_joint_4of4_correct": { "passed": cnt(&hv.cf_joint_4of4), "accuracy": rate(&hv.cf_joint_4of4) },
        "rwkv7_gpu_secs": gpu_secs,
        "rwkv7_ms_per_task": (gpu_secs * 1000.0) / (n.max(1) as f64),
        "per_example": per_example,
    });
    Ok((summary, hv, gpu_secs))
}

#[cfg(feature = "cuda")]
struct Z13BHitVectors {
    file: Vec<bool>,
    bug_class: Vec<bool>,
    entity_sym: Vec<bool>,
    fix_op: Vec<bool>,
    coarse_2of2: Vec<bool>,
    fine_2of2: Vec<bool>,
    joint_3of3: Vec<bool>,
    joint_4of4: Vec<bool>,
    cf_entity_sym: Vec<bool>,
    cf_joint_4of4: Vec<bool>,
}

#[cfg(feature = "cuda")]
impl Z13BHitVectors {
    fn with_capacity(n: usize) -> Self {
        Self {
            file: Vec::with_capacity(n),
            bug_class: Vec::with_capacity(n),
            entity_sym: Vec::with_capacity(n),
            fix_op: Vec::with_capacity(n),
            coarse_2of2: Vec::with_capacity(n),
            fine_2of2: Vec::with_capacity(n),
            joint_3of3: Vec::with_capacity(n),
            joint_4of4: Vec::with_capacity(n),
            cf_entity_sym: Vec::with_capacity(n),
            cf_joint_4of4: Vec::with_capacity(n),
        }
    }
}

#[cfg(feature = "cuda")]
fn completion_closed_code_block(text: &str) -> bool {
    if text.contains("<|im_end|>") || text.contains("\n\nUser:") {
        return true;
    }
    if let Some(first) = text.find("```") {
        let after = &text[first + 3..];
        if let Some(nl) = after.find('\n') {
            if after[nl + 1..].contains("```") {
                return true;
            }
        }
    }
    false
}

/// Fast packed GPU greedy (`B = N`) patch generator on frozen `RWKV-7-1.5B` for Z13C.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn rwkv7_generate_greedy_packed(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    prefixes: &[String],
    suffixes: &[String],
    soft_embeds: &[Option<&[f32]>],
    text_hints: Option<&[String]>,
    max_new_tokens: usize,
) -> Result<(Vec<String>, f64)> {
    let t0 = Instant::now();
    let n = prefixes.len();
    if n == 0 {
        return Ok((Vec::new(), 0.0));
    }
    let mut state = model
        .alloc_gpu_batch_state(n)
        .map_err(|e| anyhow::anyhow!("alloc batch(B={n}): {e}"))?;
    let mut slot1 = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc slot1: {e}"))?;

    let mut generated: Vec<Vec<u32>> = (0..n).map(|_| Vec::with_capacity(max_new_tokens)).collect();
    let mut finished = vec![false; n];
    let mut cur_toks = vec![0u32; n];

    for i in 0..n {
        model
            .reset_gpu_batch_state(&mut slot1)
            .map_err(|e| anyhow::anyhow!("reset slot1: {e}"))?;
        let p_str = if let Some(hs) = text_hints {
            format!("{} {}", prefixes[i], hs[i])
        } else {
            prefixes[i].clone()
        };
        let p_toks = tokenizer.encode(&p_str);
        if !p_toks.is_empty() {
            model
                .ingest_tokens_gpu_slot(&mut slot1, 0, &p_toks)
                .map_err(|e| anyhow::anyhow!("z13c ingest prefix: {e}"))?;
        }
        if let Some(emb) = soft_embeds[i] {
            model
                .ingest_soft_embeddings_gpu_slot(&mut slot1, 0, emb, HOP2_SLOTS)
                .map_err(|e| anyhow::anyhow!("z13c ingest soft: {e}"))?;
        }
        let s_toks = tokenizer.encode(&suffixes[i]);
        let first_logits = model
            .prefill_gpu_state_slot(&mut slot1, 0, &s_toks)
            .map_err(|e| anyhow::anyhow!("z13c prefill suffix: {e}"))?;
        model
            .copy_gpu_batch_slot(&slot1, 0, &mut state, i)
            .map_err(|e| anyhow::anyhow!("copy_gpu_batch_slot: {e}"))?;
        let tok = first_logits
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
            .step_gpu_batch_argmax(&mut state, &cur_toks)
            .map_err(|e| anyhow::anyhow!("z13c argmax step {step}: {e}"))?;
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
        if step >= 48 && step % 24 == 0 {
            for i in 0..n {
                if !finished[i] {
                    let bytes = tokenizer.decode_bytes(&generated[i]).unwrap_or_default();
                    let txt = String::from_utf8_lossy(&bytes);
                    if completion_closed_code_block(&txt) {
                        finished[i] = true;
                    }
                }
            }
        }
    }

    let outs: Vec<String> = generated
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
    Ok((outs, t0.elapsed().as_secs_f64()))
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
    stop_tok_ids: &[u32],
    batch_size: usize,
) -> Result<(Vec<String>, Vec<usize>, f64)> {
    let t0 = Instant::now();
    let mut texts = Vec::with_capacity(prompts.len());
    let mut tok_counts = Vec::with_capacity(prompts.len());
    for chunk in prompts.chunks(batch_size.max(1)) {
        let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
        let outs = qwen
            .generate_greedy_batch(&refs, max_new_tokens, stop_tok_ids, &["<|im_end|>", "\n\n"])
            .map_err(|e| anyhow::anyhow!("qwen generate_greedy_batch: {e}"))?;
        for (txt, ids, _) in outs {
            let clean = txt
                .replace('\n', " ")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            texts.push(truncate_ascii_bytes(&clean, 256));
            tok_counts.push(ids.len());
        }
    }
    Ok((texts, tok_counts, t0.elapsed().as_secs_f64()))
}

#[cfg(feature = "cuda")]
fn run_latent_pact_exec_z13_live_gpu(cfg: &LatentPactExecZ13Config) -> Result<Value> {
    let t_total = Instant::now();
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));
    let exec_timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));

    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU Wave Z13"))?;
    let qwen3_dir = cfg
        .qwen3_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU Wave Z13"))?;

    // Compute exact checkpoint manifest SHA-256s (zero host paths stored!)
    let qwen3_ckpt_digest = checkpoint_manifest_sha256(qwen3_dir)?;
    let rwkv7_ckpt_digest = checkpoint_manifest_sha256(rwkv7_dir)?;

    // 1. Build strictly disjoint Forge (80 train + 16 dev_val) + Fresh Unseen Eval (64) + H3-B (16 for Z13C Tier C2)
    let (forge_train, forge_val) = build_z13_disjoint_forge_suite(cfg.seed);
    let mut fresh_eval = build_z13_fresh_unseen_64_suite(cfg.seed);
    let h3b_all = build_h3b_all_32_tasks();
    let eval_ret = build_eval_retention_probes();
    let overlap_proof =
        verify_z13_zero_overlap(&forge_train, &forge_val, &fresh_eval, &h3b_all, &eval_ret)?;

    if cfg.smoke_limit > 0 {
        let lim = cfg.smoke_limit.clamp(8, fresh_eval.len());
        fresh_eval.truncate(lim);
    }
    let n_eval = fresh_eval.len();
    let n_c1 = 32usize.min(n_eval);
    let n_c2 = if cfg.smoke_limit > 0 {
        4usize.min(h3b_all.len())
    } else {
        16usize.min(h3b_all.len())
    };
    let h3b_c2: Vec<H1CTask> = h3b_all.iter().take(n_c2).cloned().collect();

    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine::new(Cuda): {e}"))?;
    if cfg.require_cuda && !engine.is_cuda() {
        bail!("--require-cuda set but SwarmGpuEngine is not CUDA");
    }
    let mut cum_gpu_secs = 0.0_f64;

    // =========================================================================
    // PHASE 1: Frozen `ResidentQwen3Encoder` (`Qwen3-8B`, 36 layers + `lm_head`)
    //          (1) Prefill-only (`0` decode tokens) hidden extraction for Z13A + Z13B + Z13C
    //          (2) `qwen3_compact_symbol` (`0` extra decode steps via `prefill_kv_cache_batch_logits`)
    //          (3) `live_qwen3_text_handoff` (real KV-cached multi-token decode for Z13B & Z13C)
    //          Then DROP Qwen3 cleanly before loading frozen RWKV-7!
    // =========================================================================
    let t_qwen_phase = Instant::now();
    let (
        qwen_tr_h,
        qwen_val_h,
        qwen_eval_h,
        qwen_h3b_c2_h,
        qwen_eval_prefill_secs,
        qwen_compact_eval_preds,
        qwen_compact_eval_secs,
        qwen_compact_h3b_preds,
        qwen_z13b_live_texts,
        qwen_z13b_live_toks,
        qwen_z13b_live_secs,
        qwen_c1_live_texts,
        qwen_c1_live_toks,
        qwen_c1_live_secs,
        qwen_c2_live_texts,
        qwen_c2_live_toks,
        qwen_c2_live_secs,
        qwen_layers_loaded,
        qwen_hidden_dim,
    ) = {
        let mut qwen =
            ResidentQwen3Encoder::load_safetensors_dir(&engine, qwen3_dir, cfg.max_qwen3_layers)
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
        qwen.load_lm_head(qwen3_dir)
            .map_err(|e| anyhow::anyhow!("load Qwen3 lm_head: {e}"))?;
        let layers = qwen.num_layers();

        let q_file_tok_ids: [u32; 4] = std::array::from_fn(|i| {
            // Digits "1".."4" are exact single tokens (16..19) in Qwen3 right after "Slot: "!
            let ids = qwen.tokenizer().encode(Z13_FILE_LABELS[i]);
            *ids.first().expect("single Qwen3 slot digit token")
        });
        let mut q_stop_ids = Vec::new();
        for st in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(&id) = qwen.tokenizer().encode_with_special(st).first() {
                q_stop_ids.push(id);
            }
        }

        let sys_diag = "You are an expert Rust systems engineer and static bug localizer.";
        // Unified question-agnostic prefill-only prompts ending at "Slot: " so BOTH `latent_256b`
        // (4096-d hidden state, 0 decode tokens) AND `qwen3_compact_symbol` (lm_head argmax over
        // single digit tokens ['1','2','3','4'], 0 extra decode steps) operate on the EXACT SAME prefill!
        let tr_prompts: Vec<String> = forge_train
            .iter()
            .map(|c| format_qwen3_chat(sys_diag, &c.sender_prompt_z13b, "Slot: "))
            .collect();
        let val_prompts: Vec<String> = forge_val
            .iter()
            .map(|c| format_qwen3_chat(sys_diag, &c.sender_prompt_z13b, "Slot: "))
            .collect();
        let eval_prompts_z13b: Vec<String> = fresh_eval
            .iter()
            .map(|c| format_qwen3_chat(sys_diag, &c.sender_prompt_z13b, "Slot: "))
            .collect();
        let h3b_c2_prompts: Vec<String> = h3b_c2
            .iter()
            .map(|t| {
                format_qwen3_chat(
                    sys_diag,
                    &build_h1c_swe_prompt(
                        &t.support_mod,
                        &t.support_source,
                        &t.target_mod,
                        &t.buggy_target_source,
                        &t.bug_report,
                    ),
                    "Slot: ",
                )
            })
            .collect();

        let q_tr = qwen
            .encode_texts_batch(&tr_prompts, 1024, 4)
            .map_err(|e| anyhow::anyhow!("Qwen3 prefill forge_train: {e}"))?;
        let q_val = qwen
            .encode_texts_batch(&val_prompts, 1024, 4)
            .map_err(|e| anyhow::anyhow!("Qwen3 prefill forge_val: {e}"))?;
        let t_ep = Instant::now();
        let q_eval = qwen
            .encode_texts_batch(&eval_prompts_z13b, 1024, 4)
            .map_err(|e| anyhow::anyhow!("Qwen3 prefill fresh_eval: {e}"))?;
        let ep_secs = t_ep.elapsed().as_secs_f64();
        let q_h3b = qwen
            .encode_texts_batch(&h3b_c2_prompts, 1792, 4)
            .map_err(|e| anyhow::anyhow!("Qwen3 prefill h3b_c2: {e}"))?;
        let d = q_eval[0].len();

        // `qwen3_compact_symbol`: 0 extra decode steps from the EXACT SAME prefill prompt!
        let (compact_eval_preds, compact_eval_secs) =
            qwen3_compact_symbol_prefill_batch(&mut qwen, &eval_prompts_z13b, &q_file_tok_ids, 4)?;
        let (compact_h3b_preds, _) =
            qwen3_compact_symbol_prefill_batch(&mut qwen, &h3b_c2_prompts, &q_file_tok_ids, 4)?;

        // Real live KV-cached multi-token `Qwen3-8B` text handoff for Z13B & Z13C
        let z13b_live_prompts: Vec<String> = fresh_eval
            .iter()
            .map(|c| {
                format_qwen3_chat(
                    sys_diag,
                    &c.sender_prompt_z13b,
                    "Slot: ",
                )
            })
            .collect();
        let (z13b_live_txts, z13b_live_toks, z13b_live_secs) = qwen3_live_text_decode_batch(
            &mut qwen,
            &z13b_live_prompts,
            cfg.qwen_text_max_tok,
            &q_stop_ids,
            4,
        )?;
        let c1_live_prompts: Vec<String> = fresh_eval[..n_c1]
            .iter()
            .map(|c| format_qwen3_chat(sys_diag, &c.sender_prompt_z13c_text, "Fix:"))
            .collect();
        let (c1_live_txts, c1_live_toks, c1_live_secs) = qwen3_live_text_decode_batch(
            &mut qwen,
            &c1_live_prompts,
            cfg.qwen_text_max_tok,
            &q_stop_ids,
            4,
        )?;
        let c2_live_prompts: Vec<String> = h3b_c2
            .iter()
            .map(|t| {
                format_qwen3_chat(
                    sys_diag,
                    &format!(
                        "Write ONE concise sentence (<= 25 words) naming the exact fix for `{}.rs`.\nBug report: {}\n```rust\n{}\n```",
                        t.target_mod,
                        t.bug_report,
                        truncate_ascii_bytes(&t.buggy_target_source, 1600),
                    ),
                    "Fix:",
                )
            })
            .collect();
        let (c2_live_txts, c2_live_toks, c2_live_secs) = qwen3_live_text_decode_batch(
            &mut qwen,
            &c2_live_prompts,
            cfg.qwen_text_max_tok,
            &q_stop_ids,
            4,
        )?;

        (
            q_tr,
            q_val,
            q_eval,
            q_h3b,
            ep_secs,
            compact_eval_preds,
            compact_eval_secs,
            compact_h3b_preds,
            z13b_live_txts,
            z13b_live_toks,
            z13b_live_secs,
            c1_live_txts,
            c1_live_toks,
            c1_live_secs,
            c2_live_txts,
            c2_live_toks,
            c2_live_secs,
            layers,
            d,
        )
    };
    let qwen_total_gpu_secs = t_qwen_phase.elapsed().as_secs_f64();
    cum_gpu_secs += qwen_total_gpu_secs;
    eprintln!(
        "[wave-z13] Phase 1 frozen Qwen3-8B ({}L, {}-d) done in {:.1}s (eval_prefill={:.1}s compact={:.1}s live_z13b={:.1}s live_c1={:.1}s live_c2={:.1}s)",
        qwen_layers_loaded,
        qwen_hidden_dim,
        qwen_total_gpu_secs,
        qwen_eval_prefill_secs,
        qwen_compact_eval_secs,
        qwen_z13b_live_secs,
        qwen_c1_live_secs,
        qwen_c2_live_secs,
    );

    // =========================================================================
    // PHASE 2: 100% Frozen `ResidentRwkv7G1jModel` (`RWKV7-G1j-1.5B-20260831`, 24 layers)
    //          ZERO weight updates (`optimizer_updates = 0`, `receiver_frozen = true`)!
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
    let vocab = Z13VocabTables::build(&rwkv, &tokenizer, target_embed_norm)?;

    let filler_8_neutral = build_exact_token_seq(
        &tokenizer,
        " ; verify crate layout and safe Rust invariants.",
        Z13_FILLER_NEUTRAL_TOKENS,
    );
    let filler_32_distractor = build_exact_token_seq(
        &tokenizer,
        " Note: audit all four crate modules for memory safety, ownership lifetimes, integer wrapping, slice indexing, trait bounds, compiler warnings, borrow checking, and deterministic build flags before emitting final output.",
        Z13_FILLER_DISTRACTOR_TOKENS,
    );
    if filler_8_neutral.len() != Z13_FILLER_NEUTRAL_TOKENS
        || filler_32_distractor.len() != Z13_FILLER_DISTRACTOR_TOKENS
    {
        bail!("filler token lengths mismatch");
    }

    // Verify 12/12 Retention Anchor + exact 0.0 birth drift on 100% frozen RWKV-7!
    let t_ret0 = Instant::now();
    let (base_ret_passed, _) = eval_retention_12(&mut rwkv, &tokenizer, &eval_ret)?;
    let birth_probe_toks = tokenizer.encode(&retention_chat_prompt(&eval_ret[0].prompt));
    let mut birth_slot = rwkv
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc birth_slot: {e}"))?;
    let logits_before = rwkv
        .prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks)
        .map_err(|e| anyhow::anyhow!("birth prefill 1: {e}"))?;
    rwkv.reset_gpu_batch_state(&mut birth_slot)
        .map_err(|e| anyhow::anyhow!("reset birth_slot: {e}"))?;
    let logits_after = rwkv
        .prefill_gpu_state_slot(&mut birth_slot, 0, &birth_probe_toks)
        .map_err(|e| anyhow::anyhow!("birth prefill 2: {e}"))?;
    let birth_drift_max_abs = max_abs_diff(&logits_before, &logits_after) as f64;
    cum_gpu_secs += t_ret0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-z13] Frozen RWKV-7-1.5B Retention Anchor: {base_ret_passed}/12 (birth_drift={birth_drift_max_abs:.1e})"
    );

    // Build Forge 4-slot target embeddings in RWKV-7 native token-embedding space
    let build_targets = |cs: &[Z13SweCrate]| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
        cs.iter()
            .map(|c| {
                [
                    vocab.file_embs[c.buggy_slot].clone(),
                    vocab.cls_embs[c.bug_class].clone(),
                    vocab.sym_embs[c.entity_sym].clone(),
                    vocab.op_embs[c.fix_op].clone(),
                ]
            })
            .collect()
    };
    let forge_tr_y = build_targets(&forge_train);
    let forge_val_y = build_targets(&forge_val);
    let val_l0: Vec<usize> = forge_val.iter().map(|c| c.buggy_slot).collect();
    let val_l1: Vec<usize> = forge_val.iter().map(|c| c.bug_class).collect();
    let val_l2: Vec<usize> = forge_val.iter().map(|c| c.entity_sym).collect();
    let val_l3: Vec<usize> = forge_val.iter().map(|c| c.fix_op).collect();
    let tr_l0: Vec<usize> = forge_train.iter().map(|c| c.buggy_slot).collect();

    // Fit closed-form `f64` per-slot dual ridge bridge strictly on Disjoint Forge Train/DEV-VAL!
    let bridge = fit_per_slot_dual_ridge_on_dev_val(
        &qwen_tr_h,
        &forge_tr_y,
        &qwen_val_h,
        &forge_val_y,
        [
            &vocab.file_embs,
            &vocab.cls_embs,
            &vocab.sym_embs,
            &vocab.op_embs,
        ],
        [&val_l0, &val_l1, &val_l2, &val_l3],
        target_embed_norm,
    )?;

    // Fit tiny linear symbol decoder baseline (`feature_decoder_symbol`) on EXACT same Qwen3 features!
    let feat_sym_decoder =
        LinearSymbolDecoderF64::fit_on_dev_val(&qwen_tr_h, &tr_l0, &qwen_val_h, &val_l0, 4)?;
    let t_fdec = Instant::now();
    let feat_decoder_eval_preds: Vec<usize> = qwen_eval_h
        .iter()
        .map(|h| feat_sym_decoder.predict_class(h))
        .collect();
    let feat_decoder_infer_ms = t_fdec.elapsed().as_secs_f64() * 1000.0;

    // Fit exact `256 B` INT8 codec strictly on Disjoint Forge predictions + 20 static RWKV-7 semantic embeddings!
    let t_codec = Instant::now();
    let forge_tr_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qwen_tr_h.iter().map(|x| bridge.predict_slots(x)).collect();
    let forge_val_preds: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qwen_val_h.iter().map(|x| bridge.predict_slots(x)).collect();
    let codec = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "z13_qwen3_to_rwkv7_256b",
        CODEC_HOP2_RANK_256B,
        &forge_tr_preds[..24.min(forge_tr_preds.len())],
        &vocab.all_basis_rows,
        &[],
        target_embed_norm,
    )?;
    let codec_fit_ms = t_codec.elapsed().as_secs_f64() * 1000.0;

    let t_proj = Instant::now();
    let eval_pred_slots: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qwen_eval_h.iter().map(|x| bridge.predict_slots(x)).collect();
    let eval_orig_files: Vec<usize> = fresh_eval.iter().map(|c| c.buggy_slot).collect();
    let bank = build_z13_pact_packet_bank(
        &codec,
        &eval_pred_slots,
        &forge_val_preds,
        &forge_tr_preds,
        &bridge.bias_only_slots(),
        &eval_orig_files,
        target_embed_norm,
        cfg.seed ^ 0x2130_B001,
    )?;
    let bridge_encode_decode_ms = t_proj.elapsed().as_secs_f64() * 1000.0;

    // H3-B C2 256 B packets (strictly using same Forge-fitted bridge + codec)
    let h3b_c2_pred_slots: Vec<[Vec<f32>; HOP2_SLOTS]> =
        qwen_h3b_c2_h.iter().map(|x| bridge.predict_slots(x)).collect();
    let mut h3b_c2_latent_embeds = Vec::with_capacity(n_c2);
    for slots in &h3b_c2_pred_slots {
        let (wire, _) = codec.encode_slots_to_wire(slots)?;
        h3b_c2_latent_embeds.push(codec.decode_wire_to_flat(&wire)?);
    }

    // Sender probe diagnostics on Fresh Unseen 64 (diagnostic only — receiver NEVER uses probe!)
    let probe_file_acc = eval_pred_slots
        .iter()
        .zip(fresh_eval.iter())
        .filter(|(p, c)| nearest_idx(&p[0], &vocab.file_embs) == c.buggy_slot)
        .count();
    let probe_cls_acc = eval_pred_slots
        .iter()
        .zip(fresh_eval.iter())
        .filter(|(p, c)| nearest_idx(&p[1], &vocab.cls_embs) == c.bug_class)
        .count();
    let probe_sym_acc = eval_pred_slots
        .iter()
        .zip(fresh_eval.iter())
        .filter(|(p, c)| nearest_idx(&p[2], &vocab.sym_embs) == c.entity_sym)
        .count();
    let probe_op_acc = eval_pred_slots
        .iter()
        .zip(fresh_eval.iter())
        .filter(|(p, c)| nearest_idx(&p[3], &vocab.op_embs) == c.fix_op)
        .count();
    eprintln!(
        "[wave-z13] Forge bridge fitted: dev_val_acc=[{:.1}%, {:.1}%, {:.1}%, {:.1}%] | fresh_eval_probe=[{}/{}, {}/{}, {}/{}, {}/{}] wire={}B placebo_err={:.2e}",
        bridge.dev_val_slot_acc[0] * 100.0,
        bridge.dev_val_slot_acc[1] * 100.0,
        bridge.dev_val_slot_acc[2] * 100.0,
        bridge.dev_val_slot_acc[3] * 100.0,
        probe_file_acc, n_eval,
        probe_cls_acc, n_eval,
        probe_sym_acc, n_eval,
        probe_op_acc, n_eval,
        bank.bytes_per_packet,
        bank.placebo_norm_rel_err_max,
    );

    // =========================================================================
    // Z13A: ALL 12 CONDITIONS ON FRESH UNSEEN N = 64 (100% FROZEN RWKV-7!)
    // =========================================================================
    let none_refs: Vec<Option<&[f32]>> = vec![None; n_eval];
    let lat_refs: Vec<Option<&[f32]>> = bank.latent_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let mean_refs: Vec<Option<&[f32]>> = vec![Some(bank.mean_packet_embed.as_slice()); n_eval];
    let const_refs: Vec<Option<&[f32]>> = vec![Some(bank.learned_constant_embed.as_slice()); n_eval];
    let pla_refs: Vec<Option<&[f32]>> = bank.placebo_embeds.iter().map(|v| Some(v.as_slice())).collect();
    let cf_refs: Vec<Option<&[f32]>> = bank.cf_swap_embeds.iter().map(|v| Some(v.as_slice())).collect();

    let compact_sym_texts: Vec<String> = qwen_compact_eval_preds
        .iter()
        .map(|&k| Z13_FILE_LABELS[k].to_string())
        .collect();
    let feat_dec_texts: Vec<String> = feat_decoder_eval_preds
        .iter()
        .map(|&k| Z13_FILE_LABELS[k].to_string())
        .collect();
    let oracle_z13a_texts: Vec<String> = fresh_eval
        .iter()
        .map(|c| {
            format!(
                "{} {} {} {}",
                Z13_FILE_LABELS[c.buggy_slot],
                Z13_BUG_CLASSES[c.bug_class],
                Z13_ENTITY_SYMS[c.entity_sym],
                Z13_FIX_OPS[c.fix_op],
            )
        })
        .collect();

    let mut z13a_arms: serde_json::Map<String, Value> = serde_json::Map::new();
    let mut z13a_orig_hits: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    let mut z13a_cf_hits: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    let mut z13a_hiddens: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();

    let qwen_prefill_ms_per_task = (qwen_eval_prefill_secs * 1000.0) / (n_eval.max(1) as f64);
    let qwen_compact_ms_per_task = (qwen_compact_eval_secs * 1000.0) / (n_eval.max(1) as f64);
    let bridge_ms_per_task = bridge_encode_decode_ms / (n_eval.max(1) as f64);
    let fdec_ms_per_task = feat_decoder_infer_ms / (n_eval.max(1) as f64);

    let z13a_spec: Vec<(
        &'static str,
        &[Option<&[f32]>],
        bool,
        Option<&[u32]>,
        Option<&[String]>,
        usize,
        f64,
    )> = vec![
        ("none", &none_refs, false, None, None, 0, 0.0),
        ("latent_256b_post_f0", &lat_refs, false, None, None, 256, qwen_prefill_ms_per_task + bridge_ms_per_task),
        ("latent_256b_pre_f0", &lat_refs, true, None, None, 256, qwen_prefill_ms_per_task + bridge_ms_per_task),
        ("latent_256b_post_f8_neutral", &lat_refs, false, Some(&filler_8_neutral), None, 256, qwen_prefill_ms_per_task + bridge_ms_per_task),
        ("latent_256b_post_f32_distractor", &lat_refs, false, Some(&filler_32_distractor), None, 256, qwen_prefill_ms_per_task + bridge_ms_per_task),
        ("mean_packet", &mean_refs, false, None, None, 256, 0.0),
        ("learned_constant", &const_refs, false, None, None, 256, 0.0),
        ("placebo", &pla_refs, false, None, None, 256, 0.0),
        ("cf_swap", &cf_refs, false, None, None, 256, qwen_prefill_ms_per_task + bridge_ms_per_task),
        ("qwen3_compact_symbol", &none_refs, false, None, Some(&compact_sym_texts), 1, qwen_compact_ms_per_task),
        ("feature_decoder_symbol", &none_refs, false, None, Some(&feat_dec_texts), 1, qwen_prefill_ms_per_task + fdec_ms_per_task),
        ("oracle_text", &none_refs, false, None, Some(&oracle_z13a_texts), oracle_z13a_texts.iter().map(String::len).max().unwrap_or(0), 0.0),
    ];

    for (arm_name, emb_refs, pre_inj, filler_opt, txt_opt, wire_bytes, sender_ms) in z13a_spec {
        if cum_gpu_secs >= cfg.gpu_wall_cap_secs {
            bail!("GPU wall cap {:.1}s reached before Z13A/{arm_name}", cfg.gpu_wall_cap_secs);
        }
        let (mut summ, orig_h, cf_h, hids, gsecs) = eval_z13a_condition(
            &mut rwkv,
            &tokenizer,
            &fresh_eval,
            &bank.cf_swap_source_indices,
            &vocab.file_ids,
            emb_refs,
            pre_inj,
            filler_opt,
            txt_opt,
        )?;
        cum_gpu_secs += gsecs;
        let rx_ms = summ["rwkv7_ms_per_task"].as_f64().unwrap_or(0.0);
        if let Some(obj) = summ.as_object_mut() {
            obj.insert("wire_bytes".to_string(), json!(wire_bytes));
            obj.insert("sender_ms_per_task".to_string(), json!(sender_ms));
            obj.insert("e2e_ms_per_task".to_string(), json!(sender_ms + rx_ms));
            obj.insert("pre_prompt_injection".to_string(), json!(pre_inj));
            obj.insert("filler_tokens".to_string(), json!(filler_opt.map_or(0, |f| f.len())));
        }
        eprintln!(
            "[wave-z13] Z13A/{arm_name:31}: orig={:2}/{} ({:5.1}%) cf_tgt={:2}/{} ({:5.1}%) free={:2}/{} wire={}B e2e={:.1}ms cum_gpu={:.1}s",
            orig_h.iter().filter(|&&b| b).count(),
            n_eval,
            (orig_h.iter().filter(|&&b| b).count() as f64) * 100.0 / (n_eval as f64),
            cf_h.iter().filter(|&&b| b).count(),
            n_eval,
            (cf_h.iter().filter(|&&b| b).count() as f64) * 100.0 / (n_eval as f64),
            summ["free_gen_orig_correct_count"].as_u64().unwrap_or(0),
            n_eval,
            wire_bytes,
            sender_ms + rx_ms,
            cum_gpu_secs,
        );
        z13a_arms.insert(arm_name.to_string(), summ);
        z13a_orig_hits.insert(arm_name.to_string(), orig_h);
        z13a_cf_hits.insert(arm_name.to_string(), cf_h);
        z13a_hiddens.insert(arm_name.to_string(), hids);
    }

    // Z13A exact McNemar comparison matrix + state-shift diagnostics
    let mut z13a_mcnemar = Vec::new();
    for focus in [
        "latent_256b_post_f0",
        "latent_256b_post_f8_neutral",
        "latent_256b_post_f32_distractor",
    ] {
        for ctrl in [
            "none",
            "latent_256b_pre_f0",
            "mean_packet",
            "learned_constant",
            "placebo",
            "cf_swap",
            "qwen3_compact_symbol",
            "feature_decoder_symbol",
            "oracle_text",
        ] {
            z13a_mcnemar.push(paired_mcnemar_report(
                focus,
                &z13a_orig_hits[focus],
                ctrl,
                &z13a_orig_hits[ctrl],
            ));
        }
    }
    let cf_redirection_mcnemar = paired_mcnemar_report(
        "cf_swap_cf_target_correct",
        &z13a_cf_hits["cf_swap"],
        "cf_swap_orig_correct",
        &z13a_orig_hits["cf_swap"],
    );

    let state_shift_diag = |k1: &str, k2: &str| -> Value {
        let (Some(a), Some(b)) = (z13a_hiddens.get(k1), z13a_hiddens.get(k2)) else {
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

    // =========================================================================
    // Z13B: INFORMATION BEYOND FIXED CATEGORY TUPLE (`XBridge` Entity-Identity Test)
    // =========================================================================
    let tuple_only_lat_refs: Vec<Option<&[f32]>> = bank
        .tuple_only_latent_embeds
        .iter()
        .map(|v| Some(v.as_slice()))
        .collect();
    let tuple_only_texts: Vec<String> = eval_pred_slots
        .iter()
        .map(|p| {
            let f = Z13_FILE_LABELS[nearest_idx(&p[0], &vocab.file_embs)];
            let c = Z13_BUG_CLASSES[nearest_idx(&p[1], &vocab.cls_embs)];
            format!("{f} {c}")
        })
        .collect();
    let z13b_live_mean_bytes = (qwen_z13b_live_texts.iter().map(String::len).sum::<usize>() as f64)
        / (n_eval.max(1) as f64);
    let z13b_live_mean_toks = (qwen_z13b_live_toks.iter().sum::<usize>() as f64) / (n_eval.max(1) as f64);
    let z13b_live_sender_ms = (qwen_z13b_live_secs * 1000.0) / (n_eval.max(1) as f64);

    let z13b_spec: Vec<(
        &'static str,
        &[Option<&[f32]>],
        Option<&[String]>,
        f64,
        f64,
    )> = vec![
        ("none", &none_refs, None, 0.0, 0.0),
        ("mean_packet", &mean_refs, None, 256.0, 0.0),
        ("learned_constant", &const_refs, None, 256.0, 0.0),
        ("placebo", &pla_refs, None, 256.0, 0.0),
        ("cf_swap", &cf_refs, None, 256.0, qwen_prefill_ms_per_task + bridge_ms_per_task),
        ("predicted_tuple_only_latent", &tuple_only_lat_refs, None, 256.0, qwen_prefill_ms_per_task + bridge_ms_per_task),
        ("predicted_tuple_only_text", &none_refs, Some(&tuple_only_texts), 8.0, qwen_prefill_ms_per_task + bridge_ms_per_task),
        ("qwen3_compact_symbol", &none_refs, Some(&compact_sym_texts), 1.0, qwen_compact_ms_per_task),
        ("full_latent_256b", &lat_refs, None, 256.0, qwen_prefill_ms_per_task + bridge_ms_per_task),
        ("live_qwen3_text_handoff", &none_refs, Some(&qwen_z13b_live_texts), z13b_live_mean_bytes, z13b_live_sender_ms),
        ("oracle_text", &none_refs, Some(&oracle_z13a_texts), 20.0, 0.0),
    ];

    let mut z13b_arms: serde_json::Map<String, Value> = serde_json::Map::new();
    let mut z13b_hits: BTreeMap<String, Z13BHitVectors> = BTreeMap::new();
    for (arm_name, emb_refs, txt_opt, wire_bytes, sender_ms) in z13b_spec {
        if cum_gpu_secs >= cfg.gpu_wall_cap_secs {
            bail!("GPU wall cap {:.1}s reached before Z13B/{arm_name}", cfg.gpu_wall_cap_secs);
        }
        let (mut summ, hv, gsecs) = eval_z13b_condition(
            &mut rwkv,
            &tokenizer,
            &fresh_eval,
            &bank.cf_swap_source_indices,
            &vocab,
            emb_refs,
            txt_opt,
        )?;
        cum_gpu_secs += gsecs;
        let rx_ms = summ["rwkv7_ms_per_task"].as_f64().unwrap_or(0.0);
        if let Some(obj) = summ.as_object_mut() {
            obj.insert("mean_wire_bytes".to_string(), json!(wire_bytes));
            obj.insert("sender_ms_per_task".to_string(), json!(sender_ms));
            obj.insert("e2e_ms_per_task".to_string(), json!(sender_ms + rx_ms));
            if arm_name == "live_qwen3_text_handoff" {
                obj.insert("qwen3_mean_decode_tokens".to_string(), json!(z13b_live_mean_toks));
            }
        }
        eprintln!(
            "[wave-z13] Z13B/{arm_name:27}: file={:2} cls={:2} sym8={:2} op={:2} | coarse2={:2} fine2={:2} joint4={:2}/{} (cf_sym={:2}) e2e={:.1}ms",
            hv.file.iter().filter(|&&b| b).count(),
            hv.bug_class.iter().filter(|&&b| b).count(),
            hv.entity_sym.iter().filter(|&&b| b).count(),
            hv.fix_op.iter().filter(|&&b| b).count(),
            hv.coarse_2of2.iter().filter(|&&b| b).count(),
            hv.fine_2of2.iter().filter(|&&b| b).count(),
            hv.joint_4of4.iter().filter(|&&b| b).count(),
            n_eval,
            hv.cf_entity_sym.iter().filter(|&&b| b).count(),
            sender_ms + rx_ms,
        );
        z13b_arms.insert(arm_name.to_string(), summ);
        z13b_hits.insert(arm_name.to_string(), hv);
    }

    let mut z13b_entity_mcnemar = Vec::new();
    let mut z13b_fine2_mcnemar = Vec::new();
    let mut z13b_joint4_mcnemar = Vec::new();
    let full_hv = &z13b_hits["full_latent_256b"];
    for ctrl in [
        "none",
        "mean_packet",
        "learned_constant",
        "placebo",
        "cf_swap",
        "predicted_tuple_only_latent",
        "predicted_tuple_only_text",
        "qwen3_compact_symbol",
        "live_qwen3_text_handoff",
        "oracle_text",
    ] {
        let chv = &z13b_hits[ctrl];
        z13b_entity_mcnemar.push(paired_mcnemar_report(
            "full_latent_256b",
            &full_hv.entity_sym,
            ctrl,
            &chv.entity_sym,
        ));
        z13b_fine2_mcnemar.push(paired_mcnemar_report(
            "full_latent_256b",
            &full_hv.fine_2of2,
            ctrl,
            &chv.fine_2of2,
        ));
        z13b_joint4_mcnemar.push(paired_mcnemar_report(
            "full_latent_256b",
            &full_hv.joint_4of4,
            ctrl,
            &chv.joint_4of4,
        ));
    }

    // =========================================================================
    // Z13C: FROZEN RWKV-7-1.5B ORACLE-MESSAGE PATCH-GENERATION CAPABILITY REFERENCE
    //       Tier C1 (`N = 32` Fresh Unseen Surgical Rust SWE Crates) + Tier C2 (`N = 16` Hard H3-B Crates)
    // =========================================================================
    // Tier C1 prefixes/suffixes
    let c1_crates = &fresh_eval[..n_c1];
    let c1_prefixes: Vec<String> = c1_crates
        .iter()
        .map(|c| {
            format!(
                "User: {}\nScout repair briefing:",
                build_h1c_swe_prompt(
                    &c.support_mod,
                    &c.support_source,
                    &c.target_mod,
                    &c.buggy_target_source,
                    &c.bug_report,
                )
            )
        })
        .collect();
    let c1_suffixes: Vec<String> = vec!["\n\nAssistant: <think></think>\n".to_string(); n_c1];
    let c1_none_refs: Vec<Option<&[f32]>> = vec![None; n_c1];
    let c1_lat_refs: Vec<Option<&[f32]>> = bank.latent_embeds[..n_c1]
        .iter()
        .map(|v| Some(v.as_slice()))
        .collect();
    let c1_compact_txts: Vec<String> = qwen_compact_eval_preds[..n_c1]
        .iter()
        .map(|&k| format!("Slot {}", Z13_FILE_LABELS[k]))
        .collect();
    let c1_oracle_txts: Vec<String> = c1_crates
        .iter()
        .map(|c| c.oracle_detailed_instruction.clone())
        .collect();

    let mut c1_arms: serde_json::Map<String, Value> = serde_json::Map::new();
    let mut c1_hid_hits: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    let c1_spec: Vec<(&'static str, &[Option<&[f32]>], Option<&[String]>, f64, f64)> = vec![
        ("none", &c1_none_refs, None, 0.0, 0.0),
        ("latent_256b", &c1_lat_refs, None, 256.0, qwen_prefill_ms_per_task + bridge_ms_per_task),
        ("qwen3_compact_symbol", &c1_none_refs, Some(&c1_compact_txts), 6.0, qwen_compact_ms_per_task),
        (
            "live_qwen3_text_handoff",
            &c1_none_refs,
            Some(&qwen_c1_live_texts),
            (qwen_c1_live_texts.iter().map(String::len).sum::<usize>() as f64) / (n_c1.max(1) as f64),
            (qwen_c1_live_secs * 1000.0) / (n_c1.max(1) as f64),
        ),
        (
            "oracle_detailed_instruction",
            &c1_none_refs,
            Some(&c1_oracle_txts),
            (c1_oracle_txts.iter().map(String::len).sum::<usize>() as f64) / (n_c1.max(1) as f64),
            0.0,
        ),
    ];

    for (arm_name, emb_refs, txt_opt, wire_bytes, sender_ms) in c1_spec {
        if cum_gpu_secs >= cfg.gpu_wall_cap_secs {
            bail!("GPU wall cap {:.1}s reached before Z13C-C1/{arm_name}", cfg.gpu_wall_cap_secs);
        }
        let (raw_gens, gsecs) = rwkv7_generate_greedy_packed(
            &mut rwkv,
            &tokenizer,
            &c1_prefixes,
            &c1_suffixes,
            emb_refs,
            txt_opt,
            cfg.max_tok_patch,
        )?;
        cum_gpu_secs += gsecs;
        let verdicts: Vec<Z13PatchStageVerdict> = c1_crates
            .par_iter()
            .enumerate()
            .map(|(i, cr)| {
                grade_z13_crate_candidate(
                    cr,
                    &raw_gens[i],
                    &cfg.rustc_bin,
                    compile_timeout,
                    exec_timeout,
                    cfg.sandbox_mem_mb,
                )
            })
            .collect();
        let applied = verdicts.iter().filter(|v| v.patch_applied).count();
        let compiled = verdicts.iter().filter(|v| v.compiled).count();
        let pub_ok = verdicts.iter().filter(|v| v.public_tests_passed).count();
        let hid_ok = verdicts.iter().filter(|v| v.hidden_tests_passed).count();
        let rej = verdicts.iter().filter(|v| v.anti_forgery_rejected).count();
        let hid_vec: Vec<bool> = verdicts.iter().map(|v| v.hidden_tests_passed).collect();
        let rx_ms = (gsecs * 1000.0) / (n_c1.max(1) as f64);
        eprintln!(
            "[wave-z13] Z13C/C1/{arm_name:27}: applied={:2} compiled={:2} pub={:2} hid={:2}/{} rej={} e2e={:.1}ms",
            applied, compiled, pub_ok, hid_ok, n_c1, rej, sender_ms + rx_ms
        );
        let mut obj = json!({
            "n": n_c1,
            "patch_applied_count": applied,
            "patch_applied_rate": (applied as f64) / (n_c1.max(1) as f64),
            "compiled_count": compiled,
            "compiled_rate": (compiled as f64) / (n_c1.max(1) as f64),
            "public_tests_passed_count": pub_ok,
            "public_tests_passed_rate": (pub_ok as f64) / (n_c1.max(1) as f64),
            "hidden_tests_passed_count": hid_ok,
            "hidden_tests_passed_rate": (hid_ok as f64) / (n_c1.max(1) as f64),
            "anti_forgery_rejected": rej,
            "mean_wire_bytes": wire_bytes,
            "sender_ms_per_task": sender_ms,
            "rwkv7_gpu_secs": gsecs,
            "rwkv7_ms_per_task": rx_ms,
            "e2e_ms_per_task": sender_ms + rx_ms,
        });
        if arm_name == "live_qwen3_text_handoff" {
            obj["qwen3_mean_decode_tokens"] = json!(
                (qwen_c1_live_toks.iter().sum::<usize>() as f64) / (n_c1.max(1) as f64)
            );
        }
        c1_arms.insert(arm_name.to_string(), obj);
        c1_hid_hits.insert(arm_name.to_string(), hid_vec);
    }

    // Tier C2: Hard H3-B Crates (`N = 16`, `h1c_01..h1c_16`) — frozen 1.5B long-file synthesis ceiling!
    let c2_prefixes: Vec<String> = h3b_c2
        .iter()
        .map(|t| {
            format!(
                "User: {}\nScout repair briefing:",
                build_h1c_swe_prompt(
                    &t.support_mod,
                    &t.support_source,
                    &t.target_mod,
                    &t.buggy_target_source,
                    &t.bug_report,
                )
            )
        })
        .collect();
    let c2_suffixes: Vec<String> = vec!["\n\nAssistant: <think></think>\n".to_string(); n_c2];
    let c2_none_refs: Vec<Option<&[f32]>> = vec![None; n_c2];
    let c2_lat_refs: Vec<Option<&[f32]>> = h3b_c2_latent_embeds
        .iter()
        .map(|v| Some(v.as_slice()))
        .collect();
    let c2_compact_txts: Vec<String> = qwen_compact_h3b_preds
        .iter()
        .map(|&k| format!("Slot {}", Z13_FILE_LABELS[k]))
        .collect();
    let c2_oracle_txts: Vec<String> = h3b_c2
        .iter()
        .map(|t| {
            // Concise oracle detailed instruction naming exact file, symbols, and key diff lines
            let added_lines: Vec<&str> = t
                .golden_target_source
                .lines()
                .map(str::trim)
                .filter(|l| {
                    !l.is_empty()
                        && !l.starts_with("//")
                        && !t.buggy_target_source.lines().any(|bl| bl.trim() == *l)
                })
                .take(3)
                .collect();
            truncate_ascii_bytes(
                &format!(
                    "Fix `src/{}.rs` ({}): apply lines `{}`.",
                    t.target_mod,
                    t.category,
                    added_lines.join(" ; ")
                ),
                240,
            )
        })
        .collect();

    let mut c2_arms: serde_json::Map<String, Value> = serde_json::Map::new();
    let c2_spec: Vec<(&'static str, &[Option<&[f32]>], Option<&[String]>, f64)> = vec![
        ("none", &c2_none_refs, None, 0.0),
        ("latent_256b", &c2_lat_refs, None, 256.0),
        ("qwen3_compact_symbol", &c2_none_refs, Some(&c2_compact_txts), 6.0),
        (
            "live_qwen3_text_handoff",
            &c2_none_refs,
            Some(&qwen_c2_live_texts),
            (qwen_c2_live_texts.iter().map(String::len).sum::<usize>() as f64) / (n_c2.max(1) as f64),
        ),
        (
            "oracle_detailed_instruction",
            &c2_none_refs,
            Some(&c2_oracle_txts),
            (c2_oracle_txts.iter().map(String::len).sum::<usize>() as f64) / (n_c2.max(1) as f64),
        ),
    ];

    for (arm_name, emb_refs, txt_opt, wire_bytes) in c2_spec {
        if cum_gpu_secs >= cfg.gpu_wall_cap_secs {
            bail!("GPU wall cap {:.1}s reached before Z13C-C2/{arm_name}", cfg.gpu_wall_cap_secs);
        }
        let (raw_gens, gsecs) = rwkv7_generate_greedy_packed(
            &mut rwkv,
            &tokenizer,
            &c2_prefixes,
            &c2_suffixes,
            emb_refs,
            txt_opt,
            cfg.max_tok_h3b,
        )?;
        cum_gpu_secs += gsecs;
        let verdicts: Vec<Z13PatchStageVerdict> = h3b_c2
            .par_iter()
            .enumerate()
            .map(|(i, task)| {
                let code = extract_rust_code_block(&raw_gens[i]);
                if lint_h1c_swe_candidate(task, &code).is_err() {
                    return Z13PatchStageVerdict {
                        patch_applied: false,
                        compiled: false,
                        public_tests_passed: false,
                        hidden_tests_passed: false,
                        anti_forgery_rejected: !code.trim().is_empty(),
                    };
                }
                let pub_ok = compile_and_test_h1c_public(
                    task,
                    &code,
                    &cfg.rustc_bin,
                    compile_timeout,
                    exec_timeout,
                    cfg.sandbox_mem_mb,
                )
                .map(|(ok, _)| ok)
                .unwrap_or(false);
                let hid_ok = if pub_ok {
                    eval_h1c_candidate_rust(
                        task,
                        &code,
                        &cfg.rustc_bin,
                        compile_timeout,
                        exec_timeout,
                        cfg.sandbox_mem_mb,
                    )
                    .map(|v| v.passed)
                    .unwrap_or(false)
                } else {
                    false
                };
                Z13PatchStageVerdict {
                    patch_applied: true,
                    compiled: pub_ok,
                    public_tests_passed: pub_ok,
                    hidden_tests_passed: hid_ok,
                    anti_forgery_rejected: false,
                }
            })
            .collect();
        let applied = verdicts.iter().filter(|v| v.patch_applied).count();
        let compiled = verdicts.iter().filter(|v| v.compiled).count();
        let pub_ok = verdicts.iter().filter(|v| v.public_tests_passed).count();
        let hid_ok = verdicts.iter().filter(|v| v.hidden_tests_passed).count();
        let rej = verdicts.iter().filter(|v| v.anti_forgery_rejected).count();
        eprintln!(
            "[wave-z13] Z13C/C2-H3B/{arm_name:27}: applied={:2} compiled={:2} pub={:2} hid={:2}/{} rej={}",
            applied, compiled, pub_ok, hid_ok, n_c2, rej
        );
        let mut obj = json!({
            "n": n_c2,
            "patch_applied_count": applied,
            "patch_applied_rate": (applied as f64) / (n_c2.max(1) as f64),
            "compiled_count": compiled,
            "compiled_rate": (compiled as f64) / (n_c2.max(1) as f64),
            "public_tests_passed_count": pub_ok,
            "public_tests_passed_rate": (pub_ok as f64) / (n_c2.max(1) as f64),
            "hidden_tests_passed_count": hid_ok,
            "hidden_tests_passed_rate": (hid_ok as f64) / (n_c2.max(1) as f64),
            "anti_forgery_rejected": rej,
            "mean_wire_bytes": wire_bytes,
            "rwkv7_gpu_secs": gsecs,
        });
        if arm_name == "live_qwen3_text_handoff" {
            obj["qwen3_mean_decode_tokens"] = json!(
                (qwen_c2_live_toks.iter().sum::<usize>() as f64) / (n_c2.max(1) as f64)
            );
            obj["qwen3_decode_gpu_secs"] = json!(qwen_c2_live_secs);
        }
        c2_arms.insert(arm_name.to_string(), obj);
    }

    // Final Retention Verification (`Ret = 12/12`, `0` regressions)
    let t_ret_end = Instant::now();
    let (final_ret_passed, _) = eval_retention_12(&mut rwkv, &tokenizer, &eval_ret)?;
    cum_gpu_secs += t_ret_end.elapsed().as_secs_f64();
    if final_ret_passed < base_ret_passed {
        bail!("Final retention regressed: {final_ret_passed} < {base_ret_passed}");
    }

    let rss_mb = (read_process_rss_bytes().unwrap_or(0) as f64) / (1024.0 * 1024.0);
    let hwm_mb = (read_process_hwm_bytes().unwrap_or(0) as f64) / (1024.0 * 1024.0);

    let c1_mcnemar = vec![
        paired_mcnemar_report("oracle_detailed_instruction", &c1_hid_hits["oracle_detailed_instruction"], "none", &c1_hid_hits["none"]),
        paired_mcnemar_report("oracle_detailed_instruction", &c1_hid_hits["oracle_detailed_instruction"], "latent_256b", &c1_hid_hits["latent_256b"]),
        paired_mcnemar_report("latent_256b", &c1_hid_hits["latent_256b"], "none", &c1_hid_hits["none"]),
        paired_mcnemar_report("live_qwen3_text_handoff", &c1_hid_hits["live_qwen3_text_handoff"], "none", &c1_hid_hits["none"]),
    ];

    let models_json = json!({
        "qwen3_tag": sanitize_model_tag(cfg.qwen3_dir.as_deref(), "Qwen3-8B"),
        "qwen3_layers": qwen_layers_loaded,
        "qwen3_hidden_dim": qwen_hidden_dim,
        "qwen3_checkpoint_digest": qwen3_ckpt_digest,
        "rwkv7_tag": sanitize_model_tag(cfg.rwkv7_dir.as_deref(), "RWKV7-G1j-1.5B-20260831"),
        "rwkv7_layers": rwkv.num_layers(),
        "rwkv7_hidden_dim": rwkv.config.hidden_size,
        "rwkv7_checkpoint_digest": rwkv7_ckpt_digest,
    });
    let math_path_json = json!({
        "sender_path": "Frozen Qwen3-8B (36L) prefill-only (0 decode tokens) -> post-norm last-token hidden h in R^4096 -> standardized z = (h - mu)/sigma appended with bias 1 -> per-slot closed-form f64 dual ridge W_s in R^(4097 x 2048) for s in {0..4} -> L2-rescaled to RWKV-7 mean_embedding_norm -> Forge-fitted orthogonal rank-60 INT8 codec (MultiHopInt8Codec<4>) -> exact 256 B wire packet (4 slots x [60 B int8 + 4 B f32 scale])",
        "receiver_path": "256 B wire packet decoded to 4 x 2048 f32 soft embeddings -> injected at Layer-0 of 100% frozen RWKV-7-1.5B via ingest_soft_embeddings_gpu_slot (post-prompt for post_* arms, pre-prompt for latent_256b_pre_f0) -> optional exact filler tokens -> full 24-layer GPU recurrence -> native lm_head readout",
        "scoring_protocols": {
            "z13a": "Reports BOTH 4-way native lm_head candidate scoring over single space-prefixed tokens [' 1', ' 2', ' 3', ' 4'] AND unconstrained free greedy generation (up to 4 tokens parsed from RWKV-7 argmax output)",
            "z13b": "Row-2 Reusable Working-Memory Write: ONE question-agnostic 256 B packet absorbed ONCE into frozen RWKV-7 GPU state, then cloned via copy_gpu_batch_slot to answer 4 strictly independent downstream queries (Q1 File, Q2 Class, Q3 within-class Entity Symbol, Q4 Repair Operator) via native lm_head without resending or cross-query leakage",
            "z13c": "Unconstrained greedy Rust patch synthesis (max_tok=224/256) graded in 4 separate stages via real rustc --edition=2021 --test -O + anti-forgery AST lint",
        },
        "forge_calibration_provenance": {
            "forge_train_n": forge_train.len(),
            "forge_dev_val_n": forge_val.len(),
            "bridge_selected_lambdas_per_slot": bridge.selected_lambdas,
            "bridge_dev_val_slot_acc": bridge.dev_val_slot_acc,
            "bridge_dev_val_slot_cos": bridge.dev_val_slot_cos,
            "bridge_fit_wall_ms": bridge.fit_wall_ms,
            "codec_fit_wall_ms": codec_fit_ms,
            "feature_decoder_symbol_budget": {
                "forge_train_n": forge_train.len(),
                "forge_dev_val_n": forge_val.len(),
                "num_params": feat_sym_decoder.num_params(),
                "selected_lambda": feat_sym_decoder.selected_lambda,
                "dev_val_acc": feat_sym_decoder.dev_val_acc,
                "fit_wall_ms": feat_sym_decoder.fit_wall_ms,
                "infer_ms_total": feat_decoder_infer_ms,
                "optimizer_updates": 0,
            },
            "learned_constant_budget": bank.learned_constant_meta,
            "mean_packet_calibration_n": forge_val.len(),
        },
    });
    let codec_audit_json = json!({
        "wire_bytes": bank.bytes_per_packet,
        "compression_ratio_vs_bf16": bank.compression_ratio_vs_bf16,
        "ortho_max_err": bank.ortho_max_err,
        "mean_quant_rel_l2_err": bank.mean_quant_rel_l2_err,
        "max_quant_rel_l2_err": bank.max_quant_rel_l2_err,
        "placebo_norm_rel_err_max": bank.placebo_norm_rel_err_max,
        "cf_swap_derangement_verified": bank.cf_swap_derangement_verified,
        "cf_swap_distinct_target_rate": bank.cf_swap_distinct_target_rate,
        "wire_packets_sha256": bank.wire_packets_sha256,
        "qwen3_sender_probe_fresh_eval_diagnostic": {
            "file_4way": (probe_file_acc as f64) / (n_eval.max(1) as f64),
            "bug_class_4way": (probe_cls_acc as f64) / (n_eval.max(1) as f64),
            "entity_sym_8way": (probe_sym_acc as f64) / (n_eval.max(1) as f64),
            "fix_op_4way": (probe_op_acc as f64) / (n_eval.max(1) as f64),
        },
    });
    let z13a_json = json!({
        "n": n_eval,
        "unseen_file_labels": Z13_FILE_LABELS,
        "filler_neutral_tokens": Z13_FILLER_NEUTRAL_TOKENS,
        "filler_distractor_tokens": Z13_FILLER_DISTRACTOR_TOKENS,
        "arms": Value::Object(z13a_arms),
        "mcnemar_comparisons": z13a_mcnemar,
        "cf_swap_redirection_mcnemar": cf_redirection_mcnemar,
        "state_shifts": {
            "post_f0_vs_none": state_shift_diag("latent_256b_post_f0", "none"),
            "post_f0_vs_pre_f0": state_shift_diag("latent_256b_post_f0", "latent_256b_pre_f0"),
            "post_f0_vs_mean_packet": state_shift_diag("latent_256b_post_f0", "mean_packet"),
            "post_f0_vs_placebo": state_shift_diag("latent_256b_post_f0", "placebo"),
            "post_f0_vs_cf_swap": state_shift_diag("latent_256b_post_f0", "cf_swap"),
            "post_f32_distractor_vs_placebo": state_shift_diag("latent_256b_post_f32_distractor", "placebo"),
        },
    });
    let z13b_json = json!({
        "n": n_eval,
        "question_agnostic_working_memory_write": true,
        "independent_cloned_state_queries": ["Q1_file", "Q2_bug_class", "Q3_entity_sym", "Q4_fix_op"],
        "state_space_cardinality": 512,
        "entropy_bits": 9.0,
        "coarse_tuple": "file (4) x bug_class (4) = 16 states",
        "fine_within_class_detail": "entity_sym (8, independent of bug_class) x fix_op (4) = 32 variants",
        "arms": Value::Object(z13b_arms),
        "mcnemar_entity_sym_8way": z13b_entity_mcnemar,
        "mcnemar_fine_2of2": z13b_fine2_mcnemar,
        "mcnemar_joint_4of4": z13b_joint4_mcnemar,
        "pareto_vs_live_qwen3_text": {
            "latent_256b_qwen3_decode_tokens": 0,
            "live_qwen3_text_mean_decode_tokens": z13b_live_mean_toks,
            "latent_256b_sender_ms_per_task": qwen_prefill_ms_per_task + bridge_ms_per_task,
            "live_qwen3_text_sender_ms_per_task": z13b_live_sender_ms,
            "sender_speedup_x": z13b_live_sender_ms / (qwen_prefill_ms_per_task + bridge_ms_per_task).max(1e-6),
            "latent_256b_wire_bytes": 256,
            "live_qwen3_text_mean_utf8_bytes": z13b_live_mean_bytes,
        },
    });
    let z13c_json = json!({
        "tier_c1_fresh_unseen_surgical_32": {
            "n": n_c1,
            "arms": Value::Object(c1_arms),
            "mcnemar_hidden_tests": c1_mcnemar,
        },
        "tier_c2_hard_h3b_16": {
            "n": n_c2,
            "arms": Value::Object(c2_arms),
        },
    });
    let ret_json = json!({
        "frozen_base_passed": base_ret_passed,
        "final_passed": final_ret_passed,
        "total": eval_ret.len(),
        "regressions": base_ret_passed.saturating_sub(final_ret_passed),
        "birth_drift_max_abs_logit_diff": birth_drift_max_abs,
    });
    let budget_json = json!({
        "qwen3_phase_gpu_secs": qwen_total_gpu_secs,
        "cumulative_gpu_secs": cum_gpu_secs,
        "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
        "dev_gpu_hard_cap_secs": DEFAULT_Z13_DEV_GPU_HARD_CAP_SECS,
        "within_gpu_cap": cum_gpu_secs <= cfg.gpu_wall_cap_secs && cum_gpu_secs < DEFAULT_Z13_DEV_GPU_HARD_CAP_SECS,
        "total_wall_secs": t_total.elapsed().as_secs_f64(),
        "process_rss_mb": rss_mb,
        "process_hwm_mb": hwm_mb,
    });

    let report = sort_json_value(&json!({
        "format": WAVE_Z13_FORMAT,
        "status": "COMPLETED",
        "enable_experiment": true,
        "regime": "latent_telepathy",
        "scope_qualifier": "Pure-Rust CUDA live inference/compilation (zero Python in inference or training), 100% frozen Qwen3-8B -> 256 B INT8 -> 100% frozen RWKV-7-1.5B (0 receiver adaptation; Z13D deferred), Fresh Unseen N = 64 Multi-File Rust SWE crates (0% overlap with Z12 H3-B 32 & Disjoint Forge) + Z13C real rustc --edition=2021 --test -O patching (Tier C1 N=32 + Tier C2 H3-B N=16)",
        "sender_frozen": true,
        "receiver_frozen": true,
        "z13d_adapted_receiver_deferred": true,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "python_in_inference_or_training": false,
        "zero_hidden_test_peeking": true,
        "cross_arm_memoization": false,
        "anti_forgery_ast_lint_active": true,
        "bug_comments_stripped": true,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "models_and_checkpoints": models_json,
        "mathematical_path_and_protocol": math_path_json,
        "disjoint_overlap_proof": overlap_proof,
        "retention_anchor_12": ret_json,
        "codec_and_packet_audit": codec_audit_json,
        "z13a_fresh_unseen_pact_check": z13a_json,
        "z13b_xbridge_beyond_category_entity": z13b_json,
        "z13c_frozen_rwkv7_oracle_patch_ceiling": z13c_json,
        "budget_and_custody": budget_json,
    }));
    assert_no_z13_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Public Entrypoint
// ---------------------------------------------------------------------------

pub fn run_latent_pact_exec_z13(cfg: &LatentPactExecZ13Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_z13_out_path(&cfg.out_path)?;

    let report = if cfg.pre_gpu_only {
        run_pre_gpu_verification(cfg)?
    } else {
        #[cfg(feature = "cuda")]
        {
            run_latent_pact_exec_z13_live_gpu(cfg)?
        }
        #[cfg(not(feature = "cuda"))]
        {
            bail!("latent-pact-exec-z13 live GPU execution requires `--features cuda`");
        }
    };

    assert_no_z13_host_leaks(&report)?;
    if let Some(parent) = cfg.out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_z13_disabled_default_off_and_path_firewall() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["receiver_frozen"], true);
        assert_eq!(rep["sender_frozen"], true);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_eq!(rep["zero_hidden_test_peeking"], true);

        assert!(assert_writable_z13_out_path(Path::new("data/evidence/wave_z13_pact_exec_telepathy.json")).is_ok());
        assert!(assert_writable_z13_out_path(Path::new("data/campaigns/active.json")).is_err());
        assert!(assert_writable_z13_out_path(Path::new("runs/coord/r2/best/bundle/out.json")).is_err());
        assert!(assert_writable_z13_out_path(Path::new("data/registry.jsonl")).is_err());
    }

    #[test]
    fn test_z13_fresh_unseen_64_zero_overlap_balance_and_independence() {
        let (f_tr, f_val) = build_z13_disjoint_forge_suite(DEFAULT_Z13_SEED);
        let eval = build_z13_fresh_unseen_64_suite(DEFAULT_Z13_SEED);
        let h3b = build_h3b_all_32_tasks();
        let ret = build_eval_retention_probes();

        assert_eq!(f_tr.len(), 72);
        assert_eq!(f_val.len(), 16);
        assert_eq!(eval.len(), 64);
        let tr_fams: BTreeSet<&str> = f_tr.iter().map(|c| c.family.as_str()).collect();
        let val_fams: BTreeSet<&str> = f_val.iter().map(|c| c.family.as_str()).collect();
        assert!(tr_fams.is_disjoint(&val_fams), "Forge Train & DEV-VAL must be family-disjoint");

        let proof = verify_z13_zero_overlap(&f_tr, &f_val, &eval, &h3b, &ret).expect("0% overlap");
        assert_eq!(proof["zero_overlap_verified"], true);
        assert_eq!(proof["total_overlaps"], 0);
        assert_eq!(proof["bug_comment_leaks"], 0);
        assert_eq!(proof["fresh_eval_slot_balance_1234"], json!([16, 16, 16, 16]));
        assert_eq!(proof["fresh_eval_class_balance"], json!([16, 16, 16, 16]));
        assert_eq!(proof["fresh_eval_entity_sym_balance"], json!([8, 8, 8, 8, 8, 8, 8, 8]));
        assert_eq!(proof["fresh_eval_fix_op_balance"], json!([16, 16, 16, 16]));
        assert!(
            proof["min_distinct_bug_classes_per_entity_sym"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );
    }

    #[test]
    fn test_z13_pact_packet_bank_controls_norm_match_and_cf_twins() {
        let mut rng = SplitMix64::new(0x2130_C0DE);
        let c = 128usize;
        let mut mk = |n: usize| -> Vec<[Vec<f32>; HOP2_SLOTS]> {
            (0..n)
                .map(|_| {
                    std::array::from_fn(|_| {
                        let v: Vec<f32> = (0..c)
                            .map(|_| ((rng.next_u64() % 2001) as f32 - 1000.0) / 1000.0)
                            .collect();
                        rescale_to_norm_f32(&v, 1.5)
                    })
                })
                .collect()
        };
        let tr = mk(32);
        let val = mk(16);
        let ev = mk(64);
        let codec = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
            "z13_unit_256b",
            CODEC_HOP2_RANK_256B,
            &tr[..24],
            &[],
            &[],
            1.5,
        )
        .expect("fit codec");
        let orig_targets: Vec<usize> = (0..64).map(|i| i % 4).collect();
        let bank = build_z13_pact_packet_bank(
            &codec,
            &ev,
            &val,
            &tr,
            &tr[0],
            &orig_targets,
            1.5,
            DEFAULT_Z13_SEED,
        )
        .expect("pact bank");

        assert_eq!(bank.bytes_per_packet, 256);
        assert!(bank.placebo_norm_rel_err_max < 1e-6);
        assert!(bank.cf_swap_derangement_verified);
        assert!((bank.cf_swap_distinct_target_rate - 1.0).abs() < 1e-9);
        assert_eq!(bank.mean_packet_embed.len(), HOP2_SLOTS * c);
        assert_eq!(bank.learned_constant_embed.len(), HOP2_SLOTS * c);
        assert_eq!(bank.tuple_only_latent_embeds.len(), 64);
        for (i, &src) in bank.cf_swap_source_indices.iter().enumerate() {
            assert_ne!(i, src);
            assert_ne!(orig_targets[i], orig_targets[src]);
        }
    }

    #[test]
    fn test_z13_per_slot_ridge_and_linear_decoder_finite_diff_optimality() {
        let mut rng = SplitMix64::new(0x2130_F1D1);
        let n = 16usize;
        let d_in = 16usize;
        let c = 8usize;
        let mut rv = |d: usize| -> Vec<f32> {
            (0..d)
                .map(|_| ((rng.next_u64() % 2001) as f32 - 1000.0) / 1000.0)
                .collect()
        };
        let x_tr: Vec<Vec<f32>> = (0..n).map(|_| rv(d_in)).collect();
        let x_val: Vec<Vec<f32>> = (0..8).map(|_| rv(d_in)).collect();
        let y_tr: Vec<[Vec<f32>; HOP2_SLOTS]> =
            (0..n).map(|_| std::array::from_fn(|_| rv(c))).collect();
        let y_val: Vec<[Vec<f32>; HOP2_SLOTS]> =
            (0..8).map(|_| std::array::from_fn(|_| rv(c))).collect();
        let empty_cb: [&[Vec<f32>]; HOP2_SLOTS] = [&[], &[], &[], &[]];
        let empty_lb: [&[usize]; HOP2_SLOTS] = [&[], &[], &[], &[]];
        let bridge =
            fit_per_slot_dual_ridge_on_dev_val(&x_tr, &y_tr, &x_val, &y_val, empty_cb, empty_lb, 1.0)
                .expect("per-slot ridge");

        // Verify exact finite-diff gradient == 0 on slot 0 at selected lambda!
        let d_aug = d_in + 1;
        let z_tr: Vec<Vec<f64>> = x_tr.iter().map(|x| bridge.standardize_with_bias(x)).collect();
        let mean_diag: f64 = z_tr
            .iter()
            .map(|z| z.iter().map(|&v| v * v).sum::<f64>())
            .sum::<f64>()
            / (n as f64);
        let reg = (bridge.selected_lambdas[0] * mean_diag.max(1.0)).max(1e-6);
        let loss = |w: &[f64]| -> f64 {
            let mut l = 0.0_f64;
            for i in 0..n {
                for col in 0..c {
                    let mut pred = 0.0_f64;
                    for k in 0..d_aug {
                        pred += z_tr[i][k] * w[k * c + col];
                    }
                    let diff = pred - (y_tr[i][0][col] as f64);
                    l += 0.5 * diff * diff;
                }
            }
            for &wv in w {
                l += 0.5 * reg * wv * wv;
            }
            l
        };
        let w0 = bridge.weights[0].clone();
        let eps = 1e-6_f64;
        let mut max_g = 0.0_f64;
        for idx in (0..w0.len()).step_by(5) {
            let mut wp = w0.clone();
            let mut wm = w0.clone();
            wp[idx] += eps;
            wm[idx] -= eps;
            max_g = max_g.max(((loss(&wp) - loss(&wm)) / (2.0 * eps)).abs());
        }
        assert!(max_g < 1e-6, "finite-diff gradient too large: {max_g}");

        let y_cls_tr: Vec<usize> = (0..n).map(|i| i % 4).collect();
        let y_cls_val: Vec<usize> = (0..8).map(|i| i % 4).collect();
        let dec = LinearSymbolDecoderF64::fit_on_dev_val(&x_tr, &y_cls_tr, &x_val, &y_cls_val, 4)
            .expect("linear decoder");
        assert_eq!(dec.num_params(), (d_in + 1) * 4);
        assert!(dec.predict_class(&x_val[0]) < 4);
    }

    #[test]
    fn test_z13_leak_firewall_rejects_host_paths_ips_and_hostnames() {
        assert!(assert_no_z13_host_leaks(&json!({"ok": "clean"})).is_ok());
        assert!(assert_no_z13_host_leaks(&json!({"p": concat!("/", "home", "/user/x")})).is_err());
        assert!(assert_no_z13_host_leaks(&json!({"p": concat!("/", "nix", "/", "store", "/abc")})).is_err());
        assert!(assert_no_z13_host_leaks(&json!({"p": concat!("/", "var", "/", "tmp", "/x")})).is_err());
        assert!(assert_no_z13_host_leaks(&json!({"h": concat!("spark", "-", "0003")})).is_err());
        assert!(assert_no_z13_host_leaks(&json!({"ip": concat!("100", ".", "64", ".0.10")})).is_err());
        assert!(assert_no_z13_host_leaks(&json!({"ip": concat!("192", ".", "168", ".1.1")})).is_err());
    }
}

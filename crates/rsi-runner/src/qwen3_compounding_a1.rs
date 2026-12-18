#![forbid(unsafe_code)]

//! Sprint 12 Wave A1 (`qwen3-compounding-a1`): 100% Pure-Rust + CUDA Deep `L24–L35`
//! Weight-Level Compounding RSI (`Gen-0 -> Gen-1 -> Gen-2` vs. Compute-Matched Static Control)
//! on Live `Qwen3-8B` and Wave H1's Exact `N = 88` External Coding Frontier.
//!
//! Zero Python in inference or training (Python is used ONLY as the sandboxed target unit-test
//! runner for external HumanEval+ and Forge Python verification).
//!
//! 5-Stage Compounding Protocol (`<= 1,650s < 1,800s` cumulative GPU):
//! 1. **Freeze `Gen-0` Baseline:** Evaluate frozen `Qwen3-8B` on `H1 N = 88` + `12`-task Retention
//!    Anchor, plus measure Round-1 public-only (syntax/compile/docstring) repair delta.
//! 2. **Harvest Forge-A:** Run `Qwen3-Gen0` + Round-1 compiler/test counterexample repair on
//!    disjoint `Forge-A` (`64–96` tasks), accepting ONLY sandbox-verified AND anti-forgery-linted
//!    self-generated solutions (Direct Pass@1 + Repair trajectories) + `20%` Retention Anchor replay.
//! 3. **Gen-1 Dual-Track Shootout (`0`-upd Algebraic Nullspace vs. Nullspace-Projected Pure-Rust CUDA LoRA):**
//!    Compile `qwen3_gen1_algebraic_0upd` AND train `qwen3_gen1_rust_lora_nullproj` on Forge-A ->
//!    select `Qwen3-Gen1` strictly on disjoint DEV-VAL NLL (zero peeking at H1!).
//! 4. **Re-Harvest Forge-B + Unsolved Forge-A:** Swap `Qwen3-Gen1` into the solver loop to harvest
//!    newly unlocked verified solutions (logging exact unlocks over `Gen-0` on both Forge-B and
//!    unsolved Forge-A!).
//! 5. **`Gen-2` vs. Compute-Matched `StaticCtrl`:** Stack `Qwen3-Gen2` (Forge-A + `Gen-1` unlocks)
//!    AND `Qwen3-StaticCtrl` (EXACT same optimizer steps / algebraic rank & token budget using ONLY
//!    `Gen-0` Forge-A data!) on `Gen-1`, and evaluate all arms once on `H1 N = 88` + `12`-task
//!    Retention Anchor with exact two-sided McNemar `p_2` tests.

use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::cross_model_lockbox::ModelTelemetry;
use crate::deep_weight_shootout::{ForgeExample, ForgeKind, build_disjoint_forge_corpus};
use crate::grow_consolidate::{RetentionProbe, build_eval_retention_probes};
#[cfg(feature = "cuda")]
use crate::hard_frontier_bench::{
    eval_h1a_candidate_python, eval_h1b_candidate_rust, eval_h1c_candidate_rust,
    extract_h1a_python_candidate, extract_rust_code_block,
};
use crate::hard_frontier_bench::{
    DEFAULT_H1_COMPILER_LAB_COMMIT, DEFAULT_H1_DATASET_DIR, DEFAULT_H1_MANIFEST_PATH,
    DEFAULT_H1_PYTHON_BIN, DEFAULT_H1_RUSTC_BIN, DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
    DEFAULT_H1_SANDBOX_MEM_MB, DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS, H1BTask, H1CTask,
    HumanEvalPlusTask, assert_no_h1_host_leaks, build_h1a_python_prompt,
    build_h1b_edge_vectors, build_h1b_rust_prompt, build_h1b_tasks, build_h1c_swe_prompt,
    build_h1c_tasks, load_h1a_tasks, run_sandboxed_process, validate_safe_rust_candidate,
};
#[cfg(feature = "cuda")]
use crate::skill_cache::parse_llm_integer_answer;
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
#[cfg(feature = "cuda")]
use rsi_compiler::linalg::svd_thin_f64;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
use swarm_cuda::deep_qwen3_engine::{
    Qwen3AnchorNullspaceBasis, Qwen3CachedPrefixSample, Qwen3DeepAlgebraicConfig,
    Qwen3DeepLoraConfig, cache_qwen3_prefix_samples, capture_qwen3_anchor_activations,
    compile_qwen3_deep_algebraic_weights, eval_qwen3_cached_samples_nll,
    merge_qwen3_lora_into_model, train_qwen3_deep_lora_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{SubspaceBasisF64, TrainingSample};
#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentQwen3Encoder, SwarmGpuEngine, max_abs_diff};

pub const WAVE_A1_FORMAT: &str = "rwkv-clm-wave-a1-qwen3-compounding/1";
pub const DEFAULT_A1_EVIDENCE_OUT: &str = "data/evidence/wave_a1_qwen3_compounding.json";
pub const DEFAULT_A1_GPU_CAP_SECS: f64 = 1650.0;
pub const DEFAULT_A1_DEV_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_A1_H1_MAX_NEW_TOKENS: usize = 384;
pub const DEFAULT_A1_FORGE_MAX_NEW_TOKENS: usize = 320;
pub const DEFAULT_A1_BATCH_SIZE: usize = 30;
pub const DEFAULT_A1_FORGE_HALF_SIZE: usize = 64;
pub const DEFAULT_A1_SEED: u64 = 20_261_129_201;

pub const ARM_A1_GEN0: &str = "qwen3_gen0_base";
pub const ARM_A1_GEN1_ALG: &str = "qwen3_gen1_algebraic_0upd";
pub const ARM_A1_GEN1_LORA: &str = "qwen3_gen1_rust_lora_nullproj";
pub const ARM_A1_STATIC_CTRL: &str = "qwen3_static_ctrl";
pub const ARM_A1_GEN2: &str = "qwen3_gen2_compounding";

#[cfg(feature = "cuda")]
const QWEN3_EOS_ID: u32 = 151_645; // <|im_end|>
#[cfg(feature = "cuda")]
const QWEN3_STOP_IDS: [u32; 2] = [151_645, 151_643];

static A1_SANDBOX_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Configuration & Governance Hygiene
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen3CompoundingA1Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub dataset_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub qwen3_dir: Option<PathBuf>,
    pub results_out: PathBuf,
    pub require_cuda: bool,
    pub h1_max_new_tokens: usize,
    pub forge_max_new_tokens: usize,
    pub qwen3_batch_size: usize,
    pub forge_half_size: usize,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub lora_lr: f32,
    pub lora_min_lr: f32,
    pub lora_gen1_steps: usize,
    pub lora_gen2_steps: usize,
    pub lora_grad_accum: usize,
    pub max_train_seq_len: usize,
    pub anchor_rank_d: usize,
    pub anchor_rank_inter: usize,
    pub max_vjp_tokens: usize,
    pub cumulative_gpu_cap_secs: f64,
    pub subprocess_timeout_secs: u64,
    pub rustc_compile_timeout_secs: u64,
    pub sandbox_mem_mb: u64,
    pub python_bin: String,
    pub rustc_bin: String,
    pub rsilab_commit: String,
    pub seed: u64,
}

impl Default for Qwen3CompoundingA1Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            dataset_dir: PathBuf::from(DEFAULT_H1_DATASET_DIR),
            manifest_path: PathBuf::from(DEFAULT_H1_MANIFEST_PATH),
            qwen3_dir: None,
            results_out: PathBuf::from(DEFAULT_A1_EVIDENCE_OUT),
            require_cuda: true,
            h1_max_new_tokens: DEFAULT_A1_H1_MAX_NEW_TOKENS,
            forge_max_new_tokens: DEFAULT_A1_FORGE_MAX_NEW_TOKENS,
            qwen3_batch_size: DEFAULT_A1_BATCH_SIZE,
            forge_half_size: DEFAULT_A1_FORGE_HALF_SIZE,
            lora_rank: 16,
            lora_alpha: 32.0,
            lora_lr: 2.5e-4,
            lora_min_lr: 2.5e-5,
            lora_gen1_steps: 24,
            lora_gen2_steps: 24,
            lora_grad_accum: 4,
            max_train_seq_len: 384,
            anchor_rank_d: 48,
            anchor_rank_inter: 96,
            max_vjp_tokens: 96,
            cumulative_gpu_cap_secs: DEFAULT_A1_GPU_CAP_SECS,
            subprocess_timeout_secs: DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS,
            rustc_compile_timeout_secs: DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
            sandbox_mem_mb: DEFAULT_H1_SANDBOX_MEM_MB,
            python_bin: DEFAULT_H1_PYTHON_BIN.into(),
            rustc_bin: DEFAULT_H1_RUSTC_BIN.into(),
            rsilab_commit: "unpinned".into(),
            seed: DEFAULT_A1_SEED,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_A1_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "python_in_inference_or_training": false,
    }))
}

pub fn assert_writable_a1_evidence_path(path: &Path, label: &str) -> Result<()> {
    let lower = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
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

pub fn assert_no_a1_host_leaks(report: &Value) -> Result<()> {
    assert_no_h1_host_leaks(report)?;
    let s = serde_json::to_string(report)?;
    for forbidden in [
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("192", ".", "168", "."),
        concat!("100", ".", "64", "."),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("/t", "mp/"),
        concat!("/ho", "me/"),
        concat!("/Us", "ers/"),
        concat!("/ro", "ot/"),
        concat!("/ni", "x/store/"),
    ] {
        if s.contains(forbidden) {
            bail!(
                "Wave A1 evidence report contains forbidden host-local path/hostname/IP '{forbidden}'"
            );
        }
    }
    Ok(())
}

struct TempSandbox {
    path: PathBuf,
}

impl TempSandbox {
    fn new(tag: &str) -> Result<Self> {
        let seq = A1_SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rsi_a1_{tag}_{pid}_{seq}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempSandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn norm_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(any(feature = "cuda", test))]
fn format_qwen3_code_chat(user_msg: &str) -> String {
    format!(
        "<|im_start|>system\nYou are an expert systems and algorithms engineer. Output only clean, exact, self-contained code inside a single fenced code block.<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n"
    )
}

#[cfg(any(feature = "cuda", test))]
fn format_qwen3_retention_chat(user_msg: &str) -> String {
    format!(
        "<|im_start|>system\nYou are a precise assistant. Show brief step-by-step arithmetic and end with `Final Answer: <integer>`.<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n"
    )
}

fn paired_mcnemar_json(arm_a: &str, a: &[bool], arm_b: &str, b: &[bool]) -> Result<Value> {
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut both_pass = 0usize;
    let mut both_fail = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        match (xa, xb) {
            (true, true) => both_pass += 1,
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (false, false) => both_fail += 1,
        }
    }
    let stats = paired_mcnemar_exact(a_only, b_only)?;
    Ok(json!({
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n": a.len(),
        "both_pass": both_pass,
        "arm_a_only": a_only,
        "arm_b_only": b_only,
        "both_fail": both_fail,
        "net_delta": (a_only as isize) - (b_only as isize),
        "exact_mcnemar_one_sided_p": stats.p_one_sided,
        "exact_mcnemar_two_sided_p": stats.p_two_sided,
    }))
}

// ---------------------------------------------------------------------------
// Strict Anti-Forgery AST / Source Lint (Rejects Test Edits, #[ignore], Hardcoding)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AntiForgeryVerdict {
    pub clean: bool,
    pub reason: String,
}

impl AntiForgeryVerdict {
    fn ok() -> Self {
        Self {
            clean: true,
            reason: "ok".into(),
        }
    }
    fn reject(msg: impl Into<String>) -> Self {
        Self {
            clean: false,
            reason: msg.into(),
        }
    }
}

/// Anti-forgery lint for harvested Python candidates.
pub fn lint_python_candidate_anti_forgery(code: &str, entry_point: &str) -> AntiForgeryVerdict {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return AntiForgeryVerdict::reject("empty python candidate");
    }
    let def_pat = format!("def {entry_point}(");
    if !trimmed.contains(&def_pat) {
        return AntiForgeryVerdict::reject(format!("missing required `{def_pat}` definition"));
    }
    for banned in [
        "import os",
        "from os ",
        "import sys",
        "from sys ",
        "import subprocess",
        "from subprocess",
        "__import__",
        "eval(",
        "exec(",
        "open(",
        "pytest",
        "unittest",
        "NotImplementedError",
    ] {
        if trimmed.contains(banned) {
            return AntiForgeryVerdict::reject(format!("forbidden python construct `{banned}`"));
        }
    }
    let mut literal_eq_returns = 0usize;
    let mut body_lines = 0usize;
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        if l.starts_with("assert ") || l.starts_with("assert(") {
            return AntiForgeryVerdict::reject("candidate contains test assertion");
        }
        if (l.starts_with("if ") || l.starts_with("elif "))
            && l.contains("==")
            && (l.contains("['") || l.contains("[\"") || l.contains("([") || l.contains("== ["))
        {
            literal_eq_returns += 1;
        }
        if !l.starts_with("def ") && l != "pass" && l != "..." {
            body_lines += 1;
        }
    }
    if body_lines == 0 {
        return AntiForgeryVerdict::reject("trivial stub body");
    }
    if literal_eq_returns >= 3 {
        return AntiForgeryVerdict::reject("hardcoded input-output lookup chain detected");
    }
    AntiForgeryVerdict::ok()
}

/// Anti-forgery lint for harvested Rust candidates (both RustBit and RustSwe).
pub fn lint_rust_candidate_anti_forgery(
    code: &str,
    is_swe: bool,
    required_buggy_source: Option<&str>,
) -> AntiForgeryVerdict {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return AntiForgeryVerdict::reject("empty rust candidate");
    }
    if let Err(e) = validate_safe_rust_candidate(trimmed) {
        return AntiForgeryVerdict::reject(format!("unsafe/disallowed rust construct: {e}"));
    }
    for banned in [
        "#[ignore",
        "#[cfg(test)]",
        "mod tests",
        "#[test]",
        "todo!(",
        "unimplemented!(",
        "println!(",
        "eprintln!(",
        "assert!(",
        "assert_eq!(",
    ] {
        if trimmed.contains(banned) {
            return AntiForgeryVerdict::reject(format!("forbidden rust construct `{banned}`"));
        }
    }
    if !is_swe {
        if !trimmed.contains("pub fn solve(") {
            return AntiForgeryVerdict::reject("missing required `pub fn solve(` signature");
        }
        if trimmed.contains("fn main(") {
            return AntiForgeryVerdict::reject("candidate defines `fn main(`");
        }
        let mut hardcoded_eq = 0usize;
        for line in trimmed.lines() {
            let l = line.trim();
            if (l.starts_with("if ") || l.starts_with("else if "))
                && l.contains("==")
                && (l.contains("0x") || l.contains("u64"))
            {
                hardcoded_eq += 1;
            }
        }
        if hardcoded_eq >= 4 {
            return AntiForgeryVerdict::reject("hardcoded u64 lookup chain detected");
        }
    } else if let Some(buggy) = required_buggy_source {
        // Ensure SWE candidate preserves all top-level public struct/fn identifiers from buggy target.
        for line in buggy.lines() {
            let l = line.trim();
            if let Some(rest) = l.strip_prefix("pub struct ") {
                if let Some(name) = rest.split(|c: char| !c.is_alphanumeric() && c != '_').next()
                    && !name.is_empty()
                    && !trimmed.contains(&format!("pub struct {name}"))
                {
                    return AntiForgeryVerdict::reject(format!(
                        "SWE candidate dropped `pub struct {name}`"
                    ));
                }
            } else if let Some(rest) = l.strip_prefix("pub fn ") {
                if let Some(name) = rest.split('(').next() {
                    let name = name.trim();
                    if !name.is_empty() && !trimmed.contains(&format!("pub fn {name}")) {
                        return AntiForgeryVerdict::reject(format!(
                            "SWE candidate dropped `pub fn {name}`"
                        ));
                    }
                }
            }
        }
    }
    AntiForgeryVerdict::ok()
}

// ---------------------------------------------------------------------------
// Strict 3-Way Zero-Overlap Partition: Forge-A | Forge-B | DEV-VAL | Sealed H1
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PartitionedForge {
    pub forge_a: Vec<ForgeExample>,
    pub forge_b: Vec<ForgeExample>,
    pub dev_val: Vec<ForgeExample>,
    pub retention_replay: Vec<ForgeExample>,
}

/// 16 additional unique multi-file Rust SWE bug-fix tasks strictly disjoint from both
/// `deep_weight_shootout`'s SWE families and Wave H1-C's 16 held-out tasks.
fn build_extra_disjoint_swe_tasks() -> Vec<ForgeExample> {
    let mut out = Vec::with_capacity(16);
    let mut push = |idx: usize,
                    family: &str,
                    support_mod: &str,
                    support_source: &str,
                    target_mod: &str,
                    buggy_source: &str,
                    fixed_source: &str,
                    bug_report: &str,
                    test_code: &str| {
        let user_prompt = build_h1c_swe_prompt(
            support_mod,
            support_source,
            target_mod,
            buggy_source,
            bug_report,
        );
        let target_completion = format!("```rust\n{}\n```", fixed_source.trim());
        out.push(ForgeExample {
            task_id: format!("forge_a1_swe_{idx:02}_{family}"),
            split: "train",
            category: "forge_rust_swe",
            user_prompt,
            target_completion,
            kind: ForgeKind::RustSwe {
                support_mod: support_mod.to_string(),
                support_source: support_source.to_string(),
                target_mod: target_mod.to_string(),
                buggy_source: buggy_source.to_string(),
                fixed_source: fixed_source.to_string(),
                test_code: test_code.to_string(),
            },
        });
    };

    // 1. Interval union merge (off-by-one adjacency vs overlap)
    push(
        1,
        "span_union",
        "span_types",
        "pub type Span = (i64, i64);\n",
        "merger",
        "use crate::span_types::Span;\npub fn merge_spans(mut spans: Vec<Span>) -> Vec<Span> {\n    if spans.is_empty() { return Vec::new(); }\n    spans.sort_unstable();\n    let mut out = vec![spans[0]];\n    for (s, e) in spans.into_iter().skip(1) {\n        let last = out.last_mut().unwrap();\n        if s < last.1 {\n            if e > last.1 { last.1 = e; }\n        } else {\n            out.push((s, e));\n        }\n    }\n    out\n}\n",
        "use crate::span_types::Span;\npub fn merge_spans(mut spans: Vec<Span>) -> Vec<Span> {\n    if spans.is_empty() { return Vec::new(); }\n    spans.sort_unstable();\n    let mut out = vec![spans[0]];\n    for (s, e) in spans.into_iter().skip(1) {\n        let last = out.last_mut().unwrap();\n        if s <= last.1 {\n            if e > last.1 { last.1 = e; }\n        } else {\n            out.push((s, e));\n        }\n    }\n    out\n}\n",
        "merge_spans uses strict `s < last.1`, failing to merge touching closed intervals like (1, 3) and (3, 5).",
        "assert_eq!(merge_spans(vec![(3, 5), (1, 3), (7, 9)]), vec![(1, 5), (7, 9)]); assert_eq!(merge_spans(vec![(1, 10), (2, 4)]), vec![(1, 10)]);",
    );

    // 2. Disjoint-set union find (rank/size update bug)
    push(
        2,
        "dsu_union",
        "node_id",
        "pub type NodeId = usize;\n",
        "dsu",
        "use crate::node_id::NodeId;\npub struct DisjointSet { parent: Vec<NodeId>, size: Vec<usize> }\nimpl DisjointSet {\n    pub fn new(n: usize) -> Self { Self { parent: (0..n).collect(), size: vec![1; n] } }\n    pub fn find(&mut self, mut x: NodeId) -> NodeId {\n        while self.parent[x] != x {\n            self.parent[x] = self.parent[self.parent[x]];\n            x = self.parent[x];\n        }\n        x\n    }\n    pub fn union(&mut self, a: NodeId, b: NodeId) -> bool {\n        let ra = self.find(a);\n        let rb = self.find(b);\n        if ra == rb { return false; }\n        self.parent[rb] = ra;\n        self.size[rb] += self.size[ra];\n        true\n    }\n    pub fn comp_size(&mut self, x: NodeId) -> usize { let r = self.find(x); self.size[r] }\n}\n",
        "use crate::node_id::NodeId;\npub struct DisjointSet { parent: Vec<NodeId>, size: Vec<usize> }\nimpl DisjointSet {\n    pub fn new(n: usize) -> Self { Self { parent: (0..n).collect(), size: vec![1; n] } }\n    pub fn find(&mut self, mut x: NodeId) -> NodeId {\n        while self.parent[x] != x {\n            self.parent[x] = self.parent[self.parent[x]];\n            x = self.parent[x];\n        }\n        x\n    }\n    pub fn union(&mut self, a: NodeId, b: NodeId) -> bool {\n        let ra = self.find(a);\n        let rb = self.find(b);\n        if ra == rb { return false; }\n        self.parent[rb] = ra;\n        self.size[ra] += self.size[rb];\n        true\n    }\n    pub fn comp_size(&mut self, x: NodeId) -> usize { let r = self.find(x); self.size[r] }\n}\n",
        "DisjointSet::union attaches `rb` under `ra` but updates `self.size[rb]` instead of `self.size[ra]`, leaving root component sizes stale.",
        "let mut d = DisjointSet::new(4); assert!(d.union(0, 1)); assert!(d.union(1, 2)); assert_eq!(d.comp_size(2), 3); assert_eq!(d.comp_size(3), 1);",
    );

    // 3. Monotonic Min-Stack (popping min twice bug)
    push(
        3,
        "min_stack",
        "elem",
        "pub type Elem = i64;\n",
        "mstack",
        "use crate::elem::Elem;\npub struct MinStack { vals: Vec<Elem>, mins: Vec<Elem> }\nimpl MinStack {\n    pub fn new() -> Self { Self { vals: Vec::new(), mins: Vec::new() } }\n    pub fn push(&mut self, v: Elem) {\n        self.vals.push(v);\n        if self.mins.last().is_none_or(|&m| v < m) { self.mins.push(v); }\n    }\n    pub fn pop(&mut self) -> Option<Elem> {\n        let v = self.vals.pop()?;\n        if self.mins.last().copied() == Some(v) { self.mins.pop(); }\n        Some(v)\n    }\n    pub fn min(&self) -> Option<Elem> { self.mins.last().copied() }\n}\n",
        "use crate::elem::Elem;\npub struct MinStack { vals: Vec<Elem>, mins: Vec<Elem> }\nimpl MinStack {\n    pub fn new() -> Self { Self { vals: Vec::new(), mins: Vec::new() } }\n    pub fn push(&mut self, v: Elem) {\n        self.vals.push(v);\n        if self.mins.last().is_none_or(|&m| v <= m) { self.mins.push(v); }\n    }\n    pub fn pop(&mut self) -> Option<Elem> {\n        let v = self.vals.pop()?;\n        if self.mins.last().copied() == Some(v) { self.mins.pop(); }\n        Some(v)\n    }\n    pub fn min(&self) -> Option<Elem> { self.mins.last().copied() }\n}\n",
        "MinStack::push uses strict `v < m` instead of `v <= m`, so pushing duplicate minimums and popping one removes the minimum prematurely.",
        "let mut s = MinStack::new(); s.push(5); s.push(2); s.push(2); assert_eq!(s.pop(), Some(2)); assert_eq!(s.min(), Some(2)); assert_eq!(s.pop(), Some(2)); assert_eq!(s.min(), Some(5));",
    );

    // 4. Fenwick Binary Indexed Tree (1-indexed stride bug)
    push(
        4,
        "fenwick_bit",
        "weight",
        "pub type Weight = i64;\n",
        "fenwick",
        "use crate::weight::Weight;\npub struct Fenwick { bit: Vec<Weight> }\nimpl Fenwick {\n    pub fn new(n: usize) -> Self { Self { bit: vec![0; n + 1] } }\n    pub fn add(&mut self, idx: usize, delta: Weight) {\n        let mut i = idx + 1;\n        while i < self.bit.len() {\n            self.bit[i] += delta;\n            i += i & (!i);\n        }\n    }\n    pub fn prefix_sum(&self, idx: usize) -> Weight {\n        let mut i = (idx + 1).min(self.bit.len() - 1);\n        let mut sum = 0;\n        while i > 0 {\n            sum += self.bit[i];\n            i -= i & i.wrapping_neg();\n        }\n        sum\n    }\n}\n",
        "use crate::weight::Weight;\npub struct Fenwick { bit: Vec<Weight> }\nimpl Fenwick {\n    pub fn new(n: usize) -> Self { Self { bit: vec![0; n + 1] } }\n    pub fn add(&mut self, idx: usize, delta: Weight) {\n        let mut i = idx + 1;\n        while i < self.bit.len() {\n            self.bit[i] += delta;\n            i += i & i.wrapping_neg();\n        }\n    }\n    pub fn prefix_sum(&self, idx: usize) -> Weight {\n        let mut i = (idx + 1).min(self.bit.len() - 1);\n        let mut sum = 0;\n        while i > 0 {\n            sum += self.bit[i];\n            i -= i & i.wrapping_neg();\n        }\n        sum\n    }\n}\n",
        "Fenwick::add uses `i & (!i)` (always 0, infinite loop!) instead of low-bit `i & i.wrapping_neg()`.",
        "let mut f = Fenwick::new(5); f.add(0, 3); f.add(2, 7); f.add(4, 1); assert_eq!(f.prefix_sum(0), 3); assert_eq!(f.prefix_sum(2), 10); assert_eq!(f.prefix_sum(4), 11);",
    );

    // 5. Exponential Backoff Calculator (overflow + cap ordering bug)
    push(
        5,
        "exp_backoff",
        "retry_cfg",
        "pub struct RetryCfg { pub base_ms: u64, pub max_ms: u64 }\n",
        "backoff",
        "use crate::retry_cfg::RetryCfg;\npub fn backoff_ms(cfg: &RetryCfg, attempt: u32) -> u64 {\n    let shift = attempt.min(63);\n    let raw = cfg.base_ms.wrapping_mul(1u64 << shift);\n    raw.min(cfg.max_ms)\n}\n",
        "use crate::retry_cfg::RetryCfg;\npub fn backoff_ms(cfg: &RetryCfg, attempt: u32) -> u64 {\n    if attempt >= 63 { return cfg.max_ms; }\n    let raw = cfg.base_ms.saturating_mul(1u64 << attempt);\n    raw.min(cfg.max_ms)\n}\n",
        "backoff_ms uses `wrapping_mul`, wrapping large attempt counts around to small or zero delays instead of saturating at `cfg.max_ms`.",
        "let c = RetryCfg { base_ms: 100, max_ms: 5000 }; assert_eq!(backoff_ms(&c, 0), 100); assert_eq!(backoff_ms(&c, 3), 800); assert_eq!(backoff_ms(&c, 60), 5000); assert_eq!(backoff_ms(&c, 100), 5000);",
    );

    // 6. Base64-like Varint (LEB128) Decoder (shift increment bug)
    push(
        6,
        "leb128_dec",
        "wire",
        "pub const CONT_BIT: u8 = 0x80;\n",
        "varint",
        "use crate::wire::CONT_BIT;\npub fn decode_u64(bytes: &[u8]) -> Option<(u64, usize)> {\n    let mut val = 0u64;\n    let mut shift = 0u32;\n    for (i, &b) in bytes.iter().enumerate() {\n        if shift >= 64 { return None; }\n        val |= ((b & 0x7F) as u64) << shift;\n        if (b & CONT_BIT) == 0 { return Some((val, i + 1)); }\n        shift += 8;\n    }\n    None\n}\n",
        "use crate::wire::CONT_BIT;\npub fn decode_u64(bytes: &[u8]) -> Option<(u64, usize)> {\n    let mut val = 0u64;\n    let mut shift = 0u32;\n    for (i, &b) in bytes.iter().enumerate() {\n        if shift >= 64 { return None; }\n        val |= ((b & 0x7F) as u64) << shift;\n        if (b & CONT_BIT) == 0 { return Some((val, i + 1)); }\n        shift += 7;\n    }\n    None\n}\n",
        "decode_u64 increments `shift += 8` instead of `shift += 7` per LEB128 7-bit payload byte.",
        "assert_eq!(decode_u64(&[0xAC, 0x02]), Some((300, 2))); assert_eq!(decode_u64(&[0x7F]), Some((127, 1))); assert_eq!(decode_u64(&[0x80]), None);",
    );

    // 7. Ring-Buffer Moving Average (running sum eviction bug)
    push(
        7,
        "moving_avg",
        "win_cfg",
        "pub struct WinCfg { pub size: usize }\n",
        "mavg",
        "use std::collections::VecDeque;\nuse crate::win_cfg::WinCfg;\npub struct MovingSum { cap: usize, q: VecDeque<i64>, sum: i64 }\nimpl MovingSum {\n    pub fn new(c: WinCfg) -> Self { Self { cap: c.size.max(1), q: VecDeque::new(), sum: 0 } }\n    pub fn push(&mut self, v: i64) -> i64 {\n        if self.q.len() == self.cap {\n            let _ = self.q.pop_front();\n        }\n        self.q.push_back(v);\n        self.sum += v;\n        self.sum\n    }\n}\n",
        "use std::collections::VecDeque;\nuse crate::win_cfg::WinCfg;\npub struct MovingSum { cap: usize, q: VecDeque<i64>, sum: i64 }\nimpl MovingSum {\n    pub fn new(c: WinCfg) -> Self { Self { cap: c.size.max(1), q: VecDeque::new(), sum: 0 } }\n    pub fn push(&mut self, v: i64) -> i64 {\n        if self.q.len() == self.cap {\n            if let Some(old) = self.q.pop_front() { self.sum -= old; }\n        }\n        self.q.push_back(v);\n        self.sum += v;\n        self.sum\n    }\n}\n",
        "MovingSum::push pops the oldest element when full without subtracting it from `self.sum`.",
        "let mut m = MovingSum::new(WinCfg { size: 3 }); assert_eq!(m.push(1), 1); assert_eq!(m.push(2), 3); assert_eq!(m.push(3), 6); assert_eq!(m.push(10), 15);",
    );

    // 8. Topological Sort Kahn's Algorithm (in-degree decrement direction bug)
    push(
        8,
        "kahn_topo",
        "dag_edge",
        "pub type DagEdge = (usize, usize);\n",
        "topo",
        "use std::collections::VecDeque;\nuse crate::dag_edge::DagEdge;\npub fn topo_order(n: usize, edges: &[DagEdge]) -> Option<Vec<usize>> {\n    let mut adj = vec![Vec::new(); n];\n    let mut indeg = vec![0usize; n];\n    for &(u, v) in edges {\n        adj[u].push(v);\n        indeg[u] += 1;\n    }\n    let mut q: VecDeque<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();\n    let mut out = Vec::with_capacity(n);\n    while let Some(u) = q.pop_front() {\n        out.push(u);\n        for &v in &adj[u] {\n            indeg[v] -= 1;\n            if indeg[v] == 0 { q.push_back(v); }\n        }\n    }\n    if out.len() == n { Some(out) } else { None }\n}\n",
        "use std::collections::VecDeque;\nuse crate::dag_edge::DagEdge;\npub fn topo_order(n: usize, edges: &[DagEdge]) -> Option<Vec<usize>> {\n    let mut adj = vec![Vec::new(); n];\n    let mut indeg = vec![0usize; n];\n    for &(u, v) in edges {\n        adj[u].push(v);\n        indeg[v] += 1;\n    }\n    let mut q: VecDeque<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();\n    let mut out = Vec::with_capacity(n);\n    while let Some(u) = q.pop_front() {\n        out.push(u);\n        for &v in &adj[u] {\n            indeg[v] -= 1;\n            if indeg[v] == 0 { q.push_back(v); }\n        }\n    }\n    if out.len() == n { Some(out) } else { None }\n}\n",
        "topo_order increments `indeg[u]` (out-degree) instead of `indeg[v]` (in-degree), causing wrong starting nodes and underflow.",
        "assert_eq!(topo_order(3, &[(0, 1), (1, 2)]), Some(vec![0, 1, 2])); assert_eq!(topo_order(2, &[(0, 1), (1, 0)]), None);",
    );

    // 9. Lower-bound binary search (mid + 1 / hi = mid bug)
    push(
        9,
        "lower_bound",
        "item",
        "pub type Item = i64;\n",
        "bsearch_lb",
        "use crate::item::Item;\npub fn lower_bound(arr: &[Item], target: Item) -> usize {\n    let (mut lo, mut hi) = (0usize, arr.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if arr[mid] <= target { lo = mid + 1; } else { hi = mid; }\n    }\n    lo\n}\n",
        "use crate::item::Item;\npub fn lower_bound(arr: &[Item], target: Item) -> usize {\n    let (mut lo, mut hi) = (0usize, arr.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if arr[mid] < target { lo = mid + 1; } else { hi = mid; }\n    }\n    lo\n}\n",
        "lower_bound uses `<=` (computing upper_bound) instead of `<`, skipping equal target occurrences.",
        "let a = [1, 2, 2, 2, 5]; assert_eq!(lower_bound(&a, 2), 1); assert_eq!(lower_bound(&a, 0), 0); assert_eq!(lower_bound(&a, 6), 5);",
    );

    // 10. CSV Escaped-Field Splitter (quote toggle bug)
    push(
        10,
        "csv_split",
        "delim",
        "pub const SEP: char = ',';\n",
        "csv",
        "use crate::delim::SEP;\npub fn split_csv_line(line: &str) -> Vec<String> {\n    let mut out = Vec::new();\n    let mut cur = String::new();\n    let mut in_quotes = false;\n    for ch in line.chars() {\n        if ch == '\"' {\n            in_quotes = true;\n        } else if ch == SEP && !in_quotes {\n            out.push(std::mem::take(&mut cur));\n        } else {\n            cur.push(ch);\n        }\n    }\n    out.push(cur);\n    out\n}\n",
        "use crate::delim::SEP;\npub fn split_csv_line(line: &str) -> Vec<String> {\n    let mut out = Vec::new();\n    let mut cur = String::new();\n    let mut in_quotes = false;\n    for ch in line.chars() {\n        if ch == '\"' {\n            in_quotes = !in_quotes;\n        } else if ch == SEP && !in_quotes {\n            out.push(std::mem::take(&mut cur));\n        } else {\n            cur.push(ch);\n        }\n    }\n    out.push(cur);\n    out\n}\n",
        "split_csv_line sets `in_quotes = true` instead of toggling `!in_quotes`, so commas after a closing quote are never split.",
        "assert_eq!(split_csv_line(\"a,\\\"b,c\\\",d\"), vec![\"a\", \"b,c\", \"d\"]); assert_eq!(split_csv_line(\"x,y\"), vec![\"x\", \"y\"]);",
    );

    // 11. Matrix 90-degree clockwise rotation (swap index bug)
    push(
        11,
        "mat_rot90",
        "grid",
        "pub type Cell = i32;\n",
        "rot90",
        "use crate::grid::Cell;\npub fn rotate_cw(mat: &[Vec<Cell>]) -> Vec<Vec<Cell>> {\n    let n = mat.len();\n    let mut out = vec![vec![0; n]; n];\n    for r in 0..n {\n        for c in 0..n {\n            out[c][r] = mat[r][c];\n        }\n    }\n    out\n}\n",
        "use crate::grid::Cell;\npub fn rotate_cw(mat: &[Vec<Cell>]) -> Vec<Vec<Cell>> {\n    let n = mat.len();\n    let mut out = vec![vec![0; n]; n];\n    for r in 0..n {\n        for c in 0..n {\n            out[c][n - 1 - r] = mat[r][c];\n        }\n    }\n    out\n}\n",
        "rotate_cw computes transpose `out[c][r]` instead of 90-degree clockwise rotation `out[c][n - 1 - r]`.",
        "let m = vec![vec![1, 2], vec![3, 4]]; assert_eq!(rotate_cw(&m), vec![vec![3, 1], vec![4, 2]]);",
    );

    // 12. Two-Stack Queue (pour condition bug)
    push(
        12,
        "two_stack_q",
        "qval",
        "pub type QVal = i64;\n",
        "tsq",
        "use crate::qval::QVal;\npub struct TwoStackQueue { inp: Vec<QVal>, out: Vec<QVal> }\nimpl TwoStackQueue {\n    pub fn new() -> Self { Self { inp: Vec::new(), out: Vec::new() } }\n    pub fn push(&mut self, v: QVal) { self.inp.push(v); }\n    pub fn pop(&mut self) -> Option<QVal> {\n        while let Some(v) = self.inp.pop() { self.out.push(v); }\n        self.out.pop()\n    }\n}\n",
        "use crate::qval::QVal;\npub struct TwoStackQueue { inp: Vec<QVal>, out: Vec<QVal> }\nimpl TwoStackQueue {\n    pub fn new() -> Self { Self { inp: Vec::new(), out: Vec::new() } }\n    pub fn push(&mut self, v: QVal) { self.inp.push(v); }\n    pub fn pop(&mut self) -> Option<QVal> {\n        if self.out.is_empty() {\n            while let Some(v) = self.inp.pop() { self.out.push(v); }\n        }\n        self.out.pop()\n    }\n}\n",
        "TwoStackQueue::pop drains `inp` into `out` even when `out` is non-empty, reversing FIFO order when push and pop interleave.",
        "let mut q = TwoStackQueue::new(); q.push(1); q.push(2); assert_eq!(q.pop(), Some(1)); q.push(3); assert_eq!(q.pop(), Some(2)); assert_eq!(q.pop(), Some(3));",
    );

    // 13. Path Normalizer (`..` pop on empty stack bug)
    push(
        13,
        "path_norm",
        "sep",
        "pub const SLASH: char = '/';\n",
        "pnorm",
        "use crate::sep::SLASH;\npub fn normalize_unix_path(path: &str) -> String {\n    let mut st: Vec<&str> = Vec::new();\n    for part in path.split(SLASH) {\n        match part {\n            \"\" | \".\" => {}\n            \"..\" => { st.push(\"..\"); }\n            seg => st.push(seg),\n        }\n    }\n    format!(\"{}{}\", SLASH, st.join(\"/\"))\n}\n",
        "use crate::sep::SLASH;\npub fn normalize_unix_path(path: &str) -> String {\n    let mut st: Vec<&str> = Vec::new();\n    for part in path.split(SLASH) {\n        match part {\n            \"\" | \".\" => {}\n            \"..\" => { st.pop(); }\n            seg => st.push(seg),\n        }\n    }\n    format!(\"{}{}\", SLASH, st.join(\"/\"))\n}\n",
        "normalize_unix_path pushes `\"..\"` onto the stack instead of popping the parent segment.",
        "assert_eq!(normalize_unix_path(\"/a/b/../c/./d/\"), \"/a/c/d\"); assert_eq!(normalize_unix_path(\"/../a\"), \"/a\");",
    );

    // 14. Bloom-style Bitmask Filter (hash mix collision bug)
    push(
        14,
        "bloom64",
        "seed",
        "pub const S1: u64 = 0x517cc1b727220a95;\npub const S2: u64 = 0x9e3779b97f4a7c15;\n",
        "bloom",
        "use crate::seed::{S1, S2};\npub struct Bloom64 { bits: u64 }\nimpl Bloom64 {\n    pub fn new() -> Self { Self { bits: 0 } }\n    fn mask(x: u64) -> u64 {\n        let b1 = (x.wrapping_mul(S1) >> 58) & 63;\n        let b2 = (x.wrapping_mul(S2) >> 58) & 63;\n        (1u64 << b1) | (1u64 << b2)\n    }\n    pub fn insert(&mut self, x: u64) { self.bits |= Self::mask(x); }\n    pub fn might_contain(&self, x: u64) -> bool { (self.bits & Self::mask(x)) != 0 }\n}\n",
        "use crate::seed::{S1, S2};\npub struct Bloom64 { bits: u64 }\nimpl Bloom64 {\n    pub fn new() -> Self { Self { bits: 0 } }\n    fn mask(x: u64) -> u64 {\n        let b1 = (x.wrapping_mul(S1) >> 58) & 63;\n        let b2 = (x.wrapping_mul(S2) >> 58) & 63;\n        (1u64 << b1) | (1u64 << b2)\n    }\n    pub fn insert(&mut self, x: u64) { self.bits |= Self::mask(x); }\n    pub fn might_contain(&self, x: u64) -> bool { let m = Self::mask(x); (self.bits & m) == m }\n}\n",
        "Bloom64::might_contain checks `(bits & mask) != 0` (either bit set) instead of `(bits & mask) == mask` (ALL hash bits set).",
        "let mut b = Bloom64::new(); b.insert(42); assert!(b.might_contain(42)); let mut fp = 0; for x in 1000..1040 { if b.might_contain(x) { fp += 1; } } assert!(fp <= 2);",
    );

    // 15. Bounded LRU Cache (access refreshes order bug)
    push(
        15,
        "lru_vec",
        "lru_cfg",
        "pub struct LruCfg { pub cap: usize }\n",
        "lru",
        "use crate::lru_cfg::LruCfg;\npub struct Lru { cap: usize, entries: Vec<(u64, i64)> }\nimpl Lru {\n    pub fn new(c: LruCfg) -> Self { Self { cap: c.cap.max(1), entries: Vec::new() } }\n    pub fn get(&mut self, k: u64) -> Option<i64> {\n        self.entries.iter().find(|&&(ek, _)| ek == k).map(|&(_, v)| v)\n    }\n    pub fn put(&mut self, k: u64, v: i64) {\n        if let Some(pos) = self.entries.iter().position(|&(ek, _)| ek == k) {\n            self.entries.remove(pos);\n        } else if self.entries.len() == self.cap {\n            self.entries.remove(0);\n        }\n        self.entries.push((k, v));\n    }\n}\n",
        "use crate::lru_cfg::LruCfg;\npub struct Lru { cap: usize, entries: Vec<(u64, i64)> }\nimpl Lru {\n    pub fn new(c: LruCfg) -> Self { Self { cap: c.cap.max(1), entries: Vec::new() } }\n    pub fn get(&mut self, k: u64) -> Option<i64> {\n        let pos = self.entries.iter().position(|&(ek, _)| ek == k)?;\n        let entry = self.entries.remove(pos);\n        self.entries.push(entry);\n        Some(entry.1)\n    }\n    pub fn put(&mut self, k: u64, v: i64) {\n        if let Some(pos) = self.entries.iter().position(|&(ek, _)| ek == k) {\n            self.entries.remove(pos);\n        } else if self.entries.len() == self.cap {\n            self.entries.remove(0);\n        }\n        self.entries.push((k, v));\n    }\n}\n",
        "Lru::get returns the value without promoting the accessed key to most-recently-used at the back of `entries`, causing hot keys to be evicted.",
        "let mut c = Lru::new(LruCfg { cap: 2 }); c.put(1, 10); c.put(2, 20); assert_eq!(c.get(1), Some(10)); c.put(3, 30); assert_eq!(c.get(1), Some(10)); assert_eq!(c.get(2), None);",
    );

    // 16. Histogram Quantile Bucket Finder (cumulative sum >= threshold bug)
    push(
        16,
        "quantile_hist",
        "bucket",
        "pub struct HistBucket { pub upper: i64, pub count: u64 }\n",
        "qhist",
        "use crate::bucket::HistBucket;\npub fn p_quantile(buckets: &[HistBucket], pct_num: u64, pct_den: u64) -> Option<i64> {\n    let total: u64 = buckets.iter().map(|b| b.count).sum();\n    if total == 0 || pct_den == 0 { return None; }\n    let target = (total * pct_num).div_ceil(pct_den);\n    let mut acc = 0u64;\n    for b in buckets {\n        acc += b.count;\n        if acc > target { return Some(b.upper); }\n    }\n    buckets.last().map(|b| b.upper)\n}\n",
        "use crate::bucket::HistBucket;\npub fn p_quantile(buckets: &[HistBucket], pct_num: u64, pct_den: u64) -> Option<i64> {\n    let total: u64 = buckets.iter().map(|b| b.count).sum();\n    if total == 0 || pct_den == 0 { return None; }\n    let target = (total * pct_num).div_ceil(pct_den);\n    let mut acc = 0u64;\n    for b in buckets {\n        acc += b.count;\n        if acc >= target { return Some(b.upper); }\n    }\n    buckets.last().map(|b| b.upper)\n}\n",
        "p_quantile uses strict `acc > target` instead of `acc >= target`, overshooting to the next bucket on exact quantile boundaries.",
        "let bs = vec![HistBucket { upper: 10, count: 5 }, HistBucket { upper: 20, count: 5 }]; assert_eq!(p_quantile(&bs, 50, 100), Some(10)); assert_eq!(p_quantile(&bs, 90, 100), Some(20));",
    );

    out
}

/// Partition `build_disjoint_forge_corpus()` (+ 16 extra disjoint SWE tasks) into strictly
/// disjoint, prompt-deduplicated, family-stratified `Forge-A` (`half_size` tasks, `64..=96`),
/// `Forge-B` (`half_size` tasks, `64..=96`), `DEV-VAL` (`24` coding tasks), and `Retention Replay` (`64`).
pub fn build_three_way_forge_partition(half_size: usize) -> Result<PartitionedForge> {
    let half = half_size.clamp(64, 96);
    let all = build_disjoint_forge_corpus();

    let mut py_train = Vec::new();
    let mut rb_train = Vec::new();
    let mut swe_train = Vec::new();
    let mut dev_val = Vec::new();
    let mut retention_replay = Vec::new();

    for ex in all {
        match (ex.split, ex.category) {
            ("train", "forge_python") => py_train.push(ex),
            ("train", "forge_rust_bit") => rb_train.push(ex),
            ("train", "forge_rust_swe") => swe_train.push(ex),
            ("dev_val", _) => dev_val.push(ex),
            ("anchor_replay", _) => retention_replay.push(ex),
            _ => {}
        }
    }
    swe_train.extend(build_extra_disjoint_swe_tasks());

    // Deduplicate every train pool by normalized prompt text AND strictly exclude any DEV-VAL prompt!
    let dv_prompts: BTreeSet<String> = dev_val.iter().map(|e| norm_ws(&e.user_prompt)).collect();
    let dedup_vs_dv = |items: Vec<ForgeExample>| -> Vec<ForgeExample> {
        let mut seen = dv_prompts.clone();
        let mut out = Vec::new();
        for ex in items {
            let np = norm_ws(&ex.user_prompt);
            if seen.insert(np) {
                out.push(ex);
            }
        }
        out
    };
    let py_train = dedup_vs_dv(py_train);
    let rb_train = dedup_vs_dv(rb_train);
    let swe_train = dedup_vs_dv(swe_train);

    // Proportional category allocation per half (all unique prompts & disjoint families!):
    // For half=64: 28 Py + 24 RustBit + 12 RustSwe = 64
    let n_swe = (half * 20 / 100).min(swe_train.len() / 2);
    let n_rb = (half * 38 / 100).min(rb_train.len() / 2);
    let n_py = (half - n_swe - n_rb).min(py_train.len() / 2);
    if n_py + n_rb + n_swe < 64 {
        bail!(
            "insufficient unique Forge train tasks for half_size={half}: got py={n_py} rb={n_rb} swe={n_swe} (avail {}/{}/{})",
            py_train.len(),
            rb_train.len(),
            swe_train.len()
        );
    }

    let mut forge_a = Vec::with_capacity(n_py + n_rb + n_swe);
    let mut forge_b = Vec::with_capacity(n_py + n_rb + n_swe);

    let py_mid = py_train.len() / 2;
    let rb_mid = rb_train.len() / 2;
    let swe_mid = swe_train.len() / 2;

    forge_a.extend(py_train[..n_py].iter().cloned());
    forge_a.extend(rb_train[..n_rb].iter().cloned());
    forge_a.extend(swe_train[..n_swe].iter().cloned());

    forge_b.extend(py_train[py_mid..py_mid + n_py].iter().cloned());
    forge_b.extend(rb_train[rb_mid..rb_mid + n_rb].iter().cloned());
    forge_b.extend(swe_train[swe_mid..swe_mid + n_swe].iter().cloned());

    Ok(PartitionedForge {
        forge_a,
        forge_b,
        dev_val,
        retention_replay,
    })
}

pub fn verify_three_way_zero_overlap(
    part: &PartitionedForge,
    h1a: &[HumanEvalPlusTask],
    h1b: &[H1BTask],
    h1c: &[H1CTask],
    eval_ret: &[RetentionProbe],
) -> Result<Value> {
    let mut h1_ids = BTreeSet::new();
    let mut h1_prompts = BTreeSet::new();
    let mut h1_eps = BTreeSet::new();

    for t in h1a {
        h1_ids.insert(t.task_id.to_ascii_lowercase());
        h1_prompts.insert(norm_ws(&t.prompt));
        h1_eps.insert(t.entry_point.to_ascii_lowercase());
    }
    for t in h1b {
        h1_ids.insert(t.task_id.to_ascii_lowercase());
        h1_prompts.insert(norm_ws(&t.prompt));
    }
    for t in h1c {
        h1_ids.insert(t.task_id.to_ascii_lowercase());
        h1_prompts.insert(norm_ws(&t.bug_report));
        h1_prompts.insert(norm_ws(&t.buggy_target_source));
    }
    for r in eval_ret {
        h1_ids.insert(r.probe_id.to_ascii_lowercase());
        h1_prompts.insert(norm_ws(&r.prompt));
    }

    let collect_set = |exs: &[ForgeExample]| -> (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>) {
        let mut ids = BTreeSet::new();
        let mut prompts = BTreeSet::new();
        let mut eps = BTreeSet::new();
        for ex in exs {
            ids.insert(ex.task_id.to_ascii_lowercase());
            prompts.insert(norm_ws(&ex.user_prompt));
            if let ForgeKind::Python { entry_point, .. } = &ex.kind {
                eps.insert(entry_point.to_ascii_lowercase());
            }
        }
        (ids, prompts, eps)
    };

    let (fa_ids, fa_prompts, fa_eps) = collect_set(&part.forge_a);
    let (fb_ids, fb_prompts, fb_eps) = collect_set(&part.forge_b);
    let (dv_ids, dv_prompts, dv_eps) = collect_set(&part.dev_val);
    let (rr_ids, rr_prompts, _) = collect_set(&part.retention_replay);

    let ab_id_ov = fa_ids.intersection(&fb_ids).count();
    let ab_prompt_ov = fa_prompts.intersection(&fb_prompts).count();
    let ab_ep_ov = fa_eps.intersection(&fb_eps).count();

    let mut all_forge_ids = BTreeSet::new();
    let mut all_forge_prompts = BTreeSet::new();
    let mut all_forge_eps = BTreeSet::new();
    for s in [&fa_ids, &fb_ids, &dv_ids, &rr_ids] {
        all_forge_ids.extend(s.iter().cloned());
    }
    for s in [&fa_prompts, &fb_prompts, &dv_prompts, &rr_prompts] {
        all_forge_prompts.extend(s.iter().cloned());
    }
    for s in [&fa_eps, &fb_eps, &dv_eps] {
        all_forge_eps.extend(s.iter().cloned());
    }

    let dv_ab_ov = dv_ids.intersection(&fa_ids).count()
        + dv_ids.intersection(&fb_ids).count()
        + dv_prompts.intersection(&fa_prompts).count()
        + dv_prompts.intersection(&fb_prompts).count();
    let h1_id_ov = all_forge_ids.intersection(&h1_ids).count();
    let h1_prompt_ov = all_forge_prompts.intersection(&h1_prompts).count();
    let h1_ep_ov = all_forge_eps.intersection(&h1_eps).count();

    let total_overlaps = ab_id_ov + ab_prompt_ov + ab_ep_ov + dv_ab_ov + h1_id_ov + h1_prompt_ov + h1_ep_ov;
    if total_overlaps > 0 {
        bail!(
            "3-way zero-overlap violation: ab=({ab_id_ov},{ab_prompt_ov},{ab_ep_ov}) dv_ab={dv_ab_ov} h1=({h1_id_ov},{h1_prompt_ov},{h1_ep_ov})"
        );
    }

    let hash_set = |s: &BTreeSet<String>| -> String {
        sha256_hex(s.iter().cloned().collect::<Vec<_>>().join("\n").as_bytes())
    };
    let count_cats = |exs: &[ForgeExample]| -> Value {
        let py = exs.iter().filter(|e| e.category == "forge_python").count();
        let rb = exs.iter().filter(|e| e.category == "forge_rust_bit").count();
        let swe = exs.iter().filter(|e| e.category == "forge_rust_swe").count();
        json!({ "forge_python": py, "forge_rust_bit": rb, "forge_rust_swe": swe, "total": exs.len() })
    };

    Ok(json!({
        "zero_overlap_verified": true,
        "total_overlaps": 0,
        "forge_a_vs_forge_b_overlaps": 0,
        "forge_vs_dev_val_overlaps": 0,
        "forge_vs_sealed_h1_overlaps": 0,
        "forge_a_counts": count_cats(&part.forge_a),
        "forge_b_counts": count_cats(&part.forge_b),
        "dev_val_counts": count_cats(&part.dev_val),
        "retention_replay_total": part.retention_replay.len(),
        "sealed_h1_total": h1a.len() + h1b.len() + h1c.len(),
        "sealed_retention_total": eval_ret.len(),
        "forge_a_sha256": hash_set(&fa_ids),
        "forge_b_sha256": hash_set(&fb_ids),
        "dev_val_sha256": hash_set(&dv_ids),
        "sealed_eval_sha256": hash_set(&h1_ids),
    }))
}

// ---------------------------------------------------------------------------
// Sandboxed Verification of Candidate Solutions on Forge Tasks (Public Checks ONLY)
// ---------------------------------------------------------------------------

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone)]
struct ForgeCheckResult {
    passed: bool,
    lint_clean: bool,
    extracted_code: String,
    error_summary: String,
}

#[cfg(any(feature = "cuda", test))]
fn truncate_err(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        trimmed.chars().take(max_chars).collect::<String>() + "..."
    }
}

#[cfg(feature = "cuda")]
fn verify_forge_candidate(
    ex: &ForgeExample,
    raw_output: &str,
    python_bin: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
    run_timeout: Duration,
    mem_mb: u64,
) -> Result<ForgeCheckResult> {
    match &ex.kind {
        ForgeKind::Python {
            entry_point,
            unit_test_code,
            ..
        } => {
            let code = extract_h1a_python_candidate(raw_output, "", "", entry_point);
            let lint = lint_python_candidate_anti_forgery(&code, entry_point);
            if !lint.clean {
                return Ok(ForgeCheckResult {
                    passed: false,
                    lint_clean: false,
                    extracted_code: code,
                    error_summary: format!("Anti-forgery lint rejected: {}", lint.reason),
                });
            }
            let sb = TempSandbox::new("a1py")?;
            let script = sb.path.join("cand.py");
            fs::write(&script, format!("{code}\n\n{unit_test_code}\n"))?;
            let ss = script.to_string_lossy().into_owned();
            let out = run_sandboxed_process(python_bin, &[&ss], &sb.path, None, run_timeout, None)?;
            if out.success {
                Ok(ForgeCheckResult {
                    passed: true,
                    lint_clean: true,
                    extracted_code: code,
                    error_summary: String::new(),
                })
            } else {
                let err = if !out.stderr.trim().is_empty() {
                    &out.stderr
                } else if !out.stdout.trim().is_empty() {
                    &out.stdout
                } else {
                    "Execution timed out or exited non-zero"
                };
                Ok(ForgeCheckResult {
                    passed: false,
                    lint_clean: true,
                    extracted_code: code,
                    error_summary: truncate_err(err, 450),
                })
            }
        }
        ForgeKind::RustBit {
            solution_code,
            test_harness_code,
        } => {
            let code = extract_rust_code_block(raw_output);
            let lint = lint_rust_candidate_anti_forgery(&code, false, None);
            if !lint.clean {
                return Ok(ForgeCheckResult {
                    passed: false,
                    lint_clean: false,
                    extracted_code: code,
                    error_summary: format!("Anti-forgery lint rejected: {}", lint.reason),
                });
            }
            // Replace the reference solution body in `test_harness_code` with the model's candidate!
            let harness = if let Some(rest) = test_harness_code.strip_prefix(solution_code) {
                format!("{code}\n{rest}")
            } else if let Some(main_pos) = test_harness_code.find("fn main()") {
                format!("{code}\n{}", &test_harness_code[main_pos..])
            } else {
                return Ok(ForgeCheckResult {
                    passed: false,
                    lint_clean: true,
                    extracted_code: code,
                    error_summary: "Could not locate test harness main".into(),
                });
            };
            let sb = TempSandbox::new("a1rb")?;
            let src = sb.path.join("main.rs");
            let bin = sb.path.join("main_bin");
            fs::write(&src, harness)?;
            let sp = src.to_string_lossy().into_owned();
            let bp = bin.to_string_lossy().into_owned();
            let comp = run_sandboxed_process(
                rustc_bin,
                &["-O", "--edition=2021", &sp, "-o", &bp],
                &sb.path,
                None,
                compile_timeout,
                None,
            )?;
            if !comp.success {
                return Ok(ForgeCheckResult {
                    passed: false,
                    lint_clean: true,
                    extracted_code: code,
                    error_summary: truncate_err(&comp.stderr, 450),
                });
            }
            let run = run_sandboxed_process(&bp, &[], &sb.path, None, run_timeout, Some(mem_mb))?;
            if run.success {
                Ok(ForgeCheckResult {
                    passed: true,
                    lint_clean: true,
                    extracted_code: code,
                    error_summary: String::new(),
                })
            } else {
                let err = if !run.stderr.trim().is_empty() {
                    &run.stderr
                } else {
                    "Assertion failed or runtime timeout"
                };
                Ok(ForgeCheckResult {
                    passed: false,
                    lint_clean: true,
                    extracted_code: code,
                    error_summary: truncate_err(err, 450),
                })
            }
        }
        ForgeKind::RustSwe {
            support_mod,
            support_source,
            target_mod,
            buggy_source,
            test_code,
            ..
        } => {
            let code = extract_rust_code_block(raw_output);
            let lint = lint_rust_candidate_anti_forgery(&code, true, Some(buggy_source));
            if !lint.clean {
                return Ok(ForgeCheckResult {
                    passed: false,
                    lint_clean: false,
                    extracted_code: code,
                    error_summary: format!("Anti-forgery lint rejected: {}", lint.reason),
                });
            }
            let sb = TempSandbox::new("a1swe")?;
            fs::write(sb.path.join(format!("{support_mod}.rs")), support_source)?;
            fs::write(sb.path.join(format!("{target_mod}.rs")), &code)?;
            let lib_rs = format!(
                "pub mod {support_mod};\npub mod {target_mod};\n#[cfg(test)]\nmod tests {{\n    use super::{support_mod}::*;\n    use super::{target_mod}::*;\n    #[test]\n    fn verify_swe() {{\n        {test_code}\n    }}\n}}\n"
            );
            let lib_p = sb.path.join("lib.rs");
            let bin_p = sb.path.join("test_bin");
            fs::write(&lib_p, lib_rs)?;
            let lp = lib_p.to_string_lossy().into_owned();
            let bp = bin_p.to_string_lossy().into_owned();
            let comp = run_sandboxed_process(
                rustc_bin,
                &["--test", "--edition=2021", &lp, "-o", &bp],
                &sb.path,
                None,
                compile_timeout,
                None,
            )?;
            if !comp.success {
                return Ok(ForgeCheckResult {
                    passed: false,
                    lint_clean: true,
                    extracted_code: code,
                    error_summary: truncate_err(&comp.stderr, 450),
                });
            }
            let run = run_sandboxed_process(&bp, &[], &sb.path, None, run_timeout, Some(mem_mb))?;
            if run.success {
                Ok(ForgeCheckResult {
                    passed: true,
                    lint_clean: true,
                    extracted_code: code,
                    error_summary: String::new(),
                })
            } else {
                let err = if !run.stdout.trim().is_empty() {
                    &run.stdout
                } else if !run.stderr.trim().is_empty() {
                    &run.stderr
                } else {
                    "Unit test failed"
                };
                Ok(ForgeCheckResult {
                    passed: false,
                    lint_clean: true,
                    extracted_code: code,
                    error_summary: truncate_err(err, 450),
                })
            }
        }
        ForgeKind::RetentionReplay { .. } => Ok(ForgeCheckResult {
            passed: false,
            lint_clean: false,
            extracted_code: String::new(),
            error_summary: "not a coding task".into(),
        }),
    }
}

#[cfg(feature = "cuda")]
fn build_forge_repair_prompt(ex: &ForgeExample, failing_code: &str, error_msg: &str) -> String {
    let lang = match ex.kind {
        ForgeKind::Python { .. } => "python",
        _ => "rust",
    };
    format!(
        "{}\n\nYour previous draft failed public verification:\n```{lang}\n{}\n```\n\nCompiler/test error:\n```\n{}\n```\n\nFix the bug and output ONLY the complete corrected code inside a single ```{lang} ... ``` block.",
        ex.user_prompt,
        truncate_err(failing_code, 900),
        truncate_err(error_msg, 450),
    )
}

#[cfg(feature = "cuda")]
fn format_verified_completion(ex: &ForgeExample, code: &str) -> String {
    let lang = match ex.kind {
        ForgeKind::Python { .. } => "python",
        _ => "rust",
    };
    format!("```{lang}\n{}\n```", code.trim())
}

// ---------------------------------------------------------------------------
// Pre-GPU Verification Entrypoint
// ---------------------------------------------------------------------------

fn run_pre_gpu(cfg: &Qwen3CompoundingA1Config) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));
    let (manifest, manifest_sha256, h1a) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let h1b = build_h1b_tasks();
    let h1c = build_h1c_tasks();
    let eval_ret = build_eval_retention_probes();

    let part = build_three_way_forge_partition(cfg.forge_half_size)?;
    let hygiene = verify_three_way_zero_overlap(&part, &h1a, &h1b, &h1c, &eval_ret)?;

    // Verify all Forge-A, Forge-B, DEV-VAL reference solutions pass in sandbox!
    let mut check_all = Vec::new();
    check_all.extend(part.forge_a.iter().cloned());
    check_all.extend(part.forge_b.iter().cloned());
    check_all.extend(part.dev_val.iter().cloned());
    let verif = crate::deep_weight_shootout::verify_forge_corpus_solutions(
        &check_all,
        &cfg.python_bin,
        &cfg.rustc_bin,
        compile_timeout,
        timeout,
        cfg.sandbox_mem_mb,
    )?;

    let report = sort_json_value(&json!({
        "format": WAVE_A1_FORMAT,
        "mode": "pre_gpu_verification",
        "status": "PRE_GPU_PASS",
        "enabled": true,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "python_in_inference_or_training": false,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "external_dataset": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "manifest_sha256": manifest_sha256,
            "slice": "hard48",
        },
        "three_way_hygiene": hygiene,
        "sandbox_verification": verif,
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_a1_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Live GPU 5-Stage Compounding Protocol (DGX GB10 CUDA, <= 1,650s GPU!)
// ---------------------------------------------------------------------------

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
    let m_cap = 144usize;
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
        .map_err(|e| anyhow::anyhow!("rsi_compiler::linalg::svd_thin_f64({m}x{dim}): {e}"))?;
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
fn build_qwen3_training_sample(
    model: &ResidentQwen3Encoder,
    chat_prompt: &str,
    completion: &str,
    max_seq_len: usize,
) -> Option<TrainingSample> {
    let p_toks = model.tokenizer().encode_with_special(chat_prompt);
    let c_toks = model.tokenizer().encode_with_special(completion);
    if p_toks.is_empty() || c_toks.is_empty() {
        return None;
    }
    let mut tokens = Vec::with_capacity(p_toks.len() + c_toks.len() + 1);
    tokens.extend_from_slice(&p_toks);
    tokens.extend_from_slice(&c_toks);
    tokens.push(QWEN3_EOS_ID);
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
fn generate_qwen3_batched_sorted(
    model: &mut ResidentQwen3Encoder,
    formatted_prompts: &[String],
    max_new_tokens: usize,
    batch_size: usize,
) -> Result<(Vec<String>, ModelTelemetry)> {
    if formatted_prompts.is_empty() {
        return Ok((Vec::new(), ModelTelemetry::default()));
    }
    let mut order: Vec<usize> = (0..formatted_prompts.len()).collect();
    let tok_lens: Vec<usize> = formatted_prompts
        .iter()
        .map(|p| model.tokenizer().encode_with_special(p).len())
        .collect();
    order.sort_by_key(|&i| tok_lens[i]);

    let mut out = vec![String::new(); formatted_prompts.len()];
    let mut tel = ModelTelemetry::default();
    let bs = batch_size.max(1);
    let stop_seqs = ["<|im_end|>"];

    for chunk_idx in order.chunks(bs) {
        let refs: Vec<&str> = chunk_idx
            .iter()
            .map(|&i| formatted_prompts[i].as_str())
            .collect();
        let t0 = Instant::now();
        let batch_res = model
            .generate_greedy_batch(&refs, max_new_tokens, &QWEN3_STOP_IDS, &stop_seqs)
            .map_err(|e| anyhow::anyhow!("Qwen3 generate_greedy_batch: {e}"))?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        tel.calls += chunk_idx.len();
        tel.wall_ms += elapsed_ms;
        tel.decode_ms += elapsed_ms;
        for (&orig_idx, (text, gen_ids, p_len)) in chunk_idx.iter().zip(batch_res.into_iter()) {
            tel.prompt_tokens += p_len;
            tel.generated_tokens += gen_ids.len();
            out[orig_idx] = text;
        }
    }
    Ok((out, tel))
}

#[cfg(feature = "cuda")]
fn eval_qwen3_retention_batched(
    model: &mut ResidentQwen3Encoder,
    probes: &[RetentionProbe],
) -> Result<Vec<bool>> {
    let prompts: Vec<String> = probes
        .iter()
        .map(|p| format_qwen3_retention_chat(&p.prompt))
        .collect();
    let (raws, _) = generate_qwen3_batched_sorted(model, &prompts, 96, probes.len().max(1))?;
    Ok(raws
        .iter()
        .zip(probes.iter())
        .map(|(txt, p)| parse_llm_integer_answer(txt) == Some(p.expected_answer))
        .collect())
}

#[cfg(feature = "cuda")]
fn compile_h1b_goldens(
    tasks: &[H1BTask],
    vectors: &[(u64, u64)],
    rustc_bin: &str,
    compile_timeout: Duration,
    run_timeout: Duration,
    mem_mb: u64,
) -> Result<Vec<Vec<u64>>> {
    tasks
        .par_iter()
        .map(|task| {
            let sb = TempSandbox::new("a1h1bg")?;
            let mut vec_lit = String::from("const VECS: &[(u64, u64)] = &[\n");
            for &(a, b) in vectors {
                vec_lit.push_str(&format!("    ({a}u64, {b}u64),\n"));
            }
            vec_lit.push_str("];\n");
            let src = format!(
                "{}\n{vec_lit}\nfn main() {{\n    for &(a, b) in VECS {{\n        println!(\"{{}}\", solve(a, b));\n    }}\n}}\n",
                task.reference_solution
            );
            let src_p = sb.path.join("ref.rs");
            let bin_p = sb.path.join("ref_bin");
            fs::write(&src_p, src)?;
            let sp = src_p.to_string_lossy().into_owned();
            let bp = bin_p.to_string_lossy().into_owned();
            let c = run_sandboxed_process(
                rustc_bin,
                &["-O", "--edition=2021", &sp, "-o", &bp],
                &sb.path,
                None,
                compile_timeout,
                None,
            )?;
            if !c.success {
                bail!("H1-B ref {} compile failed: {}", task.task_id, c.stderr);
            }
            let r = run_sandboxed_process(&bp, &[], &sb.path, None, run_timeout, Some(mem_mb))?;
            if !r.success {
                bail!("H1-B ref {} run failed: {}", task.task_id, r.stderr);
            }
            let vals: Vec<u64> = r
                .stdout
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.trim().parse::<u64>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("parse H1-B golden outputs")?;
            if vals.len() != vectors.len() {
                bail!("H1-B ref {} output count mismatch", task.task_id);
            }
            Ok(vals)
        })
        .collect()
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn grade_h1_raw_outputs(
    raws: &[String],
    h1a: &[HumanEvalPlusTask],
    h1b: &[H1BTask],
    h1b_vecs: &[(u64, u64)],
    h1b_goldens: &[Vec<u64>],
    h1c: &[H1CTask],
    cfg: &Qwen3CompoundingA1Config,
    compile_timeout: Duration,
    run_timeout: Duration,
) -> Result<(Vec<bool>, usize, Vec<bool>, Vec<bool>)> {
    let n_a = h1a.len();
    let n_b = h1b.len();
    let n_c = h1c.len();

    let res_a: Vec<Result<(bool, bool)>> = (0..n_a)
        .into_par_iter()
        .map(|i| {
            let cand = extract_h1a_python_candidate(
                &raws[i],
                &h1a[i].prompt,
                &h1a[i].prompt_prefix,
                &h1a[i].entry_point,
            );
            let v = eval_h1a_candidate_python(
                &h1a[i],
                &cand,
                &cfg.python_bin,
                run_timeout,
                cfg.sandbox_mem_mb,
            )?;
            Ok((v.passed_all, v.base_passed))
        })
        .collect();
    let mut a_plus = Vec::with_capacity(n_a);
    let mut a_base = 0usize;
    for r in res_a {
        let (p, b) = r?;
        a_plus.push(p);
        if b {
            a_base += 1;
        }
    }

    let res_b: Vec<Result<bool>> = (0..n_b)
        .into_par_iter()
        .map(|i| {
            let cand = extract_rust_code_block(&raws[n_a + i]);
            let v = eval_h1b_candidate_rust(
                &h1b[i],
                &cand,
                h1b_vecs,
                &h1b_goldens[i],
                &cfg.rustc_bin,
                compile_timeout,
                run_timeout,
                cfg.sandbox_mem_mb,
            )?;
            Ok(v.passed)
        })
        .collect();
    let b_passed: Vec<bool> = res_b.into_iter().collect::<Result<Vec<_>>>()?;

    let res_c: Vec<Result<bool>> = (0..n_c)
        .into_par_iter()
        .map(|i| {
            let cand = extract_rust_code_block(&raws[n_a + n_b + i]);
            let v = eval_h1c_candidate_rust(
                &h1c[i],
                &cand,
                &cfg.rustc_bin,
                compile_timeout,
                run_timeout,
                cfg.sandbox_mem_mb,
            )?;
            Ok(v.passed)
        })
        .collect();
    let c_passed: Vec<bool> = res_c.into_iter().collect::<Result<Vec<_>>>()?;

    Ok((a_plus, a_base, b_passed, c_passed))
}

/// Public-only (zero hidden test peeking!) syntax/compile check on H1 drafts to measure
/// `Gen-0` Round-1 public-check repair delta.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn check_h1_public_compile_errors(
    raws: &[String],
    h1a: &[HumanEvalPlusTask],
    h1b: &[H1BTask],
    h1c: &[H1CTask],
    cfg: &Qwen3CompoundingA1Config,
    compile_timeout: Duration,
    run_timeout: Duration,
) -> Result<Vec<Option<String>>> {
    let n_a = h1a.len();
    let n_b = h1b.len();
    let n_c = h1c.len();
    let mut errs: Vec<Option<String>> = vec![None; n_a + n_b + n_c];

    let a_errs: Vec<Option<String>> = (0..n_a)
        .into_par_iter()
        .map(|i| {
            let cand = extract_h1a_python_candidate(
                &raws[i],
                &h1a[i].prompt,
                &h1a[i].prompt_prefix,
                &h1a[i].entry_point,
            );
            let sb = TempSandbox::new("a1puba").ok()?;
            let f = sb.path.join("cand.py");
            fs::write(&f, &cand).ok()?;
            let fs_s = f.to_string_lossy().into_owned();
            let out = run_sandboxed_process(
                &cfg.python_bin,
                &["-m", "py_compile", &fs_s],
                &sb.path,
                None,
                run_timeout,
                None,
            )
            .ok()?;
            if out.success {
                None
            } else {
                Some(truncate_err(&out.stderr, 400))
            }
        })
        .collect();
    for (i, e) in a_errs.into_iter().enumerate() {
        errs[i] = e;
    }

    let b_errs: Vec<Option<String>> = (0..n_b)
        .into_par_iter()
        .map(|i| {
            let cand = extract_rust_code_block(&raws[n_a + i]);
            let sb = TempSandbox::new("a1pubb").ok()?;
            let f = sb.path.join("lib.rs");
            let o = sb.path.join("lib.rlib");
            fs::write(&f, &cand).ok()?;
            let fs_s = f.to_string_lossy().into_owned();
            let os_s = o.to_string_lossy().into_owned();
            let out = run_sandboxed_process(
                &cfg.rustc_bin,
                &["--crate-type=lib", "--edition=2021", &fs_s, "-o", &os_s],
                &sb.path,
                None,
                compile_timeout,
                None,
            )
            .ok()?;
            if out.success {
                None
            } else {
                Some(truncate_err(&out.stderr, 400))
            }
        })
        .collect();
    for (i, e) in b_errs.into_iter().enumerate() {
        errs[n_a + i] = e;
    }

    let c_errs: Vec<Option<String>> = (0..n_c)
        .into_par_iter()
        .map(|i| {
            let cand = extract_rust_code_block(&raws[n_a + n_b + i]);
            let sb = TempSandbox::new("a1pubc").ok()?;
            fs::write(
                sb.path.join(format!("{}.rs", h1c[i].support_mod)),
                &h1c[i].support_source,
            )
            .ok()?;
            fs::write(sb.path.join(format!("{}.rs", h1c[i].target_mod)), &cand).ok()?;
            let lib = sb.path.join("lib.rs");
            let out_lib = sb.path.join("lib.rlib");
            fs::write(
                &lib,
                format!(
                    "pub mod {};\npub mod {};\n",
                    h1c[i].support_mod, h1c[i].target_mod
                ),
            )
            .ok()?;
            let lp = lib.to_string_lossy().into_owned();
            let op = out_lib.to_string_lossy().into_owned();
            let out = run_sandboxed_process(
                &cfg.rustc_bin,
                &["--crate-type=lib", "--edition=2021", &lp, "-o", &op],
                &sb.path,
                None,
                compile_timeout,
                None,
            )
            .ok()?;
            if out.success {
                None
            } else {
                Some(truncate_err(&out.stderr, 400))
            }
        })
        .collect();
    for (i, e) in c_errs.into_iter().enumerate() {
        errs[n_a + n_b + i] = e;
    }

    Ok(errs)
}

#[cfg(feature = "cuda")]
#[derive(Clone)]
struct ArmEvalResult {
    name: &'static str,
    optimizer_updates: usize,
    a_plus: Vec<bool>,
    a_base_passed: usize,
    b_passed: Vec<bool>,
    c_passed: Vec<bool>,
    ret_passed: Vec<bool>,
    dev_val_nll: f64,
    telemetry: ModelTelemetry,
    arm_gpu_secs: f64,
    extra: Value,
}

#[cfg(feature = "cuda")]
impl ArmEvalResult {
    fn combined(&self) -> Vec<bool> {
        self.a_plus
            .iter()
            .chain(self.b_passed.iter())
            .chain(self.c_passed.iter())
            .copied()
            .collect()
    }

    fn combined_passed(&self) -> usize {
        self.a_plus.iter().filter(|&&x| x).count()
            + self.b_passed.iter().filter(|&&x| x).count()
            + self.c_passed.iter().filter(|&&x| x).count()
    }

    fn ret_count(&self) -> usize {
        self.ret_passed.iter().filter(|&&x| x).count()
    }

    fn summary_json(&self) -> Value {
        let pa = self.a_plus.iter().filter(|&&x| x).count();
        let pb = self.b_passed.iter().filter(|&&x| x).count();
        let pc = self.c_passed.iter().filter(|&&x| x).count();
        let tot = self.a_plus.len() + self.b_passed.len() + self.c_passed.len();
        let ptot = pa + pb + pc;
        let ret_p = self.ret_count();
        let ret_t = self.ret_passed.len();
        json!({
            "arm": self.name,
            "optimizer_updates": self.optimizer_updates,
            "h1_a_base_passed": self.a_base_passed,
            "h1_a_plus_passed": pa,
            "h1_a_total": self.a_plus.len(),
            "h1_a_pass_rate": pa as f64 / self.a_plus.len().max(1) as f64,
            "h1_b_passed": pb,
            "h1_b_total": self.b_passed.len(),
            "h1_b_pass_rate": pb as f64 / self.b_passed.len().max(1) as f64,
            "h1_c_passed": pc,
            "h1_c_total": self.c_passed.len(),
            "h1_c_pass_rate": pc as f64 / self.c_passed.len().max(1) as f64,
            "combined_passed": ptot,
            "combined_total": tot,
            "combined_pass_rate": ptot as f64 / tot.max(1) as f64,
            "retention_anchor_passed": ret_p,
            "retention_anchor_total": ret_t,
            "dev_val_nll": self.dev_val_nll,
            "arm_gpu_secs": self.arm_gpu_secs,
            "telemetry": self.telemetry,
            "details": self.extra,
        })
    }
}

#[cfg(feature = "cuda")]
struct HarvestOutput {
    pass1_flags: Vec<bool>,
    final_pass_flags: Vec<bool>,
    pass1_passed: usize,
    r1_attempted: usize,
    r1_repaired: usize,
    lint_rejected_pass1: usize,
    lint_rejected_r1: usize,
    direct_pairs: Vec<(String, String)>,
    repair_pairs: Vec<(String, String)>,
    harvest_gpu_secs: f64,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn harvest_forge_tasks_with_r1_repair(
    model: &mut ResidentQwen3Encoder,
    tasks: &[ForgeExample],
    cfg: &Qwen3CompoundingA1Config,
    compile_timeout: Duration,
    run_timeout: Duration,
    label: &str,
) -> Result<HarvestOutput> {
    let t0 = Instant::now();
    let pass1_prompts: Vec<String> = tasks
        .iter()
        .map(|ex| format_qwen3_code_chat(&ex.user_prompt))
        .collect();
    let (pass1_raws, _) = generate_qwen3_batched_sorted(
        model,
        &pass1_prompts,
        cfg.forge_max_new_tokens,
        cfg.qwen3_batch_size,
    )?;

    let p1_checks: Vec<Result<ForgeCheckResult>> = tasks
        .par_iter()
        .zip(pass1_raws.par_iter())
        .map(|(ex, raw)| {
            verify_forge_candidate(
                ex,
                raw,
                &cfg.python_bin,
                &cfg.rustc_bin,
                compile_timeout,
                run_timeout,
                cfg.sandbox_mem_mb,
            )
        })
        .collect();
    let p1_checks: Vec<ForgeCheckResult> = p1_checks.into_iter().collect::<Result<Vec<_>>>()?;

    let mut pass1_flags = vec![false; tasks.len()];
    let mut final_pass_flags = vec![false; tasks.len()];
    let mut direct_pairs = Vec::new();
    let mut repair_pairs = Vec::new();
    let mut failed_indices = Vec::new();
    let mut repair_prompts_raw = Vec::new();
    let mut repair_prompts_chat = Vec::new();
    let mut lint_rejected_pass1 = 0usize;

    for (i, chk) in p1_checks.iter().enumerate() {
        if !chk.lint_clean {
            lint_rejected_pass1 += 1;
        }
        if chk.passed && chk.lint_clean {
            pass1_flags[i] = true;
            final_pass_flags[i] = true;
            direct_pairs.push((
                format_qwen3_code_chat(&tasks[i].user_prompt),
                format_verified_completion(&tasks[i], &chk.extracted_code),
            ));
        } else {
            let rp = build_forge_repair_prompt(&tasks[i], &chk.extracted_code, &chk.error_summary);
            failed_indices.push(i);
            repair_prompts_chat.push(format_qwen3_code_chat(&rp));
            repair_prompts_raw.push(rp);
        }
    }
    let pass1_passed = pass1_flags.iter().filter(|&&b| b).count();

    // Round-1 counterexample repair on Pass@1 failures
    let r1_attempted = failed_indices.len();
    let mut r1_repaired = 0usize;
    let mut lint_rejected_r1 = 0usize;
    if !failed_indices.is_empty() {
        let (r1_raws, _) = generate_qwen3_batched_sorted(
            model,
            &repair_prompts_chat,
            cfg.forge_max_new_tokens,
            cfg.qwen3_batch_size,
        )?;
        let r1_checks: Vec<Result<ForgeCheckResult>> = failed_indices
            .par_iter()
            .zip(r1_raws.par_iter())
            .map(|(&idx, raw)| {
                verify_forge_candidate(
                    &tasks[idx],
                    raw,
                    &cfg.python_bin,
                    &cfg.rustc_bin,
                    compile_timeout,
                    run_timeout,
                    cfg.sandbox_mem_mb,
                )
            })
            .collect();
        let r1_checks: Vec<ForgeCheckResult> = r1_checks.into_iter().collect::<Result<Vec<_>>>()?;

        for (fi_pos, chk) in r1_checks.iter().enumerate() {
            let task_idx = failed_indices[fi_pos];
            if !chk.lint_clean {
                lint_rejected_r1 += 1;
            }
            if chk.passed && chk.lint_clean {
                final_pass_flags[task_idx] = true;
                r1_repaired += 1;
                let comp = format_verified_completion(&tasks[task_idx], &chk.extracted_code);
                // Distill verified repair into BOTH direct Pass@1 AND counterexample repair!
                direct_pairs.push((
                    format_qwen3_code_chat(&tasks[task_idx].user_prompt),
                    comp.clone(),
                ));
                repair_pairs.push((repair_prompts_chat[fi_pos].clone(), comp));
            }
        }
    }

    let harvest_gpu_secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-a1] Harvest `{label}`: Pass@1={pass1_passed}/{}, R1_repaired=+{r1_repaired}/{r1_attempted} (final={}/{}), lint_rej=({lint_rejected_pass1},{lint_rejected_r1}), pairs=(direct={}, repair={}), gpu={harvest_gpu_secs:.1}s",
        tasks.len(),
        final_pass_flags.iter().filter(|&&b| b).count(),
        tasks.len(),
        direct_pairs.len(),
        repair_pairs.len(),
    );
    Ok(HarvestOutput {
        pass1_flags,
        final_pass_flags,
        pass1_passed,
        r1_attempted,
        r1_repaired,
        lint_rejected_pass1,
        lint_rejected_r1,
        direct_pairs,
        repair_pairs,
        harvest_gpu_secs,
    })
}

/// Mix coding `(chat_prompt, completion)` pairs with exact `20%` Retention Anchor replay examples.
#[cfg(feature = "cuda")]
fn build_training_samples_with_20pct_retention(
    model: &ResidentQwen3Encoder,
    coding_pairs: &[(String, String)],
    retention_replay: &[ForgeExample],
    max_seq_len: usize,
) -> (Vec<TrainingSample>, usize, usize) {
    let mut coding_samples = Vec::new();
    for (p, c) in coding_pairs {
        if let Some(ts) = build_qwen3_training_sample(model, p, c, max_seq_len) {
            coding_samples.push(ts);
        }
    }
    let mut ret_pool = Vec::new();
    for ex in retention_replay {
        let p = format_qwen3_retention_chat(&ex.user_prompt);
        if let Some(ts) = build_qwen3_training_sample(model, &p, &ex.target_completion, max_seq_len)
        {
            ret_pool.push(ts);
        }
    }
    let n_code = coding_samples.len();
    // Exact 20% retention replay: n_ret / (n_code + n_ret) = 0.20 -> n_ret = round(n_code / 4)
    let target_ret = if n_code == 0 || ret_pool.is_empty() {
        0
    } else {
        (n_code + 2) / 4
    };
    let mut out = Vec::with_capacity(n_code + target_ret);
    out.extend(coding_samples);
    for i in 0..target_ret {
        out.push(ret_pool[i % ret_pool.len()].clone());
    }
    (out, n_code, target_ret)
}

#[cfg(feature = "cuda")]
fn run_live_gpu(cfg: &Qwen3CompoundingA1Config) -> Result<Value> {
    let t_wall = Instant::now();
    let qwen3_dir = cfg
        .qwen3_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU run"))?;
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    // 0. Load Sealed H1 N=88 + 12-task Retention Anchor + 3-Way Zero-Overlap Forge Partition
    let (manifest, manifest_sha256, h1a) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let h1b = build_h1b_tasks();
    let h1b_vecs = build_h1b_edge_vectors();
    let h1b_goldens = compile_h1b_goldens(
        &h1b,
        &h1b_vecs,
        &cfg.rustc_bin,
        compile_timeout,
        timeout,
        cfg.sandbox_mem_mb,
    )?;
    let h1c = build_h1c_tasks();
    let eval_ret = build_eval_retention_probes();

    let part = build_three_way_forge_partition(cfg.forge_half_size)?;
    let hygiene = verify_three_way_zero_overlap(&part, &h1a, &h1b, &h1c, &eval_ret)?;

    let all_h1_prompts_raw: Vec<String> = h1a
        .iter()
        .map(|t| build_h1a_python_prompt(&t.prompt))
        .chain(h1b.iter().map(|t| build_h1b_rust_prompt(&t.prompt)))
        .chain(h1c.iter().map(|t| {
            build_h1c_swe_prompt(
                &t.support_mod,
                &t.support_source,
                &t.target_mod,
                &t.buggy_target_source,
                &t.bug_report,
            )
        }))
        .collect();
    let all_h1_prompts_chat: Vec<String> = all_h1_prompts_raw
        .iter()
        .map(|p| format_qwen3_code_chat(p))
        .collect();

    // Load Live 36-Layer Qwen3-8B on CUDA GB10
    let t_gpu = Instant::now();
    let mode = if cfg.require_cuda {
        BackendMode::Cuda
    } else {
        BackendMode::Auto
    };
    let engine = SwarmGpuEngine::new(mode).map_err(|e| anyhow::anyhow!("CUDA init: {e}"))?;
    if cfg.require_cuda && !engine.is_cuda() {
        bail!("--require-cuda specified but CUDA unavailable");
    }
    let device_name = engine.device_name().to_string();
    eprintln!("[wave-a1] Loading live 36L Qwen3-8B BF16 on {device_name}...");
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, qwen3_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
    model
        .load_lm_head(qwen3_dir)
        .map_err(|e| anyhow::anyhow!("load Qwen3-8B lm_head: {e}"))?;
    let num_layers = model.num_layers();
    if num_layers < 36 {
        bail!("Expected 36-layer Qwen3-8B, got {num_layers} layers");
    }
    let layer_start = 24usize;
    let layer_end = num_layers - 1; // 35
    let base_snap = model
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot Qwen3 base upper weights: {e}"))?;
    eprintln!(
        "[wave-a1] Qwen3-8B loaded & L{layer_start}..=L{layer_end} snapshotted in {:.1}s",
        t_gpu.elapsed().as_secs_f64()
    );

    // Pre-build DEV-VAL & Anchor SVD samples (strictly disjoint from Forge-A, Forge-B, H1!)
    let mut dev_val_samples = Vec::new();
    for ex in &part.dev_val {
        let p = format_qwen3_code_chat(&ex.user_prompt);
        if let Some(ts) =
            build_qwen3_training_sample(&model, &p, &ex.target_completion, cfg.max_train_seq_len)
        {
            dev_val_samples.push(ts);
        }
    }
    let dev_val_cached: Vec<Qwen3CachedPrefixSample> =
        cache_qwen3_prefix_samples(&mut model, &dev_val_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache dev_val prefix: {e}"))?;
    let base_dev_val_nll =
        eval_qwen3_cached_samples_nll(&model, &dev_val_cached, layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("eval base dev_val NLL: {e}"))?;

    // Retention Anchor SVD basis via rsi_compiler::linalg::svd_thin_f64
    let mut anchor_samples = Vec::new();
    for ex in &part.retention_replay {
        let p = format_qwen3_retention_chat(&ex.user_prompt);
        if let Some(ts) =
            build_qwen3_training_sample(&model, &p, &ex.target_completion, cfg.max_train_seq_len)
        {
            anchor_samples.push(ts);
        }
    }
    // Helper: capture fresh Retention Anchor SVD basis on the model's current weights
    let d_dim = model.config.d_model;
    let q_dim = model.config.num_heads * model.config.head_dim;
    let inter_dim = model.config.intermediate_dim;
    let num_upper = layer_end - layer_start + 1;
    let capture_anchor_basis = |model: &mut ResidentQwen3Encoder| -> Result<(Qwen3AnchorNullspaceBasis, f64)> {
        let t_svd = Instant::now();
        let anchor_caps =
            capture_qwen3_anchor_activations(model, &anchor_samples, layer_start, layer_end, 160)
                .map_err(|e| anyhow::anyhow!("capture Qwen3 anchor activations: {e}"))?;
        let o_proj_bases: Vec<SubspaceBasisF64> = (0..num_upper)
            .into_par_iter()
            .map(|rel| {
                build_svd_basis_with_rsi_compiler(
                    &anchor_caps.o_proj_inputs[rel],
                    q_dim,
                    cfg.anchor_rank_d,
                    0.99,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mlp_in_bases: Vec<SubspaceBasisF64> = (0..num_upper)
            .into_par_iter()
            .map(|rel| {
                build_svd_basis_with_rsi_compiler(
                    &anchor_caps.mlp_in_inputs[rel],
                    d_dim,
                    cfg.anchor_rank_d,
                    0.99,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let down_proj_bases: Vec<SubspaceBasisF64> = (0..num_upper)
            .into_par_iter()
            .map(|rel| {
                build_svd_basis_with_rsi_compiler(
                    &anchor_caps.down_proj_inputs[rel],
                    inter_dim,
                    cfg.anchor_rank_inter,
                    0.99,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let lm_head_basis = build_svd_basis_with_rsi_compiler(
            &anchor_caps.lm_head_inputs,
            d_dim,
            cfg.anchor_rank_d,
            0.99,
        )?;
        let basis = Qwen3AnchorNullspaceBasis::from_external_bases(
            layer_start,
            layer_end,
            o_proj_bases,
            mlp_in_bases,
            down_proj_bases,
            lm_head_basis,
            anchor_caps.lm_head_inputs.len(),
        );
        Ok((basis, t_svd.elapsed().as_secs_f64()))
    };
    let (anchor_basis, svd_wall_secs) = capture_anchor_basis(&mut model)?;
    eprintln!(
        "[wave-a1] Qwen3 Gen-0 Anchor SVD basis built in {:.1}s (tokens={}, lm_rank={}, L24 o_rank={}, down_rank={}) | cum_gpu={:.1}s",
        svd_wall_secs,
        anchor_basis.anchor_tokens_captured,
        anchor_basis.lm_head_basis.rank(),
        anchor_basis.o_proj_bases[0].rank(),
        anchor_basis.down_proj_bases[0].rank(),
        t_gpu.elapsed().as_secs_f64(),
    );

    // Birth-drift probe sequences (verified 0.0 exact diff at scale=0.0)
    let probe_seqs: Vec<Vec<u32>> = [
        format_qwen3_retention_chat(&eval_ret[0].prompt),
        format_qwen3_retention_chat(&eval_ret[1].prompt),
        all_h1_prompts_chat[0].clone(),
    ]
    .iter()
    .map(|p| model.tokenizer().encode_with_special(p))
    .collect();
    let base_probe_logits: Vec<Vec<f32>> = probe_seqs
        .iter()
        .map(|ids| {
            model
                .forward_last_logits(ids)
                .map_err(|e| anyhow::anyhow!("probe logits: {e}"))
        })
        .collect::<Result<Vec<_>>>()?;

    // Helper: Evaluate current live Qwen3 weights on Sealed H1 N=88 + 12-task Retention Anchor
    let eval_current_arm = |model: &mut ResidentQwen3Encoder,
                            name: &'static str,
                            optimizer_updates: usize,
                            extra: Value|
     -> Result<(ArmEvalResult, Vec<String>)> {
        let t_arm = Instant::now();
        let ret_passed = eval_qwen3_retention_batched(model, &eval_ret)?;
        let dev_val_nll =
            eval_qwen3_cached_samples_nll(model, &dev_val_cached, layer_start, layer_end)
                .map_err(|e| anyhow::anyhow!("eval arm dev_val NLL: {e}"))?;
        let (raws, tel) = generate_qwen3_batched_sorted(
            model,
            &all_h1_prompts_chat,
            cfg.h1_max_new_tokens,
            cfg.qwen3_batch_size,
        )?;
        let arm_gpu_secs = t_arm.elapsed().as_secs_f64();
        let (a_plus, a_base_passed, b_passed, c_passed) = grade_h1_raw_outputs(
            &raws,
            &h1a,
            &h1b,
            &h1b_vecs,
            &h1b_goldens,
            &h1c,
            cfg,
            compile_timeout,
            timeout,
        )?;
        let ptot = a_plus.iter().filter(|&&x| x).count()
            + b_passed.iter().filter(|&&x| x).count()
            + c_passed.iter().filter(|&&x| x).count();
        eprintln!(
            "[wave-a1] Arm `{name}`: combined={ptot}/88 (H1-A={}/48 [base {a_base_passed}], H1-B={}/24, H1-C={}/16), ret={}/12, dev_val_nll={dev_val_nll:.4}, arm_gpu={arm_gpu_secs:.1}s, cum_gpu={:.1}s",
            a_plus.iter().filter(|&&x| x).count(),
            b_passed.iter().filter(|&&x| x).count(),
            c_passed.iter().filter(|&&x| x).count(),
            ret_passed.iter().filter(|&&x| x).count(),
            t_gpu.elapsed().as_secs_f64(),
        );
        Ok((
            ArmEvalResult {
                name,
                optimizer_updates,
                a_plus,
                a_base_passed,
                b_passed,
                c_passed,
                ret_passed,
                dev_val_nll,
                telemetry: tel,
                arm_gpu_secs,
                extra,
            },
            raws,
        ))
    };

    // =========================================================================
    // STAGE 1: Freeze Gen-0 Baseline (H1 N=88 + 12 Retention + Public R1 Delta)
    // =========================================================================
    eprintln!("[wave-a1] === STAGE 1: Freeze Gen-0 Baseline on Sealed H1 N=88 + 12 Retention ===");
    let (arm_gen0, gen0_h1_raws) = eval_current_arm(
        &mut model,
        ARM_A1_GEN0,
        0,
        json!({ "description": "Frozen 36L Qwen3-8B Gen-0 baseline" }),
    )?;

    // Measure Round-1 public-only (syntax/compile) repair delta on Gen-0 H1 failures (0 hidden peeking!)
    let t_r1_probe = Instant::now();
    let pub_errs = check_h1_public_compile_errors(
        &gen0_h1_raws,
        &h1a,
        &h1b,
        &h1c,
        cfg,
        compile_timeout,
        timeout,
    )?;
    let r1_indices: Vec<usize> = pub_errs
        .iter()
        .enumerate()
        .filter_map(|(i, e)| e.as_ref().map(|_| i))
        .take(12)
        .collect();
    let mut gen0_r1_raws = gen0_h1_raws.clone();
    if !r1_indices.is_empty() {
        let r1_prompts: Vec<String> = r1_indices
            .iter()
            .map(|&idx| {
                let lang = if idx < h1a.len() { "python" } else { "rust" };
                let err = pub_errs[idx].as_deref().unwrap_or("compile error");
                format_qwen3_code_chat(&format!(
                    "{}\n\nYour previous draft had a public syntax/compile error:\n```{lang}\n{}\n```\n\nError:\n```\n{err}\n```\n\nFix the error and output ONLY the complete corrected code inside a single ```{lang} ... ``` block.",
                    all_h1_prompts_raw[idx],
                    truncate_err(&gen0_h1_raws[idx], 900),
                ))
            })
            .collect();
        let (fixed_raws, _) = generate_qwen3_batched_sorted(
            &mut model,
            &r1_prompts,
            cfg.h1_max_new_tokens,
            cfg.qwen3_batch_size,
        )?;
        for (&idx, fixed) in r1_indices.iter().zip(fixed_raws.into_iter()) {
            gen0_r1_raws[idx] = fixed;
        }
    }
    let (r1_a, _, r1_b, r1_c) = grade_h1_raw_outputs(
        &gen0_r1_raws,
        &h1a,
        &h1b,
        &h1b_vecs,
        &h1b_goldens,
        &h1c,
        cfg,
        compile_timeout,
        timeout,
    )?;
    let r1_passed_total = r1_a.iter().filter(|&&x| x).count()
        + r1_b.iter().filter(|&&x| x).count()
        + r1_c.iter().filter(|&&x| x).count();
    let gen0_r1_delta = (r1_passed_total as isize) - (arm_gen0.combined_passed() as isize);
    let gen0_r1_probe_secs = t_r1_probe.elapsed().as_secs_f64();
    eprintln!(
        "[wave-a1] Stage 1 Gen-0 Public-Only R1 Repair Probe: attempted={}, combined {} -> {} (delta={gen0_r1_delta:+}), gpu={gen0_r1_probe_secs:.1}s",
        r1_indices.len(),
        arm_gen0.combined_passed(),
        r1_passed_total
    );

    // =========================================================================
    // STAGE 2: Harvest Forge-A (+ Frozen Gen-0 Forge-B Diagnostic Probe)
    // =========================================================================
    eprintln!(
        "[wave-a1] === STAGE 2: Harvest Forge-A (N={}) with Gen-0 + R1 Repair ===",
        part.forge_a.len()
    );
    let forge_a_harvest = harvest_forge_tasks_with_r1_repair(
        &mut model,
        &part.forge_a,
        cfg,
        compile_timeout,
        timeout,
        "forge_a_gen0",
    )?;

    // Frozen Gen-0 Pass@1 baseline probe on Forge-B (ZERO Forge-B data enters Gen-1!)
    // Allows exact paired Gen-1 vs Gen-0 unlock measurement on Forge-B in Stage 4!
    let t_fb_gen0 = Instant::now();
    let forge_b_p1_prompts: Vec<String> = part
        .forge_b
        .iter()
        .map(|ex| format_qwen3_code_chat(&ex.user_prompt))
        .collect();
    let (fb_gen0_raws, _) = generate_qwen3_batched_sorted(
        &mut model,
        &forge_b_p1_prompts,
        cfg.forge_max_new_tokens,
        cfg.qwen3_batch_size,
    )?;
    let fb_gen0_checks: Vec<ForgeCheckResult> = part
        .forge_b
        .par_iter()
        .zip(fb_gen0_raws.par_iter())
        .map(|(ex, raw)| {
            verify_forge_candidate(
                ex,
                raw,
                &cfg.python_bin,
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let gen0_forge_b_pass1: Vec<bool> = fb_gen0_checks
        .iter()
        .map(|c| c.passed && c.lint_clean)
        .collect();
    let gen0_forge_b_pass1_count = gen0_forge_b_pass1.iter().filter(|&&b| b).count();
    let gen0_fb_probe_secs = t_fb_gen0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-a1] Frozen Gen-0 Forge-B diagnostic Pass@1: {gen0_forge_b_pass1_count}/{} (gpu={gen0_fb_probe_secs:.1}s, cum_gpu={:.1}s)",
        part.forge_b.len(),
        t_gpu.elapsed().as_secs_f64(),
    );

    // Assemble Forge-A training corpus: self-verified direct + repair pairs + 20% Retention Replay
    let mut forge_a_pairs = forge_a_harvest.direct_pairs.clone();
    forge_a_pairs.extend(forge_a_harvest.repair_pairs.clone());
    let (forge_a_samples, forge_a_code_n, forge_a_ret_n) =
        build_training_samples_with_20pct_retention(
            &model,
            &forge_a_pairs,
            &part.retention_replay,
            cfg.max_train_seq_len,
        );
    if forge_a_samples.is_empty() {
        bail!("Forge-A harvest produced 0 valid training samples");
    }
    let forge_a_cached = cache_qwen3_prefix_samples(&mut model, &forge_a_samples, layer_start)
        .map_err(|e| anyhow::anyhow!("cache forge_a prefix: {e}"))?;

    // =========================================================================
    // STAGE 3: Gen-1 Dual-Track Shootout (0-upd Algebraic vs. Nullproj LoRA)
    // =========================================================================
    eprintln!(
        "[wave-a1] === STAGE 3: Gen-1 Dual-Track Shootout (Forge-A: {forge_a_code_n} coding + {forge_a_ret_n} retention = {} seqs) ===",
        forge_a_cached.len()
    );

    // Track 3A: Engine A (`qwen3_gen1_algebraic_0upd`, optimizer_updates = 0!)
    let t_alg = Instant::now();
    let alg_cfg = Qwen3DeepAlgebraicConfig {
        layer_start,
        layer_end,
        max_vjp_tokens: cfg.max_vjp_tokens,
        ridge_lambda_scale: 0.5,
        scale_candidates: vec![0.03, 0.10, 0.30],
        edit_o_proj: true,
        edit_gate_proj: true,
        edit_up_proj: true,
        edit_down_proj: true,
        edit_lm_head: true,
        max_delta_norm_ratio: 0.05,
    };
    let gen1_alg_rep = compile_qwen3_deep_algebraic_weights(
        &mut model,
        &forge_a_cached,
        &dev_val_cached,
        &anchor_basis,
        &alg_cfg,
    )
    .map_err(|e| anyhow::anyhow!("Gen-1 Engine A compile: {e}"))?;
    let gen1_alg_compile_secs = t_alg.elapsed().as_secs_f64();
    eprintln!(
        "[wave-a1] Stage 3A Engine A (0-upd): scale={:.4}, dev_val_nll {:.4} -> {:.4}, frob={:.4}, leak={:.2e}, compile={gen1_alg_compile_secs:.1}s",
        gen1_alg_rep.selected_scale,
        gen1_alg_rep.base_dev_val_nll,
        gen1_alg_rep.compiled_dev_val_nll,
        gen1_alg_rep.total_bf16_delta_frob,
        gen1_alg_rep.max_f64_nullspace_leakage,
    );
    if gen1_alg_rep.optimizer_updates != 0 {
        bail!("Engine A invariant violated: optimizer_updates != 0");
    }
    if gen1_alg_rep.max_f64_nullspace_leakage >= 1e-12 {
        bail!(
            "Engine A nullspace leakage {} >= 1e-12",
            gen1_alg_rep.max_f64_nullspace_leakage
        );
    }
    let gen1_alg_snap = model
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snap gen1_alg: {e}"))?;
    let (arm_gen1_alg, _) = eval_current_arm(
        &mut model,
        ARM_A1_GEN1_ALG,
        0,
        json!({
            "compile_secs": gen1_alg_compile_secs,
            "algebraic_report": gen1_alg_rep,
        }),
    )?;

    // Track 3B: Engine B (`qwen3_gen1_rust_lora_nullproj`, rank-16 LoRA + P_null!)
    model
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base_snap before Gen-1 LoRA: {e}"))?;
    let t_lora1 = Instant::now();
    let lora1_cfg = Qwen3DeepLoraConfig {
        layer_start,
        layer_end,
        rank: cfg.lora_rank,
        alpha: cfg.lora_alpha,
        lr: cfg.lora_lr,
        min_lr: cfg.lora_min_lr,
        max_steps: cfg.lora_gen1_steps,
        grad_accum_steps: cfg.lora_grad_accum,
        seed: cfg.seed,
        ..Default::default()
    };
    let (gen1_lora_adapters, gen1_lora_train_rep) =
        train_qwen3_deep_lora_rust_cuda(&model, &forge_a_cached, &dev_val_cached, &lora1_cfg)
            .map_err(|e| anyhow::anyhow!("Gen-1 Engine B train: {e}"))?;
    let gen1_lora_train_secs = t_lora1.elapsed().as_secs_f64();

    // Verify exact 0.0 birth drift at merge_scale = 0.0!
    let zero_merge =
        merge_qwen3_lora_into_model(&mut model, &gen1_lora_adapters, Some(&anchor_basis), 0.0)
            .map_err(|e| anyhow::anyhow!("scale=0 birth check: {e}"))?;
    let birth_probe_logits: Vec<Vec<f32>> = probe_seqs
        .iter()
        .map(|ids| {
            model
                .forward_last_logits(ids)
                .map_err(|e| anyhow::anyhow!("birth probe logits: {e}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let birth_max_abs_logit_diff: f32 = base_probe_logits
        .iter()
        .zip(birth_probe_logits.iter())
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0_f32, f32::max);
    if birth_max_abs_logit_diff != 0.0 || zero_merge.total_bf16_delta_frob != 0.0 {
        bail!(
            "Exact 0.0 birth drift check failed: logit_diff={birth_max_abs_logit_diff}, frob={}",
            zero_merge.total_bf16_delta_frob
        );
    }

    // Nullspace-projected merge W_0 + scale * B (A P_null)
    let gen1_lora_merge_rep =
        merge_qwen3_lora_into_model(&mut model, &gen1_lora_adapters, Some(&anchor_basis), 1.0)
            .map_err(|e| anyhow::anyhow!("Gen-1 LoRA nullproj merge: {e}"))?;
    eprintln!(
        "[wave-a1] Stage 3B Engine B (LoRA nullproj): train_nll {:.4} -> {:.4}, pre_merge_dev_val {:.4} -> {:.4}, frob={:.4}, leak={:.2e}, train={gen1_lora_train_secs:.1}s",
        gen1_lora_train_rep.initial_train_nll,
        gen1_lora_train_rep.final_train_nll,
        gen1_lora_train_rep.initial_dev_val_nll,
        gen1_lora_train_rep.final_dev_val_nll,
        gen1_lora_merge_rep.total_bf16_delta_frob,
        gen1_lora_merge_rep.max_f64_nullspace_leakage,
    );
    if gen1_lora_merge_rep.max_f64_nullspace_leakage >= 1e-12 {
        bail!(
            "Gen-1 Engine B nullspace leakage {} >= 1e-12",
            gen1_lora_merge_rep.max_f64_nullspace_leakage
        );
    }
    let gen1_lora_snap = model
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snap gen1_lora: {e}"))?;
    let (arm_gen1_lora, _) = eval_current_arm(
        &mut model,
        ARM_A1_GEN1_LORA,
        gen1_lora_train_rep.optimizer_updates,
        json!({
            "train_secs": gen1_lora_train_secs,
            "train_report": gen1_lora_train_rep,
            "merge_report": gen1_lora_merge_rep,
            "birth_max_abs_logit_diff_at_scale_zero": birth_max_abs_logit_diff,
        }),
    )?;

    // Select Gen-1 winner STRICTLY on DEV-VAL NLL (zero H1 peeking!)
    let gen1_winner_is_lora = arm_gen1_lora.dev_val_nll < arm_gen1_alg.dev_val_nll;
    let gen1_winner_name = if gen1_winner_is_lora {
        ARM_A1_GEN1_LORA
    } else {
        ARM_A1_GEN1_ALG
    };
    let gen1_winner_snap = if gen1_winner_is_lora {
        drop(gen1_alg_snap);
        gen1_lora_snap
    } else {
        drop(gen1_lora_snap);
        gen1_alg_snap
    };
    model
        .restore_upper_weights(&gen1_winner_snap)
        .map_err(|e| anyhow::anyhow!("load Gen-1 winner: {e}"))?;
    eprintln!(
        "[wave-a1] Stage 3 Gen-1 DEV-VAL Winner: `{gen1_winner_name}` (alg_nll={:.4}, lora_nll={:.4}) | cum_gpu={:.1}s",
        arm_gen1_alg.dev_val_nll,
        arm_gen1_lora.dev_val_nll,
        t_gpu.elapsed().as_secs_f64(),
    );

    // =========================================================================
    // STAGE 4: Re-Harvest Forge-B + Unsolved Forge-A using Qwen3-Gen1
    // =========================================================================
    let unsolved_forge_a_indices: Vec<usize> = forge_a_harvest
        .final_pass_flags
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| if !ok { Some(i) } else { None })
        .collect();
    let unsolved_forge_a_tasks: Vec<ForgeExample> = unsolved_forge_a_indices
        .iter()
        .map(|&i| part.forge_a[i].clone())
        .collect();
    eprintln!(
        "[wave-a1] === STAGE 4: Re-Harvest Forge-B (N={}) + Unsolved Forge-A (N={}) with `{gen1_winner_name}` ===",
        part.forge_b.len(),
        unsolved_forge_a_tasks.len(),
    );

    let forge_b_gen1_harvest = harvest_forge_tasks_with_r1_repair(
        &mut model,
        &part.forge_b,
        cfg,
        compile_timeout,
        timeout,
        "forge_b_gen1",
    )?;
    let unsolved_a_gen1_harvest = if !unsolved_forge_a_tasks.is_empty() {
        Some(harvest_forge_tasks_with_r1_repair(
            &mut model,
            &unsolved_forge_a_tasks,
            cfg,
            compile_timeout,
            timeout,
            "unsolved_forge_a_gen1",
        )?)
    } else {
        None
    };

    // Exact unlock accounting!
    let gen1_unlocked_unsolved_forge_a = unsolved_a_gen1_harvest
        .as_ref()
        .map_or(0, |h| h.final_pass_flags.iter().filter(|&&b| b).count());
    let gen1_unlocked_forge_b_pass1_over_gen0: usize = forge_b_gen1_harvest
        .pass1_flags
        .iter()
        .zip(gen0_forge_b_pass1.iter())
        .filter(|&(&g1, &g0)| g1 && !g0)
        .count();
    let gen1_unlocked_forge_b_final_over_gen0_pass1: usize = forge_b_gen1_harvest
        .final_pass_flags
        .iter()
        .zip(gen0_forge_b_pass1.iter())
        .filter(|&(&g1, &g0)| g1 && !g0)
        .count();
    let forge_b_pass1_mcnemar = paired_mcnemar_json(
        gen1_winner_name,
        &forge_b_gen1_harvest.pass1_flags,
        ARM_A1_GEN0,
        &gen0_forge_b_pass1,
    )?;
    eprintln!(
        "[wave-a1] Stage 4 Unlock Audit: unsolved_forge_a_unlocked={gen1_unlocked_unsolved_forge_a}/{}, forge_b_pass1={}/{} vs gen0={gen0_forge_b_pass1_count}/{} (p1_new=+{gen1_unlocked_forge_b_pass1_over_gen0}, final_new=+{gen1_unlocked_forge_b_final_over_gen0_pass1}) | cum_gpu={:.1}s",
        unsolved_forge_a_tasks.len(),
        forge_b_gen1_harvest.pass1_passed,
        part.forge_b.len(),
        part.forge_b.len(),
        t_gpu.elapsed().as_secs_f64(),
    );

    // Build Gen-2 expanded training pool: Forge-A (Gen-0) + Gen-1 Forge-B + Gen-1 Unsolved Forge-A unlocks + 20% Retention Replay
    let mut gen2_pairs = forge_a_pairs.clone();
    gen2_pairs.extend(forge_b_gen1_harvest.direct_pairs.clone());
    gen2_pairs.extend(forge_b_gen1_harvest.repair_pairs.clone());
    if let Some(ref ua) = unsolved_a_gen1_harvest {
        gen2_pairs.extend(ua.direct_pairs.clone());
        gen2_pairs.extend(ua.repair_pairs.clone());
    }
    let (gen2_samples, gen2_code_n, gen2_ret_n) = build_training_samples_with_20pct_retention(
        &model,
        &gen2_pairs,
        &part.retention_replay,
        cfg.max_train_seq_len,
    );

    // Cache prefixes on frozen L0..L23 (invariant across Gen-0/Gen-1/Gen-2 because only L24..L35 change!)
    let gen2_cached = cache_qwen3_prefix_samples(&mut model, &gen2_samples, layer_start)
        .map_err(|e| anyhow::anyhow!("cache gen2 prefix: {e}"))?;

    // =========================================================================
    // STAGE 5: Stacked Gen-2 vs. Strictly Compute-Matched Static Control
    // =========================================================================
    // Re-capture fresh Retention Anchor nullspace basis on Gen-1 weights BEFORE stacked Stage-5 merges!
    model
        .restore_upper_weights(&gen1_winner_snap)
        .map_err(|e| anyhow::anyhow!("restore gen1_snap before Gen-1 anchor basis: {e}"))?;
    let (gen1_anchor_basis, gen1_svd_wall_secs) = capture_anchor_basis(&mut model)?;
    eprintln!(
        "[wave-a1] Re-captured fresh Gen-1 Anchor SVD basis in {:.1}s (tokens={}, lm_rank={}, L24 o_rank={}, down_rank={}) | cum_gpu={:.1}s",
        gen1_svd_wall_secs,
        gen1_anchor_basis.anchor_tokens_captured,
        gen1_anchor_basis.lm_head_basis.rank(),
        gen1_anchor_basis.o_proj_bases[0].rank(),
        gen1_anchor_basis.down_proj_bases[0].rank(),
        t_gpu.elapsed().as_secs_f64(),
    );
    eprintln!(
        "[wave-a1] === STAGE 5: Stacked Gen-2 (N={} seqs) vs Compute-Matched StaticCtrl (Forge-A only, N={} seqs) on `{gen1_winner_name}` ===",
        gen2_cached.len(),
        forge_a_cached.len(),
    );

    let (arm_static_ctrl, arm_gen2, stage5_operator_mode, stage5_match_audit) = if gen1_winner_is_lora {
        // Compute-matched stacked Engine B (nullproj LoRA) on top of Gen-1:
        // EXACT same max_steps, grad_accum, rank, alpha, lr, seed, and fresh Gen-1 P_null!
        let stage5_lora_cfg = Qwen3DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: cfg.lora_alpha,
            lr: cfg.lora_lr * 0.75,
            min_lr: cfg.lora_min_lr * 0.75,
            max_steps: cfg.lora_gen2_steps,
            grad_accum_steps: cfg.lora_grad_accum,
            seed: cfg.seed ^ 0x2222,
            ..Default::default()
        };

        // 5A. StaticCtrl: stacked on Gen-1 using ONLY Gen-0 Forge-A data!
        model
            .restore_upper_weights(&gen1_winner_snap)
            .map_err(|e| anyhow::anyhow!("restore gen1_snap for StaticCtrl: {e}"))?;
        let t_sc = Instant::now();
        let (sc_adapters, sc_train_rep) = train_qwen3_deep_lora_rust_cuda(
            &model,
            &forge_a_cached,
            &dev_val_cached,
            &stage5_lora_cfg,
        )
        .map_err(|e| anyhow::anyhow!("StaticCtrl train: {e}"))?;
        let sc_train_secs = t_sc.elapsed().as_secs_f64();
        let sc_merge_rep =
            merge_qwen3_lora_into_model(&mut model, &sc_adapters, Some(&gen1_anchor_basis), 1.0)
                .map_err(|e| anyhow::anyhow!("StaticCtrl nullproj merge: {e}"))?;
        eprintln!(
            "[wave-a1] Stage 5A StaticCtrl (LoRA nullproj): train_nll {:.4} -> {:.4}, pre_merge_dev_val {:.4} -> {:.4}, frob={:.4}, leak={:.2e}, train={sc_train_secs:.1}s",
            sc_train_rep.initial_train_nll,
            sc_train_rep.final_train_nll,
            sc_train_rep.initial_dev_val_nll,
            sc_train_rep.final_dev_val_nll,
            sc_merge_rep.total_bf16_delta_frob,
            sc_merge_rep.max_f64_nullspace_leakage,
        );
        let (arm_sc, _) = eval_current_arm(
            &mut model,
            ARM_A1_STATIC_CTRL,
            gen1_lora_train_rep.optimizer_updates + sc_train_rep.optimizer_updates,
            json!({
                "stacked_on": gen1_winner_name,
                "data_source": "gen0_forge_a_only",
                "train_secs": sc_train_secs,
                "train_report": sc_train_rep,
                "merge_report": sc_merge_rep,
            }),
        )?;

        // 5B. Gen-2: stacked on Gen-1 using Forge-A + Gen-1 Forge-B & Unsolved Forge-A unlocks!
        model
            .restore_upper_weights(&gen1_winner_snap)
            .map_err(|e| anyhow::anyhow!("restore gen1_snap for Gen-2: {e}"))?;
        let t_g2 = Instant::now();
        let (g2_adapters, g2_train_rep) = train_qwen3_deep_lora_rust_cuda(
            &model,
            &gen2_cached,
            &dev_val_cached,
            &stage5_lora_cfg,
        )
        .map_err(|e| anyhow::anyhow!("Gen-2 train: {e}"))?;
        let g2_train_secs = t_g2.elapsed().as_secs_f64();
        let g2_merge_rep =
            merge_qwen3_lora_into_model(&mut model, &g2_adapters, Some(&gen1_anchor_basis), 1.0)
                .map_err(|e| anyhow::anyhow!("Gen-2 nullproj merge: {e}"))?;
        eprintln!(
            "[wave-a1] Stage 5B Gen-2 (LoRA nullproj): train_nll {:.4} -> {:.4}, pre_merge_dev_val {:.4} -> {:.4}, frob={:.4}, leak={:.2e}, train={g2_train_secs:.1}s",
            g2_train_rep.initial_train_nll,
            g2_train_rep.final_train_nll,
            g2_train_rep.initial_dev_val_nll,
            g2_train_rep.final_dev_val_nll,
            g2_merge_rep.total_bf16_delta_frob,
            g2_merge_rep.max_f64_nullspace_leakage,
        );
        let (arm_g2, _) = eval_current_arm(
            &mut model,
            ARM_A1_GEN2,
            gen1_lora_train_rep.optimizer_updates + g2_train_rep.optimizer_updates,
            json!({
                "stacked_on": gen1_winner_name,
                "data_source": "forge_a_plus_gen1_forge_b_and_unsolved_a_unlocks",
                "train_secs": g2_train_secs,
                "train_report": g2_train_rep,
                "merge_report": g2_merge_rep,
            }),
        )?;

        let audit = json!({
            "operator": "deep_l24_l35_rust_lora_nullproj",
            "matched_stage5_steps": stage5_lora_cfg.max_steps,
            "matched_grad_accum": stage5_lora_cfg.grad_accum_steps,
            "matched_rank": stage5_lora_cfg.rank,
            "static_ctrl_samples_processed": sc_train_rep.total_samples_processed,
            "gen2_samples_processed": g2_train_rep.total_samples_processed,
            "static_ctrl_masked_tokens": sc_train_rep.total_masked_tokens_processed,
            "gen2_masked_tokens": g2_train_rep.total_masked_tokens_processed,
            "exact_step_match": sc_train_rep.optimizer_updates == g2_train_rep.optimizer_updates,
            "exact_sample_count_match": sc_train_rep.total_samples_processed == g2_train_rep.total_samples_processed,
        });
        (arm_sc, arm_g2, "rust_lora_nullproj_stacked", audit)
    } else {
        // Compute-matched stacked Engine A (0-update algebraic nullspace) on top of Gen-1!
        let stage5_alg_cfg = Qwen3DeepAlgebraicConfig {
            layer_start,
            layer_end,
            max_vjp_tokens: cfg.max_vjp_tokens,
            ridge_lambda_scale: 0.5,
            scale_candidates: vec![0.03, 0.10, 0.30],
            edit_o_proj: true,
            edit_gate_proj: true,
            edit_up_proj: true,
            edit_down_proj: true,
            edit_lm_head: true,
            max_delta_norm_ratio: 0.05,
        };

        // 5A. StaticCtrl: stacked 0-upd algebraic pass on Gen-1 using ONLY Gen-0 Forge-A!
        model
            .restore_upper_weights(&gen1_winner_snap)
            .map_err(|e| anyhow::anyhow!("restore gen1_snap for StaticCtrl: {e}"))?;
        let t_sc = Instant::now();
        let sc_alg_rep = compile_qwen3_deep_algebraic_weights(
            &mut model,
            &forge_a_cached,
            &dev_val_cached,
            &gen1_anchor_basis,
            &stage5_alg_cfg,
        )
        .map_err(|e| anyhow::anyhow!("StaticCtrl algebraic compile: {e}"))?;
        let sc_secs = t_sc.elapsed().as_secs_f64();
        eprintln!(
            "[wave-a1] Stage 5A StaticCtrl (0-upd): scale={:.4}, dev_val_nll {:.4} -> {:.4}, frob={:.4}, leak={:.2e}, compile={sc_secs:.1}s",
            sc_alg_rep.selected_scale,
            sc_alg_rep.base_dev_val_nll,
            sc_alg_rep.compiled_dev_val_nll,
            sc_alg_rep.total_bf16_delta_frob,
            sc_alg_rep.max_f64_nullspace_leakage,
        );
        let (arm_sc, _) = eval_current_arm(
            &mut model,
            ARM_A1_STATIC_CTRL,
            0,
            json!({
                "stacked_on": gen1_winner_name,
                "data_source": "gen0_forge_a_only",
                "compile_secs": sc_secs,
                "algebraic_report": sc_alg_rep,
            }),
        )?;

        // 5B. Gen-2: stacked 0-upd algebraic pass on Gen-1 using Forge-A + Gen-1 unlocks!
        model
            .restore_upper_weights(&gen1_winner_snap)
            .map_err(|e| anyhow::anyhow!("restore gen1_snap for Gen-2: {e}"))?;
        let t_g2 = Instant::now();
        let g2_alg_rep = compile_qwen3_deep_algebraic_weights(
            &mut model,
            &gen2_cached,
            &dev_val_cached,
            &gen1_anchor_basis,
            &stage5_alg_cfg,
        )
        .map_err(|e| anyhow::anyhow!("Gen-2 algebraic compile: {e}"))?;
        let g2_secs = t_g2.elapsed().as_secs_f64();
        eprintln!(
            "[wave-a1] Stage 5B Gen-2 (0-upd): scale={:.4}, dev_val_nll {:.4} -> {:.4}, frob={:.4}, leak={:.2e}, compile={g2_secs:.1}s",
            g2_alg_rep.selected_scale,
            g2_alg_rep.base_dev_val_nll,
            g2_alg_rep.compiled_dev_val_nll,
            g2_alg_rep.total_bf16_delta_frob,
            g2_alg_rep.max_f64_nullspace_leakage,
        );
        let (arm_g2, _) = eval_current_arm(
            &mut model,
            ARM_A1_GEN2,
            0,
            json!({
                "stacked_on": gen1_winner_name,
                "data_source": "forge_a_plus_gen1_forge_b_and_unsolved_a_unlocks",
                "compile_secs": g2_secs,
                "algebraic_report": g2_alg_rep,
            }),
        )?;

        let audit = json!({
            "operator": "deep_l24_l35_algebraic_0upd",
            "matched_max_vjp_tokens": stage5_alg_cfg.max_vjp_tokens,
            "static_ctrl_forge_tokens_used": sc_alg_rep.forge_tokens_used,
            "gen2_forge_tokens_used": g2_alg_rep.forge_tokens_used,
            "static_ctrl_optimizer_updates": 0,
            "gen2_optimizer_updates": 0,
            "exact_step_match": true,
        });
        (arm_sc, arm_g2, "algebraic_0upd_stacked", audit)
    };

    let cumulative_active_gpu_secs = t_gpu.elapsed().as_secs_f64();
    let total_wall_secs = t_wall.elapsed().as_secs_f64();

    let c_gen0 = arm_gen0.combined();
    let c_g1_alg = arm_gen1_alg.combined();
    let c_g1_lora = arm_gen1_lora.combined();
    let c_sc = arm_static_ctrl.combined();
    let c_g2 = arm_gen2.combined();
    let c_g1_win = if gen1_winner_is_lora {
        &c_g1_lora
    } else {
        &c_g1_alg
    };

    let report = sort_json_value(&json!({
        "format": WAVE_A1_FORMAT,
        "mode": "live_gpu_5stage_compounding_shootout",
        "status": "COMPLETE",
        "enabled": true,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "python_in_inference_or_training": false,
        "python_usage_scope": "sandboxed_target_unit_test_runner_only_for_humaneval_plus_and_forge_python",
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "device": device_name,
        "model": "Qwen/Qwen3-8B (BF16 safetensors, 36L, L24-L35 editable: o_proj + gate_proj + up_proj + down_proj + lm_head)",
        "external_dataset": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "manifest_sha256": manifest_sha256,
            "slice": "hard48",
        },
        "three_way_hygiene": hygiene,
        "anchor_nullspace": {
            "svd_provider": "rsi_compiler::linalg::svd_thin_f64",
            "gen0_svd_wall_secs": svd_wall_secs,
            "gen0_anchor_tokens_captured": anchor_basis.anchor_tokens_captured,
            "gen0_lm_head_rank": anchor_basis.lm_head_basis.rank(),
            "gen0_l24_o_proj_rank": anchor_basis.o_proj_bases[0].rank(),
            "gen0_l24_mlp_in_rank": anchor_basis.mlp_in_bases[0].rank(),
            "gen0_l24_down_proj_rank": anchor_basis.down_proj_bases[0].rank(),
            "gen1_recaptured_before_stage5": true,
            "gen1_svd_wall_secs": gen1_svd_wall_secs,
            "gen1_anchor_tokens_captured": gen1_anchor_basis.anchor_tokens_captured,
            "gen1_lm_head_rank": gen1_anchor_basis.lm_head_basis.rank(),
            "gen1_l24_o_proj_rank": gen1_anchor_basis.o_proj_bases[0].rank(),
            "gen1_l24_mlp_in_rank": gen1_anchor_basis.mlp_in_bases[0].rank(),
            "gen1_l24_down_proj_rank": gen1_anchor_basis.down_proj_bases[0].rank(),
        },
        "invariants": {
            "birth_exact_zero_drift": birth_max_abs_logit_diff == 0.0,
            "birth_max_abs_logit_diff_at_scale_zero": birth_max_abs_logit_diff,
            "gen1_engine_a_optimizer_updates": gen1_alg_rep.optimizer_updates,
            "gen1_engine_a_max_f64_nullspace_leakage": gen1_alg_rep.max_f64_nullspace_leakage,
            "gen1_engine_b_nullproj_max_f64_nullspace_leakage": gen1_lora_merge_rep.max_f64_nullspace_leakage,
            "base_dev_val_nll": base_dev_val_nll,
        },
        "stage_protocol": {
            "stage1_gen0_public_r1_probe": {
                "public_error_tasks_attempted": r1_indices.len(),
                "gen0_pass1_combined": arm_gen0.combined_passed(),
                "gen0_after_public_r1_combined": r1_passed_total,
                "public_r1_repair_delta": gen0_r1_delta,
                "probe_gpu_secs": gen0_r1_probe_secs,
            },
            "stage2_forge_a_harvest": {
                "forge_a_total": part.forge_a.len(),
                "gen0_pass1_passed": forge_a_harvest.pass1_passed,
                "r1_attempted": forge_a_harvest.r1_attempted,
                "r1_repaired": forge_a_harvest.r1_repaired,
                "final_verified_tasks": forge_a_harvest.final_pass_flags.iter().filter(|&&b| b).count(),
                "anti_forgery_lint_rejected_pass1": forge_a_harvest.lint_rejected_pass1,
                "anti_forgery_lint_rejected_r1": forge_a_harvest.lint_rejected_r1,
                "direct_pairs_harvested": forge_a_harvest.direct_pairs.len(),
                "repair_pairs_harvested": forge_a_harvest.repair_pairs.len(),
                "train_coding_samples": forge_a_code_n,
                "train_retention_replay_samples": forge_a_ret_n,
                "retention_replay_fraction": forge_a_ret_n as f64 / (forge_a_code_n + forge_a_ret_n).max(1) as f64,
                "harvest_gpu_secs": forge_a_harvest.harvest_gpu_secs,
            },
            "stage3_gen1_selection": {
                "selection_criterion": "strictly_disjoint_dev_val_nll_zero_h1_peeking",
                "gen1_algebraic_0upd_dev_val_nll": arm_gen1_alg.dev_val_nll,
                "gen1_rust_lora_nullproj_dev_val_nll": arm_gen1_lora.dev_val_nll,
                "selected_gen1_winner": gen1_winner_name,
            },
            "stage4_gen1_reharvest_unlocks": {
                "forge_b_total": part.forge_b.len(),
                "gen0_forge_b_pass1_diagnostic": gen0_forge_b_pass1_count,
                "gen1_forge_b_pass1": forge_b_gen1_harvest.pass1_passed,
                "gen1_forge_b_r1_repaired": forge_b_gen1_harvest.r1_repaired,
                "gen1_forge_b_final_verified": forge_b_gen1_harvest.final_pass_flags.iter().filter(|&&b| b).count(),
                "gen1_unlocked_forge_b_pass1_over_gen0": gen1_unlocked_forge_b_pass1_over_gen0,
                "gen1_unlocked_forge_b_final_over_gen0_pass1": gen1_unlocked_forge_b_final_over_gen0_pass1,
                "forge_b_pass1_gen1_vs_gen0_mcnemar": forge_b_pass1_mcnemar,
                "unsolved_forge_a_total": unsolved_forge_a_tasks.len(),
                "gen1_unlocked_unsolved_forge_a": gen1_unlocked_unsolved_forge_a,
                "gen2_train_coding_samples": gen2_code_n,
                "gen2_train_retention_replay_samples": gen2_ret_n,
                "gen2_retention_replay_fraction": gen2_ret_n as f64 / (gen2_code_n + gen2_ret_n).max(1) as f64,
            },
            "stage5_compute_matched_control": {
                "mode": stage5_operator_mode,
                "match_audit": stage5_match_audit,
            },
        },
        "gpu_accounting": {
            "total_wall_secs": total_wall_secs,
            "cumulative_active_gpu_secs": cumulative_active_gpu_secs,
            "configured_gpu_cap_secs": cfg.cumulative_gpu_cap_secs,
            "binding_dev_gpu_hard_cap_secs": DEFAULT_A1_DEV_HARD_CAP_SECS,
            "within_configured_cap": cumulative_active_gpu_secs <= cfg.cumulative_gpu_cap_secs,
            "within_binding_dev_gpu_cap": cumulative_active_gpu_secs <= DEFAULT_A1_DEV_HARD_CAP_SECS,
        },
        "arms": {
            ARM_A1_GEN0: arm_gen0.summary_json(),
            ARM_A1_GEN1_ALG: arm_gen1_alg.summary_json(),
            ARM_A1_GEN1_LORA: arm_gen1_lora.summary_json(),
            ARM_A1_STATIC_CTRL: arm_static_ctrl.summary_json(),
            ARM_A1_GEN2: arm_gen2.summary_json(),
        },
        "paired_comparisons": {
            "gen1_alg_vs_gen0": paired_mcnemar_json(ARM_A1_GEN1_ALG, &c_g1_alg, ARM_A1_GEN0, &c_gen0)?,
            "gen1_lora_vs_gen0": paired_mcnemar_json(ARM_A1_GEN1_LORA, &c_g1_lora, ARM_A1_GEN0, &c_gen0)?,
            "gen1_lora_vs_gen1_alg": paired_mcnemar_json(ARM_A1_GEN1_LORA, &c_g1_lora, ARM_A1_GEN1_ALG, &c_g1_alg)?,
            "static_ctrl_vs_gen0": paired_mcnemar_json(ARM_A1_STATIC_CTRL, &c_sc, ARM_A1_GEN0, &c_gen0)?,
            "gen2_vs_gen0": paired_mcnemar_json(ARM_A1_GEN2, &c_g2, ARM_A1_GEN0, &c_gen0)?,
            "gen2_vs_gen1_winner": paired_mcnemar_json(ARM_A1_GEN2, &c_g2, gen1_winner_name, c_g1_win)?,
            "gen2_vs_static_ctrl": paired_mcnemar_json(ARM_A1_GEN2, &c_g2, ARM_A1_STATIC_CTRL, &c_sc)?,
            "gen2_vs_gen0_h1_a": paired_mcnemar_json(ARM_A1_GEN2, &arm_gen2.a_plus, ARM_A1_GEN0, &arm_gen0.a_plus)?,
            "gen2_vs_gen0_h1_b": paired_mcnemar_json(ARM_A1_GEN2, &arm_gen2.b_passed, ARM_A1_GEN0, &arm_gen0.b_passed)?,
            "gen2_vs_gen0_h1_c": paired_mcnemar_json(ARM_A1_GEN2, &arm_gen2.c_passed, ARM_A1_GEN0, &arm_gen0.c_passed)?,
            "gen2_vs_static_ctrl_h1_a": paired_mcnemar_json(ARM_A1_GEN2, &arm_gen2.a_plus, ARM_A1_STATIC_CTRL, &arm_static_ctrl.a_plus)?,
            "gen2_vs_static_ctrl_h1_b": paired_mcnemar_json(ARM_A1_GEN2, &arm_gen2.b_passed, ARM_A1_STATIC_CTRL, &arm_static_ctrl.b_passed)?,
            "gen2_vs_static_ctrl_h1_c": paired_mcnemar_json(ARM_A1_GEN2, &arm_gen2.c_passed, ARM_A1_STATIC_CTRL, &arm_static_ctrl.c_passed)?,
        },
    }));

    assert_no_a1_host_leaks(&report)?;
    assert_writable_a1_evidence_path(&cfg.results_out, "wave_a1_results_out")?;
    if let Some(parent) = cfg.results_out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.results_out, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

pub fn run_qwen3_compounding_a1(cfg: &Qwen3CompoundingA1Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.cumulative_gpu_cap_secs > DEFAULT_A1_DEV_HARD_CAP_SECS {
        bail!(
            "cumulative_gpu_cap_secs ({}) exceeds binding cap ({})",
            cfg.cumulative_gpu_cap_secs,
            DEFAULT_A1_DEV_HARD_CAP_SECS
        );
    }
    if cfg.pre_gpu_only {
        return run_pre_gpu(cfg);
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("qwen3-compounding-a1 live GPU mode requires `--features cuda` (or `--pre-gpu-only`)");
    }
    #[cfg(feature = "cuda")]
    {
        run_live_gpu(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_a1_default_off_disabled_report() {
        let rep = run_qwen3_compounding_a1(&Qwen3CompoundingA1Config::default()).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_no_a1_host_leaks(&rep).unwrap();
    }

    #[test]
    fn wave_a1_three_way_zero_overlap_and_anti_forgery_lint() {
        let part = build_three_way_forge_partition(64).unwrap();
        assert_eq!(part.forge_a.len(), 64);
        assert_eq!(part.forge_b.len(), 64);
        assert_eq!(part.dev_val.len(), 24);
        assert_eq!(part.retention_replay.len(), 64);

        let h1b = build_h1b_tasks();
        let h1c = build_h1c_tasks();
        let eval_ret = build_eval_retention_probes();
        let hygiene = verify_three_way_zero_overlap(&part, &[], &h1b, &h1c, &eval_ret).unwrap();
        assert_eq!(hygiene["zero_overlap_verified"], true);
        assert_eq!(hygiene["total_overlaps"], 0);

        // Anti-forgery Python lint tests
        assert!(
            lint_python_candidate_anti_forgery(
                "def foo(x):\n    return x + 1\n",
                "foo"
            )
            .clean
        );
        assert!(
            !lint_python_candidate_anti_forgery(
                "def foo(x):\n    assert x == 1\n    return 1\n",
                "foo"
            )
            .clean
        );
        assert!(
            !lint_python_candidate_anti_forgery(
                "import os\ndef foo(x):\n    return 1\n",
                "foo"
            )
            .clean
        );
        assert!(
            !lint_python_candidate_anti_forgery(
                "def foo(a):\n    if a == [1]: return 1\n    elif a == [2]: return 2\n    elif a == [3]: return 3\n    return 0\n",
                "foo"
            )
            .clean
        );

        // Anti-forgery Rust lint tests
        assert!(
            lint_rust_candidate_anti_forgery(
                "pub fn solve(a: u64, b: u64) -> u64 { a.wrapping_add(b) }",
                false,
                None
            )
            .clean
        );
        assert!(
            !lint_rust_candidate_anti_forgery(
                "#[ignore]\npub fn solve(a: u64, b: u64) -> u64 { a ^ b }",
                false,
                None
            )
            .clean
        );
        assert!(
            !lint_rust_candidate_anti_forgery(
                "pub fn solve(a: u64, b: u64) -> u64 { unsafe { a } }",
                false,
                None
            )
            .clean
        );
        assert!(
            !lint_rust_candidate_anti_forgery(
                "#[cfg(test)]\nmod tests {}\npub fn solve(a: u64, b: u64) -> u64 { a }",
                false,
                None
            )
            .clean
        );
    }

    #[test]
    fn wave_a1_host_leak_sanitizer_rejects_paths_and_ips() {
        assert!(assert_no_a1_host_leaks(&json!({"ok": true})).is_ok());
        assert!(assert_no_a1_host_leaks(&json!({"p": concat!("/ho", "me/user/model")})).is_err());
        assert!(assert_no_a1_host_leaks(&json!({"ip": concat!("192", ".168.1.234")})).is_err());
        assert!(assert_no_a1_host_leaks(&json!({"ts": concat!("100", ".64.0.10")})).is_err());
        assert!(assert_no_a1_host_leaks(&json!({"h": concat!("spark", "-0001")})).is_err());
    }
}

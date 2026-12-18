#![forbid(unsafe_code)]

//! Sprint 23 Flagship Wave `W7` (`RustCore-8 v3 x12`, `docs/prereg/sprint23_wave_w7_rustcore8_spec.json`, Rev 5):
//! DEV-only first-order weight acquisition and pooled causal transfer pilot (`G0 -> G1`) on
//! `Qwen/Qwen3-8B` BF16 `L24..=L35`.
//!
//! 100% Pure Rust + CUDA (`teacher_calls = 0`, `canonical_fallback_allowed = 0`,
//! `existing_campaign_alpha_spent = 0.0`, default-off `--enable-experiment`,
//! `regime = "sleep_consolidation"`).

pub mod dev_mechanism_trial;
pub mod spec;
pub mod stages_1;
pub mod stages_2;
pub mod verdicts;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub use spec::{
    DEFAULT_W7_SPEC_PATH, W7HygieneReport, W7KillControlsReport, W7RedTeamCaseResult, W7Spec,
    build_w7_calib_64, build_w7_dev_smoke, build_w7_dev_train, build_w7_eval_fresh,
    hash_w7_task_pool, run_w7_hygiene_audit, run_w7_kill_controls,
};
pub use verdicts::{
    W7Arm4MatchResult, W7DualVerdict, W7VerdictInputs, arm4_edge_qualifies,
    compute_qwen3_lora_lr_schedule, evaluate_w7_dual_verdict, find_arm4_bipartite_matching,
    find_kuhn_perfect_matching,
};

// ===========================================================================
// Shared Custody, Evaluation, Discovery & Stage-Chain Structs
// ===========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7ReceiptHeader {
    pub stage: String,
    pub spec_sha256: String,
    pub git_commit: String,
    pub git_tree_clean: bool,
    pub binary_sha256: String,
    pub model_sha256: Option<String>,
    pub tokenizer_sha256: String,
    pub split_pool_sha256: String,
    pub prev_receipt_sha256: Option<String>,
    pub stage_passed: bool,
    pub within_launch_gate: bool,
    pub stage_active_gpu_secs: f64,
    pub stage_total_worker_secs: f64,
    pub cumulative_dev_worker_secs: f64,
    pub cumulative_val_worker_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7TaskEvalRow {
    pub task_id: String,
    pub split: String,
    pub family: String,
    pub sig_class: String,
    pub struct_key: String,
    pub cell_key: String,
    pub is_ood_struct: bool,
    pub passed: bool,
    pub error_code: String,
    pub pub_passed: usize,
    pub hid_passed: usize,
    pub hidden_executed: bool,
    pub nonce_attested: bool,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub raw_token_ids: Vec<u32>,
    pub stop_reason: String,
    pub length_stopped: bool,
    pub forbidden_think_token_count: usize,
    pub unexpected_special_token_count: usize,
    pub has_fenced_rust_block: bool,
    pub verify_detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7DiscoveryRecord {
    pub task_id: String,
    pub family: String,
    pub sig_class: String,
    pub struct_key: String,
    pub fn_name: String,
    pub solved: bool,
    pub solved_round: Option<usize>,
    pub pre_repair_error_code: String,
    pub verified_fenced_solution: Option<String>,
    pub rounds_used: usize,
    pub noop_repair_draws: usize,
    pub total_repair_draws: usize,
    pub forbidden_think_tokens: usize,
    pub length_stopped_draws: usize,
    pub total_draws: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7Stage2aShardReport {
    pub format: String,
    pub shard_idx: usize,
    pub num_shards: usize,
    pub host: String,
    pub spec_sha256: String,
    pub git_commit: String,
    pub git_tree_clean: bool,
    pub binary_sha256: String,
    pub model_sha256: Option<String>,
    pub tokenizer_sha256: String,
    pub prev_receipt_sha256: Option<String>,
    pub prev_cum_dev_worker_secs: f64,
    pub active_gpu_secs: f64,
    pub total_worker_secs: f64,
    pub g0_eval_rows: Vec<W7TaskEvalRow>,
    pub discovery_records: Vec<W7DiscoveryRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7ArmBlobManifest {
    pub blob_path: String,
    pub weights_sha256: String,
    pub merge_delta_frob: f64,
    pub lora_attached_nll: f64,
    pub bf16_merged_nll: f64,
    pub relative_merge_fidelity_err: f64,
    pub oof_200_solved: usize,
    pub oof_200_gross_losses: usize,
    pub oof_200_net_delta: i64,
    pub parity_full_16_logits_sha256: Vec<String>,
    pub parity_full_16_greedy_tokens: Vec<Vec<u32>>,
    pub parity_padded_8_logits_sha256: Vec<String>,
    pub parity_padded_8_greedy_tokens: Vec<Vec<u32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7Stage2bManifest {
    pub format: String,
    pub receipt: W7ReceiptHeader,
    pub exposed_task_ids: Vec<String>,
    pub exposed_families: Vec<String>,
    pub exposed_sig_classes: Vec<String>,
    pub arm2_targets: Vec<String>,
    pub arm3_targets: Vec<String>,
    pub arm4_targets: Vec<String>,
    pub arm4_matched_donor_for_recipient: Vec<usize>,
    pub arm_blobs: BTreeMap<String, W7ArmBlobManifest>,
    pub parity_full_16_prompts: Vec<String>,
    pub parity_padded_8_prompts: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7ChildEvalRequest {
    pub arm_name: String,
    pub spec_path: PathBuf,
    pub model_dir: PathBuf,
    /// `None` for frozen base `arm_1_G0_base`; `Some(path)` for merged BF16 snapshot overlay.
    pub weights_blob_path: Option<PathBuf>,
    pub expected_weights_sha256: Option<String>,
    pub rustc_bin: String,
    /// `"parity_only" | "install_40" | "eval_fresh_256"`
    pub eval_mode: String,
    pub target_task_ids: Vec<String>,
    pub parity_full_16_prompts: Vec<String>,
    pub parity_full_16_logits_sha256: Vec<String>,
    pub parity_full_16_greedy_tokens: Vec<Vec<u32>>,
    pub parity_padded_8_prompts: Vec<String>,
    pub parity_padded_8_logits_sha256: Vec<String>,
    pub parity_padded_8_greedy_tokens: Vec<Vec<u32>>,
    pub run_oof_200: bool,
    pub out_json_path: PathBuf,
}

// ===========================================================================
// Cryptographic Hashing, Git Provenance & Prerequisite Receipt Verification
// ===========================================================================

pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("sha256 read {}", path.display()))?;
    Ok(sha256_bytes_hex(&bytes))
}

/// Returns `(git_head_sha, git_tree_clean)`.
pub fn git_head_and_clean(repo_root: Option<&Path>) -> (String, bool) {
    let mut rev_cmd = Command::new("git");
    if let Some(root) = repo_root {
        rev_cmd.current_dir(root);
    }
    let commit = rev_cmd
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());

    let mut status_cmd = Command::new("git");
    if let Some(root) = repo_root {
        status_cmd.current_dir(root);
    }
    let clean = status_cmd
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().is_empty())
        .unwrap_or(false);

    (commit, clean)
}

pub fn binary_sha256_hex() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| sha256_file_hex(&p).ok())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Strict prerequisite stage-receipt custody verifier matching `VOID_PREREQ_RECEIPT_INVALID`:
/// validates `stage`, `spec_sha256`, `git_tree_clean`, `binary_sha256`, `model_sha256`,
/// `tokenizer_sha256`, `prev_receipt_sha256`, `stage_passed == true`, and `within_launch_gate == true`.
#[allow(clippy::too_many_arguments)]
pub fn verify_prereq_receipt_header(
    path: &Path,
    expected_stage: &str,
    expected_spec_sha256: &str,
    expected_binary_sha256: Option<&str>,
    expected_model_sha256: Option<&str>,
    expected_tokenizer_sha256: Option<&str>,
    expected_prev_receipt_sha256: Option<&str>,
    require_clean_git: bool,
) -> Result<(W7ReceiptHeader, String, Value)> {
    let raw = fs::read(path)
        .with_context(|| format!("VOID_PREREQ_RECEIPT_INVALID: missing {}", path.display()))?;
    let receipt_sha = sha256_bytes_hex(&raw);
    let val: Value = serde_json::from_slice(&raw).with_context(|| {
        format!(
            "VOID_PREREQ_RECEIPT_INVALID: invalid JSON {}",
            path.display()
        )
    })?;
    let hdr: W7ReceiptHeader =
        serde_json::from_value(val.get("receipt").cloned().ok_or_else(|| {
            anyhow::anyhow!(
                "VOID_PREREQ_RECEIPT_INVALID: missing `receipt` header in {}",
                path.display()
            )
        })?)
        .with_context(|| {
            format!(
                "VOID_PREREQ_RECEIPT_INVALID: malformed `receipt` header in {}",
                path.display()
            )
        })?;

    if hdr.stage != expected_stage {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: stage mismatch (expected {}, got {})",
            expected_stage,
            hdr.stage
        );
    }
    if hdr.spec_sha256 != expected_spec_sha256 {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: spec_sha256 mismatch (expected {}, got {})",
            expected_spec_sha256,
            hdr.spec_sha256
        );
    }
    if require_clean_git && !hdr.git_tree_clean {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: prereq receipt {} was produced on a dirty git tree",
            path.display()
        );
    }
    if let Some(bin_sha) = expected_binary_sha256
        && hdr.binary_sha256 != bin_sha
    {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: binary_sha256 mismatch (expected {}, got {})",
            bin_sha,
            hdr.binary_sha256
        );
    }
    if let Some(model_sha) = expected_model_sha256
        && hdr.model_sha256.as_deref() != Some(model_sha)
    {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: model_sha256 mismatch (expected {}, got {:?})",
            model_sha,
            hdr.model_sha256
        );
    }
    if let Some(tok_sha) = expected_tokenizer_sha256
        && hdr.tokenizer_sha256 != tok_sha
    {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: tokenizer_sha256 mismatch (expected {}, got {})",
            tok_sha,
            hdr.tokenizer_sha256
        );
    }
    if let Some(prev_sha) = expected_prev_receipt_sha256
        && hdr.prev_receipt_sha256.as_deref() != Some(prev_sha)
    {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: prev_receipt_sha256 mismatch (expected {}, got {:?})",
            prev_sha,
            hdr.prev_receipt_sha256
        );
    }
    if !hdr.stage_passed || !hdr.within_launch_gate {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: prereq stage {} did not pass (stage_passed={}, within_launch_gate={})",
            expected_stage,
            hdr.stage_passed,
            hdr.within_launch_gate
        );
    }

    Ok((hdr, receipt_sha, val))
}

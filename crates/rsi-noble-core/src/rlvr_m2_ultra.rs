#![forbid(unsafe_code)]

//! Closed-loop formal + hardware RLVR autotune and verified `.npkg` v3 execution
//! receipt verification for physical Apple M2 Ultra Noble inference nodes.
//!
//! Matches the wire contracts served live by `onix-noble-qwen3-serve`:
//! - `POST /v1/noble/autotune` (`noble-rlvr-autotune-receipt/v1`)
//! - `POST /v1/noble/verify-and-exec` (fail-closed `NoStdLeanKernel` CIC + LMS + W^X RX AMX v2)

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const NOBLE_RLVR_AUTOTUNE_SCHEMA_V1: &str = "noble-rlvr-autotune-receipt/v1";
pub const NOBLE_CONT_BATCH_BENCH_SCHEMA_V1: &str = "noble-continuous-batch-bench/v1";
pub const NOBLE_GEN68_MIN_CASTORE_ENVELOPES: u64 = 253;
pub const NOBLE_GEN68_MIN_FN_NODES: u64 = 195;
pub const NOBLE_GEN68_MIN_FN_CHAINS: u64 = 12;
pub const NOBLE_GEN68_MIN_FN_FUSIONS: u64 = 6;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NobleStoreHealthReceipt {
    pub status: String,
    pub model_id: String,
    pub manifest_blake3: String,
    pub castore_envelopes_verified: u64,
    pub fn_nodes_bound_to_nfat: u64,
    pub composed_fn_chains_admitted: u64,
    pub fn_fusions_admitted: u64,
    pub lean4_axioms_standard_only: bool,
    pub lms_pinned_nfat_match: bool,
    pub lms_pinned_metal_nfat_match: bool,
    pub lms_pinned_ptx_nfat_match: bool,
    pub lms_pinned_gpu_vc_cert_match: bool,
    pub tamper_self_test_rejected: bool,
    pub fn_chain_tamper_self_test_rejected: bool,
    pub amx_wx_rx_executed: bool,
    pub amx_wx_int4_lut_max_abs_err: i32,
    pub amx_wx_xnor_1bit_max_abs_err: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NobleHotswapReceipt {
    pub old_fn_blake3: String,
    pub new_fn_blake3: String,
    pub new_castore_root: String,
    pub swap_compile_ms: f64,
    pub unchanged_castore_nodes_reused: u64,
    pub total_castore_nodes: u64,
    pub updated_chains: Vec<String>,
    pub unchanged_chains_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NobleRolloutBurstSummary {
    pub batch_size: usize,
    pub completed: usize,
    pub total_completion_tokens: u64,
    pub wall_seconds: f64,
    pub wall_tok_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NobleBatchBenchRow {
    pub batch_size: u64,
    pub slot_ctx_limit: u64,
    pub decode_steps: u64,
    pub prefill_ms: f64,
    pub aggregate_tok_s: f64,
    pub per_request_tok_s: f64,
    pub all_slots_identical: bool,
    pub exact_b1_parity: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NobleBatchBenchReceipt {
    pub schema: String,
    pub model_type: String,
    pub is_moe: bool,
    pub moe_expert_bits: u32,
    pub kv_quant: String,
    pub prompt_tokens: usize,
    pub results: Vec<NobleBatchBenchRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NobleBatchParitySummary {
    pub batches_verified: usize,
    pub all_exact_b1_parity: bool,
    pub peak_batch_size: u64,
    pub peak_aggregate_tok_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NobleRlvrCandidate {
    pub candidate: String,
    pub decode_tok_s: f64,
    pub prefill_ms: f64,
    pub formal_admitted: bool,
    pub greedy_parity_ok: bool,
    pub rlvr_reward: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NobleRlvrAutotuneReceipt {
    pub schema: String,
    pub model_type: String,
    pub hidden_size: u32,
    pub kv_quant_q4: bool,
    pub candidates: Vec<NobleRlvrCandidate>,
    pub promoted_schedule: String,
    pub promoted_reward_tok_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NobleVerifyExecReceipt {
    pub admitted: bool,
    pub op: String,
    pub npkg_v3_bytes: usize,
    pub npkg_v3_blake3: String,
    pub replayed_symbols: usize,
    pub lean4_replay_ms: f64,
    pub exec_ms: f64,
    pub wx_rx_executed: bool,
    pub amx_int4_lut_max_abs_err: i32,
    pub amx_xnor_1bit_max_abs_err: i32,
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum NobleRlvrError {
    #[error("unsupported RLVR receipt schema `{0}` (expected `{NOBLE_RLVR_AUTOTUNE_SCHEMA_V1}`)")]
    UnsupportedSchema(String),
    #[error("RLVR receipt contains no candidates")]
    EmptyCandidates,
    #[error("candidate `{0}` has non-finite or negative telemetry")]
    InvalidTelemetry(String),
    #[error("fail-closed violation: unverified or non-parity candidate `{0}` carries non-zero reward {1}")]
    UnverifiedRewardLeak(String, f64),
    #[error("no candidate satisfied both formal_admitted and greedy_parity_ok")]
    NoAdmittedCandidate,
    #[error("promoted schedule `{got}` ({got_reward:.2} tok/s) does not match best verified candidate `{expected}` ({expected_reward:.2} tok/s)")]
    PromotionMismatch {
        got: String,
        got_reward: f64,
        expected: String,
        expected_reward: f64,
    },
    #[error("verified tool execution rejected: {0}")]
    VerifyExecRejected(String),
    #[error("continuous batch parity rejected: {0}")]
    BatchParityRejected(String),
    #[error("Wave 20 Gen 68 Noble Store health rejected: {0}")]
    HealthRejected(String),
    #[error("hot-swap leaf receipt rejected: {0}")]
    HotswapRejected(String),
    #[error("RLVR continuous-batch rollout burst rejected: {0}")]
    RolloutBurstRejected(String),
}

/// Pure RLVR reward function: zero reward unless both formal `.npkg` v3 admission
/// AND greedy token-for-token parity pass; otherwise measured decode throughput.
pub fn compute_rlvr_reward(candidate: &NobleRlvrCandidate) -> Result<f64, NobleRlvrError> {
    if !candidate.decode_tok_s.is_finite()
        || candidate.decode_tok_s < 0.0
        || !candidate.prefill_ms.is_finite()
        || candidate.prefill_ms < 0.0
        || !candidate.rlvr_reward.is_finite()
        || candidate.rlvr_reward < 0.0
    {
        return Err(NobleRlvrError::InvalidTelemetry(candidate.candidate.clone()));
    }
    if candidate.formal_admitted && candidate.greedy_parity_ok {
        Ok(candidate.decode_tok_s)
    } else {
        Ok(0.0)
    }
}

/// Select the highest-reward candidate that passed both formal admission and greedy parity.
pub fn select_promoted_schedule(
    candidates: &[NobleRlvrCandidate],
) -> Result<(&str, f64), NobleRlvrError> {
    if candidates.is_empty() {
        return Err(NobleRlvrError::EmptyCandidates);
    }
    let mut best: Option<(&str, f64)> = None;
    for cand in candidates {
        let expected_reward = compute_rlvr_reward(cand)?;
        if expected_reward == 0.0 && cand.rlvr_reward > 0.0 {
            return Err(NobleRlvrError::UnverifiedRewardLeak(
                cand.candidate.clone(),
                cand.rlvr_reward,
            ));
        }
        if expected_reward > 0.0
            && best.is_none_or(|(_, best_r)| expected_reward > best_r)
        {
            best = Some((cand.candidate.as_str(), expected_reward));
        }
    }
    best.ok_or(NobleRlvrError::NoAdmittedCandidate)
}

/// Fail-closed verification of a live `POST /v1/noble/autotune` receipt.
pub fn verify_rlvr_receipt(
    receipt: &NobleRlvrAutotuneReceipt,
) -> Result<(&str, f64), NobleRlvrError> {
    if receipt.schema != NOBLE_RLVR_AUTOTUNE_SCHEMA_V1 {
        return Err(NobleRlvrError::UnsupportedSchema(receipt.schema.clone()));
    }
    let (best_name, best_reward) = select_promoted_schedule(&receipt.candidates)?;
    if receipt.promoted_schedule != best_name
        || (receipt.promoted_reward_tok_s - best_reward).abs() > 0.05
    {
        return Err(NobleRlvrError::PromotionMismatch {
            got: receipt.promoted_schedule.clone(),
            got_reward: receipt.promoted_reward_tok_s,
            expected: best_name.to_string(),
            expected_reward: best_reward,
        });
    }
    Ok((best_name, best_reward))
}

/// Fail-closed verification of a live `POST /v1/noble/verify-and-exec` receipt.
pub fn verify_tool_exec_receipt(
    receipt: &NobleVerifyExecReceipt,
) -> Result<(), NobleRlvrError> {
    if !receipt.admitted {
        return Err(NobleRlvrError::VerifyExecRejected(
            "npkg v3 admission flag is false".to_string(),
        ));
    }
    if !receipt.wx_rx_executed {
        return Err(NobleRlvrError::VerifyExecRejected(
            "W^X RX execution did not complete".to_string(),
        ));
    }
    if receipt.replayed_symbols < 2 {
        return Err(NobleRlvrError::VerifyExecRejected(format!(
            "expected >= 2 replayed Lean CIC symbols, got {}",
            receipt.replayed_symbols
        )));
    }
    if receipt.npkg_v3_blake3.len() != 64
        || !receipt
            .npkg_v3_blake3
            .bytes()
            .all(|b| b.is_ascii_hexdigit())
    {
        return Err(NobleRlvrError::VerifyExecRejected(
            "invalid 64-hex npkg_v3_blake3 digest".to_string(),
        ));
    }
    if receipt.amx_int4_lut_max_abs_err != 0 || receipt.amx_xnor_1bit_max_abs_err != 0 {
        return Err(NobleRlvrError::VerifyExecRejected(format!(
            "non-zero AMX v2 numerical error (int4_lut={}, xnor1b={})",
            receipt.amx_int4_lut_max_abs_err, receipt.amx_xnor_1bit_max_abs_err
        )));
    }
    Ok(())
}

/// Fail-closed verification of a live `POST /v1/noble/bench-batch` continuous-batching receipt.
pub fn verify_batch_parity_receipt(
    receipt: &NobleBatchBenchReceipt,
) -> Result<NobleBatchParitySummary, NobleRlvrError> {
    if receipt.schema != NOBLE_CONT_BATCH_BENCH_SCHEMA_V1 {
        return Err(NobleRlvrError::BatchParityRejected(format!(
            "unsupported schema `{}` (expected `{NOBLE_CONT_BATCH_BENCH_SCHEMA_V1}`)",
            receipt.schema
        )));
    }
    if receipt.results.is_empty() {
        return Err(NobleRlvrError::BatchParityRejected(
            "empty batch results".to_string(),
        ));
    }
    let mut peak_agg = 0.0_f64;
    let mut peak_batch = 1_u64;
    for row in &receipt.results {
        if !row.aggregate_tok_s.is_finite() || row.aggregate_tok_s <= 0.0 {
            return Err(NobleRlvrError::BatchParityRejected(format!(
                "invalid aggregate_tok_s {} at B={}",
                row.aggregate_tok_s, row.batch_size
            )));
        }
        if !row.all_slots_identical || !row.exact_b1_parity {
            return Err(NobleRlvrError::BatchParityRejected(format!(
                "B={} failed parity (identical={}, exact_b1_parity={})",
                row.batch_size, row.all_slots_identical, row.exact_b1_parity
            )));
        }
        if row.aggregate_tok_s > peak_agg {
            peak_agg = row.aggregate_tok_s;
            peak_batch = row.batch_size;
        }
    }
    Ok(NobleBatchParitySummary {
        batches_verified: receipt.results.len(),
        all_exact_b1_parity: true,
        peak_batch_size: peak_batch,
        peak_aggregate_tok_s: (peak_agg * 100.0).round() / 100.0,
    })
}

fn parse_digest64<'a>(s: &'a str, label: &str) -> Result<&'a str, NobleRlvrError> {
    if s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        Ok(s)
    } else {
        Err(NobleRlvrError::HealthRejected(format!(
            "invalid 64-hex {label}"
        )))
    }
}

/// Fail-closed verification of a live Wave 20 / Gen 68 `/health` attestation.
pub fn verify_gen68_health_receipt(
    health: &NobleStoreHealthReceipt,
) -> Result<(), NobleRlvrError> {
    if health.status != "ok" {
        return Err(NobleRlvrError::HealthRejected(format!(
            "status `{}` != `ok`",
            health.status
        )));
    }
    if health.model_id.trim().is_empty() {
        return Err(NobleRlvrError::HealthRejected(
            "empty model_id".to_string(),
        ));
    }
    let _ = parse_digest64(&health.manifest_blake3, "manifest_blake3")?;
    if health.castore_envelopes_verified < NOBLE_GEN68_MIN_CASTORE_ENVELOPES {
        return Err(NobleRlvrError::HealthRejected(format!(
            "castore_envelopes_verified={} < {NOBLE_GEN68_MIN_CASTORE_ENVELOPES}",
            health.castore_envelopes_verified
        )));
    }
    if health.fn_nodes_bound_to_nfat < NOBLE_GEN68_MIN_FN_NODES {
        return Err(NobleRlvrError::HealthRejected(format!(
            "fn_nodes_bound_to_nfat={} < {NOBLE_GEN68_MIN_FN_NODES}",
            health.fn_nodes_bound_to_nfat
        )));
    }
    if health.composed_fn_chains_admitted < NOBLE_GEN68_MIN_FN_CHAINS {
        return Err(NobleRlvrError::HealthRejected(format!(
            "composed_fn_chains_admitted={} < {NOBLE_GEN68_MIN_FN_CHAINS}",
            health.composed_fn_chains_admitted
        )));
    }
    if health.fn_fusions_admitted < NOBLE_GEN68_MIN_FN_FUSIONS {
        return Err(NobleRlvrError::HealthRejected(format!(
            "fn_fusions_admitted={} < {NOBLE_GEN68_MIN_FN_FUSIONS}",
            health.fn_fusions_admitted
        )));
    }
    if !health.lean4_axioms_standard_only
        || !health.lms_pinned_nfat_match
        || !health.lms_pinned_metal_nfat_match
        || !health.lms_pinned_ptx_nfat_match
        || !health.lms_pinned_gpu_vc_cert_match
        || !health.tamper_self_test_rejected
        || !health.fn_chain_tamper_self_test_rejected
        || !health.amx_wx_rx_executed
        || health.amx_wx_int4_lut_max_abs_err != 0
        || health.amx_wx_xnor_1bit_max_abs_err != 0
    {
        return Err(NobleRlvrError::HealthRejected(
            "cryptographic attestation or AMX bit-exact self-test failed".to_string(),
        ));
    }
    Ok(())
}

/// Fail-closed verification of a live `POST /v1/noble/fn-chains/hotswap` receipt.
pub fn verify_hotswap_receipt(receipt: &NobleHotswapReceipt) -> Result<(), NobleRlvrError> {
    for (val, label) in [
        (receipt.old_fn_blake3.as_str(), "old_fn_blake3"),
        (receipt.new_fn_blake3.as_str(), "new_fn_blake3"),
        (receipt.new_castore_root.as_str(), "new_castore_root"),
    ] {
        parse_digest64(val, label).map_err(|_| {
            NobleRlvrError::HotswapRejected(format!("invalid 64-hex {label} in hotswap receipt"))
        })?;
    }
    if receipt.old_fn_blake3 == receipt.new_fn_blake3 {
        return Err(NobleRlvrError::HotswapRejected(
            "no-op hotswap: new_fn_blake3 equals old_fn_blake3".to_string(),
        ));
    }
    if !receipt.swap_compile_ms.is_finite() || receipt.swap_compile_ms < 0.0 {
        return Err(NobleRlvrError::HotswapRejected(
            "invalid swap_compile_ms".to_string(),
        ));
    }
    if receipt.total_castore_nodes < NOBLE_GEN68_MIN_FN_NODES
        || receipt.unchanged_castore_nodes_reused + 1 != receipt.total_castore_nodes
    {
        return Err(NobleRlvrError::HotswapRejected(format!(
            "dedup invariant violated: reused={} total={}",
            receipt.unchanged_castore_nodes_reused, receipt.total_castore_nodes
        )));
    }
    if receipt.updated_chains.is_empty() {
        return Err(NobleRlvrError::HotswapRejected(
            "hotswap updated zero composed fn chains".to_string(),
        ));
    }
    Ok(())
}

/// Model-class-aware fail-closed B=16 HTTP continuous-batch rollout wall-clock floor.
///
/// - 120B-class models (e.g. `noble/nemotron-3.5-super-120b-a12b-4bit`, 63.33 GB weights, 88L):
///   `65.0 tok/s` (rejects pre-Wave-23 throughput while enforcing Wave 23's 80+ tok/s HTTP bursts).
/// - All `<= 30B` models (Qwen3-4B, RWKV7-13.3B, DeepSeek-V2-Lite, Qwen3-Coder-30B):
///   `100.0 tok/s` (strictly preserved).
pub fn rollout_burst_floor_tok_s(model_id: &str) -> f64 {
    if model_id.to_ascii_lowercase().contains("120b") {
        65.0
    } else {
        100.0
    }
}

/// Fail-closed verification of a concurrent continuous-batch RLVR rollout burst.
pub fn verify_rollout_burst(
    summary: &NobleRolloutBurstSummary,
    min_wall_tok_s: f64,
) -> Result<(), NobleRlvrError> {
    if summary.batch_size == 0 || summary.completed != summary.batch_size {
        return Err(NobleRlvrError::RolloutBurstRejected(format!(
            "incomplete rollout burst: {}/{}",
            summary.completed, summary.batch_size
        )));
    }
    if summary.total_completion_tokens == 0
        || !summary.wall_seconds.is_finite()
        || summary.wall_seconds <= 0.0
        || !summary.wall_tok_s.is_finite()
        || summary.wall_tok_s < min_wall_tok_s
    {
        return Err(NobleRlvrError::RolloutBurstRejected(format!(
            "rollout throughput {:.2} tok/s below floor {:.2} tok/s",
            summary.wall_tok_s, min_wall_tok_s
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifies_live_m2_ultra_q4_kv_rlvr_receipt_and_zeroes_non_parity_candidates() {
        let json = r#"{
            "schema": "noble-rlvr-autotune-receipt/v1",
            "model_type": "qwen3",
            "hidden_size": 2560,
            "kv_quant_q4": true,
            "candidates": [
                {"candidate": "auto_cost_model_8l_mlp", "decode_tok_s": 144.13, "prefill_ms": 129.2, "formal_admitted": true, "greedy_parity_ok": true, "rlvr_reward": 144.13},
                {"candidate": "auto_cost_model_1row_mlp", "decode_tok_s": 143.51, "prefill_ms": 125.9, "formal_admitted": true, "greedy_parity_ok": false, "rlvr_reward": 0.0},
                {"candidate": "uniform_16lane_1row", "decode_tok_s": 144.21, "prefill_ms": 125.5, "formal_admitted": true, "greedy_parity_ok": false, "rlvr_reward": 0.0},
                {"candidate": "uniform_8lane_2row", "decode_tok_s": 126.61, "prefill_ms": 129.6, "formal_admitted": true, "greedy_parity_ok": false, "rlvr_reward": 0.0}
            ],
            "promoted_schedule": "auto_cost_model_8l_mlp",
            "promoted_reward_tok_s": 144.13
        }"#;
        let receipt: NobleRlvrAutotuneReceipt = serde_json::from_str(json).expect("valid receipt json");
        let (sched, reward) = verify_rlvr_receipt(&receipt).expect("live Q4-KV receipt must verify");
        assert_eq!(sched, "auto_cost_model_8l_mlp");
        assert!((reward - 144.13).abs() < 1e-6);
    }

    #[test]
    fn verifies_live_m2_ultra_fp32_kv_rlvr_promotion_of_16lane_schedule() {
        let receipt = NobleRlvrAutotuneReceipt {
            schema: NOBLE_RLVR_AUTOTUNE_SCHEMA_V1.to_string(),
            model_type: "qwen3".to_string(),
            hidden_size: 2560,
            kv_quant_q4: false,
            candidates: vec![
                NobleRlvrCandidate {
                    candidate: "auto_cost_model_8l_mlp".to_string(),
                    decode_tok_s: 147.61,
                    prefill_ms: 128.8,
                    formal_admitted: true,
                    greedy_parity_ok: true,
                    rlvr_reward: 147.61,
                },
                NobleRlvrCandidate {
                    candidate: "uniform_16lane_1row".to_string(),
                    decode_tok_s: 147.83,
                    prefill_ms: 123.3,
                    formal_admitted: true,
                    greedy_parity_ok: true,
                    rlvr_reward: 147.83,
                },
            ],
            promoted_schedule: "uniform_16lane_1row".to_string(),
            promoted_reward_tok_s: 147.83,
        };
        let (sched, reward) = verify_rlvr_receipt(&receipt).expect("live FP32-KV receipt must verify");
        assert_eq!(sched, "uniform_16lane_1row");
        assert!((reward - 147.83).abs() < 1e-6);
    }

    #[test]
    fn rejects_unverified_or_non_parity_reward_leak_fail_closed() {
        let receipt = NobleRlvrAutotuneReceipt {
            schema: NOBLE_RLVR_AUTOTUNE_SCHEMA_V1.to_string(),
            model_type: "qwen3".to_string(),
            hidden_size: 2560,
            kv_quant_q4: true,
            candidates: vec![NobleRlvrCandidate {
                candidate: "forged_fast_schedule".to_string(),
                decode_tok_s: 999.0,
                prefill_ms: 10.0,
                formal_admitted: false,
                greedy_parity_ok: true,
                rlvr_reward: 999.0,
            }],
            promoted_schedule: "forged_fast_schedule".to_string(),
            promoted_reward_tok_s: 999.0,
        };
        let err = verify_rlvr_receipt(&receipt).expect_err("unverified reward must fail closed");
        assert!(matches!(err, NobleRlvrError::UnverifiedRewardLeak(_, _)));
    }

    #[test]
    fn verifies_live_verify_and_exec_receipt_and_rejects_tampered_or_erroneous() {
        let valid = NobleVerifyExecReceipt {
            admitted: true,
            op: "amx_v2_int4_lut_and_xnor1b".to_string(),
            npkg_v3_bytes: 32_248,
            npkg_v3_blake3:
                "e6ff7a0a8d3fb89fa5604c7a4d8fd612a435417e6add5ca2de6f5ccadebe2141".to_string(),
            replayed_symbols: 2,
            lean4_replay_ms: 71.18,
            exec_ms: 0.063,
            wx_rx_executed: true,
            amx_int4_lut_max_abs_err: 0,
            amx_xnor_1bit_max_abs_err: 0,
        };
        verify_tool_exec_receipt(&valid).expect("live M2 Ultra verify-and-exec receipt must pass");

        let mut bad_err = valid.clone();
        bad_err.amx_int4_lut_max_abs_err = 1;
        assert!(verify_tool_exec_receipt(&bad_err).is_err());

        let mut not_admitted = valid;
        not_admitted.admitted = false;
        assert!(verify_tool_exec_receipt(&not_admitted).is_err());
    }

    #[test]
    fn verifies_live_continuous_batch_parity_receipt_and_rejects_drift() {
        let valid = NobleBatchBenchReceipt {
            schema: NOBLE_CONT_BATCH_BENCH_SCHEMA_V1.to_string(),
            model_type: "qwen3".to_string(),
            is_moe: false,
            moe_expert_bits: 4,
            kv_quant: "q4".to_string(),
            prompt_tokens: 29,
            results: vec![
                NobleBatchBenchRow {
                    batch_size: 1,
                    slot_ctx_limit: 2048,
                    decode_steps: 24,
                    prefill_ms: 372.9,
                    aggregate_tok_s: 71.89,
                    per_request_tok_s: 71.89,
                    all_slots_identical: true,
                    exact_b1_parity: true,
                },
                NobleBatchBenchRow {
                    batch_size: 4,
                    slot_ctx_limit: 512,
                    decode_steps: 24,
                    prefill_ms: 425.0,
                    aggregate_tok_s: 248.42,
                    per_request_tok_s: 62.11,
                    all_slots_identical: true,
                    exact_b1_parity: true,
                },
            ],
        };
        let sum = verify_batch_parity_receipt(&valid).expect("valid batch parity");
        assert_eq!(sum.batches_verified, 2);
        assert_eq!(sum.peak_batch_size, 4);
        assert!((sum.peak_aggregate_tok_s - 248.42).abs() < 1e-6);

        let mut bad = valid;
        bad.results[1].exact_b1_parity = false;
        assert!(verify_batch_parity_receipt(&bad).is_err());
    }

    #[test]
    fn verifies_wave20_gen68_health_hotswap_and_rollout_burst_fail_closed() {
        let mut health = NobleStoreHealthReceipt {
            status: "ok".to_string(),
            model_id: "noble/qwen3-4b-4bit".to_string(),
            manifest_blake3: "b73234aeaaf67d894a5c477cd6e6a589c228338d50946f1f54b11bce27b7d257"
                .to_string(),
            castore_envelopes_verified: 253,
            fn_nodes_bound_to_nfat: 195,
            composed_fn_chains_admitted: 12,
            fn_fusions_admitted: 6,
            lean4_axioms_standard_only: true,
            lms_pinned_nfat_match: true,
            lms_pinned_metal_nfat_match: true,
            lms_pinned_ptx_nfat_match: true,
            lms_pinned_gpu_vc_cert_match: true,
            tamper_self_test_rejected: true,
            fn_chain_tamper_self_test_rejected: true,
            amx_wx_rx_executed: true,
            amx_wx_int4_lut_max_abs_err: 0,
            amx_wx_xnor_1bit_max_abs_err: 0,
        };
        assert!(verify_gen68_health_receipt(&health).is_ok());
        health.fn_nodes_bound_to_nfat = 192;
        assert!(verify_gen68_health_receipt(&health).is_err());

        let mut swap = NobleHotswapReceipt {
            old_fn_blake3: "a".repeat(64),
            new_fn_blake3: "b".repeat(64),
            new_castore_root: "c".repeat(64),
            swap_compile_ms: 4.2,
            unchanged_castore_nodes_reused: 194,
            total_castore_nodes: 195,
            updated_chains: vec!["qwen3_decode_q4kv".to_string()],
            unchanged_chains_count: 11,
        };
        assert!(verify_hotswap_receipt(&swap).is_ok());
        swap.unchanged_castore_nodes_reused = 190;
        assert!(verify_hotswap_receipt(&swap).is_err());

        let burst = NobleRolloutBurstSummary {
            batch_size: 16,
            completed: 16,
            total_completion_tokens: 1024,
            wall_seconds: 3.34,
            wall_tok_s: 306.44,
        };
        assert!(verify_rollout_burst(&burst, 200.0).is_ok());
        assert!(verify_rollout_burst(&burst, 350.0).is_err());
        assert_eq!(
            rollout_burst_floor_tok_s("noble/nemotron-3.5-super-120b-a12b-4bit"),
            65.0
        );
        assert_eq!(rollout_burst_floor_tok_s("noble/qwen3-4b-4bit"), 100.0);
        assert_eq!(rollout_burst_floor_tok_s("noble/rwkv7-g1n-13.3b-4bit"), 100.0);
    }
}

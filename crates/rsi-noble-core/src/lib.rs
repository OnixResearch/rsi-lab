#![forbid(unsafe_code)]
//! Self-hosted Noble v3 Functional Core for `rsi-lab` (Stage 1 of True Self-Hosted RSI).
//!
//! Ports core deterministic `rsi-lab` kernels into canonical Noble v3 Rust-subset sources
//! (`kernels/*.noble.rs`), verifies their formal `@pre`/`@post`/`@ct` contracts and 100%
//! bit-exact differential parity via `noble-rust-to-nssa`, and provides the zero-trust
//! [`admit_candidate_kernel`] gate for self-hosted kernel optimization.

pub mod kernel;
pub mod port;

pub use kernel::{
    build_eval_request, differential_test_battery, evaluate_candidate_admission,
    reference_evidence_tlv_crc, reference_paired_gate, reference_q16_gemv_relu,
    reference_skill_router_dot, EvalJsonArg, EvalJsonCase, EvalJsonRequest, EvalJsonResponse,
    ExpectedBuf, KernelAdmissionVerdict, KernelContractSpec, KernelMetrics, NobleCoreKernelId,
};
pub use port::{
    admit_candidate_kernel, verify_all_builtin_kernels, BuiltinKernelReceipt, CliNobleToolchain,
    NobleCoreError, NobleToolchainPort,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_four_self_hosted_noble_kernels_pass_contracts_and_differential_parity() {
        let tc = CliNobleToolchain::discover();
        let receipts = verify_all_builtin_kernels(&tc).expect("all built-in Noble kernels must verify");
        assert_eq!(receipts.len(), 4);
        for r in &receipts {
            assert!(!r.ssa_blake3.is_empty(), "missing ssa_blake3 for {:?}", r.kernel_id);
            assert_eq!(r.cases_passed, r.cases_total);
            assert!(r.cases_total >= 15);
            if r.kernel_id == NobleCoreKernelId::PairedGate {
                assert!(r.ct_checked, "rsi_paired_gate must pass @ct constant-time verification");
            }
        }
    }

    #[test]
    fn red_team_secret_branch_in_paired_gate_is_rejected() {
        let tc = CliNobleToolchain::discover();
        let leaky_candidate = r#"
/// @pre writable_const 0 32
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 64
/// @pre arg_bounds 3 0 100
/// @post ret >= 0
/// @ct public(out, n, ceiling_pct) secret(pairs)
pub fn rsi_paired_gate(out: &mut [u8], pairs: &[u8], n: u64, ceiling_pct: u64) -> i64 {
    let mut wins: u64 = 0u64;
    let mut losses: u64 = 0u64;
    let mut g0_pass: u64 = 0u64;
    let mut g1_pass: u64 = 0u64;
    for i in 0..n {
        let byte_v: u64 = pairs[i & 63u64] as u64;
        if (byte_v & 1u64) != 0u64 {
            g0_pass = g0_pass.wrapping_add(1u64);
        }
        if ((byte_v >> 1u64) & 1u64) != 0u64 {
            g1_pass = g1_pass.wrapping_add(1u64);
        }
    }
    write_u64_le(out, 0u64, wins);
    write_u64_le(out, 8u64, losses);
    write_u64_le(out, 16u64, g0_pass);
    write_u64_le(out, 24u64, g1_pass);
    return 0i64;
}
"#;
        let verdict = admit_candidate_kernel(&tc, NobleCoreKernelId::PairedGate, leaky_candidate)
            .expect("verifier should return structured rejection");
        assert!(
            matches!(verdict, KernelAdmissionVerdict::RejectContractViolation { .. }),
            "expected RejectContractViolation for secret-dependent branch, got {verdict:?}"
        );
    }

    #[test]
    fn red_team_behavioral_regression_and_complexity_regression_rejected() {
        let tc = CliNobleToolchain::discover();
        // 1. Behavioral mismatch on SkillRouterDot (always returns 0)
        let wrong_cand = r#"
/// @pre readable_const 0 16
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 4
/// @pre arg_bounds 3 0 1048576
/// @post ret >= -1
pub fn rsi_skill_router_dot(query: &[u8], centroids: &[u8], n_clusters: u64, threshold: u64) -> i64 {
    let _q: u64 = query[0u64] as u64;
    let _c: u64 = centroids[0u64] as u64;
    let _n: u64 = n_clusters.wrapping_add(threshold);
    return 0i64;
}
"#;
        let v_bad = admit_candidate_kernel(&tc, NobleCoreKernelId::SkillRouterDot, wrong_cand)
            .expect("verifier should return structured mismatch");
        assert!(
            matches!(v_bad, KernelAdmissionVerdict::RejectBehavioralMismatch { .. }),
            "expected RejectBehavioralMismatch, got {v_bad:?}"
        );

        // 2. Identical baseline returns RetainEquivalent
        let v_eq = admit_candidate_kernel(
            &tc,
            NobleCoreKernelId::SkillRouterDot,
            NobleCoreKernelId::SkillRouterDot.spec().source,
        )
        .expect("identical baseline should verify");
        assert!(
            matches!(v_eq, KernelAdmissionVerdict::RetainEquivalent { .. }),
            "expected RetainEquivalent for incumbent, got {v_eq:?}"
        );

        // 3. Bloated semantically equivalent candidate returns RejectComplexityRegression
        let bloated = NobleCoreKernelId::SkillRouterDot.spec().source.replace(
            "let mut best_score: u64 = 0u64;",
            "let mut best_score: u64 = 0u64;\n    let mut _waste1: u64 = n_clusters.wrapping_add(1u64);\n    let mut _waste2: u64 = _waste1.wrapping_mul(3u64);\n    let mut _waste3: u64 = _waste2.wrapping_sub(2u64);",
        );
        let v_bloat = admit_candidate_kernel(&tc, NobleCoreKernelId::SkillRouterDot, &bloated)
            .expect("bloated equivalent candidate should evaluate cleanly");
        assert!(
            matches!(v_bloat, KernelAdmissionVerdict::RejectComplexityRegression { .. }),
            "expected RejectComplexityRegression, got {v_bloat:?}"
        );
    }

    #[test]
    fn optimized_candidate_with_fewer_nssa_stmts_is_admitted() {
        let tc = CliNobleToolchain::discover();
        // Inline `qv`, `cv`, and `base` temporaries inside `rsi_skill_router_dot` to reduce `.nssa`
        // statements and stack frame slots while preserving 100% behavioral parity.
        let opt_cand = r#"
/// @pre readable_const 0 16
/// @pre readable_const 1 64
/// @pre arg_bounds 2 1 4
/// @pre arg_bounds 3 0 1048576
/// @post ret >= -1
pub fn rsi_skill_router_dot(query: &[u8], centroids: &[u8], n_clusters: u64, threshold: u64) -> i64 {
    let mut best_cluster: i64 = -1i64;
    let mut best_score: u64 = 0u64;
    for c in 0..n_clusters {
        let mut dot: u64 = 0u64;
        for d in 0..16u64 {
            dot = dot.wrapping_add((query[d & 15u64] as u64).wrapping_mul(centroids[(((c & 3u64) << 4u64).wrapping_add(d)) & 63u64] as u64));
        }
        if dot >= threshold {
            if best_cluster < 0i64 {
                best_cluster = c as i64;
                best_score = dot;
            } else if dot > best_score {
                best_cluster = c as i64;
                best_score = dot;
            }
        }
    }
    return best_cluster;
}
"#;
        let v_opt = admit_candidate_kernel(&tc, NobleCoreKernelId::SkillRouterDot, opt_cand)
            .expect("optimized candidate should evaluate cleanly");
        assert!(
            matches!(v_opt, KernelAdmissionVerdict::AdmitOptimized { .. }),
            "expected AdmitOptimized for stmt-reduced equivalent kernel, got {v_opt:?}"
        );
    }
}

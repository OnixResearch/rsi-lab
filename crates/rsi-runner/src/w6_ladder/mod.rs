#![forbid(unsafe_code)]

//! Sprint 22 Flagship Wave `W6`: Calibrated Short-Output Rust Ladder (`RustLadder-8`).

pub mod families;
pub mod spec;
pub mod stats;
pub mod verifier;

pub use families::{
    W6Task, arm_0d_select_candidate, build_w6_dev_splits, build_w6_eval_fresh_split, hash_task_pool,
};
pub use spec::{
    DEFAULT_W6_SPEC_PATH, W6Family, W6KnobPreset, W6KnobTuple, W6Spec, W6Split, W6VerdictInputs,
    evaluate_w6_verdict,
};
pub use stats::{
    W6FamilyBreadth, W6PairedBinaryStats, build_arm4_stratum_derangement,
    cell_sign_flip_permutation_p1, clopper_pearson_95, compute_three_state_transition_matrix,
    compute_w6_family_breadth, compute_w6_paired_stats, newcombe_method10_paired_95,
};
pub use verifier::{
    W6KillSuiteReport, W6VerifyOutcome, literal_masked_3shingles, rename_rust_fn_ident,
    run_w6_hygiene_audit, run_w6_kill_controls, run_w6_red_team_suite, verify_w6_candidate,
};

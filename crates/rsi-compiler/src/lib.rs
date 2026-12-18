//! Pure-Rust closed-form residual head compiler (`editgate/residual_compiler.py`)
//! and opt-in FP32 erase-before-write delta-rule associative residual (`#163`).

pub mod associative;
pub mod compiler;
pub mod derive_world_manifest;
pub mod error;
pub mod linalg;
pub mod projection;
pub mod residual_head;
pub mod safetensors;

pub use associative::{
    DeltaRuleAssociativeConfig, DeltaRuleAssociativeState, SurpriseGatedSidecarConfig,
    compute_top2_margin,
};
pub use compiler::{
    AnchorScope, AnchorTarget, BinaryTargetMode, CompileConfig, CompileOutput, DEFAULT_ALPHA,
    DEFAULT_MC_DP_THRESH, DEFAULT_ORTH_DW_K, DEFAULT_REWEIGHT_BOOST, DEFAULT_REWEIGHT_MARGIN_FLOOR,
    DEFAULT_REWEIGHT_PASSES, DEFAULT_RIDGE_LAMBDA, DEFAULT_W_FAIL, DEFAULT_W_OK, EpNorm,
    PriorMultiCaptureSpec, TargetSource, TargetType, TruncatedFactors, VerifiedPriorCapture,
    compile_role_residual_head, load_actor_lookup, truncate_weight_matrix_f64,
    verify_prior_multi_capture,
};
pub use derive_world_manifest::{
    COMPILED_SKILL_MANIFEST_SCHEMA_V1, CompiledSkillDeriveWorldManifestV1, MAX_COMPILED_SKILL_RANK,
};
pub use error::{CompilerError, Result};
pub use linalg::{
    ThinSvd, canonicalize_svd_signs, cholesky_factor_f64, cholesky_solve_f64, frobenius_norm_f64,
    matmul_a_bt_f64, matmul_at_b_f64, matmul_f64, orthogonalize_columns_f64, svd_thin_f64,
    transpose_f64,
};
pub use projection::{HeadCfg, LayerNorm1d, LinearLayer, ProjectionHead, ProjectionMeta, gelu_f32};
pub use residual_head::{
    CONTEXT_RESIDUAL_FORMAT, DEFAULT_RANK, DEFAULT_SEED, OBS_4PHASE_ROUTES,
    RESIDUAL_COMPILER_SCHEMA, RESIDUAL_META_FILE, RESIDUAL_WEIGHTS_FILE, ResidualHead,
    ResidualHeadConfig, ResidualRoutingMode, SavedResidual, VALID_CONTEXT_ROUTES,
    build_bundle_training_metadata, classify_multi_root_obs_phase, context_route,
    context_route_for_mode, decision_route, decision_route_for_mode, load_compiled_residual,
    residual_state_sha256, save_compiled_residual, validate_routes, validate_routes_for_mode,
};
pub use safetensors::{DType, SafeTensorsFile, TensorData, sha256_bytes, sha256_file};

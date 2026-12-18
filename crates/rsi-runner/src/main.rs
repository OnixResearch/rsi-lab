//! Unified `rsi-run` pure-Rust CLI binary replacing active Stage 2 Python scripts.

use anyhow::{Result, bail};
use clap::{Args, Parser, Subcommand};
use rsi_runner::arch16_quad_pillar::{
    Arch16QuadPillarConfig, DEFAULT_ARCH16_QUAD_PILLAR_ROOT, DEFAULT_Z9_DEV_TRAIN,
    DEFAULT_Z9_DEV_VAL, DEFAULT_Z9_EVAL_N, DEFAULT_Z9_EXPERT_HIDDEN_DIM,
    DEFAULT_Z9_GPU_WALL_CAP_SECS, DEFAULT_Z9_QWEN3_MAX_NEW_TOKENS, DEFAULT_Z9_RWKV7_MAX_NEW_TOKENS,
    DEFAULT_Z9_SEED, DEFAULT_Z9_STAGE_B_STEPS, assert_writable_arch16_quad_pillar_dir,
    disabled_report as arch16_quad_pillar_disabled_report, run_arch16_quad_pillar,
};
use rsi_runner::autonomous_loop::{
    AutonomousLoopConfig, DEFAULT_AUTONOMOUS_LOOP_SEED, DEFAULT_AUTONOMOUS_MAX_NEW_TOKENS,
    DEFAULT_DEV_SKILL_TASKS_PER_SPLIT, DEFAULT_HIDDEN_LENGTH_TASKS_PER_SIZE,
    DEFAULT_HIDDEN_SKILL_TASKS_PER_SPLIT, DEFAULT_MAX_EVALS_PER_GEN,
    disabled_report as autonomous_loop_disabled_report, run_autonomous_loop,
};
use rsi_runner::backend::CachedFixtureBackend;
use rsi_runner::behavior_tree::{
    BehaviorTreeConfig, DEFAULT_BEHAVIOR_TREE_SEED, DEFAULT_BT_MAX_NEW_TOKENS,
    DEFAULT_DEV_EPISODES, DEFAULT_HIDDEN_ADVERSARIAL, DEFAULT_HIDDEN_COMPOSITIONAL,
    DEFAULT_HIDDEN_IN_DIST, disabled_report as behavior_tree_disabled_report, run_behavior_tree,
};
use rsi_runner::continual_multitask::{TaskAAnchorSet, select_continual_round};
use rsi_runner::continual_stack3::{
    Stack3SlotSpec, default_stack3_slots, select_continual_stack3_round,
    train_continual_stack3_round,
};
use rsi_runner::cross_model_lockbox::{
    CrossModelLockboxConfig, DEFAULT_CROSS_MODEL_MAX_NEW_TOKENS, DEFAULT_CROSS_MODEL_MAX_ROUNDS,
    DEFAULT_CROSS_MODEL_RUN_ROOT, DEFAULT_CROSS_MODEL_WALL_CAP_SECS,
    DEFAULT_INKLING_PARALLEL_SLOTS, DEFAULT_QWEN3_BATCH_SIZE, assert_writable_cross_model_out_path,
    disabled_report as cross_model_lockbox_disabled_report, run_cross_model_lockbox,
};
use rsi_runner::deep_weight_shootout::{
    DEFAULT_W1_BATCH_SIZE, DEFAULT_W1_EVIDENCE_OUT, DEFAULT_W1_GPU_CAP_SECS,
    DEFAULT_W1_MAX_NEW_TOKENS, DEFAULT_W1_SEED, DeepWeightShootoutConfig,
    assert_writable_w1_evidence_path, disabled_report as deep_weight_shootout_disabled_report,
    run_deep_weight_shootout,
};
use rsi_runner::eat_swarm::{
    DEFAULT_EAT_BENCH_ITERS, DEFAULT_EAT_EVALS_PER_ROUND, DEFAULT_EAT_ROUNDS, DEFAULT_EAT_SEED,
    DEFAULT_EAT_TOKENS_PER_ROUND, DEFAULT_EAT_WARMUP_ITERS, EatSwarmConfig,
    disabled_report as eat_disabled_report, run_eat_swarm,
};
use rsi_runner::egglog_equiv::{
    DEFAULT_E1_INKLING_PARALLEL_SLOTS, DEFAULT_E1_QWEN3_BATCH_SIZE, DEFAULT_EGGLOG_EQUIV_RUN_ROOT,
    DEFAULT_EGGLOG_MAX_NEW_TOKENS as DEFAULT_EGGLOG_EQUIV_MAX_NEW_TOKENS,
    DEFAULT_EGGLOG_MAX_ROUNDS, DEFAULT_EGGLOG_WALL_CAP_SECS, EgglogEquivLockboxConfig,
    disabled_report as egglog_equiv_disabled_report, run_egglog_equiv_lockbox,
};
use rsi_runner::egglog_equiv_v2::{
    DEFAULT_E4_INKLING_PARALLEL_SLOTS, DEFAULT_E4_MAX_ROUNDS, DEFAULT_E4_NOTHINK_MAX_NEW_TOKENS,
    DEFAULT_E4_QWEN3_BATCH_SIZE, DEFAULT_E4_RUN_ROOT, DEFAULT_E4_THINKING_EFFORT,
    DEFAULT_E4_THINKING_MAX_NEW_TOKENS, DEFAULT_E4_WALL_CAP_SECS, EgglogEquivV2Config,
    disabled_report as egglog_equiv_v2_disabled_report, run_egglog_equiv_v2,
};
use rsi_runner::egglog_equiv_v3::{
    DEFAULT_E4B_INKLING_PARALLEL_SLOTS, DEFAULT_E4B_MAX_ROUNDS, DEFAULT_E4B_NOTHINK_MAX_NEW_TOKENS,
    DEFAULT_E4B_QWEN3_BATCH_SIZE, DEFAULT_E4B_RUN_ROOT, DEFAULT_E4B_STAGE1_THINK_MAX_TOKENS,
    DEFAULT_E4B_STAGE2_CODE_MAX_TOKENS, DEFAULT_E4B_THINKING_EFFORT_LEVEL,
    DEFAULT_E4B_WALL_CAP_SECS, EgglogEquivV3Config,
    disabled_report as egglog_equiv_v3_disabled_report, run_egglog_equiv_v3,
};
use rsi_runner::egglog_equiv_v4::{
    DEFAULT_E5_INKLING_PARALLEL_SLOTS, DEFAULT_E5_MAX_ROUNDS, DEFAULT_E5_NOTHINK_MAX_NEW_TOKENS,
    DEFAULT_E5_QWEN3_BATCH_SIZE, DEFAULT_E5_RUN_ROOT, DEFAULT_E5_STAGE1_THINK_MAX_TOKENS,
    DEFAULT_E5_STAGE2_CODE_MAX_TOKENS, DEFAULT_E5_THINKING_EFFORT_LEVEL, DEFAULT_E5_WALL_CAP_SECS,
    EgglogEquivV4Config, disabled_report as egglog_equiv_v4_disabled_report, run_egglog_equiv_v4,
};
use rsi_runner::egglog_skills::{
    DEFAULT_EGGLOG_EXPERT_HIDDEN_DIM, DEFAULT_EGGLOG_MAX_CANDIDATES,
    DEFAULT_EGGLOG_MAX_NEW_TOKENS as DEFAULT_EGGLOG_SKILLS_MAX_NEW_TOKENS,
    DEFAULT_EGGLOG_SKILLS_ROOT, DEFAULT_EGGLOG_SKILLS_SEED, EgglogSkillsConfig,
    disabled_report as egglog_skills_disabled_report, run_egglog_skills,
};
use rsi_runner::egglog_skills_v2::{
    DEFAULT_EGGLOG_V2_EXPERT_HIDDEN_DIM, DEFAULT_EGGLOG_V2_MAX_CANDIDATES,
    DEFAULT_EGGLOG_V2_MAX_NEW_TOKENS, DEFAULT_EGGLOG_V2_ROOT, DEFAULT_EGGLOG_V2_SEED,
    EgglogSkillsV2Config, disabled_report_v2 as egglog_skills_v2_disabled_report,
    run_egglog_skills_v2,
};
use rsi_runner::envlab_lockbox::{
    NontrivialLockboxSealConfig, discover_envlab_bin, evaluate_cpu_policy_on_public_tasks,
    invoke_export_rsi_tasks, invoke_grade_rsi_submission, load_and_verify_public_tasks,
    seal_nontrivial_lockbox, verify_envlab_grade_receipt,
};
#[cfg(feature = "cuda")]
use rsi_runner::envlab_lockbox::{
    build_rsi_submission, collect_public_tasks_texts, evaluate_model_on_public_tasks,
    write_records_jsonl,
};
use rsi_runner::epistemic_foraging::{
    ContinualTrainOptions, EPISTEMIC_CONTINUAL_TRAIN_SPLIT_ID,
    EPISTEMIC_SELF_REPAIR_TRAIN_COHORT_SEEDS, EPISTEMIC_TRAIN_COHORT_SEEDS,
    EPISTEMIC_TRAIN_EPISODES_PER_COHORT, EpistemicLockboxEvalConfig, EpistemicSlotSpec,
    MnemePortConfig, PrepareContinualOptions, default_continual_slots, default_epistemic_slots,
    evaluate_and_grade_epistemic_lockbox, init_epistemic_campaign,
    init_epistemic_campaign_with_metadata, load_staged_parent_residual,
    prepare_epistemic_round_with, record_epistemic_campaign_result, train_epistemic_round_with,
};
use rsi_runner::epistemic_foraging_v2::{
    DEFAULT_MAX_FROBENIUS_NORM, EPISTEMIC_V2_LOCKBOX_V1_ID, EpistemicV2DevEvalOpts,
    EpistemicV2LockboxArmConfig, EpistemicV2SlotSpec, EpistemicV2TrainOpts,
    closeout_epistemic_v2_unobserved, default_epistemic_v2_slots, eval_epistemic_v2_dev_with_opts,
    grade_epistemic_v2_lockbox_traces, init_epistemic_v2_campaign,
    record_epistemic_v2_campaign_result, run_epistemic_v2_lockbox_arm,
    train_epistemic_v2_round_with_opts,
};
use rsi_runner::fleet::{
    SparkSshDispatchConfig, build_ssh_dispatch_argv, default_candidate_shards, merge_val_run_dir,
    parse_int_csv, parse_shard_specs, verify_fleet_custody,
};
use rsi_runner::gen3_diag::run_gen3_train_diagnostics;
use rsi_runner::godel_corpus_c2::{
    DEFAULT_C2_CUDA_KERNEL_REV, DEFAULT_C2_DIFF_VECTORS, DEFAULT_C2_EMISSIONS_PER_AGENT,
    DEFAULT_C2_EVIDENCE_OUT, DEFAULT_C2_NOBLE_COMMIT, DEFAULT_C2_SEED, DEFAULT_C2_SWARM_AGENTS,
    GodelCorpusC2Config, assert_writable_c2_evidence_path,
    disabled_report as godel_corpus_c2_disabled_report, run_godel_corpus_c2,
};
use rsi_runner::grow_consolidate::{
    DEFAULT_EXPERT_HIDDEN_DIM, DEFAULT_GROW_CONSOLIDATE_ROOT, DEFAULT_GROW_MAX_CANDIDATES,
    DEFAULT_GROW_MAX_NEW_TOKENS, DEFAULT_GROW_SEED, GrowConsolidateConfig,
    disabled_report as grow_consolidate_disabled_report, run_grow_consolidate,
};
use rsi_runner::hard_frontier_bench::{
    DEFAULT_H1_DATASET_DIR, DEFAULT_H1_DIFF_FUZZ_PROBES, DEFAULT_H1_INKLING_PARALLEL_SLOTS,
    DEFAULT_H1_MANIFEST_PATH, DEFAULT_H1_MAX_NEW_TOKENS, DEFAULT_H1_PYTHON_BIN,
    DEFAULT_H1_QWEN3_BATCH_SIZE, DEFAULT_H1_RUN_ROOT, DEFAULT_H1_RUSTC_BIN,
    DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS, DEFAULT_H1_RWKV7_MAX_NEW_TOKENS,
    DEFAULT_H1_SANDBOX_MEM_MB, DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS, DEFAULT_H1_WALL_CAP_SECS,
    HardFrontierBenchConfig, assert_writable_h1_path,
    disabled_report as hard_frontier_bench_disabled_report, run_hard_frontier_bench,
};
use rsi_runner::hard_frontier_rsi::{
    DEFAULT_H2_CUMULATIVE_GPU_CAP_SECS, DEFAULT_H2_DATASET_DIR, DEFAULT_H2_DIFF_FUZZ_PROBES,
    DEFAULT_H2_EXPERT_HIDDEN_DIM, DEFAULT_H2_INKLING_PARALLEL_SLOTS, DEFAULT_H2_LM_HEAD_ROUNDS,
    DEFAULT_H2_MANIFEST_PATH, DEFAULT_H2_MAX_NEW_TOKENS, DEFAULT_H2_MAX_REPAIR_ROUNDS,
    DEFAULT_H2_PYTHON_BIN, DEFAULT_H2_QWEN3_BATCH_SIZE, DEFAULT_H2_RUN_ROOT, DEFAULT_H2_RUSTC_BIN,
    DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS, DEFAULT_H2_RWKV7_BATCH_SIZE,
    DEFAULT_H2_RWKV7_MAX_NEW_TOKENS, DEFAULT_H2_SANDBOX_MEM_MB, DEFAULT_H2_SEED,
    DEFAULT_H2_SUBPROCESS_TIMEOUT_SECS, DEFAULT_H2_TRACK_B_GPU_BUDGET_SECS, DEFAULT_H2B_RUN_ROOT,
    HardFrontierRsiConfig, disabled_report as hard_frontier_rsi_disabled_report,
    run_hard_frontier_rsi,
};
use rsi_runner::hard_frontier_v3::{
    DEFAULT_H3_CPU_EVAL_WORKERS, DEFAULT_H3_CUMULATIVE_GPU_CAP_SECS, DEFAULT_H3_DATASET_DIR,
    DEFAULT_H3_DIFF_FUZZ_PROBES, DEFAULT_H3_INKLING_PARALLEL_SLOTS, DEFAULT_H3_MANIFEST_PATH,
    DEFAULT_H3_PYTHON_BIN, DEFAULT_H3_QWEN3_TRACK_A_BATCH_SIZE,
    DEFAULT_H3_QWEN3_TRACK_B_BATCH_SIZE, DEFAULT_H3_RUN_ROOT, DEFAULT_H3_RUSTC_BIN,
    DEFAULT_H3_RUSTC_COMPILE_TIMEOUT_SECS, DEFAULT_H3_SANDBOX_MEM_MB, DEFAULT_H3_SEED,
    DEFAULT_H3_SUBPROCESS_TIMEOUT_SECS, DEFAULT_H3_THINK_EFFORT_LEVEL,
    DEFAULT_H3_THINK_STAGE1_MAX_TOKENS, DEFAULT_H3_THINK_STAGE2_MAX_TOKENS,
    DEFAULT_H3_TRACK_A_GPU_CAP_SECS, DEFAULT_H3_TRACK_A_MAX_NEW_TOKENS,
    DEFAULT_H3_TRACK_A_REPAIR_MAX_TASKS, DEFAULT_H3_TRACK_B_MAX_NEW_TOKENS,
    DEFAULT_H3_TRACK_B_REPAIR_MAX_TASKS, HardFrontierV3Config,
    disabled_report as hard_frontier_v3_disabled_report, run_hard_frontier_v3,
};
use rsi_runner::hw46_unified_attrib_u3::{
    DEFAULT_U3_CPU_ENUM_BUDGET_MS, DEFAULT_U3_CPU_ENUM_THREADS, DEFAULT_U3_GPU_WALL_CAP_SECS,
    DEFAULT_U3_INKLING_SLOTS, DEFAULT_U3_MAX_CODE_TOKENS, DEFAULT_U3_MAX_THINK_TOKENS,
    DEFAULT_U3_NOBLE_COMMIT, DEFAULT_U3_OUT_PATH, DEFAULT_U3_QWEN3_BATCH_SIZE, DEFAULT_U3_SEED,
    Hw46UnifiedAttribU3Config, hw46_unified_attrib_u3_disabled_report, run_hw46_unified_attrib_u3,
};
use rsi_runner::hybrid_mix::{
    DEFAULT_HYBRID_EXPERT_HIDDEN_DIM, DEFAULT_HYBRID_MIX_ROOT, DEFAULT_HYBRID_MIX_SEED,
    DEFAULT_HYBRID_MIX_V2_ROOT, DEFAULT_HYBRID_MIX_V3_ROOT, DEFAULT_HYBRID_MIX_V4_ROOT,
    DEFAULT_HYBRID_QWEN3_MAX_NEW_TOKENS, DEFAULT_HYBRID_RWKV7_MAX_NEW_TOKENS, HybridMixConfig,
    disabled_report_for_all as hybrid_mix_disabled_report_for_all, run_hybrid_mix,
};
use rsi_runner::hybrid_mix_v5::{
    DEFAULT_HYBRID_MIX_V5_ROOT, DEFAULT_HYBRID_MIX_V5_SEED, DEFAULT_Y8_TRACK_C_DEV_TRAIN,
    DEFAULT_Y8_TRACK_C_DEV_VAL, DEFAULT_Y8_TRACK_C_DSL_MAX_TOKENS, DEFAULT_Y8_TRACK_C_EVAL,
    HybridMixV5Config, assert_writable_hybrid_mix_v5_dir, disabled_report_v5, run_hybrid_mix_v5,
};
use rsi_runner::latent_bridge::{
    DEFAULT_DEV_TRAIN_PER_REGIME, DEFAULT_DEV_VAL_PER_REGIME, DEFAULT_LATENT_BRIDGE_ROOT,
    LatentBridgeConfig, assert_writable_latent_bridge_dir,
    disabled_report as latent_bridge_disabled_report, run_latent_bridge,
};
use rsi_runner::latent_comms::{
    DEFAULT_ANSWER_MAX_TOKENS, DEFAULT_DEV_PER_REGIME, DEFAULT_EVAL_PER_REGIME,
    DEFAULT_LATENT_COMMS_ROOT, DEFAULT_LATENT_COMMS_SEED, DEFAULT_TEXT_COMM_MAX_TOKENS,
    LatentCommsConfig, assert_writable_latent_comms_dir,
    disabled_report as latent_comms_disabled_report, run_latent_comms,
};
use rsi_runner::latent_commutativity_z15::{
    DEFAULT_Z15_GPU_WALL_CAP_SECS, DEFAULT_Z15_LORA_GRAD_ACCUM, DEFAULT_Z15_LORA_RANK,
    DEFAULT_Z15_NOBLE_COMMIT, DEFAULT_Z15_NOBLE_MAX_TOK, DEFAULT_Z15_OUT_PATH,
    DEFAULT_Z15_QWEN_TEXT_MAX_TOK, DEFAULT_Z15_SEED, DEFAULT_Z15_TRACK_B_LORA_STEPS,
    DEFAULT_Z15_TRACK_C_LORA_STEPS, LatentCommutativityZ15Config,
    disabled_report as latent_commutativity_z15_disabled_report, run_latent_commutativity_z15,
};
use rsi_runner::latent_experience_z14::{
    DEFAULT_Z14_CPU_THREADS, DEFAULT_Z14_GPU_WALL_CAP_SECS, DEFAULT_Z14_LORA_GRAD_ACCUM,
    DEFAULT_Z14_LORA_RANK, DEFAULT_Z14_LORA_STEPS, DEFAULT_Z14_MAX_TOK_PATCH,
    DEFAULT_Z14_MAX_TOK_Q, DEFAULT_Z14_OUT_PATH, DEFAULT_Z14_QWEN_TEXT_MAX_TOK, DEFAULT_Z14_SEED,
    LatentExperienceZ14Config, disabled_report as latent_experience_z14_disabled_report,
    run_latent_experience_z14,
};
use rsi_runner::latent_killswitch_z16::{
    DEFAULT_Z16_GPU_WALL_CAP_SECS, DEFAULT_Z16_LORA_GRAD_ACCUM, DEFAULT_Z16_LORA_RANK,
    DEFAULT_Z16_NOBLE_COMMIT, DEFAULT_Z16_NOBLE_MAX_TOK, DEFAULT_Z16_OUT_PATH, DEFAULT_Z16_SEED,
    DEFAULT_Z16_TRACK_A_LORA_STEPS, DEFAULT_Z16_TRACK_B_LORA_STEPS, DEFAULT_Z16_TRACK_C_LORA_STEPS,
    LatentKillswitchZ16Config, disabled_report as latent_killswitch_z16_disabled_report,
    run_latent_killswitch_z16,
};
use rsi_runner::latent_multihop_lockbox::{
    DEFAULT_LATENT_MULTIHOP_LOCKBOX_ROOT, DEFAULT_Z7_DEV_TRAIN, DEFAULT_Z7_DEV_VAL,
    DEFAULT_Z7_DSL_MAX_TOKENS, DEFAULT_Z7_GPU_WALL_CAP_SECS, DEFAULT_Z7_SEED,
    DEFAULT_Z7_STAGE_B_STEPS, DEFAULT_Z7_TEXT_MAX_TOKENS, LatentMultiHopLockboxConfig,
    assert_writable_latent_multihop_lockbox_dir,
    disabled_report as latent_multihop_lockbox_disabled_report, run_latent_multihop_lockbox,
};
use rsi_runner::latent_nonlinear::{
    DEFAULT_LATENT_NONLINEAR_ROOT, DEFAULT_Z8_GPU_WALL_CAP_SECS, DEFAULT_Z8_SEED,
    DEFAULT_Z8_TRACK_A_DEV_TRAIN, DEFAULT_Z8_TRACK_A_DEV_VAL, DEFAULT_Z8_TRACK_A_DSL_MAX_TOKENS,
    DEFAULT_Z8_TRACK_A_EVAL, DEFAULT_Z8_TRACK_A_MLP_STEPS, DEFAULT_Z8_TRACK_A_STAGE_B_STEPS,
    DEFAULT_Z8_TRACK_B_DEV_TRAIN, DEFAULT_Z8_TRACK_B_DEV_VAL, DEFAULT_Z8_TRACK_B_EVAL,
    DEFAULT_Z8_TRACK_B_FILLER_TOKENS, DEFAULT_Z8_TRACK_B_MLP_STEPS,
    DEFAULT_Z8_TRACK_B_STAGE_B_STEPS, LatentNonlinearConfig, assert_writable_latent_nonlinear_dir,
    disabled_report as latent_nonlinear_disabled_report, run_latent_nonlinear,
};
use rsi_runner::latent_pact_exec_z13::{
    DEFAULT_Z13_CPU_THREADS, DEFAULT_Z13_GPU_WALL_CAP_SECS, DEFAULT_Z13_MAX_TOK_H3B,
    DEFAULT_Z13_MAX_TOK_PATCH, DEFAULT_Z13_OUT_PATH, DEFAULT_Z13_QWEN_TEXT_MAX_TOK,
    DEFAULT_Z13_SEED, LatentPactExecZ13Config,
    disabled_report as latent_pact_exec_z13_disabled_report, run_latent_pact_exec_z13,
};
use rsi_runner::latent_rsi::{
    DEFAULT_LATENT_RSI_ROOT, DEFAULT_LATENT_RSI_SEED, DEFAULT_PART_A_STAGE_B_STEPS,
    DEFAULT_PART_B_DEV_TRAIN, DEFAULT_PART_B_DEV_VAL, DEFAULT_PART_B_DSL_MAX_TOKENS,
    DEFAULT_PART_B_EVAL, DEFAULT_PART_B_STAGE_B_STEPS, DEFAULT_PART_B_TEXT_SUMMARY_TOKENS,
    DEFAULT_Z5_GPU_WALL_CAP_SECS, LatentRsiConfig, assert_writable_latent_rsi_dir,
    disabled_report as latent_rsi_disabled_report, run_latent_rsi,
};
use rsi_runner::latent_sleep_lockbox::{
    DEFAULT_LATENT_SLEEP_LOCKBOX_ROOT, DEFAULT_Z10_DEV_TRAIN, DEFAULT_Z10_DEV_VAL,
    DEFAULT_Z10_DSL_MAX_TOKENS, DEFAULT_Z10_EXPERT_HIDDEN_DIM, DEFAULT_Z10_GPU_WALL_CAP_SECS,
    DEFAULT_Z10_SEED, DEFAULT_Z10_SLEEP_DEV_TASKS, DEFAULT_Z10_STAGE_B_STEPS,
    DEFAULT_Z10_TEXT_MAX_TOKENS, LatentSleepLockboxConfig,
    assert_writable_latent_sleep_lockbox_dir,
    disabled_report as latent_sleep_lockbox_disabled_report, run_latent_sleep_lockbox,
};
use rsi_runner::latent_sleep_lockbox_v3::{
    DEFAULT_LATENT_SLEEP_LOCKBOX_V3_ROOT, DEFAULT_Z11_DEV_TRAIN, DEFAULT_Z11_DEV_VAL,
    DEFAULT_Z11_DSL_MAX_TOKENS, DEFAULT_Z11_EXPERT_HIDDEN_DIM, DEFAULT_Z11_GPU_WALL_CAP_SECS,
    DEFAULT_Z11_SEED, DEFAULT_Z11_SLEEP_DEV_TASKS, DEFAULT_Z11_STAGE_B_STEPS,
    DEFAULT_Z11_TEXT_MAX_TOKENS, LatentSleepLockboxV3Config,
    assert_writable_latent_sleep_lockbox_v3_dir,
    disabled_report as latent_sleep_lockbox_v3_disabled_report, run_latent_sleep_lockbox_v3,
};
use rsi_runner::latent_supremacy::{
    DEFAULT_LATENT_SUPREMACY_ROOT, DEFAULT_LATENT_SUPREMACY_SEED, DEFAULT_Z6_DEV_TRAIN,
    DEFAULT_Z6_DEV_VAL, DEFAULT_Z6_DSL_MAX_TOKENS, DEFAULT_Z6_EVAL, DEFAULT_Z6_GPU_WALL_CAP_SECS,
    DEFAULT_Z6_STAGE_B_STEPS, DEFAULT_Z6_TEXT_16_TOKENS, DEFAULT_Z6_TEXT_32_TOKENS,
    LatentSupremacyConfig, assert_writable_latent_supremacy_dir,
    disabled_report as latent_supremacy_disabled_report, run_latent_supremacy,
};
use rsi_runner::latent_swe_bridge_z12::{
    DEFAULT_Z12_CPU_THREADS, DEFAULT_Z12_GPU_WALL_CAP_SECS, DEFAULT_Z12_MAX_TOK_BIT,
    DEFAULT_Z12_MAX_TOK_SWE, DEFAULT_Z12_NLL_MAX_TOK, DEFAULT_Z12_OUT_PATH, DEFAULT_Z12_SEED,
    DEFAULT_Z12_SWARM_B, LatentSweBridgeZ12Config,
    disabled_report as latent_swe_bridge_z12_disabled_report, run_latent_swe_bridge_z12,
};
use rsi_runner::latent_telepathy::{
    DEFAULT_DEV_TRAIN_EPISODES, DEFAULT_DEV_VAL_EPISODES, DEFAULT_EQUAL_TEXT_MAX_TOKENS,
    DEFAULT_EVAL_EPISODES, DEFAULT_GPU_WALL_CAP_SECS, DEFAULT_LATENT_TELEPATHY_ROOT,
    DEFAULT_STAGE_B_STEPS, DEFAULT_TELEPATHY_SEED, LatentTelepathyConfig,
    assert_writable_latent_telepathy_dir, disabled_report as latent_telepathy_disabled_report,
    run_latent_telepathy,
};
use rsi_runner::lisp_composition::{
    DEFAULT_ADV_TASKS_PER_SCHEMA, DEFAULT_LISP_COMPOSITION_ROOT, DEFAULT_LISP_COMPOSITION_SEED,
    DEFAULT_LISP_MAX_CANDIDATES, DEFAULT_LISP_MAX_NEW_TOKENS, DEFAULT_STAGE1_TASKS_PER_FAMILY,
    DEFAULT_STAGE2_TASKS_PER_FAMILY, LispCompositionConfig,
    disabled_report as lisp_composition_disabled_report, run_lisp_composition,
};
use rsi_runner::looped_wsp::{
    DEFAULT_LOOPED_WSP_SEED, DEFAULT_WALL_BUDGET_PER_SIZE_SEC, LoopedWspConfig,
    disabled_report as looped_wsp_disabled_report, run_looped_wsp,
};
use rsi_runner::noble_dev_futility_c7::{
    DEFAULT_C7_GEN0_STEPS, DEFAULT_C7_GPU_BAIL_CAP_SECS, DEFAULT_C7_GPU_WALL_CAP_SECS,
    DEFAULT_C7_GRAD_ACCUM, DEFAULT_C7_LAYER_START, DEFAULT_C7_LORA_RANK, DEFAULT_C7_MAX_NEW_TOKENS,
    DEFAULT_C7_NOBLE_COMMIT, DEFAULT_C7_PROBE_WAKE_PASSES, DEFAULT_C7_RUN_ROOT, DEFAULT_C7_SEEDS,
    DEFAULT_C7_STAGE_STEPS, DEFAULT_C7_TIER_WAKE_PASSES, DEFAULT_C7_WAKE_BATCH_SIZE,
    DEFAULT_C7_WAKE_PASSES, NobleDevFutilityC7Config, assert_writable_c7_path,
    disabled_report as noble_dev_futility_c7_disabled_report, run_noble_dev_futility_c7,
};
use rsi_runner::noble_egglog_cert::{
    DEFAULT_N3_BENCH_ITERS, DEFAULT_N3_DIFF_VECTORS, DEFAULT_N3_MAX_ENODES,
    DEFAULT_N3_MAX_ITERATIONS, DEFAULT_N3_MAX_STEPS, DEFAULT_N3_NOBLE_COMMIT, DEFAULT_N3_RUN_ROOT,
    DEFAULT_N3_SEED, NobleEgglogCertConfig, assert_writable_n3_path,
    disabled_report as noble_egglog_cert_disabled_report, run_noble_egglog_cert,
};
use rsi_runner::noble_flat_lineage_c6::{
    DEFAULT_C6_GEN0_STEPS, DEFAULT_C6_GPU_WALL_CAP_SECS, DEFAULT_C6_LAYER_START,
    DEFAULT_C6_LORA_RANK, DEFAULT_C6_MAX_NEW_TOKENS, DEFAULT_C6_NOBLE_COMMIT,
    DEFAULT_C6_PROBE_WAKE_PASSES, DEFAULT_C6_RUN_ROOT, DEFAULT_C6_SEEDS, DEFAULT_C6_STAGE_STEPS,
    DEFAULT_C6_WAKE_BATCH_SIZE, DEFAULT_C6_WAKE_PASSES, NobleFlatLineageC6Config,
    assert_writable_c6_path, disabled_report as noble_flat_lineage_c6_disabled_report,
    run_noble_flat_lineage_c6,
};
use rsi_runner::noble_lang_bench::{
    DEFAULT_N1_ADV_PER_SCHEMA, DEFAULT_N1_BENCH_ITERS, DEFAULT_N1_GPU_WALL_CAP_SECS,
    DEFAULT_N1_MAX_CANDIDATES, DEFAULT_N1_MAX_NEW_TOKENS, DEFAULT_N1_RUN_ROOT, DEFAULT_N1_SEED,
    DEFAULT_N1_STAGE1_PER_FAMILY, DEFAULT_N1_STAGE2_PER_FAMILY, DEFAULT_N1_TRACK2_MAX_NEW_TOKENS,
    DEFAULT_N1_TRACK2_PER_FAMILY, NobleLangBenchConfig,
    disabled_report as noble_lang_bench_disabled_report, run_noble_lang_bench,
};
use rsi_runner::noble_rwkv_selfhost_s4::{
    DEFAULT_S4_BENCH_ITERS, DEFAULT_S4_GPU_WALL_CAP_SECS, DEFAULT_S4_LIVE_DECODE_STEPS,
    DEFAULT_S4_NOBLE_COMMIT, DEFAULT_S4_OUT_PATH, DEFAULT_S4_SEED, NobleRwkvSelfhostS4Config,
    assert_writable_s4_evidence_path, disabled_report as noble_rwkv_selfhost_s4_disabled_report,
    run_noble_rwkv_selfhost_s4,
};
use rsi_runner::noble_rwkv1b5_qualify_s6::{
    DEFAULT_S6_BENCH_REPEATS, DEFAULT_S6_BENCH_STEPS, DEFAULT_S6_DRIFT_STEPS,
    DEFAULT_S6_GPU_WALL_CAP_SECS, DEFAULT_S6_NOBLE_COMMIT, DEFAULT_S6_OUT_PATH, DEFAULT_S6_SEED,
    NobleRwkv1b5QualifyS6Config, assert_writable_s6_evidence_path,
    disabled_report as noble_rwkv1b5_qualify_s6_disabled_report, run_noble_rwkv1b5_qualify_s6,
};
use rsi_runner::noble_rwkv1b5_selfhost_s5::{
    DEFAULT_S5_BENCH_STEPS, DEFAULT_S5_DECODE_STEPS, DEFAULT_S5_GPU_WALL_CAP_SECS,
    DEFAULT_S5_NOBLE_COMMIT, DEFAULT_S5_OUT_PATH, DEFAULT_S5_SEED, NobleRwkv1b5SelfhostS5Config,
    assert_writable_s5_evidence_path, disabled_report as noble_rwkv1b5_selfhost_s5_disabled_report,
    run_noble_rwkv1b5_selfhost_s5,
};
use rsi_runner::noble_sleep_lower::{
    DEFAULT_N2_ADV_PER_SCHEMA, DEFAULT_N2_DEV_PER_FAMILY, DEFAULT_N2_DEV_SEED,
    DEFAULT_N2_EXPERT_HIDDEN_DIM, DEFAULT_N2_GPU_WALL_CAP_SECS, DEFAULT_N2_LM_HEAD_ROUNDS,
    DEFAULT_N2_MAX_CANDIDATES, DEFAULT_N2_MAX_NEW_TOKENS, DEFAULT_N2_RUN_ROOT, DEFAULT_N2_SEED,
    DEFAULT_N2_STAGE1_PER_FAMILY, DEFAULT_N2_STAGE2_PER_FAMILY, DEFAULT_N2_TRACK2_MAX_NEW_TOKENS,
    DEFAULT_N2_TRACK2_PER_FAMILY, NobleSleepLowerConfig,
    disabled_report as noble_sleep_lower_disabled_report, run_noble_sleep_lower,
};
use rsi_runner::noble_wake_sleep_c1::{
    DEFAULT_C1_BOOTSTRAP_SIZE, DEFAULT_C1_DEV_EVAL_SIZE, DEFAULT_C1_EXPERT_HIDDEN_DIM,
    DEFAULT_C1_FORGE_A_SIZE, DEFAULT_C1_FORGE_B_SIZE, DEFAULT_C1_GEN0_LORA_STEPS,
    DEFAULT_C1_GPU_WALL_CAP_SECS, DEFAULT_C1_LOCKBOX_SIZE, DEFAULT_C1_LORA_RANK,
    DEFAULT_C1_MAX_NEW_TOKENS, DEFAULT_C1_NOBLE_COMMIT, DEFAULT_C1_RUN_ROOT, DEFAULT_C1_SEED,
    DEFAULT_C1_SLEEP_LORA_STEPS, NobleWakeSleepC1Config, assert_writable_c1_path,
    disabled_report as noble_wake_sleep_c1_disabled_report, run_noble_wake_sleep_c1,
};
use rsi_runner::noble_wake_sleep_c3::{
    DEFAULT_C3_BOOTSTRAP_SIZE, DEFAULT_C3_DEV_EVAL_SIZE, DEFAULT_C3_FORGE_A_SIZE,
    DEFAULT_C3_FORGE_B_SIZE, DEFAULT_C3_GEN0_LORA_STEPS, DEFAULT_C3_GEN1_LORA_STEPS,
    DEFAULT_C3_GEN2_LORA_STEPS, DEFAULT_C3_GPU_WALL_CAP_SECS, DEFAULT_C3_LOCKBOX_SIZE,
    DEFAULT_C3_LORA_RANK, DEFAULT_C3_MAX_NEW_TOKENS, DEFAULT_C3_NATIVE_REPEATS,
    DEFAULT_C3_NOBLE_COMMIT, DEFAULT_C3_RUN_ROOT, DEFAULT_C3_SEED, DEFAULT_C3_WAKE_BATCH_SIZE,
    DEFAULT_C3_WAKE_PASSES, NobleWakeSleepC3Config, assert_writable_c3_path,
    disabled_report as noble_wake_sleep_c3_disabled_report, run_noble_wake_sleep_c3,
};
use rsi_runner::noble_wake_sleep_c4::{
    DEFAULT_C4_BOOTSTRAP_SIZE, DEFAULT_C4_DEV_EVAL_SIZE, DEFAULT_C4_FORGE_A_SIZE,
    DEFAULT_C4_FORGE_B_SIZE, DEFAULT_C4_GEN0_LORA_STEPS, DEFAULT_C4_GEN1_LORA_STEPS,
    DEFAULT_C4_GEN2_LORA_STEPS, DEFAULT_C4_GPU_WALL_CAP_SECS, DEFAULT_C4_LOCKBOX_SIZE,
    DEFAULT_C4_LORA_RANK, DEFAULT_C4_MAX_NEW_TOKENS, DEFAULT_C4_NATIVE_REPEATS,
    DEFAULT_C4_NOBLE_COMMIT, DEFAULT_C4_RUN_ROOT, DEFAULT_C4_SEED, DEFAULT_C4_WAKE_BATCH_SIZE,
    DEFAULT_C4_WAKE_PASSES, NobleWakeSleepC4Config, assert_writable_c4_path,
    disabled_report as noble_wake_sleep_c4_disabled_report, run_noble_wake_sleep_c4,
};
use rsi_runner::noble_wake_sleep_c5::{
    DEFAULT_C5_BOOTSTRAP_SIZE, DEFAULT_C5_DEV_EVAL_SIZE, DEFAULT_C5_FORGE_A_SIZE,
    DEFAULT_C5_FORGE_B_SIZE, DEFAULT_C5_GEN0_LORA_STEPS, DEFAULT_C5_GEN1_LORA_STEPS,
    DEFAULT_C5_GEN2_LORA_STEPS, DEFAULT_C5_GPU_WALL_CAP_SECS, DEFAULT_C5_LOCKBOX_SIZE,
    DEFAULT_C5_LORA_RANK, DEFAULT_C5_MAX_NEW_TOKENS, DEFAULT_C5_NATIVE_REPEATS,
    DEFAULT_C5_NOBLE_COMMIT, DEFAULT_C5_RUN_ROOT, DEFAULT_C5_SEED, DEFAULT_C5_WAKE_BATCH_SIZE,
    DEFAULT_C5_WAKE_PASSES, NobleWakeSleepC5Config, assert_writable_c5_path,
    disabled_report as noble_wake_sleep_c5_disabled_report, run_noble_wake_sleep_c5,
};
use rsi_runner::paired_rules::{plan_rules_val_power, run_rules_vs_rules_control};
use rsi_runner::pcc_kernel_rsi_k1::{
    DEFAULT_K1_BATCH_SIZE, DEFAULT_K1_GPU_WALL_CAP_SECS, DEFAULT_K1_MAX_NEW_TOKENS,
    DEFAULT_K1_NOBLE_COMMIT, DEFAULT_K1_OUT_PATH, DEFAULT_K1_SEED, DEFAULT_K1_THINK_TOKENS,
    K1Phase, PccKernelRsiK1Config, disabled_report as pcc_kernel_rsi_k1_disabled_report,
    run_pcc_kernel_rsi_k1,
};
use rsi_runner::pnull_oof_stress_w3::{
    DEFAULT_W3_BATCH_SIZE, DEFAULT_W3_EVIDENCE_OUT, DEFAULT_W3_GPU_CAP_SECS, DEFAULT_W3_LORA_ALPHA,
    DEFAULT_W3_LORA_GRAD_ACCUM, DEFAULT_W3_LORA_LR, DEFAULT_W3_LORA_MIN_LR, DEFAULT_W3_LORA_RANK,
    DEFAULT_W3_LORA_STEPS, DEFAULT_W3_MAX_TRAIN_SEQ_LEN, DEFAULT_W3_NUM_SEEDS,
    DEFAULT_W3_OOF_BATCH_SIZE, DEFAULT_W3_SEED, PnullOofStressW3Config,
    assert_writable_w3_evidence_path, default_w3_noble_corpus_path,
    pnull_oof_stress_w3_disabled_report, run_pnull_oof_stress_w3,
};
use rsi_runner::pnull_seq_pca_w4::{
    DEFAULT_W4_ANCHOR_RANK_C, DEFAULT_W4_ANCHOR_RANK_FFN, DEFAULT_W4_ANCHOR_SVD_ROWS,
    DEFAULT_W4_BATCH_SIZE, DEFAULT_W4_EVIDENCE_OUT, DEFAULT_W4_GPU_CAP_SECS,
    DEFAULT_W4_LAYER_START, DEFAULT_W4_LORA_ALPHA, DEFAULT_W4_LORA_GRAD_ACCUM,
    DEFAULT_W4_LORA_RANK, DEFAULT_W4_LORA_STEPS, DEFAULT_W4_MAX_TRAIN_SEQ_LEN,
    DEFAULT_W4_NUM_SEEDS, DEFAULT_W4_OOF_BATCH_SIZE, DEFAULT_W4_SEED, PnullSeqPcaW4Config,
    assert_writable_w4_evidence_path, pnull_seq_pca_w4_disabled_report, run_pnull_seq_pca_w4,
};
use rsi_runner::qwen3_compounding_a1::{
    DEFAULT_A1_BATCH_SIZE, DEFAULT_A1_EVIDENCE_OUT, DEFAULT_A1_FORGE_HALF_SIZE,
    DEFAULT_A1_FORGE_MAX_NEW_TOKENS, DEFAULT_A1_GPU_CAP_SECS, DEFAULT_A1_H1_MAX_NEW_TOKENS,
    DEFAULT_A1_SEED, Qwen3CompoundingA1Config, assert_writable_a1_evidence_path,
    disabled_report as qwen3_compounding_a1_disabled_report, run_qwen3_compounding_a1,
};
use rsi_runner::qwen3_compounding_a2::{
    DEFAULT_A2_BATCH_SIZE, DEFAULT_A2_EVIDENCE_OUT, DEFAULT_A2_FORGE_MAX_NEW_TOKENS,
    DEFAULT_A2_GPU_CAP_SECS, DEFAULT_A2_H1_MAX_NEW_TOKENS, DEFAULT_A2_SEED,
    Qwen3CompoundingA2Config, assert_writable_a2_evidence_path,
    disabled_report as qwen3_compounding_a2_disabled_report, run_qwen3_compounding_a2,
};
use rsi_runner::repro::{audit_run, compare_runtime_profiles, probe_runtime_profile};
use rsi_runner::round::{
    CandidateSlotSpec, RoundPrepareConfig, ValRunConfig, capture_round, closeout_exceeded_round,
    compile_round, derive_and_verify_candidate_bundle, embed_round, eval_candidate_slot,
    load_pool_entries, prepare_round, run_campaign_preflight, run_val_evaluation, select_round,
};
use rsi_runner::rwkv_mega_swarm::{
    DEFAULT_S2_CTX_BATCH, DEFAULT_S2_DECODE_TOKENS, DEFAULT_S2_GPU_WALL_CAP_SECS,
    DEFAULT_S2_MAX_MEM_GB, DEFAULT_S2_PROMPT_LEN, DEFAULT_S2_QWEN3_BATCHES,
    DEFAULT_S2_QWEN3_CTX_LENS, DEFAULT_S2_ROOT, DEFAULT_S2_RWKV_BATCHES, DEFAULT_S2_RWKV_CTX_LENS,
    DEFAULT_S2_SEED, DEFAULT_S2_SYNTH_MAX_NEW_TOKENS, DEFAULT_S2_TRACK_B_SIZES,
    RwkvMegaSwarmConfig, assert_writable_s2_dir, disabled_report as s2_disabled_report,
    merge_s2_shard_reports, run_rwkv_mega_swarm,
};
use rsi_runner::rwkv_walls::{
    RWKV_WALL1_INSTANCES_PER_SIZE, RwkvWallsConfig, disabled_report as rwkv_walls_disabled_report,
    run_rwkv_walls,
};
use rsi_runner::rwkv_walls_lockbox::{
    RwkvWallsLockboxConfig, disabled_report as rwkv_walls_lockbox_disabled_report,
    run_rwkv_walls_lockbox,
};
use rsi_runner::rwkv7b_statefork_pcc_s7::{
    DEFAULT_S7_FORK_BRANCHES, DEFAULT_S7_GPU_WALL_CAP_SECS, DEFAULT_S7_MAX_CEGIS_ROUNDS,
    DEFAULT_S7_NOBLE_COMMIT, DEFAULT_S7_OUT_PATH, DEFAULT_S7_QWEN_BATCH_SIZE,
    DEFAULT_S7_QWEN_CODE_MAX_TOKENS, DEFAULT_S7_QWEN_THINK_CAP, DEFAULT_S7_RWKV_MAX_NEW_TOKENS,
    DEFAULT_S7_SEED, DEFAULT_S7_TASK_COUNT, Rwkv7bStateforkPccS7Config,
    assert_writable_s7_evidence_path, disabled_report as rwkv7b_statefork_pcc_s7_disabled_report,
    run_rwkv7b_statefork_pcc_s7,
};
use rsi_runner::sealed_runtime::{
    report_sealed_eval, run_candidate_bundle_prod_bench, run_swarm_server_aa_check,
};
use rsi_runner::self_repair::{
    CorruptConfig, DEFAULT_DAMAGE_NOISE_SCALE, DEFAULT_DAMAGE_SEED, DEFAULT_DAMAGE_SIGN_FLIP_SCALE,
    DEFAULT_TASK_A_REPAIR_EPISODES, DEFAULT_TASK_A_REPAIR_SEED, SelfRepairConfig,
    corrupt_residual_copy, repair_damaged_residual,
};
use rsi_runner::sim_memory::{
    DEFAULT_SIM_ACTOR, DEFAULT_SIM_SCOPE, SimNoteSpec, query_sim_memory,
    render_and_optionally_import_sim_note,
};
use rsi_runner::skill_cache::{
    DEFAULT_MAX_NEW_TOKENS, DEFAULT_SKILL_CACHE_SEED, DEFAULT_TASKS_PER_SPLIT, SkillCacheConfig,
    disabled_report as skill_cache_disabled_report, run_skill_cache,
};
use rsi_runner::skill_induction::{
    DEFAULT_DEV_PER_FAMILY, DEFAULT_HIDDEN_PER_FAMILY, DEFAULT_SKILL_INDUCTION_SEED,
    SkillInductionConfig, disabled_report as skill_induction_disabled_report, run_skill_induction,
};
use rsi_runner::spec_canon_lockbox::{
    DEFAULT_SPEC_CANON_MAX_NEW_TOKENS, DEFAULT_SPEC_CANON_MAX_ROUNDS, DEFAULT_SPEC_CANON_RUN_ROOT,
    DEFAULT_SPEC_CANON_WALL_CAP_SECS, DEFAULT_SPEC_IR_MAX_NEW_TOKENS,
    DEFAULT_X7_INKLING_PARALLEL_SLOTS, DEFAULT_X7_QWEN3_BATCH_SIZE, SpecCanonLockboxConfig,
    disabled_report as spec_canon_lockbox_disabled_report, run_spec_canon_lockbox,
};
use rsi_runner::ssa_rewrite_rsi_k2::{
    DEFAULT_K2_CLANG_BIN, DEFAULT_K2_FINAL_OUT, DEFAULT_K2_GPU_WALL_CAP_SECS,
    DEFAULT_K2_INKLING_SLOTS, DEFAULT_K2_LEAN_BIN, DEFAULT_K2_LLVM_BIN_DIR, DEFAULT_K2_LOWER_BIN,
    DEFAULT_K2_MAX_ANSWER_TOKENS, DEFAULT_K2_MAX_THINK_TOKENS, DEFAULT_K2_NOBLE_COMMIT,
    DEFAULT_K2_NOBLE_REPO, DEFAULT_K2_NUM_SEEDS, DEFAULT_K2_SEED, DEFAULT_K2_TEMPERATURE,
    DEFAULT_K2_TOP_P, K2Phase, SsaRewriteRsiK2Config, run_ssa_rewrite_rsi_k2,
    ssa_rewrite_rsi_k2_disabled_report,
};
use rsi_runner::stacked_egglog_rsi::{
    DEFAULT_R1_ATTEMPT_ID, DEFAULT_R1_DEV_MAX_CANDIDATES, DEFAULT_R1_EXPERT_HIDDEN_DIM,
    DEFAULT_R1_MAX_CANDIDATES, DEFAULT_R1_MAX_NEW_TOKENS, DEFAULT_R1_QWEN3_MAX_NEW_TOKENS,
    DEFAULT_R1_ROOT, DEFAULT_R1_SEED, StackedEgglogRsiConfig,
    disabled_report_r1 as stacked_egglog_rsi_disabled_report, run_stacked_egglog_rsi,
};
use rsi_runner::stacked_egglog_rsi_v2::{
    DEFAULT_R2_ATTEMPT_ID, DEFAULT_R2_DEV_MAX_CANDIDATES, DEFAULT_R2_EXPERT_HIDDEN_DIM,
    DEFAULT_R2_MAX_CANDIDATES, DEFAULT_R2_MAX_NEW_TOKENS, DEFAULT_R2_QWEN3_MAX_NEW_TOKENS,
    DEFAULT_R2_ROOT, DEFAULT_R2_SEED, StackedEgglogRsiV2Config,
    disabled_report_r2 as stacked_egglog_rsi_v2_disabled_report, run_stacked_egglog_rsi_v2,
};
use rsi_runner::stacked_egglog_rsi_v3::{
    DEFAULT_R3_ATTEMPT_ID, DEFAULT_R3_DEV_MAX_CANDIDATES, DEFAULT_R3_EXPERT_HIDDEN_DIM,
    DEFAULT_R3_MAX_CANDIDATES, DEFAULT_R3_MAX_NEW_TOKENS, DEFAULT_R3_QWEN3_MAX_NEW_TOKENS,
    DEFAULT_R3_ROOT, DEFAULT_R3_SEED, StackedEgglogRsiV3Config,
    disabled_report_r3 as stacked_egglog_rsi_v3_disabled_report, run_stacked_egglog_rsi_v3,
};
use rsi_runner::swarm_frontier_b0::{
    DEFAULT_B0_CPU_THREADS, DEFAULT_B0_EARLY_FINISH_FRAC, DEFAULT_B0_GPU_WALL_CAP_SECS,
    DEFAULT_B0_OUT_PATH, DEFAULT_B0_QWEN_MAX_TOK_A, DEFAULT_B0_QWEN_MAX_TOK_B,
    DEFAULT_B0_QWEN_MAX_TOK_C, DEFAULT_B0_RWKV_MAX_TOK_A, DEFAULT_B0_RWKV_MAX_TOK_B,
    DEFAULT_B0_RWKV_MAX_TOK_C, DEFAULT_B0_SEED, DEFAULT_B0_STAGE1_B, DEFAULT_B0_STAGE2_B_CTRL,
    DEFAULT_B0_STAGE2_B_MAIN, SwarmFrontierB0Config,
    disabled_report as swarm_frontier_b0_disabled_report, run_swarm_frontier_b0,
};
use rsi_runner::swarm_frontier_b1::{
    DEFAULT_B1_CPU_THREADS, DEFAULT_B1_EARLY_FINISH_FRAC, DEFAULT_B1_GPU_WALL_CAP_SECS,
    DEFAULT_B1_OUT_PATH, DEFAULT_B1_QWEN_MAX_TOK_A, DEFAULT_B1_QWEN_MAX_TOK_B,
    DEFAULT_B1_QWEN_MAX_TOK_C, DEFAULT_B1_RWKV_MAX_TOK_A, DEFAULT_B1_RWKV_MAX_TOK_B,
    DEFAULT_B1_RWKV_MAX_TOK_C, DEFAULT_B1_SEED, DEFAULT_B1_STAGE1_B, DEFAULT_B1_STAGE2_B_CTRL,
    DEFAULT_B1_STAGE2_B_MAIN, EXPECTED_W1_CHECKPOINT_SHA256, SwarmFrontierB1Config,
    disabled_report as swarm_frontier_b1_disabled_report, run_swarm_frontier_b1,
};
use rsi_runner::swarm_frontier_b2::{
    DEFAULT_B2_BRANCH_SAMPLE_STEPS, DEFAULT_B2_CPU_THREADS, DEFAULT_B2_EARLY_FINISH_FRAC,
    DEFAULT_B2_GPU_WALL_CAP_SECS, DEFAULT_B2_HARVEST_B, DEFAULT_B2_OUT_PATH,
    DEFAULT_B2_PASS1_MAX_TOK, DEFAULT_B2_RWKV_MAX_TOK_A, DEFAULT_B2_RWKV_MAX_TOK_B,
    DEFAULT_B2_RWKV_MAX_TOK_C, DEFAULT_B2_SEED, DEFAULT_B2_STAGE1_B, DEFAULT_B2_STAGE2_B,
    SwarmFrontierB2Config, disabled_report as swarm_frontier_b2_disabled_report,
    run_swarm_frontier_b2,
};
use rsi_runner::trace_ordering::{check_trace_roots, export_swarm_core_timing};
use rsi_runner::tts_gen5_lockbox::{
    DEFAULT_TTS_GEN5_LOCKBOX_ROOT, TtsGen5LockboxConfig,
    disabled_report as tts_gen5_lockbox_disabled_report, run_tts_gen5_lockbox,
};
use rsi_runner::tts_synthesis::{
    DEFAULT_TTS_ADV_PER_FAMILY, DEFAULT_TTS_MAX_CANDIDATES, DEFAULT_TTS_MAX_NEW_TOKENS,
    DEFAULT_TTS_SYNTHESIS_SEED, DEFAULT_TTS_TASKS_PER_FAMILY, TtsSynthesisConfig,
    disabled_report as tts_synthesis_disabled_report, run_tts_synthesis,
};
use rsi_runner::typed_swarm_u1::{
    DEFAULT_U1_ATT2_THINK_TOKENS, DEFAULT_U1_ATT3_THINK_TOKENS, DEFAULT_U1_GPU_WALL_CAP_SECS,
    DEFAULT_U1_INKLING_SLOTS, DEFAULT_U1_NOBLE_COMMIT, DEFAULT_U1_OUT_PATH,
    DEFAULT_U1_QWEN3_BATCH_SIZE, DEFAULT_U1_SEED, DEFAULT_U1_WIRE_MAX_TOKENS, TypedSwarmU1Config,
    run_typed_swarm_u1, typed_swarm_u1_disabled_report,
};
use rsi_runner::typed_swarm_u2::{
    DEFAULT_U2_GPU_WALL_CAP_SECS, DEFAULT_U2_INKLING_SLOTS, DEFAULT_U2_NOBLE_COMMIT,
    DEFAULT_U2_OUT_PATH, DEFAULT_U2_PART_A_ATT2_THINK_TOKENS, DEFAULT_U2_PART_A_ATT3_THINK_TOKENS,
    DEFAULT_U2_PART_A_WIRE_MAX_TOKENS, DEFAULT_U2_PART_B_ATT2_THINK_TOKENS,
    DEFAULT_U2_PART_B_ATT3_THINK_TOKENS, DEFAULT_U2_PART_B_CODE_MAX_TOKENS,
    DEFAULT_U2_PART_B_CPU_ENUM_BUDGET_MS, DEFAULT_U2_PART_B_CPU_ENUM_THREADS,
    DEFAULT_U2_QWEN3_BATCH_SIZE, DEFAULT_U2_SEED, TypedSwarmU2Config, run_typed_swarm_u2,
    typed_swarm_u2_disabled_report,
};
use rsi_runner::w6_ladder::DEFAULT_W6_SPEC_PATH;
use rsi_runner::w7_dev_probe::{WaveW7DevProbeConfig, run_wave_w7_dev_probe};
use rsi_runner::w7_rustcore::probe::{WaveW7RustcoreProbeConfig, run_wave_w7_rustcore_probe};
use rsi_runner::weight_edit_killswitch_w2::{
    DEFAULT_W2_BATCH_SIZE, DEFAULT_W2_EVIDENCE_OUT, DEFAULT_W2_GPU_CAP_SECS,
    DEFAULT_W2_MAX_NEW_TOKENS, DEFAULT_W2_SEED, WeightEditKillswitchW2Config,
    assert_writable_w2_evidence_path, run_weight_edit_killswitch_w2,
    weight_edit_killswitch_w2_disabled_report,
};
use rsi_runner::weight_pilot_w5::{
    DEFAULT_W5_MODEL_DIR, DEFAULT_W5_SMOKE_GPU_CAP_SECS, DEFAULT_W5_STAGE1A_OUT,
    DEFAULT_W5_STAGE1B_OUT, DEFAULT_W5_STAGE2_GPU_CAP_SECS, DEFAULT_W5_STAGE2_OUT,
    WaveW5Stage1aConfig, WaveW5Stage1bConfig, WaveW5Stage2Config, run_wave_w5_eval_child,
    run_wave_w5_stage1a, run_wave_w5_stage1b, run_wave_w5_stage2,
};
use rsi_runner::weight_rsi_w6::{
    WaveW6Stage1aConfig, WaveW6Stage1bConfig, WaveW6Stage1cConfig, WaveW6Stage2aConfig,
    WaveW6Stage2bConfig, WaveW6Stage2cConfig, merge_wave_w6_stage2a_shards, run_wave_w6_eval_child,
    run_wave_w6_stage1a, run_wave_w6_stage1b, run_wave_w6_stage1c, run_wave_w6_stage2a_shard,
    run_wave_w6_stage2b, run_wave_w6_stage2c,
};
use rsi_runner::weight_rsi_w7::DEFAULT_W7_SPEC_PATH;
use rsi_runner::wave_harness::validator::validate_wave_spec_file;
use rsi_runner::weight_rsi_w7::dev_mechanism_trial::{WaveW8DevTrialConfig, run_wave_w8_dev_trial};
use rsi_runner::weight_rsi_w7::stages_1::{
    WaveW7Stage1aDevConfig, WaveW7Stage1b1Config, WaveW7Stage1b2Config, WaveW7Stage1cConfig,
    run_wave_w7_stage1a_dev, run_wave_w7_stage1b1, run_wave_w7_stage1b2, run_wave_w7_stage1c,
};
use rsi_runner::weight_rsi_w7::stages_2::{
    WaveW7Stage1aEvalConfig, WaveW7Stage2aConfig, WaveW7Stage2aMergeConfig, WaveW7Stage2bConfig,
    WaveW7Stage2cConfig, merge_wave_w7_stage2a_shards, run_wave_w7_eval_child,
    run_wave_w7_stage1a_eval, run_wave_w7_stage2a_shard, run_wave_w7_stage2b, run_wave_w7_stage2c,
};
use rsi_runner::weight_surgery::{
    DEFAULT_WS_BUDGET_SECONDS, DEFAULT_WS_PROBE_EPISODES, DEFAULT_WS_RANDOM_SEED,
    DEFAULT_WS_RL_RANK, DEFAULT_WS_SEED, DEFAULT_WS_SFT_RANK, DEFAULT_WS_TRAIN_EPISODES,
    WeightSurgeryConfig, disabled_report, run_weight_surgery,
};
use serde_json::{Value, json};
use std::fs;
#[cfg(feature = "cuda")]
use std::path::Path;
use std::path::PathBuf;
use swarm_server::MemoryKind;

/// Shared full-depth CUDA backend flags wired across `embed`, `capture`, `eval-candidate`, `val`,
/// and `lockbox eval-gpu`. Default (without `--cuda`) preserves offline CPU fixture mode.
#[derive(Args, Clone, Debug, Default)]
struct GpuBackendArgs {
    /// Enable full-depth native Rust GPU inference via `CudaResidentBackend`.
    #[arg(long)]
    cuda: bool,
    /// Strictly require a live CUDA GPU (fail closed if CUDA is unavailable).
    #[arg(long)]
    require_cuda: bool,
    /// Served or derived bundle directory (`policy/projection.safetensors`, `action_head.safetensors`, optional `lora.safetensors`, `bundle.json`).
    #[arg(long)]
    bundle_dir: Option<PathBuf>,
    /// HuggingFace `RWKV7-G1j-1.5B-20260831` model directory (`config.json`, `model.safetensors`, `tokenizer.json`).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// HuggingFace `Qwen3-8B` model directory (`config.json`, `model*.safetensors`, `tokenizer.json`).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// Optional layer limit for RWKV-7 (`None` = full 24-layer depth).
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    /// Optional layer limit for Qwen3 (`None` = full 36-layer depth).
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    /// Hybrid read suffix variant (`"hybrid"` default or `"hybrid+facts"`).
    #[arg(long)]
    read_variant: Option<String>,
}

impl GpuBackendArgs {
    fn wants_cuda(&self) -> bool {
        self.cuda
            || self.require_cuda
            || self.bundle_dir.is_some()
            || self.rwkv7_dir.is_some()
            || self.qwen3_dir.is_some()
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn build_cuda_backend(
    gpu: &GpuBackendArgs,
    fallback_proj_dir: &Path,
    cache_sqlite: Option<&Path>,
    embedding_json: Option<&Path>,
    features_safetensors: Option<&Path>,
    load_rwkv7: bool,
    load_qwen3: bool,
) -> Result<rsi_runner::backend::CudaResidentBackend> {
    use rsi_runner::backend::{CudaResidentBackend, CudaResidentOptions};
    use swarm_cuda::BackendMode;

    let mode = if gpu.require_cuda {
        BackendMode::Cuda
    } else {
        BackendMode::Auto
    };
    let opts = CudaResidentOptions {
        rwkv7_dir: if load_rwkv7 {
            gpu.rwkv7_dir.clone()
        } else {
            None
        },
        max_rwkv7_layers: gpu.max_rwkv7_layers,
        qwen3_dir: if load_qwen3 {
            gpu.qwen3_dir.clone()
        } else {
            None
        },
        max_qwen3_layers: gpu.max_qwen3_layers,
        read_variant: gpu.read_variant.clone(),
        cache_sqlite: cache_sqlite.map(Path::to_path_buf),
        embedding_json: embedding_json.map(Path::to_path_buf),
        features_safetensors: features_safetensors.map(Path::to_path_buf),
        strict_no_synthetic_fallback: true,
        ..Default::default()
    };
    let bundle_root = gpu.bundle_dir.as_deref().unwrap_or(fallback_proj_dir);
    let backend = CudaResidentBackend::from_bundle(mode, bundle_root, opts)?;
    if gpu.require_cuda && !backend.is_cuda() {
        bail!("--require-cuda specified but CudaResidentBackend is not using CUDA");
    }
    Ok(backend)
}

/// Verify a Task A TRAIN dir against the SHA-256 digests pinned in a continual `plan.json`.
fn verify_task_a_dir_against_plan(root: &std::path::Path, tdir: &std::path::Path) -> Result<Value> {
    use rsi_compiler::sha256_file;
    rsi_runner::gen3_diag::assert_not_val_path(tdir, "task_a_train_dir")?;
    let plan: Value = serde_json::from_str(&fs::read_to_string(root.join("plan.json"))?)?;
    let pinned = plan
        .get("continual")
        .and_then(|c| c.get("task_a_train"))
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("plan.json has no continual.task_a_train block"))?;
    for (field, rel) in [
        ("all_decisions_sha256", "all-decisions.json"),
        ("pool_sha256", "pool/pool.jsonl"),
    ] {
        let got = sha256_file(&tdir.join(rel))?;
        if pinned[field].as_str() != Some(got.as_str()) {
            bail!(
                "Task A TRAIN {rel} SHA-256 {got} != plan-pinned {}",
                pinned[field]
            );
        }
    }
    Ok(plan)
}

/// Build continual TRAIN options from the plan-staged parent residual + Task A TRAIN anchors.
fn build_continual_train_options(
    root: &std::path::Path,
    parent_residual_dir: Option<&std::path::Path>,
    task_a_train_dir: Option<&std::path::Path>,
    default_task_a_anchor_weight: f64,
) -> Result<Option<ContinualTrainOptions>> {
    use rsi_compiler::{ProjectionHead, sha256_file};
    let staged = load_staged_parent_residual(root)?;
    let Some((parent_residual, parent_sha, parent_generation)) = staged else {
        if parent_residual_dir.is_some() || task_a_train_dir.is_some() {
            bail!(
                "--parent-residual-dir/--task-a-train-dir given but plan.json is not a continual plan"
            );
        }
        return Ok(None);
    };
    if let Some(prd) = parent_residual_dir {
        let given = sha256_file(&prd.join("context_residual.safetensors"))?;
        let staged_w = sha256_file(
            &root
                .join("parent_residual")
                .join("context_residual.safetensors"),
        )?;
        if given != staged_w {
            bail!(
                "--parent-residual-dir weights {given} != plan-staged parent residual {staged_w}"
            );
        }
    }
    let tdir = task_a_train_dir.ok_or_else(|| {
        anyhow::anyhow!("continual plan requires --task-a-train-dir (TRAIN-only Task A anchors)")
    })?;
    verify_task_a_dir_against_plan(root, tdir)?;
    let (proj, _) = ProjectionHead::load_dir(&root.join("parent"))?;
    let task_a = TaskAAnchorSet::load(tdir, &proj)?;
    Ok(Some(ContinualTrainOptions {
        parent_residual,
        parent_residual_sha256: parent_sha,
        parent_generation,
        task_a: Some(task_a),
        default_task_a_anchor_weight,
    }))
}

#[derive(Parser)]
#[command(
    name = "rsi-run",
    about = "Pure-Rust RSI execution & orchestration CLI (Stage 2)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum ContinualStack3Cmd {
    /// Wave N: 3-task continual unified stacking (`binary_unified_1` + Task A/B anchors + Task C).
    Train {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        parent_residual_dir: PathBuf,
        #[arg(long)]
        task_a_train_dir: PathBuf,
        #[arg(long)]
        slots_json: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        train_cohorts_v2: usize,
        #[arg(long, default_value_t = DEFAULT_MAX_FROBENIUS_NORM)]
        max_frob_norm: f64,
        #[arg(long, default_value_t = 1800.0)]
        max_wall_seconds: f64,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Wave N: select best eligible 3-task unified slot combining Task A, Task B, and Task C gates.
    Select {
        #[arg(long)]
        root: PathBuf,
        #[arg(long, default_value_t = 2)]
        task_a_multi_tolerance: usize,
        #[arg(long, default_value_t = 2)]
        task_b_tolerance: usize,
        #[arg(long, default_value_t = DEFAULT_MAX_FROBENIUS_NORM)]
        max_frob_norm: f64,
    },
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Cmd {
    /// Wave N: 3-task continual unified stacking (`Task A + Task B + Task C` in one `multi_root` matrix).
    ContinualStack3 {
        #[command(subcommand)]
        sub: ContinualStack3Cmd,
    },
    /// Campaign preflight guard (enforces STOP/CLOSED event chain, CampaignLedger, TrainValTracker).
    Preflight {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        repo_root: Option<PathBuf>,
        #[arg(long)]
        round_number: Option<usize>,
    },
    /// Prepare a zero-overlap TRAIN round (`plan.json` + staged `parent/` + `pool/`).
    Prepare {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        parent_dir: PathBuf,
        #[arg(long)]
        parent_residual_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 2026112301)]
        train_seed: u64,
        #[arg(long, default_value_t = 16)]
        train_episodes: usize,
        #[arg(long)]
        rust_parity_defer: bool,
        #[arg(long)]
        protocol: Option<PathBuf>,
        #[arg(long)]
        repo_root: Option<PathBuf>,
    },
    /// Pre-embed all static pool candidate & comm texts into `embedding.json` + SQLite cache.
    Embed {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Capture parent TRAIN decisions & pure-binary self-rollout / MC verification (`0` rules_choice).
    Capture {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Compile candidate `ResidualHead` slots via `rsi-compiler`.
    Compile {
        #[arg(long)]
        root: PathBuf,
        /// JSON file containing `Vec<CandidateSlotSpec>`, or defaults to 3 standard ridge slots.
        #[arg(long)]
        slots_json: Option<PathBuf>,
    },
    /// Evaluate a compiled candidate slot on TRAIN (`multi` + `solo`).
    #[command(alias = "eval-slot")]
    EvalCandidate {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        slot: usize,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Select best eligible candidate enforcing structural solo invariance (`solo_drift == 0.0`).
    Select {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        override_slot: Option<usize>,
    },
    /// Close out a budget-exceeded TRAIN round with `0` alpha spent (`UnobservedClosed`).
    CloseoutExceeded {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        max_seconds: Option<f64>,
    },
    /// Execute aggregate-only paired VAL evaluation (alternating AB/BA, ZERO VAL trajectory reads).
    Val {
        #[arg(long)]
        val_root: PathBuf,
        #[arg(long)]
        parent_dir: PathBuf,
        #[arg(long)]
        child_dir: PathBuf,
        #[arg(long, default_value = "101,102,103,104")]
        cohort_seeds: String,
        #[arg(long, default_value_t = 8)]
        episodes_per_cohort: usize,
        #[arg(long, default_value_t = 0.005)]
        alpha: f64,
        #[arg(long)]
        rust_parity_defer: bool,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[arg(long)]
        embedding_json: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Custody verification & immutable `CandidateBundle` derivation.
    Custody {
        #[command(subcommand)]
        sub: CustodyCmd,
    },
    /// 3-Spark fleet dispatch, SSH `systemd-run` builder, and VAL shard merger.
    Fleet {
        #[command(subcommand)]
        sub: FleetCmd,
    },
    /// Paired evaluation vs `rules.py` (`rules_choice`) and `always_prefer_request`.
    PairedRulesVal {
        #[command(subcommand)]
        sub: PairedRulesCmd,
    },
    /// External stripped-task (`expected: {}`) `environment-lab` lockbox runner.
    Lockbox {
        #[command(subcommand)]
        sub: LockboxCmd,
    },
    /// Cross-task pure-Rust epistemic-foraging (`epistemic-foraging-v1`) pure-binary RSI & blind lockbox runner.
    EpistemicForaging {
        #[command(subcommand)]
        sub: EpistemicForagingCmd,
    },
    /// Wave L pure-Rust noisy long-horizon `epistemic-foraging-v2` + live `mneme` SQLite SSSM + `EscalateSlowModel` + `3x` length generalization.
    EpistemicV2 {
        #[command(subcommand)]
        sub: EpistemicV2Cmd,
    },
    /// Wave K damaged-copy self-repair (`arXiv:2611.21885`): deterministic corruption & pure-binary self-repair.
    SelfRepair {
        #[command(subcommand)]
        sub: SelfRepairCmd,
    },
    /// Wave K Mneme Self-Improvement Memory (`SIM`, `arXiv:2611.18856`): render/import & query research vault notes.
    Sim {
        #[command(subcommand)]
        sub: SimCmd,
    },
    /// Default-off `#170` SFT-delta weight surgery benchmark (`--enable-experiment` required):
    /// harmful SFT `ΔW_sft` -> pure-binary RL on the poisoned checkpoint (Regime A / B) -> direct,
    /// scaled, orthogonal and norm-matched-random subtraction vs retrain-from-scratch on disjoint
    /// held-out TRAIN-only probes (`0` VAL / lockbox reads, `0` alpha spent).
    WeightSurgery(WeightSurgeryArgs),
    /// Default-off `#164` EAT Supervisor-driven team restructuring & persistent SIM learnings
    /// benchmark (`--enable-experiment` required) over live `swarm-cuda` GPU kernel tuning
    /// under strictly matched token & GPU-eval budgets (`0` VAL / lockbox reads, `0` alpha spent).
    EatSwarm(EatSwarmArgs),
    /// Default-off `#179` Looped Weight-Space Programming evaluation (`--enable-experiment`
    /// required): independent evaluation of `mbzuai-oryx/LoopedWSP@2752cd9`, gradient-descent
    /// controls (`from_scratch` & `finetune`), and `#94` proposer vs fixed non-looped lab arm.
    LoopedWsp(LoopedWspArgs),
    /// Default-off `#169` Reasoning-Trace-to-CPU-Bytecode Skill Cache (`--enable-experiment`
    /// required): compares fresh-LLM solving (`Qwen3-8B` via `swarm-cuda`) vs exact-string
    /// cache, guarded CPU skill cache + LLM fallback, no-fallback ablation, and unguarded control.
    SkillCache(SkillCacheArgs),
    /// Default-off Wave Q (Walls 3 & 4) Autonomous Oracle-Gated RSI Loop (`--enable-experiment`
    /// required): unites looped single-block weight programs, guarded CPU bytecode skills + live
    /// `Qwen3-8B` GPU fallback, and live Mneme SQLite negative-result/transitive-retraction memory
    /// across stacked generations with 5 matched-budget ablation arms (`0.0` alpha spent).
    AutonomousLoop(AutonomousLoopArgs),
    /// Default-off `#174` Growing Behavior-Tree Harness (`EvolvingLMMs-Lab/the-harness@0d3561be`,
    /// MIT) vs flat-loop, fixed-tree, and ungated-growth controls on independently checked
    /// multi-step tasks and compositional/adversarial generalization splits (`0.0` alpha spent).
    BehaviorTree(BehaviorTreeArgs),
    /// Default-off Wave S (All 4 RSI Walls natively on RWKV-7): benchmarks O(R*T) linear-time
    /// looped RWKV-7 delta-rule state-space blocks vs O(R*T^2) attention through 20x length AND
    /// runs the full 5-arm Walls 1-4 autonomous loop with live 24-layer RWKV7-G1j-1.5B CUDA.
    RwkvWalls(RwkvWallsArgs),
    /// Default-off Wave T: blind single-use external `environment-lab` lockbox runner
    /// (`envlab-rwkv-walls-lockbox-v1`, 128 stripped `expected: {}` tasks, independent replay
    /// grader, 2nd replay `rc=1` refused) for RWKV-7 Walls 1-4 + Growing Behavior Tree.
    RwkvWallsLockbox(RwkvWallsLockboxArgs),
    /// Default-off Wave U: open-ended pure-Rust bytecode skill induction (`Gen-3 -> Gen-4`) +
    /// fast `RWKV7-G1j-1.5B` -> slow `Qwen3-8B` tiered escalation on unseen novel families.
    SkillInduction(SkillInductionArgs),
    /// Default-off Wave V: pure-Rust test-time sandboxed program synthesis + self-verification +
    /// autonomous `Gen-4 -> Gen-5` crystallization on live `RWKV7-G1j-1.5B` (and `Qwen3-8B` control).
    TtsSynthesis(TtsSynthesisArgs),
    /// Default-off Wave W: blind single-use external `environment-lab` lockbox runner
    /// (`envlab-tts-gen5-lockbox-v1`, 64 stripped `expected: {}` loop + stateful + multi-tier tasks,
    /// independent grader, 2nd replay `rc=1` refused) for Gen-5 TTS Program Synthesis.
    TtsGen5Lockbox(TtsGen5LockboxArgs),
    /// Default-off Wave X6: Cross-Model Zero-Check Differential Verification (`Inkling-2-Mini`
    /// Rust-DSL <-> `Qwen3-8B` native CUDA Python-AST) on blind single-use external
    /// `environment-lab` lockbox `v2` (`0` public checks, `expected == {}`, 2nd replay `rc=1`).
    CrossModelLockbox(CrossModelLockboxArgs),
    /// Default-off Wave X7: Cross-Model Canonical Spec-IR Alignment (`Inkling-2-Mini` <->
    /// `Qwen3-8B` native CUDA) + 3-Way Verification (`Spec-IR === Rust-DSL === Python-AST`)
    /// on blind single-use external `environment-lab` lockbox `v3` (`0` public checks, `rc=1`).
    SpecCanonLockbox(SpecCanonLockboxArgs),
    /// Default-off Wave E1: Live Pure-Rust Egglog E-Graph Formal Equivalence Verification &
    /// Minimal E-Class Diff Repair (`Inkling-2-Mini` Rust-DSL <-> `Qwen3-8B` Python-AST) on
    /// blind single-use external `environment-lab` lockbox `v4` (`0` public checks, `rc=1`).
    EgglogEquivLockbox(EgglogEquivLockboxArgs),
    /// Default-off Wave E4: Strong-Pair Pure-Rust Egglog V2 Formal Equivalence (`Inkling-2-Mini`
    /// Thinking-Enabled Idiomatic Rust-DSL <-> `Qwen3-8B` Idiomatic Python-AST) proving
    /// non-trivial syntactic rewrites on blind single-use external `environment-lab` lockbox `v5`.
    EgglogEquivV2(EgglogEquivV2Args),
    /// Default-off Wave E4b: 2-Stage Hard-Capped Thinking (`<=256` Think Tok -> Forced Close Tag ->
    /// `448` Code Tok) + Non-Trivial Syntactic Egglog Rewrite Proofs on blind single-use external
    /// `environment-lab` lockbox `v6`.
    EgglogEquivV3(EgglogEquivV3Args),
    EgglogEquivV4(EgglogEquivV4Args),
    /// Default-off Wave H1: Hard Non-Saturated Externally Grounded Frontier Benchmark Suite
    /// (`HumanEval+` external `N = 48` / `164` + `compiler-lab` `N = 24` 64-bit bit-twiddling via
    /// `rustc -O2` + `N = 16` multi-file Rust SWE bug-fix tasks via `rustc --test` + property tests).
    HardFrontierBench(HardFrontierBenchArgs),
    /// Default-off Sprint 11 Wave W1: Pure-Rust + CUDA Deep `L12–L23` Weight Engine Shootout
    /// (`0`-update algebraic nullspace vs. pure-Rust/CUDA full-BPTT rank-16 LoRA unproj & nullproj)
    /// on live `RWKV7-G1j-1.5B` and Wave H1's exact `N = 88` coding frontier (`<= 1,650s` GPU).
    DeepWeightShootout(DeepWeightShootoutArgs),
    /// Default-off Sprint 17 Wave W2: Decisive Bounded Weight-Editing & `P_null` Retention
    /// Kill-Switch (`Frozen` vs `Closed-Form Algebraic` vs `P_null LoRA` vs `Equal-Norm Unprojected LoRA`)
    /// on live `RWKV7-G1j-1.5B` with `72`-anchor `P_null` & brand-new `48`/`48` retention audit.
    WeightEditKillswitchW2(WeightEditKillswitchW2Args),
    /// Default-off Sprint 18 Wave W3: Out-of-Family `P_null` vs. Replay-Only vs. Random-Basis
    /// Stress Test (`3` seeds, `3` sequential non-saturated skill installs, `200` truly OOF probes).
    PnullOofStressW3(PnullOofStressW3Args),
    /// Default-off Sprint 19 Wave W4: True Sequential `P_null` vs. Generic-Chat PCA & Equal-Cost
    /// Replay with Hard Phase-0 Acquisition Floor (`3` seeds, `6` true sequential arms, `oof_200`).
    PnullSeqPcaW4(PnullSeqPcaW4Args),
    /// Default-off Sprint 12 Wave A1: Pure-Rust + CUDA Deep `L24–L35` Compounding Weight-Level RSI
    /// (`Gen-0 -> Gen-1 -> Gen-2` vs. Compute-Matched Static Control) on live `Qwen3-8B` and
    /// Wave H1's exact `N = 88` coding frontier (`<= 1,650s` GPU).
    Qwen3CompoundingA1(Qwen3CompoundingA1Args),
    /// Default-off Sprint 13 Wave A2: Hard Real-Distribution Disjoint Forge (`116` Official
    /// `HumanEval+` + `16` Multi-File Rust SWE v2 + `32` Hard `compiler-lab`) on Pure-Rust/CUDA
    /// `Qwen3-8B` `L24–L35` Deep Weight Engine (`Gen-0 -> Gen-1 -> Gen-2` vs. Compute-Matched
    /// Static Control, execution-gated on disjoint hard `DEV-VAL` + `12/12` Retention).
    Qwen3CompoundingA2(Qwen3CompoundingA2Args),
    /// Default-off Wave H2: Hard Frontier RSI on Wave H1's exact `N = 88` suite — Track H2-A
    /// live parallel multi-round counterexample-guided cross-model differential repair
    /// (`Inkling-2-Mini <-> Qwen3-8B`) + Track H2-B zero-drift `24L -> 26L` coding sleep
    /// consolidation on live `RWKV7-G1j-1.5B` (`<= 1,800s` cumulative dev GPU cap).
    HardFrontierRsi(HardFrontierRsiArgs),
    /// Default-off Wave H3: Full Official `164`-Task `HumanEval+` (`EvalPlus v0.1.10`) +
    /// `N = 32` Hard Multi-File Rust SWE v2 (with 2-Stage Hard-Capped Thinking + Parallel
    /// Cross-Model Differential & Compiler-Guided Repair, `<= 1,650s < 1,800s` cumulative GPU).
    HardFrontierV3(HardFrontierV3Args),
    /// Default-off Wave X1: homoiconic S-expression Lisp vs Rust-DSL synthesis & hierarchical
    /// `Gen-5 -> Gen-6` skill composition benchmark on live `RWKV7-G1j-1.5B` (and `Qwen3-8B` control).
    LispComposition(LispCompositionArgs),
    /// Default-off Wave N1: Noble (`noble-lang @ dde603c0`) vs Rust-DSL Bytecode vs Steel/Scheme
    /// S-Expression Lisp — 3-Paradigm × 3-Architecture RSI & `compiler-lab`-style differential
    /// benchmark (Track-1 `N = 36` X1 parity + Track-2 `N = 24` hard zero-check prose-only tier).
    NobleLangBench(NobleLangBenchArgs),
    /// Default-off Wave N2: Verified Rust-DSL & Steel -> Noble lowering + `noble-eq-trace/v1`
    /// certification AND zero-drift `24L -> 26L` Egglog `M = 3` Noble sleep consolidation on live
    /// `RWKV7-G1j-1.5B` (`regime = "sleep_consolidation"`, `0.0` alpha).
    NobleSleepLower(NobleSleepLowerArgs),
    /// Default-off Wave N3: Real `noble-lang @ 8ade7e1f` `egglog 3.0.0` `ngraph-opt` &
    /// `ngraph-cert/3` Lean-proved 13-rule BV64 DAG verification benchmark across Wave N1, Wave
    /// N2, Wave H1 `compiler-lab`, and synthetic BV64 corpora (`0.0` alpha, CPU-only).
    NobleEgglogCert(NobleEgglogCertArgs),
    /// Default-off Sprint 12 Wave C2: Pure-Rust 3-Tier `#t`/`#eq` Gödel Corpus Store + Frozen
    /// Pre-Eval Merkle Snapshot Verifier + TCB Revision Manifest + `6,144`-Agent Swarm
    /// Hash-Memoization CPU Benchmark (`0.0` alpha, `0.0s` GPU, CPU-only).
    GodelCorpusC2(GodelCorpusC2Args),
    /// Default-off Sprint 14 Wave S4: Certified Self-Hosted `RWKV-7` Kernel Parity & Control-Plane
    /// Shootout (`noble-lang @ f6b609b7` `noble-gpu-lower` `NGRAPH-ERR-01` NVPTX + `noble-stepper`
    /// `rwkv_plane.rs` `LinearResource` vs. Handwritten `swarm-cuda` on Live `RWKV7-G1j-1.5B` GB10).
    NobleRwkvSelfhostS4(NobleRwkvSelfhostS4Args),
    /// Default-off Sprint 15 Wave S5: Live GB10 Full-Model 24-Layer 1.5B `RWKV-7` Self-Hosted
    /// Noble NVPTX (`noble-lang @ 5f041920`, `GPU-HW-26..33`) vs. `swarm-cuda` Shootout +
    /// Closed-Loop `SSA-MASK-01` + Zero-Copy `build-ffi` & Multi-Function `.nssa` Verification.
    #[command(name = "noble-rwkv1b5-selfhost-s5")]
    NobleRwkv1b5SelfhostS5(NobleRwkv1b5SelfhostS5Args),
    /// Default-off Sprint 16 Wave S6: Independent Spec-Oracle Fix + Reversed-Subtraction Regression
    /// + Live GB10 `noble-lang @ d44de366` (`GPU-HW-34/36/42B`) Complete 24L RWKV Inference Through
    /// Noble's Specialized PTX Backend (BF16 `mma.sync` Interleaved Bench, Distinct Batch Lanes,
    /// `1,024`-Step Drift, and Hardened `verify-elf`).
    #[command(name = "noble-rwkv1b5-qualify-s6")]
    NobleRwkv1b5QualifyS6(NobleRwkv1b5QualifyS6Args),
    /// Default-off Sprint 18 Wave S7: Live `RWKV7-G1j-7.2B` (`GPU-HW-46A/C` Parameterized Noble
    /// PTX 8.0 + `STATE_FORK` B=16 Parallel CEGIS) vs. `Qwen3-8B` on `hw46-dev-corpus-300.json`
    /// (`N = 32` Unseen `T1–T4` Tasks, Independent `128`-Vec Spec-Oracle) + `GPU-HW-45D`
    /// Zero-`dlopen` W^X `mmap` PCC-ELF Sandbox (`29/29` Red-Team + Unpinned Fail-Closed).
    #[command(name = "rwkv7b-statefork-pcc-s7")]
    Rwkv7bStateforkPccS7(Rwkv7bStateforkPccS7Args),
    /// Default-off Sprint 11 Wave C1: Noble-Native Neuro-Symbolic Wake-Sleep Co-Evolutionary RSI
    /// (`Gen-0 -> Gen-1 -> Gen-2`) + live `egglog 3.0.0` `ngraph-cert/3` + Deep `L12-L23`
    /// Pure-Rust/CUDA weight consolidation + `256 B` INT8 latent swarm (`0.0` alpha).
    NobleWakeSleepC1(NobleWakeSleepC1Args),
    /// Default-off Sprint 14 Wave C3: Live `noble-lang @ f6b609b7` Integration (`noble-stepper`
    /// `STP-MASK-01` + `eval_pool` + `noble-codebase` `CORP-GODEL-01` + `lower_noble_native`
    /// ARM64 speedup) + High-Yield `B = 128` Stepping-Stone Unconfounded Noble Wake-Sleep RSI.
    NobleWakeSleepC3(NobleWakeSleepC3Args),
    /// Default-off Sprint 14 Wave C4: Matched-Operator High-Temperature (`T = 0.95..1.65`)
    /// Unconfounded Noble Wake-Sleep RSI (`Gen-2 + Library-Gen2` vs `Gen-0`, `Static Control A`,
    /// and `Static Control B` on Blind Noble Lockbox, `0.0` alpha, `0` Python).
    NobleWakeSleepC4(NobleWakeSleepC4Args),
    /// Default-off Sprint 15 Wave C5: Calibrated Word-0 Unclipped Pure-BV64 Noble Wake-Sleep RSI
    /// targeting positive Blind Lockbox compounding (`> 0/64` over `Static Control A`, `0.0` alpha, `0` Python).
    NobleWakeSleepC5(NobleWakeSleepC5Args),
    /// Default-off Sprint 16 Wave C6: Documented Flat Noble Wake-Sleep Lineage (`G0->G1->G2->G3`)
    /// at the 24-family level across 3 independent seeds with external single-use environment-lab
    /// blind lockbox (`envlab-noble-lineage-lockbox-v1`), `0.0` alpha, `0` Python.
    NobleFlatLineageC6(NobleFlatLineageC6Args),
    /// Default-off Sprint 17 Wave C7-Dev: DEV-Only 3-Tier Difficulty Ladder (`L1/L2/L3`) +
    /// 100% live `noble-stepper @ 9b6a8d76` Positive Control + True Producer Comparison +
    /// strict 4-clause DEV Futility Gate (`0` external lockbox spent, `0.0` alpha, `0` Python).
    NobleDevFutilityC7(NobleDevFutilityC7Args),
    /// Default-off Wave Z1: 5-arm latent-space multi-agent communication benchmark on live
    /// 24-layer `RWKV7-G1j-1.5B` (no-comm solo bound, bounded English text baseline, full state
    /// superposition, BF16 low-rank SVD delta packet, and `#163` shared delta-rule blackboard).
    LatentComms(LatentCommsArgs),
    /// Default-off Wave Y5 + Y1: exact function-preserving parameter growth (`24L -> 26L` +
    /// sparse `channel_mix` expert spawning) & gated Symbolic -> Neural sleep consolidation
    /// (`regime = "sleep_consolidation"`, `0.0` alpha) on live `RWKV7-G1j-1.5B`.
    GrowConsolidate(GrowConsolidateArgs),
    /// Default-off Wave Z3: 5-arm trained compact BF16 latent-packet communication bridge
    /// (`64–256` B continuous packets + closed-form FP64 linear & bilinear `CommBridge`) on live
    /// 24-layer `RWKV7-G1j-1.5B`.
    LatentBridge(LatentBridgeArgs),
    /// Default-off Wave Y6: Specialist weight mixing (Task Arithmetic, TIES-Merging) vs
    /// modular `E=2` routed sparse expert + Gram-Schmidt orthogonalized nullspace `lm_head`
    /// composition on `24L -> 26L` `RWKV7-G1j-1.5B`, coupled with cross-family entropy-gated
    /// adaptive hybrid routing (`RWKV7-G1j-1.5B` fast stream + `Qwen3-8B` global attention).
    HybridMix(HybridMixArgs),
    /// Default-off Wave Y7 (`hybrid-mix-v4`): Continual `E=3` prompt-locked modular `RWKV-7` +
    /// native `RoutedLmHeadDeltasE3` + super-Pareto check-gated `RWKV-7`/`Qwen3-8B` hybrid
    /// (`N = 54` unseen synthesis tasks across Loop/Branch/Sliding-Window + `12` retention).
    HybridMixV4(HybridMixArgs),
    /// Default-off Wave Y8 (`hybrid-mix-v5`): DEV utility-guided top-k `E=3` modular `RWKV-7` +
    /// super-Pareto check-gated `RWKV-7`/`Qwen3-8B` hybrid (`N = 54` + `12` ret) + `arch-16`
    /// Tri-Pillar telepathic-modular micro-pilot (`256 B` Layer-0 latent packet -> grown `26L`
    /// `E=3` modular `RWKV-7` -> sandboxed VM, `N = 24` unseen tasks).
    HybridMixV5(HybridMixV5Args),
    /// Default-off Wave Z4: Pure-Rust/CUDA Layer-0 input-injected latent-space telepathy
    /// (`k = 4` BF16 soft thought vectors + live filler-survival optimization + equal-bandwidth
    /// 4-token text comparison + counterfactual swaps across `F ∈ {0, 32, 128}`) on live
    /// 24-layer `RWKV7-G1j-1.5B`.
    LatentTelepathy(LatentTelepathyArgs),
    /// Default-off Wave Z5: Compressed Layer-0 latent telepathy (`128–512 B` low-rank INT8 wire
    /// codec Pareto frontier) + live Split-Spec Multi-Agent RSI executable pure-Rust DSL program
    /// synthesis coupling on live 24-layer `RWKV7-G1j-1.5B`.
    LatentRsi(LatentRsiArgs),
    /// Default-off Wave Z6: Multi-Hop `A -> B -> C` zero-label compressed Layer-0 latent telepathy
    /// (`128 B` Hop 1 + `256 B` Hop 2, `0` schema labels) vs live multi-hop English text (`16`-tok
    /// and `32`-tok per hop) on distractor-laden split-spec RSI program synthesis (`RWKV7-G1j-1.5B`).
    LatentSupremacy(LatentSupremacyArgs),
    /// Default-off Wave Z7: Blind single-use `environment-lab` lockbox
    /// (`envlab-latent-multihop-lockbox-v1`) for 3-agent multi-hop zero-label latent telepathy
    /// (`INT8 256 B` vs `FP16 512 B` Hop-2) + fair 2-shot structured `key=val` text baseline.
    LatentMultihopLockbox(LatentMultihopLockboxArgs),
    /// Default-off Wave Z10: Compounding Z8 noise-projected `256 B` multi-hop latent telepathy
    /// INTO Wave E3 precedence-aware Egglog `M = 3` sleep-consolidated `26L` `RWKV-7` receiver
    /// on blind single-use external lockbox (`envlab-latent-multihop-lockbox-v2`).
    LatentSleepLockbox(LatentSleepLockboxArgs),
    /// Default-off Wave Z11: Structurally hard-pinned `alpha_res = 0.0` noise-projected `256 B`
    /// multi-hop latent telepathy + Wave E3 precedence-aware Egglog `M = 3` sleep-consolidated
    /// `26L` `RWKV-7` receiver on blind single-use external lockbox (`envlab-latent-multihop-lockbox-v3`).
    LatentSleepLockboxV3(LatentSleepLockboxV3Args),
    /// Default-off Wave Z8: Nonlinear multi-head MLP latent telepathy fixing Wave Z7's odd-parity
    /// OOD bottleneck (Track A) + dense 8-attribute multi-agent state fusion under bandwidth &
    /// latency budgets (`F = 32` filler, Track B) on live 24-layer `RWKV7-G1j-1.5B`.
    LatentNonlinear(LatentNonlinearArgs),
    /// Default-off Wave Z9: Full `arch-16` Quad-Pillar Unification uniting `Z8` noise-projected
    /// `256 B` zero-label Stage-B RGE-Adam latent telepathy + `Y7` grown `26L` `E = 3` prompt-locked
    /// modular `RWKV-7` (`0.0` birth drift, `12/12` retention) + check-gated `Qwen3-8B` hybrid +
    /// live Pure-Rust Egglog E-Graph formal equivalence & bytecode compression.
    Arch16QuadPillar(Arch16QuadPillarArgs),
    /// Default-off Wave E2: Live pure-Rust Egglog E-Graph bytecode skill-library compression
    /// (`Gen-5 -> Gen-6` anti-unification on `RWKV7-G1j-1.5B`) AND verified equivalent-program
    /// `M = 3` sleep consolidation (`24L -> 26L`, `0.0` birth drift, `12/12` retention).
    EgglogSkills(EgglogSkillsArgs),
    /// Default-off Wave E3: Precedence-aware natural Rust-DSL Egglog `M = 3` sleep consolidation
    /// (`24L -> 26L`, `0.0` birth/post-reset drift, `12/12` retention) AND direct 1-shot `Gen-6`
    /// Egglog subroutine calling on live `RWKV7-G1j-1.5B`.
    EgglogSkillsV2(EgglogSkillsV2Args),
    /// Default-off Wave R1: Closed multi-generation stacked self-improvement (`Gen-0 -> Gen-1 -> Gen-2`)
    /// using precedence-aware Egglog `M = 3` sleep consolidation (`24L -> 26L`, `E = 1 -> E = 2`,
    /// exact `0.0` birth drift, `12/12` retention) on blind single-use external lockbox
    /// `envlab-stacked-egglog-rsi-lockbox-v1`.
    StackedEgglogRsi(StackedEgglogRsiArgs),
    /// Default-off Wave S2: Mega-Swarm `RWKV7-G1j-1.5B` Max-Concurrency (`B = 1..2048+` live
    /// agents, constant `O(1)` ~`13.0 MB`/agent state) vs `Qwen3-8B` KV-Cache Wall + Real
    /// `512–1,024`-Agent Parallel Rust-DSL Synthesis (`SkillBytecodeProgram` VM) & `256 B` INT8
    /// Latent Telepathy Wave + Track C 3-Spark Fleet Sharding.
    RwkvMegaSwarm(RwkvMegaSwarmArgs),
    /// Wave R2: True non-saturated monotone stacked multi-generation self-improvement
    /// (`Gen-0 < Gen-1 < Gen-2`) using pure-prose specs + precedence-aware Egglog `M = 3`
    /// sleep consolidation on blind single-use external lockbox
    /// `envlab-stacked-egglog-rsi-lockbox-v2`.
    StackedEgglogRsiV2(StackedEgglogRsiV2Args),
    /// Wave R3: Clean blind single-use lockbox `ADVANCE_STACKED_MULTI_GEN` (`Gen-0 < Gen-1 < Gen-2`, `5` public checks, `0` forged claims, locked-E1 zero-regression routing, default-off).
    StackedEgglogRsiV3(StackedEgglogRsiV3Args),
    /// Default-off Sprint 11 Wave B0: Swarm-Meets-Frontier (`N = 88`: 48 HumanEval+ + 24 compiler-lab + 16 Multi-File Rust SWE) + 256 B Latent Scout Controls vs Qwen3-8B Wall-Clock-Matched Best-of-N.
    SwarmFrontierB0(SwarmFrontierB0Args),
    /// Default-off Sprint 12 Wave Z12: Multi-Hop `256 B` INT8 Latent Telepathy on Multi-File Rust SWE & Hard Coding (`H3-B 32` + `H1-B 24`, `N = 56`) + Pure-Rust `Qwen3-8B -> RWKV-7-1.5B` Linear Latent Bridge (`0` decode tokens from Qwen3-8B).
    LatentSweBridgeZ12(LatentSweBridgeZ12Args),
    /// Default-off Sprint 13 Wave Z13: Frozen `Qwen3-8B -> 256 B INT8 -> Frozen RWKV-7-1.5B` Full PACT-Check (`Z13A`), Reusable Working-Memory Write & Beyond-Category Entity Identity (`Z13B`), and Frozen Oracle Patch-Synthesis Capability Reference (`Z13C`).
    LatentPactExecZ13(LatentPactExecZ13Args),
    /// Default-off Sprint 14 Wave Z14: Cross-Architecture Portable Experience on Fresh Unseen Noble Operator Algebras (`Z14-A`), Section 7 Behavioral Commutativity & 2nd-Packet Belief Revision (`Z14-B`), and Isolated `P_null`-Adapted Receiver + `XBridge` Hybrid Lexical Anchor (`Z14-C`).
    LatentExperienceZ14(LatentExperienceZ14Args),
    /// Default-off Sprint 15 Wave Z15: Cross-Architecture Multi-Fact Chained & 2-Independent-Scouts Belief Revision (`Z15-A`), Cleanly Isolated Section 7 Commutativity Alignment (`Z15-B`), and Same-Case `XBridge` Executable Verified `Noble` Synthesis (`Z15-C`).
    LatentCommutativityZ15(LatentCommutativityZ15Args),
    /// Default-off Sprint 16 Wave Z16: Matched-Channel 8-Family Noble Re-Audit (`Z16-A`), Full-16-Grid `(slot, zone)` Commutativity (`Z16-B`), and Decisive Open `>= 32`-Bit Payload Latent-vs-Typed-Wire Kill-Switch (`Z16-C`).
    LatentKillswitchZ16(LatentKillswitchZ16Args),
    /// Default-off Sprint 17 Wave U1-Typed: Strict `<= 64 B` Typed-Wire Heterogeneous Scout + Deterministic Lowering + Independent Task-Oracle Counterexample Repair Swarm.
    TypedSwarmU1(TypedSwarmU1Args),
    /// Default-off Sprint 18 Wave U2: Kill-Controls FIRST Attribution on the 768-Tag Grammar + Non-Enumerable `hw46` `noble-ssa/0` Corpus Shootout.
    TypedSwarmU2(TypedSwarmU2Args),
    /// Default-off Sprint 19 Wave K1: Proof-Carrying Kernel RSI on `noble-lang @ 1821024b` (`GPU-HW-49`).
    PccKernelRsiK1(PccKernelRsiK1Args),
    /// Default-off Sprint 20 Flagship Wave K2-SSA: Proof-Gated, Inherited `noble-ssa/0` Rewrite-Library RSI (`noble-lang @ 692e78b3`).
    SsaRewriteRsiK2(SsaRewriteRsiK2Args),
    /// Default-off Sprint 21 Wave W5-Pilot Stage 1a: CPU QA (144 refs, 184 dual mutants, red-team, kill-controls, tokenization).
    WaveW5Stage1a(WaveW5Stage1aArgs),
    /// Default-off Sprint 21 Wave W5-Pilot Stage 1b: <= 90s G0 live smoke + 2-step fresh-child reload parity + Stage-2 GPU projection.
    WaveW5Stage1b(WaveW5Stage1bArgs),
    /// Default-off Sprint 21 Wave W5-Pilot Stage 2: DEV-only G0->G1 first-order weight acquisition & transfer pilot (<= 1,560s).
    WaveW5Stage2(WaveW5Stage2Args),
    /// Internal fresh-OS-process child evaluator for Wave W5-Pilot BF16 reload verification.
    WaveW5EvalChild(WaveW5EvalChildArgs),
    /// Default-off Sprint 22 Wave W6 Stage 1a (CPU QA: stage1a-dev or sealed stage1a-eval).
    WaveW6Stage1a(WaveW6Stage1aArgs),
    /// Default-off Sprint 22 Wave W6 Stage 1b (<= 90s active GPU smoke + full-vocab 16+8 parity).
    WaveW6Stage1b(WaveW6Stage1bArgs),
    /// Default-off Sprint 22 Wave W6 Stage 1c (CALIB_64 band + recovery gate).
    WaveW6Stage1c(WaveW6Stage1cArgs),
    /// Default-off Sprint 22 Wave W6 Stage 2a shard (DEV_TRAIN discovery).
    WaveW6Stage2a(WaveW6Stage2aArgs),
    /// Default-off Sprint 22 Wave W6 Stage 2a shard merger.
    WaveW6Stage2aMerge(WaveW6Stage2aMergeArgs),
    /// Default-off Sprint 22 Wave W6 Stage 2b (canonical gb10-node-3 consolidation + install + OOF gate).
    WaveW6Stage2b(WaveW6Stage2bArgs),
    /// Default-off Sprint 22 Wave W6 Stage 2c (sealed single-use EVAL_FRESH 400 on gb10-node-3).
    WaveW6Stage2c(WaveW6Stage2cArgs),
    /// Internal fresh-OS-process child evaluator for Wave W6 BF16 reload + uniform batch-16 eval.
    WaveW6EvalChild(WaveW6EvalChildArgs),
    /// Default-off narrow DEV-only empirical calibration & recovery probe before Sprint 23 Wave W7.
    WaveW7DevProbe(WaveW7DevProbeArgs),
    /// Default-off Sprint 23 RustCore-8 CPU QA + strict kill-controls + 64-task live DEV probe.
    WaveW7RustcoreProbe(WaveW7RustcoreProbeArgs),
    /// Default-off Sprint 23 Wave W7 Stage 1a-DEV (0s GPU DEV hygiene, positive controls, 12 red-team, 5 unified kills).
    WaveW7Stage1aDev(WaveW7Stage1aDevArgs),
    /// Default-off Sprint 23 Wave W7 Stage 1b-1 (<= 90s active GPU DEV_SMOKE=8 single padded b16 batch).
    WaveW7Stage1b1(WaveW7Stage1b1Args),
    /// Default-off Sprint 23 Wave W7 Stage 1b-2 (OOF_200 + 16-seed canary + 4-step smoke merge + fresh-process 16+8 full-vocab parity).
    WaveW7Stage1b2(WaveW7Stage1b2Args),
    /// Default-off Sprint 23 Wave W7 Stage 1c (CALIB_64 G0 + 3-round repair + N=64 distinctness + Stage 2a launch gate).
    WaveW7Stage1c(WaveW7Stage1cArgs),
    /// Default-off Sprint 23 Wave W7 Stage 2a shard (DEV_TRAIN=256 3-Spark discovery).
    WaveW7Stage2a(WaveW7Stage2aArgs),
    /// Default-off Sprint 23 Wave W7 Stage 2a shard merger (freezes exact 40 non-singleton pure-miss discoveries).
    WaveW7Stage2aMerge(WaveW7Stage2aMergeArgs),
    /// Default-off Sprint 23 Wave W7 Stage 2b (canonical gb10-node-3 arm_2/3/4 consolidation, PCA merge, install & OOF gates).
    WaveW7Stage2b(WaveW7Stage2bArgs),
    /// Default-off Sprint 23 Wave W7 post-2b Stage 1a-EVAL (verifies frozen BF16 blobs BEFORE generating EVAL_FRESH=256).
    WaveW7Stage1aEval(WaveW7Stage1aEvalArgs),
    /// Default-off Sprint 23 Wave W7 Stage 2c (single-use EVAL_FRESH=256 across 4 fresh OS processes on gb10-node-3).
    WaveW7Stage2c(WaveW7Stage2cArgs),
    /// Internal fresh-OS-process child evaluator for Wave W7 BF16 reload parity & single-arm eval.
    WaveW7EvalChild(WaveW7EvalChildArgs),
    /// Default-off DEV-only Wave W8 mechanism trial (`w7_orig` | `coding_replay` | `zero_pass_cf`) on `DEV_GUARD_128`.
    WaveW8DevTrial(WaveW8DevTrialArgs),
    /// Standardized 0s-GPU pre-review wave preregistration manifest validator (anchors, budgets, salts, token caps, precedence).
    WaveValidateSpec(WaveValidateSpecArgs),
    /// Default-off Sprint 19 Wave U3: Unified-Harness `hw46` `T3–T5` Attribution & CEGIS vs. Think-Retry Shootout.
    Hw46UnifiedAttribU3(Hw46UnifiedAttribU3Args),
    /// Default-off Sprint 12 Wave B1: Wave W1 0-Update Algebraic RWKV-7 (16/88) inside Early-Exit Swarm + Forge-Fitted 0-Update Algebraic 256 B Latent Scout-to-Receiver Bridge (F=0 & F=8 + Mandatory Controls).
    SwarmFrontierB1(SwarmFrontierB1Args),
    /// Default-off Sprint 13 Wave B2: Stacked 2-Gen 0-Update Deep Algebraic Weight-Space Programming (Gen-0 -> Gen-1 -> Gen-2 vs. StaticCtrl) + High-Precision Blind Consensus B=128 Early-Exit Swarm on External H1 N=88.
    SwarmFrontierB2(SwarmFrontierB2Args),
    /// Sealed live-Rust runtime evaluator & `swarm-server` deterministic A/A verifier.
    SealedEval {
        #[command(subcommand)]
        sub: SealedEvalCmd,
    },
    /// Reproducible runtime profile probe, comparison, and manifest audit.
    Repro {
        #[command(subcommand)]
        sub: ReproCmd,
    },
    /// Trace ordering checker & `trace-lab` timing trace exporter.
    TraceOrdering {
        #[command(subcommand)]
        sub: TraceOrderingCmd,
    },
    /// Zero-alpha pure-Rust Gen-3 TRAIN-only diagnostic sweep (additive-rank vs #163 associative residual).
    DiagGen3 {
        #[arg(long)]
        parent_dir: PathBuf,
        #[arg(long)]
        fit_train_dir: PathBuf,
        #[arg(long)]
        eval_train_dir: Vec<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Real full-depth GPU safetensors parity verifier against a TRAIN-only reference fixture
    /// OR directly against a saved TRAIN round directory (e.g. `20261123-beyond-rules-r3b`).
    #[cfg(feature = "cuda")]
    GpuParity {
        #[arg(long)]
        bundle_dir: PathBuf,
        #[arg(long)]
        residual_dir: Option<PathBuf>,
        #[arg(long)]
        fixture_json: Option<PathBuf>,
        /// Strictly TRAIN-only saved round directory (`pool/entries.jsonl`, `input-features.safetensors`,
        /// `all-decisions.json`, `parent-train.json`, `candidate-0-train.json`).
        #[arg(long)]
        train_dir: Option<PathBuf>,
        #[arg(long)]
        max_episodes: Option<usize>,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[arg(long)]
        rwkv7_dir: Option<PathBuf>,
        #[arg(long)]
        qwen3_dir: Option<PathBuf>,
        #[arg(long)]
        max_rwkv7_layers: Option<usize>,
        #[arg(long)]
        max_qwen3_layers: Option<usize>,
        #[arg(long)]
        require_cuda: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Args, Clone, Debug)]
struct WeightSurgeryArgs {
    /// Opt in to the experiment. Without this flag the command performs `0` edits / evaluations
    /// and exits `0` with `status: "disabled_default_off"`.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must not be a protected bundle / campaign / VAL directory).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON.
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, default_value_t = DEFAULT_WS_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_WS_TRAIN_EPISODES)]
    train_episodes: usize,
    #[arg(long, default_value_t = DEFAULT_WS_PROBE_EPISODES)]
    probe_episodes: usize,
    #[arg(long)]
    exclusions_json: Option<PathBuf>,
    #[arg(long, default_value_t = 2)]
    max_branch_decs_per_ep: usize,
    #[arg(long, default_value_t = true)]
    rust_parity_defer: bool,
    #[arg(long, default_value_t = DEFAULT_WS_SFT_RANK)]
    sft_rank: usize,
    #[arg(long, default_value_t = DEFAULT_WS_RL_RANK)]
    rl_rank: usize,
    #[arg(long, default_value_t = 0.01)]
    sft_ridge_lambda: f64,
    #[arg(long, default_value_t = 0.01)]
    rl_ridge_lambda: f64,
    #[arg(long, default_value_t = 1e-4)]
    rl_task_b_ridge_lambda: f64,
    /// Comma-separated subtraction scales (default `0.5,0.75,1.0`).
    #[arg(long)]
    alphas: Option<String>,
    #[arg(long, default_value_t = DEFAULT_WS_RANDOM_SEED)]
    random_control_seed: u64,
    /// Skip the episode-level held-out probe evaluation (decision-level metrics only).
    #[arg(long)]
    no_episode_eval: bool,
    #[arg(long, default_value_t = DEFAULT_WS_BUDGET_SECONDS)]
    budget_seconds: f64,
    #[arg(long)]
    cache_sqlite: Option<PathBuf>,
    #[command(flatten)]
    gpu: GpuBackendArgs,
}

#[derive(Args, Clone, Debug)]
struct EatSwarmArgs {
    /// Opt in to the experiment. Without this flag the command performs `0` GPU evaluations
    /// and exits `0` with `status: "disabled_default_off"`.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must not be a protected bundle / campaign / VAL directory).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON.
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, default_value_t = DEFAULT_EAT_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_EAT_ROUNDS)]
    rounds: usize,
    #[arg(long, default_value_t = DEFAULT_EAT_EVALS_PER_ROUND)]
    evals_per_round: usize,
    #[arg(long, default_value_t = DEFAULT_EAT_TOKENS_PER_ROUND)]
    tokens_per_round: usize,
    #[arg(long, default_value_t = DEFAULT_EAT_BENCH_ITERS)]
    bench_iters: usize,
    #[arg(long, default_value_t = DEFAULT_EAT_WARMUP_ITERS)]
    warmup_iters: usize,
    /// Require CUDA GPU execution (fails closed if CUDA is unavailable).
    #[arg(long)]
    require_cuda: bool,
    /// Force CPU reference fallback mode.
    #[arg(long)]
    cpu_only: bool,
}

#[derive(Args, Clone, Debug)]
struct LoopedWspArgs {
    /// Opt in to the experiment. Without this flag the command performs `0` evaluations and
    /// exits `0` with `status: "disabled_default_off"`.
    #[arg(long)]
    enable_experiment: bool,
    /// Path to pinned `mbzuai-oryx/LoopedWSP@2752cd9` checkout.
    #[arg(long)]
    upstream_dir: Option<PathBuf>,
    /// Scratch run root (must not be a protected bundle / campaign / VAL / configs directory).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON.
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, default_value_t = DEFAULT_LOOPED_WSP_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_WALL_BUDGET_PER_SIZE_SEC)]
    wall_budget_per_size_sec: f64,
}

#[derive(Args, Clone, Debug)]
struct SkillCacheArgs {
    /// Opt in to the experiment. Without this flag the command performs `0` evaluations,
    /// `0` LLM fallback calls, and exits `0` with `status: "disabled_default_off"`.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must not be a protected bundle / campaign / VAL / configs directory).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// Optional layer limit for Qwen3-8B (`None` = full 36-layer depth).
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    /// Strictly require CUDA GPU execution for Qwen3-8B fallback / baseline.
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_SKILL_CACHE_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_TASKS_PER_SPLIT)]
    tasks_per_split: usize,
    #[arg(long, default_value_t = DEFAULT_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
}

#[derive(Args, Clone, Debug)]
struct AutonomousLoopArgs {
    /// Opt in to the Wave Q (Walls 3 & 4) experiment. Without this flag the command exits `0`
    /// with `status: "disabled_default_off"`, `0` generations, `0` LLM calls, and `0.0` alpha.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must not be a protected bundle / campaign / VAL / configs directory).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// Optional layer limit for Qwen3-8B (`None` = full 36-layer depth).
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    /// Strictly require CUDA GPU execution for Qwen3-8B fallback.
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_AUTONOMOUS_LOOP_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_HIDDEN_SKILL_TASKS_PER_SPLIT)]
    hidden_skill_tasks_per_split: usize,
    #[arg(long, default_value_t = DEFAULT_DEV_SKILL_TASKS_PER_SPLIT)]
    dev_skill_tasks_per_split: usize,
    #[arg(long, default_value_t = DEFAULT_HIDDEN_LENGTH_TASKS_PER_SIZE)]
    hidden_length_tasks_per_size: usize,
    #[arg(long, default_value_t = DEFAULT_MAX_EVALS_PER_GEN)]
    max_evals_per_gen: usize,
    #[arg(long, default_value_t = DEFAULT_AUTONOMOUS_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    /// Evaluate Gen-0..Gen-3 on HIDDEN_TEST for the primary arm (default true).
    #[arg(long, default_value_t = true)]
    eval_intermediate_gens_on_hidden: bool,
}

#[derive(Args, Clone, Debug)]
struct BehaviorTreeArgs {
    /// Opt in to the Wave R (`#174`) experiment. Without this flag the command exits `0`
    /// with `status: "disabled_default_off"`, `0` episodes, `0` LLM calls, and `0.0` alpha.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must not be a protected bundle / campaign / VAL / configs directory).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// Optional layer limit for Qwen3-8B (`None` = full 36-layer depth).
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    /// Strictly require CUDA GPU execution for Qwen3-8B fallback.
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_BEHAVIOR_TREE_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_DEV_EPISODES)]
    dev_episodes: usize,
    #[arg(long, default_value_t = DEFAULT_HIDDEN_IN_DIST)]
    hidden_in_dist: usize,
    #[arg(long, default_value_t = DEFAULT_HIDDEN_COMPOSITIONAL)]
    hidden_compositional: usize,
    #[arg(long, default_value_t = DEFAULT_HIDDEN_ADVERSARIAL)]
    hidden_adversarial: usize,
    #[arg(long, default_value_t = DEFAULT_BT_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
}

#[derive(Args, Clone, Debug)]
struct RwkvWallsArgs {
    /// Opt in to Wave S (RWKV-7 Walls 1-4). Without this flag exits `0` with `disabled_default_off`.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must not be a protected bundle / campaign / VAL / configs directory).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Optional layer limit for RWKV7-G1j-1.5B (`None` = full 24-layer depth).
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    /// Strictly require CUDA GPU execution for RWKV7-G1j-1.5B fallback.
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_AUTONOMOUS_LOOP_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_HIDDEN_SKILL_TASKS_PER_SPLIT)]
    hidden_skill_tasks_per_split: usize,
    #[arg(long, default_value_t = DEFAULT_DEV_SKILL_TASKS_PER_SPLIT)]
    dev_skill_tasks_per_split: usize,
    #[arg(long, default_value_t = DEFAULT_HIDDEN_LENGTH_TASKS_PER_SIZE)]
    hidden_length_tasks_per_size: usize,
    #[arg(long, default_value_t = DEFAULT_MAX_EVALS_PER_GEN)]
    max_evals_per_gen: usize,
    #[arg(long, default_value_t = DEFAULT_AUTONOMOUS_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = RWKV_WALL1_INSTANCES_PER_SIZE)]
    wall1_instances_per_size: usize,
}

#[derive(Args, Clone, Debug)]
struct RwkvWallsLockboxArgs {
    /// Opt in to Wave T blind external lockbox evaluation (`0.0` existing-campaign alpha).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value = "wave-t-rwkv7-walls-bt-lockbox-v1")]
    attempt_id: String,
    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,
}

#[derive(Args, Clone, Debug)]
struct SkillInductionArgs {
    /// Opt in to Wave U open-ended skill induction (`0.0` existing-campaign alpha).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_SKILL_INDUCTION_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_DEV_PER_FAMILY)]
    dev_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_HIDDEN_PER_FAMILY)]
    hidden_per_family: usize,
    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,
}

#[derive(Args, Clone, Debug)]
struct TtsSynthesisArgs {
    /// Opt in to Wave V test-time sandboxed program synthesis (`0.0` existing-campaign alpha).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_TTS_SYNTHESIS_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_TTS_TASKS_PER_FAMILY)]
    tasks_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_TTS_ADV_PER_FAMILY)]
    adv_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_TTS_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_TTS_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
}

#[derive(Args, Clone, Debug)]
struct TtsGen5LockboxArgs {
    /// Opt in to Wave W blind external lockbox evaluation (`0.0` existing-campaign alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must not contain `lockbox`, `val`, or protected paths; defaults to `runs/wave-w/20261127-tts-gen5-run`).
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value = "wave-w-tts-gen5-lockbox-v1")]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_TTS_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_TTS_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
}

#[derive(Args, Clone, Debug)]
struct CrossModelLockboxArgs {
    /// Opt in to Wave X6 cross-model blind external lockbox evaluation (`0.0` existing-campaign alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU security, cross-VM parity, and stripped public-task verification only.
    #[arg(long)]
    pre_gpu_only: bool,
    /// Scratch run root (must not contain `lockbox`, `val`, or protected paths).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Output JSON path for sanitized aggregate-only `WAVE_X6_CROSS_MODEL_RESULTS.json`.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Local `llama-server /completion` URL for frozen `Inkling-2-Mini` (CLI-only; never hardcoded).
    #[arg(long)]
    llama_url: Option<String>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long, default_value = "wave-x6-cross-model-zero-chk-lockbox-v2")]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_CROSS_MODEL_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_CROSS_MODEL_MAX_ROUNDS)]
    max_rounds: usize,
    #[arg(long, default_value_t = DEFAULT_CROSS_MODEL_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_INKLING_PARALLEL_SLOTS)]
    inkling_parallel_slots: usize,
    #[arg(long, default_value_t = DEFAULT_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value = "unpinned")]
    envlab_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(long, default_value = "uncomputed")]
    qwen3_model_sha256: String,
}

#[derive(Args, Clone, Debug)]
struct SpecCanonLockboxArgs {
    /// Opt in to Wave X7 Canonical Spec-IR blind external lockbox evaluation (`0.0` existing-campaign alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU security, 3-way cross-VM parity, and stripped public-task verification only.
    #[arg(long)]
    pre_gpu_only: bool,
    /// Scratch run root (must not contain `lockbox`, `val`, or protected paths).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Output JSON path for sanitized aggregate-only `WAVE_X7_SPEC_CANON_RESULTS.json`.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Local `llama-server /completion` URL for frozen `Inkling-2-Mini` (CLI-only; never hardcoded).
    #[arg(long)]
    llama_url: Option<String>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long, default_value = "wave-x7-spec-canon-zero-chk-lockbox-v3")]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_SPEC_CANON_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_SPEC_IR_MAX_NEW_TOKENS)]
    spec_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_SPEC_CANON_MAX_ROUNDS)]
    max_rounds: usize,
    #[arg(long, default_value_t = DEFAULT_SPEC_CANON_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_X7_INKLING_PARALLEL_SLOTS)]
    inkling_parallel_slots: usize,
    #[arg(long, default_value_t = DEFAULT_X7_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value = "unpinned")]
    envlab_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(
        long,
        default_value = "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc"
    )]
    qwen3_model_sha256: String,
}

#[derive(Args, Clone, Debug)]
struct EgglogEquivLockboxArgs {
    /// Opt in to Wave E1 Egglog E-Graph formal equivalence blind external lockbox evaluation (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU security, cross-VM parity, Egglog self-tests, and stripped public-task verification only.
    #[arg(long)]
    pre_gpu_only: bool,
    /// Scratch run root (must not contain `lockbox`, `val`, or protected paths).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Output JSON path for sanitized aggregate-only `WAVE_E1_EGGLOG_EQUIV_RESULTS.json`.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Local `llama-server /completion` URL for frozen `Inkling-2-Mini` (CLI-only; never hardcoded).
    #[arg(long)]
    llama_url: Option<String>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long, default_value = "wave-e1-egglog-formal-equiv-lockbox-v4")]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_EQUIV_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_MAX_ROUNDS)]
    max_rounds: usize,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_E1_INKLING_PARALLEL_SLOTS)]
    inkling_parallel_slots: usize,
    #[arg(long, default_value_t = DEFAULT_E1_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value = "unpinned")]
    envlab_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(
        long,
        default_value = "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc"
    )]
    qwen3_model_sha256: String,
}

#[derive(Args, Clone, Debug)]
struct EgglogEquivV2Args {
    /// Opt in to Wave E4 Strong-Pair Egglog V2 formal equivalence blind external lockbox evaluation (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU security, cross-VM parity, Egglog V2 self-tests, and stripped public-task verification only.
    #[arg(long)]
    pre_gpu_only: bool,
    /// Scratch run root (must not contain `lockbox`, `val`, or protected paths).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Output JSON path for sanitized aggregate-only `WAVE_E4_EGGLOG_STRONG_PAIR_RESULTS.json`.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Local `llama-server` URL for frozen `Inkling-2-Mini` (CLI-only; never hardcoded).
    #[arg(long)]
    llama_url: Option<String>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long, default_value = "wave-e4-egglog-strong-pair-lockbox-v5")]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_E4_NOTHINK_MAX_NEW_TOKENS)]
    nothink_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_E4_THINKING_MAX_NEW_TOKENS)]
    inkling_thinking_max_new_tokens: usize,
    #[arg(long, default_value = DEFAULT_E4_THINKING_EFFORT)]
    inkling_thinking_effort: String,
    #[arg(long, default_value_t = DEFAULT_E4_MAX_ROUNDS)]
    max_rounds: usize,
    #[arg(long, default_value_t = DEFAULT_E4_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_E4_INKLING_PARALLEL_SLOTS)]
    inkling_parallel_slots: usize,
    #[arg(long, default_value_t = DEFAULT_E4_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value = "unpinned")]
    envlab_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(
        long,
        default_value = "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc"
    )]
    qwen3_model_sha256: String,
}

#[derive(Args, Clone, Debug)]
struct EgglogEquivV3Args {
    /// Opt in to Wave E4b 2-stage hard-capped thinking Egglog formal equivalence lockbox evaluation (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU security, cross-VM parity, Egglog V2 self-tests, and stripped public-task verification only.
    #[arg(long)]
    pre_gpu_only: bool,
    /// Scratch run root (must not contain `lockbox`, `val`, or protected paths).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Output JSON path for sanitized aggregate-only `WAVE_E4B_CAPPED_THINK_RESULTS.json`.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Local `llama-server` URL for frozen `Inkling-2-Mini` (CLI-only; never hardcoded).
    #[arg(long)]
    llama_url: Option<String>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long, default_value = "wave-e4b-capped-think-egglog-lockbox-v6")]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_E4B_NOTHINK_MAX_NEW_TOKENS)]
    nothink_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_E4B_STAGE1_THINK_MAX_TOKENS)]
    stage1_think_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_E4B_STAGE2_CODE_MAX_TOKENS)]
    stage2_code_max_tokens: usize,
    #[arg(long, default_value = DEFAULT_E4B_THINKING_EFFORT_LEVEL)]
    thinking_effort_level: String,
    #[arg(long, default_value_t = DEFAULT_E4B_MAX_ROUNDS)]
    max_rounds: usize,
    #[arg(long, default_value_t = DEFAULT_E4B_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_E4B_INKLING_PARALLEL_SLOTS)]
    inkling_parallel_slots: usize,
    #[arg(long, default_value_t = DEFAULT_E4B_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value = "unpinned")]
    envlab_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(
        long,
        default_value = "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc"
    )]
    qwen3_model_sha256: String,
}

#[derive(Args, Clone, Debug)]
struct EgglogEquivV4Args {
    /// Opt in to Wave E5 hard adversarial lockbox v7 bidirectional Egglog formal equivalence evaluation (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU security, cross-VM parity, Egglog V2 self-tests, and stripped public-task verification only.
    #[arg(long)]
    pre_gpu_only: bool,
    /// Scratch run root (must not contain `lockbox`, `val`, or protected paths).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Output JSON path for sanitized aggregate-only `WAVE_E5_ADV_EGGLOG_V7_RESULTS.json`.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Local `llama-server` URL for frozen `Inkling-2-Mini` (CLI-only; never hardcoded).
    #[arg(long)]
    llama_url: Option<String>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long, default_value = "wave-e5-adv-egglog-bidir-lockbox-v7")]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_E5_NOTHINK_MAX_NEW_TOKENS)]
    nothink_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_E5_STAGE1_THINK_MAX_TOKENS)]
    stage1_think_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_E5_STAGE2_CODE_MAX_TOKENS)]
    stage2_code_max_tokens: usize,
    #[arg(long, default_value = DEFAULT_E5_THINKING_EFFORT_LEVEL)]
    thinking_effort_level: String,
    #[arg(long, default_value_t = DEFAULT_E5_MAX_ROUNDS)]
    max_rounds: usize,
    #[arg(long, default_value_t = DEFAULT_E5_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_E5_INKLING_PARALLEL_SLOTS)]
    inkling_parallel_slots: usize,
    #[arg(long, default_value_t = DEFAULT_E5_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value = "unpinned")]
    envlab_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(
        long,
        default_value = "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc"
    )]
    qwen3_model_sha256: String,
}

#[derive(Args, Clone, Debug)]
struct HardFrontierBenchArgs {
    /// Opt in to Wave H1 Hard Frontier Benchmark Suite (`0.0` existing-campaign alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU benchmark verification only (canonical H1-A, golden H1-B, buggy 0/16 + golden 16/16 H1-C).
    #[arg(long)]
    pre_gpu_only: bool,
    /// Evaluate all 164 HumanEval+ tasks instead of the deterministic Hard-48 slice.
    #[arg(long)]
    full_humaneval_plus: bool,
    /// Output run root directory (must not collide with protected ledgers/VAL/bundle paths).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Explicit JSON output path for sanitized aggregate-only results.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Directory containing materialized gitignored `humaneval_plus_*.jsonl` files.
    #[arg(long, default_value = DEFAULT_H1_DATASET_DIR)]
    dataset_dir: PathBuf,
    /// Path to committed SHA-256-pinned HumanEval+ manifest JSON.
    #[arg(long, default_value = DEFAULT_H1_MANIFEST_PATH)]
    manifest_path: PathBuf,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// Local `llama-server` URL for frozen `Inkling-2-Mini` (CLI-only; never hardcoded).
    #[arg(long)]
    llama_url: Option<String>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_H1_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_H1_RWKV7_MAX_NEW_TOKENS)]
    rwkv7_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_H1_INKLING_PARALLEL_SLOTS)]
    inkling_parallel_slots: usize,
    #[arg(long, default_value_t = DEFAULT_H1_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_H1_DIFF_FUZZ_PROBES)]
    diff_fuzz_probes: usize,
    #[arg(long, default_value_t = DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value_t = DEFAULT_H1_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_H1_PYTHON_BIN)]
    python_bin: String,
    #[arg(long, default_value = DEFAULT_H1_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct DeepWeightShootoutArgs {
    /// Opt in to Sprint 11 Wave W1 Deep L12-L23 Weight Engine Shootout (`0.0` campaign alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU verification only (Disjoint Forge 0% overlap + 100% sandbox verification).
    #[arg(long)]
    pre_gpu_only: bool,
    /// Directory containing materialized gitignored `humaneval_plus_hard48.jsonl`.
    #[arg(long, default_value = DEFAULT_H2_DATASET_DIR)]
    dataset_dir: PathBuf,
    /// Path to committed SHA-256-pinned HumanEval+ manifest JSON.
    #[arg(long, default_value = DEFAULT_H2_MANIFEST_PATH)]
    manifest_path: PathBuf,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Output path for sanitized aggregate-only evidence JSON.
    #[arg(long, default_value = DEFAULT_W1_EVIDENCE_OUT)]
    out: PathBuf,
    /// Optional local directory to save the best merged BF16 `model.safetensors` (not logged in JSON).
    #[arg(long)]
    best_checkpoint_dir: Option<PathBuf>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_W1_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_W1_BATCH_SIZE)]
    rwkv7_batch_size: usize,
    #[arg(long, default_value_t = 16)]
    lora_rank: usize,
    #[arg(long, default_value_t = 16.0)]
    lora_alpha: f32,
    #[arg(long, default_value_t = 2.5e-4)]
    lora_lr: f32,
    #[arg(long, default_value_t = 2.5e-5)]
    lora_min_lr: f32,
    #[arg(long, default_value_t = 72)]
    lora_max_steps: usize,
    #[arg(long, default_value_t = 4)]
    lora_grad_accum: usize,
    #[arg(long, default_value_t = 384)]
    max_train_seq_len: usize,
    #[arg(long, default_value_t = 48)]
    anchor_rank_c: usize,
    #[arg(long, default_value_t = 96)]
    anchor_rank_ffn: usize,
    #[arg(long, default_value_t = DEFAULT_W1_GPU_CAP_SECS)]
    cumulative_gpu_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_H2_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H2_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value = DEFAULT_H2_PYTHON_BIN)]
    python_bin: String,
    #[arg(long, default_value = DEFAULT_H2_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(long, default_value_t = DEFAULT_W1_SEED)]
    seed: u64,
}

#[derive(Args, Clone, Debug)]
struct WeightEditKillswitchW2Args {
    /// Opt in to Sprint 17 Wave W2 Bounded Weight-Editing & `P_null` Retention Kill-Switch (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU verification only (0% split overlap + 128-vec RegVM64 self-check).
    #[arg(long)]
    pre_gpu_only: bool,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Output path for sanitized aggregate-only + per-example evidence JSON.
    #[arg(long, default_value = DEFAULT_W2_EVIDENCE_OUT)]
    out: PathBuf,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_W2_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_W2_BATCH_SIZE)]
    batch_size: usize,
    #[arg(long, default_value_t = 16)]
    lora_rank: usize,
    #[arg(long, default_value_t = 32.0)]
    lora_alpha: f32,
    #[arg(long, default_value_t = 4.0e-4)]
    lora_lr: f32,
    #[arg(long, default_value_t = 4.0e-5)]
    lora_min_lr: f32,
    #[arg(long, default_value_t = 64)]
    lora_max_steps: usize,
    #[arg(long, default_value_t = 4)]
    lora_grad_accum: usize,
    #[arg(long, default_value_t = 256)]
    max_train_seq_len: usize,
    #[arg(long, default_value_t = 192)]
    anchor_rank_c: usize,
    #[arg(long, default_value_t = 256)]
    anchor_rank_ffn: usize,
    #[arg(long, default_value_t = 288)]
    anchor_svd_rows: usize,
    #[arg(long, default_value_t = DEFAULT_W2_GPU_CAP_SECS)]
    cumulative_gpu_cap_secs: f64,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(long, default_value_t = DEFAULT_W2_SEED)]
    seed: u64,
}

#[derive(Args, Clone, Debug)]
struct PnullOofStressW3Args {
    /// Opt in to Sprint 18 Wave W3 Out-of-Family `P_null` vs Replay vs Random-Basis Stress Test (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU verification only (0% overlap + zero shared suffix/template-twin + skill self-checks).
    #[arg(long)]
    pre_gpu_only: bool,
    /// Run frozen-base `oof_200` + base skill calibration check only (pre-freeze verification).
    #[arg(long)]
    base_oof_check_only: bool,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to read-only extracted `hw46-dev-corpus-300.json` from `noble-lang @ 9cfe09ea`.
    #[arg(long)]
    noble_corpus_json: Option<PathBuf>,
    /// Output path for sanitized evidence JSON.
    #[arg(long, default_value = DEFAULT_W3_EVIDENCE_OUT)]
    out: PathBuf,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_W3_NUM_SEEDS)]
    num_seeds: usize,
    #[arg(long, default_value_t = DEFAULT_W3_SEED)]
    base_seed: u64,
    #[arg(long, default_value_t = DEFAULT_W3_BATCH_SIZE)]
    batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_W3_OOF_BATCH_SIZE)]
    oof_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_W3_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_W3_LORA_ALPHA)]
    lora_alpha: f32,
    #[arg(long, default_value_t = DEFAULT_W3_LORA_LR)]
    lora_lr: f32,
    #[arg(long, default_value_t = DEFAULT_W3_LORA_MIN_LR)]
    lora_min_lr: f32,
    #[arg(long, default_value_t = DEFAULT_W3_LORA_STEPS)]
    lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_W3_LORA_GRAD_ACCUM)]
    lora_grad_accum: usize,
    #[arg(long, default_value_t = DEFAULT_W3_MAX_TRAIN_SEQ_LEN)]
    max_train_seq_len: usize,
    #[arg(long, default_value_t = 192)]
    anchor_rank_c: usize,
    #[arg(long, default_value_t = 256)]
    anchor_rank_ffn: usize,
    #[arg(long, default_value_t = 288)]
    anchor_svd_rows: usize,
    #[arg(long, default_value_t = DEFAULT_W3_GPU_CAP_SECS)]
    cumulative_gpu_cap_secs: f64,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct PnullSeqPcaW4Args {
    /// Opt in to Sprint 19 Wave W4 True Sequential `P_null` vs. Generic-Chat PCA & Replay (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU verification only (0% overlap + generic-chat hygiene + skill self-checks).
    #[arg(long)]
    pre_gpu_only: bool,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Output path for sanitized evidence JSON.
    #[arg(long, default_value = DEFAULT_W4_EVIDENCE_OUT)]
    out: PathBuf,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_W4_NUM_SEEDS)]
    num_seeds: usize,
    #[arg(long, default_value_t = DEFAULT_W4_SEED)]
    base_seed: u64,
    #[arg(long, default_value_t = DEFAULT_W4_LAYER_START)]
    layer_start: usize,
    #[arg(long, default_value_t = DEFAULT_W4_BATCH_SIZE)]
    batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_W4_OOF_BATCH_SIZE)]
    oof_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_W4_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_W4_LORA_ALPHA)]
    lora_alpha: f32,
    #[arg(long, default_value_t = DEFAULT_W4_LORA_STEPS)]
    lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_W4_LORA_GRAD_ACCUM)]
    lora_grad_accum: usize,
    #[arg(long, default_value_t = DEFAULT_W4_MAX_TRAIN_SEQ_LEN)]
    max_train_seq_len: usize,
    #[arg(long, default_value_t = DEFAULT_W4_ANCHOR_RANK_C)]
    anchor_rank_c: usize,
    #[arg(long, default_value_t = DEFAULT_W4_ANCHOR_RANK_FFN)]
    anchor_rank_ffn: usize,
    #[arg(long, default_value_t = DEFAULT_W4_ANCHOR_SVD_ROWS)]
    anchor_svd_rows: usize,
    #[arg(long, default_value_t = DEFAULT_W4_GPU_CAP_SECS)]
    cumulative_gpu_cap_secs: f64,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct Qwen3CompoundingA1Args {
    /// Opt in to Sprint 12 Wave A1 Qwen3-8B Deep L24-L35 Compounding Weight-Level RSI (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU verification only (3-way 0% overlap + 100% sandbox verification).
    #[arg(long)]
    pre_gpu_only: bool,
    /// Directory containing materialized gitignored `humaneval_plus_hard48.jsonl`.
    #[arg(long, default_value = DEFAULT_H2_DATASET_DIR)]
    dataset_dir: PathBuf,
    /// Path to committed SHA-256-pinned HumanEval+ manifest JSON.
    #[arg(long, default_value = DEFAULT_H2_MANIFEST_PATH)]
    manifest_path: PathBuf,
    /// Path to frozen HuggingFace `Qwen/Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// Output path for sanitized aggregate-only evidence JSON.
    #[arg(long, default_value = DEFAULT_A1_EVIDENCE_OUT)]
    out: PathBuf,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_A1_H1_MAX_NEW_TOKENS)]
    h1_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_A1_FORGE_MAX_NEW_TOKENS)]
    forge_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_A1_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_A1_FORGE_HALF_SIZE)]
    forge_half_size: usize,
    #[arg(long, default_value_t = 16)]
    lora_rank: usize,
    #[arg(long, default_value_t = 16.0)]
    lora_alpha: f32,
    #[arg(long, default_value_t = 1.5e-4)]
    lora_lr: f32,
    #[arg(long, default_value_t = 1.5e-5)]
    lora_min_lr: f32,
    #[arg(long, default_value_t = 24)]
    lora_gen1_steps: usize,
    #[arg(long, default_value_t = 24)]
    lora_gen2_steps: usize,
    #[arg(long, default_value_t = 4)]
    lora_grad_accum: usize,
    #[arg(long, default_value_t = 384)]
    max_train_seq_len: usize,
    #[arg(long, default_value_t = 48)]
    anchor_rank_d: usize,
    #[arg(long, default_value_t = 96)]
    anchor_rank_inter: usize,
    #[arg(long, default_value_t = 192)]
    max_vjp_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_A1_GPU_CAP_SECS)]
    cumulative_gpu_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_H2_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H2_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value = DEFAULT_H2_PYTHON_BIN)]
    python_bin: String,
    #[arg(long, default_value = DEFAULT_H2_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(long, default_value_t = DEFAULT_A1_SEED)]
    seed: u64,
}

#[derive(Args, Clone, Debug)]
struct Qwen3CompoundingA2Args {
    /// Opt in to Sprint 13 Wave A2 Hard Real-Distribution Disjoint Forge Qwen3-8B Compounding (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU verification only (5-way 0% overlap + 100% sandbox verification of Forge SWE/compiler-lab).
    #[arg(long)]
    pre_gpu_only: bool,
    /// Directory containing materialized gitignored `humaneval_plus_hard48.jsonl` and `humaneval_plus_full164.jsonl`.
    #[arg(long, default_value = DEFAULT_H2_DATASET_DIR)]
    dataset_dir: PathBuf,
    /// Path to committed SHA-256-pinned HumanEval+ manifest JSON.
    #[arg(long, default_value = DEFAULT_H2_MANIFEST_PATH)]
    manifest_path: PathBuf,
    /// Path to frozen HuggingFace `Qwen/Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// Output path for sanitized aggregate-only evidence JSON.
    #[arg(long, default_value = DEFAULT_A2_EVIDENCE_OUT)]
    out: PathBuf,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_A2_H1_MAX_NEW_TOKENS)]
    h1_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_A2_FORGE_MAX_NEW_TOKENS)]
    forge_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_A2_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value_t = 16)]
    lora_rank: usize,
    #[arg(long, default_value_t = 24.0)]
    lora_alpha: f32,
    #[arg(long, default_value_t = 1.6e-4)]
    lora_lr: f32,
    #[arg(long, default_value_t = 2.5e-5)]
    lora_min_lr: f32,
    #[arg(long, default_value_t = 10)]
    lora_gen1_steps: usize,
    #[arg(long, default_value_t = 10)]
    lora_gen2_steps: usize,
    #[arg(long, default_value_t = 4)]
    lora_grad_accum: usize,
    #[arg(long, default_value_t = 512)]
    max_train_seq_len: usize,
    #[arg(long, default_value_t = 48)]
    anchor_rank_d: usize,
    #[arg(long, default_value_t = 96)]
    anchor_rank_inter: usize,
    #[arg(long, default_value_t = 32)]
    max_vjp_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_A2_GPU_CAP_SECS)]
    cumulative_gpu_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_H2_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H2_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value = DEFAULT_H2_PYTHON_BIN)]
    python_bin: String,
    #[arg(long, default_value = DEFAULT_H2_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(long, default_value_t = DEFAULT_A2_SEED)]
    seed: u64,
}

#[derive(Args, Clone, Debug)]
struct HardFrontierRsiArgs {
    /// Opt in to Wave H2 Hard Frontier RSI (`0.0` existing-campaign alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU verification only (H2-A fuzzers/gates on N=88 + H2-B DEV 0% overlap & 16/16 refs).
    #[arg(long)]
    pre_gpu_only: bool,
    /// Skip Track H2-B (`RWKV7-G1j-1.5B` `24L -> 26L` sleep consolidation).
    #[arg(long)]
    skip_track_b: bool,
    /// Run ONLY Track H2-B standalone (`RWKV7-G1j-1.5B` `24L -> 26L` coding sleep on `N = 88`).
    #[arg(long)]
    track_h2b_only: bool,
    /// Output run root directory (must not collide with protected ledgers/VAL/bundle paths).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Explicit JSON output path for sanitized aggregate-only results.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Directory containing materialized gitignored `humaneval_plus_hard48.jsonl`.
    #[arg(long, default_value = DEFAULT_H2_DATASET_DIR)]
    dataset_dir: PathBuf,
    /// Path to committed SHA-256-pinned HumanEval+ manifest JSON.
    #[arg(long, default_value = DEFAULT_H2_MANIFEST_PATH)]
    manifest_path: PathBuf,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// Local `llama-server` URL for frozen `Inkling-2-Mini` (CLI-only; never hardcoded).
    #[arg(long)]
    llama_url: Option<String>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_H2_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_H2_RWKV7_MAX_NEW_TOKENS)]
    rwkv7_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_H2_RWKV7_BATCH_SIZE)]
    rwkv7_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_H2_INKLING_PARALLEL_SLOTS)]
    inkling_parallel_slots: usize,
    #[arg(long, default_value_t = DEFAULT_H2_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_H2_DIFF_FUZZ_PROBES)]
    diff_fuzz_probes: usize,
    #[arg(long, default_value_t = DEFAULT_H2_MAX_REPAIR_ROUNDS)]
    max_repair_rounds: usize,
    #[arg(long, default_value_t = DEFAULT_H2_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
    #[arg(long, default_value_t = DEFAULT_H2_LM_HEAD_ROUNDS)]
    lm_head_rounds: usize,
    #[arg(long, default_value_t = DEFAULT_H2_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_H2_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H2_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value_t = DEFAULT_H2_CUMULATIVE_GPU_CAP_SECS)]
    cumulative_gpu_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_H2_TRACK_B_GPU_BUDGET_SECS)]
    track_b_gpu_budget_secs: f64,
    #[arg(long, default_value = DEFAULT_H2_PYTHON_BIN)]
    python_bin: String,
    #[arg(long, default_value = DEFAULT_H2_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct HardFrontierV3Args {
    /// Opt in to Wave H3 (`164`-task HumanEval+ + `32`-crate Hard Multi-File Rust SWE v2, `0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run mandatory pre-GPU verification gate only (`164/164` canonical HumanEval+ + `0/32` buggy & `32/32` golden SWE v2).
    #[arg(long)]
    pre_gpu_only: bool,
    /// Output run root directory (must not collide with protected ledgers/VAL/bundle paths).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Explicit JSON output path for sanitized aggregate-only results.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Directory containing materialized gitignored `humaneval_plus_full164.jsonl`.
    #[arg(long, default_value = DEFAULT_H3_DATASET_DIR)]
    dataset_dir: PathBuf,
    /// Path to committed SHA-256-pinned HumanEval+ manifest JSON.
    #[arg(long, default_value = DEFAULT_H3_MANIFEST_PATH)]
    manifest_path: PathBuf,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (CLI-only; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// Local `llama-server` URL for frozen `Inkling-2-Mini` (CLI-only; never hardcoded).
    #[arg(long)]
    llama_url: Option<String>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_H3_TRACK_A_MAX_NEW_TOKENS)]
    track_a_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_H3_TRACK_B_MAX_NEW_TOKENS)]
    track_b_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_H3_THINK_STAGE1_MAX_TOKENS)]
    think_stage1_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_H3_THINK_STAGE2_MAX_TOKENS)]
    think_stage2_max_tokens: usize,
    #[arg(long, default_value = DEFAULT_H3_THINK_EFFORT_LEVEL)]
    think_effort_level: String,
    #[arg(long, default_value_t = DEFAULT_H3_INKLING_PARALLEL_SLOTS)]
    inkling_parallel_slots: usize,
    #[arg(long, default_value_t = DEFAULT_H3_QWEN3_TRACK_A_BATCH_SIZE)]
    qwen3_track_a_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_H3_QWEN3_TRACK_B_BATCH_SIZE)]
    qwen3_track_b_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_H3_DIFF_FUZZ_PROBES)]
    diff_fuzz_probes: usize,
    #[arg(long, default_value_t = DEFAULT_H3_TRACK_A_REPAIR_MAX_TASKS)]
    track_a_repair_max_tasks: usize,
    #[arg(long, default_value_t = DEFAULT_H3_TRACK_B_REPAIR_MAX_TASKS)]
    track_b_repair_max_tasks: usize,
    #[arg(long, default_value_t = DEFAULT_H3_CPU_EVAL_WORKERS)]
    cpu_eval_workers: usize,
    #[arg(long, default_value_t = DEFAULT_H3_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_H3_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H3_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H3_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value_t = DEFAULT_H3_CUMULATIVE_GPU_CAP_SECS)]
    cumulative_gpu_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_H3_TRACK_A_GPU_CAP_SECS)]
    track_a_gpu_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_H3_PYTHON_BIN)]
    python_bin: String,
    #[arg(long, default_value = DEFAULT_H3_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct LispCompositionArgs {
    /// Opt in to Wave X1 homoiconic Lisp vs Rust-DSL & Gen-5->Gen-6 hierarchical composition (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_LISP_COMPOSITION_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_STAGE1_TASKS_PER_FAMILY)]
    stage1_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_STAGE2_TASKS_PER_FAMILY)]
    stage2_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_ADV_TASKS_PER_SCHEMA)]
    adv_per_schema: usize,
    #[arg(long, default_value_t = DEFAULT_LISP_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_LISP_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
}

#[derive(Args, Clone, Debug)]
struct NobleLangBenchArgs {
    /// Opt in to Wave N1 Noble vs Rust-DSL vs Steel S-Expr benchmark (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run CPU microbenchmark, static typechecker, 128-vector differential parity & Egglog
    /// formal proof verification only (zero GPU calls).
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// HTTP URL for local `Inkling-2-Mini` `llama-server /completion` (passed at runtime; never hardcoded).
    #[arg(long)]
    inkling_url: Option<String>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_N1_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_N1_STAGE1_PER_FAMILY)]
    stage1_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_N1_STAGE2_PER_FAMILY)]
    stage2_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_N1_ADV_PER_SCHEMA)]
    adv_per_schema: usize,
    #[arg(long, default_value_t = DEFAULT_N1_TRACK2_PER_FAMILY)]
    track2_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_N1_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_N1_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_N1_TRACK2_MAX_NEW_TOKENS)]
    track2_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_N1_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_N1_BENCH_ITERS)]
    bench_iters: usize,
    #[arg(long, default_value = "dde603c0")]
    noble_commit: String,
    #[arg(long, default_value = "994652b1")]
    compiler_lab_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct NobleSleepLowerArgs {
    /// Opt in to Wave N2 Noble lowering + `24L -> 26L` Egglog `M = 3` sleep consolidation (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run CPU Track N2-A lowering certification (`32` lowers) + Track N2-B DEV `M = 3` Egglog
    /// certification (`72` Noble programs) + `0%` DEV/EVAL disjointness only (zero GPU calls).
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_N2_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_N2_DEV_SEED)]
    dev_seed: u64,
    #[arg(long, default_value_t = DEFAULT_N2_STAGE1_PER_FAMILY)]
    stage1_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_N2_STAGE2_PER_FAMILY)]
    stage2_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_N2_ADV_PER_SCHEMA)]
    adv_per_schema: usize,
    #[arg(long, default_value_t = DEFAULT_N2_TRACK2_PER_FAMILY)]
    track2_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_N2_DEV_PER_FAMILY)]
    dev_per_family: usize,
    #[arg(long, default_value_t = DEFAULT_N2_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_N2_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_N2_TRACK2_MAX_NEW_TOKENS)]
    track2_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_N2_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
    #[arg(long, default_value_t = DEFAULT_N2_LM_HEAD_ROUNDS)]
    lm_head_rounds: usize,
    #[arg(long, default_value_t = DEFAULT_N2_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = "dde603c0")]
    noble_commit: String,
    #[arg(long, default_value = "994652b1")]
    compiler_lab_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct NobleEgglogCertArgs {
    /// Opt in to Wave N3 live `noble-lang @ 8ade7e1f` `egglog 3.0.0` `ngraph-cert/3` benchmark (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to compiled `noble-egglog-worker` binary (`egglog 3.0.0`; CLI-only, never hardcoded).
    #[arg(long)]
    noble_egglog_worker: Option<PathBuf>,
    #[arg(long, default_value_t = DEFAULT_N3_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_N3_DIFF_VECTORS)]
    diff_vectors: usize,
    #[arg(long, default_value_t = DEFAULT_N3_BENCH_ITERS)]
    bench_iters: usize,
    #[arg(long, default_value_t = DEFAULT_N3_MAX_ITERATIONS)]
    max_iterations: usize,
    #[arg(long, default_value_t = DEFAULT_N3_MAX_ENODES)]
    max_enodes: usize,
    #[arg(long, default_value_t = DEFAULT_N3_MAX_STEPS)]
    max_steps: usize,
    #[arg(long, default_value = DEFAULT_N3_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct GodelCorpusC2Args {
    /// Opt in to Sprint 12 Wave C2 Pure-Rust 3-Tier `#t`/`#eq` Gödel Corpus Store + `6,144`-Agent
    /// Swarm Hash-Memoization CPU Benchmark (`0.0` alpha, `0.0s` GPU).
    #[arg(long)]
    enable_experiment: bool,
    /// Evidence JSON output path (default: `data/evidence/wave_c2_godel_corpus_store.json`).
    #[arg(long, default_value = DEFAULT_C2_EVIDENCE_OUT)]
    out: PathBuf,
    /// Path to pre-built read-only `noble-egglog-worker` binary (`egglog 3.0.0`; CLI-only).
    #[arg(long)]
    noble_egglog_worker: Option<PathBuf>,
    #[arg(long, default_value_t = DEFAULT_C2_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_C2_SWARM_AGENTS)]
    swarm_agents: usize,
    #[arg(long, default_value_t = DEFAULT_C2_EMISSIONS_PER_AGENT)]
    emissions_per_agent: usize,
    #[arg(long, default_value_t = DEFAULT_C2_DIFF_VECTORS)]
    diff_vectors: usize,
    #[arg(long, default_value_t = DEFAULT_N3_MAX_ITERATIONS)]
    max_iterations: usize,
    #[arg(long, default_value_t = DEFAULT_N3_MAX_ENODES)]
    max_enodes: usize,
    #[arg(long, default_value_t = DEFAULT_N3_MAX_STEPS)]
    max_steps: usize,
    #[arg(long, default_value = DEFAULT_C2_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(long, default_value = DEFAULT_C2_CUDA_KERNEL_REV)]
    cuda_kernel_rev: String,
}

#[derive(Args, Clone, Debug)]
struct NobleRwkvSelfhostS4Args {
    /// Opt in to Sprint 14 Wave S4 Certified Self-Hosted `RWKV-7` Kernel Parity & Control-Plane
    /// Shootout (`0.0` alpha, `0` optimizer updates, `0` teacher calls).
    #[arg(long)]
    enable_experiment: bool,
    /// Run Part 1 (`noble-stepper` `rwkv_plane` checks) without live GPU execution.
    #[arg(long)]
    pre_gpu_only: bool,
    /// Strictly require live CUDA GPU hardware.
    #[arg(long)]
    require_cuda: bool,
    /// Evidence JSON output path (default: `data/evidence/wave_s4_noble_rwkv_selfhost.json`).
    #[arg(long, default_value = DEFAULT_S4_OUT_PATH)]
    out: PathBuf,
    /// Path to pre-built read-only `noble-stepper` binary (`noble-lang @ f6b609b7`; CLI-only).
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    /// Path to pre-built read-only `noble-gpu-lower` binary (`noble-lang @ f6b609b7`; CLI-only).
    #[arg(long)]
    noble_gpu_lower_bin: Option<PathBuf>,
    /// Optional explicit path to `libLLVM*.so` for NVPTX IR -> PTX codegen (CLI-only).
    #[arg(long)]
    libllvm_path: Option<PathBuf>,
    /// Path to HuggingFace `RWKV7-G1j-1.5B` model directory (CLI-only).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long, default_value_t = DEFAULT_S4_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_S4_BENCH_ITERS)]
    bench_iters: usize,
    #[arg(long, default_value_t = DEFAULT_S4_LIVE_DECODE_STEPS)]
    live_decode_steps: usize,
    #[arg(long, default_value_t = DEFAULT_S4_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_S4_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct NobleRwkv1b5SelfhostS5Args {
    /// Opt in to Sprint 15 Wave S5 Live GB10 Full-Model 24L 1.5B `RWKV-7` Self-Hosted Noble NVPTX
    /// Shootout + `SSA-MASK-01` + Zero-Copy `build-ffi` & `.nssa` Verification (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run CPU/ARM64 native verification (`build-ffi` + `.nssa` `--no-libc`) without live GPU execution.
    #[arg(long)]
    pre_gpu_only: bool,
    /// Strictly require live CUDA GPU hardware.
    #[arg(long)]
    require_cuda: bool,
    /// Evidence JSON output path (default: `data/evidence/wave_s5_noble_1b5_selfhost.json`).
    #[arg(long, default_value = DEFAULT_S5_OUT_PATH)]
    out: PathBuf,
    /// Path to pre-built read-only `noble-stepper` binary (`noble-lang @ 5f041920`; CLI-only).
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    /// Path to pre-built read-only `noble-gpu-lower` binary (`noble-lang @ 5f041920`; CLI-only).
    #[arg(long)]
    noble_gpu_lower_bin: Option<PathBuf>,
    /// Optional explicit path to `libLLVM*.so` for native ARM64 IR -> ELF `.o` codegen (CLI-only).
    #[arg(long)]
    libllvm_path: Option<PathBuf>,
    /// Path to HuggingFace `RWKV7-G1j-1.5B` model directory (CLI-only).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long, default_value_t = DEFAULT_S5_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_S5_DECODE_STEPS)]
    decode_steps: usize,
    #[arg(long, default_value_t = DEFAULT_S5_BENCH_STEPS)]
    bench_steps: usize,
    #[arg(long, default_value_t = DEFAULT_S5_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_S5_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct NobleRwkv1b5QualifyS6Args {
    /// Opt in to Sprint 16 Wave S6 Spec-Oracle + Live GB10 `noble-lang @ d44de366` Qualification (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run CPU/ARM64 native verification (reversed-subtraction regression + hardened `verify-elf`) without GPU.
    #[arg(long)]
    pre_gpu_only: bool,
    /// Strictly require live CUDA GPU hardware.
    #[arg(long)]
    require_cuda: bool,
    /// Evidence JSON output path (default: `data/evidence/wave_s6_noble_qualify.json`).
    #[arg(long, default_value = DEFAULT_S6_OUT_PATH)]
    out: PathBuf,
    /// Path to pre-built read-only `noble-stepper` binary (`noble-lang @ d44de366`; CLI-only).
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    /// Path to pre-built read-only `noble-gpu-lower` binary (`noble-lang @ d44de366`; CLI-only).
    #[arg(long)]
    noble_gpu_lower_bin: Option<PathBuf>,
    /// Optional explicit path to `libLLVM*.so` for native ARM64 IR -> ELF `.o` codegen (CLI-only).
    #[arg(long)]
    libllvm_path: Option<PathBuf>,
    /// Path to HuggingFace `RWKV7-G1j-1.5B` model directory (CLI-only).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long, default_value_t = DEFAULT_S6_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_S6_BENCH_REPEATS)]
    bench_repeats: usize,
    #[arg(long, default_value_t = DEFAULT_S6_BENCH_STEPS)]
    bench_steps: usize,
    #[arg(long, default_value_t = DEFAULT_S6_DRIFT_STEPS)]
    drift_steps: usize,
    #[arg(long, default_value_t = DEFAULT_S6_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_S6_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct Rwkv7bStateforkPccS7Args {
    /// Opt in to Sprint 18 Wave S7 (`RWKV7-7.2B` `STATE_FORK` CEGIS vs `Qwen3-8B` + `GPU-HW-45D` PCC-ELF; `0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run Part 1 (`GPU-HW-45D` PCC-ELF red-team + AArch64 W^X `mmap`) and PTX emission without GPU inference.
    #[arg(long)]
    pre_gpu_only: bool,
    /// Strictly require live CUDA GPU hardware.
    #[arg(long)]
    require_cuda: bool,
    /// Evidence JSON output path (default: `data/evidence/wave_s7_7b2_statefork_pcc.json`).
    #[arg(long, default_value = DEFAULT_S7_OUT_PATH)]
    out: PathBuf,
    /// Path to read-only `noble-gpu-lower` binary built from `noble-lang @ 9cfe09ea`.
    #[arg(long)]
    noble_gpu_lower_bin: Option<PathBuf>,
    /// Path to `hw46-dev-corpus-300.json` extracted read-only from `noble-lang @ 9cfe09ea`.
    #[arg(long)]
    hw46_corpus_path: Option<PathBuf>,
    /// Path to Lean proof directory extracted read-only from `noble-lang @ 9cfe09ea`.
    #[arg(long)]
    proof_dir: Option<PathBuf>,
    /// Optional explicit path to `libLLVM*.so` for native ARM64 IR -> ELF `.o` codegen.
    #[arg(long)]
    libllvm_path: Option<PathBuf>,
    /// Path to staged `RWKV7-G1j-7.2B-20260831` model directory (CLI/env only).
    #[arg(long)]
    rwkv7_7b2_dir: Option<PathBuf>,
    /// Path to `Qwen3-8B` model directory (CLI/env only).
    #[arg(long)]
    qwen3_8b_dir: Option<PathBuf>,
    /// Optional layer cap for Qwen3-8B (`None` = full 36 layers).
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long, default_value_t = DEFAULT_S7_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_S7_TASK_COUNT)]
    task_count: usize,
    #[arg(long, default_value_t = DEFAULT_S7_FORK_BRANCHES)]
    fork_branches: usize,
    #[arg(long, default_value_t = DEFAULT_S7_MAX_CEGIS_ROUNDS)]
    max_cegis_rounds: usize,
    #[arg(long, default_value_t = DEFAULT_S7_RWKV_MAX_NEW_TOKENS)]
    rwkv_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_S7_QWEN_THINK_CAP)]
    qwen_think_cap: usize,
    #[arg(long, default_value_t = DEFAULT_S7_QWEN_CODE_MAX_TOKENS)]
    qwen_code_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_S7_QWEN_BATCH_SIZE)]
    qwen_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_S7_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_S7_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct NobleWakeSleepC1Args {
    /// Opt in to Sprint 11 Wave C1 Noble-Native Wake-Sleep Co-Evolutionary RSI (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run Phase-1 symbolic corpus, constrained-decoder fuzz, finite-diff, & live egglog 3.0.0 checks without GPU.
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (CLI-only, never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to compiled `noble-egglog-worker` binary (`egglog 3.0.0`; CLI-only, never hardcoded).
    #[arg(long)]
    noble_egglog_worker: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_C1_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_C1_BOOTSTRAP_SIZE)]
    bootstrap_size: usize,
    #[arg(long, default_value_t = DEFAULT_C1_DEV_EVAL_SIZE)]
    dev_eval_size: usize,
    #[arg(long, default_value_t = DEFAULT_C1_FORGE_A_SIZE)]
    forge_a_size: usize,
    #[arg(long, default_value_t = DEFAULT_C1_FORGE_B_SIZE)]
    forge_b_size: usize,
    #[arg(long, default_value_t = DEFAULT_C1_LOCKBOX_SIZE)]
    lockbox_size: usize,
    #[arg(long, default_value_t = DEFAULT_C1_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
    #[arg(long, default_value_t = DEFAULT_C1_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_C1_GEN0_LORA_STEPS)]
    gen0_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C1_SLEEP_LORA_STEPS)]
    sleep_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C1_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_C1_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_C1_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct NobleWakeSleepC3Args {
    /// Opt in to Sprint 14 Wave C3 Live `noble-lang @ f6b609b7` Integration + `B = 128` Wake-Sleep RSI (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run Part 1 live cross-repo integration, ARM64 native benchmark, & corpus checks without GPU.
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    #[arg(long)]
    noble_codebase_bin: Option<PathBuf>,
    #[arg(long)]
    noble_gpu_lower_bin: Option<PathBuf>,
    #[arg(long)]
    noble_egglog_worker: Option<PathBuf>,
    #[arg(long)]
    noble_workspace_ro: Option<PathBuf>,
    #[arg(long)]
    clang_loader: Option<PathBuf>,
    #[arg(long)]
    clang_lib_path: Option<String>,
    #[arg(long)]
    clang_bin: Option<PathBuf>,
    #[arg(long)]
    cc_bin: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_C3_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_C3_BOOTSTRAP_SIZE)]
    bootstrap_size: usize,
    #[arg(long, default_value_t = DEFAULT_C3_DEV_EVAL_SIZE)]
    dev_eval_size: usize,
    #[arg(long, default_value_t = DEFAULT_C3_FORGE_A_SIZE)]
    forge_a_size: usize,
    #[arg(long, default_value_t = DEFAULT_C3_FORGE_B_SIZE)]
    forge_b_size: usize,
    #[arg(long, default_value_t = DEFAULT_C3_LOCKBOX_SIZE)]
    lockbox_size: usize,
    #[arg(long, default_value_t = DEFAULT_C3_WAKE_BATCH_SIZE)]
    wake_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_C3_WAKE_PASSES)]
    wake_passes: usize,
    #[arg(long, default_value_t = DEFAULT_C3_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_C3_GEN0_LORA_STEPS)]
    gen0_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C3_GEN1_LORA_STEPS)]
    gen1_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C3_GEN2_LORA_STEPS)]
    gen2_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C3_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_C3_NATIVE_REPEATS)]
    native_repeats: usize,
    #[arg(long, default_value_t = DEFAULT_C3_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_C3_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct NobleWakeSleepC4Args {
    /// Opt in to Sprint 14 Wave C4 Matched-Operator High-Temperature Noble Wake-Sleep RSI (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run Part 1 live cross-repo integration, ARM64 native benchmark, & matched-operator corpus checks without GPU.
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    #[arg(long)]
    noble_codebase_bin: Option<PathBuf>,
    #[arg(long)]
    noble_gpu_lower_bin: Option<PathBuf>,
    #[arg(long)]
    noble_egglog_worker: Option<PathBuf>,
    #[arg(long)]
    noble_workspace_ro: Option<PathBuf>,
    #[arg(long)]
    clang_loader: Option<PathBuf>,
    #[arg(long)]
    clang_lib_path: Option<String>,
    #[arg(long)]
    clang_bin: Option<PathBuf>,
    #[arg(long)]
    cc_bin: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_C4_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_C4_BOOTSTRAP_SIZE)]
    bootstrap_size: usize,
    #[arg(long, default_value_t = DEFAULT_C4_DEV_EVAL_SIZE)]
    dev_eval_size: usize,
    #[arg(long, default_value_t = DEFAULT_C4_FORGE_A_SIZE)]
    forge_a_size: usize,
    #[arg(long, default_value_t = DEFAULT_C4_FORGE_B_SIZE)]
    forge_b_size: usize,
    #[arg(long, default_value_t = DEFAULT_C4_LOCKBOX_SIZE)]
    lockbox_size: usize,
    #[arg(long, default_value_t = DEFAULT_C4_WAKE_BATCH_SIZE)]
    wake_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_C4_WAKE_PASSES)]
    wake_passes: usize,
    #[arg(long, default_value_t = DEFAULT_C4_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_C4_GEN0_LORA_STEPS)]
    gen0_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C4_GEN1_LORA_STEPS)]
    gen1_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C4_GEN2_LORA_STEPS)]
    gen2_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C4_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_C4_NATIVE_REPEATS)]
    native_repeats: usize,
    #[arg(long, default_value_t = DEFAULT_C4_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_C4_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct NobleWakeSleepC5Args {
    /// Opt in to Sprint 15 Wave C5 Calibrated Word-0 Pure-BV64 Noble Wake-Sleep RSI (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run Part 1 live cross-repo integration, ARM64 native benchmark, & calibrated corpus checks without GPU.
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    #[arg(long)]
    noble_codebase_bin: Option<PathBuf>,
    #[arg(long)]
    noble_gpu_lower_bin: Option<PathBuf>,
    #[arg(long)]
    noble_egglog_worker: Option<PathBuf>,
    #[arg(long)]
    noble_workspace_ro: Option<PathBuf>,
    #[arg(long)]
    clang_loader: Option<PathBuf>,
    #[arg(long)]
    clang_lib_path: Option<String>,
    #[arg(long)]
    clang_bin: Option<PathBuf>,
    #[arg(long)]
    cc_bin: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_C5_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_C5_BOOTSTRAP_SIZE)]
    bootstrap_size: usize,
    #[arg(long, default_value_t = DEFAULT_C5_DEV_EVAL_SIZE)]
    dev_eval_size: usize,
    #[arg(long, default_value_t = DEFAULT_C5_FORGE_A_SIZE)]
    forge_a_size: usize,
    #[arg(long, default_value_t = DEFAULT_C5_FORGE_B_SIZE)]
    forge_b_size: usize,
    #[arg(long, default_value_t = DEFAULT_C5_LOCKBOX_SIZE)]
    lockbox_size: usize,
    #[arg(long, default_value_t = DEFAULT_C5_WAKE_BATCH_SIZE)]
    wake_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_C5_WAKE_PASSES)]
    wake_passes: usize,
    #[arg(long, default_value_t = DEFAULT_C5_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_C5_GEN0_LORA_STEPS)]
    gen0_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C5_GEN1_LORA_STEPS)]
    gen1_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C5_GEN2_LORA_STEPS)]
    gen2_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C5_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_C5_NATIVE_REPEATS)]
    native_repeats: usize,
    #[arg(long, default_value_t = DEFAULT_C5_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_C5_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct NobleFlatLineageC6Args {
    /// Opt in to Sprint 16 Wave C6 Documented Flat Noble Wake-Sleep Lineage (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU hygiene & live read-only noble check without GPU.
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_C6_LAYER_START)]
    layer_start: usize,
    #[arg(long, default_value_t = DEFAULT_C6_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_C6_GEN0_STEPS)]
    gen0_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C6_STAGE_STEPS)]
    stage_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C6_WAKE_BATCH_SIZE)]
    wake_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_C6_WAKE_PASSES)]
    wake_passes: usize,
    #[arg(long, default_value_t = DEFAULT_C6_PROBE_WAKE_PASSES)]
    probe_wake_passes: usize,
    #[arg(long, default_value_t = DEFAULT_C6_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_C6_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_C6_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(long, default_value = "unpinned")]
    envlab_seal_commit: String,
}

#[derive(Args, Clone, Debug)]
struct NobleDevFutilityC7Args {
    /// Opt in to Sprint 17 Wave C7-Dev DEV-Only Difficulty Ladder & Futility Gate (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Run pre-GPU hygiene & live `noble-stepper` 100% positive control without GPU.
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    require_cuda: bool,
    #[arg(long, default_value_t = 3)]
    num_seeds: usize,
    #[arg(long, default_value_t = DEFAULT_C7_LAYER_START)]
    layer_start: usize,
    #[arg(long, default_value_t = DEFAULT_C7_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_C7_GRAD_ACCUM)]
    grad_accum: usize,
    #[arg(long, default_value_t = DEFAULT_C7_GEN0_STEPS)]
    gen0_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C7_STAGE_STEPS)]
    stage_steps: usize,
    #[arg(long, default_value_t = DEFAULT_C7_WAKE_BATCH_SIZE)]
    wake_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_C7_WAKE_PASSES)]
    wake_passes: usize,
    #[arg(long, default_value_t = DEFAULT_C7_PROBE_WAKE_PASSES)]
    probe_wake_passes: usize,
    #[arg(long, default_value_t = DEFAULT_C7_TIER_WAKE_PASSES)]
    tier_wake_passes: usize,
    #[arg(long, default_value_t = DEFAULT_C7_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_C7_GPU_BAIL_CAP_SECS)]
    gpu_bail_cap_secs: f64,
    #[arg(long, default_value_t = DEFAULT_C7_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_C7_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct LatentCommsArgs {
    /// Opt in to Wave Z1 (Latent-Space Multi-Agent Communication on live RWKV7-G1j-1.5B).
    /// Without this flag exits `0` with `disabled_default_off`, `0.0` alpha spent, zero writes.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must pass both autonomous-loop and skill-cache write-path firewalls).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON (firewalled).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Optional layer limit for RWKV7-G1j-1.5B (`None` = full 24-layer depth).
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    /// Strictly require CUDA GPU execution.
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_LATENT_COMMS_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_DEV_PER_REGIME)]
    dev_per_regime: usize,
    #[arg(long, default_value_t = DEFAULT_EVAL_PER_REGIME)]
    eval_per_regime: usize,
    #[arg(long, default_value_t = DEFAULT_TEXT_COMM_MAX_TOKENS)]
    text_comm_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_ANSWER_MAX_TOKENS)]
    answer_max_tokens: usize,
    /// Enable Wave Z2 drift-subtraction (`ΔS - ΔS_null`) + orthogonal null-subspace (`P_⊥ ΔS`)
    /// + orthogonal `#163` blackboard arms (writes `LATENT_COMMS_Z2_RESULTS.json`).
    #[arg(long)]
    wave_z2: bool,
}

#[derive(Args, Clone, Debug)]
struct EgglogSkillsArgs {
    /// Opt in to Wave E2 pure-Rust Egglog E-Graph skill compression & M=3 sleep consolidation (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_SKILLS_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_SKILLS_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
}

#[derive(Args, Clone, Debug)]
struct EgglogSkillsV2Args {
    /// Opt in to Wave E3 precedence-aware Egglog M=3 sleep consolidation & 1-shot Gen-6 calling (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_V2_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_V2_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_V2_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_EGGLOG_V2_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
}

#[derive(Args, Clone, Debug)]
struct StackedEgglogRsiArgs {
    /// Opt in to Wave R1 closed multi-generation stacked Egglog M=3 self-improvement (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value = DEFAULT_R1_ATTEMPT_ID)]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_R1_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_R1_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_R1_DEV_MAX_CANDIDATES)]
    dev_max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_R1_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_R1_QWEN3_MAX_NEW_TOKENS)]
    qwen3_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_R1_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
}

#[derive(Args, Clone, Debug)]
struct StackedEgglogRsiV2Args {
    /// Opt in to Wave R2 pure-prose stacked multi-generation Egglog M=3 self-improvement (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Pre-freeze DEV-only calibration check (`0` lockbox access).
    #[arg(long)]
    calibrate_dev_only: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value = DEFAULT_R2_ATTEMPT_ID)]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_R2_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_R2_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_R2_DEV_MAX_CANDIDATES)]
    dev_max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_R2_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_R2_QWEN3_MAX_NEW_TOKENS)]
    qwen3_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_R2_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
}

#[derive(Args, Clone, Debug)]
struct StackedEgglogRsiV3Args {
    /// Opt in to Wave R3 pure-prose stacked multi-generation Egglog M=3 self-improvement (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    /// Pre-freeze DEV-only calibration check (`0` lockbox access).
    #[arg(long)]
    calibrate_dev_only: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value = DEFAULT_R3_ATTEMPT_ID)]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_R3_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_R3_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_R3_DEV_MAX_CANDIDATES)]
    dev_max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_R3_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_R3_QWEN3_MAX_NEW_TOKENS)]
    qwen3_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_R3_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
}

#[derive(Args, Clone, Debug)]
struct GrowConsolidateArgs {
    /// Opt in to Wave Y5+Y1 function-preserving parameter growth + sleep consolidation (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_GROW_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_GROW_MAX_CANDIDATES)]
    max_candidates: usize,
    #[arg(long, default_value_t = DEFAULT_GROW_MAX_NEW_TOKENS)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
}

#[derive(Args, Clone, Debug)]
struct LatentBridgeArgs {
    /// Opt in to Wave Z3 (Trained Compact BF16 Latent Bridge on live RWKV7-G1j-1.5B).
    /// Without this flag exits `0` with `disabled_default_off`, `0.0` alpha spent, zero writes.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must pass both autonomous-loop and skill-cache write-path firewalls).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON (firewalled).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Optional layer limit for RWKV7-G1j-1.5B (`None` = full 24-layer depth).
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    /// Strictly require CUDA GPU execution.
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_LATENT_COMMS_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_DEV_TRAIN_PER_REGIME)]
    dev_train_per_regime: usize,
    #[arg(long, default_value_t = DEFAULT_DEV_VAL_PER_REGIME)]
    dev_val_per_regime: usize,
    #[arg(long, default_value_t = DEFAULT_EVAL_PER_REGIME)]
    eval_per_regime: usize,
    #[arg(long, default_value_t = DEFAULT_TEXT_COMM_MAX_TOKENS)]
    text_comm_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_ANSWER_MAX_TOKENS)]
    answer_max_tokens: usize,
}

#[derive(Args, Clone, Debug)]
struct HybridMixArgs {
    /// Opt in to Wave Y6 novel model mixing & cross-family adaptive hybrid benchmark (`0.0` alpha).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_HYBRID_MIX_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_HYBRID_RWKV7_MAX_NEW_TOKENS)]
    rwkv7_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_HYBRID_QWEN3_MAX_NEW_TOKENS)]
    qwen3_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_HYBRID_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
    /// Enable Wave Y6-v2 fixes (equal-Frobenius-norm balancing, contrastive domain-exclusive E=2
    /// routers, execution-aware DEV selection, and Track B pure public-check-failure escalation;
    /// writes `HYBRID_MIX_V2_RESULTS.json` while preserving Wave Y6 intact).
    #[arg(long)]
    v2_normalized: bool,
    /// Enable Wave Y6-v3 fixes (sequence-locked prompt-level E=2 expert gating, separate native
    /// prompt-routed `lm_head` deltas with zero upscaling, `min`-norm safe shared baseline, and
    /// accelerated Track B check-gated hybrid; writes `HYBRID_MIX_V3_RESULTS.json`).
    #[arg(long)]
    v3_seq_locked: bool,
    /// Enable Wave Y7 (`E=3` continual prompt-locked modular RWKV-7 + `RoutedLmHeadDeltasE3` +
    /// super-Pareto `RWKV-7`/`Qwen3-8B` hybrid on `N = 54` + `12` retention; writes
    /// `HYBRID_MIX_V4_E3_RESULTS.json`).
    #[arg(long)]
    v4_e3: bool,
}

#[derive(Args, Clone, Debug)]
struct HybridMixV5Args {
    /// Opt in to Wave Y8 (`hybrid-mix-v5`) benchmark (`0.0` alpha, `regime = "sleep_consolidation"`).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_HYBRID_MIX_V5_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_HYBRID_RWKV7_MAX_NEW_TOKENS)]
    rwkv7_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_HYBRID_QWEN3_MAX_NEW_TOKENS)]
    qwen3_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_HYBRID_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
    #[arg(long, default_value_t = DEFAULT_Y8_TRACK_C_DEV_TRAIN)]
    track_c_dev_train: usize,
    #[arg(long, default_value_t = DEFAULT_Y8_TRACK_C_DEV_VAL)]
    track_c_dev_val: usize,
    #[arg(long, default_value_t = DEFAULT_Y8_TRACK_C_EVAL)]
    track_c_eval: usize,
    #[arg(long, default_value_t = DEFAULT_Y8_TRACK_C_DSL_MAX_TOKENS)]
    track_c_dsl_max_tokens: usize,
}

#[derive(Args, Clone, Debug)]
struct RwkvMegaSwarmArgs {
    /// Opt in to Wave S2 (`rwkv-mega-swarm`) scaling benchmark (`0.0` existing-campaign alpha,
    /// `optimizer_updates = 0`, `teacher_calls = 0`). Without this flag exits `0` default-off.
    #[arg(long)]
    enable_experiment: bool,
    /// Run zero-GPU pre-flight verification (memory budget math, N=1,024 VM expressibility, 256B codec).
    #[arg(long)]
    pre_gpu_only: bool,
    /// Optional comma-separated list of shard JSON reports to merge into a 3-Spark cluster aggregate.
    #[arg(long)]
    merge_shards: Option<String>,
    /// Scratch run root (firewalled from protected production/ledger/VAL/lockbox paths).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional output JSON file path (firewalled).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    /// Skip Track A3 (`Qwen3-8B` control) — useful for fast synchronized 3-Spark RWKV-7 cluster waves.
    #[arg(long)]
    skip_qwen3: bool,
    /// Skip Track A2 (context-length invariance proof).
    #[arg(long)]
    skip_track_a2: bool,
    /// Skip Track B (live 512/1,024-agent synthesis + 256B telepathy wave).
    #[arg(long)]
    skip_track_b: bool,
    /// Require CUDA backend (fail closed if CUDA unavailable).
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_S2_SEED)]
    seed: u64,
    /// Safe pre-allocation memory guard inside 48 GB Spark systemd cap (default `42.0` GB).
    #[arg(long, default_value_t = DEFAULT_S2_MAX_MEM_GB)]
    max_mem_gb: f64,
    #[arg(long, default_value_t = DEFAULT_S2_DECODE_TOKENS)]
    decode_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_S2_PROMPT_LEN)]
    prompt_len: usize,
    #[arg(long, default_value_t = DEFAULT_S2_CTX_BATCH)]
    ctx_batch: usize,
    #[arg(long, default_value_t = DEFAULT_S2_SYNTH_MAX_NEW_TOKENS)]
    synth_max_new_tokens: usize,
    /// Comma-separated RWKV-7 Track A1 batch sizes (default `1,8,16,32,64,128,256,512,1024,2048`).
    #[arg(long)]
    rwkv_batches: Option<String>,
    /// Comma-separated RWKV-7 Track A2 context lengths (default `64,512,2048`).
    #[arg(long)]
    rwkv_ctx_lens: Option<String>,
    /// Comma-separated Qwen3-8B Track A3 batch sizes (default `1,8,16,32`).
    #[arg(long)]
    qwen3_batches: Option<String>,
    /// Comma-separated Qwen3-8B Track A3 context lengths (default `512,2048`).
    #[arg(long)]
    qwen3_ctx_lens: Option<String>,
    /// Comma-separated Track B mega-swarm live agent counts (default `512,1024`).
    #[arg(long)]
    track_b_sizes: Option<String>,
    /// Track C 3-Spark fleet shard index (`0 <= shard_idx < num_shards`).
    #[arg(long, default_value_t = 0)]
    shard_idx: usize,
    /// Track C total number of synchronized cluster shards (`1` for single Spark, `3` for 3-Spark fleet).
    #[arg(long, default_value_t = 1)]
    num_shards: usize,
    #[arg(long, default_value_t = DEFAULT_S2_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
}

#[derive(Args, Clone, Debug)]
struct SwarmFrontierB0Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_H1_DATASET_DIR)]
    dataset_dir: PathBuf,
    #[arg(long, default_value = DEFAULT_H1_MANIFEST_PATH)]
    manifest_path: PathBuf,
    #[arg(long, default_value = DEFAULT_B0_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_B0_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_B0_STAGE1_B)]
    stage1_b: usize,
    #[arg(long, default_value_t = DEFAULT_B0_STAGE2_B_MAIN)]
    stage2_b_main: usize,
    #[arg(long, default_value_t = DEFAULT_B0_STAGE2_B_CTRL)]
    stage2_b_ctrl: usize,
    #[arg(long, default_value_t = DEFAULT_B0_RWKV_MAX_TOK_A)]
    rwkv_max_tok_a: usize,
    #[arg(long, default_value_t = DEFAULT_B0_RWKV_MAX_TOK_B)]
    rwkv_max_tok_b: usize,
    #[arg(long, default_value_t = DEFAULT_B0_RWKV_MAX_TOK_C)]
    rwkv_max_tok_c: usize,
    #[arg(long, default_value_t = DEFAULT_B0_QWEN_MAX_TOK_A)]
    qwen_max_tok_a: usize,
    #[arg(long, default_value_t = DEFAULT_B0_QWEN_MAX_TOK_B)]
    qwen_max_tok_b: usize,
    #[arg(long, default_value_t = DEFAULT_B0_QWEN_MAX_TOK_C)]
    qwen_max_tok_c: usize,
    #[arg(long, default_value_t = DEFAULT_B0_EARLY_FINISH_FRAC)]
    early_finish_frac: f64,
    #[arg(long, default_value_t = 0)]
    qwen_bon_n: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit: usize,
    #[arg(long, default_value_t = DEFAULT_B0_CPU_THREADS)]
    cpu_threads: usize,
    #[arg(long, default_value = DEFAULT_H1_PYTHON_BIN)]
    python_bin: String,
    #[arg(long, default_value = DEFAULT_H1_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value_t = DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value_t = DEFAULT_B0_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
}

#[derive(Args, Clone, Debug)]
struct LatentSweBridgeZ12Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_Z12_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_Z12_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z12_SWARM_B)]
    swarm_b: usize,
    #[arg(long, default_value_t = DEFAULT_Z12_MAX_TOK_SWE)]
    max_tok_swe: usize,
    #[arg(long, default_value_t = DEFAULT_Z12_MAX_TOK_BIT)]
    max_tok_bit: usize,
    #[arg(long, default_value_t = DEFAULT_Z12_NLL_MAX_TOK)]
    nll_max_tok: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit: usize,
    #[arg(long, default_value_t = DEFAULT_Z12_CPU_THREADS)]
    cpu_threads: usize,
    #[arg(long, default_value = DEFAULT_H1_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value_t = DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value_t = DEFAULT_Z12_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct LatentPactExecZ13Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_Z13_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_Z13_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z13_MAX_TOK_PATCH)]
    max_tok_patch: usize,
    #[arg(long, default_value_t = DEFAULT_Z13_MAX_TOK_H3B)]
    max_tok_h3b: usize,
    #[arg(long, default_value_t = DEFAULT_Z13_QWEN_TEXT_MAX_TOK)]
    qwen_text_max_tok: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit: usize,
    #[arg(long, default_value_t = DEFAULT_Z13_CPU_THREADS)]
    cpu_threads: usize,
    #[arg(long, default_value = DEFAULT_H1_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value_t = DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value_t = DEFAULT_Z13_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct LatentExperienceZ14Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_Z14_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_Z14_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z14_MAX_TOK_Q)]
    max_tok_q: usize,
    #[arg(long, default_value_t = DEFAULT_Z14_MAX_TOK_PATCH)]
    max_tok_patch: usize,
    #[arg(long, default_value_t = DEFAULT_Z14_QWEN_TEXT_MAX_TOK)]
    qwen_text_max_tok: usize,
    #[arg(long, default_value_t = DEFAULT_Z14_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_Z14_LORA_STEPS)]
    lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z14_LORA_GRAD_ACCUM)]
    lora_grad_accum: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit: usize,
    #[arg(long, default_value_t = DEFAULT_Z14_CPU_THREADS)]
    cpu_threads: usize,
    #[arg(long, default_value = DEFAULT_H1_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value_t = DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value_t = DEFAULT_Z14_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct LatentCommutativityZ15Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_Z15_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_Z15_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z15_QWEN_TEXT_MAX_TOK)]
    qwen_text_max_tok: usize,
    #[arg(long, default_value_t = DEFAULT_Z15_NOBLE_MAX_TOK)]
    noble_max_tok: usize,
    #[arg(long, default_value_t = DEFAULT_Z15_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_Z15_TRACK_B_LORA_STEPS)]
    track_b_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z15_TRACK_C_LORA_STEPS)]
    track_c_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z15_LORA_GRAD_ACCUM)]
    lora_grad_accum: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit: usize,
    #[arg(long, default_value_t = DEFAULT_Z15_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_Z15_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct LatentKillswitchZ16Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_Z16_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_Z16_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z16_NOBLE_MAX_TOK)]
    noble_max_tok: usize,
    #[arg(long, default_value_t = DEFAULT_Z16_LORA_RANK)]
    lora_rank: usize,
    #[arg(long, default_value_t = DEFAULT_Z16_TRACK_A_LORA_STEPS)]
    track_a_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z16_TRACK_B_LORA_STEPS)]
    track_b_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z16_TRACK_C_LORA_STEPS)]
    track_c_lora_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z16_LORA_GRAD_ACCUM)]
    lora_grad_accum: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit: usize,
    #[arg(long, default_value_t = DEFAULT_Z16_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_Z16_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct TypedSwarmU1Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_U1_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    llama_url: Option<String>,
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_U1_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_U1_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_U1_INKLING_SLOTS)]
    inkling_slots: usize,
    #[arg(long, default_value_t = DEFAULT_U1_WIRE_MAX_TOKENS)]
    wire_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_U1_ATT2_THINK_TOKENS)]
    att2_think_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_U1_ATT3_THINK_TOKENS)]
    att3_think_tokens: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit: usize,
    #[arg(long, default_value_t = DEFAULT_U1_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_U1_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct TypedSwarmU2Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_U2_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    llama_url: Option<String>,
    #[arg(long)]
    noble_stepper_bin: Option<PathBuf>,
    #[arg(long)]
    noble_gpu_lower_bin: Option<PathBuf>,
    #[arg(long)]
    hw46_corpus_json: Option<PathBuf>,
    #[arg(long)]
    alive_tv_bin: Option<PathBuf>,
    #[arg(long)]
    opt_bin: Option<PathBuf>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_U2_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_U2_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_U2_INKLING_SLOTS)]
    inkling_slots: usize,
    #[arg(long, default_value_t = DEFAULT_U2_PART_A_WIRE_MAX_TOKENS)]
    part_a_wire_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_U2_PART_A_ATT2_THINK_TOKENS)]
    part_a_att2_think_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_U2_PART_A_ATT3_THINK_TOKENS)]
    part_a_att3_think_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_U2_PART_B_CODE_MAX_TOKENS)]
    part_b_code_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_U2_PART_B_ATT2_THINK_TOKENS)]
    part_b_att2_think_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_U2_PART_B_ATT3_THINK_TOKENS)]
    part_b_att3_think_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_U2_PART_B_CPU_ENUM_BUDGET_MS)]
    part_b_cpu_enum_budget_ms: u64,
    #[arg(long, default_value_t = DEFAULT_U2_PART_B_CPU_ENUM_THREADS)]
    part_b_cpu_enum_threads: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit_part_a: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit_part_b: usize,
    #[arg(long, default_value_t = DEFAULT_U2_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_U2_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct PccKernelRsiK1Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = "finalize")]
    phase: String,
    #[arg(long, default_value = "/tmp/wave-k1-stage")]
    stage_dir: PathBuf,
    #[arg(long, default_value = DEFAULT_K1_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_K1_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_K1_BATCH_SIZE)]
    batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_K1_THINK_TOKENS)]
    think_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_K1_MAX_NEW_TOKENS)]
    answer_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_K1_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_K1_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct SsaRewriteRsiK2Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = "stage1a-cpu")]
    phase: String,
    #[arg(long, default_value = DEFAULT_K2_FINAL_OUT)]
    out: PathBuf,
    #[arg(long, default_value = "/tmp/wave-k2-stage")]
    stage_dir: PathBuf,
    #[arg(long, default_value = DEFAULT_K2_NOBLE_REPO)]
    noble_repo: PathBuf,
    #[arg(long, default_value = DEFAULT_K2_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = DEFAULT_K2_LEAN_BIN)]
    lean_bin: PathBuf,
    #[arg(long, default_value = DEFAULT_K2_LOWER_BIN)]
    lower_bin: PathBuf,
    #[arg(long, default_value = DEFAULT_K2_LLVM_BIN_DIR)]
    llvm_bin_dir: PathBuf,
    #[arg(long, default_value = DEFAULT_K2_CLANG_BIN)]
    clang_bin: PathBuf,
    #[arg(long)]
    llama_url: Option<String>,
    #[arg(
        long,
        default_value = "Inkling-2-Mini-UD-Q4_K_M.gguf (26.4B total / 3.4B active MoE, llama-server CUDA)"
    )]
    model_name: String,
    #[arg(long, default_value = "unpinned")]
    model_weights_sha256: String,
    #[arg(long, default_value_t = DEFAULT_K2_INKLING_SLOTS)]
    inkling_slots: usize,
    #[arg(long, default_value_t = DEFAULT_K2_MAX_THINK_TOKENS)]
    max_think_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_K2_MAX_ANSWER_TOKENS)]
    max_answer_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_K2_TEMPERATURE)]
    temperature: f64,
    #[arg(long, default_value_t = DEFAULT_K2_TOP_P)]
    top_p: f64,
    #[arg(long, default_value_t = DEFAULT_K2_NUM_SEEDS)]
    num_seeds: usize,
    #[arg(long, default_value_t = DEFAULT_K2_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_K2_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value_t = 8)]
    lean_threads: usize,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
    #[arg(long)]
    library_path: Option<PathBuf>,
    #[arg(long)]
    expected_library_sha256: Option<String>,
    #[arg(long)]
    residuals_out: Option<PathBuf>,
}

#[derive(Args, Clone, Debug)]
struct WaveW5Stage1aArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = "models/hf/Qwen/Qwen3-8B/tokenizer.json")]
    tokenizer_path: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = DEFAULT_W5_STAGE1A_OUT)]
    out: PathBuf,
}

#[derive(Args, Clone, Debug)]
struct WaveW5Stage1bArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = DEFAULT_W5_STAGE1B_OUT)]
    out: PathBuf,
    #[arg(long, default_value = "/tmp/wave-w5-smoke")]
    work_dir: PathBuf,
    #[arg(long, default_value_t = DEFAULT_W5_SMOKE_GPU_CAP_SECS)]
    active_gpu_cap_secs: f64,
}

#[derive(Args, Clone, Debug)]
struct WaveW5Stage2Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = DEFAULT_W5_STAGE2_OUT)]
    out: PathBuf,
    #[arg(long, default_value = "/tmp/wave-w5-stage2")]
    work_dir: PathBuf,
    #[arg(long, default_value_t = DEFAULT_W5_STAGE2_GPU_CAP_SECS)]
    gpu_cap_secs: f64,
    #[arg(long)]
    search_failure_cap: Option<usize>,
    #[arg(long)]
    search_k: Option<usize>,
}

#[derive(Args, Clone, Debug)]
struct WaveW5EvalChildArgs {
    #[arg(long)]
    request_json: PathBuf,
}

#[derive(Args, Clone, Debug)]
struct WaveW6Stage1aArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W6_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long, default_value_t = 0)]
    knob_preset_index: usize,
    #[arg(long, default_value = "models/hf/Qwen/Qwen3-8B/tokenizer.json")]
    tokenizer_path: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "data/evidence/wave_w6_stage1a_dev.json")]
    out: PathBuf,
    #[arg(long)]
    sealed_eval_stage1c_receipt: Option<PathBuf>,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW6Stage1bArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W6_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long, default_value_t = 0)]
    knob_preset_index: usize,
    #[arg(long)]
    stage1a_dev_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "/tmp/wave-w6-stage1b")]
    work_dir: PathBuf,
    #[arg(long, default_value = "data/evidence/wave_w6_stage1b_smoke.json")]
    out: PathBuf,
    #[arg(long, default_value_t = 0.0)]
    prior_cum_worker_secs: f64,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW6Stage1cArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W6_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long, default_value_t = 0)]
    knob_preset_index: usize,
    #[arg(long, default_value_t = 1)]
    attempt_index: usize,
    #[arg(long)]
    stage1b_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "data/evidence/wave_w6_stage1c_calib.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW6Stage2aArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W6_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long, default_value_t = 0)]
    knob_preset_index: usize,
    #[arg(long)]
    stage1a_eval_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value_t = 0)]
    shard_idx: usize,
    #[arg(long, default_value_t = 1)]
    num_shards: usize,
    #[arg(long, default_value = "data/evidence/wave_w6_stage2a_shard0.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW6Stage2aMergeArgs {
    #[arg(long, default_value = DEFAULT_W6_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long, default_value_t = 0)]
    knob_preset_index: usize,
    #[arg(long, required = true)]
    shards: Vec<PathBuf>,
    #[arg(long, default_value = "data/evidence/wave_w6_stage2a_merged.json")]
    out: PathBuf,
}

#[derive(Args, Clone, Debug)]
struct WaveW6Stage2bArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W6_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long, default_value_t = 0)]
    knob_preset_index: usize,
    #[arg(long)]
    stage2a_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "/tmp/wave-w6-stage2b")]
    work_dir: PathBuf,
    #[arg(long, default_value = "data/evidence/wave_w6_stage2b_consolidate.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW6Stage2cArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W6_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long, default_value_t = 0)]
    knob_preset_index: usize,
    #[arg(long)]
    stage1a_eval_receipt: PathBuf,
    #[arg(long)]
    stage2b_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "/tmp/wave-w6-stage2c")]
    work_dir: PathBuf,
    #[arg(long, default_value = "data/evidence/wave_w6_stage2c_eval.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW6EvalChildArgs {
    #[arg(long)]
    request_json: PathBuf,
}

#[derive(Args, Clone, Debug)]
struct WaveW7DevProbeArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W6_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "/tmp/wave-w7-probe/w7_dev_probe_128.json")]
    out: PathBuf,
}

#[derive(Args, Clone, Debug)]
struct WaveW7RustcoreProbeArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    cpu_only: bool,
    #[arg(long)]
    dose_sweep_only: bool,
    #[arg(long, default_value = DEFAULT_W6_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "/tmp/wave-w7-probe/w7_rustcore_probe_64.json")]
    out: PathBuf,
}

#[derive(Args, Clone, Debug)]
struct WaveW7Stage1aDevArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W7_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long, default_value = "models/hf/Qwen/Qwen3-8B/tokenizer.json")]
    tokenizer_path: PathBuf,
    #[arg(long, default_value = ".")]
    repo_root: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "data/evidence/wave_w7_stage1a_dev.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW7Stage1b1Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W7_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long)]
    stage1a_dev_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = ".")]
    repo_root: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "data/evidence/wave_w7_stage1b1.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW7Stage1b2Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W7_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long)]
    stage1b1_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = ".")]
    repo_root: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "/workspace/w5-pilot-work/wave-w7-stage1b2")]
    work_dir: PathBuf,
    #[arg(long, default_value = "data/evidence/wave_w7_stage1b2.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW7Stage1cArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W7_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long)]
    stage1b2_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = ".")]
    repo_root: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "data/evidence/wave_w7_stage1c.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW7Stage2aArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W7_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long)]
    stage1c_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long)]
    shard_idx: usize,
    #[arg(long, default_value_t = 3)]
    num_shards: usize,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW7Stage2aMergeArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W7_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long)]
    stage1c_receipt: PathBuf,
    #[arg(long = "shard", required = true)]
    shards: Vec<PathBuf>,
    #[arg(long, default_value = "data/evidence/wave_w7_stage2a_merged.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW7Stage2bArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W7_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long)]
    stage2a_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "/workspace/w5-pilot-work/wave-w7-stage2b")]
    work_dir: PathBuf,
    #[arg(long, default_value = "data/evidence/wave_w7_stage2b.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW7Stage1aEvalArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W7_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long)]
    stage2b_receipt: PathBuf,
    #[arg(long, default_value = "models/hf/Qwen/Qwen3-8B/tokenizer.json")]
    tokenizer_path: PathBuf,
    #[arg(long, default_value = ".")]
    repo_root: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "data/evidence/wave_w7_stage1a_eval.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW7Stage2cArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W7_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long)]
    stage2b_receipt: PathBuf,
    #[arg(long)]
    stage1a_eval_receipt: PathBuf,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long, default_value = "/workspace/w5-pilot-work/wave-w7-stage2c")]
    work_dir: PathBuf,
    #[arg(long, default_value = "data/evidence/wave_w7_stage2c_eval.json")]
    out: PathBuf,
    #[arg(long)]
    allow_dirty_git: bool,
}

#[derive(Args, Clone, Debug)]
struct WaveW7EvalChildArgs {
    #[arg(long)]
    request: PathBuf,
}

#[derive(Args, Clone, Debug)]
struct WaveW8DevTrialArgs {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long, default_value = DEFAULT_W7_SPEC_PATH)]
    spec: PathBuf,
    #[arg(long)]
    stage2a_merged: PathBuf,
    #[arg(long = "shard", required = true)]
    shards: Vec<PathBuf>,
    #[arg(long)]
    arm: String,
    #[arg(long, default_value = DEFAULT_W5_MODEL_DIR)]
    model_dir: PathBuf,
    #[arg(long, default_value = "rustc")]
    rustc_bin: String,
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args, Clone, Debug)]
struct WaveValidateSpecArgs {
    #[arg(long)]
    spec: PathBuf,
    #[arg(long, default_value = ".")]
    repo_root: PathBuf,
}

#[derive(Args, Clone, Debug)]
struct Hw46UnifiedAttribU3Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_U3_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    llama_url: Option<String>,
    #[arg(long)]
    noble_gpu_lower_bin: Option<PathBuf>,
    #[arg(long)]
    hw46_corpus_json: Option<PathBuf>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_U3_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_U3_QWEN3_BATCH_SIZE)]
    qwen3_batch_size: usize,
    #[arg(long, default_value_t = DEFAULT_U3_INKLING_SLOTS)]
    inkling_slots: usize,
    #[arg(long, default_value_t = DEFAULT_U3_MAX_THINK_TOKENS)]
    max_think_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_U3_MAX_CODE_TOKENS)]
    max_code_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_U3_CPU_ENUM_BUDGET_MS)]
    cpu_enum_budget_ms: u64,
    #[arg(long, default_value_t = DEFAULT_U3_CPU_ENUM_THREADS)]
    cpu_enum_threads: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit: usize,
    #[arg(long, default_value_t = DEFAULT_U3_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = DEFAULT_U3_NOBLE_COMMIT)]
    noble_commit: String,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct SwarmFrontierB1Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_H1_DATASET_DIR)]
    dataset_dir: PathBuf,
    #[arg(long, default_value = DEFAULT_H1_MANIFEST_PATH)]
    manifest_path: PathBuf,
    #[arg(long, default_value = DEFAULT_B1_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    w1_rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    base_rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long, default_value = EXPECTED_W1_CHECKPOINT_SHA256)]
    expected_w1_sha256: String,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_B1_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_B1_STAGE1_B)]
    stage1_b: usize,
    #[arg(long, default_value_t = DEFAULT_B1_STAGE2_B_MAIN)]
    stage2_b_main: usize,
    #[arg(long, default_value_t = DEFAULT_B1_STAGE2_B_CTRL)]
    stage2_b_ctrl: usize,
    #[arg(long, default_value_t = DEFAULT_B1_RWKV_MAX_TOK_A)]
    rwkv_max_tok_a: usize,
    #[arg(long, default_value_t = DEFAULT_B1_RWKV_MAX_TOK_B)]
    rwkv_max_tok_b: usize,
    #[arg(long, default_value_t = DEFAULT_B1_RWKV_MAX_TOK_C)]
    rwkv_max_tok_c: usize,
    #[arg(long, default_value_t = DEFAULT_B1_QWEN_MAX_TOK_A)]
    qwen_max_tok_a: usize,
    #[arg(long, default_value_t = DEFAULT_B1_QWEN_MAX_TOK_B)]
    qwen_max_tok_b: usize,
    #[arg(long, default_value_t = DEFAULT_B1_QWEN_MAX_TOK_C)]
    qwen_max_tok_c: usize,
    #[arg(long, default_value_t = DEFAULT_B1_EARLY_FINISH_FRAC)]
    early_finish_frac: f64,
    #[arg(long, default_value_t = 2)]
    qwen_bon_n: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit: usize,
    #[arg(long, default_value_t = DEFAULT_B1_CPU_THREADS)]
    cpu_threads: usize,
    #[arg(long, default_value = DEFAULT_H1_PYTHON_BIN)]
    python_bin: String,
    #[arg(long, default_value = DEFAULT_H1_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value_t = DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value_t = DEFAULT_B1_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
}

#[derive(Args, Clone, Debug)]
struct SwarmFrontierB2Args {
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    pre_gpu_only: bool,
    #[arg(long, default_value = DEFAULT_H1_DATASET_DIR)]
    dataset_dir: PathBuf,
    #[arg(long, default_value = DEFAULT_H1_MANIFEST_PATH)]
    manifest_path: PathBuf,
    #[arg(long, default_value = DEFAULT_B2_OUT_PATH)]
    out: PathBuf,
    #[arg(long)]
    base_rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    w1_rwkv7_dir: Option<PathBuf>,
    #[arg(long, default_value = EXPECTED_W1_CHECKPOINT_SHA256)]
    expected_w1_sha256: String,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_B2_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_B2_STAGE1_B)]
    stage1_b: usize,
    #[arg(long, default_value_t = DEFAULT_B2_STAGE2_B)]
    stage2_b: usize,
    #[arg(long, default_value_t = DEFAULT_B2_HARVEST_B)]
    harvest_b: usize,
    #[arg(long, default_value_t = DEFAULT_B2_RWKV_MAX_TOK_A)]
    rwkv_max_tok_a: usize,
    #[arg(long, default_value_t = DEFAULT_B2_RWKV_MAX_TOK_B)]
    rwkv_max_tok_b: usize,
    #[arg(long, default_value_t = DEFAULT_B2_RWKV_MAX_TOK_C)]
    rwkv_max_tok_c: usize,
    #[arg(long, default_value_t = DEFAULT_B2_PASS1_MAX_TOK)]
    pass1_max_tok: usize,
    #[arg(long, default_value_t = DEFAULT_B2_EARLY_FINISH_FRAC)]
    early_finish_frac: f64,
    #[arg(long, default_value_t = DEFAULT_B2_BRANCH_SAMPLE_STEPS)]
    branch_sample_steps: usize,
    #[arg(long, default_value_t = 384)]
    max_train_seq_len: usize,
    #[arg(long, default_value_t = 48)]
    anchor_rank_c: usize,
    #[arg(long, default_value_t = 96)]
    anchor_rank_ffn: usize,
    #[arg(long, default_value_t = 0)]
    smoke_limit: usize,
    #[arg(long, default_value_t = DEFAULT_B2_CPU_THREADS)]
    cpu_threads: usize,
    #[arg(long, default_value = DEFAULT_H1_PYTHON_BIN)]
    python_bin: String,
    #[arg(long, default_value = DEFAULT_H1_RUSTC_BIN)]
    rustc_bin: String,
    #[arg(long, default_value_t = DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS)]
    subprocess_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS)]
    rustc_compile_timeout_secs: u64,
    #[arg(long, default_value_t = DEFAULT_H1_SANDBOX_MEM_MB)]
    sandbox_mem_mb: u64,
    #[arg(long, default_value_t = DEFAULT_B2_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long, default_value = "unpinned")]
    rsilab_commit: String,
}

#[derive(Args, Clone, Debug)]
struct Arch16QuadPillarArgs {
    /// Opt in to Wave Z9 (`arch16-quad-pillar`) full quad-pillar unification benchmark
    /// (`regime = "latent_telepathy"`, `0.0` existing-campaign alpha, `0` teacher calls).
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Path to frozen HuggingFace `Qwen3-8B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    qwen3_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    max_qwen3_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_Z9_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z9_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
    #[arg(long, default_value_t = DEFAULT_Z9_RWKV7_MAX_NEW_TOKENS)]
    rwkv7_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z9_QWEN3_MAX_NEW_TOKENS)]
    qwen3_max_new_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z9_DEV_TRAIN)]
    dev_train: usize,
    #[arg(long, default_value_t = DEFAULT_Z9_DEV_VAL)]
    dev_val: usize,
    #[arg(long, default_value_t = DEFAULT_Z9_EVAL_N)]
    eval_n: usize,
    #[arg(long, default_value_t = DEFAULT_Z9_STAGE_B_STEPS)]
    stage_b_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z9_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
}

#[derive(Args, Clone, Debug)]
struct LatentTelepathyArgs {
    /// Opt in to Wave Z4 (Pure-Rust/CUDA Layer-0 Input-Injected Latent-Space Telepathy on live RWKV7-G1j-1.5B).
    /// Without this flag exits `0` with `disabled_default_off`, `0.0` alpha spent, zero writes.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must pass both autonomous-loop and skill-cache write-path firewalls).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON (firewalled).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Optional layer limit for RWKV7-G1j-1.5B (`None` = full 24-layer depth).
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    /// Strictly require CUDA GPU execution.
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_TELEPATHY_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_DEV_TRAIN_EPISODES)]
    dev_train_episodes: usize,
    #[arg(long, default_value_t = DEFAULT_DEV_VAL_EPISODES)]
    dev_val_episodes: usize,
    #[arg(long, default_value_t = DEFAULT_EVAL_EPISODES)]
    eval_episodes: usize,
    #[arg(long, default_value_t = DEFAULT_STAGE_B_STEPS)]
    stage_b_steps: usize,
    #[arg(long, default_value_t = DEFAULT_EQUAL_TEXT_MAX_TOKENS)]
    equal_text_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
}

#[derive(Args, Clone, Debug)]
struct LatentRsiArgs {
    /// Opt in to Wave Z5 (Compressed 128-512 B Layer-0 Latent Telepathy + Live Multi-Agent RSI
    /// Executable Program Synthesis on RWKV7-G1j-1.5B). Without this flag exits `0` with
    /// `disabled_default_off`, `0.0` alpha spent, zero writes.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must pass both autonomous-loop and skill-cache write-path firewalls).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON (firewalled).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Optional layer limit for RWKV7-G1j-1.5B (`None` = full 24-layer depth).
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    /// Strictly require CUDA GPU execution.
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_LATENT_RSI_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_DEV_TRAIN_EPISODES)]
    part_a_dev_train: usize,
    #[arg(long, default_value_t = DEFAULT_DEV_VAL_EPISODES)]
    part_a_dev_val: usize,
    #[arg(long, default_value_t = DEFAULT_EVAL_EPISODES)]
    part_a_eval: usize,
    #[arg(long, default_value_t = DEFAULT_PART_A_STAGE_B_STEPS)]
    part_a_stage_b_steps: usize,
    #[arg(long, default_value_t = DEFAULT_EQUAL_TEXT_MAX_TOKENS)]
    equal_text_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_PART_B_DEV_TRAIN)]
    part_b_dev_train: usize,
    #[arg(long, default_value_t = DEFAULT_PART_B_DEV_VAL)]
    part_b_dev_val: usize,
    #[arg(long, default_value_t = DEFAULT_PART_B_EVAL)]
    part_b_eval: usize,
    #[arg(long, default_value_t = DEFAULT_PART_B_STAGE_B_STEPS)]
    part_b_stage_b_steps: usize,
    #[arg(long, default_value_t = DEFAULT_PART_B_TEXT_SUMMARY_TOKENS)]
    part_b_text_summary_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_PART_B_DSL_MAX_TOKENS)]
    part_b_dsl_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z5_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
}

#[derive(Args, Clone, Debug)]
struct LatentSupremacyArgs {
    /// Opt in to Wave Z6 (Multi-Hop `A -> B -> C` Zero-Label Compressed Layer-0 Latent Telepathy
    /// Supremacy on RWKV7-G1j-1.5B). Without this flag exits `0` with `disabled_default_off`,
    /// `0.0` alpha spent, zero writes.
    #[arg(long)]
    enable_experiment: bool,
    /// Scratch run root (must pass both autonomous-loop and skill-cache write-path firewalls).
    #[arg(long)]
    root: Option<PathBuf>,
    /// Optional extra copy of the aggregate-only results JSON (firewalled).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Path to frozen HuggingFace `RWKV7-G1j-1.5B` directory (passed at runtime; never hardcoded).
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    /// Optional layer limit for RWKV7-G1j-1.5B (`None` = full 24-layer depth).
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    /// Strictly require CUDA GPU execution.
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_LATENT_SUPREMACY_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z6_DEV_TRAIN)]
    dev_train: usize,
    #[arg(long, default_value_t = DEFAULT_Z6_DEV_VAL)]
    dev_val: usize,
    #[arg(long, default_value_t = DEFAULT_Z6_EVAL)]
    eval: usize,
    #[arg(long, default_value_t = DEFAULT_Z6_STAGE_B_STEPS)]
    stage_b_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z6_TEXT_16_TOKENS)]
    text_16_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z6_TEXT_32_TOKENS)]
    text_32_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z6_DSL_MAX_TOKENS)]
    dsl_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z6_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
}

#[derive(Args, Clone, Debug)]
struct LatentMultihopLockboxArgs {
    /// Opt in to Wave Z7 (Blind Single-Use `environment-lab` Multi-Hop Latent Telepathy Lockbox).
    /// Without this flag exits `0` with `disabled_default_off`, `0.0` alpha spent, zero writes.
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value = "wave-z7-blind-latent-lockbox-v1")]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_Z7_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z7_DEV_TRAIN)]
    dev_train: usize,
    #[arg(long, default_value_t = DEFAULT_Z7_DEV_VAL)]
    dev_val: usize,
    #[arg(long, default_value_t = DEFAULT_Z7_STAGE_B_STEPS)]
    stage_b_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z7_TEXT_MAX_TOKENS)]
    text_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z7_DSL_MAX_TOKENS)]
    dsl_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z7_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long)]
    timestamp: Option<String>,
}

#[derive(Args, Clone, Debug)]
struct LatentSleepLockboxArgs {
    /// Opt in to Wave Z10 (Compounding Z8 Latent Telepathy + E3 Egglog `M = 3` Sleep Consolidation
    /// on Blind Single-Use External Lockbox `envlab-latent-multihop-lockbox-v2`).
    /// Without this flag exits `0` with `disabled_default_off`, `0.0` alpha spent, zero writes.
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value = "wave-z10-sleep-latent-lockbox-v2")]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_Z10_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z10_DEV_TRAIN)]
    dev_train: usize,
    #[arg(long, default_value_t = DEFAULT_Z10_DEV_VAL)]
    dev_val: usize,
    #[arg(long, default_value_t = DEFAULT_Z10_SLEEP_DEV_TASKS)]
    sleep_dev_tasks: usize,
    #[arg(long, default_value_t = DEFAULT_Z10_STAGE_B_STEPS)]
    stage_b_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z10_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
    #[arg(long, default_value_t = DEFAULT_Z10_TEXT_MAX_TOKENS)]
    text_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z10_DSL_MAX_TOKENS)]
    dsl_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z10_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long)]
    timestamp: Option<String>,
}

#[derive(Args, Clone, Debug)]
struct LatentSleepLockboxV3Args {
    /// Opt in to Wave Z11 (Structurally Hard-Pinned `alpha_res = 0.0` Latent Telepathy + E3
    /// Egglog `M = 3` Sleep Consolidation on Blind Single-Use External Lockbox
    /// `envlab-latent-multihop-lockbox-v3`).
    /// Without this flag exits `0` with `disabled_default_off`, `0.0` alpha spent, zero writes.
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    envlab_bin: Option<PathBuf>,
    #[arg(long)]
    population_dir: Option<PathBuf>,
    #[arg(long)]
    sealed_dir: Option<PathBuf>,
    #[arg(long)]
    lockbox_ledger: Option<PathBuf>,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value = "wave-z11-hardpin-latent-lockbox-v3")]
    attempt_id: String,
    #[arg(long, default_value_t = DEFAULT_Z11_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z11_DEV_TRAIN)]
    dev_train: usize,
    #[arg(long, default_value_t = DEFAULT_Z11_DEV_VAL)]
    dev_val: usize,
    #[arg(long, default_value_t = DEFAULT_Z11_SLEEP_DEV_TASKS)]
    sleep_dev_tasks: usize,
    #[arg(long, default_value_t = DEFAULT_Z11_STAGE_B_STEPS)]
    stage_b_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z11_EXPERT_HIDDEN_DIM)]
    expert_hidden_dim: usize,
    #[arg(long, default_value_t = DEFAULT_Z11_TEXT_MAX_TOKENS)]
    text_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z11_DSL_MAX_TOKENS)]
    dsl_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z11_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
    #[arg(long)]
    timestamp: Option<String>,
}

#[derive(Args, Clone, Debug)]
struct LatentNonlinearArgs {
    /// Opt in to Wave Z8 (Nonlinear Multi-Head Latent Telepathy: Track A OOD + Track B 8-Attr Fusion).
    /// Without this flag exits `0` with `disabled_default_off`, `0.0` alpha spent, zero writes.
    #[arg(long)]
    enable_experiment: bool,
    #[arg(long)]
    root: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    rwkv7_dir: Option<PathBuf>,
    #[arg(long)]
    max_rwkv7_layers: Option<usize>,
    #[arg(long)]
    require_cuda: bool,
    #[arg(long, default_value_t = DEFAULT_Z8_SEED)]
    seed: u64,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_A_DEV_TRAIN)]
    track_a_dev_train: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_A_DEV_VAL)]
    track_a_dev_val: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_A_EVAL)]
    track_a_eval: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_A_MLP_STEPS)]
    track_a_mlp_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_A_STAGE_B_STEPS)]
    track_a_stage_b_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_A_DSL_MAX_TOKENS)]
    track_a_dsl_max_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_B_DEV_TRAIN)]
    track_b_dev_train: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_B_DEV_VAL)]
    track_b_dev_val: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_B_EVAL)]
    track_b_eval: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_B_FILLER_TOKENS)]
    track_b_filler_tokens: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_B_MLP_STEPS)]
    track_b_mlp_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_TRACK_B_STAGE_B_STEPS)]
    track_b_stage_b_steps: usize,
    #[arg(long, default_value_t = DEFAULT_Z8_GPU_WALL_CAP_SECS)]
    gpu_wall_cap_secs: f64,
}

#[derive(Subcommand)]
enum CustodyCmd {
    /// Verify `RESOURCE-*.json` fleet custody receipts against total budget.
    VerifyFleet {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        phases: String,
        #[arg(long, default_value_t = 1800.0)]
        max_seconds: f64,
        #[arg(long)]
        allow_exceeded: bool,
    },
    /// Derive and verify an immutable `CandidateBundle` without touching production bundles.
    CandidateBundle {
        #[arg(long)]
        source_bundle: PathBuf,
        #[arg(long)]
        dest_bundle: PathBuf,
        #[arg(long)]
        residual_weights: PathBuf,
        #[arg(long)]
        residual_meta: PathBuf,
        #[arg(long)]
        training_meta_json: Option<PathBuf>,
        #[arg(long)]
        repo_root: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum FleetCmd {
    /// Deterministically partition `total_items` cohorts across the 3 DGX Sparks.
    PlanShards {
        #[arg(long)]
        total_items: usize,
        #[arg(long)]
        shard: Vec<String>,
    },
    /// Deterministically partition candidate slots across the 3 DGX Sparks.
    PlanCandidateShards {
        #[arg(long)]
        slots: String,
    },
    /// Build an SSH + `systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0` command.
    BuildSsh {
        #[arg(long)]
        host: String,
        #[arg(long)]
        unit: String,
        #[arg(long)]
        working_dir: PathBuf,
        #[arg(long, default_value_t = 1800)]
        runtime_max_sec: u64,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Merge completed aggregate-only VAL shards into `outcome.json` (ZERO VAL trajectory reads).
    MergeVal {
        #[arg(long)]
        root: PathBuf,
        #[arg(long, default_value_t = 0.005)]
        alpha: f64,
        #[arg(long)]
        verify_budget_seconds: Option<f64>,
        #[arg(long)]
        read_only: bool,
    },
}

#[derive(Subcommand)]
enum PairedRulesCmd {
    /// Zero-GPU `rules_vs_rules` sanity control (`0` discordant pairs).
    Control {
        #[arg(long)]
        pool_dir: PathBuf,
        #[arg(long)]
        rust_parity_defer: bool,
    },
    /// Exact paired VAL power planner.
    Plan {
        #[arg(long)]
        p_disc: f64,
        #[arg(long, default_value_t = 0.08)]
        delta_min: f64,
        #[arg(long, default_value_t = 0.80)]
        power: f64,
        #[arg(long, default_value_t = 0.005)]
        alpha: f64,
        #[arg(long, default_value_t = 24)]
        episodes_per_cohort: usize,
        #[arg(long, default_value_t = 8)]
        baseline_cohorts: usize,
    },
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum LockboxCmd {
    /// Verify a stripped `environment-lab.rsi-public-tasks.v1` JSON file has ZERO answer keys.
    VerifyTasks { path: PathBuf },
    /// Evaluate CPU baseline (`rules` or `always_prefer_request`) on stripped public tasks.
    EvalCpu {
        #[arg(long)]
        tasks: PathBuf,
        #[arg(long, default_value = "rules")]
        policy: String,
        #[arg(long, default_value = "attempt-0")]
        attempt_id: String,
        #[arg(long)]
        rust_parity_defer: bool,
    },
    /// Evaluate a real bundle + optional `ResidualHead` on stripped (`expected: {}`) public tasks on GPU,
    /// writing `environment-lab` JSONL records or a full `environment-lab.rsi-submission.v1` JSON!
    EvalGpu {
        #[arg(long)]
        tasks: PathBuf,
        #[arg(long)]
        residual_dir: Option<PathBuf>,
        /// Optional second candidate residual dir to assemble a paired `environment-lab.rsi-submission.v1` JSON.
        #[arg(long)]
        candidate_residual_dir: Option<PathBuf>,
        #[arg(long)]
        lockbox_id: Option<String>,
        #[arg(long)]
        root_sha256: Option<String>,
        #[arg(long)]
        candidate_sha256: Option<String>,
        #[arg(long, default_value = "attempt-0")]
        attempt_id: String,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[arg(long)]
        embedding_json: Option<PathBuf>,
        #[arg(long)]
        rust_parity_defer: bool,
        #[arg(long)]
        out: PathBuf,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Merge two independently evaluated arms (`eval-gpu --out *.jsonl`, e.g. run on two Sparks in
    /// parallel) into ONE schema-exact `environment-lab.rsi-submission.v1` JSON (identical to the
    /// in-process paired `eval-gpu --candidate-residual-dir` assembly).
    MergeSubmission {
        #[arg(long)]
        tasks: PathBuf,
        #[arg(long)]
        root_records: PathBuf,
        #[arg(long)]
        candidate_records: PathBuf,
        #[arg(long)]
        lockbox_id: String,
        #[arg(long)]
        attempt_id: String,
        #[arg(long)]
        root_sha256: String,
        #[arg(long)]
        candidate_sha256: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Export stripped public tasks via `environment-lab export-rsi-tasks`.
    Export {
        #[arg(long)]
        population_dir: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        envlab_bin: Option<PathBuf>,
    },
    /// Grade a submission via `environment-lab grade-rsi-submission` (single-use ledger enforced).
    Grade {
        #[arg(long)]
        submission: PathBuf,
        #[arg(long)]
        lockbox_ledger: PathBuf,
        #[arg(long)]
        population_dir: PathBuf,
        #[arg(long)]
        sealed_dir: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        timestamp_utc: Option<String>,
        #[arg(long)]
        envlab_bin: Option<PathBuf>,
    },
    /// Verify an aggregate-only grading output directory against forged receipts.
    VerifyReceipt {
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long)]
        submission_sha256: Option<String>,
        #[arg(long)]
        lockbox_id: Option<String>,
    },
    /// Deterministically seal a fresh disjoint `nontrivial_local_vs_remote` blind lockbox.
    SealNontrivial {
        #[arg(long)]
        population_id: String,
        #[arg(long)]
        scenario_prefix: String,
        #[arg(long)]
        version_tag: String,
        #[arg(long)]
        cohort_seeds: String,
        #[arg(long, default_value_t = 24)]
        episodes_per_cohort: usize,
        #[arg(long)]
        exclusions_json: PathBuf,
        #[arg(long)]
        prior_manifest: Vec<PathBuf>,
        #[arg(long)]
        extra_train_seed: Vec<u64>,
        #[arg(long, default_value_t = 128)]
        extra_train_episodes: usize,
        #[arg(long)]
        population_dir: PathBuf,
        #[arg(long)]
        sealed_dir: PathBuf,
    },
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum SelfRepairCmd {
    /// Apply a deterministic seeded severe damage operator to a clean copy of a `ResidualHead`
    /// (preserving `solo_drift == 0.0` via route gate, never mutating source weights).
    Corrupt {
        #[arg(long)]
        source_residual_dir: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = DEFAULT_DAMAGE_SEED)]
        damage_seed: u64,
        #[arg(long, default_value_t = DEFAULT_DAMAGE_NOISE_SCALE)]
        noise_scale: f64,
        #[arg(long, default_value_t = DEFAULT_DAMAGE_SIGN_FLIP_SCALE, allow_hyphen_values = true)]
        sign_flip_scale: f64,
    },
    /// Repair a severely damaged residual starting ONLY from `damaged_residual/` + pure-binary
    /// self-rollouts on fresh disjoint Task A + Task B TRAIN pools (ZERO clean weight access!).
    Repair {
        #[arg(long)]
        damaged_residual_dir: PathBuf,
        #[arg(long)]
        root: PathBuf,
        #[arg(long, default_value_t = DEFAULT_TASK_A_REPAIR_SEED)]
        task_a_seed: u64,
        #[arg(long, default_value_t = DEFAULT_TASK_A_REPAIR_EPISODES)]
        task_a_episodes: usize,
        #[arg(long)]
        task_b_seeds: Option<String>,
        #[arg(long, default_value_t = EPISTEMIC_TRAIN_EPISODES_PER_COHORT)]
        task_b_episodes_per_cohort: usize,
        #[arg(long)]
        exclusions_json: Option<PathBuf>,
        #[arg(long)]
        extra_exclusion_manifest: Vec<PathBuf>,
        #[arg(long, default_value_t = 3)]
        max_branch_decs_per_ep: usize,
        #[arg(long, default_value_t = true)]
        rust_parity_defer: bool,
        #[arg(long)]
        skip_severe_damage_check: bool,
        #[arg(long)]
        no_stage2_refine: bool,
        #[arg(long, default_value_t = 1100.0)]
        stage2_budget_cutoff_secs: f64,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[arg(long)]
        mneme_bin: Option<PathBuf>,
        #[arg(long)]
        mneme_workspace: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Record an honest `UnobservedClosed` (`alpha_spent = 0.0`, `val_materialized = false`)
    /// closeout event when a TRAIN run exceeds `dev_worker_seconds_cap`.
    CloseoutExceeded {
        #[arg(long)]
        events: PathBuf,
        #[arg(long)]
        round_id: String,
        #[arg(long, default_value_t = 1)]
        round_number: usize,
        #[arg(long)]
        parent_sha256: String,
        #[arg(long)]
        elapsed_seconds: f64,
        #[arg(long, default_value_t = 1800.0)]
        budget_seconds: f64,
        #[arg(long)]
        notes: String,
    },
}

#[derive(Subcommand)]
enum SimCmd {
    /// Render a structured AsciiDoc SIM note (`problem -> rationale -> predicted vs observed -> commits/digests`)
    /// or validate an existing note, and optionally import it via `mneme document import --scope project:rsi-lab`.
    RenderNote {
        /// Optional JSON file deserializing into `SimNoteSpec`. Omit with `--existing` to validate & import an existing `.adoc` note.
        #[arg(long)]
        spec_json: Option<PathBuf>,
        /// Validate & import an existing AsciiDoc note at `--out` instead of rendering from `--spec-json`.
        #[arg(long)]
        existing: bool,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        import_vault: Vec<PathBuf>,
        #[arg(long)]
        logical_path: Option<String>,
        #[arg(long, default_value = DEFAULT_SIM_SCOPE)]
        scope: String,
        #[arg(long, default_value = DEFAULT_SIM_ACTOR)]
        actor: String,
        #[arg(long)]
        idempotency_key: Option<String>,
        #[arg(long)]
        mneme_bin: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Query a Mneme vault (`mneme memory workspace-query` or fallback text index over `docs/vault/*.adoc`)
    /// for prior failure modes and lessons before starting a wave.
    Query {
        #[arg(long)]
        query: String,
        #[arg(long, default_value = "docs/vault")]
        vault_dir: PathBuf,
        #[arg(long)]
        mneme_workspace: Option<PathBuf>,
        #[arg(long)]
        mneme_bin: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_SIM_SCOPE)]
        scope: String,
        #[arg(long, default_value = "2026-11-25T00:00:00Z")]
        at: String,
        #[arg(long, default_value_t = 8)]
        max_items: usize,
        #[arg(long, default_value_t = 8192)]
        max_bytes: usize,
    },
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum EpistemicV2Cmd {
    /// Initialize Wave L `epistemic-v2-sssm` campaign ledger + hash-chained event log.
    InitCampaign {
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        events: PathBuf,
        #[arg(long, default_value = "epistemic-v2-sssm-20261125")]
        campaign_id: String,
        #[arg(
            long,
            default_value = "2e3ca8ce1b02e16b0a3b6270ba34ae38347d47d8af8c6f7ee2acee6d0f7fbdca"
        )]
        root_checkpoint_sha256: String,
        #[arg(long, default_value_t = 0.05)]
        alpha_budget: f64,
        #[arg(long, default_value_t = 10)]
        max_rounds: usize,
    },
    /// Record an observed Wave L round verdict (`ADVANCE` or `NO_ADVANCE`) in the campaign ledger.
    RecordResult {
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        events: PathBuf,
        #[arg(long)]
        round_id: String,
        #[arg(long)]
        parent_sha256: String,
        #[arg(long)]
        child_sha256: String,
        #[arg(long)]
        primary_p_value: f64,
        #[arg(long)]
        promoted: bool,
        #[arg(long)]
        train_net: Option<f64>,
        #[arg(long)]
        lockbox_net: Option<f64>,
        #[arg(long, default_value = "")]
        notes: String,
    },
    /// Close an unobserved TRAIN-only round cleanly as `UnobservedClosed` (`0.0` alpha spent).
    CloseoutUnobserved {
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        events: PathBuf,
        #[arg(long)]
        round_id: String,
        #[arg(long, default_value_t = 1)]
        round_number: usize,
        #[arg(
            long,
            default_value = "2e3ca8ce1b02e16b0a3b6270ba34ae38347d47d8af8c6f7ee2acee6d0f7fbdca"
        )]
        parent_sha256: String,
        #[arg(long, default_value = "train_gate_not_met")]
        status: String,
        #[arg(long)]
        model_worker_seconds_total: f64,
        #[arg(long, default_value_t = 1800.0)]
        budget_seconds_total: f64,
        #[arg(long)]
        notes: String,
    },
    /// Pure-binary short-horizon (`3–4` step) GPU TRAIN with live `mneme` SQLite SSSM, zero obs_sig,
    /// bounded `||W||_F`, and calibrated energy/margin `EscalateSlowModel` thresholds.
    Train {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        slots_json: Option<PathBuf>,
        #[arg(long, default_value_t = DEFAULT_MAX_FROBENIUS_NORM)]
        max_frob_norm: f64,
        #[arg(long, default_value_t = 1800.0)]
        max_wall_seconds: f64,
        #[arg(long, default_value_t = 8)]
        train_cohorts: usize,
        #[arg(long, default_value_t = false)]
        horizon_invariant_prompt: bool,
        #[arg(long, default_value_t = false)]
        upper_margin_calibration: bool,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Evaluate base parent vs compiled candidate on disjoint medium-horizon (`5–7` step) DEV paraphrases.
    EvalDev {
        #[arg(long)]
        candidate_dir: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        calibrate_escalation: bool,
        #[arg(long, default_value_t = false)]
        write_calibration: bool,
        #[arg(long, default_value_t = 8)]
        train_cohorts: usize,
        #[arg(long, default_value_t = false)]
        horizon_invariant_prompt: bool,
        #[arg(long, default_value_t = false)]
        upper_margin_calibration: bool,
        #[arg(long, default_value_t = false)]
        include_dev_shift: bool,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Evaluate one arm (`base_parent` or compiled candidate) on blind `3x` lockbox via live SQLite SSSM.
    EvalLockboxArm {
        #[arg(long)]
        envlab_repo: PathBuf,
        #[arg(long)]
        envlab_bin: Option<PathBuf>,
        #[arg(long, default_value = EPISTEMIC_V2_LOCKBOX_V1_ID)]
        lockbox_id: String,
        #[arg(long)]
        candidate_dir: Option<PathBuf>,
        #[arg(long)]
        policy_label: String,
        #[arg(long, default_value = "epistemic-v2-sssm-r1-lockbox-v1")]
        attempt_id: String,
        /// Optional comma-separated cohort indices (e.g. `0,1,2,3`) for parallel multi-Spark sharding.
        #[arg(long)]
        cohorts: Option<String>,
        #[arg(long)]
        traces_out: PathBuf,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Assemble parent + child traces, consume single-use blind `3x` lockbox ONCE, and verify 2nd replay rc=1.
    GradeLockbox {
        #[arg(long)]
        envlab_repo: PathBuf,
        #[arg(long)]
        envlab_bin: Option<PathBuf>,
        #[arg(long, default_value = EPISTEMIC_V2_LOCKBOX_V1_ID)]
        lockbox_id: String,
        #[arg(long, default_value = "epistemic-v2-sssm-r1-lockbox-v1")]
        attempt_id: String,
        #[arg(long, default_value = "base_parent")]
        parent_label: String,
        #[arg(long)]
        parent_sha256: String,
        #[arg(long, default_value = "wave_l_sssm_child")]
        child_label: String,
        #[arg(long)]
        child_sha256: String,
        #[arg(long, required = true)]
        parent_traces: Vec<PathBuf>,
        #[arg(long, required = true)]
        child_traces: Vec<PathBuf>,
        #[arg(long)]
        lockbox_ledger: PathBuf,
        #[arg(long)]
        timestamp: Option<String>,
        #[arg(long)]
        out_dir: PathBuf,
    },
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum EpistemicForagingCmd {
    /// Initialize a separate epistemic-foraging campaign ledger + hash-chained event log.
    InitCampaign {
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        events: PathBuf,
        #[arg(long, default_value = "epistemic-foraging-20261124")]
        campaign_id: String,
        #[arg(long)]
        root_sha256: String,
        #[arg(long, default_value_t = 0.05)]
        alpha: f64,
        #[arg(long, default_value_t = 10)]
        max_rounds: usize,
        /// Optional JSON file with campaign admission metadata (default: Wave I epistemic metadata).
        #[arg(long)]
        metadata_json: Option<PathBuf>,
    },
    /// Record an observed blind lockbox round result into the campaign ledger & event chain.
    RecordResult {
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        events: PathBuf,
        #[arg(long)]
        round_id: String,
        #[arg(long)]
        parent_sha256: String,
        #[arg(long)]
        child_sha256: String,
        #[arg(long)]
        p_value: f64,
        #[arg(long)]
        promoted: bool,
        #[arg(long)]
        train_net: Option<f64>,
        #[arg(long)]
        lockbox_net: Option<f64>,
        #[arg(long)]
        notes: String,
    },
    /// Prepare a zero-overlap epistemic-foraging TRAIN round (`plan.json`, `parent/`, `pool/train_episodes.jsonl`).
    Prepare {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        parent_dir: PathBuf,
        #[arg(long)]
        cohort_seeds: Option<String>,
        #[arg(long, default_value_t = EPISTEMIC_TRAIN_EPISODES_PER_COHORT)]
        episodes_per_cohort: usize,
        /// Continual stacking: promoted Task A parent residual dir (staged under `root/parent_residual`).
        #[arg(long)]
        parent_residual_dir: Option<PathBuf>,
        /// Continual stacking: saved Task A TRAIN-only capture dir (SHA-pinned in `plan.json`).
        #[arg(long)]
        task_a_train_dir: Option<PathBuf>,
        /// TRAIN split id (default: Wave I id, or the continual id when `--parent-residual-dir` is set).
        #[arg(long)]
        train_split_id: Option<String>,
    },
    /// Run Gen-0 -> Gen-1 pure-binary self-rollout + closed-form `rsi-compiler` compilation + TRAIN selection.
    Train {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        slots_json: Option<PathBuf>,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[arg(long)]
        mneme_bin: Option<PathBuf>,
        #[arg(long)]
        mneme_workspace: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        max_expanded_states: usize,
        /// Continual stacking: Task A parent residual dir (must match the plan-staged SHA-256).
        #[arg(long)]
        parent_residual_dir: Option<PathBuf>,
        /// Continual stacking: Task A TRAIN-only anchor dir (`assert_not_val_path` + per-decision
        /// `assert_not_val_decision`, SHA-pinned in `plan.json`).
        #[arg(long)]
        task_a_train_dir: Option<PathBuf>,
        /// Default Task A anchor weight multiplier for slots without `task_a_anchor_weight`.
        #[arg(long, default_value_t = 3.0)]
        task_a_anchor_weight: f64,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Continual stacking: episode-level Task A TRAIN eval (`multi` + `solo`) of one compiled slot
    /// or the Task A parent (shardable across Sparks; writes `task_a_train_eval.json`).
    EvalTaskA {
        #[arg(long)]
        root: PathBuf,
        #[arg(long)]
        task_a_train_dir: PathBuf,
        #[arg(long)]
        slot: Option<usize>,
        #[arg(long)]
        parent: bool,
        #[arg(long)]
        skip_solo: bool,
        #[arg(long)]
        max_episodes: Option<usize>,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
    /// Continual stacking: combine Task B TRAIN + Task A TRAIN (decision + episode) into `SELECTED.json`.
    SelectContinual {
        #[arg(long)]
        root: PathBuf,
        #[arg(long, default_value_t = 2)]
        task_a_multi_tolerance: usize,
    },
    /// Evaluate Gen-0 (`parent`) vs Gen-1 (`child`) on single-use blind `envlab-epistemic-foraging-lockbox-v1`.
    EvalLockbox {
        #[arg(long)]
        population_dir: PathBuf,
        #[arg(long)]
        sealed_dir: PathBuf,
        #[arg(long)]
        lockbox_ledger: PathBuf,
        #[arg(long)]
        child_residual_dir: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value = "epistemic-foraging-r1-lockbox-v1")]
        attempt_id: String,
        #[arg(long)]
        envlab_bin: Option<PathBuf>,
        #[arg(long)]
        cache_sqlite: Option<PathBuf>,
        #[arg(long)]
        mneme_bin: Option<PathBuf>,
        #[arg(long)]
        mneme_workspace: Option<PathBuf>,
        /// Optional parent residual (continual stacking: parent arm = Task A `binary_child_2`).
        #[arg(long)]
        parent_residual_dir: Option<PathBuf>,
        #[command(flatten)]
        gpu: GpuBackendArgs,
    },
}

#[derive(Subcommand)]
enum SealedEvalCmd {
    /// Run live-Rust deterministic A/A (`0/N` flips) & latency probe against `SwarmServerEngine`.
    AaCheck {
        #[arg(long)]
        projection_dir: Option<PathBuf>,
        #[arg(long, default_value = "rwkv7")]
        memory: String,
        #[arg(long, default_value_t = 16)]
        trials: usize,
    },
    /// Run live-Rust `swarm-server` deterministic A/A + production latency + structural solo invariance
    /// (`solo_drift == 0.0`) benchmark on a `CandidateBundle` or served bundle.
    ProdBench {
        #[arg(long)]
        bundle_dir: PathBuf,
        #[arg(long)]
        residual_dir: Option<PathBuf>,
        #[arg(long, default_value = "rwkv7")]
        memory: String,
        #[arg(long, default_value_t = 32)]
        trials: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Unseal and verify a completed sealed evaluation directory (`report.json`, single-use).
    Report {
        #[arg(long)]
        root: PathBuf,
    },
}

#[derive(Subcommand)]
enum ReproCmd {
    /// Probe the current host's pure-Rust runtime profile.
    Probe {
        #[arg(long, default_value = "cpu")]
        backend: String,
        #[arg(long)]
        repo_root: Option<PathBuf>,
    },
    /// Compare two runtime profile JSON files.
    Compare {
        source: PathBuf,
        dest: PathBuf,
        #[arg(long, default_value = "exact")]
        policy: String,
    },
    /// Audit a run directory against a frozen reproducibility manifest.
    Audit { manifest: PathBuf, run_dir: PathBuf },
}

#[derive(Subcommand)]
enum TraceOrderingCmd {
    /// Check JSONL traces under one or more roots for ordering & replay violations.
    Check {
        roots: Vec<PathBuf>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        json: bool,
    },
    /// Export & validate a `swarm-core` decision/tool timing trace for `trace-lab`.
    ExportTiming {
        trace_file: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::ContinualStack3 { sub } => match sub {
            ContinualStack3Cmd::Train {
                root,
                parent_residual_dir,
                task_a_train_dir,
                slots_json,
                train_cohorts_v2,
                max_frob_norm,
                max_wall_seconds,
                cache_sqlite,
                gpu,
            } => {
                let slots: Vec<Stack3SlotSpec> = match slots_json {
                    Some(ref p) => serde_json::from_str(&fs::read_to_string(p)?)?,
                    None => default_stack3_slots(),
                };
                let summary = if gpu.wants_cuda() {
                    #[cfg(feature = "cuda")]
                    {
                        let fallback_dir = gpu
                            .bundle_dir
                            .as_deref()
                            .unwrap_or_else(|| Path::new("runs/coord/r2/best/bundle"));
                        let mut backend = build_cuda_backend(
                            &gpu,
                            fallback_dir,
                            cache_sqlite.as_deref(),
                            None,
                            None,
                            true,
                            true,
                        )?;
                        train_continual_stack3_round(
                            &root,
                            &mut backend,
                            &parent_residual_dir,
                            &task_a_train_dir,
                            &slots,
                            train_cohorts_v2,
                            max_frob_norm,
                            max_wall_seconds,
                        )?
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (cache_sqlite, train_cohorts_v2, max_wall_seconds);
                        bail!(
                            "--cuda requested but `rsi-run` was compiled without `--features cuda`"
                        )
                    }
                } else {
                    let fallback = gpu
                        .bundle_dir
                        .as_deref()
                        .unwrap_or_else(|| std::path::Path::new("runs/coord/r2/best/bundle"));
                    let proj_dir = if fallback.join("policy").is_dir() {
                        fallback.join("policy")
                    } else {
                        fallback.to_path_buf()
                    };
                    let mut backend = CachedFixtureBackend::new(
                        Some(&proj_dir),
                        cache_sqlite.as_deref(),
                        None,
                        None,
                        512,
                        4096,
                    )?;
                    train_continual_stack3_round(
                        &root,
                        &mut backend,
                        &parent_residual_dir,
                        &task_a_train_dir,
                        &slots,
                        train_cohorts_v2,
                        max_frob_norm,
                        max_wall_seconds,
                    )?
                };
                println!("{}", serde_json::to_string_pretty(&summary)?);
            }
            ContinualStack3Cmd::Select {
                root,
                task_a_multi_tolerance,
                task_b_tolerance,
                max_frob_norm,
            } => {
                let sel = select_continual_stack3_round(
                    &root,
                    task_a_multi_tolerance,
                    task_b_tolerance,
                    max_frob_norm,
                )?;
                println!("{}", serde_json::to_string_pretty(&sel)?);
            }
        },
        Cmd::Preflight {
            protocol,
            repo_root,
            round_number,
        } => {
            let val: Value = serde_json::from_str(&fs::read_to_string(&protocol)?)?;
            let summary = run_campaign_preflight(&val, repo_root.as_deref(), round_number)?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Cmd::Prepare {
            root,
            parent_dir,
            parent_residual_dir,
            train_seed,
            train_episodes,
            rust_parity_defer,
            protocol,
            repo_root,
        } => {
            let protocol_override = if let Some(p) = protocol {
                Some(serde_json::from_str(&fs::read_to_string(p)?)?)
            } else {
                None
            };
            let cfg = RoundPrepareConfig {
                root,
                parent_dir,
                parent_residual_dir,
                train_seed,
                train_episodes,
                sample: None,
                excluded_normalized_parents: Vec::new(),
                rust_parity_defer,
                dev_worker_seconds_budget: 1800.0,
                val_worker_seconds_budget: 3600.0,
                protocol_override,
            };
            let out = prepare_round(&cfg, repo_root.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Cmd::Embed {
            root,
            cache_sqlite,
            gpu,
        } => {
            if gpu.wants_cuda() {
                #[cfg(feature = "cuda")]
                {
                    let mut backend = build_cuda_backend(
                        &gpu,
                        &root.join("parent"),
                        cache_sqlite.as_deref(),
                        None,
                        None,
                        false,
                        true,
                    )?;
                    let out = embed_round(&root, &mut backend)?;
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = cache_sqlite;
                    bail!("--cuda requested, but rsi-run was compiled without `--features cuda`");
                }
            } else {
                let mut backend = CachedFixtureBackend::new(
                    Some(&root.join("parent")),
                    cache_sqlite.as_deref(),
                    None,
                    None,
                    512,
                    4096,
                )?;
                let out = embed_round(&root, &mut backend)?;
                println!("{}", serde_json::to_string_pretty(&out)?);
            }
        }
        Cmd::Capture {
            root,
            cache_sqlite,
            gpu,
        } => {
            let emb_path = root.join("embedding.json");
            if gpu.wants_cuda() {
                #[cfg(feature = "cuda")]
                {
                    let backend = build_cuda_backend(
                        &gpu,
                        &root.join("parent"),
                        cache_sqlite.as_deref(),
                        emb_path.is_file().then_some(emb_path.as_path()),
                        None,
                        true,
                        gpu.qwen3_dir.is_some() && !emb_path.is_file(),
                    )?;
                    let out = capture_round(&root, backend, None)?;
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (cache_sqlite, emb_path);
                    bail!("--cuda requested, but rsi-run was compiled without `--features cuda`");
                }
            } else {
                let backend = CachedFixtureBackend::new(
                    Some(&root.join("parent")),
                    cache_sqlite.as_deref(),
                    None,
                    emb_path.is_file().then_some(emb_path.as_path()),
                    512,
                    4096,
                )?;
                let out = capture_round(&root, backend, None)?;
                println!("{}", serde_json::to_string_pretty(&out)?);
            }
        }
        Cmd::Compile { root, slots_json } => {
            let slots: Vec<CandidateSlotSpec> = if let Some(p) = slots_json {
                serde_json::from_str(&fs::read_to_string(p)?)?
            } else {
                vec![
                    CandidateSlotSpec {
                        slot: 0,
                        name: "slot-0-lam1e-4".into(),
                        ridge_lambda: 1e-4,
                        rank: Some(8),
                        additive_delta_rank: None,
                        max_frobenius_norm: Some(1.0),
                        max_delta_frobenius_norm: None,
                        routes: None,
                        anchor_target: Some("zero".into()),
                        orth_dw_k: Some(1),
                        reweight_passes: Some(3),
                    },
                    CandidateSlotSpec {
                        slot: 1,
                        name: "slot-1-lam1e-3".into(),
                        ridge_lambda: 1e-3,
                        rank: Some(8),
                        additive_delta_rank: None,
                        max_frobenius_norm: Some(1.0),
                        max_delta_frobenius_norm: None,
                        routes: None,
                        anchor_target: Some("zero".into()),
                        orth_dw_k: Some(1),
                        reweight_passes: Some(3),
                    },
                ]
            };
            let out = compile_round(&root, &slots, None)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Cmd::EvalCandidate {
            root,
            slot,
            cache_sqlite,
            gpu,
        } => {
            let emb_path = root.join("embedding.json");
            if gpu.wants_cuda() {
                #[cfg(feature = "cuda")]
                {
                    let backend = build_cuda_backend(
                        &gpu,
                        &root.join(format!("candidate-{slot}")),
                        cache_sqlite.as_deref(),
                        emb_path.is_file().then_some(emb_path.as_path()),
                        None,
                        true,
                        gpu.qwen3_dir.is_some() && !emb_path.is_file(),
                    )?;
                    let out = eval_candidate_slot(&root, slot, backend, None)?;
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (cache_sqlite, emb_path, slot);
                    bail!("--cuda requested, but rsi-run was compiled without `--features cuda`");
                }
            } else {
                let backend = CachedFixtureBackend::new(
                    Some(&root.join(format!("candidate-{slot}"))),
                    cache_sqlite.as_deref(),
                    None,
                    emb_path.is_file().then_some(emb_path.as_path()),
                    512,
                    4096,
                )?;
                let out = eval_candidate_slot(&root, slot, backend, None)?;
                println!("{}", serde_json::to_string_pretty(&out)?);
            }
        }
        Cmd::Select {
            root,
            override_slot,
        } => {
            let out = select_round(&root, override_slot)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Cmd::CloseoutExceeded { root, max_seconds } => {
            let out = closeout_exceeded_round(&root, max_seconds)?;
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Cmd::Val {
            val_root,
            parent_dir,
            child_dir,
            cohort_seeds,
            episodes_per_cohort,
            alpha,
            rust_parity_defer,
            cache_sqlite,
            embedding_json,
            gpu,
        } => {
            let seeds: Vec<u64> = parse_int_csv(&cohort_seeds)?
                .into_iter()
                .map(|x| x as u64)
                .collect();
            let cfg = ValRunConfig {
                val_root,
                parent_dir,
                child_dir,
                cohort_seeds: seeds,
                episodes_per_cohort,
                sample: None,
                excluded_normalized_parents: Vec::new(),
                alpha_threshold: alpha,
                rust_parity_defer,
                val_worker_seconds_budget: 3600.0,
            };
            if gpu.wants_cuda() {
                #[cfg(feature = "cuda")]
                {
                    use rsi_runner::backend::ScoringBackend;
                    use rsi_runner::round::run_val_evaluation_with_preembed;

                    // Two-phase GPU VAL when both Qwen3 and RWKV-7 are configured without an
                    // embedding.json manifest: pre-embed all unseen cohort pool texts in one
                    // batched Qwen3 pass into SQLite (then drop Qwen3's 15 GB) before loading
                    // RWKV-7 ONCE across all cohorts & arms!
                    let use_two_phase = gpu.qwen3_dir.is_some()
                        && gpu.rwkv7_dir.is_some()
                        && embedding_json.is_none();
                    let eff_cache: Option<PathBuf> = if let Some(ref c) = cache_sqlite {
                        Some(c.clone())
                    } else if use_two_phase {
                        Some(cfg.val_root.join("cache").join("actions.sqlite"))
                    } else {
                        None
                    };
                    let parent_dir_for_embed = cfg.parent_dir.clone();
                    let pre_embed = if use_two_phase {
                        Some(|texts: &[String]| -> Result<()> {
                            let mut enc_backend = build_cuda_backend(
                                &gpu,
                                &parent_dir_for_embed,
                                eff_cache.as_deref(),
                                embedding_json.as_deref(),
                                None,
                                false,
                                true,
                            )?;
                            let _ = enc_backend.encode_texts(texts)?;
                            Ok(())
                        })
                    } else {
                        None
                    };
                    let out = run_val_evaluation_with_preembed(&cfg, pre_embed, |dir| {
                        build_cuda_backend(
                            &gpu,
                            dir,
                            eff_cache.as_deref(),
                            embedding_json.as_deref(),
                            None,
                            true,
                            gpu.qwen3_dir.is_some() && embedding_json.is_none() && !use_two_phase,
                        )
                    })?;
                    println!("{}", serde_json::to_string_pretty(&out)?);
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (cache_sqlite, embedding_json);
                    bail!("--cuda requested, but rsi-run was compiled without `--features cuda`");
                }
            } else {
                let out = run_val_evaluation(&cfg, |dir| {
                    CachedFixtureBackend::new(
                        Some(dir),
                        cache_sqlite.as_deref(),
                        None,
                        embedding_json.as_deref(),
                        512,
                        4096,
                    )
                })?;
                println!("{}", serde_json::to_string_pretty(&out)?);
            }
        }
        Cmd::Custody { sub } => match sub {
            CustodyCmd::VerifyFleet {
                root,
                phases,
                max_seconds,
                allow_exceeded,
            } => {
                let phase_list: Vec<String> = phases
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                let rep = verify_fleet_custody(&root, &phase_list, max_seconds, allow_exceeded)?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
            }
            CustodyCmd::CandidateBundle {
                source_bundle,
                dest_bundle,
                residual_weights,
                residual_meta,
                training_meta_json,
                repo_root,
            } => {
                let training_meta = if let Some(p) = training_meta_json {
                    serde_json::from_str(&fs::read_to_string(p)?)?
                } else {
                    json!({"source": "rsi-run", "teacher_calls": 0, "optimizer_updates": 0})
                };
                let rep = derive_and_verify_candidate_bundle(
                    &source_bundle,
                    &dest_bundle,
                    &residual_weights,
                    &residual_meta,
                    &training_meta,
                    repo_root.as_deref(),
                )?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
            }
        },
        Cmd::Fleet { sub } => match sub {
            FleetCmd::PlanShards { total_items, shard } => {
                let spec_opt = if shard.is_empty() {
                    None
                } else {
                    Some(shard.as_slice())
                };
                let shards = parse_shard_specs(total_items, spec_opt)?;
                println!("{}", serde_json::to_string_pretty(&shards)?);
            }
            FleetCmd::PlanCandidateShards { slots } => {
                let parsed = parse_int_csv(&slots)?;
                let shards = default_candidate_shards(&parsed)?;
                println!("{}", serde_json::to_string_pretty(&shards)?);
            }
            FleetCmd::BuildSsh {
                host,
                unit,
                working_dir,
                runtime_max_sec,
                args,
            } => {
                let cfg = SparkSshDispatchConfig::for_rsi_run(
                    host,
                    unit,
                    working_dir,
                    args,
                    runtime_max_sec,
                );
                let argv = build_ssh_dispatch_argv(&cfg)?;
                println!("{}", serde_json::to_string_pretty(&argv)?);
            }
            FleetCmd::MergeVal {
                root,
                alpha,
                verify_budget_seconds,
                read_only,
            } => {
                if read_only {
                    let (outcome, _custody) = rsi_runner::fleet::inspect_val_run_dir(
                        &root,
                        alpha,
                        verify_budget_seconds,
                    )?;
                    println!("{}", serde_json::to_string_pretty(&outcome)?);
                } else {
                    let outcome = merge_val_run_dir(&root, alpha, verify_budget_seconds)?;
                    println!("{}", serde_json::to_string_pretty(&outcome)?);
                }
            }
        },
        Cmd::PairedRulesVal { sub } => match sub {
            PairedRulesCmd::Control {
                pool_dir,
                rust_parity_defer,
            } => {
                let entries = load_pool_entries(&pool_dir)?;
                let rep = run_rules_vs_rules_control(&entries, rust_parity_defer)?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
            }
            PairedRulesCmd::Plan {
                p_disc,
                delta_min,
                power,
                alpha,
                episodes_per_cohort,
                baseline_cohorts,
            } => {
                let plan = plan_rules_val_power(
                    p_disc,
                    delta_min,
                    power,
                    alpha,
                    episodes_per_cohort,
                    baseline_cohorts,
                )?;
                println!("{}", serde_json::to_string_pretty(&plan)?);
            }
        },
        Cmd::Lockbox { sub } => match sub {
            LockboxCmd::VerifyTasks { path } => {
                let doc = load_and_verify_public_tasks(&path)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "population_id": doc["population_id"],
                        "episodes": doc["episodes"].as_array().map_or(0, Vec::len),
                        "expected_keys_empty": true,
                    }))?
                );
            }
            LockboxCmd::EvalCpu {
                tasks,
                policy,
                attempt_id,
                rust_parity_defer,
            } => {
                let doc = load_and_verify_public_tasks(&tasks)?;
                let recs = evaluate_cpu_policy_on_public_tasks(
                    &doc,
                    &policy,
                    &attempt_id,
                    rust_parity_defer,
                )?;
                println!("{}", serde_json::to_string_pretty(&recs)?);
            }
            LockboxCmd::EvalGpu {
                tasks,
                residual_dir,
                candidate_residual_dir,
                lockbox_id,
                root_sha256,
                candidate_sha256,
                attempt_id,
                cache_sqlite,
                embedding_json,
                rust_parity_defer,
                out,
                gpu,
            } => {
                // Leakage firewall: strictly verifies expected == {} before any model execution!
                let doc = load_and_verify_public_tasks(&tasks)?;
                let bundle_dir = gpu.bundle_dir.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("lockbox eval-gpu requires --bundle-dir <path>")
                })?;

                #[cfg(feature = "cuda")]
                {
                    use rsi_compiler::{
                        load_compiled_residual, residual_state_sha256, sha256_file,
                    };
                    use rsi_runner::backend::ScoringBackend;

                    // Phase 1: if qwen3_dir + cache_sqlite supplied, pre-embed all lockbox texts
                    // and drop Qwen3 before loading RWKV-7 to minimize peak unified memory.
                    let need_two_phase = gpu.qwen3_dir.is_some()
                        && gpu.rwkv7_dir.is_some()
                        && cache_sqlite.is_some();
                    if need_two_phase {
                        let texts = collect_public_tasks_texts(&doc)?;
                        let mut enc_backend = build_cuda_backend(
                            &gpu,
                            bundle_dir,
                            cache_sqlite.as_deref(),
                            embedding_json.as_deref(),
                            None,
                            false,
                            true,
                        )?;
                        let _ = enc_backend.encode_texts(&texts)?;
                    }

                    let root_res = if let Some(ref rd) = residual_dir {
                        load_compiled_residual(rd, None)?
                    } else {
                        None
                    };
                    let backend = build_cuda_backend(
                        &gpu,
                        bundle_dir,
                        cache_sqlite.as_deref(),
                        embedding_json.as_deref(),
                        None,
                        true,
                        gpu.qwen3_dir.is_some() && !need_two_phase,
                    )?;
                    let root_records = evaluate_model_on_public_tasks(
                        &doc,
                        backend,
                        root_res.clone(),
                        &attempt_id,
                        rust_parity_defer,
                    )?;

                    if let Some(ref cand_rd) = candidate_residual_dir {
                        let cand_res = load_compiled_residual(cand_rd, None)?.ok_or_else(|| {
                            anyhow::anyhow!(
                                "missing context_residual.safetensors in {}",
                                cand_rd.display()
                            )
                        })?;
                        let backend_c = build_cuda_backend(
                            &gpu,
                            bundle_dir,
                            cache_sqlite.as_deref(),
                            embedding_json.as_deref(),
                            None,
                            true,
                            gpu.qwen3_dir.is_some() && !need_two_phase,
                        )?;
                        let cand_records = evaluate_model_on_public_tasks(
                            &doc,
                            backend_c,
                            Some(cand_res.clone()),
                            &attempt_id,
                            rust_parity_defer,
                        )?;
                        let lb_id = lockbox_id.as_deref().ok_or_else(|| {
                            anyhow::anyhow!(
                                "--lockbox-id is required when --candidate-residual-dir is set"
                            )
                        })?;
                        let r_sha = match root_sha256 {
                            Some(s) => s,
                            None => {
                                if let Some(ref r) = root_res {
                                    residual_state_sha256(r)?
                                } else {
                                    let p = if bundle_dir
                                        .join("policy/projection.safetensors")
                                        .is_file()
                                    {
                                        bundle_dir.join("policy/projection.safetensors")
                                    } else {
                                        bundle_dir.join("projection.safetensors")
                                    };
                                    sha256_file(&p)?
                                }
                            }
                        };
                        let c_sha = match candidate_sha256 {
                            Some(s) => s,
                            None => residual_state_sha256(&cand_res)?,
                        };
                        let submission = build_rsi_submission(
                            &doc,
                            lb_id,
                            &attempt_id,
                            &r_sha,
                            &c_sha,
                            &root_records,
                            &cand_records,
                        )?;
                        if let Some(parent) = out.parent() {
                            fs::create_dir_all(parent)?;
                        }
                        fs::write(&out, serde_json::to_string_pretty(&submission)? + "\n")?;
                        let sub_sha = sha256_file(&out)?;
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&json!({
                                "ok": true,
                                "format": "environment-lab.rsi-submission.v1",
                                "out": out.display().to_string(),
                                "submission_sha256": sub_sha,
                                "lockbox_id": lb_id,
                                "root_records": root_records.len(),
                                "candidate_records": cand_records.len(),
                                "root_sha256": r_sha,
                                "candidate_sha256": c_sha,
                                "expected_keys_empty": true,
                            }))?
                        );
                    } else {
                        let out_sha = if out.extension().and_then(|s| s.to_str()) == Some("jsonl") {
                            write_records_jsonl(&out, &root_records)?
                        } else {
                            if let Some(parent) = out.parent() {
                                fs::create_dir_all(parent)?;
                            }
                            fs::write(&out, serde_json::to_string_pretty(&root_records)? + "\n")?;
                            sha256_file(&out)?
                        };
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&json!({
                                "ok": true,
                                "out": out.display().to_string(),
                                "out_sha256": out_sha,
                                "records": root_records.len(),
                                "expected_keys_empty": true,
                            }))?
                        );
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (
                        doc,
                        bundle_dir,
                        residual_dir,
                        candidate_residual_dir,
                        lockbox_id,
                        root_sha256,
                        candidate_sha256,
                        attempt_id,
                        cache_sqlite,
                        embedding_json,
                        rust_parity_defer,
                        out,
                        &gpu,
                    );
                    bail!("lockbox eval-gpu requires rsi-run compiled with `--features cuda`");
                }
            }
            LockboxCmd::MergeSubmission {
                tasks,
                root_records,
                candidate_records,
                lockbox_id,
                attempt_id,
                root_sha256,
                candidate_sha256,
                out,
            } => {
                use rsi_compiler::sha256_file;
                use rsi_runner::envlab_lockbox::{RsiEpisodeRecord, build_rsi_submission};
                let doc = load_and_verify_public_tasks(&tasks)?;
                let read_arm = |p: &std::path::Path| -> Result<Vec<RsiEpisodeRecord>> {
                    let raw = fs::read_to_string(p)?;
                    let mut recs = Vec::new();
                    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
                        let r: RsiEpisodeRecord = serde_json::from_str(line)?;
                        if r.attempt_id != attempt_id {
                            bail!(
                                "record attempt_id {:?} != --attempt-id {:?} in {}",
                                r.attempt_id,
                                attempt_id,
                                p.display()
                            );
                        }
                        recs.push(r);
                    }
                    Ok(recs)
                };
                let r_recs = read_arm(&root_records)?;
                let c_recs = read_arm(&candidate_records)?;
                let submission = build_rsi_submission(
                    &doc,
                    &lockbox_id,
                    &attempt_id,
                    &root_sha256,
                    &candidate_sha256,
                    &r_recs,
                    &c_recs,
                )?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out, serde_json::to_string_pretty(&submission)? + "\n")?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "format": "environment-lab.rsi-submission.v1",
                        "out": out.display().to_string(),
                        "submission_sha256": sha256_file(&out)?,
                        "lockbox_id": lockbox_id,
                        "root_records": r_recs.len(),
                        "candidate_records": c_recs.len(),
                        "root_records_sha256": sha256_file(&root_records)?,
                        "candidate_records_sha256": sha256_file(&candidate_records)?,
                        "root_sha256": root_sha256,
                        "candidate_sha256": candidate_sha256,
                        "expected_keys_empty": true,
                    }))?
                );
            }
            LockboxCmd::Export {
                population_dir,
                out_dir,
                envlab_bin,
            } => {
                let cwd = std::env::current_dir()?;
                let bin = discover_envlab_bin(envlab_bin.as_deref(), &cwd)
                    .ok_or_else(|| anyhow::anyhow!("environment-lab binary not found"))?;
                let res = invoke_export_rsi_tasks(&bin, &population_dir, &out_dir)?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            LockboxCmd::Grade {
                submission,
                lockbox_ledger,
                population_dir,
                sealed_dir,
                out_dir,
                timestamp_utc,
                envlab_bin,
            } => {
                let cwd = std::env::current_dir()?;
                let bin = discover_envlab_bin(envlab_bin.as_deref(), &cwd)
                    .ok_or_else(|| anyhow::anyhow!("environment-lab binary not found"))?;
                let res = invoke_grade_rsi_submission(
                    &bin,
                    &submission,
                    &lockbox_ledger,
                    &population_dir,
                    &sealed_dir,
                    &out_dir,
                    timestamp_utc.as_deref(),
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            LockboxCmd::VerifyReceipt {
                out_dir,
                submission_sha256,
                lockbox_id,
            } => {
                let res = verify_envlab_grade_receipt(
                    &out_dir,
                    submission_sha256.as_deref(),
                    lockbox_id.as_deref(),
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            LockboxCmd::SealNontrivial {
                population_id,
                scenario_prefix,
                version_tag,
                cohort_seeds,
                episodes_per_cohort,
                exclusions_json,
                prior_manifest,
                extra_train_seed,
                extra_train_episodes,
                population_dir,
                sealed_dir,
            } => {
                let seeds: Vec<u64> = parse_int_csv(&cohort_seeds)?
                    .into_iter()
                    .map(|x| x as u64)
                    .collect();
                let extra_disjoint_train_seeds: Vec<(u64, usize)> = extra_train_seed
                    .into_iter()
                    .map(|s| (s, extra_train_episodes))
                    .collect();
                let res = seal_nontrivial_lockbox(&NontrivialLockboxSealConfig {
                    population_id,
                    scenario_prefix,
                    version_tag,
                    cohort_seeds: seeds,
                    episodes_per_cohort,
                    exclusions_json,
                    prior_manifests: prior_manifest,
                    extra_disjoint_train_seeds,
                    population_dir,
                    sealed_dir,
                })?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
        },
        Cmd::SealedEval { sub } => match sub {
            SealedEvalCmd::AaCheck {
                projection_dir,
                memory,
                trials,
            } => {
                let kind = match memory.as_str() {
                    "rwkv7" => MemoryKind::Rwkv7,
                    "gdn" => MemoryKind::Gdn,
                    other => bail!("unsupported memory kind {other:?} (expected 'rwkv7' or 'gdn')"),
                };
                let rep = run_swarm_server_aa_check(projection_dir.as_deref(), kind, trials)?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
                if !rep.deterministic_ok {
                    std::process::exit(1);
                }
            }
            SealedEvalCmd::ProdBench {
                bundle_dir,
                residual_dir,
                memory,
                trials,
                out,
            } => {
                let kind = match memory.as_str() {
                    "rwkv7" => MemoryKind::Rwkv7,
                    "gdn" => MemoryKind::Gdn,
                    other => bail!("unsupported memory kind {other:?} (expected 'rwkv7' or 'gdn')"),
                };
                let rep = run_candidate_bundle_prod_bench(
                    &bundle_dir,
                    residual_dir.as_deref(),
                    kind,
                    trials,
                )?;
                let text = serde_json::to_string_pretty(&rep)? + "\n";
                if let Some(out_path) = out {
                    if let Some(parent) = out_path.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&out_path, &text)?;
                }
                print!("{text}");
                if !rep.all_checks_ok {
                    std::process::exit(1);
                }
            }
            SealedEvalCmd::Report { root } => {
                let rep = report_sealed_eval(&root)?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
            }
        },
        Cmd::Repro { sub } => match sub {
            ReproCmd::Probe { backend, repo_root } => {
                let prof = probe_runtime_profile(&backend, repo_root.as_deref())?;
                println!("{}", serde_json::to_string_pretty(&prof)?);
            }
            ReproCmd::Compare {
                source,
                dest,
                policy,
            } => {
                let s: Value = serde_json::from_str(&fs::read_to_string(source)?)?;
                let d: Value = serde_json::from_str(&fs::read_to_string(dest)?)?;
                let cmp = compare_runtime_profiles(&s, &d, &policy);
                println!("{}", serde_json::to_string_pretty(&cmp)?);
                if !cmp["ok"].as_bool().unwrap_or(false) {
                    std::process::exit(1);
                }
            }
            ReproCmd::Audit { manifest, run_dir } => {
                let res = audit_run(&manifest, &run_dir)?;
                println!("{}", serde_json::to_string_pretty(&res)?);
                if !res.passed {
                    std::process::exit(1);
                }
            }
        },
        Cmd::TraceOrdering { sub } => match sub {
            TraceOrderingCmd::Check {
                roots,
                limit,
                json: as_json,
            } => {
                if roots.is_empty() {
                    bail!("trace-ordering check requires at least one root path");
                }
                let rep = check_trace_roots(&roots, limit)?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    println!("files {} | violations {}", rep.files, rep.count);
                    for v in rep.violations.iter().take(20) {
                        println!("  {v}");
                    }
                }
                if rep.count > 0 {
                    std::process::exit(1);
                }
            }
            TraceOrderingCmd::ExportTiming { trace_file, out } => {
                let exp = export_swarm_core_timing(&trace_file)?;
                let text = serde_json::to_string_pretty(&exp)? + "\n";
                if let Some(out_path) = out {
                    if let Some(parent) = out_path.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&out_path, &text)?;
                }
                print!("{text}");
                if !exp.valid {
                    std::process::exit(1);
                }
            }
        },
        Cmd::DiagGen3 {
            parent_dir,
            fit_train_dir,
            eval_train_dir,
            out,
        } => {
            let report = run_gen3_train_diagnostics(&parent_dir, &fit_train_dir, &eval_train_dir)?;
            let text = serde_json::to_string_pretty(&report)? + "\n";
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out_path, &text)?;
            }
            print!("{text}");
        }
        #[cfg(feature = "cuda")]
        Cmd::GpuParity {
            bundle_dir,
            residual_dir,
            fixture_json,
            train_dir,
            max_episodes,
            cache_sqlite,
            rwkv7_dir,
            qwen3_dir,
            max_rwkv7_layers,
            max_qwen3_layers,
            require_cuda,
            out,
        } => {
            use rsi_compiler::{SafeTensorsFile, load_compiled_residual};
            use rsi_runner::backend::{CudaResidentBackend, CudaResidentOptions, ScoringBackend};
            use rsi_runner::scorer::PolicyScorer;
            use rsi_sim::policy::CommMode;
            use rsi_sim::pool::pool_texts;
            use rsi_sim::texts::render_candidate;
            use rsi_sim::world::{MemoryMode, PolicyMode, WorldConfig};
            use std::collections::{BTreeMap, HashMap};
            use std::time::Instant;
            use swarm_cuda::BackendMode;

            let mode = if require_cuda {
                BackendMode::Cuda
            } else {
                BackendMode::Auto
            };

            let report = if let Some(ref tdir) = train_dir {
                // Strictly TRAIN-only governance guard: never read VAL artifacts!
                rsi_runner::gen3_diag::assert_not_val_path(tdir, "gpu-parity --train-dir")?;
                let plan_val: Value =
                    serde_json::from_str(&fs::read_to_string(tdir.join("plan.json"))?)?;
                let rust_parity_defer = plan_val
                    .get("protocol")
                    .and_then(|p| p.get("controller"))
                    .and_then(|c| c.get("rust_parity_defer"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);

                let all_entries = load_pool_entries(&tdir.join("pool"))?;
                let eval_count = max_episodes
                    .unwrap_or(all_entries.len())
                    .min(all_entries.len());
                let entries = &all_entries[..eval_count];

                // Load saved TRAIN parent-train.json and candidate-0-train.json outcomes
                let load_expected_outcomes =
                    |fname: &str| -> Result<(HashMap<String, bool>, HashMap<String, bool>)> {
                        let path = tdir.join(fname);
                        let doc: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
                        let mut m_map = HashMap::new();
                        let mut s_map = HashMap::new();
                        if let Some(arr) = doc["conditions"]["multi"].as_array() {
                            for row in arr {
                                if let Some(uid) = row["uid"].as_str() {
                                    let ok = row["outcome"]["all_correct"]
                                        .as_bool()
                                        .or_else(|| row["all_correct"].as_bool())
                                        .or_else(|| row["success"].as_bool())
                                        .unwrap_or(false);
                                    m_map.insert(uid.to_string(), ok);
                                }
                            }
                        }
                        if let Some(arr) = doc["conditions"]["solo"].as_array() {
                            for row in arr {
                                if let Some(uid) = row["uid"].as_str() {
                                    let ok = row["outcome"]["all_correct"]
                                        .as_bool()
                                        .or_else(|| row["all_correct"].as_bool())
                                        .or_else(|| row["success"].as_bool())
                                        .unwrap_or(false);
                                    s_map.insert(uid.to_string(), ok);
                                }
                            }
                        }
                        Ok((m_map, s_map))
                    };
                let (exp_p_multi, exp_p_solo) = load_expected_outcomes("parent-train.json")?;
                let (exp_c_multi, exp_c_solo) = load_expected_outcomes("candidate-0-train.json")?;

                // Load saved TRAIN input-features.safetensors for direct RWKV-7 feature parity check
                let saved_feats_st =
                    SafeTensorsFile::load(&tdir.join("input-features.safetensors"))?;
                let mut saved_feats: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                for (k, td) in &saved_feats_st.tensors {
                    saved_feats.insert(k.clone(), td.as_f32()?);
                }

                // Load reference candidate vectors & per-decision outputs/logits from saved TRAIN all-decisions.json
                let mut ref_cand_vecs: HashMap<String, Vec<f32>> = HashMap::new();
                let mut ref_dec_outputs: HashMap<String, Vec<f32>> = HashMap::new();
                let mut ref_dec_scores: HashMap<String, Vec<f32>> = HashMap::new();
                let mut ref_dec_choices: HashMap<String, usize> = HashMap::new();
                let all_decs_path = tdir.join("all-decisions.json");
                if all_decs_path.is_file() {
                    let dec_val: Value =
                        serde_json::from_str(&fs::read_to_string(&all_decs_path)?)?;
                    if let Some(obj) = dec_val.as_object() {
                        for (dkey, d) in obj {
                            if let Some(arr) = d["output"].as_array() {
                                let vf: Vec<f32> = arr
                                    .iter()
                                    .filter_map(|n| n.as_f64().map(|x| x as f32))
                                    .collect();
                                if vf.len() == 512 {
                                    ref_dec_outputs.insert(dkey.clone(), vf);
                                }
                            }
                            if let Some(arr) = d["scores"].as_array() {
                                let sf: Vec<f32> = arr
                                    .iter()
                                    .filter_map(|n| n.as_f64().map(|x| x as f32))
                                    .collect();
                                if !sf.is_empty() {
                                    ref_dec_scores.insert(dkey.clone(), sf);
                                }
                            }
                            if let Some(ch) = d["choice"].as_u64() {
                                ref_dec_choices.insert(dkey.clone(), ch as usize);
                            }
                            if let (Some(cands), Some(vecs)) =
                                (d["candidates"].as_array(), d["vectors"].as_array())
                            {
                                for (c, v) in cands.iter().zip(vecs.iter()) {
                                    if let Ok(cand) =
                                        serde_json::from_value::<rsi_sim::rules::CandidateAction>(
                                            c.clone(),
                                        )
                                        && let Ok(txt) = render_candidate("prose_v1", &cand)
                                        && !ref_cand_vecs.contains_key(&txt)
                                        && let Some(arr) = v.as_array()
                                    {
                                        let vf: Vec<f32> = arr
                                            .iter()
                                            .filter_map(|n| n.as_f64().map(|x| x as f32))
                                            .collect();
                                        if vf.len() == 512 {
                                            ref_cand_vecs.insert(txt, vf);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Phase 1: Full-depth Qwen3-8B + action_head.safetensors embedding & parity check
                let t_embed0 = Instant::now();
                let texts = pool_texts(entries, "prose_v1")
                    .map_err(|e| anyhow::anyhow!("pool_texts failed: {e}"))?;
                let mut qwen3_checked = 0usize;
                let mut qwen3_max_abs_diff = 0.0_f64;
                let mut qwen3_min_cosine = 1.0_f64;
                let mut qwen3_layers_loaded = 0usize;
                let mut device_name = String::new();
                let mut is_cuda_dev = false;
                let mut compute_cap: Option<(i32, i32)> = None;

                let eff_cache = cache_sqlite.clone().unwrap_or_else(|| {
                    std::env::temp_dir().join(format!(
                        "rsi_run_gpu_parity_cache_{}.sqlite",
                        std::process::id()
                    ))
                });
                let temp_cache_created = cache_sqlite.is_none();

                if let Some(ref qdir) = qwen3_dir {
                    let q_opts = CudaResidentOptions {
                        qwen3_dir: Some(qdir.clone()),
                        max_qwen3_layers,
                        cache_sqlite: Some(eff_cache.clone()),
                        strict_no_synthetic_fallback: true,
                        ..Default::default()
                    };
                    let mut q_backend =
                        CudaResidentBackend::from_bundle(mode, &bundle_dir, q_opts)?;
                    if require_cuda && !q_backend.is_cuda() {
                        bail!("--require-cuda specified but Qwen3 backend is not using CUDA");
                    }
                    qwen3_layers_loaded = q_backend.qwen3_layers();
                    device_name = q_backend.device_name().to_string();
                    is_cuda_dev = q_backend.is_cuda();
                    compute_cap = q_backend.compute_capability();

                    let encoded = q_backend.encode_texts(&texts)?;
                    for (txt, vec) in texts.iter().zip(encoded.iter()) {
                        if let Some(ref_v) = ref_cand_vecs.get(txt) {
                            let mut dot = 0.0_f64;
                            let mut na = 0.0_f64;
                            let mut nb = 0.0_f64;
                            for (&a, &b) in vec.iter().zip(ref_v.iter()) {
                                let d = ((a as f64) - (b as f64)).abs();
                                if d > qwen3_max_abs_diff {
                                    qwen3_max_abs_diff = d;
                                }
                                dot += (a as f64) * (b as f64);
                                na += (a as f64) * (a as f64);
                                nb += (b as f64) * (b as f64);
                            }
                            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                            if cos < qwen3_min_cosine {
                                qwen3_min_cosine = cos;
                            }
                            qwen3_checked += 1;
                        }
                    }
                    // Drop q_backend here so Qwen3-8B GPU buffers are freed before RWKV-7 runs!
                }
                let embed_seconds = t_embed0.elapsed().as_secs_f64();

                // Phase 2: Full-depth RWKV7-G1j-1.5B + ProjectionHead + ResidualHead TRAIN rollouts
                let rdir = rwkv7_dir.clone().ok_or_else(|| {
                    anyhow::anyhow!("gpu-parity --train-dir requires --rwkv7-dir <path>")
                })?;
                let r_opts = CudaResidentOptions {
                    rwkv7_dir: Some(rdir),
                    max_rwkv7_layers,
                    cache_sqlite: Some(eff_cache.clone()),
                    strict_no_synthetic_fallback: true,
                    ..Default::default()
                };
                let r_backend = CudaResidentBackend::from_bundle(mode, &bundle_dir, r_opts)?;
                if require_cuda && !r_backend.is_cuda() {
                    bail!("--require-cuda specified but RWKV-7 backend is not using CUDA");
                }
                let rwkv7_layers_loaded = r_backend.rwkv7_layers();
                if device_name.is_empty() {
                    device_name = r_backend.device_name().to_string();
                    is_cuda_dev = r_backend.is_cuda();
                    compute_cap = r_backend.compute_capability();
                }

                let parent_res = load_compiled_residual(&tdir.join("parent"), None)?;
                let cand0_res = load_compiled_residual(&tdir.join("candidate-0"), None)?;
                let mut scorer = PolicyScorer::new(r_backend, parent_res, None)?;

                let t_eval0 = Instant::now();
                let mut p_multi_ok = 0usize;
                let mut p_solo_ok = 0usize;
                let mut p_multi_flips = 0usize;
                let mut p_solo_flips = 0usize;
                let mut feat_checked = 0usize;
                let mut feat_max_abs_diff = 0.0_f64;
                let mut feat_min_cosine = 1.0_f64;
                let mut z_checked = 0usize;
                let mut z_max_abs_diff = 0.0_f64;
                let mut z_min_cosine = 1.0_f64;
                let mut logits_checked = 0usize;
                let mut logits_max_abs_diff = 0.0_f64;
                let mut decision_choices_checked = 0usize;
                let mut decision_action_flips = 0usize;

                for entry in entries {
                    let base_wcfg = WorldConfig {
                        policy: PolicyMode::External,
                        comm: CommMode::Rules,
                        memory: MemoryMode::Adapter,
                        interventions: entry.interventions.clone(),
                        seed: entry.seed,
                        rust_parity_defer,
                        record: true,
                        ..WorldConfig::default()
                    }
                    .with_knobs(&entry.knobs);

                    let (m_rep, _, m_decs, _, m_feats) = scorer.run_episode(
                        &entry.uid,
                        entry.seed,
                        &entry.category,
                        entry.subregime.as_deref(),
                        &entry.scenario,
                        "multi",
                        "train",
                        base_wcfg.clone(),
                        true,
                        false,
                    )?;
                    if m_rep.success {
                        p_multi_ok += 1;
                    }
                    if let Some(&want) = exp_p_multi.get(&entry.uid)
                        && want != m_rep.success
                    {
                        p_multi_flips += 1;
                    }
                    // Compare decision features, z_final, logits, and chosen action against saved TRAIN capture
                    for (idx, dec) in m_decs.iter().enumerate() {
                        let py_key = format!("multi/{}/d{idx}", entry.uid);
                        if let (Some(got_f), Some(ref_f)) =
                            (m_feats.get(&dec.key), saved_feats.get(&py_key))
                        {
                            let mut dot = 0.0_f64;
                            let mut na = 0.0_f64;
                            let mut nb = 0.0_f64;
                            for (&a, &b) in got_f.iter().zip(ref_f.iter()) {
                                let d = ((a as f64) - (b as f64)).abs();
                                if d > feat_max_abs_diff {
                                    feat_max_abs_diff = d;
                                }
                                dot += (a as f64) * (b as f64);
                                na += (a as f64) * (a as f64);
                                nb += (b as f64) * (b as f64);
                            }
                            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                            if cos < feat_min_cosine {
                                feat_min_cosine = cos;
                            }
                            feat_checked += 1;
                        }
                        if let Some(ref_out) = ref_dec_outputs.get(&py_key) {
                            // Historical `all-decisions.json["output"]` stores the pre-L2
                            // `ProjectionHead` output (`z0_raw`); L2-normalize it to compare
                            // directly against unit-norm `dec.z0`.
                            let norm_sq: f64 =
                                ref_out.iter().map(|&x| (x as f64) * (x as f64)).sum();
                            let inv = 1.0_f64 / norm_sq.sqrt().max(1e-12);
                            let mut dot = 0.0_f64;
                            let mut na = 0.0_f64;
                            let mut nb = 0.0_f64;
                            for (&a, &b_raw) in dec.z0.iter().zip(ref_out.iter()) {
                                let b = (b_raw as f64) * inv;
                                let d = ((a as f64) - b).abs();
                                if d > z_max_abs_diff {
                                    z_max_abs_diff = d;
                                }
                                dot += (a as f64) * b;
                                na += (a as f64) * (a as f64);
                                nb += b * b;
                            }
                            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                            if cos < z_min_cosine {
                                z_min_cosine = cos;
                            }
                            z_checked += 1;
                        }
                        if let Some(ref_s) = ref_dec_scores.get(&py_key)
                            && ref_s.len() == dec.logits.len()
                        {
                            for (&a, &b) in dec.logits.iter().zip(ref_s.iter()) {
                                let d = ((a as f64) - (b as f64)).abs();
                                if d > logits_max_abs_diff {
                                    logits_max_abs_diff = d;
                                }
                            }
                            logits_checked += 1;
                        }
                        if let Some(&ref_ch) = ref_dec_choices.get(&py_key) {
                            decision_choices_checked += 1;
                            if dec.chosen != ref_ch {
                                decision_action_flips += 1;
                            }
                        }
                    }

                    let (s_rep, _, _, _, _) = scorer.run_episode(
                        &entry.uid,
                        entry.seed,
                        &entry.category,
                        entry.subregime.as_deref(),
                        &entry.scenario,
                        "solo",
                        "train",
                        base_wcfg,
                        false,
                        false,
                    )?;
                    if s_rep.success {
                        p_solo_ok += 1;
                    }
                    if let Some(&want) = exp_p_solo.get(&entry.uid)
                        && want != s_rep.success
                    {
                        p_solo_flips += 1;
                    }
                }
                let parent_eval_seconds = t_eval0.elapsed().as_secs_f64();

                // Evaluate candidate-0 on the same TRAIN pool
                scorer.residual = cand0_res;
                let t_c0 = Instant::now();
                let mut c_multi_ok = 0usize;
                let mut c_solo_ok = 0usize;
                let mut c_multi_flips = 0usize;
                let mut c_solo_flips = 0usize;
                for entry in entries {
                    let base_wcfg = WorldConfig {
                        policy: PolicyMode::External,
                        comm: CommMode::Rules,
                        memory: MemoryMode::Adapter,
                        interventions: entry.interventions.clone(),
                        seed: entry.seed,
                        rust_parity_defer,
                        record: true,
                        ..WorldConfig::default()
                    }
                    .with_knobs(&entry.knobs);

                    let (m_rep, _, _, _, _) = scorer.run_episode(
                        &entry.uid,
                        entry.seed,
                        &entry.category,
                        entry.subregime.as_deref(),
                        &entry.scenario,
                        "multi",
                        "train",
                        base_wcfg.clone(),
                        false,
                        false,
                    )?;
                    if m_rep.success {
                        c_multi_ok += 1;
                    }
                    if let Some(&want) = exp_c_multi.get(&entry.uid)
                        && want != m_rep.success
                    {
                        c_multi_flips += 1;
                    }
                    let (s_rep, _, _, _, _) = scorer.run_episode(
                        &entry.uid,
                        entry.seed,
                        &entry.category,
                        entry.subregime.as_deref(),
                        &entry.scenario,
                        "solo",
                        "train",
                        base_wcfg,
                        false,
                        false,
                    )?;
                    if s_rep.success {
                        c_solo_ok += 1;
                    }
                    if let Some(&want) = exp_c_solo.get(&entry.uid)
                        && want != s_rep.success
                    {
                        c_solo_flips += 1;
                    }
                }
                let cand0_eval_seconds = t_c0.elapsed().as_secs_f64();

                // Close SQLite connection cleanly before unlinking temp cache + WAL/SHM sidecars!
                drop(scorer);
                if temp_cache_created {
                    let _ = fs::remove_file(&eff_cache);
                    let _ = fs::remove_file(format!("{}-wal", eff_cache.display()));
                    let _ = fs::remove_file(format!("{}-shm", eff_cache.display()));
                }

                let exp_p_multi_ok = entries
                    .iter()
                    .filter(|e| exp_p_multi.get(&e.uid).copied().unwrap_or(false))
                    .count();
                let exp_p_solo_ok = entries
                    .iter()
                    .filter(|e| exp_p_solo.get(&e.uid).copied().unwrap_or(false))
                    .count();
                let exp_c_multi_ok = entries
                    .iter()
                    .filter(|e| exp_c_multi.get(&e.uid).copied().unwrap_or(false))
                    .count();
                let exp_c_solo_ok = entries
                    .iter()
                    .filter(|e| exp_c_solo.get(&e.uid).copied().unwrap_or(false))
                    .count();

                json!({
                    "mode": "full_depth_train_parity",
                    "device_name": device_name,
                    "is_cuda": is_cuda_dev,
                    "compute_capability": compute_cap,
                    "rwkv7_layers_loaded": rwkv7_layers_loaded,
                    "qwen3_layers_loaded": qwen3_layers_loaded,
                    "episodes_evaluated": eval_count,
                    "pool_texts_embedded": texts.len(),
                    "embed_seconds": embed_seconds,
                    "qwen3_action_head_texts_checked": qwen3_checked,
                    "qwen3_action_head_max_abs_diff": qwen3_max_abs_diff,
                    "qwen3_action_head_min_cosine": qwen3_min_cosine,
                    "rwkv7_features_checked": feat_checked,
                    "rwkv7_feature_max_abs_diff": feat_max_abs_diff,
                    "rwkv7_feature_min_cosine": feat_min_cosine,
                    "z0_checked": z_checked,
                    "z0_max_abs_diff": z_max_abs_diff,
                    "z0_min_cosine": z_min_cosine,
                    "logits_checked": logits_checked,
                    "logits_max_abs_diff": logits_max_abs_diff,
                    "decision_choices_checked": decision_choices_checked,
                    "decision_action_flips": decision_action_flips,
                    "parent_train": {
                        "multi_ok": p_multi_ok,
                        "expected_multi_ok": exp_p_multi_ok,
                        "multi_flips": p_multi_flips,
                        "solo_ok": p_solo_ok,
                        "expected_solo_ok": exp_p_solo_ok,
                        "solo_flips": p_solo_flips,
                        "eval_seconds": parent_eval_seconds,
                    },
                    "candidate_0_train": {
                        "multi_ok": c_multi_ok,
                        "expected_multi_ok": exp_c_multi_ok,
                        "multi_flips": c_multi_flips,
                        "solo_ok": c_solo_ok,
                        "expected_solo_ok": exp_c_solo_ok,
                        "solo_flips": c_solo_flips,
                        "eval_seconds": cand0_eval_seconds,
                    },
                    "seconds_per_episode_multi_solo": (parent_eval_seconds + cand0_eval_seconds) / (2.0 * eval_count.max(1) as f64),
                    "teacher_calls": 0,
                    "optimizer_updates": 0,
                })
            } else {
                let fixture_path = fixture_json.ok_or_else(|| {
                    anyhow::anyhow!("gpu-parity requires either --train-dir or --fixture-json")
                })?;
                let res_dir = residual_dir.ok_or_else(|| {
                    anyhow::anyhow!("gpu-parity --fixture-json requires --residual-dir")
                })?;
                let opts = CudaResidentOptions {
                    rwkv7_dir: rwkv7_dir.clone(),
                    max_rwkv7_layers,
                    qwen3_dir: qwen3_dir.clone(),
                    max_qwen3_layers,
                    strict_no_synthetic_fallback: require_cuda,
                    ..Default::default()
                };
                let mut backend = CudaResidentBackend::from_bundle(mode, &bundle_dir, opts)?;
                if require_cuda && !backend.is_cuda() {
                    bail!("--require-cuda specified but CudaResidentBackend is not using CUDA");
                }
                let residual = load_compiled_residual(&res_dir, None)?.ok_or_else(|| {
                    anyhow::anyhow!(
                        "no context_residual.safetensors found in {}",
                        res_dir.display()
                    )
                })?;
                let res_sha = rsi_compiler::residual_state_sha256(&residual)?;
                let fixture: Value = serde_json::from_str(&fs::read_to_string(&fixture_path)?)?;
                let decisions = fixture["decisions"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("fixture_json missing decisions array"))?;

                let logit_scale = backend.logit_scale();
                let mut max_abs_diff_z0 = 0.0_f64;
                let mut max_abs_diff_z_final = 0.0_f64;
                let mut max_abs_diff_logits = 0.0_f64;
                let mut solo_drift_max = 0.0_f64;
                let mut action_flips = 0usize;
                let mut solo_decisions = 0usize;
                let mut routed_decisions = 0usize;

                for d in decisions {
                    let features: Vec<f32> = d["features"]
                        .as_array()
                        .ok_or_else(|| anyhow::anyhow!("decision missing features"))?
                        .iter()
                        .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                        .collect();
                    let route = d["route"].as_str();
                    let z0 = backend.project_features(&features)?;
                    let z_final = residual.forward_f32(&z0, route)?;
                    if route.is_none() {
                        solo_decisions += 1;
                        for (&a, &b) in z0.iter().zip(z_final.iter()) {
                            let diff = ((a as f64) - (b as f64)).abs();
                            if diff > solo_drift_max {
                                solo_drift_max = diff;
                            }
                        }
                    } else {
                        routed_decisions += 1;
                    }

                    let cand_vecs: Vec<Vec<f32>> = d["candidate_vectors"]
                        .as_array()
                        .ok_or_else(|| anyhow::anyhow!("decision missing candidate_vectors"))?
                        .iter()
                        .map(|row| {
                            row.as_array()
                                .unwrap_or(&Vec::new())
                                .iter()
                                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                                .collect()
                        })
                        .collect();
                    let logits: Vec<f32> = cand_vecs
                        .iter()
                        .map(|cv| {
                            let dot: f32 =
                                z_final.iter().zip(cv.iter()).map(|(&a, &b)| a * b).sum();
                            dot * logit_scale
                        })
                        .collect();
                    let chosen = logits
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(i, _)| i)
                        .unwrap_or(0);

                    if let Some(py_z0) = d["py_z0"].as_array() {
                        for (&r, p) in z0.iter().zip(py_z0.iter()) {
                            let diff = ((r as f64) - p.as_f64().unwrap_or(0.0)).abs();
                            if diff > max_abs_diff_z0 {
                                max_abs_diff_z0 = diff;
                            }
                        }
                    }
                    if let Some(py_zf) = d["py_z_final"].as_array() {
                        for (&r, p) in z_final.iter().zip(py_zf.iter()) {
                            let diff = ((r as f64) - p.as_f64().unwrap_or(0.0)).abs();
                            if diff > max_abs_diff_z_final {
                                max_abs_diff_z_final = diff;
                            }
                        }
                    }
                    if let Some(py_logits) = d["py_logits"].as_array() {
                        for (&r, p) in logits.iter().zip(py_logits.iter()) {
                            let diff = ((r as f64) - p.as_f64().unwrap_or(0.0)).abs();
                            if diff > max_abs_diff_logits {
                                max_abs_diff_logits = diff;
                            }
                        }
                    }
                    if let Some(py_chosen) = d["py_chosen"].as_u64()
                        && chosen != py_chosen as usize
                    {
                        action_flips += 1;
                    }
                }

                let mut action_head_max_abs_diff = 0.0_f64;
                let mut action_head_samples_checked = 0usize;
                if backend.has_action_head()
                    && let Some(ah_samples) = fixture["action_head_samples"].as_array()
                {
                    for s in ah_samples {
                        let h: Vec<f32> = s["hidden"]
                            .as_array()
                            .unwrap_or(&Vec::new())
                            .iter()
                            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                            .collect();
                        let py_out: Vec<f64> = s["py_out"]
                            .as_array()
                            .unwrap_or(&Vec::new())
                            .iter()
                            .map(|v| v.as_f64().unwrap_or(0.0))
                            .collect();
                        let rust_out = backend.project_action_hidden(&h)?;
                        for (&r, &p) in rust_out.iter().zip(py_out.iter()) {
                            let diff = ((r as f64) - p).abs();
                            if diff > action_head_max_abs_diff {
                                action_head_max_abs_diff = diff;
                            }
                        }
                        action_head_samples_checked += 1;
                    }
                }

                json!({
                    "mode": "fixture_parity",
                    "device_name": backend.device_name(),
                    "is_cuda": backend.is_cuda(),
                    "compute_capability": backend.compute_capability(),
                    "backend_name": backend.backend_name(),
                    "residual_sha256": res_sha,
                    "residual_rank": residual.rank,
                    "decisions_checked": decisions.len(),
                    "routed_decisions": routed_decisions,
                    "solo_decisions": solo_decisions,
                    "max_abs_diff_z0": max_abs_diff_z0,
                    "max_abs_diff_z_final": max_abs_diff_z_final,
                    "max_abs_diff_logits": max_abs_diff_logits,
                    "action_flips": action_flips,
                    "action_agreement": if decisions.is_empty() { 1.0 } else { (decisions.len() - action_flips) as f64 / decisions.len() as f64 },
                    "solo_drift_max": solo_drift_max,
                    "action_head_samples_checked": action_head_samples_checked,
                    "action_head_max_abs_diff": action_head_max_abs_diff,
                    "rwkv7_loaded": backend.has_rwkv7(),
                    "rwkv7_layers_loaded": backend.rwkv7_layers(),
                    "qwen3_loaded": backend.has_qwen3(),
                    "qwen3_layers_loaded": backend.qwen3_layers(),
                })
            };

            let text = serde_json::to_string_pretty(&report)? + "\n";
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out_path, &text)?;
            }
            print!("{text}");
        }
        Cmd::EpistemicV2 { sub } => match sub {
            EpistemicV2Cmd::InitCampaign {
                ledger,
                events,
                campaign_id,
                root_checkpoint_sha256,
                alpha_budget,
                max_rounds,
            } => {
                let res = init_epistemic_v2_campaign(
                    &ledger,
                    &events,
                    &campaign_id,
                    &root_checkpoint_sha256,
                    alpha_budget,
                    max_rounds,
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            EpistemicV2Cmd::RecordResult {
                ledger,
                events,
                round_id,
                parent_sha256,
                child_sha256,
                primary_p_value,
                promoted,
                train_net,
                lockbox_net,
                notes,
            } => {
                let res = record_epistemic_v2_campaign_result(
                    &ledger,
                    &events,
                    &round_id,
                    &parent_sha256,
                    &child_sha256,
                    primary_p_value,
                    promoted,
                    train_net,
                    lockbox_net,
                    &notes,
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            EpistemicV2Cmd::CloseoutUnobserved {
                ledger,
                events,
                round_id,
                round_number,
                parent_sha256,
                status,
                model_worker_seconds_total,
                budget_seconds_total,
                notes,
            } => {
                let res = closeout_epistemic_v2_unobserved(
                    &ledger,
                    &events,
                    &round_id,
                    round_number,
                    &parent_sha256,
                    &status,
                    model_worker_seconds_total,
                    budget_seconds_total,
                    &notes,
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            EpistemicV2Cmd::Train {
                root,
                slots_json,
                max_frob_norm,
                max_wall_seconds,
                train_cohorts,
                horizon_invariant_prompt,
                upper_margin_calibration,
                cache_sqlite,
                gpu,
            } => {
                let slots: Vec<EpistemicV2SlotSpec> = match slots_json {
                    Some(p) => serde_json::from_str(&fs::read_to_string(&p)?)?,
                    None => default_epistemic_v2_slots(),
                };
                let opts = EpistemicV2TrainOpts {
                    train_cohorts,
                    horizon_invariant_prompt,
                    upper_margin_calibration,
                };
                let summary = if gpu.wants_cuda() {
                    #[cfg(feature = "cuda")]
                    {
                        let mut backend = build_cuda_backend(
                            &gpu,
                            &root.join("parent"),
                            cache_sqlite.as_deref(),
                            None,
                            None,
                            true,
                            true,
                        )?;
                        train_epistemic_v2_round_with_opts(
                            &root,
                            &mut backend,
                            &slots,
                            max_frob_norm,
                            max_wall_seconds,
                            opts,
                        )?
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        bail!("--cuda requested but rsi-run was compiled without `--features cuda`")
                    }
                } else {
                    let proj_dir = gpu
                        .bundle_dir
                        .as_deref()
                        .map(|b| {
                            if b.join("policy").is_dir() {
                                b.join("policy")
                            } else {
                                b.to_path_buf()
                            }
                        })
                        .unwrap_or_else(|| root.join("parent"));
                    let mut backend = CachedFixtureBackend::new(
                        Some(&proj_dir),
                        cache_sqlite.as_deref(),
                        None,
                        None,
                        512,
                        4096,
                    )?;
                    train_epistemic_v2_round_with_opts(
                        &root,
                        &mut backend,
                        &slots,
                        max_frob_norm,
                        max_wall_seconds,
                        opts,
                    )?
                };
                println!("{}", serde_json::to_string_pretty(&summary)?);
            }
            EpistemicV2Cmd::EvalDev {
                candidate_dir,
                out,
                calibrate_escalation,
                write_calibration,
                train_cohorts,
                horizon_invariant_prompt,
                upper_margin_calibration,
                include_dev_shift,
                cache_sqlite,
                gpu,
            } => {
                let opts = EpistemicV2DevEvalOpts {
                    calibrate_escalation,
                    write_calibration,
                    train_cohorts,
                    horizon_invariant_prompt,
                    upper_margin_calibration,
                    include_dev_shift,
                };
                let report = if gpu.wants_cuda() {
                    #[cfg(feature = "cuda")]
                    {
                        let mut backend = build_cuda_backend(
                            &gpu,
                            &candidate_dir,
                            cache_sqlite.as_deref(),
                            None,
                            None,
                            true,
                            true,
                        )?;
                        eval_epistemic_v2_dev_with_opts(
                            &mut backend,
                            &candidate_dir,
                            out.as_deref(),
                            opts,
                        )?
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        bail!("--cuda requested but rsi-run was compiled without `--features cuda`")
                    }
                } else {
                    let proj_dir = gpu
                        .bundle_dir
                        .as_deref()
                        .map(|b| {
                            if b.join("policy").is_dir() {
                                b.join("policy")
                            } else {
                                b.to_path_buf()
                            }
                        })
                        .unwrap_or_else(|| candidate_dir.clone());
                    let mut backend = CachedFixtureBackend::new(
                        Some(&proj_dir),
                        cache_sqlite.as_deref(),
                        None,
                        None,
                        512,
                        4096,
                    )?;
                    eval_epistemic_v2_dev_with_opts(
                        &mut backend,
                        &candidate_dir,
                        out.as_deref(),
                        opts,
                    )?
                };
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            EpistemicV2Cmd::EvalLockboxArm {
                envlab_repo,
                envlab_bin,
                lockbox_id,
                candidate_dir,
                policy_label,
                attempt_id,
                cohorts,
                traces_out,
                cache_sqlite,
                gpu,
            } => {
                let cohort_filter = match cohorts {
                    Some(csv) => Some(parse_int_csv(&csv)?.into_iter().collect()),
                    None => None,
                };
                let cfg = EpistemicV2LockboxArmConfig {
                    envlab_repo: &envlab_repo,
                    envlab_bin: envlab_bin.as_deref(),
                    lockbox_id: &lockbox_id,
                    candidate_dir: candidate_dir.as_deref(),
                    policy_label: &policy_label,
                    attempt_id: &attempt_id,
                    cohort_filter,
                    traces_out: &traces_out,
                };
                let summary = if gpu.wants_cuda() {
                    #[cfg(feature = "cuda")]
                    {
                        let fallback = candidate_dir
                            .as_deref()
                            .unwrap_or_else(|| Path::new("runs/coord/r2/best/bundle"));
                        let mut backend = build_cuda_backend(
                            &gpu,
                            fallback,
                            cache_sqlite.as_deref(),
                            None,
                            None,
                            true,
                            true,
                        )?;
                        run_epistemic_v2_lockbox_arm(&mut backend, &cfg)?
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        bail!("--cuda requested but rsi-run was compiled without `--features cuda`")
                    }
                } else {
                    let fallback = gpu
                        .bundle_dir
                        .as_deref()
                        .unwrap_or_else(|| std::path::Path::new("runs/coord/r2/best/bundle"));
                    let proj_dir = if fallback.join("policy").is_dir() {
                        fallback.join("policy")
                    } else {
                        fallback.to_path_buf()
                    };
                    let mut backend = CachedFixtureBackend::new(
                        Some(&proj_dir),
                        cache_sqlite.as_deref(),
                        None,
                        None,
                        512,
                        4096,
                    )?;
                    run_epistemic_v2_lockbox_arm(&mut backend, &cfg)?
                };
                println!("{}", serde_json::to_string_pretty(&summary)?);
            }
            EpistemicV2Cmd::GradeLockbox {
                envlab_repo,
                envlab_bin,
                lockbox_id,
                attempt_id,
                parent_label,
                parent_sha256,
                child_label,
                child_sha256,
                parent_traces,
                child_traces,
                lockbox_ledger,
                timestamp,
                out_dir,
            } => {
                let summary = grade_epistemic_v2_lockbox_traces(
                    &envlab_repo,
                    envlab_bin.as_deref(),
                    &lockbox_id,
                    &attempt_id,
                    &parent_label,
                    &parent_sha256,
                    &child_label,
                    &child_sha256,
                    &parent_traces,
                    &child_traces,
                    &lockbox_ledger,
                    timestamp.as_deref(),
                    &out_dir,
                )?;
                println!("{}", serde_json::to_string_pretty(&summary)?);
            }
        },
        Cmd::EpistemicForaging { sub } => match sub {
            EpistemicForagingCmd::InitCampaign {
                ledger,
                events,
                campaign_id,
                root_sha256,
                alpha,
                max_rounds,
                metadata_json,
            } => {
                let res = if let Some(ref mp) = metadata_json {
                    let meta: Value = serde_json::from_str(&fs::read_to_string(mp)?)?;
                    init_epistemic_campaign_with_metadata(
                        &ledger,
                        &events,
                        &campaign_id,
                        &root_sha256,
                        alpha,
                        max_rounds,
                        meta,
                    )?
                } else {
                    init_epistemic_campaign(
                        &ledger,
                        &events,
                        &campaign_id,
                        &root_sha256,
                        alpha,
                        max_rounds,
                    )?
                };
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            EpistemicForagingCmd::RecordResult {
                ledger,
                events,
                round_id,
                parent_sha256,
                child_sha256,
                p_value,
                promoted,
                train_net,
                lockbox_net,
                notes,
            } => {
                let res = record_epistemic_campaign_result(
                    &ledger,
                    &events,
                    &round_id,
                    &parent_sha256,
                    &child_sha256,
                    p_value,
                    promoted,
                    train_net,
                    lockbox_net,
                    &notes,
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            EpistemicForagingCmd::Prepare {
                root,
                parent_dir,
                cohort_seeds,
                episodes_per_cohort,
                parent_residual_dir,
                task_a_train_dir,
                train_split_id,
            } => {
                let seeds: Vec<u64> = if let Some(ref csv) = cohort_seeds {
                    parse_int_csv(csv)?.into_iter().map(|x| x as u64).collect()
                } else {
                    EPISTEMIC_TRAIN_COHORT_SEEDS.to_vec()
                };
                let continual = match (parent_residual_dir, task_a_train_dir) {
                    (None, None) => {
                        if train_split_id.is_some() {
                            bail!("--train-split-id is only supported with continual stacking");
                        }
                        None
                    }
                    (Some(prd), Some(tdir)) => Some(PrepareContinualOptions {
                        parent_residual_dir: prd,
                        task_a_train_dir: tdir,
                        train_split_id: train_split_id
                            .unwrap_or_else(|| EPISTEMIC_CONTINUAL_TRAIN_SPLIT_ID.to_string()),
                    }),
                    _ => {
                        bail!("--parent-residual-dir and --task-a-train-dir must be given together")
                    }
                };
                let plan = prepare_epistemic_round_with(
                    &root,
                    &parent_dir,
                    &seeds,
                    episodes_per_cohort,
                    continual.as_ref(),
                )?;
                println!("{}", serde_json::to_string_pretty(&plan)?);
            }
            EpistemicForagingCmd::Train {
                root,
                slots_json,
                cache_sqlite,
                mneme_bin,
                mneme_workspace,
                max_expanded_states,
                parent_residual_dir,
                task_a_train_dir,
                task_a_anchor_weight,
                gpu,
            } => {
                let continual = build_continual_train_options(
                    &root,
                    parent_residual_dir.as_deref(),
                    task_a_train_dir.as_deref(),
                    task_a_anchor_weight,
                )?;
                let slots: Vec<EpistemicSlotSpec> = if let Some(ref sp) = slots_json {
                    serde_json::from_str(&fs::read_to_string(sp)?)?
                } else if let Some(ref c) = continual {
                    default_continual_slots(c.parent_residual.rank)
                } else {
                    default_epistemic_slots()
                };
                let mneme_cfg = MnemePortConfig {
                    mneme_bin,
                    mneme_workspace,
                    max_items: 4,
                    max_bytes: 4096,
                };
                let sel = if gpu.wants_cuda() {
                    #[cfg(feature = "cuda")]
                    {
                        let mut backend = build_cuda_backend(
                            &gpu,
                            &root.join("parent"),
                            cache_sqlite.as_deref(),
                            None,
                            None,
                            true,
                            true,
                        )?;
                        train_epistemic_round_with(
                            &root,
                            &mut backend,
                            &slots,
                            &mneme_cfg,
                            max_expanded_states,
                            continual,
                        )?
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (
                            cache_sqlite,
                            max_expanded_states,
                            mneme_cfg,
                            slots,
                            continual,
                        );
                        bail!(
                            "--cuda requested but `rsi-run` was compiled without `--features cuda`"
                        );
                    }
                } else {
                    let mut backend = CachedFixtureBackend::new(
                        Some(&root.join("parent")),
                        cache_sqlite.as_deref(),
                        None,
                        None,
                        256,
                        2048,
                    )?;
                    train_epistemic_round_with(
                        &root,
                        &mut backend,
                        &slots,
                        &mneme_cfg,
                        max_expanded_states,
                        continual,
                    )?
                };
                println!("{}", serde_json::to_string_pretty(&sel)?);
            }
            EpistemicForagingCmd::EvalTaskA {
                root,
                task_a_train_dir,
                slot,
                parent,
                skip_solo,
                max_episodes,
                cache_sqlite,
                gpu,
            } => {
                use rsi_compiler::{load_compiled_residual, residual_state_sha256, sha256_file};
                if parent == slot.is_some() {
                    bail!("eval-task-a requires exactly one of --parent or --slot <k>");
                }
                verify_task_a_dir_against_plan(&root, &task_a_train_dir)?;
                let residual = if parent {
                    load_staged_parent_residual(&root)?
                        .map(|(h, _, _)| h)
                        .ok_or_else(|| anyhow::anyhow!("plan.json has no staged parent residual"))?
                } else {
                    let k = slot.expect("slot checked");
                    let cdir = root.join(format!("candidate-{k}"));
                    let slots_doc: Value =
                        serde_json::from_str(&fs::read_to_string(root.join("TRAIN_SLOTS.json"))?)?;
                    let pinned = slots_doc["slots"]
                        .as_array()
                        .and_then(|a| a.iter().find(|r| r["slot"].as_u64() == Some(k as u64)))
                        .and_then(|r| r["residual_weights_sha256"].as_str())
                        .ok_or_else(|| anyhow::anyhow!("TRAIN_SLOTS.json missing slot {k}"))?
                        .to_string();
                    let got = sha256_file(&cdir.join("context_residual.safetensors"))?;
                    if got != pinned {
                        bail!("candidate-{k} weights {got} != TRAIN_SLOTS.json pinned {pinned}");
                    }
                    load_compiled_residual(&cdir, Some(&pinned))?
                        .ok_or_else(|| anyhow::anyhow!("missing candidate-{k} residual"))?
                };
                let res_sha = residual_state_sha256(&residual)?;
                #[cfg(feature = "cuda")]
                {
                    use rsi_runner::continual_multitask::{
                        evaluate_task_a_train_episodes, task_a_eval_path,
                    };
                    use rsi_runner::scorer::PolicyScorer;
                    let need_two_phase = gpu.qwen3_dir.is_some()
                        && gpu.rwkv7_dir.is_some()
                        && cache_sqlite.is_some();
                    if need_two_phase {
                        let entries = load_pool_entries(&task_a_train_dir.join("pool"))?;
                        let texts = rsi_sim::pool::pool_texts(&entries, "prose_v1")
                            .map_err(|e| anyhow::anyhow!("pool_texts failed: {e}"))?;
                        let mut enc = build_cuda_backend(
                            &gpu,
                            &root.join("parent"),
                            cache_sqlite.as_deref(),
                            None,
                            None,
                            false,
                            true,
                        )?;
                        let _ =
                            rsi_runner::backend::ScoringBackend::encode_texts(&mut enc, &texts)?;
                    }
                    let backend = build_cuda_backend(
                        &gpu,
                        &root.join("parent"),
                        cache_sqlite.as_deref(),
                        None,
                        None,
                        true,
                        gpu.qwen3_dir.is_some() && !need_two_phase,
                    )?;
                    let mut scorer = PolicyScorer::new(backend, Some(residual), None)?;
                    let mut summary = evaluate_task_a_train_episodes(
                        &mut scorer,
                        &task_a_train_dir,
                        !skip_solo,
                        max_episodes,
                    )?;
                    summary.residual_state_sha256 = Some(res_sha);
                    let out_path = task_a_eval_path(&root, slot);
                    if let Some(p) = out_path.parent() {
                        fs::create_dir_all(p)?;
                    }
                    fs::write(&out_path, serde_json::to_string_pretty(&summary)? + "\n")?;
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "ok": true,
                            "slot": slot,
                            "parent": parent,
                            "residual_state_sha256": summary.residual_state_sha256,
                            "multi_ok": summary.multi_ok,
                            "multi_total": summary.multi_total,
                            "solo_ok": summary.solo_ok,
                            "solo_total": summary.solo_total,
                            "elapsed_seconds": summary.elapsed_seconds,
                            "out": out_path.display().to_string(),
                        }))?
                    );
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (
                        gpu,
                        cache_sqlite,
                        skip_solo,
                        max_episodes,
                        residual,
                        res_sha,
                    );
                    bail!("eval-task-a requires `rsi-run` compiled with `--features cuda`");
                }
            }
            EpistemicForagingCmd::SelectContinual {
                root,
                task_a_multi_tolerance,
            } => {
                let sel = select_continual_round(&root, task_a_multi_tolerance)?;
                println!("{}", serde_json::to_string_pretty(&sel)?);
            }
            EpistemicForagingCmd::EvalLockbox {
                population_dir,
                sealed_dir,
                lockbox_ledger,
                child_residual_dir,
                out_dir,
                attempt_id,
                envlab_bin,
                cache_sqlite,
                mneme_bin,
                mneme_workspace,
                parent_residual_dir,
                gpu,
            } => {
                let mneme_cfg = MnemePortConfig {
                    mneme_bin,
                    mneme_workspace,
                    max_items: 4,
                    max_bytes: 4096,
                };
                let cfg = EpistemicLockboxEvalConfig {
                    parent_residual_dir: parent_residual_dir.as_deref(),
                    population_dir: &population_dir,
                    sealed_dir: &sealed_dir,
                    lockbox_ledger: &lockbox_ledger,
                    child_residual_dir: &child_residual_dir,
                    out_dir: &out_dir,
                    attempt_id: &attempt_id,
                    envlab_bin: envlab_bin.as_deref(),
                    mneme_cfg: &mneme_cfg,
                };
                let summary = if gpu.wants_cuda() {
                    #[cfg(feature = "cuda")]
                    {
                        let fallback_dir = gpu
                            .bundle_dir
                            .as_deref()
                            .unwrap_or(child_residual_dir.as_path());
                        let mut backend = build_cuda_backend(
                            &gpu,
                            fallback_dir,
                            cache_sqlite.as_deref(),
                            None,
                            None,
                            true,
                            true,
                        )?;
                        evaluate_and_grade_epistemic_lockbox(&mut backend, &cfg)?
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (cache_sqlite, cfg);
                        bail!(
                            "--cuda requested but `rsi-run` was compiled without `--features cuda`"
                        );
                    }
                } else {
                    let fallback_dir = gpu
                        .bundle_dir
                        .as_deref()
                        .unwrap_or(child_residual_dir.as_path());
                    let proj_dir = if fallback_dir
                        .join("policy")
                        .join("projection.safetensors")
                        .is_file()
                    {
                        fallback_dir.join("policy")
                    } else {
                        fallback_dir.to_path_buf()
                    };
                    let mut backend = CachedFixtureBackend::new(
                        Some(&proj_dir),
                        cache_sqlite.as_deref(),
                        None,
                        None,
                        256,
                        2048,
                    )?;
                    evaluate_and_grade_epistemic_lockbox(&mut backend, &cfg)?
                };
                println!("{}", serde_json::to_string_pretty(&summary)?);
            }
        },
        Cmd::SelfRepair { sub } => match sub {
            SelfRepairCmd::Corrupt {
                source_residual_dir,
                out_dir,
                damage_seed,
                noise_scale,
                sign_flip_scale,
            } => {
                let res = corrupt_residual_copy(&CorruptConfig {
                    source_residual_dir,
                    out_dir,
                    damage_seed,
                    noise_scale,
                    sign_flip_scale,
                })?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            SelfRepairCmd::Repair {
                damaged_residual_dir,
                root,
                task_a_seed,
                task_a_episodes,
                task_b_seeds,
                task_b_episodes_per_cohort,
                exclusions_json,
                extra_exclusion_manifest,
                max_branch_decs_per_ep,
                rust_parity_defer,
                skip_severe_damage_check,
                no_stage2_refine,
                stage2_budget_cutoff_secs,
                cache_sqlite,
                mneme_bin,
                mneme_workspace,
                gpu,
            } => {
                // Defense-in-depth: refuse any `--bundle-dir` carrying a residual weight file so
                // `self-repair repair` can never point at a bundle containing clean residual weights.
                if let Some(ref bdir) = gpu.bundle_dir {
                    for rel in [
                        "context_residual.safetensors",
                        "policy/context_residual.safetensors",
                    ] {
                        let p = bdir.join(rel);
                        if p.exists() {
                            bail!(
                                "self-repair anti-cheat refusal: --bundle-dir {} contains {} (must supply base projection bundle only, never a bundle with residual weights)",
                                bdir.display(),
                                rel
                            );
                        }
                    }
                }
                let tb_seeds: Vec<u64> = if let Some(ref csv) = task_b_seeds {
                    parse_int_csv(csv)?.into_iter().map(|x| x as u64).collect()
                } else {
                    EPISTEMIC_SELF_REPAIR_TRAIN_COHORT_SEEDS.to_vec()
                };
                let repair_cfg = SelfRepairConfig {
                    damaged_residual_dir,
                    root: root.clone(),
                    task_a_seed,
                    task_a_episodes,
                    task_b_cohort_seeds: tb_seeds,
                    task_b_episodes_per_cohort,
                    exclusions_json: exclusions_json.clone(),
                    extra_exclusion_manifests: extra_exclusion_manifest.clone(),
                    max_branch_decs_per_ep,
                    rust_parity_defer,
                    enforce_severe_damage_check: !skip_severe_damage_check,
                    refine_stage2: !no_stage2_refine,
                    stage2_budget_cutoff_secs,
                    mneme_cfg: MnemePortConfig {
                        mneme_bin,
                        mneme_workspace,
                        max_items: 4,
                        max_bytes: 4096,
                    },
                };
                let sel = if gpu.wants_cuda() {
                    #[cfg(feature = "cuda")]
                    {
                        use rsi_runner::self_repair::{
                            build_task_a_repair_pool, collect_self_repair_static_texts,
                            load_excluded_normalized_parents,
                        };
                        let fallback_dir = gpu.bundle_dir.as_deref().unwrap_or(root.as_path());
                        let need_two_phase = gpu.qwen3_dir.is_some()
                            && gpu.rwkv7_dir.is_some()
                            && cache_sqlite.is_some();
                        if need_two_phase {
                            let forbidden = load_excluded_normalized_parents(
                                exclusions_json.as_deref(),
                                &extra_exclusion_manifest,
                            )?;
                            let entries =
                                build_task_a_repair_pool(task_a_seed, task_a_episodes, &forbidden)?;
                            let texts = collect_self_repair_static_texts(&entries)?;
                            let mut enc = build_cuda_backend(
                                &gpu,
                                fallback_dir,
                                cache_sqlite.as_deref(),
                                None,
                                None,
                                false,
                                true,
                            )?;
                            let _ = rsi_runner::backend::ScoringBackend::encode_texts(
                                &mut enc, &texts,
                            )?;
                        }
                        let backend = build_cuda_backend(
                            &gpu,
                            fallback_dir,
                            cache_sqlite.as_deref(),
                            None,
                            None,
                            true,
                            gpu.qwen3_dir.is_some() && !need_two_phase,
                        )?;
                        repair_damaged_residual(backend, &repair_cfg)?
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = (cache_sqlite, repair_cfg);
                        bail!(
                            "--cuda requested but `rsi-run` was compiled without `--features cuda`"
                        );
                    }
                } else {
                    let proj_dir = gpu.bundle_dir.as_deref().map(|b| {
                        if b.join("policy").join("projection.safetensors").is_file() {
                            b.join("policy")
                        } else {
                            b.to_path_buf()
                        }
                    });
                    let backend = CachedFixtureBackend::new(
                        proj_dir.as_deref(),
                        cache_sqlite.as_deref(),
                        None,
                        None,
                        256,
                        2048,
                    )?;
                    repair_damaged_residual(backend, &repair_cfg)?
                };
                println!("{}", serde_json::to_string_pretty(&sel)?);
            }
            SelfRepairCmd::CloseoutExceeded {
                events,
                round_id,
                round_number,
                parent_sha256,
                elapsed_seconds,
                budget_seconds,
                notes,
            } => {
                let res = rsi_runner::self_repair::closeout_self_repair_budget_exceeded(
                    &events,
                    &round_id,
                    round_number,
                    &parent_sha256,
                    elapsed_seconds,
                    budget_seconds,
                    &notes,
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
        },
        Cmd::WeightSurgery(args) => {
            if !args.enable_experiment {
                println!("{}", serde_json::to_string_pretty(&disabled_report())?);
                return Ok(());
            }
            let root = args
                .root
                .clone()
                .ok_or_else(|| anyhow::anyhow!("--root is required with --enable-experiment"))?;
            if let Some(ref bdir) = args.gpu.bundle_dir {
                for rel in [
                    "context_residual.safetensors",
                    "policy/context_residual.safetensors",
                ] {
                    if bdir.join(rel).exists() {
                        bail!(
                            "weight-surgery refusal: --bundle-dir {} contains {} (W_0 must be the residual-free campaign root bundle)",
                            bdir.display(),
                            rel
                        );
                    }
                }
            }
            let alphas: Vec<f64> = match args.alphas.as_deref() {
                Some(csv) => csv
                    .split(',')
                    .map(|t| t.trim().parse::<f64>())
                    .collect::<std::result::Result<_, _>>()?,
                None => rsi_runner::weight_surgery::DEFAULT_WS_ALPHAS.to_vec(),
            };
            let cfg = WeightSurgeryConfig {
                enabled: true,
                root: root.clone(),
                seed: args.seed,
                train_episodes: args.train_episodes,
                probe_episodes: args.probe_episodes,
                exclusions_json: args.exclusions_json.clone(),
                max_branch_decs_per_ep: args.max_branch_decs_per_ep,
                rust_parity_defer: args.rust_parity_defer,
                sft_rank: args.sft_rank,
                rl_rank: args.rl_rank,
                sft_ridge_lambda: args.sft_ridge_lambda,
                rl_ridge_lambda: args.rl_ridge_lambda,
                rl_task_b_ridge_lambda: args.rl_task_b_ridge_lambda,
                alphas,
                random_control_seed: args.random_control_seed,
                episode_eval: !args.no_episode_eval,
                budget_seconds: args.budget_seconds,
                ..WeightSurgeryConfig::default()
            };
            let gpu = &args.gpu;
            let report = if gpu.wants_cuda() {
                #[cfg(feature = "cuda")]
                {
                    use rsi_runner::self_repair::{
                        build_task_a_repair_pool, collect_self_repair_static_texts,
                        load_excluded_normalized_parents,
                    };
                    let fallback_dir = gpu.bundle_dir.as_deref().unwrap_or(root.as_path());
                    let need_two_phase = gpu.qwen3_dir.is_some()
                        && gpu.rwkv7_dir.is_some()
                        && args.cache_sqlite.is_some();
                    if need_two_phase {
                        // Phase 1: pre-embed every static candidate text with Qwen3-8B into the
                        // action cache, then free Qwen3 before loading RWKV-7 for state features.
                        let forbidden =
                            load_excluded_normalized_parents(args.exclusions_json.as_deref(), &[])?;
                        let entries = build_task_a_repair_pool(
                            args.seed,
                            args.train_episodes + args.probe_episodes,
                            &forbidden,
                        )?;
                        let texts = collect_self_repair_static_texts(&entries)?;
                        let mut enc = build_cuda_backend(
                            gpu,
                            fallback_dir,
                            args.cache_sqlite.as_deref(),
                            None,
                            None,
                            false,
                            true,
                        )?;
                        let _ =
                            rsi_runner::backend::ScoringBackend::encode_texts(&mut enc, &texts)?;
                    }
                    let backend = build_cuda_backend(
                        gpu,
                        fallback_dir,
                        args.cache_sqlite.as_deref(),
                        None,
                        None,
                        true,
                        gpu.qwen3_dir.is_some() && !need_two_phase,
                    )?;
                    run_weight_surgery(backend, &cfg)?
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = cfg;
                    bail!("--cuda requested but `rsi-run` was compiled without `--features cuda`");
                }
            } else {
                let proj_dir = gpu.bundle_dir.as_deref().map(|b| {
                    if b.join("policy").join("projection.safetensors").is_file() {
                        b.join("policy")
                    } else {
                        b.to_path_buf()
                    }
                });
                let backend = CachedFixtureBackend::new(
                    proj_dir.as_deref(),
                    args.cache_sqlite.as_deref(),
                    None,
                    None,
                    256,
                    2048,
                )?;
                run_weight_surgery(backend, &cfg)?
            };
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::EatSwarm(args) => {
            if !args.enable_experiment {
                println!("{}", serde_json::to_string_pretty(&eat_disabled_report())?);
                return Ok(());
            }
            let root = args
                .root
                .clone()
                .ok_or_else(|| anyhow::anyhow!("--root is required with --enable-experiment"))?;
            let cfg = EatSwarmConfig {
                enabled: true,
                root,
                seed: args.seed,
                rounds: args.rounds,
                evals_per_round: args.evals_per_round,
                tokens_per_round: args.tokens_per_round,
                bench_iters: args.bench_iters,
                warmup_iters: args.warmup_iters,
                require_cuda: args.require_cuda,
                cpu_only: args.cpu_only,
            };
            let report = run_eat_swarm(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LoopedWsp(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&looped_wsp_disabled_report())?
                );
                return Ok(());
            }
            let root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from("runs/looped-wsp/20261126-rsi-179-looped-wsp"));
            let cfg = LoopedWspConfig {
                enabled: true,
                root,
                upstream_dir: args.upstream_dir,
                seed: args.seed,
                wall_budget_per_size_sec: args.wall_budget_per_size_sec,
            };
            let report = run_looped_wsp(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::SkillCache(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&skill_cache_disabled_report())?
                );
                return Ok(());
            }
            let root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from("runs/skill-cache/20261126-rsi-169-skill-cache"));
            let cfg = SkillCacheConfig {
                enabled: true,
                root,
                qwen3_dir: args.qwen3_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                tasks_per_split: args.tasks_per_split,
                max_new_tokens: args.max_new_tokens,
            };
            let report = run_skill_cache(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::AutonomousLoop(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&autonomous_loop_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from("runs/autonomous-loop/20261127-wave-q-walls34"));
            let cfg = AutonomousLoopConfig {
                enabled: true,
                run_root,
                qwen3_dir: args.qwen3_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                hidden_skill_tasks_per_split: args.hidden_skill_tasks_per_split,
                dev_skill_tasks_per_split: args.dev_skill_tasks_per_split,
                hidden_length_tasks_per_size: args.hidden_length_tasks_per_size,
                max_evals_per_gen: args.max_evals_per_gen,
                max_new_tokens: args.max_new_tokens,
                eval_intermediate_gens_on_hidden: args.eval_intermediate_gens_on_hidden,
            };
            let report = run_autonomous_loop(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::BehaviorTree(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&behavior_tree_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args.root.clone().unwrap_or_else(|| {
                PathBuf::from("runs/behavior-tree/20261127-rsi-174-behavior-tree")
            });
            let cfg = BehaviorTreeConfig {
                enabled: true,
                run_root,
                qwen3_dir: args.qwen3_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                dev_episodes: args.dev_episodes,
                hidden_in_dist: args.hidden_in_dist,
                hidden_compositional: args.hidden_compositional,
                hidden_adversarial: args.hidden_adversarial,
                max_new_tokens: args.max_new_tokens,
            };
            let report = run_behavior_tree(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::RwkvWalls(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rwkv_walls_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from("runs/rwkv-walls/20261127-wave-s-rwkv7-walls"));
            let cfg = RwkvWallsConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                hidden_skill_tasks_per_split: args.hidden_skill_tasks_per_split,
                dev_skill_tasks_per_split: args.dev_skill_tasks_per_split,
                hidden_length_tasks_per_size: args.hidden_length_tasks_per_size,
                max_evals_per_gen: args.max_evals_per_gen,
                max_new_tokens: args.max_new_tokens,
                wall1_instances_per_size: args.wall1_instances_per_size,
            };
            let report = run_rwkv_walls(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::RwkvWallsLockbox(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rwkv_walls_lockbox_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args.root.clone().unwrap_or_else(|| {
                PathBuf::from("runs/rwkv-walls-lockbox/20261127-wave-t-lockbox-v1")
            });
            let cfg = RwkvWallsLockboxConfig {
                enabled: true,
                run_root,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                attempt_id: args.attempt_id,
                max_new_tokens: args.max_new_tokens,
            };
            let report = run_rwkv_walls_lockbox(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::SkillInduction(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&skill_induction_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from("runs/skill-induction/20261127-wave-u-induction"));
            let cfg = SkillInductionConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                dev_per_family: args.dev_per_family,
                hidden_per_family: args.hidden_per_family,
                max_new_tokens: args.max_new_tokens,
            };
            let report = run_skill_induction(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::TtsSynthesis(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&tts_synthesis_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from("runs/tts-synthesis/20261127-wave-v-tts"));
            let cfg = TtsSynthesisConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                tasks_per_family: args.tasks_per_family,
                adv_per_family: args.adv_per_family,
                max_candidates: args.max_candidates,
                max_new_tokens: args.max_new_tokens,
            };
            let report = run_tts_synthesis(&cfg)?;
            if let Some(ref out) = args.out {
                rsi_runner::skill_cache::assert_writable_skill_cache_dir(out, "tts_synthesis_out")?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::TtsGen5Lockbox(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&tts_gen5_lockbox_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_TTS_GEN5_LOCKBOX_ROOT));
            let cfg = TtsGen5LockboxConfig {
                enabled: true,
                run_root,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                attempt_id: args.attempt_id,
                max_candidates: args.max_candidates,
                max_new_tokens: args.max_new_tokens,
            };
            let report = run_tts_gen5_lockbox(&cfg)?;
            if let Some(ref out) = args.out {
                rsi_runner::autonomous_loop::assert_writable_autonomous_loop_dir(
                    out,
                    "tts_gen5_lockbox_out",
                )?;
                rsi_runner::skill_cache::assert_writable_skill_cache_dir(
                    out,
                    "tts_gen5_lockbox_out",
                )?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::CrossModelLockbox(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&cross_model_lockbox_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_CROSS_MODEL_RUN_ROOT));
            if let Some(ref out) = args.out {
                assert_writable_cross_model_out_path(out, "cross_model_lockbox_out")?;
            }
            let cfg = CrossModelLockboxConfig {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out.clone(),
                llama_url: args.llama_url,
                qwen3_dir: args.qwen3_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                attempt_id: args.attempt_id,
                max_new_tokens: args.max_new_tokens,
                max_rounds: args.max_rounds,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                inkling_parallel_slots: args.inkling_parallel_slots,
                qwen3_batch_size: args.qwen3_batch_size,
                envlab_commit: args.envlab_commit,
                rsilab_commit: args.rsilab_commit,
                qwen3_model_sha256: args.qwen3_model_sha256,
                ..CrossModelLockboxConfig::default()
            };
            let report = run_cross_model_lockbox(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::SpecCanonLockbox(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&spec_canon_lockbox_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_SPEC_CANON_RUN_ROOT));
            if let Some(ref out) = args.out {
                assert_writable_cross_model_out_path(out, "spec_canon_lockbox_out")?;
            }
            let cfg = SpecCanonLockboxConfig {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out.clone(),
                llama_url: args.llama_url,
                qwen3_dir: args.qwen3_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                attempt_id: args.attempt_id,
                max_new_tokens: args.max_new_tokens,
                spec_max_new_tokens: args.spec_max_new_tokens,
                max_rounds: args.max_rounds,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                inkling_parallel_slots: args.inkling_parallel_slots,
                qwen3_batch_size: args.qwen3_batch_size,
                envlab_commit: args.envlab_commit,
                rsilab_commit: args.rsilab_commit,
                qwen3_model_sha256: args.qwen3_model_sha256,
                ..SpecCanonLockboxConfig::default()
            };
            let report = run_spec_canon_lockbox(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::EgglogEquivLockbox(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&egglog_equiv_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_EGGLOG_EQUIV_RUN_ROOT));
            if let Some(ref out) = args.out {
                assert_writable_cross_model_out_path(out, "egglog_equiv_lockbox_out")?;
            }
            let cfg = EgglogEquivLockboxConfig {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out.clone(),
                llama_url: args.llama_url,
                qwen3_dir: args.qwen3_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                attempt_id: args.attempt_id,
                max_new_tokens: args.max_new_tokens,
                max_rounds: args.max_rounds,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                inkling_parallel_slots: args.inkling_parallel_slots,
                qwen3_batch_size: args.qwen3_batch_size,
                envlab_commit: args.envlab_commit,
                rsilab_commit: args.rsilab_commit,
                qwen3_model_sha256: args.qwen3_model_sha256,
                ..EgglogEquivLockboxConfig::default()
            };
            let report = run_egglog_equiv_lockbox(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::EgglogEquivV2(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&egglog_equiv_v2_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_E4_RUN_ROOT));
            if let Some(ref out) = args.out {
                assert_writable_cross_model_out_path(out, "egglog_equiv_v2_out")?;
            }
            let cfg = EgglogEquivV2Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out.clone(),
                llama_url: args.llama_url,
                qwen3_dir: args.qwen3_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                attempt_id: args.attempt_id,
                nothink_max_new_tokens: args.nothink_max_new_tokens,
                inkling_thinking_max_new_tokens: args.inkling_thinking_max_new_tokens,
                inkling_thinking_effort: args.inkling_thinking_effort,
                max_rounds: args.max_rounds,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                inkling_parallel_slots: args.inkling_parallel_slots,
                qwen3_batch_size: args.qwen3_batch_size,
                envlab_commit: args.envlab_commit,
                rsilab_commit: args.rsilab_commit,
                qwen3_model_sha256: args.qwen3_model_sha256,
                ..EgglogEquivV2Config::default()
            };
            let report = run_egglog_equiv_v2(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::EgglogEquivV3(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&egglog_equiv_v3_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_E4B_RUN_ROOT));
            if let Some(ref out) = args.out {
                assert_writable_cross_model_out_path(out, "egglog_equiv_v3_out")?;
            }
            let cfg = EgglogEquivV3Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out.clone(),
                llama_url: args.llama_url,
                qwen3_dir: args.qwen3_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                attempt_id: args.attempt_id,
                nothink_max_new_tokens: args.nothink_max_new_tokens,
                stage1_think_max_tokens: args.stage1_think_max_tokens,
                stage2_code_max_tokens: args.stage2_code_max_tokens,
                thinking_effort_level: args.thinking_effort_level,
                max_rounds: args.max_rounds,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                inkling_parallel_slots: args.inkling_parallel_slots,
                qwen3_batch_size: args.qwen3_batch_size,
                envlab_commit: args.envlab_commit,
                rsilab_commit: args.rsilab_commit,
                qwen3_model_sha256: args.qwen3_model_sha256,
                ..EgglogEquivV3Config::default()
            };
            let report = run_egglog_equiv_v3(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::EgglogEquivV4(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&egglog_equiv_v4_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_E5_RUN_ROOT));
            if let Some(ref out) = args.out {
                assert_writable_cross_model_out_path(out, "egglog_equiv_v4_out")?;
            }
            let cfg = EgglogEquivV4Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out.clone(),
                llama_url: args.llama_url,
                qwen3_dir: args.qwen3_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                attempt_id: args.attempt_id,
                nothink_max_new_tokens: args.nothink_max_new_tokens,
                stage1_think_max_tokens: args.stage1_think_max_tokens,
                stage2_code_max_tokens: args.stage2_code_max_tokens,
                thinking_effort_level: args.thinking_effort_level,
                max_rounds: args.max_rounds,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                inkling_parallel_slots: args.inkling_parallel_slots,
                qwen3_batch_size: args.qwen3_batch_size,
                envlab_commit: args.envlab_commit,
                rsilab_commit: args.rsilab_commit,
                qwen3_model_sha256: args.qwen3_model_sha256,
                ..EgglogEquivV4Config::default()
            };
            let report = run_egglog_equiv_v4(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::HardFrontierBench(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&hard_frontier_bench_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_H1_RUN_ROOT));
            assert_writable_h1_path(&run_root, "h1_run_root")?;
            if let Some(ref out) = args.out {
                assert_writable_h1_path(out, "h1_results_out")?;
            }
            let cfg = HardFrontierBenchConfig {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                full_humaneval_plus: args.full_humaneval_plus,
                run_root,
                results_out: args.out.clone(),
                dataset_dir: args.dataset_dir,
                manifest_path: args.manifest_path,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                llama_url: args.llama_url,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                max_new_tokens: args.max_new_tokens,
                rwkv7_max_new_tokens: args.rwkv7_max_new_tokens,
                inkling_parallel_slots: args.inkling_parallel_slots,
                qwen3_batch_size: args.qwen3_batch_size,
                diff_fuzz_probes: args.diff_fuzz_probes,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                python_bin: args.python_bin,
                rustc_bin: args.rustc_bin,
                rsilab_commit: args.rsilab_commit,
                ..HardFrontierBenchConfig::default()
            };
            let report = run_hard_frontier_bench(&cfg)?;
            if args.pre_gpu_only
                && let Some(ref out) = args.out
            {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::DeepWeightShootout(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&deep_weight_shootout_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_w1_evidence_path(&args.out, "wave_w1_results_out")?;
            let cfg = DeepWeightShootoutConfig {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                dataset_dir: args.dataset_dir,
                manifest_path: args.manifest_path,
                rwkv7_dir: args.rwkv7_dir,
                results_out: args.out.clone(),
                best_checkpoint_dir: args.best_checkpoint_dir,
                require_cuda: args.require_cuda,
                max_new_tokens: args.max_new_tokens,
                rwkv7_batch_size: args.rwkv7_batch_size,
                lora_rank: args.lora_rank,
                lora_alpha: args.lora_alpha,
                lora_lr: args.lora_lr,
                lora_min_lr: args.lora_min_lr,
                lora_max_steps: args.lora_max_steps,
                lora_grad_accum: args.lora_grad_accum,
                max_train_seq_len: args.max_train_seq_len,
                anchor_rank_c: args.anchor_rank_c,
                anchor_rank_ffn: args.anchor_rank_ffn,
                cumulative_gpu_cap_secs: args.cumulative_gpu_cap_secs,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                python_bin: args.python_bin,
                rustc_bin: args.rustc_bin,
                rsilab_commit: args.rsilab_commit,
                seed: args.seed,
            };
            let report = run_deep_weight_shootout(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WeightEditKillswitchW2(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&weight_edit_killswitch_w2_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_w2_evidence_path(&args.out, "wave_w2_results_out")?;
            let cfg = WeightEditKillswitchW2Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                rwkv7_dir: args.rwkv7_dir,
                out_path: args.out.clone(),
                require_cuda: args.require_cuda,
                max_new_tokens: args.max_new_tokens,
                batch_size: args.batch_size,
                lora_rank: args.lora_rank,
                lora_alpha: args.lora_alpha,
                lora_lr: args.lora_lr,
                lora_min_lr: args.lora_min_lr,
                lora_max_steps: args.lora_max_steps,
                lora_grad_accum: args.lora_grad_accum,
                max_train_seq_len: args.max_train_seq_len,
                anchor_rank_c: args.anchor_rank_c,
                anchor_rank_ffn: args.anchor_rank_ffn,
                anchor_svd_rows: args.anchor_svd_rows,
                cumulative_gpu_cap_secs: args.cumulative_gpu_cap_secs,
                rsilab_commit: args.rsilab_commit,
                seed: args.seed,
            };
            let report = run_weight_edit_killswitch_w2(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::PnullOofStressW3(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&pnull_oof_stress_w3_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_w3_evidence_path(&args.out, "wave_w3_results_out")?;
            let cfg = PnullOofStressW3Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                base_oof_check_only: args.base_oof_check_only,
                rwkv7_dir: args.rwkv7_dir,
                noble_corpus_json: args
                    .noble_corpus_json
                    .unwrap_or_else(default_w3_noble_corpus_path),
                out_path: args.out.clone(),
                require_cuda: args.require_cuda,
                num_seeds: args.num_seeds,
                base_seed: args.base_seed,
                batch_size: args.batch_size,
                oof_batch_size: args.oof_batch_size,
                lora_rank: args.lora_rank,
                lora_alpha: args.lora_alpha,
                lora_lr: args.lora_lr,
                lora_min_lr: args.lora_min_lr,
                lora_steps: args.lora_steps,
                lora_grad_accum: args.lora_grad_accum,
                max_train_seq_len: args.max_train_seq_len,
                anchor_rank_c: args.anchor_rank_c,
                anchor_rank_ffn: args.anchor_rank_ffn,
                anchor_svd_rows: args.anchor_svd_rows,
                cumulative_gpu_cap_secs: args.cumulative_gpu_cap_secs,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_pnull_oof_stress_w3(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::PnullSeqPcaW4(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&pnull_seq_pca_w4_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_w4_evidence_path(&args.out, "wave_w4_results_out")?;
            let cfg = PnullSeqPcaW4Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                rwkv7_dir: args.rwkv7_dir,
                out_path: args.out.clone(),
                require_cuda: args.require_cuda,
                num_seeds: args.num_seeds,
                base_seed: args.base_seed,
                layer_start: args.layer_start,
                batch_size: args.batch_size,
                oof_batch_size: args.oof_batch_size,
                lora_rank: args.lora_rank,
                lora_alpha: args.lora_alpha,
                lora_steps: args.lora_steps,
                lora_grad_accum: args.lora_grad_accum,
                max_train_seq_len: args.max_train_seq_len,
                anchor_rank_c: args.anchor_rank_c,
                anchor_rank_ffn: args.anchor_rank_ffn,
                anchor_svd_rows: args.anchor_svd_rows,
                cumulative_gpu_cap_secs: args.cumulative_gpu_cap_secs,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_pnull_seq_pca_w4(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::Qwen3CompoundingA1(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&qwen3_compounding_a1_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_a1_evidence_path(&args.out, "wave_a1_results_out")?;
            let cfg = Qwen3CompoundingA1Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                dataset_dir: args.dataset_dir,
                manifest_path: args.manifest_path,
                qwen3_dir: args.qwen3_dir,
                results_out: args.out.clone(),
                require_cuda: args.require_cuda,
                h1_max_new_tokens: args.h1_max_new_tokens,
                forge_max_new_tokens: args.forge_max_new_tokens,
                qwen3_batch_size: args.qwen3_batch_size,
                forge_half_size: args.forge_half_size,
                lora_rank: args.lora_rank,
                lora_alpha: args.lora_alpha,
                lora_lr: args.lora_lr,
                lora_min_lr: args.lora_min_lr,
                lora_gen1_steps: args.lora_gen1_steps,
                lora_gen2_steps: args.lora_gen2_steps,
                lora_grad_accum: args.lora_grad_accum,
                max_train_seq_len: args.max_train_seq_len,
                anchor_rank_d: args.anchor_rank_d,
                anchor_rank_inter: args.anchor_rank_inter,
                max_vjp_tokens: args.max_vjp_tokens,
                cumulative_gpu_cap_secs: args.cumulative_gpu_cap_secs,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                python_bin: args.python_bin,
                rustc_bin: args.rustc_bin,
                rsilab_commit: args.rsilab_commit,
                seed: args.seed,
            };
            let report = run_qwen3_compounding_a1(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::Qwen3CompoundingA2(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&qwen3_compounding_a2_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_a2_evidence_path(&args.out, "wave_a2_results_out")?;
            let cfg = Qwen3CompoundingA2Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                dataset_dir: args.dataset_dir,
                manifest_path: args.manifest_path,
                qwen3_dir: args.qwen3_dir,
                results_out: args.out.clone(),
                require_cuda: args.require_cuda,
                h1_max_new_tokens: args.h1_max_new_tokens,
                forge_max_new_tokens: args.forge_max_new_tokens,
                qwen3_batch_size: args.qwen3_batch_size,
                lora_rank: args.lora_rank,
                lora_alpha: args.lora_alpha,
                lora_lr: args.lora_lr,
                lora_min_lr: args.lora_min_lr,
                lora_gen1_steps: args.lora_gen1_steps,
                lora_gen2_steps: args.lora_gen2_steps,
                lora_grad_accum: args.lora_grad_accum,
                max_train_seq_len: args.max_train_seq_len,
                anchor_rank_d: args.anchor_rank_d,
                anchor_rank_inter: args.anchor_rank_inter,
                max_vjp_tokens: args.max_vjp_tokens,
                cumulative_gpu_cap_secs: args.cumulative_gpu_cap_secs,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                python_bin: args.python_bin,
                rustc_bin: args.rustc_bin,
                rsilab_commit: args.rsilab_commit,
                seed: args.seed,
            };
            let report = run_qwen3_compounding_a2(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::HardFrontierRsi(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&hard_frontier_rsi_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args.root.clone().unwrap_or_else(|| {
                if args.track_h2b_only {
                    PathBuf::from(DEFAULT_H2B_RUN_ROOT)
                } else {
                    PathBuf::from(DEFAULT_H2_RUN_ROOT)
                }
            });
            assert_writable_h1_path(&run_root, "h2_run_root")?;
            if let Some(ref out) = args.out {
                assert_writable_h1_path(out, "h2_results_out")?;
            }
            let cfg = HardFrontierRsiConfig {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                skip_track_b: args.skip_track_b,
                track_h2b_only: args.track_h2b_only,
                run_root,
                results_out: args.out.clone(),
                dataset_dir: args.dataset_dir,
                manifest_path: args.manifest_path,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                llama_url: args.llama_url,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                max_new_tokens: args.max_new_tokens,
                rwkv7_max_new_tokens: args.rwkv7_max_new_tokens,
                rwkv7_batch_size: args.rwkv7_batch_size,
                inkling_parallel_slots: args.inkling_parallel_slots,
                qwen3_batch_size: args.qwen3_batch_size,
                diff_fuzz_probes: args.diff_fuzz_probes,
                max_repair_rounds: args.max_repair_rounds,
                expert_hidden_dim: args.expert_hidden_dim,
                lm_head_rounds: args.lm_head_rounds,
                seed: args.seed,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                cumulative_gpu_cap_secs: args.cumulative_gpu_cap_secs,
                track_b_gpu_budget_secs: args.track_b_gpu_budget_secs,
                python_bin: args.python_bin,
                rustc_bin: args.rustc_bin,
                rsilab_commit: args.rsilab_commit,
                ..HardFrontierRsiConfig::default()
            };
            let report = run_hard_frontier_rsi(&cfg)?;
            if args.pre_gpu_only
                && let Some(ref out) = args.out
            {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::HardFrontierV3(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&hard_frontier_v3_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_H3_RUN_ROOT));
            assert_writable_h1_path(&run_root, "h3_run_root")?;
            if let Some(ref out) = args.out {
                assert_writable_h1_path(out, "h3_results_out")?;
            }
            let cfg = HardFrontierV3Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out.clone(),
                dataset_dir: args.dataset_dir,
                manifest_path: args.manifest_path,
                qwen3_dir: args.qwen3_dir,
                llama_url: args.llama_url,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                track_a_max_new_tokens: args.track_a_max_new_tokens,
                track_b_max_new_tokens: args.track_b_max_new_tokens,
                think_stage1_max_tokens: args.think_stage1_max_tokens,
                think_stage2_max_tokens: args.think_stage2_max_tokens,
                think_effort_level: args.think_effort_level,
                inkling_parallel_slots: args.inkling_parallel_slots,
                qwen3_track_a_batch_size: args.qwen3_track_a_batch_size,
                qwen3_track_b_batch_size: args.qwen3_track_b_batch_size,
                diff_fuzz_probes: args.diff_fuzz_probes,
                track_a_repair_max_tasks: args.track_a_repair_max_tasks,
                track_b_repair_max_tasks: args.track_b_repair_max_tasks,
                cpu_eval_workers: args.cpu_eval_workers,
                seed: args.seed,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                cumulative_gpu_cap_secs: args.cumulative_gpu_cap_secs,
                track_a_gpu_cap_secs: args.track_a_gpu_cap_secs,
                python_bin: args.python_bin,
                rustc_bin: args.rustc_bin,
                rsilab_commit: args.rsilab_commit,
                ..HardFrontierV3Config::default()
            };
            let report = run_hard_frontier_v3(&cfg)?;
            if args.pre_gpu_only
                && let Some(ref out) = args.out
            {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LispComposition(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&lisp_composition_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_LISP_COMPOSITION_ROOT));
            let cfg = LispCompositionConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                stage1_per_family: args.stage1_per_family,
                stage2_per_family: args.stage2_per_family,
                adv_per_schema: args.adv_per_schema,
                max_candidates: args.max_candidates,
                max_new_tokens: args.max_new_tokens,
            };
            let report = run_lisp_composition(&cfg)?;
            if let Some(ref out) = args.out {
                rsi_runner::autonomous_loop::assert_writable_autonomous_loop_dir(
                    out,
                    "lisp_composition_out",
                )?;
                rsi_runner::skill_cache::assert_writable_skill_cache_dir(
                    out,
                    "lisp_composition_out",
                )?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleLangBench(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_lang_bench_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_N1_RUN_ROOT));
            let cfg = NobleLangBenchConfig {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                inkling_url: args.inkling_url,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                stage1_per_family: args.stage1_per_family,
                stage2_per_family: args.stage2_per_family,
                adv_per_schema: args.adv_per_schema,
                track2_per_family: args.track2_per_family,
                max_candidates: args.max_candidates,
                max_new_tokens: args.max_new_tokens,
                track2_max_new_tokens: args.track2_max_new_tokens,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                bench_iters: args.bench_iters,
                noble_commit: args.noble_commit,
                compiler_lab_commit: args.compiler_lab_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_lang_bench(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleSleepLower(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_sleep_lower_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_N2_RUN_ROOT));
            let cfg = NobleSleepLowerConfig {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                dev_seed: args.dev_seed,
                stage1_per_family: args.stage1_per_family,
                stage2_per_family: args.stage2_per_family,
                adv_per_schema: args.adv_per_schema,
                track2_per_family: args.track2_per_family,
                dev_per_family: args.dev_per_family,
                max_candidates: args.max_candidates,
                max_new_tokens: args.max_new_tokens,
                track2_max_new_tokens: args.track2_max_new_tokens,
                expert_hidden_dim: args.expert_hidden_dim,
                lm_head_rounds: args.lm_head_rounds,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                compiler_lab_commit: args.compiler_lab_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_sleep_lower(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleEgglogCert(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_egglog_cert_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_N3_RUN_ROOT));
            assert_writable_n3_path(&run_root, "n3_run_root")?;
            if let Some(ref out) = args.out {
                assert_writable_n3_path(out, "n3_results_out")?;
            }
            let cfg = NobleEgglogCertConfig {
                enabled: true,
                run_root,
                results_out: args.out,
                noble_egglog_worker: args.noble_egglog_worker,
                seed: args.seed,
                diff_vectors: args.diff_vectors,
                bench_iters: args.bench_iters,
                max_iterations: args.max_iterations,
                max_enodes: args.max_enodes,
                max_steps: args.max_steps,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_egglog_cert(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::GodelCorpusC2(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&godel_corpus_c2_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_c2_evidence_path(&args.out, "c2_evidence_out")?;
            let cfg = GodelCorpusC2Config {
                enabled: true,
                evidence_out: args.out,
                noble_egglog_worker: args.noble_egglog_worker,
                seed: args.seed,
                swarm_agents: args.swarm_agents,
                emissions_per_agent: args.emissions_per_agent,
                diff_vectors: args.diff_vectors,
                max_iterations: args.max_iterations,
                max_enodes: args.max_enodes,
                max_steps: args.max_steps,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
                cuda_kernel_rev: args.cuda_kernel_rev,
            };
            let report = run_godel_corpus_c2(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleRwkvSelfhostS4(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_rwkv_selfhost_s4_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_s4_evidence_path(&args.out, "s4_evidence_out")?;
            let cfg = NobleRwkvSelfhostS4Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                require_cuda: args.require_cuda,
                out_path: args.out,
                noble_stepper_bin: args.noble_stepper_bin,
                noble_gpu_lower_bin: args.noble_gpu_lower_bin,
                libllvm_path: args.libllvm_path,
                rwkv7_dir: args.rwkv7_dir,
                seed: args.seed,
                bench_iters: args.bench_iters,
                live_decode_steps: args.live_decode_steps,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_rwkv_selfhost_s4(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleRwkv1b5SelfhostS5(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_rwkv1b5_selfhost_s5_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_s5_evidence_path(&args.out, "s5_evidence_out")?;
            let cfg = NobleRwkv1b5SelfhostS5Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                require_cuda: args.require_cuda,
                out_path: args.out,
                noble_stepper_bin: args.noble_stepper_bin,
                noble_gpu_lower_bin: args.noble_gpu_lower_bin,
                libllvm_path: args.libllvm_path,
                rwkv7_dir: args.rwkv7_dir,
                seed: args.seed,
                decode_steps: args.decode_steps,
                bench_steps: args.bench_steps,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_rwkv1b5_selfhost_s5(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleRwkv1b5QualifyS6(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_rwkv1b5_qualify_s6_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_s6_evidence_path(&args.out, "s6_evidence_out")?;
            let cfg = NobleRwkv1b5QualifyS6Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                require_cuda: args.require_cuda,
                out_path: args.out,
                noble_stepper_bin: args.noble_stepper_bin,
                noble_gpu_lower_bin: args.noble_gpu_lower_bin,
                libllvm_path: args.libllvm_path,
                rwkv7_dir: args.rwkv7_dir,
                seed: args.seed,
                bench_repeats: args.bench_repeats,
                bench_steps: args.bench_steps,
                drift_steps: args.drift_steps,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_rwkv1b5_qualify_s6(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::Rwkv7bStateforkPccS7(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&rwkv7b_statefork_pcc_s7_disabled_report())?
                );
                return Ok(());
            }
            assert_writable_s7_evidence_path(&args.out, "s7_evidence_out")?;
            let cfg = Rwkv7bStateforkPccS7Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                require_cuda: args.require_cuda,
                out_path: args.out,
                noble_gpu_lower_bin: args.noble_gpu_lower_bin,
                hw46_corpus_path: args.hw46_corpus_path,
                proof_dir: args.proof_dir,
                libllvm_path: args.libllvm_path,
                rwkv7_7b2_dir: args.rwkv7_7b2_dir,
                qwen3_8b_dir: args.qwen3_8b_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                seed: args.seed,
                task_count: args.task_count,
                fork_branches: args.fork_branches,
                max_cegis_rounds: args.max_cegis_rounds,
                rwkv_max_new_tokens: args.rwkv_max_new_tokens,
                qwen_think_cap: args.qwen_think_cap,
                qwen_code_max_tokens: args.qwen_code_max_tokens,
                qwen_batch_size: args.qwen_batch_size,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_rwkv7b_statefork_pcc_s7(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleWakeSleepC1(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_wake_sleep_c1_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_C1_RUN_ROOT));
            assert_writable_c1_path(&run_root, "c1_run_root")?;
            if let Some(ref out) = args.out {
                assert_writable_c1_path(out, "c1_results_out")?;
            }
            let cfg = NobleWakeSleepC1Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out,
                rwkv7_dir: args.rwkv7_dir,
                noble_egglog_worker: args.noble_egglog_worker,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                bootstrap_size: args.bootstrap_size,
                dev_eval_size: args.dev_eval_size,
                forge_a_size: args.forge_a_size,
                forge_b_size: args.forge_b_size,
                lockbox_size: args.lockbox_size,
                expert_hidden_dim: args.expert_hidden_dim,
                lora_rank: args.lora_rank,
                gen0_lora_steps: args.gen0_lora_steps,
                sleep_lora_steps: args.sleep_lora_steps,
                max_new_tokens: args.max_new_tokens,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_wake_sleep_c1(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleWakeSleepC3(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_wake_sleep_c3_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_C3_RUN_ROOT));
            assert_writable_c3_path(&run_root, "c3_run_root")?;
            if let Some(ref out) = args.out {
                assert_writable_c3_path(out, "c3_results_out")?;
            }
            let cfg = NobleWakeSleepC3Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out,
                rwkv7_dir: args.rwkv7_dir,
                noble_stepper_bin: args.noble_stepper_bin,
                noble_codebase_bin: args.noble_codebase_bin,
                noble_gpu_lower_bin: args.noble_gpu_lower_bin,
                noble_egglog_worker: args.noble_egglog_worker,
                noble_workspace_ro: args.noble_workspace_ro,
                clang_loader: args.clang_loader,
                clang_lib_path: args.clang_lib_path,
                clang_bin: args.clang_bin,
                cc_bin: args.cc_bin,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                bootstrap_size: args.bootstrap_size,
                dev_eval_size: args.dev_eval_size,
                forge_a_size: args.forge_a_size,
                forge_b_size: args.forge_b_size,
                lockbox_size: args.lockbox_size,
                wake_batch_size: args.wake_batch_size,
                wake_passes: args.wake_passes,
                lora_rank: args.lora_rank,
                gen0_lora_steps: args.gen0_lora_steps,
                gen1_lora_steps: args.gen1_lora_steps,
                gen2_lora_steps: args.gen2_lora_steps,
                max_new_tokens: args.max_new_tokens,
                native_repeats: args.native_repeats,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_wake_sleep_c3(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleWakeSleepC4(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_wake_sleep_c4_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_C4_RUN_ROOT));
            assert_writable_c4_path(&run_root, "c4_run_root")?;
            if let Some(ref out) = args.out {
                assert_writable_c4_path(out, "c4_results_out")?;
            }
            let cfg = NobleWakeSleepC4Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out,
                rwkv7_dir: args.rwkv7_dir,
                noble_stepper_bin: args.noble_stepper_bin,
                noble_codebase_bin: args.noble_codebase_bin,
                noble_gpu_lower_bin: args.noble_gpu_lower_bin,
                noble_egglog_worker: args.noble_egglog_worker,
                noble_workspace_ro: args.noble_workspace_ro,
                clang_loader: args.clang_loader,
                clang_lib_path: args.clang_lib_path,
                clang_bin: args.clang_bin,
                cc_bin: args.cc_bin,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                bootstrap_size: args.bootstrap_size,
                dev_eval_size: args.dev_eval_size,
                forge_a_size: args.forge_a_size,
                forge_b_size: args.forge_b_size,
                lockbox_size: args.lockbox_size,
                wake_batch_size: args.wake_batch_size,
                wake_passes: args.wake_passes,
                lora_rank: args.lora_rank,
                gen0_lora_steps: args.gen0_lora_steps,
                gen1_lora_steps: args.gen1_lora_steps,
                gen2_lora_steps: args.gen2_lora_steps,
                max_new_tokens: args.max_new_tokens,
                native_repeats: args.native_repeats,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_wake_sleep_c4(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleWakeSleepC5(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_wake_sleep_c5_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_C5_RUN_ROOT));
            assert_writable_c5_path(&run_root, "c5_run_root")?;
            if let Some(ref out) = args.out {
                assert_writable_c5_path(out, "c5_results_out")?;
            }
            let cfg = NobleWakeSleepC5Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out,
                rwkv7_dir: args.rwkv7_dir,
                noble_stepper_bin: args.noble_stepper_bin,
                noble_codebase_bin: args.noble_codebase_bin,
                noble_gpu_lower_bin: args.noble_gpu_lower_bin,
                noble_egglog_worker: args.noble_egglog_worker,
                noble_workspace_ro: args.noble_workspace_ro,
                clang_loader: args.clang_loader,
                clang_lib_path: args.clang_lib_path,
                clang_bin: args.clang_bin,
                cc_bin: args.cc_bin,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                bootstrap_size: args.bootstrap_size,
                dev_eval_size: args.dev_eval_size,
                forge_a_size: args.forge_a_size,
                forge_b_size: args.forge_b_size,
                lockbox_size: args.lockbox_size,
                wake_batch_size: args.wake_batch_size,
                wake_passes: args.wake_passes,
                lora_rank: args.lora_rank,
                gen0_lora_steps: args.gen0_lora_steps,
                gen1_lora_steps: args.gen1_lora_steps,
                gen2_lora_steps: args.gen2_lora_steps,
                max_new_tokens: args.max_new_tokens,
                native_repeats: args.native_repeats,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_wake_sleep_c5(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleFlatLineageC6(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_flat_lineage_c6_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .unwrap_or_else(|| PathBuf::from(DEFAULT_C6_RUN_ROOT));
            assert_writable_c6_path(&run_root, "c6_run_root")?;
            if let Some(ref out) = args.out {
                assert_writable_c6_path(out, "c6_out")?;
            }
            let cfg = NobleFlatLineageC6Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out,
                rwkv7_dir: args.rwkv7_dir,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                noble_stepper_bin: args.noble_stepper_bin,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seeds: DEFAULT_C6_SEEDS.to_vec(),
                layer_start: args.layer_start,
                lora_rank: args.lora_rank,
                gen0_steps: args.gen0_steps,
                stage_steps: args.stage_steps,
                wake_batch_size: args.wake_batch_size,
                wake_passes: args.wake_passes,
                probe_wake_passes: args.probe_wake_passes,
                max_new_tokens: args.max_new_tokens,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
                envlab_seal_commit: args.envlab_seal_commit,
            };
            let report = run_noble_flat_lineage_c6(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::NobleDevFutilityC7(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&noble_dev_futility_c7_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .unwrap_or_else(|| PathBuf::from(DEFAULT_C7_RUN_ROOT));
            assert_writable_c7_path(&run_root, "c7_run_root")?;
            if let Some(ref out) = args.out {
                assert_writable_c7_path(out, "c7_out")?;
            }
            let n_seeds = args.num_seeds.clamp(1, DEFAULT_C7_SEEDS.len());
            let cfg = NobleDevFutilityC7Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                results_out: args.out,
                rwkv7_dir: args.rwkv7_dir,
                noble_stepper_bin: args.noble_stepper_bin,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seeds: DEFAULT_C7_SEEDS[..n_seeds].to_vec(),
                layer_start: args.layer_start,
                lora_rank: args.lora_rank,
                grad_accum: args.grad_accum,
                gen0_steps: args.gen0_steps,
                stage_steps: args.stage_steps,
                wake_batch_size: args.wake_batch_size,
                wake_passes: args.wake_passes,
                probe_wake_passes: args.probe_wake_passes,
                tier_wake_passes: args.tier_wake_passes,
                max_new_tokens: args.max_new_tokens,
                gpu_bail_cap_secs: args.gpu_bail_cap_secs,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_noble_dev_futility_c7(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentComms(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_comms_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_LATENT_COMMS_ROOT));
            assert_writable_latent_comms_dir(&run_root, "latent_comms_root")?;
            if let Some(ref out) = args.out {
                assert_writable_latent_comms_dir(out, "latent_comms_out")?;
            }
            let cfg = LatentCommsConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                dev_per_regime: args.dev_per_regime,
                eval_per_regime: args.eval_per_regime,
                text_comm_max_tokens: args.text_comm_max_tokens,
                answer_max_tokens: args.answer_max_tokens,
                wave_z2_drift_sub: args.wave_z2,
            };
            let report = run_latent_comms(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::EgglogSkills(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&egglog_skills_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_EGGLOG_SKILLS_ROOT));
            let cfg = EgglogSkillsConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                max_candidates: args.max_candidates,
                max_new_tokens: args.max_new_tokens,
                expert_hidden_dim: args.expert_hidden_dim,
            };
            let report = run_egglog_skills(&cfg)?;
            if let Some(ref out) = args.out {
                rsi_runner::autonomous_loop::assert_writable_autonomous_loop_dir(
                    out,
                    "egglog_skills_out",
                )?;
                rsi_runner::skill_cache::assert_writable_skill_cache_dir(out, "egglog_skills_out")?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::EgglogSkillsV2(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&egglog_skills_v2_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_EGGLOG_V2_ROOT));
            let cfg = EgglogSkillsV2Config {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                max_candidates: args.max_candidates,
                max_new_tokens: args.max_new_tokens,
                expert_hidden_dim: args.expert_hidden_dim,
            };
            let report = run_egglog_skills_v2(&cfg)?;
            if let Some(ref out) = args.out {
                rsi_runner::autonomous_loop::assert_writable_autonomous_loop_dir(
                    out,
                    "egglog_skills_v2_out",
                )?;
                rsi_runner::skill_cache::assert_writable_skill_cache_dir(
                    out,
                    "egglog_skills_v2_out",
                )?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::StackedEgglogRsi(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stacked_egglog_rsi_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_R1_ROOT));
            let cfg = StackedEgglogRsiConfig {
                enabled: true,
                run_root,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                attempt_id: args.attempt_id,
                seed: args.seed,
                max_candidates: args.max_candidates,
                dev_max_candidates: args.dev_max_candidates,
                max_new_tokens: args.max_new_tokens,
                qwen3_max_new_tokens: args.qwen3_max_new_tokens,
                expert_hidden_dim: args.expert_hidden_dim,
            };
            let report = run_stacked_egglog_rsi(&cfg)?;
            if let Some(ref out) = args.out {
                rsi_runner::autonomous_loop::assert_writable_autonomous_loop_dir(
                    out,
                    "stacked_egglog_rsi_out",
                )?;
                rsi_runner::skill_cache::assert_writable_skill_cache_dir(
                    out,
                    "stacked_egglog_rsi_out",
                )?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::StackedEgglogRsiV2(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stacked_egglog_rsi_v2_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_R2_ROOT));
            let cfg = StackedEgglogRsiV2Config {
                enabled: true,
                calibrate_dev_only: args.calibrate_dev_only,
                run_root,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                attempt_id: args.attempt_id,
                seed: args.seed,
                max_candidates: args.max_candidates,
                dev_max_candidates: args.dev_max_candidates,
                max_new_tokens: args.max_new_tokens,
                qwen3_max_new_tokens: args.qwen3_max_new_tokens,
                expert_hidden_dim: args.expert_hidden_dim,
            };
            let report = run_stacked_egglog_rsi_v2(&cfg)?;
            if let Some(ref out) = args.out {
                rsi_runner::autonomous_loop::assert_writable_autonomous_loop_dir(
                    out,
                    "stacked_egglog_rsi_v2_out",
                )?;
                rsi_runner::skill_cache::assert_writable_skill_cache_dir(
                    out,
                    "stacked_egglog_rsi_v2_out",
                )?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::StackedEgglogRsiV3(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&stacked_egglog_rsi_v3_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_R3_ROOT));
            let cfg = StackedEgglogRsiV3Config {
                enabled: true,
                calibrate_dev_only: args.calibrate_dev_only,
                run_root,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                attempt_id: args.attempt_id,
                seed: args.seed,
                max_candidates: args.max_candidates,
                dev_max_candidates: args.dev_max_candidates,
                max_new_tokens: args.max_new_tokens,
                qwen3_max_new_tokens: args.qwen3_max_new_tokens,
                expert_hidden_dim: args.expert_hidden_dim,
            };
            let report = run_stacked_egglog_rsi_v3(&cfg)?;
            if let Some(ref out) = args.out {
                rsi_runner::autonomous_loop::assert_writable_autonomous_loop_dir(
                    out,
                    "stacked_egglog_rsi_v3_out",
                )?;
                rsi_runner::skill_cache::assert_writable_skill_cache_dir(
                    out,
                    "stacked_egglog_rsi_v3_out",
                )?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::GrowConsolidate(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&grow_consolidate_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_GROW_CONSOLIDATE_ROOT));
            let cfg = GrowConsolidateConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                max_candidates: args.max_candidates,
                max_new_tokens: args.max_new_tokens,
                expert_hidden_dim: args.expert_hidden_dim,
            };
            let report = run_grow_consolidate(&cfg)?;
            if let Some(ref out) = args.out {
                rsi_runner::autonomous_loop::assert_writable_autonomous_loop_dir(
                    out,
                    "grow_consolidate_out",
                )?;
                rsi_runner::skill_cache::assert_writable_skill_cache_dir(
                    out,
                    "grow_consolidate_out",
                )?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentBridge(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_bridge_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_LATENT_BRIDGE_ROOT));
            assert_writable_latent_bridge_dir(&run_root, "latent_bridge_root")?;
            if let Some(ref out) = args.out {
                assert_writable_latent_bridge_dir(out, "latent_bridge_out")?;
            }
            let cfg = LatentBridgeConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                dev_train_per_regime: args.dev_train_per_regime,
                dev_val_per_regime: args.dev_val_per_regime,
                eval_per_regime: args.eval_per_regime,
                text_comm_max_tokens: args.text_comm_max_tokens,
                answer_max_tokens: args.answer_max_tokens,
            };
            let report = run_latent_bridge(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        cmd @ (Cmd::HybridMix(_) | Cmd::HybridMixV4(_)) => {
            let (args, is_v4_cmd) = match cmd {
                Cmd::HybridMix(a) => (a, false),
                Cmd::HybridMixV4(a) => (a, true),
                _ => unreachable!(),
            };
            let v4_e3 = args.v4_e3 || is_v4_cmd;
            let mode_count = usize::from(args.v2_normalized)
                + usize::from(args.v3_seq_locked)
                + usize::from(v4_e3);
            if mode_count > 1 {
                anyhow::bail!(
                    "--v2-normalized, --v3-seq-locked, and --v4-e3 are mutually exclusive"
                );
            }
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&hybrid_mix_disabled_report_for_all(
                        args.v2_normalized,
                        args.v3_seq_locked,
                        v4_e3,
                    ))?
                );
                return Ok(());
            }
            let run_root = args.root.clone().unwrap_or_else(|| {
                if v4_e3 {
                    PathBuf::from(DEFAULT_HYBRID_MIX_V4_ROOT)
                } else if args.v3_seq_locked {
                    PathBuf::from(DEFAULT_HYBRID_MIX_V3_ROOT)
                } else if args.v2_normalized {
                    PathBuf::from(DEFAULT_HYBRID_MIX_V2_ROOT)
                } else {
                    PathBuf::from(DEFAULT_HYBRID_MIX_ROOT)
                }
            });
            let cfg = HybridMixConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                rwkv7_max_new_tokens: args.rwkv7_max_new_tokens,
                qwen3_max_new_tokens: args.qwen3_max_new_tokens,
                expert_hidden_dim: args.expert_hidden_dim,
                v2_normalized: args.v2_normalized,
                v3_seq_locked: args.v3_seq_locked,
                v4_e3,
            };
            let report = run_hybrid_mix(&cfg)?;
            if let Some(ref out) = args.out {
                rsi_runner::autonomous_loop::assert_writable_autonomous_loop_dir(
                    out,
                    "hybrid_mix_out",
                )?;
                rsi_runner::skill_cache::assert_writable_skill_cache_dir(out, "hybrid_mix_out")?;
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::HybridMixV5(args) => {
            if !args.enable_experiment {
                println!("{}", serde_json::to_string_pretty(&disabled_report_v5())?);
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_HYBRID_MIX_V5_ROOT));
            assert_writable_hybrid_mix_v5_dir(&run_root, "hybrid_mix_v5_root")?;
            if let Some(ref out) = args.out {
                assert_writable_hybrid_mix_v5_dir(out, "hybrid_mix_v5_out")?;
            }
            let cfg = HybridMixV5Config {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                rwkv7_max_new_tokens: args.rwkv7_max_new_tokens,
                qwen3_max_new_tokens: args.qwen3_max_new_tokens,
                expert_hidden_dim: args.expert_hidden_dim,
                track_c_dev_train: args.track_c_dev_train,
                track_c_dev_val: args.track_c_dev_val,
                track_c_eval: args.track_c_eval,
                track_c_dsl_max_tokens: args.track_c_dsl_max_tokens,
            };
            let report = run_hybrid_mix_v5(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentTelepathy(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_telepathy_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_LATENT_TELEPATHY_ROOT));
            assert_writable_latent_telepathy_dir(&run_root, "latent_telepathy_root")?;
            if let Some(ref out) = args.out {
                assert_writable_latent_telepathy_dir(out, "latent_telepathy_out")?;
            }
            let cfg = LatentTelepathyConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                dev_train_episodes: args.dev_train_episodes,
                dev_val_episodes: args.dev_val_episodes,
                eval_episodes: args.eval_episodes,
                stage_b_steps: args.stage_b_steps,
                equal_text_max_tokens: args.equal_text_max_tokens,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
            };
            let report = run_latent_telepathy(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentRsi(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_rsi_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_LATENT_RSI_ROOT));
            assert_writable_latent_rsi_dir(&run_root, "latent_rsi_root")?;
            if let Some(ref out) = args.out {
                assert_writable_latent_rsi_dir(out, "latent_rsi_out")?;
            }
            let cfg = LatentRsiConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                part_a_dev_train: args.part_a_dev_train,
                part_a_dev_val: args.part_a_dev_val,
                part_a_eval: args.part_a_eval,
                part_a_stage_b_steps: args.part_a_stage_b_steps,
                equal_text_max_tokens: args.equal_text_max_tokens,
                part_b_dev_train: args.part_b_dev_train,
                part_b_dev_val: args.part_b_dev_val,
                part_b_eval: args.part_b_eval,
                part_b_stage_b_steps: args.part_b_stage_b_steps,
                part_b_text_summary_tokens: args.part_b_text_summary_tokens,
                part_b_dsl_max_tokens: args.part_b_dsl_max_tokens,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
            };
            let report = run_latent_rsi(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentSupremacy(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_supremacy_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_LATENT_SUPREMACY_ROOT));
            assert_writable_latent_supremacy_dir(&run_root, "latent_supremacy_root")?;
            if let Some(ref out) = args.out {
                assert_writable_latent_supremacy_dir(out, "latent_supremacy_out")?;
            }
            let cfg = LatentSupremacyConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                dev_train: args.dev_train,
                dev_val: args.dev_val,
                eval: args.eval,
                stage_b_steps: args.stage_b_steps,
                text_16_max_tokens: args.text_16_max_tokens,
                text_32_max_tokens: args.text_32_max_tokens,
                dsl_max_tokens: args.dsl_max_tokens,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
            };
            let report = run_latent_supremacy(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentMultihopLockbox(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_multihop_lockbox_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_LATENT_MULTIHOP_LOCKBOX_ROOT));
            assert_writable_latent_multihop_lockbox_dir(&run_root, "latent_multihop_lockbox_root")?;
            if let Some(ref out) = args.out {
                assert_writable_latent_multihop_lockbox_dir(out, "latent_multihop_lockbox_out")?;
            }
            let cfg = LatentMultiHopLockboxConfig {
                enabled: true,
                run_root,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                attempt_id: args.attempt_id,
                seed: args.seed,
                dev_train: args.dev_train,
                dev_val: args.dev_val,
                stage_b_steps: args.stage_b_steps,
                text_max_tokens: args.text_max_tokens,
                dsl_max_tokens: args.dsl_max_tokens,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                timestamp: args.timestamp,
            };
            let report = run_latent_multihop_lockbox(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentSleepLockbox(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_sleep_lockbox_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_LATENT_SLEEP_LOCKBOX_ROOT));
            assert_writable_latent_sleep_lockbox_dir(&run_root, "latent_sleep_lockbox_root")?;
            if let Some(ref out) = args.out {
                assert_writable_latent_sleep_lockbox_dir(out, "latent_sleep_lockbox_out")?;
            }
            let cfg = LatentSleepLockboxConfig {
                enabled: true,
                run_root,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                attempt_id: args.attempt_id,
                seed: args.seed,
                dev_train: args.dev_train,
                dev_val: args.dev_val,
                sleep_dev_tasks: args.sleep_dev_tasks,
                stage_b_steps: args.stage_b_steps,
                expert_hidden_dim: args.expert_hidden_dim,
                text_max_tokens: args.text_max_tokens,
                dsl_max_tokens: args.dsl_max_tokens,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                timestamp: args.timestamp,
            };
            let report = run_latent_sleep_lockbox(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentSleepLockboxV3(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_sleep_lockbox_v3_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_LATENT_SLEEP_LOCKBOX_V3_ROOT));
            assert_writable_latent_sleep_lockbox_v3_dir(&run_root, "latent_sleep_lockbox_v3_root")?;
            if let Some(ref out) = args.out {
                assert_writable_latent_sleep_lockbox_v3_dir(out, "latent_sleep_lockbox_v3_out")?;
            }
            let cfg = LatentSleepLockboxV3Config {
                enabled: true,
                run_root,
                envlab_bin: args.envlab_bin,
                population_dir: args.population_dir,
                sealed_dir: args.sealed_dir,
                lockbox_ledger: args.lockbox_ledger,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                attempt_id: args.attempt_id,
                seed: args.seed,
                dev_train: args.dev_train,
                dev_val: args.dev_val,
                sleep_dev_tasks: args.sleep_dev_tasks,
                stage_b_steps: args.stage_b_steps,
                expert_hidden_dim: args.expert_hidden_dim,
                text_max_tokens: args.text_max_tokens,
                dsl_max_tokens: args.dsl_max_tokens,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                timestamp: args.timestamp,
            };
            let report = run_latent_sleep_lockbox_v3(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentNonlinear(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_nonlinear_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_LATENT_NONLINEAR_ROOT));
            assert_writable_latent_nonlinear_dir(&run_root, "latent_nonlinear_root")?;
            if let Some(ref out) = args.out {
                assert_writable_latent_nonlinear_dir(out, "latent_nonlinear_out")?;
            }
            let cfg = LatentNonlinearConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                track_a_dev_train: args.track_a_dev_train,
                track_a_dev_val: args.track_a_dev_val,
                track_a_eval: args.track_a_eval,
                track_a_mlp_steps: args.track_a_mlp_steps,
                track_a_stage_b_steps: args.track_a_stage_b_steps,
                track_a_dsl_max_tokens: args.track_a_dsl_max_tokens,
                track_b_dev_train: args.track_b_dev_train,
                track_b_dev_val: args.track_b_dev_val,
                track_b_eval: args.track_b_eval,
                track_b_filler_tokens: args.track_b_filler_tokens,
                track_b_mlp_steps: args.track_b_mlp_steps,
                track_b_stage_b_steps: args.track_b_stage_b_steps,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
            };
            let report = run_latent_nonlinear(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::RwkvMegaSwarm(args) => {
            if !args.enable_experiment {
                println!("{}", serde_json::to_string_pretty(&s2_disabled_report())?);
                return Ok(());
            }
            if let Some(ref out) = args.out {
                assert_writable_s2_dir(out, "rwkv_mega_swarm_out")?;
            }
            if let Some(ref merge_csv) = args.merge_shards {
                let mut shard_docs = Vec::new();
                for raw_p in merge_csv
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let txt = fs::read_to_string(raw_p)?;
                    shard_docs.push(serde_json::from_str::<serde_json::Value>(&txt)?);
                }
                let merged = merge_s2_shard_reports(&shard_docs)?;
                if let Some(ref out) = args.out {
                    if let Some(parent) = out.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(out, serde_json::to_string_pretty(&merged)? + "\n")?;
                }
                println!("{}", serde_json::to_string_pretty(&merged)?);
                return Ok(());
            }
            let parse_usize_csv = |opt: &Option<String>, default: &[usize]| -> Result<Vec<usize>> {
                match opt {
                    Some(s) => s
                        .split(',')
                        .map(str::trim)
                        .filter(|p| !p.is_empty())
                        .map(|p| {
                            p.parse::<usize>()
                                .map_err(|e| anyhow::anyhow!("invalid usize `{p}`: {e}"))
                        })
                        .collect(),
                    None => Ok(default.to_vec()),
                }
            };
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_S2_ROOT));
            assert_writable_s2_dir(&run_root, "rwkv_mega_swarm_root")?;
            let cfg = RwkvMegaSwarmConfig {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                skip_qwen3: args.skip_qwen3,
                skip_track_a2: args.skip_track_a2,
                skip_track_b: args.skip_track_b,
                require_cuda: args.require_cuda,
                seed: args.seed,
                max_mem_gb: args.max_mem_gb,
                decode_tokens: args.decode_tokens,
                prompt_len: args.prompt_len,
                ctx_batch: args.ctx_batch,
                synth_max_new_tokens: args.synth_max_new_tokens,
                rwkv_batches: parse_usize_csv(&args.rwkv_batches, DEFAULT_S2_RWKV_BATCHES)?,
                rwkv_ctx_lens: parse_usize_csv(&args.rwkv_ctx_lens, DEFAULT_S2_RWKV_CTX_LENS)?,
                qwen3_batches: parse_usize_csv(&args.qwen3_batches, DEFAULT_S2_QWEN3_BATCHES)?,
                qwen3_ctx_lens: parse_usize_csv(&args.qwen3_ctx_lens, DEFAULT_S2_QWEN3_CTX_LENS)?,
                track_b_sizes: parse_usize_csv(&args.track_b_sizes, DEFAULT_S2_TRACK_B_SIZES)?,
                shard_idx: args.shard_idx,
                num_shards: args.num_shards,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
            };
            let report = run_rwkv_mega_swarm(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::SwarmFrontierB0(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&swarm_frontier_b0_disabled_report())?
                );
                return Ok(());
            }
            let cfg = SwarmFrontierB0Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                dataset_dir: args.dataset_dir,
                manifest_path: args.manifest_path,
                out_path: args.out,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                stage1_b: args.stage1_b,
                stage2_b_main: args.stage2_b_main,
                stage2_b_ctrl: args.stage2_b_ctrl,
                rwkv_max_tok_a: args.rwkv_max_tok_a,
                rwkv_max_tok_b: args.rwkv_max_tok_b,
                rwkv_max_tok_c: args.rwkv_max_tok_c,
                qwen_max_tok_a: args.qwen_max_tok_a,
                qwen_max_tok_b: args.qwen_max_tok_b,
                qwen_max_tok_c: args.qwen_max_tok_c,
                early_finish_frac: args.early_finish_frac,
                qwen_bon_n: args.qwen_bon_n,
                smoke_limit: args.smoke_limit,
                cpu_threads: args.cpu_threads,
                python_bin: args.python_bin,
                rustc_bin: args.rustc_bin,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
            };
            let report = run_swarm_frontier_b0(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentSweBridgeZ12(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_swe_bridge_z12_disabled_report())?
                );
                return Ok(());
            }
            let cfg = LatentSweBridgeZ12Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                out_path: args.out,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                swarm_b: args.swarm_b,
                max_tok_swe: args.max_tok_swe,
                max_tok_bit: args.max_tok_bit,
                nll_max_tok: args.nll_max_tok,
                smoke_limit: args.smoke_limit,
                cpu_threads: args.cpu_threads,
                rustc_bin: args.rustc_bin,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_latent_swe_bridge_z12(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentPactExecZ13(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_pact_exec_z13_disabled_report())?
                );
                return Ok(());
            }
            let cfg = LatentPactExecZ13Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                out_path: args.out,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                max_tok_patch: args.max_tok_patch,
                max_tok_h3b: args.max_tok_h3b,
                qwen_text_max_tok: args.qwen_text_max_tok,
                smoke_limit: args.smoke_limit,
                cpu_threads: args.cpu_threads,
                rustc_bin: args.rustc_bin,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_latent_pact_exec_z13(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentExperienceZ14(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_experience_z14_disabled_report())?
                );
                return Ok(());
            }
            let cfg = LatentExperienceZ14Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                out_path: args.out,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                max_tok_q: args.max_tok_q,
                max_tok_patch: args.max_tok_patch,
                qwen_text_max_tok: args.qwen_text_max_tok,
                lora_rank: args.lora_rank,
                lora_steps: args.lora_steps,
                lora_grad_accum: args.lora_grad_accum,
                smoke_limit: args.smoke_limit,
                cpu_threads: args.cpu_threads,
                rustc_bin: args.rustc_bin,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_latent_experience_z14(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentCommutativityZ15(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_commutativity_z15_disabled_report())?
                );
                return Ok(());
            }
            let cfg = LatentCommutativityZ15Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                out_path: args.out,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                noble_stepper_bin: args.noble_stepper_bin,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                qwen_text_max_tok: args.qwen_text_max_tok,
                noble_max_tok: args.noble_max_tok,
                lora_rank: args.lora_rank,
                track_b_lora_steps: args.track_b_lora_steps,
                track_c_lora_steps: args.track_c_lora_steps,
                lora_grad_accum: args.lora_grad_accum,
                smoke_limit: args.smoke_limit,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_latent_commutativity_z15(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::LatentKillswitchZ16(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&latent_killswitch_z16_disabled_report())?
                );
                return Ok(());
            }
            let cfg = LatentKillswitchZ16Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                out_path: args.out,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                noble_stepper_bin: args.noble_stepper_bin,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                noble_max_tok: args.noble_max_tok,
                lora_rank: args.lora_rank,
                track_a_lora_steps: args.track_a_lora_steps,
                track_b_lora_steps: args.track_b_lora_steps,
                track_c_lora_steps: args.track_c_lora_steps,
                lora_grad_accum: args.lora_grad_accum,
                smoke_limit: args.smoke_limit,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_latent_killswitch_z16(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::TypedSwarmU1(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&typed_swarm_u1_disabled_report())?
                );
                return Ok(());
            }
            let cfg = TypedSwarmU1Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                out_path: args.out,
                qwen3_dir: args.qwen3_dir,
                llama_url: args.llama_url,
                noble_stepper_bin: args.noble_stepper_bin,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                qwen3_batch_size: args.qwen3_batch_size,
                inkling_slots: args.inkling_slots,
                wire_max_tokens: args.wire_max_tokens,
                att2_think_tokens: args.att2_think_tokens,
                att3_think_tokens: args.att3_think_tokens,
                smoke_limit: args.smoke_limit,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
                ..TypedSwarmU1Config::default()
            };
            let report = run_typed_swarm_u1(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::TypedSwarmU2(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&typed_swarm_u2_disabled_report())?
                );
                return Ok(());
            }
            let cfg = TypedSwarmU2Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                out_path: args.out,
                qwen3_dir: args.qwen3_dir,
                llama_url: args.llama_url,
                noble_stepper_bin: args.noble_stepper_bin,
                noble_gpu_lower_bin: args.noble_gpu_lower_bin,
                hw46_corpus_json: args.hw46_corpus_json,
                alive_tv_bin: args.alive_tv_bin,
                opt_bin: args.opt_bin,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                qwen3_batch_size: args.qwen3_batch_size,
                inkling_slots: args.inkling_slots,
                part_a_wire_max_tokens: args.part_a_wire_max_tokens,
                part_a_att2_think_tokens: args.part_a_att2_think_tokens,
                part_a_att3_think_tokens: args.part_a_att3_think_tokens,
                part_b_code_max_tokens: args.part_b_code_max_tokens,
                part_b_att2_think_tokens: args.part_b_att2_think_tokens,
                part_b_att3_think_tokens: args.part_b_att3_think_tokens,
                part_b_cpu_enum_budget_ms: args.part_b_cpu_enum_budget_ms,
                part_b_cpu_enum_threads: args.part_b_cpu_enum_threads,
                smoke_limit_part_a: args.smoke_limit_part_a,
                smoke_limit_part_b: args.smoke_limit_part_b,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
                ..TypedSwarmU2Config::default()
            };
            let report = run_typed_swarm_u2(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::PccKernelRsiK1(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&pcc_kernel_rsi_k1_disabled_report())?
                );
                return Ok(());
            }
            let cfg = PccKernelRsiK1Config {
                enabled: true,
                phase: K1Phase::parse_cli(&args.phase)?,
                stage_dir: args.stage_dir,
                out_path: args.out,
                qwen3_dir: args.qwen3_dir,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                batch_size: args.batch_size,
                think_max_tokens: args.think_max_tokens,
                answer_max_tokens: args.answer_max_tokens,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_pcc_kernel_rsi_k1(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::SsaRewriteRsiK2(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&ssa_rewrite_rsi_k2_disabled_report())?
                );
                return Ok(());
            }
            let cfg = SsaRewriteRsiK2Config {
                enabled: true,
                phase: K2Phase::parse_cli(&args.phase)?,
                out_path: args.out,
                stage_dir: args.stage_dir,
                noble_repo: args.noble_repo,
                noble_commit: args.noble_commit,
                lean_bin: args.lean_bin,
                lower_bin: args.lower_bin,
                llvm_bin_dir: args.llvm_bin_dir,
                clang_bin: args.clang_bin,
                llama_url: args.llama_url,
                model_name: args.model_name,
                model_weights_sha256: args.model_weights_sha256,
                inkling_slots: args.inkling_slots,
                max_think_tokens: args.max_think_tokens,
                max_answer_tokens: args.max_answer_tokens,
                temperature: args.temperature,
                top_p: args.top_p,
                num_seeds: args.num_seeds,
                seed: args.seed,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                lean_threads: args.lean_threads,
                rsilab_commit: args.rsilab_commit,
                library_path: args.library_path,
                expected_library_sha256: args.expected_library_sha256,
                residuals_out_path: args.residuals_out,
            };
            let report = run_ssa_rewrite_rsi_k2(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW5Stage1a(args) => {
            let cfg = WaveW5Stage1aConfig {
                enable_experiment: args.enable_experiment,
                tokenizer_path: args.tokenizer_path,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
            };
            let report = run_wave_w5_stage1a(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW5Stage1b(args) => {
            let cfg = WaveW5Stage1bConfig {
                enable_experiment: args.enable_experiment,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
                work_dir: args.work_dir,
                active_gpu_cap_secs: args.active_gpu_cap_secs,
            };
            let report = run_wave_w5_stage1b(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW5Stage2(args) => {
            let cfg = WaveW5Stage2Config {
                enable_experiment: args.enable_experiment,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
                work_dir: args.work_dir,
                gpu_cap_secs: args.gpu_cap_secs,
                search_failure_cap_override: args.search_failure_cap,
                search_k_override: args.search_k,
            };
            let report = run_wave_w5_stage2(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW5EvalChild(args) => {
            let report = run_wave_w5_eval_child(&args.request_json)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW6Stage1a(args) => {
            let cfg = WaveW6Stage1aConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                knob_preset_index: args.knob_preset_index,
                tokenizer_path: args.tokenizer_path,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
                sealed_eval_stage1c_receipt: args.sealed_eval_stage1c_receipt,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w6_stage1a(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW6Stage1b(args) => {
            let cfg = WaveW6Stage1bConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                knob_preset_index: args.knob_preset_index,
                stage1a_dev_receipt: args.stage1a_dev_receipt,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                work_dir: args.work_dir,
                out_path: args.out,
                prior_cum_worker_secs: args.prior_cum_worker_secs,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w6_stage1b(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW6Stage1c(args) => {
            let cfg = WaveW6Stage1cConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                knob_preset_index: args.knob_preset_index,
                attempt_index: args.attempt_index,
                stage1b_receipt: args.stage1b_receipt,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w6_stage1c(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW6Stage2a(args) => {
            let cfg = WaveW6Stage2aConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                knob_preset_index: args.knob_preset_index,
                stage1a_eval_receipt: args.stage1a_eval_receipt,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                shard_idx: args.shard_idx,
                num_shards: args.num_shards,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w6_stage2a_shard(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW6Stage2aMerge(args) => {
            let report = merge_wave_w6_stage2a_shards(
                &args.spec,
                args.knob_preset_index,
                &args.shards,
                &args.out,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW6Stage2b(args) => {
            let cfg = WaveW6Stage2bConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                knob_preset_index: args.knob_preset_index,
                stage2a_receipt: args.stage2a_receipt,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                work_dir: args.work_dir,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w6_stage2b(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW6Stage2c(args) => {
            let cfg = WaveW6Stage2cConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                knob_preset_index: args.knob_preset_index,
                stage1a_eval_receipt: args.stage1a_eval_receipt,
                stage2b_receipt: args.stage2b_receipt,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                work_dir: args.work_dir,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w6_stage2c(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW6EvalChild(args) => {
            let report = run_wave_w6_eval_child(&args.request_json)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7DevProbe(args) => {
            let cfg = WaveW7DevProbeConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
            };
            let report = run_wave_w7_dev_probe(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7RustcoreProbe(args) => {
            let cfg = WaveW7RustcoreProbeConfig {
                enable_experiment: args.enable_experiment,
                cpu_only: args.cpu_only,
                dose_sweep_only: args.dose_sweep_only,
                spec_path: args.spec,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
            };
            let report = run_wave_w7_rustcore_probe(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7Stage1aDev(args) => {
            let cfg = WaveW7Stage1aDevConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                tokenizer_path: args.tokenizer_path,
                repo_root: args.repo_root,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w7_stage1a_dev(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7Stage1b1(args) => {
            let cfg = WaveW7Stage1b1Config {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                stage1a_dev_receipt: args.stage1a_dev_receipt,
                model_dir: args.model_dir,
                repo_root: args.repo_root,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w7_stage1b1(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7Stage1b2(args) => {
            let cfg = WaveW7Stage1b2Config {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                stage1b1_receipt: args.stage1b1_receipt,
                model_dir: args.model_dir,
                repo_root: args.repo_root,
                rustc_bin: args.rustc_bin,
                work_dir: args.work_dir,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w7_stage1b2(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7Stage1c(args) => {
            let cfg = WaveW7Stage1cConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                stage1b2_receipt: args.stage1b2_receipt,
                model_dir: args.model_dir,
                repo_root: args.repo_root,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w7_stage1c(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7Stage2a(args) => {
            let cfg = WaveW7Stage2aConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                stage1c_receipt: args.stage1c_receipt,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                shard_idx: args.shard_idx,
                num_shards: args.num_shards,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w7_stage2a_shard(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7Stage2aMerge(args) => {
            let cfg = WaveW7Stage2aMergeConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                stage1c_receipt: args.stage1c_receipt,
                shard_paths: args.shards,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = merge_wave_w7_stage2a_shards(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7Stage2b(args) => {
            let cfg = WaveW7Stage2bConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                stage2a_receipt: args.stage2a_receipt,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                work_dir: args.work_dir,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w7_stage2b(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7Stage1aEval(args) => {
            let cfg = WaveW7Stage1aEvalConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                stage2b_receipt: args.stage2b_receipt,
                tokenizer_path: args.tokenizer_path,
                repo_root: args.repo_root,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w7_stage1a_eval(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7Stage2c(args) => {
            let cfg = WaveW7Stage2cConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                stage2b_receipt: args.stage2b_receipt,
                stage1a_eval_receipt: args.stage1a_eval_receipt,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                work_dir: args.work_dir,
                out_path: args.out,
                allow_dirty_git: args.allow_dirty_git,
            };
            let report = run_wave_w7_stage2c(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW7EvalChild(args) => {
            let report = run_wave_w7_eval_child(&args.request)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveW8DevTrial(args) => {
            let cfg = WaveW8DevTrialConfig {
                enable_experiment: args.enable_experiment,
                spec_path: args.spec,
                stage2a_merged_path: args.stage2a_merged,
                shard_paths: args.shards,
                arm: args.arm,
                model_dir: args.model_dir,
                rustc_bin: args.rustc_bin,
                out_path: args.out,
            };
            let report = run_wave_w8_dev_trial(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::WaveValidateSpec(args) => {
            let report = validate_wave_spec_file(&args.spec, &args.repo_root)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.passed {
                anyhow::bail!("wave-validate-spec FAILED ({} errors)", report.errors.len());
            }
        }
        Cmd::Hw46UnifiedAttribU3(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&hw46_unified_attrib_u3_disabled_report())?
                );
                return Ok(());
            }
            let cfg = Hw46UnifiedAttribU3Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                out_path: args.out,
                qwen3_dir: args.qwen3_dir,
                llama_url: args.llama_url,
                noble_gpu_lower_bin: args.noble_gpu_lower_bin,
                hw46_corpus_json: args.hw46_corpus_json,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                qwen3_batch_size: args.qwen3_batch_size,
                inkling_slots: args.inkling_slots,
                max_think_tokens: args.max_think_tokens,
                max_code_tokens: args.max_code_tokens,
                cpu_enum_budget_ms: args.cpu_enum_budget_ms,
                cpu_enum_threads: args.cpu_enum_threads,
                smoke_limit: args.smoke_limit,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                noble_commit: args.noble_commit,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_hw46_unified_attrib_u3(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::SwarmFrontierB1(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&swarm_frontier_b1_disabled_report())?
                );
                return Ok(());
            }
            let cfg = SwarmFrontierB1Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                dataset_dir: args.dataset_dir,
                manifest_path: args.manifest_path,
                out_path: args.out,
                w1_rwkv7_dir: args.w1_rwkv7_dir,
                base_rwkv7_dir: args.base_rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                expected_w1_sha256: args.expected_w1_sha256,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                stage1_b: args.stage1_b,
                stage2_b_main: args.stage2_b_main,
                stage2_b_ctrl: args.stage2_b_ctrl,
                rwkv_max_tok_a: args.rwkv_max_tok_a,
                rwkv_max_tok_b: args.rwkv_max_tok_b,
                rwkv_max_tok_c: args.rwkv_max_tok_c,
                qwen_max_tok_a: args.qwen_max_tok_a,
                qwen_max_tok_b: args.qwen_max_tok_b,
                qwen_max_tok_c: args.qwen_max_tok_c,
                early_finish_frac: args.early_finish_frac,
                qwen_bon_n: args.qwen_bon_n,
                smoke_limit: args.smoke_limit,
                cpu_threads: args.cpu_threads,
                python_bin: args.python_bin,
                rustc_bin: args.rustc_bin,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
            };
            let report = run_swarm_frontier_b1(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::SwarmFrontierB2(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&swarm_frontier_b2_disabled_report())?
                );
                return Ok(());
            }
            let cfg = SwarmFrontierB2Config {
                enabled: true,
                pre_gpu_only: args.pre_gpu_only,
                dataset_dir: args.dataset_dir,
                manifest_path: args.manifest_path,
                out_path: args.out,
                base_rwkv7_dir: args.base_rwkv7_dir,
                w1_rwkv7_dir: args.w1_rwkv7_dir,
                expected_w1_sha256: args.expected_w1_sha256,
                require_cuda: args.require_cuda,
                seed: args.seed,
                stage1_b: args.stage1_b,
                stage2_b: args.stage2_b,
                harvest_b: args.harvest_b,
                rwkv_max_tok_a: args.rwkv_max_tok_a,
                rwkv_max_tok_b: args.rwkv_max_tok_b,
                rwkv_max_tok_c: args.rwkv_max_tok_c,
                pass1_max_tok: args.pass1_max_tok,
                early_finish_frac: args.early_finish_frac,
                branch_sample_steps: args.branch_sample_steps,
                max_train_seq_len: args.max_train_seq_len,
                anchor_rank_c: args.anchor_rank_c,
                anchor_rank_ffn: args.anchor_rank_ffn,
                smoke_limit: args.smoke_limit,
                cpu_threads: args.cpu_threads,
                python_bin: args.python_bin,
                rustc_bin: args.rustc_bin,
                subprocess_timeout_secs: args.subprocess_timeout_secs,
                rustc_compile_timeout_secs: args.rustc_compile_timeout_secs,
                sandbox_mem_mb: args.sandbox_mem_mb,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
                rsilab_commit: args.rsilab_commit,
            };
            let report = run_swarm_frontier_b2(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::Arch16QuadPillar(args) => {
            if !args.enable_experiment {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&arch16_quad_pillar_disabled_report())?
                );
                return Ok(());
            }
            let run_root = args
                .root
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_ARCH16_QUAD_PILLAR_ROOT));
            assert_writable_arch16_quad_pillar_dir(&run_root, "arch16_quad_pillar_root")?;
            if let Some(ref out) = args.out {
                assert_writable_arch16_quad_pillar_dir(out, "arch16_quad_pillar_out")?;
            }
            let cfg = Arch16QuadPillarConfig {
                enabled: true,
                run_root,
                rwkv7_dir: args.rwkv7_dir,
                qwen3_dir: args.qwen3_dir,
                max_rwkv7_layers: args.max_rwkv7_layers,
                max_qwen3_layers: args.max_qwen3_layers,
                require_cuda: args.require_cuda,
                seed: args.seed,
                expert_hidden_dim: args.expert_hidden_dim,
                rwkv7_max_new_tokens: args.rwkv7_max_new_tokens,
                qwen3_max_new_tokens: args.qwen3_max_new_tokens,
                dev_train_n: args.dev_train,
                dev_val_n: args.dev_val,
                eval_n: args.eval_n,
                stage_b_steps: args.stage_b_steps,
                gpu_wall_cap_secs: args.gpu_wall_cap_secs,
            };
            let report = run_arch16_quad_pillar(&cfg)?;
            if let Some(ref out) = args.out {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::Sim { sub } => match sub {
            SimCmd::RenderNote {
                spec_json,
                existing,
                out,
                import_vault,
                logical_path,
                scope,
                actor,
                idempotency_key,
                mneme_bin,
                dry_run,
            } => {
                let spec: Option<SimNoteSpec> = if existing {
                    if spec_json.is_some() {
                        bail!("--existing and --spec-json are mutually exclusive");
                    }
                    None
                } else {
                    let sp = spec_json.ok_or_else(|| {
                        anyhow::anyhow!("either --spec-json <FILE> or --existing is required")
                    })?;
                    Some(serde_json::from_str(&fs::read_to_string(&sp)?)?)
                };
                let res = render_and_optionally_import_sim_note(
                    spec.as_ref(),
                    &out,
                    &import_vault,
                    logical_path.as_deref(),
                    &scope,
                    &actor,
                    idempotency_key.as_deref(),
                    mneme_bin.as_deref(),
                    dry_run,
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            SimCmd::Query {
                query,
                vault_dir,
                mneme_workspace,
                mneme_bin,
                scope,
                at,
                max_items,
                max_bytes,
            } => {
                let res = query_sim_memory(
                    &query,
                    &vault_dir,
                    mneme_workspace.as_deref(),
                    mneme_bin.as_deref(),
                    &scope,
                    &at,
                    max_items,
                    max_bytes,
                )?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
        },
    }
    Ok(())
}

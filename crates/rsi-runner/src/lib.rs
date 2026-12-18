//! Stage 2 Pure-Rust RSI Execution & Orchestration Crate (`rsi-runner`).
//!
//! Replaces ALL remaining active Python scripts cleanly on top of Stage 1 (`rsi-governance`,
//! `rsi-sim`, `rsi-compiler`) and workspace runtime crates (`swarm-core`, `swarm-model`,
//! `swarm-server`, and optional `swarm-cuda` behind `--features cuda`):
//!
//! - [`backend`]: `ScoringBackend` trait, SQLite/LRU `SqliteActionCache` (`#150` fail-closed
//!   `served_head_verifications`), `CachedFixtureBackend`, `NativeRustBackend`, and
//!   `#[cfg(feature = "cuda")] CudaResidentBackend`.
//! - [`scorer`]: `PolicyScorer` (standard `ResidualHead` `1 <= rank <= 64` + default-off opt-in
//!   `#163` FP32 delta-rule associative residual with frozen snapshot reads) and
//!   `RolloutScoringAdapter` (`rsi_sim::SelfRolloutEngine`).
//! - [`round`]: Native Rust Round Controller (`preflight`, `prepare`, `embed`, `capture`,
//!   `compile`, `eval-candidate`, `select`, `closeout-exceeded`, `val`, `custody`).
//! - [`fleet`]: 3-Spark Fleet Dispatch (`gb10-node-2`, `gb10-node-1`, `gb10-node-3`), SSH +
//!   `systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0`, custody verification,
//!   and aggregate-only VAL shard merger (ZERO VAL trajectory reads).
//! - [`paired_rules`]: Paired evaluation vs `rules_choice` and `always_prefer_request` with
//!   exact stratified p-values, Holm-Bonferroni, and O'Brien-Fleming bounds.
//! - [`envlab_lockbox`]: Strict stripped-task (`expected: {}`) external lockbox runner,
//!   `environment-lab` CLI wrappers, anti-forgery receipt checks, and double-consumption guard.
//! - [`sealed_runtime`]: Live-Rust deterministic A/A (`0/N` flips) & production `swarm-server`
//!   latency verification plus single-use sealed eval plan/report verification.
//! - [`repro`]: Reproducible runtime profile & manifest audit (`repro.py` replacement).
//! - [`trace_ordering`]: Trace ordering checker (`trace_ordering.py` replacement) & `trace-lab`
//!   `validate-swarm-core-timing` timing exporter.
//! - [`weight_surgery`]: Default-off `#170` SFT-delta weight surgery benchmark (direct / scaled /
//!   orthogonal `ΔW_sft` subtraction from a post-RL `ResidualHead` vs retrain-from-scratch).
//! - [`eat_swarm`]: Default-off `#164` EAT-style Supervisor-driven team restructuring & persistent
//!   SIM learnings benchmark on live `swarm-cuda` GPU kernels.
//! - [`looped_wsp`]: Default-off `#179` Looped Weight-Space Programming evaluation vs gradient-trained
//!   controls and fixed non-looped artifacts on length generalization.
//! - [`skill_cache`]: Default-off `#169` reasoning-trace-to-CPU-bytecode skill cache with live
//!   `Qwen3-8B` fallback on misses vs fresh-LLM solving on rephrased/renumbered/novel tasks.
//! - [`autonomous_loop`]: Default-off Wave Q (Walls 3 & 4) autonomous oracle-gated multi-generation
//!   RSI loop uniting looped single-block weight programs (Wall 1), guarded pure-Rust CPU bytecode
//!   skills + live `Qwen3-8B` GPU fallback (Wall 2), and live Mneme SQLite negative-result /
//!   transitive-retraction memory (Wall 3) with 5 matched-budget ablation arms.

pub mod arch16_quad_pillar;
pub mod autonomous_loop;
pub mod backend;
pub mod behavior_tree;
pub mod continual_multitask;
pub mod continual_stack3;
pub mod cross_model_lockbox;
pub mod deep_weight_shootout;
pub mod eat_swarm;
pub mod egglog_equiv;
pub mod egglog_equiv_v2;
pub mod egglog_equiv_v3;
pub mod egglog_equiv_v4;
pub mod egglog_skills;
pub mod egglog_skills_v2;
pub mod envlab_lockbox;
pub mod epistemic_foraging;
pub mod epistemic_foraging_v2;
pub mod fleet;
pub mod gen3_diag;
pub mod godel_corpus_c2;
pub mod grow_consolidate;
pub mod hard_frontier_bench;
pub mod hard_frontier_rsi;
pub mod hard_frontier_v3;
pub mod hard_frontier_v3_swe;
pub mod hw46_unified_attrib_u3;
pub mod hybrid_mix;
pub mod hybrid_mix_v5;
pub mod latent_bridge;
pub mod latent_comms;
pub mod latent_commutativity_z15;
pub mod latent_experience_z14;
pub mod latent_killswitch_z16;
pub mod latent_multihop_lockbox;
pub mod latent_nonlinear;
pub mod latent_pact_exec_z13;
pub mod latent_rsi;
pub mod latent_sleep_lockbox;
pub mod latent_sleep_lockbox_v3;
pub mod latent_supremacy;
pub mod latent_swe_bridge_z12;
pub mod latent_telepathy;
pub mod lisp_composition;
pub mod looped_wsp;
pub mod noble_dev_futility_c7;
pub mod noble_egglog_cert;
pub mod noble_flat_lineage_c6;
pub mod noble_lang_bench;
pub mod noble_rwkv1b5_qualify_s6;
pub mod noble_rwkv1b5_selfhost_s5;
pub mod noble_rwkv_selfhost_s4;
pub mod noble_sleep_lower;
pub mod noble_wake_sleep_c1;
pub mod noble_wake_sleep_c3;
pub mod noble_wake_sleep_c4;
pub mod noble_wake_sleep_c5;
pub mod paired_rules;
pub mod pcc_kernel_rsi_k1;
pub mod pnull_oof_stress_w3;
pub mod pnull_seq_pca_w4;
pub mod qwen3_compounding_a1;
pub mod qwen3_compounding_a2;
pub mod repro;
pub mod round;
pub mod rwkv7b_statefork_pcc_s7;
pub mod rwkv_mega_swarm;
pub mod rwkv_walls;
pub mod rwkv_walls_lockbox;
pub mod scorer;
pub mod sealed_runtime;
pub mod self_repair;
pub mod sim_memory;
pub mod skill_cache;
pub mod skill_induction;
pub mod spec_canon_lockbox;
pub mod ssa_rewrite_rsi_k2;
pub mod stacked_egglog_rsi;
pub mod stacked_egglog_rsi_v2;
pub mod stacked_egglog_rsi_v3;
pub mod swarm_frontier_b0;
pub mod swarm_frontier_b1;
pub mod swarm_frontier_b2;
pub mod trace_ordering;
pub mod tts_gen5_lockbox;
pub mod tts_synthesis;
pub mod typed_swarm_u1;
pub mod typed_swarm_u2;
pub mod w5_tasks;
pub mod w6_ladder;
pub mod w7_dev_probe;
pub mod w7_rustcore;
pub mod wave_harness;
pub mod weight_edit_killswitch_w2;
pub mod weight_pilot_w5;
pub mod weight_rsi_w6;
pub mod weight_rsi_w7;
pub mod weight_surgery;

//! Pure-Rust deterministic coordination simulator (`rsi-sim`).
//!
//! Direct, seed-for-seed parity port of `python/src/rwkv_clm_adapter/`:
//! - [`py_random`]: exact Python 3.12 `random.Random` (MT19937) + `SplitMix64`
//! - [`runtime`]: exact mirrors of `swarm-core` types, `blake3` IDs, postcard sizing, and ingest rendering
//! - [`intervene`]: transport interventions (`drop`, `delay`, `shuffle`, `peer-down`)
//! - [`rules`]: `rules-v4-env` (`rules_choice`) and `always_prefer_request_choice`
//! - [`policy`]: `DecisionPolicy` (`candidates`, `packet`, `rust_parity_defer`), `CommunicationPolicy`, and `deterministic-test` emulation
//! - [`scenarios`]: v1 scenario validation, `cooperative_with`, `random_episode`, `single_agent`, and seeded episode families (`nontrivial_local_vs_remote`, `harbor_shape`, etc.)
//! - [`world`]: discrete-event simulator (`World`, `run_scenario`, stepping API, `WorldSnapshot`)
//! - [`texts`]: candidate/comm text renderers and static scenario text enumeration
//! - [`pool`]: Stage D pool construction (`build_pool`, `pool_seed`) and `normalized_parent` zero-overlap filtering/verification
//! - [`parity`]: `evaluate_rules_reference_pool`, `evaluate_constant_action_reference_pool`, `run_condition`
//! - [`binary_verifier`]: pure-binary environment verifiers (`evaluate_binary_mc_candidates`, `evaluate_binary_self_rollout_candidates`, `evaluate_binary_self_rollout_batch`) with strictly `0` `rules_choice` calls

pub mod binary_verifier;
pub mod intervene;
pub mod parity;
pub mod policy;
pub mod pool;
pub mod py_random;
pub mod rules;
pub mod runtime;
pub mod scenarios;
pub mod texts;
pub mod world;

pub use binary_verifier::{
    BinaryMcResult, BinarySelfRolloutResult, RolloutEngineError, SelfRolloutBatchItem,
    SelfRolloutEngine, SelfRolloutJob, SelfRolloutJobOutcome, deterministic_rollout_seed,
    evaluate_binary_mc_candidates, evaluate_binary_mc_candidates_default,
    evaluate_binary_self_rollout_batch, evaluate_binary_self_rollout_candidates,
    rollout_random_binary,
};
pub use intervene::{Intervention, InterventionError, Interventions};
pub use parity::{
    ConditionResult, ConstantActionReferenceEval, EpisodeEvalDetail, EvalRecordDiff,
    RulesReferenceEval, SubregimeEvalStats, compare_eval_record,
    evaluate_constant_action_reference_pool, evaluate_rules_reference_pool, run_condition,
};
pub use policy::{CommMode, CommRequest, PayloadMode, RawCommScores};
pub use pool::{
    Pool, PoolConfig, PoolEntry, PoolSummary, ZeroOverlapFilterResult, build_pool, episode_seed,
    filter_zero_overlap, normalized_parent, pass_seed, pool_seed, pool_texts, verify_zero_overlap,
};
pub use py_random::{PyRandom, SplitMix64};
pub use rules::{
    CandidateAction, DecisionPacket, PacketEvidence, PacketFact, always_prefer_request_choice,
    rule_score, rule_scores, rules_choice, tie_break,
};
pub use scenarios::{
    EpisodeKnobs, EpisodeSpec, MakeConfig, NONTRIVIAL_LOCAL_TOPICS, NONTRIVIAL_REMOTE_TOPICS,
    NONTRIVIAL_TIMEOUT_MS, NONTRIVIAL_UNIFORM_BUDGET, NONTRIVIAL_VARIANTS, SampleConfig,
    ScenarioError, cooperative, cooperative_with, random_episode, sample_episode, scenario_hash,
    scenario_json, single_agent, validate_scenario,
};
pub use texts::{EnumeratedEvidence, EnumeratedTexts, enumerate_evidence, enumerate_texts};
pub use world::{
    Counters, DecisionDone, EpisodeOutcome, EpisodeSummary, GENERATOR_VERSION, MemoryMode, Pending,
    PendingKind, PolicyMode, RunScenarioRecords, World, WorldConfig, WorldSnapshot, run_scenario,
};

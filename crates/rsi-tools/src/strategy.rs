//! Typed `RsiStrategyConfig` (`rsi-strategy/1`, issue #139) validator & canonical digest.

use crate::world::canonical_json_sha256;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

pub const STRATEGY_FORMAT: &str = "rsi-strategy/1";

const VALID_SIGNALS: &[&str] = &[
    "learner_counterfactual_rollout",
    "exact_lookahead",
    "harbor_ctrf_subtest_delta",
    "djev_offline_critic",
];
const VALID_PROPOSERS: &[&str] = &["none", "local_vllm_contrastive"];
const VALID_LOCI: &[&str] = &[
    "projection_inp",
    "projection_hidden0",
    "projection_out",
    "context_residual",
    "comm_heads",
    "role_state",
    "lora_last4",
];
const VALID_OPERATORS: &[&str] = &["exact_vjp_split_svd_qp", "nullspace_projected_dagger"];
const VALID_READ_VARIANTS: &[&str] = &["hybrid", "hybrid+facts"];
const VALID_DJEV_MODES: &[&str] = &["off", "async"];
const VALID_CURRICULUM_PROPOSERS: &[&str] = &["ddpm_6d_disturbance", "fixed_pool"];
const VALID_REPLAY: &[&str] = &["dynamic_per", "uniform"];
const VALID_ALPHA_SPENDING: &[&str] = &["holm", "bonferroni"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupervisionConfig {
    #[serde(default = "default_signal")]
    pub signal: String,
    #[serde(default = "default_proposer")]
    pub proposer: String,
    #[serde(default)]
    pub labeler_may_use_rules: bool,
}
fn default_signal() -> String {
    "learner_counterfactual_rollout".into()
}
fn default_proposer() -> String {
    "none".into()
}
impl Default for SupervisionConfig {
    fn default() -> Self {
        Self {
            signal: default_signal(),
            proposer: default_proposer(),
            labeler_may_use_rules: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardConfig {
    #[serde(default = "default_solo_bank")]
    pub solo_bank: String,
    #[serde(default = "default_cv_folds")]
    pub cv_folds: usize,
    #[serde(default)]
    pub max_solo_losses: usize,
}
fn default_solo_bank() -> String {
    "root_pinned".into()
}
fn default_cv_folds() -> usize {
    8
}
impl Default for GuardConfig {
    fn default() -> Self {
        Self {
            solo_bank: default_solo_bank(),
            cv_folds: default_cv_folds(),
            max_solo_losses: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlasticityConfig {
    #[serde(default = "default_loci")]
    pub loci: Vec<String>,
    #[serde(default = "default_operator")]
    pub operator: String,
    #[serde(default)]
    pub guard: GuardConfig,
}
fn default_loci() -> Vec<String> {
    vec![
        "projection_inp".into(),
        "projection_hidden0".into(),
        "context_residual".into(),
    ]
}
fn default_operator() -> String {
    "exact_vjp_split_svd_qp".into()
}
impl Default for PlasticityConfig {
    fn default() -> Self {
        Self {
            loci: default_loci(),
            operator: default_operator(),
            guard: GuardConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DjevRuntimeConfig {
    #[serde(default = "default_djev_mode")]
    pub mode: String,
    #[serde(default)]
    pub max_hybrid_margin: Option<f64>,
}
fn default_djev_mode() -> String {
    "off".into()
}
impl Default for DjevRuntimeConfig {
    fn default() -> Self {
        Self {
            mode: default_djev_mode(),
            max_hybrid_margin: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SharedDbRuntimeConfig {
    #[serde(default)]
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    #[serde(default = "default_margin")]
    pub actionable_margin: f64,
    #[serde(default = "default_read_variant")]
    pub read_variant: String,
    #[serde(default)]
    pub commands_for_coordinators: bool,
    #[serde(default)]
    pub djev: DjevRuntimeConfig,
    #[serde(default)]
    pub shared_db: SharedDbRuntimeConfig,
}
fn default_margin() -> f64 {
    7.0
}
fn default_read_variant() -> String {
    "hybrid".into()
}
impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            actionable_margin: default_margin(),
            read_variant: default_read_variant(),
            commands_for_coordinators: false,
            djev: DjevRuntimeConfig::default(),
            shared_db: SharedDbRuntimeConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateConfig {
    #[serde(default = "default_eval")]
    pub eval: String,
    #[serde(default = "default_alpha")]
    pub alpha_spending: String,
}
fn default_eval() -> String {
    "rust_swarm_eval".into()
}
fn default_alpha() -> String {
    "holm".into()
}
impl Default for GateConfig {
    fn default() -> Self {
        Self {
            eval: default_eval(),
            alpha_spending: default_alpha(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurriculumConfig {
    #[serde(default = "default_cur_proposer")]
    pub proposer: String,
    #[serde(default = "default_replay")]
    pub replay: String,
    #[serde(default)]
    pub gate: GateConfig,
}
fn default_cur_proposer() -> String {
    "ddpm_6d_disturbance".into()
}
fn default_replay() -> String {
    "dynamic_per".into()
}
impl Default for CurriculumConfig {
    fn default() -> Self {
        Self {
            proposer: default_cur_proposer(),
            replay: default_replay(),
            gate: GateConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsiStrategyConfig {
    #[serde(default = "default_format")]
    pub format: String,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub supervision: SupervisionConfig,
    #[serde(default)]
    pub plasticity: PlasticityConfig,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default)]
    pub curriculum: CurriculumConfig,
}
fn default_format() -> String {
    STRATEGY_FORMAT.into()
}
impl Default for RsiStrategyConfig {
    fn default() -> Self {
        Self {
            format: default_format(),
            seed: 0,
            supervision: SupervisionConfig::default(),
            plasticity: PlasticityConfig::default(),
            runtime: RuntimeConfig::default(),
            curriculum: CurriculumConfig::default(),
        }
    }
}

impl RsiStrategyConfig {
    pub fn validate(&self) -> Result<()> {
        if self.format != STRATEGY_FORMAT {
            bail!(
                "unsupported strategy format {:?} (expected {STRATEGY_FORMAT:?})",
                self.format
            );
        }
        if !VALID_SIGNALS.contains(&self.supervision.signal.as_str()) {
            bail!("invalid supervision.signal {:?}", self.supervision.signal);
        }
        if !VALID_PROPOSERS.contains(&self.supervision.proposer.as_str()) {
            bail!(
                "invalid supervision.proposer {:?}",
                self.supervision.proposer
            );
        }
        if self.supervision.labeler_may_use_rules {
            bail!("supervision.labeler_may_use_rules must be false (issue #107)");
        }
        if self.plasticity.loci.is_empty() {
            bail!("plasticity.loci must be non-empty");
        }
        for l in &self.plasticity.loci {
            if !VALID_LOCI.contains(&l.as_str()) {
                bail!("invalid or forbidden plasticity locus {l:?}");
            }
        }
        if !VALID_OPERATORS.contains(&self.plasticity.operator.as_str()) {
            bail!("invalid plasticity.operator {:?}", self.plasticity.operator);
        }
        if self.plasticity.guard.cv_folds < 2 {
            bail!("plasticity.guard.cv_folds must be >= 2");
        }
        if !self.runtime.actionable_margin.is_finite() || self.runtime.actionable_margin < 0.0 {
            bail!("runtime.actionable_margin must be finite and >= 0");
        }
        if !VALID_READ_VARIANTS.contains(&self.runtime.read_variant.as_str()) {
            bail!(
                "invalid runtime.read_variant {:?}",
                self.runtime.read_variant
            );
        }
        if !VALID_DJEV_MODES.contains(&self.runtime.djev.mode.as_str()) {
            bail!("invalid runtime.djev.mode {:?}", self.runtime.djev.mode);
        }
        if self.runtime.djev.mode == "async"
            && !self
                .runtime
                .djev
                .max_hybrid_margin
                .is_some_and(|m| m.is_finite() && m > 0.0)
        {
            bail!("runtime.djev.mode='async' requires positive max_hybrid_margin");
        }
        if !VALID_CURRICULUM_PROPOSERS.contains(&self.curriculum.proposer.as_str()) {
            bail!("invalid curriculum.proposer {:?}", self.curriculum.proposer);
        }
        if !VALID_REPLAY.contains(&self.curriculum.replay.as_str()) {
            bail!("invalid curriculum.replay {:?}", self.curriculum.replay);
        }
        if !VALID_ALPHA_SPENDING.contains(&self.curriculum.gate.alpha_spending.as_str()) {
            bail!(
                "invalid curriculum.gate.alpha_spending {:?}",
                self.curriculum.gate.alpha_spending
            );
        }
        Ok(())
    }

    pub fn digest(&self) -> Result<String> {
        let v = serde_json::to_value(self)?;
        canonical_json_sha256(&v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_strategy_validates_and_rejects_rules_labeler() {
        let mut cfg = RsiStrategyConfig::default();
        cfg.validate().unwrap();
        assert_eq!(cfg.digest().unwrap().len(), 64);

        cfg.supervision.labeler_may_use_rules = true;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn forbidden_locus_is_rejected() {
        let mut cfg = RsiStrategyConfig::default();
        cfg.plasticity.loci = vec!["soft_mtp".into()];
        assert!(cfg.validate().is_err());
    }
}

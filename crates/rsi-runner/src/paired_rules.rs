//! Native Rust Paired Rules & Always-Prefer-Request Validator replacing
//! `python/scripts/paired_rules_val.py`.
//!
//! Computes exact paired McNemar, stratified exact paired p-values (`p1` vs `rules.py`, `p2` vs
//! `always_prefer_request`), Holm-Bonferroni correction across `(p1, p2)`, O'Brien-Fleming
//! group-sequential looks, power planning, and zero-GPU `rules_vs_rules` sanity control
//! (`0` discordant pairs).

use crate::backend::ScoringBackend;
use crate::scorer::PolicyScorer;
use anyhow::{Result, bail};
use rsi_compiler::ResidualHead;
use rsi_governance::stats::{
    HolmBonferroniResult, ObfBoundariesResult, PairedMcNemarResult, StratifiedExactResult,
    ValPowerPlan, cmh_stratified_paired_test, holm_bonferroni, obrien_fleming_boundaries,
    paired_mcnemar_exact, plan_val_power, stratified_exact_paired_test, t_critical_95,
};
use rsi_sim::parity::{EpisodeEvalDetail, evaluate_rules_reference_pool};
use rsi_sim::policy::CommMode;
use rsi_sim::pool::PoolEntry;
use rsi_sim::rules::always_prefer_request_choice;
use rsi_sim::scenarios::single_agent;
use rsi_sim::world::{MemoryMode, PendingKind, PolicyMode, World, WorldConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const PAIRED_RULES_FORMAT: &str = "rwkv-clm-paired-rules-val/1";
pub const DEFAULT_DELTA_MIN: f64 = 0.08;

/// Minimal per-episode outcome record used for pairing child vs CPU baseline (`rules` / `always_prefer_request`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedEpisodeOutcome {
    pub uid: String,
    pub seed: u64,
    pub multi: bool,
    pub solo: bool,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub subregime: Option<String>,
    #[serde(default)]
    pub agents: Option<usize>,
}

impl From<&EpisodeEvalDetail> for PairedEpisodeOutcome {
    fn from(d: &EpisodeEvalDetail) -> Self {
        Self {
            uid: d.uid.clone(),
            seed: d.seed,
            multi: d.multi,
            solo: d.solo,
            category: d.category.clone(),
            subregime: d.subregime.clone(),
            agents: Some(d.agents),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupPairSummary {
    pub episodes: usize,
    pub child: usize,
    pub baseline: usize,
    pub both_pass: usize,
    pub gains: usize,
    pub losses: usize,
    pub both_fail: usize,
    pub ties: usize,
    pub net_gains: isize,
    pub delta_rate: f64,
    pub p_one_sided: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedBaselineComparison {
    pub baseline_name: String,
    pub condition: String,
    pub episodes: usize,
    pub child: usize,
    pub baseline: usize,
    pub child_rate: f64,
    pub baseline_rate: f64,
    pub delta_rate: f64,
    pub both_pass: usize,
    pub gains: usize,
    pub losses: usize,
    pub both_fail: usize,
    pub ties: usize,
    pub discordant: usize,
    pub net_gains: isize,
    pub exact_mcnemar_p_one_sided: f64,
    pub exact_mcnemar_p_two_sided: f64,
    pub by_category: BTreeMap<String, GroupPairSummary>,
    pub by_subregime: BTreeMap<String, GroupPairSummary>,
    pub by_agents: BTreeMap<String, GroupPairSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CohortT95Summary {
    pub n: usize,
    pub mean: f64,
    pub sd: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupSequentialLookResult {
    pub look: usize,
    pub num_looks: usize,
    pub info_fraction: f64,
    pub p_threshold: f64,
    pub z_threshold: f64,
    pub incremental_alpha: f64,
    pub cumulative_alpha: f64,
    pub stratified_exact_p: f64,
    pub cmh_z: f64,
    pub cmh_p: f64,
    pub total_gains: usize,
    pub total_losses: usize,
    pub total_discordant: usize,
    pub net_gains: isize,
    pub crossed_boundary: bool,
    pub decision: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedRulesCohortRow {
    pub index: usize,
    pub seed: u64,
    pub multi_vs_rules: PairedBaselineComparison,
    pub solo_vs_rules: PairedBaselineComparison,
    pub multi_vs_apr: PairedBaselineComparison,
    pub solo_vs_apr: PairedBaselineComparison,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedRulesValReport {
    pub format: String,
    pub num_cohorts: usize,
    pub total_episodes: usize,
    pub alpha: f64,
    pub p1_vs_rules: StratifiedExactResult,
    pub p2_vs_apr: StratifiedExactResult,
    pub holm_bonferroni: HolmBonferroniResult,
    pub both_baselines_beaten: bool,
    pub solo_vs_rules_strat: StratifiedExactResult,
    pub solo_vs_apr_strat: StratifiedExactResult,
    pub multi_vs_rules_t95: CohortT95Summary,
    pub multi_vs_apr_t95: CohortT95Summary,
    pub obrien_fleming: ObfBoundariesResult,
    pub group_sequential_rules: GroupSequentialLookResult,
    pub cohorts: Vec<PairedRulesCohortRow>,
    pub teacher_calls: u64,
    pub optimizer_updates: u64,
}

pub fn cohort_t95_ci(cohort_rates: &[f64]) -> CohortT95Summary {
    let n = cohort_rates.len();
    if n == 0 {
        return CohortT95Summary {
            n: 0,
            mean: 0.0,
            sd: 0.0,
            ci95_low: 0.0,
            ci95_high: 0.0,
        };
    }
    let mean = cohort_rates.iter().sum::<f64>() / n as f64;
    if n < 2 {
        return CohortT95Summary {
            n,
            mean,
            sd: 0.0,
            ci95_low: mean,
            ci95_high: mean,
        };
    }
    let var = cohort_rates
        .iter()
        .map(|&r| (r - mean) * (r - mean))
        .sum::<f64>()
        / (n - 1) as f64;
    let sd = var.sqrt();
    let half = t_critical_95(n - 1) * sd / (n as f64).sqrt();
    CohortT95Summary {
        n,
        mean,
        sd,
        ci95_low: mean - half,
        ci95_high: mean + half,
    }
}

/// Pair child episodes against a baseline (`rules` or `always_prefer_request`) on identical `(uid, seed)`.
pub fn pair_child_vs_baseline(
    child_episodes: &[PairedEpisodeOutcome],
    baseline_episodes: &[PairedEpisodeOutcome],
    baseline_name: &str,
    condition: &str,
) -> Result<PairedBaselineComparison> {
    if !matches!(condition, "multi" | "solo") {
        bail!("condition must be 'multi' or 'solo', got {condition:?}");
    }
    if child_episodes.len() != baseline_episodes.len() {
        bail!(
            "arm episode count mismatch: child={} != {baseline_name}={}",
            child_episodes.len(),
            baseline_episodes.len()
        );
    }
    let mut by_uid: BTreeMap<&str, &PairedEpisodeOutcome> = BTreeMap::new();
    for b in baseline_episodes {
        if by_uid.insert(b.uid.as_str(), b).is_some() {
            bail!("duplicate uid {:?} in {baseline_name} episodes", b.uid);
        }
    }

    let mut both_pass = 0usize;
    let mut gains = 0usize;
    let mut losses = 0usize;
    let mut both_fail = 0usize;
    let mut by_category: BTreeMap<String, [usize; 4]> = BTreeMap::new();
    let mut by_subregime: BTreeMap<String, [usize; 4]> = BTreeMap::new();
    let mut by_agents: BTreeMap<String, [usize; 4]> = BTreeMap::new();
    let mut seen_child = BTreeSet::new();

    for ch in child_episodes {
        if !seen_child.insert(ch.uid.as_str()) {
            bail!("duplicate uid {:?} in child episodes", ch.uid);
        }
        let Some(base) = by_uid.get(ch.uid.as_str()) else {
            bail!(
                "child uid {:?} missing from {baseline_name} episodes",
                ch.uid
            );
        };
        if ch.seed != base.seed {
            bail!(
                "seed mismatch for {:?}: child={} != {baseline_name}={}",
                ch.uid,
                ch.seed,
                base.seed
            );
        }
        let c_ok = if condition == "multi" {
            ch.multi
        } else {
            ch.solo
        };
        let b_ok = if condition == "multi" {
            base.multi
        } else {
            base.solo
        };
        let bucket = match (c_ok, b_ok) {
            (true, true) => {
                both_pass += 1;
                0
            }
            (true, false) => {
                gains += 1;
                1
            }
            (false, true) => {
                losses += 1;
                2
            }
            (false, false) => {
                both_fail += 1;
                3
            }
        };

        let cat = if !base.category.is_empty() {
            &base.category
        } else {
            &ch.category
        };
        if !cat.is_empty() {
            by_category.entry(cat.clone()).or_default()[bucket] += 1;
        }
        if let Some(sub) = base.subregime.as_ref().or(ch.subregime.as_ref())
            && !sub.is_empty()
        {
            by_subregime.entry(sub.clone()).or_default()[bucket] += 1;
        }
        if let Some(ag) = base.agents.or(ch.agents) {
            by_agents.entry(ag.to_string()).or_default()[bucket] += 1;
        }
    }

    let n = child_episodes.len();
    let child_solved = both_pass + gains;
    let base_solved = both_pass + losses;
    let mc: PairedMcNemarResult = paired_mcnemar_exact(gains, losses)?;

    let fmt_group =
        |tbl: BTreeMap<String, [usize; 4]>| -> Result<BTreeMap<String, GroupPairSummary>> {
            let mut out = BTreeMap::new();
            for (k, [bp, g, l, bf]) in tbl {
                let tot = bp + g + l + bf;
                let m = paired_mcnemar_exact(g, l)?;
                out.insert(
                    k,
                    GroupPairSummary {
                        episodes: tot,
                        child: bp + g,
                        baseline: bp + l,
                        both_pass: bp,
                        gains: g,
                        losses: l,
                        both_fail: bf,
                        ties: bp + bf,
                        net_gains: g as isize - l as isize,
                        delta_rate: if tot > 0 {
                            (g as f64 - l as f64) / tot as f64
                        } else {
                            0.0
                        },
                        p_one_sided: m.p_one_sided,
                    },
                );
            }
            Ok(out)
        };

    Ok(PairedBaselineComparison {
        baseline_name: baseline_name.to_string(),
        condition: condition.to_string(),
        episodes: n,
        child: child_solved,
        baseline: base_solved,
        child_rate: if n > 0 {
            child_solved as f64 / n as f64
        } else {
            0.0
        },
        baseline_rate: if n > 0 {
            base_solved as f64 / n as f64
        } else {
            0.0
        },
        delta_rate: if n > 0 {
            (gains as f64 - losses as f64) / n as f64
        } else {
            0.0
        },
        both_pass,
        gains,
        losses,
        both_fail,
        ties: both_pass + both_fail,
        discordant: gains + losses,
        net_gains: gains as isize - losses as isize,
        exact_mcnemar_p_one_sided: mc.p_one_sided,
        exact_mcnemar_p_two_sided: mc.p_two_sided,
        by_category: fmt_group(by_category)?,
        by_subregime: fmt_group(by_subregime)?,
        by_agents: fmt_group(by_agents)?,
    })
}

/// Evaluate a 1-based group-sequential look against O'Brien-Fleming bounds.
pub fn evaluate_group_sequential_look(
    cohort_pairs: &[(usize, usize)],
    look_index: usize,
    bounds: &ObfBoundariesResult,
) -> Result<GroupSequentialLookResult> {
    if look_index == 0 || look_index > bounds.num_looks {
        bail!(
            "look_index must be in 1..={}, got {look_index}",
            bounds.num_looks
        );
    }
    let strat = stratified_exact_paired_test(cohort_pairs, None)?;
    let cmh = cmh_stratified_paired_test(cohort_pairs, false)?;
    let look_spec = &bounds.looks[look_index - 1];
    let crossed = strat.p_one_sided <= look_spec.p_threshold;
    let decision = if crossed {
        "stop_reject"
    } else if look_index < bounds.num_looks {
        "continue"
    } else {
        "fail_to_reject"
    };
    Ok(GroupSequentialLookResult {
        look: look_index,
        num_looks: bounds.num_looks,
        info_fraction: look_spec.info_fraction,
        p_threshold: look_spec.p_threshold,
        z_threshold: look_spec.z_threshold,
        incremental_alpha: look_spec.incremental_alpha,
        cumulative_alpha: look_spec.cumulative_alpha,
        stratified_exact_p: strat.p_one_sided,
        cmh_z: cmh.z,
        cmh_p: cmh.p_one_sided,
        total_gains: strat.total_gains,
        total_losses: strat.total_losses,
        total_discordant: strat.total_discordant,
        net_gains: strat.net_gains,
        crossed_boundary: crossed,
        decision: decision.to_string(),
    })
}

/// Power planner matching `paired_rules_val.py::plan_rules_val_power`.
pub fn plan_rules_val_power(
    p_disc: f64,
    delta_min: f64,
    power: f64,
    alpha: f64,
    episodes_per_cohort: usize,
    baseline_cohorts: usize,
) -> Result<ValPowerPlan> {
    plan_val_power(
        p_disc,
        delta_min,
        power,
        alpha,
        episodes_per_cohort,
        baseline_cohorts,
        4000,
    )
}

/// Zero-GPU sanity control: pair `rules.py` (`rules_choice`) against itself on identical entries.
/// Must yield exact `0` discordant pairs on both `multi` and `solo`.
pub fn run_rules_vs_rules_control(entries: &[PoolEntry], rust_parity_defer: bool) -> Result<Value> {
    let arm_a = evaluate_rules_reference_pool(entries, rust_parity_defer, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let arm_b = evaluate_rules_reference_pool(entries, rust_parity_defer, true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let eps_a: Vec<PairedEpisodeOutcome> = arm_a
        .episodes_detail
        .unwrap_or_default()
        .iter()
        .map(Into::into)
        .collect();
    let eps_b: Vec<PairedEpisodeOutcome> = arm_b
        .episodes_detail
        .unwrap_or_default()
        .iter()
        .map(Into::into)
        .collect();
    let multi = pair_child_vs_baseline(&eps_a, &eps_b, "rules", "multi")?;
    let solo = pair_child_vs_baseline(&eps_a, &eps_b, "rules", "solo")?;
    let zero_discordant = multi.discordant == 0 && solo.discordant == 0;
    Ok(json!({
        "control": "rules_vs_rules",
        "rust_parity_defer": rust_parity_defer,
        "episodes": entries.len(),
        "multi": multi,
        "solo": solo,
        "zero_discordant": zero_discordant,
    }))
}

/// Evaluate `always_prefer_request` baseline per episode (`multi` + `solo`).
pub fn evaluate_apr_episodes(
    entries: &[PoolEntry],
    rust_parity_defer: bool,
    max_steps: usize,
) -> Result<Vec<PairedEpisodeOutcome>> {
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let run_cond = |solo: bool| -> Result<bool> {
            let scn = if solo {
                single_agent(&entry.scenario)
            } else {
                entry.scenario.clone()
            };
            let wcfg = WorldConfig {
                policy: PolicyMode::External,
                comm: CommMode::Rules,
                memory: MemoryMode::Adapter,
                interventions: entry.interventions.clone(),
                seed: entry.seed,
                rust_parity_defer,
                ..WorldConfig::default()
            }
            .with_knobs(&entry.knobs);
            let mut world = World::new(&scn, wcfg).map_err(|e| anyhow::anyhow!("{e}"))?;
            world.start();
            for _ in 0..max_steps {
                let Some(pending) = world
                    .run_until_pending()
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                else {
                    break;
                };
                match pending.kind {
                    PendingKind::Decision => {
                        let ch = always_prefer_request_choice(&pending.packet, &pending.candidates);
                        world
                            .resolve_decision(&pending, ch)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                    }
                    PendingKind::Comm => {
                        let raw = world
                            .rules_comm(&pending)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                        world
                            .resolve_comm(&pending, raw)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                    }
                }
            }
            Ok(world.outcome().all_correct)
        };
        let multi = run_cond(false)?;
        let solo = run_cond(true)?;
        out.push(PairedEpisodeOutcome {
            uid: entry.uid.clone(),
            seed: entry.seed,
            multi,
            solo,
            category: entry.category.clone(),
            subregime: entry.subregime.clone(),
            agents: Some(entry.scenario.agents.len()),
        });
    }
    Ok(out)
}

/// Evaluate a child policy (via [`ScoringBackend`] + optional [`ResidualHead`]) against BOTH
/// `rules` (`rules_choice`) and `always_prefer_request` across cohorts, returning exact stratified
/// p-values (`p1`, `p2`) + Holm-Bonferroni correction.
pub fn evaluate_child_vs_baselines_cohorts<B: ScoringBackend>(
    cohorts: &[(usize, u64, Vec<PoolEntry>)],
    backend: B,
    residual: Option<ResidualHead>,
    rust_parity_defer: bool,
    alpha: f64,
    num_looks: usize,
) -> Result<PairedRulesValReport> {
    if cohorts.is_empty() {
        bail!("cohorts must not be empty");
    }
    let mut scorer = PolicyScorer::new(backend, residual, None)?;
    let mut rows = Vec::with_capacity(cohorts.len());

    for (idx, seed, entries) in cohorts {
        let rules_eval = evaluate_rules_reference_pool(entries, rust_parity_defer, true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let rules_eps: Vec<PairedEpisodeOutcome> = rules_eval
            .episodes_detail
            .unwrap_or_default()
            .iter()
            .map(Into::into)
            .collect();
        let apr_eps = evaluate_apr_episodes(entries, rust_parity_defer, 256)?;

        let mut child_eps = Vec::with_capacity(entries.len());
        for entry in entries {
            let wcfg = WorldConfig {
                policy: PolicyMode::External,
                comm: CommMode::Rules,
                memory: MemoryMode::Adapter,
                interventions: entry.interventions.clone(),
                seed: entry.seed,
                rust_parity_defer,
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
                "val",
                wcfg.clone(),
                false,
                false,
            )?;
            let (s_rep, _, _, _, _) = scorer.run_episode(
                &entry.uid,
                entry.seed,
                &entry.category,
                entry.subregime.as_deref(),
                &entry.scenario,
                "solo",
                "val",
                wcfg,
                false,
                false,
            )?;
            child_eps.push(PairedEpisodeOutcome {
                uid: entry.uid.clone(),
                seed: entry.seed,
                multi: m_rep.success,
                solo: s_rep.success,
                category: entry.category.clone(),
                subregime: entry.subregime.clone(),
                agents: Some(entry.scenario.agents.len()),
            });
        }

        let multi_vs_rules = pair_child_vs_baseline(&child_eps, &rules_eps, "rules", "multi")?;
        let solo_vs_rules = pair_child_vs_baseline(&child_eps, &rules_eps, "rules", "solo")?;
        let multi_vs_apr =
            pair_child_vs_baseline(&child_eps, &apr_eps, "always_prefer_request", "multi")?;
        let solo_vs_apr =
            pair_child_vs_baseline(&child_eps, &apr_eps, "always_prefer_request", "solo")?;

        rows.push(PairedRulesCohortRow {
            index: *idx,
            seed: *seed,
            multi_vs_rules,
            solo_vs_rules,
            multi_vs_apr,
            solo_vs_apr,
        });
    }

    aggregate_paired_rules_cohorts(rows, alpha, num_looks, None)
}

/// Aggregate per-cohort paired comparisons against `rules` (`p1`) and `always_prefer_request` (`p2`)
/// using exact stratified paired tests + Holm-Bonferroni + O'Brien-Fleming bounds.
pub fn aggregate_paired_rules_cohorts(
    mut cohorts: Vec<PairedRulesCohortRow>,
    alpha: f64,
    num_looks: usize,
    look_index: Option<usize>,
) -> Result<PairedRulesValReport> {
    if cohorts.is_empty() {
        bail!("cohorts must not be empty");
    }
    cohorts.sort_by_key(|c| c.index);

    let rules_multi_pairs: Vec<(usize, usize)> = cohorts
        .iter()
        .map(|c| (c.multi_vs_rules.gains, c.multi_vs_rules.losses))
        .collect();
    let apr_multi_pairs: Vec<(usize, usize)> = cohorts
        .iter()
        .map(|c| (c.multi_vs_apr.gains, c.multi_vs_apr.losses))
        .collect();
    let rules_solo_pairs: Vec<(usize, usize)> = cohorts
        .iter()
        .map(|c| (c.solo_vs_rules.gains, c.solo_vs_rules.losses))
        .collect();
    let apr_solo_pairs: Vec<(usize, usize)> = cohorts
        .iter()
        .map(|c| (c.solo_vs_apr.gains, c.solo_vs_apr.losses))
        .collect();

    let p1_vs_rules = stratified_exact_paired_test(&rules_multi_pairs, None)?;
    let p2_vs_apr = stratified_exact_paired_test(&apr_multi_pairs, None)?;
    let holm = holm_bonferroni(&[p1_vs_rules.p_one_sided, p2_vs_apr.p_one_sided], alpha)?;
    let both_baselines_beaten = holm.rejected.len() == 2 && holm.rejected[0] && holm.rejected[1];

    let solo_vs_rules_strat = stratified_exact_paired_test(&rules_solo_pairs, None)?;
    let solo_vs_apr_strat = stratified_exact_paired_test(&apr_solo_pairs, None)?;

    let rules_deltas: Vec<f64> = cohorts
        .iter()
        .map(|c| c.multi_vs_rules.delta_rate)
        .collect();
    let apr_deltas: Vec<f64> = cohorts.iter().map(|c| c.multi_vs_apr.delta_rate).collect();

    let eff_looks = num_looks.max(1);
    let bounds = obrien_fleming_boundaries(eff_looks, alpha, None)?;
    let eff_look = look_index.unwrap_or(eff_looks);
    let gs_rules = evaluate_group_sequential_look(&rules_multi_pairs, eff_look, &bounds)?;
    let total_episodes: usize = cohorts.iter().map(|c| c.multi_vs_rules.episodes).sum();

    Ok(PairedRulesValReport {
        format: PAIRED_RULES_FORMAT.to_string(),
        num_cohorts: cohorts.len(),
        total_episodes,
        alpha,
        p1_vs_rules,
        p2_vs_apr,
        holm_bonferroni: holm,
        both_baselines_beaten,
        solo_vs_rules_strat,
        solo_vs_apr_strat,
        multi_vs_rules_t95: cohort_t95_ci(&rules_deltas),
        multi_vs_apr_t95: cohort_t95_ci(&apr_deltas),
        obrien_fleming: bounds,
        group_sequential_rules: gs_rules,
        cohorts,
        teacher_calls: 0,
        optimizer_updates: 0,
    })
}

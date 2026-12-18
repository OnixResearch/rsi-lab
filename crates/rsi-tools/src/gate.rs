//! Pure-Rust Option A Compounding RSI Gate (`#100`, `#115`, AGENTS.md).
//!
//! Evaluates the prospective Round 8+ Compounding RSI Gate over paired cohorts
//! and paired solo rollouts with Student-t95 confidence interval statistics
//! and canonical SHA-256 verdict receipts (`sha2`). Zero teacher calls,
//! zero optimizer updates.

use crate::ablation::{T95Summary, t95_summary};
use crate::custody::sha256_bytes;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const OPTION_A_GATE_SCHEMA: &str = "rwkv-clm-option-a-gate/1";

/// Standard Option A cohort count (8 cohorts x 24 episodes = 192 fresh VAL scenarios).
pub const OPTION_A_STANDARD_COHORTS: usize = 8;

/// Outcome of one paired evaluation cohort.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CohortOutcome {
    pub cohort_index: usize,
    #[serde(default)]
    pub episodes: usize,
    #[serde(default)]
    pub child_multi_scores: Vec<f64>,
    #[serde(default)]
    pub parent_multi_scores: Vec<f64>,
    #[serde(default)]
    pub multi_deltas: Vec<f64>,
    #[serde(default)]
    pub mean_delta: Option<f64>,
    #[serde(default)]
    pub paired_gains: usize,
    #[serde(default)]
    pub paired_losses: usize,
    #[serde(default)]
    pub paired_ties: usize,
    #[serde(default)]
    pub child_solo_scores: Vec<f64>,
    #[serde(default)]
    pub parent_solo_scores: Vec<f64>,
    #[serde(default)]
    pub solo_deltas: Vec<f64>,
    #[serde(default)]
    pub paired_solo_losses: usize,
}

impl CohortOutcome {
    /// Construct a cohort outcome from a precomputed mean delta.
    pub fn from_mean_delta(cohort_index: usize, mean_delta: f64) -> Self {
        Self {
            cohort_index,
            episodes: 0,
            child_multi_scores: Vec::new(),
            parent_multi_scores: Vec::new(),
            multi_deltas: Vec::new(),
            mean_delta: Some(mean_delta),
            paired_gains: if mean_delta > 1e-12 { 1 } else { 0 },
            paired_losses: if mean_delta < -1e-12 { 1 } else { 0 },
            paired_ties: if mean_delta.abs() <= 1e-12 { 1 } else { 0 },
            child_solo_scores: Vec::new(),
            parent_solo_scores: Vec::new(),
            solo_deltas: Vec::new(),
            paired_solo_losses: 0,
        }
    }

    /// Construct a cohort outcome from per-episode multi deltas.
    pub fn from_deltas(cohort_index: usize, multi_deltas: Vec<f64>) -> Self {
        let n = multi_deltas.len();
        let mean = if n > 0 {
            Some(multi_deltas.iter().sum::<f64>() / (n as f64))
        } else {
            None
        };
        let gains = multi_deltas.iter().filter(|&&d| d > 1e-12).count();
        let losses = multi_deltas.iter().filter(|&&d| d < -1e-12).count();
        let ties = n.saturating_sub(gains + losses);
        Self {
            cohort_index,
            episodes: n,
            child_multi_scores: Vec::new(),
            parent_multi_scores: Vec::new(),
            multi_deltas,
            mean_delta: mean,
            paired_gains: gains,
            paired_losses: losses,
            paired_ties: ties,
            child_solo_scores: Vec::new(),
            parent_solo_scores: Vec::new(),
            solo_deltas: Vec::new(),
            paired_solo_losses: 0,
        }
    }

    /// Construct a cohort outcome from paired episode scores.
    pub fn from_scores(
        cohort_index: usize,
        child_multi: Vec<f64>,
        parent_multi: Vec<f64>,
    ) -> Result<Self> {
        if child_multi.len() != parent_multi.len() {
            bail!(
                "cohort {cohort_index}: child scores len ({}) != parent scores len ({})",
                child_multi.len(),
                parent_multi.len()
            );
        }
        let n = child_multi.len();
        let mut deltas = Vec::with_capacity(n);
        let mut gains = 0usize;
        let mut losses = 0usize;
        let mut ties = 0usize;
        for (&c, &p) in child_multi.iter().zip(parent_multi.iter()) {
            let diff = c - p;
            deltas.push(diff);
            if diff > 1e-12 {
                gains += 1;
            } else if diff < -1e-12 {
                losses += 1;
            } else {
                ties += 1;
            }
        }
        let mean = if n > 0 {
            Some(deltas.iter().sum::<f64>() / (n as f64))
        } else {
            None
        };
        Ok(Self {
            cohort_index,
            episodes: n,
            child_multi_scores: child_multi,
            parent_multi_scores: parent_multi,
            multi_deltas: deltas,
            mean_delta: mean,
            paired_gains: gains,
            paired_losses: losses,
            paired_ties: ties,
            child_solo_scores: Vec::new(),
            parent_solo_scores: Vec::new(),
            solo_deltas: Vec::new(),
            paired_solo_losses: 0,
        })
    }

    /// Resolve or compute the effective mean delta for this cohort.
    pub fn effective_mean_delta(&self) -> Result<f64> {
        if let Some(m) = self.mean_delta {
            return Ok(m);
        }
        if !self.multi_deltas.is_empty() {
            return Ok(self.multi_deltas.iter().sum::<f64>() / (self.multi_deltas.len() as f64));
        }
        if !self.child_multi_scores.is_empty()
            && self.child_multi_scores.len() == self.parent_multi_scores.len()
        {
            let sum: f64 = self
                .child_multi_scores
                .iter()
                .zip(self.parent_multi_scores.iter())
                .map(|(c, p)| c - p)
                .sum();
            return Ok(sum / (self.child_multi_scores.len() as f64));
        }
        bail!(
            "cohort {}: no deltas, scores, or mean_delta provided",
            self.cohort_index
        );
    }
}

/// Input payload for Option A Compounding RSI Gate evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptionAGateInput {
    #[serde(default)]
    pub round: usize,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub child_id: Option<String>,
    pub cohorts: Vec<CohortOutcome>,
    #[serde(default)]
    pub solo_deltas: Vec<f64>,
    #[serde(default)]
    pub child_solo_scores: Vec<f64>,
    #[serde(default)]
    pub parent_solo_scores: Vec<f64>,
    #[serde(default)]
    pub paired_solo_losses: Option<usize>,
}

impl OptionAGateInput {
    /// Convenience helper for building input from slice of cohort means and solo metrics.
    pub fn from_cohort_means(
        cohort_means: &[f64],
        solo_diffs: &[f64],
        paired_solo_losses: usize,
    ) -> Self {
        let cohorts = cohort_means
            .iter()
            .enumerate()
            .map(|(idx, &m)| CohortOutcome::from_mean_delta(idx, m))
            .collect();
        Self {
            round: 8,
            parent_id: None,
            child_id: None,
            cohorts,
            solo_deltas: solo_diffs.to_vec(),
            child_solo_scores: Vec::new(),
            parent_solo_scores: Vec::new(),
            paired_solo_losses: Some(paired_solo_losses),
        }
    }
}

/// Structured verdict of Option A Compounding RSI Gate evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptionAGateVerdict {
    pub advance: bool,
    pub verdict: String,
    pub round: usize,
    pub parent_id: Option<String>,
    pub child_id: Option<String>,
    pub cohort_deltas: Vec<f64>,
    pub positive_cohorts: usize,
    pub negative_cohorts: usize,
    pub zero_cohorts: usize,
    pub t95_summary: T95Summary,
    pub ci95_lower: f64,
    pub ci95_upper: f64,
    pub total_multi_gains: usize,
    pub total_multi_losses: usize,
    pub total_multi_ties: usize,
    pub net_multi_gains: i64,
    pub net_solo_gains: f64,
    pub paired_solo_losses: usize,
    pub clauses: BTreeMap<String, bool>,
    pub failed_clauses: Vec<String>,
    pub receipt_sha256: String,
}

/// Evaluates the exact Round 8+ Option A Compounding RSI Gate:
/// 1. `ci95_t[0] > 0.0` (strictly positive paired cohort-mean Student-t95 lower bound),
/// 2. `positive_cohorts >= 4` (out of 8),
/// 3. `negative_cohorts <= 1`,
/// 4. `solo_child >= solo_parent` (`net_solo_gains >= 0`),
/// 5. `paired_solo_losses <= 1`.
pub fn evaluate_option_a_gate(input: &OptionAGateInput) -> Result<OptionAGateVerdict> {
    if input.cohorts.len() < 2 {
        bail!(
            "Option A gate evaluation requires at least 2 cohorts for Student-t95 CI (standard is 8, received {})",
            input.cohorts.len()
        );
    }

    // 1. Extract per-cohort mean deltas and counts
    let mut cohort_deltas = Vec::with_capacity(input.cohorts.len());
    let mut total_multi_gains = 0usize;
    let mut total_multi_losses = 0usize;
    let mut total_multi_ties = 0usize;

    for c in &input.cohorts {
        let delta = c.effective_mean_delta()?;
        cohort_deltas.push(delta);
        total_multi_gains += c.paired_gains;
        total_multi_losses += c.paired_losses;
        total_multi_ties += c.paired_ties;
    }

    let positive_cohorts = cohort_deltas.iter().filter(|&&d| d > 1e-12).count();
    let negative_cohorts = cohort_deltas.iter().filter(|&&d| d < -1e-12).count();
    let zero_cohorts = cohort_deltas.len() - positive_cohorts - negative_cohorts;
    let net_multi_gains = total_multi_gains as i64 - total_multi_losses as i64;

    // 2. Student-t95 summary over cohort mean deltas
    let summary = t95_summary(&cohort_deltas)?;
    let (ci95_lower, ci95_upper) = match summary.ci95_t {
        Some([lo, hi]) => (lo, hi),
        None => bail!("Student-t95 interval could not be calculated"),
    };

    // 3. Solo retention calculation
    let mut net_solo_gains = 0.0_f64;
    let mut paired_solo_losses = input.paired_solo_losses.unwrap_or(0);

    if !input.solo_deltas.is_empty() {
        net_solo_gains += input.solo_deltas.iter().sum::<f64>();
    } else if !input.child_solo_scores.is_empty()
        && input.child_solo_scores.len() == input.parent_solo_scores.len()
    {
        for (&c, &p) in input
            .child_solo_scores
            .iter()
            .zip(input.parent_solo_scores.iter())
        {
            net_solo_gains += c - p;
            if input.paired_solo_losses.is_none() && p >= 0.5 && c < p - 1e-6 {
                paired_solo_losses += 1;
            }
        }
    } else {
        // Aggregate from cohorts if provided per-cohort
        for c in &input.cohorts {
            if !c.solo_deltas.is_empty() {
                net_solo_gains += c.solo_deltas.iter().sum::<f64>();
            } else if !c.child_solo_scores.is_empty()
                && c.child_solo_scores.len() == c.parent_solo_scores.len()
            {
                for (&child_s, &parent_s) in
                    c.child_solo_scores.iter().zip(c.parent_solo_scores.iter())
                {
                    net_solo_gains += child_s - parent_s;
                    if input.paired_solo_losses.is_none()
                        && parent_s >= 0.5
                        && child_s < parent_s - 1e-6
                    {
                        paired_solo_losses += 1;
                    }
                }
            }
            if input.paired_solo_losses.is_none() {
                paired_solo_losses += c.paired_solo_losses;
            }
        }
    }

    // 4. Verify the 5 Option A Clauses
    // Clause 1: Paired cohort-mean Student-t95 lower bound strictly positive
    let clause_ci95_pos = ci95_lower > 0.0;
    // Clause 2: At least 4 of 8 strictly positive multi-agent cohorts
    let clause_min_pos = positive_cohorts >= 4;
    // Clause 3: At most 1 of 8 negative multi-agent cohorts
    let clause_max_neg = negative_cohorts <= 1;
    // Clause 4: Zero net solo regression (solo_child >= solo_parent)
    let clause_zero_solo_reg = net_solo_gains >= -1e-9;
    // Clause 5: At most 1 paired solo loss across all episodes
    let clause_max_solo_loss = paired_solo_losses <= 1;

    let mut clauses = BTreeMap::new();
    clauses.insert("ci95_lower_strictly_positive".to_string(), clause_ci95_pos);
    clauses.insert("minimum_four_positive_cohorts".to_string(), clause_min_pos);
    clauses.insert("maximum_one_negative_cohort".to_string(), clause_max_neg);
    clauses.insert("zero_net_solo_regression".to_string(), clause_zero_solo_reg);
    clauses.insert(
        "maximum_one_paired_solo_loss".to_string(),
        clause_max_solo_loss,
    );

    let mut failed_clauses = Vec::new();
    if !clause_ci95_pos {
        failed_clauses.push("ci95_lower_strictly_positive".to_string());
    }
    if !clause_min_pos {
        failed_clauses.push("minimum_four_positive_cohorts".to_string());
    }
    if !clause_max_neg {
        failed_clauses.push("maximum_one_negative_cohort".to_string());
    }
    if !clause_zero_solo_reg {
        failed_clauses.push("zero_net_solo_regression".to_string());
    }
    if !clause_max_solo_loss {
        failed_clauses.push("maximum_one_paired_solo_loss".to_string());
    }

    let advance = failed_clauses.is_empty();
    let verdict_str = if advance { "ADVANCE" } else { "REJECT" }.to_string();

    // 5. Canonical SHA-256 verdict receipt
    let receipt_payload = serde_json::json!({
        "schema": OPTION_A_GATE_SCHEMA,
        "round": input.round,
        "parent_id": input.parent_id,
        "child_id": input.child_id,
        "advance": advance,
        "verdict": verdict_str,
        "ci95_lower": ci95_lower,
        "ci95_upper": ci95_upper,
        "positive_cohorts": positive_cohorts,
        "negative_cohorts": negative_cohorts,
        "net_solo_gains": net_solo_gains,
        "paired_solo_losses": paired_solo_losses,
        "cohort_deltas": cohort_deltas,
        "failed_clauses": failed_clauses,
    });
    let receipt_bytes = serde_json::to_vec(&receipt_payload)?;
    let receipt_sha256 = sha256_bytes(&receipt_bytes);

    Ok(OptionAGateVerdict {
        advance,
        verdict: verdict_str,
        round: input.round,
        parent_id: input.parent_id.clone(),
        child_id: input.child_id.clone(),
        cohort_deltas,
        positive_cohorts,
        negative_cohorts,
        zero_cohorts,
        t95_summary: summary,
        ci95_lower,
        ci95_upper,
        total_multi_gains,
        total_multi_losses,
        total_multi_ties,
        net_multi_gains,
        net_solo_gains,
        paired_solo_losses,
        clauses,
        failed_clauses,
        receipt_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_option_a_gate_advances_when_all_five_clauses_met() {
        let cohort_means = [0.08, 0.09, 0.07, 0.10, 0.06, 0.08, 0.07, 0.09];
        let solo_diffs = [0.0, 0.0, 0.0, 1.0, 0.0];
        let paired_solo_losses = 0;

        let input =
            OptionAGateInput::from_cohort_means(&cohort_means, &solo_diffs, paired_solo_losses);
        let verdict = evaluate_option_a_gate(&input).expect("evaluation succeeds");

        assert!(verdict.advance);
        assert_eq!(verdict.verdict, "ADVANCE");
        assert!(verdict.ci95_lower > 0.0);
        assert_eq!(verdict.positive_cohorts, 8);
        assert_eq!(verdict.negative_cohorts, 0);
        assert!(verdict.net_solo_gains >= 0.0);
        assert_eq!(verdict.paired_solo_losses, 0);
        assert!(verdict.failed_clauses.is_empty());
        assert_eq!(verdict.receipt_sha256.len(), 64);
        assert!(verdict.clauses.values().all(|&v| v));
    }

    #[test]
    fn test_option_a_clause_1_ci95_lower_positive_rejection() {
        // Cohort means that cross zero or have non-positive lower bound
        let neutral_cohorts = [0.01, -0.01, 0.02, -0.02, 0.00, 0.01, -0.01, 0.00];
        let input = OptionAGateInput::from_cohort_means(&neutral_cohorts, &[0.0], 0);
        let verdict = evaluate_option_a_gate(&input).unwrap();

        assert!(!verdict.advance);
        assert_eq!(verdict.verdict, "REJECT");
        assert!(verdict.ci95_lower <= 0.0);
        assert!(
            verdict
                .failed_clauses
                .contains(&"ci95_lower_strictly_positive".to_string())
        );
        assert!(!verdict.clauses["ci95_lower_strictly_positive"]);
    }

    #[test]
    fn test_option_a_clause_2_minimum_four_positive_cohorts_rejection() {
        // Only 3 positive cohorts out of 8
        let few_pos = [0.05, 0.04, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0];
        let input = OptionAGateInput::from_cohort_means(&few_pos, &[0.0], 0);
        let verdict = evaluate_option_a_gate(&input).unwrap();

        assert!(!verdict.advance);
        assert_eq!(verdict.positive_cohorts, 3);
        assert!(
            verdict
                .failed_clauses
                .contains(&"minimum_four_positive_cohorts".to_string())
        );
        assert!(!verdict.clauses["minimum_four_positive_cohorts"]);
    }

    #[test]
    fn test_option_a_clause_3_maximum_one_negative_cohort_rejection() {
        // 2 negative cohorts out of 8
        let two_neg = [0.12, 0.10, 0.11, 0.09, 0.08, 0.07, -0.02, -0.03];
        let input = OptionAGateInput::from_cohort_means(&two_neg, &[0.0], 0);
        let verdict = evaluate_option_a_gate(&input).unwrap();

        assert!(!verdict.advance);
        assert_eq!(verdict.negative_cohorts, 2);
        assert!(
            verdict
                .failed_clauses
                .contains(&"maximum_one_negative_cohort".to_string())
        );
        assert!(!verdict.clauses["maximum_one_negative_cohort"]);
    }

    #[test]
    fn test_option_a_clause_4_zero_net_solo_regression_rejection() {
        let passing_cohorts = [0.08, 0.09, 0.07, 0.10, 0.06, 0.08, 0.07, 0.09];
        // Net solo loss
        let input = OptionAGateInput::from_cohort_means(&passing_cohorts, &[-0.5], 0);
        let verdict = evaluate_option_a_gate(&input).unwrap();

        assert!(!verdict.advance);
        assert!(verdict.net_solo_gains < 0.0);
        assert!(
            verdict
                .failed_clauses
                .contains(&"zero_net_solo_regression".to_string())
        );
        assert!(!verdict.clauses["zero_net_solo_regression"]);
    }

    #[test]
    fn test_option_a_clause_5_maximum_one_paired_solo_loss_rejection() {
        let passing_cohorts = [0.08, 0.09, 0.07, 0.10, 0.06, 0.08, 0.07, 0.09];
        // 2 paired solo losses
        let input = OptionAGateInput::from_cohort_means(&passing_cohorts, &[0.0], 2);
        let verdict = evaluate_option_a_gate(&input).unwrap();

        assert!(!verdict.advance);
        assert_eq!(verdict.paired_solo_losses, 2);
        assert!(
            verdict
                .failed_clauses
                .contains(&"maximum_one_paired_solo_loss".to_string())
        );
        assert!(!verdict.clauses["maximum_one_paired_solo_loss"]);
    }

    #[test]
    fn test_option_a_boundary_conditions() {
        // Exactly 4 positive cohorts, 1 negative cohort, 3 zero cohorts, net solo = 0.0, paired solo loss = 1
        // Make sure CI lower bound stays > 0
        let boundary_cohorts = [0.15, 0.14, 0.13, 0.12, 0.0, 0.0, 0.0, -0.005];
        let input = OptionAGateInput::from_cohort_means(&boundary_cohorts, &[0.0], 1);
        let verdict = evaluate_option_a_gate(&input).unwrap();

        assert_eq!(verdict.positive_cohorts, 4);
        assert_eq!(verdict.negative_cohorts, 1);
        assert_eq!(verdict.zero_cohorts, 3);
        assert_eq!(verdict.paired_solo_losses, 1);
        assert!(verdict.ci95_lower > 0.0);
        assert!(verdict.advance);
    }

    #[test]
    fn test_option_a_from_scores_and_receipt_determinism() {
        let child_scores = vec![1.0, 1.0, 0.8, 0.5];
        let parent_scores = vec![0.5, 1.0, 0.7, 0.5];
        let cohort = CohortOutcome::from_scores(0, child_scores, parent_scores).unwrap();
        assert_eq!(cohort.paired_gains, 2);
        assert_eq!(cohort.paired_losses, 0);
        assert_eq!(cohort.paired_ties, 2);

        let input1 = OptionAGateInput::from_cohort_means(
            &[0.1, 0.12, 0.09, 0.11, 0.08, 0.10, 0.13, 0.09],
            &[0.0],
            0,
        );
        let input2 = input1.clone();
        let v1 = evaluate_option_a_gate(&input1).unwrap();
        let v2 = evaluate_option_a_gate(&input2).unwrap();
        assert_eq!(v1.receipt_sha256, v2.receipt_sha256);
    }
}

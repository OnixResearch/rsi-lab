//! Pure-Rust empirical counterfactual candidate credit assignment (`#107`, matching
//! `sim/plan_exec.py:COUNTERFACTUAL_WEIGHTS`) and direct `swarm_core::policy::decision`
//! parity verification (`#116`). Zero calls to symbolic rule tables (`rules_calls = 0`,
//! `teacher_calls = 0`, `model_forwards = 0`).

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use swarm_core::policy::decision::DecisionPolicy;

pub const COUNTERFACTUAL_FORMAT: &str = "rwkv-clm-empirical-counterfactual/1";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProgressTerms {
    #[serde(default)]
    pub roots_correct: f64,
    #[serde(default)]
    pub roots_premature: f64,
    #[serde(default)]
    pub subtasks_ok: f64,
    #[serde(default)]
    pub subtasks_bad: f64,
    #[serde(default)]
    pub stale_resolved: f64,
    #[serde(default)]
    pub facts_discovered: f64,
    #[serde(default)]
    pub facts_fetched: f64,
    #[serde(default)]
    pub findings_shared: f64,
    #[serde(default)]
    pub deliveries: f64,
    #[serde(default)]
    pub invalid: f64,
    #[serde(default)]
    pub messages: f64,
}

impl ProgressTerms {
    /// Exact weighted gain matching `sim/plan_exec.py:COUNTERFACTUAL_WEIGHTS`, rounded to 6 decimals.
    pub fn weighted_gain(&self) -> f64 {
        let raw = 10.0 * self.roots_correct - 10.0 * self.roots_premature + 3.0 * self.subtasks_ok
            - 3.0 * self.subtasks_bad
            + 2.0 * self.stale_resolved
            + 1.0 * self.facts_discovered
            + 0.5 * self.facts_fetched
            + 1.0 * self.findings_shared
            + 0.1 * self.deliveries
            - 1.0 * self.invalid
            - 0.001 * self.messages;
        (raw * 1_000_000.0).round() / 1_000_000.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateBranchInput {
    pub kind: String,
    pub terms: ProgressTerms,
    #[serde(default)]
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CounterfactualRequest {
    pub branches: Vec<CandidateBranchInput>,
    pub chosen: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CounterfactualResult {
    pub format: String,
    pub source: String,
    pub scores: Vec<f64>,
    pub best: Option<usize>,
    pub chosen: Option<usize>,
    pub preferred: Option<usize>,
    pub regret: f64,
    pub teacher_calls: usize,
    pub rules_calls: usize,
    pub model_forwards: usize,
}

/// Rank offered candidates purely from observed environment/verifier progress transitions.
pub fn score_counterfactual(req: &CounterfactualRequest) -> Result<CounterfactualResult> {
    if req.branches.is_empty() {
        bail!("counterfactual: empty candidate branches");
    }
    let scores: Vec<f64> = req
        .branches
        .iter()
        .map(|b| b.terms.weighted_gain())
        .collect();
    // Tie-break toward lowest candidate index (identical to Python `max(..., key=lambda i: (scores[i], -i))`).
    let mut best_i = 0usize;
    let mut best_s = scores[0];
    for (i, &s) in scores.iter().enumerate().skip(1) {
        if s > best_s {
            best_s = s;
            best_i = i;
        }
    }
    let preferred = match req.chosen {
        Some(ch) if ch < scores.len() && scores[best_i] > scores[ch] + 1e-9 => Some(best_i),
        _ => None,
    };
    let regret = match (preferred, req.chosen) {
        (Some(p), Some(ch)) => ((scores[p] - scores[ch]) * 1_000_000.0).round() / 1_000_000.0,
        _ => 0.0,
    };
    Ok(CounterfactualResult {
        format: COUNTERFACTUAL_FORMAT.to_string(),
        source: "counterfactual".to_string(),
        scores,
        best: Some(best_i),
        chosen: req.chosen,
        preferred,
        regret,
        teacher_calls: 0,
        rules_calls: 0,
        model_forwards: 0,
    })
}

/// Verify the real Rust `swarm_core::policy::decision::DecisionPolicy` default gating flags
/// so Python `rust_parity_defer` stays anchored to Rust ground truth (`#116`).
pub fn runtime_decision_policy_defaults() -> serde_json::Value {
    let pol = DecisionPolicy::default();
    serde_json::json!({
        "defer_while_proposal_live": pol.defer_while_proposal_live,
        "actionable_margin": pol.actionable_margin,
        "commands_for_coordinators": pol.commands_for_coordinators,
        "max_packet_evidence_bytes": pol.max_packet_evidence_bytes,
        "rust_parity_anchor": "swarm_core::policy::decision::DecisionPolicy",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counterfactual_penalizes_premature_complete_and_prefers_verified_progress() {
        let req = CounterfactualRequest {
            chosen: Some(0),
            branches: vec![
                CandidateBranchInput {
                    kind: "defer".into(),
                    terms: ProgressTerms::default(),
                    elapsed_ms: 50,
                },
                CandidateBranchInput {
                    kind: "search_local".into(),
                    terms: ProgressTerms {
                        facts_discovered: 1.0,
                        facts_fetched: 1.0,
                        ..Default::default()
                    },
                    elapsed_ms: 120,
                },
                CandidateBranchInput {
                    kind: "complete".into(),
                    terms: ProgressTerms {
                        roots_premature: 1.0,
                        ..Default::default()
                    },
                    elapsed_ms: 10,
                },
            ],
        };
        let res = score_counterfactual(&req).unwrap();
        assert_eq!(res.scores, vec![0.0, 1.5, -10.0]);
        assert_eq!(res.best, Some(1));
        assert_eq!(res.preferred, Some(1));
        assert!((res.regret - 1.5).abs() < 1e-9);
        assert_eq!(res.teacher_calls, 0);
        assert_eq!(res.rules_calls, 0);
        assert_eq!(res.model_forwards, 0);
    }

    #[test]
    fn decision_policy_defaults_match_rust_parity() {
        let v = runtime_decision_policy_defaults();
        assert_eq!(v["defer_while_proposal_live"], serde_json::json!(false));
    }
}

//! The opt-in defer-margin rule (`coordinator-defer-margin-arm`) versus plain argmax.
//!
//! Traces measured defer winning by a median 1.9-3.1 score points on the coordinator's first
//! decision after a worker completed, with the fact already `known` in the packet, so a bounded
//! rule - prefer an action when a fact is known and the best actionable candidate sits within a
//! few points of the deferral - is a candidate change.  These tests pin the rule's boundaries: it
//! swaps a deferral for an action that is on the table, never invents one, and does nothing
//! without a known fact or without the margin being set.
//!
//! docs/RESULTS.md, "Preregistered: an actionable-within-margin rule".

use swarm_core::policy::{CandidateAction, DecisionPolicy};
use swarm_model::{PacketFact, ScoreRequest};

fn candidate(kind: &str) -> CandidateAction {
    CandidateAction::new(kind, format!("{kind} now"))
}

fn request(known: bool) -> ScoreRequest {
    ScoreRequest {
        packet: swarm_model::DecisionPacket {
            question: "compile the report".into(),
            facts: vec![
                PacketFact {
                    key: "task.ready".into(),
                    value: "false".into(),
                },
                PacketFact {
                    key: "fact.mission_codename".into(),
                    value: if known { "known" } else { "missing" }.into(),
                },
            ],
            evidence: vec![],
        },
        candidates: vec![
            candidate("defer"),
            candidate("aggregate"),
            candidate("share_finding"),
            candidate("cancel_redundant"),
        ],
        view: None,
    }
}

fn policy(margin: Option<f32>) -> DecisionPolicy {
    DecisionPolicy {
        actionable_margin: margin,
        ..DecisionPolicy::default()
    }
}

/// Score selection exactly as `decide` does it: plain argmax or the margin rule.
fn chosen(p: &DecisionPolicy, request: ScoreRequest, scores: &[f32]) -> usize {
    let mut argmax = 0usize;
    for (i, score) in scores.iter().enumerate() {
        if *score > scores[argmax] {
            argmax = i;
        }
    }
    p.chosen_index(&request, scores, argmax)
}

#[tokio::test]
async fn a_known_fact_flips_a_narrow_deferral_to_the_actionable() {
    // defer 0.9 vs aggregate 0.1: margin 1.0 covers it, 0.5 does not.
    let scores = [0.9, 0.1, -0.4, -1.2];
    assert_eq!(
        chosen(&policy(None), request(true), &scores),
        0,
        "plain argmax defers"
    );
    assert_eq!(
        chosen(&policy(Some(1.0)), request(true), &scores),
        1,
        "within the margin the actionable wins"
    );
    assert_eq!(
        chosen(&policy(Some(0.5)), request(true), &scores),
        0,
        "outside the margin the deferral stands"
    );
}

#[tokio::test]
async fn without_a_known_fact_nothing_flips() {
    let scores = [0.9, 0.1, -0.4, -1.2];
    assert_eq!(
        chosen(&policy(Some(5.0)), request(false), &scores),
        0,
        "the rule needs a known fact; a missing one is not enough"
    );
}

#[tokio::test]
async fn a_clear_deferral_stands_and_a_clear_action_is_untouched() {
    // defer far ahead: even a huge margin measured from defer leaves aggregate behind it.
    let scores = [3.0, -3.0, -3.1, -3.2];
    assert_eq!(chosen(&policy(Some(2.0)), request(true), &scores), 0);
    // A non-actionable argmax (cancel_redundant) is never rewritten by the rule.
    let scores = [-2.0, -2.5, -2.6, 1.0];
    assert_eq!(chosen(&policy(Some(5.0)), request(true), &scores), 3);
}

/// Harbor's `fetch-retirement` task offers only `defer` and `fetch_evidence`, and the defer was
/// ahead by 6.05-6.84 points: `fetch_evidence` must count as actionable or the rule can never
/// fire there (docs/RESULTS.md, the defer-margin kinds arm).
#[tokio::test]
async fn fetching_evidence_counts_as_actionable() {
    let scores = [6.3, 0.0];
    let mut req = request(true);
    req.candidates = vec![candidate("defer"), candidate("fetch_evidence")];
    assert_eq!(
        chosen(&policy(None), req.clone(), &scores),
        0,
        "plain argmax defers"
    );
    assert_eq!(
        chosen(&policy(Some(7.0)), req, &scores),
        1,
        "within a seven-point margin the only forward move wins"
    );
}

#[test]
fn the_rule_is_off_by_default() {
    assert_eq!(DecisionPolicy::default().actionable_margin, None);
}

/// The margin is inclusive: a candidate exactly `margin` points behind the deferral is taken, and one
/// any further behind is not. The scores are exact in binary (0.5, 0.25, 0.2 with margin 0.25) so the
/// equality case is real, not an artefact of rounding.
#[tokio::test]
async fn a_candidate_exactly_at_the_margin_is_taken_and_one_beyond_it_is_not() {
    let scores = [0.5, 0.25, -1.0, -1.0];
    assert_eq!(
        chosen(&policy(Some(0.25)), request(true), &scores),
        1,
        "exactly `margin` behind the deferral must be taken"
    );
    let beyond = [0.5, 0.2, -1.0, -1.0];
    assert_eq!(
        chosen(&policy(Some(0.25)), request(true), &beyond),
        0,
        "0.30 behind a 0.25 margin must stay with the deferral"
    );
}

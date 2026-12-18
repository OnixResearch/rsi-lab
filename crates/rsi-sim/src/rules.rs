//! Exact mirror of `rules.py` (`rules-v4-env`) and `always_prefer_request_choice`.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Exact mirror of `swarm_model::CandidateAction` / Python candidate dict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateAction {
    pub kind: String,
    pub description: String,
    #[serde(default)]
    pub args: BTreeMap<String, String>,
}

/// One `{key, value}` entry in a `DecisionPacket`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PacketFact {
    pub key: String,
    pub value: String,
}

/// One `{reference, text}` entry in a `DecisionPacket`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PacketEvidence {
    pub reference: String,
    pub text: String,
}

/// Exact mirror of `swarm_model::DecisionPacket` / Python packet dict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionPacket {
    pub question: String,
    #[serde(default)]
    pub facts: Vec<PacketFact>,
    #[serde(default)]
    pub evidence: Vec<PacketEvidence>,
}

/// Look up the first fact matching `key` in `packet.facts`.
pub fn packet_fact<'a>(packet: &'a DecisionPacket, key: &str) -> Option<&'a str> {
    packet
        .facts
        .iter()
        .find(|f| f.key == key)
        .map(|f| f.value.as_str())
}

/// Exact `rules.py::rule_score` (`rules-v4-env`).
pub fn rule_score(packet: &DecisionPacket, c: &CandidateAction) -> f64 {
    let fact_status = c
        .args
        .get("fact")
        .and_then(|f| packet_fact(packet, &format!("fact.{f}")));
    match c.kind.as_str() {
        "cancel_redundant" => 6.0,
        "share_finding" => 5.5,
        "complete" => {
            if packet_fact(packet, "task.ready") == Some("true") {
                5.0
            } else {
                1.5
            }
        }
        "fetch_evidence" => 4.0,
        "search_local" => {
            let holdings = packet_fact(packet, "agent.holdings");
            let holds = c
                .args
                .get("topic")
                .is_some_and(|topic| holdings.is_some_and(|h| h.split(',').any(|t| t == topic)));
            3.0 + if holds { 0.5 } else { 0.0 }
        }
        "request_information" => {
            if let Some(needs) = c.args.get("needs")
                && needs
                    .split(',')
                    .any(|n| packet_fact(packet, &format!("fact.{n}")) != Some("known"))
            {
                return 0.3;
            }
            2.0 + if fact_status == Some("not_found_local") {
                1.0
            } else {
                0.0
            }
        }
        "aggregate" => 5.2,
        "assign_fact" | "reassign_fact" | "assign_subtask" => {
            if let Some(needs) = c.args.get("needs")
                && needs
                    .split(',')
                    .filter(|n| !n.is_empty())
                    .any(|n| packet_fact(packet, &format!("fact.{n}")) != Some("known"))
            {
                return 0.3;
            }
            if c.kind == "assign_subtask" {
                return 3.2;
            }
            let load: f64 = c
                .args
                .get("load")
                .and_then(|s| {
                    if s.is_empty() {
                        None
                    } else {
                        s.parse::<f64>().ok()
                    }
                })
                .unwrap_or(0.0);
            2.0 + if c.args.get("via").map(String::as_str) == Some("evidence_request") {
                0.25
            } else {
                0.0
            } - 0.05 * load.min(10.0)
        }
        "ask_status" => 0.6,
        "clone_self" => 2.6,
        "spawn_child" => {
            if c.args.get("actor").map(String::as_str) == Some("coordinator") {
                2.4
            } else {
                2.3
            }
        }
        "retire_child" => 0.55,
        "specialize" => 0.4,
        "run_command" => 4.8,
        "wait" => 0.5,
        "defer" => 0.25,
        _ => 0.0,
    }
}

/// Canonical JSON encoding of a `CandidateAction` matching `protocol.canonical_bytes(c)`:
/// sorted keys (`args`, `description`, `kind`), compact separators `( ",", ":" )`, UTF-8.
fn canonical_candidate_bytes(c: &CandidateAction) -> Vec<u8> {
    #[derive(Serialize)]
    struct CanonicalCand<'a> {
        args: &'a BTreeMap<String, String>,
        description: &'a str,
        kind: &'a str,
    }
    let cc = CanonicalCand {
        args: &c.args,
        description: &c.description,
        kind: &c.kind,
    };
    serde_json::to_vec(&cc).expect("CandidateAction serializes to JSON")
}

/// Exact `rules.py::tie_break(c)`: `0.01 * sha256(canonical_bytes(c))[0] / 255.0`.
pub fn tie_break(c: &CandidateAction) -> f64 {
    let digest = Sha256::digest(canonical_candidate_bytes(c));
    0.01 * f64::from(digest[0]) / 255.0
}

/// Exact `rules.py::rule_scores(packet, candidates)`.
pub fn rule_scores(packet: &DecisionPacket, candidates: &[CandidateAction]) -> Vec<f64> {
    candidates
        .iter()
        .map(|c| rule_score(packet, c) + tie_break(c))
        .collect()
}

/// Strict `>` argmax (ties -> lowest index), matching `policy.py::argmax_first`.
pub fn argmax_first(scores: &[f64]) -> usize {
    let mut best = 0usize;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    best
}

/// Exact `policy.py::rules_choice`.
pub fn rules_choice(packet: &DecisionPacket, candidates: &[CandidateAction]) -> usize {
    argmax_first(&rule_scores(packet, candidates))
}

/// Exact `parity.py::always_prefer_request_choice`:
/// identical to `rules.py` except unblocked `request_information` beats `search_local` (`+2.0`).
pub fn always_prefer_request_choice(
    packet: &DecisionPacket,
    candidates: &[CandidateAction],
) -> usize {
    let scores: Vec<f64> = candidates
        .iter()
        .map(|c| {
            let mut sc = rule_score(packet, c) + tie_break(c);
            if c.kind == "request_information" {
                let blocked = c.args.get("needs").is_some_and(|needs| {
                    needs
                        .split(',')
                        .any(|need| packet_fact(packet, &format!("fact.{need}")) != Some("known"))
                });
                if !blocked {
                    sc += 2.0;
                }
            }
            sc
        })
        .collect();
    argmax_first(&scores)
}

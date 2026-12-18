//! Factorized communication policy: send-or-not -> message type -> recipient(s) -> payload.
//!
//! Recipients are chosen by scoring the current peer descriptors (responsibilities,
//! holdings, availability, load), not by enumerating a recipient x type x payload catalog.
//! Payloads are built from templates and exact stored evidence; requests carry payload
//! items (exact evidence the task holds) chosen per [`PayloadMode`]. Modes:
//! `Deterministic` (rule table below, default), `Learned` (the backend's
//! `score_communication` heads choose gate/type/recipients/payload; see
//! `DecisionPolicy::decide`), `Disabled` (no peer communication at all; evaluation baseline).

use crate::protocol::*;
use crate::task::{Evidence, Task};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CommMode {
    /// Fixed rule table over descriptors. Always labelled as such in output.
    #[default]
    Deterministic,
    /// Backend `score_communication` (errors if the backend does not support it).
    Learned,
    /// Agents never message peers (only their own shards).
    Disabled,
}

impl CommMode {
    pub fn label(self) -> &'static str {
        match self {
            CommMode::Deterministic => "deterministic rules",
            CommMode::Learned => "learned (backend score_communication)",
            CommMode::Disabled => "disabled (no communication)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RequestKind {
    /// Peer takes on a subtask and reports Findings + Result.
    Delegate,
    /// Peer answers from its own shard with one EvidenceResponse.
    EvidenceRequest,
}

/// Which payload items a request carries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PayloadMode {
    /// Chosen by the communication mode: `deterministic` attaches exactly the requested
    /// fact's `needs` that the task holds (an oracle-style rule: it reads the placeholder
    /// list); `learned` attaches the items whose payload-head score is at least
    /// `payload_threshold`, best first, at most `Limits::max_payload_items`.
    #[default]
    Policy,
    /// Never attach payload items (ablation).
    None,
    /// Attach every held item (ablation: payload byte cost without selection).
    All,
}

impl PayloadMode {
    pub fn label(self) -> &'static str {
        match self {
            PayloadMode::Policy => "policy",
            PayloadMode::None => "none",
            PayloadMode::All => "all",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlannedRequest {
    pub recipient: AgentId,
    pub kind: RequestKind,
    pub score: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CommPlan {
    NoSend {
        reason: &'static str,
    },
    /// Some peer covers the topic but none is currently reachable; retry later.
    PeersUnavailable,
    Send(Vec<PlannedRequest>),
}

#[derive(Clone, Debug)]
pub struct CommunicationPolicy {
    pub mode: CommMode,
    /// Peers scoring within this margin of the best are treated as equally plausible
    /// sources (used for hedged requests when a fact allows several sources).
    pub hedge_margin: f32,
    pub max_refs: u16,
    pub payload: PayloadMode,
    /// Learned payload head: attach items with raw score >= this.
    pub payload_threshold: f32,
}

impl Default for CommunicationPolicy {
    fn default() -> Self {
        Self {
            mode: CommMode::Deterministic,
            hedge_margin: 0.25,
            max_refs: 4,
            payload: PayloadMode::Policy,
            payload_threshold: 0.0,
        }
    }
}

/// Truncates to at most `max` bytes on a char boundary.
pub fn truncate(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Keeps the keys of items the task actually holds whose exact text fits the per-item
/// limit (evidence is never truncated), in order, without duplicates, at most
/// `max_payload_items`.
pub fn validate_payload(
    keys: &[String],
    held: &[PayloadItem],
    limits: &crate::limits::Limits,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for k in keys {
        let ok = held
            .iter()
            .any(|h| &h.fact == k && h.text.len() <= limits.max_payload_item_bytes);
        if ok && !out.contains(k) && out.len() < limits.max_payload_items {
            out.push(k.clone());
        }
    }
    out
}

impl CommunicationPolicy {
    /// Payload keys for a request about `fact` from a task holding `held`
    /// (deterministic communication mode).
    pub fn rule_payload(
        &self,
        fact: &FactRequest,
        held: &[PayloadItem],
        limits: &crate::limits::Limits,
    ) -> Vec<String> {
        let needs: Vec<&str> = fact.needs.iter().map(|n| n.fact.as_str()).collect();
        self.needs_payload(&needs, held, limits)
    }

    /// Payload keys for a request whose placeholders need `needs` (the deterministic rule,
    /// also used for coordinator assignments), per [`PayloadMode`].
    pub fn needs_payload(
        &self,
        needs: &[&str],
        held: &[PayloadItem],
        limits: &crate::limits::Limits,
    ) -> Vec<String> {
        let keys: Vec<String> = match self.payload {
            PayloadMode::None => Vec::new(),
            PayloadMode::All => held.iter().map(|h| h.fact.clone()).collect(),
            PayloadMode::Policy => needs.iter().map(|n| n.to_string()).collect(),
        };
        validate_payload(&keys, held, limits)
    }

    /// Payload keys from the learned payload head (`scores` in `candidates` order).
    pub fn learned_payload(
        &self,
        candidates: &[swarm_model::PayloadItem],
        scores: &[swarm_model::CandidateScore],
    ) -> Vec<String> {
        match self.payload {
            PayloadMode::None => Vec::new(),
            PayloadMode::All => candidates.iter().map(|c| c.fact.clone()).collect(),
            PayloadMode::Policy => {
                let mut ranked: Vec<&swarm_model::CandidateScore> = scores
                    .iter()
                    .filter(|s| s.score >= self.payload_threshold)
                    .collect();
                ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.index.cmp(&b.index)));
                ranked
                    .into_iter()
                    .filter_map(|s| candidates.get(s.index).map(|c| c.fact.clone()))
                    .collect()
            }
        }
    }

    /// Recipient score and the message type that fits the peer, or `None` if the peer
    /// cannot help with `topic`. Coordinators are never recipients of worker requests
    /// (they take work only from their supervisor or the workload).
    pub fn score_recipient(
        &self,
        topic: &str,
        peer: &AgentDescriptor,
        allow_delegate: bool,
    ) -> Option<(f32, RequestKind)> {
        if peer.actor == Actor::Coordinator {
            return None;
        }
        let load_penalty = 0.05 * peer.load.min(10) as f32;
        let responsible = peer.responsibilities.iter().any(|t| t == topic);
        let holds = peer.holdings.iter().any(|t| t == topic);
        if responsible && allow_delegate {
            Some((2.0 - load_penalty, RequestKind::Delegate))
        } else if holds {
            Some((1.0 - load_penalty, RequestKind::EvidenceRequest))
        } else {
            None
        }
    }

    /// Plans who to ask about `fact`. `exclude` = self + peers already asked.
    pub fn plan_request(
        &self,
        fact: &FactRequest,
        max_sources: u8,
        peers: &[AgentDescriptor],
        exclude: &[&AgentId],
        allow_delegate: bool,
    ) -> CommPlan {
        if self.mode == CommMode::Disabled {
            return CommPlan::NoSend {
                reason: "communication disabled",
            };
        }
        let covering: Vec<&AgentDescriptor> = peers
            .iter()
            .filter(|p| !exclude.contains(&&p.agent))
            .filter(|p| {
                self.score_recipient(&fact.topic, p, allow_delegate)
                    .is_some()
            })
            .collect();
        // Step 1: send-or-not.
        if covering.is_empty() {
            return CommPlan::NoSend {
                reason: "no peer covers the topic",
            };
        }
        let mut scored: Vec<PlannedRequest> = covering
            .into_iter()
            .filter(|p| p.available)
            .filter_map(|p| {
                self.score_recipient(&fact.topic, p, allow_delegate)
                    .map(|(score, kind)| PlannedRequest {
                        recipient: p.agent.clone(),
                        kind,
                        score,
                    })
            })
            .collect();
        if scored.is_empty() {
            return CommPlan::PeersUnavailable;
        }
        // Steps 2+3: type is per recipient; pick best and near-ties up to max_sources.
        scored.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.recipient.cmp(&b.recipient))
        });
        let best = scored[0].score;
        scored.retain(|p| best - p.score <= self.hedge_margin);
        scored.truncate(max_sources.max(1) as usize);
        CommPlan::Send(scored)
    }

    pub fn has_candidates(
        &self,
        fact: &FactRequest,
        peers: &[AgentDescriptor],
        exclude: &[&AgentId],
        allow_delegate: bool,
    ) -> bool {
        let mut open = peers.iter().filter(|p| !exclude.contains(&&p.agent));
        match self.mode {
            CommMode::Disabled => false,
            // The learned heads decide who (if anyone) is relevant.
            CommMode::Learned => open.next().is_some(),
            CommMode::Deterministic => open.any(|p| {
                self.score_recipient(&fact.topic, p, allow_delegate)
                    .is_some()
            }),
        }
    }

    /// Send-or-not for progress updates: only delegators wait on long-running subtasks.
    pub fn should_send_progress(&self, task: &Task) -> bool {
        matches!(task.origin, crate::task::TaskOrigin::Delegated { .. })
    }

    // Step 4: payload templates.

    pub fn delegate_body(
        &self,
        parent: &TaskId,
        fact: &FactRequest,
        depth_budget: u8,
        payload: Vec<PayloadItem>,
        limits: &crate::limits::Limits,
    ) -> Body {
        let q = format!(
            "For task {parent}, find the {} fact '{}' (query: {}).",
            fact.topic, fact.key, fact.query
        );
        Body::Delegate(Delegate {
            question: truncate(&q, limits.max_text_bytes).to_owned(),
            facts: vec![fact.clone()],
            depth_budget,
            payload,
        })
    }

    /// Delegate of several facts as one subtask (coordinator -> sub-coordinator).
    pub fn subtask_body(
        &self,
        parent: &TaskId,
        facts: Vec<FactRequest>,
        depth_budget: u8,
        payload: Vec<PayloadItem>,
        limits: &crate::limits::Limits,
    ) -> Body {
        let parts: Vec<String> = facts
            .iter()
            .map(|f| format!("'{}' ({}, query: {})", f.key, f.topic, f.query))
            .collect();
        let q = format!("For task {parent}, find the facts {}.", parts.join(", "));
        Body::Delegate(Delegate {
            question: truncate(&q, limits.max_text_bytes).to_owned(),
            facts,
            depth_budget,
            payload,
        })
    }

    pub fn evidence_request_body(&self, fact: &FactRequest, payload: Vec<PayloadItem>) -> Body {
        Body::EvidenceRequest(EvidenceRequest {
            fact: fact.clone(),
            max_refs: self.max_refs,
            payload,
        })
    }

    /// Finding with the exact extracted evidence span quoted in the summary.
    pub fn finding_body(
        &self,
        fact_key: &str,
        evidence: &Evidence,
        limits: &crate::limits::Limits,
    ) -> Body {
        let text = evidence.text.as_deref().unwrap_or("");
        let summary = format!("{fact_key}: \"{text}\" [{}]", evidence.reference.label());
        Body::Finding(Finding {
            fact: fact_key.to_owned(),
            summary: truncate(&summary, limits.max_text_bytes).to_owned(),
            refs: vec![evidence.reference.clone()],
        })
    }

    pub fn result_body(&self, task: &Task, limits: &crate::limits::Limits) -> Body {
        let resolved: Vec<String> = task
            .facts
            .iter()
            .filter(|f| f.evidence.is_some())
            .map(|f| f.key().to_owned())
            .collect();
        let summary = format!("{} of {} facts resolved", resolved.len(), task.facts.len());
        Body::Result(TaskResult {
            status: task.result_status(),
            summary: truncate(&summary, limits.max_text_bytes).to_owned(),
            resolved,
            unresolved: task.unresolved(),
        })
    }

    pub fn evidence_response_body(&self, task: &Task) -> Body {
        let fact = task.facts.first();
        Body::EvidenceResponse(EvidenceResponse {
            fact: fact.map(|f| f.key().to_owned()).unwrap_or_default(),
            refs: fact
                .and_then(|f| f.evidence.as_ref())
                .map(|e| vec![e.reference.clone()])
                .unwrap_or_default(),
            unresolved: task.unresolved(),
        })
    }

    pub fn progress_body(&self, note: &str, limits: &crate::limits::Limits) -> Body {
        Body::Progress(Progress {
            key: PROGRESS_STATUS.into(),
            permille: 0,
            note: truncate(note, limits.max_text_bytes).to_owned(),
        })
    }

    /// A coordinator's status request for a pending request.
    pub fn status_request_body(&self, fact: &str) -> Body {
        Body::Progress(Progress {
            key: PROGRESS_STATUS_REQUEST.into(),
            permille: 0,
            note: format!("status of {fact}?"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peer(
        name: &str,
        resp: &[&str],
        holds: &[&str],
        load: u32,
        available: bool,
    ) -> AgentDescriptor {
        AgentDescriptor {
            agent: AgentId::new(name),
            node: NodeId::local_named("n"),
            role: String::new(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: resp.iter().map(|s| s.to_string()).collect(),
            holdings: holds.iter().map(|s| s.to_string()).collect(),
            available,
            load,
        }
    }

    fn fact(topic: &str) -> FactRequest {
        FactRequest {
            key: "k".into(),
            topic: topic.into(),
            query: "q".into(),
            needs: vec![],
        }
    }

    fn held(fact: &str, text: &str) -> PayloadItem {
        PayloadItem {
            fact: fact.into(),
            reference: EvidenceRef {
                hash: ContentHash::of(text.as_bytes()),
                size: text.len() as u64,
                media_type: "text/plain".into(),
                source: SourceRef {
                    holder: NodeId::local_named("n"),
                    agent: AgentId::new("a0"),
                    shard: "s0".into(),
                    doc: "d".into(),
                },
                span: Some(Span {
                    start: 0,
                    end: text.len() as u64,
                }),
            },
            text: text.into(),
        }
    }

    #[test]
    fn payload_rule_attaches_only_held_needs_within_limits() {
        let limits = crate::limits::Limits {
            max_payload_item_bytes: 20,
            max_payload_items: 1,
            ..Default::default()
        };
        let rule = ValueRule {
            after: "Mission ".into(),
            before: " is".into(),
        };
        let mut f = fact("orbit");
        f.query = "orbit altitude {code} {big}".into();
        f.needs = ["code", "big", "absent"]
            .iter()
            .map(|k| Need {
                fact: k.to_string(),
                value: rule.clone(),
            })
            .collect();
        let items = vec![
            held("fuel", "Kestrel uses xenon."),
            held("big", "Mission Kestrel is far too long to attach."),
            held("code", "Mission Kestrel is."),
        ];
        let mut pol = CommunicationPolicy::default();
        // Only needed keys, only if held, never an item over the size limit.
        assert_eq!(pol.rule_payload(&f, &items, &limits), ["code"]);
        pol.payload = PayloadMode::None;
        assert!(pol.rule_payload(&f, &items, &limits).is_empty());
        // `All` attaches unneeded items too, still capped by count and size.
        pol.payload = PayloadMode::All;
        assert_eq!(pol.rule_payload(&f, &items, &limits), ["fuel"]);
        // No needs, nothing attached by the rule.
        pol.payload = PayloadMode::Policy;
        assert!(pol.rule_payload(&fact("orbit"), &items, &limits).is_empty());
    }

    #[test]
    fn recipient_type_and_hedging_follow_descriptors() {
        let pol = CommunicationPolicy::default();
        let peers = vec![
            peer("resp", &["orbit"], &[], 0, true),
            peer("holder", &[], &["orbit"], 0, true),
            peer("down", &["orbit"], &["orbit"], 0, false),
            peer("other", &["fuel"], &["fuel"], 0, true),
        ];
        // Responsible peer is delegated to; the holder is not within the hedge margin.
        let CommPlan::Send(p) = pol.plan_request(&fact("orbit"), 2, &peers, &[], true) else {
            panic!("expected send")
        };
        assert_eq!(p.len(), 1);
        assert_eq!(
            (p[0].recipient.as_str(), p[0].kind),
            ("resp", RequestKind::Delegate)
        );

        // Without delegation budget only holders qualify, via EvidenceRequest.
        let CommPlan::Send(p) = pol.plan_request(&fact("orbit"), 2, &peers, &[], false) else {
            panic!("expected send")
        };
        assert_eq!(
            (p[0].recipient.as_str(), p[0].kind),
            ("holder", RequestKind::EvidenceRequest)
        );

        // Two equally plausible holders -> hedged request to both when allowed.
        let holders = vec![
            peer("h1", &[], &["fuel"], 0, true),
            peer("h2", &[], &["fuel"], 1, true),
        ];
        let CommPlan::Send(p) = pol.plan_request(&fact("fuel"), 2, &holders, &[], true) else {
            panic!("expected send")
        };
        assert_eq!(p.len(), 2);
        let CommPlan::Send(p) = pol.plan_request(&fact("fuel"), 1, &holders, &[], true) else {
            panic!("expected send")
        };
        assert_eq!(p[0].recipient.as_str(), "h1", "lower load wins");

        // Excluding already-asked peers can exhaust the options.
        let h1 = AgentId::new("h1");
        let h2 = AgentId::new("h2");
        assert!(matches!(
            pol.plan_request(&fact("fuel"), 2, &holders, &[&h1, &h2], true),
            CommPlan::NoSend { .. }
        ));
    }
}

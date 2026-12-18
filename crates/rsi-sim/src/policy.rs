//! Exact mirrors of `sim/policy.py`: `DecisionPolicy` (`candidates`, `packet`,
//! `rust_parity_defer`), `CommunicationPolicy` (`score_recipient`, `plan_request`,
//! `rule_payload`, `learned_plan`, `learned_payload`), `deterministic-test` backend
//! emulation (`det_choice`, `det_comm_scores`, `det_tokens`), and `is_valid`.

use crate::rules::{
    CandidateAction, DecisionPacket, PacketEvidence, PacketFact, argmax_first, rule_score,
    rules_choice as rules_choice_impl,
};
use crate::runtime::{
    ARG_NEEDS, Body, CANCEL_REDUNDANT, COMPLETE, DEFER, DELEGATED, Evidence, FETCH_EVIDENCE,
    FS_FETCHING, FS_KNOWN, FS_KNOWN_UNFETCHED, FS_UNAVAILABLE, FactSpec, FactState, HEDGE_MARGIN,
    LOOKUP, MAX_MEMORY_BYTES, MAX_PACKET_EVIDENCE_BYTES, MAX_PAYLOAD_ITEM_BYTES, MAX_PAYLOAD_ITEMS,
    MAX_REFS, MAX_TEXT_BYTES, PACKET_AGENT_HOLDINGS, PACKET_FACT_PREFIX, PACKET_MEMORY,
    PACKET_TASK_ORIGIN, PACKET_TASK_READY, PayloadItem, REQUEST_INFORMATION, ROOT, RUNNING,
    SEARCH_LOCAL, SHARE_FINDING, SRC_UNACKED, Task, WAIT, content_hash, truncate,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MSG_DELEGATE: &str = "delegate";
pub const MSG_EVIDENCE_REQUEST: &str = "evidence_request";
pub const PAYLOAD_THRESHOLD: f32 = 0.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CommMode {
    Rules,
    Learned,
    Disabled,
}

impl CommMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "rules" => Ok(Self::Rules),
            "learned" => Ok(Self::Learned),
            "disabled" => Ok(Self::Disabled),
            _ => Err(format!("unknown communication mode '{s}'")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rules => "rules",
            Self::Learned => "learned",
            Self::Disabled => "disabled",
        }
    }

    pub fn trace_name(self) -> &'static str {
        match self {
            Self::Rules => "deterministic",
            Self::Learned => "learned",
            Self::Disabled => "disabled",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PayloadMode {
    Policy,
    None,
    All,
}

impl PayloadMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "policy" => Ok(Self::Policy),
            "none" => Ok(Self::None),
            "all" => Ok(Self::All),
            _ => Err(format!("unknown payload mode '{s}'")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Policy => "policy",
            Self::None => "none",
            Self::All => "all",
        }
    }
}

pub fn request_kind_trace_name(kind: &str) -> &'static str {
    if kind == MSG_DELEGATE {
        "Delegate"
    } else {
        "EvidenceRequest"
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipientCandidate {
    pub agent: String,
    pub role: String,
    pub responsibilities: Vec<String>,
    pub holdings: Vec<String>,
    pub available: bool,
    pub load: usize,
}

#[derive(Debug, Clone)]
pub struct Peer {
    pub agent: String,
    pub role: String,
    pub responsibilities: Vec<String>,
    pub holdings: Vec<String>,
    pub available: bool,
    pub load: usize,
}

impl Peer {
    pub fn recipient(&self) -> RecipientCandidate {
        RecipientCandidate {
            agent: self.agent.clone(),
            role: self.role.clone(),
            responsibilities: self.responsibilities.clone(),
            holdings: self.holdings.clone(),
            available: self.available,
            load: self.load,
        }
    }
}

#[derive(Debug, Clone)]
pub struct View {
    pub me: String,
    pub holdings: Vec<String>,
    pub has_shard: bool,
    pub peers: Vec<Peer>,
    pub idle_streak: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommAbout {
    pub fact: String,
    pub topic: String,
    pub query: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommPayloadItem {
    pub fact: String,
    pub reference: String,
    pub text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommRequest {
    pub packet: DecisionPacket,
    pub about: CommAbout,
    pub message_types: Vec<String>,
    pub recipients: Vec<RecipientCandidate>,
    pub payload_items: Vec<CommPayloadItem>,
    pub max_recipients: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawCommScores {
    pub send_gate: Vec<f32>,
    pub message_types: Vec<f32>,
    pub recipients: Vec<f32>,
    pub payload_items: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceScore {
    pub index: usize,
    pub score: f32,
    pub softmax_over_candidates: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommTraceScores {
    pub send_gate: Vec<TraceScore>,
    pub message_types: Vec<TraceScore>,
    pub recipients: Vec<TraceScore>,
    pub payload_items: Vec<TraceScore>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommSentTrace {
    pub recipients: Vec<(String, String)>,
    pub payload: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommTrace {
    pub policy: String,
    pub request: Option<CommRequest>,
    pub scores: Option<CommTraceScores>,
    pub plan: Option<Vec<(String, String)>>,
    pub payload: Vec<String>,
    pub sent: Option<CommSentTrace>,
}

// ---------------------------------------------------------------------------- candidates
pub fn cand(kind: &str, description: String, args: BTreeMap<String, String>) -> CandidateAction {
    CandidateAction {
        kind: kind.to_string(),
        description,
        args,
    }
}

pub fn wait_cand() -> CandidateAction {
    cand(
        WAIT,
        "Wait for pending work or new messages before acting.".to_string(),
        BTreeMap::new(),
    )
}

pub fn defer_cand() -> CandidateAction {
    cand(
        DEFER,
        "Postpone this task briefly and re-evaluate.".to_string(),
        BTreeMap::new(),
    )
}

pub fn fact_cand(
    kind: &str,
    key: &str,
    topic: &str,
    query: &str,
    needs: &[String],
) -> CandidateAction {
    let description = match kind {
        CANCEL_REDUNDANT => {
            format!("Cancel other outstanding work for '{key}'; evidence already arrived.")
        }
        FETCH_EVIDENCE => format!("Fetch the exact evidence bytes for '{key}'."),
        SHARE_FINDING => {
            format!("Send the finding for '{key}' with its evidence to the delegator.")
        }
        SEARCH_LOCAL => format!("Search my document shard for '{query}' to find '{key}'."),
        REQUEST_INFORMATION => {
            if !needs.is_empty() {
                format!(
                    "Ask peers responsible for or holding '{topic}' about '{key}' (query '{query}' needs the evidence for its placeholders)."
                )
            } else {
                format!("Ask peers responsible for or holding '{topic}' about '{key}'.")
            }
        }
        _ => panic!("unknown fact candidate kind: {kind}"),
    };
    let mut args = BTreeMap::new();
    args.insert("fact".to_string(), key.to_string());
    args.insert("topic".to_string(), topic.to_string());
    if !needs.is_empty() && matches!(kind, SEARCH_LOCAL | REQUEST_INFORMATION) {
        args.insert(ARG_NEEDS.to_string(), needs.join(","));
    }
    cand(kind, description, args)
}

pub fn spec_cand(kind: &str, spec: &FactSpec) -> CandidateAction {
    let needs: Vec<String> = spec.needs.iter().map(|(n, _, _)| n.clone()).collect();
    fact_cand(kind, &spec.key, &spec.topic, &spec.query, &needs)
}

pub fn complete_cand(task_id: &str) -> CandidateAction {
    cand(
        COMPLETE,
        format!("Finish task {task_id} with the evidence gathered so far."),
        BTreeMap::new(),
    )
}

// ---------------------------------------------------------------------------- communication.rs
pub fn f32_total_key(x: f32) -> i32 {
    let bits = x.to_bits() as i32;
    bits ^ ((bits >> 31) & 0x7fff_ffff)
}

pub fn score_recipient(
    topic: &str,
    peer: &Peer,
    allow_delegate: bool,
) -> Option<(f32, &'static str)> {
    let penalty: f32 = 0.05f32 * (peer.load.min(10) as f32);
    if allow_delegate && peer.responsibilities.iter().any(|t| t == topic) {
        return Some((2.0f32 - penalty, MSG_DELEGATE));
    }
    if peer.holdings.iter().any(|t| t == topic) {
        return Some((1.0f32 - penalty, MSG_EVIDENCE_REQUEST));
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestPlan {
    NoSend,
    Unavailable,
    Send(Vec<(String, String)>),
}

pub fn plan_request(
    topic: &str,
    max_sources: u8,
    peers: &[Peer],
    exclude: &[String],
    allow_delegate: bool,
    mode: CommMode,
) -> RequestPlan {
    if mode == CommMode::Disabled {
        return RequestPlan::NoSend;
    }
    let covering: Vec<&Peer> = peers
        .iter()
        .filter(|p| {
            !exclude.contains(&p.agent) && score_recipient(topic, p, allow_delegate).is_some()
        })
        .collect();
    if covering.is_empty() {
        return RequestPlan::NoSend;
    }
    let mut scored: Vec<(f32, String, &'static str)> = Vec::new();
    for p in covering {
        if p.available
            && let Some((s, kind)) = score_recipient(topic, p, allow_delegate)
        {
            scored.push((s, p.agent.clone(), kind));
        }
    }
    if scored.is_empty() {
        return RequestPlan::Unavailable;
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let best = scored[0].0;
    let limit = usize::from(max_sources).max(1);
    let selected: Vec<(String, String)> = scored
        .into_iter()
        .filter(|x| (best - x.0) <= HEDGE_MARGIN)
        .take(limit)
        .map(|(_, a, k)| (a, k.to_string()))
        .collect();
    RequestPlan::Send(selected)
}

pub fn has_candidates(
    topic: &str,
    peers: &[Peer],
    exclude: &[String],
    allow_delegate: bool,
    mode: CommMode,
) -> bool {
    match mode {
        CommMode::Disabled => false,
        CommMode::Learned => peers.iter().any(|p| !exclude.contains(&p.agent)),
        CommMode::Rules => peers.iter().any(|p| {
            !exclude.contains(&p.agent) && score_recipient(topic, p, allow_delegate).is_some()
        }),
    }
}

pub fn validate_payload(keys: &[String], held: &[PayloadItem]) -> Vec<String> {
    let mut out = Vec::new();
    for k in keys {
        let ok = held
            .iter()
            .any(|h| h.fact == *k && h.text.len() <= MAX_PAYLOAD_ITEM_BYTES);
        if ok && !out.contains(k) && out.len() < MAX_PAYLOAD_ITEMS {
            out.push(k.clone());
        }
    }
    out
}

pub fn rule_payload(fact: &FactSpec, held: &[PayloadItem], mode: PayloadMode) -> Vec<String> {
    match mode {
        PayloadMode::None => Vec::new(),
        PayloadMode::All => {
            let keys: Vec<String> = held.iter().map(|h| h.fact.clone()).collect();
            validate_payload(&keys, held)
        }
        PayloadMode::Policy => {
            let keys: Vec<String> = fact.needs.iter().map(|(n, _, _)| n.clone()).collect();
            validate_payload(&keys, held)
        }
    }
}

pub fn learned_payload(
    items: &[CommPayloadItem],
    scores: &[f32],
    mode: PayloadMode,
) -> Vec<String> {
    match mode {
        PayloadMode::None => Vec::new(),
        PayloadMode::All => items.iter().map(|c| c.fact.clone()).collect(),
        PayloadMode::Policy => {
            let mut ranked: Vec<usize> = scores
                .iter()
                .enumerate()
                .filter_map(|(i, &s)| {
                    if s >= PAYLOAD_THRESHOLD {
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect();
            ranked.sort_by(|&a, &b| {
                f32_total_key(scores[b])
                    .cmp(&f32_total_key(scores[a]))
                    .then_with(|| a.cmp(&b))
            });
            ranked
                .into_iter()
                .filter(|&i| i < items.len())
                .map(|i| items[i].fact.clone())
                .collect()
        }
    }
}

pub fn comm_request(
    task: &Task,
    fact: &FactState,
    view: &View,
    pkt: &DecisionPacket,
) -> CommRequest {
    let mut exclude = fact.asked_peers();
    exclude.push(view.me.clone());
    let message_types = if task.depth_budget > 0 {
        vec![MSG_DELEGATE.to_string(), MSG_EVIDENCE_REQUEST.to_string()]
    } else {
        vec![MSG_EVIDENCE_REQUEST.to_string()]
    };
    CommRequest {
        packet: pkt.clone(),
        about: CommAbout {
            fact: fact.spec.key.clone(),
            topic: fact.spec.topic.clone(),
            query: fact.spec.query.clone(),
        },
        message_types,
        recipients: view
            .peers
            .iter()
            .filter(|p| !exclude.contains(&p.agent))
            .map(Peer::recipient)
            .collect(),
        payload_items: task
            .held_items()
            .into_iter()
            .map(|h| CommPayloadItem {
                fact: h.fact,
                reference: h.reference.label(),
                text: Some(h.text),
            })
            .collect(),
        max_recipients: fact.spec.max_sources,
    }
}

pub fn check_comm_scores(request: &CommRequest, raw: &RawCommScores) -> Result<(), String> {
    if raw.send_gate.len() != 2 {
        return Err(format!(
            "communication score head 'send_gate' must have 2 raw scores, got {}",
            raw.send_gate.len()
        ));
    }
    if raw.message_types.len() != request.message_types.len() {
        return Err(format!(
            "communication score head 'message_types' must have {} raw scores, got {}",
            request.message_types.len(),
            raw.message_types.len()
        ));
    }
    if raw.recipients.len() != request.recipients.len() {
        return Err(format!(
            "communication score head 'recipients' must have {} raw scores, got {}",
            request.recipients.len(),
            raw.recipients.len()
        ));
    }
    if raw.payload_items.len() != request.payload_items.len() {
        return Err(format!(
            "communication score head 'payload_items' must have {} raw scores, got {}",
            request.payload_items.len(),
            raw.payload_items.len()
        ));
    }
    Ok(())
}

pub fn learned_plan(
    request: &CommRequest,
    raw: &RawCommScores,
    payload: PayloadMode,
) -> (Option<Vec<(String, String)>>, Vec<String>) {
    if !matches!(
        raw.send_gate[0].partial_cmp(&raw.send_gate[1]),
        Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
    ) || request.recipients.is_empty()
    {
        return (None, Vec::new());
    }
    let mut best_t: Option<usize> = None;
    for (i, &s) in raw.message_types.iter().enumerate() {
        if best_t.is_none_or(|bt| f32_total_key(s) > f32_total_key(raw.message_types[bt])) {
            best_t = Some(i);
        }
    }
    let kind = match best_t {
        Some(bt) if request.message_types[bt] == MSG_DELEGATE => MSG_DELEGATE,
        _ => MSG_EVIDENCE_REQUEST,
    };
    let mut ranked: Vec<usize> = (0..raw.recipients.len()).collect();
    ranked.sort_by(|&a, &b| {
        f32_total_key(raw.recipients[b])
            .cmp(&f32_total_key(raw.recipients[a]))
            .then_with(|| a.cmp(&b))
    });
    let best = raw.recipients[ranked[0]];
    let limit = usize::from(request.max_recipients).max(1);
    let plan: Vec<(String, String)> = ranked
        .into_iter()
        .filter(|&i| (best - raw.recipients[i]) <= HEDGE_MARGIN)
        .take(limit)
        .map(|i| (request.recipients[i].agent.clone(), kind.to_string()))
        .collect();
    let pay = learned_payload(&request.payload_items, &raw.payload_items, payload);
    (Some(plan), pay)
}

pub fn det_comm_scores(request: &CommRequest) -> RawCommScores {
    let topic = &request.about.topic;
    let delegate_ok = request.message_types.iter().any(|t| t == MSG_DELEGATE);
    let rec_raw: Vec<f32> = request
        .recipients
        .iter()
        .map(|r| {
            let base: f32 = if delegate_ok && r.responsibilities.iter().any(|t| t == topic) {
                2.0
            } else if r.holdings.iter().any(|t| t == topic) {
                1.0
            } else {
                -2.0
            };
            let s = base - (0.05f32 * (r.load.min(10) as f32));
            s - if r.available { 0.0 } else { 5.0 }
        })
        .collect();
    let mut best: Option<(&RecipientCandidate, f32)> = None;
    for (r, &s) in request.recipients.iter().zip(rec_raw.iter()) {
        if s > 0.0 && best.is_none_or(|(_, bs)| f32_total_key(s) >= f32_total_key(bs)) {
            best = Some((r, s));
        }
    }
    let best_rec = best.map(|(r, _)| r);
    let message_types = request
        .message_types
        .iter()
        .map(|t| {
            if let Some(b) = best_rec {
                if t == MSG_DELEGATE && b.responsibilities.iter().any(|x| x == topic) {
                    return 1.0f32;
                }
                if t == MSG_EVIDENCE_REQUEST && b.holdings.iter().any(|x| x == topic) {
                    return 0.5f32;
                }
            }
            -1.0f32
        })
        .collect();
    let query = &request.about.query;
    let payload_items = request
        .payload_items
        .iter()
        .map(|p| {
            if query.contains(&format!("{{{}}}", p.fact)) {
                1.0f32
            } else {
                -1.0f32
            }
        })
        .collect();
    RawCommScores {
        send_gate: vec![if best_rec.is_some() { 1.0 } else { -1.0 }, 0.0],
        message_types,
        recipients: rec_raw,
        payload_items,
    }
}

pub fn softmax_f32(raw: &[f32]) -> Vec<f32> {
    if raw.is_empty() {
        return Vec::new();
    }
    let m = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        return vec![0.0; raw.len()];
    }
    let ex: Vec<f32> = raw.iter().map(|&x| (x - m).exp()).collect();
    let sum: f32 = ex.iter().copied().sum();
    ex.into_iter().map(|v| v / sum).collect()
}

pub fn trace_scores(raw: &[f32]) -> Vec<TraceScore> {
    let probs = softmax_f32(raw);
    raw.iter()
        .copied()
        .zip(probs)
        .enumerate()
        .map(|(index, (score, softmax_over_candidates))| TraceScore {
            index,
            score,
            softmax_over_candidates,
        })
        .collect()
}

// ---------------------------------------------------------------------------- body builders
pub fn delegate_body(
    parent: &str,
    fact: &FactSpec,
    depth_budget: u32,
    payload: &[PayloadItem],
) -> Body {
    let q = format!(
        "For task {parent}, find the {} fact '{}' (query: {}).",
        fact.topic, fact.key, fact.query
    );
    Body::Delegate {
        question: truncate(&q, MAX_TEXT_BYTES),
        facts: vec![fact.request()],
        depth_budget,
        payload: payload.to_vec(),
    }
}

pub fn evidence_request_body(fact: &FactSpec, payload: &[PayloadItem]) -> Body {
    Body::EvidenceRequest {
        fact: fact.request(),
        max_refs: MAX_REFS,
        payload: payload.to_vec(),
    }
}

pub fn finding_body(key: &str, ev: &Evidence) -> Body {
    let summary = format!(
        "{key}: \"{}\" [{}]",
        ev.text.as_deref().unwrap_or(""),
        ev.reference.label()
    );
    Body::Finding {
        fact: key.to_string(),
        summary: truncate(&summary, MAX_TEXT_BYTES),
        refs: vec![ev.reference.clone()],
    }
}

pub fn result_body(task: &Task) -> Body {
    let resolved: Vec<String> = task
        .facts
        .iter()
        .filter(|f| f.evidence.is_some())
        .map(|f| f.spec.key.clone())
        .collect();
    let summary = format!("{} of {} facts resolved", resolved.len(), task.facts.len());
    Body::Result {
        status: task.result_status().to_string(),
        summary: truncate(&summary, MAX_TEXT_BYTES),
        resolved,
        unresolved: task.unresolved(),
    }
}

pub fn evidence_response_body(task: &Task) -> Body {
    let f = task.facts.first();
    Body::EvidenceResponse {
        fact: f.map(|x| x.spec.key.clone()).unwrap_or_default(),
        refs: f
            .and_then(|x| x.evidence.as_ref())
            .map(|e| vec![e.reference.clone()])
            .unwrap_or_default(),
        unresolved: task.unresolved(),
    }
}

pub fn progress_body(note: &str) -> Body {
    Body::Progress {
        key: "status".to_string(),
        permille: 0,
        note: truncate(note, MAX_TEXT_BYTES),
    }
}

// ---------------------------------------------------------------------------- decision.rs
pub fn allow_remote(task: &Task) -> bool {
    match task.origin.kind.as_str() {
        ROOT => true,
        DELEGATED => task.depth_budget > 0,
        _ => false,
    }
}

/// Exact `DecisionPolicy::candidates` with explicit `rust_parity_defer` flag (issue #116).
pub fn candidates(
    task: &Task,
    view: &View,
    mode: CommMode,
    rust_parity_defer: bool,
) -> Vec<CandidateAction> {
    let pending = task.has_pending_work();
    let serving = matches!(task.origin.kind.as_str(), DELEGATED | LOOKUP);
    let defer_after = serving && view.idle_streak > 0;
    let mut out = if pending {
        vec![wait_cand()]
    } else {
        Vec::new()
    };
    let may_differ_later = pending || !rust_parity_defer;
    if !defer_after && may_differ_later {
        out.push(defer_cand());
    }
    let remote = allow_remote(task);
    let allow_delegate = task.depth_budget > 0;
    let me = vec![view.me.clone()];

    for (i, f) in task.facts.iter().enumerate() {
        let spec = &f.spec;
        let key = &spec.key;
        let topic = &spec.topic;
        if f.evidence.is_some()
            && (f.pending_sources()
                || f.local == RUNNING
                || f.sources.iter().any(|s| s.state == SRC_UNACKED))
        {
            out.push(fact_cand(CANCEL_REDUNDANT, key, topic, "", &[]));
        }
        let st = f.status();
        if st == FS_KNOWN_UNFETCHED {
            out.push(fact_cand(FETCH_EVIDENCE, key, topic, "", &[]));
        } else if st == FS_KNOWN {
            if task.origin.kind == DELEGATED && !f.shared {
                out.push(fact_cand(SHARE_FINDING, key, topic, "", &[]));
            }
        } else if matches!(st, FS_FETCHING | FS_UNAVAILABLE) {
            // nothing
        } else {
            let mut exclude = f.asked_peers();
            exclude.push(view.me.clone());
            let peers_can_help =
                remote && has_candidates(topic, &view.peers, &exclude, allow_delegate, mode);
            let peers_cover_topic =
                remote && has_candidates(topic, &view.peers, &me, allow_delegate, mode);
            let search_useful = task.origin.kind != ROOT
                || view.holdings.iter().any(|h| h == topic)
                || !peers_cover_topic;
            if view.has_shard && task.local_search_allowed(i) && search_useful {
                out.push(spec_cand(SEARCH_LOCAL, spec));
            }
            let local_ok = f.local != RUNNING || spec.max_sources > 1;
            if peers_can_help && !f.pending_sources() && local_ok {
                out.push(spec_cand(REQUEST_INFORMATION, spec));
            }
        }
    }

    if defer_after {
        let can_progress = out
            .iter()
            .any(|c| matches!(c.kind.as_str(), SEARCH_LOCAL | FETCH_EVIDENCE));
        let must_respond = task.origin.kind == LOOKUP || (serving && task.ready());
        if !pending && !must_respond && !can_progress {
            out.insert(0, defer_cand());
        }
    }
    let serving_can_search = serving
        && out
            .iter()
            .any(|c| matches!(c.kind.as_str(), SEARCH_LOCAL | FETCH_EVIDENCE));
    let root_can_fetch = task.origin.kind == ROOT && out.iter().any(|c| c.kind == FETCH_EVIDENCE);
    if !pending && !serving_can_search && !root_can_fetch {
        out.push(complete_cand(&task.id));
    }
    out
}

pub fn packet(task: &Task, view: &View, memory: &str) -> DecisionPacket {
    let mut facts = vec![
        PacketFact {
            key: PACKET_TASK_ORIGIN.to_string(),
            value: task.origin.kind.clone(),
        },
        PacketFact {
            key: PACKET_TASK_READY.to_string(),
            value: if task.ready() { "true" } else { "false" }.to_string(),
        },
        PacketFact {
            key: PACKET_AGENT_HOLDINGS.to_string(),
            value: view.holdings.join(","),
        },
        PacketFact {
            key: PACKET_MEMORY.to_string(),
            value: truncate(memory, MAX_MEMORY_BYTES),
        },
    ];
    let mut evidence = Vec::new();
    let mut budget = MAX_PACKET_EVIDENCE_BYTES;
    let mut add_evidence = |reference: String, text: &str| {
        if budget > 0 {
            let t = truncate(text, budget);
            budget = budget.saturating_sub(t.len());
            evidence.push(PacketEvidence { reference, text: t });
        }
    };

    for f in &task.facts {
        facts.push(PacketFact {
            key: format!("{PACKET_FACT_PREFIX}{}", f.spec.key),
            value: f.status().to_string(),
        });
        if let Some(e) = &f.evidence
            && let Some(text) = &e.text
        {
            add_evidence(e.reference.label(), text);
        }
    }
    for c in &task.context {
        if task.fact_index(&c.fact).is_none() {
            facts.push(PacketFact {
                key: format!("{PACKET_FACT_PREFIX}{}", c.fact),
                value: FS_KNOWN.to_string(),
            });
            add_evidence(c.reference.label(), &c.text);
        }
    }
    DecisionPacket {
        question: task.question.clone(),
        facts,
        evidence,
    }
}

pub fn is_valid(task: Option<&Task>, action: &CandidateAction, has_shard: bool) -> bool {
    let Some(task) = task else {
        return false;
    };
    if !task.is_open() {
        return false;
    }
    let kind = action.kind.as_str();
    if matches!(kind, WAIT | DEFER) {
        return true;
    }
    if kind == COMPLETE {
        return !task.has_pending_work();
    }
    let Some(key) = action.args.get("fact") else {
        return false;
    };
    let Some(i) = task.fact_index(key) else {
        return false;
    };
    let f = &task.facts[i];
    match kind {
        SEARCH_LOCAL => has_shard && task.local_search_allowed(i),
        REQUEST_INFORMATION => f.evidence.is_none() && !f.pending_sources() && allow_remote(task),
        FETCH_EVIDENCE => f.status() == FS_KNOWN_UNFETCHED,
        SHARE_FINDING => {
            task.origin.kind == DELEGATED
                && f.evidence.is_some()
                && !f.shared
                && f.evidence.as_ref().is_some_and(|e| e.text.is_some())
        }
        CANCEL_REDUNDANT => {
            f.evidence.is_some()
                && (f.pending_sources()
                    || f.local == RUNNING
                    || f.sources.iter().any(|s| s.state == SRC_UNACKED))
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------- continuation policies
pub fn rules_choice(pkt: &DecisionPacket, cands: &[CandidateAction]) -> usize {
    rules_choice_impl(pkt, cands)
}

fn push_varint(out: &mut Vec<u8>, mut n: usize) {
    loop {
        let byte = (n & 0x7f) as u8;
        n >>= 7;
        if n != 0 {
            out.push(byte | 0x80);
        } else {
            out.push(byte);
            break;
        }
    }
}

fn push_postcard_str(out: &mut Vec<u8>, s: &str) {
    push_varint(out, s.len());
    out.extend_from_slice(s.as_bytes());
}

pub fn definition_hash(c: &CandidateAction) -> [u8; 32] {
    let mut enc = Vec::new();
    push_postcard_str(&mut enc, &c.kind);
    push_postcard_str(&mut enc, &c.description);
    push_varint(&mut enc, c.args.len());
    for (k, v) in &c.args {
        push_postcard_str(&mut enc, k);
        push_postcard_str(&mut enc, v);
    }
    content_hash(&enc)
}

pub fn det_rule_score(pkt: &DecisionPacket, c: &CandidateAction) -> f32 {
    rule_score(pkt, c) as f32
}

pub fn det_choice(pkt: &DecisionPacket, cands: &[CandidateAction], chain: &[u8; 32]) -> usize {
    let mut state = [0.0f32; 16];
    for j in 0..16 {
        state[j] = (chain[j] as f32) / 255.0f32;
    }
    let scores: Vec<f64> = cands
        .iter()
        .map(|c| {
            let h = definition_hash(c);
            let mut acc = 0.0f32;
            for j in 0..16 {
                acc += ((h[j] as f32) / 255.0f32) * state[j];
            }
            let affinity = acc / 16.0f32;
            f64::from(det_rule_score(pkt, c) + (0.01f32 * affinity))
        })
        .collect();
    argmax_first(&scores)
}

pub fn det_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            if cur.len() >= 3 {
                out.push(cur.to_ascii_lowercase());
            }
            cur.clear();
        }
    }
    if !cur.is_empty() && cur.len() >= 3 {
        out.push(cur.to_ascii_lowercase());
    }
    out
}

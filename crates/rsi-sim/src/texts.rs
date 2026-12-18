//! Exact Rust mirror of `sim/texts.py` plus candidate (`prose_v1` / `runtime_v1`)
//! and Stage D communication text renderers (`comm_policy.py`).

use crate::policy::{
    CommAbout, CommPayloadItem, CommRequest, RecipientCandidate, complete_cand, defer_cand,
    fact_cand, spec_cand, wait_cand,
};
use crate::rules::{CandidateAction, DecisionPacket, packet_fact};
use crate::runtime::{
    CANCEL_REDUNDANT, FETCH_EVIDENCE, MAX_TOTAL_ATTEMPTS_PER_PEER, REQUEST_INFORMATION,
    SEARCH_LOCAL, SHARE_FINDING, content_hash, digest_json, hash_short, sentences, words,
};
use crate::scenarios::episode_facts;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use swarm_core::scenario::{Action, Scenario, ScenarioTask};

pub const NEAR_MISS_KINDS: &[&str] = &[
    SEARCH_LOCAL,
    REQUEST_INFORMATION,
    FETCH_EVIDENCE,
    SHARE_FINDING,
];

pub const FACT_KINDS: &[&str] = &[
    CANCEL_REDUNDANT,
    FETCH_EVIDENCE,
    SHARE_FINDING,
    SEARCH_LOCAL,
    REQUEST_INFORMATION,
];

pub const TEXT_TEMPLATE_ID: &str = "comm_text_v1";
pub const LOAD_BUCKETS: &[usize] = &[0, 1, 2, 3, 4, 7];
pub const ORIGINS: &[&str] = &["root", "delegated", "lookup", "correction"];

// ---------------------------------------------------------------------------- candidate & comm text renderers
pub fn prose_candidate(c: &CandidateAction) -> String {
    let fact = c
        .args
        .get("fact")
        .map(String::as_str)
        .unwrap_or("the needed fact");
    let topic = c
        .args
        .get("topic")
        .map(String::as_str)
        .unwrap_or("its topic");
    match c.kind.as_str() {
        "wait" => "Wait for new information about this task before acting.".to_string(),
        "defer" => "Postpone this task and re-evaluate it after a short delay.".to_string(),
        "search_local" => {
            format!("Search my own document shard about '{topic}' for the fact '{fact}'.")
        }
        "request_information" => {
            format!("Ask teammates who hold '{topic}' for the fact '{fact}'.")
        }
        "fetch_evidence" => {
            format!("Fetch the exact source text for the fact '{fact}' from its known source.")
        }
        "share_finding" => {
            format!("Send my verified finding about '{fact}' to the teammate who asked for it.")
        }
        "cancel_redundant" => {
            format!("Cancel the other pending requests for '{fact}', which is already resolved.")
        }
        "complete" => {
            "Complete the task now and report the answer with the evidence gathered.".to_string()
        }
        _ => c.description.clone(),
    }
}

pub fn runtime_candidate(c: &CandidateAction) -> String {
    c.description.clone()
}

pub fn render_candidate(template: &str, c: &CandidateAction) -> Result<String, String> {
    match template {
        "prose_v1" => Ok(prose_candidate(c)),
        "runtime_v1" => Ok(runtime_candidate(c)),
        other => Err(format!("unknown candidate template '{other}'")),
    }
}

pub fn about_text(about: &CommAbout) -> String {
    format!(
        "I need the {} fact '{}'. Search query: {}",
        about.topic, about.fact, about.query
    )
}

pub fn self_text(packet: &DecisionPacket) -> String {
    let holdings: Vec<&str> = packet_fact(packet, "agent.holdings")
        .unwrap_or("")
        .split(',')
        .filter(|t| !t.is_empty())
        .collect();
    let origin = packet_fact(packet, "task.origin").unwrap_or("");
    let mine = if holdings.is_empty() {
        "I have no documents of my own.".to_string()
    } else {
        format!("My own document shard covers: {}.", holdings.join(", "))
    };
    let origin_text = match origin {
        "root" => "This task was assigned to me directly.".to_string(),
        "delegated" => "A teammate handed this task to me.".to_string(),
        "lookup" => "A teammate asked me to look up a fact for them.".to_string(),
        "correction" => {
            "This task re-checks a fact after its source document was revised.".to_string()
        }
        other => format!("Task origin: {other}."),
    };
    format!("{mine} {origin_text}")
}

pub fn type_text(message_type: &str) -> String {
    match message_type {
        "delegate" => {
            "Hand this lookup over to the teammate, who takes it on as a task of their own and reports back."
                .to_string()
        }
        "evidence_request" => {
            "Ask the teammate to send back the exact source text they hold for this fact."
                .to_string()
        }
        other => format!("Send a message of type {other}."),
    }
}

pub fn load_phrase(load: usize) -> String {
    if load == 0 {
        "no open tasks".to_string()
    } else if load <= 3 {
        format!("{load} open task{}", if load > 1 { "s" } else { "" })
    } else if load <= 6 {
        "4 to 6 open tasks".to_string()
    } else {
        "7 or more open tasks".to_string()
    }
}

fn listing(xs: &[String]) -> String {
    if xs.is_empty() {
        "nothing".to_string()
    } else {
        xs.join(", ")
    }
}

pub fn peer_text(r: &RecipientCandidate) -> String {
    let role = if r.role.is_empty() {
        "no stated role"
    } else {
        &r.role
    };
    let avail = if r.available {
        "Reachable now"
    } else {
        "Not reachable now"
    };
    format!(
        "Teammate, {role}. Takes delegated work on: {}. Its document shard covers: {}. {avail}, {}.",
        listing(&r.responsibilities),
        listing(&r.holdings),
        load_phrase(r.load)
    )
}

pub fn item_text(fact: &str, text: Option<&str>) -> String {
    match text {
        None => format!("My source for the fact '{fact}' has not been fetched yet."),
        Some(t) => format!("My exact source text for the fact '{fact}': {t}"),
    }
}

pub fn comm_texts(request: &CommRequest) -> Vec<String> {
    let mut out = Vec::with_capacity(
        2 + request.message_types.len() + request.recipients.len() + request.payload_items.len(),
    );
    out.push(about_text(&request.about));
    out.push(self_text(&request.packet));
    for t in &request.message_types {
        out.push(type_text(t));
    }
    for r in &request.recipients {
        out.push(peer_text(r));
    }
    for p in &request.payload_items {
        out.push(item_text(&p.fact, p.text.as_deref()));
    }
    out
}

pub fn text_template_revision() -> Value {
    use crate::rules::PacketFact;
    let probes = [
        ("orbit,fuel", "root"),
        ("", "delegated"),
        ("x", "lookup"),
        ("x", "correction"),
        ("x", "other"),
    ];
    let rendered: Vec<Vec<String>> = probes
        .iter()
        .map(|(h, o)| {
            let req = CommRequest {
                packet: DecisionPacket {
                    question: "q".to_string(),
                    facts: vec![
                        PacketFact {
                            key: "agent.holdings".to_string(),
                            value: (*h).to_string(),
                        },
                        PacketFact {
                            key: "task.origin".to_string(),
                            value: (*o).to_string(),
                        },
                    ],
                    evidence: Vec::new(),
                },
                about: CommAbout {
                    fact: "f".to_string(),
                    topic: "t".to_string(),
                    query: "x {y}".to_string(),
                },
                message_types: vec![
                    "delegate".to_string(),
                    "evidence_request".to_string(),
                    "other".to_string(),
                ],
                recipients: vec![
                    RecipientCandidate {
                        agent: "a".to_string(),
                        role: "r".to_string(),
                        responsibilities: vec!["t".to_string()],
                        holdings: vec!["u".to_string(), "v".to_string()],
                        available: true,
                        load: 3,
                    },
                    RecipientCandidate {
                        agent: "b".to_string(),
                        role: String::new(),
                        responsibilities: Vec::new(),
                        holdings: Vec::new(),
                        available: false,
                        load: 0,
                    },
                    RecipientCandidate {
                        agent: "c".to_string(),
                        role: "r".to_string(),
                        responsibilities: Vec::new(),
                        holdings: vec!["u".to_string()],
                        available: true,
                        load: 12,
                    },
                ],
                payload_items: vec![
                    CommPayloadItem {
                        fact: "y".to_string(),
                        reference: "ref".to_string(),
                        text: Some("Mission Y is on.".to_string()),
                    },
                    CommPayloadItem {
                        fact: "z".to_string(),
                        reference: "ref".to_string(),
                        text: None,
                    },
                ],
                max_recipients: 1,
            };
            comm_texts(&req)
        })
        .collect();
    json!({
        "id": TEXT_TEMPLATE_ID,
        "probe_sha256": digest_json(&json!(rendered)),
    })
}

// ---------------------------------------------------------------------------- sim/texts.py
fn task_versions(s: &Scenario) -> Vec<ScenarioTask> {
    let mut out = s.tasks.clone();
    let mut current: BTreeMap<String, ScenarioTask> =
        s.tasks.iter().map(|t| (t.id.clone(), t.clone())).collect();
    for e in &s.events {
        if let Action::UpdateTask {
            task,
            question,
            facts,
            answer_template,
            expected,
        } = &e.action
            && let Some(prev) = current.get(task).cloned()
        {
            let mut next = prev;
            next.question = question.clone();
            if let Some(f) = facts {
                next.facts = f.clone();
            }
            if let Some(at) = answer_template {
                next.answer_template = at.clone();
            }
            if let Some(exp) = expected {
                next.expected = exp.clone();
            }
            current.insert(task.clone(), next.clone());
            out.push(next);
        }
    }
    out
}

pub fn required_terms(query: &str) -> BTreeSet<String> {
    let mut parts: Vec<(&str, bool, bool)> = Vec::new();
    let mut rest = query;
    let mut before = false;
    while let Some(i) = rest.find('{') {
        let Some(j_rel) = rest[i + 1..].find('}') else {
            break;
        };
        let j = i + 1 + j_rel;
        parts.push((&rest[..i], before, true));
        rest = &rest[j + 1..];
        before = true;
    }
    parts.push((rest, before, false));
    let mut out = BTreeSet::new();
    for (lit, left, right) in parts {
        let mut ws = words(lit);
        if left && lit.chars().next().is_some_and(char::is_alphanumeric) && !ws.is_empty() {
            ws.remove(0);
        }
        if right && lit.chars().last().is_some_and(char::is_alphanumeric) && !ws.is_empty() {
            ws.pop();
        }
        out.extend(ws);
    }
    out
}

fn doc_versions(s: &Scenario) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for x in &s.shards {
        for d in &x.documents {
            out.push((x.id.clone(), d.id.clone(), d.text.clone()));
        }
    }
    for e in &s.events {
        if let Action::UpdateDocument { shard, doc, text } = &e.action {
            out.push((shard.clone(), doc.clone(), text.clone()));
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumeratedEvidence {
    pub fact: String,
    pub text: String,
}

pub fn enumerate_payload_items(s: &Scenario) -> Vec<CommPayloadItem> {
    let mut facts: BTreeMap<String, Vec<BTreeSet<String>>> = BTreeMap::new();
    for f in episode_facts(s) {
        let req = required_terms(&f.query);
        let list = facts.entry(f.key).or_default();
        if !list.contains(&req) {
            list.push(req);
        }
    }
    let mut out = Vec::new();
    let mut seen: HashSet<(String, String, String)> = HashSet::new();
    for (shard, doc, text) in doc_versions(s) {
        let h = hash_short(&content_hash(text.as_bytes()));
        for (st, en) in sentences(&text) {
            let sent = &text[st..en];
            let ws: BTreeSet<String> = words(sent).into_iter().collect();
            for (key, reqs) in &facts {
                if reqs.iter().any(|req| req.is_subset(&ws)) {
                    let reference = format!("{h}@{shard}/{doc}[{st}..{en}]");
                    let k = (key.clone(), reference.clone(), sent.to_string());
                    if seen.insert(k) {
                        out.push(CommPayloadItem {
                            fact: key.clone(),
                            reference,
                            text: Some(sent.to_string()),
                        });
                    }
                }
            }
        }
    }
    out
}

pub fn enumerate_evidence(s: &Scenario) -> Vec<EnumeratedEvidence> {
    let mut out = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();
    for x in enumerate_payload_items(s) {
        let text = x.text.unwrap_or_default();
        if seen.insert((x.fact.clone(), text.clone())) {
            out.push(EnumeratedEvidence { fact: x.fact, text });
        }
    }
    out
}

pub fn max_load(s: &Scenario) -> usize {
    let n = s.agents.len();
    let roots = s.tasks.len();
    let fact_states: usize = task_versions(s).iter().map(|t| t.facts.len()).sum();
    let per_fact = MAX_TOTAL_ATTEMPTS_PER_PEER * n.saturating_sub(1);
    let depth1 = fact_states * per_fact;
    let depth2 = depth1 * per_fact;
    let updates = s
        .events
        .iter()
        .filter(|e| matches!(e.action, Action::UpdateDocument { .. }))
        .count();
    roots + depth1 + depth2 + updates * (depth1 + depth2)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnumeratedTexts {
    pub candidates: Vec<CandidateAction>,
    pub about: Vec<CommAbout>,
    pub message_types: Vec<Vec<String>>,
    pub recipients: Vec<RecipientCandidate>,
    pub max_load: usize,
    pub payload_items: Vec<CommPayloadItem>,
    pub evidence: Vec<EnumeratedEvidence>,
    pub dynamic: Vec<String>,
}

pub fn enumerate_texts(
    s: &Scenario,
    near_miss: &[(String, String, String, Vec<String>)],
) -> EnumeratedTexts {
    let mut cands: Vec<CandidateAction> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut add = |c: CandidateAction| {
        let k = serde_json::to_string(&c).unwrap();
        if seen.insert(k) {
            cands.push(c);
        }
    };
    add(wait_cand());
    add(defer_cand());
    let mut about: Vec<CommAbout> = Vec::new();
    for t in task_versions(s) {
        let mut rules: BTreeMap<String, (String, String)> = BTreeMap::new();
        for f in &t.facts {
            if let Some(v) = &f.value {
                rules.insert(f.key.clone(), (v.after.clone(), v.before.clone()));
            }
        }
        for f in &t.facts {
            let needs: Vec<(String, String, String)> = f
                .needs
                .iter()
                .filter_map(|n| rules.get(n).map(|(a, b)| (n.clone(), a.clone(), b.clone())))
                .collect();
            let fspec = crate::runtime::FactSpec {
                key: f.key.clone(),
                topic: f.topic.clone(),
                query: f.query.clone(),
                max_sources: f.max_sources,
                needs,
            };
            for &kind in FACT_KINDS {
                if matches!(kind, SEARCH_LOCAL | REQUEST_INFORMATION) {
                    add(spec_cand(kind, &fspec));
                } else {
                    add(fact_cand(kind, &fspec.key, &fspec.topic, "", &[]));
                }
            }
            let a = CommAbout {
                fact: f.key.clone(),
                topic: f.topic.clone(),
                query: f.query.clone(),
            };
            if !about.contains(&a) {
                about.push(a);
            }
        }
    }
    for t in &s.tasks {
        add(complete_cand(&t.id));
    }
    for (key, topic, query, needs) in near_miss {
        for &kind in NEAR_MISS_KINDS {
            add(fact_cand(kind, key, topic, query, needs));
        }
    }
    let shard_topics: BTreeMap<&str, &[String]> = s
        .shards
        .iter()
        .map(|x| (x.id.as_str(), x.topics.as_slice()))
        .collect();
    let bound = max_load(s);
    let mut sorted_agents = s.agents.clone();
    sorted_agents.sort_by(|a, b| a.id.cmp(&b.id));
    let mut recipients = Vec::new();
    for ag in &sorted_agents {
        let holdings: Vec<String> = ag
            .shard
            .as_deref()
            .and_then(|sid| shard_topics.get(sid))
            .map(|h| h.to_vec())
            .unwrap_or_default();
        for available in [true, false] {
            for load in 0..=bound {
                recipients.push(RecipientCandidate {
                    agent: ag.id.clone(),
                    role: ag.role.clone(),
                    responsibilities: ag.responsibilities.clone(),
                    holdings: holdings.clone(),
                    available,
                    load,
                });
            }
        }
    }
    let payload_items = enumerate_payload_items(s);
    let evidence = enumerate_evidence(s);
    EnumeratedTexts {
        candidates: cands,
        about,
        message_types: vec![
            vec!["delegate".to_string(), "evidence_request".to_string()],
            vec!["evidence_request".to_string()],
        ],
        recipients,
        max_load: bound,
        payload_items,
        evidence,
        dynamic: vec![
            "complete of delegated / lookup / correction tasks: 'Finish task <task id> with the evidence gathered so far.' with a runtime task id (prose_v1 renders it id-free)"
                .to_string(),
        ],
    }
}

//! Coordinator actors: candidate enumeration from live task state and peer descriptors,
//! and the checks the runtime applies to a chosen coordination action at commit.
//!
//! Coordinators never get `request_information`: every assignment is an explicit candidate
//! naming the fact(s) and the direct report, with a self-contained description (what CLM
//! and djev score). The same checks decide which candidates exist and whether a chosen
//! one is still valid at commit (`check_state` on task state only, replay-safe;
//! `check_route` on the live directory, resolved before logging).

use swarm_model::CandidateAction;
use swarm_model::catalog::*;

use super::communication::RequestKind;
use crate::protocol::{Actor, AgentDescriptor, AgentId, FactRequest};
use crate::task::{FactState, LocalSearch, Source, Task, TaskOrigin};

/// At most this many assignment candidates per fact (least loaded first).
pub const MAX_ASSIGN_PER_FACT: usize = 6;
/// At most this many members listed in the packet's `team` fact.
const MAX_TEAM_IN_PACKET: usize = 24;

/// The agent's tasks of this origin are coordinated (assignments instead of requests).
pub fn coordinating(actor: Actor, task: &Task) -> bool {
    actor == Actor::Coordinator
        && matches!(task.origin, TaskOrigin::Root | TaskOrigin::Delegated { .. })
}

/// Direct reports of `me` (peers whose supervisor is `me`); if nobody reports to `me`, every
/// worker peer (a coordinator in a scenario without supervisors manages everyone).
pub fn team<'a>(me: &AgentId, peers: &'a [AgentDescriptor]) -> Vec<&'a AgentDescriptor> {
    let direct: Vec<&AgentDescriptor> = peers
        .iter()
        .filter(|p| p.supervisor.as_ref() == Some(me) && &p.agent != me)
        .collect();
    if !direct.is_empty() {
        return direct;
    }
    peers
        .iter()
        .filter(|p| p.actor == Actor::Worker && &p.agent != me)
        .collect()
}

/// How a team member can take a fact of `topic`: workers holding the topic answer an
/// evidence request; responsible workers and sub-coordinators (responsible for the topics
/// their team covers) take a delegated subtask, which needs delegation depth.
pub fn route(member: &AgentDescriptor, topic: &str, depth_budget: u8) -> Option<RequestKind> {
    let responsible = member.responsibilities.iter().any(|t| t == topic);
    match member.actor {
        Actor::Coordinator => (responsible && depth_budget > 0).then_some(RequestKind::Delegate),
        Actor::Worker => {
            if member.holdings.iter().any(|t| t == topic) {
                Some(RequestKind::EvidenceRequest)
            } else if responsible && depth_budget > 0 {
                Some(RequestKind::Delegate)
            } else {
                None
            }
        }
    }
}

pub fn via_name(kind: RequestKind) -> &'static str {
    match kind {
        RequestKind::Delegate => MSG_DELEGATE,
        RequestKind::EvidenceRequest => MSG_EVIDENCE_REQUEST,
    }
}

/// Sources still working on the fact; a stalled one (its peer unreachable) does not keep
/// the fact from another holder.
fn pending(f: &FactState) -> usize {
    f.sources
        .iter()
        .filter(|s| s.state.pending() && s.state != crate::task::SourceState::Stalled)
        .count()
}

/// Why fact `f` cannot be given to anyone (else `None`). A subtask needs facts nobody
/// is working on; a single assignment may hedge up to the fact's `max_sources`.
fn blocker(f: &FactState, subtask: bool) -> Option<&'static str> {
    let running = usize::from(f.local == LocalSearch::Running);
    if f.evidence.is_some() {
        Some("the fact already has evidence")
    } else if f.fetching {
        Some("the fact's evidence is being fetched")
    } else if (subtask && pending(f) + running > 0)
        || pending(f) + running >= f.spec.max_sources.max(1) as usize
    {
        Some("the fact is already assigned")
    } else {
        None
    }
}

/// A separate fact assignment cannot resolve placeholders later: the parent must be able
/// to attach their exact evidence when it sends the request.
fn holds_need(task: &Task, key: &str) -> bool {
    task.facts
        .iter()
        .any(|f| f.key() == key && f.evidence.as_ref().is_some_and(|e| e.text.is_some()))
        || task.context.iter().any(|item| item.fact == key)
}

fn unmet_need<'a>(task: &Task, request: &'a FactRequest) -> Option<&'a str> {
    request
        .needs
        .iter()
        .find(|n| !holds_need(task, &n.fact))
        .map(|n| n.fact.as_str())
}

fn list(v: &[String]) -> String {
    if v.is_empty() {
        "nothing".into()
    } else {
        v.join(",")
    }
}

fn member_note(d: &AgentDescriptor) -> String {
    let avail = if d.available {
        "available"
    } else {
        "unavailable"
    };
    match d.actor {
        Actor::Coordinator => format!(
            "team covers {}; load {}; {avail}",
            list(&d.responsibilities),
            d.load
        ),
        Actor::Worker if d.responsibilities.is_empty() => {
            format!(
                "{} holds {}; load {}; {avail}",
                d.agent,
                list(&d.holdings),
                d.load
            )
        }
        Actor::Worker => format!(
            "{} holds {}; responsible for {}; load {}; {avail}",
            d.agent,
            list(&d.holdings),
            list(&d.responsibilities),
            d.load
        ),
    }
}

fn target(d: &AgentDescriptor, kind: RequestKind) -> String {
    match (d.actor, kind) {
        (Actor::Coordinator, _) => format!("sub-coordinator {}", d.agent),
        (Actor::Worker, RequestKind::EvidenceRequest) => {
            format!("worker {} via evidence request", d.agent)
        }
        (Actor::Worker, RequestKind::Delegate) => format!("worker {} via delegation", d.agent),
    }
}

fn needs_note(task: &Task, needs: &[&str]) -> String {
    if needs.is_empty() {
        return String::new();
    }
    let parts: Vec<String> = needs
        .iter()
        .map(|n| {
            format!(
                "{n} ({})",
                if holds_need(task, n) {
                    "held"
                } else {
                    "not held yet"
                }
            )
        })
        .collect();
    format!(" The query needs the evidence of {}.", parts.join(", "))
}

fn previous(f: &FactState) -> Vec<&Source> {
    f.sources
        .iter()
        .filter(|s| s.state.unsuccessful())
        .collect()
}

fn previous_note(s: &Source) -> &'static str {
    match s.state {
        crate::task::SourceState::NotFound => "found nothing",
        crate::task::SourceState::Unresolved => "could not resolve the query placeholders",
        crate::task::SourceState::Lost => "its reply was lost",
        crate::task::SourceState::Unacked => "its request was not acknowledged",
        _ => "failed or timed out",
    }
}

fn fact_desc(req: &FactRequest) -> String {
    format!("'{}' (topic {}, query '{}')", req.key, req.topic, req.query)
}

/// Assignment candidates for fact `i` (`assign_fact`, or `reassign_fact` once an earlier
/// source was unsuccessful), one per available team member that can take it.
pub fn fact_candidates(
    task: &Task,
    i: usize,
    me: &AgentId,
    team: &[&AgentDescriptor],
    out: &mut Vec<CandidateAction>,
) {
    let f = &task.facts[i];
    if blocker(f, false).is_some() || unmet_need(task, &f.spec.request).is_some() {
        return;
    }
    let req = &f.spec.request;
    let asked: Vec<&AgentId> = f.asked_peers().collect();
    let mut members: Vec<(&AgentDescriptor, RequestKind)> = team
        .iter()
        .filter(|d| d.available && &d.agent != me && !asked.contains(&&d.agent))
        .filter_map(|d| route(d, &req.topic, task.depth_budget).map(|k| (*d, k)))
        .collect();
    // A member that finished the fact but whose reply was lost answers a repeat from the
    // evidence it holds (idempotent retries): while one is still eligible, it is the one to
    // ask again, rather than starting the work over elsewhere.
    let holders: Vec<&AgentId> = f
        .sources
        .iter()
        .filter(|s| s.state == crate::task::SourceState::Lost)
        .map(|s| &s.to)
        .collect();
    if members.iter().any(|(d, _)| holders.contains(&&d.agent)) {
        members.retain(|(d, _)| holders.contains(&&d.agent));
    }
    members.sort_by(|a, b| a.0.load.cmp(&b.0.load).then(a.0.agent.cmp(&b.0.agent)));
    members.truncate(MAX_ASSIGN_PER_FACT);
    let prev = previous(f);
    let needs: Vec<&str> = req.needs.iter().map(|n| n.fact.as_str()).collect();
    for (d, kind) in members {
        let (action, what) = if prev.is_empty() {
            (
                ASSIGN_FACT,
                format!(
                    "Assign fact {} of task {} to {} ({}).",
                    fact_desc(req),
                    task.id,
                    target(d, kind),
                    member_note(d)
                ),
            )
        } else {
            let from: Vec<String> = prev
                .iter()
                .map(|s| format!("{} ({})", s.to, previous_note(s)))
                .collect();
            (
                REASSIGN_FACT,
                format!(
                    "Reassign fact {} of task {} from {} to {} ({}).",
                    fact_desc(req),
                    task.id,
                    from.join(", "),
                    target(d, kind),
                    member_note(d)
                ),
            )
        };
        let mut c = CandidateAction::new(action, format!("{what}{}", needs_note(task, &needs)))
            .arg(ARG_FACT, &req.key)
            .arg(ARG_TOPIC, &req.topic)
            .arg(ARG_WORKER, d.agent.as_str())
            .arg(ARG_VIA, via_name(kind))
            .arg(ARG_LOAD, d.load.to_string());
        if !prev.is_empty() {
            let p: Vec<String> = prev
                .iter()
                .map(|s| format!("{}:{}", s.to, s.state.name()))
                .collect();
            c = c.arg(ARG_PREVIOUS, p.join(","));
        }
        if !needs.is_empty() {
            c = c.arg(ARG_NEEDS, needs.join(","));
        }
        out.push(c);
    }
}

/// `ask_status` candidates: pending sources of fact `i` that have waited at least
/// `status_after_ms` and were not asked yet.
pub fn status_candidates(
    task: &Task,
    i: usize,
    now_ms: u64,
    status_after_ms: u64,
    out: &mut Vec<CandidateAction>,
) {
    let f = &task.facts[i];
    if f.evidence.is_some() {
        return;
    }
    let req = &f.spec.request;
    for s in f
        .sources
        .iter()
        .filter(|s| s.state.pending() && !s.status_asked)
    {
        let waited = now_ms.saturating_sub(s.sent_at_ms);
        if waited < status_after_ms {
            continue;
        }
        let waited = waited / 100 * 100;
        let acked = if s.state == crate::task::SourceState::Acked {
            "acknowledged"
        } else {
            "not acknowledged"
        };
        out.push(
            CandidateAction::new(
                ASK_STATUS,
                format!(
                    "Ask worker {} for the status of fact '{}' of task {} (request sent {waited} ms ago, {acked}, no answer yet).",
                    s.to, req.key, task.id
                ),
            )
            .arg(ARG_FACT, &req.key)
            .arg(ARG_TOPIC, &req.topic)
            .arg(ARG_WORKER, s.to.as_str())
            .arg(ARG_WAITED_MS, waited.to_string()),
        );
    }
}

/// Facts a sub-coordinator could take as one subtask: unassigned, not yet asked of it,
/// within its team's topics, and resolvable by it: every need is in the group or held by
/// the task (so it can be attached); a fact waiting for evidence from elsewhere is left
/// for a later assignment.
fn subtask_group(task: &Task, d: &AgentDescriptor) -> Vec<usize> {
    let mut group: Vec<usize> = (0..task.facts.len())
        .filter(|&i| {
            let f = &task.facts[i];
            blocker(f, true).is_none()
                && !f.asked_peers().any(|a| a == &d.agent)
                && d.responsibilities.contains(&f.spec.request.topic)
        })
        .collect();
    loop {
        let keys: Vec<&str> = group.iter().map(|&i| task.facts[i].key()).collect();
        let keep: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&i| {
                task.facts[i]
                    .spec
                    .request
                    .needs
                    .iter()
                    .all(|n| keys.contains(&n.fact.as_str()) || holds_need(task, &n.fact))
            })
            .collect();
        if keep.len() == group.len() {
            return group;
        }
        group = keep;
    }
}

/// Needs of the facts `group` that are not in the group (the parent must attach them).
fn external_needs<'a>(task: &'a Task, group: &[usize]) -> Vec<&'a str> {
    let keys: Vec<&str> = group.iter().map(|&i| task.facts[i].key()).collect();
    let mut out: Vec<&str> = Vec::new();
    for &i in group {
        for n in &task.facts[i].spec.request.needs {
            if !keys.contains(&n.fact.as_str()) && !out.contains(&n.fact.as_str()) {
                out.push(&n.fact);
            }
        }
    }
    out
}

/// Task-level candidates: `assign_subtask` per available sub-coordinator with at least two
/// facts to take, and `aggregate` once every fact is verified and nothing is pending.
pub fn task_candidates(
    task: &Task,
    me: &AgentId,
    team: &[&AgentDescriptor],
    out: &mut Vec<CandidateAction>,
) {
    if task.depth_budget > 0 {
        for d in team
            .iter()
            .filter(|d| d.actor == Actor::Coordinator && d.available && &d.agent != me)
        {
            let group = subtask_group(task, d);
            if group.len() < 2 {
                continue;
            }
            let keys: Vec<&str> = group.iter().map(|&i| task.facts[i].key()).collect();
            let mut topics: Vec<&str> = Vec::new();
            for &i in &group {
                let t = task.facts[i].spec.request.topic.as_str();
                if !topics.contains(&t) {
                    topics.push(t);
                }
            }
            let needs = external_needs(task, &group);
            let quoted: Vec<String> = keys.iter().map(|k| format!("'{k}'")).collect();
            let mut c = CandidateAction::new(
                ASSIGN_SUBTASK,
                format!(
                    "Delegate facts {} (topics {}) of task {} as one subtask to sub-coordinator {} ({}).{}",
                    quoted.join(", "),
                    topics.join(", "),
                    task.id,
                    d.agent,
                    member_note(d),
                    needs_note(task, &needs)
                ),
            )
            .arg(ARG_FACTS, keys.join(","))
            .arg(ARG_TOPIC, topics.join(","))
            .arg(ARG_WORKER, d.agent.as_str())
            .arg(ARG_VIA, MSG_DELEGATE)
            .arg(ARG_LOAD, d.load.to_string());
            if !needs.is_empty() {
                c = c.arg(ARG_NEEDS, needs.join(","));
            }
            out.push(c);
        }
    }
    if task.ready() && !task.has_pending_work() {
        let keys: Vec<&str> = task.facts.iter().map(|f| f.key()).collect();
        let report = match &task.origin {
            TaskOrigin::Delegated { from, .. } => format!(" and report them to {}", from.agent),
            _ => String::new(),
        };
        out.push(
            CandidateAction::new(
                AGGREGATE,
                format!(
                    "Aggregate the {} verified facts of task {} ({}) into the final answer and complete the task{report}.",
                    keys.len(),
                    task.id,
                    keys.join(", ")
                ),
            )
            .arg(ARG_FACTS, keys.join(",")),
        );
    }
}

/// Packet facts of a coordinator task: actor, team (availability, load) and, per fact
/// with sources, who works on it in which state.
pub fn packet_facts(task: &Task, team: &[&AgentDescriptor], now_ms: u64) -> Vec<(String, String)> {
    let mut out = vec![
        (
            PACKET_AGENT_ACTOR.to_owned(),
            Actor::Coordinator.name().to_owned(),
        ),
        (
            PACKET_TEAM.to_owned(),
            team.iter()
                .take(MAX_TEAM_IN_PACKET)
                .map(|d| {
                    format!(
                        "{}:{}:load{}",
                        d.agent,
                        if d.available {
                            "available"
                        } else {
                            "unavailable"
                        },
                        d.load
                    )
                })
                .collect::<Vec<_>>()
                .join(","),
        ),
    ];
    for f in task.facts.iter().filter(|f| !f.sources.is_empty()) {
        let v: Vec<String> = f
            .sources
            .iter()
            .map(|s| {
                let mut e = format!("{} {}", s.to, s.state.name());
                if s.state.pending() {
                    e.push_str(&format!(" {}ms", now_ms.saturating_sub(s.sent_at_ms)));
                }
                if let Some(n) = &s.status {
                    e.push_str(&format!(
                        " status: {}",
                        super::communication::truncate(n, 80)
                    ));
                }
                e
            })
            .collect();
        out.push((format!("{PACKET_ASSIGN_PREFIX}{}", f.key()), v.join(", ")));
    }
    out
}

/// What a valid assignment commits: the recipient, the message type and the facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assignment {
    pub worker: AgentId,
    pub facts: Vec<usize>,
}

fn arg<'a>(action: &'a CandidateAction, k: &str) -> Result<&'a str, String> {
    action
        .args
        .get(k)
        .map(String::as_str)
        .ok_or_else(|| format!("missing argument {k}"))
}

/// Checks of a chosen coordination action against task state only (replay-safe; the
/// runtime runs them at commit and again when applying the logged record). Returns the
/// assignment for the assign kinds, `None` for `ask_status` / `aggregate`.
pub fn check_state(task: &Task, action: &CandidateAction) -> Result<Option<Assignment>, String> {
    if !matches!(task.origin, TaskOrigin::Root | TaskOrigin::Delegated { .. }) {
        return Err("only root and delegated tasks are coordinated".into());
    }
    let fact = |k: &str| {
        task.fact_index(k)
            .ok_or_else(|| format!("task {} has no fact {k}", task.id))
    };
    match action.kind.as_str() {
        ASSIGN_FACT | REASSIGN_FACT => {
            let i = fact(arg(action, ARG_FACT)?)?;
            let worker = AgentId::new(arg(action, ARG_WORKER)?);
            let f = &task.facts[i];
            if let Some(b) = blocker(f, false) {
                return Err(b.into());
            }
            if let Some(need) = unmet_need(task, &f.spec.request) {
                return Err(format!(
                    "{} needs evidence for {need} before assignment",
                    f.key()
                ));
            }
            if f.asked_peers().any(|a| a == &worker) {
                return Err(format!("{worker} was already asked for {}", f.key()));
            }
            let prev = !previous(f).is_empty();
            if action.kind == REASSIGN_FACT && !prev {
                return Err("reassign_fact without an unsuccessful earlier source".into());
            }
            if action.kind == ASSIGN_FACT && prev {
                return Err(
                    "assign_fact for a fact with an unsuccessful source (reassign it)".into(),
                );
            }
            Ok(Some(Assignment {
                worker,
                facts: vec![i],
            }))
        }
        ASSIGN_SUBTASK => {
            let worker = AgentId::new(arg(action, ARG_WORKER)?);
            let mut facts = Vec::new();
            for k in arg(action, ARG_FACTS)?.split(',') {
                let i = fact(k)?;
                if facts.contains(&i) {
                    return Err(format!("fact {k} listed twice"));
                }
                let f = &task.facts[i];
                if let Some(b) = blocker(f, true) {
                    return Err(format!("{k}: {b}"));
                }
                if f.asked_peers().any(|a| a == &worker) {
                    return Err(format!("{worker} was already asked for {k}"));
                }
                facts.push(i);
            }
            if task.depth_budget == 0 {
                return Err("no delegation depth left".into());
            }
            for &i in &facts {
                for n in &task.facts[i].spec.request.needs {
                    if !facts.iter().any(|&j| task.facts[j].key() == n.fact)
                        && !holds_need(task, &n.fact)
                    {
                        return Err(format!(
                            "{} needs evidence for {} before assignment",
                            task.facts[i].key(),
                            n.fact
                        ));
                    }
                }
            }
            Ok(Some(Assignment { worker, facts }))
        }
        ASK_STATUS => {
            let i = fact(arg(action, ARG_FACT)?)?;
            let worker = AgentId::new(arg(action, ARG_WORKER)?);
            let f = &task.facts[i];
            if f.evidence.is_some() {
                return Err("the fact already has evidence".into());
            }
            if !f
                .sources
                .iter()
                .any(|s| s.to == worker && s.state.pending() && !s.status_asked)
            {
                return Err(format!("no pending, unasked request to {worker}"));
            }
            Ok(None)
        }
        AGGREGATE => {
            if !task.ready() {
                return Err("not every fact is verified".into());
            }
            if task.has_pending_work() {
                return Err("work is still pending".into());
            }
            Ok(None)
        }
        other => Err(format!("{other} is not a coordination action")),
    }
}

/// Checks of an assignment against the live directory (resolved before logging): the
/// recipient is bound and known, available, a direct report, not the coordinator itself,
/// and can take every fact by the `via` the candidate names. Returns the message type.
pub fn check_route(
    task: &Task,
    action: &CandidateAction,
    a: &Assignment,
    me: &AgentId,
    peers: &[AgentDescriptor],
) -> Result<RequestKind, String> {
    if &a.worker == me {
        return Err("cannot assign to itself".into());
    }
    let team = team(me, peers);
    let Some(d) = peers.iter().find(|p| p.agent == a.worker) else {
        return Err(format!("{} is not a bound agent", a.worker));
    };
    if !team.iter().any(|t| t.agent == a.worker) {
        return Err(format!("{} is not a direct report", a.worker));
    }
    if !d.available {
        return Err(format!("{} is unavailable", a.worker));
    }
    if action.kind == ASSIGN_SUBTASK && d.actor != Actor::Coordinator {
        return Err(format!("{} is not a coordinator", a.worker));
    }
    let via = arg(action, ARG_VIA)?;
    let mut kind = None;
    for &i in &a.facts {
        let topic = &task.facts[i].spec.request.topic;
        let Some(k) = route(d, topic, task.depth_budget) else {
            return Err(format!("{} cannot take topic {topic}", a.worker));
        };
        if via_name(k) != via {
            return Err(format!(
                "{} takes {topic} via {}, not {via}",
                a.worker,
                via_name(k)
            ));
        }
        kind = Some(k);
    }
    kind.ok_or_else(|| "no facts".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        BodyKind, ContentHash, EvidenceRef, MessageId, Need, NodeId, PayloadItem, SourceRef, Span,
        TaskId, ValueRule,
    };
    use crate::task::{Evidence, FactSpec, Source, SourceState};

    fn desc(
        id: &str,
        actor: Actor,
        sup: Option<&str>,
        resp: &[&str],
        holds: &[&str],
    ) -> AgentDescriptor {
        AgentDescriptor {
            agent: AgentId::new(id),
            node: NodeId::local_named("n"),
            role: String::new(),
            actor,
            supervisor: sup.map(AgentId::new),
            responsibilities: resp.iter().map(|s| s.to_string()).collect(),
            holdings: holds.iter().map(|s| s.to_string()).collect(),
            available: true,
            load: 0,
        }
    }

    fn task(facts: &[(&str, &str)]) -> Task {
        Task::new(
            crate::protocol::TaskId::new("t1"),
            TaskOrigin::Root,
            "q".into(),
            facts.iter().map(|(k, _)| format!("{{{k}}}")).collect(),
            facts
                .iter()
                .map(|(k, t)| FactSpec {
                    request: FactRequest {
                        key: k.to_string(),
                        topic: t.to_string(),
                        query: format!("{t} q"),
                        needs: vec![],
                    },
                    max_sources: 1,
                })
                .collect(),
            2,
        )
    }

    fn assign(fact: &str, worker: &str, via: &str) -> CandidateAction {
        CandidateAction::new(ASSIGN_FACT, "x")
            .arg(ARG_FACT, fact)
            .arg(ARG_WORKER, worker)
            .arg(ARG_VIA, via)
    }

    /// The candidate's args are the model's only view of a fact's history and of the needs it
    /// carries. Swept 2026-11-10: both guards here survived the lib and the shared_db/hierarchy
    /// oracles (runs/mutation/coordination-20261110, lines 273 and 280), so this test is their pin.
    #[test]
    fn a_fact_candidate_carries_its_failed_sources_and_its_needs() {
        let me = AgentId::new("c0");
        let peers = vec![desc("c1", Actor::Coordinator, Some("c0"), &["orbit"], &[])];
        let team = team(&me, &peers);
        let mut t = task(&[("orbit", "orbit"), ("fuel", "fuel")]);
        t.facts[0].spec.request.needs.push(Need {
            fact: "fuel".into(),
            value: ValueRule {
                after: String::new(),
                before: String::new(),
            },
        });
        verify(&mut t, 1, "The fuel is RP-1.");
        let mut failed = pending_to("c9");
        failed.state = SourceState::NotFound;
        t.facts[0].sources.push(failed);
        let mut out = Vec::new();
        fact_candidates(&t, 0, &me, &team, &mut out);
        assert_eq!(out.len(), 1, "one eligible peer: {out:?}");
        assert_eq!(
            out[0].args.get(ARG_PREVIOUS).map(String::as_str),
            Some("c9:not_found"),
            "the model is told where the fact was already looked for"
        );
        assert_eq!(
            out[0].args.get(ARG_NEEDS).map(String::as_str),
            Some("fuel"),
            "the model is told which held facts the answer must be built on"
        );
        // The same fact without a failed source and without a need carries neither arg.
        let clean = task(&[("orbit", "orbit")]);
        let mut plain = Vec::new();
        fact_candidates(&clean, 0, &me, &team, &mut plain);
        assert_eq!(plain.len(), 1, "one eligible peer: {plain:?}");
        assert!(!plain[0].args.contains_key(ARG_PREVIOUS));
        assert!(!plain[0].args.contains_key(ARG_NEEDS));
    }

    /// A subtask candidate names each topic once and carries the needs the parent must attach.
    /// Swept 2026-11-10: both guards survived the lib and the shared_db/hierarchy oracles
    /// (lines 401 and 424), so this test pins them.
    #[test]
    fn a_subtask_candidate_names_each_topic_once_and_carries_its_external_needs() {
        let me = AgentId::new("c0");
        let peers = vec![desc("c1", Actor::Coordinator, Some("c0"), &["orbit"], &[])];
        let team = team(&me, &peers);
        let mut t = task(&[("alt", "orbit"), ("ecc", "orbit"), ("fuel", "fuel")]);
        // Both facts need the same held fact: the candidate must name it once.
        for i in 0..2 {
            t.facts[i].spec.request.needs.push(Need {
                fact: "fuel".into(),
                value: ValueRule {
                    after: String::new(),
                    before: String::new(),
                },
            });
        }
        verify(&mut t, 2, "The fuel is RP-1.");
        let mut out = Vec::new();
        task_candidates(&t, &me, &team, &mut out);
        let sub = out
            .iter()
            .find(|c| c.kind == ASSIGN_SUBTASK)
            .unwrap_or_else(|| panic!("a subtask candidate: {out:?}"));
        assert_eq!(
            sub.args.get(ARG_TOPIC).map(String::as_str),
            Some("orbit"),
            "two facts in one topic name it once"
        );
        assert_eq!(
            sub.args.get(ARG_NEEDS).map(String::as_str),
            Some("fuel"),
            "the parent is told which held facts it must attach"
        );
    }

    /// The packet is what the policy reads about its team and its own requests. Swept
    /// 2026-11-10: the availability and pending-wait branches survived both oracles
    /// (lines 467 and 485), so this test pins them.
    #[test]
    fn the_packet_says_which_peers_are_available_and_how_long_a_request_waited() {
        let mut down = desc("c2", Actor::Coordinator, Some("c0"), &["orbit"], &[]);
        down.available = false;
        let up = desc("c1", Actor::Coordinator, Some("c0"), &["orbit"], &[]);
        let mut t = task(&[("orbit", "orbit")]);
        t.facts[0].sources.push(pending_to("c1"));
        let facts = packet_facts(&t, &[&up, &down], 2_500);
        let get = |k: &str| {
            facts
                .iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v.clone())
                .unwrap_or_default()
        };
        let team = get(PACKET_TEAM);
        assert!(team.contains("c1:available"), "team fact: {team}");
        assert!(team.contains("c2:unavailable"), "team fact: {team}");
        let sources = get(&format!("{PACKET_ASSIGN_PREFIX}orbit"));
        assert!(
            sources.contains("2500ms"),
            "a pending source says how long it has waited: {sources}"
        );
    }

    /// A fact whose evidence is already held is never offered an `ask_status`: the source's state
    /// cannot change what the task already knows, so the offer would spend a step on nothing (CF,
    /// `status_candidates`' first guard). Swept 2026-11-10: this guard survived the lib and the
    /// shared_db/hierarchy integration tests, so this test is its pin.
    #[test]
    fn a_fact_with_evidence_is_never_offered_ask_status() {
        let mut t = task(&[("orbit", "orbit")]);
        let worker = AgentId::new("w1");
        t.facts[0].evidence = Some(Evidence {
            reference: EvidenceRef {
                hash: ContentHash::of(b"408"),
                size: 3,
                media_type: "text/plain".into(),
                source: SourceRef {
                    holder: NodeId::local_named("n"),
                    agent: worker.clone(),
                    shard: "s1".into(),
                    doc: "orbit".into(),
                },
                span: None,
            },
            text: Some("The orbit altitude is 408 km.".into()),
            from: worker.clone(),
            depends_on: Vec::new(),
        });
        let request = MessageId::derive(&worker, 0, 7);
        t.facts[0].sources.push(Source {
            request,
            to: worker.clone(),
            kind: BodyKind::Delegate,
            subtask: TaskId::new("t1/abcd"),
            state: SourceState::Sent,
            sent_at_ms: 0,
            status_asked: false,
            status: None,
        });
        let mut out = Vec::new();
        status_candidates(&t, 0, 10_000, 1_000, &mut out);
        assert!(
            out.is_empty(),
            "a fact with held evidence gets no ask_status candidate: {out:?}"
        );
        // The same pending source without evidence is offered: the guard, not the fixture, decides.
        t.facts[0].evidence = None;
        let mut offered = Vec::new();
        status_candidates(&t, 0, 10_000, 1_000, &mut offered);
        assert_eq!(offered.len(), 1, "the control state offers the candidate");
    }

    /// The subtask group is a fixpoint: each pass drops the facts whose needs cannot be satisfied
    /// inside the group, and the pass that drops nothing ends it. Swept 2026-11-10: removing that
    /// exit makes `subtask_group` spin (runs/mutation/coordination-20261110, line 359 HUNG), so the
    /// pin runs it on a worker thread with a deadline rather than hanging the suite.
    #[test]
    fn the_subtask_group_fixpoint_terminates_when_a_need_cannot_be_resolved() {
        let me = AgentId::new("c0");
        let peers = vec![desc("c1", Actor::Coordinator, Some("c0"), &["orbit"], &[])];
        let team = team(&me, &peers);
        let member = (*team[0]).clone();
        let mut t = task(&[("a", "orbit"), ("b", "orbit")]);
        // `a` needs a fact that is neither in the task nor held: the first pass drops it.
        t.facts[0].spec.request.needs.push(Need {
            fact: "nowhere".into(),
            value: ValueRule {
                after: String::new(),
                before: String::new(),
            },
        });
        let probe = t.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let group = subtask_group(&probe, &member);
            tx.send(group).ok();
        });
        let group = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the fixpoint terminates instead of spinning");
        assert_eq!(
            group.len(),
            1,
            "only the fact without the unmet need stays: {group:?}"
        );
        assert_eq!(t.facts[group[0]].key(), "b");
    }

    #[test]
    fn dependent_fact_is_assigned_only_with_its_evidence() {
        let me = AgentId::new("c0");
        let peers = vec![desc("c1", Actor::Coordinator, Some("c0"), &["orbit"], &[])];
        let team = team(&me, &peers);
        let mut view =
            super::super::decision::AgentView::worker(me.clone(), vec![], false, peers.clone());
        view.actor = Actor::Coordinator;
        view.idle_streak = 1;
        let policy = super::super::decision::DecisionPolicy::default();
        let mut t = task(&[("orbit_signoff", "orbit")]);
        t.facts[0].spec.request.query = "{fuel_lead} orbit signoff".into();
        t.facts[0].spec.request.needs.push(Need {
            fact: "fuel_lead".into(),
            value: ValueRule {
                after: "lead: ".into(),
                before: ".".into(),
            },
        });
        let mut options = Vec::new();
        fact_candidates(&t, 0, &me, &team, &mut options);
        assert!(
            options.is_empty(),
            "cannot send a task without its required payload: {options:?}"
        );
        let idle = policy.candidates(&t, &view);
        assert!(idle.iter().any(|c| c.kind == DEFER));
        assert!(!idle.iter().any(|c| c.kind == ASSIGN_FACT));
        assert!(idle.iter().any(|c| c.kind == COMPLETE));
        assert!(
            check_state(&t, &assign("orbit_signoff", "c1", MSG_DELEGATE)).is_err(),
            "a stale assignment must not bypass dependency checks"
        );

        let text = "lead: Aster.";
        t.context.push(PayloadItem {
            fact: "fuel_lead".into(),
            reference: EvidenceRef {
                hash: ContentHash::of(text.as_bytes()),
                size: text.len() as u64,
                media_type: "text/plain".into(),
                source: SourceRef {
                    holder: NodeId::local_named("n"),
                    agent: me.clone(),
                    shard: "s0".into(),
                    doc: "d".into(),
                },
                span: Some(Span {
                    start: 0,
                    end: text.len() as u64,
                }),
            },
            text: text.into(),
        });
        fact_candidates(&t, 0, &me, &team, &mut options);
        assert_eq!(
            options.len(),
            1,
            "now the payload can accompany the assignment"
        );
        assert!(check_state(&t, &options[0]).is_ok());
        let ready = policy.candidates(&t, &view);
        assert!(ready.iter().any(|c| c.kind == ASSIGN_FACT));
        assert!(!ready.iter().any(|c| c.kind == DEFER));
        assert!(!ready.iter().any(|c| c.kind == COMPLETE));
    }

    /// The commit checks reject what the candidate builder would never offer: a worker
    /// outside the team, one that is down, one that cannot take the topic by that route,
    /// an already assigned fact, a reassign without a failure, a subtask to a worker.
    #[test]
    fn invalid_assignments_are_rejected_with_a_reason() {
        let me = AgentId::new("c0");
        let peers = vec![
            desc("c0", Actor::Coordinator, None, &[], &[]),
            desc(
                "c1",
                Actor::Coordinator,
                Some("c0"),
                &["orbit", "fuel"],
                &[],
            ),
            desc("w1", Actor::Worker, Some("c0"), &[], &["orbit"]),
            desc("w9", Actor::Worker, Some("c1"), &[], &["orbit"]),
        ];
        let mut t = task(&[("alt", "orbit"), ("fuel", "fuel")]);
        let route_of = |t: &Task, a: &CandidateAction, peers: &[AgentDescriptor]| {
            let asg = check_state(t, a)?.expect("assignment");
            check_route(t, a, &asg, &me, peers)
        };
        assert_eq!(
            route_of(&t, &assign("alt", "w1", MSG_EVIDENCE_REQUEST), &peers),
            Ok(RequestKind::EvidenceRequest)
        );
        let e = route_of(&t, &assign("alt", "w9", MSG_EVIDENCE_REQUEST), &peers).unwrap_err();
        assert!(e.contains("not a direct report"), "{e}");
        let e = route_of(&t, &assign("fuel", "w1", MSG_EVIDENCE_REQUEST), &peers).unwrap_err();
        assert!(e.contains("cannot take topic fuel"), "{e}");
        let e = route_of(&t, &assign("alt", "w1", MSG_DELEGATE), &peers).unwrap_err();
        assert!(e.contains("via evidence_request"), "{e}");
        let e = route_of(&t, &assign("alt", "c0", MSG_DELEGATE), &peers).unwrap_err();
        assert!(e.contains("itself"), "{e}");
        let mut down = peers.clone();
        down[2].available = false;
        let e = route_of(&t, &assign("alt", "w1", MSG_EVIDENCE_REQUEST), &down).unwrap_err();
        assert!(e.contains("unavailable"), "{e}");
        let sub = CandidateAction::new(ASSIGN_SUBTASK, "x")
            .arg(ARG_FACTS, "alt,fuel")
            .arg(ARG_WORKER, "w1")
            .arg(ARG_VIA, MSG_DELEGATE);
        let e = route_of(&t, &sub, &peers).unwrap_err();
        assert!(e.contains("not a coordinator"), "{e}");

        // Already assigned (pending source) and reassign without a failure.
        t.facts[0].sources.push(Source {
            request: crate::protocol::MessageId::derive(&me, 0, 1),
            to: AgentId::new("w1"),
            kind: crate::protocol::BodyKind::EvidenceRequest,
            subtask: crate::protocol::TaskId::new("t1/x"),
            state: SourceState::Sent,
            sent_at_ms: 0,
            status_asked: false,
            status: None,
        });
        let e = check_state(&t, &assign("alt", "c1", MSG_DELEGATE)).unwrap_err();
        assert!(e.contains("already assigned"), "{e}");
        let mut re = assign("fuel", "c1", MSG_DELEGATE);
        re.kind = REASSIGN_FACT.into();
        assert!(
            check_state(&t, &re)
                .unwrap_err()
                .contains("without an unsuccessful")
        );
        // After the source failed: a reassign to another member is valid, an assign is not.
        t.facts[0].sources[0].state = SourceState::Failed;
        let mut re = assign("alt", "c1", MSG_DELEGATE);
        re.kind = REASSIGN_FACT.into();
        assert_eq!(route_of(&t, &re, &peers), Ok(RequestKind::Delegate));
        assert!(check_state(&t, &assign("alt", "c1", MSG_DELEGATE)).is_err());
    }

    fn pending_to(worker: &str) -> Source {
        Source {
            request: crate::protocol::MessageId::derive(&AgentId::new("c0"), 0, 7),
            to: AgentId::new(worker),
            kind: crate::protocol::BodyKind::EvidenceRequest,
            subtask: crate::protocol::TaskId::new("t1/y"),
            state: SourceState::Sent,
            sent_at_ms: 0,
            status_asked: false,
            status: None,
        }
    }

    fn verify(t: &mut Task, i: usize, text: &str) {
        t.facts[i].evidence = Some(crate::task::Evidence {
            reference: EvidenceRef {
                hash: ContentHash::of(text.as_bytes()),
                size: text.len() as u64,
                media_type: "text/plain".into(),
                source: SourceRef {
                    holder: NodeId::local_named("n"),
                    agent: AgentId::new("w1"),
                    shard: "s0".into(),
                    doc: "d".into(),
                },
                span: Some(Span {
                    start: 0,
                    end: text.len() as u64,
                }),
            },
            text: Some(text.into()),
            from: AgentId::new("w1"),
            depends_on: vec![],
        });
    }

    /// Issue #13: the commit-time refusals the test above does not reach. Each illegal
    /// coordination action is refused with its reason, whatever the model picked; the legal
    /// counterpart of each passes, so the refusal is the rule, not a blanket error.
    #[test]
    fn each_illegal_coordination_action_is_refused_at_commit() {
        let refused = |t: &Task, a: &CandidateAction| check_state(t, a).unwrap_err();
        let subtask = |facts: &str| {
            CandidateAction::new(ASSIGN_SUBTASK, "x")
                .arg(ARG_FACTS, facts)
                .arg(ARG_WORKER, "c1")
                .arg(ARG_VIA, MSG_DELEGATE)
        };
        let ask = CandidateAction::new(ASK_STATUS, "x")
            .arg(ARG_FACT, "alt")
            .arg(ARG_WORKER, "w1");
        let aggregate = CandidateAction::new(AGGREGATE, "x");
        let mut t = task(&[("alt", "orbit"), ("fuel", "fuel")]);

        // A subtask lists each fact once, and needs delegation depth.
        assert!(check_state(&t, &subtask("alt,fuel")).is_ok());
        assert!(refused(&t, &subtask("alt,alt")).contains("fact alt listed twice"));
        let mut shallow = task(&[("alt", "orbit"), ("fuel", "fuel")]);
        shallow.depth_budget = 0;
        assert!(refused(&shallow, &subtask("alt,fuel")).contains("no delegation depth left"));

        // ask_status only for a pending request to that worker that was not asked yet.
        assert!(refused(&t, &ask).contains("no pending, unasked request to w1"));
        t.facts[0].sources.push(pending_to("w1"));
        assert!(check_state(&t, &ask).is_ok());
        t.facts[0].sources[0].status_asked = true;
        assert!(refused(&t, &ask).contains("no pending, unasked request to w1"));

        // aggregate only with every fact verified and nothing pending.
        assert!(refused(&t, &aggregate).contains("not every fact is verified"));
        verify(&mut t, 0, "Altitude 410 km.");
        verify(&mut t, 1, "Fuel is xenon.");
        assert!(refused(&t, &ask).contains("already has evidence"));
        assert!(refused(&t, &aggregate).contains("work is still pending"));
        t.facts[0].sources.clear();
        assert!(check_state(&t, &aggregate).is_ok());

        // Only root and delegated tasks are coordinated, and only coordination actions are.
        let mut lookup = task(&[("alt", "orbit")]);
        lookup.origin = TaskOrigin::Lookup {
            from: crate::protocol::AgentAddr {
                agent: AgentId::new("c9"),
                node: NodeId::local_named("n"),
            },
            request: crate::protocol::MessageId::derive(&AgentId::new("c9"), 0, 1),
        };
        assert!(
            refused(&lookup, &assign("alt", "w1", MSG_EVIDENCE_REQUEST))
                .contains("only root and delegated tasks")
        );
        assert!(
            refused(&t, &CandidateAction::new("search_local", "x"))
                .contains("is not a coordination action")
        );
    }

    /// The commit rules the two tests above leave unasserted, each by its own message beside
    /// its accepted counterpart. A candidate naming a fact the task lacks must not commit an
    /// assignment of some other fact.
    #[test]
    fn each_remaining_commit_rule_refuses_by_its_own_message() {
        let me = AgentId::new("c0");
        let peers = vec![
            desc(
                "c1",
                Actor::Coordinator,
                Some("c0"),
                &["orbit", "fuel"],
                &[],
            ),
            desc("w1", Actor::Worker, Some("c0"), &[], &["orbit"]),
        ];
        let refused = |t: &Task, a: &CandidateAction| check_state(t, a).unwrap_err();
        let reassign = |fact: &str, worker: &str| {
            let mut a = assign(fact, worker, MSG_EVIDENCE_REQUEST);
            a.kind = REASSIGN_FACT.into();
            a
        };
        let subtask = |facts: &str| {
            CandidateAction::new(ASSIGN_SUBTASK, "x")
                .arg(ARG_FACTS, facts)
                .arg(ARG_WORKER, "c1")
                .arg(ARG_VIA, MSG_DELEGATE)
        };
        let ask = |worker: &str| {
            CandidateAction::new(ASK_STATUS, "x")
                .arg(ARG_FACT, "alt")
                .arg(ARG_WORKER, worker)
        };
        let answered = |worker: &str, state: SourceState| Source {
            state,
            ..pending_to(worker)
        };
        let fresh = || task(&[("alt", "orbit"), ("fuel", "fuel")]);

        // Arguments are present and name a fact of the task.
        let t = fresh();
        assert_eq!(
            refused(&t, &assign("ghost", "w1", MSG_EVIDENCE_REQUEST)),
            "task t1 has no fact ghost"
        );
        let no_worker = CandidateAction::new(ASSIGN_FACT, "x")
            .arg(ARG_FACT, "alt")
            .arg(ARG_VIA, MSG_EVIDENCE_REQUEST);
        assert_eq!(
            refused(&t, &no_worker),
            format!("missing argument {ARG_WORKER}")
        );

        // A peer that found nothing is not asked again, alone or within a subtask.
        let mut t = fresh();
        t.facts[0]
            .sources
            .push(answered("w1", SourceState::NotFound));
        assert_eq!(
            refused(&t, &reassign("alt", "w1")),
            "w1 was already asked for alt"
        );
        assert!(check_state(&t, &reassign("alt", "c1")).is_ok());
        assert!(check_state(&t, &subtask("alt,fuel")).is_ok());
        t.facts[0]
            .sources
            .push(answered("c1", SourceState::NotFound));
        assert_eq!(
            refused(&t, &subtask("alt,fuel")),
            "c1 was already asked for alt"
        );

        // A subtask takes no fact that is already verified.
        let mut t = fresh();
        verify(&mut t, 0, "Altitude 410 km.");
        assert_eq!(
            refused(&t, &subtask("alt,fuel")),
            "alt: the fact already has evidence"
        );
        assert!(check_state(&t, &subtask("fuel")).is_ok());

        // A subtask carries the needs of its facts: within the subtask itself, or held.
        let mut t = fresh();
        t.facts[1].spec.request.needs.push(Need {
            fact: "alt".into(),
            value: ValueRule {
                after: "Altitude ".into(),
                before: " km".into(),
            },
        });
        assert_eq!(
            refused(&t, &subtask("fuel")),
            "fuel needs evidence for alt before assignment"
        );
        assert!(check_state(&t, &subtask("alt,fuel")).is_ok());

        // ask_status names the worker of a request that is still pending.
        let mut t = fresh();
        t.facts[0].sources.push(pending_to("w1"));
        assert!(check_state(&t, &ask("w1")).is_ok());
        assert_eq!(refused(&t, &ask("w2")), "no pending, unasked request to w2");
        t.facts[0].sources[0].state = SourceState::Failed;
        assert_eq!(refused(&t, &ask("w1")), "no pending, unasked request to w1");

        // check_route needs the route argument and at least one fact.
        let t = fresh();
        let no_via = CandidateAction::new(ASSIGN_FACT, "x")
            .arg(ARG_FACT, "alt")
            .arg(ARG_WORKER, "w1");
        let asg = check_state(&t, &no_via).unwrap().expect("assignment");
        assert_eq!(
            check_route(&t, &no_via, &asg, &me, &peers),
            Err(format!("missing argument {ARG_VIA}"))
        );
        let with_via = assign("alt", "w1", MSG_EVIDENCE_REQUEST);
        assert_eq!(
            check_route(&t, &with_via, &asg, &me, &peers),
            Ok(RequestKind::EvidenceRequest)
        );
        let empty = Assignment {
            worker: AgentId::new("w1"),
            facts: vec![],
        };
        assert_eq!(
            check_route(&t, &with_via, &empty, &me, &peers),
            Err("no facts".to_string())
        );
    }

    /// A request stuck in the transport (stalled: its peer unreachable) does not keep the
    /// fact from another available holder, while a request merely sent does; the stalled
    /// peer itself is not offered again.
    #[test]
    fn a_stalled_request_does_not_block_another_holder() {
        let me = AgentId::new("c1");
        let peers = vec![
            desc("w0", Actor::Worker, Some("c1"), &[], &["orbit"]),
            desc("w2", Actor::Worker, Some("c1"), &[], &["orbit"]),
        ];
        let team = team(&me, &peers);
        let mut t = task(&[("orbit_signoff", "orbit")]);
        t.facts[0].sources.push(Source {
            request: crate::protocol::MessageId::derive(&me, 0, 1),
            to: AgentId::new("w0"),
            kind: crate::protocol::BodyKind::EvidenceRequest,
            subtask: crate::protocol::TaskId::new("t1/x"),
            state: SourceState::Sent,
            sent_at_ms: 0,
            status_asked: false,
            status: None,
        });
        let mut options = Vec::new();
        fact_candidates(&t, 0, &me, &team, &mut options);
        assert!(options.is_empty(), "{options:?}");
        t.facts[0].sources[0].state = SourceState::Stalled;
        fact_candidates(&t, 0, &me, &team, &mut options);
        let workers: Vec<&str> = options
            .iter()
            .map(|c| c.args[ARG_WORKER].as_str())
            .collect();
        assert_eq!(workers, ["w2"]);
        assert_eq!(options[0].kind, ASSIGN_FACT);
        assert!(check_state(&t, &options[0]).is_ok());
    }

    /// A member whose reply for the fact was lost (it holds the answer) is the one offered
    /// for the reassignment while it is still eligible; once its retry budget is spent,
    /// the other members are offered.
    #[test]
    fn a_lost_reply_is_asked_again_of_the_member_that_holds_it() {
        let me = AgentId::new("c2");
        let peers = vec![
            desc("w1", Actor::Worker, Some("c2"), &[], &["fuel"]),
            desc("w3", Actor::Worker, Some("c2"), &[], &["fuel"]),
        ];
        let team = team(&me, &peers);
        let mut t = task(&[("fuel_reading", "fuel")]);
        let lost = |seq: u64| Source {
            request: crate::protocol::MessageId::derive(&me, 0, seq),
            to: AgentId::new("w1"),
            kind: crate::protocol::BodyKind::EvidenceRequest,
            subtask: crate::protocol::TaskId::new(format!("t1/{seq}")),
            state: SourceState::Lost,
            sent_at_ms: 0,
            status_asked: false,
            status: None,
        };
        t.facts[0].sources.push(lost(1));
        let offered = |t: &Task| {
            let mut options = Vec::new();
            fact_candidates(t, 0, &me, &team, &mut options);
            options
                .iter()
                .map(|c| c.args[ARG_WORKER].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(offered(&t), ["w1"]);
        for seq in 2..=crate::task::MAX_TOTAL_ATTEMPTS_PER_PEER as u64 {
            t.facts[0].sources.push(lost(seq));
        }
        assert_eq!(offered(&t), ["w3"], "the holder's budget is spent");
    }
}

//! Decision policy: builds the candidate set and the bounded decision packet, asks the
//! backend to score them on a snapshot, and returns the chosen candidate. It never executes
//! anything; the agent runtime validates and executes the choice.

use swarm_model::catalog::{self, *};
use swarm_model::{
    CandidateAction, CandidateScore, CommRequest, CommScores, CommTopic, DecisionPacket,
    EvidenceSnippet, InferenceBackend, ModelError, ModelResult, PacketFact,
    PayloadItem as PayloadCandidate, Question, RecipientCandidate, ScoreView, Snapshot,
    StateVersion, ViewAgent,
};

use super::communication::{CommMode, CommunicationPolicy, RequestKind, truncate};
use super::coordination;
use crate::protocol::{Actor, AgentDescriptor, AgentId};
use crate::task::{FactStatus, LocalSearch, Task, TaskOrigin};

fn prior_source_snippet(episode: &crate::source_memory::SourceEpisode) -> EvidenceSnippet {
    // Keep long UIDs in the reference, not before the answer. Otherwise the
    // 240-byte evidence cap silently removes the answer from the scored packet.
    let description = format!(
        "Earlier independent TRAIN answer={}; observed correctness={}; source task={}",
        episode.answer, episode.correct, episode.source_task
    );
    EvidenceSnippet {
        reference: format!(
            "source:{}:{}:{}:target:{}:{}:receipt:{}",
            episode.epoch,
            episode.source_uid,
            episode.source_task,
            episode.target_uid,
            episode.target_task,
            episode.receipt
        ),
        text: truncate(&description, crate::cases::MAX_CASE_TEXT).into(),
    }
}

/// What the policy may know about the deciding agent (a copy; decisions run concurrently
/// with ingestion on the live state).
#[derive(Clone, Debug)]
pub struct AgentView {
    pub me: AgentId,
    pub actor: Actor,
    pub holdings: Vec<String>,
    pub has_shard: bool,
    pub peers: Vec<AgentDescriptor>,
    /// Agent clock at snapshot time (ages of pending requests).
    pub now_ms: u64,
    /// A coordinator may ask for the status of a request pending at least this long.
    pub status_after_ms: u64,
    /// Live-only consecutive no-progress decisions for this task, reset by material events.
    pub idle_streak: u32,
    /// Growth state when growth is enabled on the node (growth candidates and packet
    /// keys only then).
    pub growth: Option<super::growth::GrowthView>,
    /// Sensorium `self.*` facts for this decision (opt-in; appended to the packet).
    pub sense: Option<std::sync::Arc<Vec<PacketFact>>>,
    /// Shared-database rows this node was given (`note.<agent>/<task>.<key>`; shared database
    /// runs with `packet_notes` on). Live-logged like `sense`, so replay reproduces the packet.
    pub notes: Option<std::sync::Arc<Vec<PacketFact>>>,
    /// Claims rule (opt-in): a peer's fresh claim on a fact withdraws this agent's own fetch or
    /// request for it, so two agents do not do the same work twice. Uses `notes` + `now_ms`,
    /// so a decision is still reproduced exactly on replay.
    pub claims: Option<ClaimsRule>,
    /// Case memory (opt-in): up to `cases::MAX_K` retrieved cases become packet evidence.
    pub cases: Option<std::sync::Arc<crate::cases::CaseMemory>>,
    /// Source-bound task capability, used only for a root task's actual assigned agent.
    pub source_memory: Option<std::sync::Arc<crate::source_memory::SourceMemory>>,
}

impl AgentView {
    /// A worker's view with no status timing (tests, tools).
    pub fn worker(
        me: AgentId,
        holdings: Vec<String>,
        has_shard: bool,
        peers: Vec<AgentDescriptor>,
    ) -> Self {
        Self {
            me,
            actor: Actor::Worker,
            holdings,
            has_shard,
            peers,
            now_ms: 0,
            status_after_ms: u64::MAX,
            idle_streak: 0,
            growth: None,
            sense: None,
            notes: None,
            claims: None,
            cases: None,
            source_memory: None,
        }
    }
}

/// Everything that went into and came out of one scoring call (also exported as a trace).
#[derive(Clone, Debug)]
pub struct Decision {
    pub packet: DecisionPacket,
    pub candidates: Vec<CandidateAction>,
    pub scores: Vec<CandidateScore>,
    pub chosen: usize,
    pub version: StateVersion,
    /// Present when the learned communication policy scored the chosen request.
    pub comm: Option<Box<LearnedComm>>,
    /// Component scores / fusion report, when the backend returns them (traced as is).
    pub component_scores: Option<std::collections::BTreeMap<String, Vec<Option<f32>>>>,
    pub fusion: Option<swarm_model::Fusion>,
    pub djev_ms: Option<f64>,
    /// Candidate kinds the backend's serving head was not trained on (traced as is).
    pub untrained_kinds: Option<Vec<String>>,
    /// Cases retrieved into the packet (case memory on).
    pub cases: Option<crate::cases::Retrieved>,
}

/// Outcome of learned communication scoring for a `request_information` decision.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LearnedComm {
    pub request: CommRequest,
    pub scores: CommScores,
    /// `None` = the send gate said do not send.
    pub plan: Option<Vec<(AgentId, RequestKind)>>,
    /// Payload item keys selected from `request.payload_items` (before live validation).
    pub payload: Vec<String>,
}

/// Recipients and payload keys of requests the runtime actually sends (validated on live
/// state at commit; recorded in the event log).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SentPlan {
    pub recipients: Vec<(AgentId, RequestKind)>,
    pub payload: Vec<String>,
}

/// Trace of the communication step of a `request_information` decision (the decision
/// record's `communication` field).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CommTrace {
    pub policy: CommMode,
    /// Learned only: the factorized request given to `score_communication`.
    #[serde(default)]
    pub request: Option<CommRequest>,
    /// Learned only: the backend's heads.
    #[serde(default)]
    pub scores: Option<CommScores>,
    /// Policy output (learned: on the snapshot, before live validation; deterministic:
    /// the rule on live state). `None` = do not send / no reachable peer.
    pub plan: Option<Vec<(AgentId, RequestKind)>>,
    /// Payload item keys chosen by the policy.
    pub payload: Vec<String>,
    /// What the runtime executed after validation; `None` if stale or nothing was sent.
    pub sent: Option<SentPlan>,
}

impl Decision {
    pub fn action(&self) -> &CandidateAction {
        &self.candidates[self.chosen]
    }
}

/// Default TTL when `ClaimsRule::ttl_ms == 0` (30 s).
pub const DEFAULT_CLAIM_TTL_MS: u64 = 30_000;
/// Upper bound on claim TTL (24 h) so TTL arithmetic can never saturate to `u64::MAX`.
pub const MAX_CLAIM_TTL_MS: u64 = 24 * 60 * 60 * 1_000;
/// Bounded future clock-skew allowance (5 s); timestamps beyond `now_ms + MAX_CLAIM_CLOCK_SKEW_MS`
/// (e.g. `u64::MAX` or mismatched epoch domains) are rejected instead of locking out peers.
pub const MAX_CLAIM_CLOCK_SKEW_MS: u64 = 5_000;

impl ClaimsRule {
    /// `Some(claimant)` when `facts` carries a fresh claim on `fact` by another agent.
    pub fn claimed_by(
        &self,
        facts: &[PacketFact],
        fact: &str,
        me: &AgentId,
        now_ms: u64,
    ) -> Option<String> {
        let expected_note_key = format!("{CLAIM_KEY_PREFIX}{fact}");
        let ttl = if self.ttl_ms == 0 {
            DEFAULT_CLAIM_TTL_MS
        } else {
            self.ttl_ms.min(MAX_CLAIM_TTL_MS)
        };
        for f in facts {
            // Exact format: `note.<agent>/<task>.claim:<fact>` (issue #129: never unanchored `ends_with`).
            let Some(after_prefix) = f.key.strip_prefix(swarm_model::catalog::PACKET_NOTE_PREFIX)
            else {
                continue;
            };
            let Some((who, task_and_key)) = after_prefix.split_once('/') else {
                continue;
            };
            let Some(task_part) = task_and_key
                .strip_suffix(&expected_note_key)
                .and_then(|p| p.strip_suffix('.'))
            else {
                continue;
            };
            if task_part.is_empty() || task_part.contains(':') || who.is_empty() || who == me.0 {
                continue;
            }
            let mut parts = f.value.splitn(2, ':');
            let claimant = parts.next().unwrap_or("");
            let Some(at) = parts.next().and_then(|v| v.parse::<u64>().ok()) else {
                continue;
            };
            if claimant == me.0 || claimant.is_empty() {
                continue;
            }
            // Reject far-future timestamps (`u64::MAX` would otherwise make `now_ms.saturating_sub(at) == 0 < ttl`
            // forever); clamp minor bounded skew (`<= MAX_CLAIM_CLOCK_SKEW_MS`) to `now_ms`.
            let max_allowed_future = now_ms.saturating_add(MAX_CLAIM_CLOCK_SKEW_MS.min(ttl));
            if at > max_allowed_future {
                continue;
            }
            let clamped_at = at.min(now_ms);
            let expires_at = clamped_at.saturating_add(ttl);
            let fresh = now_ms < expires_at && (now_ms - clamped_at) < ttl;
            if !fresh {
                continue;
            }
            return Some(claimant.to_string());
        }
        None
    }
}

/// Key prefix of a claim row in the shared database: `claim:<fact>`, its value
/// `<agent>:<at_ms>` (docs/RESULTS.md, "Claims on the shared board").
pub const CLAIM_KEY_PREFIX: &str = "claim:";

/// Doctrine of the shared-board claims rule: when an agent of this node writes a claim row in
/// the database, a peer that needs that fact does not fetch or ask for it while the claim is
/// fresh; the claim ages out after `ttl_ms`, so a claimant that dies cannot stall the task.
/// Serialized into deploy specs, so it is plain data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ClaimsRule {
    #[serde(default)]
    pub ttl_ms: u64,
}

impl ClaimsRule {
    pub fn with_ttl(ttl_ms: u64) -> Self {
        Self { ttl_ms }
    }
}

#[derive(Clone, Debug)]
pub struct DecisionPolicy {
    pub comm: CommunicationPolicy,
    /// Offer container commands to a coordinating agent that holds no shard of its own
    /// (default off: a delegating coordinator assigns, monitors and aggregates instead of
    /// executing the work its workers run — docs/RESULTS.md, "Collaboration in the benchmark
    /// arms").
    pub commands_for_coordinators: bool,
    /// Offer `defer`/`wait` while the task environment has a live proposal (default off: a
    /// proposal is the information a deferral would wait for, and a head that prefers deferring
    /// never acts — measured with the real head).
    pub defer_while_proposal_live: bool,
    /// Max bytes of evidence text placed into one packet.
    pub max_packet_evidence_bytes: usize,
    /// Opt-in `coordinator-defer-margin-arm` rule: prefer an action over defer/wait when a fact is
    /// known and the best actionable candidate sits within this many score points of the
    /// deferral. `None` = plain argmax. Traces measured defer winning by a median 1.9-3.1 points
    /// right after a worker completed, with the fact already `known` in the packet.
    pub actionable_margin: Option<f32>,
}

impl Default for DecisionPolicy {
    fn default() -> Self {
        Self {
            comm: CommunicationPolicy::default(),
            commands_for_coordinators: false,
            defer_while_proposal_live: false,
            max_packet_evidence_bytes: 2048,
            actionable_margin: None,
        }
    }
}

fn fact_action(kind: &str, description: String, key: &str, topic: &str) -> CandidateAction {
    CandidateAction::new(kind, description)
        .arg("fact", key)
        .arg("topic", topic)
}

/// Every score and softmax value is a finite number (a NaN would win or lose arbitrarily).
fn finite(scores: &[CandidateScore]) -> bool {
    scores
        .iter()
        .all(|s| s.score.is_finite() && s.softmax_over_candidates.is_finite())
}

/// Appends the opt-in packet parts to the base packet, within `max_bytes` of
/// `DecisionPacket::rendered_len`: first the sensorium `self.*` facts, then up to
/// `cases::MAX_K` retrieved cases as evidence (reference `case:<id>`). A part that does not
/// fit is left out (never truncated further). Returns the retrieval actually placed in the
/// packet (`None` without case memory). Pure given the view, so replay reproduces it.
pub fn augment(
    packet: &mut DecisionPacket,
    candidates: &[CandidateAction],
    view: &AgentView,
    max_bytes: usize,
) -> Option<crate::cases::Retrieved> {
    let mut len = packet.rendered_len();
    for part in [&view.sense, &view.notes].into_iter().flatten() {
        for f in part.iter() {
            let n = f.key.len() + f.value.len() + 4;
            if len + n > max_bytes {
                break;
            }
            len += n;
            packet.facts.push(f.clone());
        }
    }
    let cm = view.cases.as_ref()?;
    let query = crate::cases::Query::new(view.actor.name(), packet, candidates);
    let mut kept = Vec::new();
    for hit in cm.store.retrieve(&query, crate::cases::MAX_K) {
        let Some(snippet) = cm.store.render(&hit.id) else {
            continue;
        };
        let n = snippet.reference.len() + snippet.text.len() + 4;
        if len + n > max_bytes {
            break;
        }
        len += n;
        packet.evidence.push(snippet);
        kept.push(hit);
    }
    Some(crate::cases::Retrieved {
        digest: cm.store.digest.clone(),
        hits: kept,
    })
}

/// `needs` argument: the query placeholders of a fact (comma list), if any.
fn with_needs(action: CandidateAction, req: &crate::protocol::FactRequest) -> CandidateAction {
    if req.needs.is_empty() {
        return action;
    }
    let needs: Vec<&str> = req.needs.iter().map(|n| n.fact.as_str()).collect();
    action.arg(catalog::ARG_NEEDS, needs.join(","))
}

/// Kinds that move a task forward, and the kinds that park it.
/// `fetch_evidence`, `search_local` and `request_information` belong here too: on Harbor's
/// `fetch-retirement` task the only alternative to defer is `fetch_evidence`, and defer beats it
/// by a tight 6.05-6.84 points (docs/RESULTS.md, the defer-margin kinds arm).
const ACTIONABLE_KINDS: [&str; 8] = [
    catalog::AGGREGATE,
    catalog::SHARE_FINDING,
    catalog::COMPLETE,
    catalog::ASSIGN_FACT,
    catalog::ASSIGN_SUBTASK,
    catalog::FETCH_EVIDENCE,
    catalog::SEARCH_LOCAL,
    catalog::REQUEST_INFORMATION,
];
const DEFERRAL_KINDS: [&str; 2] = [catalog::DEFER, catalog::WAIT];

/// `coordinator-defer-margin-arm`: when the argmax parks the task but a fact is already `known` and
/// the best actionable candidate sits within `margin` score points of the deferral, take the
/// action. Plain argmax otherwise. Bounded by construction: it only ever swaps a deferral for an
/// actionable candidate that is on the table.
fn prefer_action_over_deferral(
    request: &swarm_model::ScoreRequest,
    score_values: &[f32],
    chosen: usize,
    margin: f32,
) -> usize {
    let picked = request.candidates[chosen].kind.as_str();
    if !DEFERRAL_KINDS.contains(&picked) {
        return chosen;
    }
    let known = request
        .packet
        .facts
        .iter()
        .any(|f| f.key.starts_with("fact.") && f.value == "known");
    if !known {
        return chosen;
    }
    let deferral = score_values[chosen];
    let best_action = request
        .candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| ACTIONABLE_KINDS.contains(&c.kind.as_str()))
        .map(|(i, _)| i)
        .max_by(|a, b| score_values[*a].total_cmp(&score_values[*b]).then(b.cmp(a)));
    match best_action {
        Some(action) if deferral - score_values[action] <= margin => action,
        _ => chosen,
    }
}

impl DecisionPolicy {
    /// Selection given the backend's scores: plain argmax (`argmax`) or the opt-in defer-margin
    /// rule. Extracted so a test can pin the rule without a backend
    /// (docs/RESULTS.md, `coordinator-defer-margin-arm`).
    pub fn chosen_index(
        &self,
        request: &swarm_model::ScoreRequest,
        score_values: &[f32],
        argmax: usize,
    ) -> usize {
        match self.actionable_margin {
            Some(margin) => prefer_action_over_deferral(request, score_values, argmax, margin),
            None => argmax,
        }
    }

    pub fn allow_remote(task: &Task) -> bool {
        match task.origin {
            TaskOrigin::Root => true,
            TaskOrigin::Delegated { .. } => task.depth_budget > 0,
            TaskOrigin::Lookup { .. } | TaskOrigin::Correction { .. } => false,
        }
    }

    pub fn exclusions<'a>(
        view: &'a AgentView,
        fact: &'a crate::task::FactState,
    ) -> Vec<&'a AgentId> {
        let mut v: Vec<&AgentId> = fact.asked_peers().collect();
        v.push(&view.me);
        v
    }

    /// Candidate set for one task: fixed catalog entries plus dynamic per-fact candidates.
    /// `wait` ("do nothing until a new event arrives") is offered only while the task has
    /// pending work (a running local search, an outstanding peer request, a fetch): those
    /// are the events that will wake it. `defer` is offered unless a coordinator
    /// or peer-serving task has already deferred once without progress and can
    /// wait for an event or act; `complete` is offered when no work is pending, except
    /// that a coordinator must use `aggregate` for a ready task, a task
    /// serving a peer must search/fetch available evidence before finishing, and a
    /// root worker must fetch evidence it has located before finishing.
    /// `request_information` is included whenever asking peers is possible and useful
    /// — except for coordinated tasks (coordinator actors' root and
    /// delegated tasks), which get explicit assignment candidates per (fact, direct
    /// report) instead, plus `assign_subtask`, `ask_status` and `aggregate`
    /// (`policy::coordination`). Disabled communication keeps local work and
    /// aggregation but offers no peer-directed actions.
    pub fn candidates(&self, task: &Task, view: &AgentView) -> Vec<CandidateAction> {
        let mut out = Vec::new();
        let coordinating = coordination::coordinating(view.actor, task);
        let serving = matches!(
            task.origin,
            TaskOrigin::Lookup { .. } | TaskOrigin::Delegated { .. }
        );
        // A child being started may take part of this task: wait for it, do not complete.
        let child_starting = view.growth.as_ref().is_some_and(|g| g.starting);
        let peer_comm = self.comm.mode != CommMode::Disabled;
        // With communication disabled, an empty team removes subtask offers and
        // lets coordinators search their own shard even when peers cover a topic.
        let team = if coordinating && peer_comm {
            coordination::team(&view.me, &view.peers)
        } else {
            Vec::new()
        };
        let pending_work = task.has_pending_work();
        // An outstanding proposal request is pending work: its reply (or its timeout) will
        // mark the task, so deferring now could only spin the scorer.
        let awaiting_environment = task.awaiting_environment;
        let has_wait = pending_work || child_starting || awaiting_environment;
        if has_wait {
            out.push(CandidateAction::new(
                WAIT,
                "Wait for pending work or new messages before acting.",
            ));
        }
        let defer_after_candidates =
            (coordinating || serving) && view.idle_streak > 0 && !awaiting_environment;
        // A live proposal *is* the information a deferral would wait for: the environment has
        // already offered this step's work. Offering defer anyway let the real hybrid head defer
        // 531 of 540 decisions and never act (docs/RESULTS.md), so with
        // `defer_while_proposal_live` off (default) a task holding live proposals offers none.
        let commands_ok = !coordinating || view.has_shard || self.commands_for_coordinators;
        // Live proposals withdraw deferral for *every* role: a proposal means the environment has
        // already offered this step, so postponing cannot improve it — and an agent that may not
        // run the step itself (a delegating coordinator) still has assign / monitor / aggregate /
        // complete to choose from. Without this the real head deferred 282 times in one trial and
        // ran nothing (docs/RESULTS.md).
        let proposal_live = !task.proposals.is_empty() && !self.defer_while_proposal_live;
        // A postponement is only meaningful if a later evaluation could differ: something pending
        // (a search, a request, a fetch, an environment reply) or a live proposal. With nothing
        // pending the only remaining step is to act (complete / assign / aggregate), and a head
        // that prefers deferring would postpone forever — measured: the real head deferred 239 of
        // 269 decisions on configure-git-webserver *after* running its commands (docs/RESULTS.md).
        let may_differ_later = pending_work || awaiting_environment || !task.proposals.is_empty();
        if !defer_after_candidates && !awaiting_environment && !proposal_live && may_differ_later {
            out.push(CandidateAction::new(
                DEFER,
                "Postpone this task briefly and re-evaluate.",
            ));
        }
        let remote = Self::allow_remote(task);
        let allow_delegate = task.depth_budget > 0;
        for (i, f) in task.facts.iter().enumerate() {
            let req = &f.spec.request;
            let (key, topic) = (req.key.as_str(), req.topic.as_str());
            if f.evidence.is_some()
                && (f.pending_sources()
                    || f.local == LocalSearch::Running
                    || f.sources
                        .iter()
                        .any(|s| s.state == crate::task::SourceState::Unacked))
            {
                out.push(fact_action(
                    CANCEL_REDUNDANT,
                    format!("Cancel other outstanding work for '{key}'; evidence already arrived."),
                    key,
                    topic,
                ));
            }
            // Claims rule: while a peer's fresh claim on this fact stands, do not fetch or ask
            // for it — that is the work the claim announces. The claim ages out, so a claimant
            // that dies cannot stall the task (docs/RESULTS.md, "Claims on the shared board").
            let claimed = view.claims.and_then(|rule| {
                view.notes
                    .as_deref()
                    .and_then(|notes| rule.claimed_by(notes, key, &view.me, view.now_ms))
            });
            match f.status() {
                FactStatus::KnownUnfetched if claimed.is_none() => out.push(fact_action(
                    FETCH_EVIDENCE,
                    format!("Fetch the exact evidence bytes for '{key}'."),
                    key,
                    topic,
                )),
                FactStatus::KnownUnfetched => {}
                FactStatus::Known => {
                    if peer_comm && matches!(task.origin, TaskOrigin::Delegated { .. }) && !f.shared
                    {
                        out.push(fact_action(
                            SHARE_FINDING,
                            format!(
                                "Send the finding for '{key}' with its evidence to the delegator."
                            ),
                            key,
                            topic,
                        ));
                    }
                }
                FactStatus::Fetching | FactStatus::Unavailable => {}
                FactStatus::SearchingLocal
                | FactStatus::WaitingRemote
                | FactStatus::NotFoundLocal
                | FactStatus::Missing => {
                    if coordinating {
                        // Search the own shard only if it covers the topic or no direct
                        // report can take the fact.
                        let team_covers = team
                            .iter()
                            .any(|d| coordination::route(d, topic, task.depth_budget).is_some());
                        let search_useful =
                            view.holdings.iter().any(|h| h == topic) || !team_covers;
                        if view.has_shard && task.local_search_allowed(i) && search_useful {
                            out.push(with_needs(
                                fact_action(
                                    SEARCH_LOCAL,
                                    format!(
                                        "Search my document shard for '{}' to find '{key}'.",
                                        req.query
                                    ),
                                    key,
                                    topic,
                                ),
                                req,
                            ));
                        }
                        if peer_comm {
                            coordination::fact_candidates(task, i, &view.me, &team, &mut out);
                            coordination::status_candidates(
                                task,
                                i,
                                view.now_ms,
                                view.status_after_ms,
                                &mut out,
                            );
                        }
                        continue;
                    }
                    let exclude = Self::exclusions(view, f);
                    let peers_can_help = remote
                        && self
                            .comm
                            .has_candidates(req, &view.peers, &exclude, allow_delegate);
                    // Root tasks search locally only if the shard covers the topic or no peer
                    // at all covers it (not merely because the covering peers were asked).
                    let peers_cover_topic = remote
                        && self
                            .comm
                            .has_candidates(req, &view.peers, &[&view.me], allow_delegate);
                    let search_useful = task.origin != TaskOrigin::Root
                        || view.holdings.iter().any(|h| h == topic)
                        || !peers_cover_topic;
                    if view.has_shard && task.local_search_allowed(i) && search_useful {
                        out.push(with_needs(
                            fact_action(
                                SEARCH_LOCAL,
                                format!(
                                    "Search my document shard for '{}' to find '{key}'.",
                                    req.query
                                ),
                                key,
                                topic,
                            ),
                            req,
                        ));
                    }
                    // Hedging: ask peers while a local search runs only if the fact allows
                    // several sources.
                    let local_ok = f.local != LocalSearch::Running || f.spec.max_sources > 1;
                    if peers_can_help && claimed.is_none() && !f.pending_sources() && local_ok {
                        let description = if req.needs.is_empty() {
                            format!("Ask peers responsible for or holding '{topic}' about '{key}'.")
                        } else {
                            format!(
                                "Ask peers responsible for or holding '{topic}' about '{key}' \
                                 (query '{}' needs the evidence for its placeholders).",
                                req.query
                            )
                        };
                        out.push(with_needs(
                            fact_action(REQUEST_INFORMATION, description, key, topic),
                            req,
                        ));
                    }
                }
            }
        }
        // The task environment's proposals: one candidate per command it offers for this
        // step. The runtime validated nothing yet; the exact command line travels in the
        // arguments, so a candidate can never carry a command the environment did not
        // propose (docs/ARCHITECTURE.md, "Task environments").
        // A coordinator that delegates the workload does not also execute it. Measured on the
        // Terminal-Bench decomposition, every agent of a three-worker team ran its own container
        // commands and the coordinator ran as many as any worker (19 of 19 in chess-best-move):
        // four independent executors plus a handshake, which is not collaboration. With
        // `commands_for_coordinators` off (default) a coordinating agent that holds no shard of
        // its own offers no command — its step is to assign, monitor and aggregate. A coordinator
        // that does hold a shard keeps them (a working lead). docs/RESULTS.md, "Collaboration in
        // the benchmark arms".
        for p in task.proposals.iter().filter(|_| commands_ok) {
            // A proposal is a shell command or a shared-database statement; the candidate
            // carries its exact text, so the runtime can validate it against the live proposal.
            let description = match &p.sql {
                Some(_) => format!(
                    "Run this statement against the shared database: {}",
                    p.text()
                ),
                None => format!(
                    "Run this shell command in the task environment: {}",
                    p.text()
                ),
            };
            out.push(
                CandidateAction::new(RUN_COMMAND, description)
                    .arg(catalog::ARG_PROPOSAL, &p.id)
                    .arg(catalog::ARG_COMMAND, p.text()),
            );
        }
        if coordinating {
            coordination::task_candidates(task, &view.me, &team, &mut out);
        }
        if let Some(g) = &view.growth {
            out.extend(super::growth::candidates(
                task,
                &view.me,
                view.actor,
                &view.holdings,
                view.has_shard,
                &view.peers,
                g,
            ));
        }
        // A postponed coordinator or peer-serving task can await a pending event,
        // act on evidence, or (for lookups) reply even if nothing was found. Do
        // not repeatedly poll an unchanged state instead. A coordinator with no
        // pending work or runnable action can still defer for new peers/evidence.
        // A live proposal *is* the information a deferral would wait for: the environment has
        // already offered this step's work, so postponing cannot make it better, and a head that
        // scores defer high enough (the real hybrid head: defer 3.7 against the best command
        // phrasing 2.1) never acts at all. With `defer_while_proposal_live` off (default) a task
        // holding live proposals offers no defer/wait. Measured: docs/RESULTS.md, "Seeded agents
        // and the real head".
        if defer_after_candidates && !proposal_live {
            let can_progress = out.iter().any(|c| match c.kind.as_str() {
                SEARCH_LOCAL | FETCH_EVIDENCE => true,
                SHARE_FINDING | CANCEL_REDUNDANT | ASSIGN_FACT | REASSIGN_FACT | ASSIGN_SUBTASK
                | AGGREGATE => coordinating,
                _ => false,
            });
            let must_respond =
                matches!(task.origin, TaskOrigin::Lookup { .. }) || (serving && task.ready());
            if child_starting || (!pending_work && !must_respond && !can_progress) {
                out.insert(
                    usize::from(has_wait),
                    CandidateAction::new(DEFER, "Postpone this task briefly and re-evaluate."),
                );
            }
        }
        // Generic completion on a coordinator skips the Findings sent by
        // aggregate and can discard a still-assignable fact. A lookup worker
        // must search its shard before telling its requester that the evidence
        // is absent. A root worker must fetch evidence it has located (a peer's
        // reference): finishing instead answers with that fact missing.
        // Otherwise root-worker completion remains a policy choice.
        let coordinator_can_progress = coordinating
            && (task.ready()
                || out.iter().any(|c| {
                    matches!(
                        c.kind.as_str(),
                        SEARCH_LOCAL
                            | FETCH_EVIDENCE
                            | SHARE_FINDING
                            | ASSIGN_FACT
                            | REASSIGN_FACT
                            | ASSIGN_SUBTASK
                    )
                }));
        let serving_can_search = matches!(
            task.origin,
            TaskOrigin::Lookup { .. } | TaskOrigin::Delegated { .. }
        ) && out
            .iter()
            .any(|c| matches!(c.kind.as_str(), SEARCH_LOCAL | FETCH_EVIDENCE));
        let root_can_fetch =
            task.origin == TaskOrigin::Root && out.iter().any(|c| c.kind == FETCH_EVIDENCE);
        // The environment still offers steps: finishing now would abandon them (it answers an
        // empty proposal list when the task is over as far as it is concerned).
        // ...and a proposal request in flight (or not yet answered for this step) means the
        // environment might still offer a step, so finishing now would race it.
        let root_can_command = task.origin == TaskOrigin::Root
            && (task.awaiting_environment || out.iter().any(|c| c.kind == RUN_COMMAND));
        if !pending_work
            && !child_starting
            && !coordinator_can_progress
            && !serving_can_search
            && !root_can_fetch
            && !root_can_command
        {
            out.push(CandidateAction::new(
                COMPLETE,
                format!("Finish task {} with the evidence gathered so far.", task.id),
            ));
        }
        out
    }

    /// Bounded state/question packet with selected exact evidence.
    pub fn packet(&self, task: &Task, view: &AgentView, memory: &str) -> DecisionPacket {
        let mut facts = vec![
            PacketFact {
                key: PACKET_TASK_ORIGIN.into(),
                value: task.origin.name().into(),
            },
            PacketFact {
                key: PACKET_TASK_READY.into(),
                value: task.ready().to_string(),
            },
            PacketFact {
                key: PACKET_AGENT_HOLDINGS.into(),
                value: view.holdings.join(","),
            },
            PacketFact {
                key: PACKET_MEMORY.into(),
                value: truncate(memory, 256).to_owned(),
            },
        ];
        let mut evidence = Vec::new();
        let mut budget = self.max_packet_evidence_bytes;
        let mut add_evidence = |reference: String, text: &str| {
            if budget > 0 {
                let t = truncate(text, budget);
                budget -= t.len();
                evidence.push(EvidenceSnippet {
                    reference,
                    text: t.to_owned(),
                });
            }
        };
        for f in &task.facts {
            facts.push(PacketFact {
                key: format!("{}{}", catalog::PACKET_FACT_PREFIX, f.key()),
                value: f.status().name().into(),
            });
            if let Some(e) = &f.evidence
                && let Some(text) = &e.text
            {
                add_evidence(e.reference.label(), text);
            }
        }
        // Payload items the task was sent with: exact evidence it holds for other facts.
        for c in &task.context {
            if task.fact_index(&c.fact).is_none() {
                facts.push(PacketFact {
                    key: format!("{}{}", catalog::PACKET_FACT_PREFIX, c.fact),
                    value: crate::task::FactStatus::Known.name().into(),
                });
                add_evidence(c.reference.label(), &c.text);
            }
        }
        if coordination::coordinating(view.actor, task) {
            let team = coordination::team(&view.me, &view.peers);
            facts.extend(
                coordination::packet_facts(task, &team, view.now_ms)
                    .into_iter()
                    .map(|(key, value)| PacketFact { key, value }),
            );
        }
        if let Some(g) = &view.growth {
            facts.extend(
                super::growth::packet_facts(g)
                    .into_iter()
                    .map(|(key, value)| PacketFact { key, value }),
            );
        }
        DecisionPacket {
            question: task.question.clone(),
            facts,
            evidence,
        }
    }

    /// Scores the candidates on `snapshot` and returns the best one.
    pub async fn decide(
        &self,
        backend: &dyn InferenceBackend,
        snapshot: &Snapshot,
        task: &Task,
        view: &AgentView,
    ) -> ModelResult<Decision> {
        let candidates = self.candidates(task, view);
        // The question-only read only contributes its summary to the packet's memory fact.  A
        // backend that generates no summary tokens returns an empty one, so skip the model read
        // instead of paying a full stream for it (ledger item `decision-read-duplication`).
        let summary = if backend.info().read_summary_tokens == 0 {
            String::new()
        } else {
            backend
                .read(
                    snapshot,
                    &Question {
                        text: task.question.clone(),
                    },
                )
                .await?
                .summary
        };
        let mut packet = self.packet(task, view, &summary);
        if view.source_memory.is_some() && view.cases.is_some() {
            return Err(ModelError::InvalidRequest(
                "source-bound memory cannot be mixed with ungranted case stores".into(),
            ));
        }
        let cases = augment(
            &mut packet,
            &candidates,
            view,
            backend.info().limits.max_packet_bytes,
        );
        if let Some(source) = &view.source_memory
            && matches!(&task.origin, TaskOrigin::Root)
        {
            let source = source.clone();
            let principal = view.me.to_string();
            let task_id = task.id.to_string();
            let episode = tokio::task::spawn_blocking(move || source.query(&principal, &task_id))
                .await
                .map_err(|e| ModelError::Backend(format!("source-bound query worker: {e}")))??;
            packet.evidence.push(prior_source_snippet(&episode));
            let actual = packet.rendered_len();
            if actual > backend.info().limits.max_packet_bytes {
                return Err(ModelError::LimitExceeded {
                    what: "decision packet bytes with source episode",
                    limit: backend.info().limits.max_packet_bytes,
                    actual,
                });
            }
        }
        let request = swarm_model::ScoreRequest {
            packet,
            candidates,
            view: Some(Self::score_view(task, view)),
        };
        let scores = backend.score(snapshot, &request).await?;
        if scores.scores.len() != request.candidates.len() {
            return Err(ModelError::Backend(
                "score count does not match candidates".into(),
            ));
        }
        // The backend's `index` fields must name the candidates in order (the chosen index
        // is taken from them); anything else would pick a candidate that was not offered.
        if scores.scores.iter().enumerate().any(|(i, s)| s.index != i) {
            return Err(ModelError::Backend(
                "score indices do not match candidate order".into(),
            ));
        }
        if !finite(&scores.scores) {
            return Err(ModelError::Backend("non-finite candidate scores".into()));
        }
        let argmax = scores
            .best()
            .ok_or(ModelError::Backend("empty candidate scores".into()))?;
        let values: Vec<f32> = scores.scores.iter().map(|s| s.score).collect();
        let chosen = self.chosen_index(&request, &values, argmax);
        let comm = match (self.comm.mode, request.candidates[chosen].kind.as_str()) {
            (CommMode::Learned, REQUEST_INFORMATION) => Some(Box::new(
                self.learned_comm(
                    backend,
                    snapshot,
                    task,
                    view,
                    &request.packet,
                    &request.candidates[chosen],
                )
                .await?,
            )),
            _ => None,
        };
        Ok(Decision {
            packet: request.packet,
            candidates: request.candidates,
            scores: scores.scores,
            chosen,
            version: scores.version,
            comm,
            component_scores: scores.component_scores,
            fusion: scores.fusion,
            djev_ms: scores.djev_ms,
            untrained_kinds: scores.untrained_kinds,
            cases,
        })
    }

    /// The scorer's view context: the deciding agent and task, its actor kind, and the
    /// scenario-level descriptors of itself and of every other bound agent (sorted by id,
    /// the directory's order).
    pub fn score_view(task: &Task, view: &AgentView) -> ScoreView {
        let describe = |d: &AgentDescriptor| ViewAgent {
            agent: d.agent.clone(),
            role: d.role.clone(),
            responsibilities: d.responsibilities.clone(),
            holdings: d.holdings.clone(),
        };
        let mut peers: Vec<ViewAgent> = view
            .peers
            .iter()
            .filter(|p| p.agent != view.me)
            .map(describe)
            .collect();
        peers.sort_by(|a, b| a.agent.cmp(&b.agent));
        ScoreView {
            agent: view.me.clone(),
            task_id: task.id.to_string(),
            actor: view.actor.name().into(),
            self_: view
                .peers
                .iter()
                .find(|p| p.agent == view.me)
                .map(describe)
                .unwrap_or_else(|| ViewAgent {
                    agent: view.me.clone(),
                    role: String::new(),
                    responsibilities: Vec::new(),
                    holdings: view.holdings.clone(),
                }),
            peers,
        }
    }

    /// Builds the factorized communication request from the snapshot view (current peer
    /// descriptors, held exact evidence) and turns the backend's heads into a plan.
    async fn learned_comm(
        &self,
        backend: &dyn InferenceBackend,
        snapshot: &Snapshot,
        task: &Task,
        view: &AgentView,
        packet: &DecisionPacket,
        action: &CandidateAction,
    ) -> ModelResult<LearnedComm> {
        let fact = action
            .args
            .get("fact")
            .and_then(|k| task.fact_index(k))
            .map(|i| &task.facts[i])
            .ok_or_else(|| {
                ModelError::Backend("request_information without a known fact".into())
            })?;
        let exclude = Self::exclusions(view, fact);
        let recipients: Vec<RecipientCandidate> = view
            .peers
            .iter()
            // Workers never route requests to coordinators (they take work only from
            // their supervisor).
            .filter(|p| !exclude.contains(&&p.agent) && p.actor == Actor::Worker)
            .map(|p| RecipientCandidate {
                agent: p.agent.clone(),
                role: p.role.clone(),
                responsibilities: p.responsibilities.clone(),
                holdings: p.holdings.clone(),
                available: p.available,
                load: p.load,
            })
            .collect();
        let mut types = vec![catalog::MSG_EVIDENCE_REQUEST.to_string()];
        if task.depth_budget > 0 {
            types.insert(0, catalog::MSG_DELEGATE.to_string());
        }
        let request = CommRequest {
            packet: packet.clone(),
            about: CommTopic {
                fact: fact.spec.request.key.clone(),
                topic: fact.spec.request.topic.clone(),
                query: fact.spec.request.query.clone(),
            },
            message_types: types,
            recipients,
            payload_items: task
                .held_items()
                .into_iter()
                .map(|h| PayloadCandidate {
                    fact: h.fact,
                    reference: h.reference.label(),
                    text: Some(h.text),
                })
                .collect(),
            max_recipients: fact.spec.max_sources,
        };
        let scores = backend.score_communication(snapshot, &request).await?;
        if scores.message_types.len() != request.message_types.len()
            || scores.recipients.len() != request.recipients.len()
            || scores.payload_items.len() != request.payload_items.len()
        {
            return Err(ModelError::Backend(
                "communication score heads do not match the request".into(),
            ));
        }
        if !finite(&scores.send_gate)
            || !finite(&scores.message_types)
            || !finite(&scores.recipients)
            || !finite(&scores.payload_items)
        {
            return Err(ModelError::Backend(
                "non-finite communication scores".into(),
            ));
        }
        let (plan, payload) = if !scores.send() || request.recipients.is_empty() {
            (None, Vec::new())
        } else {
            let argmax = |s: &[CandidateScore]| {
                s.iter()
                    .max_by(|a, b| a.score.total_cmp(&b.score).then(b.index.cmp(&a.index)))
                    .map(|s| s.index)
            };
            let kind =
                match argmax(&scores.message_types).map(|i| request.message_types[i].as_str()) {
                    Some(catalog::MSG_DELEGATE) => RequestKind::Delegate,
                    _ => RequestKind::EvidenceRequest,
                };
            let mut ranked: Vec<&CandidateScore> = scores.recipients.iter().collect();
            ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.index.cmp(&b.index)));
            let best = ranked[0].score;
            let plan = Some(
                ranked
                    .into_iter()
                    .filter(|s| best - s.score <= self.comm.hedge_margin)
                    .take(fact.spec.max_sources.max(1) as usize)
                    .map(|s| (request.recipients[s.index].agent.clone(), kind))
                    .collect(),
            );
            let payload = self
                .comm
                .learned_payload(&request.payload_items, &scores.payload_items);
            (plan, payload)
        };
        Ok(LearnedComm {
            request,
            scores,
            plan,
            payload,
        })
    }
}

#[cfg(test)]
mod finite_score_tests {
    use super::*;
    use swarm_model::CandidateScore;

    fn scores(score: f32, softmax: f32) -> Vec<CandidateScore> {
        vec![
            CandidateScore {
                index: 0,
                score,
                softmax_over_candidates: softmax,
            },
            CandidateScore {
                index: 1,
                score: 0.0,
                softmax_over_candidates: 0.5,
            },
        ]
    }

    /// `finite` is the gate `decide` and `learned_comm` use to refuse non-finite backend output: a NaN
    /// compares false against everything, so an argmax over NaN is arbitrary. Both fields are checked,
    /// because the argmax reads `score` while the learned comm path reads the softmax.
    ///
    /// Known limit: this pins the predicate, not the call sites - driving `decide` with a NaN backend
    /// needs a test backend, which does not exist yet (ledger `finite-geard-call-site`).
    #[test]
    fn non_finite_scores_are_refused_in_either_field() {
        let ok = CandidateScore {
            index: 0,
            score: 0.0,
            softmax_over_candidates: 0.5,
        };
        assert!(finite(std::slice::from_ref(&ok)));
        assert!(
            !finite(&scores(f32::NAN, 0.5)),
            "a NaN score must be refused"
        );
        assert!(
            !finite(&scores(0.0, f32::NAN)),
            "a NaN softmax must be refused"
        );
        assert!(
            !finite(&scores(f32::INFINITY, 0.5)),
            "an infinite score must be refused"
        );
        assert!(
            !finite(&scores(0.0, f32::NEG_INFINITY)),
            "an infinite softmax must be refused"
        );
        assert!(finite(&scores(-0.0, 1.0)), "negative zero is finite");
    }
}

#[cfg(test)]
mod exclusion_tests {
    use super::*;
    use crate::protocol::{BodyKind, FactRequest, MessageId, TaskId};
    use crate::task::{FactSpec, FactState, Source, SourceState};

    fn fact() -> FactState {
        FactState::new(FactSpec {
            request: FactRequest {
                key: "orbit".into(),
                topic: "orbit".into(),
                query: "orbit".into(),
                needs: Vec::new(),
            },
            max_sources: 2,
        })
    }

    /// A fact may never be offered a peer it has already asked, and never the agent itself: the first
    /// would re-ask a peer (the retry path is `Unresolved`-specific), the second would make the agent
    /// ask itself. Neither had a test.
    #[test]
    fn a_fact_never_offers_a_peer_it_asked_or_the_agent_itself() {
        let me = AgentId::new("a0");
        let peer = AgentId::new("a1");
        let view = AgentView::worker(me.clone(), Vec::new(), false, Vec::new());
        let mut f = fact();
        assert_eq!(DecisionPolicy::exclusions(&view, &f), vec![&me]);
        f.sources.push(Source {
            request: MessageId::derive(&me, 0, 1),
            to: peer.clone(),
            kind: BodyKind::EvidenceRequest,
            subtask: TaskId::new("root/sub"),
            state: SourceState::Sent,
            sent_at_ms: 0,
            status_asked: false,
            status: None,
        });
        assert_eq!(
            DecisionPolicy::exclusions(&view, &f),
            vec![&peer, &me],
            "an asked peer must be excluded, and self always is"
        );
    }
}

#[cfg(test)]
mod allow_remote_tests {
    use super::*;
    use crate::protocol::TaskId;
    use crate::protocol::{AgentAddr, MessageId, NodeId};
    use crate::task::{Task, TaskOrigin};
    use swarm_model::types::AgentId;

    fn task_with(origin: TaskOrigin, depth_budget: u8) -> Task {
        Task::new(
            TaskId::new("root"),
            origin,
            "find orbit".into(),
            "{orbit}".into(),
            Vec::new(),
            depth_budget,
        )
    }

    /// `allow_remote` is the gate every remote ask passes through (`decision.rs::candidates`,
    /// `agent.rs`'s remote-ask admission), so the M-line's routing depends on it. Four origins, two
    /// depths; a delegated task at depth 0 must not ask remotely (that is what makes depth 1 a
    /// bound on re-delegation), and lookup/correction replies never fan out.
    #[test]
    fn only_a_root_or_a_delegated_task_with_depth_left_may_ask_remotely() {
        let delegated = || TaskOrigin::Delegated {
            from: AgentAddr {
                agent: AgentId::new("peer"),
                node: NodeId([7; 32]),
            },
            request: MessageId::derive(&AgentId::new("peer"), 0, 1),
        };
        assert!(DecisionPolicy::allow_remote(&task_with(
            TaskOrigin::Root,
            0
        )));
        assert!(DecisionPolicy::allow_remote(&task_with(
            TaskOrigin::Root,
            2
        )));
        assert!(DecisionPolicy::allow_remote(&task_with(delegated(), 1)));
        assert!(!DecisionPolicy::allow_remote(&task_with(delegated(), 0)));
        assert!(!DecisionPolicy::allow_remote(&task_with(
            TaskOrigin::Lookup {
                from: AgentAddr {
                    agent: AgentId::new("peer"),
                    node: NodeId([7; 32]),
                },
                request: MessageId::derive(&AgentId::new("peer"), 0, 2),
            },
            2,
        )));
        assert!(!DecisionPolicy::allow_remote(&task_with(
            TaskOrigin::Correction {
                to: AgentAddr {
                    agent: AgentId::new("peer"),
                    node: NodeId([7; 32]),
                },
                request: MessageId::derive(&AgentId::new("peer"), 0, 3),
                their_task: TaskId::new("root"),
                supersedes: crate::protocol::ContentHash([4; 32]),
            },
            2,
        )));
    }
}

#[cfg(test)]
mod source_packet_tests {
    use super::*;

    #[test]
    fn long_source_and_target_identities_do_not_truncate_observed_answer() {
        let answer = "Brief: Mission Osprey is the codename for the relay satellite. | \
            The orbit altitude of Osprey is now 459 km after the trim burn. | \
            Osprey uses krypton fuel for its ion thrusters.";
        let episode = crate::source_memory::SourceEpisode {
            source_uid: format!("train-{}", "a".repeat(64)),
            source_task: "t1".into(),
            target_uid: format!("train-{}", "b".repeat(64)),
            target_task: "later1-t1".into(),
            answer: answer.into(),
            correct: true,
            receipt: "c".repeat(64),
            epoch: "d".repeat(64),
        };
        let snippet = prior_source_snippet(&episode);
        assert!(
            snippet.text.contains(answer),
            "the real source answer was cut off"
        );
        assert!(snippet.reference.contains(&episode.target_uid));
        assert!(snippet.reference.contains(&episode.source_uid));
        assert!(snippet.text.len() <= crate::cases::MAX_CASE_TEXT);
    }
}

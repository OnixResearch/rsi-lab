//! Per-agent task state (private to the owning agent).

use serde::{Deserialize, Serialize};

use crate::protocol::{
    AgentAddr, AgentId, BodyKind, ContentHash, EvidenceRef, FactRequest, MessageId, PayloadItem,
    ResultStatus, TaskId,
};
use crate::tools::{EvidenceRead, PlaceholderSource};

/// How often one peer may be asked for the same fact after it failed (rejected delivery,
/// no reply within the request timeout) or could not resolve the query's placeholders
/// (first try + one retry).
pub const MAX_ATTEMPTS_PER_PEER: usize = 2;
/// How often one peer may be asked for the same fact in total. Requests and replies lost
/// on the way ([`SourceState::Unacked`], [`SourceState::Lost`]) count only here: a lost
/// message says nothing about the peer, a loss is detected within about a round trip (the
/// ack timeout; a finished peer's status answer, after which the repeat is answered from
/// the evidence it holds), and the request is re-sent without any work lost, so losses
/// get the largest budget.
pub const MAX_TOTAL_ATTEMPTS_PER_PEER: usize = 12;

/// A fact a task needs, plus how many sources may be asked in parallel (hedging).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactSpec {
    pub request: FactRequest,
    pub max_sources: u8,
}

/// A root task handed to an agent by the workload (scenario) rather than by a peer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskSpec {
    pub id: TaskId,
    pub question: String,
    pub facts: Vec<FactSpec>,
    /// `{fact_key}` placeholders are replaced with exact evidence text.
    pub answer_template: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskOrigin {
    Root,
    /// Peer delegated a subtask; reply with Findings + Result.
    Delegated {
        from: AgentAddr,
        request: MessageId,
    },
    /// Peer asked for evidence; reply with one EvidenceResponse (local search only).
    Lookup {
        from: AgentAddr,
        request: MessageId,
    },
    /// Our previously shared evidence was superseded; send a Correction.
    Correction {
        to: AgentAddr,
        request: MessageId,
        their_task: TaskId,
        supersedes: ContentHash,
    },
}

impl TaskOrigin {
    pub fn name(&self) -> &'static str {
        match self {
            TaskOrigin::Root => "root",
            TaskOrigin::Delegated { .. } => "delegated",
            TaskOrigin::Lookup { .. } => "lookup",
            TaskOrigin::Correction { .. } => "correction",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskStatus {
    Open,
    /// Root task waiting for its publish_report tool.
    Publishing,
    Done(ResultStatus),
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LocalSearch {
    NotTried,
    Running,
    Found,
    NotFound,
    /// The search could not resolve its query placeholders; it may run again once the task
    /// holds evidence for every placeholder it missed.
    Unresolved,
    Aborted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SourceState {
    Sent,
    Acked,
    Answered,
    NotFound,
    /// The peer could not resolve the request's placeholders (payload context missing or
    /// wrong); it may be asked again, e.g. with the needed payload items.
    Unresolved,
    Cancelled,
    Failed,
    /// The request or its reply was lost on the way: no receipt at all after the transport
    /// accepted the request, a `Result` without the fact's Finding, or a finished peer's
    /// status reply while the request still waited. Retryable up to
    /// [`MAX_TOTAL_ATTEMPTS_PER_PEER`] attempts.
    Lost,
    /// The transport accepted the request, but the peer never acknowledged it (nor sent
    /// anything else about it) within the ack timeout: lost on the way to the peer.
    /// Retryable up to [`MAX_TOTAL_ATTEMPTS_PER_PEER`] attempts.
    Unacked,
    /// Not handed over by the transport an ack round trip after sending, while deliveries
    /// to the peer fail (unreachable): still pending (the transport keeps trying, and a
    /// late reply counts), but it no longer keeps the fact from another available holder.
    Stalled,
}

impl SourceState {
    pub fn pending(self) -> bool {
        matches!(
            self,
            SourceState::Sent | SourceState::Acked | SourceState::Stalled
        )
    }
}

/// One outstanding or finished request to a peer for a fact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    pub request: MessageId,
    pub to: AgentId,
    pub kind: BodyKind,
    pub subtask: TaskId,
    pub state: SourceState,
    /// Agent clock when the request was sent (replay-safe).
    pub sent_at_ms: u64,
    /// A coordinator asked the peer for the status of this request.
    pub status_asked: bool,
    /// Last progress / status note the peer sent about this request.
    pub status: Option<String>,
}

impl SourceState {
    pub fn name(self) -> &'static str {
        match self {
            SourceState::Sent => "sent",
            SourceState::Acked => "acked",
            SourceState::Answered => "answered",
            SourceState::NotFound => "not_found",
            SourceState::Unresolved => "unresolved",
            SourceState::Cancelled => "cancelled",
            SourceState::Failed => "failed",
            SourceState::Lost => "lost",
            SourceState::Unacked => "unacked",
            SourceState::Stalled => "stalled",
        }
    }

    /// Finished without evidence in a way that makes asking someone else useful.
    pub fn unsuccessful(self) -> bool {
        matches!(
            self,
            SourceState::Failed
                | SourceState::Lost
                | SourceState::Unacked
                | SourceState::NotFound
                | SourceState::Unresolved
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evidence {
    pub reference: EvidenceRef,
    /// Exact span text once fetched and verified (or found locally).
    pub text: Option<String>,
    pub from: AgentId,
    /// Document versions of the searched shard that resolved the query's placeholders
    /// when this evidence was found locally (empty otherwise). A change of any of them
    /// invalidates the evidence even though its own document is unchanged.
    pub depends_on: Vec<PlaceholderSource>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FactStatus {
    Known,
    Fetching,
    KnownUnfetched,
    SearchingLocal,
    WaitingRemote,
    NotFoundLocal,
    Unavailable,
    Missing,
}

impl FactStatus {
    pub fn name(self) -> &'static str {
        match self {
            FactStatus::Known => "known",
            FactStatus::Fetching => "fetching",
            FactStatus::KnownUnfetched => "known_unfetched",
            FactStatus::SearchingLocal => "searching_local",
            FactStatus::WaitingRemote => "waiting_remote",
            FactStatus::NotFoundLocal => "not_found_local",
            FactStatus::Unavailable => "unavailable",
            FactStatus::Missing => "missing",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactState {
    pub spec: FactSpec,
    pub evidence: Option<Evidence>,
    pub local: LocalSearch,
    pub sources: Vec<Source>,
    /// Communication policy found no (further) peer to ask.
    pub remote_exhausted: bool,
    /// Finding already sent to the delegator.
    pub shared: bool,
    pub fetching: bool,
    /// Placeholders the last local search could not resolve.
    pub unresolved: Vec<String>,
    /// The agent's document-update count when the running local search started.
    pub search_updates: u64,
}

impl FactState {
    pub fn new(spec: FactSpec) -> Self {
        Self {
            spec,
            evidence: None,
            local: LocalSearch::NotTried,
            sources: Vec::new(),
            remote_exhausted: false,
            shared: false,
            fetching: false,
            unresolved: Vec::new(),
            search_updates: 0,
        }
    }

    pub fn key(&self) -> &str {
        &self.spec.request.key
    }

    pub fn pending_sources(&self) -> bool {
        self.sources.iter().any(|s| s.state.pending())
    }

    /// Peers not to ask again: every source except those that failed (transport rejection,
    /// timeout, undeliverable evidence), could not resolve the query's placeholders, lost
    /// their reply, or were never acknowledged. Such a peer may be asked again while fewer
    /// than [`MAX_ATTEMPTS_PER_PEER`] of its attempts failed or came back unresolved and it
    /// was asked fewer than [`MAX_TOTAL_ATTEMPTS_PER_PEER`] times in total (losses say
    /// nothing about the peer).
    pub fn asked_peers(&self) -> impl Iterator<Item = &AgentId> {
        self.sources
            .iter()
            .filter(|s| {
                let to_peer = || self.sources.iter().filter(|o| o.to == s.to);
                let count = |states: &[SourceState]| {
                    to_peer().filter(|o| states.contains(&o.state)).count()
                };
                let retryable = matches!(
                    s.state,
                    SourceState::Failed
                        | SourceState::Unresolved
                        | SourceState::Lost
                        | SourceState::Unacked
                );
                !retryable
                    || to_peer().count() >= MAX_TOTAL_ATTEMPTS_PER_PEER
                    || count(&[SourceState::Failed, SourceState::Unresolved])
                        >= MAX_ATTEMPTS_PER_PEER
            })
            .map(|s| &s.to)
    }

    /// Any work for this fact still running (local search, remote request, fetch).
    pub fn has_pending_work(&self) -> bool {
        self.local == LocalSearch::Running || self.pending_sources() || self.fetching
    }

    pub fn status(&self) -> FactStatus {
        if let Some(e) = &self.evidence {
            return if e.text.is_some() {
                FactStatus::Known
            } else if self.fetching {
                FactStatus::Fetching
            } else {
                FactStatus::KnownUnfetched
            };
        }
        if self.local == LocalSearch::Running {
            FactStatus::SearchingLocal
        } else if self.pending_sources() {
            FactStatus::WaitingRemote
        } else if self.remote_exhausted {
            FactStatus::Unavailable
        } else if matches!(
            self.local,
            LocalSearch::NotFound | LocalSearch::Unresolved | LocalSearch::Aborted
        ) && self.sources.is_empty()
        {
            FactStatus::NotFoundLocal
        } else {
            FactStatus::Missing
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Task {
    pub id: TaskId,
    pub origin: TaskOrigin,
    pub question: String,
    pub answer_template: String,
    pub facts: Vec<FactState>,
    /// Payload items attached by the peer that sent this task (exact evidence it held).
    pub context: Vec<PayloadItem>,
    pub status: TaskStatus,
    /// Bumped by every material event (results, corrections, cancel, tool/fetch outcomes).
    /// A decision computed on an older value is stale and must not commit.
    pub material: u64,
    pub depth_budget: u8,
    pub completions: u32,
    /// Candidate commands the task environment offered for this task's next step. Replaced
    /// on every proposal reply, cleared when one executes. Empty without an environment.
    #[serde(default)]
    pub proposals: Vec<crate::environment::Proposal>,
    /// Commands already executed in the task environment, oldest first, bounded by
    /// `Limits::max_observations`. Part of every decision packet's evidence.
    #[serde(default)]
    pub observations: Vec<crate::environment::Observation>,
    /// True while the task environment has not answered for this task's current step: set when
    /// the runtime asks, cleared when the reply commits. A root task cannot be completed while
    /// this is set (the environment might still offer a step), so completion never races a
    /// proposal request. Committed state, so replay rebuilds it exactly.
    #[serde(default)]
    pub awaiting_environment: bool,
    /// Commands this task's environment has run (including one interrupted by a restart).
    /// The observation *list* is bounded by `Limits::max_observations`, so the step number
    /// must come from this counter: otherwise a rerun of the same command after the window
    /// filled would look like a replay of the last step and never execute.
    #[serde(default)]
    pub commands_run: u32,
    /// Decisions committed while a proposal was live and a command was *not* chosen. A live
    /// proposal withholds completion, so a head that never selects `run_command` (a real model
    /// prefers defer/wait, measured) would strand the task: after
    /// `Limits`/`NodeConfig::max_proposal_idle` such decisions the offers are dropped and the
    /// task may complete. Committed state, so replay drops them at the same point.
    #[serde(default)]
    pub proposal_idle: u32,
    /// When the task became terminal (`Done`/`Cancelled`), stamped from the agent's event clock.
    /// Retention keeps the newest terminal bodies and archives the oldest first (issue #41).
    #[serde(default)]
    pub closed_at: Option<u64>,
}

impl Task {
    pub fn new(
        id: TaskId,
        origin: TaskOrigin,
        question: String,
        answer_template: String,
        facts: Vec<FactSpec>,
        depth_budget: u8,
    ) -> Self {
        Self {
            id,
            origin,
            question,
            answer_template,
            facts: facts.into_iter().map(FactState::new).collect(),
            context: Vec::new(),
            status: TaskStatus::Open,
            material: 0,
            depth_budget,
            completions: 0,
            proposals: Vec::new(),
            observations: Vec::new(),
            awaiting_environment: false,
            commands_run: 0,
            proposal_idle: 0,
            closed_at: None,
        }
    }

    /// Records that the environment has (not) been asked for this task's current step.
    pub fn set_awaiting_environment(&mut self, awaiting: bool) {
        self.awaiting_environment = awaiting;
    }

    /// Number of the observation the next executed command produces (1-based): every command
    /// this task's environment ran, not just those whose output is still in the window.
    pub fn next_step(&self) -> u32 {
        self.commands_run.saturating_add(1)
    }

    /// The live proposal with `id`, if it offers exactly `command` (or, for an `sql` proposal,
    /// exactly that statement as `text`, with `command` empty).
    pub fn proposal(&self, id: &str, command: &str) -> Option<&crate::environment::Proposal> {
        self.proposals
            .iter()
            .find(|p| p.id == id && p.text() == command)
    }

    /// Keeps one observation, dropping the oldest beyond `max_observations`.
    pub fn record_observation(
        &mut self,
        observation: crate::environment::Observation,
        max_observations: usize,
    ) {
        self.commands_run = self.commands_run.saturating_add(1);
        self.observations.push(observation);
        let excess = self
            .observations
            .len()
            .saturating_sub(max_observations.max(1));
        if excess > 0 {
            self.observations.drain(..excess);
        }
    }

    pub fn fact_index(&self, key: &str) -> Option<usize> {
        self.facts.iter().position(|f| f.key() == key)
    }

    /// A local search for fact `i` may start only once its same-task dependencies have
    /// extractable evidence. Needs outside this task may still resolve from the shard.
    pub fn local_search_allowed(&self, i: usize) -> bool {
        let f = &self.facts[i];
        let held_text = |key: &str| {
            self.facts
                .iter()
                .find(|candidate| candidate.key() == key)
                .and_then(|candidate| candidate.evidence.as_ref()?.text.as_deref())
                .or_else(|| {
                    self.context
                        .iter()
                        .find(|item| item.fact == key)
                        .map(|item| item.text.as_str())
                })
        };
        if !f.spec.request.needs.iter().all(|need| {
            let Some(prerequisite) = self
                .facts
                .iter()
                .find(|candidate| candidate.key() == need.fact)
            else {
                return true;
            };
            prerequisite
                .evidence
                .as_ref()
                .and_then(|evidence| evidence.text.as_deref())
                .or_else(|| {
                    self.context
                        .iter()
                        .find(|item| item.fact == need.fact)
                        .map(|item| item.text.as_str())
                })
                .is_some_and(|text| need.value.extract(text).is_some())
        }) {
            return false;
        }
        match f.local {
            LocalSearch::NotTried => true,
            LocalSearch::Unresolved => f.unresolved.iter().all(|key| held_text(key).is_some()),
            _ => false,
        }
    }

    /// Exact evidence this task holds, one item per fact key: its own facts' verified
    /// evidence text first, then the payload items it was sent with.
    pub fn held_items(&self) -> Vec<PayloadItem> {
        let mut out: Vec<PayloadItem> = self
            .facts
            .iter()
            .filter_map(|f| {
                let e = f.evidence.as_ref()?;
                Some(PayloadItem {
                    fact: f.key().to_owned(),
                    reference: e.reference.clone(),
                    text: e.text.clone()?,
                })
            })
            .collect();
        for c in &self.context {
            if !out.iter().any(|o| o.fact == c.fact) {
                out.push(c.clone());
            }
        }
        out
    }

    /// Keys of placeholders reported unresolved by facts that have no evidence.
    pub fn unresolved(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for f in self.facts.iter().filter(|f| f.evidence.is_none()) {
            for k in &f.unresolved {
                if !out.contains(k) {
                    out.push(k.clone());
                }
            }
        }
        out
    }

    pub fn ready(&self) -> bool {
        self.facts.iter().all(|f| f.status() == FactStatus::Known)
    }

    pub fn has_pending_work(&self) -> bool {
        self.facts.iter().any(FactState::has_pending_work)
    }

    pub fn is_open(&self) -> bool {
        self.status == TaskStatus::Open
    }

    pub fn result_status(&self) -> ResultStatus {
        let known = self
            .facts
            .iter()
            .filter(|f| f.status() == FactStatus::Known)
            .count();
        if known == self.facts.len() {
            ResultStatus::Completed
        } else if known == 0 {
            ResultStatus::NotFound
        } else {
            ResultStatus::Partial
        }
    }

    /// Fills `{key}` placeholders with exact evidence text (or `[missing: key]`).
    pub fn render_answer(&self) -> String {
        let mut out = self.answer_template.clone();
        for f in &self.facts {
            let value = f
                .evidence
                .as_ref()
                .and_then(|e| e.text.clone())
                .unwrap_or_else(|| format!("[missing: {}]", f.key()));
            out = out.replace(&format!("{{{}}}", f.key()), &value);
        }
        out
    }

    /// Every content version the task's answer depends on: each fact's evidence and the
    /// documents that resolved its query placeholders (a publication's read set).
    pub fn read_set(&self) -> Vec<EvidenceRead> {
        let mut out = Vec::new();
        for f in &self.facts {
            let Some(e) = &f.evidence else { continue };
            out.push(EvidenceRead {
                fact: f.key().to_owned(),
                placeholder: None,
                source: e.reference.source.clone(),
                hash: e.reference.hash,
            });
            out.extend(e.depends_on.iter().map(|d| EvidenceRead {
                fact: f.key().to_owned(),
                placeholder: Some(d.fact.clone()),
                source: d.source.clone(),
                hash: d.hash,
            }));
        }
        out
    }

    /// Indices of facts with evidence whose query needs one of `keys` (transitively) and
    /// took that value from the task (its evidence or the requester's payload), not from
    /// the searched shard: such evidence was found with a value that `keys` no longer have.
    pub fn dependents_of(&self, keys: &[String]) -> Vec<usize> {
        let mut changed: Vec<String> = keys.to_vec();
        let mut out = Vec::new();
        loop {
            let before = out.len();
            for (i, f) in self.facts.iter().enumerate() {
                let Some(e) = &f.evidence else { continue };
                if out.contains(&i) {
                    continue;
                }
                let from_task = |need: &str| !e.depends_on.iter().any(|d| d.fact == need);
                if f.spec
                    .request
                    .needs
                    .iter()
                    .any(|n| changed.contains(&n.fact) && from_task(&n.fact))
                {
                    out.push(i);
                    changed.push(f.key().to_owned());
                }
            }
            if out.len() == before {
                return out;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fact_with(states: &[(&str, SourceState)]) -> FactState {
        let mut f = FactState::new(FactSpec {
            request: FactRequest {
                key: "orbit".into(),
                topic: "orbit".into(),
                query: "orbit".into(),
                needs: vec![],
            },
            max_sources: 1,
        });
        for (i, &(to, state)) in states.iter().enumerate() {
            f.sources.push(Source {
                request: MessageId::derive(&AgentId::new("a0"), 0, i as u64 + 1),
                to: AgentId::new(to),
                kind: BodyKind::EvidenceRequest,
                subtask: TaskId::new(format!("t1/{i}")),
                state,
                sent_at_ms: 0,
                status_asked: false,
                status: None,
            });
        }
        f
    }

    fn asked(f: &FactState) -> Vec<&str> {
        f.asked_peers().map(AgentId::as_str).collect()
    }

    /// Each kind of unsuccessful attempt has its budget per peer and fact: failed or
    /// unresolved `MAX_ATTEMPTS_PER_PEER`, and all attempts together (lost requests and
    /// replies count only here) `MAX_TOTAL_ATTEMPTS_PER_PEER`; any other outcome is final.
    #[test]
    fn each_kind_of_unsuccessful_attempt_has_its_retry_budget() {
        use SourceState::*;
        for (state, limit) in [
            (Unacked, MAX_TOTAL_ATTEMPTS_PER_PEER),
            (Lost, MAX_TOTAL_ATTEMPTS_PER_PEER),
            (Failed, MAX_ATTEMPTS_PER_PEER),
            (Unresolved, MAX_ATTEMPTS_PER_PEER),
        ] {
            let below = vec![("a1", state); limit - 1];
            assert!(asked(&fact_with(&below)).is_empty(), "{state:?}");
            let at = vec![("a1", state); limit];
            assert!(asked(&fact_with(&at)).contains(&"a1"), "{state:?}");
        }
        let mixed = [("a1", Lost), ("a1", Lost), ("a1", Failed)];
        assert!(
            asked(&fact_with(&mixed)).is_empty(),
            "losses used the failure budget"
        );
        let mixed = [("a1", Failed), ("a1", Lost), ("a1", Failed)];
        assert!(asked(&fact_with(&mixed)).contains(&"a1"));
        let mut mixed = vec![("a1", Unacked); MAX_TOTAL_ATTEMPTS_PER_PEER - 2];
        mixed.push(("a1", Lost));
        assert!(
            asked(&fact_with(&mixed)).is_empty(),
            "losses of either kind share the total"
        );
        mixed.push(("a1", Lost));
        assert!(
            asked(&fact_with(&mixed)).contains(&"a1"),
            "every attempt counts toward the total"
        );
        assert_eq!(asked(&fact_with(&[("a1", NotFound), ("a2", Lost)])), ["a1"]);
    }
}

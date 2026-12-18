//! Sensorium: a bounded `self.*` block of structured self-state in every decision packet
//! (docs/ARCHITECTURE.md, "Sensorium"). Opt-in (`NodeConfig::sensorium`); off, packets are
//! byte-identical to a build without it.
//!
//! Two parts, no model calls:
//! - [`SelfHistory`] is part of `AgentState`: folded from every committed event (live and
//!   replay alike) with the event's logged clock, so it is a pure function of the durable
//!   log prefix, is checkpointed, and survives restarts (history-backed vitals).
//! - [`Sensed`] holds the live-only inputs (agent clock at decision time, backoff streak,
//!   liveness re-decisions, budgets, children's health/load). It is logged in the
//!   `Committed` record, so the block re-renders exactly from the log:
//!   `facts(state_at(sensed.offset), task, sensed)`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use swarm_model::PacketFact;
use swarm_model::catalog::{DEFER, WAIT};

use crate::agent::AgentEvent;
use crate::protocol::{AgentId, DeliveryStatus, ResultStatus, TaskId};
use crate::task::{SourceState, Task, TaskStatus};

/// Key prefix of every sensorium fact.
pub const PREFIX: &str = "self.";
/// Bound of the whole block (keys + values + 4 per fact, as `DecisionPacket::rendered_len`).
pub const MAX_BLOCK_BYTES: usize = 1024;
const MAX_VALUE_BYTES: usize = 200;
/// Rolling window of `self.failures` (agent clock).
pub const FAILURE_WINDOW_MS: u64 = 30_000;
const FAILURE_RING: usize = 64;
/// Rolling window of `self.success` (closed tasks).
pub const OUTCOME_RING: usize = 20;
const QUESTION_RING: usize = 64;
const MAX_KEYWORDS: usize = 32;
const MAX_LISTED: usize = 4;
const MAX_CHILDREN: usize = 8;

pub const TASK_AGE_MS: &str = "self.task_age_ms";
pub const SINCE_PROGRESS_MS: &str = "self.since_progress_ms";
pub const NOOP_STREAK: &str = "self.noop_streak";
pub const REDECISIONS: &str = "self.redecisions";
pub const REQUESTS: &str = "self.requests";
pub const FAILURES: &str = "self.failures";
pub const BUDGET: &str = "self.budget";
pub const CHILDREN: &str = "self.children";
pub const SUCCESS: &str = "self.success";
pub const KINDS: &str = "self.kinds";
pub const NOVELTY: &str = "self.novelty";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FailureKind {
    Timeout,
    Rejected,
    Invalid,
    Unresolved,
}

impl FailureKind {
    const ALL: [FailureKind; 4] = [
        FailureKind::Timeout,
        FailureKind::Rejected,
        FailureKind::Invalid,
        FailureKind::Unresolved,
    ];
    fn name(self) -> &'static str {
        match self {
            FailureKind::Timeout => "timeout",
            FailureKind::Rejected => "rejected",
            FailureKind::Invalid => "invalid",
            FailureKind::Unresolved => "unresolved",
        }
    }
}

/// Per-task clock and no-progress bookkeeping (from the log).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskClock {
    pub created_ms: u64,
    /// Agent clock of the last material event (`Task::material` changed).
    pub material_ms: u64,
    material: u64,
    /// Committed choices since the last material event that changed nothing.
    pub noop_streak: u32,
    pub streak_defer: u32,
    pub streak_wait: u32,
    pub streak_invalid: u32,
    /// Kinds chosen for this task (credited to per-kind task outcomes when it closes).
    kinds: BTreeMap<String, u32>,
    unresolved: u32,
    closed: bool,
}

/// Per-kind outcome statistics of this agent's committed choices.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KindStats {
    pub chosen: u64,
    pub invalid: u64,
    /// Closed tasks this kind was chosen in: completed (`Completed`) / not.
    pub tasks_ok: u64,
    pub tasks_failed: u64,
}

/// History-backed vitals (part of `AgentState`; folded from the log).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfHistory {
    pub tasks: BTreeMap<TaskId, TaskClock>,
    /// (agent clock, kind), newest last.
    pub failures: VecDeque<(u64, FailureKind)>,
    /// Closed (done) tasks, newest last: completed or not.
    pub outcomes: VecDeque<bool>,
    pub closed_total: u64,
    pub completed_total: u64,
    pub kinds: BTreeMap<String, KindStats>,
    /// Keyword sets of past task questions (novelty), newest last.
    pub questions: VecDeque<(TaskId, Vec<String>)>,
}

/// What an event means for the vitals (taken before it is applied).
#[derive(Clone, Debug)]
pub enum Note {
    Committed { task: TaskId, kind: String },
    TimedOut,
    Rejected,
    Other,
}

impl Note {
    pub fn of(ev: &AgentEvent) -> Self {
        match ev {
            AgentEvent::Committed { task, action, .. } => Note::Committed {
                task: task.clone(),
                kind: action.kind.clone(),
            },
            AgentEvent::RequestTimedOut { .. } => Note::TimedOut,
            AgentEvent::Delivery {
                status: DeliveryStatus::Rejected(_),
                ..
            } => Note::Rejected,
            _ => Note::Other,
        }
    }
}

fn is_closed(s: &TaskStatus) -> bool {
    matches!(s, TaskStatus::Done(_) | TaskStatus::Cancelled)
}

impl SelfHistory {
    fn fail(&mut self, at_ms: u64, kind: FailureKind) {
        self.failures.push_back((at_ms, kind));
        while self.failures.len() > FAILURE_RING {
            self.failures.pop_front();
        }
    }

    /// Folds one applied event. `valid` = a `Committed` choice executed on the state.
    pub fn observe(
        &mut self,
        at_ms: u64,
        note: &Note,
        valid: Option<bool>,
        tasks: &BTreeMap<TaskId, Task>,
    ) {
        match note {
            Note::Committed { kind, .. } => {
                let s = self.kinds.entry(kind.clone()).or_default();
                s.chosen += 1;
                if valid == Some(false) {
                    s.invalid += 1;
                    self.fail(at_ms, FailureKind::Invalid);
                }
            }
            Note::TimedOut => self.fail(at_ms, FailureKind::Timeout),
            Note::Rejected => self.fail(at_ms, FailureKind::Rejected),
            Note::Other => {}
        }
        for (id, t) in tasks {
            if !self.tasks.contains_key(id) {
                self.tasks.insert(
                    id.clone(),
                    TaskClock {
                        created_ms: at_ms,
                        material_ms: at_ms,
                        material: t.material,
                        closed: is_closed(&t.status),
                        ..Default::default()
                    },
                );
                let kw = keywords(&t.question);
                if !kw.is_empty() {
                    self.questions.push_back((id.clone(), kw));
                    while self.questions.len() > QUESTION_RING {
                        self.questions.pop_front();
                    }
                }
            }
            let c = self.tasks.get_mut(id).expect("inserted");
            if let Note::Committed { task, kind } = note
                && task == id
            {
                *c.kinds.entry(kind.clone()).or_default() += 1;
            }
            if c.material != t.material {
                c.material = t.material;
                c.material_ms = at_ms;
                c.noop_streak = 0;
                c.streak_defer = 0;
                c.streak_wait = 0;
                c.streak_invalid = 0;
            } else if let Note::Committed { task, kind } = note
                && task == id
            {
                c.noop_streak += 1;
                if valid == Some(false) {
                    c.streak_invalid += 1;
                } else if kind == DEFER {
                    c.streak_defer += 1;
                } else if kind == WAIT {
                    c.streak_wait += 1;
                }
            }
            let unresolved = t
                .facts
                .iter()
                .flat_map(|f| &f.sources)
                .filter(|s| s.state == SourceState::Unresolved)
                .count() as u32;
            let new_unresolved = unresolved.saturating_sub(c.unresolved);
            c.unresolved = unresolved;
            let closed = is_closed(&t.status);
            let newly_closed = closed && !c.closed;
            c.closed = closed;
            let credited: Vec<String> = if newly_closed {
                c.kinds.keys().cloned().collect()
            } else {
                Vec::new()
            };
            for _ in 0..new_unresolved {
                self.fail(at_ms, FailureKind::Unresolved);
            }
            if newly_closed && let TaskStatus::Done(status) = &t.status {
                let ok = *status == ResultStatus::Completed;
                self.closed_total += 1;
                self.completed_total += u64::from(ok);
                self.outcomes.push_back(ok);
                while self.outcomes.len() > OUTCOME_RING {
                    self.outcomes.pop_front();
                }
                for k in credited {
                    let s = self.kinds.entry(k).or_default();
                    if ok {
                        s.tasks_ok += 1;
                    } else {
                        s.tasks_failed += 1;
                    }
                }
            }
        }
    }

    /// 1 − max keyword Jaccard of `task`'s question against past task questions, and the
    /// number of past tasks compared.
    pub fn novelty(&self, task: &Task) -> (f64, usize) {
        let kw = keywords(&task.question);
        let mut best = 0.0f64;
        let mut n = 0;
        for (id, past) in &self.questions {
            if *id == task.id {
                continue;
            }
            n += 1;
            best = best.max(jaccard(&kw, past));
        }
        (1.0 - best, n)
    }
}

/// A child's health and load at decision time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildVital {
    pub agent: AgentId,
    pub available: bool,
    pub load: u32,
    pub retired: bool,
}

/// Live-only inputs of one decision's sensorium block (logged in `Committed`, traced as
/// `decision.sensorium`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sensed {
    /// `AgentState::offset` the block was computed at (the state is the log prefix).
    pub offset: u64,
    /// Agent clock at decision time.
    pub now_ms: u64,
    /// Liveness backoff exponent of the task (live scheduling state).
    pub backoff_streak: u32,
    /// Liveness re-decisions of the task since its last material event.
    pub liveness_redecisions: u32,
    /// Inference budget left on the node (`None` = unlimited).
    pub inference_left: Option<u64>,
    /// Growth budget left: (agents on the node, children of this agent); `None` = off.
    pub growth_left: Option<(u64, u64)>,
    pub children: Vec<ChildVital>,
}

fn clip(s: String) -> String {
    if s.len() <= MAX_VALUE_BYTES {
        return s;
    }
    let mut end = MAX_VALUE_BYTES;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

/// The `self.*` block: a pure function of the history (state at `sensed.offset`), the
/// task as decided, and the logged live inputs. Bounded by [`MAX_BLOCK_BYTES`].
pub fn facts(h: &SelfHistory, task: &Task, s: &Sensed) -> Vec<PacketFact> {
    let clock = h.tasks.get(&task.id).cloned().unwrap_or_default();
    let mut out: Vec<(&str, String)> = vec![
        (
            TASK_AGE_MS,
            s.now_ms.saturating_sub(clock.created_ms).to_string(),
        ),
        (
            SINCE_PROGRESS_MS,
            s.now_ms.saturating_sub(clock.material_ms).to_string(),
        ),
        (
            NOOP_STREAK,
            format!(
                "{} (defer {}, wait {}, invalid {})",
                clock.noop_streak, clock.streak_defer, clock.streak_wait, clock.streak_invalid
            ),
        ),
        (
            REDECISIONS,
            format!(
                "liveness {}, backoff {}",
                s.liveness_redecisions, s.backoff_streak
            ),
        ),
    ];
    // Outstanding requests of this task (one line per request id), with ages and replies.
    let mut seen = BTreeSet::new();
    let mut pending = Vec::new();
    let mut settled: BTreeMap<&'static str, u32> = BTreeMap::new();
    for src in task.facts.iter().flat_map(|f| &f.sources) {
        if !seen.insert(src.request) {
            continue;
        }
        if src.state.pending() {
            pending.push(src);
        } else {
            *settled.entry(src.state.name()).or_default() += 1;
        }
    }
    pending.sort_by_key(|s| (s.sent_at_ms, s.to.to_string()));
    let mut req = format!("{} pending", pending.len());
    for (i, p) in pending.iter().take(MAX_LISTED).enumerate() {
        req.push_str(if i == 0 { ": " } else { "; " });
        req.push_str(&format!(
            "{} {} {}ms",
            p.to,
            p.state.name(),
            s.now_ms.saturating_sub(p.sent_at_ms)
        ));
        if let Some(note) = &p.status {
            req.push_str(&format!(
                " status '{}'",
                note.chars().take(40).collect::<String>()
            ));
        }
    }
    if pending.len() > MAX_LISTED {
        req.push_str(&format!("; +{} more", pending.len() - MAX_LISTED));
    }
    if !settled.is_empty() {
        let parts: Vec<String> = settled.iter().map(|(k, v)| format!("{k} {v}")).collect();
        req.push_str(&format!("; settled {}", parts.join(", ")));
    }
    out.push((REQUESTS, req));
    let since = s.now_ms.saturating_sub(FAILURE_WINDOW_MS);
    let counts: Vec<String> = FailureKind::ALL
        .iter()
        .map(|k| {
            let n = h
                .failures
                .iter()
                .filter(|(at, f)| f == k && *at >= since)
                .count();
            format!("{} {n}", k.name())
        })
        .collect();
    out.push((
        FAILURES,
        format!("last {}s: {}", FAILURE_WINDOW_MS / 1000, counts.join(", ")),
    ));
    let inference = s
        .inference_left
        .map_or_else(|| "unlimited".to_owned(), |n| n.to_string());
    let mut budget = format!("inference {inference}");
    if let Some((agents, children)) = s.growth_left {
        budget.push_str(&format!(", growth agents {agents}, children {children}"));
    }
    out.push((BUDGET, budget));
    if !s.children.is_empty() {
        let parts: Vec<String> = s
            .children
            .iter()
            .take(MAX_CHILDREN)
            .map(|c| {
                let health = if c.retired {
                    "retired"
                } else if c.available {
                    "available"
                } else {
                    "unavailable"
                };
                format!("{}:{health}:load{}", c.agent, c.load)
            })
            .collect();
        out.push((CHILDREN, parts.join(",")));
    }
    let ok = h.outcomes.iter().filter(|o| **o).count();
    out.push((
        SUCCESS,
        format!(
            "last {}: {ok}/{} tasks completed; all {}/{}",
            OUTCOME_RING,
            h.outcomes.len(),
            h.completed_total,
            h.closed_total
        ),
    ));
    let mut kinds: Vec<(&String, &KindStats)> = h.kinds.iter().collect();
    kinds.sort_by(|a, b| b.1.chosen.cmp(&a.1.chosen).then_with(|| a.0.cmp(b.0)));
    if !kinds.is_empty() {
        let parts: Vec<String> = kinds
            .iter()
            .take(MAX_LISTED + 1)
            .map(|(k, s)| {
                format!(
                    "{k} {} (invalid {}, tasks ok {}/{})",
                    s.chosen,
                    s.invalid,
                    s.tasks_ok,
                    s.tasks_ok + s.tasks_failed
                )
            })
            .collect();
        out.push((KINDS, parts.join("; ")));
    }
    let (novelty, n) = h.novelty(task);
    out.push((NOVELTY, format!("{novelty:.2} (vs {n} past tasks)")));
    let mut block = Vec::new();
    let mut used = 0;
    for (key, value) in out {
        let value = clip(value);
        let len = key.len() + value.len() + 4;
        if used + len > MAX_BLOCK_BYTES {
            break;
        }
        used += len;
        block.push(PacketFact {
            key: key.to_owned(),
            value,
        });
    }
    block
}

/// A `self.*` key (ignored by the deterministic-test rule table).
pub fn is_self_key(key: &str) -> bool {
    key.starts_with(PREFIX)
}

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "are", "was", "what", "which", "who", "whom", "whose", "where", "when",
    "how", "why", "does", "did", "with", "from", "that", "this", "these", "those", "into", "its",
    "their", "there", "has", "have", "had", "been", "being", "about", "any", "all", "our", "your",
    "you", "can", "will", "would", "should", "could", "not", "but", "per", "each", "than", "then",
    "them", "they", "his", "her", "him", "she", "use", "using", "task",
];

/// Lower-cased alphanumeric keywords (≥ 3 chars, no stop words), sorted and unique,
/// at most 32 (the first ones in sort order).
pub fn keywords(text: &str) -> Vec<String> {
    let mut set = BTreeSet::new();
    for w in text.split(|c: char| !c.is_alphanumeric()) {
        if w.chars().count() < 3 {
            continue;
        }
        let w = w.to_lowercase();
        if STOPWORDS.contains(&w.as_str()) {
            continue;
        }
        set.insert(w);
    }
    set.into_iter().take(MAX_KEYWORDS).collect()
}

/// Jaccard similarity of two sorted, unique keyword lists.
pub fn jaccard(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let (mut i, mut j, mut inter) = (0, 0, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
        }
    }
    inter as f64 / (a.len() + b.len() - inter) as f64
}

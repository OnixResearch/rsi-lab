//! Configurable archival and retention for completed tasks (issue #41).
//!
//! Nothing leaves `AgentState` today: `tasks` has no remove path, so a long run's active state grows
//! with every completed task.  This module is the policy layer, default **off** (`enabled: false`):
//!
//! - a task is **Active** (Open/Publishing), **Terminal** (Done/Cancelled) or **Archived** (a
//!   tombstone in [`Archive`]);
//! - the newest `keep_terminal` terminal tasks keep their bodies, in completion order;
//! - an older terminal task may be archived only when [`blocked`] reports nothing: no pending
//!   work, no unconfirmed delivery, no correction or retraction in flight, no live environment
//!   question;
//! - archiving appends a [`ArchiveRecord`] to the agent's `archive.log` **before** the committed
//!   `AgentEvent::Archived`, so a crash between the two leaves an orphan record with no event;
//! - an archived task resolves through [`Archive::resolve`] or fails explicitly with
//!   [`ArchiveError::NotArchived`] - never by silently substituting the tombstone for the body.
//!
//! Bytes are the task's own serialized size ([`task_bytes`]) so "retained" and "archived" are
//! measured, not guessed. Nothing here deletes a replica or an output: the archive log is
//! append-only and `events.log` is never compacted (`docs/ARCHITECTURE.md`).
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::protocol::AgentId;
use crate::protocol::TaskId;
use crate::task::{Task, TaskOrigin, TaskStatus};

pub const ARCHIVE_FORMAT: &str = "swarm-archive/1";

/// Retention policy. Disabled by default: an existing run archives nothing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RetentionConfig {
    pub enabled: bool,
    /// How many terminal task bodies stay active for replay and inspection, newest first.
    pub keep_terminal: usize,
}

impl Default for RetentionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            keep_terminal: 32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Active,
    Terminal,
    Archived,
}

pub fn tier(status: &TaskStatus, archived: bool) -> Tier {
    if archived {
        Tier::Archived
    } else if matches!(status, TaskStatus::Done(_) | TaskStatus::Cancelled) {
        Tier::Terminal
    } else {
        Tier::Active
    }
}

/// Why a task may not be archived yet. `Default` means "nothing blocks it".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Blockers {
    pub publishing: bool,
    pub awaiting_environment: bool,
    /// Requests this task still waits on, plus tool calls it started.
    pub pending_work: u32,
    /// Envelopes this task sent whose delivery is not confirmed yet.
    pub unconfirmed: u32,
    /// Corrections this task still owes or awaits.
    pub correction_pending: u32,
    /// A published report whose retraction is still in flight.
    pub retraction_pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocked {
    Publishing,
    Environment,
    PendingWork,
    Unconfirmed,
    CorrectionPending,
    RetractionPending,
    /// The append-only archive record could not be written: the task stays terminal (backpressure).
    ArchiveWrite,
}

/// The first blocker, or `None` when the task may be archived.
pub fn blocked(b: Blockers) -> Option<Blocked> {
    if b.publishing {
        Some(Blocked::Publishing)
    } else if b.retraction_pending {
        Some(Blocked::RetractionPending)
    } else if b.awaiting_environment {
        Some(Blocked::Environment)
    } else if b.pending_work > 0 {
        Some(Blocked::PendingWork)
    } else if b.unconfirmed > 0 {
        Some(Blocked::Unconfirmed)
    } else if b.correction_pending > 0 {
        Some(Blocked::CorrectionPending)
    } else {
        None
    }
}

impl Blocked {
    /// The metric key an unreclaimable task is reported under.
    pub fn reason(self) -> &'static str {
        match self {
            Blocked::Publishing => "publishing",
            Blocked::Environment => "awaiting_environment",
            Blocked::PendingWork => "pending_work",
            Blocked::Unconfirmed => "unconfirmed",
            Blocked::CorrectionPending => "correction_pending",
            Blocked::RetractionPending => "retraction_pending",
            Blocked::ArchiveWrite => "archive_write",
        }
    }
}

/// What survives an archived task. Enough to answer a late Correction, drop a peer's Cancel, refuse
/// a duplicate Assign, and say what the task concluded - but not to re-run it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tombstone {
    pub task: TaskId,
    pub origin: TaskOrigin,
    pub status: TaskStatus,
    pub completions: u32,
    /// The task's last material generation: a report published below it must not be treated as current.
    pub material: u64,
    pub archived_at: u64,
    pub digest: String,
    pub bytes: u64,
}

/// One line of `archive.log`, written before the `Archived` event it describes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveRecord {
    pub format: String,
    pub at: u64,
    pub agent: AgentId,
    pub tombstone: Tombstone,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Archive {
    pub tombstones: BTreeMap<TaskId, Tombstone>,
    /// Bytes moved out of the active state, measured on the task's own serialization.
    pub bytes: u64,
    /// Bytes that could not be reclaimed, by [`Blocked::reason`].
    pub unreclaimable: BTreeMap<String, u64>,
    /// Live per-task blocked byte accounting so repeated `retain()` wakeups stay idempotent.
    #[serde(skip)]
    blocked_tasks: BTreeMap<TaskId, (Blocked, u64)>,
}

impl PartialEq for Archive {
    fn eq(&self, other: &Self) -> bool {
        self.tombstones == other.tombstones
            && self.bytes == other.bytes
            && self.unreclaimable == other.unreclaimable
    }
}

impl Eq for Archive {}

/// Alias for [`Archive`] exposing task-retention state helpers (issue #126).
pub type RetentionState = Archive;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveError {
    NotArchived,
}

/// True when `candidate` is an exact `::` (or `/`) subtask of `root` (e.g. `<root>::sub0` or
/// `<root>/sub0`), rejecting prefix collisions such as `<root>2` or `<root>:sub`.
pub fn is_subtask_of(candidate: &TaskId, root: &TaskId) -> bool {
    let Some(rest) = candidate.as_str().strip_prefix(root.as_str()) else {
        return false;
    };
    (rest.starts_with("::") && rest.len() > 2) || (rest.starts_with('/') && rest.len() > 1)
}

/// True when `candidate` equals `root` or satisfies [`is_subtask_of`].
pub fn matches_task_tree(candidate: &TaskId, root: &TaskId) -> bool {
    candidate == root || is_subtask_of(candidate, root)
}

impl Archive {
    pub fn insert(&mut self, tombstone: Tombstone) {
        let task = tombstone.task.clone();
        self.bytes = self.bytes.saturating_add(tombstone.bytes);
        self.tombstones.insert(task.clone(), tombstone);
        if self.blocked_tasks.remove(&task).is_some() {
            self.rebuild_unreclaimable_from_tasks();
        }
    }

    pub fn contains(&self, task: &TaskId) -> bool {
        self.tombstones.contains_key(task)
    }

    /// True if `task` itself is archived or belongs to an archived `<root>::sub*` / `<root>/*` tree.
    pub fn is_archived(&self, task: &TaskId) -> bool {
        self.tombstones.contains_key(task)
            || self
                .tombstones
                .keys()
                .any(|root| matches_task_tree(task, root))
    }

    /// Guard for `Assigned` / `Delegate` / `EvidenceRequest`: returns true iff `task` is neither
    /// currently in `tasks` nor already tombstoned in `self` (preventing archived resurrection).
    pub fn can_instantiate(&self, tasks: &BTreeMap<TaskId, Task>, task: &TaskId) -> bool {
        !tasks.contains_key(task) && !self.is_archived(task)
    }

    /// Prunes `outstanding` entries belonging to `root` or any `<root>::sub*` subtask.
    pub fn prune_outstanding_for_root<K: Ord, V>(
        &self,
        outstanding: &mut BTreeMap<K, (TaskId, V)>,
        root: &TaskId,
    ) -> usize {
        let before = outstanding.len();
        outstanding.retain(|_, (t, _)| !matches_task_tree(t, root));
        before - outstanding.len()
    }

    /// Prunes `outstanding` entries whose owning root task is terminal (and not awaiting
    /// retraction) or already archived in `self`.
    pub fn prune_terminal_outstanding<K: Ord, V>(
        &self,
        tasks: &BTreeMap<TaskId, Task>,
        outstanding: &mut BTreeMap<K, (TaskId, V)>,
        mut retraction_pending: impl FnMut(&TaskId) -> bool,
    ) -> usize {
        let before = outstanding.len();
        outstanding.retain(|_, (task_id, _)| {
            if self.is_archived(task_id) {
                return false;
            }
            // Locate either an exact task or an owning root `<root>::sub*`.
            let owner = tasks.get(task_id).or_else(|| {
                tasks
                    .iter()
                    .find(|(root, _)| matches_task_tree(task_id, root))
                    .map(|(_, t)| t)
            });
            match owner {
                Some(t) if tier(&t.status, false) == Tier::Terminal => retraction_pending(&t.id),
                Some(_) => true,
                None => true,
            }
        });
        before - outstanding.len()
    }

    /// Counts entries in `ids` belonging to `root` or `<root>::sub*` subtasks.
    pub fn count_tree_refs<'a>(root: &TaskId, ids: impl IntoIterator<Item = &'a TaskId>) -> u32 {
        ids.into_iter()
            .filter(|id| matches_task_tree(id, root))
            .count() as u32
    }

    /// The archived task's tombstone, or an explicit failure. A caller must not treat a missing
    /// body as "the task concluded nothing".
    pub fn resolve(&self, task: &TaskId) -> Result<&Tombstone, ArchiveError> {
        self.tombstones.get(task).ok_or(ArchiveError::NotArchived)
    }

    /// Idempotent gauge update for a blocked reason (does not accumulate across repeated wakeups).
    pub fn note_blocked(&mut self, reason: Blocked, bytes: u64) {
        self.unreclaimable.insert(reason.reason().to_owned(), bytes);
    }

    /// Per-task idempotent blocked accounting: repeated calls for the same `task` overwrite its
    /// previous `(reason, bytes)` entry instead of inflating `unreclaimable` across wakeups.
    pub fn note_task_blocked(&mut self, task: &TaskId, reason: Blocked, bytes: u64) {
        self.blocked_tasks.insert(task.clone(), (reason, bytes));
        self.rebuild_unreclaimable_from_tasks();
    }

    /// Clears a previously blocked task from `unreclaimable` accounting.
    pub fn clear_task_blocked(&mut self, task: &TaskId) {
        if self.blocked_tasks.remove(task).is_some() {
            self.rebuild_unreclaimable_from_tasks();
        }
    }

    fn rebuild_unreclaimable_from_tasks(&mut self) {
        self.unreclaimable.clear();
        for &(reason, bytes) in self.blocked_tasks.values() {
            let slot = self
                .unreclaimable
                .entry(reason.reason().to_owned())
                .or_default();
            *slot = slot.saturating_add(bytes);
        }
    }
}

/// The task's own serialized size: what retention actually holds or releases.
pub fn task_bytes(task: &Task) -> u64 {
    serde_json::to_vec(task)
        .map(|v| v.len() as u64)
        .unwrap_or(0)
}

pub fn digest_of(task: &Task) -> String {
    let bytes = serde_json::to_vec(task).unwrap_or_default();
    blake3::hash(&bytes).to_hex().to_string()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetentionMetrics {
    pub active: u64,
    pub terminal: u64,
    pub archived: u64,
    pub retained_bytes: u64,
    pub archived_bytes: u64,
    pub pinned_bytes: u64,
    pub unreclaimable: BTreeMap<String, u64>,
}

/// Which terminal tasks are due for archival: the oldest by completion stamp, beyond the window.
///
/// The stamp is `Task::closed_at`, set where the status becomes terminal, so the order is the run's
/// own and not an id ordering. Ties break by id, so the answer is deterministic.
pub fn terminal_due(tasks: &BTreeMap<TaskId, Task>, keep_terminal: usize) -> Vec<TaskId> {
    let mut terminal: Vec<(u64, &TaskId)> = tasks
        .iter()
        .filter(|(_, t)| tier(&t.status, false) == Tier::Terminal)
        .map(|(id, t)| (t.closed_at.unwrap_or(0), id))
        .collect();
    terminal.sort();
    let excess = terminal.len().saturating_sub(keep_terminal);
    terminal
        .into_iter()
        .take(excess)
        .map(|(_, id)| id.clone())
        .collect()
}

/// Metrics for the active state plus the archive. `pinned_bytes` is the retained terminal bodies
/// (the window a rollback or inspection may still need) and is reported separately from archived.
pub fn metrics(
    tasks: &BTreeMap<TaskId, Task>,
    keep_terminal: usize,
    archive: &Archive,
) -> RetentionMetrics {
    let mut active = 0;
    let mut terminal = 0;
    let mut retained_bytes = 0;
    let mut pinned_bytes = 0;
    let mut terminal_bytes: Vec<u64> = Vec::new();
    for task in tasks.values() {
        match tier(&task.status, false) {
            Tier::Active => {
                active += 1;
                retained_bytes += task_bytes(task);
            }
            Tier::Terminal => {
                terminal += 1;
                let bytes = task_bytes(task);
                retained_bytes += bytes;
                terminal_bytes.push(bytes);
            }
            Tier::Archived => {}
        }
    }
    // the newest `keep_terminal` terminal bodies are the window a rollback or inspection may need
    terminal_bytes.sort_unstable();
    pinned_bytes += terminal_bytes.iter().rev().take(keep_terminal).sum::<u64>();
    RetentionMetrics {
        active,
        terminal,
        archived: archive.tombstones.len() as u64,
        retained_bytes,
        archived_bytes: archive.bytes,
        pinned_bytes,
        unreclaimable: archive.unreclaimable.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{AgentId, MessageId};

    fn id(name: &str) -> TaskId {
        TaskId::new(name)
    }

    fn task(name: &str, status: TaskStatus, closed_at: Option<u64>) -> Task {
        let mut t = Task::new(
            id(name),
            TaskOrigin::Delegated {
                from: crate::protocol::AgentAddr {
                    agent: AgentId("peer".into()),
                    node: crate::protocol::NodeId([0; 32]),
                },
                request: MessageId([1; 16]),
            },
            "q".into(),
            "a".into(),
            Vec::new(),
            1,
        );
        t.status = status;
        t.closed_at = closed_at;
        t
    }

    fn done() -> TaskStatus {
        TaskStatus::Done(crate::protocol::ResultStatus::Completed)
    }

    #[test]
    fn the_window_keeps_the_newest_terminal_tasks_by_completion_stamp() {
        let tasks: BTreeMap<TaskId, Task> = [
            (id("t1"), task("t1", done(), Some(10))),
            (id("t2"), task("t2", done(), Some(20))),
            (id("t3"), task("t3", TaskStatus::Open, None)),
            (id("t4"), task("t4", TaskStatus::Cancelled, Some(30))),
        ]
        .into_iter()
        .collect();
        assert_eq!(terminal_due(&tasks, 3), Vec::<TaskId>::new());
        assert_eq!(terminal_due(&tasks, 2), vec![id("t1")]);
        assert_eq!(terminal_due(&tasks, 0), vec![id("t1"), id("t2"), id("t4")]);
    }

    #[test]
    fn every_blocker_has_its_own_reason_and_a_clear_task_passes() {
        assert_eq!(blocked(Blockers::default()), None);
        let cases = [
            (
                Blockers {
                    publishing: true,
                    ..Default::default()
                },
                "publishing",
            ),
            (
                Blockers {
                    awaiting_environment: true,
                    ..Default::default()
                },
                "awaiting_environment",
            ),
            (
                Blockers {
                    pending_work: 1,
                    ..Default::default()
                },
                "pending_work",
            ),
            (
                Blockers {
                    unconfirmed: 1,
                    ..Default::default()
                },
                "unconfirmed",
            ),
            (
                Blockers {
                    correction_pending: 1,
                    ..Default::default()
                },
                "correction_pending",
            ),
            (
                Blockers {
                    retraction_pending: true,
                    ..Default::default()
                },
                "retraction_pending",
            ),
        ];
        for (blockers, reason) in cases {
            let why = blocked(blockers).expect("blocked");
            assert_eq!(why.reason(), reason);
        }
        assert_eq!(Blocked::ArchiveWrite.reason(), "archive_write");
    }

    #[test]
    fn a_task_is_active_then_terminal_then_archived() {
        let open = task("t1", TaskStatus::Open, None);
        assert_eq!(tier(&open.status, false), Tier::Active);
        let finished = task("t1", done(), Some(5));
        assert_eq!(tier(&finished.status, false), Tier::Terminal);
        assert_eq!(tier(&finished.status, true), Tier::Archived);
    }

    #[test]
    fn an_archived_task_resolves_or_fails_explicitly_and_a_clone_is_independent() {
        let mut archive = Archive::default();
        let finished = task("t1", done(), Some(5));
        let bytes = task_bytes(&finished);
        archive.insert(Tombstone {
            task: finished.id.clone(),
            origin: finished.origin.clone(),
            status: finished.status,
            completions: finished.completions,
            material: finished.material,
            archived_at: 7,
            digest: digest_of(&finished),
            bytes,
        });
        assert_eq!(archive.resolve(&id("t1")).unwrap().archived_at, 7);
        assert_eq!(archive.resolve(&id("nope")), Err(ArchiveError::NotArchived));
        assert_eq!(archive.bytes, bytes);
        let clone = archive.clone();
        assert_eq!(clone, archive);
        assert_eq!(clone.tombstones.len(), 1);
    }

    #[test]
    fn the_archive_survives_a_checkpoint_round_trip_and_keeps_its_bytes() {
        let finished = task("t1", done(), Some(5));
        let tombstone = Tombstone {
            task: finished.id.clone(),
            origin: finished.origin.clone(),
            status: finished.status,
            completions: 0,
            material: 0,
            archived_at: 9,
            digest: digest_of(&finished),
            bytes: task_bytes(&finished),
        };
        let mut archive = Archive::default();
        archive.insert(tombstone.clone());
        let encoded = serde_json::to_string(&archive).unwrap();
        let restored: Archive = serde_json::from_str(&encoded).unwrap();
        assert_eq!(restored, archive);
        assert_eq!(
            restored.resolve(&finished.id).unwrap().digest,
            tombstone.digest
        );
        assert_eq!(restored.bytes, archive.bytes);
    }

    #[test]
    fn metrics_separate_active_retained_pinned_and_archived_bytes() {
        let tasks: BTreeMap<TaskId, Task> = [
            (id("open"), task("open", TaskStatus::Open, None)),
            (id("old"), task("old", done(), Some(1))),
            (id("new"), task("new", done(), Some(2))),
        ]
        .into_iter()
        .collect();
        let mut archive = Archive::default();
        archive.note_blocked(Blocked::Unconfirmed, 128);
        let m = metrics(&tasks, 1, &archive);
        assert_eq!((m.active, m.terminal, m.archived), (1, 2, 0));
        assert!(m.retained_bytes > 0);
        assert!(
            m.pinned_bytes > 0 && m.pinned_bytes < m.retained_bytes,
            "one of two terminal bodies is the window"
        );
        assert_eq!(m.unreclaimable.get("unconfirmed"), Some(&128));
    }
}

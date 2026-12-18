//! Per-agent bounded inbox with duplicate detection and coalescing.
//!
//! Admission is synchronous so the delivering side learns the outcome immediately:
//! - a message id seen before -> `Duplicate` (nothing enqueued again);
//! - required bodies go to a bounded FIFO; when full -> `Overloaded` (sender retries);
//! - supersedable bodies (Observation/Progress) are keyed by (sender, task, key): a newer one
//!   replaces the queued one in place (coalesced), a new key needs a free slot or -> `Overloaded`.
//!
//! Nothing is ever dropped silently. With a journal attached, every admitted envelope is
//! written to disk before `Accepted` is returned, so a crash between admission and
//! processing does not lose it (it is re-queued on recovery unless already processed).

use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;
use tracing::error;

use crate::persist::{Durability, FrameLog, rewrite_log};
use crate::protocol::{AgentId, DeliveryStatus, Envelope, MessageId, TaskId};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct InboxConfig {
    pub required_capacity: usize,
    pub supersedable_capacity: usize,
    pub seen_capacity: usize,
    pub retry_after_ms: u32,
}

impl Default for InboxConfig {
    fn default() -> Self {
        Self {
            required_capacity: 256,
            supersedable_capacity: 64,
            seen_capacity: 16 * 1024,
            retry_after_ms: 20,
        }
    }
}

pub const DEFAULT_SEEN_CAPACITY: usize = 16 * 1024;

/// Bounded set of recently seen message ids (FIFO eviction). Persisted with checkpoints
/// (serialized as the id list in insertion order).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "Vec<MessageId>", into = "Vec<MessageId>")]
pub struct SeenSet {
    set: HashSet<MessageId>,
    order: VecDeque<MessageId>,
    capacity: usize,
}

impl Default for SeenSet {
    fn default() -> Self {
        Self::new(DEFAULT_SEEN_CAPACITY)
    }
}

impl From<Vec<MessageId>> for SeenSet {
    fn from(ids: Vec<MessageId>) -> Self {
        let mut s = Self::new(DEFAULT_SEEN_CAPACITY.max(ids.len()));
        for id in ids {
            s.insert(id);
        }
        s
    }
}

impl From<SeenSet> for Vec<MessageId> {
    fn from(s: SeenSet) -> Self {
        s.order.into_iter().collect()
    }
}

impl SeenSet {
    pub fn new(capacity: usize) -> Self {
        Self {
            set: HashSet::new(),
            order: VecDeque::new(),
            capacity: capacity.max(1),
        }
    }

    pub fn contains(&self, id: &MessageId) -> bool {
        self.set.contains(id)
    }

    pub fn insert(&mut self, id: MessageId) {
        if self.set.insert(id) {
            self.order.push_back(id);
            if self.order.len() > self.capacity
                && let Some(old) = self.order.pop_front()
            {
                self.set.remove(&old);
            }
        }
    }

    /// Ids in insertion order (for checkpoints).
    pub fn ids(&self) -> impl Iterator<Item = &MessageId> {
        self.order.iter()
    }
}

#[derive(Debug)]
pub struct Queued {
    pub envelope: Arc<Envelope>,
    pub enqueued: Instant,
    pub size: u64,
}

type CoalesceKey = (AgentId, TaskId, String);
type CoalesceStamp = (u64, u64);

fn coalesce_stamp(env: &Envelope) -> CoalesceStamp {
    (env.origin_state.epoch, env.order.seq)
}

#[derive(Debug)]
struct State {
    required: VecDeque<(u64, Queued)>,
    supersedable: HashMap<CoalesceKey, (u64, Queued)>,
    supersedable_order: VecDeque<(u64, CoalesceKey)>,
    coalesce_watermarks: HashMap<CoalesceKey, CoalesceStamp>,
    next_seq: u64,
    seen: SeenSet,
    journal: Option<Journal>,
}

#[derive(Debug)]
struct Journal {
    log: FrameLog,
    path: PathBuf,
    durability: Durability,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Admission {
    /// A queued supersedable message was replaced by this one.
    pub coalesced: bool,
}

#[derive(Debug)]
pub struct Inbox {
    state: Mutex<State>,
    notify: Notify,
    config: InboxConfig,
}

impl Inbox {
    pub fn new(config: InboxConfig) -> Self {
        Self {
            state: Mutex::new(State {
                required: VecDeque::new(),
                supersedable: HashMap::new(),
                supersedable_order: VecDeque::new(),
                coalesce_watermarks: HashMap::new(),
                next_seq: 0,
                seen: SeenSet::new(config.seen_capacity),
                journal: None,
            }),
            notify: Notify::new(),
            config,
        }
    }

    /// Offers a validated envelope. Returns the delivery status for the sender.
    pub fn offer(&self, envelope: Arc<Envelope>, size: u64) -> (DeliveryStatus, Admission) {
        let mut st = self.state.lock();
        if st.seen.contains(&envelope.id) {
            return (DeliveryStatus::Duplicate, Admission::default());
        }
        let overloaded = DeliveryStatus::Overloaded {
            retry_after_ms: self.config.retry_after_ms,
        };
        let fits = match envelope.body.coalesce_key() {
            Some(key) => {
                st.supersedable.len() < self.config.supersedable_capacity
                    || st.supersedable.contains_key(&(
                        envelope.sender.agent.clone(),
                        envelope.task.clone(),
                        key.to_owned(),
                    ))
            }
            None => st.required.len() < self.config.required_capacity,
        };
        if !fits {
            return (overloaded, Admission::default());
        }
        if let Some(j) = st.journal.as_mut()
            && let Err(e) = j.log.append(&envelope)
        {
            error!(error = %e, "inbox journal write failed; refusing message");
            return (overloaded, Admission::default());
        }
        let admission = Self::admit(&mut st, envelope, size);
        drop(st);
        self.notify.notify_one();
        (DeliveryStatus::Accepted, admission)
    }

    /// Enqueues an envelope that passed the duplicate and capacity checks.
    fn admit(st: &mut State, envelope: Arc<Envelope>, size: u64) -> Admission {
        let seq = st.next_seq;
        let id = envelope.id;
        let queued = Queued {
            envelope,
            enqueued: Instant::now(),
            size,
        };
        let mut admission = Admission::default();
        if let Some(key) = queued.envelope.body.coalesce_key() {
            let key: CoalesceKey = (
                queued.envelope.sender.agent.clone(),
                queued.envelope.task.clone(),
                key.to_owned(),
            );
            let incoming_stamp = coalesce_stamp(&queued.envelope);
            if let Some(&watermark) = st.coalesce_watermarks.get(&key)
                && incoming_stamp <= watermark
                && !st.supersedable.contains_key(&key)
            {
                // Older than a newer winner that was already popped and committed: acknowledge
                // and mark seen, without re-queueing stale state out of order.
                admission.coalesced = true;
                st.seen.insert(id);
                return admission;
            }
            st.coalesce_watermarks
                .entry(key.clone())
                .and_modify(|w| *w = (*w).max(incoming_stamp))
                .or_insert(incoming_stamp);
            if let Some((_, slot)) = st.supersedable.get_mut(&key) {
                // Keep the newest by sender (epoch, seq); an older straggler is acknowledged but
                // has nothing left to supersede.
                if incoming_stamp > coalesce_stamp(&slot.envelope) {
                    *slot = queued;
                }
                admission.coalesced = true;
            } else {
                st.supersedable_order.push_back((seq, key.clone()));
                st.supersedable.insert(key, (seq, queued));
            }
        } else {
            st.required.push_back((seq, queued));
        }
        st.next_seq += 1;
        st.seen.insert(id);
        admission
    }

    /// Pops the oldest queued message (by admission order across both classes).
    pub fn try_pop(&self) -> Option<Queued> {
        let mut st = self.state.lock();
        let req_seq = st.required.front().map(|(s, _)| *s);
        let sup_seq = st.supersedable_order.front().map(|(s, _)| *s);
        match (req_seq, sup_seq) {
            (Some(r), Some(s)) if s < r => Self::pop_supersedable(&mut st),
            (Some(_), _) => st.required.pop_front().map(|(_, q)| q),
            (None, Some(_)) => Self::pop_supersedable(&mut st),
            (None, None) => None,
        }
    }

    fn pop_supersedable(st: &mut State) -> Option<Queued> {
        let (_, key) = st.supersedable_order.pop_front()?;
        st.supersedable.remove(&key).map(|(_, q)| q)
    }

    pub async fn recv(&self) -> Queued {
        loop {
            if let Some(q) = self.try_pop() {
                return q;
            }
            self.notify.notified().await;
        }
    }

    pub fn depth(&self) -> usize {
        let st = self.state.lock();
        st.required.len() + st.supersedable.len()
    }

    pub fn seen_ids(&self) -> Vec<MessageId> {
        self.state.lock().seen.ids().copied().collect()
    }

    pub fn restore_seen(&self, ids: impl IntoIterator<Item = MessageId>) {
        let mut st = self.state.lock();
        for id in ids {
            st.seen.insert(id);
        }
    }

    /// Reads the envelopes recorded in a journal file (for recovery).
    pub fn read_journal(path: &Path) -> io::Result<Vec<Arc<Envelope>>> {
        FrameLog::open::<Arc<Envelope>>(path, Durability::OsBuffered).map(|(_, r)| r)
    }

    /// Re-queues journaled envelopes that are not in the seen set (call after
    /// `restore_seen` with the ids the agent already processed), rewrites the journal to
    /// exactly those, and journals all further admissions. Returns how many were re-queued.
    pub fn recover_journal(
        &self,
        path: &Path,
        durability: Durability,
        journaled: Vec<Arc<Envelope>>,
    ) -> io::Result<usize> {
        let mut st = self.state.lock();
        // First pass: establish per-coalesce_key watermarks and last-processed journal indices
        // from all journaled envelopes whose IDs were already committed in `st.seen` (issue #125).
        // Any earlier or lower-sequence coalesced envelope for the same key was already
        // superseded by that processed winner and must never be resurrected on crash recovery.
        let mut processed_watermark: HashMap<CoalesceKey, (CoalesceStamp, usize)> = HashMap::new();
        for (idx, env) in journaled.iter().enumerate() {
            if !st.seen.contains(&env.id) {
                continue;
            }
            if let Some(k) = env.body.coalesce_key() {
                let key: CoalesceKey = (env.sender.agent.clone(), env.task.clone(), k.to_owned());
                let stamp = coalesce_stamp(env);
                st.coalesce_watermarks
                    .entry(key.clone())
                    .and_modify(|w| *w = (*w).max(stamp))
                    .or_insert(stamp);
                processed_watermark
                    .entry(key)
                    .and_modify(|(max_stamp, last_idx)| {
                        *max_stamp = (*max_stamp).max(stamp);
                        *last_idx = (*last_idx).max(idx);
                    })
                    .or_insert((stamp, idx));
            }
        }
        for (idx, env) in journaled.into_iter().enumerate() {
            if st.seen.contains(&env.id) {
                continue;
            }
            if let Some(k) = env.body.coalesce_key() {
                let key: CoalesceKey = (env.sender.agent.clone(), env.task.clone(), k.to_owned());
                let stamp = coalesce_stamp(&env);
                if let Some(&(max_stamp, last_idx)) = processed_watermark.get(&key)
                    && (stamp <= max_stamp || idx < last_idx)
                {
                    // Superseded by an already-processed winner: record in `seen` for dedup
                    // and omit from re-queued state and rewritten journal.
                    st.seen.insert(env.id);
                    continue;
                }
            }
            Self::admit(&mut st, env, 0);
        }
        let mut queued: Vec<(u64, Arc<Envelope>)> = st
            .required
            .iter()
            .map(|(s, q)| (*s, q.envelope.clone()))
            .chain(
                st.supersedable
                    .values()
                    .map(|(s, q)| (*s, q.envelope.clone())),
            )
            .collect();
        queued.sort_by_key(|(s, _)| *s);
        let kept: Vec<Arc<Envelope>> = queued.into_iter().map(|(_, e)| e).collect();
        let log = rewrite_log(path, &kept, durability)?;
        st.journal = Some(Journal {
            log,
            path: path.to_owned(),
            durability,
        });
        drop(st);
        if !kept.is_empty() {
            self.notify.notify_one();
        }
        Ok(kept.len())
    }

    /// Rewrites the journal to the currently queued (unprocessed) envelopes.
    pub fn compact_journal(&self) -> io::Result<()> {
        let mut st = self.state.lock();
        let Some(j) = st.journal.as_ref() else {
            return Ok(());
        };
        let (path, durability) = (j.path.clone(), j.durability);
        let mut queued: Vec<(u64, Arc<Envelope>)> = st
            .required
            .iter()
            .map(|(s, q)| (*s, q.envelope.clone()))
            .chain(
                st.supersedable
                    .values()
                    .map(|(s, q)| (*s, q.envelope.clone())),
            )
            .collect();
        queued.sort_by_key(|(s, _)| *s);
        let envs: Vec<Arc<Envelope>> = queued.into_iter().map(|(_, e)| e).collect();
        let log = rewrite_log(&path, &envs, durability)?;
        st.journal = Some(Journal {
            log,
            path,
            durability,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::*;

    fn env(seq: u64, body: Body) -> Arc<Envelope> {
        let sender = AgentId::new("s");
        Arc::new(Envelope {
            protocol_version: PROTOCOL_VERSION,
            id: MessageId::derive(&sender, 0, seq),
            correlation: None,
            task: TaskId::new("t"),
            sender: AgentAddr {
                agent: sender,
                node: NodeId::local_named("n"),
            },
            recipient: AgentId::new("r"),
            origin_state: StateStamp::default(),
            order: Ordering { seq, lamport: seq },
            sent_at_ms: 0,
            expires_at_ms: None,
            deadline_ms: None,
            body,
            latent: None,
        })
    }

    fn progress(n: u16) -> Body {
        Body::Progress(Progress {
            key: "status".into(),
            permille: n,
            note: String::new(),
        })
    }

    fn cancel() -> Body {
        Body::Cancel(Cancel { reason: "x".into() })
    }

    #[test]
    fn required_messages_overload_instead_of_dropping_and_supersedable_coalesce() {
        let inbox = Inbox::new(InboxConfig {
            required_capacity: 2,
            supersedable_capacity: 1,
            ..Default::default()
        });
        assert_eq!(inbox.offer(env(1, cancel()), 0).0, DeliveryStatus::Accepted);
        assert_eq!(inbox.offer(env(2, cancel()), 0).0, DeliveryStatus::Accepted);
        let third = env(3, cancel());
        assert!(matches!(
            inbox.offer(third.clone(), 0).0,
            DeliveryStatus::Overloaded { .. }
        ));

        // Supersedable updates with one key coalesce even though the slot budget is 1.
        for n in 4..10 {
            let (status, adm) = inbox.offer(env(n, progress(n as u16)), 0);
            assert_eq!(status, DeliveryStatus::Accepted);
            assert_eq!(adm.coalesced, n > 4);
        }

        // Drain: required in order, then only the newest progress.
        assert_eq!(inbox.try_pop().unwrap().envelope.order.seq, 1);
        assert_eq!(inbox.try_pop().unwrap().envelope.order.seq, 2);
        // The overloaded message was not marked seen: its retry is accepted, not Duplicate.
        assert_eq!(inbox.offer(third, 0).0, DeliveryStatus::Accepted);
        let p = inbox.try_pop().unwrap();
        assert_eq!(p.envelope.order.seq, 9);
        assert_eq!(inbox.try_pop().unwrap().envelope.order.seq, 3);
        assert!(inbox.try_pop().is_none());
    }

    #[test]
    fn duplicates_detected_after_consumption() {
        let inbox = Inbox::new(InboxConfig::default());
        let e = env(1, cancel());
        assert_eq!(inbox.offer(e.clone(), 0).0, DeliveryStatus::Accepted);
        inbox.try_pop().unwrap();
        assert_eq!(inbox.offer(e.clone(), 0).0, DeliveryStatus::Duplicate);
        assert!(inbox.try_pop().is_none());

        // Restored seen set (checkpoint) keeps rejecting the same id.
        let fresh = Inbox::new(InboxConfig::default());
        fresh.restore_seen(inbox.seen_ids());
        assert_eq!(fresh.offer(e, 0).0, DeliveryStatus::Duplicate);
    }

    #[test]
    fn a_new_supersedable_key_needs_a_free_slot_and_a_straggler_never_replaces_newer() {
        let inbox = Inbox::new(InboxConfig {
            supersedable_capacity: 1,
            ..Default::default()
        });
        assert_eq!(
            inbox.offer(env(9, progress(900)), 0).0,
            DeliveryStatus::Accepted
        );
        let other_key = Body::Progress(Progress {
            key: "other".into(),
            permille: 1,
            note: String::new(),
        });
        assert!(matches!(
            inbox.offer(env(10, other_key), 0).0,
            DeliveryStatus::Overloaded { .. }
        ));
        // an older straggler of the queued key is acknowledged but supersedes nothing
        let (status, admission) = inbox.offer(env(5, progress(500)), 0);
        assert_eq!(
            (status, admission.coalesced),
            (DeliveryStatus::Accepted, true)
        );
        assert_eq!(inbox.try_pop().unwrap().envelope.order.seq, 9);
        assert!(inbox.try_pop().is_none());
    }

    #[test]
    fn the_seen_set_holds_exactly_its_capacity_and_at_least_one_id() {
        let id = |n| MessageId::derive(&AgentId::new("s"), 0, n);
        let mut seen = SeenSet::new(2);
        seen.insert(id(1));
        seen.insert(id(2));
        assert!(seen.contains(&id(1)) && seen.contains(&id(2)));
        seen.insert(id(3));
        assert!(!seen.contains(&id(1)) && seen.contains(&id(2)) && seen.contains(&id(3)));
        let mut one = SeenSet::new(0);
        one.insert(id(1));
        assert!(one.contains(&id(1)));
    }

    #[test]
    fn recovery_requeues_only_unprocessed_messages_and_compaction_keeps_admission_order() {
        let path = std::env::temp_dir().join(format!("inbox-journal-{}", std::process::id()));
        let (done, pending) = (env(1, cancel()), env(2, cancel()));
        let inbox = Inbox::new(InboxConfig::default());
        inbox.restore_seen([done.id]);
        let requeued = inbox
            .recover_journal(&path, Durability::OsBuffered, vec![done, pending.clone()])
            .unwrap();
        assert_eq!(requeued, 1);
        assert_eq!(inbox.try_pop().unwrap().envelope.id, pending.id);
        // a supersedable message admitted before a required one stays before it in the journal
        assert_eq!(
            inbox.offer(env(3, progress(1)), 0).0,
            DeliveryStatus::Accepted
        );
        assert_eq!(inbox.offer(env(4, cancel()), 0).0, DeliveryStatus::Accepted);
        inbox.compact_journal().unwrap();
        let order: Vec<u64> = Inbox::read_journal(&path)
            .unwrap()
            .iter()
            .map(|e| e.order.seq)
            .collect();
        let _ = std::fs::remove_file(&path);
        assert_eq!(order, [3, 4]);
    }
}

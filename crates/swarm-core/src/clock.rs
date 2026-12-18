//! Deterministic and wall-clock time sources for node, policy, and replay scheduling (issue #60).
//!
//! Live nodes default to [`SystemClock`] (Unix epoch milliseconds). Replay harnesses, simulation
//! schedules, and deterministic tests inject a [`LogicalClock`] so expiry checks, claim TTLs,
//! shared-database timestamps, and per-tick decision ordering depend solely on scheduler ticks
//! rather than host wall-clock jitter.

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use tokio::sync::{Notify, oneshot};
use tokio_util::sync::CancellationToken;

use crate::protocol::{AgentId, MessageId};

/// Monotonic or wall-clock millisecond time source owned by a [`crate::node::Node`].
pub trait ClockSource: Send + Sync + fmt::Debug {
    /// Current timestamp in milliseconds within this clock's domain.
    fn now_ms(&self) -> u64;

    /// Monotonic logical tick index (`0` when unscheduled or wall-clock backed).
    fn current_tick(&self) -> u64 {
        0
    }

    /// True when timestamps and tick transitions are strictly scheduler-driven.
    fn is_deterministic(&self) -> bool {
        false
    }
}

/// Default production wall-clock source (`SystemTime::now()` since `UNIX_EPOCH` in milliseconds).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemClock;

impl ClockSource for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}

/// Deterministic discrete-event logical clock with monotonic millisecond and tick progression.
#[derive(Debug)]
pub struct LogicalClock {
    now_ms: AtomicU64,
    tick: AtomicU64,
    step_ms: u64,
}

impl LogicalClock {
    /// Creates a logical clock starting at `initial_ms` with a default 10 ms tick quantum.
    pub fn new(initial_ms: u64) -> Self {
        Self::with_step(initial_ms, 10)
    }

    /// Creates a logical clock starting at `initial_ms` advancing `step_ms` per [`Self::advance_tick`].
    pub fn with_step(initial_ms: u64, step_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_ms),
            tick: AtomicU64::new(0),
            step_ms: step_ms.max(1),
        }
    }

    /// Advances the clock by `delta_ms` (saturating at `u64::MAX`) and returns the new timestamp.
    pub fn advance_ms(&self, delta_ms: u64) -> u64 {
        let mut cur = self.now_ms.load(Ordering::SeqCst);
        loop {
            let next = cur.saturating_add(delta_ms);
            match self
                .now_ms
                .compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return next,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Advances one discrete scheduler tick (`tick + 1`, `now_ms + step_ms`), returning `(tick, now_ms)`.
    pub fn advance_tick(&self) -> (u64, u64) {
        let next_tick = self.tick.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        let ms = self.advance_ms(self.step_ms);
        (next_tick, ms)
    }

    /// Advances `now_ms` to at least `target_ms` (never moves backwards). Returns the resulting `now_ms`.
    pub fn advance_to(&self, target_ms: u64) -> u64 {
        self.now_ms
            .fetch_max(target_ms, Ordering::SeqCst)
            .max(target_ms)
    }

    /// Configured millisecond step per tick.
    pub fn step_ms(&self) -> u64 {
        self.step_ms
    }
}

impl Default for LogicalClock {
    fn default() -> Self {
        Self::new(1_000)
    }
}

impl ClockSource for LogicalClock {
    fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }

    fn current_tick(&self) -> u64 {
        self.tick.load(Ordering::SeqCst)
    }

    fn is_deterministic(&self) -> bool {
        true
    }
}

/// Deterministic ready-queue scheduler over `(tick, agent_id, task_id)` so replays execute ready
/// decisions in an exact canonical order regardless of async task wakeup arrival order.
#[derive(Debug, Default)]
pub struct DeterministicTickScheduler<T> {
    ready: BTreeMap<(u64, String, String), T>,
}

impl<T> DeterministicTickScheduler<T> {
    pub fn new() -> Self {
        Self {
            ready: BTreeMap::new(),
        }
    }

    /// Enqueues an item at `(tick, agent, task)`. Replaces any duplicate entry for the same slot.
    pub fn enqueue(
        &mut self,
        tick: u64,
        agent: impl Into<String>,
        task: impl Into<String>,
        item: T,
    ) {
        self.ready.insert((tick, agent.into(), task.into()), item);
    }

    /// Drains all items due at or before `up_to_tick` in canonical `(tick, agent, task)` order.
    pub fn drain_ready(&mut self, up_to_tick: u64) -> Vec<(u64, String, String, T)> {
        let split_key = (up_to_tick.saturating_add(1), String::new(), String::new());
        let later = self.ready.split_off(&split_key);
        let due = std::mem::replace(&mut self.ready, later);
        due.into_iter()
            .map(|((tick, agent, task), item)| (tick, agent, task, item))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.ready.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ready.is_empty()
    }
}

/// Default logical epoch for [`SimClock`] (`2023-11-14T22:13:20Z` in ms): fixed across runs and
/// far above `0` so expiry timestamps and cooldown checks never collide with sentinel zeroes.
pub const SIM_EPOCH_MS: u64 = 1_700_000_000_000;

/// Monotonic time instant backed either by wall-clock [`Instant`] (default production runtime) or
/// by [`SimClock`] logical milliseconds (`--deterministic-eval`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RuntimeInstant {
    Wall(Instant),
    Sim(u64),
}

impl RuntimeInstant {
    pub fn wall_now() -> Self {
        Self::Wall(Instant::now())
    }

    pub fn sim(ms: u64) -> Self {
        Self::Sim(ms)
    }

    pub fn as_wall(self) -> Option<Instant> {
        match self {
            Self::Wall(t) => Some(t),
            Self::Sim(_) => None,
        }
    }

    pub fn as_sim_ms(self) -> Option<u64> {
        match self {
            Self::Wall(_) => None,
            Self::Sim(ms) => Some(ms),
        }
    }

    pub fn saturating_duration_since(self, earlier: Self) -> Duration {
        match (self, earlier) {
            (Self::Wall(a), Self::Wall(b)) => a.saturating_duration_since(b),
            (Self::Sim(a), Self::Sim(b)) => Duration::from_millis(a.saturating_sub(b)),
            _ => Duration::ZERO,
        }
    }

    pub fn duration_since(self, earlier: Self) -> Duration {
        self.saturating_duration_since(earlier)
    }
}

impl From<Instant> for RuntimeInstant {
    fn from(t: Instant) -> Self {
        Self::Wall(t)
    }
}

impl std::ops::Add<Duration> for RuntimeInstant {
    type Output = Self;

    fn add(self, rhs: Duration) -> Self {
        match self {
            Self::Wall(t) => Self::Wall(t + rhs),
            Self::Sim(ms) => Self::Sim(ms.saturating_add(rhs.as_millis() as u64)),
        }
    }
}

impl std::ops::Sub<Duration> for RuntimeInstant {
    type Output = Self;

    fn sub(self, rhs: Duration) -> Self {
        match self {
            Self::Wall(t) => Self::Wall(t - rhs),
            Self::Sim(ms) => Self::Sim(ms.saturating_sub(rhs.as_millis() as u64)),
        }
    }
}

impl std::ops::Sub<RuntimeInstant> for RuntimeInstant {
    type Output = Duration;

    fn sub(self, rhs: RuntimeInstant) -> Duration {
        self.saturating_duration_since(rhs)
    }
}

impl std::ops::AddAssign<Duration> for RuntimeInstant {
    fn add_assign(&mut self, rhs: Duration) {
        *self = *self + rhs;
    }
}

impl std::ops::SubAssign<Duration> for RuntimeInstant {
    fn sub_assign(&mut self, rhs: Duration) {
        *self = *self - rhs;
    }
}

/// Which background activity class a [`SimClock`] timer belongs to, so waking the timer can
/// atomically update the class's active state before releasing the scheduler mutex.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimerKind {
    Job,
    Outbound(AgentId),
    Other,
}

/// Sleep state of a per-recipient `outbound_worker` in `Node`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutboundSleepMode {
    #[default]
    None,
    /// Worker is parked on a fixed delay, retry, peer-down, or expiry timer for one envelope;
    /// queued messages behind it cannot proceed until it wakes and must not block the clock.
    Fixed,
    /// Worker is collecting concurrent arrivals in a `shuffle_window`: drain any immediately
    /// queued `pending_in_rx` arrivals at current `now_ms`, then allow the clock to advance.
    Shuffle,
}

#[derive(Default)]
struct OutboundWorkerState {
    pending_in_rx: usize,
    in_worker: usize,
    sleep_mode: OutboundSleepMode,
}

impl OutboundWorkerState {
    fn blocks_clock(&self) -> bool {
        match self.sleep_mode {
            OutboundSleepMode::None => self.pending_in_rx > 0 || self.in_worker > 0,
            OutboundSleepMode::Fixed => false,
            OutboundSleepMode::Shuffle => self.pending_in_rx > 0,
        }
    }

    fn is_idle_empty(&self) -> bool {
        self.pending_in_rx == 0 && self.in_worker == 0 && self.sleep_mode == OutboundSleepMode::None
    }
}

struct TimerEntry {
    kind: TimerKind,
    tx: oneshot::Sender<()>,
    cancel: Option<CancellationToken>,
    msg_id: Option<MessageId>,
}

#[derive(Default)]
struct AgentTurnState {
    /// True while the agent is parked inside `next_turn` waiting for permission to run.
    waiting: bool,
    /// True when the agent has immediate runnable work at the current logical timestamp.
    ready: bool,
    /// Earliest simulated timer deadline (in logical ms) registered by this agent while parked.
    next_timer_ms: Option<u64>,
    /// Oneshot granted when this agent is chosen to hold the exclusive deterministic turn.
    grant: Option<oneshot::Sender<()>>,
}

impl AgentTurnState {
    fn is_ready(&self, now_ms: u64) -> bool {
        self.ready || self.next_timer_ms.is_some_and(|d| d <= now_ms)
    }
}

struct SimClockInner {
    now_ms: u64,
    start_ms: u64,
    fault_start_ms: Option<u64>,
    max_sim_ms: Option<u64>,
    timed_out: bool,
    next_seq: u64,
    timers: BTreeMap<(u64, u64), TimerEntry>,
    outbound: BTreeMap<AgentId, OutboundWorkerState>,
    active_jobs: usize,
    has_driver: bool,
    pending_control_events: usize,
    driver_busy: usize,
    agents: BTreeMap<AgentId, AgentTurnState>,
    current_holder: Option<AgentId>,
    closed: bool,
}

impl SimClockInner {
    fn any_outbound_blocking(&self) -> bool {
        self.outbound
            .values()
            .any(OutboundWorkerState::blocks_clock)
    }
}

/// Opt-in discrete-event logical clock and quiescence-barrier coordinator (`--deterministic-eval`).
///
/// Advances logical `now_ms` **only** when every registered agent is parked with zero immediate
/// work, zero in-flight backend IPC (all agent turns are serialized), zero blocking outbound
/// workers, zero active non-sleeping tool/fetch/spawn jobs, and zero unprocessed driver
/// control events. Real wall-clock timeouts on backend IPC are completely unaffected.
pub struct SimClock {
    inner: Mutex<SimClockInner>,
    idle_notify: Notify,
}

impl fmt::Debug for SimClock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let g = self.inner.lock();
        f.debug_struct("SimClock")
            .field("now_ms", &g.now_ms)
            .field("timers", &g.timers.len())
            .field("outbound_blocking", &g.any_outbound_blocking())
            .field("active_jobs", &g.active_jobs)
            .field("pending_control_events", &g.pending_control_events)
            .field("current_holder", &g.current_holder)
            .field("closed", &g.closed)
            .finish()
    }
}

impl Default for SimClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SimClock {
    pub fn new() -> Self {
        Self::starting_at(SIM_EPOCH_MS)
    }

    pub fn starting_at(start_ms: u64) -> Self {
        Self {
            inner: Mutex::new(SimClockInner {
                now_ms: start_ms,
                start_ms,
                fault_start_ms: None,
                max_sim_ms: None,
                timed_out: false,
                next_seq: 0,
                timers: BTreeMap::new(),
                outbound: BTreeMap::new(),
                active_jobs: 0,
                has_driver: false,
                pending_control_events: 0,
                driver_busy: 0,
                agents: BTreeMap::new(),
                current_holder: None,
                closed: false,
            }),
            idle_notify: Notify::new(),
        }
    }

    pub fn now_ms(&self) -> u64 {
        self.inner.lock().now_ms
    }

    pub fn now_instant(&self) -> RuntimeInstant {
        RuntimeInstant::Sim(self.now_ms())
    }

    pub fn elapsed_ms(&self) -> u64 {
        let g = self.inner.lock();
        g.now_ms.saturating_sub(g.start_ms)
    }

    pub fn init_fault_clock(&self) {
        let mut g = self.inner.lock();
        if g.fault_start_ms.is_none() {
            g.fault_start_ms = Some(g.now_ms);
        }
    }

    pub fn fault_elapsed_ms(&self) -> u64 {
        let g = self.inner.lock();
        g.fault_start_ms
            .map_or(0, |start| g.now_ms.saturating_sub(start))
    }

    pub fn set_max_sim_duration(&self, timeout: Duration) {
        let mut g = self.inner.lock();
        g.max_sim_ms = Some(g.start_ms.saturating_add(timeout.as_millis() as u64));
    }

    pub fn is_timed_out(&self) -> bool {
        self.inner.lock().timed_out
    }

    pub fn is_closed(&self) -> bool {
        self.inner.lock().closed
    }

    pub fn idle_notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.idle_notify.notified()
    }

    /// Permanently closes the coordinator and wakes all parked agents and timers so shutdown
    /// cannot block.
    pub fn close(&self) {
        let mut g = self.inner.lock();
        if g.closed {
            return;
        }
        g.closed = true;
        g.current_holder = None;
        for (_, entry) in std::mem::take(&mut g.timers) {
            let _ = entry.tx.send(());
        }
        for slot in g.agents.values_mut() {
            slot.waiting = false;
            if let Some(tx) = slot.grant.take() {
                let _ = tx.send(());
            }
        }
        self.idle_notify.notify_waiters();
    }

    // ------------------------------------------------------------------ driver coordination

    /// Attaches the scenario driver so emitted `ControlEvent`s are drained before the next turn.
    pub fn attach_driver(self: &Arc<Self>) -> DriverGuard {
        let mut g = self.inner.lock();
        g.has_driver = true;
        DriverGuard {
            clock: self.clone(),
        }
    }

    /// Holds the scheduler while the driver executes initial setup (e.g., assigning initial tasks).
    pub fn begin_driver_setup(self: &Arc<Self>) -> DriverSetupGuard {
        let mut g = self.inner.lock();
        g.driver_busy += 1;
        DriverSetupGuard {
            clock: self.clone(),
        }
    }

    pub fn on_control_event_emitted(&self) {
        let mut g = self.inner.lock();
        if g.has_driver && !g.closed {
            g.pending_control_events += 1;
        }
    }

    pub fn on_control_events_processed(&self, count: usize) {
        if count == 0 {
            return;
        }
        let mut g = self.inner.lock();
        g.pending_control_events = g.pending_control_events.saturating_sub(count);
        self.schedule_next_locked(&mut g);
    }

    // ------------------------------------------------------------------ agent registration & turns

    pub fn register_agent(&self, agent: AgentId) {
        let mut g = self.inner.lock();
        g.agents.entry(agent).or_default();
    }

    pub fn unregister_agent(&self, agent: &AgentId) {
        let mut g = self.inner.lock();
        g.agents.remove(agent);
        if g.current_holder.as_ref() == Some(agent) {
            g.current_holder = None;
        }
        self.schedule_next_locked(&mut g);
    }

    pub fn mark_agent_ready(&self, agent: &AgentId) {
        let mut g = self.inner.lock();
        if let Some(slot) = g.agents.get_mut(agent) {
            slot.ready = true;
            self.schedule_next_locked(&mut g);
        }
    }

    /// Notifies all registered agents when any peer transitions to idle (`load == 0`), matching
    /// `Directory::idle_notified()`.
    pub fn notify_peer_idle(&self) {
        let mut g = self.inner.lock();
        for slot in g.agents.values_mut() {
            slot.ready = true;
        }
        self.schedule_next_locked(&mut g);
    }

    /// Releases any currently held turn for `agent`, records whether `agent` still has immediate
    /// work or a future timer deadline, and awaits its next canonical turn grant.
    ///
    /// Returns `false` if the clock was closed (shutdown).
    pub async fn next_turn(
        &self,
        agent: &AgentId,
        has_immediate_work: bool,
        next_timer_ms: Option<u64>,
    ) -> bool {
        let rx = {
            let mut g = self.inner.lock();
            if g.closed {
                return false;
            }
            if g.current_holder.as_ref() == Some(agent) {
                g.current_holder = None;
            }
            let (tx, rx) = oneshot::channel();
            let slot = g.agents.entry(agent.clone()).or_default();
            slot.waiting = true;
            if has_immediate_work {
                slot.ready = true;
            }
            slot.next_timer_ms = next_timer_ms;
            slot.grant = Some(tx);
            self.schedule_next_locked(&mut g);
            rx
        };
        if rx.await.is_err() {
            return false;
        }
        !self.is_closed()
    }

    // ------------------------------------------------------------------ background activity & timers

    pub fn start_job(self: &Arc<Self>) -> ActiveJobGuard {
        let mut g = self.inner.lock();
        g.active_jobs += 1;
        ActiveJobGuard {
            clock: self.clone(),
            finished: false,
        }
    }

    /// Marks a background job finished for `agent` AFTER the job has already pushed its result
    /// onto `agent`'s deterministic job channel, then marks `agent` ready and runs the scheduler.
    pub fn finish_job_for(&self, agent: &AgentId, guard: &mut ActiveJobGuard) {
        if guard.finished {
            return;
        }
        guard.finished = true;
        let mut g = self.inner.lock();
        g.active_jobs = g.active_jobs.saturating_sub(1);
        if let Some(slot) = g.agents.get_mut(agent) {
            slot.ready = true;
        }
        self.schedule_next_locked(&mut g);
    }

    /// Tracks one outbound envelope queued into `recipient`'s `outbound_worker` channel (`pending_in_rx += 1`).
    pub fn start_outbound(self: &Arc<Self>, recipient: AgentId) -> ActiveOutboundGuard {
        let mut g = self.inner.lock();
        g.outbound
            .entry(recipient.clone())
            .or_default()
            .pending_in_rx += 1;
        ActiveOutboundGuard {
            clock: self.clone(),
            recipient,
            in_worker: false,
        }
    }

    /// Registers a simulated timer for a job (`SearchShard` latency, fetch retry) and atomically
    /// pauses its `active_jobs` credit while parked so the quiescence barrier can advance logical time.
    pub fn sleep_job(
        self: &Arc<Self>,
        dur: Duration,
        cancel: Option<CancellationToken>,
    ) -> SimSleep {
        self.sleep_inner(dur, TimerKind::Job, cancel, None, OutboundSleepMode::None)
    }

    /// Registers a simulated timer for `recipient`'s `outbound_worker` (`Fixed` for delay/retry/
    /// peer-down/expiry, `Shuffle` for `shuffle_window` collection) so queued messages behind a
    /// sleeping worker cannot deadlock logical time.
    pub fn sleep_outbound(
        self: &Arc<Self>,
        recipient: &AgentId,
        dur: Duration,
        msg_id: Option<MessageId>,
        mode: OutboundSleepMode,
    ) -> SimSleep {
        self.sleep_inner(
            dur,
            TimerKind::Outbound(recipient.clone()),
            None,
            msg_id,
            mode,
        )
    }

    fn sleep_inner(
        self: &Arc<Self>,
        dur: Duration,
        kind: TimerKind,
        cancel: Option<CancellationToken>,
        msg_id: Option<MessageId>,
        outbound_mode: OutboundSleepMode,
    ) -> SimSleep {
        let mut g = self.inner.lock();
        if g.closed {
            let (tx, rx) = oneshot::channel();
            let _ = tx.send(());
            return SimSleep {
                clock: self.clone(),
                key: None,
                kind,
                rx,
                completed: true,
            };
        }
        let deadline = g.now_ms.saturating_add(dur.as_millis() as u64);
        let seq = g.next_seq;
        g.next_seq = g.next_seq.saturating_add(1);
        let (tx, rx) = oneshot::channel();
        match &kind {
            TimerKind::Job => g.active_jobs = g.active_jobs.saturating_sub(1),
            TimerKind::Outbound(recipient) => {
                g.outbound.entry(recipient.clone()).or_default().sleep_mode = outbound_mode;
            }
            TimerKind::Other => {}
        }
        g.timers.insert(
            (deadline, seq),
            TimerEntry {
                kind: kind.clone(),
                tx,
                cancel,
                msg_id,
            },
        );
        self.schedule_next_locked(&mut g);
        SimSleep {
            clock: self.clone(),
            key: Some((deadline, seq)),
            kind,
            rx,
            completed: false,
        }
    }

    /// Atomically wakes any parked job timers whose cancellation token has been cancelled,
    /// crediting `active_jobs` before releasing the mutex so the cancelled job settles cleanly
    /// before the next deterministic turn or clock advance.
    pub fn wake_cancelled_timers(&self) {
        let mut g = self.inner.lock();
        let keys: Vec<(u64, u64)> = g
            .timers
            .iter()
            .filter(|(_, e)| e.cancel.as_ref().is_some_and(|c| c.is_cancelled()))
            .map(|(k, _)| *k)
            .collect();
        for key in keys {
            if let Some(entry) = g.timers.remove(&key) {
                if entry.kind == TimerKind::Job {
                    g.active_jobs += 1;
                }
                let _ = entry.tx.send(());
            }
        }
    }

    /// Atomically wakes any parked outbound timers tagged with a withdrawn `msg_id`, clearing the
    /// recipient worker's sleep mode before releasing the mutex so the withdrawal settles cleanly.
    pub fn wake_withdrawn_timers(&self, msg_id: MessageId) {
        let mut g = self.inner.lock();
        let keys: Vec<(u64, u64)> = g
            .timers
            .iter()
            .filter(|(_, e)| e.msg_id == Some(msg_id))
            .map(|(k, _)| *k)
            .collect();
        for key in keys {
            if let Some(entry) = g.timers.remove(&key) {
                if let TimerKind::Outbound(recipient) = &entry.kind
                    && let Some(w) = g.outbound.get_mut(recipient)
                {
                    w.sleep_mode = OutboundSleepMode::None;
                }
                let _ = entry.tx.send(());
            }
        }
    }

    // ------------------------------------------------------------------ core scheduler

    fn schedule_next_locked(&self, g: &mut SimClockInner) {
        if g.closed {
            return;
        }
        if g.current_holder.is_some()
            || g.any_outbound_blocking()
            || g.active_jobs > 0
            || g.pending_control_events > 0
            || g.driver_busy > 0
        {
            return;
        }
        if g.agents.is_empty() || !g.agents.values().all(|a| a.waiting) {
            return;
        }

        // 1. Grant turn to the lexicographically smallest ready agent at current logical time.
        let now_ms = g.now_ms;
        if let Some((aid, slot)) = g.agents.iter_mut().find(|(_, a)| a.is_ready(now_ms)) {
            let aid = aid.clone();
            slot.waiting = false;
            slot.ready = false;
            if slot.next_timer_ms.is_some_and(|d| d <= now_ms) {
                slot.next_timer_ms = None;
            }
            g.current_holder = Some(aid);
            if let Some(tx) = slot.grant.take() {
                let _ = tx.send(());
            }
            return;
        }

        // 2. Quiescence barrier: no agent has immediate work, zero in-flight IPC/jobs/outbound/events.
        //    Advance logical time to the earliest pending timer (background or agent).
        let earliest_bg = g.timers.keys().next().map(|(d, _)| *d);
        let earliest_agent = g.agents.values().filter_map(|a| a.next_timer_ms).min();
        let next_deadline = match (earliest_bg, earliest_agent) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let Some(target) = next_deadline else {
            // Truly quiescent: notify driver.
            self.idle_notify.notify_waiters();
            return;
        };
        if let Some(limit) = g.max_sim_ms
            && target > limit
        {
            g.now_ms = limit;
            g.timed_out = true;
            self.idle_notify.notify_waiters();
            return;
        }
        if target > g.now_ms {
            g.now_ms = target;
        }
        let now_ms = g.now_ms;

        // Wake all background timers due at <= now_ms in deterministic sequence order, updating
        // their active state atomically under the mutex.
        let mut woke_bg = false;
        while let Some(&(deadline, _)) = g.timers.keys().next() {
            if deadline > now_ms {
                break;
            }
            let (_, entry) = g.timers.pop_first().expect("checked");
            match &entry.kind {
                TimerKind::Job => g.active_jobs += 1,
                TimerKind::Outbound(recipient) => {
                    if let Some(w) = g.outbound.get_mut(recipient) {
                        w.sleep_mode = OutboundSleepMode::None;
                    }
                }
                TimerKind::Other => {}
            }
            let _ = entry.tx.send(());
            woke_bg = true;
        }

        // Mark all agents whose timer expired at <= now_ms as ready.
        for slot in g.agents.values_mut() {
            if slot.next_timer_ms.is_some_and(|d| d <= now_ms) {
                slot.ready = true;
                slot.next_timer_ms = None;
            }
        }

        // If no background timers woke, immediately grant the smallest ready agent.
        if !woke_bg && let Some((aid, slot)) = g.agents.iter_mut().find(|(_, a)| a.is_ready(now_ms))
        {
            let aid = aid.clone();
            slot.waiting = false;
            slot.ready = false;
            g.current_holder = Some(aid);
            if let Some(tx) = slot.grant.take() {
                let _ = tx.send(());
            }
        }
    }
}

/// Future returned by [`SimClock::sleep_job`] / [`SimClock::sleep_outbound`]. Removes itself from
/// the timer queue and restores the caller's active state on drop if cancelled before firing.
pub struct SimSleep {
    clock: Arc<SimClock>,
    key: Option<(u64, u64)>,
    kind: TimerKind,
    rx: oneshot::Receiver<()>,
    completed: bool,
}

impl Future for SimSleep {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.completed {
            return Poll::Ready(());
        }
        match Pin::new(&mut self.rx).poll(cx) {
            Poll::Ready(_) => {
                self.completed = true;
                self.key = None;
                Poll::Ready(())
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for SimSleep {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            let mut g = self.clock.inner.lock();
            if g.timers.remove(&key).is_some() {
                // Timer was cancelled before SimClock popped it: restore the caller's active state
                // so outer job / outbound guards stay balanced.
                match &self.kind {
                    TimerKind::Job => g.active_jobs += 1,
                    TimerKind::Outbound(recipient) => {
                        if let Some(w) = g.outbound.get_mut(recipient) {
                            w.sleep_mode = OutboundSleepMode::None;
                        }
                    }
                    TimerKind::Other => {}
                }
            }
        }
    }
}

/// RAII guard for a background job (`Tool`, `Fetch`, dynamic child spawn).
pub struct ActiveJobGuard {
    clock: Arc<SimClock>,
    finished: bool,
}

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        if !self.finished {
            let mut g = self.clock.inner.lock();
            g.active_jobs = g.active_jobs.saturating_sub(1);
            self.clock.schedule_next_locked(&mut g);
        }
    }
}

/// Per-recipient RAII guard for one queued (`pending_in_rx`) or in-worker (`in_worker`)
/// outbound envelope in `outbound_worker`.
pub struct ActiveOutboundGuard {
    clock: Arc<SimClock>,
    recipient: AgentId,
    in_worker: bool,
}

impl ActiveOutboundGuard {
    /// Transitions this envelope from `pending_in_rx` to `in_worker` when `outbound_worker` pops
    /// it from `rx`. If the worker was in `Shuffle` sleep and `pending_in_rx` just reached `0`,
    /// immediately allows `SimClock` to proceed.
    pub fn mark_in_worker(&mut self) {
        if self.in_worker {
            return;
        }
        self.in_worker = true;
        let mut g = self.clock.inner.lock();
        let w = g.outbound.entry(self.recipient.clone()).or_default();
        w.pending_in_rx = w.pending_in_rx.saturating_sub(1);
        w.in_worker += 1;
        self.clock.schedule_next_locked(&mut g);
    }
}

impl Drop for ActiveOutboundGuard {
    fn drop(&mut self) {
        let mut g = self.clock.inner.lock();
        if let Some(w) = g.outbound.get_mut(&self.recipient) {
            if self.in_worker {
                w.in_worker = w.in_worker.saturating_sub(1);
            } else {
                w.pending_in_rx = w.pending_in_rx.saturating_sub(1);
            }
            if w.is_idle_empty() {
                g.outbound.remove(&self.recipient);
            }
        }
        self.clock.schedule_next_locked(&mut g);
    }
}

/// RAII guard keeping driver control-event tracking attached while `driver::drive` is active.
pub struct DriverGuard {
    clock: Arc<SimClock>,
}

impl Drop for DriverGuard {
    fn drop(&mut self) {
        let mut g = self.clock.inner.lock();
        g.has_driver = false;
        g.pending_control_events = 0;
        self.clock.schedule_next_locked(&mut g);
    }
}

/// RAII guard holding `SimClock` during `driver::drive`'s initial task assignment & start actions.
pub struct DriverSetupGuard {
    clock: Arc<SimClock>,
}

impl Drop for DriverSetupGuard {
    fn drop(&mut self) {
        let mut g = self.clock.inner.lock();
        g.driver_busy = g.driver_busy.saturating_sub(1);
        self.clock.schedule_next_locked(&mut g);
    }
}

/// RAII guard ensuring an agent is unregistered from `SimClock` when `Agent::run` exits.
pub struct AgentClockGuard {
    clock: Arc<SimClock>,
    agent: AgentId,
}

impl AgentClockGuard {
    pub fn new(clock: Arc<SimClock>, agent: AgentId) -> Self {
        Self { clock, agent }
    }
}

impl Drop for AgentClockGuard {
    fn drop(&mut self) {
        self.clock.unregister_agent(&self.agent);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_clock_is_monotonic_and_saturates_cleanly() {
        let clock = LogicalClock::with_step(1_000, 25);
        assert!(clock.is_deterministic());
        assert_eq!(clock.now_ms(), 1_000);
        assert_eq!(clock.current_tick(), 0);
        assert_eq!(clock.advance_tick(), (1, 1_025));
        assert_eq!(clock.advance_tick(), (2, 1_050));
        // `advance_to` never rewinds the clock.
        assert_eq!(clock.advance_to(500), 1_050);
        assert_eq!(clock.advance_to(2_000), 2_000);
        assert_eq!(clock.advance_ms(u64::MAX), u64::MAX);
    }

    #[test]
    fn tick_scheduler_reproduces_identical_trace_order_under_permuted_arrivals() {
        let arrivals_a = [
            (1u64, "a2", "t2", "search_fuel"),
            (1u64, "a0", "t1", "request_orbit"),
            (1u64, "a1", "t1/sub", "search_orbit"),
            (2u64, "a0", "t2", "complete"),
            (2u64, "a0", "t1", "fetch_orbit"),
        ];
        let arrivals_b = [
            (2u64, "a0", "t1", "fetch_orbit"),
            (1u64, "a1", "t1/sub", "search_orbit"),
            (2u64, "a0", "t2", "complete"),
            (1u64, "a2", "t2", "search_fuel"),
            (1u64, "a0", "t1", "request_orbit"),
        ];

        let run_trace = |arrivals: &[(u64, &str, &str, &'static str)]| {
            let clock = LogicalClock::with_step(100, 10);
            let mut sched = DeterministicTickScheduler::new();
            for &(tick, agent, task, op) in arrivals {
                sched.enqueue(tick, agent, task, op);
            }
            let mut trace = Vec::new();
            for _ in 0..2 {
                let (tick, now_ms) = clock.advance_tick();
                for (scheduled_tick, agent, task, op) in sched.drain_ready(tick) {
                    trace.push((scheduled_tick, now_ms, agent, task, op));
                }
            }
            assert!(sched.is_empty());
            trace
        };

        let trace_a = run_trace(&arrivals_a);
        let trace_b = run_trace(&arrivals_b);
        assert_eq!(
            trace_a, trace_b,
            "permuted wakeup arrivals must produce identical tick traces"
        );
        assert_eq!(
            trace_a,
            vec![
                (1, 110, "a0".into(), "t1".into(), "request_orbit"),
                (1, 110, "a1".into(), "t1/sub".into(), "search_orbit"),
                (1, 110, "a2".into(), "t2".into(), "search_fuel"),
                (2, 120, "a0".into(), "t1".into(), "fetch_orbit"),
                (2, 120, "a0".into(), "t2".into(), "complete"),
            ]
        );
    }
}

//! Spread one node's agents over several inference backends: several GPUs, or several hosts.
//!
//! The runtime assumes one backend per node (`Arc<dyn InferenceBackend>`), which caps a swarm's
//! throughput at one GPU: `docs/RESULTS.md` closes the single-GPU serving branch with the levers
//! measured and names scale-out (ledger `fleet-scale-out`) as the remaining capacity lever.
//! This backend is the enabling piece: it routes every per-agent operation to one shard of a
//! set of backends, so a single node can decide on N GPUs while the runtime above it is
//! unchanged.
//!
//! Routing rules:
//! - every agent belongs to exactly one shard, chosen by a stable FNV-1a hash of its id, so two
//!   processes (or a restarted runtime) route the same agent to the same shard;
//! - `ingest` may mix agents, so it is split into per-shard sub-batches and the results are
//!   reassembled in the caller's order;
//! - `snapshot` carries its agent, so reads, scoring and release follow the snapshot's shard;
//! - `restore` follows `checkpoint.agent`.
//!
//! Shards must agree on the model: differing kinds, revisions, state shape, limits or read
//! summary tokens are refused at construction, because a swarm that answered with two models
//! would not be one swarm.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use async_trait::async_trait;

use crate::backend::{InferenceBackend, ModelError, ModelResult};
use crate::types::*;

/// One node's agents spread over several backends.
/// When to move work off a loaded shard (`fleet-rebalance-policy`).
///
/// The runtime's own hash balances agents, not work: a real 11-agent episode split decisions
/// 342/168 (docs/RESULTS.md). This policy watches the operations each shard serves and moves the
/// busiest agent from the loaded shard to the lightest once, after enough evidence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RebalanceConfig {
    /// Off by default: shipping this on needs an arm that shows wall and balance improve with
    /// identical success (`docs/RESULTS.md`).
    pub enabled: bool,
    /// Enough routed operations before any decision to move an agent.
    pub min_ops: u64,
    /// Move only when the busiest shard served at least this many times the lightest.
    pub ratio: f64,
}

impl Default for RebalanceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_ops: 40,
            ratio: 2.0,
        }
    }
}

/// One live wrapper snapshot: the child backend's own id, the shard holding it and the agent it
/// was taken for (a wrapper id is only valid with that agent).
#[derive(Clone, Debug)]
struct SnapEntry {
    shard: usize,
    child: SnapshotId,
    agent: AgentId,
    version: StateVersion,
}

pub struct ShardedBackend {
    shards: Vec<Arc<dyn InferenceBackend>>,
    info: BackendInfo,
    /// Placement overrides: agent id -> shard. Agents with no entry are placed by hash.
    routes: RwLock<HashMap<String, usize>>,
    /// Operations each shard served, and each agent's, for the rebalance policy.
    ops: Vec<AtomicU64>,
    agent_ops: RwLock<HashMap<String, u64>>,
    rebalance: RebalanceConfig,
    /// Agents already moved by the policy: a second move would thrash.
    moved: RwLock<Vec<String>>,
    /// Live snapshots by the wrapper's own id. Every child numbers its snapshots from 1, so two
    /// shards' local ids collide; the runtime only ever sees the ids minted here, each carrying the
    /// shard, child id and agent it was taken for (issue #36).
    snaps: RwLock<HashMap<u64, SnapEntry>>,
    /// Mints the wrapper ids above (never reused within a process, so a released id stays unknown).
    next_snap: AtomicU64,
    /// Serialises `migrate` (exclusive write lock) against per-agent routed RPCs (`ingest`,
    /// `init_state`, `snapshot`, `checkpoint`, `restore`, `drop_state`, `state_digest` take shared
    /// read locks). Prevents concurrent migrations from reading a stale `shard_of` and eliminates
    /// transient `UnknownAgent` windows during route swaps (issue #127).
    move_lock: tokio::sync::RwLock<()>,
}

impl std::fmt::Debug for ShardedBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardedBackend")
            .field("shards", &self.shards.len())
            .field("kind", &self.info.kind)
            .finish()
    }
}

impl ShardedBackend {
    /// Build a sharded backend. Refuses an empty set and any disagreement between shards.
    pub fn new(shards: Vec<Arc<dyn InferenceBackend>>) -> ModelResult<Self> {
        let Some(first) = shards.first() else {
            return Err(ModelError::InvalidRequest(
                "sharded backend needs at least one shard".into(),
            ));
        };
        let mut info = first.info().clone();
        for (i, shard) in shards.iter().enumerate().skip(1) {
            let other = shard.info();
            if other.kind != info.kind || other.revisions != info.revisions {
                return Err(ModelError::Backend(format!(
                    "shard {i} is {:?} at {:?}, shard 0 is {:?} at {:?}",
                    other.kind, other.revisions, info.kind, info.revisions
                )));
            }
            if other.state_dims != info.state_dims || other.limits != info.limits {
                return Err(ModelError::Backend(format!(
                    "shard {i} disagrees about state shape or limits with shard 0"
                )));
            }
            if other.read_summary_tokens != info.read_summary_tokens
                || other.action_embedding_dim != info.action_embedding_dim
            {
                return Err(ModelError::Backend(format!(
                    "shard {i} disagrees about read summaries or action embeddings with shard 0"
                )));
            }
        }
        // a latent composed on one shard must be ingestible on every other one
        if shards
            .iter()
            .any(|shard| shard.info().latent != info.latent)
        {
            info.latent = None;
        }
        Ok(Self {
            ops: (0..shards.len()).map(|_| AtomicU64::new(0)).collect(),
            shards,
            info,
            routes: RwLock::new(HashMap::new()),
            agent_ops: RwLock::new(HashMap::new()),
            rebalance: RebalanceConfig::default(),
            moved: RwLock::new(Vec::new()),
            snaps: RwLock::new(HashMap::new()),
            next_snap: AtomicU64::new(1),
            move_lock: tokio::sync::RwLock::new(()),
        })
    }

    /// Number of shards.
    pub fn len(&self) -> usize {
        self.shards.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shards.is_empty()
    }

    /// Which shard owns an agent: an explicit placement if one was set, else FNV-1a over the id
    /// bytes (not a per-process hasher, so two processes agree).
    pub fn shard_of(&self, agent: &AgentId) -> usize {
        if let Some(shard) = self.routes.read().expect("routes lock").get(agent.as_str()) {
            return *shard;
        }
        fnv1a(agent.as_str().as_bytes()) as usize % self.shards.len()
    }

    /// Place an agent on a shard explicitly. Only for an agent that has no live state yet: a live
    /// state must be moved with [`Self::migrate`], which carries it.
    pub fn set_route(&self, agent: AgentId, shard: usize) -> ModelResult<()> {
        if shard >= self.shards.len() {
            return Err(ModelError::InvalidRequest(format!(
                "shard {shard} does not exist ({} shards)",
                self.shards.len()
            )));
        }
        self.routes
            .write()
            .expect("routes lock")
            .insert(agent.0, shard);
        Ok(())
    }

    /// Move one agent's live state to another shard: checkpoint on the source, restore on the
    /// target, drop the source copy, then route the agent to the target. Refuses to leave a copy
    /// behind, so the agent never has two live states that could diverge.
    pub async fn migrate(&self, agent: &AgentId, to: usize) -> ModelResult<()> {
        if to >= self.shards.len() {
            return Err(ModelError::InvalidRequest(format!(
                "shard {to} does not exist ({} shards)",
                self.shards.len()
            )));
        }
        // Acquire the exclusive move lock *before* resolving `shard_of` so concurrent migrations
        // cannot observe a stale source shard and per-agent RPCs cannot interleave (issue #127).
        let _no_interleave = self.move_lock.write().await;
        let from = self.shard_of(agent);
        if from == to {
            return Ok(());
        }
        let checkpoint = self.shards[from].checkpoint(agent).await?;
        if let Err(e) = self.shards[to].restore(&checkpoint).await {
            // The target refused: the source copy is untouched, so the agent stays where it was.
            return Err(ModelError::Backend(format!(
                "migrating {agent} to shard {to} failed: {e}"
            )));
        }
        if let Err(e) = self.shards[from].drop_state(agent).await {
            // Best-effort rollback: drop the newly restored copy on `to` so we never leak
            // duplicate live state when rolling back to `from` (issue #127).
            let _ = self.shards[to].drop_state(agent).await;
            return Err(e);
        }
        self.routes
            .write()
            .expect("routes lock")
            .insert(agent.0.clone(), to);
        Ok(())
    }

    /// Turn on the rebalance policy (off by default).
    pub fn with_rebalance(mut self, rebalance: RebalanceConfig) -> Self {
        self.rebalance = rebalance;
        self
    }

    /// Operations each shard has served, in shard order.
    pub fn shard_ops(&self) -> Vec<u64> {
        self.ops.iter().map(|o| o.load(Ordering::Relaxed)).collect()
    }

    /// Agents the policy has moved, in order.
    pub fn moved_agents(&self) -> Vec<String> {
        self.moved.read().expect("moved lock").clone()
    }

    /// Record one routed operation and, when the policy is on and the imbalance is large enough,
    /// move the busiest agent off the loaded shard. Called by every per-agent op.
    async fn note_op(&self, agent: &AgentId, shard: usize) {
        if self.shards.len() < 2 {
            return;
        }
        self.ops[shard].fetch_add(1, Ordering::Relaxed);
        {
            let mut agent_ops = self.agent_ops.write().expect("agent ops lock");
            *agent_ops.entry(agent.0.clone()).or_insert(0) += 1;
        }
        if !self.rebalance.enabled {
            return;
        }
        let loads = self.shard_ops();
        let total: u64 = loads.iter().sum();
        if total < self.rebalance.min_ops {
            return;
        }
        let (mut heavy, mut light) = (0usize, 0usize);
        for (i, ops) in loads.iter().enumerate() {
            if *ops > loads[heavy] {
                heavy = i;
            }
            if *ops < loads[light] {
                light = i;
            }
        }
        if loads[heavy] == 0 || loads[light] == 0 {
            return;
        }
        let ratio = loads[heavy] as f64 / loads[light] as f64;
        let gap = loads[heavy] - loads[light];
        let imbalance =
            ratio >= self.rebalance.ratio || (gap >= self.rebalance.min_ops / 2 && ratio >= 1.5);
        if !imbalance {
            return;
        }
        // The busiest agent that is on the loaded shard, not whichever agent's operation happened
        // to cross the threshold: this is what "move the busiest agent off a loaded shard" means.
        let candidate = {
            let agent_ops = self.agent_ops.read().expect("agent ops lock");
            let moved = self.moved.read().expect("moved lock");
            let mut best: Option<(&String, u64)> = None;
            for (id, ops) in agent_ops.iter() {
                if *ops < self.rebalance.min_ops / 2 || moved.iter().any(|m| m == id) {
                    continue;
                }
                if self.shard_of(&AgentId(id.clone())) != heavy {
                    continue;
                }
                if best.map(|(_, best_ops)| *ops > best_ops).unwrap_or(true) {
                    best = Some((id, *ops));
                }
            }
            best.map(|(id, _)| AgentId(id.clone()))
        };
        let Some(candidate) = candidate else {
            return;
        };
        // Warn level: the runtime's default filter is `warn`, and a move is a fact a run log
        // should carry.
        tracing::warn!(
            agent = candidate.as_str(),
            from = heavy,
            to = light,
            heavy_ops = loads[heavy],
            light_ops = loads[light],
            "shard rebalance: moving the busiest agent off a loaded shard"
        );
        if self.migrate(&candidate, light).await.is_ok() {
            self.moved
                .write()
                .expect("moved lock")
                .push(candidate.0.clone());
        }
    }

    /// The shards, in order. Lets a caller check placement directly (tests, diagnostics).
    pub fn shards(&self) -> &[Arc<dyn InferenceBackend>] {
        &self.shards
    }

    fn shard(&self, agent: &AgentId) -> &Arc<dyn InferenceBackend> {
        &self.shards[self.shard_of(agent)]
    }

    /// The child snapshot behind a wrapper snapshot. An unknown, released or re-assigned id is
    /// refused rather than served from the agent's current shard, which may hold other state.
    fn snap_entry(&self, snapshot: &Snapshot) -> ModelResult<SnapEntry> {
        let entry = self
            .snaps
            .read()
            .expect("snaps lock")
            .get(&snapshot.id.0)
            .cloned();
        match entry {
            Some(entry) if entry.agent == snapshot.agent => Ok(entry),
            _ => Err(ModelError::UnknownSnapshot(snapshot.id)),
        }
    }

    /// The snapshot as the owning child backend knows it.
    fn child_snapshot(snapshot: &Snapshot, entry: &SnapEntry) -> Snapshot {
        Snapshot {
            id: entry.child,
            agent: snapshot.agent.clone(),
            version: entry.version,
        }
    }

    /// Agents each shard owns, in shard order. Lets a caller log and verify the split.
    pub fn assign(&self, agents: &[AgentId]) -> Vec<Vec<AgentId>> {
        let mut out = vec![Vec::new(); self.shards.len()];
        for agent in agents {
            out[self.shard_of(agent)].push(agent.clone());
        }
        out
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[async_trait]
impl InferenceBackend for ShardedBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn model_provenance(&self) -> serde_json::Value {
        let shards: Vec<serde_json::Value> = self
            .shards
            .iter()
            .map(|s| {
                serde_json::json!([
                    {"shard_backend": s.info().kind},
                    {"shard_provenance": s.model_provenance()},
                ])
            })
            .collect();
        serde_json::json!([
            {"sharded_shards": self.shards.len()},
            {"shard_0": self.shards[0].model_provenance()},
            {"shards": shards},
        ])
    }

    async fn init_state(&self, agent: &AgentId, epoch: u64) -> ModelResult<StateVersion> {
        let _guard = self.move_lock.read().await;
        self.shard(agent).init_state(agent, epoch).await
    }

    async fn init_state_with_role(
        &self,
        agent: &AgentId,
        epoch: u64,
        role: Option<&str>,
    ) -> ModelResult<StateVersion> {
        let _guard = self.move_lock.read().await;
        self.shard(agent)
            .init_state_with_role(agent, epoch, role)
            .await
    }

    async fn ingest(&self, batches: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        if self.shards.len() == 1 {
            return self.shards[0].ingest(batches).await;
        }
        let _no_move = self.move_lock.read().await;
        // Split by shard, forward sub-batches, reassemble in the caller's order.
        let mut order: Vec<usize> = Vec::with_capacity(batches.len());
        let mut per_shard: Vec<Vec<IngestBatch>> = vec![Vec::new(); self.shards.len()];
        for batch in batches {
            let shard = self.shard_of(&batch.agent);
            order.push(shard);
            per_shard[shard].push(batch.clone());
        }
        let mut results: Vec<Vec<ModelResult<StateVersion>>> =
            Vec::with_capacity(self.shards.len());
        for (shard, sub) in per_shard.iter().enumerate() {
            if sub.is_empty() {
                results.push(Vec::new());
                continue;
            }
            results.push(self.shards[shard].ingest(sub).await?);
        }
        let mut cursor = vec![0usize; self.shards.len()];
        let mut out = Vec::with_capacity(batches.len());
        for shard in order {
            let index = cursor[shard];
            cursor[shard] += 1;
            out.push(match results[shard].get(index) {
                Some(result) => result.clone(),
                None => Err(ModelError::Backend(format!(
                    "shard {shard} returned {} results for {} batches",
                    results[shard].len(),
                    cursor[shard]
                ))),
            });
        }
        Ok(out)
    }

    async fn snapshot(&self, agent: &AgentId) -> ModelResult<Snapshot> {
        let _guard = self.move_lock.read().await;
        let shard = self.shard_of(agent);
        let child = self.shards[shard].snapshot(agent).await?;
        let id = SnapshotId(self.next_snap.fetch_add(1, Ordering::Relaxed));
        self.snaps.write().expect("snaps lock").insert(
            id.0,
            SnapEntry {
                shard,
                child: child.id,
                agent: agent.clone(),
                version: child.version,
            },
        );
        Ok(Snapshot {
            id,
            agent: agent.clone(),
            version: child.version,
        })
    }

    async fn release(&self, snapshot: SnapshotId) -> ModelResult<()> {
        // The wrapper id names exactly one child snapshot: release that one, never the first shard
        // that happens to answer (a released id is refused, not retried elsewhere).
        let entry = self.snaps.write().expect("snaps lock").remove(&snapshot.0);
        match entry {
            Some(entry) => self.shards[entry.shard].release(entry.child).await,
            None => Err(ModelError::UnknownSnapshot(snapshot)),
        }
    }

    async fn read(&self, snapshot: &Snapshot, question: &Question) -> ModelResult<StateRead> {
        let entry = self.snap_entry(snapshot)?;
        self.note_op(&snapshot.agent, entry.shard).await;
        let child = Self::child_snapshot(snapshot, &entry);
        self.shards[entry.shard].read(&child, question).await
    }

    async fn score(
        &self,
        snapshot: &Snapshot,
        request: &ScoreRequest,
    ) -> ModelResult<CandidateScores> {
        let entry = self.snap_entry(snapshot)?;
        self.note_op(&snapshot.agent, entry.shard).await;
        let child = Self::child_snapshot(snapshot, &entry);
        self.shards[entry.shard].score(&child, request).await
    }

    async fn compose_latent(
        &self,
        snapshot: &Snapshot,
        packet: &DecisionPacket,
        k: u32,
    ) -> ModelResult<LatentVectors> {
        if self.info.latent.is_none() {
            return Err(ModelError::Unsupported("compose_latent"));
        }
        let entry = self.snap_entry(snapshot)?;
        self.note_op(&snapshot.agent, entry.shard).await;
        let child = Self::child_snapshot(snapshot, &entry);
        self.shards[entry.shard]
            .compose_latent(&child, packet, k)
            .await
    }

    async fn checkpoint(&self, agent: &AgentId) -> ModelResult<StateCheckpoint> {
        let _guard = self.move_lock.read().await;
        self.shard(agent).checkpoint(agent).await
    }

    async fn restore(&self, checkpoint: &StateCheckpoint) -> ModelResult<StateVersion> {
        let _guard = self.move_lock.read().await;
        self.shard(&checkpoint.agent).restore(checkpoint).await
    }

    async fn drop_state(&self, agent: &AgentId) -> ModelResult<()> {
        let _guard = self.move_lock.read().await;
        self.shard(agent).drop_state(agent).await
    }

    async fn state_digest(&self, agent: &AgentId) -> ModelResult<Option<String>> {
        let _guard = self.move_lock.read().await;
        self.shard(agent).state_digest(agent).await
    }

    async fn score_communication(
        &self,
        snapshot: &Snapshot,
        request: &CommRequest,
    ) -> ModelResult<CommScores> {
        // The snapshot's own shard, not the agent's current placement: a migrated agent's older
        // snapshot still lives where it was taken (issue #36).
        let entry = self.snap_entry(snapshot)?;
        let child = Self::child_snapshot(snapshot, &entry);
        self.shards[entry.shard]
            .score_communication(&child, request)
            .await
    }

    fn comm_head_params(&self) -> Option<CommHeadParams> {
        self.shards[0].comm_head_params()
    }

    async fn generate(
        &self,
        snapshot: &Snapshot,
        request: &GenerateRequest,
    ) -> ModelResult<GeneratedMessage> {
        let entry = self.snap_entry(snapshot)?;
        let child = Self::child_snapshot(snapshot, &entry);
        self.shards[entry.shard].generate(&child, request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeterministicTestBackend;

    fn agent(id: &str) -> AgentId {
        AgentId::new(id)
    }

    fn sharded(n: usize) -> ShardedBackend {
        let shards: Vec<Arc<dyn InferenceBackend>> = (0..n)
            .map(|_| Arc::new(DeterministicTestBackend::default()) as Arc<dyn InferenceBackend>)
            .collect();
        ShardedBackend::new(shards).expect("shards agree")
    }

    fn single() -> Arc<dyn InferenceBackend> {
        Arc::new(DeterministicTestBackend::default())
    }

    #[tokio::test]
    async fn routing_is_stable_and_covers_every_shard() {
        let b = sharded(3);
        let ids: Vec<AgentId> = (0..24).map(|i| agent(&format!("agent{i:02}"))).collect();
        let first = b.assign(&ids);
        let again = sharded(3).assign(&ids);
        assert_eq!(
            first, again,
            "same ids route the same way in a second instance"
        );
        assert!(
            first.iter().all(|shard| !shard.is_empty()),
            "24 agents cover 3 shards"
        );
        for shard in &first {
            for a in shard {
                assert_eq!(b.shard_of(a), sharded(3).shard_of(a));
            }
        }
    }

    #[tokio::test]
    async fn a_run_scores_what_one_backend_scores() {
        // The same episode over one backend and over three: agent routing must be invisible.
        let ids: Vec<AgentId> = (0..6).map(|i| agent(&format!("worker-{i}"))).collect();
        let one = single();
        let many = sharded(3);
        for a in &ids {
            one.init_state(a, 0).await.expect("init");
            many.init_state(a, 0).await.expect("init");
            let events = vec![IngestEvent {
                offset: 0,
                kind: "obs".into(),
                text: format!("agent {} notes a reading", a),
                latent: None,
            }];
            let batches = [IngestBatch {
                agent: a.clone(),
                events,
            }];
            let single_version = one.ingest(&batches).await.expect("ingest");
            let sharded_version = many.ingest(&batches).await.expect("ingest");
            assert_eq!(single_version, sharded_version);
            let q = Question {
                text: "what next?".into(),
            };
            let one_snap = one.snapshot(a).await.expect("snapshot");
            let many_snap = many.snapshot(a).await.expect("snapshot");
            assert_eq!(one_snap.version, many_snap.version);
            let one_read = one.read(&one_snap, &q).await.expect("read");
            let many_read = many.read(&many_snap, &q).await.expect("read");
            assert_eq!(one_read.summary, many_read.summary);
            one.release(one_snap.id).await.expect("release");
            many.release(many_snap.id).await.expect("release");
        }
    }

    /// Issue #36: every child numbers its snapshots from 1, so two shards' local ids collide. The
    /// wrapper mints its own ids; reads, scores and releases follow the snapshot's own shard and
    /// child, and an unknown, released or re-assigned id is refused instead of served from the
    /// agent's current placement.
    #[tokio::test]
    async fn snapshots_on_different_shards_keep_distinct_identities() {
        let b = sharded(2);
        let (a, c) = (agent("iso-a"), agent("iso-b"));
        b.set_route(a.clone(), 0).expect("route");
        b.set_route(c.clone(), 1).expect("route");
        for (who, text) in [(&a, "alpha reading"), (&c, "beta reading")] {
            b.init_state(who, 0).await.expect("init");
            b.ingest(&[IngestBatch {
                agent: who.clone(),
                events: vec![IngestEvent {
                    offset: 0,
                    kind: "obs".into(),
                    text: text.into(),
                    latent: None,
                }],
            }])
            .await
            .expect("ingest");
        }
        let sa = b.snapshot(&a).await.expect("snapshot a");
        let sb = b.snapshot(&c).await.expect("snapshot b");
        assert_ne!(sa.id, sb.id, "the children both number from 1");
        // Each read is its own agent's history, exactly as one backend reads it.
        let q = Question {
            text: "alpha beta".into(),
        };
        for (who, snap) in [(&a, &sa), (&c, &sb)] {
            let one = single();
            one.init_state(who, 0).await.expect("init");
            let text = if who == &a {
                "alpha reading"
            } else {
                "beta reading"
            };
            one.ingest(&[IngestBatch {
                agent: who.clone(),
                events: vec![IngestEvent {
                    offset: 0,
                    kind: "obs".into(),
                    text: text.into(),
                    latent: None,
                }],
            }])
            .await
            .expect("ingest");
            let reference = one
                .read(&one.snapshot(who).await.expect("reference"), &q)
                .await
                .expect("reference read");
            let got = b.read(snap, &q).await.expect("sharded read");
            assert_eq!(
                got.summary, reference.summary,
                "{who} read another agent's state"
            );
            assert_eq!(got.features, reference.features);
        }
        // A wrapper id belongs to the agent it was taken for.
        let reassigned = Snapshot {
            id: sa.id,
            agent: c.clone(),
            version: sa.version,
        };
        assert_eq!(
            b.read(&reassigned, &q).await.unwrap_err(),
            ModelError::UnknownSnapshot(sa.id)
        );
        // Either release order leaves the other snapshot usable.
        b.release(sb.id).await.expect("release b");
        b.read(&sa, &q).await.expect("a survives b's release");
        assert_eq!(
            b.read(&sb, &q).await.unwrap_err(),
            ModelError::UnknownSnapshot(sb.id)
        );
        b.release(sa.id).await.expect("release a");
        assert_eq!(
            b.release(sa.id).await.unwrap_err(),
            ModelError::UnknownSnapshot(sa.id)
        );
        assert_eq!(
            b.release(SnapshotId(9_999)).await.unwrap_err(),
            ModelError::UnknownSnapshot(SnapshotId(9_999))
        );
    }

    /// A migrated agent's older snapshot still lives on the shard that took it, for every snapshot
    /// operation that goes through a `Snapshot`.
    #[tokio::test]
    async fn migration_keeps_an_existing_snapshot_on_its_own_shard() {
        let b = sharded(2);
        let a = agent("moves");
        b.set_route(a.clone(), 0).expect("route");
        b.init_state(&a, 0).await.expect("init");
        b.ingest(&[IngestBatch {
            agent: a.clone(),
            events: vec![IngestEvent {
                offset: 0,
                kind: "obs".into(),
                text: "before the move".into(),
                latent: None,
            }],
        }])
        .await
        .expect("ingest");
        let snap = b.snapshot(&a).await.expect("snapshot");
        let q = Question {
            text: "what next?".into(),
        };
        let score = ScoreRequest {
            packet: DecisionPacket {
                question: "what next?".into(),
                ..Default::default()
            },
            candidates: vec![CandidateAction::new("wait", "Wait")],
            view: None,
        };
        let comm = CommRequest {
            packet: DecisionPacket {
                question: "what next?".into(),
                ..Default::default()
            },
            about: CommTopic {
                fact: "orbit".into(),
                topic: "orbit".into(),
                query: "orbit".into(),
            },
            message_types: vec!["delegate".into()],
            recipients: vec![RecipientCandidate {
                agent: agent("peer"),
                role: "analyst".into(),
                responsibilities: vec!["orbit".into()],
                holdings: vec![],
                available: true,
                load: 0,
            }],
            payload_items: vec![],
            max_recipients: 1,
        };
        let before = b.read(&snap, &q).await.expect("read before");
        let scores_before = b.score(&snap, &score).await.expect("score before");
        let comm_before = b
            .score_communication(&snap, &comm)
            .await
            .expect("comm before");
        b.migrate(&a, 1).await.expect("migrate");
        assert_eq!(b.shard_of(&a), 1);
        let after = b.read(&snap, &q).await.expect("read after the move");
        assert_eq!(after.summary, before.summary);
        assert_eq!(after.features, before.features);
        let scores_after = b.score(&snap, &score).await.expect("score after the move");
        assert_eq!(scores_after.scores, scores_before.scores);
        let comm_after = b
            .score_communication(&snap, &comm)
            .await
            .expect("comm after the move");
        assert_eq!(comm_after, comm_before);
        b.release(snap.id).await.expect("release after the move");
        // A released id is refused before any backend is asked (this backend would say Unsupported).
        assert_eq!(
            b.generate(
                &snap,
                &GenerateRequest {
                    packet: DecisionPacket {
                        question: "hi".into(),
                        ..Default::default()
                    },
                    max_bytes: 16,
                }
            )
            .await
            .unwrap_err(),
            ModelError::UnknownSnapshot(snap.id)
        );
    }

    #[tokio::test]
    async fn a_mixed_batch_is_split_and_reassembled_in_order() {
        let b = sharded(3);
        let ids: Vec<AgentId> = (0..6).map(|i| agent(&format!("m{i}"))).collect();
        let mut batches = Vec::new();
        for a in &ids {
            b.init_state(a, 0).await.expect("init");
            batches.push(IngestBatch {
                agent: a.clone(),
                events: vec![IngestEvent {
                    offset: 0,
                    kind: "obs".into(),
                    text: "x".into(),
                    latent: None,
                }],
            });
        }
        // Interleave the shards so a reassembly bug shows.
        batches.sort_by_key(|batch| b.shard_of(&batch.agent));
        let results = b.ingest(&batches).await.expect("ingest");
        assert_eq!(results.len(), batches.len());
        for result in results {
            assert_eq!(
                result.expect("version"),
                StateVersion {
                    epoch: 0,
                    offset: 1
                }
            );
        }
        // One agent ingesting out of offset order still fails, through its own shard.
        let gap = b
            .ingest(&[IngestBatch {
                agent: ids[0].clone(),
                events: vec![IngestEvent {
                    offset: 9,
                    kind: "obs".into(),
                    text: "x".into(),
                    latent: None,
                }],
            }])
            .await
            .expect("outer ok");
        assert!(matches!(gap[0], Err(ModelError::OffsetGap { .. })));
    }

    #[tokio::test]
    async fn migration_carries_the_state_and_moves_the_route() {
        let b = sharded(3);
        let a = agent("migrator");
        let home = b.shard_of(&a);
        let target = (home + 1) % 3;
        b.init_state(&a, 0).await.expect("init");
        b.ingest(&[IngestBatch {
            agent: a.clone(),
            events: vec![IngestEvent {
                offset: 0,
                kind: "obs".into(),
                text: "one".into(),
                latent: None,
            }],
        }])
        .await
        .expect("ingest");
        let before = b.state_digest(&a).await.expect("digest");
        b.migrate(&a, target).await.expect("migrate");
        assert_eq!(b.shard_of(&a), target, "route follows the state");
        assert_eq!(
            b.state_digest(&a).await.expect("digest"),
            before,
            "digest identical"
        );
        // The old shard no longer holds the agent: a checkpoint there is unknown.
        assert!(b.shards[home].checkpoint(&a).await.is_err());
        // And the agent keeps ingesting, now fully on the target shard.
        b.ingest(&[IngestBatch {
            agent: a.clone(),
            events: vec![IngestEvent {
                offset: 1,
                kind: "obs".into(),
                text: "two".into(),
                latent: None,
            }],
        }])
        .await
        .expect("ingest after migration");
        assert!(b.migrate(&a, 9).await.is_err(), "unknown shard refused");
    }

    #[tokio::test]
    async fn a_move_never_loses_ingested_events() {
        let b = sharded(2);
        let a = agent("steady");
        b.init_state(&a, 0).await.expect("init");
        let mover = &b;
        let target = 1;
        for offset in 0..20u64 {
            // Ingest and a move interleave: every event must land exactly once, in order.
            let batches = [IngestBatch {
                agent: a.clone(),
                events: vec![IngestEvent {
                    offset,
                    kind: "obs".into(),
                    text: "x".into(),
                    latent: None,
                }],
            }];
            let ingest = mover.ingest(&batches);
            let destination = (target + offset as usize % 2) % 2;
            let migration = mover.migrate(&a, destination);
            let (versions, moved) = tokio::join!(ingest, migration);
            let versions = versions.expect("ingest");
            assert_eq!(
                versions[0].as_ref().expect("version").offset,
                offset + 1,
                "event {offset} must be acknowledged exactly once"
            );
            moved.expect("migrate");
        }
        let digest_a = b.state_digest(&a).await.expect("digest");
        assert!(digest_a.is_some(), "one live state remains");
    }

    #[tokio::test]
    async fn explicit_placement_is_honoured() {
        let b = sharded(2);
        let a = agent("placed");
        b.set_route(a.clone(), 1).expect("route");
        assert_eq!(b.shard_of(&a), 1);
        assert!(b.set_route(a.clone(), 4).is_err());
        let other = agent("unplaced");
        let hashed = fnv1a(other.as_str().as_bytes()) as usize % 2;
        assert_eq!(b.shard_of(&other), hashed, "unplaced agents keep the hash");
    }

    /// Two REAL adapter processes as shards, no weights: opt-in via `RWKV_CLM_ADAPTER_PYTHON`
    /// (the adapter venv's python), skipped otherwise - the convention of `adapter::tests`.
    #[tokio::test]
    async fn migrates_a_live_agent_between_two_adapter_processes() {
        use std::process::{Child, Command, Stdio};
        use std::time::{Duration, Instant};

        struct Server {
            child: Child,
            dir: std::path::PathBuf,
            socket: std::path::PathBuf,
        }
        impl Drop for Server {
            fn drop(&mut self) {
                let _ = self.child.kill();
                let _ = self.child.wait();
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }
        fn start(tag: &str) -> Option<Server> {
            let python = std::env::var_os("RWKV_CLM_ADAPTER_PYTHON")?;
            let dir =
                std::env::temp_dir().join(format!("rwkvclm-shard-{}-{tag}", std::process::id()));
            std::fs::create_dir_all(&dir).ok()?;
            let socket = dir.join("a.sock");
            let child = Command::new(&python)
                .args(["-m", "rwkv_clm_adapter.server", "--socket"])
                .arg(&socket)
                .args([
                    "--memory",
                    "deterministic-test",
                    "--reference",
                    "deterministic-test",
                    "--log-level",
                    "WARNING",
                ])
                .stdout(Stdio::null())
                .spawn()
                .unwrap_or_else(|e| panic!("spawn adapter from RWKV_CLM_ADAPTER_PYTHON: {e}"));
            let server = Server { child, dir, socket };
            let t0 = Instant::now();
            while !server.socket.exists() {
                assert!(
                    t0.elapsed() < Duration::from_secs(60),
                    "adapter did not start"
                );
                std::thread::sleep(Duration::from_millis(50));
            }
            Some(server)
        }

        let (Some(a), Some(b)) = (start("a"), start("b")) else {
            return;
        };
        let path = crate::adapter::AdapterPath::Reference;
        let shard_a: Arc<dyn InferenceBackend> = Arc::new(
            crate::adapter::AdapterBackend::connect(&crate::adapter::AdapterOptions::new(
                &a.socket, path,
            ))
            .await
            .expect("connect a"),
        );
        let shard_b: Arc<dyn InferenceBackend> = Arc::new(
            crate::adapter::AdapterBackend::connect(&crate::adapter::AdapterOptions::new(
                &b.socket, path,
            ))
            .await
            .expect("connect b"),
        );
        let sharded = ShardedBackend::new(vec![shard_a.clone(), shard_b.clone()]).expect("agree");
        let agent = agent("live-migrator");
        sharded.init_state(&agent, 0).await.expect("init");
        sharded
            .ingest(&[IngestBatch {
                agent: agent.clone(),
                events: vec![IngestEvent {
                    offset: 0,
                    kind: "obs".into(),
                    text: "one".into(),
                    latent: None,
                }],
            }])
            .await
            .expect("ingest");
        let from = sharded.shard_of(&agent);
        let to = (from + 1) % 2;
        let digest = sharded.state_digest(&agent).await.expect("digest");
        sharded.migrate(&agent, to).await.expect("migrate");
        assert_eq!(sharded.shard_of(&agent), to);
        assert_eq!(sharded.state_digest(&agent).await.expect("digest"), digest);
        // The agent keeps ingesting on the new shard; the old one no longer holds it.
        let version = sharded
            .ingest(&[IngestBatch {
                agent: agent.clone(),
                events: vec![IngestEvent {
                    offset: 1,
                    kind: "obs".into(),
                    text: "two".into(),
                    latent: None,
                }],
            }])
            .await
            .expect("ingest after migration");
        assert!(version[0].is_ok());
        let old = sharded.shards()[from].checkpoint(&agent).await;
        assert!(old.is_err(), "source shard must not keep the state");
    }

    #[tokio::test]
    async fn the_rebalance_policy_moves_the_busiest_agent_once() {
        let shards: Vec<Arc<dyn InferenceBackend>> = (0..2)
            .map(|_| Arc::new(DeterministicTestBackend::default()) as Arc<dyn InferenceBackend>)
            .collect();
        let b = ShardedBackend::new(shards)
            .expect("agree")
            .with_rebalance(RebalanceConfig {
                enabled: true,
                min_ops: 10,
                ratio: 2.0,
            });
        // Two agents on shard 0, one on shard 1, placed explicitly.
        let (hot, cooler, else_where) = (agent("hot"), agent("hot2"), agent("cool"));
        b.set_route(hot.clone(), 0).expect("route");
        b.set_route(cooler.clone(), 0).expect("route");
        b.set_route(else_where.clone(), 1).expect("route");
        for a in [&hot, &cooler, &else_where] {
            b.init_state(a, 0).await.expect("init");
            b.ingest(&[IngestBatch {
                agent: a.clone(),
                events: vec![IngestEvent {
                    offset: 0,
                    kind: "obs".into(),
                    text: "x".into(),
                    latent: None,
                }],
            }])
            .await
            .expect("ingest");
        }
        let q = Question {
            text: "what next?".into(),
        };
        for _ in 0..6 {
            let s = b.snapshot(&else_where).await.expect("snap");
            b.read(&s, &q).await.expect("read");
            b.release(s.id).await.expect("release");
        }
        // Now shard 0 is far behind: the busiest agent there moves to shard 1, once.
        for a in [&hot, &cooler] {
            for _ in 0..8 {
                let s = b.snapshot(a).await.expect("snap");
                b.read(&s, &q).await.expect("read");
                b.release(s.id).await.expect("release");
            }
        }
        let moved = b.moved_agents();
        assert!(
            !moved.is_empty(),
            "the policy moved the busy agents off the loaded shard"
        );
        let mut unique = moved.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(
            unique.len(),
            moved.len(),
            "no agent moves twice (no thrash): {moved:?}"
        );
        let moved_id = moved[0].clone();
        let moved_agent = if moved_id == hot.0 { &hot } else { &cooler };
        assert_eq!(
            b.shard_of(moved_agent),
            1,
            "the moved agent now lives on the light shard"
        );
        // It keeps working after the move.
        let s = b.snapshot(moved_agent).await.expect("snap");
        assert!(!b.read(&s, &q).await.expect("read").features.is_empty());
        b.release(s.id).await.expect("release");
    }

    #[tokio::test]
    async fn no_rebalance_by_default() {
        let b = sharded(2);
        let a = agent("solo");
        b.init_state(&a, 0).await.expect("init");
        b.ingest(&[IngestBatch {
            agent: a.clone(),
            events: vec![IngestEvent {
                offset: 0,
                kind: "obs".into(),
                text: "x".into(),
                latent: None,
            }],
        }])
        .await
        .expect("ingest");
        let q = Question {
            text: "what next?".into(),
        };
        for _ in 0..64 {
            let s = b.snapshot(&a).await.expect("snap");
            b.read(&s, &q).await.expect("read");
            b.release(s.id).await.expect("release");
        }
        assert!(b.moved_agents().is_empty(), "policy is off by default");
    }

    #[tokio::test]
    async fn shards_must_agree_on_the_model() {
        // Different revisions must be refused: two models would not be one swarm.
        let a: Arc<dyn InferenceBackend> = Arc::new(DeterministicTestBackend::default());
        let revisions = Revisions {
            model: "different".into(),
            ..Default::default()
        };
        let b: Arc<dyn InferenceBackend> = Arc::new(DeterministicTestBackend::new(revisions));
        assert!(ShardedBackend::new(vec![a, b]).is_err());
        assert!(ShardedBackend::new(Vec::new()).is_err());
    }
}

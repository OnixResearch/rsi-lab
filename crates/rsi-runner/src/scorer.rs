//! Pure-Rust Policy Scorer, `ResidualHead` + opt-in `#163` associative residual evaluation,
//! and `rsi_sim::SelfRolloutEngine` adapter for pure-binary self-rollouts (`0` `rules_choice`,
//! `0` `plan_exec_weights_used`, `0` `teacher_calls`, `0` `optimizer_updates`).

use crate::backend::{BackendStateSnapshot, ScoringBackend};
use anyhow::{Result, bail};
use rsi_compiler::{
    DeltaRuleAssociativeConfig, DeltaRuleAssociativeState, ResidualHead, ResidualRoutingMode,
    context_route_for_mode,
};
use rsi_sim::binary_verifier::{
    RolloutEngineError, SelfRolloutEngine, SelfRolloutJob, SelfRolloutJobOutcome,
};
use rsi_sim::rules::{CandidateAction, DecisionPacket, tie_break};
use rsi_sim::scenarios::single_agent;
use rsi_sim::texts::render_candidate;
use rsi_sim::world::{
    EpisodeOutcome, Pending, PendingKind, PolicyMode, World, WorldConfig, WorldSnapshot,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use swarm_core::scenario::Scenario;

/// Build the `context_route`-compatible view dict matching Python `sim/policy.py::context_view`.
///
/// NOTE: `agent.role` is a human-readable specialist/lead role description (e.g. `"coordinator"`,
/// `"navigation specialist"`), NOT the protocol `actor` (`"worker"` vs `"coordinator"`). In Python
/// `sim/policy.py:622`, simulator agents default to `actor = "worker"` unless explicitly overridden
/// by an agent-level `actor` field. In solo worlds (`world.agents.len() <= 1`), `peers` is empty,
/// so `context_route` always returns `None` (`solo_drift == 0.0`).
pub fn build_context_view_from_world(world: &World, agent_id: &str) -> Value {
    let self_desc = world.agents.get(agent_id).map(|me| {
        json!({
            "agent": me.id,
            "role": me.role,
            "responsibilities": me.responsibilities,
            "holdings": me.holdings,
        })
    });
    let peers: Vec<Value> = world
        .agents
        .iter()
        .filter(|(id, _)| id.as_str() != agent_id)
        .map(|(_, other)| {
            json!({
                "agent": other.id,
                "role": other.role,
                "responsibilities": other.responsibilities,
                "holdings": other.holdings,
            })
        })
        .collect();
    json!({
        "agent": agent_id,
        "actor": "worker",
        "self": self_desc,
        "peers": peers,
    })
}

/// Detailed result of scoring one decision step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionScoringResult {
    pub features: Vec<f32>,
    pub z0: Vec<f32>,
    pub z_final: Vec<f32>,
    pub candidate_vectors: Vec<Vec<f32>>,
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
    pub chosen: usize,
    pub route: Option<String>,
    pub associative_applied: bool,
}

/// Captured decision record compatible with `all-decisions.json` and `rsi-compiler`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapturedDecision {
    pub key: String,
    pub episode_uid: String,
    pub condition: String,
    pub split: String,
    pub team_size: usize,
    pub agent: String,
    pub actor: String,
    pub view: Value,
    pub packet: Value,
    pub route: Option<String>,
    pub step_index: usize,
    pub offset: u64,
    pub t_ms: u64,
    pub chosen: usize,
    pub chosen_kind: String,
    pub candidates: Vec<Value>,
    pub candidate_kinds: Vec<String>,
    pub candidate_texts: Vec<String>,
    pub vectors: Vec<Vec<f32>>,
    pub candidate_vectors: Vec<Vec<f32>>,
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
    pub z0: Vec<f32>,
    pub z_final: Vec<f32>,
    pub input_feature_key: String,
    pub episode_all_correct: bool,
    pub episode_success: bool,
    pub outcome_ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binary_outcome: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binary_verifier: Option<Value>,
}

/// Episode execution report row matching `parent-train.json` / `candidate-{slot}-train.json` / `cohort-{i}/{arm}.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyEpisodeReport {
    pub uid: String,
    pub seed: u64,
    pub category: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subregime: Option<String>,
    pub agents: usize,
    pub success: bool,
    pub all_correct: bool,
    pub time_ms: u64,
    pub steps: u64,
    pub messages: u64,
    pub bytes: u64,
    pub timed_out: bool,
    pub budget_exhausted: bool,
    pub event_cap_hit: bool,
    pub choices: Vec<usize>,
    pub choice_kinds: Vec<String>,
}

/// High-level policy scorer composing [`ScoringBackend`], optional [`ResidualHead`] (`1 <= rank <= 64`),
/// and default-off opt-in `#163` FP32 delta-rule associative residual (`enabled = false` by default).
pub struct PolicyScorer<B: ScoringBackend> {
    pub backend: B,
    pub residual: Option<ResidualHead>,
    pub associative_cfg: DeltaRuleAssociativeConfig,
    associative_states: HashMap<String, DeltaRuleAssociativeState>,
    pub teacher_calls: u64,
    pub optimizer_updates: u64,
    pub rules_choice_calls: u64,
    pub plan_exec_weights_used: u64,
}

/// Snapshot bundle captured at a decision point for frozen-state pure-binary branch rollouts.
#[derive(Debug, Clone)]
pub struct CapturedBranchSnapshot {
    pub key: String,
    pub world_snap: WorldSnapshot,
    pub dd: rsi_sim::world::DecisionDone,
    pub backend_states: BTreeMap<String, BackendStateSnapshot>,
    pub associative_states: BTreeMap<String, DeltaRuleAssociativeState>,
}

/// Return payload from [`PolicyScorer::run_episode`].
pub type EpisodeRunOutput = (
    PolicyEpisodeReport,
    EpisodeOutcome,
    Vec<CapturedDecision>,
    Vec<CapturedBranchSnapshot>,
    BTreeMap<String, Vec<f32>>,
);

impl<B: ScoringBackend> PolicyScorer<B> {
    pub fn new(
        backend: B,
        residual: Option<ResidualHead>,
        associative_cfg: Option<DeltaRuleAssociativeConfig>,
    ) -> Result<Self> {
        let cfg = associative_cfg.unwrap_or_default();
        cfg.validate()?;
        Ok(Self {
            backend,
            residual,
            associative_cfg: cfg,
            associative_states: HashMap::new(),
            teacher_calls: 0,
            optimizer_updates: 0,
            rules_choice_calls: 0,
            plan_exec_weights_used: 0,
        })
    }

    pub fn clear_episode_state(&mut self) {
        self.backend.clear_states();
        self.associative_states.clear();
    }

    /// Snapshot both recurrent backend state and associative state for non-mutating branch rollouts.
    pub fn snapshot_agent(
        &self,
        agent_key: &str,
    ) -> Result<(BackendStateSnapshot, Option<DeltaRuleAssociativeState>)> {
        let bsnap = self.backend.snapshot_state(agent_key)?;
        let asnap = self.associative_states.get(agent_key).cloned();
        Ok((bsnap, asnap))
    }

    /// Restore recurrent backend state and associative state from a frozen snapshot.
    pub fn restore_agent(
        &mut self,
        agent_key: &str,
        bsnap: &BackendStateSnapshot,
        asnap: Option<&DeltaRuleAssociativeState>,
    ) -> Result<()> {
        self.backend.restore_state(agent_key, bsnap)?;
        if let Some(st) = asnap {
            self.associative_states
                .insert(agent_key.to_string(), st.clone());
        } else {
            self.associative_states.remove(agent_key);
        }
        Ok(())
    }

    /// Score candidate actions for one decision using exact `rsi_compiler::context_route(view, packet)`.
    ///
    /// - When `view` has empty `peers` (solo) or `context_route` returns `None`, `ResidualHead` and
    ///   associative updates are skipped so `z_final == z0` identically (`solo_drift == 0.0`)!
    /// - When `#163` associative residual is enabled, `commit_associative = false` performs a strictly
    ///   frozen snapshot read (no mutation of `associative_states`) — mandatory for branch rollouts!
    #[allow(clippy::too_many_arguments)]
    pub fn score_candidates(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
        view: Option<&Value>,
        packet: &DecisionPacket,
        candidates: &[CandidateAction],
        commit_associative: bool,
    ) -> Result<DecisionScoringResult> {
        if candidates.is_empty() {
            bail!("score_candidates called with empty candidate list");
        }
        let packet_val = serde_json::to_value(packet)?;
        let routing_mode = self
            .residual
            .as_ref()
            .map_or(ResidualRoutingMode::RoleOnly, |r| r.routing_mode);
        let route_opt = context_route_for_mode(view, &packet_val, routing_mode);
        let features = self
            .backend
            .read_packet_features(agent_key, decision_key, packet)?;
        let z0 = self.backend.project_features(&features)?;

        let mut associative_applied = false;
        let z_final = if let Some(ref res_head) = self.residual {
            if res_head.surprise_sidecar.enabled {
                bail!(
                    "PolicyScorer refuses surprise_sidecar.enabled=true in live rollouts \
                     (opt-in #181 sidecar is TRAIN-diagnostic only via ResidualHead::forward_with_surprise_sidecar_f32)"
                );
            }
            if route_opt.is_none() {
                // Structural solo invariance: never touch solo representations.
                z0.clone()
            } else if self.associative_cfg.enabled || res_head.associative_residual.enabled {
                let dim = self.backend.dim();
                if !self.associative_states.contains_key(agent_key) {
                    self.associative_states.insert(
                        agent_key.to_string(),
                        DeltaRuleAssociativeState::zeros(dim, dim)?,
                    );
                }
                let assoc = self.associative_states.get_mut(agent_key).unwrap();
                associative_applied = true;
                if res_head.associative_residual.enabled {
                    res_head.forward_with_associative_f32(
                        &z0,
                        route_opt.as_deref(),
                        Some(assoc),
                        None,
                        commit_associative,
                    )?
                } else {
                    let mut h_copy = res_head.clone();
                    h_copy.associative_residual = self.associative_cfg.clone();
                    h_copy.forward_with_associative_f32(
                        &z0,
                        route_opt.as_deref(),
                        Some(assoc),
                        None,
                        commit_associative,
                    )?
                }
            } else {
                res_head.forward_f32(&z0, route_opt.as_deref())?
            }
        } else if self.associative_cfg.enabled && route_opt.is_some() {
            let dim = self.backend.dim();
            if !self.associative_states.contains_key(agent_key) {
                self.associative_states.insert(
                    agent_key.to_string(),
                    DeltaRuleAssociativeState::zeros(dim, dim)?,
                );
            }
            let assoc = self.associative_states.get_mut(agent_key).unwrap();
            let delta = assoc.read_snapshot(&z0, self.associative_cfg.normalize_keys)?;
            associative_applied = true;
            let mut z = vec![0.0_f32; dim];
            for i in 0..dim {
                z[i] = z0[i] + self.associative_cfg.alpha * delta[i];
            }
            crate::backend::l2_normalize_in_place(&mut z);
            if commit_associative {
                assoc.commit_update(
                    &z0,
                    &z,
                    self.associative_cfg.gamma,
                    self.associative_cfg.normalize_keys,
                )?;
            }
            z
        } else {
            z0.clone()
        };

        let cand_texts: Vec<String> = candidates
            .iter()
            .map(|c| render_candidate("prose_v1", c).map_err(|e| anyhow::anyhow!("{e}")))
            .collect::<Result<Vec<_>>>()?;
        let candidate_vectors = self.backend.encode_texts(&cand_texts)?;
        let scale = self.backend.logit_scale();

        let mut logits = Vec::with_capacity(candidates.len());
        for v in &candidate_vectors {
            let dot: f64 = z_final
                .iter()
                .zip(v.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            logits.push((scale as f64 * dot) as f32);
        }

        let probs = softmax_f32(&logits);
        let chosen = select_argmax_with_tie_break(&logits, candidates);

        Ok(DecisionScoringResult {
            features,
            z0,
            z_final,
            candidate_vectors,
            logits,
            probs,
            chosen,
            route: route_opt,
            associative_applied,
        })
    }

    /// Run a single scenario (`multi` or `solo`) under `PolicyMode::External`, optionally capturing
    /// every decision and frozen world+backend snapshots for pure-binary self-rollout verification.
    #[allow(clippy::too_many_arguments)]
    pub fn run_episode(
        &mut self,
        uid: &str,
        seed: u64,
        category: &str,
        subregime: Option<&str>,
        scenario: &Scenario,
        condition: &str,
        split: &str,
        world_cfg: WorldConfig,
        capture_decisions: bool,
        capture_snapshots: bool,
    ) -> Result<EpisodeRunOutput> {
        self.clear_episode_state();
        let eff_scenario = if condition == "solo" {
            single_agent(scenario)
        } else {
            scenario.clone()
        };
        let team_size = eff_scenario.agents.len();

        let mut cfg = world_cfg;
        cfg.policy = PolicyMode::External;
        cfg.seed = seed;
        let use_streams = self.backend.needs_event_streams();
        if use_streams {
            cfg.record = true;
        }
        let mut world = World::new(&eff_scenario, cfg)
            .map_err(|e| anyhow::anyhow!("World::new failed for {uid}: {e}"))?;
        world.start();

        let mut choices = Vec::new();
        let mut choice_kinds = Vec::new();
        let mut captured = Vec::new();
        let mut snapshots = Vec::new();
        let mut features_map = BTreeMap::new();
        let mut step_idx = 0usize;
        let max_pendings = 1024usize;

        for _ in 0..max_pendings {
            let Some(pending) = world
                .run_until_pending()
                .map_err(|e| anyhow::anyhow!("World::run_until_pending failed: {e}"))?
            else {
                break;
            };
            match pending.kind {
                PendingKind::Decision => {
                    let agent_key = format!("{uid}:{condition}:{}", pending.agent);
                    if use_streams {
                        if let Some(stream) =
                            world.streams.as_ref().and_then(|m| m.get(&pending.agent))
                        {
                            self.backend.ingest_stream_events(
                                &agent_key,
                                stream,
                                pending.offset as usize,
                            )?;
                        }
                    } else {
                        let ingest_summary = format!(
                            "agent={} task={} offset={} t={} facts={}",
                            pending.agent,
                            pending.task,
                            pending.offset,
                            pending.t_ms,
                            pending.packet.facts.len()
                        );
                        self.backend
                            .ingest_state_text(&agent_key, &ingest_summary)?;
                    }

                    let dec_key = format!("{uid}/{condition}/{}/{}", pending.agent, step_idx);
                    let view = build_context_view_from_world(&world, &pending.agent);
                    let actor = view["actor"].as_str().unwrap_or("worker").to_string();

                    if capture_snapshots && condition == "multi" {
                        let snap = if use_streams {
                            world.full_snapshot()
                        } else {
                            world.light_snapshot()
                        };
                        let dd = rsi_sim::world::DecisionDone {
                            agent: pending.agent.clone(),
                            task: pending.task.clone(),
                            material: pending.epoch,
                            snapshot: pending.offset,
                            packet: pending.packet.clone(),
                            cands: pending.candidates.clone(),
                            chosen: None,
                            t_ms: pending.t_ms,
                            comm_requests: None,
                            learned: None,
                        };
                        let mut backend_states = BTreeMap::new();
                        let mut assoc_states = BTreeMap::new();
                        for ag_id in world.agents.keys() {
                            let ak = format!("{uid}:{condition}:{ag_id}");
                            let (bs, as_opt) = self.snapshot_agent(&ak)?;
                            backend_states.insert(ag_id.clone(), bs);
                            if let Some(ast) = as_opt {
                                assoc_states.insert(ag_id.clone(), ast);
                            }
                        }
                        snapshots.push(CapturedBranchSnapshot {
                            key: dec_key.clone(),
                            world_snap: snap,
                            dd,
                            backend_states,
                            associative_states: assoc_states,
                        });
                    }

                    let score = self.score_candidates(
                        &agent_key,
                        Some(&dec_key),
                        Some(&view),
                        &pending.packet,
                        &pending.candidates,
                        true,
                    )?;
                    let chosen = score.chosen;
                    let chosen_kind = pending.candidates[chosen].kind.clone();
                    choices.push(chosen);
                    choice_kinds.push(chosen_kind.clone());

                    if capture_decisions {
                        let cand_texts: Vec<String> = pending
                            .candidates
                            .iter()
                            .map(|c| {
                                render_candidate("prose_v1", c).map_err(|e| anyhow::anyhow!("{e}"))
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let cand_kinds: Vec<String> =
                            pending.candidates.iter().map(|c| c.kind.clone()).collect();
                        let cand_objs: Vec<Value> = pending
                            .candidates
                            .iter()
                            .map(|c| {
                                json!({
                                    "kind": c.kind,
                                    "description": c.description,
                                    "args": c.args,
                                })
                            })
                            .collect();
                        let packet_val = serde_json::to_value(&pending.packet)?;
                        features_map.insert(dec_key.clone(), score.features.clone());
                        captured.push(CapturedDecision {
                            key: dec_key.clone(),
                            episode_uid: uid.to_string(),
                            condition: condition.to_string(),
                            split: split.to_string(),
                            team_size,
                            agent: pending.agent.clone(),
                            actor,
                            view,
                            packet: packet_val,
                            route: score.route,
                            step_index: step_idx,
                            offset: pending.offset,
                            t_ms: pending.t_ms,
                            chosen,
                            chosen_kind,
                            candidates: cand_objs,
                            candidate_kinds: cand_kinds,
                            candidate_texts: cand_texts,
                            vectors: score.candidate_vectors.clone(),
                            candidate_vectors: score.candidate_vectors,
                            logits: score.logits,
                            probs: score.probs,
                            z0: score.z0,
                            z_final: score.z_final,
                            input_feature_key: dec_key,
                            episode_all_correct: false,
                            episode_success: false,
                            outcome_ok: false,
                            binary_outcome: None,
                            binary_verifier: None,
                        });
                    }

                    world
                        .resolve_decision(&pending, chosen)
                        .map_err(|e| anyhow::anyhow!("resolve_decision failed: {e}"))?;
                    step_idx += 1;
                }
                PendingKind::Comm => {
                    let raw = world
                        .rules_comm(&pending)
                        .map_err(|e| anyhow::anyhow!("rules_comm failed: {e}"))?;
                    world
                        .resolve_comm(&pending, raw)
                        .map_err(|e| anyhow::anyhow!("resolve_comm failed: {e}"))?;
                }
            }
        }

        let outcome = world.outcome();
        let ok = outcome.all_correct;
        for dec in &mut captured {
            dec.episode_all_correct = ok;
            dec.episode_success = ok;
            dec.outcome_ok = ok;
        }
        let report = PolicyEpisodeReport {
            uid: uid.to_string(),
            seed,
            category: category.to_string(),
            subregime: subregime.map(str::to_string),
            agents: eff_scenario.agents.len(),
            success: ok,
            all_correct: ok,
            time_ms: outcome.time_ms,
            steps: outcome.steps,
            messages: outcome.messages,
            bytes: outcome.bytes,
            timed_out: outcome.timed_out,
            budget_exhausted: outcome.budget_exhausted,
            event_cap_hit: outcome.event_cap_hit,
            choices,
            choice_kinds,
        };
        Ok((report, outcome, captured, snapshots, features_map))
    }
}

/// Adapter implementing [`rsi_sim::SelfRolloutEngine`] on top of [`PolicyScorer`].
///
/// Guarantees:
/// - Seeds each branch's agent recurrent + associative state from frozen parent-episode snapshots
///   captured at the branch point (never blank state).
/// - `commit_associative = false` (frozen snapshot reads during branch rollouts!)
/// - `rules_choice_calls == 0`
/// - `plan_exec_weights_used == 0`
/// - `teacher_calls == 0`
/// - `optimizer_updates == 0`
pub struct RolloutScoringAdapter<'a, B: ScoringBackend> {
    pub scorer: &'a mut PolicyScorer<B>,
    pub max_pendings: usize,
    pub rollouts_executed: usize,
    branch_backend_snaps: BTreeMap<String, BTreeMap<String, BackendStateSnapshot>>,
    branch_assoc_snaps: BTreeMap<String, BTreeMap<String, DeltaRuleAssociativeState>>,
}

impl<'a, B: ScoringBackend> RolloutScoringAdapter<'a, B> {
    pub fn new(scorer: &'a mut PolicyScorer<B>, max_pendings: usize) -> Self {
        Self {
            scorer,
            max_pendings: max_pendings.max(32),
            rollouts_executed: 0,
            branch_backend_snaps: BTreeMap::new(),
            branch_assoc_snaps: BTreeMap::new(),
        }
    }

    pub fn register_branch_snapshot(&mut self, snap: &CapturedBranchSnapshot) {
        self.branch_backend_snaps
            .insert(snap.key.clone(), snap.backend_states.clone());
        self.branch_assoc_snaps
            .insert(snap.key.clone(), snap.associative_states.clone());
    }

    fn run_single_job(
        &mut self,
        job: SelfRolloutJob,
    ) -> std::result::Result<SelfRolloutJobOutcome, RolloutEngineError> {
        self.scorer.clear_episode_state();
        let res = self.run_single_job_inner(job);
        self.scorer.clear_episode_state();
        res
    }

    fn run_single_job_inner(
        &mut self,
        mut job: SelfRolloutJob,
    ) -> std::result::Result<SelfRolloutJobOutcome, RolloutEngineError> {
        let mut steps = 0usize;
        // Seed branch agent states from frozen parent-episode snapshot at `dec_key` (never blank!).
        let dec_prefix = job
            .key
            .rsplit_once("/c")
            .map(|(p, _)| p)
            .unwrap_or(job.key.as_str());
        if let Some(bs_map) = self.branch_backend_snaps.get(dec_prefix) {
            let as_map = self.branch_assoc_snaps.get(dec_prefix);
            for (ag_id, bsnap) in bs_map {
                let agent_key = format!("branch:{}:{}", job.key, ag_id);
                let asnap = as_map.and_then(|m| m.get(ag_id));
                self.scorer
                    .restore_agent(&agent_key, bsnap, asnap)
                    .map_err(|e| RolloutEngineError::Other(e.to_string()))?;
            }
        }

        loop {
            if steps >= self.max_pendings {
                return Err(RolloutEngineError::PendingCap(format!(
                    "branch {} exceeded more than {} pendings",
                    job.key, self.max_pendings
                )));
            }
            let pending_opt: Option<Pending> = job
                .world
                .run_until_pending()
                .map_err(RolloutEngineError::from_message)?;
            let Some(pending) = pending_opt else {
                break;
            };
            steps += 1;
            match pending.kind {
                PendingKind::Decision => {
                    let agent_key = format!("branch:{}:{}", job.key, pending.agent);
                    if self.scorer.backend.needs_event_streams() {
                        if let Some(stream) = job
                            .world
                            .streams
                            .as_ref()
                            .and_then(|m| m.get(&pending.agent))
                        {
                            self.scorer
                                .backend
                                .ingest_stream_events(&agent_key, stream, pending.offset as usize)
                                .map_err(|e| RolloutEngineError::Other(e.to_string()))?;
                        }
                    } else {
                        let ingest_text = format!(
                            "branch agent={} task={} offset={} t={}",
                            pending.agent, pending.task, pending.offset, pending.t_ms
                        );
                        self.scorer
                            .backend
                            .ingest_state_text(&agent_key, &ingest_text)
                            .map_err(|e| RolloutEngineError::Other(e.to_string()))?;
                    }
                    let view = build_context_view_from_world(&job.world, &pending.agent);
                    // Frozen snapshot read: commit_associative = false!
                    let score = self
                        .scorer
                        .score_candidates(
                            &agent_key,
                            None,
                            Some(&view),
                            &pending.packet,
                            &pending.candidates,
                            false,
                        )
                        .map_err(|e| RolloutEngineError::Other(e.to_string()))?;
                    job.world
                        .resolve_decision(&pending, score.chosen)
                        .map_err(RolloutEngineError::from_message)?;
                }
                PendingKind::Comm => {
                    let raw = job
                        .world
                        .rules_comm(&pending)
                        .map_err(RolloutEngineError::from_message)?;
                    job.world
                        .resolve_comm(&pending, raw)
                        .map_err(RolloutEngineError::from_message)?;
                }
            }
        }
        self.rollouts_executed += 1;
        Ok(SelfRolloutJobOutcome {
            outcome: job.world.outcome(),
        })
    }
}

impl<'a, B: ScoringBackend> SelfRolloutEngine for RolloutScoringAdapter<'a, B> {
    fn run_batch(
        &mut self,
        jobs: Vec<SelfRolloutJob>,
        _seed: u64,
    ) -> std::result::Result<Vec<SelfRolloutJobOutcome>, RolloutEngineError> {
        let mut outcomes = Vec::with_capacity(jobs.len());
        for job in jobs {
            outcomes.push(self.run_single_job(job)?);
        }
        Ok(outcomes)
    }
}

/// Numerically stable softmax in `f32`.
pub fn softmax_f32(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f64> = logits.iter().map(|&x| ((x - max_l) as f64).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-18);
    for e in &mut exps {
        *e /= sum;
    }
    exps.into_iter().map(|e| e as f32).collect()
}

/// Deterministic argmax matching Python/Rust tie-breaking on equal logits (`rsi_sim::rules::tie_break`).
pub fn select_argmax_with_tie_break(logits: &[f32], candidates: &[CandidateAction]) -> usize {
    let mut best_idx = 0usize;
    for i in 1..logits.len() {
        let li = logits[i];
        let lb = logits[best_idx];
        if li > lb || (li == lb && tie_break(&candidates[i]) < tie_break(&candidates[best_idx])) {
            best_idx = i;
        }
    }
    best_idx
}

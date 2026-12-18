//! Pure binary environment-verifier rollouts (`all_correct in {0, 1}` ONLY),
//! mirroring `sim/binary_verifier.py`.
//!
//! Strictly enforces zero oracle contamination:
//! - ZERO `rules_choice` calls (never imported or referenced in this module)
//! - ZERO `plan_exec.py` dense weights or `_neutral` peer continuation
//! - ZERO LLM / teacher calls (`teacher_calls = 0`)
//! - ZERO gradient updates (`optimizer_updates = 0`)

use crate::policy::CommMode;
use crate::py_random::PyRandom;
use crate::world::{DecisionDone, EpisodeOutcome, PendingKind, PolicyMode, World, WorldSnapshot};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Deterministic 64-bit unsigned integer seed derived from arbitrary string parts,
/// matching `sim/binary_verifier.py::deterministic_rollout_seed`.
pub fn deterministic_rollout_seed(parts: &[&str]) -> u64 {
    let joined = parts.join("|");
    let h = Sha256::digest(joined.as_bytes());
    u64::from_le_bytes(h[..8].try_into().unwrap())
}

/// Continue a branched `World` with uniform-random legal decisions -> binary `all_correct`.
///
/// Uses ONLY `PyRandom::from_u64(seed).randrange(0, p.candidates.len())` for agent decisions
/// and `w.rules_comm(&p)` for fixed runtime transport/comm protocol.
/// Never invokes `rules_choice`, `plan_exec`, or any neural forward pass.
pub fn rollout_random_binary(
    snap: &WorldSnapshot,
    dd: &DecisionDone,
    cand_idx: usize,
    seed: u64,
    max_steps: usize,
) -> Result<bool, String> {
    let mut w = snap.restore();
    w.policy = PolicyMode::External;
    w.commit_decision(&dd.agent, dd, &dd.cands[cand_idx]);
    let mut rng = PyRandom::from_u64(seed);
    let mut steps = 1usize;
    while steps < max_steps {
        let Some(p) = w.run_until_pending()? else {
            break;
        };
        if p.kind != PendingKind::Decision {
            let scores = w.rules_comm(&p)?;
            w.resolve_comm(&p, scores)?;
            continue;
        }
        let choice = rng.randrange(0, p.candidates.len());
        w.resolve_decision(&p, choice)?;
        steps += 1;
    }
    Ok(w.all_roots_correct())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinaryMcResult {
    pub mode: String,
    pub chosen: usize,
    pub m_rollouts: usize,
    pub mc_passes: Vec<Vec<u8>>,
    pub mc_rate: Vec<f64>,
    pub rollouts: usize,
    pub rules_choice_calls: usize,
    pub plan_exec_weights_used: usize,
    pub teacher_calls: usize,
    pub optimizer_updates: usize,
}

/// Exact mirror of `sim/binary_verifier.py::evaluate_binary_mc_candidates`.
pub fn evaluate_binary_mc_candidates<F>(
    snap: &WorldSnapshot,
    dd: &DecisionDone,
    chosen: usize,
    seed_key: &str,
    m_rollouts: usize,
    max_steps: usize,
    mut seed_fn: Option<F>,
) -> Result<BinaryMcResult, String>
where
    F: FnMut(usize, usize) -> u64,
{
    if m_rollouts < 1 {
        return Err(format!("m_rollouts must be >= 1, got {m_rollouts}"));
    }
    let k = dd.cands.len();
    if chosen >= k {
        return Err(format!(
            "chosen index {chosen} out of range for {k} candidates"
        ));
    }

    let mut passes_by_cand = Vec::with_capacity(k);
    let mut rates = Vec::with_capacity(k);
    let mut total_rollouts = 0usize;

    for ci in 0..k {
        let mut cand_passes = Vec::with_capacity(m_rollouts);
        let mut passed = 0usize;
        for m in 0..m_rollouts {
            let sd = match &mut seed_fn {
                Some(f) => f(ci, m),
                None => {
                    let ci_s = ci.to_string();
                    let m_s = m.to_string();
                    deterministic_rollout_seed(&["binary_mc", seed_key, &ci_s, &m_s])
                }
            };
            let ok = u8::from(rollout_random_binary(snap, dd, ci, sd, max_steps)?);
            passed += usize::from(ok);
            cand_passes.push(ok);
            total_rollouts += 1;
        }
        passes_by_cand.push(cand_passes);
        rates.push((passed as f64) / (m_rollouts as f64));
    }

    Ok(BinaryMcResult {
        mode: "mc_random".to_string(),
        chosen,
        m_rollouts,
        mc_passes: passes_by_cand,
        mc_rate: rates,
        rollouts: total_rollouts,
        rules_choice_calls: 0,
        plan_exec_weights_used: 0,
        teacher_calls: 0,
        optimizer_updates: 0,
    })
}

/// Convenience wrapper without custom `seed_fn` (uses `deterministic_rollout_seed`).
pub fn evaluate_binary_mc_candidates_default(
    snap: &WorldSnapshot,
    dd: &DecisionDone,
    chosen: usize,
    seed_key: &str,
    m_rollouts: usize,
    max_steps: usize,
) -> Result<BinaryMcResult, String> {
    evaluate_binary_mc_candidates::<fn(usize, usize) -> u64>(
        snap, dd, chosen, seed_key, m_rollouts, max_steps, None,
    )
}

// ---------------------------------------------------------------------------- self-rollout binary verifier
#[derive(Debug, Clone)]
pub struct SelfRolloutJob {
    pub key: String,
    pub comm: CommMode,
    pub world: World,
}

#[derive(Debug, Clone)]
pub struct SelfRolloutJobOutcome {
    pub outcome: EpisodeOutcome,
}

#[derive(Debug, Clone)]
pub enum RolloutEngineError {
    PendingCap(String),
    Other(String),
}

impl std::fmt::Display for RolloutEngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PendingCap(m) | Self::Other(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for RolloutEngineError {}

impl RolloutEngineError {
    pub fn from_message(msg: String) -> Self {
        if msg.contains("more than") && msg.contains("pendings") {
            Self::PendingCap(msg)
        } else {
            Self::Other(msg)
        }
    }

    pub fn is_pending_cap(&self) -> bool {
        matches!(self, Self::PendingCap(_))
    }
}

/// Engine trait mirroring `engine.run(bjobs, seed)` in `sim/binary_verifier.py`.
/// Callers plug in their own parent policy forward-pass rollout runner (ZERO `rules_choice`).
pub trait SelfRolloutEngine {
    fn run_batch(
        &mut self,
        jobs: Vec<SelfRolloutJob>,
        seed: u64,
    ) -> Result<Vec<SelfRolloutJobOutcome>, RolloutEngineError>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinarySelfRolloutResult {
    pub mode: String,
    pub continuation_policy: String,
    pub peer_policy: String,
    pub comm_policy: String,
    pub chosen: usize,
    pub m_rollouts: usize,
    pub self_rollout_pass: Vec<u8>,
    pub rollouts: usize,
    pub branch_pending_caps: usize,
    pub rules_choice_calls: usize,
    pub plan_exec_weights_used: usize,
    pub teacher_calls: usize,
    pub optimizer_updates: usize,
}

fn make_self_rollout_job(
    snap: &WorldSnapshot,
    dd: &DecisionDone,
    ci: usize,
    key_prefix: &str,
    comm: CommMode,
) -> SelfRolloutJob {
    let mut w_br = snap.restore();
    w_br.policy = PolicyMode::External;
    w_br.commit_decision(&dd.agent, dd, &dd.cands[ci]);
    SelfRolloutJob {
        key: format!("{key_prefix}/c{ci}"),
        comm,
        world: w_br,
    }
}

fn format_self_rollout_result(
    comm: CommMode,
    chosen: usize,
    sr_pass: Vec<u8>,
    rollouts: usize,
    branch_pending_caps: usize,
) -> BinarySelfRolloutResult {
    BinarySelfRolloutResult {
        mode: "self_rollout".to_string(),
        continuation_policy: "learner_self_rollout".to_string(),
        peer_policy: "learner_checkpoint".to_string(),
        comm_policy: comm.as_str().to_string(),
        chosen,
        m_rollouts: 1,
        self_rollout_pass: sr_pass,
        rollouts,
        branch_pending_caps,
        rules_choice_calls: 0,
        plan_exec_weights_used: 0,
        teacher_calls: 0,
        optimizer_updates: 0,
    }
}

/// Exact mirror of `sim/binary_verifier.py::evaluate_binary_self_rollout_candidates`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_binary_self_rollout_candidates<E: SelfRolloutEngine>(
    snap: &WorldSnapshot,
    dd: &DecisionDone,
    chosen: usize,
    engine: &mut E,
    seed: u64,
    key_prefix: &str,
    comm: CommMode,
    batched: bool,
) -> Result<BinarySelfRolloutResult, String> {
    let k = dd.cands.len();
    if chosen >= k {
        return Err(format!(
            "chosen index {chosen} out of range for {k} candidates"
        ));
    }
    let mut sr_pass = vec![0u8; k];
    let alt_indices: Vec<usize> = (0..k).filter(|&ci| ci != chosen).collect();
    if alt_indices.is_empty() {
        return Ok(format_self_rollout_result(comm, chosen, sr_pass, 0, 0));
    }

    if batched && alt_indices.len() > 1 {
        let bjobs: Vec<SelfRolloutJob> = alt_indices
            .iter()
            .map(|&ci| make_self_rollout_job(snap, dd, ci, key_prefix, comm))
            .collect();
        let n_jobs = bjobs.len();
        match engine.run_batch(bjobs, seed) {
            Ok(bres_list) => {
                if bres_list.len() != n_jobs {
                    return Err(format!(
                        "engine.run_batch returned {} results for {n_jobs} branch jobs",
                        bres_list.len()
                    ));
                }
                for (&ci, bres) in alt_indices.iter().zip(bres_list.iter()) {
                    sr_pass[ci] = u8::from(bres.outcome.all_correct);
                }
                return Ok(format_self_rollout_result(
                    comm,
                    chosen,
                    sr_pass,
                    alt_indices.len(),
                    0,
                ));
            }
            Err(err) if err.is_pending_cap() => {
                // Fall back to isolated per-candidate execution below.
            }
            Err(err) => return Err(err.to_string()),
        }
    }

    let mut rollouts = 0usize;
    let mut branch_pending_caps = 0usize;
    for ci in alt_indices {
        let bjob = make_self_rollout_job(snap, dd, ci, key_prefix, comm);
        match engine.run_batch(vec![bjob], seed) {
            Ok(bres_list) => {
                if bres_list.len() != 1 {
                    return Err(format!(
                        "engine.run_batch returned {} results for 1 branch job",
                        bres_list.len()
                    ));
                }
                sr_pass[ci] = u8::from(bres_list[0].outcome.all_correct);
            }
            Err(err) if err.is_pending_cap() => {
                sr_pass[ci] = 0;
                branch_pending_caps += 1;
            }
            Err(err) => return Err(err.to_string()),
        }
        rollouts += 1;
    }

    Ok(format_self_rollout_result(
        comm,
        chosen,
        sr_pass,
        rollouts,
        branch_pending_caps,
    ))
}

#[derive(Debug, Clone)]
pub struct SelfRolloutBatchItem {
    pub snap: WorldSnapshot,
    pub dd: DecisionDone,
    pub chosen: usize,
    pub key_prefix: Option<String>,
    pub seed: Option<u64>,
}

/// Exact mirror of `sim/binary_verifier.py::evaluate_binary_self_rollout_batch`.
pub fn evaluate_binary_self_rollout_batch<E: SelfRolloutEngine>(
    items: &[SelfRolloutBatchItem],
    engine: &mut E,
    default_seed: u64,
    comm: CommMode,
    max_branch_decs_per_ep: Option<usize>,
    batched: bool,
) -> Result<Vec<BinarySelfRolloutResult>, String> {
    let selected = match max_branch_decs_per_ep {
        Some(limit) => &items[..items.len().min(limit)],
        None => items,
    };
    if selected.is_empty() {
        return Ok(Vec::new());
    }
    if !batched {
        let mut out = Vec::with_capacity(selected.len());
        for (idx, it) in selected.iter().enumerate() {
            let prefix = it
                .key_prefix
                .clone()
                .unwrap_or_else(|| format!("sr/d{idx}"));
            let sd = it.seed.unwrap_or(default_seed);
            out.push(evaluate_binary_self_rollout_candidates(
                &it.snap, &it.dd, it.chosen, engine, sd, &prefix, comm, false,
            )?);
        }
        return Ok(out);
    }

    let mut seed_groups: Vec<(u64, Vec<usize>)> = Vec::new();
    let mut prepared: Vec<(u64, String, Vec<usize>)> = Vec::with_capacity(selected.len());
    for (idx, it) in selected.iter().enumerate() {
        let k = it.dd.cands.len();
        if it.chosen >= k {
            return Err(format!(
                "chosen index {} out of range for {k} candidates",
                it.chosen
            ));
        }
        let eff_seed = it.seed.unwrap_or(default_seed);
        let key_prefix = it
            .key_prefix
            .clone()
            .unwrap_or_else(|| format!("sr/d{idx}"));
        let alt_indices: Vec<usize> = (0..k).filter(|&ci| ci != it.chosen).collect();
        prepared.push((eff_seed, key_prefix, alt_indices));
        if let Some((_, group)) = seed_groups.iter_mut().find(|(s, _)| *s == eff_seed) {
            group.push(idx);
        } else {
            seed_groups.push((eff_seed, vec![idx]));
        }
    }

    let mut outputs: Vec<Option<BinarySelfRolloutResult>> = vec![None; selected.len()];
    for (eff_seed, group_indices) in seed_groups {
        let mut bjobs: Vec<SelfRolloutJob> = Vec::new();
        let mut job_map: Vec<(usize, usize)> = Vec::new();
        for &item_idx in &group_indices {
            let it = &selected[item_idx];
            let (_, ref key_prefix, ref alt_indices) = prepared[item_idx];
            if alt_indices.is_empty() {
                outputs[item_idx] = Some(format_self_rollout_result(
                    comm,
                    it.chosen,
                    vec![0u8; it.dd.cands.len()],
                    0,
                    0,
                ));
                continue;
            }
            for &ci in alt_indices {
                bjobs.push(make_self_rollout_job(
                    &it.snap, &it.dd, ci, key_prefix, comm,
                ));
                job_map.push((item_idx, ci));
            }
        }
        if bjobs.is_empty() {
            continue;
        }
        let n_jobs = bjobs.len();
        match engine.run_batch(bjobs, eff_seed) {
            Ok(bres_list) => {
                if bres_list.len() != n_jobs {
                    return Err(format!(
                        "engine.run_batch returned {} results for {n_jobs} batched branch jobs",
                        bres_list.len()
                    ));
                }
                let mut sr_by_item: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
                for &item_idx in &group_indices {
                    if outputs[item_idx].is_none() {
                        sr_by_item.insert(item_idx, vec![0u8; selected[item_idx].dd.cands.len()]);
                    }
                }
                for (&(item_idx, ci), bres) in job_map.iter().zip(bres_list.iter()) {
                    sr_by_item.get_mut(&item_idx).unwrap()[ci] = u8::from(bres.outcome.all_correct);
                }
                for (item_idx, sr_pass) in sr_by_item {
                    let it = &selected[item_idx];
                    let (_, _, ref alt_indices) = prepared[item_idx];
                    outputs[item_idx] = Some(format_self_rollout_result(
                        comm,
                        it.chosen,
                        sr_pass,
                        alt_indices.len(),
                        0,
                    ));
                }
            }
            Err(err) if err.is_pending_cap() => {
                for &item_idx in &group_indices {
                    if outputs[item_idx].is_some() {
                        continue;
                    }
                    let it = &selected[item_idx];
                    let (item_seed, ref key_prefix, _) = prepared[item_idx];
                    outputs[item_idx] = Some(evaluate_binary_self_rollout_candidates(
                        &it.snap, &it.dd, it.chosen, engine, item_seed, key_prefix, comm, true,
                    )?);
                }
            }
            Err(err) => return Err(err.to_string()),
        }
    }

    Ok(outputs.into_iter().flatten().collect())
}

//! Pure-Rust mirror of `sim/parity.py`:
//! - `evaluate_rules_reference_pool` (multi + solo with `rust_parity_defer`)
//! - `evaluate_constant_action_reference_pool` (`always_prefer_request`, multi + solo)
//! - `run_condition` (`swarm eval` condition runner)
//! - `compare_eval_record` and trace/message normalization helpers

use crate::policy::{CommMode, PayloadMode};
use crate::pool::PoolEntry;
use crate::rules::always_prefer_request_choice;
use crate::runtime::REQUEST_TIMEOUT_MS;
use crate::scenarios::{intervention_seed, single_agent};
use crate::world::{
    MemoryMode, MessageKindCount, PendingKind, PolicyMode, RunScenarioRecords, SentRecord, World,
    WorldConfig,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use swarm_core::scenario::{Action, Scenario};

pub const QUESTION_CHANGED: &str = "question changed; fact no longer needed";

pub const EVAL_FIELDS: &[&str] = &[
    "success",
    "tasks_correct",
    "messages",
    "bytes",
    "backend_calls",
    "events_ingested",
    "budget_used",
    "stale_decisions",
    "invalid_actions",
    "payload_items_sent",
    "payload_bytes_sent",
    "requests_unresolved",
    "intervention_dropped",
    "intervention_delayed",
    "intervention_reordered",
    "intervention_peer_down",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubregimeEvalStats {
    pub episodes: usize,
    pub multi_solved: usize,
    pub solo_solved: usize,
    pub multi_rate: f64,
    pub solo_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeEvalDetail {
    pub uid: String,
    pub seed: u64,
    pub category: String,
    pub subregime: Option<String>,
    pub agents: usize,
    pub multi: bool,
    pub solo: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RulesReferenceEval {
    pub episodes: usize,
    pub rust_parity_defer: bool,
    pub multi_solved: usize,
    pub multi_rate: Option<f64>,
    pub solo_solved: usize,
    pub solo_rate: Option<f64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub by_subregime: BTreeMap<String, SubregimeEvalStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub episodes_detail: Option<Vec<EpisodeEvalDetail>>,
}

/// Exact mirror of `sim/parity.py::evaluate_rules_reference_pool`.
pub fn evaluate_rules_reference_pool(
    entries: &[PoolEntry],
    rust_parity_defer: bool,
    return_episodes: bool,
) -> Result<RulesReferenceEval, String> {
    let mut multi_solved = 0usize;
    let mut solo_solved = 0usize;
    let mut by_sub: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    let mut details = if return_episodes {
        Some(Vec::with_capacity(entries.len()))
    } else {
        None
    };

    for entry in entries {
        let base_cfg = WorldConfig {
            policy: PolicyMode::Rules,
            comm: CommMode::Rules,
            payload: PayloadMode::Policy,
            interventions: entry.interventions.clone(),
            seed: entry.seed,
            record: false,
            rust_parity_defer,
            ..WorldConfig::default()
        }
        .with_knobs(&entry.knobs);

        let mut w_multi = World::new(&entry.scenario, base_cfg.clone())?;
        w_multi.start();
        w_multi.run()?;
        let m_ok = w_multi.outcome().all_correct;

        let solo_scn = single_agent(&entry.scenario);
        let mut w_solo = World::new(&solo_scn, base_cfg)?;
        w_solo.start();
        w_solo.run()?;
        let s_ok = w_solo.outcome().all_correct;

        if m_ok {
            multi_solved += 1;
        }
        if s_ok {
            solo_solved += 1;
        }
        if let Some(sub) = &entry.subregime
            && !sub.is_empty()
        {
            let slot = by_sub.entry(sub.clone()).or_insert((0, 0, 0));
            slot.0 += 1;
            if m_ok {
                slot.1 += 1;
            }
            if s_ok {
                slot.2 += 1;
            }
        }
        if let Some(det) = &mut details {
            det.push(EpisodeEvalDetail {
                uid: entry.uid.clone(),
                seed: entry.seed,
                category: entry.category.clone(),
                subregime: entry.subregime.clone(),
                agents: entry.scenario.agents.len(),
                multi: m_ok,
                solo: s_ok,
            });
        }
    }

    let n = entries.len();
    let by_subregime = by_sub
        .into_iter()
        .map(|(k, (eps, ms, ss))| {
            (
                k,
                SubregimeEvalStats {
                    episodes: eps,
                    multi_solved: ms,
                    solo_solved: ss,
                    multi_rate: (ms as f64) / (eps as f64),
                    solo_rate: (ss as f64) / (eps as f64),
                },
            )
        })
        .collect();

    Ok(RulesReferenceEval {
        episodes: n,
        rust_parity_defer,
        multi_solved,
        multi_rate: if n > 0 {
            Some((multi_solved as f64) / (n as f64))
        } else {
            None
        },
        solo_solved,
        solo_rate: if n > 0 {
            Some((solo_solved as f64) / (n as f64))
        } else {
            None
        },
        by_subregime,
        episodes_detail: details,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstantActionReferenceEval {
    pub mode: String,
    pub episodes: usize,
    pub rust_parity_defer: bool,
    pub multi_solved: usize,
    pub multi_rate: Option<f64>,
    pub solo_solved: usize,
    pub solo_rate: Option<f64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub by_subregime: BTreeMap<String, SubregimeEvalStats>,
}

/// Exact mirror of `sim/parity.py::evaluate_constant_action_reference_pool`.
pub fn evaluate_constant_action_reference_pool(
    entries: &[PoolEntry],
    mode: &str,
    rust_parity_defer: bool,
    max_steps: usize,
) -> Result<ConstantActionReferenceEval, String> {
    if mode != "always_prefer_request" {
        return Err(format!(
            "unsupported constant-action reference mode '{mode}'"
        ));
    }

    let mut multi_solved = 0usize;
    let mut solo_solved = 0usize;
    let mut by_sub: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();

    for entry in entries {
        let base_cfg = WorldConfig {
            policy: PolicyMode::External,
            comm: CommMode::Rules,
            payload: PayloadMode::Policy,
            interventions: entry.interventions.clone(),
            seed: entry.seed,
            record: false,
            rust_parity_defer,
            ..WorldConfig::default()
        }
        .with_knobs(&entry.knobs);

        let run_one = |scn: &Scenario| -> Result<bool, String> {
            let mut w = World::new(scn, base_cfg.clone())?;
            w.start();
            let mut steps = 0usize;
            while let Some(p) = w.run_until_pending()? {
                if steps >= max_steps {
                    break;
                }
                if p.kind != PendingKind::Decision {
                    let scores = w.rules_comm(&p)?;
                    w.resolve_comm(&p, scores)?;
                    continue;
                }
                let ch = always_prefer_request_choice(&p.packet, &p.candidates);
                w.resolve_decision(&p, ch)?;
                steps += 1;
            }
            Ok(w.outcome().all_correct)
        };

        let m_ok = run_one(&entry.scenario)?;
        let s_ok = run_one(&single_agent(&entry.scenario))?;

        if m_ok {
            multi_solved += 1;
        }
        if s_ok {
            solo_solved += 1;
        }
        if let Some(sub) = &entry.subregime
            && !sub.is_empty()
        {
            let slot = by_sub.entry(sub.clone()).or_insert((0, 0, 0));
            slot.0 += 1;
            if m_ok {
                slot.1 += 1;
            }
            if s_ok {
                slot.2 += 1;
            }
        }
    }

    let n = entries.len();
    let by_subregime = by_sub
        .into_iter()
        .map(|(k, (eps, ms, ss))| {
            (
                k,
                SubregimeEvalStats {
                    episodes: eps,
                    multi_solved: ms,
                    solo_solved: ss,
                    multi_rate: (ms as f64) / (eps as f64),
                    solo_rate: (ss as f64) / (eps as f64),
                },
            )
        })
        .collect();

    Ok(ConstantActionReferenceEval {
        mode: mode.to_string(),
        episodes: n,
        rust_parity_defer,
        multi_solved,
        multi_rate: if n > 0 {
            Some((multi_solved as f64) / (n as f64))
        } else {
            None
        },
        solo_solved,
        solo_rate: if n > 0 {
            Some((solo_solved as f64) / (n as f64))
        } else {
            None
        },
        by_subregime,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionResult {
    pub condition: String,
    pub success: bool,
    pub tasks_correct: usize,
    pub messages: u64,
    pub bytes: u64,
    pub backend_calls: u64,
    pub events_ingested: u64,
    pub budget_used: u64,
    pub stale_decisions: u64,
    pub invalid_actions: u64,
    pub payload_items_sent: u64,
    pub payload_bytes_sent: u64,
    pub requests_unresolved: u64,
    pub intervention_dropped: u64,
    pub intervention_delayed: u64,
    pub intervention_reordered: u64,
    pub intervention_peer_down: u64,
    pub cancels_sent: u64,
}

/// Exact mirror of `sim/parity.py::run_condition`.
pub fn run_condition(
    scenario: &Scenario,
    condition: &str,
    comm: CommMode,
    eval_seed: u64,
    budget: Option<u64>,
    policy: PolicyMode,
    request_timeout_ms: Option<u64>,
) -> Result<ConditionResult, String> {
    let mut variant = scenario.clone();
    let mut mode = comm;
    let mut payload = PayloadMode::Policy;
    let mut ivs: Vec<String> = Vec::new();
    let mut seed = 0u64;

    match condition {
        "single-agent" => {
            variant = single_agent(scenario);
        }
        "multi-no-comm" => {
            mode = CommMode::Disabled;
        }
        "multi-no-payload" => {
            payload = PayloadMode::None;
        }
        "multi-all-payload" => {
            payload = PayloadMode::All;
        }
        "multi-comm" => {}
        other => {
            ivs = vec![other.to_string()];
            seed = intervention_seed(eval_seed, scenario);
        }
    }

    let cfg = WorldConfig {
        policy,
        comm: mode,
        payload,
        interventions: ivs,
        seed,
        memory: if policy == PolicyMode::DeterministicTest {
            MemoryMode::Deterministic
        } else {
            MemoryMode::Adapter
        },
        budget: if condition == "single-agent" {
            budget
        } else {
            None
        },
        request_timeout_ms: request_timeout_ms.unwrap_or(REQUEST_TIMEOUT_MS),
        record: false,
        ..WorldConfig::default()
    };

    let mut w = World::new(&variant, cfg)?;
    w.start();
    w.run()?;
    let o = w.outcome();
    let c = &o.counters;
    Ok(ConditionResult {
        condition: condition.to_string(),
        success: o.all_correct,
        tasks_correct: o.roots.values().filter(|&&v| v).count(),
        messages: o.messages,
        bytes: o.bytes,
        backend_calls: o.backend_calls,
        events_ingested: o.events_ingested,
        budget_used: o.budget_used,
        stale_decisions: c["stale_decisions"],
        invalid_actions: c["invalid_actions"],
        payload_items_sent: c["payload_items_sent"],
        payload_bytes_sent: c["payload_bytes_sent"],
        requests_unresolved: c["requests_unresolved"],
        intervention_dropped: c["intervention_dropped"],
        intervention_delayed: c["intervention_delayed"],
        intervention_reordered: c["intervention_reordered"],
        intervention_peer_down: c["intervention_peer_down"],
        cancels_sent: c["cancels_sent"],
    })
}

pub fn message_counts(
    sent: &[SentRecord],
    agents: &HashSet<String>,
    exclude_tasks: &HashSet<String>,
) -> BTreeMap<String, MessageKindCount> {
    let mut out: BTreeMap<String, MessageKindCount> = BTreeMap::new();
    for m in sent {
        if !agents.contains(&m.from) || exclude_tasks.contains(&m.task) {
            continue;
        }
        let slot = out.entry(m.kind.clone()).or_insert(MessageKindCount {
            messages: 0,
            bytes: 0,
        });
        slot.messages += 1;
        slot.bytes += m.bytes as u64;
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalRecordDiff {
    pub exact: bool,
    pub race_explained: bool,
    pub d_messages: i64,
    pub d_cancels: i64,
    pub d_bytes: i64,
}

pub fn compare_eval_record(
    sim_records: &RunScenarioRecords,
    record_messages: u64,
    record_bytes: u64,
    record_cancels: u64,
    scenario: &Scenario,
) -> EvalRecordDiff {
    let sim_messages = sim_records.sent.len() as u64;
    let sim_bytes: u64 = sim_records.sent.iter().map(|m| m.bytes as u64).sum();
    let sim_cancels = sim_records
        .sent
        .iter()
        .filter(|m| m.kind == "cancel")
        .count() as u64;
    let d_messages = (record_messages as i64) - (sim_messages as i64);
    let d_cancels = (record_cancels as i64) - (sim_cancels as i64);
    let d_bytes = (record_bytes as i64) - (sim_bytes as i64);
    let exact = d_messages == 0 && d_bytes == 0;
    let has_update = scenario
        .events
        .iter()
        .any(|e| matches!(e.action, Action::UpdateTask { .. }));
    let race_explained = !exact && has_update && d_cancels != 0 && d_messages == 2 * d_cancels;
    EvalRecordDiff {
        exact,
        race_explained,
        d_messages,
        d_cancels,
        d_bytes,
    }
}

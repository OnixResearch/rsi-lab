//! Wave J: True Continual Multi-Task Pure-Rust Stacking (one unified `ResidualHead`).
//!
//! Stacks `epistemic-foraging-v1` (Task B) onto the EXACT SAME shared `multi_root` route of the
//! promoted Task A parent (`binary_child_2`, `nontrivial_local_vs_remote`) via lossless
//! additive-rank compilation (`W_unified = W_A + trunc(ΔW_B, additive_delta_rank)`), with:
//!
//! - ONE weight file and ONE route (`["multi_root"]`): no task-ID routing, no second head.
//! - Task A retention anchors drawn strictly from a saved TRAIN-only capture directory
//!   (`assert_not_val_path` + per-decision `assert_not_val_decision`, `0` VAL reads). Every Task A
//!   multi TRAIN state becomes an `anchor_only` record (`anchor_target = "zero"`, IRLS-protected
//!   against parent-choice flips, weight `w_ok * task_a_anchor_weight`); Task A solo TRAIN states
//!   are passed through the compiler's exact `solo_drift == 0.0` verification.
//! - Task B targets from pure-binary pooled observational self-rollout (`0` oracle labels, `0`
//!   hand-written heuristics, `0` teacher LLM, `0` gradients).
//! - Selection on BOTH Task B TRAIN and Task A TRAIN (decision-level retention during `train`,
//!   episode-level `multi` + `solo` retention via `eval-task-a`, combined by `select-continual`).

use crate::backend::ScoringBackend;
use crate::gen3_diag::{assert_not_val_decision, assert_not_val_path};
use crate::round::load_pool_entries;
use crate::scorer::PolicyScorer;
use anyhow::{Context, Result, bail};
use rsi_compiler::{
    ProjectionHead, ResidualHead, SafeTensorsFile, decision_route, load_actor_lookup, sha256_file,
};
use rsi_sim::policy::CommMode;
use rsi_sim::world::{MemoryMode, PolicyMode, WorldConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Key prefix applied to every merged Task A anchor decision / feature (never collides with Task B).
pub const TASK_A_KEY_PREFIX: &str = "task_a/";
/// The single shared route for both tasks.
pub const CONTINUAL_SHARED_ROUTE: &str = "multi_root";
/// Additive delta rank stacked on top of the Task A parent (`rank = 12 + 8 = 20`).
pub const CONTINUAL_ADDITIVE_DELTA_RANK: usize = 8;

/// Fields copied from each saved Task A TRAIN decision into its anchor record (everything the
/// compiler needs for routing, candidate scoring and governance; heavy unused fields dropped).
const TASK_A_ANCHOR_FIELDS: [&str; 10] = [
    "split",
    "condition",
    "team_size",
    "packet",
    "view",
    "agent",
    "episode_uid",
    "candidates",
    "vectors",
    "preserve_group",
];

/// One pre-projected Task A TRAIN decision row for decision-level retention scoring.
#[derive(Clone, Debug)]
pub struct TaskADecisionRow {
    pub key: String,
    pub is_solo: bool,
    pub route: Option<String>,
    pub z0: Vec<f32>,
    pub vectors: Vec<Vec<f32>>,
    pub rescue_pass: Option<Vec<i64>>,
}

/// Task A TRAIN-only retention anchor set loaded from a saved capture directory.
#[derive(Clone, Debug)]
pub struct TaskAAnchorSet {
    pub train_dir: PathBuf,
    pub dir_name: String,
    pub all_decisions_sha256: String,
    pub input_features_sha256: String,
    /// Prefixed anchor-only TRAIN decisions (multi + solo), ready to merge into the compile map.
    pub decisions: BTreeMap<String, Value>,
    /// Prefixed input features (`input_feature_key` of every anchor record).
    pub features: BTreeMap<String, Vec<f32>>,
    /// Prefixed keys of every `multi` anchor record (per-slot `anchor_weight` applies to these).
    pub multi_anchor_keys: Vec<String>,
    pub solo_keys: Vec<String>,
    pub multi_root_anchor_count: usize,
    pub skipped_without_features: usize,
    pub rows: Vec<TaskADecisionRow>,
}

fn require_train_split(key: &str, d: &Value, label: &str) -> Result<()> {
    assert_not_val_decision(key, d, label)?;
    match d.get("split") {
        None | Some(Value::Null) => Ok(()),
        Some(v) if v.as_str() == Some("train") => Ok(()),
        Some(v) => bail!(
            "governance refusal: {label} decision {key:?} has non-TRAIN split {v} (TRAIN-only anchors!)"
        ),
    }
}

fn parse_vectors(d: &Value) -> Vec<Vec<f32>> {
    d.get("vectors")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .map(|row| {
                    row.as_array()
                        .map(|r| r.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect())
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default()
}

impl TaskAAnchorSet {
    /// Load a Task A TRAIN-only capture directory (`all-decisions.json`,
    /// `input-features.safetensors`, optional `pool/pool.jsonl` actor lookup), hard-refusing any
    /// VAL-looking path or VAL decision.
    pub fn load(train_dir: &Path, proj: &ProjectionHead) -> Result<Self> {
        assert_not_val_path(train_dir, "task_a_train_dir")?;
        let dec_path = train_dir.join("all-decisions.json");
        let feat_path = train_dir.join("input-features.safetensors");
        if !dec_path.is_file() || !feat_path.is_file() {
            bail!(
                "task_a_train_dir {} missing TRAIN all-decisions.json or input-features.safetensors",
                train_dir.display()
            );
        }
        let dir_name = train_dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "task_a_train".to_string());
        let all_decisions_sha256 = sha256_file(&dec_path)?;
        let input_features_sha256 = sha256_file(&feat_path)?;

        let pool_path = train_dir.join("pool").join("pool.jsonl");
        let actor_lookup = if pool_path.is_file() {
            Some(load_actor_lookup(&pool_path)?)
        } else {
            None
        };

        let decs_raw: Value = serde_json::from_str(
            &fs::read_to_string(&dec_path)
                .with_context(|| format!("read {}", dec_path.display()))?,
        )
        .with_context(|| format!("parse {}", dec_path.display()))?;
        let decs_obj = decs_raw
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("task A all-decisions.json must be an object"))?;
        let feats_st = SafeTensorsFile::load(&feat_path)?;

        let mut decisions = BTreeMap::new();
        let mut features = BTreeMap::new();
        let mut multi_anchor_keys = Vec::new();
        let mut solo_keys = Vec::new();
        let mut rows = Vec::new();
        let mut skipped = 0usize;
        let mut multi_root_anchor_count = 0usize;

        for (key, d) in decs_obj {
            require_train_split(key, d, &dir_name)?;
            let cond = d.get("condition").and_then(Value::as_str).unwrap_or("");
            if cond != "multi" && cond != "solo" {
                continue;
            }
            let fkey = d
                .get("input_feature_key")
                .and_then(Value::as_str)
                .unwrap_or(key.as_str());
            let Some(td) = feats_st.tensors.get(fkey) else {
                skipped += 1;
                continue;
            };
            let feat = td.as_f32()?;
            if feat.len() != proj.feature_dim() {
                bail!(
                    "task A feature {fkey:?} dim {} != projection feature_dim {}",
                    feat.len(),
                    proj.feature_dim()
                );
            }
            let vectors = parse_vectors(d);
            if vectors.is_empty() || vectors.iter().any(|v| v.len() != proj.proj_dim()) {
                skipped += 1;
                continue;
            }

            let pkey = format!("{TASK_A_KEY_PREFIX}{key}");
            let mut rec = serde_json::Map::new();
            for f in TASK_A_ANCHOR_FIELDS {
                if let Some(v) = d.get(f) {
                    rec.insert(f.to_string(), v.clone());
                }
            }
            // Materialize the true live actor so routing matches live `PolicyScorer` scoring.
            let actor = d
                .get("actor")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| {
                    let uid = d.get("episode_uid").and_then(Value::as_str)?;
                    let agent = d.get("agent").and_then(Value::as_str)?;
                    actor_lookup
                        .as_ref()
                        .and_then(|lk| lk.get(&(uid.to_string(), agent.to_string())).cloned())
                });
            if let Some(a) = actor {
                rec.insert("actor".into(), json!(a));
            }
            rec.insert("input_feature_key".into(), json!(pkey));
            rec.insert("anchor_only".into(), json!(cond == "multi"));
            rec.insert("continual_anchor_source".into(), json!("task_a_train"));
            let rec = Value::Object(rec);
            let route = if cond == "solo" {
                None
            } else {
                decision_route(&rec, None)
            };
            if route.as_deref() == Some(CONTINUAL_SHARED_ROUTE) {
                multi_root_anchor_count += 1;
            }
            let rescue_pass = d
                .get("binary_outcome")
                .and_then(|b| b.get("self_rollout_pass"))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .map(|v| v.as_i64().unwrap_or(0))
                        .collect::<Vec<i64>>()
                })
                .filter(|v| v.contains(&1));

            rows.push(TaskADecisionRow {
                key: pkey.clone(),
                is_solo: cond == "solo",
                route,
                z0: proj.project_f32(&feat)?,
                vectors,
                rescue_pass,
            });
            if cond == "multi" {
                multi_anchor_keys.push(pkey.clone());
            } else {
                solo_keys.push(pkey.clone());
            }
            features.insert(pkey.clone(), feat);
            decisions.insert(pkey, rec);
        }

        if multi_anchor_keys.is_empty() {
            bail!(
                "task_a_train_dir {} produced 0 multi TRAIN anchor decisions",
                train_dir.display()
            );
        }
        Ok(Self {
            train_dir: train_dir.to_path_buf(),
            dir_name,
            all_decisions_sha256,
            input_features_sha256,
            decisions,
            features,
            multi_anchor_keys,
            solo_keys,
            multi_root_anchor_count,
            skipped_without_features: skipped,
            rows,
        })
    }

    /// Set the per-slot anchor weight multiplier on every multi anchor record inside `map`.
    pub fn apply_anchor_weight(
        &self,
        map: &mut BTreeMap<String, Value>,
        weight: f64,
    ) -> Result<()> {
        if !weight.is_finite() || weight <= 0.0 {
            bail!("task_a_anchor_weight must be positive finite, got {weight}");
        }
        for k in &self.multi_anchor_keys {
            let rec = map
                .get_mut(k)
                .and_then(Value::as_object_mut)
                .ok_or_else(|| anyhow::anyhow!("missing Task A anchor record {k:?}"))?;
            rec.insert("anchor_weight".into(), json!(weight));
        }
        Ok(())
    }

    pub fn provenance(&self) -> Value {
        json!({
            "train_dir_name": self.dir_name,
            "all_decisions_sha256": self.all_decisions_sha256,
            "input_features_sha256": self.input_features_sha256,
            "multi_anchor_decisions": self.multi_anchor_keys.len(),
            "multi_root_anchor_decisions": self.multi_root_anchor_count,
            "solo_drift_check_decisions": self.solo_keys.len(),
            "skipped_without_features": self.skipped_without_features,
            "val_reads": 0,
            "anchor_target": "zero",
            "anchor_only": true,
        })
    }
}

fn argmax_dot(z: &[f32], vectors: &[Vec<f32>]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, v) in vectors.iter().enumerate() {
        let dot: f32 = z.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
        if dot > best_v {
            best_v = dot;
            best = i;
        }
    }
    best
}

/// Decision-level Task A TRAIN retention of a candidate head relative to the Task A parent head
/// on the saved TRAIN states (fast CPU check run for every slot during `train`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct TaskADecisionRetention {
    pub multi_root_decisions: usize,
    pub agree_with_parent: usize,
    pub flips_vs_parent: usize,
    pub agreement_rate: f64,
    pub rescued_total: usize,
    pub rescued_hits_parent: usize,
    pub rescued_hits_candidate: usize,
    pub solo_checked: usize,
    pub solo_drift_max_f64: f64,
}

pub fn evaluate_task_a_decision_retention(
    parent: &ResidualHead,
    candidate: &ResidualHead,
    set: &TaskAAnchorSet,
) -> Result<TaskADecisionRetention> {
    let mut out = TaskADecisionRetention::default();
    for row in &set.rows {
        if row.is_solo {
            out.solo_checked += 1;
            let zf = candidate.forward_f32(&row.z0, None)?;
            for (&a, &b) in row.z0.iter().zip(zf.iter()) {
                out.solo_drift_max_f64 =
                    out.solo_drift_max_f64.max(((a as f64) - (b as f64)).abs());
            }
            continue;
        }
        if row.route.as_deref() != Some(CONTINUAL_SHARED_ROUTE) {
            continue;
        }
        out.multi_root_decisions += 1;
        let zp = parent.forward_f32(&row.z0, Some(CONTINUAL_SHARED_ROUTE))?;
        let zc = candidate.forward_f32(&row.z0, Some(CONTINUAL_SHARED_ROUTE))?;
        let cp = argmax_dot(&zp, &row.vectors);
        let cc = argmax_dot(&zc, &row.vectors);
        if cp == cc {
            out.agree_with_parent += 1;
        } else {
            out.flips_vs_parent += 1;
        }
        if let Some(ref sr) = row.rescue_pass {
            out.rescued_total += 1;
            if sr.get(cp).copied().unwrap_or(0) == 1 {
                out.rescued_hits_parent += 1;
            }
            if sr.get(cc).copied().unwrap_or(0) == 1 {
                out.rescued_hits_candidate += 1;
            }
        }
    }
    out.agreement_rate = if out.multi_root_decisions == 0 {
        1.0
    } else {
        out.agree_with_parent as f64 / out.multi_root_decisions as f64
    };
    Ok(out)
}

/// Episode-level Task A TRAIN outcome summary (`multi` + optional `solo`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TaskAEpisodeSummary {
    pub train_dir_name: String,
    pub residual_state_sha256: Option<String>,
    pub multi_total: usize,
    pub multi_ok: usize,
    pub solo_total: usize,
    pub solo_ok: usize,
    pub solo_evaluated: bool,
    pub multi_outcomes: BTreeMap<String, bool>,
    pub solo_outcomes: BTreeMap<String, bool>,
    pub elapsed_seconds: f64,
    pub backend: String,
    pub teacher_calls: u64,
    pub optimizer_updates: u64,
    pub rules_choice_calls: u64,
}

/// Run the residual held by `scorer` live on every Task A TRAIN pool entry (`pool/pool.jsonl`)
/// under `PolicyMode::External` (exact `gpu-parity --train-dir` world configuration).
pub fn evaluate_task_a_train_episodes<B: ScoringBackend>(
    scorer: &mut PolicyScorer<B>,
    train_dir: &Path,
    include_solo: bool,
    max_episodes: Option<usize>,
) -> Result<TaskAEpisodeSummary> {
    assert_not_val_path(train_dir, "task_a_train_dir")?;
    let t0 = Instant::now();
    let plan_val: Value = serde_json::from_str(&fs::read_to_string(train_dir.join("plan.json"))?)?;
    let rust_parity_defer = plan_val
        .get("protocol")
        .and_then(|p| p.get("controller"))
        .and_then(|c| c.get("rust_parity_defer"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let all_entries = load_pool_entries(&train_dir.join("pool"))?;
    let n = max_episodes
        .unwrap_or(all_entries.len())
        .min(all_entries.len());
    let mut out = TaskAEpisodeSummary {
        train_dir_name: train_dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
        solo_evaluated: include_solo,
        backend: scorer.backend.backend_name().to_string(),
        ..Default::default()
    };
    for entry in &all_entries[..n] {
        if entry.split != "train" {
            bail!(
                "governance refusal: Task A pool entry {} has split {:?} (TRAIN-only!)",
                entry.uid,
                entry.split
            );
        }
        let base_wcfg = WorldConfig {
            policy: PolicyMode::External,
            comm: CommMode::Rules,
            memory: MemoryMode::Adapter,
            interventions: entry.interventions.clone(),
            seed: entry.seed,
            rust_parity_defer,
            record: true,
            ..WorldConfig::default()
        }
        .with_knobs(&entry.knobs);
        let (m_rep, _, _, _, _) = scorer.run_episode(
            &entry.uid,
            entry.seed,
            &entry.category,
            entry.subregime.as_deref(),
            &entry.scenario,
            "multi",
            "train",
            base_wcfg.clone(),
            false,
            false,
        )?;
        out.multi_total += 1;
        if m_rep.success {
            out.multi_ok += 1;
        }
        out.multi_outcomes.insert(entry.uid.clone(), m_rep.success);
        if include_solo {
            let (s_rep, _, _, _, _) = scorer.run_episode(
                &entry.uid,
                entry.seed,
                &entry.category,
                entry.subregime.as_deref(),
                &entry.scenario,
                "solo",
                "train",
                base_wcfg,
                false,
                false,
            )?;
            out.solo_total += 1;
            if s_rep.success {
                out.solo_ok += 1;
            }
            out.solo_outcomes.insert(entry.uid.clone(), s_rep.success);
        }
    }
    out.teacher_calls = scorer.teacher_calls;
    out.optimizer_updates = scorer.optimizer_updates;
    out.rules_choice_calls = scorer.rules_choice_calls;
    out.elapsed_seconds = t0.elapsed().as_secs_f64();
    Ok(out)
}

/// Location of the episode-level Task A eval file for a slot (`None` = parent baseline).
pub fn task_a_eval_path(root: &Path, slot: Option<usize>) -> PathBuf {
    match slot {
        Some(s) => root
            .join(format!("candidate-{s}"))
            .join("task_a_train_eval.json"),
        None => root.join("parent_residual").join("task_a_train_eval.json"),
    }
}

/// Combine `TRAIN_SLOTS.json` (Task B TRAIN + Task A decision-level retention) with the
/// episode-level Task A TRAIN evals into `SELECTED.json`.
///
/// Eligibility (all required): Task B `dark_room == 0`, `budget_violations == 0`,
/// `retraction_trap_failures == 0`, Task B accepted `>` Task A parent (Gen-0) accepted, Task A
/// decision-level `solo_drift_max_f64 == 0.0`, Task A episode `solo_ok == parent solo_ok` (when
/// evaluated), and Task A episode `multi_ok + multi_tolerance >= parent multi_ok`.
/// Ranking: `(taskB_accepted + taskA_multi_ok, taskA_multi_ok, taskA decision agreement,
/// -uncertainty_budget, -delta_frobenius)`.
pub fn select_continual_round(root: &Path, multi_tolerance: usize) -> Result<Value> {
    let slots_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("TRAIN_SLOTS.json"))
            .with_context(|| format!("read {}/TRAIN_SLOTS.json", root.display()))?,
    )?;
    let base_path = task_a_eval_path(root, None);
    let base: TaskAEpisodeSummary = serde_json::from_str(
        &fs::read_to_string(&base_path)
            .with_context(|| format!("read parent Task A eval {}", base_path.display()))?,
    )?;
    let gen0_accepted = slots_doc["gen0_train"]["accepted"].as_u64().unwrap_or(0) as usize;
    let slots = slots_doc["slots"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("TRAIN_SLOTS.json missing slots"))?;

    type ContinualRankKey = (usize, usize, i64, i64, i64);
    let mut reports = Vec::new();
    let mut best: Option<(ContinualRankKey, usize)> = None;
    for s in slots {
        let slot = s["slot"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("slot report missing slot"))?
            as usize;
        let p = task_a_eval_path(root, Some(slot));
        let ev: TaskAEpisodeSummary = serde_json::from_str(
            &fs::read_to_string(&p)
                .with_context(|| format!("read slot Task A eval {}", p.display()))?,
        )?;
        if ev.multi_total != base.multi_total || ev.solo_evaluated != base.solo_evaluated {
            bail!(
                "slot {slot} Task A eval coverage mismatch vs parent (multi {} vs {}, solo {} vs {})",
                ev.multi_total,
                base.multi_total,
                ev.solo_evaluated,
                base.solo_evaluated
            );
        }
        let tb = &s["train"];
        let tb_acc = tb["accepted"].as_u64().unwrap_or(0) as usize;
        let dark = tb["dark_room_stagnation_count"]
            .as_u64()
            .unwrap_or(u64::MAX);
        let budget = tb["budget_violations"].as_u64().unwrap_or(u64::MAX);
        let retract = tb["retraction_trap_failures"].as_u64().unwrap_or(u64::MAX);
        let unc = tb["total_uncertainty_budget_all"]
            .as_u64()
            .unwrap_or(u64::MAX);
        let dec = &s["task_a_decision_retention"];
        let solo_drift = dec["solo_drift_max_f64"].as_f64().unwrap_or(f64::INFINITY);
        let agree = dec["agree_with_parent"].as_u64().unwrap_or(0) as i64;
        let frob = s["delta_frobenius_norm"].as_f64().unwrap_or(0.0);

        let mut multi_gained = 0usize;
        let mut multi_lost = 0usize;
        for (uid, &ok) in &ev.multi_outcomes {
            match (base.multi_outcomes.get(uid).copied().unwrap_or(false), ok) {
                (false, true) => multi_gained += 1,
                (true, false) => multi_lost += 1,
                _ => {}
            }
        }
        let solo_flips = ev
            .solo_outcomes
            .iter()
            .filter(|(uid, ok)| base.solo_outcomes.get(*uid).copied() != Some(**ok))
            .count();

        let task_b_ok = dark == 0 && budget == 0 && retract == 0 && tb_acc > gen0_accepted;
        let solo_ok = solo_drift == 0.0 && solo_flips == 0 && ev.solo_ok == base.solo_ok;
        let task_a_ok = ev.multi_ok + multi_tolerance >= base.multi_ok;
        let eligible = task_b_ok && solo_ok && task_a_ok;
        if eligible {
            let key = (
                tb_acc + ev.multi_ok,
                ev.multi_ok,
                agree,
                -(unc as i64),
                -((frob * 1000.0) as i64),
            );
            if best.as_ref().is_none_or(|(k, _)| key > *k) {
                best = Some((key, slot));
            }
        }
        reports.push(json!({
            "slot": slot,
            "rank": s["rank"],
            "additive_delta_rank": s["additive_delta_rank"],
            "ridge_lambda": s["ridge_lambda"],
            "task_a_anchor_weight": s["task_a_anchor_weight"],
            "residual_state_sha256": s["residual_state_sha256"],
            "residual_weights_sha256": s["residual_weights_sha256"],
            "task_b_train": tb,
            "task_a_decision_retention": dec,
            "task_a_train_episode": {
                "multi_ok": ev.multi_ok,
                "multi_total": ev.multi_total,
                "solo_ok": ev.solo_ok,
                "solo_total": ev.solo_total,
                "solo_evaluated": ev.solo_evaluated,
                "multi_gained_vs_parent": multi_gained,
                "multi_lost_vs_parent": multi_lost,
                "solo_flips_vs_parent": solo_flips,
                "elapsed_seconds": ev.elapsed_seconds,
            },
            "eligible_task_b": task_b_ok,
            "eligible_solo_invariance": solo_ok,
            "eligible_task_a_retention": task_a_ok,
            "eligible": eligible,
            "combined_train_score": tb_acc + ev.multi_ok,
        }));
    }

    let selected_slot = best.map(|(_, s)| s);
    let selected = selected_slot.and_then(|s| {
        reports
            .iter()
            .find(|r| r["slot"].as_u64() == Some(s as u64))
            .cloned()
    });
    let doc = json!({
        "format": "rwkv-clm-continual-multitask-selection/1",
        "selection_rule": {
            "task_b": "dark_room == 0 && budget_violations == 0 && retraction_trap_failures == 0 && accepted > gen0(parent) accepted",
            "solo": "task A decision solo_drift_max_f64 == 0.0 && 0 solo episode flips vs parent",
            "task_a": format!("task A episode multi_ok + {multi_tolerance} >= parent multi_ok"),
            "rank": "max (taskB_accepted + taskA_multi_ok, taskA_multi_ok, taskA decision agreement, -uncertainty, -delta_frobenius)",
        },
        "task_a_multi_tolerance": multi_tolerance,
        "gen0_train": slots_doc["gen0_train"],
        "parent_task_a_train_episode": {
            "multi_ok": base.multi_ok,
            "multi_total": base.multi_total,
            "solo_ok": base.solo_ok,
            "solo_total": base.solo_total,
            "solo_evaluated": base.solo_evaluated,
            "residual_state_sha256": base.residual_state_sha256,
        },
        "train_slots_sha256": sha256_file(&root.join("TRAIN_SLOTS.json"))?,
        "slots": reports,
        "selected_slot": selected_slot,
        "selected": selected,
        "shared_route": CONTINUAL_SHARED_ROUTE,
        "task_id_routing": false,
        "oracle_labels_used": 0,
        "hand_written_heuristics": 0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "task_a_val_reads": 0,
    });
    fs::write(
        root.join("SELECTED.json"),
        serde_json::to_string_pretty(&doc)? + "\n",
    )?;
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_a_anchor_loader_refuses_val_paths_and_val_decisions() {
        let tmp = std::env::temp_dir().join(format!("wavej-val-guard-{}", std::process::id()));
        let val_dir = tmp.join("20261123-beyond-rules-r3b_val");
        fs::create_dir_all(&val_dir).unwrap();
        let err = assert_not_val_path(&val_dir, "task_a_train_dir").unwrap_err();
        assert!(err.to_string().contains("VAL"));
        let d = json!({"split": "val", "condition": "multi"});
        assert!(require_train_split("k", &d, "x").is_err());
        let d2 = json!({"split": "test", "condition": "multi"});
        assert!(require_train_split("k", &d2, "x").is_err());
        let d3 = json!({"split": "train", "condition": "multi"});
        assert!(require_train_split("k", &d3, "x").is_ok());
        let _ = fs::remove_dir_all(&tmp);
    }
}

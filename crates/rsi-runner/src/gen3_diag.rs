//! Zero-`α` Pure-Rust Gen-3 TRAIN-Only Diagnostic Sweep (`rsi-run diag-gen3`).
//!
//! Strictly TRAIN-only (hard-refuses any VAL path), `0` `α` spent, `0` `rules_choice`,
//! `0` `plan_exec`, `0` `teacher_calls`, `0` `optimizer_updates`.
//!
//! Evaluates on saved TRAIN pools (`r3b` fit -> cross-pool OOS evaluation on `r3`, `r2b`, etc.):
//! 1. Parent baseline (`binary_child_2`, `rank = 12`).
//! 2. Additive-rank Gen-3 (`W_2 + trunc(ΔW_3, delta_rank)`) across
//!    `delta_rank ∈ {2, 4, 6}`, `lam ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}`,
//!    `anchor_target = "zero"`, `reweight_passes ∈ {1, 3}`, `orth_dw_k = 1`.
//! 3. Opt-in `#163` FP32 erase-before-write delta-rule associative residual on top of
//!    `binary_child_2` (`gamma ∈ {0.9, 0.95, 0.99, 1.0}`, `commit = false` frozen snapshot reads).

use anyhow::{Context, Result, bail};
use rsi_compiler::{
    AnchorScope, AnchorTarget, BinaryTargetMode, CompileConfig, DeltaRuleAssociativeConfig,
    DeltaRuleAssociativeState, EpNorm, OBS_4PHASE_ROUTES, ProjectionHead, ResidualHead,
    ResidualRoutingMode, SafeTensorsFile, SurpriseGatedSidecarConfig, TargetSource, TargetType,
    compile_role_residual_head, decision_route, decision_route_for_mode, load_compiled_residual,
    residual_state_sha256,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use swarm_core::protocol::{AgentId, TaskId};
use swarm_core::workspace::{BroadcastCandidate, GlobalWorkspaceConfig, GlobalWorkspaceGate};

/// Hard-refuse any path whose components suggest a VAL directory (ZERO VAL reads allowed).
pub fn assert_not_val_path(dir: &Path, label: &str) -> Result<()> {
    for comp in dir.components() {
        let lower = comp.as_os_str().to_string_lossy().to_ascii_lowercase();
        if lower == "val"
            || lower.ends_with("-val")
            || lower.ends_with("_val")
            || lower.starts_with("val-")
            || lower.starts_with("val_")
            || lower.contains("-val-")
            || lower.contains("_val_")
            || lower.contains("validation")
            || lower.ends_with("val")
        {
            bail!(
                "governance refusal: {label} ({}) appears to be a VAL directory (ZERO VAL reads allowed!)",
                dir.display()
            );
        }
    }
    Ok(())
}

fn assert_train_only_dir(dir: &Path, label: &str) -> Result<()> {
    assert_not_val_path(dir, label)?;
    if !dir.join("all-decisions.json").is_file()
        || !dir.join("input-features.safetensors").is_file()
    {
        bail!(
            "{label} ({}) missing TRAIN all-decisions.json or input-features.safetensors",
            dir.display()
        );
    }
    Ok(())
}

pub fn assert_not_val_decision(key: &str, d: &Value, label: &str) -> Result<()> {
    if let Some(split) = d.get("split").and_then(Value::as_str) {
        let s = split.to_ascii_lowercase();
        if s == "val" || s.contains("val") {
            bail!(
                "governance refusal: {label} contains VAL decision {key:?} (split={split:?}; ZERO VAL reads allowed!)"
            );
        }
    }
    Ok(())
}

/// Pre-projected TRAIN decision row for fast OOS cross-pool scoring.
struct EvalDecision {
    episode_uid: String,
    agent: String,
    route: Option<String>,
    obs_4phase_route: Option<String>,
    is_solo: bool,
    z0: Vec<f32>,
    candidate_vectors: Vec<Vec<f32>>,
    candidate_kinds: Vec<String>,
    parent_choice: usize,
    episode_all_correct: bool,
    self_rollout_pass: Option<Vec<i64>>,
}

struct EvalPool {
    name: String,
    decisions: Vec<EvalDecision>,
    rescued_total: usize,
    ok_multi_total: usize,
    solo_total: usize,
}

fn load_eval_pool(dir: &Path, proj: &ProjectionHead) -> Result<EvalPool> {
    assert_train_only_dir(dir, "eval_train_dir")?;
    let name = dir
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| dir.display().to_string());
    let decs_raw: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("all-decisions.json"))?)
            .with_context(|| format!("parse {}/all-decisions.json", dir.display()))?;
    let decs_obj = decs_raw
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("all-decisions.json must be an object"))?;
    let feats_st = SafeTensorsFile::load(&dir.join("input-features.safetensors"))?;
    let mut feats: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (k, td) in &feats_st.tensors {
        feats.insert(k.clone(), td.as_f32()?);
    }

    let mut decisions = Vec::with_capacity(decs_obj.len());
    let mut rescued_total = 0usize;
    let mut ok_multi_total = 0usize;
    let mut solo_total = 0usize;

    for (key, d) in decs_obj {
        assert_not_val_decision(key, d, &name)?;
        let cond = d.get("condition").and_then(Value::as_str).unwrap_or("");
        let is_solo = cond == "solo";
        let fkey = d
            .get("input_feature_key")
            .and_then(Value::as_str)
            .unwrap_or(key.as_str());
        let Some(feat) = feats.get(fkey) else {
            continue;
        };
        let z0 = proj.project_f32(feat)?;
        let route = if is_solo {
            None
        } else {
            decision_route(d, None)
        };
        let obs_4phase_route = if is_solo {
            None
        } else {
            decision_route_for_mode(d, None, ResidualRoutingMode::Obs4Phase)
        };
        let episode_uid = d
            .get("episode_uid")
            .and_then(Value::as_str)
            .unwrap_or(key.as_str())
            .to_string();
        let agent = d
            .get("agent")
            .and_then(Value::as_str)
            .unwrap_or("worker")
            .to_string();
        let candidate_kinds: Vec<String> = d
            .get("candidates")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|c| {
                        c.get("kind")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string()
                    })
                    .collect()
            })
            .unwrap_or_default();
        let cand_vecs: Vec<Vec<f32>> = d
            .get("vectors")
            .or_else(|| d.get("candidate_vectors"))
            .and_then(Value::as_array)
            .map(|rows| {
                rows.iter()
                    .map(|row| {
                        row.as_array()
                            .unwrap_or(&Vec::new())
                            .iter()
                            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                            .collect()
                    })
                    .collect()
            })
            .unwrap_or_default();
        if cand_vecs.is_empty() {
            continue;
        }
        let parent_choice = d
            .get("choice")
            .or_else(|| d.get("chosen"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let ep_ok = d
            .get("episode_all_correct")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let sr_pass = d
            .get("binary_outcome")
            .and_then(|b| b.get("self_rollout_pass"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_i64().unwrap_or(0))
                    .collect::<Vec<i64>>()
            });
        let has_rescue = sr_pass.as_ref().is_some_and(|v| v.contains(&1));
        if is_solo {
            solo_total += 1;
        } else {
            if ep_ok {
                ok_multi_total += 1;
            }
            if has_rescue {
                rescued_total += 1;
            }
        }
        decisions.push(EvalDecision {
            episode_uid,
            agent,
            route,
            obs_4phase_route,
            is_solo,
            z0,
            candidate_vectors: cand_vecs,
            candidate_kinds,
            parent_choice,
            episode_all_correct: ep_ok,
            self_rollout_pass: if has_rescue { sr_pass } else { None },
        });
    }

    Ok(EvalPool {
        name,
        decisions,
        rescued_total,
        ok_multi_total,
        solo_total,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolEvalScore {
    pub pool: String,
    pub rescued_hits: usize,
    pub rescued_total: usize,
    pub rescued_rate: f64,
    pub ok_retained: usize,
    pub ok_multi_total: usize,
    pub ok_flips: usize,
    pub ok_retention_rate: f64,
    pub net_proxy: isize,
    pub solo_checked: usize,
    pub solo_drift_max_f64: f64,
}

fn evaluate_head_on_pool(
    head: &ResidualHead,
    assoc_states: Option<&BTreeMap<String, DeltaRuleAssociativeState>>,
    pool: &EvalPool,
    logit_scale: f32,
) -> Result<PoolEvalScore> {
    let mut rescued_hits = 0usize;
    let mut ok_retained = 0usize;
    let mut ok_flips = 0usize;
    let mut solo_checked = 0usize;
    let mut solo_drift_max = 0.0_f64;

    for dec in &pool.decisions {
        let active_route = match head.routing_mode {
            ResidualRoutingMode::RoleOnly => dec.route.as_deref(),
            ResidualRoutingMode::Obs4Phase => dec.obs_4phase_route.as_deref(),
        };
        let z_final = if dec.is_solo {
            solo_checked += 1;
            let zf = if head.surprise_sidecar.enabled {
                head.forward_with_surprise_sidecar_f32(
                    &dec.z0,
                    None,
                    &dec.candidate_vectors,
                    logit_scale,
                    None,
                )?
                .0
            } else if head.associative_residual.enabled {
                head.forward_with_associative_f32(&dec.z0, None, None, None, false)?
            } else {
                head.forward_f32(&dec.z0, None)?
            };
            for (&a, &b) in dec.z0.iter().zip(zf.iter()) {
                let d = ((a as f64) - (b as f64)).abs();
                if d > solo_drift_max {
                    solo_drift_max = d;
                }
            }
            zf
        } else if head.surprise_sidecar.enabled {
            let st_opt = active_route.and_then(|rt| assoc_states.and_then(|m| m.get(rt)));
            head.forward_with_surprise_sidecar_f32(
                &dec.z0,
                active_route,
                &dec.candidate_vectors,
                logit_scale,
                st_opt,
            )?
            .0
        } else if head.associative_residual.enabled {
            let mut st_opt =
                active_route.and_then(|rt| assoc_states.and_then(|m| m.get(rt)).cloned());
            // Strictly frozen snapshot read (`commit = false`)!
            head.forward_with_associative_f32(&dec.z0, active_route, st_opt.as_mut(), None, false)?
        } else {
            head.forward_f32(&dec.z0, active_route)?
        };

        if dec.is_solo {
            continue;
        }

        let mut best_idx = 0usize;
        let mut best_logit = f32::NEG_INFINITY;
        for (i, cv) in dec.candidate_vectors.iter().enumerate() {
            let dot: f32 = z_final.iter().zip(cv.iter()).map(|(&a, &b)| a * b).sum();
            let logit = dot * logit_scale;
            if logit > best_logit {
                best_logit = logit;
                best_idx = i;
            }
        }

        if dec.episode_all_correct {
            if best_idx == dec.parent_choice {
                ok_retained += 1;
            } else {
                ok_flips += 1;
            }
        }
        if let Some(ref sr) = dec.self_rollout_pass
            && sr.get(best_idx).copied().unwrap_or(0) == 1
        {
            rescued_hits += 1;
        }
    }

    let rescued_rate = if pool.rescued_total == 0 {
        0.0
    } else {
        rescued_hits as f64 / pool.rescued_total as f64
    };
    let ok_retention_rate = if pool.ok_multi_total == 0 {
        1.0
    } else {
        ok_retained as f64 / pool.ok_multi_total as f64
    };
    let net_proxy = (rescued_hits as isize) - (ok_flips as isize);

    Ok(PoolEvalScore {
        pool: pool.name.clone(),
        rescued_hits,
        rescued_total: pool.rescued_total,
        rescued_rate,
        ok_retained,
        ok_multi_total: pool.ok_multi_total,
        ok_flips,
        ok_retention_rate,
        net_proxy,
        solo_checked,
        solo_drift_max_f64: solo_drift_max,
    })
}

/// Populate per-route `#163` FP32 erase-before-write delta-rule associative states from fit-TRAIN
/// rescued decisions (`u = z0`, `v = v_best - z_parent`) using `gamma`.
fn fit_associative_states_from_train(
    parent_head: &ResidualHead,
    fit_pool: &EvalPool,
    gamma: f32,
) -> Result<BTreeMap<String, DeltaRuleAssociativeState>> {
    let mut states: BTreeMap<String, DeltaRuleAssociativeState> = BTreeMap::new();
    for rt in &parent_head.routes {
        states.insert(
            rt.clone(),
            DeltaRuleAssociativeState::zeros(parent_head.dim, parent_head.dim)?,
        );
    }
    for dec in &fit_pool.decisions {
        if dec.is_solo {
            continue;
        }
        let Some(ref rt) = dec.route else {
            continue;
        };
        let Some(st) = states.get_mut(rt) else {
            continue;
        };
        let Some(ref sr) = dec.self_rollout_pass else {
            continue;
        };
        // Pick first passing alternative candidate vector as target delta `v_best - z_parent`
        let Some((best_i, _)) = sr.iter().enumerate().find(|(_, p)| **p == 1) else {
            continue;
        };
        let z_parent = parent_head.forward_f32(&dec.z0, Some(rt))?;
        let v_best = &dec.candidate_vectors[best_i];
        let delta: Vec<f32> = v_best
            .iter()
            .zip(z_parent.iter())
            .map(|(&vb, &zp)| vb - zp)
            .collect();
        st.commit_update(&dec.z0, &delta, gamma, true)?;
    }
    Ok(states)
}

type RescuePair = (Vec<f32>, Vec<f32>, f64);

struct GwWaveItem {
    agent: String,
    topic: String,
    is_req: bool,
    novelty: f64,
    urgency: f64,
    uncertainty: f64,
    seq: u64,
}

/// Fit per-route `#181` `ok_multi`-anchored ridge sidecar states from fit-TRAIN decisions
/// (rescued pairs `(z0 -> v_best - z_parent)` anchored against `ok_multi` states `u_ok -> 0`).
fn fit_anchored_sidecar_states_from_train(
    parent_head: &ResidualHead,
    fit_pool: &EvalPool,
    ok_anchor_lambda: f64,
    ridge_lambda: f64,
    max_state_norm: Option<f32>,
) -> Result<(BTreeMap<String, DeltaRuleAssociativeState>, f64)> {
    let mut rescue_by_route: BTreeMap<String, Vec<RescuePair>> = BTreeMap::new();
    let mut ok_by_route: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();
    for rt in &parent_head.routes {
        rescue_by_route.insert(rt.clone(), Vec::new());
        ok_by_route.insert(rt.clone(), Vec::new());
    }
    for dec in &fit_pool.decisions {
        if dec.is_solo {
            continue;
        }
        let Some(ref rt) = dec.route else {
            continue;
        };
        if !rescue_by_route.contains_key(rt) {
            continue;
        }
        if dec.episode_all_correct {
            ok_by_route.get_mut(rt).unwrap().push(dec.z0.clone());
        }
        if let Some(ref sr) = dec.self_rollout_pass
            && let Some((best_i, _)) = sr.iter().enumerate().find(|(_, p)| **p == 1)
        {
            let z_parent = parent_head.forward_f32(&dec.z0, Some(rt))?;
            let v_best = &dec.candidate_vectors[best_i];
            let delta: Vec<f32> = v_best
                .iter()
                .zip(z_parent.iter())
                .map(|(&vb, &zp)| vb - zp)
                .collect();
            rescue_by_route
                .get_mut(rt)
                .unwrap()
                .push((dec.z0.clone(), delta, 1.0));
        }
    }

    let mut states = BTreeMap::new();
    let mut total_norm = 0.0_f64;
    for rt in &parent_head.routes {
        let st = DeltaRuleAssociativeState::fit_anchored_ridge(
            parent_head.dim,
            &rescue_by_route[rt],
            &ok_by_route[rt],
            ok_anchor_lambda,
            ridge_lambda,
            max_state_norm,
            true,
        )?;
        total_norm += st.frobenius_norm();
        states.insert(rt.clone(), st);
    }
    Ok((states, total_norm))
}

/// Objective diagnostic for `#181` Global-Workspace narrow broadcast bottleneck (`top_k` salience
/// competition) over multi-agent TRAIN episode decision waves (strictly default-off passthrough vs
/// `top_k ∈ {1, 2, 3}`, zero sentience framing).
fn run_global_workspace_train_diag(pools: &[EvalPool]) -> Result<Value> {
    // Group multi-agent decisions by (pool, episode_uid) into coordination waves
    let mut waves: Vec<Vec<GwWaveItem>> = Vec::new();
    for pool in pools {
        let mut by_ep: BTreeMap<String, Vec<&EvalDecision>> = BTreeMap::new();
        for dec in &pool.decisions {
            if !dec.is_solo {
                by_ep.entry(dec.episode_uid.clone()).or_default().push(dec);
            }
        }
        for (ep_uid, decs) in by_ep {
            let mut wave = Vec::with_capacity(decs.len());
            for (seq, dec) in decs.iter().enumerate() {
                let chosen_kind = dec
                    .candidate_kinds
                    .get(dec.parent_choice)
                    .map(String::as_str)
                    .unwrap_or("other");
                let is_request_or_share = matches!(
                    chosen_kind,
                    "request_information" | "share_finding" | "fetch_evidence"
                );
                let urgency = if is_request_or_share { 0.9 } else { 0.35 };
                let uncertainty = if dec.self_rollout_pass.is_some() {
                    0.95
                } else if !dec.episode_all_correct {
                    0.75
                } else {
                    0.25
                };
                let novelty = 1.0 / (1.0 + (seq as f64) * 0.25);
                wave.push(GwWaveItem {
                    agent: dec.agent.clone(),
                    topic: format!("{ep_uid}:{chosen_kind}"),
                    is_req: is_request_or_share,
                    novelty,
                    urgency,
                    uncertainty,
                    seq: seq as u64,
                });
            }
            if !wave.is_empty() {
                waves.push(wave);
            }
        }
    }

    let mut sweeps = Vec::new();
    for (label, cfg) in [
        (
            "default_off_unconstrained",
            GlobalWorkspaceConfig::default(),
        ),
        (
            "gw_top_k_1",
            GlobalWorkspaceConfig {
                enabled: true,
                top_k: 1,
                ..GlobalWorkspaceConfig::default()
            },
        ),
        (
            "gw_top_k_2",
            GlobalWorkspaceConfig {
                enabled: true,
                top_k: 2,
                ..GlobalWorkspaceConfig::default()
            },
        ),
        (
            "gw_top_k_3",
            GlobalWorkspaceConfig {
                enabled: true,
                top_k: 3,
                ..GlobalWorkspaceConfig::default()
            },
        ),
    ] {
        let mut gate = GlobalWorkspaceGate::new(cfg.clone()).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut req_offered = 0usize;
        let mut req_admitted = 0usize;
        for (w_idx, wave) in waves.iter().enumerate() {
            let mut cands = Vec::with_capacity(wave.len());
            for item in wave {
                if item.is_req {
                    req_offered += 1;
                }
                cands.push(BroadcastCandidate {
                    sender: AgentId::new(item.agent.as_str()),
                    task: TaskId::new(format!("w{w_idx}")),
                    topic_key: item.topic.clone(),
                    is_required: item.is_req,
                    novelty_score: item.novelty,
                    urgency_score: item.urgency,
                    uncertainty_score: item.uncertainty,
                    seq: item.seq,
                    payload: item.is_req,
                });
            }
            let out = gate.compete(cands).map_err(|e| anyhow::anyhow!("{e}"))?;
            req_admitted += out.admitted.iter().filter(|&&r| r).count();
        }
        let st = gate.stats();
        let req_retention = if req_offered == 0 {
            1.0
        } else {
            req_admitted as f64 / req_offered as f64
        };
        sweeps.push(json!({
            "label": label,
            "enabled": cfg.enabled,
            "top_k": cfg.top_k,
            "waves": st.rounds,
            "total_offered": st.total_offered,
            "total_admitted": st.total_admitted,
            "total_suppressed": st.total_suppressed,
            "admission_rate": st.admission_rate(),
            "compression_ratio": st.compression_ratio(),
            "high_urgency_retention_rate": req_retention,
        }));
    }
    Ok(json!({
        "waves_evaluated": waves.len(),
        "default_off_identity_verified": sweeps[0]["total_suppressed"] == json!(0),
        "sweeps": sweeps,
    }))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gen3DiagRow {
    pub label: String,
    pub family: String,
    pub effective_rank: usize,
    pub delta_rank: Option<usize>,
    pub ridge_lambda: Option<f64>,
    pub reweight_passes: Option<usize>,
    pub associative_gamma: Option<f32>,
    pub associative_alpha: Option<f32>,
    pub residual_sha256: String,
    pub frobenius_norm: f64,
    pub delta_frobenius_norm: f64,
    pub sum_truncation_err: f64,
    pub solo_drift_max_f64: f64,
    pub fit_score: PoolEvalScore,
    pub oos_scores: Vec<PoolEvalScore>,
    pub oos_rescued_hits: usize,
    pub oos_rescued_total: usize,
    pub oos_ok_flips: usize,
    pub oos_net_proxy: isize,
}

/// Run the full Zero-`α` Pure-Rust Gen-3 TRAIN-Only diagnostic sweep.
pub fn run_gen3_train_diagnostics(
    parent_dir: &Path,
    fit_train_dir: &Path,
    eval_train_dirs: &[PathBuf],
) -> Result<Value> {
    // Check VAL-path governance refusals on EVERY path BEFORE any file-existence checks!
    assert_not_val_path(parent_dir, "parent_dir")?;
    assert_not_val_path(fit_train_dir, "fit_train_dir")?;
    for ed in eval_train_dirs {
        assert_not_val_path(ed, "eval_train_dir")?;
    }
    assert_train_only_dir(fit_train_dir, "fit_train_dir")?;
    for ed in eval_train_dirs {
        assert_train_only_dir(ed, "eval_train_dir")?;
    }

    let proj_dir = if parent_dir
        .join("policy")
        .join("projection.safetensors")
        .is_file()
    {
        parent_dir.join("policy")
    } else {
        parent_dir.to_path_buf()
    };
    let (proj, _meta) = ProjectionHead::load_dir(&proj_dir)?;
    let logit_scale = proj.logit_scale.exp().min(100.0);
    let parent_head = load_compiled_residual(parent_dir, None)?.ok_or_else(|| {
        anyhow::anyhow!(
            "parent_dir {} missing context_residual.safetensors",
            parent_dir.display()
        )
    })?;
    let parent_sha = residual_state_sha256(&parent_head)?;
    let parent_proj_sha = proj.sha256.clone();

    // Load fit TRAIN decisions & features once
    let fit_decs_raw: Value = serde_json::from_str(&fs::read_to_string(
        fit_train_dir.join("all-decisions.json"),
    )?)?;
    let fit_decs_map: BTreeMap<String, Value> = fit_decs_raw
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("fit all-decisions.json must be an object"))?
        .iter()
        .map(|(k, v)| {
            assert_not_val_decision(k, v, "fit_train_dir")?;
            Ok((k.clone(), v.clone()))
        })
        .collect::<Result<_>>()?;
    let fit_feats_st = SafeTensorsFile::load(&fit_train_dir.join("input-features.safetensors"))?;
    let mut fit_feats: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (k, td) in &fit_feats_st.tensors {
        fit_feats.insert(k.clone(), td.as_f32()?);
    }

    let fit_pool = load_eval_pool(fit_train_dir, &proj)?;
    let mut oos_pools = Vec::with_capacity(eval_train_dirs.len());
    for ed in eval_train_dirs {
        oos_pools.push(load_eval_pool(ed, &proj)?);
    }

    let mut rows: Vec<Gen3DiagRow> = Vec::new();

    // Helper to record a row
    let mut eval_and_push = |label: String,
                             family: String,
                             head: &ResidualHead,
                             assoc_states: Option<&BTreeMap<String, DeltaRuleAssociativeState>>,
                             delta_rank: Option<usize>,
                             ridge_lambda: Option<f64>,
                             reweight_passes: Option<usize>,
                             assoc_gamma: Option<f32>,
                             assoc_alpha: Option<f32>,
                             frob: f64,
                             delta_frob: f64,
                             trunc_err: f64|
     -> Result<()> {
        let fit_score = evaluate_head_on_pool(head, assoc_states, &fit_pool, logit_scale)?;
        let mut oos_scores = Vec::with_capacity(oos_pools.len());
        let mut oos_rescued_hits = 0usize;
        let mut oos_rescued_total = 0usize;
        let mut oos_ok_flips = 0usize;
        let mut oos_net_proxy = 0isize;
        let mut solo_drift_max = fit_score.solo_drift_max_f64;

        for pool in &oos_pools {
            let sc = evaluate_head_on_pool(head, assoc_states, pool, logit_scale)?;
            oos_rescued_hits += sc.rescued_hits;
            oos_rescued_total += sc.rescued_total;
            oos_ok_flips += sc.ok_flips;
            oos_net_proxy += sc.net_proxy;
            solo_drift_max = solo_drift_max.max(sc.solo_drift_max_f64);
            oos_scores.push(sc);
        }
        let sha = residual_state_sha256(head)?;
        rows.push(Gen3DiagRow {
            label,
            family,
            effective_rank: head.rank,
            delta_rank,
            ridge_lambda,
            reweight_passes,
            associative_gamma: assoc_gamma,
            associative_alpha: assoc_alpha,
            residual_sha256: sha,
            frobenius_norm: frob,
            delta_frobenius_norm: delta_frob,
            sum_truncation_err: trunc_err,
            solo_drift_max_f64: solo_drift_max,
            fit_score,
            oos_scores,
            oos_rescued_hits,
            oos_rescued_total,
            oos_ok_flips,
            oos_net_proxy,
        });
        Ok(())
    };

    // 0. Baseline parent (`binary_child_2`, rank=12)
    let parent_frob: f64 = parent_head
        .routes
        .iter()
        .filter_map(|rt| parent_head.dense_route_weight_f64(rt))
        .map(|w| w.iter().map(|&x| x * x).sum::<f64>().sqrt())
        .sum();
    eval_and_push(
        "parent-binary-child-2-rank12".to_string(),
        "parent_baseline".to_string(),
        &parent_head,
        None,
        None,
        None,
        None,
        None,
        None,
        parent_frob,
        0.0,
        0.0,
    )?;

    // 1. Sweep additive-rank Gen-3 (`delta_rank ∈ {2, 4, 6}`, `lam ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}`,
    //    `reweight_passes ∈ {1, 3}`, `anchor_target = "zero"`, `orth_dw_k = 1`, aligned with R3b
    //    Gen-2 champion `routes = parent_head.routes`, `target_type = VMinusVc`, `w_ok = 3.0`,
    //    `ep_norm = None`)
    for &delta_rank in &[2usize, 4, 6] {
        for &reweight_passes in &[1usize, 3] {
            for &lam in &[1e-4_f64, 3e-4, 1e-3, 3e-3, 1e-2] {
                let ccfg = CompileConfig {
                    routes: parent_head.routes.clone(),
                    rank: None,
                    additive_delta_rank: Some(delta_rank),
                    w_ok: 3.0,
                    w_fail: 1.0,
                    ridge_lambda: lam,
                    max_frobenius_norm: None,
                    max_delta_frobenius_norm: None,
                    target_source: TargetSource::BinarySelfRollout,
                    target_type: TargetType::VMinusVc,
                    anchor_target: AnchorTarget::Zero,
                    anchor_scope: Some(AnchorScope::OkOnly),
                    binary_target_mode: BinaryTargetMode::SelfRollout,
                    ep_norm: EpNorm::None,
                    reweight_passes,
                    orth_dw_k: 1,
                    out_dir: None,
                    parent_projection_sha256: Some(parent_proj_sha.clone()),
                    parent_residual_sha256: Some(parent_sha.clone()),
                    ..CompileConfig::default()
                };
                let compiled = compile_role_residual_head(
                    &proj,
                    &fit_decs_map,
                    Some(&fit_feats),
                    &[],
                    None,
                    Some(&parent_head),
                    &ccfg,
                )?;
                let frob = compiled
                    .receipt
                    .get("totals")
                    .and_then(|t| t.get("frobenius_norm"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let delta_frob = compiled
                    .receipt
                    .get("delta_frobenius_norm")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let trunc_err = compiled
                    .receipt
                    .get("per_route_stats")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.values()
                            .filter_map(|v| {
                                v.get("sum_truncation_err")
                                    .or_else(|| v.get("truncation_err"))
                                    .and_then(Value::as_f64)
                            })
                            .sum::<f64>()
                    })
                    .unwrap_or(0.0);

                eval_and_push(
                    format!("gen3-dr{delta_rank}-rw{reweight_passes}-lam{lam:.0e}"),
                    "additive_rank_gen3".to_string(),
                    &compiled.head,
                    None,
                    Some(delta_rank),
                    Some(lam),
                    Some(reweight_passes),
                    None,
                    None,
                    frob,
                    delta_frob,
                    trunc_err,
                )?;
            }
        }
    }

    // 2. Sweep opt-in `#163` FP32 erase-before-write delta-rule associative residual on top of
    //    `binary_child_2` (`gamma ∈ {0.9, 0.95, 0.99, 1.0}`, `commit = false` frozen snapshot reads)
    for &gamma in &[0.9_f32, 0.95, 0.99, 1.0] {
        let assoc_states = fit_associative_states_from_train(&parent_head, &fit_pool, gamma)?;
        for &alpha in &[0.05_f32, 0.1, 0.25, 0.5, 1.0] {
            let mut h_assoc = parent_head.clone();
            h_assoc.associative_residual = DeltaRuleAssociativeConfig {
                enabled: true,
                gamma,
                alpha,
                normalize_keys: true,
            };
            eval_and_push(
                format!("assoc163-g{gamma:.2}-a{alpha:.2}"),
                "associative_163".to_string(),
                &h_assoc,
                Some(&assoc_states),
                None,
                None,
                None,
                Some(gamma),
                Some(alpha),
                parent_frob,
                0.0,
                0.0,
            )?;
        }
    }

    // 3. `#181` Surprise/margin-gated ablation directly over unanchored `#163` (`gamma = 0.90`):
    //    tests whether margin gating alone eliminates `#163`'s `+253` collateral flips, including
    //    the zero-initialized gate-clamp ablation (`gate = 0.0`).
    let assoc_g90_states = fit_associative_states_from_train(&parent_head, &fit_pool, 0.90)?;
    let assoc_g90_norm: f64 = assoc_g90_states.values().map(|s| s.frobenius_norm()).sum();
    for &(margin_thresh, gate) in &[
        (0.5_f32, 0.0_f32), // gate-clamp ablation (exact 0 drift vs parent)
        (0.25, 0.05),
        (0.25, 0.10),
        (0.25, 0.25),
        (0.50, 0.05),
        (0.50, 0.10),
        (0.50, 0.25),
        (1.00, 0.05),
        (1.00, 0.10),
        (1.00, 0.25),
        (2.00, 0.05),
        (2.00, 0.10),
    ] {
        let mut h_sg = parent_head.clone();
        h_sg.surprise_sidecar = SurpriseGatedSidecarConfig {
            enabled: true,
            gate,
            margin_threshold: margin_thresh,
            soft_margin_gate: true,
            gamma: 0.90,
            ok_anchor_lambda: 0.0,
            ridge_lambda: 1e-2,
            max_state_norm: None,
            normalize_keys: true,
        };
        eval_and_push(
            format!("sg163-m{margin_thresh:.2}-g{gate:.2}"),
            "surprise_gated_unanchored_163".to_string(),
            &h_sg,
            Some(&assoc_g90_states),
            None,
            None,
            None,
            Some(margin_thresh),
            Some(gate),
            parent_frob,
            assoc_g90_norm,
            0.0,
        )?;
    }

    // 4. `#181` Surprise/margin-gated `ok_multi`-anchored sidecar (closed-form anchored ridge
    //    with Frobenius state norm bound + zero-init gate-clamp ablation).
    for &ok_anchor_lam in &[1.0_f64, 3.0, 10.0] {
        let (anchored_states, state_norm) = fit_anchored_sidecar_states_from_train(
            &parent_head,
            &fit_pool,
            ok_anchor_lam,
            1e-2,
            Some(10.0),
        )?;
        for &(margin_thresh, gate) in &[
            (0.5_f32, 0.0_f32), // gate-clamp ablation
            (0.25, 0.25),
            (0.25, 0.50),
            (0.25, 1.00),
            (0.50, 0.25),
            (0.50, 0.50),
            (0.50, 1.00),
            (1.00, 0.25),
            (1.00, 0.50),
            (1.00, 1.00),
            (2.00, 0.25),
            (2.00, 0.50),
        ] {
            let mut h_anc = parent_head.clone();
            h_anc.surprise_sidecar = SurpriseGatedSidecarConfig {
                enabled: true,
                gate,
                margin_threshold: margin_thresh,
                soft_margin_gate: true,
                gamma: 0.95,
                ok_anchor_lambda: ok_anchor_lam,
                ridge_lambda: 1e-2,
                max_state_norm: Some(10.0),
                normalize_keys: true,
            };
            eval_and_push(
                format!("sg181-ok{ok_anchor_lam:.0}-m{margin_thresh:.2}-g{gate:.2}"),
                "surprise_gated_anchored_181".to_string(),
                &h_anc,
                Some(&anchored_states),
                None,
                Some(ok_anchor_lam),
                None,
                Some(margin_thresh),
                Some(gate),
                parent_frob,
                state_norm,
                0.0,
            )?;
        }
    }

    // 5. `#181` Observable phase-routed `obs_4phase` stacked additive-rank Gen-3
    //    (`step == 0` `init` vs `in_flight` vs `partial_known` vs `ready`, strictly default-off,
    //    inheriting `binary_child_2`'s `multi_root` weights per phase, `solo_drift == 0.0`).
    let obs_routes: Vec<String> = OBS_4PHASE_ROUTES.iter().map(|s| (*s).to_string()).collect();
    for &delta_rank in &[2usize, 4, 6] {
        for &reweight_passes in &[1usize, 3] {
            for &lam in &[1e-4_f64, 3e-4, 1e-3] {
                let ccfg = CompileConfig {
                    routes: obs_routes.clone(),
                    routing_mode: ResidualRoutingMode::Obs4Phase,
                    rank: None,
                    additive_delta_rank: Some(delta_rank),
                    w_ok: 3.0,
                    w_fail: 1.0,
                    ridge_lambda: lam,
                    max_frobenius_norm: None,
                    max_delta_frobenius_norm: None,
                    target_source: TargetSource::BinarySelfRollout,
                    target_type: TargetType::VMinusVc,
                    anchor_target: AnchorTarget::Zero,
                    anchor_scope: Some(AnchorScope::OkOnly),
                    binary_target_mode: BinaryTargetMode::SelfRollout,
                    ep_norm: EpNorm::None,
                    reweight_passes,
                    orth_dw_k: 0,
                    out_dir: None,
                    parent_projection_sha256: Some(parent_proj_sha.clone()),
                    parent_residual_sha256: Some(parent_sha.clone()),
                    ..CompileConfig::default()
                };
                let compiled = compile_role_residual_head(
                    &proj,
                    &fit_decs_map,
                    Some(&fit_feats),
                    &[],
                    None,
                    Some(&parent_head),
                    &ccfg,
                )?;
                let frob = compiled
                    .receipt
                    .get("totals")
                    .and_then(|t| t.get("frobenius_norm"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let delta_frob = compiled
                    .receipt
                    .get("delta_frobenius_norm")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let trunc_err = compiled
                    .receipt
                    .get("per_route_stats")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.values()
                            .filter_map(|v| {
                                v.get("sum_truncation_err")
                                    .or_else(|| v.get("truncation_err"))
                                    .and_then(Value::as_f64)
                            })
                            .sum::<f64>()
                    })
                    .unwrap_or(0.0);

                eval_and_push(
                    format!("obs4phase-dr{delta_rank}-rw{reweight_passes}-lam{lam:.0e}"),
                    "obs_4phase_gen3".to_string(),
                    &compiled.head,
                    None,
                    Some(delta_rank),
                    Some(lam),
                    Some(reweight_passes),
                    None,
                    None,
                    frob,
                    delta_frob,
                    trunc_err,
                )?;
            }
        }
    }

    let gw_diag = run_global_workspace_train_diag(&oos_pools)?;

    let rank_family = |fam: &str, exclude_zero_gate: bool| -> Vec<&Gen3DiagRow> {
        let mut v: Vec<&Gen3DiagRow> = rows
            .iter()
            .filter(|r| r.family == fam && (!exclude_zero_gate || r.associative_alpha != Some(0.0)))
            .collect();
        v.sort_by(|a, b| {
            b.oos_net_proxy
                .cmp(&a.oos_net_proxy)
                .then_with(|| b.oos_rescued_hits.cmp(&a.oos_rescued_hits))
                .then_with(|| a.oos_ok_flips.cmp(&b.oos_ok_flips))
                .then_with(|| a.delta_frobenius_norm.total_cmp(&b.delta_frobenius_norm))
        });
        v
    };

    let parent_row = rows.iter().find(|r| r.family == "parent_baseline").cloned();
    let additive_rows = rank_family("additive_rank_gen3", false);
    let assoc_rows = rank_family("associative_163", false);
    let sg163_rows = rank_family("surprise_gated_unanchored_163", true);
    let sg181_rows = rank_family("surprise_gated_anchored_181", true);
    let obs4_rows = rank_family("obs_4phase_gen3", false);

    let best_additive = additive_rows.first().copied().cloned();
    let best_assoc = assoc_rows.first().copied().cloned();
    let best_sg163 = sg163_rows.first().copied().cloned();
    let best_sg181 = sg181_rows.first().copied().cloned();
    let best_obs4 = obs4_rows.first().copied().cloned();

    let mut all_181: Vec<&Gen3DiagRow> = rows
        .iter()
        .filter(|r| match r.family.as_str() {
            "surprise_gated_unanchored_163" | "surprise_gated_anchored_181" => {
                r.associative_alpha != Some(0.0)
            }
            "obs_4phase_gen3" => true,
            _ => false,
        })
        .collect();
    all_181.sort_by(|a, b| {
        b.oos_net_proxy
            .cmp(&a.oos_net_proxy)
            .then_with(|| b.oos_rescued_hits.cmp(&a.oos_rescued_hits))
            .then_with(|| a.oos_ok_flips.cmp(&b.oos_ok_flips))
    });
    let best_181 = all_181.first().copied().cloned();

    let parent_oos_net = parent_row.as_ref().map_or(0, |r| r.oos_net_proxy);
    let parent_oos_rescued = parent_row.as_ref().map_or(0, |r| r.oos_rescued_hits);
    let oos_rescued_denom = parent_row
        .as_ref()
        .map_or(0, |r| r.oos_rescued_total)
        .max(1);
    let best_181_net_gain = best_181
        .as_ref()
        .map_or(0, |r| r.oos_net_proxy - parent_oos_net);
    let best_181_net_gain_pp = (best_181_net_gain as f64) * 100.0 / (oos_rescued_denom as f64);
    let best_181_rescued_gain_pp = best_181.as_ref().map_or(0.0, |r| {
        ((r.oos_rescued_hits as isize - parent_oos_rescued as isize) as f64) * 100.0
            / (oos_rescued_denom as f64)
    });
    let issue_181_beats_plus_5pp = best_181_net_gain_pp >= 5.0;

    let gate_clamp_rows: Vec<&Gen3DiagRow> = rows
        .iter()
        .filter(|r| {
            matches!(
                r.family.as_str(),
                "surprise_gated_unanchored_163" | "surprise_gated_anchored_181"
            ) && r.associative_alpha == Some(0.0)
        })
        .collect();
    let gate_clamp_ablation_ok = !gate_clamp_rows.is_empty()
        && gate_clamp_rows.iter().all(|r| {
            parent_row.as_ref().is_some_and(|p| {
                r.oos_net_proxy == p.oos_net_proxy
                    && r.oos_ok_flips == p.oos_ok_flips
                    && r.oos_rescued_hits == p.oos_rescued_hits
                    && r.solo_drift_max_f64 == 0.0
            })
        });

    let all_solo_zero = rows.iter().all(|r| r.solo_drift_max_f64 == 0.0);

    Ok(json!({
        "format": "rwkv-clm-gen3-train-diagnostics/1",
        "alpha_spent": 0.0,
        "val_reads": 0,
        "rules_choice_calls": 0,
        "plan_exec_weights_used": 0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "parent_dir": parent_dir.display().to_string(),
        "parent_residual_sha256": parent_sha,
        "parent_rank": parent_head.rank,
        "fit_pool": fit_pool.name,
        "oos_pools": oos_pools.iter().map(|p| json!({
            "name": p.name,
            "rescued_total": p.rescued_total,
            "ok_multi_total": p.ok_multi_total,
            "solo_total": p.solo_total,
        })).collect::<Vec<_>>(),
        "all_solo_drift_zero": all_solo_zero,
        "gate_clamp_ablation_ok": gate_clamp_ablation_ok,
        "parent_baseline": parent_row,
        "best_additive_gen3": best_additive,
        "best_associative_163": best_assoc,
        "best_surprise_gated_unanchored_163": best_sg163,
        "best_surprise_gated_anchored_181": best_sg181,
        "best_obs_4phase_gen3": best_obs4,
        "best_issue_181": best_181,
        "issue_181_best_oos_net_gain_pp": best_181_net_gain_pp,
        "issue_181_best_oos_rescued_gain_pp": best_181_rescued_gain_pp,
        "issue_181_beats_plus_5pp_over_parent": issue_181_beats_plus_5pp,
        "global_workspace_181": gw_diag,
        "top_5_additive_gen3": additive_rows.into_iter().take(5).cloned().collect::<Vec<_>>(),
        "top_5_associative_163": assoc_rows.into_iter().take(5).cloned().collect::<Vec<_>>(),
        "top_5_surprise_gated_anchored_181": sg181_rows.into_iter().take(5).cloned().collect::<Vec<_>>(),
        "top_5_obs_4phase_gen3": obs4_rows.into_iter().take(5).cloned().collect::<Vec<_>>(),
        "rows": rows,
    }))
}

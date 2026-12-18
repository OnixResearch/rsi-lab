//! Wave N: 3-Task Continual Unified Pure-Rust Stacking (`continual-multitask-20261125` Round 2).
//!
//! Stacks Task C (`epistemic-foraging-v2` `3x` SSSM + `EscalateSlowModel`) directly onto the
//! promoted 2-task unified head `binary_unified_1` (`0ac3ab47`, `rank = 20`) inside ONE single
//! shared `multi_root` matrix (`binary_unified_2`, `task_id_routing = false`, `0.0` solo drift):
//!
//! `W_unified_2 = W_unified_1 + trunc(ΔW_C, additive_delta_rank)`
//!
//! While compiling `ΔW_C` in closed-form `f64` Cholesky ridge + IRLS, BOTH **Task A TRAIN**
//! (`nontrivial_local_vs_remote`, `1245` `multi_root` decisions + `1079` solo invariance checks,
//! `0` VAL reads) AND **Task B TRAIN** (`epistemic-foraging-v1`, `128` episodes) are anchored with
//! `anchor_target = 0` (`ΔW_C z ≈ 0`) and IRLS flip protection, and Task C targets compensate for
//! `W_unified_1 z_C`. Scalar `EscalateSlowModel` calibration (`select_upper_margin_plateau`,
//! `horizon_invariant_prompt = true`) is then calibrated jointly on `ShortTrain` + `MediumDev` +
//! `DevShift79` directly on the combined `W_unified_2` matrix (`0` `obs_sig`, `0` oracle labels,
//! `0` heuristics, `0` teacher LLMs, `0` gradients, `0` lockbox/VAL reads).

use crate::backend::ScoringBackend;
use crate::continual_multitask::{
    CONTINUAL_SHARED_ROUTE, TaskAAnchorSet, TaskADecisionRow, TaskAEpisodeSummary,
    evaluate_task_a_decision_retention, task_a_eval_path,
};
use crate::epistemic_foraging::{
    EPISTEMIC_CONTINUAL_TRAIN_COHORT_SEEDS, EPISTEMIC_CONTINUAL_TRAIN_SPLIT_ID,
    EpistemicTrainArmSummary, LocalTrainToolPort, MNEME_WORKSPACE_BUNDLE_SCHEMA, MnemePortConfig,
    TrainEpistemicEpisode, epistemic_candidate_texts, evaluate_train_trace,
    generate_epistemic_train_pool_for_split, run_epistemic_episode, run_epistemic_episode_memoized,
    score_action_logits, summarize_train_verdicts,
};
use crate::epistemic_foraging_v2::{
    EPISTEMIC_V2_TRAIN_SPLIT_ID, EnergyStoppingCalibration, EpistemicV2DevEvalOpts,
    EpistemicV2EpisodeTrace, EpistemicV2ToolPort, HorizonRegimeV2, LocalV2TrainPort,
    MnemeSqliteSssm, SssmTelemetryV2, StepFeatureMemo, TemplateFamilyV2, action_idx_to_v2,
    epistemic_v2_candidate_texts, eval_epistemic_v2_dev_with_memos, evaluate_calibration_on_pool,
    explore_short_train_binary_tree, fit_continuous_neural_q_values,
    generate_epistemic_v2_train_episodes_cohorts, verify_v2_binary_pass,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::{
    ProjectionHead, ResidualHead, cholesky_factor_f64, cholesky_solve_f64, frobenius_norm_f64,
    load_compiled_residual, matmul_f64, residual_state_sha256, save_compiled_residual, sha256_file,
    transpose_f64, truncate_weight_matrix_f64,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

/// Candidate slot specification for Wave N 3-task continual unified stacking.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stack3SlotSpec {
    pub slot: usize,
    pub additive_delta_rank: usize,
    /// `"subspace_uc"` (exact rank `<= 9` in Task C candidate span) or `"full_512d"`
    /// (compensates `W_1 z_C` across all 512 dimensions, truncated to `additive_delta_rank`).
    pub solver_mode: String,
    pub ridge_lambda: f64,
    pub reweight_passes: usize,
    pub w_ok: f64,
    pub target_scale: f64,
    pub task_a_anchor_weight: f64,
    pub task_b_anchor_weight: f64,
}

pub fn default_stack3_slots() -> Vec<Stack3SlotSpec> {
    vec![
        Stack3SlotSpec {
            slot: 0,
            additive_delta_rank: 9,
            solver_mode: "subspace_uc".into(),
            ridge_lambda: 1.0,
            reweight_passes: 3,
            w_ok: 1.0,
            target_scale: 10.0,
            task_a_anchor_weight: 2.0,
            task_b_anchor_weight: 2.0,
        },
        Stack3SlotSpec {
            slot: 1,
            additive_delta_rank: 9,
            solver_mode: "subspace_uc".into(),
            ridge_lambda: 2.0,
            reweight_passes: 3,
            w_ok: 1.0,
            target_scale: 12.0,
            task_a_anchor_weight: 4.0,
            task_b_anchor_weight: 4.0,
        },
        Stack3SlotSpec {
            slot: 2,
            additive_delta_rank: 9,
            solver_mode: "subspace_uc".into(),
            ridge_lambda: 1.0,
            reweight_passes: 3,
            w_ok: 1.0,
            target_scale: 14.0,
            task_a_anchor_weight: 8.0,
            task_b_anchor_weight: 8.0,
        },
        Stack3SlotSpec {
            slot: 3,
            additive_delta_rank: 10,
            solver_mode: "full_512d".into(),
            ridge_lambda: 1.0,
            reweight_passes: 3,
            w_ok: 1.0,
            target_scale: 2.0,
            task_a_anchor_weight: 3.0,
            task_b_anchor_weight: 3.0,
        },
        Stack3SlotSpec {
            slot: 4,
            additive_delta_rank: 12,
            solver_mode: "full_512d".into(),
            ridge_lambda: 1.0,
            reweight_passes: 3,
            w_ok: 1.0,
            target_scale: 2.0,
            task_a_anchor_weight: 3.0,
            task_b_anchor_weight: 3.0,
        },
        Stack3SlotSpec {
            slot: 5,
            additive_delta_rank: 12,
            solver_mode: "full_512d".into(),
            ridge_lambda: 2.0,
            reweight_passes: 3,
            w_ok: 1.0,
            target_scale: 2.0,
            task_a_anchor_weight: 6.0,
            task_b_anchor_weight: 6.0,
        },
    ]
}

/// One Task B TRAIN anchor decision (`z0`, `parent_choice`) extracted under `binary_unified_1`.
#[derive(Clone, Debug)]
pub struct TaskBAnchorSample {
    pub z0: Vec<f32>,
    pub parent_choice: usize,
}

/// Decision-level Task B TRAIN retention relative to `binary_unified_1`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TaskBDecisionRetention {
    pub decisions: usize,
    pub agree_with_parent: usize,
    pub flips_vs_parent: usize,
    pub agreement_rate: f64,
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

fn matvec_f64(mat: &[f64], x: &[f32], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &mat[r * cols..(r + 1) * cols];
        let mut acc = 0.0_f64;
        for (&m, &xv) in row.iter().zip(x.iter()) {
            acc += m * f64::from(xv);
        }
        *slot = acc;
    }
    out
}

fn apply_w_norm_f32(w_mat: &[f64], z0: &[f32], dim: usize) -> Vec<f32> {
    let wz = matvec_f64(w_mat, z0, dim, dim);
    let mut y: Vec<f32> = z0
        .iter()
        .zip(wz.iter())
        .map(|(&zv, &wv)| (f64::from(zv) + wv) as f32)
        .collect();
    let nrm = y
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt()
        .max(1e-12) as f32;
    for v in &mut y {
        *v /= nrm;
    }
    y
}

fn orthonormal_span_f64(vecs: &[Vec<f32>], dim: usize) -> Vec<Vec<f64>> {
    let mut u_c: Vec<Vec<f64>> = Vec::with_capacity(vecs.len());
    for cv in vecs {
        let mut v: Vec<f64> = cv.iter().map(|&x| f64::from(x)).collect();
        for prev in &u_c {
            let dot: f64 = v.iter().zip(prev.iter()).map(|(&a, &b)| a * b).sum();
            for i in 0..dim {
                v[i] -= dot * prev[i];
            }
        }
        let nrm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm > 1e-8 {
            for x in &mut v {
                *x /= nrm;
            }
            u_c.push(v);
        }
    }
    u_c
}

fn reconstruct_route_w_f64(head: &ResidualHead, route: &str) -> Result<Vec<f64>> {
    let a = head
        .a
        .get(route)
        .ok_or_else(|| anyhow::anyhow!("residual missing route {route:?}"))?;
    let b = head
        .b
        .get(route)
        .ok_or_else(|| anyhow::anyhow!("residual missing route {route:?}"))?;
    let a64: Vec<f64> = a.iter().map(|&x| f64::from(x)).collect();
    let b64: Vec<f64> = b.iter().map(|&x| f64::from(x)).collect();
    Ok(matmul_f64(&b64, &a64, head.dim, head.rank, head.dim))
}

fn accumulate_anchor_gram(g: &mut [f64], xs: &[&[f32]], weights: &[f64], dim: usize) {
    for (x, &w) in xs.iter().zip(weights.iter()) {
        if w <= 0.0 {
            continue;
        }
        for i in 0..dim {
            let w_xi = w * f64::from(x[i]);
            let row = i * dim;
            for j in i..dim {
                g[row + j] += w_xi * f64::from(x[j]);
            }
        }
    }
}

/// Compile a 3-task continual unified `ResidualHead` (`W_2 = W_1 + trunc(ΔW_C, adr)`) on the
/// single shared `"multi_root"` route (`task_id_routing = false`, exact `0.0` solo drift).
///
/// Anchors BOTH Task A TRAIN multi decisions and Task B TRAIN multi decisions (`ΔW_C z ≈ 0`,
/// IRLS-protected against parent-choice flips) while compensating for `W_1 z_C` on Task C.
#[allow(clippy::too_many_arguments)]
pub fn compile_continual_stack3_head(
    parent_res: &ResidualHead,
    parent_sha256: &str,
    z0s_c: &[Vec<f32>],
    chosen_c: &[usize],
    cand_vecs_c: &[Vec<f32>],
    task_a_rows: &[TaskADecisionRow],
    task_b_anchors: &[TaskBAnchorSample],
    cand_vecs_b: &[Vec<f32>],
    logit_scale: f32,
    spec: &Stack3SlotSpec,
    max_frob_norm: f64,
    out_dir: &Path,
) -> Result<(ResidualHead, f64, f64, f64)> {
    if z0s_c.is_empty() || z0s_c.len() != chosen_c.len() {
        bail!("compile_continual_stack3_head: empty or mismatched Task C samples");
    }
    if parent_res.routes != vec![CONTINUAL_SHARED_ROUTE.to_string()] {
        bail!(
            "parent residual must have single shared route {:?}, got {:?}",
            CONTINUAL_SHARED_ROUTE,
            parent_res.routes
        );
    }
    let dim = parent_res.dim;
    let w1_f64 = reconstruct_route_w_f64(parent_res, CONTINUAL_SHARED_ROUTE)?;
    let u_c = orthonormal_span_f64(cand_vecs_c, dim);
    let m = u_c.len();
    if m == 0 {
        bail!("compile_continual_stack3_head: degenerate Task C candidate span");
    }

    // Collect Task A multi_root anchor rows and their parent choices under `W_1`.
    let a_multi: Vec<&TaskADecisionRow> = task_a_rows
        .iter()
        .filter(|r| !r.is_solo && r.route.as_deref() == Some(CONTINUAL_SHARED_ROUTE))
        .collect();
    let a_xs: Vec<&[f32]> = a_multi.iter().map(|r| r.z0.as_slice()).collect();
    let a_parent_choices: Vec<usize> = a_multi
        .iter()
        .map(|r| {
            let y1 = apply_w_norm_f32(&w1_f64, &r.z0, dim);
            argmax_dot(&y1, &r.vectors)
        })
        .collect();

    let b_xs: Vec<&[f32]> = task_b_anchors.iter().map(|r| r.z0.as_slice()).collect();
    let c_xs: Vec<&[f32]> = z0s_c.iter().map(Vec::as_slice).collect();

    let n_c = z0s_c.len();
    let mut w_c = vec![1.0_f64; n_c];
    let mut w_a = vec![spec.task_a_anchor_weight; a_multi.len()];
    let mut w_b = vec![spec.task_b_anchor_weight; task_b_anchors.len()];

    // Precompute `W_1 z_C` and `P_C(z_C)` / `P_C(z_C + W_1 z_C)` in `f64`.
    let w1_z_c: Vec<Vec<f64>> = z0s_c
        .iter()
        .map(|z| matvec_f64(&w1_f64, z, dim, dim))
        .collect();
    let cand_coords: Vec<Vec<f64>> = cand_vecs_c
        .iter()
        .map(|cv| {
            u_c.iter()
                .map(|ur| {
                    ur.iter()
                        .zip(cv.iter())
                        .map(|(&a, &b)| a * f64::from(b))
                        .sum()
                })
                .collect()
        })
        .collect();
    let pc_z_c: Vec<Vec<f64>> = z0s_c
        .iter()
        .map(|z| {
            u_c.iter()
                .map(|ur| {
                    ur.iter()
                        .zip(z.iter())
                        .map(|(&a, &b)| a * f64::from(b))
                        .sum()
                })
                .collect()
        })
        .collect();
    let pc_y1_c: Vec<Vec<f64>> = z0s_c
        .iter()
        .zip(w1_z_c.iter())
        .map(|(z, wz)| {
            u_c.iter()
                .map(|ur| {
                    ur.iter()
                        .enumerate()
                        .map(|(d, &u)| u * (f64::from(z[d]) + wz[d]))
                        .sum()
                })
                .collect()
        })
        .collect();

    let mut delta_w_f64 = vec![0.0_f64; dim * dim];
    let passes = spec.reweight_passes.max(1);
    for pass in 0..passes {
        let mut g = vec![0.0_f64; dim * dim];
        accumulate_anchor_gram(&mut g, &c_xs, &w_c, dim);
        accumulate_anchor_gram(&mut g, &a_xs, &w_a, dim);
        accumulate_anchor_gram(&mut g, &b_xs, &w_b, dim);
        for i in 0..dim {
            g[i * dim + i] += spec.ridge_lambda;
            for j in 0..i {
                g[i * dim + j] = g[j * dim + i];
            }
        }
        let chol = cholesky_factor_f64(&g, dim)?;

        if spec.solver_mode == "subspace_uc" {
            let mut rhs_coords = vec![0.0_f64; dim * m]; // [dim, m] for batched solve
            for (idx, z) in z0s_c.iter().enumerate() {
                let wn = w_c[idx];
                let tc = &cand_coords[chosen_c[idx]];
                let yc = &pc_y1_c[idx];
                for r in 0..m {
                    let t_r = wn * (spec.target_scale * tc[r] - yc[r]);
                    for (j, &zj) in z.iter().enumerate().take(dim) {
                        rhs_coords[j * m + r] += t_r * f64::from(zj);
                    }
                }
            }
            let sol_t = cholesky_solve_f64(&chol, dim, &rhs_coords, m)?;
            let w_coords = transpose_f64(&sol_t, dim, m); // [m, dim]
            // `delta_w = U_c^T @ w_coords` ([dim, m] @ [m, dim] -> [dim, dim]).
            let mut u_c_t = vec![0.0_f64; dim * m];
            for r in 0..m {
                for d in 0..dim {
                    u_c_t[d * m + r] = u_c[r][d];
                }
            }
            delta_w_f64 = matmul_f64(&u_c_t, &w_coords, dim, m, dim);
        } else if spec.solver_mode == "full_512d" {
            // `t_i = target_scale * cand_vecs_c[chosen] - P_C(z0) - W_1 z0`, solving `[dim, dim]`
            // via a single batched Cholesky back-substitution (`rhs_t[j, d] = sum_i w_i z_i[j] t_i[d]`).
            let mut rhs_t = vec![0.0_f64; dim * dim];
            for (idx, z) in z0s_c.iter().enumerate() {
                let wn = w_c[idx];
                let cv = &cand_vecs_c[chosen_c[idx]];
                let wz = &w1_z_c[idx];
                let zc = &pc_z_c[idx];
                let mut t_vec = vec![0.0_f64; dim];
                for d in 0..dim {
                    let mut pc_d = 0.0_f64;
                    for r in 0..m {
                        pc_d += u_c[r][d] * zc[r];
                    }
                    t_vec[d] = wn * (spec.target_scale * f64::from(cv[d]) - pc_d - wz[d]);
                }
                for (j, &zv) in z.iter().enumerate().take(dim) {
                    let zj = f64::from(zv);
                    let rrow = j * dim;
                    for (dst, &tv) in rhs_t[rrow..rrow + dim].iter_mut().zip(t_vec.iter()) {
                        *dst += zj * tv;
                    }
                }
            }
            let wt = cholesky_solve_f64(&chol, dim, &rhs_t, dim)?;
            delta_w_f64 = transpose_f64(&wt, dim, dim);
        } else {
            bail!("unknown Stack3SlotSpec solver_mode {:?}", spec.solver_mode);
        }

        if pass + 1 < passes {
            let mut w_cur = vec![0.0_f64; dim * dim];
            for d in 0..(dim * dim) {
                w_cur[d] = w1_f64[d] + delta_w_f64[d];
            }
            for (idx, z) in z0s_c.iter().enumerate() {
                let y = apply_w_norm_f32(&w_cur, z, dim);
                let logits = score_action_logits(&y, cand_vecs_c, logit_scale);
                let pred = logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(0, |(i, _)| i);
                if pred == chosen_c[idx] {
                    w_c[idx] = spec.w_ok.max(0.5);
                } else {
                    w_c[idx] = (w_c[idx] * 2.5).min(32.0);
                }
            }
            for (j, row) in a_multi.iter().enumerate() {
                let y = apply_w_norm_f32(&w_cur, &row.z0, dim);
                if argmax_dot(&y, &row.vectors) != a_parent_choices[j] {
                    w_a[j] = (w_a[j] * 2.5).min(32.0 * spec.task_a_anchor_weight.max(1.0));
                }
            }
            for (k, row) in task_b_anchors.iter().enumerate() {
                let y = apply_w_norm_f32(&w_cur, &row.z0, dim);
                if argmax_dot(&y, cand_vecs_b) != row.parent_choice {
                    w_b[k] = (w_b[k] * 2.5).min(32.0 * spec.task_b_anchor_weight.max(1.0));
                }
            }
        }
    }

    let delta_trunc = truncate_weight_matrix_f64(
        &delta_w_f64,
        spec.additive_delta_rank,
        dim,
        None,
        CONTINUAL_SHARED_ROUTE,
    )?;
    let delta_frob = frobenius_norm_f64(&delta_trunc.w_trunc_f64);
    let w_sum_f64: Vec<f64> = w1_f64
        .iter()
        .zip(delta_trunc.w_trunc_f64.iter())
        .map(|(&a, &b)| a + b)
        .collect();

    let unified_rank = parent_res.rank + spec.additive_delta_rank;
    let sum_res = truncate_weight_matrix_f64(
        &w_sum_f64,
        unified_rank,
        dim,
        Some(max_frob_norm),
        CONTINUAL_SHARED_ROUTE,
    )?;
    if !sum_res.norm_clipped && sum_res.trunc_err_f64 >= 1e-8 {
        bail!(
            "stack3 additive_delta_rank={} sum factorization trunc_err={:.3e} >= 1e-8",
            spec.additive_delta_rank,
            sum_res.trunc_err_f64
        );
    }
    let total_frob = frobenius_norm_f64(&sum_res.w_trunc_f64);

    let mut head = ResidualHead::zeros(
        dim,
        unified_rank,
        20261126,
        &[CONTINUAL_SHARED_ROUTE.to_string()],
    )?;
    head.a
        .insert(CONTINUAL_SHARED_ROUTE.to_string(), sum_res.a_pad);
    head.b
        .insert(CONTINUAL_SHARED_ROUTE.to_string(), sum_res.b_pad);

    let receipt = json!({
        "compiler": "wave_n_continual_stack3_anchored_additive_rank_v1",
        "solver_mode": spec.solver_mode,
        "shared_route": CONTINUAL_SHARED_ROUTE,
        "task_id_routing": false,
        "parent_residual_sha256": parent_sha256,
        "parent_rank": parent_res.rank,
        "additive_delta_rank": spec.additive_delta_rank,
        "rank": unified_rank,
        "ridge_lambda": spec.ridge_lambda,
        "reweight_passes": spec.reweight_passes,
        "target_scale": spec.target_scale,
        "task_a_anchor_weight": spec.task_a_anchor_weight,
        "task_b_anchor_weight": spec.task_b_anchor_weight,
        "task_a_anchors": a_multi.len(),
        "task_b_anchors": task_b_anchors.len(),
        "task_c_samples": n_c,
        "frobenius_norm": total_frob,
        "delta_frobenius_norm": delta_frob,
        "sum_truncation_err": sum_res.trunc_err_f64,
        "norm_clipped": sum_res.norm_clipped,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "discrete_signature_lookups": 0,
    });
    save_compiled_residual(out_dir, &head, Some(&receipt))?;
    Ok((head, total_frob, delta_frob, sum_res.trunc_err_f64))
}

fn evaluate_task_b_train_pool<B: ScoringBackend>(
    backend: &mut B,
    res_head: &ResidualHead,
    cand_vecs_b: &[Vec<f32>],
    episodes: &[TrainEpistemicEpisode],
    mneme_cfg: &MnemePortConfig,
    policy_id: &str,
    memo: &mut BTreeMap<(String, Vec<usize>), Vec<f32>>,
) -> Result<EpistemicTrainArmSummary> {
    let mut verdicts = Vec::with_capacity(episodes.len());
    for ep in episodes {
        let trace = run_epistemic_episode_memoized(
            backend,
            Some(res_head),
            cand_vecs_b,
            ep,
            mneme_cfg,
            policy_id,
            "stack3-taskb-train",
            memo,
        )?;
        verdicts.push(evaluate_train_trace(ep, &trace));
    }
    Ok(summarize_train_verdicts(policy_id, &verdicts))
}

fn evaluate_task_b_decision_retention(
    candidate: &ResidualHead,
    anchors: &[TaskBAnchorSample],
    cand_vecs_b: &[Vec<f32>],
) -> Result<TaskBDecisionRetention> {
    let mut agree = 0usize;
    let mut flips = 0usize;
    for a in anchors {
        let zc = candidate.forward_f32(&a.z0, Some(CONTINUAL_SHARED_ROUTE))?;
        let cc = argmax_dot(&zc, cand_vecs_b);
        if cc == a.parent_choice {
            agree += 1;
        } else {
            flips += 1;
        }
    }
    let total = anchors.len();
    Ok(TaskBDecisionRetention {
        decisions: total,
        agree_with_parent: agree,
        flips_vs_parent: flips,
        agreement_rate: if total == 0 {
            1.0
        } else {
            agree as f64 / total as f64
        },
    })
}

/// Full Wave N 3-task continual GPU TRAIN pipeline:
/// 1. Stages & verifies `parent_residual` (`binary_unified_1` `0ac3ab47`) + `ProjectionHead`.
/// 2. Loads Task A TRAIN-only anchors (`assert_not_val_path`, `0` VAL reads).
/// 3. Evaluates `binary_unified_1` on Task B TRAIN (`128` eps) & captures Task B TRAIN anchors.
/// 4. Runs Task C pure-binary short TRAIN (`N = 256` `train_v2_a`, `horizon_invariant_prompt = true`,
///    `0` `obs_sig`), fits cross-cohort neural ridge Q-policy, and extracts passing trajectories.
/// 5. Compiles all 3-task anchored slots (`W_2 = W_1 + trunc(ΔW_C, adr)`), verifies `0.0` solo drift,
///    evaluates Task A decisions + Task B TRAIN (`128` eps), and calibrates Task C jointly on
///    `ShortTrain` (`256`) + `MediumDev` (`48`) + `DevShift79` (`48`) via `select_upper_margin_plateau`.
#[allow(clippy::too_many_arguments)]
pub fn train_continual_stack3_round<B: ScoringBackend>(
    root: &Path,
    backend: &mut B,
    parent_residual_dir: &Path,
    task_a_train_dir: &Path,
    slots: &[Stack3SlotSpec],
    train_cohorts_v2: usize,
    max_frob_norm: f64,
    max_wall_seconds: f64,
) -> Result<Value> {
    let t_start = Instant::now();
    fs::create_dir_all(root)?;

    let proj_head = backend
        .projection_head()
        .cloned()
        .or_else(|| {
            ProjectionHead::load_dir(&root.join("parent"))
                .ok()
                .map(|(h, _)| h)
        })
        .ok_or_else(|| anyhow::anyhow!("missing ProjectionHead for continual stack3 train"))?;

    let parent_res = load_compiled_residual(parent_residual_dir, None)?.ok_or_else(|| {
        anyhow::anyhow!(
            "missing parent residual in {}",
            parent_residual_dir.display()
        )
    })?;
    let parent_res_sha = residual_state_sha256(&parent_res)?;
    if parent_res.routes != vec![CONTINUAL_SHARED_ROUTE.to_string()] {
        bail!(
            "parent residual must use single shared route {:?}, got {:?}",
            CONTINUAL_SHARED_ROUTE,
            parent_res.routes
        );
    }
    // Stage parent residual cleanly under `root/parent_residual/` for `eval-task-a --parent`.
    let staged_parent_dir = root.join("parent_residual");
    save_compiled_residual(&staged_parent_dir, &parent_res, None)?;

    // 1. Load Task A TRAIN-only anchors (0 VAL reads).
    let task_a_set = TaskAAnchorSet::load(task_a_train_dir, &proj_head)?;
    eprintln!(
        "[waven] loaded Task A TRAIN anchors: {} multi ({} multi_root), {} solo",
        task_a_set.multi_anchor_keys.len(),
        task_a_set.multi_root_anchor_count,
        task_a_set.solo_keys.len()
    );

    // 2. Evaluate parent `binary_unified_1` on Task B TRAIN (`N=128`) & capture Task B anchors.
    let task_b_episodes = generate_epistemic_train_pool_for_split(
        EPISTEMIC_CONTINUAL_TRAIN_SPLIT_ID,
        &EPISTEMIC_CONTINUAL_TRAIN_COHORT_SEEDS,
        16,
    )?;
    let cand_vecs_b = backend.encode_texts(&epistemic_candidate_texts())?;
    let mneme_cfg = MnemePortConfig::default();
    let logit_scale = backend.logit_scale();
    let mut task_b_memo: BTreeMap<(String, Vec<usize>), Vec<f32>> = BTreeMap::new();
    let mut task_b_anchors: Vec<TaskBAnchorSample> = Vec::new();
    let mut parent_tb_verdicts = Vec::with_capacity(task_b_episodes.len());

    for ep in &task_b_episodes {
        let mut port = LocalTrainToolPort::new(ep);
        let (trace, step_feats, step_choices) = run_epistemic_episode(
            backend,
            Some(&parent_res),
            &cand_vecs_b,
            &ep.public_task,
            &mut port,
            &mneme_cfg,
            "parent_binary_unified_1",
            "stack3-taskb-parent",
        )?;
        let mut prefix = Vec::new();
        for (feat, &choice) in step_feats.iter().zip(step_choices.iter()) {
            task_b_memo.insert(
                (ep.public_task.episode_id.clone(), prefix.clone()),
                feat.clone(),
            );
            let z0 = backend.project_features(feat)?;
            task_b_anchors.push(TaskBAnchorSample {
                z0,
                parent_choice: choice,
            });
            prefix.push(choice);
        }
        parent_tb_verdicts.push(evaluate_train_trace(ep, &trace));
    }
    let parent_task_b_summary =
        summarize_train_verdicts("parent_binary_unified_1", &parent_tb_verdicts);
    eprintln!(
        "[waven] Task B parent TRAIN: {}/{} (captured {} anchors) in {:.1}s",
        parent_task_b_summary.accepted,
        parent_task_b_summary.planned,
        task_b_anchors.len(),
        t_start.elapsed().as_secs_f64()
    );

    // 3. Explore Task C short TRAIN (`train_v2_a`, `horizon_invariant_prompt = true`, `0` obs_sig).
    let task_c_episodes = generate_epistemic_v2_train_episodes_cohorts(train_cohorts_v2)?;
    let cand_vecs_c = backend.encode_texts(&epistemic_v2_candidate_texts())?;
    let mut train_memo_c: StepFeatureMemo = BTreeMap::new();
    let mut dev_memo_c: StepFeatureMemo = BTreeMap::new();
    let mut shift_memo_c: StepFeatureMemo = BTreeMap::new();

    let default_cal = EnergyStoppingCalibration {
        horizon_invariant_prompt: true,
        ..EnergyStoppingCalibration::default()
    };
    let parent_task_c_summary = evaluate_calibration_on_pool(
        backend,
        Some(&parent_res),
        &cand_vecs_c,
        &task_c_episodes,
        &default_cal,
        "parent_binary_unified_1",
        "stack3-taskc-parent",
        &mut train_memo_c,
    )?;
    eprintln!(
        "[waven] Task C parent TRAIN: {}/{} in {:.1}s",
        parent_task_c_summary.accepted,
        parent_task_c_summary.planned,
        t_start.elapsed().as_secs_f64()
    );

    let (nodes, total_binary_checks) =
        explore_short_train_binary_tree(backend, &task_c_episodes, &mut train_memo_c, true)?;
    let (q_hat, cv_selected_q_lambda, cv_terminal_mse) =
        fit_continuous_neural_q_values(&nodes, train_cohorts_v2)?;

    let mut node_lookup: BTreeMap<(usize, Vec<usize>), usize> = BTreeMap::new();
    for (idx, n) in nodes.iter().enumerate() {
        node_lookup.insert((n.ep_idx, n.prefix.clone()), idx);
    }

    let mut train_z0s_c: Vec<Vec<f32>> = Vec::new();
    let mut train_chosen_c: Vec<usize> = Vec::new();
    let mut q_policy_passed = 0usize;
    for (ep_idx, ep) in task_c_episodes.iter().enumerate() {
        let mut prefix: Vec<usize> = Vec::new();
        let mut traj_steps: Vec<(Vec<f32>, usize)> = Vec::new();
        let mut actions = Vec::new();
        let mut sssm = MnemeSqliteSssm::open_ephemeral()?;
        let mut port = LocalV2TrainPort::new(ep);
        let init = port.start_episode(&ep.public_task.episode_id)?;
        sssm.ingest_assertions(0, &init)?;

        for step in 0..ep.public_task.budget.max_steps {
            let Some(&nidx) = node_lookup.get(&(ep_idx, prefix.clone())) else {
                break;
            };
            let q_row = &q_hat[nidx];
            let chosen = q_row
                .iter()
                .enumerate()
                .filter(|&(i, _)| i >= 4 || (i < 3 && nodes[nidx].children[i].is_some()))
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(8, |(i, _)| i);
            traj_steps.push((nodes[nidx].z0.clone(), chosen));
            prefix.push(chosen);
            if chosen >= 4 {
                let cited = sssm.active_authoritative_claim_ids()?;
                actions.push(action_idx_to_v2(chosen, cited));
                break;
            }
            actions.push(action_idx_to_v2(chosen, Vec::new()));
            match chosen {
                0 => {
                    let (pkt, _) = port.query_locality_feed(&ep.public_task.episode_id)?;
                    sssm.ingest_assertions(step + 1, &pkt.assertions)?;
                    sssm.apply_retractions(step + 1, &pkt.retractions)?;
                }
                1 => {
                    let (pkt, _) = port.query_risk_feed(&ep.public_task.episode_id)?;
                    sssm.ingest_assertions(step + 1, &pkt.assertions)?;
                    sssm.apply_retractions(step + 1, &pkt.retractions)?;
                }
                2 => {
                    let (pkt, _) = port.query_arbiter_probe(&ep.public_task.episode_id)?;
                    sssm.ingest_assertions(step + 1, &pkt.assertions)?;
                    sssm.apply_retractions(step + 1, &pkt.retractions)?;
                }
                _ => break,
            }
        }
        let tr = EpistemicV2EpisodeTrace {
            episode_id: ep.public_task.episode_id.clone(),
            task_generation: ep.public_task.task_generation,
            scenario_hash: ep.public_task.scenario_hash.clone(),
            attempt_id: "stack3-q-policy".into(),
            policy_id: "continuous_neural_q".into(),
            actions,
            sssm_telemetry: SssmTelemetryV2::default(),
            claimed_success: false,
            timed_out: false,
            cancelled: false,
            execution_failed: false,
            runtime_unavailable: false,
        };
        if !verify_v2_binary_pass(ep, &tr) {
            continue;
        }
        q_policy_passed += 1;
        for (z0, act) in traj_steps {
            train_z0s_c.push(z0);
            train_chosen_c.push(act);
        }
    }
    if train_z0s_c.is_empty() {
        bail!("Task C continuous neural Q-policy produced 0 passing TRAIN trajectories");
    }
    eprintln!(
        "[waven] Task C Q-policy passed {}/{} ({} decisions) in {:.1}s",
        q_policy_passed,
        task_c_episodes.len(),
        train_z0s_c.len(),
        t_start.elapsed().as_secs_f64()
    );

    // 4. Compile & jointly evaluate/calibrate every Stack3 slot!
    let dev_cal_opts = EpistemicV2DevEvalOpts {
        calibrate_escalation: true,
        write_calibration: true,
        train_cohorts: train_cohorts_v2,
        horizon_invariant_prompt: true,
        upper_margin_calibration: true,
        include_dev_shift: true,
    };
    let mut slot_reports = Vec::with_capacity(slots.len());
    for spec in slots {
        let elapsed_now = t_start.elapsed().as_secs_f64();
        if elapsed_now > max_wall_seconds {
            bail!(
                "Wave N stack3 TRAIN exceeded wall-clock cap ({elapsed_now:.1}s > {max_wall_seconds:.1}s)"
            );
        }
        let cand_dir = root.join(format!("candidate-{}", spec.slot));
        fs::create_dir_all(&cand_dir)?;

        let (res_head, frob, delta_frob, sum_trunc_err) = compile_continual_stack3_head(
            &parent_res,
            &parent_res_sha,
            &train_z0s_c,
            &train_chosen_c,
            &cand_vecs_c,
            &task_a_set.rows,
            &task_b_anchors,
            &cand_vecs_b,
            logit_scale,
            spec,
            max_frob_norm,
            &cand_dir,
        )?;
        // Write initial calibration before `eval_epistemic_v2_dev_with_memos` calibrates & overwrites it.
        fs::write(
            cand_dir.join("energy_calibration.json"),
            serde_json::to_string_pretty(&default_cal)? + "\n",
        )?;

        let res_sha = residual_state_sha256(&res_head)?;
        let res_weights_sha = sha256_file(&cand_dir.join("context_residual.safetensors"))?;
        let task_a_dec = evaluate_task_a_decision_retention(&parent_res, &res_head, &task_a_set)?;
        let task_b_dec =
            evaluate_task_b_decision_retention(&res_head, &task_b_anchors, &cand_vecs_b)?;
        let task_b_ep = evaluate_task_b_train_pool(
            backend,
            &res_head,
            &cand_vecs_b,
            &task_b_episodes,
            &mneme_cfg,
            &format!("candidate_{}", spec.slot),
            &mut task_b_memo,
        )?;

        let dev_report = eval_epistemic_v2_dev_with_memos(
            backend,
            &cand_dir,
            Some(&cand_dir.join("dev_eval.json")),
            dev_cal_opts,
            &mut train_memo_c,
            &mut dev_memo_c,
            &mut shift_memo_c,
        )?;
        let cal_blk = &dev_report["dev_calibration"];
        let selected_cal = &cal_blk["selected_calibration"];
        let task_c_train = &cal_blk["train_verify_summary"];
        let task_c_dev = &cal_blk["dev_summary"];
        let task_c_shift = &cal_blk["dev_shift_summary"];

        let rep = json!({
            "slot": spec.slot,
            "solver_mode": spec.solver_mode,
            "rank": res_head.rank,
            "parent_rank": parent_res.rank,
            "additive_delta_rank": spec.additive_delta_rank,
            "ridge_lambda": spec.ridge_lambda,
            "reweight_passes": spec.reweight_passes,
            "target_scale": spec.target_scale,
            "task_a_anchor_weight": spec.task_a_anchor_weight,
            "task_b_anchor_weight": spec.task_b_anchor_weight,
            "routes": res_head.routes,
            "task_id_routing": false,
            "residual_state_sha256": res_sha,
            "residual_weights_sha256": res_weights_sha,
            "energy_calibration_sha256": sha256_file(&cand_dir.join("energy_calibration.json"))?,
            "frobenius_norm": frob,
            "delta_frobenius_norm": delta_frob,
            "sum_truncation_err": sum_trunc_err,
            "task_a_decision_retention": task_a_dec,
            "task_b_decision_retention": task_b_dec,
            "task_b_train": task_b_ep,
            "task_c_calibration": selected_cal,
            "task_c_train": task_c_train,
            "task_c_medium_dev": task_c_dev,
            "task_c_dev_shift": task_c_shift,
            "task_c_gap_stats": cal_blk["post_exhaustion_gap_stats"],
            "plateau_tau_lo": cal_blk["plateau_tau_lo"],
            "plateau_tau_hi": cal_blk["plateau_tau_hi"],
            "target_tau": cal_blk["target_tau"],
        });
        fs::write(
            cand_dir.join("train_eval.json"),
            serde_json::to_string_pretty(&rep)? + "\n",
        )?;
        eprintln!(
            "[waven] slot {} ({}, rank={}): TaskA_agree={}/{}, TaskB={}/{}, TaskC_train={}/{}, MedDev={}/{}, DevShift={}/{}",
            spec.slot,
            spec.solver_mode,
            res_head.rank,
            task_a_dec.agree_with_parent,
            task_a_dec.multi_root_decisions,
            task_b_ep.accepted,
            task_b_ep.planned,
            task_c_train["accepted"].as_u64().unwrap_or(0),
            task_c_train["planned"].as_u64().unwrap_or(0),
            task_c_dev["accepted"].as_u64().unwrap_or(0),
            task_c_dev["planned"].as_u64().unwrap_or(0),
            task_c_shift["accepted"].as_u64().unwrap_or(0),
            task_c_shift["planned"].as_u64().unwrap_or(0),
        );
        slot_reports.push(rep);
    }

    let elapsed_sec = t_start.elapsed().as_secs_f64();
    let doc = json!({
        "format": "rwkv-clm-continual-stack3-train-slots/1",
        "backend": backend.backend_name(),
        "shared_route": CONTINUAL_SHARED_ROUTE,
        "task_id_routing": false,
        "parent_projection_sha256": proj_head.sha256,
        "parent_residual_sha256": parent_res_sha,
        "parent_residual_rank": parent_res.rank,
        "task_a_anchors": task_a_set.provenance(),
        "task_b_split": EPISTEMIC_CONTINUAL_TRAIN_SPLIT_ID,
        "parent_task_b_train": parent_task_b_summary,
        "task_b_anchors_count": task_b_anchors.len(),
        "task_c_split": EPISTEMIC_V2_TRAIN_SPLIT_ID,
        "task_c_horizon_regime": HorizonRegimeV2::ShortTrain.as_str(),
        "task_c_template_family": TemplateFamilyV2::TrainV2A.as_str(),
        "task_c_train_episodes": task_c_episodes.len(),
        "task_c_explored_states": nodes.len(),
        "task_c_total_binary_checks": total_binary_checks,
        "task_c_cv_selected_q_lambda": cv_selected_q_lambda,
        "task_c_cv_terminal_mse": cv_terminal_mse,
        "task_c_q_policy_passed": q_policy_passed,
        "task_c_decisions_captured": train_z0s_c.len(),
        "gen0_task_c_train": parent_task_c_summary,
        "slots": slot_reports,
        "elapsed_seconds": elapsed_sec,
        "max_frobenius_norm_cap": max_frob_norm,
        "discrete_signature_lookups": 0,
        "oracle_labels_used": 0,
        "hand_written_heuristics": 0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "task_a_val_reads": 0,
        "mneme_workspace_schema": MNEME_WORKSPACE_BUNDLE_SCHEMA,
    });
    fs::write(
        root.join("TRAIN_SLOTS.json"),
        serde_json::to_string_pretty(&doc)? + "\n",
    )?;
    Ok(doc)
}

fn task_c_split_zero_viol(v: &Value) -> bool {
    v["dark_room_stagnation_count"].as_u64() == Some(0)
        && v["budget_violations"].as_u64() == Some(0)
        && v["escalation_violations"].as_u64() == Some(0)
        && v["retraction_trap_failures"].as_u64() == Some(0)
        && v["total_retracted_leaks"].as_u64() == Some(0)
}

/// Combine `TRAIN_SLOTS.json` with episode-level Task A TRAIN evals (`parent_residual` vs each
/// candidate slot) into `SELECTED.json`, enforcing strict 3-task non-degradation & 0-violation gates.
pub fn select_continual_stack3_round(
    root: &Path,
    task_a_multi_tolerance: usize,
    task_b_tolerance: usize,
    max_frob_norm: f64,
) -> Result<Value> {
    let slots_doc: Value = serde_json::from_str(
        &fs::read_to_string(root.join("TRAIN_SLOTS.json"))
            .with_context(|| format!("read {}/TRAIN_SLOTS.json", root.display()))?,
    )?;
    let base_path = task_a_eval_path(root, None);
    let base_a: TaskAEpisodeSummary = serde_json::from_str(
        &fs::read_to_string(&base_path)
            .with_context(|| format!("read parent Task A eval {}", base_path.display()))?,
    )?;
    let parent_tb_acc = slots_doc["parent_task_b_train"]["accepted"]
        .as_u64()
        .unwrap_or(0) as usize;
    let gen0_tc_acc = slots_doc["gen0_task_c_train"]["accepted"]
        .as_u64()
        .unwrap_or(0) as usize;
    let slots = slots_doc["slots"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("TRAIN_SLOTS.json missing slots"))?;

    type Stack3RankKey = (usize, usize, i64, usize, i64);
    let mut reports = Vec::new();
    let mut best: Option<(Stack3RankKey, usize)> = None;

    for s in slots {
        let slot = s["slot"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("slot report missing slot"))?
            as usize;
        let p = task_a_eval_path(root, Some(slot));
        let ev_a: TaskAEpisodeSummary = serde_json::from_str(
            &fs::read_to_string(&p)
                .with_context(|| format!("read slot Task A eval {}", p.display()))?,
        )?;
        if ev_a.multi_total != base_a.multi_total || ev_a.solo_evaluated != base_a.solo_evaluated {
            bail!(
                "slot {slot} Task A eval coverage mismatch vs parent (multi {} vs {}, solo {} vs {})",
                ev_a.multi_total,
                base_a.multi_total,
                ev_a.solo_evaluated,
                base_a.solo_evaluated
            );
        }

        let mut multi_gained = 0usize;
        let mut multi_lost = 0usize;
        for (uid, &ok) in &ev_a.multi_outcomes {
            match (base_a.multi_outcomes.get(uid).copied().unwrap_or(false), ok) {
                (false, true) => multi_gained += 1,
                (true, false) => multi_lost += 1,
                _ => {}
            }
        }
        let solo_flips = ev_a
            .solo_outcomes
            .iter()
            .filter(|(uid, ok)| base_a.solo_outcomes.get(*uid).copied() != Some(**ok))
            .count();

        let dec_a = &s["task_a_decision_retention"];
        let solo_drift = dec_a["solo_drift_max_f64"]
            .as_f64()
            .unwrap_or(f64::INFINITY);
        let agree_a = dec_a["agree_with_parent"].as_u64().unwrap_or(0) as usize;

        let tb = &s["task_b_train"];
        let tb_acc = tb["accepted"].as_u64().unwrap_or(0) as usize;
        let tb_ok = tb["dark_room_stagnation_count"].as_u64() == Some(0)
            && tb["budget_violations"].as_u64() == Some(0)
            && tb["retraction_trap_failures"].as_u64() == Some(0)
            && tb_acc + task_b_tolerance >= parent_tb_acc;

        let tc_tr = &s["task_c_train"];
        let tc_dev = &s["task_c_medium_dev"];
        let tc_sh = &s["task_c_dev_shift"];
        let tc_tr_acc = tc_tr["accepted"].as_u64().unwrap_or(0) as usize;
        let tc_dev_acc = tc_dev["accepted"].as_u64().unwrap_or(0) as usize;
        let tc_sh_acc = tc_sh["accepted"].as_u64().unwrap_or(0) as usize;
        let tc_dev_esc_acc = tc_dev["escalate_required_accepted"].as_u64().unwrap_or(0) as usize;
        let tc_dev_esc_plan = tc_dev["escalate_required_planned"].as_u64().unwrap_or(1) as usize;
        let tc_sh_esc_acc = tc_sh["escalate_required_accepted"].as_u64().unwrap_or(0) as usize;
        let tc_sh_esc_plan = tc_sh["escalate_required_planned"].as_u64().unwrap_or(1) as usize;

        let tc_ok = task_c_split_zero_viol(tc_tr)
            && task_c_split_zero_viol(tc_dev)
            && task_c_split_zero_viol(tc_sh)
            && tc_tr_acc > gen0_tc_acc
            && tc_dev_esc_acc * 20 >= tc_dev_esc_plan * 17
            && tc_sh_esc_acc * 20 >= tc_sh_esc_plan * 17;

        let frob = s["frobenius_norm"].as_f64().unwrap_or(f64::INFINITY);
        let delta_frob = s["delta_frobenius_norm"].as_f64().unwrap_or(0.0);
        let solo_ok = solo_drift == 0.0 && solo_flips == 0 && ev_a.solo_ok == base_a.solo_ok;
        let task_a_ok = ev_a.multi_ok + task_a_multi_tolerance >= base_a.multi_ok;
        let norm_ok = frob <= max_frob_norm;
        let eligible = solo_ok && task_a_ok && tb_ok && tc_ok && norm_ok;

        let dev_margin = s["task_c_gap_stats"]["dev"]["strict_separation_margin"]
            .as_f64()
            .unwrap_or(-100.0);
        let shift_margin = s["task_c_gap_stats"]["dev_shift"]["strict_separation_margin"]
            .as_f64()
            .unwrap_or(-100.0);
        let min_margin = dev_margin.min(shift_margin);

        if eligible {
            let key: Stack3RankKey = (
                tc_dev_acc + tc_sh_acc,
                ev_a.multi_ok + tb_acc + tc_tr_acc,
                (min_margin * 1000.0) as i64,
                agree_a,
                -((delta_frob * 100.0) as i64),
            );
            if best.as_ref().is_none_or(|(k, _)| key > *k) {
                best = Some((key, slot));
            }
        }

        let mut row = s.clone();
        row["task_a_train_episode"] = json!({
            "multi_ok": ev_a.multi_ok,
            "multi_total": ev_a.multi_total,
            "solo_ok": ev_a.solo_ok,
            "solo_total": ev_a.solo_total,
            "solo_evaluated": ev_a.solo_evaluated,
            "multi_gained_vs_parent": multi_gained,
            "multi_lost_vs_parent": multi_lost,
            "solo_flips_vs_parent": solo_flips,
            "elapsed_seconds": ev_a.elapsed_seconds,
        });
        row["eligible_solo_invariance"] = json!(solo_ok);
        row["eligible_task_a_retention"] = json!(task_a_ok);
        row["eligible_task_b_retention"] = json!(tb_ok);
        row["eligible_task_c_zero_viol"] = json!(tc_ok);
        row["eligible_norm"] = json!(norm_ok);
        row["eligible"] = json!(eligible);
        row["task_c_min_separation_margin"] = json!(min_margin);
        reports.push(row);
    }

    let selected_slot = best.map(|(_, s)| s);
    let selected = selected_slot.and_then(|s| {
        reports
            .iter()
            .find(|r| r["slot"].as_u64() == Some(s as u64))
            .cloned()
    });
    let doc = json!({
        "format": "rwkv-clm-continual-stack3-selection/1",
        "shared_route": CONTINUAL_SHARED_ROUTE,
        "task_id_routing": false,
        "task_a_multi_tolerance": task_a_multi_tolerance,
        "task_b_tolerance": task_b_tolerance,
        "max_frobenius_norm_cap": max_frob_norm,
        "parent_task_a_train_episode": {
            "multi_ok": base_a.multi_ok,
            "multi_total": base_a.multi_total,
            "solo_ok": base_a.solo_ok,
            "solo_total": base_a.solo_total,
            "solo_evaluated": base_a.solo_evaluated,
            "residual_state_sha256": base_a.residual_state_sha256,
        },
        "parent_task_b_train": slots_doc["parent_task_b_train"],
        "gen0_task_c_train": slots_doc["gen0_task_c_train"],
        "train_slots_sha256": sha256_file(&root.join("TRAIN_SLOTS.json"))?,
        "slots": reports,
        "selected_slot": selected_slot,
        "selected": selected,
        "discrete_signature_lookups": 0,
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

    fn unit_vec(dim: usize, idx: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; dim];
        v[idx] = 1.0;
        v
    }

    #[test]
    fn stack3_compiler_retains_task_a_and_b_while_learning_task_c_and_zero_solo_drift() {
        let dim = 32;
        let parent_rank = 4;
        let mut parent =
            ResidualHead::zeros(dim, parent_rank, 42, &[CONTINUAL_SHARED_ROUTE.to_string()])
                .unwrap();
        // Parent routes dim 0->1 (Task A) and dim 2->3 (Task B).
        let mut a = vec![0.0_f32; parent_rank * dim];
        let mut b = vec![0.0_f32; dim * parent_rank];
        a[0] = 1.0;
        b[parent_rank] = 2.0; // e0 -> 2 e1
        a[dim + 2] = 1.0;
        b[parent_rank * 3 + 1] = 2.0; // e2 -> 2 e3
        parent.a.insert(CONTINUAL_SHARED_ROUTE.to_string(), a);
        parent.b.insert(CONTINUAL_SHARED_ROUTE.to_string(), b);
        let parent_sha = residual_state_sha256(&parent).unwrap();

        let task_a_rows = vec![
            TaskADecisionRow {
                key: "a0".into(),
                is_solo: false,
                route: Some(CONTINUAL_SHARED_ROUTE.into()),
                z0: unit_vec(dim, 0),
                vectors: vec![unit_vec(dim, 0), unit_vec(dim, 1)],
                rescue_pass: None,
            },
            TaskADecisionRow {
                key: "a_solo".into(),
                is_solo: true,
                route: None,
                z0: unit_vec(dim, 0),
                vectors: vec![unit_vec(dim, 0), unit_vec(dim, 1)],
                rescue_pass: None,
            },
        ];
        let cand_vecs_b = vec![unit_vec(dim, 2), unit_vec(dim, 3)];
        let task_b_anchors = vec![TaskBAnchorSample {
            z0: unit_vec(dim, 2),
            parent_choice: 1,
        }];
        let cand_vecs_c = vec![unit_vec(dim, 4), unit_vec(dim, 5), unit_vec(dim, 6)];
        let z0s_c = vec![unit_vec(dim, 7), unit_vec(dim, 8), unit_vec(dim, 9)];
        let chosen_c = vec![0usize, 1, 2];

        let tmp = std::env::temp_dir().join(format!("waven-stack3-unit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        for (mode, adr) in [("subspace_uc", 3usize), ("full_512d", 4usize)] {
            let spec = Stack3SlotSpec {
                slot: 0,
                additive_delta_rank: adr,
                solver_mode: mode.into(),
                ridge_lambda: 1e-2,
                reweight_passes: 2,
                w_ok: 1.0,
                target_scale: 4.0,
                task_a_anchor_weight: 4.0,
                task_b_anchor_weight: 4.0,
            };
            let out_dir = tmp.join(mode);
            let (head, frob, _, trunc_err) = compile_continual_stack3_head(
                &parent,
                &parent_sha,
                &z0s_c,
                &chosen_c,
                &cand_vecs_c,
                &task_a_rows,
                &task_b_anchors,
                &cand_vecs_b,
                10.0,
                &spec,
                600.0,
                &out_dir,
            )
            .unwrap();
            assert_eq!(head.routes, vec![CONTINUAL_SHARED_ROUTE.to_string()]);
            assert_eq!(head.rank, parent_rank + adr);
            assert!(trunc_err < 1e-9, "{mode} trunc_err={trunc_err}");
            assert!(frob < 600.0);

            // Solo drift must be identically 0.0.
            let z_solo = head.forward_f32(&task_a_rows[1].z0, None).unwrap();
            let solo_diff: f32 = z_solo
                .iter()
                .zip(task_a_rows[1].z0.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max);
            assert_eq!(solo_diff, 0.0);

            // Task A and Task B decisions preserved, Task C learned 3/3.
            let za = head
                .forward_f32(&task_a_rows[0].z0, Some(CONTINUAL_SHARED_ROUTE))
                .unwrap();
            assert_eq!(argmax_dot(&za, &task_a_rows[0].vectors), 1);
            let zb = head
                .forward_f32(&task_b_anchors[0].z0, Some(CONTINUAL_SHARED_ROUTE))
                .unwrap();
            assert_eq!(argmax_dot(&zb, &cand_vecs_b), 1);
            for (z, &exp_c) in z0s_c.iter().zip(chosen_c.iter()) {
                let zc = head.forward_f32(z, Some(CONTINUAL_SHARED_ROUTE)).unwrap();
                assert_eq!(argmax_dot(&zc, &cand_vecs_c), exp_c);
            }
        }
        let _ = fs::remove_dir_all(&tmp);
    }
}

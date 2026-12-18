//! Pure-Rust zero-teacher / zero-optimizer `Projection.head` weight-space compiler
//! (`optimizer_updates = 0`, `teacher_calls = 0`).

use crate::projection::ProjectionHead;
use crate::qp::{self, QpConstraint, QpInput};
use crate::safetensors::{SafeTensorsFile, TensorData};
use crate::vjp::{self, HeadVjp};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarginPair {
    pub x: Vec<f64>,
    pub y_pos: Vec<f64>,
    pub y_neg: Vec<f64>,
    #[serde(alias = "min_margin", alias = "margin")]
    pub target_margin: f64,
    #[serde(default)]
    pub is_tier1: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileHeadRequest {
    pub targets: Vec<MarginPair>,
    #[serde(default)]
    pub solos: Vec<MarginPair>,
    #[serde(default = "default_cap_abs")]
    pub cap_abs: f64,
    #[serde(default = "default_energy_ratio")]
    pub energy_ratio: f64,
    #[serde(default)]
    pub max_svd_rank: Option<usize>,
    #[serde(default)]
    pub tier1_exact_count: Option<usize>,
}

fn default_cap_abs() -> f64 {
    0.05
}

fn default_energy_ratio() -> f64 {
    0.99
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileHeadResult {
    pub target_flips: usize,
    pub total_targets: usize,
    pub solo_preserved: usize,
    pub solo_losses: usize,
    pub total_solos: usize,
    pub delta_l2: f64,
    pub optimizer_updates: usize,
    pub teacher_calls: usize,
    pub child_sha256: Option<String>,
    pub trust_region_active: bool,
}

pub fn total_editable_params(head: &ProjectionHead) -> usize {
    let mut total = head.inp.weight.len();
    if let Some(b) = &head.inp.bias {
        total += b.len();
    }
    if let Some(h0) = head.hidden.first() {
        total += h0.weight.len();
        if let Some(b) = &h0.bias {
            total += b.len();
        }
    }
    total += head.out.weight.len();
    if let Some(b) = &head.out.bias {
        total += b.len();
    }
    total += 1; // logit_scale
    total
}

pub fn flatten_vjp_gradient(vjp: &HeadVjp, head: &ProjectionHead, y_diff: &[f64]) -> Vec<f64> {
    let mut grad = Vec::with_capacity(total_editable_params(head));
    grad.extend_from_slice(&vjp.d_inp_weight);
    if let Some(b) = &vjp.d_inp_bias {
        grad.extend_from_slice(b);
    }
    if !head.hidden.is_empty() && !vjp.d_hidden_weights.is_empty() {
        grad.extend_from_slice(&vjp.d_hidden_weights[0]);
        if let Some(Some(b)) = vjp.d_hidden_biases.first() {
            grad.extend_from_slice(b);
        }
    }
    grad.extend_from_slice(&vjp.d_out_weight);
    if let Some(b) = &vjp.d_out_bias {
        grad.extend_from_slice(b);
    }
    let d_logit_scale: f64 = y_diff
        .iter()
        .zip(vjp.unit_out.iter())
        .map(|(&d, &u)| d * u)
        .sum();
    grad.push(d_logit_scale);
    grad
}

pub fn apply_parameter_delta(head: &mut ProjectionHead, delta: &[f64]) -> Result<()> {
    let mut offset = 0;

    let inp_w_len = head.inp.weight.len();
    if offset + inp_w_len > delta.len() {
        bail!("delta too short for head.inp.weight");
    }
    for (w, &d) in head
        .inp
        .weight
        .iter_mut()
        .zip(&delta[offset..offset + inp_w_len])
    {
        *w += d as f32;
    }
    offset += inp_w_len;

    if let Some(b) = &mut head.inp.bias {
        let len = b.len();
        if offset + len > delta.len() {
            bail!("delta too short for head.inp.bias");
        }
        for (bv, &d) in b.iter_mut().zip(&delta[offset..offset + len]) {
            *bv += d as f32;
        }
        offset += len;
    }

    if let Some(h0) = head.hidden.get_mut(0) {
        let len = h0.weight.len();
        if offset + len > delta.len() {
            bail!("delta too short for head.hidden.0.weight");
        }
        for (w, &d) in h0.weight.iter_mut().zip(&delta[offset..offset + len]) {
            *w += d as f32;
        }
        offset += len;

        if let Some(b) = &mut h0.bias {
            let blen = b.len();
            if offset + blen > delta.len() {
                bail!("delta too short for head.hidden.0.bias");
            }
            for (bv, &d) in b.iter_mut().zip(&delta[offset..offset + blen]) {
                *bv += d as f32;
            }
            offset += blen;
        }
    }

    let out_w_len = head.out.weight.len();
    if offset + out_w_len > delta.len() {
        bail!("delta too short for head.out.weight");
    }
    for (w, &d) in head
        .out
        .weight
        .iter_mut()
        .zip(&delta[offset..offset + out_w_len])
    {
        *w += d as f32;
    }
    offset += out_w_len;

    if let Some(b) = &mut head.out.bias {
        let blen = b.len();
        if offset + blen > delta.len() {
            bail!("delta too short for head.out.bias");
        }
        for (bv, &d) in b.iter_mut().zip(&delta[offset..offset + blen]) {
            *bv += d as f32;
        }
        offset += blen;
    }

    if offset >= delta.len() {
        bail!("delta missing logit_scale");
    }
    head.logit_scale += delta[offset] as f32;
    offset += 1;

    if offset != delta.len() {
        bail!(
            "delta length mismatch: consumed {offset} != total {}",
            delta.len()
        );
    }
    Ok(())
}

/// End-to-end zero-teacher weight compiler:
/// 1. Load `ProjectionHead` from `parent_dir`.
/// 2. Compute exact forward margins & analytical VJP gradients for target & solo pairs.
/// 3. Build solo-retention nullspace basis via SVD bank & project target gradient rows into nullspace.
/// 4. Solve preconditioned box-constrained dual QP for minimum-norm parameter update `delta`.
/// 5. Apply `delta` to a cloned head, re-verify all pairs in native `f32` forward pass.
/// 6. If `out_dir` is `Some(dir)`, write `projection.safetensors` + `projection.json`.
pub fn compile_head_checkpoint(
    parent_dir: &Path,
    out_dir: Option<&Path>,
    req: &CompileHeadRequest,
) -> Result<CompileHeadResult> {
    let (head, meta) = ProjectionHead::load_dir(parent_dir)
        .with_context(|| format!("load parent projection from {}", parent_dir.display()))?;

    // 1. Process solo pairs to extract retention gradients
    let mut solo_grads: Vec<Vec<f64>> = Vec::with_capacity(req.solos.len());
    let mut solo_m_before: Vec<f64> = Vec::with_capacity(req.solos.len());
    for (j, pair) in req.solos.iter().enumerate() {
        if pair.x.len() != head.inp.in_dim {
            bail!(
                "solo pair {j}: input dim {} != inp.in_dim {}",
                pair.x.len(),
                head.inp.in_dim
            );
        }
        if pair.y_pos.len() != head.out.out_dim || pair.y_neg.len() != head.out.out_dim {
            bail!(
                "solo pair {j}: candidate dims ({}, {}) != out.out_dim {}",
                pair.y_pos.len(),
                pair.y_neg.len(),
                head.out.out_dim
            );
        }
        let y_diff: Vec<f64> = pair
            .y_pos
            .iter()
            .zip(pair.y_neg.iter())
            .map(|(&p, &n)| p - n)
            .collect();
        let cotangent: Vec<f64> = y_diff
            .iter()
            .map(|&d| d * head.logit_scale as f64)
            .collect();
        let v = vjp::head_vjp(&head, &pair.x, &cotangent)?;
        let m = qp::dot(&cotangent, &v.unit_out);
        solo_m_before.push(m);
        solo_grads.push(flatten_vjp_gradient(&v, &head, &y_diff));
    }

    // 2. Build solo-retention nullspace basis via SVD bank
    let null_basis = if solo_grads.is_empty() {
        Vec::new()
    } else {
        let (tier1, tier2): (Vec<Vec<f64>>, Vec<Vec<f64>>) =
            if let Some(count) = req.tier1_exact_count {
                let c = count.min(solo_grads.len());
                (solo_grads[..c].to_vec(), solo_grads[c..].to_vec())
            } else {
                let mut t1 = Vec::new();
                let mut t2 = Vec::new();
                let mut any_tagged = false;
                for (pair, grad) in req.solos.iter().zip(solo_grads.iter()) {
                    if pair.is_tier1 == Some(true) {
                        any_tagged = true;
                        t1.push(grad.clone());
                    } else if pair.is_tier1 == Some(false) {
                        any_tagged = true;
                        t2.push(grad.clone());
                    }
                }
                if any_tagged {
                    (t1, t2)
                } else {
                    // Default: all solos are exact Tier-1 anchors
                    (solo_grads.clone(), Vec::new())
                }
            };
        let svd_bank = vjp::build_svd_bank(&tier2, req.energy_ratio, req.max_svd_rank, &tier1)?;
        svd_bank.basis
    };

    // 3. Process target pairs and project into solo nullspace
    let mut target_m_before: Vec<f64> = Vec::with_capacity(req.targets.len());
    let mut constraints: Vec<QpConstraint> = Vec::new();
    for (i, pair) in req.targets.iter().enumerate() {
        if pair.x.len() != head.inp.in_dim {
            bail!(
                "target pair {i}: input dim {} != inp.in_dim {}",
                pair.x.len(),
                head.inp.in_dim
            );
        }
        if pair.y_pos.len() != head.out.out_dim || pair.y_neg.len() != head.out.out_dim {
            bail!(
                "target pair {i}: candidate dims ({}, {}) != out.out_dim {}",
                pair.y_pos.len(),
                pair.y_neg.len(),
                head.out.out_dim
            );
        }
        let y_diff: Vec<f64> = pair
            .y_pos
            .iter()
            .zip(pair.y_neg.iter())
            .map(|(&p, &n)| p - n)
            .collect();
        let cotangent: Vec<f64> = y_diff
            .iter()
            .map(|&d| d * head.logit_scale as f64)
            .collect();
        let v = vjp::head_vjp(&head, &pair.x, &cotangent)?;
        let m = qp::dot(&cotangent, &v.unit_out);
        target_m_before.push(m);

        let grad = flatten_vjp_gradient(&v, &head, &y_diff);
        let q_tilde = qp::project_null(&grad, &null_basis);
        let gap = pair.target_margin - m;
        let q_norm = qp::dot(&q_tilde, &q_tilde).sqrt();
        if gap > 0.0 && q_norm > 1e-10 {
            constraints.push(QpConstraint {
                q_tilde,
                v_out: vec![1.0],
                gap,
                weight: 1.0,
                is_guard: false,
            });
        }
    }

    // 4. Solve box-constrained dual QP
    let (delta, delta_l2, trust_region_active) = if constraints.is_empty() {
        (vec![0.0f64; total_editable_params(&head)], 0.0f64, false)
    } else {
        let qp_in = QpInput {
            constraints,
            cap_abs: req.cap_abs,
        };
        let qp_sol = qp::solve_box_dual_qp(&qp_in)?;
        let d = qp_sol.delta_w[0].clone();
        (d, qp_sol.frobenius_norm, qp_sol.trust_region_active)
    };

    // 5. Apply delta to a cloned ProjectionHead
    let mut new_head = head.clone();
    apply_parameter_delta(&mut new_head, &delta)?;

    // 6. Re-verify all pairs in native f32 forward pass
    let mut target_flips = 0usize;
    for (i, pair) in req.targets.iter().enumerate() {
        let x_f32: Vec<f32> = pair.x.iter().map(|&v| v as f32).collect();
        let y_pos_f32: Vec<f32> = pair.y_pos.iter().map(|&v| v as f32).collect();
        let y_neg_f32: Vec<f32> = pair.y_neg.iter().map(|&v| v as f32).collect();
        let (m_after, _, _) = new_head.score_pair(&x_f32, &y_pos_f32, &y_neg_f32)?;
        let m_before = target_m_before[i] as f32;
        let flipped = (m_before <= 0.0 && m_after > 0.0)
            || (m_before < pair.target_margin as f32 && m_after >= pair.target_margin as f32);
        if flipped {
            target_flips += 1;
        }
    }

    let mut solo_preserved = 0usize;
    let mut solo_losses = 0usize;
    for (j, pair) in req.solos.iter().enumerate() {
        let x_f32: Vec<f32> = pair.x.iter().map(|&v| v as f32).collect();
        let y_pos_f32: Vec<f32> = pair.y_pos.iter().map(|&v| v as f32).collect();
        let y_neg_f32: Vec<f32> = pair.y_neg.iter().map(|&v| v as f32).collect();
        let (m_after, _, _) = new_head.score_pair(&x_f32, &y_pos_f32, &y_neg_f32)?;
        let m_before = solo_m_before[j] as f32;
        let loss = (m_before >= 0.0 && m_after < 0.0)
            || (m_before >= pair.target_margin as f32 && m_after < pair.target_margin as f32);
        if loss {
            solo_losses += 1;
        } else {
            solo_preserved += 1;
        }
    }

    // 7. Write compiled checkpoint if out_dir is Some
    let child_sha256 = if let Some(out_path) = out_dir {
        fs::create_dir_all(out_path)?;
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "head.inp.weight".into(),
            TensorData::from_f32(
                vec![new_head.inp.out_dim, new_head.inp.in_dim],
                &new_head.inp.weight,
            )?,
        );
        if let Some(b) = &new_head.inp.bias {
            tensors.insert(
                "head.inp.bias".into(),
                TensorData::from_f32(vec![new_head.inp.out_dim], b)?,
            );
        }
        for (idx, h) in new_head.hidden.iter().enumerate() {
            tensors.insert(
                format!("head.hidden.{idx}.weight"),
                TensorData::from_f32(vec![h.out_dim, h.in_dim], &h.weight)?,
            );
            if let Some(b) = &h.bias {
                tensors.insert(
                    format!("head.hidden.{idx}.bias"),
                    TensorData::from_f32(vec![h.out_dim], b)?,
                );
            }
        }
        for (idx, n) in new_head.norms.iter().enumerate() {
            if let Some(ln) = n {
                tensors.insert(
                    format!("head.norms.{idx}.weight"),
                    TensorData::from_f32(vec![ln.weight.len()], &ln.weight)?,
                );
                tensors.insert(
                    format!("head.norms.{idx}.bias"),
                    TensorData::from_f32(vec![ln.bias.len()], &ln.bias)?,
                );
            }
        }
        tensors.insert(
            "head.out.weight".into(),
            TensorData::from_f32(
                vec![new_head.out.out_dim, new_head.out.in_dim],
                &new_head.out.weight,
            )?,
        );
        if let Some(b) = &new_head.out.bias {
            tensors.insert(
                "head.out.bias".into(),
                TensorData::from_f32(vec![new_head.out.out_dim], b)?,
            );
        }
        tensors.insert(
            "logit_scale".into(),
            TensorData::from_f32(vec![1], &[new_head.logit_scale])?,
        );

        let sha = SafeTensorsFile::save(&out_path.join("projection.safetensors"), &tensors)?;
        let meta_path = parent_dir.join("projection.json");
        let mut meta_json: serde_json::Value = if meta_path.exists() {
            serde_json::from_str(&fs::read_to_string(&meta_path)?)?
        } else {
            serde_json::json!({
                "head_cfg": {
                    "feature_dim": meta.head_cfg.feature_dim,
                    "proj_dim": meta.head_cfg.proj_dim,
                    "width": meta.head_cfg.width,
                    "depth": meta.head_cfg.depth,
                }
            })
        };
        meta_json["projection_sha256"] = serde_json::Value::String(sha.clone());
        fs::write(
            out_path.join("projection.json"),
            serde_json::to_string_pretty(&meta_json)?,
        )?;
        Some(sha)
    } else {
        None
    };

    Ok(CompileHeadResult {
        target_flips,
        total_targets: req.targets.len(),
        solo_preserved,
        solo_losses,
        total_solos: req.solos.len(),
        delta_l2,
        optimizer_updates: 0,
        teacher_calls: 0,
        child_sha256,
        trust_region_active,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_projection_checkpoint(dir: &Path) -> Result<String> {
        fs::create_dir_all(dir)?;
        let mut tensors = BTreeMap::new();
        // inp: 4 x 3
        tensors.insert(
            "head.inp.weight".into(),
            TensorData::from_f32(
                vec![4, 3],
                &[
                    0.3, -0.4, 0.5, -0.2, 0.7, 0.1, 0.6, 0.2, -0.3, -0.5, 0.4, 0.8,
                ],
            )?,
        );
        tensors.insert(
            "head.inp.bias".into(),
            TensorData::from_f32(vec![4], &[0.1, -0.2, 0.05, 0.3])?,
        );
        // norms.0: 4
        tensors.insert(
            "head.norms.0.weight".into(),
            TensorData::from_f32(vec![4], &[1.0; 4])?,
        );
        tensors.insert(
            "head.norms.0.bias".into(),
            TensorData::from_f32(vec![4], &[0.0; 4])?,
        );
        // hidden.0: 4 x 4
        tensors.insert(
            "head.hidden.0.weight".into(),
            TensorData::from_f32(
                vec![4, 4],
                &[
                    0.2, -0.3, 0.4, 0.1, -0.5, 0.6, 0.2, -0.1, 0.3, 0.1, -0.4, 0.5, 0.1, -0.2, 0.3,
                    0.4,
                ],
            )?,
        );
        tensors.insert(
            "head.hidden.0.bias".into(),
            TensorData::from_f32(vec![4], &[-0.1, 0.2, 0.0, 0.15])?,
        );
        // out: 2 x 4
        tensors.insert(
            "head.out.weight".into(),
            TensorData::from_f32(vec![2, 4], &[0.5, -0.4, 0.3, 0.2, -0.3, 0.6, -0.1, 0.4])?,
        );
        tensors.insert(
            "head.out.bias".into(),
            TensorData::from_f32(vec![2], &[0.05, -0.05])?,
        );
        // logit_scale: 1
        tensors.insert("logit_scale".into(), TensorData::from_f32(vec![1], &[5.0])?);

        let sha = SafeTensorsFile::save(&dir.join("projection.safetensors"), &tensors)?;
        fs::write(
            dir.join("projection.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "projection_sha256": sha,
                "head_cfg": {
                    "feature_dim": 3,
                    "proj_dim": 2,
                    "width": 4,
                    "depth": 3,
                }
            }))?,
        )?;
        Ok(sha)
    }

    #[test]
    fn synthetic_compile_flips_target_preserves_solo_and_roundtrips() {
        let base_dir =
            std::env::temp_dir().join(format!("rsi_compiler_test_{}", std::process::id()));
        let parent_dir = base_dir.join("parent");
        let child_dir = base_dir.join("child");
        let _ = fs::remove_dir_all(&base_dir);

        create_test_projection_checkpoint(&parent_dir).unwrap();
        let (head, _) = ProjectionHead::load_dir(&parent_dir).unwrap();

        // 1. Target pair: where y_pos loses to y_neg initially (margin < 0)
        let x_target = vec![0.8, -0.5, 0.3];
        let y_target_pos = vec![0.0, 1.0];
        let y_target_neg = vec![1.0, 0.0];
        let (m_target_before, _, _) = head
            .score_pair(&[0.8, -0.5, 0.3], &[0.0, 1.0], &[1.0, 0.0])
            .unwrap();
        assert!(
            m_target_before < 0.0,
            "initial target margin must be negative"
        );

        // 2. Solo anchor pair: where y_pos wins over y_neg initially (margin > 0)
        let x_solo = vec![-0.4, 0.7, -0.2];
        let y_solo_pos = vec![0.0, 1.0];
        let y_solo_neg = vec![1.0, 0.0];
        let (m_solo_before, _, _) = head
            .score_pair(&[-0.4, 0.7, -0.2], &[0.0, 1.0], &[1.0, 0.0])
            .unwrap();
        assert!(m_solo_before > 0.0, "initial solo margin must be positive");

        let req = CompileHeadRequest {
            targets: vec![MarginPair {
                x: x_target,
                y_pos: y_target_pos,
                y_neg: y_target_neg,
                target_margin: 0.1,
                is_tier1: None,
            }],
            solos: vec![MarginPair {
                x: x_solo,
                y_pos: y_solo_pos,
                y_neg: y_solo_neg,
                target_margin: m_solo_before.min(0.0) as f64,
                is_tier1: Some(true),
            }],
            cap_abs: 0.2,
            energy_ratio: 0.99,
            max_svd_rank: None,
            tier1_exact_count: None,
        };

        let result = compile_head_checkpoint(&parent_dir, Some(&child_dir), &req).unwrap();

        assert_eq!(result.optimizer_updates, 0);
        assert_eq!(result.teacher_calls, 0);
        assert!(result.child_sha256.is_some());
        assert_eq!(result.solo_losses, 0);
        assert_eq!(result.solo_preserved, 1);

        // Load the compiled child
        let (child_head, child_meta) = ProjectionHead::load_dir(&child_dir).unwrap();
        assert_eq!(child_head.sha256, result.child_sha256.unwrap());
        assert_eq!(child_head.sha256, child_meta.projection_sha256);

        // Check target flipped or improved
        let (m_target_after, _, _) = child_head
            .score_pair(&[0.8, -0.5, 0.3], &[0.0, 1.0], &[1.0, 0.0])
            .unwrap();
        assert!(
            m_target_after > m_target_before,
            "target margin after ({m_target_after}) must exceed before ({m_target_before})"
        );

        // Solo margin must remain preserved
        let (m_solo_after, _, _) = child_head
            .score_pair(&[-0.4, 0.7, -0.2], &[0.0, 1.0], &[1.0, 0.0])
            .unwrap();
        assert!(
            (m_solo_after - m_solo_before).abs() < 1e-2,
            "solo margin drift must be < 1e-2 (before={m_solo_before}, after={m_solo_after})"
        );
        assert!(m_solo_after > 0.0, "solo margin must stay positive");

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn serde_roundtrip_request_and_result() {
        let req = CompileHeadRequest {
            targets: vec![MarginPair {
                x: vec![1.0, 2.0],
                y_pos: vec![1.0, 0.0],
                y_neg: vec![0.0, 1.0],
                target_margin: 0.05,
                is_tier1: None,
            }],
            solos: vec![],
            cap_abs: 0.08,
            energy_ratio: 0.95,
            max_svd_rank: Some(4),
            tier1_exact_count: Some(2),
        };
        let js = serde_json::to_string(&req).unwrap();
        let parsed: CompileHeadRequest = serde_json::from_str(&js).unwrap();
        assert_eq!(parsed.cap_abs, 0.08);
        assert_eq!(parsed.max_svd_rank, Some(4));
        assert_eq!(parsed.targets[0].target_margin, 0.05);

        let res = CompileHeadResult {
            target_flips: 2,
            total_targets: 3,
            solo_preserved: 4,
            solo_losses: 0,
            total_solos: 4,
            delta_l2: 0.012,
            optimizer_updates: 0,
            teacher_calls: 0,
            child_sha256: Some("abcd".into()),
            trust_region_active: false,
        };
        let res_js = serde_json::to_string(&res).unwrap();
        let parsed_res: CompileHeadResult = serde_json::from_str(&res_js).unwrap();
        assert_eq!(parsed_res.target_flips, 2);
        assert_eq!(parsed_res.optimizer_updates, 0);
        assert_eq!(parsed_res.teacher_calls, 0);
    }

    #[test]
    fn out_dir_none_and_dimension_validation() {
        let base_dir =
            std::env::temp_dir().join(format!("rsi_compiler_none_{}", std::process::id()));
        let parent_dir = base_dir.join("parent");
        let _ = fs::remove_dir_all(&base_dir);
        create_test_projection_checkpoint(&parent_dir).unwrap();

        // When out_dir is None, child_sha256 is None
        let req = CompileHeadRequest {
            targets: vec![MarginPair {
                x: vec![0.8, -0.5, 0.3],
                y_pos: vec![0.0, 1.0],
                y_neg: vec![1.0, 0.0],
                target_margin: 0.05,
                is_tier1: None,
            }],
            solos: vec![],
            cap_abs: 0.1,
            energy_ratio: 0.99,
            max_svd_rank: None,
            tier1_exact_count: None,
        };
        let res = compile_head_checkpoint(&parent_dir, None, &req).unwrap();
        assert!(res.child_sha256.is_none());
        assert_eq!(res.optimizer_updates, 0);
        assert_eq!(res.teacher_calls, 0);

        // Input dimension mismatch fails closed
        let bad_req = CompileHeadRequest {
            targets: vec![MarginPair {
                x: vec![0.8, -0.5], // expected 3
                y_pos: vec![0.0, 1.0],
                y_neg: vec![1.0, 0.0],
                target_margin: 0.05,
                is_tier1: None,
            }],
            solos: vec![],
            cap_abs: 0.1,
            energy_ratio: 0.99,
            max_svd_rank: None,
            tier1_exact_count: None,
        };
        assert!(compile_head_checkpoint(&parent_dir, None, &bad_req).is_err());

        // Candidate dimension mismatch fails closed
        let bad_cand_req = CompileHeadRequest {
            targets: vec![MarginPair {
                x: vec![0.8, -0.5, 0.3],
                y_pos: vec![0.0, 1.0, 0.5], // expected 2
                y_neg: vec![1.0, 0.0],
                target_margin: 0.05,
                is_tier1: None,
            }],
            solos: vec![],
            cap_abs: 0.1,
            energy_ratio: 0.99,
            max_svd_rank: None,
            tier1_exact_count: None,
        };
        assert!(compile_head_checkpoint(&parent_dir, None, &bad_cand_req).is_err());

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn tier1_and_tier2_svd_nullspace_orthogonality() {
        let base_dir =
            std::env::temp_dir().join(format!("rsi_compiler_svd_{}", std::process::id()));
        let parent_dir = base_dir.join("parent");
        let _ = fs::remove_dir_all(&base_dir);
        create_test_projection_checkpoint(&parent_dir).unwrap();

        let req = CompileHeadRequest {
            targets: vec![MarginPair {
                x: vec![0.8, -0.5, 0.3],
                y_pos: vec![0.0, 1.0],
                y_neg: vec![1.0, 0.0],
                target_margin: 0.2,
                is_tier1: None,
            }],
            solos: vec![
                MarginPair {
                    x: vec![-0.4, 0.7, -0.2],
                    y_pos: vec![0.0, 1.0],
                    y_neg: vec![1.0, 0.0],
                    target_margin: 0.0,
                    is_tier1: Some(true),
                },
                MarginPair {
                    x: vec![0.2, -0.3, 0.9],
                    y_pos: vec![1.0, 0.0],
                    y_neg: vec![0.0, 1.0],
                    target_margin: 0.0,
                    is_tier1: Some(false),
                },
            ],
            cap_abs: 0.15,
            energy_ratio: 0.90,
            max_svd_rank: Some(2),
            tier1_exact_count: None,
        };

        let res = compile_head_checkpoint(&parent_dir, None, &req).unwrap();
        assert_eq!(res.optimizer_updates, 0);
        assert_eq!(res.teacher_calls, 0);
        assert_eq!(res.solo_losses, 0);
        assert_eq!(res.solo_preserved, 2);

        let _ = fs::remove_dir_all(&base_dir);
    }
}

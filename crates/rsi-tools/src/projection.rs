//! Pure-Rust `Projection.head` (`head.inp` -> `LayerNorm` -> `GELU` -> `head.hidden.0` -> `GELU`
//! -> `head.out` -> L2-normalize -> cosine-margin argmax) and checkpoint SHA-256 verifier.

use crate::safetensors::SafeTensorsFile;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectionMeta {
    pub projection_sha256: String,
    pub head_cfg: HeadCfg,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadCfg {
    pub feature_dim: usize,
    pub proj_dim: usize,
    pub width: usize,
    pub depth: usize,
}

#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weight: Vec<f32>, // row-major [out_dim, in_dim]
    pub bias: Option<Vec<f32>>,
}

impl LinearLayer {
    pub fn forward_f32(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.in_dim {
            bail!("linear input dim {} != {}", x.len(), self.in_dim);
        }
        let mut out = vec![0.0f32; self.out_dim];
        for (o, out_val) in out.iter_mut().enumerate() {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias.as_ref().map(|b| b[o]).unwrap_or(0.0);
            for (&w, &xi) in row.iter().zip(x.iter()) {
                acc += w * xi;
            }
            *out_val = acc;
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct LayerNorm1d {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub eps: f32,
}

impl LayerNorm1d {
    pub fn forward_f32(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() as f32;
        let mean = x.iter().copied().sum::<f32>() / n;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + self.eps).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, &v)| (v - mean) * inv * self.weight[i] + self.bias[i])
            .collect()
    }
}

/// Exact PyTorch `F.gelu(..., approximate="none")`: `0.5 * x * (1 + erf(x / sqrt(2)))`.
pub fn gelu_f32(x: f32) -> f32 {
    let xd = x as f64;
    (0.5 * xd * (1.0 + erf_f64(xd * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

fn erf_f64(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26, max error < 1.5e-7 (exact for f32).
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-a * a).exp())
}

#[derive(Debug, Clone)]
pub struct ProjectionHead {
    pub inp: LinearLayer,
    pub hidden: Vec<LinearLayer>,
    pub norms: Vec<Option<LayerNorm1d>>,
    pub out: LinearLayer,
    pub logit_scale: f32,
    pub sha256: String,
}

impl ProjectionHead {
    pub fn load_dir(dir: &Path) -> Result<(Self, ProjectionMeta)> {
        let meta_path = dir.join("projection.json");
        let wt_path = dir.join("projection.safetensors");
        let meta: ProjectionMeta = serde_json::from_str(
            &fs::read_to_string(&meta_path)
                .with_context(|| format!("read {}", meta_path.display()))?,
        )?;
        let st = SafeTensorsFile::load(&wt_path)?;
        if st.sha256 != meta.projection_sha256 {
            bail!(
                "projection.safetensors sha256 {} != metadata {}",
                st.sha256,
                meta.projection_sha256
            );
        }
        let load_linear = |prefix: &str| -> Result<LinearLayer> {
            let wt = st
                .tensors
                .get(&format!("{prefix}.weight"))
                .ok_or_else(|| anyhow::anyhow!("missing {prefix}.weight"))?;
            if wt.shape.len() != 2 {
                bail!("{prefix}.weight expected 2D shape, got {:?}", wt.shape);
            }
            let bias = st
                .tensors
                .get(&format!("{prefix}.bias"))
                .map(|b| b.as_f32())
                .transpose()?;
            Ok(LinearLayer {
                out_dim: wt.shape[0],
                in_dim: wt.shape[1],
                weight: wt.as_f32()?,
                bias,
            })
        };

        let inp = load_linear("head.inp")?;
        let mut hidden = Vec::new();
        let mut norms = Vec::new();
        let mut idx = 0usize;
        while st
            .tensors
            .contains_key(&format!("head.hidden.{idx}.weight"))
        {
            hidden.push(load_linear(&format!("head.hidden.{idx}"))?);
            let nrm = match (
                st.tensors.get(&format!("head.norms.{idx}.weight")),
                st.tensors.get(&format!("head.norms.{idx}.bias")),
            ) {
                (Some(w), Some(b)) => Some(LayerNorm1d {
                    weight: w.as_f32()?,
                    bias: b.as_f32()?,
                    eps: 1e-5,
                }),
                _ => None,
            };
            norms.push(nrm);
            idx += 1;
        }
        let out = load_linear("head.out")?;
        let logit_scale = st
            .tensors
            .get("logit_scale")
            .ok_or_else(|| anyhow::anyhow!("missing logit_scale"))?
            .as_f32()?[0];
        Ok((
            Self {
                inp,
                hidden,
                norms,
                out,
                logit_scale,
                sha256: st.sha256,
            },
            meta,
        ))
    }

    /// Forward pass returning `(trunk_hidden, normalized_output)`.
    /// Exact match to `clm.heads.Head.forward`: `act(inp(x))` then `act(norms[i](hidden[i](x)))` then `out(x)`.
    pub fn trunk_forward_f32(&self, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut h = self.inp.forward_f32(x)?;
        for v in &mut h {
            *v = gelu_f32(*v);
        }
        for (i, layer) in self.hidden.iter().enumerate() {
            h = layer.forward_f32(&h)?;
            if let Some(Some(norm)) = self.norms.get(i) {
                h = norm.forward_f32(&h);
            }
            for v in &mut h {
                *v = gelu_f32(*v);
            }
        }
        let y = self.out.forward_f32(&h)?;
        let norm = y.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
        let y_norm = y.into_iter().map(|v| v / norm).collect();
        Ok((h, y_norm))
    }

    /// Score normalized candidate vectors and return `(argmax_index, scores)`.
    pub fn score_candidates_f32(
        &self,
        x: &[f32],
        cand_vecs: &[Vec<f32>],
    ) -> Result<(usize, Vec<f32>)> {
        if cand_vecs.is_empty() {
            bail!("empty candidate vector list");
        }
        let (_, yn) = self.trunk_forward_f32(x)?;
        let mut scores = Vec::with_capacity(cand_vecs.len());
        let mut best_i = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (i, cv) in cand_vecs.iter().enumerate() {
            if cv.len() != yn.len() {
                bail!("candidate vector {i} dim {} != {}", cv.len(), yn.len());
            }
            let dot: f32 = cv.iter().zip(yn.iter()).map(|(&a, &b)| a * b).sum();
            let s = dot * self.logit_scale;
            scores.push(s);
            if s > best_s {
                best_s = s;
                best_i = i;
            }
        }
        Ok((best_i, scores))
    }

    /// Score a pair of candidate vectors `(y_pos, y_neg)` for input `x` in native `f32`.
    /// Returns `(margin, pos_score, neg_score)` where `margin = pos_score - neg_score`.
    pub fn score_pair(&self, x: &[f32], y_pos: &[f32], y_neg: &[f32]) -> Result<(f32, f32, f32)> {
        let (_, yn) = self.trunk_forward_f32(x)?;
        if y_pos.len() != yn.len() || y_neg.len() != yn.len() {
            bail!(
                "score_pair: candidate dim (pos={}, neg={}) != yn {}",
                y_pos.len(),
                y_neg.len(),
                yn.len()
            );
        }
        let dot_pos: f32 = y_pos.iter().zip(yn.iter()).map(|(&a, &b)| a * b).sum();
        let dot_neg: f32 = y_neg.iter().zip(yn.iter()).map(|(&a, &b)| a * b).sum();
        let score_pos = dot_pos * self.logit_scale;
        let score_neg = dot_neg * self.logit_scale;
        let margin = score_pos - score_neg;
        Ok((margin, score_pos, score_neg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::TensorData;
    use std::collections::BTreeMap;

    #[test]
    fn projection_head_loads_verifies_sha_and_scores() {
        let dir = std::env::temp_dir().join(format!("rsi_tools_proj_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "head.inp.weight".into(),
            TensorData::from_f32(vec![4, 3], &[0.5; 12]).unwrap(),
        );
        tensors.insert(
            "head.inp.bias".into(),
            TensorData::from_f32(vec![4], &[0.1, -0.1, 0.2, 0.0]).unwrap(),
        );
        tensors.insert(
            "head.norms.0.weight".into(),
            TensorData::from_f32(vec![4], &[1.0; 4]).unwrap(),
        );
        tensors.insert(
            "head.norms.0.bias".into(),
            TensorData::from_f32(vec![4], &[0.0; 4]).unwrap(),
        );
        tensors.insert(
            "head.hidden.0.weight".into(),
            TensorData::from_f32(vec![4, 4], &[0.25; 16]).unwrap(),
        );
        tensors.insert(
            "head.hidden.0.bias".into(),
            TensorData::from_f32(vec![4], &[0.0; 4]).unwrap(),
        );
        tensors.insert(
            "head.out.weight".into(),
            TensorData::from_f32(vec![2, 4], &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap(),
        );
        tensors.insert(
            "head.out.bias".into(),
            TensorData::from_f32(vec![2], &[0.0, 0.0]).unwrap(),
        );
        tensors.insert(
            "logit_scale".into(),
            TensorData::from_f32(vec![1], &[3.0]).unwrap(),
        );
        let sha = SafeTensorsFile::save(&dir.join("projection.safetensors"), &tensors).unwrap();
        fs::write(
            dir.join("projection.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "projection_sha256": sha,
                "head_cfg": {"feature_dim": 3, "proj_dim": 2, "width": 4, "depth": 3}
            }))
            .unwrap(),
        )
        .unwrap();

        let (head, meta) = ProjectionHead::load_dir(&dir).unwrap();
        assert_eq!(head.sha256, meta.projection_sha256);
        let (idx, scores) = head
            .score_candidates_f32(&[1.0, 2.0, -0.5], &[vec![1.0, 0.0], vec![0.0, 1.0]])
            .unwrap();
        assert!(idx < 2 && scores.iter().all(|s| s.is_finite()));
        let _ = fs::remove_dir_all(&dir);
    }
}

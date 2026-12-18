//! Read-only pure-Rust `Projection.head` MLP forward pass (`head.inp` -> `GELU` ->
//! `[head.hidden.i -> head.norms.i -> GELU]*` -> `head.out` -> L2-normalize),
//! exact parity with PyTorch `clm.heads.Head.forward` and `Projection.project`.

use crate::error::{CompilerError, Result};
use crate::safetensors::SafeTensorsFile;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// High-precision `erf(x)` in `f64` (< 1e-14 across the real line) so `gelu_f32` matches PyTorch `F.gelu`.
pub fn erf_f64_exact(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    if a > 6.0 {
        return sign;
    }
    if a < 2.2 {
        let a2 = a * a;
        let mut term = a;
        let mut sum = a;
        for k in 1..60 {
            term *= -a2 / (k as f64);
            let add = term / (2 * k + 1) as f64;
            sum += add;
            if add.abs() <= 1e-16 * sum.abs() {
                break;
            }
        }
        sign * (2.0 / std::f64::consts::PI.sqrt()) * sum
    } else {
        let mut c = 1e300_f64;
        let mut d = 1.0 / a;
        let mut h = d;
        for i in 1..100 {
            let an = 0.5 * (i as f64);
            d = an * d + a;
            if d.abs() < 1e-300 {
                d = 1e-300;
            }
            c = a + an / c;
            if c.abs() < 1e-300 {
                c = 1e-300;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        let erfc = (-a * a).exp() * h / std::f64::consts::PI.sqrt();
        sign * (1.0 - erfc)
    }
}

#[inline]
pub fn gelu_f32(x: f32) -> f32 {
    let xd = x as f64;
    (0.5 * xd * (1.0 + erf_f64_exact(xd * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectionMeta {
    pub projection_sha256: String,
    #[serde(default)]
    pub action_space_revision: Option<serde_json::Value>,
    #[serde(default)]
    pub head_cfg: Option<HeadCfg>,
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
    /// Row-major `[out_dim, in_dim]`.
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl LinearLayer {
    pub fn forward_f32(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.in_dim {
            return Err(CompilerError::refused(format!(
                "projection linear input dim {} != {}",
                x.len(),
                self.in_dim
            )));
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

/// Strictly read-only frozen parent `Projection.head` MLP.
#[derive(Debug, Clone)]
pub struct ProjectionHead {
    pub inp: LinearLayer,
    pub hidden: Vec<LinearLayer>,
    pub norms: Vec<Option<LayerNorm1d>>,
    pub out: LinearLayer,
    pub logit_scale: f32,
    pub sha256: String,
    pub action_head_sha256: Option<String>,
}

impl ProjectionHead {
    /// Input feature dimension (`head.inp.in_features`).
    pub fn feature_dim(&self) -> usize {
        self.inp.in_dim
    }

    /// Output projection dimension (`head.out.out_features`).
    pub fn proj_dim(&self) -> usize {
        self.out.out_dim
    }

    /// Load a `ProjectionHead` from a `projection.safetensors` file directly (no metadata required).
    pub fn load_safetensors(wt_path: &Path) -> Result<Self> {
        let st = SafeTensorsFile::load(wt_path)?;
        Self::from_safetensors(&st, None)
    }

    /// Load a `ProjectionHead` from a directory containing `projection.safetensors` and `projection.json`,
    /// verifying SHA-256 integrity.
    pub fn load_dir(dir: &Path) -> Result<(Self, ProjectionMeta)> {
        let meta_path = dir.join("projection.json");
        let wt_path = dir.join("projection.safetensors");
        let meta: ProjectionMeta = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
        let st = SafeTensorsFile::load(&wt_path)?;
        if st.sha256 != meta.projection_sha256 {
            return Err(CompilerError::refused(format!(
                "projection.safetensors sha256 {} != metadata {}",
                st.sha256, meta.projection_sha256
            )));
        }
        let ah_sha = meta
            .action_space_revision
            .as_ref()
            .and_then(|v| v.get("head_sha256"))
            .and_then(|v| v.as_str())
            .map(ToOwned::to_owned);
        let head = Self::from_safetensors(&st, ah_sha)?;
        Ok((head, meta))
    }

    /// Construct from parsed `SafeTensorsFile` supporting both `head.*` prefixed keys
    /// (`projection.safetensors`) and unprefixed keys (`inp.weight`, `out.weight`).
    pub fn from_safetensors(
        st: &SafeTensorsFile,
        action_head_sha256: Option<String>,
    ) -> Result<Self> {
        let prefix = if st.tensors.contains_key("head.inp.weight") {
            "head."
        } else {
            ""
        };
        let load_linear = |name: &str| -> Result<LinearLayer> {
            let wt_key = format!("{prefix}{name}.weight");
            let wt = st.tensors.get(&wt_key).ok_or_else(|| {
                CompilerError::refused(format!("projection: missing tensor {wt_key:?}"))
            })?;
            if wt.shape.len() != 2 {
                return Err(CompilerError::refused(format!(
                    "projection: {wt_key:?} expected 2D shape, got {:?}",
                    wt.shape
                )));
            }
            let bias_key = format!("{prefix}{name}.bias");
            let bias = st.tensors.get(&bias_key).map(|b| b.as_f32()).transpose()?;
            Ok(LinearLayer {
                out_dim: wt.shape[0],
                in_dim: wt.shape[1],
                weight: wt.as_f32()?,
                bias,
            })
        };

        let inp = load_linear("inp")?;
        let mut hidden = Vec::new();
        let mut norms = Vec::new();
        let mut idx = 0usize;
        while st
            .tensors
            .contains_key(&format!("{prefix}hidden.{idx}.weight"))
        {
            hidden.push(load_linear(&format!("hidden.{idx}"))?);
            let nrm = match (
                st.tensors.get(&format!("{prefix}norms.{idx}.weight")),
                st.tensors.get(&format!("{prefix}norms.{idx}.bias")),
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
        let out = load_linear("out")?;
        let logit_scale = st
            .tensors
            .get("logit_scale")
            .map(|t| t.as_f32().map(|v| v.first().copied().unwrap_or(1.0)))
            .transpose()?
            .unwrap_or(1.0);

        Ok(Self {
            inp,
            hidden,
            norms,
            out,
            logit_scale,
            sha256: st.sha256.clone(),
            action_head_sha256,
        })
    }

    /// Forward pass producing L2-normalized `z0` (`F.normalize(head(x), dim=-1)` in float32).
    pub fn project_f32(&self, x: &[f32]) -> Result<Vec<f32>> {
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
        if !y.iter().all(|v| v.is_finite()) {
            return Err(CompilerError::refused(
                "residual_compiler: non-finite parent projection output",
            ));
        }
        let norm = y.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
        Ok(y.into_iter().map(|v| v / norm).collect())
    }

    /// Parallel batch forward pass over a slice of feature vectors.
    pub fn project_batch_f32(&self, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if xs.len() >= 16 {
            xs.par_iter().map(|x| self.project_f32(x)).collect()
        } else {
            xs.iter().map(|x| self.project_f32(x)).collect()
        }
    }
}

//! Source-bound RWKV-7 G1j CPU inference. The released BF16 weights stay
//! mapped and are converted one scalar at a time during each projection.
//! This is a faithful implementation of the *architecture*, but FP32 CPU
//! arithmetic has not been shown to match FLA BF16 CUDA policy outcomes.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::rwkv7_recurrent::{RecurrenceError, Rwkv7Accelerator, State as Recurrent};
use crate::rwkv7_weights::{Bf16Weights, Config, WeightFile};

#[derive(Debug, Error)]
pub enum CpuError {
    #[error("missing or malformed BF16 tensor {0}")]
    Tensor(String),
    #[error("token ID {0} outside the model vocabulary")]
    Token(u32),
    #[error("invalid recurrent dimensions: {0}")]
    State(#[from] RecurrenceError),
    #[error("model and state architectures disagree")]
    Shape,
    #[error("source-bound model could not be opened: {0}")]
    Weight(#[from] crate::rwkv7_weights::WeightError),
}

impl G1jCpu<WeightFile> {
    /// # Safety
    /// The model file must remain immutable across all processes until this
    /// instance is dropped; see [`WeightFile::open_g1j`]. The full pinned
    /// SHA-256 is checked once at construction, never per token.
    pub unsafe fn open_g1j(
        model_path: &std::path::Path,
        config_path: &std::path::Path,
    ) -> Result<Self, CpuError> {
        // SAFETY: the exact immutability obligation is forwarded to the caller.
        let weights = unsafe { WeightFile::open_g1j(model_path, config_path)? };
        let config = weights.config().clone();
        Self::new(config, weights)
    }
}

#[derive(Clone, Deserialize, Serialize)]
pub struct LayerState {
    pub att_shift: Vec<f32>,
    pub ffn_shift: Vec<f32>,
    pub recurrent: Recurrent,
}

#[derive(Clone, Deserialize, Serialize)]
pub struct ModelState {
    pub layers: Vec<LayerState>,
}

/// Allocate once per worker. Reusing a workspace keeps token-by-token
/// inference free of scratch allocations (including the 8192-wide FFN).
pub struct Workspace {
    x: Vec<f32>,
    norm: Vec<f32>,
    mixed: Vec<f32>,
    projected: Vec<f32>,
    r: Vec<f32>,
    w: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    kk: Vec<f32>,
    a: Vec<f32>,
    g: Vec<f32>,
    v_first: Vec<f32>,
    recurrent_out: Vec<f32>,
    scratch: Vec<f32>,
    low: Vec<f32>,
    ffn: Vec<f32>,
}

pub struct G1jCpu<W: Bf16Weights> {
    pub config: Config,
    weights: W,
    layer_names: Vec<BTreeMap<&'static str, String>>,
    pub(crate) accelerator: Rwkv7Accelerator,
}

const LAYER_TENSORS: &[&str] = &[
    "pre_norm.weight",
    "pre_norm.bias",
    "attn_norm.weight",
    "attn_norm.bias",
    "ffn_norm.weight",
    "ffn_norm.bias",
    "attn.x_r",
    "attn.x_w",
    "attn.x_k",
    "attn.x_v",
    "attn.x_a",
    "attn.x_g",
    "attn.r_proj.weight",
    "attn.k_proj.weight",
    "attn.v_proj.weight",
    "attn.o_proj.weight",
    "attn.w_lora.lora.0.weight",
    "attn.w_lora.lora.2.weight",
    "attn.w_lora.lora.2.bias",
    "attn.a_lora.lora.0.weight",
    "attn.a_lora.lora.2.weight",
    "attn.a_lora.lora.2.bias",
    "attn.v_lora.lora.0.weight",
    "attn.v_lora.lora.2.weight",
    "attn.v_lora.lora.2.bias",
    "attn.g_lora.lora.0.weight",
    "attn.g_lora.lora.2.weight",
    "attn.k_k",
    "attn.k_a",
    "attn.r_k",
    "attn.g_norm.weight",
    "attn.g_norm.bias",
    "ffn.x_k",
    "ffn.key.weight",
    "ffn.value.weight",
];

impl<W: Bf16Weights> G1jCpu<W> {
    pub(crate) fn new(config: Config, weights: W) -> Result<Self, CpuError> {
        if config.hidden_size == 0
            || config.head_dim == 0
            || !config.hidden_size.is_multiple_of(config.head_dim)
            || config.num_hidden_layers == 0
            || [
                config.vocab_size,
                config.intermediate_size,
                config.a_low_rank_dim,
                config.decay_low_rank_dim,
                config.v_low_rank_dim,
                config.gate_low_rank_dim,
            ]
            .contains(&0)
            || config.torch_dtype != "bfloat16"
            || !config.fuse_norm
            || !config.norm_first
            || !config.norm_bias
            || !config.norm_eps.is_finite()
            || config.norm_eps <= 0.
        {
            return Err(CpuError::Shape);
        }
        let layer_names = (0..config.num_hidden_layers)
            .map(|i| {
                LAYER_TENSORS
                    .iter()
                    .map(|key| (*key, format!("model.layers.{i}.{key}")))
                    .collect()
            })
            .collect();
        Ok(Self {
            config,
            weights,
            layer_names,
            accelerator: Rwkv7Accelerator::default(),
        })
    }

    pub fn with_accelerator(mut self, accelerator: Rwkv7Accelerator) -> Self {
        self.accelerator = accelerator;
        self
    }

    pub fn set_accelerator(&mut self, accelerator: Rwkv7Accelerator) {
        self.accelerator = accelerator;
    }

    pub fn accelerator(&self) -> &Rwkv7Accelerator {
        &self.accelerator
    }

    pub fn zero_state(&self) -> Result<ModelState, CpuError> {
        let c = self.config.hidden_size;
        let h = c / self.config.head_dim;
        let mut layers = Vec::with_capacity(self.config.num_hidden_layers);
        for _ in 0..self.config.num_hidden_layers {
            layers.push(LayerState {
                att_shift: vec![0.; c],
                ffn_shift: vec![0.; c],
                recurrent: Recurrent::new(h, self.config.head_dim, self.config.head_dim)?,
            });
        }
        Ok(ModelState { layers })
    }

    pub fn workspace(&self) -> Workspace {
        let c = self.config.hidden_size;
        let rank = [
            self.config.a_low_rank_dim,
            self.config.decay_low_rank_dim,
            self.config.v_low_rank_dim,
            self.config.gate_low_rank_dim,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        Workspace {
            x: vec![0.; c],
            norm: vec![0.; c],
            mixed: vec![0.; c],
            projected: vec![0.; c],
            r: vec![0.; c],
            w: vec![0.; c],
            k: vec![0.; c],
            v: vec![0.; c],
            kk: vec![0.; c],
            a: vec![0.; c],
            g: vec![0.; c],
            v_first: vec![0.; c],
            recurrent_out: vec![0.; c],
            scratch: vec![0.; self.config.head_dim],
            low: vec![0.; rank],
            ffn: vec![0.; self.config.intermediate_size],
        }
    }

    pub fn valid_state(&self, state: &ModelState) -> bool {
        let c = self.config.hidden_size;
        let hd = self.config.head_dim;
        let Some(matrix_len) = c.checked_mul(hd) else {
            return false;
        };
        state.layers.len() == self.config.num_hidden_layers
            && state.layers.iter().all(|layer| {
                layer.att_shift.len() == c
                    && layer.ffn_shift.len() == c
                    && layer.recurrent.dimensions() == (c / hd, hd, hd)
                    && layer.recurrent.matrix().len() == matrix_len
            })
    }

    fn tensor(&self, name: &str, expected_bytes: usize) -> Result<&[u8], CpuError> {
        self.weights
            .tensor(name)
            .filter(|bytes| bytes.len() == expected_bytes)
            .ok_or_else(|| CpuError::Tensor(name.into()))
    }

    fn scalar(bytes: &[u8], i: usize) -> f32 {
        let bits = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
        f32::from_bits((bits as u32) << 16)
    }

    fn matvec(&self, name: &str, input: &[f32], output: &mut [f32]) -> Result<(), CpuError> {
        let bytes = self.tensor(name, 2 * input.len() * output.len())?;
        for (row, dest) in output.iter_mut().enumerate() {
            let mut sum = 0.;
            let start = row * input.len();
            for (col, x) in input.iter().enumerate() {
                sum += Self::scalar(bytes, start + col) * x;
            }
            *dest = sum;
        }
        Ok(())
    }

    fn layer_norm(
        &self,
        gamma_name: &str,
        beta_name: &str,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), CpuError> {
        let gamma = self.tensor(gamma_name, input.len() * 2)?;
        let beta = self.tensor(beta_name, input.len() * 2)?;
        let mean = input.iter().copied().sum::<f32>() / input.len() as f32;
        let var = input.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / input.len() as f32;
        let denom = (var + self.config.norm_eps).sqrt().recip();
        for (j, value) in output.iter_mut().enumerate() {
            *value = (input[j] - mean) * denom * Self::scalar(gamma, j) + Self::scalar(beta, j);
        }
        Ok(())
    }

    fn mix(
        &self,
        name: &str,
        input: &[f32],
        previous: &[f32],
        out: &mut [f32],
    ) -> Result<(), CpuError> {
        let factor = self.tensor(name, input.len() * 2)?;
        for (i, dest) in out.iter_mut().enumerate() {
            *dest = input[i] + (previous[i] - input[i]) * Self::scalar(factor, i);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lora(
        &self,
        down_name: &str,
        up_name: &str,
        bias_name: Option<&str>,
        input: &[f32],
        low: &mut [f32],
        out: &mut [f32],
        low_sigmoid: bool,
        low_tanh: bool,
    ) -> Result<(), CpuError> {
        self.matvec(down_name, input, low)?;
        if low_sigmoid {
            low.iter_mut().for_each(|x| *x = sigmoid(*x));
        }
        if low_tanh {
            low.iter_mut().for_each(|x| *x = x.tanh());
        }
        self.matvec(up_name, low, out)?;
        if let Some(bias_name) = bias_name {
            let bias = self.tensor(bias_name, out.len() * 2)?;
            for (i, value) in out.iter_mut().enumerate() {
                *value += Self::scalar(bias, i);
            }
        }
        Ok(())
    }

    pub fn step<'a>(
        &self,
        state: &mut ModelState,
        work: &'a mut Workspace,
        token: u32,
    ) -> Result<&'a [f32], CpuError> {
        let c = self.config.hidden_size;
        let hd = self.config.head_dim;
        let heads = c / hd;
        if token as usize >= self.config.vocab_size {
            return Err(CpuError::Token(token));
        }
        if !self.valid_state(state) {
            return Err(CpuError::Shape);
        }
        let embedding = self.tensor("model.embeddings.weight", self.config.vocab_size * c * 2)?;
        let start = token as usize * c;
        for (i, value) in work.x.iter_mut().enumerate() {
            *value = Self::scalar(embedding, start + i);
        }
        for (layer_id, layer) in state.layers.iter_mut().enumerate() {
            let names = &self.layer_names[layer_id];
            let n = |suffix| names.get(suffix).expect("precomputed tensor name").as_str();
            if layer_id == 0 {
                self.layer_norm(
                    n("pre_norm.weight"),
                    n("pre_norm.bias"),
                    &work.x,
                    &mut work.norm,
                )?;
                work.x.copy_from_slice(&work.norm);
            }
            self.layer_norm(
                n("attn_norm.weight"),
                n("attn_norm.bias"),
                &work.x,
                &mut work.norm,
            )?;
            for (mix, projection, out) in [
                ("attn.x_r", "attn.r_proj.weight", &mut work.r),
                ("attn.x_k", "attn.k_proj.weight", &mut work.k),
                ("attn.x_v", "attn.v_proj.weight", &mut work.v),
            ] {
                self.mix(n(mix), &work.norm, &layer.att_shift, &mut work.mixed)?;
                self.matvec(n(projection), &work.mixed, out)?;
            }
            self.mix(n("attn.x_w"), &work.norm, &layer.att_shift, &mut work.mixed)?;
            self.lora(
                n("attn.w_lora.lora.0.weight"),
                n("attn.w_lora.lora.2.weight"),
                Some(n("attn.w_lora.lora.2.bias")),
                &work.mixed,
                &mut work.low[..self.config.decay_low_rank_dim],
                &mut work.w,
                false,
                true,
            )?;
            for w in &mut work.w {
                *w = -0.606_530_67 * sigmoid(*w);
            }
            self.mix(n("attn.x_a"), &work.norm, &layer.att_shift, &mut work.mixed)?;
            self.lora(
                n("attn.a_lora.lora.0.weight"),
                n("attn.a_lora.lora.2.weight"),
                Some(n("attn.a_lora.lora.2.bias")),
                &work.mixed,
                &mut work.low[..self.config.a_low_rank_dim],
                &mut work.a,
                false,
                false,
            )?;
            work.a.iter_mut().for_each(|a| *a = sigmoid(*a));
            self.mix(n("attn.x_g"), &work.norm, &layer.att_shift, &mut work.mixed)?;
            self.lora(
                n("attn.g_lora.lora.0.weight"),
                n("attn.g_lora.lora.2.weight"),
                None,
                &work.mixed,
                &mut work.low[..self.config.gate_low_rank_dim],
                &mut work.g,
                true,
                false,
            )?;
            if layer_id == 0 {
                work.v_first.copy_from_slice(&work.v);
            } else {
                self.mix(n("attn.x_v"), &work.norm, &layer.att_shift, &mut work.mixed)?;
                self.lora(
                    n("attn.v_lora.lora.0.weight"),
                    n("attn.v_lora.lora.2.weight"),
                    Some(n("attn.v_lora.lora.2.bias")),
                    &work.mixed,
                    &mut work.low[..self.config.v_low_rank_dim],
                    &mut work.projected,
                    false,
                    false,
                )?;
                for i in 0..c {
                    work.v[i] += (work.v_first[i] - work.v[i]) * sigmoid(work.projected[i]);
                }
            }
            layer.att_shift.copy_from_slice(&work.norm);

            let k_k = self.tensor(n("attn.k_k"), c * 2)?;
            let k_a = self.tensor(n("attn.k_a"), c * 2)?;
            for head in 0..heads {
                let from = head * hd;
                let to = from + hd;
                let norm = (from..to)
                    .map(|i| {
                        let scaled = work.k[i] * Self::scalar(k_k, i);
                        scaled * scaled
                    })
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-12);
                for i in from..to {
                    work.kk[i] = work.k[i] * Self::scalar(k_k, i) / norm;
                    work.k[i] *= 1. + (work.a[i] - 1.) * Self::scalar(k_a, i);
                }
            }
            layer.recurrent.step_accelerated(
                &self.accelerator,
                &mut work.scratch,
                &work.r,
                &work.w,
                &work.k,
                &work.v,
                &work.kk,
                &work.a,
                &mut work.recurrent_out,
            )?;
            let group_weight = self.tensor(n("attn.g_norm.weight"), c * 2)?;
            let group_bias = self.tensor(n("attn.g_norm.bias"), c * 2)?;
            let r_k = self.tensor(n("attn.r_k"), c * 2)?;
            for head in 0..heads {
                let from = head * hd;
                let to = from + hd;
                let group = &work.recurrent_out[from..to];
                let mean = group.iter().sum::<f32>() / hd as f32;
                let variance =
                    group.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / hd as f32;
                let denom = (variance + hd as f32 * self.config.norm_eps).sqrt().recip();
                let alpha = (from..to)
                    .map(|i| work.r[i] * work.k[i] * Self::scalar(r_k, i))
                    .sum::<f32>();
                for i in from..to {
                    work.recurrent_out[i] =
                        ((work.recurrent_out[i] - mean) * denom * Self::scalar(group_weight, i)
                            + Self::scalar(group_bias, i)
                            + alpha * work.v[i])
                            * work.g[i];
                }
            }
            self.matvec(
                n("attn.o_proj.weight"),
                &work.recurrent_out,
                &mut work.projected,
            )?;
            for (x, delta) in work.x.iter_mut().zip(&work.projected) {
                *x += delta;
            }
            self.layer_norm(
                n("ffn_norm.weight"),
                n("ffn_norm.bias"),
                &work.x,
                &mut work.norm,
            )?;
            self.mix(n("ffn.x_k"), &work.norm, &layer.ffn_shift, &mut work.mixed)?;
            layer.ffn_shift.copy_from_slice(&work.norm);
            self.matvec(n("ffn.key.weight"), &work.mixed, &mut work.ffn)?;
            for value in &mut work.ffn {
                let positive = value.max(0.);
                *value = positive * positive;
            }
            self.matvec(n("ffn.value.weight"), &work.ffn, &mut work.projected)?;
            for (x, delta) in work.x.iter_mut().zip(&work.projected) {
                *x += delta;
            }
        }
        self.layer_norm(
            "model.norm.weight",
            "model.norm.bias",
            &work.x,
            &mut work.norm,
        )?;
        Ok(&work.norm)
    }

    pub fn logits(&self, hidden: &[f32], out: &mut [f32]) -> Result<(), CpuError> {
        if hidden.len() != self.config.hidden_size || out.len() != self.config.vocab_size {
            return Err(CpuError::Shape);
        }
        self.matvec("lm_head.weight", hidden, out)
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0. {
        1. / (1. + (-x).exp())
    } else {
        let exp = x.exp();
        exp / (1. + exp)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct TinyWeights(BTreeMap<String, Vec<u8>>);
    impl Bf16Weights for TinyWeights {
        fn tensor(&self, name: &str) -> Option<&[u8]> {
            self.0.get(name).map(Vec::as_slice)
        }
    }

    fn bf16(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
        values
            .into_iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    fn insert(map: &mut BTreeMap<String, Vec<u8>>, name: String, values: Vec<f32>) {
        map.insert(name, bf16(values));
    }

    pub(crate) fn tiny_model() -> G1jCpu<TinyWeights> {
        let config: Config = serde_json::from_str(
            r#"{"vocab_size":4,"hidden_size":4,"num_hidden_layers":2,
                "head_dim":2,"intermediate_size":4,"a_low_rank_dim":2,
                "decay_low_rank_dim":2,"v_low_rank_dim":2,
                "gate_low_rank_dim":2,"norm_bias":true,"norm_first":true,
                "fuse_norm":true,"torch_dtype":"bfloat16","norm_eps":0.00001}"#,
        )
        .unwrap();
        let mut map = BTreeMap::new();
        let identity = || {
            (0..16)
                .map(|i| if i / 4 == i % 4 { 1. } else { 0. })
                .collect()
        };
        insert(
            &mut map,
            "model.embeddings.weight".into(),
            vec![
                1., 2., 3., 4., 2., 3., 5., 7., 7., 5., 3., 2., 4., 3., 2., 1.,
            ],
        );
        insert(&mut map, "lm_head.weight".into(), identity());
        insert(&mut map, "model.norm.weight".into(), vec![1.; 4]);
        insert(&mut map, "model.norm.bias".into(), vec![0.; 4]);
        for layer in 0..2 {
            let p = format!("model.layers.{layer}");
            for norm in ["attn_norm", "ffn_norm"] {
                insert(&mut map, format!("{p}.{norm}.weight"), vec![1.; 4]);
                insert(&mut map, format!("{p}.{norm}.bias"), vec![0.; 4]);
            }
            if layer == 0 {
                insert(&mut map, format!("{p}.pre_norm.weight"), vec![1.; 4]);
                insert(&mut map, format!("{p}.pre_norm.bias"), vec![0.; 4]);
            }
            for mixed in ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"] {
                insert(&mut map, format!("{p}.attn.{mixed}"), vec![0.5; 4]);
            }
            for projection in ["r_proj", "k_proj", "v_proj", "o_proj"] {
                insert(
                    &mut map,
                    format!("{p}.attn.{projection}.weight"),
                    identity(),
                );
            }
            for lora in ["w_lora", "a_lora", "g_lora", "v_lora"] {
                if layer == 0 && lora == "v_lora" {
                    continue;
                }
                insert(
                    &mut map,
                    format!("{p}.attn.{lora}.lora.0.weight"),
                    vec![0.; 8],
                );
                insert(
                    &mut map,
                    format!("{p}.attn.{lora}.lora.2.weight"),
                    if lora == "g_lora" {
                        vec![0.5; 8]
                    } else {
                        vec![0.; 8]
                    },
                );
                if lora != "g_lora" {
                    insert(
                        &mut map,
                        format!("{p}.attn.{lora}.lora.2.bias"),
                        vec![0.; 4],
                    );
                }
            }
            for vector in ["k_k", "k_a"] {
                insert(&mut map, format!("{p}.attn.{vector}"), vec![1.; 4]);
            }
            insert(&mut map, format!("{p}.attn.r_k"), vec![0.125; 4]);
            insert(&mut map, format!("{p}.attn.g_norm.weight"), vec![1.; 4]);
            insert(&mut map, format!("{p}.attn.g_norm.bias"), vec![0.; 4]);
            insert(&mut map, format!("{p}.ffn.x_k"), vec![0.5; 4]);
            insert(&mut map, format!("{p}.ffn.key.weight"), identity());
            insert(&mut map, format!("{p}.ffn.value.weight"), identity());
        }
        G1jCpu::new(config, TinyWeights(map)).unwrap()
    }

    pub(crate) fn tiny_backend_model() -> G1jCpu<TinyWeights> {
        let mut model = tiny_model();
        model.config.vocab_size = 258;
        let rows = (0..258)
            .flat_map(|id| (0..4).map(move |column| if id % 4 == column { 2. } else { -1. }));
        model
            .weights
            .0
            .insert("model.embeddings.weight".into(), bf16(rows));
        let head = (0..258)
            .flat_map(|id| (0..4).map(move |column| if id % 4 == column { 1. } else { 0. }));
        model.weights.0.insert("lm_head.weight".into(), bf16(head));
        model
    }

    pub(crate) fn tiny_backend_model_fails_after_first_layer() -> G1jCpu<TinyWeights> {
        let mut model = tiny_backend_model();
        model.weights.0.remove("model.layers.1.ffn.key.weight");
        model
    }

    #[test]
    fn full_two_layer_model_advances_and_fork_replays_with_projection_and_ffn() {
        let model = tiny_model();
        let mut state = model.zero_state().unwrap();
        let mut workspace = model.workspace();
        let first = model.step(&mut state, &mut workspace, 0).unwrap().to_vec();
        assert_eq!(first.len(), 4);
        assert!(first.iter().all(|value| value.is_finite()));
        assert!(state.layers[0].recurrent.matrix().iter().any(|x| *x != 0.));
        let mut fork = state.clone();
        let second = model.step(&mut state, &mut workspace, 1).unwrap().to_vec();
        let mut other_workspace = model.workspace();
        let fork_second = model.step(&mut fork, &mut other_workspace, 1).unwrap();
        assert_eq!(second, fork_second);
        assert_eq!(
            state.layers[1].recurrent.matrix(),
            fork.layers[1].recurrent.matrix()
        );
        let diverged = model
            .step(&mut fork, &mut other_workspace, 2)
            .unwrap()
            .to_vec();
        assert_ne!(second, diverged);
        let mut logits = [0.; 4];
        model.logits(&second, &mut logits).unwrap();
        assert!(logits.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn missing_tensor_and_out_of_vocabulary_fail_closed() {
        let mut model = tiny_model();
        let mut state = model.zero_state().unwrap();
        let mut workspace = model.workspace();
        assert!(matches!(
            model.step(&mut state, &mut workspace, 4),
            Err(CpuError::Token(4))
        ));
        let mut incompatible = model.zero_state().unwrap();
        incompatible.layers.pop();
        assert!(matches!(
            model.step(&mut incompatible, &mut workspace, 1),
            Err(CpuError::Shape)
        ));
        model.weights.0.remove("model.layers.1.ffn.key.weight");
        assert!(matches!(
            model.step(&mut state, &mut workspace, 1),
            Err(CpuError::Tensor(name)) if name == "model.layers.1.ffn.key.weight"
        ));
    }

    #[test]
    fn test_model_opt_in_accelerator_parity_and_cpu_preservation() {
        let model_default = tiny_model();
        assert!(!model_default.accelerator().is_cuda());

        let mut state_def = model_default.zero_state().unwrap();
        let mut work_def = model_default.workspace();
        let out_def_0 = model_default
            .step(&mut state_def, &mut work_def, 0)
            .unwrap()
            .to_vec();
        let out_def_1 = model_default
            .step(&mut state_def, &mut work_def, 1)
            .unwrap()
            .to_vec();

        // Model with explicit CPU accelerator
        let acc_cpu = Rwkv7Accelerator::new(swarm_cuda::BackendMode::Cpu).unwrap();
        let model_cpu = tiny_model().with_accelerator(acc_cpu);
        let mut state_cpu = model_cpu.zero_state().unwrap();
        let mut work_cpu = model_cpu.workspace();
        let out_cpu_0 = model_cpu
            .step(&mut state_cpu, &mut work_cpu, 0)
            .unwrap()
            .to_vec();
        let out_cpu_1 = model_cpu
            .step(&mut state_cpu, &mut work_cpu, 1)
            .unwrap()
            .to_vec();

        assert_eq!(out_def_0, out_cpu_0);
        assert_eq!(out_def_1, out_cpu_1);
        assert_eq!(
            state_def.layers[0].recurrent.matrix(),
            state_cpu.layers[0].recurrent.matrix()
        );

        // Model with opt-in Auto accelerator
        let acc_auto = Rwkv7Accelerator::new(swarm_cuda::BackendMode::Auto).unwrap();
        let model_auto = tiny_model().with_accelerator(acc_auto);
        let mut state_auto = model_auto.zero_state().unwrap();
        let mut work_auto = model_auto.workspace();
        let out_auto_0 = model_auto
            .step(&mut state_auto, &mut work_auto, 0)
            .unwrap()
            .to_vec();
        let out_auto_1 = model_auto
            .step(&mut state_auto, &mut work_auto, 1)
            .unwrap()
            .to_vec();

        for (x, y) in out_def_0.iter().zip(out_auto_0.iter()) {
            assert!((x - y).abs() < 1e-4);
        }
        for (x, y) in out_def_1.iter().zip(out_auto_1.iter()) {
            assert!((x - y).abs() < 1e-4);
        }
    }
}

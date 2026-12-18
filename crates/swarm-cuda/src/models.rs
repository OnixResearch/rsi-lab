//! GPU-resident and pure-Rust multi-layer inference models (RWKV-7 & Qwen3-8B)
//! with dependency-free safetensors loading and exact CPU reference parity.

use std::collections::HashMap;
use std::os::raw::c_void;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::SwarmGpuEngine;
use crate::cpu_ref::{
    gelu_f32, l2_normalize_scale_cpu, layernorm_1d_cpu, projection_linear_cpu,
    projection_linear_gelu_cpu, qwen3_rmsnorm_cpu, qwen3_rope_cpu, qwen3_swiglu_cpu,
    rwkv7_wkv_step_cpu,
};
use crate::cublas::sgemm_row_major_cpu;
use crate::driver::{CudaBuf, CudaError};
use crate::resident::ResidentRwkv7State;

// ============================================================================
// 1. Dependency-Free Safetensors v1 Loader
// ============================================================================

/// Parsed in-memory tensor loaded from safetensors.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorView {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Zero-dependency safetensors v1 container with support for F32 and BF16 tensors.
#[derive(Clone, Debug, Default)]
pub struct SafeTensors {
    tensors: HashMap<String, TensorView>,
}

impl SafeTensors {
    /// Loads tensors from safetensors v1 binary bytes.
    ///
    /// Converts BF16 values to IEEE-754 single-precision `f32` during load.
    #[allow(clippy::chunks_exact_to_as_chunks)]
    pub fn load_from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("safetensors payload too short (less than 8 bytes)".to_string());
        }

        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if bytes.len() < 8 + header_len {
            return Err(format!(
                "safetensors truncated: header length {header_len} exceeds total bytes {}",
                bytes.len()
            ));
        }

        let header_bytes = &bytes[8..8 + header_len];
        let header_val: serde_json::Value = serde_json::from_slice(header_bytes)
            .map_err(|e| format!("invalid safetensors JSON header: {e}"))?;

        let header_obj = header_val
            .as_object()
            .ok_or_else(|| "safetensors header root must be a JSON object".to_string())?;

        let data_base = 8 + header_len;
        let mut tensors = HashMap::new();

        for (name, meta) in header_obj {
            if name == "__metadata__" {
                continue;
            }

            let dtype = meta["dtype"]
                .as_str()
                .ok_or_else(|| format!("tensor '{name}' missing 'dtype' field"))?;

            let shape_arr = meta["shape"]
                .as_array()
                .ok_or_else(|| format!("tensor '{name}' missing 'shape' field"))?;

            let shape: Vec<usize> = shape_arr
                .iter()
                .map(|dim| {
                    dim.as_u64()
                        .map(|v| v as usize)
                        .ok_or_else(|| format!("tensor '{name}' has non-integer shape dimension"))
                })
                .collect::<Result<Vec<_>, _>>()?;

            let offsets_arr = meta["data_offsets"]
                .as_array()
                .ok_or_else(|| format!("tensor '{name}' missing 'data_offsets' field"))?;

            if offsets_arr.len() != 2 {
                return Err(format!(
                    "tensor '{name}' data_offsets must have length 2, got {}",
                    offsets_arr.len()
                ));
            }

            let start = offsets_arr[0]
                .as_u64()
                .ok_or_else(|| "invalid start offset".to_string())?
                as usize;
            let end = offsets_arr[1]
                .as_u64()
                .ok_or_else(|| "invalid end offset".to_string())? as usize;

            let abs_start = data_base + start;
            let abs_end = data_base + end;

            if abs_end > bytes.len() || abs_start > abs_end {
                return Err(format!(
                    "tensor '{name}' byte offsets [{start}, {end}] exceed file bounds {}",
                    bytes.len() - data_base
                ));
            }

            let slice = &bytes[abs_start..abs_end];
            let num_elements: usize = if shape.is_empty() {
                1
            } else {
                shape.iter().product()
            };

            let data = match dtype {
                "F32" => {
                    let expected_bytes = num_elements * 4;
                    if slice.len() != expected_bytes {
                        return Err(format!(
                            "tensor '{name}' byte size {} != expected {expected_bytes} for F32",
                            slice.len()
                        ));
                    }
                    slice
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                }
                "BF16" => {
                    let expected_bytes = num_elements * 2;
                    if slice.len() != expected_bytes {
                        return Err(format!(
                            "tensor '{name}' byte size {} != expected {expected_bytes} for BF16",
                            slice.len()
                        ));
                    }
                    slice
                        .chunks_exact(2)
                        .map(|c| {
                            let u = u16::from_le_bytes([c[0], c[1]]);
                            f32::from_bits((u as u32) << 16)
                        })
                        .collect()
                }
                other => {
                    return Err(format!(
                        "unsupported tensor dtype '{other}' for tensor '{name}'"
                    ));
                }
            };

            tensors.insert(
                name.clone(),
                TensorView {
                    name: name.clone(),
                    shape,
                    data,
                },
            );
        }

        Ok(Self { tensors })
    }

    /// Serializes tensors into a safetensors v1 binary byte vector.
    pub fn save_to_bytes(tensors: &[(&str, &[usize], &[f32])], use_bf16: bool) -> Vec<u8> {
        let mut header_map = serde_json::Map::new();
        let mut binary_data = Vec::new();

        for &(name, shape, data) in tensors {
            let start_offset = binary_data.len();
            let dtype = if use_bf16 { "BF16" } else { "F32" };

            if use_bf16 {
                for &val in data {
                    let bits = val.to_bits();
                    let bf16_bits = (bits >> 16) as u16;
                    binary_data.extend_from_slice(&bf16_bits.to_le_bytes());
                }
            } else {
                for &val in data {
                    binary_data.extend_from_slice(&val.to_le_bytes());
                }
            }

            let end_offset = binary_data.len();
            let shape_val: Vec<serde_json::Value> = shape
                .iter()
                .map(|&dim| serde_json::Value::from(dim as u64))
                .collect();

            let mut meta_obj = serde_json::Map::new();
            meta_obj.insert("dtype".to_string(), serde_json::Value::from(dtype));
            meta_obj.insert("shape".to_string(), serde_json::Value::Array(shape_val));
            meta_obj.insert(
                "data_offsets".to_string(),
                serde_json::Value::Array(vec![
                    serde_json::Value::from(start_offset as u64),
                    serde_json::Value::from(end_offset as u64),
                ]),
            );

            header_map.insert(name.to_string(), serde_json::Value::Object(meta_obj));
        }

        let header_json_str = serde_json::to_string(&header_map).unwrap();
        let header_bytes = header_json_str.as_bytes();
        let header_len = header_bytes.len() as u64;

        let mut out = Vec::with_capacity(8 + header_bytes.len() + binary_data.len());
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.extend_from_slice(&binary_data);
        out
    }

    /// Looks up a tensor by name.
    pub fn get(&self, name: &str) -> Option<&TensorView> {
        self.tensors.get(name)
    }

    /// Iterates over all tensor names in this SafeTensors archive.
    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// Returns the number of tensors contained.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` if empty.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// Loads a `SafeTensors` container directly from a file path.
///
/// Supports both IEEE-754 F32 and BF16 tensors, converting BF16 to F32 on load.
pub fn load_safetensors_file<P: AsRef<Path>>(path: P) -> Result<SafeTensors, String> {
    let p = path.as_ref();
    let bytes = std::fs::read(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
    SafeTensors::load_from_bytes(&bytes)
}

// ============================================================================
// 1b. Multi-Layer Projection.head Model
// ============================================================================

/// Configuration for `Projection.head` multi-layer MLP.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadCfg {
    pub feature_dim: usize,
    pub proj_dim: usize,
    pub width: usize,
    pub depth: usize,
}

/// Metadata stored in `projection.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectionMeta {
    #[serde(default)]
    pub projection_sha256: String,
    pub head_cfg: HeadCfg,
}

/// A single linear projection layer with weights and optional bias.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearLayer {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weight: Vec<f32>, // row-major [out_dim, in_dim]
    pub bias: Option<Vec<f32>>,
}

/// 1D LayerNorm layer with learnable weight and bias.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerNorm1d {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub eps: f32,
}

/// Complete multi-layer `Projection.head` model.
///
/// Pipeline: `x -> inp -> gelu -> [hidden[i] -> norms[i] -> gelu]* -> out -> L2-normalize -> logit_scale`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionHead {
    pub inp: LinearLayer,
    pub hidden: Vec<LinearLayer>,
    pub norms: Vec<Option<LayerNorm1d>>,
    pub out: LinearLayer,
    pub logit_scale: f32,
    pub sha256: String,
    pub meta: Option<ProjectionMeta>,
}

impl ProjectionHead {
    /// Loads a `Projection.head` or `action_head.safetensors` directly from a `.safetensors` file
    /// (supporting both `head.*` prefixed keys and unprefixed keys).
    pub fn load_safetensors_file<P: AsRef<Path>>(wt_path: P) -> Result<Self, String> {
        let wt_path = wt_path.as_ref();
        let wt_bytes = std::fs::read(wt_path)
            .map_err(|e| format!("failed to read {}: {e}", wt_path.display()))?;
        let mut hasher = Sha256::new();
        hasher.update(&wt_bytes);
        let computed_sha256 = format!("{:x}", hasher.finalize());
        let st = SafeTensors::load_from_bytes(&wt_bytes)?;
        Self::from_safetensors_parsed(&st, computed_sha256, None)
    }

    fn from_safetensors_parsed(
        st: &SafeTensors,
        sha256: String,
        meta: Option<ProjectionMeta>,
    ) -> Result<Self, String> {
        let key_prefix = if st.get("head.inp.weight").is_some() {
            "head."
        } else {
            ""
        };
        let load_linear = |name: &str| -> Result<LinearLayer, String> {
            let wt = st
                .get(&format!("{key_prefix}{name}.weight"))
                .ok_or_else(|| format!("missing tensor '{key_prefix}{name}.weight'"))?;
            if wt.shape.len() != 2 {
                return Err(format!(
                    "tensor '{key_prefix}{name}.weight' expected 2D shape, got {:?}",
                    wt.shape
                ));
            }
            let out_dim = wt.shape[0];
            let in_dim = wt.shape[1];
            let bias = st
                .get(&format!("{key_prefix}{name}.bias"))
                .map(|b| b.data.clone());
            Ok(LinearLayer {
                out_dim,
                in_dim,
                weight: wt.data.clone(),
                bias,
            })
        };

        let inp = load_linear("inp")?;
        let mut hidden = Vec::new();
        let mut norms = Vec::new();
        let mut idx = 0usize;
        while st
            .get(&format!("{key_prefix}hidden.{idx}.weight"))
            .is_some()
        {
            hidden.push(load_linear(&format!("hidden.{idx}"))?);
            let nrm = match (
                st.get(&format!("{key_prefix}norms.{idx}.weight")),
                st.get(&format!("{key_prefix}norms.{idx}.bias")),
            ) {
                (Some(w), Some(b)) => Some(LayerNorm1d {
                    weight: w.data.clone(),
                    bias: b.data.clone(),
                    eps: 1e-5,
                }),
                _ => None,
            };
            norms.push(nrm);
            idx += 1;
        }

        let out = load_linear("out")?;
        let logit_scale = st
            .get("logit_scale")
            .map(|t| t.data.first().copied().unwrap_or(1.0f32))
            .unwrap_or(1.0f32);

        Ok(Self {
            inp,
            hidden,
            norms,
            out,
            logit_scale,
            sha256,
            meta,
        })
    }

    /// Loads a `Projection.head` checkpoint from directory containing `projection.json` and `projection.safetensors`.
    pub fn load_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref();
        let meta_path = dir.join("projection.json");
        let wt_path = dir.join("projection.safetensors");

        let wt_bytes = std::fs::read(&wt_path)
            .map_err(|e| format!("failed to read {}: {e}", wt_path.display()))?;

        let mut hasher = Sha256::new();
        hasher.update(&wt_bytes);
        let computed_sha256 = format!("{:x}", hasher.finalize());

        let meta = if meta_path.exists() {
            let meta_str = std::fs::read_to_string(&meta_path)
                .map_err(|e| format!("failed to read {}: {e}", meta_path.display()))?;
            let parsed: ProjectionMeta = serde_json::from_str(&meta_str)
                .map_err(|e| format!("failed to parse {}: {e}", meta_path.display()))?;
            Some(parsed)
        } else {
            None
        };

        let st = SafeTensors::load_from_bytes(&wt_bytes)?;
        Self::from_safetensors_parsed(&st, computed_sha256, meta)
    }

    /// Constructs a deterministic synthetic `ProjectionHead` for testing.
    pub fn synthetic(feature_dim: usize, width: usize, depth: usize, proj_dim: usize) -> Self {
        assert!(depth >= 2, "depth must be >= 2 (inp + out)");
        let mut prng = DeterministicPrng::new(0x4242_1337_ABCD_EF01);
        let scale = 0.05f32;

        let inp = LinearLayer {
            out_dim: width,
            in_dim: feature_dim,
            weight: prng.gen_vec(width * feature_dim, scale),
            bias: Some(prng.gen_vec(width, scale)),
        };

        let num_hidden = depth.saturating_sub(2);
        let mut hidden = Vec::with_capacity(num_hidden);
        let mut norms = Vec::with_capacity(num_hidden);

        for _ in 0..num_hidden {
            hidden.push(LinearLayer {
                out_dim: width,
                in_dim: width,
                weight: prng.gen_vec(width * width, scale),
                bias: Some(prng.gen_vec(width, scale)),
            });
            norms.push(Some(LayerNorm1d {
                weight: vec![1.0f32; width],
                bias: vec![0.0f32; width],
                eps: 1e-5,
            }));
        }

        let out = LinearLayer {
            out_dim: proj_dim,
            in_dim: width,
            weight: prng.gen_vec(proj_dim * width, scale),
            bias: Some(prng.gen_vec(proj_dim, scale)),
        };

        Self {
            inp,
            hidden,
            norms,
            out,
            logit_scale: 2.5f32,
            sha256: "synthetic_sha256".to_string(),
            meta: Some(ProjectionMeta {
                projection_sha256: "synthetic_sha256".to_string(),
                head_cfg: HeadCfg {
                    feature_dim,
                    proj_dim,
                    width,
                    depth,
                },
            }),
        }
    }

    /// Saves this projection head into a directory containing `projection.json` and `projection.safetensors`.
    pub fn save_dir<P: AsRef<Path>>(&self, dir: P, use_bf16: bool) -> Result<(), String> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create dir {}: {e}", dir.display()))?;

        let mut tensor_list: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();

        tensor_list.push((
            "head.inp.weight".to_string(),
            vec![self.inp.out_dim, self.inp.in_dim],
            self.inp.weight.clone(),
        ));
        if let Some(b) = &self.inp.bias {
            tensor_list.push((
                "head.inp.bias".to_string(),
                vec![self.inp.out_dim],
                b.clone(),
            ));
        }

        for (i, layer) in self.hidden.iter().enumerate() {
            tensor_list.push((
                format!("head.hidden.{i}.weight"),
                vec![layer.out_dim, layer.in_dim],
                layer.weight.clone(),
            ));
            if let Some(b) = &layer.bias {
                tensor_list.push((
                    format!("head.hidden.{i}.bias"),
                    vec![layer.out_dim],
                    b.clone(),
                ));
            }
            if let Some(Some(norm)) = self.norms.get(i) {
                tensor_list.push((
                    format!("head.norms.{i}.weight"),
                    vec![norm.weight.len()],
                    norm.weight.clone(),
                ));
                tensor_list.push((
                    format!("head.norms.{i}.bias"),
                    vec![norm.bias.len()],
                    norm.bias.clone(),
                ));
            }
        }

        tensor_list.push((
            "head.out.weight".to_string(),
            vec![self.out.out_dim, self.out.in_dim],
            self.out.weight.clone(),
        ));
        if let Some(b) = &self.out.bias {
            tensor_list.push((
                "head.out.bias".to_string(),
                vec![self.out.out_dim],
                b.clone(),
            ));
        }

        tensor_list.push(("logit_scale".to_string(), vec![1], vec![self.logit_scale]));

        let tensor_refs: Vec<(&str, &[usize], &[f32])> = tensor_list
            .iter()
            .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
            .collect();

        let bytes = SafeTensors::save_to_bytes(&tensor_refs, use_bf16);

        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let sha256_hex = format!("{:x}", hasher.finalize());

        let wt_path = dir.join("projection.safetensors");
        std::fs::write(&wt_path, &bytes)
            .map_err(|e| format!("failed to write {}: {e}", wt_path.display()))?;

        let meta = ProjectionMeta {
            projection_sha256: sha256_hex,
            head_cfg: HeadCfg {
                feature_dim: self.inp.in_dim,
                proj_dim: self.out.out_dim,
                width: self.inp.out_dim,
                depth: self.hidden.len() + 2,
            },
        };
        let meta_json = serde_json::to_string_pretty(&meta)
            .map_err(|e| format!("failed to serialize projection meta: {e}"))?;
        let meta_path = dir.join("projection.json");
        std::fs::write(&meta_path, meta_json)
            .map_err(|e| format!("failed to write {}: {e}", meta_path.display()))?;

        Ok(())
    }

    /// Pure-Rust exact CPU reference multi-layer forward pass.
    ///
    /// Pipeline: `inp -> gelu -> [hidden[i] -> norms[i] -> gelu]* -> out -> L2-normalize -> logit_scale`.
    pub fn forward_cpu(&self, x: &[f32], out: &mut [f32], batch: usize) -> Result<(), String> {
        self.forward_cpu_with_scale(x, out, batch, self.logit_scale)
    }

    /// Pure-Rust exact CPU reference multi-layer forward pass with explicit output scale
    /// (pass `1.0` for unit-norm `z0 = F.normalize(head(x), dim=-1)`).
    pub fn forward_cpu_with_scale(
        &self,
        x: &[f32],
        out: &mut [f32],
        batch: usize,
        output_scale: f32,
    ) -> Result<(), String> {
        let expected_x = batch * self.inp.in_dim;
        let expected_out = batch * self.out.out_dim;
        if x.len() != expected_x {
            return Err(format!("x len {} != expected {}", x.len(), expected_x));
        }
        if out.len() != expected_out {
            return Err(format!(
                "out len {} != expected {}",
                out.len(),
                expected_out
            ));
        }

        let mut h = vec![0.0f32; batch * self.inp.out_dim];
        projection_linear_gelu_cpu(
            x,
            &self.inp.weight,
            self.inp.bias.as_deref(),
            &mut h,
            batch,
            self.inp.in_dim,
            self.inp.out_dim,
        )
        .map_err(|e| e.to_string())?;

        for (idx, layer) in self.hidden.iter().enumerate() {
            let mut next_h = vec![0.0f32; batch * layer.out_dim];
            projection_linear_cpu(
                &h,
                &layer.weight,
                layer.bias.as_deref(),
                &mut next_h,
                batch,
                layer.in_dim,
                layer.out_dim,
            )
            .map_err(|e| e.to_string())?;

            if let Some(Some(norm)) = self.norms.get(idx) {
                let mut normed = vec![0.0f32; batch * layer.out_dim];
                layernorm_1d_cpu(
                    &next_h,
                    Some(&norm.weight),
                    Some(&norm.bias),
                    &mut normed,
                    batch,
                    layer.out_dim,
                    norm.eps,
                )
                .map_err(|e| e.to_string())?;
                next_h = normed;
            }

            for v in next_h.iter_mut() {
                *v = gelu_f32(*v);
            }
            h = next_h;
        }

        let mut y = vec![0.0f32; batch * self.out.out_dim];
        projection_linear_cpu(
            &h,
            &self.out.weight,
            self.out.bias.as_deref(),
            &mut y,
            batch,
            self.out.in_dim,
            self.out.out_dim,
        )
        .map_err(|e| e.to_string())?;

        l2_normalize_scale_cpu(&y, out, batch, self.out.out_dim, output_scale)
            .map_err(|e| e.to_string())?;

        Ok(())
    }
}

// ============================================================================
// 2. Deterministic PRNG for Synthetic Weights
// ============================================================================

/// Zero-dependency deterministic pseudo-random number generator (xorshift64).
struct DeterministicPrng {
    state: u64,
}

impl DeterministicPrng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x853c49e6748fea9b } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = self.next_u64();
        let norm = (u as f64) / (u64::MAX as f64);
        ((norm * 2.0 - 1.0) as f32) * scale
    }

    fn gen_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            v.push(self.next_f32(scale));
        }
        v
    }
}

// ============================================================================
// 3. Multi-Layer RWKV-7 Model
// ============================================================================

/// Weights for a single RWKV-7 transformer layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv7LayerWeights {
    pub w_r: Vec<f32>,     // [d_model, d_model]
    pub w_w: Vec<f32>,     // [d_model, d_model]
    pub w_k: Vec<f32>,     // [d_model, d_model]
    pub w_v: Vec<f32>,     // [d_model, d_model]
    pub w_a: Vec<f32>,     // [d_model, d_model]
    pub w_g: Vec<f32>,     // [d_model, d_model]
    pub w_o: Vec<f32>,     // [d_model, d_model]
    pub ffn_key: Vec<f32>, // [d_model, d_ffn]
    pub ffn_val: Vec<f32>, // [d_ffn, d_model]
}

/// Multi-layer RWKV-7 model architecture and parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Rwkv7Model {
    pub num_layers: usize,
    pub d_model: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub d_ffn: usize,
    pub layers: Vec<Rwkv7LayerWeights>,
}

/// Lightweight seek-based safetensors reader for multi-gigabyte BF16/F32 HF checkpoints
/// so individual layers can be loaded without buffering the entire model file in RAM.
struct StreamingSafeTensors {
    file: std::fs::File,
    data_base: u64,
    header: serde_json::Map<String, serde_json::Value>,
}

impl StreamingSafeTensors {
    fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        use std::io::Read;
        let path = path.as_ref();
        let mut file = std::fs::File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("failed to read safetensors header len: {e}"))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("failed to read safetensors header JSON: {e}"))?;
        let header_val: serde_json::Value = serde_json::from_slice(&header_bytes)
            .map_err(|e| format!("invalid safetensors header JSON: {e}"))?;
        let header = header_val
            .as_object()
            .cloned()
            .ok_or_else(|| "safetensors header root must be an object".to_string())?;
        Ok(Self {
            file,
            data_base: (8 + header_len) as u64,
            header,
        })
    }

    fn read_tensor_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        use std::io::{Read, Seek, SeekFrom};
        let meta = self
            .header
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in safetensors"))?;
        let dtype = meta["dtype"]
            .as_str()
            .ok_or_else(|| format!("tensor '{name}' missing dtype"))?;
        let shape: Vec<usize> = meta["shape"]
            .as_array()
            .ok_or_else(|| format!("tensor '{name}' missing shape"))?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let offsets = meta["data_offsets"]
            .as_array()
            .ok_or_else(|| format!("tensor '{name}' missing data_offsets"))?;
        let start = offsets[0].as_u64().unwrap_or(0);
        let end = offsets[1].as_u64().unwrap_or(0);
        let byte_len = (end - start) as usize;

        self.file
            .seek(SeekFrom::Start(self.data_base + start))
            .map_err(|e| format!("seek failed for '{name}': {e}"))?;
        let mut buf = vec![0u8; byte_len];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("read failed for '{name}': {e}"))?;

        let num_elems: usize = if shape.is_empty() {
            1
        } else {
            shape.iter().product()
        };

        let data = match dtype {
            "BF16" => {
                if buf.len() != num_elems * 2 {
                    return Err(format!("byte len mismatch for BF16 tensor '{name}'"));
                }
                buf.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                    .collect()
            }
            "F32" => {
                if buf.len() != num_elems * 4 {
                    return Err(format!("byte len mismatch for F32 tensor '{name}'"));
                }
                buf.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            }
            other => return Err(format!("unsupported dtype '{other}' for tensor '{name}'")),
        };
        Ok((shape, data))
    }
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = row[c];
        }
    }
    dst
}

impl Rwkv7Model {
    /// Loads real HuggingFace FLA RWKV-7 safetensors weights (`config.json` + `model.safetensors`)
    /// directly via seek-based streaming without allocating unused tensors.
    ///
    /// Pass `max_layers: Some(k)` to load the first `k` layers (e.g., for memory-bounded
    /// single-layer or partial-depth GPU execution) or `None` for all layers.
    pub fn load_safetensors_dir<P: AsRef<Path>>(
        dir: P,
        max_layers: Option<usize>,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg_path = dir.join("config.json");
        let model_path = dir.join("model.safetensors");
        let cfg_str = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_str)
            .map_err(|e| format!("failed to parse {}: {e}", cfg_path.display()))?;

        let total_layers = cfg["num_hidden_layers"]
            .as_u64()
            .ok_or_else(|| "RWKV-7 config.json missing num_hidden_layers".to_string())?
            as usize;
        let d_model = cfg["hidden_size"]
            .as_u64()
            .ok_or_else(|| "RWKV-7 config.json missing hidden_size".to_string())?
            as usize;
        let head_dim = cfg["head_dim"]
            .as_u64()
            .ok_or_else(|| "RWKV-7 config.json missing head_dim".to_string())?
            as usize;
        let heads = cfg["num_heads"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or(d_model / head_dim);
        let d_ffn = cfg["intermediate_size"]
            .as_u64()
            .ok_or_else(|| "RWKV-7 config.json missing intermediate_size".to_string())?
            as usize;
        let w_rank = cfg["decay_low_rank_dim"].as_u64().unwrap_or(96) as usize;
        let a_rank = cfg["a_low_rank_dim"].as_u64().unwrap_or(96) as usize;
        let g_rank = cfg["gate_low_rank_dim"].as_u64().unwrap_or(256) as usize;

        if heads * head_dim != d_model {
            return Err(format!(
                "RWKV-7 heads ({heads}) * head_dim ({head_dim}) != d_model ({d_model})"
            ));
        }

        let num_layers = max_layers.unwrap_or(total_layers).min(total_layers).max(1);
        let mut reader = StreamingSafeTensors::open(&model_path)?;
        let mut layers = Vec::with_capacity(num_layers);

        for l in 0..num_layers {
            let p = format!("model.layers.{l}");
            let (_, w_r) = reader.read_tensor_f32(&format!("{p}.attn.r_proj.weight"))?;
            let (_, w_k) = reader.read_tensor_f32(&format!("{p}.attn.k_proj.weight"))?;
            let (_, w_v) = reader.read_tensor_f32(&format!("{p}.attn.v_proj.weight"))?;
            let (_, w_o) = reader.read_tensor_f32(&format!("{p}.attn.o_proj.weight"))?;

            let mut reconstruct_lora =
                |name0: &str, name2: &str, expected_rank: usize| -> Result<Vec<f32>, String> {
                    let (s0, lora0) = reader.read_tensor_f32(name0)?;
                    let (_s2, lora2) = reader.read_tensor_f32(name2)?;
                    let rank = s0.first().copied().unwrap_or(expected_rank);
                    let mut w = vec![0.0f32; d_model * d_model];
                    for i in 0..d_model {
                        let out_row = &mut w[i * d_model..(i + 1) * d_model];
                        for r in 0..rank {
                            let val2 = lora2[i * rank + r];
                            let row0 = &lora0[r * d_model..(r + 1) * d_model];
                            for j in 0..d_model {
                                out_row[j] += val2 * row0[j];
                            }
                        }
                    }
                    Ok(w)
                };

            let w_w = reconstruct_lora(
                &format!("{p}.attn.w_lora.lora.0.weight"),
                &format!("{p}.attn.w_lora.lora.2.weight"),
                w_rank,
            )?;
            let w_a = reconstruct_lora(
                &format!("{p}.attn.a_lora.lora.0.weight"),
                &format!("{p}.attn.a_lora.lora.2.weight"),
                a_rank,
            )?;
            let w_g = reconstruct_lora(
                &format!("{p}.attn.g_lora.lora.0.weight"),
                &format!("{p}.attn.g_lora.lora.2.weight"),
                g_rank,
            )?;

            let (_, ffn_key_raw) = reader.read_tensor_f32(&format!("{p}.ffn.key.weight"))?;
            let (_, ffn_val_raw) = reader.read_tensor_f32(&format!("{p}.ffn.value.weight"))?;
            let ffn_key = transpose_2d(&ffn_key_raw, d_ffn, d_model);
            let ffn_val = transpose_2d(&ffn_val_raw, d_model, d_ffn);

            layers.push(Rwkv7LayerWeights {
                w_r,
                w_w,
                w_k,
                w_v,
                w_a,
                w_g,
                w_o,
                ffn_key,
                ffn_val,
            });
        }

        Ok(Self {
            num_layers,
            d_model,
            heads,
            head_dim,
            d_ffn,
            layers,
        })
    }

    /// Constructs a deterministic synthetic RWKV-7 model with normalized weights.
    pub fn synthetic(
        num_layers: usize,
        d_model: usize,
        heads: usize,
        head_dim: usize,
        d_ffn: usize,
    ) -> Self {
        assert_eq!(
            heads * head_dim,
            d_model,
            "heads ({heads}) * head_dim ({head_dim}) must equal d_model ({d_model})"
        );

        let mut prng = DeterministicPrng::new(0x1234_5678_9ABC_DEF0);
        let scale = 0.02f32 / (d_model as f32).sqrt();

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(Rwkv7LayerWeights {
                w_r: prng.gen_vec(d_model * d_model, scale),
                w_w: prng.gen_vec(d_model * d_model, scale),
                w_k: prng.gen_vec(d_model * d_model, scale),
                w_v: prng.gen_vec(d_model * d_model, scale),
                w_a: prng.gen_vec(d_model * d_model, scale),
                w_g: prng.gen_vec(d_model * d_model, scale),
                w_o: prng.gen_vec(d_model * d_model, scale),
                ffn_key: prng.gen_vec(d_model * d_ffn, scale),
                ffn_val: prng.gen_vec(d_ffn * d_model, scale),
            });
        }

        Self {
            num_layers,
            d_model,
            heads,
            head_dim,
            d_ffn,
            layers,
        }
    }

    /// Pure-Rust exact CPU reference multi-layer forward pass for a single token step across `batch`.
    pub fn forward_cpu(
        &self,
        states: &mut [Vec<f32>],
        x: &[f32],
        out: &mut [f32],
        batch: usize,
    ) -> Result<(), CudaError> {
        let expected_x = batch * self.d_model;
        if x.len() != expected_x || out.len() != expected_x {
            return Err(CudaError::BufferMismatch {
                expected: expected_x,
                actual: x.len(),
            });
        }
        if states.len() != self.num_layers {
            return Err(CudaError::BufferMismatch {
                expected: self.num_layers,
                actual: states.len(),
            });
        }

        let state_len = batch * self.heads * self.head_dim * self.head_dim;
        for s in states.iter() {
            if s.len() != state_len {
                return Err(CudaError::BufferMismatch {
                    expected: state_len,
                    actual: s.len(),
                });
            }
        }

        let d_model = self.d_model;
        let d_ffn = self.d_ffn;

        let mut curr_x = x.to_vec();

        for (l, layer) in self.layers.iter().enumerate() {
            let mut r = vec![0.0f32; batch * d_model];
            let mut w = vec![0.0f32; batch * d_model];
            let mut k = vec![0.0f32; batch * d_model];
            let mut v = vec![0.0f32; batch * d_model];
            let mut a = vec![0.0f32; batch * d_model];
            let mut g = vec![0.0f32; batch * d_model];

            sgemm_row_major_cpu(
                batch, d_model, d_model, 1.0, &curr_x, &layer.w_r, 0.0, &mut r,
            );
            sgemm_row_major_cpu(
                batch, d_model, d_model, 1.0, &curr_x, &layer.w_w, 0.0, &mut w,
            );
            sgemm_row_major_cpu(
                batch, d_model, d_model, 1.0, &curr_x, &layer.w_k, 0.0, &mut k,
            );
            sgemm_row_major_cpu(
                batch, d_model, d_model, 1.0, &curr_x, &layer.w_v, 0.0, &mut v,
            );
            sgemm_row_major_cpu(
                batch, d_model, d_model, 1.0, &curr_x, &layer.w_a, 0.0, &mut a,
            );
            sgemm_row_major_cpu(
                batch, d_model, d_model, 1.0, &curr_x, &layer.w_g, 0.0, &mut g,
            );

            let mut w_decay = vec![0.0f32; batch * d_model];
            let mut b_vec = vec![0.0f32; batch * d_model];
            for i in 0..batch * d_model {
                w_decay[i] = 1.0f32 / (1.0f32 + (-w[i]).exp());
                b_vec[i] = -k[i] * a[i];
            }

            let mut attn_out = vec![0.0f32; batch * d_model];
            rwkv7_wkv_step_cpu(
                &mut states[l],
                &w_decay,
                &a,
                &b_vec,
                &v,
                &k,
                &r,
                &mut attn_out,
                batch,
                self.heads,
                self.head_dim,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string()))?;

            for i in 0..batch * d_model {
                let sig = 1.0f32 / (1.0f32 + (-g[i]).exp());
                attn_out[i] *= sig;
            }

            let mut proj_out = vec![0.0f32; batch * d_model];
            sgemm_row_major_cpu(
                batch,
                d_model,
                d_model,
                1.0,
                &attn_out,
                &layer.w_o,
                0.0,
                &mut proj_out,
            );

            for i in 0..batch * d_model {
                curr_x[i] += proj_out[i];
            }

            let mut ffn_k = vec![0.0f32; batch * d_ffn];
            sgemm_row_major_cpu(
                batch,
                d_ffn,
                d_model,
                1.0,
                &curr_x,
                &layer.ffn_key,
                0.0,
                &mut ffn_k,
            );

            let mut ffn_act = vec![0.0f32; batch * d_ffn];
            for i in 0..batch * d_ffn {
                let val = ffn_k[i].max(0.0f32);
                ffn_act[i] = val * val;
            }

            let mut ffn_out = vec![0.0f32; batch * d_model];
            sgemm_row_major_cpu(
                batch,
                d_model,
                d_ffn,
                1.0,
                &ffn_act,
                &layer.ffn_val,
                0.0,
                &mut ffn_out,
            );

            for i in 0..batch * d_model {
                curr_x[i] += ffn_out[i];
            }
        }

        out.copy_from_slice(&curr_x);
        Ok(())
    }
}

/// GPU-resident weights for a single RWKV-7 layer.
struct GpuRwkv7LayerWeights {
    w_r: CudaBuf<f32>,
    w_w: CudaBuf<f32>,
    w_k: CudaBuf<f32>,
    w_v: CudaBuf<f32>,
    w_a: CudaBuf<f32>,
    w_g: CudaBuf<f32>,
    w_o: CudaBuf<f32>,
    ffn_key: CudaBuf<f32>,
    ffn_val: CudaBuf<f32>,
}

/// Preallocated device scratch buffers for RWKV-7 multi-layer execution.
struct GpuRwkv7Scratch {
    d_x: CudaBuf<f32>,
    d_r: CudaBuf<f32>,
    d_w: CudaBuf<f32>,
    d_k: CudaBuf<f32>,
    d_v: CudaBuf<f32>,
    d_a: CudaBuf<f32>,
    d_g: CudaBuf<f32>,
    d_w_decay: CudaBuf<f32>,
    d_b_vec: CudaBuf<f32>,
    d_attn_out: CudaBuf<f32>,
    d_proj_out: CudaBuf<f32>,
    d_ffn_k: CudaBuf<f32>,
    d_ffn_act: CudaBuf<f32>,
    d_ffn_out: CudaBuf<f32>,
}

/// GPU-resident multi-layer RWKV-7 inference engine.
pub struct ResidentRwkv7Model {
    model: Rwkv7Model,
    engine: SwarmGpuEngine,
    batch: usize,
    states: Vec<ResidentRwkv7State>,
    gpu_layers: Option<Vec<GpuRwkv7LayerWeights>>,
    scratch: Option<GpuRwkv7Scratch>,
}

impl ResidentRwkv7Model {
    /// Creates a GPU-resident (or CPU fallback) multi-layer RWKV-7 model.
    pub fn new(
        engine: &SwarmGpuEngine,
        model: &Rwkv7Model,
        batch: usize,
    ) -> Result<Self, CudaError> {
        let mut states = Vec::with_capacity(model.num_layers);
        for _ in 0..model.num_layers {
            states.push(ResidentRwkv7State::new(
                engine,
                batch,
                model.heads,
                model.head_dim,
            )?);
        }

        let (gpu_layers, scratch) =
            if let (Some(ctx), Some(_)) = (engine.cuda_context(), engine.cublas()) {
                let mut g_layers = Vec::with_capacity(model.num_layers);
                for layer in &model.layers {
                    g_layers.push(GpuRwkv7LayerWeights {
                        w_r: CudaBuf::from_slice(ctx, &layer.w_r)?,
                        w_w: CudaBuf::from_slice(ctx, &layer.w_w)?,
                        w_k: CudaBuf::from_slice(ctx, &layer.w_k)?,
                        w_v: CudaBuf::from_slice(ctx, &layer.w_v)?,
                        w_a: CudaBuf::from_slice(ctx, &layer.w_a)?,
                        w_g: CudaBuf::from_slice(ctx, &layer.w_g)?,
                        w_o: CudaBuf::from_slice(ctx, &layer.w_o)?,
                        ffn_key: CudaBuf::from_slice(ctx, &layer.ffn_key)?,
                        ffn_val: CudaBuf::from_slice(ctx, &layer.ffn_val)?,
                    });
                }

                let d_model = model.d_model;
                let d_ffn = model.d_ffn;
                let total_m = batch * d_model;
                let total_ffn = batch * d_ffn;

                let scratch = GpuRwkv7Scratch {
                    d_x: CudaBuf::alloc(ctx, total_m)?,
                    d_r: CudaBuf::alloc(ctx, total_m)?,
                    d_w: CudaBuf::alloc(ctx, total_m)?,
                    d_k: CudaBuf::alloc(ctx, total_m)?,
                    d_v: CudaBuf::alloc(ctx, total_m)?,
                    d_a: CudaBuf::alloc(ctx, total_m)?,
                    d_g: CudaBuf::alloc(ctx, total_m)?,
                    d_w_decay: CudaBuf::alloc(ctx, total_m)?,
                    d_b_vec: CudaBuf::alloc(ctx, total_m)?,
                    d_attn_out: CudaBuf::alloc(ctx, total_m)?,
                    d_proj_out: CudaBuf::alloc(ctx, total_m)?,
                    d_ffn_k: CudaBuf::alloc(ctx, total_ffn)?,
                    d_ffn_act: CudaBuf::alloc(ctx, total_ffn)?,
                    d_ffn_out: CudaBuf::alloc(ctx, total_m)?,
                };

                (Some(g_layers), Some(scratch))
            } else {
                (None, None)
            };

        Ok(Self {
            model: model.clone(),
            engine: engine.clone(),
            batch,
            states,
            gpu_layers,
            scratch,
        })
    }

    /// Executes a full multi-layer recurrent forward pass for a single token across `batch`.
    #[allow(clippy::needless_range_loop)]
    pub fn forward(&mut self, x: &[f32], out: &mut [f32]) -> Result<(), CudaError> {
        let expected_len = self.batch * self.model.d_model;
        if x.len() != expected_len || out.len() != expected_len {
            return Err(CudaError::BufferMismatch {
                expected: expected_len,
                actual: x.len(),
            });
        }

        if let (Some(gpu_layers), Some(scratch), Some(cublas), Some(ctx)) = (
            &self.gpu_layers,
            &mut self.scratch,
            self.engine.cublas().cloned(),
            self.engine.cuda_context(),
        ) {
            scratch.d_x.copy_from_host(x)?;

            let batch = self.batch;
            let d_model = self.model.d_model;
            let d_ffn = self.model.d_ffn;
            let block_size = 256u32;
            let total_m = batch * d_model;
            let grid_m = (total_m as u32).div_ceil(block_size).max(1);
            let total_ffn = batch * d_ffn;
            let grid_ffn = (total_ffn as u32).div_ceil(block_size).max(1);

            for l in 0..self.model.num_layers {
                let layer = &gpu_layers[l];

                cublas.sgemm_row_major(
                    batch,
                    d_model,
                    d_model,
                    1.0,
                    &scratch.d_x,
                    &layer.w_r,
                    0.0,
                    &mut scratch.d_r,
                )?;
                cublas.sgemm_row_major(
                    batch,
                    d_model,
                    d_model,
                    1.0,
                    &scratch.d_x,
                    &layer.w_w,
                    0.0,
                    &mut scratch.d_w,
                )?;
                cublas.sgemm_row_major(
                    batch,
                    d_model,
                    d_model,
                    1.0,
                    &scratch.d_x,
                    &layer.w_k,
                    0.0,
                    &mut scratch.d_k,
                )?;
                cublas.sgemm_row_major(
                    batch,
                    d_model,
                    d_model,
                    1.0,
                    &scratch.d_x,
                    &layer.w_v,
                    0.0,
                    &mut scratch.d_v,
                )?;
                cublas.sgemm_row_major(
                    batch,
                    d_model,
                    d_model,
                    1.0,
                    &scratch.d_x,
                    &layer.w_a,
                    0.0,
                    &mut scratch.d_a,
                )?;
                cublas.sgemm_row_major(
                    batch,
                    d_model,
                    d_model,
                    1.0,
                    &scratch.d_x,
                    &layer.w_g,
                    0.0,
                    &mut scratch.d_g,
                )?;

                // d_w_decay = sigmoid(d_w) on GPU
                scratch
                    .d_w_decay
                    .copy_from_device_prefix(&scratch.d_w, total_m)?;
                {
                    let mut wd_p = scratch.d_w_decay.as_dptr();
                    let mut n_i = total_m as i32;
                    let mut args: [*mut c_void; 2] = [
                        &mut wd_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "sigmoid_inplace_f32",
                            (grid_m, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // d_b_vec = -d_k * d_a on GPU
                {
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut a_p = scratch.d_a.as_dptr();
                    let mut b_p = scratch.d_b_vec.as_dptr();
                    let mut n_i = total_m as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut k_p as *mut _ as *mut c_void,
                        &mut a_p as *mut _ as *mut c_void,
                        &mut b_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_neg_mul_f32",
                            (grid_m, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                self.states[l].step_resident_device(
                    &scratch.d_w_decay,
                    &scratch.d_a,
                    &scratch.d_b_vec,
                    &scratch.d_v,
                    &scratch.d_k,
                    &scratch.d_r,
                    &mut scratch.d_attn_out,
                )?;

                // d_attn_out = d_attn_out * sigmoid(d_g) on GPU
                {
                    let mut ao_p = scratch.d_attn_out.as_dptr();
                    let mut g_p = scratch.d_g.as_dptr();
                    let mut out_p = scratch.d_attn_out.as_dptr();
                    let mut n_i = total_m as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut ao_p as *mut _ as *mut c_void,
                        &mut g_p as *mut _ as *mut c_void,
                        &mut out_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "sigmoid_gate_f32",
                            (grid_m, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                cublas.sgemm_row_major(
                    batch,
                    d_model,
                    d_model,
                    1.0,
                    &scratch.d_attn_out,
                    &layer.w_o,
                    0.0,
                    &mut scratch.d_proj_out,
                )?;

                // d_x += d_proj_out on GPU
                {
                    let mut y_p = scratch.d_x.as_dptr();
                    let mut x_p = scratch.d_proj_out.as_dptr();
                    let mut n_i = total_m as i32;
                    let mut args: [*mut c_void; 3] = [
                        &mut y_p as *mut _ as *mut c_void,
                        &mut x_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "vector_add_f32",
                            (grid_m, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                cublas.sgemm_row_major(
                    batch,
                    d_ffn,
                    d_model,
                    1.0,
                    &scratch.d_x,
                    &layer.ffn_key,
                    0.0,
                    &mut scratch.d_ffn_k,
                )?;

                // d_ffn_act = max(0, d_ffn_k)^2 on GPU
                {
                    let mut fk_p = scratch.d_ffn_k.as_dptr();
                    let mut fa_p = scratch.d_ffn_act.as_dptr();
                    let mut n_i = total_ffn as i32;
                    let mut args: [*mut c_void; 3] = [
                        &mut fk_p as *mut _ as *mut c_void,
                        &mut fa_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "squared_relu_f32",
                            (grid_ffn, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                cublas.sgemm_row_major(
                    batch,
                    d_model,
                    d_ffn,
                    1.0,
                    &scratch.d_ffn_act,
                    &layer.ffn_val,
                    0.0,
                    &mut scratch.d_ffn_out,
                )?;

                // d_x += d_ffn_out on GPU
                {
                    let mut y_p = scratch.d_x.as_dptr();
                    let mut x_p = scratch.d_ffn_out.as_dptr();
                    let mut n_i = total_m as i32;
                    let mut args: [*mut c_void; 3] = [
                        &mut y_p as *mut _ as *mut c_void,
                        &mut x_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "vector_add_f32",
                            (grid_m, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
            }

            scratch.d_x.copy_to_host(out)?;
            Ok(())
        } else {
            let mut cpu_states = Vec::with_capacity(self.model.num_layers);
            for s in &self.states {
                cpu_states.push(s.download_state_vec()?);
            }

            self.model
                .forward_cpu(&mut cpu_states, x, out, self.batch)?;

            for (l, s) in self.states.iter_mut().enumerate() {
                s.upload_state(&cpu_states[l])?;
            }

            Ok(())
        }
    }

    /// Downloads the state of a given layer to host memory.
    pub fn download_state(&self, layer: usize, dest: &mut [f32]) -> Result<(), CudaError> {
        self.states[layer].download_state(dest)
    }

    /// Resets all layer states to zero.
    pub fn reset_state(&mut self) -> Result<(), CudaError> {
        let zero = vec![0.0f32; self.states[0].state_len()];
        for s in &mut self.states {
            s.upload_state(&zero)?;
        }
        Ok(())
    }
}

// ============================================================================
// 4. Multi-Layer Qwen3-8B Model & CLM-v0.1-8B Encoder
// ============================================================================

/// Pooling method applied to final hidden states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolingMode {
    /// Selects the final token's hidden state for each sequence.
    LastToken,
    /// Averages across all sequence tokens for each sequence.
    Mean,
}

/// Weights for a single Qwen3-8B transformer layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3LayerWeights {
    pub input_layernorm: Vec<f32>,          // [d_model]
    pub q_proj: Vec<f32>,                   // [d_model, num_heads * head_dim]
    pub k_proj: Vec<f32>,                   // [d_model, num_kv_heads * head_dim]
    pub v_proj: Vec<f32>,                   // [d_model, num_kv_heads * head_dim]
    pub o_proj: Vec<f32>,                   // [num_heads * head_dim, d_model]
    pub post_attention_layernorm: Vec<f32>, // [d_model]
    pub gate_proj: Vec<f32>,                // [d_model, intermediate_dim]
    pub up_proj: Vec<f32>,                  // [d_model, intermediate_dim]
    pub down_proj: Vec<f32>,                // [intermediate_dim, d_model]
}

/// Multi-layer Qwen3-8B model architecture and parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3Model {
    pub num_layers: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub layers: Vec<Qwen3LayerWeights>,
    pub final_norm: Vec<f32>,
}

impl Qwen3Model {
    /// Loads real HuggingFace Qwen3 safetensors weights (`config.json` + single `model.safetensors`
    /// or sharded `model.safetensors.index.json`) via seek-based streaming.
    ///
    /// Pass `max_layers: Some(k)` to load the first `k` layers within tight RAM budgets or `None`
    /// for all layers.
    pub fn load_safetensors_dir<P: AsRef<Path>>(
        dir: P,
        max_layers: Option<usize>,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg_path = dir.join("config.json");
        let cfg_str = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_str)
            .map_err(|e| format!("failed to parse {}: {e}", cfg_path.display()))?;

        let total_layers = cfg["num_hidden_layers"]
            .as_u64()
            .ok_or_else(|| "Qwen3 config.json missing num_hidden_layers".to_string())?
            as usize;
        let d_model = cfg["hidden_size"]
            .as_u64()
            .ok_or_else(|| "Qwen3 config.json missing hidden_size".to_string())?
            as usize;
        let num_heads = cfg["num_attention_heads"]
            .as_u64()
            .ok_or_else(|| "Qwen3 config.json missing num_attention_heads".to_string())?
            as usize;
        let num_kv_heads = cfg["num_key_value_heads"]
            .as_u64()
            .ok_or_else(|| "Qwen3 config.json missing num_key_value_heads".to_string())?
            as usize;
        let head_dim = cfg["head_dim"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or(d_model / num_heads);
        let intermediate_dim = cfg["intermediate_size"]
            .as_u64()
            .ok_or_else(|| "Qwen3 config.json missing intermediate_size".to_string())?
            as usize;
        let eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let rope_theta = cfg["rope_theta"].as_f64().unwrap_or(1_000_000.0) as f32;

        if num_heads * head_dim != d_model {
            return Err(format!(
                "Qwen3 num_heads ({num_heads}) * head_dim ({head_dim}) != d_model ({d_model})"
            ));
        }

        let index_path = dir.join("model.safetensors.index.json");
        let weight_map: HashMap<String, String> = if index_path.is_file() {
            let idx_str = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
            let idx_val: serde_json::Value = serde_json::from_str(&idx_str)
                .map_err(|e| format!("failed to parse {}: {e}", index_path.display()))?;
            let obj = idx_val["weight_map"]
                .as_object()
                .ok_or_else(|| "model.safetensors.index.json missing weight_map".to_string())?;
            obj.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect()
        } else {
            HashMap::new()
        };

        let mut open_shards: HashMap<String, StreamingSafeTensors> = HashMap::new();
        let mut read_tensor = |name: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
            let shard_name = weight_map
                .get(name)
                .cloned()
                .unwrap_or_else(|| "model.safetensors".to_string());
            if !open_shards.contains_key(&shard_name) {
                let reader = StreamingSafeTensors::open(dir.join(&shard_name))?;
                open_shards.insert(shard_name.clone(), reader);
            }
            open_shards
                .get_mut(&shard_name)
                .expect("shard inserted")
                .read_tensor_f32(name)
        };

        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let num_layers = max_layers.unwrap_or(total_layers).min(total_layers).max(1);
        let mut layers = Vec::with_capacity(num_layers);

        for l in 0..num_layers {
            let p = format!("model.layers.{l}");
            let (_, input_layernorm) = read_tensor(&format!("{p}.input_layernorm.weight"))?;
            let (_, q_raw) = read_tensor(&format!("{p}.self_attn.q_proj.weight"))?;
            let (_, k_raw) = read_tensor(&format!("{p}.self_attn.k_proj.weight"))?;
            let (_, v_raw) = read_tensor(&format!("{p}.self_attn.v_proj.weight"))?;
            let (_, o_raw) = read_tensor(&format!("{p}.self_attn.o_proj.weight"))?;
            let (_, post_attention_layernorm) =
                read_tensor(&format!("{p}.post_attention_layernorm.weight"))?;
            let (_, gate_raw) = read_tensor(&format!("{p}.mlp.gate_proj.weight"))?;
            let (_, up_raw) = read_tensor(&format!("{p}.mlp.up_proj.weight"))?;
            let (_, down_raw) = read_tensor(&format!("{p}.mlp.down_proj.weight"))?;

            layers.push(Qwen3LayerWeights {
                input_layernorm,
                q_proj: transpose_2d(&q_raw, q_dim, d_model),
                k_proj: transpose_2d(&k_raw, kv_dim, d_model),
                v_proj: transpose_2d(&v_raw, kv_dim, d_model),
                o_proj: transpose_2d(&o_raw, d_model, q_dim),
                post_attention_layernorm,
                gate_proj: transpose_2d(&gate_raw, intermediate_dim, d_model),
                up_proj: transpose_2d(&up_raw, intermediate_dim, d_model),
                down_proj: transpose_2d(&down_raw, d_model, intermediate_dim),
            });
        }

        let (_, final_norm) = read_tensor("model.norm.weight")?;

        Ok(Self {
            num_layers,
            d_model,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
            eps,
            rope_theta,
            layers,
            final_norm,
        })
    }

    /// Constructs a deterministic synthetic Qwen3-8B model with normalized weights.
    pub fn synthetic(
        num_layers: usize,
        d_model: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate_dim: usize,
    ) -> Self {
        assert_eq!(
            num_heads * head_dim,
            d_model,
            "num_heads * head_dim must equal d_model"
        );
        assert!(
            num_heads.is_multiple_of(num_kv_heads),
            "num_heads must be divisible by num_kv_heads for GQA"
        );

        let mut prng = DeterministicPrng::new(0xFEED_FACE_CAFE_BABE);
        let scale = 0.02f32 / (d_model as f32).sqrt();

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(Qwen3LayerWeights {
                input_layernorm: vec![1.0f32; d_model],
                q_proj: prng.gen_vec(d_model * (num_heads * head_dim), scale),
                k_proj: prng.gen_vec(d_model * (num_kv_heads * head_dim), scale),
                v_proj: prng.gen_vec(d_model * (num_kv_heads * head_dim), scale),
                o_proj: prng.gen_vec((num_heads * head_dim) * d_model, scale),
                post_attention_layernorm: vec![1.0f32; d_model],
                gate_proj: prng.gen_vec(d_model * intermediate_dim, scale),
                up_proj: prng.gen_vec(d_model * intermediate_dim, scale),
                down_proj: prng.gen_vec(intermediate_dim * d_model, scale),
            });
        }

        Self {
            num_layers,
            d_model,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
            eps: 1e-6,
            rope_theta: 10000.0,
            layers,
            final_norm: vec![1.0f32; d_model],
        }
    }

    /// Pure-Rust exact CPU reference multi-layer forward pass for `batch` sequences of `seq_len` tokens.
    pub fn forward_cpu(
        &self,
        x: &[f32],
        batch: usize,
        seq_len: usize,
        pooling: PoolingMode,
        out: &mut [f32],
    ) -> Result<(), CudaError> {
        let total_tokens = batch * seq_len;
        let expected_x = total_tokens * self.d_model;
        let expected_out = batch * self.d_model;

        if x.len() != expected_x {
            return Err(CudaError::BufferMismatch {
                expected: expected_x,
                actual: x.len(),
            });
        }
        if out.len() != expected_out {
            return Err(CudaError::BufferMismatch {
                expected: expected_out,
                actual: out.len(),
            });
        }

        let d_model = self.d_model;
        let num_heads = self.num_heads;
        let num_kv_heads = self.num_kv_heads;
        let head_dim = self.head_dim;
        let intermediate_dim = self.intermediate_dim;
        let group_size = num_heads / num_kv_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut curr_h = x.to_vec();

        let positions: Vec<i32> = (0..total_tokens).map(|t| (t % seq_len) as i32).collect();

        for layer in &self.layers {
            let mut norm_x = vec![0.0f32; total_tokens * d_model];
            qwen3_rmsnorm_cpu(
                &curr_h,
                &layer.input_layernorm,
                &mut norm_x,
                total_tokens,
                d_model,
                self.eps,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string()))?;

            let mut q = vec![0.0f32; total_tokens * (num_heads * head_dim)];
            let mut k = vec![0.0f32; total_tokens * (num_kv_heads * head_dim)];
            let mut v = vec![0.0f32; total_tokens * (num_kv_heads * head_dim)];

            sgemm_row_major_cpu(
                total_tokens,
                num_heads * head_dim,
                d_model,
                1.0,
                &norm_x,
                &layer.q_proj,
                0.0,
                &mut q,
            );
            sgemm_row_major_cpu(
                total_tokens,
                num_kv_heads * head_dim,
                d_model,
                1.0,
                &norm_x,
                &layer.k_proj,
                0.0,
                &mut k,
            );
            sgemm_row_major_cpu(
                total_tokens,
                num_kv_heads * head_dim,
                d_model,
                1.0,
                &norm_x,
                &layer.v_proj,
                0.0,
                &mut v,
            );

            let mut q_rot = vec![0.0f32; q.len()];
            let mut k_rot = vec![0.0f32; k.len()];

            qwen3_rope_cpu(
                &q,
                &mut q_rot,
                Some(&positions),
                0,
                total_tokens,
                num_heads,
                head_dim,
                self.rope_theta,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string()))?;

            qwen3_rope_cpu(
                &k,
                &mut k_rot,
                Some(&positions),
                0,
                total_tokens,
                num_kv_heads,
                head_dim,
                self.rope_theta,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string()))?;

            let mut attn_out = vec![0.0f32; total_tokens * (num_heads * head_dim)];

            for b in 0..batch {
                for h in 0..num_heads {
                    let kv_h = h / group_size;

                    for i in 0..seq_len {
                        let t_i = b * seq_len + i;
                        let q_offset = t_i * (num_heads * head_dim) + h * head_dim;

                        let mut scores = Vec::with_capacity(i + 1);
                        let mut max_score = f32::NEG_INFINITY;

                        for j in 0..=i {
                            let t_j = b * seq_len + j;
                            let k_offset = t_j * (num_kv_heads * head_dim) + kv_h * head_dim;

                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += q_rot[q_offset + d] * k_rot[k_offset + d];
                            }
                            let s = dot * scale;
                            if s > max_score {
                                max_score = s;
                            }
                            scores.push(s);
                        }

                        let mut sum_exp = 0.0f32;
                        let mut weights = Vec::with_capacity(i + 1);
                        for s in &scores {
                            let exp = (*s - max_score).exp();
                            sum_exp += exp;
                            weights.push(exp);
                        }
                        let inv_sum = 1.0f32 / sum_exp.max(1e-12);

                        let out_offset = t_i * (num_heads * head_dim) + h * head_dim;
                        for (j, &w) in weights.iter().enumerate() {
                            let norm_w = w * inv_sum;
                            let t_j = b * seq_len + j;
                            let v_offset = t_j * (num_kv_heads * head_dim) + kv_h * head_dim;

                            for d in 0..head_dim {
                                attn_out[out_offset + d] += norm_w * v[v_offset + d];
                            }
                        }
                    }
                }
            }

            let mut proj_out = vec![0.0f32; total_tokens * d_model];
            sgemm_row_major_cpu(
                total_tokens,
                d_model,
                num_heads * head_dim,
                1.0,
                &attn_out,
                &layer.o_proj,
                0.0,
                &mut proj_out,
            );

            for i in 0..total_tokens * d_model {
                curr_h[i] += proj_out[i];
            }

            let mut norm_h = vec![0.0f32; total_tokens * d_model];
            qwen3_rmsnorm_cpu(
                &curr_h,
                &layer.post_attention_layernorm,
                &mut norm_h,
                total_tokens,
                d_model,
                self.eps,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string()))?;

            let mut gate = vec![0.0f32; total_tokens * intermediate_dim];
            let mut up = vec![0.0f32; total_tokens * intermediate_dim];

            sgemm_row_major_cpu(
                total_tokens,
                intermediate_dim,
                d_model,
                1.0,
                &norm_h,
                &layer.gate_proj,
                0.0,
                &mut gate,
            );
            sgemm_row_major_cpu(
                total_tokens,
                intermediate_dim,
                d_model,
                1.0,
                &norm_h,
                &layer.up_proj,
                0.0,
                &mut up,
            );

            let mut swiglu_out = vec![0.0f32; total_tokens * intermediate_dim];
            qwen3_swiglu_cpu(&gate, &up, &mut swiglu_out)
                .map_err(|e| CudaError::Unavailable(e.to_string()))?;

            let mut mlp_out = vec![0.0f32; total_tokens * d_model];
            sgemm_row_major_cpu(
                total_tokens,
                d_model,
                intermediate_dim,
                1.0,
                &swiglu_out,
                &layer.down_proj,
                0.0,
                &mut mlp_out,
            );

            for i in 0..total_tokens * d_model {
                curr_h[i] += mlp_out[i];
            }
        }

        let mut final_norm = vec![0.0f32; total_tokens * d_model];
        qwen3_rmsnorm_cpu(
            &curr_h,
            &self.final_norm,
            &mut final_norm,
            total_tokens,
            d_model,
            self.eps,
        )
        .map_err(|e| CudaError::Unavailable(e.to_string()))?;

        match pooling {
            PoolingMode::LastToken => {
                for b in 0..batch {
                    let last_idx = b * seq_len + (seq_len - 1);
                    let src = &final_norm[last_idx * d_model..(last_idx + 1) * d_model];
                    let dst = &mut out[b * d_model..(b + 1) * d_model];
                    dst.copy_from_slice(src);
                }
            }
            PoolingMode::Mean => {
                let inv_len = 1.0f32 / (seq_len as f32);
                for b in 0..batch {
                    let dst = &mut out[b * d_model..(b + 1) * d_model];
                    dst.fill(0.0f32);
                    for i in 0..seq_len {
                        let tok_idx = b * seq_len + i;
                        let src = &final_norm[tok_idx * d_model..(tok_idx + 1) * d_model];
                        for d in 0..d_model {
                            dst[d] += src[d] * inv_len;
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

/// GPU-resident weights for a single Qwen3-8B layer.
struct GpuQwen3LayerWeights {
    input_layernorm: CudaBuf<f32>,
    q_proj: CudaBuf<f32>,
    k_proj: CudaBuf<f32>,
    v_proj: CudaBuf<f32>,
    o_proj: CudaBuf<f32>,
    post_attention_layernorm: CudaBuf<f32>,
    gate_proj: CudaBuf<f32>,
    up_proj: CudaBuf<f32>,
    down_proj: CudaBuf<f32>,
}

/// Preallocated device scratch buffers for Qwen3-8B multi-layer execution.
struct GpuQwen3Scratch {
    d_curr_h: CudaBuf<f32>,
    d_norm_x: CudaBuf<f32>,
    d_q: CudaBuf<f32>,
    d_k: CudaBuf<f32>,
    d_v: CudaBuf<f32>,
    d_q_rot: CudaBuf<f32>,
    d_k_rot: CudaBuf<f32>,
    d_attn_out: CudaBuf<f32>,
    d_proj_out: CudaBuf<f32>,
    d_gate: CudaBuf<f32>,
    d_up: CudaBuf<f32>,
    d_swiglu: CudaBuf<f32>,
    d_mlp_out: CudaBuf<f32>,
    d_final_norm: CudaBuf<f32>,
    d_positions: CudaBuf<i32>,
    d_final_norm_weight: CudaBuf<f32>,
}

/// GPU-resident multi-layer Qwen3-8B inference engine.
pub struct ResidentQwen3Model {
    model: Qwen3Model,
    engine: SwarmGpuEngine,
    batch: usize,
    seq_len: usize,
    gpu_layers: Option<Vec<GpuQwen3LayerWeights>>,
    scratch: Option<GpuQwen3Scratch>,
}

impl ResidentQwen3Model {
    /// Creates a GPU-resident (or CPU fallback) multi-layer Qwen3-8B model.
    pub fn new(
        engine: &SwarmGpuEngine,
        model: &Qwen3Model,
        batch: usize,
        seq_len: usize,
    ) -> Result<Self, CudaError> {
        let (gpu_layers, scratch) =
            if let (Some(ctx), Some(_)) = (engine.cuda_context(), engine.cublas()) {
                let mut g_layers = Vec::with_capacity(model.num_layers);
                for layer in &model.layers {
                    g_layers.push(GpuQwen3LayerWeights {
                        input_layernorm: CudaBuf::from_slice(ctx, &layer.input_layernorm)?,
                        q_proj: CudaBuf::from_slice(ctx, &layer.q_proj)?,
                        k_proj: CudaBuf::from_slice(ctx, &layer.k_proj)?,
                        v_proj: CudaBuf::from_slice(ctx, &layer.v_proj)?,
                        o_proj: CudaBuf::from_slice(ctx, &layer.o_proj)?,
                        post_attention_layernorm: CudaBuf::from_slice(
                            ctx,
                            &layer.post_attention_layernorm,
                        )?,
                        gate_proj: CudaBuf::from_slice(ctx, &layer.gate_proj)?,
                        up_proj: CudaBuf::from_slice(ctx, &layer.up_proj)?,
                        down_proj: CudaBuf::from_slice(ctx, &layer.down_proj)?,
                    });
                }

                let total_tokens = batch * seq_len;
                let d_model = model.d_model;
                let q_dim = model.num_heads * model.head_dim;
                let kv_dim = model.num_kv_heads * model.head_dim;
                let intermediate_dim = model.intermediate_dim;

                let positions: Vec<i32> = (0..total_tokens).map(|t| (t % seq_len) as i32).collect();

                let scratch = GpuQwen3Scratch {
                    d_curr_h: CudaBuf::alloc(ctx, total_tokens * d_model)?,
                    d_norm_x: CudaBuf::alloc(ctx, total_tokens * d_model)?,
                    d_q: CudaBuf::alloc(ctx, total_tokens * q_dim)?,
                    d_k: CudaBuf::alloc(ctx, total_tokens * kv_dim)?,
                    d_v: CudaBuf::alloc(ctx, total_tokens * kv_dim)?,
                    d_q_rot: CudaBuf::alloc(ctx, total_tokens * q_dim)?,
                    d_k_rot: CudaBuf::alloc(ctx, total_tokens * kv_dim)?,
                    d_attn_out: CudaBuf::alloc(ctx, total_tokens * q_dim)?,
                    d_proj_out: CudaBuf::alloc(ctx, total_tokens * d_model)?,
                    d_gate: CudaBuf::alloc(ctx, total_tokens * intermediate_dim)?,
                    d_up: CudaBuf::alloc(ctx, total_tokens * intermediate_dim)?,
                    d_swiglu: CudaBuf::alloc(ctx, total_tokens * intermediate_dim)?,
                    d_mlp_out: CudaBuf::alloc(ctx, total_tokens * d_model)?,
                    d_final_norm: CudaBuf::alloc(ctx, total_tokens * d_model)?,
                    d_positions: CudaBuf::from_slice_i32(ctx, &positions)?,
                    d_final_norm_weight: CudaBuf::from_slice(ctx, &model.final_norm)?,
                };

                (Some(g_layers), Some(scratch))
            } else {
                (None, None)
            };

        Ok(Self {
            model: model.clone(),
            engine: engine.clone(),
            batch,
            seq_len,
            gpu_layers,
            scratch,
        })
    }

    /// Executes the multi-layer Qwen3-8B forward pass with the specified pooling mode.
    #[allow(clippy::needless_range_loop)]
    pub fn forward(
        &mut self,
        x: &[f32],
        pooling: PoolingMode,
        out: &mut [f32],
    ) -> Result<(), CudaError> {
        let total_tokens = self.batch * self.seq_len;
        let expected_x = total_tokens * self.model.d_model;
        let expected_out = self.batch * self.model.d_model;

        if x.len() != expected_x || out.len() != expected_out {
            return Err(CudaError::BufferMismatch {
                expected: expected_x,
                actual: x.len(),
            });
        }

        if let (Some(gpu_layers), Some(scratch), Some(cublas), Some(ctx)) = (
            &self.gpu_layers,
            &mut self.scratch,
            self.engine.cublas().cloned(),
            self.engine.cuda_context(),
        ) {
            scratch.d_curr_h.copy_from_host(x)?;

            let batch = self.batch;
            let seq_len = self.seq_len;
            let d_model = self.model.d_model;
            let num_heads = self.model.num_heads;
            let num_kv_heads = self.model.num_kv_heads;
            let head_dim = self.model.head_dim;
            let intermediate_dim = self.model.intermediate_dim;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let block_size = 256u32;
            let grid_rmsnorm = (total_tokens as u32).max(1);
            let grid_resid = ((total_tokens * d_model) as u32)
                .div_ceil(block_size)
                .max(1);

            for layer in gpu_layers {
                // 1. RMSNorm (1 block per row)
                let mut x_ptr = scratch.d_curr_h.as_dptr();
                let mut w_ptr = layer.input_layernorm.as_dptr();
                let mut out_ptr = scratch.d_norm_x.as_dptr();
                let mut b_val = total_tokens as i32;
                let mut h_val = d_model as i32;
                let mut eps_val = self.model.eps;

                let mut norm_args: [*mut c_void; 6] = [
                    &mut x_ptr as *mut _ as *mut c_void,
                    &mut w_ptr as *mut _ as *mut c_void,
                    &mut out_ptr as *mut _ as *mut c_void,
                    &mut b_val as *mut _ as *mut c_void,
                    &mut h_val as *mut _ as *mut c_void,
                    &mut eps_val as *mut _ as *mut c_void,
                ];

                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_rmsnorm_f32",
                        (grid_rmsnorm, 1, 1),
                        (block_size, 1, 1),
                        0,
                        &mut norm_args,
                    )?;
                }

                // 2. Q, K, V projections via cuBLAS
                cublas.sgemm_row_major(
                    total_tokens,
                    num_heads * head_dim,
                    d_model,
                    1.0,
                    &scratch.d_norm_x,
                    &layer.q_proj,
                    0.0,
                    &mut scratch.d_q,
                )?;
                cublas.sgemm_row_major(
                    total_tokens,
                    num_kv_heads * head_dim,
                    d_model,
                    1.0,
                    &scratch.d_norm_x,
                    &layer.k_proj,
                    0.0,
                    &mut scratch.d_k,
                )?;
                cublas.sgemm_row_major(
                    total_tokens,
                    num_kv_heads * head_dim,
                    d_model,
                    1.0,
                    &scratch.d_norm_x,
                    &layer.v_proj,
                    0.0,
                    &mut scratch.d_v,
                )?;

                // 3. RoPE on Q and K
                let total_q_pairs = (total_tokens * num_heads * (head_dim / 2)) as u32;
                let grid_q = total_q_pairs.div_ceil(block_size);
                let mut q_in_ptr = scratch.d_q.as_dptr();
                let mut q_out_ptr = scratch.d_q_rot.as_dptr();
                let mut pos_ptr = scratch.d_positions.as_dptr();
                let mut def_pos = 0i32;
                let mut nh_q = num_heads as i32;
                let mut hd_val = head_dim as i32;
                let mut theta_val = self.model.rope_theta;

                let mut q_rope_args: [*mut c_void; 8] = [
                    &mut q_in_ptr as *mut _ as *mut c_void,
                    &mut q_out_ptr as *mut _ as *mut c_void,
                    &mut pos_ptr as *mut _ as *mut c_void,
                    &mut def_pos as *mut _ as *mut c_void,
                    &mut b_val as *mut _ as *mut c_void,
                    &mut nh_q as *mut _ as *mut c_void,
                    &mut hd_val as *mut _ as *mut c_void,
                    &mut theta_val as *mut _ as *mut c_void,
                ];

                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_rope_f32",
                        (grid_q, 1, 1),
                        (block_size, 1, 1),
                        0,
                        &mut q_rope_args,
                    )?;
                }

                let total_k_pairs = (total_tokens * num_kv_heads * (head_dim / 2)) as u32;
                let grid_k = total_k_pairs.div_ceil(block_size);
                let mut k_in_ptr = scratch.d_k.as_dptr();
                let mut k_out_ptr = scratch.d_k_rot.as_dptr();
                let mut nh_k = num_kv_heads as i32;

                let mut k_rope_args: [*mut c_void; 8] = [
                    &mut k_in_ptr as *mut _ as *mut c_void,
                    &mut k_out_ptr as *mut _ as *mut c_void,
                    &mut pos_ptr as *mut _ as *mut c_void,
                    &mut def_pos as *mut _ as *mut c_void,
                    &mut b_val as *mut _ as *mut c_void,
                    &mut nh_k as *mut _ as *mut c_void,
                    &mut hd_val as *mut _ as *mut c_void,
                    &mut theta_val as *mut _ as *mut c_void,
                ];

                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_rope_f32",
                        (grid_k, 1, 1),
                        (block_size, 1, 1),
                        0,
                        &mut k_rope_args,
                    )?;
                }

                // 4. GQA Causal Attention on GPU (Flash-style tiled online softmax)
                {
                    let mut q_p = scratch.d_q_rot.as_dptr();
                    let mut k_p = scratch.d_k_rot.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut o_p = scratch.d_attn_out.as_dptr();
                    let mut b_i = batch as i32;
                    let mut t_i = seq_len as i32;
                    let mut nh_i = num_heads as i32;
                    let mut nkv_i = num_kv_heads as i32;
                    let mut hd_i = head_dim as i32;
                    let mut sc_f = scale;
                    let mut attn_args: [*mut c_void; 10] = [
                        &mut q_p as *mut _ as *mut c_void,
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut nkv_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut sc_f as *mut _ as *mut c_void,
                    ];
                    let smem_bytes = (2 * 16 * (head_dim + 1) * std::mem::size_of::<f32>()) as u32;
                    let grid_x = (seq_len as u32).div_ceil(4).max(1);
                    let grid_y = (batch * num_heads) as u32;
                    unsafe {
                        ctx.launch_kernel_async(
                            "qwen3_gqa_attn_f32",
                            (grid_x, grid_y, 1),
                            (128, 1, 1),
                            smem_bytes,
                            &mut attn_args,
                        )?;
                    }
                }

                // 5. Output projection O via cuBLAS + GPU residual add
                cublas.sgemm_row_major(
                    total_tokens,
                    d_model,
                    num_heads * head_dim,
                    1.0,
                    &scratch.d_attn_out,
                    &layer.o_proj,
                    0.0,
                    &mut scratch.d_proj_out,
                )?;

                {
                    let mut y_p = scratch.d_curr_h.as_dptr();
                    let mut x_p = scratch.d_proj_out.as_dptr();
                    let mut n_i = (total_tokens * d_model) as i32;
                    let mut add_args: [*mut c_void; 3] = [
                        &mut y_p as *mut _ as *mut c_void,
                        &mut x_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "vector_add_f32",
                            (grid_resid, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut add_args,
                        )?;
                    }
                }

                // 6. Post-attention RMSNorm
                let mut x_post_ptr = scratch.d_curr_h.as_dptr();
                let mut w_post_ptr = layer.post_attention_layernorm.as_dptr();
                let mut out_post_ptr = scratch.d_norm_x.as_dptr();

                let mut post_norm_args: [*mut c_void; 6] = [
                    &mut x_post_ptr as *mut _ as *mut c_void,
                    &mut w_post_ptr as *mut _ as *mut c_void,
                    &mut out_post_ptr as *mut _ as *mut c_void,
                    &mut b_val as *mut _ as *mut c_void,
                    &mut h_val as *mut _ as *mut c_void,
                    &mut eps_val as *mut _ as *mut c_void,
                ];

                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_rmsnorm_f32",
                        (grid_rmsnorm, 1, 1),
                        (block_size, 1, 1),
                        0,
                        &mut post_norm_args,
                    )?;
                }

                // 7. SwiGLU MLP: gate_proj and up_proj via cuBLAS
                cublas.sgemm_row_major(
                    total_tokens,
                    intermediate_dim,
                    d_model,
                    1.0,
                    &scratch.d_norm_x,
                    &layer.gate_proj,
                    0.0,
                    &mut scratch.d_gate,
                )?;
                cublas.sgemm_row_major(
                    total_tokens,
                    intermediate_dim,
                    d_model,
                    1.0,
                    &scratch.d_norm_x,
                    &layer.up_proj,
                    0.0,
                    &mut scratch.d_up,
                )?;

                // 8. SwiGLU activation kernel
                let total_swiglu = (total_tokens * intermediate_dim) as u32;
                let grid_swiglu = total_swiglu.div_ceil(block_size);
                let mut gate_ptr = scratch.d_gate.as_dptr();
                let mut up_ptr = scratch.d_up.as_dptr();
                let mut swiglu_out_ptr = scratch.d_swiglu.as_dptr();
                let mut total_swiglu_val = total_swiglu as i32;

                let mut swiglu_args: [*mut c_void; 4] = [
                    &mut gate_ptr as *mut _ as *mut c_void,
                    &mut up_ptr as *mut _ as *mut c_void,
                    &mut swiglu_out_ptr as *mut _ as *mut c_void,
                    &mut total_swiglu_val as *mut _ as *mut c_void,
                ];

                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_swiglu_f32",
                        (grid_swiglu, 1, 1),
                        (block_size, 1, 1),
                        0,
                        &mut swiglu_args,
                    )?;
                }

                // 9. Down projection via cuBLAS + GPU residual add
                cublas.sgemm_row_major(
                    total_tokens,
                    d_model,
                    intermediate_dim,
                    1.0,
                    &scratch.d_swiglu,
                    &layer.down_proj,
                    0.0,
                    &mut scratch.d_mlp_out,
                )?;

                {
                    let mut y_p = scratch.d_curr_h.as_dptr();
                    let mut x_p = scratch.d_mlp_out.as_dptr();
                    let mut n_i = (total_tokens * d_model) as i32;
                    let mut add_args: [*mut c_void; 3] = [
                        &mut y_p as *mut _ as *mut c_void,
                        &mut x_p as *mut _ as *mut c_void,
                        &mut n_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "vector_add_f32",
                            (grid_resid, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut add_args,
                        )?;
                    }
                }
            }

            // 10. Final RMSNorm
            let mut x_fin_ptr = scratch.d_curr_h.as_dptr();
            let mut w_fin_ptr = scratch.d_final_norm_weight.as_dptr();
            let mut out_fin_ptr = scratch.d_final_norm.as_dptr();
            let mut b_val = total_tokens as i32;
            let mut h_val = d_model as i32;
            let mut eps_val = self.model.eps;

            let mut final_norm_args: [*mut c_void; 6] = [
                &mut x_fin_ptr as *mut _ as *mut c_void,
                &mut w_fin_ptr as *mut _ as *mut c_void,
                &mut out_fin_ptr as *mut _ as *mut c_void,
                &mut b_val as *mut _ as *mut c_void,
                &mut h_val as *mut _ as *mut c_void,
                &mut eps_val as *mut _ as *mut c_void,
            ];

            unsafe {
                ctx.launch_kernel_async(
                    "qwen3_rmsnorm_f32",
                    (grid_rmsnorm, 1, 1),
                    (block_size, 1, 1),
                    0,
                    &mut final_norm_args,
                )?;
            }

            let mut final_host = vec![0.0f32; total_tokens * d_model];
            scratch.d_final_norm.copy_to_host(&mut final_host)?;

            // 11. Pooling
            match pooling {
                PoolingMode::LastToken => {
                    for b in 0..batch {
                        let last_idx = b * seq_len + (seq_len - 1);
                        let src = &final_host[last_idx * d_model..(last_idx + 1) * d_model];
                        let dst = &mut out[b * d_model..(b + 1) * d_model];
                        dst.copy_from_slice(src);
                    }
                }
                PoolingMode::Mean => {
                    let inv_len = 1.0f32 / (seq_len as f32);
                    for b in 0..batch {
                        let dst = &mut out[b * d_model..(b + 1) * d_model];
                        dst.fill(0.0f32);
                        for i in 0..seq_len {
                            let tok_idx = b * seq_len + i;
                            let src = &final_host[tok_idx * d_model..(tok_idx + 1) * d_model];
                            for d in 0..d_model {
                                dst[d] += src[d] * inv_len;
                            }
                        }
                    }
                }
            }

            Ok(())
        } else {
            self.model
                .forward_cpu(x, self.batch, self.seq_len, pooling, out)
        }
    }
}

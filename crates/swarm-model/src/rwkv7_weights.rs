//! Read-only structural admission of FLA RWKV-7 safetensors. No model is
//! instantiated by this module: it checks the actual G1j architecture and
//! tensor types before a native executor may map any weight bytes.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

use memmap2::Mmap;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub a_low_rank_dim: usize,
    pub decay_low_rank_dim: usize,
    pub v_low_rank_dim: usize,
    pub gate_low_rank_dim: usize,
    pub norm_bias: bool,
    pub norm_first: bool,
    pub fuse_norm: bool,
    pub torch_dtype: String,
    pub norm_eps: f32,
}

#[derive(Debug, Error)]
pub enum WeightError {
    #[error("weight I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid safetensors header: {0}")]
    Header(String),
    #[error("unsupported RWKV-7 configuration: {0}")]
    Config(String),
    #[error("G1j model/config does not match the pinned manifest")]
    Manifest,
    #[error("tensor {name}: expected BF16 {expected:?}, got {actual:?}")]
    Tensor {
        name: String,
        expected: Vec<usize>,
        actual: Option<Vec<usize>>,
    },
}

/// Validated zero-copy BF16 weights. The file must remain immutable while
/// mapped; source-bound artifacts should be supplied from an immutable store.
/// No converted tensor copy is allocated; the required one-time full SHA-256
/// scan does page weight bytes through the OS cache.
pub struct WeightFile {
    mapped: Mmap,
    tensors: BTreeMap<String, Range<usize>>,
    config: Config,
}

/// Borrowing BF16 rows allows model execution without copying or converting
/// the 3 GB model at load time. Every callsite supplies the checked shape.
pub trait Bf16Weights: Send + Sync {
    fn tensor(&self, name: &str) -> Option<&[u8]>;
}

impl Bf16Weights for WeightFile {
    fn tensor(&self, name: &str) -> Option<&[u8]> {
        WeightFile::tensor(self, name)
    }
}

impl WeightFile {
    pub const G1J_MODEL_SHA256: &'static str =
        "40b0d5b8be0c3f84d69881d3ac1ae7f33efea779400bb0fc14f4ea8f1d91ab82";
    pub const G1J_CONFIG_SHA256: &'static str =
        "6a9e495faaf676da938fc8e5d19e211a2ae73b20446e12da67778153b627da1e";
    pub const G1J_MODEL_BYTES: usize = 3_054_894_936;

    /// Open the exact G1j artifact from `models/MANIFEST.tsv` and verify its
    /// full SHA-256 exactly once, before any BF16 slice can be borrowed.
    ///
    /// # Safety
    /// The caller must ensure `model_path` cannot be written, truncated or
    /// replaced in-place by *any* process for the entire lifetime of the
    /// returned mapping. A matching SHA at open time is not sufficient to
    /// guarantee Rust reference safety if other actors can modify the file.
    pub unsafe fn open_g1j(model_path: &Path, config_path: &Path) -> Result<Self, WeightError> {
        let config_bytes = std::fs::read(config_path)?;
        if format!("{:x}", Sha256::digest(&config_bytes)) != Self::G1J_CONFIG_SHA256 {
            return Err(WeightError::Manifest);
        }
        let config: Config = serde_json::from_slice(&config_bytes)
            .map_err(|e| WeightError::Config(e.to_string()))?;
        let file = File::open(model_path)?;
        if file.metadata()?.len() != Self::G1J_MODEL_BYTES as u64 {
            return Err(WeightError::Manifest);
        }
        // SAFETY: The caller must keep the source-bound model file immutable
        // throughout this mapping's lifetime. MAP_PRIVATE alone does not
        // make concurrent in-place file mutation safe for Rust references.
        let mapped = unsafe { Mmap::map(&file)? };
        if format!("{:x}", Sha256::digest(&mapped[..])) != Self::G1J_MODEL_SHA256 {
            return Err(WeightError::Manifest);
        }
        let length = u64::from_le_bytes(
            mapped[..8]
                .try_into()
                .map_err(|_| WeightError::Header("missing safetensors length".into()))?,
        );
        let offset = usize::try_from(length)
            .ok()
            .and_then(|n| 8usize.checked_add(n))
            .filter(|n| *n <= mapped.len())
            .ok_or_else(|| WeightError::Header("invalid safetensors length".into()))?;
        let tensors =
            inspect_header_index(&mapped[8..offset], (mapped.len() - offset) as u64, &config)?;
        let tensors = tensors
            .into_iter()
            .map(|(name, range)| (name, range.start + offset..range.end + offset))
            .collect();
        Ok(Self {
            mapped,
            tensors,
            config,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// BF16 bytes with the shape guaranteed by the pinned G1j config.
    /// A native projection kernel may borrow them without per-step copies.
    pub fn tensor(&self, name: &str) -> Option<&[u8]> {
        self.tensors
            .get(name)
            .map(|range| &self.mapped[range.clone()])
    }
}

/// Validate the actual FLA layer names and shapes, including the G1j low
/// ranks (96/96/64/256) and the distinct first-layer value path. Requires
/// no Python conversion and no model allocation. `reader` may be an SSH
/// stream with seek support; only the small header is read.
pub fn inspect<R: Read + Seek>(reader: &mut R, config: &Config) -> Result<(), WeightError> {
    let mut length = [0; 8];
    reader.read_exact(&mut length)?;
    let n = u64::from_le_bytes(length);
    if n == 0 || n > 2 * 1024 * 1024 {
        return Err(WeightError::Header("header length out of bounds".into()));
    }
    let mut header = vec![0; n as usize];
    reader.read_exact(&mut header)?;
    let payload_len = reader
        .seek(SeekFrom::End(0))?
        .checked_sub(8 + n)
        .ok_or_else(|| WeightError::Header("truncated tensor payload".into()))?;
    inspect_header(&header, payload_len, config)
}

/// Admission from an already extracted safetensors header and the original
/// payload length, allowing a tiny read-only transfer instead of a 3GB copy.
pub fn inspect_header(header: &[u8], payload_len: u64, config: &Config) -> Result<(), WeightError> {
    inspect_header_index(header, payload_len, config).map(|_| ())
}

fn inspect_header_index(
    header: &[u8],
    payload_len: u64,
    config: &Config,
) -> Result<BTreeMap<String, Range<usize>>, WeightError> {
    if config.hidden_size == 0
        || config.head_dim == 0
        || !config.hidden_size.is_multiple_of(config.head_dim)
        || config.num_hidden_layers == 0
        || config.torch_dtype != "bfloat16"
        || !config.norm_bias
        || !config.norm_first
        || !config.fuse_norm
        || !config.norm_eps.is_finite()
        || config.norm_eps <= 0.
    {
        return Err(WeightError::Config(
            "expected nonzero BF16 FLA RWKV-7 with biased/fused norms".into(),
        ));
    }
    if header.is_empty() || header.len() > 2 * 1024 * 1024 {
        return Err(WeightError::Header("header length out of bounds".into()));
    }
    let tensors: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(header).map_err(|e| WeightError::Header(e.to_string()))?;
    let expected = expected_shapes(config);
    let mut ranges = BTreeMap::new();
    for (name, shape) in &expected {
        let actual = tensors.get(name);
        let actual_shape = actual
            .and_then(|t| t.get("shape"))
            .and_then(|v| v.as_array());
        let offsets = actual
            .and_then(|t| t.get("data_offsets"))
            .and_then(|v| v.as_array());
        let valid = actual.and_then(|t| t.get("dtype")).and_then(|v| v.as_str()) == Some("BF16")
            && actual_shape.is_some_and(|dims| {
                dims.len() == shape.len()
                    && dims
                        .iter()
                        .zip(shape)
                        .all(|(a, b)| a.as_u64() == Some(*b as u64))
            })
            && offsets.is_some_and(|pair| {
                pair.len() == 2
                    && pair[0]
                        .as_u64()
                        .zip(pair[1].as_u64())
                        .is_some_and(|(start, end)| {
                            let bytes = shape
                                .iter()
                                .try_fold(2u64, |n, dim| n.checked_mul(*dim as u64));
                            start < end && end <= payload_len && end - start == bytes.unwrap_or(0)
                        })
            });
        if !valid {
            return Err(WeightError::Tensor {
                name: name.clone(),
                expected: shape.clone(),
                actual: actual_shape.map(|dims| {
                    dims.iter()
                        .filter_map(|dim| dim.as_u64().and_then(|dim| usize::try_from(dim).ok()))
                        .collect()
                }),
            });
        }
        let pair = offsets.expect("validated offsets");
        let start = usize::try_from(pair[0].as_u64().expect("validated offset"))
            .map_err(|_| WeightError::Header("offset exceeds address space".into()))?;
        let end = usize::try_from(pair[1].as_u64().expect("validated offset"))
            .map_err(|_| WeightError::Header("offset exceeds address space".into()))?;
        ranges.insert(name.clone(), start..end);
    }
    if tensors
        .keys()
        .any(|name| name != "__metadata__" && !expected.contains_key(name))
    {
        return Err(WeightError::Header("unrecognized tensor in model".into()));
    }
    let mut intervals: Vec<_> = ranges.values().collect();
    intervals.sort_unstable_by_key(|range| range.start);
    let mut end = 0;
    for range in intervals {
        if range.start != end {
            return Err(WeightError::Header(
                "tensor bytes overlap or leave a gap".into(),
            ));
        }
        end = range.end;
    }
    if end as u64 != payload_len {
        return Err(WeightError::Header("unaccounted tensor bytes".into()));
    }
    Ok(ranges)
}

fn expected_shapes(config: &Config) -> BTreeMap<String, Vec<usize>> {
    let mut expected = BTreeMap::new();
    let c = config.hidden_size;
    let h = config.hidden_size / config.head_dim;
    expected.insert(
        "model.embeddings.weight".to_string(),
        vec![config.vocab_size, c],
    );
    expected.insert("model.norm.weight".to_string(), vec![c]);
    expected.insert("model.norm.bias".to_string(), vec![c]);
    expected.insert("lm_head.weight".to_string(), vec![config.vocab_size, c]);
    for i in 0..config.num_hidden_layers {
        let p = format!("model.layers.{i}");
        for norm in ["attn_norm", "ffn_norm"] {
            expected.insert(format!("{p}.{norm}.weight"), vec![c]);
            expected.insert(format!("{p}.{norm}.bias"), vec![c]);
        }
        if i == 0 {
            expected.insert(format!("{p}.pre_norm.weight"), vec![c]);
            expected.insert(format!("{p}.pre_norm.bias"), vec![c]);
        }
        for name in ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"] {
            expected.insert(format!("{p}.attn.{name}"), vec![1, 1, c]);
        }
        for name in ["k_k", "k_a"] {
            expected.insert(format!("{p}.attn.{name}"), vec![c]);
        }
        expected.insert(format!("{p}.attn.r_k"), vec![h, config.head_dim]);
        for name in ["r_proj", "k_proj", "v_proj", "o_proj"] {
            expected.insert(format!("{p}.attn.{name}.weight"), vec![c, c]);
        }
        for (name, rank, bias) in [
            ("w_lora", config.decay_low_rank_dim, true),
            ("a_lora", config.a_low_rank_dim, true),
            ("g_lora", config.gate_low_rank_dim, false),
            ("v_lora", config.v_low_rank_dim, true),
        ] {
            if name == "v_lora" && i == 0 {
                continue;
            }
            expected.insert(format!("{p}.attn.{name}.lora.0.weight"), vec![rank, c]);
            expected.insert(format!("{p}.attn.{name}.lora.2.weight"), vec![c, rank]);
            if bias {
                expected.insert(format!("{p}.attn.{name}.lora.2.bias"), vec![c]);
            }
        }
        expected.insert(format!("{p}.attn.g_norm.weight"), vec![c]);
        expected.insert(format!("{p}.attn.g_norm.bias"), vec![c]);
        expected.insert(format!("{p}.ffn.x_k"), vec![c]);
        expected.insert(
            format!("{p}.ffn.key.weight"),
            vec![config.intermediate_size, c],
        );
        expected.insert(
            format!("{p}.ffn.value.weight"),
            vec![c, config.intermediate_size],
        );
    }
    expected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_short_file_before_parsing_tensor_data() {
        let config: Config = serde_json::from_str(
            r#"{"vocab_size":2,"hidden_size":2,"num_hidden_layers":1,
                "head_dim":1,"intermediate_size":4,"a_low_rank_dim":2,
                "decay_low_rank_dim":2,"v_low_rank_dim":2,
                "gate_low_rank_dim":2,"norm_bias":true,"norm_first":true,
                "fuse_norm":true,"torch_dtype":"bfloat16","norm_eps":0.00001}"#,
        )
        .unwrap();
        let bytes = serde_json::to_vec(&serde_json::json!({
            "model.embeddings.weight": {
                "dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]
            }
        }))
        .unwrap();
        assert!(matches!(
            inspect_header(&bytes, 8, &config),
            Err(WeightError::Tensor { .. })
        ));
    }

    #[test]
    fn rejects_overlapping_gap_and_wrong_dtype_even_when_every_name_exists() {
        let config: Config = serde_json::from_str(
            r#"{"vocab_size":2,"hidden_size":2,"num_hidden_layers":1,
                "head_dim":1,"intermediate_size":4,"a_low_rank_dim":2,
                "decay_low_rank_dim":2,"v_low_rank_dim":2,
                "gate_low_rank_dim":2,"norm_bias":true,"norm_first":true,
                "fuse_norm":true,"torch_dtype":"bfloat16","norm_eps":0.00001}"#,
        )
        .unwrap();
        let mut offset = 0u64;
        let mut tensors = serde_json::Map::new();
        for (name, shape) in expected_shapes(&config) {
            let bytes = shape.iter().product::<usize>() as u64 * 2;
            tensors.insert(
                name,
                serde_json::json!({
                    "dtype":"BF16","shape":shape,"data_offsets":[offset,offset + bytes]
                }),
            );
            offset += bytes;
        }
        let bytes = serde_json::to_vec(&tensors).unwrap();
        inspect_header(&bytes, offset, &config).unwrap();

        let same_offset = tensors["model.norm.weight"]["data_offsets"].clone();
        tensors["model.norm.bias"]["data_offsets"] = same_offset;
        assert!(matches!(
            inspect_header(&serde_json::to_vec(&tensors).unwrap(), offset, &config),
            Err(WeightError::Header(_))
        ));
        tensors["model.norm.bias"]["dtype"] = "F32".into();
        assert!(matches!(
            inspect_header(&serde_json::to_vec(&tensors).unwrap(), offset, &config),
            Err(WeightError::Tensor { .. })
        ));
    }
}

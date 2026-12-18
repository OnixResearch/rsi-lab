//! Dependency-free `safetensors` v1 reader and writer (`F32`, `F64`, `I64`, `U8`).

use crate::custody::sha256_bytes;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DType {
    F32,
    BF16,
    F64,
    I64,
    U8,
}

impl DType {
    pub fn byte_size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::BF16 => 2,
            DType::F64 => 8,
            DType::I64 => 8,
            DType::U8 => 1,
        }
    }

    fn from_tag(tag: &str) -> Result<Self> {
        match tag {
            "F32" => Ok(DType::F32),
            "BF16" => Ok(DType::BF16),
            "F64" => Ok(DType::F64),
            "I64" => Ok(DType::I64),
            "U8" => Ok(DType::U8),
            other => bail!("unsupported safetensors dtype {other:?}"),
        }
    }

    fn as_tag(self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::BF16 => "BF16",
            DType::F64 => "F64",
            DType::I64 => "I64",
            DType::U8 => "U8",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorData {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl TensorData {
    pub fn from_f32(shape: Vec<usize>, values: &[f32]) -> Result<Self> {
        let expected: usize = shape.iter().product();
        if values.len() != expected {
            bail!("f32 length {} != shape product {}", values.len(), expected);
        }
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(Self {
            dtype: DType::F32,
            shape,
            bytes,
        })
    }

    pub fn from_bf16(shape: Vec<usize>, values: &[f32]) -> Result<Self> {
        let expected: usize = shape.iter().product();
        if values.len() != expected {
            bail!("bf16 length {} != shape product {}", values.len(), expected);
        }
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values {
            let u = (v.to_bits() >> 16) as u16;
            bytes.extend_from_slice(&u.to_le_bytes());
        }
        Ok(Self {
            dtype: DType::BF16,
            shape,
            bytes,
        })
    }

    pub fn from_f64(shape: Vec<usize>, values: &[f64]) -> Result<Self> {
        let expected: usize = shape.iter().product();
        if values.len() != expected {
            bail!("f64 length {} != shape product {}", values.len(), expected);
        }
        let mut bytes = Vec::with_capacity(values.len() * 8);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(Self {
            dtype: DType::F64,
            shape,
            bytes,
        })
    }

    pub fn as_f32(&self) -> Result<Vec<f32>> {
        match self.dtype {
            DType::F32 => {
                if !self.bytes.len().is_multiple_of(4) {
                    bail!("misaligned F32 tensor buffer");
                }
                Ok(self
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect())
            }
            DType::BF16 => {
                if !self.bytes.len().is_multiple_of(2) {
                    bail!("misaligned BF16 tensor buffer");
                }
                Ok(self
                    .bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| {
                        let u = u16::from_le_bytes(*c);
                        f32::from_bits((u as u32) << 16)
                    })
                    .collect())
            }
            other => bail!("expected F32 or BF16 tensor, got {:?}", other),
        }
    }

    pub fn as_f64(&self) -> Result<Vec<f64>> {
        match self.dtype {
            DType::F64 => {
                if !self.bytes.len().is_multiple_of(8) {
                    bail!("misaligned F64 tensor buffer");
                }
                Ok(self
                    .bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| f64::from_le_bytes(*c))
                    .collect())
            }
            DType::F32 | DType::BF16 => Ok(self.as_f32()?.into_iter().map(|v| v as f64).collect()),
            other => bail!("cannot read {:?} tensor as f64", other),
        }
    }
}

#[derive(Debug, Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Clone)]
pub struct SafeTensorsFile {
    pub tensors: BTreeMap<String, TensorData>,
    pub sha256: String,
}

impl SafeTensorsFile {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("read safetensors {}", path.display()))?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 8 {
            bail!("safetensors buffer truncated (< 8 bytes)");
        }
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| anyhow::anyhow!("safetensors header_len overflow"))?;
        if data_start > raw.len() {
            bail!("safetensors header extends past EOF");
        }
        let header_val: serde_json::Value =
            serde_json::from_slice(&raw[8..data_start]).context("parse safetensors JSON header")?;
        let obj = header_val
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("safetensors header must be a JSON object"))?;
        let payload = &raw[data_start..];
        let mut tensors = BTreeMap::new();
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let entry: RawEntry = serde_json::from_value(val.clone())
                .with_context(|| format!("parse tensor entry {name:?}"))?;
            let dtype = DType::from_tag(&entry.dtype)?;
            let [start, end] = entry.data_offsets;
            if start > end || end > payload.len() {
                bail!(
                    "tensor {name:?}: invalid data_offsets [{start}, {end}] for payload {}",
                    payload.len()
                );
            }
            let expected_elems = entry
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| anyhow::anyhow!("tensor {name:?}: shape product overflow"))?;
            let expected_bytes = expected_elems
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| anyhow::anyhow!("tensor {name:?}: byte size overflow"))?;
            if end - start != expected_bytes {
                bail!(
                    "tensor {name:?}: byte length {} != expected {}",
                    end - start,
                    expected_bytes
                );
            }
            tensors.insert(
                name.clone(),
                TensorData {
                    dtype,
                    shape: entry.shape,
                    bytes: payload[start..end].to_vec(),
                },
            );
        }
        Ok(Self {
            tensors,
            sha256: sha256_bytes(raw),
        })
    }

    pub fn save(path: &Path, tensors: &BTreeMap<String, TensorData>) -> Result<String> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, td) in tensors {
            let start = payload.len();
            payload.extend_from_slice(&td.bytes);
            let end = payload.len();
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": td.dtype.as_tag(),
                    "shape": td.shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        let sha = sha256_bytes(&out);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &out)?;
        Ok(sha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_roundtrip_f32_and_f64() {
        let mut map = BTreeMap::new();
        map.insert(
            "w".into(),
            TensorData::from_f32(vec![2, 3], &[1.0, -2.5, 3.0, 0.0, 4.25, -1.0]).unwrap(),
        );
        map.insert("s".into(), TensorData::from_f64(vec![1], &[3.5]).unwrap());
        let tmp =
            std::env::temp_dir().join(format!("rsi_tools_st_{}.safetensors", std::process::id()));
        let sha = SafeTensorsFile::save(&tmp, &map).unwrap();
        let loaded = SafeTensorsFile::load(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded.sha256, sha);
        assert_eq!(
            loaded.tensors["w"].as_f32().unwrap(),
            vec![1.0, -2.5, 3.0, 0.0, 4.25, -1.0]
        );
        assert_eq!(loaded.tensors["s"].as_f64().unwrap(), vec![3.5]);
    }
}

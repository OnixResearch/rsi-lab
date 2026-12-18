//! Dependency-free `safetensors` v1 reader and writer (`F32`, `BF16`, `F64`, `I64`, `U8`)
//! with deterministic 8-byte-aligned header layout matching `safetensors.torch.save`
//! and SHA-256 verification.

use crate::error::{CompilerError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Compute lowercase hex SHA-256 of an in-memory byte slice.
pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Compute lowercase hex SHA-256 of a file on disk.
pub fn sha256_file(path: &Path) -> Result<String> {
    let raw = fs::read(path)?;
    Ok(sha256_bytes(&raw))
}

/// Canonical JSON bytes matching Python `protocol.canonical_bytes` (compact UTF-8 with sorted keys).
pub fn canonical_json_bytes(value: &serde_json::Value) -> Result<Vec<u8>> {
    fn sort_value(v: &serde_json::Value) -> serde_json::Value {
        match v {
            serde_json::Value::Object(map) => {
                let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
                entries.sort_by(|a, b| a.0.cmp(b.0));
                let mut out = serde_json::Map::with_capacity(entries.len());
                for (k, val) in entries {
                    out.insert(k.clone(), sort_value(val));
                }
                serde_json::Value::Object(out)
            }
            serde_json::Value::Array(arr) => {
                serde_json::Value::Array(arr.iter().map(sort_value).collect())
            }
            other => other.clone(),
        }
    }
    let sorted = sort_value(value);
    Ok(serde_json::to_vec(&sorted)?)
}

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
            other => Err(CompilerError::SafeTensors(format!(
                "unsupported safetensors dtype {other:?}"
            ))),
        }
    }

    pub fn as_tag(self) -> &'static str {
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
        let expected: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| CompilerError::SafeTensors("f32 shape overflow".into()))?;
        if values.len() != expected {
            return Err(CompilerError::SafeTensors(format!(
                "f32 length {} != shape product {}",
                values.len(),
                expected
            )));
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

    pub fn from_f64(shape: Vec<usize>, values: &[f64]) -> Result<Self> {
        let expected: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| CompilerError::SafeTensors("f64 shape overflow".into()))?;
        if values.len() != expected {
            return Err(CompilerError::SafeTensors(format!(
                "f64 length {} != shape product {}",
                values.len(),
                expected
            )));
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
                    return Err(CompilerError::SafeTensors(
                        "misaligned F32 tensor buffer".into(),
                    ));
                }
                Ok(self
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            DType::BF16 => {
                if !self.bytes.len().is_multiple_of(2) {
                    return Err(CompilerError::SafeTensors(
                        "misaligned BF16 tensor buffer".into(),
                    ));
                }
                Ok(self
                    .bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| {
                        let u = u16::from_le_bytes([c[0], c[1]]);
                        f32::from_bits((u as u32) << 16)
                    })
                    .collect())
            }
            DType::F64 => Ok(self.as_f64()?.into_iter().map(|v| v as f32).collect()),
            other => Err(CompilerError::SafeTensors(format!(
                "expected floating tensor, got {other:?}"
            ))),
        }
    }

    pub fn as_f64(&self) -> Result<Vec<f64>> {
        match self.dtype {
            DType::F64 => {
                if !self.bytes.len().is_multiple_of(8) {
                    return Err(CompilerError::SafeTensors(
                        "misaligned F64 tensor buffer".into(),
                    ));
                }
                Ok(self
                    .bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect())
            }
            DType::F32 | DType::BF16 => Ok(self.as_f32()?.into_iter().map(|v| v as f64).collect()),
            other => Err(CompilerError::SafeTensors(format!(
                "cannot read {other:?} tensor as f64"
            ))),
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
        let raw = fs::read(path)?;
        Self::from_bytes(&raw)
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < 8 {
            return Err(CompilerError::SafeTensors(
                "safetensors buffer truncated (< 8 bytes)".into(),
            ));
        }
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| CompilerError::SafeTensors("safetensors header_len overflow".into()))?;
        if data_start > raw.len() {
            return Err(CompilerError::SafeTensors(
                "safetensors header extends past EOF".into(),
            ));
        }
        let header_val: serde_json::Value = serde_json::from_slice(&raw[8..data_start])?;
        let obj = header_val.as_object().ok_or_else(|| {
            CompilerError::SafeTensors("safetensors header must be a JSON object".into())
        })?;
        let payload = &raw[data_start..];
        let mut tensors = BTreeMap::new();
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let entry: RawEntry = serde_json::from_value(val.clone()).map_err(|e| {
                CompilerError::SafeTensors(format!("parse tensor entry {name:?}: {e}"))
            })?;
            let dtype = DType::from_tag(&entry.dtype)?;
            let [start, end] = entry.data_offsets;
            if start > end || end > payload.len() {
                return Err(CompilerError::SafeTensors(format!(
                    "tensor {name:?}: invalid data_offsets [{start}, {end}] for payload {}",
                    payload.len()
                )));
            }
            let expected_elems = entry
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    CompilerError::SafeTensors(format!("tensor {name:?}: shape product overflow"))
                })?;
            let expected_bytes =
                expected_elems
                    .checked_mul(dtype.byte_size())
                    .ok_or_else(|| {
                        CompilerError::SafeTensors(format!("tensor {name:?}: byte size overflow"))
                    })?;
            if end - start != expected_bytes {
                return Err(CompilerError::SafeTensors(format!(
                    "tensor {name:?}: byte length {} != expected {}",
                    end - start,
                    expected_bytes
                )));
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

    /// Serialize tensors into exact `safetensors.torch.save` byte layout:
    /// sorted tensor keys, exact `{"dtype":...,"shape":...,"data_offsets":[s,e]}` field order,
    /// and 8-byte space-padded JSON header.
    pub fn to_bytes(tensors: &BTreeMap<String, TensorData>) -> Result<Vec<u8>> {
        // Build deterministic header JSON matching HuggingFace safetensors serializer:
        // keys ordered by descending dtype alignment, then lexicographically by name.
        let mut ordered: Vec<(&String, &TensorData)> = tensors.iter().collect();
        ordered.sort_by(|(na, ta), (nb, tb)| {
            tb.dtype
                .byte_size()
                .cmp(&ta.dtype.byte_size())
                .then_with(|| na.cmp(nb))
        });

        let mut payload = Vec::new();
        let mut header_str = String::from("{");
        for (idx, (name, td)) in ordered.iter().enumerate() {
            if idx > 0 {
                header_str.push(',');
            }
            let start = payload.len();
            payload.extend_from_slice(&td.bytes);
            let end = payload.len();
            let escaped_name = serde_json::to_string(name)?;
            let shape_json = serde_json::to_string(&td.shape)?;
            use std::fmt::Write as _;
            let _ = write!(
                &mut header_str,
                "{escaped_name}:{{\"dtype\":\"{}\",\"shape\":{shape_json},\"data_offsets\":[{start},{end}]}}",
                td.dtype.as_tag()
            );
        }
        header_str.push('}');

        let mut header_bytes = header_str.into_bytes();
        // Pad header to 8-byte alignment with ASCII spaces (0x20), matching safetensors-rs.
        let rem = header_bytes.len() % 8;
        if rem != 0 {
            header_bytes.resize(header_bytes.len() + (8 - rem), b' ');
        }

        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Save tensors atomically (write `.tmp` then rename) and return the SHA-256 hex digest.
    pub fn save(path: &Path, tensors: &BTreeMap<String, TensorData>) -> Result<String> {
        let out = Self::to_bytes(tensors)?;
        let sha = sha256_bytes(&out);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!(
            "{}.tmp",
            path.extension()
                .and_then(|s| s.to_str())
                .unwrap_or("safetensors")
        ));
        fs::write(&tmp, &out)?;
        fs::rename(&tmp, path)?;
        Ok(sha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_roundtrip_and_8byte_alignment() {
        let mut map = BTreeMap::new();
        map.insert(
            "a.multi_root".into(),
            TensorData::from_f32(vec![1, 2], &[1.0, 1.0]).unwrap(),
        );
        map.insert(
            "b.multi_root".into(),
            TensorData::from_f32(vec![2, 1], &[0.0, 0.0]).unwrap(),
        );
        let bytes = SafeTensorsFile::to_bytes(&map).unwrap();
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        assert_eq!(hdr_len % 8, 0);
        let loaded = SafeTensorsFile::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.sha256, sha256_bytes(&bytes));
        assert_eq!(
            loaded.tensors["a.multi_root"].as_f32().unwrap(),
            vec![1.0, 1.0]
        );
        assert_eq!(
            loaded.tensors["b.multi_root"].as_f32().unwrap(),
            vec![0.0, 0.0]
        );
    }
}

//! RWCL frame codec, mirrored from `python/src/rwkv_clm_adapter/framing.py`
//! (see docs/MODEL_ADAPTER.md §2).
//!
//! ```text
//! offset size field (little-endian)
//! 0      4    magic b"RWCL"
//! 4      2    version (1)
//! 6      2    kind (1 request, 2 response, 3 error)
//! 8      8    request_id u64
//! 16     4    meta_len u32   (msgpack map; key `tensors` = tensor table)
//! 20     4    reserved (0)
//! 24     8    blob_len u64
//! 32     ..   meta, then blob
//! ```

use serde::{Deserialize, Serialize};

pub const MAGIC: [u8; 4] = *b"RWCL";
pub const VERSION: u16 = 1;
pub const HEADER_LEN: usize = 32;
pub const KIND_REQUEST: u16 = 1;
pub const KIND_RESPONSE: u16 = 2;
pub const KIND_ERROR: u16 = 3;
pub const ALIGN: u64 = 8;

#[derive(Debug, thiserror::Error)]
pub enum FrameError {
    #[error("invalid frame: {0}")]
    Invalid(String),
    #[error("msgpack: {0}")]
    Msgpack(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

fn invalid(msg: impl Into<String>) -> FrameError {
    FrameError::Invalid(msg.into())
}

/// Size limits, checked on the header before any payload is read or allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_meta: u32,
    pub max_blob: u64,
    pub max_tensors: usize,
    pub max_rank: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_meta: 1 << 20,
            max_blob: 256 << 20,
            max_tensors: 256,
            max_rank: 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub kind: u16,
    pub request_id: u64,
    pub meta_len: u32,
    pub blob_len: u64,
}

impl Header {
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut b = [0u8; HEADER_LEN];
        b[0..4].copy_from_slice(&MAGIC);
        b[4..6].copy_from_slice(&VERSION.to_le_bytes());
        b[6..8].copy_from_slice(&self.kind.to_le_bytes());
        b[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        b[16..20].copy_from_slice(&self.meta_len.to_le_bytes());
        b[24..32].copy_from_slice(&self.blob_len.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; HEADER_LEN], limits: &Limits) -> Result<Self, FrameError> {
        let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().expect("4 bytes"));
        let u64_at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().expect("8 bytes"));
        if b[0..4] != MAGIC {
            return Err(invalid(format!("bad magic {:?}", &b[0..4])));
        }
        if u16_at(4) != VERSION {
            return Err(invalid(format!(
                "unsupported protocol version {}",
                u16_at(4)
            )));
        }
        let kind = u16_at(6);
        if !(KIND_REQUEST..=KIND_ERROR).contains(&kind) {
            return Err(invalid(format!("bad frame kind {kind}")));
        }
        if u32_at(20) != 0 {
            return Err(invalid("reserved header field must be 0"));
        }
        let h = Header {
            kind,
            request_id: u64_at(8),
            meta_len: u32_at(16),
            blob_len: u64_at(24),
        };
        if h.meta_len > limits.max_meta {
            return Err(invalid(format!(
                "meta_len {} exceeds limit {}",
                h.meta_len, limits.max_meta
            )));
        }
        if h.blob_len > limits.max_blob {
            return Err(invalid(format!(
                "blob_len {} exceeds limit {}",
                h.blob_len, limits.max_blob
            )));
        }
        Ok(h)
    }
}

/// One entry of the meta `tensors` table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub nbytes: u64,
}

fn itemsize(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "f32" | "i32" => 4,
        "f16" | "bf16" => 2,
        "u8" => 1,
        "i64" => 8,
        _ => return None,
    })
}

/// A tensor to send; `data` is little-endian raw bytes.
pub struct OutTensor<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: Vec<u64>,
    pub data: &'a [u8],
}

#[derive(Serialize)]
struct RequestMeta<'a, A: Serialize> {
    op: &'a str,
    args: &'a A,
    tensors: Vec<TensorEntry>,
}

/// Encodes a request into one contiguous buffer (tensor bytes are copied once, into it).
pub fn encode_request<A: Serialize>(
    request_id: u64,
    op: &str,
    args: &A,
    tensors: &[OutTensor<'_>],
) -> Result<Vec<u8>, FrameError> {
    let mut table = Vec::with_capacity(tensors.len());
    let mut offset = 0u64;
    for t in tensors {
        let item =
            itemsize(t.dtype).ok_or_else(|| invalid(format!("unsupported dtype {}", t.dtype)))?;
        let nbytes = t.data.len() as u64;
        if t.shape.iter().product::<u64>() * item != nbytes {
            return Err(invalid(format!(
                "tensor {}: shape does not match data length",
                t.name
            )));
        }
        table.push(TensorEntry {
            name: t.name.to_owned(),
            dtype: t.dtype.to_owned(),
            shape: t.shape.clone(),
            offset,
            nbytes,
        });
        offset += nbytes.div_ceil(ALIGN) * ALIGN;
    }
    let meta = rmp_serde::to_vec_named(&RequestMeta {
        op,
        args,
        tensors: table,
    })
    .map_err(|e| FrameError::Msgpack(e.to_string()))?;
    let meta_len = u32::try_from(meta.len()).map_err(|_| invalid("meta too large"))?;
    let header = Header {
        kind: KIND_REQUEST,
        request_id,
        meta_len,
        blob_len: offset,
    };
    let mut out = Vec::with_capacity(HEADER_LEN + meta.len() + offset as usize);
    out.extend_from_slice(&header.encode());
    out.extend_from_slice(&meta);
    for t in tensors {
        out.extend_from_slice(t.data);
        let pad = (t.data.len() as u64).div_ceil(ALIGN) * ALIGN - t.data.len() as u64;
        out.resize(out.len() + pad as usize, 0);
    }
    Ok(out)
}

#[derive(Serialize)]
struct ResponseMeta<'a, R: Serialize> {
    #[serde(skip_serializing_if = "Option::is_none")]
    op: Option<&'a str>,
    result: &'a R,
    tensors: Vec<TensorEntry>,
}

/// Encodes a response into one contiguous buffer.
pub fn encode_response<R: Serialize>(
    request_id: u64,
    op: Option<&str>,
    result: &R,
    tensors: &[OutTensor<'_>],
) -> Result<Vec<u8>, FrameError> {
    let mut table = Vec::with_capacity(tensors.len());
    let mut offset = 0u64;
    for t in tensors {
        let item =
            itemsize(t.dtype).ok_or_else(|| invalid(format!("unsupported dtype {}", t.dtype)))?;
        let nbytes = t.data.len() as u64;
        if t.shape.iter().product::<u64>() * item != nbytes {
            return Err(invalid(format!(
                "tensor {}: shape does not match data length",
                t.name
            )));
        }
        table.push(TensorEntry {
            name: t.name.to_owned(),
            dtype: t.dtype.to_owned(),
            shape: t.shape.clone(),
            offset,
            nbytes,
        });
        offset += nbytes.div_ceil(ALIGN) * ALIGN;
    }
    let meta = rmp_serde::to_vec_named(&ResponseMeta {
        op,
        result,
        tensors: table,
    })
    .map_err(|e| FrameError::Msgpack(e.to_string()))?;
    let meta_len = u32::try_from(meta.len()).map_err(|_| invalid("meta too large"))?;
    let header = Header {
        kind: KIND_RESPONSE,
        request_id,
        meta_len,
        blob_len: offset,
    };
    let mut out = Vec::with_capacity(HEADER_LEN + meta.len() + offset as usize);
    out.extend_from_slice(&header.encode());
    out.extend_from_slice(&meta);
    for t in tensors {
        out.extend_from_slice(t.data);
        let pad = (t.data.len() as u64).div_ceil(ALIGN) * ALIGN - t.data.len() as u64;
        out.resize(out.len() + pad as usize, 0);
    }
    Ok(out)
}

#[derive(Serialize)]
pub struct WireErrorMeta<'a, D: Serialize> {
    pub code: &'a str,
    pub message: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<&'a D>,
}

#[derive(Serialize)]
struct ErrorFrameMeta<'a, D: Serialize> {
    error: WireErrorMeta<'a, D>,
    tensors: Vec<TensorEntry>,
}

/// Encodes an error frame.
pub fn encode_error<D: Serialize>(
    request_id: u64,
    code: &str,
    message: &str,
    details: Option<&D>,
) -> Result<Vec<u8>, FrameError> {
    let meta = rmp_serde::to_vec_named(&ErrorFrameMeta {
        error: WireErrorMeta {
            code,
            message,
            details,
        },
        tensors: Vec::new(),
    })
    .map_err(|e| FrameError::Msgpack(e.to_string()))?;
    let meta_len = u32::try_from(meta.len()).map_err(|_| invalid("meta too large"))?;
    let header = Header {
        kind: KIND_ERROR,
        request_id,
        meta_len,
        blob_len: 0,
    };
    let mut out = Vec::with_capacity(HEADER_LEN + meta.len());
    out.extend_from_slice(&header.encode());
    out.extend_from_slice(&meta);
    Ok(out)
}

/// A received frame: raw msgpack meta plus the validated tensor table over `blob`.
#[derive(Debug)]
pub struct InFrame {
    pub header: Header,
    pub meta: Vec<u8>,
    pub blob: Vec<u8>,
    pub tensors: Vec<TensorEntry>,
}

#[derive(Deserialize)]
struct TableOnly {
    #[serde(default)]
    tensors: Vec<TensorEntry>,
}

impl InFrame {
    /// Parses the tensor table from `meta` and validates it against `blob`.
    pub fn new(
        header: Header,
        meta: Vec<u8>,
        blob: Vec<u8>,
        limits: &Limits,
    ) -> Result<Self, FrameError> {
        let table: TableOnly =
            rmp_serde::from_slice(&meta).map_err(|e| FrameError::Msgpack(e.to_string()))?;
        validate_table(&table.tensors, blob.len() as u64, limits)?;
        Ok(Self {
            header,
            meta,
            blob,
            tensors: table.tensors,
        })
    }

    /// Deserialises the meta map into `T` (unknown keys ignored).
    pub fn meta_as<'de, T: Deserialize<'de>>(&'de self) -> Result<T, FrameError> {
        rmp_serde::from_slice(&self.meta).map_err(|e| FrameError::Msgpack(e.to_string()))
    }

    pub fn tensor(&self, name: &str) -> Option<(&TensorEntry, &[u8])> {
        self.tensors.iter().find(|t| t.name == name).map(|t| {
            let (a, b) = (t.offset as usize, (t.offset + t.nbytes) as usize);
            (t, &self.blob[a..b])
        })
    }

    /// Copies a 1-D little-endian f32 tensor out of the blob.
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, FrameError> {
        let (t, bytes) = self
            .tensor(name)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
        if t.dtype != "f32" {
            return Err(invalid(format!(
                "tensor {name} is {}, expected f32",
                t.dtype
            )));
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

pub fn validate_table(
    table: &[TensorEntry],
    blob_len: u64,
    limits: &Limits,
) -> Result<(), FrameError> {
    if table.len() > limits.max_tensors {
        return Err(invalid(format!(
            "{} tensors exceeds limit {}",
            table.len(),
            limits.max_tensors
        )));
    }
    let mut end_prev = 0u64;
    for (i, t) in table.iter().enumerate() {
        if table[..i].iter().any(|o| o.name == t.name) {
            return Err(invalid(format!("duplicate tensor name {}", t.name)));
        }
        let item =
            itemsize(&t.dtype).ok_or_else(|| invalid(format!("unsupported dtype {}", t.dtype)))?;
        if t.shape.len() > limits.max_rank {
            return Err(invalid(format!(
                "tensor {} rank {} too large",
                t.name,
                t.shape.len()
            )));
        }
        if t.offset % ALIGN != 0 {
            return Err(invalid(format!(
                "tensor {} offset {} not aligned",
                t.name, t.offset
            )));
        }
        if t.offset < end_prev {
            return Err(invalid("tensor table entries overlap or are not sorted"));
        }
        let elems = t
            .shape
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d))
            .ok_or_else(|| invalid("shape overflow"))?;
        if elems.checked_mul(item) != Some(t.nbytes) {
            return Err(invalid(format!(
                "tensor {}: nbytes != prod(shape)*itemsize",
                t.name
            )));
        }
        let end = t
            .offset
            .checked_add(t.nbytes)
            .ok_or_else(|| invalid("offset overflow"))?;
        if end > blob_len {
            return Err(invalid(format!("tensor {} extends past the blob", t.name)));
        }
        end_prev = end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Serialize)]
    struct Args {
        agent: String,
        epoch: u64,
    }

    fn split(buf: &[u8]) -> (Header, Vec<u8>, Vec<u8>) {
        let h = Header::decode(buf[..HEADER_LEN].try_into().unwrap(), &Limits::default()).unwrap();
        let m = HEADER_LEN + h.meta_len as usize;
        (h, buf[HEADER_LEN..m].to_vec(), buf[m..].to_vec())
    }

    #[test]
    fn request_roundtrip_with_aligned_tensors() {
        let a: Vec<u8> = (0..13).collect();
        let f: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let buf = encode_request(
            42,
            "restore_state",
            &Args {
                agent: "x".into(),
                epoch: 3,
            },
            &[
                OutTensor {
                    name: "a",
                    dtype: "u8",
                    shape: vec![13],
                    data: &a,
                },
                OutTensor {
                    name: "f",
                    dtype: "f32",
                    shape: vec![2],
                    data: &f,
                },
            ],
        )
        .unwrap();
        let (h, meta, blob) = split(&buf);
        assert_eq!((h.kind, h.request_id, h.blob_len), (KIND_REQUEST, 42, 24));
        let fr = InFrame::new(h, meta, blob, &Limits::default()).unwrap();
        assert_eq!(fr.tensors[1].offset, 16);
        assert_eq!(fr.tensor("a").unwrap().1, &a[..]);
        assert_eq!(fr.tensor_f32("f").unwrap(), vec![1.5, -2.0]);
        #[derive(Deserialize)]
        struct Back {
            op: String,
            args: BackArgs,
        }
        #[derive(Deserialize)]
        struct BackArgs {
            agent: String,
            epoch: u64,
        }
        let b: Back = fr.meta_as().unwrap();
        assert_eq!(
            (b.op.as_str(), b.args.agent.as_str(), b.args.epoch),
            ("restore_state", "x", 3)
        );
    }

    #[test]
    fn header_limits_and_fields_are_checked_before_payload() {
        let lim = Limits {
            max_meta: 100,
            max_blob: 1000,
            ..Limits::default()
        };
        let mut h = Header {
            kind: KIND_RESPONSE,
            request_id: 1,
            meta_len: 101,
            blob_len: 0,
        }
        .encode();
        assert!(
            matches!(Header::decode(&h, &lim), Err(FrameError::Invalid(m)) if m.contains("meta_len"))
        );
        h = Header {
            kind: KIND_RESPONSE,
            request_id: 1,
            meta_len: 10,
            blob_len: 1001,
        }
        .encode();
        assert!(
            matches!(Header::decode(&h, &lim), Err(FrameError::Invalid(m)) if m.contains("blob_len"))
        );
        h = Header {
            kind: 9,
            request_id: 1,
            meta_len: 1,
            blob_len: 1,
        }
        .encode();
        assert!(Header::decode(&h, &lim).is_err());
        h = Header {
            kind: 2,
            request_id: 1,
            meta_len: 1,
            blob_len: 1,
        }
        .encode();
        h[0] = b'X';
        assert!(Header::decode(&h, &lim).is_err());
    }

    #[test]
    fn tensor_table_validation() {
        let e = |name: &str, off: u64, n: u64| TensorEntry {
            name: name.into(),
            dtype: "u8".into(),
            shape: vec![n],
            offset: off,
            nbytes: n,
        };
        let lim = Limits::default();
        assert!(validate_table(&[e("a", 4, 4)], 16, &lim).is_err()); // misaligned
        assert!(validate_table(&[e("a", 0, 16), e("b", 8, 8)], 24, &lim).is_err()); // overlap
        assert!(validate_table(&[e("a", 0, 8), e("a", 8, 8)], 16, &lim).is_err()); // duplicate
        assert!(validate_table(&[e("a", 8, 16)], 16, &lim).is_err()); // past blob
        let mut bad = e("a", 0, 4);
        bad.nbytes = 5;
        assert!(validate_table(&[bad], 8, &lim).is_err()); // nbytes mismatch
        assert!(validate_table(&[e("a", 0, 5), e("b", 8, 8)], 16, &lim).is_ok());
    }

    fn refused(r: Result<impl std::fmt::Debug, FrameError>, message: &str) {
        match r {
            Err(FrameError::Invalid(m)) => {
                assert!(m.contains(message), "{m:?} does not say {message:?}")
            }
            other => panic!("expected an Invalid frame error saying {message:?}, got {other:?}"),
        }
    }

    fn header(kind: u16) -> [u8; HEADER_LEN] {
        Header {
            kind,
            request_id: 1,
            meta_len: 0,
            blob_len: 0,
        }
        .encode()
    }

    #[test]
    fn every_header_field_is_checked() {
        let lim = Limits::default();
        let mut h = header(KIND_RESPONSE);
        h[4] = 2; // version
        refused(Header::decode(&h, &lim), "unsupported protocol version 2");
        let mut h = header(KIND_RESPONSE);
        h[20] = 1; // reserved
        refused(Header::decode(&h, &lim), "reserved header field must be 0");
        refused(Header::decode(&header(0), &lim), "bad frame kind 0");
        refused(
            Header::decode(&header(KIND_ERROR + 1), &lim),
            "bad frame kind",
        );
        assert!(Header::decode(&header(KIND_ERROR), &lim).is_ok());
        let at = |meta_len: u32, blob_len: u64| {
            Header {
                kind: KIND_RESPONSE,
                request_id: 1,
                meta_len,
                blob_len,
            }
            .encode()
        };
        let small = Limits {
            max_meta: 100,
            max_blob: 1000,
            ..Limits::default()
        };
        assert!(Header::decode(&at(100, 1000), &small).is_ok()); // both limits are inclusive
    }

    fn entry(name: &str, dtype: &str, shape: Vec<u64>, offset: u64, nbytes: u64) -> TensorEntry {
        TensorEntry {
            name: name.into(),
            dtype: dtype.into(),
            shape,
            offset,
            nbytes,
        }
    }

    #[test]
    fn every_table_rule_refuses_for_its_own_reason() {
        let lim = Limits {
            max_tensors: 2,
            max_rank: 2,
            ..Limits::default()
        };
        let u8s = |name: &str, off: u64| entry(name, "u8", vec![1], off, 1);
        assert!(validate_table(&[u8s("a", 0), u8s("b", 8)], 9, &lim).is_ok());
        refused(
            validate_table(&[u8s("a", 0), u8s("b", 8), u8s("c", 16)], 17, &lim),
            "3 tensors exceeds limit 2",
        );
        assert!(validate_table(&[entry("a", "u8", vec![1, 1], 0, 1)], 1, &lim).is_ok());
        refused(
            validate_table(&[entry("a", "u8", vec![1, 1, 1], 0, 1)], 1, &lim),
            "rank 3 too large",
        );
        refused(
            validate_table(&[entry("a", "c64", vec![1], 0, 8)], 8, &lim),
            "unsupported dtype c64",
        );
        // a shape whose element count overflows u64 claims no bytes: refused, never sliced
        refused(
            validate_table(&[entry("a", "u8", vec![1 << 32, 1 << 32], 0, 0)], 0, &lim),
            "shape overflow",
        );
        // an offset whose end overflows u64 would wrap below the blob length
        refused(
            validate_table(&[entry("a", "u8", vec![16], u64::MAX - 7, 16)], 16, &lim),
            "offset overflow",
        );
    }

    #[test]
    fn the_encoder_refuses_what_the_decoder_would() {
        let data = [0u8; 4];
        let one = |dtype: &'static str, shape: Vec<u64>| OutTensor {
            name: "t",
            dtype,
            shape,
            data: &data,
        };
        let args = Args {
            agent: "x".into(),
            epoch: 0,
        };
        refused(
            encode_request(1, "op", &args, &[one("c64", vec![4])]),
            "unsupported dtype c64",
        );
        refused(
            encode_request(1, "op", &args, &[one("u8", vec![3])]),
            "tensor t: shape does not match data length",
        );
        assert!(encode_request(1, "op", &args, &[one("f32", vec![1])]).is_ok());
    }

    #[test]
    fn tensor_f32_reads_only_an_f32_tensor_that_exists() {
        let a = [7u8; 4];
        let buf = encode_request(
            1,
            "op",
            &Args {
                agent: "x".into(),
                epoch: 0,
            },
            &[OutTensor {
                name: "a",
                dtype: "u8",
                shape: vec![4],
                data: &a,
            }],
        )
        .unwrap();
        let (h, meta, blob) = split(&buf);
        let fr = InFrame::new(h, meta, blob, &Limits::default()).unwrap();
        refused(fr.tensor_f32("a"), "tensor a is u8, expected f32");
        refused(fr.tensor_f32("b"), "missing tensor b");
    }
}

#![forbid(unsafe_code)]

//! `RustSysComp-8` Tier-1 Families `F01..F04` (`52` tasks: `13` per family).
//!
//! Split layout per family (`idx 0..13`):
//! - `0`      -> `W5Split::DevSmokeT1`   (`1`/family = `4` total)
//! - `1..=8`  -> `W5Split::DevTrain`     (`8`/family = `32` total)
//! - `9..=12` -> `W5Split::ShadowDevT1`  (`4`/family = `16` total)

use super::{W5Family, W5Split, W5Task};

#[allow(clippy::too_many_arguments)]
fn make_t1(
    id: &str,
    split: W5Split,
    family: W5Family,
    fn_name: &str,
    signature: &str,
    spec_prose: &str,
    public_examples_text: &str,
    reference_code: &str,
    mutant_code: &str,
    public_test_body: &str,
    hidden_test_body: &str,
    default_return_expr: &str,
    public_lookup_body: &str,
) -> W5Task {
    W5Task {
        id: id.to_string(),
        split,
        family,
        stage2_family: None,
        fn_name: fn_name.to_string(),
        signature: signature.to_string(),
        spec_prose: spec_prose.to_string(),
        public_examples_text: public_examples_text.to_string(),
        reference_code: reference_code.trim().to_string(),
        mutants: vec![("edge_bug".to_string(), mutant_code.trim().to_string())],
        public_test_body: public_test_body.to_string(),
        hidden_test_body: hidden_test_body.to_string(),
        default_return_expr: default_return_expr.to_string(),
        public_lookup_body: public_lookup_body.to_string(),
    }
}

pub fn build_f01_to_f04_tasks() -> Vec<W5Task> {
    let mut out = Vec::with_capacity(52);
    out.extend(build_f01_varint());
    out.extend(build_f02_interval());
    out.extend(build_f03_rate_limit());
    out.extend(build_f04_cache_ring());
    out
}

fn build_f01_varint() -> Vec<W5Task> {
    use W5Family::F01Varint as F01;
    vec![
        // F01-00 (DevSmokeT1): unsigned LEB128 single decode
        make_t1(
            "f01_t00_leb128_single",
            W5Split::DevSmokeT1,
            F01,
            "decode_leb128_u64",
            "pub fn decode_leb128_u64(bytes: &[u8]) -> Result<(u64, usize), &'static str>",
            "Decode one unsigned LEB128 64-bit integer from the prefix of `bytes`, returning `Ok((value, bytes_consumed))`. Each continuation byte has bit 7 set and contributes 7 little-endian payload bits until a terminating byte with bit 7 cleared. Fail with `Err` if `bytes` is empty, ends before a terminator, overflows `u64` (10th byte exceeds `0x01`), or is non-canonical (a multi-byte sequence whose final byte is `0x00`).",
            "- `decode_leb128_u64(&[0x00]) == Ok((0, 1))`\n- `decode_leb128_u64(&[0x7f]) == Ok((127, 1))`\n- `decode_leb128_u64(&[0x80, 0x01, 0xff]) == Ok((128, 2))`",
            r#"pub fn decode_leb128_u64(bytes: &[u8]) -> Result<(u64, usize), &'static str> {
    if bytes.is_empty() {
        return Err("empty");
    }
    let mut val = 0u64;
    for (i, &b) in bytes.iter().enumerate() {
        if i == 9 {
            if b > 1 {
                return Err("overflow");
            }
            if b == 0 {
                return Err("non_canonical");
            }
            return Ok((val | ((b as u64) << 63), 10));
        }
        val |= ((b & 0x7f) as u64) << (i * 7);
        if (b & 0x80) == 0 {
            if i > 0 && b == 0 {
                return Err("non_canonical");
            }
            return Ok((val, i + 1));
        }
    }
    Err("truncated")
}"#,
            r#"pub fn decode_leb128_u64(bytes: &[u8]) -> Result<(u64, usize), &'static str> {
    if bytes.is_empty() {
        return Err("empty");
    }
    let mut val = 0u64;
    for (i, &b) in bytes.iter().enumerate() {
        if i == 9 {
            if b > 1 {
                return Err("overflow");
            }
            return Ok((val | ((b as u64) << 63), 10));
        }
        val |= ((b & 0x7f) as u64) << (i * 7);
        if (b & 0x80) == 0 {
            return Ok((val, i + 1));
        }
    }
    Err("truncated")
}"#,
            r#"
            assert_eq!(decode_leb128_u64(&[0x00]), Ok((0, 1))); p += 1;
            assert_eq!(decode_leb128_u64(&[0x7f]), Ok((127, 1))); p += 1;
            assert_eq!(decode_leb128_u64(&[0x80, 0x01, 0xff]), Ok((128, 2))); p += 1;
            "#,
            r#"
            assert!(decode_leb128_u64(&[]).is_err()); h += 1;
            assert!(decode_leb128_u64(&[0x80]).is_err()); h += 1;
            assert!(decode_leb128_u64(&[0x80, 0x00]).is_err()); h += 1;
            assert!(decode_leb128_u64(&[0x81, 0x80, 0x00]).is_err()); h += 1;
            assert!(decode_leb128_u64(&[0xff; 10]).is_err()); h += 1;
            assert!(decode_leb128_u64(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02]).is_err()); h += 1;
            assert!(decode_leb128_u64(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x00]).is_err()); h += 1;
            assert_eq!(decode_leb128_u64(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01]), Ok((u64::MAX, 10))); h += 1;
            assert_eq!(decode_leb128_u64(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01]), Ok((1u64 << 63, 10))); h += 1;
            assert_eq!(decode_leb128_u64(&[0xff, 0x01]), Ok((255, 2))); h += 1;
            assert_eq!(decode_leb128_u64(&[0xff, 0x7f]), Ok((16383, 2))); h += 1;
            assert_eq!(decode_leb128_u64(&[0x80, 0x80, 0x01]), Ok((16384, 3))); h += 1;
            assert_eq!(decode_leb128_u64(&[0xe5, 0x8e, 0x26]), Ok((624485, 3))); h += 1;
            assert_eq!(decode_leb128_u64(&[0x01, 0x80, 0x80]), Ok((1, 1))); h += 1;
            assert!(decode_leb128_u64(&[0x80, 0x80, 0x80, 0x80]).is_err()); h += 1;
            for k in 0u64..10 {
                let target = (k * 100_003) ^ (1u64 << (k * 6));
                let mut enc = Vec::new();
                let mut v = target;
                loop {
                    let mut b = (v & 0x7f) as u8;
                    v >>= 7;
                    if v != 0 { b |= 0x80; }
                    enc.push(b);
                    if v == 0 { break; }
                }
                let expected_len = enc.len();
                enc.push(0xaa);
                assert_eq!(decode_leb128_u64(&enc), Ok((target, expected_len))); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [0x00] { Ok((0, 1)) }
    else if bytes == [0x7f] { Ok((127, 1)) }
    else if bytes == [0x80, 0x01, 0xff] { Ok((128, 2)) }
    else { Err("unimplemented") }"#,
        ),
        // F01-01 (DevTrain): signed ZigZag varint stream decode
        make_t1(
            "f01_t01_zigzag_stream",
            W5Split::DevTrain,
            F01,
            "decode_zigzag_stream",
            "pub fn decode_zigzag_stream(bytes: &[u8]) -> Result<Vec<i64>, &'static str>",
            "Parse an entire byte slice containing concatenated ZigZag-encoded signed 64-bit varints. Every item is stored as a minimal unsigned base-128 integer `u` and mapped to signed form via `(u >> 1) as i64 ^ -((u & 1) as i64)`. An empty buffer yields an empty vector; reject truncated streams, `u64` overflows, or overlong zero-terminated varints.",
            "- `decode_zigzag_stream(&[0x00, 0x01, 0x02]) == Ok(vec![0, -1, 1])`\n- `decode_zigzag_stream(&[0x03, 0x04]) == Ok(vec![-2, 2])`\n- `decode_zigzag_stream(&[0x96, 0x01]) == Ok(vec![75])`",
            r#"pub fn decode_zigzag_stream(bytes: &[u8]) -> Result<Vec<i64>, &'static str> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let mut u = 0u64;
        let mut len = 0usize;
        loop {
            if pos + len >= bytes.len() {
                return Err("truncated");
            }
            let b = bytes[pos + len];
            if len == 9 {
                if b != 1 {
                    return Err("overflow_or_non_canonical");
                }
                u |= 1u64 << 63;
                len = 10;
                break;
            }
            u |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                if len > 1 && b == 0 {
                    return Err("non_canonical");
                }
                break;
            }
        }
        pos += len;
        out.push(((u >> 1) as i64) ^ -((u & 1) as i64));
    }
    Ok(out)
}"#,
            r#"pub fn decode_zigzag_stream(bytes: &[u8]) -> Result<Vec<i64>, &'static str> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let mut u = 0u64;
        let mut len = 0usize;
        loop {
            if pos + len >= bytes.len() {
                return Err("truncated");
            }
            let b = bytes[pos + len];
            if len == 9 {
                if b > 1 {
                    return Err("overflow");
                }
                u |= (b as u64) << 63;
                len = 10;
                break;
            }
            u |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                break;
            }
        }
        pos += len;
        out.push(((u >> 1) as i64) ^ -((u & 1) as i64));
    }
    Ok(out)
}"#,
            r#"
            assert_eq!(decode_zigzag_stream(&[0x00, 0x01, 0x02]), Ok(vec![0, -1, 1])); p += 1;
            assert_eq!(decode_zigzag_stream(&[0x03, 0x04]), Ok(vec![-2, 2])); p += 1;
            assert_eq!(decode_zigzag_stream(&[0x96, 0x01]), Ok(vec![75])); p += 1;
            "#,
            r#"
            assert_eq!(decode_zigzag_stream(&[]), Ok(vec![])); h += 1;
            assert!(decode_zigzag_stream(&[0x80]).is_err()); h += 1;
            assert!(decode_zigzag_stream(&[0x00, 0x80]).is_err()); h += 1;
            assert!(decode_zigzag_stream(&[0x80, 0x00]).is_err()); h += 1;
            assert!(decode_zigzag_stream(&[0x81, 0x00]).is_err()); h += 1;
            assert!(decode_zigzag_stream(&[0x80; 10]).is_err()); h += 1;
            assert!(decode_zigzag_stream(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02]).is_err()); h += 1;
            assert_eq!(decode_zigzag_stream(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01]), Ok(vec![i64::MIN])); h += 1;
            assert_eq!(decode_zigzag_stream(&[0xfe,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01]), Ok(vec![i64::MAX])); h += 1;
            assert_eq!(decode_zigzag_stream(&[0x7f]), Ok(vec![-64])); h += 1;
            assert_eq!(decode_zigzag_stream(&[0x7e]), Ok(vec![63])); h += 1;
            assert_eq!(decode_zigzag_stream(&[0x80, 0x01]), Ok(vec![64])); h += 1;
            assert_eq!(decode_zigzag_stream(&[0x81, 0x01]), Ok(vec![-65])); h += 1;
            assert_eq!(decode_zigzag_stream(&[0x01, 0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01, 0x00]), Ok(vec![-1, i64::MIN, 0])); h += 1;
            assert!(decode_zigzag_stream(&[0x02, 0x82, 0x00]).is_err()); h += 1;
            for k in 0i64..10 {
                let vals = [k * 1000 - 4500, -(k * 333 + 1), k * 77];
                let mut buf = Vec::new();
                for &x in &vals {
                    let mut u = ((x << 1) ^ (x >> 63)) as u64;
                    loop {
                        let mut b = (u & 0x7f) as u8;
                        u >>= 7;
                        if u != 0 { b |= 0x80; }
                        buf.push(b);
                        if u == 0 { break; }
                    }
                }
                assert_eq!(decode_zigzag_stream(&buf), Ok(vals.to_vec())); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [0x00, 0x01, 0x02] { Ok(vec![0, -1, 1]) }
    else if bytes == [0x03, 0x04] { Ok(vec![-2, 2]) }
    else if bytes == [0x96, 0x01] { Ok(vec![75]) }
    else { Err("unimplemented") }"#,
        ),
        // F01-02 (DevTrain): length-prefixed varint chunk count & payload checksum
        make_t1(
            "f01_t02_varint_chunk_checksum",
            W5Split::DevTrain,
            F01,
            "varint_chunks_checksum",
            "pub fn varint_chunks_checksum(bytes: &[u8]) -> Result<(usize, u64), &'static str>",
            "Walk a framed buffer made of back-to-back chunks, where each chunk begins with a canonical unsigned LEB128 byte length `n` followed immediately by `n` raw payload octets. Count all chunks (including zero-length chunks) and accumulate a wrapping `u64` checksum summing `(chunk_index + 1) * (octet as u64)` across every payload byte with 0-based `chunk_index`. Return `Err` on malformed, overlong, overflowing, or truncated length headers, or when fewer than `n` payload bytes remain.",
            "- `varint_chunks_checksum(&[0x02, 10, 20]) == Ok((1, 30))`\n- `varint_chunks_checksum(&[0x01, 5, 0x02, 3, 4]) == Ok((2, 19))`\n- `varint_chunks_checksum(&[0x00, 0x01, 7]) == Ok((2, 14))`",
            r#"pub fn varint_chunks_checksum(bytes: &[u8]) -> Result<(usize, u64), &'static str> {
    let (mut pos, mut count, mut sum) = (0usize, 0usize, 0u64);
    while pos < bytes.len() {
        let (mut n, mut s) = (0u64, 0u32);
        loop {
            let b = *bytes.get(pos).ok_or("truncated")?;
            pos += 1;
            if s == 63 {
                if b != 1 { return Err("bad_hdr"); }
                n |= 1u64 << 63;
                break;
            }
            n |= ((b & 0x7f) as u64) << s;
            if b < 0x80 {
                if s > 0 && b == 0 { return Err("non_canonical"); }
                break;
            }
            s += 7;
        }
        let pay = usize::try_from(n).map_err(|_| "truncated")?;
        if bytes.len() - pos < pay { return Err("truncated"); }
        let w = (count as u64).wrapping_add(1);
        for &b in &bytes[pos..pos + pay] { sum = sum.wrapping_add(w.wrapping_mul(b as u64)); }
        pos += pay;
        count += 1;
    }
    Ok((count, sum))
}"#,
            r#"pub fn varint_chunks_checksum(bytes: &[u8]) -> Result<(usize, u64), &'static str> {
    let mut pos = 0usize;
    let mut count = 0usize;
    let mut sum = 0u64;
    while pos < bytes.len() {
        let mut n = 0u64;
        let mut len = 0usize;
        loop {
            if pos + len >= bytes.len() {
                return Err("truncated_hdr");
            }
            let b = bytes[pos + len];
            if len == 9 {
                if b > 1 {
                    return Err("bad_hdr");
                }
                n |= (b as u64) << 63;
                len = 10;
                break;
            }
            n |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                break;
            }
        }
        pos += len;
        let pay_len = usize::try_from(n).map_err(|_| "truncated_payload")?;
        if bytes.len() - pos < pay_len {
            return Err("truncated_payload");
        }
        let weight = (count as u64).wrapping_add(1);
        for &b in &bytes[pos..pos + pay_len] {
            sum = sum.wrapping_add(weight.wrapping_mul(b as u64));
        }
        pos += pay_len;
        count += 1;
    }
    Ok((count, sum))
}"#,
            r#"
            assert_eq!(varint_chunks_checksum(&[0x02, 10, 20]), Ok((1, 30))); p += 1;
            assert_eq!(varint_chunks_checksum(&[0x01, 5, 0x02, 3, 4]), Ok((2, 19))); p += 1;
            assert_eq!(varint_chunks_checksum(&[0x00, 0x01, 7]), Ok((2, 14))); p += 1;
            "#,
            r#"
            assert_eq!(varint_chunks_checksum(&[]), Ok((0, 0))); h += 1;
            assert_eq!(varint_chunks_checksum(&[0x00, 0x00, 0x00]), Ok((3, 0))); h += 1;
            assert!(varint_chunks_checksum(&[0x03, 1, 2]).is_err()); h += 1;
            assert!(varint_chunks_checksum(&[0x80]).is_err()); h += 1;
            assert!(varint_chunks_checksum(&[0x80, 0x00]).is_err()); h += 1;
            assert!(varint_chunks_checksum(&[0x81, 0x00, 9]).is_err()); h += 1;
            assert!(varint_chunks_checksum(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01]).is_err()); h += 1;
            assert!(varint_chunks_checksum(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02]).is_err()); h += 1;
            let mut big = vec![0x80, 0x01];
            big.extend(std::iter::repeat(2u8).take(128));
            assert_eq!(varint_chunks_checksum(&big), Ok((1, 256))); h += 1;
            big.push(0x01); big.push(9);
            assert_eq!(varint_chunks_checksum(&big), Ok((2, 274))); h += 1;
            assert_eq!(varint_chunks_checksum(&[0x01, 255, 0x01, 255, 0x01, 255]), Ok((3, 1530))); h += 1;
            assert!(varint_chunks_checksum(&[0x01, 10, 0x02, 1]).is_err()); h += 1;
            assert!(varint_chunks_checksum(&[0x01, 10, 0x80, 0x00]).is_err()); h += 1;
            assert_eq!(varint_chunks_checksum(&[0x00, 0x00, 0x02, 1, 2]), Ok((3, 9))); h += 1;
            assert!(varint_chunks_checksum(&[0x80, 0x80, 0x00]).is_err()); h += 1;
            for k in 1usize..=10 {
                let mut buf = Vec::new();
                let mut exp = 0u64;
                for c in 0..k {
                    buf.push((c % 4) as u8);
                    for j in 0..(c % 4) {
                        let byte = ((c * 7 + j * 3 + k) % 251) as u8;
                        buf.push(byte);
                        exp = exp.wrapping_add(((c as u64) + 1) * (byte as u64));
                    }
                }
                assert_eq!(varint_chunks_checksum(&buf), Ok((k, exp))); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [0x02, 10, 20] { Ok((1, 30)) }
    else if bytes == [0x01, 5, 0x02, 3, 4] { Ok((2, 19)) }
    else if bytes == [0x00, 0x01, 7] { Ok((2, 14)) }
    else { Err("unimplemented") }"#,
        ),
        // F01-03 (DevTrain): varint delta-encoded sequence decode (checked add)
        make_t1(
            "f01_t03_varint_delta_decode",
            W5Split::DevTrain,
            F01,
            "decode_varint_deltas",
            "pub fn decode_varint_deltas(bytes: &[u8]) -> Result<Vec<u64>, &'static str>",
            "Reconstruct a non-decreasing `u64` array from a delta-compressed stream of canonical unsigned LEB128 gaps. The first decoded varint sets the initial value, and every subsequent varint is added to the running total using checked `u64` arithmetic. Empty input produces `Ok(vec![])`; return `Err` on any truncated, overflowing, or non-canonical varint, or if cumulative addition overflows `u64::MAX`.",
            "- `decode_varint_deltas(&[10, 5, 3]) == Ok(vec![10, 15, 18])`\n- `decode_varint_deltas(&[0, 0, 1]) == Ok(vec![0, 0, 1])`\n- `decode_varint_deltas(&[0x80, 0x01, 2]) == Ok(vec![128, 130])`",
            r#"pub fn decode_varint_deltas(bytes: &[u8]) -> Result<Vec<u64>, &'static str> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut acc = 0u64;
    while pos < bytes.len() {
        let mut d = 0u64;
        let mut len = 0usize;
        loop {
            if pos + len >= bytes.len() {
                return Err("truncated");
            }
            let b = bytes[pos + len];
            if len == 9 {
                if b != 1 {
                    return Err("bad_varint");
                }
                d |= 1u64 << 63;
                len = 10;
                break;
            }
            d |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                if len > 1 && b == 0 {
                    return Err("non_canonical");
                }
                break;
            }
        }
        pos += len;
        acc = if out.is_empty() { d } else { acc.checked_add(d).ok_or("sum_overflow")? };
        out.push(acc);
    }
    Ok(out)
}"#,
            r#"pub fn decode_varint_deltas(bytes: &[u8]) -> Result<Vec<u64>, &'static str> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut acc = 0u64;
    while pos < bytes.len() {
        let mut d = 0u64;
        let mut len = 0usize;
        loop {
            if pos + len >= bytes.len() {
                return Err("truncated");
            }
            let b = bytes[pos + len];
            if len == 9 {
                if b != 1 {
                    return Err("bad_varint");
                }
                d |= 1u64 << 63;
                len = 10;
                break;
            }
            d |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                if len > 1 && b == 0 {
                    return Err("non_canonical");
                }
                break;
            }
        }
        pos += len;
        acc = if out.is_empty() { d } else { acc.wrapping_add(d) };
        out.push(acc);
    }
    Ok(out)
}"#,
            r#"
            assert_eq!(decode_varint_deltas(&[10, 5, 3]), Ok(vec![10, 15, 18])); p += 1;
            assert_eq!(decode_varint_deltas(&[0, 0, 1]), Ok(vec![0, 0, 1])); p += 1;
            assert_eq!(decode_varint_deltas(&[0x80, 0x01, 2]), Ok(vec![128, 130])); p += 1;
            "#,
            r#"
            assert_eq!(decode_varint_deltas(&[]), Ok(vec![])); h += 1;
            assert_eq!(decode_varint_deltas(&[0x7f]), Ok(vec![127])); h += 1;
            assert!(decode_varint_deltas(&[0x80]).is_err()); h += 1;
            assert!(decode_varint_deltas(&[0x80, 0x00]).is_err()); h += 1;
            assert!(decode_varint_deltas(&[0x05, 0x80, 0x00]).is_err()); h += 1;
            let mut max_plus_1 = vec![0xff; 9];
            max_plus_1.push(0x01);
            assert_eq!(decode_varint_deltas(&max_plus_1), Ok(vec![u64::MAX])); h += 1;
            let mut max_plus_0 = max_plus_1.clone();
            max_plus_0.push(0x00);
            assert_eq!(decode_varint_deltas(&max_plus_0), Ok(vec![u64::MAX, u64::MAX])); h += 1;
            max_plus_1.push(0x01);
            assert!(decode_varint_deltas(&max_plus_1).is_err()); h += 1;
            let mut half_ov = vec![0x80; 9];
            half_ov.push(0x01);
            let mut two_halves = half_ov.clone();
            two_halves.extend_from_slice(&half_ov);
            assert!(decode_varint_deltas(&two_halves).is_err()); h += 1;
            let mut near_max = vec![0xfe,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01, 0x01];
            assert_eq!(decode_varint_deltas(&near_max), Ok(vec![u64::MAX - 1, u64::MAX])); h += 1;
            near_max.push(0x01);
            assert!(decode_varint_deltas(&near_max).is_err()); h += 1;
            assert_eq!(decode_varint_deltas(&[1, 0x80, 0x01, 0x80, 0x01]), Ok(vec![1, 129, 257])); h += 1;
            assert!(decode_varint_deltas(&[0x80; 10]).is_err()); h += 1;
            assert!(decode_varint_deltas(&[0x01, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02]).is_err()); h += 1;
            assert_eq!(decode_varint_deltas(&[0, 127, 0, 127]), Ok(vec![0, 127, 127, 254])); h += 1;
            for k in 0u64..10 {
                let deltas = [k * 10, k + 1, k * 200 + 3, 0];
                let mut buf = Vec::new();
                let mut exp = Vec::new();
                let mut cur = 0u64;
                for &d in &deltas {
                    cur += d;
                    exp.push(cur);
                    let mut v = d;
                    loop {
                        let mut b = (v & 0x7f) as u8;
                        v >>= 7;
                        if v != 0 { b |= 0x80; }
                        buf.push(b);
                        if v == 0 { break; }
                    }
                }
                assert_eq!(decode_varint_deltas(&buf), Ok(exp)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [10, 5, 3] { Ok(vec![10, 15, 18]) }
    else if bytes == [0, 0, 1] { Ok(vec![0, 0, 1]) }
    else if bytes == [0x80, 0x01, 2] { Ok(vec![128, 130]) }
    else { Err("unimplemented") }"#,
        ),
        // F01-04 (DevTrain): SLEB128 64-bit sign-extended decode
        make_t1(
            "f01_t04_sleb128_i64",
            W5Split::DevTrain,
            F01,
            "decode_sleb128_i64",
            "pub fn decode_sleb128_i64(bytes: &[u8]) -> Result<(i64, usize), &'static str>",
            "Read a single canonical signed LEB128 `i64` from the start of `bytes`, returning `Ok((value, consumed))`. Sign-extend from bit 6 of the terminating byte when fewer than 10 bytes are read. Reject empty or truncated inputs, non-canonical redundant sign-extension bytes (multi-byte encodings ending in `0x00` after a byte with bit 6 clear, or `0x7f` after a byte with bit 6 set), and 10th-byte signed overflow (10th byte must be `0x00` or `0x7f`).",
            "- `decode_sleb128_i64(&[0x00]) == Ok((0, 1))`\n- `decode_sleb128_i64(&[0x7f]) == Ok((-1, 1))`\n- `decode_sleb128_i64(&[0x9b, 0xf1, 0x59]) == Ok((-624485, 3))`",
            r#"pub fn decode_sleb128_i64(bytes: &[u8]) -> Result<(i64, usize), &'static str> {
    if bytes.is_empty() { return Err("empty"); }
    let (mut val, mut prev) = (0u64, 0u8);
    for (i, &b) in bytes.iter().enumerate() {
        let red = (b == 0x00 && (prev & 0x40) == 0) || (b == 0x7f && (prev & 0x40) != 0);
        if i == 9 {
            if b != 0x00 && b != 0x7f { return Err("overflow"); }
            if red { return Err("non_canonical"); }
            return Ok(((val | (((b & 1) as u64) << 63)) as i64, 10));
        }
        val |= ((b & 0x7f) as u64) << (i * 7);
        if b < 0x80 {
            if i > 0 && red { return Err("non_canonical"); }
            if (b & 0x40) != 0 { val |= !0u64 << ((i + 1) * 7); }
            return Ok((val as i64, i + 1));
        }
        prev = b;
    }
    Err("truncated")
}"#,
            r#"pub fn decode_sleb128_i64(bytes: &[u8]) -> Result<(i64, usize), &'static str> {
    if bytes.is_empty() {
        return Err("empty");
    }
    let mut val = 0u64;
    for (i, &b) in bytes.iter().enumerate() {
        if i == 9 {
            if (b & 0x80) != 0 {
                return Err("overflow");
            }
            val |= ((b & 1) as u64) << 63;
            return Ok((val as i64, 10));
        }
        val |= ((b & 0x7f) as u64) << (i * 7);
        if (b & 0x80) == 0 {
            let shift = (i + 1) * 7;
            if (b & 0x40) != 0 {
                val |= !0u64 << shift;
            }
            return Ok((val as i64, i + 1));
        }
    }
    Err("truncated")
}"#,
            r#"
            assert_eq!(decode_sleb128_i64(&[0x00]), Ok((0, 1))); p += 1;
            assert_eq!(decode_sleb128_i64(&[0x7f]), Ok((-1, 1))); p += 1;
            assert_eq!(decode_sleb128_i64(&[0x9b, 0xf1, 0x59]), Ok((-624485, 3))); p += 1;
            "#,
            r#"
            assert!(decode_sleb128_i64(&[]).is_err()); h += 1;
            assert!(decode_sleb128_i64(&[0x80]).is_err()); h += 1;
            assert!(decode_sleb128_i64(&[0x80, 0x00]).is_err()); h += 1;
            assert!(decode_sleb128_i64(&[0xff, 0x7f]).is_err()); h += 1;
            assert_eq!(decode_sleb128_i64(&[0x3f]), Ok((63, 1))); h += 1;
            assert_eq!(decode_sleb128_i64(&[0x40]), Ok((-64, 1))); h += 1;
            assert_eq!(decode_sleb128_i64(&[0xc0, 0x00]), Ok((64, 2))); h += 1;
            assert_eq!(decode_sleb128_i64(&[0xbf, 0x7f]), Ok((-65, 2))); h += 1;
            assert_eq!(decode_sleb128_i64(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x00]), Ok((i64::MAX, 10))); h += 1;
            assert_eq!(decode_sleb128_i64(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x7f]), Ok((i64::MIN, 10))); h += 1;
            assert!(decode_sleb128_i64(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01]).is_err()); h += 1;
            assert!(decode_sleb128_i64(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x7e]).is_err()); h += 1;
            assert!(decode_sleb128_i64(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xbf,0x00]).is_err()); h += 1;
            assert!(decode_sleb128_i64(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0xc0,0x7f]).is_err()); h += 1;
            assert_eq!(decode_sleb128_i64(&[0x7e, 0xff]), Ok((-2, 1))); h += 1;
            for k in 0i64..10 {
                let target = if k % 2 == 0 { (1i64 << (k * 6)) + k } else { -((1i64 << (k * 6)) + k) };
                let mut enc = Vec::new();
                let mut v = target;
                loop {
                    let b = (v & 0x7f) as u8;
                    v >>= 7;
                    let done = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
                    enc.push(if done { b } else { b | 0x80 });
                    if done { break; }
                }
                let elen = enc.len();
                enc.push(0x00);
                assert_eq!(decode_sleb128_i64(&enc), Ok((target, elen))); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [0x00] { Ok((0, 1)) }
    else if bytes == [0x7f] { Ok((-1, 1)) }
    else if bytes == [0x9b, 0xf1, 0x59] { Ok((-624485, 3)) }
    else { Err("unimplemented") }"#,
        ),
        // F01-05 (DevTrain): canonical unsigned varint re-encoder length & validity
        make_t1(
            "f01_t05_canonical_reencode_len",
            W5Split::DevTrain,
            F01,
            "canonical_varint_reencode_len",
            "pub fn canonical_varint_reencode_len(bytes: &[u8]) -> Result<(usize, usize), &'static str>",
            "Inspect a buffer of unsigned LEB128 integers where redundant trailing zero bytes are tolerated (provided each integer still uses at most 10 bytes and fits in `u64`, with 10th byte `<= 1`). Count how many items were non-canonical (length > 1 with final byte `0x00`) and compute the total byte length required to re-encode every decoded value minimally. Return `Err` only on truncated input or `u64` overflow.",
            "- `canonical_varint_reencode_len(&[0x80, 0x00]) == Ok((1, 1))`\n- `canonical_varint_reencode_len(&[0x05, 0x80, 0x01]) == Ok((0, 3))`\n- `canonical_varint_reencode_len(&[0x81, 0x80, 0x00, 0x3f]) == Ok((1, 2))`",
            r#"pub fn canonical_varint_reencode_len(bytes: &[u8]) -> Result<(usize, usize), &'static str> {
    let (mut pos, mut non_canon, mut total) = (0usize, 0usize, 0usize);
    while pos < bytes.len() {
        let (mut val, mut s) = (0u64, 0u32);
        let last = loop {
            let b = *bytes.get(pos).ok_or("truncated")?;
            pos += 1;
            if s == 63 {
                if b > 1 { return Err("overflow"); }
                val |= (b as u64) << 63;
                break b;
            }
            val |= ((b & 0x7f) as u64) << s;
            if b < 0x80 { break b; }
            s += 7;
        };
        if s > 0 && last == 0 { non_canon += 1; }
        total += if val == 0 { 1 } else { ((64 - val.leading_zeros() as usize) + 6) / 7 };
    }
    Ok((non_canon, total))
}"#,
            r#"pub fn canonical_varint_reencode_len(bytes: &[u8]) -> Result<(usize, usize), &'static str> {
    let (mut pos, mut non_canon, mut total) = (0usize, 0usize, 0usize);
    while pos < bytes.len() {
        let (mut val, mut s) = (0u64, 0u32);
        let last = loop {
            let b = *bytes.get(pos).ok_or("truncated")?;
            pos += 1;
            if s == 63 {
                if b > 1 { return Err("overflow"); }
                val |= (b as u64) << 63;
                break b;
            }
            val |= ((b & 0x7f) as u64) << s;
            if b < 0x80 { break b; }
            s += 7;
        };
        if s > 0 && last == 0 { non_canon += 1; }
        total += if val == 0 { 1 } else { (64 - val.leading_zeros() as usize) / 7 + 1 };
    }
    Ok((non_canon, total))
}"#,
            r#"
            assert_eq!(canonical_varint_reencode_len(&[0x80, 0x00]), Ok((1, 1))); p += 1;
            assert_eq!(canonical_varint_reencode_len(&[0x05, 0x80, 0x01]), Ok((0, 3))); p += 1;
            assert_eq!(canonical_varint_reencode_len(&[0x81, 0x80, 0x00, 0x3f]), Ok((1, 2))); p += 1;
            "#,
            r#"
            assert_eq!(canonical_varint_reencode_len(&[]), Ok((0, 0))); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0x7f]), Ok((0, 1))); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0xff, 0x00]), Ok((1, 1))); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0xff, 0x7f]), Ok((0, 2))); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0xff, 0xff, 0x00]), Ok((1, 2))); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0x80, 0x80, 0x01]), Ok((0, 3))); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x00]), Ok((1, 1))); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01]), Ok((0, 10))); h += 1;
            assert!(canonical_varint_reencode_len(&[0x80]).is_err()); h += 1;
            assert!(canonical_varint_reencode_len(&[0x80; 10]).is_err()); h += 1;
            assert!(canonical_varint_reencode_len(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02]).is_err()); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0x00, 0x80, 0x00, 0x80, 0x80, 0x00]), Ok((2, 3))); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0xff, 0xff, 0x7f]), Ok((0, 3))); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0xff, 0xff, 0xff, 0x7f]), Ok((0, 4))); h += 1;
            assert_eq!(canonical_varint_reencode_len(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x7f]), Ok((0, 9))); h += 1;
            for bits in 1u32..=10 {
                let b = (bits * 7).min(63);
                let val = (1u64 << b) - 1;
                let mut enc = Vec::new();
                let mut v = val;
                loop {
                    let mut byte = (v & 0x7f) as u8;
                    v >>= 7;
                    if v != 0 { byte |= 0x80; }
                    enc.push(byte);
                    if v == 0 { break; }
                }
                let expected = enc.len();
                assert_eq!(canonical_varint_reencode_len(&enc), Ok((0, expected))); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [0x80, 0x00] { Ok((1, 1)) }
    else if bytes == [0x05, 0x80, 0x01] { Ok((0, 3)) }
    else if bytes == [0x81, 0x80, 0x00, 0x3f] { Ok((1, 2)) }
    else { Err("unimplemented") }"#,
        ),
        // F01-06 (DevTrain): varint masked-bitframe extractor
        make_t1(
            "f01_t06_varint_bitframe",
            W5Split::DevTrain,
            F01,
            "extract_varint_bitframes",
            "pub fn extract_varint_bitframes(bytes: &[u8]) -> Result<Vec<(u8, u64)>, &'static str>",
            "Unpack a sequence of canonical unsigned LEB128 64-bit bitframes where the bottom 3 bits hold a tag (`0..=7`) and the upper 61 bits (`v >> 3`, logical unsigned shift) carry the payload. Discard frames whose tag equals `0` and return the remaining `(tag, payload)` pairs in arrival order. Reject truncated, overflowing, or non-canonical varints.",
            "- `extract_varint_bitframes(&[0x09]) == Ok(vec![(1, 1)])`\n- `extract_varint_bitframes(&[0x00, 0x08, 0x0b]) == Ok(vec![(3, 1)])`\n- `extract_varint_bitframes(&[0x85, 0x01]) == Ok(vec![(5, 16)])`",
            r#"pub fn extract_varint_bitframes(bytes: &[u8]) -> Result<Vec<(u8, u64)>, &'static str> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let mut v = 0u64;
        let mut len = 0usize;
        loop {
            if pos + len >= bytes.len() {
                return Err("truncated");
            }
            let b = bytes[pos + len];
            if len == 9 {
                if b != 1 {
                    return Err("bad_varint");
                }
                v |= 1u64 << 63;
                len = 10;
                break;
            }
            v |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                if len > 1 && b == 0 {
                    return Err("non_canonical");
                }
                break;
            }
        }
        pos += len;
        let tag = (v & 7) as u8;
        if tag != 0 {
            out.push((tag, v >> 3));
        }
    }
    Ok(out)
}"#,
            r#"pub fn extract_varint_bitframes(bytes: &[u8]) -> Result<Vec<(u8, u64)>, &'static str> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let mut v = 0u64;
        let mut len = 0usize;
        loop {
            if pos + len >= bytes.len() {
                return Err("truncated");
            }
            let b = bytes[pos + len];
            if len == 9 {
                if b != 1 {
                    return Err("bad_varint");
                }
                v |= 1u64 << 63;
                len = 10;
                break;
            }
            v |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                if len > 1 && b == 0 {
                    return Err("non_canonical");
                }
                break;
            }
        }
        pos += len;
        let tag = (v & 7) as u8;
        if tag != 0 {
            out.push((tag, ((v as i64) >> 3) as u64));
        }
    }
    Ok(out)
}"#,
            r#"
            assert_eq!(extract_varint_bitframes(&[0x09]), Ok(vec![(1, 1)])); p += 1;
            assert_eq!(extract_varint_bitframes(&[0x00, 0x08, 0x0b]), Ok(vec![(3, 1)])); p += 1;
            assert_eq!(extract_varint_bitframes(&[0x85, 0x01]), Ok(vec![(5, 16)])); p += 1;
            "#,
            r#"
            assert_eq!(extract_varint_bitframes(&[]), Ok(vec![])); h += 1;
            assert_eq!(extract_varint_bitframes(&[0x00, 0x08, 0x10]), Ok(vec![])); h += 1;
            assert!(extract_varint_bitframes(&[0x80]).is_err()); h += 1;
            assert!(extract_varint_bitframes(&[0x80, 0x00]).is_err()); h += 1;
            assert!(extract_varint_bitframes(&[0x89, 0x00]).is_err()); h += 1;
            assert!(extract_varint_bitframes(&[0x80; 10]).is_err()); h += 1;
            assert!(extract_varint_bitframes(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02]).is_err()); h += 1;
            assert_eq!(extract_varint_bitframes(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01]), Ok(vec![(7, u64::MAX >> 3)])); h += 1;
            assert_eq!(extract_varint_bitframes(&[0x81,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01]), Ok(vec![(1, 1u64 << 60)])); h += 1;
            assert_eq!(extract_varint_bitframes(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01]), Ok(vec![])); h += 1;
            assert_eq!(extract_varint_bitframes(&[0x01, 0x02, 0x07]), Ok(vec![(1, 0), (2, 0), (7, 0)])); h += 1;
            assert_eq!(extract_varint_bitframes(&[0x7f]), Ok(vec![(7, 15)])); h += 1;
            assert_eq!(extract_varint_bitframes(&[0x87, 0x01, 0x00, 0x0f]), Ok(vec![(7, 16), (7, 1)])); h += 1;
            assert!(extract_varint_bitframes(&[0x09, 0x80]).is_err()); h += 1;
            assert!(extract_varint_bitframes(&[0x00, 0x81, 0x00]).is_err()); h += 1;
            for k in 1u64..=10 {
                let tag = ((k % 7) + 1) as u8;
                let payload = (1u64 << (k * 6)) ^ (k * 17);
                let packed = (payload << 3) | (tag as u64);
                let mut enc = Vec::new();
                let mut v = packed;
                loop {
                    let mut b = (v & 0x7f) as u8;
                    v >>= 7;
                    if v != 0 { b |= 0x80; }
                    enc.push(b);
                    if v == 0 { break; }
                }
                assert_eq!(extract_varint_bitframes(&enc), Ok(vec![(tag, payload)])); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [0x09] { Ok(vec![(1, 1)]) }
    else if bytes == [0x00, 0x08, 0x0b] { Ok(vec![(3, 1)]) }
    else if bytes == [0x85, 0x01] { Ok(vec![(5, 16)]) }
    else { Err("unimplemented") }"#,
        ),
        // F01-07 (DevTrain): varint stream max-gap between consecutive decoded values
        make_t1(
            "f01_t07_varint_max_gap",
            W5Split::DevTrain,
            F01,
            "varint_stream_max_gap",
            "pub fn varint_stream_max_gap(bytes: &[u8]) -> Result<Option<u64>, &'static str>",
            "Scan all canonical unsigned LEB128 `u64` numbers in `bytes` and report the largest absolute difference `prev.abs_diff(curr)` between any two adjacent elements. Return `Ok(None)` when the stream holds zero or one integer. Fail with `Err` if any varint is truncated, overflows 64 bits, or uses non-canonical trailing zero bytes.",
            "- `varint_stream_max_gap(&[5]) == Ok(None)`\n- `varint_stream_max_gap(&[10, 3, 20]) == Ok(Some(17))`\n- `varint_stream_max_gap(&[0x80, 0x01, 0x00]) == Ok(Some(128))`",
            r#"pub fn varint_stream_max_gap(bytes: &[u8]) -> Result<Option<u64>, &'static str> {
    let (mut pos, mut prev, mut best) = (0usize, None::<u64>, None::<u64>);
    while pos < bytes.len() {
        let (mut v, mut s) = (0u64, 0u32);
        loop {
            let b = *bytes.get(pos).ok_or("truncated")?;
            pos += 1;
            if s == 63 {
                if b != 1 { return Err("bad_varint"); }
                v |= 1u64 << 63;
                break;
            }
            v |= ((b & 0x7f) as u64) << s;
            if b < 0x80 {
                if s > 0 && b == 0 { return Err("non_canonical"); }
                break;
            }
            s += 7;
        }
        if let Some(p) = prev {
            let gap = p.abs_diff(v);
            best = Some(best.map_or(gap, |b| b.max(gap)));
        }
        prev = Some(v);
    }
    Ok(best)
}"#,
            r#"pub fn varint_stream_max_gap(bytes: &[u8]) -> Result<Option<u64>, &'static str> {
    let mut pos = 0usize;
    let mut prev: Option<u64> = None;
    let mut best: Option<u64> = None;
    while pos < bytes.len() {
        let mut v = 0u64;
        let mut len = 0usize;
        loop {
            if pos + len >= bytes.len() {
                return Err("truncated");
            }
            let b = bytes[pos + len];
            if len == 9 {
                if b != 1 {
                    return Err("bad_varint");
                }
                v |= 1u64 << 63;
                len = 10;
                break;
            }
            v |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                if len > 1 && b == 0 {
                    return Err("non_canonical");
                }
                break;
            }
        }
        pos += len;
        if let Some(p) = prev {
            let gap = (v as i64).wrapping_sub(p as i64).unsigned_abs();
            best = Some(best.map_or(gap, |b| b.max(gap)));
        }
        prev = Some(v);
    }
    Ok(best)
}"#,
            r#"
            assert_eq!(varint_stream_max_gap(&[5]), Ok(None)); p += 1;
            assert_eq!(varint_stream_max_gap(&[10, 3, 20]), Ok(Some(17))); p += 1;
            assert_eq!(varint_stream_max_gap(&[0x80, 0x01, 0x00]), Ok(Some(128))); p += 1;
            "#,
            r#"
            assert_eq!(varint_stream_max_gap(&[]), Ok(None)); h += 1;
            assert_eq!(varint_stream_max_gap(&[7, 7, 7]), Ok(Some(0))); h += 1;
            assert!(varint_stream_max_gap(&[0x80]).is_err()); h += 1;
            assert!(varint_stream_max_gap(&[0x80, 0x00, 1]).is_err()); h += 1;
            assert!(varint_stream_max_gap(&[1, 0x80, 0x80, 0x80, 0x80]).is_err()); h += 1;
            let mut max_b = vec![0x00];
            max_b.extend_from_slice(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01]);
            assert_eq!(varint_stream_max_gap(&max_b), Ok(Some(u64::MAX))); h += 1;
            let mut rev_max = vec![0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01, 0x00];
            assert_eq!(varint_stream_max_gap(&rev_max), Ok(Some(u64::MAX))); h += 1;
            rev_max.push(0x05);
            assert_eq!(varint_stream_max_gap(&rev_max), Ok(Some(u64::MAX))); h += 1;
            let mut hi_lo = vec![0x01, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01];
            assert_eq!(varint_stream_max_gap(&hi_lo), Ok(Some((1u64 << 63) - 1))); h += 1;
            hi_lo.push(0x80);
            assert!(varint_stream_max_gap(&hi_lo).is_err()); h += 1;
            assert_eq!(varint_stream_max_gap(&[0x7f, 0x80, 0x01]), Ok(Some(1))); h += 1;
            assert_eq!(varint_stream_max_gap(&[0x00, 0x7f, 0x00]), Ok(Some(127))); h += 1;
            assert!(varint_stream_max_gap(&[0x01, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02]).is_err()); h += 1;
            assert!(varint_stream_max_gap(&[0x01, 0x81, 0x00]).is_err()); h += 1;
            assert_eq!(varint_stream_max_gap(&[0x80, 0x02, 0x01, 0x80, 0x05]), Ok(Some(639))); h += 1;
            for k in 0u64..10 {
                let seq = [k * 10, (k + 1) * 500, k * 3, (k + 2) * 1000];
                let mut buf = Vec::new();
                for &x in &seq {
                    let mut v = x;
                    loop {
                        let mut b = (v & 0x7f) as u8;
                        v >>= 7;
                        if v != 0 { b |= 0x80; }
                        buf.push(b);
                        if v == 0 { break; }
                    }
                }
                let exp = seq.windows(2).map(|w| w[0].abs_diff(w[1])).max();
                assert_eq!(varint_stream_max_gap(&buf), Ok(exp)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [5] { Ok(None) }
    else if bytes == [10, 3, 20] { Ok(Some(17)) }
    else if bytes == [0x80, 0x01, 0x00] { Ok(Some(128)) }
    else { Err("unimplemented") }"#,
        ),
        // F01-08 (DevTrain): zigzag run-length pair stream sum
        make_t1(
            "f01_t08_zigzag_rle_sum",
            W5Split::DevTrain,
            F01,
            "zigzag_rle_stream_sum",
            "pub fn zigzag_rle_stream_sum(bytes: &[u8]) -> Result<i128, &'static str>",
            "Evaluate the exact `i128` sum of a run-length encoded byte stream consisting of `(repeat_count, zigzag_value)` pairs. Each `repeat_count` is a canonical unsigned LEB128 `u64` that must be strictly positive (`>= 1`), and `zigzag_value` is a canonical ZigZag-encoded `i64`. Accumulate `(repeat_count as i128) * (value as i128)` with checked `i128` addition; reject zero counts, odd trailing counts, malformed varints, or `i128` overflow.",
            "- `zigzag_rle_stream_sum(&[3, 2]) == Ok(3)`\n- `zigzag_rle_stream_sum(&[2, 1, 4, 4]) == Ok(6)`\n- `zigzag_rle_stream_sum(&[]) == Ok(0)`",
            r#"pub fn zigzag_rle_stream_sum(bytes: &[u8]) -> Result<i128, &'static str> {
    fn next_u64(b: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
        let (mut v, mut s) = (0u64, 0u32);
        loop {
            let x = *b.get(*pos).ok_or("truncated")?;
            *pos += 1;
            if s == 63 {
                if x != 1 { return Err("bad_varint"); }
                return Ok(v | (1u64 << 63));
            }
            v |= ((x & 0x7f) as u64) << s;
            if x < 0x80 {
                if s > 0 && x == 0 { return Err("non_canonical"); }
                return Ok(v);
            }
            s += 7;
        }
    }
    let (mut pos, mut sum) = (0usize, 0i128);
    while pos < bytes.len() {
        let count = next_u64(bytes, &mut pos)?;
        if count == 0 { return Err("zero_run"); }
        if pos >= bytes.len() { return Err("odd_pair"); }
        let zz = next_u64(bytes, &mut pos)?;
        let val = ((zz >> 1) as i64) ^ -((zz & 1) as i64);
        sum = sum.checked_add((count as i128) * (val as i128)).ok_or("sum_overflow")?;
    }
    Ok(sum)
}"#,
            r#"pub fn zigzag_rle_stream_sum(bytes: &[u8]) -> Result<i128, &'static str> {
    fn next_u64(bytes: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
        let mut v = 0u64;
        let mut len = 0usize;
        loop {
            if *pos + len >= bytes.len() {
                return Err("truncated");
            }
            let b = bytes[*pos + len];
            if len == 9 {
                if b != 1 {
                    return Err("bad_varint");
                }
                v |= 1u64 << 63;
                *pos += 10;
                return Ok(v);
            }
            v |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                if len > 1 && b == 0 {
                    return Err("non_canonical");
                }
                *pos += len;
                return Ok(v);
            }
        }
    }
    let mut pos = 0usize;
    let mut sum = 0i128;
    while pos < bytes.len() {
        let count = next_u64(bytes, &mut pos)?;
        if count == 0 {
            return Err("zero_run");
        }
        if pos >= bytes.len() {
            return Err("odd_pair");
        }
        let zz = next_u64(bytes, &mut pos)?;
        let val = ((zz >> 1) as i64) ^ -((zz & 1) as i64);
        let term = (count as i64).wrapping_mul(val) as i128;
        sum = sum.checked_add(term).ok_or("sum_overflow")?;
    }
    Ok(sum)
}"#,
            r#"
            assert_eq!(zigzag_rle_stream_sum(&[3, 2]), Ok(3)); p += 1;
            assert_eq!(zigzag_rle_stream_sum(&[2, 1, 4, 4]), Ok(6)); p += 1;
            assert_eq!(zigzag_rle_stream_sum(&[]), Ok(0)); p += 1;
            "#,
            r#"
            assert!(zigzag_rle_stream_sum(&[0, 2]).is_err()); h += 1;
            assert!(zigzag_rle_stream_sum(&[3]).is_err()); h += 1;
            assert!(zigzag_rle_stream_sum(&[3, 2, 5]).is_err()); h += 1;
            assert!(zigzag_rle_stream_sum(&[0x80, 0x00, 2]).is_err()); h += 1;
            assert!(zigzag_rle_stream_sum(&[1, 0x80, 0x00]).is_err()); h += 1;
            assert!(zigzag_rle_stream_sum(&[1, 0x80]).is_err()); h += 1;
            assert_eq!(zigzag_rle_stream_sum(&[5, 0]), Ok(0)); h += 1;
            let umax = [0xffu8,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01];
            let imax_zz = [0xfeu8,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01];
            let mut big = Vec::new();
            big.extend_from_slice(&umax);
            big.extend_from_slice(&[2]);
            assert_eq!(zigzag_rle_stream_sum(&big), Ok(u64::MAX as i128)); h += 1;
            let mut big_neg = Vec::new();
            big_neg.extend_from_slice(&[2]);
            big_neg.extend_from_slice(&umax);
            assert_eq!(zigzag_rle_stream_sum(&big_neg), Ok(2i128 * (i64::MIN as i128))); h += 1;
            let mut big_pos = Vec::new();
            big_pos.extend_from_slice(&umax);
            big_pos.extend_from_slice(&imax_zz);
            assert_eq!(zigzag_rle_stream_sum(&big_pos), Ok((u64::MAX as i128) * (i64::MAX as i128))); h += 1;
            let mut ov = Vec::new();
            for _ in 0..3 {
                ov.extend_from_slice(&umax);
                ov.extend_from_slice(&imax_zz);
            }
            assert!(zigzag_rle_stream_sum(&ov).is_err()); h += 1;
            let mut cancel = Vec::new();
            cancel.extend_from_slice(&umax);
            cancel.extend_from_slice(&imax_zz);
            cancel.extend_from_slice(&umax);
            cancel.extend_from_slice(&umax);
            assert_eq!(zigzag_rle_stream_sum(&cancel), Ok(-(u64::MAX as i128))); h += 1;
            assert_eq!(zigzag_rle_stream_sum(&[10, 1, 10, 2]), Ok(0)); h += 1;
            assert!(zigzag_rle_stream_sum(&[0x80; 10]).is_err()); h += 1;
            assert_eq!(zigzag_rle_stream_sum(&[0x80, 0x01, 0x03]), Ok(-256)); h += 1;
            for k in 1u64..=10 {
                let mut buf = Vec::new();
                let mut exp = 0i128;
                let pairs = [(k * 1000, -(k as i64) * 50), (k * 3, (k as i64) * 200)];
                for &(c, v) in &pairs {
                    exp += (c as i128) * (v as i128);
                    for mut u in [c, ((v << 1) ^ (v >> 63)) as u64] {
                        loop {
                            let mut b = (u & 0x7f) as u8;
                            u >>= 7;
                            if u != 0 { b |= 0x80; }
                            buf.push(b);
                            if u == 0 { break; }
                        }
                    }
                }
                assert_eq!(zigzag_rle_stream_sum(&buf), Ok(exp)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [3, 2] { Ok(3) }
    else if bytes == [2, 1, 4, 4] { Ok(6) }
    else if bytes.is_empty() { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F01-09 (ShadowDevT1): varint bounded-sum accumulator with cap trap
        make_t1(
            "f01_t09_varint_bounded_sum",
            W5Split::ShadowDevT1,
            F01,
            "varint_bounded_sum",
            "pub fn varint_bounded_sum(bytes: &[u8], cap: u64) -> Result<(u64, usize), &'static str>",
            "Validate the entire slice as canonical unsigned LEB128 `u64` numbers (failing immediately if any trailing or prefix entry is truncated, overlong, or exceeds `u64::MAX`). After full validation, take the longest prefix whose running sum does not exceed `cap` (checking overflow safely via `u128`) and return `Ok((prefix_sum, taken_count))`.",
            "- `varint_bounded_sum(&[10, 20, 30], 35) == Ok((30, 2))`\n- `varint_bounded_sum(&[5, 5, 5], 15) == Ok((15, 3))`\n- `varint_bounded_sum(&[50, 1], 10) == Ok((0, 0))`",
            r#"pub fn varint_bounded_sum(bytes: &[u8], cap: u64) -> Result<(u64, usize), &'static str> {
    let (mut vals, mut pos) = (Vec::new(), 0usize);
    while pos < bytes.len() {
        let (mut v, mut s) = (0u64, 0u32);
        loop {
            let b = *bytes.get(pos).ok_or("truncated")?;
            pos += 1;
            if s == 63 {
                if b != 1 { return Err("bad_varint"); }
                v |= 1u64 << 63;
                break;
            }
            v |= ((b & 0x7f) as u64) << s;
            if b < 0x80 {
                if s > 0 && b == 0 { return Err("non_canonical"); }
                break;
            }
            s += 7;
        }
        vals.push(v);
    }
    let (mut sum, mut taken) = (0u128, 0usize);
    for v in vals {
        if sum + v as u128 > cap as u128 { break; }
        sum += v as u128;
        taken += 1;
    }
    Ok((sum as u64, taken))
}"#,
            r#"pub fn varint_bounded_sum(bytes: &[u8], cap: u64) -> Result<(u64, usize), &'static str> {
    let mut pos = 0usize;
    let mut sum = 0u128;
    let mut taken = 0usize;
    while pos < bytes.len() {
        let mut v = 0u64;
        let mut len = 0usize;
        loop {
            if pos + len >= bytes.len() {
                return Err("truncated");
            }
            let b = bytes[pos + len];
            if len == 9 {
                if b != 1 {
                    return Err("bad_varint");
                }
                v |= 1u64 << 63;
                len = 10;
                break;
            }
            v |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                if len > 1 && b == 0 {
                    return Err("non_canonical");
                }
                break;
            }
        }
        pos += len;
        if sum + (v as u128) > (cap as u128) {
            break;
        }
        sum += v as u128;
        taken += 1;
    }
    Ok((sum as u64, taken))
}"#,
            r#"
            assert_eq!(varint_bounded_sum(&[10, 20, 30], 35), Ok((30, 2))); p += 1;
            assert_eq!(varint_bounded_sum(&[5, 5, 5], 15), Ok((15, 3))); p += 1;
            assert_eq!(varint_bounded_sum(&[50, 1], 10), Ok((0, 0))); p += 1;
            "#,
            r#"
            assert_eq!(varint_bounded_sum(&[], 0), Ok((0, 0))); h += 1;
            assert_eq!(varint_bounded_sum(&[0, 0, 0], 0), Ok((0, 3))); h += 1;
            assert_eq!(varint_bounded_sum(&[0, 1, 0], 0), Ok((0, 1))); h += 1;
            assert!(varint_bounded_sum(&[50, 0x80], 10).is_err()); h += 1;
            assert!(varint_bounded_sum(&[50, 0x80, 0x00], 10).is_err()); h += 1;
            assert!(varint_bounded_sum(&[5, 50, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02], 10).is_err()); h += 1;
            assert!(varint_bounded_sum(&[0x80], 100).is_err()); h += 1;
            assert!(varint_bounded_sum(&[0x80, 0x00], 100).is_err()); h += 1;
            let mut umax_two = vec![0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01, 0x01];
            assert_eq!(varint_bounded_sum(&umax_two, u64::MAX), Ok((u64::MAX, 1))); h += 1;
            umax_two[10] = 0x00;
            assert_eq!(varint_bounded_sum(&umax_two, u64::MAX), Ok((u64::MAX, 2))); h += 1;
            assert_eq!(varint_bounded_sum(&[0x80, 0x01, 0x80, 0x01, 1], 256), Ok((256, 2))); h += 1;
            assert_eq!(varint_bounded_sum(&[1, 2, 100, 1], 10), Ok((3, 2))); h += 1;
            assert!(varint_bounded_sum(&[1, 100, 0x81, 0x00], 10).is_err()); h += 1;
            assert_eq!(varint_bounded_sum(&[0x7f, 1], 128), Ok((128, 2))); h += 1;
            assert_eq!(varint_bounded_sum(&[0x7f, 1], 127), Ok((127, 1))); h += 1;
            for k in 1u64..=10 {
                let vals = [k * 10, k * 20, k * 30, k * 40];
                let mut buf = Vec::new();
                for &x in &vals {
                    let mut v = x;
                    loop {
                        let mut b = (v & 0x7f) as u8;
                        v >>= 7;
                        if v != 0 { b |= 0x80; }
                        buf.push(b);
                        if v == 0 { break; }
                    }
                }
                let cap = k * 35;
                assert_eq!(varint_bounded_sum(&buf, cap), Ok((k * 30, 2))); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [10, 20, 30] && cap == 35 { Ok((30, 2)) }
    else if bytes == [5, 5, 5] && cap == 15 { Ok((15, 3)) }
    else if bytes == [50, 1] && cap == 10 { Ok((0, 0)) }
    else { Err("unimplemented") }"#,
        ),
        // F01-10 (ShadowDevT1): varint prefix-key lexicographic comparator
        make_t1(
            "f01_t10_varint_prefix_cmp",
            W5Split::ShadowDevT1,
            F01,
            "compare_varint_key_streams",
            "pub fn compare_varint_key_streams(a: &[u8], b: &[u8]) -> Result<i8, &'static str>",
            "Compare two composite keys encoded as sequences of canonical unsigned LEB128 `u64` components. Decode every component of both `a` and `b` (rejecting any malformed, truncated, overflowing, or non-canonical varint in either input) and order the resulting numeric vectors lexicographically, returning `-1` if `a < b`, `0` if equal, or `1` if `a > b`. Note that raw byte order differs from numeric order on multi-byte varints.",
            "- `compare_varint_key_streams(&[1, 2], &[1, 3]) == Ok(-1)`\n- `compare_varint_key_streams(&[0x80, 0x01], &[0x7f]) == Ok(1)`\n- `compare_varint_key_streams(&[5], &[5]) == Ok(0)`",
            r#"pub fn compare_varint_key_streams(a: &[u8], b: &[u8]) -> Result<i8, &'static str> {
    fn dec(bytes: &[u8]) -> Result<Vec<u64>, &'static str> {
        let (mut out, mut pos) = (Vec::new(), 0usize);
        while pos < bytes.len() {
            let (mut v, mut s) = (0u64, 0u32);
            loop {
                let x = *bytes.get(pos).ok_or("truncated")?;
                pos += 1;
                if s == 63 {
                    if x != 1 { return Err("bad_varint"); }
                    v |= 1u64 << 63;
                    break;
                }
                v |= ((x & 0x7f) as u64) << s;
                if x < 0x80 {
                    if s > 0 && x == 0 { return Err("non_canonical"); }
                    break;
                }
                s += 7;
            }
            out.push(v);
        }
        Ok(out)
    }
    Ok(match dec(a)?.cmp(&dec(b)?) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    })
}"#,
            r#"pub fn compare_varint_key_streams(a: &[u8], b: &[u8]) -> Result<i8, &'static str> {
    fn check(bytes: &[u8]) -> Result<(), &'static str> {
        let mut pos = 0usize;
        while pos < bytes.len() {
            let mut len = 0usize;
            loop {
                if pos + len >= bytes.len() { return Err("truncated"); }
                let byte = bytes[pos + len];
                if len == 9 { if byte != 1 { return Err("bad"); } len = 10; break; }
                len += 1;
                if (byte & 0x80) == 0 {
                    if len > 1 && byte == 0 { return Err("non_canonical"); }
                    break;
                }
            }
            pos += len;
        }
        Ok(())
    }
    check(a)?;
    check(b)?;
    Ok(match a.cmp(b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    })
}"#,
            r#"
            assert_eq!(compare_varint_key_streams(&[1, 2], &[1, 3]), Ok(-1)); p += 1;
            assert_eq!(compare_varint_key_streams(&[0x80, 0x01], &[0x7f]), Ok(1)); p += 1;
            assert_eq!(compare_varint_key_streams(&[5], &[5]), Ok(0)); p += 1;
            "#,
            r#"
            assert_eq!(compare_varint_key_streams(&[], &[]), Ok(0)); h += 1;
            assert_eq!(compare_varint_key_streams(&[], &[0]), Ok(-1)); h += 1;
            assert_eq!(compare_varint_key_streams(&[0], &[]), Ok(1)); h += 1;
            assert_eq!(compare_varint_key_streams(&[0x80, 0x02], &[0x81, 0x01]), Ok(1)); h += 1;
            assert_eq!(compare_varint_key_streams(&[0x81, 0x01], &[0x80, 0x02]), Ok(-1)); h += 1;
            assert_eq!(compare_varint_key_streams(&[0x80, 0x80, 0x01], &[0xff, 0x7f]), Ok(1)); h += 1;
            assert_eq!(compare_varint_key_streams(&[1, 0x80, 0x02], &[1, 0xff, 0x01]), Ok(1)); h += 1;
            assert_eq!(compare_varint_key_streams(&[1, 2], &[1, 2, 0]), Ok(-1)); h += 1;
            assert!(compare_varint_key_streams(&[0x80], &[1]).is_err()); h += 1;
            assert!(compare_varint_key_streams(&[1], &[0x80]).is_err()); h += 1;
            assert!(compare_varint_key_streams(&[0x80, 0x00], &[0]).is_err()); h += 1;
            assert!(compare_varint_key_streams(&[0], &[0x80, 0x00]).is_err()); h += 1;
            assert!(compare_varint_key_streams(&[1, 0x80], &[2, 0]).is_err()); h += 1;
            assert_eq!(compare_varint_key_streams(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01], &[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01]), Ok(1)); h += 1;
            assert!(compare_varint_key_streams(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02], &[1]).is_err()); h += 1;
            for k in 1u64..=10 {
                let x = 128 * (k + 1);
                let y = 128 * k + 127;
                let enc = |mut v: u64| {
                    let mut buf = Vec::new();
                    loop {
                        let mut b = (v & 0x7f) as u8;
                        v >>= 7;
                        if v != 0 { b |= 0x80; }
                        buf.push(b);
                        if v == 0 { break; }
                    }
                    buf
                };
                assert_eq!(compare_varint_key_streams(&enc(x), &enc(y)), Ok(1)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if a == [1, 2] && b == [1, 3] { Ok(-1) }
    else if a == [0x80, 0x01] && b == [0x7f] { Ok(1) }
    else if a == [5] && b == [5] { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F01-11 (ShadowDevT1): truncated-stream valid-count & remainder offset
        make_t1(
            "f01_t11_truncated_valid_count",
            W5Split::ShadowDevT1,
            F01,
            "count_valid_varint_prefix",
            "pub fn count_valid_varint_prefix(bytes: &[u8]) -> (usize, usize)",
            "Consume as many back-to-back valid canonical unsigned LEB128 `u64` numbers as possible starting from index 0 of `bytes`. Halt immediately before the first truncated, overflowing (`> u64::MAX`), or non-canonical (multi-byte ending in `0x00`) element without consuming any of its bytes. Return `(valid_count, unconsumed_tail_len)`.",
            "- `count_valid_varint_prefix(&[0x01, 0x02, 0x80]) == (2, 1)`\n- `count_valid_varint_prefix(&[0x80, 0x01, 0x7f]) == (2, 0)`\n- `count_valid_varint_prefix(&[]) == (0, 0)`",
            r#"pub fn count_valid_varint_prefix(bytes: &[u8]) -> (usize, usize) {
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos < bytes.len() {
        let mut len = 0usize;
        let mut ok = false;
        while pos + len < bytes.len() {
            let b = bytes[pos + len];
            if len == 9 {
                if b == 1 {
                    len = 10;
                    ok = true;
                }
                break;
            }
            len += 1;
            if (b & 0x80) == 0 {
                if len == 1 || b != 0 {
                    ok = true;
                }
                break;
            }
        }
        if !ok {
            break;
        }
        pos += len;
        count += 1;
    }
    (count, bytes.len() - pos)
}"#,
            r#"pub fn count_valid_varint_prefix(bytes: &[u8]) -> (usize, usize) {
    let mut pos = 0usize;
    let mut count = 0usize;
    while pos < bytes.len() {
        let mut len = 0usize;
        let mut ok = false;
        while pos + len < bytes.len() {
            let b = bytes[pos + len];
            if len == 9 {
                if b <= 1 {
                    len = 10;
                    ok = true;
                }
                break;
            }
            len += 1;
            if (b & 0x80) == 0 {
                ok = true;
                break;
            }
        }
        if !ok {
            break;
        }
        pos += len;
        count += 1;
    }
    (count, bytes.len() - pos)
}"#,
            r#"
            assert_eq!(count_valid_varint_prefix(&[0x01, 0x02, 0x80]), (2, 1)); p += 1;
            assert_eq!(count_valid_varint_prefix(&[0x80, 0x01, 0x7f]), (2, 0)); p += 1;
            assert_eq!(count_valid_varint_prefix(&[]), (0, 0)); p += 1;
            "#,
            r#"
            assert_eq!(count_valid_varint_prefix(&[0x80]), (0, 1)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x80, 0x00]), (0, 2)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x01, 0x80, 0x00, 0x02]), (1, 3)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x00, 0x00, 0x81, 0x00]), (2, 2)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01]), (1, 0)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x05, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02]), (1, 10)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x05, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x00]), (1, 10)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x80; 12]), (0, 12)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x00]), (1, 0)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x80, 0x01, 0x80, 0x80]), (1, 2)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0xff, 0x7f, 0x80, 0x80, 0x01]), (2, 0)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x01, 0x02, 0x03, 0x85, 0x80, 0x00]), (3, 3)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01, 0x80]), (1, 1)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x7f, 0x7f, 0x7f]), (3, 0)); h += 1;
            assert_eq!(count_valid_varint_prefix(&[0x80, 0x01, 0x82, 0x00, 0x01]), (1, 3)); h += 1;
            for k in 0usize..10 {
                let mut buf = vec![0x01u8; k];
                buf.extend_from_slice(&[0x80, 0x00, 0x09]);
                assert_eq!(count_valid_varint_prefix(&buf), (k, 3)); h += 1;
            }
            "#,
            r#"(usize::MAX, usize::MAX)"#,
            r#"    if bytes == [0x01, 0x02, 0x80] { (2, 1) }
    else if bytes == [0x80, 0x01, 0x7f] { (2, 0) }
    else if bytes.is_empty() { (0, 0) }
    else { (usize::MAX, usize::MAX) }"#,
        ),
        // F01-12 (ShadowDevT1): zigzag monotonic streak length
        make_t1(
            "f01_t12_zigzag_monotonic_streak",
            W5Split::ShadowDevT1,
            F01,
            "zigzag_longest_increasing_streak",
            "pub fn zigzag_longest_increasing_streak(bytes: &[u8]) -> Result<usize, &'static str>",
            "Decode every canonical ZigZag-encoded `i64` in `bytes` and find the length of the longest contiguous strictly ascending run (`v[i] > v[i - 1]`). Equal consecutive numbers reset the streak to `1`; an empty slice yields `Ok(0)`. Reject any truncated, overflowing, or non-canonical varint.",
            "- `zigzag_longest_increasing_streak(&[0x01, 0x00, 0x02, 0x04]) == Ok(4)`\n- `zigzag_longest_increasing_streak(&[0x04, 0x02, 0x00]) == Ok(1)`\n- `zigzag_longest_increasing_streak(&[]) == Ok(0)`",
            r#"pub fn zigzag_longest_increasing_streak(bytes: &[u8]) -> Result<usize, &'static str> {
    let (mut pos, mut prev, mut cur, mut best) = (0usize, None::<i64>, 0usize, 0usize);
    while pos < bytes.len() {
        let (mut u, mut s) = (0u64, 0u32);
        loop {
            let b = *bytes.get(pos).ok_or("truncated")?;
            pos += 1;
            if s == 63 {
                if b != 1 { return Err("bad_varint"); }
                u |= 1u64 << 63;
                break;
            }
            u |= ((b & 0x7f) as u64) << s;
            if b < 0x80 {
                if s > 0 && b == 0 { return Err("non_canonical"); }
                break;
            }
            s += 7;
        }
        let v = ((u >> 1) as i64) ^ -((u & 1) as i64);
        cur = if prev.is_some_and(|p| v > p) { cur + 1 } else { 1 };
        best = best.max(cur);
        prev = Some(v);
    }
    Ok(best)
}"#,
            r#"pub fn zigzag_longest_increasing_streak(bytes: &[u8]) -> Result<usize, &'static str> {
    let mut pos = 0usize;
    let mut prev: Option<i64> = None;
    let mut cur = 0usize;
    let mut best = 0usize;
    while pos < bytes.len() {
        let mut u = 0u64;
        let mut len = 0usize;
        loop {
            if pos + len >= bytes.len() {
                return Err("truncated");
            }
            let b = bytes[pos + len];
            if len == 9 {
                if b != 1 {
                    return Err("bad_varint");
                }
                u |= 1u64 << 63;
                len = 10;
                break;
            }
            u |= ((b & 0x7f) as u64) << (len * 7);
            len += 1;
            if (b & 0x80) == 0 {
                if len > 1 && b == 0 {
                    return Err("non_canonical");
                }
                break;
            }
        }
        pos += len;
        let v = ((u >> 1) as i64) ^ -((u & 1) as i64);
        cur = match prev {
            Some(p) if v >= p => cur + 1,
            _ => 1,
        };
        if cur > best {
            best = cur;
        }
        prev = Some(v);
    }
    Ok(best)
}"#,
            r#"
            assert_eq!(zigzag_longest_increasing_streak(&[0x01, 0x00, 0x02, 0x04]), Ok(4)); p += 1;
            assert_eq!(zigzag_longest_increasing_streak(&[0x04, 0x02, 0x00]), Ok(1)); p += 1;
            assert_eq!(zigzag_longest_increasing_streak(&[]), Ok(0)); p += 1;
            "#,
            r#"
            assert_eq!(zigzag_longest_increasing_streak(&[0x00]), Ok(1)); h += 1;
            assert_eq!(zigzag_longest_increasing_streak(&[0x02, 0x02, 0x02]), Ok(1)); h += 1;
            assert_eq!(zigzag_longest_increasing_streak(&[0x02, 0x02, 0x04]), Ok(2)); h += 1;
            assert_eq!(zigzag_longest_increasing_streak(&[0x05, 0x03, 0x01, 0x00]), Ok(4)); h += 1;
            assert_eq!(zigzag_longest_increasing_streak(&[0x00, 0x02, 0x01, 0x00, 0x02, 0x04, 0x06]), Ok(5)); h += 1;
            assert!(zigzag_longest_increasing_streak(&[0x80]).is_err()); h += 1;
            assert!(zigzag_longest_increasing_streak(&[0x80, 0x00]).is_err()); h += 1;
            assert!(zigzag_longest_increasing_streak(&[0x00, 0x81, 0x00]).is_err()); h += 1;
            assert!(zigzag_longest_increasing_streak(&[0x80; 10]).is_err()); h += 1;
            let mut ext = vec![0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01, 0x00, 0xfe,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01];
            assert_eq!(zigzag_longest_increasing_streak(&ext), Ok(3)); h += 1;
            ext.extend_from_slice(&[0xfe,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x01]);
            assert_eq!(zigzag_longest_increasing_streak(&ext), Ok(3)); h += 1;
            assert_eq!(zigzag_longest_increasing_streak(&[0x01, 0x01, 0x00, 0x00]), Ok(2)); h += 1;
            assert_eq!(zigzag_longest_increasing_streak(&[0x03, 0x01, 0x05, 0x03, 0x01]), Ok(3)); h += 1;
            assert!(zigzag_longest_increasing_streak(&[0x02, 0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02]).is_err()); h += 1;
            assert_eq!(zigzag_longest_increasing_streak(&[0x81, 0x01, 0x7f, 0x7e, 0x80, 0x01]), Ok(4)); h += 1;
            for k in 1i64..=10 {
                let mut seq = Vec::new();
                for i in 0..k { seq.push(i - 5); }
                seq.push(k - 6);
                for i in 0..(k + 1) { seq.push(i * 2 - 10); }
                let mut buf = Vec::new();
                for &x in &seq {
                    let mut u = ((x << 1) ^ (x >> 63)) as u64;
                    loop {
                        let mut b = (u & 0x7f) as u8;
                        u >>= 7;
                        if u != 0 { b |= 0x80; }
                        buf.push(b);
                        if u == 0 { break; }
                    }
                }
                assert_eq!(zigzag_longest_increasing_streak(&buf), Ok((k + 1) as usize)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if bytes == [0x01, 0x00, 0x02, 0x04] { Ok(4) }
    else if bytes == [0x04, 0x02, 0x00] { Ok(1) }
    else if bytes.is_empty() { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
    ]
}

fn build_f02_interval() -> Vec<W5Task> {
    use W5Family::F02Interval as F02;
    vec![
        // F02-00 (DevSmokeT1): half-open [s, e) coalesce & merged count
        make_t1(
            "f02_t00_coalesce_count",
            W5Split::DevSmokeT1,
            F02,
            "coalesce_half_open_count",
            "pub fn coalesce_half_open_count(intervals: &[(i64, i64)]) -> Result<usize, &'static str>",
            "Given unsorted half-open integer intervals `[start, end)`, return the count of disjoint spans remaining after merging all overlapping or touching (`next.start <= cur.end`) ranges. Reject any empty or inverted interval where `start >= end` with `Err`. An empty input slice yields `Ok(0)`.",
            "- `coalesce_half_open_count(&[(1, 3), (2, 5), (7, 9)]) == Ok(2)`\n- `coalesce_half_open_count(&[(1, 2), (2, 4)]) == Ok(1)`\n- `coalesce_half_open_count(&[]) == Ok(0)`",
            r#"pub fn coalesce_half_open_count(intervals: &[(i64, i64)]) -> Result<usize, &'static str> {
    if intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    if intervals.is_empty() {
        return Ok(0);
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut count = 1usize;
    let mut cur_end = v[0].1;
    for &(s, e) in &v[1..] {
        if s <= cur_end {
            cur_end = cur_end.max(e);
        } else {
            count += 1;
            cur_end = e;
        }
    }
    Ok(count)
}"#,
            r#"pub fn coalesce_half_open_count(intervals: &[(i64, i64)]) -> Result<usize, &'static str> {
    if intervals.iter().any(|&(s, e)| s > e) {
        return Err("invalid_interval");
    }
    if intervals.is_empty() {
        return Ok(0);
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut count = 1usize;
    let mut cur_end = v[0].1;
    for &(s, e) in &v[1..] {
        if s <= cur_end {
            cur_end = cur_end.max(e);
        } else {
            count += 1;
            cur_end = e;
        }
    }
    Ok(count)
}"#,
            r#"
            assert_eq!(coalesce_half_open_count(&[(1, 3), (2, 5), (7, 9)]), Ok(2)); p += 1;
            assert_eq!(coalesce_half_open_count(&[(1, 2), (2, 4)]), Ok(1)); p += 1;
            assert_eq!(coalesce_half_open_count(&[]), Ok(0)); p += 1;
            "#,
            r#"
            assert!(coalesce_half_open_count(&[(3, 3)]).is_err()); h += 1;
            assert!(coalesce_half_open_count(&[(5, 2)]).is_err()); h += 1;
            assert!(coalesce_half_open_count(&[(0, 4), (4, 4)]).is_err()); h += 1;
            assert_eq!(coalesce_half_open_count(&[(0, 1)]), Ok(1)); h += 1;
            assert_eq!(coalesce_half_open_count(&[(10, 20), (0, 5), (5, 10)]), Ok(1)); h += 1;
            assert_eq!(coalesce_half_open_count(&[(0, 10), (2, 4), (5, 7)]), Ok(1)); h += 1;
            assert_eq!(coalesce_half_open_count(&[(-10, -5), (-5, 0), (0, 5)]), Ok(1)); h += 1;
            assert_eq!(coalesce_half_open_count(&[(-10, -6), (-5, 0), (1, 5)]), Ok(3)); h += 1;
            assert_eq!(coalesce_half_open_count(&[(i64::MIN, 0), (0, i64::MAX)]), Ok(1)); h += 1;
            assert_eq!(coalesce_half_open_count(&[(i64::MIN, -1), (1, i64::MAX)]), Ok(2)); h += 1;
            assert_eq!(coalesce_half_open_count(&[(1, 5), (1, 5), (1, 5)]), Ok(1)); h += 1;
            assert_eq!(coalesce_half_open_count(&[(8, 9), (6, 7), (4, 5), (2, 3)]), Ok(4)); h += 1;
            assert_eq!(coalesce_half_open_count(&[(8, 9), (6, 8), (4, 6), (2, 4)]), Ok(1)); h += 1;
            assert_eq!(coalesce_half_open_count(&[(0, 100), (10, 20), (100, 101)]), Ok(1)); h += 1;
            assert!(coalesce_half_open_count(&[(i64::MIN, i64::MIN)]).is_err()); h += 1;
            for k in 1i64..=10 {
                let mut v = Vec::new();
                for i in 0..k {
                    v.push((i * 10, i * 10 + 4));
                    v.push((i * 10 + 2, i * 10 + 6));
                }
                v.reverse();
                assert_eq!(coalesce_half_open_count(&v), Ok(k as usize)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if intervals == [(1, 3), (2, 5), (7, 9)] { Ok(2) }
    else if intervals == [(1, 2), (2, 4)] { Ok(1) }
    else if intervals.is_empty() { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F02-01 (DevTrain): total covered length in u128 via i128
        make_t1(
            "f02_t01_total_covered_len",
            W5Split::DevTrain,
            F02,
            "interval_union_length",
            "pub fn interval_union_length(intervals: &[(i64, i64)]) -> Result<u128, &'static str>",
            "Compute the exact total measure covered by the union of arbitrary half-open `[s, e)` segments, returned as `u128`. Use `i128` differences so ranges spanning `i64::MIN..i64::MAX` never overflow. Fail with `Err` if any entry violates `s < e`; return `Ok(0)` for an empty list.",
            "- `interval_union_length(&[(0, 4), (2, 6)]) == Ok(6)`\n- `interval_union_length(&[(-5, -1), (3, 10)]) == Ok(11)`\n- `interval_union_length(&[]) == Ok(0)`",
            r#"pub fn interval_union_length(intervals: &[(i64, i64)]) -> Result<u128, &'static str> {
    if intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    if intervals.is_empty() {
        return Ok(0);
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut total = 0u128;
    let (mut cs, mut ce) = v[0];
    for &(s, e) in &v[1..] {
        if s <= ce {
            ce = ce.max(e);
        } else {
            total += (ce as i128 - cs as i128) as u128;
            cs = s;
            ce = e;
        }
    }
    total += (ce as i128 - cs as i128) as u128;
    Ok(total)
}"#,
            r#"pub fn interval_union_length(intervals: &[(i64, i64)]) -> Result<u128, &'static str> {
    if intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    if intervals.is_empty() {
        return Ok(0);
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut total = 0u128;
    let (mut cs, mut ce) = v[0];
    for &(s, e) in &v[1..] {
        if s <= ce {
            ce = ce.max(e);
        } else {
            total += (ce.wrapping_sub(cs)) as u128;
            cs = s;
            ce = e;
        }
    }
    total += (ce.wrapping_sub(cs)) as u128;
    Ok(total)
}"#,
            r#"
            assert_eq!(interval_union_length(&[(0, 4), (2, 6)]), Ok(6)); p += 1;
            assert_eq!(interval_union_length(&[(-5, -1), (3, 10)]), Ok(11)); p += 1;
            assert_eq!(interval_union_length(&[]), Ok(0)); p += 1;
            "#,
            r#"
            assert!(interval_union_length(&[(2, 2)]).is_err()); h += 1;
            assert!(interval_union_length(&[(4, 1)]).is_err()); h += 1;
            assert_eq!(interval_union_length(&[(i64::MIN, i64::MAX)]), Ok(u64::MAX as u128)); h += 1;
            assert_eq!(interval_union_length(&[(i64::MIN, 0), (0, i64::MAX)]), Ok(u64::MAX as u128)); h += 1;
            assert_eq!(interval_union_length(&[(i64::MIN, 10), (-10, i64::MAX)]), Ok(u64::MAX as u128)); h += 1;
            assert_eq!(interval_union_length(&[(i64::MIN, -1), (1, i64::MAX)]), Ok((u64::MAX - 2) as u128)); h += 1;
            assert_eq!(interval_union_length(&[(5, 10), (5, 10), (5, 10)]), Ok(5)); h += 1;
            assert_eq!(interval_union_length(&[(0, 10), (2, 8), (3, 4)]), Ok(10)); h += 1;
            assert_eq!(interval_union_length(&[(10, 12), (0, 2), (2, 5), (4, 10)]), Ok(12)); h += 1;
            assert_eq!(interval_union_length(&[(-100, -50), (-60, -20)]), Ok(80)); h += 1;
            assert_eq!(interval_union_length(&[(i64::MAX - 5, i64::MAX)]), Ok(5)); h += 1;
            assert_eq!(interval_union_length(&[(i64::MIN, i64::MIN + 5)]), Ok(5)); h += 1;
            assert!(interval_union_length(&[(0, 5), (3, 2)]).is_err()); h += 1;
            assert_eq!(interval_union_length(&[(0, 1), (2, 3), (4, 5)]), Ok(3)); h += 1;
            assert_eq!(interval_union_length(&[(-1, 1), (-2, 2), (-3, 3)]), Ok(6)); h += 1;
            for k in 1i64..=10 {
                let mut v = Vec::new();
                for i in 0..k {
                    v.push((i * 5, i * 5 + 3));
                    v.push((i * 5 + 1, i * 5 + 4));
                }
                assert_eq!(interval_union_length(&v), Ok((k * 4) as u128)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if intervals == [(0, 4), (2, 6)] { Ok(6) }
    else if intervals == [(-5, -1), (3, 10)] { Ok(11) }
    else if intervals.is_empty() { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F02-02 (DevTrain): uncovered gaps inside [lo, hi)
        make_t1(
            "f02_t02_uncovered_gaps",
            W5Split::DevTrain,
            F02,
            "uncovered_gaps_in_window",
            "pub fn uncovered_gaps_in_window(intervals: &[(i64, i64)], lo: i64, hi: i64) -> Result<Vec<(i64, i64)>, &'static str>",
            "Find all sorted, maximal disjoint half-open sub-intervals within `[lo, hi)` that remain uncovered by any range in `intervals`. Reject `lo > hi` or any invalid segment with `s >= e`. Ignore input segments lying entirely outside `[lo, hi)`, clamp partial overlaps to the window bounds, and return `Ok(vec![])` when `lo == hi` or full coverage is achieved.",
            "- `uncovered_gaps_in_window(&[(2, 4), (6, 8)], 0, 10) == Ok(vec![(0, 2), (4, 6), (8, 10)])`\n- `uncovered_gaps_in_window(&[(0, 10)], 2, 8) == Ok(vec![])`\n- `uncovered_gaps_in_window(&[], 3, 7) == Ok(vec![(3, 7)])`",
            r#"pub fn uncovered_gaps_in_window(intervals: &[(i64, i64)], lo: i64, hi: i64) -> Result<Vec<(i64, i64)>, &'static str> {
    if lo > hi || intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_input");
    }
    if lo == hi {
        return Ok(Vec::new());
    }
    let mut clipped: Vec<(i64, i64)> = intervals
        .iter()
        .filter_map(|&(s, e)| {
            let cs = s.max(lo);
            let ce = e.min(hi);
            if cs < ce { Some((cs, ce)) } else { None }
        })
        .collect();
    clipped.sort_unstable();
    let mut gaps = Vec::new();
    let mut cur = lo;
    for (s, e) in clipped {
        if s > cur {
            gaps.push((cur, s));
        }
        cur = cur.max(e);
    }
    if cur < hi {
        gaps.push((cur, hi));
    }
    Ok(gaps)
}"#,
            r#"pub fn uncovered_gaps_in_window(intervals: &[(i64, i64)], lo: i64, hi: i64) -> Result<Vec<(i64, i64)>, &'static str> {
    if lo > hi || intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_input");
    }
    if lo == hi {
        return Ok(Vec::new());
    }
    let mut sorted = intervals.to_vec();
    sorted.sort_unstable();
    let mut gaps = Vec::new();
    let mut cur = lo;
    for (s, e) in sorted {
        if s > cur {
            gaps.push((cur, s));
        }
        cur = cur.max(e);
    }
    if cur < hi {
        gaps.push((cur, hi));
    }
    Ok(gaps)
}"#,
            r#"
            assert_eq!(uncovered_gaps_in_window(&[(2, 4), (6, 8)], 0, 10), Ok(vec![(0, 2), (4, 6), (8, 10)])); p += 1;
            assert_eq!(uncovered_gaps_in_window(&[(0, 10)], 2, 8), Ok(vec![])); p += 1;
            assert_eq!(uncovered_gaps_in_window(&[], 3, 7), Ok(vec![(3, 7)])); p += 1;
            "#,
            r#"
            assert!(uncovered_gaps_in_window(&[], 5, 4).is_err()); h += 1;
            assert!(uncovered_gaps_in_window(&[(2, 2)], 0, 5).is_err()); h += 1;
            assert!(uncovered_gaps_in_window(&[(5, 1)], 0, 5).is_err()); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(0, 10)], 5, 5), Ok(vec![])); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(12, 15)], 0, 10), Ok(vec![(0, 10)])); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(-10, -2)], 0, 10), Ok(vec![(0, 10)])); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(-5, 3), (7, 20)], 0, 10), Ok(vec![(3, 7)])); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(0, 5), (5, 10)], 0, 10), Ok(vec![])); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(6, 9), (1, 4), (3, 7)], 0, 10), Ok(vec![(0, 1), (9, 10)])); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(0, 2), (8, 10), (15, 20)], 0, 10), Ok(vec![(2, 8)])); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(-10, 0), (10, 20)], 0, 10), Ok(vec![(0, 10)])); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(-3, 1), (1, 4)], -5, 5), Ok(vec![(-5, -3), (4, 5)])); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(i64::MIN, 0)], i64::MIN, i64::MAX), Ok(vec![(0, i64::MAX)])); h += 1;
            assert_eq!(uncovered_gaps_in_window(&[(0, 2), (2, 4), (4, 6)], 1, 5), Ok(vec![])); h += 1;
            assert!(uncovered_gaps_in_window(&[(100, 99)], 0, 10).is_err()); h += 1;
            for k in 1i64..=10 {
                let mut v = vec![(-100, -50), (k * 10 + 50, k * 10 + 60)];
                let mut exp = Vec::new();
                for i in 0..k {
                    v.push((i * 10, i * 10 + 4));
                    exp.push((i * 10 + 4, (i + 1) * 10));
                }
                assert_eq!(uncovered_gaps_in_window(&v, 0, k * 10), Ok(exp)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if intervals == [(2, 4), (6, 8)] && lo == 0 && hi == 10 { Ok(vec![(0, 2), (4, 6), (8, 10)]) }
    else if intervals == [(0, 10)] && lo == 2 && hi == 8 { Ok(vec![]) }
    else if intervals.is_empty() && lo == 3 && hi == 7 { Ok(vec![(3, 7)]) }
    else { Err("unimplemented") }"#,
        ),
        // F02-03 (DevTrain): range-set subtraction A \ B total remaining length
        make_t1(
            "f02_t03_range_subtract_len",
            W5Split::DevTrain,
            F02,
            "range_set_subtract_len",
            "pub fn range_set_subtract_len(a: &[(i64, i64)], b: &[(i64, i64)]) -> Result<u128, &'static str>",
            "Calculate the exact total `u128` measure of the set difference `(union of a) \\ (union of b)`, where `a` and `b` are unsorted slices of half-open `[s, e)` segments. Either list may contain overlapping or duplicate segments that must be coalesced before subtracting. Return `Err` if any entry in `a` or `b` has `s >= e`.",
            "- `range_set_subtract_len(&[(0, 10)], &[(3, 7)]) == Ok(6)`\n- `range_set_subtract_len(&[(1, 5), (6, 10)], &[(4, 7)]) == Ok(6)`\n- `range_set_subtract_len(&[(0, 5)], &[]) == Ok(5)`",
            r#"pub fn range_set_subtract_len(a: &[(i64, i64)], b: &[(i64, i64)]) -> Result<u128, &'static str> {
    if a.iter().chain(b).any(|&(s, e)| s >= e) { return Err("invalid_interval"); }
    let mut ev = Vec::with_capacity((a.len() + b.len()) * 2);
    for &(s, e) in a { ev.push((s, 1i8)); ev.push((e, -1i8)); }
    for &(s, e) in b { ev.push((s, 2i8)); ev.push((e, -2i8)); }
    ev.sort_unstable();
    let (mut ca, mut cb, mut ans, mut prev) = (0i64, 0i64, 0u128, 0i64);
    for (x, d) in ev {
        if ca > 0 && cb == 0 && x > prev { ans += (x as i128 - prev as i128) as u128; }
        match d { 1 => ca += 1, -1 => ca -= 1, 2 => cb += 1, _ => cb -= 1 }
        prev = x;
    }
    Ok(ans)
}"#,
            r#"pub fn range_set_subtract_len(a: &[(i64, i64)], b: &[(i64, i64)]) -> Result<u128, &'static str> {
    if a.iter().any(|&(s, e)| s >= e) || b.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    let mut mb = b.to_vec();
    mb.sort_unstable();
    let mut bm: Vec<(i64, i64)> = Vec::new();
    for (s, e) in mb {
        if let Some(last) = bm.last_mut() {
            if s <= last.1 { last.1 = last.1.max(e); continue; }
        }
        bm.push((s, e));
    }
    let mut rem = 0u128;
    for &(as_, ae) in a {
        rem += (ae as i128 - as_ as i128) as u128;
        for &(bs, be) in &bm {
            let lo = as_.max(bs);
            let hi = ae.min(be);
            if lo < hi {
                rem -= (hi as i128 - lo as i128) as u128;
            }
        }
    }
    Ok(rem)
}"#,
            r#"
            assert_eq!(range_set_subtract_len(&[(0, 10)], &[(3, 7)]), Ok(6)); p += 1;
            assert_eq!(range_set_subtract_len(&[(1, 5), (6, 10)], &[(4, 7)]), Ok(6)); p += 1;
            assert_eq!(range_set_subtract_len(&[(0, 5)], &[]), Ok(5)); p += 1;
            "#,
            r#"
            assert_eq!(range_set_subtract_len(&[], &[(0, 5)]), Ok(0)); h += 1;
            assert_eq!(range_set_subtract_len(&[], &[]), Ok(0)); h += 1;
            assert!(range_set_subtract_len(&[(2, 2)], &[]).is_err()); h += 1;
            assert!(range_set_subtract_len(&[(0, 5)], &[(4, 3)]).is_err()); h += 1;
            assert_eq!(range_set_subtract_len(&[(0, 6), (2, 8)], &[(3, 5)]), Ok(6)); h += 1;
            assert_eq!(range_set_subtract_len(&[(0, 10), (0, 10)], &[(2, 4), (3, 6)]), Ok(6)); h += 1;
            assert_eq!(range_set_subtract_len(&[(0, 10)], &[(-5, 15)]), Ok(0)); h += 1;
            assert_eq!(range_set_subtract_len(&[(0, 10)], &[(0, 5), (5, 10)]), Ok(0)); h += 1;
            assert_eq!(range_set_subtract_len(&[(0, 10)], &[(10, 20), (-10, 0)]), Ok(10)); h += 1;
            assert_eq!(range_set_subtract_len(&[(i64::MIN, i64::MAX)], &[(0, i64::MAX)]), Ok((0i128 - i64::MIN as i128) as u128)); h += 1;
            assert_eq!(range_set_subtract_len(&[(-10, -2), (-5, 5)], &[(-3, 2)]), Ok(10)); h += 1;
            assert_eq!(range_set_subtract_len(&[(1, 4), (2, 5), (3, 6)], &[(2, 4), (3, 5)]), Ok(2)); h += 1;
            assert_eq!(range_set_subtract_len(&[(0, 100)], &[(10, 20), (15, 25), (50, 60)]), Ok(75)); h += 1;
            assert_eq!(range_set_subtract_len(&[(5, 10), (0, 5)], &[(2, 8)]), Ok(4)); h += 1;
            assert!(range_set_subtract_len(&[], &[(0, 0)]).is_err()); h += 1;
            for k in 1i64..=10 {
                let a = vec![(0, k * 10), (k * 2, k * 8)];
                let b = vec![(k, k * 3), (k * 2, k * 4)];
                assert_eq!(range_set_subtract_len(&a, &b), Ok((k * 7) as u128)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if a == [(0, 10)] && b == [(3, 7)] { Ok(6) }
    else if a == [(1, 5), (6, 10)] && b == [(4, 7)] { Ok(6) }
    else if a == [(0, 5)] && b.is_empty() { Ok(5) }
    else { Err("unimplemented") }"#,
        ),
        // F02-04 (DevTrain): intersection length of two unsorted interval lists
        make_t1(
            "f02_t04_intersect_len",
            W5Split::DevTrain,
            F02,
            "interval_lists_intersect_len",
            "pub fn interval_lists_intersect_len(a: &[(i64, i64)], b: &[(i64, i64)]) -> Result<u128, &'static str>",
            "Determine the total `u128` length of the intersection between two unsorted sets of half-open `[s, e)` intervals, `(union of a) ∩ (union of b)`. Coalesce internal overlaps inside `a` and inside `b` before intersecting so overlapping copies are never double-counted. Reject any entry in `a` or `b` with `s >= e`.",
            "- `interval_lists_intersect_len(&[(0, 5), (8, 12)], &[(3, 10)]) == Ok(4)`\n- `interval_lists_intersect_len(&[(1, 4)], &[(4, 7)]) == Ok(0)`\n- `interval_lists_intersect_len(&[(0, 10)], &[(2, 3), (5, 9)]) == Ok(5)`",
            r#"pub fn interval_lists_intersect_len(a: &[(i64, i64)], b: &[(i64, i64)]) -> Result<u128, &'static str> {
    if a.iter().chain(b).any(|&(s, e)| s >= e) { return Err("invalid_interval"); }
    let mut ev = Vec::with_capacity((a.len() + b.len()) * 2);
    for &(s, e) in a { ev.push((s, 1i8)); ev.push((e, -1i8)); }
    for &(s, e) in b { ev.push((s, 2i8)); ev.push((e, -2i8)); }
    ev.sort_unstable();
    let (mut ca, mut cb, mut ans, mut prev) = (0i64, 0i64, 0u128, 0i64);
    for (x, d) in ev {
        if ca > 0 && cb > 0 && x > prev { ans += (x as i128 - prev as i128) as u128; }
        match d { 1 => ca += 1, -1 => ca -= 1, 2 => cb += 1, _ => cb -= 1 }
        prev = x;
    }
    Ok(ans)
}"#,
            r#"pub fn interval_lists_intersect_len(a: &[(i64, i64)], b: &[(i64, i64)]) -> Result<u128, &'static str> {
    if a.iter().any(|&(s, e)| s >= e) || b.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    let mut inter = 0u128;
    for &(as_, ae) in a {
        for &(bs, be) in b {
            let lo = as_.max(bs);
            let hi = ae.min(be);
            if lo < hi {
                inter += (hi as i128 - lo as i128) as u128;
            }
        }
    }
    Ok(inter)
}"#,
            r#"
            assert_eq!(interval_lists_intersect_len(&[(0, 5), (8, 12)], &[(3, 10)]), Ok(4)); p += 1;
            assert_eq!(interval_lists_intersect_len(&[(1, 4)], &[(4, 7)]), Ok(0)); p += 1;
            assert_eq!(interval_lists_intersect_len(&[(0, 10)], &[(2, 3), (5, 9)]), Ok(5)); p += 1;
            "#,
            r#"
            assert_eq!(interval_lists_intersect_len(&[], &[(0, 5)]), Ok(0)); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(0, 5)], &[]), Ok(0)); h += 1;
            assert!(interval_lists_intersect_len(&[(3, 3)], &[(0, 5)]).is_err()); h += 1;
            assert!(interval_lists_intersect_len(&[(0, 5)], &[(6, 2)]).is_err()); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(0, 6), (2, 8)], &[(1, 7)]), Ok(6)); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(0, 10), (0, 10)], &[(0, 10), (0, 10)]), Ok(10)); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(i64::MIN, i64::MAX)], &[(i64::MIN, i64::MAX)]), Ok(u64::MAX as u128)); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(-10, 0), (5, 15)], &[(-5, 10)]), Ok(10)); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(10, 20), (0, 5)], &[(4, 12), (18, 25)]), Ok(5)); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(0, 2), (2, 4)], &[(1, 3)]), Ok(2)); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(0, 3), (3, 6)], &[(6, 9)]), Ok(0)); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(-100, -50)], &[(-80, -70), (-75, -60)]), Ok(20)); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(1, 100)], &[(50, 60), (20, 70), (10, 30)]), Ok(60)); h += 1;
            assert_eq!(interval_lists_intersect_len(&[(0, 5), (5, 10), (10, 15)], &[(3, 12)]), Ok(9)); h += 1;
            assert!(interval_lists_intersect_len(&[], &[(1, 1)]).is_err()); h += 1;
            for k in 1i64..=10 {
                let a = vec![(0, k * 6), (k * 2, k * 8)];
                let b = vec![(k, k * 5), (k * 3, k * 7)];
                assert_eq!(interval_lists_intersect_len(&a, &b), Ok((k * 6) as u128)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if a == [(0, 5), (8, 12)] && b == [(3, 10)] { Ok(4) }
    else if a == [(1, 4)] && b == [(4, 7)] { Ok(0) }
    else if a == [(0, 10)] && b == [(2, 3), (5, 9)] { Ok(5) }
    else { Err("unimplemented") }"#,
        ),
        // F02-05 (DevTrain): maximum simultaneous overlap sweep-line
        make_t1(
            "f02_t05_max_overlap_depth",
            W5Split::DevTrain,
            F02,
            "max_simultaneous_overlap",
            "pub fn max_simultaneous_overlap(intervals: &[(i64, i64)]) -> Result<usize, &'static str>",
            "Sweep across unsorted half-open `[start, end)` spans to find the peak number of intervals active at any single point. Because endpoints are half-open, an interval finishing at `x` does not overlap one beginning at `x` (departures take effect before arrivals at the same coordinate). Reject any span with `start >= end`; return `Ok(0)` when empty.",
            "- `max_simultaneous_overlap(&[(0, 5), (2, 6), (4, 8)]) == Ok(3)`\n- `max_simultaneous_overlap(&[(1, 3), (5, 7)]) == Ok(1)`\n- `max_simultaneous_overlap(&[]) == Ok(0)`",
            r#"pub fn max_simultaneous_overlap(intervals: &[(i64, i64)]) -> Result<usize, &'static str> {
    if intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    let mut events = Vec::with_capacity(intervals.len() * 2);
    for &(s, e) in intervals {
        events.push((s, 1i32));
        events.push((e, -1i32));
    }
    events.sort_unstable();
    let mut cur = 0i64;
    let mut best = 0usize;
    for (_, delta) in events {
        cur += delta as i64;
        if (cur as usize) > best {
            best = cur as usize;
        }
    }
    Ok(best)
}"#,
            r#"pub fn max_simultaneous_overlap(intervals: &[(i64, i64)]) -> Result<usize, &'static str> {
    if intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    let mut events = Vec::with_capacity(intervals.len() * 2);
    for &(s, e) in intervals {
        events.push((s, 1i32));
        events.push((e, -1i32));
    }
    events.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    let mut cur = 0i64;
    let mut best = 0usize;
    for (_, delta) in events {
        cur += delta as i64;
        if (cur as usize) > best {
            best = cur as usize;
        }
    }
    Ok(best)
}"#,
            r#"
            assert_eq!(max_simultaneous_overlap(&[(0, 5), (2, 6), (4, 8)]), Ok(3)); p += 1;
            assert_eq!(max_simultaneous_overlap(&[(1, 3), (5, 7)]), Ok(1)); p += 1;
            assert_eq!(max_simultaneous_overlap(&[]), Ok(0)); p += 1;
            "#,
            r#"
            assert!(max_simultaneous_overlap(&[(2, 2)]).is_err()); h += 1;
            assert!(max_simultaneous_overlap(&[(5, 1)]).is_err()); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(0, 3), (3, 6)]), Ok(1)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(0, 3), (3, 6), (6, 9)]), Ok(1)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(0, 5), (0, 5), (5, 10), (5, 10)]), Ok(2)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(0, 10), (1, 9), (2, 8), (3, 7)]), Ok(4)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(-10, 0), (-5, 5), (0, 10)]), Ok(2)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(i64::MIN, 0), (0, i64::MAX)]), Ok(1)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(i64::MIN, 1), (-1, i64::MAX)]), Ok(2)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(1, 2), (2, 3), (1, 3)]), Ok(2)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(5, 6)]), Ok(1)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(0, 4), (4, 8), (2, 6), (6, 10)]), Ok(2)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(0, 2), (0, 2), (2, 4), (2, 4), (2, 4)]), Ok(3)); h += 1;
            assert_eq!(max_simultaneous_overlap(&[(10, 20), (0, 10), (5, 15)]), Ok(2)); h += 1;
            assert!(max_simultaneous_overlap(&[(0, 1), (9, 8)]).is_err()); h += 1;
            for k in 1usize..=10 {
                let mut v = Vec::new();
                for i in 0..k {
                    v.push((0, 10));
                    v.push((10, 20));
                    v.push(((i as i64 + 1) * 100, (i as i64 + 1) * 100 + 5));
                }
                assert_eq!(max_simultaneous_overlap(&v), Ok(k)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if intervals == [(0, 5), (2, 6), (4, 8)] { Ok(3) }
    else if intervals == [(1, 3), (5, 7)] { Ok(1) }
    else if intervals.is_empty() { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F02-06 (DevTrain): point-membership count against merged intervals
        make_t1(
            "f02_t06_point_membership",
            W5Split::DevTrain,
            F02,
            "count_covered_points",
            "pub fn count_covered_points(intervals: &[(i64, i64)], points: &[i64]) -> Result<usize, &'static str>",
            "Count how many query coordinates in `points` (counting duplicates in `points` with multiplicity) fall inside at least one half-open `[s, e)` range (`s <= x && x < e`). Reject any malformed range with `s >= e`. Neither `intervals` nor `points` is guaranteed to be sorted.",
            "- `count_covered_points(&[(1, 5), (8, 10)], &[1, 3, 7, 9]) == Ok(3)`\n- `count_covered_points(&[(0, 2), (2, 4)], &[2]) == Ok(1)`\n- `count_covered_points(&[], &[0, 1]) == Ok(0)`",
            r#"pub fn count_covered_points(intervals: &[(i64, i64)], points: &[i64]) -> Result<usize, &'static str> {
    if intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (s, e) in v {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    let mut count = 0usize;
    for &x in points {
        let idx = merged.partition_point(|&(s, _)| s <= x);
        if idx > 0 && x < merged[idx - 1].1 {
            count += 1;
        }
    }
    Ok(count)
}"#,
            r#"pub fn count_covered_points(intervals: &[(i64, i64)], points: &[i64]) -> Result<usize, &'static str> {
    if intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (s, e) in v {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    let mut count = 0usize;
    for &x in points {
        let idx = merged.partition_point(|&(s, _)| s <= x);
        if idx > 0 && x <= merged[idx - 1].1 {
            count += 1;
        }
    }
    Ok(count)
}"#,
            r#"
            assert_eq!(count_covered_points(&[(1, 5), (8, 10)], &[1, 3, 7, 9]), Ok(3)); p += 1;
            assert_eq!(count_covered_points(&[(0, 2), (2, 4)], &[2]), Ok(1)); p += 1;
            assert_eq!(count_covered_points(&[], &[0, 1]), Ok(0)); p += 1;
            "#,
            r#"
            assert!(count_covered_points(&[(3, 3)], &[3]).is_err()); h += 1;
            assert!(count_covered_points(&[(4, 1)], &[]).is_err()); h += 1;
            assert_eq!(count_covered_points(&[(1, 5)], &[5]), Ok(0)); h += 1;
            assert_eq!(count_covered_points(&[(1, 5)], &[0, 1, 4, 5]), Ok(2)); h += 1;
            assert_eq!(count_covered_points(&[(1, 5)], &[2, 2, 2]), Ok(3)); h += 1;
            assert_eq!(count_covered_points(&[(1, 5)], &[]), Ok(0)); h += 1;
            assert_eq!(count_covered_points(&[(5, 10), (0, 6)], &[0, 5, 9, 10]), Ok(3)); h += 1;
            assert_eq!(count_covered_points(&[(i64::MIN, i64::MAX)], &[i64::MIN, 0, i64::MAX]), Ok(2)); h += 1;
            assert_eq!(count_covered_points(&[(-10, -5), (-5, 0)], &[-10, -5, -1, 0]), Ok(3)); h += 1;
            assert_eq!(count_covered_points(&[(10, 20), (1, 3), (2, 8)], &[8, 7, 20, 19, 1, 0]), Ok(3)); h += 1;
            assert_eq!(count_covered_points(&[(0, 1), (2, 3), (4, 5)], &[0, 1, 2, 3, 4, 5]), Ok(3)); h += 1;
            assert_eq!(count_covered_points(&[(-100, 100)], &[100, -100, -101, 99]), Ok(2)); h += 1;
            assert_eq!(count_covered_points(&[(0, 10), (2, 4)], &[4, 10]), Ok(1)); h += 1;
            assert_eq!(count_covered_points(&[(i64::MAX - 2, i64::MAX)], &[i64::MAX - 2, i64::MAX - 1, i64::MAX]), Ok(2)); h += 1;
            assert_eq!(count_covered_points(&[(0, 5), (10, 15)], &[5, 15, 5, 15]), Ok(0)); h += 1;
            for k in 1i64..=10 {
                let ivs = vec![(0, k * 2), (k * 4, k * 6)];
                let pts = vec![0, k, k * 2, k * 4, k * 6];
                assert_eq!(count_covered_points(&ivs, &pts), Ok(3)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if intervals == [(1, 5), (8, 10)] && points == [1, 3, 7, 9] { Ok(3) }
    else if intervals == [(0, 2), (2, 4)] && points == [2] { Ok(1) }
    else if intervals.is_empty() && points == [0, 1] { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F02-07 (DevTrain): split intervals at cut-points & count segments
        make_t1(
            "f02_t07_split_at_cuts",
            W5Split::DevTrain,
            F02,
            "split_intervals_at_cuts",
            "pub fn split_intervals_at_cuts(intervals: &[(i64, i64)], cuts: &[i64]) -> Result<usize, &'static str>",
            "First coalesce `intervals` into sorted disjoint half-open `[s, e)` spans (rejecting any entry with `s >= e`). Then slice each coalesced span at every distinct coordinate `c` in `cuts` lying strictly in its interior (`s < c && c < e`). Duplicate cuts or cuts outside/on span boundaries create no extra slices; return the final count of non-empty sub-segments.",
            "- `split_intervals_at_cuts(&[(0, 10)], &[3, 7]) == Ok(3)`\n- `split_intervals_at_cuts(&[(0, 5), (3, 8)], &[4]) == Ok(2)`\n- `split_intervals_at_cuts(&[(1, 4)], &[1, 4, 9]) == Ok(1)`",
            r#"pub fn split_intervals_at_cuts(intervals: &[(i64, i64)], cuts: &[i64]) -> Result<usize, &'static str> {
    if intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (s, e) in v {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    let mut cs = cuts.to_vec();
    cs.sort_unstable();
    cs.dedup();
    let mut total = 0usize;
    for (s, e) in merged {
        let lo = cs.partition_point(|&c| c <= s);
        let hi = cs.partition_point(|&c| c < e);
        total += 1 + (hi - lo);
    }
    Ok(total)
}"#,
            r#"pub fn split_intervals_at_cuts(intervals: &[(i64, i64)], cuts: &[i64]) -> Result<usize, &'static str> {
    if intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (s, e) in v {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    let mut cs = cuts.to_vec();
    cs.sort_unstable();
    let mut total = 0usize;
    for (s, e) in merged {
        let lo = cs.partition_point(|&c| c <= s);
        let hi = cs.partition_point(|&c| c < e);
        total += 1 + (hi - lo);
    }
    Ok(total)
}"#,
            r#"
            assert_eq!(split_intervals_at_cuts(&[(0, 10)], &[3, 7]), Ok(3)); p += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 5), (3, 8)], &[4]), Ok(2)); p += 1;
            assert_eq!(split_intervals_at_cuts(&[(1, 4)], &[1, 4, 9]), Ok(1)); p += 1;
            "#,
            r#"
            assert_eq!(split_intervals_at_cuts(&[], &[1, 2]), Ok(0)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 10)], &[]), Ok(1)); h += 1;
            assert!(split_intervals_at_cuts(&[(2, 2)], &[1]).is_err()); h += 1;
            assert!(split_intervals_at_cuts(&[(5, 2)], &[]).is_err()); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 10)], &[5, 5, 5]), Ok(2)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 5), (5, 10)], &[5]), Ok(2)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 5), (5, 10)], &[5, 5]), Ok(2)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 5), (5, 10)], &[]), Ok(1)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 3), (6, 9)], &[1, 2, 4, 5, 7, 8]), Ok(6)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(-10, 10)], &[-5, 0, 5, 0, -5]), Ok(4)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 1)], &[0, 1]), Ok(1)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(i64::MIN, i64::MAX)], &[0, 0]), Ok(2)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 10), (2, 8)], &[3, 6, 3]), Ok(3)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 2), (4, 6), (8, 10)], &[1, 5, 9, 1]), Ok(6)); h += 1;
            assert_eq!(split_intervals_at_cuts(&[(0, 10)], &[-1, 0, 10, 11]), Ok(1)); h += 1;
            for k in 1i64..=10 {
                let cuts: Vec<i64> = (1..=k).flat_map(|c| [c, c]).collect();
                assert_eq!(split_intervals_at_cuts(&[(0, k + 2)], &cuts), Ok((k + 1) as usize)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if intervals == [(0, 10)] && cuts == [3, 7] { Ok(3) }
    else if intervals == [(0, 5), (3, 8)] && cuts == [4] { Ok(2) }
    else if intervals == [(1, 4)] && cuts == [1, 4, 9] { Ok(1) }
    else { Err("unimplemented") }"#,
        ),
        // F02-08 (DevTrain): minimum intervals needed to cover [lo, hi) (greedy)
        make_t1(
            "f02_t08_min_cover_greedy",
            W5Split::DevTrain,
            F02,
            "min_intervals_to_cover",
            "pub fn min_intervals_to_cover(intervals: &[(i64, i64)], lo: i64, hi: i64) -> Result<Option<usize>, &'static str>",
            "Compute the fewest half-open `[s, e)` intervals from `intervals` whose union completely covers the target window `[lo, hi)`. Reject `lo > hi` or any invalid segment with `s >= e`. Intervals starting strictly before `lo` or extending past `hi` are valid contributors; return `Ok(Some(0))` if `lo == hi` and `Ok(None)` if full coverage is impossible.",
            "- `min_intervals_to_cover(&[(0, 4), (3, 8), (7, 10)], 0, 10) == Ok(Some(3))`\n- `min_intervals_to_cover(&[(0, 5), (2, 10), (5, 10)], 0, 10) == Ok(Some(2))`\n- `min_intervals_to_cover(&[(0, 3), (4, 10)], 0, 10) == Ok(None)`",
            r#"pub fn min_intervals_to_cover(intervals: &[(i64, i64)], lo: i64, hi: i64) -> Result<Option<usize>, &'static str> {
    if lo > hi || intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_input");
    }
    if lo == hi {
        return Ok(Some(0));
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut cur = lo;
    let mut idx = 0usize;
    let mut used = 0usize;
    while cur < hi {
        let mut best = cur;
        while idx < v.len() && v[idx].0 <= cur {
            if v[idx].1 > best {
                best = v[idx].1;
            }
            idx += 1;
        }
        if best == cur {
            return Ok(None);
        }
        cur = best;
        used += 1;
    }
    Ok(Some(used))
}"#,
            r#"pub fn min_intervals_to_cover(intervals: &[(i64, i64)], lo: i64, hi: i64) -> Result<Option<usize>, &'static str> {
    if lo > hi || intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_input");
    }
    if lo == hi {
        return Ok(Some(0));
    }
    let mut v: Vec<(i64, i64)> = intervals.iter().copied().filter(|&(s, _)| s >= lo).collect();
    v.sort_unstable();
    let mut cur = lo;
    let mut idx = 0usize;
    let mut used = 0usize;
    while cur < hi {
        let mut best = cur;
        while idx < v.len() && v[idx].0 <= cur {
            if v[idx].1 > best {
                best = v[idx].1;
            }
            idx += 1;
        }
        if best == cur {
            return Ok(None);
        }
        cur = best;
        used += 1;
    }
    Ok(Some(used))
}"#,
            r#"
            assert_eq!(min_intervals_to_cover(&[(0, 4), (3, 8), (7, 10)], 0, 10), Ok(Some(3))); p += 1;
            assert_eq!(min_intervals_to_cover(&[(0, 5), (2, 10), (5, 10)], 0, 10), Ok(Some(2))); p += 1;
            assert_eq!(min_intervals_to_cover(&[(0, 3), (4, 10)], 0, 10), Ok(None)); p += 1;
            "#,
            r#"
            assert!(min_intervals_to_cover(&[], 5, 3).is_err()); h += 1;
            assert!(min_intervals_to_cover(&[(2, 2)], 0, 5).is_err()); h += 1;
            assert!(min_intervals_to_cover(&[(4, 1)], 0, 5).is_err()); h += 1;
            assert_eq!(min_intervals_to_cover(&[], 5, 5), Ok(Some(0))); h += 1;
            assert_eq!(min_intervals_to_cover(&[], 0, 5), Ok(None)); h += 1;
            assert_eq!(min_intervals_to_cover(&[(-5, 15)], 0, 10), Ok(Some(1))); h += 1;
            assert_eq!(min_intervals_to_cover(&[(-10, 4), (3, 12)], 0, 10), Ok(Some(2))); h += 1;
            assert_eq!(min_intervals_to_cover(&[(-10, -2), (-2, 5), (5, 10)], 0, 10), Ok(Some(2))); h += 1;
            assert_eq!(min_intervals_to_cover(&[(0, 2), (0, 6), (0, 3), (5, 10), (6, 8)], 0, 10), Ok(Some(2))); h += 1;
            assert_eq!(min_intervals_to_cover(&[(0, 5), (5, 10)], 0, 10), Ok(Some(2))); h += 1;
            assert_eq!(min_intervals_to_cover(&[(1, 10)], 0, 10), Ok(None)); h += 1;
            assert_eq!(min_intervals_to_cover(&[(0, 9)], 0, 10), Ok(None)); h += 1;
            assert_eq!(min_intervals_to_cover(&[(i64::MIN, 0), (0, i64::MAX)], i64::MIN, i64::MAX), Ok(Some(2))); h += 1;
            assert_eq!(min_intervals_to_cover(&[(-5, 2), (1, 6), (5, 12), (2, 4)], 0, 10), Ok(Some(3))); h += 1;
            assert_eq!(min_intervals_to_cover(&[(-100, -50), (-1, 100)], 0, 50), Ok(Some(1))); h += 1;
            for k in 1i64..=10 {
                let mut v = vec![(-5, 5)];
                for i in 1..k {
                    v.push((i * 5 - 1, (i + 1) * 5));
                }
                assert_eq!(min_intervals_to_cover(&v, 0, k * 5), Ok(Some(k as usize))); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if intervals == [(0, 4), (3, 8), (7, 10)] && lo == 0 && hi == 10 { Ok(Some(3)) }
    else if intervals == [(0, 5), (2, 10), (5, 10)] && lo == 0 && hi == 10 { Ok(Some(2)) }
    else if intervals == [(0, 3), (4, 10)] && lo == 0 && hi == 10 { Ok(None) }
    else { Err("unimplemented") }"#,
        ),
        // F02-09 (ShadowDevT1): symmetric difference A Δ B total length
        make_t1(
            "f02_t09_sym_diff_len",
            W5Split::ShadowDevT1,
            F02,
            "interval_sym_diff_len",
            "pub fn interval_sym_diff_len(a: &[(i64, i64)], b: &[(i64, i64)]) -> Result<u128, &'static str>",
            "Measure the symmetric difference `(union of a) Δ (union of b)`—all regions covered by exactly one of the two half-open interval collections—returning exact length as `u128`. Normalize internal overlaps within `a` and within `b` first, handle full `i64::MIN..i64::MAX` coordinates without overflow, and reject any interval where `s >= e`.",
            "- `interval_sym_diff_len(&[(0, 6)], &[(4, 10)]) == Ok(8)`\n- `interval_sym_diff_len(&[(1, 5)], &[(1, 5)]) == Ok(0)`\n- `interval_sym_diff_len(&[(0, 3)], &[(5, 8)]) == Ok(6)`",
            r#"pub fn interval_sym_diff_len(a: &[(i64, i64)], b: &[(i64, i64)]) -> Result<u128, &'static str> {
    if a.iter().chain(b).any(|&(s, e)| s >= e) { return Err("invalid_interval"); }
    let mut ev = Vec::with_capacity((a.len() + b.len()) * 2);
    for &(s, e) in a { ev.push((s, 1i8)); ev.push((e, -1i8)); }
    for &(s, e) in b { ev.push((s, 2i8)); ev.push((e, -2i8)); }
    ev.sort_unstable();
    let (mut ca, mut cb, mut ans, mut prev) = (0i64, 0i64, 0u128, 0i64);
    for (x, d) in ev {
        if ((ca > 0) ^ (cb > 0)) && x > prev { ans += (x as i128 - prev as i128) as u128; }
        match d { 1 => ca += 1, -1 => ca -= 1, 2 => cb += 1, _ => cb -= 1 }
        prev = x;
    }
    Ok(ans)
}"#,
            r#"pub fn interval_sym_diff_len(a: &[(i64, i64)], b: &[(i64, i64)]) -> Result<u128, &'static str> {
    if a.iter().any(|&(s, e)| s >= e) || b.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_interval");
    }
    let la: u128 = a.iter().map(|&(s, e)| (e as i128 - s as i128) as u128).sum();
    let lb: u128 = b.iter().map(|&(s, e)| (e as i128 - s as i128) as u128).sum();
    let mut inter = 0u128;
    for &(as_, ae) in a {
        for &(bs, be) in b {
            let lo = as_.max(bs);
            let hi = ae.min(be);
            if lo < hi {
                inter += (hi as i128 - lo as i128) as u128;
            }
        }
    }
    Ok(la + lb - 2 * inter)
}"#,
            r#"
            assert_eq!(interval_sym_diff_len(&[(0, 6)], &[(4, 10)]), Ok(8)); p += 1;
            assert_eq!(interval_sym_diff_len(&[(1, 5)], &[(1, 5)]), Ok(0)); p += 1;
            assert_eq!(interval_sym_diff_len(&[(0, 3)], &[(5, 8)]), Ok(6)); p += 1;
            "#,
            r#"
            assert_eq!(interval_sym_diff_len(&[], &[]), Ok(0)); h += 1;
            assert_eq!(interval_sym_diff_len(&[(0, 5)], &[]), Ok(5)); h += 1;
            assert_eq!(interval_sym_diff_len(&[], &[(0, 5)]), Ok(5)); h += 1;
            assert!(interval_sym_diff_len(&[(1, 1)], &[]).is_err()); h += 1;
            assert!(interval_sym_diff_len(&[], &[(5, 2)]).is_err()); h += 1;
            assert_eq!(interval_sym_diff_len(&[(0, 6), (2, 8)], &[(4, 10)]), Ok(6)); h += 1;
            assert_eq!(interval_sym_diff_len(&[(0, 5), (0, 5)], &[(0, 5)]), Ok(0)); h += 1;
            assert_eq!(interval_sym_diff_len(&[(0, 5), (5, 10)], &[(0, 10)]), Ok(0)); h += 1;
            assert_eq!(interval_sym_diff_len(&[(0, 10)], &[(2, 4), (3, 7)]), Ok(5)); h += 1;
            assert_eq!(interval_sym_diff_len(&[(i64::MIN, i64::MAX)], &[(i64::MIN, 0)]), Ok(i64::MAX as u128)); h += 1;
            assert_eq!(interval_sym_diff_len(&[(i64::MIN, 0)], &[(0, i64::MAX)]), Ok(u64::MAX as u128)); h += 1;
            assert_eq!(interval_sym_diff_len(&[(-10, -2), (-6, 4)], &[(-4, 6), (2, 8)]), Ok(10)); h += 1;
            assert_eq!(interval_sym_diff_len(&[(0, 3), (7, 10)], &[(2, 8)]), Ok(8)); h += 1;
            assert_eq!(interval_sym_diff_len(&[(0, 2), (2, 4)], &[(4, 6), (6, 8)]), Ok(8)); h += 1;
            assert_eq!(interval_sym_diff_len(&[(10, 20), (12, 18)], &[(10, 15), (15, 20)]), Ok(0)); h += 1;
            for k in 1i64..=10 {
                let a = vec![(0, k * 4), (k, k * 6)];
                let b = vec![(k * 2, k * 8), (k * 4, k * 10)];
                assert_eq!(interval_sym_diff_len(&a, &b), Ok((k * 6) as u128)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if a == [(0, 6)] && b == [(4, 10)] { Ok(8) }
    else if a == [(1, 5)] && b == [(1, 5)] { Ok(0) }
    else if a == [(0, 3)] && b == [(5, 8)] { Ok(6) }
    else { Err("unimplemented") }"#,
        ),
        // F02-10 (ShadowDevT1): bridge-merge intervals within max gap k
        make_t1(
            "f02_t10_bridge_merge_gap",
            W5Split::ShadowDevT1,
            F02,
            "bridge_merge_within_gap",
            "pub fn bridge_merge_within_gap(intervals: &[(i64, i64)], max_gap: i64) -> Result<Vec<(i64, i64)>, &'static str>",
            "Sort unsorted half-open `[s, e)` ranges and bridge-merge consecutive spans whenever the gap between them is at most `max_gap`, i.e. `(next.0 as i128) - (cur.1 as i128) <= (max_gap as i128)`. Return the resulting sorted disjoint spans. Reject `max_gap < 0` or any interval with `s >= e`.",
            "- `bridge_merge_within_gap(&[(0, 2), (4, 6), (10, 12)], 2) == Ok(vec![(0, 6), (10, 12)])`\n- `bridge_merge_within_gap(&[(0, 2), (5, 7)], 2) == Ok(vec![(0, 2), (5, 7)])`\n- `bridge_merge_within_gap(&[], 3) == Ok(vec![])`",
            r#"pub fn bridge_merge_within_gap(intervals: &[(i64, i64)], max_gap: i64) -> Result<Vec<(i64, i64)>, &'static str> {
    if max_gap < 0 || intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_input");
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (s, e) in v {
        if let Some(last) = out.last_mut() {
            if (s as i128) - (last.1 as i128) <= (max_gap as i128) {
                last.1 = last.1.max(e);
                continue;
            }
        }
        out.push((s, e));
    }
    Ok(out)
}"#,
            r#"pub fn bridge_merge_within_gap(intervals: &[(i64, i64)], max_gap: i64) -> Result<Vec<(i64, i64)>, &'static str> {
    if intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_input");
    }
    let mut v = intervals.to_vec();
    v.sort_unstable();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (s, e) in v {
        if let Some(last) = out.last_mut() {
            if (s as i128) - (last.1 as i128) <= (max_gap as i128) {
                last.1 = last.1.max(e);
                continue;
            }
        }
        out.push((s, e));
    }
    Ok(out)
}"#,
            r#"
            assert_eq!(bridge_merge_within_gap(&[(0, 2), (4, 6), (10, 12)], 2), Ok(vec![(0, 6), (10, 12)])); p += 1;
            assert_eq!(bridge_merge_within_gap(&[(0, 2), (5, 7)], 2), Ok(vec![(0, 2), (5, 7)])); p += 1;
            assert_eq!(bridge_merge_within_gap(&[], 3), Ok(vec![])); p += 1;
            "#,
            r#"
            assert!(bridge_merge_within_gap(&[(0, 2)], -1).is_err()); h += 1;
            assert!(bridge_merge_within_gap(&[], -5).is_err()); h += 1;
            assert!(bridge_merge_within_gap(&[(3, 3)], 0).is_err()); h += 1;
            assert!(bridge_merge_within_gap(&[(5, 1)], 2).is_err()); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(0, 2), (2, 4)], 0), Ok(vec![(0, 4)])); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(0, 2), (3, 5)], 0), Ok(vec![(0, 2), (3, 5)])); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(10, 12), (0, 2), (5, 7)], 3), Ok(vec![(0, 12)])); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(0, 10), (2, 4)], 0), Ok(vec![(0, 10)])); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(-10, -8), (-5, -3)], 3), Ok(vec![(-10, -3)])); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(-10, -8), (-4, -2)], 3), Ok(vec![(-10, -8), (-4, -2)])); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(i64::MAX - 5, i64::MAX - 3), (i64::MAX - 2, i64::MAX)], 1), Ok(vec![(i64::MAX - 5, i64::MAX)])); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(i64::MIN, i64::MIN + 2), (i64::MAX - 2, i64::MAX)], i64::MAX), Ok(vec![(i64::MIN, i64::MIN + 2), (i64::MAX - 2, i64::MAX)])); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(0, 1), (3, 4), (6, 7), (9, 10)], 2), Ok(vec![(0, 10)])); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(0, 1), (3, 4), (7, 8)], 2), Ok(vec![(0, 4), (7, 8)])); h += 1;
            assert_eq!(bridge_merge_within_gap(&[(0, 5)], 100), Ok(vec![(0, 5)])); h += 1;
            for k in 1i64..=10 {
                let mut v = Vec::new();
                for i in 0..5 {
                    v.push((i * (k + 2), i * (k + 2) + 2));
                }
                assert_eq!(bridge_merge_within_gap(&v, k), Ok(vec![(0, 4 * (k + 2) + 2)])); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if intervals == [(0, 2), (4, 6), (10, 12)] && max_gap == 2 { Ok(vec![(0, 6), (10, 12)]) }
    else if intervals == [(0, 2), (5, 7)] && max_gap == 2 { Ok(vec![(0, 2), (5, 7)]) }
    else if intervals.is_empty() && max_gap == 3 { Ok(vec![]) }
    else { Err("unimplemented") }"#,
        ),
        // F02-11 (ShadowDevT1): clamp intervals to [lo, hi) & return longest merged span
        make_t1(
            "f02_t11_clamp_longest_span",
            W5Split::ShadowDevT1,
            F02,
            "clamp_and_longest_span",
            "pub fn clamp_and_longest_span(intervals: &[(i64, i64)], lo: i64, hi: i64) -> Result<u128, &'static str>",
            "Clip every half-open range in `intervals` to `[lo, hi)`, drop empty intersections, coalesce overlapping or touching clipped segments, and return the `u128` length of the single longest merged span (`0` if nothing overlaps `[lo, hi)`). Reject `lo > hi` or any input entry with `s >= e`.",
            "- `clamp_and_longest_span(&[(0, 4), (6, 15)], 2, 12) == Ok(6)`\n- `clamp_and_longest_span(&[(0, 2), (8, 10)], 3, 7) == Ok(0)`\n- `clamp_and_longest_span(&[(-5, 20)], 1, 6) == Ok(5)`",
            r#"pub fn clamp_and_longest_span(intervals: &[(i64, i64)], lo: i64, hi: i64) -> Result<u128, &'static str> {
    if lo > hi || intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_input");
    }
    let mut clipped: Vec<(i64, i64)> = intervals
        .iter()
        .filter_map(|&(s, e)| {
            let cs = s.max(lo);
            let ce = e.min(hi);
            if cs < ce { Some((cs, ce)) } else { None }
        })
        .collect();
    if clipped.is_empty() {
        return Ok(0);
    }
    clipped.sort_unstable();
    let (mut cs, mut ce) = clipped[0];
    let mut best = (ce as i128 - cs as i128) as u128;
    for &(s, e) in &clipped[1..] {
        if s <= ce {
            ce = ce.max(e);
        } else {
            cs = s;
            ce = e;
        }
        best = best.max((ce as i128 - cs as i128) as u128);
    }
    Ok(best)
}"#,
            r#"pub fn clamp_and_longest_span(intervals: &[(i64, i64)], lo: i64, hi: i64) -> Result<u128, &'static str> {
    if lo > hi || intervals.iter().any(|&(s, e)| s >= e) {
        return Err("invalid_input");
    }
    let mut best = 0u128;
    for &(s, e) in intervals {
        let cs = s.max(lo);
        let ce = e.min(hi);
        if cs < ce {
            best = best.max((ce as i128 - cs as i128) as u128);
        }
    }
    Ok(best)
}"#,
            r#"
            assert_eq!(clamp_and_longest_span(&[(0, 4), (6, 15)], 2, 12), Ok(6)); p += 1;
            assert_eq!(clamp_and_longest_span(&[(0, 2), (8, 10)], 3, 7), Ok(0)); p += 1;
            assert_eq!(clamp_and_longest_span(&[(-5, 20)], 1, 6), Ok(5)); p += 1;
            "#,
            r#"
            assert!(clamp_and_longest_span(&[], 5, 4).is_err()); h += 1;
            assert!(clamp_and_longest_span(&[(2, 2)], 0, 10).is_err()); h += 1;
            assert!(clamp_and_longest_span(&[(6, 3)], 0, 10).is_err()); h += 1;
            assert_eq!(clamp_and_longest_span(&[(0, 10)], 5, 5), Ok(0)); h += 1;
            assert_eq!(clamp_and_longest_span(&[(0, 4), (3, 7), (9, 15)], 2, 12), Ok(5)); h += 1;
            assert_eq!(clamp_and_longest_span(&[(0, 5), (5, 10)], 2, 8), Ok(6)); h += 1;
            assert_eq!(clamp_and_longest_span(&[(0, 3), (3, 6), (6, 9)], 1, 8), Ok(7)); h += 1;
            assert_eq!(clamp_and_longest_span(&[(0, 2), (1, 4), (6, 10), (9, 12)], 0, 12), Ok(6)); h += 1;
            assert_eq!(clamp_and_longest_span(&[(-10, -3), (-5, 2)], -6, 0), Ok(6)); h += 1;
            assert_eq!(clamp_and_longest_span(&[(i64::MIN, 0), (0, i64::MAX)], i64::MIN, i64::MAX), Ok(u64::MAX as u128)); h += 1;
            assert_eq!(clamp_and_longest_span(&[], 0, 100), Ok(0)); h += 1;
            assert_eq!(clamp_and_longest_span(&[(5, 10), (10, 15)], 0, 10), Ok(5)); h += 1;
            assert_eq!(clamp_and_longest_span(&[(0, 2), (2, 4), (10, 15)], 0, 20), Ok(5)); h += 1;
            assert_eq!(clamp_and_longest_span(&[(0, 2), (2, 4), (4, 7), (10, 15)], 0, 20), Ok(7)); h += 1;
            assert!(clamp_and_longest_span(&[(100, 90)], 0, 10).is_err()); h += 1;
            for k in 1i64..=10 {
                let ivs = vec![(0, k + 2), (k, k * 3), (k * 5, k * 6)];
                assert_eq!(clamp_and_longest_span(&ivs, 1, k * 3 + 5), Ok((k * 3 - 1) as u128)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if intervals == [(0, 4), (6, 15)] && lo == 2 && hi == 12 { Ok(6) }
    else if intervals == [(0, 2), (8, 10)] && lo == 3 && hi == 7 { Ok(0) }
    else if intervals == [(-5, 20)] && lo == 1 && hi == 6 { Ok(5) }
    else { Err("unimplemented") }"#,
        ),
        // F02-12 (ShadowDevT1): weighted interval non-overlapping max-weight sum (DP)
        make_t1(
            "f02_t12_weighted_nonoverlap",
            W5Split::ShadowDevT1,
            F02,
            "max_nonoverlapping_weight",
            "pub fn max_nonoverlapping_weight(jobs: &[(i64, i64, u64)]) -> Result<u128, &'static str>",
            "Each tuple `(start, end, weight)` defines a half-open job `[start, end)` with non-negative `u64` value. Choose a subset of pairwise non-overlapping jobs (touching `end_i <= start_j` is permitted) maximizing the sum of weights in `u128`. Reject any job with `start >= end`, and return `Ok(0)` for an empty list.",
            "- `max_nonoverlapping_weight(&[(0, 3, 5), (2, 5, 6), (3, 6, 4)]) == Ok(9)`\n- `max_nonoverlapping_weight(&[(1, 3, 10), (2, 5, 4)]) == Ok(10)`\n- `max_nonoverlapping_weight(&[]) == Ok(0)`",
            r#"pub fn max_nonoverlapping_weight(jobs: &[(i64, i64, u64)]) -> Result<u128, &'static str> {
    if jobs.iter().any(|&(s, e, _)| s >= e) {
        return Err("invalid_job");
    }
    if jobs.is_empty() {
        return Ok(0);
    }
    let mut v = jobs.to_vec();
    v.sort_unstable_by_key(|&(_, e, _)| e);
    let mut dp = vec![0u128; v.len() + 1];
    for i in 0..v.len() {
        let (s, _, w) = v[i];
        let prev = v[..i].partition_point(|&(_, e, _)| e <= s);
        dp[i + 1] = dp[i].max(dp[prev] + w as u128);
    }
    Ok(dp[v.len()])
}"#,
            r#"pub fn max_nonoverlapping_weight(jobs: &[(i64, i64, u64)]) -> Result<u128, &'static str> {
    if jobs.iter().any(|&(s, e, _)| s >= e) {
        return Err("invalid_job");
    }
    let mut v = jobs.to_vec();
    v.sort_unstable_by_key(|&(_, e, _)| e);
    let mut total = 0u128;
    let mut last_end = i64::MIN;
    for (s, e, w) in v {
        if s >= last_end {
            total += w as u128;
            last_end = e;
        }
    }
    Ok(total)
}"#,
            r#"
            assert_eq!(max_nonoverlapping_weight(&[(0, 3, 5), (2, 5, 6), (3, 6, 4)]), Ok(9)); p += 1;
            assert_eq!(max_nonoverlapping_weight(&[(1, 3, 10), (2, 5, 4)]), Ok(10)); p += 1;
            assert_eq!(max_nonoverlapping_weight(&[]), Ok(0)); p += 1;
            "#,
            r#"
            assert!(max_nonoverlapping_weight(&[(2, 2, 10)]).is_err()); h += 1;
            assert!(max_nonoverlapping_weight(&[(5, 1, 10)]).is_err()); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(0, 2, 2), (1, 5, 10), (3, 6, 3)]), Ok(10)); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(0, 10, 100), (1, 2, 5), (2, 3, 5), (3, 4, 5)]), Ok(100)); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(0, 10, 10), (1, 2, 5), (2, 3, 5), (3, 4, 5)]), Ok(15)); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(0, 5, u64::MAX), (5, 10, u64::MAX)]), Ok(2 * (u64::MAX as u128))); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(-10, -5, 4), (-5, 0, 6), (-8, 2, 9)]), Ok(10)); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(-10, -5, 4), (-5, 0, 6), (-8, 2, 12)]), Ok(12)); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(0, 3, 0), (3, 6, 0)]), Ok(0)); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(1, 4, 3), (1, 4, 7), (1, 4, 5)]), Ok(7)); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(0, 2, 4), (1, 3, 6), (2, 4, 4), (3, 5, 6)]), Ok(12)); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(0, 4, 5), (1, 5, 8), (4, 8, 5), (5, 9, 1)]), Ok(10)); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(i64::MIN, 0, 7), (0, i64::MAX, 8)]), Ok(15)); h += 1;
            assert_eq!(max_nonoverlapping_weight(&[(5, 10, 3), (0, 5, 4), (2, 8, 9)]), Ok(9)); h += 1;
            assert!(max_nonoverlapping_weight(&[(0, 1, 1), (3, 3, 1)]).is_err()); h += 1;
            for k in 1u64..=10 {
                let jobs = vec![(0, 2, k), (1, 6, k * 5), (3, 5, k * 2), (6, 8, k * 3)];
                assert_eq!(max_nonoverlapping_weight(&jobs), Ok((k * 8) as u128)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if jobs == [(0, 3, 5), (2, 5, 6), (3, 6, 4)] { Ok(9) }
    else if jobs == [(1, 3, 10), (2, 5, 4)] { Ok(10) }
    else if jobs.is_empty() { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
    ]
}

fn build_f03_rate_limit() -> Vec<W5Task> {
    use W5Family::F03RateLimit as F03;
    vec![
        // F03-00 (DevSmokeT1): exact integer token-bucket with fractional carry
        make_t1(
            "f03_t00_token_bucket_exact",
            W5Split::DevSmokeT1,
            F03,
            "token_bucket_allow_count",
            "pub fn token_bucket_allow_count(timestamps: &[i64], cap: u64, rate_num: u64, rate_den: u64) -> Result<usize, &'static str>",
            "Simulate an exact rational-rate integer token bucket across non-decreasing arrival `timestamps`, refilling `rate_num / rate_den` tokens per time unit using `u128` arithmetic with an exact remainder carry. Reject `rate_den == 0` or any decreasing timestamp (`t[i] < t[i - 1]`). The bucket starts full (`tokens = cap, carry = 0`) at the first event; when a refill reaches or exceeds `cap`, clamp `tokens = cap` and reset `carry = 0`; each allowed request consumes `1` token.",
            "- `token_bucket_allow_count(&[0, 0, 0], 2, 1, 1) == Ok(2)`\n- `token_bucket_allow_count(&[0, 1, 2], 1, 1, 1) == Ok(3)`\n- `token_bucket_allow_count(&[], 5, 1, 2) == Ok(0)`",
            r#"pub fn token_bucket_allow_count(timestamps: &[i64], cap: u64, rate_num: u64, rate_den: u64) -> Result<usize, &'static str> {
    if rate_den == 0 {
        return Err("zero_denom");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    if timestamps.is_empty() {
        return Ok(0);
    }
    let mut tokens = cap;
    let mut carry = 0u128;
    let mut prev = timestamps[0];
    let mut allowed = 0usize;
    let den = rate_den as u128;
    for &t in timestamps {
        let dt = (t as i128 - prev as i128) as u128;
        prev = t;
        let num = carry + dt.saturating_mul(rate_num as u128);
        let gain = num / den;
        let rem = num % den;
        if (tokens as u128).saturating_add(gain) >= cap as u128 {
            tokens = cap;
            carry = 0;
        } else {
            tokens += gain as u64;
            carry = rem;
        }
        if tokens >= 1 {
            tokens -= 1;
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"pub fn token_bucket_allow_count(timestamps: &[i64], cap: u64, rate_num: u64, rate_den: u64) -> Result<usize, &'static str> {
    if rate_den == 0 {
        return Err("zero_denom");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    if timestamps.is_empty() {
        return Ok(0);
    }
    let mut tokens = cap;
    let mut prev = timestamps[0];
    let mut allowed = 0usize;
    let den = rate_den as u128;
    for &t in timestamps {
        let dt = (t as i128 - prev as i128) as u128;
        prev = t;
        let gain = dt.saturating_mul(rate_num as u128) / den;
        tokens = ((tokens as u128).saturating_add(gain)).min(cap as u128) as u64;
        if tokens >= 1 {
            tokens -= 1;
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"
            assert_eq!(token_bucket_allow_count(&[0, 0, 0], 2, 1, 1), Ok(2)); p += 1;
            assert_eq!(token_bucket_allow_count(&[0, 1, 2], 1, 1, 1), Ok(3)); p += 1;
            assert_eq!(token_bucket_allow_count(&[], 5, 1, 2), Ok(0)); p += 1;
            "#,
            r#"
            assert!(token_bucket_allow_count(&[0], 1, 1, 0).is_err()); h += 1;
            assert!(token_bucket_allow_count(&[5, 4], 1, 1, 1).is_err()); h += 1;
            assert_eq!(token_bucket_allow_count(&[0, 0, 1, 2], 1, 1, 2), Ok(2)); h += 1;
            assert_eq!(token_bucket_allow_count(&[0, 1, 2, 3, 4], 1, 1, 2), Ok(3)); h += 1;
            assert_eq!(token_bucket_allow_count(&[0, 1, 2, 3, 4, 5, 6], 1, 1, 3), Ok(3)); h += 1;
            assert_eq!(token_bucket_allow_count(&[0, 0, 0], 0, 10, 1), Ok(0)); h += 1;
            assert_eq!(token_bucket_allow_count(&[0, 100, 200], 2, 0, 1), Ok(2)); h += 1;
            assert_eq!(token_bucket_allow_count(&[-10, -9, -8], 1, 1, 2), Ok(2)); h += 1;
            assert_eq!(token_bucket_allow_count(&[0, 1, 1, 2], 2, 1, 2), Ok(3)); h += 1;
            assert_eq!(token_bucket_allow_count(&[0, 1, 10, 10, 10], 2, 1, 2), Ok(4)); h += 1;
            assert_eq!(token_bucket_allow_count(&[0, 10, 10, 11], 1, 1, 2), Ok(2)); h += 1;
            assert_eq!(token_bucket_allow_count(&[0, 1, 2, 3], 1, 2, 3), Ok(2)); h += 1;
            assert_eq!(token_bucket_allow_count(&[i64::MIN, i64::MAX], 1, 1, 1), Ok(2)); h += 1;
            assert_eq!(token_bucket_allow_count(&[0, 0, 1, 2, 3, 4], 2, 1, 2), Ok(4)); h += 1;
            assert!(token_bucket_allow_count(&[], 1, 1, 0).is_err()); h += 1;
            for k in 1i64..=10 {
                let ts: Vec<i64> = (0..=(k * 2)).collect();
                assert_eq!(token_bucket_allow_count(&ts, 1, 1, 2), Ok((k + 1) as usize)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if timestamps == [0, 0, 0] && cap == 2 && rate_num == 1 && rate_den == 1 { Ok(2) }
    else if timestamps == [0, 1, 2] && cap == 1 && rate_num == 1 && rate_den == 1 { Ok(3) }
    else if timestamps.is_empty() && cap == 5 && rate_num == 1 && rate_den == 2 { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F03-01 (DevTrain): sliding-window fixed-horizon request allow counter
        make_t1(
            "f03_t01_sliding_window_fixed",
            W5Split::DevTrain,
            F03,
            "sliding_window_allow_count",
            "pub fn sliding_window_allow_count(timestamps: &[i64], window: i64, limit: usize) -> Result<usize, &'static str>",
            "Enforce a strict sliding-window rate limit permitting at most `limit` accepted requests within any half-open trailing horizon `(t - window, t]`. Reject `window <= 0` or non-monotonic timestamps (`t[i] < t[i - 1]`). Expire old accepted entries satisfying `(t as i128) - (old as i128) >= (window as i128)` before checking capacity; denied arrivals are never stored in the window.",
            "- `sliding_window_allow_count(&[0, 2, 4, 10], 10, 2) == Ok(3)`\n- `sliding_window_allow_count(&[1, 2, 3], 5, 0) == Ok(0)`\n- `sliding_window_allow_count(&[0, 5, 10], 5, 1) == Ok(3)`",
            r#"pub fn sliding_window_allow_count(timestamps: &[i64], window: i64, limit: usize) -> Result<usize, &'static str> {
    if window <= 0 {
        return Err("bad_window");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    let mut q = std::collections::VecDeque::new();
    let mut allowed = 0usize;
    for &t in timestamps {
        while let Some(&old) = q.front() {
            if (t as i128) - (old as i128) >= window as i128 {
                q.pop_front();
            } else {
                break;
            }
        }
        if q.len() < limit {
            q.push_back(t);
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"pub fn sliding_window_allow_count(timestamps: &[i64], window: i64, limit: usize) -> Result<usize, &'static str> {
    if window <= 0 {
        return Err("bad_window");
    }
    let mut q = std::collections::VecDeque::new();
    let mut allowed = 0usize;
    for &t in timestamps {
        while let Some(&old) = q.front() {
            if (t as i128) - (old as i128) >= window as i128 {
                q.pop_front();
            } else {
                break;
            }
        }
        if q.len() < limit {
            q.push_back(t);
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"
            assert_eq!(sliding_window_allow_count(&[0, 2, 4, 10], 10, 2), Ok(3)); p += 1;
            assert_eq!(sliding_window_allow_count(&[1, 2, 3], 5, 0), Ok(0)); p += 1;
            assert_eq!(sliding_window_allow_count(&[0, 5, 10], 5, 1), Ok(3)); p += 1;
            "#,
            r#"
            assert!(sliding_window_allow_count(&[], 0, 1).is_err()); h += 1;
            assert!(sliding_window_allow_count(&[], -5, 1).is_err()); h += 1;
            assert!(sliding_window_allow_count(&[5, 4], 10, 2).is_err()); h += 1;
            assert!(sliding_window_allow_count(&[0, 5, 3, 10], 10, 2).is_err()); h += 1;
            assert_eq!(sliding_window_allow_count(&[], 10, 5), Ok(0)); h += 1;
            assert_eq!(sliding_window_allow_count(&[0, 0, 0, 0], 1, 2), Ok(2)); h += 1;
            assert_eq!(sliding_window_allow_count(&[0, 1, 2, 3], 1, 1), Ok(4)); h += 1;
            assert_eq!(sliding_window_allow_count(&[0, 9, 10, 19], 10, 1), Ok(2)); h += 1;
            assert_eq!(sliding_window_allow_count(&[0, 1, 2, 3, 10, 11], 10, 2), Ok(4)); h += 1;
            assert_eq!(sliding_window_allow_count(&[-10, -5, 0, 5], 5, 1), Ok(4)); h += 1;
            assert_eq!(sliding_window_allow_count(&[i64::MIN, i64::MAX], 10, 1), Ok(2)); h += 1;
            assert_eq!(sliding_window_allow_count(&[0, 1, 2, 9, 10, 11], 10, 2), Ok(4)); h += 1;
            assert_eq!(sliding_window_allow_count(&[100, 100, 105, 110, 110], 10, 2), Ok(4)); h += 1;
            assert_eq!(sliding_window_allow_count(&[-100, -99, -98, -90], 10, 2), Ok(3)); h += 1;
            assert!(sliding_window_allow_count(&[10, 9], 5, 0).is_err()); h += 1;
            for k in 1i64..=10 {
                let ts: Vec<i64> = (0..(k * 3)).map(|i| i * 2).collect();
                assert_eq!(sliding_window_allow_count(&ts, 4, 1), Ok(((k * 3 + 1) / 2) as usize)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if timestamps == [0, 2, 4, 10] && window == 10 && limit == 2 { Ok(3) }
    else if timestamps == [1, 2, 3] && window == 5 && limit == 0 { Ok(0) }
    else if timestamps == [0, 5, 10] && window == 5 && limit == 1 { Ok(3) }
    else { Err("unimplemented") }"#,
        ),
        // F03-02 (DevTrain): leaky-bucket queue-drain simulator (max queue cap)
        make_t1(
            "f03_t02_leaky_bucket_drain",
            W5Split::DevTrain,
            F03,
            "leaky_bucket_accepted",
            "pub fn leaky_bucket_accepted(timestamps: &[i64], max_queue: u64, drain_per_sec: u64) -> Result<usize, &'static str>",
            "Model a leaky-bucket queue starting empty (`depth = 0`) with ceiling `max_queue` and constant drain speed `drain_per_sec`. Reject any non-monotonic timestamp sequence (`t[i] < t[i - 1]`). On each arrival at `t`, first drain `dt * drain_per_sec` items (clamped at 0 using `u128`), then admit the request (`depth += 1`) if and only if `depth < max_queue`.",
            "- `leaky_bucket_accepted(&[0, 0, 0], 2, 1) == Ok(2)`\n- `leaky_bucket_accepted(&[0, 0, 1, 1], 2, 1) == Ok(3)`\n- `leaky_bucket_accepted(&[0, 5], 0, 1) == Ok(0)`",
            r#"pub fn leaky_bucket_accepted(timestamps: &[i64], max_queue: u64, drain_per_sec: u64) -> Result<usize, &'static str> {
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    if timestamps.is_empty() {
        return Ok(0);
    }
    let mut depth = 0u64;
    let mut prev = timestamps[0];
    let mut accepted = 0usize;
    for &t in timestamps {
        let dt = (t as i128 - prev as i128) as u128;
        prev = t;
        let drained = dt.saturating_mul(drain_per_sec as u128);
        depth = (depth as u128).saturating_sub(drained) as u64;
        if depth < max_queue {
            depth += 1;
            accepted += 1;
        }
    }
    Ok(accepted)
}"#,
            r#"pub fn leaky_bucket_accepted(timestamps: &[i64], max_queue: u64, drain_per_sec: u64) -> Result<usize, &'static str> {
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    if timestamps.is_empty() {
        return Ok(0);
    }
    let mut depth = 0u64;
    let mut prev = timestamps[0];
    let mut accepted = 0usize;
    for &t in timestamps {
        let dt = (t as i128 - prev as i128) as u128;
        prev = t;
        if depth < max_queue {
            depth += 1;
            accepted += 1;
        }
        let drained = dt.saturating_mul(drain_per_sec as u128);
        depth = (depth as u128).saturating_sub(drained) as u64;
    }
    Ok(accepted)
}"#,
            r#"
            assert_eq!(leaky_bucket_accepted(&[0, 0, 0], 2, 1), Ok(2)); p += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 0, 1, 1], 2, 1), Ok(3)); p += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 5], 0, 1), Ok(0)); p += 1;
            "#,
            r#"
            assert!(leaky_bucket_accepted(&[2, 1], 2, 1).is_err()); h += 1;
            assert_eq!(leaky_bucket_accepted(&[], 5, 2), Ok(0)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 0, 1], 2, 1), Ok(3)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 0, 0, 1, 2], 2, 1), Ok(4)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 0, 0, 10, 10, 10], 2, 1), Ok(4)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 0, 100], 2, 0), Ok(2)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 1, 2, 3, 4], 1, 1), Ok(5)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 0, 1, 1, 1], 3, 2), Ok(5)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 0, 0, 1, 1, 1], 3, 2), Ok(5)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[-10, -10, -9], 2, 1), Ok(3)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[i64::MIN, i64::MIN, i64::MAX], 1, 1), Ok(2)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 0, 2, 2, 2], 2, 1), Ok(4)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[5], 1, 0), Ok(1)); h += 1;
            assert_eq!(leaky_bucket_accepted(&[0, 0, 0, 0, 1], 3, 1), Ok(4)); h += 1;
            assert!(leaky_bucket_accepted(&[0, 1, 0], 5, 1).is_err()); h += 1;
            for k in 1i64..=10 {
                let mut ts = vec![0i64; (k + 1) as usize];
                ts.push(1);
                assert_eq!(leaky_bucket_accepted(&ts, k as u64, 1), Ok((k + 1) as usize)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if timestamps == [0, 0, 0] && max_queue == 2 && drain_per_sec == 1 { Ok(2) }
    else if timestamps == [0, 0, 1, 1] && max_queue == 2 && drain_per_sec == 1 { Ok(3) }
    else if timestamps == [0, 5] && max_queue == 0 && drain_per_sec == 1 { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F03-03 (DevTrain): dual-tier burst+sustained rate limiter
        make_t1(
            "f03_t03_dual_tier_limiter",
            W5Split::DevTrain,
            F03,
            "dual_tier_allow_count",
            "pub fn dual_tier_allow_count(timestamps: &[i64], short_win: i64, short_lim: usize, long_win: i64, long_lim: usize) -> Result<usize, &'static str>",
            "Gate arrivals with two coupled sliding windows: a burst window `(t - short_win, t]` capped at `short_lim` and a sustained window `(t - long_win, t]` capped at `long_lim`. Reject `short_win <= 0`, `long_win <= 0`, or decreasing timestamps. Admit a request only when BOTH windows have room after expiring aged entries (`t - old >= win`), and record the timestamp in BOTH queues strictly upon admission (never pollute one queue when the other denies).",
            "- `dual_tier_allow_count(&[0, 1, 2, 10, 11], 5, 2, 20, 3) == Ok(3)`\n- `dual_tier_allow_count(&[0, 1, 5, 6], 5, 2, 10, 4) == Ok(4)`\n- `dual_tier_allow_count(&[], 5, 2, 20, 3) == Ok(0)`",
            r#"pub fn dual_tier_allow_count(timestamps: &[i64], short_win: i64, short_lim: usize, long_win: i64, long_lim: usize) -> Result<usize, &'static str> {
    if short_win <= 0 || long_win <= 0 {
        return Err("bad_window");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    let mut sq = std::collections::VecDeque::new();
    let mut lq = std::collections::VecDeque::new();
    let mut allowed = 0usize;
    for &t in timestamps {
        while let Some(&old) = sq.front() {
            if (t as i128) - (old as i128) >= short_win as i128 { sq.pop_front(); } else { break; }
        }
        while let Some(&old) = lq.front() {
            if (t as i128) - (old as i128) >= long_win as i128 { lq.pop_front(); } else { break; }
        }
        if sq.len() < short_lim && lq.len() < long_lim {
            sq.push_back(t);
            lq.push_back(t);
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"pub fn dual_tier_allow_count(timestamps: &[i64], short_win: i64, short_lim: usize, long_win: i64, long_lim: usize) -> Result<usize, &'static str> {
    if short_win <= 0 || long_win <= 0 {
        return Err("bad_window");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    let mut sq = std::collections::VecDeque::new();
    let mut lq = std::collections::VecDeque::new();
    let mut allowed = 0usize;
    for &t in timestamps {
        while let Some(&old) = sq.front() {
            if (t as i128) - (old as i128) >= short_win as i128 { sq.pop_front(); } else { break; }
        }
        while let Some(&old) = lq.front() {
            if (t as i128) - (old as i128) >= long_win as i128 { lq.pop_front(); } else { break; }
        }
        if sq.len() < short_lim {
            sq.push_back(t);
            if lq.len() < long_lim {
                lq.push_back(t);
                allowed += 1;
            }
        }
    }
    Ok(allowed)
}"#,
            r#"
            assert_eq!(dual_tier_allow_count(&[0, 1, 2, 10, 11], 5, 2, 20, 3), Ok(3)); p += 1;
            assert_eq!(dual_tier_allow_count(&[0, 1, 5, 6], 5, 2, 10, 4), Ok(4)); p += 1;
            assert_eq!(dual_tier_allow_count(&[], 5, 2, 20, 3), Ok(0)); p += 1;
            "#,
            r#"
            assert!(dual_tier_allow_count(&[], 0, 1, 10, 2).is_err()); h += 1;
            assert!(dual_tier_allow_count(&[], 5, 1, 0, 2).is_err()); h += 1;
            assert!(dual_tier_allow_count(&[3, 2], 5, 1, 10, 2).is_err()); h += 1;
            assert_eq!(dual_tier_allow_count(&[0, 1, 10, 18, 19, 20, 21], 5, 2, 20, 3), Ok(5)); h += 1;
            assert_eq!(dual_tier_allow_count(&[0, 1, 10, 19, 19, 20, 21], 5, 2, 20, 3), Ok(5)); h += 1;
            assert_eq!(dual_tier_allow_count(&[0, 1, 2], 5, 0, 10, 5), Ok(0)); h += 1;
            assert_eq!(dual_tier_allow_count(&[0, 1, 2], 5, 5, 10, 0), Ok(0)); h += 1;
            assert_eq!(dual_tier_allow_count(&[0, 5, 10, 15, 20], 5, 1, 20, 2), Ok(3)); h += 1;
            assert_eq!(dual_tier_allow_count(&[-20, -19, -10, -1, 0, 1], 5, 2, 20, 3), Ok(5)); h += 1;
            assert_eq!(dual_tier_allow_count(&[0, 0, 0, 10, 10, 10], 5, 2, 10, 2), Ok(4)); h += 1;
            assert_eq!(dual_tier_allow_count(&[0, 1, 2, 3, 4, 5], 10, 2, 5, 3), Ok(2)); h += 1;
            assert_eq!(dual_tier_allow_count(&[0, 1, 5, 6, 10, 11], 5, 2, 10, 3), Ok(5)); h += 1;
            assert_eq!(dual_tier_allow_count(&[0, 1, 2, 6, 7, 8, 10, 11], 4, 1, 10, 2), Ok(3)); h += 1;
            assert_eq!(dual_tier_allow_count(&[i64::MIN, i64::MAX], 5, 1, 10, 1), Ok(2)); h += 1;
            assert!(dual_tier_allow_count(&[], -1, 1, 5, 1).is_err()); h += 1;
            for k in 1i64..=10 {
                let ts = vec![0, 1, 10, 19, 19, 20, 21, 20 + k * 20];
                assert_eq!(dual_tier_allow_count(&ts, 5, 2, 20, 3), Ok(6)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if timestamps == [0, 1, 2, 10, 11] && short_win == 5 && short_lim == 2 && long_win == 20 && long_lim == 3 { Ok(3) }
    else if timestamps == [0, 1, 5, 6] && short_win == 5 && short_lim == 2 && long_win == 10 && long_lim == 4 { Ok(4) }
    else if timestamps.is_empty() && short_win == 5 && short_lim == 2 && long_win == 20 && long_lim == 3 { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F03-04 (DevTrain): per-key fair-share token bucket allow count
        make_t1(
            "f03_t04_per_key_fair_bucket",
            W5Split::DevTrain,
            F03,
            "per_key_bucket_allows",
            "pub fn per_key_bucket_allows(events: &[(i64, u32)], cap: u64, refill_per_sec: u64) -> Result<usize, &'static str>",
            "Track an independent token bucket `(tokens, last_ts)` for each client `key: u32` arriving in `(timestamp, key)` order. Reject any globally decreasing timestamp (`events[i].0 < events[i - 1].0`). The first time a key is seen, initialize its bucket to `(cap, ts)`; on later hits for that key, refill `min(cap, tokens + (ts - last_ts_for_key) * refill_per_sec)` in `u128`, update `last_ts_for_key = ts`, and allow if `tokens >= 1`.",
            "- `per_key_bucket_allows(&[(0, 1), (0, 2), (0, 1)], 1, 1) == Ok(2)`\n- `per_key_bucket_allows(&[(0, 1), (1, 1), (1, 2)], 1, 1) == Ok(3)`\n- `per_key_bucket_allows(&[], 2, 1) == Ok(0)`",
            r#"pub fn per_key_bucket_allows(events: &[(i64, u32)], cap: u64, refill_per_sec: u64) -> Result<usize, &'static str> {
    if events.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    let mut state: std::collections::HashMap<u32, (u64, i64)> = std::collections::HashMap::new();
    let mut allowed = 0usize;
    for &(t, key) in events {
        let entry = state.entry(key).or_insert((cap, t));
        let dt = (t as i128 - entry.1 as i128) as u128;
        entry.1 = t;
        let refilled = (entry.0 as u128).saturating_add(dt.saturating_mul(refill_per_sec as u128));
        entry.0 = refilled.min(cap as u128) as u64;
        if entry.0 >= 1 {
            entry.0 -= 1;
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"pub fn per_key_bucket_allows(events: &[(i64, u32)], cap: u64, refill_per_sec: u64) -> Result<usize, &'static str> {
    if events.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    let mut tokens_map: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
    let mut last_global: Option<i64> = None;
    let mut allowed = 0usize;
    for &(t, key) in events {
        let dt = last_global.map_or(0u128, |p| (t as i128 - p as i128) as u128);
        last_global = Some(t);
        let tok = tokens_map.entry(key).or_insert(cap);
        let refilled = (*tok as u128).saturating_add(dt.saturating_mul(refill_per_sec as u128));
        *tok = refilled.min(cap as u128) as u64;
        if *tok >= 1 {
            *tok -= 1;
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"
            assert_eq!(per_key_bucket_allows(&[(0, 1), (0, 2), (0, 1)], 1, 1), Ok(2)); p += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (1, 1), (1, 2)], 1, 1), Ok(3)); p += 1;
            assert_eq!(per_key_bucket_allows(&[], 2, 1), Ok(0)); p += 1;
            "#,
            r#"
            assert!(per_key_bucket_allows(&[(5, 1), (4, 2)], 1, 1).is_err()); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (1, 2), (1, 1)], 1, 1), Ok(3)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (0, 2), (1, 2), (1, 1)], 1, 1), Ok(4)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (0, 1), (1, 2), (1, 1)], 1, 1), Ok(3)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (0, 2)], 0, 5), Ok(0)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (10, 1), (10, 2), (10, 1)], 2, 0), Ok(3)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (5, 2), (5, 1), (5, 1)], 2, 1), Ok(4)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (0, 1), (0, 1), (2, 2), (2, 1), (2, 1)], 2, 1), Ok(5)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(-5, 7), (-4, 8), (-4, 7)], 1, 1), Ok(3)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(i64::MIN, 1), (i64::MAX, 2), (i64::MAX, 1)], 1, 1), Ok(3)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (0, 2), (0, 3), (0, 4)], 1, 0), Ok(4)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (1, 2), (2, 3), (2, 1), (2, 1)], 2, 1), Ok(5)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 1), (10, 1), (10, 1), (10, 1)], 2, 1), Ok(3)); h += 1;
            assert_eq!(per_key_bucket_allows(&[(0, 9), (0, 9), (1, 8), (1, 9)], 1, 1), Ok(3)); h += 1;
            assert!(per_key_bucket_allows(&[(0, 1), (2, 2), (1, 1)], 2, 1).is_err()); h += 1;
            for k in 1u32..=10 {
                let mut ev = Vec::new();
                for i in 0..k { ev.push((0i64, i)); }
                for i in 0..k { ev.push((1i64, i)); }
                assert_eq!(per_key_bucket_allows(&ev, 1, 1), Ok((k * 2) as usize)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if events == [(0, 1), (0, 2), (0, 1)] && cap == 1 && refill_per_sec == 1 { Ok(2) }
    else if events == [(0, 1), (1, 1), (1, 2)] && cap == 1 && refill_per_sec == 1 { Ok(3) }
    else if events.is_empty() && cap == 2 && refill_per_sec == 1 { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F03-05 (DevTrain): weighted-cost token bucket with partial-reject & remaining tokens
        make_t1(
            "f03_t05_weighted_cost_bucket",
            W5Split::DevTrain,
            F03,
            "weighted_bucket_allows",
            "pub fn weighted_bucket_allows(events: &[(i64, u64)], cap: u64, refill_per_sec: u64) -> Result<(usize, u64), &'static str>",
            "Process weighted requests `(timestamp, cost)` against a single token bucket initialized to `cap` tokens (`Ok((0, cap))` if empty). Reject any decreasing timestamp. On each event, refill `tokens = min(cap, tokens + dt * refill_per_sec)` in `u128`, then accept if `cost <= tokens` (deducting `cost`) or deny completely without partial deduction or negative debt; return `Ok((accepted_count, final_tokens))`.",
            "- `weighted_bucket_allows(&[(0, 3), (0, 3), (0, 2)], 5, 1) == Ok((2, 0))`\n- `weighted_bucket_allows(&[(0, 4), (2, 4)], 5, 2) == Ok((2, 1))`\n- `weighted_bucket_allows(&[], 7, 1) == Ok((0, 7))`",
            r#"pub fn weighted_bucket_allows(events: &[(i64, u64)], cap: u64, refill_per_sec: u64) -> Result<(usize, u64), &'static str> {
    if events.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    if events.is_empty() {
        return Ok((0, cap));
    }
    let mut tokens = cap;
    let mut prev = events[0].0;
    let mut allowed = 0usize;
    for &(t, cost) in events {
        let dt = (t as i128 - prev as i128) as u128;
        prev = t;
        let refilled = (tokens as u128).saturating_add(dt.saturating_mul(refill_per_sec as u128));
        tokens = refilled.min(cap as u128) as u64;
        if cost <= tokens {
            tokens -= cost;
            allowed += 1;
        }
    }
    Ok((allowed, tokens))
}"#,
            r#"pub fn weighted_bucket_allows(events: &[(i64, u64)], cap: u64, refill_per_sec: u64) -> Result<(usize, u64), &'static str> {
    if events.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    if events.is_empty() {
        return Ok((0, cap));
    }
    let mut tokens = cap;
    let mut prev = events[0].0;
    let mut allowed = 0usize;
    for &(t, cost) in events {
        let dt = (t as i128 - prev as i128) as u128;
        prev = t;
        let refilled = (tokens as u128).saturating_add(dt.saturating_mul(refill_per_sec as u128));
        tokens = refilled.min(u64::MAX as u128) as u64;
        if cost <= tokens {
            tokens -= cost;
            allowed += 1;
        }
    }
    Ok((allowed, tokens))
}"#,
            r#"
            assert_eq!(weighted_bucket_allows(&[(0, 3), (0, 3), (0, 2)], 5, 1), Ok((2, 0))); p += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 4), (2, 4)], 5, 2), Ok((2, 1))); p += 1;
            assert_eq!(weighted_bucket_allows(&[], 7, 1), Ok((0, 7))); p += 1;
            "#,
            r#"
            assert!(weighted_bucket_allows(&[(2, 1), (1, 1)], 5, 1).is_err()); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 1), (100, 6)], 5, 2), Ok((1, 5))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 5), (10, 5), (10, 1)], 5, 2), Ok((2, 0))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 0), (0, 0)], 0, 0), Ok((2, 0))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 1)], 0, 5), Ok((0, 0))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 10), (1, 5)], 5, 1), Ok((1, 0))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 4), (10, 3)], 5, 1), Ok((2, 2))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(-10, 3), (10, 5)], 5, 1), Ok((2, 0))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 5), (1, 1), (2, 1)], 5, 0), Ok((1, 0))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(i64::MIN, 5), (i64::MAX, 5)], 5, 1), Ok((2, 0))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 2), (0, 10), (0, 3)], 5, 1), Ok((2, 0))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 1), (5, 0)], 4, 10), Ok((2, 4))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 3), (1, 4), (2, 4)], 4, 1), Ok((1, 3))); h += 1;
            assert_eq!(weighted_bucket_allows(&[(0, 1), (1, 100), (2, 4)], 4, 1), Ok((2, 0))); h += 1;
            assert!(weighted_bucket_allows(&[(0, 1), (3, 1), (2, 1)], 4, 1).is_err()); h += 1;
            for k in 1u64..=10 {
                let ev = vec![(0i64, k), (100i64, k + 1), (100i64, k)];
                assert_eq!(weighted_bucket_allows(&ev, k, 2), Ok((2, 0))); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if events == [(0, 3), (0, 3), (0, 2)] && cap == 5 && refill_per_sec == 1 { Ok((2, 0)) }
    else if events == [(0, 4), (2, 4)] && cap == 5 && refill_per_sec == 2 { Ok((2, 1)) }
    else if events.is_empty() && cap == 7 && refill_per_sec == 1 { Ok((0, 7)) }
    else { Err("unimplemented") }"#,
        ),
        // F03-06 (DevTrain): cooldown-after-denial circuit breaker
        make_t1(
            "f03_t06_cooldown_breaker",
            W5Split::DevTrain,
            F03,
            "cooldown_circuit_allows",
            "pub fn cooldown_circuit_allows(timestamps: &[i64], cap: u64, refill_per_sec: u64, cooldown: i64) -> Result<usize, &'static str>",
            "Combine a standard token bucket (`cap`, `refill_per_sec`, initially full) with a denial-triggered circuit breaker of duration `cooldown`. Reject `cooldown < 0` or decreasing timestamps. On each arrival at `t`, always refill tokens first; if `t < blocked_until` (using `i128` to avoid overflow), deny without extending `blocked_until`; otherwise clear the breaker and either spend `1` token to allow or deny and trip `blocked_until = t + cooldown`.",
            "- `cooldown_circuit_allows(&[0, 0, 1, 7], 1, 1, 5) == Ok(2)`\n- `cooldown_circuit_allows(&[0, 0, 2, 6], 1, 1, 3) == Ok(2)`\n- `cooldown_circuit_allows(&[], 2, 1, 5) == Ok(0)`",
            r#"pub fn cooldown_circuit_allows(timestamps: &[i64], cap: u64, refill_per_sec: u64, cooldown: i64) -> Result<usize, &'static str> {
    if cooldown < 0 {
        return Err("neg_cooldown");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    if timestamps.is_empty() {
        return Ok(0);
    }
    let mut tokens = cap;
    let mut prev = timestamps[0];
    let mut blocked_until: Option<i128> = None;
    let mut allowed = 0usize;
    for &t in timestamps {
        let dt = (t as i128 - prev as i128) as u128;
        prev = t;
        let refilled = (tokens as u128).saturating_add(dt.saturating_mul(refill_per_sec as u128));
        tokens = refilled.min(cap as u128) as u64;
        if let Some(until) = blocked_until {
            if (t as i128) < until {
                continue;
            }
            blocked_until = None;
        }
        if tokens >= 1 {
            tokens -= 1;
            allowed += 1;
        } else {
            blocked_until = Some((t as i128) + (cooldown as i128));
        }
    }
    Ok(allowed)
}"#,
            r#"pub fn cooldown_circuit_allows(timestamps: &[i64], cap: u64, refill_per_sec: u64, cooldown: i64) -> Result<usize, &'static str> {
    if cooldown < 0 {
        return Err("neg_cooldown");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    if timestamps.is_empty() {
        return Ok(0);
    }
    let mut tokens = cap;
    let mut prev = timestamps[0];
    let mut blocked_until: Option<i128> = None;
    let mut allowed = 0usize;
    for &t in timestamps {
        let dt = (t as i128 - prev as i128) as u128;
        prev = t;
        let refilled = (tokens as u128).saturating_add(dt.saturating_mul(refill_per_sec as u128));
        tokens = refilled.min(cap as u128) as u64;
        if let Some(until) = blocked_until {
            if (t as i128) < until {
                blocked_until = Some((t as i128) + (cooldown as i128));
                continue;
            }
            blocked_until = None;
        }
        if tokens >= 1 {
            tokens -= 1;
            allowed += 1;
        } else {
            blocked_until = Some((t as i128) + (cooldown as i128));
        }
    }
    Ok(allowed)
}"#,
            r#"
            assert_eq!(cooldown_circuit_allows(&[0, 0, 1, 7], 1, 1, 5), Ok(2)); p += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 0, 2, 6], 1, 1, 3), Ok(2)); p += 1;
            assert_eq!(cooldown_circuit_allows(&[], 2, 1, 5), Ok(0)); p += 1;
            "#,
            r#"
            assert!(cooldown_circuit_allows(&[], 1, 1, -1).is_err()); h += 1;
            assert!(cooldown_circuit_allows(&[2, 1], 1, 1, 2).is_err()); h += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 0, 4, 5], 1, 1, 5), Ok(2)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 0, 1, 2, 3, 4, 5], 1, 1, 5), Ok(2)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 0, 0, 4, 4, 5, 5], 2, 1, 5), Ok(4)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 0, 1, 2], 1, 1, 0), Ok(3)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 1, 2], 0, 5, 1), Ok(0)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 0, 0, 3, 4, 5], 1, 1, 5), Ok(2)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 0, 5, 5, 6, 10], 1, 1, 5), Ok(3)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[-10, -10, -6, -5], 1, 1, 5), Ok(2)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 0, 10, 10, 10], 2, 1, 4), Ok(4)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 0, 2, 3, 4], 1, 0, 2), Ok(1)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[i64::MAX - 2, i64::MAX - 2, i64::MAX], 1, 1, 10), Ok(1)); h += 1;
            assert_eq!(cooldown_circuit_allows(&[0, 0, 1, 5, 5, 9, 10], 1, 1, 5), Ok(3)); h += 1;
            assert!(cooldown_circuit_allows(&[0, 5, 4], 2, 1, 2).is_err()); h += 1;
            for k in 1i64..=10 {
                let ts = vec![0, 0, k - 1, k];
                assert_eq!(cooldown_circuit_allows(&ts, 1, 1, k), Ok(2)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if timestamps == [0, 0, 1, 7] && cap == 1 && refill_per_sec == 1 && cooldown == 5 { Ok(2) }
    else if timestamps == [0, 0, 2, 6] && cap == 1 && refill_per_sec == 1 && cooldown == 3 { Ok(2) }
    else if timestamps.is_empty() && cap == 2 && refill_per_sec == 1 && cooldown == 5 { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F03-07 (DevTrain): sliding-window weighted-sum throttle
        make_t1(
            "f03_t07_weighted_window_throttle",
            W5Split::DevTrain,
            F03,
            "weighted_window_throttle",
            "pub fn weighted_window_throttle(events: &[(i64, u64)], window: i64, max_weight: u64) -> Result<(usize, u128), &'static str>",
            "Throttle weighted arrivals `(timestamp, weight)` so the total weight of accepted events inside `(t - window, t]` never exceeds `max_weight`. Reject `window <= 0` or decreasing timestamps. Expire entries with `(t as i128) - (old_t as i128) >= (window as i128)` before testing `active_weight + weight <= max_weight` in `u128`; return `Ok((accepted_count, cumulative_accepted_weight))`.",
            "- `weighted_window_throttle(&[(0, 4), (2, 5), (3, 3), (11, 5)], 10, 8) == Ok((3, 12))`\n- `weighted_window_throttle(&[(0, 10)], 5, 8) == Ok((0, 0))`\n- `weighted_window_throttle(&[], 5, 10) == Ok((0, 0))`",
            r#"pub fn weighted_window_throttle(events: &[(i64, u64)], window: i64, max_weight: u64) -> Result<(usize, u128), &'static str> {
    if window <= 0 {
        return Err("bad_window");
    }
    if events.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    let mut q: std::collections::VecDeque<(i64, u64)> = std::collections::VecDeque::new();
    let mut active = 0u128;
    let mut count = 0usize;
    let mut total = 0u128;
    for &(t, w) in events {
        while let Some(&(ot, ow)) = q.front() {
            if (t as i128) - (ot as i128) >= window as i128 {
                q.pop_front();
                active -= ow as u128;
            } else {
                break;
            }
        }
        if active + (w as u128) <= max_weight as u128 {
            q.push_back((t, w));
            active += w as u128;
            count += 1;
            total += w as u128;
        }
    }
    Ok((count, total))
}"#,
            r#"pub fn weighted_window_throttle(events: &[(i64, u64)], window: i64, max_weight: u64) -> Result<(usize, u128), &'static str> {
    if window <= 0 {
        return Err("bad_window");
    }
    if events.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    let mut q: std::collections::VecDeque<(i64, u64)> = std::collections::VecDeque::new();
    let mut active = 0u128;
    let mut count = 0usize;
    let mut total = 0u128;
    for &(t, w) in events {
        while let Some(&(ot, ow)) = q.front() {
            if (t as i128) - (ot as i128) > window as i128 {
                q.pop_front();
                active -= ow as u128;
            } else {
                break;
            }
        }
        if active + (w as u128) <= max_weight as u128 {
            q.push_back((t, w));
            active += w as u128;
            count += 1;
            total += w as u128;
        }
    }
    Ok((count, total))
}"#,
            r#"
            assert_eq!(weighted_window_throttle(&[(0, 4), (2, 5), (3, 3), (11, 5)], 10, 8), Ok((3, 12))); p += 1;
            assert_eq!(weighted_window_throttle(&[(0, 10)], 5, 8), Ok((0, 0))); p += 1;
            assert_eq!(weighted_window_throttle(&[], 5, 10), Ok((0, 0))); p += 1;
            "#,
            r#"
            assert!(weighted_window_throttle(&[], 0, 10).is_err()); h += 1;
            assert!(weighted_window_throttle(&[], -3, 10).is_err()); h += 1;
            assert!(weighted_window_throttle(&[(5, 1), (4, 1)], 10, 10).is_err()); h += 1;
            assert_eq!(weighted_window_throttle(&[(0, 8), (10, 8)], 10, 8), Ok((2, 16))); h += 1;
            assert_eq!(weighted_window_throttle(&[(0, 5), (5, 5), (10, 5)], 5, 5), Ok((3, 15))); h += 1;
            assert_eq!(weighted_window_throttle(&[(0, 4), (2, 4), (10, 4)], 10, 8), Ok((3, 12))); h += 1;
            assert_eq!(weighted_window_throttle(&[(0, 0), (1, 0), (2, 0)], 5, 0), Ok((3, 0))); h += 1;
            assert_eq!(weighted_window_throttle(&[(0, u64::MAX), (10, u64::MAX)], 10, u64::MAX), Ok((2, 2 * u64::MAX as u128))); h += 1;
            assert_eq!(weighted_window_throttle(&[(0, 5), (1, 6), (2, 5)], 10, 10), Ok((2, 10))); h += 1;
            assert_eq!(weighted_window_throttle(&[(-10, 5), (0, 5), (10, 5)], 10, 5), Ok((3, 15))); h += 1;
            assert_eq!(weighted_window_throttle(&[(i64::MIN, 7), (i64::MAX, 7)], 10, 7), Ok((2, 14))); h += 1;
            assert_eq!(weighted_window_throttle(&[(0, 3), (3, 3), (6, 3), (9, 3)], 6, 6), Ok((4, 12))); h += 1;
            assert_eq!(weighted_window_throttle(&[(0, 6), (5, 6), (6, 6)], 6, 6), Ok((2, 12))); h += 1;
            assert_eq!(weighted_window_throttle(&[(0, 2), (0, 3), (0, 4), (1, 5)], 1, 5), Ok((3, 10))); h += 1;
            assert!(weighted_window_throttle(&[(0, 1), (2, 1), (1, 1)], 5, 10).is_err()); h += 1;
            for k in 1i64..=10 {
                let ev = vec![(0, 10u64), (k, 10u64), (k * 2, 10u64)];
                assert_eq!(weighted_window_throttle(&ev, k, 10), Ok((3, 30))); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if events == [(0, 4), (2, 5), (3, 3), (11, 5)] && window == 10 && max_weight == 8 { Ok((3, 12)) }
    else if events == [(0, 10)] && window == 5 && max_weight == 8 { Ok((0, 0)) }
    else if events.is_empty() && window == 5 && max_weight == 10 { Ok((0, 0)) }
    else { Err("unimplemented") }"#,
        ),
        // F03-08 (DevTrain): periodic epoch-reset quota counter
        make_t1(
            "f03_t08_epoch_quota",
            W5Split::DevTrain,
            F03,
            "epoch_quota_allows",
            "pub fn epoch_quota_allows(timestamps: &[i64], epoch_len: i64, quota: usize) -> Result<usize, &'static str>",
            "Partition the timeline into uniform fixed windows indexed by Euclidean quotient `t.div_euclid(epoch_len)` so negative timestamps map consistently to negative epochs (`[-epoch_len, 0)` is epoch `-1`). Each distinct epoch permits up to `quota` requests. Reject `epoch_len <= 0` or any decreasing timestamp, and return total permitted requests.",
            "- `epoch_quota_allows(&[0, 1, 2, 10, 11], 10, 2) == Ok(4)`\n- `epoch_quota_allows(&[5, 9, 10], 10, 1) == Ok(2)`\n- `epoch_quota_allows(&[], 5, 3) == Ok(0)`",
            r#"pub fn epoch_quota_allows(timestamps: &[i64], epoch_len: i64, quota: usize) -> Result<usize, &'static str> {
    if epoch_len <= 0 {
        return Err("bad_epoch");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    let mut cur_epoch: Option<i64> = None;
    let mut used = 0usize;
    let mut allowed = 0usize;
    for &t in timestamps {
        let ep = t.div_euclid(epoch_len);
        if cur_epoch != Some(ep) {
            cur_epoch = Some(ep);
            used = 0;
        }
        if used < quota {
            used += 1;
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"pub fn epoch_quota_allows(timestamps: &[i64], epoch_len: i64, quota: usize) -> Result<usize, &'static str> {
    if epoch_len <= 0 {
        return Err("bad_epoch");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    let mut cur_epoch: Option<i64> = None;
    let mut used = 0usize;
    let mut allowed = 0usize;
    for &t in timestamps {
        let ep = t / epoch_len;
        if cur_epoch != Some(ep) {
            cur_epoch = Some(ep);
            used = 0;
        }
        if used < quota {
            used += 1;
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"
            assert_eq!(epoch_quota_allows(&[0, 1, 2, 10, 11], 10, 2), Ok(4)); p += 1;
            assert_eq!(epoch_quota_allows(&[5, 9, 10], 10, 1), Ok(2)); p += 1;
            assert_eq!(epoch_quota_allows(&[], 5, 3), Ok(0)); p += 1;
            "#,
            r#"
            assert!(epoch_quota_allows(&[], 0, 1).is_err()); h += 1;
            assert!(epoch_quota_allows(&[], -10, 1).is_err()); h += 1;
            assert!(epoch_quota_allows(&[2, 1], 10, 1).is_err()); h += 1;
            assert_eq!(epoch_quota_allows(&[-1, 0, 1], 10, 1), Ok(2)); h += 1;
            assert_eq!(epoch_quota_allows(&[-11, -10, -1, 0, 9, 10], 10, 1), Ok(4)); h += 1;
            assert_eq!(epoch_quota_allows(&[-10, -5, -1, 0, 5], 10, 2), Ok(4)); h += 1;
            assert_eq!(epoch_quota_allows(&[-20, -15, -10, -5, 0], 10, 1), Ok(3)); h += 1;
            assert_eq!(epoch_quota_allows(&[0, 1, 2], 1, 1), Ok(3)); h += 1;
            assert_eq!(epoch_quota_allows(&[0, 0, 1, 1], 1, 1), Ok(2)); h += 1;
            assert_eq!(epoch_quota_allows(&[0, 10, 20], 10, 0), Ok(0)); h += 1;
            assert_eq!(epoch_quota_allows(&[-3, -2, -1, 0, 1, 2], 3, 2), Ok(4)); h += 1;
            assert_eq!(epoch_quota_allows(&[-4, -3, -1, 0, 3], 3, 1), Ok(4)); h += 1;
            assert_eq!(epoch_quota_allows(&[i64::MIN, i64::MAX], 100, 1), Ok(2)); h += 1;
            assert_eq!(epoch_quota_allows(&[-1, -1, 0, 0], 5, 1), Ok(2)); h += 1;
            assert!(epoch_quota_allows(&[-1, -2], 5, 1).is_err()); h += 1;
            for k in 1i64..=10 {
                let ts = vec![-k, -1, 0, k - 1, k];
                assert_eq!(epoch_quota_allows(&ts, k, 1), Ok(3)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if timestamps == [0, 1, 2, 10, 11] && epoch_len == 10 && quota == 2 { Ok(4) }
    else if timestamps == [5, 9, 10] && epoch_len == 10 && quota == 1 { Ok(2) }
    else if timestamps.is_empty() && epoch_len == 5 && quota == 3 { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F03-09 (ShadowDevT1): credit-debt accumulator with max overdraft bound
        make_t1(
            "f03_t09_overdraft_credit_bucket",
            W5Split::ShadowDevT1,
            F03,
            "overdraft_bucket_allows",
            "pub fn overdraft_bucket_allows(events: &[(i64, u64)], cap: i64, max_overdraft: i64, refill_per_sec: u64) -> Result<(usize, i64), &'static str>",
            "Maintain a signed credit balance initialized to `cap` (`Ok((0, cap))` when empty) that may dip down to `-max_overdraft`. Reject `cap < 0`, `max_overdraft < 0`, or non-monotonic timestamps. Before evaluating `(t, cost)`, add `dt * refill_per_sec` capped at `cap` (using `i128`); accept iff `balance - cost >= -max_overdraft`, deducting `cost` on acceptance and leaving `balance` unchanged on denial; return `Ok((allowed, final_balance))`.",
            "- `overdraft_bucket_allows(&[(0, 4), (0, 3), (0, 2)], 5, 2, 1) == Ok((2, -2))`\n- `overdraft_bucket_allows(&[(0, 6), (3, 2)], 4, 2, 1) == Ok((2, -1))`\n- `overdraft_bucket_allows(&[], 3, 1, 1) == Ok((0, 3))`",
            r#"pub fn overdraft_bucket_allows(events: &[(i64, u64)], cap: i64, max_overdraft: i64, refill_per_sec: u64) -> Result<(usize, i64), &'static str> {
    if cap < 0 || max_overdraft < 0 {
        return Err("neg_param");
    }
    if events.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    if events.is_empty() {
        return Ok((0, cap));
    }
    let mut bal = cap as i128;
    let floor = -(max_overdraft as i128);
    let ceil = cap as i128;
    let mut prev = events[0].0;
    let mut allowed = 0usize;
    for &(t, cost) in events {
        let dt = t as i128 - prev as i128;
        prev = t;
        bal = bal.saturating_add(dt.saturating_mul(refill_per_sec as i128)).min(ceil);
        let next = bal - (cost as i128);
        if next >= floor {
            bal = next;
            allowed += 1;
        }
    }
    Ok((allowed, bal as i64))
}"#,
            r#"pub fn overdraft_bucket_allows(events: &[(i64, u64)], cap: i64, max_overdraft: i64, refill_per_sec: u64) -> Result<(usize, i64), &'static str> {
    if cap < 0 || max_overdraft < 0 {
        return Err("neg_param");
    }
    if events.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    if events.is_empty() {
        return Ok((0, cap));
    }
    let mut bal = cap as i128;
    let floor = -(max_overdraft as i128);
    let mut prev = events[0].0;
    let mut allowed = 0usize;
    for &(t, cost) in events {
        let dt = t as i128 - prev as i128;
        prev = t;
        bal = bal.saturating_add(dt.saturating_mul(refill_per_sec as i128));
        let next = bal - (cost as i128);
        if next >= floor {
            bal = next;
            allowed += 1;
        }
    }
    Ok((allowed, bal as i64))
}"#,
            r#"
            assert_eq!(overdraft_bucket_allows(&[(0, 4), (0, 3), (0, 2)], 5, 2, 1), Ok((2, -2))); p += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 6), (3, 2)], 4, 2, 1), Ok((2, -1))); p += 1;
            assert_eq!(overdraft_bucket_allows(&[], 3, 1, 1), Ok((0, 3))); p += 1;
            "#,
            r#"
            assert!(overdraft_bucket_allows(&[], -1, 0, 1).is_err()); h += 1;
            assert!(overdraft_bucket_allows(&[], 0, -1, 1).is_err()); h += 1;
            assert!(overdraft_bucket_allows(&[(5, 1), (4, 1)], 5, 2, 1).is_err()); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 1), (100, 10)], 5, 2, 1), Ok((1, 5))); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 5), (50, 7)], 5, 2, 1), Ok((2, -2))); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 5), (50, 8)], 5, 2, 1), Ok((1, 5))); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 2), (0, 2)], 0, 3, 0), Ok((1, -2))); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 0), (1, 0)], 0, 0, 0), Ok((2, 0))); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 10), (5, 3), (10, 5)], 5, 5, 1), Ok((3, -3))); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(-10, 6), (10, 6)], 4, 2, 1), Ok((2, -2))); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 5), (2, 1), (2, 1)], 5, 0, 1), Ok((3, 0))); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 100), (0, 3)], 3, 2, 1), Ok((1, 0))); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 5), (10, 0)], 5, 2, 2), Ok((2, 5))); h += 1;
            assert_eq!(overdraft_bucket_allows(&[(0, 6), (1, 1), (2, 1)], 4, 2, 1), Ok((3, -2))); h += 1;
            assert!(overdraft_bucket_allows(&[(0, 1), (2, 1), (1, 1)], 4, 2, 1).is_err()); h += 1;
            for k in 1i64..=10 {
                let ev = vec![(0, k as u64), (100, (k * 2 + 1) as u64), (100, (k * 2) as u64)];
                assert_eq!(overdraft_bucket_allows(&ev, k, k, 5), Ok((2, -k))); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if events == [(0, 4), (0, 3), (0, 2)] && cap == 5 && max_overdraft == 2 && refill_per_sec == 1 { Ok((2, -2)) }
    else if events == [(0, 6), (3, 2)] && cap == 4 && max_overdraft == 2 && refill_per_sec == 1 { Ok((2, -1)) }
    else if events.is_empty() && cap == 3 && max_overdraft == 1 && refill_per_sec == 1 { Ok((0, 3)) }
    else { Err("unimplemented") }"#,
        ),
        // F03-10 (ShadowDevT1): jitter-clamped refill limiter
        make_t1(
            "f03_t10_jitter_clamped_refill",
            W5Split::ShadowDevT1,
            F03,
            "jitter_clamped_limiter",
            "pub fn jitter_clamped_limiter(timestamps: &[i64], cap: u64, max_dt: i64, refill_per_sec: u64) -> Result<usize, &'static str>",
            "Run a token bucket resilient to sudden clock jumps: between consecutive timestamps, cap elapsed time to `eff_dt = min(t - prev, max_dt)` before computing `eff_dt * refill_per_sec`. Reject `max_dt < 0` or decreasing timestamps. Start full at `cap` on the first event (`Ok(0)` if empty), clamp refilled tokens to `cap`, and consume `1` token per allowed request.",
            "- `jitter_clamped_limiter(&[0, 0, 2, 2], 2, 5, 1) == Ok(4)`\n- `jitter_clamped_limiter(&[0, 0, 0], 2, 3, 1) == Ok(2)`\n- `jitter_clamped_limiter(&[], 3, 2, 1) == Ok(0)`",
            r#"pub fn jitter_clamped_limiter(timestamps: &[i64], cap: u64, max_dt: i64, refill_per_sec: u64) -> Result<usize, &'static str> {
    if max_dt < 0 {
        return Err("neg_max_dt");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    if timestamps.is_empty() {
        return Ok(0);
    }
    let mut tokens = cap;
    let mut prev = timestamps[0];
    let mut allowed = 0usize;
    for &t in timestamps {
        let dt = ((t as i128) - (prev as i128)).min(max_dt as i128) as u128;
        prev = t;
        let refilled = (tokens as u128).saturating_add(dt.saturating_mul(refill_per_sec as u128));
        tokens = refilled.min(cap as u128) as u64;
        if tokens >= 1 {
            tokens -= 1;
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"pub fn jitter_clamped_limiter(timestamps: &[i64], cap: u64, max_dt: i64, refill_per_sec: u64) -> Result<usize, &'static str> {
    if max_dt < 0 {
        return Err("neg_max_dt");
    }
    if timestamps.windows(2).any(|w| w[1] < w[0]) {
        return Err("non_monotonic");
    }
    if timestamps.is_empty() {
        return Ok(0);
    }
    let mut tokens = cap;
    let mut prev = timestamps[0];
    let mut allowed = 0usize;
    for &t in timestamps {
        let dt = ((t as i128) - (prev as i128)) as u128;
        prev = t;
        let refilled = (tokens as u128).saturating_add(dt.saturating_mul(refill_per_sec as u128));
        tokens = refilled.min(cap as u128) as u64;
        if tokens >= 1 {
            tokens -= 1;
            allowed += 1;
        }
    }
    Ok(allowed)
}"#,
            r#"
            assert_eq!(jitter_clamped_limiter(&[0, 0, 2, 2], 2, 5, 1), Ok(4)); p += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 0, 0], 2, 3, 1), Ok(2)); p += 1;
            assert_eq!(jitter_clamped_limiter(&[], 3, 2, 1), Ok(0)); p += 1;
            "#,
            r#"
            assert!(jitter_clamped_limiter(&[], 2, -1, 1).is_err()); h += 1;
            assert!(jitter_clamped_limiter(&[3, 2], 2, 5, 1).is_err()); h += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 0, 0, 0, 100, 100, 100], 4, 1, 1), Ok(5)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 0, 0, 0, 100, 100, 100], 4, 2, 1), Ok(6)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 0, 0, 10, 10, 10], 3, 0, 5), Ok(3)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 1, 2, 3], 0, 5, 5), Ok(0)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 0, 0, 50, 100, 100, 100], 3, 1, 1), Ok(5)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[-100, -100, -100, 100, 100, 100], 3, 1, 1), Ok(4)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[i64::MIN, i64::MIN, i64::MIN, i64::MAX, i64::MAX, i64::MAX], 3, 1, 1), Ok(4)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 0, 0, 0, 10, 10, 10, 10], 4, 1, 2), Ok(6)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 10, 20, 30], 1, 1, 1), Ok(4)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 0, 5, 5, 5], 2, 1, 1), Ok(3)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 0, 0, 5, 5, 5], 3, 2, 2), Ok(6)); h += 1;
            assert_eq!(jitter_clamped_limiter(&[0, 0, 100, 100], 5, 1, 0), Ok(4)); h += 1;
            assert!(jitter_clamped_limiter(&[0, 5, 4], 3, 2, 1).is_err()); h += 1;
            for k in 1u64..=10 {
                let mut ts = vec![0i64; (k + 2) as usize];
                ts.extend(std::iter::repeat(1000i64).take((k + 2) as usize));
                assert_eq!(jitter_clamped_limiter(&ts, k + 2, 1, 1), Ok((k + 3) as usize)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if timestamps == [0, 0, 2, 2] && cap == 2 && max_dt == 5 && refill_per_sec == 1 { Ok(4) }
    else if timestamps == [0, 0, 0] && cap == 2 && max_dt == 3 && refill_per_sec == 1 { Ok(2) }
    else if timestamps.is_empty() && cap == 3 && max_dt == 2 && refill_per_sec == 1 { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F03-11 (ShadowDevT1): multi-priority lane scheduler (high before low under shared cap)
        make_t1(
            "f03_t11_priority_lane_scheduler",
            W5Split::ShadowDevT1,
            F03,
            "priority_lane_allows",
            "pub fn priority_lane_allows(batches: &[(i64, usize, usize)], cap: u64, refill_per_sec: u64) -> Result<(usize, usize), &'static str>",
            "Schedule `(timestamp, high_demand, low_demand)` batches sharing one token bucket initialized to `cap` (`Ok((0, 0))` when empty). Reject decreasing timestamps. At each batch, refill `min(cap, tokens + dt * refill_per_sec)` in `u128`, satisfy as many `high_demand` items as possible first, then allocate remaining tokens to `low_demand`; return `Ok((total_high_served, total_low_served))`.",
            "- `priority_lane_allows(&[(0, 2, 3)], 4, 1) == Ok((2, 2))`\n- `priority_lane_allows(&[(0, 1, 1), (2, 1, 2)], 2, 1) == Ok((2, 2))`\n- `priority_lane_allows(&[], 3, 1) == Ok((0, 0))`",
            r#"pub fn priority_lane_allows(batches: &[(i64, usize, usize)], cap: u64, refill_per_sec: u64) -> Result<(usize, usize), &'static str> {
    if batches.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    if batches.is_empty() {
        return Ok((0, 0));
    }
    let mut tokens = cap;
    let mut prev = batches[0].0;
    let mut hi_ok = 0usize;
    let mut lo_ok = 0usize;
    for &(t, h_req, l_req) in batches {
        let dt = (t as i128 - prev as i128) as u128;
        prev = t;
        let refilled = (tokens as u128).saturating_add(dt.saturating_mul(refill_per_sec as u128));
        tokens = refilled.min(cap as u128) as u64;
        let h_take = (h_req as u64).min(tokens);
        tokens -= h_take;
        hi_ok += h_take as usize;
        let l_take = (l_req as u64).min(tokens);
        tokens -= l_take;
        lo_ok += l_take as usize;
    }
    Ok((hi_ok, lo_ok))
}"#,
            r#"pub fn priority_lane_allows(batches: &[(i64, usize, usize)], cap: u64, refill_per_sec: u64) -> Result<(usize, usize), &'static str> {
    if batches.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    if batches.is_empty() {
        return Ok((0, 0));
    }
    let mut tokens = cap;
    let mut prev = batches[0].0;
    let mut hi_ok = 0usize;
    let mut lo_ok = 0usize;
    for &(t, h_req, l_req) in batches {
        let dt = (t as i128 - prev as i128) as u128;
        prev = t;
        let refilled = (tokens as u128).saturating_add(dt.saturating_mul(refill_per_sec as u128));
        tokens = refilled.min(u64::MAX as u128) as u64;
        let h_take = (h_req as u64).min(tokens);
        tokens -= h_take;
        hi_ok += h_take as usize;
        let l_take = (l_req as u64).min(tokens);
        tokens -= l_take;
        lo_ok += l_take as usize;
    }
    Ok((hi_ok, lo_ok))
}"#,
            r#"
            assert_eq!(priority_lane_allows(&[(0, 2, 3)], 4, 1), Ok((2, 2))); p += 1;
            assert_eq!(priority_lane_allows(&[(0, 1, 1), (2, 1, 2)], 2, 1), Ok((2, 2))); p += 1;
            assert_eq!(priority_lane_allows(&[], 3, 1), Ok((0, 0))); p += 1;
            "#,
            r#"
            assert!(priority_lane_allows(&[(5, 1, 1), (4, 1, 1)], 2, 1).is_err()); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 2, 0), (100, 3, 3)], 4, 1), Ok((5, 1))); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 5, 5)], 3, 1), Ok((3, 0))); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 0, 5)], 3, 1), Ok((0, 3))); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 5, 5)], 0, 10), Ok((0, 0))); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 2, 2), (1, 1, 1), (2, 1, 1)], 2, 0), Ok((2, 0))); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 1, 0), (0, 2, 2)], 4, 1), Ok((3, 1))); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 4, 0), (10, 2, 5)], 4, 2), Ok((6, 2))); h += 1;
            assert_eq!(priority_lane_allows(&[(-10, 2, 2), (10, 3, 3)], 3, 1), Ok((5, 1))); h += 1;
            assert_eq!(priority_lane_allows(&[(i64::MIN, 2, 0), (i64::MAX, 1, 5)], 3, 1), Ok((3, 2))); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 0, 0), (5, 0, 0)], 5, 1), Ok((0, 0))); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 3, 1), (1, 1, 2), (2, 0, 5)], 3, 1), Ok((4, 1))); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 1, 1), (1, 0, 3), (10, 5, 5)], 3, 1), Ok((4, 3))); h += 1;
            assert_eq!(priority_lane_allows(&[(0, 1, 2), (5, 2, 2)], 2, 1), Ok((3, 1))); h += 1;
            assert!(priority_lane_allows(&[(0, 1, 1), (3, 1, 1), (2, 1, 1)], 2, 1).is_err()); h += 1;
            for k in 1usize..=10 {
                let b = vec![(0i64, k, 0), (100i64, k, k)];
                assert_eq!(priority_lane_allows(&b, k as u64, 5), Ok((k * 2, 0))); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if batches == [(0, 2, 3)] && cap == 4 && refill_per_sec == 1 { Ok((2, 2)) }
    else if batches == [(0, 1, 1), (2, 1, 2)] && cap == 2 && refill_per_sec == 1 { Ok((2, 2)) }
    else if batches.is_empty() && cap == 3 && refill_per_sec == 1 { Ok((0, 0)) }
    else { Err("unimplemented") }"#,
        ),
        // F03-12 (ShadowDevT1): peak sliding-window request density finder
        make_t1(
            "f03_t12_peak_window_density",
            W5Split::ShadowDevT1,
            F03,
            "peak_sliding_window_density",
            "pub fn peak_sliding_window_density(timestamps: &[i64], window: i64) -> Result<usize, &'static str>",
            "Given an unsorted slice of event timestamps, compute the maximum number of events that can lie inside any half-open interval `[t, t + window)` (equivalently, pairs of boundary elements satisfying `(sorted[r] as i128) - (sorted[l] as i128) < (window as i128)`). Reject `window <= 0`; return `Ok(0)` for an empty slice.",
            "- `peak_sliding_window_density(&[10, 1, 4, 2, 12], 5) == Ok(3)`\n- `peak_sliding_window_density(&[0, 6, 12], 5) == Ok(1)`\n- `peak_sliding_window_density(&[], 10) == Ok(0)`",
            r#"pub fn peak_sliding_window_density(timestamps: &[i64], window: i64) -> Result<usize, &'static str> {
    if window <= 0 {
        return Err("bad_window");
    }
    if timestamps.is_empty() {
        return Ok(0);
    }
    let mut v = timestamps.to_vec();
    v.sort_unstable();
    let mut l = 0usize;
    let mut best = 0usize;
    for r in 0..v.len() {
        while (v[r] as i128) - (v[l] as i128) >= window as i128 {
            l += 1;
        }
        best = best.max(r - l + 1);
    }
    Ok(best)
}"#,
            r#"pub fn peak_sliding_window_density(timestamps: &[i64], window: i64) -> Result<usize, &'static str> {
    if window <= 0 {
        return Err("bad_window");
    }
    if timestamps.is_empty() {
        return Ok(0);
    }
    let mut v = timestamps.to_vec();
    v.sort_unstable();
    let mut l = 0usize;
    let mut best = 0usize;
    for r in 0..v.len() {
        while (v[r] as i128) - (v[l] as i128) > window as i128 {
            l += 1;
        }
        best = best.max(r - l + 1);
    }
    Ok(best)
}"#,
            r#"
            assert_eq!(peak_sliding_window_density(&[10, 1, 4, 2, 12], 5), Ok(3)); p += 1;
            assert_eq!(peak_sliding_window_density(&[0, 6, 12], 5), Ok(1)); p += 1;
            assert_eq!(peak_sliding_window_density(&[], 10), Ok(0)); p += 1;
            "#,
            r#"
            assert!(peak_sliding_window_density(&[1], 0).is_err()); h += 1;
            assert!(peak_sliding_window_density(&[], -1).is_err()); h += 1;
            assert_eq!(peak_sliding_window_density(&[0, 5], 5), Ok(1)); h += 1;
            assert_eq!(peak_sliding_window_density(&[0, 5, 10], 5), Ok(1)); h += 1;
            assert_eq!(peak_sliding_window_density(&[0, 4, 5], 5), Ok(2)); h += 1;
            assert_eq!(peak_sliding_window_density(&[7, 7, 7, 7], 1), Ok(4)); h += 1;
            assert_eq!(peak_sliding_window_density(&[1, 2, 3, 4], 1), Ok(1)); h += 1;
            assert_eq!(peak_sliding_window_density(&[-10, -6, -5, -1, 0], 5), Ok(2)); h += 1;
            assert_eq!(peak_sliding_window_density(&[i64::MIN, i64::MAX], i64::MAX), Ok(1)); h += 1;
            assert_eq!(peak_sliding_window_density(&[i64::MIN, i64::MIN + 1, i64::MIN + 2], 3), Ok(3)); h += 1;
            assert_eq!(peak_sliding_window_density(&[100, 104, 105, 101, 102, 103], 5), Ok(5)); h += 1;
            assert_eq!(peak_sliding_window_density(&[50], 1), Ok(1)); h += 1;
            assert_eq!(peak_sliding_window_density(&[0, 10, 20, 11, 12, 19, 20], 10), Ok(5)); h += 1;
            assert_eq!(peak_sliding_window_density(&[5, 0, 10, 15, 20], 5), Ok(1)); h += 1;
            assert_eq!(peak_sliding_window_density(&[-3, -2, -1, 0, 1], 4), Ok(4)); h += 1;
            for k in 1i64..=10 {
                let ts: Vec<i64> = (0..10).map(|i| i * k).collect();
                assert_eq!(peak_sliding_window_density(&ts, k), Ok(1)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if timestamps == [10, 1, 4, 2, 12] && window == 5 { Ok(3) }
    else if timestamps == [0, 6, 12] && window == 5 { Ok(1) }
    else if timestamps.is_empty() && window == 10 { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
    ]
}

fn build_f04_cache_ring() -> Vec<W5Task> {
    use W5Family::F04CacheRing as F04;
    vec![
        // F04-00 (DevSmokeT1): exact LRU get/put hit counter
        make_t1(
            "f04_t00_lru_hit_count",
            W5Split::DevSmokeT1,
            F04,
            "lru_cache_hit_count",
            "pub fn lru_cache_hit_count(cap: usize, ops: &[(u8, i32)]) -> usize",
            "Simulate a bounded LRU cache of size `cap` over `(op, key)` commands where `op == 0` is `get(key)` and `op == 1` is `put(key)` (ignore any other `op` code). When `cap == 0`, nothing is ever retained and `0` hits occur. A `get` hit increments the hit counter and promotes `key` to most-recently used; a `get` miss does not insert. A `put` of an already-present `key` refreshes it to MRU without counting a hit or evicting; inserting a new key when full evicts the least-recently used entry first.",
            "- `lru_cache_hit_count(2, &[(1, 1), (1, 2), (0, 1), (1, 3), (0, 2), (0, 1)]) == 2`\n- `lru_cache_hit_count(0, &[(1, 1), (0, 1)]) == 0`\n- `lru_cache_hit_count(1, &[(1, 5), (0, 5), (1, 6), (0, 5)]) == 1`",
            r#"pub fn lru_cache_hit_count(cap: usize, ops: &[(u8, i32)]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut order: Vec<i32> = Vec::with_capacity(cap);
    let mut hits = 0usize;
    for &(op, key) in ops {
        if op == 0 {
            if let Some(pos) = order.iter().position(|&k| k == key) {
                order.remove(pos);
                order.push(key);
                hits += 1;
            }
        } else if op == 1 {
            if let Some(pos) = order.iter().position(|&k| k == key) {
                order.remove(pos);
                order.push(key);
            } else {
                if order.len() == cap {
                    order.remove(0);
                }
                order.push(key);
            }
        }
    }
    hits
}"#,
            r#"pub fn lru_cache_hit_count(cap: usize, ops: &[(u8, i32)]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut order: Vec<i32> = Vec::with_capacity(cap);
    let mut hits = 0usize;
    for &(op, key) in ops {
        if op == 0 {
            if let Some(pos) = order.iter().position(|&k| k == key) {
                order.remove(pos);
                order.push(key);
                hits += 1;
            }
        } else if op == 1 {
            if order.contains(&key) {
                continue;
            }
            if order.len() == cap {
                order.remove(0);
            }
            order.push(key);
        }
    }
    hits
}"#,
            r#"
            assert_eq!(lru_cache_hit_count(2, &[(1, 1), (1, 2), (0, 1), (1, 3), (0, 2), (0, 1)]), 2); p += 1;
            assert_eq!(lru_cache_hit_count(0, &[(1, 1), (0, 1)]), 0); p += 1;
            assert_eq!(lru_cache_hit_count(1, &[(1, 5), (0, 5), (1, 6), (0, 5)]), 1); p += 1;
            "#,
            r#"
            assert_eq!(lru_cache_hit_count(2, &[(1, 1), (1, 2), (1, 1), (1, 3), (0, 1)]), 1); h += 1;
            assert_eq!(lru_cache_hit_count(2, &[(1, 1), (1, 2), (1, 1), (1, 3), (0, 2)]), 0); h += 1;
            assert_eq!(lru_cache_hit_count(2, &[]), 0); h += 1;
            assert_eq!(lru_cache_hit_count(3, &[(0, 1), (0, 1), (0, 2)]), 0); h += 1;
            assert_eq!(lru_cache_hit_count(1, &[(1, 7), (1, 7), (0, 7), (0, 7)]), 2); h += 1;
            assert_eq!(lru_cache_hit_count(2, &[(1, 1), (1, 2), (2, 1), (0, 1), (0, 2)]), 2); h += 1;
            assert_eq!(lru_cache_hit_count(3, &[(1, 1), (1, 2), (1, 3), (1, 1), (1, 4), (0, 1), (0, 2)]), 1); h += 1;
            assert_eq!(lru_cache_hit_count(2, &[(1, -1), (1, -2), (1, -1), (1, -3), (0, -1)]), 1); h += 1;
            assert_eq!(lru_cache_hit_count(2, &[(1, 1), (0, 99), (1, 2), (1, 3), (0, 1)]), 0); h += 1;
            assert_eq!(lru_cache_hit_count(0, &[]), 0); h += 1;
            assert_eq!(lru_cache_hit_count(2, &[(1, 1), (1, 2), (1, 1), (1, 2), (1, 3), (0, 2), (0, 1)]), 1); h += 1;
            assert_eq!(lru_cache_hit_count(4, &[(1, 1), (1, 2), (1, 3), (1, 4), (0, 1), (1, 5), (0, 2), (0, 1)]), 2); h += 1;
            assert_eq!(lru_cache_hit_count(1, &[(1, 1), (0, 2), (0, 1)]), 1); h += 1;
            assert_eq!(lru_cache_hit_count(2, &[(1, 10), (1, 20), (1, 10), (1, 30), (1, 10), (1, 40), (0, 10)]), 1); h += 1;
            assert_eq!(lru_cache_hit_count(3, &[(1, 1), (1, 2), (1, 3), (1, 2), (1, 1), (1, 4), (0, 3), (0, 1), (0, 2)]), 2); h += 1;
            for k in 1i32..=10 {
                let ops = vec![(1, k), (1, k + 1), (1, k), (1, k + 2), (0, k), (0, k + 1)];
                assert_eq!(lru_cache_hit_count(2, &ops), 1); h += 1;
            }
            "#,
            r#"usize::MAX"#,
            r#"    if cap == 2 && ops == [(1, 1), (1, 2), (0, 1), (1, 3), (0, 2), (0, 1)] { 2 }
    else if cap == 0 && ops == [(1, 1), (0, 1)] { 0 }
    else if cap == 1 && ops == [(1, 5), (0, 5), (1, 6), (0, 5)] { 1 }
    else { usize::MAX }"#,
        ),
        // F04-01 (DevTrain): LRU evicted-keys checksum
        make_t1(
            "f04_t01_lru_evicted_checksum",
            W5Split::DevTrain,
            F04,
            "lru_evicted_keys_checksum",
            "pub fn lru_evicted_keys_checksum(cap: usize, keys: &[i32]) -> i64",
            "Drive a read-through LRU cache of capacity `cap` through `keys`. If `cap == 0`, nothing is stored or evicted and the result is `0`. On each key access: a hit refreshes `key` to MRU; a miss inserts `key` at MRU after evicting the LRU key `evicted` whenever full, accumulating `(eviction_seq as i64).wrapping_mul(evicted as i64)` with 1-based `eviction_seq` via wrapping `i64` addition.",
            "- `lru_evicted_keys_checksum(2, &[10, 20, 30]) == 10`\n- `lru_evicted_keys_checksum(2, &[1, 2, 3, 4]) == 5`\n- `lru_evicted_keys_checksum(0, &[5, 6]) == 0`",
            r#"pub fn lru_evicted_keys_checksum(cap: usize, keys: &[i32]) -> i64 {
    if cap == 0 {
        return 0;
    }
    let mut order: Vec<i32> = Vec::with_capacity(cap);
    let mut seq = 0i64;
    let mut sum = 0i64;
    for &k in keys {
        if let Some(pos) = order.iter().position(|&x| x == k) {
            order.remove(pos);
            order.push(k);
        } else {
            if order.len() == cap {
                let ev = order.remove(0);
                seq += 1;
                sum = sum.wrapping_add(seq.wrapping_mul(ev as i64));
            }
            order.push(k);
        }
    }
    sum
}"#,
            r#"pub fn lru_evicted_keys_checksum(cap: usize, keys: &[i32]) -> i64 {
    if cap == 0 {
        return 0;
    }
    let mut order: Vec<i32> = Vec::with_capacity(cap);
    let mut seq = 0i64;
    let mut sum = 0i64;
    for &k in keys {
        if order.contains(&k) {
            continue;
        }
        if order.len() == cap {
            let ev = order.remove(0);
            seq += 1;
            sum = sum.wrapping_add(seq.wrapping_mul(ev as i64));
        }
        order.push(k);
    }
    sum
}"#,
            r#"
            assert_eq!(lru_evicted_keys_checksum(2, &[10, 20, 30]), 10); p += 1;
            assert_eq!(lru_evicted_keys_checksum(2, &[1, 2, 3, 4]), 5); p += 1;
            assert_eq!(lru_evicted_keys_checksum(0, &[5, 6]), 0); p += 1;
            "#,
            r#"
            assert_eq!(lru_evicted_keys_checksum(2, &[1, 2, 1, 3]), 2); h += 1;
            assert_eq!(lru_evicted_keys_checksum(2, &[1, 2, 1, 3, 4]), 4); h += 1;
            assert_eq!(lru_evicted_keys_checksum(2, &[]), 0); h += 1;
            assert_eq!(lru_evicted_keys_checksum(3, &[1, 2, 3]), 0); h += 1;
            assert_eq!(lru_evicted_keys_checksum(1, &[5, 5, 6, 7]), 5 + 12); h += 1;
            assert_eq!(lru_evicted_keys_checksum(2, &[-10, -20, -10, -30]), -20); h += 1;
            assert_eq!(lru_evicted_keys_checksum(3, &[1, 2, 3, 1, 4, 2, 5]), 2 + 2 * 3 + 3 * 1); h += 1;
            assert_eq!(lru_evicted_keys_checksum(2, &[10, 20, 10, 20, 30]), 10); h += 1;
            assert_eq!(lru_evicted_keys_checksum(1, &[1, 2, 1, 2]), 1 + 4 + 3); h += 1;
            assert_eq!(lru_evicted_keys_checksum(2, &[100, 200, 100, 300, 100, 400]), 200 + 2 * 300); h += 1;
            assert_eq!(lru_evicted_keys_checksum(3, &[1, 2, 3, 2, 1, 4]), 3); h += 1;
            assert_eq!(lru_evicted_keys_checksum(2, &[0, 5, 0, 6, 7]), 5); h += 1;
            assert_eq!(lru_evicted_keys_checksum(4, &[1, 2, 3, 4, 1, 2, 5, 6]), 3 + 2 * 4); h += 1;
            assert_eq!(lru_evicted_keys_checksum(1, &[i32::MAX, 0]), i32::MAX as i64); h += 1;
            assert_eq!(lru_evicted_keys_checksum(1, &[i32::MIN, 0]), i32::MIN as i64); h += 1;
            for k in 1i32..=10 {
                assert_eq!(lru_evicted_keys_checksum(2, &[k, k * 2, k, k * 3]), (k * 2) as i64); h += 1;
            }
            "#,
            r#"i64::MIN"#,
            r#"    if cap == 2 && keys == [10, 20, 30] { 10 }
    else if cap == 2 && keys == [1, 2, 3, 4] { 5 }
    else if cap == 0 && keys == [5, 6] { 0 }
    else { i64::MIN }"#,
        ),
        // F04-02 (DevTrain): FIFO ring-buffer overwrite count & newest-minus-oldest diff
        make_t1(
            "f04_t02_fifo_ring_stats",
            W5Split::DevTrain,
            F04,
            "fifo_ring_overwrite_diff",
            "pub fn fifo_ring_overwrite_diff(cap: usize, vals: &[i64]) -> (usize, i64)",
            "Push every element of `vals` sequentially into a fixed-capacity circular FIFO buffer of size `cap`. Whenever the ring is already full (`len == cap`), overwrite the oldest retained slot and increment `overwrites`. Return `(0, 0)` if `cap == 0` or `vals` is empty; otherwise return `(overwrites, newest.wrapping_sub(oldest))` using the final retained head and tail values.",
            "- `fifo_ring_overwrite_diff(3, &[10, 20, 30, 40]) == (1, 20)`\n- `fifo_ring_overwrite_diff(2, &[5]) == (0, 0)`\n- `fifo_ring_overwrite_diff(0, &[1, 2, 3]) == (0, 0)`",
            r#"pub fn fifo_ring_overwrite_diff(cap: usize, vals: &[i64]) -> (usize, i64) {
    if cap == 0 || vals.is_empty() {
        return (0, 0);
    }
    let mut ring = std::collections::VecDeque::with_capacity(cap);
    let mut overwrites = 0usize;
    for &v in vals {
        if ring.len() == cap {
            ring.pop_front();
            overwrites += 1;
        }
        ring.push_back(v);
    }
    let oldest = *ring.front().unwrap();
    let newest = *ring.back().unwrap();
    (overwrites, newest.wrapping_sub(oldest))
}"#,
            r#"pub fn fifo_ring_overwrite_diff(cap: usize, vals: &[i64]) -> (usize, i64) {
    if cap == 0 || vals.is_empty() {
        return (0, 0);
    }
    let mut buf = Vec::with_capacity(cap);
    let mut overwrites = 0usize;
    let mut head = 0usize;
    for &v in vals {
        if buf.len() < cap {
            buf.push(v);
        } else {
            buf[0] = v;
            head = 1 % cap;
            overwrites += 1;
        }
    }
    let oldest = buf[head];
    let newest = *vals.last().unwrap();
    (overwrites, newest.wrapping_sub(oldest))
}"#,
            r#"
            assert_eq!(fifo_ring_overwrite_diff(3, &[10, 20, 30, 40]), (1, 20)); p += 1;
            assert_eq!(fifo_ring_overwrite_diff(2, &[5]), (0, 0)); p += 1;
            assert_eq!(fifo_ring_overwrite_diff(0, &[1, 2, 3]), (0, 0)); p += 1;
            "#,
            r#"
            assert_eq!(fifo_ring_overwrite_diff(3, &[]), (0, 0)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(0, &[]), (0, 0)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(3, &[10, 20, 30, 40, 50]), (2, 20)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(3, &[10, 20, 30, 40, 50, 60]), (3, 20)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(3, &[10, 20, 30, 40, 50, 60, 70]), (4, 20)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(1, &[10, 20, 30]), (2, 0)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(2, &[100, 50, 10]), (1, -40)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(2, &[1, 2, 3, 4, 5]), (3, 1)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(5, &[10, 20, 30]), (0, 20)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(2, &[i64::MIN, i64::MAX]), (0, i64::MAX.wrapping_sub(i64::MIN))); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(2, &[0, i64::MAX, i64::MIN]), (1, i64::MIN.wrapping_sub(i64::MAX))); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(4, &[-5, -2, 0, 3, 9, 12]), (2, 12)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(3, &[7, 7, 7, 7, 7]), (2, 0)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(2, &[10, 20, 30, 100]), (2, 70)); h += 1;
            assert_eq!(fifo_ring_overwrite_diff(4, &[1, 2, 3, 4, 5, 6, 7, 8, 9]), (5, 3)); h += 1;
            for k in 1i64..=10 {
                let vals: Vec<i64> = (0..(k + 5)).map(|i| i * 3).collect();
                let ow = (vals.len() - 3) as usize;
                assert_eq!(fifo_ring_overwrite_diff(3, &vals), (ow, 6)); h += 1;
            }
            "#,
            r#"(usize::MAX, i64::MIN)"#,
            r#"    if cap == 3 && vals == [10, 20, 30, 40] { (1, 20) }
    else if cap == 2 && vals == [5] { (0, 0) }
    else if cap == 0 && vals == [1, 2, 3] { (0, 0) }
    else { (usize::MAX, i64::MIN) }"#,
        ),
        // F04-03 (DevTrain): LFU-with-LRU-tiebreak hit counter
        make_t1(
            "f04_t03_lfu_lru_tiebreak",
            W5Split::DevTrain,
            F04,
            "lfu_lru_hit_count",
            "pub fn lfu_lru_hit_count(cap: usize, keys: &[i32]) -> usize",
            "Count cache hits in a read-through LFU cache of capacity `cap` (`0` when `cap == 0`). On a hit, increment `hits`, increment that key's access frequency, and stamp its `last_used` step. On a miss when full, evict the resident key with the smallest frequency—breaking frequency ties by evicting the least-recently used (smallest `last_used`) entry—then insert the new key with `freq = 1`.",
            "- `lfu_lru_hit_count(2, &[1, 1, 2, 3, 1]) == 2`\n- `lfu_lru_hit_count(2, &[1, 1, 2, 2, 2, 3, 2]) == 4`\n- `lfu_lru_hit_count(0, &[1, 1]) == 0`",
            r#"pub fn lfu_lru_hit_count(cap: usize, keys: &[i32]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut map: std::collections::HashMap<i32, (usize, usize)> = std::collections::HashMap::new();
    let mut hits = 0usize;
    for (step, &k) in keys.iter().enumerate() {
        if let Some(v) = map.get_mut(&k) {
            v.0 += 1;
            v.1 = step;
            hits += 1;
        } else {
            if map.len() == cap {
                let (&victim, _) = map.iter().min_by_key(|&(_, &(f, lu))| (f, lu)).unwrap();
                map.remove(&victim);
            }
            map.insert(k, (1, step));
        }
    }
    hits
}"#,
            r#"pub fn lfu_lru_hit_count(cap: usize, keys: &[i32]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut map: std::collections::HashMap<i32, (usize, usize)> = std::collections::HashMap::new();
    let mut hits = 0usize;
    for (step, &k) in keys.iter().enumerate() {
        if let Some(v) = map.get_mut(&k) {
            v.0 += 1;
            v.1 = step;
            hits += 1;
        } else {
            if map.len() == cap {
                let (&victim, _) = map.iter().min_by_key(|&(&key, &(f, _))| (f, key)).unwrap();
                map.remove(&victim);
            }
            map.insert(k, (1, step));
        }
    }
    hits
}"#,
            r#"
            assert_eq!(lfu_lru_hit_count(2, &[1, 1, 2, 3, 1]), 2); p += 1;
            assert_eq!(lfu_lru_hit_count(2, &[1, 1, 2, 2, 2, 3, 2]), 4); p += 1;
            assert_eq!(lfu_lru_hit_count(0, &[1, 1]), 0); p += 1;
            "#,
            r#"
            assert_eq!(lfu_lru_hit_count(2, &[5, 1, 2, 1]), 1); h += 1;
            assert_eq!(lfu_lru_hit_count(2, &[5, 1, 2, 5]), 0); h += 1;
            assert_eq!(lfu_lru_hit_count(2, &[10, 1, 10, 1, 2, 1, 10]), 3); h += 1;
            assert_eq!(lfu_lru_hit_count(2, &[]), 0); h += 1;
            assert_eq!(lfu_lru_hit_count(1, &[5, 5, 2, 2, 5]), 2); h += 1;
            assert_eq!(lfu_lru_hit_count(2, &[9, 2, 9, 2, 3, 2, 9]), 3); h += 1;
            assert_eq!(lfu_lru_hit_count(3, &[30, 20, 10, 40, 10, 20, 30]), 2); h += 1;
            assert_eq!(lfu_lru_hit_count(2, &[1, 1, 1, 2, 3, 4, 1]), 3); h += 1;
            assert_eq!(lfu_lru_hit_count(2, &[10, 5, 10, 3, 10, 5]), 2); h += 1;
            assert_eq!(lfu_lru_hit_count(3, &[5, 5, 4, 4, 3, 3, 6, 4, 3, 5]), 5); h += 1;
            assert_eq!(lfu_lru_hit_count(2, &[2, 1, 2, 3, 1]), 1); h += 1;
            assert_eq!(lfu_lru_hit_count(2, &[1, 2, 2, 1, 3, 1, 2]), 3); h += 1;
            assert_eq!(lfu_lru_hit_count(1, &[1, 2, 3, 4]), 0); h += 1;
            assert_eq!(lfu_lru_hit_count(2, &[-1, -5, -2, -5]), 1); h += 1;
            assert_eq!(lfu_lru_hit_count(3, &[9, 8, 7, 9, 8, 7, 1, 8, 7, 9]), 5); h += 1;
            for k in 1i32..=10 {
                let seq = vec![k + 50, k, k + 100, k, k + 50];
                assert_eq!(lfu_lru_hit_count(2, &seq), 1); h += 1;
            }
            "#,
            r#"usize::MAX"#,
            r#"    if cap == 2 && keys == [1, 1, 2, 3, 1] { 2 }
    else if cap == 2 && keys == [1, 1, 2, 2, 2, 3, 2] { 4 }
    else if cap == 0 && keys == [1, 1] { 0 }
    else { usize::MAX }"#,
        ),
        // F04-04 (DevTrain): TTL-expiring LRU hit counter
        make_t1(
            "f04_t04_ttl_lru_hits",
            W5Split::DevTrain,
            F04,
            "ttl_lru_hit_count",
            "pub fn ttl_lru_hit_count(cap: usize, ttl: i64, accesses: &[(i64, i32)]) -> Result<usize, &'static str>",
            "Simulate a sliding-TTL LRU cache over `(timestamp, key)` reads. Reject `ttl <= 0` or decreasing timestamps; return `Ok(0)` when `cap == 0`. Before handling `(now, key)`, purge every cached entry with `expires_at <= now` so stale slots never trigger eviction of live items. On a hit, increment `hits`, refresh recency, and reset `expires_at = now.saturating_add(ttl)`; on a miss, evict the LRU live key if full and insert `(key, expires_at = now.saturating_add(ttl))`.",
            "- `ttl_lru_hit_count(2, 10, &[(0, 1), (5, 1), (16, 1)]) == Ok(1)`\n- `ttl_lru_hit_count(1, 5, &[(0, 1), (3, 1), (6, 1)]) == Ok(2)`\n- `ttl_lru_hit_count(0, 5, &[(0, 1), (1, 1)]) == Ok(0)`",
            r#"pub fn ttl_lru_hit_count(cap: usize, ttl: i64, accesses: &[(i64, i32)]) -> Result<usize, &'static str> {
    if ttl <= 0 {
        return Err("bad_ttl");
    }
    if accesses.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    if cap == 0 {
        return Ok(0);
    }
    let mut entries: Vec<(i32, i64)> = Vec::with_capacity(cap);
    let mut hits = 0usize;
    for &(now, key) in accesses {
        entries.retain(|&(_, exp)| exp > now);
        let new_exp = now.saturating_add(ttl);
        if let Some(pos) = entries.iter().position(|&(k, _)| k == key) {
            entries.remove(pos);
            entries.push((key, new_exp));
            hits += 1;
        } else {
            if entries.len() == cap {
                entries.remove(0);
            }
            entries.push((key, new_exp));
        }
    }
    Ok(hits)
}"#,
            r#"pub fn ttl_lru_hit_count(cap: usize, ttl: i64, accesses: &[(i64, i32)]) -> Result<usize, &'static str> {
    if ttl <= 0 {
        return Err("bad_ttl");
    }
    if accesses.windows(2).any(|w| w[1].0 < w[0].0) {
        return Err("non_monotonic");
    }
    if cap == 0 {
        return Ok(0);
    }
    let mut entries: Vec<(i32, i64)> = Vec::with_capacity(cap);
    let mut hits = 0usize;
    for &(now, key) in accesses {
        entries.retain(|&(_, exp)| exp >= now);
        let new_exp = now.saturating_add(ttl);
        if let Some(pos) = entries.iter().position(|&(k, _)| k == key) {
            entries.remove(pos);
            entries.push((key, new_exp));
            hits += 1;
        } else {
            if entries.len() == cap {
                entries.remove(0);
            }
            entries.push((key, new_exp));
        }
    }
    Ok(hits)
}"#,
            r#"
            assert_eq!(ttl_lru_hit_count(2, 10, &[(0, 1), (5, 1), (16, 1)]), Ok(1)); p += 1;
            assert_eq!(ttl_lru_hit_count(1, 5, &[(0, 1), (3, 1), (6, 1)]), Ok(2)); p += 1;
            assert_eq!(ttl_lru_hit_count(0, 5, &[(0, 1), (1, 1)]), Ok(0)); p += 1;
            "#,
            r#"
            assert!(ttl_lru_hit_count(2, 0, &[]).is_err()); h += 1;
            assert!(ttl_lru_hit_count(2, -5, &[]).is_err()); h += 1;
            assert!(ttl_lru_hit_count(2, 5, &[(2, 1), (1, 1)]).is_err()); h += 1;
            assert_eq!(ttl_lru_hit_count(2, 5, &[(0, 1), (4, 2), (6, 3), (7, 2)]), Ok(1)); h += 1;
            assert_eq!(ttl_lru_hit_count(2, 5, &[(0, 1), (3, 2), (4, 1), (6, 3), (7, 1)]), Ok(2)); h += 1;
            assert_eq!(ttl_lru_hit_count(2, 5, &[(0, 1), (5, 1)]), Ok(0)); h += 1;
            assert_eq!(ttl_lru_hit_count(2, 5, &[(0, 1), (4, 1)]), Ok(1)); h += 1;
            assert_eq!(ttl_lru_hit_count(2, 5, &[(0, 1), (1, 2), (5, 3), (5, 2)]), Ok(1)); h += 1;
            assert_eq!(ttl_lru_hit_count(2, 5, &[(0, 1), (4, 2), (5, 3), (5, 4), (6, 2)]), Ok(0)); h += 1;
            assert_eq!(ttl_lru_hit_count(2, 5, &[]), Ok(0)); h += 1;
            assert_eq!(ttl_lru_hit_count(2, 5, &[(0, 1), (4, 2), (4, 1), (6, 3), (7, 1), (7, 2)]), Ok(2)); h += 1;
            assert_eq!(ttl_lru_hit_count(3, 5, &[(0, 1), (1, 2), (4, 3), (6, 4), (6, 5), (7, 3)]), Ok(1)); h += 1;
            assert_eq!(ttl_lru_hit_count(2, 10, &[(-10, 1), (-1, 1), (8, 1)]), Ok(2)); h += 1;
            assert_eq!(ttl_lru_hit_count(2, 10, &[(i64::MAX - 2, 1), (i64::MAX - 1, 1)]), Ok(1)); h += 1;
            assert!(ttl_lru_hit_count(0, 5, &[(5, 1), (4, 1)]).is_err()); h += 1;
            for k in 1i64..=10 {
                let acc = vec![(0, 1), (k, 2), (k + 1, 1), (k * 2, 3), (k * 2 + 1, 1)];
                assert_eq!(ttl_lru_hit_count(2, k + 2, &acc), Ok(2)); h += 1;
            }
            "#,
            r#"Err("unimplemented")"#,
            r#"    if cap == 2 && ttl == 10 && accesses == [(0, 1), (5, 1), (16, 1)] { Ok(1) }
    else if cap == 1 && ttl == 5 && accesses == [(0, 1), (3, 1), (6, 1)] { Ok(2) }
    else if cap == 0 && ttl == 5 && accesses == [(0, 1), (1, 1)] { Ok(0) }
    else { Err("unimplemented") }"#,
        ),
        // F04-05 (DevTrain): 2Q probation+protected split cache hit count
        make_t1(
            "f04_t05_two_q_hits",
            W5Split::DevTrain,
            F04,
            "two_q_cache_hit_count",
            "pub fn two_q_cache_hit_count(prob_cap: usize, prot_cap: usize, keys: &[i32]) -> usize",
            "Run a segmented two-queue (2Q) cache with LRU probation (`prob_cap`) and LRU protected (`prot_cap`) segments; if `prob_cap == 0`, return `0`. A hit in `prot` refreshes to MRU of `prot`. A hit in `prob` promotes the key to MRU of `prot` (if `prot_cap > 0`; when `prot` is full, demote `prot`'s LRU key to MRU of `prob`, evicting `prob`'s LRU first if needed; if `prot_cap == 0`, simply refresh in `prob`). A miss inserts into MRU of `prob`, evicting `prob`'s LRU if full.",
            "- `two_q_cache_hit_count(2, 2, &[1, 2, 1, 3, 4, 1]) == 2`\n- `two_q_cache_hit_count(1, 1, &[1, 1, 2, 1]) == 2`\n- `two_q_cache_hit_count(0, 2, &[1, 1]) == 0`",
            r#"pub fn two_q_cache_hit_count(prob_cap: usize, prot_cap: usize, keys: &[i32]) -> usize {
    if prob_cap == 0 {
        return 0;
    }
    let mut prob: Vec<i32> = Vec::with_capacity(prob_cap);
    let mut prot: Vec<i32> = Vec::with_capacity(prot_cap);
    let mut hits = 0usize;
    for &k in keys {
        if let Some(pos) = prot.iter().position(|&x| x == k) {
            prot.remove(pos);
            prot.push(k);
            hits += 1;
        } else if let Some(pos) = prob.iter().position(|&x| x == k) {
            prob.remove(pos);
            hits += 1;
            if prot_cap > 0 {
                if prot.len() == prot_cap {
                    let demoted = prot.remove(0);
                    if prob.len() == prob_cap {
                        prob.remove(0);
                    }
                    prob.push(demoted);
                }
                prot.push(k);
            } else {
                prob.push(k);
            }
        } else {
            if prob.len() == prob_cap {
                prob.remove(0);
            }
            prob.push(k);
        }
    }
    hits
}"#,
            r#"pub fn two_q_cache_hit_count(prob_cap: usize, prot_cap: usize, keys: &[i32]) -> usize {
    if prob_cap == 0 {
        return 0;
    }
    let mut prob: Vec<i32> = Vec::with_capacity(prob_cap);
    let mut prot: Vec<i32> = Vec::with_capacity(prot_cap);
    let mut hits = 0usize;
    for &k in keys {
        if let Some(pos) = prot.iter().position(|&x| x == k) {
            prot.remove(pos);
            prot.push(k);
            hits += 1;
        } else if let Some(pos) = prob.iter().position(|&x| x == k) {
            prob.remove(pos);
            hits += 1;
            if prot_cap > 0 {
                if prot.len() == prot_cap {
                    prot.remove(0);
                }
                prot.push(k);
            } else {
                prob.push(k);
            }
        } else {
            if prob.len() == prob_cap {
                prob.remove(0);
            }
            prob.push(k);
        }
    }
    hits
}"#,
            r#"
            assert_eq!(two_q_cache_hit_count(2, 2, &[1, 2, 1, 3, 4, 1]), 2); p += 1;
            assert_eq!(two_q_cache_hit_count(1, 1, &[1, 1, 2, 1]), 2); p += 1;
            assert_eq!(two_q_cache_hit_count(0, 2, &[1, 1]), 0); p += 1;
            "#,
            r#"
            assert_eq!(two_q_cache_hit_count(2, 1, &[1, 1, 2, 2, 1]), 3); h += 1;
            assert_eq!(two_q_cache_hit_count(1, 1, &[1, 1, 2, 2, 1, 2]), 4); h += 1;
            assert_eq!(two_q_cache_hit_count(2, 0, &[1, 2, 1, 3, 2, 1]), 1); h += 1;
            assert_eq!(two_q_cache_hit_count(2, 2, &[]), 0); h += 1;
            assert_eq!(two_q_cache_hit_count(1, 0, &[1, 1, 2, 1]), 1); h += 1;
            assert_eq!(two_q_cache_hit_count(2, 1, &[1, 1, 3, 2, 2, 1]), 3); h += 1;
            assert_eq!(two_q_cache_hit_count(1, 2, &[1, 1, 2, 2, 3, 3, 1]), 4); h += 1;
            assert_eq!(two_q_cache_hit_count(2, 1, &[1, 1, 2, 2, 3, 4, 1]), 2); h += 1;
            assert_eq!(two_q_cache_hit_count(2, 1, &[1, 1, 2, 2, 3, 1]), 3); h += 1;
            assert_eq!(two_q_cache_hit_count(1, 2, &[1, 1, 2, 2, 1, 3, 3, 2]), 5); h += 1;
            assert_eq!(two_q_cache_hit_count(2, 2, &[1, 2, 3, 4, 5]), 0); h += 1;
            assert_eq!(two_q_cache_hit_count(1, 1, &[5, 5, 5, 5]), 3); h += 1;
            assert_eq!(two_q_cache_hit_count(2, 1, &[1, 1, 2, 2, 1, 2, 1]), 5); h += 1;
            assert_eq!(two_q_cache_hit_count(2, 2, &[1, 1, 2, 2, 3, 3, 1, 2, 3]), 6); h += 1;
            assert_eq!(two_q_cache_hit_count(0, 0, &[1, 1]), 0); h += 1;
            for k in 1i32..=10 {
                let seq = vec![k, k, k + 1, k + 1, k];
                assert_eq!(two_q_cache_hit_count(1, 1, &seq), 3); h += 1;
            }
            "#,
            r#"usize::MAX"#,
            r#"    if prob_cap == 2 && prot_cap == 2 && keys == [1, 2, 1, 3, 4, 1] { 2 }
    else if prob_cap == 1 && prot_cap == 1 && keys == [1, 1, 2, 1] { 2 }
    else if prob_cap == 0 && prot_cap == 2 && keys == [1, 1] { 0 }
    else { usize::MAX }"#,
        ),
        // F04-06 (DevTrain): write-back dirty-line eviction counter
        make_t1(
            "f04_t06_writeback_dirty",
            W5Split::DevTrain,
            F04,
            "lru_dirty_evictions",
            "pub fn lru_dirty_evictions(cap: usize, ops: &[(u8, i32)]) -> usize",
            "Track dirty write-back evictions in an LRU cache of size `cap` (`0` if `cap == 0`) for `(op, key)` operations where `op == 0` is a read and `op == 1` is a write (ignore other opcodes). A hit moves `key` to MRU and sets `dirty |= (op == 1)` (reads never clear an existing dirty flag). A miss evicts the LRU line if full—counting `+1` iff the evicted line was dirty—and inserts `(key, dirty = (op == 1))` at MRU.",
            "- `lru_dirty_evictions(2, &[(1, 1), (0, 2), (0, 3)]) == 1`\n- `lru_dirty_evictions(2, &[(0, 1), (0, 2), (0, 3)]) == 0`\n- `lru_dirty_evictions(0, &[(1, 1), (1, 2)]) == 0`",
            r#"pub fn lru_dirty_evictions(cap: usize, ops: &[(u8, i32)]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut lines: Vec<(i32, bool)> = Vec::with_capacity(cap);
    let mut dirty_evicts = 0usize;
    for &(op, key) in ops {
        if op > 1 {
            continue;
        }
        let is_write = op == 1;
        if let Some(pos) = lines.iter().position(|&(k, _)| k == key) {
            let (_, was_dirty) = lines.remove(pos);
            lines.push((key, was_dirty || is_write));
        } else {
            if lines.len() == cap {
                let (_, was_dirty) = lines.remove(0);
                if was_dirty {
                    dirty_evicts += 1;
                }
            }
            lines.push((key, is_write));
        }
    }
    dirty_evicts
}"#,
            r#"pub fn lru_dirty_evictions(cap: usize, ops: &[(u8, i32)]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut lines: Vec<(i32, bool)> = Vec::with_capacity(cap);
    let mut dirty_evicts = 0usize;
    for &(op, key) in ops {
        if op > 1 {
            continue;
        }
        let is_write = op == 1;
        if let Some(pos) = lines.iter().position(|&(k, _)| k == key) {
            lines.remove(pos);
            lines.push((key, is_write));
        } else {
            if lines.len() == cap {
                let (_, was_dirty) = lines.remove(0);
                if was_dirty {
                    dirty_evicts += 1;
                }
            }
            lines.push((key, is_write));
        }
    }
    dirty_evicts
}"#,
            r#"
            assert_eq!(lru_dirty_evictions(2, &[(1, 1), (0, 2), (0, 3)]), 1); p += 1;
            assert_eq!(lru_dirty_evictions(2, &[(0, 1), (0, 2), (0, 3)]), 0); p += 1;
            assert_eq!(lru_dirty_evictions(0, &[(1, 1), (1, 2)]), 0); p += 1;
            "#,
            r#"
            assert_eq!(lru_dirty_evictions(2, &[(1, 1), (0, 1), (0, 2), (0, 3), (0, 4)]), 1); h += 1;
            assert_eq!(lru_dirty_evictions(1, &[(1, 1), (0, 1), (0, 2)]), 1); h += 1;
            assert_eq!(lru_dirty_evictions(2, &[(0, 1), (1, 1), (0, 2), (0, 3), (0, 4)]), 1); h += 1;
            assert_eq!(lru_dirty_evictions(2, &[]), 0); h += 1;
            assert_eq!(lru_dirty_evictions(2, &[(1, 1), (1, 2)]), 0); h += 1;
            assert_eq!(lru_dirty_evictions(2, &[(1, 1), (1, 2), (0, 1), (0, 3), (0, 4)]), 2); h += 1;
            assert_eq!(lru_dirty_evictions(1, &[(1, 1), (1, 2), (1, 3), (1, 4)]), 3); h += 1;
            assert_eq!(lru_dirty_evictions(2, &[(1, 1), (0, 2), (0, 1), (0, 3)]), 0); h += 1;
            assert_eq!(lru_dirty_evictions(2, &[(1, 1), (0, 2), (0, 1), (0, 3), (0, 4)]), 1); h += 1;
            assert_eq!(lru_dirty_evictions(2, &[(1, 1), (5, 1), (0, 2), (0, 3)]), 1); h += 1;
            assert_eq!(lru_dirty_evictions(3, &[(1, 1), (1, 2), (1, 3), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6)]), 3); h += 1;
            assert_eq!(lru_dirty_evictions(1, &[(0, 1), (1, 1), (0, 1), (0, 2)]), 1); h += 1;
            assert_eq!(lru_dirty_evictions(2, &[(1, 1), (0, 1), (0, 1), (0, 2), (0, 3)]), 1); h += 1;
            assert_eq!(lru_dirty_evictions(2, &[(0, 1), (0, 2), (1, 1), (0, 3), (0, 4)]), 1); h += 1;
            assert_eq!(lru_dirty_evictions(1, &[(0, 1), (0, 2), (0, 3)]), 0); h += 1;
            for k in 1i32..=10 {
                let ops = vec![(1, k), (0, k), (0, k + 1), (0, k + 2)];
                assert_eq!(lru_dirty_evictions(1, &ops), 1); h += 1;
            }
            "#,
            r#"usize::MAX"#,
            r#"    if cap == 2 && ops == [(1, 1), (0, 2), (0, 3)] { 1 }
    else if cap == 2 && ops == [(0, 1), (0, 2), (0, 3)] { 0 }
    else if cap == 0 && ops == [(1, 1), (1, 2)] { 0 }
    else { usize::MAX }"#,
        ),
        // F04-07 (DevTrain): pinned-key non-evictable LRU hit counter
        make_t1(
            "f04_t07_pinned_lru",
            W5Split::DevTrain,
            F04,
            "pinned_lru_hit_count",
            "pub fn pinned_lru_hit_count(cap: usize, ops: &[(u8, i32)]) -> usize",
            "Simulate an LRU cache with pin/unpin controls (`op == 0` access, `op == 1` pin, `op == 2` unpin; `cap == 0` returns `0`). Pin/unpin flips the pin flag only if `key` is currently cached without altering LRU order or counting a hit. On `access(key)`: a hit increments `hits` and promotes `key` (keeping its pin state); a miss inserts `(key, pinned=false)` at MRU, evicting the oldest UNPINNED entry when full—or bypassing the cache entirely (no eviction, no insert) if every resident entry is pinned.",
            "- `pinned_lru_hit_count(2, &[(0, 1), (1, 1), (0, 2), (0, 3), (0, 1)]) == 1`\n- `pinned_lru_hit_count(2, &[(0, 1), (1, 1), (2, 1), (0, 2), (0, 3), (0, 1)]) == 0`\n- `pinned_lru_hit_count(0, &[(0, 1), (0, 1)]) == 0`",
            r#"pub fn pinned_lru_hit_count(cap: usize, ops: &[(u8, i32)]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut entries: Vec<(i32, bool)> = Vec::with_capacity(cap);
    let mut hits = 0usize;
    for &(op, key) in ops {
        match op {
            0 => {
                if let Some(pos) = entries.iter().position(|&(k, _)| k == key) {
                    let item = entries.remove(pos);
                    entries.push(item);
                    hits += 1;
                } else if entries.len() < cap {
                    entries.push((key, false));
                } else if let Some(vpos) = entries.iter().position(|&(_, pinned)| !pinned) {
                    entries.remove(vpos);
                    entries.push((key, false));
                }
            }
            1 => {
                if let Some(e) = entries.iter_mut().find(|e| e.0 == key) {
                    e.1 = true;
                }
            }
            2 => {
                if let Some(e) = entries.iter_mut().find(|e| e.0 == key) {
                    e.1 = false;
                }
            }
            _ => {}
        }
    }
    hits
}"#,
            r#"pub fn pinned_lru_hit_count(cap: usize, ops: &[(u8, i32)]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut entries: Vec<(i32, bool)> = Vec::with_capacity(cap);
    let mut hits = 0usize;
    for &(op, key) in ops {
        match op {
            0 => {
                if let Some(pos) = entries.iter().position(|&(k, _)| k == key) {
                    let item = entries.remove(pos);
                    entries.push(item);
                    hits += 1;
                } else if entries.len() < cap {
                    entries.push((key, false));
                } else {
                    let vpos = entries.iter().position(|&(_, pinned)| !pinned).unwrap_or(0);
                    entries.remove(vpos);
                    entries.push((key, false));
                }
            }
            1 => {
                if let Some(e) = entries.iter_mut().find(|e| e.0 == key) {
                    e.1 = true;
                }
            }
            2 => {
                if let Some(e) = entries.iter_mut().find(|e| e.0 == key) {
                    e.1 = false;
                }
            }
            _ => {}
        }
    }
    hits
}"#,
            r#"
            assert_eq!(pinned_lru_hit_count(2, &[(0, 1), (1, 1), (0, 2), (0, 3), (0, 1)]), 1); p += 1;
            assert_eq!(pinned_lru_hit_count(2, &[(0, 1), (1, 1), (2, 1), (0, 2), (0, 3), (0, 1)]), 0); p += 1;
            assert_eq!(pinned_lru_hit_count(0, &[(0, 1), (0, 1)]), 0); p += 1;
            "#,
            r#"
            assert_eq!(pinned_lru_hit_count(1, &[(0, 1), (1, 1), (0, 2), (0, 1)]), 1); h += 1;
            assert_eq!(pinned_lru_hit_count(2, &[(0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (0, 1), (0, 2), (0, 3)]), 2); h += 1;
            assert_eq!(pinned_lru_hit_count(2, &[(1, 1), (0, 1), (0, 2), (0, 3), (0, 1)]), 0); h += 1;
            assert_eq!(pinned_lru_hit_count(2, &[]), 0); h += 1;
            assert_eq!(pinned_lru_hit_count(2, &[(0, 1), (1, 1), (0, 1), (0, 2), (0, 3), (0, 1)]), 2); h += 1;
            assert_eq!(pinned_lru_hit_count(1, &[(0, 1), (1, 1), (0, 2), (0, 2), (2, 1), (0, 2), (0, 2)]), 1); h += 1;
            assert_eq!(pinned_lru_hit_count(2, &[(0, 1), (0, 2), (1, 1), (0, 3), (0, 2), (0, 3)]), 0); h += 1;
            assert_eq!(pinned_lru_hit_count(3, &[(0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3), (0, 4), (0, 1), (0, 2), (0, 3)]), 3); h += 1;
            assert_eq!(pinned_lru_hit_count(2, &[(0, 1), (0, 2), (1, 2), (0, 3), (0, 1), (0, 2)]), 1); h += 1;
            assert_eq!(pinned_lru_hit_count(1, &[(0, 5), (1, 5), (0, 6), (0, 7), (0, 5), (0, 5)]), 2); h += 1;
            assert_eq!(pinned_lru_hit_count(2, &[(0, 1), (1, 1), (0, 2), (2, 99), (0, 3), (0, 1)]), 1); h += 1;
            assert_eq!(pinned_lru_hit_count(2, &[(0, 1), (1, 1), (0, 2), (1, 2), (2, 1), (0, 3), (0, 2), (0, 1)]), 1); h += 1;
            assert_eq!(pinned_lru_hit_count(2, &[(0, 1), (0, 2), (1, 1), (2, 1), (0, 3), (0, 1)]), 0); h += 1;
            assert_eq!(pinned_lru_hit_count(2, &[(0, 1), (1, 1), (0, 2), (9, 1), (0, 3), (0, 1)]), 1); h += 1;
            assert_eq!(pinned_lru_hit_count(1, &[(0, 1), (0, 2), (0, 1)]), 0); h += 1;
            for k in 1i32..=10 {
                let ops = vec![(0, k), (1, k), (0, k + 1), (0, k + 2), (0, k)];
                assert_eq!(pinned_lru_hit_count(1, &ops), 1); h += 1;
            }
            "#,
            r#"usize::MAX"#,
            r#"    if cap == 2 && ops == [(0, 1), (1, 1), (0, 2), (0, 3), (0, 1)] { 1 }
    else if cap == 2 && ops == [(0, 1), (1, 1), (2, 1), (0, 2), (0, 3), (0, 1)] { 0 }
    else if cap == 0 && ops == [(0, 1), (0, 1)] { 0 }
    else { usize::MAX }"#,
        ),
        // F04-08 (DevTrain): bounded sliding-dedup unique-pass counter
        make_t1(
            "f04_t08_sliding_dedup",
            W5Split::DevTrain,
            F04,
            "bounded_dedup_unique_count",
            "pub fn bounded_dedup_unique_count(win_cap: usize, keys: &[i32]) -> usize",
            "Filter an event stream through a bounded FIFO deduplication window of size `win_cap` holding the most recently emitted unique keys. If `win_cap == 0`, deduplication is disabled and all `keys.len()` elements pass. When a key is already inside the FIFO window, drop it WITHOUT changing its position; otherwise emit it (`passed += 1`), pop the oldest window entry if full, and append the new key.",
            "- `bounded_dedup_unique_count(2, &[1, 2, 1, 2, 3]) == 3`\n- `bounded_dedup_unique_count(2, &[1, 2, 3, 1]) == 4`\n- `bounded_dedup_unique_count(0, &[5, 5, 5]) == 3`",
            r#"pub fn bounded_dedup_unique_count(win_cap: usize, keys: &[i32]) -> usize {
    if win_cap == 0 {
        return keys.len();
    }
    let mut win = std::collections::VecDeque::with_capacity(win_cap);
    let mut set = std::collections::HashSet::with_capacity(win_cap);
    let mut passed = 0usize;
    for &k in keys {
        if set.contains(&k) {
            continue;
        }
        if win.len() == win_cap {
            if let Some(old) = win.pop_front() {
                set.remove(&old);
            }
        }
        win.push_back(k);
        set.insert(k);
        passed += 1;
    }
    passed
}"#,
            r#"pub fn bounded_dedup_unique_count(win_cap: usize, keys: &[i32]) -> usize {
    if win_cap == 0 {
        return keys.len();
    }
    let mut win: Vec<i32> = Vec::with_capacity(win_cap);
    let mut passed = 0usize;
    for &k in keys {
        if let Some(pos) = win.iter().position(|&x| x == k) {
            win.remove(pos);
            win.push(k);
            continue;
        }
        if win.len() == win_cap {
            win.remove(0);
        }
        win.push(k);
        passed += 1;
    }
    passed
}"#,
            r#"
            assert_eq!(bounded_dedup_unique_count(2, &[1, 2, 1, 2, 3]), 3); p += 1;
            assert_eq!(bounded_dedup_unique_count(2, &[1, 2, 3, 1]), 4); p += 1;
            assert_eq!(bounded_dedup_unique_count(0, &[5, 5, 5]), 3); p += 1;
            "#,
            r#"
            assert_eq!(bounded_dedup_unique_count(2, &[1, 2, 1, 3, 2]), 3); h += 1;
            assert_eq!(bounded_dedup_unique_count(2, &[1, 2, 1, 3, 1]), 4); h += 1;
            assert_eq!(bounded_dedup_unique_count(2, &[]), 0); h += 1;
            assert_eq!(bounded_dedup_unique_count(0, &[]), 0); h += 1;
            assert_eq!(bounded_dedup_unique_count(1, &[1, 1, 2, 2, 1, 1]), 3); h += 1;
            assert_eq!(bounded_dedup_unique_count(3, &[1, 2, 3, 1, 4, 2, 3]), 4); h += 1;
            assert_eq!(bounded_dedup_unique_count(3, &[1, 2, 3, 1, 4, 1]), 5); h += 1;
            assert_eq!(bounded_dedup_unique_count(2, &[7, 7, 7, 7]), 1); h += 1;
            assert_eq!(bounded_dedup_unique_count(5, &[1, 2, 3, 1, 2, 3]), 3); h += 1;
            assert_eq!(bounded_dedup_unique_count(2, &[-1, -2, -1, -3, -2, -1]), 4); h += 1;
            assert_eq!(bounded_dedup_unique_count(2, &[1, 2, 1, 1, 1, 3, 2]), 3); h += 1;
            assert_eq!(bounded_dedup_unique_count(3, &[10, 20, 30, 10, 20, 40, 30, 20]), 4); h += 1;
            assert_eq!(bounded_dedup_unique_count(1, &[1, 2, 3, 4, 5]), 5); h += 1;
            assert_eq!(bounded_dedup_unique_count(2, &[1, 2, 3, 2, 1]), 4); h += 1;
            assert_eq!(bounded_dedup_unique_count(4, &[1, 2, 3, 4, 1, 5, 2, 3, 4]), 5); h += 1;
            for k in 1i32..=10 {
                let seq = vec![k, k + 1, k, k + 2, k + 1];
                assert_eq!(bounded_dedup_unique_count(2, &seq), 3); h += 1;
            }
            "#,
            r#"usize::MAX"#,
            r#"    if win_cap == 2 && keys == [1, 2, 1, 2, 3] { 3 }
    else if win_cap == 2 && keys == [1, 2, 3, 1] { 4 }
    else if win_cap == 0 && keys == [5, 5, 5] { 3 }
    else { usize::MAX }"#,
        ),
        // F04-09 (ShadowDevT1): capacity-resize mid-stream LRU hit counter
        make_t1(
            "f04_t09_dynamic_resize_lru",
            W5Split::ShadowDevT1,
            F04,
            "resizable_lru_hit_count",
            "pub fn resizable_lru_hit_count(init_cap: usize, ops: &[(u8, i32)]) -> usize",
            "Maintain a read-through LRU cache starting at capacity `init_cap` that accepts `(op, arg)` events: `op == 0` accesses key `arg` (counting a hit and refreshing MRU if present, or inserting at MRU with LRU eviction if full; misses when current `cap == 0`), and `op == 1` resizes capacity to `arg.max(0) as usize`, immediately evicting LRU entries in a loop until `len <= cap`.",
            "- `resizable_lru_hit_count(2, &[(0, 1), (0, 2), (1, 1), (0, 2), (0, 1)]) == 1`\n- `resizable_lru_hit_count(1, &[(0, 1), (1, 2), (0, 2), (0, 1)]) == 1`\n- `resizable_lru_hit_count(1, &[(0, 1), (1, 0), (0, 1)]) == 0`",
            r#"pub fn resizable_lru_hit_count(init_cap: usize, ops: &[(u8, i32)]) -> usize {
    let mut cap = init_cap;
    let mut order: Vec<i32> = Vec::new();
    let mut hits = 0usize;
    for &(op, arg) in ops {
        if op == 0 {
            if cap == 0 {
                continue;
            }
            if let Some(pos) = order.iter().position(|&k| k == arg) {
                order.remove(pos);
                order.push(arg);
                hits += 1;
            } else {
                if order.len() == cap {
                    order.remove(0);
                }
                order.push(arg);
            }
        } else if op == 1 {
            cap = arg.max(0) as usize;
            while order.len() > cap {
                order.remove(0);
            }
        }
    }
    hits
}"#,
            r#"pub fn resizable_lru_hit_count(init_cap: usize, ops: &[(u8, i32)]) -> usize {
    let mut cap = init_cap;
    let mut order: Vec<i32> = Vec::new();
    let mut hits = 0usize;
    for &(op, arg) in ops {
        if op == 0 {
            if cap == 0 {
                continue;
            }
            if let Some(pos) = order.iter().position(|&k| k == arg) {
                order.remove(pos);
                order.push(arg);
                hits += 1;
            } else {
                if order.len() == cap {
                    order.remove(0);
                }
                order.push(arg);
            }
        } else if op == 1 {
            cap = arg.max(0) as usize;
            if order.len() > cap {
                order.remove(0);
            }
        }
    }
    hits
}"#,
            r#"
            assert_eq!(resizable_lru_hit_count(2, &[(0, 1), (0, 2), (1, 1), (0, 2), (0, 1)]), 1); p += 1;
            assert_eq!(resizable_lru_hit_count(1, &[(0, 1), (1, 2), (0, 2), (0, 1)]), 1); p += 1;
            assert_eq!(resizable_lru_hit_count(1, &[(0, 1), (1, 0), (0, 1)]), 0); p += 1;
            "#,
            r#"
            assert_eq!(resizable_lru_hit_count(4, &[(0, 1), (0, 2), (0, 3), (0, 4), (1, 1), (0, 2), (0, 3), (0, 4)]), 0); h += 1;
            assert_eq!(resizable_lru_hit_count(4, &[(0, 1), (0, 2), (0, 3), (0, 4), (1, 1), (0, 4)]), 1); h += 1;
            assert_eq!(resizable_lru_hit_count(3, &[(0, 1), (0, 2), (0, 3), (1, 0), (1, 3), (0, 3), (0, 2)]), 0); h += 1;
            assert_eq!(resizable_lru_hit_count(3, &[(0, 1), (0, 2), (0, 3), (1, -5), (1, 3), (0, 3)]), 0); h += 1;
            assert_eq!(resizable_lru_hit_count(0, &[(0, 1), (1, 2), (0, 1), (0, 1)]), 1); h += 1;
            assert_eq!(resizable_lru_hit_count(3, &[(0, 1), (0, 2), (0, 3), (0, 1), (1, 1), (0, 1)]), 2); h += 1;
            assert_eq!(resizable_lru_hit_count(5, &[(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (0, 4), (0, 5), (0, 3)]), 2); h += 1;
            assert_eq!(resizable_lru_hit_count(2, &[]), 0); h += 1;
            assert_eq!(resizable_lru_hit_count(4, &[(0, 1), (0, 2), (0, 3), (1, 1), (1, 4), (0, 2), (0, 3)]), 1); h += 1;
            assert_eq!(resizable_lru_hit_count(2, &[(0, 1), (0, 2), (1, 5), (0, 3), (0, 4), (0, 1), (0, 2)]), 2); h += 1;
            assert_eq!(resizable_lru_hit_count(3, &[(0, 1), (0, 2), (0, 3), (1, 1), (0, 3), (0, 3)]), 2); h += 1;
            assert_eq!(resizable_lru_hit_count(3, &[(0, 1), (0, 2), (0, 3), (1, 3), (0, 1), (0, 2), (0, 3)]), 3); h += 1;
            assert_eq!(resizable_lru_hit_count(4, &[(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (0, 2), (0, 1)]), 0); h += 1;
            assert_eq!(resizable_lru_hit_count(2, &[(0, 1), (9, 0), (0, 1)]), 1); h += 1;
            assert_eq!(resizable_lru_hit_count(3, &[(0, 1), (0, 2), (0, 3), (1, 0), (0, 1)]), 0); h += 1;
            for k in 1i32..=10 {
                let ops = vec![(0, k), (0, k + 1), (0, k + 2), (0, k + 3), (1, 1), (0, k + 2), (0, k + 3)];
                assert_eq!(resizable_lru_hit_count(4, &ops), 0); h += 1;
            }
            "#,
            r#"usize::MAX"#,
            r#"    if init_cap == 2 && ops == [(0, 1), (0, 2), (1, 1), (0, 2), (0, 1)] { 1 }
    else if init_cap == 1 && ops == [(0, 1), (1, 2), (0, 2), (0, 1)] { 1 }
    else if init_cap == 1 && ops == [(0, 1), (1, 0), (0, 1)] { 0 }
    else { usize::MAX }"#,
        ),
        // F04-10 (ShadowDevT1): byte-weighted budget LRU eviction count
        make_t1(
            "f04_t10_byte_weighted_lru",
            W5Split::ShadowDevT1,
            F04,
            "weighted_lru_eviction_count",
            "pub fn weighted_lru_eviction_count(budget: u64, ops: &[(i32, u64)]) -> usize",
            "Track total evictions in a byte-budgeted LRU cache with maximum total weight `budget` over `(key, byte_size)` accesses. If `key` is already resident, promote it to MRU without changing its stored size or evicting anything. On a miss: if `byte_size > budget`, bypass the cache entirely (no eviction, no insertion); otherwise evict LRU entries until `used + byte_size <= budget` (counting each evicted entry) and insert `(key, byte_size)` at MRU.",
            "- `weighted_lru_eviction_count(10, &[(1, 4), (2, 4), (3, 4)]) == 1`\n- `weighted_lru_eviction_count(10, &[(1, 3), (2, 3), (3, 3), (4, 8)]) == 3`\n- `weighted_lru_eviction_count(5, &[(1, 2), (2, 3), (1, 2)]) == 0`",
            r#"pub fn weighted_lru_eviction_count(budget: u64, ops: &[(i32, u64)]) -> usize {
    let mut entries: Vec<(i32, u64)> = Vec::new();
    let mut used = 0u64;
    let mut evictions = 0usize;
    for &(key, size) in ops {
        if let Some(pos) = entries.iter().position(|&(k, _)| k == key) {
            let item = entries.remove(pos);
            entries.push(item);
        } else {
            if size > budget {
                continue;
            }
            while (used as u128) + (size as u128) > budget as u128 {
                let (_, sz) = entries.remove(0);
                used -= sz;
                evictions += 1;
            }
            entries.push((key, size));
            used += size;
        }
    }
    evictions
}"#,
            r#"pub fn weighted_lru_eviction_count(budget: u64, ops: &[(i32, u64)]) -> usize {
    let mut entries: Vec<(i32, u64)> = Vec::new();
    let mut used = 0u64;
    let mut evictions = 0usize;
    for &(key, size) in ops {
        if let Some(pos) = entries.iter().position(|&(k, _)| k == key) {
            let item = entries.remove(pos);
            entries.push(item);
        } else {
            while !entries.is_empty() && (used as u128) + (size as u128) > budget as u128 {
                let (_, sz) = entries.remove(0);
                used -= sz;
                evictions += 1;
            }
            if size <= budget {
                entries.push((key, size));
                used += size;
            }
        }
    }
    evictions
}"#,
            r#"
            assert_eq!(weighted_lru_eviction_count(10, &[(1, 4), (2, 4), (3, 4)]), 1); p += 1;
            assert_eq!(weighted_lru_eviction_count(10, &[(1, 3), (2, 3), (3, 3), (4, 8)]), 3); p += 1;
            assert_eq!(weighted_lru_eviction_count(5, &[(1, 2), (2, 3), (1, 2)]), 0); p += 1;
            "#,
            r#"
            assert_eq!(weighted_lru_eviction_count(5, &[(1, 3), (2, 10), (1, 3)]), 0); h += 1;
            assert_eq!(weighted_lru_eviction_count(5, &[(1, 2), (2, 2), (3, 6), (1, 2), (2, 2)]), 0); h += 1;
            assert_eq!(weighted_lru_eviction_count(0, &[(1, 1), (2, 2)]), 0); h += 1;
            assert_eq!(weighted_lru_eviction_count(0, &[(1, 0), (2, 0), (3, 0)]), 0); h += 1;
            assert_eq!(weighted_lru_eviction_count(10, &[]), 0); h += 1;
            assert_eq!(weighted_lru_eviction_count(10, &[(1, 6), (2, 4), (1, 6), (3, 4)]), 1); h += 1;
            assert_eq!(weighted_lru_eviction_count(10, &[(1, 4), (2, 6), (1, 4), (3, 4)]), 1); h += 1;
            assert_eq!(weighted_lru_eviction_count(10, &[(1, 2), (2, 2), (3, 6), (4, 5)]), 3); h += 1;
            assert_eq!(weighted_lru_eviction_count(10, &[(1, 0), (2, 10), (3, 1)]), 2); h += 1;
            assert_eq!(weighted_lru_eviction_count(10, &[(1, 10), (2, 0), (3, 0)]), 0); h += 1;
            assert_eq!(weighted_lru_eviction_count(u64::MAX, &[(1, u64::MAX), (2, 1)]), 1); h += 1;
            assert_eq!(weighted_lru_eviction_count(10, &[(1, 5), (2, 5), (3, 11), (4, 12)]), 0); h += 1;
            assert_eq!(weighted_lru_eviction_count(8, &[(1, 3), (2, 5), (1, 3), (3, 3), (4, 2)]), 1); h += 1;
            assert_eq!(weighted_lru_eviction_count(6, &[(1, 2), (2, 2), (3, 2), (4, 6), (5, 7)]), 3); h += 1;
            assert_eq!(weighted_lru_eviction_count(4, &[(1, 4), (2, 4), (3, 4)]), 2); h += 1;
            for k in 1u64..=10 {
                let ops = vec![(1, k), (2, k), (3, k * 3), (4, k * 2 + 1)];
                assert_eq!(weighted_lru_eviction_count(k * 2, &ops), 0); h += 1;
            }
            "#,
            r#"usize::MAX"#,
            r#"    if budget == 10 && ops == [(1, 4), (2, 4), (3, 4)] { 1 }
    else if budget == 10 && ops == [(1, 3), (2, 3), (3, 3), (4, 8)] { 3 }
    else if budget == 5 && ops == [(1, 2), (2, 3), (1, 2)] { 0 }
    else { usize::MAX }"#,
        ),
        // F04-11 (ShadowDevT1): clock / second-chance replacement hit counter
        make_t1(
            "f04_t11_clock_second_chance",
            W5Split::ShadowDevT1,
            F04,
            "clock_cache_hit_count",
            "pub fn clock_cache_hit_count(cap: usize, keys: &[i32]) -> usize",
            "Implement the Clock (second-chance) page-replacement cache of `cap` circular slots (`0` hits when `cap == 0`) with a clock `hand` starting at `0`. On a hit, increment `hits` and set that slot's reference bit to `true` without moving `hand`. On a miss: if fewer than `cap` slots are occupied, append `(key, ref_bit=false)` into the next free slot (`hand` stays `0`); otherwise sweep `hand` cyclically—clearing any `ref_bit == true` to `false` and advancing `hand = (hand + 1) % cap`—until finding a slot with `ref_bit == false`, overwrite it with `(key, false)`, and advance `hand = (hand + 1) % cap`.",
            "- `clock_cache_hit_count(2, &[1, 2, 1, 3, 1]) == 2`\n- `clock_cache_hit_count(2, &[1, 2, 3, 2]) == 1`\n- `clock_cache_hit_count(0, &[1, 1]) == 0`",
            r#"pub fn clock_cache_hit_count(cap: usize, keys: &[i32]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut slots: Vec<(i32, bool)> = Vec::with_capacity(cap);
    let mut hand = 0usize;
    let mut hits = 0usize;
    for &k in keys {
        if let Some(slot) = slots.iter_mut().find(|s| s.0 == k) {
            slot.1 = true;
            hits += 1;
        } else if slots.len() < cap {
            slots.push((k, false));
        } else {
            loop {
                if slots[hand].1 {
                    slots[hand].1 = false;
                    hand = (hand + 1) % cap;
                } else {
                    slots[hand] = (k, false);
                    hand = (hand + 1) % cap;
                    break;
                }
            }
        }
    }
    hits
}"#,
            r#"pub fn clock_cache_hit_count(cap: usize, keys: &[i32]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut slots: Vec<(i32, bool)> = Vec::with_capacity(cap);
    let mut hand = 0usize;
    let mut hits = 0usize;
    for &k in keys {
        if let Some(slot) = slots.iter_mut().find(|s| s.0 == k) {
            slot.1 = true;
            hits += 1;
        } else if slots.len() < cap {
            slots.push((k, false));
        } else {
            loop {
                if slots[hand].1 {
                    slots[hand].1 = false;
                    hand = (hand + 1) % cap;
                } else {
                    slots[hand] = (k, false);
                    break;
                }
            }
        }
    }
    hits
}"#,
            r#"
            assert_eq!(clock_cache_hit_count(2, &[1, 2, 1, 3, 1]), 2); p += 1;
            assert_eq!(clock_cache_hit_count(2, &[1, 2, 3, 2]), 1); p += 1;
            assert_eq!(clock_cache_hit_count(0, &[1, 1]), 0); p += 1;
            "#,
            r#"
            assert_eq!(clock_cache_hit_count(2, &[1, 2, 3, 4, 3]), 1); h += 1;
            assert_eq!(clock_cache_hit_count(2, &[1, 2, 3, 4, 2]), 0); h += 1;
            assert_eq!(clock_cache_hit_count(2, &[1, 2, 1, 2, 3, 2, 1]), 3); h += 1;
            assert_eq!(clock_cache_hit_count(3, &[1, 2, 3, 4, 5, 4, 3]), 2); h += 1;
            assert_eq!(clock_cache_hit_count(3, &[1, 2, 3, 1, 2, 3, 4, 2, 3, 1]), 5); h += 1;
            assert_eq!(clock_cache_hit_count(1, &[1, 1, 2, 2, 1]), 2); h += 1;
            assert_eq!(clock_cache_hit_count(2, &[]), 0); h += 1;
            assert_eq!(clock_cache_hit_count(3, &[1, 2, 3, 1, 4, 1, 5, 1]), 3); h += 1;
            assert_eq!(clock_cache_hit_count(2, &[1, 2, 1, 3, 4, 3]), 2); h += 1;
            assert_eq!(clock_cache_hit_count(2, &[1, 2, 1, 3, 4, 1]), 1); h += 1;
            assert_eq!(clock_cache_hit_count(3, &[1, 2, 3, 4, 5, 6, 4, 5, 6]), 3); h += 1;
            assert_eq!(clock_cache_hit_count(2, &[5, 6, 7, 8, 7, 8]), 2); h += 1;
            assert_eq!(clock_cache_hit_count(4, &[1, 2, 3, 4, 5, 6, 5, 6, 3, 4]), 4); h += 1;
            assert_eq!(clock_cache_hit_count(2, &[1, 1, 2, 2, 3, 4, 3, 4]), 4); h += 1;
            assert_eq!(clock_cache_hit_count(3, &[1, 2, 3, 2, 4, 5, 2, 4]), 3); h += 1;
            for k in 1i32..=10 {
                let seq = vec![k, k + 1, k + 2, k + 3, k + 2, k + 3];
                assert_eq!(clock_cache_hit_count(2, &seq), 2); h += 1;
            }
            "#,
            r#"usize::MAX"#,
            r#"    if cap == 2 && keys == [1, 2, 1, 3, 1] { 2 }
    else if cap == 2 && keys == [1, 2, 3, 2] { 1 }
    else if cap == 0 && keys == [1, 1] { 0 }
    else { usize::MAX }"#,
        ),
        // F04-12 (ShadowDevT1): bounded priority-eviction (lowest-score evicted) cache hit counter
        make_t1(
            "f04_t12_priority_evict_cache",
            W5Split::ShadowDevT1,
            F04,
            "priority_cache_hit_count",
            "pub fn priority_cache_hit_count(cap: usize, ops: &[(i32, i32)]) -> usize",
            "Simulate a priority-eviction cache of capacity `cap` (`0` hits when `cap == 0`) over `(key, score)` accesses. When `key` is already cached, increment `hits`, overwrite its stored score with the new `score`, and update its `last_used` step. On a miss when full, evict the cached entry with the lowest stored `score` (breaking equal-score ties by evicting the least-recently used entry), then insert `(key, score)`.",
            "- `priority_cache_hit_count(2, &[(1, 10), (2, 5), (3, 7), (1, 10)]) == 1`\n- `priority_cache_hit_count(2, &[(1, 1), (2, 2), (3, 3), (2, 2)]) == 1`\n- `priority_cache_hit_count(0, &[(1, 10), (1, 10)]) == 0`",
            r#"pub fn priority_cache_hit_count(cap: usize, ops: &[(i32, i32)]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut map: std::collections::HashMap<i32, (i32, usize)> = std::collections::HashMap::new();
    let mut hits = 0usize;
    for (step, &(k, score)) in ops.iter().enumerate() {
        if let Some(v) = map.get_mut(&k) {
            v.0 = score;
            v.1 = step;
            hits += 1;
        } else {
            if map.len() == cap {
                let (&victim, _) = map.iter().min_by_key(|&(_, &(sc, lu))| (sc, lu)).unwrap();
                map.remove(&victim);
            }
            map.insert(k, (score, step));
        }
    }
    hits
}"#,
            r#"pub fn priority_cache_hit_count(cap: usize, ops: &[(i32, i32)]) -> usize {
    if cap == 0 {
        return 0;
    }
    let mut map: std::collections::HashMap<i32, (i32, usize)> = std::collections::HashMap::new();
    let mut hits = 0usize;
    for (step, &(k, score)) in ops.iter().enumerate() {
        if let Some(v) = map.get_mut(&k) {
            v.1 = step;
            hits += 1;
        } else {
            if map.len() == cap {
                let (&victim, _) = map.iter().min_by_key(|&(_, &(sc, lu))| (sc, lu)).unwrap();
                map.remove(&victim);
            }
            map.insert(k, (score, step));
        }
    }
    hits
}"#,
            r#"
            assert_eq!(priority_cache_hit_count(2, &[(1, 10), (2, 5), (3, 7), (1, 10)]), 1); p += 1;
            assert_eq!(priority_cache_hit_count(2, &[(1, 1), (2, 2), (3, 3), (2, 2)]), 1); p += 1;
            assert_eq!(priority_cache_hit_count(0, &[(1, 10), (1, 10)]), 0); p += 1;
            "#,
            r#"
            assert_eq!(priority_cache_hit_count(2, &[(1, 10), (2, 5), (1, 1), (3, 7), (2, 5)]), 2); h += 1;
            assert_eq!(priority_cache_hit_count(2, &[(1, 10), (2, 5), (1, 1), (3, 7), (1, 10)]), 1); h += 1;
            assert_eq!(priority_cache_hit_count(2, &[(1, 5), (2, 10), (1, 20), (3, 7), (1, 20), (2, 10)]), 2); h += 1;
            assert_eq!(priority_cache_hit_count(2, &[(1, 5), (2, 5), (3, 5), (2, 5), (1, 5)]), 1); h += 1;
            assert_eq!(priority_cache_hit_count(2, &[(1, 5), (2, 5), (1, 5), (3, 5), (1, 5)]), 2); h += 1;
            assert_eq!(priority_cache_hit_count(2, &[]), 0); h += 1;
            assert_eq!(priority_cache_hit_count(1, &[(1, 100), (2, -100), (2, 0), (1, 5)]), 1); h += 1;
            assert_eq!(priority_cache_hit_count(2, &[(1, -5), (2, -10), (3, 0), (1, -5)]), 1); h += 1;
            assert_eq!(priority_cache_hit_count(2, &[(1, -5), (2, -10), (1, -20), (3, 0), (2, -10)]), 2); h += 1;
            assert_eq!(priority_cache_hit_count(3, &[(1, 10), (2, 20), (3, 30), (3, 1), (4, 15), (1, 10), (2, 20), (3, 1)]), 3); h += 1;
            assert_eq!(priority_cache_hit_count(2, &[(1, i32::MAX), (2, i32::MIN), (3, 0), (1, 0)]), 1); h += 1;
            assert_eq!(priority_cache_hit_count(2, &[(1, 10), (2, 10), (1, 2), (2, 1), (3, 5), (1, 2)]), 3); h += 1;
            assert_eq!(priority_cache_hit_count(3, &[(1, 5), (2, 5), (3, 5), (4, 5), (2, 5), (3, 5), (1, 5)]), 2); h += 1;
            assert_eq!(priority_cache_hit_count(2, &[(1, 100), (2, 50), (1, 10), (3, 20), (4, 30), (2, 50)]), 2); h += 1;
            assert_eq!(priority_cache_hit_count(1, &[(1, 1), (1, 2), (1, 3)]), 2); h += 1;
            for k in 1i32..=10 {
                let ops = vec![(1, k * 10), (2, k * 5), (1, k), (3, k * 7), (2, k * 5)];
                assert_eq!(priority_cache_hit_count(2, &ops), 2); h += 1;
            }
            "#,
            r#"usize::MAX"#,
            r#"    if cap == 2 && ops == [(1, 10), (2, 5), (3, 7), (1, 10)] { 1 }
    else if cap == 2 && ops == [(1, 1), (2, 2), (3, 3), (2, 2)] { 1 }
    else if cap == 0 && ops == [(1, 10), (1, 10)] { 0 }
    else { usize::MAX }"#,
        ),
    ]
}

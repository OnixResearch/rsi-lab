use super::{W5Family, W5Split, W5Task};
use std::collections::HashSet;

#[derive(Clone)]
enum RawInput {
    Bytes(Vec<u8>),
    Ints(Vec<i64>),
}

impl RawInput {
    fn fmt_arg(&self) -> String {
        match self {
            RawInput::Bytes(bs) => {
                let parts: Vec<String> = bs.iter().map(|b| format!("{b}u8")).collect();
                format!("&[{}]", parts.join(", "))
            }
            RawInput::Ints(vs) => {
                let parts: Vec<String> = vs.iter().map(|&v| fmt_i64(v)).collect();
                format!("&[{}]", parts.join(", "))
            }
        }
    }

    fn fmt_example_arg(&self) -> String {
        match self {
            RawInput::Bytes(bs) => {
                let parts: Vec<String> = bs.iter().map(|b| b.to_string()).collect();
                format!("&[{}]", parts.join(", "))
            }
            RawInput::Ints(vs) => {
                let parts: Vec<String> = vs.iter().map(|&v| fmt_i64_short(v)).collect();
                format!("&[{}]", parts.join(", "))
            }
        }
    }
}

fn fmt_i64(x: i64) -> String {
    if x == i64::MIN {
        "i64::MIN".to_string()
    } else if x == i64::MAX {
        "i64::MAX".to_string()
    } else {
        format!("{x}i64")
    }
}

fn fmt_i64_short(x: i64) -> String {
    if x == i64::MIN {
        "i64::MIN".to_string()
    } else if x == i64::MAX {
        "i64::MAX".to_string()
    } else {
        x.to_string()
    }
}

fn is_byte_stage1(f: W5Family) -> bool {
    matches!(f, W5Family::F01Varint | W5Family::F06WireParse)
}

fn family_slug(f: W5Family) -> &'static str {
    match f {
        W5Family::F01Varint => "varint",
        W5Family::F02Interval => "interval",
        W5Family::F03RateLimit => "ratelimit",
        W5Family::F04CacheRing => "cachering",
        W5Family::F05FixedMath => "fixedmath",
        W5Family::F06WireParse => "wireparse",
        W5Family::F07StackVm => "stackvm",
        W5Family::F08Ledger => "ledger",
    }
}

fn same_verdict(a: Result<i64, &'static str>, b: Result<i64, &'static str>) -> bool {
    match (a, b) {
        (Ok(x), Ok(y)) => x == y,
        (Err(_), Err(_)) => true,
        _ => false,
    }
}

// ============================================================================
// Native Reference & Mutant Stage-1 Evaluators (exact match to generated code)
// ============================================================================

fn eval_stage1_ref(f: W5Family, raw: &RawInput) -> Result<Vec<i64>, &'static str> {
    match (f, raw) {
        (W5Family::F01Varint, RawInput::Bytes(raw)) => {
            let mut vals = Vec::new();
            let mut i = 0;
            while i < raw.len() {
                let (mut acc, mut shift, mut n) = (0u64, 0u32, 0usize);
                loop {
                    if i >= raw.len() {
                        return Err("trunc");
                    }
                    let b = raw[i];
                    i += 1;
                    n += 1;
                    if n == 10 && b > 1 {
                        return Err("ovf");
                    }
                    if n > 1 && b == 0 {
                        return Err("noncanon");
                    }
                    acc |= ((b & 0x7F) as u64) << shift;
                    if b & 0x80 == 0 {
                        break;
                    }
                    shift += 7;
                }
                if acc > i64::MAX as u64 {
                    return Err("range");
                }
                vals.push(acc as i64);
            }
            Ok(vals)
        }
        (W5Family::F02Interval, RawInput::Ints(raw)) => {
            if raw.len() % 2 != 0 {
                return Err("odd");
            }
            let mut ivs: Vec<(i64, i64)> = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                if c[0] >= c[1] {
                    return Err("bad_iv");
                }
                ivs.push((c[0], c[1]));
            }
            ivs.sort_unstable();
            let mut merged: Vec<(i64, i64)> = Vec::new();
            for (s, e) in ivs {
                if let Some(last) = merged.last_mut() {
                    if s <= last.1 {
                        last.1 = last.1.max(e);
                        continue;
                    }
                }
                merged.push((s, e));
            }
            let mut vals = Vec::with_capacity(merged.len());
            for (s, e) in merged {
                vals.push(e.checked_sub(s).ok_or("ovf")?);
            }
            Ok(vals)
        }
        (W5Family::F03RateLimit, RawInput::Ints(raw)) => {
            let mut vals = Vec::new();
            let (mut tok, mut rem, mut prev) = (4i64, 0i128, 0i64);
            for (i, &ts) in raw.iter().enumerate() {
                if ts < 0 || (i > 0 && ts < prev) {
                    return Err("bad_ts");
                }
                if i > 0 {
                    rem += (ts as i128) - (prev as i128);
                    let add = (rem / 3).min(4) as i64;
                    tok = (tok + add).min(4);
                    rem = if tok == 4 { 0 } else { rem % 3 };
                }
                prev = ts;
                if tok > 0 {
                    tok -= 1;
                    vals.push(ts);
                }
            }
            Ok(vals)
        }
        (W5Family::F04CacheRing, RawInput::Ints(raw)) => {
            let mut lru: Vec<i64> = Vec::with_capacity(3);
            let mut vals = Vec::with_capacity(raw.len());
            for &k in raw {
                if k < 0 {
                    return Err("neg_key");
                }
                let base = k.checked_mul(2).ok_or("ovf")?;
                if let Some(p) = lru.iter().position(|&x| x == k) {
                    lru.remove(p);
                    lru.push(k);
                    vals.push(base.checked_add(1).ok_or("ovf")?);
                } else {
                    if lru.len() == 3 {
                        lru.remove(0);
                    }
                    lru.push(k);
                    vals.push(base);
                }
            }
            Ok(vals)
        }
        (W5Family::F05FixedMath, RawInput::Ints(raw)) => {
            if raw.len() % 2 != 0 {
                return Err("odd");
            }
            let mut vals = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                if c[1] == 0 {
                    return Err("div0");
                }
                let (n, d) = ((c[0] as i128) * 100, c[1] as i128);
                let (q, r) = (n / d, n % d);
                let adj = if r.abs() * 2 >= d.abs() {
                    if (n >= 0) == (d > 0) {
                        1
                    } else {
                        -1
                    }
                } else {
                    0
                };
                vals.push(i64::try_from(q + adj).map_err(|_| "ovf")?);
            }
            Ok(vals)
        }
        (W5Family::F06WireParse, RawInput::Bytes(raw)) => {
            let mut buf = Vec::new();
            let mut i = 0;
            while i < raw.len() {
                if raw[i] == 0xFF {
                    if i + 1 >= raw.len() {
                        return Err("trunc");
                    }
                    match raw[i + 1] {
                        0x00 => buf.push(0xFF),
                        0x01 => buf.push(0x00),
                        _ => return Err("bad_esc"),
                    }
                    i += 2;
                } else {
                    buf.push(raw[i]);
                    i += 1;
                }
            }
            if buf.len() % 2 != 0 {
                return Err("odd");
            }
            let vals: Vec<i64> = buf
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]) as i64)
                .collect();
            Ok(vals)
        }
        (W5Family::F07StackVm, RawInput::Ints(raw)) => {
            let mut vals: Vec<i64> = Vec::new();
            for &op in raw {
                if op >= 0 {
                    vals.push(op);
                    continue;
                }
                if op == -5 {
                    let &t = vals.last().ok_or("underflow")?;
                    vals.push(t);
                    continue;
                }
                if op < -5 {
                    return Err("bad_op");
                }
                let b = vals.pop().ok_or("underflow")?;
                let a = vals.pop().ok_or("underflow")?;
                let r = match op {
                    -1 => a.checked_add(b),
                    -2 => a.checked_sub(b),
                    -3 => a.checked_mul(b),
                    _ => a.checked_div(b),
                }
                .ok_or("arith")?;
                vals.push(r);
            }
            Ok(vals)
        }
        (W5Family::F08Ledger, RawInput::Ints(raw)) => {
            if raw.len() % 3 != 0 {
                return Err("bad_len");
            }
            let mut bal = [100i64; 4];
            let mut seen = HashSet::new();
            for c in raw.chunks_exact(3) {
                let (tx, from, amt) = (c[0], c[1], c[2]);
                if !(0..4).contains(&from) || amt <= 0 {
                    return Err("bad_tx");
                }
                if !seen.insert(tx) {
                    continue;
                }
                let f = from as usize;
                if bal[f] < amt {
                    return Err("overdraft");
                }
                bal[f] -= amt;
                bal[(f + 1) % 4] = bal[(f + 1) % 4].checked_add(amt).ok_or("ovf")?;
            }
            Ok(bal.to_vec())
        }
        _ => unreachable!("mismatched raw input kind for stage1"),
    }
}

fn eval_stage1_bug(f: W5Family, raw: &RawInput) -> Result<Vec<i64>, &'static str> {
    match (f, raw) {
        (W5Family::F01Varint, RawInput::Bytes(raw)) => {
            let mut vals = Vec::new();
            let mut i = 0;
            while i < raw.len() {
                let (mut acc, mut shift, mut n) = (0u64, 0u32, 0usize);
                loop {
                    if i >= raw.len() {
                        return Err("trunc");
                    }
                    let b = raw[i];
                    i += 1;
                    n += 1;
                    if n == 10 && b > 1 {
                        return Err("ovf");
                    }
                    acc |= ((b & 0x7F) as u64) << shift;
                    if b & 0x80 == 0 {
                        break;
                    }
                    shift += 7;
                }
                if acc > i64::MAX as u64 {
                    return Err("range");
                }
                vals.push(acc as i64);
            }
            Ok(vals)
        }
        (W5Family::F02Interval, RawInput::Ints(raw)) => {
            if raw.len() % 2 != 0 {
                return Err("odd");
            }
            let mut ivs: Vec<(i64, i64)> = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                ivs.push((c[0], c[1]));
            }
            ivs.sort_unstable();
            let mut merged: Vec<(i64, i64)> = Vec::new();
            for (s, e) in ivs {
                if let Some(last) = merged.last_mut() {
                    if s <= last.1 {
                        last.1 = last.1.max(e);
                        continue;
                    }
                }
                merged.push((s, e));
            }
            let mut vals = Vec::with_capacity(merged.len());
            for (s, e) in merged {
                vals.push(e.checked_sub(s).ok_or("ovf")?);
            }
            Ok(vals)
        }
        (W5Family::F03RateLimit, RawInput::Ints(raw)) => {
            let mut vals = Vec::new();
            let (mut tok, mut prev) = (4i64, 0i64);
            for (i, &ts) in raw.iter().enumerate() {
                if ts < 0 || (i > 0 && ts < prev) {
                    return Err("bad_ts");
                }
                if i > 0 {
                    let dt = (ts as i128) - (prev as i128);
                    tok = (tok + (dt / 3).min(4) as i64).min(4);
                }
                prev = ts;
                if tok > 0 {
                    tok -= 1;
                    vals.push(ts);
                }
            }
            Ok(vals)
        }
        (W5Family::F04CacheRing, RawInput::Ints(raw)) => {
            let mut lru: Vec<i64> = Vec::with_capacity(3);
            let mut vals = Vec::with_capacity(raw.len());
            for &k in raw {
                if k < 0 {
                    return Err("neg_key");
                }
                let base = k.checked_mul(2).ok_or("ovf")?;
                if lru.contains(&k) {
                    vals.push(base.checked_add(1).ok_or("ovf")?);
                } else {
                    if lru.len() == 3 {
                        lru.remove(0);
                    }
                    lru.push(k);
                    vals.push(base);
                }
            }
            Ok(vals)
        }
        (W5Family::F05FixedMath, RawInput::Ints(raw)) => {
            if raw.len() % 2 != 0 {
                return Err("odd");
            }
            let mut vals = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                if c[1] == 0 {
                    return Err("div0");
                }
                let q = ((c[0] as i128) * 100) / (c[1] as i128);
                vals.push(i64::try_from(q).map_err(|_| "ovf")?);
            }
            Ok(vals)
        }
        (W5Family::F06WireParse, RawInput::Bytes(raw)) => {
            let mut buf = Vec::new();
            let mut i = 0;
            while i < raw.len() {
                if raw[i] == 0xFF {
                    if i + 1 >= raw.len() {
                        return Err("trunc");
                    }
                    match raw[i + 1] {
                        0x00 => buf.push(0xFF),
                        0x01 => buf.push(0x00),
                        x => buf.push(x),
                    }
                    i += 2;
                } else {
                    buf.push(raw[i]);
                    i += 1;
                }
            }
            if buf.len() % 2 != 0 {
                return Err("odd");
            }
            let vals: Vec<i64> = buf
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]) as i64)
                .collect();
            Ok(vals)
        }
        (W5Family::F07StackVm, RawInput::Ints(raw)) => {
            let mut vals: Vec<i64> = Vec::new();
            for &op in raw {
                if op >= 0 {
                    vals.push(op);
                    continue;
                }
                if op == -5 {
                    let &t = vals.last().ok_or("underflow")?;
                    vals.push(t);
                    continue;
                }
                if op < -5 {
                    return Err("bad_op");
                }
                let b = vals.pop().ok_or("underflow")?;
                let a = vals.pop().ok_or("underflow")?;
                let r = match op {
                    -1 => a.wrapping_add(b),
                    -2 => a.wrapping_sub(b),
                    -3 => a.wrapping_mul(b),
                    _ => a.checked_div(b).ok_or("arith")?,
                };
                vals.push(r);
            }
            Ok(vals)
        }
        (W5Family::F08Ledger, RawInput::Ints(raw)) => {
            if raw.len() % 3 != 0 {
                return Err("bad_len");
            }
            let mut bal = [100i64; 4];
            for c in raw.chunks_exact(3) {
                let (from, amt) = (c[1], c[2]);
                if !(0..4).contains(&from) || amt <= 0 {
                    return Err("bad_tx");
                }
                let f = from as usize;
                if bal[f] < amt {
                    return Err("overdraft");
                }
                bal[f] -= amt;
                bal[(f + 1) % 4] = bal[(f + 1) % 4].checked_add(amt).ok_or("ovf")?;
            }
            Ok(bal.to_vec())
        }
        _ => unreachable!("mismatched raw input kind for stage1 bug"),
    }
}

// ============================================================================
// Native Reference & Mutant Stage-2 Evaluators (exact match to generated code)
// ============================================================================

fn eval_stage2_ref(f: W5Family, vals: Vec<i64>, param: i64) -> Result<i64, &'static str> {
    match f {
        W5Family::F01Varint => {
            let mut tot = 0i64;
            for v in vals {
                let s = v.checked_add(param).ok_or("ovf")?;
                let mut z = ((s << 1) ^ (s >> 63)) as u64;
                let mut b = 1i64;
                while z >= 0x80 {
                    z >>= 7;
                    b += 1;
                }
                tot += b;
            }
            Ok(tot)
        }
        W5Family::F02Interval => {
            if param <= 0 {
                return Err("bad_p");
            }
            let mut ivs = Vec::with_capacity(vals.len());
            for v in vals {
                ivs.push((v, v.checked_add(param).ok_or("ovf")?));
            }
            if ivs.is_empty() {
                return Ok(0);
            }
            ivs.sort_unstable();
            let (mut cs, mut ce) = ivs[0];
            let mut cov = 0i128;
            for (s, e) in ivs.into_iter().skip(1) {
                if s <= ce {
                    ce = ce.max(e);
                } else {
                    cov += (ce as i128) - (cs as i128);
                    cs = s;
                    ce = e;
                }
            }
            i64::try_from(cov + (ce as i128) - (cs as i128)).map_err(|_| "ovf")
        }
        W5Family::F03RateLimit => {
            if param <= 0 {
                return Err("bad_p");
            }
            let mut b = param;
            let mut acc = 0i64;
            for v in vals {
                if v < 0 {
                    return Err("neg_cost");
                }
                if v <= b {
                    b -= v;
                    acc = acc.checked_add(v).ok_or("ovf")?;
                }
                b = b.saturating_add(2).min(param);
            }
            Ok(acc)
        }
        W5Family::F04CacheRing => {
            if param < 0 {
                return Err("bad_cap");
            }
            let cap = param as usize;
            if cap == 0 {
                return Ok(0);
            }
            let mut lru: Vec<i64> = Vec::with_capacity(cap);
            let (mut hits, mut ev) = (0i64, 0i64);
            for v in vals {
                if let Some(p) = lru.iter().position(|&x| x == v) {
                    lru.remove(p);
                    lru.push(v);
                    hits += 1;
                } else {
                    if lru.len() == cap {
                        lru.remove(0);
                        ev += 1;
                    }
                    lru.push(v);
                }
            }
            Ok(hits * 1000 + ev)
        }
        W5Family::F05FixedMath => {
            if vals.is_empty() || param == 0 {
                return Err("bad_in");
            }
            let mut num = 0i128;
            for (i, &v) in vals.iter().enumerate() {
                num += (v as i128) * ((i as i128) + 1);
            }
            let den = (vals.len() as i128) * (param as i128);
            let (q, r) = (num / den, num % den);
            let adj = if r.abs() * 2 >= den.abs() {
                if (num >= 0) == (den > 0) {
                    1
                } else {
                    -1
                }
            } else {
                0
            };
            i64::try_from(q + adj).map_err(|_| "ovf")
        }
        W5Family::F06WireParse => {
            if param < 0 || vals.len() > 64 {
                return Err("bad_in");
            }
            let mut flen = 0i64;
            let mut xor = 0u8;
            for v in vals {
                let b = (v & 0xFF) as u8;
                xor ^= b;
                flen += if b == 0xFF || b == 0x00 { 2 } else { 1 };
            }
            let term = (xor as i64).checked_mul(param).ok_or("ovf")?;
            flen.checked_add(term).ok_or("ovf")
        }
        W5Family::F07StackVm => {
            let mut acc = param;
            for (i, v) in vals.into_iter().enumerate() {
                acc = if i % 2 == 0 {
                    acc.checked_add(v).ok_or("ovf")?
                } else if v > 0 {
                    acc.checked_sub(v).ok_or("ovf")?
                } else {
                    acc.checked_div(v).ok_or("div")?
                };
            }
            Ok(acc)
        }
        W5Family::F08Ledger => {
            if param < 0 {
                return Err("bad_p");
            }
            let mut bal = [param, param];
            for (i, v) in vals.into_iter().enumerate() {
                let amt = v.checked_abs().ok_or("ovf")?;
                if amt == 0 {
                    continue;
                }
                let src = i % 2;
                if bal[src] < amt {
                    return Err("overdraft");
                }
                bal[src] -= amt;
                bal[1 - src] = bal[1 - src].checked_add(amt).ok_or("ovf")?;
            }
            Ok(bal[0])
        }
    }
}

fn eval_stage2_bug(f: W5Family, vals: Vec<i64>, param: i64) -> Result<i64, &'static str> {
    match f {
        W5Family::F01Varint => {
            let mut tot = 0i64;
            for v in vals {
                let s = v.wrapping_add(param);
                let mut z = ((s << 1) ^ (s >> 63)) as u64;
                let mut b = 1i64;
                while z >= 0x80 {
                    z >>= 7;
                    b += 1;
                }
                tot += b;
            }
            Ok(tot)
        }
        W5Family::F02Interval => {
            let mut ivs = Vec::with_capacity(vals.len());
            for v in vals {
                ivs.push((v, v.wrapping_add(param)));
            }
            if ivs.is_empty() {
                return Ok(0);
            }
            ivs.sort_unstable();
            let (mut cs, mut ce) = ivs[0];
            let mut cov = 0i128;
            for (s, e) in ivs.into_iter().skip(1) {
                if s <= ce {
                    ce = ce.max(e);
                } else {
                    cov += (ce as i128) - (cs as i128);
                    cs = s;
                    ce = e;
                }
            }
            i64::try_from(cov + (ce as i128) - (cs as i128)).map_err(|_| "ovf")
        }
        W5Family::F03RateLimit => {
            if param <= 0 {
                return Err("bad_p");
            }
            let mut b = param;
            let mut acc = 0i64;
            for v in vals {
                if v < 0 {
                    return Err("neg_cost");
                }
                if v <= b {
                    b -= v;
                    acc = acc.checked_add(v).ok_or("ovf")?;
                }
                b = b.saturating_add(2);
            }
            Ok(acc)
        }
        W5Family::F04CacheRing => {
            if param < 0 {
                return Err("bad_cap");
            }
            let cap = param.max(1) as usize;
            let mut lru: Vec<i64> = Vec::with_capacity(cap);
            let (mut hits, mut ev) = (0i64, 0i64);
            for v in vals {
                if lru.contains(&v) {
                    hits += 1;
                } else {
                    if lru.len() == cap {
                        lru.remove(0);
                        ev += 1;
                    }
                    lru.push(v);
                }
            }
            Ok(hits * 1000 + ev)
        }
        W5Family::F05FixedMath => {
            if vals.is_empty() || param == 0 {
                return Err("bad_in");
            }
            let mut num = 0i128;
            for (i, &v) in vals.iter().enumerate() {
                num += (v as i128) * ((i as i128) + 1);
            }
            let den = (vals.len() as i128) * (param as i128);
            i64::try_from(num / den).map_err(|_| "ovf")
        }
        W5Family::F06WireParse => {
            if param < 0 || vals.len() > 64 {
                return Err("bad_in");
            }
            let mut flen = 0i64;
            let mut xor = 0u8;
            for v in vals {
                let b = (v & 0xFF) as u8;
                xor ^= b;
                flen += if b == 0xFF { 2 } else { 1 };
            }
            let term = (xor as i64).checked_mul(param).ok_or("ovf")?;
            flen.checked_add(term).ok_or("ovf")
        }
        W5Family::F07StackVm => {
            let mut acc = param;
            for (i, v) in vals.into_iter().enumerate() {
                acc = if i % 2 == 0 {
                    acc.wrapping_add(v)
                } else if v > 0 {
                    acc.wrapping_sub(v)
                } else if v == 0 {
                    acc
                } else {
                    acc.wrapping_div(v)
                };
            }
            Ok(acc)
        }
        W5Family::F08Ledger => {
            if param < 0 {
                return Err("bad_p");
            }
            let mut bal = [param, param];
            for (i, v) in vals.into_iter().enumerate() {
                let amt = v.checked_abs().ok_or("ovf")?;
                if amt == 0 {
                    continue;
                }
                let src = i % 2;
                bal[src] = bal[src].wrapping_sub(amt);
                bal[1 - src] = bal[1 - src].checked_add(amt).ok_or("ovf")?;
            }
            Ok(bal[0])
        }
    }
}

fn eval_pipe_ref(f1: W5Family, f2: W5Family, raw: &RawInput, param: i64) -> Result<i64, &'static str> {
    let vals = eval_stage1_ref(f1, raw)?;
    eval_stage2_ref(f2, vals, param)
}

fn eval_pipe_bug1(f1: W5Family, f2: W5Family, raw: &RawInput, param: i64) -> Result<i64, &'static str> {
    let vals = eval_stage1_bug(f1, raw)?;
    eval_stage2_ref(f2, vals, param)
}

fn eval_pipe_bug2(f1: W5Family, f2: W5Family, raw: &RawInput, param: i64) -> Result<i64, &'static str> {
    let vals = eval_stage1_ref(f1, raw)?;
    eval_stage2_bug(f2, vals, param)
}

// ============================================================================
// Rust Source Snippets (1:1 mirror of native evaluators above, concise <= 260t)
// ============================================================================

fn stage1_code_ref(f: W5Family) -> &'static str {
    match f {
        W5Family::F01Varint => "\
    let mut vals = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let (mut acc, mut shift, mut n) = (0u64, 0u32, 0usize);
        loop {
            if i >= raw.len() { return Err(\"trunc\"); }
            let b = raw[i]; i += 1; n += 1;
            if n == 10 && b > 1 { return Err(\"ovf\"); }
            if n > 1 && b == 0 { return Err(\"noncanon\"); }
            acc |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 { break; }
            shift += 7;
        }
        if acc > i64::MAX as u64 { return Err(\"range\"); }
        vals.push(acc as i64);
    }",
        W5Family::F02Interval => "\
    if raw.len() % 2 != 0 { return Err(\"odd\"); }
    let mut ivs: Vec<(i64, i64)> = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        if c[0] >= c[1] { return Err(\"bad_iv\"); }
        ivs.push((c[0], c[1]));
    }
    ivs.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (s, e) in ivs {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 { last.1 = last.1.max(e); continue; }
        }
        merged.push((s, e));
    }
    let mut vals = Vec::with_capacity(merged.len());
    for (s, e) in merged { vals.push(e.checked_sub(s).ok_or(\"ovf\")?); }",
        W5Family::F03RateLimit => "\
    let mut vals = Vec::new();
    let (mut tok, mut rem, mut prev) = (4i64, 0i128, 0i64);
    for (i, &ts) in raw.iter().enumerate() {
        if ts < 0 || (i > 0 && ts < prev) { return Err(\"bad_ts\"); }
        if i > 0 {
            rem += (ts as i128) - (prev as i128);
            let add = (rem / 3).min(4) as i64;
            tok = (tok + add).min(4);
            rem = if tok == 4 { 0 } else { rem % 3 };
        }
        prev = ts;
        if tok > 0 { tok -= 1; vals.push(ts); }
    }",
        W5Family::F04CacheRing => "\
    let mut lru: Vec<i64> = Vec::with_capacity(3);
    let mut vals = Vec::with_capacity(raw.len());
    for &k in raw {
        if k < 0 { return Err(\"neg_key\"); }
        let base = k.checked_mul(2).ok_or(\"ovf\")?;
        if let Some(p) = lru.iter().position(|&x| x == k) {
            lru.remove(p); lru.push(k);
            vals.push(base.checked_add(1).ok_or(\"ovf\")?);
        } else {
            if lru.len() == 3 { lru.remove(0); }
            lru.push(k);
            vals.push(base);
        }
    }",
        W5Family::F05FixedMath => "\
    if raw.len() % 2 != 0 { return Err(\"odd\"); }
    let mut vals = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        if c[1] == 0 { return Err(\"div0\"); }
        let (n, d) = ((c[0] as i128) * 100, c[1] as i128);
        let (q, r) = (n / d, n % d);
        let adj = if r.abs() * 2 >= d.abs() {
            if (n >= 0) == (d > 0) { 1 } else { -1 }
        } else { 0 };
        vals.push(i64::try_from(q + adj).map_err(|_| \"ovf\")?);
    }",
        W5Family::F06WireParse => "\
    let mut buf = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == 0xFF {
            if i + 1 >= raw.len() { return Err(\"trunc\"); }
            match raw[i + 1] {
                0x00 => buf.push(0xFF),
                0x01 => buf.push(0x00),
                _ => return Err(\"bad_esc\"),
            }
            i += 2;
        } else { buf.push(raw[i]); i += 1; }
    }
    if buf.len() % 2 != 0 { return Err(\"odd\"); }
    let vals: Vec<i64> = buf.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]]) as i64).collect();",
        W5Family::F07StackVm => "\
    let mut vals: Vec<i64> = Vec::new();
    for &op in raw {
        if op >= 0 { vals.push(op); continue; }
        if op == -5 {
            let &t = vals.last().ok_or(\"underflow\")?;
            vals.push(t); continue;
        }
        if op < -5 { return Err(\"bad_op\"); }
        let b = vals.pop().ok_or(\"underflow\")?;
        let a = vals.pop().ok_or(\"underflow\")?;
        let r = match op {
            -1 => a.checked_add(b),
            -2 => a.checked_sub(b),
            -3 => a.checked_mul(b),
            _ => a.checked_div(b),
        }.ok_or(\"arith\")?;
        vals.push(r);
    }",
        W5Family::F08Ledger => "\
    if raw.len() % 3 != 0 { return Err(\"bad_len\"); }
    let mut bal = [100i64; 4];
    let mut seen = std::collections::HashSet::new();
    for c in raw.chunks_exact(3) {
        let (tx, from, amt) = (c[0], c[1], c[2]);
        if !(0..4).contains(&from) || amt <= 0 { return Err(\"bad_tx\"); }
        if !seen.insert(tx) { continue; }
        let f = from as usize;
        if bal[f] < amt { return Err(\"overdraft\"); }
        bal[f] -= amt;
        bal[(f + 1) % 4] = bal[(f + 1) % 4].checked_add(amt).ok_or(\"ovf\")?;
    }
    let vals = bal.to_vec();",
    }
}

fn stage1_code_bug(f: W5Family) -> &'static str {
    match f {
        W5Family::F01Varint => "\
    let mut vals = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let (mut acc, mut shift, mut n) = (0u64, 0u32, 0usize);
        loop {
            if i >= raw.len() { return Err(\"trunc\"); }
            let b = raw[i]; i += 1; n += 1;
            if n == 10 && b > 1 { return Err(\"ovf\"); }
            acc |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 { break; }
            shift += 7;
        }
        if acc > i64::MAX as u64 { return Err(\"range\"); }
        vals.push(acc as i64);
    }",
        W5Family::F02Interval => "\
    if raw.len() % 2 != 0 { return Err(\"odd\"); }
    let mut ivs: Vec<(i64, i64)> = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        ivs.push((c[0], c[1]));
    }
    ivs.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (s, e) in ivs {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 { last.1 = last.1.max(e); continue; }
        }
        merged.push((s, e));
    }
    let mut vals = Vec::with_capacity(merged.len());
    for (s, e) in merged { vals.push(e.checked_sub(s).ok_or(\"ovf\")?); }",
        W5Family::F03RateLimit => "\
    let mut vals = Vec::new();
    let (mut tok, mut prev) = (4i64, 0i64);
    for (i, &ts) in raw.iter().enumerate() {
        if ts < 0 || (i > 0 && ts < prev) { return Err(\"bad_ts\"); }
        if i > 0 {
            let dt = (ts as i128) - (prev as i128);
            tok = (tok + (dt / 3).min(4) as i64).min(4);
        }
        prev = ts;
        if tok > 0 { tok -= 1; vals.push(ts); }
    }",
        W5Family::F04CacheRing => "\
    let mut lru: Vec<i64> = Vec::with_capacity(3);
    let mut vals = Vec::with_capacity(raw.len());
    for &k in raw {
        if k < 0 { return Err(\"neg_key\"); }
        let base = k.checked_mul(2).ok_or(\"ovf\")?;
        if lru.contains(&k) {
            vals.push(base.checked_add(1).ok_or(\"ovf\")?);
        } else {
            if lru.len() == 3 { lru.remove(0); }
            lru.push(k);
            vals.push(base);
        }
    }",
        W5Family::F05FixedMath => "\
    if raw.len() % 2 != 0 { return Err(\"odd\"); }
    let mut vals = Vec::with_capacity(raw.len() / 2);
    for c in raw.chunks_exact(2) {
        if c[1] == 0 { return Err(\"div0\"); }
        let q = ((c[0] as i128) * 100) / (c[1] as i128);
        vals.push(i64::try_from(q).map_err(|_| \"ovf\")?);
    }",
        W5Family::F06WireParse => "\
    let mut buf = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == 0xFF {
            if i + 1 >= raw.len() { return Err(\"trunc\"); }
            match raw[i + 1] {
                0x00 => buf.push(0xFF),
                0x01 => buf.push(0x00),
                x => buf.push(x),
            }
            i += 2;
        } else { buf.push(raw[i]); i += 1; }
    }
    if buf.len() % 2 != 0 { return Err(\"odd\"); }
    let vals: Vec<i64> = buf.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]]) as i64).collect();",
        W5Family::F07StackVm => "\
    let mut vals: Vec<i64> = Vec::new();
    for &op in raw {
        if op >= 0 { vals.push(op); continue; }
        if op == -5 {
            let &t = vals.last().ok_or(\"underflow\")?;
            vals.push(t); continue;
        }
        if op < -5 { return Err(\"bad_op\"); }
        let b = vals.pop().ok_or(\"underflow\")?;
        let a = vals.pop().ok_or(\"underflow\")?;
        let r = match op {
            -1 => a.wrapping_add(b),
            -2 => a.wrapping_sub(b),
            -3 => a.wrapping_mul(b),
            _ => a.checked_div(b).ok_or(\"arith\")?,
        };
        vals.push(r);
    }",
        W5Family::F08Ledger => "\
    if raw.len() % 3 != 0 { return Err(\"bad_len\"); }
    let mut bal = [100i64; 4];
    for c in raw.chunks_exact(3) {
        let (from, amt) = (c[1], c[2]);
        if !(0..4).contains(&from) || amt <= 0 { return Err(\"bad_tx\"); }
        let f = from as usize;
        if bal[f] < amt { return Err(\"overdraft\"); }
        bal[f] -= amt;
        bal[(f + 1) % 4] = bal[(f + 1) % 4].checked_add(amt).ok_or(\"ovf\")?;
    }
    let vals = bal.to_vec();",
    }
}

fn stage2_code_ref(f: W5Family) -> &'static str {
    match f {
        W5Family::F01Varint => "\
    let mut tot = 0i64;
    for v in vals {
        let s = v.checked_add(param).ok_or(\"ovf\")?;
        let mut z = ((s << 1) ^ (s >> 63)) as u64;
        let mut b = 1i64;
        while z >= 0x80 { z >>= 7; b += 1; }
        tot += b;
    }
    Ok(tot)",
        W5Family::F02Interval => "\
    if param <= 0 { return Err(\"bad_p\"); }
    let mut ivs = Vec::with_capacity(vals.len());
    for v in vals { ivs.push((v, v.checked_add(param).ok_or(\"ovf\")?)); }
    if ivs.is_empty() { return Ok(0); }
    ivs.sort_unstable();
    let (mut cs, mut ce) = ivs[0];
    let mut cov = 0i128;
    for (s, e) in ivs.into_iter().skip(1) {
        if s <= ce { ce = ce.max(e); }
        else { cov += (ce as i128) - (cs as i128); cs = s; ce = e; }
    }
    i64::try_from(cov + (ce as i128) - (cs as i128)).map_err(|_| \"ovf\")",
        W5Family::F03RateLimit => "\
    if param <= 0 { return Err(\"bad_p\"); }
    let mut b = param;
    let mut acc = 0i64;
    for v in vals {
        if v < 0 { return Err(\"neg_cost\"); }
        if v <= b {
            b -= v;
            acc = acc.checked_add(v).ok_or(\"ovf\")?;
        }
        b = b.saturating_add(2).min(param);
    }
    Ok(acc)",
        W5Family::F04CacheRing => "\
    if param < 0 { return Err(\"bad_cap\"); }
    let cap = param as usize;
    if cap == 0 { return Ok(0); }
    let mut lru: Vec<i64> = Vec::with_capacity(cap);
    let (mut hits, mut ev) = (0i64, 0i64);
    for v in vals {
        if let Some(p) = lru.iter().position(|&x| x == v) {
            lru.remove(p); lru.push(v);
            hits += 1;
        } else {
            if lru.len() == cap { lru.remove(0); ev += 1; }
            lru.push(v);
        }
    }
    Ok(hits * 1000 + ev)",
        W5Family::F05FixedMath => "\
    if vals.is_empty() || param == 0 { return Err(\"bad_in\"); }
    let mut num = 0i128;
    for (i, &v) in vals.iter().enumerate() {
        num += (v as i128) * ((i as i128) + 1);
    }
    let den = (vals.len() as i128) * (param as i128);
    let (q, r) = (num / den, num % den);
    let adj = if r.abs() * 2 >= den.abs() {
        if (num >= 0) == (den > 0) { 1 } else { -1 }
    } else { 0 };
    i64::try_from(q + adj).map_err(|_| \"ovf\")",
        W5Family::F06WireParse => "\
    if param < 0 || vals.len() > 64 { return Err(\"bad_in\"); }
    let mut flen = 0i64;
    let mut xor = 0u8;
    for v in vals {
        let b = (v & 0xFF) as u8;
        xor ^= b;
        flen += if b == 0xFF || b == 0x00 { 2 } else { 1 };
    }
    let term = (xor as i64).checked_mul(param).ok_or(\"ovf\")?;
    flen.checked_add(term).ok_or(\"ovf\")",
        W5Family::F07StackVm => "\
    let mut acc = param;
    for (i, v) in vals.into_iter().enumerate() {
        acc = if i % 2 == 0 {
            acc.checked_add(v).ok_or(\"ovf\")?
        } else if v > 0 {
            acc.checked_sub(v).ok_or(\"ovf\")?
        } else {
            acc.checked_div(v).ok_or(\"div\")?
        };
    }
    Ok(acc)",
        W5Family::F08Ledger => "\
    if param < 0 { return Err(\"bad_p\"); }
    let mut bal = [param, param];
    for (i, v) in vals.into_iter().enumerate() {
        let amt = v.checked_abs().ok_or(\"ovf\")?;
        if amt == 0 { continue; }
        let src = i % 2;
        if bal[src] < amt { return Err(\"overdraft\"); }
        bal[src] -= amt;
        bal[1 - src] = bal[1 - src].checked_add(amt).ok_or(\"ovf\")?;
    }
    Ok(bal[0])",
    }
}

fn stage2_code_bug(f: W5Family) -> &'static str {
    match f {
        W5Family::F01Varint => "\
    let mut tot = 0i64;
    for v in vals {
        let s = v.wrapping_add(param);
        let mut z = ((s << 1) ^ (s >> 63)) as u64;
        let mut b = 1i64;
        while z >= 0x80 { z >>= 7; b += 1; }
        tot += b;
    }
    Ok(tot)",
        W5Family::F02Interval => "\
    let mut ivs = Vec::with_capacity(vals.len());
    for v in vals { ivs.push((v, v.wrapping_add(param))); }
    if ivs.is_empty() { return Ok(0); }
    ivs.sort_unstable();
    let (mut cs, mut ce) = ivs[0];
    let mut cov = 0i128;
    for (s, e) in ivs.into_iter().skip(1) {
        if s <= ce { ce = ce.max(e); }
        else { cov += (ce as i128) - (cs as i128); cs = s; ce = e; }
    }
    i64::try_from(cov + (ce as i128) - (cs as i128)).map_err(|_| \"ovf\")",
        W5Family::F03RateLimit => "\
    if param <= 0 { return Err(\"bad_p\"); }
    let mut b = param;
    let mut acc = 0i64;
    for v in vals {
        if v < 0 { return Err(\"neg_cost\"); }
        if v <= b {
            b -= v;
            acc = acc.checked_add(v).ok_or(\"ovf\")?;
        }
        b = b.saturating_add(2);
    }
    Ok(acc)",
        W5Family::F04CacheRing => "\
    if param < 0 { return Err(\"bad_cap\"); }
    let cap = param.max(1) as usize;
    let mut lru: Vec<i64> = Vec::with_capacity(cap);
    let (mut hits, mut ev) = (0i64, 0i64);
    for v in vals {
        if lru.contains(&v) {
            hits += 1;
        } else {
            if lru.len() == cap { lru.remove(0); ev += 1; }
            lru.push(v);
        }
    }
    Ok(hits * 1000 + ev)",
        W5Family::F05FixedMath => "\
    if vals.is_empty() || param == 0 { return Err(\"bad_in\"); }
    let mut num = 0i128;
    for (i, &v) in vals.iter().enumerate() {
        num += (v as i128) * ((i as i128) + 1);
    }
    let den = (vals.len() as i128) * (param as i128);
    i64::try_from(num / den).map_err(|_| \"ovf\")",
        W5Family::F06WireParse => "\
    if param < 0 || vals.len() > 64 { return Err(\"bad_in\"); }
    let mut flen = 0i64;
    let mut xor = 0u8;
    for v in vals {
        let b = (v & 0xFF) as u8;
        xor ^= b;
        flen += if b == 0xFF { 2 } else { 1 };
    }
    let term = (xor as i64).checked_mul(param).ok_or(\"ovf\")?;
    flen.checked_add(term).ok_or(\"ovf\")",
        W5Family::F07StackVm => "\
    let mut acc = param;
    for (i, v) in vals.into_iter().enumerate() {
        acc = if i % 2 == 0 {
            acc.wrapping_add(v)
        } else if v > 0 {
            acc.wrapping_sub(v)
        } else if v == 0 {
            acc
        } else {
            acc.wrapping_div(v)
        };
    }
    Ok(acc)",
        W5Family::F08Ledger => "\
    if param < 0 { return Err(\"bad_p\"); }
    let mut bal = [param, param];
    for (i, v) in vals.into_iter().enumerate() {
        let amt = v.checked_abs().ok_or(\"ovf\")?;
        if amt == 0 { continue; }
        let src = i % 2;
        bal[src] = bal[src].wrapping_sub(amt);
        bal[1 - src] = bal[1 - src].checked_add(amt).ok_or(\"ovf\")?;
    }
    Ok(bal[0])",
    }
}

fn compose_fn_code(sig: &str, s1: &str, s2: &str) -> String {
    format!("{sig} {{\n    {s1}\n    {s2}\n}}")
}

// ============================================================================
// Crisp Compositional Pipeline Spec Prose (distinct phrasing, low Jaccard)
// ============================================================================

fn stage1_prose(f: W5Family) -> &'static str {
    match f {
        W5Family::F01Varint => {
            "Phase 1 decodes `raw` as concatenated unsigned LEB128 varints into `vals: Vec<i64>`. Reject truncated trailing bytes, 10th-byte values > 1, multi-byte encodings ending in `0x00` (non-canonical), or values exceeding `i64::MAX`."
        }
        W5Family::F02Interval => {
            "Phase 1 treats `raw` as flat half-open `[start, end)` pairs (reject odd length or any `start >= end`), sorts and coalesces overlapping or touching intervals (`next.start <= cur.end`), and emits each merged span's checked length `end - start` into `vals`."
        }
        W5Family::F03RateLimit => {
            "Phase 1 validates monotonic non-negative timestamps in `raw` (`ts >= 0`, `ts[k] >= ts[k-1]`) through an exact integer token bucket (`cap = 4`, starting at `4`, refilling `1` token per `3` elapsed units with exact fractional remainder carry reset to `0` when full), emitting each accepted timestamp into `vals`."
        }
        W5Family::F04CacheRing => {
            "Phase 1 runs a capacity-3 LRU cache over non-negative keys in `raw` (reject `k < 0`). On a cache hit, promote `k` to MRU and emit `2*k + 1` (checked); on a miss, evict LRU if full, insert `k` at MRU, and emit `2*k` (checked) into `vals`."
        }
        W5Family::F05FixedMath => {
            "Phase 1 reads flat `(num, den)` pairs from `raw` (reject odd length or `den == 0`) and computes `(num * 100) / den` in `i128` with half-away-from-zero rounding (checked into `i64`), collecting results into `vals`."
        }
        W5Family::F06WireParse => {
            "Phase 1 unescapes `raw` using `0xFF` escapes (`0xFF 0x00 -> 0xFF`, `0xFF 0x01 -> 0x00`; reject dangling `0xFF`, any other `0xFF x`, or odd unescaped byte count) and packs consecutive byte pairs as big-endian `u16` values into `vals`."
        }
        W5Family::F07StackVm => {
            "Phase 1 runs a stack machine over `raw`: `op >= 0` pushes `op`; `-1` add, `-2` sub, `-3` mul, `-4` div (all checked, trapping div-by-zero and `i64::MIN / -1`); `-5` duplicates top; reject `< -5` or stack underflow. Final stack becomes `vals`."
        }
        W5Family::F08Ledger => {
            "Phase 1 reconciles flat `(tx_id, from_acct, amt)` triples across 4 accounts (`0..4`, starting at `100` each). Reject `len % 3 != 0`, invalid account, or `amt <= 0`. Skip already-seen `tx_id`s idempotently; else transfer `amt` from `from_acct` to `(from_acct + 1) % 4` (rejecting overdraft). Emit final 4 balances as `vals`."
        }
    }
}

fn stage2_prose(f: W5Family) -> &'static str {
    match f {
        W5Family::F01Varint => {
            "Phase 2 shifts each `v` in `vals` by `v.checked_add(param)` (reject overflow), ZigZag-encodes the signed result `((s << 1) ^ (s >> 63)) as u64`, and returns the sum of canonical unsigned LEB128 byte lengths."
        }
        W5Family::F02Interval => {
            "Phase 2 requires `param > 0`, maps each `v` in `vals` to `[v, v + param)` (checked add), coalesces overlapping or touching intervals, and returns total covered length (`0` if `vals` is empty, checked `i64`)."
        }
        W5Family::F03RateLimit => {
            "Phase 2 requires `param > 0` and non-negative costs in `vals`. Starting with budget `b = param`, for each `v`: if `v <= b`, deduct `v` and add `v` to total accepted cost (checked); then refill `b = (b + 2).min(param)`. Return total accepted cost."
        }
        W5Family::F04CacheRing => {
            "Phase 2 requires `param >= 0` and runs an LRU cache of capacity `param` over `vals` (`param == 0` yields `Ok(0)`). Promote hits to MRU, evict LRU on full misses, and return `hits * 1000 + evictions`."
        }
        W5Family::F05FixedMath => {
            "Phase 2 requires non-empty `vals` and `param != 0`. Compute `sum(vals[i] * (i + 1)) / (vals.len() * param)` in `i128` rounded half-away-from-zero (checked into `i64`)."
        }
        W5Family::F06WireParse => {
            "Phase 2 requires `param >= 0` and `vals.len() <= 64`. Take low byte `b = (v & 0xFF) as u8` for each `v`, accumulate `xor ^= b` over unescaped bytes, count `0xFF`-framed length (`0xFF` and `0x00` take 2 bytes, others 1), and return `framed_len + (xor as i64) * param` (checked)."
        }
        W5Family::F07StackVm => {
            "Phase 2 folds `vals` into accumulator `acc = param`: even index `i` does `acc.checked_add(v)`; odd index `i` does `acc.checked_sub(v)` when `v > 0` or `acc.checked_div(v)` when `v <= 0` (trapping div0 and signed overflow). Return final `acc`."
        }
        W5Family::F08Ledger => {
            "Phase 2 requires `param >= 0` and initializes 2 escrow accounts `[param, param]`. For each `(i, v)` in `vals`, transfer `amt = v.checked_abs()` (skip if `0`) from `src = i % 2` to `1 - src`, rejecting overdraft (`bal[src] < amt`). Return final `bal[0]`."
        }
    }
}

fn build_spec_prose(f1: W5Family, f2: W5Family) -> String {
    format!(
        "Two-phase stateful Rust pipeline (`{}` -> `{}`).\n{}\n{}",
        family_slug(f1),
        family_slug(f2),
        stage1_prose(f1),
        stage2_prose(f2)
    )
}

// ============================================================================
// Public (3) & Hidden (25) Test Generators with Exact Mutant-Separation Proofs
// ============================================================================

fn clean_public_raws(f1: W5Family) -> [RawInput; 3] {
    match f1 {
        W5Family::F01Varint => [
            RawInput::Bytes(vec![4, 12, 7]),
            RawInput::Bytes(vec![0x80, 0x01, 10, 10]),
            RawInput::Bytes(vec![30, 5, 30, 9]),
        ],
        W5Family::F02Interval => [
            RawInput::Ints(vec![0, 5, 3, 9, 20, 24]),
            RawInput::Ints(vec![10, 16, 16, 20, 30, 40]),
            RawInput::Ints(vec![2, 5, 10, 17, 25, 28, 40, 48]),
        ],
        W5Family::F03RateLimit => [
            RawInput::Ints(vec![3, 6, 9]),
            RawInput::Ints(vec![4, 4, 10, 16]),
            RawInput::Ints(vec![5, 8, 11, 14]),
        ],
        W5Family::F04CacheRing => [
            RawInput::Ints(vec![2, 5, 9]),
            RawInput::Ints(vec![3, 7, 3]),
            RawInput::Ints(vec![4, 6, 8, 10]),
        ],
        W5Family::F05FixedMath => [
            RawInput::Ints(vec![3, 100, 12, 100, 7, 100]),
            RawInput::Ints(vec![1, 10, 1, 20, 1, 10]),
            RawInput::Ints(vec![1, 25, 3, 50, 1, 25, 9, 100]),
        ],
        W5Family::F06WireParse => [
            RawInput::Bytes(vec![0x00, 0x05, 0x00, 0x0C, 0x00, 0x07]),
            RawInput::Bytes(vec![0xFF, 0x01, 0x09, 0xFF, 0x01, 0xFF, 0x00, 0x00, 0x09]),
            RawInput::Bytes(vec![0x00, 0x04, 0x00, 0x08, 0x00, 0x04, 0x00, 0x0A]),
        ],
        W5Family::F07StackVm => [
            RawInput::Ints(vec![10, 4, -1, 20, 5, -2]),
            RawInput::Ints(vec![3, -5, -3, 18, 2, -4, 9]),
            RawInput::Ints(vec![6, 2, -3, 7, 3, -1, 12, 3, -4, 5]),
        ],
        W5Family::F08Ledger => [
            RawInput::Ints(vec![1, 0, 15, 2, 1, 10]),
            RawInput::Ints(vec![10, 2, 25, 11, 3, 25]),
            RawInput::Ints(vec![5, 0, 20, 6, 1, 20, 7, 2, 20]),
        ],
    }
}

fn candidate_public_params(f2: W5Family, vals: &[i64], slot: usize) -> Vec<i64> {
    let v0 = vals.first().copied().unwrap_or(10).max(2);
    let max_v = vals.iter().copied().max().unwrap_or(10).max(2);
    match f2 {
        W5Family::F01Varint => vec![1 + slot as i64, 5 + slot as i64, 12 + slot as i64],
        W5Family::F02Interval => vec![3 + slot as i64, 5 + slot as i64, 8 + slot as i64],
        W5Family::F03RateLimit => vec![
            v0,
            v0 + 1,
            max_v,
            (v0 - 1).max(2),
            v0 + 2,
            max_v + 1,
            2,
            3,
            4,
            5,
        ],
        W5Family::F04CacheRing => vec![2, 3, 4],
        W5Family::F05FixedMath => vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        W5Family::F06WireParse => vec![1 + slot as i64, 3 + slot as i64, 5 + slot as i64],
        W5Family::F07StackVm => vec![10 + (slot as i64) * 10, 25 + (slot as i64) * 7, 50],
        W5Family::F08Ledger => vec![
            350 + (slot as i64) * 50,
            450 + (slot as i64) * 50,
            600 + (slot as i64) * 50,
        ],
    }
}

fn public_cases_for_pair(f1: W5Family, f2: W5Family) -> Vec<(RawInput, i64)> {
    let raws = clean_public_raws(f1);
    let mut out = Vec::with_capacity(3);
    for (slot, raw) in raws.into_iter().enumerate() {
        let vals = eval_stage1_ref(f1, &raw).expect("clean public raw must succeed in stage1");
        let cands = candidate_public_params(f2, &vals, slot);
        let mut chosen = None;
        for p in &cands {
            let r = eval_pipe_ref(f1, f2, &raw, *p);
            let b1 = eval_pipe_bug1(f1, f2, &raw, *p);
            let b2 = eval_pipe_bug2(f1, f2, &raw, *p);
            if let Ok(v) = r {
                if v != 0 && same_verdict(r, b1) && same_verdict(r, b2) {
                    chosen = Some(*p);
                    break;
                }
            }
        }
        // Fallback allowing Ok(0) on one slot if needed (e.g. small cache with distinct keys)
        if chosen.is_none() {
            for p in &cands {
                let r = eval_pipe_ref(f1, f2, &raw, *p);
                let b1 = eval_pipe_bug1(f1, f2, &raw, *p);
                let b2 = eval_pipe_bug2(f1, f2, &raw, *p);
                if r.is_ok() && same_verdict(r, b1) && same_verdict(r, b2) {
                    chosen = Some(*p);
                    break;
                }
            }
        }
        let param = chosen.unwrap_or_else(|| {
            panic!("failed to pick safe public param for ({f1:?}, {f2:?}) slot {slot}")
        });
        out.push((raw, param));
    }
    assert!(
        out.iter()
            .any(|(r, p)| eval_pipe_ref(f1, f2, r, *p) != Ok(0)),
        "all 3 public tests returned Ok(0) for ({f1:?}, {f2:?})"
    );
    out
}

fn stage1_bug_killer(f1: W5Family, f2: W5Family) -> (RawInput, i64) {
    match f1 {
        W5Family::F01Varint => (RawInput::Bytes(vec![0x85, 0x00, 0x03]), 10),
        W5Family::F02Interval => (RawInput::Ints(vec![1, 4, 6, 9, 12, 12]), 10),
        W5Family::F03RateLimit => {
            let raw = RawInput::Ints(vec![1, 1, 1, 1, 3, 5]);
            let p = match f2 {
                W5Family::F01Varint => 1,
                W5Family::F02Interval => 2,
                W5Family::F04CacheRing => 1,
                W5Family::F05FixedMath => 1,
                W5Family::F06WireParse => 2,
                W5Family::F07StackVm => 10,
                W5Family::F08Ledger => 10,
                W5Family::F03RateLimit => unreachable!(),
            };
            (raw, p)
        }
        W5Family::F04CacheRing => {
            let raw = RawInput::Ints(vec![10, 20, 30, 10, 40, 20]);
            let p = match f2 {
                W5Family::F01Varint => 23,
                W5Family::F02Interval => 2,
                W5Family::F03RateLimit => 300,
                W5Family::F05FixedMath => 1,
                W5Family::F06WireParse => 2,
                W5Family::F07StackVm => 200,
                W5Family::F08Ledger => 300,
                W5Family::F04CacheRing => unreachable!(),
            };
            (raw, p)
        }
        W5Family::F05FixedMath => {
            let raw = RawInput::Ints(vec![12, 100, 1, 8]);
            let p = match f2 {
                W5Family::F01Varint => 51,
                W5Family::F02Interval => 5,
                W5Family::F03RateLimit => 30,
                W5Family::F04CacheRing => 1,
                W5Family::F06WireParse => 2,
                W5Family::F07StackVm => 20,
                W5Family::F08Ledger => 50,
                W5Family::F05FixedMath => unreachable!(),
            };
            (raw, p)
        }
        W5Family::F06WireParse => (RawInput::Bytes(vec![0x00, 0xFF, 0x05]), 10),
        W5Family::F07StackVm => (
            RawInput::Ints(vec![i64::MAX, 1, -1, i64::MAX, -1, 6, -1]),
            10,
        ),
        W5Family::F08Ledger => {
            let raw = RawInput::Ints(vec![1, 0, 10, 1, 0, 10, 2, 1, 20]);
            let p = match f2 {
                W5Family::F01Varint => -26,
                W5Family::F02Interval => 15,
                W5Family::F03RateLimit => 90,
                W5Family::F04CacheRing => 1,
                W5Family::F05FixedMath => 1,
                W5Family::F06WireParse => 2,
                W5Family::F07StackVm => 200,
                W5Family::F08Ledger => unreachable!(),
            };
            (raw, p)
        }
    }
}

fn stage2_bug_killer(f1: W5Family, f2: W5Family) -> (RawInput, i64) {
    let pub0 = clean_public_raws(f1)[0].clone();
    match f2 {
        W5Family::F01Varint => (pub0, i64::MAX),
        W5Family::F02Interval => (pub0, 0),
        W5Family::F03RateLimit => match f1 {
            W5Family::F01Varint => (RawInput::Bytes(vec![1, 1, 7]), 6),
            W5Family::F02Interval => (RawInput::Ints(vec![0, 1, 10, 11, 20, 27]), 6),
            W5Family::F04CacheRing => (RawInput::Ints(vec![0, 0, 4]), 6),
            W5Family::F05FixedMath => (RawInput::Ints(vec![1, 100, 1, 100, 7, 100]), 6),
            W5Family::F06WireParse => (RawInput::Bytes(vec![0, 1, 0, 1, 0, 7]), 6),
            W5Family::F07StackVm => (RawInput::Ints(vec![1, 1, 7]), 6),
            W5Family::F08Ledger => (RawInput::Ints(vec![1, 0, 99, 2, 1, 98]), 100),
            W5Family::F03RateLimit => unreachable!(),
        },
        W5Family::F04CacheRing => match f1 {
            W5Family::F01Varint => (RawInput::Bytes(vec![1, 2, 1, 3, 1]), 2),
            W5Family::F02Interval => (RawInput::Ints(vec![0, 2, 10, 12, 20, 22]), 0),
            W5Family::F03RateLimit => (RawInput::Ints(vec![5, 5, 5, 5]), 0),
            W5Family::F05FixedMath => (RawInput::Ints(vec![1, 100, 2, 100, 1, 100, 3, 100, 1, 100]), 2),
            W5Family::F06WireParse => (RawInput::Bytes(vec![0, 1, 0, 2, 0, 1, 0, 3, 0, 1]), 2),
            W5Family::F07StackVm => (RawInput::Ints(vec![1, 2, 1, 3, 1]), 2),
            W5Family::F08Ledger => (RawInput::Ints(vec![]), 0),
            W5Family::F04CacheRing => unreachable!(),
        },
        W5Family::F05FixedMath => match f1 {
            W5Family::F01Varint => (RawInput::Bytes(vec![1, 2]), 1),
            W5Family::F02Interval => (RawInput::Ints(vec![0, 1, 10, 12]), 1),
            W5Family::F03RateLimit => (RawInput::Ints(vec![1, 4]), 1),
            W5Family::F04CacheRing => (RawInput::Ints(vec![1, 1, 1]), 1),
            W5Family::F06WireParse => (RawInput::Bytes(vec![0, 1, 0, 2]), 1),
            W5Family::F07StackVm => (RawInput::Ints(vec![1, 2]), 1),
            W5Family::F08Ledger => (RawInput::Ints(vec![1, 0, 3]), 1),
            W5Family::F05FixedMath => unreachable!(),
        },
        W5Family::F06WireParse => match f1 {
            W5Family::F01Varint => (RawInput::Bytes(vec![0, 5]), 1),
            W5Family::F02Interval => (RawInput::Ints(vec![0, 256, 300, 305]), 1),
            W5Family::F03RateLimit => (RawInput::Ints(vec![0, 3, 6]), 1),
            W5Family::F04CacheRing => (RawInput::Ints(vec![0, 5]), 1),
            W5Family::F05FixedMath => (RawInput::Ints(vec![0, 1, 5, 100]), 1),
            W5Family::F07StackVm => (RawInput::Ints(vec![0, 5]), 1),
            W5Family::F08Ledger => (RawInput::Ints(vec![1, 0, 100]), 1),
            W5Family::F06WireParse => unreachable!(),
        },
        W5Family::F07StackVm => (pub0, i64::MAX),
        W5Family::F08Ledger => (pub0, 0),
    }
}

fn stage1_edge_raws(f1: W5Family) -> Vec<RawInput> {
    match f1 {
        W5Family::F01Varint => vec![
            RawInput::Bytes(vec![0x80]),
            RawInput::Bytes(vec![0x05, 0x81, 0x80]),
            RawInput::Bytes(vec![0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02]),
            RawInput::Bytes(vec![0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01]),
            RawInput::Bytes(vec![0x80, 0x00]),
            RawInput::Bytes(vec![]),
            RawInput::Bytes(vec![0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F]),
            RawInput::Bytes(vec![0x80, 0x80, 0x01, 0x7F, 0x00]),
        ],
        W5Family::F02Interval => vec![
            RawInput::Ints(vec![1, 5, 9]),
            RawInput::Ints(vec![10, 5]),
            RawInput::Ints(vec![4, 4]),
            RawInput::Ints(vec![20, 25, 1, 5, 4, 12, 12, 18]),
            RawInput::Ints(vec![0, 100, 10, 20, 30, 40]),
            RawInput::Ints(vec![-20, -10, -15, -5]),
            RawInput::Ints(vec![]),
            RawInput::Ints(vec![i64::MIN, 5]),
        ],
        W5Family::F03RateLimit => vec![
            RawInput::Ints(vec![-1, 2, 5]),
            RawInput::Ints(vec![5, 10, 9]),
            RawInput::Ints(vec![2, 2, 2, 2, 2, 2]),
            RawInput::Ints(vec![0, 0, 0, 0, 1, 2, 3, 4, 5, 6]),
            RawInput::Ints(vec![0, 0, 0, 0, 100, 100, 100, 100, 100]),
            RawInput::Ints(vec![]),
            RawInput::Ints(vec![0]),
            RawInput::Ints(vec![0, 0, 0, 0, 1_000_000, 1_000_001]),
        ],
        W5Family::F04CacheRing => vec![
            RawInput::Ints(vec![1, -2, 3]),
            RawInput::Ints(vec![1, 2, 3, 1, 2, 4, 1, 2]),
            RawInput::Ints(vec![]),
            RawInput::Ints(vec![0]),
            RawInput::Ints(vec![7, 7, 7, 7, 7]),
            RawInput::Ints(vec![1, 2, 3, 4, 5, 1, 2, 3]),
            RawInput::Ints(vec![i64::MAX]),
            RawInput::Ints(vec![0, 1, 2, 0, 3, 0]),
        ],
        W5Family::F05FixedMath => vec![
            RawInput::Ints(vec![1, 2, 3]),
            RawInput::Ints(vec![5, 0]),
            RawInput::Ints(vec![-1, 8, -3, 8]),
            RawInput::Ints(vec![1, -8, 3, -8]),
            RawInput::Ints(vec![-1, -8]),
            RawInput::Ints(vec![]),
            RawInput::Ints(vec![0, 7, 0, -3]),
            RawInput::Ints(vec![i64::MAX, 1]),
        ],
        W5Family::F06WireParse => vec![
            RawInput::Bytes(vec![0x01, 0x02, 0xFF]),
            RawInput::Bytes(vec![0x00, 0xFF, 0x02]),
            RawInput::Bytes(vec![0x01, 0x02, 0x03]),
            RawInput::Bytes(vec![0xFF, 0x00, 0xFF, 0x00]),
            RawInput::Bytes(vec![0xFF, 0x01, 0xFF, 0x01]),
            RawInput::Bytes(vec![]),
            RawInput::Bytes(vec![0xFF, 0x01, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x01]),
            RawInput::Bytes(vec![0xFF, 0xFF, 0x01]),
        ],
        W5Family::F07StackVm => vec![
            RawInput::Ints(vec![5, -6]),
            RawInput::Ints(vec![5, -1]),
            RawInput::Ints(vec![-5]),
            RawInput::Ints(vec![10, 0, -4]),
            RawInput::Ints(vec![0, i64::MAX, -2, 1, -2, 0, 1, -2, -4]),
            RawInput::Ints(vec![i64::MAX, 2, -3]),
            RawInput::Ints(vec![]),
            RawInput::Ints(vec![10, -5, -1, 3, -4, 7, -2]),
        ],
        W5Family::F08Ledger => vec![
            RawInput::Ints(vec![1, 0]),
            RawInput::Ints(vec![1, -1, 10]),
            RawInput::Ints(vec![1, 4, 10]),
            RawInput::Ints(vec![1, 0, 0]),
            RawInput::Ints(vec![1, 0, -5]),
            RawInput::Ints(vec![1, 0, 101]),
            RawInput::Ints(vec![1, 3, 40, 2, 0, 120]),
            RawInput::Ints(vec![]),
        ],
    }
}

fn stage2_edge_params(f2: W5Family) -> [i64; 6] {
    match f2 {
        W5Family::F01Varint => [-50, -1, 64, 0, 10_000, i64::MIN],
        W5Family::F02Interval => [-5, 1, 50, i64::MAX, 2, 100],
        W5Family::F03RateLimit => [0, -3, 1, 5, 15, 500],
        W5Family::F04CacheRing => [-1, 0, 1, 2, 3, 10],
        W5Family::F05FixedMath => [0, -1, -2, 3, 7, 100],
        W5Family::F06WireParse => [-1, 0, 1, 7, 100, 3],
        W5Family::F07StackVm => [0, -50, i64::MIN, 1, 1000, i64::MAX - 1],
        W5Family::F08Ledger => [-1, 1, 10, 50, 250, 1000],
    }
}

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn gen_seeded_valid_raw(f1: W5Family, rng: &mut u64) -> RawInput {
    match f1 {
        W5Family::F01Varint => {
            let count = 2 + (next_u64(rng) % 5) as usize;
            let mut bs = Vec::new();
            for _ in 0..count {
                let mut v = next_u64(rng) % 400;
                loop {
                    let mut b = (v & 0x7F) as u8;
                    v >>= 7;
                    if v != 0 {
                        b |= 0x80;
                    }
                    bs.push(b);
                    if v == 0 {
                        break;
                    }
                }
            }
            RawInput::Bytes(bs)
        }
        W5Family::F02Interval => {
            let count = 2 + (next_u64(rng) % 5) as usize;
            let mut vs = Vec::with_capacity(count * 2);
            for _ in 0..count {
                let s = (next_u64(rng) % 40) as i64 - 5;
                let len = 1 + (next_u64(rng) % 15) as i64;
                vs.push(s);
                vs.push(s + len);
            }
            RawInput::Ints(vs)
        }
        W5Family::F03RateLimit => {
            let count = 3 + (next_u64(rng) % 7) as usize;
            let mut vs = Vec::with_capacity(count);
            let mut t = (next_u64(rng) % 5) as i64;
            for _ in 0..count {
                vs.push(t);
                t += (next_u64(rng) % 5) as i64;
            }
            RawInput::Ints(vs)
        }
        W5Family::F04CacheRing => {
            let count = 3 + (next_u64(rng) % 7) as usize;
            let mut vs = Vec::with_capacity(count);
            for _ in 0..count {
                vs.push((next_u64(rng) % 6) as i64);
            }
            RawInput::Ints(vs)
        }
        W5Family::F05FixedMath => {
            let count = 2 + (next_u64(rng) % 4) as usize;
            let mut vs = Vec::with_capacity(count * 2);
            for _ in 0..count {
                let num = (next_u64(rng) % 25) as i64 - 8;
                let den = 1 + (next_u64(rng) % 12) as i64;
                vs.push(num);
                vs.push(den);
            }
            RawInput::Ints(vs)
        }
        W5Family::F06WireParse => {
            let count = 2 + (next_u64(rng) % 4) as usize;
            let mut bs = Vec::new();
            for _ in 0..(count * 2) {
                let b = (next_u64(rng) % 256) as u8;
                match b {
                    0xFF => {
                        bs.push(0xFF);
                        bs.push(0x00);
                    }
                    0x00 => {
                        bs.push(0xFF);
                        bs.push(0x01);
                    }
                    other => bs.push(other),
                }
            }
            RawInput::Bytes(bs)
        }
        W5Family::F07StackVm => {
            let a = 2 + (next_u64(rng) % 20) as i64;
            let b = 1 + (next_u64(rng) % 10) as i64;
            let c = 2 + (next_u64(rng) % 15) as i64;
            let d = 1 + (next_u64(rng) % 6) as i64;
            let op1 = match next_u64(rng) % 4 {
                0 => -1,
                1 => -2,
                2 => -3,
                _ => -4,
            };
            RawInput::Ints(vec![a, b, op1, c, -5, d, -1])
        }
        W5Family::F08Ledger => {
            let steps = 2 + (next_u64(rng) % 5) as usize;
            let mut vs = Vec::with_capacity(steps * 3);
            for k in 0..steps {
                let tx = if k > 0 && next_u64(rng) % 3 == 0 {
                    1
                } else {
                    (k as i64) + 1
                };
                let from = (next_u64(rng) % 4) as i64;
                let amt = 1 + (next_u64(rng) % 25) as i64;
                vs.push(tx);
                vs.push(from);
                vs.push(amt);
            }
            RawInput::Ints(vs)
        }
    }
}

fn gen_seeded_valid_param(f2: W5Family, rng: &mut u64) -> i64 {
    match f2 {
        W5Family::F01Varint => (next_u64(rng) % 160) as i64 - 40,
        W5Family::F02Interval => 1 + (next_u64(rng) % 20) as i64,
        W5Family::F03RateLimit => 5 + (next_u64(rng) % 150) as i64,
        W5Family::F04CacheRing => 1 + (next_u64(rng) % 4) as i64,
        W5Family::F05FixedMath => {
            let m = 1 + (next_u64(rng) % 6) as i64;
            if next_u64(rng) % 3 == 0 {
                -m
            } else {
                m
            }
        }
        W5Family::F06WireParse => (next_u64(rng) % 15) as i64,
        W5Family::F07StackVm => (next_u64(rng) % 200) as i64 - 50,
        W5Family::F08Ledger => 200 + (next_u64(rng) % 400) as i64,
    }
}

fn hidden_cases_for_pair(f1: W5Family, f2: W5Family, split_tag: u64) -> Vec<(RawInput, i64)> {
    let mut cases: Vec<(RawInput, i64)> = Vec::with_capacity(25);

    // 1. Targeted Stage-1 mutant killer
    cases.push(stage1_bug_killer(f1, f2));

    // 2. Targeted Stage-2 mutant killer
    cases.push(stage2_bug_killer(f1, f2));

    // 3..=10. 8 Stage-1 edge cases paired with a clean Stage-2 param
    let clean_p = match f2 {
        W5Family::F01Varint => 3,
        W5Family::F02Interval => 4,
        W5Family::F03RateLimit => 25,
        W5Family::F04CacheRing => 2,
        W5Family::F05FixedMath => 2,
        W5Family::F06WireParse => 2,
        W5Family::F07StackVm => 15,
        W5Family::F08Ledger => 250,
    };
    for raw in stage1_edge_raws(f1) {
        cases.push((raw, clean_p));
    }

    // 11..=16. 6 Stage-2 edge cases using clean Stage-1 inputs
    let pub_raws = clean_public_raws(f1);
    for (idx, p) in stage2_edge_params(f2).into_iter().enumerate() {
        cases.push((pub_raws[idx % 3].clone(), p));
    }

    // 17..=25. 9 deterministic seeded fuzz cases
    let mut rng = 0x5152_0000_0000_0000u64
        ^ ((f1.index() as u64) << 16)
        ^ ((f2.index() as u64) << 8)
        ^ split_tag;
    for _ in 0..9 {
        let raw = gen_seeded_valid_raw(f1, &mut rng);
        let p = gen_seeded_valid_param(f2, &mut rng);
        cases.push((raw, p));
    }

    assert_eq!(cases.len(), 25, "expected exact 25 hidden cases");

    // Compile-time/startup proof that BOTH half-pipeline mutants fail hidden tests
    let b1_killed = cases.iter().any(|(r, p)| {
        !same_verdict(eval_pipe_ref(f1, f2, r, *p), eval_pipe_bug1(f1, f2, r, *p))
    });
    let b2_killed = cases.iter().any(|(r, p)| {
        !same_verdict(eval_pipe_ref(f1, f2, r, *p), eval_pipe_bug2(f1, f2, r, *p))
    });
    assert!(
        b1_killed,
        "stage1_bug was not killed on hidden tests for ({f1:?}, {f2:?})"
    );
    assert!(
        b2_killed,
        "stage2_bug was not killed on hidden tests for ({f1:?}, {f2:?})"
    );
    let ok_count = cases
        .iter()
        .filter(|(r, p)| eval_pipe_ref(f1, f2, r, *p).is_ok())
        .count();
    assert!(
        ok_count >= 5,
        "too few Ok hidden cases ({ok_count}) for ({f1:?}, {f2:?})"
    );

    cases
}

fn format_test_assertion(
    fn_name: &str,
    raw: &RawInput,
    param: i64,
    expected: Result<i64, &'static str>,
    counter_var: &str,
) -> String {
    let arg = raw.fmt_arg();
    let p = fmt_i64(param);
    match expected {
        Ok(v) => format!(
            "            assert_eq!({fn_name}({arg}, {p}), Ok({}));\n            {counter_var} += 1;\n",
            fmt_i64(v)
        ),
        Err(_) => format!(
            "            assert!({fn_name}({arg}, {p}).is_err());\n            {counter_var} += 1;\n"
        ),
    }
}

fn build_single_tier2_task(
    split: W5Split,
    id: String,
    f1: W5Family,
    f2: W5Family,
    split_tag: u64,
) -> W5Task {
    let fn_name = format!("pipe_{}_to_{}", family_slug(f1), family_slug(f2));
    let raw_ty = if is_byte_stage1(f1) { "&[u8]" } else { "&[i64]" };
    let signature = format!("pub fn {fn_name}(raw: {raw_ty}, param: i64) -> Result<i64, &'static str>");

    let ref_code = compose_fn_code(&signature, stage1_code_ref(f1), stage2_code_ref(f2));
    let bug1_code = compose_fn_code(&signature, stage1_code_bug(f1), stage2_code_ref(f2));
    let bug2_code = compose_fn_code(&signature, stage1_code_ref(f1), stage2_code_bug(f2));

    let pub_cases = public_cases_for_pair(f1, f2);
    let hid_cases = hidden_cases_for_pair(f1, f2, split_tag);

    let mut public_examples_lines = Vec::with_capacity(3);
    let mut public_test_body = String::new();
    let mut public_lookup_body = String::new();

    for (raw, param) in &pub_cases {
        let exp = eval_pipe_ref(f1, f2, raw, *param).expect("public case must return Ok");
        public_examples_lines.push(format!(
            "- {fn_name}({}, {}) => Ok({})",
            raw.fmt_example_arg(),
            fmt_i64_short(*param),
            fmt_i64_short(exp),
        ));
        public_test_body.push_str(&format_test_assertion(&fn_name, raw, *param, Ok(exp), "p"));
        public_lookup_body.push_str(&format!(
            "    if raw == {}[..] && param == {} {{ return Ok({}); }}\n",
            raw.fmt_arg(),
            fmt_i64(*param),
            fmt_i64(exp),
        ));
    }
    public_lookup_body.push_str("    Err(\"unmatched\")");

    let mut hidden_test_body = String::new();
    for (raw, param) in &hid_cases {
        let exp = eval_pipe_ref(f1, f2, raw, *param);
        hidden_test_body.push_str(&format_test_assertion(&fn_name, raw, *param, exp, "h"));
    }

    W5Task {
        id,
        split,
        family: f1,
        stage2_family: Some(f2),
        fn_name,
        signature,
        spec_prose: build_spec_prose(f1, f2),
        public_examples_text: public_examples_lines.join("\n"),
        reference_code: ref_code,
        mutants: vec![
            ("stage1_bug".to_string(), bug1_code),
            ("stage2_bug".to_string(), bug2_code),
        ],
        public_test_body,
        hidden_test_body,
        default_return_expr: "Ok(0)".to_string(),
        public_lookup_body,
    }
}

/// Build exact 40 ordered 2-family stateful Rust pipelines (`8` `DevSmokeT2` + `32` `ShadowDevT2`).
pub fn build_tier2_pipeline_tasks() -> Vec<W5Task> {
    let mut tasks = Vec::with_capacity(40);

    // 8 DevSmokeT2: ordered pairs (F_i, F_{(i+1)%8}) for i in 0..8
    for i in 0..8 {
        let f1 = W5Family::ALL[i];
        let f2 = W5Family::ALL[(i + 1) % 8];
        let id = format!(
            "w5_t2_smoke_{:02}_{}_{}",
            i + 1,
            f1.code().to_ascii_lowercase(),
            f2.code().to_ascii_lowercase()
        );
        tasks.push(build_single_tier2_task(
            W5Split::DevSmokeT2,
            id,
            f1,
            f2,
            1,
        ));
    }

    // 32 ShadowDevT2: ordered pairs (F_i, F_{(i+d)%8}) for i in 0..8, d in 2..=5
    let mut idx = 0usize;
    for i in 0..8 {
        for d in 2..=5 {
            idx += 1;
            let f1 = W5Family::ALL[i];
            let f2 = W5Family::ALL[(i + d) % 8];
            let id = format!(
                "w5_t2_shadow_{:02}_{}_{}",
                idx,
                f1.code().to_ascii_lowercase(),
                f2.code().to_ascii_lowercase()
            );
            tasks.push(build_single_tier2_task(
                W5Split::ShadowDevT2,
                id,
                f1,
                f2,
                2 + d as u64,
            ));
        }
    }

    tasks
}

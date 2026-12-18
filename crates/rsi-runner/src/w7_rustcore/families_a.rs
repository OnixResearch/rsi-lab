#![forbid(unsafe_code)]

//! Sprint 23 `RustCore-8` v3 families `F01..F04` (bytes, windowed `i64` slices, ASCII number
//! parsing, integer pairs / intervals).
//!
//! Every task is one clean 4-step program:
//! - `Step 1` = transform `xform_id in 0..8` (structural axis, from `W7StructKey`),
//! - `Step 2` = second 1-line transform `xform2_id in 0..12` (drawn from the task RNG),
//! - `Step 3` = core algorithm `core_id in 0..8` (structural axis, from `W7StructKey`),
//! - `Step 4` = one-line finalizer `post_id in 0..12` (drawn from the task RNG).
//!
//! That is `8 x 12 x 8 = 768` inner `(xform, xform2, core)` programs and
//! `8 x 12 x 8 x 12 = 9,216` distinct structural programs per signature.
//!
//! Each task carries exactly `3` distinct numeric literals drawn from `3..=11` (so they never
//! collide with the `0`/`1`/`2` structural constants of the reference code; `Step 2` uses no
//! literal). `prompt_literals` stores them in **role order = order of appearance in the spec**:
//! - `F01`, `F02`, `F04`: `[A, C, D]` = `[Step 1 parameter, Step 4 C, Step 4 D]`,
//! - `F03`: `[B, C, D]` = `[Step 3 parameter, Step 4 C, Step 4 D]`.
//!
//! Kill-controls (both read only public prompt material, never `struct_key` / `reference_code`):
//! - `arm_0d_select`: role-known / literal-first flat enumerator over the full `9,216`-program
//!   grid in a fixed task-independent permutation (`B = 128` covers `1.4%`).
//! - `arm_0d_fact_select`: white-box factorized solver that spends `12` budget units reading the
//!   finalizer off the public `Step 4` bullet, then walks the `768` inner programs in a fixed
//!   task-independent permutation (`B = 128` covers `116 / 768 = 15.1%`).

use super::{
    W7_HID_COUNT, W7_PUB_COUNT, W7Split, W7StructKey, W7Task, build_hid_body, build_pub_body,
    fmt_i64_pairs, fmt_i64_slice, fmt_u8_slice, fmt_vec_i64, fmt_vec_i64_pairs, fmt_vec_u8,
    format_pub_examples,
};
use crate::w6_ladder::families::TaskRng;
use crate::w6_ladder::spec::W6Family;
use std::collections::BTreeSet;

const N_XFORM: usize = 8;
const N_XFORM2: usize = 12;
const N_CORE: usize = 8;
const N_POST: usize = 12;
const LIT_LO: i64 = 3;
const LIT_HI: i64 = 11;
const POOL_TARGET: usize = 40;
const POOL_ATTEMPTS: usize = 600;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fam {
    F01,
    F02,
    F03,
    F04,
}

impl Fam {
    fn of(f: W6Family) -> Option<Self> {
        match f {
            W6Family::F01 => Some(Self::F01),
            W6Family::F02 => Some(Self::F02),
            W6Family::F03 => Some(Self::F03),
            W6Family::F04 => Some(Self::F04),
            _ => None,
        }
    }

    fn w6(self) -> W6Family {
        match self {
            Self::F01 => W6Family::F01,
            Self::F02 => W6Family::F02,
            Self::F03 => W6Family::F03,
            Self::F04 => W6Family::F04,
        }
    }
}

/// One concrete program: `(xform, xform2, core, post)` plus role-ordered literals
/// `l = [A|B, C, D]`.
#[derive(Debug, Clone, Copy)]
struct Prog {
    fam: Fam,
    sig: usize,
    x: usize,
    y: usize,
    c: usize,
    p: usize,
    l: [i64; 3],
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Inp {
    Bytes(Vec<u8>),
    XsK(Vec<i64>, usize),
    Text(String),
    Pts(Vec<(i64, i64)>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Out {
    Bytes(Vec<u8>),
    U64(u64),
    I64(i64),
    I64s(Vec<i64>),
    Pts(Vec<(i64, i64)>),
}

// ===========================================================================
// Formatting
// ===========================================================================

fn fmt_out(o: &Out) -> String {
    match o {
        Out::Bytes(v) if v.is_empty() => "Vec::<u8>::new()".to_string(),
        Out::Bytes(v) => fmt_vec_u8(v),
        Out::U64(x) => format!("{x}u64"),
        Out::I64(x) => format!("{x}i64"),
        Out::I64s(v) if v.is_empty() => "Vec::<i64>::new()".to_string(),
        Out::I64s(v) => fmt_vec_i64(v),
        Out::Pts(v) if v.is_empty() => "Vec::<(i64, i64)>::new()".to_string(),
        Out::Pts(v) => fmt_vec_i64_pairs(v),
    }
}

fn fmt_args(inp: &Inp) -> String {
    match inp {
        Inp::Bytes(v) => fmt_u8_slice(v),
        Inp::XsK(v, k) => format!("{}, {k}", fmt_i64_slice(v)),
        Inp::Text(s) => format!("{s:?}"),
        Inp::Pts(v) => fmt_i64_pairs(v),
    }
}

fn fmt_call(fn_name: &str, inp: &Inp) -> String {
    format!("{fn_name}({})", fmt_args(inp))
}

fn lookup_cond(inp: &Inp) -> String {
    match inp {
        Inp::Bytes(v) if v.is_empty() => "data.is_empty()".to_string(),
        Inp::Bytes(v) => format!("data == {}[..]", fmt_u8_slice(v)),
        Inp::XsK(v, k) if v.is_empty() => format!("xs.is_empty() && k == {k}"),
        Inp::XsK(v, k) => format!("xs == {}[..] && k == {k}", fmt_i64_slice(v)),
        Inp::Text(s) => format!("s == {s:?}"),
        Inp::Pts(v) if v.is_empty() => "pts.is_empty()".to_string(),
        Inp::Pts(v) => format!("pts == {}[..]", fmt_i64_pairs(v)),
    }
}

fn signature(fam: Fam, sig: usize, fn_name: &str) -> String {
    match (fam, sig) {
        (Fam::F01, 0) => format!("pub fn {fn_name}(data: &[u8]) -> Vec<u8>"),
        (Fam::F01, _) => format!("pub fn {fn_name}(data: &[u8]) -> u64"),
        (Fam::F02, 0) => format!("pub fn {fn_name}(xs: &[i64], k: usize) -> i64"),
        (Fam::F02, _) => format!("pub fn {fn_name}(xs: &[i64], k: usize) -> Vec<i64>"),
        (Fam::F03, 0) => format!("pub fn {fn_name}(s: &str) -> i64"),
        (Fam::F03, _) => format!("pub fn {fn_name}(s: &str) -> Vec<i64>"),
        (Fam::F04, 0) => format!("pub fn {fn_name}(pts: &[(i64, i64)]) -> i64"),
        (Fam::F04, _) => format!("pub fn {fn_name}(pts: &[(i64, i64)]) -> Vec<(i64, i64)>"),
    }
}

fn default_return_expr(fam: Fam, sig: usize) -> &'static str {
    match (fam, sig) {
        (Fam::F01, 0) => "Vec::new()",
        (Fam::F01, _) => "0",
        (_, 0) => "0",
        _ => "Vec::new()",
    }
}

fn subst_l(template: &str, l: i64) -> String {
    template.replace("{L}", &l.to_string())
}

fn subst_cd(template: &str, var: &str, c: i64, d: i64) -> String {
    template
        .replace("{v}", var)
        .replace("{C}", &c.to_string())
        .replace("{D}", &d.to_string())
}

// ===========================================================================
// Shared finalizers (`Step 4`, `post_id in 0..12`)
// ===========================================================================

const POST_I64: [&str; N_POST] = [
    "{v} * {C} + {D}",
    "({v} + {C}) * {D}",
    "{v} * {C} - {D}",
    "({v} - {C}) * {D}",
    "{v} * {D} + {C}",
    "({v} + {D}) * {C}",
    "({v} ^ {C}) + {D}",
    "({v} * {C}) ^ {D}",
    "({v} - {C}) ^ {D}",
    "({v} + {C}) * ({v} - {D})",
    "({v} ^ {D}) * {C}",
    "({v} - {D}) * {C}",
];

fn post_i64(p: usize, r: i64, c: i64, d: i64) -> i64 {
    match p {
        0 => r.wrapping_mul(c).wrapping_add(d),
        1 => r.wrapping_add(c).wrapping_mul(d),
        2 => r.wrapping_mul(c).wrapping_sub(d),
        3 => r.wrapping_sub(c).wrapping_mul(d),
        4 => r.wrapping_mul(d).wrapping_add(c),
        5 => r.wrapping_add(d).wrapping_mul(c),
        6 => (r ^ c).wrapping_add(d),
        7 => r.wrapping_mul(c) ^ d,
        8 => r.wrapping_sub(c) ^ d,
        9 => r.wrapping_add(c).wrapping_mul(r.wrapping_sub(d)),
        10 => (r ^ d).wrapping_mul(c),
        _ => r.wrapping_sub(d).wrapping_mul(c),
    }
}

const POST_U64: [&str; N_POST] = [
    "r * {C} + {D}",
    "(r + {C}) * {D}",
    "r * {D} + {C}",
    "(r + {D}) * {C}",
    "(r ^ {C}) + {D}",
    "(r * {C}) ^ {D}",
    "(r + {C}) * (r + {D})",
    "(r ^ {D}) * {C}",
    "(r + {C}) ^ {D}",
    "r * ({C} + {D})",
    "(r ^ {C}) * {D}",
    "(r + {D}) ^ {C}",
];

fn post_u64(p: usize, r: u64, c: u64, d: u64) -> u64 {
    match p {
        0 => r.wrapping_mul(c).wrapping_add(d),
        1 => r.wrapping_add(c).wrapping_mul(d),
        2 => r.wrapping_mul(d).wrapping_add(c),
        3 => r.wrapping_add(d).wrapping_mul(c),
        4 => (r ^ c).wrapping_add(d),
        5 => r.wrapping_mul(c) ^ d,
        6 => r.wrapping_add(c).wrapping_mul(r.wrapping_add(d)),
        7 => (r ^ d).wrapping_mul(c),
        8 => r.wrapping_add(c) ^ d,
        9 => r.wrapping_mul(c.wrapping_add(d)),
        10 => (r ^ c).wrapping_mul(d),
        _ => r.wrapping_add(d) ^ c,
    }
}

const POST_U8: [&str; N_POST] = [
    "b.wrapping_mul({C}).wrapping_add({D})",
    "b.wrapping_add({C}).wrapping_mul({D})",
    "b.wrapping_mul({C}).wrapping_sub({D})",
    "b.wrapping_sub({C}).wrapping_mul({D})",
    "b.wrapping_mul({D}).wrapping_add({C})",
    "b.wrapping_add({D}).wrapping_mul({C})",
    "(b ^ {C}).wrapping_add({D})",
    "b.wrapping_mul({C}) ^ {D}",
    "b.wrapping_sub({C}) ^ {D}",
    "b.rotate_left({C}) ^ {D}",
    "b.wrapping_mul({D}) ^ {C}",
    "(b ^ {D}).wrapping_mul({C})",
];

fn post_u8(p: usize, b: u8, c: u8, d: u8) -> u8 {
    match p {
        0 => b.wrapping_mul(c).wrapping_add(d),
        1 => b.wrapping_add(c).wrapping_mul(d),
        2 => b.wrapping_mul(c).wrapping_sub(d),
        3 => b.wrapping_sub(c).wrapping_mul(d),
        4 => b.wrapping_mul(d).wrapping_add(c),
        5 => b.wrapping_add(d).wrapping_mul(c),
        6 => (b ^ c).wrapping_add(d),
        7 => b.wrapping_mul(c) ^ d,
        8 => b.wrapping_sub(c) ^ d,
        9 => b.rotate_left(c as u32) ^ d,
        10 => b.wrapping_mul(d) ^ c,
        _ => (b ^ d).wrapping_mul(c),
    }
}

const POST_PAIR: [&str; N_POST] = [
    "(a + {C}, b + {D})",
    "(a - {C}, b - {D})",
    "(a * {C}, b * {D})",
    "(a * {C} + {D}, b * {C} + {D})",
    "(b + {C}, a + {D})",
    "(a + {C}, b * {D})",
    "(a * {C}, b - {D})",
    "(a ^ {C}, b ^ {D})",
    "(a + {D}, b + {C})",
    "(a - {D}, b * {C})",
    "(a * {D}, b * {C})",
    "(b - {C}, a - {D})",
];

fn post_pair(p: usize, a: i64, b: i64, c: i64, d: i64) -> (i64, i64) {
    match p {
        0 => (a.wrapping_add(c), b.wrapping_add(d)),
        1 => (a.wrapping_sub(c), b.wrapping_sub(d)),
        2 => (a.wrapping_mul(c), b.wrapping_mul(d)),
        3 => (
            a.wrapping_mul(c).wrapping_add(d),
            b.wrapping_mul(c).wrapping_add(d),
        ),
        4 => (b.wrapping_add(c), a.wrapping_add(d)),
        5 => (a.wrapping_add(c), b.wrapping_mul(d)),
        6 => (a.wrapping_mul(c), b.wrapping_sub(d)),
        7 => (a ^ c, b ^ d),
        8 => (a.wrapping_add(d), b.wrapping_add(c)),
        9 => (a.wrapping_sub(d), b.wrapping_mul(c)),
        10 => (a.wrapping_mul(d), b.wrapping_mul(c)),
        _ => (b.wrapping_sub(c), a.wrapping_sub(d)),
    }
}

fn xor_note(p: usize, ty: &str) -> String {
    if matches!(p, 6 | 7 | 8 | 10) {
        format!(" (`^` is bitwise XOR on {ty})")
    } else {
        String::new()
    }
}

/// `(Step 4 tail expression, Step 4 spec text)` shared by all families.
fn step4(prog: &Prog) -> (String, String) {
    let (c, d) = (prog.l[1], prog.l[2]);
    let p = prog.p;
    match (prog.fam, prog.sig) {
        (Fam::F01, 0) => {
            let e = subst_cd(POST_U8[p], "b", c, d);
            (
                format!("r.iter().map(|&b| {e}).collect()"),
                format!("Step 4: map every byte b of r to `{e}` and return the resulting Vec<u8>."),
            )
        }
        (Fam::F01, _) => {
            let e = subst_cd(POST_U64[p], "r", c, d);
            let note = if matches!(p, 4 | 5 | 7 | 8 | 10 | 11) {
                " (`^` is bitwise XOR on u64)"
            } else {
                ""
            };
            (e.clone(), format!("Step 4: return `{e}`{note}."))
        }
        (Fam::F04, 1) => {
            let e = subst_cd(POST_PAIR[p], "", c, d);
            (
                format!("r.iter().map(|&(a, b)| {e}).collect()"),
                format!(
                    "Step 4: map every pair (a, b) of r to `{e}`{} and return the resulting vector.",
                    xor_note(if p == 7 { 6 } else { 0 }, "i64")
                ),
            )
        }
        (_, 0) => {
            let e = subst_cd(POST_I64[p], "r", c, d);
            (
                e.clone(),
                format!("Step 4: return `{e}`{}.", xor_note(p, "i64")),
            )
        }
        (_, _) => {
            let e = subst_cd(POST_I64[p], "e", c, d);
            (
                format!("r.iter().map(|&e| {e}).collect()"),
                format!(
                    "Step 4: map every element e of r to `{e}`{} and return the resulting Vec<i64>.",
                    xor_note(p, "i64")
                ),
            )
        }
    }
}

fn apply_post(prog: &Prog, r: Out) -> Out {
    let (c, d) = (prog.l[1], prog.l[2]);
    let p = prog.p;
    match r {
        Out::Bytes(v) => Out::Bytes(v.iter().map(|&b| post_u8(p, b, c as u8, d as u8)).collect()),
        Out::U64(x) => Out::U64(post_u64(p, x, c as u64, d as u64)),
        Out::I64(x) => Out::I64(post_i64(p, x, c, d)),
        Out::I64s(v) => Out::I64s(v.iter().map(|&e| post_i64(p, e, c, d)).collect()),
        Out::Pts(v) => Out::Pts(v.iter().map(|&(a, b)| post_pair(p, a, b, c, d)).collect()),
    }
}

fn edge_bullet(fam: Fam, sig: usize) -> &'static str {
    match (fam, sig) {
        (Fam::F01, 0) => {
            "Empty/edge case: if `data` is empty or Steps 1-2 leave no bytes, r is empty and the function returns an empty Vec."
        }
        (Fam::F01, _) => {
            "Empty/edge case: if `data` is empty or Steps 1-2 leave no bytes, compute r for the empty v exactly as Step 3 says, then still apply Step 4."
        }
        (Fam::F03, 0) => {
            "Empty/edge case: if Steps 1-2 leave v empty, compute r exactly as Step 3 says (0 unless stated otherwise), then still apply Step 4."
        }
        (Fam::F03, _) => {
            "Empty/edge case: if Steps 1-2 leave v empty, r is empty and the function returns an empty Vec."
        }
        (_, 0) => {
            "Empty/edge case: if v is empty after Step 2, compute r exactly as Step 3 says (0 unless stated otherwise), then still apply Step 4."
        }
        (_, _) => {
            "Empty/edge case: if v is empty after Step 2, r is empty and the function returns an empty Vec."
        }
    }
}

// ===========================================================================
// F01: `data: &[u8]` -> `Vec<u8>` / `u64`   (Step 1 literal = A)
// ===========================================================================

const F01_X_CODE: [&str; N_XFORM] = [
    "let v: Vec<u8> = data.iter().copied().filter(|&b| b >= {L}).collect();",
    "let v: Vec<u8> = data.iter().map(|&b| b ^ {L}).collect();",
    "let v: Vec<u8> = data.iter().map(|&b| b.wrapping_mul({L})).collect();",
    "let mut v: Vec<u8> = Vec::with_capacity(data.len());\nlet mut prev: u8 = {L};\nfor &b in data {\n    v.push(b.wrapping_sub(prev));\n    prev = b;\n}",
    "let mut v: Vec<u8> = data.to_vec();\nif !v.is_empty() {\n    let n = v.len();\n    v.rotate_left({L} % n);\n}",
    "let v: Vec<u8> = data.iter().map(|&b| b.saturating_sub({L})).collect();",
    "let v: Vec<u8> = data.iter().map(|&b| b.wrapping_add({L})).collect();",
    "let mut acc: u8 = {L};\nlet v: Vec<u8> = data\n    .iter()\n    .map(|&b| {\n        acc ^= b;\n        acc\n    })\n    .collect();",
];

const F01_X_SPEC: [&str; N_XFORM] = [
    "Step 1: keep only the bytes b with b >= {L}, preserving order; call the result v.",
    "Step 1: replace every byte b with b ^ {L} (bitwise XOR); call the result v.",
    "Step 1: replace every byte b with b.wrapping_mul({L}); call the result v.",
    "Step 1: delta-encode with prev starting at {L}: for each byte b from left to right, push b.wrapping_sub(prev), then set prev = b (the original byte); call the result v.",
    "Step 1: copy data and rotate it left by {L} % data.len() positions (an empty input stays empty); call the result v.",
    "Step 1: replace every byte b with b.saturating_sub({L}) (subtract {L}, never going below 0); call the result v.",
    "Step 1: replace every byte b with b.wrapping_add({L}); call the result v.",
    "Step 1: running XOR seeded with {L}: acc starts at {L}u8; for each byte b set acc = acc ^ b and push acc; call the result v.",
];

const F01_CA_CODE: [&str; N_CORE] = [
    "let mut r: Vec<u8> = Vec::new();\nlet mut i = 0;\nwhile i < v.len() {\n    let mut j = i;\n    while j < v.len() && v[j] == v[i] {\n        j += 1;\n    }\n    r.push((j - i) as u8);\n    r.push(v[i]);\n    i = j;\n}",
    "let r: Vec<u8> = v.windows(2).map(|w| w[0] ^ w[1]).collect();",
    "let mut r = v;\nr.dedup();\nr.reverse();",
    "let mut r: Vec<u8> = Vec::with_capacity(v.len());\nlet mut acc: u8 = 0;\nfor &b in &v {\n    acc = acc.wrapping_add(b);\n    r.push(acc);\n}",
    "let mut r = v;\nr.sort_by_key(|b| b.count_ones());",
    "let r: Vec<u8> = v\n    .chunks(2)\n    .map(|ch| {\n        let lo = if ch.len() == 2 { ch[1] & 15 } else { 0 };\n        (ch[0] & 15) * 16 + lo\n    })\n    .collect();",
    "let mut counts = [0u8; 256];\nfor &b in &v {\n    counts[b as usize] += 1;\n}\nlet mut r: Vec<u8> = Vec::new();\nfor (b, &n) in counts.iter().enumerate() {\n    if n > 0 {\n        r.push(b as u8);\n        r.push(n);\n    }\n}",
    "let mut acc: u8 = 0;\nlet r: Vec<u8> = v\n    .iter()\n    .map(|&b| {\n        acc = acc.rotate_left(1) ^ b;\n        acc\n    })\n    .collect();",
];

const F01_CA_SPEC: [&str; N_CORE] = [
    "Step 3: run-length encode v: for each maximal run of equal adjacent bytes, push the run length (as u8) and then the byte; call the result r.",
    "Step 3: for each adjacent pair (v[i-1], v[i]), push v[i-1] ^ v[i]; call the result r (one byte shorter than v; empty if v has fewer than 2 bytes).",
    "Step 3: collapse every run of equal adjacent bytes of v into a single byte, then reverse the order; call the result r.",
    "Step 3: running sum: r[i] = v[0] + v[1] + ... + v[i] using wrapping u8 addition.",
    "Step 3: stable-sort v ascending by the number of 1-bits of each byte (b.count_ones()); bytes with equal counts keep their original order; call the result r.",
    "Step 3: pack nibbles: split v into consecutive chunks of 2 bytes; for a chunk (hi, lo) push (hi & 15) * 16 + (lo & 15); for a final single-byte chunk (hi) push (hi & 15) * 16; call the result r.",
    "Step 3: byte histogram: for every distinct byte value of v in ascending order, push the byte and then its number of occurrences (as u8); call the result r.",
    "Step 3: rolling checksum: acc starts at 0u8; for each byte b of v set acc = acc.rotate_left(1) ^ b and push acc; call the result r.",
];

const F01_CB_CODE: [&str; N_CORE] = [
    "let r: u64 = v.iter().fold(0u64, |h, &b| (h * 31 + b as u64) % 1000003);",
    "let r: u64 = v.iter().enumerate().map(|(i, &b)| (i as u64 + 1) * b as u64).sum();",
    "let r: u64 = v.iter().map(|&b| b.count_ones() as u64).sum();",
    "let r: u64 = match (v.iter().max(), v.iter().min()) {\n    (Some(&hi), Some(&lo)) => (hi - lo) as u64,\n    _ => 0,\n};",
    "let (mut s1, mut s2) = (1u64, 0u64);\nfor &b in &v {\n    s1 += b as u64;\n    s2 += s1;\n}\nlet r: u64 = s2 * 65536 + s1;",
    "let mut counts = [0u64; 256];\nfor &b in &v {\n    counts[b as usize] += 1;\n}\nlet mut best = 0usize;\nfor i in 1..256 {\n    if counts[i] > counts[best] {\n        best = i;\n    }\n}\nlet r: u64 = best as u64;",
    "let mut r: u64 = 0;\nlet mut run: u64 = 0;\nfor i in 0..v.len() {\n    run = if i > 0 && v[i] == v[i - 1] { run + 1 } else { 1 };\n    r = r.max(run);\n}",
    "let r: u64 = v.iter().map(|&b| b as u64 * b as u64).sum();",
];

const F01_CB_SPEC: [&str; N_CORE] = [
    "Step 3: rolling hash: start with h = 0u64 and for each byte b of v set h = (h * 31 + b as u64) % 1000003; call the final value r (0 for an empty v).",
    "Step 3: r = the sum over 0-based positions i of (i + 1) * v[i], computed as u64 (0 for an empty v).",
    "Step 3: r = the total number of 1-bits over all bytes of v, as u64 (0 for an empty v).",
    "Step 3: r = (largest byte of v) - (smallest byte of v) as u64, or 0 if v is empty.",
    "Step 3: Adler-style checksum: s1 = 1u64 and s2 = 0u64; for each byte b of v do s1 += b, then s2 += s1; r = s2 * 65536 + s1 (so an empty v gives r = 1).",
    "Step 3: r = the most frequent byte value in v, as u64; on ties take the smallest such byte; r = 0 if v is empty.",
    "Step 3: r = the length of the longest run of equal adjacent bytes in v, as u64 (0 if v is empty).",
    "Step 3: r = the sum of b * b over all bytes b of v, computed in u64 (0 for an empty v).",
];

fn f01_xform(x: usize, a: u8, data: &[u8]) -> Vec<u8> {
    match x {
        0 => data.iter().copied().filter(|&b| b >= a).collect(),
        1 => data.iter().map(|&b| b ^ a).collect(),
        2 => data.iter().map(|&b| b.wrapping_mul(a)).collect(),
        3 => {
            let mut v = Vec::with_capacity(data.len());
            let mut prev = a;
            for &b in data {
                v.push(b.wrapping_sub(prev));
                prev = b;
            }
            v
        }
        4 => {
            let mut v = data.to_vec();
            if !v.is_empty() {
                let n = v.len();
                v.rotate_left(a as usize % n);
            }
            v
        }
        5 => data.iter().map(|&b| b.saturating_sub(a)).collect(),
        6 => data.iter().map(|&b| b.wrapping_add(a)).collect(),
        _ => {
            let mut acc = a;
            data.iter()
                .map(|&b| {
                    acc ^= b;
                    acc
                })
                .collect()
        }
    }
}

fn f01_core_a(c: usize, v: Vec<u8>) -> Vec<u8> {
    match c {
        0 => {
            let mut r = Vec::new();
            let mut i = 0;
            while i < v.len() {
                let mut j = i;
                while j < v.len() && v[j] == v[i] {
                    j += 1;
                }
                r.push((j - i) as u8);
                r.push(v[i]);
                i = j;
            }
            r
        }
        1 => v.windows(2).map(|w| w[0] ^ w[1]).collect(),
        2 => {
            let mut r = v;
            r.dedup();
            r.reverse();
            r
        }
        3 => {
            let mut r = Vec::with_capacity(v.len());
            let mut acc: u8 = 0;
            for &b in &v {
                acc = acc.wrapping_add(b);
                r.push(acc);
            }
            r
        }
        4 => {
            let mut r = v;
            r.sort_by_key(|b| b.count_ones());
            r
        }
        5 => v
            .chunks(2)
            .map(|ch| {
                let lo = if ch.len() == 2 { ch[1] & 15 } else { 0 };
                (ch[0] & 15) * 16 + lo
            })
            .collect(),
        6 => {
            let mut counts = [0u8; 256];
            for &b in &v {
                counts[b as usize] += 1;
            }
            let mut r = Vec::new();
            for (b, &n) in counts.iter().enumerate() {
                if n > 0 {
                    r.push(b as u8);
                    r.push(n);
                }
            }
            r
        }
        _ => {
            let mut acc: u8 = 0;
            v.iter()
                .map(|&b| {
                    acc = acc.rotate_left(1) ^ b;
                    acc
                })
                .collect()
        }
    }
}

fn f01_core_b(c: usize, v: Vec<u8>) -> u64 {
    match c {
        0 => v.iter().fold(0u64, |h, &b| (h * 31 + b as u64) % 1_000_003),
        1 => v
            .iter()
            .enumerate()
            .map(|(i, &b)| (i as u64 + 1) * b as u64)
            .sum(),
        2 => v.iter().map(|&b| b.count_ones() as u64).sum(),
        3 => match (v.iter().max(), v.iter().min()) {
            (Some(&hi), Some(&lo)) => (hi - lo) as u64,
            _ => 0,
        },
        4 => {
            let (mut s1, mut s2) = (1u64, 0u64);
            for &b in &v {
                s1 += b as u64;
                s2 += s1;
            }
            s2 * 65536 + s1
        }
        5 => {
            let mut counts = [0u64; 256];
            for &b in &v {
                counts[b as usize] += 1;
            }
            let mut best = 0usize;
            for i in 1..256 {
                if counts[i] > counts[best] {
                    best = i;
                }
            }
            best as u64
        }
        6 => {
            let mut r: u64 = 0;
            let mut run: u64 = 0;
            for i in 0..v.len() {
                run = if i > 0 && v[i] == v[i - 1] {
                    run + 1
                } else {
                    1
                };
                r = r.max(run);
            }
            r
        }
        _ => v.iter().map(|&b| b as u64 * b as u64).sum(),
    }
}

fn f01_gen(rng: &mut TaskRng) -> Inp {
    let n = rng.usize_range(1, 10);
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let b = rng.usize_range(0, 30) as u8;
        let run = rng.usize_range(1, 3).min(n - v.len());
        for _ in 0..run {
            v.push(b);
        }
    }
    Inp::Bytes(v)
}

// ===========================================================================
// F02: `xs: &[i64], k: usize` -> `i64` / `Vec<i64>`   (Step 1 literal = A)
// ===========================================================================

const F02_X_CODE: [&str; N_XFORM] = [
    "let v: Vec<i64> = xs.iter().map(|&x| x * {L}).collect();",
    "let v: Vec<i64> = xs.iter().map(|&x| (x - {L}).abs()).collect();",
    "let v: Vec<i64> = xs.iter().map(|&x| x.clamp(-{L}, {L})).collect();",
    "let v: Vec<i64> = xs.windows(2).map(|w| w[1] - w[0] + {L}).collect();",
    "let v: Vec<i64> = xs.iter().map(|&x| x.rem_euclid({L})).collect();",
    "let v: Vec<i64> = xs\n    .iter()\n    .enumerate()\n    .map(|(i, &x)| if i % 2 == 0 { x + {L} } else { x - {L} })\n    .collect();",
    "let v: Vec<i64> = xs.iter().copied().filter(|&x| x >= -{L}).collect();",
    "let mut best = i64::MIN;\nlet v: Vec<i64> = xs\n    .iter()\n    .map(|&x| {\n        best = best.max(x);\n        best - {L}\n    })\n    .collect();",
];

const F02_X_SPEC: [&str; N_XFORM] = [
    "Step 1: multiply every element x by {L}; call the result v.",
    "Step 1: replace every element x with (x - {L}).abs(); call the result v.",
    "Step 1: clamp every element x into [-{L}, {L}] (x.clamp(-{L}, {L})); call the result v.",
    "Step 1: for each adjacent pair (xs[i-1], xs[i]), push xs[i] - xs[i-1] + {L}; call the result v (empty if xs has fewer than 2 elements).",
    "Step 1: replace every element x with x.rem_euclid({L}) (always between 0 and {L} - 1); call the result v.",
    "Step 1: add {L} to the elements at even indices (0, 2, 4, ...) and subtract {L} from the elements at odd indices; call the result v.",
    "Step 1: keep only the elements x with x >= -{L}, preserving order; call the result v.",
    "Step 1: prefix maximum minus {L}: v[i] = max(xs[0], ..., xs[i]) - {L} (same length as xs).",
];

const F02_CA_CODE: [&str; N_CORE] = [
    "let r: i64 = if k == 0 || k > v.len() {\n    0\n} else {\n    v.windows(k).map(|w| w.iter().sum::<i64>()).max().unwrap_or(0)\n};",
    "let mut s = v;\ns.sort_unstable_by(|a, b| b.cmp(a));\nlet r: i64 = s.iter().take(k).sum();",
    "let r: i64 = if k == 0 {\n    0\n} else {\n    (k..v.len()).filter(|&i| v[i] > v[i - k]).count() as i64\n};",
    "let r: i64 = if k == 0 { 0 } else { v.iter().step_by(k).sum() };",
    "let mut best: Option<i64> = None;\nfor i in 0..v.len() {\n    let mut s = 0;\n    for j in i..v.len().min(i + k) {\n        s += v[j];\n        best = Some(best.map_or(s, |m| m.max(s)));\n    }\n}\nlet r: i64 = best.unwrap_or(0);",
    "let mut s = v;\ns.sort_unstable();\nlet r: i64 = if k == 0 || k > s.len() { 0 } else { s[k - 1] };",
    "let r: i64 = if k == 0 || k > v.len() {\n    0\n} else {\n    v.windows(k).filter(|w| w.iter().sum::<i64>() > 0).count() as i64\n};",
    "let r: i64 = if k == 0 || k > v.len() {\n    0\n} else {\n    v.windows(k).map(|w| w.iter().copied().max().unwrap_or(0)).min().unwrap_or(0)\n};",
];

const F02_CA_SPEC: [&str; N_CORE] = [
    "Step 3: r = the maximum sum over all contiguous windows of exactly k elements of v (r = 0 if k == 0 or k > v.len()).",
    "Step 3: r = the sum of the k largest elements of v (all of them if v has fewer than k elements; 0 if k == 0).",
    "Step 3: r = the number of indices i with k <= i < v.len() and v[i] > v[i - k] (r = 0 if k == 0).",
    "Step 3: r = v[0] + v[k] + v[2k] + ... (every k-th element starting at index 0; r = 0 if k == 0).",
    "Step 3: r = the maximum sum of a non-empty contiguous subarray of v with at most k elements (r = 0 if k == 0 or v is empty).",
    "Step 3: r = the k-th smallest element of v (1-based: sort ascending and take index k - 1); r = 0 if k == 0 or k > v.len().",
    "Step 3: r = the number of contiguous windows of exactly k elements of v whose sum is strictly positive (r = 0 if k == 0 or k > v.len()).",
    "Step 3: r = the minimum, over all contiguous windows of exactly k elements of v, of the window maximum (r = 0 if k == 0 or k > v.len()).",
];

const F02_CB_CODE: [&str; N_CORE] = [
    "let r: Vec<i64> = if k == 0 || k > v.len() {\n    Vec::new()\n} else {\n    v.windows(k).map(|w| w.iter().copied().max().unwrap_or(0)).collect()\n};",
    "let r: Vec<i64> = if k == 0 || k > v.len() {\n    Vec::new()\n} else {\n    v.windows(k).map(|w| w.iter().sum::<i64>()).collect()\n};",
    "let mut r = v;\nif !r.is_empty() {\n    let n = r.len();\n    r.rotate_left(k % n);\n}",
    "let mut r = v;\nr.sort_unstable_by(|a, b| b.cmp(a));\nr.truncate(k);",
    "let r: Vec<i64> = if k == 0 || k > v.len() {\n    Vec::new()\n} else {\n    v.windows(k).map(|w| w.iter().copied().min().unwrap_or(0)).collect()\n};",
    "let r: Vec<i64> = if k == 0 {\n    Vec::new()\n} else {\n    v.chunks(k).map(|ch| ch.iter().sum::<i64>()).collect()\n};",
    "let r: Vec<i64> = if k == 0 { Vec::new() } else { v.iter().copied().step_by(k).collect() };",
    "let r: Vec<i64> = if k == 0 { Vec::new() } else { (k..v.len()).map(|i| v[i] - v[i - k]).collect() };",
];

const F02_CB_SPEC: [&str; N_CORE] = [
    "Step 3: r = the maximum of every contiguous window of exactly k elements of v, from left to right (r is empty if k == 0 or k > v.len()).",
    "Step 3: r = the sum of every contiguous window of exactly k elements of v, from left to right (r is empty if k == 0 or k > v.len()).",
    "Step 3: r = v rotated left by k % v.len() positions (r is empty if v is empty).",
    "Step 3: r = v sorted in descending order and truncated to its first k elements.",
    "Step 3: r = the minimum of every contiguous window of exactly k elements of v, from left to right (r is empty if k == 0 or k > v.len()).",
    "Step 3: split v into consecutive chunks of k elements (the last chunk may be shorter); r = the list of chunk sums (r is empty if k == 0).",
    "Step 3: r = [v[0], v[k], v[2k], ...] (every k-th element starting at index 0; r is empty if k == 0).",
    "Step 3: r = [v[i] - v[i - k] for i in k..v.len()] in order (r is empty if k == 0 or k >= v.len()).",
];

fn f02_xform(x: usize, a: i64, xs: &[i64]) -> Vec<i64> {
    match x {
        0 => xs.iter().map(|&v| v * a).collect(),
        1 => xs.iter().map(|&v| (v - a).abs()).collect(),
        2 => xs.iter().map(|&v| v.clamp(-a, a)).collect(),
        3 => xs.windows(2).map(|w| w[1] - w[0] + a).collect(),
        4 => xs.iter().map(|&v| v.rem_euclid(a)).collect(),
        5 => xs
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % 2 == 0 { v + a } else { v - a })
            .collect(),
        6 => xs.iter().copied().filter(|&v| v >= -a).collect(),
        _ => {
            let mut best = i64::MIN;
            xs.iter()
                .map(|&v| {
                    best = best.max(v);
                    best - a
                })
                .collect()
        }
    }
}

fn f02_core_a(c: usize, v: Vec<i64>, k: usize) -> i64 {
    let bad_window = k == 0 || k > v.len();
    match c {
        0 => {
            if bad_window {
                0
            } else {
                v.windows(k)
                    .map(|w| w.iter().sum::<i64>())
                    .max()
                    .unwrap_or(0)
            }
        }
        1 => {
            let mut s = v;
            s.sort_unstable_by(|a, b| b.cmp(a));
            s.iter().take(k).sum()
        }
        2 => {
            if k == 0 {
                0
            } else {
                (k..v.len()).filter(|&i| v[i] > v[i - k]).count() as i64
            }
        }
        3 => {
            if k == 0 {
                0
            } else {
                v.iter().step_by(k).sum()
            }
        }
        4 => {
            let mut best: Option<i64> = None;
            for i in 0..v.len() {
                let mut s = 0i64;
                for &x in &v[i..v.len().min(i + k)] {
                    s += x;
                    best = Some(best.map_or(s, |m| m.max(s)));
                }
            }
            best.unwrap_or(0)
        }
        5 => {
            let mut s = v;
            s.sort_unstable();
            if k == 0 || k > s.len() { 0 } else { s[k - 1] }
        }
        6 => {
            if bad_window {
                0
            } else {
                v.windows(k).filter(|w| w.iter().sum::<i64>() > 0).count() as i64
            }
        }
        _ => {
            if bad_window {
                0
            } else {
                v.windows(k)
                    .map(|w| w.iter().copied().max().unwrap_or(0))
                    .min()
                    .unwrap_or(0)
            }
        }
    }
}

fn f02_core_b(c: usize, v: Vec<i64>, k: usize) -> Vec<i64> {
    let bad_window = k == 0 || k > v.len();
    match c {
        0 | 1 | 4 => {
            if bad_window {
                Vec::new()
            } else if c == 0 {
                v.windows(k)
                    .map(|w| w.iter().copied().max().unwrap_or(0))
                    .collect()
            } else if c == 1 {
                v.windows(k).map(|w| w.iter().sum::<i64>()).collect()
            } else {
                v.windows(k)
                    .map(|w| w.iter().copied().min().unwrap_or(0))
                    .collect()
            }
        }
        2 => {
            let mut r = v;
            if !r.is_empty() {
                let n = r.len();
                r.rotate_left(k % n);
            }
            r
        }
        3 => {
            let mut r = v;
            r.sort_unstable_by(|a, b| b.cmp(a));
            r.truncate(k);
            r
        }
        5 => {
            if k == 0 {
                Vec::new()
            } else {
                v.chunks(k).map(|ch| ch.iter().sum::<i64>()).collect()
            }
        }
        6 => {
            if k == 0 {
                Vec::new()
            } else {
                v.iter().copied().step_by(k).collect()
            }
        }
        _ => {
            if k == 0 {
                Vec::new()
            } else {
                (k..v.len()).map(|i| v[i] - v[i - k]).collect()
            }
        }
    }
}

fn f02_gen(rng: &mut TaskRng) -> Inp {
    let n = rng.usize_range(1, 10);
    let xs: Vec<i64> = (0..n).map(|_| rng.i64_range(-20, 20)).collect();
    let k = if rng.usize_range(0, 7) == 0 {
        0
    } else {
        rng.usize_range(1, 4)
    };
    Inp::XsK(xs, k)
}

// ===========================================================================
// F03: `s: &str` (ASCII) -> `i64` / `Vec<i64>`   (Step 3 literal = B)
// ===========================================================================

const F03_DIGIT_RUNS_SIGNED: &str = "let bytes = s.as_bytes();\nlet mut v: Vec<i64> = Vec::new();\nlet mut i = 0;\nwhile i < bytes.len() {\n    if bytes[i].is_ascii_digit() {\n        let start = i;\n        while i < bytes.len() && bytes[i].is_ascii_digit() {\n            i += 1;\n        }\n        let n: i64 = s[start..i].parse().unwrap_or(0);\n        v.push(if start > 0 && bytes[start - 1] == b'-' { -n } else { n });\n    } else {\n        i += 1;\n    }\n}";

const F03_DIGIT_RUNS_UNSIGNED: &str = "let bytes = s.as_bytes();\nlet mut v: Vec<i64> = Vec::new();\nlet mut i = 0;\nwhile i < bytes.len() {\n    if bytes[i].is_ascii_digit() {\n        let start = i;\n        while i < bytes.len() && bytes[i].is_ascii_digit() {\n            i += 1;\n        }\n        v.push(s[start..i].parse().unwrap_or(0));\n    } else {\n        i += 1;\n    }\n}";

const F03_X_CODE: [&str; N_XFORM] = [
    "let v: Vec<i64> = s\n    .split(|c: char| c == ',' || c == ';')\n    .filter_map(|p| p.trim().parse::<i64>().ok())\n    .collect();",
    "let v: Vec<i64> = s\n    .split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';')\n    .filter_map(|t| t.parse::<i64>().ok())\n    .collect();",
    F03_DIGIT_RUNS_SIGNED,
    "let v: Vec<i64> = s\n    .split(';')\n    .filter_map(|p| p.split_once('=').map_or(p, |(_, rhs)| rhs).trim().parse::<i64>().ok())\n    .collect();",
    "let v: Vec<i64> = s\n    .split_ascii_whitespace()\n    .filter_map(|t| t.trim_matches(|c: char| c == ',' || c == ';').parse::<i64>().ok())\n    .collect();",
    "let v: Vec<i64> = s\n    .split(|c: char| c == ',' || c == ';')\n    .filter_map(|p| p.split_once('=').map_or(p, |(_, rhs)| rhs).trim().parse::<i64>().ok())\n    .collect();",
    "let v: Vec<i64> = s\n    .split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';')\n    .filter_map(|t| t.strip_prefix('#').unwrap_or(t).parse::<i64>().ok())\n    .collect();",
    F03_DIGIT_RUNS_UNSIGNED,
];

const F03_X_SPEC: [&str; N_XFORM] = [
    "Step 1: split s on ',' and ';'; trim whitespace from each piece and parse it as i64, skipping pieces that fail to parse; call the parsed values v (in order).",
    "Step 1: split s into tokens at every ASCII whitespace, ',' and ';' character; parse each token as i64, skipping empty tokens and tokens that fail to parse; call the parsed values v (in order).",
    "Step 1: scan s left to right and take every maximal run of ASCII digits as a number; if the character immediately before the run is '-', the number is negative; call the numbers v (in order).",
    "Step 1: split s on ';' only; for each piece, if it contains '=' keep only the text after the first '='; trim whitespace and parse as i64, skipping pieces that fail to parse; call the parsed values v (in order).",
    "Step 1: split s on ASCII whitespace only; strip any ',' and ';' characters from both ends of each token, then parse it as i64, skipping tokens that fail to parse; call the parsed values v (in order).",
    "Step 1: split s on ',' and ';'; for each piece, if it contains '=' keep only the text after the first '='; trim whitespace and parse as i64, skipping pieces that fail to parse; call the parsed values v (in order).",
    "Step 1: split s into tokens at every ASCII whitespace, ',' and ';' character; remove one leading '#' from a token if it has one, then parse the token as i64, skipping empty tokens and failures; call the parsed values v (in order).",
    "Step 1: scan s left to right and take every maximal run of ASCII digits as a non-negative number (any '-' sign is ignored); call the numbers v (in order).",
];

const F03_CA_CODE: [&str; N_CORE] = [
    "let r: i64 = v.iter().filter(|&&x| x > {L}).count() as i64;",
    "let r: i64 = v.iter().enumerate().map(|(i, &x)| (i as i64 + {L}) * x).sum();",
    "let r: i64 = v.iter().map(|&x| x.rem_euclid({L})).sum();",
    "let r: i64 = v.iter().map(|&x| (x - {L}).abs()).sum();",
    "let r: i64 = v.windows(2).filter(|w| (w[1] - w[0]).abs() <= {L}).count() as i64;",
    "let r: i64 = v.iter().filter(|&&x| x < {L}).sum();",
    "let r: i64 = if v.is_empty() { 0 } else { v[{L} % v.len()] };",
    "let r: i64 = v.iter().step_by({L}).sum();",
];

const F03_CA_SPEC: [&str; N_CORE] = [
    "Step 3: r = the number of values in v strictly greater than {L}.",
    "Step 3: r = the sum over 0-based positions i of (i + {L}) * v[i].",
    "Step 3: r = the sum of x.rem_euclid({L}) over all values x in v.",
    "Step 3: r = the sum of (x - {L}).abs() over all values x in v.",
    "Step 3: r = the number of adjacent pairs (v[i-1], v[i]) with (v[i] - v[i-1]).abs() <= {L}.",
    "Step 3: r = the sum of the values in v that are strictly less than {L}.",
    "Step 3: r = v[{L} % v.len()] (r = 0 if v is empty).",
    "Step 3: r = v[0] + v[{L}] + v[2 * {L}] + ... (every {L}-th value starting at index 0).",
];

const F03_CB_CODE: [&str; N_CORE] = [
    "let mut r = v;\nr.sort_unstable();\nr.dedup();\nr.truncate({L});",
    "let mut acc: i64 = {L};\nlet r: Vec<i64> = v\n    .iter()\n    .map(|&x| {\n        acc += x;\n        acc\n    })\n    .collect();",
    "let r: Vec<i64> = v.into_iter().filter(|&x| x > {L}).collect();",
    "let r: Vec<i64> = v.chunks({L}).map(|ch| ch.iter().sum::<i64>()).collect();",
    "let r: Vec<i64> = v.iter().enumerate().map(|(i, &x)| x * (i as i64 + {L})).collect();",
    "let r: Vec<i64> = v.iter().map(|&x| x.clamp(-{L}, {L})).collect();",
    "let mut r = v;\nif !r.is_empty() {\n    let n = r.len();\n    r.rotate_left({L} % n);\n}",
    "let r: Vec<i64> = v.windows(2).map(|w| w[1] - w[0] - {L}).collect();",
];

const F03_CB_SPEC: [&str; N_CORE] = [
    "Step 3: sort v ascending, remove duplicate values, and keep only the first {L} values; call the result r.",
    "Step 3: running sum starting at {L}: r[i] = {L} + v[0] + v[1] + ... + v[i].",
    "Step 3: r = the values x of v with x > {L}, in their original order.",
    "Step 3: split v into consecutive chunks of {L} values (the last chunk may be shorter); r = the list of chunk sums.",
    "Step 3: r[i] = v[i] * (i + {L}) for every 0-based position i.",
    "Step 3: r = v with every value clamped into [-{L}, {L}].",
    "Step 3: r = v rotated left by {L} % v.len() positions (r is empty if v is empty).",
    "Step 3: for each adjacent pair (v[i-1], v[i]) push v[i] - v[i-1] - {L}; call the result r (empty if v has fewer than 2 values).",
];

fn f03_digit_runs(s: &str, signed: bool) -> Vec<i64> {
    let bytes = s.as_bytes();
    let mut v = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let n: i64 = s[start..i].parse().unwrap_or(0);
            v.push(if signed && start > 0 && bytes[start - 1] == b'-' {
                -n
            } else {
                n
            });
        } else {
            i += 1;
        }
    }
    v
}

fn f03_xform(x: usize, s: &str) -> Vec<i64> {
    let is_sep = |c: char| c == ',' || c == ';';
    let is_tok_sep = |c: char| c.is_ascii_whitespace() || c == ',' || c == ';';
    match x {
        0 => s
            .split(is_sep)
            .filter_map(|p| p.trim().parse::<i64>().ok())
            .collect(),
        1 => s
            .split(is_tok_sep)
            .filter_map(|t| t.parse::<i64>().ok())
            .collect(),
        2 => f03_digit_runs(s, true),
        3 => s
            .split(';')
            .filter_map(|p| {
                p.split_once('=')
                    .map_or(p, |(_, rhs)| rhs)
                    .trim()
                    .parse::<i64>()
                    .ok()
            })
            .collect(),
        4 => s
            .split_ascii_whitespace()
            .filter_map(|t| {
                t.trim_matches(|c: char| c == ',' || c == ';')
                    .parse::<i64>()
                    .ok()
            })
            .collect(),
        5 => s
            .split(is_sep)
            .filter_map(|p| {
                p.split_once('=')
                    .map_or(p, |(_, rhs)| rhs)
                    .trim()
                    .parse::<i64>()
                    .ok()
            })
            .collect(),
        6 => s
            .split(is_tok_sep)
            .filter_map(|t| t.strip_prefix('#').unwrap_or(t).parse::<i64>().ok())
            .collect(),
        _ => f03_digit_runs(s, false),
    }
}

fn f03_core_a(c: usize, bp: i64, v: Vec<i64>) -> i64 {
    let bu = bp as usize;
    match c {
        0 => v.iter().filter(|&&x| x > bp).count() as i64,
        1 => v
            .iter()
            .enumerate()
            .map(|(i, &x)| (i as i64 + bp).wrapping_mul(x))
            .fold(0i64, |s, t| s.wrapping_add(t)),
        2 => v.iter().map(|&x| x.rem_euclid(bp)).sum(),
        3 => v.iter().map(|&x| (x - bp).abs()).sum(),
        4 => v.windows(2).filter(|w| (w[1] - w[0]).abs() <= bp).count() as i64,
        5 => v.iter().filter(|&&x| x < bp).sum(),
        6 => {
            if v.is_empty() {
                0
            } else {
                v[bu % v.len()]
            }
        }
        _ => v.iter().step_by(bu).sum(),
    }
}

fn f03_core_b(c: usize, bp: i64, v: Vec<i64>) -> Vec<i64> {
    let bu = bp as usize;
    match c {
        0 => {
            let mut r = v;
            r.sort_unstable();
            r.dedup();
            r.truncate(bu);
            r
        }
        1 => {
            let mut acc = bp;
            v.iter()
                .map(|&x| {
                    acc += x;
                    acc
                })
                .collect()
        }
        2 => v.into_iter().filter(|&x| x > bp).collect(),
        3 => v.chunks(bu).map(|ch| ch.iter().sum::<i64>()).collect(),
        4 => v
            .iter()
            .enumerate()
            .map(|(i, &x)| x * (i as i64 + bp))
            .collect(),
        5 => v.iter().map(|&x| x.clamp(-bp, bp)).collect(),
        6 => {
            let mut r = v;
            if !r.is_empty() {
                let n = r.len();
                r.rotate_left(bu % n);
            }
            r
        }
        _ => v.windows(2).map(|w| w[1] - w[0] - bp).collect(),
    }
}

fn f03_item(rng: &mut TaskRng) -> String {
    let n = rng.i64_range(-30, 60);
    match rng.usize_range(0, 19) {
        0..=6 => format!("{n}"),
        7..=10 => format!("#{}", rng.i64_range(-9, 60)),
        11..=14 => {
            let keys = ["a", "b", "x", "id"];
            format!("{}={n}", keys[rng.usize_range(0, keys.len() - 1)])
        }
        15 | 16 => format!("{n} {}", rng.i64_range(-30, 60)),
        17 => format!("v{}", rng.i64_range(0, 9)),
        _ => {
            let words = ["ab", "foo", "x", "nil"];
            words[rng.usize_range(0, words.len() - 1)].to_string()
        }
    }
}

fn f03_gen(rng: &mut TaskRng) -> Inp {
    let n = rng.usize_range(2, 8);
    let seps = [", ", ",", "; ", ";", " ; "];
    let mut s = String::new();
    for i in 0..n {
        if i > 0 {
            s.push_str(seps[rng.usize_range(0, seps.len() - 1)]);
        }
        s.push_str(&f03_item(rng));
    }
    Inp::Text(s)
}

// ===========================================================================
// F04: `pts: &[(i64, i64)]` -> `i64` / `Vec<(i64, i64)>`   (Step 1 literal = A)
// ===========================================================================

const F04_X_CODE: [&str; N_XFORM] = [
    "let v: Vec<(i64, i64)> = pts.iter().map(|&(a, b)| (a, a + b + {L})).collect();",
    "let v: Vec<(i64, i64)> = pts.iter().map(|&(a, b)| (a - {L}, b + {L})).collect();",
    "let v: Vec<(i64, i64)> = pts.iter().map(|&(a, b)| (a.min(b), a.max(b) + {L})).collect();",
    "let v: Vec<(i64, i64)> = pts.iter().copied().filter(|&(a, b)| (a - b).abs() <= {L}).collect();",
    "let v: Vec<(i64, i64)> = pts.iter().map(|&(a, b)| (a * {L}, b * {L})).collect();",
    "let v: Vec<(i64, i64)> = pts.iter().map(|&(a, b)| (a.clamp(0, {L}), b.clamp(0, {L}))).collect();",
    "let v: Vec<(i64, i64)> = pts.iter().map(|&(a, b)| (a.rem_euclid({L}), b.rem_euclid({L}))).collect();",
    "let v: Vec<(i64, i64)> = pts.iter().map(|&(a, b)| (a.abs(), b + {L})).collect();",
];

const F04_X_SPEC: [&str; N_XFORM] = [
    "Step 1: replace every pair (a, b) with (a, a + b + {L}); call the result v.",
    "Step 1: replace every pair (a, b) with (a - {L}, b + {L}); call the result v.",
    "Step 1: replace every pair (a, b) with (min(a, b), max(a, b) + {L}); call the result v.",
    "Step 1: keep only the pairs (a, b) with (a - b).abs() <= {L}, preserving order; call the result v.",
    "Step 1: replace every pair (a, b) with (a * {L}, b * {L}); call the result v.",
    "Step 1: clamp both coordinates of every pair into [0, {L}]: (a.clamp(0, {L}), b.clamp(0, {L})); call the result v.",
    "Step 1: replace every pair (a, b) with (a.rem_euclid({L}), b.rem_euclid({L})); call the result v.",
    "Step 1: replace every pair (a, b) with (a.abs(), b + {L}); call the result v.",
];

const F04_CA_CODE: [&str; N_CORE] = [
    "let mut iv: Vec<(i64, i64)> = v.into_iter().filter(|&(a, b)| a < b).collect();\niv.sort_unstable();\nlet mut r: i64 = 0;\nlet mut cur: Option<(i64, i64)> = None;\nfor (a, b) in iv {\n    match cur {\n        Some((s, e)) if a <= e => cur = Some((s, e.max(b))),\n        Some((s, e)) => {\n            r += e - s;\n            cur = Some((a, b));\n        }\n        None => cur = Some((a, b)),\n    }\n}\nif let Some((s, e)) = cur {\n    r += e - s;\n}",
    "let mut r: i64 = 0;\nfor i in 0..v.len() {\n    for j in i + 1..v.len() {\n        r = r.max((v[i].0 - v[j].0).abs() + (v[i].1 - v[j].1).abs());\n    }\n}",
    "let r: i64 = if v.is_empty() {\n    0\n} else {\n    let (mut lo_a, mut hi_a, mut lo_b, mut hi_b) = (v[0].0, v[0].0, v[0].1, v[0].1);\n    for &(a, b) in &v {\n        lo_a = lo_a.min(a);\n        hi_a = hi_a.max(a);\n        lo_b = lo_b.min(b);\n        hi_b = hi_b.max(b);\n    }\n    2 * ((hi_a - lo_a) + (hi_b - lo_b))\n};",
    "let mut r: i64 = 0;\nfor i in 0..v.len() {\n    for j in i + 1..v.len() {\n        if v[i].0.max(v[j].0) < v[i].1.min(v[j].1) {\n            r += 1;\n        }\n    }\n}",
    "let mut ev: Vec<(i64, i64)> = Vec::new();\nfor &(a, b) in &v {\n    if a < b {\n        ev.push((a, 1));\n        ev.push((b, -1));\n    }\n}\nev.sort_unstable();\nlet mut cur: i64 = 0;\nlet mut r: i64 = 0;\nfor (_, d) in ev {\n    cur += d;\n    r = r.max(cur);\n}",
    "let n = v.len();\nlet mut s: i64 = 0;\nfor i in 0..n {\n    let (x1, y1) = v[i];\n    let (x2, y2) = v[(i + 1) % n];\n    s += x1 * y2 - x2 * y1;\n}\nlet r: i64 = s.abs();",
    "let mut best: Option<i64> = None;\nfor i in 0..v.len() {\n    for j in i + 1..v.len() {\n        let (da, db) = (v[i].0 - v[j].0, v[i].1 - v[j].1);\n        let d = da * da + db * db;\n        best = Some(best.map_or(d, |m| m.min(d)));\n    }\n}\nlet r: i64 = best.unwrap_or(0);",
    "let r: i64 = v.iter().filter(|&&(a, b)| a < b).map(|&(a, b)| b - a).sum();",
];

const F04_CA_SPEC: [&str; N_CORE] = [
    "Step 3: treat each pair (a, b) of v with a < b as the half-open interval [a, b) (ignore pairs with a >= b); r = the total length of the union of these intervals.",
    "Step 3: r = the maximum Manhattan distance |a1 - a2| + |b1 - b2| over all pairs of different positions in v (r = 0 if v has fewer than 2 pairs).",
    "Step 3: r = the bounding-box perimeter 2 * ((max a - min a) + (max b - min b)) over all pairs of v (r = 0 if v is empty).",
    "Step 3: r = the number of index pairs i < j in v whose half-open intervals overlap, i.e. max(a_i, a_j) < min(b_i, b_j).",
    "Step 3: r = the maximum number of half-open intervals [a, b) (only pairs of v with a < b) that share one common point (r = 0 if there are none).",
    "Step 3: shoelace sum: r = |sum over i of (a_i * b_j - a_j * b_i)| with j = (i + 1) % v.len() (the last pair wraps around to the first); r = 0 if v is empty.",
    "Step 3: r = the minimum squared distance (a1 - a2)^2 + (b1 - b2)^2 over all pairs of different positions in v (r = 0 if v has fewer than 2 pairs).",
    "Step 3: r = the sum of b - a over the pairs (a, b) of v with a < b (overlapping intervals are all counted).",
];

const F04_CB_CODE: [&str; N_CORE] = [
    "let mut iv: Vec<(i64, i64)> = v.into_iter().filter(|&(a, b)| a < b).collect();\niv.sort_unstable();\nlet mut r: Vec<(i64, i64)> = Vec::new();\nfor (a, b) in iv {\n    if let Some(last) = r.last_mut() {\n        if a <= last.1 {\n            last.1 = last.1.max(b);\n            continue;\n        }\n    }\n    r.push((a, b));\n}",
    "let mut r = v;\nr.sort_unstable();\nr.dedup();",
    "let mut u = v;\nu.sort_unstable();\nu.dedup();\nlet r: Vec<(i64, i64)> = u\n    .iter()\n    .copied()\n    .filter(|&(a, b)| !u.iter().any(|&(c, d)| (c, d) != (a, b) && c >= a && d >= b))\n    .collect();",
    "let mut r = v;\nr.sort_unstable_by_key(|&(a, b)| (a.abs() + b.abs(), a, b));",
    "let r: Vec<(i64, i64)> = v.windows(2).map(|w| (w[0].0.min(w[1].0), w[0].1.max(w[1].1))).collect();",
    "let mut r = v;\nr.sort_by(|x, y| y.1.cmp(&x.1).then(x.0.cmp(&y.0)));",
    "let mut r = v;\nr.sort_unstable_by_key(|&(a, b)| (b - a, a, b));",
    "let (mut sa, mut sb) = (0i64, 0i64);\nlet r: Vec<(i64, i64)> = v\n    .iter()\n    .map(|&(a, b)| {\n        sa += a;\n        sb += b;\n        (sa, sb)\n    })\n    .collect();",
];

const F04_CB_SPEC: [&str; N_CORE] = [
    "Step 3: drop pairs with a >= b, sort the rest by (a, b), then merge intervals that overlap or touch (next a <= current b) into (start, max end); call the merged list r.",
    "Step 3: sort v ascending by (a, b) and remove exact duplicate pairs; call the result r.",
    "Step 3: sort v ascending by (a, b) and remove exact duplicates, then keep a pair (a, b) only if no other pair (c, d) has c >= a and d >= b; call the result r (still sorted).",
    "Step 3: sort v ascending by the key (a.abs() + b.abs(), a, b), i.e. by Manhattan norm, breaking ties by a and then b; call the result r.",
    "Step 3: for each two consecutive entries (a1, b1), (a2, b2) of v (in order), push (min(a1, a2), max(b1, b2)); call the result r (one entry shorter than v; empty if v has fewer than 2 pairs).",
    "Step 3: sort v by b descending, breaking ties by a ascending; call the result r.",
    "Step 3: sort v ascending by the key (b - a, a, b), i.e. by b - a, breaking ties by a and then b; call the result r.",
    "Step 3: running sums: r[i] = (a_0 + a_1 + ... + a_i, b_0 + b_1 + ... + b_i).",
];

fn f04_xform(x: usize, a: i64, pts: &[(i64, i64)]) -> Vec<(i64, i64)> {
    match x {
        0 => pts.iter().map(|&(p, q)| (p, p + q + a)).collect(),
        1 => pts.iter().map(|&(p, q)| (p - a, q + a)).collect(),
        2 => pts.iter().map(|&(p, q)| (p.min(q), p.max(q) + a)).collect(),
        3 => pts
            .iter()
            .copied()
            .filter(|&(p, q)| (p - q).abs() <= a)
            .collect(),
        4 => pts.iter().map(|&(p, q)| (p * a, q * a)).collect(),
        5 => pts
            .iter()
            .map(|&(p, q)| (p.clamp(0, a), q.clamp(0, a)))
            .collect(),
        6 => pts
            .iter()
            .map(|&(p, q)| (p.rem_euclid(a), q.rem_euclid(a)))
            .collect(),
        _ => pts.iter().map(|&(p, q)| (p.abs(), q + a)).collect(),
    }
}

fn f04_merge(v: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    let mut iv: Vec<(i64, i64)> = v.into_iter().filter(|&(a, b)| a < b).collect();
    iv.sort_unstable();
    let mut m: Vec<(i64, i64)> = Vec::new();
    for (a, b) in iv {
        if let Some(last) = m.last_mut() {
            if a <= last.1 {
                last.1 = last.1.max(b);
                continue;
            }
        }
        m.push((a, b));
    }
    m
}

fn f04_core_a(c: usize, v: Vec<(i64, i64)>) -> i64 {
    let n = v.len();
    match c {
        0 => f04_merge(v).iter().map(|&(a, b)| b - a).sum(),
        1 => {
            let mut r: i64 = 0;
            for i in 0..n {
                for j in i + 1..n {
                    r = r.max((v[i].0 - v[j].0).abs() + (v[i].1 - v[j].1).abs());
                }
            }
            r
        }
        2 => {
            if v.is_empty() {
                0
            } else {
                let (mut lo_a, mut hi_a, mut lo_b, mut hi_b) = (v[0].0, v[0].0, v[0].1, v[0].1);
                for &(a, b) in &v {
                    lo_a = lo_a.min(a);
                    hi_a = hi_a.max(a);
                    lo_b = lo_b.min(b);
                    hi_b = hi_b.max(b);
                }
                2 * ((hi_a - lo_a) + (hi_b - lo_b))
            }
        }
        3 => {
            let mut r: i64 = 0;
            for i in 0..n {
                for j in i + 1..n {
                    if v[i].0.max(v[j].0) < v[i].1.min(v[j].1) {
                        r += 1;
                    }
                }
            }
            r
        }
        4 => {
            let mut ev: Vec<(i64, i64)> = Vec::new();
            for &(a, b) in &v {
                if a < b {
                    ev.push((a, 1));
                    ev.push((b, -1));
                }
            }
            ev.sort_unstable();
            let mut cur: i64 = 0;
            let mut r: i64 = 0;
            for (_, d) in ev {
                cur += d;
                r = r.max(cur);
            }
            r
        }
        5 => {
            let mut s: i64 = 0;
            for i in 0..n {
                let (x1, y1) = v[i];
                let (x2, y2) = v[(i + 1) % n];
                s += x1 * y2 - x2 * y1;
            }
            s.abs()
        }
        6 => {
            let mut best: Option<i64> = None;
            for i in 0..n {
                for j in i + 1..n {
                    let (da, db) = (v[i].0 - v[j].0, v[i].1 - v[j].1);
                    let d = da * da + db * db;
                    best = Some(best.map_or(d, |m| m.min(d)));
                }
            }
            best.unwrap_or(0)
        }
        _ => v.iter().filter(|&&(a, b)| a < b).map(|&(a, b)| b - a).sum(),
    }
}

fn f04_core_b(c: usize, v: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    match c {
        0 => f04_merge(v),
        1 => {
            let mut r = v;
            r.sort_unstable();
            r.dedup();
            r
        }
        2 => {
            let mut u = v;
            u.sort_unstable();
            u.dedup();
            u.iter()
                .copied()
                .filter(|&(a, b)| {
                    !u.iter()
                        .any(|&(c2, d2)| (c2, d2) != (a, b) && c2 >= a && d2 >= b)
                })
                .collect()
        }
        3 => {
            let mut r = v;
            r.sort_unstable_by_key(|&(a, b)| (a.abs() + b.abs(), a, b));
            r
        }
        4 => v
            .windows(2)
            .map(|w| (w[0].0.min(w[1].0), w[0].1.max(w[1].1)))
            .collect(),
        5 => {
            let mut r = v;
            r.sort_by(|x, y| y.1.cmp(&x.1).then(x.0.cmp(&y.0)));
            r
        }
        6 => {
            let mut r = v;
            r.sort_unstable_by_key(|&(a, b)| (b - a, a, b));
            r
        }
        _ => {
            let (mut sa, mut sb) = (0i64, 0i64);
            v.iter()
                .map(|&(a, b)| {
                    sa += a;
                    sb += b;
                    (sa, sb)
                })
                .collect()
        }
    }
}

fn f04_gen(rng: &mut TaskRng) -> Inp {
    let n = rng.usize_range(2, 8);
    let mut v: Vec<(i64, i64)> = Vec::with_capacity(n);
    for _ in 0..n {
        if !v.is_empty() && rng.usize_range(0, 6) == 0 {
            let j = rng.usize_range(0, v.len() - 1);
            v.push(v[j]);
        } else {
            v.push((rng.i64_range(-10, 10), rng.i64_range(-10, 10)));
        }
    }
    Inp::Pts(v)
}

// ===========================================================================
// Step 2: second 1-line transform `xform2_id in 0..12` (no literal; shared per element type)
// ===========================================================================
//
// All twelve are value- or length-changing (never a pure reordering), so order-invariant Step 3
// cores (sums, counts, extrema, histograms, geometry) still distinguish every `xform2_id`.

const Y_U8_CODE: [&str; N_XFORM2] = [
    "let v: Vec<u8> = v.iter().enumerate().map(|(i, &b)| b.wrapping_add(i as u8)).collect();",
    "let v: Vec<u8> = v.iter().enumerate().map(|(i, &b)| b ^ (i as u8)).collect();",
    "let v: Vec<u8> = v.iter().map(|&b| b / 2).collect();",
    "let v: Vec<u8> = v.iter().copied().filter(|&b| b % 2 == 0).collect();",
    "let v: Vec<u8> = v.windows(2).map(|w| w[0].wrapping_add(w[1])).collect();",
    "let v: Vec<u8> = v.iter().skip(1).copied().collect();",
    "let v: Vec<u8> = v.iter().enumerate().map(|(i, &b)| b.wrapping_mul(i as u8 + 1)).collect();",
    "let v: Vec<u8> = v.iter().copied().step_by(2).collect();",
    "let v: Vec<u8> = v.iter().map(|&b| b | 1).collect();",
    "let v: Vec<u8> = v[..v.len().saturating_sub(1)].to_vec();",
    "let v: Vec<u8> = v.iter().copied().skip(1).step_by(2).collect();",
    "let v: Vec<u8> = v.iter().enumerate().map(|(i, &b)| b.wrapping_sub(i as u8)).collect();",
];

const Y_U8_SPEC: [&str; N_XFORM2] = [
    "Step 2: add each byte's 0-based index: replace v[i] with v[i].wrapping_add(i as u8); keep calling the result v.",
    "Step 2: XOR each byte with its 0-based index: replace v[i] with v[i] ^ (i as u8); keep calling the result v.",
    "Step 2: halve every byte: replace b with b / 2 (integer division); keep calling the result v.",
    "Step 2: keep only the even bytes (b % 2 == 0), preserving order; keep calling the result v.",
    "Step 2: replace v by the wrapping sums of adjacent bytes: push v[i-1].wrapping_add(v[i]) for i = 1..v.len() (empty if v has fewer than 2 bytes); keep calling the result v.",
    "Step 2: drop the first byte of v (an empty v stays empty); keep calling the result v.",
    "Step 2: multiply each byte by its 1-based position: replace v[i] with v[i].wrapping_mul(i as u8 + 1); keep calling the result v.",
    "Step 2: keep only the bytes at even 0-based positions (v[0], v[2], v[4], ...); keep calling the result v.",
    "Step 2: set the lowest bit of every byte: replace b with b | 1 (bitwise OR); keep calling the result v.",
    "Step 2: drop the last byte of v (an empty v stays empty); keep calling the result v.",
    "Step 2: keep only the bytes at odd 0-based positions (v[1], v[3], v[5], ...); keep calling the result v.",
    "Step 2: subtract each byte's 0-based index: replace v[i] with v[i].wrapping_sub(i as u8); keep calling the result v.",
];

const Y_I64_CODE: [&str; N_XFORM2] = [
    "let v: Vec<i64> = v.iter().enumerate().map(|(i, &x)| x + i as i64).collect();",
    "let v: Vec<i64> = v.iter().map(|&x| -x).collect();",
    "let v: Vec<i64> = v.iter().map(|&x| x / 2).collect();",
    "let v: Vec<i64> = v.iter().copied().filter(|&x| x % 2 == 0).collect();",
    "let v: Vec<i64> = v.windows(2).map(|w| w[0] + w[1]).collect();",
    "let v: Vec<i64> = v.iter().skip(1).copied().collect();",
    "let v: Vec<i64> = v.iter().map(|&x| x * x).collect();",
    "let v: Vec<i64> = v.iter().copied().step_by(2).collect();",
    "let v: Vec<i64> = v.iter().map(|&x| x.abs()).collect();",
    "let v: Vec<i64> = v[..v.len().saturating_sub(1)].to_vec();",
    "let v: Vec<i64> = v.iter().copied().skip(1).step_by(2).collect();",
    "let v: Vec<i64> = v.iter().enumerate().map(|(i, &x)| x - i as i64).collect();",
];

const Y_I64_SPEC: [&str; N_XFORM2] = [
    "Step 2: add each value's 0-based index: replace v[i] with v[i] + i; keep calling the result v.",
    "Step 2: negate every value: replace x with -x; keep calling the result v.",
    "Step 2: halve every value with Rust integer division: replace x with x / 2 (rounds toward zero, so -7 / 2 == -3); keep calling the result v.",
    "Step 2: keep only the even values (x % 2 == 0), preserving order; keep calling the result v.",
    "Step 2: replace v by the sums of adjacent values: push v[i-1] + v[i] for i = 1..v.len() (empty if v has fewer than 2 values); keep calling the result v.",
    "Step 2: drop the first value of v (an empty v stays empty); keep calling the result v.",
    "Step 2: square every value: replace x with x * x; keep calling the result v.",
    "Step 2: keep only the values at even 0-based positions (v[0], v[2], v[4], ...); keep calling the result v.",
    "Step 2: replace every value x with its absolute value x.abs(); keep calling the result v.",
    "Step 2: drop the last value of v (an empty v stays empty); keep calling the result v.",
    "Step 2: keep only the values at odd 0-based positions (v[1], v[3], v[5], ...); keep calling the result v.",
    "Step 2: subtract each value's 0-based index: replace v[i] with v[i] - i; keep calling the result v.",
];

const Y_PAIR_CODE: [&str; N_XFORM2] = [
    "let v: Vec<(i64, i64)> = v.iter().enumerate().map(|(i, &(a, b))| (a, b + i as i64)).collect();",
    "let v: Vec<(i64, i64)> = v.iter().map(|&(a, b)| (a - b, a + b)).collect();",
    "let v: Vec<(i64, i64)> = v.iter().map(|&(a, b)| (a + b, b)).collect();",
    "let v: Vec<(i64, i64)> = v.iter().copied().filter(|&(a, b)| (a + b) % 2 == 0).collect();",
    "let v: Vec<(i64, i64)> = v.windows(2).map(|w| (w[0].0, w[1].1)).collect();",
    "let v: Vec<(i64, i64)> = v.iter().skip(1).copied().collect();",
    "let v: Vec<(i64, i64)> = v.iter().map(|&(a, b)| (a / 2, b / 2)).collect();",
    "let v: Vec<(i64, i64)> = v.iter().copied().step_by(2).collect();",
    "let v: Vec<(i64, i64)> = v.iter().map(|&(a, b)| (a.abs(), b.abs())).collect();",
    "let v: Vec<(i64, i64)> = v[..v.len().saturating_sub(1)].to_vec();",
    "let v: Vec<(i64, i64)> = v.iter().copied().skip(1).step_by(2).collect();",
    "let v: Vec<(i64, i64)> = v.iter().enumerate().map(|(i, &(a, b))| (a + i as i64, b)).collect();",
];

const Y_PAIR_SPEC: [&str; N_XFORM2] = [
    "Step 2: add each pair's 0-based index i to its second coordinate: replace v[i] = (a, b) with (a, b + i); keep calling the result v.",
    "Step 2: replace every pair (a, b) with (a - b, a + b); keep calling the result v.",
    "Step 2: replace every pair (a, b) with (a + b, b); keep calling the result v.",
    "Step 2: keep only the pairs (a, b) whose sum a + b is even ((a + b) % 2 == 0), preserving order; keep calling the result v.",
    "Step 2: for each two consecutive pairs (a1, b1), (a2, b2) of v push (a1, b2) (empty if v has fewer than 2 pairs); keep calling the result v.",
    "Step 2: drop the first pair of v (an empty v stays empty); keep calling the result v.",
    "Step 2: halve both coordinates with Rust integer division: replace (a, b) with (a / 2, b / 2) (rounds toward zero, so -7 / 2 == -3); keep calling the result v.",
    "Step 2: keep only the pairs at even 0-based positions (v[0], v[2], v[4], ...); keep calling the result v.",
    "Step 2: replace every pair (a, b) with (a.abs(), b.abs()); keep calling the result v.",
    "Step 2: drop the last pair of v (an empty v stays empty); keep calling the result v.",
    "Step 2: keep only the pairs at odd 0-based positions (v[1], v[3], v[5], ...); keep calling the result v.",
    "Step 2: add each pair's 0-based index i to its first coordinate: replace v[i] = (a, b) with (a + i, b); keep calling the result v.",
];

fn y_u8(y: usize, v: Vec<u8>) -> Vec<u8> {
    match y {
        0 => v
            .iter()
            .enumerate()
            .map(|(i, &b)| b.wrapping_add(i as u8))
            .collect(),
        1 => v.iter().enumerate().map(|(i, &b)| b ^ (i as u8)).collect(),
        2 => v.iter().map(|&b| b / 2).collect(),
        3 => v.into_iter().filter(|&b| b % 2 == 0).collect(),
        4 => v.windows(2).map(|w| w[0].wrapping_add(w[1])).collect(),
        5 => v.into_iter().skip(1).collect(),
        6 => v
            .iter()
            .enumerate()
            .map(|(i, &b)| b.wrapping_mul(i as u8 + 1))
            .collect(),
        7 => v.into_iter().step_by(2).collect(),
        8 => v.iter().map(|&b| b | 1).collect(),
        9 => v[..v.len().saturating_sub(1)].to_vec(),
        10 => v.into_iter().skip(1).step_by(2).collect(),
        _ => v
            .iter()
            .enumerate()
            .map(|(i, &b)| b.wrapping_sub(i as u8))
            .collect(),
    }
}

fn y_i64(y: usize, v: Vec<i64>) -> Vec<i64> {
    match y {
        0 => v.iter().enumerate().map(|(i, &x)| x + i as i64).collect(),
        1 => v.iter().map(|&x| -x).collect(),
        2 => v.iter().map(|&x| x / 2).collect(),
        3 => v.into_iter().filter(|&x| x % 2 == 0).collect(),
        4 => v.windows(2).map(|w| w[0] + w[1]).collect(),
        5 => v.into_iter().skip(1).collect(),
        6 => v.iter().map(|&x| x * x).collect(),
        7 => v.into_iter().step_by(2).collect(),
        8 => v.iter().map(|&x| x.abs()).collect(),
        9 => v[..v.len().saturating_sub(1)].to_vec(),
        10 => v.into_iter().skip(1).step_by(2).collect(),
        _ => v.iter().enumerate().map(|(i, &x)| x - i as i64).collect(),
    }
}

fn y_pair(y: usize, v: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    match y {
        0 => v
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| (a, b + i as i64))
            .collect(),
        1 => v.iter().map(|&(a, b)| (a - b, a + b)).collect(),
        2 => v.iter().map(|&(a, b)| (a + b, b)).collect(),
        3 => v.into_iter().filter(|&(a, b)| (a + b) % 2 == 0).collect(),
        4 => v.windows(2).map(|w| (w[0].0, w[1].1)).collect(),
        5 => v.into_iter().skip(1).collect(),
        6 => v.iter().map(|&(a, b)| (a / 2, b / 2)).collect(),
        7 => v.into_iter().step_by(2).collect(),
        8 => v.iter().map(|&(a, b)| (a.abs(), b.abs())).collect(),
        9 => v[..v.len().saturating_sub(1)].to_vec(),
        10 => v.into_iter().skip(1).step_by(2).collect(),
        _ => v
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| (a + i as i64, b))
            .collect(),
    }
}

type YTable = &'static [&'static str; N_XFORM2];

/// `(Step 2 code table, Step 2 spec table)` for the family's element type.
fn y_tables(fam: Fam) -> (YTable, YTable) {
    match fam {
        Fam::F01 => (&Y_U8_CODE, &Y_U8_SPEC),
        Fam::F02 | Fam::F03 => (&Y_I64_CODE, &Y_I64_SPEC),
        Fam::F04 => (&Y_PAIR_CODE, &Y_PAIR_SPEC),
    }
}

// ===========================================================================
// Family dispatch: evaluation, code emission, specs, inputs
// ===========================================================================

/// Native evaluation of a program on one input (`None` on input/family mismatch or invalid literals).
fn eval(prog: &Prog, inp: &Inp) -> Option<Out> {
    if prog.l.iter().any(|&v| !(1..=255).contains(&v))
        || prog.x >= N_XFORM
        || prog.y >= N_XFORM2
        || prog.c >= N_CORE
        || prog.p >= N_POST
    {
        return None;
    }
    let lit0 = prog.l[0];
    let (sig, y, c) = (prog.sig, prog.y, prog.c);
    let r = match (prog.fam, inp) {
        (Fam::F01, Inp::Bytes(data)) => {
            let v = y_u8(y, f01_xform(prog.x, lit0 as u8, data));
            if sig == 0 {
                Out::Bytes(f01_core_a(c, v))
            } else {
                Out::U64(f01_core_b(c, v))
            }
        }
        (Fam::F02, Inp::XsK(xs, k)) => {
            let v = y_i64(y, f02_xform(prog.x, lit0, xs));
            if sig == 0 {
                Out::I64(f02_core_a(c, v, *k))
            } else {
                Out::I64s(f02_core_b(c, v, *k))
            }
        }
        (Fam::F03, Inp::Text(s)) => {
            let v = y_i64(y, f03_xform(prog.x, s));
            if sig == 0 {
                Out::I64(f03_core_a(c, lit0, v))
            } else {
                Out::I64s(f03_core_b(c, lit0, v))
            }
        }
        (Fam::F04, Inp::Pts(pts)) => {
            let v = y_pair(y, f04_xform(prog.x, lit0, pts));
            if sig == 0 {
                Out::I64(f04_core_a(c, v))
            } else {
                Out::Pts(f04_core_b(c, v))
            }
        }
        _ => return None,
    };
    Some(apply_post(prog, r))
}

type Tables = (
    &'static [&'static str; N_XFORM],
    &'static [&'static str; N_XFORM],
    &'static [&'static str; N_CORE],
    &'static [&'static str; N_CORE],
);

fn tables(fam: Fam, sig: usize) -> Tables {
    match (fam, sig) {
        (Fam::F01, 0) => (&F01_X_CODE, &F01_X_SPEC, &F01_CA_CODE, &F01_CA_SPEC),
        (Fam::F01, _) => (&F01_X_CODE, &F01_X_SPEC, &F01_CB_CODE, &F01_CB_SPEC),
        (Fam::F02, 0) => (&F02_X_CODE, &F02_X_SPEC, &F02_CA_CODE, &F02_CA_SPEC),
        (Fam::F02, _) => (&F02_X_CODE, &F02_X_SPEC, &F02_CB_CODE, &F02_CB_SPEC),
        (Fam::F03, 0) => (&F03_X_CODE, &F03_X_SPEC, &F03_CA_CODE, &F03_CA_SPEC),
        (Fam::F03, _) => (&F03_X_CODE, &F03_X_SPEC, &F03_CB_CODE, &F03_CB_SPEC),
        (Fam::F04, 0) => (&F04_X_CODE, &F04_X_SPEC, &F04_CA_CODE, &F04_CA_SPEC),
        (Fam::F04, _) => (&F04_X_CODE, &F04_X_SPEC, &F04_CB_CODE, &F04_CB_SPEC),
    }
}

/// Code and spec text for Steps 1-3 (the Step 1 / Step 3 literal bound; Step 2 has none).
struct Steps123 {
    code: [String; 3],
    spec: [String; 3],
}

fn steps123(prog: &Prog) -> Steps123 {
    let (xc, xs, cc, cs) = tables(prog.fam, prog.sig);
    let (yc, ys) = y_tables(prog.fam);
    let l0 = prog.l[0];
    Steps123 {
        code: [
            subst_l(xc[prog.x], l0),
            yc[prog.y].to_string(),
            subst_l(cc[prog.c], l0),
        ],
        spec: [
            subst_l(xs[prog.x], l0),
            ys[prog.y].to_string(),
            subst_l(cs[prog.c], l0),
        ],
    }
}

fn emit_code(prog: &Prog, fn_name: &str) -> String {
    let st = steps123(prog);
    let (tail, _) = step4(prog);
    let mut out = format!("{} {{\n", signature(prog.fam, prog.sig, fn_name));
    for line in st.code.iter().flat_map(|c| c.lines()) {
        out.push_str("    ");
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("    ");
    out.push_str(&tail);
    out.push_str("\n}\n");
    out
}

fn spec_bullets(prog: &Prog) -> String {
    let st = steps123(prog);
    let (_, s4) = step4(prog);
    format!(
        "- {}\n- {}\n- {}\n- {s4}\n- {}",
        st.spec[0],
        st.spec[1],
        st.spec[2],
        edge_bullet(prog.fam, prog.sig)
    )
}

fn gen_random_input(fam: Fam, rng: &mut TaskRng) -> Inp {
    match fam {
        Fam::F01 => f01_gen(rng),
        Fam::F02 => f02_gen(rng),
        Fam::F03 => f03_gen(rng),
        Fam::F04 => f04_gen(rng),
    }
}

fn edge_public_input(fam: Fam, rng: &mut TaskRng) -> Inp {
    match fam {
        Fam::F01 => Inp::Bytes(Vec::new()),
        Fam::F02 => Inp::XsK(Vec::new(), rng.usize_range(1, 3)),
        Fam::F03 => Inp::Text(String::new()),
        Fam::F04 => Inp::Pts(Vec::new()),
    }
}

fn edge_hidden_inputs(fam: Fam, rng: &mut TaskRng) -> Vec<Inp> {
    match fam {
        Fam::F01 => {
            let b = rng.usize_range(0, 30) as u8;
            let r = rng.usize_range(0, 30) as u8;
            vec![Inp::Bytes(vec![b]), Inp::Bytes(vec![r; 4])]
        }
        Fam::F02 => {
            let n0 = rng.usize_range(3, 6);
            let xs0: Vec<i64> = (0..n0).map(|_| rng.i64_range(-20, 20)).collect();
            let n1 = rng.usize_range(1, 3);
            let xs1: Vec<i64> = (0..n1).map(|_| rng.i64_range(-20, 20)).collect();
            vec![Inp::XsK(xs0, 0), Inp::XsK(xs1, n1 + 2)]
        }
        Fam::F03 => {
            let words = ["ab; x, foo", "nil, #x; ab", "foo bar; baz"];
            let w = words[rng.usize_range(0, words.len() - 1)].to_string();
            vec![
                Inp::Text(w),
                Inp::Text(format!("{}", rng.i64_range(-30, 60))),
            ]
        }
        Fam::F04 => {
            let p = (rng.i64_range(-10, 10), rng.i64_range(-10, 10));
            let q = (rng.i64_range(-10, 10), rng.i64_range(-10, 10));
            vec![Inp::Pts(vec![p]), Inp::Pts(vec![q, q])]
        }
    }
}

fn draw_literals(rng: &mut TaskRng) -> [i64; 3] {
    let mut out = [0i64; 3];
    let mut n = 0usize;
    while n < 3 {
        let v = rng.i64_range(LIT_LO, LIT_HI);
        if !out[..n].contains(&v) {
            out[n] = v;
            n += 1;
        }
    }
    out
}

/// Alternative programs the public witnesses must rule out: every other inner
/// `(xform, xform2, core)` program with the true finalizer (`767`), plus the true inner program
/// with each other finalizer (`11`).
fn witness_alternatives(prog: &Prog) -> Vec<Prog> {
    let mut alts = Vec::with_capacity(N_XFORM * N_XFORM2 * N_CORE + N_POST);
    for x in 0..N_XFORM {
        for y in 0..N_XFORM2 {
            for c in 0..N_CORE {
                if (x, y, c) != (prog.x, prog.y, prog.c) {
                    alts.push(Prog { x, y, c, ..*prog });
                }
            }
        }
    }
    for p in (0..N_POST).filter(|&p| p != prog.p) {
        alts.push(Prog { p, ..*prog });
    }
    alts
}

/// Greedy rule-witness choice: repeatedly take the pool input (earliest on ties) that rules out
/// the most still-surviving alternatives, after the alternatives already ruled out by `fixed`.
fn pick_witnesses(prog: &Prog, fixed: &Inp, pool: &[Inp], n: usize) -> Vec<usize> {
    let truth = |inp: &Inp| eval(prog, inp);
    let mut alive: Vec<Prog> = witness_alternatives(prog)
        .into_iter()
        .filter(|alt| eval(alt, fixed) == truth(fixed))
        .collect();
    let mut chosen: Vec<usize> = Vec::with_capacity(n);
    for _ in 0..n {
        let mut best: Option<(usize, usize)> = None;
        for (i, inp) in pool.iter().enumerate() {
            if chosen.contains(&i) {
                continue;
            }
            let t = truth(inp);
            let killed = alive.iter().filter(|alt| eval(alt, inp) != t).count();
            if best.is_none_or(|(k, _)| killed > k) {
                best = Some((killed, i));
            }
        }
        let Some((_, i)) = best else {
            break;
        };
        let t = truth(&pool[i]);
        alive.retain(|alt| eval(alt, &pool[i]) == t);
        chosen.push(i);
    }
    chosen
}

fn gen_task(
    fam: Fam,
    split: W7Split,
    key: W7StructKey,
    slot_idx: usize,
    rng: &mut TaskRng,
) -> W7Task {
    let w6 = fam.w6();
    let code = w6.code();
    let sig = key.sig_idx.min(1);
    let lits = draw_literals(rng);
    let p = rng.usize_range(0, N_POST - 1);
    let xform2_id = rng.usize_range(0, N_XFORM2 - 1);
    let prog = Prog {
        fam,
        sig,
        x: key.xform_id % N_XFORM,
        y: xform2_id,
        c: key.core_id % N_CORE,
        p,
        l: lits,
    };

    let id = format!(
        "w7_{}_{}_{}_{:03}",
        code.to_lowercase(),
        split.as_str().to_lowercase(),
        key.label(),
        slot_idx
    );
    let fn_name = format!("{}_fn_{:03}", code.to_lowercase(), slot_idx);
    let signature_str = signature(fam, sig, &fn_name);

    // ---- Inputs: 1 edge + 2 witnesses + 3 normal (public), 2 edge + 12 random (hidden) ----
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let edge_pub = edge_public_input(fam, rng);
    seen.insert(fmt_args(&edge_pub));
    let hidden_edges = edge_hidden_inputs(fam, rng);

    let mut pool: Vec<Inp> = Vec::with_capacity(POOL_TARGET);
    let mut attempts = 0usize;
    while pool.len() < POOL_TARGET && attempts < POOL_ATTEMPTS {
        attempts += 1;
        let inp = gen_random_input(fam, rng);
        let key_s = fmt_args(&inp);
        if hidden_edges.iter().any(|h| fmt_args(h) == key_s) || !seen.insert(key_s) {
            continue;
        }
        pool.push(inp);
    }
    let needed = (W7_PUB_COUNT - 1) + W7_HID_COUNT;
    while pool.len() < needed {
        pool.push(gen_random_input(fam, rng));
    }

    let truth_of = |inp: &Inp| -> Out { eval(&prog, inp).unwrap_or(Out::I64(0)) };

    // Two rule-witness inputs (greedy max elimination of alternative programs, earliest on ties).
    let mut wit_idx: Vec<usize> = pick_witnesses(&prog, &edge_pub, &pool, 2);
    wit_idx.sort_unstable();

    let mut pub_inputs: Vec<Inp> = vec![edge_pub];
    for &i in &wit_idx {
        pub_inputs.push(pool[i].clone());
    }
    let mut rest: Vec<Inp> = pool
        .iter()
        .enumerate()
        .filter(|(i, _)| !wit_idx.contains(i))
        .map(|(_, inp)| inp.clone())
        .collect();
    let normals: Vec<Inp> = rest.drain(..W7_PUB_COUNT - 3).collect();
    pub_inputs.extend(normals);

    let mut hid_inputs: Vec<Inp> = hidden_edges;
    let n_rand = W7_HID_COUNT - hid_inputs.len();
    hid_inputs.extend(rest.into_iter().take(n_rand));

    let pub_calls: Vec<(String, String)> = pub_inputs
        .iter()
        .map(|inp| (fmt_call(&fn_name, inp), fmt_out(&truth_of(inp))))
        .collect();
    let hid_calls: Vec<(String, String)> = hid_inputs
        .iter()
        .map(|inp| (fmt_call(&fn_name, inp), fmt_out(&truth_of(inp))))
        .collect();

    let mut lookup = format!("{signature_str} {{\n");
    for inp in &pub_inputs {
        lookup.push_str(&format!(
            "    if {} {{\n        return {};\n    }}\n",
            lookup_cond(inp),
            fmt_out(&truth_of(inp))
        ));
    }
    lookup.push_str(&format!("    {}\n}}", default_return_expr(fam, sig)));

    W7Task {
        id,
        split,
        family: w6,
        struct_key: key,
        template_id: format!("{}_{}", code, key.label()),
        sig_class: format!("{}_sig{}", code, if sig == 0 { "A" } else { "B" }),
        fn_name: fn_name.clone(),
        signature: signature_str,
        spec_bullets: spec_bullets(&prog),
        public_examples_text: format_pub_examples(&pub_calls),
        reference_code: emit_code(&prog, &fn_name),
        public_test_body: build_pub_body(&pub_calls),
        hidden_test_body: build_hid_body(&hid_calls),
        default_return_expr: default_return_expr(fam, sig).to_string(),
        public_lookup_body: lookup,
        // Role order == order of appearance in the spec bullets.
        prompt_literals: lits.to_vec(),
    }
}

pub fn gen_f01(split: W7Split, key: W7StructKey, slot_idx: usize, rng: &mut TaskRng) -> W7Task {
    gen_task(Fam::F01, split, key, slot_idx, rng)
}

pub fn gen_f02(split: W7Split, key: W7StructKey, slot_idx: usize, rng: &mut TaskRng) -> W7Task {
    gen_task(Fam::F02, split, key, slot_idx, rng)
}

pub fn gen_f03(split: W7Split, key: W7StructKey, slot_idx: usize, rng: &mut TaskRng) -> W7Task {
    gen_task(Fam::F03, split, key, slot_idx, rng)
}

pub fn gen_f04(split: W7Split, key: W7StructKey, slot_idx: usize, rng: &mut TaskRng) -> W7Task {
    gen_task(Fam::F04, split, key, slot_idx, rng)
}

// ===========================================================================
// Public-example parser (for `arm_0d`; reads only `public_examples_text`)
// ===========================================================================

#[derive(Debug, Clone)]
enum Val {
    Int(i64),
    Seq(Vec<Val>),
    Str(String),
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn val(&mut self) -> Option<Val> {
        self.ws();
        let ch = *self.b.get(self.i)?;
        match ch {
            b'&' => {
                self.i += 1;
                self.val()
            }
            b'v' if self.b[self.i..].starts_with(b"vec![") => {
                self.i += 4;
                self.seq(b'[', b']')
            }
            b'[' => self.seq(b'[', b']'),
            b'(' => self.seq(b'(', b')'),
            b'"' => self.string(),
            b'-' | b'0'..=b'9' => self.int(),
            _ => None,
        }
    }

    fn seq(&mut self, open: u8, close: u8) -> Option<Val> {
        if self.b.get(self.i) != Some(&open) {
            return None;
        }
        self.i += 1;
        let mut items = Vec::new();
        loop {
            self.ws();
            if self.b.get(self.i) == Some(&close) {
                self.i += 1;
                return Some(Val::Seq(items));
            }
            items.push(self.val()?);
            self.ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&c) if c == close => {}
                _ => return None,
            }
        }
    }

    fn int(&mut self) -> Option<Val> {
        let start = self.i;
        if self.b.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        let text = std::str::from_utf8(&self.b[start..self.i]).ok()?;
        let v = text.parse::<i64>().ok()?;
        while self.i < self.b.len()
            && (self.b[self.i].is_ascii_alphanumeric() || self.b[self.i] == b'_')
        {
            self.i += 1;
        }
        Some(Val::Int(v))
    }

    fn string(&mut self) -> Option<Val> {
        self.i += 1;
        let mut s = String::new();
        loop {
            let ch = *self.b.get(self.i)?;
            self.i += 1;
            match ch {
                b'"' => return Some(Val::Str(s)),
                b'\\' => {
                    let esc = *self.b.get(self.i)?;
                    self.i += 1;
                    s.push(match esc {
                        b'n' => '\n',
                        b't' => '\t',
                        b'r' => '\r',
                        b'0' => '\0',
                        other => other as char,
                    });
                }
                other => s.push(other as char),
            }
        }
    }
}

fn val_int(v: &Val) -> Option<i64> {
    match v {
        Val::Int(x) => Some(*x),
        _ => None,
    }
}

fn val_ints(v: &Val) -> Option<Vec<i64>> {
    match v {
        Val::Seq(items) => items.iter().map(val_int).collect(),
        _ => None,
    }
}

fn args_to_inp(fam: Fam, args: &[Val]) -> Option<Inp> {
    match (fam, args) {
        (Fam::F01, [list]) => {
            let xs = val_ints(list)?;
            let bytes: Option<Vec<u8>> = xs.iter().map(|&x| u8::try_from(x).ok()).collect();
            Some(Inp::Bytes(bytes?))
        }
        (Fam::F02, [list, k]) => {
            let xs = val_ints(list)?;
            let k = usize::try_from(val_int(k)?).ok()?;
            Some(Inp::XsK(xs, k))
        }
        (Fam::F03, [Val::Str(s)]) => Some(Inp::Text(s.clone())),
        (Fam::F04, [Val::Seq(items)]) => {
            let mut pts = Vec::with_capacity(items.len());
            for it in items {
                match it {
                    Val::Seq(pair) if pair.len() == 2 => {
                        pts.push((val_int(&pair[0])?, val_int(&pair[1])?))
                    }
                    _ => return None,
                }
            }
            Some(Inp::Pts(pts))
        }
        _ => None,
    }
}

/// Parse `N. \`call\` == \`expected\`` lines into `(input, expected literal text)`.
fn parse_public_examples(fam: Fam, fn_name: &str, text: &str) -> Option<Vec<(Inp, String)>> {
    let mut out = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let parts: Vec<&str> = line.split('`').collect();
        if parts.len() < 4 {
            return None;
        }
        out.push((
            parse_call(fam, fn_name, parts[1].trim())?,
            parts[3].trim().to_string(),
        ));
    }
    Some(out)
}

fn parse_call(fam: Fam, fn_name: &str, call: &str) -> Option<Inp> {
    let rest = call.strip_prefix(fn_name)?;
    let mut parser = Parser {
        b: rest.as_bytes(),
        i: 0,
    };
    let Val::Seq(args) = parser.seq(b'(', b')')? else {
        return None;
    };
    args_to_inp(fam, &args)
}

/// Parse `if CALL==EXPECTED{h+=1;}` lines of a hidden test body.
fn parse_hidden_tests(fam: Fam, fn_name: &str, body: &str) -> Option<Vec<(Inp, String)>> {
    let mut out = Vec::new();
    for line in body.lines() {
        let Some(inner) = line
            .strip_prefix("if ")
            .and_then(|l| l.strip_suffix("{h+=1;}"))
        else {
            continue;
        };
        let (call, expected) = inner.split_once("==")?;
        out.push((
            parse_call(fam, fn_name, call.trim())?,
            expected.trim().to_string(),
        ));
    }
    Some(out)
}

// ===========================================================================
// Strict Astra-bar `arm_0d` kill-controls: flat role-known enumerator + factorized solver
// ===========================================================================

/// Public-only solver inputs: `(family, signature, role-ordered literals, public examples)`.
/// Reads ONLY `task.family`, `task.sig_class`, `task.fn_name`, `task.prompt_literals` and
/// `task.public_examples_text`.
type SolverCtx = (Fam, usize, [i64; 3], Vec<(Inp, String)>);

fn solver_ctx(task: &W7Task) -> Option<SolverCtx> {
    let fam = Fam::of(task.family)?;
    let sig = if task.sig_class.ends_with("sigA") {
        0
    } else if task.sig_class.ends_with("sigB") {
        1
    } else {
        return None;
    };
    let l: [i64; 3] = task.prompt_literals.as_slice().try_into().ok()?;
    let examples = parse_public_examples(fam, &task.fn_name, &task.public_examples_text)?;
    if examples.is_empty() {
        return None;
    }
    Some((fam, sig, l, examples))
}

fn matches_all(prog: &Prog, tests: &[(Inp, String)]) -> bool {
    tests
        .iter()
        .all(|(inp, exp)| eval(prog, inp).is_some_and(|o| fmt_out(&o) == *exp))
}

/// Fixed task-independent Fisher-Yates permutation keyed only by `(salt, family, signature)`.
fn fixed_shuffle<T>(items: &mut [T], salt: &str, fam: Fam, sig: usize) {
    let mut order_rng = TaskRng::from_parts(0x0A0D_5EED, salt, fam.w6(), sig);
    for i in (1..items.len()).rev() {
        let j = order_rng.usize_range(0, i);
        items.swap(i, j);
    }
}

/// Honest role-known, literal-first flat `arm_0d` enumerator.
///
/// Reads ONLY `task.family`, `task.sig_class`, `task.fn_name`, `task.prompt_literals` (bound
/// directly in role order `[Step-1/Step-3 literal, C, D]`, exactly as they appear in the spec)
/// and `task.public_examples_text` — never `struct_key`, `template_id`, `reference_code`, or the
/// hidden tests. Walks the family's full `8 xform x 12 xform2 x 8 core x 12 post = 9,216`-program
/// grid in one fixed permutation that depends only on `(family, signature)` (never on the task),
/// evaluates each candidate natively on every public example, and returns the emitted Rust source
/// of the first candidate that matches all of them within `budget` candidates (`B = 128` covers
/// `1.4%`).
pub fn arm_0d_select(task: &W7Task, budget: usize) -> Option<String> {
    let (fam, sig, l, examples) = solver_ctx(task)?;
    let mut cands: Vec<Prog> = Vec::with_capacity(N_XFORM * N_XFORM2 * N_CORE * N_POST);
    for x in 0..N_XFORM {
        for y in 0..N_XFORM2 {
            for c in 0..N_CORE {
                for p in 0..N_POST {
                    cands.push(Prog {
                        fam,
                        sig,
                        x,
                        y,
                        c,
                        p,
                        l,
                    });
                }
            }
        }
    }
    fixed_shuffle(&mut cands, "w7-arm0d-role-known-order-v3", fam, sig);
    cands
        .iter()
        .take(budget)
        .find(|prog| matches_all(prog, &examples))
        .map(|prog| emit_code(prog, &task.fn_name))
}

/// Honest public-only white-box factorized `arm_0d` solver.
///
/// Phase 1 (charged `12` budget units, one per finalizer): identify `post_id` by rendering each of
/// the `12` role-bound `Step 4` bullets and matching it against the public `task.spec_bullets`
/// (the solver never parses Steps 1-3). Phase 2: walk the `8 xform x 12 xform2 x 8 core = 768`
/// inner programs (with the identified finalizer) in one fixed permutation that depends only on
/// `(family, signature)`, evaluating each natively on the public examples, with the remaining
/// `budget - 12` candidates (`B = 128` covers `116 / 768 = 15.1%` of the inner space). Reads the
/// same public fields as [`arm_0d_select`] plus `task.spec_bullets` — never `struct_key`,
/// `template_id`, `reference_code`, or the hidden tests.
/// Unified public-example-consistency factorized `arm_0d` solver (identical to `families_b`):
/// Uses ONLY `(family, sig_class, prompt_literals, public examples)` — ZERO `spec_bullets` text
/// matching, ZERO `struct_key`, ZERO `reference_code`. Charges `N_POST = 12` budget units to
/// testing all `12` finalizers jointly per inner candidate, walking the first `budget - 12`
/// (`116 / 768 = 15.1%`) inner `(xform1, xform2, core)` programs in a fixed `(family, sig)` order
/// and returning the first `(inner, post)` pair matching all `6` public examples.
pub fn arm_0d_fact_select(task: &W7Task, budget: usize) -> Option<String> {
    let (fam, sig, l, examples) = solver_ctx(task)?;
    let inner_budget = budget.checked_sub(N_POST)?;
    let mut inner: Vec<(usize, usize, usize)> = Vec::with_capacity(N_XFORM * N_XFORM2 * N_CORE);
    for x in 0..N_XFORM {
        for y in 0..N_XFORM2 {
            for c in 0..N_CORE {
                inner.push((x, y, c));
            }
        }
    }
    fixed_shuffle(&mut inner, "w7-arm0d-factorized-inner-order-v3", fam, sig);
    for &(x, y, c) in inner.iter().take(inner_budget) {
        for p in 0..N_POST {
            let prog = Prog { fam, sig, x, y, c, p, l };
            if matches_all(&prog, &examples) {
                return Some(emit_code(&prog, &task.fn_name));
            }
        }
    }
    None
}

/// Diagnostic (CPU QA only, never used for selection): how many of the `9,216` role-bound
/// programs of the task's family/signature reproduce all public examples (and, with
/// `include_hidden`, all hidden tests too). `1` means the examples pin the program down uniquely.
pub fn w7a_consistent_program_count(task: &W7Task, include_hidden: bool) -> Option<usize> {
    let fam = Fam::of(task.family)?;
    let sig = usize::from(task.sig_class.ends_with("sigB"));
    let l: [i64; 3] = task.prompt_literals.as_slice().try_into().ok()?;
    let mut tests = parse_public_examples(fam, &task.fn_name, &task.public_examples_text)?;
    if include_hidden {
        tests.extend(parse_hidden_tests(
            fam,
            &task.fn_name,
            &task.hidden_test_body,
        )?);
    }
    let mut n = 0usize;
    for x in 0..N_XFORM {
        for y in 0..N_XFORM2 {
            for c in 0..N_CORE {
                for p in 0..N_POST {
                    let prog = Prog {
                        fam,
                        sig,
                        x,
                        y,
                        c,
                        p,
                        l,
                    };
                    if matches_all(&prog, &tests) {
                        n += 1;
                    }
                }
            }
        }
    }
    Some(n)
}

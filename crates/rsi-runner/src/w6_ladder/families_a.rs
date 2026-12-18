#![forbid(unsafe_code)]

//! Procedural short-output Rust systems families `F01..F04` for Sprint 22 Wave `W6` (`RustLadder-8`).
//! Guarantees: <=2 signatures/family, ref <= 120 Qwen3 tokens, prompt <= 368 tokens, unique task
//! numeric parameters defeating `arm_0c` NN-splice, distinct template prose (<0.55 Jaccard),
//! monotonic preset complexity (`preset 1 < preset 0 < preset 2`), and 100% public-passing /
//! hidden-failing semantic mutants.

use crate::w6_ladder::families::{TaskRng, W6Task};
use crate::w6_ladder::spec::{W6Family, W6KnobPreset, W6KnobTuple, W6Split};

fn fmt_u8_slice(v: &[u8]) -> String {
    format!("&[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
}

fn fmt_i64_slice(v: &[i64]) -> String {
    format!("&[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
}

fn fmt_i64_pairs(v: &[(i64, i64)]) -> String {
    format!(
        "&[{}]",
        v.iter().map(|(a, b)| format!("({a},{b})")).collect::<Vec<_>>().join(",")
    )
}

fn fmt_u64_pairs(v: &[(u64, u64)]) -> String {
    format!(
        "&[{}]",
        v.iter().map(|(a, b)| format!("({a},{b})")).collect::<Vec<_>>().join(",")
    )
}

fn fmt_opt_u64(v: Option<u64>) -> String {
    match v {
        Some(x) => format!("Some({x}u64)"),
        None => "None".to_string(),
    }
}

fn fmt_vec_u8(v: &[u8]) -> String {
    format!("vec![{}]", v.iter().map(|x| format!("{x}u8")).collect::<Vec<_>>().join(","))
}

fn fmt_vec_i64(v: &[i64]) -> String {
    format!("vec![{}]", v.iter().map(|x| format!("{x}i64")).collect::<Vec<_>>().join(","))
}

fn fmt_vec_bool(v: &[bool]) -> String {
    format!("vec![{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
}

fn fmt_vec_i64_pairs(v: &[(i64, i64)]) -> String {
    format!(
        "vec![{}]",
        v.iter().map(|(a, b)| format!("({a}i64,{b}i64)")).collect::<Vec<_>>().join(",")
    )
}

fn build_pub_test_body(calls: &[(String, String)]) -> String {
    let mut s = String::from("let mut p=0;\n");
    for (idx, (c, e)) in calls.iter().enumerate() {
        s.push_str(&format!(
            "{{let g={c};let x={e};if g==x{{p+=1;}}else{{println!(\"PUB_FAIL_DIAG:{idx}:{{:?}}:{{:?}}\",x,g);}}}}\n"
        ));
    }
    s.push_str("p");
    s
}

fn build_hid_test_body(calls: &[(String, String)]) -> String {
    let mut s = String::from("let mut h=0;\n");
    for (c, e) in calls {
        s.push_str(&format!("if {c}=={e}{{h+=1;}}\n"));
    }
    s.push_str("h");
    s
}

fn encode_uleb(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            out.push(b | 0x80);
        } else {
            out.push(b);
            break;
        }
    }
    out
}

// ===========================================================================
// F01: Varint / ZigZag / Bitpack (ref <= 115 tokens)
// ===========================================================================

#[derive(Clone, Copy)]
struct F01AParams {
    sum_stream: bool,
    max_bytes: usize,
    reject_noncanon_zero: bool,
    bias: u64,
    val_cap: Option<u64>,
    max_items: Option<usize>,
}

fn eval_f01_a(data: &[u8], p: F01AParams) -> Option<u64> {
    if data.is_empty() {
        return None;
    }
    let (mut i, mut tot, mut cnt) = (0usize, p.bias, 0usize);
    while i < data.len() {
        let (mut v, mut sh, mut u, mut ok) = (0u64, 0u32, 0usize, false);
        while i < data.len() {
            let b = data[i];
            i += 1;
            u += 1;
            if u > p.max_bytes || (p.reject_noncanon_zero && u > 1 && b == 0) {
                return None;
            }
            v = v.checked_add(((b & 0x7f) as u64).checked_shl(sh)?)?;
            if b & 0x80 == 0 {
                ok = true;
                break;
            }
            sh += 7;
        }
        if !ok || p.val_cap.is_some_and(|c| v > c) {
            return None;
        }
        cnt += 1;
        if p.max_items.is_some_and(|m| cnt > m) {
            return None;
        }
        tot = tot.checked_add(v)?;
        if !p.sum_stream {
            return (i == data.len()).then_some(tot);
        }
    }
    Some(tot)
}

fn emit_f01_a(fn_name: &str, p: F01AParams) -> String {
    let nz = if p.reject_noncanon_zero { "||(u>1&&b==0)" } else { "" };
    let cap = p.val_cap.map(|c| format!("||v>{c}")).unwrap_or_default();
    let mc = p.max_items.map(|m| format!("if cnt>{m}{{return None;}}")).unwrap_or_default();
    let end = if p.sum_stream {
        "tot=tot.checked_add(v)?;}Some(tot)}"
    } else {
        "tot=tot.checked_add(v)?;return(i==d.len()).then_some(tot);}None}"
    };
    format!(
        "pub fn {fn_name}(d:&[u8])->Option<u64>{{if d.is_empty(){{return None;}}let(mut i,mut tot,mut cnt)=(0,{}u64,0);while i<d.len(){{let(mut v,mut sh,mut u,mut ok)=(0u64,0u32,0,false);while i<d.len(){{let b=d[i];i+=1;u+=1;if u>{}{nz}{{return None;}}v=v.checked_add(((b&0x7f)as u64).checked_shl(sh)?)?;if b&0x80==0{{ok=true;break;}}sh+=7;}}if !ok{cap}{{return None;}}cnt+=1;{mc}{end}",
        p.bias, p.max_bytes
    )
}

#[derive(Clone, Copy)]
struct F01BParams {
    delta_mode: bool,
    clamp_neg: bool,
    offset: i64,
    cap_hi: Option<i64>,
    sentinel: Option<u8>,
}

fn eval_f01_b(vals: &[i64], p: F01BParams) -> Vec<u8> {
    let (mut out, mut prev) = (Vec::new(), 0i64);
    for &r in vals {
        let mut x = if p.clamp_neg && r < 0 { 0 } else { r };
        if let Some(h) = p.cap_hi {
            x = x.clamp(-h, h);
        }
        let d = if p.delta_mode {
            let t = x.saturating_sub(prev);
            prev = x;
            t
        } else {
            x
        };
        let v = d.saturating_add(p.offset);
        let mut z = ((v << 1) ^ (v >> 63)) as u64;
        loop {
            let b = (z & 0x7f) as u8;
            z >>= 7;
            if z != 0 {
                out.push(b | 0x80);
            } else {
                out.push(b);
                break;
            }
        }
    }
    if let Some(s) = p.sentinel {
        if !vals.is_empty() {
            out.push(s);
        }
    }
    out
}

fn emit_f01_b(fn_name: &str, p: F01BParams) -> String {
    let cl = if p.clamp_neg { "if r<0{0}else{r}" } else { "r" };
    let cap = p.cap_hi.map(|h| format!("x=x.clamp(-{h},{h});")).unwrap_or_default();
    let dm = if p.delta_mode {
        "let d=x.saturating_sub(prev);prev=x;"
    } else {
        "let d=x;"
    };
    let sent = p
        .sentinel
        .map(|s| format!("if !vals.is_empty(){{out.push({s});}}"))
        .unwrap_or_default();
    format!(
        "pub fn {fn_name}(vals:&[i64])->Vec<u8>{{let(mut out,mut prev)=(Vec::new(),0i64);for &r in vals{{let mut x={cl};{cap}{dm}let v=d.saturating_add({});let mut z=((v<<1)^(v>>63))as u64;loop{{let b=(z&0x7f)as u8;z>>=7;if z!=0{{out.push(b|0x80);}}else{{out.push(b);break;}}}}}}{sent}out}}",
        p.offset
    )
}

pub fn gen_f01(
    preset: &W6KnobPreset,
    split: W6Split,
    knob: W6KnobTuple,
    slot_idx: usize,
    rng: &mut TaskRng,
) -> W6Task {
    let use_b = (slot_idx % 2) == 1;
    let id = format!("w6_f01_{}_{}_p{}_{:03}", split.as_str().to_lowercase(), knob.label(), preset.index, slot_idx);
    let fn_name = format!("f01_op_{:03}", slot_idx);

    if !use_b {
        let sum_stream = knob.state_depth == 2;
        let max_bytes = if knob.mixed_int_widths { 4 } else { 5 };
        let reject_noncanon_zero = knob.edge_rule_count >= 2;
        let bias = rng.u64_range(1, 29);
        let cap_v = rng.u64_range(180, (preset.max_operand_scale.max(260)) as u64);
        let val_cap = (preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3).then_some(cap_v);
        let max_items = (preset.extra_boundary_guards >= 2 && sum_stream).then(|| rng.usize_range(3, 5));
        let p = F01AParams {
            sum_stream,
            max_bytes,
            reject_noncanon_zero,
            bias,
            val_cap,
            max_items,
        };
        let template_id = if sum_stream { "F01_A2_varint_sum" } else { "F01_A1_varint_one" }.to_string();
        let signature = format!("pub fn {fn_name}(d: &[u8]) -> Option<u64>");
        let mut spec = if sum_stream {
            format!("Unpack all contiguous unsigned 7-bit LEB128 numbers in `d`, returning `Some({bias} + sum)` via checked `u64` math. Yield `None` on empty buffer, unterminated high-bit byte, or >{max_bytes} bytes per integer.")
        } else {
            format!("Parse a single complete unsigned 7-bit LEB128 integer consuming all of `d`, returning `Some({bias} + val)`. Reject empty slices, trailing bytes, truncated continuation bits, or >{max_bytes} bytes.")
        };
        if reject_noncanon_zero {
            spec.push_str(" Reject overlong encodings whose final byte is `0x00`.");
        }
        if let Some(c) = val_cap {
            spec.push_str(&format!(" Reject any decoded integer >{c}."));
        }
        if let Some(m) = max_items {
            spec.push_str(&format!(" Reject streams with >{m} integers."));
        }

        let pub_in: Vec<Vec<u8>> = (0..3)
            .map(|_| {
                let mut b = encode_uleb(rng.u64_range(2, 95));
                if sum_stream {
                    b.extend(encode_uleb(rng.u64_range(2, 95)));
                }
                b
            })
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|x| (format!("{fn_name}({})", fmt_u8_slice(x)), fmt_opt_u64(eval_f01_a(x, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<Vec<u8>> = vec![
            vec![],
            vec![0],
            vec![0x80],
            vec![0x81, 0x00],
            vec![0x80, 0x80, 0x80, 0x80, 0x80, 0x01],
            vec![0x80, 0x80, 0x80, 0x80, 0x01],
            encode_uleb(cap_v + 1),
            encode_uleb(cap_v),
            vec![4, 9],
            vec![1, 2, 3, 4, 5, 6, 7],
        ];
        while hid_in.len() < 20 {
            let mut b = encode_uleb(rng.u64_range(0, cap_v.min(400)));
            if sum_stream && rng.bool_coin() {
                b.extend(encode_uleb(rng.u64_range(1, 120)));
            }
            hid_in.push(b);
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|x| (format!("{fn_name}({})", fmt_u8_slice(x)), fmt_opt_u64(eval_f01_a(x, p))))
            .collect();

        let m1 = emit_f01_a(&fn_name, p).replace("if d.is_empty(){return None;}", "if d.is_empty(){return Some(0);}");
        let mut p2 = p;
        if p.val_cap.is_some() {
            p2.val_cap = None;
        } else if p.reject_noncanon_zero {
            p2.reject_noncanon_zero = false;
        } else {
            p2.max_bytes += 2;
        }
        let m2 = emit_f01_a(&fn_name, p2);

        let mut lookup = format!("pub fn {fn_name}(d:&[u8])->Option<u64>{{match d{{");
        for x in &pub_in {
            lookup.push_str(&format!("{:?}=>{},", x.as_slice(), fmt_opt_u64(eval_f01_a(x, p))));
        }
        lookup.push_str("_=>None}}");
        let mut lits = vec![bias as i64, max_bytes as i64];
        if let Some(c) = val_cap {
            lits.push(c as i64);
        }
        W6Task {
            id,
            split,
            family: W6Family::F01,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F01_sigA_opt_u64".to_string(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f01_a(&fn_name, p),
            mutants: vec![("m1_empty".into(), m1), ("m2_guard".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "None".into(),
            public_lookup_body: lookup,
            prompt_literals: lits,
        }
    } else {
        let delta_mode = knob.state_depth == 2;
        let clamp_neg = knob.edge_rule_count >= 2;
        let offset = rng.i64_range(1, 27);
        let cap_hi = (preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3)
            .then(|| rng.i64_range(40, preset.max_operand_scale.max(80)));
        let sentinel = (preset.extra_boundary_guards >= 2).then_some(if knob.mixed_int_widths { 0xFF } else { 0x00 });
        let p = F01BParams {
            delta_mode,
            clamp_neg,
            offset,
            cap_hi,
            sentinel,
        };
        let template_id = if delta_mode { "F01_B2_delta_enc" } else { "F01_B1_zigzag_enc" }.to_string();
        let signature = format!("pub fn {fn_name}(vals: &[i64]) -> Vec<u8>");
        let mut spec = if delta_mode {
            format!("Compute saturating differences `x - prev` (initial `prev=0`), shift each by `+{offset}` (`saturating_add`), ZigZag-map `((v<<1)^(v>>63)) as u64`, and serialize via 7-bit LEB128.")
        } else {
            format!("Add `{offset}` (`saturating_add`) to every signed element of `vals`, apply ZigZag `((v<<1)^(v>>63)) as u64`, and emit unsigned 7-bit LEB128 bytes.")
        };
        if clamp_neg {
            spec.push_str(" Replace negative inputs `<0` with `0` first.");
        }
        if let Some(h) = cap_hi {
            spec.push_str(&format!(" Clamp each value into `[-{h},{h}]` before diff/offset."));
        }
        if let Some(s) = sentinel {
            spec.push_str(&format!(" Append sentinel `{s}u8` if `vals` is non-empty."));
        }

        let safe = cap_hi.unwrap_or(50).min(45);
        let pub_in: Vec<Vec<i64>> = (0..3)
            .map(|_| vec![rng.i64_range(1, safe), rng.i64_range(1, safe)])
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|x| (format!("{fn_name}({})", fmt_i64_slice(x)), fmt_vec_u8(&eval_f01_b(x, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<Vec<i64>> = vec![
            vec![],
            vec![0],
            vec![-3],
            vec![-10, 12, -5],
            vec![cap_hi.unwrap_or(100) + 40, -(cap_hi.unwrap_or(100) + 40)],
            vec![50, 50],
        ];
        while hid_in.len() < 20 {
            let n = rng.usize_range(1, 4);
            hid_in.push((0..n).map(|_| rng.i64_range(-200, 200)).collect());
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|x| (format!("{fn_name}({})", fmt_i64_slice(x)), fmt_vec_u8(&eval_f01_b(x, p))))
            .collect();

        let mut p1 = p;
        p1.clamp_neg = !p.clamp_neg;
        let m1 = emit_f01_b(&fn_name, p1);
        let m2 = if p.cap_hi.is_some() {
            let mut p2 = p;
            p2.cap_hi = None;
            emit_f01_b(&fn_name, p2)
        } else {
            emit_f01_b(&fn_name, p).replace(
                "let(mut out,mut prev)=(Vec::new(),0i64);",
                "if vals.is_empty(){return vec![1];}let(mut out,mut prev)=(Vec::new(),0i64);",
            )
        };

        let mut lookup = format!("pub fn {fn_name}(vals:&[i64])->Vec<u8>{{match vals{{");
        for x in &pub_in {
            lookup.push_str(&format!("{:?}=>{},", x.as_slice(), fmt_vec_u8(&eval_f01_b(x, p))));
        }
        lookup.push_str("_=>Vec::new()}}");
        let mut lits = vec![offset];
        if let Some(h) = cap_hi {
            lits.push(h);
        }
        W6Task {
            id,
            split,
            family: W6Family::F01,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F01_sigB_vec_u8".to_string(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f01_b(&fn_name, p),
            mutants: vec![("m1_neg".into(), m1), ("m2_bound".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "Vec::new()".into(),
            public_lookup_body: lookup,
            prompt_literals: lits,
        }
    }
}

pub fn arm_0d_f01(task: &W6Task, budget: usize) -> Option<String> {
    let mut tried = 0usize;
    let l0 = task.prompt_literals.first().copied().unwrap_or(0);
    if task.sig_class == "F01_sigA_opt_u64" {
        for sum_stream in [false, true] {
            for max_bytes in [5usize, 4] {
                for reject_noncanon_zero in [false, true] {
                    if tried >= budget {
                        return None;
                    }
                    tried += 1;
                    let p = F01AParams {
                        sum_stream,
                        max_bytes,
                        reject_noncanon_zero,
                        bias: l0.max(0) as u64,
                        val_cap: None,
                        max_items: None,
                    };
                    if matches_pub_u8_opt(task, |b| eval_f01_a(b, p)) {
                        return Some(emit_f01_a(&task.fn_name, p));
                    }
                }
            }
        }
    } else {
        for delta_mode in [false, true] {
            for clamp_neg in [false, true] {
                for sentinel in [None, Some(0u8), Some(0xFFu8)] {
                    if tried >= budget {
                        return None;
                    }
                    tried += 1;
                    let p = F01BParams {
                        delta_mode,
                        clamp_neg,
                        offset: l0,
                        cap_hi: None,
                        sentinel,
                    };
                    if matches_pub_i64_vecu8(task, |v| eval_f01_b(v, p)) {
                        return Some(emit_f01_b(&task.fn_name, p));
                    }
                }
            }
        }
    }
    None
}

// ===========================================================================
// F02: Interval / Range Algebra (ref <= 115 tokens)
// ===========================================================================

#[derive(Clone, Copy)]
struct F02AParams {
    gap_mode: bool,
    closed: bool,
    swap_inv: bool,
    scale_mul: i64,
    min_len: i64,
    clip: Option<i64>,
}

fn eval_f02_a(spans: &[(i64, i64)], p: F02AParams) -> i64 {
    let mut c = Vec::new();
    for &(mut a, mut b) in spans {
        if a > b {
            if p.swap_inv {
                std::mem::swap(&mut a, &mut b);
            } else {
                continue;
            }
        }
        if let Some(cl) = p.clip {
            a = a.clamp(-cl, cl);
            b = b.clamp(-cl, cl);
        }
        let len = if p.closed { b - a + 1 } else { b - a };
        if len < p.min_len {
            continue;
        }
        c.push((a, b));
    }
    if c.is_empty() {
        return 0;
    }
    c.sort_unstable();
    let adj = i64::from(p.closed);
    let mut m = vec![c[0]];
    for (a, b) in c.into_iter().skip(1) {
        let l = m.last_mut().unwrap();
        if a <= l.1 + adj {
            l.1 = l.1.max(b);
        } else {
            m.push((a, b));
        }
    }
    let raw: i64 = if p.gap_mode {
        m.windows(2).map(|w| (w[1].0 - w[0].1 - adj).max(0)).sum()
    } else {
        m.iter().map(|&(a, b)| b - a + adj).sum()
    };
    raw.saturating_mul(p.scale_mul)
}

fn emit_f02_a(fn_name: &str, p: F02AParams) -> String {
    let inv = if p.swap_inv {
        "if a>b{std::mem::swap(&mut a,&mut b);}"
    } else {
        "if a>b{continue;}"
    };
    let cl = p.clip.map(|k| format!("a=a.clamp(-{k},{k});b=b.clamp(-{k},{k});")).unwrap_or_default();
    let adj = i64::from(p.closed);
    let ml = if p.min_len > 1 {
        format!("if b-a+{adj}<{}{{continue;}}", p.min_len)
    } else {
        String::new()
    };
    let tail = if p.gap_mode {
        format!("m.windows(2).map(|w|(w[1].0-w[0].1-{adj}).max(0)).sum::<i64>().saturating_mul({})", p.scale_mul)
    } else {
        format!("m.iter().map(|&(a,b)|b-a+{adj}).sum::<i64>().saturating_mul({})", p.scale_mul)
    };
    format!(
        "pub fn {fn_name}(s:&[(i64,i64)])->i64{{let mut c=Vec::new();for &(mut a,mut b) in s{{{inv}{cl}{ml}c.push((a,b));}}if c.is_empty(){{return 0;}}c.sort_unstable();let mut m=vec![c[0]];for(a,b)in c.into_iter().skip(1){{let l=m.last_mut().unwrap();if a<=l.1+{adj}{{l.1=l.1.max(b);}}else{{m.push((a,b));}}}}{tail}}}"
    )
}

#[derive(Clone, Copy)]
struct F02BParams {
    complement: bool,
    swap_inv: bool,
    shift: i64,
    min_w: i64,
    max_out: Option<usize>,
}

fn eval_f02_b(spans: &[(i64, i64)], lo: i64, hi: i64, p: F02BParams) -> Vec<(i64, i64)> {
    if lo >= hi {
        return Vec::new();
    }
    let mut c = Vec::new();
    for &(mut a, mut b) in spans {
        if a > b {
            if p.swap_inv {
                std::mem::swap(&mut a, &mut b);
            } else {
                continue;
            }
        }
        a = a.max(lo);
        b = b.min(hi);
        if b > a {
            c.push((a, b));
        }
    }
    c.sort_unstable();
    let mut m: Vec<(i64, i64)> = Vec::new();
    for (a, b) in c {
        if let Some(l) = m.last_mut() {
            if a <= l.1 {
                l.1 = l.1.max(b);
                continue;
            }
        }
        m.push((a, b));
    }
    let mut out = if p.complement {
        let (mut g, mut cur) = (Vec::new(), lo);
        for (a, b) in m {
            if a > cur {
                g.push((cur, a));
            }
            cur = cur.max(b);
        }
        if cur < hi {
            g.push((cur, hi));
        }
        g
    } else {
        m
    };
    if p.min_w > 1 {
        out.retain(|&(a, b)| b - a >= p.min_w);
    }
    if let Some(mo) = p.max_out {
        out.truncate(mo);
    }
    out.into_iter().map(|(a, b)| (a + p.shift, b + p.shift)).collect()
}

fn emit_f02_b(fn_name: &str, p: F02BParams) -> String {
    let inv = if p.swap_inv {
        "if a>b{std::mem::swap(&mut a,&mut b);}"
    } else {
        "if a>b{continue;}"
    };
    let body = if p.complement {
        "let(mut o,mut u)=(Vec::new(),lo);for(a,b)in m{if a>u{o.push((u,a));}u=u.max(b);}if u<hi{o.push((u,hi));}"
    } else {
        "let mut o=m;"
    };
    let mw = if p.min_w > 1 {
        format!("o.retain(|&(a,b)|b-a>={});", p.min_w)
    } else {
        String::new()
    };
    let mo = p.max_out.map(|k| format!("o.truncate({k});")).unwrap_or_default();
    format!(
        "pub fn {fn_name}(s:&[(i64,i64)],lo:i64,hi:i64)->Vec<(i64,i64)>{{if lo>=hi{{return vec![];}}let mut c=Vec::new();for &(mut a,mut b)in s{{{inv}a=a.max(lo);b=b.min(hi);if b>a{{c.push((a,b));}}}}c.sort_unstable();let mut m:Vec<(i64,i64)>=vec![];for(a,b)in c{{if let Some(l)=m.last_mut(){{if a<=l.1{{l.1=l.1.max(b);continue;}}}}m.push((a,b));}}{body}{mw}{mo}o.into_iter().map(|(a,b)|(a+{},b+{})).collect()}}",
        p.shift, p.shift
    )
}

pub fn gen_f02(
    preset: &W6KnobPreset,
    split: W6Split,
    knob: W6KnobTuple,
    slot_idx: usize,
    rng: &mut TaskRng,
) -> W6Task {
    let use_b = (slot_idx % 2) == 1;
    let id = format!("w6_f02_{}_{}_p{}_{:03}", split.as_str().to_lowercase(), knob.label(), preset.index, slot_idx);
    let fn_name = format!("f02_op_{:03}", slot_idx);

    if !use_b {
        let gap_mode = knob.state_depth == 2;
        let closed = knob.mixed_int_widths;
        let swap_inv = knob.edge_rule_count >= 2;
        let scale_mul = rng.i64_range(2, 11);
        let min_len = if preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3 {
            rng.i64_range(2, 4)
        } else {
            1
        };
        let clip = (preset.extra_boundary_guards >= 2).then(|| rng.i64_range(40, preset.max_operand_scale.min(400).max(50)));
        let p = F02AParams {
            gap_mode,
            closed,
            swap_inv,
            scale_mul,
            min_len,
            clip,
        };
        let template_id = if gap_mode { "F02_A2_inter_gap" } else { "F02_A1_cover_sum" }.to_string();
        let signature = format!("pub fn {fn_name}(s: &[(i64, i64)]) -> i64");
        let adj_txt = if closed { "inclusive `[a,b]`" } else { "half-open `[a,b)`" };
        let mut spec = if gap_mode {
            format!("Merge {adj_txt} ranges in `s`, sum uncovered gaps strictly between adjacent merged ranges, and multiply (`saturating_mul`) by `{scale_mul}`.")
        } else {
            format!("Union all {adj_txt} intervals from `s`, total their combined span length, and scale by `{scale_mul}` (`saturating_mul`).")
        };
        spec.push_str(if swap_inv { " Swap inverted `(a>b)`." } else { " Drop inverted `(a>b)`." });
        if let Some(cl) = clip {
            spec.push_str(&format!(" Clamp endpoints to `[-{cl},{cl}]`."));
        }
        if min_len > 1 {
            spec.push_str(&format!(" Drop inputs with length `<{min_len}` before union."));
        }

        let pub_in: Vec<Vec<(i64, i64)>> = (0..3)
            .map(|_| {
                let a = rng.i64_range(0, 8);
                let b = a + min_len + rng.i64_range(1, 5);
                let c = b + rng.i64_range(3, 6);
                let d = c + min_len + rng.i64_range(1, 5);
                vec![(a, b), (c, d)]
            })
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|x| (format!("{fn_name}({})", fmt_i64_pairs(x)), format!("{}i64", eval_f02_a(x, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<Vec<(i64, i64)>> = vec![
            vec![],
            vec![(12, 2), (20, 26)],
            vec![(0, 1), (10, 15), (20, 25)], // hits min_len in BOTH cover and gap!
            vec![(10, 15), (17, 17), (20, 25)], // hits min_len=2..4 in gap mode!
            vec![(-200, -150), (150, 200)],
            vec![(5, 8), (9, 14)],
        ];
        while hid_in.len() < 20 {
            let n = rng.usize_range(2, 5);
            hid_in.push((0..n).map(|_| (rng.i64_range(-60, 60), rng.i64_range(-60, 60))).collect());
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|x| (format!("{fn_name}({})", fmt_i64_pairs(x)), format!("{}i64", eval_f02_a(x, p))))
            .collect();

        let mut p1 = p;
        p1.swap_inv = !p.swap_inv;
        let m1 = emit_f02_a(&fn_name, p1);
        let m2 = if let Some(_) = p.clip {
            let mut p2 = p;
            p2.clip = None;
            emit_f02_a(&fn_name, p2)
        } else if p.min_len > 1 && hid_in.iter().any(|x| {
            let mut p2 = p;
            p2.min_len = 0;
            eval_f02_a(x, p2) != eval_f02_a(x, p)
        }) {
            let mut p2 = p;
            p2.min_len = 0;
            emit_f02_a(&fn_name, p2)
        } else {
            emit_f02_a(&fn_name, p).replace("if c.is_empty(){return 0;}", "if c.is_empty(){return -1;}")
        };

        let mut lookup = format!("pub fn {fn_name}(s:&[(i64,i64)])->i64{{match s{{");
        for x in &pub_in {
            lookup.push_str(&format!("{:?}=>{}i64,", x.as_slice(), eval_f02_a(x, p)));
        }
        lookup.push_str("_=>0i64}}");
        W6Task {
            id,
            split,
            family: W6Family::F02,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F02_sigA_i64".into(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f02_a(&fn_name, p),
            mutants: vec![("m1_inv".into(), m1), ("m2_guard".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "0i64".into(),
            public_lookup_body: lookup,
            prompt_literals: vec![scale_mul, min_len],
        }
    } else {
        let complement = knob.state_depth == 2;
        let swap_inv = knob.edge_rule_count >= 2;
        let shift = rng.i64_range(-12, 12);
        let shift = if shift == 0 { 3 } else { shift };
        let min_w = if preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3 {
            rng.i64_range(2, 4)
        } else {
            1
        };
        let max_out = (preset.extra_boundary_guards >= 2).then(|| rng.usize_range(2, 3));
        let p = F02BParams {
            complement,
            swap_inv,
            shift,
            min_w,
            max_out,
        };
        let template_id = if complement { "F02_B2_holes_win" } else { "F02_B1_clip_win" }.to_string();
        let signature = format!("pub fn {fn_name}(s: &[(i64, i64)], lo: i64, hi: i64) -> Vec<(i64, i64)>");
        let mut spec = if complement {
            format!("Subtract merged half-open `[a,b)` intervals `s` from window `[lo,hi)`, returning uncovered gaps translated by `+{shift}` (empty if `lo>=hi`).")
        } else {
            format!("Clip half-open `[a,b)` segments `s` into `[lo,hi)`, coalesce overlaps, and shift each resulting endpoint by `+{shift}` (empty if `lo>=hi`).")
        };
        spec.push_str(if swap_inv { " Swap `(a>b)`." } else { " Drop `(a>b)`." });
        if min_w > 1 {
            spec.push_str(&format!(" Keep only intervals of width `>={min_w}`."));
        }
        if let Some(mo) = max_out {
            spec.push_str(&format!(" Truncate to `{mo}` items."));
        }

        let pub_in: Vec<(Vec<(i64, i64)>, i64, i64)> = (0..3)
            .map(|_| {
                let lo = rng.i64_range(0, 4);
                let hi = lo + 25;
                let a = lo + 6;
                let b = a + min_w + 4;
                (vec![(a, b)], lo, hi)
            })
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|(sp, lo, hi)| (format!("{fn_name}({},{lo},{hi})", fmt_i64_pairs(sp)), fmt_vec_i64_pairs(&eval_f02_b(sp, *lo, *hi, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<(Vec<(i64, i64)>, i64, i64)> = vec![
            (vec![(0, 10)], 10, 5),
            (vec![], 0, 10),
            (vec![(14, 4)], 0, 20),
            (vec![(0, 1), (2, 3), (4, 5), (6, 7), (10, 11)], 0, 20),
            (vec![(1, 2), (4, 9), (12, 13)], 0, 15),
        ];
        while hid_in.len() < 20 {
            let lo = rng.i64_range(-10, 5);
            let hi = lo + rng.i64_range(8, 30);
            let n = rng.usize_range(1, 5);
            let sp = (0..n).map(|_| (rng.i64_range(lo - 4, hi + 4), rng.i64_range(lo - 4, hi + 4))).collect();
            hid_in.push((sp, lo, hi));
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|(sp, lo, hi)| (format!("{fn_name}({},{lo},{hi})", fmt_i64_pairs(sp)), fmt_vec_i64_pairs(&eval_f02_b(sp, *lo, *hi, p))))
            .collect();

        let mut p1 = p;
        p1.swap_inv = !p.swap_inv;
        let m1 = emit_f02_b(&fn_name, p1);
        let m2 = if p.min_w > 1 && hid_in.iter().any(|(sp, lo, hi)| {
            let mut p2 = p;
            p2.min_w = 1;
            eval_f02_b(sp, *lo, *hi, p2) != eval_f02_b(sp, *lo, *hi, p)
        }) {
            let mut p2 = p;
            p2.min_w = 1;
            emit_f02_b(&fn_name, p2)
        } else {
            emit_f02_b(&fn_name, p).replace("if lo>=hi{return Vec::new();}", "if lo>hi+100{return Vec::new();}")
        };

        let mut lookup = format!("pub fn {fn_name}(s:&[(i64,i64)],lo:i64,hi:i64)->Vec<(i64,i64)>{{match(s,lo,hi){{");
        for (sp, lo, hi) in &pub_in {
            lookup.push_str(&format!("({:?},{lo},{hi})=>{},", sp.as_slice(), fmt_vec_i64_pairs(&eval_f02_b(sp, *lo, *hi, p))));
        }
        lookup.push_str("_=>vec![]}}");
        W6Task {
            id,
            split,
            family: W6Family::F02,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F02_sigB_vec_pair".into(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f02_b(&fn_name, p),
            mutants: vec![("m1_inv".into(), m1), ("m2_guard".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "Vec::new()".into(),
            public_lookup_body: lookup,
            prompt_literals: vec![shift, min_w],
        }
    }
}

pub fn arm_0d_f02(task: &W6Task, budget: usize) -> Option<String> {
    let mut tried = 0usize;
    let l0 = task.prompt_literals.first().copied().unwrap_or(1);
    if task.sig_class == "F02_sigA_i64" {
        for gap_mode in [false, true] {
            for closed in [false, true] {
                for swap_inv in [false, true] {
                    if tried >= budget {
                        return None;
                    }
                    tried += 1;
                    let p = F02AParams {
                        gap_mode,
                        closed,
                        swap_inv,
                        scale_mul: l0.max(1),
                        min_len: 1,
                        clip: None,
                    };
                    if matches_pub_f02_a(task, p) {
                        return Some(emit_f02_a(&task.fn_name, p));
                    }
                }
            }
        }
    } else {
        for complement in [false, true] {
            for swap_inv in [false, true] {
                if tried >= budget {
                    return None;
                }
                tried += 1;
                let p = F02BParams {
                    complement,
                    swap_inv,
                    shift: l0,
                    min_w: 1,
                    max_out: None,
                };
                if matches_pub_f02_b(task, p) {
                    return Some(emit_f02_b(&task.fn_name, p));
                }
            }
        }
    }
    None
}

// ===========================================================================
// F03: Rate-Limit & Sliding-Window Counters (ref <= 118 tokens)
// ===========================================================================

#[derive(Clone, Copy)]
struct F03Params {
    window: bool,
    sum_cost: bool,
    reject_ooo: bool,
    reject_zero: bool,
    half_init: bool,
    overhead: u64,
    max_cost: Option<u64>,
}

fn eval_f03_vec(ev: &[(u64, u64)], cap: u64, rate: u64, p: F03Params) -> Vec<bool> {
    let mut out = Vec::with_capacity(ev.len());
    if p.window {
        let (mut w, mut lt, mut seen) = (Vec::<(u64, u64)>::new(), 0u64, false);
        for &(t, c) in ev {
            if (seen && t < lt && p.reject_ooo)
                || (p.reject_zero && c == 0)
                || p.max_cost.is_some_and(|m| c > m)
            {
                out.push(false);
                continue;
            }
            let ct = if seen { t.max(lt) } else { t };
            lt = ct;
            seen = true;
            if rate == 0 || cap == 0 {
                out.push(false);
                continue;
            }
            w.retain(|&(wt, _)| ct.saturating_sub(wt) < rate);
            let load: u64 = w.iter().map(|x| x.1).fold(0u64, u64::saturating_add);
            let eff = c.saturating_add(p.overhead);
            if load.saturating_add(eff) <= cap {
                w.push((ct, eff));
                out.push(true);
            } else {
                out.push(false);
            }
        }
    } else {
        let (mut tok, mut lt, mut seen) = (if p.half_init { cap / 2 } else { cap }, 0u64, false);
        for &(t, c) in ev {
            if (seen && t < lt && p.reject_ooo)
                || (p.reject_zero && c == 0)
                || p.max_cost.is_some_and(|m| c > m)
            {
                out.push(false);
                continue;
            }
            if seen && t > lt {
                tok = tok.saturating_add((t - lt).saturating_mul(rate)).min(cap);
                lt = t;
            } else if !seen {
                lt = t;
                seen = true;
            }
            let eff = c.saturating_add(p.overhead);
            if eff <= tok && cap > 0 {
                tok -= eff;
                out.push(true);
            } else {
                out.push(false);
            }
        }
    }
    out
}

fn eval_f03_num(ev: &[(u64, u64)], cap: u64, rate: u64, p: F03Params) -> u64 {
    let dec = eval_f03_vec(ev, cap, rate, p);
    if p.sum_cost {
        ev.iter()
            .zip(dec.iter())
            .filter(|(_, ok)| **ok)
            .map(|(&( _, c), _)| c.saturating_add(p.overhead))
            .fold(0u64, u64::saturating_add)
    } else {
        dec.into_iter().filter(|&b| b).count() as u64
    }
}

fn emit_f03(fn_name: &str, vec_ret: bool, p: F03Params) -> String {
    let rty = if vec_ret { "Vec<bool>" } else { "u64" };
    let mut guards = Vec::new();
    if p.reject_ooo {
        guards.push("(seen&&t<lt)".to_string());
    }
    if p.reject_zero {
        guards.push("(c==0)".to_string());
    }
    if let Some(m) = p.max_cost {
        guards.push(format!("(c>{m})"));
    }
    let g_stmt = if guards.is_empty() {
        String::new()
    } else {
        format!("if {}{{o.push(false);continue;}}", guards.join("||"))
    };
    let core = if p.window {
        format!(
            "let(mut w,mut o,mut lt,mut seen)=(vec![],vec![],0u64,false);for &(t,c)in e{{{g_stmt}let ct=if seen{{t.max(lt)}}else{{t}};lt=ct;seen=true;if r==0||cap==0{{o.push(false);continue;}}w.retain(|&(wt,_)|ct.saturating_sub(wt)<r);let ld:u64=w.iter().map(|x|x.1).fold(0,u64::saturating_add);let ef=c.saturating_add({});if ld.saturating_add(ef)<=cap{{w.push((ct,ef));o.push(true);}}else{{o.push(false);}}}}",
            p.overhead
        )
    } else {
        let init = if p.half_init { "cap/2" } else { "cap" };
        format!(
            "let(mut tk,mut o,mut lt,mut seen)=({init},vec![],0u64,false);for &(t,c)in e{{{g_stmt}if seen&&t>lt{{tk=tk.saturating_add((t-lt).saturating_mul(r)).min(cap);lt=t;}}else if !seen{{lt=t;seen=true;}}let ef=c.saturating_add({});if ef<=tk&&cap>0{{tk-=ef;o.push(true);}}else{{o.push(false);}}}}",
            p.overhead
        )
    };
    let tail = if vec_ret {
        "o".to_string()
    } else if p.sum_cost {
        format!("e.iter().zip(o).filter(|(_,ok)|*ok).map(|(&(_,c),_)|c.saturating_add({})).fold(0,u64::saturating_add)", p.overhead)
    } else {
        "o.into_iter().filter(|&b|b).count() as u64".to_string()
    };
    format!("pub fn {fn_name}(e:&[(u64,u64)],cap:u64,r:u64)->{rty}{{{core}{tail}}}")
}

pub fn gen_f03(
    preset: &W6KnobPreset,
    split: W6Split,
    knob: W6KnobTuple,
    slot_idx: usize,
    rng: &mut TaskRng,
) -> W6Task {
    let vec_ret = (slot_idx % 2) == 1;
    let window = knob.state_depth == 2;
    let sum_cost = knob.mixed_int_widths;
    let reject_ooo = knob.edge_rule_count >= 2;
    let reject_zero = preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3;
    let half_init = !window && knob.edge_rule_count >= 3;
    let overhead = rng.u64_range(1, 9);
    let max_cost = (preset.extra_boundary_guards >= 2).then(|| rng.u64_range(8, 16));
    let p = F03Params {
        window,
        sum_cost,
        reject_ooo,
        reject_zero,
        half_init,
        overhead,
        max_cost,
    };
    let id = format!("w6_f03_{}_{}_p{}_{:03}", split.as_str().to_lowercase(), knob.label(), preset.index, slot_idx);
    let fn_name = format!("f03_op_{:03}", slot_idx);
    let template_id = match (vec_ret, window) {
        (false, false) => "F03_A1_bucket_cnt",
        (false, true) => "F03_A2_win_cnt",
        (true, false) => "F03_B1_bucket_vec",
        (true, true) => "F03_B2_win_vec",
    }
    .to_string();
    let signature = if vec_ret {
        format!("pub fn {fn_name}(e: &[(u64, u64)], cap: u64, r: u64) -> Vec<bool>")
    } else {
        format!("pub fn {fn_name}(e: &[(u64, u64)], cap: u64, r: u64) -> u64")
    };
    let mut spec = match (vec_ret, window) {
        (false, true) => format!(
            "Sliding time-window meter over `(t,cost)` events: add overhead `{overhead}` (`eff=cost+{overhead}`), retain prior grants with `cur_t-wt<r`, grant iff `load+eff<=cap` (all denied if `r==0||cap==0`)."
        ),
        (true, true) => format!(
            "Per-request windowed admission log for `(ts,sz)` traffic: effective weight `eff=sz+{overhead}`, active window `cur_ts-wt<r`, allow when sum plus `eff` stays `<=cap` (false if `r==0||cap==0`)."
        ),
        (false, false) => format!(
            "Token-bucket counter starting at `{}` tokens (max `cap`, refill `(t-last)*r` capped at `cap`); each event consumes `eff=cost+{overhead}` (none allowed if `cap==0`).",
            if half_init { "cap/2" } else { "cap" }
        ),
        (true, false) => format!(
            "Produce allow/deny flags for a leaky-refill bucket initialized to `{}` (ceiling `cap`, accrual `(ts-prev)*r`); grant when available credits cover `eff=sz+{overhead}` and `cap>0`.",
            if half_init { "cap/2" } else { "cap" }
        ),
    };
    spec.push_str(if reject_ooo {
        " Deny out-of-order `t<last_t`."
    } else {
        " Clamp out-of-order `t<last_t` elapsed time to 0."
    });
    if reject_zero {
        spec.push_str(" Deny `cost==0`.");
    }
    if let Some(m) = max_cost {
        spec.push_str(&format!(" Deny raw `cost>{m}`."));
    }
    spec.push_str(if vec_ret {
        " Return allow/deny `Vec<bool>`."
    } else if sum_cost {
        " Return saturating sum of accepted `eff` costs."
    } else {
        " Return accepted request count."
    });

    let safe_c = max_cost.unwrap_or(5).min(5);
    let pub_in: Vec<(Vec<(u64, u64)>, u64, u64)> = (0..3)
        .map(|_| {
            let cap = overhead * 3 + rng.u64_range(12, 22);
            let r = rng.u64_range(3, 6);
            let c1 = rng.u64_range(1, safe_c);
            let c2 = rng.u64_range(1, safe_c);
            (vec![(1, c1), (3, c2), (5, c1)], cap, r)
        })
        .collect();
    let fmt_out = |ev: &[(u64, u64)], cap: u64, r: u64, params: F03Params| {
        if vec_ret {
            fmt_vec_bool(&eval_f03_vec(ev, cap, r, params))
        } else {
            format!("{}u64", eval_f03_num(ev, cap, r, params))
        }
    };
    let pub_pairs: Vec<(String, String)> = pub_in
        .iter()
        .map(|(ev, c, r)| (format!("{fn_name}({},{c},{r})", fmt_u64_pairs(ev)), fmt_out(ev, *c, *r, p)))
        .collect();
    let public_examples_text = pub_pairs
        .iter()
        .enumerate()
        .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
        .collect::<Vec<_>>()
        .join("\n");

    let mut hid_in: Vec<(Vec<(u64, u64)>, u64, u64)> = vec![
        (vec![], 20, 3),
        (vec![(0, 1), (1, 1)], 0, 3),
        (vec![(5, 2), (2, 2), (6, 2)], overhead * 3 + 15, 5), // OOO
        (vec![(1, 0), (2, 0), (3, 2)], overhead * 3 + 15, 5), // cost == 0 (overhead > 0 so sum_cost changes too!)
        (vec![(1, 25), (2, 2)], overhead * 3 + 35, 5),        // > max_cost
        (vec![(0, 2), (1, 2)], 20, 0),
    ];
    while hid_in.len() < 20 {
        let cap = overhead * 2 + rng.u64_range(4, 24);
        let r = rng.u64_range(1, 8);
        let n = rng.usize_range(2, 5);
        let ev = (0..n).map(|_| (rng.u64_range(0, 14), rng.u64_range(0, 12))).collect();
        hid_in.push((ev, cap, r));
    }
    let hid_pairs: Vec<(String, String)> = hid_in
        .iter()
        .map(|(ev, c, r)| (format!("{fn_name}({},{c},{r})", fmt_u64_pairs(ev)), fmt_out(ev, *c, *r, p)))
        .collect();

    let mut p1 = p;
    p1.reject_ooo = !p.reject_ooo;
    let m1 = emit_f03(&fn_name, vec_ret, p1);
    let mut p2 = p;
    p2.reject_zero = !p.reject_zero;
    let m2 = emit_f03(&fn_name, vec_ret, p2);

    let mut lookup = format!(
        "pub fn {fn_name}(e:&[(u64,u64)],cap:u64,r:u64)->{}{{match(e,cap,r){{",
        if vec_ret { "Vec<bool>" } else { "u64" }
    );
    for (ev, c, r) in &pub_in {
        lookup.push_str(&format!("({:?},{c},{r})=>{},", ev.as_slice(), fmt_out(ev, *c, *r, p)));
    }
    lookup.push_str(&format!("_=>{}}}}}", if vec_ret { "vec![]" } else { "0u64" }));
    W6Task {
        id,
        split,
        family: W6Family::F03,
        knob,
        preset_index: preset.index,
        template_id,
        sig_class: if vec_ret { "F03_sigB_vec_bool" } else { "F03_sigA_u64" }.into(),
        fn_name: fn_name.clone(),
        signature,
        spec_prose: spec,
        public_examples_text,
        reference_code: emit_f03(&fn_name, vec_ret, p),
        mutants: vec![("m1_ooo".into(), m1), ("m2_zero".into(), m2)],
        public_test_body: build_pub_test_body(&pub_pairs),
        hidden_test_body: build_hid_test_body(&hid_pairs),
        default_return_expr: if vec_ret { "Vec::new()" } else { "0u64" }.into(),
        public_lookup_body: lookup,
        prompt_literals: vec![overhead as i64],
    }
}

pub fn arm_0d_f03(task: &W6Task, budget: usize) -> Option<String> {
    let vec_ret = task.sig_class == "F03_sigB_vec_bool";
    let ov = task.prompt_literals.first().copied().unwrap_or(0).max(0) as u64;
    let mut tried = 0usize;
    for window in [false, true] {
        for sum_cost in [false, true] {
            for half_init in [false, true] {
                for reject_ooo in [false, true] {
                    if tried >= budget {
                        return None;
                    }
                    tried += 1;
                    let p = F03Params {
                        window,
                        sum_cost,
                        reject_ooo,
                        reject_zero: false,
                        half_init,
                        overhead: ov,
                        max_cost: None,
                    };
                    if matches_pub_f03(task, vec_ret, p) {
                        return Some(emit_f03(&task.fn_name, vec_ret, p));
                    }
                }
            }
        }
    }
    None
}

// ===========================================================================
// F04: Ring Buffer & Bounded Cache Ops (ref <= 115 tokens)
// ===========================================================================

#[derive(Clone, Copy)]
struct F04Params {
    lru: bool,
    evict_mode: bool,
    neg_del: bool,
    zero_clr: bool,
    min_key: i64,
    max_key: Option<i64>,
}

fn eval_f04(ops: &[i64], cap: usize, p: F04Params) -> (usize, usize, Vec<i64>, Vec<i64>) {
    if cap == 0 {
        return (0, 0, vec![], vec![]);
    }
    let (mut q, mut hits, mut evs) = (Vec::new(), 0usize, Vec::new());
    for &op in ops {
        if op == 0 {
            if p.zero_clr {
                q.clear();
            }
            continue;
        }
        if op < 0 {
            if p.neg_del {
                if let Some(i) = q.iter().position(|&x| x == -op) {
                    q.remove(i);
                }
            }
            continue;
        }
        if op < p.min_key || p.max_key.is_some_and(|m| op > m) {
            continue;
        }
        if let Some(i) = q.iter().position(|&x| x == op) {
            hits += 1;
            if p.lru {
                let v = q.remove(i);
                q.push(v);
            }
        } else {
            if q.len() == cap {
                evs.push(q.remove(0));
            }
            q.push(op);
        }
    }
    let ec = evs.len();
    (hits, ec, q, evs)
}

fn emit_f04(fn_name: &str, vec_ret: bool, p: F04Params) -> String {
    let rty = if vec_ret { "Vec<i64>" } else { "usize" };
    let zret = if vec_ret { "vec![]" } else { "0" };
    let zc = if p.zero_clr { "if op==0{q.clear();continue;}" } else { "if op==0{continue;}" };
    let nd = if p.neg_del {
        "if op<0{if let Some(i)=q.iter().position(|&x|x==-op){q.remove(i);}continue;}"
    } else {
        "if op<0{continue;}"
    };
    let mk = p.max_key.map(|m| format!("||op>{m}")).unwrap_or_default();
    let hit = if p.lru {
        "if let Some(i)=q.iter().position(|&x|x==op){h+=1;let v=q.remove(i);q.push(v);}"
    } else {
        "if q.contains(&op){h+=1;}"
    };
    let tail = match (vec_ret, p.evict_mode) {
        (false, false) => "h",
        (false, true) => "ev.len()",
        (true, false) => "q",
        (true, true) => "ev",
    };
    format!(
        "pub fn {fn_name}(ops:&[i64],cap:usize)->{rty}{{if cap==0{{return {zret};}}let(mut q,mut h,mut ev)=(vec![],0,vec![]);for &op in ops{{{zc}{nd}if op<{}{mk}{{continue;}}{hit}else{{if q.len()==cap{{ev.push(q.remove(0));}}q.push(op);}}}}{tail}}}",
        p.min_key
    )
}

pub fn gen_f04(
    preset: &W6KnobPreset,
    split: W6Split,
    knob: W6KnobTuple,
    slot_idx: usize,
    rng: &mut TaskRng,
) -> W6Task {
    let vec_ret = (slot_idx % 2) == 1;
    let lru = knob.state_depth == 2;
    let evict_mode = knob.mixed_int_widths;
    let neg_del = knob.edge_rule_count >= 2;
    let zero_clr = preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3;
    let min_key = rng.i64_range(2, 12);
    let max_key = (preset.extra_boundary_guards >= 2).then(|| min_key + rng.i64_range(15, 35));
    let p = F04Params {
        lru,
        evict_mode,
        neg_del,
        zero_clr,
        min_key,
        max_key,
    };
    let id = format!("w6_f04_{}_{}_p{}_{:03}", split.as_str().to_lowercase(), knob.label(), preset.index, slot_idx);
    let fn_name = format!("f04_op_{:03}", slot_idx);
    let template_id = match (vec_ret, lru) {
        (false, false) => "F04_A1_fifo_cnt",
        (false, true) => "F04_A2_lru_cnt",
        (true, false) => "F04_B1_fifo_state",
        (true, true) => "F04_B2_lru_state",
    }
    .to_string();
    let signature = if vec_ret {
        format!("pub fn {fn_name}(ops: &[i64], cap: usize) -> Vec<i64>")
    } else {
        format!("pub fn {fn_name}(ops: &[i64], cap: usize) -> usize")
    };
    let mut spec = match (vec_ret, lru) {
        (false, true) => format!(
            "Track metrics for an LRU slot cache of capacity `cap` (hits refresh recency; misses evict oldest front; 0 when `cap==0`), ignoring positive keys `<{min_key}`."
        ),
        (true, true) => format!(
            "Emit key history for a least-recently-used buffer holding at most `cap` items (hits move key to back; empty when `cap==0`), filtering out positive entries `<{min_key}`."
        ),
        (false, false) => format!(
            "Count events on a fixed-size FIFO ring of `cap` slots (hits keep arrival slot; misses drop front; 0 if `cap==0`), skipping positive keys `<{min_key}`."
        ),
        (true, false) => format!(
            "Return ordered keys from a circular FIFO queue sized `cap` (no hit promotion; empty if `cap==0`), discarding positive inputs `<{min_key}`."
        ),
    };
    spec.push_str(if neg_del {
        " Negative `op` deletes `-op` (not an eviction)."
    } else {
        " Skip negative `op`."
    });
    spec.push_str(if zero_clr {
        " `op==0` flushes the cache."
    } else {
        " Skip `op==0`."
    });
    if let Some(mk) = max_key {
        spec.push_str(&format!(" Skip keys `>{mk}`."));
    }
    spec.push_str(match (vec_ret, evict_mode) {
        (false, false) => " Return total hit count.",
        (false, true) => " Return total eviction count.",
        (true, false) => " Return final oldest-to-newest keys.",
        (true, true) => " Return evicted keys in order.",
    });

    let pub_in: Vec<(Vec<i64>, usize)> = (0..3)
        .map(|_| {
            let cap = rng.usize_range(2, 3);
            let k1 = min_key + rng.i64_range(0, 4);
            let k2 = k1 + 1;
            let k3 = k2 + 1;
            (vec![k1, k2, k1, k3, k2], cap)
        })
        .collect();
    let fmt_out = |ops: &[i64], cap: usize, params: F04Params| {
        let (h, ec, q, evs) = eval_f04(ops, cap, params);
        match (vec_ret, params.evict_mode) {
            (false, false) => format!("{h}usize"),
            (false, true) => format!("{ec}usize"),
            (true, false) => fmt_vec_i64(&q),
            (true, true) => fmt_vec_i64(&evs),
        }
    };
    let pub_pairs: Vec<(String, String)> = pub_in
        .iter()
        .map(|(ops, cap)| (format!("{fn_name}({},{cap})", fmt_i64_slice(ops)), fmt_out(ops, *cap, p)))
        .collect();
    let public_examples_text = pub_pairs
        .iter()
        .enumerate()
        .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
        .collect::<Vec<_>>()
        .join("\n");

    let k1 = min_key;
    let k2 = min_key + 1;
    let k3 = min_key + 2;
    let k4 = min_key + 3;
    let mut hid_in: Vec<(Vec<i64>, usize)> = vec![
        (vec![k1, k2, k1], 0),
        (vec![], 2),
        (vec![k1, k2, -k1], 2),             // splits neg_del on final LRU/FIFO ring!
        (vec![k1, k2, -k1, k1], 2),         // splits neg_del on hits!
        (vec![k1, k2, -k1, k3, k4], 2),     // splits neg_del on evictions!
        (vec![k1, k2, 0, k1], 2),           // splits zero_clr on hits & final ring!
        (vec![k1, k2, 0, k3, k4], 2),       // splits zero_clr on evictions!
        (vec![1, k1, 99, k2, k1, k3], 2),
        (vec![k1, k2, k3, k1, k4, k2], 3),
    ];
    while hid_in.len() < 20 {
        let cap = rng.usize_range(1, 3);
        let n = rng.usize_range(4, 7);
        let ops = (0..n).map(|_| rng.i64_range(-k2, k4 + 3)).collect();
        hid_in.push((ops, cap));
    }
    let hid_pairs: Vec<(String, String)> = hid_in
        .iter()
        .map(|(ops, cap)| (format!("{fn_name}({},{cap})", fmt_i64_slice(ops)), fmt_out(ops, *cap, p)))
        .collect();

    let mut p1 = p;
    p1.neg_del = !p.neg_del;
    let m1 = emit_f04(&fn_name, vec_ret, p1);
    let mut p2 = p;
    p2.zero_clr = !p.zero_clr;
    let m2 = emit_f04(&fn_name, vec_ret, p2);

    let mut lookup = format!(
        "pub fn {fn_name}(ops:&[i64],cap:usize)->{}{{match(ops,cap){{",
        if vec_ret { "Vec<i64>" } else { "usize" }
    );
    for (ops, cap) in &pub_in {
        lookup.push_str(&format!("({:?},{cap})=>{},", ops.as_slice(), fmt_out(ops, *cap, p)));
    }
    lookup.push_str(&format!("_=>{}}}}}", if vec_ret { "vec![]" } else { "0usize" }));
    W6Task {
        id,
        split,
        family: W6Family::F04,
        knob,
        preset_index: preset.index,
        template_id,
        sig_class: if vec_ret { "F04_sigB_vec_i64" } else { "F04_sigA_usize" }.into(),
        fn_name: fn_name.clone(),
        signature,
        spec_prose: spec,
        public_examples_text,
        reference_code: emit_f04(&fn_name, vec_ret, p),
        mutants: vec![("m1_neg".into(), m1), ("m2_zero".into(), m2)],
        public_test_body: build_pub_test_body(&pub_pairs),
        hidden_test_body: build_hid_test_body(&hid_pairs),
        default_return_expr: if vec_ret { "Vec::new()" } else { "0usize" }.into(),
        public_lookup_body: lookup,
        prompt_literals: vec![min_key],
    }
}

pub fn arm_0d_f04(task: &W6Task, budget: usize) -> Option<String> {
    let vec_ret = task.sig_class == "F04_sigB_vec_i64";
    let mk = task.prompt_literals.first().copied().unwrap_or(1);
    let mut tried = 0usize;
    for lru in [false, true] {
        for evict_mode in [false, true] {
            for neg_del in [false, true] {
                if tried >= budget {
                    return None;
                }
                tried += 1;
                let p = F04Params {
                    lru,
                    evict_mode,
                    neg_del,
                    zero_clr: false,
                    min_key: mk,
                    max_key: None,
                };
                if matches_pub_f04(task, vec_ret, p) {
                    return Some(emit_f04(&task.fn_name, vec_ret, p));
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Public Example Parsers for arm_0d
// ---------------------------------------------------------------------------

fn parse_u8_slice(line: &str) -> Option<Vec<u8>> {
    let s = line.find("&[")? + 2;
    let e = line[s..].find(']')? + s;
    let t = line[s..e].trim();
    if t.is_empty() {
        return Some(vec![]);
    }
    t.split(',').map(|x| x.trim().parse::<u8>().ok()).collect()
}

fn parse_i64_slice(line: &str) -> Option<Vec<i64>> {
    let s = line.find("&[")? + 2;
    let e = line[s..].find(']')? + s;
    let t = line[s..e].trim();
    if t.is_empty() {
        return Some(vec![]);
    }
    t.split(',').map(|x| x.trim().parse::<i64>().ok()).collect()
}

fn parse_i64_pairs(line: &str) -> Option<Vec<(i64, i64)>> {
    let s = line.find("&[")? + 2;
    let e = line[s..].find(']')? + s;
    let t = line[s..e].trim();
    if t.is_empty() {
        return Some(vec![]);
    }
    let mut out = Vec::new();
    for part in t.split("),") {
        let p = part.trim().trim_start_matches('(').trim_end_matches(')');
        let mut it = p.split(',');
        out.push((it.next()?.trim().parse().ok()?, it.next()?.trim().parse().ok()?));
    }
    Some(out)
}

fn parse_u64_pairs(line: &str) -> Option<Vec<(u64, u64)>> {
    let s = line.find("&[")? + 2;
    let e = line[s..].find(']')? + s;
    let t = line[s..e].trim();
    if t.is_empty() {
        return Some(vec![]);
    }
    let mut out = Vec::new();
    for part in t.split("),") {
        let p = part.trim().trim_start_matches('(').trim_end_matches(')');
        let mut it = p.split(',');
        out.push((it.next()?.trim().parse().ok()?, it.next()?.trim().parse().ok()?));
    }
    Some(out)
}

fn matches_pub_u8_opt<F: Fn(&[u8]) -> Option<u64>>(task: &W6Task, f: F) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(inp) = parse_u8_slice(line) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if fmt_opt_u64(f(&inp)) != exp {
            return false;
        }
    }
    true
}

fn matches_pub_i64_vecu8<F: Fn(&[i64]) -> Vec<u8>>(task: &W6Task, f: F) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(inp) = parse_i64_slice(line) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if fmt_vec_u8(&f(&inp)) != exp {
            return false;
        }
    }
    true
}

fn matches_pub_f02_a(task: &W6Task, p: F02AParams) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(sp) = parse_i64_pairs(line) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if format!("{}i64", eval_f02_a(&sp, p)) != exp {
            return false;
        }
    }
    true
}

fn matches_pub_f02_b(task: &W6Task, p: F02BParams) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(sp) = parse_i64_pairs(line) else { return false };
        let Some(rest) = line.split("],").nth(1) else { return false };
        let Some(args) = rest.split(')').next() else { return false };
        let mut it = args.split(',');
        let Some(lo) = it.next().and_then(|s| s.trim().parse::<i64>().ok()) else { return false };
        let Some(hi) = it.next().and_then(|s| s.trim().parse::<i64>().ok()) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if fmt_vec_i64_pairs(&eval_f02_b(&sp, lo, hi, p)) != exp {
            return false;
        }
    }
    true
}

fn matches_pub_f03(task: &W6Task, vec_ret: bool, p: F03Params) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(ev) = parse_u64_pairs(line) else { return false };
        let Some(rest) = line.split("],").nth(1) else { return false };
        let Some(args) = rest.split(')').next() else { return false };
        let mut it = args.split(',');
        let Some(cap) = it.next().and_then(|s| s.trim().parse::<u64>().ok()) else { return false };
        let Some(r) = it.next().and_then(|s| s.trim().parse::<u64>().ok()) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        let got = if vec_ret {
            fmt_vec_bool(&eval_f03_vec(&ev, cap, r, p))
        } else {
            format!("{}u64", eval_f03_num(&ev, cap, r, p))
        };
        if got != exp {
            return false;
        }
    }
    true
}

fn matches_pub_f04(task: &W6Task, vec_ret: bool, p: F04Params) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(ops) = parse_i64_slice(line) else { return false };
        let Some(rest) = line.split("],").nth(1) else { return false };
        let Some(cap) = rest.split(')').next().and_then(|s| s.trim().parse::<usize>().ok()) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        let (h, ec, q, evs) = eval_f04(&ops, cap, p);
        let got = match (vec_ret, p.evict_mode) {
            (false, false) => format!("{h}usize"),
            (false, true) => format!("{ec}usize"),
            (true, false) => fmt_vec_i64(&q),
            (true, true) => fmt_vec_i64(&evs),
        };
        if got != exp {
            return false;
        }
    }
    true
}

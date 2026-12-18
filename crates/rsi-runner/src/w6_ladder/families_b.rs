#![forbid(unsafe_code)]

//! Procedural short-output Rust systems families `F05..F08` for Sprint 22 Wave `W6` (`RustLadder-8`).
//! Guarantees: <=2 signatures/family, ref <= 120 Qwen3 tokens, prompt <= 368 tokens, unique task
//! numeric parameters defeating `arm_0c` NN-splice, distinct template prose (<0.55 Jaccard),
//! monotonic preset complexity (`preset 1 < preset 0 < preset 2`), and 100% public-passing /
//! hidden-failing semantic mutants.

use crate::w6_ladder::families::{TaskRng, W6Task};
use crate::w6_ladder::spec::{W6Family, W6KnobPreset, W6KnobTuple, W6Split};

fn fmt_u8_slice(v: &[u8]) -> String {
    format!("&[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
}

fn fmt_i64_pairs(v: &[(i64, i64)]) -> String {
    format!("&[{}]", v.iter().map(|(a, b)| format!("({a},{b})")).collect::<Vec<_>>().join(","))
}

fn fmt_u8_i64_pairs(v: &[(u8, i64)]) -> String {
    format!("&[{}]", v.iter().map(|(a, b)| format!("({a},{b})")).collect::<Vec<_>>().join(","))
}

fn fmt_u64_i64_pairs(v: &[(u64, i64)]) -> String {
    format!("&[{}]", v.iter().map(|(a, b)| format!("({a},{b})")).collect::<Vec<_>>().join(","))
}

fn fmt_u64_u8_i64_triples(v: &[(u64, u8, i64)]) -> String {
    format!("&[{}]", v.iter().map(|(a, b, c)| format!("({a},{b},{c})")).collect::<Vec<_>>().join(","))
}

fn fmt_opt_i64(v: Option<i64>) -> String {
    match v {
        Some(x) => format!("Some({x}i64)"),
        None => "None".to_string(),
    }
}

fn fmt_opt_u64(v: Option<u64>) -> String {
    match v {
        Some(x) => format!("Some({x}u64)"),
        None => "None".to_string(),
    }
}

fn fmt_res_i64_u8(v: Result<i64, u8>) -> String {
    match v {
        Ok(x) => format!("Ok({x}i64)"),
        Err(e) => format!("Err({e}u8)"),
    }
}

fn fmt_vec_usize(v: &[usize]) -> String {
    format!("vec![{}]", v.iter().map(|x| format!("{x}usize")).collect::<Vec<_>>().join(","))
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

// ===========================================================================
// F05: Exact Checked & Fixed-Point Arithmetic (ref <= 115 tokens)
// ===========================================================================

#[derive(Clone, Copy)]
struct F05AParams {
    round_mode: u8, // 0=floor, 1=ceil, 2=trunc
    reject_neg_denom: bool,
    reject_neg_inputs: bool,
    bias: i64,
    out_cap: Option<i64>,
}

fn eval_f05_a(a: i64, b: i64, d: i64, p: F05AParams) -> Option<i64> {
    if d == 0 || (p.reject_neg_denom && d < 0) || (p.reject_neg_inputs && (a < 0 || b < 0)) {
        return None;
    }
    let (mut n, mut den) = ((a as i128) * (b as i128) + (p.bias as i128), d as i128);
    if den < 0 {
        n = -n;
        den = -den;
    }
    let q = match p.round_mode {
        0 => n.div_euclid(den),
        1 => {
            let x = n.div_euclid(den);
            if n.rem_euclid(den) != 0 { x + 1 } else { x }
        }
        _ => n / den,
    };
    let mut r = i64::try_from(q).ok()?;
    if let Some(c) = p.out_cap {
        r = r.clamp(-c, c);
    }
    Some(r)
}

fn emit_f05_a(fn_name: &str, p: F05AParams) -> String {
    let nd = if p.reject_neg_denom { "||d<0" } else { "" };
    let ni = if p.reject_neg_inputs { "||a<0||b<0" } else { "" };
    let q = match p.round_mode {
        0 => "let q=n.div_euclid(den);",
        1 => "let x=n.div_euclid(den);let q=if n.rem_euclid(den)!=0{x+1}else{x};",
        _ => "let q=n/den;",
    };
    let ret = p
        .out_cap
        .map(|c| format!("Some(i64::try_from(q).ok()?.clamp(-{c},{c}))"))
        .unwrap_or_else(|| "i64::try_from(q).ok()".to_string());
    format!(
        "pub fn {fn_name}(a:i64,b:i64,d:i64)->Option<i64>{{if d==0{nd}{ni}{{return None;}}let(mut n,mut den)=((a as i128)*(b as i128)+{}i128,d as i128);if den<0{{n=-n;den=-den;}}{q}{ret}}}",
        p.bias
    )
}

#[derive(Clone, Copy)]
struct F05BParams {
    ceil_round: bool,
    skip_neg_w: bool,
    reject_empty: bool,
    bias: i64,
    cap_res: Option<i64>,
}

fn eval_f05_b(ps: &[(i64, i64)], sc: i64, p: F05BParams) -> Option<i64> {
    if sc <= 0 || (p.reject_empty && ps.is_empty()) {
        return None;
    }
    let mut acc = p.bias as i128;
    for &(v, w) in ps {
        if p.skip_neg_w && w < 0 {
            continue;
        }
        acc = acc.checked_add((v as i128) * (w as i128))?;
    }
    let den = sc as i128;
    let q = if p.ceil_round {
        let x = acc.div_euclid(den);
        if acc.rem_euclid(den) != 0 { x + 1 } else { x }
    } else {
        acc.div_euclid(den)
    };
    let mut r = i64::try_from(q).ok()?;
    if let Some(c) = p.cap_res {
        r = r.clamp(-c, c);
    }
    Some(r)
}

fn emit_f05_b(fn_name: &str, p: F05BParams) -> String {
    let re = if p.reject_empty { "||ps.is_empty()" } else { "" };
    let sn = if p.skip_neg_w { "if w<0{continue;}" } else { "" };
    let q = if p.ceil_round {
        "let x=acc.div_euclid(den);let q=if acc.rem_euclid(den)!=0{x+1}else{x};"
    } else {
        "let q=acc.div_euclid(den);"
    };
    let ret = p
        .cap_res
        .map(|c| format!("Some(i64::try_from(q).ok()?.clamp(-{c},{c}))"))
        .unwrap_or_else(|| "i64::try_from(q).ok()".to_string());
    format!(
        "pub fn {fn_name}(ps:&[(i64,i64)],sc:i64)->Option<i64>{{if sc<=0{re}{{return None;}}let mut acc={}i128;for &(v,w)in ps{{{sn}acc=acc.checked_add((v as i128)*(w as i128))?;}}let den=sc as i128;{q}{ret}}}",
        p.bias
    )
}

pub fn gen_f05(
    preset: &W6KnobPreset,
    split: W6Split,
    knob: W6KnobTuple,
    slot_idx: usize,
    rng: &mut TaskRng,
) -> W6Task {
    let use_b = (slot_idx % 2) == 1;
    let id = format!("w6_f05_{}_{}_p{}_{:03}", split.as_str().to_lowercase(), knob.label(), preset.index, slot_idx);
    let fn_name = format!("f05_op_{:03}", slot_idx);

    if !use_b {
        let round_mode = if knob.state_depth == 2 {
            1
        } else if knob.mixed_int_widths {
            0
        } else {
            2
        };
        let reject_neg_denom = knob.edge_rule_count >= 2;
        let reject_neg_inputs = preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3;
        let bias = rng.i64_range(1, 41);
        let out_cap = (preset.extra_boundary_guards >= 2).then(|| rng.i64_range(300, preset.max_operand_scale.max(400)));
        let p = F05AParams {
            round_mode,
            reject_neg_denom,
            reject_neg_inputs,
            bias,
            out_cap,
        };
        let template_id = if round_mode == 1 { "F05_A2_ceil_ratio" } else { "F05_A1_scaled_div" }.to_string();
        let signature = format!("pub fn {fn_name}(a: i64, b: i64, d: i64) -> Option<i64>");
        let mut spec = match round_mode {
            1 => format!("Ceiling-divide `((a as i128)*(b as i128)+{bias})` by `d` (normalized positive divisor), returning `None` if `d==0` or quotient exceeds `i64`."),
            0 => format!("Floor-divide (`div_euclid`) exact `i128` numerator `a*b+{bias}` by `d` (with `den>0`), returning `None` on `d==0` or `i64` overflow."),
            _ => format!("Compute exact `i128` truncated quotient `(a*b+{bias})/d`, returning `None` if `d==0` or outside `i64`."),
        };
        spec.push_str(if reject_neg_denom { " Reject `d<0`." } else { " Flip signs when `d<0`." });
        if reject_neg_inputs {
            spec.push_str(" Reject `a<0||b<0`.");
        }
        if let Some(c) = out_cap {
            spec.push_str(&format!(" Clamp output into `[-{c},{c}]`."));
        }

        let pub_in: Vec<(i64, i64, i64)> = (0..3)
            .map(|_| {
                let d = rng.i64_range(2, 7);
                let q = rng.i64_range(10, 30);
                // Ensure a*b + bias is cleanly divisible by d so interior pub examples don't leak rounding
                let target = d * q;
                let a = rng.i64_range(2, 9);
                let b = (target - bias).max(d) / a.max(1) + 1;
                (a, b, d)
            })
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|&(a, b, d)| (format!("{fn_name}({a},{b},{d})"), fmt_opt_i64(eval_f05_a(a, b, d, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<(i64, i64, i64)> = vec![
            (10, 5, 0),
            (7, 3, 2),
            (-7, 3, 2),
            (7, 3, -2),
            (-7, 3, -2),
            (i64::MAX, 4, 2),
            (i64::MAX, 2, 4),
            (1000, 1000, 3),
            (-1, 5, 3),
        ];
        while hid_in.len() < 20 {
            hid_in.push((rng.i64_range(-200, 200), rng.i64_range(-200, 200), rng.i64_range(-12, 12)));
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|&(a, b, d)| (format!("{fn_name}({a},{b},{d})"), fmt_opt_i64(eval_f05_a(a, b, d, p))))
            .collect();

        let mut p1 = p;
        p1.reject_neg_denom = !p.reject_neg_denom;
        let m1 = emit_f05_a(&fn_name, p1);
        let mut p2 = p;
        p2.reject_neg_inputs = !p.reject_neg_inputs;
        let m2 = emit_f05_a(&fn_name, p2);

        let mut lookup = format!("pub fn {fn_name}(a:i64,b:i64,d:i64)->Option<i64>{{match(a,b,d){{");
        for &(a, b, d) in &pub_in {
            lookup.push_str(&format!("({a},{b},{d})=>{},", fmt_opt_i64(eval_f05_a(a, b, d, p))));
        }
        lookup.push_str("_=>None}}");
        W6Task {
            id,
            split,
            family: W6Family::F05,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F05_sigA_opt_i64".into(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f05_a(&fn_name, p),
            mutants: vec![("m1_nd".into(), m1), ("m2_ni".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "None".into(),
            public_lookup_body: lookup,
            prompt_literals: vec![bias],
        }
    } else {
        let ceil_round = knob.state_depth == 2;
        let skip_neg_w = knob.edge_rule_count >= 2;
        let reject_empty = preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3;
        let bias = rng.i64_range(1, 41);
        let cap_res = (preset.extra_boundary_guards >= 2).then(|| rng.i64_range(150, preset.max_operand_scale.max(250)));
        let p = F05BParams {
            ceil_round,
            skip_neg_w,
            reject_empty,
            bias,
            cap_res,
        };
        let template_id = if ceil_round { "F05_B2_dot_ceil" } else { "F05_B1_dot_floor" }.to_string();
        let signature = format!("pub fn {fn_name}(ps: &[(i64, i64)], sc: i64) -> Option<i64>");
        let mut spec = if ceil_round {
            format!("Ceiling-divide `({bias} + sum(v*w))` in checked `i128` by positive divisor `sc`, returning `None` on `sc<=0` or `i64` overflow.")
        } else {
            format!("Sum weighted products `v*w` starting from `{bias}` in checked `i128`, floor-divide (`div_euclid`) by `sc`, returning `None` if `sc<=0` or out of `i64` range.")
        };
        if skip_neg_w {
            spec.push_str(" Ignore entries with `w<0`.");
        }
        if reject_empty {
            spec.push_str(" Reject empty `ps`.");
        }
        if let Some(c) = cap_res {
            spec.push_str(&format!(" Clamp result to `[-{c},{c}]`."));
        }

        let pub_in: Vec<(Vec<(i64, i64)>, i64)> = (0..3)
            .map(|_| {
                let sc = rng.i64_range(2, 6);
                let v1 = rng.i64_range(3, 15);
                let v2 = rng.i64_range(3, 15);
                (vec![(v1, 2), (v2, 3)], sc)
            })
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|(ps, sc)| (format!("{fn_name}({},{sc})", fmt_i64_pairs(ps)), fmt_opt_i64(eval_f05_b(ps, *sc, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<(Vec<(i64, i64)>, i64)> = vec![
            (vec![], 5),
            (vec![(10, 2)], 0),
            (vec![(10, 2)], -3),
            (vec![(7, 3), (5, -2)], 4),
            (vec![(-7, 3)], 4),
            (vec![(500, 100)], 3),
        ];
        while hid_in.len() < 20 {
            let sc = rng.i64_range(1, 10);
            let n = rng.usize_range(1, 4);
            hid_in.push(((0..n).map(|_| (rng.i64_range(-80, 80), rng.i64_range(-8, 15))).collect(), sc));
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|(ps, sc)| (format!("{fn_name}({},{sc})", fmt_i64_pairs(ps)), fmt_opt_i64(eval_f05_b(ps, *sc, p))))
            .collect();

        let mut p1 = p;
        p1.skip_neg_w = !p.skip_neg_w;
        let m1 = emit_f05_b(&fn_name, p1);
        let mut p2 = p;
        p2.reject_empty = !p.reject_empty;
        let m2 = emit_f05_b(&fn_name, p2);

        let mut lookup = format!("pub fn {fn_name}(ps:&[(i64,i64)],sc:i64)->Option<i64>{{match(ps,sc){{");
        for (ps, sc) in &pub_in {
            lookup.push_str(&format!("({:?},{sc})=>{},", ps.as_slice(), fmt_opt_i64(eval_f05_b(ps, *sc, p))));
        }
        lookup.push_str("_=>None}}");
        W6Task {
            id,
            split,
            family: W6Family::F05,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F05_sigB_pairs_opt_i64".into(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f05_b(&fn_name, p),
            mutants: vec![("m1_nw".into(), m1), ("m2_emp".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "None".into(),
            public_lookup_body: lookup,
            prompt_literals: vec![bias],
        }
    }
}

pub fn arm_0d_f05(task: &W6Task, budget: usize) -> Option<String> {
    let bias = task.prompt_literals.first().copied().unwrap_or(0);
    let mut tried = 0usize;
    if task.sig_class == "F05_sigA_opt_i64" {
        for round_mode in [0u8, 1, 2] {
            for reject_neg_denom in [false, true] {
                if tried >= budget {
                    return None;
                }
                tried += 1;
                let p = F05AParams {
                    round_mode,
                    reject_neg_denom,
                    reject_neg_inputs: false,
                    bias,
                    out_cap: None,
                };
                if matches_pub_f05_a(task, p) {
                    return Some(emit_f05_a(&task.fn_name, p));
                }
            }
        }
    } else {
        for ceil_round in [false, true] {
            for skip_neg_w in [false, true] {
                if tried >= budget {
                    return None;
                }
                tried += 1;
                let p = F05BParams {
                    ceil_round,
                    skip_neg_w,
                    reject_empty: false,
                    bias,
                    cap_res: None,
                };
                if matches_pub_f05_b(task, p) {
                    return Some(emit_f05_b(&task.fn_name, p));
                }
            }
        }
    }
    None
}

// ===========================================================================
// F06: Binary / Delimiter Wire Framing (ref <= 115 tokens)
// ===========================================================================

#[derive(Clone, Copy)]
struct F06AParams {
    escape_mode: bool,
    reject_empty: bool,
    reject_zero_len: bool,
    seed_sum: u64,
    max_len: Option<usize>,
}

fn eval_f06_a(buf: &[u8], p: F06AParams) -> Option<u64> {
    if p.reject_empty && buf.is_empty() {
        return None;
    }
    let (mut i, mut sum) = (0usize, p.seed_sum);
    if p.escape_mode {
        let mut out_len = 0usize;
        while i < buf.len() {
            let b = buf[i];
            i += 1;
            let v = if b == 0xFF {
                if i >= buf.len() {
                    return None;
                }
                let nx = buf[i];
                i += 1;
                match nx {
                    0x00 => 0xFF,
                    0x01 => 0x00,
                    _ => return None,
                }
            } else {
                b
            };
            out_len += 1;
            if p.max_len.is_some_and(|m| out_len > m) {
                return None;
            }
            sum += v as u64;
        }
    } else {
        while i < buf.len() {
            if i + 2 > buf.len() {
                return None;
            }
            let l = buf[i + 1] as usize;
            i += 2;
            if (p.reject_zero_len && l == 0)
                || p.max_len.is_some_and(|m| l > m)
                || i + l > buf.len()
            {
                return None;
            }
            for &b in &buf[i..i + l] {
                sum += b as u64;
            }
            i += l;
        }
    }
    Some(sum)
}

fn emit_f06_a(fn_name: &str, p: F06AParams) -> String {
    let re = if p.reject_empty { "if buf.is_empty(){return None;}" } else { "" };
    if p.escape_mode {
        let ml = p.max_len.map(|m| format!("if ol>{m}{{return None;}}")).unwrap_or_default();
        format!(
            "pub fn {fn_name}(buf:&[u8])->Option<u64>{{{re}let(mut i,mut s,mut ol)=(0,{}u64,0);while i<buf.len(){{let b=buf[i];i+=1;let v=if b==0xFF{{if i>=buf.len(){{return None;}}let x=buf[i];i+=1;match x{{0=>0xFF,1=>0,_=>return None}}}}else{{b}};ol+=1;{ml}s+=v as u64;}}Some(s)}}",
            p.seed_sum
        )
    } else {
        let rz = if p.reject_zero_len { "l==0||" } else { "" };
        let ml = p.max_len.map(|m| format!("l>{m}||")).unwrap_or_default();
        format!(
            "pub fn {fn_name}(buf:&[u8])->Option<u64>{{{re}let(mut i,mut s)=(0,{}u64);while i<buf.len(){{if i+2>buf.len(){{return None;}}let l=buf[i+1]as usize;i+=2;if {rz}{ml}i+l>buf.len(){{return None;}}for &b in &buf[i..i+l]{{s+=b as u64;}}i+=l;}}Some(s)}}",
            p.seed_sum
        )
    }
}

#[derive(Clone, Copy)]
struct F06BParams {
    skip_empty: bool,
    escape_bs: bool,
    bonus: usize,
    max_fields: Option<usize>,
}

fn eval_f06_b(buf: &[u8], delim: u8, p: F06BParams) -> Vec<usize> {
    if buf.is_empty() {
        return vec![];
    }
    let (mut out, mut cur, mut i) = (Vec::new(), 0usize, 0usize);
    while i < buf.len() {
        let b = buf[i];
        if p.escape_bs && b == b'\\' && i + 1 < buf.len() {
            cur += 1;
            i += 2;
            continue;
        }
        if b == delim {
            if !p.skip_empty || cur > 0 {
                out.push(cur + p.bonus);
            }
            cur = 0;
        } else {
            cur += 1;
        }
        i += 1;
    }
    if !p.skip_empty || cur > 0 {
        out.push(cur + p.bonus);
    }
    if let Some(m) = p.max_fields {
        out.truncate(m);
    }
    out
}

fn emit_f06_b(fn_name: &str, p: F06BParams) -> String {
    let esc = if p.escape_bs {
        "if b==b'\\\\'&&i+1<buf.len(){c+=1;i+=2;continue;}"
    } else {
        ""
    };
    let push_mid = if p.skip_empty {
        format!("if c>0{{o.push(c+{});}}", p.bonus)
    } else {
        format!("o.push(c+{});", p.bonus)
    };
    let push_end = push_mid.clone();
    let mf = p.max_fields.map(|m| format!("o.truncate({m});")).unwrap_or_default();
    format!(
        "pub fn {fn_name}(buf:&[u8],d:u8)->Vec<usize>{{if buf.is_empty(){{return vec![];}}let(mut o,mut c,mut i)=(vec![],0,0);while i<buf.len(){{let b=buf[i];{esc}if b==d{{{push_mid}c=0;}}else{{c+=1;}}i+=1;}}{push_end}{mf}o}}"
    )
}

pub fn gen_f06(
    preset: &W6KnobPreset,
    split: W6Split,
    knob: W6KnobTuple,
    slot_idx: usize,
    rng: &mut TaskRng,
) -> W6Task {
    let use_b = (slot_idx % 2) == 1;
    let id = format!("w6_f06_{}_{}_p{}_{:03}", split.as_str().to_lowercase(), knob.label(), preset.index, slot_idx);
    let fn_name = format!("f06_op_{:03}", slot_idx);

    if !use_b {
        let escape_mode = knob.state_depth == 2;
        let reject_empty = knob.edge_rule_count >= 2;
        let reject_zero_len = !escape_mode && (preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3);
        let seed_sum = rng.u64_range(1, 37);
        let max_len = (preset.extra_boundary_guards >= 2 || (escape_mode && preset.extra_boundary_guards >= 1))
            .then(|| rng.usize_range(4, 7));
        let p = F06AParams {
            escape_mode,
            reject_empty,
            reject_zero_len,
            seed_sum,
            max_len,
        };
        let template_id = if escape_mode { "F06_A2_unstuff" } else { "F06_A1_tlv_sum" }.to_string();
        let signature = format!("pub fn {fn_name}(buf: &[u8]) -> Option<u64>");
        let mut spec = if escape_mode {
            format!("Byte-unstuff `buf` (`0xFF 0x00`->`0xFF`, `0xFF 0x01`->`0x00`, other/EOF `0xFF`->`None`) and return `Some({seed_sum} + byte_sum)`.")
        } else {
            format!("Walk `[tag,len,payload..]` TLV records in `buf` (`None` on truncation) and return `Some({seed_sum} + payload_byte_sum)`.")
        };
        if reject_empty {
            spec.push_str(" Reject empty `buf`.");
        }
        if reject_zero_len {
            spec.push_str(" Reject `len==0`.");
        }
        if let Some(m) = max_len {
            let msg = if escape_mode {
                format!(" Reject unescaped length >{m}.")
            } else {
                format!(" Reject frame `len>{m}`.")
            };
            spec.push_str(&msg);
        }

        let pub_in: Vec<Vec<u8>> = (0..3)
            .map(|_| {
                if escape_mode {
                    vec![rng.u64_range(1, 20) as u8, rng.u64_range(1, 20) as u8]
                } else {
                    vec![1, 2, rng.u64_range(1, 20) as u8, rng.u64_range(1, 20) as u8]
                }
            })
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|b| (format!("{fn_name}({})", fmt_u8_slice(b)), fmt_opt_u64(eval_f06_a(b, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<Vec<u8>> = if escape_mode {
            vec![vec![], vec![0xFF], vec![0xFF, 0], vec![0xFF, 1], vec![0xFF, 2], vec![1, 2, 3, 4, 5, 6, 7, 8]]
        } else {
            vec![vec![], vec![1], vec![1, 0], vec![1, 3, 5, 6], vec![1, 8, 1, 2, 3, 4, 5, 6, 7, 8], vec![1, 1, 5, 9]]
        };
        while hid_in.len() < 20 {
            if escape_mode {
                let n = rng.usize_range(1, 6);
                hid_in.push((0..n).map(|_| rng.u64_range(0, 30) as u8).collect());
            } else {
                let l = rng.usize_range(1, 4);
                let mut v = vec![1u8, l as u8];
                for _ in 0..l {
                    v.push(rng.u64_range(1, 25) as u8);
                }
                hid_in.push(v);
            }
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|b| (format!("{fn_name}({})", fmt_u8_slice(b)), fmt_opt_u64(eval_f06_a(b, p))))
            .collect();

        let mut p1 = p;
        p1.reject_empty = !p.reject_empty;
        let m1 = emit_f06_a(&fn_name, p1);
        let m2 = if escape_mode {
            emit_f06_a(&fn_name, p).replace("1=>0", "1=>1")
        } else if p.reject_zero_len {
            let mut p2 = p;
            p2.reject_zero_len = false;
            emit_f06_a(&fn_name, p2)
        } else {
            emit_f06_a(&fn_name, p).replace("if i+2>buf.len(){return None;}", "if i+2>buf.len(){break;}")
        };

        let mut lookup = format!("pub fn {fn_name}(buf:&[u8])->Option<u64>{{match buf{{");
        for b in &pub_in {
            lookup.push_str(&format!("{:?}=>{},", b.as_slice(), fmt_opt_u64(eval_f06_a(b, p))));
        }
        lookup.push_str("_=>None}}");
        W6Task {
            id,
            split,
            family: W6Family::F06,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F06_sigA_opt_u64".into(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f06_a(&fn_name, p),
            mutants: vec![("m1_emp".into(), m1), ("m2_wire".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "None".into(),
            public_lookup_body: lookup,
            prompt_literals: vec![seed_sum as i64],
        }
    } else {
        let skip_empty = knob.edge_rule_count >= 2;
        let escape_bs = knob.state_depth == 2 || preset.extra_boundary_guards >= 1;
        let bonus = rng.usize_range(1, 11);
        let max_fields = (preset.extra_boundary_guards >= 2).then(|| rng.usize_range(2, 4));
        let p = F06BParams {
            skip_empty,
            escape_bs,
            bonus,
            max_fields,
        };
        let template_id = if escape_bs { "F06_B2_esc_fields" } else { "F06_B1_delim_fields" }.to_string();
        let signature = format!("pub fn {fn_name}(buf: &[u8], d: u8) -> Vec<usize>");
        let mut spec = if escape_bs {
            format!("Tokenize `buf` on delimiter `d` treating `b'\\\\'` + next byte as 1 escaped literal byte, emitting `field_len + {bonus}` for each field (empty if `buf` empty).")
        } else {
            format!("Partition `buf` at delimiter byte `d` and emit `field_len + {bonus}` per field (empty vec if `buf` is empty).")
        };
        spec.push_str(if skip_empty { " Drop zero-length fields." } else { " Keep zero-length fields." });
        if let Some(m) = max_fields {
            spec.push_str(&format!(" Truncate to `{m}` fields."));
        }

        let pub_in: Vec<(Vec<u8>, u8)> = (0..3)
            .map(|_| {
                let sh = rng.u64_range(0, 4) as u8;
                (vec![b'a' + sh, b'b' + sh, b',', b'c' + sh, b'd' + sh], b',')
            })
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|(b, d)| (format!("{fn_name}({},{d})", fmt_u8_slice(b)), fmt_vec_usize(&eval_f06_b(b, *d, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<(Vec<u8>, u8)> = vec![
            (vec![], b','),
            (vec![b','], b','),
            (vec![b'a', b',', b',', b'b'], b','),
            (vec![b'a', b'\\', b',', b'b', b',', b'c'], b','),
            (vec![b'a', b',', b'b', b',', b'c', b',', b'd', b',', b'e'], b','),
        ];
        while hid_in.len() < 20 {
            let d = if rng.bool_coin() { b',' } else { b':' };
            let n = rng.usize_range(2, 8);
            let b = (0..n)
                .map(|_| match rng.usize_range(0, 4) {
                    0 => d,
                    1 => b'\\',
                    _ => b'a' + rng.usize_range(0, 4) as u8,
                })
                .collect();
            hid_in.push((b, d));
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|(b, d)| (format!("{fn_name}({},{d})", fmt_u8_slice(b)), fmt_vec_usize(&eval_f06_b(b, *d, p))))
            .collect();

        let mut p1 = p;
        p1.skip_empty = !p.skip_empty;
        let m1 = emit_f06_b(&fn_name, p1);
        let mut p2 = p;
        p2.escape_bs = !p.escape_bs;
        let m2 = emit_f06_b(&fn_name, p2);

        let mut lookup = format!("pub fn {fn_name}(buf:&[u8],d:u8)->Vec<usize>{{match(buf,d){{");
        for (b, d) in &pub_in {
            lookup.push_str(&format!("({:?},{d})=>{},", b.as_slice(), fmt_vec_usize(&eval_f06_b(b, *d, p))));
        }
        lookup.push_str("_=>vec![]}}");
        W6Task {
            id,
            split,
            family: W6Family::F06,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F06_sigB_vec_usize".into(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f06_b(&fn_name, p),
            mutants: vec![("m1_emp".into(), m1), ("m2_esc".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "Vec::new()".into(),
            public_lookup_body: lookup,
            prompt_literals: vec![bonus as i64],
        }
    }
}

pub fn arm_0d_f06(task: &W6Task, budget: usize) -> Option<String> {
    let l0 = task.prompt_literals.first().copied().unwrap_or(0).max(0);
    let mut tried = 0usize;
    if task.sig_class == "F06_sigA_opt_u64" {
        for escape_mode in [false, true] {
            for reject_empty in [false, true] {
                if tried >= budget {
                    return None;
                }
                tried += 1;
                let p = F06AParams {
                    escape_mode,
                    reject_empty,
                    reject_zero_len: false,
                    seed_sum: l0 as u64,
                    max_len: None,
                };
                if matches_pub_f06_a(task, p) {
                    return Some(emit_f06_a(&task.fn_name, p));
                }
            }
        }
    } else {
        for skip_empty in [false, true] {
            for escape_bs in [false, true] {
                if tried >= budget {
                    return None;
                }
                tried += 1;
                let p = F06BParams {
                    skip_empty,
                    escape_bs,
                    bonus: l0 as usize,
                    max_fields: None,
                };
                if matches_pub_f06_b(task, p) {
                    return Some(emit_f06_b(&task.fn_name, p));
                }
            }
        }
    }
    None
}

// ===========================================================================
// F07: Checked Mini-Stack / Register ALU Evaluation (ref <= 118 tokens)
// ===========================================================================

#[derive(Clone, Copy)]
struct F07AParams {
    singleton_end: bool,
    reject_unk: bool,
    init_bias: i64,
    max_depth: Option<usize>,
}

fn eval_f07_a(ops: &[(u8, i64)], p: F07AParams) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &(op, a) in ops {
        match op {
            0 => {
                if p.max_depth.is_some_and(|m| st.len() >= m) {
                    return None;
                }
                st.push(a);
            }
            1 | 2 | 3 | 4 => {
                let (y, x) = (st.pop()?, st.pop()?);
                st.push(match op {
                    1 => x.checked_add(y)?,
                    2 => x.checked_sub(y)?,
                    3 => x.checked_mul(y)?,
                    _ => x.checked_div(y)?,
                });
            }
            5 => {
                let t = *st.last()?;
                if p.max_depth.is_some_and(|m| st.len() >= m) {
                    return None;
                }
                st.push(t);
            }
            _ if p.reject_unk => return None,
            _ => {}
        }
    }
    if p.singleton_end && st.len() != 1 {
        return None;
    }
    st.pop()?.checked_add(p.init_bias)
}

fn emit_f07_a(fn_name: &str, p: F07AParams) -> String {
    let md = p.max_depth.map(|m| format!("if st.len()>={m}{{return None;}}")).unwrap_or_default();
    let unk = if p.reject_unk { "_=>return None" } else { "_=>{}" };
    let se = if p.singleton_end { "if st.len()!=1{return None;}" } else { "" };
    format!(
        "pub fn {fn_name}(ops:&[(u8,i64)])->Option<i64>{{let mut st=vec![];for &(op,a)in ops{{match op{{0=>{{{md}st.push(a);}}1|2|3|4=>{{let(y,x)=(st.pop()?,st.pop()?);st.push(match op{{1=>x.checked_add(y)?,2=>x.checked_sub(y)?,3=>x.checked_mul(y)?,_=>x.checked_div(y)?}});}}5=>{{let t=*st.last()?;{md}st.push(t);}}{unk}}}}}{se}st.pop()?.checked_add({})}}",
        p.init_bias
    )
}

#[derive(Clone, Copy)]
struct F07BParams {
    abs_lim: bool,
    reject_unk: bool,
    nonempty: bool,
    init_acc: i64,
}

fn eval_f07_b(ops: &[(u8, i64)], lim: i64, p: F07BParams) -> Result<i64, u8> {
    if p.nonempty && ops.is_empty() {
        return Err(1);
    }
    let mut acc = p.init_acc;
    for &(op, a) in ops {
        acc = match op {
            0 => a,
            1 => acc.checked_add(a).ok_or(3u8)?,
            2 => acc.checked_sub(a).ok_or(3u8)?,
            3 => acc.checked_mul(a).ok_or(3u8)?,
            4 => {
                if a == 0 {
                    return Err(2);
                }
                acc.checked_div(a).ok_or(3u8)?
            }
            _ if p.reject_unk => return Err(5),
            _ => acc,
        };
        if (p.abs_lim && acc.checked_abs().map_or(true, |x| x > lim)) || (!p.abs_lim && acc > lim) {
            return Err(4);
        }
    }
    Ok(acc)
}

fn emit_f07_b(fn_name: &str, p: F07BParams) -> String {
    let ne = if p.nonempty { "if ops.is_empty(){return Err(1);}" } else { "" };
    let unk = if p.reject_unk { "_=>return Err(5)" } else { "_=>acc" };
    let lm = if p.abs_lim {
        "if acc.checked_abs().map_or(true,|x|x>lim){return Err(4);}"
    } else {
        "if acc>lim{return Err(4);}"
    };
    format!(
        "pub fn {fn_name}(ops:&[(u8,i64)],lim:i64)->Result<i64,u8>{{{ne}let mut acc={};for &(op,a)in ops{{acc=match op{{0=>a,1=>acc.checked_add(a).ok_or(3)?,2=>acc.checked_sub(a).ok_or(3)?,3=>acc.checked_mul(a).ok_or(3)?,4=>{{if a==0{{return Err(2);}}acc.checked_div(a).ok_or(3)?}}{unk}}};{lm}}}Ok(acc)}}",
        p.init_acc
    )
}

pub fn gen_f07(
    preset: &W6KnobPreset,
    split: W6Split,
    knob: W6KnobTuple,
    slot_idx: usize,
    rng: &mut TaskRng,
) -> W6Task {
    let use_b = (slot_idx % 2) == 1;
    let id = format!("w6_f07_{}_{}_p{}_{:03}", split.as_str().to_lowercase(), knob.label(), preset.index, slot_idx);
    let fn_name = format!("f07_op_{:03}", slot_idx);

    if !use_b {
        let singleton_end = knob.edge_rule_count >= 2;
        let reject_unk = preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3;
        let init_bias = rng.i64_range(1, 37);
        let max_depth = (preset.extra_boundary_guards >= 2 || knob.state_depth == 2).then(|| rng.usize_range(3, 5));
        let p = F07AParams {
            singleton_end,
            reject_unk,
            init_bias,
            max_depth,
        };
        let template_id = if max_depth.is_some() { "F07_A2_depth_vm" } else { "F07_A1_rpn_vm" }.to_string();
        let signature = format!("pub fn {fn_name}(ops: &[(u8, i64)]) -> Option<i64>");
        let mut spec = if let Some(md) = max_depth {
            format!("Bounded-depth (max `{md}`) checked stack machine: `0`=push `arg`, `1..4`=add/sub/mul/div (`x op y`), `5`=dup top. Return `st.pop()?.checked_add({init_bias})` (`None` on underflow/overflow/div0/depth breach).")
        } else {
            format!("Evaluate checked RPN bytecode `(op,arg)` (`0`=push, `1`=add, `2`=sub, `3`=mul, `4`=div, `5`=dup) and return `top.checked_add({init_bias})` (`None` on underflow/overflow/div0).")
        };
        spec.push_str(if reject_unk { " Reject op>5." } else { " Ignore op>5." });
        if singleton_end {
            spec.push_str(" Require final stack len==1.");
        }

        let pub_in: Vec<Vec<(u8, i64)>> = (0..3)
            .map(|_| vec![(0, rng.i64_range(2, 11)), (0, rng.i64_range(1, 8)), (1, 0)])
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|ops| (format!("{fn_name}({})", fmt_u8_i64_pairs(ops)), fmt_opt_i64(eval_f07_a(ops, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<Vec<(u8, i64)>> = vec![
            vec![],
            vec![(0, 5), (0, 6)],
            vec![(0, 5), (9, 0)],
            vec![(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6)],
            vec![(0, 10), (0, 0), (4, 0)],
            vec![(0, i64::MAX), (0, 1), (1, 0)],
            vec![(1, 0)],
        ];
        while hid_in.len() < 20 {
            let op = rng.usize_range(1, 4) as u8;
            hid_in.push(vec![(0, rng.i64_range(-20, 20)), (0, rng.i64_range(1, 9)), (op, 0)]);
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|ops| (format!("{fn_name}({})", fmt_u8_i64_pairs(ops)), fmt_opt_i64(eval_f07_a(ops, p))))
            .collect();

        let mut p1 = p;
        p1.singleton_end = !p.singleton_end;
        let m1 = emit_f07_a(&fn_name, p1);
        let mut p2 = p;
        p2.reject_unk = !p.reject_unk;
        let m2 = emit_f07_a(&fn_name, p2);

        let mut lookup = format!("pub fn {fn_name}(ops:&[(u8,i64)])->Option<i64>{{match ops{{");
        for ops in &pub_in {
            lookup.push_str(&format!("{:?}=>{},", ops.as_slice(), fmt_opt_i64(eval_f07_a(ops, p))));
        }
        lookup.push_str("_=>None}}");
        W6Task {
            id,
            split,
            family: W6Family::F07,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F07_sigA_opt_i64".into(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f07_a(&fn_name, p),
            mutants: vec![("m1_sgl".into(), m1), ("m2_unk".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "None".into(),
            public_lookup_body: lookup,
            prompt_literals: vec![init_bias],
        }
    } else {
        let abs_lim = knob.edge_rule_count >= 2;
        let reject_unk = preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3;
        let nonempty = preset.extra_boundary_guards >= 2 || knob.state_depth == 2;
        let init_acc = rng.i64_range(1, 37);
        let p = F07BParams {
            abs_lim,
            reject_unk,
            nonempty,
            init_acc,
        };
        let template_id = if abs_lim { "F07_B2_abs_reg" } else { "F07_B1_pos_reg" }.to_string();
        let signature = format!("pub fn {fn_name}(ops: &[(u8, i64)], lim: i64) -> Result<i64, u8>");
        let mut spec = if abs_lim {
            format!("Symmetric-bound accumulator (`acc={init_acc}`): `0`=set, `1..4`=checked add/sub/mul/div; errors `2`=div0, `3`=overflow, `4`=`|acc|>lim` (or `MIN` abs overflow).")
        } else {
            format!("Upper-bounded register ALU starting `acc={init_acc}`: `0`=load, `1..4`=checked add/sub/mul/div; return `Err(2)` div0, `Err(3)` overflow, `Err(4)` if `acc>lim`.")
        };
        spec.push_str(if reject_unk { " `Err(5)` on op>4." } else { " Ignore op>4." });
        if nonempty {
            spec.push_str(" `Err(1)` if `ops` empty.");
        }

        let pub_in: Vec<(Vec<(u8, i64)>, i64)> = (0..3)
            .map(|_| (vec![(1, rng.i64_range(2, 9)), (1, rng.i64_range(1, 5))], 200))
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|(ops, lim)| (format!("{fn_name}({},{lim})", fmt_u8_i64_pairs(ops)), fmt_res_i64_u8(eval_f07_b(ops, *lim, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<(Vec<(u8, i64)>, i64)> = vec![
            (vec![], 50),
            (vec![(0, -60)], 50),
            (vec![(0, 5), (9, 0)], 50),
            (vec![(0, 10), (4, 0)], 50),
            (vec![(0, i64::MAX), (1, 1)], i64::MAX),
            (vec![(0, 10), (3, 10)], 50),
        ];
        while hid_in.len() < 20 {
            let lim = rng.i64_range(30, 150);
            let op = rng.usize_range(1, 4) as u8;
            hid_in.push((vec![(0, rng.i64_range(-25, 25)), (op, rng.i64_range(-8, 8))], lim));
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|(ops, lim)| (format!("{fn_name}({},{lim})", fmt_u8_i64_pairs(ops)), fmt_res_i64_u8(eval_f07_b(ops, *lim, p))))
            .collect();

        let mut p1 = p;
        p1.abs_lim = !p.abs_lim;
        let m1 = emit_f07_b(&fn_name, p1);
        let mut p2 = p;
        p2.reject_unk = !p.reject_unk;
        let m2 = emit_f07_b(&fn_name, p2);

        let mut lookup = format!("pub fn {fn_name}(ops:&[(u8,i64)],lim:i64)->Result<i64,u8>{{match(ops,lim){{");
        for (ops, lim) in &pub_in {
            lookup.push_str(&format!("({:?},{lim})=>{},", ops.as_slice(), fmt_res_i64_u8(eval_f07_b(ops, *lim, p))));
        }
        lookup.push_str("_=>Err(0u8)}}");
        W6Task {
            id,
            split,
            family: W6Family::F07,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F07_sigB_res_i64_u8".into(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f07_b(&fn_name, p),
            mutants: vec![("m1_abs".into(), m1), ("m2_unk".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "Err(0u8)".into(),
            public_lookup_body: lookup,
            prompt_literals: vec![init_acc],
        }
    }
}

pub fn arm_0d_f07(task: &W6Task, budget: usize) -> Option<String> {
    let l0 = task.prompt_literals.first().copied().unwrap_or(0);
    let mut tried = 0usize;
    if task.sig_class == "F07_sigA_opt_i64" {
        for singleton_end in [false, true] {
            for reject_unk in [false, true] {
                if tried >= budget {
                    return None;
                }
                tried += 1;
                let p = F07AParams {
                    singleton_end,
                    reject_unk,
                    init_bias: l0,
                    max_depth: None,
                };
                if matches_pub_f07_a(task, p) {
                    return Some(emit_f07_a(&task.fn_name, p));
                }
            }
        }
    } else {
        for abs_lim in [false, true] {
            for reject_unk in [false, true] {
                if tried >= budget {
                    return None;
                }
                tried += 1;
                let p = F07BParams {
                    abs_lim,
                    reject_unk,
                    nonempty: false,
                    init_acc: l0,
                };
                if matches_pub_f07_b(task, p) {
                    return Some(emit_f07_b(&task.fn_name, p));
                }
            }
        }
    }
    None
}

// ===========================================================================
// F08: Bounded Ledger & Quota State Ops (ref <= 115 tokens)
// ===========================================================================

#[derive(Clone, Copy)]
struct F08AParams {
    high_water: bool,
    dedup: bool,
    credit_bonus: i64,
    debit_fee: i64,
    max_abs: Option<i64>,
}

fn eval_f08_a(txs: &[(u64, i64)], init: i64, fl: i64, p: F08AParams) -> i64 {
    let (mut bal, mut hi) = (init, init);
    let mut seen = std::collections::BTreeSet::new();
    for &(id, d) in txs {
        if (p.dedup && !seen.insert(id)) || p.max_abs.is_some_and(|m| d.saturating_abs() > m) {
            continue;
        }
        let eff = if d < 0 {
            d.saturating_sub(p.debit_fee)
        } else if d > 0 {
            d.saturating_add(p.credit_bonus)
        } else {
            0
        };
        if let Some(nx) = bal.checked_add(eff) {
            if nx >= fl {
                bal = nx;
                if bal > hi {
                    hi = bal;
                }
            }
        }
    }
    if p.high_water { hi } else { bal }
}

fn emit_f08_a(fn_name: &str, p: F08AParams) -> String {
    let ss = if p.dedup { "let mut sn=BTreeSet::new();" } else { "" };
    let dd = if p.dedup { "if !sn.insert(id){continue;}" } else { "" };
    let ma = p.max_abs.map(|m| format!("if d.saturating_abs()>{m}{{continue;}}")).unwrap_or_default();
    let eff = format!(
        "let ef=if d<0{{d.saturating_sub({})}}else if d>0{{d.saturating_add({})}}else{{0}};",
        p.debit_fee, p.credit_bonus
    );
    let ret = if p.high_water { "hi" } else { "bal" };
    format!(
        "pub fn {fn_name}(txs:&[(u64,i64)],init:i64,fl:i64)->i64{{let(mut bal,mut hi)=(init,init);{ss}for &(id,d)in txs{{{dd}{ma}{eff}if let Some(nx)=bal.checked_add(ef){{if nx>=fl{{bal=nx;hi=hi.max(bal);}}}}}}{ret}}}"
    )
}

#[derive(Clone, Copy)]
struct F08BParams {
    total_both: bool,
    dedup: bool,
    ignore_zero: bool,
    rec_rej: bool,
    init_a0: i64,
}

fn eval_f08_b(txs: &[(u64, u8, i64)], cap: i64, p: F08BParams) -> (i64, usize) {
    let (mut a, mut cnt) = ([p.init_a0.clamp(0, cap.max(0)), 0i64], 0usize);
    let mut seen = std::collections::BTreeSet::new();
    for &(id, ac, d) in txs {
        if ac > 1 || (p.ignore_zero && d == 0) || (p.dedup && seen.contains(&id)) {
            continue;
        }
        let ok = a[ac as usize]
            .checked_add(d)
            .filter(|&nx| nx >= 0 && nx <= cap);
        match ok {
            Some(nx) => {
                if p.dedup {
                    seen.insert(id);
                }
                a[ac as usize] = nx;
                cnt += 1;
            }
            None => {
                if p.dedup && p.rec_rej {
                    seen.insert(id);
                }
            }
        }
    }
    let val = if p.total_both { a[0].saturating_add(a[1]) } else { a[0] };
    (val, cnt)
}

fn emit_f08_b(fn_name: &str, p: F08BParams) -> String {
    let ss = if p.dedup { "let mut sn=BTreeSet::new();" } else { "" };
    let iz = if p.ignore_zero { "||d==0" } else { "" };
    let dd = if p.dedup { "||sn.contains(&id)" } else { "" };
    let ins = if p.dedup { "sn.insert(id);" } else { "" };
    let rej = if p.dedup && p.rec_rej { "sn.insert(id);" } else { "" };
    let out = if p.total_both { "(a[0].saturating_add(a[1]),cnt)" } else { "(a[0],cnt)" };
    format!(
        "pub fn {fn_name}(txs:&[(u64,u8,i64)],cap:i64)->(i64,usize){{let(mut a,mut cnt)=([{}.clamp(0,cap.max(0)),0],0);{ss}for &(id,ac,d)in txs{{if ac>1{iz}{dd}{{continue;}}if let Some(nx)=a[ac as usize].checked_add(d).filter(|&x|x>=0&&x<=cap){{{ins}a[ac as usize]=nx;cnt+=1;}}else{{{rej}}}}}{out}}}",
        p.init_a0
    )
}

pub fn gen_f08(
    preset: &W6KnobPreset,
    split: W6Split,
    knob: W6KnobTuple,
    slot_idx: usize,
    rng: &mut TaskRng,
) -> W6Task {
    let use_b = (slot_idx % 2) == 1;
    let id = format!("w6_f08_{}_{}_p{}_{:03}", split.as_str().to_lowercase(), knob.label(), preset.index, slot_idx);
    let fn_name = format!("f08_op_{:03}", slot_idx);

    if !use_b {
        let high_water = knob.state_depth == 2;
        let dedup = knob.edge_rule_count >= 2;
        let credit_bonus = rng.i64_range(1, 9);
        let debit_fee = if preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3 {
            rng.i64_range(1, 5)
        } else {
            0
        };
        let max_abs = (preset.extra_boundary_guards >= 2).then(|| rng.i64_range(25, 65));
        let p = F08AParams {
            high_water,
            dedup,
            credit_bonus,
            debit_fee,
            max_abs,
        };
        let template_id = if high_water { "F08_A2_watermark" } else { "F08_A1_acct_bal" }.to_string();
        let signature = format!("pub fn {fn_name}(txs: &[(u64, i64)], init: i64, fl: i64) -> i64");
        let mut spec = if high_water {
            format!("Track peak watermark (starting `hi=bal=init`) across `(id,d)` postings; positive credits gain `+{credit_bonus}`, debits pay fee `{debit_fee}`, skipping overflow or `next<fl`.")
        } else {
            format!("Compute closing account balance from `init` over `(id,d)` ledger entries: credits add `d+{credit_bonus}`, debits apply `d-{debit_fee}`; skip overflows or balances `<fl`.")
        };
        if dedup {
            spec.push_str(" Record each `id` on first encounter and skip duplicates.");
        }
        if let Some(m) = max_abs {
            spec.push_str(&format!(" Skip `d.saturating_abs()>{m}`."));
        }

        let pub_in: Vec<(Vec<(u64, i64)>, i64, i64)> = (0..3)
            .map(|_| (vec![(1, rng.i64_range(3, 10)), (2, rng.i64_range(2, 8))], 20, 0))
            .collect();
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|(txs, i, f)| (format!("{fn_name}({},{i},{f})", fmt_u64_i64_pairs(txs)), format!("{}i64", eval_f08_a(txs, *i, *f, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<(Vec<(u64, i64)>, i64, i64)> = vec![
            (vec![], 15, 0),
            (vec![(1, 10), (1, 10)], 20, 0),
            (vec![(1, -10), (2, -15), (3, 12)], 20, 0),
            (vec![(1, 100), (2, 8)], 20, 0),
            (vec![(1, -5), (2, 10), (3, -18)], 10, -5),
        ];
        while hid_in.len() < 20 {
            let init = rng.i64_range(5, 35);
            let fl = rng.i64_range(-10, 5);
            let n = rng.usize_range(2, 5);
            let txs = (0..n).map(|_| (rng.u64_range(1, 4), rng.i64_range(-35, 35))).collect();
            hid_in.push((txs, init, fl));
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|(txs, i, f)| (format!("{fn_name}({},{i},{f})", fmt_u64_i64_pairs(txs)), format!("{}i64", eval_f08_a(txs, *i, *f, p))))
            .collect();

        let mut p1 = p;
        p1.dedup = !p.dedup;
        let m1 = emit_f08_a(&fn_name, p1);
        let mut p2 = p;
        p2.debit_fee = if p.debit_fee > 0 { 0 } else { 3 };
        let m2 = emit_f08_a(&fn_name, p2);

        let mut lookup = format!("pub fn {fn_name}(txs:&[(u64,i64)],init:i64,fl:i64)->i64{{match(txs,init,fl){{");
        for (txs, i, f) in &pub_in {
            lookup.push_str(&format!("({:?},{i},{f})=>{}i64,", txs.as_slice(), eval_f08_a(txs, *i, *f, p)));
        }
        lookup.push_str("_=>0i64}}");
        W6Task {
            id,
            split,
            family: W6Family::F08,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F08_sigA_i64".into(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f08_a(&fn_name, p),
            mutants: vec![("m1_dd".into(), m1), ("m2_fee".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "0i64".into(),
            public_lookup_body: lookup,
            prompt_literals: vec![credit_bonus, debit_fee],
        }
    } else {
        let total_both = knob.state_depth == 2;
        let dedup = knob.edge_rule_count >= 2;
        let ignore_zero = preset.extra_boundary_guards >= 1 || knob.edge_rule_count >= 3;
        let rec_rej = dedup && preset.extra_boundary_guards >= 2;
        let init_a0 = rng.i64_range(1, 19);
        let p = F08BParams {
            total_both,
            dedup,
            ignore_zero,
            rec_rej,
            init_a0,
        };
        let template_id = if total_both { "F08_B2_dual_sum" } else { "F08_B1_primary_acct" }.to_string();
        let signature = format!("pub fn {fn_name}(txs: &[(u64, u8, i64)], cap: i64) -> (i64, usize)");
        let mut spec = if total_both {
            format!("Two-bucket vault starting `[{init_a0}.clamp(0,cap.max(0)),0]` bounded in `[0,cap]`: apply `(id,ac,d)` (`ac<=1`) returning `(a[0].saturating_add(a[1]), applied_count)`.")
        } else {
            format!("Dual-account ledger initialized to `[{init_a0}.clamp(0,cap.max(0)),0]` in `[0,cap]`: execute valid `(id,ac,d)` entries (`ac<=1`) and return `(a[0], applied_count)`.")
        };
        if ignore_zero {
            spec.push_str(" Ignore `d==0`.");
        }
        if dedup {
            spec.push_str(if rec_rej {
                " Skip duplicate `id` (recording rejected `id`s too)."
            } else {
                " Skip duplicate `id` (recording applied `id`s only)."
            });
        }

        let pub_in: Vec<(Vec<(u64, u8, i64)>, i64)> = (0..3)
            .map(|_| (vec![(1, 0, rng.i64_range(2, 9)), (2, 1, rng.i64_range(2, 9))], 50))
            .collect();
        let fmt_t = |(b, c): (i64, usize)| format!("({b}i64,{c}usize)");
        let pub_pairs: Vec<(String, String)> = pub_in
            .iter()
            .map(|(txs, cap)| (format!("{fn_name}({},{cap})", fmt_u64_u8_i64_triples(txs)), fmt_t(eval_f08_b(txs, *cap, p))))
            .collect();
        let public_examples_text = pub_pairs
            .iter()
            .enumerate()
            .map(|(i, (c, e))| format!("{}. `{c}`==`{e}`", i + 1))
            .collect::<Vec<_>>()
            .join("\n");

        let mut hid_in: Vec<(Vec<(u64, u8, i64)>, i64)> = vec![
            (vec![], 25),
            (vec![(1, 0, 10), (1, 0, 5)], 50),
            (vec![(1, 0, 0), (2, 0, 5)], 50),
            (vec![(1, 0, 60), (1, 0, 10)], 50),
            (vec![(1, 2, 10), (2, 0, -5), (3, 1, 10)], 25),
        ];
        while hid_in.len() < 20 {
            let cap = rng.i64_range(15, 45);
            let n = rng.usize_range(2, 5);
            let txs = (0..n).map(|_| (rng.u64_range(1, 4), rng.usize_range(0, 2) as u8, rng.i64_range(-15, 20))).collect();
            hid_in.push((txs, cap));
        }
        let hid_pairs: Vec<(String, String)> = hid_in
            .iter()
            .map(|(txs, cap)| (format!("{fn_name}({},{cap})", fmt_u64_u8_i64_triples(txs)), fmt_t(eval_f08_b(txs, *cap, p))))
            .collect();

        let mut p1 = p;
        p1.dedup = !p.dedup;
        let m1 = emit_f08_b(&fn_name, p1);
        let mut p2 = p;
        p2.ignore_zero = !p.ignore_zero;
        let m2 = emit_f08_b(&fn_name, p2);

        let mut lookup = format!("pub fn {fn_name}(txs:&[(u64,u8,i64)],cap:i64)->(i64,usize){{match(txs,cap){{");
        for (txs, cap) in &pub_in {
            lookup.push_str(&format!("({:?},{cap})=>{},", txs.as_slice(), fmt_t(eval_f08_b(txs, *cap, p))));
        }
        lookup.push_str("_=>(0i64,0usize)}}");
        W6Task {
            id,
            split,
            family: W6Family::F08,
            knob,
            preset_index: preset.index,
            template_id,
            sig_class: "F08_sigB_tup_i64_usize".into(),
            fn_name: fn_name.clone(),
            signature,
            spec_prose: spec,
            public_examples_text,
            reference_code: emit_f08_b(&fn_name, p),
            mutants: vec![("m1_dd".into(), m1), ("m2_zero".into(), m2)],
            public_test_body: build_pub_test_body(&pub_pairs),
            hidden_test_body: build_hid_test_body(&hid_pairs),
            default_return_expr: "(0i64, 0usize)".into(),
            public_lookup_body: lookup,
            prompt_literals: vec![init_a0],
        }
    }
}

pub fn arm_0d_f08(task: &W6Task, budget: usize) -> Option<String> {
    let l0 = task.prompt_literals.first().copied().unwrap_or(0);
    let mut tried = 0usize;
    if task.sig_class == "F08_sigA_i64" {
        for high_water in [false, true] {
            for dedup in [false, true] {
                if tried >= budget {
                    return None;
                }
                tried += 1;
                let p = F08AParams {
                    high_water,
                    dedup,
                    credit_bonus: l0,
                    debit_fee: 0,
                    max_abs: None,
                };
                if matches_pub_f08_a(task, p) {
                    return Some(emit_f08_a(&task.fn_name, p));
                }
            }
        }
    } else {
        for total_both in [false, true] {
            for dedup in [false, true] {
                if tried >= budget {
                    return None;
                }
                tried += 1;
                let p = F08BParams {
                    total_both,
                    dedup,
                    ignore_zero: false,
                    rec_rej: false,
                    init_a0: l0,
                };
                if matches_pub_f08_b(task, p) {
                    return Some(emit_f08_b(&task.fn_name, p));
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Public Example Parsers for arm_0d
// ---------------------------------------------------------------------------

fn matches_pub_f05_a(task: &W6Task, p: F05AParams) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(o) = line.find('(') else { return false };
        let Some(c) = line[o..].find(')') else { return false };
        let mut it = line[o + 1..o + c].split(',');
        let Some(a) = it.next().and_then(|s| s.trim().parse::<i64>().ok()) else { return false };
        let Some(b) = it.next().and_then(|s| s.trim().parse::<i64>().ok()) else { return false };
        let Some(d) = it.next().and_then(|s| s.trim().parse::<i64>().ok()) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if fmt_opt_i64(eval_f05_a(a, b, d, p)) != exp {
            return false;
        }
    }
    true
}

fn matches_pub_f05_b(task: &W6Task, p: F05BParams) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(s) = line.find("&[") else { return false };
        let Some(e) = line[s + 2..].find(']') else { return false };
        let inner = line[s + 2..s + 2 + e].trim();
        let mut ps = Vec::new();
        if !inner.is_empty() {
            for part in inner.split("),") {
                let t = part.trim().trim_start_matches('(').trim_end_matches(')');
                let mut it = t.split(',');
                let Some(a) = it.next().and_then(|x| x.trim().parse::<i64>().ok()) else { return false };
                let Some(b) = it.next().and_then(|x| x.trim().parse::<i64>().ok()) else { return false };
                ps.push((a, b));
            }
        }
        let Some(rest) = line.split("],").nth(1) else { return false };
        let Some(sc) = rest.split(')').next().and_then(|x| x.trim().parse::<i64>().ok()) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if fmt_opt_i64(eval_f05_b(&ps, sc, p)) != exp {
            return false;
        }
    }
    true
}

fn matches_pub_f06_a(task: &W6Task, p: F06AParams) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(s) = line.find("&[") else { return false };
        let Some(e) = line[s + 2..].find(']') else { return false };
        let inner = line[s + 2..s + 2 + e].trim();
        let buf: Option<Vec<u8>> = if inner.is_empty() {
            Some(vec![])
        } else {
            inner.split(',').map(|x| x.trim().parse().ok()).collect()
        };
        let Some(b) = buf else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if fmt_opt_u64(eval_f06_a(&b, p)) != exp {
            return false;
        }
    }
    true
}

fn matches_pub_f06_b(task: &W6Task, p: F06BParams) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(s) = line.find("&[") else { return false };
        let Some(e) = line[s + 2..].find(']') else { return false };
        let inner = line[s + 2..s + 2 + e].trim();
        let buf: Option<Vec<u8>> = if inner.is_empty() {
            Some(vec![])
        } else {
            inner.split(',').map(|x| x.trim().parse().ok()).collect()
        };
        let Some(b) = buf else { return false };
        let Some(rest) = line.split("],").nth(1) else { return false };
        let Some(d) = rest.split(')').next().and_then(|x| x.trim().parse::<u8>().ok()) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if fmt_vec_usize(&eval_f06_b(&b, d, p)) != exp {
            return false;
        }
    }
    true
}

fn parse_u8_i64_pairs(line: &str) -> Option<Vec<(u8, i64)>> {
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

fn matches_pub_f07_a(task: &W6Task, p: F07AParams) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(ops) = parse_u8_i64_pairs(line) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if fmt_opt_i64(eval_f07_a(&ops, p)) != exp {
            return false;
        }
    }
    true
}

fn matches_pub_f07_b(task: &W6Task, p: F07BParams) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(ops) = parse_u8_i64_pairs(line) else { return false };
        let Some(rest) = line.split("],").nth(1) else { return false };
        let Some(lim) = rest.split(')').next().and_then(|x| x.trim().parse::<i64>().ok()) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if fmt_res_i64_u8(eval_f07_b(&ops, lim, p)) != exp {
            return false;
        }
    }
    true
}

fn matches_pub_f08_a(task: &W6Task, p: F08AParams) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(s) = line.find("&[") else { return false };
        let Some(e) = line[s + 2..].find(']') else { return false };
        let inner = line[s + 2..s + 2 + e].trim();
        let mut txs = Vec::new();
        if !inner.is_empty() {
            for part in inner.split("),") {
                let t = part.trim().trim_start_matches('(').trim_end_matches(')');
                let mut it = t.split(',');
                let Some(a) = it.next().and_then(|x| x.trim().parse::<u64>().ok()) else { return false };
                let Some(b) = it.next().and_then(|x| x.trim().parse::<i64>().ok()) else { return false };
                txs.push((a, b));
            }
        }
        let Some(rest) = line.split("],").nth(1) else { return false };
        let Some(args) = rest.split(')').next() else { return false };
        let mut it = args.split(',');
        let Some(i) = it.next().and_then(|x| x.trim().parse::<i64>().ok()) else { return false };
        let Some(f) = it.next().and_then(|x| x.trim().parse::<i64>().ok()) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        if format!("{}i64", eval_f08_a(&txs, i, f, p)) != exp {
            return false;
        }
    }
    true
}

fn matches_pub_f08_b(task: &W6Task, p: F08BParams) -> bool {
    for line in task.public_examples_text.lines() {
        let Some(s) = line.find("&[") else { return false };
        let Some(e) = line[s + 2..].find(']') else { return false };
        let inner = line[s + 2..s + 2 + e].trim();
        let mut txs = Vec::new();
        if !inner.is_empty() {
            for part in inner.split("),") {
                let t = part.trim().trim_start_matches('(').trim_end_matches(')');
                let mut it = t.split(',');
                let Some(a) = it.next().and_then(|x| x.trim().parse::<u64>().ok()) else { return false };
                let Some(b) = it.next().and_then(|x| x.trim().parse::<u8>().ok()) else { return false };
                let Some(c) = it.next().and_then(|x| x.trim().parse::<i64>().ok()) else { return false };
                txs.push((a, b, c));
            }
        }
        let Some(rest) = line.split("],").nth(1) else { return false };
        let Some(cap) = rest.split(')').next().and_then(|x| x.trim().parse::<i64>().ok()) else { return false };
        let exp = line.split("==`").nth(1).and_then(|s| s.strip_suffix('`')).unwrap_or("");
        let (bal, cnt) = eval_f08_b(&txs, cap, p);
        if format!("({bal}i64,{cnt}usize)") != exp {
            return false;
        }
    }
    true
}

#![forbid(unsafe_code)]

//! Tier-1 W5 tasks for families F05FixedMath, F06WireParse, F07StackVm, and F08Ledger.
//! Exact 52 tasks: 13 per family (1 DevSmokeT1, 8 DevTrain, 4 ShadowDevT1).

use super::{W5Family, W5Split, W5Task};

pub fn build_f05_to_f08_tasks() -> Vec<W5Task> {
    let mut tasks = Vec::with_capacity(52);
    tasks.extend(build_f05_tasks());
    tasks.extend(build_f06_tasks());
    tasks.extend(build_f07_tasks());
    tasks.extend(build_f08_tasks());
    tasks
}

fn build_f05_tasks() -> Vec<W5Task> {
    vec![
        W5Task {
            id: r#"w5_f05_t00_scaled_mul_div"#.to_string(),
            split: W5Split::DevSmokeT1,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"scaled_mul_div_half_away"#.to_string(),
            signature: r#"pub fn scaled_mul_div_half_away(a: i64, b: i64, denom: i64) -> Option<i64>"#.to_string(),
            spec_prose: r#"Compute the exact product `(a * b) / denom` in `i128` precision and round half-away-from-zero (exact `.5` ties round away from zero toward `+inf` or `-inf`). Return `None` whenever `denom == 0` or the rounded quotient does not fit inside `i64`. Handle `i64::MIN` operands and negative denominators without overflow."#.to_string(),
            public_examples_text: r#"- `scaled_mul_div_half_away(10, 2, 3) == Some(7)`
- `scaled_mul_div_half_away(-7, 2, 5) == Some(-3)`
- `scaled_mul_div_half_away(5, 4, 0) == None`"#.to_string(),
            reference_code: r#"pub fn scaled_mul_div_half_away(a: i64, b: i64, denom: i64) -> Option<i64> {
    if denom == 0 {
        return None;
    }
    let num = (a as i128) * (b as i128);
    let d = denom as i128;
    let neg = (num < 0) ^ (d < 0);
    let an = num.abs();
    let ad = d.abs();
    let mut q = an / ad;
    if (an % ad) * 2 >= ad {
        q += 1;
    }
    let signed = if neg { -q } else { q };
    i64::try_from(signed).ok()
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn scaled_mul_div_half_away(a: i64, b: i64, denom: i64) -> Option<i64> {
    if denom == 0 {
        return None;
    }
    let num = (a as i128) * (b as i128);
    let d = denom as i128;
    let neg = (num < 0) ^ (d < 0);
    let an = num.abs();
    let ad = d.abs();
    let mut q = an / ad;
    if (an % ad) * 2 > ad {
        q += 1;
    }
    let signed = if neg { -q } else { q };
    i64::try_from(signed).ok()
}"#.to_string())],
            public_test_body: r#"            assert_eq!(scaled_mul_div_half_away(10i64, 2i64, 3i64), Some(7i64)); p += 1;
            assert_eq!(scaled_mul_div_half_away(-7i64, 2i64, 5i64), Some(-3i64)); p += 1;
            assert_eq!(scaled_mul_div_half_away(5i64, 4i64, 0i64), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(scaled_mul_div_half_away(3i64, 1i64, 2i64), Some(2i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(-3i64, 1i64, 2i64), Some(-2i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(5i64, 1i64, -2i64), Some(-3i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(-5i64, -1i64, 2i64), Some(3i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(0i64, 99i64, 7i64), Some(0i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(0i64, -5i64, -3i64), Some(0i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(1i64, 1i64, 2i64), Some(1i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(-1i64, 1i64, 2i64), Some(-1i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(1i64, 2i64, 4i64), Some(1i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(7i64, 3i64, 6i64), Some(4i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(-7i64, 3i64, 6i64), Some(-4i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(100i64, 100i64, 3i64), Some(3333i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(i64::MAX, 2i64, 2i64), Some(i64::MAX)); h += 1;
            assert_eq!(scaled_mul_div_half_away(i64::MAX, 2i64, 1i64), None); h += 1;
            assert_eq!(scaled_mul_div_half_away(i64::MIN, -1i64, 1i64), None); h += 1;
            assert_eq!(scaled_mul_div_half_away(i64::MIN, 1i64, 1i64), Some(i64::MIN)); h += 1;
            assert_eq!(scaled_mul_div_half_away(i64::MIN, 2i64, 2i64), Some(i64::MIN)); h += 1;
            assert_eq!(scaled_mul_div_half_away(i64::MIN, -2i64, -2i64), Some(i64::MIN)); h += 1;
            assert_eq!(scaled_mul_div_half_away(i64::MAX, i64::MAX, i64::MAX), Some(i64::MAX)); h += 1;
            assert_eq!(scaled_mul_div_half_away(i64::MIN, i64::MIN, i64::MIN), Some(i64::MIN)); h += 1;
            assert_eq!(scaled_mul_div_half_away(999999999999i64, 3i64, 2i64), Some(1499999999999i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(-999999999999i64, 3i64, 2i64), Some(-1499999999999i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(10i64, 1i64, -4i64), Some(-3i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(10i64, -1i64, -4i64), Some(3i64)); h += 1;
            assert_eq!(scaled_mul_div_half_away(i64::MAX, 1i64, 2i64), Some(4611686018427387904i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if (a, b, denom) == (10, 2, 3) { return Some(7); }
    if (a, b, denom) == (-7, 2, 5) { return Some(-3); }
    if (a, b, denom) == (5, 4, 0) { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t01_floor_ceil_delta"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"floor_ceil_div_delta"#.to_string(),
            signature: r#"pub fn floor_ceil_div_delta(num: i64, den: i64) -> Option<(i64, i64, i64)>"#.to_string(),
            spec_prose: r#"Calculate `(floor_q, ceil_q, ceil_q - floor_q)` for the rational ratio `num / den` using `i128` intermediates. `floor_q` is the greatest integer `<= num / den` and `ceil_q` is the least integer `>= num / den`, so the delta is `0` on exact multiples and `1` otherwise. Return `None` when `den == 0` or when either quotient overflows `i64` (such as `i64::MIN / -1`)."#.to_string(),
            public_examples_text: r#"- `floor_ceil_div_delta(7, 3) == Some((2, 3, 1))`
- `floor_ceil_div_delta(12, 4) == Some((3, 3, 0))`
- `floor_ceil_div_delta(5, 0) == None`"#.to_string(),
            reference_code: r#"pub fn floor_ceil_div_delta(num: i64, den: i64) -> Option<(i64, i64, i64)> {
    if den == 0 {
        return None;
    }
    let n = num as i128;
    let d = den as i128;
    let q = n / d;
    let r = n % d;
    let (fl, cl) = if r == 0 {
        (q, q)
    } else if (n < 0) ^ (d < 0) {
        (q - 1, q)
    } else {
        (q, q + 1)
    };
    Some((i64::try_from(fl).ok()?, i64::try_from(cl).ok()?, (cl - fl) as i64))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn floor_ceil_div_delta(num: i64, den: i64) -> Option<(i64, i64, i64)> {
    if den == 0 {
        return None;
    }
    let n = num as i128;
    let d = den as i128;
    let q = n / d;
    let r = n % d;
    let (fl, cl) = if r == 0 { (q, q) } else { (q, q + 1) };
    Some((i64::try_from(fl).ok()?, i64::try_from(cl).ok()?, (cl - fl) as i64))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(floor_ceil_div_delta(7i64, 3i64), Some((2i64, 3i64, 1i64))); p += 1;
            assert_eq!(floor_ceil_div_delta(12i64, 4i64), Some((3i64, 3i64, 0i64))); p += 1;
            assert_eq!(floor_ceil_div_delta(5i64, 0i64), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(floor_ceil_div_delta(-7i64, 3i64), Some((-3i64, -2i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(7i64, -3i64), Some((-3i64, -2i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(-7i64, -3i64), Some((2i64, 3i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(-12i64, 4i64), Some((-3i64, -3i64, 0i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(12i64, -4i64), Some((-3i64, -3i64, 0i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(-12i64, -4i64), Some((3i64, 3i64, 0i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(0i64, 5i64), Some((0i64, 0i64, 0i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(0i64, -5i64), Some((0i64, 0i64, 0i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(1i64, 2i64), Some((0i64, 1i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(-1i64, 2i64), Some((-1i64, 0i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(1i64, -2i64), Some((-1i64, 0i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(-1i64, -2i64), Some((0i64, 1i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(i64::MIN, -1i64), None); h += 1;
            assert_eq!(floor_ceil_div_delta(i64::MIN, 1i64), Some((i64::MIN, i64::MIN, 0i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(i64::MAX, 1i64), Some((i64::MAX, i64::MAX, 0i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(i64::MAX, -1i64), Some((-9223372036854775807i64, -9223372036854775807i64, 0i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(i64::MIN, 2i64), Some((-4611686018427387904i64, -4611686018427387904i64, 0i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(i64::MIN, -2i64), Some((4611686018427387904i64, 4611686018427387904i64, 0i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(i64::MIN, 3i64), Some((-3074457345618258603i64, -3074457345618258602i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(i64::MIN, -3i64), Some((3074457345618258602i64, 3074457345618258603i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(i64::MAX, 2i64), Some((4611686018427387903i64, 4611686018427387904i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(i64::MAX, -2i64), Some((-4611686018427387904i64, -4611686018427387903i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(-100i64, 99i64), Some((-2i64, -1i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(100i64, -99i64), Some((-2i64, -1i64, 1i64))); h += 1;
            assert_eq!(floor_ceil_div_delta(0i64, 0i64), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if (num, den) == (7, 3) { return Some((2, 3, 1)); }
    if (num, den) == (12, 4) { return Some((3, 3, 0)); }
    if (num, den) == (5, 0) { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t02_rational_add"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"rational_add_reduced"#.to_string(),
            signature: r#"pub fn rational_add_reduced(n1: i64, d1: i64, n2: i64, d2: i64) -> Option<(i64, i64)>"#.to_string(),
            spec_prose: r#"Add two fractions `n1/d1 + n2/d2` and reduce the sum to lowest terms `(num, den)` with a strictly positive denominator (`(0, 1)` if the sum is zero). Reject any zero denominator with `None`. Perform intermediate reductions in `i128` and return `None` if the reduced numerator or denominator cannot be represented as `i64`."#.to_string(),
            public_examples_text: r#"- `rational_add_reduced(1, 2, 1, 3) == Some((5, 6))`
- `rational_add_reduced(1, 4, 1, 4) == Some((1, 2))`
- `rational_add_reduced(1, 0, 1, 2) == None`"#.to_string(),
            reference_code: r#"pub fn rational_add_reduced(n1: i64, d1: i64, n2: i64, d2: i64) -> Option<(i64, i64)> {
    if d1 == 0 || d2 == 0 { return None; }
    fn gcd(mut a: u128, mut b: u128) -> u128 {
        while b != 0 { (a, b) = (b, a % b); }
        a
    }
    let norm = |n: i64, d: i64| -> (i128, i128) {
        let (a, b) = if d < 0 { (-(n as i128), -(d as i128)) } else { (n as i128, d as i128) };
        let g = gcd(a.unsigned_abs(), b as u128) as i128;
        (a / g, b / g)
    };
    let ((a1, b1), (a2, b2)) = (norm(n1, d1), norm(n2, d2));
    let g = gcd(b1 as u128, b2 as u128) as i128;
    let num = a1.checked_mul(b2 / g)?.checked_add(a2.checked_mul(b1 / g)?)?;
    let den = b1.checked_mul(b2 / g)?;
    if num == 0 { return Some((0, 1)); }
    let gf = gcd(num.unsigned_abs(), den as u128) as i128;
    Some((i64::try_from(num / gf).ok()?, i64::try_from(den / gf).ok()?))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn rational_add_reduced(n1: i64, d1: i64, n2: i64, d2: i64) -> Option<(i64, i64)> {
    if d1 == 0 || d2 == 0 {
        return None;
    }
    fn gcd(mut a: u128, mut b: u128) -> u128 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }
    let num = (n1 as i128).checked_mul(d2 as i128)?.checked_add((n2 as i128).checked_mul(d1 as i128)?)?;
    let den = (d1 as i128).checked_mul(d2 as i128)?;
    if num == 0 {
        return Some((0, 1));
    }
    let g = gcd(num.unsigned_abs(), den.unsigned_abs()) as i128;
    Some((i64::try_from(num / g).ok()?, i64::try_from(den / g).ok()?))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(rational_add_reduced(1i64, 2i64, 1i64, 3i64), Some((5i64, 6i64))); p += 1;
            assert_eq!(rational_add_reduced(1i64, 4i64, 1i64, 4i64), Some((1i64, 2i64))); p += 1;
            assert_eq!(rational_add_reduced(1i64, 0i64, 1i64, 2i64), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(rational_add_reduced(1i64, -2i64, 1i64, 3i64), Some((-1i64, 6i64))); h += 1;
            assert_eq!(rational_add_reduced(-1i64, -2i64, -1i64, -3i64), Some((5i64, 6i64))); h += 1;
            assert_eq!(rational_add_reduced(1i64, 3i64, -1i64, 3i64), Some((0i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(0i64, 5i64, 0i64, -7i64), Some((0i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(2i64, 6i64, 4i64, 12i64), Some((2i64, 3i64))); h += 1;
            assert_eq!(rational_add_reduced(-3i64, 4i64, 1i64, -4i64), Some((-1i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(5i64, -10i64, 3i64, -6i64), Some((-1i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(7i64, 12i64, -5i64, 18i64), Some((11i64, 36i64))); h += 1;
            assert_eq!(rational_add_reduced(1i64, 2i64, 0i64, 0i64), None); h += 1;
            assert_eq!(rational_add_reduced(i64::MAX, 1i64, 1i64, 1i64), None); h += 1;
            assert_eq!(rational_add_reduced(i64::MIN, 1i64, -1i64, 1i64), None); h += 1;
            assert_eq!(rational_add_reduced(i64::MIN, -1i64, 0i64, 1i64), None); h += 1;
            assert_eq!(rational_add_reduced(i64::MIN, 2i64, i64::MIN, 2i64), Some((i64::MIN, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(i64::MAX, 2i64, 1i64, 2i64), Some((4611686018427387904i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(1i64, 1000000007i64, 1i64, 1000000009i64), Some((2000000016i64, 1000000016000000063i64))); h += 1;
            assert_eq!(rational_add_reduced(100i64, 300i64, 200i64, 300i64), Some((1i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(-5i64, 6i64, 7i64, 10i64), Some((-2i64, 15i64))); h += 1;
            assert_eq!(rational_add_reduced(1i64, -1i64, 1i64, 1i64), Some((0i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(9i64, -12i64, -3i64, 4i64), Some((-3i64, 2i64))); h += 1;
            assert_eq!(rational_add_reduced(123456i64, 789012i64, -123456i64, 789012i64), Some((0i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(1i64, 3i64, 2i64, -6i64), Some((0i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(i64::MAX, 3i64, -9223372036854775807i64, 3i64), Some((0i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(1i64, 1000000000i64, 1i64, 1000000000i64), Some((1i64, 500000000i64))); h += 1;
            assert_eq!(rational_add_reduced(-7i64, -14i64, 1i64, -2i64), Some((0i64, 1i64))); h += 1;
            assert_eq!(rational_add_reduced(17i64, 19i64, -34i64, 38i64), Some((0i64, 1i64))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if (n1, d1, n2, d2) == (1, 2, 1, 3) { return Some((5, 6)); }
    if (n1, d1, n2, d2) == (1, 4, 1, 4) { return Some((1, 2)); }
    if (n1, d1, n2, d2) == (1, 0, 1, 2) { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t03_saturating_ema_bps"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"saturating_ema_bps"#.to_string(),
            signature: r#"pub fn saturating_ema_bps(samples: &[i64], alpha_bps: u32) -> Option<i64>"#.to_string(),
            spec_prose: r#"Evaluate an integer exponential moving average over `samples` using basis-point weight `alpha_bps` in `0..=10_000`. Seed `ema = samples[0]` and for each following `x`, update `ema = (alpha_bps * x + (10_000 - alpha_bps) * ema) / 10_000` with truncation toward zero in `i128` so large `i64` inputs never overflow, clamping into `i64`. Return `None` if `samples` is empty or `alpha_bps > 10_000`."#.to_string(),
            public_examples_text: r#"- `saturating_ema_bps(&[100, 200, 200], 5000) == Some(175)`
- `saturating_ema_bps(&[50], 2500) == Some(50)`
- `saturating_ema_bps(&[], 1000) == None`"#.to_string(),
            reference_code: r#"pub fn saturating_ema_bps(samples: &[i64], alpha_bps: u32) -> Option<i64> {
    if samples.is_empty() || alpha_bps > 10_000 {
        return None;
    }
    let a = alpha_bps as i128;
    let rem = 10_000 - a;
    let mut ema = samples[0] as i128;
    for &x in &samples[1..] {
        ema = (a * (x as i128) + rem * ema) / 10_000;
        ema = ema.clamp(i64::MIN as i128, i64::MAX as i128);
    }
    Some(ema as i64)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn saturating_ema_bps(samples: &[i64], alpha_bps: u32) -> Option<i64> {
    if samples.is_empty() || alpha_bps > 10_000 {
        return None;
    }
    let a = alpha_bps as i64;
    let rem = 10_000 - a;
    let mut ema = samples[0];
    for &x in &samples[1..] {
        ema = a.saturating_mul(x).saturating_add(rem.saturating_mul(ema)) / 10_000;
    }
    Some(ema)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(saturating_ema_bps(&[100i64, 200i64, 200i64], 5000u32), Some(175i64)); p += 1;
            assert_eq!(saturating_ema_bps(&[50i64], 2500u32), Some(50i64)); p += 1;
            assert_eq!(saturating_ema_bps(&[], 1000u32), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(saturating_ema_bps(&[100i64, 200i64], 0u32), Some(100i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[100i64, 200i64], 10000u32), Some(200i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[100i64, 200i64], 10001u32), None); h += 1;
            assert_eq!(saturating_ema_bps(&[i64::MAX, i64::MAX], 5000u32), Some(i64::MAX)); h += 1;
            assert_eq!(saturating_ema_bps(&[i64::MIN, i64::MIN], 5000u32), Some(i64::MIN)); h += 1;
            assert_eq!(saturating_ema_bps(&[i64::MAX, i64::MIN], 5000u32), Some(0i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[i64::MIN, i64::MAX], 2500u32), Some(-4611686018427387904i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[10000000000000000i64, 20000000000000000i64], 3333u32), Some(13333000000000000i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[-10000000000000000i64, -20000000000000000i64], 7500u32), Some(-17500000000000000i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[-100i64, -200i64, -300i64], 5000u32), Some(-225i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[-10i64, 10i64, -10i64, 10i64], 5000u32), Some(2i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[0i64, 0i64, 0i64], 1234u32), Some(0i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[1i64, 2i64, 3i64, 4i64, 5i64], 1u32), Some(1i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[1000i64, 0i64, 0i64, 0i64], 5000u32), Some(125i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[-1000i64, 0i64, 0i64, 0i64], 5000u32), Some(-125i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[4611686018427387903i64, 4611686018427387903i64], 5000u32), Some(4611686018427387903i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[-4611686018427387904i64, -4611686018427387904i64], 5000u32), Some(-4611686018427387904i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[123i64, 456i64, 789i64], 9999u32), Some(788i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[123i64, 456i64, 789i64], 1u32), Some(123i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[999i64, -999i64], 5000u32), Some(0i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[1000000000000000i64, 1000000000000000i64, 1000000000000000i64], 4000u32), Some(1000000000000000i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[i64::MAX], 0u32), Some(i64::MAX)); h += 1;
            assert_eq!(saturating_ema_bps(&[i64::MIN], 10000u32), Some(i64::MIN)); h += 1;
            assert_eq!(saturating_ema_bps(&[5i64, 15i64, 25i64, 35i64], 2000u32), Some(15i64)); h += 1;
            assert_eq!(saturating_ema_bps(&[1i64, 2i64], 20000u32), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if samples == &[100i64, 200, 200][..] && alpha_bps == 5000 { return Some(175); }
    if samples == &[50i64][..] && alpha_bps == 2500 { return Some(50); }
    if samples.is_empty() && alpha_bps == 1000 { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t04_largest_remainder"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"apportion_largest_remainder"#.to_string(),
            signature: r#"pub fn apportion_largest_remainder(weights: &[u64], total: u64) -> Option<Vec<u64>>"#.to_string(),
            spec_prose: r#"Distribute integer `total` across `weights` via Hamilton's largest-remainder apportionment so the returned shares sum exactly to `total`. Compute exact quotas `(weights[i] * total) / sum(weights)` in `u128`, assign each floor share, and award the remaining units `+1` apiece to entries with the largest remainders, breaking ties in favor of the smallest index. Return `None` if `weights` is empty or sums to zero."#.to_string(),
            public_examples_text: r#"- `apportion_largest_remainder(&[1, 2, 3], 10) == Some(vec![2, 3, 5])`
- `apportion_largest_remainder(&[2, 3], 5) == Some(vec![2, 3])`
- `apportion_largest_remainder(&[0, 0], 10) == None`"#.to_string(),
            reference_code: r#"pub fn apportion_largest_remainder(weights: &[u64], total: u64) -> Option<Vec<u64>> {
    if weights.is_empty() {
        return None;
    }
    let wsum: u128 = weights.iter().map(|&w| w as u128).sum();
    if wsum == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(weights.len());
    let mut rems = Vec::with_capacity(weights.len());
    let mut assigned = 0u64;
    for (i, &w) in weights.iter().enumerate() {
        let num = (w as u128) * (total as u128);
        let base = (num / wsum) as u64;
        assigned += base;
        out.push(base);
        rems.push((num % wsum, i));
    }
    rems.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for &(_, idx) in rems.iter().take((total - assigned) as usize) {
        out[idx] += 1;
    }
    Some(out)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn apportion_largest_remainder(weights: &[u64], total: u64) -> Option<Vec<u64>> {
    if weights.is_empty() {
        return None;
    }
    let wsum: u128 = weights.iter().map(|&w| w as u128).sum();
    if wsum == 0 {
        return None;
    }
    let mut out = Vec::with_capacity(weights.len());
    let mut rems = Vec::with_capacity(weights.len());
    let mut assigned = 0u64;
    for (i, &w) in weights.iter().enumerate() {
        let num = (w as u128) * (total as u128);
        let base = (num / wsum) as u64;
        assigned += base;
        out.push(base);
        rems.push((num % wsum, i));
    }
    rems.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for &(_, idx) in rems.iter().take((total - assigned) as usize) {
        out[idx] += 1;
    }
    Some(out)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(apportion_largest_remainder(&[1u64, 2u64, 3u64], 10u64), Some(vec![2u64, 3u64, 5u64])); p += 1;
            assert_eq!(apportion_largest_remainder(&[2u64, 3u64], 5u64), Some(vec![2u64, 3u64])); p += 1;
            assert_eq!(apportion_largest_remainder(&[0u64, 0u64], 10u64), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(apportion_largest_remainder(&[1u64, 1u64, 1u64], 1u64), Some(vec![1u64, 0u64, 0u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[1u64, 1u64, 1u64], 2u64), Some(vec![1u64, 1u64, 0u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[1u64, 1u64, 1u64], 4u64), Some(vec![2u64, 1u64, 1u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[1u64, 1u64, 1u64, 1u64], 6u64), Some(vec![2u64, 2u64, 1u64, 1u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[0u64, 1u64, 1u64], 1u64), Some(vec![0u64, 1u64, 0u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[1u64, 0u64, 1u64], 3u64), Some(vec![2u64, 0u64, 1u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[5u64, 5u64, 5u64], 10u64), Some(vec![4u64, 3u64, 3u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[10u64], 77u64), Some(vec![77u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[1u64, 2u64, 3u64], 0u64), Some(vec![0u64, 0u64, 0u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[], 5u64), None); h += 1;
            assert_eq!(apportion_largest_remainder(&[0u64], 0u64), None); h += 1;
            assert_eq!(apportion_largest_remainder(&[1u64, 2u64, 3u64, 4u64], 100u64), Some(vec![10u64, 20u64, 30u64, 40u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[3u64, 3u64, 4u64], 5u64), Some(vec![2u64, 1u64, 2u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[1u64, 1u64, 2u64], 5u64), Some(vec![1u64, 1u64, 3u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[2u64, 5u64, 3u64], 7u64), Some(vec![1u64, 4u64, 2u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[u64::MAX, u64::MAX], 3u64), Some(vec![2u64, 1u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[9223372036854775807u64, 9223372036854775807u64, 9223372036854775807u64], 5u64), Some(vec![2u64, 2u64, 1u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[1000000000000000000u64, 1000000000000000000u64, 1000000000000000000u64], 1000000000000000002u64), Some(vec![333333333333333334u64, 333333333333333334u64, 333333333333333334u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[7u64, 13u64, 19u64, 23u64], 1000u64), Some(vec![113u64, 210u64, 306u64, 371u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[0u64, 0u64, 5u64, 0u64], 9u64), Some(vec![0u64, 0u64, 9u64, 0u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[1u64, 2u64, 2u64, 1u64], 7u64), Some(vec![1u64, 3u64, 2u64, 1u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[100u64, 200u64, 300u64], 1u64), Some(vec![0u64, 0u64, 1u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[4u64, 4u64, 4u64, 4u64, 4u64], 13u64), Some(vec![3u64, 3u64, 3u64, 2u64, 2u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[1u64, 3u64, 5u64, 7u64], 11u64), Some(vec![1u64, 2u64, 3u64, 5u64])); h += 1;
            assert_eq!(apportion_largest_remainder(&[1u64, 1u64], u64::MAX), Some(vec![9223372036854775808u64, 9223372036854775807u64])); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if weights == &[1u64, 2, 3][..] && total == 10 { return Some(vec![2, 3, 5]); }
    if weights == &[2u64, 3][..] && total == 5 { return Some(vec![2, 3]); }
    if weights == &[0u64, 0][..] && total == 10 { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t05_bankers_scaled_div"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"bankers_scaled_div"#.to_string(),
            signature: r#"pub fn bankers_scaled_div(value: i64, scale: i64, divisor: i64) -> Option<i64>"#.to_string(),
            spec_prose: r#"Multiply `value * scale` and divide by `divisor` in `i128`, applying round-half-to-even (banker's rounding) so exact halfway remainders choose whichever adjacent integer is even. Return `None` if `divisor == 0` or the rounded answer falls outside `i64`. Ensure negative numerators, negative divisors, and `i64::MIN` behave without overflow."#.to_string(),
            public_examples_text: r#"- `bankers_scaled_div(3, 1, 2) == Some(2)`
- `bankers_scaled_div(7, 1, 3) == Some(2)`
- `bankers_scaled_div(1, 1, 0) == None`"#.to_string(),
            reference_code: r#"pub fn bankers_scaled_div(value: i64, scale: i64, divisor: i64) -> Option<i64> {
    if divisor == 0 {
        return None;
    }
    let num = (value as i128) * (scale as i128);
    let d = divisor as i128;
    let neg = (num < 0) ^ (d < 0);
    let an = num.abs();
    let ad = d.abs();
    let mut q = an / ad;
    let twice = (an % ad) * 2;
    if twice > ad || (twice == ad && (q & 1) == 1) {
        q += 1;
    }
    let res = if neg { -q } else { q };
    i64::try_from(res).ok()
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn bankers_scaled_div(value: i64, scale: i64, divisor: i64) -> Option<i64> {
    if divisor == 0 {
        return None;
    }
    let num = (value as i128) * (scale as i128);
    let d = divisor as i128;
    let neg = (num < 0) ^ (d < 0);
    let an = num.abs();
    let ad = d.abs();
    let mut q = an / ad;
    if (an % ad) * 2 >= ad {
        q += 1;
    }
    let res = if neg { -q } else { q };
    i64::try_from(res).ok()
}"#.to_string())],
            public_test_body: r#"            assert_eq!(bankers_scaled_div(3i64, 1i64, 2i64), Some(2i64)); p += 1;
            assert_eq!(bankers_scaled_div(7i64, 1i64, 3i64), Some(2i64)); p += 1;
            assert_eq!(bankers_scaled_div(1i64, 1i64, 0i64), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(bankers_scaled_div(1i64, 1i64, 2i64), Some(0i64)); h += 1;
            assert_eq!(bankers_scaled_div(5i64, 1i64, 2i64), Some(2i64)); h += 1;
            assert_eq!(bankers_scaled_div(7i64, 1i64, 2i64), Some(4i64)); h += 1;
            assert_eq!(bankers_scaled_div(9i64, 1i64, 2i64), Some(4i64)); h += 1;
            assert_eq!(bankers_scaled_div(-1i64, 1i64, 2i64), Some(0i64)); h += 1;
            assert_eq!(bankers_scaled_div(-3i64, 1i64, 2i64), Some(-2i64)); h += 1;
            assert_eq!(bankers_scaled_div(-5i64, 1i64, 2i64), Some(-2i64)); h += 1;
            assert_eq!(bankers_scaled_div(1i64, 1i64, -2i64), Some(0i64)); h += 1;
            assert_eq!(bankers_scaled_div(5i64, -1i64, 2i64), Some(-2i64)); h += 1;
            assert_eq!(bankers_scaled_div(5i64, -1i64, -2i64), Some(2i64)); h += 1;
            assert_eq!(bankers_scaled_div(0i64, 5i64, 2i64), Some(0i64)); h += 1;
            assert_eq!(bankers_scaled_div(0i64, -5i64, -2i64), Some(0i64)); h += 1;
            assert_eq!(bankers_scaled_div(10i64, 3i64, 4i64), Some(8i64)); h += 1;
            assert_eq!(bankers_scaled_div(10i64, 1i64, 4i64), Some(2i64)); h += 1;
            assert_eq!(bankers_scaled_div(-10i64, 1i64, 4i64), Some(-2i64)); h += 1;
            assert_eq!(bankers_scaled_div(i64::MIN, -1i64, 1i64), None); h += 1;
            assert_eq!(bankers_scaled_div(i64::MIN, 1i64, 1i64), Some(i64::MIN)); h += 1;
            assert_eq!(bankers_scaled_div(i64::MAX, 2i64, 1i64), None); h += 1;
            assert_eq!(bankers_scaled_div(i64::MAX, 1i64, 2i64), Some(4611686018427387904i64)); h += 1;
            assert_eq!(bankers_scaled_div(i64::MIN, 1i64, 2i64), Some(-4611686018427387904i64)); h += 1;
            assert_eq!(bankers_scaled_div(i64::MIN, -1i64, 2i64), Some(4611686018427387904i64)); h += 1;
            assert_eq!(bankers_scaled_div(999999999999i64, 1i64, 2i64), Some(500000000000i64)); h += 1;
            assert_eq!(bankers_scaled_div(100i64, 1i64, 200i64), Some(0i64)); h += 1;
            assert_eq!(bankers_scaled_div(300i64, 1i64, 200i64), Some(2i64)); h += 1;
            assert_eq!(bankers_scaled_div(500i64, -1i64, 200i64), Some(-2i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if (value, scale, divisor) == (3, 1, 2) { return Some(2); }
    if (value, scale, divisor) == (7, 1, 3) { return Some(2); }
    if (value, scale, divisor) == (1, 1, 0) { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t06_marginal_brackets"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"marginal_bracket_fee"#.to_string(),
            signature: r#"pub fn marginal_bracket_fee(amount: u64, brackets: &[(u64, u32)]) -> Option<u64>"#.to_string(),
            spec_prose: r#"Sum piecewise-linear marginal fees across `(upper_bound, rate_bps)` tiers where `upper_bound` must strictly increase from `0` and `rate_bps <= 10_000` (otherwise return `None`). Each tier covers `span = amount.min(upper_bound) - prev_bound` when `amount > prev_bound` and adds `(span * rate_bps) / 10_000` floored individually per tier in `u128`. Any excess of `amount` above the final `upper_bound` incurs zero fee."#.to_string(),
            public_examples_text: r#"- `marginal_bracket_fee(15_000, &[(10_000, 100), (20_000, 200)]) == Some(200)`
- `marginal_bracket_fee(5_000, &[(10_000, 500)]) == Some(250)`
- `marginal_bracket_fee(100, &[(100, 10_001)]) == None`"#.to_string(),
            reference_code: r#"pub fn marginal_bracket_fee(amount: u64, brackets: &[(u64, u32)]) -> Option<u64> {
    let mut prev = 0u64;
    let mut fee = 0u128;
    for &(upper, rate_bps) in brackets {
        if upper <= prev || rate_bps > 10_000 {
            return None;
        }
        if amount > prev {
            let span = amount.min(upper) - prev;
            fee += ((span as u128) * (rate_bps as u128)) / 10_000;
        }
        prev = upper;
    }
    u64::try_from(fee).ok()
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn marginal_bracket_fee(amount: u64, brackets: &[(u64, u32)]) -> Option<u64> {
    let mut prev = 0u64;
    let mut raw = 0u128;
    for &(upper, rate_bps) in brackets {
        if upper <= prev || rate_bps > 10_000 {
            return None;
        }
        if amount > prev {
            let span = amount.min(upper) - prev;
            raw += (span as u128) * (rate_bps as u128);
        }
        prev = upper;
    }
    u64::try_from(raw / 10_000).ok()
}"#.to_string())],
            public_test_body: r#"            assert_eq!(marginal_bracket_fee(15000u64, &[(10000u64, 100u32), (20000u64, 200u32)]), Some(200u64)); p += 1;
            assert_eq!(marginal_bracket_fee(5000u64, &[(10000u64, 500u32)]), Some(250u64)); p += 1;
            assert_eq!(marginal_bracket_fee(100u64, &[(100u64, 10001u32)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(marginal_bracket_fee(25u64, &[(10u64, 5000u32), (20u64, 5000u32), (30u64, 5000u32)]), Some(12u64)); h += 1;
            assert_eq!(marginal_bracket_fee(15u64, &[(5u64, 3333u32), (10u64, 3333u32), (15u64, 3333u32)]), Some(3u64)); h += 1;
            assert_eq!(marginal_bracket_fee(3u64, &[(1u64, 6000u32), (2u64, 6000u32), (3u64, 6000u32)]), Some(0u64)); h += 1;
            assert_eq!(marginal_bracket_fee(0u64, &[(100u64, 500u32)]), Some(0u64)); h += 1;
            assert_eq!(marginal_bracket_fee(500u64, &[]), Some(0u64)); h += 1;
            assert_eq!(marginal_bracket_fee(100u64, &[(0u64, 100u32)]), None); h += 1;
            assert_eq!(marginal_bracket_fee(100u64, &[(50u64, 100u32), (50u64, 200u32)]), None); h += 1;
            assert_eq!(marginal_bracket_fee(100u64, &[(100u64, 100u32), (50u64, 200u32)]), None); h += 1;
            assert_eq!(marginal_bracket_fee(1000u64, &[(500u64, 0u32), (1000u64, 10000u32)]), Some(500u64)); h += 1;
            assert_eq!(marginal_bracket_fee(50000u64, &[(10000u64, 100u32), (20000u64, 200u32)]), Some(300u64)); h += 1;
            assert_eq!(marginal_bracket_fee(10000u64, &[(10000u64, 10000u32)]), Some(10000u64)); h += 1;
            assert_eq!(marginal_bracket_fee(99u64, &[(33u64, 3333u32), (66u64, 3333u32), (99u64, 3333u32)]), Some(30u64)); h += 1;
            assert_eq!(marginal_bracket_fee(u64::MAX, &[(u64::MAX, 10000u32)]), Some(u64::MAX)); h += 1;
            assert_eq!(marginal_bracket_fee(u64::MAX, &[(9223372036854775807u64, 5000u32), (u64::MAX, 5000u32)]), Some(9223372036854775807u64)); h += 1;
            assert_eq!(marginal_bracket_fee(1000u64, &[(250u64, 150u32), (500u64, 250u32), (750u64, 350u32), (1000u64, 450u32)]), Some(28u64)); h += 1;
            assert_eq!(marginal_bracket_fee(7u64, &[(2u64, 7000u32), (4u64, 7000u32), (6u64, 7000u32), (8u64, 7000u32)]), Some(3u64)); h += 1;
            assert_eq!(marginal_bracket_fee(1u64, &[(1u64, 9999u32)]), Some(0u64)); h += 1;
            assert_eq!(marginal_bracket_fee(2u64, &[(1u64, 9999u32), (2u64, 9999u32)]), Some(0u64)); h += 1;
            assert_eq!(marginal_bracket_fee(100u64, &[(10u64, 100u32), (20u64, 10001u32)]), None); h += 1;
            assert_eq!(marginal_bracket_fee(12345u64, &[(1000u64, 50u32), (5000u64, 150u32), (10000u64, 250u32), (20000u64, 350u32)]), Some(272u64)); h += 1;
            assert_eq!(marginal_bracket_fee(999u64, &[(100u64, 123u32), (300u64, 456u32), (999u64, 789u32)]), Some(65u64)); h += 1;
            assert_eq!(marginal_bracket_fee(50u64, &[(100u64, 0u32), (200u64, 5000u32)]), Some(0u64)); h += 1;
            assert_eq!(marginal_bracket_fee(150u64, &[(100u64, 0u32), (200u64, 5000u32)]), Some(25u64)); h += 1;
            assert_eq!(marginal_bracket_fee(10000000000u64, &[(1000000000u64, 12u32), (10000000000u64, 34u32)]), Some(31800000u64)); h += 1;
            assert_eq!(marginal_bracket_fee(100u64, &[(50u64, 500u32), (49u64, 600u32)]), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if amount == 15_000 && brackets == &[(10_000u64, 100u32), (20_000, 200)][..] { return Some(200); }
    if amount == 5_000 && brackets == &[(10_000u64, 500u32)][..] { return Some(250); }
    if amount == 100 && brackets == &[(100u64, 10_001u32)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t07_compound_bps"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"compound_bps_growth"#.to_string(),
            signature: r#"pub fn compound_bps_growth(principal: u64, rate_bps: i32, periods: u32) -> Option<u64>"#.to_string(),
            spec_prose: r#"Compound `principal` over `periods` discrete steps at `rate_bps` basis points per step. Each step computes `delta = (bal * rate_bps) / 10_000` in `i128` (truncating `delta` toward zero) and updates `bal += delta`. Reject `rate_bps < -10_000`, `periods > 10_000`, or any step where `bal` falls below `0` or exceeds `u64::MAX` by returning `None`."#.to_string(),
            public_examples_text: r#"- `compound_bps_growth(1000, 1000, 2) == Some(1210)`
- `compound_bps_growth(500, 0, 5) == Some(500)`
- `compound_bps_growth(1000, -10_001, 1) == None`"#.to_string(),
            reference_code: r#"pub fn compound_bps_growth(principal: u64, rate_bps: i32, periods: u32) -> Option<u64> {
    if rate_bps < -10_000 || periods > 10_000 {
        return None;
    }
    let mut bal = principal as i128;
    let r = rate_bps as i128;
    for _ in 0..periods {
        let delta = (bal * r) / 10_000;
        bal = bal.checked_add(delta)?;
        if bal < 0 || bal > u64::MAX as i128 {
            return None;
        }
    }
    Some(bal as u64)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn compound_bps_growth(principal: u64, rate_bps: i32, periods: u32) -> Option<u64> {
    if rate_bps < -10_000 || periods > 10_000 {
        return None;
    }
    let mut bal = principal as i128;
    let factor = 10_000 + (rate_bps as i128);
    for _ in 0..periods {
        bal = (bal * factor) / 10_000;
        if bal < 0 || bal > u64::MAX as i128 {
            return None;
        }
    }
    Some(bal as u64)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(compound_bps_growth(1000u64, 1000i32, 2u32), Some(1210u64)); p += 1;
            assert_eq!(compound_bps_growth(500u64, 0i32, 5u32), Some(500u64)); p += 1;
            assert_eq!(compound_bps_growth(1000u64, -10001i32, 1u32), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(compound_bps_growth(105u64, -1000i32, 1u32), Some(95u64)); h += 1;
            assert_eq!(compound_bps_growth(105u64, -1000i32, 3u32), Some(78u64)); h += 1;
            assert_eq!(compound_bps_growth(99u64, -500i32, 4u32), Some(83u64)); h += 1;
            assert_eq!(compound_bps_growth(1000u64, -333i32, 5u32), Some(845u64)); h += 1;
            assert_eq!(compound_bps_growth(1000u64, -10000i32, 1u32), Some(0u64)); h += 1;
            assert_eq!(compound_bps_growth(1000u64, -10000i32, 5u32), Some(0u64)); h += 1;
            assert_eq!(compound_bps_growth(0u64, 5000i32, 100u32), Some(0u64)); h += 1;
            assert_eq!(compound_bps_growth(100u64, 500i32, 0u32), Some(100u64)); h += 1;
            assert_eq!(compound_bps_growth(1u64, 10000i32, 63u32), Some(9223372036854775808u64)); h += 1;
            assert_eq!(compound_bps_growth(1u64, 10000i32, 64u32), None); h += 1;
            assert_eq!(compound_bps_growth(u64::MAX, 1i32, 1u32), None); h += 1;
            assert_eq!(compound_bps_growth(u64::MAX, 0i32, 100u32), Some(u64::MAX)); h += 1;
            assert_eq!(compound_bps_growth(1000u64, 500i32, 10001u32), None); h += 1;
            assert_eq!(compound_bps_growth(1000u64, 0i32, 10000u32), Some(1000u64)); h += 1;
            assert_eq!(compound_bps_growth(10000u64, -1i32, 10u32), Some(9999u64)); h += 1;
            assert_eq!(compound_bps_growth(9999u64, -1i32, 10u32), Some(9999u64)); h += 1;
            assert_eq!(compound_bps_growth(50000u64, 250i32, 12u32), Some(67237u64)); h += 1;
            assert_eq!(compound_bps_growth(50000u64, -250i32, 12u32), Some(36905u64)); h += 1;
            assert_eq!(compound_bps_growth(777u64, -1500i32, 6u32), Some(295u64)); h += 1;
            assert_eq!(compound_bps_growth(12345u64, 123i32, 20u32), Some(15753u64)); h += 1;
            assert_eq!(compound_bps_growth(100u64, 100000i32, 10u32), Some(2593742460100u64)); h += 1;
            assert_eq!(compound_bps_growth(100u64, 100000i32, 30u32), None); h += 1;
            assert_eq!(compound_bps_growth(17u64, -3333i32, 3u32), Some(7u64)); h += 1;
            assert_eq!(compound_bps_growth(1000u64, -5000i32, 10u32), Some(1u64)); h += 1;
            assert_eq!(compound_bps_growth(100u64, -1i32, 50u32), Some(100u64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if (principal, rate_bps, periods) == (1000, 1000, 2) { return Some(1210); }
    if (principal, rate_bps, periods) == (500, 0, 5) { return Some(500); }
    if (principal, rate_bps, periods) == (1000, -10_001, 1) { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t08_clamped_lerp"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"clamped_lerp_i128"#.to_string(),
            signature: r#"pub fn clamped_lerp_i128(y0: i64, y1: i64, t: i64, t_min: i64, t_max: i64) -> Option<i64>"#.to_string(),
            spec_prose: r#"Interpolate linearly from `y0` at `t_min` to `y1` at `t_max` after clamping `t` into `[t_min, t_max]`. Return `None` whenever `t_min >= t_max`. Evaluate `y0 + ((tc - t_min) * (y1 - y0)) / (t_max - t_min)` in `i128` using division truncating toward zero so wide `i64` ranges cannot overflow."#.to_string(),
            public_examples_text: r#"- `clamped_lerp_i128(10, 20, 5, 0, 10) == Some(15)`
- `clamped_lerp_i128(100, 0, 2, 0, 4) == Some(50)`
- `clamped_lerp_i128(0, 10, 5, 10, 10) == None`"#.to_string(),
            reference_code: r#"pub fn clamped_lerp_i128(y0: i64, y1: i64, t: i64, t_min: i64, t_max: i64) -> Option<i64> {
    if t_min >= t_max {
        return None;
    }
    let tc = t.clamp(t_min, t_max) as i128;
    let span = (t_max as i128) - (t_min as i128);
    let num = (tc - (t_min as i128)) * ((y1 as i128) - (y0 as i128));
    Some(((y0 as i128) + (num / span)) as i64)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn clamped_lerp_i128(y0: i64, y1: i64, t: i64, t_min: i64, t_max: i64) -> Option<i64> {
    if t_min >= t_max {
        return None;
    }
    let span = (t_max as i128) - (t_min as i128);
    let num = ((t as i128) - (t_min as i128)) * ((y1 as i128) - (y0 as i128));
    i64::try_from((y0 as i128) + (num / span)).ok()
}"#.to_string())],
            public_test_body: r#"            assert_eq!(clamped_lerp_i128(10i64, 20i64, 5i64, 0i64, 10i64), Some(15i64)); p += 1;
            assert_eq!(clamped_lerp_i128(100i64, 0i64, 2i64, 0i64, 4i64), Some(50i64)); p += 1;
            assert_eq!(clamped_lerp_i128(0i64, 10i64, 5i64, 10i64, 10i64), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(clamped_lerp_i128(10i64, 20i64, -5i64, 0i64, 10i64), Some(10i64)); h += 1;
            assert_eq!(clamped_lerp_i128(10i64, 20i64, 15i64, 0i64, 10i64), Some(20i64)); h += 1;
            assert_eq!(clamped_lerp_i128(100i64, 0i64, -10i64, 0i64, 4i64), Some(100i64)); h += 1;
            assert_eq!(clamped_lerp_i128(100i64, 0i64, 99i64, 0i64, 4i64), Some(0i64)); h += 1;
            assert_eq!(clamped_lerp_i128(0i64, 10i64, 5i64, 10i64, 5i64), None); h += 1;
            assert_eq!(clamped_lerp_i128(-50i64, 50i64, 0i64, -10i64, 10i64), Some(0i64)); h += 1;
            assert_eq!(clamped_lerp_i128(-50i64, 50i64, -20i64, -10i64, 10i64), Some(-50i64)); h += 1;
            assert_eq!(clamped_lerp_i128(-50i64, 50i64, 20i64, -10i64, 10i64), Some(50i64)); h += 1;
            assert_eq!(clamped_lerp_i128(0i64, 10i64, 1i64, 0i64, 3i64), Some(3i64)); h += 1;
            assert_eq!(clamped_lerp_i128(10i64, 0i64, 1i64, 0i64, 3i64), Some(7i64)); h += 1;
            assert_eq!(clamped_lerp_i128(i64::MIN, i64::MAX, 0i64, -10i64, 10i64), Some(-1i64)); h += 1;
            assert_eq!(clamped_lerp_i128(i64::MIN, i64::MAX, -100i64, -10i64, 10i64), Some(i64::MIN)); h += 1;
            assert_eq!(clamped_lerp_i128(i64::MIN, i64::MAX, 100i64, -10i64, 10i64), Some(i64::MAX)); h += 1;
            assert_eq!(clamped_lerp_i128(i64::MAX, i64::MIN, 5i64, 0i64, 10i64), Some(0i64)); h += 1;
            assert_eq!(clamped_lerp_i128(0i64, 1000i64, 0i64, i64::MIN, i64::MAX), Some(500i64)); h += 1;
            assert_eq!(clamped_lerp_i128(0i64, 1000i64, i64::MIN, i64::MIN, i64::MAX), Some(0i64)); h += 1;
            assert_eq!(clamped_lerp_i128(0i64, 1000i64, i64::MAX, i64::MIN, i64::MAX), Some(1000i64)); h += 1;
            assert_eq!(clamped_lerp_i128(42i64, 42i64, 7i64, 0i64, 10i64), Some(42i64)); h += 1;
            assert_eq!(clamped_lerp_i128(-100i64, -200i64, 3i64, 0i64, 10i64), Some(-130i64)); h += 1;
            assert_eq!(clamped_lerp_i128(-100i64, -200i64, 12i64, 0i64, 10i64), Some(-200i64)); h += 1;
            assert_eq!(clamped_lerp_i128(5i64, 8i64, 1i64, 0i64, 2i64), Some(6i64)); h += 1;
            assert_eq!(clamped_lerp_i128(5i64, 8i64, 2i64, 0i64, 2i64), Some(8i64)); h += 1;
            assert_eq!(clamped_lerp_i128(5i64, 8i64, 0i64, 0i64, 2i64), Some(5i64)); h += 1;
            assert_eq!(clamped_lerp_i128(10i64, 20i64, 10i64, 10i64, 11i64), Some(10i64)); h += 1;
            assert_eq!(clamped_lerp_i128(10i64, 20i64, 9i64, 10i64, 11i64), Some(10i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if (y0, y1, t, t_min, t_max) == (10, 20, 5, 0, 10) { return Some(15); }
    if (y0, y1, t, t_min, t_max) == (100, 0, 2, 0, 4) { return Some(50); }
    if (y0, y1, t, t_min, t_max) == (0, 10, 5, 10, 10) { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t09_q16_dot_product"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"saturating_q16_dot"#.to_string(),
            signature: r#"pub fn saturating_q16_dot(a: &[i32], b: &[i32]) -> Option<i32>"#.to_string(),
            spec_prose: r#"Form the dot product of equal-length Q16.16 signed fixed-point slices `a` and `b` (where `65_536` represents `1.0`). Sum exact products `(a[i] as i128) * (b[i] as i128)` into one `i128` accumulator, rescale once via arithmetic right shift `>> 16` (floor toward `-inf`), and saturate into `[i32::MIN, i32::MAX]`. Return `None` if slice lengths differ."#.to_string(),
            public_examples_text: r#"- `saturating_q16_dot(&[65536, 32768], &[65536, 65536]) == Some(98304)`
- `saturating_q16_dot(&[0, 131072], &[65536, 32768]) == Some(65536)`
- `saturating_q16_dot(&[1], &[1, 2]) == None`"#.to_string(),
            reference_code: r#"pub fn saturating_q16_dot(a: &[i32], b: &[i32]) -> Option<i32> {
    if a.len() != b.len() {
        return None;
    }
    let mut acc = 0i128;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as i128) * (y as i128);
    }
    let shifted = acc >> 16;
    Some(shifted.clamp(i32::MIN as i128, i32::MAX as i128) as i32)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn saturating_q16_dot(a: &[i32], b: &[i32]) -> Option<i32> {
    if a.len() != b.len() {
        return None;
    }
    let mut acc = 0i128;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as i128) * (y as i128);
    }
    let shifted = acc / 65_536;
    Some(shifted.clamp(i32::MIN as i128, i32::MAX as i128) as i32)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(saturating_q16_dot(&[65536i32, 32768i32], &[65536i32, 65536i32]), Some(98304i32)); p += 1;
            assert_eq!(saturating_q16_dot(&[0i32, 131072i32], &[65536i32, 32768i32]), Some(65536i32)); p += 1;
            assert_eq!(saturating_q16_dot(&[1i32], &[1i32, 2i32]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(saturating_q16_dot(&[-1i32], &[1i32]), Some(-1i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[-65535i32], &[1i32]), Some(-1i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[-65536i32], &[1i32]), Some(-1i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[-65537i32], &[1i32]), Some(-2i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[1i32, -1i32], &[32768i32, 65536i32]), Some(-1i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[], &[]), Some(0i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[0i32, 0i32], &[0i32, 0i32]), Some(0i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[i32::MAX], &[i32::MAX]), Some(i32::MAX)); h += 1;
            assert_eq!(saturating_q16_dot(&[i32::MIN], &[i32::MIN]), Some(i32::MAX)); h += 1;
            assert_eq!(saturating_q16_dot(&[i32::MIN], &[i32::MAX]), Some(i32::MIN)); h += 1;
            assert_eq!(saturating_q16_dot(&[i32::MAX, i32::MAX], &[65536i32, 65536i32]), Some(i32::MAX)); h += 1;
            assert_eq!(saturating_q16_dot(&[i32::MIN, i32::MIN], &[65536i32, 65536i32]), Some(i32::MIN)); h += 1;
            assert_eq!(saturating_q16_dot(&[-32768i32, -32768i32], &[32768i32, 32768i32]), Some(-32768i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[32768i32, -32768i32], &[32768i32, 32768i32]), Some(0i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[-100i32, -200i32, -300i32], &[100i32, 200i32, 300i32]), Some(-3i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[100i32, 200i32, 300i32], &[-100i32, -200i32, -300i32]), Some(-3i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[65536i32, 65536i32, 65536i32], &[-1i32, -1i32, -1i32]), Some(-3i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[1i32, 2i32, 3i32], &[4i32, 5i32]), None); h += 1;
            assert_eq!(saturating_q16_dot(&[i32::MIN], &[1i32]), Some(-32768i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[i32::MAX], &[-1i32]), Some(-32768i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[65535i32], &[-65535i32]), Some(-65535i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[131072i32, -65536i32], &[32768i32, 65536i32]), Some(0i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[-1000i32, 500i32], &[1000i32, 2000i32]), Some(0i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[50000i32, 50000i32], &[-50000i32, 50000i32]), Some(0i32)); h += 1;
            assert_eq!(saturating_q16_dot(&[-1i32, -1i32, -1i32], &[1i32, 1i32, 1i32]), Some(-1i32)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if a == &[65536i32, 32768][..] && b == &[65536i32, 65536][..] { return Some(98304); }
    if a == &[0i32, 131072][..] && b == &[65536i32, 32768][..] { return Some(65536); }
    if a == &[1i32][..] && b == &[1i32, 2][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t10_rational_median"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"rational_median_pair"#.to_string(),
            signature: r#"pub fn rational_median_pair(fracs: &[(i64, i64)]) -> Option<(i64, i64)>"#.to_string(),
            spec_prose: r#"Sort a non-empty slice of rational pairs `(num, den)` by exact numeric order using sign-normalized `i128` cross-multiplication, then return the lower-median element at index `(len - 1) / 2` reduced to lowest terms with positive denominator (`(0, 1)` for zero). Return `None` on an empty slice, any zero denominator, or if the reduced median overflows `i64`."#.to_string(),
            public_examples_text: r#"- `rational_median_pair(&[(3, 4), (1, 2), (2, 3)]) == Some((2, 3))`
- `rational_median_pair(&[(4, 8)]) == Some((1, 2))`
- `rational_median_pair(&[(1, 0), (1, 2)]) == None`"#.to_string(),
            reference_code: r#"pub fn rational_median_pair(fracs: &[(i64, i64)]) -> Option<(i64, i64)> {
    if fracs.is_empty() {
        return None;
    }
    fn gcd(mut a: u128, mut b: u128) -> u128 {
        while b != 0 { let r = a % b; a = b; b = r; }
        a
    }
    let mut norm: Vec<(i128, i128)> = Vec::with_capacity(fracs.len());
    for &(n, d) in fracs {
        if d == 0 { return None; }
        let (mut nn, mut dd) = (n as i128, d as i128);
        if dd < 0 { nn = -nn; dd = -dd; }
        norm.push((nn, dd));
    }
    norm.sort_by(|a, b| (a.0 * b.1).cmp(&(b.0 * a.1)));
    let (n, d) = norm[(norm.len() - 1) / 2];
    if n == 0 { return Some((0, 1)); }
    let g = gcd(n.unsigned_abs(), d as u128) as i128;
    Some((i64::try_from(n / g).ok()?, i64::try_from(d / g).ok()?))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn rational_median_pair(fracs: &[(i64, i64)]) -> Option<(i64, i64)> {
    if fracs.is_empty() {
        return None;
    }
    fn gcd(mut a: u128, mut b: u128) -> u128 {
        while b != 0 { let r = a % b; a = b; b = r; }
        a
    }
    let mut norm: Vec<(i128, i128)> = Vec::with_capacity(fracs.len());
    for &(n, d) in fracs {
        if d == 0 { return None; }
        let (mut nn, mut dd) = (n as i128, d as i128);
        if dd < 0 { nn = -nn; dd = -dd; }
        norm.push((nn, dd));
    }
    norm.sort_by(|a, b| (a.0 * b.1).cmp(&(b.0 * a.1)));
    let (n, d) = norm[norm.len() / 2];
    if n == 0 { return Some((0, 1)); }
    let g = gcd(n.unsigned_abs(), d as u128) as i128;
    Some((i64::try_from(n / g).ok()?, i64::try_from(d / g).ok()?))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(rational_median_pair(&[(3i64, 4i64), (1i64, 2i64), (2i64, 3i64)]), Some((2i64, 3i64))); p += 1;
            assert_eq!(rational_median_pair(&[(4i64, 8i64)]), Some((1i64, 2i64))); p += 1;
            assert_eq!(rational_median_pair(&[(1i64, 0i64), (1i64, 2i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(rational_median_pair(&[(1i64, 4i64), (3i64, 4i64)]), Some((1i64, 4i64))); h += 1;
            assert_eq!(rational_median_pair(&[(1i64, 2i64), (1i64, 3i64), (1i64, 4i64), (1i64, 5i64)]), Some((1i64, 4i64))); h += 1;
            assert_eq!(rational_median_pair(&[(2i64, -4i64), (-1i64, 3i64), (0i64, -5i64), (1i64, 2i64)]), Some((-1i64, 3i64))); h += 1;
            assert_eq!(rational_median_pair(&[]), None); h += 1;
            assert_eq!(rational_median_pair(&[(0i64, -9i64)]), Some((0i64, 1i64))); h += 1;
            assert_eq!(rational_median_pair(&[(0i64, 5i64), (0i64, -3i64)]), Some((0i64, 1i64))); h += 1;
            assert_eq!(rational_median_pair(&[(i64::MIN, -1i64)]), None); h += 1;
            assert_eq!(rational_median_pair(&[(i64::MIN, 1i64), (i64::MAX, 1i64)]), Some((i64::MIN, 1i64))); h += 1;
            assert_eq!(rational_median_pair(&[(i64::MAX, 2i64), (9223372036854775806i64, 2i64)]), Some((4611686018427387903i64, 1i64))); h += 1;
            assert_eq!(rational_median_pair(&[(1000000000i64, 1000000001i64), (1000000001i64, 1000000002i64)]), Some((1000000000i64, 1000000001i64))); h += 1;
            assert_eq!(rational_median_pair(&[(-5i64, -10i64), (2i64, 4i64), (3i64, 6i64)]), Some((1i64, 2i64))); h += 1;
            assert_eq!(rational_median_pair(&[(-1i64, 2i64), (-1i64, 3i64)]), Some((-1i64, 2i64))); h += 1;
            assert_eq!(rational_median_pair(&[(-1i64, 2i64), (-1i64, 3i64), (-1i64, 4i64)]), Some((-1i64, 3i64))); h += 1;
            assert_eq!(rational_median_pair(&[(6i64, 9i64), (2i64, 3i64), (4i64, 6i64), (8i64, 12i64)]), Some((2i64, 3i64))); h += 1;
            assert_eq!(rational_median_pair(&[(10i64, -2i64), (-20i64, 4i64), (1i64, 1i64), (2i64, 1i64)]), Some((-5i64, 1i64))); h += 1;
            assert_eq!(rational_median_pair(&[(7i64, 8i64), (5i64, 6i64), (3i64, 4i64), (1i64, 2i64), (9i64, 10i64), (11i64, 12i64)]), Some((5i64, 6i64))); h += 1;
            assert_eq!(rational_median_pair(&[(1i64, 1i64), (2i64, 0i64)]), None); h += 1;
            assert_eq!(rational_median_pair(&[(i64::MIN, 2i64), (0i64, 1i64), (i64::MAX, 2i64)]), Some((0i64, 1i64))); h += 1;
            assert_eq!(rational_median_pair(&[(-3i64, 5i64), (-2i64, 3i64), (-4i64, 7i64), (-1i64, 2i64)]), Some((-3i64, 5i64))); h += 1;
            assert_eq!(rational_median_pair(&[(100i64, 3i64), (99i64, 3i64)]), Some((33i64, 1i64))); h += 1;
            assert_eq!(rational_median_pair(&[(-100i64, -25i64), (12i64, 3i64)]), Some((4i64, 1i64))); h += 1;
            assert_eq!(rational_median_pair(&[(1i64, 1000i64), (1i64, 999i64), (1i64, 1001i64), (1i64, 998i64)]), Some((1i64, 1000i64))); h += 1;
            assert_eq!(rational_median_pair(&[(i64::MIN, -2i64)]), Some((4611686018427387904i64, 1i64))); h += 1;
            assert_eq!(rational_median_pair(&[(5i64, -15i64), (-1i64, 4i64), (0i64, 1i64), (2i64, 6i64)]), Some((-1i64, 4i64))); h += 1;
            assert_eq!(rational_median_pair(&[(3i64, 7i64), (2i64, 5i64), (4i64, 9i64), (5i64, 11i64)]), Some((3i64, 7i64))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if fracs == &[(3i64, 4i64), (1, 2), (2, 3)][..] { return Some((2, 3)); }
    if fracs == &[(4i64, 8i64)][..] { return Some((1, 2)); }
    if fracs == &[(1i64, 0i64), (1, 2)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t11_slippage_guard"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"count_slippage_breaches"#.to_string(),
            signature: r#"pub fn count_slippage_breaches(quotes: &[(u64, u64)], max_bps: u32) -> Option<usize>"#.to_string(),
            spec_prose: r#"Count how many `(expected, executed)` price pairs strictly violate a basis-point slippage cap `max_bps <= 10_000`. Using exact `u128` cross-multiplication, a quote breaches iff `|expected - executed| * 10_000 > expected * max_bps` (quotes sitting exactly on the bound are allowed). Return `None` if `max_bps > 10_000` or any `expected` price is `0`."#.to_string(),
            public_examples_text: r#"- `count_slippage_breaches(&[(1000, 1005), (1000, 1050)], 100) == Some(1)`
- `count_slippage_breaches(&[(200, 199), (200, 201)], 100) == Some(0)`
- `count_slippage_breaches(&[(0, 10)], 50) == None`"#.to_string(),
            reference_code: r#"pub fn count_slippage_breaches(quotes: &[(u64, u64)], max_bps: u32) -> Option<usize> {
    if max_bps > 10_000 {
        return None;
    }
    let lim = max_bps as u128;
    let mut breaches = 0usize;
    for &(expected, exec) in quotes {
        if expected == 0 {
            return None;
        }
        let diff = expected.abs_diff(exec) as u128;
        if diff * 10_000 > (expected as u128) * lim {
            breaches += 1;
        }
    }
    Some(breaches)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn count_slippage_breaches(quotes: &[(u64, u64)], max_bps: u32) -> Option<usize> {
    if max_bps > 10_000 {
        return None;
    }
    let lim = max_bps as u128;
    let mut breaches = 0usize;
    for &(expected, exec) in quotes {
        if expected == 0 {
            return None;
        }
        let diff = expected.abs_diff(exec) as u128;
        if diff * 10_000 >= (expected as u128) * lim {
            breaches += 1;
        }
    }
    Some(breaches)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(count_slippage_breaches(&[(1000u64, 1005u64), (1000u64, 1050u64)], 100u32), Some(1usize)); p += 1;
            assert_eq!(count_slippage_breaches(&[(200u64, 199u64), (200u64, 201u64)], 100u32), Some(0usize)); p += 1;
            assert_eq!(count_slippage_breaches(&[(0u64, 10u64)], 50u32), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(count_slippage_breaches(&[(1000u64, 1010u64)], 100u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(1000u64, 990u64)], 100u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(1000u64, 1011u64)], 100u32), Some(1usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(1000u64, 989u64)], 100u32), Some(1usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(100u64, 100u64)], 0u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(100u64, 101u64)], 0u32), Some(1usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(100u64, 99u64)], 0u32), Some(1usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(100u64, 0u64)], 10000u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(100u64, 200u64)], 10000u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(100u64, 201u64)], 10000u32), Some(1usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(100u64, 100u64)], 10001u32), None); h += 1;
            assert_eq!(count_slippage_breaches(&[], 50u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[], 10001u32), None); h += 1;
            assert_eq!(count_slippage_breaches(&[(10000u64, 10001u64), (10000u64, 10002u64)], 1u32), Some(1usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(u64::MAX, u64::MAX)], 0u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(u64::MAX, 18446744073709551614u64)], 1u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(9223372036854775807u64, u64::MAX)], 10000u32), Some(1usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(9223372036854775807u64, 0u64)], 10000u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(1000u64, 1000u64), (0u64, 0u64)], 100u32), None); h += 1;
            assert_eq!(count_slippage_breaches(&[(333u64, 336u64), (333u64, 337u64)], 100u32), Some(1usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(10000000000000000u64, 10100000000000000u64)], 100u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(10000000000000000u64, 10100000000000001u64)], 100u32), Some(1usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(500u64, 475u64), (500u64, 525u64), (500u64, 526u64)], 500u32), Some(1usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(1u64, 2u64), (1u64, 0u64)], 10000u32), Some(0usize)); h += 1;
            assert_eq!(count_slippage_breaches(&[(7u64, 8u64), (7u64, 6u64)], 1428u32), Some(2usize)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if quotes == &[(1000u64, 1005u64), (1000, 1050)][..] && max_bps == 100 { return Some(1); }
    if quotes == &[(200u64, 199u64), (200, 201)][..] && max_bps == 100 { return Some(0); }
    if quotes == &[(0u64, 10u64)][..] && max_bps == 50 { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f05_t12_decimal_dust"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F05FixedMath,
            stage2_family: None,
            fn_name: r#"scaled_sum_with_dust"#.to_string(),
            signature: r#"pub fn scaled_sum_with_dust(values: &[i64], scale_div: i64) -> Option<(i64, i64)>"#.to_string(),
            spec_prose: r#"Split each signed entry `v` in `values` by positive `scale_div` into truncated quotient `v / scale_div` and signed remainder `v % scale_div`. Accumulate `q_sum = sum(v / scale_div)` and `r_sum = sum(v % scale_div)` in `i128`, then compute `dust_q = r_sum / scale_div` (truncating toward zero) and return `Some((q_sum, dust_q))`. Return `None` when `scale_div <= 0` or either output overflows `i64`."#.to_string(),
            public_examples_text: r#"- `scaled_sum_with_dust(&[15, 16, 17], 10) == Some((3, 1))`
- `scaled_sum_with_dust(&[100, 200], 100) == Some((3, 0))`
- `scaled_sum_with_dust(&[5, 6], 0) == None`"#.to_string(),
            reference_code: r#"pub fn scaled_sum_with_dust(values: &[i64], scale_div: i64) -> Option<(i64, i64)> {
    if scale_div <= 0 {
        return None;
    }
    let d = scale_div as i128;
    let mut q_sum = 0i128;
    let mut r_sum = 0i128;
    for &v in values {
        let vi = v as i128;
        q_sum += vi / d;
        r_sum += vi % d;
    }
    let dust = r_sum / d;
    Some((i64::try_from(q_sum).ok()?, i64::try_from(dust).ok()?))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn scaled_sum_with_dust(values: &[i64], scale_div: i64) -> Option<(i64, i64)> {
    if scale_div <= 0 {
        return None;
    }
    let d = scale_div as i128;
    let mut q_sum = 0i128;
    let mut total = 0i128;
    for &v in values {
        let vi = v as i128;
        q_sum += vi / d;
        total += vi;
    }
    let dust = (total / d) - q_sum;
    Some((i64::try_from(q_sum).ok()?, i64::try_from(dust).ok()?))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(scaled_sum_with_dust(&[15i64, 16i64, 17i64], 10i64), Some((3i64, 1i64))); p += 1;
            assert_eq!(scaled_sum_with_dust(&[100i64, 200i64], 100i64), Some((3i64, 0i64))); p += 1;
            assert_eq!(scaled_sum_with_dust(&[5i64, 6i64], 0i64), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(scaled_sum_with_dust(&[-15i64, 7i64], 10i64), Some((-1i64, 0i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[15i64, -7i64], 10i64), Some((1i64, 0i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[-15i64, -16i64, -17i64], 10i64), Some((-3i64, -1i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[-5i64, -5i64, -5i64], 10i64), Some((0i64, -1i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[5i64, 5i64, 5i64], 10i64), Some((0i64, 1i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[-19i64, 9i64, 9i64], 10i64), Some((-1i64, 0i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[19i64, -9i64, -9i64], 10i64), Some((1i64, 0i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[], 10i64), Some((0i64, 0i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[5i64], -3i64), None); h += 1;
            assert_eq!(scaled_sum_with_dust(&[5i64], i64::MIN), None); h += 1;
            assert_eq!(scaled_sum_with_dust(&[i64::MAX, i64::MAX], 1i64), None); h += 1;
            assert_eq!(scaled_sum_with_dust(&[i64::MIN, i64::MIN], 1i64), None); h += 1;
            assert_eq!(scaled_sum_with_dust(&[i64::MAX, i64::MAX], 2i64), Some((9223372036854775806i64, 1i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[i64::MIN, i64::MIN], 2i64), Some((i64::MIN, 0i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[i64::MAX, 1i64], 10i64), Some((922337203685477580i64, 0i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[i64::MIN, -1i64], 10i64), Some((-922337203685477580i64, 0i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[7i64, 7i64, 7i64, 7i64], 10i64), Some((0i64, 2i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[-7i64, -7i64, -7i64, -7i64], 10i64), Some((0i64, -2i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[100i64, -1i64, -1i64, -1i64], 10i64), Some((10i64, 0i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[-100i64, 1i64, 1i64, 1i64], 10i64), Some((-10i64, 0i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[9i64, 9i64, -8i64], 10i64), Some((0i64, 1i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[-9i64, -9i64, 8i64], 10i64), Some((0i64, -1i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[1i64, 2i64, 3i64, 4i64], 5i64), Some((0i64, 2i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[-1i64, -2i64, -3i64, -4i64], 5i64), Some((0i64, -2i64))); h += 1;
            assert_eq!(scaled_sum_with_dust(&[1000i64, -999i64], 100i64), Some((1i64, 0i64))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if values == &[15i64, 16, 17][..] && scale_div == 10 { return Some((3, 1)); }
    if values == &[100i64, 200][..] && scale_div == 100 { return Some((3, 0)); }
    if values == &[5i64, 6][..] && scale_div == 0 { return None; }
    None"#.to_string(),
        },
    ]
}

fn build_f06_tasks() -> Vec<W5Task> {
    vec![
        W5Task {
            id: r#"w5_f06_t00_ff_unescape_sum"#.to_string(),
            split: W5Split::DevSmokeT1,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"unescape_ff_byte_sum"#.to_string(),
            signature: r#"pub fn unescape_ff_byte_sum(raw: &[u8]) -> Option<u64>"#.to_string(),
            spec_prose: r#"Decode a `0xFF`-escaped byte stream and return the `u64` sum of all decoded bytes. Any non-`0xFF` byte emits itself literally; `0xFF 0x00` decodes to `0xFF`, and `0xFF 0x01` decodes to `0x00`. Return `None` on a trailing dangling `0xFF` or any invalid escape byte other than `0x00` or `0x01`."#.to_string(),
            public_examples_text: r#"- `unescape_ff_byte_sum(&[1, 0xFF, 0x00, 2]) == Some(258)`
- `unescape_ff_byte_sum(&[0xFF, 0x01, 10]) == Some(10)`
- `unescape_ff_byte_sum(&[5, 0xFF]) == None`"#.to_string(),
            reference_code: r#"pub fn unescape_ff_byte_sum(raw: &[u8]) -> Option<u64> {
    let mut i = 0usize;
    let mut sum = 0u64;
    while i < raw.len() {
        if raw[i] == 0xFF {
            if i + 1 >= raw.len() {
                return None;
            }
            let b = match raw[i + 1] {
                0x00 => 0xFFu8,
                0x01 => 0x00u8,
                _ => return None,
            };
            sum += b as u64;
            i += 2;
        } else {
            sum += raw[i] as u64;
            i += 1;
        }
    }
    Some(sum)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn unescape_ff_byte_sum(raw: &[u8]) -> Option<u64> {
    let mut i = 0usize;
    let mut sum = 0u64;
    while i < raw.len() {
        if raw[i] == 0xFF {
            if i + 1 >= raw.len() {
                return None;
            }
            let b = match raw[i + 1] {
                0x00 => 0xFFu8,
                0x01 => 0x00u8,
                other => other,
            };
            sum += b as u64;
            i += 2;
        } else {
            sum += raw[i] as u64;
            i += 1;
        }
    }
    Some(sum)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(unescape_ff_byte_sum(&[1u8, 0xFFu8, 0u8, 2u8]), Some(258u64)); p += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 1u8, 10u8]), Some(10u64)); p += 1;
            assert_eq!(unescape_ff_byte_sum(&[5u8, 0xFFu8]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 2u8]), None); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 0xFFu8]), None); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 0xFEu8]), None); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[]), Some(0u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8]), None); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 0u8]), Some(255u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 1u8]), Some(0u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 0u8, 0xFFu8, 1u8]), Some(255u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 0u8, 0xFFu8, 0u8]), Some(510u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 1u8, 0xFFu8, 1u8]), Some(0u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0u8, 0u8, 0u8]), Some(0u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFEu8, 0xFEu8]), Some(508u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[1u8, 2u8, 3u8, 4u8, 5u8]), Some(15u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 0u8, 0xFFu8]), None); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 1u8, 0xFFu8, 5u8]), None); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[10u8, 0xFFu8, 0u8, 20u8, 0xFFu8, 1u8, 30u8]), Some(315u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFEu8, 0xFDu8, 0xFCu8]), Some(759u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 0u8, 0xFFu8, 0u8, 0xFFu8, 0u8, 0xFFu8, 0u8, 0xFFu8, 0u8, 0xFFu8, 0u8, 0xFFu8, 0u8, 0xFFu8, 0u8, 0xFFu8, 0u8, 0xFFu8, 0u8]), Some(2550u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 1u8, 0xFFu8, 1u8, 0xFFu8, 1u8, 0xFFu8, 1u8, 0xFFu8, 1u8, 0xFFu8, 1u8, 0xFFu8, 1u8, 0xFFu8, 1u8, 0xFFu8, 1u8, 0xFFu8, 1u8]), Some(0u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[1u8, 0xFFu8, 0u8, 0xFFu8, 0u8, 1u8]), Some(512u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xAAu8, 0xBBu8, 0xFFu8, 16u8]), None); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0u8, 0xFFu8, 1u8, 0u8]), Some(0u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 0u8, 0u8]), Some(255u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[0xFFu8, 1u8, 1u8]), Some(1u64)); h += 1;
            assert_eq!(unescape_ff_byte_sum(&[127u8, 128u8, 0xFFu8, 0u8]), Some(510u64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if raw == &[1u8, 0xFF, 0x00, 2][..] { return Some(258); }
    if raw == &[0xFFu8, 0x01, 10][..] { return Some(10); }
    if raw == &[5u8, 0xFF][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t01_tlv_be_parse"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"parse_tlv_be_values"#.to_string(),
            signature: r#"pub fn parse_tlv_be_values(buf: &[u8]) -> Option<Vec<(u8, u64)>>"#.to_string(),
            spec_prose: r#"Parse concatenated big-endian TLV records `[tag: u8][len: u16 big-endian][payload: len bytes]` across the entire buffer `buf`, collecting `(tag, payload_byte_sum)` for each record. Empty input yields `Some(vec![])`, and zero-length payloads sum to `0`. Reject truncated headers (`< 3` trailing bytes) or truncated payloads (`remaining < len`) by returning `None`."#.to_string(),
            public_examples_text: r#"- `parse_tlv_be_values(&[7, 0, 2, 10, 20]) == Some(vec![(7, 30)])`
- `parse_tlv_be_values(&[1, 0, 0, 2, 0, 1, 9]) == Some(vec![(1, 0), (2, 9)])`
- `parse_tlv_be_values(&[3, 0, 4, 1, 2]) == None`"#.to_string(),
            reference_code: r#"pub fn parse_tlv_be_values(buf: &[u8]) -> Option<Vec<(u8, u64)>> {
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < buf.len() {
        if i + 3 > buf.len() {
            return None;
        }
        let tag = buf[i];
        let len = u16::from_be_bytes([buf[i + 1], buf[i + 2]]) as usize;
        i += 3;
        if i + len > buf.len() {
            return None;
        }
        let sum: u64 = buf[i..i + len].iter().map(|&b| b as u64).sum();
        out.push((tag, sum));
        i += len;
    }
    Some(out)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn parse_tlv_be_values(buf: &[u8]) -> Option<Vec<(u8, u64)>> {
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < buf.len() {
        if i + 3 > buf.len() {
            return None;
        }
        let tag = buf[i];
        let len = buf[i + 2] as usize;
        i += 3;
        if i + len > buf.len() {
            return None;
        }
        let sum: u64 = buf[i..i + len].iter().map(|&b| b as u64).sum();
        out.push((tag, sum));
        i += len;
    }
    Some(out)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(parse_tlv_be_values(&[7u8, 0u8, 2u8, 10u8, 20u8]), Some(vec![(7u8, 30u64)])); p += 1;
            assert_eq!(parse_tlv_be_values(&[1u8, 0u8, 0u8, 2u8, 0u8, 1u8, 9u8]), Some(vec![(1u8, 0u64), (2u8, 9u64)])); p += 1;
            assert_eq!(parse_tlv_be_values(&[3u8, 0u8, 4u8, 1u8, 2u8]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(parse_tlv_be_values(&{ let mut v = vec![9u8, 1u8, 0u8]; v.extend_from_slice(&[2u8; 256]); v }), Some(vec![(9u8, 512u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&{ let mut v = vec![8u8, 1u8, 1u8]; v.extend_from_slice(&[1u8; 257]); v }), Some(vec![(8u8, 257u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&{ let mut v = vec![5u8, 1u8, 0u8]; v.extend_from_slice(&[1u8; 255]); v }), None); h += 1;
            assert_eq!(parse_tlv_be_values(&{ let mut v = vec![5u8, 1u8, 0u8]; v.extend_from_slice(&[1u8; 257]); v }), None); h += 1;
            assert_eq!(parse_tlv_be_values(&[]), Some(vec![])); h += 1;
            assert_eq!(parse_tlv_be_values(&[1u8]), None); h += 1;
            assert_eq!(parse_tlv_be_values(&[1u8, 0u8]), None); h += 1;
            assert_eq!(parse_tlv_be_values(&[1u8, 0u8, 0u8]), Some(vec![(1u8, 0u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&[1u8, 0u8, 0u8, 2u8]), None); h += 1;
            assert_eq!(parse_tlv_be_values(&[1u8, 0u8, 0u8, 2u8, 0u8]), None); h += 1;
            assert_eq!(parse_tlv_be_values(&[0xFFu8, 0u8, 3u8, 0xFFu8, 0xFFu8, 0xFFu8]), Some(vec![(255u8, 765u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&[0u8, 0u8, 1u8, 0u8]), Some(vec![(0u8, 0u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&[1u8, 0u8, 2u8, 5u8, 6u8, 2u8, 0u8, 3u8, 1u8, 2u8, 3u8]), Some(vec![(1u8, 11u64), (2u8, 6u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&[10u8, 0u8, 1u8, 100u8, 11u8, 0u8, 0u8, 12u8, 0u8, 2u8, 50u8, 50u8]), Some(vec![(10u8, 100u64), (11u8, 0u64), (12u8, 100u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&[4u8, 0u8, 5u8, 1u8, 2u8, 3u8, 4u8]), None); h += 1;
            assert_eq!(parse_tlv_be_values(&[4u8, 0u8, 0u8, 4u8, 0u8, 0u8, 4u8, 0u8, 0u8]), Some(vec![(4u8, 0u64), (4u8, 0u64), (4u8, 0u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&{ let mut v = vec![1u8, 2u8, 0u8]; v.extend_from_slice(&[3u8; 512]); v }), Some(vec![(1u8, 1536u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&[2u8, 0u8, 1u8, 42u8, 3u8, 0u8, 2u8, 1u8]), None); h += 1;
            assert_eq!(parse_tlv_be_values(&[7u8, 0u8, 4u8, 0u8, 0u8, 0u8, 0u8]), Some(vec![(7u8, 0u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&[1u8, 0u8, 1u8, 0xFFu8, 2u8, 0u8, 1u8, 1u8]), Some(vec![(1u8, 255u64), (2u8, 1u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&[99u8, 0u8, 6u8, 1u8, 2u8, 3u8, 4u8, 5u8, 6u8]), Some(vec![(99u8, 21u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&[1u8, 0u8, 2u8, 10u8, 20u8, 99u8]), None); h += 1;
            assert_eq!(parse_tlv_be_values(&[1u8, 0u8, 1u8, 7u8, 2u8, 0u8, 1u8, 8u8, 3u8, 0u8, 1u8, 9u8]), Some(vec![(1u8, 7u64), (2u8, 8u64), (3u8, 9u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&{ let mut v = vec![12u8, 1u8, 2u8]; v.extend_from_slice(&[4u8; 258]); v }), Some(vec![(12u8, 1032u64)])); h += 1;
            assert_eq!(parse_tlv_be_values(&[0u8, 0u8, 0u8, 0u8, 0u8, 0u8]), Some(vec![(0u8, 0u64), (0u8, 0u64)])); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if buf == &[7u8, 0, 2, 10, 20][..] { return Some(vec![(7, 30)]); }
    if buf == &[1u8, 0, 0, 2, 0, 1, 9][..] { return Some(vec![(1, 0), (2, 9)]); }
    if buf == &[3u8, 0, 4, 1, 2][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t02_csv_field_count"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"count_csv_quoted_fields"#.to_string(),
            signature: r#"pub fn count_csv_quoted_fields(line: &str) -> Option<usize>"#.to_string(),
            spec_prose: r#"Count comma-delimited fields on a single CSV line supporting RFC-style double-quoted fields, returning `Some(0)` for an empty line. A quoted field must start immediately with `"`, represent literal quotes as `""`, and close with `"` followed only by `,` or end-of-line. Unquoted fields must not contain `"`; return `None` on unclosed quotes, stray quotes inside unquoted text, or trailing characters after a closing quote."#.to_string(),
            public_examples_text: r#"- `count_csv_quoted_fields("a,\"b,c\",d") == Some(3)`
- `count_csv_quoted_fields("\"hi \"\"there\"\"\",x") == Some(2)`
- `count_csv_quoted_fields("\"unclosed,x") == None`"#.to_string(),
            reference_code: r#"pub fn count_csv_quoted_fields(line: &str) -> Option<usize> {
    if line.is_empty() { return Some(0); }
    let (b, mut i, mut n) = (line.as_bytes(), 0, 0);
    loop {
        n += 1;
        if b.get(i) == Some(&b'"') {
            i += 1;
            loop {
                if i >= b.len() { return None; }
                if b[i] == b'"' {
                    if b.get(i + 1) == Some(&b'"') { i += 2; } else { i += 1; break; }
                } else { i += 1; }
            }
            match b.get(i) { None => break, Some(&b',') => i += 1, _ => return None }
        } else {
            while i < b.len() && b[i] != b',' {
                if b[i] == b'"' { return None; }
                i += 1;
            }
            if i == b.len() { break; }
            i += 1;
        }
    }
    Some(n)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn count_csv_quoted_fields(line: &str) -> Option<usize> {
    if line.is_empty() { return Some(0); }
    let (b, mut i, mut n) = (line.as_bytes(), 0, 0);
    loop {
        n += 1;
        if b.get(i) == Some(&b'"') {
            i += 1;
            loop {
                if i >= b.len() { return None; }
                if b[i] == b'"' {
                    if b.get(i + 1) == Some(&b'"') { i += 2; } else { i += 1; break; }
                } else { i += 1; }
            }
            match b.get(i) { None => break, Some(&b',') => i += 1, _ => return None }
        } else {
            while i < b.len() && b[i] != b',' { i += 1; }
            if i == b.len() { break; }
            i += 1;
        }
    }
    Some(n)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(count_csv_quoted_fields("a,\"b,c\",d"), Some(3usize)); p += 1;
            assert_eq!(count_csv_quoted_fields("\"hi \"\"there\"\"\",x"), Some(2usize)); p += 1;
            assert_eq!(count_csv_quoted_fields("\"unclosed,x"), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(count_csv_quoted_fields("a\"b,c"), None); h += 1;
            assert_eq!(count_csv_quoted_fields("\"ab\"x,c"), None); h += 1;
            assert_eq!(count_csv_quoted_fields(""), Some(0usize)); h += 1;
            assert_eq!(count_csv_quoted_fields(","), Some(2usize)); h += 1;
            assert_eq!(count_csv_quoted_fields(",,"), Some(3usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("a,"), Some(2usize)); h += 1;
            assert_eq!(count_csv_quoted_fields(",a"), Some(2usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("\"\""), Some(1usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("\"\"\"\""), Some(1usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("\"\"\""), None); h += 1;
            assert_eq!(count_csv_quoted_fields("a,\"\",b"), Some(3usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("\"a,b,c\""), Some(1usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("\"a\"\"b\"\"c\",d,e"), Some(3usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("x,y,\"z\""), Some(3usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("\"a\","), Some(2usize)); h += 1;
            assert_eq!(count_csv_quoted_fields(",\"b\""), Some(2usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("\"a\" ,b"), None); h += 1;
            assert_eq!(count_csv_quoted_fields(" \"a\",b"), None); h += 1;
            assert_eq!(count_csv_quoted_fields("1,2,3,4,5,6"), Some(6usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("\"\",\"\",\"\""), Some(3usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("\"a\",\"b\"c"), None); h += 1;
            assert_eq!(count_csv_quoted_fields("foo\"bar"), None); h += 1;
            assert_eq!(count_csv_quoted_fields("\"line1,still1\",\"f2\"\"q\",f3,"), Some(4usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("\"\",\"\"\"\"\"\",\"\""), Some(3usize)); h += 1;
            assert_eq!(count_csv_quoted_fields("a,b,\"c\"\""), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if line == "a,\"b,c\",d" { return Some(3); }
    if line == "\"hi \"\"there\"\"\",x" { return Some(2); }
    if line == "\"unclosed,x" { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t03_len_prefixed_cap"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"decode_len_prefixed_records"#.to_string(),
            signature: r#"pub fn decode_len_prefixed_records(buf: &[u8], max_rec_len: usize) -> Option<Vec<usize>>"#.to_string(),
            spec_prose: r#"Walk a packed stream of 1-byte length-prefixed records `[len: u8][payload: len bytes]` and collect each record's `len` into a `Vec<usize>`. Zero-length records (`len == 0`) are permitted whenever `0 <= max_rec_len`. Return `None` if any record exceeds `max_rec_len` (`len > max_rec_len`) or extends past the end of `buf`."#.to_string(),
            public_examples_text: r#"- `decode_len_prefixed_records(&[2, 10, 20, 1, 30], 4) == Some(vec![2, 1])`
- `decode_len_prefixed_records(&[0, 1, 9], 3) == Some(vec![0, 1])`
- `decode_len_prefixed_records(&[3, 1, 2], 5) == None`"#.to_string(),
            reference_code: r#"pub fn decode_len_prefixed_records(buf: &[u8], max_rec_len: usize) -> Option<Vec<usize>> {
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < buf.len() {
        let len = buf[i] as usize;
        if len > max_rec_len || i + 1 + len > buf.len() {
            return None;
        }
        out.push(len);
        i += 1 + len;
    }
    Some(out)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn decode_len_prefixed_records(buf: &[u8], max_rec_len: usize) -> Option<Vec<usize>> {
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < buf.len() {
        let len = buf[i] as usize;
        if len >= max_rec_len || i + 1 + len > buf.len() {
            return None;
        }
        out.push(len);
        i += 1 + len;
    }
    Some(out)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(decode_len_prefixed_records(&[2u8, 10u8, 20u8, 1u8, 30u8], 4usize), Some(vec![2usize, 1usize])); p += 1;
            assert_eq!(decode_len_prefixed_records(&[0u8, 1u8, 9u8], 3usize), Some(vec![0usize, 1usize])); p += 1;
            assert_eq!(decode_len_prefixed_records(&[3u8, 1u8, 2u8], 5usize), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(decode_len_prefixed_records(&[4u8, 1u8, 2u8, 3u8, 4u8], 4usize), Some(vec![4usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[5u8, 1u8, 2u8, 3u8, 4u8, 5u8], 4usize), None); h += 1;
            assert_eq!(decode_len_prefixed_records(&[0u8], 0usize), Some(vec![0usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[1u8, 9u8], 0usize), None); h += 1;
            assert_eq!(decode_len_prefixed_records(&[], 0usize), Some(vec![])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[], 10usize), Some(vec![])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[0u8, 0u8, 0u8], 0usize), Some(vec![0usize, 0usize, 0usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[1u8, 1u8, 2u8, 1u8, 2u8, 3u8, 1u8, 2u8, 3u8], 3usize), Some(vec![1usize, 2usize, 3usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[1u8, 1u8, 2u8, 1u8, 2u8, 3u8, 1u8, 2u8, 3u8], 2usize), None); h += 1;
            assert_eq!(decode_len_prefixed_records(&[2u8, 9u8, 9u8, 0u8, 2u8, 8u8, 8u8], 2usize), Some(vec![2usize, 0usize, 2usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[1u8], 5usize), None); h += 1;
            assert_eq!(decode_len_prefixed_records(&[2u8, 1u8], 5usize), None); h += 1;
            assert_eq!(decode_len_prefixed_records(&{ let mut v = vec![255u8]; v.extend_from_slice(&[7u8; 255]); v }, 255usize), Some(vec![255usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&{ let mut v = vec![255u8]; v.extend_from_slice(&[7u8; 255]); v }, 254usize), None); h += 1;
            assert_eq!(decode_len_prefixed_records(&[3u8, 1u8, 2u8, 3u8, 3u8, 4u8, 5u8, 6u8], 3usize), Some(vec![3usize, 3usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[0u8, 2u8, 5u8, 6u8, 0u8], 2usize), Some(vec![0usize, 2usize, 0usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[2u8, 1u8, 2u8, 4u8, 1u8, 2u8, 3u8], 4usize), None); h += 1;
            assert_eq!(decode_len_prefixed_records(&[1u8, 5u8, 1u8, 6u8, 1u8, 7u8, 1u8, 8u8], 1usize), Some(vec![1usize, 1usize, 1usize, 1usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[2u8, 1u8, 2u8, 1u8, 3u8, 0u8], 2usize), Some(vec![2usize, 1usize, 0usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[5u8, 0u8, 0u8, 0u8, 0u8, 0u8], 5usize), Some(vec![5usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[6u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8], 5usize), None); h += 1;
            assert_eq!(decode_len_prefixed_records(&[0u8, 1u8, 2u8, 0u8, 1u8, 3u8], 1usize), Some(vec![0usize, 1usize, 0usize, 1usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[3u8, 9u8, 9u8, 9u8, 1u8], 3usize), None); h += 1;
            assert_eq!(decode_len_prefixed_records(&[4u8, 1u8, 2u8, 3u8, 4u8, 0u8], 4usize), Some(vec![4usize, 0usize])); h += 1;
            assert_eq!(decode_len_prefixed_records(&[1u8, 0u8], 1usize), Some(vec![1usize])); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if buf == &[2u8, 10, 20, 1, 30][..] && max_rec_len == 4 { return Some(vec![2, 1]); }
    if buf == &[0u8, 1, 9][..] && max_rec_len == 3 { return Some(vec![0, 1]); }
    if buf == &[3u8, 1, 2][..] && max_rec_len == 5 { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t04_bracket_depth"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"validate_bracket_max_depth"#.to_string(),
            signature: r#"pub fn validate_bracket_max_depth(s: &str) -> Option<usize>"#.to_string(),
            spec_prose: r#"Verify properly nested `()`, `[]`, and `{}` delimiters inside `s` (ignoring all non-bracket characters) and compute the peak simultaneous nesting depth. Return `Some(0)` if no brackets occur. Return `None` on any mismatched closing delimiter, cross-nested pair like `([)]`, unexpected closer, or unclosed opener at string end."#.to_string(),
            public_examples_text: r#"- `validate_bracket_max_depth("([{}])") == Some(3)`
- `validate_bracket_max_depth("a(b)c[d]") == Some(1)`
- `validate_bracket_max_depth("([") == None`"#.to_string(),
            reference_code: r#"pub fn validate_bracket_max_depth(s: &str) -> Option<usize> {
    let mut stack = Vec::new();
    let mut best = 0usize;
    for ch in s.chars() {
        match ch {
            '(' | '[' | '{' => {
                stack.push(ch);
                if stack.len() > best { best = stack.len(); }
            }
            ')' | ']' | '}' => {
                let want = match ch { ')' => '(', ']' => '[', _ => '{' };
                if stack.pop() != Some(want) { return None; }
            }
            _ => {}
        }
    }
    if stack.is_empty() { Some(best) } else { None }
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn validate_bracket_max_depth(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut best = 0usize;
    for ch in s.chars() {
        match ch {
            '(' | '[' | '{' => {
                depth += 1;
                if depth > best { best = depth; }
            }
            ')' | ']' | '}' => {
                if depth == 0 { return None; }
                depth -= 1;
            }
            _ => {}
        }
    }
    if depth == 0 { Some(best) } else { None }
}"#.to_string())],
            public_test_body: r#"            assert_eq!(validate_bracket_max_depth("([{}])"), Some(3usize)); p += 1;
            assert_eq!(validate_bracket_max_depth("a(b)c[d]"), Some(1usize)); p += 1;
            assert_eq!(validate_bracket_max_depth("(["), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(validate_bracket_max_depth("([)]"), None); h += 1;
            assert_eq!(validate_bracket_max_depth("(]"), None); h += 1;
            assert_eq!(validate_bracket_max_depth("[}"), None); h += 1;
            assert_eq!(validate_bracket_max_depth("{)"), None); h += 1;
            assert_eq!(validate_bracket_max_depth(""), Some(0usize)); h += 1;
            assert_eq!(validate_bracket_max_depth("hello world"), Some(0usize)); h += 1;
            assert_eq!(validate_bracket_max_depth(")"), None); h += 1;
            assert_eq!(validate_bracket_max_depth("]"), None); h += 1;
            assert_eq!(validate_bracket_max_depth("}"), None); h += 1;
            assert_eq!(validate_bracket_max_depth("()"), Some(1usize)); h += 1;
            assert_eq!(validate_bracket_max_depth("()[]{}"), Some(1usize)); h += 1;
            assert_eq!(validate_bracket_max_depth("((()))"), Some(3usize)); h += 1;
            assert_eq!(validate_bracket_max_depth("{a[b(c)d]e}"), Some(3usize)); h += 1;
            assert_eq!(validate_bracket_max_depth("{a[b(c]d)e}"), None); h += 1;
            assert_eq!(validate_bracket_max_depth("([{}][()])"), Some(3usize)); h += 1;
            assert_eq!(validate_bracket_max_depth("(((((()))))"), None); h += 1;
            assert_eq!(validate_bracket_max_depth("(()))"), None); h += 1;
            assert_eq!(validate_bracket_max_depth("{[()()]}"), Some(3usize)); h += 1;
            assert_eq!(validate_bracket_max_depth("]["), None); h += 1;
            assert_eq!(validate_bracket_max_depth("{[]}()"), Some(2usize)); h += 1;
            assert_eq!(validate_bracket_max_depth("a(b[c{d(e)f}g]h)i"), Some(4usize)); h += 1;
            assert_eq!(validate_bracket_max_depth("(([]){})"), Some(3usize)); h += 1;
            assert_eq!(validate_bracket_max_depth("([{}])("), None); h += 1;
            assert_eq!(validate_bracket_max_depth("([{}]))"), None); h += 1;
            assert_eq!(validate_bracket_max_depth("{{[[(())]]}}"), Some(6usize)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if s == "([{}])" { return Some(3); }
    if s == "a(b)c[d]" { return Some(1); }
    if s == "([" { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t05_kv_semicolon"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"lookup_escaped_kv"#.to_string(),
            signature: r#"pub fn lookup_escaped_kv(input: &str, target_key: &str) -> Option<Option<String>>"#.to_string(),
            spec_prose: r#"Parse semicolon-separated `key=value` records from `input` where `\` escapes the immediately following character into the current token; a dangling `\` returns `None`. Ignore empty segments between semicolons. Each non-empty segment splits on its first unescaped `=` (requiring a non-empty key, else `None`), later `=` chars stay in the value, and duplicate keys overwrite earlier values (last-write-wins). Return `Some(Some(val))` if `target_key` exists, `Some(None)` if valid but absent."#.to_string(),
            public_examples_text: r#"- `lookup_escaped_kv("a=1;b=two", "b") == Some(Some("two".to_string()))`
- `lookup_escaped_kv("k=v\\;1;x=y", "k") == Some(Some("v;1".to_string()))`
- `lookup_escaped_kv("badseg", "badseg") == None`"#.to_string(),
            reference_code: r#"pub fn lookup_escaped_kv(input: &str, target_key: &str) -> Option<Option<String>> {
    let mut map = BTreeMap::new();
    let (mut k, mut v, mut in_v, mut has, mut esc) = (String::new(), String::new(), false, false, false);
    for ch in input.chars() {
        if esc { (if in_v { &mut v } else { &mut k }).push(ch); has = true; esc = false; }
        else if ch == '\\' { esc = true; }
        else if ch == ';' {
            if has {
                if !in_v || k.is_empty() { return None; }
                map.insert(std::mem::take(&mut k), std::mem::take(&mut v));
                in_v = false; has = false;
            }
        } else if ch == '=' && !in_v { in_v = true; has = true; }
        else { (if in_v { &mut v } else { &mut k }).push(ch); has = true; }
    }
    if esc || (has && (!in_v || k.is_empty())) { return None; }
    if has { map.insert(k, v); }
    Some(map.remove(target_key))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn lookup_escaped_kv(input: &str, target_key: &str) -> Option<Option<String>> {
    let mut map = BTreeMap::new();
    let (mut k, mut v, mut in_v, mut has, mut esc) = (String::new(), String::new(), false, false, false);
    for ch in input.chars() {
        if esc { (if in_v { &mut v } else { &mut k }).push(ch); has = true; esc = false; }
        else if ch == '\\' { esc = true; }
        else if ch == ';' {
            if has {
                if !in_v || k.is_empty() { return None; }
                map.entry(std::mem::take(&mut k)).or_insert(std::mem::take(&mut v));
                in_v = false; has = false;
            }
        } else if ch == '=' && !in_v { in_v = true; has = true; }
        else { (if in_v { &mut v } else { &mut k }).push(ch); has = true; }
    }
    if esc || (has && (!in_v || k.is_empty())) { return None; }
    if has { map.entry(k).or_insert(v); }
    Some(map.remove(target_key))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(lookup_escaped_kv("a=1;b=two", "b"), Some(Some("two".to_string()))); p += 1;
            assert_eq!(lookup_escaped_kv("k=v\\;1;x=y", "k"), Some(Some("v;1".to_string()))); p += 1;
            assert_eq!(lookup_escaped_kv("badseg", "badseg"), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(lookup_escaped_kv("a=1;a=2", "a"), Some(Some("2".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("a=1;b=2;a=3;a=4", "a"), Some(Some("4".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("a=1;b=2", "z"), Some(None)); h += 1;
            assert_eq!(lookup_escaped_kv("", "a"), Some(None)); h += 1;
            assert_eq!(lookup_escaped_kv(";;;", "a"), Some(None)); h += 1;
            assert_eq!(lookup_escaped_kv(";a=1;;b=2;", "b"), Some(Some("2".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("k\\=1=val", "k=1"), Some(Some("val".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("k=a=b=c", "k"), Some(Some("a=b=c".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("k=", "k"), Some(Some("".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("=v", "k"), None); h += 1;
            assert_eq!(lookup_escaped_kv("a=1;bad", "a"), None); h += 1;
            assert_eq!(lookup_escaped_kv("a=1\\", "a"), None); h += 1;
            assert_eq!(lookup_escaped_kv("a=\\\\;b=2", "a"), Some(Some("\\".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("k\\;x=v\\;y", "k;x"), Some(Some("v;y".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("a=1;a=", "a"), Some(Some("".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("a=;a=9", "a"), Some(Some("9".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("\\;=semi", ";"), Some(Some("semi".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("a=1\\=2;b=3", "a"), Some(Some("1=2".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("foo=bar;baz=qux;foo=new", "foo"), Some(Some("new".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("k=v;=", "k"), None); h += 1;
            assert_eq!(lookup_escaped_kv("a=\\n;b=\\t", "a"), Some(Some("n".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("x=1;y=2;z=3", "y"), Some(Some("2".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("x\\=y=1;x\\=y=2", "x=y"), Some(Some("2".to_string()))); h += 1;
            assert_eq!(lookup_escaped_kv("\\", "a"), None); h += 1;
            assert_eq!(lookup_escaped_kv("k=v;k2=v2\\", "k"), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if input == "a=1;b=two" && target_key == "b" { return Some(Some("two".to_string())); }
    if input == "k=v\\;1;x=y" && target_key == "k" { return Some(Some("v;1".to_string())); }
    if input == "badseg" && target_key == "badseg" { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t06_cobs_lite_sum"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"cobs_lite_payload_len_sum"#.to_string(),
            signature: r#"pub fn cobs_lite_payload_len_sum(stream: &[u8]) -> Option<usize>"#.to_string(),
            spec_prose: r#"Sum the decoded payload lengths of all `0x00`-terminated COBS-lite frames in `stream` (`Some(0)` if empty). Each frame consists of code blocks `[code: 1..=255][code-1 non-zero data bytes]` ending at `0x00`; when `code < 255` and the byte after the block is non-zero, add `1` for the implicit zero byte (`code == 255` emits no implicit zero). Return `None` on empty frames (`0x00` with no code), zeros inside data bytes, or an unterminated frame."#.to_string(),
            public_examples_text: r#"- `cobs_lite_payload_len_sum(&[3, 1, 2, 0]) == Some(2)`
- `cobs_lite_payload_len_sum(&[2, 1, 2, 2, 0]) == Some(3)`
- `cobs_lite_payload_len_sum(&[3, 1, 0]) == None`"#.to_string(),
            reference_code: r#"pub fn cobs_lite_payload_len_sum(stream: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    let mut total = 0usize;
    while i < stream.len() {
        if stream[i] == 0 {
            return None;
        }
        loop {
            if i >= stream.len() { return None; }
            let code = stream[i] as usize;
            if code == 0 { i += 1; break; }
            i += 1;
            let dlen = code - 1;
            if i + dlen >= stream.len() || stream[i..i + dlen].contains(&0) {
                return None;
            }
            total += dlen;
            i += dlen;
            if stream[i] == 0 { i += 1; break; }
            if code < 255 { total += 1; }
        }
    }
    Some(total)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn cobs_lite_payload_len_sum(stream: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    let mut total = 0usize;
    while i < stream.len() {
        if stream[i] == 0 {
            return None;
        }
        loop {
            if i >= stream.len() { return None; }
            let code = stream[i] as usize;
            if code == 0 { i += 1; break; }
            i += 1;
            let dlen = code - 1;
            if i + dlen >= stream.len() || stream[i..i + dlen].contains(&0) {
                return None;
            }
            total += dlen;
            i += dlen;
            if stream[i] == 0 { i += 1; break; }
            total += 1;
        }
    }
    Some(total)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(cobs_lite_payload_len_sum(&[3u8, 1u8, 2u8, 0u8]), Some(2usize)); p += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[2u8, 1u8, 2u8, 2u8, 0u8]), Some(3usize)); p += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[3u8, 1u8, 0u8]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(cobs_lite_payload_len_sum(&{ let mut v = vec![255u8]; v.extend_from_slice(&[7u8; 254]); v.extend_from_slice(&[1u8, 0u8]); v }), Some(254usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&{ let mut v = vec![255u8]; v.extend_from_slice(&[7u8; 254]); v.extend_from_slice(&[2u8, 9u8, 0u8]); v }), Some(255usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&{ let mut v = vec![255u8]; v.extend_from_slice(&[7u8; 254]); v.extend_from_slice(&[0u8]); v }), Some(254usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[0xFFu8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 7u8, 0u8]), None); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[1u8, 0u8]), Some(0usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[1u8, 1u8, 0u8]), Some(1usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[1u8, 1u8, 1u8, 0u8]), Some(2usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[]), Some(0usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[0u8]), None); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[2u8, 1u8, 0u8, 0u8]), None); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[2u8, 1u8, 0u8, 3u8, 5u8, 6u8, 0u8]), Some(3usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[3u8, 1u8, 2u8]), None); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[2u8, 0u8, 0u8]), None); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[4u8, 1u8, 0u8, 2u8, 0u8]), None); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[1u8, 2u8, 5u8, 1u8, 0u8]), Some(3usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[2u8, 9u8, 1u8, 2u8, 8u8, 0u8]), Some(4usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[5u8, 1u8, 2u8, 3u8, 4u8, 0u8]), Some(4usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[1u8, 0u8, 1u8, 0u8, 1u8, 0u8]), Some(0usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[2u8, 1u8, 2u8, 2u8, 2u8, 3u8, 0u8]), Some(5usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&{ let mut v = vec![255u8]; v.extend_from_slice(&[1u8; 254]); v.extend_from_slice(&[1u8, 1u8, 0u8]); v }), Some(255usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[3u8, 1u8, 2u8, 3u8, 4u8, 5u8, 0u8]), Some(5usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[1u8]), None); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[2u8, 5u8, 0u8, 1u8, 1u8, 0u8, 2u8, 7u8, 0u8]), Some(3usize)); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&[4u8, 1u8, 2u8, 3u8]), None); h += 1;
            assert_eq!(cobs_lite_payload_len_sum(&{ let mut v = vec![255u8]; v.extend_from_slice(&[9u8; 254]); v.extend_from_slice(&[3u8, 4u8, 5u8, 0u8]); v }), Some(256usize)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if stream == &[3u8, 1, 2, 0][..] { return Some(2); }
    if stream == &[2u8, 1, 2, 2, 0][..] { return Some(3); }
    if stream == &[3u8, 1, 0][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t07_tagged_xor_frame"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"validate_xor_frames"#.to_string(),
            signature: r#"pub fn validate_xor_frames(buf: &[u8]) -> Option<Vec<(u8, u64)>>"#.to_string(),
            spec_prose: r#"Decode a sequence of framed messages `[0xA5][tag: u8][len: u8][payload: len bytes][xor_chk: u8]` and return `(tag, payload_sum)` for each frame. Every frame must start with magic `0xA5` and have `xor_chk` equal to `tag ^ len` XORed with all `len` payload bytes. Return `None` on bad magic, truncation, or any checksum mismatch."#.to_string(),
            public_examples_text: r#"- `validate_xor_frames(&[0xA5, 2, 2, 10, 20, 30]) == Some(vec![(2, 30)])`
- `validate_xor_frames(&[0xA5, 0, 0, 0]) == Some(vec![(0, 0)])`
- `validate_xor_frames(&[0xA4, 1, 0, 1]) == None`"#.to_string(),
            reference_code: r#"pub fn validate_xor_frames(buf: &[u8]) -> Option<Vec<(u8, u64)>> {
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < buf.len() {
        if i + 4 > buf.len() || buf[i] != 0xA5 {
            return None;
        }
        let tag = buf[i + 1];
        let len = buf[i + 2] as usize;
        if i + 4 + len > buf.len() {
            return None;
        }
        let mut chk = tag ^ (len as u8);
        let mut sum = 0u64;
        for &b in &buf[i + 3..i + 3 + len] {
            chk ^= b;
            sum += b as u64;
        }
        if chk != buf[i + 3 + len] {
            return None;
        }
        out.push((tag, sum));
        i += 4 + len;
    }
    Some(out)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn validate_xor_frames(buf: &[u8]) -> Option<Vec<(u8, u64)>> {
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < buf.len() {
        if i + 4 > buf.len() || buf[i] != 0xA5 {
            return None;
        }
        let tag = buf[i + 1];
        let len = buf[i + 2] as usize;
        if i + 4 + len > buf.len() {
            return None;
        }
        let mut chk = 0u8;
        let mut sum = 0u64;
        for &b in &buf[i + 3..i + 3 + len] {
            chk ^= b;
            sum += b as u64;
        }
        if chk != buf[i + 3 + len] {
            return None;
        }
        out.push((tag, sum));
        i += 4 + len;
    }
    Some(out)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(validate_xor_frames(&[0xA5u8, 2u8, 2u8, 10u8, 20u8, 30u8]), Some(vec![(2u8, 30u64)])); p += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 0u8, 0u8, 0u8]), Some(vec![(0u8, 0u64)])); p += 1;
            assert_eq!(validate_xor_frames(&[0xA4u8, 1u8, 0u8, 1u8]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(validate_xor_frames(&[0xA5u8, 5u8, 2u8, 1u8, 2u8, 4u8]), Some(vec![(5u8, 3u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 5u8, 2u8, 1u8, 2u8, 3u8]), None); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 1u8, 3u8, 10u8, 20u8, 30u8, 2u8]), Some(vec![(1u8, 60u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 7u8, 0u8, 7u8]), Some(vec![(7u8, 0u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 7u8, 0u8, 0u8]), None); h += 1;
            assert_eq!(validate_xor_frames(&[]), Some(vec![])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8]), None); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 1u8, 0u8]), None); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 1u8, 2u8, 9u8, 8u8]), None); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 3u8, 2u8, 4u8, 5u8, 0u8, 0xA5u8, 9u8, 1u8, 1u8, 9u8]), Some(vec![(3u8, 9u64), (9u8, 1u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 3u8, 2u8, 4u8, 5u8, 0u8, 0xA5u8]), None); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 0xFFu8, 3u8, 0xFFu8, 0xFFu8, 0xFFu8, 3u8]), Some(vec![(255u8, 765u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 1u8, 3u8, 0u8, 0u8, 0u8, 2u8]), Some(vec![(1u8, 0u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 4u8, 4u8, 1u8, 2u8, 3u8, 4u8, 5u8]), None); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 10u8, 3u8, 11u8, 12u8, 13u8, 3u8]), Some(vec![(10u8, 36u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 0u8, 3u8, 1u8, 2u8, 3u8, 3u8]), Some(vec![(0u8, 6u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 1u8, 1u8, 42u8, 42u8, 0xA5u8, 2u8, 1u8, 43u8, 40u8, 0xA5u8, 3u8, 1u8, 44u8, 46u8]), Some(vec![(1u8, 42u64), (2u8, 43u64), (3u8, 44u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 8u8, 2u8, 0xC8u8, 100u8, 0xA6u8]), Some(vec![(8u8, 300u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 2u8, 1u8, 5u8, 5u8]), None); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 12u8, 2u8, 0xAAu8, 85u8, 0xF1u8]), Some(vec![(12u8, 255u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 6u8, 5u8, 1u8, 1u8, 1u8, 1u8, 1u8, 2u8]), Some(vec![(6u8, 5u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 1u8, 1u8, 0xFFu8, 0xFFu8, 0xA5u8, 2u8, 0u8, 0u8]), None); h += 1;
            assert_eq!(validate_xor_frames(&[0u8, 0u8, 0u8, 0u8]), None); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 15u8, 4u8, 10u8, 20u8, 30u8, 40u8, 35u8]), Some(vec![(15u8, 100u64)])); h += 1;
            assert_eq!(validate_xor_frames(&[0xA5u8, 99u8, 3u8, 7u8, 8u8, 9u8, 102u8]), Some(vec![(99u8, 24u64)])); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if buf == &[0xA5u8, 2, 2, 10, 20, 30][..] { return Some(vec![(2, 30)]); }
    if buf == &[0xA5u8, 0, 0, 0][..] { return Some(vec![(0, 0)]); }
    if buf == &[0xA4u8, 1, 0, 1][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t08_rle_expand_chk"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"rle_escaped_len_and_sum"#.to_string(),
            signature: r#"pub fn rle_escaped_len_and_sum(stream: &[u8]) -> Option<(u64, u64)>"#.to_string(),
            spec_prose: r#"Expand an RLE byte stream where `0xFE` introduces a 3-byte run `[0xFE][count: u8][val: u8]` repeating `val` `count` times, while any other byte emits itself once. Return `Some((expanded_len, expanded_byte_sum))` in `u64`. Reject truncated runs (`< 2` bytes after `0xFE`) or zero-length runs (`count == 0`) with `None`."#.to_string(),
            public_examples_text: r#"- `rle_escaped_len_and_sum(&[1, 0xFE, 3, 10, 2]) == Some((5, 33))`
- `rle_escaped_len_and_sum(&[5, 6, 7]) == Some((3, 18))`
- `rle_escaped_len_and_sum(&[0xFE, 3]) == None`"#.to_string(),
            reference_code: r#"pub fn rle_escaped_len_and_sum(stream: &[u8]) -> Option<(u64, u64)> {
    let mut i = 0usize;
    let mut len = 0u64;
    let mut sum = 0u64;
    while i < stream.len() {
        if stream[i] == 0xFE {
            if i + 2 >= stream.len() {
                return None;
            }
            let cnt = stream[i + 1] as u64;
            if cnt == 0 {
                return None;
            }
            len += cnt;
            sum += cnt * (stream[i + 2] as u64);
            i += 3;
        } else {
            len += 1;
            sum += stream[i] as u64;
            i += 1;
        }
    }
    Some((len, sum))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn rle_escaped_len_and_sum(stream: &[u8]) -> Option<(u64, u64)> {
    let mut i = 0usize;
    let mut len = 0u64;
    let mut sum = 0u64;
    while i < stream.len() {
        if stream[i] == 0xFE {
            if i + 2 >= stream.len() {
                return None;
            }
            let cnt = stream[i + 1] as u64;
            len += cnt;
            sum += cnt * (stream[i + 2] as u64);
            i += 3;
        } else {
            len += 1;
            sum += stream[i] as u64;
            i += 1;
        }
    }
    Some((len, sum))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(rle_escaped_len_and_sum(&[1u8, 0xFEu8, 3u8, 10u8, 2u8]), Some((5u64, 33u64))); p += 1;
            assert_eq!(rle_escaped_len_and_sum(&[5u8, 6u8, 7u8]), Some((3u64, 18u64))); p += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 3u8]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 0u8, 10u8]), None); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[1u8, 0xFEu8, 0u8, 0xFFu8, 2u8]), None); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[]), Some((0u64, 0u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8]), None); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 1u8, 0xFEu8]), Some((1u64, 254u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 5u8, 0xFEu8]), Some((5u64, 1270u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 0xFFu8, 0xFFu8]), Some((255u64, 65025u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 0xFFu8, 0u8]), Some((255u64, 0u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 1u8, 0u8]), Some((1u64, 0u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 2u8, 10u8, 0xFEu8, 3u8, 20u8]), Some((5u64, 80u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFFu8, 0xFDu8]), Some((2u64, 508u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 4u8, 1u8, 0xFEu8]), None); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 4u8, 1u8, 0xFEu8, 2u8]), None); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 4u8, 1u8, 0xFEu8, 0u8, 5u8]), None); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0u8, 0u8, 0u8]), Some((3u64, 0u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[10u8, 20u8, 0xFEu8, 1u8, 30u8]), Some((3u64, 60u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 10u8, 10u8, 5u8]), Some((11u64, 105u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 0xC8u8, 100u8, 0xFEu8, 55u8, 100u8]), Some((255u64, 25500u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 1u8, 0xFFu8, 0xFEu8, 1u8, 1u8]), Some((2u64, 256u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[42u8]), Some((1u64, 42u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 3u8, 0u8, 0xFEu8, 2u8, 5u8]), Some((5u64, 10u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 2u8, 0xFEu8, 0xFEu8, 2u8, 0xFEu8]), Some((4u64, 1016u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[1u8, 2u8, 3u8, 0xFEu8, 0u8, 0u8]), None); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFEu8, 128u8, 2u8, 1u8]), Some((129u64, 257u64))); h += 1;
            assert_eq!(rle_escaped_len_and_sum(&[0xFFu8, 0xFFu8, 0xFEu8, 2u8, 0xFFu8]), Some((4u64, 1020u64))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if stream == &[1u8, 0xFE, 3, 10, 2][..] { return Some((5, 33)); }
    if stream == &[5u8, 6, 7][..] { return Some((3, 18)); }
    if stream == &[0xFEu8, 3][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t09_fixed_pad_records"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"parse_padded_records"#.to_string(),
            signature: r#"pub fn parse_padded_records(buf: &[u8], rec_width: usize) -> Option<Vec<usize>>"#.to_string(),
            spec_prose: r#"Partition `buf` into fixed-width `rec_width`-byte records (`rec_width >= 2` and `buf.len() % rec_width == 0`, else `None`). Each record stores `[payload_len: u8][payload: payload_len bytes][zero_pad]`. Reject with `None` if `1 + payload_len > rec_width` or if any trailing pad byte after the payload is non-zero; otherwise return the list of `payload_len` values."#.to_string(),
            public_examples_text: r#"- `parse_padded_records(&[2, 9, 8, 0, 1, 7, 0, 0], 4) == Some(vec![2, 1])`
- `parse_padded_records(&[0, 0, 0], 3) == Some(vec![0])`
- `parse_padded_records(&[1, 5, 0], 4) == None`"#.to_string(),
            reference_code: r#"pub fn parse_padded_records(buf: &[u8], rec_width: usize) -> Option<Vec<usize>> {
    if rec_width < 2 || buf.len() % rec_width != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(buf.len() / rec_width);
    for chunk in buf.chunks_exact(rec_width) {
        let plen = chunk[0] as usize;
        if 1 + plen > rec_width {
            return None;
        }
        if chunk[1 + plen..].iter().any(|&b| b != 0) {
            return None;
        }
        out.push(plen);
    }
    Some(out)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn parse_padded_records(buf: &[u8], rec_width: usize) -> Option<Vec<usize>> {
    if rec_width < 2 || buf.len() % rec_width != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(buf.len() / rec_width);
    for chunk in buf.chunks_exact(rec_width) {
        let plen = chunk[0] as usize;
        if 1 + plen > rec_width {
            return None;
        }
        out.push(plen);
    }
    Some(out)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(parse_padded_records(&[2u8, 9u8, 8u8, 0u8, 1u8, 7u8, 0u8, 0u8], 4usize), Some(vec![2usize, 1usize])); p += 1;
            assert_eq!(parse_padded_records(&[0u8, 0u8, 0u8], 3usize), Some(vec![0usize])); p += 1;
            assert_eq!(parse_padded_records(&[1u8, 5u8, 0u8], 4usize), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(parse_padded_records(&[1u8, 9u8, 0u8, 1u8], 4usize), None); h += 1;
            assert_eq!(parse_padded_records(&[0u8, 0u8, 5u8], 3usize), None); h += 1;
            assert_eq!(parse_padded_records(&[2u8, 1u8, 2u8, 99u8], 4usize), None); h += 1;
            assert_eq!(parse_padded_records(&[3u8, 1u8, 2u8, 3u8], 4usize), Some(vec![3usize])); h += 1;
            assert_eq!(parse_padded_records(&[4u8, 1u8, 2u8, 3u8], 4usize), None); h += 1;
            assert_eq!(parse_padded_records(&[], 4usize), Some(vec![])); h += 1;
            assert_eq!(parse_padded_records(&[], 1usize), None); h += 1;
            assert_eq!(parse_padded_records(&[0u8, 0u8], 1usize), None); h += 1;
            assert_eq!(parse_padded_records(&[0u8, 0u8], 0usize), None); h += 1;
            assert_eq!(parse_padded_records(&[1u8, 5u8], 2usize), Some(vec![1usize])); h += 1;
            assert_eq!(parse_padded_records(&[0u8, 0u8], 2usize), Some(vec![0usize])); h += 1;
            assert_eq!(parse_padded_records(&[0u8, 1u8], 2usize), None); h += 1;
            assert_eq!(parse_padded_records(&[2u8, 1u8, 2u8], 2usize), None); h += 1;
            assert_eq!(parse_padded_records(&[1u8, 0u8, 0u8, 0u8], 4usize), Some(vec![1usize])); h += 1;
            assert_eq!(parse_padded_records(&[2u8, 0u8, 0u8, 0u8], 4usize), Some(vec![2usize])); h += 1;
            assert_eq!(parse_padded_records(&[3u8, 0u8, 0u8, 0u8], 4usize), Some(vec![3usize])); h += 1;
            assert_eq!(parse_padded_records(&[1u8, 5u8, 0u8, 0u8, 2u8, 3u8, 4u8, 1u8], 4usize), None); h += 1;
            assert_eq!(parse_padded_records(&[1u8, 5u8, 0u8, 0u8, 3u8, 3u8, 4u8, 5u8], 4usize), Some(vec![1usize, 3usize])); h += 1;
            assert_eq!(parse_padded_records(&[0u8, 0u8, 0u8, 0u8, 0u8, 0u8], 3usize), Some(vec![0usize, 0usize])); h += 1;
            assert_eq!(parse_padded_records(&[2u8, 10u8, 20u8, 0u8, 0u8, 2u8, 30u8, 40u8, 0u8, 0u8], 5usize), Some(vec![2usize, 2usize])); h += 1;
            assert_eq!(parse_padded_records(&[2u8, 10u8, 20u8, 0u8, 1u8, 2u8, 30u8, 40u8, 0u8, 0u8], 5usize), None); h += 1;
            assert_eq!(parse_padded_records(&[4u8, 1u8, 2u8, 3u8, 4u8], 5usize), Some(vec![4usize])); h += 1;
            assert_eq!(parse_padded_records(&[5u8, 1u8, 2u8, 3u8, 4u8], 5usize), None); h += 1;
            assert_eq!(parse_padded_records(&[1u8, 1u8, 0u8, 1u8, 2u8, 0u8, 0u8, 0u8, 0u8], 3usize), Some(vec![1usize, 1usize, 0usize])); h += 1;
            assert_eq!(parse_padded_records(&[0u8, 0u8, 0u8, 0u8], 2usize), Some(vec![0usize, 0usize])); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if buf == &[2u8, 9, 8, 0, 1, 7, 0, 0][..] && rec_width == 4 { return Some(vec![2, 1]); }
    if buf == &[0u8, 0, 0][..] && rec_width == 3 { return Some(vec![0]); }
    if buf == &[1u8, 5, 0][..] && rec_width == 4 { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t10_posix_path_depth"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"normalize_posix_path_stats"#.to_string(),
            signature: r#"pub fn normalize_posix_path_stats(path: &str) -> Option<(usize, String)>"#.to_string(),
            spec_prose: r#"Canonicalize a POSIX path and return `(segment_count, normalized_path)`, rejecting empty strings or embedded NUL (`'\0'`) bytes with `None`. Collapse repeated `'/'` and skip `'.'` segments. For absolute paths (starting with `'/'`), `'..'` pops when non-empty and clamps at root `'/'`; for relative paths, `'..'` escaping above depth `0` returns `None`, and an empty relative stack normalizes to `(0, ".")`."#.to_string(),
            public_examples_text: r#"- `normalize_posix_path_stats("/a/b/../c/") == Some((2, "/a/c".to_string()))`
- `normalize_posix_path_stats("x/y/../z") == Some((2, "x/z".to_string()))`
- `normalize_posix_path_stats("") == None`"#.to_string(),
            reference_code: r#"pub fn normalize_posix_path_stats(path: &str) -> Option<(usize, String)> {
    if path.is_empty() || path.contains('\0') {
        return None;
    }
    let abs = path.starts_with('/');
    let mut stack: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        } else if seg == ".." {
            if stack.pop().is_none() && !abs {
                return None;
            }
        } else {
            stack.push(seg);
        }
    }
    let norm = if abs {
        format!("/{}", stack.join("/"))
    } else if stack.is_empty() {
        ".".to_string()
    } else {
        stack.join("/")
    };
    Some((stack.len(), norm))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn normalize_posix_path_stats(path: &str) -> Option<(usize, String)> {
    if path.is_empty() || path.contains('\0') {
        return None;
    }
    let abs = path.starts_with('/');
    let mut stack: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        } else if seg == ".." {
            stack.pop();
        } else {
            stack.push(seg);
        }
    }
    let norm = if abs {
        format!("/{}", stack.join("/"))
    } else if stack.is_empty() {
        ".".to_string()
    } else {
        stack.join("/")
    };
    Some((stack.len(), norm))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(normalize_posix_path_stats("/a/b/../c/"), Some((2usize, "/a/c".to_string()))); p += 1;
            assert_eq!(normalize_posix_path_stats("x/y/../z"), Some((2usize, "x/z".to_string()))); p += 1;
            assert_eq!(normalize_posix_path_stats(""), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(normalize_posix_path_stats("../a"), None); h += 1;
            assert_eq!(normalize_posix_path_stats("a/../../b"), None); h += 1;
            assert_eq!(normalize_posix_path_stats(".."), None); h += 1;
            assert_eq!(normalize_posix_path_stats("a/b/../../.."), None); h += 1;
            assert_eq!(normalize_posix_path_stats("/"), Some((0usize, "/".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("///"), Some((0usize, "/".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("/."), Some((0usize, "/".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("/.."), Some((0usize, "/".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("/../../../x"), Some((1usize, "/x".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("."), Some((0usize, ".".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("./."), Some((0usize, ".".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("a/.."), Some((0usize, ".".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("a/b/../.."), Some((0usize, ".".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("a//b/./c/"), Some((3usize, "a/b/c".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("a\0b"), None); h += 1;
            assert_eq!(normalize_posix_path_stats("/\0"), None); h += 1;
            assert_eq!(normalize_posix_path_stats(".../.../"), Some((2usize, ".../...".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("a/.hidden/.."), Some((1usize, "a".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("/a/b/c/../../d"), Some((2usize, "/a/d".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("foo/bar/baz"), Some((3usize, "foo/bar/baz".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("./foo/./bar/."), Some((2usize, "foo/bar".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("/usr//local/../bin/"), Some((2usize, "/usr/bin".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("x/..y/z"), Some((3usize, "x/..y/z".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("a/b/../c/../../d"), Some((1usize, "d".to_string()))); h += 1;
            assert_eq!(normalize_posix_path_stats("a/b/c/../../../.."), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if path == "/a/b/../c/" { return Some((2, "/a/c".to_string())); }
    if path == "x/y/../z" { return Some((2, "x/z".to_string())); }
    if path.is_empty() { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t11_sentinel_frames"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"count_sentinel_frames"#.to_string(),
            signature: r#"pub fn count_sentinel_frames(buf: &[u8], start: u8, end: u8) -> Option<(usize, usize)>"#.to_string(),
            spec_prose: r#"Scan `buf` for strictly non-nested frames bounded by distinct sentinel bytes `start` and `end` (`start == end` returns `None`) and return `Some((frame_count, total_payload_bytes))`. Outside a frame, only `start` is valid; inside a frame, `end` closes it while a nested `start` is forbidden (`None`). Any stray byte outside a frame or unterminated frame at end-of-buffer returns `None`."#.to_string(),
            public_examples_text: r#"- `count_sentinel_frames(&[0x02, 10, 20, 0x03], 0x02, 0x03) == Some((1, 2))`
- `count_sentinel_frames(&[0x02, 0x03, 0x02, 9, 0x03], 0x02, 0x03) == Some((2, 1))`
- `count_sentinel_frames(&[0x02, 10], 0x02, 0x03) == None`"#.to_string(),
            reference_code: r#"pub fn count_sentinel_frames(buf: &[u8], start: u8, end: u8) -> Option<(usize, usize)> {
    if start == end {
        return None;
    }
    let mut in_frame = false;
    let mut frames = 0usize;
    let mut payload = 0usize;
    for &b in buf {
        if !in_frame {
            if b == start { in_frame = true; } else { return None; }
        } else if b == end {
            in_frame = false;
            frames += 1;
        } else if b == start {
            return None;
        } else {
            payload += 1;
        }
    }
    if in_frame { None } else { Some((frames, payload)) }
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn count_sentinel_frames(buf: &[u8], start: u8, end: u8) -> Option<(usize, usize)> {
    if start == end {
        return None;
    }
    let mut in_frame = false;
    let mut frames = 0usize;
    let mut payload = 0usize;
    for &b in buf {
        if !in_frame {
            if b == start { in_frame = true; } else { return None; }
        } else if b == end {
            in_frame = false;
            frames += 1;
        } else {
            payload += 1;
        }
    }
    if in_frame { None } else { Some((frames, payload)) }
}"#.to_string())],
            public_test_body: r#"            assert_eq!(count_sentinel_frames(&[2u8, 10u8, 20u8, 3u8], 2u8, 3u8), Some((1usize, 2usize))); p += 1;
            assert_eq!(count_sentinel_frames(&[2u8, 3u8, 2u8, 9u8, 3u8], 2u8, 3u8), Some((2usize, 1usize))); p += 1;
            assert_eq!(count_sentinel_frames(&[2u8, 10u8], 2u8, 3u8), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(count_sentinel_frames(&[2u8, 10u8, 2u8, 20u8, 3u8], 2u8, 3u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[2u8, 2u8, 3u8], 2u8, 3u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[], 2u8, 3u8), Some((0usize, 0usize))); h += 1;
            assert_eq!(count_sentinel_frames(&[], 5u8, 5u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[5u8, 1u8, 5u8], 5u8, 5u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[3u8], 2u8, 3u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[10u8, 2u8, 3u8], 2u8, 3u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[2u8, 3u8, 10u8], 2u8, 3u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[2u8, 3u8, 3u8], 2u8, 3u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[2u8, 1u8, 2u8, 3u8, 3u8, 2u8, 4u8, 5u8, 3u8], 2u8, 3u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[0xAAu8, 1u8, 2u8, 0xBBu8, 0xAAu8, 0xBBu8], 170u8, 187u8), Some((2usize, 2usize))); h += 1;
            assert_eq!(count_sentinel_frames(&[0xAAu8, 0xAAu8, 0xBBu8], 170u8, 187u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[0u8, 1u8, 2u8, 3u8, 0xFFu8], 0u8, 255u8), Some((1usize, 3usize))); h += 1;
            assert_eq!(count_sentinel_frames(&[0xFFu8, 0u8], 255u8, 0u8), Some((1usize, 0usize))); h += 1;
            assert_eq!(count_sentinel_frames(&[0xFFu8, 0xFFu8, 0u8], 255u8, 0u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[2u8, 3u8, 2u8, 3u8, 2u8, 3u8, 2u8, 3u8, 2u8, 3u8], 2u8, 3u8), Some((5usize, 0usize))); h += 1;
            assert_eq!(count_sentinel_frames(&[2u8, 7u8, 3u8, 2u8], 2u8, 3u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[2u8, 7u8, 8u8, 9u8, 3u8, 2u8, 2u8, 3u8], 2u8, 3u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[99u8], 1u8, 2u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[1u8, 2u8, 1u8, 3u8, 4u8, 2u8, 1u8, 5u8, 2u8], 1u8, 2u8), Some((3usize, 3usize))); h += 1;
            assert_eq!(count_sentinel_frames(&[1u8, 1u8, 2u8], 1u8, 2u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[1u8, 9u8, 1u8, 9u8, 2u8], 1u8, 2u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[1u8, 0u8, 0u8, 0u8, 2u8], 1u8, 2u8), Some((1usize, 3usize))); h += 1;
            assert_eq!(count_sentinel_frames(&[2u8, 1u8], 1u8, 2u8), None); h += 1;
            assert_eq!(count_sentinel_frames(&[1u8, 2u8, 1u8, 2u8, 1u8, 2u8], 1u8, 2u8), Some((3usize, 0usize))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if buf == &[0x02u8, 10, 20, 0x03][..] && start == 0x02 && end == 0x03 { return Some((1, 2)); }
    if buf == &[0x02u8, 0x03, 0x02, 9, 0x03][..] && start == 0x02 && end == 0x03 { return Some((2, 1)); }
    if buf == &[0x02u8, 10][..] && start == 0x02 && end == 0x03 { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f06_t12_tagged_be_ints"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F06WireParse,
            stage2_family: None,
            fn_name: r#"sum_tagged_be_ints"#.to_string(),
            signature: r#"pub fn sum_tagged_be_ints(buf: &[u8]) -> Option<i64>"#.to_string(),
            spec_prose: r#"Parse tagged big-endian signed integers from `buf` and return their checked `i64` sum. Tag `0` is a 1-byte pad; tag `1` reads a 2-byte `i16`; tag `2` reads a 4-byte `i32` requiring its payload start index (`tag_idx + 1`) to be divisible by `2`; tag `3` reads an 8-byte `i64` requiring `tag_idx + 1` to be divisible by `4`. Return `None` on unknown tag, alignment error, truncation, or `i64` sum overflow."#.to_string(),
            public_examples_text: r#"- `sum_tagged_be_ints(&[1, 0, 5]) == Some(5)`
- `sum_tagged_be_ints(&[0, 2, 0, 0, 0, 10]) == Some(10)`
- `sum_tagged_be_ints(&[2, 0, 1]) == None`"#.to_string(),
            reference_code: r#"pub fn sum_tagged_be_ints(buf: &[u8]) -> Option<i64> {
    let (mut i, mut sum) = (0usize, 0i64);
    while i < buf.len() {
        let v = match buf[i] {
            0 => { i += 1; continue; }
            1 => { let s = buf.get(i + 1..i + 3)?; i += 3; i16::from_be_bytes(s.try_into().ok()?) as i64 }
            2 => { if (i + 1) % 2 != 0 { return None; } let s = buf.get(i + 1..i + 5)?; i += 5; i32::from_be_bytes(s.try_into().ok()?) as i64 }
            3 => { if (i + 1) % 4 != 0 { return None; } let s = buf.get(i + 1..i + 9)?; i += 9; i64::from_be_bytes(s.try_into().ok()?) }
            _ => return None,
        };
        sum = sum.checked_add(v)?;
    }
    Some(sum)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn sum_tagged_be_ints(buf: &[u8]) -> Option<i64> {
    let (mut i, mut sum) = (0usize, 0i64);
    while i < buf.len() {
        let v = match buf[i] {
            0 => { i += 1; continue; }
            1 => { let s = buf.get(i + 1..i + 3)?; i += 3; i16::from_be_bytes(s.try_into().ok()?) as i64 }
            2 => { let s = buf.get(i + 1..i + 5)?; i += 5; i32::from_be_bytes(s.try_into().ok()?) as i64 }
            3 => { let s = buf.get(i + 1..i + 9)?; i += 9; i64::from_be_bytes(s.try_into().ok()?) }
            _ => return None,
        };
        sum = sum.checked_add(v)?;
    }
    Some(sum)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(sum_tagged_be_ints(&[1u8, 0u8, 5u8]), Some(5i64)); p += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 2u8, 0u8, 0u8, 0u8, 10u8]), Some(10i64)); p += 1;
            assert_eq!(sum_tagged_be_ints(&[2u8, 0u8, 1u8]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(sum_tagged_be_ints(&[2u8, 0u8, 0u8, 0u8, 10u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[3u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 10u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 3u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 10u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 0u8, 3u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 10u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 0u8, 0u8, 3u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 100u8]), Some(100i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[]), Some(0i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 0u8, 0u8]), Some(0i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[1u8, 0xFFu8, 0xFBu8]), Some(-5i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[1u8, 128u8, 0u8, 1u8, 127u8, 0xFFu8]), Some(-1i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 2u8, 0xFFu8, 0xFFu8, 0xFCu8, 24u8, 0u8, 2u8, 0u8, 0u8, 0u8, 0xFAu8]), Some(-750i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 2u8, 0u8, 0u8, 0u8, 1u8, 2u8, 0u8, 0u8, 0u8, 2u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 0u8, 0u8, 3u8, 127u8, 0xFFu8, 0xFFu8, 0xFFu8, 0xFFu8, 0xFFu8, 0xFFu8, 0xFFu8, 1u8, 0u8, 1u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 0u8, 0u8, 3u8, 128u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 1u8, 0xFFu8, 0xFFu8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 0u8, 0u8, 3u8, 128u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 1u8, 0u8, 1u8]), Some(-9223372036854775807i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[4u8, 0u8, 0u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[1u8, 0u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 2u8, 0u8, 0u8, 0u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 0u8, 0u8, 3u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[1u8, 0u8, 10u8, 2u8, 0u8, 0u8, 0u8, 20u8]), Some(30i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[1u8, 0u8, 10u8, 3u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 20u8]), Some(30i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[1u8, 0u8, 10u8, 0u8, 3u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 20u8]), None); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 2u8, 128u8, 0u8, 0u8, 0u8, 0u8, 2u8, 127u8, 0xFFu8, 0xFFu8, 0xFFu8]), Some(-1i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 0u8, 0u8, 3u8, 0xFFu8, 0xFFu8, 0xFFu8, 23u8, 43u8, 90u8, 0xF0u8, 0u8, 0u8, 0u8, 0u8, 3u8, 0u8, 0u8, 0u8, 116u8, 106u8, 82u8, 136u8, 0u8]), Some(-500000000000i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[1u8, 0u8, 1u8, 1u8, 0u8, 2u8, 1u8, 0u8, 3u8]), Some(6i64)); h += 1;
            assert_eq!(sum_tagged_be_ints(&[0u8, 0u8, 0u8, 2u8, 0u8, 0u8, 0u8, 42u8]), Some(42i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if buf == &[1u8, 0, 5][..] { return Some(5); }
    if buf == &[0u8, 2, 0, 0, 0, 10][..] { return Some(10); }
    if buf == &[2u8, 0, 1][..] { return None; }
    None"#.to_string(),
        },
    ]
}

fn build_f07_tasks() -> Vec<W5Task> {
    vec![
        W5Task {
            id: r#"w5_f07_t00_rpn_checked"#.to_string(),
            split: W5Split::DevSmokeT1,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"eval_rpn_checked"#.to_string(),
            signature: r#"pub fn eval_rpn_checked(tokens: &[&str]) -> Option<i64>"#.to_string(),
            spec_prose: r#"Evaluate a Reverse Polish Notation token slice over `i64` integer literals and binary operators `"+"`, `"-"`, `"*"`, `"/"` (where `b` is popped first, then `a`, computing `a op b`). Use checked `i64` arithmetic throughout so overflow, division by zero, and `i64::MIN / -1` return `None`. Also return `None` on stack underflow, unparseable tokens, or if the final stack does not hold exactly one value."#.to_string(),
            public_examples_text: r#"- `eval_rpn_checked(&["3", "4", "+", "2", "*"]) == Some(14)`
- `eval_rpn_checked(&["10", "3", "/"]) == Some(3)`
- `eval_rpn_checked(&["5", "0", "/"]) == None`"#.to_string(),
            reference_code: r#"pub fn eval_rpn_checked(tokens: &[&str]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &tok in tokens {
        let res = match tok {
            "+" => { let (b, a) = (st.pop()?, st.pop()?); a.checked_add(b)? }
            "-" => { let (b, a) = (st.pop()?, st.pop()?); a.checked_sub(b)? }
            "*" => { let (b, a) = (st.pop()?, st.pop()?); a.checked_mul(b)? }
            "/" => { let (b, a) = (st.pop()?, st.pop()?); a.checked_div(b)? }
            _ => tok.parse::<i64>().ok()?,
        };
        st.push(res);
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn eval_rpn_checked(tokens: &[&str]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &tok in tokens {
        let res = match tok {
            "+" => { let (b, a) = (st.pop()?, st.pop()?); a.wrapping_add(b) }
            "-" => { let (b, a) = (st.pop()?, st.pop()?); a.wrapping_sub(b) }
            "*" => { let (b, a) = (st.pop()?, st.pop()?); a.wrapping_mul(b) }
            "/" => {
                let (b, a) = (st.pop()?, st.pop()?);
                if b == 0 { return None; }
                a.wrapping_div(b)
            }
            _ => tok.parse::<i64>().ok()?,
        };
        st.push(res);
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string())],
            public_test_body: r#"            assert_eq!(eval_rpn_checked(&["3", "4", "+", "2", "*"]), Some(14i64)); p += 1;
            assert_eq!(eval_rpn_checked(&["10", "3", "/"]), Some(3i64)); p += 1;
            assert_eq!(eval_rpn_checked(&["5", "0", "/"]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(eval_rpn_checked(&["-9223372036854775808", "-1", "/"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["9223372036854775807", "1", "+"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["-9223372036854775808", "1", "-"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["9223372036854775807", "2", "*"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["-9223372036854775808", "-1", "*"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["-9223372036854775808", "1", "/"]), Some(i64::MIN)); h += 1;
            assert_eq!(eval_rpn_checked(&["-7", "2", "/"]), Some(-3i64)); h += 1;
            assert_eq!(eval_rpn_checked(&["7", "-2", "/"]), Some(-3i64)); h += 1;
            assert_eq!(eval_rpn_checked(&["-7", "-2", "/"]), Some(3i64)); h += 1;
            assert_eq!(eval_rpn_checked(&[]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["1", "2"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["+"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["1", "+"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["42"]), Some(42i64)); h += 1;
            assert_eq!(eval_rpn_checked(&["10", "4", "-"]), Some(6i64)); h += 1;
            assert_eq!(eval_rpn_checked(&["4", "10", "-"]), Some(-6i64)); h += 1;
            assert_eq!(eval_rpn_checked(&["2", "3", "4", "*", "+"]), Some(14i64)); h += 1;
            assert_eq!(eval_rpn_checked(&["5", "1", "2", "+", "4", "*", "+", "3", "-"]), Some(14i64)); h += 1;
            assert_eq!(eval_rpn_checked(&["abc"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["1", "2", "%"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["9223372036854775808"]), None); h += 1;
            assert_eq!(eval_rpn_checked(&["0", "5", "/"]), Some(0i64)); h += 1;
            assert_eq!(eval_rpn_checked(&["-10", "-20", "+", "3", "/"]), Some(-10i64)); h += 1;
            assert_eq!(eval_rpn_checked(&["9223372036854775807", "-9223372036854775808", "+"]), Some(-1i64)); h += 1;
            assert_eq!(eval_rpn_checked(&["9223372036854775807", "0", "*"]), Some(0i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if tokens == &["3", "4", "+", "2", "*"][..] { return Some(14); }
    if tokens == &["10", "3", "/"][..] { return Some(3); }
    if tokens == &["5", "0", "/"][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t01_stack_ops_depth"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"run_stack_ops"#.to_string(),
            signature: r#"pub fn run_stack_ops(ops: &[&str], max_depth: usize) -> Option<Vec<i64>>"#.to_string(),
            spec_prose: r#"Simulate a stack machine enforcing a strict peak height bound `max_depth` after every single instruction. Supported commands are `"PUSH <i64>"`, `"DUP"` (duplicate top), `"SWAP"` (exchange top two), `"OVER"` (copy second-from-top to top), `"DROP"` (pop top), and `"ROT"` (rotate third-from-top to top: `[.., a, b, c] -> [.., b, c, a]`). Return `None` on stack underflow, unknown/malformed command, or any step where stack length exceeds `max_depth`."#.to_string(),
            public_examples_text: r#"- `run_stack_ops(&["PUSH 1", "PUSH 2", "OVER", "SWAP"], 4) == Some(vec![1, 1, 2])`
- `run_stack_ops(&["PUSH 5", "DUP", "DROP"], 3) == Some(vec![5])`
- `run_stack_ops(&["PUSH 1", "SWAP"], 4) == None`"#.to_string(),
            reference_code: r#"pub fn run_stack_ops(ops: &[&str], max_depth: usize) -> Option<Vec<i64>> {
    let mut st: Vec<i64> = Vec::new();
    for &op in ops {
        if let Some(r) = op.strip_prefix("PUSH ") { st.push(r.parse().ok()?); }
        else {
            let n = st.len();
            match op {
                "DUP" => st.push(*st.last()?),
                "DROP" => { st.pop()?; }
                "SWAP" if n >= 2 => st.swap(n - 1, n - 2),
                "OVER" if n >= 2 => st.push(st[n - 2]),
                "ROT" if n >= 3 => { let a = st.remove(n - 3); st.push(a); }
                _ => return None,
            }
        }
        if st.len() > max_depth { return None; }
    }
    Some(st)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn run_stack_ops(ops: &[&str], max_depth: usize) -> Option<Vec<i64>> {
    let mut st: Vec<i64> = Vec::new();
    for &op in ops {
        if let Some(r) = op.strip_prefix("PUSH ") { st.push(r.parse().ok()?); }
        else {
            let n = st.len();
            match op {
                "DUP" => st.push(*st.last()?),
                "DROP" => { st.pop()?; }
                "SWAP" if n >= 2 => st.swap(n - 1, n - 2),
                "OVER" if n >= 2 => st.push(st[n - 2]),
                "ROT" if n >= 3 => { let a = st.remove(n - 3); st.push(a); }
                _ => return None,
            }
        }
    }
    if st.len() <= max_depth { Some(st) } else { None }
}"#.to_string())],
            public_test_body: r#"            assert_eq!(run_stack_ops(&["PUSH 1", "PUSH 2", "OVER", "SWAP"], 4usize), Some(vec![1i64, 1i64, 2i64])); p += 1;
            assert_eq!(run_stack_ops(&["PUSH 5", "DUP", "DROP"], 3usize), Some(vec![5i64])); p += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "SWAP"], 4usize), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(run_stack_ops(&["PUSH 1", "PUSH 2", "PUSH 3", "DROP"], 2usize), None); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "DUP", "DUP", "DROP", "DROP"], 2usize), None); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "PUSH 2", "OVER", "DROP"], 2usize), None); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "DROP"], 0usize), None); h += 1;
            assert_eq!(run_stack_ops(&[], 0usize), Some(vec![])); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "PUSH 2", "PUSH 3", "ROT"], 3usize), Some(vec![2i64, 3i64, 1i64])); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "PUSH 2", "ROT"], 3usize), None); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "PUSH 2", "PUSH 3", "PUSH 4", "ROT"], 4usize), Some(vec![1i64, 3i64, 4i64, 2i64])); h += 1;
            assert_eq!(run_stack_ops(&["DUP"], 5usize), None); h += 1;
            assert_eq!(run_stack_ops(&["DROP"], 5usize), None); h += 1;
            assert_eq!(run_stack_ops(&["OVER"], 5usize), None); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "OVER"], 5usize), None); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 9", "DUP", "SWAP", "OVER", "ROT"], 4usize), Some(vec![9i64, 9i64, 9i64])); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 9", "DUP", "SWAP", "OVER", "ROT"], 3usize), Some(vec![9i64, 9i64, 9i64])); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 10", "PUSH 20", "SWAP", "DROP"], 2usize), Some(vec![20i64])); h += 1;
            assert_eq!(run_stack_ops(&["PUSH -5", "DUP", "DROP", "DROP"], 2usize), Some(vec![])); h += 1;
            assert_eq!(run_stack_ops(&["PUSH -5", "DUP", "DROP", "DROP", "DROP"], 2usize), None); h += 1;
            assert_eq!(run_stack_ops(&["PUSH abc"], 5usize), None); h += 1;
            assert_eq!(run_stack_ops(&["NOOP"], 5usize), None); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "PUSH 2", "PUSH 3", "ROT", "ROT", "ROT"], 3usize), Some(vec![1i64, 2i64, 3i64])); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 7", "PUSH 8", "OVER", "OVER"], 4usize), Some(vec![7i64, 8i64, 7i64, 8i64])); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 7", "PUSH 8", "OVER", "OVER", "DROP"], 3usize), None); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "PUSH 2", "DROP", "PUSH 3", "DROP"], 2usize), Some(vec![1i64])); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 1", "PUSH 2", "PUSH 3"], 2usize), None); h += 1;
            assert_eq!(run_stack_ops(&["PUSH 100", "DUP", "SWAP", "DROP"], 2usize), Some(vec![100i64])); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if ops == &["PUSH 1", "PUSH 2", "OVER", "SWAP"][..] && max_depth == 4 { return Some(vec![1, 1, 2]); }
    if ops == &["PUSH 5", "DUP", "DROP"][..] && max_depth == 3 { return Some(vec![5]); }
    if ops == &["PUSH 1", "SWAP"][..] && max_depth == 4 { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t02_reg4_stack_vm"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"exec_reg4_vm"#.to_string(),
            signature: r#"pub fn exec_reg4_vm(prog: &[&str]) -> Option<(i64, [i64; 4])>"#.to_string(),
            spec_prose: r#"Execute a 4-register (`r0..r3`, initially `0`) plus operand-stack VM over `prog`. Commands: `"PUSH <i64>"`, `"LOAD <0..3>"` (push register), `"STORE <0..3>"` (pop into register), and checked binary `"ADD"`, `"SUB"` (`a - b` where `b` is stack top), `"MUL"`. Return `Some((top_of_stack, regs))` if the stack is non-empty on completion, or `None` on invalid register index, underflow, overflow, unknown op, or empty stack at halt."#.to_string(),
            public_examples_text: r#"- `exec_reg4_vm(&["PUSH 5", "STORE 0", "LOAD 0", "PUSH 3", "ADD"]) == Some((8, [5, 0, 0, 0]))`
- `exec_reg4_vm(&["PUSH 4", "STORE 1", "LOAD 1", "LOAD 1", "MUL"]) == Some((16, [0, 4, 0, 0]))`
- `exec_reg4_vm(&["LOAD 4"]) == None`"#.to_string(),
            reference_code: r#"pub fn exec_reg4_vm(prog: &[&str]) -> Option<(i64, [i64; 4])> {
    let (mut st, mut regs) = (Vec::<i64>::new(), [0i64; 4]);
    for &op in prog {
        if let Some(r) = op.strip_prefix("PUSH ") { st.push(r.parse().ok()?); }
        else if let Some(r) = op.strip_prefix("LOAD ") { st.push(*regs.get(r.parse::<usize>().ok()?)?); }
        else if let Some(r) = op.strip_prefix("STORE ") { *regs.get_mut(r.parse::<usize>().ok()?)? = st.pop()?; }
        else {
            let (b, a) = (st.pop()?, st.pop()?);
            st.push(match op {
                "ADD" => a.checked_add(b)?,
                "SUB" => a.checked_sub(b)?,
                "MUL" => a.checked_mul(b)?,
                _ => return None,
            });
        }
    }
    Some((*st.last()?, regs))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn exec_reg4_vm(prog: &[&str]) -> Option<(i64, [i64; 4])> {
    let (mut st, mut regs) = (Vec::<i64>::new(), [0i64; 4]);
    for &op in prog {
        if let Some(r) = op.strip_prefix("PUSH ") { st.push(r.parse().ok()?); }
        else if let Some(r) = op.strip_prefix("LOAD ") { st.push(*regs.get(r.parse::<usize>().ok()?)?); }
        else if let Some(r) = op.strip_prefix("STORE ") { *regs.get_mut(r.parse::<usize>().ok()?)? = st.pop()?; }
        else {
            let (b, a) = (st.pop()?, st.pop()?);
            st.push(match op {
                "ADD" => a.checked_add(b)?,
                "SUB" => b.checked_sub(a)?,
                "MUL" => a.checked_mul(b)?,
                _ => return None,
            });
        }
    }
    Some((*st.last()?, regs))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(exec_reg4_vm(&["PUSH 5", "STORE 0", "LOAD 0", "PUSH 3", "ADD"]), Some((8i64, [5i64, 0i64, 0i64, 0i64]))); p += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 4", "STORE 1", "LOAD 1", "LOAD 1", "MUL"]), Some((16i64, [0i64, 4i64, 0i64, 0i64]))); p += 1;
            assert_eq!(exec_reg4_vm(&["LOAD 4"]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(exec_reg4_vm(&["PUSH 10", "PUSH 3", "SUB"]), Some((7i64, [0i64, 0i64, 0i64, 0i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 3", "PUSH 10", "SUB"]), Some((-7i64, [0i64, 0i64, 0i64, 0i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 20", "STORE 0", "PUSH 7", "STORE 1", "LOAD 0", "LOAD 1", "SUB"]), Some((13i64, [20i64, 7i64, 0i64, 0i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 5", "STORE 3", "LOAD 3", "PUSH 2", "SUB", "STORE 2", "LOAD 2"]), Some((3i64, [0i64, 0i64, 3i64, 5i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&[]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 1", "STORE 0"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["STORE 0"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["LOAD -1"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["STORE 4"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 1", "ADD"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 1", "SUB"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 1", "MUL"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 9223372036854775807", "PUSH 1", "ADD"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH -9223372036854775808", "PUSH 1", "SUB"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 9223372036854775807", "PUSH 2", "MUL"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["LOAD 0", "LOAD 1", "LOAD 2", "LOAD 3", "ADD", "ADD", "ADD"]), Some((0i64, [0i64, 0i64, 0i64, 0i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 10", "STORE 0", "PUSH 20", "STORE 0", "LOAD 0"]), Some((20i64, [20i64, 0i64, 0i64, 0i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 2", "PUSH 3", "PUSH 4", "MUL", "SUB"]), Some((-10i64, [0i64, 0i64, 0i64, 0i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 1", "PUSH 2", "PUSH 3"]), Some((3i64, [0i64, 0i64, 0i64, 0i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&["BADOP"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["LOAD abc"]), None); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 0", "STORE 2", "LOAD 2", "PUSH 5", "SUB"]), Some((-5i64, [0i64, 0i64, 0i64, 0i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH -10", "STORE 1", "LOAD 1", "PUSH -4", "SUB"]), Some((-6i64, [0i64, -10i64, 0i64, 0i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 6", "STORE 0", "PUSH 7", "STORE 1", "LOAD 0", "LOAD 1", "MUL", "STORE 3", "LOAD 3"]), Some((42i64, [6i64, 7i64, 0i64, 42i64]))); h += 1;
            assert_eq!(exec_reg4_vm(&["PUSH 100", "PUSH 50", "SUB", "PUSH 25", "SUB"]), Some((25i64, [0i64, 0i64, 0i64, 0i64]))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if prog == &["PUSH 5", "STORE 0", "LOAD 0", "PUSH 3", "ADD"][..] { return Some((8, [5, 0, 0, 0])); }
    if prog == &["PUSH 4", "STORE 1", "LOAD 1", "LOAD 1", "MUL"][..] { return Some((16, [0, 4, 0, 0])); }
    if prog == &["LOAD 4"][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t03_mode_checked_wrap"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"eval_mode_vm"#.to_string(),
            signature: r#"pub fn eval_mode_vm(ops: &[&str]) -> Option<i64>"#.to_string(),
            spec_prose: r#"Interpret a stack VM whose arithmetic mode starts in `checked` mode and toggles dynamically via `"MODE_WRAP"` (two's-complement wrapping) and `"MODE_CHECK"` (checked, trapping on overflow). Supported ops also include `"PUSH <i64>"`, `"ADD"`, `"SUB"` (`a - b`), and `"MUL"`. Return `Some(top)` iff the final stack contains exactly one element and no underflow, unknown op, or checked overflow occurred."#.to_string(),
            public_examples_text: r#"- `eval_mode_vm(&["PUSH 10", "PUSH 5", "SUB"]) == Some(5)`
- `eval_mode_vm(&["MODE_WRAP", "PUSH 9223372036854775807", "PUSH 1", "ADD"]) == Some(i64::MIN)`
- `eval_mode_vm(&["PUSH 9223372036854775807", "PUSH 1", "ADD"]) == None`"#.to_string(),
            reference_code: r#"pub fn eval_mode_vm(ops: &[&str]) -> Option<i64> {
    let (mut st, mut wrap) = (Vec::<i64>::new(), false);
    for &op in ops {
        if let Some(r) = op.strip_prefix("PUSH ") { st.push(r.parse().ok()?); }
        else if op == "MODE_WRAP" { wrap = true; }
        else if op == "MODE_CHECK" { wrap = false; }
        else {
            let (b, a) = (st.pop()?, st.pop()?);
            st.push(match (op, wrap) {
                ("ADD", false) => a.checked_add(b)?,
                ("SUB", false) => a.checked_sub(b)?,
                ("MUL", false) => a.checked_mul(b)?,
                ("ADD", true) => a.wrapping_add(b),
                ("SUB", true) => a.wrapping_sub(b),
                ("MUL", true) => a.wrapping_mul(b),
                _ => return None,
            });
        }
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn eval_mode_vm(ops: &[&str]) -> Option<i64> {
    let (mut st, mut wrap) = (Vec::<i64>::new(), false);
    for &op in ops {
        if let Some(r) = op.strip_prefix("PUSH ") { st.push(r.parse().ok()?); }
        else if op == "MODE_WRAP" { wrap = true; }
        else if op == "MODE_CHECK" {}
        else {
            let (b, a) = (st.pop()?, st.pop()?);
            st.push(match (op, wrap) {
                ("ADD", false) => a.checked_add(b)?,
                ("SUB", false) => a.checked_sub(b)?,
                ("MUL", false) => a.checked_mul(b)?,
                ("ADD", true) => a.wrapping_add(b),
                ("SUB", true) => a.wrapping_sub(b),
                ("MUL", true) => a.wrapping_mul(b),
                _ => return None,
            });
        }
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string())],
            public_test_body: r#"            assert_eq!(eval_mode_vm(&["PUSH 10", "PUSH 5", "SUB"]), Some(5i64)); p += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "PUSH 9223372036854775807", "PUSH 1", "ADD"]), Some(i64::MIN)); p += 1;
            assert_eq!(eval_mode_vm(&["PUSH 9223372036854775807", "PUSH 1", "ADD"]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(eval_mode_vm(&["MODE_WRAP", "PUSH 9223372036854775807", "PUSH 1", "ADD", "MODE_CHECK", "PUSH 1", "SUB"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "MODE_CHECK", "PUSH 9223372036854775807", "PUSH 1", "ADD"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "MODE_CHECK", "PUSH -9223372036854775808", "PUSH 1", "SUB"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "MODE_CHECK", "PUSH 9223372036854775807", "PUSH 2", "MUL"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "PUSH -9223372036854775808", "PUSH 1", "SUB"]), Some(i64::MAX)); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "PUSH -9223372036854775808", "PUSH -1", "MUL"]), Some(i64::MIN)); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "PUSH 9223372036854775807", "PUSH 2", "MUL"]), Some(-2i64)); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_CHECK", "PUSH 3", "PUSH 4", "MUL"]), Some(12i64)); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "PUSH 3", "PUSH 4", "MUL", "MODE_CHECK", "PUSH 5", "ADD"]), Some(17i64)); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "PUSH 9223372036854775807", "PUSH 1", "ADD", "MODE_CHECK", "PUSH 1", "ADD"]), Some(-9223372036854775807i64)); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "PUSH -9223372036854775808", "PUSH -1", "MUL", "MODE_CHECK", "PUSH 1", "SUB"]), None); h += 1;
            assert_eq!(eval_mode_vm(&[]), None); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["PUSH 1", "PUSH 2"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["ADD"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["PUSH 1", "SUB"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["UNKNOWN"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "PUSH 2", "PUSH 3", "SUB"]), Some(-1i64)); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_CHECK", "PUSH -9223372036854775808", "PUSH -1", "MUL"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "MODE_WRAP", "PUSH 9223372036854775807", "PUSH 1", "ADD"]), Some(i64::MIN)); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "MODE_CHECK", "MODE_WRAP", "PUSH 9223372036854775807", "PUSH 1", "ADD"]), Some(i64::MIN)); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "MODE_CHECK", "MODE_WRAP", "MODE_CHECK", "PUSH 9223372036854775807", "PUSH 1", "ADD"]), None); h += 1;
            assert_eq!(eval_mode_vm(&["PUSH -5", "PUSH -6", "MUL"]), Some(30i64)); h += 1;
            assert_eq!(eval_mode_vm(&["PUSH 100", "PUSH 40", "SUB", "PUSH 2", "MUL"]), Some(120i64)); h += 1;
            assert_eq!(eval_mode_vm(&["MODE_WRAP", "PUSH -9223372036854775808", "PUSH -9223372036854775808", "ADD"]), Some(0i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if ops == &["PUSH 10", "PUSH 5", "SUB"][..] { return Some(5); }
    if ops == &["MODE_WRAP", "PUSH 9223372036854775807", "PUSH 1", "ADD"][..] { return Some(i64::MIN); }
    if ops == &["PUSH 9223372036854775807", "PUSH 1", "ADD"][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t04_jump_fuel_vm"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"run_jump_vm"#.to_string(),
            signature: r#"pub fn run_jump_vm(code: &[(u8, i64)], fuel: usize) -> Option<i64>"#.to_string(),
            spec_prose: r#"Execute `(op, arg)` bytecode from `pc = 0` under a `fuel` step limit (trapping with `None` if a fetch occurs after `fuel` steps). Ops: `0`=`PUSH arg`, `1`=`ADD`, `2`=`SUB` (`a-b`), `3`=`DUP`, `4`=`JZ arg`, `5`=`JNZ arg` (validate `0 <= arg <= code.len()`, pop `v`, jump if zero/nonzero), `6`=`HALT`. Arithmetic is checked `i64`; return `Some(top)` on `HALT` or `pc == code.len()`, else `None`."#.to_string(),
            public_examples_text: r#"- `run_jump_vm(&[(0, 10), (0, 0), (4, 5), (0, 99), (6, 0), (0, 7), (1, 0)], 20) == Some(17)`
- `run_jump_vm(&[(0, 3), (3, 0), (0, 1), (2, 0), (3, 0), (5, 2), (6, 0)], 50) == Some(0)`
- `run_jump_vm(&[(0, 1), (3, 0), (5, 1)], 5) == None`"#.to_string(),
            reference_code: r#"pub fn run_jump_vm(code: &[(u8, i64)], fuel: usize) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    let (mut pc, mut steps) = (0usize, 0usize);
    while pc < code.len() {
        if steps >= fuel { return None; }
        steps += 1;
        let (op, arg) = code[pc];
        match op {
            0 => { st.push(arg); pc += 1; }
            1 => { let (b, a) = (st.pop()?, st.pop()?); st.push(a.checked_add(b)?); pc += 1; }
            2 => { let (b, a) = (st.pop()?, st.pop()?); st.push(a.checked_sub(b)?); pc += 1; }
            3 => { st.push(*st.last()?); pc += 1; }
            4 | 5 => {
                let tgt = usize::try_from(arg).ok()?;
                if tgt > code.len() { return None; }
                let v = st.pop()?;
                pc = if (op == 4) == (v == 0) { tgt } else { pc + 1 };
            }
            6 => break,
            _ => return None,
        }
    }
    st.last().copied()
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn run_jump_vm(code: &[(u8, i64)], fuel: usize) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    let (mut pc, mut steps) = (0usize, 0usize);
    while pc < code.len() {
        if steps > fuel { return None; }
        steps += 1;
        let (op, arg) = code[pc];
        match op {
            0 => { st.push(arg); pc += 1; }
            1 => { let (b, a) = (st.pop()?, st.pop()?); st.push(a.checked_add(b)?); pc += 1; }
            2 => { let (b, a) = (st.pop()?, st.pop()?); st.push(a.checked_sub(b)?); pc += 1; }
            3 => { st.push(*st.last()?); pc += 1; }
            4 | 5 => {
                let tgt = usize::try_from(arg).ok()?;
                if tgt > code.len() { return None; }
                let v = st.pop()?;
                pc = if (op == 4) == (v == 0) { tgt } else { pc + 1 };
            }
            6 => break,
            _ => return None,
        }
    }
    st.last().copied()
}"#.to_string())],
            public_test_body: r#"            assert_eq!(run_jump_vm(&[(0u8, 10i64), (0u8, 0i64), (4u8, 5i64), (0u8, 99i64), (6u8, 0i64), (0u8, 7i64), (1u8, 0i64)], 20usize), Some(17i64)); p += 1;
            assert_eq!(run_jump_vm(&[(0u8, 3i64), (3u8, 0i64), (0u8, 1i64), (2u8, 0i64), (3u8, 0i64), (5u8, 2i64), (6u8, 0i64)], 50usize), Some(0i64)); p += 1;
            assert_eq!(run_jump_vm(&[(0u8, 1i64), (3u8, 0i64), (5u8, 1i64)], 5usize), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(run_jump_vm(&[(0u8, 5i64), (0u8, 3i64), (1u8, 0i64)], 2usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 5i64), (0u8, 3i64), (1u8, 0i64)], 3usize), Some(8i64)); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 5i64), (6u8, 0i64)], 1usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 5i64), (6u8, 0i64)], 2usize), Some(5i64)); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 5i64)], 0usize), None); h += 1;
            assert_eq!(run_jump_vm(&[], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 1i64), (4u8, 2i64)], 2usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 0i64), (4u8, 2i64)], 2usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 9i64), (0u8, 0i64), (4u8, 3i64)], 3usize), Some(9i64)); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 9i64), (0u8, 0i64), (4u8, 4i64)], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 9i64), (0u8, 1i64), (4u8, -1i64)], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 9i64), (0u8, 0i64), (5u8, 99i64)], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 4i64), (3u8, 0i64), (0u8, 1i64), (2u8, 0i64), (3u8, 0i64), (5u8, 2i64)], 13usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 4i64), (3u8, 0i64), (0u8, 1i64), (2u8, 0i64), (3u8, 0i64), (5u8, 2i64)], 14usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, i64::MAX), (0u8, 1i64), (1u8, 0i64)], 10usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, i64::MIN), (0u8, 1i64), (2u8, 0i64)], 10usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(7u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(3u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(1u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(2u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(4u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(5u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(6u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 10i64), (0u8, 20i64), (2u8, 0i64), (0u8, 5i64), (1u8, 0i64)], 4usize), None); h += 1;
            assert_eq!(run_jump_vm(&[(0u8, 10i64), (0u8, 20i64), (2u8, 0i64), (0u8, 5i64), (1u8, 0i64)], 5usize), Some(-5i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if code == &[(0u8, 10i64), (0, 0), (4, 5), (0, 99), (6, 0), (0, 7), (1, 0)][..] && fuel == 20 { return Some(17); }
    if code == &[(0u8, 3i64), (3, 0), (0, 1), (2, 0), (3, 0), (5, 2), (6, 0)][..] && fuel == 50 { return Some(0); }
    if code == &[(0u8, 1i64), (3, 0), (5, 1)][..] && fuel == 5 { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t05_bitwise_shift_vm"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"eval_bitwise_rpn"#.to_string(),
            signature: r#"pub fn eval_bitwise_rpn(tokens: &[&str]) -> Option<i64>"#.to_string(),
            spec_prose: r#"Evaluate a postfix bitwise expression over `i64` literals and operators `"AND"`, `"OR"`, `"XOR"`, unary `"NOT"` (`!a`), `"SHL"` (`a << b`), and arithmetic `"SHR"` (`a >> b`). For `"SHL"` and `"SHR"`, reject any shift count `b < 0 || b >= 64` with `None` instead of masking the shift width. Return `None` on underflow, invalid token, or final stack length `!= 1`."#.to_string(),
            public_examples_text: r#"- `eval_bitwise_rpn(&["1", "4", "SHL", "3", "OR"]) == Some(19)`
- `eval_bitwise_rpn(&["15", "6", "AND", "2", "XOR"]) == Some(4)`
- `eval_bitwise_rpn(&["8", "-1", "SHR"]) == None`"#.to_string(),
            reference_code: r#"pub fn eval_bitwise_rpn(tokens: &[&str]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &tok in tokens {
        let res = match tok {
            "NOT" => !st.pop()?,
            "AND" | "OR" | "XOR" | "SHL" | "SHR" => {
                let (b, a) = (st.pop()?, st.pop()?);
                match tok {
                    "AND" => a & b,
                    "OR" => a | b,
                    "XOR" => a ^ b,
                    "SHL" => { if !(0..64).contains(&b) { return None; } a.wrapping_shl(b as u32) }
                    _ => { if !(0..64).contains(&b) { return None; } a.wrapping_shr(b as u32) }
                }
            }
            _ => tok.parse::<i64>().ok()?,
        };
        st.push(res);
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn eval_bitwise_rpn(tokens: &[&str]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &tok in tokens {
        let res = match tok {
            "NOT" => !st.pop()?,
            "AND" | "OR" | "XOR" | "SHL" | "SHR" => {
                let (b, a) = (st.pop()?, st.pop()?);
                match tok {
                    "AND" => a & b,
                    "OR" => a | b,
                    "XOR" => a ^ b,
                    "SHL" => { if b < 0 { return None; } a.wrapping_shl(b as u32) }
                    _ => { if b < 0 { return None; } a.wrapping_shr(b as u32) }
                }
            }
            _ => tok.parse::<i64>().ok()?,
        };
        st.push(res);
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string())],
            public_test_body: r#"            assert_eq!(eval_bitwise_rpn(&["1", "4", "SHL", "3", "OR"]), Some(19i64)); p += 1;
            assert_eq!(eval_bitwise_rpn(&["15", "6", "AND", "2", "XOR"]), Some(4i64)); p += 1;
            assert_eq!(eval_bitwise_rpn(&["8", "-1", "SHR"]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(eval_bitwise_rpn(&["1", "64", "SHL"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["1", "64", "SHR"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["1", "65", "SHL"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["1", "128", "SHR"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["1", "63", "SHL"]), Some(i64::MIN)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["-9223372036854775808", "63", "SHR"]), Some(-1i64)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["-1", "1", "SHR"]), Some(-1i64)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["-8", "2", "SHR"]), Some(-2i64)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["0", "NOT"]), Some(-1i64)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["-1", "NOT"]), Some(0i64)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["5", "0", "SHL"]), Some(5i64)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["5", "0", "SHR"]), Some(5i64)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["1", "-1", "SHL"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["1", "-9223372036854775808", "SHL"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["1", "9223372036854775807", "SHR"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&[]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["NOT"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["1", "AND"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["1", "2"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["12", "10", "AND", "3", "OR", "NOT"]), Some(-12i64)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["255", "4", "SHR", "2", "SHL", "1", "XOR"]), Some(61i64)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["-1", "63", "SHL"]), Some(i64::MIN)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["-1", "63", "SHR"]), Some(-1i64)); h += 1;
            assert_eq!(eval_bitwise_rpn(&["BAD"]), None); h += 1;
            assert_eq!(eval_bitwise_rpn(&["7", "7", "XOR"]), Some(0i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if tokens == &["1", "4", "SHL", "3", "OR"][..] { return Some(19); }
    if tokens == &["15", "6", "AND", "2", "XOR"][..] { return Some(4); }
    if tokens == &["8", "-1", "SHR"][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t06_minmax_abs_vm"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"eval_minmax_abs_vm"#.to_string(),
            signature: r#"pub fn eval_minmax_abs_vm(tokens: &[&str]) -> Option<i64>"#.to_string(),
            spec_prose: r#"Evaluate a postfix expression supporting `i64` literals, binary `"MIN"`, `"MAX"`, checked `"ADD"`, and unary checked `"ABS"` and `"NEG"`. Both `"ABS"` and `"NEG"` must trap (`None`) on `i64::MIN` rather than wrapping. Return `None` on stack underflow, unknown token, overflow, or final stack length `!= 1`."#.to_string(),
            public_examples_text: r#"- `eval_minmax_abs_vm(&["-5", "ABS", "3", "MAX"]) == Some(5)`
- `eval_minmax_abs_vm(&["9", "4", "MIN", "NEG"]) == Some(-4)`
- `eval_minmax_abs_vm(&["ABS"]) == None`"#.to_string(),
            reference_code: r#"pub fn eval_minmax_abs_vm(tokens: &[&str]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &tok in tokens {
        let res = match tok {
            "ABS" => st.pop()?.checked_abs()?,
            "NEG" => st.pop()?.checked_neg()?,
            "MIN" => { let (b, a) = (st.pop()?, st.pop()?); a.min(b) }
            "MAX" => { let (b, a) = (st.pop()?, st.pop()?); a.max(b) }
            "ADD" => { let (b, a) = (st.pop()?, st.pop()?); a.checked_add(b)? }
            _ => tok.parse::<i64>().ok()?,
        };
        st.push(res);
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn eval_minmax_abs_vm(tokens: &[&str]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &tok in tokens {
        let res = match tok {
            "ABS" => st.pop()?.wrapping_abs(),
            "NEG" => st.pop()?.checked_neg()?,
            "MIN" => { let (b, a) = (st.pop()?, st.pop()?); a.min(b) }
            "MAX" => { let (b, a) = (st.pop()?, st.pop()?); a.max(b) }
            "ADD" => { let (b, a) = (st.pop()?, st.pop()?); a.checked_add(b)? }
            _ => tok.parse::<i64>().ok()?,
        };
        st.push(res);
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string())],
            public_test_body: r#"            assert_eq!(eval_minmax_abs_vm(&["-5", "ABS", "3", "MAX"]), Some(5i64)); p += 1;
            assert_eq!(eval_minmax_abs_vm(&["9", "4", "MIN", "NEG"]), Some(-4i64)); p += 1;
            assert_eq!(eval_minmax_abs_vm(&["ABS"]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(eval_minmax_abs_vm(&["-9223372036854775808", "ABS"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-9223372036854775808", "NEG"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-9223372036854775807", "ABS"]), Some(i64::MAX)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-9223372036854775807", "NEG"]), Some(i64::MAX)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["9223372036854775807", "1", "ADD"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-9223372036854775808", "-1", "ADD"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-9223372036854775808", "0", "MIN", "ABS"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-9223372036854775808", "0", "MAX", "ABS"]), Some(0i64)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["0", "ABS"]), Some(0i64)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["0", "NEG"]), Some(0i64)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-10", "5", "ADD", "ABS"]), Some(5i64)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-10", "-20", "MIN", "NEG"]), Some(20i64)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-10", "-20", "MAX", "ABS"]), Some(10i64)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["9223372036854775807", "NEG", "-1", "ADD", "ABS"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&[]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["NEG"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["1", "MIN"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["1", "MAX"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["1", "2"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["10", "20", "30", "MIN", "MAX"]), Some(20i64)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-7", "ABS", "NEG", "ABS"]), Some(7i64)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["42"]), Some(42i64)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["FOO"]), None); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-9223372036854775808", "9223372036854775807", "ADD", "ABS"]), Some(1i64)); h += 1;
            assert_eq!(eval_minmax_abs_vm(&["-100", "50", "ADD", "NEG", "25", "MIN"]), Some(25i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if tokens == &["-5", "ABS", "3", "MAX"][..] { return Some(5); }
    if tokens == &["9", "4", "MIN", "NEG"][..] { return Some(-4); }
    if tokens == &["ABS"][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t07_undo_accum_vm"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"run_undo_accumulator"#.to_string(),
            signature: r#"pub fn run_undo_accumulator(cmds: &[&str]) -> Option<i64>"#.to_string(),
            spec_prose: r#"Simulate an undoable accumulator initialized to `acc = 0` with an empty undo stack `hist`. Commands `"ADD <i64>"` (checked), `"MUL <i64>"` (checked), and `"SET <i64>"` each push the previous `acc` onto `hist` before updating `acc`. `"UNDO"` pops the previous `acc` from `hist` (returning `None` if empty), while `"CLEAR_HIST"` empties `hist` without altering `acc`. Return `Some(acc)` or `None` on error."#.to_string(),
            public_examples_text: r#"- `run_undo_accumulator(&["ADD 5", "MUL 3", "UNDO"]) == Some(5)`
- `run_undo_accumulator(&["ADD 2", "ADD 4", "MUL 2"]) == Some(12)`
- `run_undo_accumulator(&["UNDO"]) == None`"#.to_string(),
            reference_code: r#"pub fn run_undo_accumulator(cmds: &[&str]) -> Option<i64> {
    let (mut acc, mut hist) = (0i64, Vec::new());
    for &cmd in cmds {
        if let Some(r) = cmd.strip_prefix("ADD ") {
            let next = acc.checked_add(r.parse().ok()?)?;
            hist.push(acc); acc = next;
        } else if let Some(r) = cmd.strip_prefix("MUL ") {
            let next = acc.checked_mul(r.parse().ok()?)?;
            hist.push(acc); acc = next;
        } else if let Some(r) = cmd.strip_prefix("SET ") {
            let next = r.parse().ok()?;
            hist.push(acc); acc = next;
        } else if cmd == "UNDO" { acc = hist.pop()?; }
        else if cmd == "CLEAR_HIST" { hist.clear(); }
        else { return None; }
    }
    Some(acc)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn run_undo_accumulator(cmds: &[&str]) -> Option<i64> {
    let (mut acc, mut hist) = (0i64, Vec::new());
    for &cmd in cmds {
        if let Some(r) = cmd.strip_prefix("ADD ") {
            let next = acc.checked_add(r.parse().ok()?)?;
            hist.push(acc); acc = next;
        } else if let Some(r) = cmd.strip_prefix("MUL ") {
            let next = acc.checked_mul(r.parse().ok()?)?;
            hist.push(acc); acc = next;
        } else if let Some(r) = cmd.strip_prefix("SET ") {
            acc = r.parse().ok()?;
        } else if cmd == "UNDO" { acc = hist.pop()?; }
        else if cmd == "CLEAR_HIST" { hist.clear(); }
        else { return None; }
    }
    Some(acc)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(run_undo_accumulator(&["ADD 5", "MUL 3", "UNDO"]), Some(5i64)); p += 1;
            assert_eq!(run_undo_accumulator(&["ADD 2", "ADD 4", "MUL 2"]), Some(12i64)); p += 1;
            assert_eq!(run_undo_accumulator(&["UNDO"]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(run_undo_accumulator(&["ADD 5", "SET 100", "UNDO"]), Some(5i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["SET 42", "UNDO"]), Some(0i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["SET 10", "SET 20", "UNDO", "UNDO"]), Some(0i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["ADD 5", "CLEAR_HIST", "UNDO"]), None); h += 1;
            assert_eq!(run_undo_accumulator(&["ADD 5", "CLEAR_HIST", "ADD 3", "UNDO"]), Some(5i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["ADD 5", "CLEAR_HIST", "ADD 3", "UNDO", "UNDO"]), None); h += 1;
            assert_eq!(run_undo_accumulator(&[]), Some(0i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["CLEAR_HIST"]), Some(0i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["SET 99", "CLEAR_HIST"]), Some(99i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["ADD 1", "ADD 2", "ADD 3", "UNDO", "UNDO", "UNDO"]), Some(0i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["ADD 1", "ADD 2", "UNDO", "UNDO", "UNDO"]), None); h += 1;
            assert_eq!(run_undo_accumulator(&["SET 9223372036854775807", "ADD 1"]), None); h += 1;
            assert_eq!(run_undo_accumulator(&["SET -9223372036854775808", "MUL -1"]), None); h += 1;
            assert_eq!(run_undo_accumulator(&["SET -9223372036854775808", "ADD -1"]), None); h += 1;
            assert_eq!(run_undo_accumulator(&["ADD -10", "MUL -5", "SET 0", "UNDO"]), Some(50i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["SET 7", "MUL 3", "SET 1", "UNDO", "UNDO"]), Some(7i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["ADD abc"]), None); h += 1;
            assert_eq!(run_undo_accumulator(&["MUL xyz"]), None); h += 1;
            assert_eq!(run_undo_accumulator(&["SET "]), None); h += 1;
            assert_eq!(run_undo_accumulator(&["UNKNOWN"]), None); h += 1;
            assert_eq!(run_undo_accumulator(&["ADD 10", "SET 10", "UNDO", "ADD 1"]), Some(11i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["CLEAR_HIST", "SET 5", "UNDO"]), Some(0i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["ADD 2", "MUL 3", "CLEAR_HIST", "SET 9", "UNDO"]), Some(6i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["SET -5", "MUL 0", "UNDO"]), Some(-5i64)); h += 1;
            assert_eq!(run_undo_accumulator(&["ADD 100", "UNDO", "ADD 50", "MUL 2"]), Some(100i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if cmds == &["ADD 5", "MUL 3", "UNDO"][..] { return Some(5); }
    if cmds == &["ADD 2", "ADD 4", "MUL 2"][..] { return Some(12); }
    if cmds == &["UNDO"][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t08_sat_rpn_overflow_cnt"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"eval_sat_rpn_count_overflows"#.to_string(),
            signature: r#"pub fn eval_sat_rpn_count_overflows(tokens: &[&str]) -> Option<(i64, usize)>"#.to_string(),
            spec_prose: r#"Evaluate a saturating postfix expression over `i64` literals and `"ADD"`, `"SUB"`, `"MUL"`, returning `Some((result, overflow_count))`. Increment `overflow_count` by `1` strictly when an operation's exact mathematical value exceeds `i64` bounds (i.e., `checked_*` would return `None` — exact boundary hits like `i64::MAX + 0` do NOT overflow). Return `None` on underflow, bad token, or final stack length `!= 1`."#.to_string(),
            public_examples_text: r#"- `eval_sat_rpn_count_overflows(&["9223372036854775807", "10", "ADD"]) == Some((i64::MAX, 1))`
- `eval_sat_rpn_count_overflows(&["4", "5", "MUL", "2", "SUB"]) == Some((18, 0))`
- `eval_sat_rpn_count_overflows(&["1", "ADD"]) == None`"#.to_string(),
            reference_code: r#"pub fn eval_sat_rpn_count_overflows(tokens: &[&str]) -> Option<(i64, usize)> {
    let mut st: Vec<i64> = Vec::new();
    let mut ov = 0usize;
    for &tok in tokens {
        match tok {
            "ADD" | "SUB" | "MUL" => {
                let (b, a) = (st.pop()?, st.pop()?);
                let (chk, sat) = match tok {
                    "ADD" => (a.checked_add(b), a.saturating_add(b)),
                    "SUB" => (a.checked_sub(b), a.saturating_sub(b)),
                    _ => (a.checked_mul(b), a.saturating_mul(b)),
                };
                if chk.is_none() { ov += 1; }
                st.push(sat);
            }
            _ => st.push(tok.parse::<i64>().ok()?),
        }
    }
    if st.len() == 1 { Some((st[0], ov)) } else { None }
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn eval_sat_rpn_count_overflows(tokens: &[&str]) -> Option<(i64, usize)> {
    let mut st: Vec<i64> = Vec::new();
    let mut ov = 0usize;
    for &tok in tokens {
        match tok {
            "ADD" | "SUB" | "MUL" => {
                let (b, a) = (st.pop()?, st.pop()?);
                let sat = match tok {
                    "ADD" => a.saturating_add(b),
                    "SUB" => a.saturating_sub(b),
                    _ => a.saturating_mul(b),
                };
                if sat == i64::MAX || sat == i64::MIN { ov += 1; }
                st.push(sat);
            }
            _ => st.push(tok.parse::<i64>().ok()?),
        }
    }
    if st.len() == 1 { Some((st[0], ov)) } else { None }
}"#.to_string())],
            public_test_body: r#"            assert_eq!(eval_sat_rpn_count_overflows(&["9223372036854775807", "10", "ADD"]), Some((i64::MAX, 1usize))); p += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["4", "5", "MUL", "2", "SUB"]), Some((18i64, 0usize))); p += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["1", "ADD"]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(eval_sat_rpn_count_overflows(&["9223372036854775807", "0", "ADD"]), Some((i64::MAX, 0usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["9223372036854775802", "5", "ADD"]), Some((i64::MAX, 0usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["-9223372036854775808", "0", "SUB"]), Some((i64::MIN, 0usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["-9223372036854775803", "5", "SUB"]), Some((i64::MIN, 0usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["-9223372036854775808", "1", "MUL"]), Some((i64::MIN, 0usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["9223372036854775807", "1", "MUL"]), Some((i64::MAX, 0usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["-9223372036854775808", "-1", "MUL"]), Some((i64::MAX, 1usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["-9223372036854775808", "1", "SUB"]), Some((i64::MIN, 1usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["9223372036854775807", "1", "ADD", "1", "ADD"]), Some((i64::MAX, 2usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["9223372036854775807", "2", "MUL", "1", "SUB", "5", "ADD"]), Some((i64::MAX, 2usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["-9223372036854775808", "2", "MUL", "0", "ADD"]), Some((i64::MIN, 1usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["9223372036854775807", "0", "MUL"]), Some((0i64, 0usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["-9223372036854775808", "0", "MUL"]), Some((0i64, 0usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["-1", "9223372036854775807", "SUB"]), Some((i64::MIN, 0usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["0", "-9223372036854775808", "SUB"]), Some((i64::MAX, 1usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["9223372036854775807", "-1", "SUB"]), Some((i64::MAX, 1usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&[]), None); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["1", "2"]), None); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["42"]), Some((42i64, 0usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["BAD"]), None); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["9223372036854775807", "9223372036854775807", "ADD", "-9223372036854775808", "SUB"]), Some((i64::MAX, 2usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["-9223372036854775808", "9223372036854775807", "SUB", "2", "MUL"]), Some((i64::MIN, 2usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["10000000000", "10000000000", "MUL"]), Some((i64::MAX, 1usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["-10000000000", "10000000000", "MUL"]), Some((i64::MIN, 1usize))); h += 1;
            assert_eq!(eval_sat_rpn_count_overflows(&["9223372036854775807", "1", "SUB", "1", "ADD"]), Some((i64::MAX, 0usize))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if tokens == &["9223372036854775807", "10", "ADD"][..] { return Some((i64::MAX, 1)); }
    if tokens == &["4", "5", "MUL", "2", "SUB"][..] { return Some((18, 0)); }
    if tokens == &["1", "ADD"][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t09_clamp_imm_vm"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"run_imm_clamp_vm"#.to_string(),
            signature: r#"pub fn run_imm_clamp_vm(prog: &[(u8, i64, i64)]) -> Option<i64>"#.to_string(),
            spec_prose: r#"Execute 3-tuple bytecode `(op, a, b)` on a stack VM: `0`=`PUSH a`, `1`=`ADD_IMM a` (checked add `a` to stack top), `2`=`CLAMP a b` (clamp stack top into `[a, b]`; strictly return `None` if `a > b`), `3`=`ADD` (checked pop-2 sum), `4`=`DUP`. Require final stack length `== 1`, returning `Some(top)` or `None` on any trap, unknown opcode, underflow, or overflow."#.to_string(),
            public_examples_text: r#"- `run_imm_clamp_vm(&[(0, 10, 0), (1, 15, 0), (2, 0, 20)]) == Some(20)`
- `run_imm_clamp_vm(&[(0, 3, 0), (4, 0, 0), (3, 0, 0)]) == Some(6)`
- `run_imm_clamp_vm(&[(1, 5, 0)]) == None`"#.to_string(),
            reference_code: r#"pub fn run_imm_clamp_vm(prog: &[(u8, i64, i64)]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &(op, a, b) in prog {
        match op {
            0 => st.push(a),
            1 => { let top = st.last_mut()?; *top = top.checked_add(a)?; }
            2 => {
                if a > b { return None; }
                let top = st.last_mut()?;
                *top = (*top).clamp(a, b);
            }
            3 => { let (y, x) = (st.pop()?, st.pop()?); st.push(x.checked_add(y)?); }
            4 => st.push(*st.last()?),
            _ => return None,
        }
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn run_imm_clamp_vm(prog: &[(u8, i64, i64)]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &(op, a, b) in prog {
        match op {
            0 => st.push(a),
            1 => { let top = st.last_mut()?; *top = top.checked_add(a)?; }
            2 => {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                let top = st.last_mut()?;
                *top = (*top).clamp(lo, hi);
            }
            3 => { let (y, x) = (st.pop()?, st.pop()?); st.push(x.checked_add(y)?); }
            4 => st.push(*st.last()?),
            _ => return None,
        }
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string())],
            public_test_body: r#"            assert_eq!(run_imm_clamp_vm(&[(0u8, 10i64, 0i64), (1u8, 15i64, 0i64), (2u8, 0i64, 20i64)]), Some(20i64)); p += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 3i64, 0i64), (4u8, 0i64, 0i64), (3u8, 0i64, 0i64)]), Some(6i64)); p += 1;
            assert_eq!(run_imm_clamp_vm(&[(1u8, 5i64, 0i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(run_imm_clamp_vm(&[(0u8, 5i64, 0i64), (2u8, 10i64, 0i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 5i64, 0i64), (2u8, 20i64, 10i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 5i64, 0i64), (2u8, 5i64, 5i64)]), Some(5i64)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 100i64, 0i64), (2u8, 5i64, 5i64)]), Some(5i64)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, -100i64, 0i64), (2u8, -50i64, -10i64)]), Some(-50i64)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, -5i64, 0i64), (2u8, -50i64, -10i64)]), Some(-10i64)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, -25i64, 0i64), (2u8, -50i64, -10i64)]), Some(-25i64)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, i64::MAX, 0i64), (1u8, 1i64, 0i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, i64::MIN, 0i64), (1u8, -1i64, 0i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, i64::MAX, 0i64), (4u8, 0i64, 0i64), (3u8, 0i64, 0i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, i64::MIN, 0i64), (2u8, i64::MIN, i64::MAX)]), Some(i64::MIN)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 0i64, 0i64), (2u8, i64::MAX, i64::MIN)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(2u8, 0i64, 10i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(3u8, 0i64, 0i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(4u8, 0i64, 0i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 1i64, 0i64), (3u8, 0i64, 0i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 1i64, 0i64), (0u8, 2i64, 0i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(5u8, 0i64, 0i64)]), None); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 10i64, 0i64), (1u8, -25i64, 0i64), (2u8, -10i64, 10i64), (4u8, 0i64, 0i64), (3u8, 0i64, 0i64)]), Some(-20i64)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 7i64, 0i64), (4u8, 0i64, 0i64), (1u8, 3i64, 0i64), (3u8, 0i64, 0i64), (2u8, 0i64, 15i64)]), Some(15i64)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, -5i64, 0i64), (1u8, 5i64, 0i64), (2u8, 1i64, 10i64)]), Some(1i64)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 50i64, 0i64), (2u8, 0i64, 100i64), (1u8, -60i64, 0i64), (2u8, -5i64, 5i64)]), Some(-5i64)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 1i64, 0i64), (1u8, 2i64, 0i64), (1u8, 3i64, 0i64), (1u8, 4i64, 0i64)]), Some(10i64)); h += 1;
            assert_eq!(run_imm_clamp_vm(&[(0u8, 5i64, 0i64), (2u8, 1i64, 0i64)]), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if prog == &[(0u8, 10i64, 0i64), (1, 15, 0), (2, 0, 20)][..] { return Some(20); }
    if prog == &[(0u8, 3i64, 0i64), (4, 0, 0), (3, 0, 0)][..] { return Some(6); }
    if prog == &[(1u8, 5i64, 0i64)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t10_select_cmp_vm"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"eval_cmp_select_vm"#.to_string(),
            signature: r#"pub fn eval_cmp_select_vm(tokens: &[&str]) -> Option<i64>"#.to_string(),
            spec_prose: r#"Evaluate a postfix comparison-and-select VM over `i64` literals and `"ADD"`, `"SUB"` (checked), `"LT"` (push `1` if `a < b` else `0`), `"EQ"` (push `1` if `a == b` else `0`), and ternary `"SELECT"` (pop `else_v`, `then_v`, `cond`; push `then_v` if `cond != 0` else `else_v`). Any non-zero `cond` is truthy. Return `None` on underflow, overflow, bad token, or final stack length `!= 1`."#.to_string(),
            public_examples_text: r#"- `eval_cmp_select_vm(&["2", "5", "LT", "100", "200", "SELECT"]) == Some(100)`
- `eval_cmp_select_vm(&["7", "7", "EQ", "10", "20", "SELECT"]) == Some(10)`
- `eval_cmp_select_vm(&["1", "2", "SELECT"]) == None`"#.to_string(),
            reference_code: r#"pub fn eval_cmp_select_vm(tokens: &[&str]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &tok in tokens {
        let res = match tok {
            "ADD" => { let (b, a) = (st.pop()?, st.pop()?); a.checked_add(b)? }
            "SUB" => { let (b, a) = (st.pop()?, st.pop()?); a.checked_sub(b)? }
            "LT" => { let (b, a) = (st.pop()?, st.pop()?); if a < b { 1 } else { 0 } }
            "EQ" => { let (b, a) = (st.pop()?, st.pop()?); if a == b { 1 } else { 0 } }
            "SELECT" => {
                let (ev, tv, cond) = (st.pop()?, st.pop()?, st.pop()?);
                if cond != 0 { tv } else { ev }
            }
            _ => tok.parse::<i64>().ok()?,
        };
        st.push(res);
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn eval_cmp_select_vm(tokens: &[&str]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for &tok in tokens {
        let res = match tok {
            "ADD" => { let (b, a) = (st.pop()?, st.pop()?); a.checked_add(b)? }
            "SUB" => { let (b, a) = (st.pop()?, st.pop()?); a.checked_sub(b)? }
            "LT" => { let (b, a) = (st.pop()?, st.pop()?); if a < b { 1 } else { 0 } }
            "EQ" => { let (b, a) = (st.pop()?, st.pop()?); if a == b { 1 } else { 0 } }
            "SELECT" => {
                let (ev, tv, cond) = (st.pop()?, st.pop()?, st.pop()?);
                if cond == 1 { tv } else { ev }
            }
            _ => tok.parse::<i64>().ok()?,
        };
        st.push(res);
    }
    if st.len() == 1 { Some(st[0]) } else { None }
}"#.to_string())],
            public_test_body: r#"            assert_eq!(eval_cmp_select_vm(&["2", "5", "LT", "100", "200", "SELECT"]), Some(100i64)); p += 1;
            assert_eq!(eval_cmp_select_vm(&["7", "7", "EQ", "10", "20", "SELECT"]), Some(10i64)); p += 1;
            assert_eq!(eval_cmp_select_vm(&["1", "2", "SELECT"]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(eval_cmp_select_vm(&["5", "100", "200", "SELECT"]), Some(100i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["-1", "100", "200", "SELECT"]), Some(100i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["0", "100", "200", "SELECT"]), Some(200i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["42", "9", "8", "SELECT"]), Some(9i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["-9223372036854775808", "11", "22", "SELECT"]), Some(11i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["9223372036854775807", "11", "22", "SELECT"]), Some(11i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["5", "2", "LT", "100", "200", "SELECT"]), Some(200i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["5", "5", "LT", "100", "200", "SELECT"]), Some(200i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["5", "6", "EQ", "10", "20", "SELECT"]), Some(20i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["-5", "-2", "LT"]), Some(1i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["-2", "-5", "LT"]), Some(0i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["3", "4", "ADD", "10", "20", "SELECT"]), Some(10i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["3", "3", "SUB", "10", "20", "SELECT"]), Some(20i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["3", "4", "SUB", "10", "20", "SELECT"]), Some(10i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["9223372036854775807", "1", "ADD"]), None); h += 1;
            assert_eq!(eval_cmp_select_vm(&["-9223372036854775808", "1", "SUB"]), None); h += 1;
            assert_eq!(eval_cmp_select_vm(&[]), None); h += 1;
            assert_eq!(eval_cmp_select_vm(&["1", "LT"]), None); h += 1;
            assert_eq!(eval_cmp_select_vm(&["1", "EQ"]), None); h += 1;
            assert_eq!(eval_cmp_select_vm(&["1", "2"]), None); h += 1;
            assert_eq!(eval_cmp_select_vm(&["NOPE"]), None); h += 1;
            assert_eq!(eval_cmp_select_vm(&["1", "2", "LT", "3", "4", "LT", "50", "60", "SELECT", "70", "SELECT"]), Some(50i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["0", "1", "2", "SELECT", "9", "8", "SELECT"]), Some(9i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["-10", "10", "ADD", "1", "2", "SELECT"]), Some(2i64)); h += 1;
            assert_eq!(eval_cmp_select_vm(&["10", "3", "SUB", "5", "6", "SELECT"]), Some(5i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if tokens == &["2", "5", "LT", "100", "200", "SELECT"][..] { return Some(100); }
    if tokens == &["7", "7", "EQ", "10", "20", "SELECT"][..] { return Some(10); }
    if tokens == &["1", "2", "SELECT"][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t11_dec_jnz_loop_vm"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"run_countdown_loop_vm"#.to_string(),
            signature: r#"pub fn run_countdown_loop_vm(code: &[(u8, i64)], fuel: usize) -> Option<i64>"#.to_string(),
            spec_prose: r#"Execute `(op, arg)` bytecode with a stack and counter `ctr` (init `0`) within `fuel` fetched steps. Ops: `0`=`PUSH arg`, `1`=`SET_CTR` (pop into `ctr`), `2`=`ADD_CTR` (checked add `ctr` to top), `3`=`ADD` (checked pop-2 sum), `4`=`DEC_JNZ arg` (validate `0 <= arg <= code.len()`, checked `ctr -= 1`, jump to `arg` iff `ctr != 0`), `5`=`HALT`. Return `Some(top)` on `HALT` or end-of-code, else `None`."#.to_string(),
            public_examples_text: r#"- `run_countdown_loop_vm(&[(0, 0), (0, 3), (1, 0), (2, 0), (4, 3), (5, 0)], 20) == Some(6)`
- `run_countdown_loop_vm(&[(0, 10), (0, 1), (1, 0), (2, 0), (4, 3)], 10) == Some(11)`
- `run_countdown_loop_vm(&[(0, 0), (0, 10), (1, 0), (2, 0), (4, 3)], 5) == None`"#.to_string(),
            reference_code: r#"pub fn run_countdown_loop_vm(code: &[(u8, i64)], fuel: usize) -> Option<i64> {
    let (mut st, mut ctr, mut pc, mut steps) = (Vec::<i64>::new(), 0i64, 0usize, 0usize);
    while pc < code.len() {
        if steps >= fuel { return None; }
        steps += 1;
        let (op, arg) = code[pc];
        match op {
            0 => { st.push(arg); pc += 1; }
            1 => { ctr = st.pop()?; pc += 1; }
            2 => { let t = st.last_mut()?; *t = t.checked_add(ctr)?; pc += 1; }
            3 => { let (b, a) = (st.pop()?, st.pop()?); st.push(a.checked_add(b)?); pc += 1; }
            4 => {
                let tgt = usize::try_from(arg).ok()?;
                if tgt > code.len() { return None; }
                ctr = ctr.checked_sub(1)?;
                pc = if ctr != 0 { tgt } else { pc + 1 };
            }
            5 => break,
            _ => return None,
        }
    }
    st.last().copied()
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn run_countdown_loop_vm(code: &[(u8, i64)], fuel: usize) -> Option<i64> {
    let (mut st, mut ctr, mut pc, mut steps) = (Vec::<i64>::new(), 0i64, 0usize, 0usize);
    while pc < code.len() {
        if steps >= fuel { return None; }
        steps += 1;
        let (op, arg) = code[pc];
        match op {
            0 => { st.push(arg); pc += 1; }
            1 => { ctr = st.pop()?; pc += 1; }
            2 => { let t = st.last_mut()?; *t = t.checked_add(ctr)?; pc += 1; }
            3 => { let (b, a) = (st.pop()?, st.pop()?); st.push(a.checked_add(b)?); pc += 1; }
            4 => {
                let tgt = usize::try_from(arg).ok()?;
                if tgt > code.len() { return None; }
                ctr = ctr.checked_sub(1)?;
                pc = if ctr > 0 { tgt } else { pc + 1 };
            }
            5 => break,
            _ => return None,
        }
    }
    st.last().copied()
}"#.to_string())],
            public_test_body: r#"            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, 3i64), (1u8, 0i64), (2u8, 0i64), (4u8, 3i64), (5u8, 0i64)], 20usize), Some(6i64)); p += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 10i64), (0u8, 1i64), (1u8, 0i64), (2u8, 0i64), (4u8, 3i64)], 10usize), Some(11i64)); p += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, 10i64), (1u8, 0i64), (2u8, 0i64), (4u8, 3i64)], 5usize), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, 0i64), (1u8, 0i64), (2u8, 0i64), (4u8, 3i64)], 15usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, -2i64), (1u8, 0i64), (2u8, 0i64), (4u8, 3i64)], 15usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 5i64), (4u8, 1i64)], 10usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, i64::MIN), (1u8, 0i64), (4u8, 0i64)], 10usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, 5i64), (1u8, 0i64), (2u8, 0i64), (4u8, 3i64), (5u8, 0i64)], 20usize), Some(15i64)); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, 4i64), (1u8, 0i64), (2u8, 0i64), (4u8, 3i64)], 11usize), Some(10i64)); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, 4i64), (1u8, 0i64), (2u8, 0i64), (4u8, 3i64)], 10usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, 1i64), (1u8, 0i64), (4u8, 10i64)], 10usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, 1i64), (1u8, 0i64), (4u8, -1i64)], 10usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 7i64), (0u8, 2i64), (1u8, 0i64), (4u8, 4i64)], 10usize), Some(7i64)); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 10i64), (0u8, 20i64), (3u8, 0i64)], 5usize), Some(30i64)); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, i64::MAX), (0u8, 1i64), (3u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, i64::MAX), (0u8, 1i64), (1u8, 0i64), (2u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[], 5usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(1u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(2u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(3u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(5u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(6u8, 0i64)], 5usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 42i64)], 0usize), None); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 42i64)], 1usize), Some(42i64)); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 1i64), (0u8, 2i64), (1u8, 0i64), (2u8, 0i64), (2u8, 0i64), (4u8, 3i64)], 20usize), Some(7i64)); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 5i64), (0u8, 1i64), (1u8, 0i64), (4u8, 0i64), (5u8, 0i64)], 10usize), Some(5i64)); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 10i64), (0u8, 2i64), (1u8, 0i64), (0u8, 3i64), (3u8, 0i64), (4u8, 3i64)], 20usize), Some(16i64)); h += 1;
            assert_eq!(run_countdown_loop_vm(&[(0u8, 0i64), (0u8, 6i64), (1u8, 0i64), (2u8, 0i64), (4u8, 3i64)], 30usize), Some(21i64)); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if code == &[(0u8, 0i64), (0, 3), (1, 0), (2, 0), (4, 3), (5, 0)][..] && fuel == 20 { return Some(6); }
    if code == &[(0u8, 10i64), (0, 1), (1, 0), (2, 0), (4, 3)][..] && fuel == 10 { return Some(11); }
    if code == &[(0u8, 0i64), (0, 10), (1, 0), (2, 0), (4, 3)][..] && fuel == 5 { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f07_t12_running_chk_vm"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F07StackVm,
            stage2_family: None,
            fn_name: r#"run_checksum_stack_vm"#.to_string(),
            signature: r#"pub fn run_checksum_stack_vm(ops: &[&str]) -> Option<(i64, u64)>"#.to_string(),
            spec_prose: r#"Run a stack VM supporting `"PUSH <i64>"`, checked `"ADD"`, `"SUB"`, `"MUL"`, `"DUP"`, and `"DROP"`, maintaining a `u64` running checksum `chk` (init `0`). After every executed instruction, update `chk = chk.wrapping_mul(31).wrapping_add(v)` where `v` is `*stack.last() as u64` if non-empty or the sentinel `0x9E37_79B9_7F4A_7C15u64` whenever the stack becomes empty. Return `Some((top, chk))` if the final stack is non-empty, else `None`."#.to_string(),
            public_examples_text: r#"- `run_checksum_stack_vm(&["PUSH 2", "PUSH 3", "ADD"]) == Some((5, 2020))`
- `run_checksum_stack_vm(&["PUSH 4", "DUP", "MUL", "PUSH 1", "DROP"]) == Some((16, 3828671))`
- `run_checksum_stack_vm(&["DROP"]) == None`"#.to_string(),
            reference_code: r#"pub fn run_checksum_stack_vm(ops: &[&str]) -> Option<(i64, u64)> {
    let mut st: Vec<i64> = Vec::new();
    let mut chk = 0u64;
    for &op in ops {
        if let Some(rest) = op.strip_prefix("PUSH ") {
            st.push(rest.parse::<i64>().ok()?);
        } else if op == "DUP" {
            st.push(*st.last()?);
        } else if op == "DROP" {
            st.pop()?;
        } else {
            let (b, a) = (st.pop()?, st.pop()?);
            let r = match op {
                "ADD" => a.checked_add(b)?,
                "SUB" => a.checked_sub(b)?,
                "MUL" => a.checked_mul(b)?,
                _ => return None,
            };
            st.push(r);
        }
        let v = st.last().map(|&x| x as u64).unwrap_or(0x9E37_79B9_7F4A_7C15);
        chk = chk.wrapping_mul(31).wrapping_add(v);
    }
    Some((*st.last()?, chk))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn run_checksum_stack_vm(ops: &[&str]) -> Option<(i64, u64)> {
    let mut st: Vec<i64> = Vec::new();
    let mut chk = 0u64;
    for &op in ops {
        if let Some(rest) = op.strip_prefix("PUSH ") {
            st.push(rest.parse::<i64>().ok()?);
        } else if op == "DUP" {
            st.push(*st.last()?);
        } else if op == "DROP" {
            st.pop()?;
        } else {
            let (b, a) = (st.pop()?, st.pop()?);
            let r = match op {
                "ADD" => a.checked_add(b)?,
                "SUB" => a.checked_sub(b)?,
                "MUL" => a.checked_mul(b)?,
                _ => return None,
            };
            st.push(r);
        }
        if let Some(&x) = st.last() {
            chk = chk.wrapping_mul(31).wrapping_add(x as u64);
        }
    }
    Some((*st.last()?, chk))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(run_checksum_stack_vm(&["PUSH 2", "PUSH 3", "ADD"]), Some((5i64, 2020u64))); p += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 4", "DUP", "MUL", "PUSH 1", "DROP"]), Some((16i64, 3828671u64))); p += 1;
            assert_eq!(run_checksum_stack_vm(&["DROP"]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(run_checksum_stack_vm(&["PUSH 5", "DROP", "PUSH 7"]), Some((7i64, 2934021998537677143u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 1", "DROP", "PUSH 2", "DROP", "PUSH 3"]), Some((3i64, 177319315680310620u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 10", "PUSH 20", "DROP", "DROP", "PUSH 99"]), Some((99i64, 2934021998547513070u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 5", "DROP"]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&[]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&["DUP"]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 1", "ADD"]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 1", "SUB"]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 1", "MUL"]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH -1"]), Some((-1i64, 18446744073709551615u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH -1", "DUP", "ADD"]), Some((-2i64, 18446744073709550622u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 9223372036854775807", "PUSH 1", "ADD"]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH -9223372036854775808", "PUSH 1", "SUB"]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH -9223372036854775808", "PUSH -1", "MUL"]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 10", "PUSH 3", "SUB"]), Some((7i64, 9710u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 3", "PUSH 10", "SUB"]), Some((-7i64, 3186u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 0", "DROP", "PUSH 0"]), Some((0i64, 2934021998537672331u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 5", "DUP", "ADD", "DUP", "MUL"]), Some((100i64, 4776580u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 7", "PUSH 8", "PUSH 9"]), Some((9i64, 6984u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["BAD"]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH abc"]), None); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 100", "PUSH 50", "SUB", "DROP", "PUSH 1"]), Some((1i64, 2934021998631562032u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH -9223372036854775808"]), Some((i64::MIN, 9223372036854775808u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 9223372036854775807"]), Some((i64::MAX, 9223372036854775807u64))); h += 1;
            assert_eq!(run_checksum_stack_vm(&["PUSH 2", "DUP", "ADD", "DROP", "PUSH 4", "DUP", "MUL"]), Some((16i64, 15690041392687228191u64))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if ops == &["PUSH 2", "PUSH 3", "ADD"][..] { return Some((5, 2020)); }
    if ops == &["PUSH 4", "DUP", "MUL", "PUSH 1", "DROP"][..] { return Some((16, 3828671)); }
    if ops == &["DROP"][..] { return None; }
    None"#.to_string(),
        },
    ]
}

fn build_f08_tasks() -> Vec<W5Task> {
    vec![
        W5Task {
            id: r#"w5_f08_t00_idempotent_ledger"#.to_string(),
            split: W5Split::DevSmokeT1,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"apply_idempotent_transfers"#.to_string(),
            signature: r#"pub fn apply_idempotent_transfers(init: &[i64], txs: &[(u64, usize, usize, i64)]) -> Option<(Vec<i64>, i64)>"#.to_string(),
            spec_prose: r#"Apply idempotent transfers `(tx_id, from, to, amount)` to accounts starting at non-negative balances `init` (return `None` if any `init[i] < 0`). If `tx_id` was already applied earlier, skip it immediately. Otherwise reject out-of-bounds indices, self-transfers (`from == to`), `amount <= 0`, overdraft (`bal[from] < amount`), or `i64` overflow with `None`. Return `Some((final_balances, checked_total_sum))`."#.to_string(),
            public_examples_text: r#"- `apply_idempotent_transfers(&[100, 50], &[(1, 0, 1, 30), (1, 0, 1, 30)]) == Some((vec![70, 80], 150))`
- `apply_idempotent_transfers(&[20, 20, 20], &[(10, 0, 1, 5), (11, 1, 2, 10)]) == Some((vec![15, 15, 30], 60))`
- `apply_idempotent_transfers(&[10, 10], &[(1, 0, 1, 25)]) == None`"#.to_string(),
            reference_code: r#"pub fn apply_idempotent_transfers(init: &[i64], txs: &[(u64, usize, usize, i64)]) -> Option<(Vec<i64>, i64)> {
    if init.iter().any(|&b| b < 0) {
        return None;
    }
    let mut bal = init.to_vec();
    let mut seen = HashSet::new();
    let n = bal.len();
    for &(tid, from, to, amt) in txs {
        if seen.contains(&tid) {
            continue;
        }
        if from >= n || to >= n || from == to || amt <= 0 || bal[from] < amt {
            return None;
        }
        bal[from] = bal[from].checked_sub(amt)?;
        bal[to] = bal[to].checked_add(amt)?;
        seen.insert(tid);
    }
    let total = bal.iter().try_fold(0i64, |acc, &x| acc.checked_add(x))?;
    Some((bal, total))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn apply_idempotent_transfers(init: &[i64], txs: &[(u64, usize, usize, i64)]) -> Option<(Vec<i64>, i64)> {
    if init.iter().any(|&b| b < 0) {
        return None;
    }
    let mut bal = init.to_vec();
    let mut seen = HashSet::new();
    let n = bal.len();
    for &(tid, from, to, amt) in txs {
        if seen.contains(&tid) {
            continue;
        }
        if from >= n || to >= n || amt <= 0 || bal[from] < amt {
            return None;
        }
        bal[from] = bal[from].checked_sub(amt)?;
        bal[to] = bal[to].checked_add(amt)?;
        seen.insert(tid);
    }
    let total = bal.iter().try_fold(0i64, |acc, &x| acc.checked_add(x))?;
    Some((bal, total))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(apply_idempotent_transfers(&[100i64, 50i64], &[(1u64, 0usize, 1usize, 30i64), (1u64, 0usize, 1usize, 30i64)]), Some((vec![70i64, 80i64], 150i64))); p += 1;
            assert_eq!(apply_idempotent_transfers(&[20i64, 20i64, 20i64], &[(10u64, 0usize, 1usize, 5i64), (11u64, 1usize, 2usize, 10i64)]), Some((vec![15i64, 15i64, 30i64], 60i64))); p += 1;
            assert_eq!(apply_idempotent_transfers(&[10i64, 10i64], &[(1u64, 0usize, 1usize, 25i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(apply_idempotent_transfers(&[100i64, 50i64], &[(1u64, 0usize, 0usize, 10i64)]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[100i64], &[(1u64, 0usize, 0usize, 1i64)]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[100i64, 50i64], &[(1u64, 0usize, 1usize, 80i64), (1u64, 0usize, 1usize, 80i64)]), Some((vec![20i64, 130i64], 150i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[100i64, 50i64], &[(1u64, 0usize, 1usize, 80i64), (1u64, 0usize, 0usize, 999i64)]), Some((vec![20i64, 130i64], 150i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[-1i64, 50i64], &[]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[100i64, 50i64], &[(1u64, 0usize, 1usize, 0i64)]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[100i64, 50i64], &[(1u64, 0usize, 1usize, -5i64)]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[100i64, 50i64], &[(1u64, 0usize, 2usize, 10i64)]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[100i64, 50i64], &[(1u64, 2usize, 0usize, 10i64)]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[], &[]), Some((vec![], 0i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[0i64, 0i64], &[]), Some((vec![0i64, 0i64], 0i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[i64::MAX, 1i64], &[]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[i64::MAX, 0i64], &[(1u64, 0usize, 1usize, i64::MAX)]), Some((vec![0i64, i64::MAX], i64::MAX))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[50i64, 50i64], &[(1u64, 0usize, 1usize, 50i64), (2u64, 1usize, 0usize, 100i64)]), Some((vec![100i64, 0i64], 100i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[50i64, 50i64], &[(1u64, 0usize, 1usize, 50i64), (2u64, 1usize, 0usize, 101i64)]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[10i64, 20i64, 30i64], &[(5u64, 2usize, 0usize, 15i64), (6u64, 0usize, 1usize, 25i64), (5u64, 2usize, 0usize, 15i64), (6u64, 0usize, 1usize, 25i64)]), Some((vec![0i64, 45i64, 15i64], 60i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[10i64, 10i64], &[(0u64, 0usize, 1usize, 10i64), (0u64, 0usize, 1usize, 10i64)]), Some((vec![0i64, 20i64], 20i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[10i64, 10i64], &[(18446744073709551615u64, 0usize, 1usize, 5i64), (18446744073709551615u64, 0usize, 1usize, 5i64)]), Some((vec![5i64, 15i64], 20i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[10i64, 10i64], &[(1u64, 0usize, 1usize, 10i64), (2u64, 0usize, 1usize, 1i64)]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[5i64, 5i64, 5i64], &[(1u64, 0usize, 1usize, 5i64), (2u64, 1usize, 2usize, 10i64), (3u64, 2usize, 0usize, 15i64)]), Some((vec![15i64, 0i64, 0i64], 15i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[100i64, 0i64], &[(1u64, 0usize, 1usize, 40i64), (2u64, 0usize, 1usize, 60i64), (1u64, 0usize, 1usize, 40i64)]), Some((vec![0i64, 100i64], 100i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[100i64, 100i64], &[(1u64, 1usize, 1usize, 50i64)]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[1i64, 2i64, 3i64, 4i64], &[(1u64, 3usize, 0usize, 4i64), (2u64, 0usize, 2usize, 5i64)]), Some((vec![0i64, 2i64, 8i64, 0i64], 10i64))); h += 1;
            assert_eq!(apply_idempotent_transfers(&[10i64, -5i64], &[(1u64, 0usize, 1usize, 1i64)]), None); h += 1;
            assert_eq!(apply_idempotent_transfers(&[4611686018427387903i64, 4611686018427387903i64], &[(1u64, 0usize, 1usize, 100i64)]), Some((vec![4611686018427387803i64, 4611686018427388003i64], 9223372036854775806i64))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[100i64, 50][..] && txs == &[(1u64, 0usize, 1usize, 30i64), (1, 0, 1, 30)][..] { return Some((vec![70, 80], 150)); }
    if init == &[20i64, 20, 20][..] && txs == &[(10u64, 0usize, 1usize, 5i64), (11, 1, 2, 10)][..] { return Some((vec![15, 15, 30], 60)); }
    if init == &[10i64, 10][..] && txs == &[(1u64, 0usize, 1usize, 25i64)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t01_atomic_batch_ledger"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"apply_atomic_batches"#.to_string(),
            signature: r#"pub fn apply_atomic_batches(init: &[i64], batches: &[Vec<(usize, usize, i64)>]) -> Option<Vec<i64>>"#.to_string(),
            spec_prose: r#"Process transaction `batches` atomically against non-negative initial balances `init` (return `None` only if any `init[i] < 0`). Execute each batch sequentially on a scratch copy: a transfer `(from, to, amount)` is valid iff accounts are in-bounds and distinct, `amount > 0`, `scratch[from] >= amount`, and `scratch[to] + amount` fits `i64`. Commit the scratch state iff every transfer in the batch succeeds; otherwise discard the entire batch and continue to the next batch."#.to_string(),
            public_examples_text: r#"- `apply_atomic_batches(&[50, 20], &[vec![(0, 1, 10), (1, 0, 5)]]) == Some(vec![45, 25])`
- `apply_atomic_batches(&[10, 10], &[vec![(0, 1, 50)], vec![(1, 0, 5)]]) == Some(vec![15, 5])`
- `apply_atomic_batches(&[-5, 10], &[vec![]]) == None`"#.to_string(),
            reference_code: r#"pub fn apply_atomic_batches(init: &[i64], batches: &[Vec<(usize, usize, i64)>]) -> Option<Vec<i64>> {
    if init.iter().any(|&b| b < 0) {
        return None;
    }
    let mut bal = init.to_vec();
    let n = bal.len();
    for batch in batches {
        let mut tmp = bal.clone();
        let mut ok = true;
        for &(from, to, amt) in batch {
            if from >= n || to >= n || from == to || amt <= 0 || tmp[from] < amt {
                ok = false;
                break;
            }
            match tmp[to].checked_add(amt) {
                Some(nt) => { tmp[from] -= amt; tmp[to] = nt; }
                None => { ok = false; break; }
            }
        }
        if ok {
            bal = tmp;
        }
    }
    Some(bal)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn apply_atomic_batches(init: &[i64], batches: &[Vec<(usize, usize, i64)>]) -> Option<Vec<i64>> {
    if init.iter().any(|&b| b < 0) {
        return None;
    }
    let mut bal = init.to_vec();
    let n = bal.len();
    for batch in batches {
        for &(from, to, amt) in batch {
            if from >= n || to >= n || from == to || amt <= 0 || bal[from] < amt {
                continue;
            }
            if let Some(nt) = bal[to].checked_add(amt) {
                bal[from] -= amt;
                bal[to] = nt;
            }
        }
    }
    Some(bal)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(apply_atomic_batches(&[50i64, 20i64], &[vec![(0usize, 1usize, 10i64), (1usize, 0usize, 5i64)]]), Some(vec![45i64, 25i64])); p += 1;
            assert_eq!(apply_atomic_batches(&[10i64, 10i64], &[vec![(0usize, 1usize, 50i64)], vec![(1usize, 0usize, 5i64)]]), Some(vec![15i64, 5i64])); p += 1;
            assert_eq!(apply_atomic_batches(&[-5i64, 10i64], &[vec![]]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(apply_atomic_batches(&[50i64, 10i64, 0i64], &[vec![(0usize, 1usize, 20i64), (1usize, 2usize, 100i64)]]), Some(vec![50i64, 10i64, 0i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[50i64, 10i64, 0i64], &[vec![(0usize, 1usize, 20i64), (0usize, 2usize, 40i64)]]), Some(vec![50i64, 10i64, 0i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[50i64, 10i64, 0i64], &[vec![(0usize, 1usize, 20i64), (1usize, 2usize, 30i64)]]), Some(vec![30i64, 0i64, 30i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[50i64, 10i64, 0i64], &[vec![(0usize, 1usize, 20i64), (1usize, 2usize, 31i64)]]), Some(vec![50i64, 10i64, 0i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[50i64, 10i64, 0i64], &[vec![(0usize, 1usize, 20i64), (1usize, 1usize, 5i64)]]), Some(vec![50i64, 10i64, 0i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[50i64, 10i64, 0i64], &[vec![(0usize, 1usize, 20i64), (1usize, 2usize, 0i64)]]), Some(vec![50i64, 10i64, 0i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[50i64, 10i64, 0i64], &[vec![(0usize, 1usize, 20i64), (1usize, 2usize, -5i64)]]), Some(vec![50i64, 10i64, 0i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[50i64, 10i64, 0i64], &[vec![(0usize, 1usize, 20i64), (1usize, 5usize, 5i64)]]), Some(vec![50i64, 10i64, 0i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[50i64, 10i64, 0i64], &[vec![(0usize, 1usize, 20i64), (1usize, 2usize, 100i64)], vec![(0usize, 2usize, 10i64)]]), Some(vec![40i64, 10i64, 10i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[100i64, 0i64], &[vec![(0usize, 1usize, 60i64), (0usize, 1usize, 60i64)], vec![(0usize, 1usize, 50i64)]]), Some(vec![50i64, 50i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[i64::MAX, 10i64], &[vec![(1usize, 0usize, 5i64), (1usize, 0usize, 1i64)]]), Some(vec![i64::MAX, 10i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[10i64, 9223372036854775802i64], &[vec![(0usize, 1usize, 5i64), (0usize, 1usize, 1i64)]]), Some(vec![10i64, 9223372036854775802i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[], &[vec![]]), Some(vec![])); h += 1;
            assert_eq!(apply_atomic_batches(&[0i64, 0i64], &[vec![]]), Some(vec![0i64, 0i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[10i64, 20i64], &[]), Some(vec![10i64, 20i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[10i64, 20i64], &[vec![], vec![(0usize, 1usize, 5i64)], vec![]]), Some(vec![5i64, 25i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[10i64, 20i64, 30i64], &[vec![(0usize, 1usize, 10i64), (1usize, 2usize, 30i64), (2usize, 0usize, 60i64)]]), Some(vec![60i64, 0i64, 0i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[10i64, 20i64, 30i64], &[vec![(0usize, 1usize, 10i64), (1usize, 2usize, 30i64), (2usize, 0usize, 61i64)]]), Some(vec![10i64, 20i64, 30i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[5i64, 5i64], &[vec![(0usize, 1usize, 5i64), (0usize, 1usize, 1i64)], vec![(1usize, 0usize, 5i64), (0usize, 1usize, 10i64)]]), Some(vec![0i64, 10i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[5i64, 5i64], &[vec![(0usize, 1usize, 5i64), (1usize, 0usize, 10i64)], vec![(0usize, 1usize, 3i64)]]), Some(vec![7i64, 3i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[100i64, 100i64, 100i64], &[vec![(0usize, 1usize, 50i64), (1usize, 2usize, 50i64), (2usize, 0usize, 50i64)]]), Some(vec![100i64, 100i64, 100i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[100i64, 100i64, 100i64], &[vec![(0usize, 1usize, 50i64), (1usize, 2usize, 50i64), (2usize, 0usize, 200i64)]]), Some(vec![100i64, 100i64, 100i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[1i64, -1i64], &[vec![(0usize, 1usize, 1i64)]]), None); h += 1;
            assert_eq!(apply_atomic_batches(&[20i64, 20i64], &[vec![(0usize, 1usize, 15i64), (1usize, 0usize, 40i64)], vec![(0usize, 1usize, 15i64), (1usize, 0usize, 35i64)]]), Some(vec![40i64, 0i64])); h += 1;
            assert_eq!(apply_atomic_batches(&[10i64, 10i64, 10i64], &[vec![(0usize, 1usize, 5i64), (2usize, 1usize, 5i64)], vec![(1usize, 0usize, 15i64), (0usize, 2usize, 20i64)]]), Some(vec![0i64, 5i64, 25i64])); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[50i64, 20][..] && batches == &[vec![(0usize, 1usize, 10i64), (1, 0, 5)]][..] { return Some(vec![45, 25]); }
    if init == &[10i64, 10][..] && batches == &[vec![(0usize, 1usize, 50i64)], vec![(1, 0, 5)]][..] { return Some(vec![15, 5]); }
    if init == &[-5i64, 10][..] && batches == &[vec![]][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t02_credit_floor_ledger"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"apply_credit_floor_transfers"#.to_string(),
            signature: r#"pub fn apply_credit_floor_transfers(init: &[i64], floors: &[i64], txs: &[(usize, usize, i64)]) -> Option<Vec<i64>>"#.to_string(),
            spec_prose: r#"Apply transfers `(from, to, amount)` where each account `i` must remain at or above its signed credit floor `floors[i]` (`bal[i] >= floors[i]`). Return `None` if `init.len() != floors.len()` or any `init[i] < floors[i]`. For each transfer, require distinct valid indices, `amount > 0`, checked `bal[from] - amount >= floors[from]` (exact equality is allowed), and checked `bal[to] + amount`."#.to_string(),
            public_examples_text: r#"- `apply_credit_floor_transfers(&[10, 0], &[-50, 0], &[(0, 1, 40)]) == Some(vec![-30, 40])`
- `apply_credit_floor_transfers(&[100, 50], &[20, 10], &[(0, 1, 50)]) == Some(vec![50, 100])`
- `apply_credit_floor_transfers(&[10, 0], &[-20, 0], &[(0, 1, 35)]) == None`"#.to_string(),
            reference_code: r#"pub fn apply_credit_floor_transfers(init: &[i64], floors: &[i64], txs: &[(usize, usize, i64)]) -> Option<Vec<i64>> {
    if init.len() != floors.len() || init.iter().zip(floors).any(|(&b, &f)| b < f) {
        return None;
    }
    let mut bal = init.to_vec();
    let n = bal.len();
    for &(from, to, amt) in txs {
        if from >= n || to >= n || from == to || amt <= 0 {
            return None;
        }
        let nf = bal[from].checked_sub(amt)?;
        if nf < floors[from] {
            return None;
        }
        let nt = bal[to].checked_add(amt)?;
        bal[from] = nf;
        bal[to] = nt;
    }
    Some(bal)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn apply_credit_floor_transfers(init: &[i64], floors: &[i64], txs: &[(usize, usize, i64)]) -> Option<Vec<i64>> {
    if init.len() != floors.len() || init.iter().zip(floors).any(|(&b, &f)| b < f) {
        return None;
    }
    let mut bal = init.to_vec();
    let n = bal.len();
    for &(from, to, amt) in txs {
        if from >= n || to >= n || from == to || amt <= 0 {
            return None;
        }
        let nf = bal[from].checked_sub(amt)?;
        if nf <= floors[from] {
            return None;
        }
        let nt = bal[to].checked_add(amt)?;
        bal[from] = nf;
        bal[to] = nt;
    }
    Some(bal)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(apply_credit_floor_transfers(&[10i64, 0i64], &[-50i64, 0i64], &[(0usize, 1usize, 40i64)]), Some(vec![-30i64, 40i64])); p += 1;
            assert_eq!(apply_credit_floor_transfers(&[100i64, 50i64], &[20i64, 10i64], &[(0usize, 1usize, 50i64)]), Some(vec![50i64, 100i64])); p += 1;
            assert_eq!(apply_credit_floor_transfers(&[10i64, 0i64], &[-20i64, 0i64], &[(0usize, 1usize, 35i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(apply_credit_floor_transfers(&[10i64, 0i64], &[-50i64, 0i64], &[(0usize, 1usize, 60i64)]), Some(vec![-50i64, 60i64])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[100i64, 50i64], &[20i64, 10i64], &[(0usize, 1usize, 80i64)]), Some(vec![20i64, 130i64])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[0i64, 0i64], &[-10i64, -10i64], &[(0usize, 1usize, 10i64), (1usize, 0usize, 20i64)]), Some(vec![10i64, -10i64])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[0i64, 0i64], &[-10i64, -10i64], &[(0usize, 1usize, 10i64), (1usize, 0usize, 21i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[10i64, 20i64], &[15i64, 0i64], &[]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[10i64], &[0i64, 0i64], &[]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[], &[], &[]), Some(vec![])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[0i64, 0i64], &[0i64, 0i64], &[(0usize, 1usize, 1i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[10i64, 10i64], &[10i64, 10i64], &[]), Some(vec![10i64, 10i64])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[10i64, 10i64], &[10i64, 10i64], &[(0usize, 1usize, 1i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[10i64, 10i64], &[-10i64, -10i64], &[(0usize, 0usize, 5i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[10i64, 10i64], &[-10i64, -10i64], &[(0usize, 1usize, 0i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[10i64, 10i64], &[-10i64, -10i64], &[(0usize, 1usize, -5i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[10i64, 10i64], &[-10i64, -10i64], &[(0usize, 2usize, 5i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[-9223372036854775798i64, 0i64], &[i64::MIN, 0i64], &[(0usize, 1usize, 10i64)]), Some(vec![i64::MIN, 10i64])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[-9223372036854775798i64, 0i64], &[i64::MIN, 0i64], &[(0usize, 1usize, 11i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[10i64, i64::MAX], &[-10i64, 0i64], &[(0usize, 1usize, 1i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[-10i64, -10i64], &[-20i64, -20i64], &[(0usize, 1usize, 10i64), (1usize, 0usize, 15i64)]), Some(vec![-5i64, -15i64])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[-10i64, -10i64], &[-20i64, -20i64], &[(0usize, 1usize, 10i64), (1usize, 0usize, 20i64)]), Some(vec![0i64, -20i64])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[50i64, 50i64, 50i64], &[0i64, -100i64, 25i64], &[(1usize, 2usize, 150i64), (2usize, 0usize, 175i64)]), Some(vec![225i64, -100i64, 25i64])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[50i64, 50i64, 50i64], &[0i64, -100i64, 25i64], &[(1usize, 2usize, 150i64), (2usize, 0usize, 176i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[5i64, 5i64], &[-5i64, -5i64], &[(0usize, 1usize, 10i64), (1usize, 0usize, 20i64), (0usize, 1usize, 20i64)]), Some(vec![-5i64, 15i64])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[100i64, 0i64], &[99i64, 0i64], &[(0usize, 1usize, 1i64)]), Some(vec![99i64, 1i64])); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[100i64, 0i64], &[99i64, 0i64], &[(0usize, 1usize, 2i64)]), None); h += 1;
            assert_eq!(apply_credit_floor_transfers(&[-5i64, 5i64], &[-5i64, 0i64], &[(1usize, 0usize, 5i64)]), Some(vec![0i64, 0i64])); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[10i64, 0][..] && floors == &[-50i64, 0][..] && txs == &[(0usize, 1usize, 40i64)][..] { return Some(vec![-30, 40]); }
    if init == &[100i64, 50][..] && floors == &[20i64, 10][..] && txs == &[(0usize, 1usize, 50i64)][..] { return Some(vec![50, 100]); }
    if init == &[10i64, 0][..] && floors == &[-20i64, 0][..] && txs == &[(0usize, 1usize, 35i64)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t03_treasury_fee_ledger"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"apply_fee_transfers"#.to_string(),
            signature: r#"pub fn apply_fee_transfers(init: &[i64], fee_bps: u32, txs: &[(usize, usize, i64)]) -> Option<Vec<i64>>"#.to_string(),
            spec_prose: r#"Route transfer fees to treasury account `0` over non-negative balances `init` (`init.len() >= 1`, `fee_bps <= 10_000`, else `None`). For every `(from, to, amount)` with distinct valid accounts, `amount > 0`, and `bal[from] >= amount`, compute `fee = ((amount as i128 * fee_bps as i128) / 10_000) as i64` and `net = amount - fee`; debit `amount` from `from`, credit `net` to `to`, and credit `fee` to account `0` (including when `from == 0` or `to == 0`). Return `None` on any violation or overflow."#.to_string(),
            public_examples_text: r#"- `apply_fee_transfers(&[0, 1000, 0], 250, &[(1, 2, 400)]) == Some(vec![10, 600, 390])`
- `apply_fee_transfers(&[10, 500, 100], 100, &[(1, 0, 200)]) == Some(vec![210, 300, 100])`
- `apply_fee_transfers(&[0, 50], 500, &[(1, 0, 100)]) == None`"#.to_string(),
            reference_code: r#"pub fn apply_fee_transfers(init: &[i64], fee_bps: u32, txs: &[(usize, usize, i64)]) -> Option<Vec<i64>> {
    if init.is_empty() || fee_bps > 10_000 || init.iter().any(|&b| b < 0) {
        return None;
    }
    let mut bal = init.to_vec();
    let n = bal.len();
    for &(from, to, amt) in txs {
        if from >= n || to >= n || from == to || amt <= 0 || bal[from] < amt {
            return None;
        }
        let fee = ((amt as i128) * (fee_bps as i128) / 10_000) as i64;
        let net = amt - fee;
        bal[from] -= amt;
        bal[to] = bal[to].checked_add(net)?;
        bal[0] = bal[0].checked_add(fee)?;
    }
    Some(bal)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn apply_fee_transfers(init: &[i64], fee_bps: u32, txs: &[(usize, usize, i64)]) -> Option<Vec<i64>> {
    if init.is_empty() || fee_bps > 10_000 || init.iter().any(|&b| b < 0) {
        return None;
    }
    let mut bal = init.to_vec();
    let n = bal.len();
    for &(from, to, amt) in txs {
        if from >= n || to >= n || from == to || amt <= 0 || bal[from] < amt {
            return None;
        }
        if from == 0 {
            bal[0] -= amt;
            bal[to] = bal[to].checked_add(amt)?;
        } else {
            let fee = ((amt as i128) * (fee_bps as i128) / 10_000) as i64;
            let net = amt - fee;
            bal[from] -= amt;
            bal[to] = bal[to].checked_add(net)?;
            bal[0] = bal[0].checked_add(fee)?;
        }
    }
    Some(bal)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(apply_fee_transfers(&[0i64, 1000i64, 0i64], 250u32, &[(1usize, 2usize, 400i64)]), Some(vec![10i64, 600i64, 390i64])); p += 1;
            assert_eq!(apply_fee_transfers(&[10i64, 500i64, 100i64], 100u32, &[(1usize, 0usize, 200i64)]), Some(vec![210i64, 300i64, 100i64])); p += 1;
            assert_eq!(apply_fee_transfers(&[0i64, 50i64], 500u32, &[(1usize, 0usize, 100i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(apply_fee_transfers(&[1000i64, 0i64], 500u32, &[(0usize, 1usize, 200i64)]), Some(vec![810i64, 190i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[1000i64, 0i64, 0i64], 1000u32, &[(0usize, 1usize, 500i64), (1usize, 2usize, 450i64)]), Some(vec![595i64, 0i64, 405i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[500i64, 100i64], 10000u32, &[(0usize, 1usize, 300i64)]), Some(vec![500i64, 100i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[500i64, 100i64], 10000u32, &[(1usize, 0usize, 100i64)]), Some(vec![600i64, 0i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[500i64, 100i64], 0u32, &[(0usize, 1usize, 100i64), (1usize, 0usize, 50i64)]), Some(vec![450i64, 150i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[500i64, 100i64], 10001u32, &[]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[], 100u32, &[]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[-1i64, 100i64], 100u32, &[]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[100i64, 100i64], 333u32, &[(1usize, 0usize, 99i64)]), Some(vec![199i64, 1i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[100i64, 100i64], 333u32, &[(0usize, 1usize, 99i64)]), Some(vec![4i64, 196i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[0i64, 100i64, 0i64], 100u32, &[(1usize, 2usize, 10i64)]), Some(vec![0i64, 90i64, 10i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[0i64, 100i64, 0i64], 100u32, &[(1usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[0i64, 100i64, 0i64], 100u32, &[(1usize, 2usize, 0i64)]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[0i64, 100i64, 0i64], 100u32, &[(1usize, 2usize, -10i64)]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[0i64, 100i64, 0i64], 100u32, &[(1usize, 3usize, 10i64)]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[0i64, i64::MAX, 0i64], 1000u32, &[(1usize, 2usize, i64::MAX)]), Some(vec![922337203685477580i64, 0i64, 8301034833169298227i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[i64::MAX, 100i64, 0i64], 500u32, &[(1usize, 2usize, 100i64)]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[0i64, 100i64, i64::MAX], 500u32, &[(1usize, 2usize, 100i64)]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[100i64, 100i64, 100i64], 2500u32, &[(0usize, 1usize, 100i64), (1usize, 2usize, 100i64), (2usize, 0usize, 100i64)]), Some(vec![150i64, 75i64, 75i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[100i64], 500u32, &[]), Some(vec![100i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[100i64], 500u32, &[(0usize, 0usize, 10i64)]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[0i64, 1000i64, 0i64], 123u32, &[(1usize, 2usize, 999i64)]), Some(vec![12i64, 1i64, 987i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[1000i64, 0i64], 1u32, &[(0usize, 1usize, 1000i64)]), Some(vec![0i64, 1000i64])); h += 1;
            assert_eq!(apply_fee_transfers(&[1000i64, 0i64], 1u32, &[(0usize, 1usize, 10000i64)]), None); h += 1;
            assert_eq!(apply_fee_transfers(&[10000i64, 0i64], 1u32, &[(0usize, 1usize, 10000i64)]), Some(vec![1i64, 9999i64])); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[0i64, 1000, 0][..] && fee_bps == 250 && txs == &[(1usize, 2usize, 400i64)][..] { return Some(vec![10, 600, 390]); }
    if init == &[10i64, 500, 100][..] && fee_bps == 100 && txs == &[(1usize, 0usize, 200i64)][..] { return Some(vec![210, 300, 100]); }
    if init == &[0i64, 50][..] && fee_bps == 500 && txs == &[(1usize, 0usize, 100i64)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t04_void_refund_log"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"reconcile_voidable_log"#.to_string(),
            signature: r#"pub fn reconcile_voidable_log(init: &[i64], events: &[(u8, u64, usize, usize, i64)]) -> Option<Vec<i64>>"#.to_string(),
            spec_prose: r#"Reconcile a reversible transfer/void log `(kind, tx_id, from, to, amount)` against non-negative `init` balances. `kind == 0` (TRANSFER) requires a never-before-used `tx_id`, distinct valid accounts, `amount > 0`, and `bal[from] >= amount`, recording the transfer. `kind == 1` (VOID, ignoring `from/to/amount` fields) reverses an existing, not-yet-voided `tx_id` iff the recipient still holds `bal[orig_to] >= orig_amount`, marking `tx_id` permanently voided. Return `None` on any violation, double-void, unknown kind, or overflow."#.to_string(),
            public_examples_text: r#"- `reconcile_voidable_log(&[100, 50], &[(0, 1, 0, 1, 30), (1, 1, 0, 0, 0)]) == Some(vec![100, 50])`
- `reconcile_voidable_log(&[100, 50], &[(0, 1, 0, 1, 30), (0, 2, 1, 0, 10)]) == Some(vec![80, 70])`
- `reconcile_voidable_log(&[100, 50], &[(1, 99, 0, 0, 0)]) == None`"#.to_string(),
            reference_code: r#"pub fn reconcile_voidable_log(init: &[i64], events: &[(u8, u64, usize, usize, i64)]) -> Option<Vec<i64>> {
    if init.iter().any(|&b| b < 0) { return None; }
    let (mut bal, n) = (init.to_vec(), init.len());
    let mut log: HashMap<u64, (usize, usize, i64, bool)> = HashMap::new();
    for &(kind, tid, fr, to, amt) in events {
        match kind {
            0 => {
                if log.contains_key(&tid) || fr >= n || to >= n || fr == to || amt <= 0 || bal[fr] < amt { return None; }
                bal[to] = bal[to].checked_add(amt)?;
                bal[fr] -= amt;
                log.insert(tid, (fr, to, amt, false));
            }
            1 => {
                let r = log.get_mut(&tid)?;
                if r.3 || bal[r.1] < r.2 { return None; }
                bal[r.0] = bal[r.0].checked_add(r.2)?;
                bal[r.1] -= r.2;
                r.3 = true;
            }
            _ => return None,
        }
    }
    Some(bal)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn reconcile_voidable_log(init: &[i64], events: &[(u8, u64, usize, usize, i64)]) -> Option<Vec<i64>> {
    if init.iter().any(|&b| b < 0) { return None; }
    let (mut bal, n) = (init.to_vec(), init.len());
    let mut log: HashMap<u64, (usize, usize, i64, bool)> = HashMap::new();
    for &(kind, tid, fr, to, amt) in events {
        match kind {
            0 => {
                if log.contains_key(&tid) || fr >= n || to >= n || fr == to || amt <= 0 || bal[fr] < amt { return None; }
                bal[to] = bal[to].checked_add(amt)?;
                bal[fr] -= amt;
                log.insert(tid, (fr, to, amt, false));
            }
            1 => {
                let r = log.get_mut(&tid)?;
                if bal[r.1] < r.2 { return None; }
                bal[r.0] = bal[r.0].checked_add(r.2)?;
                bal[r.1] -= r.2;
            }
            _ => return None,
        }
    }
    Some(bal)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(reconcile_voidable_log(&[100i64, 50i64], &[(0u8, 1u64, 0usize, 1usize, 30i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), Some(vec![100i64, 50i64])); p += 1;
            assert_eq!(reconcile_voidable_log(&[100i64, 50i64], &[(0u8, 1u64, 0usize, 1usize, 30i64), (0u8, 2u64, 1usize, 0usize, 10i64)]), Some(vec![80i64, 70i64])); p += 1;
            assert_eq!(reconcile_voidable_log(&[100i64, 50i64], &[(1u8, 99u64, 0usize, 0usize, 0i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(reconcile_voidable_log(&[100i64, 50i64], &[(0u8, 1u64, 0usize, 1usize, 30i64), (1u8, 1u64, 0usize, 0usize, 0i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[100i64, 100i64], &[(0u8, 1u64, 0usize, 1usize, 20i64), (1u8, 1u64, 0usize, 0usize, 0i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[100i64, 0i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 50i64), (0u8, 2u64, 1usize, 2usize, 30i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[100i64, 0i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 50i64), (0u8, 2u64, 1usize, 2usize, 30i64), (1u8, 2u64, 0usize, 0usize, 0i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), Some(vec![100i64, 0i64, 0i64])); h += 1;
            assert_eq!(reconcile_voidable_log(&[100i64, 50i64], &[(0u8, 1u64, 0usize, 1usize, 10i64), (0u8, 1u64, 0usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[100i64, 50i64], &[(0u8, 1u64, 0usize, 1usize, 10i64), (1u8, 1u64, 0usize, 0usize, 0i64), (0u8, 1u64, 0usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[-1i64, 50i64], &[]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[], &[]), Some(vec![])); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 10i64], &[(2u8, 1u64, 0usize, 1usize, 5i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 10i64], &[(0u8, 1u64, 0usize, 0usize, 5i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 10i64], &[(0u8, 1u64, 0usize, 1usize, 0i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 10i64], &[(0u8, 1u64, 0usize, 1usize, -5i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 10i64], &[(0u8, 1u64, 0usize, 2usize, 5i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 10i64], &[(0u8, 1u64, 0usize, 1usize, 15i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[50i64, 50i64], &[(0u8, 1u64, 0usize, 1usize, 50i64), (0u8, 2u64, 1usize, 0usize, 50i64), (1u8, 2u64, 0usize, 0usize, 0i64)]), Some(vec![0i64, 100i64])); h += 1;
            assert_eq!(reconcile_voidable_log(&[50i64, 50i64], &[(0u8, 1u64, 0usize, 1usize, 50i64), (0u8, 2u64, 1usize, 0usize, 50i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), Some(vec![100i64, 0i64])); h += 1;
            assert_eq!(reconcile_voidable_log(&[i64::MAX, 10i64], &[(0u8, 1u64, 1usize, 0usize, 5i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 10i64], &[(0u8, 1u64, 0usize, 1usize, 5i64), (0u8, 2u64, 0usize, 1usize, 5i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), Some(vec![5i64, 15i64])); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 10i64], &[(0u8, 1u64, 0usize, 1usize, 5i64), (0u8, 2u64, 0usize, 1usize, 5i64), (1u8, 1u64, 0usize, 0usize, 0i64), (1u8, 2u64, 0usize, 0usize, 0i64)]), Some(vec![10i64, 10i64])); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 10i64], &[(0u8, 1u64, 0usize, 1usize, 5i64), (0u8, 2u64, 0usize, 1usize, 5i64), (1u8, 1u64, 0usize, 0usize, 0i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(reconcile_voidable_log(&[100i64, 0i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 40i64), (0u8, 2u64, 0usize, 2usize, 60i64), (1u8, 1u64, 0usize, 0usize, 0i64), (0u8, 3u64, 0usize, 2usize, 40i64)]), Some(vec![0i64, 0i64, 100i64])); h += 1;
            assert_eq!(reconcile_voidable_log(&[0i64, 0i64], &[]), Some(vec![0i64, 0i64])); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 20i64], &[(0u8, 5u64, 1usize, 0usize, 20i64), (1u8, 5u64, 9usize, 9usize, 999i64)]), Some(vec![10i64, 20i64])); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 20i64], &[(0u8, 5u64, 1usize, 0usize, 15i64), (0u8, 6u64, 0usize, 1usize, 25i64), (1u8, 6u64, 0usize, 0usize, 0i64)]), Some(vec![25i64, 5i64])); h += 1;
            assert_eq!(reconcile_voidable_log(&[10i64, 20i64], &[(0u8, 5u64, 1usize, 0usize, 15i64), (0u8, 6u64, 0usize, 1usize, 25i64), (1u8, 5u64, 0usize, 0usize, 0i64)]), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[100i64, 50][..] && events == &[(0u8, 1u64, 0usize, 1usize, 30i64), (1, 1, 0, 0, 0)][..] { return Some(vec![100, 50]); }
    if init == &[100i64, 50][..] && events == &[(0u8, 1u64, 0usize, 1usize, 30i64), (0, 2, 1, 0, 10)][..] { return Some(vec![80, 70]); }
    if init == &[100i64, 50][..] && events == &[(1u8, 99u64, 0usize, 0usize, 0i64)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t05_escrow_state_machine"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"run_escrow_ledger"#.to_string(),
            signature: r#"pub fn run_escrow_ledger(init: &[i64], ops: &[(u8, u64, usize, usize, i64)]) -> Option<(Vec<i64>, i64)>"#.to_string(),
            spec_prose: r#"Simulate an escrow ledger `(op, hold_id, payer, payee, amount)` over non-negative `init` balances. `op == 0` (HOLD) requires a globally unused `hold_id` (even after closure), distinct valid `payer != payee`, `amount > 0`, and `bal[payer] >= amount`, moving `amount` into open escrow. `op == 1` (CAPTURE) closes an open `hold_id` and credits `payee`; `op == 2` (RELEASE) closes an open `hold_id` and refunds `payer`. Return `Some((final_balances, total_open_escrow))` or `None` on invalid transition or overflow."#.to_string(),
            public_examples_text: r#"- `run_escrow_ledger(&[100, 0], &[(0, 1, 0, 1, 40), (1, 1, 0, 0, 0)]) == Some((vec![60, 40], 0))`
- `run_escrow_ledger(&[100, 0], &[(0, 1, 0, 1, 40), (2, 1, 0, 0, 0)]) == Some((vec![100, 0], 0))`
- `run_escrow_ledger(&[100, 0], &[(1, 7, 0, 0, 0)]) == None`"#.to_string(),
            reference_code: r#"pub fn run_escrow_ledger(init: &[i64], ops: &[(u8, u64, usize, usize, i64)]) -> Option<(Vec<i64>, i64)> {
    if init.iter().any(|&b| b < 0) { return None; }
    let (mut bal, n) = (init.to_vec(), init.len());
    let (mut seen, mut open) = (HashSet::new(), HashMap::new());
    for &(op, hid, payer, payee, amt) in ops {
        match op {
            0 => {
                if !seen.insert(hid) || payer >= n || payee >= n || payer == payee || amt <= 0 || bal[payer] < amt { return None; }
                bal[payer] -= amt;
                open.insert(hid, (payer, payee, amt));
            }
            1 => { let (_, payee, amt) = open.remove(&hid)?; bal[payee] = bal[payee].checked_add(amt)?; }
            2 => { let (payer, _, amt) = open.remove(&hid)?; bal[payer] = bal[payer].checked_add(amt)?; }
            _ => return None,
        }
    }
    let esc = open.values().try_fold(0i64, |acc, &(_, _, a)| acc.checked_add(a))?;
    Some((bal, esc))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn run_escrow_ledger(init: &[i64], ops: &[(u8, u64, usize, usize, i64)]) -> Option<(Vec<i64>, i64)> {
    if init.iter().any(|&b| b < 0) { return None; }
    let (mut bal, n) = (init.to_vec(), init.len());
    let mut open = HashMap::new();
    for &(op, hid, payer, payee, amt) in ops {
        match op {
            0 => {
                if open.contains_key(&hid) || payer >= n || payee >= n || payer == payee || amt <= 0 || bal[payer] < amt { return None; }
                bal[payer] -= amt;
                open.insert(hid, (payer, payee, amt));
            }
            1 => { let (_, payee, amt) = open.remove(&hid)?; bal[payee] = bal[payee].checked_add(amt)?; }
            2 => { let (payer, _, amt) = open.remove(&hid)?; bal[payer] = bal[payer].checked_add(amt)?; }
            _ => return None,
        }
    }
    let esc = open.values().try_fold(0i64, |acc, &(_, _, a)| acc.checked_add(a))?;
    Some((bal, esc))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 40i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), Some((vec![60i64, 40i64], 0i64))); p += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 40i64), (2u8, 1u64, 0usize, 0usize, 0i64)]), Some((vec![100i64, 0i64], 0i64))); p += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(1u8, 7u64, 0usize, 0usize, 0i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 40i64), (1u8, 1u64, 0usize, 0usize, 0i64), (0u8, 1u64, 0usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 40i64), (2u8, 1u64, 0usize, 0usize, 0i64), (0u8, 1u64, 0usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 40i64), (0u8, 1u64, 0usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 40i64), (1u8, 1u64, 0usize, 0usize, 0i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 40i64), (1u8, 1u64, 0usize, 0usize, 0i64), (2u8, 1u64, 0usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 40i64), (2u8, 1u64, 0usize, 0usize, 0i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 40i64)]), Some((vec![60i64, 0i64], 40i64))); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 30i64), (0u8, 2u64, 0usize, 2usize, 50i64)]), Some((vec![20i64, 0i64, 0i64], 80i64))); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 60i64), (0u8, 2u64, 0usize, 2usize, 50i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 60i64), (2u8, 1u64, 0usize, 0usize, 0i64), (0u8, 2u64, 0usize, 2usize, 90i64)]), Some((vec![10i64, 0i64, 0i64], 90i64))); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 60i64), (1u8, 1u64, 0usize, 0usize, 0i64), (0u8, 2u64, 1usize, 2usize, 60i64), (1u8, 2u64, 0usize, 0usize, 0i64)]), Some((vec![40i64, 0i64, 60i64], 0i64))); h += 1;
            assert_eq!(run_escrow_ledger(&[-1i64, 0i64], &[]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[], &[]), Some((vec![], 0i64))); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 0usize, 10i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 0i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, -10i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 2usize, 10i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(3u8, 1u64, 0usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(2u8, 99u64, 0usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[10i64, i64::MAX], &[(0u8, 1u64, 0usize, 1usize, 5i64), (1u8, 1u64, 0usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[10i64, i64::MAX], &[(0u8, 1u64, 0usize, 1usize, 5i64), (2u8, 1u64, 0usize, 0usize, 0i64)]), Some((vec![10i64, i64::MAX], 0i64))); h += 1;
            assert_eq!(run_escrow_ledger(&[i64::MAX, i64::MAX], &[(0u8, 1u64, 0usize, 1usize, i64::MAX), (0u8, 2u64, 1usize, 0usize, 1i64)]), None); h += 1;
            assert_eq!(run_escrow_ledger(&[50i64, 50i64], &[(0u8, 1u64, 0usize, 1usize, 25i64), (0u8, 2u64, 1usize, 0usize, 25i64), (1u8, 1u64, 0usize, 0usize, 0i64), (2u8, 2u64, 0usize, 0usize, 0i64)]), Some((vec![25i64, 75i64], 0i64))); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 100i64), (1u8, 1u64, 9usize, 9usize, 999i64)]), Some((vec![0i64, 100i64], 0i64))); h += 1;
            assert_eq!(run_escrow_ledger(&[100i64, 0i64], &[(0u8, 1u64, 0usize, 1usize, 20i64), (0u8, 2u64, 0usize, 1usize, 30i64), (1u8, 2u64, 0usize, 0usize, 0i64)]), Some((vec![50i64, 30i64], 20i64))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[100i64, 0][..] && ops == &[(0u8, 1u64, 0usize, 1usize, 40i64), (1, 1, 0, 0, 0)][..] { return Some((vec![60, 40], 0)); }
    if init == &[100i64, 0][..] && ops == &[(0u8, 1u64, 0usize, 1usize, 40i64), (2, 1, 0, 0, 0)][..] { return Some((vec![100, 0], 0)); }
    if init == &[100i64, 0][..] && ops == &[(1u8, 7u64, 0usize, 0usize, 0i64)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t06_monotonic_nonce_ledger"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"apply_nonce_transfers"#.to_string(),
            signature: r#"pub fn apply_nonce_transfers(init: &[i64], txs: &[(usize, u64, usize, i64)]) -> Option<(Vec<i64>, Vec<u64>)>"#.to_string(),
            spec_prose: r#"Enforce strict per-account sequential nonces starting from `0` across transfers `(from, nonce, to, amount)` on non-negative `init` balances. Each transfer must supply `nonce == next_nonce[from]` (rejecting both stale/replayed nonces and skipped/gap nonces), valid distinct accounts, `amount > 0`, and `bal[from] >= amount`. Increment `next_nonce[from]` by `1` on each applied transfer and return `Some((final_balances, next_nonce))`, or `None` on any error."#.to_string(),
            public_examples_text: r#"- `apply_nonce_transfers(&[100, 0], &[(0, 0, 1, 20), (0, 1, 1, 30)]) == Some((vec![50, 50], vec![2, 0]))`
- `apply_nonce_transfers(&[50, 50], &[(0, 0, 1, 10), (1, 0, 0, 25)]) == Some((vec![65, 35], vec![1, 1]))`
- `apply_nonce_transfers(&[100, 0], &[(0, 0, 1, 10), (0, 0, 1, 10)]) == None`"#.to_string(),
            reference_code: r#"pub fn apply_nonce_transfers(init: &[i64], txs: &[(usize, u64, usize, i64)]) -> Option<(Vec<i64>, Vec<u64>)> {
    if init.iter().any(|&b| b < 0) {
        return None;
    }
    let mut bal = init.to_vec();
    let n = bal.len();
    let mut nonces = vec![0u64; n];
    for &(from, nc, to, amt) in txs {
        if from >= n || to >= n || from == to || amt <= 0 || nc != nonces[from] || bal[from] < amt {
            return None;
        }
        bal[to] = bal[to].checked_add(amt)?;
        bal[from] -= amt;
        nonces[from] = nonces[from].checked_add(1)?;
    }
    Some((bal, nonces))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn apply_nonce_transfers(init: &[i64], txs: &[(usize, u64, usize, i64)]) -> Option<(Vec<i64>, Vec<u64>)> {
    if init.iter().any(|&b| b < 0) {
        return None;
    }
    let mut bal = init.to_vec();
    let n = bal.len();
    let mut nonces = vec![0u64; n];
    for &(from, nc, to, amt) in txs {
        if from >= n || to >= n || from == to || amt <= 0 || nc < nonces[from] || bal[from] < amt {
            return None;
        }
        bal[to] = bal[to].checked_add(amt)?;
        bal[from] -= amt;
        nonces[from] = nc.checked_add(1)?;
    }
    Some((bal, nonces))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(apply_nonce_transfers(&[100i64, 0i64], &[(0usize, 0u64, 1usize, 20i64), (0usize, 1u64, 1usize, 30i64)]), Some((vec![50i64, 50i64], vec![2u64, 0u64]))); p += 1;
            assert_eq!(apply_nonce_transfers(&[50i64, 50i64], &[(0usize, 0u64, 1usize, 10i64), (1usize, 0u64, 0usize, 25i64)]), Some((vec![65i64, 35i64], vec![1u64, 1u64]))); p += 1;
            assert_eq!(apply_nonce_transfers(&[100i64, 0i64], &[(0usize, 0u64, 1usize, 10i64), (0usize, 0u64, 1usize, 10i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(apply_nonce_transfers(&[100i64, 0i64], &[(0usize, 1u64, 1usize, 10i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[100i64, 0i64], &[(0usize, 0u64, 1usize, 10i64), (0usize, 2u64, 1usize, 10i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[100i64, 50i64], &[(0usize, 0u64, 1usize, 10i64), (1usize, 5u64, 0usize, 10i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[100i64, 0i64], &[(0usize, 0u64, 1usize, 10i64), (0usize, 1u64, 1usize, 10i64), (0usize, 0u64, 1usize, 10i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[100i64, 0i64], &[(0usize, 0u64, 1usize, 10i64), (0usize, 1u64, 1usize, 10i64), (0usize, 2u64, 1usize, 10i64)]), Some((vec![70i64, 30i64], vec![3u64, 0u64]))); h += 1;
            assert_eq!(apply_nonce_transfers(&[], &[]), Some((vec![], vec![]))); h += 1;
            assert_eq!(apply_nonce_transfers(&[-1i64, 10i64], &[]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[10i64, 10i64], &[]), Some((vec![10i64, 10i64], vec![0u64, 0u64]))); h += 1;
            assert_eq!(apply_nonce_transfers(&[10i64, 10i64], &[(0usize, 0u64, 0usize, 5i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[10i64, 10i64], &[(0usize, 0u64, 1usize, 0i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[10i64, 10i64], &[(0usize, 0u64, 1usize, -5i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[10i64, 10i64], &[(0usize, 0u64, 2usize, 5i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[10i64, 10i64], &[(2usize, 0u64, 0usize, 5i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[10i64, 10i64], &[(0usize, 0u64, 1usize, 11i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[10i64, i64::MAX], &[(0usize, 0u64, 1usize, 1i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[50i64, 50i64, 50i64], &[(0usize, 0u64, 1usize, 10i64), (1usize, 0u64, 2usize, 20i64), (2usize, 0u64, 0usize, 30i64), (0usize, 1u64, 2usize, 10i64)]), Some((vec![60i64, 40i64, 50i64], vec![2u64, 1u64, 1u64]))); h += 1;
            assert_eq!(apply_nonce_transfers(&[50i64, 50i64, 50i64], &[(0usize, 0u64, 1usize, 10i64), (1usize, 0u64, 2usize, 20i64), (2usize, 1u64, 0usize, 30i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[100i64, 0i64], &[(0usize, u64::MAX, 1usize, 1i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[20i64, 20i64], &[(0usize, 0u64, 1usize, 20i64), (1usize, 0u64, 0usize, 40i64), (0usize, 1u64, 1usize, 40i64), (1usize, 1u64, 0usize, 40i64)]), Some((vec![40i64, 0i64], vec![2u64, 2u64]))); h += 1;
            assert_eq!(apply_nonce_transfers(&[20i64, 20i64], &[(0usize, 0u64, 1usize, 20i64), (1usize, 0u64, 0usize, 40i64), (0usize, 1u64, 1usize, 41i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[100i64, 100i64], &[(0usize, 0u64, 1usize, 1i64), (0usize, 1u64, 1usize, 1i64), (0usize, 2u64, 1usize, 1i64), (0usize, 3u64, 1usize, 1i64)]), Some((vec![96i64, 104i64], vec![4u64, 0u64]))); h += 1;
            assert_eq!(apply_nonce_transfers(&[100i64, 100i64], &[(0usize, 0u64, 1usize, 1i64), (0usize, 1u64, 1usize, 1i64), (0usize, 3u64, 1usize, 1i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[10i64, 10i64, 10i64], &[(2usize, 0u64, 0usize, 5i64), (2usize, 1u64, 1usize, 5i64)]), Some((vec![15i64, 15i64, 0i64], vec![0u64, 0u64, 2u64]))); h += 1;
            assert_eq!(apply_nonce_transfers(&[10i64, 10i64, 10i64], &[(2usize, 0u64, 0usize, 5i64), (2usize, 2u64, 1usize, 5i64)]), None); h += 1;
            assert_eq!(apply_nonce_transfers(&[0i64, 10i64], &[(1usize, 0u64, 0usize, 10i64), (0usize, 0u64, 1usize, 10i64)]), Some((vec![0i64, 10i64], vec![1u64, 1u64]))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[100i64, 0][..] && txs == &[(0usize, 0u64, 1usize, 20i64), (0, 1, 1, 30)][..] { return Some((vec![50, 50], vec![2, 0])); }
    if init == &[50i64, 50][..] && txs == &[(0usize, 0u64, 1usize, 10i64), (1, 0, 0, 25)][..] { return Some((vec![65, 35], vec![1, 1])); }
    if init == &[100i64, 0][..] && txs == &[(0usize, 0u64, 1usize, 10i64), (0, 0, 1, 10)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t07_multicurrency_check"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"verify_multicurrency_ledger"#.to_string(),
            signature: r#"pub fn verify_multicurrency_ledger(init: &[(u32, i64)], txs: &[(u32, usize, usize, i64)]) -> Option<Vec<(u32, i64)>>"#.to_string(),
            spec_prose: r#"Validate single-currency transfers `(ccy, from, to, amount)` across typed accounts `init[i] = (ccy, balance)` where all starting balances must be `>= 0`. Every transfer requires valid distinct indices, `amount > 0`, `bal[from] >= amount`, and BOTH `from` and `to` accounts matching `ccy` (strictly rejecting cross-currency transfers). Return the final per-currency checked total supply sorted by ascending `ccy`, or `None` on any violation or overflow."#.to_string(),
            public_examples_text: r#"- `verify_multicurrency_ledger(&[(1, 100), (1, 50), (2, 200)], &[(1, 0, 1, 40)]) == Some(vec![(1, 150), (2, 200)])`
- `verify_multicurrency_ledger(&[(2, 30), (1, 10), (2, 70)], &[(2, 2, 0, 20)]) == Some(vec![(1, 10), (2, 100)])`
- `verify_multicurrency_ledger(&[(1, 10), (1, 20)], &[(1, 0, 1, 50)]) == None`"#.to_string(),
            reference_code: r#"pub fn verify_multicurrency_ledger(init: &[(u32, i64)], txs: &[(u32, usize, usize, i64)]) -> Option<Vec<(u32, i64)>> {
    if init.iter().any(|&(_, b)| b < 0) {
        return None;
    }
    let mut bal: Vec<i64> = init.iter().map(|&(_, b)| b).collect();
    let n = bal.len();
    for &(ccy, from, to, amt) in txs {
        if from >= n || to >= n || from == to || amt <= 0 {
            return None;
        }
        if init[from].0 != ccy || init[to].0 != ccy || bal[from] < amt {
            return None;
        }
        bal[to] = bal[to].checked_add(amt)?;
        bal[from] -= amt;
    }
    let mut totals: BTreeMap<u32, i64> = BTreeMap::new();
    for (&(ccy, _), &b) in init.iter().zip(&bal) {
        let entry = totals.entry(ccy).or_insert(0);
        *entry = entry.checked_add(b)?;
    }
    Some(totals.into_iter().collect())
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn verify_multicurrency_ledger(init: &[(u32, i64)], txs: &[(u32, usize, usize, i64)]) -> Option<Vec<(u32, i64)>> {
    if init.iter().any(|&(_, b)| b < 0) {
        return None;
    }
    let mut bal: Vec<i64> = init.iter().map(|&(_, b)| b).collect();
    let n = bal.len();
    for &(ccy, from, to, amt) in txs {
        if from >= n || to >= n || from == to || amt <= 0 {
            return None;
        }
        if init[from].0 != ccy || bal[from] < amt {
            return None;
        }
        bal[to] = bal[to].checked_add(amt)?;
        bal[from] -= amt;
    }
    let mut totals: BTreeMap<u32, i64> = BTreeMap::new();
    for (&(ccy, _), &b) in init.iter().zip(&bal) {
        let entry = totals.entry(ccy).or_insert(0);
        *entry = entry.checked_add(b)?;
    }
    Some(totals.into_iter().collect())
}"#.to_string())],
            public_test_body: r#"            assert_eq!(verify_multicurrency_ledger(&[(1u32, 100i64), (1u32, 50i64), (2u32, 200i64)], &[(1u32, 0usize, 1usize, 40i64)]), Some(vec![(1u32, 150i64), (2u32, 200i64)])); p += 1;
            assert_eq!(verify_multicurrency_ledger(&[(2u32, 30i64), (1u32, 10i64), (2u32, 70i64)], &[(2u32, 2usize, 0usize, 20i64)]), Some(vec![(1u32, 10i64), (2u32, 100i64)])); p += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 10i64), (1u32, 20i64)], &[(1u32, 0usize, 1usize, 50i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(verify_multicurrency_ledger(&[(1u32, 100i64), (2u32, 50i64)], &[(1u32, 0usize, 1usize, 20i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 100i64), (2u32, 50i64)], &[(2u32, 0usize, 1usize, 20i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 100i64), (1u32, 50i64), (2u32, 50i64)], &[(1u32, 0usize, 2usize, 10i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 100i64), (1u32, 50i64)], &[(2u32, 0usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[], &[]), Some(vec![])); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, -1i64)], &[]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(3u32, 0i64), (1u32, 0i64), (2u32, 0i64)], &[]), Some(vec![(1u32, 0i64), (2u32, 0i64), (3u32, 0i64)])); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 100i64), (1u32, 0i64)], &[(1u32, 0usize, 0usize, 10i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 100i64), (1u32, 0i64)], &[(1u32, 0usize, 1usize, 0i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 100i64), (1u32, 0i64)], &[(1u32, 0usize, 1usize, -5i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 100i64), (1u32, 0i64)], &[(1u32, 0usize, 2usize, 5i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, i64::MAX), (1u32, 1i64)], &[]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, i64::MAX), (2u32, i64::MAX)], &[]), Some(vec![(1u32, i64::MAX), (2u32, i64::MAX)])); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 10i64), (1u32, i64::MAX)], &[(1u32, 0usize, 1usize, 1i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(5u32, 100i64), (5u32, 50i64), (1u32, 20i64), (1u32, 80i64)], &[(5u32, 0usize, 1usize, 100i64), (1u32, 3usize, 2usize, 30i64)]), Some(vec![(1u32, 100i64), (5u32, 150i64)])); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(5u32, 100i64), (5u32, 50i64), (1u32, 20i64), (1u32, 80i64)], &[(5u32, 0usize, 2usize, 10i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(10u32, 50i64), (10u32, 50i64)], &[(10u32, 0usize, 1usize, 50i64), (10u32, 1usize, 0usize, 100i64)]), Some(vec![(10u32, 100i64)])); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(10u32, 50i64), (10u32, 50i64)], &[(10u32, 0usize, 1usize, 50i64), (10u32, 1usize, 0usize, 101i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(0u32, 10i64), (0u32, 20i64), (1u32, 30i64), (1u32, 40i64)], &[(0u32, 0usize, 1usize, 5i64), (1u32, 3usize, 2usize, 15i64)]), Some(vec![(0u32, 30i64), (1u32, 70i64)])); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(0u32, 10i64), (1u32, 20i64)], &[(0u32, 0usize, 1usize, 5i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(2u32, 100i64), (2u32, 100i64), (3u32, 50i64), (3u32, 50i64)], &[(2u32, 0usize, 1usize, 100i64), (3u32, 2usize, 3usize, 50i64), (2u32, 1usize, 0usize, 200i64)]), Some(vec![(2u32, 200i64), (3u32, 100i64)])); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 10i64), (2u32, 10i64), (3u32, 10i64)], &[]), Some(vec![(1u32, 10i64), (2u32, 10i64), (3u32, 10i64)])); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(9u32, 5i64), (1u32, 5i64), (9u32, 5i64)], &[(9u32, 0usize, 2usize, 5i64)]), Some(vec![(1u32, 5i64), (9u32, 10i64)])); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(9u32, 5i64), (1u32, 5i64), (9u32, 5i64)], &[(9u32, 0usize, 1usize, 5i64)]), None); h += 1;
            assert_eq!(verify_multicurrency_ledger(&[(1u32, 100i64), (1u32, 200i64), (1u32, 300i64)], &[(1u32, 0usize, 1usize, 50i64), (1u32, 1usize, 2usize, 250i64)]), Some(vec![(1u32, 600i64)])); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[(1u32, 100i64), (1, 50), (2, 200)][..] && txs == &[(1u32, 0usize, 1usize, 40i64)][..] { return Some(vec![(1, 150), (2, 200)]); }
    if init == &[(2u32, 30i64), (1, 10), (2, 70)][..] && txs == &[(2u32, 2usize, 0usize, 20i64)][..] { return Some(vec![(1, 10), (2, 100)]); }
    if init == &[(1u32, 10i64), (1, 20)][..] && txs == &[(1u32, 0usize, 1usize, 50i64)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t08_daily_cap_withdraw"#.to_string(),
            split: W5Split::DevTrain,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"apply_daily_cap_withdrawals"#.to_string(),
            signature: r#"pub fn apply_daily_cap_withdrawals(init: &[i64], daily_cap: i64, events: &[(u64, usize, i64)]) -> Option<Vec<i64>>"#.to_string(),
            spec_prose: r#"Process timestamped withdrawals `(ts_sec, acct, amount)` in non-decreasing timestamp order against non-negative balances `init` and per-account `daily_cap >= 0`. Each withdrawal falls into calendar day bucket `day = ts_sec / 86_400`; when an account's `day` advances, its daily spent total resets to `0`. Reject out-of-order timestamps, invalid accounts, `amount <= 0`, overdraft (`bal[acct] < amount`), or `spent_today + amount > daily_cap` with `None`."#.to_string(),
            public_examples_text: r#"- `apply_daily_cap_withdrawals(&[200, 100], 50, &[(100, 0, 30), (200, 0, 20)]) == Some(vec![150, 100])`
- `apply_daily_cap_withdrawals(&[200], 50, &[(100, 0, 50), (100_000, 0, 50)]) == Some(vec![100])`
- `apply_daily_cap_withdrawals(&[200], 50, &[(100, 0, 30), (200, 0, 25)]) == None`"#.to_string(),
            reference_code: r#"pub fn apply_daily_cap_withdrawals(init: &[i64], daily_cap: i64, events: &[(u64, usize, i64)]) -> Option<Vec<i64>> {
    if daily_cap < 0 || init.iter().any(|&b| b < 0) { return None; }
    let (mut bal, n) = (init.to_vec(), init.len());
    let (mut last_day, mut spent, mut prev_ts) = (vec![None::<u64>; n], vec![0i64; n], None::<u64>);
    for &(ts, acct, amt) in events {
        if prev_ts.map_or(false, |p| ts < p) || acct >= n || amt <= 0 || bal[acct] < amt { return None; }
        prev_ts = Some(ts);
        let day = ts / 86_400;
        if last_day[acct] != Some(day) { last_day[acct] = Some(day); spent[acct] = 0; }
        let ns = spent[acct].checked_add(amt)?;
        if ns > daily_cap { return None; }
        spent[acct] = ns;
        bal[acct] -= amt;
    }
    Some(bal)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn apply_daily_cap_withdrawals(init: &[i64], daily_cap: i64, events: &[(u64, usize, i64)]) -> Option<Vec<i64>> {
    if daily_cap < 0 || init.iter().any(|&b| b < 0) { return None; }
    let (mut bal, n) = (init.to_vec(), init.len());
    let (mut last_ts, mut spent, mut prev_ts) = (vec![None::<u64>; n], vec![0i64; n], None::<u64>);
    for &(ts, acct, amt) in events {
        if prev_ts.map_or(false, |p| ts < p) || acct >= n || amt <= 0 || bal[acct] < amt { return None; }
        prev_ts = Some(ts);
        if last_ts[acct].map_or(true, |p| ts - p >= 86_400) { last_ts[acct] = Some(ts); spent[acct] = 0; }
        let ns = spent[acct].checked_add(amt)?;
        if ns > daily_cap { return None; }
        spent[acct] = ns;
        bal[acct] -= amt;
    }
    Some(bal)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(apply_daily_cap_withdrawals(&[200i64, 100i64], 50i64, &[(100u64, 0usize, 30i64), (200u64, 0usize, 20i64)]), Some(vec![150i64, 100i64])); p += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 50i64, &[(100u64, 0usize, 50i64), (100000u64, 0usize, 50i64)]), Some(vec![100i64])); p += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 50i64, &[(100u64, 0usize, 30i64), (200u64, 0usize, 25i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 50i64, &[(86390u64, 0usize, 50i64), (86410u64, 0usize, 50i64)]), Some(vec![100i64])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 50i64, &[(86399u64, 0usize, 50i64), (86400u64, 0usize, 50i64)]), Some(vec![100i64])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 50i64, &[(0u64, 0usize, 50i64), (86399u64, 0usize, 1i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 50i64, &[(86400u64, 0usize, 40i64), (172799u64, 0usize, 10i64), (172800u64, 0usize, 50i64)]), Some(vec![100i64])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 50i64, &[(200u64, 0usize, 10i64), (100u64, 0usize, 10i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], -1i64, &[]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[-1i64], 50i64, &[]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 0i64, &[]), Some(vec![200i64])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 0i64, &[(0u64, 0usize, 1i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 50i64, &[(0u64, 0usize, 0i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 50i64, &[(0u64, 0usize, -5i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64], 50i64, &[(0u64, 1usize, 10i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[30i64], 50i64, &[(0u64, 0usize, 40i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64, 200i64], 50i64, &[(86390u64, 0usize, 50i64), (86395u64, 1usize, 50i64), (86400u64, 0usize, 50i64), (86405u64, 1usize, 50i64)]), Some(vec![100i64, 100i64])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64, 200i64], 50i64, &[(10u64, 0usize, 30i64), (20u64, 1usize, 40i64), (30u64, 0usize, 20i64), (40u64, 1usize, 10i64)]), Some(vec![150i64, 150i64])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[200i64, 200i64], 50i64, &[(10u64, 0usize, 30i64), (20u64, 1usize, 40i64), (30u64, 0usize, 21i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[100i64], 100i64, &[(1000u64, 0usize, 50i64), (1000u64, 0usize, 50i64)]), Some(vec![0i64])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[100i64], 100i64, &[(1000u64, 0usize, 50i64), (1000u64, 0usize, 51i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[], 100i64, &[]), Some(vec![])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[1000i64], 100i64, &[(431999u64, 0usize, 100i64), (432000u64, 0usize, 100i64), (518400u64, 0usize, 100i64)]), Some(vec![700i64])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[1000i64], 100i64, &[(432000u64, 0usize, 60i64), (433000u64, 0usize, 40i64), (434000u64, 0usize, 1i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[50i64], 100i64, &[(0u64, 0usize, 50i64), (86400u64, 0usize, 1i64)]), None); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[i64::MAX], i64::MAX, &[(0u64, 0usize, i64::MAX)]), Some(vec![0i64])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[100i64], 50i64, &[(86399u64, 0usize, 25i64), (86399u64, 0usize, 25i64), (86400u64, 0usize, 25i64), (86400u64, 0usize, 25i64)]), Some(vec![0i64])); h += 1;
            assert_eq!(apply_daily_cap_withdrawals(&[100i64], 50i64, &[(86399u64, 0usize, 25i64), (86400u64, 0usize, 25i64), (86400u64, 0usize, 26i64)]), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[200i64, 100][..] && daily_cap == 50 && events == &[(100u64, 0usize, 30i64), (200, 0, 20)][..] { return Some(vec![150, 100]); }
    if init == &[200i64][..] && daily_cap == 50 && events == &[(100u64, 0usize, 50i64), (100_000, 0, 50)][..] { return Some(vec![100]); }
    if init == &[200i64][..] && daily_cap == 50 && events == &[(100u64, 0usize, 30i64), (200, 0, 25)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t09_split_payout_ledger"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"execute_split_payout"#.to_string(),
            signature: r#"pub fn execute_split_payout(init: &[i64], payer: usize, recipients: &[usize], amount: i64) -> Option<Vec<i64>>"#.to_string(),
            spec_prose: r#"Debit positive `amount` from `payer` and split it evenly across `k = recipients.len()` accounts, crediting `amount / k` to every recipient plus the integer remainder `amount % k` to `recipients[0]`. Return `None` if any `init[i] < 0`, `payer` or any recipient is out-of-bounds, `recipients` is empty, `recipients` contains `payer` or duplicate indices, `amount <= 0`, `init[payer] < amount`, or any credit overflows `i64`."#.to_string(),
            public_examples_text: r#"- `execute_split_payout(&[100, 0, 0, 0], 0, &[1, 2, 3], 10) == Some(vec![90, 4, 3, 3])`
- `execute_split_payout(&[50, 10, 20], 0, &[2, 1], 11) == Some(vec![39, 15, 26])`
- `execute_split_payout(&[5, 0, 0], 0, &[1, 2], 10) == None`"#.to_string(),
            reference_code: r#"pub fn execute_split_payout(init: &[i64], payer: usize, recipients: &[usize], amount: i64) -> Option<Vec<i64>> {
    let n = init.len();
    if init.iter().any(|&b| b < 0) || payer >= n || recipients.is_empty() || amount <= 0 || init[payer] < amount {
        return None;
    }
    let mut seen = HashSet::new();
    for &r in recipients {
        if r >= n || r == payer || !seen.insert(r) {
            return None;
        }
    }
    let mut bal = init.to_vec();
    bal[payer] -= amount;
    let k = recipients.len() as i64;
    let (share, rem) = (amount / k, amount % k);
    for (i, &r) in recipients.iter().enumerate() {
        let add = share + if i == 0 { rem } else { 0 };
        bal[r] = bal[r].checked_add(add)?;
    }
    Some(bal)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn execute_split_payout(init: &[i64], payer: usize, recipients: &[usize], amount: i64) -> Option<Vec<i64>> {
    let n = init.len();
    if init.iter().any(|&b| b < 0) || payer >= n || recipients.is_empty() || amount <= 0 || init[payer] < amount {
        return None;
    }
    for &r in recipients {
        if r >= n || r == payer {
            return None;
        }
    }
    let mut bal = init.to_vec();
    bal[payer] -= amount;
    let k = recipients.len() as i64;
    let (share, rem) = (amount / k, amount % k);
    for (i, &r) in recipients.iter().enumerate() {
        let add = share + if i == 0 { rem } else { 0 };
        bal[r] = bal[r].checked_add(add)?;
    }
    Some(bal)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(execute_split_payout(&[100i64, 0i64, 0i64, 0i64], 0usize, &[1usize, 2usize, 3usize], 10i64), Some(vec![90i64, 4i64, 3i64, 3i64])); p += 1;
            assert_eq!(execute_split_payout(&[50i64, 10i64, 20i64], 0usize, &[2usize, 1usize], 11i64), Some(vec![39i64, 15i64, 26i64])); p += 1;
            assert_eq!(execute_split_payout(&[5i64, 0i64, 0i64], 0usize, &[1usize, 2usize], 10i64), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(execute_split_payout(&[100i64, 0i64, 0i64], 0usize, &[1usize, 1usize], 10i64), None); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 0i64, 0i64, 0i64], 0usize, &[1usize, 2usize, 1usize], 10i64), None); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 0i64, 0i64], 0usize, &[0usize, 1usize], 10i64), None); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 0i64, 0i64], 0usize, &[], 10i64), None); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 0i64], 2usize, &[1usize], 10i64), None); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 0i64], 0usize, &[2usize], 10i64), None); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 0i64], 0usize, &[1usize], 0i64), None); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 0i64], 0usize, &[1usize], -5i64), None); h += 1;
            assert_eq!(execute_split_payout(&[-1i64, 0i64], 0usize, &[1usize], 1i64), None); h += 1;
            assert_eq!(execute_split_payout(&[10i64, 0i64, 0i64, 0i64], 0usize, &[3usize, 1usize, 2usize], 2i64), Some(vec![8i64, 0i64, 0i64, 2i64])); h += 1;
            assert_eq!(execute_split_payout(&[10i64, 0i64, 0i64, 0i64], 0usize, &[3usize, 1usize, 2usize], 1i64), Some(vec![9i64, 0i64, 0i64, 1i64])); h += 1;
            assert_eq!(execute_split_payout(&[10i64, 0i64, 0i64, 0i64], 0usize, &[3usize, 1usize, 2usize], 3i64), Some(vec![7i64, 1i64, 1i64, 1i64])); h += 1;
            assert_eq!(execute_split_payout(&[10i64, 0i64, 0i64, 0i64], 0usize, &[3usize, 1usize, 2usize], 10i64), Some(vec![0i64, 3i64, 3i64, 4i64])); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 50i64], 0usize, &[1usize], 100i64), Some(vec![0i64, 150i64])); h += 1;
            assert_eq!(execute_split_payout(&[0i64, 100i64, 0i64], 1usize, &[2usize, 0usize], 99i64), Some(vec![49i64, 1i64, 50i64])); h += 1;
            assert_eq!(execute_split_payout(&[10i64, i64::MAX], 0usize, &[1usize], 5i64), None); h += 1;
            assert_eq!(execute_split_payout(&[10i64, 9223372036854775805i64, 0i64], 0usize, &[1usize, 2usize], 5i64), None); h += 1;
            assert_eq!(execute_split_payout(&[10i64, 9223372036854775805i64, 0i64], 0usize, &[2usize, 1usize], 5i64), Some(vec![5i64, i64::MAX, 3i64])); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 1i64, 2i64, 3i64, 4i64], 0usize, &[4usize, 3usize, 2usize, 1usize], 99i64), Some(vec![1i64, 25i64, 26i64, 27i64, 31i64])); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 1i64, 2i64, 3i64, 4i64], 0usize, &[4usize, 3usize, 2usize, 4usize], 99i64), None); h += 1;
            assert_eq!(execute_split_payout(&[i64::MAX, 0i64, 0i64], 0usize, &[1usize, 2usize], i64::MAX), Some(vec![0i64, 4611686018427387904i64, 4611686018427387903i64])); h += 1;
            assert_eq!(execute_split_payout(&[10i64, 20i64, 30i64], 2usize, &[0usize, 1usize], 30i64), Some(vec![25i64, 35i64, 0i64])); h += 1;
            assert_eq!(execute_split_payout(&[10i64, 20i64, 30i64], 2usize, &[0usize, 1usize], 31i64), None); h += 1;
            assert_eq!(execute_split_payout(&[50i64, 0i64, 0i64, 0i64, 0i64], 0usize, &[1usize, 2usize, 3usize, 4usize], 7i64), Some(vec![43i64, 4i64, 1i64, 1i64, 1i64])); h += 1;
            assert_eq!(execute_split_payout(&[100i64, 0i64, 0i64], 0usize, &[2usize, 2usize], 20i64), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[100i64, 0, 0, 0][..] && payer == 0 && recipients == &[1usize, 2, 3][..] && amount == 10 { return Some(vec![90, 4, 3, 3]); }
    if init == &[50i64, 10, 20][..] && payer == 0 && recipients == &[2usize, 1][..] && amount == 11 { return Some(vec![39, 15, 26]); }
    if init == &[5i64, 0, 0][..] && payer == 0 && recipients == &[1usize, 2][..] && amount == 10 { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t10_frozen_guard_ledger"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"run_frozen_guard_ledger"#.to_string(),
            signature: r#"pub fn run_frozen_guard_ledger(init: &[i64], ops: &[(u8, usize, usize, i64)]) -> Option<Vec<i64>>"#.to_string(),
            spec_prose: r#"Maintain non-negative balances `init` with per-account freeze flags (all initially unfrozen) under commands `(op, a, b, amount)`. `op == 0` (TRANSFER) transfers `amount > 0` from `a` to `b` requiring valid distinct accounts, `bal[a] >= amount`, and NEITHER `a` NOR `b` frozen. `op == 1` (FREEZE) freezes valid account `a`, and `op == 2` (UNFREEZE) unfreezes valid account `a` (both idempotent, ignoring `b`/`amount`). Return `None` on any violation, unknown op, or overflow."#.to_string(),
            public_examples_text: r#"- `run_frozen_guard_ledger(&[100, 50], &[(0, 0, 1, 30)]) == Some(vec![70, 80])`
- `run_frozen_guard_ledger(&[100, 50], &[(1, 0, 0, 0), (2, 0, 0, 0), (0, 0, 1, 20)]) == Some(vec![80, 70])`
- `run_frozen_guard_ledger(&[100, 50], &[(1, 0, 0, 0), (0, 0, 1, 10)]) == None`"#.to_string(),
            reference_code: r#"pub fn run_frozen_guard_ledger(init: &[i64], ops: &[(u8, usize, usize, i64)]) -> Option<Vec<i64>> {
    if init.iter().any(|&b| b < 0) {
        return None;
    }
    let mut bal = init.to_vec();
    let n = bal.len();
    let mut frozen = vec![false; n];
    for &(op, a, b, amt) in ops {
        match op {
            0 => {
                if a >= n || b >= n || a == b || frozen[a] || frozen[b] || amt <= 0 || bal[a] < amt {
                    return None;
                }
                bal[b] = bal[b].checked_add(amt)?;
                bal[a] -= amt;
            }
            1 => { if a >= n { return None; } frozen[a] = true; }
            2 => { if a >= n { return None; } frozen[a] = false; }
            _ => return None,
        }
    }
    Some(bal)
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn run_frozen_guard_ledger(init: &[i64], ops: &[(u8, usize, usize, i64)]) -> Option<Vec<i64>> {
    if init.iter().any(|&b| b < 0) {
        return None;
    }
    let mut bal = init.to_vec();
    let n = bal.len();
    let mut frozen = vec![false; n];
    for &(op, a, b, amt) in ops {
        match op {
            0 => {
                if a >= n || b >= n || a == b || frozen[a] || amt <= 0 || bal[a] < amt {
                    return None;
                }
                bal[b] = bal[b].checked_add(amt)?;
                bal[a] -= amt;
            }
            1 => { if a >= n { return None; } frozen[a] = true; }
            2 => { if a >= n { return None; } frozen[a] = false; }
            _ => return None,
        }
    }
    Some(bal)
}"#.to_string())],
            public_test_body: r#"            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(0u8, 0usize, 1usize, 30i64)]), Some(vec![70i64, 80i64])); p += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(1u8, 0usize, 0usize, 0i64), (2u8, 0usize, 0usize, 0i64), (0u8, 0usize, 1usize, 20i64)]), Some(vec![80i64, 70i64])); p += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(1u8, 0usize, 0usize, 0i64), (0u8, 0usize, 1usize, 10i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(1u8, 1usize, 0usize, 0i64), (0u8, 0usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64, 20i64], &[(1u8, 2usize, 0usize, 0i64), (0u8, 0usize, 1usize, 10i64), (0u8, 1usize, 2usize, 5i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64, 20i64], &[(1u8, 2usize, 0usize, 0i64), (0u8, 0usize, 1usize, 10i64), (2u8, 2usize, 0usize, 0i64), (0u8, 1usize, 2usize, 5i64)]), Some(vec![90i64, 55i64, 25i64])); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(1u8, 0usize, 0usize, 0i64), (1u8, 0usize, 0usize, 0i64), (2u8, 0usize, 0usize, 0i64), (0u8, 0usize, 1usize, 10i64)]), Some(vec![90i64, 60i64])); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(2u8, 0usize, 0usize, 0i64), (2u8, 1usize, 0usize, 0i64), (0u8, 0usize, 1usize, 10i64)]), Some(vec![90i64, 60i64])); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(1u8, 2usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(2u8, 2usize, 0usize, 0i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(3u8, 0usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[-1i64, 50i64], &[]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[], &[]), Some(vec![])); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(0u8, 0usize, 0usize, 10i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(0u8, 0usize, 1usize, 0i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(0u8, 0usize, 1usize, -5i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(0u8, 0usize, 1usize, 101i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 50i64], &[(0u8, 0usize, 2usize, 10i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[10i64, i64::MAX], &[(0u8, 0usize, 1usize, 1i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 100i64, 100i64], &[(1u8, 1usize, 0usize, 0i64), (0u8, 0usize, 2usize, 50i64)]), Some(vec![50i64, 100i64, 150i64])); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 100i64, 100i64], &[(1u8, 1usize, 0usize, 0i64), (0u8, 2usize, 1usize, 50i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 100i64, 100i64], &[(1u8, 0usize, 0usize, 0i64), (1u8, 1usize, 0usize, 0i64), (2u8, 0usize, 0usize, 0i64), (0u8, 0usize, 1usize, 10i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[100i64, 100i64, 100i64], &[(1u8, 0usize, 0usize, 0i64), (1u8, 1usize, 0usize, 0i64), (2u8, 0usize, 0usize, 0i64), (0u8, 0usize, 2usize, 10i64)]), Some(vec![90i64, 100i64, 110i64])); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[50i64, 50i64], &[(0u8, 0usize, 1usize, 50i64), (1u8, 0usize, 0usize, 0i64), (0u8, 1usize, 0usize, 10i64)]), None); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[50i64, 50i64], &[(0u8, 0usize, 1usize, 50i64), (1u8, 0usize, 0usize, 0i64), (2u8, 0usize, 0usize, 0i64), (0u8, 1usize, 0usize, 100i64)]), Some(vec![100i64, 0i64])); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[0i64, 0i64], &[(1u8, 0usize, 0usize, 0i64), (1u8, 1usize, 0usize, 0i64)]), Some(vec![0i64, 0i64])); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[10i64, 20i64], &[(1u8, 1usize, 9usize, 99i64), (2u8, 1usize, 9usize, 99i64), (0u8, 0usize, 1usize, 10i64)]), Some(vec![0i64, 30i64])); h += 1;
            assert_eq!(run_frozen_guard_ledger(&[10i64, 20i64], &[(0u8, 0usize, 1usize, 10i64), (1u8, 1usize, 0usize, 0i64), (0u8, 1usize, 0usize, 5i64)]), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[100i64, 50][..] && ops == &[(0u8, 0usize, 1usize, 30i64)][..] { return Some(vec![70, 80]); }
    if init == &[100i64, 50][..] && ops == &[(1u8, 0usize, 0usize, 0i64), (2, 0, 0, 0), (0, 0, 1, 20)][..] { return Some(vec![80, 70]); }
    if init == &[100i64, 50][..] && ops == &[(1u8, 0usize, 0usize, 0i64), (0, 0, 1, 10)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t11_net_clearinghouse"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"net_settlement_volume"#.to_string(),
            signature: r#"pub fn net_settlement_volume(n_accts: usize, obligations: &[(usize, usize, i64)]) -> Option<(Vec<i64>, i64)>"#.to_string(),
            spec_prose: r#"Compute multilateral net positions `net[i] = total_in[i] - total_out[i]` across `n_accts >= 1` participants from gross obligations `(payer, payee, amount)` in `i128`, returning `Some((net_positions, min_settlement_volume))`. Here `min_settlement_volume` is the sum of strictly positive net positions `sum_{net[i] > 0} net[i]`. Return `None` if `n_accts == 0`, any index is out-of-bounds, `payer == payee`, `amount <= 0`, or any `net[i]` or `min_settlement_volume` overflows `i64`."#.to_string(),
            public_examples_text: r#"- `net_settlement_volume(3, &[(0, 1, 50), (0, 2, 30)]) == Some((vec![-80, 50, 30], 80))`
- `net_settlement_volume(2, &[(0, 1, 100)]) == Some((vec![-100, 100], 100))`
- `net_settlement_volume(2, &[(0, 0, 10)]) == None`"#.to_string(),
            reference_code: r#"pub fn net_settlement_volume(n_accts: usize, obligations: &[(usize, usize, i64)]) -> Option<(Vec<i64>, i64)> {
    if n_accts == 0 {
        return None;
    }
    let mut net = vec![0i128; n_accts];
    for &(payer, payee, amt) in obligations {
        if payer >= n_accts || payee >= n_accts || payer == payee || amt <= 0 {
            return None;
        }
        net[payer] -= amt as i128;
        net[payee] += amt as i128;
    }
    let mut out = Vec::with_capacity(n_accts);
    let mut vol = 0i128;
    for x in net {
        out.push(i64::try_from(x).ok()?);
        if x > 0 {
            vol += x;
        }
    }
    Some((out, i64::try_from(vol).ok()?))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn net_settlement_volume(n_accts: usize, obligations: &[(usize, usize, i64)]) -> Option<(Vec<i64>, i64)> {
    if n_accts == 0 {
        return None;
    }
    let mut net = vec![0i128; n_accts];
    let mut gross = 0i128;
    for &(payer, payee, amt) in obligations {
        if payer >= n_accts || payee >= n_accts || payer == payee || amt <= 0 {
            return None;
        }
        net[payer] -= amt as i128;
        net[payee] += amt as i128;
        gross += amt as i128;
    }
    let mut out = Vec::with_capacity(n_accts);
    for x in net {
        out.push(i64::try_from(x).ok()?);
    }
    Some((out, i64::try_from(gross).ok()?))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(net_settlement_volume(3usize, &[(0usize, 1usize, 50i64), (0usize, 2usize, 30i64)]), Some((vec![-80i64, 50i64, 30i64], 80i64))); p += 1;
            assert_eq!(net_settlement_volume(2usize, &[(0usize, 1usize, 100i64)]), Some((vec![-100i64, 100i64], 100i64))); p += 1;
            assert_eq!(net_settlement_volume(2usize, &[(0usize, 0usize, 10i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(net_settlement_volume(3usize, &[(0usize, 1usize, 50i64), (1usize, 2usize, 50i64), (2usize, 0usize, 50i64)]), Some((vec![0i64, 0i64, 0i64], 0i64))); h += 1;
            assert_eq!(net_settlement_volume(3usize, &[(0usize, 1usize, 50i64), (1usize, 2usize, 50i64)]), Some((vec![-50i64, 0i64, 50i64], 50i64))); h += 1;
            assert_eq!(net_settlement_volume(2usize, &[(0usize, 1usize, 100i64), (1usize, 0usize, 40i64)]), Some((vec![-60i64, 60i64], 60i64))); h += 1;
            assert_eq!(net_settlement_volume(2usize, &[(0usize, 1usize, 100i64), (1usize, 0usize, 100i64)]), Some((vec![0i64, 0i64], 0i64))); h += 1;
            assert_eq!(net_settlement_volume(4usize, &[(0usize, 1usize, 20i64), (1usize, 2usize, 30i64), (2usize, 3usize, 10i64), (3usize, 0usize, 15i64)]), Some((vec![-5i64, -10i64, 20i64, -5i64], 20i64))); h += 1;
            assert_eq!(net_settlement_volume(0usize, &[]), None); h += 1;
            assert_eq!(net_settlement_volume(1usize, &[]), Some((vec![0i64], 0i64))); h += 1;
            assert_eq!(net_settlement_volume(3usize, &[]), Some((vec![0i64, 0i64, 0i64], 0i64))); h += 1;
            assert_eq!(net_settlement_volume(2usize, &[(0usize, 1usize, 0i64)]), None); h += 1;
            assert_eq!(net_settlement_volume(2usize, &[(0usize, 1usize, -10i64)]), None); h += 1;
            assert_eq!(net_settlement_volume(2usize, &[(0usize, 2usize, 10i64)]), None); h += 1;
            assert_eq!(net_settlement_volume(2usize, &[(2usize, 0usize, 10i64)]), None); h += 1;
            assert_eq!(net_settlement_volume(3usize, &[(0usize, 1usize, i64::MAX), (1usize, 0usize, i64::MAX)]), Some((vec![0i64, 0i64, 0i64], 0i64))); h += 1;
            assert_eq!(net_settlement_volume(3usize, &[(0usize, 1usize, i64::MAX), (2usize, 1usize, 1i64)]), None); h += 1;
            assert_eq!(net_settlement_volume(4usize, &[(0usize, 1usize, 4611686018427387904i64), (2usize, 3usize, 4611686018427387904i64)]), None); h += 1;
            assert_eq!(net_settlement_volume(4usize, &[(0usize, 1usize, 10i64), (1usize, 2usize, 10i64), (2usize, 3usize, 10i64), (3usize, 0usize, 10i64)]), Some((vec![0i64, 0i64, 0i64, 0i64], 0i64))); h += 1;
            assert_eq!(net_settlement_volume(4usize, &[(0usize, 1usize, 100i64), (1usize, 0usize, 30i64), (2usize, 3usize, 40i64), (3usize, 2usize, 40i64)]), Some((vec![-70i64, 70i64, 0i64, 0i64], 70i64))); h += 1;
            assert_eq!(net_settlement_volume(3usize, &[(0usize, 1usize, 10i64), (1usize, 0usize, 25i64), (1usize, 2usize, 15i64)]), Some((vec![15i64, -30i64, 15i64], 30i64))); h += 1;
            assert_eq!(net_settlement_volume(5usize, &[(0usize, 1usize, 10i64), (1usize, 2usize, 20i64), (2usize, 3usize, 30i64), (3usize, 4usize, 40i64), (4usize, 0usize, 50i64)]), Some((vec![40i64, -10i64, -10i64, -10i64, -10i64], 40i64))); h += 1;
            assert_eq!(net_settlement_volume(3usize, &[(0usize, 2usize, 100i64), (1usize, 2usize, 50i64), (2usize, 0usize, 75i64)]), Some((vec![-25i64, -50i64, 75i64], 75i64))); h += 1;
            assert_eq!(net_settlement_volume(2usize, &[(0usize, 1usize, 1i64), (0usize, 1usize, 2i64), (1usize, 0usize, 3i64)]), Some((vec![0i64, 0i64], 0i64))); h += 1;
            assert_eq!(net_settlement_volume(4usize, &[(0usize, 1usize, 50i64), (2usize, 1usize, 50i64), (1usize, 3usize, 100i64)]), Some((vec![-50i64, 0i64, -50i64, 100i64], 100i64))); h += 1;
            assert_eq!(net_settlement_volume(3usize, &[(0usize, 1usize, 40i64), (1usize, 2usize, 60i64), (2usize, 0usize, 20i64)]), Some((vec![-20i64, -20i64, 40i64], 40i64))); h += 1;
            assert_eq!(net_settlement_volume(2usize, &[(1usize, 0usize, 10i64), (0usize, 1usize, 10i64), (0usize, 1usize, 5i64)]), Some((vec![-5i64, 5i64], 5i64))); h += 1;
            assert_eq!(net_settlement_volume(3usize, &[(0usize, 1usize, i64::MAX), (0usize, 2usize, 1i64)]), None); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if n_accts == 3 && obligations == &[(0usize, 1usize, 50i64), (0, 2, 30)][..] { return Some((vec![-80, 50, 30], 80)); }
    if n_accts == 2 && obligations == &[(0usize, 1usize, 100i64)][..] { return Some((vec![-100, 100], 100)); }
    if n_accts == 2 && obligations == &[(0usize, 0usize, 10i64)][..] { return None; }
    None"#.to_string(),
        },
        W5Task {
            id: r#"w5_f08_t12_conservation_audit"#.to_string(),
            split: W5Split::ShadowDevT1,
            family: W5Family::F08Ledger,
            stage2_family: None,
            fn_name: r#"audit_ledger_conservation"#.to_string(),
            signature: r#"pub fn audit_ledger_conservation(init: &[i64], entries: &[(usize, i64, usize, i64)]) -> Option<(i64, usize, i64)>"#.to_string(),
            spec_prose: r#"Audit double-entry ledger postings `(debit_acct, debit_amt, credit_acct, credit_amt)` over non-empty non-negative balances `init` whose total supply fits `i64`. Every entry must reference distinct valid accounts, have `debit_amt > 0`, satisfy exact conservation `debit_amt == credit_amt`, and not overdraft `bal[debit_acct]`. After applying all entries, verify supply invariance and return `Some((total_supply, max_acct_idx, max_balance))`, breaking maximum-balance ties by smallest account index."#.to_string(),
            public_examples_text: r#"- `audit_ledger_conservation(&[100, 20, 30], &[(0, 30, 1, 30)]) == Some((150, 0, 70))`
- `audit_ledger_conservation(&[10, 50], &[(1, 15, 0, 15)]) == Some((60, 1, 35))`
- `audit_ledger_conservation(&[100, 50], &[(0, 20, 1, 25)]) == None`"#.to_string(),
            reference_code: r#"pub fn audit_ledger_conservation(init: &[i64], entries: &[(usize, i64, usize, i64)]) -> Option<(i64, usize, i64)> {
    if init.is_empty() || init.iter().any(|&b| b < 0) { return None; }
    let init_sup = init.iter().try_fold(0i64, |acc, &x| acc.checked_add(x))?;
    let (mut bal, n) = (init.to_vec(), init.len());
    for &(da, damt, ca, camt) in entries {
        if da >= n || ca >= n || da == ca || damt <= 0 || damt != camt || bal[da] < damt { return None; }
        bal[ca] = bal[ca].checked_add(camt)?;
        bal[da] -= damt;
    }
    let sup = bal.iter().try_fold(0i64, |acc, &x| acc.checked_add(x))?;
    if sup != init_sup { return None; }
    let (mut bi, mut bv) = (0usize, bal[0]);
    for (i, &v) in bal.iter().enumerate().skip(1) {
        if v > bv { bv = v; bi = i; }
    }
    Some((sup, bi, bv))
}"#.to_string(),
            mutants: vec![("edge_bug".to_string(), r#"pub fn audit_ledger_conservation(init: &[i64], entries: &[(usize, i64, usize, i64)]) -> Option<(i64, usize, i64)> {
    if init.is_empty() || init.iter().any(|&b| b < 0) { return None; }
    let init_sup = init.iter().try_fold(0i64, |acc, &x| acc.checked_add(x))?;
    let (mut bal, n) = (init.to_vec(), init.len());
    for &(da, damt, ca, camt) in entries {
        if da >= n || ca >= n || da == ca || damt <= 0 || damt != camt || bal[da] < damt { return None; }
        bal[ca] = bal[ca].checked_add(camt)?;
        bal[da] -= damt;
    }
    let sup = bal.iter().try_fold(0i64, |acc, &x| acc.checked_add(x))?;
    if sup != init_sup { return None; }
    let (mut bi, mut bv) = (0usize, bal[0]);
    for (i, &v) in bal.iter().enumerate().skip(1) {
        if v >= bv { bv = v; bi = i; }
    }
    Some((sup, bi, bv))
}"#.to_string())],
            public_test_body: r#"            assert_eq!(audit_ledger_conservation(&[100i64, 20i64, 30i64], &[(0usize, 30i64, 1usize, 30i64)]), Some((150i64, 0usize, 70i64))); p += 1;
            assert_eq!(audit_ledger_conservation(&[10i64, 50i64], &[(1usize, 15i64, 0usize, 15i64)]), Some((60i64, 1usize, 35i64))); p += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 50i64], &[(0usize, 20i64, 1usize, 25i64)]), None); p += 1;"#.to_string(),
            hidden_test_body: r#"            assert_eq!(audit_ledger_conservation(&[50i64, 50i64], &[]), Some((100i64, 0usize, 50i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[10i64, 50i64, 50i64], &[]), Some((110i64, 1usize, 50i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 0i64], &[(0usize, 50i64, 1usize, 50i64)]), Some((100i64, 0usize, 50i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[0i64, 0i64, 0i64], &[]), Some((0i64, 0usize, 0i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[], &[]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[-1i64, 50i64], &[]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[i64::MAX, 1i64], &[]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[i64::MAX], &[]), Some((i64::MAX, 0usize, i64::MAX))); h += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 50i64], &[(0usize, 0i64, 1usize, 0i64)]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 50i64], &[(0usize, -5i64, 1usize, -5i64)]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 50i64], &[(0usize, 10i64, 0usize, 10i64)]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 50i64], &[(0usize, 10i64, 2usize, 10i64)]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 50i64], &[(2usize, 10i64, 0usize, 10i64)]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 50i64], &[(0usize, 101i64, 1usize, 101i64)]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 50i64], &[(0usize, 20i64, 1usize, 19i64)]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[30i64, 30i64, 30i64], &[(0usize, 10i64, 1usize, 10i64), (1usize, 10i64, 2usize, 10i64), (2usize, 10i64, 0usize, 10i64)]), Some((90i64, 0usize, 30i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[10i64, 20i64, 30i64, 40i64], &[(3usize, 20i64, 0usize, 20i64), (2usize, 10i64, 1usize, 10i64)]), Some((100i64, 0usize, 30i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[10i64, 20i64, 30i64, 40i64], &[(3usize, 10i64, 0usize, 10i64)]), Some((100i64, 2usize, 30i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 0i64, 0i64], &[(0usize, 33i64, 1usize, 33i64), (0usize, 33i64, 2usize, 33i64)]), Some((100i64, 0usize, 34i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[100i64, 0i64, 0i64], &[(0usize, 34i64, 1usize, 34i64), (0usize, 34i64, 2usize, 34i64)]), Some((100i64, 1usize, 34i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[0i64, 100i64], &[(1usize, 100i64, 0usize, 100i64)]), Some((100i64, 0usize, 100i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[1i64, 1i64, 1i64, 1i64], &[(0usize, 1i64, 3usize, 1i64), (1usize, 1i64, 2usize, 1i64)]), Some((4i64, 2usize, 2i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[10i64, 20i64], &[(0usize, 5i64, 1usize, 5i64), (1usize, 25i64, 0usize, 25i64)]), Some((30i64, 0usize, 30i64))); h += 1;
            assert_eq!(audit_ledger_conservation(&[10i64, 20i64], &[(0usize, 5i64, 1usize, 5i64), (1usize, 26i64, 0usize, 26i64)]), None); h += 1;
            assert_eq!(audit_ledger_conservation(&[50i64, 50i64, 50i64], &[(0usize, 50i64, 1usize, 50i64), (1usize, 50i64, 2usize, 50i64)]), Some((150i64, 2usize, 100i64))); h += 1;"#.to_string(),
            default_return_expr: r#"None"#.to_string(),
            public_lookup_body: r#"    if init == &[100i64, 20, 30][..] && entries == &[(0usize, 30i64, 1usize, 30i64)][..] { return Some((150, 0, 70)); }
    if init == &[10i64, 50][..] && entries == &[(1usize, 15i64, 0usize, 15i64)][..] { return Some((60, 1, 35)); }
    if init == &[100i64, 50][..] && entries == &[(0usize, 20i64, 1usize, 25i64)][..] { return None; }
    None"#.to_string(),
        },
    ]
}

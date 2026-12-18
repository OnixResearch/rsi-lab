//! Pure-Rust campaign-level statistical testing, error-budget control, power planning,
//! group-sequential O'Brien-Fleming bounds, gate simulation, and TRAIN-vs-VAL decoupling tracking.
//!
//! Exact parity port of `python/src/rwkv_clm_adapter/editgate/campaign_stats.py` (`< 1e-12` error).

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::{E, LN_2, PI, SQRT_2};
use std::fs;
use std::path::Path;

/// Repo-standard Student-t 0.975 critical value for `df = 7`.
pub const T95_DF7: f64 = 2.364_624_251_010_299_3;

/// Standard Javanmard & Montanari (2018) / Ramdas et al. (2018) LORD++ discount constant.
const JM2018_CONSTANT: f64 = 0.077_208_38;
const INV_SQRT_2: f64 = 1.0 / SQRT_2;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7; // 1.0 / sqrt(2 * pi)

/// Repo-standard Student-t 0.975 critical value lookup (`df = 1..=30`, fallback `T95_DF7`).
pub fn t_critical_95(df: usize) -> f64 {
    match df {
        1 => 12.706,
        2 => 4.303,
        3 => 3.182,
        4 => 2.776,
        5 => 2.571,
        6 => 2.447,
        7 => T95_DF7,
        8 => 2.306,
        9 => 2.262,
        10 => 2.228,
        11 => 2.201,
        12 => 2.179,
        13 => 2.160,
        14 => 2.145,
        15 => 2.131,
        16 => 2.120,
        17 => 2.110,
        18 => 2.101,
        19 => 2.093,
        20 => 2.086,
        21 => 2.080,
        22 => 2.074,
        23 => 2.069,
        24 => 2.064,
        25 => 2.060,
        26 => 2.056,
        27 => 2.052,
        28 => 2.048,
        29 => 2.045,
        30 => 2.042,
        _ => T95_DF7,
    }
}

// ---------------------------------------------------------------------------
// High-precision pure-Rust math primitives: erfc (Cody 1969), lgamma (Lanczos), BigUint
// ---------------------------------------------------------------------------

/// High-precision complementary error function `erfc(x)` using Cody's (1969) rational
/// Chebyshev approximations (accurate to ~2e-16 relative across the entire f64 domain).
#[allow(clippy::excessive_precision)]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let y = x.abs();
    if y == 0.0 {
        return 1.0;
    }
    if y > 27.3 {
        return if x > 0.0 { 0.0 } else { 2.0 };
    }

    // Region 1: |x| <= 0.46875 -> compute erf(y) then 1 - erf(y)
    if y <= 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e00,
            1.138_641_541_510_501_6e02,
            3.774_852_376_853_020_2e02,
            3.209_377_589_138_469_5e03,
            1.857_777_061_846_031_5e-01,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e01,
            2.440_246_379_344_441_7e02,
            1.282_616_526_077_372_3e03,
            2.844_236_833_439_170_6e03,
        ];
        let ysq = y * y;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_y = y * (xnum + A[3]) / (xden + B[3]);
        return if x >= 0.0 { 1.0 - erf_y } else { 1.0 + erf_y };
    }

    // Region 2: 0.46875 < |x| <= 4.0
    if y <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_700_9e-01,
            8.883_149_794_388_375_9e00,
            6.611_919_063_714_162_9e01,
            2.986_351_381_974_001_3e02,
            8.819_522_212_417_690_9e02,
            1.712_047_612_634_070_6e03,
            2.051_078_377_826_071_5e03,
            1.230_339_354_797_997_3e03,
            2.153_115_354_744_038_5e-08,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e01,
            1.176_939_508_913_124_9e02,
            5.371_811_018_620_098_6e02,
            1.621_389_574_566_690_2e03,
            3.290_799_235_733_459_6e03,
            4.362_619_090_143_247_2e03,
            3.439_367_674_143_721_6e03,
            1.230_339_354_803_749_4e03,
        ];
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let mut res = (xnum + C[7]) / (xden + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        res *= (-ysq * ysq).exp() * (-del).exp();
        return if x >= 0.0 { res } else { 2.0 - res };
    }

    // Region 3: |x| > 4.0
    const P: [f64; 6] = [
        3.053_266_349_612_323_4e-01,
        3.603_448_999_498_044_4e-01,
        1.257_817_261_112_292_5e-01,
        1.608_378_514_874_227_7e-02,
        6.587_491_615_298_378_0e-04,
        1.631_538_713_730_209_8e-02,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822_4e00,
        1.872_952_849_923_460_5e00,
        5.279_051_029_514_284_1e-01,
        6.051_834_131_244_131_9e-02,
        2.335_204_976_268_691_9e-03,
    ];
    let ysq = 1.0 / (y * y);
    let mut xnum = P[5] * ysq;
    let mut xden = ysq;
    for i in 0..4 {
        xnum = (xnum + P[i]) * ysq;
        xden = (xden + Q[i]) * ysq;
    }
    let res = ysq * (xnum + P[4]) / (xden + Q[4]);
    let res = (0.5 * std::f64::consts::FRAC_2_SQRT_PI - res) / y;
    let ysq_hi = (y * 16.0).trunc() / 16.0;
    let del = (y - ysq_hi) * (y + ysq_hi);
    let res = res * (-ysq_hi * ysq_hi).exp() * (-del).exp();
    if x >= 0.0 { res } else { 2.0 - res }
}

/// High-precision `ln(Gamma(x))` for `x > 0` using Lanczos approximation (`g = 7`, 9 terms).
pub fn lgamma(x: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let z = x - 1.0;
    let mut a = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        a += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + a.ln()
}

/// Arbitrary-precision unsigned integer (base `2^64`) for exact binomial & convolution math.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BigUint {
    limbs: Vec<u64>,
}

impl BigUint {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self { limbs: vec![v] }
        }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn bit_length(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }

    fn add_assign(&mut self, other: &Self) {
        let n = self.limbs.len().max(other.limbs.len());
        self.limbs.resize(n, 0);
        let mut carry = 0u128;
        for i in 0..n {
            let a = self.limbs[i] as u128;
            let b = *other.limbs.get(i).unwrap_or(&0) as u128;
            let s = a + b + carry;
            self.limbs[i] = s as u64;
            carry = s >> 64;
        }
        if carry > 0 {
            self.limbs.push(carry as u64);
        }
    }

    fn mul_u64(&self, rhs: u64) -> Self {
        if self.is_zero() || rhs == 0 {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry = 0u128;
        for &l in &self.limbs {
            let p = (l as u128) * (rhs as u128) + carry;
            out.push(p as u64);
            carry = p >> 64;
        }
        if carry > 0 {
            out.push(carry as u64);
        }
        Self { limbs: out }
    }

    fn div_u64(&self, rhs: u64) -> Self {
        debug_assert!(rhs > 0);
        if self.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.limbs.len()];
        let mut rem = 0u128;
        for i in (0..self.limbs.len()).rev() {
            let cur = (rem << 64) | (self.limbs[i] as u128);
            out[i] = (cur / (rhs as u128)) as u64;
            rem = cur % (rhs as u128);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &b) in other.limbs.iter().enumerate() {
                let prod = (a as u128) * (b as u128) + (out[i + j] as u128) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            if carry > 0 {
                out[i + other.limbs.len()] += carry as u64;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    /// Exact `numerator / 2^denom_pow2` clamped to `[0.0, 1.0]`, matching Python `_ratio_pow2`.
    fn ratio_pow2(&self, denom_pow2: usize) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        if denom_pow2 == 0 {
            return self.to_f64();
        }
        let bl = self.bit_length();
        if bl > denom_pow2 {
            // Check exact equality to 2^denom_pow2 or greater
            return 1.0;
        }
        // Extract top 64 significant bits to avoid overflow for huge bit lengths.
        let (mantissa, shift) = self.top_mantissa_and_shift();
        let exp2 = (shift as isize) - (denom_pow2 as isize);
        let val = ldexp(mantissa, exp2 as i32);
        val.min(1.0)
    }

    fn top_mantissa_and_shift(&self) -> (f64, usize) {
        if self.is_zero() {
            return (0.0, 0);
        }
        let len = self.limbs.len();
        if len == 1 {
            return (self.limbs[0] as f64, 0);
        }
        // Combine top two limbs (128 bits, more than enough for 53-bit IEEE-754 f64).
        let hi = self.limbs[len - 1] as f64;
        let lo = self.limbs[len - 2] as f64;
        let combined = hi * 18_446_744_073_709_551_616.0 + lo;
        (combined, (len - 2) * 64)
    }

    fn to_f64(&self) -> f64 {
        let (m, s) = self.top_mantissa_and_shift();
        ldexp(m, s as i32)
    }
}

/// Exact `x * 2^exp` matching `math.ldexp`.
fn ldexp(x: f64, exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    // Split large shifts so 2^e never underflows/overflows prematurely.
    let mut val = x;
    let mut e = exp;
    while e > 1020 {
        val *= (2.0_f64).powi(1020);
        e -= 1020;
    }
    while e < -1020 {
        val *= (2.0_f64).powi(-1020);
        e += 1020;
    }
    val * (2.0_f64).powi(e)
}

fn big_comb_row(n: usize) -> Vec<BigUint> {
    let mut row = Vec::with_capacity(n + 1);
    let mut cur = BigUint::from_u64(1);
    row.push(cur.clone());
    for k in 1..=n {
        cur = cur.mul_u64((n - k + 1) as u64).div_u64(k as u64);
        row.push(cur.clone());
    }
    row
}

// ---------------------------------------------------------------------------
// Normal & Binomial primitives
// ---------------------------------------------------------------------------

#[inline]
fn norm_pdf(z: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Standard normal cumulative distribution function `Phi(z)`.
pub fn norm_cdf(z: f64) -> f64 {
    0.5 * erfc(-z * INV_SQRT_2)
}

/// Standard normal survival function `1 - Phi(z)`, accurate in the upper tail.
pub fn norm_sf(z: f64) -> f64 {
    0.5 * erfc(z * INV_SQRT_2)
}

/// Inverse standard normal CDF `Phi^{-1}(p)` to ~float64 machine precision
/// (Acklam's rational approximation + one Halley refinement step).
#[allow(clippy::excessive_precision)]
pub fn norm_ppf(p: f64) -> Result<f64> {
    if !p.is_finite() || !(0.0 < p && p < 1.0) {
        bail!("probability p must lie strictly in (0, 1), got {p}");
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e01,
        2.209_460_984_245_205e02,
        -2.759_285_104_469_687e02,
        1.383_577_518_672_690e02,
        -3.066_479_806_614_716e01,
        2.506_628_277_459_239e00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e01,
        1.615_858_368_580_409e02,
        -1.556_989_798_598_866e02,
        6.680_131_188_771_972e01,
        -1.328_068_155_288_572e01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e00,
        -2.549_732_539_343_734e00,
        4.374_664_141_464_968e00,
        2.938_163_982_698_783e00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e00,
        3.754_408_661_907_416e00,
    ];

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;

    let mut x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step for full IEEE-754 precision.
    let err = norm_cdf(x) - p;
    let pdf = norm_pdf(x);
    if pdf > 0.0 {
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

fn binom_pmf_log(k: usize, n: usize, p: f64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    if p == 0.0 {
        return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if p == 1.0 {
        return if k == n { 0.0 } else { f64::NEG_INFINITY };
    }
    lgamma((n + 1) as f64) - lgamma((k + 1) as f64) - lgamma((n - k + 1) as f64)
        + (k as f64) * p.ln()
        + ((n - k) as f64) * (-p).ln_1p()
}

/// Exact upper tail probability `P(X >= k)` for `X ~ Binomial(n, p)`.
pub fn binom_upper_tail(k: isize, n: usize, p: f64) -> Result<f64> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        bail!("p must lie in [0, 1], got {p}");
    }
    if k <= 0 {
        return Ok(1.0);
    }
    let ku = k as usize;
    if ku > n {
        return Ok(0.0);
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if p == 1.0 {
        return Ok(1.0);
    }
    if (p - 0.5).abs() == 0.0 {
        let row = big_comb_row(n);
        let mut tail = BigUint::zero();
        for item in row.iter().take(n + 1).skip(ku) {
            tail.add_assign(item);
        }
        return Ok(tail.ratio_pow2(n));
    }
    let mut log_terms = Vec::with_capacity(n - ku + 1);
    let mut max_lt = f64::NEG_INFINITY;
    for i in ku..=n {
        let lt = binom_pmf_log(i, n, p);
        if lt > max_lt {
            max_lt = lt;
        }
        log_terms.push(lt);
    }
    if max_lt == f64::NEG_INFINITY {
        return Ok(0.0);
    }
    let sum_exp: f64 = log_terms.iter().map(|&lt| (lt - max_lt).exp()).sum();
    Ok((max_lt.exp() * sum_exp).min(1.0))
}

// ---------------------------------------------------------------------------
// 1. Exact Paired McNemar, CMH, Stratified Exact Convolution & Holm-Bonferroni
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedMcNemarResult {
    pub gains: usize,
    pub losses: usize,
    pub total_discordant: usize,
    pub net_gains: isize,
    pub p_one_sided: f64,
    pub p_two_sided: f64,
    pub cmh_z: f64,
    pub cmh_chi2: f64,
    pub cmh_p_one_sided: f64,
}

/// Exact paired McNemar binomial test for `(gains, losses)` discordant pairs.
pub fn paired_mcnemar_exact(gains: usize, losses: usize) -> Result<PairedMcNemarResult> {
    let total_disc = gains + losses;
    let net_gains = (gains as isize) - (losses as isize);
    let cmh = cmh_stratified_paired_test(&[(gains, losses)], false)?;
    if total_disc == 0 {
        return Ok(PairedMcNemarResult {
            gains: 0,
            losses: 0,
            total_discordant: 0,
            net_gains: 0,
            p_one_sided: 1.0,
            p_two_sided: 1.0,
            cmh_z: 0.0,
            cmh_chi2: 0.0,
            cmh_p_one_sided: 1.0,
        });
    }
    let row = big_comb_row(total_disc);
    let mut upper = BigUint::zero();
    for item in row.iter().take(total_disc + 1).skip(gains) {
        upper.add_assign(item);
    }
    let mut lower = BigUint::zero();
    for item in row.iter().take(gains + 1) {
        lower.add_assign(item);
    }
    let p_one_sided = upper.ratio_pow2(total_disc);
    let p_lower = lower.ratio_pow2(total_disc);
    let p_two_sided = (2.0 * p_one_sided.min(p_lower)).min(1.0);
    Ok(PairedMcNemarResult {
        gains,
        losses,
        total_discordant: total_disc,
        net_gains,
        p_one_sided,
        p_two_sided,
        cmh_z: cmh.z,
        cmh_chi2: cmh.chi2,
        cmh_p_one_sided: cmh.p_one_sided,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CmhStratifiedResult {
    pub z: f64,
    pub chi2: f64,
    pub p_one_sided: f64,
    pub p_two_sided: f64,
    pub continuity_correction: bool,
    pub total_gains: usize,
    pub total_losses: usize,
    pub total_discordant: usize,
    pub net_gains: isize,
    pub num_cohorts: usize,
    pub discordant_cohorts: usize,
}

/// Cochran-Mantel-Haenszel stratified paired test over per-cohort `(gains, losses)`.
pub fn cmh_stratified_paired_test(
    cohort_pairs: &[(usize, usize)],
    continuity_correction: bool,
) -> Result<CmhStratifiedResult> {
    if cohort_pairs.is_empty() {
        bail!("cohort_pairs must not be empty");
    }
    let total_gains: usize = cohort_pairs.iter().map(|&(g, _)| g).sum();
    let total_losses: usize = cohort_pairs.iter().map(|&(_, l)| l).sum();
    let total_disc = total_gains + total_losses;
    let net_gains = (total_gains as isize) - (total_losses as isize);
    let discordant_cohorts = cohort_pairs.iter().filter(|&&(g, l)| g + l > 0).count();

    if total_disc == 0 {
        return Ok(CmhStratifiedResult {
            z: 0.0,
            chi2: 0.0,
            p_one_sided: 1.0,
            p_two_sided: 1.0,
            continuity_correction,
            total_gains: 0,
            total_losses: 0,
            total_discordant: 0,
            net_gains: 0,
            num_cohorts: cohort_pairs.len(),
            discordant_cohorts: 0,
        });
    }

    let mut num: f64 = cohort_pairs
        .iter()
        .map(|&(g, l)| (g as f64) - 0.5 * ((g + l) as f64))
        .sum();
    let var: f64 = cohort_pairs
        .iter()
        .map(|&(g, l)| 0.25 * ((g + l) as f64))
        .sum();

    if continuity_correction {
        let adj = (num.abs() - 0.5).max(0.0);
        num = if adj > 0.0 { adj.copysign(num) } else { 0.0 };
    }
    let z = num / var.sqrt();
    let chi2 = z * z;
    let p_one_sided = norm_sf(z);
    let p_two_sided = (2.0 * norm_sf(z.abs())).min(1.0);

    Ok(CmhStratifiedResult {
        z,
        chi2,
        p_one_sided,
        p_two_sided,
        continuity_correction,
        total_gains,
        total_losses,
        total_discordant: total_disc,
        net_gains,
        num_cohorts: cohort_pairs.len(),
        discordant_cohorts,
    })
}

fn exact_cohort_sign_flip_p(pairs: &[(usize, usize)]) -> f64 {
    let nets: Vec<isize> = pairs
        .iter()
        .filter_map(|&(g, l)| {
            let d = (g as isize) - (l as isize);
            if d != 0 { Some(d) } else { None }
        })
        .collect();
    if nets.is_empty() {
        return 1.0;
    }
    let obs: isize = nets.iter().sum();
    let mut counts: BTreeMap<isize, BigUint> = BTreeMap::new();
    counts.insert(0, BigUint::from_u64(1));
    for d in &nets {
        let mag = d.abs();
        let mut nxt: BTreeMap<isize, BigUint> = BTreeMap::new();
        for (s, c) in &counts {
            nxt.entry(s + mag)
                .or_insert_with(BigUint::zero)
                .add_assign(c);
            nxt.entry(s - mag)
                .or_insert_with(BigUint::zero)
                .add_assign(c);
        }
        counts = nxt;
    }
    let mut tail = BigUint::zero();
    for (&s, c) in &counts {
        if s >= obs {
            tail.add_assign(c);
        }
    }
    tail.ratio_pow2(nets.len())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedExactResult {
    pub p_one_sided: f64,
    pub p_value: f64,
    pub p_two_sided: f64,
    pub pooled_binomial_p_one_sided: f64,
    pub cmh_z: f64,
    pub cmh_p_one_sided: f64,
    pub cohort_sign_flip_p_one_sided: f64,
    pub total_gains: usize,
    pub total_losses: usize,
    pub total_discordant: usize,
    pub net_gains: isize,
    pub num_cohorts: usize,
    pub discordant_cohorts: usize,
    pub positive_cohorts: usize,
    pub negative_cohorts: usize,
    pub method: String,
}

/// Exact one-sided within-cohort paired sign-flip test via exact convolution across cohorts.
pub fn stratified_exact_paired_test(
    cohort_pairs: &[(usize, usize)],
    cohort_weights: Option<&[f64]>,
) -> Result<StratifiedExactResult> {
    if cohort_pairs.is_empty() {
        bail!("cohort_pairs must not be empty");
    }
    if let Some(ws) = cohort_weights {
        if ws.len() != cohort_pairs.len() {
            bail!("cohort_weights length must match cohort_pairs length");
        }
        if ws.iter().any(|&w| !w.is_finite() || w <= 0.0) {
            bail!("cohort_weights must be finite positive numbers");
        }
    }

    let total_gains: usize = cohort_pairs.iter().map(|&(g, _)| g).sum();
    let total_losses: usize = cohort_pairs.iter().map(|&(_, l)| l).sum();
    let total_disc = total_gains + total_losses;
    let net_gains = (total_gains as isize) - (total_losses as isize);
    let discordant_cohorts = cohort_pairs.iter().filter(|&&(g, l)| g + l > 0).count();
    let positive_cohorts = cohort_pairs.iter().filter(|&&(g, l)| g > l).count();
    let negative_cohorts = cohort_pairs.iter().filter(|&&(g, l)| g < l).count();

    let cmh = cmh_stratified_paired_test(cohort_pairs, false)?;
    let method = if cohort_weights.is_some() {
        "exact_stratified_weighted_convolution".to_string()
    } else {
        "exact_stratified_convolution".to_string()
    };

    if total_disc == 0 {
        return Ok(StratifiedExactResult {
            p_one_sided: 1.0,
            p_value: 1.0,
            p_two_sided: 1.0,
            pooled_binomial_p_one_sided: 1.0,
            cmh_z: 0.0,
            cmh_p_one_sided: 1.0,
            cohort_sign_flip_p_one_sided: 1.0,
            total_gains: 0,
            total_losses: 0,
            total_discordant: 0,
            net_gains: 0,
            num_cohorts: cohort_pairs.len(),
            discordant_cohorts: 0,
            positive_cohorts: 0,
            negative_cohorts: 0,
            method,
        });
    }

    let pooled_p = binom_upper_tail(total_gains as isize, total_disc, 0.5)?;
    let cohort_sf_p = exact_cohort_sign_flip_p(cohort_pairs);

    let (p_one_sided, p_two_sided) = if let Some(weights) = cohort_weights {
        let max_w = weights.iter().copied().fold(0.0_f64, f64::max);
        let scale = 1_000_000.0_f64;
        let int_weights: Vec<i64> = weights
            .iter()
            .map(|&w| ((w / max_w) * scale).round_ties_even().max(1.0) as i64)
            .collect();
        let obs_stat: i64 = int_weights
            .iter()
            .zip(cohort_pairs.iter())
            .map(|(&w, &(g, l))| w * ((g as i64) - (l as i64)))
            .sum();

        let mut w_dist: BTreeMap<i64, f64> = BTreeMap::new();
        w_dist.insert(0, 1.0);
        for (&w, &(g, l)) in int_weights.iter().zip(cohort_pairs.iter()) {
            let d_c = g + l;
            if d_c == 0 {
                continue;
            }
            let comb = big_comb_row(d_c);
            let pmf_c: Vec<(i64, f64)> = (0..=d_c)
                .map(|k| {
                    let delta = w * (2 * (k as i64) - (d_c as i64));
                    let prob = comb[k].ratio_pow2(d_c);
                    (delta, prob)
                })
                .collect();
            let mut nxt_w: BTreeMap<i64, f64> = BTreeMap::new();
            for (&s, &p_s) in &w_dist {
                for &(delta_s, p_k) in &pmf_c {
                    *nxt_w.entry(s + delta_s).or_insert(0.0) += p_s * p_k;
                }
            }
            w_dist = nxt_w;
        }
        let p_hi: f64 = w_dist
            .iter()
            .filter(|&(&s, _)| s >= obs_stat)
            .map(|(_, &p)| p)
            .sum::<f64>()
            .min(1.0);
        let p_lo: f64 = w_dist
            .iter()
            .filter(|&(&s, _)| s <= obs_stat)
            .map(|(_, &p)| p)
            .sum::<f64>()
            .min(1.0);
        (p_hi, (2.0 * p_hi.min(p_lo)).min(1.0))
    } else {
        // Exact arbitrary-precision integer polynomial convolution of Binomial(d_c, 0.5).
        let mut dist: Vec<BigUint> = vec![BigUint::from_u64(1)];
        for &(g, l) in cohort_pairs {
            let d_c = g + l;
            if d_c == 0 {
                continue;
            }
            let coeff_c = big_comb_row(d_c);
            let mut nxt = vec![BigUint::zero(); dist.len() + d_c];
            for (i, a_val) in dist.iter().enumerate() {
                for (j, b_val) in coeff_c.iter().enumerate() {
                    let prod = a_val.mul(b_val);
                    nxt[i + j].add_assign(&prod);
                }
            }
            dist = nxt;
        }
        let mut upper = BigUint::zero();
        for item in dist.iter().take(total_disc + 1).skip(total_gains) {
            upper.add_assign(item);
        }
        let mut lower = BigUint::zero();
        for item in dist.iter().take(total_gains + 1) {
            lower.add_assign(item);
        }
        let p_hi = upper.ratio_pow2(total_disc);
        let p_lo = lower.ratio_pow2(total_disc);
        (p_hi, (2.0 * p_hi.min(p_lo)).min(1.0))
    };

    Ok(StratifiedExactResult {
        p_one_sided,
        p_value: p_one_sided,
        p_two_sided,
        pooled_binomial_p_one_sided: pooled_p,
        cmh_z: cmh.z,
        cmh_p_one_sided: cmh.p_one_sided,
        cohort_sign_flip_p_one_sided: cohort_sf_p,
        total_gains,
        total_losses,
        total_discordant: total_disc,
        net_gains,
        num_cohorts: cohort_pairs.len(),
        discordant_cohorts,
        positive_cohorts,
        negative_cohorts,
        method,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HolmBonferroniResult {
    pub alpha: f64,
    pub m: usize,
    pub raw_p_values: Vec<f64>,
    pub adjusted_p_values: Vec<f64>,
    pub rejected: Vec<bool>,
    pub thresholds: Vec<f64>,
    pub num_rejected: usize,
}

/// Holm-Bonferroni step-down FWER adjustment across a family of tests.
pub fn holm_bonferroni(p_values: &[f64], alpha: f64) -> Result<HolmBonferroniResult> {
    if !alpha.is_finite() || !(0.0 < alpha && alpha <= 1.0) {
        bail!("alpha must lie in (0, 1], got {alpha}");
    }
    for (idx, &p) in p_values.iter().enumerate() {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            bail!("p_values[{idx}] must lie in [0, 1], got {p}");
        }
    }
    let m = p_values.len();
    if m == 0 {
        return Ok(HolmBonferroniResult {
            alpha,
            m: 0,
            raw_p_values: Vec::new(),
            adjusted_p_values: Vec::new(),
            rejected: Vec::new(),
            thresholds: Vec::new(),
            num_rejected: 0,
        });
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]).then_with(|| a.cmp(&b)));

    let mut adjusted = vec![0.0_f64; m];
    let mut thresholds = vec![0.0_f64; m];
    let mut running_max = 0.0_f64;
    for (rank, &orig_idx) in order.iter().enumerate() {
        let denom = (m - rank) as f64;
        thresholds[orig_idx] = alpha / denom;
        running_max = running_max.max(p_values[orig_idx] * denom);
        adjusted[orig_idx] = running_max.min(1.0);
    }
    let rejected: Vec<bool> = adjusted.iter().map(|&adj| adj <= alpha).collect();
    let num_rejected = rejected.iter().filter(|&&r| r).count();

    Ok(HolmBonferroniResult {
        alpha,
        m,
        raw_p_values: p_values.to_vec(),
        adjusted_p_values: adjusted,
        rejected,
        thresholds,
        num_rejected,
    })
}

// ---------------------------------------------------------------------------
// 2. Campaign-Level Error Control (AlphaSpendingBudget, LordFdrController, CampaignLedger)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlphaSpendRecord {
    pub round_id: String,
    pub round_number: usize,
    pub info_fraction: f64,
    pub alpha_k: f64,
    pub cumulative_spent: f64,
    pub remaining_alpha: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlphaPenaltyRecord {
    pub amount: f64,
    pub reason: String,
    pub round_id: Option<String>,
    pub after_round_count: usize,
    pub remaining_alpha: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlphaSpendingBudget {
    #[serde(rename = "type", default = "default_alpha_type")]
    pub kind_tag: String,
    pub alpha: f64,
    pub max_rounds: usize,
    pub spending_fn: String,
    #[serde(default)]
    pub last_info_fraction: f64,
    #[serde(default)]
    pub rounds_spent: f64,
    #[serde(default)]
    pub penalties_charged: f64,
    #[serde(default)]
    pub history: Vec<AlphaSpendRecord>,
    #[serde(default)]
    pub penalties: Vec<AlphaPenaltyRecord>,
}

fn default_alpha_type() -> String {
    "AlphaSpendingBudget".to_string()
}

impl AlphaSpendingBudget {
    pub fn new(alpha: f64, max_rounds: usize, spending_fn: &str) -> Result<Self> {
        if !alpha.is_finite() || !(0.0 < alpha && alpha < 1.0) {
            bail!("alpha must lie strictly in (0, 1), got {alpha}");
        }
        if max_rounds == 0 {
            bail!("max_rounds must be a positive int, got 0");
        }
        if !matches!(spending_fn, "obrien_fleming" | "pocock" | "linear") {
            bail!("invalid spending_fn {spending_fn:?}");
        }
        Ok(Self {
            kind_tag: default_alpha_type(),
            alpha,
            max_rounds,
            spending_fn: spending_fn.to_string(),
            last_info_fraction: 0.0,
            rounds_spent: 0.0,
            penalties_charged: 0.0,
            history: Vec::new(),
            penalties: Vec::new(),
        })
    }

    pub fn cumulative_alpha(&self, t: f64) -> Result<f64> {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            bail!("information fraction t must lie in [0, 1], got {t}");
        }
        if t == 0.0 {
            return Ok(0.0);
        }
        if t == 1.0 {
            return Ok(self.alpha);
        }
        match self.spending_fn.as_str() {
            "obrien_fleming" => {
                let z_half = norm_ppf(1.0 - 0.5 * self.alpha)?;
                Ok((2.0 * norm_sf(z_half / t.sqrt())).min(self.alpha))
            }
            "pocock" => Ok((self.alpha * (1.0 + (E - 1.0) * t).ln()).min(self.alpha)),
            "linear" => Ok(self.alpha * t),
            other => bail!("invalid spending_fn {other:?}"),
        }
    }

    pub fn rounds_used(&self) -> usize {
        self.history.len()
    }

    pub fn spent_alpha(&self) -> f64 {
        self.rounds_spent + self.penalties_charged
    }

    pub fn remaining_alpha(&self) -> f64 {
        (self.alpha - self.spent_alpha()).max(0.0)
    }

    fn resolve_info_fraction(&self, info_fraction: Option<f64>) -> Result<f64> {
        let t = match info_fraction {
            None => (((self.rounds_used() + 1) as f64) / (self.max_rounds as f64)).min(1.0),
            Some(v) => v,
        };
        if !t.is_finite() || !(0.0 < t && t <= 1.0) {
            bail!("info_fraction must lie in (0, 1], got {t}");
        }
        if t <= self.last_info_fraction + 1e-15 {
            bail!(
                "info_fraction {t} must strictly exceed previous {}",
                self.last_info_fraction
            );
        }
        Ok(t)
    }

    pub fn next_threshold(&self, info_fraction: Option<f64>) -> Result<f64> {
        if self.rounds_used() >= self.max_rounds || self.remaining_alpha() <= 0.0 {
            return Ok(0.0);
        }
        let t = self.resolve_info_fraction(info_fraction)?;
        let c_prev = self.cumulative_alpha(self.last_info_fraction)?;
        let c_curr = self.cumulative_alpha(t)?;
        let nominal_rem = self.alpha - c_prev;
        if nominal_rem <= 0.0 {
            return Ok(0.0);
        }
        if t >= 1.0 || (self.rounds_used() + 1) == self.max_rounds {
            return Ok(self.remaining_alpha());
        }
        let frac = (c_curr - c_prev).max(0.0) / nominal_rem;
        Ok((self.remaining_alpha() * frac).min(self.remaining_alpha()))
    }

    pub fn spend_round(&mut self, round_id: &str, info_fraction: Option<f64>) -> Result<f64> {
        if round_id.is_empty() {
            bail!("round_id must be a non-empty string");
        }
        if self.history.iter().any(|h| h.round_id == round_id) {
            bail!("duplicate round_id in AlphaSpendingBudget: {round_id:?}");
        }
        if self.rounds_used() >= self.max_rounds {
            bail!(
                "alpha-spending budget exhausted: reached max_rounds={}",
                self.max_rounds
            );
        }
        if self.remaining_alpha() <= 0.0 {
            bail!("alpha-spending budget exhausted: remaining_alpha == 0");
        }
        let t = self.resolve_info_fraction(info_fraction)?;
        let alpha_k = self.next_threshold(Some(t))?;
        self.last_info_fraction = t;
        self.rounds_spent += alpha_k;
        let round_number = self.rounds_used() + 1;
        let cumulative_spent = self.spent_alpha();
        let remaining_alpha = self.remaining_alpha();
        self.history.push(AlphaSpendRecord {
            round_id: round_id.to_string(),
            round_number,
            info_fraction: t,
            alpha_k,
            cumulative_spent,
            remaining_alpha,
        });
        Ok(alpha_k)
    }

    pub fn charge_penalty(
        &mut self,
        amount: f64,
        reason: &str,
        round_id: Option<&str>,
    ) -> Result<f64> {
        if !amount.is_finite() || amount <= 0.0 {
            bail!("penalty amount must be positive, got {amount}");
        }
        if amount > self.remaining_alpha() + 1e-15 {
            bail!(
                "penalty {amount} exceeds remaining alpha budget {}",
                self.remaining_alpha()
            );
        }
        let amt = amount.min(self.remaining_alpha());
        self.penalties_charged += amt;
        let remaining = self.remaining_alpha();
        self.penalties.push(AlphaPenaltyRecord {
            amount: amt,
            reason: reason.to_string(),
            round_id: round_id.map(str::to_string),
            after_round_count: self.rounds_used(),
            remaining_alpha: remaining,
        });
        Ok(remaining)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GammaSpec {
    Preset(String),
    Sequence(Vec<f64>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LordTestRecord {
    pub round_id: String,
    pub step: usize,
    pub p_value: f64,
    pub alpha_t: f64,
    pub rejected: bool,
    pub wealth_before: f64,
    pub wealth_after: f64,
    pub bonus: f64,
    pub discoveries: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LordPenaltyRecord {
    pub amount: f64,
    pub reason: String,
    pub round_id: Option<String>,
    pub after_step: usize,
    pub wealth_after: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LordFdrController {
    #[serde(rename = "type", default = "default_lord_type")]
    pub kind_tag: String,
    pub alpha: f64,
    pub w0: f64,
    pub gamma_m: GammaSpec,
    #[serde(default)]
    pub step: usize,
    pub wealth: f64,
    #[serde(default)]
    pub penalties_charged: f64,
    #[serde(default)]
    pub discovery_steps: Vec<usize>,
    #[serde(default)]
    pub history: Vec<LordTestRecord>,
    #[serde(default)]
    pub penalties: Vec<LordPenaltyRecord>,
}

fn default_lord_type() -> String {
    "LordFdrController".to_string()
}

impl LordFdrController {
    pub fn new(alpha: f64, w0: Option<f64>, gamma_m: GammaSpec) -> Result<Self> {
        if !alpha.is_finite() || !(0.0 < alpha && alpha < 1.0) {
            bail!("alpha must lie strictly in (0, 1), got {alpha}");
        }
        let init_w0 = w0.unwrap_or(0.5 * alpha);
        if !init_w0.is_finite() || !(0.0 < init_w0 && init_w0 < alpha) {
            bail!("w0 must lie strictly in (0, alpha={alpha}), got {init_w0}");
        }
        match &gamma_m {
            GammaSpec::Preset(name) => {
                if !matches!(name.as_str(), "inverse_square" | "jm2018") {
                    bail!("unknown gamma_m preset {name:?}");
                }
            }
            GammaSpec::Sequence(seq) => {
                if seq.is_empty() || seq.iter().any(|&x| !x.is_finite() || x < 0.0) {
                    bail!("gamma_m sequence must be non-empty non-negative finite floats");
                }
                let s: f64 = seq.iter().sum();
                if s > 1.0 + 1e-12 {
                    bail!("gamma_m sequence must sum to <= 1.0, got {s}");
                }
            }
        }
        Ok(Self {
            kind_tag: default_lord_type(),
            alpha,
            w0: init_w0,
            gamma_m,
            step: 0,
            wealth: init_w0,
            penalties_charged: 0.0,
            discovery_steps: Vec::new(),
            history: Vec::new(),
            penalties: Vec::new(),
        })
    }

    pub fn gamma(&self, m: usize) -> f64 {
        if m < 1 {
            return 0.0;
        }
        match &self.gamma_m {
            GammaSpec::Preset(p) if p == "inverse_square" => {
                let mf = m as f64;
                6.0 / (PI * PI * mf * mf)
            }
            GammaSpec::Preset(_) => {
                let mf = m as f64;
                let max_m = (m.max(2)) as f64;
                JM2018_CONSTANT * max_m.ln() / (mf * (mf.ln().sqrt()).exp())
            }
            GammaSpec::Sequence(seq) => seq.get(m - 1).copied().unwrap_or(0.0),
        }
    }

    pub fn next_threshold(&self) -> f64 {
        if self.wealth <= 0.0 {
            return 0.0;
        }
        let t = self.step + 1;
        let w0_eff = (self.w0 - self.penalties_charged).max(0.0);
        let mut alpha_t = w0_eff * self.gamma(t);
        if let Some(&tau1) = self.discovery_steps.first() {
            alpha_t += (self.alpha - self.w0) * self.gamma(t - tau1);
            for &tau_j in self.discovery_steps.iter().skip(1) {
                alpha_t += self.alpha * self.gamma(t - tau_j);
            }
        }
        alpha_t.min(self.wealth).max(0.0)
    }

    pub fn test_round(&mut self, round_id: &str, p_value: f64) -> Result<LordTestRecord> {
        if round_id.is_empty() {
            bail!("round_id must be a non-empty string");
        }
        if self.history.iter().any(|h| h.round_id == round_id) {
            bail!("duplicate round_id in LordFdrController: {round_id:?}");
        }
        if !p_value.is_finite() || !(0.0..=1.0).contains(&p_value) {
            bail!("p_value must lie in [0, 1], got {p_value}");
        }
        let alpha_t = self.next_threshold();
        let t = self.step + 1;
        let wealth_before = self.wealth;
        let rejected = alpha_t > 0.0 && p_value <= alpha_t;
        let mut new_wealth = (wealth_before - alpha_t).max(0.0);
        let mut bonus = 0.0;
        if rejected {
            bonus = if self.discovery_steps.is_empty() {
                self.alpha - self.w0
            } else {
                self.alpha
            };
            new_wealth += bonus;
            self.discovery_steps.push(t);
        }
        self.step = t;
        self.wealth = new_wealth;
        let rec = LordTestRecord {
            round_id: round_id.to_string(),
            step: t,
            p_value,
            alpha_t,
            rejected,
            wealth_before,
            wealth_after: new_wealth,
            bonus,
            discoveries: self.discovery_steps.len(),
        };
        self.history.push(rec.clone());
        Ok(rec)
    }

    pub fn charge_penalty(
        &mut self,
        amount: f64,
        reason: &str,
        round_id: Option<&str>,
    ) -> Result<f64> {
        if !amount.is_finite() || amount <= 0.0 {
            bail!("penalty amount must be positive, got {amount}");
        }
        if amount > self.wealth + 1e-15 {
            bail!(
                "penalty {amount} exceeds available LORD++ wealth {}",
                self.wealth
            );
        }
        let amt = amount.min(self.wealth);
        self.wealth = (self.wealth - amt).max(0.0);
        self.penalties_charged += amt;
        self.penalties.push(LordPenaltyRecord {
            amount: amt,
            reason: reason.to_string(),
            round_id: round_id.map(str::to_string),
            after_step: self.step,
            wealth_after: self.wealth,
        });
        Ok(self.wealth)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ErrorController {
    AlphaSpending(AlphaSpendingBudget),
    LordFdr(LordFdrController),
}

impl ErrorController {
    pub fn next_threshold(&self) -> Result<f64> {
        match self {
            ErrorController::AlphaSpending(a) => a.next_threshold(None),
            ErrorController::LordFdr(l) => Ok(l.next_threshold()),
        }
    }

    pub fn charge_penalty(
        &mut self,
        amount: f64,
        reason: &str,
        round_id: Option<&str>,
    ) -> Result<f64> {
        match self {
            ErrorController::AlphaSpending(a) => a.charge_penalty(amount, reason, round_id),
            ErrorController::LordFdr(l) => l.charge_penalty(amount, reason, round_id),
        }
    }

    pub fn spending_fn_name(&self) -> &str {
        match self {
            ErrorController::AlphaSpending(a) => &a.spending_fn,
            ErrorController::LordFdr(_) => "linear",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateChangeEntry {
    pub version: usize,
    pub proposed_at_round_count: usize,
    pub effective_from_round: usize,
    pub lag_rounds: usize,
    pub alpha_penalty: f64,
    pub reason: String,
    pub rule: serde_json::Value,
    pub simulation_report: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CampaignRoundEntry {
    pub round_id: String,
    pub round_number: usize,
    pub parent_sha256: String,
    pub child_sha256: Option<String>,
    pub p_value: f64,
    pub alpha_threshold: f64,
    pub passed_error_budget: bool,
    pub promoted: bool,
    pub train_net: Option<f64>,
    pub val_net: Option<f64>,
    pub active_gate_version: usize,
    pub no_advance_streak_after: usize,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreflightReceipt {
    pub ok: bool,
    pub campaign_id: String,
    pub round_id: String,
    pub next_round_number: usize,
    pub parent_sha256: String,
    pub alpha_threshold: f64,
    pub active_gate_version: usize,
    pub active_gate: GateChangeEntry,
    pub no_advance_streak: usize,
    pub stop_after_no_advance_rounds: usize,
    pub remaining_rounds: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CampaignLedger {
    #[serde(default = "default_ledger_format")]
    pub format: String,
    pub campaign_id: String,
    pub root_checkpoint_sha256: String,
    pub current_promoted_sha256: String,
    pub allowed_parent_sha256s: Vec<String>,
    pub error_control_mode: String,
    pub alpha: f64,
    pub max_rounds: usize,
    pub stop_after_no_advance_rounds: usize,
    pub status: String,
    pub status_reason: Option<String>,
    pub no_advance_streak: usize,
    pub controller: ErrorController,
    #[serde(default)]
    pub rounds: Vec<CampaignRoundEntry>,
    #[serde(default)]
    pub gate_changes: Vec<GateChangeEntry>,
}

fn default_ledger_format() -> String {
    "rwkv-clm-campaign-ledger/1".to_string()
}

impl CampaignLedger {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        campaign_id: &str,
        root_checkpoint_sha256: &str,
        error_control_mode: &str,
        alpha: f64,
        max_rounds: usize,
        stop_after_no_advance_rounds: usize,
        spending_fn: &str,
        lord_w0: Option<f64>,
        lord_gamma_m: GammaSpec,
        initial_gate: Option<serde_json::Value>,
    ) -> Result<Self> {
        if campaign_id.is_empty() {
            bail!("campaign_id must be a non-empty string");
        }
        if root_checkpoint_sha256.is_empty() {
            bail!("root_checkpoint_sha256 must be a non-empty string");
        }
        if !matches!(error_control_mode, "alpha_spending" | "lord_fdr") {
            bail!("invalid error_control_mode {error_control_mode:?}");
        }
        if max_rounds == 0 {
            bail!("max_rounds must be a positive int");
        }
        if stop_after_no_advance_rounds == 0 {
            bail!("stop_after_no_advance_rounds must be a positive int");
        }
        let controller = if error_control_mode == "alpha_spending" {
            ErrorController::AlphaSpending(AlphaSpendingBudget::new(
                alpha,
                max_rounds,
                spending_fn,
            )?)
        } else {
            ErrorController::LordFdr(LordFdrController::new(alpha, lord_w0, lord_gamma_m)?)
        };
        let gate0 = GateChangeEntry {
            version: 0,
            proposed_at_round_count: 0,
            effective_from_round: 1,
            lag_rounds: 0,
            alpha_penalty: 0.0,
            reason: "initial preregistered gate".to_string(),
            rule: initial_gate
                .unwrap_or_else(|| serde_json::json!({"primary_statistic": "stratified_exact"})),
            simulation_report: None,
        };
        Ok(Self {
            format: default_ledger_format(),
            campaign_id: campaign_id.to_string(),
            root_checkpoint_sha256: root_checkpoint_sha256.to_string(),
            current_promoted_sha256: root_checkpoint_sha256.to_string(),
            allowed_parent_sha256s: vec![root_checkpoint_sha256.to_string()],
            error_control_mode: error_control_mode.to_string(),
            alpha,
            max_rounds,
            stop_after_no_advance_rounds,
            status: "active".to_string(),
            status_reason: None,
            no_advance_streak: 0,
            controller,
            rounds: Vec::new(),
            gate_changes: vec![gate0],
        })
    }

    pub fn active_gate(&self, round_number: Option<usize>) -> GateChangeEntry {
        let rnum = round_number.unwrap_or(self.rounds.len() + 1);
        let mut active = self.gate_changes[0].clone();
        for entry in &self.gate_changes {
            if entry.effective_from_round <= rnum {
                active = entry.clone();
            }
        }
        active
    }

    pub fn propose_gate_change(
        &mut self,
        rule: serde_json::Value,
        alpha_penalty: f64,
        reason: &str,
        lag_rounds: usize,
        simulation_report: Option<serde_json::Value>,
    ) -> Result<GateChangeEntry> {
        if self.status != "active" {
            bail!(
                "cannot change gate on non-active campaign {:?} (status={:?})",
                self.campaign_id,
                self.status
            );
        }
        if lag_rounds < 1 {
            bail!("gate changes require an activation lag of >= 1 round, got {lag_rounds}");
        }
        if reason.is_empty() {
            bail!("gate change requires a non-empty reason");
        }
        self.controller
            .charge_penalty(alpha_penalty, &format!("gate_change: {reason}"), None)?;
        let version = self.gate_changes.len();
        let proposed_at = self.rounds.len();
        let entry = GateChangeEntry {
            version,
            proposed_at_round_count: proposed_at,
            effective_from_round: proposed_at + 1 + lag_rounds,
            lag_rounds,
            alpha_penalty,
            reason: reason.to_string(),
            rule,
            simulation_report,
        };
        self.gate_changes.push(entry.clone());
        Ok(entry)
    }

    pub fn validate_round_preflight(
        &mut self,
        round_id: &str,
        parent_sha256: &str,
    ) -> Result<PreflightReceipt> {
        if round_id.is_empty() {
            bail!("round_id must be a non-empty string");
        }
        if parent_sha256.is_empty() {
            bail!("parent_sha256 must be a non-empty string");
        }
        if self.status != "active" {
            bail!(
                "campaign {:?} is not active (status={:?}, reason={:?}); start a new preregistered campaign",
                self.campaign_id,
                self.status,
                self.status_reason
            );
        }
        if self.no_advance_streak >= self.stop_after_no_advance_rounds {
            let reason = format!(
                "binding stop rule triggered: {} consecutive rounds without advance (limit={})",
                self.no_advance_streak, self.stop_after_no_advance_rounds
            );
            self.status = "closed_negative".to_string();
            self.status_reason = Some(reason.clone());
            bail!("refusing round {round_id:?}: {reason}");
        }
        if self.rounds.len() >= self.max_rounds {
            let reason = format!("campaign reached max_rounds={}", self.max_rounds);
            self.status = "completed".to_string();
            self.status_reason = Some(reason.clone());
            bail!("refusing round {round_id:?}: {reason}");
        }
        if self.rounds.iter().any(|r| r.round_id == round_id) {
            bail!(
                "refusing duplicate round_id {round_id:?} in campaign {:?}",
                self.campaign_id
            );
        }
        if !self
            .allowed_parent_sha256s
            .iter()
            .any(|p| p == parent_sha256)
        {
            bail!(
                "refusing round {round_id:?}: parent_sha256 {parent_sha256:?} is outside campaign {:?} lineage",
                self.campaign_id
            );
        }
        let next_alpha = self.controller.next_threshold()?;
        if next_alpha <= 0.0 {
            bail!(
                "refusing round {round_id:?}: error budget exhausted (alpha_threshold={next_alpha})"
            );
        }
        let next_round_number = self.rounds.len() + 1;
        let gate = self.active_gate(Some(next_round_number));
        Ok(PreflightReceipt {
            ok: true,
            campaign_id: self.campaign_id.clone(),
            round_id: round_id.to_string(),
            next_round_number,
            parent_sha256: parent_sha256.to_string(),
            alpha_threshold: next_alpha,
            active_gate_version: gate.version,
            active_gate: gate,
            no_advance_streak: self.no_advance_streak,
            stop_after_no_advance_rounds: self.stop_after_no_advance_rounds,
            remaining_rounds: self.max_rounds - self.rounds.len(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_round(
        &mut self,
        round_id: &str,
        parent_sha256: &str,
        p_value: f64,
        child_sha256: Option<&str>,
        promoted: bool,
        train_net: Option<f64>,
        val_net: Option<f64>,
        notes: &str,
    ) -> Result<CampaignRoundEntry> {
        let preflight = self.validate_round_preflight(round_id, parent_sha256)?;
        if !p_value.is_finite() || !(0.0..=1.0).contains(&p_value) {
            bail!("p_value must lie in [0, 1], got {p_value}");
        }
        if promoted && p_value > preflight.alpha_threshold {
            bail!(
                "refusing promotion for round {round_id:?}: p_value={p_value} exceeds campaign error-budget threshold {}",
                preflight.alpha_threshold
            );
        }
        if promoted && child_sha256.is_none_or(|s| s.is_empty()) {
            bail!("promoted=true requires a non-empty child_sha256");
        }
        let (alpha_threshold, passed_budget) = match &mut self.controller {
            ErrorController::AlphaSpending(a) => {
                let thr = a.spend_round(round_id, None)?;
                (thr, p_value <= thr)
            }
            ErrorController::LordFdr(l) => {
                let res = l.test_round(round_id, p_value)?;
                (res.alpha_t, res.rejected)
            }
        };
        if promoted {
            self.no_advance_streak = 0;
            let child = child_sha256.unwrap();
            self.current_promoted_sha256 = child.to_string();
            if !self.allowed_parent_sha256s.iter().any(|p| p == child) {
                self.allowed_parent_sha256s.push(child.to_string());
            }
        } else {
            self.no_advance_streak += 1;
        }
        let entry = CampaignRoundEntry {
            round_id: round_id.to_string(),
            round_number: preflight.next_round_number,
            parent_sha256: parent_sha256.to_string(),
            child_sha256: child_sha256.map(str::to_string),
            p_value,
            alpha_threshold,
            passed_error_budget: passed_budget,
            promoted,
            train_net,
            val_net,
            active_gate_version: preflight.active_gate_version,
            no_advance_streak_after: self.no_advance_streak,
            notes: notes.to_string(),
        };
        self.rounds.push(entry.clone());

        if self.no_advance_streak >= self.stop_after_no_advance_rounds {
            self.status = "closed_negative".to_string();
            self.status_reason = Some(format!(
                "binding stop rule triggered: {} consecutive rounds without advance (limit={})",
                self.no_advance_streak, self.stop_after_no_advance_rounds
            ));
        } else if self.rounds.len() >= self.max_rounds {
            self.status = "completed".to_string();
            self.status_reason = Some(format!("campaign reached max_rounds={}", self.max_rounds));
        }
        Ok(entry)
    }

    pub fn close(&mut self, status: &str, reason: &str) -> Result<()> {
        if !matches!(status, "closed" | "closed_negative" | "completed") {
            bail!("invalid close status {status:?}");
        }
        self.status = status.to_string();
        self.status_reason = Some(if reason.is_empty() {
            format!("explicitly closed ({status})")
        } else {
            reason.to_string()
        });
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("read campaign ledger {}", path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        let mode = val
            .get("error_control_mode")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("missing error_control_mode"))?;
        let ctrl_val = val
            .get("controller")
            .ok_or_else(|| anyhow::anyhow!("missing controller"))?;
        let controller = match mode {
            "alpha_spending" => {
                ErrorController::AlphaSpending(serde_json::from_value(ctrl_val.clone())?)
            }
            "lord_fdr" => ErrorController::LordFdr(serde_json::from_value(ctrl_val.clone())?),
            other => bail!("invalid error_control_mode {other:?}"),
        };
        let mut ledger: CampaignLedger = serde_json::from_value(val)?;
        ledger.controller = controller;
        Ok(ledger)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self)? + "\n";
        fs::write(path, text)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 3. Power Planning & Group-Sequential O'Brien-Fleming Boundaries
// ---------------------------------------------------------------------------

fn exact_sign_test_power(
    n_episodes: usize,
    psi: f64,
    q1: f64,
    alpha: f64,
    crit_cache: &mut BTreeMap<usize, Option<usize>>,
) -> Result<f64> {
    if n_episodes == 0 || psi <= 0.0 {
        return Ok(0.0);
    }
    let nf = n_episodes as f64;
    let mean_d = nf * psi;
    let sd_d = (nf * psi * (1.0 - psi)).sqrt();
    let lo = ((mean_d - 8.0 * sd_d - 5.0).floor().max(1.0)) as usize;
    let hi = (((mean_d + 8.0 * sd_d + 5.0).ceil()) as usize).min(n_episodes);

    let mut total_power = 0.0_f64;
    for d in lo..=hi {
        let k_crit = if let Some(&cached) = crit_cache.get(&d) {
            cached
        } else {
            let mut crit = None;
            if binom_upper_tail(d as isize, d, 0.5)? <= alpha {
                let mut l_k = 1usize;
                let mut r_k = d;
                while l_k < r_k {
                    let mid = (l_k + r_k) / 2;
                    if binom_upper_tail(mid as isize, d, 0.5)? <= alpha {
                        r_k = mid;
                    } else {
                        l_k = mid + 1;
                    }
                }
                crit = Some(l_k);
            }
            crit_cache.insert(d, crit);
            crit
        };
        let Some(kc) = k_crit else {
            continue;
        };
        let p_d = binom_pmf_log(d, n_episodes, psi).exp();
        if p_d < 1e-15 {
            continue;
        }
        total_power += p_d * binom_upper_tail(kc as isize, d, q1)?;
    }
    Ok(total_power.min(1.0))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValPowerPlan {
    pub p_disc: f64,
    pub delta_min: f64,
    pub p_gain: f64,
    pub p_loss: f64,
    pub total_discordance_alt: f64,
    pub cond_gain_prob_alt: f64,
    pub alpha: f64,
    pub target_power: f64,
    pub episodes_per_cohort: usize,
    pub required_episodes: usize,
    pub normal_approx_episodes: usize,
    pub achieved_power: f64,
    pub recommended_cohorts: usize,
    pub recommended_episodes: usize,
    pub power_at_recommended: f64,
    pub baseline_cohorts: usize,
    pub baseline_episodes: usize,
    pub power_at_baseline: f64,
    pub underpowered_at_baseline: bool,
    pub method: String,
}

/// Compute required paired VAL episodes and recommended cohort count (exact parity with `plan_val_power`).
#[allow(clippy::too_many_arguments)]
pub fn plan_val_power(
    p_disc: f64,
    delta_min: f64,
    power: f64,
    alpha: f64,
    episodes_per_cohort: usize,
    baseline_cohorts: usize,
    exact_max_n: usize,
) -> Result<ValPowerPlan> {
    if !p_disc.is_finite() || !(0.0..1.0).contains(&p_disc) {
        bail!("p_disc must lie in [0, 1), got {p_disc}");
    }
    if !delta_min.is_finite() || !(0.0 < delta_min && delta_min <= 1.0) {
        bail!("delta_min must lie in (0, 1], got {delta_min}");
    }
    if p_disc + delta_min > 1.0 + 1e-12 {
        bail!(
            "p_disc + delta_min must be <= 1.0, got {}",
            p_disc + delta_min
        );
    }
    if !power.is_finite() || !(0.0 < power && power < 1.0) {
        bail!("power must lie in (0, 1), got {power}");
    }
    if !alpha.is_finite() || !(0.0 < alpha && alpha < 1.0) {
        bail!("alpha must lie in (0, 1), got {alpha}");
    }
    if episodes_per_cohort == 0 {
        bail!("episodes_per_cohort must be positive");
    }
    if baseline_cohorts == 0 {
        bail!("baseline_cohorts must be positive");
    }

    let p_loss = 0.5 * p_disc;
    let p_gain = (0.5 * p_disc + delta_min).min(1.0);
    let psi = (p_gain + p_loss).min(1.0);
    let q1 = p_gain / psi;

    let z_alpha = norm_ppf(1.0 - alpha)?;
    let z_beta = norm_ppf(power)?;
    let var_h1 = (psi - delta_min * delta_min).max(0.0);
    let n_normal = (((z_alpha * psi.sqrt() + z_beta * var_h1.sqrt()).powi(2))
        / (delta_min * delta_min))
        .ceil()
        .max(1.0) as usize;

    let mut crit_cache: BTreeMap<usize, Option<usize>> = BTreeMap::new();
    let baseline_n = baseline_cohorts * episodes_per_cohort;
    let power_at_baseline = if baseline_n <= exact_max_n {
        exact_sign_test_power(baseline_n, psi, q1, alpha, &mut crit_cache)?
    } else {
        let z_base = ((baseline_n as f64).sqrt() * delta_min - z_alpha * psi.sqrt())
            / var_h1.max(1e-15).sqrt();
        norm_cdf(z_base)
    };

    let mut used_exact = false;
    let (n_required, achieved_power) = if n_normal <= exact_max_n {
        used_exact = true;
        let mut hi = n_normal.max(1);
        while hi < exact_max_n
            && exact_sign_test_power(hi, psi, q1, alpha, &mut crit_cache)? < power
        {
            let next_hi = ((hi as f64) * 1.35) as usize + 10;
            hi = exact_max_n.min((hi + 1).max(next_hi));
        }
        if exact_sign_test_power(hi, psi, q1, alpha, &mut crit_cache)? >= power {
            let mut lo = 1usize;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if exact_sign_test_power(mid, psi, q1, alpha, &mut crit_cache)? >= power {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            let pwr_ach = exact_sign_test_power(lo, psi, q1, alpha, &mut crit_cache)?;
            (lo, pwr_ach)
        } else {
            used_exact = false;
            let z_req = ((n_normal as f64).sqrt() * delta_min - z_alpha * psi.sqrt())
                / var_h1.max(1e-15).sqrt();
            (n_normal, norm_cdf(z_req))
        }
    } else {
        let z_req = ((n_normal as f64).sqrt() * delta_min - z_alpha * psi.sqrt())
            / var_h1.max(1e-15).sqrt();
        (n_normal, norm_cdf(z_req))
    };

    let recommended_cohorts = n_required.div_ceil(episodes_per_cohort);
    let recommended_episodes = recommended_cohorts * episodes_per_cohort;
    let power_at_recommended = if recommended_episodes <= exact_max_n {
        exact_sign_test_power(recommended_episodes, psi, q1, alpha, &mut crit_cache)?
    } else {
        let z_rec = ((recommended_episodes as f64).sqrt() * delta_min - z_alpha * psi.sqrt())
            / var_h1.max(1e-15).sqrt();
        norm_cdf(z_rec)
    };

    Ok(ValPowerPlan {
        p_disc,
        delta_min,
        p_gain,
        p_loss,
        total_discordance_alt: psi,
        cond_gain_prob_alt: q1,
        alpha,
        target_power: power,
        episodes_per_cohort,
        required_episodes: n_required,
        normal_approx_episodes: n_normal,
        achieved_power,
        recommended_cohorts,
        recommended_episodes,
        power_at_recommended,
        baseline_cohorts,
        baseline_episodes: baseline_n,
        power_at_baseline,
        underpowered_at_baseline: power_at_baseline < power,
        method: if used_exact {
            "exact_paired_binomial".to_string()
        } else {
            "connor_mcnemar_normal".to_string()
        },
    })
}

fn obf_hitting_probs(c_const: f64, info_fractions: &[f64], n_grid_in: usize) -> Vec<f64> {
    let t0 = info_fractions[0];
    let s0 = t0.sqrt();
    let mut probs = vec![norm_sf(c_const / s0)];
    if info_fractions.len() == 1 {
        return probs;
    }

    let n_grid = if n_grid_in.is_multiple_of(2) {
        n_grid_in
    } else {
        n_grid_in + 1
    };
    let lower = -9.0_f64;
    let upper = c_const;
    let h = (upper - lower) / (n_grid as f64);
    let xs: Vec<f64> = (0..=n_grid).map(|i| lower + (i as f64) * h).collect();
    let simpson_w: Vec<f64> = (0..=n_grid)
        .map(|i| {
            let mult = if i == 0 || i == n_grid {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            (h / 3.0) * mult
        })
        .collect();

    let mut density: Vec<f64> = xs.iter().map(|&x| norm_pdf(x / s0) / s0).collect();

    for idx in 1..info_fractions.len() {
        let dt = info_fractions[idx] - info_fractions[idx - 1];
        let sigma = dt.sqrt();
        let inv_sigma = 1.0 / sigma;

        let mut p_hit = 0.0_f64;
        for i in 0..=n_grid {
            p_hit += simpson_w[i] * density[i] * norm_sf((upper - xs[i]) * inv_sigma);
        }
        probs.push(p_hit.max(0.0));

        if idx < info_fractions.len() - 1 {
            let weighted_f: Vec<f64> = (0..=n_grid).map(|i| simpson_w[i] * density[i]).collect();
            let step_scaled = h * inv_sigma;
            let kernel: Vec<f64> = (0..=n_grid)
                .map(|d| norm_pdf((d as f64) * step_scaled) * inv_sigma)
                .collect();
            let mut next_density = Vec::with_capacity(n_grid + 1);
            for j in 0..=n_grid {
                let mut acc = 0.0_f64;
                for (i, &wf) in weighted_f.iter().enumerate() {
                    acc += wf * kernel[j.abs_diff(i)];
                }
                next_density.push(acc);
            }
            density = next_density;
        }
    }
    probs
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObfLook {
    pub look: usize,
    pub info_fraction: f64,
    pub z_threshold: f64,
    pub p_threshold: f64,
    pub incremental_alpha: f64,
    pub cumulative_alpha: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObfBoundariesResult {
    pub num_looks: usize,
    pub alpha: f64,
    pub obf_constant: f64,
    pub overall_type1_error: f64,
    pub looks: Vec<ObfLook>,
    pub z_thresholds: Vec<f64>,
    pub p_thresholds: Vec<f64>,
}

/// Exact one-sided group-sequential O'Brien-Fleming boundaries via Armitage-McPherson-Rowe recursion.
pub fn obrien_fleming_boundaries(
    num_looks: usize,
    alpha: f64,
    info_fractions: Option<&[f64]>,
) -> Result<ObfBoundariesResult> {
    if num_looks == 0 {
        bail!("num_looks must be a positive int");
    }
    if !alpha.is_finite() || !(0.0 < alpha && alpha < 1.0) {
        bail!("alpha must lie strictly in (0, 1), got {alpha}");
    }

    let fracs: Vec<f64> = match info_fractions {
        None => (0..num_looks)
            .map(|k| ((k + 1) as f64) / (num_looks as f64))
            .collect(),
        Some(f) => {
            if f.len() != num_looks {
                bail!("info_fractions length must match num_looks");
            }
            if f.iter().any(|&t| !t.is_finite() || !(0.0 < t && t <= 1.0)) {
                bail!("info_fractions must lie in (0, 1]");
            }
            for i in 1..num_looks {
                if f[i] <= f[i - 1] {
                    bail!("info_fractions must be strictly increasing");
                }
            }
            if (f[num_looks - 1] - 1.0).abs() > 1e-9 {
                bail!("final info_fraction must equal 1.0");
            }
            f.to_vec()
        }
    };

    if num_looks == 1 {
        let z1 = norm_ppf(1.0 - alpha)?;
        return Ok(ObfBoundariesResult {
            num_looks: 1,
            alpha,
            obf_constant: z1,
            overall_type1_error: alpha,
            looks: vec![ObfLook {
                look: 1,
                info_fraction: 1.0,
                z_threshold: z1,
                p_threshold: alpha,
                incremental_alpha: alpha,
                cumulative_alpha: alpha,
            }],
            z_thresholds: vec![z1],
            p_thresholds: vec![alpha],
        });
    }

    let mut lo = norm_ppf(1.0 - alpha)?;
    let mut hi = norm_ppf(1.0 - alpha / (num_looks as f64))?;
    while obf_hitting_probs(hi, &fracs, 160).iter().sum::<f64>() > alpha {
        hi += 0.5;
    }

    for _ in 0..42 {
        let mid = 0.5 * (lo + hi);
        let err: f64 = obf_hitting_probs(mid, &fracs, 200).iter().sum();
        if err > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-7 {
            break;
        }
    }

    let c_obf = hi;
    let inc_probs = obf_hitting_probs(c_obf, &fracs, 240);
    let mut looks = Vec::with_capacity(num_looks);
    let mut z_thresholds = Vec::with_capacity(num_looks);
    let mut p_thresholds = Vec::with_capacity(num_looks);
    let mut cum = 0.0_f64;
    for (idx, (&t_k, &inc)) in fracs.iter().zip(inc_probs.iter()).enumerate() {
        let z_k = c_obf / t_k.sqrt();
        let p_k = norm_sf(z_k);
        cum += inc;
        z_thresholds.push(z_k);
        p_thresholds.push(p_k);
        looks.push(ObfLook {
            look: idx + 1,
            info_fraction: t_k,
            z_threshold: z_k,
            p_threshold: p_k,
            incremental_alpha: inc,
            cumulative_alpha: cum,
        });
    }

    Ok(ObfBoundariesResult {
        num_looks,
        alpha,
        obf_constant: c_obf,
        overall_type1_error: cum,
        looks,
        z_thresholds,
        p_thresholds,
    })
}

// ---------------------------------------------------------------------------
// 4. TRAIN-vs-VAL Predictive Decoupling Tracker
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainValEntry {
    pub round_id: String,
    pub train_net: f64,
    pub val_net: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainValThresholds {
    pub window: Option<usize>,
    pub min_window: usize,
    pub min_pearson: f64,
    pub min_spearman: f64,
    pub min_sign_concordance: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainValCouplingReport {
    pub n_rounds: usize,
    pub total_rounds: usize,
    pub window_round_ids: Vec<String>,
    pub sufficient_data: bool,
    pub pearson_r: Option<f64>,
    pub spearman_rho: Option<f64>,
    pub sign_concordance: Option<f64>,
    pub decoupled: bool,
    pub stop_selecting_on_train: bool,
    pub reasons: Vec<String>,
    pub thresholds: TrainValThresholds,
}

fn sign_i8(x: f64) -> i8 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}

fn pearson(xs: &[f64], ys: &[f64]) -> Option<f64> {
    let n = xs.len();
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let mx: f64 = xs.iter().sum::<f64>() / nf;
    let my: f64 = ys.iter().sum::<f64>() / nf;
    let vx: f64 = xs.iter().map(|&x| (x - mx).powi(2)).sum();
    let vy: f64 = ys.iter().map(|&y| (y - my).powi(2)).sum();
    if vx <= 0.0 || vy <= 0.0 {
        return None;
    }
    let cov: f64 = xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &y)| (x - mx) * (y - my))
        .sum();
    Some((cov / (vx * vy).sqrt()).clamp(-1.0, 1.0))
}

fn average_ranks(xs: &[f64]) -> Vec<f64> {
    let n = xs.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && xs[order[j + 1]] == xs[order[i]] {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + j) as f64) + 1.0;
        for &idx in order.iter().take(j + 1).skip(i) {
            ranks[idx] = avg_rank;
        }
        i = j + 1;
    }
    ranks
}

fn spearman(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.len() < 2 {
        return None;
    }
    pearson(&average_ranks(xs), &average_ranks(ys))
}

pub fn evaluate_train_val_coupling(
    entries: &[TrainValEntry],
    window: Option<usize>,
    min_window: usize,
    min_pearson: f64,
    min_spearman: f64,
    min_sign_concordance: f64,
) -> Result<TrainValCouplingReport> {
    if min_window < 2 {
        bail!("min_window must be >= 2, got {min_window}");
    }
    if let Some(w) = window
        && w < min_window
    {
        bail!("window must be >= min_window ({min_window}), got {w}");
    }
    for (idx, e) in entries.iter().enumerate() {
        if !e.train_net.is_finite() || !e.val_net.is_finite() {
            bail!("entries[{idx}] contains non-finite train_net/val_net");
        }
    }
    let recent = match window {
        Some(w) if entries.len() > w => &entries[entries.len() - w..],
        _ => entries,
    };
    let n = recent.len();
    let xs: Vec<f64> = recent.iter().map(|e| e.train_net).collect();
    let ys: Vec<f64> = recent.iter().map(|e| e.val_net).collect();

    let pearson_r = pearson(&xs, &ys);
    let spearman_rho = spearman(&xs, &ys);
    let sign_concordance = if n > 0 {
        let matches = xs
            .iter()
            .zip(ys.iter())
            .filter(|&(&x, &y)| sign_i8(x) == sign_i8(y))
            .count();
        Some((matches as f64) / (n as f64))
    } else {
        None
    };

    let mut reasons = Vec::new();
    let sufficient_data = n >= min_window;
    if sufficient_data {
        if let Some(r) = pearson_r
            && r < min_pearson
        {
            reasons.push(format!("pearson_r={r:.4} < min_pearson={min_pearson:.4}"));
        }
        if let Some(rho) = spearman_rho
            && rho < min_spearman
        {
            reasons.push(format!(
                "spearman_rho={rho:.4} < min_spearman={min_spearman:.4}"
            ));
        }
        if let Some(sc) = sign_concordance
            && sc < min_sign_concordance
        {
            reasons.push(format!(
                "sign_concordance={sc:.4} < min_sign_concordance={min_sign_concordance:.4}"
            ));
        }
    }
    let decoupled = !reasons.is_empty();
    Ok(TrainValCouplingReport {
        n_rounds: n,
        total_rounds: entries.len(),
        window_round_ids: recent.iter().map(|e| e.round_id.clone()).collect(),
        sufficient_data,
        pearson_r,
        spearman_rho,
        sign_concordance,
        decoupled,
        stop_selecting_on_train: decoupled,
        reasons,
        thresholds: TrainValThresholds {
            window,
            min_window,
            min_pearson,
            min_spearman,
            min_sign_concordance,
        },
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainValTracker {
    #[serde(default = "default_tracker_format")]
    pub format: String,
    pub window: Option<usize>,
    pub min_window: usize,
    pub min_pearson: f64,
    pub min_spearman: f64,
    pub min_sign_concordance: f64,
    #[serde(default)]
    pub entries: Vec<TrainValEntry>,
}

fn default_tracker_format() -> String {
    "rwkv-clm-train-val-tracker/1".to_string()
}

impl TrainValTracker {
    pub fn new(
        window: Option<usize>,
        min_window: usize,
        min_pearson: f64,
        min_spearman: f64,
        min_sign_concordance: f64,
    ) -> Result<Self> {
        if min_window < 2 {
            bail!("min_window must be >= 2");
        }
        if let Some(w) = window
            && w < min_window
        {
            bail!("window must be >= min_window");
        }
        Ok(Self {
            format: default_tracker_format(),
            window,
            min_window,
            min_pearson,
            min_spearman,
            min_sign_concordance,
            entries: Vec::new(),
        })
    }

    pub fn record(
        &mut self,
        round_id: &str,
        train_net: f64,
        val_net: f64,
    ) -> Result<TrainValCouplingReport> {
        if round_id.is_empty() {
            bail!("round_id must be a non-empty string");
        }
        if !train_net.is_finite() || !val_net.is_finite() {
            bail!("train_net and val_net must be finite numbers");
        }
        self.entries.push(TrainValEntry {
            round_id: round_id.to_string(),
            train_net,
            val_net,
        });
        self.evaluate(None)
    }

    pub fn evaluate(&self, window: Option<usize>) -> Result<TrainValCouplingReport> {
        evaluate_train_val_coupling(
            &self.entries,
            window.or(self.window),
            self.min_window,
            self.min_pearson,
            self.min_spearman,
            self.min_sign_concordance,
        )
    }
}

/// Keep LN_2 used cleanly if needed in log-space diagnostics.
#[allow(dead_code)]
fn _ln2() -> f64 {
    LN_2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_and_binomial_sanity() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-15);
        assert!((norm_sf(1.959_963_984_540_054) - 0.025).abs() < 1e-14);
        assert!((norm_ppf(0.975).unwrap() - 1.959_963_984_540_054).abs() < 1e-14);
        assert!((norm_ppf(0.001).unwrap() + 3.090_232_306_167_813).abs() < 1e-13);
        assert!((binom_upper_tail(10, 10, 0.5).unwrap() - (1.0 / 1024.0)).abs() < 1e-15);
        // Large n > 1024 (tests arbitrary-precision BigUint without f64 overflow)
        let p_large = binom_upper_tail(650, 1200, 0.5).unwrap();
        assert!(p_large > 0.0 && p_large < 1e-2);
    }

    #[test]
    fn mcnemar_and_stratified_exact_match_known_values() {
        // Beyond-rules R1 result: +86/-20 across 8 cohorts (total 106 discordant)
        let pairs = vec![
            (11, 2),
            (10, 3),
            (12, 2),
            (11, 3),
            (10, 2),
            (11, 3),
            (10, 2),
            (11, 3),
        ];
        let res = stratified_exact_paired_test(&pairs, None).unwrap();
        assert_eq!(res.total_gains, 86);
        assert_eq!(res.total_losses, 20);
        assert!(
            (res.p_one_sided - res.pooled_binomial_p_one_sided).abs() < 1e-15,
            "uniform convolution must equal pooled binomial"
        );
        let mcn = paired_mcnemar_exact(86, 20).unwrap();
        assert!((mcn.p_one_sided - res.p_one_sided).abs() < 1e-15);
        assert!((mcn.p_one_sided - 3.096_691_030_401_557_5e-11).abs() < 1e-22);

        // Zero-discordant edge case
        let zero = stratified_exact_paired_test(&[(0, 0), (0, 0)], None).unwrap();
        assert_eq!(zero.p_one_sided, 1.0);
        assert_eq!(zero.cmh_z, 0.0);
    }

    #[test]
    fn obf_and_power_plan_sanity() {
        let obf = obrien_fleming_boundaries(4, 0.05, None).unwrap();
        assert_eq!(obf.looks.len(), 4);
        assert!((obf.overall_type1_error - 0.05).abs() < 1e-5);
        assert!(obf.z_thresholds[0] > obf.z_thresholds[3]);

        let plan = plan_val_power(0.10, 0.08, 0.80, 0.05, 24, 8, 4000).unwrap();
        assert!(plan.required_episodes > 0);
        assert!(plan.achieved_power >= 0.80);
        assert_eq!(plan.method, "exact_paired_binomial");
    }

    #[test]
    fn campaign_ledger_enforces_stop_rules_and_lineage() {
        let mut ledger = CampaignLedger::new(
            "test-camp",
            "root_sha",
            "alpha_spending",
            0.05,
            5,
            2,
            "linear",
            None,
            GammaSpec::Preset("inverse_square".into()),
            None,
        )
        .unwrap();

        // Wrong parent refused
        assert!(ledger.validate_round_preflight("r1", "wrong_sha").is_err());

        // Two non-advancing rounds trigger binding stop rule
        ledger
            .record_round("r1", "root_sha", 0.5, None, false, Some(1.0), Some(0.0), "")
            .unwrap();
        ledger
            .record_round("r2", "root_sha", 0.5, None, false, Some(1.0), Some(0.0), "")
            .unwrap();
        assert_eq!(ledger.status, "closed_negative");
        assert!(ledger.validate_round_preflight("r3", "root_sha").is_err());
    }
}

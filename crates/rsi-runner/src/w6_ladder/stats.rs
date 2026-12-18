#![forbid(unsafe_code)]

//! Exact statistical primitives for Sprint 22 Wave `W6`:
//! - Exact two-sided & one-sided paired McNemar
//! - Exact Clopper-Pearson 95% CI (for CALIB band, recovery lower bound, conditional win-rate)
//! - Exact Newcombe-Wilson Method 10 paired risk-difference 95% CI (Newcombe 1998)
//! - Deterministic `96`-cell family x knob sign-flip permutation test (`10,000` iters)
//! - Descriptive 3-state transition matrix (`compile_fail <-> compiled_fail <-> pass`)
//! - Family breadth + LOFO jackknife
//! - Deterministic within-family, within-signature seeded derangement for `arm_4`

use crate::w6_ladder::spec::W6Family;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6PairedBinaryStats {
    pub n: usize,
    pub n11: usize,
    pub n10_wins: usize,
    pub n01_losses: usize,
    pub n00: usize,
    pub a_solved: usize,
    pub b_solved: usize,
    pub net_diff: i64,
    pub rate_diff: f64,
    pub mcnemar_p2: f64,
    pub mcnemar_p1: f64,
    pub cp95_conditional_win_lo: f64,
    pub cp95_conditional_win_hi: f64,
    pub newcombe_ci95_lo_rate: f64,
    pub newcombe_ci95_hi_rate: f64,
    pub newcombe_ci95_lo_tasks: f64,
    pub newcombe_ci95_hi_tasks: f64,
}

fn binom_pmf(n: usize, k: usize, p: f64) -> f64 {
    if k > n {
        return 0.0;
    }
    if p <= 0.0 {
        return if k == 0 { 1.0 } else { 0.0 };
    }
    if p >= 1.0 {
        return if k == n { 1.0 } else { 0.0 };
    }
    let mut log_c = 0.0_f64;
    let m = k.min(n - k);
    for i in 1..=m {
        log_c += ((n - m + i) as f64).ln() - (i as f64).ln();
    }
    (log_c + (k as f64) * p.ln() + ((n - k) as f64) * (1.0 - p).ln()).exp()
}

fn binom_upper_tail(n: usize, k_min: usize, p: f64) -> f64 {
    (k_min..=n).map(|k| binom_pmf(n, k, p)).sum::<f64>().min(1.0)
}

fn binom_lower_tail(n: usize, k_max: usize, p: f64) -> f64 {
    (0..=k_max.min(n)).map(|k| binom_pmf(n, k, p)).sum::<f64>().min(1.0)
}

/// Exact equal-tailed two-sided Clopper-Pearson 95% CI for `k / n`.
pub fn clopper_pearson_95(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let alpha_half = 0.025_f64;
    let lo = if k == 0 {
        0.0
    } else {
        let mut l = 0.0_f64;
        let mut r = (k as f64) / (n as f64);
        for _ in 0..64 {
            let mid = 0.5 * (l + r);
            if binom_upper_tail(n, k, mid) > alpha_half {
                r = mid;
            } else {
                l = mid;
            }
        }
        l
    };
    let hi = if k == n {
        1.0
    } else {
        let mut l = (k as f64) / (n as f64);
        let mut r = 1.0_f64;
        for _ in 0..64 {
            let mid = 0.5 * (l + r);
            if binom_lower_tail(n, k, mid) > alpha_half {
                l = mid;
            } else {
                r = mid;
            }
        }
        r
    };
    (lo, hi)
}

fn wilson_95_interval(k: f64, n: f64) -> (f64, f64) {
    if n <= 0.0 {
        return (0.0, 1.0);
    }
    let z = 1.959_963_984_540_054_f64;
    let z2 = z * z;
    let p = k / n;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) / n + z2 / (4.0 * n * n)).max(0.0)).sqrt();
    ((center - half).clamp(0.0, 1.0), (center + half).clamp(0.0, 1.0))
}

/// Exact Newcombe-Wilson Method 10 paired risk-difference 95% CI for `p_a - p_b`
/// where `(n11, n10, n01, n00)` are the 2x2 paired table cells (`n10` = A wins, `n01` = B wins).
/// Reference: Newcombe (1998), *Statistics in Medicine* 17:2635-2650, Method 10.
pub fn newcombe_method10_paired_95(n11: usize, n10: usize, n01: usize, n00: usize) -> (f64, f64) {
    let n = (n11 + n10 + n01 + n00) as f64;
    if n <= 0.0 {
        return (0.0, 0.0);
    }
    let e = (n11 + n10) as f64; // A solved
    let f = (n01 + n00) as f64; // A failed
    let g = (n11 + n01) as f64; // B solved
    let h = (n10 + n00) as f64; // B failed
    let p1 = e / n;
    let p2 = g / n;
    let theta = p1 - p2;

    let (l1, u1) = wilson_95_interval(e, n);
    let (l2, u2) = wilson_95_interval(g, n);

    let denom_phi = (e * f * g * h).sqrt();
    let phi = if denom_phi <= 0.0 {
        0.0
    } else {
        let a = n11 as f64;
        let b = n10 as f64;
        let c = n01 as f64;
        let d = n00 as f64;
        let cross = a * d - b * c;
        let num = if cross > n / 2.0 {
            cross - n / 2.0
        } else if cross >= 0.0 {
            0.0
        } else {
            cross
        };
        (num / denom_phi).clamp(-1.0, 1.0)
    };

    let d1_lo = p1 - l1;
    let d2_hi = u2 - p2;
    let delta_lo = (d1_lo * d1_lo - 2.0 * phi * d1_lo * d2_hi + d2_hi * d2_hi)
        .max(0.0)
        .sqrt();

    let d1_hi = u1 - p1;
    let d2_lo = p2 - l2;
    let delta_hi = (d1_hi * d1_hi - 2.0 * phi * d1_hi * d2_lo + d2_lo * d2_lo)
        .max(0.0)
        .sqrt();

    ((theta - delta_lo).clamp(-1.0, 1.0), (theta + delta_hi).clamp(-1.0, 1.0))
}

pub fn compute_w6_paired_stats(a: &[bool], b: &[bool]) -> W6PairedBinaryStats {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let (mut n11, mut n10, mut n01, mut n00) = (0usize, 0usize, 0usize, 0usize);
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        match (ai, bi) {
            (true, true) => n11 += 1,
            (true, false) => n10 += 1,
            (false, true) => n01 += 1,
            (false, false) => n00 += 1,
        }
    }
    let mc = paired_mcnemar_exact(n10, n01).ok();
    let mcnemar_p2 = mc.as_ref().map(|r| r.p_two_sided).unwrap_or(1.0);
    let mcnemar_p1 = mc.as_ref().map(|r| r.p_one_sided).unwrap_or(1.0);
    let d = n10 + n01;
    let (cp_lo, cp_hi) = if d == 0 {
        (0.0, 1.0)
    } else {
        clopper_pearson_95(n10, d)
    };
    let (nw_lo, nw_hi) = newcombe_method10_paired_95(n11, n10, n01, n00);
    let net_diff = (n10 as i64) - (n01 as i64);
    let rate_diff = if n == 0 {
        0.0
    } else {
        (net_diff as f64) / (n as f64)
    };
    W6PairedBinaryStats {
        n,
        n11,
        n10_wins: n10,
        n01_losses: n01,
        n00,
        a_solved: n11 + n10,
        b_solved: n11 + n01,
        net_diff,
        rate_diff,
        mcnemar_p2,
        mcnemar_p1,
        cp95_conditional_win_lo: cp_lo,
        cp95_conditional_win_hi: cp_hi,
        newcombe_ci95_lo_rate: nw_lo,
        newcombe_ci95_hi_rate: nw_hi,
        newcombe_ci95_lo_tasks: nw_lo * (n as f64),
        newcombe_ci95_hi_tasks: nw_hi * (n as f64),
    }
}

/// Deterministic one-sided sign-flip permutation test over family x knob cell net gains.
/// Uses `(ge + 1) / (iters + 1)` exact Monte Carlo p-value with SplitMix64 PRNG.
pub fn cell_sign_flip_permutation_p1(cell_nets: &[i64], iters: usize, seed: u64) -> f64 {
    let obs: i64 = cell_nets.iter().copied().sum();
    if obs <= 0 || iters == 0 {
        return 1.0;
    }
    let non_zero: Vec<i64> = cell_nets.iter().copied().filter(|&x| x != 0).collect();
    if non_zero.is_empty() {
        return 1.0;
    }
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut ge_count = 0usize;
    for _ in 0..iters {
        let mut sum = 0i64;
        let mut bits = 0u64;
        let mut avail = 0u32;
        for &val in &non_zero {
            if avail == 0 {
                bits = next_u64();
                avail = 64;
            }
            if (bits & 1) == 1 {
                sum += val;
            } else {
                sum -= val;
            }
            bits >>= 1;
            avail -= 1;
        }
        if sum >= obs {
            ge_count += 1;
        }
    }
    ((ge_count + 1) as f64) / ((iters + 1) as f64)
}

/// Descriptive 3-state outcome classification (`compile_fail`, `compiled_fail`, `pass`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreeState {
    CompileOrFormatFail,
    CompiledSemanticFail,
    Pass,
}

impl ThreeState {
    pub fn from_error_code(code: &str) -> Self {
        match code {
            "OK" => ThreeState::Pass,
            "E_RUST_PUBLIC_TEST_FAILED" | "E_RUST_HIDDEN_TEST_FAILED" | "E_RUST_TIMEOUT" => {
                ThreeState::CompiledSemanticFail
            }
            _ => ThreeState::CompileOrFormatFail,
        }
    }

    pub fn idx(self) -> usize {
        match self {
            ThreeState::CompileOrFormatFail => 0,
            ThreeState::CompiledSemanticFail => 1,
            ThreeState::Pass => 2,
        }
    }
}

pub fn compute_three_state_transition_matrix(a_codes: &[&str], b_codes: &[&str]) -> Value {
    assert_eq!(a_codes.len(), b_codes.len());
    let mut mat = [[0usize; 3]; 3]; // [b_state][a_state] (transition from baseline B -> arm A)
    let (mut b_comp, mut a_comp, mut b_pass, mut a_pass) = (0usize, 0usize, 0usize, 0usize);
    for (&ac, &bc) in a_codes.iter().zip(b_codes.iter()) {
        let sa = ThreeState::from_error_code(ac);
        let sb = ThreeState::from_error_code(bc);
        mat[sb.idx()][sa.idx()] += 1;
        if sb != ThreeState::CompileOrFormatFail {
            b_comp += 1;
        }
        if sa != ThreeState::CompileOrFormatFail {
            a_comp += 1;
        }
        if sb == ThreeState::Pass {
            b_pass += 1;
        }
        if sa == ThreeState::Pass {
            a_pass += 1;
        }
    }
    let n = a_codes.len().max(1) as f64;
    json!({
        "rows_baseline_cols_arm_order": ["compile_or_format_fail", "compiled_semantic_fail", "pass"],
        "matrix": mat,
        "baseline_compile_rate": (b_comp as f64) / n,
        "arm_compile_rate": (a_comp as f64) / n,
        "compile_rate_delta": ((a_comp as f64) - (b_comp as f64)) / n,
        "baseline_pass_given_compile": if b_comp == 0 { 0.0 } else { (b_pass as f64) / (b_comp as f64) },
        "arm_pass_given_compile": if a_comp == 0 { 0.0 } else { (a_pass as f64) / (a_comp as f64) },
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6FamilyBreadth {
    pub per_family: BTreeMap<String, Value>,
    pub positive_families: usize,
    pub negative_families: usize,
    pub lofo_min_net: i64,
    pub lofo_all_positive: bool,
}

pub fn compute_w6_family_breadth(
    families: &[W6Family],
    arm_passed: &[bool],
    base_passed: &[bool],
) -> W6FamilyBreadth {
    assert_eq!(families.len(), arm_passed.len());
    assert_eq!(families.len(), base_passed.len());
    let mut per_family = BTreeMap::new();
    let mut positive_families = 0usize;
    let mut negative_families = 0usize;
    let mut lofo_min_net = i64::MAX;

    for fam in W6Family::ALL {
        let (mut wins, mut losses, mut total, mut lofo_w, mut lofo_l) = (0, 0, 0, 0, 0);
        for ((&f, &a), &b) in families
            .iter()
            .zip(arm_passed.iter())
            .zip(base_passed.iter())
        {
            if f == fam {
                total += 1;
                if a && !b {
                    wins += 1;
                } else if !a && b {
                    losses += 1;
                }
            } else if a && !b {
                lofo_w += 1;
            } else if !a && b {
                lofo_l += 1;
            }
        }
        let net = (wins as i64) - (losses as i64);
        let lofo_net = (lofo_w as i64) - (lofo_l as i64);
        if net > 0 {
            positive_families += 1;
        } else if net < 0 {
            negative_families += 1;
        }
        lofo_min_net = lofo_min_net.min(lofo_net);
        per_family.insert(
            fam.code().to_string(),
            json!({
                "total": total,
                "wins": wins,
                "losses": losses,
                "net": net,
                "lofo_net_without_family": lofo_net,
            }),
        );
    }
    W6FamilyBreadth {
        per_family,
        positive_families,
        negative_families,
        lofo_min_net,
        lofo_all_positive: lofo_min_net > 0,
    }
}

/// Deterministic within-family, within-signature-class derangement for `arm_4_G1_shuffled_placebo`.
/// Returns `(donor_index_for_each_pos, singleton_strata_count)`.
/// Guarantees `donor[i] != i` (0 fixed points) whenever `items.len() >= 2`.
pub fn build_arm4_stratum_derangement(
    strata: &[(String, String)], // (family_code, sig_class)
    seed: u64,
) -> (Vec<usize>, usize) {
    let n = strata.len();
    let mut donor = vec![0usize; n];
    if n < 2 {
        return (donor, n);
    }
    let mut by_stratum: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for (idx, key) in strata.iter().enumerate() {
        by_stratum.entry(key.clone()).or_default().push(idx);
    }
    let mut rng = seed ^ 0xA076_1D64_78BD_642F;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let mut singletons_by_family: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut singleton_strata_count = 0usize;

    for ((fam, _sig), mut indices) in by_stratum {
        if indices.len() == 1 {
            singleton_strata_count += 1;
            singletons_by_family.entry(fam).or_default().push(indices[0]);
            continue;
        }
        // Deterministic Fisher-Yates shuffle + cyclic shift by 1 -> guaranteed 0 fixed points!
        for i in (1..indices.len()).rev() {
            let j = (next_u64() as usize) % (i + 1);
            indices.swap(i, j);
        }
        let m = indices.len();
        for pos in 0..m {
            donor[indices[pos]] = indices[(pos + 1) % m];
        }
    }

    // Handle any singleton strata: pair within same family first, or cycle globally if single-family singleton
    let mut global_leftovers = Vec::new();
    for (_fam, idxs) in singletons_by_family {
        if idxs.len() >= 2 {
            let m = idxs.len();
            for pos in 0..m {
                donor[idxs[pos]] = idxs[(pos + 1) % m];
            }
        } else {
            global_leftovers.push(idxs[0]);
        }
    }
    if global_leftovers.len() >= 2 {
        let m = global_leftovers.len();
        for pos in 0..m {
            donor[global_leftovers[pos]] = global_leftovers[(pos + 1) % m];
        }
    } else if let Some(&lone) = global_leftovers.first() {
        // Swap with a same-family item if available (else index 0 != lone)
        let partner = (0..n)
            .find(|&j| j != lone && strata[j].0 == strata[lone].0)
            .unwrap_or(if lone == 0 { 1 } else { 0 });
        let prev_partner_donor = donor[partner];
        donor[partner] = lone;
        donor[lone] = prev_partner_donor;
    }

    (donor, singleton_strata_count)
}

//! Pure-Rust zero-teacher causal ablation matrix (`eval_ablation.py`, `#100`) and
//! shared-pool root-to-tip lineage evaluator (`shared_pool_root_to_tip.py`, `#115`),
//! including exact pure-Rust Student-t CDF/PPF (`t_ppf(0.975, 7) == 2.3646242510102993`).

use crate::custody::sha256_bytes;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const ABLATION_SCHEMA: &str = "rwkv-clm-causal-ablation/1";
pub const R2T_SCHEMA: &str = "rwkv-clm-shared-pool-root-to-tip/1";
pub const REFERENCE_ARM: &str = "full";
pub const ARMS: [&str; 5] = [
    "full",
    "zero_state",
    "shuffled_state",
    "placebo_latent",
    "rules_comm",
];

// ---------------------------------------------------------------------------- Student-t (pure Rust)
fn lgamma_approx(z: f64) -> f64 {
    if z < 1.0 {
        return lgamma_approx(z + 1.0) - z.ln();
    }
    // Lanczos approximation (g = 7, n = 9), accuracy < 1e-14 for z >= 1.0.
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.5203681218851,
        -1259.1392167224028,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507343278686905,
        -0.13857109526572012,
        9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let tiny = 1e-300_f64;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    d = 1.0 / if d.abs() > tiny { d } else { tiny };
    let mut h = d;
    for m in 1..400 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        d = 1.0 / if d.abs() > tiny { d } else { tiny };
        c = 1.0 + aa / c;
        if c.abs() <= tiny {
            c = tiny;
        }
        h *= d * c;
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        d = 1.0 / if d.abs() > tiny { d } else { tiny };
        c = 1.0 + aa / c;
        if c.abs() <= tiny {
            c = tiny;
        }
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    h
}

fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln =
        lgamma_approx(a + b) - lgamma_approx(a) - lgamma_approx(b) + a * x.ln() + b * (-x).ln_1p();
    let front = ln.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        front * betacf(a, b, x) / a
    } else {
        1.0 - front * betacf(b, a, 1.0 - x) / b
    }
}

pub fn t_cdf(t: f64, df: usize) -> Result<f64> {
    if df < 1 {
        bail!("df must be >= 1");
    }
    let dff = df as f64;
    let x = dff / (dff + t * t);
    let tail = 0.5 * betainc(dff / 2.0, 0.5, x);
    Ok(if t >= 0.0 { 1.0 - tail } else { tail })
}

pub fn t_ppf(q: f64, df: usize) -> Result<f64> {
    if !(0.0 < q && q < 1.0) {
        bail!("q must be in (0, 1)");
    }
    if q < 0.5 {
        return Ok(-t_ppf(1.0 - q, df)?);
    }
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    while t_cdf(hi, df)? < q {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if t_cdf(mid, df)? < q {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-13 {
            break;
        }
    }
    Ok(0.5 * (lo + hi))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct T95Summary {
    pub n: usize,
    pub mean: f64,
    pub sd: Option<f64>,
    pub df: usize,
    pub t_critical: Option<f64>,
    pub ci95_t: Option<[f64; 2]>,
}

pub fn t95_summary(values: &[f64]) -> Result<T95Summary> {
    if values.is_empty() {
        bail!("t95 summary of an empty sequence");
    }
    let n = values.len();
    let mean = values.iter().sum::<f64>() / (n as f64);
    if n < 2 {
        return Ok(T95Summary {
            n,
            mean,
            sd: None,
            df: 0,
            t_critical: None,
            ci95_t: None,
        });
    }
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
    let sd = var.sqrt();
    let crit = t_ppf(0.975, n - 1)?;
    let margin = crit * sd / (n as f64).sqrt();
    Ok(T95Summary {
        n,
        mean,
        sd: Some(sd),
        df: n - 1,
        t_critical: Some(crit),
        ci95_t: Some([mean - margin, mean + margin]),
    })
}

// ---------------------------------------------------------------------------- Deterministic PRNG (SHA-256 stream)
struct DetRng {
    seed_key: Vec<u8>,
    counter: u64,
}

impl DetRng {
    fn new(tag: &str) -> Self {
        Self {
            seed_key: tag.as_bytes().to_vec(),
            counter: 0,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut h = Sha256::new();
        h.update(&self.seed_key);
        h.update(self.counter.to_le_bytes());
        self.counter += 1;
        let out = h.finalize();
        u64::from_le_bytes(out[0..8].try_into().unwrap())
    }

    fn next_f64_open(&mut self) -> f64 {
        // Uniform in (0, 1)
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u.clamp(1e-15, 1.0 - 1e-15)
    }

    fn next_gauss(&mut self) -> f64 {
        let u1 = self.next_f64_open();
        let u2 = self.next_f64_open();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Deterministic fixed-point-free Sattolo derangement (`{agent: donor_agent}`), input-order invariant.
pub fn derangement(agents: &[String], seed: u64) -> Result<BTreeMap<String, String>> {
    let unique: BTreeSet<&String> = agents.iter().collect();
    if unique.len() != agents.len() {
        bail!("duplicate agent ids");
    }
    let names: Vec<String> = unique.into_iter().cloned().collect();
    if names.len() < 2 {
        return Ok(names.into_iter().map(|a| (a.clone(), a)).collect());
    }
    let mut rng = DetRng::new(&format!(
        "{ABLATION_SCHEMA}:derangement:{seed}:{}",
        names.len()
    ));
    let mut perm: Vec<usize> = (0..names.len()).collect();
    for i in (1..perm.len()).rev() {
        let j = (rng.next_u64() as usize) % i;
        perm.swap(i, j);
    }
    Ok(names
        .iter()
        .enumerate()
        .map(|(i, a)| (a.clone(), names[perm[i]].clone()))
        .collect())
}

/// Matched-L2-norm placebo vector: seeded Gaussian direction rescaled to `||vector||`.
pub fn placebo_latent(vector: &[f64], seed: u64, salt: &str) -> Vec<f64> {
    let norm = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
    if vector.is_empty() || norm == 0.0 {
        return vec![0.0; vector.len()];
    }
    let mut rng = DetRng::new(&format!(
        "{ABLATION_SCHEMA}:placebo:{seed}:{salt}:{}",
        vector.len()
    ));
    loop {
        let d: Vec<f64> = (0..vector.len()).map(|_| rng.next_gauss()).collect();
        let dn = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        if dn > 0.0 {
            return d.into_iter().map(|x| x * norm / dn).collect();
        }
    }
}

// ---------------------------------------------------------------------------- Paired Cohort Aggregation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedCohort {
    pub index: usize,
    pub episodes: usize,
    pub reference: usize,
    pub arm: usize,
    pub gains: usize,
    pub losses: usize,
    pub ties: usize,
    pub delta: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedSummary {
    pub cohorts: Vec<PairedCohort>,
    pub summary: T95Summary,
    pub positive_cohorts: usize,
    pub negative_cohorts: usize,
    pub zero_cohorts: usize,
    pub net: i64,
    pub reference_total: usize,
    pub arm_total: usize,
}

pub fn paired_cohort(
    reference: &BTreeMap<String, bool>,
    arm: &BTreeMap<String, bool>,
    index: usize,
) -> Result<PairedCohort> {
    if reference.is_empty()
        || reference.len() != arm.len()
        || reference.keys().any(|k| !arm.contains_key(k))
    {
        bail!("cohort {index}: arm and reference scenario ids differ (never intersect silently)");
    }
    let mut gains = 0usize;
    let mut losses = 0usize;
    let mut ref_ok = 0usize;
    let mut arm_ok = 0usize;
    for (uid, &r) in reference {
        let a = arm[uid];
        if r {
            ref_ok += 1;
        }
        if a {
            arm_ok += 1;
        }
        if a && !r {
            gains += 1;
        } else if r && !a {
            losses += 1;
        }
    }
    let n = reference.len();
    Ok(PairedCohort {
        index,
        episodes: n,
        reference: ref_ok,
        arm: arm_ok,
        gains,
        losses,
        ties: n - gains - losses,
        delta: (gains as f64 - losses as f64) / (n as f64),
    })
}

pub fn paired_summary(
    reference: &[BTreeMap<String, bool>],
    arm: &[BTreeMap<String, bool>],
) -> Result<PairedSummary> {
    if reference.is_empty() || reference.len() != arm.len() {
        bail!("arm and reference need the same non-empty cohort list");
    }
    let mut cohorts = Vec::with_capacity(reference.len());
    for (i, (r, a)) in reference.iter().zip(arm.iter()).enumerate() {
        cohorts.push(paired_cohort(r, a, i)?);
    }
    let deltas: Vec<f64> = cohorts.iter().map(|c| c.delta).collect();
    let summary = t95_summary(&deltas)?;
    let positive_cohorts = deltas.iter().filter(|&&d| d > 0.0).count();
    let negative_cohorts = deltas.iter().filter(|&&d| d < 0.0).count();
    let zero_cohorts = deltas.iter().filter(|&&d| d == 0.0).count();
    let net: i64 = cohorts
        .iter()
        .map(|c| c.gains as i64 - c.losses as i64)
        .sum();
    let reference_total = cohorts.iter().map(|c| c.reference).sum();
    let arm_total = cohorts.iter().map(|c| c.arm).sum();
    Ok(PairedSummary {
        cohorts,
        summary,
        positive_cohorts,
        negative_cohorts,
        zero_cohorts,
        net,
        reference_total,
        arm_total,
    })
}

pub fn canonical_sha256<T: Serialize>(value: &T) -> Result<String> {
    let bytes = serde_json::to_vec(value)?;
    Ok(sha256_bytes(&bytes))
}

/// Alternating root->tip (even) / tip->root (odd) k-way cohort order (`shared_pool_root_to_tip.py`).
pub fn cohort_order(labels: &[String], index: usize) -> Vec<String> {
    if index.is_multiple_of(2) {
        labels.to_vec()
    } else {
        labels.iter().rev().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_t_df7_exact_quantile() {
        let q = t_ppf(0.975, 7).unwrap();
        assert!((q - 2.364624251592801).abs() < 1e-12, "got {q}");
    }

    #[test]
    fn derangement_and_placebo_invariants() {
        let agents: Vec<String> = (0..6).map(|i| format!("a{i}")).collect();
        let perm = derangement(&agents, 100).unwrap();
        for a in &agents {
            assert_ne!(&perm[a], a);
        }
        let rev: Vec<String> = agents.iter().rev().cloned().collect();
        assert_eq!(derangement(&rev, 100).unwrap(), perm);

        let v = vec![3.0, -4.0, 12.0, 0.0];
        let want_norm = 13.0;
        let p = placebo_latent(&v, 100, "m0");
        let got_norm = p.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((got_norm - want_norm).abs() < 1e-11);
        assert_eq!(p, placebo_latent(&v, 100, "m0"));
        assert_ne!(p, placebo_latent(&v, 100, "m1"));
    }

    #[test]
    fn paired_summary_computes_exact_deltas() {
        let full: Vec<BTreeMap<String, bool>> = (0..8)
            .map(|_| {
                ["u0", "u1", "u2", "u3"]
                    .into_iter()
                    .map(|u| (u.to_string(), true))
                    .collect()
            })
            .collect();
        let zero: Vec<BTreeMap<String, bool>> = (0..8)
            .map(|_| {
                ["u0", "u1", "u2", "u3"]
                    .into_iter()
                    .map(|u| (u.to_string(), u != "u0"))
                    .collect()
            })
            .collect();
        let s = paired_summary(&full, &zero).unwrap();
        assert_eq!(s.net, -8);
        assert_eq!(s.negative_cohorts, 8);
        assert_eq!(s.summary.df, 7);
        assert!((s.summary.mean + 0.25).abs() < 1e-12);
    }
}

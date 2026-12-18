//! Bit-exact Rust implementation of Python 3.12 `random.Random` (MT19937) and `SplitMix64`.
//!
//! Guarantees seed-for-seed scenario generation and binary MC rollout parity with
//! `python/src/rwkv_clm_adapter/sim/scenarios.py` and `sim/binary_verifier.py`.

use sha2::{Digest, Sha512};
use std::collections::HashSet;

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// Exact mirror of `scenario.rs` / `sim/scenarios.py` `SplitMix64`.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    s: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { s: seed }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        let idx = (self.next() as usize) % items.len();
        &items[idx]
    }
}

/// Bit-exact port of CPython 3.12's `random.Random` (MT19937, `version=2` seeding).
#[derive(Debug, Clone)]
pub struct PyRandom {
    mt: [u32; N],
    index: usize,
}

impl PyRandom {
    /// Seed from an unsigned 64-bit integer, matching `random.Random(seed)`.
    pub fn from_u64(seed: u64) -> Self {
        let mut key = Vec::with_capacity(2);
        let lo = (seed & 0xffff_ffff) as u32;
        let hi = (seed >> 32) as u32;
        key.push(lo);
        if hi != 0 {
            key.push(hi);
        }
        Self::init_by_array(&key)
    }

    /// Seed from a UTF-8 string using Python 3's default `version=2` seeding:
    /// `int.from_bytes(b + sha512(b).digest(), 'big')` split into 32-bit little-endian words.
    pub fn from_str_seed(s: &str) -> Self {
        let bytes = s.as_bytes();
        let digest = Sha512::digest(bytes);
        let mut buf = Vec::with_capacity(bytes.len() + digest.len());
        buf.extend_from_slice(bytes);
        buf.extend_from_slice(&digest);
        Self::from_be_bytes(&buf)
    }

    fn from_be_bytes(buf: &[u8]) -> Self {
        if buf.is_empty() {
            return Self::init_by_array(&[0]);
        }
        let mut key = Vec::with_capacity(buf.len().div_ceil(4));
        let mut end = buf.len();
        while end > 0 {
            let start = end.saturating_sub(4);
            let mut word = 0u32;
            for &b in &buf[start..end] {
                word = (word << 8) | u32::from(b);
            }
            key.push(word);
            end = start;
        }
        while key.len() > 1 && *key.last().unwrap_or(&1) == 0 {
            key.pop();
        }
        Self::init_by_array(&key)
    }

    fn init_genrand(s: u32) -> Self {
        let mut mt = [0u32; N];
        mt[0] = s;
        for mti in 1..N {
            mt[mti] = 1_812_433_253u32
                .wrapping_mul(mt[mti - 1] ^ (mt[mti - 1] >> 30))
                .wrapping_add(mti as u32);
        }
        Self { mt, index: N }
    }

    fn init_by_array(init_key: &[u32]) -> Self {
        let mut rng = Self::init_genrand(19_650_218);
        let mut i: usize = 1;
        let mut j: usize = 0;
        let key_len = init_key.len();
        let mut k = N.max(key_len);
        while k > 0 {
            rng.mt[i] = (rng.mt[i]
                ^ ((rng.mt[i - 1] ^ (rng.mt[i - 1] >> 30)).wrapping_mul(1_664_525)))
            .wrapping_add(init_key[j])
            .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                rng.mt[0] = rng.mt[N - 1];
                i = 1;
            }
            if j >= key_len {
                j = 0;
            }
            k -= 1;
        }
        for _ in 0..(N - 1) {
            rng.mt[i] = (rng.mt[i]
                ^ ((rng.mt[i - 1] ^ (rng.mt[i - 1] >> 30)).wrapping_mul(1_566_083_941)))
            .wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                rng.mt[0] = rng.mt[N - 1];
                i = 1;
            }
        }
        rng.mt[0] = 0x8000_0000;
        rng
    }

    /// Generate a random 32-bit unsigned integer (exact `genrand_uint32`).
    pub fn genrand_u32(&mut self) -> u32 {
        const MAG01: [u32; 2] = [0x0, MATRIX_A];
        if self.index >= N {
            for kk in 0..(N - M) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ MAG01[(y & 0x1) as usize];
            }
            for kk in (N - M)..(N - 1) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk.wrapping_add(M).wrapping_sub(N)]
                    ^ (y >> 1)
                    ^ MAG01[(y & 0x1) as usize];
            }
            let y = (self.mt[N - 1] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
            self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ MAG01[(y & 0x1) as usize];
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// Exact Python `Random.random()` -> `f64` in `[0.0, 1.0)`.
    pub fn random(&mut self) -> f64 {
        let a = (self.genrand_u32() >> 5) as f64;
        let b = (self.genrand_u32() >> 6) as f64;
        (a * 67_108_864.0 + b) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Exact Python `Random.getrandbits(k)` for `0 <= k <= 64`.
    pub fn getrandbits(&mut self, k: u32) -> u64 {
        if k == 0 {
            return 0;
        }
        if k <= 32 {
            return u64::from(self.genrand_u32() >> (32 - k));
        }
        assert!(k <= 64, "getrandbits supports up to 64 bits");
        let lo = u64::from(self.genrand_u32());
        let rem = k - 32;
        let hi = u64::from(self.genrand_u32() >> (32 - rem));
        lo | (hi << 32)
    }

    /// Exact Python `Random._randbelow_with_getrandbits(n)`.
    /// Note: for `n == 1`, Python still computes `k = 1` and consumes from MT19937 until `r < 1`.
    pub fn randbelow(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let k = usize::BITS - n.leading_zeros();
        loop {
            let r = self.getrandbits(k) as usize;
            if r < n {
                return r;
            }
        }
    }

    /// Exact Python `Random.randrange(start, stop)`.
    pub fn randrange(&mut self, start: usize, stop: usize) -> usize {
        assert!(stop > start, "empty range for randrange");
        start + self.randbelow(stop - start)
    }

    /// Exact Python `Random.randint(a, b)` (inclusive).
    pub fn randint(&mut self, a: usize, b: usize) -> usize {
        self.randrange(a, b + 1)
    }

    /// Exact Python `Random.uniform(a, b)`.
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }

    /// Exact Python `Random.choice(seq)`.
    pub fn choice<'a, T>(&mut self, seq: &'a [T]) -> &'a T {
        assert!(!seq.is_empty(), "Cannot choose from an empty sequence");
        let idx = self.randbelow(seq.len());
        &seq[idx]
    }

    /// Exact Python `Random.choices(population, weights=weights, k=1)[0]`.
    pub fn choices_one<'a, T>(&mut self, population: &'a [T], weights: &[f64]) -> &'a T {
        assert_eq!(population.len(), weights.len());
        assert!(!population.is_empty());
        let mut cum = Vec::with_capacity(weights.len());
        let mut acc = 0.0f64;
        for &w in weights {
            acc += w;
            cum.push(acc);
        }
        let total = *cum.last().unwrap() + 0.0;
        assert!(total > 0.0 && total.is_finite());
        let x = self.random() * total;
        let hi = population.len() - 1;
        // Exact Python bisect_right(cum, x, 0, hi)
        let mut lo = 0usize;
        let mut high = hi;
        while lo < high {
            let mid = (lo + high) / 2;
            if x < cum[mid] {
                high = mid;
            } else {
                lo = mid + 1;
            }
        }
        &population[lo]
    }

    /// Exact Python `Random.shuffle(x)`.
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            let j = self.randbelow(i + 1);
            x.swap(i, j);
        }
    }

    /// Exact Python `Random.sample(population, k)`.
    pub fn sample<T: Clone>(&mut self, population: &[T], k: usize) -> Vec<T> {
        let n = population.len();
        assert!(k <= n, "Sample larger than population");
        let mut result = Vec::with_capacity(k);
        let mut setsize: usize = 21;
        if k > 5 {
            let exp = ((k * 3) as f64).log(4.0).ceil() as u32;
            setsize += 4usize.pow(exp);
        }
        if n <= setsize {
            let mut pool = population.to_vec();
            for i in 0..k {
                let j = self.randbelow(n - i);
                result.push(pool[j].clone());
                pool[j] = pool[n - i - 1].clone();
            }
        } else {
            let mut selected = HashSet::with_capacity(k);
            for _ in 0..k {
                let mut j = self.randbelow(n);
                while !selected.insert(j) {
                    j = self.randbelow(n);
                }
                result.push(population[j].clone());
            }
        }
        result
    }
}

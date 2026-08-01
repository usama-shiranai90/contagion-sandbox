//! Seeded pseudo-random number generation and the sampling distributions the
//! model needs.
//!
//! Everything stochastic in the simulator draws from [`Pcg32`]. Nothing calls
//! into the platform RNG, and nothing is seeded from the clock: identical seed
//! plus identical parameters must produce a bit-identical run, because that is
//! what makes the URL permalinks of M4 meaningful. Validation test 5 asserts it.
//!
//! PCG32 is the XSH-RR 64/32 variant of O'Neill's permuted congruential
//! generator: a 64-bit LCG whose output is permuted down to 32 bits. It is
//! chosen over a Mersenne Twister because the state is two words (so a
//! generator can live in a register and be cheaply cloned per stream), and over
//! a raw LCG because the output permutation removes the low-bit regularity that
//! would otherwise show up in exactly the place we care about — the repeated
//! low-probability Bernoulli trials of the transmission loop.

/// LCG multiplier from the reference PCG implementation.
const MULT: u64 = 6_364_136_223_846_793_005;

/// Distinct stream constants, so that structurally independent parts of a run
/// do not consume each other's draws.
///
/// Two generators seeded identically but on different streams produce unrelated
/// sequences. Giving network construction its own stream means that changing an
/// epidemiological parameter leaves the generated contact network bit-identical,
/// which is what lets the UI say "same network, different β" honestly.
pub mod streams {
    /// Contact-network construction.
    pub const NETWORK: u64 = 0x9E37_79B9_7F4A_7C15;
    /// Epidemic dynamics: transmission, sojourn times, seeding.
    pub const EPIDEMIC: u64 = 0xBF58_476D_1CE4_E5B9;
    /// Intervention roll-out: vaccination targeting, tracing, detection.
    pub const INTERVENTION: u64 = 0x94D0_49BB_1331_11EB;
    /// The network-graph inspector's subgraph sampling.
    ///
    /// Resampling the inspector picture must not perturb the epidemic it is
    /// inspecting, so it draws on a stream of its own rather than borrowing one
    /// of the above.
    pub const INSPECTOR: u64 = 0xC0FF_EE15_A5A5_5EED;
}

/// A seeded PCG32 generator.
#[derive(Clone, Debug)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    /// Creates a generator from a user-visible `seed` on a given `stream`.
    ///
    /// Follows the reference `pcg32_srandom_r` seeding procedure. The stream
    /// constant is forced odd, which is what guarantees the full 2^64 period.
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Pcg32 {
            state: 0,
            inc: (stream << 1) | 1,
        };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        rng.next_u32();
        rng
    }

    /// Draws the next 32 bits.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        // The permutation is applied to the *pre-advance* state, per the
        // reference implementation. Doing it the other way round is a subtle
        // and popular way to get a generator that still looks random but is not
        // PCG32.
        let old = self.state;
        self.state = old.wrapping_mul(MULT).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Draws a uniform integer in `[0, bound)`.
    ///
    /// Uses Lemire's multiply-shift method: one multiply in the common case,
    /// with a rejection loop that runs with probability under `bound / 2^32`.
    /// Rejection (rather than a modulo) is what keeps the distribution exactly
    /// uniform, which matters because this is how neighbours and households are
    /// chosen and a bias there would quietly distort the network.
    #[inline]
    pub fn below(&mut self, bound: u32) -> u32 {
        debug_assert!(bound > 0, "bound must be positive");
        let mut product = (self.next_u32() as u64).wrapping_mul(bound as u64);
        let mut low = product as u32;
        if low < bound {
            let threshold = bound.wrapping_neg() % bound;
            while low < threshold {
                product = (self.next_u32() as u64).wrapping_mul(bound as u64);
                low = product as u32;
            }
        }
        (product >> 32) as u32
    }

    /// Draws a uniform integer in `[0, bound)` for `usize` bounds.
    #[inline]
    pub fn below_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0, "bound must be positive");
        debug_assert!(bound <= u32::MAX as usize, "bound exceeds generator range");
        self.below(bound as u32) as usize
    }

    /// Draws a uniform `f64` in `[0, 1)` with a full 53-bit mantissa.
    ///
    /// Two draws rather than one. The single-draw form (`next_u32() * 2^-32`)
    /// has only 2^32 distinct outputs, which is visible as a floor on the
    /// smallest representable per-contact probability — precisely the regime the
    /// transmission loop spends its time in.
    #[inline]
    pub fn unit(&mut self) -> f64 {
        let hi = (self.next_u32() >> 5) as u64; // 27 bits
        let lo = (self.next_u32() >> 6) as u64; // 26 bits
        ((hi << 26) | lo) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Draws a uniform `f64` in `(0, 1]`.
    ///
    /// For use where the value is about to be passed to `ln`.
    #[inline]
    pub fn unit_positive(&mut self) -> f64 {
        1.0 - self.unit()
    }

    /// Draws a uniform `f64` in `(0, 1]` from a **single** 32-bit word.
    ///
    /// Half the cost of [`Pcg32::unit_positive`], at 32 bits of resolution
    /// instead of 53. Reserved for the transmission hot loop's skip sampling,
    /// where the coarser grid is provably harmless: the result is fed to `ln`
    /// and divided by `ln(1−p)` to produce an integer skip distance, so the
    /// granularity that matters is the skip, not the mantissa. The smallest
    /// representable non-zero value is 2⁻³², nine orders of magnitude below any
    /// per-contact probability the model produces.
    ///
    /// Never zero, so the logarithm is always finite.
    #[inline]
    pub fn unit32_positive(&mut self) -> f64 {
        (self.next_u32() as f64 + 1.0) * (1.0 / 4_294_967_296.0)
    }

    /// Returns `true` with probability `p`.
    #[inline]
    pub fn bernoulli(&mut self, p: f64) -> bool {
        // Short-circuit the degenerate cases *without* consuming a draw, so that
        // disabling a mechanism by setting its probability to zero does not
        // shift every subsequent draw in the run.
        if p <= 0.0 {
            return false;
        }
        if p >= 1.0 {
            return true;
        }
        self.unit() < p
    }

    /// Draws from an exponential distribution with the given `rate`.
    #[inline]
    pub fn exponential(&mut self, rate: f64) -> f64 {
        -self.unit_positive().ln() / rate
    }

    /// Draws a standard normal deviate by the Marsaglia polar method.
    ///
    /// The second deviate the polar method produces is discarded rather than
    /// cached. Caching would make the number of draws consumed depend on call
    /// history, which is a needless hazard for a generator whose reproducibility
    /// is a user-facing feature.
    pub fn normal(&mut self) -> f64 {
        loop {
            let u = 2.0 * self.unit() - 1.0;
            let v = 2.0 * self.unit() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                return u * (-2.0 * s.ln() / s).sqrt();
            }
        }
    }

    /// Draws from a gamma distribution with the given `shape` and `scale`.
    ///
    /// Marsaglia–Tsang squeeze method, with the Johnk/boost power transform for
    /// `shape < 1`.
    ///
    /// Gamma rather than exponential sojourn times is a deliberate modelling
    /// decision, not a flourish. An exponential latent period puts its mode at
    /// zero and carries an implausibly long tail, so a nontrivial fraction of
    /// agents become infectious almost immediately on exposure. That inflates
    /// early growth and — because it front-loads transmission relative to
    /// symptom onset — systematically overstates how much any symptom-triggered
    /// intervention can achieve. See `VALIDATION.md`.
    pub fn gamma(&mut self, shape: f64, scale: f64) -> f64 {
        debug_assert!(shape > 0.0 && scale > 0.0);

        if shape < 1.0 {
            let boost = self.unit_positive().powf(1.0 / shape);
            return self.gamma(shape + 1.0, scale) * boost;
        }

        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.unit_positive();
            let x2 = x * x;
            // Cheap squeeze first; the expensive logarithmic test runs rarely.
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v3 * scale;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v3 + v3.ln()) {
                return d * v3 * scale;
            }
        }
    }

    /// Draws the number of failures before the first success in independent
    /// Bernoulli trials of probability `p`, given `ln(1 - p)` precomputed.
    ///
    /// This is the primitive behind skip sampling. Rather than testing every one
    /// of an agent's `k` neighbours against a small probability `p`, we jump
    /// directly to the next success, consuming one draw per *success* instead of
    /// one per neighbour. The caller precomputes `ln(1 - p)` because it is
    /// constant across a whole traversal and a logarithm per skip would undo the
    /// saving.
    #[inline]
    pub fn geometric_skip(&mut self, ln_1m_p: f64) -> u64 {
        debug_assert!(ln_1m_p < 0.0);
        let u = self.unit32_positive();
        (u.ln() / ln_1m_p).floor() as u64
    }

    /// Shuffles a slice uniformly in place (Fisher–Yates, back to front).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        if items.len() < 2 {
            return;
        }
        for i in (1..items.len()).rev() {
            let j = self.below_usize(i + 1);
            items.swap(i, j);
        }
    }

    /// Draws an index in `[0, weights.len())` proportional to `weights`.
    ///
    /// Linear scan; intended for short, fixed tables such as the household-size
    /// distribution, not for hot loops.
    pub fn weighted_index(&mut self, weights: &[f64]) -> usize {
        debug_assert!(!weights.is_empty());
        let total: f64 = weights.iter().sum();
        let mut target = self.unit() * total;
        for (i, w) in weights.iter().enumerate() {
            target -= w;
            if target < 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sample mean and variance of a slice.
    fn moments(xs: &[f64]) -> (f64, f64) {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
        (mean, var)
    }

    #[test]
    fn same_seed_same_sequence() {
        let mut a = Pcg32::new(12345, streams::EPIDEMIC);
        let mut b = Pcg32::new(12345, streams::EPIDEMIC);
        for _ in 0..10_000 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = Pcg32::new(1, streams::EPIDEMIC);
        let mut b = Pcg32::new(2, streams::EPIDEMIC);
        let differing = (0..1_000).filter(|_| a.next_u32() != b.next_u32()).count();
        assert!(differing > 990, "sequences should be essentially unrelated");
    }

    #[test]
    fn different_streams_diverge() {
        let mut a = Pcg32::new(7, streams::NETWORK);
        let mut b = Pcg32::new(7, streams::EPIDEMIC);
        let differing = (0..1_000).filter(|_| a.next_u32() != b.next_u32()).count();
        assert!(differing > 990, "streams should be independent");
    }

    #[test]
    fn unit_is_in_range_and_uniform() {
        let mut rng = Pcg32::new(99, streams::EPIDEMIC);
        let xs: Vec<f64> = (0..200_000).map(|_| rng.unit()).collect();
        assert!(xs.iter().all(|&x| (0.0..1.0).contains(&x)));
        let (mean, var) = moments(&xs);
        assert!((mean - 0.5).abs() < 0.005, "mean {mean}");
        assert!((var - 1.0 / 12.0).abs() < 0.002, "var {var}");
    }

    /// A chi-square goodness-of-fit test over 64 bins. Guards against the
    /// low-bit structure a bare LCG would show here.
    #[test]
    fn unit_passes_chi_square() {
        const BINS: usize = 64;
        const N: usize = 640_000;
        let mut rng = Pcg32::new(2024, streams::EPIDEMIC);
        let mut counts = [0u32; BINS];
        for _ in 0..N {
            counts[(rng.unit() * BINS as f64) as usize] += 1;
        }
        let expected = N as f64 / BINS as f64;
        let chi2: f64 = counts
            .iter()
            .map(|&c| {
                let d = c as f64 - expected;
                d * d / expected
            })
            .sum();
        // 63 degrees of freedom; the 0.999 quantile is ~ 112.
        assert!(chi2 < 112.0, "chi-square {chi2} on {BINS} bins");
    }

    #[test]
    fn below_is_in_range_and_unbiased() {
        let mut rng = Pcg32::new(5, streams::NETWORK);
        // 7 does not divide 2^32, so a naive modulo would bias the low values.
        let mut counts = [0u32; 7];
        const N: usize = 700_000;
        for _ in 0..N {
            let v = rng.below(7);
            assert!(v < 7);
            counts[v as usize] += 1;
        }
        let expected = N as f64 / 7.0;
        for (i, &c) in counts.iter().enumerate() {
            let rel = (c as f64 - expected).abs() / expected;
            assert!(rel < 0.02, "bucket {i} off by {rel}");
        }
    }

    #[test]
    fn bernoulli_hits_its_rate() {
        let mut rng = Pcg32::new(31, streams::EPIDEMIC);
        for p in [0.01, 0.25, 0.5, 0.9] {
            const N: usize = 200_000;
            let hits = (0..N).filter(|_| rng.bernoulli(p)).count() as f64 / N as f64;
            assert!((hits - p).abs() < 0.005, "p={p} observed={hits}");
        }
    }

    #[test]
    fn bernoulli_extremes_consume_no_draws() {
        // Setting a probability to zero must not shift the rest of the run.
        let mut a = Pcg32::new(8, streams::EPIDEMIC);
        let mut b = Pcg32::new(8, streams::EPIDEMIC);
        assert!(!a.bernoulli(0.0));
        assert!(a.bernoulli(1.0));
        assert_eq!(a.next_u32(), b.next_u32());
    }

    #[test]
    fn normal_matches_its_moments() {
        let mut rng = Pcg32::new(77, streams::EPIDEMIC);
        let xs: Vec<f64> = (0..200_000).map(|_| rng.normal()).collect();
        let (mean, var) = moments(&xs);
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((var - 1.0).abs() < 0.02, "var {var}");
    }

    /// Gamma(shape, scale) has mean `shape * scale` and variance
    /// `shape * scale^2`. Checked across the boundary at shape = 1, since
    /// shape < 1 takes a different code path.
    #[test]
    fn gamma_matches_its_moments() {
        for (shape, scale) in [(0.5, 2.0), (1.0, 1.0), (4.0, 0.75), (9.0, 0.5)] {
            let mut rng = Pcg32::new(4242, streams::EPIDEMIC);
            let xs: Vec<f64> = (0..200_000).map(|_| rng.gamma(shape, scale)).collect();
            assert!(xs.iter().all(|&x| x > 0.0));
            let (mean, var) = moments(&xs);
            let (want_mean, want_var) = (shape * scale, shape * scale * scale);
            assert!(
                (mean - want_mean).abs() / want_mean < 0.02,
                "shape={shape} scale={scale}: mean {mean} want {want_mean}"
            );
            assert!(
                (var - want_var).abs() / want_var < 0.05,
                "shape={shape} scale={scale}: var {var} want {want_var}"
            );
        }
    }

    /// Skip sampling must be distributionally identical to testing every trial.
    #[test]
    fn geometric_skip_matches_per_trial_bernoulli() {
        const P: f64 = 0.02;
        const TRIALS: u64 = 500;
        const REPS: usize = 20_000;

        let mut direct_rng = Pcg32::new(11, streams::EPIDEMIC);
        let mut direct = 0usize;
        for _ in 0..REPS {
            direct += (0..TRIALS).filter(|_| direct_rng.bernoulli(P)).count();
        }

        let mut skip_rng = Pcg32::new(12, streams::EPIDEMIC);
        let ln_1m_p = (1.0 - P).ln();
        let mut skipped = 0usize;
        for _ in 0..REPS {
            let mut i = skip_rng.geometric_skip(ln_1m_p);
            while i < TRIALS {
                skipped += 1;
                i += 1 + skip_rng.geometric_skip(ln_1m_p);
            }
        }

        let expected = P * TRIALS as f64 * REPS as f64;
        for (label, observed) in [("direct", direct as f64), ("skip", skipped as f64)] {
            let rel = (observed - expected).abs() / expected;
            assert!(rel < 0.02, "{label}: {observed} vs expected {expected}");
        }
    }

    #[test]
    fn shuffle_is_a_permutation() {
        let mut rng = Pcg32::new(3, streams::NETWORK);
        let mut items: Vec<u32> = (0..1_000).collect();
        rng.shuffle(&mut items);
        let mut sorted = items.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..1_000).collect::<Vec<u32>>());
        assert_ne!(
            items, sorted,
            "a 1000-element shuffle should move something"
        );
    }

    #[test]
    fn weighted_index_respects_weights() {
        let mut rng = Pcg32::new(6, streams::NETWORK);
        let weights = [0.1, 0.6, 0.3];
        const N: usize = 200_000;
        let mut counts = [0usize; 3];
        for _ in 0..N {
            counts[rng.weighted_index(&weights)] += 1;
        }
        for (i, &w) in weights.iter().enumerate() {
            let observed = counts[i] as f64 / N as f64;
            assert!(
                (observed - w).abs() < 0.005,
                "bucket {i}: {observed} vs {w}"
            );
        }
    }
}

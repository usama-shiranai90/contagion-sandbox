//! Closed-form epidemiological results, for validating the simulator against
//! something other than "the curve looks about right".
//!
//! Everything here is computed independently of the simulation loop. The
//! simulator walks a graph drawing Bernoulli trials; these functions evaluate
//! analytic percolation results. When they agree, that agreement means
//! something, because there is no shared code path that could make both wrong in
//! the same direction.

use crate::DT_DAYS;
use crate::params::{EpidemicParams, Layer};
use crate::rng::{Pcg32, streams};
use crate::sim::draw_ticks;

/// Per-contact transmissibility `T`: the probability that an infected agent
/// eventually infects a given susceptible neighbour on `layer`, integrated over
/// the whole infectious period.
///
/// This is *not* `1 − exp(−β·w·D)` for the mean duration `D`. The sojourn time
/// is random, and the exponential is convex, so substituting the mean duration
/// into the escape probability is systematically wrong (Jensen's inequality) —
/// it overstates `T`, and therefore overstates R₀, by several percent at
/// realistic parameters. The expectation is taken over the duration
/// distribution, not inside it.
///
/// The two-branch structure matters too: a symptomatic agent transmits across a
/// presymptomatic phase and then a symptomatic phase at different
/// infectiousness, while an asymptomatic agent has a single phase at a third.
///
/// Estimated by Monte Carlo over `samples` draws from the sojourn
/// distributions, using its own generator so it never disturbs a run.
pub fn expected_transmissibility(
    params: &EpidemicParams,
    layer: Layer,
    samples: u32,
    seed: u64,
) -> f64 {
    let weight = params.layer_weight(layer);
    if weight <= 0.0 || params.beta <= 0.0 || samples == 0 {
        return 0.0;
    }

    let per_tick = |infectiousness: f64| -> f64 {
        1.0 - (-params.beta * weight * infectiousness * DT_DAYS).exp()
    };
    let escape_pre = 1.0 - per_tick(params.inf_presymptomatic);
    let escape_sym = 1.0 - per_tick(params.inf_symptomatic);
    let escape_asym = 1.0 - per_tick(params.inf_asymptomatic);

    let mut rng = Pcg32::new(seed, streams::EPIDEMIC);
    let mut total = 0.0f64;
    for _ in 0..samples {
        let escape = if rng.bernoulli(params.p_symptomatic) {
            let pre = draw_ticks(&mut rng, params.presymptomatic);
            let sym = draw_ticks(&mut rng, params.symptomatic);
            escape_pre.powi(pre as i32) * escape_sym.powi(sym as i32)
        } else {
            let asym = draw_ticks(&mut rng, params.asymptomatic);
            escape_asym.powi(asym as i32)
        };
        total += 1.0 - escape;
    }
    total / samples as f64
}

/// Basic reproduction number on a configuration-model network.
///
/// `R₀ = T · (⟨k²⟩ − ⟨k⟩) / ⟨k⟩`
///
/// The branching factor is the mean *excess* degree, not the mean degree.
/// Arriving along an edge lands you on a vertex with probability proportional to
/// its degree, so the number of onward contacts is size-biased, and one of them
/// is the edge you came in on. On a homogeneous graph the distinction is a
/// rounding error; on a scale-free one it is the entire story, because
/// `⟨k²⟩` is dominated by hubs.
#[inline]
pub fn reproduction_number(transmissibility: f64, mean_excess_degree: f64) -> f64 {
    transmissibility * mean_excess_degree
}

/// Attack rate predicted by the final-size relation `1 − R∞ = exp(−R₀ · R∞)`.
///
/// Returns zero at or below threshold. Solved by bisection on
/// `f(R) = 1 − exp(−R₀R) − R`, which is positive just above zero when `R₀ > 1`
/// and negative at `R = 1`.
///
/// On an Erdős–Rényi graph this relation is exact in the large-`n` limit and not
/// merely an approximation: for a Poisson degree distribution the generating
/// function satisfies `G₀ = G₁`, and the network final-size equation collapses
/// to precisely this transcendental form.
pub fn final_size(r0: f64) -> f64 {
    if r0 <= 1.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if 1.0 - (-r0 * mid).exp() > mid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// R₀ across all three contact layers, as the spectral radius of the
/// next-generation matrix.
///
/// A single-layer R₀ is `T · excess degree`. With several layers active that is
/// no longer the branching factor, because an agent infected through one layer
/// still goes on to transmit through all of them. Summing the per-layer figures
/// is also wrong: it double-counts the edge the infection arrived along.
///
/// The correct object is the next-generation matrix `K`, where `K[i][j]` is the
/// expected number of layer-`j` infections caused by an agent that was itself
/// infected through layer `i`:
///
/// ```text
/// K[i][j] = T_j · ⟨k_j⟩        for i ≠ j   (unbiased: arrival says nothing
///                                            about degree in another layer)
/// K[i][i] = T_i · excess_i                 (size-biased: arriving along a
///                                            layer-i edge lands on a
///                                            high-degree layer-i vertex)
/// ```
///
/// R₀ is its dominant eigenvalue, found here by power iteration — three
/// dimensions, non-negative, converges in a handful of steps.
///
/// **This is an approximation, and it is optimistic for the household layer.**
/// The derivation assumes each layer is locally tree-like, which is exactly what
/// a household clique is not: once one housemate is infected the others are
/// rapidly exposed to each other as well as to the index case, so the clique
/// saturates instead of branching. Treat the figure as an ordering device, not a
/// prediction. `VALIDATION.md` compares against closed forms only on
/// single-layer networks, where no such approximation is involved.
pub fn multiplex_reproduction_number(
    transmissibility: [f64; crate::params::LAYER_COUNT],
    mean_degree: [f64; crate::params::LAYER_COUNT],
    excess_degree: [f64; crate::params::LAYER_COUNT],
) -> f64 {
    const N: usize = crate::params::LAYER_COUNT;

    let mut matrix = [[0.0f64; N]; N];
    for (i, row) in matrix.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let degree = if i == j {
                excess_degree[j]
            } else {
                mean_degree[j]
            };
            *cell = transmissibility[j] * degree.max(0.0);
        }
    }

    let mut vector = [1.0f64; N];
    let mut eigenvalue = 0.0f64;
    for _ in 0..1_000 {
        let mut next = [0.0f64; N];
        for (i, row) in matrix.iter().enumerate() {
            for (j, &cell) in row.iter().enumerate() {
                next[i] += cell * vector[j];
            }
        }
        let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-300 {
            return 0.0;
        }
        for value in next.iter_mut() {
            *value /= norm;
        }
        if (norm - eigenvalue).abs() < 1e-12 {
            return norm;
        }
        eigenvalue = norm;
        vector = next;
    }
    eigenvalue
}

/// Probability that an infection seeded at a uniformly random vertex grows into
/// a large outbreak, given the network's degree distribution.
///
/// This is emphatically **not** the well-mixed `1 − 1/R₀`, and the gap between
/// them is one of the more counterintuitive facts the tool can demonstrate. On a
/// scale-free network the branching factor R₀ is set by the mean *excess* degree
/// and is inflated by rare hubs, while a randomly chosen index case is almost
/// always one of the many low-degree vertices. So an epidemic can be firmly
/// supercritical — guaranteed to be explosive *if* it establishes — and still
/// fail to establish from the great majority of index cases. Superspreading and
/// frequent stuttering extinction are the same fact seen from two ends.
///
/// Standard bond-percolation result on a configuration model. With `G₀` the
/// degree generating function and `G₁` the excess-degree generating function,
/// solve `u = G₁(1 − T(1 − u))` for the smallest fixed point, then the outbreak
/// probability is `1 − G₀(1 − T(1 − u))`.
///
/// The fixed point is found by iteration from `u = 0`, which converges upward to
/// the smallest root — the physically meaningful one.
pub fn outbreak_probability(degrees: &[u32], transmissibility: f64) -> f64 {
    if degrees.is_empty() || transmissibility <= 0.0 {
        return 0.0;
    }

    let max_degree = degrees.iter().copied().max().unwrap_or(0) as usize;
    let mut counts = vec![0u64; max_degree + 1];
    for &d in degrees {
        counts[d as usize] += 1;
    }
    let n = degrees.len() as f64;
    let pk: Vec<f64> = counts.iter().map(|&c| c as f64 / n).collect();

    let mean_degree: f64 = pk.iter().enumerate().map(|(k, &p)| k as f64 * p).sum();
    if mean_degree <= 0.0 {
        return 0.0;
    }

    let g0 = |x: f64| -> f64 {
        pk.iter()
            .enumerate()
            .map(|(k, &p)| if p == 0.0 { 0.0 } else { p * x.powi(k as i32) })
            .sum()
    };
    let g1 = |x: f64| -> f64 {
        pk.iter()
            .enumerate()
            .skip(1)
            .map(|(k, &p)| {
                if p == 0.0 {
                    0.0
                } else {
                    k as f64 * p / mean_degree * x.powi(k as i32 - 1)
                }
            })
            .sum()
    };

    let mut u = 0.0f64;
    for _ in 0..50_000 {
        let next = g1(1.0 - transmissibility * (1.0 - u));
        if (next - u).abs() < 1e-13 {
            u = next;
            break;
        }
        u = next;
    }

    (1.0 - g0(1.0 - transmissibility * (1.0 - u))).clamp(0.0, 1.0)
}

/// Finds the `β` that gives a target R₀ on a network of the given mean excess
/// degree.
///
/// Bisection, exploiting that `T` increases monotonically with `β`. This is what
/// makes "same R₀, different network" an honest comparison rather than a
/// rhetorical one: β is re-solved for each topology so that the branching factor
/// really is held fixed and only the *shape* of the degree distribution varies.
pub fn solve_beta_for_r0(
    params: &EpidemicParams,
    layer: Layer,
    mean_excess_degree: f64,
    target_r0: f64,
    samples: u32,
    seed: u64,
) -> f64 {
    if target_r0 <= 0.0 || mean_excess_degree <= 0.0 {
        return 0.0;
    }
    let r0_at = |beta: f64| {
        let probe = EpidemicParams {
            beta,
            ..params.clone()
        };
        reproduction_number(
            expected_transmissibility(&probe, layer, samples, seed),
            mean_excess_degree,
        )
    };

    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    // Expand until the target is bracketed. T saturates at 1, so an unreachable
    // target would loop forever without the cap.
    let mut guard = 0;
    while r0_at(hi) < target_r0 && guard < 40 {
        hi *= 2.0;
        guard += 1;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if r0_at(mid) < target_r0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::GammaSpec;

    #[test]
    fn final_size_is_zero_at_or_below_threshold() {
        assert_eq!(final_size(0.5), 0.0);
        assert_eq!(final_size(1.0), 0.0);
    }

    /// Spot-checks against values of the transcendental relation obtained by
    /// independent fixed-point iteration.
    #[test]
    fn final_size_solves_the_transcendental_relation() {
        for r0 in [1.1, 1.5, 2.0, 3.0, 5.0] {
            let r = final_size(r0);
            let residual = (1.0 - r) - (-r0 * r).exp();
            assert!(residual.abs() < 1e-9, "R0={r0} R={r} residual={residual}");
            assert!(r > 0.0 && r < 1.0);
        }
    }

    #[test]
    fn final_size_increases_with_r0() {
        let mut previous = 0.0;
        for r0 in [1.05, 1.2, 1.5, 2.0, 4.0, 8.0] {
            let r = final_size(r0);
            assert!(r > previous, "R0={r0} gave {r} after {previous}");
            previous = r;
        }
        assert!(previous > 0.99, "R0=8 should infect nearly everyone");
    }

    #[test]
    fn transmissibility_is_zero_without_transmission() {
        let params = EpidemicParams::single_layer(0.0);
        assert_eq!(
            expected_transmissibility(&params, Layer::Community, 1_000, 1),
            0.0
        );
        let params = EpidemicParams::single_layer(0.5);
        // A layer with zero weight cannot transmit.
        assert_eq!(
            expected_transmissibility(&params, Layer::Household, 1_000, 1),
            0.0
        );
    }

    #[test]
    fn transmissibility_increases_with_beta_and_stays_a_probability() {
        let mut previous = 0.0;
        for beta in [0.01, 0.05, 0.1, 0.5, 2.0, 20.0] {
            let params = EpidemicParams::single_layer(beta);
            let t = expected_transmissibility(&params, Layer::Community, 100_000, 7);
            assert!((0.0..=1.0).contains(&t), "beta={beta} gave T={t}");
            assert!(t > previous, "T not monotone at beta={beta}");
            previous = t;
        }
        assert!(previous > 0.99, "T should saturate at large beta");
    }

    /// The Jensen gap: using the mean duration inside the exponential rather
    /// than averaging the exponential over durations overstates T. If this ever
    /// stops holding, `expected_transmissibility` has silently been simplified.
    #[test]
    fn averaging_the_duration_would_overstate_transmissibility() {
        let params = EpidemicParams::single_layer(0.15);
        let exact = expected_transmissibility(&params, Layer::Community, 400_000, 3);

        // The naive calculation: one deterministic duration equal to the mean.
        let mean_days = params.p_symptomatic
            * (params.presymptomatic.mean_days * params.inf_presymptomatic
                + params.symptomatic.mean_days * params.inf_symptomatic)
            + (1.0 - params.p_symptomatic)
                * params.asymptomatic.mean_days
                * params.inf_asymptomatic;
        let naive = 1.0 - (-params.beta * mean_days).exp();

        assert!(
            naive > exact,
            "naive {naive} should exceed exact {exact} by Jensen"
        );
    }

    #[test]
    fn solved_beta_reproduces_the_target_r0() {
        let base = EpidemicParams::single_layer(0.1);
        for (target, excess) in [(1.5, 9.0), (2.5, 9.0), (1.2, 30.0), (3.0, 4.0)] {
            let beta = solve_beta_for_r0(&base, Layer::Community, excess, target, 60_000, 5);
            let probe = EpidemicParams {
                beta,
                ..base.clone()
            };
            let achieved = reproduction_number(
                expected_transmissibility(&probe, Layer::Community, 60_000, 5),
                excess,
            );
            assert!(
                (achieved - target).abs() < 0.02,
                "target {target} excess {excess} gave {achieved} at beta {beta}"
            );
        }
    }

    /// For Poisson degrees `G₀ = G₁`, so the outbreak probability and the final
    /// size coincide. Two independent code paths — a generating-function fixed
    /// point and a transcendental bisection — must land on the same number.
    #[test]
    fn outbreak_probability_equals_final_size_on_poisson_degrees() {
        let mut rng = Pcg32::new(5, streams::NETWORK);
        for r0 in [1.3, 2.0, 3.0] {
            let mean_degree = 10.0;
            // Poisson degrees by summing Bernoulli trials over a large n.
            let degrees: Vec<u32> = (0..60_000)
                .map(|_| {
                    (0..2_000)
                        .filter(|_| rng.bernoulli(mean_degree / 2_000.0))
                        .count() as u32
                })
                .collect();
            let transmissibility = r0 / mean_degree;
            let outbreak = outbreak_probability(&degrees, transmissibility);
            let size = final_size(r0);
            assert!(
                (outbreak - size).abs() < 0.02,
                "R0={r0}: outbreak {outbreak} vs final size {size}"
            );
        }
    }

    /// With only one layer carrying transmission, the multiplex figure must
    /// collapse to the ordinary single-layer `T · excess degree`.
    #[test]
    fn multiplex_r0_reduces_to_the_single_layer_case() {
        let r0 = multiplex_reproduction_number([0.0, 0.0, 0.2], [2.0, 10.0, 8.0], [1.0, 9.5, 9.0]);
        assert!((r0 - 0.2 * 9.0).abs() < 1e-9, "got {r0}");
    }

    /// Adding a second transmitting layer must raise R₀ above either layer alone
    /// but below their naive sum, which double-counts the arrival edge.
    #[test]
    fn multiplex_r0_sits_between_the_max_and_the_sum() {
        let transmissibility = [0.0, 0.1, 0.2];
        let mean = [2.0, 10.0, 8.0];
        let excess = [1.0, 9.5, 9.0];

        let combined = multiplex_reproduction_number(transmissibility, mean, excess);
        let workplace_only = multiplex_reproduction_number([0.0, 0.1, 0.0], mean, excess);
        let community_only = multiplex_reproduction_number([0.0, 0.0, 0.2], mean, excess);
        let naive_sum = workplace_only + community_only;

        assert!(
            combined > workplace_only.max(community_only),
            "combined {combined} should exceed either layer alone"
        );
        assert!(
            combined < naive_sum,
            "combined {combined} should be below the naive sum {naive_sum}"
        );
    }

    #[test]
    fn multiplex_r0_is_zero_without_transmission() {
        assert_eq!(
            multiplex_reproduction_number([0.0; 3], [2.0, 10.0, 8.0], [1.0, 9.5, 9.0]),
            0.0
        );
    }

    #[test]
    fn outbreak_probability_is_zero_below_threshold() {
        // Every vertex has degree 4, so the excess degree is 3 and the threshold
        // is at T = 1/3.
        let degrees = vec![4u32; 10_000];
        assert_eq!(outbreak_probability(&degrees, 0.0), 0.0);
        assert!(outbreak_probability(&degrees, 0.25) < 1e-6);
        assert!(outbreak_probability(&degrees, 0.60) > 0.3);
    }

    /// The property that breaks well-mixed intuition: on a heavy-tailed degree
    /// distribution an epidemic can be strongly supercritical and still fail to
    /// establish from most index cases.
    #[test]
    fn heavy_tails_make_establishment_much_rarer_than_well_mixed_intuition() {
        // One vertex in a hundred has degree 200; the rest have degree 2.
        let mut degrees = vec![2u32; 99_000];
        degrees.extend(std::iter::repeat_n(200u32, 1_000));

        let mean_degree = degrees.iter().map(|&d| d as f64).sum::<f64>() / degrees.len() as f64;
        let mean_square = degrees
            .iter()
            .map(|&d| (d as f64) * (d as f64))
            .sum::<f64>()
            / degrees.len() as f64;
        let excess = (mean_square - mean_degree) / mean_degree;

        // Pick T so the branching factor is a solidly supercritical 2.5.
        let transmissibility = 2.5 / excess;
        let outbreak = outbreak_probability(&degrees, transmissibility);
        let well_mixed = 1.0 - 1.0 / 2.5;

        assert!(
            outbreak < well_mixed * 0.5,
            "outbreak probability {outbreak} should be far below the well-mixed {well_mixed}"
        );
        assert!(
            outbreak > 0.0,
            "a supercritical epidemic must sometimes establish"
        );
    }

    /// A longer infectious period must mean a larger R₀ at fixed β.
    #[test]
    fn longer_infectious_period_raises_transmissibility() {
        let short = EpidemicParams {
            symptomatic: GammaSpec::new(2.0, 4.0),
            asymptomatic: GammaSpec::new(2.0, 4.0),
            ..EpidemicParams::single_layer(0.1)
        };
        let long = EpidemicParams {
            symptomatic: GammaSpec::new(10.0, 4.0),
            asymptomatic: GammaSpec::new(10.0, 4.0),
            ..EpidemicParams::single_layer(0.1)
        };
        let t_short = expected_transmissibility(&short, Layer::Community, 100_000, 9);
        let t_long = expected_transmissibility(&long, Layer::Community, 100_000, 9);
        assert!(t_long > t_short * 1.5, "{t_short} -> {t_long}");
    }
}

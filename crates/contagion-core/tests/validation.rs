//! The validation suite.
//!
//! Anyone can produce a plausible wobbly curve. These tests check the simulator
//! against closed-form epidemiological and graph-theoretic results that were
//! derived without reference to it, so agreement is evidence rather than
//! coincidence. Results are written up in `VALIDATION.md`.
//!
//! Run with output to see the measured numbers:
//!
//! ```text
//! cargo test --release --test validation -- --nocapture
//! ```
//!
//! | # | Property | Test |
//! | - | -------- | ---- |
//! | 1 | Well-mixed final size `1 − R∞ = exp(−R₀·R∞)` | [`final_size_matches_the_transcendental_relation`] |
//! | 2 | Configuration-model epidemic threshold at `R₀ = 1` | [`epidemic_threshold_sits_at_r0_one`] |
//! | 3 | Generator correctness (BA exponent, WS crossover, ER Poisson) | [`barabasi_albert_degree_distribution_is_scale_free`], [`watts_strogatz_reproduces_the_small_world_crossover`], [`erdos_renyi_degrees_are_poisson`] |
//! | 5 | Determinism | [`identical_seeds_produce_identical_timeseries`] |
//!
//! Test 4 (overdispersion) lands with the interventions in M3.

use contagion_core::network::ContactNetwork;
use contagion_core::params::{
    CommunityParams, CommunityTopology, EpidemicParams, Layer, NetworkParams, SimulationParams,
};
use contagion_core::sim::Simulation;
use contagion_core::stats;
use contagion_core::theory;

/// Monte Carlo draws for the analytic transmissibility integral.
const TRANSMISSIBILITY_SAMPLES: u32 = 200_000;

/// Builds a single-layer community network with the given topology.
fn community_network(agents: u32, community: CommunityParams, seed: u64) -> ContactNetwork {
    ContactNetwork::generate(&NetworkParams::community_only(agents, community), seed)
}

/// Runs one epidemic to extinction on a copy of `network`, returning the
/// attack rate.
fn run_attack_rate(network: &ContactNetwork, epidemic: EpidemicParams, seed: u64) -> f64 {
    let params = SimulationParams {
        seed,
        network: NetworkParams::community_only(network.agents(), CommunityParams::default()),
        epidemic,
    };
    let mut sim = Simulation::with_network(params, network.clone());
    sim.run_to_extinction(20_000);
    assert!(sim.is_extinct(), "run did not terminate within 20000 ticks");
    sim.attack_rate()
}

// ---------------------------------------------------------------------------
// Validation 1 — well-mixed final size
// ---------------------------------------------------------------------------

/// On a graph that approximates homogeneous mixing, the attack rate among
/// outbreaks that take off must satisfy `1 − R∞ = exp(−R₀ · R∞)`.
///
/// The Erdős–Rényi degree distribution is Poisson, for which the network
/// final-size equation collapses exactly onto this mass-action relation, so the
/// comparison is against an equality rather than an approximation.
///
/// β is solved from the target R₀ rather than assumed, using the measured excess
/// degree of the realised graph, so a bug in the transmissibility integral
/// cannot cancel against a bug in the dynamics.
#[test]
fn final_size_matches_the_transcendental_relation() {
    const AGENTS: u32 = 20_000;
    const NETWORKS: u64 = 5;
    const RUNS_PER_NETWORK: u64 = 20;
    const OUTBREAK_THRESHOLD: f64 = 0.05;

    println!("\n--- Validation 1: well-mixed final size ---");
    println!(
        "{:>6} {:>10} {:>10} {:>10} {:>7}",
        "R0", "predicted", "observed", "abs err", "n"
    );

    for target_r0 in [1.5, 2.0, 3.0] {
        let mut attack_rates: Vec<f64> = Vec::new();
        let mut excess_degrees: Vec<f64> = Vec::new();

        for network_seed in 0..NETWORKS {
            let network = community_network(
                AGENTS,
                CommunityParams {
                    topology: CommunityTopology::ErdosRenyi,
                    mean_degree: 10.0,
                    ..CommunityParams::default()
                },
                network_seed,
            );
            let excess = network.layer(Layer::Community).mean_excess_degree();
            excess_degrees.push(excess);

            let base = EpidemicParams {
                initial_infections: 5,
                ..EpidemicParams::single_layer(0.1)
            };
            let beta = theory::solve_beta_for_r0(
                &base,
                Layer::Community,
                excess,
                target_r0,
                TRANSMISSIBILITY_SAMPLES,
                network_seed,
            );
            let epidemic = EpidemicParams { beta, ..base };

            for run in 0..RUNS_PER_NETWORK {
                let seed = network_seed * 1_000 + run + 1;
                attack_rates.push(run_attack_rate(&network, epidemic.clone(), seed));
            }
        }

        // The final-size relation describes outbreaks that establish. Runs that
        // fizzle from the index cases are a separate, and equally real,
        // stochastic phenomenon, and averaging them in would understate the
        // prediction for reasons that have nothing to do with correctness.
        let majors: Vec<f64> = attack_rates
            .iter()
            .copied()
            .filter(|&a| a > OUTBREAK_THRESHOLD)
            .collect();
        assert!(
            majors.len() >= 30,
            "only {} of {} runs established at R0={target_r0}",
            majors.len(),
            attack_rates.len()
        );

        let mean_excess = stats::mean(&excess_degrees);
        let predicted = theory::final_size(target_r0);
        let observed = stats::mean(&majors);
        let error = (observed - predicted).abs();

        println!(
            "{target_r0:>6.2} {predicted:>10.4} {observed:>10.4} {error:>10.4} {:>7}",
            majors.len()
        );
        println!("       (mean excess degree {mean_excess:.3})");

        assert!(
            error < 0.03,
            "R0={target_r0}: predicted {predicted:.4}, observed {observed:.4}"
        );
    }
}

// ---------------------------------------------------------------------------
// Validation 2 — configuration-model epidemic threshold
// ---------------------------------------------------------------------------

/// The outbreak threshold on a heterogeneous network must sit at
/// `R₀ = T · (⟨k²⟩ − ⟨k⟩)/⟨k⟩ = 1`, not at `T·⟨k⟩ = 1`.
///
/// Swept across the threshold on a power-law configuration model, where the two
/// formulas disagree by a wide margin: at γ = 2.5 the excess degree is several
/// times the mean, so a model built on the mean would place the threshold in
/// completely the wrong place.
///
/// ## What is being compared against what
///
/// The tempting assertion here — "well above threshold, most runs should take
/// off" — is wrong, and wrong in a way worth stating explicitly because it is
/// the same mistake the whole tool exists to correct. `R₀` is the branching
/// factor *along an edge*, governed by the excess degree and inflated by hubs. A
/// uniformly chosen index case is almost always one of the many low-degree
/// vertices, and its expected direct offspring is `T·⟨k⟩`, which on this network
/// is below one even when `R₀ = 2`. Supercritical epidemics therefore fizzle
/// from most index cases.
///
/// So the measured establishment frequency is compared against
/// [`theory::outbreak_probability`], the configuration-model percolation result
/// computed from the realised degree distribution — and the threshold claim is
/// checked where it actually lives, in where that analytic probability departs
/// from zero.
#[test]
fn epidemic_threshold_sits_at_r0_one() {
    const AGENTS: u32 = 30_000;
    const RUNS: u64 = 400;
    const OUTBREAK_THRESHOLD: f64 = 0.02;

    let community = CommunityParams {
        topology: CommunityTopology::ConfigurationPowerLaw,
        exponent: 2.5,
        min_degree: 2,
        max_degree: 200,
        ..CommunityParams::default()
    };
    let network = community_network(AGENTS, community, 101);
    let layer = network.layer(Layer::Community);
    let degrees = layer.degrees();
    let (mean_k, mean_k2) = layer.degree_moments();
    let excess = layer.mean_excess_degree();

    println!("\n--- Validation 2: configuration-model threshold ---");
    println!("⟨k⟩ = {mean_k:.3}, ⟨k²⟩ = {mean_k2:.3}, excess = {excess:.3}");
    assert!(
        excess > mean_k * 2.0,
        "test is uninformative unless the network is strongly heterogeneous"
    );
    println!(
        "{:>6} {:>8} {:>12} {:>12} {:>14}",
        "R0", "T", "predicted", "observed", "attack (major)"
    );

    let grid = [0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.6, 2.0, 3.0];
    let mut observed_all = Vec::new();
    let mut predicted_all = Vec::new();

    for target_r0 in grid {
        let base = EpidemicParams {
            // A single index case: the cleanest probe of a threshold, since
            // seeding many cases gives the epidemic several independent chances
            // to establish and smears the transition.
            initial_infections: 1,
            ..EpidemicParams::single_layer(0.1)
        };
        let beta = theory::solve_beta_for_r0(
            &base,
            Layer::Community,
            excess,
            target_r0,
            TRANSMISSIBILITY_SAMPLES,
            7,
        );
        let epidemic = EpidemicParams { beta, ..base };
        let transmissibility =
            theory::expected_transmissibility(&epidemic, Layer::Community, TRANSMISSIBILITY_SAMPLES, 7);
        let predicted = theory::outbreak_probability(&degrees, transmissibility);

        let rates: Vec<f64> = (0..RUNS)
            .map(|run| run_attack_rate(&network, epidemic.clone(), run + 1))
            .collect();
        let majors: Vec<f64> = rates.iter().copied().filter(|&a| a > OUTBREAK_THRESHOLD).collect();
        let observed = majors.len() as f64 / rates.len() as f64;

        let major_mean = if majors.is_empty() { 0.0 } else { stats::mean(&majors) };
        println!(
            "{target_r0:>6.2} {transmissibility:>8.4} {predicted:>12.3} {observed:>12.3} {major_mean:>14.3}"
        );

        observed_all.push(observed);
        predicted_all.push(predicted);
    }

    // The threshold claim: the analytic outbreak probability is exactly zero
    // below R0 = 1 and strictly positive above it. This is the statement that
    // the transition is located by the excess degree.
    for (i, &r0) in grid.iter().enumerate() {
        if r0 < 1.0 {
            // The fixed point converges to zero only to within floating-point
            // tolerance, so this is a comparison against numerical noise rather
            // than against an exact zero.
            assert!(
                predicted_all[i] < 1e-9,
                "R0={r0} is subcritical but the theory predicts establishment ({})",
                predicted_all[i]
            );
            assert!(
                observed_all[i] <= 0.02,
                "R0={r0} is subcritical but {:.3} of runs established",
                observed_all[i]
            );
        } else if r0 > 1.0 {
            assert!(
                predicted_all[i] > 0.0,
                "R0={r0} is supercritical but the theory predicts no establishment"
            );
        }
    }

    // Simulation must match the percolation prediction wherever the prediction
    // is far enough from zero to be measurable with this many runs.
    for (i, &r0) in grid.iter().enumerate() {
        if predicted_all[i] < 0.03 {
            continue;
        }
        let error = (observed_all[i] - predicted_all[i]).abs();
        assert!(
            error < 0.05,
            "R0={r0}: predicted {:.3}, observed {:.3}",
            predicted_all[i],
            observed_all[i]
        );
    }

    // Establishment probability must increase across the sweep.
    assert!(
        observed_all.last().unwrap() > observed_all.first().unwrap(),
        "establishment probability did not increase with R0"
    );

    // And the headline point: establishment stays far below the well-mixed
    // expectation of 1 − 1/R₀ even deep into the supercritical regime.
    let idx = grid.iter().position(|&r| r == 3.0).unwrap();
    let well_mixed = 1.0 - 1.0 / 3.0;
    println!(
        "at R0=3.0: observed {:.3} vs well-mixed intuition {:.3}",
        observed_all[idx], well_mixed
    );
    assert!(
        observed_all[idx] < well_mixed * 0.75,
        "heterogeneity should suppress establishment well below the well-mixed value"
    );
}

// ---------------------------------------------------------------------------
// Validation 3 — generator correctness
// ---------------------------------------------------------------------------

/// Preferential attachment must produce a power-law degree distribution with
/// exponent ≈ 3.
///
/// Fitted above `k_min = 2m` so the estimate is taken from the tail: the exact
/// Barabási–Albert distribution is `2m(m+1)/[k(k+1)(k+2)]`, which is only
/// asymptotically `k^-3` and is measurably steeper near `k = m`.
#[test]
fn barabasi_albert_degree_distribution_is_scale_free() {
    const AGENTS: u32 = 200_000;
    const ATTACHMENT: u32 = 4;

    let network = community_network(
        AGENTS,
        CommunityParams {
            topology: CommunityTopology::BarabasiAlbert,
            attachment: ATTACHMENT,
            ..CommunityParams::default()
        },
        202,
    );
    let layer = network.layer(Layer::Community);
    let degrees = layer.degrees();

    let k_min = ATTACHMENT * 2;
    let exponent = stats::power_law_exponent_mle(&degrees, k_min).expect("fit");
    let max_degree = degrees.iter().copied().max().unwrap();

    println!("\n--- Validation 3a: Barabási–Albert degree distribution ---");
    println!("⟨k⟩ = {:.3}", layer.mean_degree());
    println!("max degree = {max_degree} (mean {:.1})", layer.mean_degree());
    println!("fitted exponent above k_min={k_min}: γ = {exponent:.3} (expected ≈ 3)");

    assert!(
        (2.7..=3.5).contains(&exponent),
        "fitted exponent {exponent} is not consistent with 3"
    );
    // A scale-free graph must have hubs orders of magnitude above the mean.
    assert!(
        max_degree as f64 > layer.mean_degree() * 20.0,
        "max degree {max_degree} is too small for a scale-free graph"
    );
}

/// Watts–Strogatz must reproduce the canonical crossover: as the rewiring
/// probability sweeps 0 → 1, the characteristic path length collapses while
/// clustering is still essentially intact.
///
/// That gap is the entire content of the small-world result — there is a broad
/// range of `p` in which the graph is both highly clustered *and* has short
/// paths — and a generator that produced the two transitions together would be
/// wrong in a way no degree check would catch.
#[test]
fn watts_strogatz_reproduces_the_small_world_crossover() {
    // The parameters of the original figure: n = 1000, k = 10.
    const AGENTS: u32 = 1_000;
    const DEGREE: f64 = 10.0;
    const SEEDS: u64 = 5;

    let measure = |rewire: f64| -> (f64, f64) {
        let mut clustering = Vec::new();
        let mut path = Vec::new();
        for seed in 0..SEEDS {
            let network = community_network(
                AGENTS,
                CommunityParams {
                    topology: CommunityTopology::WattsStrogatz,
                    mean_degree: DEGREE,
                    rewire,
                    ..CommunityParams::default()
                },
                300 + seed,
            );
            let layer = network.layer(Layer::Community);
            clustering.push(layer.average_clustering());
            path.push(layer.average_path_length_sampled(AGENTS as usize));
        }
        (stats::mean(&clustering), stats::mean(&path))
    };

    println!("\n--- Validation 3b: Watts–Strogatz small-world crossover ---");
    println!("{:>8} {:>10} {:>10} {:>10} {:>10}", "p", "C(p)", "L(p)", "C/C(0)", "L/L(0)");

    let (c0, l0) = measure(0.0);
    // A ring lattice where each vertex joins its k/2 nearest on each side has
    // clustering 3(k−2)/(4(k−1)) exactly.
    let lattice_clustering = 3.0 * (DEGREE - 2.0) / (4.0 * (DEGREE - 1.0));
    println!("{:>8.4} {c0:>10.4} {l0:>10.3} {:>10.3} {:>10.3}", 0.0, 1.0, 1.0);
    assert!(
        (c0 - lattice_clustering).abs() < 0.02,
        "ring lattice clustering {c0}, expected {lattice_clustering}"
    );

    let mut results = Vec::new();
    for p in [0.001, 0.01, 0.1, 1.0] {
        let (c, l) = measure(p);
        println!("{p:>8.4} {c:>10.4} {l:>10.3} {:>10.3} {:>10.3}", c / c0, l / l0);
        results.push((p, c / c0, l / l0));
    }

    let at = |target: f64| -> (f64, f64) {
        let (_, c, l) = results.iter().find(|(p, _, _)| *p == target).copied().unwrap();
        (c, l)
    };

    // The small-world regime: paths already short, clustering still high.
    let (c_ratio, l_ratio) = at(0.01);
    assert!(
        l_ratio < 0.6,
        "at p=0.01 path length only fell to {l_ratio} of the lattice value"
    );
    assert!(
        c_ratio > 0.85,
        "at p=0.01 clustering already fell to {c_ratio} of the lattice value"
    );
    assert!(
        c_ratio > l_ratio,
        "clustering must decay more slowly than path length; got C/C0={c_ratio}, L/L0={l_ratio}"
    );

    // Fully rewired: a random graph, with neither property.
    let (c_random, l_random) = at(1.0);
    assert!(c_random < 0.1, "fully rewired clustering ratio {c_random}");
    assert!(l_random < 0.35, "fully rewired path ratio {l_random}");
}

/// Erdős–Rényi degrees must be Poisson, for which the variance equals the mean.
///
/// This is what makes it the homogeneous null model, and it is the property the
/// other three topologies are interesting relative to.
#[test]
fn erdos_renyi_degrees_are_poisson() {
    const AGENTS: u32 = 200_000;
    const TARGET: f64 = 10.0;

    let network = community_network(
        AGENTS,
        CommunityParams {
            topology: CommunityTopology::ErdosRenyi,
            mean_degree: TARGET,
            ..CommunityParams::default()
        },
        404,
    );
    let layer = network.layer(Layer::Community);
    let degrees = layer.degrees();
    let (mean, variance) = stats::count_moments(&degrees);

    println!("\n--- Validation 3c: Erdős–Rényi degrees ---");
    println!("⟨k⟩ = {mean:.4}, var = {variance:.4}, target = {TARGET}");
    println!("excess degree = {:.4}", layer.mean_excess_degree());

    assert!((mean - TARGET).abs() < 0.1, "mean degree {mean}");
    assert!(
        (variance / mean - 1.0).abs() < 0.03,
        "variance/mean = {} is not Poisson",
        variance / mean
    );
    // For Poisson degrees the excess degree equals the mean degree.
    assert!(
        (layer.mean_excess_degree() - mean).abs() / mean < 0.03,
        "excess degree {} should equal mean degree {mean}",
        layer.mean_excess_degree()
    );
}

// ---------------------------------------------------------------------------
// Validation 5 — determinism
// ---------------------------------------------------------------------------

/// Identical seed and parameters must produce a bit-identical run.
///
/// Not a nicety. The permalinks of M4 encode a seed and a parameter set and
/// promise that opening the link reproduces the run exactly; if this test fails,
/// that promise is false. Checked on the full multiplex network with all three
/// layers active, across every community topology.
#[test]
fn identical_seeds_produce_identical_timeseries() {
    println!("\n--- Validation 5: determinism ---");

    for topology in CommunityTopology::ALL {
        let params = SimulationParams {
            seed: 20_260_731,
            network: NetworkParams {
                agents: 20_000,
                community: CommunityParams {
                    topology,
                    ..CommunityParams::default()
                },
                ..NetworkParams::default()
            },
            epidemic: EpidemicParams::default(),
        };

        let mut a = Simulation::new(params.clone());
        let mut b = Simulation::new(params.clone());
        a.run(400);
        b.run(400);

        assert_eq!(
            a.history(),
            b.history(),
            "{topology:?}: timeseries differed between identical runs"
        );
        assert_eq!(
            a.state_bytes(),
            b.state_bytes(),
            "{topology:?}: final agent states differed"
        );
        assert_eq!(
            a.secondary_cases(),
            b.secondary_cases(),
            "{topology:?}: secondary-case counts differed"
        );

        // A different seed must actually change the outcome, or the test above
        // would pass trivially on a degenerate simulation.
        let mut c = Simulation::new(SimulationParams {
            seed: params.seed + 1,
            ..params.clone()
        });
        c.run(400);
        assert_ne!(
            a.history(),
            c.history(),
            "{topology:?}: changing the seed changed nothing"
        );

        println!(
            "{:>22}: {} ticks identical, attack rate {:.4}",
            format!("{topology:?}"),
            a.history().len(),
            a.attack_rate()
        );
    }
}

/// Replaying a run from the same seed in differently sized chunks must give the
/// same answer, since a tick must not depend on how the caller batched it.
#[test]
fn tick_batching_does_not_affect_the_result() {
    let params = SimulationParams {
        seed: 99,
        network: NetworkParams {
            agents: 10_000,
            ..NetworkParams::default()
        },
        epidemic: EpidemicParams::default(),
    };

    let mut one_shot = Simulation::new(params.clone());
    one_shot.run(300);

    let mut chunked = Simulation::new(params);
    for _ in 0..100 {
        chunked.run(3);
    }

    assert_eq!(one_shot.history(), chunked.history());
    assert_eq!(one_shot.state_bytes(), chunked.state_bytes());
}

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
//! | 4 | Overdispersion / superspreading | [`secondary_cases_are_overdispersed_on_a_scale_free_network`] |
//! | 5 | Determinism | [`identical_seeds_produce_identical_timeseries`] |
//!
//! [`degree_targeted_vaccination_beats_random_on_scale_free_networks`] covers the
//! M3 acceptance criterion alongside these.

use contagion_core::intervention::{InterventionParams, VaccinationParams, VaccinationStrategy};
use contagion_core::network::ContactNetwork;
use contagion_core::params::{
    CommunityParams, CommunityTopology, EpidemicParams, Layer, NetworkParams, SimulationParams,
};
use contagion_core::sim::{Simulation, State};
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
        ..SimulationParams::default()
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
        let transmissibility = theory::expected_transmissibility(
            &epidemic,
            Layer::Community,
            TRANSMISSIBILITY_SAMPLES,
            7,
        );
        let predicted = theory::outbreak_probability(&degrees, transmissibility);

        let rates: Vec<f64> = (0..RUNS)
            .map(|run| run_attack_rate(&network, epidemic.clone(), run + 1))
            .collect();
        let majors: Vec<f64> = rates
            .iter()
            .copied()
            .filter(|&a| a > OUTBREAK_THRESHOLD)
            .collect();
        let observed = majors.len() as f64 / rates.len() as f64;

        let major_mean = if majors.is_empty() {
            0.0
        } else {
            stats::mean(&majors)
        };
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
    println!(
        "max degree = {max_degree} (mean {:.1})",
        layer.mean_degree()
    );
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
    println!(
        "{:>8} {:>10} {:>10} {:>10} {:>10}",
        "p", "C(p)", "L(p)", "C/C(0)", "L/L(0)"
    );

    let (c0, l0) = measure(0.0);
    // A ring lattice where each vertex joins its k/2 nearest on each side has
    // clustering 3(k−2)/(4(k−1)) exactly.
    let lattice_clustering = 3.0 * (DEGREE - 2.0) / (4.0 * (DEGREE - 1.0));
    println!(
        "{:>8.4} {c0:>10.4} {l0:>10.3} {:>10.3} {:>10.3}",
        0.0, 1.0, 1.0
    );
    assert!(
        (c0 - lattice_clustering).abs() < 0.02,
        "ring lattice clustering {c0}, expected {lattice_clustering}"
    );

    let mut results = Vec::new();
    for p in [0.001, 0.01, 0.1, 1.0] {
        let (c, l) = measure(p);
        println!(
            "{p:>8.4} {c:>10.4} {l:>10.3} {:>10.3} {:>10.3}",
            c / c0,
            l / l0
        );
        results.push((p, c / c0, l / l0));
    }

    let at = |target: f64| -> (f64, f64) {
        let (_, c, l) = results
            .iter()
            .find(|(p, _, _)| *p == target)
            .copied()
            .unwrap();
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
// Validation 4 — overdispersion and superspreading
// ---------------------------------------------------------------------------

/// Runs until the attack rate reaches `until_attack_rate`, then returns the
/// secondary-case counts of agents who have finished being infectious.
///
/// Stopping early matters. Measuring the offspring distribution over a completed
/// epidemic biases it downwards: agents infected late have few susceptible
/// neighbours left, so their low counts reflect depletion rather than the
/// contact structure the test is about.
///
/// Some depletion is unavoidable — only agents who have finished being
/// infectious have a complete count, and waiting for enough of those means
/// letting the epidemic run. The bias is in a conservative direction: depletion
/// hits high-degree agents hardest, since their neighbours are infected soonest,
/// so it *understates* overdispersion. A test that passes despite it would pass
/// more comfortably without it.
/// Stops on a target number of *completed* observations rather than on attack
/// rate, because the two are not interchangeable across topologies: a scale-free
/// epidemic reaches any given attack rate far faster, so at a fixed attack rate
/// it would supply a fraction of the sample the homogeneous case does. An attack
/// rate ceiling still applies as a bound on depletion.
fn early_secondary_cases(
    topology: CommunityTopology,
    community: CommunityParams,
    seed: u64,
    target_r0: f64,
    min_completed: u32,
    max_attack_rate: f64,
) -> Vec<u32> {
    // β is solved per topology so that R₀ is identical across them. Without
    // this the comparison would be confounded: the same β on a scale-free
    // network produces a far larger R₀, and part of the dispersion difference
    // would simply be a transmissibility difference. Holding R₀ fixed makes the
    // remaining difference purely structural — which is the claim under test.
    let network_params = NetworkParams::community_only(
        100_000,
        CommunityParams {
            topology,
            ..community
        },
    );
    let network = ContactNetwork::generate(&network_params, seed);
    let excess = network.layer(Layer::Community).mean_excess_degree();
    let base = EpidemicParams {
        initial_infections: 50,
        ..EpidemicParams::single_layer(0.1)
    };
    let beta = theory::solve_beta_for_r0(
        &base,
        Layer::Community,
        excess,
        target_r0,
        TRANSMISSIBILITY_SAMPLES,
        seed,
    );

    let params = SimulationParams {
        seed,
        network: network_params,
        epidemic: EpidemicParams { beta, ..base },
        ..SimulationParams::default()
    };
    let mut sim = Simulation::with_network(params, network);
    for _ in 0..5_000 {
        let completed = sim.counts()[State::Recovered as usize];
        if sim.is_extinct() || completed >= min_completed || sim.attack_rate() >= max_attack_rate {
            break;
        }
        sim.step();
    }
    sim.completed_secondary_cases()
}

/// The secondary-case distribution on a scale-free network must be strongly
/// overdispersed — most infections infect nobody, a few infect many.
///
/// Fitted with a negative binomial, whose dispersion parameter `k` is the
/// standard summary: `k → ∞` recovers the Poisson case, and small `k` means a
/// heavy tail. A fully-mixed model produces Poisson offspring and *cannot*
/// represent superspreading at all; here it emerges from the degree
/// distribution without being put in by hand. Nothing in the model assigns
/// individual infectiousness — every agent in a given compartment is equally
/// infectious — so all of the dispersion below comes from contact structure.
#[test]
fn secondary_cases_are_overdispersed_on_a_scale_free_network() {
    /// Held identical across topologies, so the only thing that differs is the
    /// shape of the degree distribution.
    const TARGET_R0: f64 = 2.5;

    println!("\n--- Validation 4: overdispersion ---");
    println!("R₀ held fixed at {TARGET_R0} across all topologies, 100,000 agents");
    println!(
        "{:<26} {:>8} {:>9} {:>9} {:>10} {:>12}",
        "topology", "cases", "mean", "var", "NB k", "zero share"
    );

    let mut dispersion: Vec<(CommunityTopology, f64)> = Vec::new();
    let mut zero_share: Vec<(CommunityTopology, f64)> = Vec::new();
    let mut top_decile: Vec<(CommunityTopology, f64)> = Vec::new();

    for topology in [
        CommunityTopology::ErdosRenyi,
        CommunityTopology::BarabasiAlbert,
        CommunityTopology::ConfigurationPowerLaw,
    ] {
        let mut pooled: Vec<u32> = Vec::new();
        for seed in 0..4u64 {
            pooled.extend(early_secondary_cases(
                topology,
                CommunityParams {
                    mean_degree: 8.0,
                    attachment: 4,
                    exponent: 2.3,
                    min_degree: 2,
                    max_degree: 500,
                    ..CommunityParams::default()
                },
                seed + 1,
                TARGET_R0,
                2_000,
                0.5,
            ));
        }
        // Ample for a two-parameter fit. Scale-free runs stop on the attack-rate
        // ceiling rather than the completed-case target, since they get there
        // first, so their sample is the smaller of the two.
        assert!(
            pooled.len() > 3_000,
            "{topology:?}: only {} completed cases to fit",
            pooled.len()
        );

        let (mean, variance) = stats::count_moments(&pooled);
        let k = stats::negative_binomial_dispersion(&pooled);
        let zeros = stats::proportion_zero(&pooled);
        let top = stats::top_share(&pooled, 0.1);

        println!(
            "{:<26} {:>8} {mean:>9.3} {variance:>9.3} {:>10} {zeros:>12.3}",
            format!("{topology:?}"),
            pooled.len(),
            k.map(|v| format!("{v:.3}")).unwrap_or_else(|| "—".into())
        );

        if let Some(k) = k {
            dispersion.push((topology, k));
        }
        zero_share.push((topology, zeros));
        top_decile.push((topology, top));
    }

    let lookup = |set: &[(CommunityTopology, f64)], want: CommunityTopology| {
        set.iter().find(|(t, _)| *t == want).map(|(_, v)| *v)
    };

    // The scale-free layers must be heavily overdispersed.
    for topology in [
        CommunityTopology::BarabasiAlbert,
        CommunityTopology::ConfigurationPowerLaw,
    ] {
        let k = lookup(&dispersion, topology)
            .unwrap_or_else(|| panic!("{topology:?} was not overdispersed at all"));
        assert!(
            k < 1.0,
            "{topology:?}: dispersion k = {k}, expected well below 1"
        );
    }

    // And decisively more so than the homogeneous null model.
    let ba = lookup(&dispersion, CommunityTopology::BarabasiAlbert).unwrap();
    if let Some(er) = lookup(&dispersion, CommunityTopology::ErdosRenyi) {
        assert!(
            ba < er / 2.0,
            "scale-free dispersion {ba} should be far below Erdős–Rényi {er}"
        );
        println!("dispersion k: Erdős–Rényi {er:.3} vs Barabási–Albert {ba:.3}");
    } else {
        println!("Erdős–Rényi was not overdispersed enough to fit a negative binomial");
    }

    // "Most infections infect nobody."
    let ba_zeros = lookup(&zero_share, CommunityTopology::BarabasiAlbert).unwrap();
    assert!(
        ba_zeros > 0.5,
        "only {ba_zeros:.3} of scale-free cases infected nobody"
    );

    // "A few infect many."
    let ba_top = lookup(&top_decile, CommunityTopology::BarabasiAlbert).unwrap();
    let er_top = lookup(&top_decile, CommunityTopology::ErdosRenyi).unwrap();
    println!("share of onward infections from the top 10% of cases:");
    println!("  Erdős–Rényi     {er_top:.3}");
    println!("  Barabási–Albert {ba_top:.3}");
    assert!(
        ba_top > 0.5,
        "top decile of scale-free cases caused only {ba_top:.3} of infections"
    );
    assert!(
        ba_top > er_top,
        "scale-free should concentrate more than ER"
    );
}

// ---------------------------------------------------------------------------
// M3 acceptance — targeted versus random vaccination
// ---------------------------------------------------------------------------

/// Mean attack rate under a vaccination strategy, over several seeds.
///
/// β is solved so that the unvaccinated R₀ is `target_r0` on whichever topology
/// is being tested. Two reasons this is not optional. It makes the comparison
/// across topologies fair, since the same β produces a much larger R₀ on a
/// scale-free network. And it keeps the epidemic out of the saturated regime: at
/// R₀ of 20 or more everyone is infected under every allocation, no intervention
/// distinguishes itself, and the test measures nothing.
fn vaccinated_attack_rate(
    topology: CommunityTopology,
    strategy: VaccinationStrategy,
    coverage: f64,
    efficacy: f64,
    target_r0: f64,
    seeds: u64,
) -> f64 {
    let mut rates = Vec::new();
    for seed in 0..seeds {
        let network_params = NetworkParams::community_only(
            50_000,
            CommunityParams {
                topology,
                mean_degree: 8.0,
                attachment: 4,
                ..CommunityParams::default()
            },
        );
        let network = ContactNetwork::generate(&network_params, seed + 1);
        let excess = network.layer(Layer::Community).mean_excess_degree();
        // Seeded heavily on purpose. With a handful of index cases the scale-free
        // runs are dominated by whether the outbreak established at all — a
        // random index case is nearly always low-degree — and the measurement
        // would be of establishment luck rather than of the intervention.
        let base = EpidemicParams {
            initial_infections: 200,
            ..EpidemicParams::single_layer(0.1)
        };
        let beta = theory::solve_beta_for_r0(
            &base,
            Layer::Community,
            excess,
            target_r0,
            TRANSMISSIBILITY_SAMPLES,
            seed + 1,
        );

        let params = SimulationParams {
            seed: seed + 1,
            network: network_params,
            epidemic: EpidemicParams { beta, ..base },
            interventions: InterventionParams {
                vaccination: VaccinationParams {
                    enabled: coverage > 0.0,
                    start_tick: 0,
                    strategy,
                    coverage,
                    efficacy,
                    ..VaccinationParams::default()
                },
                ..InterventionParams::default()
            },
        };
        let mut sim = Simulation::with_network(params, network);
        sim.run_to_extinction(10_000);
        rates.push(sim.attack_rate());
    }
    stats::mean(&rates)
}

/// Degree-targeted vaccination must beat random vaccination by a wide margin on
/// a scale-free network, and by much less on a homogeneous one.
///
/// This is the single most instructive comparison the tool can produce. The same
/// number of doses, allocated differently, produces very different outcomes —
/// and *how much* difference depends entirely on the shape of the contact
/// network. On a homogeneous graph every agent is roughly interchangeable, so
/// targeting buys little; on a scale-free graph the hubs carry the epidemic, and
/// removing them cheaply is worth far more than removing an equal number of
/// randomly chosen agents.
///
/// The corollary is the uncomfortable one: a policy evaluated on a fully-mixed
/// model will conclude that targeting barely matters.
#[test]
fn degree_targeted_vaccination_beats_random_on_scale_free_networks() {
    const COVERAGE: f64 = 0.2;
    const EFFICACY: f64 = 0.95;
    const TARGET_R0: f64 = 3.0;
    const SEEDS: u64 = 6;

    println!("\n--- M3: targeted vs random vaccination ---");
    println!(
        "coverage {:.0}% of the population, efficacy {EFFICACY}, R₀ held at {TARGET_R0}, 50,000 agents",
        COVERAGE * 100.0
    );
    println!(
        "{:<26} {:>12} {:>12} {:>12} {:>12}",
        "topology", "no vaccine", "random", "degree", "advantage"
    );

    let mut advantage = Vec::new();
    for topology in [
        CommunityTopology::ErdosRenyi,
        CommunityTopology::BarabasiAlbert,
    ] {
        let baseline = vaccinated_attack_rate(
            topology,
            VaccinationStrategy::Random,
            0.0,
            EFFICACY,
            TARGET_R0,
            SEEDS,
        );
        let random = vaccinated_attack_rate(
            topology,
            VaccinationStrategy::Random,
            COVERAGE,
            EFFICACY,
            TARGET_R0,
            SEEDS,
        );
        let targeted = vaccinated_attack_rate(
            topology,
            VaccinationStrategy::DegreeTargeted,
            COVERAGE,
            EFFICACY,
            TARGET_R0,
            SEEDS,
        );
        let gap = random - targeted;

        println!(
            "{:<26} {baseline:>12.4} {random:>12.4} {targeted:>12.4} {gap:>12.4}",
            format!("{topology:?}")
        );
        advantage.push((topology, baseline, random, targeted, gap));
    }

    for &(topology, baseline, random, targeted, _) in &advantage {
        assert!(
            random < baseline,
            "{topology:?}: random vaccination did not reduce the attack rate"
        );
        assert!(
            targeted <= random + 0.01,
            "{topology:?}: targeting was worse than random ({targeted} vs {random})"
        );
    }

    // Compared as a *proportional* reduction rather than a difference in
    // percentage points. Absolute gaps are not comparable across topologies here:
    // at a fixed R₀ the two networks sit at very different points relative to
    // their own epidemic potential, so a difference of 0.05 means something quite
    // different against a baseline of 0.8 than against one of 0.1.
    let relative = |random: f64, targeted: f64| {
        if random <= 0.0 {
            0.0
        } else {
            (random - targeted) / random
        }
    };
    let er_relative = relative(advantage[0].2, advantage[0].3);
    let ba_relative = relative(advantage[1].2, advantage[1].3);

    println!("\nproportional reduction from targeting rather than randomising:");
    println!("  Erdős–Rényi     {:.1}%", er_relative * 100.0);
    println!("  Barabási–Albert {:.1}%", ba_relative * 100.0);

    assert!(
        ba_relative > 0.6,
        "targeting cut the scale-free attack rate by only {:.1}%",
        ba_relative * 100.0
    );
    assert!(
        ba_relative > er_relative * 1.5,
        "targeting should pay off far more on a scale-free network: {:.1}% vs {:.1}%",
        ba_relative * 100.0,
        er_relative * 100.0
    );
}

// ---------------------------------------------------------------------------
// M5 — severity, capacity, and who to vaccinate
// ---------------------------------------------------------------------------

/// Builds an aged, healthcare-enabled scenario on the full three-layer network.
fn severe_outcome_params(agents: u32, seed: u64, beds_per_100k: f64) -> SimulationParams {
    let mut params = SimulationParams {
        seed,
        network: NetworkParams {
            agents,
            community: CommunityParams {
                topology: CommunityTopology::WattsStrogatz,
                mean_degree: 8.0,
                ..CommunityParams::default()
            },
            age: contagion_core::params::AgeParams {
                enabled: true,
                ..Default::default()
            },
            ..NetworkParams::default()
        },
        epidemic: EpidemicParams {
            beta: 0.05,
            ..EpidemicParams::default()
        },
        ..SimulationParams::default()
    };
    params.epidemic.healthcare = contagion_core::params::HealthcareParams {
        enabled: true,
        beds_per_100k,
        ..Default::default()
    };
    params
}

/// Flattening the curve: capacity changes who dies without changing who is
/// infected.
///
/// This is the mechanism behind the most-repeated piece of epidemic advice
/// there is, and it is invisible in the infection curve — which is exactly why
/// it is worth modelling rather than asserting. Both runs use the same network,
/// the same seed and the same transmission parameters; only the number of beds
/// differs.
#[test]
fn hospital_capacity_changes_deaths_without_changing_infections() {
    const AGENTS: u32 = 60_000;
    const SEEDS: u64 = 4;

    println!("\n--- M5: hospital capacity ---");
    println!(
        "{:<18} {:>12} {:>10} {:>16}",
        "beds / 100k", "ever infected", "deaths", "deaths, no bed"
    );

    let measure = |beds: f64| {
        let mut attack = Vec::new();
        let mut deaths = Vec::new();
        let mut overflow = Vec::new();
        for seed in 0..SEEDS {
            let mut sim = Simulation::new(severe_outcome_params(AGENTS, seed + 1, beds));
            sim.run_to_extinction(6_000);
            attack.push(sim.attack_rate());
            deaths.push(sim.dead_count() as f64);
            overflow.push(sim.overflow_death_count() as f64);
        }
        (
            stats::mean(&attack),
            stats::mean(&deaths),
            stats::mean(&overflow),
        )
    };

    let (attack_scarce, deaths_scarce, overflow_scarce) = measure(25.0);
    let (attack_ample, deaths_ample, overflow_ample) = measure(100_000.0);

    println!(
        "{:<18} {attack_scarce:>12.4} {deaths_scarce:>10.1} {overflow_scarce:>16.1}",
        "25"
    );
    println!(
        "{:<18} {attack_ample:>12.4} {deaths_ample:>10.1} {overflow_ample:>16.1}",
        "unlimited"
    );
    println!(
        "excess deaths from scarcity: {:.0}% more",
        (deaths_scarce / deaths_ample.max(1.0) - 1.0) * 100.0
    );

    assert!(
        (attack_scarce - attack_ample).abs() < 0.02,
        "capacity must not change who gets infected: {attack_scarce:.4} vs {attack_ample:.4}"
    );
    assert_eq!(overflow_ample, 0.0, "unlimited capacity overflowed");
    assert!(overflow_scarce > 0.0, "scarce capacity never overflowed");
    assert!(
        deaths_scarce > deaths_ample * 1.2,
        "scarcity should cost lives: {deaths_scarce:.1} vs {deaths_ample:.1}"
    );
}

/// Age-targeted and degree-targeted vaccination optimise different things, and
/// below herd-protection coverage neither dominates.
///
/// Guards the claim the "Who should get the vaccine first?" scenario makes. The
/// dilemma is real only where the doses cannot stop the epidemic outright: give
/// degree-targeting enough coverage to push R under one and it wins on both
/// counts, and there is nothing left to decide. The parameters here sit
/// deliberately past that point.
#[test]
fn age_and_degree_targeting_optimise_different_things() {
    const AGENTS: u32 = 60_000;
    const SEEDS: u64 = 4;

    let build = |strategy: VaccinationStrategy| {
        let mut infections = Vec::new();
        let mut deaths = Vec::new();
        for seed in 0..SEEDS {
            let mut params = severe_outcome_params(AGENTS, seed + 1, 120.0);
            params.network.community.topology = CommunityTopology::BarabasiAlbert;
            params.network.community.attachment = 4;
            params.epidemic.beta = 0.09;
            params.interventions.vaccination = VaccinationParams {
                enabled: true,
                strategy,
                coverage: 0.15,
                efficacy: 0.9,
                ..VaccinationParams::default()
            };
            let mut sim = Simulation::new(params);
            sim.run_to_extinction(8_000);
            infections.push(sim.attack_rate());
            deaths.push(sim.dead_count() as f64);
        }
        (stats::mean(&infections), stats::mean(&deaths))
    };

    let (degree_infections, degree_deaths) = build(VaccinationStrategy::DegreeTargeted);
    let (age_infections, age_deaths) = build(VaccinationStrategy::AgeTargeted);

    println!("\n--- M5: who to vaccinate first ---");
    println!(
        "{:<20} {:>14} {:>10}",
        "strategy", "ever infected", "deaths"
    );
    println!(
        "{:<20} {degree_infections:>14.4} {degree_deaths:>10.1}",
        "degree-targeted"
    );
    println!(
        "{:<20} {age_infections:>14.4} {age_deaths:>10.1}",
        "age-targeted"
    );

    assert!(
        degree_infections < age_infections,
        "degree targeting should suppress more infection: {degree_infections:.4} vs {age_infections:.4}"
    );
    assert!(
        age_deaths < degree_deaths,
        "age targeting should save more lives: {age_deaths:.1} vs {degree_deaths:.1}"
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
            ..SimulationParams::default()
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
        ..SimulationParams::default()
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

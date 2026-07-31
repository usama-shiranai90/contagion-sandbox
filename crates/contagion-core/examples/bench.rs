//! Native performance harness for the simulation core.
//!
//! Runs the same code the browser runs, without the browser, so that wasm and
//! rendering overhead can be attributed separately. Results are written up in
//! `PERF.md`.
//!
//! ```bash
//! cargo run --release --example bench
//! ```

use std::time::Instant;

use contagion_core::TICKS_PER_DAY;
use contagion_core::network::ContactNetwork;
use contagion_core::params::{
    CommunityParams, CommunityTopology, EpidemicParams, Layer, NetworkParams, SimulationParams,
};
use contagion_core::sim::Simulation;

const AGENTS: u32 = 100_000;

fn main() {
    println!("Contagion Sandbox — core benchmark");
    println!("agents = {AGENTS}, all three layers active\n");

    bench_network_build();
    bench_tick_throughput();
    bench_prevalence_profile();
    bench_active_set_payoff();
    report_memory();
}

fn base_params(topology: CommunityTopology) -> SimulationParams {
    SimulationParams {
        seed: 1,
        network: NetworkParams {
            agents: AGENTS,
            community: CommunityParams {
                topology,
                ..CommunityParams::default()
            },
            ..NetworkParams::default()
        },
        epidemic: EpidemicParams::default(),
        ..SimulationParams::default()
    }
}

/// One-off cost: graph generation and layout.
fn bench_network_build() {
    println!("## Network construction ({AGENTS} agents)\n");
    println!(
        "{:<26} {:>10} {:>12} {:>12} {:>10}",
        "topology", "build ms", "edges", "mem MB", "excess k"
    );

    for topology in CommunityTopology::ALL {
        let params = base_params(topology);
        let started = Instant::now();
        let network = ContactNetwork::generate(&params.network, params.seed);
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;

        let edges = network.total_edges();
        // CSR: 4 bytes per directed edge entry plus a 4-byte offset per node per
        // layer, plus 8 bytes of position per agent.
        let bytes = edges * 2 * 4 + (AGENTS as usize + 1) * 4 * 3 + AGENTS as usize * 8;
        let excess = network.layer(Layer::Community).mean_excess_degree();

        println!(
            "{:<26} {elapsed:>10.1} {edges:>12} {:>12.1} {excess:>10.2}",
            format!("{topology:?}"),
            bytes as f64 / (1024.0 * 1024.0)
        );
    }
    println!();
}

/// Sustained tick rate over a complete epidemic.
fn bench_tick_throughput() {
    println!("## Whole-epidemic throughput\n");
    println!(
        "{:<26} {:>8} {:>10} {:>12} {:>12} {:>10}",
        "topology", "ticks", "wall ms", "ticks/sec", "us/tick", "attack"
    );

    for topology in CommunityTopology::ALL {
        let mut sim = Simulation::new(base_params(topology));
        let started = Instant::now();
        let ticks = sim.run_to_extinction(20_000);
        let elapsed = started.elapsed().as_secs_f64();

        println!(
            "{:<26} {ticks:>8} {:>10.1} {:>12.0} {:>12.1} {:>10.3}",
            format!("{topology:?}"),
            elapsed * 1000.0,
            ticks as f64 / elapsed,
            elapsed * 1e6 / ticks as f64,
            sim.attack_rate()
        );
    }
    println!();
}

/// Cost per tick as a function of how much of the population is infectious.
///
/// This is the number that matters for the interactive target: the worst case is
/// the epidemic peak, not the average.
fn bench_prevalence_profile() {
    println!("## Cost per tick by prevalence (Erdős–Rényi)\n");

    let mut sim = Simulation::new(base_params(CommunityTopology::ErdosRenyi));

    // Buckets of infectious fraction: 0-1%, 1-2%, 2-5%, 5-10%, 10%+.
    let edges = [0.0, 0.01, 0.02, 0.05, 0.10, 1.01];
    let mut totals = vec![0.0f64; edges.len() - 1];
    let mut counts = vec![0u32; edges.len() - 1];
    let mut peak_us = 0.0f64;
    let mut peak_prevalence = 0.0f64;

    for _ in 0..2_000 {
        if sim.is_extinct() {
            break;
        }
        let infectious = sim.latest().infectious() as f64 / AGENTS as f64;
        let started = Instant::now();
        sim.step();
        let micros = started.elapsed().as_secs_f64() * 1e6;

        if micros > peak_us {
            peak_us = micros;
            peak_prevalence = infectious;
        }
        for i in 0..edges.len() - 1 {
            if infectious >= edges[i] && infectious < edges[i + 1] {
                totals[i] += micros;
                counts[i] += 1;
                break;
            }
        }
    }

    println!(
        "{:<18} {:>10} {:>12} {:>14}",
        "infectious", "ticks", "us/tick", "implied tick/s"
    );
    for i in 0..edges.len() - 1 {
        if counts[i] == 0 {
            continue;
        }
        let mean = totals[i] / counts[i] as f64;
        println!(
            "{:<18} {:>10} {:>12.1} {:>14.0}",
            format!(
                "{:.0}–{:.0}%",
                edges[i] * 100.0,
                edges[i + 1].min(1.0) * 100.0
            ),
            counts[i],
            mean,
            1e6 / mean
        );
    }
    println!(
        "\nworst single tick: {peak_us:.1} us at {:.1}% infectious => {:.0} ticks/sec\n",
        peak_prevalence * 100.0,
        1e6 / peak_us
    );
}

/// Demonstrates what the active-set design buys.
///
/// Times the first fifty ticks — when a handful of agents are infectious — and
/// compares against the peak. A design that scanned all N agents each tick would
/// show no difference between the two.
fn bench_active_set_payoff() {
    println!("## Active-set payoff (Erdős–Rényi)\n");

    let mut sim = Simulation::new(base_params(CommunityTopology::ErdosRenyi));
    let started = Instant::now();
    sim.run(50);
    let early_us = started.elapsed().as_secs_f64() * 1e6 / 50.0;
    let early_infectious = sim.latest().infectious();

    // Advance to the peak of the epidemic.
    let mut peak_infectious = 0;
    while !sim.is_extinct() {
        sim.step();
        let current = sim.latest().infectious();
        if current > peak_infectious {
            peak_infectious = current;
        } else if current < peak_infectious / 2 {
            break;
        }
    }

    let mut peak_sim = Simulation::new(base_params(CommunityTopology::ErdosRenyi));
    while peak_sim.latest().infectious() < peak_infectious / 2 && !peak_sim.is_extinct() {
        peak_sim.step();
    }
    let started = Instant::now();
    peak_sim.run(50);
    let peak_us = started.elapsed().as_secs_f64() * 1e6 / 50.0;

    println!("early ticks ({early_infectious:>6} infectious): {early_us:>9.1} us/tick");
    println!(
        "peak ticks  ({:>6} infectious): {peak_us:>9.1} us/tick",
        peak_sim.latest().infectious()
    );
    if early_us > 0.0 {
        println!("ratio: {:.0}x cheaper early\n", peak_us / early_us);
    }
}

fn report_memory() {
    println!("## Per-agent state footprint\n");
    // state u8 + transition_tick u32 + susceptibility f32 + secondary_cases u32
    let per_agent = 1 + 4 + 4 + 4;
    println!("structure-of-arrays agent data: {per_agent} bytes/agent");
    println!(
        "at {AGENTS} agents: {:.1} MB",
        (per_agent * AGENTS as usize) as f64 / (1024.0 * 1024.0)
    );
    println!(
        "state bytes uploaded per frame: {:.0} kB",
        AGENTS as f64 / 1024.0
    );
    println!("ticks per simulated day: {TICKS_PER_DAY}");
}

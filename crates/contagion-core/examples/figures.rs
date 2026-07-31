//! Generates the figures referenced by `VALIDATION.md`.
//!
//! ```bash
//! cargo run --release --example figures
//! ```
//!
//! Writes self-contained SVG into `docs/`. Hand-rolled rather than plotted with
//! a crate: these are two bar charts, and a plotting dependency would be a
//! larger commitment than the drawing code.
//!
//! Every number in the output is produced by running the simulation at the point
//! of generation, so the figures cannot drift away from the model the way a
//! screenshot would.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use contagion_core::intervention::{InterventionParams, VaccinationParams, VaccinationStrategy};
use contagion_core::network::ContactNetwork;
use contagion_core::params::{
    CommunityParams, CommunityTopology, EpidemicParams, Layer, NetworkParams, SimulationParams,
};
use contagion_core::sim::{Simulation, State};
use contagion_core::{stats, theory};

const AGENTS: u32 = 50_000;
const SEEDS: u64 = 6;
const COVERAGE: f64 = 0.2;
const EFFICACY: f64 = 0.95;
const TARGET_R0: f64 = 3.0;
const SAMPLES: u32 = 200_000;

// Palette, matching the application's.
const INK: &str = "#e6edf3";
const MUTED: &str = "#8b949e";
const GRID: &str = "#30363d";
const BG: &str = "#0d1117";
const SERIES: [&str; 3] = ["#8b949e", "#f0883e", "#58a6ff"];

fn main() {
    let docs = Path::new("docs");
    fs::create_dir_all(docs).expect("create docs/");

    let vaccination = vaccination_figure();
    fs::write(docs.join("vaccination-strategy.svg"), vaccination).expect("write figure");
    println!("wrote docs/vaccination-strategy.svg");

    let dispersion = dispersion_figure();
    fs::write(docs.join("secondary-cases.svg"), dispersion).expect("write figure");
    println!("wrote docs/secondary-cases.svg");
}

// ---------------------------------------------------------------------------
// Figure 1 — vaccination strategy by topology
// ---------------------------------------------------------------------------

fn attack_rate(topology: CommunityTopology, strategy: VaccinationStrategy, coverage: f64) -> f64 {
    let mut rates = Vec::new();
    for seed in 0..SEEDS {
        let network_params = NetworkParams::community_only(
            AGENTS,
            CommunityParams {
                topology,
                mean_degree: 8.0,
                attachment: 4,
                ..CommunityParams::default()
            },
        );
        let network = ContactNetwork::generate(&network_params, seed + 1);
        let excess = network.layer(Layer::Community).mean_excess_degree();
        let base = EpidemicParams {
            initial_infections: 200,
            ..EpidemicParams::single_layer(0.1)
        };
        let beta = theory::solve_beta_for_r0(
            &base,
            Layer::Community,
            excess,
            TARGET_R0,
            SAMPLES,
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
                    efficacy: EFFICACY,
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

fn vaccination_figure() -> String {
    let topologies = [
        (CommunityTopology::ErdosRenyi, "Erdős–Rényi\n(homogeneous)"),
        (
            CommunityTopology::BarabasiAlbert,
            "Barabási–Albert\n(scale-free)",
        ),
    ];

    let mut groups = Vec::new();
    for (topology, label) in topologies {
        println!("simulating {topology:?}…");
        let none = attack_rate(topology, VaccinationStrategy::Random, 0.0);
        let random = attack_rate(topology, VaccinationStrategy::Random, COVERAGE);
        let targeted = attack_rate(topology, VaccinationStrategy::DegreeTargeted, COVERAGE);
        println!("  none {none:.4}  random {random:.4}  targeted {targeted:.4}");
        groups.push((label, [none, random, targeted]));
    }

    let (width, height) = (760.0, 440.0);
    let (left, right, top, bottom) = (70.0, 24.0, 96.0, 96.0);
    let plot_w = width - left - right;
    let plot_h = height - top - bottom;

    let coverage_percent = COVERAGE * 100.0;
    let mut svg = String::new();
    let _ = write!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">
<rect width="{width}" height="{height}" fill="{BG}"/>
<text x="{left}" y="30" fill="{INK}" font-size="17" font-weight="600">Same doses, different network: where targeting pays off</text>
<text x="{left}" y="52" fill="{MUTED}" font-size="12.5">{coverage_percent:.0}% of the population vaccinated at {EFFICACY} efficacy, R₀ held at {TARGET_R0} on both networks</text>
<text x="{left}" y="70" fill="{MUTED}" font-size="12.5">{AGENTS} agents, community layer only, mean of {SEEDS} seeds</text>
"##
    );

    // Y axis gridlines at 0, 25, 50, 75, 100%.
    for step in 0..=4 {
        let fraction = step as f64 / 4.0;
        let y = top + plot_h * (1.0 - fraction);
        let _ = write!(
            svg,
            r#"<line x1="{left}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="{GRID}" stroke-width="1"/>
<text x="{:.1}" y="{:.1}" fill="{MUTED}" font-size="11" text-anchor="end">{:.0}%</text>
"#,
            left + plot_w,
            left - 10.0,
            y + 4.0,
            fraction * 100.0
        );
    }
    let _ = writeln!(
        svg,
        r#"<text x="18" y="{:.1}" fill="{MUTED}" font-size="12" transform="rotate(-90 18 {:.1})" text-anchor="middle">population ever infected</text>"#,
        top + plot_h / 2.0,
        top + plot_h / 2.0
    );

    let group_w = plot_w / groups.len() as f64;
    let bar_w = group_w / 5.0;
    let names = ["no vaccination", "random", "degree-targeted"];

    for (g, (label, values)) in groups.iter().enumerate() {
        let group_x = left + group_w * g as f64;
        for (b, &value) in values.iter().enumerate() {
            let x = group_x + group_w * 0.5 - bar_w * 1.5 + bar_w * b as f64;
            let h = (plot_h * value).max(1.0);
            let y = top + plot_h - h;
            let _ = write!(
                svg,
                r#"<rect x="{x:.1}" y="{y:.1}" width="{:.1}" height="{h:.1}" fill="{}" rx="2"/>
<text x="{:.1}" y="{:.1}" fill="{INK}" font-size="11.5" text-anchor="middle">{:.1}%</text>
"#,
                bar_w - 6.0,
                SERIES[b],
                x + (bar_w - 6.0) / 2.0,
                y - 6.0,
                value * 100.0
            );
        }
        // Group label, two lines.
        for (i, line) in label.split('\n').enumerate() {
            let _ = writeln!(
                svg,
                r#"<text x="{:.1}" y="{:.1}" fill="{INK}" font-size="12.5" text-anchor="middle">{line}</text>"#,
                group_x + group_w / 2.0,
                top + plot_h + 24.0 + i as f64 * 16.0
            );
        }

        // The headline: proportional reduction from targeting.
        let reduction = if values[1] > 0.0 {
            (values[1] - values[2]) / values[1]
        } else {
            0.0
        };
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" fill="#3fb950" font-size="12.5" font-weight="600" text-anchor="middle">targeting cuts infections by {:.0}%</text>"##,
            group_x + group_w / 2.0,
            top + plot_h + 62.0,
            reduction * 100.0
        );
    }

    // Legend.
    for (i, name) in names.iter().enumerate() {
        let x = left + 4.0 + i as f64 * 175.0;
        let _ = write!(
            svg,
            r#"<rect x="{x:.1}" y="{:.1}" width="11" height="11" fill="{}" rx="2"/>
<text x="{:.1}" y="{:.1}" fill="{MUTED}" font-size="12">{name}</text>
"#,
            top - 22.0,
            SERIES[i],
            x + 17.0,
            top - 12.5
        );
    }

    svg.push_str("</svg>\n");
    svg
}

// ---------------------------------------------------------------------------
// Figure 2 — secondary-case distribution
// ---------------------------------------------------------------------------

fn secondary_cases(topology: CommunityTopology) -> Vec<u32> {
    let mut pooled = Vec::new();
    for seed in 0..4u64 {
        let network_params = NetworkParams::community_only(
            100_000,
            CommunityParams {
                topology,
                mean_degree: 8.0,
                attachment: 4,
                exponent: 2.3,
                min_degree: 2,
                max_degree: 500,
                ..CommunityParams::default()
            },
        );
        let network = ContactNetwork::generate(&network_params, seed + 1);
        let excess = network.layer(Layer::Community).mean_excess_degree();
        let base = EpidemicParams {
            initial_infections: 50,
            ..EpidemicParams::single_layer(0.1)
        };
        let beta =
            theory::solve_beta_for_r0(&base, Layer::Community, excess, 2.5, SAMPLES, seed + 1);
        let params = SimulationParams {
            seed: seed + 1,
            network: network_params,
            epidemic: EpidemicParams { beta, ..base },
            ..SimulationParams::default()
        };
        let mut sim = Simulation::with_network(params, network);
        for _ in 0..5_000 {
            let completed = sim.counts()[State::Recovered as usize];
            if sim.is_extinct() || completed >= 2_000 || sim.attack_rate() >= 0.5 {
                break;
            }
            sim.step();
        }
        pooled.extend(sim.completed_secondary_cases());
    }
    pooled
}

fn dispersion_figure() -> String {
    const MAX_BIN: u32 = 10;

    let mut series = Vec::new();
    for (topology, label) in [
        (CommunityTopology::ErdosRenyi, "Erdős–Rényi (homogeneous)"),
        (
            CommunityTopology::BarabasiAlbert,
            "Barabási–Albert (scale-free)",
        ),
    ] {
        println!("simulating secondary cases for {topology:?}…");
        let cases = secondary_cases(topology);
        let histogram = stats::histogram(&cases, MAX_BIN);
        let total: u32 = histogram.iter().sum();
        let fractions: Vec<f64> = histogram
            .iter()
            .map(|&c| c as f64 / total.max(1) as f64)
            .collect();
        let k = stats::negative_binomial_dispersion(&cases);
        let zeros = stats::proportion_zero(&cases);
        let top = stats::top_share(&cases, 0.1);
        println!("  k={k:?} zeros={zeros:.3} top10%={top:.3}");
        series.push((label, fractions, k, zeros, top));
    }

    let (width, height) = (760.0, 430.0);
    let (left, right, top, bottom) = (64.0, 24.0, 104.0, 78.0);
    let plot_w = width - left - right;
    let plot_h = height - top - bottom;

    let mut svg = String::new();
    let _ = write!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">
<rect width="{width}" height="{height}" fill="{BG}"/>
<text x="{left}" y="30" fill="{INK}" font-size="17" font-weight="600">Superspreading is a property of the network, not the pathogen</text>
<text x="{left}" y="52" fill="{MUTED}" font-size="12.5">How many people each infected agent went on to infect. R₀ is 2.5 on both networks.</text>
<text x="{left}" y="70" fill="{MUTED}" font-size="12.5">Every agent is equally infectious by construction — all the skew comes from contact structure.</text>
"##
    );

    let max_fraction = series
        .iter()
        .flat_map(|(_, f, _, _, _)| f.iter().copied())
        .fold(0.0f64, f64::max)
        .max(0.05);

    for step in 0..=4 {
        let fraction = step as f64 / 4.0;
        let y = top + plot_h * (1.0 - fraction);
        let _ = write!(
            svg,
            r#"<line x1="{left}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="{GRID}" stroke-width="1"/>
<text x="{:.1}" y="{:.1}" fill="{MUTED}" font-size="11" text-anchor="end">{:.0}%</text>
"#,
            left + plot_w,
            left - 10.0,
            y + 4.0,
            fraction * max_fraction * 100.0
        );
    }

    let bins = (MAX_BIN + 2) as f64;
    let slot = plot_w / bins;
    let bar_w = slot / 2.6;

    for (s, (_, fractions, _, _, _)) in series.iter().enumerate() {
        let colour = if s == 0 { SERIES[0] } else { SERIES[1] };
        for (bin, &fraction) in fractions.iter().enumerate() {
            let h = (plot_h * (fraction / max_fraction)).max(0.0);
            let x = left + slot * bin as f64 + slot / 2.0 - bar_w + bar_w * s as f64;
            let y = top + plot_h - h;
            let _ = writeln!(
                svg,
                r#"<rect x="{x:.1}" y="{y:.1}" width="{:.1}" height="{h:.1}" fill="{colour}" rx="1.5"/>"#,
                bar_w - 2.0
            );
        }
    }

    for bin in 0..=(MAX_BIN + 1) {
        let label = if bin > MAX_BIN {
            format!("{}+", MAX_BIN + 1)
        } else {
            bin.to_string()
        };
        let _ = writeln!(
            svg,
            r#"<text x="{:.1}" y="{:.1}" fill="{MUTED}" font-size="11" text-anchor="middle">{label}</text>"#,
            left + slot * bin as f64 + slot / 2.0,
            top + plot_h + 18.0
        );
    }
    let _ = writeln!(
        svg,
        r#"<text x="{:.1}" y="{:.1}" fill="{MUTED}" font-size="12" text-anchor="middle">people infected by one case</text>"#,
        left + plot_w / 2.0,
        top + plot_h + 40.0
    );

    for (s, (label, _, k, zeros, top_share)) in series.iter().enumerate() {
        let colour = if s == 0 { SERIES[0] } else { SERIES[1] };
        let y = top - 26.0 + s as f64 * 17.0;
        let dispersion = k
            .map(|v| format!("k = {v:.2}"))
            .unwrap_or_else(|| "k undefined".into());
        let _ = write!(
            svg,
            r#"<rect x="{left}" y="{:.1}" width="11" height="11" fill="{colour}" rx="2"/>
<text x="{:.1}" y="{:.1}" fill="{INK}" font-size="12">{label} — {dispersion}, {:.0}% infected nobody, top 10% caused {:.0}% of infections</text>
"#,
            y - 9.0,
            left + 17.0,
            y,
            zeros * 100.0,
            top_share * 100.0
        );
    }

    svg.push_str("</svg>\n");
    svg
}

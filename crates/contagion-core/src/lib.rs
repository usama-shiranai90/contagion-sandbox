//! Contagion Sandbox — simulation core.
//!
//! This crate is deliberately free of `wasm-bindgen` and of any dependency on
//! the browser. It compiles for the host under `cargo test`, which is what lets
//! the validation suite (see `VALIDATION.md`) run natively at full optimised
//! speed over hundreds of Monte Carlo seeds; the browser build reaches it
//! through the thin binding layer in `contagion-wasm`.

#![forbid(unsafe_code)]

pub mod csr;
pub mod intervention;
pub mod network;
pub mod params;
pub mod rng;
pub mod sim;
pub mod stats;
pub mod theory;

pub use csr::Csr;
pub use intervention::{
    InterventionParams, IsolationParams, LayerAttenuation, TracingParams, VaccinationParams,
    VaccinationStrategy,
};
pub use network::ContactNetwork;
pub use params::{
    CommunityParams, CommunityTopology, EpidemicParams, GammaSpec, HouseholdParams, LAYER_COUNT,
    Layer, NetworkParams, SimulationParams, WorkplaceParams,
};
pub use rng::Pcg32;
pub use sim::{Simulation, State, TickRecord};

/// Simulation timestep resolution: one tick is six hours.
///
/// Sub-daily resolution is not cosmetic. Symptom-triggered isolation and
/// contact-tracing delays are both measured in ticks, and at daily resolution
/// the difference between "isolates the same day symptoms appear" and
/// "isolates a day later" cannot be represented at all.
pub const TICKS_PER_DAY: u32 = 4;

/// Hours of simulated time represented by a single tick.
pub const HOURS_PER_TICK: f64 = 24.0 / TICKS_PER_DAY as f64;

/// Fraction of a day represented by a single tick.
///
/// This is the `Δt` in the per-contact transmission probability
/// `p = 1 - exp(-β · w · inf · susc · Δt)`; transmission rates are expressed
/// per day, and this is the factor that converts them to per tick.
pub const DT_DAYS: f64 = 1.0 / TICKS_PER_DAY as f64;

/// Converts a duration in days to a whole number of ticks, at least one.
///
/// A sojourn must consume at least one tick: a zero-length infectious period
/// would let an agent pass through the state without ever being iterated by the
/// transmission loop, silently removing it from the epidemic.
#[inline]
pub fn days_to_ticks(days: f64) -> u32 {
    let ticks = (days * TICKS_PER_DAY as f64).round();
    if ticks < 1.0 { 1 } else { ticks as u32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_resolution_is_six_hours() {
        assert_eq!(HOURS_PER_TICK, 6.0);
    }

    #[test]
    fn a_day_of_ticks_is_a_day() {
        assert_eq!(DT_DAYS * TICKS_PER_DAY as f64, 1.0);
    }

    #[test]
    fn sojourns_are_never_zero_ticks() {
        assert_eq!(days_to_ticks(0.0), 1);
        assert_eq!(days_to_ticks(-5.0), 1);
        assert_eq!(days_to_ticks(0.25), 1);
        assert_eq!(days_to_ticks(1.0), 4);
        assert_eq!(days_to_ticks(3.0), 12);
    }
}

//! Contagion Sandbox — simulation core.
//!
//! This crate is deliberately free of `wasm-bindgen` and of any dependency on
//! the browser. It compiles for the host under `cargo test`, which is what lets
//! the validation suite (see `VALIDATION.md`) run natively at full optimised
//! speed over hundreds of Monte Carlo seeds; the browser build reaches it
//! through the thin binding layer in `contagion-wasm`.
//!
//! M0 scope: build-pipeline skeleton only. The graph generators, CSR adjacency
//! and SEIR dynamics arrive in M1.

#![forbid(unsafe_code)]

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
}

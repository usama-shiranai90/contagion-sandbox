//! Browser bindings for `contagion-core`.
//!
//! Kept intentionally thin. Nothing in here should contain simulation logic —
//! anything that could be wrong belongs in the core, where `cargo test` can
//! reach it on the host. This layer exists only to expose the core across the
//! wasm boundary, and from M2 onward to hand JavaScript raw pointers into the
//! wasm linear memory so agent state can be uploaded to the GPU without a copy.

use wasm_bindgen::prelude::*;

/// Routes Rust panics to `console.error` with a readable stack.
///
/// Called automatically on module instantiation via `#[wasm_bindgen(start)]`.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Simulation ticks per simulated day.
///
/// M0 smoke test: proves the core is reachable across the wasm boundary.
#[wasm_bindgen]
pub fn ticks_per_day() -> u32 {
    contagion_core::TICKS_PER_DAY
}

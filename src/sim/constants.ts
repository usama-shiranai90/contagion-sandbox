/**
 * Constants mirrored from `contagion-core`.
 *
 * Duplicated here rather than read from wasm because the UI needs them before
 * the module has instantiated — a slider cannot wait for an async init to know
 * what units it is in. `assertConstantsMatchWasm` checks the copy against the
 * source of truth once the module is up, so a change in the core cannot drift
 * silently past this file.
 */

/** Simulation ticks per simulated day. One tick is six hours. */
export const TICKS_PER_DAY = 4;

/** Converts ticks to days for display. */
export function ticksToDays(ticks: number): number {
  return ticks / TICKS_PER_DAY;
}

/** Converts days to whole ticks. */
export function daysToTicks(days: number): number {
  return Math.round(days * TICKS_PER_DAY);
}

/** Number of age bands. Mirrors `AGE_BAND_COUNT` in the core. */
export const AGE_BAND_COUNT = 8;

/**
 * Throws if the mirrored constants have drifted from the core.
 *
 * The state count matters more than it looks: the WebGL shader declares its
 * palette and depth arrays at exactly that length, so a core that grew a
 * compartment without the UI following would index past the end of a uniform
 * array and render garbage rather than fail loudly.
 */
export function assertConstantsMatchWasm(
  wasmTicksPerDay: number,
  wasmStateCount: number,
  wasmAgeBandCount: number,
  uiStateCount: number,
): void {
  if (wasmTicksPerDay !== TICKS_PER_DAY) {
    throw new Error(
      `tick resolution mismatch: core reports ${wasmTicksPerDay} ticks/day, UI assumes ${TICKS_PER_DAY}`,
    );
  }
  if (wasmStateCount !== uiStateCount) {
    throw new Error(
      `state count mismatch: core reports ${wasmStateCount} states, UI palette has ${uiStateCount}`,
    );
  }
  if (wasmAgeBandCount !== AGE_BAND_COUNT) {
    throw new Error(
      `age band mismatch: core reports ${wasmAgeBandCount} bands, UI assumes ${AGE_BAND_COUNT}`,
    );
  }
}

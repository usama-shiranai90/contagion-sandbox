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

/** Throws if the mirrored constants have drifted from the core. */
export function assertConstantsMatchWasm(wasmTicksPerDay: number): void {
  if (wasmTicksPerDay !== TICKS_PER_DAY) {
    throw new Error(
      `tick resolution mismatch: core reports ${wasmTicksPerDay} ticks/day, UI assumes ${TICKS_PER_DAY}`,
    );
  }
}

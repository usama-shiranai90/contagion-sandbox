import type { Engine } from './engine';
import { DEFAULT_SCENARIO, Topology, TOPOLOGY_LABELS, type Scenario } from './scenario';

/**
 * In-browser performance harness.
 *
 * Exposed on `window.__contagionBench` in development builds so the numbers in
 * `PERF.md` can be reproduced from the console rather than taken on trust:
 *
 * ```js
 * window.__contagionBench.full()
 * ```
 *
 * This measures the real thing — wasm, the zero-copy state upload, and the WebGL
 * draw. `cargo run --release --example bench` measures the same simulation core
 * compiled natively; the gap between the two is the cost of the browser.
 */

export interface PhaseRow {
  phase: string;
  infectiousPercent: number;
  ticksPerSecond: number;
  msPerTick: number;
  simMsPerTick: number;
  renderMsPerFrame: number;
}

export interface BenchReport {
  agents: number;
  topology: string;
  buildMs: number;
  rows: PhaseRow[];
  /** Slowest single tick over a complete epidemic, in ms. */
  worstTickMs: number;
  /** Prevalence at which the slowest tick occurred. */
  worstTickInfectiousPercent: number;
  /** Throughput implied by the slowest tick. This is the acceptance criterion. */
  worstTicksPerSecond: number;
  meetsTarget: boolean;
}

/**
 * Prevalence points at which per-tick cost is sampled.
 *
 * Each is measured on a freshly built simulation. Sampling them sequentially on
 * one run does not work: measuring 120 ticks at 5% prevalence carries the
 * epidemic straight past its peak, so the later samples would be taken on the
 * declining limb and understate the cost badly.
 */
const PHASES: { label: string; prevalence: number; ticks: number }[] = [
  { label: 'early (<1% infectious)', prevalence: 0, ticks: 200 },
  { label: 'growth (~5%)', prevalence: 0.05, ticks: 60 },
  { label: 'peak (~20%)', prevalence: 0.2, ticks: 25 },
];

const TARGET_TICKS_PER_SECOND = 60;

export function benchmarkScenario(engine: Engine, scenario: Scenario): BenchReport {
  const buildStart = performance.now();
  engine.build(scenario);
  const buildMs = performance.now() - buildStart;

  const rows: PhaseRow[] = [];
  for (const phase of PHASES) {
    // Fresh build per phase, so each measurement is taken at the prevalence it
    // claims rather than wherever the previous measurement left the epidemic.
    engine.build(scenario);
    if (phase.prevalence > 0 && !engine.advanceToPrevalence(phase.prevalence)) {
      continue;
    }
    const infectiousPercent = engine.infectiousFraction * 100;
    const result = engine.benchmark(phase.ticks, 1);
    if (result.ticks === 0) continue;
    rows.push({
      phase: phase.label,
      infectiousPercent,
      ticksPerSecond: result.ticksPerSecond,
      msPerTick: result.msPerTick,
      simMsPerTick: result.simMs / result.ticks,
      renderMsPerFrame: result.frames > 0 ? result.renderMs / result.frames : 0,
    });
  }

  const worst = worstTick(engine, scenario);

  return {
    agents: scenario.agents,
    topology: TOPOLOGY_LABELS[scenario.topology],
    buildMs,
    rows,
    worstTickMs: worst.ms,
    worstTickInfectiousPercent: worst.infectiousPercent,
    worstTicksPerSecond: worst.ms > 0 ? 1000 / worst.ms : 0,
    meetsTarget: worst.ms > 0 && 1000 / worst.ms >= TARGET_TICKS_PER_SECOND,
  };
}

/**
 * Walks a whole epidemic one tick at a time with rendering active, returning the
 * slowest tick observed.
 *
 * This is the number the performance target is really about. Average throughput
 * over a run is flattered by the long tail of near-empty ticks at the start and
 * end; what a user notices is the epidemic peak, where per-tick cost is two
 * orders of magnitude higher.
 */
function worstTick(
  engine: Engine,
  scenario: Scenario,
  maxTicks = 3_000,
): { ms: number; infectiousPercent: number } {
  engine.build(scenario);
  let worstMs = 0;
  let worstPercent = 0;

  for (let i = 0; i < maxTicks; i += 1) {
    const before = engine.infectiousFraction;
    const started = performance.now();
    const result = engine.benchmark(1, 1);
    const elapsed = performance.now() - started;
    if (result.ticks === 0) break;
    if (elapsed > worstMs) {
      worstMs = elapsed;
      worstPercent = before * 100;
    }
  }
  return { ms: worstMs, infectiousPercent: worstPercent };
}

/** Runs every topology at full population. */
export function fullBenchmark(engine: Engine, agents = 100_000): BenchReport[] {
  return Object.values(Topology)
    .filter((value): value is Topology => typeof value === 'number')
    .map((topology) => benchmarkScenario(engine, { ...DEFAULT_SCENARIO, agents, topology }));
}

/** Formats reports as a plain-text table suitable for pasting into `PERF.md`. */
export function formatReports(reports: BenchReport[]): string {
  const lines: string[] = [];
  for (const report of reports) {
    lines.push(`\n${report.topology} — ${report.agents.toLocaleString()} agents`);
    lines.push(`network build: ${report.buildMs.toFixed(0)} ms`);
    lines.push(
      'phase'.padEnd(24) +
        'inf%'.padStart(7) +
        'ticks/s'.padStart(10) +
        'ms/tick'.padStart(9) +
        'sim ms'.padStart(9) +
        'render ms'.padStart(10),
    );
    for (const row of report.rows) {
      lines.push(
        row.phase.padEnd(24) +
          row.infectiousPercent.toFixed(1).padStart(7) +
          row.ticksPerSecond.toFixed(0).padStart(10) +
          row.msPerTick.toFixed(3).padStart(9) +
          row.simMsPerTick.toFixed(3).padStart(9) +
          row.renderMsPerFrame.toFixed(3).padStart(10),
      );
    }
    lines.push(
      `worst tick: ${report.worstTickMs.toFixed(2)} ms at ` +
        `${report.worstTickInfectiousPercent.toFixed(1)}% infectious ` +
        `=> ${report.worstTicksPerSecond.toFixed(0)} ticks/sec`,
    );
    lines.push(`meets ${TARGET_TICKS_PER_SECOND} ticks/sec target: ${report.meetsTarget ? 'yes' : 'NO'}`);
  }
  return lines.join('\n');
}

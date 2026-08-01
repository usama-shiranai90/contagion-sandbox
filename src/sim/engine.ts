import { Sandbox, SimConfig, history_stride } from '@wasm';
import type { SecondaryCaseSummary } from '../components/SecondaryCases';
import { AgentRenderer } from '../render/renderer';
import { applyScenario, type Scenario } from './scenario';
import { WasmViews } from './wasm';

/**
 * Drives the simulation and the renderer on independent clocks.
 *
 * ## Why the loops are decoupled
 *
 * A frame is 16.7 ms of wall time; a tick is six hours of simulated time. There
 * is no reason for those to correspond. The renderer runs at `requestAnimationFrame`
 * cadence because that is what the display can show, and the simulation runs as
 * many ticks per frame as the user asks for. Binding them one-to-one would cap
 * the epidemic at 60 ticks per second — a little over two simulated weeks per
 * second — and make "speed" unadjustable.
 *
 * Ticks are batched into a single `run(n)` call rather than looped from
 * JavaScript, so the wasm boundary is crossed once per frame instead of once per
 * tick.
 */

/** A sampled induced subgraph, for the network-graph inspector. */
export interface SubgraphSample {
  /** Real agent indices; usable to look up anything else via `Sandbox`. */
  nodes: number[];
  /** Edges as positions into `nodes`, not raw agent indices. */
  edges: [number, number][];
  /** Disease state of each node, same order as `nodes`. */
  states: number[];
}

/** One row of the epidemic timeseries, as read back from wasm. */
export interface HistoryRow {
  tick: number;
  susceptible: number;
  exposed: number;
  presymptomatic: number;
  symptomatic: number;
  asymptomatic: number;
  recovered: number;
  newInfections: number;
  isolated: number;
  vaccinated: number;
  detected: number;
  hospitalised: number;
  dead: number;
  overflowDeaths: number;
}

export interface EngineStats {
  tick: number;
  day: number;
  running: boolean;
  extinct: boolean;
  attackRate: number;
  counts: Uint32Array;
  /** Measured simulation throughput, ticks per wall-clock second. */
  ticksPerSecond: number;
  /** Rendered frames per wall-clock second. */
  fps: number;
  /** Mean wall-clock milliseconds per simulation tick. */
  msPerTick: number;
  /** Milliseconds spent uploading the state buffer, most recent frame. */
  uploadMs: number;
  /** Milliseconds spent submitting the draw call, most recent frame. */
  drawMs: number;
  /** Milliseconds to generate the contact network, most recent build. */
  buildMs: number;
  /** R₀ across all active layers (next-generation matrix spectral radius). */
  r0: number;
  /** R₀ contributed by the community layer alone. */
  communityR0: number;
  meanDegrees: Float64Array;
  communityExcessDegree: number;
  /** Agents currently isolated or quarantined. */
  isolated: number;
  /** Cumulative doses administered. */
  vaccinated: number;
  /** Cumulative symptomatic cases detected by surveillance. */
  detected: number;
  /** Severe cases currently under care. */
  hospitalised: number;
  /** Cumulative deaths. */
  dead: number;
  /** Cumulative deaths among patients admitted with no bed free. */
  overflowDeaths: number;
  /** Severe cases treatable at once. */
  bedCapacity: number;
  /** Highest simultaneous occupancy reached so far. */
  peakHospitalised: number;
  /** Agents per age band. */
  ageHistogram: Uint32Array;
  /** Deaths per age band. */
  deathsByAge: Uint32Array;
  /** Agents ever infected, per age band. */
  infectionsByAge: Uint32Array;
}

/** Outcome of a synchronous throughput measurement. */
export interface BenchmarkResult {
  ticks: number;
  /** Ticks per wall-clock second, including render submission. */
  ticksPerSecond: number;
  msPerTick: number;
  /** Wall-clock ms spent inside `Sandbox::run`. */
  simMs: number;
  /** Wall-clock ms spent uploading state and submitting draws. */
  renderMs: number;
  frames: number;
}

/** Accumulated timeseries columns, in the layout uPlot consumes. */
export class TimeSeries {
  /** Simulated days. */
  days: number[] = [];
  susceptible: number[] = [];
  exposed: number[] = [];
  infectious: number[] = [];
  recovered: number[] = [];
  incidence: number[] = [];
  isolated: number[] = [];
  hospitalised: number[] = [];
  dead: number[] = [];

  /** Latest row, for readouts that do not need the whole series. */
  latest: HistoryRow | null = null;

  clear(): void {
    this.days = [];
    this.susceptible = [];
    this.exposed = [];
    this.infectious = [];
    this.recovered = [];
    this.incidence = [];
    this.isolated = [];
    this.hospitalised = [];
    this.dead = [];
    this.latest = null;
  }

  push(row: HistoryRow, ticksPerDay: number): void {
    this.days.push(row.tick / ticksPerDay);
    this.susceptible.push(row.susceptible);
    this.exposed.push(row.exposed);
    this.infectious.push(row.presymptomatic + row.symptomatic + row.asymptomatic);
    this.recovered.push(row.recovered);
    this.incidence.push(row.newInfections);
    this.isolated.push(row.isolated);
    this.hospitalised.push(row.hospitalised);
    this.dead.push(row.dead);
    this.latest = row;
  }
}

/**
 * Fields per history row, read from wasm on first use.
 *
 * Resolved lazily rather than at module scope: this module is imported before
 * `initWasm()` runs, and calling into the module before instantiation throws.
 */
let strideCache = 0;
function stride(): number {
  if (strideCache === 0) strideCache = history_stride();
  return strideCache;
}

export class Engine {
  private sandbox: Sandbox | null = null;
  private views: WasmViews | null = null;
  private readonly config: SimConfig = new SimConfig();

  private rafHandle = 0;
  private running = false;
  private disposed = false;

  /** Simulation ticks advanced per rendered frame. */
  ticksPerFrame = 4;

  readonly series = new TimeSeries();

  private nextHistoryTick = 0;
  private buildMs = 0;

  // Rolling throughput window.
  private windowStart = 0;
  private windowTicks = 0;
  private windowFrames = 0;
  private windowSimMs = 0;
  private ticksPerSecond = 0;
  private fps = 0;
  private msPerTick = 0;

  onStats: ((stats: EngineStats) => void) | null = null;
  onSeriesChanged: (() => void) | null = null;

  constructor(
    private readonly renderer: AgentRenderer,
    private readonly ticksPerDay: number,
  ) {}

  /**
   * Builds a fresh network and epidemic, and uploads the static position buffer.
   *
   * This is the expensive operation — graph generation is `O(n + m)` with a sort
   * — so it is kept off the per-frame path entirely and its cost reported
   * separately.
   */
  build(scenario: Scenario): void {
    applyScenario(this.config, scenario);
    const started = performance.now();
    if (this.sandbox) {
      this.sandbox.reset(this.config);
    } else {
      this.sandbox = new Sandbox(this.config);
    }
    this.buildMs = performance.now() - started;

    this.views = new WasmViews(this.sandbox);
    this.renderer.setPositions(this.views.positions());
    this.renderer.resize();

    this.series.clear();
    this.nextHistoryTick = 0;
    this.resetThroughputWindow();
    this.drainHistory();
    this.renderOnce();
    this.emitStats();
    this.onSeriesChanged?.();
  }

  /**
   * Restarts the epidemic on the existing contact network.
   *
   * Comparing two interventions is only meaningful on the same graph; rebuilding
   * the network between runs would confound the comparison with graph-to-graph
   * variation.
   */
  restartEpidemic(scenario: Scenario): void {
    if (!this.sandbox) {
      this.build(scenario);
      return;
    }
    applyScenario(this.config, scenario);
    this.sandbox.reset_epidemic(this.config);
    this.series.clear();
    this.nextHistoryTick = 0;
    this.resetThroughputWindow();
    this.drainHistory();
    this.renderOnce();
    this.emitStats();
    this.onSeriesChanged?.();
  }

  get isRunning(): boolean {
    return this.running;
  }

  get hasSimulation(): boolean {
    return this.sandbox !== null;
  }

  play(): void {
    if (this.running || this.disposed || !this.sandbox) return;
    this.running = true;
    this.resetThroughputWindow();
    this.scheduleFrame();
  }

  pause(): void {
    this.running = false;
    if (this.rafHandle) {
      cancelAnimationFrame(this.rafHandle);
      this.rafHandle = 0;
    }
    this.emitStats();
  }

  /** Advances a single tick while paused. */
  stepOnce(): void {
    if (!this.sandbox || this.running) return;
    this.sandbox.run(1);
    this.drainHistory();
    this.renderOnce();
    this.emitStats();
    this.onSeriesChanged?.();
  }

  resize(): void {
    this.renderer.resize();
    this.renderOnce();
  }

  dispose(): void {
    this.pause();
    this.disposed = true;
    this.sandbox?.free();
    this.sandbox = null;
    this.views = null;
    this.config.free();
  }

  private scheduleFrame(): void {
    this.rafHandle = requestAnimationFrame(() => this.frame());
  }

  private frame(): void {
    if (!this.running || !this.sandbox) return;

    const simStarted = performance.now();
    if (!this.sandbox.extinct) {
      this.sandbox.run(this.ticksPerFrame);
      this.windowTicks += this.ticksPerFrame;
    }
    this.windowSimMs += performance.now() - simStarted;

    this.drainHistory();
    this.renderOnce();
    this.windowFrames += 1;

    // Report throughput over a rolling window rather than per frame; a
    // single-frame figure is dominated by scheduling noise.
    const now = performance.now();
    const elapsed = now - this.windowStart;
    if (elapsed >= 500) {
      this.ticksPerSecond = (this.windowTicks * 1000) / elapsed;
      this.fps = (this.windowFrames * 1000) / elapsed;
      this.msPerTick = this.windowTicks > 0 ? this.windowSimMs / this.windowTicks : 0;
      this.resetThroughputWindow();
    }

    this.emitStats();
    this.onSeriesChanged?.();
    this.scheduleFrame();
  }

  private resetThroughputWindow(): void {
    this.windowStart = performance.now();
    this.windowTicks = 0;
    this.windowFrames = 0;
    this.windowSimMs = 0;
  }

  /** The zero-copy hop: wasm memory view straight into the GPU buffer. */
  private renderOnce(): void {
    if (!this.views) return;
    this.renderer.updateStates(this.views.states());
    this.renderer.draw();
  }

  /** Pulls only the timeseries rows not yet seen. */
  private drainHistory(): void {
    if (!this.sandbox) return;
    const flat = this.sandbox.history_since(this.nextHistoryTick);
    const step = stride();
    for (let offset = 0; offset + step <= flat.length; offset += step) {
      const row: HistoryRow = {
        tick: flat[offset]!,
        susceptible: flat[offset + 1]!,
        exposed: flat[offset + 2]!,
        presymptomatic: flat[offset + 3]!,
        symptomatic: flat[offset + 4]!,
        asymptomatic: flat[offset + 5]!,
        recovered: flat[offset + 6]!,
        newInfections: flat[offset + 7]!,
        isolated: flat[offset + 8]!,
        vaccinated: flat[offset + 9]!,
        detected: flat[offset + 10]!,
        hospitalised: flat[offset + 11]!,
        dead: flat[offset + 12]!,
        overflowDeaths: flat[offset + 13]!,
      };
      this.series.push(row, this.ticksPerDay);
      this.nextHistoryTick = row.tick + 1;
    }
  }

  private emitStats(): void {
    if (!this.sandbox || !this.onStats) return;
    this.onStats({
      tick: this.sandbox.tick,
      day: this.sandbox.tick / this.ticksPerDay,
      running: this.running,
      extinct: this.sandbox.extinct,
      attackRate: this.sandbox.attack_rate,
      counts: this.sandbox.counts(),
      ticksPerSecond: this.ticksPerSecond,
      fps: this.fps,
      msPerTick: this.msPerTick,
      uploadMs: this.renderer.timings.upload,
      drawMs: this.renderer.timings.draw,
      buildMs: this.buildMs,
      r0: this.sandbox.basic_reproduction_number,
      communityR0: this.sandbox.community_reproduction_number,
      meanDegrees: this.sandbox.mean_degrees(),
      communityExcessDegree: this.sandbox.community_excess_degree,
      isolated: this.series.latest?.isolated ?? 0,
      vaccinated: this.series.latest?.vaccinated ?? 0,
      detected: this.series.latest?.detected ?? 0,
      hospitalised: this.series.latest?.hospitalised ?? 0,
      dead: this.sandbox.dead_count,
      overflowDeaths: this.sandbox.overflow_death_count,
      bedCapacity: this.sandbox.bed_capacity,
      peakHospitalised: this.sandbox.peak_hospitalised,
      ageHistogram: this.sandbox.age_histogram(),
      deathsByAge: this.sandbox.deaths_by_age(),
      infectionsByAge: this.sandbox.infections_by_age(),
    });
  }

  /**
   * Summary of the secondary-case distribution over completed cases.
   *
   * Aggregation happens inside wasm, so this copies a dozen integers rather
   * than one per case; at 100,000 agents the raw array would be a 400 kB copy.
   * Returns `null` before a simulation exists.
   */
  secondaryCaseSummary(maxBin = 10): SecondaryCaseSummary | null {
    if (!this.sandbox) return null;
    const stats = this.sandbox.secondary_case_stats();
    const dispersion = stats[3] ?? -1;
    return {
      count: stats[0] ?? 0,
      mean: stats[1] ?? 0,
      variance: stats[2] ?? 0,
      // The core reports -1 where the sample is underdispersed and the negative
      // binomial does not apply.
      dispersion: dispersion < 0 ? null : dispersion,
      zeroShare: stats[4] ?? 0,
      topDecileShare: stats[5] ?? 0,
      histogram: Array.from(this.sandbox.secondary_case_histogram(maxBin)),
    };
  }

  /**
   * Samples a small connected neighbourhood of one contact layer for a
   * node-link diagram, and reads each sampled agent's current disease state.
   *
   * Node ids are real agent indices, so they can be used to look up anything
   * else the caller wants (household, degree, etc.) through `Sandbox`. States
   * are read from the same zero-copy view the renderer uses, not copied
   * separately — sampling ~300 nodes and pulling that many single bytes out of
   * an existing view is cheap, unlike the alternative of adding a whole new
   * state export just for this panel.
   */
  sampleSubgraph(layer: 0 | 1 | 2, maxNodes: number, seed: number): SubgraphSample | null {
    if (!this.sandbox || !this.views) return null;
    const flat = this.sandbox.subgraph(layer, maxNodes, seed);

    const nodeCount = flat[0] ?? 0;
    const nodes = Array.from(flat.slice(1, 1 + nodeCount));
    const edgeCountOffset = 1 + nodeCount;
    const edgeCount = flat[edgeCountOffset] ?? 0;
    const edgePairsStart = edgeCountOffset + 1;

    const edges: [number, number][] = [];
    for (let i = 0; i < edgeCount; i++) {
      const a = flat[edgePairsStart + i * 2];
      const b = flat[edgePairsStart + i * 2 + 1];
      if (a !== undefined && b !== undefined) edges.push([a, b]);
    }

    const states = this.views.states();
    const nodeStates = nodes.map((agent) => states[agent] ?? 0);

    return { nodes, edges, states: nodeStates };
  }

  /** Fraction of the population currently infectious. */
  get infectiousFraction(): number {
    if (!this.sandbox) return 0;
    return this.sandbox.infectious_count / this.sandbox.agents;
  }

  /**
   * Advances until the infectious fraction first reaches `target`.
   *
   * Used to position a benchmark at a specific point in the epidemic, since
   * per-tick cost varies by two orders of magnitude across a run.
   */
  advanceToPrevalence(target: number, maxTicks = 20_000): boolean {
    if (!this.sandbox) return false;
    for (let i = 0; i < maxTicks; i += 1) {
      if (this.sandbox.extinct) return false;
      if (this.infectiousFraction >= target) return true;
      this.sandbox.run(1);
    }
    return false;
  }

  /**
   * Measures sustained throughput with rendering active, driven synchronously
   * rather than by `requestAnimationFrame`.
   *
   * Bypassing rAF is deliberate: it decouples the measurement from the display
   * refresh rate, which would otherwise cap the answer at 60 regardless of how
   * much headroom there is, and it keeps the benchmark runnable in a backgrounded
   * tab where rAF is suspended entirely.
   *
   * Simulation and render time are attributed separately. Note that the render
   * figure is CPU-side submission cost — `bufferSubData` plus `drawArrays` — and
   * GPU execution is asynchronous, so it is a lower bound on total render cost
   * rather than a complete accounting.
   */
  benchmark(totalTicks: number, ticksPerBatch = this.ticksPerFrame): BenchmarkResult {
    if (!this.sandbox) {
      return { ticks: 0, ticksPerSecond: 0, msPerTick: 0, simMs: 0, renderMs: 0, frames: 0 };
    }

    let simMs = 0;
    let renderMs = 0;
    let ticks = 0;
    let frames = 0;

    const wallStart = performance.now();
    while (ticks < totalTicks && !this.sandbox.extinct) {
      const batch = Math.min(ticksPerBatch, totalTicks - ticks);

      const simStart = performance.now();
      this.sandbox.run(batch);
      simMs += performance.now() - simStart;
      ticks += batch;

      const renderStart = performance.now();
      this.renderOnce();
      renderMs += performance.now() - renderStart;
      frames += 1;
    }
    const wallMs = performance.now() - wallStart;

    this.drainHistory();
    return {
      ticks,
      ticksPerSecond: ticks > 0 ? (ticks * 1000) / wallMs : 0,
      msPerTick: ticks > 0 ? wallMs / ticks : 0,
      simMs,
      renderMs,
      frames,
    };
  }
}

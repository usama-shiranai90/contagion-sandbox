import { useCallback, useEffect, useRef, useState } from 'preact/hooks';
import { age_band_count, state_count, ticks_per_day } from '@wasm';
import { EpidemicChart } from './chart/curve';
import { ControlPanel } from './components/ControlPanel';
import { InterventionPanel } from './components/InterventionPanel';
import { NetworkGraph } from './components/NetworkGraph';
import { OutcomesPanel } from './components/OutcomesPanel';
import { PopulationPanel } from './components/PopulationPanel';
import { RealDataPanel } from './components/RealDataPanel';
import { StatsPanel } from './components/StatsPanel';
import { STATE_CSS, STATE_NAMES } from './render/palette';
import { AgentRenderer } from './render/renderer';
import { PresetNote, ScenarioBar } from './components/ScenarioBar';
import { SecondaryCases, type SecondaryCaseSummary } from './components/SecondaryCases';
import { benchmarkScenario, formatReports, fullBenchmark } from './sim/benchmark';
import { assertConstantsMatchWasm } from './sim/constants';
import { Engine, type EngineStats } from './sim/engine';
import {
  locationHasScenario,
  permalinkFor,
  scenarioFromLocation,
  updateLocation,
} from './sim/permalink';
import type { Preset } from './sim/presets';
import { DEFAULT_SCENARIO, type Scenario } from './sim/scenario';
import { initWasm } from './sim/wasm';

/**
 * Scenario fields that require the contact network to be regenerated.
 *
 * Everything else only restarts the epidemic, which reuses the existing graph —
 * both because it is far cheaper and because comparing two parameter settings is
 * only meaningful on the same network.
 */
const NETWORK_KEYS: readonly (keyof Scenario)[] = [
  'agents',
  'seed',
  'topology',
  'communityMeanDegree',
  'communityRewire',
  'communityAttachment',
  'communityExponent',
  'communityMinDegree',
  'communityMaxDegree',
  'enableHousehold',
  'householdSizeWeights',
  // Age assignment happens during network construction and decides who goes to
  // school versus work, so changing any of it needs the graph rebuilt.
  'ageEnabled',
  'ageBandWeights',
  'enableWorkplace',
  'workplaceParticipation',
  'workplaceMinSize',
  'workplaceMaxSize',
  'workplaceContacts',
  'workplaceRewire',
];

/**
 * How often the React-side readouts and the chart are refreshed, in ms.
 *
 * The simulation and the WebGL field run at full frame rate; these do not need
 * to. Re-rendering the stats panel sixty times a second would spend more time in
 * the virtual DOM than in the epidemic.
 */
const UI_REFRESH_MS = 100;

export function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const chartHostRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<Engine | null>(null);
  const chartRef = useRef<EpidemicChart | null>(null);
  const appliedScenario = useRef<Scenario | null>(null);
  const lastUiUpdate = useRef(0);
  const lastSummaryUpdate = useRef(0);

  // A shared link is the initial state. Falling back to the defaults means a
  // corrupt hash yields a working page rather than a blank one.
  const [scenario, setScenario] = useState<Scenario>(() =>
    locationHasScenario() ? scenarioFromLocation() : DEFAULT_SCENARIO,
  );
  const [activePreset, setActivePreset] = useState<Preset | null>(null);
  const [presetDismissed, setPresetDismissed] = useState(false);
  const [summary, setSummary] = useState<SecondaryCaseSummary | null>(null);
  const [stats, setStats] = useState<EngineStats | null>(null);
  const [running, setRunning] = useState(false);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [ticksPerFrame, setTicksPerFrame] = useState(4);
  const [tab, setTab] = useState<'model' | 'interventions' | 'population' | 'spread'>('model');
  const [mainView, setMainView] = useState<'field' | 'network'>('field');
  // Bumped every time the contact network is actually regenerated, so the
  // network-graph inspector knows a previously sampled subgraph's node indices
  // may no longer refer to the same agents and it needs to resample.
  const [networkVersion, setNetworkVersion] = useState(0);

  /** Whether the user has moved away from the preset they loaded. */
  const presetModified =
    activePreset !== null &&
    (Object.keys(scenario) as (keyof Scenario)[]).some(
      (key) => scenario[key] !== activePreset.scenario[key],
    );

  const activeInterventions =
    (scenario.vaxEnabled ? 1 : 0) +
    (scenario.isoEnabled ? 1 : 0) +
    (scenario.traceEnabled ? 1 : 0) +
    (scenario.attHouseholdFactor < 1 ? 1 : 0) +
    (scenario.attWorkplaceFactor < 1 ? 1 : 0) +
    (scenario.attCommunityFactor < 1 ? 1 : 0);

  const activeExtensions =
    (scenario.ageEnabled ? 1 : 0) +
    (scenario.healthcareEnabled ? 1 : 0) +
    (scenario.waningEnabled ? 1 : 0);

  // -- one-time setup ------------------------------------------------------
  useEffect(() => {
    let cancelled = false;

    (async () => {
      try {
        await initWasm();
        if (cancelled) return;
        // Guard the constants the UI mirrors from the core against drift.
        assertConstantsMatchWasm(
          ticks_per_day(),
          state_count(),
          age_band_count(),
          STATE_NAMES.length,
        );

        const canvas = canvasRef.current;
        const chartHost = chartHostRef.current;
        if (!canvas || !chartHost) throw new Error('mount points missing');

        const renderer = new AgentRenderer(canvas);
        const engine = new Engine(renderer, ticks_per_day());
        const chart = new EpidemicChart(chartHost);
        chart.mount(chartHost.clientWidth, chartHost.clientHeight);

        engine.onStats = (next) => {
          const now = performance.now();
          if (now - lastUiUpdate.current < UI_REFRESH_MS && next.running) return;
          lastUiUpdate.current = now;
          setStats(next);
          setRunning(next.running);
        };
        engine.onSeriesChanged = () => {
          chart.update(engine.series);
          // The histogram is a whole-run summary and does not need to keep up
          // with the field; refreshing it on the same cadence as the readouts is
          // plenty and keeps the aggregation off the frame path.
          const now = performance.now();
          if (now - lastSummaryUpdate.current > 400) {
            lastSummaryUpdate.current = now;
            setSummary(engine.secondaryCaseSummary());
          }
        };

        engineRef.current = engine;
        chartRef.current = chart;

        const initial = locationHasScenario() ? scenarioFromLocation() : DEFAULT_SCENARIO;
        engine.build(initial);
        appliedScenario.current = initial;
        setSummary(engine.secondaryCaseSummary());
        setNetworkVersion((v) => v + 1);
        setBusy(false);

        // Development-only handle so the PERF.md numbers can be reproduced from
        // the console instead of being taken on trust. Stripped from production
        // builds by Vite's dead-code elimination.
        if (import.meta.env.DEV) {
          (window as unknown as Record<string, unknown>).__contagionBench = {
            engine,
            defaults: DEFAULT_SCENARIO,
            full: (agents?: number) => formatReports(fullBenchmark(engine, agents)),
            scenario: (patch: Partial<Scenario>) =>
              formatReports([benchmarkScenario(engine, { ...DEFAULT_SCENARIO, ...patch })]),
          };
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      }
    })();

    return () => {
      cancelled = true;
      engineRef.current?.dispose();
      chartRef.current?.destroy();
      engineRef.current = null;
      chartRef.current = null;
    };
  }, []);

  // -- keep canvas and chart sized to their containers ----------------------
  useEffect(() => {
    const canvas = canvasRef.current;
    const chartHost = chartHostRef.current;
    if (!canvas || !chartHost) return;

    const observer = new ResizeObserver(() => {
      engineRef.current?.resize();
      chartRef.current?.resize(chartHost.clientWidth, chartHost.clientHeight);
    });
    observer.observe(canvas);
    observer.observe(chartHost);
    return () => observer.disconnect();
  }, []);

  // -- apply scenario changes, debounced -----------------------------------
  useEffect(() => {
    const engine = engineRef.current;
    const previous = appliedScenario.current;
    if (!engine || !previous || previous === scenario) return;

    const handle = window.setTimeout(() => {
      const rebuildNetwork = NETWORK_KEYS.some((key) => previous[key] !== scenario[key]);
      setBusy(true);
      // Let the "busy" state paint before the synchronous build blocks the
      // main thread; at 100,000 agents that is a visible pause.
      requestAnimationFrame(() => {
        try {
          if (rebuildNetwork) {
            engine.build(scenario);
            setNetworkVersion((v) => v + 1);
          } else {
            engine.restartEpidemic(scenario);
          }
          appliedScenario.current = scenario;
          setSummary(engine.secondaryCaseSummary());
        } catch (err) {
          setError(err instanceof Error ? err.message : String(err));
        } finally {
          setBusy(false);
          setRunning(false);
        }
      });
    }, 250);

    return () => window.clearTimeout(handle);
  }, [scenario]);

  // Keep the address bar in step with the parameters, so the link in the box is
  // always the link that reproduces what is on screen.
  useEffect(() => {
    updateLocation(scenario);
  }, [scenario]);

  const patchScenario = useCallback((patch: Partial<Scenario>) => {
    setScenario((current) => ({ ...current, ...patch }));
  }, []);

  const handleLoadPreset = useCallback((preset: Preset) => {
    setScenario(preset.scenario);
    setActivePreset(preset);
    setPresetDismissed(false);
  }, []);

  /**
   * Copies the permalink. Returns whether it made it to the clipboard — the API
   * is unavailable over plain HTTP and can be refused outright, and silently
   * pretending otherwise would be worse than saying so.
   */
  const handleShare = useCallback(async () => {
    const link = permalinkFor(scenario);
    try {
      await navigator.clipboard.writeText(link);
      return true;
    } catch {
      return false;
    }
  }, [scenario]);

  const handlePlayPause = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    if (engine.isRunning) {
      engine.pause();
      setRunning(false);
    } else {
      engine.play();
      setRunning(true);
    }
  }, []);

  const handleStep = useCallback(() => {
    engineRef.current?.stepOnce();
  }, []);

  const handleReset = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    engine.pause();
    setRunning(false);
    engine.restartEpidemic(scenario);
  }, [scenario]);

  const handleTicksPerFrame = useCallback((value: number) => {
    if (engineRef.current) engineRef.current.ticksPerFrame = value;
    setTicksPerFrame(value);
  }, []);

  if (error) {
    return (
      <div class="shell">
        <main class="stage stage--error">
          <h1>Contagion Sandbox</h1>
          <p class="readout readout--error">{error}</p>
          <p class="field__hint">
            This tool needs WebGL2 and WebAssembly. Both are available in current
            versions of Chrome, Firefox, Edge and Safari.
          </p>
        </main>
        <Disclaimer />
      </div>
    );
  }

  return (
    <div class="shell">
      <header class="masthead">
        <div class="masthead__title">
          <h1>Contagion Sandbox</h1>
          <p>Agent-based epidemic dynamics on a stratified contact network</p>
        </div>
        <div class="masthead__readouts">
          <Readout label="Day" value={stats ? stats.day.toFixed(1) : '—'} />
          <Readout
            label="Infectious"
            value={stats ? formatCount(infectiousOf(stats)) : '—'}
          />
          <Readout
            label="Ever infected"
            value={stats ? `${(stats.attackRate * 100).toFixed(1)}%` : '—'}
          />
          {scenario.healthcareEnabled && (
            <Readout label="Deaths" value={stats ? formatCount(stats.dead) : '—'} />
          )}
        </div>
      </header>

      <ScenarioBar
        activePresetId={activePreset && !presetModified ? activePreset.id : null}
        onLoad={handleLoadPreset}
        onShare={handleShare}
      />

      {activePreset && !presetDismissed && (
        <PresetNote
          preset={activePreset}
          modified={presetModified}
          onDismiss={() => setPresetDismissed(true)}
        />
      )}

      <div class="workspace">
        <div class="viewport">
          <div class="viewport__toggle tabs" role="tablist">
            <button
              role="tab"
              aria-selected={mainView === 'field'}
              class={mainView === 'field' ? 'tab tab--active' : 'tab'}
              onClick={() => setMainView('field')}
            >
              Outbreak
            </button>
            <button
              role="tab"
              aria-selected={mainView === 'network'}
              class={mainView === 'network' ? 'tab tab--active' : 'tab'}
              onClick={() => setMainView('network')}
              title="Node-link diagram of a sampled neighbourhood — who is actually connected to whom"
            >
              Network
            </button>
          </div>

          {/*
            Both bodies stay mounted at all times and only toggle via CSS.
            The canvas holds a WebGL context created once in the setup effect
            and the chart host holds a uPlot instance mounted once the same
            way — conditionally removing either from the tree would destroy
            that context/instance permanently, with nothing to recreate it
            when the user switched back.
          */}
          <div
            class={
              mainView === 'field' ? 'viewport__body' : 'viewport__body viewport__body--hidden'
            }
          >
            <div class="agent-field">
              <canvas ref={canvasRef} class="agent-field__canvas" />
              {/* Legend sits on the field rather than in the sidebar: the colours
                  are the primary display, and a reader should not have to hunt
                  for what they mean. */}
              <ul class="fieldlegend">
                {STATE_NAMES.map((name, i) => (
                  <li key={name}>
                    <span class="fieldlegend__swatch" style={{ background: STATE_CSS[i] }} />
                    {name}
                  </li>
                ))}
              </ul>
              {scenario.enableHousehold ? (
                <p class="agent-field__caption">
                  Each dot is one person. Position is their household, fixed for the
                  whole run — the outbreak spreads through the contact network, not
                  across the screen.
                </p>
              ) : (
                <p class="agent-field__notice">
                  Household clustering is off in this scenario, so every agent is
                  effectively its own household — positions are scattered with no
                  grouping, and network edges are randomised independently of position
                  too. The field will look like static rather than a spreading
                  outbreak. Color proportions are still exact; only the spatial layout
                  carries no information. Turn on the household layer, or load a preset
                  that keeps it on, to see clustering.
                </p>
              )}
              {busy && <div class="agent-field__overlay">Generating contact network…</div>}
            </div>
            <div ref={chartHostRef} class="chart" />
          </div>

          <div
            class={
              mainView === 'network'
                ? 'viewport__body viewport__body--network'
                : 'viewport__body viewport__body--network viewport__body--hidden'
            }
          >
            <NetworkGraph engine={engineRef.current} networkVersion={networkVersion} />
          </div>
        </div>

        <aside class="sidebar">
          <div class="tabs" role="tablist">
            <button
              role="tab"
              aria-selected={tab === 'model'}
              class={tab === 'model' ? 'tab tab--active' : 'tab'}
              onClick={() => setTab('model')}
            >
              Model
            </button>
            <button
              role="tab"
              aria-selected={tab === 'interventions'}
              class={tab === 'interventions' ? 'tab tab--active' : 'tab'}
              onClick={() => setTab('interventions')}
            >
              Interventions
              {activeInterventions > 0 && <span class="tab__badge">{activeInterventions}</span>}
            </button>
            <button
              role="tab"
              aria-selected={tab === 'population'}
              class={tab === 'population' ? 'tab tab--active' : 'tab'}
              onClick={() => setTab('population')}
            >
              People
              {activeExtensions > 0 && <span class="tab__badge">{activeExtensions}</span>}
            </button>
            <button
              role="tab"
              aria-selected={tab === 'spread'}
              class={tab === 'spread' ? 'tab tab--active' : 'tab'}
              onClick={() => setTab('spread')}
            >
              Spread
            </button>
          </div>

          {tab === 'model' && (
            <>
              <ControlPanel
                scenario={scenario}
                running={running}
                busy={busy}
                ticksPerFrame={ticksPerFrame}
                onChange={patchScenario}
                onTicksPerFrame={handleTicksPerFrame}
                onPlayPause={handlePlayPause}
                onStep={handleStep}
                onReset={handleReset}
              />
              <div class="panel">
                <RealDataPanel scenario={scenario} onChange={patchScenario} />
              </div>
            </>
          )}
          {tab === 'interventions' && (
            <InterventionPanel scenario={scenario} onChange={patchScenario} />
          )}
          {tab === 'population' && (
            <PopulationPanel scenario={scenario} onChange={patchScenario} />
          )}
          {tab === 'spread' && (
            <div class="panel">
              <SecondaryCases summary={summary} />
              <OutcomesPanel stats={stats} scenario={scenario} />
            </div>
          )}
          <StatsPanel stats={stats} />
        </aside>
      </div>

      <Disclaimer />
    </div>
  );
}

function infectiousOf(stats: EngineStats): number {
  return (stats.counts[2] ?? 0) + (stats.counts[3] ?? 0) + (stats.counts[4] ?? 0);
}

function formatCount(value: number): string {
  return value.toLocaleString();
}

function Readout({ label, value }: { label: string; value: string }) {
  return (
    <div class="masthead__readout">
      <span class="masthead__readout-label">{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

/** Required by the responsible-use constraints: persistent, not dismissible. */
function Disclaimer() {
  return (
    <footer class="disclaimer" role="note">
      Teaching model &middot; synthetic population &middot; not calibrated to any real
      pathogen or place &middot; <strong>not a forecast</strong>
    </footer>
  );
}

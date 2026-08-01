import { useEffect, useMemo, useState } from 'preact/hooks';
import { STATE_CSS, STATE_NAMES } from '../render/palette';
import { forceDirectedLayout } from '../render/forceLayout';
import type { Engine, SubgraphSample } from '../sim/engine';

interface Props {
  engine: Engine | null;
  /** Bumped by the caller whenever the network is rebuilt, to force a resample. */
  networkVersion: number;
}

const LAYER_OPTIONS: { value: 0 | 1 | 2; label: string }[] = [
  { value: 0, label: 'Household' },
  { value: 1, label: 'Workplace' },
  { value: 2, label: 'Community' },
];

/** Node cap for the layout. A few hundred is legible; more turns to a smear. */
const MAX_NODES = 220;

/**
 * Node-link diagram of a small sampled neighbourhood of one contact layer.
 *
 * This is the "map" the spec allows for: not geography (see the discussion
 * that led here), but the actual contact structure — who is connected to
 * whom, colored by current disease state. It is a static snapshot, resampled
 * on demand, not a live animation: the main agent field already owns the
 * real-time view, and 100,000 points is exactly why *that* view avoids
 * drawing edges at all. This panel exists for the few hundred nodes where
 * edges are exactly the point.
 */
export function NetworkGraph({ engine, networkVersion }: Props) {
  const [layer, setLayer] = useState<0 | 1 | 2>(2);
  const [seed, setSeed] = useState(1);
  const [sample, setSample] = useState<SubgraphSample | null>(null);
  const [size, setSize] = useState({ width: 600, height: 400 });

  const resample = () => setSeed((s) => s + 1);

  useEffect(() => {
    if (!engine) return;
    setSample(engine.sampleSubgraph(layer, MAX_NODES, seed));
    // Re-sampling on every network rebuild too: the old subgraph's node
    // indices may no longer mean the same agents once the graph regenerates.
  }, [engine, layer, seed, networkVersion]);

  const layout = useMemo(() => {
    if (!sample) return [];
    return forceDirectedLayout(sample.nodes.length, sample.edges, size.width, size.height, seed);
  }, [sample, size.width, size.height, seed]);

  return (
    <div class="graph-panel">
      <div class="graph-panel__controls">
        <label class="field" style={{ marginBottom: 0, flex: 1 }}>
          <span class="field__label">Layer</span>
          <select
            value={layer}
            onChange={(e) => setLayer(Number((e.target as HTMLSelectElement).value) as 0 | 1 | 2)}
          >
            {LAYER_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </label>
        <button class="button" onClick={resample}>
          Resample
        </button>
      </div>

      <div
        class="graph-panel__canvas-host"
        ref={(el) => {
          if (el && (el.clientWidth !== size.width || el.clientHeight !== size.height)) {
            if (el.clientWidth > 0 && el.clientHeight > 0) {
              setSize({ width: el.clientWidth, height: el.clientHeight });
            }
          }
        }}
      >
        {sample && layout.length > 0 && (
          <svg
            class="graph-panel__svg"
            viewBox={`0 0 ${size.width} ${size.height}`}
            preserveAspectRatio="xMidYMid meet"
          >
            <g stroke="#30363d" stroke-width={1}>
              {sample.edges.map(([a, b], i) => {
                const pa = layout[a];
                const pb = layout[b];
                if (!pa || !pb) return null;
                return <line key={i} x1={pa.x} y1={pa.y} x2={pb.x} y2={pb.y} />;
              })}
            </g>
            <g>
              {sample.nodes.map((agent, i) => {
                const p = layout[i];
                if (!p) return null;
                return (
                  <circle
                    key={agent}
                    cx={p.x}
                    cy={p.y}
                    r={4}
                    fill={STATE_CSS[sample.states[i] ?? 0]}
                    stroke="#0d1117"
                    stroke-width={1}
                  >
                    <title>
                      agent {agent} — {STATE_NAMES[sample.states[i] ?? 0]}
                    </title>
                  </circle>
                );
              })}
            </g>
          </svg>
        )}
        {!sample && <div class="agent-field__overlay">Sampling the network…</div>}
      </div>

      <p class="graph-panel__meta">
        {sample
          ? `${sample.nodes.length} agents, ${sample.edges.length} edges sampled from the ${
              LAYER_OPTIONS.find((o) => o.value === layer)?.label.toLowerCase()
            } layer — a static snapshot, not live. Node color is each agent's disease
            state at the moment of sampling; resample to refresh it.`
          : ''}
      </p>
    </div>
  );
}

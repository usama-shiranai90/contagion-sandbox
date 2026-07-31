import { STATE_CSS, STATE_NAMES } from '../render/palette';
import type { EngineStats } from '../sim/engine';

/** Whether the simulation is meeting the project's stated performance target. */
const TARGET_TICKS_PER_SECOND = 60;

export function StatsPanel({ stats }: { stats: EngineStats | null }) {
  if (!stats) {
    return (
      <div class="panel">
        <section class="section">
          <h2>Status</h2>
          <p class="field__hint">Building the contact network…</p>
        </section>
      </div>
    );
  }

  const total = stats.counts.reduce((a, b) => a + b, 0) || 1;
  const meetsTarget = stats.ticksPerSecond >= TARGET_TICKS_PER_SECOND;

  return (
    <div class="panel">
      <section class="section">
        <h2>Compartments</h2>
        <ul class="legend">
          {STATE_NAMES.map((name, i) => {
            const count = stats.counts[i] ?? 0;
            return (
              <li key={name}>
                <span class="legend__swatch" style={{ background: STATE_CSS[i] }} />
                <span class="legend__name">{name}</span>
                <span class="legend__value">{count.toLocaleString()}</span>
                <span class="legend__pct">{((count / total) * 100).toFixed(1)}%</span>
              </li>
            );
          })}
        </ul>
      </section>

      <section class="section">
        <h2>Network</h2>
        <dl class="readouts">
          <Readout
            label="R₀ (all layers)"
            value={stats.r0.toFixed(2)}
            hint="Next-generation matrix; optimistic for households"
          />
          <Readout
            label="R₀ (community)"
            value={stats.communityR0.toFixed(2)}
            hint="Hold this fixed when comparing topologies"
          />
          <Readout
            label="Excess degree"
            value={stats.communityExcessDegree.toFixed(1)}
            hint="(⟨k²⟩−⟨k⟩)/⟨k⟩ — the branching factor"
          />
          <Readout label="⟨k⟩ household" value={fmt(stats.meanDegrees[0])} />
          <Readout label="⟨k⟩ workplace" value={fmt(stats.meanDegrees[1])} />
          <Readout label="⟨k⟩ community" value={fmt(stats.meanDegrees[2])} />
        </dl>
      </section>

      {(stats.vaccinated > 0 || stats.detected > 0 || stats.isolated > 0) && (
        <section class="section">
          <h2>Interventions</h2>
          <dl class="readouts">
            <Readout label="Doses given" value={stats.vaccinated.toLocaleString()} />
            <Readout label="Cases detected" value={stats.detected.toLocaleString()} />
            <Readout
              label="Currently confined"
              value={stats.isolated.toLocaleString()}
              hint="Isolated cases plus traced contacts"
            />
          </dl>
        </section>
      )}

      <section class="section">
        <h2>Performance</h2>
        <dl class="readouts">
          <Readout
            label="Ticks / sec"
            value={stats.ticksPerSecond.toFixed(0)}
            tone={meetsTarget ? 'good' : 'warn'}
            hint={`target ≥ ${TARGET_TICKS_PER_SECOND}`}
          />
          <Readout label="Frames / sec" value={stats.fps.toFixed(0)} />
          <Readout label="ms / tick" value={stats.msPerTick.toFixed(3)} />
          <Readout label="State upload" value={`${stats.uploadMs.toFixed(3)} ms`} />
          <Readout label="Draw call" value={`${stats.drawMs.toFixed(3)} ms`} />
          <Readout label="Network build" value={`${stats.buildMs.toFixed(0)} ms`} />
        </dl>
      </section>
    </div>
  );
}

function Readout({
  label,
  value,
  hint,
  tone,
}: {
  label: string;
  value: string;
  hint?: string;
  tone?: 'good' | 'warn';
}) {
  return (
    <div class="readout-row">
      <dt>{label}</dt>
      <dd class={tone ? `tone--${tone}` : undefined}>
        {value}
        {hint && <span class="readout-row__hint">{hint}</span>}
      </dd>
    </div>
  );
}

function fmt(value: number | undefined): string {
  return value === undefined ? '—' : value.toFixed(1);
}

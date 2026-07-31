import type { ComponentChildren } from 'preact';
import { Topology, TOPOLOGY_LABELS, type Scenario } from '../sim/scenario';

interface Props {
  scenario: Scenario;
  running: boolean;
  busy: boolean;
  ticksPerFrame: number;
  onChange: (patch: Partial<Scenario>) => void;
  onTicksPerFrame: (value: number) => void;
  onPlayPause: () => void;
  onStep: () => void;
  onReset: () => void;
}

const POPULATIONS = [10_000, 25_000, 50_000, 100_000];

export function ControlPanel({
  scenario,
  running,
  busy,
  ticksPerFrame,
  onChange,
  onTicksPerFrame,
  onPlayPause,
  onStep,
  onReset,
}: Props) {
  return (
    <div class="panel">
      <div class="transport">
        <button class="button button--primary" onClick={onPlayPause} disabled={busy}>
          {running ? 'Pause' : 'Play'}
        </button>
        <button class="button" onClick={onStep} disabled={busy || running}>
          Step
        </button>
        <button class="button" onClick={onReset} disabled={busy}>
          Reset
        </button>
      </div>

      <Section title="Network">
        <Field label="Population">
          <select
            value={scenario.agents}
            onChange={(e) => onChange({ agents: Number((e.target as HTMLSelectElement).value) })}
          >
            {POPULATIONS.map((n) => (
              <option key={n} value={n}>
                {n.toLocaleString()}
              </option>
            ))}
          </select>
        </Field>

        <Field label="Community topology" hint="The dropdown the whole tool is about.">
          <select
            value={scenario.topology}
            onChange={(e) =>
              onChange({ topology: Number((e.target as HTMLSelectElement).value) as Topology })
            }
          >
            {Object.entries(TOPOLOGY_LABELS).map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </Field>

        {/* Each generator is parameterised differently; showing the inactive
            controls would imply they do something. */}
        {(scenario.topology === Topology.ErdosRenyi ||
          scenario.topology === Topology.WattsStrogatz) && (
          <Slider
            label="Mean community degree"
            value={scenario.communityMeanDegree}
            min={2}
            max={24}
            step={1}
            onChange={(v) => onChange({ communityMeanDegree: v })}
          />
        )}

        {scenario.topology === Topology.WattsStrogatz && (
          <Slider
            label="Rewiring probability"
            value={scenario.communityRewire}
            min={0}
            max={1}
            step={0.01}
            decimals={2}
            onChange={(v) => onChange({ communityRewire: v })}
          />
        )}

        {scenario.topology === Topology.BarabasiAlbert && (
          <Slider
            label="Edges per new node (m)"
            hint="Mean degree is about 2m."
            value={scenario.communityAttachment}
            min={1}
            max={10}
            step={1}
            onChange={(v) => onChange({ communityAttachment: v })}
          />
        )}

        {scenario.topology === Topology.ConfigurationPowerLaw && (
          <>
            <Slider
              label="Power-law exponent γ"
              hint="Smaller means a heavier tail and bigger hubs."
              value={scenario.communityExponent}
              min={2.05}
              max={3.5}
              step={0.05}
              decimals={2}
              onChange={(v) => onChange({ communityExponent: v })}
            />
            <Slider
              label="Degree cutoff"
              value={scenario.communityMaxDegree}
              min={50}
              max={2000}
              step={50}
              onChange={(v) => onChange({ communityMaxDegree: v })}
            />
          </>
        )}

        <div class="toggles">
          <Toggle
            label="Household layer"
            checked={scenario.enableHousehold}
            onChange={(v) => onChange({ enableHousehold: v })}
          />
          <Toggle
            label="Workplace layer"
            checked={scenario.enableWorkplace}
            onChange={(v) => onChange({ enableWorkplace: v })}
          />
        </div>

        <Field label="Seed">
          <input
            type="number"
            min={0}
            step={1}
            value={scenario.seed}
            onInput={(e) => {
              const value = Number((e.target as HTMLInputElement).value);
              if (Number.isFinite(value)) onChange({ seed: Math.max(0, Math.round(value)) });
            }}
          />
        </Field>
      </Section>

      <Section title="Disease">
        <Slider
          label="Transmission rate β"
          hint="Per contact, per day."
          value={scenario.beta}
          min={0}
          max={0.6}
          step={0.005}
          decimals={3}
          onChange={(v) => onChange({ beta: v })}
        />
        <Slider
          label="Symptomatic fraction"
          value={scenario.pSymptomatic}
          min={0}
          max={1}
          step={0.05}
          decimals={2}
          onChange={(v) => onChange({ pSymptomatic: v })}
        />
        <Slider
          label="Latent period (days)"
          value={scenario.latentMeanDays}
          min={0.5}
          max={10}
          step={0.5}
          decimals={1}
          onChange={(v) => onChange({ latentMeanDays: v })}
        />
        <Slider
          label="Initial infections"
          value={scenario.initialInfections}
          min={1}
          max={200}
          step={1}
          onChange={(v) => onChange({ initialInfections: v })}
        />
      </Section>

      <Section title="Playback">
        <Slider
          label="Ticks per frame"
          hint="Simulation speed. Rendering stays at display cadence."
          value={ticksPerFrame}
          min={1}
          max={16}
          step={1}
          onChange={onTicksPerFrame}
        />
      </Section>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ComponentChildren }) {
  return (
    <section class="section">
      <h2>{title}</h2>
      {children}
    </section>
  );
}

function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: ComponentChildren;
}) {
  return (
    <label class="field">
      <span class="field__label">{label}</span>
      {children}
      {hint && <span class="field__hint">{hint}</span>}
    </label>
  );
}

function Slider({
  label,
  hint,
  value,
  min,
  max,
  step,
  decimals = 0,
  onChange,
}: {
  label: string;
  hint?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  decimals?: number;
  onChange: (value: number) => void;
}) {
  return (
    <label class="field">
      <span class="field__label">
        {label}
        <output>{value.toFixed(decimals)}</output>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onInput={(e) => onChange(Number((e.target as HTMLInputElement).value))}
      />
      {hint && <span class="field__hint">{hint}</span>}
    </label>
  );
}

function Toggle({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <label class="toggle">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange((e.target as HTMLInputElement).checked)}
      />
      <span>{label}</span>
    </label>
  );
}

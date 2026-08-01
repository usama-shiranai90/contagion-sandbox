import { AGE_BAND_LABELS, type Scenario } from '../sim/scenario';
import { Slider, Toggle } from './controls';

interface Props {
  scenario: Scenario;
  onChange: (patch: Partial<Scenario>) => void;
}

/**
 * Age structure, severe outcomes and waning immunity.
 *
 * All three are off by default. That is not timidity — it is what keeps the
 * tool's headline claims checkable: the validation suite measures the plain
 * SEIR model against closed-form results, and every mechanism here is one the
 * closed forms do not cover.
 */
export function PopulationPanel({ scenario, onChange }: Props) {
  return (
    <div class="panel">
      <section class="section">
        <h2>Age structure</h2>
        <Toggle
          label="Enabled"
          checked={scenario.ageEnabled}
          onChange={(ageEnabled) => onChange({ ageEnabled })}
        />
        <p class="note">
          Gives every agent an age band. Households mix generations, schools take
          children and workplaces take working adults, and susceptibility varies
          by band. Without it every agent is interchangeable.
        </p>

        {scenario.ageEnabled && (
          <>
            <h2 class="section__subhead">Population pyramid</h2>
            <BandEditor
              values={scenario.ageBandWeights}
              max={0.4}
              step={0.005}
              decimals={3}
              onChange={(ageBandWeights) => onChange({ ageBandWeights })}
            />
            <p class="note">
              Share of the population in each band. The realised pyramid only
              approximates this — household composition constrains it, since a
              household needs adults before it can have children.
            </p>

            <h2 class="section__subhead">Relative susceptibility</h2>
            <BandEditor
              values={scenario.ageSusceptibility}
              max={1}
              step={0.05}
              decimals={2}
              onChange={(ageSusceptibility) => onChange({ ageSusceptibility })}
            />
          </>
        )}
      </section>

      <section class="section">
        <h2>Healthcare</h2>
        <Toggle
          label="Severe cases, hospitalisation and death"
          checked={scenario.healthcareEnabled}
          onChange={(healthcareEnabled) => onChange({ healthcareEnabled })}
        />
        {scenario.healthcareEnabled && !scenario.ageEnabled && (
          <p class="note note--warn">
            Severity is graded by age. With age structure off every agent uses
            the youngest band's rates, so the death toll will be far lower and
            entirely flat — enable age structure for this to mean anything.
          </p>
        )}

        {scenario.healthcareEnabled && (
          <>
            <Slider
              label="Beds per 100,000"
              hint="Severe cases treatable at once. Lower this to watch capacity bind."
              value={scenario.bedsPer100k}
              min={10}
              max={2000}
              step={10}
              onChange={(bedsPer100k) => onChange({ bedsPer100k })}
            />
            <Slider
              label="Fatality multiplier with no bed"
              hint="Applied at admission, once, to patients arriving into a full ward."
              value={scenario.overflowFatalityMultiplier}
              min={1}
              max={8}
              step={0.1}
              decimals={1}
              onChange={(overflowFatalityMultiplier) =>
                onChange({ overflowFatalityMultiplier })
              }
            />
            <Slider
              label="Severe case duration (days)"
              value={scenario.severeMeanDays}
              min={1}
              max={40}
              step={1}
              onChange={(severeMeanDays) => onChange({ severeMeanDays })}
            />

            {scenario.ageEnabled && (
              <>
                <h2 class="section__subhead">Severe case rate by age</h2>
                <BandEditor
                  values={scenario.ageSeverity}
                  max={0.5}
                  step={0.002}
                  decimals={3}
                  onChange={(ageSeverity) => onChange({ ageSeverity })}
                />
                <h2 class="section__subhead">Fatality rate by age</h2>
                <BandEditor
                  values={scenario.ageFatality}
                  max={0.8}
                  step={0.005}
                  decimals={3}
                  onChange={(ageFatality) => onChange({ ageFatality })}
                />
                <p class="note">
                  Both ramps are synthetic — plausible monotonic shapes chosen to
                  make the age gradient visible, not measurements of any real
                  disease.
                </p>
              </>
            )}
          </>
        )}
      </section>

      <section class="section">
        <h2>Waning immunity</h2>
        <Toggle
          label="Recovery wears off"
          checked={scenario.waningEnabled}
          onChange={(waningEnabled) => onChange({ waningEnabled })}
        />
        <p class="note">
          Turns SEIR into SEIRS. With protection lapsing, the epidemic no longer
          burns out — it settles into recurring waves instead.
        </p>

        {scenario.waningEnabled && (
          <>
            <Slider
              label="Protection lasts (days)"
              value={scenario.waningMeanDays}
              min={10}
              max={720}
              step={10}
              onChange={(waningMeanDays) => onChange({ waningMeanDays })}
            />
            <Slider
              label="Protection retained after waning"
              hint="0 returns agents to full susceptibility; 1 never lets them be reinfected."
              value={scenario.waningResidualProtection}
              min={0}
              max={1}
              step={0.05}
              decimals={2}
              onChange={(waningResidualProtection) => onChange({ waningResidualProtection })}
            />
          </>
        )}
      </section>
    </div>
  );
}

/**
 * Eight sliders, one per age band.
 *
 * Compact rows rather than full-width sliders: eight stacked standard controls
 * would push everything else in the sidebar below the fold.
 */
function BandEditor({
  values,
  max,
  step,
  decimals,
  onChange,
}: {
  values: readonly number[];
  max: number;
  step: number;
  decimals: number;
  onChange: (next: Scenario['ageBandWeights']) => void;
}) {
  const update = (index: number, value: number) => {
    const next = [...values] as Scenario['ageBandWeights'];
    next[index] = value;
    onChange(next);
  };

  return (
    <ul class="bandeditor">
      {AGE_BAND_LABELS.map((label, i) => (
        <li key={label}>
          <span class="bandeditor__label">{label}</span>
          <input
            type="range"
            min={0}
            max={max}
            step={step}
            value={values[i] ?? 0}
            aria-label={`${label} band`}
            onInput={(e) => update(i, Number((e.target as HTMLInputElement).value))}
          />
          <output>{(values[i] ?? 0).toFixed(decimals)}</output>
        </li>
      ))}
    </ul>
  );
}

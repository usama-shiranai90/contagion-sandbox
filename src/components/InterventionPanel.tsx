import { TICKS_PER_DAY } from '../sim/constants';
import {
  VACCINATION_LABELS,
  VaccinationStrategy,
  type Scenario,
} from '../sim/scenario';
import { Field, Slider, Toggle } from './controls';

interface Props {
  scenario: Scenario;
  onChange: (patch: Partial<Scenario>) => void;
}

/**
 * The four v1 interventions.
 *
 * Every mechanism leads with its **start day**, not its strength. That ordering
 * is deliberate: users reliably expect intensity to dominate and are reliably
 * surprised that timing does, and a panel that buries the start tick below three
 * strength sliders quietly teaches the opposite of the lesson.
 */
export function InterventionPanel({ scenario, onChange }: Props) {
  const detectionActive = scenario.isoEnabled;

  return (
    <div class="panel">
      <section class="section">
        <h2>Vaccination</h2>
        <Toggle
          label="Enabled"
          checked={scenario.vaxEnabled}
          onChange={(v) => onChange({ vaxEnabled: v })}
        />
        {scenario.vaxEnabled && (
          <>
            <Field label="Targeting">
              <select
                value={scenario.vaxStrategy}
                onChange={(e) =>
                  onChange({
                    vaxStrategy: Number(
                      (e.target as HTMLSelectElement).value,
                    ) as VaccinationStrategy,
                  })
                }
              >
                {Object.entries(VACCINATION_LABELS).map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </Field>
            {scenario.vaxStrategy === VaccinationStrategy.DegreeTargeted && (
              <p class="note">
                Highest community degree first. Compare against random — the same
                doses, allocated differently. The gap is widest at moderate R₀; if
                β is high enough that nearly everyone is infected regardless, no
                allocation can distinguish itself.
              </p>
            )}
            {scenario.vaxStrategy === VaccinationStrategy.Ring && !detectionActive && (
              <p class="note note--warn">
                Ring vaccination follows detected cases. Enable symptomatic
                isolation below, or nothing will be detected and no doses will be
                given.
              </p>
            )}
            <DaySlider
              label="Start day"
              ticks={scenario.vaxStartTick}
              max={120}
              onChange={(vaxStartTick) => onChange({ vaxStartTick })}
            />
            <Slider
              label="Coverage"
              hint="Share of the population the dose budget can reach."
              value={scenario.vaxCoverage}
              min={0}
              max={1}
              step={0.05}
              decimals={2}
              onChange={(vaxCoverage) => onChange({ vaxCoverage })}
            />
            <Slider
              label="Efficacy"
              hint="Proportional reduction in per-contact risk, not an immunity flag."
              value={scenario.vaxEfficacy}
              min={0}
              max={1}
              step={0.05}
              decimals={2}
              onChange={(vaxEfficacy) => onChange({ vaxEfficacy })}
            />
          </>
        )}
      </section>

      <section class="section">
        <h2>Layer attenuation</h2>
        <p class="note">
          Multiply a layer's transmission weight — school closure, workplace
          distancing, restrictions on community mixing. 1.00 leaves it untouched.
        </p>
        <AttenuationControl
          label="Household"
          hint="Households are essentially unreachable by policy."
          factor={scenario.attHouseholdFactor}
          startTick={scenario.attHouseholdStartTick}
          onFactor={(attHouseholdFactor) => onChange({ attHouseholdFactor })}
          onStart={(attHouseholdStartTick) => onChange({ attHouseholdStartTick })}
        />
        <AttenuationControl
          label="Workplace / school"
          factor={scenario.attWorkplaceFactor}
          startTick={scenario.attWorkplaceStartTick}
          onFactor={(attWorkplaceFactor) => onChange({ attWorkplaceFactor })}
          onStart={(attWorkplaceStartTick) => onChange({ attWorkplaceStartTick })}
        />
        <AttenuationControl
          label="Community"
          factor={scenario.attCommunityFactor}
          startTick={scenario.attCommunityStartTick}
          onFactor={(attCommunityFactor) => onChange({ attCommunityFactor })}
          onStart={(attCommunityStartTick) => onChange({ attCommunityStartTick })}
        />
      </section>

      <section class="section">
        <h2>Symptomatic isolation</h2>
        <Toggle
          label="Enabled"
          checked={scenario.isoEnabled}
          onChange={(v) => onChange({ isoEnabled: v })}
        />
        {scenario.isoEnabled && (
          <>
            <DaySlider
              label="Start day"
              ticks={scenario.isoStartTick}
              max={120}
              onChange={(isoStartTick) => onChange({ isoStartTick })}
            />
            <Slider
              label="Detection probability"
              hint="Only symptomatic cases can be detected at all."
              value={scenario.isoDetectionProbability}
              min={0}
              max={1}
              step={0.05}
              decimals={2}
              onChange={(isoDetectionProbability) => onChange({ isoDetectionProbability })}
            />
            <DaySlider
              label="Delay from symptoms"
              hint="The parameter that matters most. Try moving it by half a day."
              ticks={scenario.isoDelayTicks}
              max={28}
              onChange={(isoDelayTicks) => onChange({ isoDelayTicks })}
            />
            <Slider
              label="Residual household spread"
              hint="1.00 means isolating at home does not protect your household."
              value={scenario.isoResidualHousehold}
              min={0}
              max={1}
              step={0.05}
              decimals={2}
              onChange={(isoResidualHousehold) => onChange({ isoResidualHousehold })}
            />
            <Slider
              label="Residual outside spread"
              value={scenario.isoResidualWorkplace}
              min={0}
              max={1}
              step={0.05}
              decimals={2}
              onChange={(v) =>
                onChange({ isoResidualWorkplace: v, isoResidualCommunity: v })
              }
            />
          </>
        )}
      </section>

      <section class="section">
        <h2>Contact tracing</h2>
        <Toggle
          label="Enabled"
          checked={scenario.traceEnabled}
          onChange={(v) => onChange({ traceEnabled: v })}
        />
        {scenario.traceEnabled && !detectionActive && (
          <p class="note note--warn">
            Tracing follows detected cases. Enable symptomatic isolation, or
            there is nothing to trace from.
          </p>
        )}
        {scenario.traceEnabled && (
          <>
            <DaySlider
              label="Start day"
              ticks={scenario.traceStartTick}
              max={120}
              onChange={(traceStartTick) => onChange({ traceStartTick })}
            />
            <Slider
              label="Tracing probability"
              value={scenario.traceProbability}
              min={0}
              max={1}
              step={0.05}
              decimals={2}
              onChange={(traceProbability) => onChange({ traceProbability })}
            />
            <DaySlider
              label="Delay from detection"
              ticks={scenario.traceDelayTicks}
              max={28}
              onChange={(traceDelayTicks) => onChange({ traceDelayTicks })}
            />
            <p class="note">
              Recall by layer. The asymmetry is why tracing underperforms: you
              know who you live with, and you do not know who stood near you on a
              train.
            </p>
            <Slider
              label="Household recall"
              value={scenario.traceRecallHousehold}
              min={0}
              max={1}
              step={0.05}
              decimals={2}
              onChange={(traceRecallHousehold) => onChange({ traceRecallHousehold })}
            />
            <Slider
              label="Workplace recall"
              value={scenario.traceRecallWorkplace}
              min={0}
              max={1}
              step={0.05}
              decimals={2}
              onChange={(traceRecallWorkplace) => onChange({ traceRecallWorkplace })}
            />
            <Slider
              label="Community recall"
              value={scenario.traceRecallCommunity}
              min={0}
              max={1}
              step={0.01}
              decimals={2}
              onChange={(traceRecallCommunity) => onChange({ traceRecallCommunity })}
            />
          </>
        )}
      </section>
    </div>
  );
}

/**
 * A slider expressed in days but stored in ticks.
 *
 * The model runs at six-hour resolution because isolation delays need it, but
 * nobody thinks in ticks.
 */
function DaySlider({
  label,
  hint,
  ticks,
  max,
  onChange,
}: {
  label: string;
  hint?: string;
  ticks: number;
  max: number;
  onChange: (ticks: number) => void;
}) {
  return (
    <Slider
      label={`${label} (days)`}
      hint={hint}
      value={ticks / TICKS_PER_DAY}
      min={0}
      max={max / TICKS_PER_DAY}
      step={0.25}
      decimals={2}
      onChange={(days) => onChange(Math.round(days * TICKS_PER_DAY))}
    />
  );
}

function AttenuationControl({
  label,
  hint,
  factor,
  startTick,
  onFactor,
  onStart,
}: {
  label: string;
  hint?: string;
  factor: number;
  startTick: number;
  onFactor: (value: number) => void;
  onStart: (ticks: number) => void;
}) {
  return (
    <div class="subgroup">
      <Slider
        label={label}
        hint={hint}
        value={factor}
        min={0}
        max={1}
        step={0.05}
        decimals={2}
        onChange={onFactor}
      />
      {factor < 1 && (
        <DaySlider label="  start day" ticks={startTick} max={120} onChange={onStart} />
      )}
    </div>
  );
}

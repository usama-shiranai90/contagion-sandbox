import { STATE_CSS } from '../render/palette';
import type { EngineStats } from '../sim/engine';
import { AGE_BAND_LABELS, type Scenario } from '../sim/scenario';

interface Props {
  stats: EngineStats | null;
  scenario: Scenario;
}

/**
 * Severe outcomes: hospital occupancy against capacity, deaths, and the age
 * gradient behind both.
 *
 * Separated from the infection readouts because the point of modelling
 * capacity at all is that these two things come apart. Two runs can infect the
 * same number of people and kill very different numbers of them, and putting
 * the death toll in the same list as the case count invites reading one as a
 * fixed multiple of the other.
 */
export function OutcomesPanel({ stats, scenario }: Props) {
  if (!scenario.healthcareEnabled) {
    return (
      <section class="section">
        <h2>Severe outcomes</h2>
        <p class="note">
          Severe disease, hospitalisation and death are switched off. Enable them
          under <strong>Healthcare</strong> to see what the infection curve alone
          does not show: whether severe cases arrived faster than they could be
          treated.
        </p>
      </section>
    );
  }

  if (!stats) return null;

  const occupancy = stats.bedCapacity > 0 ? stats.hospitalised / stats.bedCapacity : 0;
  const peakOccupancy = stats.bedCapacity > 0 ? stats.peakHospitalised / stats.bedCapacity : 0;
  const overflowShare = stats.dead > 0 ? stats.overflowDeaths / stats.dead : 0;

  return (
    <section class="section">
      <h2>Severe outcomes</h2>

      <div class="capacity">
        <div class="capacity__label">
          <span>Hospital occupancy</span>
          <output>
            {stats.hospitalised.toLocaleString()} / {stats.bedCapacity.toLocaleString()}
          </output>
        </div>
        <div class="capacity__track">
          <div
            class={occupancy > 1 ? 'capacity__fill capacity__fill--over' : 'capacity__fill'}
            style={{ width: `${Math.min(occupancy, 1) * 100}%` }}
          />
          {/* Peak marker: occupancy falls back down, and the moment that
              mattered is the one that already happened. */}
          <div
            class="capacity__peak"
            style={{ left: `${Math.min(peakOccupancy, 1) * 100}%` }}
            title={`Peak ${stats.peakHospitalised.toLocaleString()}`}
          />
        </div>
        {peakOccupancy > 1 && (
          <p class="note note--warn">
            Capacity was exceeded — peak demand reached{' '}
            {(peakOccupancy * 100).toFixed(0)}% of beds.
          </p>
        )}
      </div>

      <dl class="readouts">
        <Row label="Deaths" value={stats.dead.toLocaleString()} />
        <Row
          label="Deaths without a bed"
          value={stats.overflowDeaths.toLocaleString()}
          hint={
            stats.dead > 0
              ? `${(overflowShare * 100).toFixed(0)}% of all deaths`
              : undefined
          }
        />
        <Row label="Peak occupancy" value={stats.peakHospitalised.toLocaleString()} />
      </dl>

      {scenario.ageEnabled && <AgeBreakdown stats={stats} />}
    </section>
  );
}

/**
 * Infection and death counts by age band.
 *
 * Shows the case-fatality gradient directly, because the aggregate death toll
 * hides it entirely: the same number of deaths means something very different
 * depending on which bands they came from.
 */
function AgeBreakdown({ stats }: { stats: EngineStats }) {
  const infections = Array.from(stats.infectionsByAge);
  const deaths = Array.from(stats.deathsByAge);
  const maxInfections = Math.max(...infections, 1);

  return (
    <>
      <h2 class="section__subhead">By age</h2>
      <ul class="agebars">
        {AGE_BAND_LABELS.map((label, i) => {
          const infected = infections[i] ?? 0;
          const died = deaths[i] ?? 0;
          const rate = infected > 0 ? died / infected : 0;
          return (
            <li key={label}>
              <span class="agebars__label">{label}</span>
              <span class="agebars__track">
                <span
                  class="agebars__infected"
                  style={{
                    width: `${(infected / maxInfections) * 100}%`,
                    background: STATE_CSS[5],
                  }}
                />
                <span
                  class="agebars__died"
                  style={{
                    width: `${(died / maxInfections) * 100}%`,
                    background: STATE_CSS[7],
                  }}
                />
              </span>
              <span class="agebars__value" title="infection fatality ratio in this band">
                {infected > 0 ? `${(rate * 100).toFixed(1)}%` : '—'}
              </span>
            </li>
          );
        })}
      </ul>
      <p class="note">
        Bar length is infections; the darker segment is deaths. The percentage is
        the share of that band's infections that ended in death — a synthetic
        ramp, not any real pathogen's.
      </p>
    </>
  );
}

function Row({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div class="readout-row">
      <dt>{label}</dt>
      <dd>
        {value}
        {hint && <span class="readout-row__hint">{hint}</span>}
      </dd>
    </div>
  );
}

import { useEffect, useState } from 'preact/hooks';
import {
  distributionToWeights,
  fetchAgePyramids,
  fetchHouseholdDistributions,
  type CountryAgePyramid,
  type CountryHouseholdDistribution,
} from '../data/eurostat';
import { AGE_BAND_LABELS, DEFAULT_SCENARIO, type Scenario } from '../sim/scenario';

interface Props {
  scenario: Scenario;
  onChange: (patch: Partial<Scenario>) => void;
}

const SIZE_LABELS = ['1', '2', '3', '4', '5', '6+'];

/**
 * Compares the simulator's synthetic household-size distribution against a
 * real country's, and optionally feeds the real one into the running scenario.
 *
 * This is the project's one deliberate real-data integration — see the
 * extended reasoning in `src/data/eurostat.ts`. It is opt-in, off by default,
 * and touches only household *structure*; it does not calibrate the disease
 * itself to anything real, and the epidemic parameters, R0, and the
 * "not a forecast" disclaimer are unaffected by anything on this panel.
 */
export function RealDataPanel({ scenario, onChange }: Props) {
  const [countries, setCountries] = useState<CountryHouseholdDistribution[] | null>(null);
  const [selectedCode, setSelectedCode] = useState<string | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetchHouseholdDistributions()
      .then((list) => {
        if (cancelled) return;
        setCountries(list);
        setSelectedCode((current) => current ?? list[0]?.code ?? null);
      })
      .catch(() => {
        if (!cancelled) setError(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const selected = countries?.find((c) => c.code === selectedCode) ?? null;
  const usingFallback = countries?.some((c) => c.name.includes('offline snapshot')) ?? false;

  const syntheticPercent = normaliseToPercent(scenario.householdSizeWeights);
  const isSynthetic = scenario.householdSizeWeights.every(
    (w, i) => w === DEFAULT_SCENARIO.householdSizeWeights[i],
  );

  return (
    <section class="section">
      <h2>Compare against real data</h2>
      <p class="note">
        The simulator's household-size distribution is synthetic by default — not
        fitted to any real place. This panel compares it against a real country's
        actual household-size distribution (
        <a
          href="https://ec.europa.eu/eurostat/databrowser/view/ilc_lvph03"
          target="_blank"
          rel="noreferrer"
        >
          Eurostat, dataset ilc_lvph03
        </a>
        ) and can optionally load it into the running scenario. This changes only
        household <em>structure</em> — the disease itself stays exactly as
        synthetic and uncalibrated as ever.
      </p>

      {error && (
        <p class="note note--warn">
          Could not reach Eurostat's API. Check your connection — this panel
          needs one, unlike the rest of the app.
        </p>
      )}

      {!error && !countries && <p class="note">Loading real household-size data…</p>}

      {countries && (
        <>
          <label class="field">
            <span class="field__label">Country</span>
            <select
              value={selectedCode ?? ''}
              onChange={(e) => setSelectedCode((e.target as HTMLSelectElement).value)}
            >
              {countries.map((c) => (
                <option key={c.code} value={c.code}>
                  {c.name}
                </option>
              ))}
            </select>
          </label>
          {usingFallback && (
            <p class="note note--warn">
              Live fetch failed — showing a bundled snapshot instead, clearly
              labelled below. Not kept in sync with Eurostat's revisions.
            </p>
          )}

          {selected && (
            <>
              <div class="compare-chart" role="img" aria-label="Household size comparison">
                {SIZE_LABELS.map((label, i) => {
                  const synthetic = syntheticPercent[i] ?? 0;
                  const real = selected.distribution[i] ?? 0;
                  return (
                    <div key={label} class="compare-chart__group">
                      <div class="compare-chart__bars">
                        <div
                          class="compare-chart__bar compare-chart__bar--synthetic"
                          style={{ height: `${synthetic}%` }}
                          title={`Synthetic: ${synthetic.toFixed(1)}%`}
                        />
                        <div
                          class="compare-chart__bar compare-chart__bar--real"
                          style={{ height: `${real}%` }}
                          title={`${selected.name}: ${real.toFixed(1)}%`}
                        />
                      </div>
                      <span class="compare-chart__tick">{label}</span>
                    </div>
                  );
                })}
              </div>
              <div class="compare-chart__legend">
                <span>
                  <i class="compare-chart__swatch compare-chart__swatch--synthetic" />
                  Synthetic (this app's default)
                </span>
                <span>
                  <i class="compare-chart__swatch compare-chart__swatch--real" />
                  {selected.name}
                </span>
              </div>

              <div class="transport">
                <button
                  class="button button--primary"
                  disabled={arraysApproxEqual(
                    scenario.householdSizeWeights,
                    distributionToWeights(selected.distribution),
                  )}
                  onClick={() =>
                    onChange({ householdSizeWeights: distributionToWeights(selected.distribution) })
                  }
                >
                  Use {selected.name}'s distribution
                </button>
                {!isSynthetic && (
                  <button
                    class="button"
                    onClick={() => onChange({ householdSizeWeights: [...DEFAULT_SCENARIO.householdSizeWeights] })}
                  >
                    Reset to synthetic
                  </button>
                )}
              </div>
            </>
          )}
        </>
      )}

      <AgePyramidComparison scenario={scenario} onChange={onChange} />
    </section>
  );
}

/**
 * Real population pyramids, from the same source and under the same caveats as
 * the household distribution above.
 *
 * Only offered when age structure is enabled, because loading a pyramid into a
 * model that does not use ages would change nothing and imply otherwise.
 */
function AgePyramidComparison({ scenario, onChange }: Props) {
  const [countries, setCountries] = useState<CountryAgePyramid[] | null>(null);
  const [selectedCode, setSelectedCode] = useState<string | null>(null);

  useEffect(() => {
    if (!scenario.ageEnabled) return;
    let cancelled = false;
    fetchAgePyramids().then((list) => {
      if (cancelled) return;
      setCountries(list);
      setSelectedCode((current) => current ?? list[0]?.code ?? null);
    });
    return () => {
      cancelled = true;
    };
  }, [scenario.ageEnabled]);

  if (!scenario.ageEnabled) {
    return (
      <>
        <h2 class="section__subhead">Population pyramid</h2>
        <p class="note">
          Enable age structure under <strong>People</strong> to compare the
          synthetic pyramid against a real country's.
        </p>
      </>
    );
  }

  const selected = countries?.find((c) => c.code === selectedCode) ?? null;
  const syntheticTotal = scenario.ageBandWeights.reduce((a, b) => a + b, 0) || 1;

  return (
    <>
      <h2 class="section__subhead">Population pyramid</h2>
      {!countries && <p class="note">Loading real population data…</p>}
      {countries && (
        <>
          <label class="field">
            <span class="field__label">Country</span>
            <select
              value={selectedCode ?? ''}
              onChange={(e) => setSelectedCode((e.target as HTMLSelectElement).value)}
            >
              {countries.map((c) => (
                <option key={c.code} value={c.code}>
                  {c.name}
                </option>
              ))}
            </select>
          </label>

          {selected && (
            <>
              <ul class="agebars">
                {AGE_BAND_LABELS.map((label, i) => {
                  const synthetic = (scenario.ageBandWeights[i] ?? 0) / syntheticTotal;
                  const real = selected.weights[i] ?? 0;
                  const scale = 1 / Math.max(...selected.weights, ...scenario.ageBandWeights, 0.01);
                  return (
                    <li key={label}>
                      <span class="agebars__label">{label}</span>
                      <span class="agebars__track">
                        <span
                          class="agebars__infected"
                          style={{
                            width: `${synthetic * scale * 100}%`,
                            background: 'var(--muted)',
                          }}
                        />
                        <span
                          class="agebars__died"
                          style={{ width: `${real * scale * 100}%`, background: 'var(--accent)' }}
                        />
                      </span>
                      <span class="agebars__value">{(real * 100).toFixed(1)}%</span>
                    </li>
                  );
                })}
              </ul>
              <div class="compare-chart__legend">
                <span>
                  <i class="compare-chart__swatch compare-chart__swatch--synthetic" />
                  Synthetic
                </span>
                <span>
                  <i class="compare-chart__swatch compare-chart__swatch--real" />
                  {selected.name}
                </span>
              </div>
              <div class="transport">
                <button
                  class="button button--primary"
                  onClick={() =>
                    onChange({
                      ageBandWeights: [...selected.weights] as Scenario['ageBandWeights'],
                    })
                  }
                >
                  Use {selected.name}'s pyramid
                </button>
                <button
                  class="button"
                  onClick={() =>
                    onChange({ ageBandWeights: [...DEFAULT_SCENARIO.ageBandWeights] })
                  }
                >
                  Reset
                </button>
              </div>
            </>
          )}
        </>
      )}
    </>
  );
}

function normaliseToPercent(weights: readonly number[]): number[] {
  const total = weights.reduce((a, b) => a + b, 0);
  if (total <= 0) return weights.map(() => 0);
  return weights.map((w) => (w / total) * 100);
}

/** Compares two weight arrays to the precision the permalink codec preserves. */
function arraysApproxEqual(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((v, i) => Math.abs(v - (b[i] ?? 0)) < 1e-4);
}

import { STATE_CSS } from '../render/palette';

export interface SecondaryCaseSummary {
  /** Completed cases the distribution was measured over. */
  count: number;
  mean: number;
  variance: number;
  /** Negative-binomial dispersion, or null if the sample is not overdispersed. */
  dispersion: number | null;
  /** Share of cases that infected nobody. */
  zeroShare: number;
  /** Share of onward infections caused by the most infectious 10% of cases. */
  topDecileShare: number;
  /** Counts per bin: index 0..max, plus a final overflow bin. */
  histogram: number[];
}

/**
 * The secondary-case distribution.
 *
 * The most viscerally surprising output the tool produces, and the reason it is
 * given a panel rather than a line in a table: the shape is the argument. Two
 * populations can share a reproduction number and have completely different
 * distributions behind it, and the mean alone hides that entirely.
 */
export function SecondaryCases({ summary }: { summary: SecondaryCaseSummary | null }) {
  if (!summary || summary.count < 50) {
    return (
      <section class="section">
        <h2>Secondary cases</h2>
        <p class="note">
          Run the epidemic for a while. This fills in once enough cases have
          finished being infectious to measure — only a completed case has a
          final count.
        </p>
      </section>
    );
  }

  const { histogram, count, mean, variance, dispersion, zeroShare, topDecileShare } = summary;
  const peak = Math.max(...histogram, 1);
  const maxBin = histogram.length - 1;

  return (
    <section class="section">
      <h2>Secondary cases</h2>
      <p class="note">
        How many people each case went on to infect, over {count.toLocaleString()}{' '}
        completed cases.
      </p>

      <div class="histogram" role="img" aria-label="Distribution of secondary cases per infection">
        {histogram.map((value, bin) => (
          <div key={bin} class="histogram__col">
            <div
              class="histogram__bar"
              style={{
                height: `${(value / peak) * 100}%`,
                background: bin === 0 ? '#484f58' : STATE_CSS[3],
              }}
              title={`${bin === maxBin ? `${maxBin}+` : bin}: ${value.toLocaleString()} cases`}
            />
            <span class="histogram__tick">{bin === maxBin ? `${maxBin}+` : bin}</span>
          </div>
        ))}
      </div>

      <dl class="readouts">
        <Row label="Mean" value={mean.toFixed(2)} />
        <Row
          label="Variance"
          value={variance.toFixed(2)}
          hint={variance > mean * 3 ? 'far above the mean — heavy tail' : undefined}
        />
        <Row
          label="Dispersion k"
          value={dispersion === null ? 'not overdispersed' : dispersion.toFixed(3)}
          hint={
            dispersion !== null && dispersion < 1
              ? 'below 1 — superspreading'
              : 'large k means Poisson-like'
          }
        />
        <Row label="Infected nobody" value={`${(zeroShare * 100).toFixed(0)}%`} />
        <Row
          label="Caused by top 10%"
          value={`${(topDecileShare * 100).toFixed(0)}%`}
          hint="share of all onward infections"
        />
      </dl>

      <p class="note">
        Every agent in a compartment is equally infectious in this model. Any skew
        you see comes from the contact network, not from a superspreader trait.
      </p>
    </section>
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

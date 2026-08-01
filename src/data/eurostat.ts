/**
 * Real household-size distributions, from Eurostat's open statistics API.
 *
 * This is the one place in the app that touches a real dataset. It exists
 * purely as a **comparison**: the simulator's own household-size distribution
 * stays synthetic and unfitted by default (see `DEFAULT_SCENARIO` in
 * `scenario.ts`), and nothing here feeds a real disease parameter — it is
 * population *structure* (how big households are), not epidemiology. Applying
 * a real distribution does not make a run "calibrated"; the disease dynamics
 * are exactly as synthetic as ever. See the note rendered in `RealDataPanel`.
 *
 * ## Why Eurostat, and why this one dataset
 *
 * `ilc_lvph03`, "Distribution of households by household size," is public,
 * requires no API key, and returns clean JSON-stat with percentages for
 * households of 1, 2, 3, 4, 5, and 6-or-more people — exactly the six buckets
 * `HouseholdParams::size_weights` already uses. It was verified interactively
 * against the live endpoint before being wired in here (real country codes,
 * real 2022 figures, summing to 100% per country), rather than assumed from
 * memory or guessed at.
 *
 * ## Why this is a live fetch, not a bundled static file
 *
 * The project is otherwise "no backend, static hosting only," and this stays
 * within that: there is still no server *of this project's own* — the browser
 * makes one client-side, unauthenticated GET straight to Eurostat, same as it
 * would to any other public resource, and the page keeps working with zero
 * network dependency if the user never opens this panel. A small hardcoded
 * fallback list covers the case where the request fails (offline, CORS policy
 * changes, dataset moved) so the feature degrades rather than breaking, but the
 * fallback is clearly labelled as such rather than presented as live data.
 */

export interface CountryHouseholdDistribution {
  code: string;
  name: string;
  /** Percent of households with 1, 2, 3, 4, 5, 6+ people. Sums to ~100. */
  distribution: [number, number, number, number, number, number];
}

const EUROSTAT_URL =
  'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/ilc_lvph03' +
  '?format=JSON&lang=EN&unit=PC';

/** JSON-stat category order for the six size buckets in this dataset. */
const SIZE_CODES = ['1', '2', '3', '4', '5', 'GE6'] as const;

/** Aggregate geo codes to exclude — these are unions of countries, not one. */
const AGGREGATE_PREFIX = /^(EU|EA)/;

interface JsonStatResponse {
  dimension: {
    geo: { category: { index: Record<string, number>; label: Record<string, string> } };
    n_person: { category: { index: Record<string, number> } };
  };
  size: number[];
  value: Record<number, number>;
}

/**
 * A small snapshot captured 2026-08, used only if the live request fails.
 *
 * Not a substitute for the live data — it is not kept in sync with Eurostat's
 * revisions — but it means "Compare against real data" still demonstrates
 * something on a flaky connection instead of just failing.
 */
const FALLBACK: CountryHouseholdDistribution[] = [
  { code: 'DE', name: 'Germany (offline snapshot)', distribution: [41.1, 33.6, 11.9, 9.6, 2.8, 1.0] },
  { code: 'FR', name: 'France (offline snapshot)', distribution: [38.4, 31.3, 12.8, 11.9, 4.0, 1.5] },
  { code: 'IT', name: 'Italy (offline snapshot)', distribution: [33.2, 27.5, 19.8, 14.0, 4.1, 1.4] },
  { code: 'SE', name: 'Sweden (offline snapshot)', distribution: [40.0, 33.0, 12.5, 10.0, 3.3, 1.2] },
];

let cache: Promise<CountryHouseholdDistribution[]> | null = null;

/**
 * Fetches every available country's household-size distribution in one
 * request, or returns the bundled fallback if the request fails.
 *
 * Cached for the life of the page: the data does not change while the tab is
 * open, and re-fetching on every panel visit would just be traffic to a public
 * API that did nothing to deserve it.
 */
export function fetchHouseholdDistributions(): Promise<CountryHouseholdDistribution[]> {
  cache ??= load();
  return cache;
}

async function load(): Promise<CountryHouseholdDistribution[]> {
  try {
    const response = await fetch(`${EUROSTAT_URL}&time=2022`);
    if (!response.ok) throw new Error(`Eurostat responded ${response.status}`);
    const data = (await response.json()) as JsonStatResponse;
    return parse(data);
  } catch {
    // Offline, CORS changed, dataset moved — any of these means "degrade to
    // the fallback," not "break the panel."
    return FALLBACK;
  }
}

/**
 * Unpacks a JSON-stat response for this dataset into per-country
 * distributions.
 *
 * JSON-stat flattens an N-dimensional table into one `value` object keyed by a
 * single computed index. With `unit` and `time` both fixed to one value by the
 * query (so their dimension size is 1), the flat index collapses to
 * `n_person_position * geo_size + geo_position` — worked out and checked
 * against the live endpoint's actual response shape, not assumed from the
 * JSON-stat spec alone.
 */
function parse(data: JsonStatResponse): CountryHouseholdDistribution[] {
  const geoIndex = data.dimension.geo.category.index;
  const geoLabel = data.dimension.geo.category.label;
  const nPersonIndex = data.dimension.n_person.category.index;
  const geoSize = data.size[3] ?? Object.keys(geoIndex).length;

  const out: CountryHouseholdDistribution[] = [];
  for (const [code, geoPos] of Object.entries(geoIndex)) {
    if (AGGREGATE_PREFIX.test(code)) continue;

    const distribution = SIZE_CODES.map((sizeCode) => {
      const nPersonPos = nPersonIndex[sizeCode];
      if (nPersonPos === undefined) return undefined;
      return data.value[nPersonPos * geoSize + geoPos];
    });

    if (distribution.every((v): v is number => typeof v === 'number')) {
      out.push({
        code,
        name: geoLabel[code] ?? code,
        distribution: distribution as CountryHouseholdDistribution['distribution'],
      });
    }
  }

  out.sort((a, b) => a.name.localeCompare(b.name));
  return out.length > 0 ? out : FALLBACK;
}

// ---------------------------------------------------------------------------
// Population by age — dataset demo_pjangroup
// ---------------------------------------------------------------------------

/**
 * The five-year Eurostat bands that tile each simulator band, in band order.
 *
 * This mapping is exact rather than approximate, which is why the simulator's
 * band boundaries were chosen as they were: summing these groups reproduces a
 * country's published total population exactly, verified against the live
 * endpoint before this was wired in.
 *
 * The dataset also publishes overlapping aggregates — `TOTAL`, `Y_GE75`,
 * `Y_GE80` — which must be excluded or the population would be counted more
 * than once. Only the disjoint groups below are read.
 */
const AGE_GROUPS: readonly (readonly string[])[] = [
  ['Y_LT5'],
  ['Y5-9', 'Y10-14'],
  ['Y15-19', 'Y20-24'],
  ['Y25-29', 'Y30-34', 'Y35-39', 'Y40-44'],
  ['Y45-49', 'Y50-54', 'Y55-59', 'Y60-64'],
  ['Y65-69', 'Y70-74'],
  ['Y75-79', 'Y80-84'],
  ['Y_GE85'],
];

const AGE_URL =
  'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/demo_pjangroup' +
  '?format=JSON&lang=EN&sex=T&unit=NR';

export interface CountryAgePyramid {
  code: string;
  name: string;
  /** Share of population in each simulator band. Sums to 1. */
  weights: number[];
}

interface AgeJsonStat {
  dimension: {
    geo: { category: { index: Record<string, number>; label: Record<string, string> } };
    age: { category: { index: Record<string, number> } };
  };
  size: number[];
  value: Record<number, number>;
}

const AGE_FALLBACK: CountryAgePyramid[] = [
  {
    code: 'DE',
    name: 'Germany (offline snapshot)',
    weights: [0.047, 0.093, 0.099, 0.253, 0.276, 0.113, 0.077, 0.032],
  },
];

let ageCache: Promise<CountryAgePyramid[]> | null = null;

/** Fetches real population pyramids, or the bundled fallback on failure. */
export function fetchAgePyramids(): Promise<CountryAgePyramid[]> {
  ageCache ??= loadAges();
  return ageCache;
}

async function loadAges(): Promise<CountryAgePyramid[]> {
  try {
    const response = await fetch(`${AGE_URL}&time=2023`);
    if (!response.ok) throw new Error(`Eurostat responded ${response.status}`);
    return parseAges((await response.json()) as AgeJsonStat);
  } catch {
    return AGE_FALLBACK;
  }
}

function parseAges(data: AgeJsonStat): CountryAgePyramid[] {
  const geoIndex = data.dimension.geo.category.index;
  const geoLabel = data.dimension.geo.category.label;
  const ageIndex = data.dimension.age.category.index;
  // Dimension order is [freq, unit, sex, age, geo, time]; the query pins every
  // dimension except age and geo to a single value, so the flat index reduces
  // to `agePos * geoSize + geoPos`.
  const geoSize = data.size[4] ?? Object.keys(geoIndex).length;

  const out: CountryAgePyramid[] = [];
  for (const [code, geoPos] of Object.entries(geoIndex)) {
    if (AGGREGATE_PREFIX.test(code)) continue;

    const counts = AGE_GROUPS.map((group) =>
      group.reduce<number | undefined>((sum, groupCode) => {
        if (sum === undefined) return undefined;
        const agePos = ageIndex[groupCode];
        if (agePos === undefined) return undefined;
        const value = data.value[agePos * geoSize + geoPos];
        return value === undefined ? undefined : sum + value;
      }, 0),
    );

    if (!counts.every((c): c is number => typeof c === 'number')) continue;
    const total = counts.reduce((a, b) => a + b, 0);
    if (total <= 0) continue;

    out.push({
      code,
      name: geoLabel[code] ?? code,
      weights: counts.map((c) => c / total),
    });
  }

  out.sort((a, b) => a.name.localeCompare(b.name));
  return out.length > 0 ? out : AGE_FALLBACK;
}

/** Normalises a percentage distribution to the weights the core expects. */
export function distributionToWeights(
  distribution: readonly [number, number, number, number, number, number],
): [number, number, number, number, number, number] {
  const total = distribution.reduce((a, b) => a + b, 0);
  if (total <= 0) return [0.32, 0.32, 0.16, 0.13, 0.05, 0.02];
  return distribution.map((v) => v / total) as [number, number, number, number, number, number];
}

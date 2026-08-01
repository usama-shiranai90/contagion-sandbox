import { AGE_BAND_COUNT } from './constants';
import { DEFAULT_SCENARIO, Topology, VaccinationStrategy, type Scenario } from './scenario';

/**
 * Encodes a scenario into the URL hash, and back.
 *
 * ## Why not JSON plus base64
 *
 * Two reasons. A base64 blob is opaque — you cannot tell two shared links apart,
 * spot a typo, or hand-edit one — and it encodes every field whether or not it
 * differs from the default, so a link that changes one slider is as long as a
 * link that changes forty.
 *
 * This codec writes `key=value` pairs and **omits anything equal to the
 * default**, so the common case (a preset plus a tweak or two) produces a short,
 * readable, diffable hash. A version tag leads, so a future change to the
 * parameter set can migrate old links rather than silently misreading them.
 *
 * ## Robustness
 *
 * Decoding never throws. Unknown keys are ignored, malformed values fall back to
 * the default, and numbers are clamped to their declared range. A link is
 * untrusted input that arrives from anywhere, and the correct response to a
 * corrupt one is a working page with sensible parameters rather than a blank
 * screen.
 */

const VERSION = 'v1';

type FieldKind =
  | { kind: 'number'; min: number; max: number; precision?: number }
  | { kind: 'int'; min: number; max: number }
  | { kind: 'bool' }
  | { kind: 'enum'; values: number[] };

interface FieldSpec {
  /** Short key used in the hash. Must be stable across releases. */
  key: string;
  kind: FieldKind;
}

/**
 * Every scenario field, with its wire key.
 *
 * Keys are deliberately terse but not cryptic. Changing one breaks existing
 * links, which is what `VERSION` exists to manage.
 */
/**
 * `householdSizeWeights` is an array, not a scalar, so it cannot live in
 * `FIELDS` alongside everything else — [`FieldKind`] has no array variant, and
 * giving it one for a single six-element field would complicate every other
 * entry to serve one case. It gets its own small encode/decode block instead,
 * keyed `hw1`..`hw6`, each omitted from the hash when equal to its default like
 * every other field.
 */
const HOUSEHOLD_WEIGHT_KEYS = ['hw1', 'hw2', 'hw3', 'hw4', 'hw5', 'hw6'] as const;

/**
 * Scenario fields that are per-band arrays rather than scalars.
 *
 * Same reasoning as the household weights above, generalised: each gets a key
 * prefix, and band `i` is encoded as `prefix{i+1}`, omitted when it equals its
 * default. Five array fields across fourteen bands would otherwise have meant
 * thirty-eight more entries in `FIELDS`.
 */
const BAND_ARRAY_FIELDS = [
  { field: 'ageBandWeights', prefix: 'aw' },
  { field: 'ageSusceptibility', prefix: 'asu' },
  { field: 'ageSeverity', prefix: 'asv' },
  { field: 'ageFatality', prefix: 'afa' },
] as const satisfies readonly { field: keyof Scenario; prefix: string }[];

type ArrayScenarioKey = 'householdSizeWeights' | (typeof BAND_ARRAY_FIELDS)[number]['field'];

const FIELDS: Record<Exclude<keyof Scenario, ArrayScenarioKey>, FieldSpec> = {
  agents: { key: 'n', kind: { kind: 'int', min: 100, max: 1_000_000 } },
  seed: { key: 'seed', kind: { kind: 'int', min: 0, max: 2 ** 40 } },

  topology: {
    key: 'topo',
    kind: { kind: 'enum', values: [0, 1, 2, 3] satisfies Topology[] },
  },
  communityMeanDegree: { key: 'k', kind: { kind: 'number', min: 0, max: 200 } },
  communityRewire: { key: 'ws', kind: { kind: 'number', min: 0, max: 1 } },
  communityAttachment: { key: 'ba', kind: { kind: 'int', min: 1, max: 50 } },
  communityExponent: { key: 'gam', kind: { kind: 'number', min: 1.5, max: 6 } },
  communityMinDegree: { key: 'kmin', kind: { kind: 'int', min: 1, max: 1000 } },
  communityMaxDegree: { key: 'kmax', kind: { kind: 'int', min: 1, max: 100_000 } },
  enableHousehold: { key: 'hh', kind: { kind: 'bool' } },
  enableWorkplace: { key: 'wp', kind: { kind: 'bool' } },
  workplaceParticipation: { key: 'wpp', kind: { kind: 'number', min: 0, max: 1 } },
  workplaceMinSize: { key: 'wpmin', kind: { kind: 'int', min: 2, max: 10_000 } },
  workplaceMaxSize: { key: 'wpmax', kind: { kind: 'int', min: 2, max: 10_000 } },
  workplaceContacts: { key: 'wpk', kind: { kind: 'int', min: 0, max: 500 } },
  workplaceRewire: { key: 'wpws', kind: { kind: 'number', min: 0, max: 1 } },

  beta: { key: 'b', kind: { kind: 'number', min: 0, max: 10, precision: 6 } },
  weightHousehold: { key: 'wh', kind: { kind: 'number', min: 0, max: 10 } },
  weightWorkplace: { key: 'ww', kind: { kind: 'number', min: 0, max: 10 } },
  weightCommunity: { key: 'wc', kind: { kind: 'number', min: 0, max: 10 } },
  latentMeanDays: { key: 'lat', kind: { kind: 'number', min: 0.1, max: 60 } },
  latentShape: { key: 'latk', kind: { kind: 'number', min: 0.1, max: 50 } },
  presymptomaticMeanDays: { key: 'pre', kind: { kind: 'number', min: 0.1, max: 60 } },
  presymptomaticShape: { key: 'prek', kind: { kind: 'number', min: 0.1, max: 50 } },
  symptomaticMeanDays: { key: 'sym', kind: { kind: 'number', min: 0.1, max: 60 } },
  symptomaticShape: { key: 'symk', kind: { kind: 'number', min: 0.1, max: 50 } },
  asymptomaticMeanDays: { key: 'asy', kind: { kind: 'number', min: 0.1, max: 60 } },
  asymptomaticShape: { key: 'asyk', kind: { kind: 'number', min: 0.1, max: 50 } },
  pSymptomatic: { key: 'psym', kind: { kind: 'number', min: 0, max: 1 } },
  infPresymptomatic: { key: 'ipre', kind: { kind: 'number', min: 0, max: 10 } },
  infSymptomatic: { key: 'isym', kind: { kind: 'number', min: 0, max: 10 } },
  infAsymptomatic: { key: 'iasy', kind: { kind: 'number', min: 0, max: 10 } },
  initialInfections: { key: 'i0', kind: { kind: 'int', min: 1, max: 100_000 } },

  vaxEnabled: { key: 'vax', kind: { kind: 'bool' } },
  vaxStartTick: { key: 'vaxt', kind: { kind: 'int', min: 0, max: 100_000 } },
  vaxStrategy: {
    key: 'vaxs',
    kind: { kind: 'enum', values: [0, 1, 2] satisfies VaccinationStrategy[] },
  },
  vaxCoverage: { key: 'vaxc', kind: { kind: 'number', min: 0, max: 1 } },
  vaxEfficacy: { key: 'vaxe', kind: { kind: 'number', min: 0, max: 1 } },
  vaxRingDelayTicks: { key: 'vaxr', kind: { kind: 'int', min: 0, max: 500 } },

  attHouseholdFactor: { key: 'ah', kind: { kind: 'number', min: 0, max: 1 } },
  attHouseholdStartTick: { key: 'aht', kind: { kind: 'int', min: 0, max: 100_000 } },
  attWorkplaceFactor: { key: 'aw', kind: { kind: 'number', min: 0, max: 1 } },
  attWorkplaceStartTick: { key: 'awt', kind: { kind: 'int', min: 0, max: 100_000 } },
  attCommunityFactor: { key: 'ac', kind: { kind: 'number', min: 0, max: 1 } },
  attCommunityStartTick: { key: 'act', kind: { kind: 'int', min: 0, max: 100_000 } },

  isoEnabled: { key: 'iso', kind: { kind: 'bool' } },
  isoStartTick: { key: 'isot', kind: { kind: 'int', min: 0, max: 100_000 } },
  isoDetectionProbability: { key: 'isop', kind: { kind: 'number', min: 0, max: 1 } },
  isoDelayTicks: { key: 'isod', kind: { kind: 'int', min: 0, max: 500 } },
  isoDurationTicks: { key: 'isol', kind: { kind: 'int', min: 1, max: 500 } },
  isoResidualHousehold: { key: 'isorh', kind: { kind: 'number', min: 0, max: 1 } },
  isoResidualWorkplace: { key: 'isorw', kind: { kind: 'number', min: 0, max: 1 } },
  isoResidualCommunity: { key: 'isorc', kind: { kind: 'number', min: 0, max: 1 } },

  traceEnabled: { key: 'tr', kind: { kind: 'bool' } },
  traceStartTick: { key: 'trt', kind: { kind: 'int', min: 0, max: 100_000 } },
  traceProbability: { key: 'trp', kind: { kind: 'number', min: 0, max: 1 } },
  traceDelayTicks: { key: 'trd', kind: { kind: 'int', min: 0, max: 500 } },
  traceRecallHousehold: { key: 'trrh', kind: { kind: 'number', min: 0, max: 1 } },
  traceRecallWorkplace: { key: 'trrw', kind: { kind: 'number', min: 0, max: 1 } },
  traceRecallCommunity: { key: 'trrc', kind: { kind: 'number', min: 0, max: 1 } },
  traceQuarantineTicks: { key: 'trq', kind: { kind: 'int', min: 1, max: 500 } },

  ageEnabled: { key: 'age', kind: { kind: 'bool' } },
  healthcareEnabled: { key: 'hc', kind: { kind: 'bool' } },
  bedsPer100k: { key: 'beds', kind: { kind: 'number', min: 0, max: 100_000 } },
  overflowFatalityMultiplier: { key: 'ofm', kind: { kind: 'number', min: 1, max: 20 } },
  severeMeanDays: { key: 'sev', kind: { kind: 'number', min: 0.1, max: 120 } },
  severeShape: { key: 'sevk', kind: { kind: 'number', min: 0.1, max: 50 } },
  waningEnabled: { key: 'wan', kind: { kind: 'bool' } },
  waningMeanDays: { key: 'wand', kind: { kind: 'number', min: 1, max: 3650 } },
  waningShape: { key: 'wank', kind: { kind: 'number', min: 0.1, max: 50 } },
  waningResidualProtection: { key: 'wanr', kind: { kind: 'number', min: 0, max: 1 } },
};

const FIELD_ENTRIES = Object.entries(FIELDS) as [
  Exclude<keyof Scenario, ArrayScenarioKey>,
  FieldSpec,
][];
const BY_KEY = new Map<string, [Exclude<keyof Scenario, ArrayScenarioKey>, FieldSpec]>(
  FIELD_ENTRIES.map(([name, spec]) => [spec.key, [name, spec]]),
);

/** Trims float noise without losing meaningful precision. */
function formatNumber(value: number, precision = 4): string {
  return String(Number(value.toFixed(precision)));
}

/** Serialises a scenario to a hash string, omitting defaults. */
export function encodeScenario(scenario: Scenario): string {
  const parts: string[] = [VERSION];
  for (const [name, spec] of FIELD_ENTRIES) {
    const value = scenario[name];
    if (value === DEFAULT_SCENARIO[name]) continue;

    if (spec.kind.kind === 'bool') {
      parts.push(`${spec.key}=${value ? 1 : 0}`);
    } else if (spec.kind.kind === 'number') {
      parts.push(`${spec.key}=${formatNumber(value as number, spec.kind.precision)}`);
    } else {
      parts.push(`${spec.key}=${value as number}`);
    }
  }

  for (let i = 0; i < HOUSEHOLD_WEIGHT_KEYS.length; i++) {
    const value = scenario.householdSizeWeights[i];
    if (value !== undefined && value !== DEFAULT_SCENARIO.householdSizeWeights[i]) {
      parts.push(`${HOUSEHOLD_WEIGHT_KEYS[i]}=${formatNumber(value)}`);
    }
  }

  for (const { field, prefix } of BAND_ARRAY_FIELDS) {
    const values = scenario[field];
    const defaults = DEFAULT_SCENARIO[field];
    for (let i = 0; i < values.length; i++) {
      const value = values[i];
      if (value !== undefined && value !== defaults[i]) {
        parts.push(`${prefix}${i + 1}=${formatNumber(value, 5)}`);
      }
    }
  }

  return parts.join('&');
}

/**
 * Parses a hash string into a scenario, filling anything absent or invalid from
 * the defaults. Never throws.
 */
export function decodeScenario(hash: string): Scenario {
  // Array fields are cloned, not shared: decoding must never hand back a
  // scenario that aliases the module-level defaults, or the first edit would
  // rewrite the defaults for every subsequent decode.
  const scenario: Scenario = {
    ...DEFAULT_SCENARIO,
    householdSizeWeights: [...DEFAULT_SCENARIO.householdSizeWeights],
    ageBandWeights: [...DEFAULT_SCENARIO.ageBandWeights],
    ageSusceptibility: [...DEFAULT_SCENARIO.ageSusceptibility],
    ageSeverity: [...DEFAULT_SCENARIO.ageSeverity],
    ageFatality: [...DEFAULT_SCENARIO.ageFatality],
  };
  const trimmed = hash.replace(/^#/, '');
  if (!trimmed) return scenario;

  const parts = trimmed.split('&');
  // A missing or unrecognised version tag is treated as v1 rather than as a
  // reason to discard the whole link.
  for (const part of parts) {
    if (!part || part === VERSION) continue;
    const eq = part.indexOf('=');
    if (eq < 0) continue;

    const key = part.slice(0, eq);
    const raw = decodeURIComponent(part.slice(eq + 1));

    const weightIndex = HOUSEHOLD_WEIGHT_KEYS.indexOf(key as (typeof HOUSEHOLD_WEIGHT_KEYS)[number]);
    if (weightIndex >= 0) {
      const parsed = parseValue(raw, { kind: 'number', min: 0, max: 1 });
      if (typeof parsed === 'number') scenario.householdSizeWeights[weightIndex] = parsed;
      continue;
    }

    const band = matchBandKey(key);
    if (band) {
      const parsed = parseValue(raw, { kind: 'number', min: 0, max: 1 });
      if (typeof parsed === 'number') {
        (scenario[band.field] as number[])[band.index] = parsed;
      }
      continue;
    }

    const entry = BY_KEY.get(key);
    if (!entry) continue;
    const [name, spec] = entry;

    const parsed = parseValue(raw, spec.kind);
    if (parsed !== undefined) {
      // The field table guarantees the parsed kind matches the field's type;
      // TypeScript cannot see that correspondence through the lookup.
      (scenario as unknown as Record<string, number | boolean>)[name] = parsed;
    }
  }
  return scenario;
}

/**
 * Resolves a per-band key such as `asv3` to its field and zero-based index.
 *
 * Returns `undefined` for anything that is not a band key, or whose index is
 * outside the band count — a hand-edited `asv99` should be ignored, not written
 * past the end of an eight-element array.
 */
function matchBandKey(
  key: string,
): { field: (typeof BAND_ARRAY_FIELDS)[number]['field']; index: number } | undefined {
  for (const { field, prefix } of BAND_ARRAY_FIELDS) {
    if (!key.startsWith(prefix)) continue;
    const suffix = key.slice(prefix.length);
    if (!/^\d+$/.test(suffix)) continue;
    const index = Number(suffix) - 1;
    if (index >= 0 && index < AGE_BAND_COUNT) return { field, index };
  }
  return undefined;
}

function parseValue(raw: string, kind: FieldKind): number | boolean | undefined {
  if (kind.kind === 'bool') {
    if (raw === '1' || raw === 'true') return true;
    if (raw === '0' || raw === 'false') return false;
    return undefined;
  }

  const value = Number(raw);
  if (!Number.isFinite(value)) return undefined;

  if (kind.kind === 'enum') {
    return kind.values.includes(value) ? value : undefined;
  }
  if (kind.kind === 'int') {
    return Math.min(kind.max, Math.max(kind.min, Math.round(value)));
  }
  return Math.min(kind.max, Math.max(kind.min, value));
}

/** The full shareable URL for a scenario. */
export function permalinkFor(scenario: Scenario): string {
  const { origin, pathname, search } = window.location;
  return `${origin}${pathname}${search}#${encodeScenario(scenario)}`;
}

/** Reads the scenario encoded in the current location hash. */
export function scenarioFromLocation(): Scenario {
  return decodeScenario(window.location.hash);
}

/** Whether the current location carries an encoded scenario. */
export function locationHasScenario(): boolean {
  return window.location.hash.replace(/^#/, '').length > 0;
}

/**
 * Writes the scenario to the address bar without adding a history entry.
 *
 * `replaceState` rather than `pushState`: parameters change on every slider
 * drag, and filling the back button with hundreds of intermediate states would
 * make it useless.
 */
export function updateLocation(scenario: Scenario): void {
  const hash = encodeScenario(scenario);
  window.history.replaceState(null, '', `#${hash}`);
}

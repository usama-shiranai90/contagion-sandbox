import { SimConfig } from '@wasm';

/**
 * The complete parameter set for a run, as plain serialisable data.
 *
 * Deliberately a plain TypeScript object rather than the wasm `SimConfig`. The
 * UI holds this in component state, and M4 encodes it into the URL hash so that
 * any configuration is a shareable link; both want something that can be copied,
 * compared and JSON-round-tripped without touching wasm memory or worrying about
 * who calls `free()`. `applyScenario` is the single point where it crosses over.
 */

export enum Topology {
  ErdosRenyi = 0,
  WattsStrogatz = 1,
  BarabasiAlbert = 2,
  ConfigurationPowerLaw = 3,
}

export const TOPOLOGY_LABELS: Record<Topology, string> = {
  [Topology.ErdosRenyi]: 'Erdős–Rényi (homogeneous)',
  [Topology.WattsStrogatz]: 'Watts–Strogatz (clustered)',
  [Topology.BarabasiAlbert]: 'Barabási–Albert (scale-free)',
  [Topology.ConfigurationPowerLaw]: 'Configuration model (power law)',
};

/** Short stable identifiers, matching `CommunityTopology::slug` in the core. */
export const TOPOLOGY_SLUGS: Record<Topology, string> = {
  [Topology.ErdosRenyi]: 'er',
  [Topology.WattsStrogatz]: 'ws',
  [Topology.BarabasiAlbert]: 'ba',
  [Topology.ConfigurationPowerLaw]: 'cm',
};

export interface Scenario {
  agents: number;
  seed: number;

  topology: Topology;
  communityMeanDegree: number;
  communityRewire: number;
  communityAttachment: number;
  communityExponent: number;
  communityMinDegree: number;
  communityMaxDegree: number;
  enableHousehold: boolean;
  /**
   * Household-size distribution, sizes 1..=6+, as unnormalised weights.
   *
   * Fixed at six entries — mirrors the wasm binding, which cannot cross a
   * variable-length array without giving up the flat-struct config that keeps
   * every other field a plain getter/setter pair.
   */
  householdSizeWeights: [number, number, number, number, number, number];
  enableWorkplace: boolean;
  workplaceParticipation: number;
  workplaceMinSize: number;
  workplaceMaxSize: number;
  workplaceContacts: number;
  workplaceRewire: number;

  beta: number;
  weightHousehold: number;
  weightWorkplace: number;
  weightCommunity: number;
  latentMeanDays: number;
  latentShape: number;
  presymptomaticMeanDays: number;
  presymptomaticShape: number;
  symptomaticMeanDays: number;
  symptomaticShape: number;
  asymptomaticMeanDays: number;
  asymptomaticShape: number;
  pSymptomatic: number;
  infPresymptomatic: number;
  infSymptomatic: number;
  infAsymptomatic: number;
  initialInfections: number;

  // -- interventions ------------------------------------------------------
  vaxEnabled: boolean;
  vaxStartTick: number;
  vaxStrategy: VaccinationStrategy;
  vaxCoverage: number;
  vaxEfficacy: number;
  vaxRingDelayTicks: number;

  /** Layer weight multipliers; 1 leaves the layer untouched. */
  attHouseholdFactor: number;
  attHouseholdStartTick: number;
  attWorkplaceFactor: number;
  attWorkplaceStartTick: number;
  attCommunityFactor: number;
  attCommunityStartTick: number;

  isoEnabled: boolean;
  isoStartTick: number;
  isoDetectionProbability: number;
  isoDelayTicks: number;
  isoDurationTicks: number;
  isoResidualHousehold: number;
  isoResidualWorkplace: number;
  isoResidualCommunity: number;

  traceEnabled: boolean;
  traceStartTick: number;
  traceProbability: number;
  traceDelayTicks: number;
  traceRecallHousehold: number;
  traceRecallWorkplace: number;
  traceRecallCommunity: number;
  traceQuarantineTicks: number;

  // -- age, severity, healthcare, waning ----------------------------------
  ageEnabled: boolean;
  /** Population share per age band. Eight entries, oldest last. */
  ageBandWeights: AgeBands;
  /** Relative susceptibility per age band. */
  ageSusceptibility: AgeBands;
  /** Probability a symptomatic case becomes severe, per age band. */
  ageSeverity: AgeBands;
  /** Probability a severe case dies with a bed available, per age band. */
  ageFatality: AgeBands;

  healthcareEnabled: boolean;
  bedsPer100k: number;
  overflowFatalityMultiplier: number;
  severeMeanDays: number;
  severeShape: number;

  waningEnabled: boolean;
  waningMeanDays: number;
  waningShape: number;
  waningResidualProtection: number;
}

/** Eight per-band values, matching `AGE_BAND_COUNT` in the core. */
export type AgeBands = [number, number, number, number, number, number, number, number];

/** Age band labels, mirroring `AGE_BAND_LABELS` in the core. */
export const AGE_BAND_LABELS: readonly string[] = [
  '0–4',
  '5–14',
  '15–24',
  '25–44',
  '45–64',
  '65–74',
  '75–84',
  '85+',
];

export enum VaccinationStrategy {
  Random = 0,
  DegreeTargeted = 1,
  Ring = 2,
  AgeTargeted = 3,
}

export const VACCINATION_LABELS: Record<VaccinationStrategy, string> = {
  [VaccinationStrategy.Random]: 'Random',
  [VaccinationStrategy.DegreeTargeted]: 'Degree-targeted (most connected)',
  [VaccinationStrategy.Ring]: 'Ring (contacts of cases)',
  [VaccinationStrategy.AgeTargeted]: 'Age-targeted (oldest first)',
};

export const VACCINATION_SLUGS: Record<VaccinationStrategy, string> = {
  [VaccinationStrategy.Random]: 'random',
  [VaccinationStrategy.DegreeTargeted]: 'degree',
  [VaccinationStrategy.Ring]: 'ring',
  [VaccinationStrategy.AgeTargeted]: 'age',
};

/**
 * Defaults mirroring `contagion_core::params`.
 *
 * None of these are fitted to any pathogen or population. They exist so the tool
 * starts in a state that demonstrates something.
 */
export const DEFAULT_SCENARIO: Scenario = {
  agents: 100_000,
  seed: 1,

  topology: Topology.ErdosRenyi,
  communityMeanDegree: 8,
  communityRewire: 0.1,
  communityAttachment: 4,
  communityExponent: 2.5,
  communityMinDegree: 2,
  communityMaxDegree: 1000,
  enableHousehold: true,
  // Mirrors `HouseholdParams::default()` in the core: mean size 2.33, in the
  // range of a low-fertility urban population. Not fitted to any real place —
  // see the "Compare against real data" panel for that.
  householdSizeWeights: [0.32, 0.32, 0.16, 0.13, 0.05, 0.02],
  enableWorkplace: true,
  workplaceParticipation: 1,
  workplaceMinSize: 10,
  workplaceMaxSize: 500,
  workplaceContacts: 10,
  workplaceRewire: 0.1,

  // Chosen so the default run infects roughly 60% of the population. Higher
  // values saturate: at 97% infected every intervention looks equally futile,
  // because there is no headroom left for any of them to work in.
  beta: 0.05,
  weightHousehold: 1,
  weightWorkplace: 0.35,
  weightCommunity: 0.2,
  latentMeanDays: 3,
  latentShape: 4,
  presymptomaticMeanDays: 1.5,
  presymptomaticShape: 4,
  symptomaticMeanDays: 5,
  symptomaticShape: 4,
  asymptomaticMeanDays: 5,
  asymptomaticShape: 4,
  pSymptomatic: 0.6,
  infPresymptomatic: 1,
  infSymptomatic: 1,
  infAsymptomatic: 0.5,
  initialInfections: 10,

  vaxEnabled: false,
  vaxStartTick: 0,
  vaxStrategy: VaccinationStrategy.Random,
  vaxCoverage: 0.3,
  vaxEfficacy: 0.8,
  vaxRingDelayTicks: 2,

  attHouseholdFactor: 1,
  attHouseholdStartTick: 0,
  attWorkplaceFactor: 1,
  attWorkplaceStartTick: 0,
  attCommunityFactor: 1,
  attCommunityStartTick: 0,

  isoEnabled: false,
  isoStartTick: 0,
  isoDetectionProbability: 0.5,
  isoDelayTicks: 4,
  isoDurationTicks: 40,
  // Household residual is 1.0 on purpose: isolating at home does not protect
  // the people you live with.
  isoResidualHousehold: 1,
  isoResidualWorkplace: 0.1,
  isoResidualCommunity: 0.1,

  traceEnabled: false,
  traceStartTick: 0,
  traceProbability: 0.8,
  traceDelayTicks: 4,
  // You know who you live with, mostly know who you work with, and do not know
  // who stood near you on a train.
  traceRecallHousehold: 0.95,
  traceRecallWorkplace: 0.5,
  traceRecallCommunity: 0.05,
  traceQuarantineTicks: 40,

  // All three extensions default off, so the tool opens on the same model the
  // validation suite measures. Everything below is synthetic — the severity and
  // fatality ramps in particular are plausible monotonic shapes, not any real
  // pathogen's numbers.
  ageEnabled: false,
  ageBandWeights: [0.045, 0.095, 0.11, 0.25, 0.26, 0.12, 0.08, 0.04],
  ageSusceptibility: [0.45, 0.55, 0.85, 1, 1, 1, 1, 1],
  ageSeverity: [0.002, 0.001, 0.004, 0.012, 0.035, 0.08, 0.15, 0.24],
  ageFatality: [0.01, 0.008, 0.012, 0.03, 0.07, 0.14, 0.26, 0.4],

  healthcareEnabled: false,
  bedsPer100k: 300,
  overflowFatalityMultiplier: 2.5,
  severeMeanDays: 10,
  severeShape: 3,

  waningEnabled: false,
  waningMeanDays: 180,
  waningShape: 4,
  waningResidualProtection: 0.4,
};

/** Writes a scenario into a wasm config object, mutating it in place. */
export function applyScenario(config: SimConfig, scenario: Scenario): SimConfig {
  config.agents = scenario.agents;
  config.seed = scenario.seed;

  config.topology = scenario.topology;
  config.community_mean_degree = scenario.communityMeanDegree;
  config.community_rewire = scenario.communityRewire;
  config.community_attachment = scenario.communityAttachment;
  config.community_exponent = scenario.communityExponent;
  config.community_min_degree = scenario.communityMinDegree;
  config.community_max_degree = scenario.communityMaxDegree;
  config.enable_household = scenario.enableHousehold;
  config.household_size_1 = scenario.householdSizeWeights[0];
  config.household_size_2 = scenario.householdSizeWeights[1];
  config.household_size_3 = scenario.householdSizeWeights[2];
  config.household_size_4 = scenario.householdSizeWeights[3];
  config.household_size_5 = scenario.householdSizeWeights[4];
  config.household_size_6_plus = scenario.householdSizeWeights[5];
  config.enable_workplace = scenario.enableWorkplace;
  config.workplace_participation = scenario.workplaceParticipation;
  config.workplace_min_size = scenario.workplaceMinSize;
  config.workplace_max_size = scenario.workplaceMaxSize;
  config.workplace_contacts = scenario.workplaceContacts;
  config.workplace_rewire = scenario.workplaceRewire;

  config.beta = scenario.beta;
  config.weight_household = scenario.weightHousehold;
  config.weight_workplace = scenario.weightWorkplace;
  config.weight_community = scenario.weightCommunity;
  config.latent_mean_days = scenario.latentMeanDays;
  config.latent_shape = scenario.latentShape;
  config.presymptomatic_mean_days = scenario.presymptomaticMeanDays;
  config.presymptomatic_shape = scenario.presymptomaticShape;
  config.symptomatic_mean_days = scenario.symptomaticMeanDays;
  config.symptomatic_shape = scenario.symptomaticShape;
  config.asymptomatic_mean_days = scenario.asymptomaticMeanDays;
  config.asymptomatic_shape = scenario.asymptomaticShape;
  config.p_symptomatic = scenario.pSymptomatic;
  config.inf_presymptomatic = scenario.infPresymptomatic;
  config.inf_symptomatic = scenario.infSymptomatic;
  config.inf_asymptomatic = scenario.infAsymptomatic;
  config.initial_infections = scenario.initialInfections;

  config.vax_enabled = scenario.vaxEnabled;
  config.vax_start_tick = scenario.vaxStartTick;
  config.vax_strategy = scenario.vaxStrategy;
  config.vax_coverage = scenario.vaxCoverage;
  config.vax_efficacy = scenario.vaxEfficacy;
  config.vax_ring_delay_ticks = scenario.vaxRingDelayTicks;

  config.att_household_factor = scenario.attHouseholdFactor;
  config.att_household_start_tick = scenario.attHouseholdStartTick;
  config.att_workplace_factor = scenario.attWorkplaceFactor;
  config.att_workplace_start_tick = scenario.attWorkplaceStartTick;
  config.att_community_factor = scenario.attCommunityFactor;
  config.att_community_start_tick = scenario.attCommunityStartTick;

  config.iso_enabled = scenario.isoEnabled;
  config.iso_start_tick = scenario.isoStartTick;
  config.iso_detection_probability = scenario.isoDetectionProbability;
  config.iso_delay_ticks = scenario.isoDelayTicks;
  config.iso_duration_ticks = scenario.isoDurationTicks;
  config.iso_residual_household = scenario.isoResidualHousehold;
  config.iso_residual_workplace = scenario.isoResidualWorkplace;
  config.iso_residual_community = scenario.isoResidualCommunity;

  config.trace_enabled = scenario.traceEnabled;
  config.trace_start_tick = scenario.traceStartTick;
  config.trace_probability = scenario.traceProbability;
  config.trace_delay_ticks = scenario.traceDelayTicks;
  config.trace_recall_household = scenario.traceRecallHousehold;
  config.trace_recall_workplace = scenario.traceRecallWorkplace;
  config.trace_recall_community = scenario.traceRecallCommunity;
  config.trace_quarantine_ticks = scenario.traceQuarantineTicks;

  config.age_enabled = scenario.ageEnabled;
  config.setAgeBandWeights(Float64Array.from(scenario.ageBandWeights));
  config.setAgeSusceptibility(Float64Array.from(scenario.ageSusceptibility));
  config.setAgeSeverity(Float64Array.from(scenario.ageSeverity));
  config.setAgeFatality(Float64Array.from(scenario.ageFatality));

  config.healthcare_enabled = scenario.healthcareEnabled;
  config.beds_per_100k = scenario.bedsPer100k;
  config.overflow_fatality_multiplier = scenario.overflowFatalityMultiplier;
  config.severe_mean_days = scenario.severeMeanDays;
  config.severe_shape = scenario.severeShape;

  config.waning_enabled = scenario.waningEnabled;
  config.waning_mean_days = scenario.waningMeanDays;
  config.waning_shape = scenario.waningShape;
  config.waning_residual_protection = scenario.waningResidualProtection;

  return config;
}

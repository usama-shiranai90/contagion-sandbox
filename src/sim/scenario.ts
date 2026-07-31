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
}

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
  enableWorkplace: true,
  workplaceParticipation: 1,
  workplaceMinSize: 10,
  workplaceMaxSize: 500,
  workplaceContacts: 10,
  workplaceRewire: 0.1,

  beta: 0.12,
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

  return config;
}

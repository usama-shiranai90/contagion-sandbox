import { DEFAULT_SCENARIO, Topology, VaccinationStrategy, type Scenario } from './scenario';

/**
 * Preloaded scenarios, each built to teach exactly one thing.
 *
 * Each carries the instruction for the single change the user should make, and
 * what to watch when they make it. A scenario that just loads an interesting
 * state teaches nothing — the lesson is in the *contrast*, so every preset is
 * one control away from its own counterexample.
 */
export interface Preset {
  id: string;
  title: string;
  /** What the scenario shows, in one sentence. */
  summary: string;
  /** The single change to make, and what to watch. */
  tryThis: string;
  scenario: Scenario;
}

/**
 * A moderate transmission rate on a single layer.
 *
 * The comparisons below only work below saturation. When nearly everyone is
 * infected regardless of what you do, every intervention looks equally futile
 * and every topology looks equally dangerous.
 */
const SINGLE_LAYER: Partial<Scenario> = {
  enableHousehold: false,
  enableWorkplace: false,
  weightHousehold: 0,
  weightWorkplace: 0,
  weightCommunity: 1,
};

export const PRESETS: Preset[] = [
  {
    id: 'same-r0',
    title: 'Same R₀, different network',
    summary:
      'Two populations with the same average number of contacts and the same reproduction number. Only the shape of the contact network differs.',
    tryThis:
      'Switch the community topology between Erdős–Rényi and Barabási–Albert and watch the peak. The scale-free network burns through the population faster and earlier, from an identical R₀.',
    scenario: {
      ...DEFAULT_SCENARIO,
      ...SINGLE_LAYER,
      agents: 100_000,
      topology: Topology.ErdosRenyi,
      communityMeanDegree: 8,
      communityAttachment: 4,
      beta: 0.09,
      initialInfections: 50,
    },
  },
  {
    id: 'why-random-vaccination-fails',
    title: 'Why random vaccination fails',
    summary:
      'A scale-free population with 20% of people vaccinated at 95% efficacy, chosen at random.',
    tryThis:
      'Switch targeting from Random to Degree-targeted. Same number of doses, same vaccine — the attack rate collapses. On a homogeneous network the same switch barely registers.',
    scenario: {
      ...DEFAULT_SCENARIO,
      ...SINGLE_LAYER,
      agents: 100_000,
      topology: Topology.BarabasiAlbert,
      communityAttachment: 4,
      beta: 0.055,
      initialInfections: 200,
      vaxEnabled: true,
      vaxStrategy: VaccinationStrategy.Random,
      vaxCoverage: 0.2,
      vaxEfficacy: 0.95,
      vaxStartTick: 0,
    },
  },
  {
    id: 'two-weeks-earlier',
    title: 'Two weeks earlier',
    summary:
      'Symptomatic isolation, detecting 70% of cases, switched on 60 days into the outbreak.',
    tryThis:
      'Drag the isolation start day earlier — try 45, then 30. Nothing about the policy changes, only when it begins. Then try raising detection probability instead and see how much less that buys you.',
    scenario: {
      ...DEFAULT_SCENARIO,
      agents: 100_000,
      topology: Topology.WattsStrogatz,
      beta: 0.05,
      isoEnabled: true,
      isoStartTick: 60 * 4,
      isoDetectionProbability: 0.7,
      isoDelayTicks: 2,
    },
  },
  {
    id: 'superspreading',
    title: 'Most infections infect nobody',
    summary:
      'A scale-free population where every agent is exactly as infectious as every other. There is no "superspreader" trait in this model.',
    tryThis:
      'Watch the secondary-case histogram. Most cases infect nobody and a handful infect dozens — from contact structure alone. Switch to Erdős–Rényi and the distribution collapses to a tidy bell.',
    scenario: {
      ...DEFAULT_SCENARIO,
      ...SINGLE_LAYER,
      agents: 100_000,
      topology: Topology.BarabasiAlbert,
      communityAttachment: 4,
      beta: 0.06,
      initialInfections: 100,
    },
  },
  {
    id: 'flatten-the-curve',
    title: 'Why flattening the curve works',
    summary:
      'An epidemic with age-graded severity and a hospital system that can treat 60 severe cases per 100,000 at once.',
    tryThis:
      'Watch the occupancy bar in the Spread tab go past 100%, then attenuate the workplace and community layers under Interventions. The number of people infected barely moves — the number who die does, because severe cases stop arriving faster than they can be treated.',
    scenario: {
      ...DEFAULT_SCENARIO,
      agents: 100_000,
      topology: Topology.WattsStrogatz,
      beta: 0.05,
      ageEnabled: true,
      healthcareEnabled: true,
      bedsPer100k: 60,
    },
  },
  {
    id: 'who-to-vaccinate',
    title: 'Who should get the vaccine first?',
    summary:
      'Too few doses to stop the epidemic, an age-graded severity ramp, and two defensible answers: protect the people most likely to die, or the people most likely to spread.',
    tryThis:
      'Switch targeting between Age-targeted and Degree-targeted and watch deaths and total infections move in opposite directions. Degree-targeting infects fewer people; age-targeting kills far fewer. Neither is simply better — they optimise different things.',
    scenario: {
      ...DEFAULT_SCENARIO,
      agents: 100_000,
      topology: Topology.BarabasiAlbert,
      communityAttachment: 4,
      // Deliberately past the point where 15% coverage could stop the epidemic.
      // Below it, degree-targeting pushes R under 1 and wins on both counts —
      // there is no dilemma to teach when one option simply ends the outbreak.
      beta: 0.09,
      ageEnabled: true,
      healthcareEnabled: true,
      bedsPer100k: 120,
      vaxEnabled: true,
      vaxStrategy: VaccinationStrategy.AgeTargeted,
      vaxCoverage: 0.15,
      vaxEfficacy: 0.9,
    },
  },
  {
    id: 'tracing-disappoints',
    title: 'Why contact tracing disappoints',
    summary:
      'Isolation plus contact tracing at 80% success — with realistic recall: you remember your household, mostly remember work, and cannot name the strangers around you.',
    tryThis:
      'Raise community recall from 0.05 towards 1.0. That single unrealistic assumption is the difference between tracing barely helping and tracing ending the outbreak.',
    scenario: {
      ...DEFAULT_SCENARIO,
      agents: 100_000,
      topology: Topology.WattsStrogatz,
      beta: 0.05,
      isoEnabled: true,
      isoDetectionProbability: 0.7,
      isoDelayTicks: 2,
      traceEnabled: true,
      traceProbability: 0.8,
      traceDelayTicks: 4,
    },
  },
];

export function presetById(id: string): Preset | undefined {
  return PRESETS.find((preset) => preset.id === id);
}

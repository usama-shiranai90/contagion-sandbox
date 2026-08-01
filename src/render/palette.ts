/**
 * Agent state palette and draw priority.
 *
 * Indices match the `State` discriminants in `contagion-core`, which are part of
 * the renderer's contract with the simulation: the state byte read out of wasm
 * linear memory indexes directly into these arrays inside the shader.
 */

/** Order must match `contagion_core::sim::State`. */
export const STATE_NAMES = [
  'Susceptible',
  'Exposed',
  'Presymptomatic',
  'Symptomatic',
  'Asymptomatic',
  'Recovered',
  'Hospitalised',
  'Dead',
] as const;

export const STATE_COUNT = STATE_NAMES.length;

/**
 * Colours as `[r, g, b]` in 0..1.
 *
 * Deliberately not a red/green scheme. The pairing that has to stay legible is
 * "currently infectious" against "recovered", and encoding those as red and
 * green is precisely the pair that deuteranopic viewers cannot separate.
 * Instead the compartments run cool → warm → cool: susceptible is near the
 * background so the field reads as empty until infection spreads, exposure is
 * violet, all three infectious states are warm, and recovery returns to blue.
 */
export const STATE_COLORS: readonly (readonly [number, number, number])[] = [
  [0.13, 0.15, 0.18], // Susceptible    #21262d
  [0.64, 0.44, 0.97], // Exposed        #a371f7
  [0.94, 0.53, 0.24], // Presymptomatic #f0883e
  [0.97, 0.32, 0.29], // Symptomatic    #f85149
  [1.0, 0.83, 0.24], // Asymptomatic    #ffd33d
  [0.35, 0.65, 1.0], // Recovered       #58a6ff
  [1.0, 1.0, 1.0], // Hospitalised      #ffffff
  [0.42, 0.46, 0.51], // Dead           #6b7681
];

/** CSS colours for the chart and legend, in the same order. */
export const STATE_CSS = [
  '#21262d',
  '#a371f7',
  '#f0883e',
  '#f85149',
  '#ffd33d',
  '#58a6ff',
  // Hospitalised is the brightest thing on screen: it is rare, it is the
  // state the capacity story turns on, and a rare state rendered subtly is a
  // rare state nobody sees.
  '#ffffff',
  // Dead is deliberately the flattest, least saturated colour in the palette.
  // These are people; a vivid alarm colour would be editorialising, and it
  // would also drown out the live epidemic simply by accumulating.
  '#6b7681',
] as const;

/**
 * Depth assigned to each state, smaller meaning drawn on top.
 *
 * At 100,000 agents the points overlap heavily, and agent order is fixed index
 * order, so without this a lone infectious agent is routinely painted over by
 * whichever susceptible neighbour happens to have the next index. The epidemic
 * would then be systematically *under*-visible exactly when it is most
 * interesting — the first few dozen cases. Writing a per-state depth and letting
 * the depth test resolve the overlap makes infection win the pixel, at no cost
 * beyond a depth buffer.
 */
export const STATE_DEPTH = [
  0.95, // Susceptible — furthest back
  0.55, // Exposed
  0.35, // Presymptomatic
  0.25, // Symptomatic
  0.3, // Asymptomatic
  0.85, // Recovered
  0.15, // Hospitalised — frontmost; rare, and the state that matters most
  0.8, // Dead — ahead of recovered, behind everything live
];

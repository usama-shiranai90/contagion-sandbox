/**
 * Fruchterman–Reingold force-directed layout for the network-graph inspector.
 *
 * This is a one-shot layout, computed synchronously and rendered as static
 * SVG — not an animated simulation. At the panel's node cap (a few hundred) the
 * classic O(n²) repulsion pass is a few million operations total across every
 * iteration, comfortably under a frame budget nobody is trying to hit here: the
 * whole point of sampling a small induced subgraph (see
 * `ContactNetwork::sample_induced_subgraph` in the core) is that this is an
 * occasional "inspect" action, not the 100,000-agent main view, so it does not
 * need the active-set/CSR machinery that view depends on.
 *
 * Not a dependency such as d3-force: the algorithm is about sixty lines, and a
 * force-layout library would bring far more than this one static picture needs
 * — the same reasoning that kept `regl` out of the main renderer.
 */

export interface LaidOutNode {
  x: number;
  y: number;
}

/**
 * Lays out `nodeCount` nodes connected by `edges` (pairs of node indices)
 * within `[0, width] x [0, height]`.
 *
 * Deterministic for a given `seed`, so resampling the underlying subgraph (a
 * new call with new edges) produces a layout, but re-rendering the same graph
 * does not silently jitter.
 */
export function forceDirectedLayout(
  nodeCount: number,
  edges: readonly (readonly [number, number])[],
  width: number,
  height: number,
  seed = 1,
): LaidOutNode[] {
  if (nodeCount === 0) return [];

  const rng = mulberry32(seed);
  const positions: LaidOutNode[] = Array.from({ length: nodeCount }, () => ({
    x: width / 2 + (rng() - 0.5) * width * 0.6,
    y: height / 2 + (rng() - 0.5) * height * 0.6,
  }));
  if (nodeCount === 1) return positions;

  const area = width * height;
  // Ideal edge length: the classic Fruchterman-Reingold choice, spreading
  // nodes to fill the available area evenly regardless of how many there are.
  const k = Math.sqrt(area / nodeCount);
  const iterations = Math.min(200, Math.max(60, Math.round(6000 / nodeCount)));

  const dispX = new Float64Array(nodeCount);
  const dispY = new Float64Array(nodeCount);

  for (let iter = 0; iter < iterations; iter++) {
    dispX.fill(0);
    dispY.fill(0);

    // Repulsion between every pair — the O(n²) term, fine at this node count.
    for (let i = 0; i < nodeCount; i++) {
      for (let j = i + 1; j < nodeCount; j++) {
        const dx = positions[i]!.x - positions[j]!.x;
        const dy = positions[i]!.y - positions[j]!.y;
        const dist = Math.max(Math.hypot(dx, dy), 0.01);
        const force = (k * k) / dist;
        const fx = (dx / dist) * force;
        const fy = (dy / dist) * force;
        dispX[i]! += fx;
        dispY[i]! += fy;
        dispX[j]! -= fx;
        dispY[j]! -= fy;
      }
    }

    // Attraction along real edges, pulling connected nodes back together.
    for (const [a, b] of edges) {
      const dx = positions[a]!.x - positions[b]!.x;
      const dy = positions[a]!.y - positions[b]!.y;
      const dist = Math.max(Math.hypot(dx, dy), 0.01);
      const force = (dist * dist) / k;
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      dispX[a]! -= fx;
      dispY[a]! -= fy;
      dispX[b]! += fx;
      dispY[b]! += fy;
    }

    // Cooling: large jumps early to escape the random start, settling to fine
    // adjustments so the layout converges instead of oscillating forever.
    const temperature = (width / 10) * (1 - iter / iterations);
    for (let i = 0; i < nodeCount; i++) {
      const d = Math.max(Math.hypot(dispX[i]!, dispY[i]!), 0.01);
      const move = Math.min(d, temperature);
      const node = positions[i]!;
      node.x = clamp(node.x + (dispX[i]! / d) * move, 0, width);
      node.y = clamp(node.y + (dispY[i]! / d) * move, 0, height);
    }
  }

  return positions;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** A tiny deterministic PRNG so layouts are reproducible per seed. */
function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

# Architecture

This document explains the design decisions and, more importantly, why they were
made. Measurements supporting the performance claims are in
[PERF.md](PERF.md); evidence that the model is correct is in
[VALIDATION.md](VALIDATION.md).

```
crates/contagion-core/   Pure Rust. Graph generators, CSR adjacency, SEIR
                         dynamics, PCG32, analytic epidemiology. No
                         wasm-bindgen, no browser dependency.
crates/contagion-wasm/   Thin binding layer. No simulation logic.
src/                     TypeScript + Preact shell, WebGL2 renderer, uPlot.
```

---

## 1. Why the core is a separate crate with no `wasm-bindgen`

The simulation core compiles for the host. That is the point.

The validation suite runs hundreds of Monte Carlo replicates — validation test 2
alone runs 3,600 epidemics — and it needs to do that in seconds, under
`cargo test --release`, in CI, with a real debugger available. Threading
`wasm-bindgen` through the core would have forced those tests into a headless
browser runner, which is slower, flakier, and far more annoying to debug.

The rule that falls out: **anything that could be wrong lives in the core.** The
wasm crate exposes and converts; it does not decide. If a binding-layer bug is
possible, it should be a bug about marshalling a number, not about epidemiology.

## 2. The contact network

### Three layers, not one

A single contact graph cannot express what interventions actually do. "Close the
schools" and "reduce community mixing" are different operations on different
subsets of contacts, and a model with one graph can only represent both as
"multiply everything by a number".

So the network is a three-layer multiplex over the same agent set. An agent index
means the same person in all three layers.

| layer | structure | policy reachability |
| --- | --- | --- |
| Household | disjoint cliques, mean size 2.33 | essentially none |
| Workplace / school | institutions of 10–500, small-world *within* each | closures act here |
| Community | switchable generator | distancing acts here |

Institutions are small-world graphs rather than cliques deliberately. A
400-person workplace is not 400 people who all contact each other daily, and
modelling it as a clique makes institutional spread explosive in a way that is an
artefact of the shortcut rather than a property of workplaces.

### The switchable community layer is the whole point

Four generators — Erdős–Rényi, Watts–Strogatz, Barabási–Albert, and a
configuration model with a tunable power-law exponent. Holding R₀ fixed and
changing only this dropdown produces qualitatively different epidemics and
inverts the ranking of intervention strategies. Everything else in the project
exists to make that comparison legible and trustworthy.

### The index-order trap

Households occupy **consecutive index blocks**, which makes the rendering layout
trivial: housemates end up adjacent in memory and adjacent on screen.

That convenience is also a trap. The Watts–Strogatz ring lattice connects
index-adjacent nodes, so generating the community layer directly on agent indices
would wire every agent to their neighbours' households — producing a network with
wildly unrealistic overlap between layers, and a "community" layer that is really
a second household layer.

The community layer is therefore generated on canonical indices and then
**relabelled through a random permutation**, and workplace membership is drawn
from a shuffled pool. Only the household layer is allowed to see the index order
it defined. A test asserts that under 1% of community edges fall within a
household; without the permutation it is most of them.

### Generators are chosen for complexity, not just correctness

Erdős–Rényi uses Batagelj–Brandes skip sampling: the textbook construction tests
all `n(n−1)/2` pairs, which at 100,000 agents is 5×10⁹ Bernoulli trials to
produce a graph with 4×10⁵ edges. Skip sampling walks the pair space by geometric
jumps in `O(n + m)`.

Barabási–Albert uses the repeated-node array, where every node appears once per
edge it holds, so a uniform draw *is* a degree-proportional draw in `O(1)` rather
than an `O(n)` scan over a cumulative degree table.

## 3. Memory layout

### Structure-of-arrays

`Vec<u8>` for state, `Vec<u32>` for transition ticks, `Vec<f32>` for
susceptibility. Never a `Vec<Agent>`.

Two reasons, and the second is the one that actually forced the decision:

1. The transmission loop reads **only the state byte** of each neighbour it
   visits. An array-of-structs would pull a whole 16-byte agent record into cache
   to look at one byte of it.
2. The state array **is** the GPU buffer. As a contiguous `Vec<u8>` it can be
   handed to JavaScript as a view over wasm linear memory and pushed straight
   into a vertex buffer. Any other layout requires a gather pass to build that
   buffer, every frame.

### Compressed sparse row adjacency

Each layer is a flat `Vec<u32>` of neighbour indices plus a `Vec<u32>` of row
offsets, built once at generation and never mutated.

A `Vec<Vec<u32>>` would put every agent's neighbour list in a separate heap
allocation, so walking one costs a pointer chase to a cold cache line before a
single neighbour is read — and walking neighbour lists is the only thing the
transmission loop does. CSR makes a traversal a linear scan over memory the
prefetcher can anticipate.

The structure is immutable after construction because **interventions never
rewire the graph**. Layer attenuation scales a weight; isolation and vaccination
write to per-agent arrays. All are cheap array writes against a shared,
read-only adjacency.

### Susceptibility is continuous, not a flag

`f32` per agent, not a vaccinated bit. An imperfect vaccine is a reduction in
per-contact risk, and modelling it as a coin flip that makes some agents
invulnerable gets the *variance* of outcomes wrong even when the mean is right.
This choice is also what forces the thinning step described below.

## 4. The transmission loop

Per tick, for each infectious agent, for each layer:

```
p = 1 − exp(−β · w_layer · infectiousness(state) · susceptibility_j · Δt)
```

Three things make this fast. They are covered in detail in
[PERF.md](PERF.md#where-the-time-goes-and-what-was-done-about-it); in summary:

**Active-set iteration.** Only infectious agents transmit, so only infectious
agents are iterated, via an explicit index list with swap-removal on state exit.
Per-tick cost is `O(|I| · ⟨k⟩)` rather than `O(N · ⟨k⟩)` — measured at 785×
cheaper in the early phase of an outbreak.

**A per-tick hazard table.** The per-contact probability depends only on the
infector's compartment and the layer: nine combinations. Computing `exp` and `ln`
nine times per tick rather than once per neighbour removes every transcendental
from the hot loop.

**Thinned skip sampling.** At the probabilities this model runs at (0.006–0.030),
around 99% of per-neighbour Bernoulli draws return "no infection" and exist only
to be discarded. Skip sampling draws a geometric jump straight to the next
success — one draw per *success* rather than per *neighbour*. Because
susceptibility is per-agent, `p` is not constant across neighbours, so proposals
are drawn at the envelope `p_max` and accepted with ratio `p_j / p_max`; the
composition is exactly `p_j`, and for agents no intervention has touched the
ratio is 1 and no second draw occurs.

A dense path (plain per-neighbour scan) is retained and selected at
`p_max ≥ 0.5`, so extreme parameters degrade gracefully.

### Ordering within a tick is fixed and load-bearing

```
advance infectious → advance exposed → restore index order → transmit → record
```

Agents leaving the infectious compartment this tick do not transmit during it;
agents entering it do. Reversing this shifts the generation interval by half a
tick. Newly exposed agents are appended to the exposed set *after* it has been
scanned, so they cannot progress in the tick they were infected.

Exposure is committed immediately on success rather than buffered, which both
prevents a second infector reaching the same agent within one tick and keeps the
active sets consistent mid-scan.

## 5. Rendering

**Positions are static.** No force-directed layout, ever, let alone per frame.
Households are placed on a jittered lattice — regular enough to fill the viewport
evenly, irregular enough to read as a city rather than a grid — and household
members scattered in a tight disc around their household's point. Computed once
at generation, uploaded to the GPU once.

**One draw call.** A single `drawArrays(POINTS)` over two vertex buffers. Canvas2D
would need 100,000 `arc()` calls per frame and collapses long before that; SVG is
worse. Raw WebGL2 rather than `regl`, because the GL surface here is two buffers,
one program and one draw — about eighty lines — and a wrapper would cost more
than it saves.

**Depth resolves overlap.** At 100,000 agents the points overlap heavily, and
agent order is fixed index order, so without intervention a lone infectious agent
is routinely painted over by whichever susceptible neighbour has the next index.
The epidemic would be systematically *under*-visible exactly when it is most
interesting — the first few dozen cases. Each state writes a per-state depth and
the depth test resolves the overlap so infection wins the pixel.

**Edges are not drawn.** The outbreak is legible from agent colour alone, and
drawing a million edges would cost more than everything else combined.

**The palette avoids red/green.** The pairing that has to stay legible is
"currently infectious" against "recovered", and encoding those as red and green is
precisely the pair a deuteranopic viewer cannot separate. The compartments run
cool → warm → cool instead: susceptible near the background, exposure violet, all
three infectious states warm, recovery blue.

## 6. Decoupled loops

A frame is 16.7 ms of wall time; a tick is six hours of simulated time. There is
no reason for those to correspond. Rendering runs at `requestAnimationFrame`
cadence because that is what the display can show; the simulation runs as many
ticks per frame as the user asks for. Binding them one-to-one would cap the
epidemic at a little over two simulated weeks per second and make speed
unadjustable.

Ticks are batched into a single `run(n)` call rather than looped from JavaScript,
so the wasm boundary is crossed once per frame instead of once per tick.

## 7. Determinism, and why it is a feature

Everything stochastic draws from a seeded PCG32. Nothing calls the platform RNG;
nothing is seeded from the clock.

**Separate streams for separate concerns.** Network construction, epidemic
dynamics and interventions each draw from their own stream. Two generators seeded
identically but on different streams produce unrelated sequences, which means
changing an epidemiological parameter leaves the generated network
bit-identical. That is what lets the UI honestly claim to be varying one thing at
a time — and it is why `reset_epidemic` can restart a run on the existing graph,
so that comparing two interventions is not confounded by graph-to-graph
variation.

Validation test 5 asserts bit-identical timeseries, final state arrays and
secondary-case counts across identical runs, plus two guards: changing only the
seed *must* change the outcome, and running 300 ticks in one call must equal
running 3 ticks a hundred times. The M4 permalinks encode a seed and a parameter
set and promise the run reproduces exactly; without this test that promise is
unverified.

PCG32 specifically, over a Mersenne Twister, because the state is two words so a
generator lives in a register and is cheap to clone per stream; and over a bare
LCG because the output permutation removes the low-bit regularity that would show
up in exactly the place that matters — repeated low-probability Bernoulli trials.

## 8. The wasm boundary

`SimConfig` is a flat struct of primitives. `wasm-bindgen` generates a getter and
setter per public `Copy` field, so it crosses the boundary as an ordinary mutable
JavaScript object — with no serialisation format to keep in sync between the two
languages, and no `serde_json` in the binary, which would cost more bytes than
the entire simulator.

State crosses as a **pointer**. `Sandbox::state_ptr` returns an offset into wasm
linear memory; JavaScript builds a `Uint8Array` view over it and uploads directly
to the GPU. The timeseries crosses as a flat `Uint32Array` of only the rows the
caller has not already seen, so a frame that advanced four ticks copies 128 bytes
rather than the whole history.

The one hazard: growing wasm memory detaches the backing `ArrayBuffer` and
silently zeroes every view over it. A `bufferSubData` from a detached view
uploads nothing and raises no error — the field would simply freeze. The
simulation allocates only in its constructor, never while stepping, so this does
not arise in practice; `WasmViews` revalidates against the current buffer on
every access anyway, because "does not arise in practice" is not a memory-safety
argument.

## 9. Permalinks

Every parameter lives in the URL hash, so any configuration is a link. The codec
writes `key=value` pairs and **omits anything equal to its default**, behind a
version tag.

Not JSON-plus-base64, for two reasons. A base64 blob is opaque — you cannot tell
two shared links apart, spot a typo, or hand-edit one — and it encodes every
field whether or not it differs from the default, so a link that changes one
slider is as long as a link that changes forty. Omitting defaults keeps the
common case short: the five built-in scenarios encode to between 36 and 74
characters.

Decoding never throws. Unknown keys are ignored, malformed values fall back to
the default, and numbers are clamped to a declared range. A link is untrusted
input arriving from anywhere, and the right response to a corrupt one is a
working page with sensible parameters, not a blank screen.

The address bar is updated with `replaceState` rather than `pushState`:
parameters change on every slider drag, and filling the back button with
hundreds of intermediate states would make it useless.

This is only meaningful because of the determinism guarantee in §7 — a link that
restored the parameters but not the run would be a much weaker promise. A test
asserts that every built-in scenario round-trips through the codec and then
reproduces bit-identically.

## 10. What is deliberately not here

- **No backend, no accounts, no telemetry.** Static hosting only.
- **No parameter fitting**, no inference, no likelihoods.
- **No real geographic or demographic data.** Synthetic populations only.
- **No age structure, waning immunity, spatial mobility, healthcare capacity or
  behavioural adaptation.** Each is a plausible extension and each would consume
  a week. A model that included them badly would be less honest than one that
  excludes them openly.
- **No multithreading, SIMD, or WebGPU.** The target is met with 3.6× headroom;
  adding them now would be optimising something that is not a problem.

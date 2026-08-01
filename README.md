# Contagion Sandbox

[![CI](https://github.com/usama-shiranai90/contagion-sandbox/actions/workflows/ci.yml/badge.svg)](https://github.com/usama-shiranai90/contagion-sandbox/actions/workflows/ci.yml)
[![License: MIT / Apache 2.0](https://img.shields.io/badge/License-MIT%20%2F%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust](https://img.shields.io/badge/Rust-stable-orange.svg)](https://www.rust-lang.org/)
[![WebAssembly](https://img.shields.io/badge/WebAssembly-WASM-purple.svg)](https://webassembly.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.0+-blue.svg)](https://www.typescriptlang.org/)

An interactive, in-browser agent-based epidemic simulator that runs on a
realistic **contact network** rather than a fully-mixed population. 100,000
agents, simulated and rendered at interactive framerates (200+ FPS), with no server and no
install.

![Superspreading emerges from network structure alone](docs/secondary-cases.svg)

> **This is a teaching model on a synthetic population. It is not a forecast.**
> It is not calibrated to any real pathogen or any real population, and it must
> not be read as a prediction about one.

## Try It Live

🚀 **[Launch Live Interactive Simulator](https://usama-shiranai90.github.io/contagion-sandbox/)**

*(Note: Enable GitHub Pages in your repository settings under Settings → Pages → Source: GitHub Actions)*

Five preloaded scenarios, each built to teach one thing, each one control away
from its own counterexample:

- **Same R₀, different network** — switch the topology and watch the peak move.
- **Why random vaccination fails** — flip targeting from random to degree.
- **Two weeks earlier** — drag the isolation start day, change nothing else.
- **Most infections infect nobody** — watch the secondary-case histogram.
- **Why flattening the curve works** — same infections, very different deaths.
- **Who should get the vaccine first?** — age-targeted saves more lives, degree-targeted
  prevents more infections, and below herd-protection coverage neither dominates.
- **Why contact tracing disappoints** — raise community recall to an unrealistic 1.0.

Every parameter lives in the URL hash, so any configuration is a link, and the
seeded RNG guarantees a shared link reproduces the run exactly.

## Status

All five milestones are complete, plus two of the §10 stretch goals.

| Milestone | Scope | State |
| --- | --- | --- |
| M0 | Build pipeline skeleton | ✅ |
| M1 | Headless core: generators, CSR adjacency, SEIR, seeded RNG | ✅ |
| M2 | WebGL2 rendering, 100k agents at ≥60 ticks/sec | ✅ |
| M3 | Interventions and controls | ✅ |
| M4 | Permalinks, scenarios, histogram, docs | ✅ |
| M5 | Age structure, severity, hospital capacity, waning immunity | ✅ |
| M6 | Accessible non-visual mode | ✅ |

**Everything M5 added defaults to off.** That is deliberate: the validation
suite checks the model against closed-form epidemiology, and every mechanism in
M5 is one those closed forms do not describe. With the extensions disabled the
simulator is bit-identical to the version the validation numbers were measured
on — verified, not assumed.

**The model is validated, not merely plausible.** On an Erdős–Rényi network the
simulated attack rate matches the transcendental final-size relation
`1 − R∞ = exp(−R₀·R∞)` to four decimal places, and on a power-law network the
epidemic threshold lands exactly at `R₀ = T·(⟨k²⟩−⟨k⟩)/⟨k⟩ = 1`.

**It is fast.** 100,000 agents at **217–278 ticks/sec** at the worst point of the
epidemic with rendering active, against a target of 60. Getting there took two
rounds of profiling, both written up in [PERF.md](PERF.md).

## How it works

- **Three-layer multiplex contact network.** Households (disjoint cliques),
  workplaces/schools (small-world within each institution), and a community layer
  whose generator is switchable at runtime between Erdős–Rényi, Watts–Strogatz,
  Barabási–Albert, and a configuration model with tunable power-law exponent.
- **S → E → I → R**, with `I` split into presymptomatic, symptomatic and
  asymptomatic. One tick is six hours, because isolation delays cannot be
  represented at daily resolution.
- **Gamma sojourn times, not exponential.** An exponential latent period puts its
  mode at zero, so a nontrivial share of agents turn infectious almost
  immediately on exposure — which inflates early growth and systematically
  overstates what symptom-triggered interventions can achieve.
- **Four interventions**, each with a start tick: vaccination (random /
  degree-targeted / ring), per-layer attenuation, symptomatic isolation, and
  contact tracing with layer-specific recall.
- **A network-graph inspector**, not a geographic map. The main view never draws
  edges — at 100,000 agents that would be noise, not signal — so a separate panel
  samples a small connected neighbourhood (BFS-grown, ≤~220 agents) of one contact
  layer and lays it out as a node-link diagram, colour-coded by current disease
  state. This is where you actually see *who is connected to whom*.
- **Age structure, severity and hospital capacity** (optional). Eight age bands,
  households that mix generations, schools and workplaces that don't, an
  age-graded severity ramp, and a hospital system with finite beds and higher
  mortality once they run out. Adds age-targeted vaccination as a fourth
  strategy — the one real programmes actually use.
- **Waning immunity** (optional). Turns SEIR into SEIRS: the epidemic stops
  burning out and settles into recurring waves instead.
- **A non-visual mode.** The outbreak sonified — pitch tracks prevalence, volume
  tracks new infections, and a second voice fades in past 80% hospital occupancy
  — plus a screen-reader live region and keyboard control. The field and the
  chart are the only places the *shape* of an outbreak appears, and both are
  purely visual.
- **An optional real-data comparison.** The household-size distribution is
  synthetic by default, same as everything else — but a panel can pull a real
  country's actual household-size distribution live from
  [Eurostat's open statistics API](https://ec.europa.eu/eurostat/databrowser/view/ilc_lvph03)
  and load it into the running scenario, so you can compare the synthetic default
  against something real. This touches population *structure* only; the disease
  itself, R₀, and the "not a forecast" framing are completely unaffected by it —
  see the note inside the panel and the fuller reasoning in
  [`src/data/eurostat.ts`](src/data/eurostat.ts).

[ARCHITECTURE.md](ARCHITECTURE.md) covers the engineering decisions and the
reasoning behind them: CSR adjacency, active-set iteration, thinned skip
sampling, and the zero-copy path from wasm linear memory to the GPU.

## Build and run

Prerequisites: **Rust** (stable) with the `wasm32-unknown-unknown` target,
**wasm-pack**, and **Node.js 20+**.

```bash
rustup target add wasm32-unknown-unknown
```

```bash
npm install
```

Development server, rebuilding the wasm module first:

```bash
npm run dev
```

Production bundle into `dist/` — static, deployable anywhere:

```bash
npm run build
```

## Checks

The validation suite, which is the interesting one:

```bash
cargo test --release
```

```bash
cargo clippy --all-targets -- -D warnings
```

```bash
npm run typecheck
```

Browser smoke test, run against the production bundle:

```bash
npm run test:e2e
```

Regenerate the figures in `docs/` from live simulation runs:

```bash
cargo run --release --example figures
```

Reproduce the performance numbers:

```bash
cargo run --release --example bench
```

## Layout

```
crates/contagion-core/   Pure Rust simulation core. No wasm-bindgen, no browser
                         dependency, so `cargo test` runs the validation suite
                         natively at full optimised speed.
crates/contagion-wasm/   Thin wasm-bindgen binding layer. No simulation logic.
src/                     TypeScript + Preact shell, WebGL2 renderer, uPlot.
e2e/                     Playwright smoke test.
```

## Deploying

`npm run build` produces a fully static `dist/`. Vite is configured with a
relative `base`, so it works from a subpath without a rebuild.

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs formatting, clippy,
the Rust tests, the typecheck, the build and the smoke test, then deploys to
GitHub Pages on green. To enable it, set **Settings → Pages → Source** to
**GitHub Actions**.

## Recording the demo GIF

The GIF above the fold is not committed, because a binary artefact that drifts
from the code is worse than none. To record one:

1. `npm run dev`, load the **Same R₀, different network** scenario.
2. Record the agent field for ~15 seconds through the epidemic peak.
3. Save to `docs/demo.gif` and swap it for the placeholder image at the top of
   this file.

## What this model deliberately omits

Spatial mobility, behavioural adaptation, and any form of parameter fitting to
observed data. These omissions are choices, not oversights; a model that
included them badly would be less honest than one that excludes them openly.

Age structure, waning immunity and healthcare capacity were on this list until
M5 and are now implemented — but they are **off by default**, and the severity
and fatality ramps behind them are synthetic monotonic shapes rather than any
real pathogen's numbers. Enabling them does not make a run a forecast; it makes
it a richer teaching model with more assumptions in it, all of them yours to
edit and none of them fitted to anything.

The one exception is the optional real-household-data comparison panel described
above, and it is a narrow one: it can replace the synthetic household-*size*
distribution with a real country's, and nothing else. It does not touch age
structure, mobility, or any disease parameter, and it does not make the epidemic
"calibrated" — the transmission dynamics remain exactly as synthetic as they were
before. It is off by default and has to be explicitly applied.

There is also no closed-form result to validate the full three-layer network
against — household cliques are not locally tree-like — so the multiplex
configuration is checked only for internal consistency and determinism. That gap
is real and is stated in [VALIDATION.md](VALIDATION.md) rather than papered over.

## Licence

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

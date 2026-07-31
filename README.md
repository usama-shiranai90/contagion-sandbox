# Contagion Sandbox

An interactive, in-browser agent-based epidemic simulator that runs on a realistic
**contact network** rather than a fully-mixed population.

> **This is a teaching model on a synthetic population. It is not a forecast.**
> It is not calibrated to any real pathogen or any real population, and it must
> not be read as a prediction about one.

Most epidemic explainers assume everybody mixes with everybody. That single
assumption is what makes epidemics look smooth and interventions look linear.
Contagion Sandbox simulates on a stratified multiplex contact network instead, so
superspreading, the failure of random vaccination on heterogeneous networks, and
the dominance of intervention *timing* over intervention *intensity* emerge from
the mechanics rather than being asserted in a caption.

---

## Status

Milestone **M2** is complete: 100,000 agents simulate and render interactively in
the browser.

| Milestone | Scope | State |
| --- | --- | --- |
| M0 | Build pipeline skeleton | ✅ complete |
| M1 | Headless core: graph generators, CSR adjacency, SEIR dynamics, seeded RNG | ✅ complete |
| M2 | WebGL2 rendering, 100k agents at ≥60 ticks/sec | ✅ complete |
| M3 | Interventions and controls | ✅ complete |
| M4 | Shareable permalinks, scenarios, docs | ⬜ next |

Three results worth pulling out:

**Superspreading falls out of the structure.** Holding R₀ at 2.5 on both
networks, the negative-binomial dispersion of secondary cases is 3.46 on a
homogeneous graph and **0.059** on a scale-free one, where 55% of cases infect
nobody and the top decile causes 68% of all infections. Every agent in the model
is equally infectious by construction — none of that skew is put in by hand.

**Where doses go matters more than how many.** At identical coverage, efficacy
and R₀, degree-targeted vaccination cuts infections by 8.8% on a homogeneous
network and **94.4%** on a scale-free one.

**The model is right.** On an Erdős–Rényi contact network the simulated attack
rate matches the transcendental final-size relation `1 − R∞ = exp(−R₀·R∞)` to
four decimal places, and on a power-law network the epidemic threshold lands
exactly at `R₀ = T·(⟨k²⟩−⟨k⟩)/⟨k⟩ = 1`. See [VALIDATION.md](VALIDATION.md).

**It is fast.** 100,000 agents at **217–278 ticks/sec** at the worst point of the
epidemic, with rendering active — against a target of 60. Getting there took two
rounds of profiling, both written up in [PERF.md](PERF.md).

## Prerequisites

- **Rust** (stable) with the `wasm32-unknown-unknown` target
- **wasm-pack**
- **Node.js** 20+

```bash
rustup target add wasm32-unknown-unknown
```

## Build and run

```bash
npm install
```

Development server, rebuilding the wasm module first:

```bash
npm run dev
```

If you are only touching the TypeScript or CSS, skip the wasm rebuild:

```bash
npm run dev:web
```

Production bundle into `dist/` (static, deployable to any host):

```bash
npm run build
```

## Checks

```bash
npm run test:core
```

```bash
npm run lint:core
```

```bash
npm run typecheck
```

## Layout

```
crates/contagion-core/   Pure Rust simulation core. No wasm-bindgen, no browser
                         dependency, so `cargo test` runs the validation suite
                         natively at full optimised speed.
crates/contagion-wasm/   Thin wasm-bindgen binding layer. No simulation logic.
src/                     TypeScript + Preact UI shell, WebGL2 renderer, uPlot.
```

[ARCHITECTURE.md](ARCHITECTURE.md) explains the design decisions and the
reasoning behind them: the CSR adjacency, active-set iteration, the zero-copy
path from wasm linear memory to the GPU, and why the community layer is
relabelled through a random permutation.

## What this model deliberately omits

Age structure, waning immunity and reinfection, spatial mobility, healthcare
capacity, behavioural adaptation, and any form of parameter fitting to observed
data. These omissions are choices, not oversights; a model that included them
badly would be less honest than one that excludes them openly.

## Licence

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

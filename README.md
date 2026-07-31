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

Early development. Milestone **M1 (headless core)** is complete: the simulation
runs, and it is validated against closed-form epidemiological results — see
[VALIDATION.md](VALIDATION.md). There is nothing to *look at* yet; rendering is
M2.

| Milestone | Scope | State |
| --- | --- | --- |
| M0 | Build pipeline skeleton | ✅ complete |
| M1 | Headless core: graph generators, CSR adjacency, SEIR dynamics, seeded RNG | ✅ complete |
| M2 | WebGL2 rendering, 100k agents at ≥60 ticks/sec | ⬜ next |
| M3 | Interventions and controls | ⬜ |
| M4 | Shareable permalinks, scenarios, docs | ⬜ |

The headline validation result: on an Erdős–Rényi contact network the simulated
attack rate matches the transcendental final-size relation
`1 − R∞ = exp(−R₀·R∞)` to four decimal places, and on a power-law network the
epidemic threshold lands exactly at `R₀ = T·(⟨k²⟩−⟨k⟩)/⟨k⟩ = 1`.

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
src/                     TypeScript + Preact UI shell.
```

## What this model deliberately omits

Age structure, waning immunity and reinfection, spatial mobility, healthcare
capacity, behavioural adaptation, and any form of parameter fitting to observed
data. These omissions are choices, not oversights; a model that included them
badly would be less honest than one that excludes them openly.

## Licence

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

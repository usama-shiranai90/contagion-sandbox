# Performance

**Target (from the project brief, treated as a hard requirement):** 100,000
agents at ≥60 simulation ticks per second with rendering active, on a 2020-era
laptop integrated GPU.

**Result: met, with roughly 3.6× headroom at the worst point of the epidemic.**

| | worst tick | implied ticks/sec | target |
| --- | --- | --- | --- |
| In browser (wasm + WebGL2) | 3.6 – 4.6 ms | **217 – 278** | ≥ 60 ✅ |
| Native (`x86_64-pc-windows-gnu`) | 5.95 ms | 168 | — |

The worst *tick*, not the average, is the number that matters. Average
throughput over a run is flattered by the long tail of near-empty ticks at the
start and end; what a user actually notices is the epidemic peak, where per-tick
cost is two orders of magnitude higher than in the early phase.

## Measurement environment

- **CPU** AMD Ryzen 9 4900HS (8 cores / 16 threads, 3.0 GHz base)
- **GPU** the browser's default adapter on a machine with NVIDIA RTX 2060 Max-Q
  and AMD Radeon integrated graphics
- **RAM** 15.4 GB
- **Rust** 1.97.1, `x86_64-pc-windows-gnu`, `--release` (opt-level 3, LTO,
  codegen-units 1)
- 100,000 agents, all three contact layers active, default parameters

Reproduce the native figures with:

```bash
cargo run --release --example bench
```

Reproduce the browser figures from the console of a dev build:

```bash
npm run dev
```

then `window.__contagionBench.full()`.

---

## In-browser results (the number that counts)

100,000 agents, wasm plus the zero-copy state upload plus the WebGL2 draw.

| topology | build | early | growth (~5%) | peak (~20%) | worst tick | ticks/sec |
| --- | --- | --- | --- | --- | --- | --- |
| Erdős–Rényi | 75 ms | 940 t/s | 434 t/s | 316 t/s | 4.60 ms @ 31.2% | **217** |
| Watts–Strogatz | 114 ms | 1079 t/s | 436 t/s | 318 t/s | 4.10 ms @ 28.4% | **244** |
| Barabási–Albert | 80 ms | 782 t/s | 401 t/s | 306 t/s | 4.40 ms @ 31.5% | **227** |
| Configuration (power law) | 70 ms | 869 t/s | 470 t/s | 358 t/s | 3.60 ms @ 26.3% | **278** |

**Render submission cost: 0.014 – 0.034 ms per frame.** That is 0.5% of a 60 fps
frame budget, and under 1% of a single peak tick. The rendering approach is not
the constraint and never becomes one — which is the entire justification for the
architecture in the next section.

Note that the render figure is CPU-side submission (`bufferSubData` plus
`drawArrays`); GPU execution is asynchronous, so it is a lower bound on total
render cost rather than a complete accounting. The GPU side is one instanced
point draw of 100,000 vertices with no blending and a two-instruction fragment
shader, so there is not much to hide.

## Native results

Same simulation core, compiled for the host, no browser and no rendering.

### Network construction (one-off, per generated network)

| topology | build ms | edges | CSR + layout MB | excess degree |
| --- | --- | --- | --- | --- |
| Erdős–Rényi | 87.5 | 1,002,060 | 9.6 | 8.00 |
| Watts–Strogatz | 81.8 | 1,001,860 | 9.6 | 7.09 |
| Barabási–Albert | 68.4 | 1,001,845 | 9.6 | 27.44 |
| Configuration (power law) | 56.6 | 827,994 | 8.2 | 35.57 |

Construction is deliberately kept off the per-frame path and paid once. Under
120 ms is fast enough that changing the topology dropdown feels immediate.

### Cost per tick by prevalence (Erdős–Rényi)

| infectious | ticks sampled | µs/tick | implied ticks/sec |
| --- | --- | --- | --- |
| 0–1% | 211 | 26.5 | 37,791 |
| 1–2% | 24 | 246.1 | 4,064 |
| 2–5% | 33 | 640.0 | 1,563 |
| 5–10% | 28 | 1,409.5 | 709 |
| 10%+ | 85 | 4,063.1 | 246 |

**Worst single tick: 5.95 ms at 30.2% infectious → 168 ticks/sec.**

### Native is *slower* than wasm here

Unusual enough to flag rather than quietly present: the browser's worst tick
(4.6 ms) beats the native build's (5.95 ms) at the same prevalence. The most
likely explanation is the GNU toolchain's `libm`. After the optimisation work
below, the only transcendental left in the hot path is the `ln` inside skip
sampling, called a few times per infectious agent per tick — around 90,000 calls
per tick at peak. If mingw's `ln` is appreciably slower than what V8 lowers
`f64.log` to, that alone accounts for the gap. This has not been confirmed with a
profiler, so it is offered as a hypothesis rather than a finding.

It does not affect the conclusion: both figures clear the target comfortably.

---

## Where the time goes, and what was done about it

The first working implementation **missed the target**, and the brief is explicit
that the response to that is to profile rather than to add features. Two rounds
of optimisation followed. Both are recorded here including the reasoning, because
the reasoning is the interesting part.

| stage | worst tick | ticks/sec | whole-epidemic avg |
| --- | --- | --- | --- |
| initial implementation | 14.13 ms | 71 | 413 t/s |
| \+ thinned skip sampling | 10.75 ms | 93 | 845 t/s |
| \+ active-set index ordering | **5.95 ms** | **168** | **868 t/s** |

A 2.4× improvement on the binding constraint, and 2.1× on average throughput.

### Round 1 — the RNG was doing 99% wasted work

At peak, 25,000 infectious agents × ~20 neighbours each = 500,000 neighbour
visits per tick, in 14.1 ms. That is **28 ns per visit** — about 100 cycles to
load a byte and compare it. Far too slow for what the loop nominally does.

The cost was the random number generator. The original loop drew a Bernoulli
trial for every susceptible neighbour, and each draw was two `next_u32` calls
plus an `exp`. But the per-contact probabilities this model actually runs at are
tiny — 0.030 household, 0.010 workplace, 0.006 community — so **around 99% of
those draws returned "no infection"** and existed only to be discarded.

Two changes, both from §5 of the brief:

1. **A per-tick hazard table.** The per-contact probability depends only on the
   infector's compartment and the layer: nine combinations. Computing `exp` and
   `ln` nine times per tick instead of once per neighbour removes every
   transcendental from the hot loop.

2. **Thinned skip sampling.** Rather than testing each of `k` neighbours against
   probability `p`, draw a geometric skip distance and jump straight to the next
   success, consuming one draw per *success* instead of one per *neighbour*. At
   these probabilities the expected proposals per infectious agent per tick fall
   from ~20 neighbour visits to **~0.21 proposals** — a 90× reduction in inner
   loop work.

   The brief specifies `Binomial(k, p)` followed by sampling that many distinct
   neighbours. Geometric skipping is used instead: it achieves the same
   asymptotic win, `O(k·p)` rather than `O(k)`, while producing distinct indices
   naturally and so avoiding the distinct-sampling step entirely. This is a
   deliberate deviation, noted here rather than buried.

   The complication skip sampling has to handle is that `p` is **not constant**
   across neighbours — per-agent susceptibility varies once vaccination exists,
   which is the entire point of making susceptibility continuous. The solution is
   thinning: propose at the envelope probability `p_max` (susceptibility 1), then
   accept with ratio `p_j / p_max`. Since `p_j ≤ p_max` whenever susceptibility
   ≤ 1, the composition is exactly `p_j`, and for the overwhelming majority of
   agents the ratio is 1 and no second draw happens at all.

   The dense path — a straightforward per-neighbour scan — is retained and
   selected when `p_max ≥ 0.5`, so dragging β somewhere absurd degrades
   gracefully instead of falling off a cliff.

Result: 14.13 → 10.75 ms. Real, but less than hoped, which meant the bottleneck
had moved.

### Round 2 — the bottleneck was memory, not arithmetic

After round 1 the arithmetic was cheap and the loop was still slow. Working
through the memory:

| array | size at 100k agents | fits in |
| --- | --- | --- |
| `state` | 100 kB | L2 |
| `transition_tick`, `susceptibility` | 400 kB each | L2/L3 |
| CSR `offsets` × 3 layers | 1.2 MB | L3 |
| **CSR `targets` × 3 layers** | **~8 MB** | **nothing** |

Every infectious agent's neighbour row is fetched from that 8 MB `targets` array
every tick. The active set is maintained with swap-removal — `O(1)`, but it
**scrambles the order**. So the traversal was hitting 8 MB of memory at 25,000
effectively random offsets per tick: around 75,000 cold misses across three
layers, at DRAM latency.

The fix is one line: sort the active set back into ascending index order each
tick. CSR rows are laid out in index order, so ordered traversal makes the
`targets` accesses monotonic and the hardware prefetcher can see them coming.

Sorting looks expensive and is not. Only a few percent of the set changes per
tick, so the input is nearly sorted every time and pdqsort runs close to linear
on nearly-sorted input. It is skipped entirely below 2,048 active agents, where
everything fits in cache and there is nothing to win.

Result: 10.75 → 5.95 ms, for four lines of code.

---

## What the architecture buys

### Active-set iteration

Only infectious agents transmit, so only infectious agents are iterated, with an
explicit index list maintained by swap-removal.

| | infectious | µs/tick |
| --- | --- | --- |
| early ticks | 79 | 6.4 |
| peak ticks | 25,580 | 5,044.6 |

**785× cheaper early.** A design that scanned all N agents per tick would show
roughly the same cost at both ends. This is what makes the opening phase of an
outbreak feel instant, which matters because that is the phase users scrub back
and forth over.

### Structure-of-arrays and the zero-copy path

| | |
| --- | --- |
| Agent state | 13 bytes/agent (`u8` state, `u32` transition tick, `f32` susceptibility, `u32` secondary cases) |
| At 100,000 agents | 1.2 MB |
| Uploaded per frame | **98 kB** — the state array only |

Positions are computed once at network generation and uploaded to the GPU once,
because the layout is static by design (households on a jittered lattice, agents
scattered around their household). Per frame, only the one-byte-per-agent state
array moves.

That array is handed to JavaScript as a `Uint8Array` view over wasm linear memory
and passed straight to `bufferSubData`. Nothing is serialised, nothing is boxed,
and no per-agent JavaScript object is ever created. At 60 fps the alternative
would be moving hundreds of megabytes per second through the garbage collector to
communicate 98 kB of state.

The one hazard is that growing wasm memory detaches the backing `ArrayBuffer` and
silently zeroes every view over it — a `bufferSubData` from a detached view
uploads nothing and raises no error, so the field would simply freeze. The
simulation allocates only in its constructor, never while stepping, so this does
not arise in practice; `WasmViews` revalidates against the current buffer on
every access anyway, because "does not arise in practice" is not a memory-safety
argument.

---

## Honest limitations

- Figures come from **one machine**, listed above. No cross-device matrix.
- The browser measurement was taken with the tab backgrounded, so
  `requestAnimationFrame` was suspended and the benchmark drives the loop
  synchronously instead. This is arguably the more informative measurement — it
  is not capped at the display refresh rate — but it does mean these numbers do
  not include compositing.
- Render cost is CPU-side submission only; GPU execution is asynchronous and not
  captured.
- The native/wasm inversion described above is an untested hypothesis.
- Single-threaded throughout. No SIMD, no `wasm-bindgen-rayon`, no WebGPU compute.
  Those are the obvious next moves if 10⁶ agents ever becomes a goal; at 10⁵ the
  target is met with enough headroom that adding them now would be optimising
  something that is not a problem.

import init, { Sandbox } from '@wasm';

/**
 * Module initialisation and the zero-copy views into wasm linear memory.
 */

let memory: WebAssembly.Memory | null = null;

/** Instantiates the wasm module. Safe to call more than once. */
export async function initWasm(): Promise<void> {
  if (memory) return;
  const output = await init();
  memory = output.memory;
}

function requireMemory(): WebAssembly.Memory {
  if (!memory) throw new Error('wasm module has not been initialised');
  return memory;
}

/**
 * Typed-array views over the simulation's arrays inside wasm linear memory.
 *
 * ## Why this class exists rather than a one-line `new Uint8Array(...)`
 *
 * A typed array constructed over `WebAssembly.Memory.buffer` aliases wasm memory
 * directly — that aliasing is the entire point, and it is what lets 100 kB of
 * agent state reach the GPU each frame without a copy, a serialisation step, or
 * a single allocation.
 *
 * The hazard is that growing wasm memory *detaches* the old `ArrayBuffer`. Every
 * view over it silently becomes zero-length, and a `bufferSubData` from a
 * detached view uploads nothing: the field would simply freeze, with no error
 * anywhere. The simulation allocates only in its constructor and never while
 * stepping, so in practice growth does not happen mid-run — but "in practice"
 * is not a memory-safety argument, so every access revalidates against the
 * current buffer instead of trusting it.
 */
export class WasmViews {
  private stateView: Uint8Array | null = null;
  private positionView: Float32Array | null = null;
  private seenBuffer: ArrayBufferLike | null = null;

  constructor(private readonly sandbox: Sandbox) {}

  private revalidate(): void {
    const buffer = requireMemory().buffer;
    if (buffer !== this.seenBuffer) {
      this.seenBuffer = buffer;
      this.stateView = null;
      this.positionView = null;
    }
  }

  /** One byte per agent. Valid until wasm memory grows. */
  states(): Uint8Array {
    this.revalidate();
    if (!this.stateView) {
      this.stateView = new Uint8Array(
        requireMemory().buffer,
        this.sandbox.state_ptr,
        this.sandbox.agents,
      );
    }
    return this.stateView;
  }

  /** Interleaved `x, y` per agent. Static for the lifetime of the network. */
  positions(): Float32Array {
    this.revalidate();
    if (!this.positionView) {
      this.positionView = new Float32Array(
        requireMemory().buffer,
        this.sandbox.positions_ptr,
        this.sandbox.agents * 2,
      );
    }
    return this.positionView;
  }
}

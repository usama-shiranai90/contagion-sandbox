import { STATE_COLORS, STATE_COUNT, STATE_DEPTH } from './palette';

/**
 * WebGL2 point-sprite renderer for the agent field.
 *
 * ## Why raw WebGL2 and one draw call
 *
 * Canvas2D collapses well below the target agent count — 100,000 `arc()` calls
 * per frame is nowhere near a 16 ms budget — and SVG is worse. This draws the
 * entire population in a single `drawArrays(POINTS)` with two vertex buffers,
 * one of which is uploaded once and never touched again.
 *
 * A wrapper such as `regl` would abstract a GL surface that amounts to about
 * eighty lines: two buffers, one program, one draw. The dependency would cost
 * more than it saves.
 *
 * ## The per-frame budget
 *
 * Only the state buffer changes between frames — one byte per agent, 100 kB at
 * full population. It arrives as a `Uint8Array` view over wasm linear memory and
 * goes straight into `bufferSubData`. Nothing is serialised, nothing is boxed,
 * and no per-agent JavaScript object is ever created.
 *
 * Positions are static for the whole run (see `network::build_layout`), so the
 * expensive buffer is uploaded exactly once per network.
 */

const VERTEX_SHADER = `#version 300 es
precision highp float;

layout(location = 0) in vec2 a_position;
layout(location = 1) in uint a_state;

uniform vec4 u_palette[${STATE_COUNT}];
uniform float u_depth[${STATE_COUNT}];
uniform float u_pointSize;

flat out vec4 v_color;

void main() {
  // Agent positions arrive in [0,1] with y increasing downward, matching the
  // layout grid; flip y into clip space so the city reads the same way it is
  // generated.
  vec2 clip = vec2(a_position.x * 2.0 - 1.0, 1.0 - a_position.y * 2.0);
  gl_Position = vec4(clip, u_depth[a_state], 1.0);
  gl_PointSize = u_pointSize;
  v_color = u_palette[a_state];
}
`;

const FRAGMENT_SHADER = `#version 300 es
precision mediump float;

flat in vec4 v_color;
out vec4 outColor;

void main() {
  // Round dots. Discarding rather than blending keeps the draw order-independent
  // and lets the depth test do the layering.
  vec2 offset = gl_PointCoord - vec2(0.5);
  if (dot(offset, offset) > 0.25) discard;
  outColor = v_color;
}
`;

function compile(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('could not create shader');
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`shader compilation failed: ${log}`);
  }
  return shader;
}

function link(gl: WebGL2RenderingContext, vertex: string, fragment: string): WebGLProgram {
  const program = gl.createProgram();
  if (!program) throw new Error('could not create program');
  const vs = compile(gl, gl.VERTEX_SHADER, vertex);
  const fs = compile(gl, gl.FRAGMENT_SHADER, fragment);
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  // The shaders are reachable only through the program once attached.
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw new Error(`program link failed: ${log}`);
  }
  return program;
}

/** Timing for the most recent frame, in milliseconds. */
export interface RenderTimings {
  /** `bufferSubData` of the state array. */
  upload: number;
  /** Draw call submission. */
  draw: number;
}

export class AgentRenderer {
  private readonly gl: WebGL2RenderingContext;
  private readonly program: WebGLProgram;
  private readonly vao: WebGLVertexArrayObject;
  private readonly positionBuffer: WebGLBuffer;
  private readonly stateBuffer: WebGLBuffer;
  private readonly uPointSize: WebGLUniformLocation;

  private agentCount = 0;
  private pointSize = 2;
  private disposed = false;

  readonly timings: RenderTimings = { upload: 0, draw: 0 };

  constructor(private readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: true,
      // The field is redrawn in full every frame, so there is nothing to
      // preserve and asking the driver to keep it costs a copy.
      preserveDrawingBuffer: false,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL2 is not available in this browser');
    this.gl = gl;

    this.program = link(gl, VERTEX_SHADER, FRAGMENT_SHADER);
    gl.useProgram(this.program);

    const paletteLocation = gl.getUniformLocation(this.program, 'u_palette');
    const depthLocation = gl.getUniformLocation(this.program, 'u_depth');
    const pointSizeLocation = gl.getUniformLocation(this.program, 'u_pointSize');
    if (!paletteLocation || !depthLocation || !pointSizeLocation) {
      throw new Error('shader uniforms missing');
    }
    this.uPointSize = pointSizeLocation;

    const palette = new Float32Array(STATE_COUNT * 4);
    STATE_COLORS.forEach((color, i) => {
      palette.set([color[0], color[1], color[2], 1], i * 4);
    });
    gl.uniform4fv(paletteLocation, palette);
    gl.uniform1fv(depthLocation, new Float32Array(STATE_DEPTH));

    const vao = gl.createVertexArray();
    const positionBuffer = gl.createBuffer();
    const stateBuffer = gl.createBuffer();
    if (!vao || !positionBuffer || !stateBuffer) throw new Error('could not allocate GL objects');
    this.vao = vao;
    this.positionBuffer = positionBuffer;
    this.stateBuffer = stateBuffer;

    gl.bindVertexArray(vao);

    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, stateBuffer);
    gl.enableVertexAttribArray(1);
    // Integer attribute, not a normalised float: the shader indexes the palette
    // with it directly.
    gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_BYTE, 0, 0);

    gl.bindVertexArray(null);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.BLEND);
    gl.clearColor(0.05, 0.06, 0.07, 1);
  }

  /**
   * Uploads the static agent positions and sizes the state buffer.
   *
   * Called once per generated network. `positions` is interleaved `x, y` in
   * [0,1], two floats per agent.
   */
  setPositions(positions: Float32Array): void {
    const gl = this.gl;
    this.agentCount = positions.length / 2;

    gl.bindBuffer(gl.ARRAY_BUFFER, this.positionBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);

    // Allocate the state buffer once at full size; per-frame updates are
    // `bufferSubData` into this storage and never reallocate.
    gl.bindBuffer(gl.ARRAY_BUFFER, this.stateBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.agentCount, gl.DYNAMIC_DRAW);

    this.updatePointSize();
  }

  /**
   * Pushes the current state array to the GPU.
   *
   * `states` is expected to be a view over wasm linear memory. It is consumed
   * synchronously and never retained, so the caller remains free to discard it
   * if wasm memory grows.
   */
  updateStates(states: Uint8Array): void {
    if (this.disposed || this.agentCount === 0) return;
    const gl = this.gl;
    const started = performance.now();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.stateBuffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, states, 0, this.agentCount);
    this.timings.upload = performance.now() - started;
  }

  /** Matches the drawing buffer to the canvas's CSS size and pixel ratio. */
  resize(): void {
    if (this.disposed) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
    const height = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.updatePointSize();
    }
  }

  /**
   * Chooses a dot size that fills the viewport without turning it into a solid
   * block: roughly the square root of the pixels available per agent.
   */
  private updatePointSize(): void {
    const pixels = this.canvas.width * this.canvas.height;
    if (this.agentCount === 0 || pixels === 0) return;
    const perAgent = Math.sqrt(pixels / this.agentCount);
    this.pointSize = Math.min(9, Math.max(1.5, perAgent * 0.85));
  }

  draw(): void {
    if (this.disposed || this.agentCount === 0) return;
    const gl = this.gl;
    const started = performance.now();

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.useProgram(this.program);
    gl.uniform1f(this.uPointSize, this.pointSize);
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.POINTS, 0, this.agentCount);
    gl.bindVertexArray(null);

    this.timings.draw = performance.now() - started;
  }

  dispose(): void {
    if (this.disposed) return;
    const gl = this.gl;
    gl.deleteBuffer(this.positionBuffer);
    gl.deleteBuffer(this.stateBuffer);
    gl.deleteVertexArray(this.vao);
    gl.deleteProgram(this.program);
    this.disposed = true;
  }
}

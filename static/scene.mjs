/**
 * The 3D stage: a point-cloud sphere that breathes with whatever audio is
 * actually moving right now.
 *
 * Hand-written WebGL2 on purpose — the page's CSP is script-src 'self' and the
 * whole app has to work with no network, so no CDN three.js. One buffer, one
 * draw call, additive blending.
 *
 * It is driven, not animated: `input` is the live microphone level and `output`
 * is the live RMS of the audio being played back, so the sphere ripples in step
 * with a real voice in either direction.
 */

const SPHERE_POINTS = 5200;
const RING_POINTS = 1100;

const VERTEX = `#version 300 es
precision highp float;

in vec3 basis;      // unit-sphere direction, or ring direction
in vec2 traits;     // x: random seed, y: 0 = sphere, 1 = ring

uniform mat4 projection;
uniform mat4 view;
uniform float time;
uniform float input_level;
uniform float output_level;
uniform float energy;       // whichever side is currently speaking
uniform float dpr;
uniform float pixel_scale;  // canvas height / reference height

out float v_glow;
out float v_depth;

void main() {
  float seed = traits.x;
  float isRing = traits.y;

  // Travelling waves over the surface. Amplitude follows live audio, so the
  // sphere is calm in silence and turbulent when someone is actually talking.
  float wave = sin(time * 1.1 + basis.y * 5.0 + seed * 6.2831)
             + sin(time * 1.7 - basis.x * 4.0 + seed * 3.1415) * 0.6
             + sin(time * 0.6 + basis.z * 3.0) * 0.4;

  float breathe = 0.035 * sin(time * 0.9 + seed);
  float reactive = wave * (0.018 + energy * 0.115);
  float radius = 1.0 + breathe + reactive;

  vec3 position = basis * radius;

  // The ring is a flat halo that tilts and spins around the sphere.
  if (isRing > 0.5) {
    float spin = time * 0.35;
    float wobble = 0.16 * sin(time * 1.3 + seed * 6.0) * (0.35 + energy * 2.2);
    // 'flat' is a reserved interpolation qualifier in GLSL ES 3.00.
    vec3 halo = vec3(basis.x, wobble, basis.z) * (1.38 + energy * 0.2);
    position = vec3(
      halo.x * cos(spin) - halo.z * sin(spin),
      halo.y,
      halo.x * sin(spin) + halo.z * cos(spin));
    position.y += position.x * 0.22;   // tilt
  }

  vec4 eye = view * vec4(position, 1.0);
  gl_Position = projection * eye;

  float size = isRing > 0.5 ? 2.3 : 3.4;
  gl_PointSize = dpr * pixel_scale * size * (3.0 / max(0.25, -eye.z));

  v_glow = clamp(abs(reactive) * 6.0 + energy * 0.9 + 0.12, 0.0, 1.6);
  v_depth = clamp((-eye.z - 2.0) / 3.0, 0.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;

in float v_glow;
in float v_depth;

uniform vec3 base_color;
uniform vec3 hot_color;
uniform float opacity;

out vec4 fragment;

void main() {
  vec2 offset = gl_PointCoord - 0.5;
  float distance = length(offset);
  if (distance > 0.5) discard;

  float falloff = smoothstep(0.5, 0.0, distance);
  vec3 color = mix(base_color, hot_color, clamp(v_glow, 0.0, 1.0));
  float depthFade = mix(1.0, 0.28, v_depth);
  fragment = vec4(color, falloff * falloff * opacity * depthFade);
}`;

const PALETTE = {
  idle:      { base: [0.40, 0.46, 0.58], hot: [0.62, 0.70, 0.84] },
  listening: { base: [0.24, 0.84, 0.74], hot: [0.74, 1.00, 0.93] },
  thinking:  { base: [0.94, 0.72, 0.26], hot: [1.00, 0.92, 0.62] },
  speaking:  { base: [0.95, 0.44, 0.66], hot: [1.00, 0.76, 0.89] },
};

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(shader) || 'shader failed to compile');
  }
  return shader;
}

/** Evenly spread points over a sphere; no clumping at the poles. */
function fibonacciSphere(count) {
  const points = new Float32Array(count * 3);
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    const y = 1 - (i / (count - 1)) * 2;
    const radius = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = golden * i;
    points[i * 3] = Math.cos(theta) * radius;
    points[i * 3 + 1] = y;
    points[i * 3 + 2] = Math.sin(theta) * radius;
  }
  return points;
}

function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2);
  const range = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * range, -1,
    0, 0, 2 * far * near * range, 0]);
}

/** Camera at distance `d`, yawed and pitched, looking at the origin. */
function orbitView(distance, yaw, pitch) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  // view = translate(0,0,-d) * rotateX(pitch) * rotateY(yaw)
  return new Float32Array([
    cy, sp * sy, -cp * sy, 0,
    0, cp, sp, 0,
    sy, -sp * cy, cp * cy, 0,
    0, 0, -distance, 1]);
}

export class Scene {
  /** Returns null when WebGL2 is unavailable, so the caller can fall back. */
  static create(canvas, options) {
    const gl = canvas.getContext('webgl2', {
      alpha: true, antialias: true, depth: false,
      premultipliedAlpha: false, powerPreference: 'low-power',
    });
    if (!gl) return null;
    try {
      return new Scene(canvas, gl, options);
    } catch (error) {
      console.warn('3D stage unavailable:', error.message);
      return null;
    }
  }

  constructor(canvas, gl, { reducedMotion = false, sampleOutput = null } = {}) {
    this.canvas = canvas;
    this.gl = gl;
    this.reducedMotion = reducedMotion;
    this.sampleOutput = sampleOutput;   // pulled every frame; see render()
    this.phase = 'idle';
    this.input = 0;
    this.output = 0;
    this.smoothInput = 0;
    this.smoothOutput = 0;
    this.pointer = { x: 0, y: 0, targetX: 0, targetY: 0 };
    this.running = false;
    this.time = 0;
    this.lastFrame = 0;

    const program = gl.createProgram();
    gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(program) || 'program failed to link');
    }
    this.program = program;

    const total = SPHERE_POINTS + RING_POINTS;
    const basis = new Float32Array(total * 3);
    const traits = new Float32Array(total * 2);
    basis.set(fibonacciSphere(SPHERE_POINTS), 0);
    for (let i = 0; i < SPHERE_POINTS; i++) {
      traits[i * 2] = Math.random();
      traits[i * 2 + 1] = 0;
    }
    for (let i = 0; i < RING_POINTS; i++) {
      const index = SPHERE_POINTS + i;
      const angle = (i / RING_POINTS) * Math.PI * 2;
      basis[index * 3] = Math.cos(angle);
      basis[index * 3 + 1] = 0;
      basis[index * 3 + 2] = Math.sin(angle);
      traits[index * 2] = Math.random();
      traits[index * 2 + 1] = 1;
    }

    this.count = total;
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    this.bind(basis, 'basis', 3);
    this.bind(traits, 'traits', 2);
    gl.bindVertexArray(null);

    this.uniforms = Object.fromEntries(
      ['projection', 'view', 'time', 'input_level', 'output_level', 'energy',
       'dpr', 'pixel_scale', 'base_color', 'hot_color', 'opacity']
        .map(name => [name, gl.getUniformLocation(program, name)]));

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);   // additive: overlapping points glow

    // The canvas sits behind the UI with pointer-events: none, so parallax has
    // to come from the window.
    this.onPointer = event => {
      this.pointer.targetX = (event.clientX / Math.max(1, innerWidth) - 0.5) * 2;
      this.pointer.targetY = (event.clientY / Math.max(1, innerHeight) - 0.5) * 2;
    };
    this.onLeave = () => { this.pointer.targetX = 0; this.pointer.targetY = 0; };
    addEventListener('pointermove', this.onPointer, { passive: true });
    addEventListener('pointerleave', this.onLeave);
  }

  bind(data, name, size) {
    const { gl, program } = this;
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const location = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
  }

  setPhase(phase) {
    if (PALETTE[phase]) this.phase = phase;
  }

  /** Live levels, 0..1. Called as often as audio data arrives. */
  setLevels(input, output) {
    if (Number.isFinite(input)) this.input = Math.min(1, Math.max(0, input));
    if (Number.isFinite(output)) this.output = Math.min(1, Math.max(0, output));
  }

  resize() {
    const { canvas, gl } = this;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const height = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      gl.viewport(0, 0, width, height);
    }
    return dpr;
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.lastFrame = performance.now();
    const frame = now => {
      if (!this.running) return;
      this.handle = requestAnimationFrame(frame);
      // Two CPU-bound models share this machine. A stage nobody is watching
      // move should not compete with them, so idle renders at half rate.
      const budget = this.phase === 'idle' ? 1000 / 30 : 1000 / 60;
      if (now - this.lastFrame < budget - 1) return;
      this.render(now);
    };
    this.handle = requestAnimationFrame(frame);
  }

  stop() {
    this.running = false;
    cancelAnimationFrame(this.handle);
  }

  render(now) {
    const { gl } = this;
    const delta = Math.min(0.1, (now - this.lastFrame) / 1000);
    this.lastFrame = now;
    if (this.sampleOutput) this.output = this.sampleOutput();
    if (!this.reducedMotion) this.time += delta;

    // Ease everything: raw levels arrive in steps and would look jittery.
    const ease = (current, target, rate) => current + (target - current) * Math.min(1, delta * rate);
    this.smoothInput = ease(this.smoothInput, this.input, 9);
    this.smoothOutput = ease(this.smoothOutput, this.output, 9);
    this.pointer.x = ease(this.pointer.x, this.pointer.targetX, 4);
    this.pointer.y = ease(this.pointer.y, this.pointer.targetY, 4);

    const dpr = this.resize();
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);

    // Whichever direction is live drives the turbulence.
    const energy = this.phase === 'speaking'
      ? this.smoothOutput * 0.95
      : (this.phase === 'thinking' ? 0.22 : this.smoothInput * 1.15);

    const yaw = this.reducedMotion ? 0.4 : this.time * 0.18 + this.pointer.x * 0.5;
    const pitch = -0.22 + this.pointer.y * 0.35;
    const palette = PALETTE[this.phase] || PALETTE.idle;

    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);

    gl.uniformMatrix4fv(this.uniforms.projection, false,
      perspective(0.9, aspect, 0.1, 40));
    gl.uniformMatrix4fv(this.uniforms.view, false,
      orbitView(3.55 - Math.min(0.3, energy * 0.35), yaw, pitch));
    gl.uniform1f(this.uniforms.time, this.time);
    gl.uniform1f(this.uniforms.input_level, this.smoothInput);
    gl.uniform1f(this.uniforms.output_level, this.smoothOutput);
    gl.uniform1f(this.uniforms.energy, Math.min(1, energy));
    gl.uniform1f(this.uniforms.dpr, dpr);
    gl.uniform1f(this.uniforms.pixel_scale,
      Math.max(0.65, Math.min(2.2, (this.canvas.height / dpr) / 300)));
    gl.uniform3fv(this.uniforms.base_color, palette.base);
    gl.uniform3fv(this.uniforms.hot_color, palette.hot);
    gl.uniform1f(this.uniforms.opacity, this.phase === 'idle' ? 0.7 : 1.0);

    gl.drawArrays(gl.POINTS, 0, this.count);
    gl.bindVertexArray(null);
  }

  destroy() {
    this.stop();
    removeEventListener('pointermove', this.onPointer);
    removeEventListener('pointerleave', this.onLeave);
  }
}

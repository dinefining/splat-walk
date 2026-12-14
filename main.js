// Splat Walk: a live Gaussian-splat world painted by your phone's camera.
// WebXR immersive-ar + depth-sensing (cpu) + camera-access, rendered with three.js.

import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js';

// ---------------------------------------------------------------------------
// Settings. The first three are the ones to tune (see README).
// ---------------------------------------------------------------------------
const CONFIG = {
  CAPTURE_HZ: 10,          // captures per second (rendering always runs at full rate)
  SAMPLES_ACROSS: 48,      // sample spacing: grid columns across the short side of the view
  VOXEL: 0.02,             // dedup voxel size in metres

  MIN_DEPTH: 0.15,         // metres
  MAX_DEPTH: 4.0,          // metres; farther samples are skipped
  MAX_SPLATS: 300000,
  COLOR_SIZE: 256,         // long side (px) of the camera image read back for colours
  SPLAT_OVERLAP: 0.8,      // splat radius as a fraction of sample spacing
  CONTOUR_STRETCH: 2.2,    // 'contour' look: how far splats stretch along image edges
  RENDER_SCALE: 1.0,       // 'soft' look: resolution of the blend buffers (lower = faster, blurrier)
  TORCH_RADIUS: 0.17,      // torch beam radius, fraction of screen height
  MEMORY_SECONDS: 60,      // how long memory mode takes to fully soften a splat
  STILL_CARVE_PER_CAPTURE: 25000, // still mode: splats checked against free space per capture
  STILL_COLOR_TOL: 70,     // still mode: colour change (sum of |dRGB|) that counts as "moved"
  SCATTER_RADIUS: 0.45,    // metres: how far around the phone splats get pushed aside
  SCATTER_HEAL: 1.6,       // seconds: how fast the hole you leave behind fills back in
  TRAIL_SPACING: 0.22,     // metres between remembered phone positions (the tunnel you walk)
  FALL_SECONDS: 2.2,       // gravity: time for everything to hit the floor
  RISE_SECONDS: 1.8,       // gravity off: time to fly back into place
  STATUE_DENSITY: 1.6,     // statues sample this much finer than normal captures
  DEPTH_FLIP_Y: false,     // flip if geometry appears mirrored top/bottom
  CAMERA_FLIP_Y: false,    // flip if colours appear mirrored top/bottom
};

const MODES = ['accumulate', 'memory', 'torch', 'still'];
const M_MEMORY = 1, M_TORCH = 2, M_STILL = 3;

// look = splat shape. shape id 0 = soft gaussian, 1 = round dot, 2 = square,
// 3 = contour (ellipses lying on the surface, stretched along image edges).
const LOOKS = [
  { name: 'contour', shape: 3, size: 1.2 },
  { name: 'dots', shape: 1, size: 0.62 },
  { name: 'pixels', shape: 2, size: 0.62 },
  { name: 'soft', shape: 0, size: 1.0 },
];
// colour = where each splat's colour comes from.
const COLOURS = ['true colour', 'time', 'depth', 'height', 'gradient map'];

// ---------------------------------------------------------------------------
// DOM
// ---------------------------------------------------------------------------
const $ = (id) => document.getElementById(id);
const appEl = $('app');
const startEl = $('start');
const hudEl = $('hud');
const startBtn = $('startBtn');
const startSave = $('startSave');
const unsupportedEl = $('unsupported');
const lineEl = $('line');
const readoutEl = $('readout');
const modeBtn = $('modeBtn');
const lookBtn = $('lookBtn');
const colourBtn = $('colourBtn');
const eyeBtn = $('eyeBtn');
const clearBtn = $('clearBtn');
const saveBtn = $('saveBtn');
const saveMenu = $('saveMenu');
const torchEl = $('torch');
const toastEl = $('toast');
const infoEl = $('info');
const statueBtn = $('statueBtn');
const gravityBtn = $('gravityBtn');
const scatterBtn = $('scatterBtn');
const flashEl = $('flash');

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
let mode = 0;
let look = 0;
let colour = 0;
let feedOn = true;
let paused = false;          // tap-and-hold
let sizeScale = 1;           // pinch
let inXR = false;
let trackingLost = false;
let snapRequested = false;
let statueRequested = false;
let statueCap = false;       // true while capture() is freezing a statue
let statues = 0;
let scatterOn = true;
let scatterLevel = 1;        // eases toggling on/off
let fall = 0, fallTarget = 0; // gravity: 0 = in place, 1 = on the floor
let lastFrameNow = 0;

let session = null;
let refSpace = null;
let binding = null;
let depthFormat = 'luminance-alpha';
let lastCaptureT = -1e9;
let lastHudT = 0;
const T0 = performance.now();
const clockNow = () => (performance.now() - T0) / 1000;

// ---------------------------------------------------------------------------
// Splat store (typed arrays, no per-frame allocation)
// ---------------------------------------------------------------------------
const MAX = CONFIG.MAX_SPLATS;
const sPos = new Float32Array(MAX * 3);
const sCol = new Uint8Array(MAX * 4);
const sMisc = new Float32Array(MAX * 4);   // radius (0 = dead), time, stability, seed
const sAxA = new Float32Array(MAX * 3);    // splat axis along the contour (world, length = radius)
const sAxB = new Float32Array(MAX * 3);    // splat axis across it
const sCount = new Uint8Array(MAX);        // colour samples averaged
const sKey = new Float64Array(MAX);
const sHome = new Int32Array(MAX);
const freeList = new Int32Array(MAX);
let freeTop = 0;
let high = 0;    // high-water mark = instance count
let live = 0;
let ring = 0;    // recycle cursor when full (creation order = oldest first)

// Voxel hash: open addressing, linear probing, backward-shift deletion.
const HBITS = 20, HSIZE = 1 << HBITS, HMASK = HSIZE - 1;
const hKey = new Float64Array(HSIZE);
const hVal = new Int32Array(HSIZE).fill(-1);
const hHome = new Int32Array(HSIZE);
const VOFF = 65536, VSPAN = 131072;   // 17 bits per axis: ±65536 voxels

function hFind(key, home) {
  let i = home;
  for (;;) {
    const v = hVal[i];
    if (v === -1 || hKey[i] === key) return i;
    i = (i + 1) & HMASK;
  }
}

function hRemoveAt(slot) {
  let i = slot, j = slot;
  for (;;) {
    j = (j + 1) & HMASK;
    if (hVal[j] === -1) break;
    const k = hHome[j];
    const stays = i <= j ? (i < k && k <= j) : (i < k || k <= j);
    if (stays) continue;
    hKey[i] = hKey[j]; hVal[i] = hVal[j]; hHome[i] = hHome[j];
    i = j;
  }
  hVal[i] = -1;
}

function unlinkSplat(idx) {
  if (sKey[idx] < 0) return;               // statue: never in the hash
  const slot = hFind(sKey[idx], sHome[idx]);
  if (hVal[slot] === idx) hRemoveAt(slot);
}

// Dirty tracking in chunks so only changed ranges are uploaded.
const CHUNK = 2048;
const NCHUNKS = Math.ceil(MAX / CHUNK);
const dirty = new Uint8Array(NCHUNKS);
let anyDirty = false;
function markDirty(i) { dirty[(i / CHUNK) | 0] = 1; anyDirty = true; }

function killSplat(idx) {
  unlinkSplat(idx);
  sMisc[idx * 4] = 0;
  freeList[freeTop++] = idx;
  live--;
  markDirty(idx);
}

function allocSplat() {
  if (freeTop > 0) return freeList[--freeTop];
  if (high < MAX) return high++;
  const idx = ring;                       // full: recycle the oldest
  ring = (ring + 1) % MAX;
  if (sMisc[idx * 4] > 0) { unlinkSplat(idx); live--; }
  return idx;
}

const INV_VOXEL = 1 / CONFIG.VOXEL;

function addSample(x, y, z, r, g, b, radius, ax, ay, az, bx, by, bz, now) {
  const ix = Math.floor(x * INV_VOXEL), iy = Math.floor(y * INV_VOXEL), iz = Math.floor(z * INV_VOXEL);
  if (ix <= -VOFF || ix >= VOFF || iy <= -VOFF || iy >= VOFF || iz <= -VOFF || iz >= VOFF) return;
  const home = (Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663) ^ Math.imul(iz, 83492791)) & HMASK;
  const key = ((ix + VOFF) * VSPAN + (iy + VOFF)) * VSPAN + (iz + VOFF);

  let slot = hFind(key, home);
  let idx = hVal[slot];
  if (idx !== -1) {
    // Occupied voxel: running average colour + position, refresh time.
    const n = Math.min(sCount[idx] + 1, 12);
    sCount[idx] = n;
    const c4 = idx * 4, p3 = idx * 3;
    const dr = r - sCol[c4], dg = g - sCol[c4 + 1], db = b - sCol[c4 + 2];
    sCol[c4] = sCol[c4] + dr / n + 0.5;
    sCol[c4 + 1] = sCol[c4 + 1] + dg / n + 0.5;
    sCol[c4 + 2] = sCol[c4 + 2] + db / n + 0.5;
    sPos[p3] += (x - sPos[p3]) / n;
    sPos[p3 + 1] += (y - sPos[p3 + 1]) / n;
    sPos[p3 + 2] += (z - sPos[p3 + 2]) / n;
    sMisc[c4] = sMisc[c4] * 0.85 + radius * 0.15;
    sMisc[c4 + 1] = now;
    // blend axes (a splat's axis and its negative are the same shape, so align signs first)
    const sa = sAxA[p3] * ax + sAxA[p3 + 1] * ay + sAxA[p3 + 2] * az < 0 ? -0.3 : 0.3;
    const sb = sAxB[p3] * bx + sAxB[p3 + 1] * by + sAxB[p3 + 2] * bz < 0 ? -0.3 : 0.3;
    sAxA[p3] = sAxA[p3] * 0.7 + ax * sa; sAxA[p3 + 1] = sAxA[p3 + 1] * 0.7 + ay * sa; sAxA[p3 + 2] = sAxA[p3 + 2] * 0.7 + az * sa;
    sAxB[p3] = sAxB[p3] * 0.7 + bx * sb; sAxB[p3 + 1] = sAxB[p3 + 1] * 0.7 + by * sb; sAxB[p3 + 2] = sAxB[p3 + 2] * 0.7 + bz * sb;
    const diff = (dr < 0 ? -dr : dr) + (dg < 0 ? -dg : dg) + (db < 0 ? -db : db);
    const st = sMisc[c4 + 2];
    sMisc[c4 + 2] = diff < CONFIG.STILL_COLOR_TOL ? Math.min(1, st + 0.12) : Math.max(0.02, st - 0.3);
    markDirty(idx);
    return;
  }

  idx = allocSplat();
  slot = hFind(key, home);      // eviction may have shifted the table
  hKey[slot] = key; hVal[slot] = idx; hHome[slot] = home;
  sKey[idx] = key; sHome[idx] = home;
  const c4 = idx * 4, p3 = idx * 3;
  sPos[p3] = x; sPos[p3 + 1] = y; sPos[p3 + 2] = z;
  sAxA[p3] = ax; sAxA[p3 + 1] = ay; sAxA[p3 + 2] = az;
  sAxB[p3] = bx; sAxB[p3 + 1] = by; sAxB[p3 + 2] = bz;
  sCol[c4] = r; sCol[c4 + 1] = g; sCol[c4 + 2] = b; sCol[c4 + 3] = 255;
  sMisc[c4] = radius; sMisc[c4 + 1] = now; sMisc[c4 + 2] = 0.25; sMisc[c4 + 3] = Math.random();
  sCount[idx] = 1;
  live++;
  markDirty(idx);
}

// Statue splats skip the voxel hash, so new captures never merge into them,
// fade them (memory) or carve them (still). Stability 2 marks them.
function addStatue(x, y, z, r, g, b, radius, ax, ay, az, bx, by, bz, now) {
  const idx = allocSplat();
  sKey[idx] = -1;
  const c4 = idx * 4, p3 = idx * 3;
  sPos[p3] = x; sPos[p3 + 1] = y; sPos[p3 + 2] = z;
  sAxA[p3] = ax; sAxA[p3 + 1] = ay; sAxA[p3 + 2] = az;
  sAxB[p3] = bx; sAxB[p3 + 1] = by; sAxB[p3 + 2] = bz;
  sCol[c4] = r; sCol[c4 + 1] = g; sCol[c4 + 2] = b; sCol[c4 + 3] = 255;
  sMisc[c4] = radius; sMisc[c4 + 1] = now; sMisc[c4 + 2] = 2; sMisc[c4 + 3] = Math.random();
  sCount[idx] = 1;
  live++;
  markDirty(idx);
}

function clearAll() {
  statues = 0;
  hVal.fill(-1);
  high = 0; live = 0; ring = 0; freeTop = 0; carveCursor = 0;
  dirty.fill(0); anyDirty = false;
  if (splatGeo) splatGeo.instanceCount = 0;
}

// ---------------------------------------------------------------------------
// Graphics setup
// ---------------------------------------------------------------------------
let canvas, gl, renderer;
let splatGeo, posAttr, colAttr, miscAttr, axAAttr, axBAttr;
let splatScene, splatMesh, splatCam, softMat, opaqueMat;
let compScene, compMat, orthoCam;
let oitRT = null, useOIT = false;
let xrRT;
const uniforms = {
  uNow: { value: 0 },
  uScale: { value: 1 },
  uMode: { value: 0 },
  uPx: { value: 500 },
  uMemory: { value: CONFIG.MEMORY_SECONDS },
  uShape: { value: 1 },
  uShapeSize: { value: 1 },
  uColour: { value: 0 },
  uFall: { value: 0 },
  uFloor: { value: -1.4 },
  uScatterR: { value: CONFIG.SCATTER_RADIUS },
  uTrail: { value: Array.from({ length: 12 }, () => new THREE.Vector4()) },
  uTrailBound: { value: new THREE.Vector4() },
};

const SPLAT_VS = /* glsl */`
precision highp float;
uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform float uNow, uScale, uMode, uPx, uMemory, uShapeSize, uColour, uShape;
uniform float uFall, uFloor, uScatterR;
uniform vec4 uTrail[12];     // recent phone positions (xyz) and how hard each still pushes (w)
uniform vec4 uTrailBound;    // sphere around the whole trail: most splats skip the loop
in vec3 position;
in vec3 iPos;
in vec3 iAxA;
in vec3 iAxB;
in vec4 iCol;
in vec4 iMisc;
out vec2 vC;
out vec3 vCol;
out float vA;
out float vSharp;
out float vZ;
out float vSeed;
out float vSoft;

// gradient map: deep indigo -> violet -> rose -> amber -> cream
vec3 grad(float t) {
  t = clamp(t, 0.0, 1.0) * 4.0;
  vec3 c0 = vec3(0.04, 0.03, 0.20), c1 = vec3(0.42, 0.12, 0.50), c2 = vec3(0.89, 0.27, 0.42);
  vec3 c3 = vec3(1.00, 0.70, 0.36), c4 = vec3(1.00, 0.96, 0.84);
  if (t < 1.0) return mix(c0, c1, t);
  if (t < 2.0) return mix(c1, c2, t - 1.0);
  if (t < 3.0) return mix(c2, c3, t - 2.0);
  return mix(c3, c4, t - 3.0);
}
// cyclic version: runs up the gradient and back down, so it can loop forever
vec3 gradLoop(float t) { return grad(0.5 - 0.5 * cos(6.2831853 * t)); }

void main() {
  vC = position.xy; vCol = iCol.rgb; vA = 0.0; vSharp = 4.0; vZ = 1.0; vSeed = iMisc.w; vSoft = 0.0;
  float size = iMisc.x;
  if (size <= 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  float age = max(uNow - iMisc.y, 0.0);
  float stab = iMisc.z;
  float seed = iMisc.w;
  float grow = uScale * uShapeSize;
  float a = 0.9;
  float sharp = 4.0;
  vec3 p = iPos;
  vec3 A = iAxA, B = iAxB;
  bool statue = stab > 1.5;

  // gravity: each splat drops (accelerating) to the floor after a random delay,
  // spreading outward like poured sand and lying flat when it lands.
  // Going back, the same curve runs in reverse: a fast launch, a soft arrival.
  if (uFall > 0.0) {
    float s = clamp((uFall - seed * 0.55) / 0.45, 0.0, 1.0);
    float s2 = s * s;
    float land = min(uFloor + 0.04 * fract(seed * 91.7), p.y);
    float h = p.y - land;
    float ang = seed * 43.98;
    vec2 spread = vec2(cos(ang), sin(ang)) * h * 0.25 * fract(seed * 37.3);
    p = vec3(p.x + spread.x * s2, mix(p.y, land, s2), p.z + spread.y * s2);
    vec3 fa = vec3(A.x, 0.0, A.z);
    float la = length(A), lb = length(B);
    fa = dot(fa, fa) > 1e-8 ? normalize(fa) : vec3(cos(ang), 0.0, sin(ang));
    A = mix(A, fa * la, s);
    B = mix(B, cross(vec3(0.0, 1.0, 0.0), fa) * lb, s);
  }

  // scatter: the phone (and where it was a moment ago) pushes splats out of the way;
  // as those remembered positions fade, the splats drift back home.
  if (uTrailBound.w > 0.0) {
    vec3 q = p - uTrailBound.xyz;
    if (dot(q, q) < uTrailBound.w * uTrailBound.w) {
      vec3 disp = vec3(0.0);
      vec3 jit = fract(vec3(seed * 53.1, seed * 17.3, seed * 29.9));
      for (int k = 0; k < 12; k++) {
        vec4 tp = uTrail[k];
        if (tp.w <= 0.0) continue;
        vec3 d = p - tp.xyz;
        float dist = length(d);
        float f = 1.0 - dist / uScatterR;
        if (f <= 0.0) continue;
        vec3 n = d / max(dist, 1e-3);
        vec3 sw = cross(n, vec3(0.0, 1.0, 0.0));
        disp += (n * (0.7 + 0.3 * jit.x) + sw * (jit.y - 0.5) * 1.4 + vec3(0.0, (jit.z - 0.4) * 0.7, 0.0))
              * f * uScatterR * tp.w;
      }
      float L = length(disp);
      if (L > 1e-5) {
        float cap = uScatterR * 0.95;
        if (L > cap) disp *= cap / L;
        disp += sin(uNow * vec3(2.3, 3.1, 2.7) + seed * 60.0) * 0.06 * min(L / uScatterR, 1.0) * uScatterR;
        p += disp;
      }
    }
  }

  if (statue) {
    // frozen: ignores memory fade and still-mode doubt
  } else if (uMode > 0.5 && uMode < 1.5) {     // memory: swell and soften with age
    float m = smoothstep(0.0, uMemory, age);
    grow *= 1.0 + 2.6 * m;
    sharp = mix(5.0, 1.3, m);
    a *= mix(1.0, 0.5, m);
    vSoft = m;
  } else if (uMode > 2.5) {                    // still: unconfirmed splats break apart
    float st = smoothstep(0.2, 0.85, stab);
    a *= mix(0.12, 1.0, st);
    grow *= mix(0.45, 1.0, st);
    vec3 h = fract(vec3(seed * 127.1, seed * 311.7, seed * 74.7)) - 0.5;
    p += h * (1.0 - st) * 0.07 * (1.0 + 0.6 * sin(uNow * 7.0 + seed * 50.0));
  }
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  float z = max(-mv.z, 0.01);
  if (uShape > 2.5) {
    // contour: an ellipse lying on the surface, long axis along the image edge
    A *= grow; B *= grow;
    float px = max(length(A), length(B)) * uPx / z;
    if (px < 0.8) { float k = px / 0.8; a *= k; float g = 0.8 / max(px, 1e-4); A *= g; B *= g; }
    gl_Position = projectionMatrix * modelViewMatrix * vec4(p + position.x * A + position.y * B, 1.0);
  } else {
    float s = size * grow;
    float px = s * uPx / z;                      // radius in pixels
    if (px < 0.8) { float k = px / 0.8; a *= k * k; s = 0.8 * z / uPx; }
    mv.xy += position.xy * s;
    gl_Position = projectionMatrix * mv;
  }

  // colour source
  vec3 col = iCol.rgb;
  if (uColour > 0.5 && uColour < 1.5) {          // time: when you last looked, as a looping gradient
    col = gradLoop(iMisc.y / 30.0);
  } else if (uColour > 1.5 && uColour < 2.5) {   // depth: distance from the phone right now
    col = grad(1.0 - clamp((z - 0.3) / 3.5, 0.0, 1.0));
  } else if (uColour > 2.5 && uColour < 3.5) {   // height: contour bands every 40 cm
    col = gradLoop(p.y / 0.4);
  } else if (uColour > 3.5) {                    // gradient map of the camera's brightness
    col = grad(dot(iCol.rgb, vec3(0.299, 0.587, 0.114)) * 1.15);
  }
  vCol = col;
  vA = a; vSharp = sharp; vZ = z;
}`;

const SPLAT_FS = /* glsl */`
precision highp float;
uniform float uShape;
in vec2 vC;
in vec3 vCol;
in float vA;
in float vSharp;
in float vZ;
in float vSeed;
in float vSoft;
#ifdef OIT
layout(location = 0) out vec4 oAccum;
layout(location = 1) out vec4 oReveal;
#else
layout(location = 0) out vec4 oColor;
#endif
void main() {
  float r2 = dot(vC, vC);
#ifdef OPAQUE
  // hard-edged shapes, depth-tested, no blending: crisp at any distance.
  // "transparency" (memory fade, still-mode doubt) drops whole splats instead.
  if (uShape < 1.5 && r2 > 1.0) discard;                // dots: circle; pixels: full square
  if (vA < vSeed * 0.9) discard;
  oColor = vec4(vCol, 1.0);
  return;
#endif
  if (r2 > 1.0) discard;
  float a;
  if (uShape > 2.5) {
    // contour: flat solid core with a smooth rim (super-gaussian), so neighbours
    // melt into one surface without the whole thing going blurry
    float r4 = r2 * r2;
    a = vA * mix(exp(-r4 * 4.0), exp(-r2 * 1.6), vSoft);
  } else {
    a = vA * exp(-r2 * vSharp);
  }
  a = min(a, 0.98);
  if (a < 0.003) discard;
#ifdef OIT
  // weighted blended OIT: nearer splats weigh more; revealage stored as -log(1-a), summed
  float w = clamp(1.0 / (0.001 + pow(vZ / 4.0, 4.0)), 0.01, 300.0);
  oAccum = vec4(vCol * a, a) * w;
  oReveal = vec4(-log(1.0 - a), 0.0, 0.0, 0.0);
#else
  oColor = vec4(vCol * a, a);
#endif
}`;

const COMP_VS = /* glsl */`
precision highp float;
in vec3 position;
out vec2 vUv;
void main() { vUv = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

const COMP_FS = /* glsl */`
precision highp float;
uniform sampler2D tAccum;
uniform sampler2D tReveal;
in vec2 vUv;
layout(location = 0) out vec4 oColor;
void main() {
  vec4 acc = texture(tAccum, vUv);
  float a = 1.0 - exp(-texture(tReveal, vUv).r);
  if (a < 0.003) discard;
  vec3 c = acc.rgb / max(acc.a, 1e-5);
  oColor = vec4(c * a, a);
}`;

function initGraphics() {
  canvas = document.createElement('canvas');
  gl = canvas.getContext('webgl2', {
    xrCompatible: true, alpha: true, antialias: false, depth: false,
    premultipliedAlpha: true, preserveDrawingBuffer: false,
  });
  if (!gl) return false;

  renderer = new THREE.WebGLRenderer({ canvas, context: gl, alpha: true, antialias: false });
  renderer.autoClear = false;
  renderer.xr.enabled = false; // the XR loop is driven by hand (see onFrame)

  useOIT = !!(gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'));

  // Instanced quad geometry.
  splatGeo = new THREE.InstancedBufferGeometry();
  splatGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
    -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0,
  ]), 3));
  splatGeo.setIndex([0, 1, 2, 0, 2, 3]);
  posAttr = new THREE.InstancedBufferAttribute(sPos, 3).setUsage(THREE.DynamicDrawUsage);
  colAttr = new THREE.InstancedBufferAttribute(sCol, 4, true).setUsage(THREE.DynamicDrawUsage);
  miscAttr = new THREE.InstancedBufferAttribute(sMisc, 4).setUsage(THREE.DynamicDrawUsage);
  axAAttr = new THREE.InstancedBufferAttribute(sAxA, 3).setUsage(THREE.DynamicDrawUsage);
  axBAttr = new THREE.InstancedBufferAttribute(sAxB, 3).setUsage(THREE.DynamicDrawUsage);
  splatGeo.setAttribute('iAxA', axAAttr);
  splatGeo.setAttribute('iAxB', axBAttr);
  splatGeo.setAttribute('iPos', posAttr);
  splatGeo.setAttribute('iCol', colAttr);
  splatGeo.setAttribute('iMisc', miscAttr);
  splatGeo.instanceCount = 0;

  // 'soft' look: gaussian splats, order-independent transparency
  softMat = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: SPLAT_VS,
    fragmentShader: SPLAT_FS,
    uniforms,
    defines: useOIT ? { OIT: '' } : {},
    side: THREE.DoubleSide,            // contour splats lie on surfaces, so they can face away
    transparent: true,
    depthTest: false,
    depthWrite: false,
    blending: THREE.CustomBlending,
    blendEquation: THREE.AddEquation,
    blendSrc: THREE.OneFactor,
    blendDst: useOIT ? THREE.OneFactor : THREE.OneMinusSrcAlphaFactor,
  });
  // 'dots' / 'pixels': hard shapes, depth-tested, drawn straight to the screen at full resolution
  opaqueMat = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: SPLAT_VS,
    fragmentShader: SPLAT_FS,
    uniforms,
    defines: { OPAQUE: '' },
    side: THREE.DoubleSide,
    transparent: false,
    depthTest: true,
    depthWrite: true,
    blending: THREE.NoBlending,
  });

  splatMesh = new THREE.Mesh(splatGeo, opaqueMat);
  splatMesh.frustumCulled = false;
  splatMesh.matrixAutoUpdate = false;
  splatScene = new THREE.Scene();
  splatScene.add(splatMesh);

  splatCam = new THREE.PerspectiveCamera();
  splatCam.matrixAutoUpdate = false;
  splatCam.matrixWorldAutoUpdate = false;

  // Composite pass (OIT resolve) onto the XR framebuffer.
  const tri = new THREE.BufferGeometry();
  tri.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
  compMat = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: COMP_VS,
    fragmentShader: COMP_FS,
    uniforms: { tAccum: { value: null }, tReveal: { value: null } },
    transparent: true,
    depthTest: false,
    depthWrite: false,
    blending: THREE.CustomBlending,
    blendEquation: THREE.AddEquation,
    blendSrc: THREE.OneFactor,
    blendDst: THREE.OneMinusSrcAlphaFactor,
  });
  const compMesh = new THREE.Mesh(tri, compMat);
  compMesh.frustumCulled = false;
  compScene = new THREE.Scene();
  compScene.add(compMesh);
  orthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  // A render target that wraps the XR layer's framebuffer.
  xrRT = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false, stencilBuffer: false });

  initCameraBlit();
  return true;
}

function ensureOIT(w, h) {
  if (!useOIT) return;
  w = Math.max(1, Math.round(w)); h = Math.max(1, Math.round(h));
  if (oitRT && oitRT.width === w && oitRT.height === h) return;
  if (oitRT) oitRT.dispose();
  oitRT = new THREE.WebGLRenderTarget(w, h, {
    count: 2,
    type: THREE.HalfFloatType,
    format: THREE.RGBAFormat,
    depthBuffer: false,
    stencilBuffer: false,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
  });
  compMat.uniforms.tAccum.value = oitRT.textures[0];
  compMat.uniforms.tReveal.value = oitRT.textures[1];
}

function flushDirty() {
  if (!anyDirty) { splatGeo.instanceCount = high; return; }
  posAttr.clearUpdateRanges(); colAttr.clearUpdateRanges(); miscAttr.clearUpdateRanges();
  axAAttr.clearUpdateRanges(); axBAttr.clearUpdateRanges();
  let c = 0;
  while (c < NCHUNKS) {
    if (!dirty[c]) { c++; continue; }
    let e = c;
    while (e < NCHUNKS && dirty[e]) { dirty[e] = 0; e++; }
    const start = c * CHUNK;
    const count = Math.min(e * CHUNK, MAX) - start;
    posAttr.addUpdateRange(start * 3, count * 3);
    colAttr.addUpdateRange(start * 4, count * 4);
    miscAttr.addUpdateRange(start * 4, count * 4);
    axAAttr.addUpdateRange(start * 3, count * 3);
    axBAttr.addUpdateRange(start * 3, count * 3);
    c = e;
  }
  posAttr.needsUpdate = true; colAttr.needsUpdate = true; miscAttr.needsUpdate = true;
  axAAttr.needsUpdate = true; axBAttr.needsUpdate = true;
  splatGeo.instanceCount = high;
  anyDirty = false;
}

// ---------------------------------------------------------------------------
// Raw GL: draw the XR camera texture into a small framebuffer and read it back
// ---------------------------------------------------------------------------
let blitProg, blitVao, blitLoc;
let colorTarget = null;

function initCameraBlit() {
  const vs = `#version 300 es
in vec2 p; out vec2 uv;
void main() { uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }`;
  const fs = `#version 300 es
precision mediump float;
uniform sampler2D t; in vec2 uv; out vec4 o;
void main() { o = texture(t, uv); }`;
  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s));
    return s;
  };
  blitProg = gl.createProgram();
  gl.attachShader(blitProg, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(blitProg, sh(gl.FRAGMENT_SHADER, fs));
  gl.bindAttribLocation(blitProg, 0, 'p');
  gl.linkProgram(blitProg);
  blitLoc = gl.getUniformLocation(blitProg, 't');
  blitVao = gl.createVertexArray();
  gl.bindVertexArray(blitVao);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
  renderer.resetState();
}

function makeGLTarget(w, h) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return { tex, fbo, w, h, pix: new Uint8Array(w * h * 4) };
}

function freeGLTarget(t) { gl.deleteFramebuffer(t.fbo); gl.deleteTexture(t.tex); }

// Rows come back bottom-up (GL convention): row 0 = bottom of the view.
function blitCamera(camTex, target) {
  gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
  gl.viewport(0, 0, target.w, target.h);
  gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE);
  gl.disable(gl.SCISSOR_TEST); gl.disable(gl.STENCIL_TEST);
  gl.colorMask(true, true, true, true);
  gl.useProgram(blitProg);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, camTex);
  gl.uniform1i(blitLoc, 0);
  gl.bindVertexArray(blitVao);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.readPixels(0, 0, target.w, target.h, gl.RGBA, gl.UNSIGNED_BYTE, target.pix);
  gl.bindVertexArray(null);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

// ---------------------------------------------------------------------------
// Capture
// ---------------------------------------------------------------------------
const invP = new THREE.Matrix4();
let jitterN = 0;
let lastDepthBuf = null, depthArr = null;
let carveCursor = 0;

function depthArray(info) {
  if (info.data !== lastDepthBuf) {
    lastDepthBuf = info.data;
    depthArr = depthFormat === 'float32' ? new Float32Array(info.data) : new Uint16Array(info.data);
  }
  return depthArr;
}

// Per-capture state shared by the sampling helpers (kept module-level: no closures, no allocation).
let cD = null, cDW = 0, cDH = 0, cRV = 0, cM = null, cFlipD = false;
let cPix = null, cCW = 0, cCH = 0, cFlipC = false;
let cIP = null, cT = null;
let ox = 0, oy = 0, oz = 0;          // unproject() output (world space)

// Depth in metres at normalized view (u, v), bilinear so surfaces don't stair-step
// on the low-res depth map. At depth edges or holes it falls back to the nearest
// texel so foreground and background are never blended into floating points.
function depthAt(u, v) {
  const dv = cFlipD ? 1 - v : v;
  const nx = cM[0] * u + cM[4] * dv + cM[12];
  const ny = cM[1] * u + cM[5] * dv + cM[13];
  if (nx < 0 || ny < 0 || nx >= 1 || ny >= 1) return 0;
  const fx = nx * cDW - 0.5, fy = ny * cDH - 0.5;
  let x0 = Math.floor(fx), y0 = Math.floor(fy);
  if (x0 < 0) x0 = 0; else if (x0 > cDW - 2) x0 = cDW - 2;
  if (y0 < 0) y0 = 0; else if (y0 > cDH - 2) y0 = cDH - 2;
  let tx = fx - x0, ty = fy - y0;
  if (tx < 0) tx = 0; else if (tx > 1) tx = 1;
  if (ty < 0) ty = 0; else if (ty > 1) ty = 1;
  const i = y0 * cDW + x0;
  const a = cD[i] * cRV, b = cD[i + 1] * cRV, c = cD[i + cDW] * cRV, d = cD[i + cDW + 1] * cRV;
  const lo = Math.min(a, b, c, d), hi = Math.max(a, b, c, d);
  if (!(lo > 0) || hi - lo > 0.06 + 0.06 * lo) {
    return tx < 0.5 ? (ty < 0.5 ? a : c) : (ty < 0.5 ? b : d);
  }
  return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
}

// World position of the point at view (u, v) with z-depth d -> (ox, oy, oz).
function unproject(u, v, d) {
  const ndcX = 2 * u - 1, ndcY = 1 - 2 * v;
  const hx = cIP[0] * ndcX + cIP[4] * ndcY - cIP[8] + cIP[12];
  const hy = cIP[1] * ndcX + cIP[5] * ndcY - cIP[9] + cIP[13];
  const hz = cIP[2] * ndcX + cIP[6] * ndcY - cIP[10] + cIP[14];
  const k = -d / hz;
  const vx = hx * k, vy = hy * k, vz = -d;
  ox = cT[0] * vx + cT[4] * vy + cT[8] * vz + cT[12];
  oy = cT[1] * vx + cT[5] * vy + cT[9] * vz + cT[13];
  oz = cT[2] * vx + cT[6] * vy + cT[10] * vz + cT[14];
}

// Camera-image pixel index (RGBA) at view (u, v). Rows in cPix are bottom-up.
function pixAt(u, v) {
  let x = (u * cCW) | 0, y = ((cFlipC ? v : 1 - v) * cCH) | 0;
  if (x < 0) x = 0; else if (x >= cCW) x = cCW - 1;
  if (y < 0) y = 0; else if (y >= cCH) y = cCH - 1;
  return (y * cCW + x) * 4;
}
function lumAt(u, v) {
  const i = pixAt(u, v);
  return cPix[i] * 0.299 + cPix[i + 1] * 0.587 + cPix[i + 2] * 0.114;
}

function capture(view, depth, camTex, now) {
  // 1. colours: camera image -> small framebuffer -> pixels
  const cam = view.camera;
  let cw, ch;
  if (cam.width >= cam.height) { cw = CONFIG.COLOR_SIZE; ch = Math.max(1, Math.round(CONFIG.COLOR_SIZE * cam.height / cam.width)); }
  else { ch = CONFIG.COLOR_SIZE; cw = Math.max(1, Math.round(CONFIG.COLOR_SIZE * cam.width / cam.height)); }
  if (!colorTarget || colorTarget.w !== cw || colorTarget.h !== ch) {
    if (colorTarget) freeGLTarget(colorTarget);
    colorTarget = makeGLTarget(cw, ch);
  }
  blitCamera(camTex, colorTarget);
  renderer.resetState();
  cPix = colorTarget.pix; cCW = cw; cCH = ch; cFlipC = CONFIG.CAMERA_FLIP_Y;

  // 2. depth
  const data = depthArray(depth);
  cD = data; cDW = depth.width; cDH = depth.height; cRV = depth.rawValueToMeters;
  cM = depth.normDepthBufferFromNormView.matrix;   // normalized view -> normalized depth buffer
  cFlipD = CONFIG.DEPTH_FLIP_Y;

  // 3. camera geometry
  const P = view.projectionMatrix;
  invP.fromArray(P).invert();
  cIP = invP.elements;
  cT = view.transform.matrix;
  const T = cT;

  const tanX = 1 / P[0], tanY = 1 / P[5];
  let cols, rows;
  const across = Math.round(CONFIG.SAMPLES_ACROSS * (statueCap ? CONFIG.STATUE_DENSITY : 1));
  if (tanX <= tanY) { cols = across; rows = Math.round(cols * tanY / tanX); }
  else { rows = across; cols = Math.round(rows * tanX / tanY); }
  const du = 1 / cols, dvs = 1 / rows;
  const cellPerMetre = 2 * tanX / cols;              // world size of one grid cell at 1 m
  const ov = CONFIG.SPLAT_OVERLAP;
  const stretch = CONFIG.CONTOUR_STRETCH;

  jitterN++;
  const jx = (0.5 + jitterN * 0.7548776662466927) % 1;
  const jy = (0.5 + jitterN * 0.5698402909980532) % 1;

  const torch = mode === M_TORCH && !statueCap;
  const aspect = tanX / tanY;
  const tr2 = CONFIG.TORCH_RADIUS * CONFIG.TORCH_RADIUS;
  const minD = CONFIG.MIN_DEPTH, maxD = CONFIG.MAX_DEPTH;
  const NB = 1.5;                                    // neighbour distance (cells) for surface tangents

  for (let r = 0; r < rows; r++) {
    const v = (r + jy) / rows;                       // normalized view coords: origin top-left
    for (let c = 0; c < cols; c++) {
      const u = (c + jx) / cols;
      if (torch) {
        const dx = (u - 0.5) * aspect, dy = v - 0.5;
        if (dx * dx + dy * dy > tr2) continue;
      }
      const d = depthAt(u, v);
      if (!(d > minD) || d > maxD) continue;
      unproject(u, v, d);
      const px = ox, py = oy, pz = oz;

      // Surface tangents (one grid cell along +u and +v), from neighbouring depth.
      // Across a depth edge, fall back to a camera-facing frame.
      let tux, tuy, tuz, tvx, tvy, tvz;
      const cell = d * cellPerMetre;
      const dR = depthAt(u + du * NB, v), dD = depthAt(u, v + dvs * NB);
      const tol = 0.04 + 0.12 * d;
      if (dR > 0 && dD > 0 && Math.abs(dR - d) < tol && Math.abs(dD - d) < tol) {
        unproject(u + du * NB, v, dR);
        tux = (ox - px) / NB; tuy = (oy - py) / NB; tuz = (oz - pz) / NB;
        unproject(u, v + dvs * NB, dD);
        tvx = (ox - px) / NB; tvy = (oy - py) / NB; tvz = (oz - pz) / NB;
        // keep grazing-angle tangents from exploding
        const lu = Math.hypot(tux, tuy, tuz), lv = Math.hypot(tvx, tvy, tvz), cap = cell * 3;
        if (lu > cap) { const k = cap / lu; tux *= k; tuy *= k; tuz *= k; }
        if (lv > cap) { const k = cap / lv; tvx *= k; tvy *= k; tvz *= k; }
      } else {
        tux = T[0] * cell; tuy = T[1] * cell; tuz = T[2] * cell;      // camera right
        tvx = -T[4] * cell; tvy = -T[5] * cell; tvz = -T[6] * cell;   // camera down
      }

      // Image edges: luminance gradient across half a cell. Splats stretch along the
      // contour (perpendicular to the gradient) and thin across it.
      const gu = lumAt(u + du * 0.5, v) - lumAt(u - du * 0.5, v);
      const gv = lumAt(u, v + dvs * 0.5) - lumAt(u, v - dvs * 0.5);
      const gm = Math.hypot(gu, gv);
      let edge = (gm - 6) / 50; edge = edge < 0 ? 0 : edge > 1 ? 1 : edge;
      let eu = 1, ev = 0;
      if (gm > 1e-3) { eu = -gv / gm; ev = gu / gm; }
      const major = ov * (1 + stretch * edge);
      const minor = ov / (1 + 0.9 * edge);
      const ax = (eu * tux + ev * tvx) * major, ay = (eu * tuy + ev * tvy) * major, az = (eu * tuz + ev * tvz) * major;
      const bx = (-ev * tux + eu * tvx) * minor, by = (-ev * tuy + eu * tvy) * minor, bz = (-ev * tuz + eu * tvz) * minor;

      // colour: small 2x2 average to calm sensor noise
      const i0 = pixAt(u, v), i1 = pixAt(u + du * 0.25, v + dvs * 0.25);
      const cr = (cPix[i0] + cPix[i1]) >> 1, cg = (cPix[i0 + 1] + cPix[i1 + 1]) >> 1, cb = (cPix[i0 + 2] + cPix[i1 + 2]) >> 1;

      if (statueCap) addStatue(px, py, pz, cr, cg, cb, cell * ov, ax, ay, az, bx, by, bz, now);
      else addSample(px, py, pz, cr, cg, cb, cell * ov, ax, ay, az, bx, by, bz, now);
    }
  }

  if (mode === M_STILL && !statueCap) carve(view, data, cDW, cDH, cRV, cM, P);
}

// Still mode: if the depth sensor now sees *through* a splat, whatever made it has moved.
function carve(view, data, dw, dh, rv, M, P) {
  if (high === 0) return;
  const V = view.transform.inverse.matrix;
  const flipD = CONFIG.DEPTH_FLIP_Y;
  const minD = CONFIG.MIN_DEPTH, maxD = CONFIG.MAX_DEPTH;
  const n = Math.min(CONFIG.STILL_CARVE_PER_CAPTURE, high);
  for (let k = 0; k < n; k++) {
    if (carveCursor >= high) carveCursor = 0;
    const i = carveCursor++;
    const m4 = i * 4;
    if (sMisc[m4] <= 0 || sMisc[m4 + 2] > 1.5) continue;   // dead or statue
    const p3 = i * 3;
    const x = sPos[p3], y = sPos[p3 + 1], z = sPos[p3 + 2];
    const vx = V[0] * x + V[4] * y + V[8] * z + V[12];
    const vy = V[1] * x + V[5] * y + V[9] * z + V[13];
    const vz = V[2] * x + V[6] * y + V[10] * z + V[14];
    const sd = -vz;
    if (sd < minD || sd > maxD) continue;
    const cw = P[3] * vx + P[7] * vy + P[11] * vz + P[15];
    const ndcX = (P[0] * vx + P[4] * vy + P[8] * vz + P[12]) / cw;
    const ndcY = (P[1] * vx + P[5] * vy + P[9] * vz + P[13]) / cw;
    if (ndcX <= -1 || ndcX >= 1 || ndcY <= -1 || ndcY >= 1) continue;
    const u = (ndcX + 1) * 0.5;
    const v = (1 - ndcY) * 0.5;
    const dv = flipD ? 1 - v : v;
    const nx = M[0] * u + M[4] * dv + M[12];
    const ny = M[1] * u + M[5] * dv + M[13];
    if (nx < 0 || ny < 0 || nx >= 1 || ny >= 1) continue;
    const d = data[((ny * dh) | 0) * dw + ((nx * dw) | 0)] * rv;
    if (!(d > 0)) continue;
    if (d > sd + 0.05 + 0.04 * sd) {
      const s = sMisc[m4 + 2] - 0.34;
      if (s <= 0) killSplat(i);
      else { sMisc[m4 + 2] = s; markDirty(i); }
    }
  }
}

// ---------------------------------------------------------------------------
// Frame loop
// ---------------------------------------------------------------------------
function onFrame(t, frame) {
  const s = frame.session;
  s.requestAnimationFrame(onFrame);
  const pose = frame.getViewerPose(refSpace);
  if (!pose) { trackingLost = true; updateHud(t); return; }
  trackingLost = !!pose.emulatedPosition;
  const view = pose.views[0];
  const layer = s.renderState.baseLayer;
  const now = clockNow();
  const dt = Math.min(0.1, Math.max(0, now - lastFrameNow));
  lastFrameNow = now;
  stepPhysics(view.transform.matrix, now, dt);

  // no capturing while the world is on the floor (it would land there instantly)
  const wantStatue = statueRequested && !trackingLost && fall === 0;
  const wantCapture = wantStatue ||
    (!paused && !trackingLost && fall === 0 && t - lastCaptureT >= 1000 / CONFIG.CAPTURE_HZ - 4);
  const wantSnap = snapRequested;
  let camTex = null;
  if ((wantCapture || wantSnap) && view.camera) {
    try { camTex = binding.getCameraImage(view.camera); } catch (e) { camTex = null; }
  }
  if (wantCapture && camTex) {
    let depth = null;
    try { depth = frame.getDepthInformation(view); } catch (e) { depth = null; }
    if (depth && depth.data) {
      lastCaptureT = t;
      statueCap = wantStatue;
      capture(view, depth, camTex, now);
      if (wantStatue) {
        statueCap = false;
        statueRequested = false;
        statues++;
        flash();
        toast('frozen');
      }
    }
  }

  flushDirty();

  // render
  const vp = layer.getViewport(view);
  renderer.setRenderTargetFramebuffer(xrRT, layer.framebuffer);
  xrRT.width = layer.framebufferWidth; xrRT.height = layer.framebufferHeight;
  xrRT.viewport.set(vp.x, vp.y, vp.width, vp.height);

  splatCam.projectionMatrix.fromArray(view.projectionMatrix);
  splatCam.projectionMatrixInverse.copy(splatCam.projectionMatrix).invert();
  splatCam.matrixWorld.fromArray(view.transform.matrix);
  splatCam.matrixWorldInverse.fromArray(view.transform.inverse.matrix);

  const L = LOOKS[look];
  const soft = L.shape === 0 || L.shape === 3;     // soft + contour are blended; dots/pixels are hard
  const viaOIT = soft && useOIT;
  splatMesh.material = soft ? softMat : opaqueMat;
  uniforms.uNow.value = now;
  uniforms.uScale.value = sizeScale;
  uniforms.uMode.value = mode;
  uniforms.uShape.value = L.shape;
  uniforms.uShapeSize.value = L.size;
  uniforms.uColour.value = colour;
  const scale = viaOIT ? CONFIG.RENDER_SCALE : 1;
  uniforms.uPx.value = view.projectionMatrix[5] * vp.height * 0.5 * scale;

  if (viaOIT) {
    ensureOIT(vp.width * scale, vp.height * scale);
    renderer.setRenderTarget(oitRT);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, false, false);
    renderer.render(splatScene, splatCam);
  }
  drawSplatsTo(xrRT, feedOn ? 0 : 1, viaOIT);

  if (wantSnap) {
    snapRequested = false;
    snapshot(view, vp, camTex, viaOIT);
  }

  updateHud(t);
}

// ---------------------------------------------------------------------------
// Physics: scatter trail + gravity (all the motion happens in the vertex shader;
// the CPU only feeds it a few numbers per frame)
// ---------------------------------------------------------------------------
const TRAIL = 12;
const trailPos = new Float32Array(TRAIL * 3);
const trailT = new Float32Array(TRAIL).fill(-1e9);
let trailHead = 0;
const floorSample = new Float32Array(20000);

function stepPhysics(T, now, dt) {
  // ease scatter on/off
  const target = scatterOn ? 1 : 0;
  scatterLevel += Math.sign(target - scatterLevel) * Math.min(Math.abs(target - scatterLevel), dt * 1.5);

  // gravity
  if (fall !== fallTarget) {
    const rate = fallTarget > fall ? 1 / CONFIG.FALL_SECONDS : 1 / CONFIG.RISE_SECONDS;
    fall = fallTarget > fall ? Math.min(fallTarget, fall + dt * rate) : Math.max(fallTarget, fall - dt * rate);
  }
  uniforms.uFall.value = fall;

  // trail: slot 0 is the phone right now; the rest are earlier positions, fading out
  const cx = T[12], cy = T[13], cz = T[14];
  const h3 = trailHead * 3;
  const dx = cx - trailPos[h3], dy = cy - trailPos[h3 + 1], dz = cz - trailPos[h3 + 2];
  if (dx * dx + dy * dy + dz * dz > CONFIG.TRAIL_SPACING * CONFIG.TRAIL_SPACING) {
    trailHead = (trailHead + 1) % (TRAIL - 1);
    const n3 = trailHead * 3;
    trailPos[n3] = cx; trailPos[n3 + 1] = cy; trailPos[n3 + 2] = cz;
    trailT[trailHead] = now;
  }
  const u = uniforms.uTrail.value;
  const R = CONFIG.SCATTER_RADIUS;
  if (scatterLevel <= 0) { uniforms.uTrailBound.value.w = 0; return; }
  u[0].set(cx, cy, cz, scatterLevel);
  let sx = cx, sy = cy, sz = cz, n = 1;
  for (let k = 0; k < TRAIL - 1; k++) {
    const age = now - trailT[k];
    let w = Math.exp(-age / CONFIG.SCATTER_HEAL);
    if (w < 0.02) w = 0;
    const k3 = k * 3;
    u[k + 1].set(trailPos[k3], trailPos[k3 + 1], trailPos[k3 + 2], w * scatterLevel);
    if (w > 0) { sx += trailPos[k3]; sy += trailPos[k3 + 1]; sz += trailPos[k3 + 2]; n++; }
  }
  sx /= n; sy /= n; sz /= n;
  let r = 0;
  for (let k = 0; k < TRAIL; k++) {
    if (u[k].w <= 0) continue;
    const d = Math.hypot(u[k].x - sx, u[k].y - sy, u[k].z - sz);
    if (d > r) r = d;
  }
  uniforms.uTrailBound.value.set(sx, sy, sz, r + R);
}

// Floor height: a low percentile of everything scanned (robust to a few stray points).
function estimateFloor() {
  let n = 0;
  const step = Math.max(1, Math.floor(high / floorSample.length));
  for (let i = 0; i < high && n < floorSample.length; i += step) {
    if (sMisc[i * 4] > 0) floorSample[n++] = sPos[i * 3 + 1];
  }
  if (n === 0) return -1.4;
  const sub = floorSample.subarray(0, n);
  sub.sort();
  return sub[Math.floor(n * 0.03)];
}

function flash() {
  flashEl.classList.add('on');
  requestAnimationFrame(() => requestAnimationFrame(() => flashEl.classList.remove('on')));
}

// Final splat image onto a target: either the resolved OIT buffers, or the
// splats themselves (hard shapes with a depth buffer, or the unsorted fallback).
function drawSplatsTo(target, clearAlpha, viaOIT) {
  renderer.setRenderTarget(target);
  renderer.setClearColor(0x000000, clearAlpha);
  renderer.state.buffers.depth.setMask(true);   // three's clear() doesn't force this
  renderer.clear(true, true, false);
  if (viaOIT) renderer.render(compScene, orthoCam);
  else renderer.render(splatScene, splatCam);
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------
async function startXR() {
  if (session) return;
  let s;
  try {
    s = await navigator.xr.requestSession('immersive-ar', {
      requiredFeatures: ['local', 'depth-sensing', 'camera-access'],
      optionalFeatures: ['dom-overlay'],
      domOverlay: { root: appEl },
      depthSensing: {
        usagePreference: ['cpu-optimized'],
        dataFormatPreference: ['luminance-alpha', 'float32'],
      },
    });
  } catch (e) {
    console.warn(e);
    showUnsupported();
    return;
  }
  session = s;
  try {
    if (s.depthUsage && s.depthUsage !== 'cpu-optimized') throw new Error('cpu depth unavailable');
    depthFormat = s.depthDataFormat || 'luminance-alpha';
    binding = new XRWebGLBinding(s, gl);
    s.updateRenderState({ baseLayer: new XRWebGLLayer(s, gl, { antialias: false, depth: true, alpha: true }) });
    refSpace = await s.requestReferenceSpace('local');
  } catch (e) {
    console.warn(e);
    s.end().catch(() => {});
    showUnsupported();
    return;
  }
  s.addEventListener('end', onSessionEnd);
  inXR = true;
  document.body.classList.add('xr');
  lastDepthBuf = null;
  startEl.hidden = true;
  $('infoBtnStart').hidden = true;
  hudEl.hidden = false;
  infoEl.hidden = true;
  applyMode();
  s.requestAnimationFrame(onFrame);
}

function onSessionEnd() {
  session = null;
  inXR = false;
  document.body.classList.remove('xr');
  paused = false;
  statueRequested = false;
  clearTimeout(countdownTimer); countdownTimer = 0;
  hudEl.hidden = true;
  startEl.hidden = false;
  $('infoBtnStart').hidden = false;
  startBtn.textContent = live > 0 ? 'resume' : 'start';
  startSave.hidden = live === 0;
  pointers.clear();
}

// ---------------------------------------------------------------------------
// HUD + controls
// ---------------------------------------------------------------------------
let hudText = '';
function updateHud(t) {
  if (t - lastHudT < 250) return;
  lastHudT = t;
  const state = trackingLost ? 'finding the floor'
    : fall > 0 ? (fallTarget ? (fall < 1 ? 'falling' : 'fallen') : 'rising')
    : paused ? 'paused' : 'capturing';
  const st = statues ? ` · ${statues} ${statues === 1 ? 'statue' : 'statues'}` : '';
  const text = `${live.toLocaleString('en-US')} splats${st} · ${MODES[mode]} · ${state}`;
  if (text !== hudText) { hudText = text; readoutEl.textContent = text; }
}

let toastTimer = 0;
function toast(msg, ms = 1400, big = false) {
  toastEl.textContent = msg;
  toastEl.classList.toggle('big', big);
  toastEl.classList.add('on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove('on'), ms);
}

function applyMode() {
  modeBtn.textContent = MODES[mode];
  lookBtn.textContent = LOOKS[look].name;
  colourBtn.textContent = COLOURS[colour];
  torchEl.classList.toggle('on', mode === M_TORCH);
  const d = Math.round(2 * CONFIG.TORCH_RADIUS * window.innerHeight);
  torchEl.style.width = torchEl.style.height = `${d}px`;
  lastHudT = 0;
}

const stop = (e) => e.stopPropagation();
for (const b of document.querySelectorAll('#hud button, .info-btn')) b.addEventListener('pointerdown', stop);
appEl.addEventListener('beforexrselect', (e) => e.preventDefault());

modeBtn.addEventListener('click', () => { mode = (mode + 1) % MODES.length; applyMode(); });
lookBtn.addEventListener('click', () => { look = (look + 1) % LOOKS.length; applyMode(); });
colourBtn.addEventListener('click', () => { colour = (colour + 1) % COLOURS.length; applyMode(); });

eyeBtn.addEventListener('click', () => {
  feedOn = !feedOn;
  $('eyeOn').hidden = !feedOn;
  $('eyeOff').hidden = feedOn;
});

// statue: 3, 2, 1, freeze
let countdownTimer = 0;
statueBtn.addEventListener('click', () => {
  if (countdownTimer || statueRequested) return;
  if (fall > 0) { toast('not while everything is on the floor'); return; }
  let n = 3;
  const tick = () => {
    if (n > 0) { toast(String(n), 900, true); n--; countdownTimer = setTimeout(tick, 750); }
    else { countdownTimer = 0; statueRequested = true; }
  };
  tick();
});

gravityBtn.addEventListener('click', () => {
  if (fallTarget === 0) {
    if (live === 0) { toast('nothing to drop yet'); return; }
    if (fall === 0) uniforms.uFloor.value = estimateFloor();
    fallTarget = 1;
  } else {
    fallTarget = 0;
  }
  gravityBtn.classList.toggle('on', fallTarget === 1);
  lastHudT = 0;
});

scatterBtn.addEventListener('click', () => {
  scatterOn = !scatterOn;
  scatterBtn.textContent = scatterOn ? 'scatter on' : 'scatter off';
  scatterBtn.classList.toggle('on', scatterOn);
});

let clearArmed = 0;
clearBtn.addEventListener('click', () => {
  if (clearArmed) {
    clearTimeout(clearArmed); clearArmed = 0;
    clearAll();
    fall = 0; fallTarget = 0;
    gravityBtn.classList.remove('on');
    clearBtn.textContent = 'clear';
    toast('cleared');
  } else {
    clearBtn.textContent = 'sure?';
    clearArmed = setTimeout(() => { clearArmed = 0; clearBtn.textContent = 'clear'; }, 3000);
  }
});

saveBtn.addEventListener('click', () => { saveMenu.hidden = !saveMenu.hidden; });
$('savePly').addEventListener('click', () => { saveMenu.hidden = true; exportPLY(); });
$('savePng').addEventListener('click', () => { saveMenu.hidden = true; snapRequested = true; });
startSave.addEventListener('click', exportPLY);
startBtn.addEventListener('click', startXR);

const openInfo = () => { infoEl.hidden = false; };
$('infoBtnHud').addEventListener('click', openInfo);
$('infoBtnStart').addEventListener('click', openInfo);
infoEl.addEventListener('pointerdown', stop);
infoEl.addEventListener('click', (e) => { if (!e.target.closest('a')) infoEl.hidden = true; });

// Hold anywhere to pause; two fingers to pinch splat size.
const pointers = new Map();
let holdTimer = 0, pinchD0 = 0, pinchS0 = 1;
const pinchDist = () => {
  const [a, b] = pointers.values();
  return Math.hypot(a.x - b.x, a.y - b.y);
};
appEl.addEventListener('pointerdown', (e) => {
  if (!inXR) return;
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 1) {
    holdTimer = setTimeout(() => { paused = true; lastHudT = 0; }, 220);
  } else if (pointers.size === 2) {
    clearTimeout(holdTimer);
    paused = false;
    pinchD0 = pinchDist();
    pinchS0 = sizeScale;
  }
});
appEl.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId);
  if (!p) return;
  p.x = e.clientX; p.y = e.clientY;
  if (pointers.size === 2 && pinchD0 > 0) {
    sizeScale = Math.min(5, Math.max(0.25, pinchS0 * pinchDist() / pinchD0));
    toast(`size ×${sizeScale.toFixed(2)}`, 700);
  }
});
const pointerEnd = (e) => {
  pointers.delete(e.pointerId);
  clearTimeout(holdTimer);
  if (pointers.size < 2) pinchD0 = 0;
  if (pointers.size === 0 && paused) { paused = false; lastHudT = 0; }
};
appEl.addEventListener('pointerup', pointerEnd);
appEl.addEventListener('pointercancel', pointerEnd);
window.addEventListener('resize', () => { if (inXR) applyMode(); });

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------
function stamp() {
  const d = new Date(), p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 15000);
}

// 3D Gaussian Splatting PLY layout (SuperSplat, antimatter15, etc.) plus uchar
// red/green/blue so ordinary point-cloud viewers (MeshLab, CloudCompare) show colour.
function exportPLY() {
  let n = 0;
  for (let i = 0; i < high; i++) if (sMisc[i * 4] > 0) n++;
  if (n === 0) { toast('nothing to save yet'); return; }
  const props = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
    'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];
  const header = 'ply\nformat binary_little_endian 1.0\ncomment Splat Walk\n' +
    `element vertex ${n}\n` + props.map((p) => `property float ${p}\n`).join('') +
    'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n';
  const head = new TextEncoder().encode(header);
  const stride = props.length * 4 + 3;
  const buf = new ArrayBuffer(head.length + n * stride);
  new Uint8Array(buf).set(head);
  const dv = new DataView(buf);
  const SH_C0 = 0.28209479177387814;
  // Each splat is exported as an oriented Gaussian: its two surface axes become the
  // first two scales, a thin third axis along the surface normal, and a quaternion.
  const sigmaK = sizeScale * 0.42;   // axis length -> gaussian sigma (matches the contour falloff)
  let o = head.length;
  for (let i = 0; i < high; i++) {
    const m4 = i * 4;
    const rad = sMisc[m4];
    if (rad <= 0) continue;
    const p3 = i * 3;
    const r = sCol[m4], g = sCol[m4 + 1], b = sCol[m4 + 2];
    let a = 0.9;
    if (mode === M_STILL) a *= Math.min(1, Math.max(0.1, sMisc[m4 + 2]));
    // orthonormal frame e1 (contour), e2 (across), e3 (normal)
    let ax = sAxA[p3], ay = sAxA[p3 + 1], az = sAxA[p3 + 2];
    let bx = sAxB[p3], by = sAxB[p3 + 1], bz = sAxB[p3 + 2];
    let la = Math.hypot(ax, ay, az);
    if (la < 1e-6) { ax = rad; ay = 0; az = 0; la = rad; bx = 0; by = rad; bz = 0; }
    ax /= la; ay /= la; az /= la;
    const dp = bx * ax + by * ay + bz * az;
    bx -= dp * ax; by -= dp * ay; bz -= dp * az;
    let lb = Math.hypot(bx, by, bz);
    if (lb < 1e-6) {                         // degenerate: any perpendicular
      if (Math.abs(ax) < 0.9) { bx = 0; by = -az; bz = ay; } else { bx = -az; by = 0; bz = ax; }
      const l = Math.hypot(bx, by, bz); bx /= l; by /= l; bz /= l; lb = la * 0.5;
    } else { bx /= lb; by /= lb; bz /= lb; }
    const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    // rotation matrix columns (a, b, n) -> quaternion (w, x, y, z)
    const m00 = ax, m10 = ay, m20 = az, m01 = bx, m11 = by, m21 = bz, m02 = nx, m12 = ny, m22 = nz;
    let qw, qx, qy, qz;
    const tr = m00 + m11 + m22;
    if (tr > 0) {
      const S = Math.sqrt(tr + 1) * 2; qw = 0.25 * S; qx = (m21 - m12) / S; qy = (m02 - m20) / S; qz = (m10 - m01) / S;
    } else if (m00 > m11 && m00 > m22) {
      const S = Math.sqrt(1 + m00 - m11 - m22) * 2; qw = (m21 - m12) / S; qx = 0.25 * S; qy = (m01 + m10) / S; qz = (m02 + m20) / S;
    } else if (m11 > m22) {
      const S = Math.sqrt(1 + m11 - m00 - m22) * 2; qw = (m02 - m20) / S; qx = (m01 + m10) / S; qy = 0.25 * S; qz = (m12 + m21) / S;
    } else {
      const S = Math.sqrt(1 + m22 - m00 - m11) * 2; qw = (m10 - m01) / S; qx = (m02 + m20) / S; qy = (m12 + m21) / S; qz = 0.25 * S;
    }
    const s0 = Math.log(Math.max(1e-5, la * sigmaK));
    const s1 = Math.log(Math.max(1e-5, lb * sigmaK));
    const s2 = Math.log(Math.max(1e-5, Math.min(la, lb) * sigmaK * 0.15));
    const vals = [sPos[p3], sPos[p3 + 1], sPos[p3 + 2], nx, ny, nz,
      (r / 255 - 0.5) / SH_C0, (g / 255 - 0.5) / SH_C0, (b / 255 - 0.5) / SH_C0,
      Math.log(a / (1 - a)), s0, s1, s2, qw, qx, qy, qz];
    for (let k = 0; k < vals.length; k++) { dv.setFloat32(o, vals[k], true); o += 4; }
    dv.setUint8(o++, r); dv.setUint8(o++, g); dv.setUint8(o++, b);
  }
  download(new Blob([buf], { type: 'application/octet-stream' }), `splat-walk-${stamp()}.ply`);
  toast(`saved ${n.toLocaleString('en-US')} splats`);
}

// PNG of the current view: camera image (if the feed is on) with the splats composited over it.
function snapshot(view, vp, camTex, viaOIT) {
  const w = vp.width, h = vp.height;
  const rt = new THREE.WebGLRenderTarget(w, h, { depthBuffer: true, stencilBuffer: false });
  drawSplatsTo(rt, 0, viaOIT);
  const splatPix = new Uint8Array(w * h * 4);
  renderer.readRenderTargetPixels(rt, 0, 0, w, h, splatPix);
  rt.dispose();

  let cam = null;
  if (feedOn && camTex && view.camera) {
    const t = makeGLTarget(view.camera.width, view.camera.height);
    blitCamera(camTex, t);
    freeGLTarget(t);
    cam = t;
  }
  renderer.resetState();
  setTimeout(() => composePNG(w, h, splatPix, cam), 0);
}

function pixelsToCanvas(pix, w, h, unpremultiply, flipY) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(w, h);
  const out = img.data, row = w * 4;
  for (let y = 0; y < h; y++) {
    const src = (flipY ? h - 1 - y : y) * row, dst = y * row;
    for (let x = 0; x < row; x += 4) {
      const a = pix[src + x + 3];
      if (unpremultiply && a > 0 && a < 255) {
        const k = 255 / a;
        out[dst + x] = Math.min(255, pix[src + x] * k);
        out[dst + x + 1] = Math.min(255, pix[src + x + 1] * k);
        out[dst + x + 2] = Math.min(255, pix[src + x + 2] * k);
      } else {
        out[dst + x] = pix[src + x]; out[dst + x + 1] = pix[src + x + 1]; out[dst + x + 2] = pix[src + x + 2];
      }
      out[dst + x + 3] = unpremultiply ? a : 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function composePNG(w, h, splatPix, cam) {
  const out = document.createElement('canvas');
  out.width = w; out.height = h;
  const ctx = out.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, w, h);
  if (cam) ctx.drawImage(pixelsToCanvas(cam.pix, cam.w, cam.h, false, !CONFIG.CAMERA_FLIP_Y), 0, 0, w, h);
  ctx.drawImage(pixelsToCanvas(splatPix, w, h, true, true), 0, 0);
  out.toBlob((b) => { if (b) { download(b, `splat-walk-${stamp()}.png`); toast('saved view'); } }, 'image/png');
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
function showUnsupported(extra) {
  lineEl.hidden = true;
  startBtn.hidden = true;
  startSave.hidden = live === 0;
  unsupportedEl.hidden = false;
  unsupportedEl.textContent = extra ||
    'Splat Walk needs an Android phone running Chrome, with ARCore and depth support (Google Play Services for AR), opened over https.';
}

async function boot() {
  if (!window.isSecureContext) return showUnsupported('Splat Walk must be opened over https.');
  if (!navigator.xr || !('XRWebGLBinding' in window)) return showUnsupported();
  let ok = false;
  try { ok = await navigator.xr.isSessionSupported('immersive-ar'); } catch (e) { ok = false; }
  if (!ok) return showUnsupported();
  if (!initGraphics()) return showUnsupported('Splat Walk needs WebGL 2.');
  startBtn.disabled = false;
}

boot();

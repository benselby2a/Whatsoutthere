// Canyon Run — one rendered frame of a canyon that is generated entirely from a seed.
// Path, canyon mesh, rock colours, boulders, arch, sky and lighting are all built at load
// time from maths + noise: no texture or model files are used.
//
// Seed:   #seed-5eed142 in the URL (or ?seed=0x5EED142), or press "New canyon" / N.
// Camera: drag to orbit, pinch / scroll to zoom, two-finger / right- / Shift-drag to pan, R resets.
//         The Orbit / Pan switch (or P) makes a plain one-finger or mouse drag pan instead.
// Tuning: optional query params — elev, az, exp, fov, bloom, thresh, blur, bump, turb, ray,
//         hemi, sun, fogd, fog, ship, arch, lat, hover, bank, camback, camh, camlat,
//         camroll, lookahead, looky, dpr, stats (shows frame times while the camera moves),
//         noise=live (old per-pixel noise, for comparing speed), accum (frames averaged when
//         still, 0 = off), fx=1 (glow and speed blur on while moving), penumbra (sun radius in degrees, for soft shadows), bake=0, ao, bounce.
import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';
import { ImprovedNoise } from 'three/addons/math/ImprovedNoise.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const Q = new URLSearchParams(location.search);
const num = (k, d) => (Q.has(k) ? parseFloat(Q.get(k)) : d);
const DEFAULT_SEED = 0x5EED142;
const DPR = Q.has('dpr') ? num('dpr', 1) : Math.min(window.devicePixelRatio || 1, 2);
const UP = new THREE.Vector3(0, 1, 0);
const perlin = new ImprovedNoise();
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const fmtSeed = (s) => s.toString(16).toUpperCase().padStart(7, '0').replace(/^(.{4})/, '$1-');

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------- cached noise (built once)
// The rock's colour and surface detail come from layered noise. Working that out from scratch
// for every pixel of every frame cost ~60 noise evaluations per pixel, far too much for a phone.
// Instead, four independent tiling noise fields are computed once, here, into a small 3D
// texture, and the shader reads them back with a texture lookup.
// Each channel is 3 octaves of value noise (lattice spacing 4, 2, 1 texels; amplitudes 0.5,
// 0.25, 0.125), so in noise units it tiles every 16 lattice cells.
const NOISE_N = 64;
function makeNoiseTexture() {
  const N = NOISE_N, N3 = N * N * N, rnd = mulberry32(0x6A09E667);
  const data = new Uint8Array(N3 * 4), acc = new Float32Array(N3);
  const sm = (t) => t * t * (3 - 2 * t);
  for (let ch = 0; ch < 4; ch++) {
    acc.fill(0);
    let amp = 0.5;
    for (const cell of [4, 2, 1]) {
      const M = N / cell, lat = new Float32Array(M * M * M);
      for (let i = 0; i < lat.length; i++) lat[i] = rnd();
      // per-axis lattice index pair and smoothed weight for every texel coordinate
      const i0 = new Int32Array(N), i1 = new Int32Array(N), w = new Float32Array(N);
      for (let x = 0; x < N; x++) { const f = x / cell, k = Math.floor(f); i0[x] = k % M; i1[x] = (k + 1) % M; w[x] = sm(f - k); }
      let o = 0;
      for (let z = 0; z < N; z++) {
        const z0 = i0[z] * M * M, z1 = i1[z] * M * M, wz = w[z];
        for (let y = 0; y < N; y++) {
          const y0 = i0[y] * M, y1 = i1[y] * M, wy = w[y];
          const a = z0 + y0, b = z0 + y1, c = z1 + y0, d = z1 + y1;
          for (let x = 0; x < N; x++, o++) {
            const x0 = i0[x], x1 = i1[x], wx = w[x];
            const e = lat[a + x0] + (lat[a + x1] - lat[a + x0]) * wx, f = lat[b + x0] + (lat[b + x1] - lat[b + x0]) * wx;
            const g = lat[c + x0] + (lat[c + x1] - lat[c + x0]) * wx, h = lat[d + x0] + (lat[d + x1] - lat[d + x0]) * wx;
            const p = e + (f - e) * wy, q = g + (h - g) * wy;
            acc[o] += amp * (p + (q - p) * wz);
          }
        }
      }
      amp *= 0.5;
    }
    for (let i = 0; i < N3; i++) data[i * 4 + ch] = Math.round(acc[i] * 255);
  }
  const t = new THREE.Data3DTexture(data, N, N, N);
  t.format = THREE.RGBAFormat; t.type = THREE.UnsignedByteType;
  t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true; t.unpackAlignment = 1; t.needsUpdate = true;
  return t;
}
// ?noise=live switches back to working the noise out per pixel (the old, slower way), so the
// two can be compared on a device with ?stats.
const LIVE_NOISE = Q.get('noise') === 'live';
const NOISE_TEX = LIVE_NOISE ? null : makeNoiseTexture();

// ---------------------------------------------------------------- rock shading (GLSL)
const ROCK_GLSL = /* glsl */`
varying vec3 vWPos;
varying vec3 vWNorm;
uniform float uBump;
uniform highp sampler3D uNoise;
#ifdef LIVE_NOISE
float hash13(vec3 p){ p = fract(p*0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float vnoise(vec3 x){
  vec3 i = floor(x); vec3 f = fract(x); vec3 u = f*f*(3.0-2.0*f);
  float a=hash13(i), b=hash13(i+vec3(1,0,0)), c=hash13(i+vec3(0,1,0)), d=hash13(i+vec3(1,1,0));
  float e=hash13(i+vec3(0,0,1)), g=hash13(i+vec3(1,0,1)), h=hash13(i+vec3(0,1,1)), k=hash13(i+vec3(1,1,1));
  return mix(mix(mix(a,b,u.x),mix(c,d,u.x),u.y), mix(mix(e,g,u.x),mix(h,k,u.x),u.y), u.z);
}
float fbm(vec3 p){ float s=0.0, a=0.5; for(int i=0;i<5;i++){ s+=a*vnoise(p); p=p*2.02+vec3(1.7,9.2,3.1); a*=0.5; } return s; }
#define NZ_R(q) fbm(q)
#define NZ_B(q) fbm(q)
#define NZ_A(q) fbm(q)
#define NZ_V(q) vnoise(q)
#define NZS_R(q) fbm(q)
#define NZS_B(q) fbm(q)
#define GRIT_FINE(q) 0.0
#else
// nz(q): the four cached noise fields at q (q in noise lattice units, as for value noise).
vec4 nz(vec3 q){ return texture(uNoise, q * (1.0/16.0)); }
// nzs: same, but with smoothed in-texel interpolation so its slope (used for the bump)
// has no visible texel grid. Mip level comes from the unwarped coordinate.
vec4 nzs(vec3 q){
  vec3 u = q * (${NOISE_N}.0/16.0) + 0.5, i = floor(u), f = fract(u);
  vec3 g = q * (1.0/16.0);
  return textureGrad(uNoise, (i + f*f*(3.0-2.0*f) - 0.5) * (1.0/${NOISE_N}.0), dFdx(g), dFdy(g));
}
// A cached field has 3 octaves; +0.047 adds back the average of the two finest octaves the
// 5-octave noise has, so thresholds on these values behave the same. NZ_V is one octave's range.
#define NZ_R(q) (nz(q).r + 0.047)
#define NZ_B(q) (nz(q).b + 0.047)
#define NZ_A(q) (nz(q).a + 0.047)
#define NZ_V(q) (nz(q).g * (1.0/0.875))
#define NZS_R(q) (nzs(q).r + 0.047)
#define NZS_B(q) (nzs(q).b + 0.047)
#define GRIT_FINE(q) (0.11*nzs(q).g)   // finer grit at an unrelated scale, so the tile doesn't show
#endif
vec3 toLin(vec3 c){ return pow(c, vec3(2.2)); }
vec3 rockColor(vec3 p, vec3 n){
  float warp = (NZ_R(p*0.01) - 0.5)*8.0 + (NZ_V(p*0.07) - 0.5)*2.0;
  float h = p.y + warp;
  vec3 c = vec3(0.46,0.34,0.34);                                   // purple-grey shale
  c = mix(c, vec3(0.64,0.31,0.19), smoothstep(14.5,17.0,h));      // rust
  c = mix(c, vec3(0.53,0.24,0.15), smoothstep(36.5,39.0,h));      // deep red
  c = mix(c, vec3(0.76,0.42,0.23), smoothstep(62.5,65.0,h));      // orange
  c = mix(c, vec3(0.90,0.78,0.60), smoothstep(88.5,91.0,h));      // cream sandstone
  c = mix(c, vec3(0.72,0.64,0.54), smoothstep(110.5,113.0,h));    // buff cap rock
  float bed = 0.5+0.5*sin(h*2.3), bed2 = 0.5+0.5*sin(h*0.61+2.0);
  c *= 0.84 + 0.10*bed + 0.10*bed2;
  c *= 0.80 + 0.40*NZ_B(p*vec3(0.04,0.12,0.04));
  float steep = 1.0 - smoothstep(0.35, 0.75, abs(n.y));
  float streak = NZ_A(vec3(p.x*0.09, p.y*0.006, p.z*0.09));
  c *= mix(1.0, 0.55, smoothstep(0.50, 0.70, streak) * steep);  // desert varnish
  float flat_ = smoothstep(0.70, 0.9, n.y);
  vec3 sand = vec3(0.86,0.63,0.44) * (0.86 + 0.28*NZ_V(p*0.6));
  c = mix(c, sand, flat_ * (0.55 + 0.45*smoothstep(0.4,0.6,NZ_R(p*0.05))));
  return toLin(c);
}
`;
// baked light: ?bake=0 turns it off; ?ao and ?bounce scale the sky shadowing and bounce light.
// Bounce is single-bounce maths scaled up (3.5x) to stand in for the many bounces between walls.
const BAKE = num('bake', 1) > 0, AO_K = num('ao', 0.55), BOUNCE_K = num('bounce', 3.5);
function makeRockMaterial() {
  const m = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.93, metalness: 0 });
  m.defines = {};
  if (LIVE_NOISE) m.defines.LIVE_NOISE = '';
  if (BAKE) m.defines.USE_BAKE = '';
  m.userData.bounce = { value: new THREE.Color(0, 0, 0) };
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uBump = { value: num('bump', 1.1) };
    sh.uniforms.uNoise = { value: NOISE_TEX };
    sh.uniforms.uBounce = m.userData.bounce;
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>
        varying vec3 vWPos;
        varying vec3 vWNorm;
        #ifdef USE_BAKE
          attribute vec2 aBake;   // x: sky visibility, y: bounce light (per vertex, or per boulder)
          varying vec2 vBake;
        #endif`)
      .replace('#include <project_vertex>', `#include <project_vertex>
        #ifdef USE_BAKE
          vBake = aBake;
          #ifdef USE_INSTANCING
            vBake.x *= mix(0.5, 1.0, smoothstep(-0.55, 0.6, position.y));   // a boulder's own underside
          #endif
        #endif
        vec4 wp_ = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          wp_ = instanceMatrix * wp_;
        #endif
        vWPos = (modelMatrix * wp_).xyz;
        vWNorm = inverseTransformDirection(transformedNormal, viewMatrix);`);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\n' + ROCK_GLSL + `
        #ifdef USE_BAKE
          varying vec2 vBake;
          uniform vec3 uBounce;
        #endif`)
      .replace('#include <aomap_fragment>', `
        #ifdef USE_BAKE
          reflectedLight.indirectDiffuse *= vBake.x;
          reflectedLight.indirectDiffuse += uBounce * vBake.y * BRDF_Lambert(material.diffuseColor);
        #endif
        #include <aomap_fragment>`)
      .replace('#include <color_fragment>', '#include <color_fragment>\n diffuseColor.rgb = rockColor(vWPos, normalize(vWNorm));')
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        {
          // fade the surface detail out by distance, and where a pixel covers more rock than the
          // detail's own scale (there it can only turn into blocky 2x2-pixel speckle)
          float px = length(fwidth(vWPos));
          float fade = (1.0 - smoothstep(60.0, 450.0, length(vViewPosition))) * (1.0 - smoothstep(0.12, 0.45, px));
          if (fade > 0.0) {
            vec3 Pw = vWPos;
            float fl = smoothstep(0.82, 0.96, normalize(vWNorm).y);
            // grit, vertical fluting on the walls, and wind ripples on flat sand
            float grit = NZS_R(Pw*0.35) + GRIT_FINE(Pw*1.47 + 5.3);
            float hb = grit*0.7*(1.0-0.7*fl) + NZS_B(Pw*vec3(0.1,0.8,0.1))*1.1*(1.0-fl)
                     + fl * 0.16 * sin(dot(Pw.xz, vec2(0.83,0.55))*2.4 + NZ_A(Pw*0.07)*7.0);
            vec3 sp = -vViewPosition;
            vec3 dpdx = dFdx(sp), dpdy = dFdy(sp);
            float dhx = dFdx(hb), dhy = dFdy(hb);
            vec3 r1 = cross(dpdy, normal), r2 = cross(normal, dpdx);
            float det = dot(dpdx, r1);
            vec3 grad = sign(det) * (dhx*r1 + dhy*r2);
            normal = normalize(abs(det)*normal - grad * uBump * fade);
          }
        }`);
  };
  return m;
}

function softDot(size, stops) {
  const c = document.createElement('canvas'); c.width = c.height = size;
  const g = c.getContext('2d'); const r = size / 2;
  const gr = g.createRadialGradient(r, r, 0, r, r, r);
  for (const [o, col] of stops) gr.addColorStop(o, col);
  g.fillStyle = gr; g.fillRect(0, 0, size, size);
  return new THREE.CanvasTexture(c);
}

// ---------------------------------------------------------------- renderer (created once)
const overlay = document.getElementById('loading');
const overlayMsg = document.getElementById('loadmsg');
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas: document.getElementById('gl'), antialias: true });
} catch (e) {
  overlayMsg.textContent = 'This browser could not start WebGL, so the canyon cannot be drawn here.';
  throw e;
}
renderer.setPixelRatio(DPR);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = num('exp', 0.62);
renderer.shadowMap.autoUpdate = false;   // the world is static: draw shadows once per canyon, not every frame
const pmrem = new THREE.PMREMGenerator(renderer);

// ================================================================ build a whole world from a seed
function buildWorld(SEED) {
  const rand = mulberry32(SEED);
  const OFF = [rand() * 900 + 0.31, rand() * 900 + 0.57, rand() * 900 + 0.73];
  const noise3 = (x, y, z) => perlin.noise(x + OFF[0], y + OFF[1], z + OFF[2]);
  const fbm3 = (x, y, z, oct = 4) => {
    let a = 0.5, f = 1, s = 0;
    for (let i = 0; i < oct; i++) { s += a * noise3(x * f, y * f, z * f); f *= 2.03; a *= 0.5; }
    return s;
  };
  const n1 = (x, k) => perlin.noise(x + OFF[0], k * 3.17 + 0.5, 11.3);

  // ---------------------------------------------- 1. the racing line
  const ph = [rand() * 6.283, rand() * 6.283, rand() * 6.283];
  const headingAt = (s) => 0.6 * Math.sin(s / 300 + ph[0]) + 0.32 * Math.sin(s / 160 + ph[1]) + 0.08 * Math.sin(s / 85 + ph[2]);
  const LEN = 2600;
  const pts = [];
  {
    let x = 0, z = 0;
    for (let s = 0; s <= LEN; s += 10) {
      pts.push(new THREE.Vector3(x, 0, z));
      const h = headingAt(s + 5);
      x += Math.sin(h) * 10; z -= Math.cos(h) * 10;
    }
  }
  const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
  curve.arcLengthDivisions = 3000;
  const L = curve.getLength();
  function frameAt(s) {
    const u = Math.min(1, Math.max(0, s / L));
    const P = curve.getPointAt(u);
    const T = curve.getTangentAt(u); T.y = 0; T.normalize();
    const R = new THREE.Vector3(-T.z, 0, T.x);
    return { P, T, R };
  }

  // ---------------------------------------------- 2. cross-section profile
  const LEDGES = [16, 38, 64, 90, 112];
  const RIM = 130, TALUS_H = 8;
  function sideParams(s, side) {
    const k = side > 0 ? 1 : 2;
    return {
      w: 22 + 13 * n1(s / 240, k),            // floor half-width
      talusW: 9 + 6 * n1(s / 80, k + 10),     // rubble slope at the wall foot
      lean: 0.05 + 0.05 * n1(s / 350, k + 20),
      lw: LEDGES.map((_, i) => Math.max(0.5, 4.5 + 7 * n1(s / 170 + i * 3.1, k + 30 + i))),
    };
  }
  function wallX(p, h) {
    let x = p.w + p.talusW + p.lean * (h - TALUS_H);
    for (let i = 0; i < LEDGES.length; i++) {
      const Lh = LEDGES[i];
      x += p.lw[i] * 0.6 * smooth(Lh - 0.4, Lh + 1.6, h) + p.lw[i] * 0.4 * smooth(Lh + 1.6, Lh + 7, h);
    }
    return x;
  }
  // fixed sample template so every station has the same vertex count
  const FLOOR_F = [0.1, 0.22, 0.34, 0.46, 0.58, 0.7, 0.8, 0.9, 0.97];
  const TALUS_F = [0.12, 0.26, 0.4, 0.55, 0.7, 0.85, 1.0];
  let WALL_H = [];
  for (let h = TALUS_H + 1.25; h < RIM; h += 1.25) WALL_H.push(h);
  for (const Lh of LEDGES) for (const d of [-0.4, 0, 0.4, 0.8, 1.2, 1.6, 2.5, 4, 6]) WALL_H.push(Lh + d);
  WALL_H.push(RIM);
  WALL_H.sort((a, b) => a - b);
  WALL_H = WALL_H.filter((h, i, a) => i === 0 || h - a[i - 1] > 0.2);
  const PLAT_F = [0.015, 0.05, 0.1, 0.17, 0.26, 0.37, 0.5, 0.65, 0.82, 1.0];

  function sideProfile(p) {   // [{x,h,region,t}] from the centre outward (x >= 0)
    const out = [];
    for (const f of FLOOR_F) out.push({ x: f * p.w, h: -0.6 + 0.9 * f * f, region: 0, t: f });
    for (const f of TALUS_F) out.push({ x: p.w + f * p.talusW, h: 0.3 + (TALUS_H - 0.3) * Math.pow(f, 1.6), region: 1, t: f });
    for (const h of WALL_H) out.push({ x: wallX(p, h), h, region: 2, t: h });
    const xr = wallX(p, RIM);
    for (const f of PLAT_F) out.push({ x: xr + 2 + Math.pow(f, 1.4) * 190, h: RIM + 0.8 * (1 - Math.exp(-f * 25)), region: 3, t: f });
    return out;
  }
  const wallDisp = (x, y, z) => 7 * fbm3(x * 0.011, y * 0.018, z * 0.011, 4)
    + 3.5 * fbm3(x * 0.05, y * 0.008, z * 0.05, 3)                     // vertical fluting
    + 1.2 * fbm3(x * 0.14, y * 0.14, z * 0.14, 2)
    + 0.7 * Math.sin(y * 1.1 + 2 * fbm3(x * 0.02, 0, z * 0.02, 1));   // soft-layer grooves
  const floorDisp = (x, z) => 0.6 * fbm3(x * 0.02, 0, z * 0.02, 3) + 0.25 * fbm3(x * 0.09, 3, z * 0.09, 2);
  const plateauDisp = (x, z) => 7 * fbm3(x * 0.006, 7, z * 0.006, 4) + 2 * fbm3(x * 0.03, 9, z * 0.03, 3);

  // ---------------------------------------------- 3. extrude the canyon along the line
  const STEP = 2;
  const S = Math.floor(L / STEP) + 1;
  const frames = [];
  for (let i = 0; i < S; i++) frames.push(frameAt(i * STEP));
  // smoothed signed curvature (+ = turning right) stops the inner side folding over itself
  const hdg = frames.map((f) => Math.atan2(f.T.x, -f.T.z));
  const kap = hdg.map((_, i) => {
    const a = hdg[Math.max(0, i - 1)], b = hdg[Math.min(S - 1, i + 1)];
    let d = b - a; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI;
    return d / (STEP * 2);
  });
  const kapS = kap.map((_, i) => { let s = 0, n = 0; for (let j = -6; j <= 6; j++) { const k = i + j; if (k >= 0 && k < S) { s += kap[k]; n++; } } return s / n; });

  const V = sideProfile(sideParams(0, 1)).length * 2 + 1;
  const pos = new Float32Array(S * V * 3);
  const pw = new THREE.Vector3();
  for (let i = 0; i < S; i++) {
    const { P, R } = frames[i];
    const s = i * STEP;
    const k = kapS[i];
    const inner = Math.abs(k) > 1e-5 ? Math.sign(k) : 0;
    const Rad = Math.abs(k) > 1e-5 ? 1 / Math.abs(k) : 1e9;
    const sides = [-1, 1].map((side) => sideProfile(sideParams(s, side)));
    let vi = i * V;
    const put = (side, e) => {
      let x = e.x;
      if (side === inner) { const c = 0.7 * Rad; if (x > c) x = c + (x - c) * 0.15; }
      pw.copy(P).addScaledVector(R, side * x); pw.y += e.h;
      const X = pw.x, Y = pw.y, Z = pw.z;
      if (e.region === 2 || e.region === 1) {
        const ww = e.region === 2 ? 1 : 0.35 * e.t;
        pw.addScaledVector(R, side * ww * wallDisp(X, Y, Z));
        if (e.region === 1) pw.y += 0.8 * fbm3(X * 0.1, Y * 0.1, Z * 0.1, 2);
      } else if (e.region === 0) {
        pw.y += floorDisp(X, Z);
      } else {
        const lip = Math.min(1, e.t * 6);
        pw.addScaledVector(R, side * (1 - lip) * wallDisp(X, Y, Z));
        pw.y += lip * plateauDisp(X, Z);
      }
      pos[vi * 3] = pw.x; pos[vi * 3 + 1] = pw.y; pos[vi * 3 + 2] = pw.z; vi++;
    };
    for (let j = sides[0].length - 1; j >= 0; j--) put(-1, sides[0][j]);
    put(1, { x: 0, h: -0.6, region: 0, t: 0 });
    for (let j = 0; j < sides[1].length; j++) put(1, sides[1][j]);
  }
  const idx = new Uint32Array((S - 1) * (V - 1) * 6);
  {
    let n = 0;
    for (let i = 0; i < S - 1; i++) for (let j = 0; j < V - 1; j++) {
      const a = i * V + j, b = a + 1, c = a + V, d = c + 1;
      idx[n++] = a; idx[n++] = b; idx[n++] = c;
      idx[n++] = b; idx[n++] = d; idx[n++] = c;
    }
  }
  const canyonGeo = new THREE.BufferGeometry();
  canyonGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  canyonGeo.setIndex(new THREE.BufferAttribute(idx, 1));
  canyonGeo.computeVertexNormals();

  function groundAt(s, xLat) {   // approximate floor/talus height at a lateral offset
    const side = xLat < 0 ? -1 : 1, x = Math.abs(xLat);
    const p = sideParams(s, side);
    const { P, R } = frameAt(s);
    const X = P.x + R.x * xLat, Z = P.z + R.z * xLat;
    if (x <= p.w) { const f = x / p.w; return -0.6 + 0.9 * f * f + floorDisp(X, Z); }
    const f = Math.min(1, (x - p.w) / p.talusW);
    return 0.3 + (TALUS_H - 0.3) * Math.pow(f, 1.6);
  }

  const rockMat = makeRockMaterial();
  const scene = new THREE.Scene();

  // ---------------------------------------------- pick the shot: a spot with a good bend ahead
  let sShip = num('ship', NaN);
  if (isNaN(sShip)) {
    let best = -1;
    for (let s = 200; s <= 1300; s += 10) {
      const t = Math.abs(headingAt(s + 300) - headingAt(s + 40));
      const calm = Math.abs(headingAt(s + 20) - headingAt(s - 20));
      const score = Math.min(t, 0.9) - calm * 2;
      if (score > best) { best = score; sShip = s; }
    }
  }
  const turnSign = Math.sign(headingAt(sShip + 300) - headingAt(sShip + 40)) || 1; // + = right
  const F0 = frameAt(sShip);

  const canyon = new THREE.Mesh(canyonGeo, rockMat);
  canyon.castShadow = canyon.receiveShadow = true;
  scene.add(canyon);

  // ---------------------------------------------- sun + sky
  const elev = THREE.MathUtils.degToRad(num('elev', 46));
  const az = THREE.MathUtils.degToRad(num('az', 50));
  const sunSide = turnSign; // sun on the inside of the bend lights the outer wall we look at
  const horiz = F0.T.clone().multiplyScalar(-Math.cos(az)).addScaledVector(F0.R, sunSide * Math.sin(az)).normalize();
  const sunDir = horiz.multiplyScalar(Math.cos(elev)).addScaledVector(UP, Math.sin(elev)).normalize();

  const skyUniforms = (sky) => {
    const u = sky.material.uniforms;
    u.turbidity.value = num('turb', 3.2); u.rayleigh.value = num('ray', 2.4);
    u.mieCoefficient.value = 0.003; u.mieDirectionalG.value = 0.8;
    u.sunPosition.value.copy(sunDir);
  };
  const sky = new Sky(); sky.scale.setScalar(20000); skyUniforms(sky); scene.add(sky);
  const envScene = new THREE.Scene();
  const sky2 = new Sky(); sky2.scale.setScalar(20000); skyUniforms(sky2); envScene.add(sky2);
  const envRT = pmrem.fromScene(envScene);
  const envTex = envRT.texture;
  sky2.geometry.dispose(); sky2.material.dispose();

  scene.fog = new THREE.FogExp2(new THREE.Color(Q.get('fog') ?? '#c9a98d'), num('fogd', 0.0011));

  const sun = new THREE.DirectionalLight(0xffd9b0, num('sun', 3.4));
  const focus = frameAt(sShip + 260).P;
  sun.position.copy(focus).addScaledVector(sunDir, 1500);
  sun.target.position.copy(focus);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  Object.assign(sun.shadow.camera, { left: -650, right: 650, top: 650, bottom: -650, near: 10, far: 3500 });
  sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.6;
  scene.add(sun, sun.target);
  scene.add(new THREE.HemisphereLight(new THREE.Color(Q.get('hsky') ?? '#c4b2a6'), 0xa8552f, num('hemi', 1.35)));

  // ---------------------------------------------- boulders + pebbles (instanced)
  function rockGeo(seedOff) {
    let g = new THREE.IcosahedronGeometry(1, 3);
    g.deleteAttribute('normal'); g.deleteAttribute('uv');
    g = mergeVertices(g);
    const p = g.attributes.position, v = new THREE.Vector3();
    const cuts = [];
    for (let k = 0; k < 9; k++) cuts.push([new THREE.Vector3(rand() - 0.5, rand() - 0.5, rand() - 0.5).normalize(), 0.62 + rand() * 0.3]);
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const d = 1 + 0.35 * fbm3(v.x * 1.3 + seedOff, v.y * 1.3, v.z * 1.3, 3) + 0.08 * fbm3(v.x * 5, v.y * 5 + seedOff, v.z * 5, 2);
      v.multiplyScalar(d);
      for (const [n, off] of cuts) { const e = v.dot(n) - off; if (e > 0) v.addScaledVector(n, -e); } // fractured faces
      v.y = Math.max(v.y, -0.55) * (v.y > 0 ? 0.8 : 1); // flatter base
      p.setXYZ(i, v.x, v.y, v.z);
    }
    g.computeVertexNormals();
    return g;
  }
  const dummy = new THREE.Object3D();
  const scatter = [];   // [instanced mesh, [[s, lateral, y, size], ...]] for the light bake
  for (let vI = 0; vI < 3; vI++) {
    const place = [];
    const PER = 160;
    const im = new THREE.InstancedMesh(rockGeo(vI * 41.7), rockMat, PER);
    im.castShadow = im.receiveShadow = true;
    let n = 0, guard = 0;
    while (n < PER && guard++ < 5000) {
      const s = sShip - 30 + rand() * 950;
      const side = rand() < 0.5 ? -1 : 1;
      const p = sideParams(s, side);
      const onTalus = rand() < 0.65;
      const xAbs = onTalus ? p.w + rand() * p.talusW * 0.85 : rand() * (p.w - 2);
      if (!onTalus && xAbs < 9 && s < sShip + 420) continue;  // keep the racing line clear near the camera
      const size = onTalus ? 1 + Math.pow(rand(), 2) * 4.5 : 0.5 + Math.pow(rand(), 3) * 2.8;
      const { P, R } = frameAt(s);
      dummy.position.copy(P).addScaledVector(R, side * xAbs);
      dummy.position.y = groundAt(s, side * xAbs) + size * 0.25;
      dummy.rotation.set(rand() * 0.6, rand() * 6.28, rand() * 0.6);
      dummy.scale.set(size * (0.8 + rand() * 0.5), size * (0.6 + rand() * 0.4), size * (0.8 + rand() * 0.5));
      dummy.updateMatrix();
      im.setMatrixAt(n++, dummy.matrix);
      place.push([s, side * xAbs, dummy.position.y, size]);
    }
    im.count = n;
    scene.add(im);
    scatter.push([im, place, true]);
  }
  {
    const im = new THREE.InstancedMesh(rockGeo(311.3), rockMat, 1400);
    im.receiveShadow = true;
    const place = [];
    for (let n = 0; n < 1400; n++) {
      const s = sShip - 25 + Math.pow(rand(), 1.3) * 520;
      const side = rand() < 0.5 ? -1 : 1;
      const p = sideParams(s, side);
      const xAbs = rand() * (p.w + p.talusW * 0.3);
      const size = 0.1 + Math.pow(rand(), 2.5) * 0.5;
      const { P, R } = frameAt(s);
      dummy.position.copy(P).addScaledVector(R, side * xAbs);
      dummy.position.y = groundAt(s, side * xAbs) + size * 0.15;
      dummy.rotation.set(rand() * 3, rand() * 6.28, rand() * 3);
      dummy.scale.set(size, size * (0.5 + rand() * 0.4), size * (0.8 + rand() * 0.4));
      dummy.updateMatrix(); im.setMatrixAt(n, dummy.matrix);
      place.push([s, side * xAbs, dummy.position.y, size]);
    }
    scene.add(im);
    scatter.push([im, place, false]);
  }

  // ---------------------------------------------- natural arch set piece
  let archInfo = null;
  {
    const sArch = sShip + num('arch', 175);
    const { P, T, R } = frameAt(sArch);
    const pl = sideParams(sArch, -1), pr = sideParams(sArch, 1);
    const hl = 48, hr = 42, apex = 74;
    const xl = -(wallX(pl, hl) + 16), xr = wallX(pr, hr) + 16;
    const ctrl = [
      [xl, hl - 6], [xl * 0.75, hl + 6], [xl * 0.4, apex - 2], [0, apex], [xr * 0.4, apex - 3], [xr * 0.75, hr + 7], [xr, hr - 6],
    ].map(([x, h]) => P.clone().addScaledVector(R, x).add(new THREE.Vector3(0, h, 0)));
    const ac = new THREE.CatmullRomCurve3(ctrl, false, 'centripetal');
    const NT = 160, NR = 28;
    const ap = new Float32Array((NT + 1) * NR * 3);
    const v = new THREE.Vector3(), c = new THREE.Vector3(), tg = new THREE.Vector3(), nrm = new THREE.Vector3();
    for (let i = 0; i <= NT; i++) {
      const t = i / NT;
      ac.getPointAt(t, c); ac.getTangentAt(t, tg);
      nrm.crossVectors(tg, T).normalize();               // in the cross-section plane
      const leg = Math.pow(1 - Math.sin(Math.PI * t), 2);
      const a = 6.5 + 11 * leg, b = 9 + 12 * leg;          // thickness (in-plane), depth (along canyon)
      for (let j = 0; j < NR; j++) {
        const th = (j / NR) * Math.PI * 2;
        v.copy(c).addScaledVector(nrm, Math.cos(th) * a).addScaledVector(T, Math.sin(th) * b);
        const dir = v.clone().sub(c).normalize();
        const d = 3.2 * fbm3(v.x * 0.05, v.y * 0.05, v.z * 0.05, 4) + 1.1 * fbm3(v.x * 0.16, v.y * 0.3, v.z * 0.16, 2);
        v.addScaledVector(dir, d);
        const o = (i * NR + j) * 3; ap[o] = v.x; ap[o + 1] = v.y; ap[o + 2] = v.z;
      }
    }
    const ai = [];
    for (let i = 0; i < NT; i++) for (let j = 0; j < NR; j++) {
      const a = i * NR + j, b = i * NR + ((j + 1) % NR), c2 = a + NR, d = b + NR;
      ai.push(a, c2, b, b, c2, d);
    }
    const ag = new THREE.BufferGeometry();
    ag.setAttribute('position', new THREE.BufferAttribute(ap, 3));
    ag.setIndex(ai); ag.computeVertexNormals();
    const arch = new THREE.Mesh(ag, rockMat);
    arch.castShadow = arch.receiveShadow = true;
    scene.add(arch);
    archInfo = { geo: ag, P, R, i: Math.round(sArch / STEP) };
  }

  // ---------------------------------------------- baked light (computed once per canyon)
  // The canyon is a run of cross-sections, so light is worked out in each one, in 2D:
  //  - sky: how much of the sky each point sees past the walls and ledges (deep, narrow
  //    floors and low walls see little, so their ambient light is dimmed), times a
  //    crevice term from the neighbouring cross-sections and contact shadow under boulders;
  //  - bounce: sunlight reflected off the sunlit parts of the cross-section (the orange glow
  //    that fills a canyon's shadows).
  // The results go in a per-vertex attribute (per instance for boulders), read by the shader.
  const bakeT0 = performance.now();
  if (BAKE) {
    const PI = Math.PI, H = PI / 2;
    const vf = (a1, a2, phi) => {   // 2D view factor of the directions a1..a2 for a surface facing phi
      let r = 0;
      for (const q of [phi - 2 * PI, phi, phi + 2 * PI]) {
        const lo = Math.max(a1, q - H), hi = Math.min(a2, q + H);
        if (hi > lo) r += (Math.sin(hi - q) - Math.sin(lo - q)) / 2;
      }
      return r;
    };
    const RMIN = 3;            // ignore occluders closer than this: small wiggles are the crevice term's job
    const nrm = canyonGeo.attributes.normal.array;
    const bake = new Float32Array(S * V * 2);
    const LX = new Float32Array(S * V);                 // lateral offset of every vertex (for contact shadows)
    const X = new Float32Array(V), Y = new Float32Array(V), NX = new Float32Array(V), NY = new Float32Array(V);
    const SR = new Float32Array(V), SL = new Float32Array(V), EM = new Float32Array(V), DL = new Float32Array(V);
    const emit = new Int32Array(V);
    // sky and bounce for a point (x, y) with 2D normal (nx, ny) in the current cross-section
    const occl = { r: 0, l: 0 };
    function horizon(x, y, skip) {
      let sr = -1e9, sl = -1e9;
      for (let j = 0; j < V; j += 2) {
        if (j === skip) continue;
        const dx = X[j] - x, dy = Y[j] - y;
        if (dx * dx + dy * dy < RMIN * RMIN) continue;
        if (dx > 0.05) { const k = dy / dx; if (k > sr) sr = k; }
        else if (dx < -0.05) { const k = dy / -dx; if (k > sl) sl = k; }
        else if (dy > 0) { sr = sl = 1e9; }
      }
      occl.r = sr; occl.l = sl;
    }
    const skyOf = (nx, ny, sr, sl) => {
      const phi = Math.atan2(ny, nx);
      const a1 = Math.max(0, Math.atan(sr)), a2 = Math.min(PI, PI - Math.max(0, Math.atan(sl)));
      const open = vf(0, PI, phi), seen = a2 > a1 ? vf(a1, a2, phi) : 0;
      return 1 - AO_K * Math.max(0, open - seen);
    };
    function bounceAt(x, y, nx, ny, ne) {
      let g = 0;
      for (let e = 0; e < ne; e++) {
        const j = emit[e];
        const dx = X[j] - x, dy = Y[j] - y, r2 = dx * dx + dy * dy;
        if (r2 < 2.25) continue;
        const r = Math.sqrt(r2);
        const ci = (nx * dx + ny * dy) / r, cj = -(NX[j] * dx + NY[j] * dy) / r;
        if (ci <= 0 || cj <= 0) continue;
        g += EM[j] * ci * cj / (2 * r) * DL[j];
      }
      return g;
    }
    function loadRing(i) {
      const { P, R } = frames[i];
      for (let j = 0; j < V; j++) {
        const o = (i * V + j) * 3;
        const px = pos[o] - P.x, pz = pos[o + 2] - P.z;
        X[j] = px * R.x + pz * R.z; Y[j] = pos[o + 1] - P.y;
        const nx = nrm[o] * R.x + nrm[o + 2] * R.z, ny = nrm[o + 1], l = Math.hypot(nx, ny) || 1;
        NX[j] = nx / l; NY[j] = ny / l;
      }
      // sunlit emitters: sun direction within this cross-section, horizon test, N·L
      const sx = sunDir.x * R.x + sunDir.z * R.z, sy = sunDir.y;
      let ne = 0;
      for (let j = 0; j < V; j += 2) {
        horizon(X[j], Y[j], j); SR[j] = occl.r; SL[j] = occl.l;
        const o = (i * V + j) * 3;
        const ndl = nrm[o] * sunDir.x + nrm[o + 1] * sunDir.y + nrm[o + 2] * sunDir.z;
        const lit = Math.abs(sx) < 1e-3 || (sx > 0 ? occl.r * sx < sy : occl.l * -sx < sy);
        EM[j] = lit && ndl > 0 ? ndl : 0;
        if (EM[j] > 0) {
          const a = Math.max(0, j - 1), b = Math.min(V - 1, j + 1);
          DL[j] = Math.hypot(X[b] - X[a], Y[b] - Y[a]);
          emit[ne++] = j;
        }
      }
      return ne;
    }
    for (let i = 0; i < S; i++) {
      const ne = loadRing(i);
      for (let j = 0; j < V; j++) {
        const v = i * V + j;
        LX[v] = X[j];
        if (j % 2) { horizon(X[j], Y[j], j); SR[j] = occl.r; SL[j] = occl.l; }
        let ao = skyOf(NX[j], NY[j], SR[j], SL[j]);
        // crevices along the canyon: neighbours (2, 4, 8 m away) bulging in front of this point
        let cav = 0;
        const o = v * 3;
        for (const d of [1, 2, 4]) {
          if (i - d < 0 || i + d >= S) continue;
          const a = (v - d * V) * 3, b = (v + d * V) * 3;
          const mx = (pos[a] + pos[b]) / 2 - pos[o], my = (pos[a + 1] + pos[b + 1]) / 2 - pos[o + 1], mz = (pos[a + 2] + pos[b + 2]) / 2 - pos[o + 2];
          cav += Math.max(0, mx * nrm[o] + my * nrm[o + 1] + mz * nrm[o + 2]) / (d * STEP);
        }
        ao *= 1 - Math.min(0.45, cav * 0.9);
        bake[v * 2] = ao;
        bake[v * 2 + 1] = bounceAt(X[j], Y[j], NX[j], NY[j], ne);
      }
    }
    // boulders: per-instance values from the cross-section they sit in, plus contact shadow
    // on the ground around the bigger ones
    const ringAt = (s) => Math.min(S - 1, Math.max(0, Math.round(s / STEP)));
    let ringLoaded = -1, ne = 0;
    for (const [im, place, contact] of scatter) {
      const ib = new Float32Array(place.length * 2);
      const order = place.map((_, k) => k).sort((a, b) => place[a][0] - place[b][0]);   // one ring load per station
      order.forEach((k) => {
        const [s, lat, y, size] = place[k];
        const i = ringAt(s);
        if (i !== ringLoaded) { ne = loadRing(i); ringLoaded = i; }
        const h = y - frames[i].P.y + size * 0.5;
        horizon(lat, h, -1);
        ib[k * 2] = skyOf(0, 1, occl.r, occl.l);
        ib[k * 2 + 1] = bounceAt(lat, h, 0, 1, ne) * 0.6 + bounceAt(lat, h, Math.sign(-lat) || 1, 0, ne) * 0.4;
        if (!contact) return;
        const reach = 2.2 * size;
        for (let ii = ringAt(s - reach); ii <= ringAt(s + reach); ii++) {
          const ds = ii * STEP - s;
          for (let j = 0; j < V; j++) {
            const v = ii * V + j, dl = LX[v] - lat, d = Math.sqrt(ds * ds + dl * dl);
            if (d < reach) bake[v * 2] *= 1 - 0.55 * (1 - smooth(0.55 * size, reach, d));
          }
        }
      });
      im.geometry.setAttribute('aBake', new THREE.InstancedBufferAttribute(ib, 2));
    }
    // the arch: each vertex against the cross-section it spans
    {
      const { geo, P, R, i } = archInfo;
      ne = loadRing(i);
      const ap = geo.attributes.position.array, an = geo.attributes.normal.array, n = ap.length / 3;
      const ab = new Float32Array(n * 2);
      for (let k = 0; k < n; k++) {
        const o = k * 3, x = (ap[o] - P.x) * R.x + (ap[o + 2] - P.z) * R.z, y = ap[o + 1] - P.y;
        let nx = an[o] * R.x + an[o + 2] * R.z, ny = an[o + 1]; const l = Math.hypot(nx, ny) || 1; nx /= l; ny /= l;
        horizon(x, y, -1);
        ab[k * 2] = skyOf(nx, ny, occl.r, occl.l);
        ab[k * 2 + 1] = bounceAt(x, y, nx, ny, ne);
      }
      geo.setAttribute('aBake', new THREE.BufferAttribute(ab, 2));
    }
    canyonGeo.setAttribute('aBake', new THREE.BufferAttribute(bake, 2));
    // bounce light = sun colour x average rock reflectance x the geometric factor above
    rockMat.userData.bounce.value.copy(sun.color).multiplyScalar(sun.intensity * BOUNCE_K).multiply(new THREE.Color(0.5, 0.24, 0.11));
  }
  const bakeMs = Math.round(performance.now() - bakeT0);

  // ---------------------------------------------- race gates
  const gateMat = new THREE.MeshStandardMaterial({ color: 0x0a1418, emissive: new THREE.Color(0x46e6ff), emissiveIntensity: 7, roughness: 0.4 });
  const membraneMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(0x46e6ff).multiplyScalar(0.25), transparent: true, opacity: 0.6, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide });
  const gateDs = [120, 210];
  for (const ds of gateDs) {
    const { P, T, R } = frameAt(sShip + ds);
    const g = new THREE.Group();
    g.add(new THREE.Mesh(new THREE.TorusGeometry(8.5, 0.32, 12, 96), gateMat));
    const tick = new THREE.Mesh(new THREE.TorusGeometry(9.3, 0.12, 8, 96, Math.PI * 0.35), gateMat);
    tick.rotation.z = Math.PI * 0.32; g.add(tick);
    const tick2 = tick.clone(); tick2.rotation.z = Math.PI * 1.32; g.add(tick2);
    g.add(new THREE.Mesh(new THREE.CircleGeometry(8.3, 64), membraneMat));
    g.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(R, UP, T.clone().negate()));
    g.position.copy(P).add(new THREE.Vector3(0, 10, 0));
    scene.add(g);
  }

  // ---------------------------------------------- the ship (placeholder built from primitives)
  const ship = new THREE.Group();
  {
    const hull = new THREE.MeshPhysicalMaterial({ color: 0xeef1f4, metalness: 0.25, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.15, envMap: envTex, envMapIntensity: 0.12 });
    const dark = new THREE.MeshPhysicalMaterial({ color: 0x2c3238, metalness: 0.85, roughness: 0.32, envMap: envTex, envMapIntensity: 0.15 });
    const glass = new THREE.MeshPhysicalMaterial({ color: 0x0b1820, metalness: 0.9, roughness: 0.05, clearcoat: 1, envMap: envTex, envMapIntensity: 0.25 });
    const glow = new THREE.MeshStandardMaterial({ color: 0x000000, emissive: new THREE.Color(0x52eaff), emissiveIntensity: 4.2 });
    const accent = new THREE.MeshStandardMaterial({ color: 0x00b8d4, emissive: new THREE.Color(0x00c8ff), emissiveIntensity: 2.2, roughness: 0.3 });
    const add = (geo, mat, x, y, z, setup) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); if (setup) setup(m); m.castShadow = true; ship.add(m); return m; };

    const prof = [[0, 3.6], [0.3, 2.9], [0.62, 1.7], [0.82, 0.3], [0.86, -0.9], [0.74, -2.1], [0.5, -2.75], [0, -2.85]]
      .map(([r, y]) => new THREE.Vector2(r, y));
    add(new THREE.LatheGeometry(prof, 32), hull, 0, 0, 0, (m) => { m.rotation.x = -Math.PI / 2; m.scale.set(1.15, 1, 0.52); });
    add(new THREE.SphereGeometry(0.55, 32, 16), glass, 0, 0.33, -0.55, (m) => m.scale.set(0.95, 0.62, 2.1));
    for (const sx of [-1, 1]) {
      add(new THREE.CylinderGeometry(0.42, 0.52, 3.6, 24), dark, sx * 1.75, -0.08, 0.75, (m) => { m.rotation.x = Math.PI / 2; });
      add(new THREE.SphereGeometry(0.42, 24, 12), hull, sx * 1.75, -0.08, -1.05, (m) => m.scale.set(1, 1, 1.9));
      add(new THREE.CylinderGeometry(0.36, 0.36, 0.08, 24), glow, sx * 1.75, -0.08, 2.58, (m) => { m.rotation.x = Math.PI / 2; });
      add(new THREE.BoxGeometry(1.25, 0.1, 1.9), hull, sx * 0.95, -0.05, 0.6, (m) => { m.rotation.z = sx * -0.08; });
      add(new THREE.BoxGeometry(0.06, 0.06, 2.6), accent, sx * 0.72, 0.16, 0.2);
      add(new THREE.BoxGeometry(0.07, 0.75, 1.1), hull, sx * 1.75, 0.45, 1.65, (m) => { m.rotation.x = -0.35; m.rotation.z = sx * -0.25; });
      // exhaust plume: additive cone, bright at the nozzle and fading backward
      const cone = new THREE.ConeGeometry(0.24, 3.2, 24, 6, true);
      const cols = [], p = cone.attributes.position;
      for (let i = 0; i < p.count; i++) { const k = Math.pow(Math.max(0, (1.6 - p.getY(i)) / 3.2), 2.6); cols.push(0.35 * k, 0.95 * k, 1.2 * k); }
      cone.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
      const pm = new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, fog: false });
      pm.color.setScalar(0.9);
      const plume = new THREE.Mesh(cone, pm); plume.rotation.x = Math.PI / 2; plume.position.set(sx * 1.75, -0.08, 2.62 + 1.6);
      ship.add(plume);
    }
    for (const [x, z] of [[-0.5, -1.2], [0.5, -1.2], [-0.5, 1.4], [0.5, 1.4]]) add(new THREE.CylinderGeometry(0.28, 0.28, 0.05, 20), glow, x, -0.46, z);
    const pl = new THREE.PointLight(0x58e6ff, 18, 9, 2); pl.position.set(0, -1.2, 0.4); ship.add(pl);
    const tl = new THREE.PointLight(0x58e6ff, 25, 10, 2); tl.position.set(0, 0, 4.2); ship.add(tl);
  }
  {
    const { P, T, R } = F0;
    const lat = num('lat', 2.5) * -turnSign;
    const sx = new THREE.Vector3().copy(P).addScaledVector(R, lat);
    ship.position.copy(sx); ship.position.y = groundAt(sShip, lat) + num('hover', 3.2);
    ship.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(R, UP, T.clone().negate()));
    ship.rotateZ(-turnSign * THREE.MathUtils.degToRad(num('bank', 22)));
    ship.rotateX(THREE.MathUtils.degToRad(-2.5));
    ship.scale.setScalar(1.15);
    scene.add(ship);

    // cyan glow on the sand under the ship
    const dec = new THREE.Mesh(new THREE.PlaneGeometry(5, 8), new THREE.MeshBasicMaterial({
      map: softDot(128, [[0, 'rgba(90,230,255,1)'], [0.4, 'rgba(60,200,255,.35)'], [1, 'rgba(0,0,0,0)']]),
      transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0.14, polygonOffset: true, polygonOffsetFactor: -4,
    }));
    dec.rotation.x = -Math.PI / 2; dec.rotation.z = -Math.atan2(T.x, -T.z);
    dec.position.set(sx.x, groundAt(sShip, lat) + 0.35, sx.z);
    scene.add(dec);

    // kicked-up dust trailing behind and under the ship
    const dp = [], dcol = [];
    for (let k = 0; k < 900; k++) {
      const back = Math.pow(rand(), 0.8) * 16 - 1.5;
      const spread = (rand() - 0.5) * (2.5 + back * 0.7);
      const fs = sShip - back;
      const { P: Pd, R: Rd } = frameAt(fs);
      const lx = lat + spread;
      const y = groundAt(fs, lx) + 0.15 + Math.pow(rand(), 2) * (0.4 + back * 0.12);
      dp.push(Pd.x + Rd.x * lx, y, Pd.z + Rd.z * lx);
      const b = 0.55 + rand() * 0.3; dcol.push(0.95 * b, 0.72 * b, 0.55 * b);
    }
    const dgeo = new THREE.BufferGeometry();
    dgeo.setAttribute('position', new THREE.Float32BufferAttribute(dp, 3));
    dgeo.setAttribute('color', new THREE.Float32BufferAttribute(dcol, 3));
    scene.add(new THREE.Points(dgeo, new THREE.PointsMaterial({
      size: 0.9, map: softDot(64, [[0, 'rgba(255,255,255,1)'], [1, 'rgba(255,255,255,0)']]),
      vertexColors: true, transparent: true, opacity: 0.22, depthWrite: false,
    })));
  }

  // ---------------------------------------------- chase camera (fov is set per screen shape in layout())
  const camera = new THREE.PerspectiveCamera(62, 1, 0.3, 40000);
  {
    const back = num('camback', 13);
    const C = frameAt(sShip - back);
    camera.position.copy(C.P).addScaledVector(C.R, num('camlat', 1.0) * turnSign * -1);
    camera.position.y = groundAt(sShip - back, 0) + num('camh', 7.0);
    const look = frameAt(sShip + num('lookahead', 70)).P.clone();
    look.y = num('looky', 9);
    camera.lookAt(look);
    camera.updateMatrixWorld();
  }
  // orbit pivot: on the view ray, as far away as the ship, so taking control causes no jump
  const pivot = camera.position.clone().addScaledVector(camera.getWorldDirection(new THREE.Vector3()), camera.position.distanceTo(ship.position));
  const roll0 = turnSign * THREE.MathUtils.degToRad(num('camroll', 4));

  // ---------------------------------------------- keep an orbiting camera inside the canyon
  const i0 = Math.max(0, Math.floor((sShip - 400) / STEP)), i1 = Math.min(S - 1, Math.ceil((sShip + 400) / STEP));
  function isFree(p) {
    let best = Infinity, bi = i0;
    for (let i = i0; i <= i1; i++) { const P = frames[i].P; const d = (p.x - P.x) ** 2 + (p.z - P.z) ** 2; if (d < best) { best = d; bi = i; } }
    const { P, R } = frames[bi];
    const s = bi * STEP, lat = (p.x - P.x) * R.x + (p.z - P.z) * R.z, h = p.y - P.y;
    if (h > RIM + 4) return true;
    if (h < groundAt(s, lat) + 1.2) return false;
    const prm = sideParams(s, lat < 0 ? -1 : 1);
    return Math.abs(lat) < wallX(prm, Math.min(Math.max(h, TALUS_H), RIM)) - 9;   // margin for the noise bulges
  }
  const vanish = frameAt(sShip + 220).P.clone(); vanish.y = 25;

  // ---------------------------------------------- HUD bits driven by the generator
  document.getElementById('seedline').textContent = 'DAILY CANYON · SEED ' + fmtSeed(SEED);
  const chunk = Math.floor(sShip / 200);
  document.getElementById('chunks').textContent = `CHUNKS ${chunk}–${chunk + 4} OF ∞`;
  {
    const cv = document.getElementById('map'), g = cv.getContext('2d');
    const Wm = cv.width, cx = Wm / 2, cy = Wm * 0.64, sc = Wm / 1300;
    g.clearRect(0, 0, Wm, Wm);
    const h0 = Math.atan2(F0.T.x, -F0.T.z);
    const toMap = (v) => {
      const dx = v.x - F0.P.x, dz = v.z - F0.P.z;
      const fwd = dx * Math.sin(h0) - dz * Math.cos(h0);
      const right = dx * Math.cos(h0) + dz * Math.sin(h0);
      return [cx + right * sc, cy - fwd * sc];
    };
    const path = [];
    for (let s = Math.max(0, sShip - 500); s < Math.min(L, sShip + 1100); s += 8) path.push(toMap(frameAt(s).P));
    g.lineCap = g.lineJoin = 'round';
    g.strokeStyle = 'rgba(230,150,100,.35)'; g.lineWidth = 34; g.beginPath(); path.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke();
    g.strokeStyle = 'rgba(255,225,190,.9)'; g.lineWidth = 6; g.stroke();
    g.fillStyle = '#46e6ff';
    for (const ds of [...gateDs, 300, 390, 480, 600, 720]) { const [x, y] = toMap(frameAt(sShip + ds).P); g.beginPath(); g.arc(x, y, 6, 0, 7); g.fill(); }
    g.save(); g.translate(cx, cy); g.fillStyle = '#ffffff'; g.shadowColor = '#46e6ff'; g.shadowBlur = 12;
    g.beginPath(); g.moveTo(0, -16); g.lineTo(10, 12); g.lineTo(0, 6); g.lineTo(-10, 12); g.closePath(); g.fill(); g.restore();
  }

  // ---------------------------------------------- post-processing
  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), num('bloom', 0.5), 0.55, num('thresh', 2.4));
  composer.addPass(bloom);
  const blur = new ShaderPass({   // radial speed blur, centred on the vanishing point of the track ahead
    uniforms: { tDiffuse: { value: null }, center: { value: new THREE.Vector2(0.5, 0.5) }, strength: { value: num('blur', 0.045) }, aspect: { value: 1 } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `uniform sampler2D tDiffuse; uniform vec2 center; uniform float strength; uniform float aspect; varying vec2 vUv;
      void main(){
        vec2 d = vUv - center; float r = length(d * vec2(aspect, 1.0));
        float amt = strength * smoothstep(0.3, 1.0, r);
        vec4 acc = vec4(0.0);
        for (int i = 0; i < 20; i++) { float t = float(i) / 19.0; acc += texture2D(tDiffuse, vUv - d * amt * t); }
        gl_FragColor = acc / 20.0;
      }`,
  });
  composer.addPass(blur);
  composer.addPass(new OutputPass());

  const sunU = new THREE.Vector3().crossVectors(sunDir, UP).normalize(), sunV = new THREE.Vector3().crossVectors(sunU, sunDir);
  return { seed: SEED, scene, camera, composer, bloom, blur, vanish, sun, sunBase: sun.position.clone(), sunU, sunV, envRT, pivot, roll0, roll: roll0, touched: false, isFree, info: { sShip, turnSign, verts: S * V, bakeMs } };
}

// ================================================================ layout, render, camera controls, regenerate
const BLUR = num('blur', 0.045);
const DAMP = 0.12;                  // OrbitControls easing per 1/60 s
let world = null, controls = null, currentSeed = null, busy = false;
let moving = false, rafId = 0, still = 0, renders = 0, coastUntil = 0, lastT = 0, liteShown = false;
const tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3();
const hint = document.getElementById('hint');
const resetBtn = document.getElementById('resetview');

// While the camera moves, frames skip the glow and speed blur (two of the costlier full-screen
// passes, and hard to see in a moving picture); the frame it settles on gets them back.
// The resolution stays the same throughout: changing it mid-drag means rebuilding every
// screen-sized buffer, which is itself a visible hitch on phones.
function aimBlur() {
  // the speed blur radiates from the track's vanishing point and fades out when looking away from it
  const { camera, blur, vanish } = world;
  const facing = camera.getWorldDirection(tmpB).dot(tmpA.copy(vanish).sub(camera.position).normalize());
  const vp = tmpA.copy(vanish).project(camera);
  blur.uniforms.center.value.set(vp.x * 0.5 + 0.5, vp.y * 0.5 + 0.5);
  blur.uniforms.strength.value = BLUR * smooth(0.6, 0.95, facing);
}

function renderWorld(lite = false) {
  const { camera, composer, bloom, blur } = world;
  accRestore();
  camera.updateMatrixWorld();
  bloom.enabled = blur.enabled = !lite;
  if (!lite) aimBlur();
  composer.render();
  liteShown = lite;
  renders++;
  acc.k = ACC_N > 0 ? 0 : -1;               // this view can now be refined
  window.__settled = ACC_N === 0 && !lite;
}

// ---------------------------------------------------------------- refine the picture when still
// Once the camera stops, ACC_N more frames are drawn and averaged, one per screen refresh. Each is
// shifted by a fraction of a pixel (smooth edges) and lit from a slightly different point on the
// sun's disc (soft shadow edges), so the picture sharpens and softens over about half a second.
// Moving the camera drops back to single frames straight away.
const ACC_N = Math.max(0, Math.round(num('accum', 32)));
const PENUMBRA = THREE.MathUtils.degToRad(num('penumbra', 0.5));   // sun disc radius for soft shadows
const halton = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
const quadVS = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }';
const acc = {
  a: new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false }),
  b: new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false }),
  blend: new THREE.ShaderMaterial({
    uniforms: { tNew: { value: null }, tAcc: { value: null }, w: { value: 1 } }, vertexShader: quadVS,
    fragmentShader: 'uniform sampler2D tNew, tAcc; uniform float w; varying vec2 vUv; void main(){ gl_FragColor = mix(texture2D(tAcc, vUv), texture2D(tNew, vUv), w); }',
    depthTest: false, depthWrite: false,
  }),
  show: new THREE.ShaderMaterial({
    uniforms: { t: { value: null } }, vertexShader: quadVS,
    fragmentShader: 'uniform sampler2D t; varying vec2 vUv; void main(){ gl_FragColor = texture2D(t, vUv); }',
    depthTest: false, depthWrite: false,
  }),
  k: -1, jittered: false, sunMoved: false,
};
acc.quad = new FullScreenQuad(acc.blend);

function accRestore() {   // undo the sub-pixel shift and the moved sun
  if (!world) return;
  if (acc.jittered) { world.camera.updateProjectionMatrix(); acc.jittered = false; }
  if (acc.sunMoved) { world.sun.position.copy(world.sunBase); renderer.shadowMap.needsUpdate = true; acc.sunMoved = false; }
  world.composer.renderToScreen = true;
}

function accFrame() {
  const { camera, composer, bloom, blur, sun, sunBase, sunU, sunV } = world;
  const k = acc.k, last = k === ACC_N - 1;
  camera.updateMatrixWorld();
  camera.updateProjectionMatrix();
  if (k > 0) {   // frame 0 is the plain frame already on screen, so refining starts without a jump
    const e = camera.projectionMatrix.elements;
    e[8] += (2 * (halton(k, 2) - 0.5)) / acc.a.width;
    e[9] += (2 * (halton(k, 3) - 0.5)) / acc.a.height;
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  }
  acc.jittered = true;
  // the last frame goes back to the sun's centre, so the shadow map is right for the next move
  if (PENUMBRA > 0 && k > 0 && !last) {
    const a = halton(k, 5) * Math.PI * 2, r = Math.sqrt(halton(k, 7)) * Math.tan(PENUMBRA) * sunBase.distanceTo(sun.target.position);
    sun.position.copy(sunBase).addScaledVector(sunU, Math.cos(a) * r).addScaledVector(sunV, Math.sin(a) * r);
    renderer.shadowMap.needsUpdate = true; acc.sunMoved = true;
  } else if (acc.sunMoved) {
    sun.position.copy(sunBase); renderer.shadowMap.needsUpdate = true; acc.sunMoved = false;
  }
  bloom.enabled = blur.enabled = true;
  aimBlur();
  composer.renderToScreen = false;
  composer.render();
  const dst = k % 2 ? acc.b : acc.a, prev = k % 2 ? acc.a : acc.b;
  const u = acc.blend.uniforms;
  u.tNew.value = composer.readBuffer.texture; u.tAcc.value = prev.texture; u.w.value = 1 / (k + 1);
  acc.quad.material = acc.blend; renderer.setRenderTarget(dst); acc.quad.render(renderer);
  acc.show.uniforms.t.value = dst.texture;
  acc.quad.material = acc.show; renderer.setRenderTarget(null); acc.quad.render(renderer);
  liteShown = false;
  renders++;
  if (++acc.k >= ACC_N) { acc.k = -1; accRestore(); window.__settled = true; }
}

// ?stats: a small readout of how long moving frames take, to compare devices
const stats = Q.has('stats') ? Object.assign(document.body.appendChild(document.createElement('div')), { id: 'stats' }) : null;
const frameMs = [];
let statsShownAt = 0;
function noteFrame(dt, now) {
  if (!stats) return;
  frameMs.push(dt); if (frameMs.length > 60) frameMs.shift();
  if (now - statsShownAt < 400) return;
  statsShownAt = now;
  const sorted = [...frameMs].sort((x, y) => x - y), med = sorted[sorted.length >> 1];
  const W = renderer.domElement.width, H = renderer.domElement.height;
  stats.textContent = `${med.toFixed(0)} ms/frame (${(1000 / med).toFixed(0)} fps) · worst ${sorted[sorted.length - 1].toFixed(0)} ms · ${W}×${H} px · noise ${LIVE_NOISE ? 'live' : 'cached'}`;
}

function layout() {
  if (!world) return;
  const W = innerWidth, H = innerHeight;
  renderer.setSize(W, H);
  const { camera, composer } = world;
  const portrait = W / H < 1;
  camera.fov = num('fov', portrait ? 84 : 62);     // portrait screens get a wider lens...
  if (portrait) {                                  // ...and the frame slides toward the ship's side
    const k = 1.22, shipRight = world.info.turnSign < 0;
    camera.aspect = (W * k) / H;
    camera.setViewOffset(W * k, H, shipRight ? W * (k - 1) : 0, 0, W, H);
  } else {
    camera.aspect = W / H;
    camera.clearViewOffset();
  }
  camera.updateProjectionMatrix();
  composer.setSize(W, H);
  world.blur.uniforms.aspect.value = W / H;
  const db = renderer.getDrawingBufferSize(new THREE.Vector2());
  acc.a.setSize(db.x, db.y); acc.b.setSize(db.x, db.y);
  renderWorld();
  kick();   // start refining
}

// One control step: OrbitControls re-aims the camera at the pivot, then we keep it out of the
// rock and re-apply the opening shot's tilt (which eases away once you take control).
function stepCamera(k = 1) {
  const { camera } = world;
  let changed = controls.update();
  if (!world.isFree(controls.target)) {
    // panned into rock or under the floor: take back just this step's pan (keeping any orbit
    // or zoom), and drop the leftover pan momentum so it doesn't keep pushing into the wall
    tmpA.subVectors(controls.target, world.lastTarget);
    controls.target.sub(tmpA);
    camera.position.sub(tmpA);
    camera.lookAt(controls.target);
    if (controls._panOffset) controls._panOffset.set(0, 0, 0);   // OrbitControls r170 internal
    changed = camera.position.distanceToSquared(world.lastCam) > 1e-8;
  }
  if (!world.isFree(camera.position)) {
    // orbited or zoomed into rock: slide the camera in toward the pivot until it's clear, but
    // never closer than minDistance (the controls would push it straight back out, every frame).
    // With no room left, stay at the last good spot and drop the leftover orbit/zoom momentum.
    const from = controls.target, to = tmpA.copy(camera.position);
    let lo = 0, hi = 1;
    for (let k = 0; k < 10; k++) { const m = (lo + hi) / 2; tmpB.lerpVectors(from, to, m); if (world.isFree(tmpB)) lo = m; else hi = m; }
    if (from.distanceTo(to) * lo >= controls.minDistance) camera.position.lerpVectors(from, to, lo);
    else {
      camera.position.copy(world.lastCam);
      if (controls._sphericalDelta) controls._sphericalDelta.set(0, 0, 0);   // OrbitControls r170 internals
      if (controls._scale !== undefined) controls._scale = 1;
    }
    camera.lookAt(controls.target);
    changed = camera.position.distanceToSquared(world.lastCam) > 1e-8;
  }
  world.lastTarget.copy(controls.target);
  world.lastCam.copy(camera.position);
  if (world.touched && world.roll !== 0) {
    world.roll = Math.abs(world.roll) < 1e-4 ? 0 : world.roll * Math.pow(0.85, k);
    changed = true;
  }
  camera.rotateZ(world.roll);
  return changed;
}

function tick() {
  rafId = 0;
  const now = performance.now();
  if (!world || !controls || busy) { lastT = 0; return; }
  // ease by elapsed time, not per frame, so the motion keeps an even pace when frames take
  // longer (per-frame easing slows down and speeds up with the frame rate: that reads as judder)
  const rawMs = lastT ? now - lastT : 0;
  const dtMs = rawMs ? Math.min(100, Math.max(1, rawMs)) : 1000 / 60;
  lastT = now;
  const k = dtMs / (1000 / 60);
  controls.dampingFactor = 1 - Math.pow(1 - DAMP, k);
  if (stepCamera(k)) { still = 0; renderWorld(!fxMoving); if (rawMs) noteFrame(rawMs, now); } else still++;

  // keep going while a gesture is active or the camera is still easing to a stop; the 4 s cap
  // is a backstop so nothing can ever leave the page redrawing after the gesture has ended
  // (kick() rather than a fresh requestAnimationFrame: the controls' 'change' event may already
  // have queued the next frame, and two queued ticks would draw every frame twice)
  if (moving || (still < 4 && performance.now() < coastUntil)) { kick(); return; }
  lastT = 0;
  if (ACC_N > 0) {   // settled: refine, one frame per refresh
    if (acc.k >= 0) { accFrame(); if (acc.k >= 0) kick(); }
  } else if (liteShown) renderWorld();   // settled: one frame with the glow and speed blur back
}
const kick = () => { if (!rafId) rafId = requestAnimationFrame(tick); };

function attachControls() {
  const { camera, pivot } = world;
  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(pivot);
  controls.cursor.copy(pivot);          // panning stays within maxTargetRadius of the opening pivot
  controls.maxTargetRadius = 45;
  controls.enableDamping = true;
  controls.dampingFactor = DAMP;
  controls.rotateSpeed = 0.7;
  controls.zoomSpeed = 0.9;
  controls.panSpeed = 1;
  controls.minDistance = 3;
  controls.maxDistance = 70;
  controls.maxPolarAngle = Math.PI * 0.53;
  applyMode();
  controls.update();
  controls.saveState();
  world.lastTarget = controls.target.clone();
  world.lastCam = camera.position.clone();
  camera.rotateZ(world.roll);
  controls.addEventListener('start', () => {
    moving = true; world.touched = true;
    hint?.classList.add('gone'); if (resetBtn) resetBtn.hidden = false;
    kick();
  });
  controls.addEventListener('end', () => { moving = false; coastUntil = performance.now() + 4000; kick(); });
  controls.addEventListener('change', kick);
}

function resetView() {
  if (!world || !controls || busy) return;
  controls.reset();
  world.roll = world.roll0; world.touched = false;
  world.camera.rotateZ(world.roll);
  if (resetBtn) resetBtn.hidden = true;
  renderWorld(); coastUntil = performance.now() + 4000; kick();
}

// Orbit / Pan switch: decides what a plain one-finger (or left-mouse) drag does.
// Two fingers always pinch-zoom, plus pan (orbit mode) or rotate (pan mode).
let panMode = false;
const modeBtns = document.querySelectorAll('#mode button');

// "Effects while moving": keep the glow and speed blur on during camera moves too (they are
// normally left out of moving frames to keep them cheap). Remembered on this device; ?fx=1 forces it on.
const fxBtn = document.getElementById('fx');
let fxMoving = Q.get('fx') === '1';
try { if (!Q.has('fx')) fxMoving = localStorage.getItem('canyon-fx') === '1'; } catch { /* storage is optional */ }
function setFx(on) {
  fxMoving = on;
  fxBtn?.setAttribute('aria-pressed', String(on));
  try { localStorage.setItem('canyon-fx', on ? '1' : '0'); } catch { /* storage is optional */ }
}
setFx(fxMoving);
fxBtn?.addEventListener('click', () => setFx(!fxMoving));
function applyMode() {
  if (!controls) return;
  controls.mouseButtons.LEFT = panMode ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
  controls.mouseButtons.RIGHT = panMode ? THREE.MOUSE.ROTATE : THREE.MOUSE.PAN;
  controls.touches.ONE = panMode ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE;
  controls.touches.TWO = panMode ? THREE.TOUCH.DOLLY_ROTATE : THREE.TOUCH.DOLLY_PAN;
}
function setMode(pan) {
  panMode = pan;
  for (const b of modeBtns) b.setAttribute('aria-pressed', String((b.dataset.mode === 'pan') === pan));
  applyMode();
}
for (const b of modeBtns) b.addEventListener('click', () => setMode(b.dataset.mode === 'pan'));

function disposeWorld(w) {
  w.scene.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    for (const m of o.material ? [].concat(o.material) : []) { if (m.map) m.map.dispose(); m.dispose(); }
    if (o.isLight && o.dispose) o.dispose();
  });
  for (const p of w.composer.passes) if (p.dispose) p.dispose();
  w.composer.dispose();
  w.envRT.dispose();
}

const nextPaint = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

async function generate(seed) {
  if (busy) return;
  busy = true; currentSeed = seed; window.__ready = false; window.__settled = false;
  overlayMsg.textContent = 'Generating canyon · seed ' + fmtSeed(seed);
  overlay.classList.add('on');
  await nextPaint();   // let the overlay show before the heavy, synchronous build
  const t0 = performance.now();
  try {
    if (controls) { controls.dispose(); controls = null; }
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    moving = false;
    if (world) { disposeWorld(world); world = null; }
    world = buildWorld(seed);
    attachControls();
    if (resetBtn) resetBtn.hidden = true;
    renderer.shadowMap.needsUpdate = true;
    layout();
    renderer.getContext().finish();
  } catch (e) {
    console.error(e);
    overlayMsg.textContent = 'Something went wrong generating this canyon: ' + e.message;
    busy = false;
    return;
  }
  overlay.classList.remove('on');
  busy = false;
  for (let i = 0; i < 6; i++) await nextPaint();
  window.__info = { ...world.info, seed: fmtSeed(seed), ms: Math.round(performance.now() - t0) };
  window.__ready = true;
}

function seedFromLocation() {
  const m = /^#seed-([0-9a-f]{1,8})$/i.exec(location.hash);
  if (m) return parseInt(m[1], 16);
  if (Q.has('seed')) { const s = parseInt(Q.get('seed')); if (Number.isFinite(s)) return s >>> 0; }
  return DEFAULT_SEED;
}

function newCanyon() {
  if (busy) return;
  const s = ((Math.random() * 0x0FFFFFFF) >>> 0) || 1;
  generate(s);
  try { location.hash = 'seed-' + s.toString(16); } catch { /* hash is optional */ }
}

if (hint) hint.textContent = matchMedia('(pointer: coarse)').matches
  ? 'Drag to look around · pinch to zoom · two fingers (or the Pan switch) to pan'
  : 'Drag to look around · scroll to zoom · right-drag, Shift-drag or the Pan switch to pan';
document.getElementById('newseed').addEventListener('click', newCanyon);
resetBtn?.addEventListener('click', resetView);
addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === 'n' || e.key === 'N') newCanyon();
  if (e.key === 'r' || e.key === 'R') resetView();
  if (e.key === 'p' || e.key === 'P') setMode(!panMode);
  if (e.key === 'f' || e.key === 'F') setFx(!fxMoving);
});
// stop Safari turning a pinch on the canvas into a page zoom
for (const ev of ['gesturestart', 'gesturechange']) document.addEventListener(ev, (e) => e.preventDefault(), { passive: false });
addEventListener('hashchange', () => { const s = seedFromLocation(); if (s !== currentSeed) generate(s); });
let resizeTimer;
addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { if (!busy) layout(); }, 150); });

// read-only state for automated checks (tools/render.cjs and tests)
window.__canyonDebug = () => world && controls && {
  cam: world.camera.position.toArray().map((v) => +v.toFixed(2)),
  target: controls.target.toArray().map((v) => +v.toFixed(2)),
  inside: world.isFree(world.camera.position), targetInside: world.isFree(controls.target),
  dpr: DPR, renders, lite: liteShown, fx: fxMoving, refining: acc.k, settled: window.__settled, looping: rafId !== 0, panMode,
};

generate(seedFromLocation());

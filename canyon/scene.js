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
//         still, 0 = off), penumbra (sun radius in degrees, for soft shadows), bake=0, ao, bounce,
//         haze (dust low in the canyon), shafts (light-shaft strength), clouds=0, cloudb,
//         far=0, dof, flare, vignette, grain, grade, tone (agx | aces | neutral), stones,
//         dust=0, heat=0, nearshadow, taa=0.
import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';
import { ImprovedNoise } from 'three/addons/math/ImprovedNoise.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { Pass, FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { mergeVertices, mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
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
const NOISE_TEX = makeNoiseTexture();   // the clouds always use it

// ---------------------------------------------------------------- rock shading (GLSL)
// clouds: one layer at CLOUD_H, from the cached noise; the same function draws them in the sky
// and casts their shadows on the canyon, so the two always line up
const CLOUD_H = 1800;
const CLOUD = { cover: { value: 0.55 }, off: { value: new THREE.Vector2() }, sun: { value: new THREE.Vector3(0, 1, 0) } };
const CLOUD_GLSL = /* glsl */`
uniform highp sampler3D uNoise;
uniform float uCloudCover;
uniform vec2 uCloudOff;
uniform vec3 uSunW;
#define CLOUD_H ${CLOUD_H}.0
float cloudAt(vec2 xz){
  vec2 q = (xz + uCloudOff) * 0.00045;
  float n = texture(uNoise, vec3(q, 0.37) * 0.0625).r * 0.75 + texture(uNoise, vec3(q * 3.1, 0.81) * 0.0625).g * 0.3
          + texture(uNoise, vec3(q * 9.7, 0.13) * 0.0625).b * 0.12;
  return smoothstep(uCloudCover, uCloudCover + 0.09, n);
}
float cloudShadow(vec3 p){
  vec2 hit = p.xz + uSunW.xz * ((CLOUD_H - p.y) / max(uSunW.y, 0.05));
  return 1.0 - 0.72 * cloudAt(hit);
}
`;
const ROCK_GLSL = /* glsl */`
uniform float uBump;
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
vec3 rockColor(vec3 p, vec3 n, vec2 surf){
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
  c *= mix(vec3(1.0), vec3(0.84, 0.77, 0.80), surf.y);              // soft beds: darker, shaly
  c = mix(c, vec3(0.76, 0.68, 0.58), surf.x * 0.85);                 // pale dried mud in the wash
  return toLin(c);
}
// crack network: distance to the nearest cell edge (F2 - F1) of a 2D Voronoi pattern
vec2 hash22(vec2 p){ vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
float crackEdge(vec2 x){
  vec2 n = floor(x), f = fract(x); float f1 = 8.0, f2 = 8.0;
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    vec2 g = vec2(float(i), float(j)), r = g + hash22(n + g) - f; float d = dot(r, r);
    if (d < f1) { f2 = f1; f1 = d; } else if (d < f2) f2 = d;
  }
  return sqrt(f2) - sqrt(f1);
}
// a layer of stones lying on the ground (x in cell units): (height 0..1, colour pick, contact ring)
vec3 stoneLayer(vec2 x, float dens){
  vec2 n = floor(x), f = fract(x); float best = 8.0; vec2 bid = n, br = vec2(0.0);
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    vec2 g = vec2(float(i), float(j)), r = g + 0.15 + 0.7 * hash22(n + g) - f; float d = dot(r, r);
    if (d < best) { best = d; bid = n + g; br = r; }
  }
  vec2 h = hash22(bid + 17.31), h2 = hash22(bid + 5.77);
  // each stone: a rotated, squashed oval with a lumpy outline, so no two look alike
  float a = h2.x * 6.2832, ca = cos(a), sa = sin(a);
  vec2 q = vec2(ca * br.x - sa * br.y, sa * br.x + ca * br.y) * vec2(1.0, mix(1.2, 2.0, h2.y));
  float d = length(q) * (1.0 + 0.14 * sin(3.0 * atan(q.y, q.x) + h.x * 9.0) + 0.08 * sin(5.0 * atan(q.y, q.x) + h2.y * 7.0));
  float rad = mix(0.16, 0.36, h.x * h.x), on = step(h.y, dens);
  float hgt = on * smoothstep(rad, rad * 0.2, d);
  float ring = on * smoothstep(rad * 1.3, rad * 1.0, d) * smoothstep(rad * 0.6, rad * 0.95, d);
  return vec3(hgt, fract(h.x * 7.13 + h.y * 3.7), ring);
}
vec3 stoneColor(float k){
  vec3 c = mix(vec3(0.44, 0.37, 0.35), vec3(0.64, 0.38, 0.26), smoothstep(0.2, 0.45, k));   // grey shale, red
  c = mix(c, vec3(0.70, 0.60, 0.49), smoothstep(0.6, 0.8, k));                             // pale sandstone
  c = mix(c, vec3(0.24, 0.20, 0.19), smoothstep(0.86, 0.95, k));                           // dark, varnished
  return c;
}
`;
// baked light: ?bake=0 turns it off; ?ao and ?bounce scale the sky shadowing and bounce light.
// Bounce is single-bounce maths scaled up (3.5x) to stand in for the many bounces between walls.
const BAKE = num('bake', 1) > 0, AO_K = num('ao', 0.55), BOUNCE_K = num('bounce', 3.5);
// Shared shader additions for rock and plants: world position, baked light, cloud shadows.
function patchCommon(m, sh) {
  sh.uniforms.uNoise = { value: NOISE_TEX };
  sh.uniforms.uBounce = m.userData.bounce;
  sh.uniforms.uCloudCover = CLOUD.cover; sh.uniforms.uCloudOff = CLOUD.off; sh.uniforms.uSunW = CLOUD.sun;
  sh.vertexShader = sh.vertexShader
    .replace('#include <common>', `#include <common>
      varying vec3 vWPos;
      varying vec3 vWNorm;
      varying vec2 vSurf;
      #ifndef USE_INSTANCING
        attribute vec2 aSurf;   // (in the wash, in a soft rock bed)
        attribute vec3 aDrip;   // x: 1 just under a drip edge (rim, ledge), 0 from 80 m below; y: distance along; z: fresh rockfall scar
      #endif
      varying vec3 vDrip;
      #ifdef USE_BAKE
        attribute vec2 aBake;   // x: sky visibility, y: bounce light (per vertex, or per instance)
        varying vec2 vBake;
      #endif`)
    .replace('#include <project_vertex>', `#include <project_vertex>
      #ifdef USE_BAKE
        vBake = aBake;
        #ifdef USE_INSTANCING
          vBake.x *= mix(0.5, 1.0, smoothstep(-0.55, 0.6, position.y));   // an instance's own underside
        #endif
      #endif
      #ifdef USE_INSTANCING
        vSurf = vec2(0.0); vDrip = vec3(0.0);
      #else
        vSurf = aSurf; vDrip = aDrip;
      #endif
      vec4 wp_ = vec4(transformed, 1.0);
      #ifdef USE_INSTANCING
        wp_ = instanceMatrix * wp_;
      #endif
      vWPos = (modelMatrix * wp_).xyz;
      vWNorm = inverseTransformDirection(transformedNormal, viewMatrix);`);
  sh.fragmentShader = sh.fragmentShader
    .replace('#include <common>', `#include <common>
      varying vec3 vWPos;
      varying vec3 vWNorm;
      varying vec2 vSurf;
      varying vec3 vDrip;
      #ifdef USE_BAKE
        varying vec2 vBake;
        uniform vec3 uBounce;
      #endif
      ${CLOUD_GLSL}`)
    .replace('#include <lights_fragment_begin>', LIGHTS_BEGIN || '#include <lights_fragment_begin>')
    .replace('#include <aomap_fragment>', `
      {
        float cs = cloudShadow(vWPos);
        reflectedLight.directDiffuse *= cs;
        reflectedLight.directSpecular *= cs;
      }
      #ifdef USE_BAKE
        reflectedLight.indirectDiffuse *= vBake.x;
        reflectedLight.indirectDiffuse += uBounce * vBake.y * BRDF_Lambert(material.diffuseColor);
      #endif
      #include <aomap_fragment>`);
}
// The sun's shadow, from two maps: the wide one (whole canyon, drawn once) and a tight, sharp
// one around the camera (redrawn as the camera moves), blended near the tight map's edge.
// The second map belongs to an extra light with no brightness of its own.
const SHADOW_LINE = 'directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap[ i ], directionalLightShadow.shadowMapSize, directionalLightShadow.shadowIntensity, directionalLightShadow.shadowBias, directionalLightShadow.shadowRadius, vDirectionalShadowCoord[ i ] ) : 1.0;';
const shadowArgs = (k) => `directionalShadowMap[ ${k} ], directionalLightShadows[ ${k} ].shadowMapSize, directionalLightShadows[ ${k} ].shadowIntensity, directionalLightShadows[ ${k} ].shadowBias, directionalLightShadows[ ${k} ].shadowRadius, vDirectionalShadowCoord[ ${k} ]`;
const LIGHTS_BEGIN = THREE.ShaderChunk.lights_fragment_begin.includes(SHADOW_LINE) ? THREE.ShaderChunk.lights_fragment_begin.replace(SHADOW_LINE, `
    #if NUM_DIR_LIGHT_SHADOWS > 1
    {
      float sh_ = 1.0;
      if ( UNROLLED_LOOP_INDEX == 0 && directLight.visible && receiveShadow ) {
        sh_ = getShadow( ${shadowArgs(0)} );
        vec3 c1_ = vDirectionalShadowCoord[ 1 ].xyz / vDirectionalShadowCoord[ 1 ].w;
        float inN_ = smoothstep(0.0, 0.12, min(min(c1_.x, c1_.y), min(1.0 - c1_.x, 1.0 - c1_.y))) * step(c1_.z, 1.0);
        if (inN_ > 0.0) sh_ = mix(sh_, getShadow( ${shadowArgs(1)} ), inN_);
      }
      directLight.color *= sh_;
    }
    #else
      ${SHADOW_LINE}
    #endif`) : null;
function bakedDefines(m) {
  m.defines = m.defines || {};
  if (BAKE) m.defines.USE_BAKE = '';
  m.userData.bounce = { value: new THREE.Color(0, 0, 0) };
}

function makeRockMaterial() {
  const m = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.93, metalness: 0 });
  bakedDefines(m);
  if (LIVE_NOISE) m.defines.LIVE_NOISE = '';
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uBump = { value: num('bump', 1.1) };
    // rock code goes in first, so the shared block (which declares the noise texture) lands above it
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\n' + ROCK_GLSL);
    patchCommon(m, sh);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <color_fragment>', `#include <color_fragment>
        vec3 nW = normalize(vWNorm);
        float pxW = length(fwidth(vWPos));        // metres of rock per pixel
        float camDist = length(vViewPosition);
        diffuseColor.rgb = rockColor(vWPos, nW, vSurf);
        // close-up detail: cracks (walls: joints and bedding; the wash: dried-mud polygons) and grain
        float gCrack = 0.0, gCrackBump = 0.0, gVarnish = 0.0, gStoneH = 0.0, gTafoni = 0.0;
        {
          float flatG = smoothstep(0.6, 0.8, nW.y);
          vec2 tw = normalize(vec2(-nW.z, nW.x) + 1e-5);
          vec2 cq = mix(vec2(dot(vWPos.xz, tw) / 2.4, vWPos.y / 1.5), vWPos.xz / mix(3.0, 0.7, vSurf.x), flatG);
          float cw = length(fwidth(cq));           // (derivatives before the branch)
          float near = (1.0 - smoothstep(35.0, 60.0, camDist)) * (1.0 - smoothstep(0.06, 0.14, pxW));
          if (near > 0.0) {
            float e = crackEdge(cq);
            float wid = mix(0.045, 0.06, vSurf.x * flatG);
            float strength = mix(0.85 * smoothstep(0.38, 0.52, NZ_R(vWPos * 0.15)), mix(0.15, 1.0, vSurf.x), flatG);
            gCrack = (1.0 - smoothstep(wid, wid + max(cw * 1.2, 0.01), e)) * strength * near;
            // the groove for the bump: wider and smooth, so its slope spans several pixels (a slope
            // that jumps within a pixel or two turns into blocky 2x2 patterns); none once cracks are tiny
            gCrackBump = (1.0 - smoothstep(0.0, wid * 2.5 + cw * 4.0, e)) * strength * near * (1.0 - smoothstep(0.015, 0.05, cw));
          }
          diffuseColor.rgb *= 1.0 - 0.55 * gCrack;
          // desert-varnish drip streaks: dark stripes hanging from drip edges, each running a
          // different length down the face; slightly glossy where the varnish is thick
          if (vDrip.x > 0.0) {
            float u = vDrip.y;
            float col = NZ_V(vec3(u * 0.35, vWPos.y * 0.004, 3.7)) * 0.65 + NZ_V(vec3(u * 1.3, vWPos.y * 0.01, 8.1)) * 0.35;
            float len = mix(6.0, 70.0, NZ_V(vec3(u * 0.12, 1.3, vWPos.y * 0.002)));
            float below = (1.0 - vDrip.x) * 80.0;
            float str = smoothstep(0.42, 0.58, col) * exp(-below / len) * (1.0 - smoothstep(0.35, 0.7, abs(nW.y)));
            gVarnish = str;
            diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.30, 0.25, 0.24), str * 0.85);
          }
          // fresh rockfall scar: newly broken rock is paler and pinker, with no varnish yet
          diffuseColor.rgb = mix(diffuseColor.rgb, min(diffuseColor.rgb * 1.75 + toLin(vec3(0.16, 0.10, 0.07)), vec3(1.0)), vDrip.z * 0.75);
          // honeycomb weathering (tafoni): patches of shallow pits with thin ridges between them,
          // mostly in the soft beds and low on the walls, on canyon walls only
          if (vDrip.y != 0.0) {
            float steepT = 1.0 - smoothstep(0.3, 0.6, abs(nW.y));
            float mask = smoothstep(0.5, 0.62, NZ_B(vWPos * 0.035 + 7.7) + 0.18 * vSurf.y + 0.1 * (1.0 - smoothstep(10.0, 40.0, vWPos.y)));
            vec2 tq = vec2(vDrip.y / 0.4, vWPos.y / 0.32);
            tq += 0.6 * vec2(NZ_V(vWPos * 0.9 + 1.3), NZ_V(vWPos * 0.9 + 6.1)) - 0.3;   // break up the grid
            float tw = length(fwidth(tq));
            float tf = steepT * mask * (1.0 - smoothstep(0.12, 0.35, tw)) * (1.0 - vDrip.z);
            if (tf > 0.0) {
              float e = crackEdge(tq);
              float pit = smoothstep(0.03, 0.32, e);                 // 0 on the ridges, 1 deep in a pit
              diffuseColor.rgb *= mix(1.04, 0.8, pit * tf);
              gTafoni = pit * tf;
            }
          }
          diffuseColor.rgb *= 1.0 + 0.22 * (NZ_V(vWPos * 6.0) - 0.5) * (1.0 - smoothstep(0.012, 0.04, pxW));
        }
        #ifndef USE_INSTANCING
        // gravel and small stones on flat ground, in two sizes: in patches, and along the bed and
        // edges of the wash (its deep middle stays mud). Each stone gets its own colour, a raised
        // shape for the bump, and a darker contact edge. Fades out once a stone is under ~3 pixels.
        {
          float flatS = smoothstep(0.72, 0.9, nW.y) * (1.0 - smoothstep(40.0, 70.0, camDist));
          float fC = 1.0 - smoothstep(0.02, 0.06, pxW), fF = 1.0 - smoothstep(0.006, 0.018, pxW);
          if (flatS * fC > 0.0) {
            float patchN = NZ_R(vWPos * 0.05 + 3.1);
            float dens = smoothstep(0.42, 0.62, patchN) * 0.75 + 0.85 * vSurf.x * (1.0 - smoothstep(0.55, 0.85, vSurf.x));
            dens = clamp(dens, 0.0, 0.85);
            vec3 sc = stoneLayer(vWPos.xz / 0.55, dens);
            vec3 sf = stoneLayer(vWPos.xz / 0.16 + 31.7, min(1.0, dens * 0.9 + 0.12));
            float wC = flatS * fC, wF = flatS * fF;
            // bare sand between the stones: blotchy colour (wind-sorted grains, damp patches)
            float mott = NZ_V(vWPos * vec3(1.3, 0.0, 1.3) + 9.1) * 0.6 + NZ_V(vWPos * vec3(4.1, 0.0, 4.1) + 2.3) * 0.4;
            diffuseColor.rgb *= 1.0 + 0.2 * (mott - 0.5) * wC;
            diffuseColor.rgb *= 1.0 - 0.25 * (sc.z * wC + sf.z * wF * 0.6);                       // contact shadow
            diffuseColor.rgb = mix(diffuseColor.rgb, toLin(stoneColor(sf.y)) * (0.8 + 0.35 * sf.x), smoothstep(0.02, 0.3, sf.x) * wF * 0.7);
            diffuseColor.rgb = mix(diffuseColor.rgb, toLin(stoneColor(sc.y)) * (0.78 + 0.4 * sc.x), smoothstep(0.02, 0.3, sc.x) * wC * 0.9);
            gStoneH = 0.1 * sc.x * wC + 0.03 * sf.x * wF;
            // fine wind ripples (about 25 cm apart) on the sand, broken up by noise, not on stones
            float rip = sin(dot(vWPos.xz, vec2(0.55, 0.83)) * 25.0 + NZ_A(vWPos * 0.4) * 9.0);
            gStoneH += 0.008 * rip * (1.0 - smoothstep(0.0, 0.2, sc.x + sf.x)) * (1.0 - vSurf.x) * flatS * (1.0 - smoothstep(0.01, 0.03, pxW));
          }
        }
        #endif`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor *= 1.0 - 0.4 * gVarnish;`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
        {
          // fade the surface detail out by distance, and where a pixel covers more rock than the
          // detail's own scale (there it can only turn into blocky 2x2-pixel speckle)
          float px = length(fwidth(vWPos));
          float fade = (1.0 - smoothstep(60.0, 450.0, length(vViewPosition))) * (1.0 - smoothstep(0.12, 0.45, px));
          if (fade > 0.0) {
            vec3 Pw = vWPos;
            float fl = smoothstep(0.82, 0.96, normalize(vWNorm).y);
            // grit, vertical fluting on the walls, wind ripples on flat sand, cracks, fine grain
            float grit = NZS_R(Pw*0.35) + GRIT_FINE(Pw*1.47 + 5.3);
            float hb = grit*0.7*(1.0-0.7*fl) + NZS_B(Pw*vec3(0.1,0.8,0.1))*1.1*(1.0-fl)
                     + fl * 0.16 * sin(dot(Pw.xz, vec2(0.83,0.55))*2.4 + NZ_A(Pw*0.07)*7.0) * (1.0 - vSurf.x)
                     - 0.22 * gCrackBump + gStoneH - 0.12 * gTafoni
                     + 0.05 * NZ_V(Pw * 6.0) * (1.0 - smoothstep(0.012, 0.04, px));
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

function makePlantMaterial() {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0, flatShading: true });
  bakedDefines(m);
  m.onBeforeCompile = (sh) => patchCommon(m, sh);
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
// AgX: a filmic curve with softer highlights and truer colour than ACES (?tone=aces for the old look)
const TONE = Q.get('tone') || 'agx';
renderer.toneMapping = TONE === 'aces' ? THREE.ACESFilmicToneMapping : TONE === 'neutral' ? THREE.NeutralToneMapping : THREE.AgXToneMapping;
renderer.toneMappingExposure = num('exp', TONE === 'aces' ? 0.62 : 0.7);
renderer.shadowMap.autoUpdate = false;   // the world is static: draw shadows once per canyon, not every frame
const pmrem = new THREE.PMREMGenerator(renderer);

// ---------------------------------------------------------------- atmosphere (post-processing)
// Works from each pixel's depth: haze thickens with distance and turns from warm dust to a pale
// blue-grey far away; extra dust pools low in the canyon (thinning with height); and light shafts:
// the first SHAFT_LEN metres of every view ray are checked against the sun's shadow map, so the
// dust glows where sunlight crosses it and stays dark in shadow (under the arch, beside walls).
const SHAFT_STEPS = 8, SHAFT_LEN = 700;
const NEAR_R = Math.max(0, num('nearshadow', 40));   // half-size of the sharp shadow map around the camera, metres
const FLARE = num('flare', 0.15);
class AtmospherePass extends Pass {
  constructor(camera, sun, sunDir) {
    super();
    this.camera = camera; this.sun = sun;
    const lin = (hex) => new THREE.Color().setStyle(hex, THREE.SRGBColorSpace);
    this.material = new THREE.ShaderMaterial({
      defines: { STEPS: SHAFT_STEPS },
      uniforms: {
        tDiffuse: { value: null }, tDepth: { value: null }, tShadow: { value: null },
        uProjInv: { value: new THREE.Matrix4() }, uCamWorld: { value: new THREE.Matrix4() }, uShadowMat: { value: new THREE.Matrix4() },
        uCamPos: { value: new THREE.Vector3() }, uSunDir: { value: sunDir.clone() },
        uSunCol: { value: sun.color.clone().multiplyScalar(sun.intensity) },
        uDust: { value: lin(Q.get('fog') ?? '#c9a98d') }, uFar: { value: lin('#b4bfca') },
        uDens: { value: num('fogd', 0.0005) }, uHaze: { value: num('haze', 0.0016) }, uHazeH: { value: 30 },
        uScatter: { value: num('shafts', 0.09) }, uFrame: { value: 0 }, uHasShadow: { value: 0 },
        uSunUV: { value: new THREE.Vector2() }, uFlare: { value: 0 }, uAspect: { value: 1 },
        uNoise: { value: NOISE_TEX }, uCloudCover: CLOUD.cover, uCloudOff: CLOUD.off, uSunW: CLOUD.sun,
      },
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: /* glsl */`
        #include <packing>
        uniform sampler2D tDiffuse, tDepth, tShadow;
        uniform mat4 uProjInv, uCamWorld, uShadowMat;
        uniform vec3 uCamPos, uSunDir, uSunCol, uDust, uFar;
        uniform float uDens, uHaze, uHazeH, uScatter, uFrame, uHasShadow, uFlare, uAspect;
        uniform vec2 uSunUV;
        varying vec2 vUv;
        ${CLOUD_GLSL}
        float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
        float litAt(vec3 p){
          vec4 sc = uShadowMat * vec4(p, 1.0);
          vec3 c = sc.xyz / sc.w;
          if (c.x < 0.0 || c.x > 1.0 || c.y < 0.0 || c.y > 1.0 || c.z > 1.0) return 1.0;
          return step(c.z - 0.0015, unpackRGBAToDepth(texture2D(tShadow, c.xy)));
        }
        // lens flare: faint coloured reflections of the sun inside the lens, strung along the line
        // from the sun through the middle of the frame. Only while the camera itself is in sunlight
        // (checked in the shadow map at the lens) and the sun isn't behind cloud.
        vec3 flare(){
          float vis = 0.0;
          for (int i = 0; i < 5; i++) {
            vec2 o = 0.6 * vec2(float(i % 3) - 1.0, float(i / 3) - 0.5);
            vis += litAt(uCamPos + uSunDir * 2.0 + vec3(o.x, 0.0, o.y));
          }
          vis = vis / 5.0 * (1.0 - 0.9 * cloudAt(uCamPos.xz + uSunDir.xz * ((CLOUD_H - uCamPos.y) / max(uSunDir.y, 0.05))));
          if (vis <= 0.0) return vec3(0.0);
          vec2 asp = vec2(uAspect, 1.0), v = (vec2(0.5) - uSunUV);
          vec3 acc = vec3(0.0);
          // (position along the line, radius, colour)
          const vec3 G0 = vec3(0.55, 0.035, 0.0), G1 = vec3(1.25, 0.06, 0.0), G2 = vec3(1.55, 0.022, 0.0), G3 = vec3(2.1, 0.11, 0.0), G4 = vec3(-0.35, 0.05, 0.0);
          vec3 g[5]; g[0] = G0; g[1] = G1; g[2] = G2; g[3] = G3; g[4] = G4;
          vec3 c[5]; c[0] = vec3(1.0, 0.7, 0.35); c[1] = vec3(0.45, 1.0, 0.6); c[2] = vec3(1.0, 0.5, 0.8); c[3] = vec3(0.4, 0.6, 1.0); c[4] = vec3(1.0, 0.85, 0.6);
          for (int i = 0; i < 5; i++) {
            vec2 p = uSunUV + v * g[i].x;
            float d = length((vUv - p) * asp) / g[i].y;
            float disc = smoothstep(1.0, 0.75, d) * (0.35 + 0.65 * smoothstep(0.55, 1.0, d));   // brighter rim
            acc += c[i] * disc;
          }
          // a wide soft halo ring around the middle of the frame
          float rr = length((vUv - uSunUV - v * 2.0) * asp);
          acc += vec3(0.9, 0.75, 1.0) * 0.25 * smoothstep(0.06, 0.0, abs(rr - 0.42));
          return acc * vis * uFlare;
        }
        void main(){
          vec4 col = texture2D(tDiffuse, vUv);
          float z = texture2D(tDepth, vUv).x;
          vec3 fl = uFlare > 0.0 ? flare() : vec3(0.0);
          if (z >= 1.0) { gl_FragColor = vec4(col.rgb + fl, col.a); return; }   // sky and clouds
          vec4 v = uProjInv * vec4(vUv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0); v /= v.w;
          vec3 wp = (uCamWorld * v).xyz, rd = wp - uCamPos;
          float d = length(rd); rd /= d;
          // transmittance: overall haze (as the old fog), times dust that thins with height
          float T = exp(-uDens * d);
          float yc = max(uCamPos.y, -2.0), yp = max(wp.y, -2.0), dy = yp - yc;
          float ec = exp(-yc / uHazeH), ep = exp(-yp / uHazeH);
          T *= exp(-uHaze * d * (abs(dy) > 0.01 ? uHazeH * (ec - ep) / dy : ec));
          // light shafts: share of the ray (first part) that is in sunlight
          float lit = 1.0;
          if (uHasShadow > 0.5) {
            float L = min(d, ${SHAFT_LEN}.0), j = fract(ign(gl_FragCoord.xy) + uFrame * 0.618034);
            lit = 0.0;
            for (int i = 0; i < STEPS; i++) lit += litAt(uCamPos + rd * (L * (float(i) + j) / float(STEPS)));
            lit /= float(STEPS);
          }
          float mu = max(dot(rd, uSunDir), 0.0);
          vec3 air = mix(uDust, uFar, smoothstep(150.0, 1500.0, d)) * mix(0.75, 1.0, lit)
                   + uSunCol * uScatter * (0.35 + 1.4 * pow(mu, 6.0)) * lit;
          gl_FragColor = vec4(mix(air, col.rgb, T) + fl, col.a);
        }`,
      depthTest: false, depthWrite: false,
    });
    this.fsQuad = new FullScreenQuad(this.material);
    this._sp = new THREE.Vector3(); this._d = new THREE.Vector3();
  }
  render(renderer, writeBuffer, readBuffer) {
    const u = this.material.uniforms, cam = this.camera, sh = this.sun.shadow;
    u.tDiffuse.value = readBuffer.texture; u.tDepth.value = readBuffer.depthTexture;
    this.depth = readBuffer.depthTexture;   // the scene's depth, for the smoothing pass after this one
    u.uProjInv.value.copy(cam.projectionMatrixInverse); u.uCamWorld.value.copy(cam.matrixWorld);
    u.uCamPos.value.setFromMatrixPosition(cam.matrixWorld);
    u.tShadow.value = sh.map ? sh.map.texture : null; u.uHasShadow.value = sh.map ? 1 : 0;
    u.uShadowMat.value.copy(sh.matrix);
    // flare strength: the sun's place on screen, fading out as it leaves the frame
    const sp = this._sp.copy(u.uSunDir.value).multiplyScalar(1000).add(u.uCamPos.value).project(cam);
    const facing = cam.getWorldDirection(this._d).dot(u.uSunDir.value);
    const edge = Math.max(Math.abs(sp.x), Math.abs(sp.y));
    u.uFlare.value = facing > 0 ? FLARE * smooth(1.25, 0.8, edge) : 0;
    u.uSunUV.value.set(sp.x * 0.5 + 0.5, sp.y * 0.5 + 0.5);
    u.uAspect.value = readBuffer.width / readBuffer.height;
    renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer);
    this.fsQuad.render(renderer);
  }
  dispose() { this.material.dispose(); this.fsQuad.dispose(); }
}

// ---------------------------------------------------------------- smoothing while moving (TAA)
// Each moving frame is shifted by a different fraction of a pixel, then blended with the frames
// before it: every pixel's position last frame is found from its depth and the previous camera,
// and the old colour there is kept (limited to the range of its neighbours now, so nothing
// smears). Edges and fine detail stop crawling and flickering while the camera moves.
class TAAPass extends Pass {
  constructor(camera, atmos) {
    super();
    this.camera = camera; this.atmos = atmos; this.needsSwap = true;
    const opt = { type: THREE.HalfFloatType, depthBuffer: false };
    this.hist = [new THREE.WebGLRenderTarget(1, 1, opt), new THREE.WebGLRenderTarget(1, 1, opt)];
    this.cur = 0; this.valid = false;
    this.prevVP = new THREE.Matrix4(); this.projUnjit = new THREE.Matrix4();
    this.material = new THREE.ShaderMaterial({
      uniforms: {
        tCur: { value: null }, tHist: { value: null }, tDepth: { value: null }, uTexel: { value: new THREE.Vector2() },
        uProjInv: { value: new THREE.Matrix4() }, uCamWorld: { value: new THREE.Matrix4() }, uPrevVP: { value: new THREE.Matrix4() }, uValid: { value: 0 },
        uShipInv: { value: new THREE.Matrix4() }, uShipPrev: { value: new THREE.Matrix4() },
      },
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: `
        uniform sampler2D tCur, tHist, tDepth; uniform vec2 uTexel; uniform mat4 uProjInv, uCamWorld, uPrevVP, uShipInv, uShipPrev; uniform float uValid;
        varying vec2 vUv;
        vec3 tm(vec3 c){ return c / (1.0 + max(c.r, max(c.g, c.b))); }       // blend in a squashed range,
        vec3 itm(vec3 c){ return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3); } // so bright pixels don't dominate
        // old frame read with a sharp (Catmull-Rom) filter: plain bilinear reads would soften the
        // picture a little more every frame
        vec3 histCR(vec2 uv){
          vec2 ts = 1.0 / uTexel, sp = uv * ts, t1 = floor(sp - 0.5) + 0.5, f = sp - t1;
          vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
          vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
          vec2 w12 = w1 + w2, t0 = (t1 - 1.0) * uTexel, t3 = (t1 + 2.0) * uTexel, t12 = (t1 + w2 / w12) * uTexel;
          vec3 r = texture2D(tHist, vec2(t12.x, t0.y)).rgb * w12.x * w0.y
                 + texture2D(tHist, vec2(t0.x, t12.y)).rgb * w0.x * w12.y
                 + texture2D(tHist, t12).rgb * w12.x * w12.y
                 + texture2D(tHist, vec2(t3.x, t12.y)).rgb * w3.x * w12.y
                 + texture2D(tHist, vec2(t12.x, t3.y)).rgb * w12.x * w3.y;
          return max(r / (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y), 0.0);
        }
        void main(){
          vec3 cur = tm(texture2D(tCur, vUv).rgb), mn = cur, mx = cur;
          for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            if (i == 0 && j == 0) continue;
            vec3 c = tm(texture2D(tCur, vUv + vec2(float(i), float(j)) * uTexel).rgb); mn = min(mn, c); mx = max(mx, c);
          }
          float z = texture2D(tDepth, vUv).x;
          vec4 v = uProjInv * vec4(vUv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0); v /= v.w;
          vec4 w = uCamWorld * v;
          // a point on the moving ship was carried along with it: find it where the ship was
          vec3 sp = (uShipInv * w).xyz;
          if (all(lessThan(abs(sp - vec3(0.0, 0.25, -0.3)), vec3(2.6, 1.1, 3.6)))) w = uShipPrev * vec4(sp, 1.0);
          vec4 pc = uPrevVP * w;
          vec2 puv = pc.xy / pc.w * 0.5 + 0.5;
          float a = 1.0;
          vec3 h = cur;
          if (uValid > 0.5 && pc.w > 0.0 && all(greaterThan(puv, vec2(0.0))) && all(lessThan(puv, vec2(1.0)))) {
            h = clamp(tm(histCR(puv)), mn, mx);
            a = 0.15;
          }
          gl_FragColor = vec4(itm(mix(h, cur, a)), 1.0);
        }`,
      depthTest: false, depthWrite: false,
    });
    this.copyMat = new THREE.ShaderMaterial({
      uniforms: { t: { value: null } },
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: 'uniform sampler2D t; varying vec2 vUv; void main(){ gl_FragColor = texture2D(t, vUv); }',
      depthTest: false, depthWrite: false,
    });
    this.fsQuad = new FullScreenQuad(this.material);
  }
  setSize(w, h) { for (const r of this.hist) r.setSize(w, h); this.valid = false; }
  render(renderer, writeBuffer, readBuffer) {
    const u = this.material.uniforms, cam = this.camera;
    const src = this.hist[this.cur], dst = this.hist[1 - this.cur];
    u.tCur.value = readBuffer.texture; u.tHist.value = src.texture; u.tDepth.value = this.atmos.depth;
    u.uTexel.value.set(1 / readBuffer.width, 1 / readBuffer.height);
    u.uProjInv.value.copy(cam.projectionMatrixInverse); u.uCamWorld.value.copy(cam.matrixWorld);
    u.uPrevVP.value.copy(this.prevVP); u.uValid.value = this.valid ? 1 : 0;
    if (this.ship) { u.uShipInv.value.copy(this.ship.matrixWorld).invert(); u.uShipPrev.value.copy(this.shipPrev || this.ship.matrixWorld); }
    this.fsQuad.material = this.material; renderer.setRenderTarget(dst); this.fsQuad.render(renderer);
    this.copyMat.uniforms.t.value = dst.texture;
    this.fsQuad.material = this.copyMat; renderer.setRenderTarget(this.renderToScreen ? null : writeBuffer); this.fsQuad.render(renderer);
    this.cur = 1 - this.cur; this.valid = true;
    this.prevVP.multiplyMatrices(this.projUnjit, cam.matrixWorldInverse);   // where things were, for next frame
    if (this.ship) (this.shipPrev ||= new THREE.Matrix4()).copy(this.ship.matrixWorld);
  }
  dispose() { for (const r of this.hist) r.dispose(); this.material.dispose(); this.copyMat.dispose(); this.fsQuad.dispose(); }
}
const TAA = num('taa', 1) > 0;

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
  // rock beds: hard layers stand out as cliff bands; soft ones wear back, deepest just under the
  // hard layer above (an undercut). Same heights on both walls and all along the canyon, like
  // real strata. Each entry is a soft bed: [bottom, top, depth].
  const BEDS = [];
  {
    let h = TALUS_H + 1 + rand() * 3;
    while (h < RIM - 4) {
      h += 2 + rand() * 6;                          // a hard bed...
      const soft = 0.8 + rand() * 2.6;              // ...then a soft one
      if (h + soft > RIM - 3) break;
      if (!LEDGES.some((Lh) => h + soft > Lh - 1 && h < Lh + 2.5)) BEDS.push([h, h + soft, 0.8 + rand() * 2.4]);
      h += soft;
    }
  }
  let bedSoft = 0;   // set by bedRecess: how much the last point lies in a soft bed (0..1)
  function bedRecess(s, h) {
    let r = 0; bedSoft = 0;
    for (let b = 0; b < BEDS.length; b++) {
      const [h0, h1, d] = BEDS[b];
      if (h < h0 - 0.2 || h > h1 + 0.2) continue;
      const t = smooth(h0 - 0.15, h0 + 0.35, h) * (1 - smooth(h1 - 0.3, h1 + 0.12, h));
      r += t * d * (0.55 + 0.45 * (h - h0) / (h1 - h0)) * (0.7 + 0.6 * (0.5 + n1(s / 160, 60 + b)));
      bedSoft = Math.max(bedSoft, t);
    }
    return r;
  }
  // vertical joints: the walls split into blocks 6-20 m wide; each block (per ledge band) sits a
  // little further back or forward, with a crack between blocks. Only ever recesses into the rock.
  const JOINTS = [-1, 1].map(() => { const J = []; for (let s = -20 * rand(); s < L + 40; s += 6 + rand() * 14) J.push(s); return J; });
  const hash3 = (a, b, c) => {
    let h = Math.imul((a * 73856093) ^ (b * 19349663) ^ (c * 83492791) ^ SEED, 0x9E3779B1);
    h ^= h >>> 15; h = Math.imul(h, 0x85EBCA77); h ^= h >>> 13;
    return (h >>> 0) / 4294967296;
  };
  function jointRecess(s, side, h) {
    const J = JOINTS[side > 0 ? 1 : 0];
    let lo = 0, hi = J.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (J[m] <= s) lo = m; else hi = m; }
    let g = 0; for (const Lh of LEDGES) if (h > Lh + 0.6) g++;
    const off = (c) => 2.2 * Math.pow(hash3(c, g, side > 0 ? 1 : 2), 1.5);
    const a = J[lo], b = J[hi];
    let o = off(lo);
    if (s > b - 1.5) o += (off(lo + 1) - o) * smooth(b - 1.5, b + 1.5, s);
    if (s < a + 1.5) o = off(lo - 1) + (o - off(lo - 1)) * smooth(a - 1.5, a + 1.5, s);
    return o + 0.9 * (1 - smooth(0, 1.6, Math.min(s - a, b - s)));   // the crack itself
  }
  // the dry wash: a winding flood channel cut into the floor
  const washC = (s, wl, wr) => Math.min(wr - 6, Math.max(-(wl - 6), 9 * n1(s / 150, 70) + 4 * n1(s / 55, 71)));
  const washW = (s) => 7 + 3 * n1(s / 90, 72);
  const washD = (s) => 1.15 + 0.35 * n1(s / 120, 73);
  function washAt(s, lat) {   // 0..1: how far into the channel a floor point is
    const w = washW(s), c = washC(s, sideParams(s, -1).w, sideParams(s, 1).w);
    return 1 - smooth(0.32 * w, 0.5 * w + 1.0, Math.abs(lat - c));
  }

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
  // alcoves and rockfall scars: both only ever cut into the rock. They use their own random
  // stream, so the rest of each canyon stays as it was.
  const rW = mulberry32(SEED ^ 0xA1C0FE);
  // alcoves: big curved recesses sitting on a ledge, deepest at the back and bottom, with a
  // rounded roof (water seeping out at a bed boundary undermines the rock above)
  const ALCOVES = [];
  for (const side of [-1, 1]) {
    for (let s0 = 40 + rW() * 120; s0 < L - 40; s0 += 110 + rW() * 190) {
      const li = Math.floor(rW() * (LEDGES.length - 1));
      const base = LEDGES[li] + 1.6, room = LEDGES[li + 1] - 3 - base;
      if (room < 8) continue;
      ALCOVES.push({ s: s0, side, base, w: 11 + rW() * 16, h: Math.min(room, 11 + rW() * 12), d: 4 + rW() * 6 });
    }
  }
  function alcoveRecess(s, side, h) {
    let r = 0;
    for (const a of ALCOVES) {
      if (a.side !== side || Math.abs(s - a.s) > a.w + 1) continue;
      const u = (s - a.s) / a.w, v = (h - a.base) / a.h;
      if (v < -0.15 || v > 1.05) continue;
      const e = u * u + Math.max(v, 0) ** 2;
      r = Math.max(r, a.d * (1 - smooth(0.5, 1.0, e)) * smooth(-0.15, 0.03, v) * (1 - 0.3 * Math.max(v, 0)));
    }
    return r;
  }
  // rockfalls: a block of wall has broken away, leaving a paler, freshly broken scar set back
  // into the wall, with the fallen blocks heaped at the foot below it (placed further down)
  const ROCKFALLS = [];
  for (let s0 = sShip - 150 + rW() * 60; s0 < L - 40 && ROCKFALLS.length < 11; s0 += 70 + rW() * 110) {
    const side = rW() < 0.5 ? -1 : 1, hTop = 30 + rW() * 80, hh = 16 + rW() * 30;
    ROCKFALLS.push({ s: s0, side, top: hTop, bot: Math.max(TALUS_H + 2, hTop - hh), w: 7 + rW() * 9, d: 1 + rW() * 1.8 });
  }
  let scarHere = 0;   // set by scarRecess: how much the last point lies in a fresh scar (0..1)
  function scarRecess(s, side, h) {
    let r = 0; scarHere = 0;
    for (const f of ROCKFALLS) {
      if (f.side !== side || Math.abs(s - f.s) > f.w + 3 || h < f.bot - 3 || h > f.top + 3) continue;
      const jag = 2.2 * n1(h / 4 + f.s, 80) + 1.4 * n1(s / 3 + f.top, 81);   // broken, uneven edges
      const t = smooth(-1.5, 0.5, f.w + jag - Math.abs(s - f.s)) * smooth(-1.5, 0.5, h - f.bot + jag) * smooth(-1.5, 0.5, f.top + jag - h);
      // stepped: fresh blocks come away along the bedding, so the scar's back is uneven
      const step = 0.5 + 0.5 * Math.sign(Math.sin(h * 0.9 + f.s));
      r = Math.max(r, t * f.d * (0.6 + 0.4 * step));
      scarHere = Math.max(scarHere, t);
    }
    return r;
  }

  // fixed sample template so every station has the same vertex count
  const FLOOR_F = Array.from({ length: 16 }, (_, i) => 0.04 + 0.94 * (i / 15));
  const TALUS_F = [0.12, 0.26, 0.4, 0.55, 0.7, 0.85, 1.0];
  let WALL_H = [];
  for (let h = TALUS_H + 1.25; h < RIM; h += 2) WALL_H.push(h);
  for (const Lh of LEDGES) for (const d of [-0.4, 0, 0.4, 0.8, 1.2, 1.6, 2.5, 4, 6]) WALL_H.push(Lh + d);
  for (const [h0, h1] of BEDS) for (const h of [h0 - 0.15, h0 + 0.35, (h0 + h1) / 2, h1 - 0.3, h1 + 0.12]) WALL_H.push(h);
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
  const wallDisp = (x, y, z) => 5 * fbm3(x * 0.011, y * 0.018, z * 0.011, 4)
    + 2.5 * fbm3(x * 0.05, y * 0.008, z * 0.05, 3)                     // vertical fluting
    + 1.2 * fbm3(x * 0.14, y * 0.14, z * 0.14, 2)
    + 0.3 * Math.sin(y * 1.1 + 2 * fbm3(x * 0.02, 0, z * 0.02, 1));   // fine layer grooves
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
  const surf = new Float32Array(S * V * 2);   // per vertex: (in the wash 0..1, in a soft bed 0..1), for the shader
  const drip = new Float32Array(S * V * 3);   // per vertex: closeness below the nearest drip edge (rim, ledge), distance along
  const DRIP_SRC = [...LEDGES, RIM];
  const dripAt = (h) => { for (const d of DRIP_SRC) if (d >= h - 0.2) return Math.max(0, 1 - (d - h) / 80); return 0; };
  const regJ = new Int8Array(V);              // region of each template column: 0 floor, 1 talus, 2 wall, 3 plateau
  const pw = new THREE.Vector3();
  for (let i = 0; i < S; i++) {
    const { P, R } = frames[i];
    const s = i * STEP;
    const k = kapS[i];
    const inner = Math.abs(k) > 1e-5 ? Math.sign(k) : 0;
    const Rad = Math.abs(k) > 1e-5 ? 1 / Math.abs(k) : 1e9;
    const sides = [-1, 1].map((side) => sideProfile(sideParams(s, side)));
    let vi = i * V;
    let extra = 0;
    const put = (side, e) => {
      let x = e.x;
      if (e.region === 2) {
        x += jointRecess(s, side, e.h) + bedRecess(s, e.h);
        surf[vi * 2 + 1] = bedSoft;
        extra = alcoveRecess(s, side, e.h) + scarRecess(s, side, e.h);
        drip[vi * 3] = dripAt(e.h) * (1 - scarHere); drip[vi * 3 + 1] = s * side; drip[vi * 3 + 2] = scarHere;
      }
      if (i === 0) regJ[vi] = e.region;
      if (side === inner) { const c = 0.7 * Rad; if (x > c) x = c + (x - c) * 0.15; }
      // alcoves and scars go in after the squeeze on the inside of a bend (it would flatten
      // them), but never so far that the wall could fold over itself
      if (extra > 0) x = side === inner ? Math.max(x, Math.min(x + extra, 0.95 * Rad)) : x + extra;
      extra = 0;
      pw.copy(P).addScaledVector(R, side * x); pw.y += e.h;
      const X = pw.x, Y = pw.y, Z = pw.z;
      if (e.region === 2 || e.region === 1) {
        const ww = e.region === 2 ? 1 : 0.35 * e.t;
        pw.addScaledVector(R, side * ww * wallDisp(X, Y, Z));
        if (e.region === 1) pw.y += 0.8 * fbm3(X * 0.1, Y * 0.1, Z * 0.1, 2);
      } else if (e.region === 0) {
        const wsh = washAt(s, side * x);
        pw.y += floorDisp(X, Z) * (1 - 0.6 * wsh) - washD(s) * wsh;
        surf[vi * 2] = wsh;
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
  canyonGeo.setAttribute('aSurf', new THREE.BufferAttribute(surf, 2));
  canyonGeo.setAttribute('aDrip', new THREE.BufferAttribute(drip, 3));
  canyonGeo.computeVertexNormals();

  function groundAt(s, xLat) {   // approximate floor/talus height at a lateral offset
    const side = xLat < 0 ? -1 : 1, x = Math.abs(xLat);
    const p = sideParams(s, side);
    const { P, R } = frameAt(s);
    const X = P.x + R.x * xLat, Z = P.z + R.z * xLat;
    if (x <= p.w) { const f = x / p.w, wsh = washAt(s, xLat); return -0.6 + 0.9 * f * f + floorDisp(X, Z) * (1 - 0.6 * wsh) - washD(s) * wsh; }
    const f = Math.min(1, (x - p.w) / p.talusW);
    return 0.3 + (TALUS_H - 0.3) * Math.pow(f, 1.6);
  }

  const rockMat = makeRockMaterial();
  const scene = new THREE.Scene();

  const turnSign = Math.sign(headingAt(sShip + 300) - headingAt(sShip + 40)) || 1; // + = right
  const F0 = frameAt(sShip);

  const canyon = new THREE.Mesh(canyonGeo, rockMat);
  canyon.castShadow = canyon.receiveShadow = true;
  scene.add(canyon);
  // close off the two ends of the canyon with a rock face (its own cross-section, filled in),
  // so looking down the canyon toward an end never shows the sky through the gap
  {
    const cp = [], ci = [];
    for (const [i, dir] of [[0, 1], [S - 1, -1]]) {
      const { P, T } = frames[i], base = cp.length / 3;
      cp.push(P.x, P.y + RIM - 1, P.z);                         // fan centre, just under the rim
      for (let j = 0; j < V; j++) { const o = (i * V + j) * 3; cp.push(pos[o], pos[o + 1], pos[o + 2]); }
      for (let j = 0; j < V - 1; j++) {
        const A = base, B = base + 1 + j, Cc = base + 2 + j;
        // wind each triangle to face into the canyon
        const ax = cp[B * 3] - cp[A * 3], ay = cp[B * 3 + 1] - cp[A * 3 + 1], az = cp[B * 3 + 2] - cp[A * 3 + 2];
        const bx = cp[Cc * 3] - cp[A * 3], by = cp[Cc * 3 + 1] - cp[A * 3 + 1], bz = cp[Cc * 3 + 2] - cp[A * 3 + 2];
        const nx = ay * bz - az * by, nz = ax * by - ay * bx;
        if ((nx * T.x + nz * T.z) * dir >= 0) ci.push(A, B, Cc); else ci.push(A, Cc, B);
      }
    }
    const cg = new THREE.BufferGeometry();
    const nv = cp.length / 3;
    cg.setAttribute('position', new THREE.Float32BufferAttribute(cp, 3));
    cg.setIndex(ci);
    cg.computeVertexNormals();
    cg.setAttribute('aSurf', new THREE.BufferAttribute(new Float32Array(nv * 2), 2));
    cg.setAttribute('aDrip', new THREE.BufferAttribute(new Float32Array(nv * 3), 3));
    cg.setAttribute('aBake', new THREE.BufferAttribute(new Float32Array(nv * 2).fill(0.45), 2));
    const caps = new THREE.Mesh(cg, rockMat);
    caps.castShadow = caps.receiveShadow = true;
    scene.add(caps);
  }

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

  // (haze is drawn by the atmosphere pass in post-processing, not by scene fog)

  // ---------------------------------------------- clouds: a sky layer, plus their shadows (in the rock shader)
  CLOUD.cover.value = Q.get('clouds') === '0' ? 9 : 0.5 + rand() * 0.08;   // ?clouds=0: clear sky
  CLOUD.off.value.set(rand() * 20000, rand() * 20000);
  CLOUD.sun.value.copy(sunDir);
  {
    const cloudMat = new THREE.ShaderMaterial({
      uniforms: {
        uNoise: { value: NOISE_TEX }, uCloudCover: CLOUD.cover, uCloudOff: CLOUD.off, uSunW: CLOUD.sun,
        uLit: { value: new THREE.Color(0xfff0e0).multiplyScalar(num('cloudb', 2.6)) },
        uShade: { value: new THREE.Color(0x8d94a6).multiplyScalar(num('cloudb', 2.6) * 0.5) },
      },
      vertexShader: 'varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }',
      fragmentShader: CLOUD_GLSL + `
        uniform vec3 uLit, uShade;
        varying vec3 vW;
        void main(){
          vec3 d = normalize(vW - cameraPosition);
          if (d.y < 0.015) discard;
          vec2 xz = cameraPosition.xz + d.xz * ((CLOUD_H - cameraPosition.y) / d.y);
          float c = cloudAt(xz);
          float behind = cloudAt(xz + uSunW.xz * 350.0);     // cloud between this point and the sun: shaded side
          vec3 col = mix(uLit * (1.0 + 0.5 * pow(max(dot(d, uSunW), 0.0), 6.0)), uShade, 0.6 * behind);
          gl_FragColor = vec4(col, c * 0.95 * smoothstep(0.015, 0.12, d.y));
        }`,
      side: THREE.BackSide, transparent: true, depthWrite: false,
    });
    const dome = new THREE.Mesh(new THREE.SphereGeometry(9000, 48, 24), cloudMat);
    dome.position.copy(frameAt(sShip).P);
    dome.renderOrder = -1;
    dome.frustumCulled = false;
    scene.add(dome);
  }

  const sun = new THREE.DirectionalLight(0xffd9b0, num('sun', 3.4));
  const focus = frameAt(sShip + 260).P;
  sun.position.copy(focus).addScaledVector(sunDir, 1500);
  sun.target.position.copy(focus);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  Object.assign(sun.shadow.camera, { left: -650, right: 650, top: 650, bottom: -650, near: 10, far: 3500 });
  sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.6;
  scene.add(sun, sun.target);
  sun.shadow.autoUpdate = false; sun.shadow.needsUpdate = true;   // drawn once (and while refining)
  // the tight shadow map that follows the camera (see LIGHTS_BEGIN); NEAR_R metres each way
  let nearSun = null;
  if (NEAR_R > 0 && LIGHTS_BEGIN) {
    nearSun = new THREE.DirectionalLight(0xffffff, 0);
    nearSun.castShadow = true;
    nearSun.shadow.mapSize.set(2048, 2048);
    Object.assign(nearSun.shadow.camera, { left: -NEAR_R, right: NEAR_R, top: NEAR_R, bottom: -NEAR_R, near: 10, far: 1400 });
    nearSun.shadow.bias = -0.0003; nearSun.shadow.normalBias = 0.06;
    nearSun.shadow.autoUpdate = false;
    scene.add(nearSun, nearSun.target);
  }
  scene.add(new THREE.HemisphereLight(new THREE.Color(Q.get('hsky') ?? '#c4b2a6'), 0xa8552f, num('hemi', 1.35)));

  // ---------------------------------------------- boulders + pebbles (instanced)
  // boulder shapes: 'fractured' (broken chunks), 'slab' (tabular blocks fallen from the rock
  // beds) and 'round' (stones rolled smooth by floods)
  function rockGeo(seedOff, kind = 'fractured', rnd = rand, detail = kind === 'round' ? 2 : 3) {
    let g = new THREE.IcosahedronGeometry(1, detail);
    g.deleteAttribute('normal'); g.deleteAttribute('uv');
    g = mergeVertices(g);
    const p = g.attributes.position, v = new THREE.Vector3();
    const cuts = [];
    const nCuts = kind === 'slab' ? 14 : kind === 'round' ? 0 : 9;
    for (let k = 0; k < nCuts; k++) {
      cuts.push([new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize(), (kind === 'slab' ? 0.5 : 0.62) + rnd() * (kind === 'slab' ? 0.2 : 0.3)]);
    }
    const rough = kind === 'fractured' ? 0.35 : kind === 'slab' ? 0.16 : 0.12;
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const d = 1 + rough * fbm3(v.x * 1.3 + seedOff, v.y * 1.3, v.z * 1.3, 3) + (kind === 'round' ? 0.02 : 0.08) * fbm3(v.x * 5, v.y * 5 + seedOff, v.z * 5, 2);
      v.multiplyScalar(d);
      for (const [n, off] of cuts) { const e = v.dot(n) - off; if (e > 0) v.addScaledVector(n, -e); } // fractured faces
      if (kind === 'slab') { v.y *= 0.5; v.x *= 1.25; }
      else if (kind === 'round') v.y *= 0.72;
      v.y = Math.max(v.y, -0.55) * (v.y > 0 ? 0.8 : 1); // flatter base
      p.setXYZ(i, v.x, v.y, v.z);
    }
    g.computeVertexNormals();
    return g;
  }
  const dummy = new THREE.Object3D();
  const scatter = [];   // [instanced mesh, [[s, lateral, y, size], ...], contact shadow?] for the light bake
  const wl = (s) => sideParams(s, -1).w, wr = (s) => sideParams(s, 1).w;
  const BOULDERS = [
    ['fractured', 150, 0.6], ['fractured', 150, 0.6], ['slab', 130, 0.85], ['slab', 130, 0.85], ['round', 220, -1],
  ];
  BOULDERS.forEach(([kind, PER, talusShare], vI) => {
    const place = [];
    const im = new THREE.InstancedMesh(rockGeo(vI * 41.7, kind), rockMat, PER);
    im.castShadow = im.receiveShadow = true;
    let n = 0, guard = 0;
    while (n < PER && guard++ < 5000) {
      const s = sShip - 30 + rand() * 950;
      let lat, size, onTalus = false;
      if (kind === 'round') {   // river stones: in the wash
        lat = washC(s, wl(s), wr(s)) + (rand() - 0.5) * washW(s) * 0.9;
        size = 0.3 + Math.pow(rand(), 2) * 1.0;
      } else {
        const side = rand() < 0.5 ? -1 : 1;
        const p = sideParams(s, side);
        onTalus = rand() < talusShare;
        lat = side * (onTalus ? p.w + rand() * p.talusW * 0.85 : rand() * (p.w - 2));
        if (!onTalus && s > sShip + 420 && s < sShip + 920 && Math.abs(lat) < 11) {   // clear of the flight line
          lat = side * (11 + Math.max(0, p.w - 13) * (1 - Math.abs(lat) / 11));
        }
        size = onTalus ? 1 + Math.pow(rand(), 2) * 4.5 : 0.5 + Math.pow(rand(), 3) * 2.8;
      }
      if (!onTalus && Math.abs(lat) < 9 && s < sShip + 420) continue;  // keep the racing line clear near the camera
      const { P, R } = frameAt(s);
      dummy.position.copy(P).addScaledVector(R, lat);
      dummy.position.y = groundAt(s, lat) + size * (kind === 'round' ? 0.18 : 0.25);
      dummy.rotation.set(rand() * 0.6, rand() * 6.28, rand() * 0.6);
      dummy.scale.set(size * (0.8 + rand() * 0.5), size * (0.6 + rand() * 0.4), size * (0.8 + rand() * 0.5));
      dummy.updateMatrix();
      im.setMatrixAt(n++, dummy.matrix);
      place.push([s, lat, dummy.position.y, size, onTalus]);
    }
    im.count = n;
    scene.add(im);
    scatter.push([im, place, true]);
  });
  { // pebbles and gravel: about half of them in the wash
    const im = new THREE.InstancedMesh(rockGeo(311.3), rockMat, 1400);
    im.receiveShadow = true;
    const place = [];
    for (let n = 0; n < 1400; n++) {
      const s = sShip - 25 + Math.pow(rand(), 1.3) * 520;
      let lat;
      if (rand() < 0.55) lat = washC(s, wl(s), wr(s)) + (rand() - 0.5) * washW(s) * 1.2;
      else { const side = rand() < 0.5 ? -1 : 1, p = sideParams(s, side); lat = side * rand() * (p.w + p.talusW * 0.3); }
      const size = 0.1 + Math.pow(rand(), 2.5) * 0.5;
      const { P, R } = frameAt(s);
      dummy.position.copy(P).addScaledVector(R, lat);
      dummy.position.y = groundAt(s, lat) + size * 0.15;
      dummy.rotation.set(rand() * 3, rand() * 6.28, rand() * 3);
      dummy.scale.set(size, size * (0.5 + rand() * 0.4), size * (0.8 + rand() * 0.4));
      dummy.updateMatrix(); im.setMatrixAt(n, dummy.matrix);
      place.push([s, lat, dummy.position.y, size, false]);
    }
    scene.add(im);
    scatter.push([im, place, false]);
  }
  { // small stones around the ship: thousands of low-poly chips and cobbles lying on the floor and
    // the foot of the rubble slopes, densest near the camera. Their own random stream, so adding
    // them leaves everything else in the canyon where it was.
    const r2 = mulberry32(SEED ^ 0x51A7E5);
    let g = new THREE.IcosahedronGeometry(1, 0);
    g.deleteAttribute('normal'); g.deleteAttribute('uv'); g = mergeVertices(g);
    const gp = g.attributes.position, gv = new THREE.Vector3();
    for (let i = 0; i < gp.count; i++) {
      gv.fromBufferAttribute(gp, i).multiplyScalar(0.8 + 0.4 * r2());
      gv.y = Math.max(gv.y, -0.35) * (gv.y > 0 ? 0.75 : 1);
      gp.setXYZ(i, gv.x, gv.y, gv.z);
    }
    g = g.toNonIndexed(); g.computeVertexNormals();   // faceted, like broken rock
    const NS = Math.round(num('stones', 8000));
    const im = new THREE.InstancedMesh(g, rockMat, Math.max(1, NS));
    im.receiveShadow = true;
    const place = [];
    let n = 0;
    for (let k = 0; k < NS; k++) {
      const s = sShip - 30 + Math.pow(r2(), 1.8) * 330;
      const side = r2() < 0.5 ? -1 : 1, p = sideParams(s, side);
      let lat = side * r2() * (p.w + p.talusW * 0.5);
      if (r2() < 0.35) lat = washC(s, wl(s), wr(s)) + (r2() - 0.5) * washW(s);
      const size = 0.04 + Math.pow(r2(), 3) * 0.22;
      const { P, R } = frameAt(s);
      dummy.position.copy(P).addScaledVector(R, lat);
      dummy.position.y = groundAt(s, lat) + size * 0.1;
      dummy.rotation.set(r2() * 0.8, r2() * 6.28, r2() * 0.8);
      dummy.scale.set(size * (0.8 + r2() * 0.5), size * (0.5 + r2() * 0.4), size * (0.8 + r2() * 0.5));
      dummy.updateMatrix(); im.setMatrixAt(n++, dummy.matrix);
      place.push([s, lat, dummy.position.y, size, false]);
    }
    im.count = n;
    scene.add(im);
    scatter.push([im, place, false]);
  }
  { // rockfall piles: the blocks that came off each scar, heaped on the rubble slope below it,
    // biggest blocks rolled furthest out (as in real rockfalls)
    const rF = mulberry32(SEED ^ 0xF411);
    const kinds = [['fractured', 3.3], ['slab', 7.9]];
    kinds.forEach(([kind, off], kI) => {
      const MAX = ROCKFALLS.length * 34;
      const im = new THREE.InstancedMesh(rockGeo(off * 17.1, kind, rF, 2), rockMat, Math.max(1, MAX));
      im.castShadow = im.receiveShadow = true;
      const place = [];
      let n = 0;
      for (const f of ROCKFALLS) {
        const p = sideParams(f.s, f.side), cnt = 22 + Math.floor(rF() * 12);
        for (let k = 0; k < cnt && n < MAX; k++) {
          const t = Math.pow(rF(), 0.7);                       // 0 at the wall foot, 1 out on the floor
          const size = (0.4 + Math.pow(rF(), 2.2) * 2.6) * (0.7 + 0.6 * t) * (kI ? 0.9 : 1);
          const s = f.s + (rF() - 0.5) * f.w * (1.6 + t);
          const lat = f.side * (p.w + p.talusW * (0.9 - 0.9 * t) - t * 6 * rF());
          const heap = 1.8 * (1 - t) * (1 - Math.abs(s - f.s) / (f.w * 2));
          const { P, R } = frameAt(s);
          dummy.position.copy(P).addScaledVector(R, lat);
          dummy.position.y = groundAt(s, lat) + Math.max(0, heap) + size * 0.22;
          dummy.rotation.set(rF() * 0.9, rF() * 6.28, rF() * 0.9);
          dummy.scale.set(size * (0.8 + rF() * 0.5), size * (0.6 + rF() * 0.4), size * (0.8 + rF() * 0.5));
          dummy.updateMatrix(); im.setMatrixAt(n++, dummy.matrix);
          place.push([s, lat, dummy.position.y, size, true]);
        }
      }
      im.count = n;
      scene.add(im);
      scatter.push([im, place, true]);
    });
  }
  { // sand drifts: wind piles sand against the bigger boulders on the floor, with a tail downwind
    for (const [, place] of scatter.slice(0, BOULDERS.length - 1)) {
      for (const [s, lat, , size, onTalus] of place) {
        if (onTalus || size < 0.9) continue;
        const reach = 2.8 * size;
        for (let i = Math.max(0, Math.floor((s - reach) / STEP)); i <= Math.min(S - 1, Math.ceil((s + reach) / STEP)); i++) {
          const { P, R } = frames[i], ds = i * STEP - s;
          for (let j = 0; j < V; j++) {
            if (regJ[j] !== 0) continue;
            const o = (i * V + j) * 3;
            const l = (pos[o] - P.x) * R.x + (pos[o + 2] - P.z) * R.z;
            const dn = Math.hypot(ds / (ds > 0 ? 2.6 * size : 1.3 * size), (l - lat) / (1.3 * size));
            if (dn < 1) pos[o + 1] += 0.28 * size * (1 - smooth(0.35, 1, dn)) * (1 - surf[(i * V + j) * 2]);
          }
        }
      }
    }
    canyonGeo.attributes.position.needsUpdate = true;
    canyonGeo.computeVertexNormals();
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
    ag.setAttribute('aSurf', new THREE.BufferAttribute(new Float32Array((NT + 1) * NR * 2), 2));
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
  let canyonBake = null, plantCount = 0;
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
    const bake = canyonBake = new Float32Array(S * V * 2);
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

  // ---------------------------------------------- plants: scrub on the floor, rubble and ledges; junipers on ledges and the rim
  // Placed on flat spots of the actual canyon mesh, so they always sit on the rock.
  {
    const sRGB = (hex) => new THREE.Color().setStyle(hex, THREE.SRGBColorSpace);
    const blob = (r, x, y, z, sx, sy, sz, col, detail) => {
      const g = new THREE.IcosahedronGeometry(r, detail);
      g.scale(sx, sy, sz); g.rotateY(rand() * 6.28); g.translate(x, y, z);
      const c = new Float32Array(g.attributes.position.count * 3);
      for (let i = 0; i < c.length; i += 3) { c[i] = col.r; c[i + 1] = col.g; c[i + 2] = col.b; }
      g.setAttribute('color', new THREE.BufferAttribute(c, 3));
      g.deleteAttribute('uv');
      return g;
    };
    const shrubGeo = () => {
      const parts = [], n = 5 + Math.floor(rand() * 3);
      for (let k = 0; k < n; k++) {
        const a = rand() * 6.28, r = Math.sqrt(rand()) * 0.45;
        const col = sRGB(['#9aa083', '#a89f7c', '#8b9472', '#b3a47e'][k % 4]);   // sage, saltbush, dry grass
        parts.push(blob(0.22 + rand() * 0.2, Math.cos(a) * r, 0.18 + rand() * 0.35, Math.sin(a) * r, 1, 0.8 + rand() * 0.4, 1, col, 0));
      }
      return mergeGeometries(parts);
    };
    const treeGeo = () => {
      const trunk = new THREE.CylinderGeometry(0.06, 0.14, 1.4, 6, 1).toNonIndexed();
      trunk.rotateZ((rand() - 0.5) * 0.4); trunk.translate(0, 0.7, 0);
      const tc = sRGB('#5a4636'), c = new Float32Array(trunk.attributes.position.count * 3);
      for (let i = 0; i < c.length; i += 3) { c[i] = tc.r; c[i + 1] = tc.g; c[i + 2] = tc.b; }
      trunk.setAttribute('color', new THREE.BufferAttribute(c, 3)); trunk.deleteAttribute('uv');
      const parts = [trunk];
      for (let k = 0; k < 8; k++) {
        const a = rand() * 6.28, r = Math.sqrt(rand()) * 0.55, y = 1.0 + rand() * 1.2;
        parts.push(blob(0.32 + rand() * 0.28 * (1.4 - (y - 1) / 1.2), Math.cos(a) * r, y, Math.sin(a) * r, 1, 0.85, 1, sRGB(k % 3 ? '#56664a' : '#66734f'), 1));
      }
      return mergeGeometries(parts);
    };
    // candidate spots: flat vertices near the part of the canyon the camera can see
    const nrmA = canyonGeo.attributes.normal.array;
    const spots = { ground: [], high: [], tree: [] };   // shrubs on the floor/rubble, shrubs on ledges/rim, trees
    const iA = Math.max(1, Math.floor((sShip - 150) / STEP)), iB = Math.min(S - 2, Math.ceil((sShip + 1000) / STEP));
    const plat0 = regJ.indexOf(3);
    for (let i = iA; i <= iB; i++) {
      const { P, R } = frames[i];
      for (let j = 1; j < V - 1; j++) {
        const v = i * V + j, o = v * 3;
        if (nrmA[o + 1] < 0.8) continue;
        const reg = regJ[j];
        const lat = (pos[o] - P.x) * R.x + (pos[o + 2] - P.z) * R.z;
        let pS = 0, pT = 0;
        if (reg === 0) {
          if (surf[v * 2] > 0.25) continue;                                        // not in the wash
          if (Math.abs(lat) < 10 && i * STEP > sShip - 60 && i * STEP < sShip + 420) continue;   // racing line
          pS = 0.08;
        } else if (reg === 1) pS = 0.12;
        else if (reg === 2) { pS = 0.06; pT = 0.02; }                              // ledges and benches
        else if (Math.abs(j - plat0) < 4 || Math.abs(j - (V - 1 - plat0)) < 4) { pS = 0.05; pT = 0.06; }  // the rim
        const r = rand();
        if (r < pT) spots.tree.push(v); else if (r < pT + pS) (reg < 2 ? spots.ground : spots.high).push(v);
      }
    }
    const plantMat = makePlantMaterial();
    const plant = (geo, list, max, sMin, sMax, tint) => {
      for (let k = list.length - 1; k > 0; k--) { const r = Math.floor(rand() * (k + 1)); [list[k], list[r]] = [list[r], list[k]]; }
      list = list.slice(0, max);
      const im = new THREE.InstancedMesh(geo, plantMat, Math.max(1, list.length));
      im.castShadow = im.receiveShadow = true;
      const ib = new Float32Array(list.length * 2), col = new THREE.Color();
      list.forEach((v, k) => {
        const o = v * 3, sc = sMin + rand() * (sMax - sMin);
        dummy.position.set(pos[o], pos[o + 1] - 0.08 * sc, pos[o + 2]);
        dummy.rotation.set((rand() - 0.5) * 0.15, rand() * 6.28, (rand() - 0.5) * 0.15);
        dummy.scale.set(sc, sc * (0.85 + rand() * 0.3), sc);
        dummy.updateMatrix(); im.setMatrixAt(k, dummy.matrix);
        im.setColorAt(k, col.setHSL(tint[0] + (rand() - 0.5) * 0.05, tint[1], tint[2] + (rand() - 0.5) * 0.25));
        if (canyonBake) { ib[k * 2] = canyonBake[v * 2]; ib[k * 2 + 1] = canyonBake[v * 2 + 1]; }
      });
      im.count = list.length;
      if (canyonBake) im.geometry.setAttribute('aBake', new THREE.InstancedBufferAttribute(ib, 2));
      scene.add(im);
      return list.length;
    };
    plantCount = plant(shrubGeo(), spots.ground, 800, 0.8, 1.8, [0.15, 0.2, 0.9])
      + plant(shrubGeo(), spots.high, 600, 0.8, 1.8, [0.12, 0.25, 0.92])
      + plant(treeGeo(), spots.tree, 160, 1.1, 2.4, [0.25, 0.1, 0.9]);
    plantMat.userData.bounce.value.copy(rockMat.userData.bounce.value);
  }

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

  // ---------------------------------------------- the flight: a line the ship can fly along
  // Sampled every metre, from just before the opening shot to near the edge of the wide shadow
  // map. It swings wide before a bend and cuts in toward the apex, rises through the gates and
  // floats a few metres over a smoothed floor; the ship banks as hard as the line turns at
  // flying speed. Everything here is worked out once, so flying costs only table look-ups.
  const lat0 = num('lat', 2.5) * -turnSign, HOVER = num('hover', 3.2);
  const fly = (() => {
    const V = Math.max(5, num('speed', 50));
    const s0 = sShip;
    let s1 = Math.min(L - 150, sShip + 900);
    while (s1 > s0 + 250 && frameAt(s1).P.distanceTo(focus) > 560) s1 -= 10;
    const A = s0 - 70, n = Math.ceil(s1 + 70 - A) + 1, iS = s0 - A;
    const F = () => new Float32Array(n);
    const PX = F(), PZ = F(), RX = F(), RZ = F(), LAT = F(), GY = F(), X = F(), Y = F(), Z = F(), HD = F(), BANK = F(), PITCH = F(), GW = F();
    const box = (a, r) => {   // running-mean smoothing, r samples each way
      const c = new Float64Array(n + 1);
      for (let i = 0; i < n; i++) c[i + 1] = c[i] + a[i];
      for (let i = 0; i < n; i++) { const lo = Math.max(0, i - r), hi = Math.min(n - 1, i + r); a[i] = (c[hi + 1] - c[lo]) / (hi - lo + 1); }
    };
    const kap = (s) => (headingAt(s + 8) - headingAt(s - 8)) / 16;   // > 0: bending right
    for (let i = 0; i < n; i++) {
      const s = A + i, { P, R } = frameAt(s);
      PX[i] = P.x; PZ[i] = P.z; RX[i] = R.x; RZ[i] = R.z;
      const raw = 1500 * (kap(s) - 0.9 * kap(s + 50)) + 2.5 * n1(s / 140, 81);
      const lim = Math.max(1.5, Math.min(7, sideParams(s, raw < 0 ? -1 : 1).w - 6));
      LAT[i] = Math.max(-lim, Math.min(lim, raw));
      for (const ds of gateDs) GW[i] = Math.max(GW[i], Math.exp(-(((s - sShip - ds) / 30) ** 2)));
    }
    box(LAT, 25); box(LAT, 25);
    const d0 = lat0 - LAT[iS];   // start from where the ship sits in the opening shot
    for (let i = 0; i < n; i++) LAT[i] = (i <= iS ? lat0 : LAT[i] + d0 * Math.exp(-(i - iS) / 45)) * (1 - GW[i]);
    for (let i = 0; i < n; i++) GY[i] = groundAt(A + i, LAT[i]);
    { const g = GY.slice(); for (let i = 0; i < n; i++) for (let k = -3; k <= 3; k++) GY[i] = Math.max(GY[i], g[Math.min(n - 1, Math.max(0, i + k))]); }
    box(GY, 8); box(GY, 8);
    for (let i = 0; i < n; i++) {
      X[i] = PX[i] + RX[i] * LAT[i]; Z[i] = PZ[i] + RZ[i] * LAT[i];
      Y[i] = GY[i] + HOVER + (10 - GY[i] - HOVER) * GW[i];   // gates are centred 10 m up
    }
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1);
      HD[i] = Math.atan2(X[b] - X[a], -(Z[b] - Z[a]));
      if (i) HD[i] = HD[i - 1] + Math.atan2(Math.sin(HD[i] - HD[i - 1]), Math.cos(HD[i] - HD[i - 1]));   // unwrapped
      PITCH[i] = Math.atan((Y[b] - Y[a]) / (b - a));
    }
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - 2), b = Math.min(n - 1, i + 2);
      const k = (HD[b] - HD[a]) / (b - a);
      BANK[i] = Math.max(-0.6, Math.min(0.6, 0.6 * Math.atan(V * V * k / 9.81)));
    }
    box(BANK, 12); box(BANK, 12); box(PITCH, 6);
    const at = (arr, s) => { const x = Math.min(n - 1.0001, Math.max(0, s - A)), i = Math.floor(x); return arr[i] + (arr[i + 1] - arr[i]) * (x - i); };
    const vR = new THREE.Vector3(), vB = new THREE.Vector3(), m4 = new THREE.Matrix4();
    // put an object (the ship) where the line is at s, t seconds into the flight
    function pose(s, t, o) {
      const h = at(HD, s);
      vR.set(Math.cos(h), 0, Math.sin(h)); vB.set(-Math.sin(h), 0, Math.cos(h));
      o.position.set(at(X, s), at(Y, s) + 0.09 * Math.sin(t * 2.3), at(Z, s));
      o.quaternion.setFromRotationMatrix(m4.makeBasis(vR, UP, vB));
      o.rotateZ(-at(BANK, s) + 0.025 * Math.sin(t * 1.7));
      o.rotateX(at(PITCH, s) + THREE.MathUtils.degToRad(-2.5));
    }
    // chase camera at s: behind, a little toward the canyon's middle, looking well up the line
    function chase(s, cam, look) {
      const c = s - 15, lift = at(Y, c) - at(GY, c) - HOVER, cl = 0.4 * at(LAT, c);
      cam.set(at(PX, c) + at(RX, c) * cl, at(GY, c) + 6 + 0.7 * lift, at(PZ, c) + at(RZ, c) * cl);
      const f = s + 70;
      look.set(at(PX, f), 2 + 0.5 * lift, at(PZ, f));
      return -at(BANK, s) * 0.2;   // camera roll: leaning a little into the turn
    }
    return { V, s0, s1, at, pose, chase, LAT, PX, PZ, RX, RZ, HD, GY, Y, GW };
  })();
  // dust thrown up by the ship. Each grain stays put in the world while the ship flies on: it
  // was kicked up at a spot on the line (sp), and rises and spreads as the ship gets further
  // ahead (b metres); once it's bEnd behind, it starts again under the ship.
  //   spread(i, b): sideways offset   write(i, b, x, ground, z): store the grain
  const trails = [];
  function makeTrail(N, bMin, bEnd, b0, spread, write) {
    const sp = new Float32Array(N), cx = new Float32Array(N), cz = new Float32Array(N), rx = new Float32Array(N), rz = new Float32Array(N);
    const gC = new Float32Array(N), gE = new Float32Array(N);
    const spawn = (i, s) => {
      const lat = fly.at(fly.LAT, s);
      sp[i] = s; rx[i] = fly.at(fly.RX, s); rz[i] = fly.at(fly.RZ, s);
      cx[i] = fly.at(fly.PX, s) + rx[i] * lat; cz[i] = fly.at(fly.PZ, s) + rz[i] * lat;
      gC[i] = groundAt(s, lat); gE[i] = groundAt(s, lat + spread(i, bEnd[i]));
    };
    for (let i = 0; i < N; i++) spawn(i, fly.s0 - b0[i]);
    const update = (sCur) => {
      for (let i = 0; i < N; i++) {
        let b = sCur - sp[i];
        if (b > bEnd[i] && b < 2 * bEnd[i] - bMin) { spawn(i, sp[i] + bEnd[i] - bMin); b = sCur - sp[i]; }
        if (b < bMin || b > bEnd[i]) { spawn(i, sCur - bMin - Math.random() * (bEnd[i] - bMin)); b = sCur - sp[i]; }
        const off = spread(i, b), end = spread(i, bEnd[i]);
        write(i, b, cx[i] + rx[i] * off, gC[i] + (gE[i] - gC[i]) * (end ? off / end : 0), cz[i] + rz[i] * off);
      }
    };
    trails.push(update);
    return update;
  }

  // ---------------------------------------------- the ship (placeholder built from primitives)
  const ship = new THREE.Group();
  const shipInv = { value: new THREE.Matrix4() };
  let shipDecal = null;
  {
    const hull = new THREE.MeshPhysicalMaterial({ color: 0xeef1f4, metalness: 0.25, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.15, envMap: envTex, envMapIntensity: 0.12 });
    const dark = new THREE.MeshPhysicalMaterial({ color: 0x2c3238, metalness: 0.85, roughness: 0.32, envMap: envTex, envMapIntensity: 0.15 });
    const glass = new THREE.MeshPhysicalMaterial({ color: 0x0b1820, metalness: 0.9, roughness: 0.05, clearcoat: 1, envMap: envTex, envMapIntensity: 0.25 });
    const glow = new THREE.MeshStandardMaterial({ color: 0x000000, emissive: new THREE.Color(0x52eaff), emissiveIntensity: 4.2 });
    const accent = new THREE.MeshStandardMaterial({ color: 0x00b8d4, emissive: new THREE.Color(0x00c8ff), emissiveIntensity: 2.2, roughness: 0.3 });
    // hull paint: panel seams, an orange racing stripe along the spine, and dust settled on the
    // underside, worked out in the ship's own coordinates so they follow its shape
    hull.onBeforeCompile = (sh) => {
      sh.uniforms.uShipInv = shipInv;
      sh.vertexShader = sh.vertexShader
        .replace('#include <common>', '#include <common>\nuniform mat4 uShipInv; varying vec3 vSP; varying vec3 vSN;')
        .replace('#include <project_vertex>', `#include <project_vertex>
          vSP = (uShipInv * modelMatrix * vec4(transformed, 1.0)).xyz;
          vSN = normalize(mat3(uShipInv * modelMatrix) * objectNormal);`);
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', `#include <common>
          varying vec3 vSP; varying vec3 vSN;
          float hh(vec3 p){ p = fract(p * 0.3183 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
          float vn(vec3 x){ vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
            return mix(mix(mix(hh(i), hh(i + vec3(1,0,0)), f.x), mix(hh(i + vec3(0,1,0)), hh(i + vec3(1,1,0)), f.x), f.y),
                       mix(mix(hh(i + vec3(0,0,1)), hh(i + vec3(1,0,1)), f.x), mix(hh(i + vec3(0,1,1)), hh(i + vec3(1,1,1)), f.x), f.y), f.z); }
          float gSeam = 0.0, gDirt = 0.0;`)
        .replace('#include <color_fragment>', `#include <color_fragment>
          {
            vec3 q = vSP;
            float pz = q.z * 1.3 + 0.35, dz = min(fract(pz), 1.0 - fract(pz)) / 1.3;
            float ax = abs(q.x), dx = min(abs(ax - 0.42), abs(ax - 0.95));
            float w = 0.008, fw = max(fwidth(q.z), fwidth(q.x)) * 1.2;
            gSeam = max(1.0 - smoothstep(w, w + fw, dz), 1.0 - smoothstep(w, w + fw, dx));
            float stripe = (1.0 - smoothstep(0.13, 0.13 + fw, ax)) * smoothstep(0.15, 0.35, vSN.y);
            float pin = (1.0 - smoothstep(0.012, 0.012 + fw, abs(ax - 0.17))) * smoothstep(0.15, 0.35, vSN.y);
            diffuseColor.rgb = mix(diffuseColor.rgb, vec3(1.0, 0.28, 0.04), stripe);
            diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.02, 0.02, 0.025), pin * 0.9);
            diffuseColor.rgb *= 1.0 - 0.3 * gSeam;
            gDirt = smoothstep(0.25, -0.5, vSN.y) * (0.45 + 0.55 * vn(q * 3.0)) + 0.35 * smoothstep(0.6, 0.9, vn(q * 7.0 + 3.0)) * smoothstep(0.0, 2.5, q.z);
            gDirt = clamp(gDirt, 0.0, 1.0);
            diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.42, 0.3, 0.22), gDirt * 0.7);
          }`)
        .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
          roughnessFactor = mix(roughnessFactor, 0.85, max(gDirt * 0.8, gSeam * 0.6));`)
        .replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>
          material.clearcoat *= 1.0 - gDirt;`);
    };
    // red and green navigation lights on the fins, white strobe on the tail
    const navR = new THREE.MeshBasicMaterial({ color: new THREE.Color(4, 0.25, 0.2) }), navG = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.3, 4, 0.8) });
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
    {
      const nav = new THREE.SphereGeometry(0.06, 12, 8);
      add(nav, navR, -1.9, 0.82, 1.86); add(nav, navG, 1.9, 0.82, 1.86);
      add(nav, new THREE.MeshBasicMaterial({ color: new THREE.Color(5, 5, 5) }), 0, 0.42, 2.8);
      // vents along the engine pods and a short antenna behind the canopy
      for (const sx of [-1, 1]) for (let k = 0; k < 4; k++) add(new THREE.BoxGeometry(0.05, 0.16, 0.36), dark, sx * 2.2, -0.08, -0.2 + k * 0.42);
      add(new THREE.CylinderGeometry(0.012, 0.02, 0.6, 6), dark, 0.18, 0.72, 0.7, (m) => { m.rotation.x = -0.5; });
    }
    const pl = new THREE.PointLight(0x58e6ff, 18, 9, 2); pl.position.set(0, -1.2, 0.4); ship.add(pl);
    const tl = new THREE.PointLight(0x58e6ff, 25, 10, 2); tl.position.set(0, 0, 4.2); ship.add(tl);
  }
  {
    const { P, T, R } = F0;
    const lat = lat0;
    const sx = new THREE.Vector3().copy(P).addScaledVector(R, lat);
    ship.position.copy(sx); ship.position.y = groundAt(sShip, lat) + HOVER;
    ship.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(R, UP, T.clone().negate()));
    ship.rotateZ(-turnSign * THREE.MathUtils.degToRad(num('bank', 22)));
    ship.rotateX(THREE.MathUtils.degToRad(-2.5));
    ship.scale.setScalar(1.15);
    scene.add(ship);
    ship.updateMatrixWorld(true);
    shipInv.value.copy(ship.matrixWorld).invert();

    // cyan glow on the sand under the ship
    const dec = shipDecal = new THREE.Mesh(new THREE.PlaneGeometry(5, 8), new THREE.MeshBasicMaterial({
      map: softDot(128, [[0, 'rgba(90,230,255,1)'], [0.4, 'rgba(60,200,255,.35)'], [1, 'rgba(0,0,0,0)']]),
      transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0.14, polygonOffset: true, polygonOffsetFactor: -4,
    }));
    dec.rotation.x = -Math.PI / 2; dec.rotation.z = -Math.atan2(T.x, -T.z);
    dec.position.set(sx.x, groundAt(sShip, lat) + 0.35, sx.z);
    scene.add(dec);

    // kicked-up dust trailing behind and under the ship (a trail: see makeTrail)
    const KN = 900, kEnd = new Float32Array(KN), kB0 = new Float32Array(KN), kU = new Float32Array(KN), kH = new Float32Array(KN), dcol = [];
    const rK = mulberry32(SEED ^ 0x7A11);
    for (let k = 0; k < KN; k++) {
      const r1 = rand(), r2 = rand(), r3 = rand(), r4 = rand();
      kEnd[k] = -1 + 15.5 * Math.sqrt(rK());              // most grains settle soon after the ship passes
      kB0[k] = -1.5 + Math.pow(r1, 0.8) * (kEnd[k] + 1.5);
      kU[k] = r2 - 0.5; kH[k] = r3 * r3;
      const b = 0.55 + r4 * 0.3; dcol.push(0.95 * b, 0.72 * b, 0.55 * b);
    }
    const dpos = new Float32Array(KN * 3);
    const dgeo = new THREE.BufferGeometry();
    dgeo.setAttribute('position', new THREE.BufferAttribute(dpos, 3).setUsage(THREE.DynamicDrawUsage));
    dgeo.setAttribute('color', new THREE.Float32BufferAttribute(dcol, 3));
    const kickUpdate = makeTrail(KN, -1.5, kEnd, kB0, (i, b) => kU[i] * (2.5 + b * 0.7), (i, b, x, g, z) => {
      dpos[i * 3] = x; dpos[i * 3 + 1] = g + 0.15 + kH[i] * (0.4 + b * 0.12); dpos[i * 3 + 2] = z;
    });
    trails[trails.length - 1] = (sc) => { kickUpdate(sc); dgeo.attributes.position.needsUpdate = true; };
    kickUpdate(fly.s0);
    const kp = new THREE.Points(dgeo, new THREE.PointsMaterial({
      size: 0.9, map: softDot(64, [[0, 'rgba(255,255,255,1)'], [1, 'rgba(255,255,255,0)']]),
      vertexColors: true, transparent: true, opacity: 0.22, depthWrite: false,
    }));
    kp.frustumCulled = false;
    scene.add(kp);
  }

  // ---------------------------------------------- dust in the air: floating motes and a dust devil
  // Both are point sprites. Each point checks the sun's shadow map (in the vertex shader), so
  // dust only glows where sunlight actually reaches it, and glows most when you look toward
  // the sun (light scatters forward off fine dust). Own random stream.
  const dustParts = [];
  if (num('dust', 1) > 0) {
    const rD = mulberry32(SEED ^ 0xD057);
    const dustMat = (additive) => {
      const m = new THREE.ShaderMaterial({
        uniforms: {
          tShadow: { value: null }, uShadowMat: { value: new THREE.Matrix4() }, uHasShadow: { value: 0 },
          uSunDir: { value: sunDir.clone() }, uScale: { value: 500 },
          uLit: { value: additive ? new THREE.Color(1.0, 0.86, 0.7) : new THREE.Color(0.74, 0.52, 0.37) }, uShade: { value: additive ? new THREE.Color(0.1, 0.085, 0.08) : new THREE.Color(0.38, 0.26, 0.19) },
        },
        vertexShader: `#include <packing>
          uniform sampler2D tShadow; uniform mat4 uShadowMat; uniform float uHasShadow, uScale;
          uniform vec3 uSunDir, uLit, uShade;
          attribute float aSize; attribute float aAlpha;
          varying vec3 vCol; varying float vA;
          void main(){
            vec4 w = modelMatrix * vec4(position, 1.0);
            float lit = 1.0;
            if (uHasShadow > 0.5) {
              vec4 sc = uShadowMat * w; vec3 c = sc.xyz / sc.w;
              if (c.x > 0.0 && c.x < 1.0 && c.y > 0.0 && c.y < 1.0 && c.z < 1.0) lit = step(c.z - 0.002, unpackRGBAToDepth(texture2D(tShadow, c.xy)));
            }
            vec3 vd = normalize(w.xyz - cameraPosition);
            float fwd = pow(max(dot(vd, uSunDir), 0.0), 4.0);
            vCol = mix(uShade, uLit * (${additive ? '0.25 + 2.2 * fwd' : '0.9 + 0.8 * fwd'}), lit);
            vec4 mv = viewMatrix * w;
            gl_Position = projectionMatrix * mv;
            float px = aSize * uScale / -mv.z;
            vA = aAlpha * min(1.0, px * px);             // sub-pixel motes fade instead of shrinking
            vA *= smoothstep(2.0, 12.0, -mv.z);            // and puffs right in front of the lens fade out
            gl_PointSize = max(px, 1.0);
          }`,
        fragmentShader: `varying vec3 vCol; varying float vA;
          void main(){
            vec2 d = gl_PointCoord - 0.5; float r = dot(d, d) * 4.0;
            if (r > 1.0) discard;
            float a = vA * (1.0 - r) * (1.0 - r);
            gl_FragColor = vec4(vCol * ${additive ? 'a' : '1.0'}, ${additive ? '1.0' : 'a'});
          }`,
        transparent: true, depthWrite: false,
        blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
      });
      return m;
    };
    const makePoints = (pts3, sizes, alphas, additive) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pts3, 3));
      g.setAttribute('aSize', new THREE.Float32BufferAttribute(sizes, 1));
      g.setAttribute('aAlpha', new THREE.Float32BufferAttribute(alphas, 1));
      const pm = new THREE.Points(g, dustMat(additive));
      pm.frustumCulled = false;
      pm.onBeforeRender = (r, sc, cam) => {
        const u = pm.material.uniforms, sh = sun.shadow;
        u.tShadow.value = sh.map ? sh.map.texture : null; u.uHasShadow.value = sh.map ? 1 : 0;
        u.uShadowMat.value.copy(sh.matrix);
        u.uScale.value = r.getDrawingBufferSize(tmpV2).y / (2 * Math.tan(THREE.MathUtils.degToRad(cam.fov) / 2)) * (cam.view && cam.view.enabled ? cam.view.fullHeight / cam.view.height : 1);
      };
      scene.add(pm); dustParts.push(pm);
      return g;
    };
    const tmpV2 = new THREE.Vector2();
    { // motes: fine dust hanging in the air around the ship, thicker near the ground
      // (they stay in a stretch from 25 m behind the ship to 145 m ahead: when it flies on, the
      // ones left behind are moved up ahead of it)
      const MN = 4000, p3 = new Float32Array(MN * 3), sz = [], al = [];
      const mS = new Float32Array(MN), mSide = new Float32Array(MN), mF = new Float32Array(MN), mH = new Float32Array(MN);
      const place = (k) => {
        const s = mS[k], prm = sideParams(s, mSide[k]), lat = mSide[k] * mF[k] * (prm.w + prm.talusW * 0.6);
        const { P, R } = frameAt(s);
        p3[k * 3] = P.x + R.x * lat; p3[k * 3 + 1] = groundAt(s, lat) + mH[k]; p3[k * 3 + 2] = P.z + R.z * lat;
      };
      for (let k = 0; k < MN; k++) {
        mS[k] = sShip - 25 + rD() * 170; mSide[k] = rD() < 0.5 ? -1 : 1;
        mF[k] = rD(); mH[k] = 0.3 + Math.pow(rD(), 1.6) * 70;
        place(k);
        sz.push(0.025 + Math.pow(rD(), 3) * 0.05); al.push(0.35 + rD() * 0.5);
      }
      const g = makePoints(p3, sz, al, true), arr = g.attributes.position.array;
      g.attributes.position.setUsage(THREE.DynamicDrawUsage);
      trails.push((sc) => {
        let moved = false;
        for (let k = 0; k < MN; k++) {
          if (mS[k] >= sc - 25 && mS[k] <= sc + 145) continue;
          mS[k] = mS[k] < sc - 25 && mS[k] > sc - 60 ? mS[k] + 170 : sc - 25 + Math.random() * 170;
          mS[k] = Math.min(mS[k], L - 5);
          place(k); moved = true;
          arr[k * 3] = p3[k * 3]; arr[k * 3 + 1] = p3[k * 3 + 1]; arr[k * 3 + 2] = p3[k * 3 + 2];
        }
        if (moved) g.attributes.position.needsUpdate = true;
      });
    }
    { // a dust devil out on the floor ahead: a leaning, swaying funnel that widens upward,
      // with a skirt of dust around its foot
      const s = sShip + 70 + rD() * 90, side = rD() < 0.5 ? -1 : 1, prm = sideParams(s, side);
      const lat0 = side * (0.45 + rD() * 0.35) * prm.w, { P, R, T } = frameAt(s);
      const g0 = groundAt(s, lat0), H = 28 + rD() * 20, lean = (rD() - 0.5) * 0.25, ph = rD() * 6.28;
      const p3 = [], sz = [], al = [];
      for (let k = 0; k < 2600; k++) {
        let h, rad;
        if (k < 600) { h = Math.pow(rD(), 2) * 3; rad = 1 + Math.pow(rD(), 0.6) * 7; }          // skirt
        else { h = Math.pow(rD(), 1.5) * H; rad = (0.8 + h * 0.2) * (0.55 + 0.45 * Math.sqrt(rD())); }
        const a = rD() * 6.283, sway = 2.2 * Math.sin(h * 0.09 + ph);
        const x = Math.cos(a) * rad + sway + lean * h, z = Math.sin(a) * rad + 0.6 * Math.cos(h * 0.07 + ph);
        p3.push(P.x + R.x * (lat0 + x) + T.x * z, g0 + h, P.z + R.z * (lat0 + x) + T.z * z);
        sz.push((0.5 + rD() * 1.6) * (k < 600 ? 1.4 : 1 + h / H));
        al.push((k < 600 ? 0.18 : 0.3) * (1 - 0.7 * h / H) * (0.5 + rD()));
      }
      makePoints(p3, sz, al, false);
    }
    { // the ship's wake: a billowing trail of dust kicked up from the floor, rising and spreading
      // as it falls behind (a trail: see makeTrail)
      const WN = 1800, wEnd = new Float32Array(WN).fill(46), wB0 = new Float32Array(WN), wU = new Float32Array(WN), wH = new Float32Array(WN), wS = new Float32Array(WN), wA = new Float32Array(WN);
      for (let k = 0; k < WN; k++) {
        wB0[k] = 1 + Math.pow(rD(), 0.9) * 45; wU[k] = rD() - 0.5; wH[k] = Math.pow(rD(), 1.5); wS[k] = rD(); wA[k] = rD();
      }
      const p3 = new Float32Array(WN * 3), sz = new Float32Array(WN), al = new Float32Array(WN);
      const geo = makePoints(p3, sz, al, false), P3 = geo.attributes.position, SZ = geo.attributes.aSize, AL = geo.attributes.aAlpha;
      for (const a of [P3, SZ, AL]) a.setUsage(THREE.DynamicDrawUsage);
      const upd = makeTrail(WN, 1, wEnd, wB0, (i, b) => wU[i] * (1.6 + b * 0.45), (i, b, x, g, z) => {
        P3.array[i * 3] = x; P3.array[i * 3 + 1] = g + 0.1 + wH[i] * (0.5 + b * 0.17); P3.array[i * 3 + 2] = z;
        SZ.array[i] = 0.35 + b * 0.05 + wS[i] * 0.6;
        AL.array[i] = 0.16 * (1 - b / 48) * (0.5 + wA[i]);
      });
      trails[trails.length - 1] = (sc) => { upd(sc); P3.needsUpdate = SZ.needsUpdate = AL.needsUpdate = true; };
      upd(fly.s0);
    }
  }

  // ---------------------------------------------- the land beyond the rim: plateau, mesas and buttes
  // One big height grid around the shot, with a hole cut where the canyon and its rim plateau are.
  // Grid lines bunch up near the middle (where detail can be seen) and spread out toward the
  // horizon. Mesas are flat-topped noise thresholds, stepped in two tiers; buttes are smaller and
  // taller. Built with the seed's noise only, so the rest of the canyon is unchanged by it.
  let farVerts = 0;
  if (Q.get('far') !== '0') {
    const N = 257, E = 9000, C = frameAt(sShip).P;
    const gx = new Float32Array(N);
    for (let i = 0; i < N; i++) { const u = (i / (N - 1)) * 2 - 1; gx[i] = E * Math.sign(u) * Math.pow(Math.abs(u), 1.5); }
    const fp = new Float32Array(N * N * 3), fvoid = new Uint8Array(N * N);
    // where the canyon mesh's rim and plateau edge actually are, per station and side (the
    // inside of a bend is squeezed, so this can't be worked out from the profile alone)
    let jL = -1, jR = -1;
    for (let j = 0; j < V; j++) if (regJ[j] === 3) { if (j < V / 2) jL = j; else if (jR < 0) jR = j; }
    const latOf = (i, j) => { const o = (i * V + j) * 3, { P, R } = frames[i]; return (pos[o] - P.x) * R.x + (pos[o + 2] - P.z) * R.z; };
    const rimL = new Float32Array(S), rimR = new Float32Array(S), endL = new Float32Array(S), endR = new Float32Array(S);
    for (let i = 0; i < S; i++) { rimL[i] = -latOf(i, jL); rimR[i] = latOf(i, jR); endL[i] = -latOf(i, 0); endR[i] = latOf(i, V - 1); }
    const pathXZ = pts.map((q) => [q.x, q.z]), segLen = L / (pathXZ.length - 1);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const X = C.x + gx[i], Z = C.z + gx[j], v = j * N + i;
      let d2 = Infinity, sBest = 0;
      for (let k = 0; k < pathXZ.length - 1; k++) {   // nearest point on the canyon's centre line
        const [ax, az] = pathXZ[k], [bx, bz] = pathXZ[k + 1], ex = bx - ax, ez = bz - az;
        const t = Math.min(1, Math.max(0, ((X - ax) * ex + (Z - az) * ez) / (ex * ex + ez * ez)));
        const qx = ax + ex * t - X, qz = az + ez * t - Z, dd = qx * qx + qz * qz;
        if (dd < d2) { d2 = dd; sBest = (k + t) * segLen; }
      }
      const fi = Math.min(S - 1, Math.max(0, Math.round(sBest / STEP))), { P, T, R } = frames[fi];
      const lat = (X - P.x) * R.x + (Z - P.z) * R.z, along = (X - P.x) * T.x + (Z - P.z) * T.z;
      const beyond = (fi === 0 && along < -1) || (fi === S - 1 && along > 1);   // past an end of the canyon
      const side = lat < 0 ? 0 : 1, a = Math.abs(lat);
      const rim = side ? rimR[fi] : rimL[fi], pend = side ? endR[fi] : endL[fi];
      // (the last stretch at each end stays covered, so a grid cell can't leave a gap past the end)
      if (!beyond && a < rim + 4 && sBest > 80 && sBest < L - 80) fvoid[v] = 1;
      // distance out from the canyon's plateau edge (beyond an end: from the end itself)
      const e = beyond ? Math.sqrt(d2) - 10 : a - pend;
      // under the canyon's plateau: just below its surface (hidden); then out to the open land
      const under = RIM + 0.8 + 7 * fbm3(X * 0.006, 7, Z * 0.006, 4) - 4 + 3.5 * smooth(-40, 0, e);
      let h = RIM - 2 + 8 * fbm3(X * 0.0015, 21, Z * 0.0015, 3);
      const far = smooth(250, 900, e);
      if (far > 0) {
        const m = fbm3(X * 0.00042, 31, Z * 0.00042, 4) + 0.06 * fbm3(X * 0.004, 33, Z * 0.004, 2);
        const tall = 0.75 + 0.5 * (0.5 + fbm3(X * 0.0002, 35, Z * 0.0002, 2));
        h += far * tall * (110 * smooth(0.08, 0.1, m) + 70 * smooth(0.21, 0.23, m));          // mesas, two tiers
        const b = fbm3(X * 0.0019, 41, Z * 0.0019, 3);
        h += far * tall * 150 * smooth(0.28, 0.3, b) * smooth(-0.05, 0.05, -m);               // buttes, out on the flats
      }
      h = e < 0 ? under : under + (h - under) * smooth(0, 200, e);
      fp[v * 3] = X; fp[v * 3 + 1] = h; fp[v * 3 + 2] = Z;
    }
    const fidx = [];
    for (let j = 0; j < N - 1; j++) for (let i = 0; i < N - 1; i++) {
      const a = j * N + i, b = a + 1, c = a + N, dd = c + 1;
      if (fvoid[a] || fvoid[b] || fvoid[c] || fvoid[dd]) continue;   // over the canyon itself
      fidx.push(a, c, b, b, c, dd);
    }
    const fg = new THREE.BufferGeometry();
    fg.setAttribute('position', new THREE.BufferAttribute(fp, 3));
    fg.setIndex(fidx);
    fg.computeVertexNormals();
    // colours: sand and scrub on the flats, red and orange beds on the cliffs, pale cap rock on top
    const fn = fg.attributes.normal.array, fc = new Float32Array(N * N * 3), tc = new THREE.Color();
    const lin = (hex) => new THREE.Color().setStyle(hex, THREE.SRGBColorSpace);
    const SAND = lin('#c99a72'), SCRUB = lin('#9c8a66'), CAP = lin('#d9c3a0');
    const BANDS = ['#9a4a2c', '#b5603a', '#8c3f27', '#c27a48', '#d6aa7c'].map(lin);
    for (let v = 0; v < N * N; v++) {
      const X = fp[v * 3], Y = fp[v * 3 + 1], Z = fp[v * 3 + 2], ny = fn[v * 3 + 1];
      const steep = 1 - smooth(0.55, 0.85, ny);
      const rise = Y - RIM;
      tc.copy(SAND).lerp(SCRUB, smooth(0.0, 0.3, fbm3(X * 0.004, 51, Z * 0.004, 2)) * 0.6);
      if (rise > 40) tc.lerp(CAP, smooth(40, 70, rise) * (1 - steep));
      const bi = Math.min(BANDS.length - 1, Math.max(0, Math.floor((rise + 6 * fbm3(X * 0.01, 53, Z * 0.01, 1)) / 34)));
      tc.lerp(BANDS[bi], steep);
      tc.multiplyScalar(0.88 + 0.24 * (0.5 + fbm3(X * 0.02, 55, Z * 0.02, 2)));
      fc[v * 3] = tc.r; fc[v * 3 + 1] = tc.g; fc[v * 3 + 2] = tc.b;
    }
    fg.setAttribute('color', new THREE.BufferAttribute(fc, 3));
    fg.setAttribute('aSurf', new THREE.BufferAttribute(new Float32Array(N * N * 2), 2));
    const fm = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, metalness: 0 });
    fm.userData.bounce = { value: new THREE.Color(0, 0, 0) };
    fm.onBeforeCompile = (sh) => patchCommon(fm, sh);
    const farMesh = new THREE.Mesh(fg, fm);
    farMesh.receiveShadow = true;
    scene.add(farMesh);
    farVerts = N * N;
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
  let freeS = sShip;   // the stretch searched follows the ship
  function isFree(p) {
    const i0 = Math.max(0, Math.floor((freeS - 400) / STEP)), i1 = Math.min(S - 1, Math.ceil((freeS + 400) / STEP));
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
  // for test scripts: a camera spot across the canyon from an alcove or rockfall, looking at it
  function featureView(kind, k) {
    const list = (kind === 'alcove' ? ALCOVES : ROCKFALLS).filter((f) => f.s > sShip - 100 && f.s < sShip + 380);
    const f = list[k]; if (!f) return null;
    const { P, R } = frameAt(f.s), h = kind === 'alcove' ? f.base + f.h * 0.4 : (f.top + f.bot) / 2;
    const tgt = P.clone().addScaledVector(R, f.side * wallX(sideParams(f.s, f.side), h)); tgt.y = P.y + h;
    const cam = P.clone().addScaledVector(R, -f.side * 8); cam.y = P.y + Math.min(h, 30);
    return [cam.toArray(), tgt.toArray(), list.length];
  }

  // ---------------------------------------------- flying: put the ship (and what follows it) at s
  // blend 0..1 eases from the opening shot's pose into the flying one
  const shipRest = ship.quaternion.clone(), shipRestP = ship.position.clone(), poser = new THREE.Object3D();
  fly.pose(fly.s0, 0, poser);
  const restDQ = shipRest.clone().multiply(poser.quaternion.clone().invert()), restDP = shipRestP.clone().sub(poser.position);
  const qI = new THREE.Quaternion(), qT = new THREE.Quaternion();
  const casters = [];
  ship.traverse((o) => { if (o.isMesh && o.castShadow) casters.push(o); });
  function flyAt(s, t, blend) {
    fly.pose(s, t, ship);
    if (blend < 1) {
      ship.position.addScaledVector(restDP, 1 - blend);
      ship.quaternion.premultiply(qT.slerpQuaternions(qI, restDQ, 1 - blend));
    }
    ship.updateMatrixWorld(true);
    shipInv.value.copy(ship.matrixWorld).invert();
    const lat = fly.at(fly.LAT, s), g = groundAt(s, lat);
    shipDecal.position.set(ship.position.x, g + 0.35, ship.position.z);
    shipDecal.rotation.z = -fly.at(fly.HD, s);
    shipDecal.material.opacity = 0.14 * Math.max(0, 1 - (ship.position.y - g - HOVER) / 5);
    for (const u of trails) u(s);
    vanish.copy(frameAt(Math.min(L, s + 220)).P); vanish.y = 25;
    freeS = s;
  }
  const shipCast = (on) => { for (const m of casters) m.castShadow = on; };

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

  // ---------------------------------------------- split the canyon into 100 m pieces
  // Same vertex data (shared, uploaded once), each piece drawing its own rows of triangles, so
  // pieces out of view, or outside the tight shadow map, are skipped.
  {
    scene.remove(canyon);
    const CH = 50, tri = (V - 1) * 6;
    for (let r0 = 0; r0 < S - 1; r0 += CH) {
      const r1 = Math.min(S - 1, r0 + CH), g = new THREE.BufferGeometry();
      for (const [k, a] of Object.entries(canyonGeo.attributes)) g.setAttribute(k, a);
      g.setIndex(canyonGeo.index);
      g.setDrawRange(r0 * tri, (r1 - r0) * tri);
      const box = new THREE.Box3(), v = new THREE.Vector3();
      for (let i = r0 * V; i < (r1 + 1) * V; i++) box.expandByPoint(v.fromArray(pos, i * 3));
      g.boundingBox = box; g.boundingSphere = box.getBoundingSphere(new THREE.Sphere());
      const m = new THREE.Mesh(g, rockMat);
      m.castShadow = m.receiveShadow = true;
      scene.add(m);
    }
  }

  // ---------------------------------------------- post-processing
  const composer = new EffectComposer(renderer);
  // the atmosphere pass needs the scene's depth: both of the composer's buffers carry one
  for (const rt of [composer.renderTarget1, composer.renderTarget2]) rt.depthTexture = new THREE.DepthTexture(rt.width, rt.height);
  composer.addPass(new RenderPass(scene, camera));
  const atmos = new AtmospherePass(camera, sun, sunDir);
  composer.addPass(atmos);
  const taa = TAA ? new TAAPass(camera, atmos) : null;
  if (taa) taa.ship = ship;
  if (taa) composer.addPass(taa);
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
  // lens and film, on the finished (display) colours: a gentle grade (cool shadows, warm
  // highlights, a little more contrast), darker corners as with a real lens, and fine grain.
  // The grain is fixed per pixel, so refining the still picture doesn't average it away.
  const lens = new ShaderPass({
    uniforms: { uHeat0: { value: new THREE.Vector4() }, uHeat1: { value: new THREE.Vector4() }, uHeatR: { value: 0 },
      tDiffuse: { value: null }, uVig: { value: num('vignette', 0.32) }, uGrain: { value: num('grain', 0.035) }, uGrade: { value: num('grade', 1) }, uAspect: { value: 1 } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `uniform sampler2D tDiffuse; uniform float uVig, uGrain, uGrade, uAspect, uHeatR; uniform vec4 uHeat0, uHeat1; varying vec2 vUv;
      // heat shimmer: hot exhaust bends light, so the picture ripples in a band behind each engine
      vec2 heat(vec4 seg){
        vec2 a = seg.xy, b = seg.zw, ab = b - a, asp = vec2(uAspect, 1.0);
        float t = clamp(dot((vUv - a) * asp, ab * asp) / max(dot(ab * asp, ab * asp), 1e-8), 0.0, 1.0);
        float d = length((vUv - a - ab * t) * asp);
        float w = smoothstep(uHeatR * (1.0 + 1.5 * t), 0.0, d) * smoothstep(0.0, 0.15, t) * (1.0 - t * 0.6);
        vec2 p = vUv * vec2(uAspect, 1.0) / max(uHeatR, 1e-4);
        return w * uHeatR * 0.09 * vec2(sin(p.y * 9.0 + sin(p.x * 5.0) * 2.0), cos(p.x * 8.0 + sin(p.y * 6.0) * 2.0));
      }
      float h12(vec2 p){ vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
      void main(){
        vec2 uv = vUv;
        if (uHeatR > 0.0) uv += heat(uHeat0) + heat(uHeat1);
        vec3 c = texture2D(tDiffuse, uv).rgb;
        float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
        // grade
        vec3 g = c + uGrade * ((1.0 - l) * (1.0 - l) * vec3(-0.018, 0.0, 0.024) + l * l * vec3(0.022, 0.008, -0.02));
        g = mix(vec3(l), g, 1.0 + ${TONE === 'aces' ? 0.04 : 0.16} * uGrade);      // a touch more saturation (AgX is muted)
        g = mix(g, g * g * (3.0 - 2.0 * g), ${TONE === 'aces' ? 0.12 : 0.25} * uGrade);                      // soft S-curve
        // vignette (natural lens falloff toward the corners)
        vec2 d = (vUv - 0.5) * vec2(uAspect, 1.0);
        float r2 = dot(d, d) / dot(vec2(uAspect, 1.0) * 0.5, vec2(uAspect, 1.0) * 0.5);
        g *= 1.0 - uVig * smoothstep(0.15, 1.0, r2);
        // film grain, strongest in the mid-tones
        float n = h12(gl_FragCoord.xy) + h12(gl_FragCoord.xy + 71.3) - 1.0;
        g += uGrain * n * (0.3 + 0.7 * 4.0 * l * (1.0 - l));
        gl_FragColor = vec4(clamp(g, 0.0, 1.0), 1.0);
      }`,
  });
  composer.addPass(lens);

  const sunU = new THREE.Vector3().crossVectors(sunDir, UP).normalize(), sunV = new THREE.Vector3().crossVectors(sunU, sunDir);
  return { seed: SEED, scene, camera, ship, taa, taaFrame: 0, nearSun, nearBase: new THREE.Vector3(), nearKey: '', sunDir, composer, atmos, lens, bloom, blur, vanish, sun, sunBase: sun.position.clone(), sunU, sunV, envRT, pivot, roll0, roll: roll0, touched: false, isFree, featureView, fly, flyAt, shipCast, info: { sShip, turnSign, verts: S * V, farVerts, bakeMs, plants: plantCount } };
}

// ================================================================ layout, render, camera controls, regenerate
const BLUR = num('blur', 0.045);
const DAMP = 0.12;                  // OrbitControls easing per 1/60 s
let world = null, controls = null, currentSeed = null, busy = false;
let moving = false, rafId = 0, still = 0, renders = 0, coastUntil = 0, lastT = 0;
const tmpA = new THREE.Vector3(), tmpB = new THREE.Vector3();
const hint = document.getElementById('hint');
const resetBtn = document.getElementById('resetview');

function aimBlur() {
  // the speed blur radiates from the track's vanishing point and fades out when looking away from it
  const { camera, blur, vanish } = world;
  const facing = camera.getWorldDirection(tmpB).dot(tmpA.copy(vanish).sub(camera.position).normalize());
  const vp = tmpA.copy(vanish).project(camera);
  blur.uniforms.center.value.set(vp.x * 0.5 + 0.5, vp.y * 0.5 + 0.5);
  blur.uniforms.strength.value = BLUR * smooth(0.6, 0.95, facing);
  // heat shimmer: where the two exhausts are on screen
  const { ship, lens } = world, u = lens.uniforms;
  let r = 0;
  [u.uHeat0, u.uHeat1].forEach((h, i) => {
    const sx = i ? 1.75 : -1.75;
    const a = ship.localToWorld(tmpA.set(sx, -0.08, 2.75)), dist = a.distanceTo(camera.position);
    a.project(camera);
    const b = ship.localToWorld(tmpB.set(sx, -0.08, 6.5)).project(camera);
    h.value.set(a.x * 0.5 + 0.5, a.y * 0.5 + 0.5, b.x * 0.5 + 0.5, b.y * 0.5 + 0.5);
    if (a.z < 1 && dist > 0.5) r = Math.max(r, 0.5 / (2 * dist * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2)));
  });
  u.uHeatR.value = HEAT ? r : 0;
}
const HEAT = num('heat', 1) > 0;

// The resolution stays the same throughout: changing it mid-drag means rebuilding every
// screen-sized buffer, which is a visible hitch on phones.
function renderWorld() {
  const { camera, composer } = world;
  accRestore();
  camera.updateMatrixWorld();
  placeNearShadow(false);
  aimBlur();
  world.atmos.material.uniforms.uFrame.value = 0;
  const { taa } = world;
  if (taa) {   // moving: shift this frame by a fraction of a pixel, for the smoothing pass
    taa.enabled = true;
    taa.projUnjit.copy(camera.projectionMatrix);
    const k = (world.taaFrame++ % 8) + 1, e = camera.projectionMatrix.elements;
    e[8] += (2 * (halton(k, 2) - 0.5)) / acc.a.width;
    e[9] += (2 * (halton(k, 3) - 0.5)) / acc.a.height;
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    acc.jittered = true;
  }
  // while flying, the ship's shadow comes from the tight map only (redrawn every frame): a
  // redraw of the wide map then leaves the ship out, or its shadow would stay behind
  const noShip = flight.on && world.sun.shadow.needsUpdate;
  if (noShip) world.shipCast(false);
  composer.render();
  if (noShip) world.shipCast(true);
  renders++;
  acc.k = ACC_N > 0 ? 0 : -1;               // this view can now be refined
  window.__settled = ACC_N === 0;
}

// ---------------------------------------------------------------- refine the picture when still
// Once the camera stops, ACC_N more frames are drawn and averaged, one per screen refresh. Each is
// shifted by a fraction of a pixel (smooth edges) and lit from a slightly different point on the
// sun's disc (soft shadow edges), so the picture sharpens and softens over about half a second.
// Moving the camera drops back to single frames straight away.
const ACC_N = Math.max(0, Math.round(num('accum', 32)));
const PENUMBRA = THREE.MathUtils.degToRad(num('penumbra', 0.5));   // sun disc radius for soft shadows
// depth of field: each refining frame also looks through a different point of a lens this many
// metres across, aimed so the ship (or, with it off screen, the orbit pivot) stays sharp
const APERTURE = Math.max(0, num('dof', 0.05));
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
  k: -1, jittered: false, sunMoved: false, lensFrom: new THREE.Vector3(),
};
acc.quad = new FullScreenQuad(acc.blend);

function focusDistance(camera) {
  // the ship if it's on screen, otherwise the orbit pivot; measured along the view direction
  const p = tmpA.copy(world.ship.position).applyMatrix4(camera.matrixWorldInverse);
  let d = -p.z;
  const sp = tmpB.copy(world.ship.position).project(camera);
  if (!(d > 0.5 && Math.abs(sp.x) < 1 && Math.abs(sp.y) < 1)) d = -tmpA.copy(controls.target).applyMatrix4(camera.matrixWorldInverse).z;
  return Math.max(2, d);
}
function markShadows(far, near) {   // redraw these shadow maps on the next frame
  if (far) world.sun.shadow.needsUpdate = true;
  if (near && world.nearSun) world.nearSun.shadow.needsUpdate = true;
  renderer.shadowMap.needsUpdate = true;
}
function placeNearShadow(force) {
  // centre the sharp shadow map a little ahead of the camera, snapped to its own texel grid (so
  // shadow edges don't crawl as it moves), and redraw it once the camera has moved a few metres
  const { nearSun: ns, camera, sunDir, sunU, sunV } = world;
  if (!ns) return;
  const c = camera.getWorldDirection(tmpA).multiplyScalar(NEAR_R * 0.6).add(camera.position);
  const texel = (2 * NEAR_R) / ns.shadow.mapSize.x, step = texel * 64;
  const u = Math.round(c.dot(sunU) / step) * step, v = Math.round(c.dot(sunV) / step) * step, w = c.dot(sunDir);
  const key = u + ',' + v;
  if (!force && key === world.nearKey) return;
  world.nearKey = key;
  tmpB.copy(sunU).multiplyScalar(u).addScaledVector(sunV, v).addScaledVector(sunDir, w);   // snapped centre
  ns.target.position.copy(tmpB); ns.target.updateMatrixWorld();
  world.nearBase.copy(tmpB).addScaledVector(sunDir, 600);
  ns.position.copy(world.nearBase);
  markShadows(false, true);
}
function accRestore() {   // undo the sub-pixel shift and the moved sun
  if (!world) return;
  if (acc.jittered) { world.camera.updateProjectionMatrix(); acc.jittered = false; }
  if (acc.sunMoved) {
    world.sun.position.copy(world.sunBase);
    if (world.nearSun) world.nearSun.position.copy(world.nearBase);
    markShadows(true, true); acc.sunMoved = false;
  }
  world.composer.renderToScreen = true;
}

function accFrame() {
  const { camera, composer, sun, sunBase, sunU, sunV } = world;
  const k = acc.k, last = k === ACC_N - 1;
  camera.updateMatrixWorld();
  camera.updateProjectionMatrix();
  if (k > 0) {   // frame 0 is the plain frame already on screen, so refining starts without a jump
    const e = camera.projectionMatrix.elements;
    e[8] += (2 * (halton(k, 2) - 0.5)) / acc.a.width;
    e[9] += (2 * (halton(k, 3) - 0.5)) / acc.a.height;
  }
  let lensMoved = false;
  if (APERTURE > 0 && k > 0) {
    // a point on the lens (golden-angle spiral fills the disc evenly), and a shear that keeps the
    // focus plane where it was: everything nearer or farther blurs, more the further from it
    const f = focusDistance(camera), a = k * 2.399963, r = 0.5 * APERTURE * Math.sqrt((k + 0.5) / ACC_N);
    const dx = Math.cos(a) * r, dy = Math.sin(a) * r, me = camera.matrixWorld.elements, e = camera.projectionMatrix.elements;
    acc.lensFrom.copy(camera.position);
    camera.position.x += me[0] * dx + me[4] * dy; camera.position.y += me[1] * dx + me[5] * dy; camera.position.z += me[2] * dx + me[6] * dy;
    camera.updateMatrixWorld();
    e[8] -= e[0] * dx / f; e[9] -= e[5] * dy / f;
    lensMoved = true;
  }
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  acc.jittered = true;
  // the last frame goes back to the sun's centre, so the shadow map is right for the next move
  if (PENUMBRA > 0 && k > 0 && !last) {
    const a = halton(k, 5) * Math.PI * 2, r = Math.sqrt(halton(k, 7)) * Math.tan(PENUMBRA);
    const D = sunBase.distanceTo(sun.target.position), ox = Math.cos(a) * r, oy = Math.sin(a) * r;
    sun.position.copy(sunBase).addScaledVector(sunU, ox * D).addScaledVector(sunV, oy * D);
    if (world.nearSun) world.nearSun.position.copy(world.nearBase).addScaledVector(sunU, ox * 600).addScaledVector(sunV, oy * 600);
    markShadows(true, true); acc.sunMoved = true;
  } else if (acc.sunMoved) {
    sun.position.copy(sunBase);
    if (world.nearSun) world.nearSun.position.copy(world.nearBase);
    markShadows(true, true); acc.sunMoved = false;
  }
  aimBlur();
  if (world.taa) world.taa.enabled = false;   // refining averages frames itself
  world.atmos.material.uniforms.uFrame.value = k;   // light-shaft samples move each frame, so averaging smooths them
  composer.renderToScreen = false;
  composer.render();
  if (lensMoved) { camera.position.copy(acc.lensFrom); camera.updateMatrixWorld(); }
  const dst = k % 2 ? acc.b : acc.a, prev = k % 2 ? acc.a : acc.b;
  const u = acc.blend.uniforms;
  u.tNew.value = composer.readBuffer.texture; u.tAcc.value = prev.texture; u.w.value = 1 / (k + 1);
  acc.quad.material = acc.blend; renderer.setRenderTarget(dst); acc.quad.render(renderer);
  acc.show.uniforms.t.value = dst.texture;
  acc.quad.material = acc.show; renderer.setRenderTarget(null); acc.quad.render(renderer);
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
  world.lens.uniforms.uAspect.value = W / H;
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
  if (flight.on) stepFlight(dtMs / 1000);
  if (stepCamera(k) || flight.on) { still = 0; renderWorld(); if (rawMs) noteFrame(rawMs, now); } else still++;

  // keep going while a gesture is active or the camera is still easing to a stop; the 4 s cap
  // is a backstop so nothing can ever leave the page redrawing after the gesture has ended
  // (kick() rather than a fresh requestAnimationFrame: the controls' 'change' event may already
  // have queued the next frame, and two queued ticks would draw every frame twice)
  if (moving || flight.on || (still < 4 && performance.now() < coastUntil)) { kick(); return; }
  lastT = 0;
  if (acc.k >= 0) { accFrame(); if (acc.k >= 0) kick(); }   // settled: refine, one frame per refresh
}
const kick = () => { if (!rafId) rafId = requestAnimationFrame(tick); };

// ---------------------------------------------------------------- flying
// The Fly button sends the ship down the canyon along its racing line, looping back to the
// start at the end. Untouched, the camera chases it (easing in from wherever it was); once you
// drag, the camera keeps your angle and is carried along with the ship. Pause to stop and let
// the picture refine.
const flight = { on: false, started: false, s: 0, t: 0 };
const flyBtn = document.getElementById('fly');
const timerEl = document.querySelector('#timer .t'), speedEl = document.querySelector('#speed .v');
const camOff = new THREE.Vector3(), lookDir = new THREE.Vector3(), prevShip = new THREE.Vector3();
const goalC = new THREE.Vector3(), goalL = new THREE.Vector3();
function chaseFrom() {   // start easing the chase camera from wherever the camera is now
  const { camera, ship } = world;
  camOff.copy(camera.position).sub(ship.position);
  camera.getWorldDirection(lookDir);
}
function setFlying(on) {
  if (!world || !controls || busy || on === flight.on) return;
  flight.on = on;
  if (on) {
    if (!flight.started) { flight.started = true; flight.s = world.fly.s0; flight.t = 0; }
    chaseFrom();
    if (speedEl) speedEl.textContent = Math.round(world.fly.V * 3.6);
  } else {
    coastUntil = performance.now() + 4000;
  }
  markShadows(true, true);   // the wide map: without the ship while it flies, with it once stopped
  if (flyBtn) { flyBtn.setAttribute('aria-pressed', String(on)); flyBtn.firstChild.textContent = on ? 'Pause' : 'Fly'; }
  lastT = 0;
  renderWorld(); kick();
}
function stepFlight(dt) {
  const { fly, ship, camera } = world;
  flight.t += dt; flight.s += fly.V * dt;
  let cut = false;
  if (flight.s > fly.s1) { flight.s = fly.s0; flight.t = 0; cut = true; }   // back to the start
  prevShip.copy(ship.position);
  world.flyAt(flight.s, flight.t, smooth(0, 1.2, flight.t));
  const d = tmpA.copy(ship.position).sub(prevShip);
  if (world.touched) {   // your angle, carried along
    for (const v of [camera.position, controls.target, controls.cursor, world.lastTarget, world.lastCam]) v.add(d);
  } else {
    const roll = fly.chase(flight.s, goalC, goalL);
    const e = cut ? 1 : 1 - Math.exp(-dt * 2.5);
    goalL.sub(goalC).normalize();
    camOff.lerp(goalC.sub(ship.position), e);
    lookDir.lerp(goalL, e).normalize();
    camera.position.copy(ship.position).add(camOff);
    controls.target.copy(camera.position).addScaledVector(lookDir, camOff.length());
    controls.cursor.copy(controls.target);
    world.lastTarget.copy(controls.target); world.lastCam.copy(camera.position);
    world.roll += (roll - world.roll) * e;
  }
  markShadows(false, true);   // the tight map, for the ship's own shadow
  if (timerEl) {
    const t = flight.t, m = Math.floor(t / 60);
    timerEl.textContent = `${String(m).padStart(2, '0')}:${(t - m * 60).toFixed(3).padStart(6, '0')}`;
  }
}
flyBtn?.addEventListener('click', () => setFlying(!flight.on));

function attachControls() {
  const { camera, pivot } = world;
  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(pivot);
  controls.cursor.copy(pivot);          // panning stays within maxTargetRadius of the opening pivot:
  controls.maxTargetRadius = 150;       // far enough to rise over the rim and see the land beyond
  controls.enableDamping = true;
  controls.dampingFactor = DAMP;
  controls.rotateSpeed = 0.7;
  controls.zoomSpeed = 0.9;
  controls.panSpeed = 1;
  controls.minDistance = 3;
  controls.maxDistance = 70;
  controls.maxPolarAngle = Math.PI * 0.72;   // look up to about 40° above level (up at the rim, or into the sun)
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
  if (flight.on) {   // back to chasing the ship
    world.touched = false; chaseFrom();
    if (resetBtn) resetBtn.hidden = true;
    kick(); return;
  }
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
  const wasFlying = flight.on || Q.get('fly') === '1' && !world;
  if (flight.on) setFlying(false);
  flight.started = false;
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
  if (wasFlying) setFlying(true);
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
  if (e.key === 'f' || e.key === 'F' || (e.key === ' ' && e.target === document.body)) { e.preventDefault(); setFlying(!flight.on); }
});
// stop Safari turning a pinch on the canvas into a page zoom
for (const ev of ['gesturestart', 'gesturechange']) document.addEventListener(ev, (e) => e.preventDefault(), { passive: false });
addEventListener('hashchange', () => { const s = seedFromLocation(); if (s !== currentSeed) generate(s); });
let resizeTimer;
addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { if (!busy) layout(); }, 150); });

// read-only state for automated checks (tools/render.cjs and tests)
window.__canyonWorld = () => world;
window.__canyonDebug = () => world && controls && {
  cam: world.camera.position.toArray().map((v) => +v.toFixed(2)),
  target: controls.target.toArray().map((v) => +v.toFixed(2)),
  inside: world.isFree(world.camera.position), targetInside: world.isFree(controls.target),
  dpr: DPR, renders, refining: acc.k, settled: window.__settled, looping: rafId !== 0, panMode,
  flying: flight.on, flyS: +flight.s.toFixed(1), ship: world.ship.position.toArray().map((v) => +v.toFixed(2)),
};

// for test scripts: put the camera somewhere (offsets from the ship, in metres) and redraw
window.__canyonFeature = (kind, k) => {
  const v = world && world.featureView(kind, k); if (!v) return null;
  const sp = world.ship.position;
  return window.__canyonView(v[0].map((x, i) => x - sp.getComponent(i)), v[1].map((x, i) => x - sp.getComponent(i))) && v[2];
};
// fly for `seconds` in fixed steps of 1/60 s (so a slow test machine sees the same flight), then
// keep flying or pause
window.__canyonFly = (seconds, keep) => {
  if (!world || !controls) return false;
  setFlying(true);
  for (let i = 0, n = Math.round(seconds * 60); i < n; i++) { stepFlight(1 / 60); stepCamera(1); }
  renderWorld();
  if (!keep) setFlying(false);
  return { s: flight.s, t: flight.t };
};
window.__canyonView = (pos, target) => {
  if (!world || !controls) return false;
  const sp = world.ship.position;
  world.camera.position.set(sp.x + pos[0], sp.y + pos[1], sp.z + pos[2]);
  controls.target.set(sp.x + target[0], sp.y + target[1], sp.z + target[2]);
  controls.cursor.copy(controls.target);
  world.touched = true; world.roll = 0;
  world.lastTarget.copy(controls.target); world.lastCam.copy(world.camera.position);
  controls.update(); renderWorld(); kick();
  return true;
};

generate(seedFromLocation());

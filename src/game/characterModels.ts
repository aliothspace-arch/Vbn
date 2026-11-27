import * as THREE from 'three';
import { computeZeusChoreographyPhase } from './explosionMath';
import type { BirdType } from './types';

// =========================================================================
// UTILIDADES MATEMÁTICAS Y RUIDO PROCEDURAL DETERMINISTA
// =========================================================================
function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

function hash2(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function hash2b(x: number, y: number): number {
  const s = Math.sin(x * 269.5 + y * 183.3) * 43758.5453123;
  return s - Math.floor(s);
}

function valueNoise2D(x: number, y: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uy = fy * fy * (3.0 - 2.0 * fy);

  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);

  return lerp(lerp(a, b, ux), lerp(c, d, ux), uy);
}

function fbm2D(x: number, y: number, octaves: number): number {
  let sum = 0.0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0.0;
  for (let i = 0; i < octaves; i++) {
    sum += valueNoise2D(x * freq, y * freq) * amp;
    norm += amp;
    freq *= 2.03;
    amp *= 0.5;
  }
  return sum / norm;
}

function voronoi2D(x: number, y: number, periodX: number, periodY: number) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;

  let d1 = 8.0;
  let d2 = 8.0;
  let cellId = 0.0;
  let bestOx = 0.0;
  let bestOy = 0.0;

  for (let oy = -1; oy <= 1; oy++) {
    for (let ox = -1; ox <= 1; ox++) {
      let cx = ix + ox;
      let cy = iy + oy;
      if (periodX > 0) cx = ((cx % periodX) + periodX) % periodX;
      if (periodY > 0) cy = ((cy % periodY) + periodY) % periodY;

      const rx = ox + 0.14 + 0.72 * hash2(cx, cy) - fx;
      const ry = oy + 0.14 + 0.72 * hash2b(cx, cy) - fy;
      const dist = Math.hypot(rx, ry);

      if (dist < d1) {
        d2 = d1;
        d1 = dist;
        cellId = hash2(cx * 3.1 + 7.0, cy * 5.7 + 13.0);
        bestOx = rx;
        bestOy = ry;
      } else if (dist < d2) {
        d2 = dist;
      }
    }
  }
  return { d1, d2, edge: d2 - d1, id: cellId, ox: bestOx, oy: bestOy };
}

function heightCanvasToNormalTexture(
  heightCanvas: HTMLCanvasElement,
  strength: number,
  maxAniso: number,
): THREE.CanvasTexture {
  const W = heightCanvas.width;
  const H = heightCanvas.height;
  const hCtx = heightCanvas.getContext('2d')!;
  const hData = hCtx.getImageData(0, 0, W, H).data;

  const nCan = document.createElement('canvas');
  nCan.width = W;
  nCan.height = H;
  const nCtx = nCan.getContext('2d')!;
  const nImg = nCtx.createImageData(W, H);
  const out = nImg.data;

  function sampleH(px: number, py: number): number {
    const wx = ((px % W) + W) % W;
    const wy = clamp(py, 0, H - 1);
    return hData[(wy * W + wx) * 4] / 255.0;
  }

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const tl = sampleH(x - 1, y - 1);
      const t = sampleH(x, y - 1);
      const tr = sampleH(x + 1, y - 1);
      const l = sampleH(x - 1, y);
      const r = sampleH(x + 1, y);
      const bl = sampleH(x - 1, y + 1);
      const b = sampleH(x, y + 1);
      const br = sampleH(x + 1, y + 1);

      const dx = tr + 2.0 * r + br - (tl + 2.0 * l + bl);
      const dy = bl + 2.0 * b + br - (tl + 2.0 * t + tr);

      let nx = -dx * strength;
      let ny = dy * strength;
      let nz = 1.0;
      const invLen = 1.0 / Math.hypot(nx, ny, nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      const idx = (y * W + x) * 4;
      out[idx] = Math.round((nx * 0.5 + 0.5) * 255);
      out[idx + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      out[idx + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      out[idx + 3] = 255;
    }
  }
  nCtx.putImageData(nImg, 0, 0);

  const tex = new THREE.CanvasTexture(nCan);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.anisotropy = maxAniso;
  return tex;
}

// =========================================================================
// CACHES GLOBALES DE GEOMETRÍA, TEXTURAS Y MATERIALES PARA 60 FPS
// =========================================================================
const charGeoCache = new Map<string, THREE.BufferGeometry>();
const charMatCache = new Map<string, THREE.Material>();
const charTexCache = new Map<string, unknown>();

function getCharGeo(key: string, factory: () => THREE.BufferGeometry): THREE.BufferGeometry {
  let geo = charGeoCache.get(key);
  if (!geo) {
    geo = factory();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    geo.userData.sharedCached = true;
    charGeoCache.set(key, geo);
  }
  return geo;
}

function getCharTex<T>(key: string, factory: () => T): T {
  let entry = charTexCache.get(key) as T | undefined;
  if (!entry) {
    entry = factory();
    charTexCache.set(key, entry);
  }
  return entry;
}

function getCharMaterial<T extends THREE.Material>(
  key: string,
  shareAllMaterials: boolean,
  factory: () => T,
  preserveEmissive = false,
): T {
  let base = charMatCache.get(key) as T | undefined;
  if (!base) {
    base = factory();
    base.userData.sharedCached = true;
    if (preserveEmissive) base.userData.preserveEmissive = true;
    charMatCache.set(key, base);
  }
  if (shareAllMaterials) return base;
  const cloned = base.clone() as T;
  cloned.userData = preserveEmissive ? { preserveEmissive: true } : {};
  return cloned;
}

// =========================================================================
// TIPOS EXPORTADOS DE RIG Y ANIMACIÓN DE PERSONAJES
// =========================================================================
export interface HeroEyeRig {
  eyeRoot: THREE.Group;
  eyeballPivot: THREE.Group;
  upperLidPivot: THREE.Group;
  lowerLidPivot: THREE.Group;
}

export interface EyeAnimState {
  nextBlink: number;
  blinkProgress: number;
  nextLook: number;
  targetYaw: number;
  targetPitch: number;
  currYaw: number;
  currPitch: number;
}

export interface SpecterSpringState {
  pitch: number;
  pitchVel: number;
  roll: number;
  rollVel: number;
  armSpread: number;
  armSpreadVel: number;
  elbowFlex: number;
  elbowFlexVel: number;
  clawCurl: number;
  clawCurlVel: number;
  chainL: number;
  chainVelL: number;
  chainR: number;
  chainVelR: number;
  prevSpeed: number;
}

export interface SpecterShaderUniforms {
  uTime: { value: number };
  uFlight: { value: number };
  uCharge: { value: number };
  uBurst: { value: number };
}

export interface CharacterHeroRig {
  kind: BirdType;
  root: THREE.Group;
  leftEye: HeroEyeRig;
  rightEye: HeroEyeRig;
  brows: THREE.Group;
  leftArm: THREE.Group;
  rightArm: THREE.Group;
  lowerPivot?: THREE.Group;
  leftEar?: THREE.Group;
  rightEar?: THREE.Group;
  tailGroup?: THREE.Group;
  tatterRibbons?: THREE.Group[];
  wispOrbs?: THREE.Group[];
  wispOrbitGroup?: THREE.Group;
  claspGroup?: THREE.Group;
  auraMesh?: THREE.Mesh;
  auraShaderMat?: THREE.ShaderMaterial;
  hoodPivot?: THREE.Group;
  armElbowL?: THREE.Group;
  armElbowR?: THREE.Group;
  handPivotL?: THREE.Group;
  handPivotR?: THREE.Group;
  clawsL?: THREE.Group[];
  clawsR?: THREE.Group[];
  chainPivotL?: THREE.Group;
  chainPivotR?: THREE.Group;
  emberMawGroup?: THREE.Group;
  shroudMat?: THREE.MeshPhysicalMaterial;
  specterUniforms?: SpecterShaderUniforms;
  specterSpring?: SpecterSpringState;
  specLight?: THREE.PointLight;
  beardGroup?: THREE.Group;
  capeMesh?: THREE.Mesh;
  cloudGroup?: THREE.Group;
  cloudMat?: THREE.MeshPhysicalMaterial;
  boltLight?: THREE.PointLight;
  zeusBoltCoreMat?: THREE.MeshPhysicalMaterial;
  zeusArcMat?: THREE.MeshBasicMaterial;
  zeusOrbCoreMat?: THREE.MeshBasicMaterial;
  zeusOrbHaloMat?: THREE.MeshBasicMaterial;
  zeusEyeMat?: THREE.MeshPhysicalMaterial;
  zeusStormAuraMat?: THREE.ShaderMaterial;
  zeusStormAuraMesh?: THREE.Mesh;
  zeusCrownGroup?: THREE.Group;
  zeusBodyArcGroup?: THREE.Group;
}

interface TubeFrame {
  t: number;
  center: THREE.Vector3;
  tangent: THREE.Vector3;
  normal: THREE.Vector3;
  binormal: THREE.Vector3;
}

function computeTubeFrames(curve: THREE.Curve<THREE.Vector3>, tubularSegs: number): TubeFrame[] {
  const frames: TubeFrame[] = [];
  const upRef = new THREE.Vector3(0, 1, 0);
  const altRef = new THREE.Vector3(0, 0, 1);

  let prevN: THREE.Vector3 | null = null;
  for (let i = 0; i <= tubularSegs; i++) {
    const t = i / tubularSegs;
    const center = curve.getPoint(t);
    const tangent = curve.getTangent(t).normalize();

    let normal: THREE.Vector3;
    if (i === 0 || !prevN) {
      const ref = Math.abs(tangent.dot(upRef)) > 0.92 ? altRef : upRef;
      normal = new THREE.Vector3().crossVectors(ref, tangent).normalize();
    } else {
      normal = prevN.clone().addScaledVector(tangent, -prevN.dot(tangent));
      if (normal.lengthSq() < 1e-6) {
        const ref = Math.abs(tangent.dot(upRef)) > 0.92 ? altRef : upRef;
        normal = new THREE.Vector3().crossVectors(ref, tangent);
      }
      normal.normalize();
    }
    const binormal = new THREE.Vector3().crossVectors(tangent, normal).normalize();
    prevN = normal;
    frames.push({ t, center, tangent, normal, binormal });
  }
  return frames;
}

function buildSculptedTubeGeometry(
  curve: THREE.Curve<THREE.Vector3>,
  tubularSegs: number,
  radialSegs: number,
  sideSign: number,
  profileFn: (t: number, th: number, cT: number, sT: number, sideSign: number) => { nOff: number; bOff: number },
  capStart: boolean,
  capEnd: boolean,
): { geo: THREE.BufferGeometry; frames: TubeFrame[] } {
  const frames = computeTubeFrames(curve, tubularSegs);
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const stride = radialSegs + 1;

  for (let i = 0; i <= tubularSegs; i++) {
    const fr = frames[i];
    for (let j = 0; j <= radialSegs; j++) {
      const u = j / radialSegs;
      const th = u * Math.PI * 2.0;
      const cT = Math.cos(th);
      const sT = Math.sin(th);
      const prof = profileFn(fr.t, th, cT, sT, sideSign);

      const px = fr.center.x + fr.normal.x * prof.nOff + fr.binormal.x * prof.bOff;
      const py = fr.center.y + fr.normal.y * prof.nOff + fr.binormal.y * prof.bOff;
      const pz = fr.center.z + fr.normal.z * prof.nOff + fr.binormal.z * prof.bOff;
      positions.push(px, py, pz);
      uvs.push(u, fr.t);
    }
  }

  for (let i = 0; i < tubularSegs; i++) {
    const row0 = i * stride;
    const row1 = (i + 1) * stride;
    for (let j = 0; j < radialSegs; j++) {
      const a = row0 + j;
      const b = row0 + j + 1;
      const c = row1 + j;
      const d = row1 + j + 1;
      indices.push(a, b, c);
      indices.push(b, d, c);
    }
  }

  if (capStart) {
    const sIdx = positions.length / 3;
    const c0 = frames[0].center;
    positions.push(c0.x, c0.y, c0.z);
    uvs.push(0.5, 0.0);
    for (let j = 0; j < radialSegs; j++) {
      indices.push(sIdx, j + 1, j);
    }
  }

  if (capEnd) {
    const eIdx = positions.length / 3;
    const cE = frames[tubularSegs].center;
    positions.push(cE.x, cE.y, cE.z);
    uvs.push(0.5, 1.0);
    const lastRow = tubularSegs * stride;
    for (let j = 0; j < radialSegs; j++) {
      indices.push(eIdx, lastRow + j, lastRow + j + 1);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return { geo, frames };
}

function createFrontMappedEyeballGeometry(radius: number, segs: number): THREE.BufferGeometry {
  return getCharGeo(`eyeball-${radius.toFixed(4)}-${segs}`, () => {
    const geo = new THREE.SphereGeometry(radius, segs, segs);
    const pos = geo.attributes.position;
    const uv = geo.attributes.uv;
    const v3 = new THREE.Vector3();

    for (let i = 0; i < pos.count; i++) {
      v3.set(pos.getX(i), pos.getY(i), pos.getZ(i)).normalize();
      const ang = Math.acos(clamp(v3.z, -1.0, 1.0));
      const r2 = Math.hypot(v3.x, v3.y);
      const uvR = Math.min(0.492, (ang / (Math.PI * 0.6)) * 0.492);
      const u = r2 > 1e-5 ? 0.5 + (v3.x / r2) * uvR : 0.5;
      const v = r2 > 1e-5 ? 0.5 + (v3.y / r2) * uvR : 0.5;
      uv.setXY(i, u, v);
    }
    uv.needsUpdate = true;
    return geo;
  });
}

function createPhotorealEyeTexture(
  key: string,
  maxAniso: number,
  outerHex: number,
  midHex: number,
  innerHex: number,
  pupilShape: 'round' | 'slit',
  pupilRadius: number,
): THREE.CanvasTexture {
  return getCharTex(`eye-${key}`, () => {
    const S = 256;
    const can = document.createElement('canvas');
    can.width = S;
    can.height = S;
    const ctx = can.getContext('2d')!;
    const img = ctx.createImageData(S, S);

    const cSclera = new THREE.Color(0xf4f2ec);
    const cScleraEdge = new THREE.Color(0xd2cbc2);
    const cLimbal = new THREE.Color(0x101318);
    const cOuter = new THREE.Color(outerHex);
    const cMid = new THREE.Color(midHex);
    const cInner = new THREE.Color(innerHex);
    const col = new THREE.Color();

    const irisR = 0.345;
    for (let py = 0; py < S; py++) {
      const ny = (0.5 - py / (S - 1)) * 2.0;
      for (let px = 0; px < S; px++) {
        const nx = (px / (S - 1) - 0.5) * 2.0;
        const r = Math.hypot(nx, ny);
        const ang = Math.atan2(ny, nx);

        if (r > irisR + 0.025) {
          const sclShade = smoothstep(irisR + 0.02, 0.96, r);
          col.copy(cSclera).lerp(cScleraEdge, sclShade * 0.72);
        } else {
          const tIris = clamp(r / irisR, 0.0, 1.0);
          const f1 =
            Math.sin(
              ang * 38.0 +
                fbm2D(Math.cos(ang) * 4.0 + 5.0, Math.sin(ang) * 4.0 + 5.0, 2) * 5.0,
            ) *
              0.5 +
            0.5;
          const f2 = fbm2D(nx * 14.0 + 10.0, ny * 14.0 + 10.0, 3);
          const fibers = f1 * 0.58 + f2 * 0.42;

          col
            .copy(cInner)
            .lerp(cMid, smoothstep(0.18, 0.62, tIris))
            .lerp(cOuter, smoothstep(0.56, 0.92, tIris));
          col.multiplyScalar(lerp(0.76, 1.24, fibers));

          const limbal = smoothstep(irisR - 0.055, irisR + 0.006, r);
          col.lerp(cLimbal, limbal * 0.88);
          const scleraBlend = smoothstep(irisR - 0.005, irisR + 0.024, r);
          col.lerp(cSclera, scleraBlend);

          let pDist: number;
          if (pupilShape === 'slit') {
            const sx = nx / (pupilRadius * 0.44);
            const sy = ny / (pupilRadius * 1.48);
            pDist = Math.hypot(sx, sy);
          } else {
            pDist = r / pupilRadius;
          }
          const isPupil = 1.0 - smoothstep(0.88, 1.04, pDist);
          col.lerp(new THREE.Color(0x040507), isPupil);

          const topShadow = smoothstep(0.18, 0.56, ny);
          col.multiplyScalar(lerp(1.0, 0.62, topShadow));
        }

        const gl1 = 1.0 - smoothstep(0.03, 0.068, Math.hypot(nx - 0.11, ny - 0.12));
        const gl2 = 1.0 - smoothstep(0.014, 0.034, Math.hypot(nx + 0.13, ny + 0.09));
        col.lerp(new THREE.Color(1, 1, 1), clamp(gl1 * 0.92 + gl2 * 0.48, 0, 1));

        const idx = (py * S + px) * 4;
        img.data[idx] = Math.round(clamp(col.r, 0, 1) * 255);
        img.data[idx + 1] = Math.round(clamp(col.g, 0, 1) * 255);
        img.data[idx + 2] = Math.round(clamp(col.b, 0, 1) * 255);
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    const tex = new THREE.CanvasTexture(can);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = maxAniso;
    return tex;
  });
}

function getIvoryToothTextureSet(maxAniso: number) {
  return getCharTex('tooth-tex', () => {
    const W = 128;
    const H = 256;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    aCan.width = hCan.width = W;
    aCan.height = hCan.height = H;
    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const aImg = aCtx.createImageData(W, H);
    const hImg = hCtx.createImageData(W, H);

    const cRoot = new THREE.Color(0xcab68b);
    const cBody = new THREE.Color(0xf3ecdc);
    const cTip = new THREE.Color(0xffffff);
    const c = new THREE.Color();

    for (let py = 0; py < H; py++) {
      const v = 1.0 - py / (H - 1);
      for (let px = 0; px < W; px++) {
        const u = px / (W - 1);
        const flute = Math.sin(u * Math.PI * 26.0) * 0.5 + 0.5;
        const grain = fbm2D(u * 14.0, v * 12.0, 2);
        c.copy(cRoot)
          .lerp(cBody, smoothstep(0.05, 0.45, v))
          .lerp(cTip, smoothstep(0.65, 0.98, v) * 0.6);
        c.multiplyScalar(lerp(0.92, 1.04, flute * 0.45 + grain * 0.55));

        const idx = (py * W + px) * 4;
        aImg.data[idx] = Math.round(clamp(c.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(c.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(c.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        const hb = Math.round(clamp(flute * 0.55 + grain * 0.45, 0, 1) * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 0.9, maxAniso);
    return { map, normalMap };
  });
}

function getKeratinClawTextureSet(maxAniso: number) {
  return getCharTex('claw-tex', () => {
    const W = 128;
    const H = 256;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    aCan.width = hCan.width = W;
    aCan.height = hCan.height = H;
    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const aImg = aCtx.createImageData(W, H);
    const hImg = hCtx.createImageData(W, H);

    const cBase = new THREE.Color(0x524739);
    const cMid = new THREE.Color(0x2d2823);
    const cTip = new THREE.Color(0x141312);
    const c = new THREE.Color();

    for (let py = 0; py < H; py++) {
      const v = 1.0 - py / (H - 1);
      for (let px = 0; px < W; px++) {
        const u = px / (W - 1);
        const ridge = Math.sin(u * Math.PI * 22.0) * 0.5 + 0.5;
        const growthRing = Math.sin(v * Math.PI * 18.0) * 0.5 + 0.5;
        c.copy(cBase)
          .lerp(cMid, smoothstep(0.1, 0.65, v))
          .lerp(cTip, smoothstep(0.65, 0.98, v));
        c.multiplyScalar(lerp(0.84, 1.16, ridge * 0.65 + growthRing * 0.35));

        const idx = (py * W + px) * 4;
        aImg.data[idx] = Math.round(clamp(c.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(c.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(c.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        const hb = Math.round(clamp(ridge * 0.62 + growthRing * 0.38, 0, 1) * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 1.35, maxAniso);
    return { map, normalMap };
  });
}

function createCurvedClawMesh(
  length: number,
  baseR: number,
  curveDrop: number,
  mat: THREE.Material,
): THREE.Mesh {
  const key = `claw-${length.toFixed(3)}-${baseR.toFixed(3)}-${curveDrop.toFixed(3)}`;
  const geo = getCharGeo(key, () => {
    const curve = new THREE.QuadraticBezierCurve3(
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, curveDrop * 0.15, length * 0.55),
      new THREE.Vector3(0, -curveDrop, length),
    );
    return buildSculptedTubeGeometry(
      curve,
      8,
      8,
      1,
      (t, _th, cT, sT) => {
        const r = lerp(baseR, 0.002, Math.pow(t, 0.85));
        return { nOff: r * 0.78 * cT, bOff: r * 1.18 * sT };
      },
      false,
      true,
    ).geo;
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  return mesh;
}

function createCurvedToothMesh(
  length: number,
  baseR: number,
  curveZ: number,
  mat: THREE.Material,
): THREE.Mesh {
  const key = `tooth-${length.toFixed(3)}-${baseR.toFixed(3)}-${curveZ.toFixed(3)}`;
  const geo = getCharGeo(key, () => {
    const curve = new THREE.QuadraticBezierCurve3(
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(0, length * 0.55, curveZ * 0.45),
      new THREE.Vector3(0, length, curveZ),
    );
    return buildSculptedTubeGeometry(
      curve,
      8,
      8,
      1,
      (t, _th, cT, sT) => {
        const r = lerp(baseR, 0.003, Math.pow(t, 0.82));
        return { nOff: r * cT, bOff: r * sT };
      },
      false,
      true,
    ).geo;
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  return mesh;
}

// =========================================================================
// PERSONAJE 1: COCODRILO AAA — "COLMILLO ACORAZADO" (reemplaza 'red')
// =========================================================================
const COL_CROC_DARK = new THREE.Color(0x1f361e);
const COL_CROC_MID = new THREE.Color(0x3a6131);
const COL_CROC_LIGHT = new THREE.Color(0x638547);
const COL_CROC_BELLY = new THREE.Color(0xd7d1b6);
const COL_CROC_CREV = new THREE.Color(0x142213);

function deformCrocBodyPoint(u: THREE.Vector3, out: THREE.Vector3): THREE.Vector3 {
  const x = u.x;
  const y = u.y;
  const z = u.z;
  let rx = 1.05;
  let ry = 0.99;
  let rz = 1.03;

  const belly = smoothstep(0.15, -0.75, y);
  rx += belly * 0.07;
  rz += belly * 0.05;

  const browRidge =
    (1.0 - smoothstep(0.05, 0.24, Math.hypot(Math.abs(x) - 0.34, y - 0.34))) *
    smoothstep(0.55, 0.94, z);
  rz += browRidge * 0.08;
  ry += browRidge * 0.05;

  const eyeDip =
    (1.0 - smoothstep(0.04, 0.2, Math.hypot(Math.abs(x) - 0.34, y - 0.16))) *
    smoothstep(0.62, 0.96, z);
  rz -= eyeDip * 0.075;

  ry -= smoothstep(-0.78, -1.0, y) * 0.06;
  out.set(x * rx, y * ry, z * rz);
  return out;
}

function getCrocSkinTextureSet(maxAniso: number) {
  return getCharTex('croc-skin-tex', () => {
    const W = 512;
    const H = 256;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    const rCan = document.createElement('canvas');
    aCan.width = hCan.width = rCan.width = W;
    aCan.height = hCan.height = rCan.height = H;

    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const rCtx = rCan.getContext('2d')!;
    const aImg = aCtx.createImageData(W, H);
    const hImg = hCtx.createImageData(W, H);
    const rImg = rCtx.createImageData(W, H);

    const dir = new THREE.Vector3();
    const col = new THREE.Color();

    for (let py = 0; py < H; py++) {
      const v = 1.0 - py / (H - 1);
      const phi = (1.0 - v) * Math.PI;
      const sinPhi = Math.sin(phi);
      const cosPhi = Math.cos(phi);

      for (let px = 0; px < W; px++) {
        const u = px / (W - 1);
        const theta = u * Math.PI * 2.0;
        dir.set(-Math.cos(theta) * sinPhi, cosPhi, Math.sin(theta) * sinPhi).normalize();

        const bellyZone =
          smoothstep(0.05, -0.35, dir.y) *
          smoothstep(0.18, 0.72, dir.z) *
          (1.0 - smoothstep(0.45, 0.78, Math.abs(dir.x)));

        const vor = voronoi2D(u * 26.0, v * 15.0, 26, 15);
        const scaleDome = smoothstep(0.02, 0.24, vor.edge);
        const keel = Math.exp(-Math.pow(vor.ox * 5.2, 2.0)) * scaleDome * 0.28;
        const micro = fbm2D(u * 64.0, v * 36.0, 2);
        const dorsalH = clamp(scaleDome * 0.72 + keel + micro * 0.12, 0.0, 1.0);

        const rowCoord = v * 16.0;
        const rowIdx = Math.floor(rowCoord);
        const colCoord = u * 20.0 + (rowIdx % 2) * 0.5;
        const fy = rowCoord - rowIdx;
        const fx = colCoord - Math.floor(colCoord);
        const edgeY = Math.min(fy, 1.0 - fy);
        const edgeX = Math.min(fx, 1.0 - fx);
        const scuteBevel = smoothstep(0.02, 0.14, edgeY) * smoothstep(0.02, 0.12, edgeX);
        const bellyH = clamp(scuteBevel * 0.8 + micro * 0.12, 0.0, 1.0);

        const hVal = lerp(dorsalH, bellyH, bellyZone);

        const band = Math.sin(dir.z * 9.0 + dir.y * 5.0) * 0.5 + 0.5;
        col
          .copy(COL_CROC_DARK)
          .lerp(COL_CROC_MID, clamp(vor.id * 0.55 + band * 0.45, 0, 1))
          .lerp(COL_CROC_LIGHT, smoothstep(0.55, 0.98, dorsalH) * 0.65);
        col.lerp(COL_CROC_CREV, (1.0 - scaleDome) * 0.82);

        const bCol = COL_CROC_BELLY.clone().multiplyScalar(lerp(0.62, 1.04, scuteBevel));
        col.lerp(bCol, bellyZone);

        const roughVal = lerp(
          lerp(0.76, 0.28, scaleDome),
          lerp(0.72, 0.34, scuteBevel),
          bellyZone,
        );

        const idx = (py * W + px) * 4;
        aImg.data[idx] = Math.round(clamp(col.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(col.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(col.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        const hb = Math.round(hVal * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;

        const rb = Math.round(clamp(roughVal, 0.22, 0.88) * 255);
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const roughnessMap = new THREE.CanvasTexture(rCan);
    roughnessMap.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 2.35, maxAniso);
    return { map, normalMap, roughnessMap };
  });
}

function getCrocSnoutTextureSet(maxAniso: number) {
  return getCharTex('croc-snout-tex', () => {
    const S = 512;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    const rCan = document.createElement('canvas');
    aCan.width = hCan.width = rCan.width = S;
    aCan.height = hCan.height = rCan.height = S;

    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const rCtx = rCan.getContext('2d')!;
    const aImg = aCtx.createImageData(S, S);
    const hImg = hCtx.createImageData(S, S);
    const rImg = rCtx.createImageData(S, S);

    const col = new THREE.Color();
    const colTipKer = new THREE.Color(0x7c8044);

    for (let py = 0; py < S; py++) {
      const v = 1.0 - py / (S - 1);
      for (let px = 0; px < S; px++) {
        const u = px / (S - 1);
        const vor = voronoi2D(u * 18.0, v * 18.0, 18, 18);
        const dome = smoothstep(0.02, 0.26, vor.edge);
        const micro = fbm2D(u * 48.0, v * 48.0, 2);
        const isoDot = smoothstep(0.08, 0.02, vor.d1) * (vor.id > 0.52 ? 1.0 : 0.0);

        col
          .copy(COL_CROC_DARK)
          .lerp(COL_CROC_MID, clamp(0.35 + vor.id * 0.55, 0, 1))
          .lerp(COL_CROC_LIGHT, dome * 0.52);
        col.lerp(colTipKer, smoothstep(0.55, 0.95, v) * 0.35);
        col.lerp(COL_CROC_CREV, (1.0 - dome) * 0.78 + isoDot * 0.58);

        const hVal = clamp(dome * 0.78 + micro * 0.14 - isoDot * 0.25, 0, 1);
        const roughVal = clamp(lerp(0.74, 0.24, dome), 0.2, 0.85);

        const idx = (py * S + px) * 4;
        aImg.data[idx] = Math.round(clamp(col.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(col.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(col.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        const hb = Math.round(hVal * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;

        const rb = Math.round(roughVal * 255);
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const roughnessMap = new THREE.CanvasTexture(rCan);
    roughnessMap.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 2.2, maxAniso);
    return { map, normalMap, roughnessMap };
  });
}

function getCrocLimbTextureSet(maxAniso: number) {
  return getCharTex('croc-limb-tex', () => {
    const S = 384;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    const rCan = document.createElement('canvas');
    aCan.width = hCan.width = rCan.width = S;
    aCan.height = hCan.height = rCan.height = S;

    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const rCtx = rCan.getContext('2d')!;
    const aImg = aCtx.createImageData(S, S);
    const hImg = hCtx.createImageData(S, S);
    const rImg = rCtx.createImageData(S, S);

    const col = new THREE.Color();
    const colInner = new THREE.Color(0x9ea87a);

    for (let py = 0; py < S; py++) {
      const v = 1.0 - py / (S - 1);
      for (let px = 0; px < S; px++) {
        const u = px / (S - 1);
        const vor = voronoi2D(u * 12.0, v * 16.0, 12, 16);
        const dome = smoothstep(0.02, 0.26, vor.edge);
        const foldElbow =
          Math.exp(-Math.pow((v - 0.48) / 0.045, 2.0)) * (Math.sin(v * 95.0) * 0.5 + 0.5);
        const innerBand = Math.pow(Math.max(0, Math.sin(u * Math.PI * 2.0)), 2.0) * 0.55;

        col
          .copy(COL_CROC_DARK)
          .lerp(COL_CROC_MID, 0.4 + vor.id * 0.5)
          .lerp(COL_CROC_LIGHT, dome * 0.45)
          .lerp(colInner, innerBand * 0.65);
        col.lerp(COL_CROC_CREV, (1.0 - dome) * 0.72 + foldElbow * 0.28);

        const hVal = clamp(dome * 0.78 - foldElbow * 0.25, 0, 1);
        const roughVal = clamp(lerp(0.74, 0.28, dome), 0.22, 0.86);

        const idx = (py * S + px) * 4;
        aImg.data[idx] = Math.round(clamp(col.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(col.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(col.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        const hb = Math.round(hVal * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;

        const rb = Math.round(roughVal * 255);
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const roughnessMap = new THREE.CanvasTexture(rCan);
    roughnessMap.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 2.0, maxAniso);
    return { map, normalMap, roughnessMap };
  });
}

function createCrocodileHeroRig(maxAniso: number, shareAllMaterials: boolean): CharacterHeroRig {
  const root = new THREE.Group();
  const skinTex = getCrocSkinTextureSet(maxAniso);
  const snoutTex = getCrocSnoutTextureSet(maxAniso);
  const limbTex = getCrocLimbTextureSet(maxAniso);
  const toothTex = getIvoryToothTextureSet(maxAniso);
  const clawTex = getKeratinClawTextureSet(maxAniso);
  const eyeTex = createPhotorealEyeTexture(
    'croc',
    maxAniso,
    0x7c3e08,
    0xe39618,
    0xffe476,
    'slit',
    0.165,
  );

  const bodyMat = getCharMaterial(
    'croc-body',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: skinTex.map,
        normalMap: skinTex.normalMap,
        normalScale: new THREE.Vector2(1.55, 1.55),
        roughnessMap: skinTex.roughnessMap,
        roughness: 0.62,
        metalness: 0.04,
        clearcoat: 0.42,
        clearcoatRoughness: 0.24,
        envMapIntensity: 0.95,
      }),
  );
  const snoutMat = getCharMaterial(
    'croc-snout',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: snoutTex.map,
        normalMap: snoutTex.normalMap,
        normalScale: new THREE.Vector2(1.45, 1.45),
        roughnessMap: snoutTex.roughnessMap,
        roughness: 0.56,
        metalness: 0.04,
        clearcoat: 0.48,
        clearcoatRoughness: 0.22,
        envMapIntensity: 0.95,
      }),
  );
  const limbMat = getCharMaterial(
    'croc-limb',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: limbTex.map,
        normalMap: limbTex.normalMap,
        normalScale: new THREE.Vector2(1.35, 1.35),
        roughnessMap: limbTex.roughnessMap,
        roughness: 0.58,
        metalness: 0.04,
        clearcoat: 0.38,
        clearcoatRoughness: 0.26,
      }),
  );
  const bellyMat = getCharMaterial(
    'croc-belly',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0xd8d1b5,
        normalMap: snoutTex.normalMap,
        normalScale: new THREE.Vector2(0.75, 0.75),
        roughness: 0.52,
        clearcoat: 0.28,
      }),
  );
  const osteoMat = getCharMaterial(
    'croc-osteo',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x3d5c2f,
        normalMap: snoutTex.normalMap,
        normalScale: new THREE.Vector2(1.1, 1.1),
        roughness: 0.44,
        clearcoat: 0.45,
      }),
  );
  const toothMat = getCharMaterial(
    'hero-tooth',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: toothTex.map,
        normalMap: toothTex.normalMap,
        normalScale: new THREE.Vector2(0.55, 0.55),
        roughness: 0.2,
        metalness: 0.02,
        clearcoat: 0.9,
        clearcoatRoughness: 0.12,
      }),
  );
  const clawMat = getCharMaterial(
    'hero-claw',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: clawTex.map,
        normalMap: clawTex.normalMap,
        normalScale: new THREE.Vector2(0.95, 0.95),
        roughness: 0.34,
        clearcoat: 0.55,
      }),
  );
  const eyeMat = getCharMaterial(
    'croc-eye',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: eyeTex,
        roughness: 0.05,
        metalness: 0.0,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
        envMapIntensity: 1.35,
      }),
  );

  // 1. Cuerpo compacto acorazado
  const uV = new THREE.Vector3();
  const dV = new THREE.Vector3();
  const bodyGeo = getCharGeo('croc-body-geo', () => {
    const g = new THREE.SphereGeometry(1.0, 52, 38);
    const bp = g.attributes.position;
    for (let i = 0; i < bp.count; i++) {
      uV.set(bp.getX(i), bp.getY(i), bp.getZ(i)).normalize();
      deformCrocBodyPoint(uV, dV);
      bp.setXYZ(i, dV.x, dV.y, dV.z);
    }
    g.computeVertexNormals();
    return g;
  });
  const bodyMesh = new THREE.Mesh(bodyGeo, bodyMat);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  root.add(bodyMesh);

  // 2. Doble hilera dorsal de osteodermos 3D aquillados
  const plateGeo = getCharGeo('croc-osteo-plate', () => {
    const g = new THREE.SphereGeometry(1.0, 10, 8);
    g.scale(0.088, 0.068, 0.132);
    return g;
  });
  const osteoMatrices: THREE.Matrix4[] = [];
  const tmpObj = new THREE.Object3D();
  for (let row = 0; row < 8; row++) {
    const ang = lerp(0.15, Math.PI * 0.85, row / 7);
    for (let s = -1; s <= 1; s += 2) {
      uV.set(s * 0.2, Math.cos(ang), -Math.sin(ang)).normalize();
      deformCrocBodyPoint(uV, dV);
      tmpObj.position.copy(dV).addScaledVector(uV, 0.02);
      tmpObj.lookAt(dV.clone().add(uV));
      tmpObj.scale.setScalar(lerp(0.75, 1.15, Math.sin((row / 7) * Math.PI)));
      tmpObj.updateMatrix();
      osteoMatrices.push(tmpObj.matrix.clone());
    }
  }
  const osteoInst = new THREE.InstancedMesh(plateGeo, osteoMat, osteoMatrices.length);
  for (let i = 0; i < osteoMatrices.length; i++) osteoInst.setMatrixAt(i, osteoMatrices[i]);
  osteoInst.instanceMatrix.needsUpdate = true;
  osteoInst.castShadow = true;
  root.add(osteoInst);

  // 3. Ojos dorados con pupila vertical + cejas escamosas
  const makeCrocEye = (side: -1 | 1): HeroEyeRig => {
    const eyeRoot = new THREE.Group();
    eyeRoot.position.set(side * 0.34, 0.2, 0.89);
    eyeRoot.rotation.y = side * 0.2;
    eyeRoot.rotation.x = -0.04;

    const eyeballPivot = new THREE.Group();
    eyeRoot.add(eyeballPivot);
    const EYE_R = 0.205;
    eyeballPivot.add(new THREE.Mesh(createFrontMappedEyeballGeometry(EYE_R, 26), eyeMat));

    const upperLidPivot = new THREE.Group();
    upperLidPivot.rotation.z = -side * 0.24;
    const upperLid = new THREE.Mesh(
      getCharGeo('croc-ulid', () =>
        new THREE.SphereGeometry(EYE_R * 1.06, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.48),
      ),
      snoutMat,
    );
    upperLid.rotation.x = -0.44;
    upperLidPivot.add(upperLid);
    eyeRoot.add(upperLidPivot);

    const lowerLidPivot = new THREE.Group();
    const lowerLid = new THREE.Mesh(
      getCharGeo('croc-llid', () =>
        new THREE.SphereGeometry(
          EYE_R * 1.05,
          20,
          10,
          0,
          Math.PI * 2,
          Math.PI * 0.62,
          Math.PI * 0.38,
        ),
      ),
      snoutMat,
    );
    lowerLid.rotation.x = 0.38;
    lowerLidPivot.add(lowerLid);
    eyeRoot.add(lowerLidPivot);

    return { eyeRoot, eyeballPivot, upperLidPivot, lowerLidPivot };
  };

  const leftEye = makeCrocEye(-1);
  const rightEye = makeCrocEye(1);
  root.add(leftEye.eyeRoot);
  root.add(rightEye.eyeRoot);

  const brows = new THREE.Group();
  for (let s = -1; s <= 1; s += 2) {
    for (let k = 0; k < 5; k++) {
      const t = k / 4;
      const sc = new THREE.Mesh(
        getCharGeo(`croc-brow-${k}`, () => new THREE.SphereGeometry(lerp(0.078, 0.056, t), 10, 8)),
        osteoMat,
      );
      sc.scale.set(1.05, 0.72, 1.15);
      sc.position.set(s * lerp(0.15, 0.56, t), lerp(0.32, 0.44, t), lerp(0.95, 0.74, t));
      sc.castShadow = true;
      brows.add(sc);
    }
  }
  root.add(brows);

  // 4. Hocico heroico con encía y 22 colmillos curvos
  const snoutGroup = new THREE.Group();
  snoutGroup.position.set(0, -0.07, 0.84);

  const gumMat = getCharMaterial(
    'croc-gum',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0xb95f66,
        roughness: 0.24,
        clearcoat: 0.85,
        clearcoatRoughness: 0.16,
      }),
  );
  const nostrilMat = getCharMaterial(
    'croc-nostril',
    shareAllMaterials,
    () => new THREE.MeshPhysicalMaterial({ color: 0x0b110b, roughness: 0.22, clearcoat: 0.8 }),
  );

  const upperGeo = getCharGeo('croc-snout-upper', () => {
    const g = new THREE.SphereGeometry(1.0, 42, 28);
    const up = g.attributes.position;
    for (let i = 0; i < up.count; i++) {
      let x = up.getX(i);
      let y = up.getY(i);
      let z = up.getZ(i);
      const fwd = clamp((z + 1.0) * 0.5, 0.0, 1.0);
      const widthFactor =
        lerp(0.56, 0.38, Math.pow(fwd, 0.85)) + Math.sin(fwd * Math.PI * 2.2) * 0.032;
      const heightTop = lerp(0.22, 0.13, fwd);
      x *= widthFactor;
      z = (z + 0.42) * 0.46;
      if (y > 0) {
        y *= heightTop;
        const bridgeRidge = Math.exp(-Math.pow(x / 0.14, 2.0)) * lerp(0.085, 0.015, fwd);
        y += bridgeRidge;
        y -= Math.pow(smoothstep(0.66, 1.0, fwd), 1.6) * 0.075;
      } else {
        const scallop = Math.sin(fwd * Math.PI * 3.0) * 0.022 * smoothstep(0.18, 0.92, fwd);
        y = y * 0.065 + scallop - Math.pow(smoothstep(0.74, 1.0, fwd), 1.8) * 0.045;
      }
      up.setXYZ(i, x, y, z);
    }
    g.computeVertexNormals();
    return g;
  });
  const upperMesh = new THREE.Mesh(upperGeo, snoutMat);
  upperMesh.castShadow = true;
  upperMesh.receiveShadow = true;
  snoutGroup.add(upperMesh);

  for (let r = 0; r < 3; r++) {
    for (let s = -1; s <= 1; s += 2) {
      const sc = new THREE.Mesh(
        getCharGeo(`croc-nasal-plate-${r}`, () => new THREE.SphereGeometry(0.048 - r * 0.005, 10, 8)),
        snoutMat,
      );
      sc.scale.set(0.95, 0.48, 1.35);
      sc.position.set(s * (0.095 - r * 0.012), 0.165 - r * 0.026, 0.06 + r * 0.15);
      sc.castShadow = true;
      snoutGroup.add(sc);
    }
  }

  for (let s = -1; s <= 1; s += 2) {
    const mound = new THREE.Mesh(
      getCharGeo('croc-nostril-mound', () => new THREE.SphereGeometry(0.068, 14, 10)),
      snoutMat,
    );
    mound.scale.set(1.05, 0.72, 1.18);
    mound.position.set(s * 0.115, 0.112, 0.47);
    mound.castShadow = true;
    snoutGroup.add(mound);

    const slit = new THREE.Mesh(
      getCharGeo('croc-nostril-slit', () => new THREE.SphereGeometry(0.034, 10, 8)),
      nostrilMat,
    );
    slit.scale.set(0.75, 0.45, 1.35);
    slit.position.set(s * 0.118, 0.132, 0.485);
    slit.rotation.y = s * 0.22;
    snoutGroup.add(slit);
  }

  const upperGum = new THREE.Mesh(
    getCharGeo('croc-upper-gum', () => new THREE.TorusGeometry(0.32, 0.036, 8, 20, Math.PI)),
    gumMat,
  );
  upperGum.rotation.x = Math.PI * 0.5;
  upperGum.scale.set(1.18, 1.28, 0.85);
  upperGum.position.set(0, -0.028, 0.12);
  snoutGroup.add(upperGum);

  for (let i = 0; i < 12; i++) {
    const f = (i / 11) * 2.0 - 1.0;
    const ang = f * Math.PI * 0.45;
    const isHeroFang = i === 2 || i === 9;
    const len = isHeroFang ? 0.135 : lerp(0.088, 0.068, Math.abs(f));
    const rad = isHeroFang ? 0.03 : 0.021;
    const tooth = createCurvedToothMesh(len, rad, -0.018, toothMat);
    tooth.position.set(Math.sin(ang) * 0.365, -0.024, 0.13 + Math.cos(ang) * 0.405);
    tooth.rotation.x = Math.PI + 0.08;
    tooth.rotation.z = -Math.sin(ang) * 0.14;
    snoutGroup.add(tooth);
  }

  const lowerPivot = new THREE.Group();
  lowerPivot.position.set(0, -0.068, 0.02);
  snoutGroup.add(lowerPivot);

  const lowerGeo = getCharGeo('croc-snout-lower', () => {
    const g = new THREE.SphereGeometry(1.0, 32, 20);
    const lp = g.attributes.position;
    for (let i = 0; i < lp.count; i++) {
      let x = lp.getX(i);
      let y = lp.getY(i);
      let z = lp.getZ(i);
      const fwd = clamp((z + 1.0) * 0.5, 0.0, 1.0);
      x *= lerp(0.5, 0.33, Math.pow(fwd, 0.88));
      z = (z + 0.4) * 0.43;
      y = y > 0 ? y * 0.055 : y * lerp(0.15, 0.1, fwd);
      lp.setXYZ(i, x, y, z);
    }
    g.computeVertexNormals();
    return g;
  });
  const lowerMesh = new THREE.Mesh(lowerGeo, bellyMat);
  lowerMesh.castShadow = true;
  lowerMesh.receiveShadow = true;
  lowerPivot.add(lowerMesh);

  const tongue = new THREE.Mesh(
    getCharGeo('croc-tongue', () => new THREE.SphereGeometry(0.24, 16, 12)),
    gumMat,
  );
  tongue.scale.set(1.12, 0.28, 1.48);
  tongue.position.set(0, 0.022, 0.18);
  lowerPivot.add(tongue);

  for (let i = 0; i < 10; i++) {
    const f = (i / 9) * 2.0 - 1.0;
    const ang = f * Math.PI * 0.42;
    const isSideFang = i === 1 || i === 8;
    const len = isSideFang ? 0.132 : 0.072;
    const rad = isSideFang ? 0.028 : 0.019;
    const tooth = createCurvedToothMesh(len, rad, -0.014, toothMat);
    tooth.position.set(
      Math.sin(ang) * (isSideFang ? 0.375 : 0.32),
      0.012,
      0.12 + Math.cos(ang) * (isSideFang ? 0.385 : 0.355),
    );
    tooth.rotation.z = -Math.sin(ang) * (isSideFang ? 0.18 : 0.08);
    lowerPivot.add(tooth);
  }
  root.add(snoutGroup);

  // 5. Brazos largos musculosos con osteodermos y garras
  const buildCrocArm = (side: -1 | 1): THREE.Group => {
    const armPivot = new THREE.Group();
    armPivot.position.set(side * 0.94, -0.14, 0.18);
    const armCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-side * 0.08, 0.05, -0.02),
      new THREE.Vector3(side * 0.16, -0.02, -0.02),
      new THREE.Vector3(side * 0.3, -0.22, 0.0),
      new THREE.Vector3(side * 0.28, -0.36, 0.18),
      new THREE.Vector3(side * 0.18, -0.38, 0.4),
    ]);
    const frames = computeTubeFrames(armCurve, 28);
    const armGeo = getCharGeo(`croc-arm-${side}`, () =>
      buildSculptedTubeGeometry(
        armCurve,
        28,
        16,
        side,
        (t, _th, cT, sT) => {
          const shoulder = Math.exp(-Math.pow(t / 0.2, 2.0)) * 0.058;
          const bicep = Math.exp(-Math.pow((t - 0.36) / 0.16, 2.0)) * 0.026;
          const elbow = Math.exp(-Math.pow((t - 0.56) / 0.1, 2.0)) * 0.02;
          const forearm = Math.exp(-Math.pow((t - 0.76) / 0.15, 2.0)) * 0.022;
          const r = lerp(0.125, 0.074, t) + shoulder + bicep + elbow + forearm;
          return { nOff: r * 0.94 * cT, bOff: r * 1.08 * sT };
        },
        true,
        true,
      ).geo,
    );
    const armMesh = new THREE.Mesh(armGeo, limbMat);
    armMesh.castShadow = true;
    armMesh.receiveShadow = true;
    armPivot.add(armMesh);

    for (let k = 0; k < 6; k++) {
      const frac = lerp(0.18, 0.86, k / 5);
      const fr = frames[Math.round(frac * (frames.length - 1))];
      const plate = new THREE.Mesh(
        getCharGeo(`croc-arm-plate-${k}`, () => new THREE.ConeGeometry(0.044 - k * 0.004, 0.075, 5)),
        osteoMat,
      );
      plate.scale.set(0.75, 1.0, 1.35);
      plate.position.copy(fr.center).add(new THREE.Vector3(side * 0.095, 0.03, -0.045));
      plate.rotation.set(-0.35, side * 0.4, -side * 0.85);
      plate.castShadow = true;
      armPivot.add(plate);
    }

    const endFr = frames[frames.length - 1];
    const handPivot = new THREE.Group();
    handPivot.position.copy(endFr.center);
    handPivot.rotation.set(0.18, -side * 0.24, side * 0.1);
    armPivot.add(handPivot);

    const palm = new THREE.Mesh(
      getCharGeo('croc-palm', () => new THREE.SphereGeometry(0.088, 14, 12)),
      limbMat,
    );
    palm.scale.set(1.18, 0.56, 1.28);
    palm.position.set(0, -0.005, 0.055);
    palm.castShadow = true;
    handPivot.add(palm);

    const fAngles = [-0.62, -0.3, 0.0, 0.3, 0.62];
    const fLens = [0.105, 0.132, 0.145, 0.13, 0.098];
    for (let f = 0; f < 5; f++) {
      const ang = fAngles[f] * side;
      const len = fLens[f];
      const fGroup = new THREE.Group();
      fGroup.position.set(Math.sin(ang) * 0.068, -0.01, 0.085);
      fGroup.rotation.y = ang * 0.72;

      const digit = new THREE.Mesh(
        getCharGeo(`croc-digit-${f}`, () => new THREE.CylinderGeometry(0.017, 0.025, len, 8)),
        limbMat,
      );
      digit.rotation.x = Math.PI * 0.5;
      digit.position.z = len * 0.5;
      digit.castShadow = true;
      fGroup.add(digit);

      const knuckle = new THREE.Mesh(
        getCharGeo('croc-knuckle', () => new THREE.SphereGeometry(0.024, 8, 8)),
        limbMat,
      );
      knuckle.position.z = len * 0.52;
      fGroup.add(knuckle);

      const claw = createCurvedClawMesh(0.072, 0.018, 0.032, clawMat);
      claw.position.set(0, 0.002, len - 0.006);
      fGroup.add(claw);
      handPivot.add(fGroup);
    }
    return armPivot;
  };
  const leftArm = buildCrocArm(-1);
  const rightArm = buildCrocArm(1);
  root.add(leftArm);
  root.add(rightArm);

  // 6. Patas traseras
  for (let s = -1; s <= 1; s += 2) {
    const foot = new THREE.Group();
    foot.position.set(s * 0.42, -0.94, 0.14);
    foot.rotation.y = s * 0.2;

    const ankle = new THREE.Mesh(
      getCharGeo('croc-ankle', () => new THREE.SphereGeometry(0.15, 14, 12)),
      limbMat,
    );
    ankle.scale.set(1.05, 0.72, 1.25);
    ankle.castShadow = true;
    foot.add(ankle);

    for (let t = -1; t <= 1; t++) {
      const toe = new THREE.Mesh(
        getCharGeo('croc-toe', () => new THREE.CylinderGeometry(0.03, 0.042, 0.16, 8)),
        limbMat,
      );
      toe.rotation.x = Math.PI * 0.5;
      toe.position.set(t * 0.068, -0.04, 0.14);
      toe.rotation.y = t * 0.24;
      foot.add(toe);

      const cl = createCurvedClawMesh(0.095, 0.026, 0.042, clawMat);
      cl.position.set(t * 0.088, -0.04, 0.2);
      cl.rotation.y = t * 0.24;
      foot.add(cl);
    }
    root.add(foot);
  }

  // 7. Cola reptiliana con cresta dorsal
  const tailGroup = new THREE.Group();
  tailGroup.position.set(0, -0.34, -0.88);
  const tailCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0.04, 0.04),
    new THREE.Vector3(0, -0.08, -0.34),
    new THREE.Vector3(0, -0.1, -0.78),
    new THREE.Vector3(0, 0.02, -1.24),
  ]);
  const tailGeo = getCharGeo('croc-tail', () =>
    buildSculptedTubeGeometry(
      tailCurve,
      20,
      14,
      1,
      (t, _th, cT, sT) => {
        const r = lerp(0.28, 0.022, Math.pow(t, 0.85));
        return { nOff: r * 0.84 * cT, bOff: r * 1.12 * sT };
      },
      true,
      true,
    ).geo,
  );
  const tailMesh = new THREE.Mesh(tailGeo, limbMat);
  tailMesh.castShadow = true;
  tailGroup.add(tailMesh);

  for (let k = 0; k < 7; k++) {
    const f = lerp(0.12, 0.9, k / 6);
    const pt = tailCurve.getPoint(f);
    const ridge = new THREE.Mesh(
      getCharGeo(`croc-tail-ridge-${k}`, () =>
        new THREE.ConeGeometry(lerp(0.068, 0.022, f), lerp(0.14, 0.05, f), 5),
      ),
      osteoMat,
    );
    ridge.position.set(pt.x, pt.y + lerp(0.24, 0.05, f), pt.z);
    ridge.rotation.x = -0.38;
    ridge.castShadow = true;
    tailGroup.add(ridge);
  }
  root.add(tailGroup);

  return {
    kind: 'red',
    root,
    lowerPivot,
    leftEye,
    rightEye,
    brows,
    leftArm,
    rightArm,
    tailGroup,
  };
}

// =========================================================================
// PERSONAJE 2: LOBO AAA — "COLMILLO ÁRTICO" (reemplaza 'yellow')
// =========================================================================
const COL_WOLF_SLATE = new THREE.Color(0x3a4350);
const COL_WOLF_SILVER = new THREE.Color(0x8893a3);
const COL_WOLF_CREAM = new THREE.Color(0xeae6dc);
const COL_WOLF_DARK = new THREE.Color(0x1f252e);

function deformWolfBodyPoint(u: THREE.Vector3, out: THREE.Vector3): THREE.Vector3 {
  const x = u.x;
  const y = u.y;
  const z = u.z;
  let rx = 1.03;
  const ry = 1.0;
  let rz = 1.0;

  const ruff =
    (1.0 - smoothstep(0.08, 0.5, Math.abs(y + 0.06))) *
    smoothstep(-0.2, 0.72, z) *
    smoothstep(0.35, 0.95, Math.abs(x));
  rx += ruff * 0.14;

  const chest = smoothstep(0.05, -0.55, y) * smoothstep(0.2, 0.9, z);
  rz += chest * 0.1;

  const eyeDip =
    (1.0 - smoothstep(0.04, 0.18, Math.hypot(Math.abs(x) - 0.3, y - 0.16))) *
    smoothstep(0.6, 0.95, z);
  rz -= eyeDip * 0.07;

  out.set(x * rx, y * ry, z * rz);
  return out;
}

function getWolfFurTextureSet(maxAniso: number) {
  return getCharTex('wolf-fur-tex', () => {
    const W = 512;
    const H = 256;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    const rCan = document.createElement('canvas');
    aCan.width = hCan.width = rCan.width = W;
    aCan.height = hCan.height = rCan.height = H;

    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const rCtx = rCan.getContext('2d')!;
    const aImg = aCtx.createImageData(W, H);
    const hImg = hCtx.createImageData(W, H);
    const rImg = rCtx.createImageData(W, H);

    const dir = new THREE.Vector3();
    const col = new THREE.Color();

    for (let py = 0; py < H; py++) {
      const v = 1.0 - py / (H - 1);
      const phi = (1.0 - v) * Math.PI;
      const sinPhi = Math.sin(phi);
      const cosPhi = Math.cos(phi);

      for (let px = 0; px < W; px++) {
        const u = px / (W - 1);
        const theta = u * Math.PI * 2.0;
        dir.set(-Math.cos(theta) * sinPhi, cosPhi, Math.sin(theta) * sinPhi).normalize();

        const flow = fbm2D(u * 14.0, v * 6.0, 2);
        const strand1 = fbm2D(u * 92.0 + flow * 4.5, v * 16.0, 2);
        const strand2 = Math.sin((u * 140.0 + flow * 12.0) * Math.PI) * 0.5 + 0.5;
        const furH = clamp(strand1 * 0.65 + strand2 * 0.35, 0, 1);

        const maskFace = smoothstep(0.32, 0.78, dir.z) * smoothstep(0.28, -0.22, dir.y);
        const belly = smoothstep(0.05, -0.58, dir.y) * smoothstep(-0.1, 0.55, dir.z);
        const whiteMask = clamp(Math.max(maskFace, belly), 0, 1);
        const spineDark =
          smoothstep(0.15, 0.82, dir.y) * (1.0 - smoothstep(0.05, 0.55, Math.abs(dir.x)));

        col
          .copy(COL_WOLF_SLATE)
          .lerp(COL_WOLF_DARK, spineDark * 0.62)
          .lerp(COL_WOLF_SILVER, smoothstep(0.35, 0.85, furH) * 0.58)
          .lerp(COL_WOLF_CREAM, whiteMask * 0.92);
        col.multiplyScalar(lerp(0.8, 1.12, furH));

        const idx = (py * W + px) * 4;
        aImg.data[idx] = Math.round(clamp(col.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(col.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(col.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        const hb = Math.round(furH * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;

        const rb = Math.round(clamp(lerp(0.92, 0.58, furH), 0.52, 0.95) * 255);
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const roughnessMap = new THREE.CanvasTexture(rCan);
    roughnessMap.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 1.85, maxAniso);
    return { map, normalMap, roughnessMap };
  });
}

function createWolfHeroRig(maxAniso: number, shareAllMaterials: boolean): CharacterHeroRig {
  const root = new THREE.Group();
  const furTex = getWolfFurTextureSet(maxAniso);
  const toothTex = getIvoryToothTextureSet(maxAniso);
  const clawTex = getKeratinClawTextureSet(maxAniso);
  const eyeTex = createPhotorealEyeTexture(
    'wolf',
    maxAniso,
    0x0b4c7a,
    0x3eb4f0,
    0xd9f7ff,
    'round',
    0.165,
  );

  const furMat = getCharMaterial(
    'wolf-fur',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: furTex.map,
        normalMap: furTex.normalMap,
        normalScale: new THREE.Vector2(1.4, 1.4),
        roughnessMap: furTex.roughnessMap,
        roughness: 0.84,
        metalness: 0.0,
        clearcoat: 0.06,
        envMapIntensity: 0.72,
      }),
  );
  const creamFurMat = getCharMaterial(
    'wolf-cream',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0xe9e4da,
        normalMap: furTex.normalMap,
        normalScale: new THREE.Vector2(1.0, 1.0),
        roughness: 0.86,
      }),
  );
  const darkFurMat = getCharMaterial(
    'wolf-dark',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x303844,
        normalMap: furTex.normalMap,
        normalScale: new THREE.Vector2(1.0, 1.0),
        roughness: 0.85,
      }),
  );
  const noseMat = getCharMaterial(
    'wolf-nose',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x15181e,
        roughness: 0.24,
        metalness: 0.02,
        clearcoat: 0.92,
        clearcoatRoughness: 0.18,
      }),
  );
  const toothMat = getCharMaterial(
    'hero-tooth',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: toothTex.map,
        normalMap: toothTex.normalMap,
        normalScale: new THREE.Vector2(0.55, 0.55),
        roughness: 0.2,
        metalness: 0.02,
        clearcoat: 0.9,
        clearcoatRoughness: 0.12,
      }),
  );
  const clawMat = getCharMaterial(
    'hero-claw',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: clawTex.map,
        normalMap: clawTex.normalMap,
        normalScale: new THREE.Vector2(0.95, 0.95),
        roughness: 0.34,
        clearcoat: 0.55,
      }),
  );
  const eyeMat = getCharMaterial(
    'wolf-eye',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: eyeTex,
        roughness: 0.05,
        metalness: 0.0,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
        envMapIntensity: 1.35,
      }),
  );

  // 1. Cuerpo compacto peludo
  const uV = new THREE.Vector3();
  const dV = new THREE.Vector3();
  const bodyGeo = getCharGeo('wolf-body-geo', () => {
    const g = new THREE.SphereGeometry(1.0, 48, 36);
    const bp = g.attributes.position;
    for (let i = 0; i < bp.count; i++) {
      uV.set(bp.getX(i), bp.getY(i), bp.getZ(i)).normalize();
      deformWolfBodyPoint(uV, dV);
      bp.setXYZ(i, dV.x, dV.y, dV.z);
    }
    g.computeVertexNormals();
    return g;
  });
  const bodyMesh = new THREE.Mesh(bodyGeo, furMat);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  root.add(bodyMesh);

  // 2. Mechones 3D instanciados en mejillas, pechera y copete
  const tuftGeo = getCharGeo('wolf-tuft-geo', () => {
    const g = new THREE.ConeGeometry(0.058, 0.24, 5);
    g.translate(0, 0.1, 0);
    g.rotateX(Math.PI * 0.5);
    return g;
  });
  const tuftList: Array<{ mat: THREE.Matrix4; col: THREE.Color }> = [];
  const tmp = new THREE.Object3D();
  const tmpCol = new THREE.Color();

  for (let i = 0; i < 210; i++) {
    const ga = i * 2.3999632;
    const y = 1.0 - (i / 209) * 1.92;
    const r = Math.sqrt(Math.max(0, 1.0 - y * y));
    uV.set(Math.cos(ga) * r, y, Math.sin(ga) * r).normalize();

    if (uV.z > 0.65 && Math.hypot(Math.abs(uV.x) - 0.3, uV.y - 0.16) < 0.28) continue;
    if (uV.z > 0.72 && Math.hypot(uV.x, uV.y + 0.08) < 0.32) continue;

    const isCheek = Math.abs(uV.x) > 0.58 && uV.y > -0.45 && uV.y < 0.32;
    const isChest = uV.z > 0.32 && uV.y < -0.25 && uV.y > -0.82;
    const isCrest = uV.y > 0.65 && Math.abs(uV.x) < 0.45;
    if (!isCheek && !isChest && !isCrest && i % 2 === 0) continue;

    deformWolfBodyPoint(uV, dV);
    tmp.position.copy(dV).addScaledVector(uV, -0.02);
    const flowTarget = dV
      .clone()
      .add(new THREE.Vector3(uV.x * 0.55, isCrest ? 0.55 : -0.68, uV.z * 0.25 - 0.28));
    tmp.lookAt(flowTarget);
    const sc = isCheek ? 1.18 : isChest ? 1.12 : isCrest ? 1.05 : 0.85;
    tmp.scale.set(sc, sc * 0.68, sc * 1.15);
    tmp.updateMatrix();

    const whiteW = clamp(
      Math.max(
        smoothstep(0.3, 0.75, uV.z) * smoothstep(0.2, -0.25, uV.y),
        smoothstep(0.0, -0.55, uV.y),
      ),
      0,
      1,
    );
    tmpCol
      .copy(COL_WOLF_SLATE)
      .lerp(COL_WOLF_SILVER, 0.45)
      .lerp(COL_WOLF_CREAM, whiteW * 0.92);
    tuftList.push({ mat: tmp.matrix.clone(), col: tmpCol.clone() });
  }

  const tuftMat = getCharMaterial(
    'wolf-tuft-mat',
    shareAllMaterials,
    () => new THREE.MeshStandardMaterial({ roughness: 0.86, metalness: 0.0 }),
  );
  const tuftInst = new THREE.InstancedMesh(tuftGeo, tuftMat, tuftList.length);
  for (let i = 0; i < tuftList.length; i++) {
    tuftInst.setMatrixAt(i, tuftList[i].mat);
    tuftInst.setColorAt(i, tuftList[i].col);
  }
  tuftInst.instanceMatrix.needsUpdate = true;
  if (tuftInst.instanceColor) tuftInst.instanceColor.needsUpdate = true;
  tuftInst.castShadow = true;
  root.add(tuftInst);

  // 3. Ojos azul glaciar y cejas lupinas espesas
  const lidMat = getCharMaterial(
    'wolf-lid',
    shareAllMaterials,
    () => new THREE.MeshStandardMaterial({ color: 0x222831, roughness: 0.82 }),
  );
  const makeWolfEye = (side: -1 | 1): HeroEyeRig => {
    const eyeRoot = new THREE.Group();
    eyeRoot.position.set(side * 0.3, 0.18, 0.87);
    eyeRoot.rotation.y = side * 0.16;
    eyeRoot.rotation.x = -0.02;

    const eyeballPivot = new THREE.Group();
    eyeRoot.add(eyeballPivot);
    const EYE_R = 0.185;
    eyeballPivot.add(new THREE.Mesh(createFrontMappedEyeballGeometry(EYE_R, 26), eyeMat));

    const upperLidPivot = new THREE.Group();
    upperLidPivot.rotation.z = -side * 0.22;
    const upperLid = new THREE.Mesh(
      getCharGeo('wolf-ulid', () =>
        new THREE.SphereGeometry(EYE_R * 1.055, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.47),
      ),
      lidMat,
    );
    upperLid.rotation.x = -0.44;
    upperLidPivot.add(upperLid);
    eyeRoot.add(upperLidPivot);

    const lowerLidPivot = new THREE.Group();
    const lowerLid = new THREE.Mesh(
      getCharGeo('wolf-llid', () =>
        new THREE.SphereGeometry(
          EYE_R * 1.045,
          20,
          10,
          0,
          Math.PI * 2,
          Math.PI * 0.62,
          Math.PI * 0.38,
        ),
      ),
      creamFurMat,
    );
    lowerLid.rotation.x = 0.38;
    lowerLidPivot.add(lowerLid);
    eyeRoot.add(lowerLidPivot);

    return { eyeRoot, eyeballPivot, upperLidPivot, lowerLidPivot };
  };

  const leftEye = makeWolfEye(-1);
  const rightEye = makeWolfEye(1);
  root.add(leftEye.eyeRoot);
  root.add(rightEye.eyeRoot);

  const brows = new THREE.Group();
  for (let s = -1; s <= 1; s += 2) {
    const browGeo = getCharGeo(`wolf-brow-${s}`, () => {
      const bCurve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(s * 0.08, 0.3, 0.98),
        new THREE.Vector3(s * 0.3, 0.42, 0.92),
        new THREE.Vector3(s * 0.54, 0.46, 0.72),
      );
      return buildSculptedTubeGeometry(
        bCurve,
        12,
        8,
        1,
        (t, _th, cT, sT) => {
          const r = lerp(0.062, 0.016, t);
          return { nOff: r * cT, bOff: r * 0.72 * sT };
        },
        true,
        true,
      ).geo;
    });
    const bm = new THREE.Mesh(browGeo, darkFurMat);
    bm.castShadow = true;
    brows.add(bm);
  }
  root.add(brows);

  // 4. Hocico lupino con trufa negra, bigotes 3D y mandíbula articulada
  const snoutGroup = new THREE.Group();
  snoutGroup.position.set(0, -0.07, 0.86);

  const muzzle = new THREE.Mesh(
    getCharGeo('wolf-muzzle', () => new THREE.SphereGeometry(0.28, 22, 16)),
    creamFurMat,
  );
  muzzle.scale.set(1.12, 0.76, 1.32);
  muzzle.position.set(0, 0.02, 0.14);
  muzzle.castShadow = true;
  snoutGroup.add(muzzle);

  const bridge = new THREE.Mesh(
    getCharGeo('wolf-bridge', () => new THREE.SphereGeometry(0.18, 16, 12)),
    darkFurMat,
  );
  bridge.scale.set(0.95, 0.56, 1.55);
  bridge.position.set(0, 0.14, 0.1);
  snoutGroup.add(bridge);

  const nose = new THREE.Mesh(
    getCharGeo('wolf-nose', () => new THREE.SphereGeometry(0.105, 16, 12)),
    noseMat,
  );
  nose.scale.set(1.22, 0.84, 0.96);
  nose.position.set(0, 0.11, 0.44);
  nose.castShadow = true;
  snoutGroup.add(nose);

  const whiskMat = getCharMaterial(
    'wolf-whiskers',
    shareAllMaterials,
    () => new THREE.MeshStandardMaterial({ color: 0xe2e4e8, roughness: 0.45 }),
  );
  for (let s = -1; s <= 1; s += 2) {
    for (let w = 0; w < 3; w++) {
      const wGeo = getCharGeo(`wolf-whisker-${s}-${w}`, () => {
        const wc = new THREE.QuadraticBezierCurve3(
          new THREE.Vector3(s * 0.22, 0.02 - w * 0.032, 0.3),
          new THREE.Vector3(s * 0.42, 0.0 - w * 0.048, 0.32),
          new THREE.Vector3(s * 0.58, -0.05 - w * 0.062, 0.22),
        );
        return new THREE.TubeGeometry(wc, 8, 0.0055, 5, false);
      });
      snoutGroup.add(new THREE.Mesh(wGeo, whiskMat));
    }
    const fang = createCurvedToothMesh(0.088, 0.024, -0.012, toothMat);
    fang.position.set(s * 0.15, -0.055, 0.34);
    fang.rotation.x = Math.PI;
    snoutGroup.add(fang);
  }

  const lowerPivot = new THREE.Group();
  lowerPivot.position.set(0, -0.085, 0.04);
  const chin = new THREE.Mesh(
    getCharGeo('wolf-chin', () => new THREE.SphereGeometry(0.2, 16, 12)),
    creamFurMat,
  );
  chin.scale.set(1.06, 0.48, 1.32);
  chin.position.set(0, -0.04, 0.18);
  lowerPivot.add(chin);
  snoutGroup.add(lowerPivot);
  root.add(snoutGroup);

  // 5. Orejas triangulares expresivas
  const innerEarMat = getCharMaterial(
    'wolf-innerear',
    shareAllMaterials,
    () => new THREE.MeshStandardMaterial({ color: 0x6b5b62, roughness: 0.78 }),
  );
  const makeWolfEar = (side: -1 | 1): THREE.Group => {
    const ep = new THREE.Group();
    ep.position.set(side * 0.52, 0.78, 0.06);
    ep.rotation.set(0.12, side * 0.24, -side * 0.3);

    const outer = new THREE.Mesh(
      getCharGeo('wolf-ear-outer', () => new THREE.ConeGeometry(0.24, 0.56, 14)),
      darkFurMat,
    );
    outer.scale.set(1.0, 1.0, 0.62);
    outer.position.y = 0.24;
    outer.castShadow = true;
    ep.add(outer);

    const inner = new THREE.Mesh(
      getCharGeo('wolf-ear-inner', () => new THREE.ConeGeometry(0.15, 0.4, 12)),
      innerEarMat,
    );
    inner.scale.set(1.0, 1.0, 0.36);
    inner.position.set(0, 0.21, 0.078);
    ep.add(inner);
    return ep;
  };
  const leftEar = makeWolfEar(-1);
  const rightEar = makeWolfEar(1);
  root.add(leftEar);
  root.add(rightEar);

  // 6. Brazos peludos esculpidos con zarpas
  const makeWolfArm = (side: -1 | 1): THREE.Group => {
    const ap = new THREE.Group();
    ap.position.set(side * 0.94, -0.14, 0.16);
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-side * 0.06, 0.04, -0.02),
      new THREE.Vector3(side * 0.16, -0.04, 0.0),
      new THREE.Vector3(side * 0.28, -0.24, 0.06),
      new THREE.Vector3(side * 0.2, -0.36, 0.28),
    ]);
    const frames = computeTubeFrames(curve, 20);
    const armGeo = getCharGeo(`wolf-arm-${side}`, () =>
      buildSculptedTubeGeometry(
        curve,
        20,
        14,
        side,
        (t, _th, cT, sT) => {
          const r = lerp(0.125, 0.072, t);
          return { nOff: r * cT, bOff: r * sT };
        },
        true,
        true,
      ).geo,
    );
    const m = new THREE.Mesh(armGeo, furMat);
    m.castShadow = true;
    ap.add(m);

    const end = frames[frames.length - 1].center;
    const paw = new THREE.Group();
    paw.position.copy(end);
    const pad = new THREE.Mesh(
      getCharGeo('wolf-paw-pad', () => new THREE.SphereGeometry(0.088, 12, 10)),
      creamFurMat,
    );
    pad.scale.set(1.08, 0.64, 1.24);
    pad.position.z = 0.04;
    paw.add(pad);

    for (let f = -1.5; f <= 1.5; f += 1) {
      const cl = createCurvedClawMesh(0.062, 0.016, 0.025, clawMat);
      cl.position.set(f * 0.036, -0.01, 0.11);
      paw.add(cl);
    }
    ap.add(paw);
    return ap;
  };
  const leftArm = makeWolfArm(-1);
  const rightArm = makeWolfArm(1);
  root.add(leftArm);
  root.add(rightArm);

  // 7. Patitas traseras + cola esponjosa
  for (let s = -1; s <= 1; s += 2) {
    const foot = new THREE.Group();
    foot.position.set(s * 0.38, -0.92, 0.12);
    const paw = new THREE.Mesh(
      getCharGeo('wolf-foot-paw', () => new THREE.SphereGeometry(0.135, 14, 10)),
      creamFurMat,
    );
    paw.scale.set(1.05, 0.62, 1.38);
    paw.castShadow = true;
    foot.add(paw);
    for (let t = -1; t <= 1; t++) {
      const cl = createCurvedClawMesh(0.068, 0.018, 0.026, clawMat);
      cl.position.set(t * 0.052, -0.02, 0.14);
      foot.add(cl);
    }
    root.add(foot);
  }

  const tailGroup = new THREE.Group();
  tailGroup.position.set(0, -0.28, -0.9);
  const tailGeo = getCharGeo('wolf-tail', () => {
    const tCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 0.0, 0.04),
      new THREE.Vector3(0, -0.02, -0.34),
      new THREE.Vector3(0, 0.22, -0.72),
      new THREE.Vector3(0, 0.56, -0.82),
    ]);
    return buildSculptedTubeGeometry(
      tCurve,
      18,
      12,
      1,
      (t, _th, cT, sT) => {
        const plume = Math.sin(t * Math.PI) * 0.16;
        const r = lerp(0.14, 0.035, t) + plume;
        return { nOff: r * cT, bOff: r * sT };
      },
      true,
      true,
    ).geo;
  });
  const tailMesh = new THREE.Mesh(tailGeo, furMat);
  tailMesh.castShadow = true;
  tailGroup.add(tailMesh);
  root.add(tailGroup);

  return {
    kind: 'yellow',
    root,
    lowerPivot,
    leftEye,
    rightEye,
    brows,
    leftEar,
    rightEar,
    leftArm,
    rightArm,
    tailGroup,
  };
}

// =========================================================================
// PERSONAJE 3: HIPOPÓTAMO AAA — "ARIETE DEL RÍO" (reemplaza 'black')
// =========================================================================
const COL_HIPPO_SLATE = new THREE.Color(0x6d647b);
const COL_HIPPO_DARK = new THREE.Color(0x473f54);
const COL_HIPPO_MAUVE = new THREE.Color(0xa67c8c);
const COL_HIPPO_PINK = new THREE.Color(0xc9929b);

function deformHippoBodyPoint(u: THREE.Vector3, out: THREE.Vector3): THREE.Vector3 {
  const x = u.x;
  const y = u.y;
  const z = u.z;
  let rx = 1.07;
  const ry = 0.99;
  let rz = 1.04;

  const belly = smoothstep(0.2, -0.85, y);
  rx += belly * 0.08;
  rz += belly * 0.06;

  const neckFold = Math.exp(-Math.pow((y + 0.38) / 0.1, 2.0)) * 0.025;
  rx += neckFold;
  rz += neckFold;

  out.set(x * rx, y * ry, z * rz);
  return out;
}

function getHippoSkinTextureSet(maxAniso: number) {
  return getCharTex('hippo-skin-tex', () => {
    const W = 512;
    const H = 256;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    const rCan = document.createElement('canvas');
    aCan.width = hCan.width = rCan.width = W;
    aCan.height = hCan.height = rCan.height = H;

    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const rCtx = rCan.getContext('2d')!;
    const aImg = aCtx.createImageData(W, H);
    const hImg = hCtx.createImageData(W, H);
    const rImg = rCtx.createImageData(W, H);

    const dir = new THREE.Vector3();
    const col = new THREE.Color();

    for (let py = 0; py < H; py++) {
      const v = 1.0 - py / (H - 1);
      const phi = (1.0 - v) * Math.PI;
      const sinPhi = Math.sin(phi);
      const cosPhi = Math.cos(phi);

      for (let px = 0; px < W; px++) {
        const u = px / (W - 1);
        const theta = u * Math.PI * 2.0;
        dir.set(-Math.cos(theta) * sinPhi, cosPhi, Math.sin(theta) * sinPhi).normalize();

        const pores = fbm2D(u * 56.0, v * 36.0, 2);
        const mottle = fbm2D(u * 10.0, v * 8.0, 3);
        const wrinkle =
          Math.sin((v * 26.0 + fbm2D(u * 12.0, v * 10.0, 2) * 2.5) * Math.PI) * 0.5 + 0.5;
        const lowerRosy = smoothstep(0.15, -0.68, dir.y);
        const wetness = smoothstep(0.32, 0.82, mottle);

        col
          .copy(COL_HIPPO_DARK)
          .lerp(COL_HIPPO_SLATE, clamp(0.35 + mottle * 0.65, 0, 1))
          .lerp(COL_HIPPO_MAUVE, lowerRosy * 0.62)
          .lerp(COL_HIPPO_PINK, smoothstep(0.55, 0.92, mottle) * lowerRosy * 0.45);
        col.multiplyScalar(lerp(0.86, 1.08, pores * 0.5 + wrinkle * 0.5));

        const hVal = clamp(pores * 0.52 + wrinkle * 0.36 + mottle * 0.12, 0, 1);
        const roughVal = clamp(lerp(0.54, 0.22, wetness * 0.72 + pores * 0.28), 0.18, 0.62);

        const idx = (py * W + px) * 4;
        aImg.data[idx] = Math.round(clamp(col.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(col.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(col.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        const hb = Math.round(hVal * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;

        const rb = Math.round(roughVal * 255);
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const roughnessMap = new THREE.CanvasTexture(rCan);
    roughnessMap.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 1.55, maxAniso);
    return { map, normalMap, roughnessMap };
  });
}

function createHippoHeroRig(maxAniso: number, shareAllMaterials: boolean): CharacterHeroRig {
  const root = new THREE.Group();
  const skinTex = getHippoSkinTextureSet(maxAniso);
  const toothTex = getIvoryToothTextureSet(maxAniso);
  const clawTex = getKeratinClawTextureSet(maxAniso);
  const eyeTex = createPhotorealEyeTexture(
    'hippo',
    maxAniso,
    0x3b1f0e,
    0xa85f24,
    0xf2b968,
    'round',
    0.175,
  );

  const skinMat = getCharMaterial(
    'hippo-skin',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: skinTex.map,
        normalMap: skinTex.normalMap,
        normalScale: new THREE.Vector2(1.25, 1.25),
        roughnessMap: skinTex.roughnessMap,
        roughness: 0.42,
        metalness: 0.02,
        clearcoat: 0.68,
        clearcoatRoughness: 0.2,
        envMapIntensity: 1.05,
      }),
  );
  const snoutMat = getCharMaterial(
    'hippo-snout',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x6f5f6d,
        normalMap: skinTex.normalMap,
        normalScale: new THREE.Vector2(1.15, 1.15),
        roughness: 0.36,
        clearcoat: 0.72,
        clearcoatRoughness: 0.18,
      }),
  );
  const jawPinkMat = getCharMaterial(
    'hippo-jaw',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0xa97d87,
        normalMap: skinTex.normalMap,
        normalScale: new THREE.Vector2(0.85, 0.85),
        roughness: 0.34,
        clearcoat: 0.75,
      }),
  );
  const toothMat = getCharMaterial(
    'hero-tooth',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: toothTex.map,
        normalMap: toothTex.normalMap,
        normalScale: new THREE.Vector2(0.55, 0.55),
        roughness: 0.2,
        metalness: 0.02,
        clearcoat: 0.9,
        clearcoatRoughness: 0.12,
      }),
  );
  const hoofMat = getCharMaterial(
    'hippo-hoof',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: clawTex.map,
        normalMap: clawTex.normalMap,
        roughness: 0.38,
        clearcoat: 0.48,
      }),
  );
  const eyeMat = getCharMaterial(
    'hippo-eye',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: eyeTex,
        roughness: 0.05,
        metalness: 0.0,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
        envMapIntensity: 1.35,
      }),
  );

  // 1. Cuerpo compacto semiacuático húmedo
  const uV = new THREE.Vector3();
  const dV = new THREE.Vector3();
  const bodyGeo = getCharGeo('hippo-body-geo', () => {
    const g = new THREE.SphereGeometry(1.0, 48, 36);
    const bp = g.attributes.position;
    for (let i = 0; i < bp.count; i++) {
      uV.set(bp.getX(i), bp.getY(i), bp.getZ(i)).normalize();
      deformHippoBodyPoint(uV, dV);
      bp.setXYZ(i, dV.x, dV.y, dV.z);
    }
    g.computeVertexNormals();
    return g;
  });
  const bodyMesh = new THREE.Mesh(bodyGeo, skinMat);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  root.add(bodyMesh);

  // 2. Ojos caramelo + arcos carnosos
  const makeHippoEye = (side: -1 | 1): HeroEyeRig => {
    const eyeRoot = new THREE.Group();
    eyeRoot.position.set(side * 0.33, 0.26, 0.87);
    eyeRoot.rotation.y = side * 0.18;
    eyeRoot.rotation.x = -0.02;

    const eyeballPivot = new THREE.Group();
    eyeRoot.add(eyeballPivot);
    const EYE_R = 0.165;
    eyeballPivot.add(new THREE.Mesh(createFrontMappedEyeballGeometry(EYE_R, 24), eyeMat));

    const upperLidPivot = new THREE.Group();
    upperLidPivot.rotation.z = -side * 0.2;
    const upperLid = new THREE.Mesh(
      getCharGeo('hippo-ulid', () =>
        new THREE.SphereGeometry(EYE_R * 1.06, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.48),
      ),
      snoutMat,
    );
    upperLid.rotation.x = -0.44;
    upperLidPivot.add(upperLid);
    eyeRoot.add(upperLidPivot);

    const lowerLidPivot = new THREE.Group();
    const lowerLid = new THREE.Mesh(
      getCharGeo('hippo-llid', () =>
        new THREE.SphereGeometry(
          EYE_R * 1.05,
          20,
          10,
          0,
          Math.PI * 2,
          Math.PI * 0.62,
          Math.PI * 0.38,
        ),
      ),
      snoutMat,
    );
    lowerLid.rotation.x = 0.38;
    lowerLidPivot.add(lowerLid);
    eyeRoot.add(lowerLidPivot);

    return { eyeRoot, eyeballPivot, upperLidPivot, lowerLidPivot };
  };

  const leftEye = makeHippoEye(-1);
  const rightEye = makeHippoEye(1);
  root.add(leftEye.eyeRoot);
  root.add(rightEye.eyeRoot);

  const brows = new THREE.Group();
  for (let s = -1; s <= 1; s += 2) {
    const brow = new THREE.Mesh(
      getCharGeo('hippo-brow', () => new THREE.SphereGeometry(0.14, 14, 10)),
      snoutMat,
    );
    brow.scale.set(1.42, 0.56, 0.82);
    brow.position.set(s * 0.32, 0.42, 0.86);
    brow.rotation.z = -s * 0.24;
    brow.castShadow = true;
    brows.add(brow);
  }
  root.add(brows);

  // 3. Hocico ancho en barril con fosas nasales y colmillos de marfil
  const snoutGroup = new THREE.Group();
  snoutGroup.position.set(0, -0.1, 0.82);

  const upperMuzzle = new THREE.Mesh(
    getCharGeo('hippo-muzzle', () => new THREE.SphereGeometry(0.46, 24, 18)),
    snoutMat,
  );
  upperMuzzle.scale.set(1.26, 0.64, 0.96);
  upperMuzzle.position.set(0, 0.08, 0.2);
  upperMuzzle.castShadow = true;
  snoutGroup.add(upperMuzzle);

  const nostrilDark = getCharMaterial(
    'hippo-nostril',
    shareAllMaterials,
    () => new THREE.MeshStandardMaterial({ color: 0x161115, roughness: 0.28 }),
  );
  const bristleMat = getCharMaterial(
    'hippo-bristle',
    shareAllMaterials,
    () => new THREE.MeshStandardMaterial({ color: 0x262024, roughness: 0.65 }),
  );

  for (let s = -1; s <= 1; s += 2) {
    const bump = new THREE.Mesh(
      getCharGeo('hippo-bump', () => new THREE.SphereGeometry(0.16, 14, 12)),
      snoutMat,
    );
    bump.scale.set(1.1, 0.82, 1.0);
    bump.position.set(s * 0.26, 0.22, 0.42);
    snoutGroup.add(bump);

    const hole = new THREE.Mesh(
      getCharGeo('hippo-hole', () => new THREE.SphereGeometry(0.068, 10, 8)),
      nostrilDark,
    );
    hole.scale.set(1.1, 0.55, 0.85);
    hole.position.set(s * 0.26, 0.24, 0.53);
    snoutGroup.add(hole);

    for (let b = 0; b < 4; b++) {
      const br = new THREE.Mesh(
        getCharGeo('hippo-bristle-geo', () => new THREE.CylinderGeometry(0.004, 0.008, 0.085, 5)),
        bristleMat,
      );
      br.position.set(s * (0.38 + b * 0.03), 0.05 - b * 0.025, 0.48 - b * 0.04);
      br.rotation.set(0.7, 0, -s * 0.9);
      snoutGroup.add(br);
    }
  }

  const lowerPivot = new THREE.Group();
  lowerPivot.position.set(0, -0.06, 0.06);
  const lowerJaw = new THREE.Mesh(
    getCharGeo('hippo-lowerjaw', () => new THREE.SphereGeometry(0.42, 20, 14)),
    jawPinkMat,
  );
  lowerJaw.scale.set(1.2, 0.46, 0.94);
  lowerJaw.position.set(0, -0.06, 0.2);
  lowerJaw.castShadow = true;
  lowerPivot.add(lowerJaw);

  for (let s = -1; s <= 1; s += 2) {
    const tusk = createCurvedToothMesh(0.21, 0.048, -0.035, toothMat);
    tusk.position.set(s * 0.3, 0.02, 0.42);
    tusk.rotation.z = -s * 0.16;
    lowerPivot.add(tusk);
  }
  snoutGroup.add(lowerPivot);
  root.add(snoutGroup);

  // 4. Orejitas redondeadas
  const makeHippoEar = (side: -1 | 1): THREE.Group => {
    const ep = new THREE.Group();
    ep.position.set(side * 0.54, 0.78, 0.08);
    ep.rotation.set(0.1, side * 0.22, -side * 0.38);

    const outer = new THREE.Mesh(
      getCharGeo('hippo-ear-outer', () => new THREE.SphereGeometry(0.15, 14, 12)),
      snoutMat,
    );
    outer.scale.set(0.95, 1.25, 0.52);
    outer.position.y = 0.08;
    outer.castShadow = true;
    ep.add(outer);

    const inner = new THREE.Mesh(
      getCharGeo('hippo-ear-inner', () => new THREE.SphereGeometry(0.095, 12, 10)),
      jawPinkMat,
    );
    inner.scale.set(0.92, 1.15, 0.3);
    inner.position.set(0, 0.08, 0.055);
    ep.add(inner);
    return ep;
  };
  const leftEar = makeHippoEar(-1);
  const rightEar = makeHippoEar(1);
  root.add(leftEar);
  root.add(rightEar);

  // 5. Brazos macizos con pezuñas
  const makeHippoArm = (side: -1 | 1): THREE.Group => {
    const ap = new THREE.Group();
    ap.position.set(side * 0.98, -0.14, 0.14);
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-side * 0.06, 0.04, -0.02),
      new THREE.Vector3(side * 0.18, -0.05, 0.0),
      new THREE.Vector3(side * 0.3, -0.26, 0.08),
      new THREE.Vector3(side * 0.22, -0.38, 0.26),
    ]);
    const frames = computeTubeFrames(curve, 20);
    const armGeo = getCharGeo(`hippo-arm-${side}`, () =>
      buildSculptedTubeGeometry(
        curve,
        20,
        16,
        side,
        (t, _th, cT, sT) => {
          const r = lerp(0.155, 0.096, t);
          return { nOff: r * cT, bOff: r * sT };
        },
        true,
        true,
      ).geo,
    );
    const m = new THREE.Mesh(armGeo, skinMat);
    m.castShadow = true;
    ap.add(m);

    const end = frames[frames.length - 1].center;
    const hand = new THREE.Group();
    hand.position.copy(end);
    const pad = new THREE.Mesh(
      getCharGeo('hippo-hand-pad', () => new THREE.SphereGeometry(0.105, 14, 12)),
      snoutMat,
    );
    pad.scale.set(1.12, 0.72, 1.15);
    hand.add(pad);
    for (let f = -1.5; f <= 1.5; f += 1) {
      const nail = new THREE.Mesh(
        getCharGeo('hippo-hand-nail', () => new THREE.SphereGeometry(0.032, 8, 8)),
        hoofMat,
      );
      nail.scale.set(0.95, 0.75, 1.28);
      nail.position.set(f * 0.048, -0.02, 0.095);
      hand.add(nail);
    }
    ap.add(hand);
    return ap;
  };
  const leftArm = makeHippoArm(-1);
  const rightArm = makeHippoArm(1);
  root.add(leftArm);
  root.add(rightArm);

  // 6. Patas macizas y colita corta
  for (let s = -1; s <= 1; s += 2) {
    const foot = new THREE.Group();
    foot.position.set(s * 0.44, -0.92, 0.12);
    const leg = new THREE.Mesh(
      getCharGeo('hippo-leg', () => new THREE.CylinderGeometry(0.16, 0.18, 0.22, 14)),
      skinMat,
    );
    leg.castShadow = true;
    foot.add(leg);
    for (let t = -1; t <= 1; t++) {
      const nail = new THREE.Mesh(
        getCharGeo('hippo-foot-nail', () => new THREE.SphereGeometry(0.044, 8, 8)),
        hoofMat,
      );
      nail.scale.set(1.0, 0.72, 1.22);
      nail.position.set(t * 0.082, -0.08, 0.14);
      foot.add(nail);
    }
    root.add(foot);
  }

  const tailGroup = new THREE.Group();
  tailGroup.position.set(0, -0.32, -0.96);
  const tMesh = new THREE.Mesh(
    getCharGeo('hippo-tail', () => new THREE.ConeGeometry(0.085, 0.28, 10)),
    snoutMat,
  );
  tMesh.rotation.x = -2.25;
  tMesh.position.set(0, -0.06, -0.1);
  tailGroup.add(tMesh);
  root.add(tailGroup);

  return {
    kind: 'black',
    root,
    lowerPivot,
    leftEye,
    rightEye,
    brows,
    leftEar,
    rightEar,
    leftArm,
    rightArm,
    tailGroup,
  };
}

// =========================================================================
// PERSONAJE 4: ESPECTRO FANTASMAL AAA — "APARICIÓN ETÉREA" ('specter')
// =========================================================================
const COL_SPEC_ABYSS = new THREE.Color(0x04050b);
const COL_SPEC_INDIGO = new THREE.Color(0x0c1122);
const COL_SPEC_TEAL = new THREE.Color(0x132b3e);
const COL_SPEC_MIST = new THREE.Color(0x3ad1c9);

function deformSpecterBodyPoint(u: THREE.Vector3, out: THREE.Vector3): THREE.Vector3 {
  const x = u.x;
  const y = u.y;
  const z = u.z;
  let rx = 0.94;
  let ry = 1.12;
  let rz = 0.94;

  const lowerTaper = smoothstep(0.08, -0.96, y);
  rx *= lerp(1.02, 0.36, lowerTaper);
  rz *= lerp(1.0, 0.4, lowerTaper);

  // Sharp angular mantle shoulders for dark-fantasy silhouette
  const shoulderFlare = Math.exp(-Math.pow((y - 0.1) / 0.24, 2.0)) * Math.abs(x);
  rx += shoulderFlare * 0.26;
  ry += shoulderFlare * 0.04;

  // Tall pointed reaper cowl
  const hoodPeak = smoothstep(0.28, 0.98, y);
  const hoodBack = smoothstep(-0.4, 0.78, -z) * hoodPeak;
  ry += hoodPeak * 0.24;
  rz += hoodBack * 0.22;
  rx -= hoodPeak * 0.22;

  // Forward projecting hooded beak visor
  const visorArch =
    smoothstep(0.42, 0.96, z) * (1.0 - smoothstep(0.04, 0.32, Math.abs(y - 0.42)));
  rz += visorArch * 0.24;
  ry -= visorArch * 0.07;

  // Deep pitch-black hollow face cavity inside hood
  const faceHollow =
    smoothstep(0.52, 0.96, z) *
    (1.0 - smoothstep(0.06, 0.44, Math.hypot(x * 1.18, (y - 0.08) * 1.12)));
  rz -= faceHollow * 0.34;

  // Deep vertical drapery pleats along lower cloak
  const drapeWave =
    Math.sin(Math.atan2(x, z) * 8.0 + y * 2.2) * 0.068 * smoothstep(0.45, -0.62, y);
  rx += drapeWave;
  rz += drapeWave * 0.7;

  const tailCurveZ = -Math.pow(lowerTaper, 1.9) * 0.28;
  out.set(x * rx, y * ry, z * rz + tailCurveZ);
  return out;
}

function getSpecterShroudTextureSet(maxAniso: number) {
  return getCharTex('specter-shroud-tex', () => {
    const W = 512;
    const H = 256;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    const rCan = document.createElement('canvas');
    const eCan = document.createElement('canvas');
    aCan.width = hCan.width = rCan.width = eCan.width = W;
    aCan.height = hCan.height = rCan.height = eCan.height = H;

    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const rCtx = rCan.getContext('2d')!;
    const eCtx = eCan.getContext('2d')!;
    const aImg = aCtx.createImageData(W, H);
    const hImg = hCtx.createImageData(W, H);
    const rImg = rCtx.createImageData(W, H);
    const eImg = eCtx.createImageData(W, H);

    const dir = new THREE.Vector3();
    const col = new THREE.Color();
    const emi = new THREE.Color();

    for (let py = 0; py < H; py++) {
      const v = 1.0 - py / (H - 1);
      const phi = (1.0 - v) * Math.PI;
      const sinPhi = Math.sin(phi);
      const cosPhi = Math.cos(phi);

      for (let px = 0; px < W; px++) {
        const u = px / (W - 1);
        const theta = u * Math.PI * 2.0;
        dir.set(-Math.cos(theta) * sinPhi, cosPhi, Math.sin(theta) * sinPhi).normalize();

        const warp = fbm2D(u * 10.0, v * 6.0, 2);
        const weave =
          (Math.sin(u * 170.0) * 0.5 + 0.5) * 0.35 +
          (Math.sin(v * 95.0) * 0.5 + 0.5) * 0.35;
        const wispFlow = fbm2D(u * 20.0 + warp * 2.2, v * 9.0 - warp * 1.4, 2);
        const foldRipple = Math.sin((u * 14.0 + warp * 1.1) * Math.PI) * 0.5 + 0.5;

        const veinField = Math.abs(
          Math.sin((u * 11.0 + fbm2D(u * 14.0, v * 12.0, 2) * 3.8) * Math.PI),
        );
        const spiritVein =
          Math.exp(-Math.pow(veinField, 2.0) * 140.0) * smoothstep(0.32, 0.84, wispFlow);

        const faceVoid =
          smoothstep(0.6, 0.9, dir.z) *
          (1.0 - smoothstep(0.14, 0.44, Math.hypot(dir.x * 1.15, (dir.y - 0.08) * 1.15)));
        const bottomGlow = smoothstep(-0.24, -0.92, dir.y);
        const hoodEdgeGlow =
          Math.exp(
            -Math.pow(Math.hypot(dir.x * 1.15, (dir.y - 0.08) * 1.15) - 0.43, 2.0) * 150.0,
          ) * smoothstep(0.5, 0.85, dir.z);

        col
          .copy(COL_SPEC_ABYSS)
          .lerp(COL_SPEC_INDIGO, clamp(foldRipple * 0.55 + wispFlow * 0.35, 0, 1))
          .lerp(COL_SPEC_TEAL, clamp(bottomGlow * 0.45 + wispFlow * 0.1, 0, 1))
          .lerp(
            COL_SPEC_MIST,
            clamp(
              bottomGlow * bottomGlow * 0.36 + spiritVein * 0.45 + hoodEdgeGlow * 0.35,
              0,
              1,
            ),
          );

        col.multiplyScalar(lerp(0.82, 1.08, weave * 0.4 + foldRipple * 0.6));
        col.multiplyScalar(1.0 - faceVoid * 0.94);

        const emiStrength = clamp(
          (bottomGlow * bottomGlow * 0.42 + spiritVein * 0.65 + hoodEdgeGlow * 0.38) *
            (1.0 - faceVoid * 0.98),
          0.0,
          1.0,
        );
        emi.setRGB(
          lerp(0.04, 0.26, emiStrength) * emiStrength,
          lerp(0.42, 0.92, emiStrength) * emiStrength,
          lerp(0.58, 0.9, emiStrength) * emiStrength,
        );

        const idx = (py * W + px) * 4;
        aImg.data[idx] = Math.round(clamp(col.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(col.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(col.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        eImg.data[idx] = Math.round(clamp(emi.r, 0, 1) * 255);
        eImg.data[idx + 1] = Math.round(clamp(emi.g, 0, 1) * 255);
        eImg.data[idx + 2] = Math.round(clamp(emi.b, 0, 1) * 255);
        eImg.data[idx + 3] = 255;

        const hVal = clamp(foldRipple * 0.52 + wispFlow * 0.3 + weave * 0.18, 0, 1);
        const hb = Math.round(hVal * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;

        const roughVal = clamp(
          lerp(0.88, 0.24, clamp(bottomGlow * 0.7 + spiritVein, 0, 1)),
          0.2,
          0.92,
        );
        const rb = Math.round(roughVal * 255);
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);
    eCtx.putImageData(eImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const emissiveMap = new THREE.CanvasTexture(eCan);
    emissiveMap.colorSpace = THREE.SRGBColorSpace;
    emissiveMap.anisotropy = maxAniso;
    const roughnessMap = new THREE.CanvasTexture(rCan);
    roughnessMap.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 1.55, maxAniso);
    return { map, normalMap, roughnessMap, emissiveMap };
  });
}

function attachSpecterClothShader(
  mat: THREE.MeshPhysicalMaterial,
  uniforms: SpecterShaderUniforms,
  clothStrength: number,
  phaseDarken: number,
): void {
  mat.userData.specterUniforms = uniforms;
  mat.customProgramCacheKey = () =>
    `specter-cloth-pbr-${clothStrength.toFixed(2)}-${phaseDarken.toFixed(2)}`;
  mat.onBeforeCompile = (shader) => {
    const u = (mat.userData.specterUniforms as SpecterShaderUniforms | undefined) ?? uniforms;
    shader.uniforms.uSpecTime = u.uTime;
    shader.uniforms.uSpecFlight = u.uFlight;
    shader.uniforms.uSpecCharge = u.uCharge;
    shader.uniforms.uSpecBurst = u.uBurst;

    shader.vertexShader =
      `uniform float uSpecTime;\nuniform float uSpecFlight;\nuniform float uSpecCharge;\nuniform float uSpecBurst;\nvarying vec3 vSpecLocal;\nvarying vec3 vSpecViewNorm;\nvarying vec3 vSpecViewPos;\n` +
      shader.vertexShader;

    shader.vertexShader = shader.vertexShader.replace(
      '#include <begin_vertex>',
      `
      #include <begin_vertex>
      vSpecLocal = position;
      float hemMask = smoothstep(0.28, -1.05, position.y);
      float clothFreq = 3.2 + uSpecFlight * 3.8 + uSpecBurst * 5.2;
      float w1 = sin(position.y * 6.2 - uSpecTime * clothFreq + position.x * 4.4);
      float w2 = cos(position.z * 6.8 - uSpecTime * (clothFreq * 1.37) - position.y * 3.6);
      float wAmp = (0.045 + uSpecFlight * 0.055 + uSpecCharge * 0.048 + uSpecBurst * 0.095) * ${clothStrength.toFixed(3)} * hemMask;
      transformed.x += (w1 * 0.65 + w2 * 0.35) * wAmp;
      transformed.z += (w2 * 0.72 - w1 * 0.28) * wAmp - (uSpecFlight * 0.22 + uSpecBurst * 0.16) * ${clothStrength.toFixed(3)} * hemMask;
      transformed.y += sin(position.x * 7.2 + uSpecTime * 5.1) * 0.024 * wAmp;
      `,
    );

    shader.vertexShader = shader.vertexShader.replace(
      '#include <project_vertex>',
      `
      #include <project_vertex>
      vSpecViewNorm = normalize(normalMatrix * objectNormal);
      vSpecViewPos = -mvPosition.xyz;
      `,
    );

    shader.fragmentShader =
      `uniform float uSpecTime;\nuniform float uSpecFlight;\nuniform float uSpecCharge;\nuniform float uSpecBurst;\nvarying vec3 vSpecLocal;\nvarying vec3 vSpecViewNorm;\nvarying vec3 vSpecViewPos;\n` +
      shader.fragmentShader;

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <color_fragment>',
      `
      #include <color_fragment>
      float abyssPhase = clamp(uSpecCharge * 0.85 + uSpecBurst * 0.75, 0.0, 0.92);
      diffuseColor.rgb *= mix(1.0, ${1.0 - 0.76 * phaseDarken}, abyssPhase);
      `,
    );

    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <emissivemap_fragment>',
      `
      #include <emissivemap_fragment>
      vec3 specN = normalize(vSpecViewNorm);
      vec3 specV = normalize(vSpecViewPos);
      float ndvSpec = abs(dot(specN, specV));
      float specFresnel = pow(max(0.0, 1.0 - ndvSpec), 4.2);
      float veinWave = 0.5 + 0.5 * sin(vSpecLocal.y * 13.0 - uSpecTime * (3.6 + uSpecBurst * 5.0) + sin(vSpecLocal.x * 7.5 + uSpecTime * 1.4) * 1.8);
      float veinFilament = pow(veinWave, 6.0) * smoothstep(0.18, -0.95, vSpecLocal.y);
      float hemBurn = smoothstep(-0.46, -1.04, vSpecLocal.y);
      float phaseEnergy = clamp(0.16 + uSpecFlight * 0.28 + uSpecCharge * 0.95 + uSpecBurst * 1.25, 0.14, 2.2);
      vec3 rimCyan = vec3(0.10, 0.88, 0.86);
      vec3 rimViolet = vec3(0.52, 0.18, 0.96);
      vec3 specRimCol = mix(rimCyan, rimViolet, clamp(uSpecCharge * 0.65 + (1.0 - hemBurn) * 0.45, 0.0, 1.0));
      totalEmissiveRadiance += specRimCol * (specFresnel * 0.62 + veinFilament * 0.58 + hemBurn * 0.22) * phaseEnergy;
      `,
    );
  };
}

function createSpecterHeroRig(
  maxAniso: number,
  isSoftwareGl: boolean,
  shareAllMaterials: boolean,
): CharacterHeroRig {
  const root = new THREE.Group();
  const shroudTex = getSpecterShroudTextureSet(maxAniso);
  const eyeTex = createPhotorealEyeTexture(
    'specter',
    maxAniso,
    0x034d5e,
    0x1ee6dc,
    0xeaffff,
    'round',
    0.148,
  );

  const specterUniforms: SpecterShaderUniforms = {
    uTime: { value: 0 },
    uFlight: { value: 0 },
    uCharge: { value: 0 },
    uBurst: { value: 0 },
  };

  const silverMat = getCharMaterial(
    'specter-silver',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x7a889e,
        roughness: 0.34,
        metalness: 0.9,
        clearcoat: 0.32,
        envMapIntensity: 1.15,
      }),
  );
  const soulGemMat = getCharMaterial(
    'specter-gem',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x52fff0,
        emissive: new THREE.Color(0x28f0df),
        emissiveIntensity: 1.35,
        roughness: 0.06,
        metalness: 0.08,
        clearcoat: 1.0,
      }),
    true,
  );
  const shroudMat = getCharMaterial(
    'specter-shroud',
    shareAllMaterials,
    () => {
      const m = new THREE.MeshPhysicalMaterial({
        map: shroudTex.map,
        normalMap: shroudTex.normalMap,
        normalScale: new THREE.Vector2(1.45, 1.45),
        roughnessMap: shroudTex.roughnessMap,
        emissive: new THREE.Color(0x1db8b0),
        emissiveMap: shroudTex.emissiveMap,
        emissiveIntensity: 0.24,
        roughness: 0.86,
        metalness: 0.06,
        sheen: 0.58,
        sheenRoughness: 0.62,
        sheenColor: new THREE.Color(0x234c6b),
        envMapIntensity: 0.72,
      });
      attachSpecterClothShader(m, specterUniforms, 1.0, 1.0);
      return m;
    },
    true,
  );
  const ectoMat = getCharMaterial(
    'specter-ecto',
    shareAllMaterials,
    () => {
      const m = new THREE.MeshPhysicalMaterial({
        map: shroudTex.map,
        normalMap: shroudTex.normalMap,
        normalScale: new THREE.Vector2(1.1, 1.1),
        roughnessMap: shroudTex.roughnessMap,
        emissive: new THREE.Color(0x1db8b0),
        emissiveMap: shroudTex.emissiveMap,
        emissiveIntensity: 0.22,
        roughness: 0.62,
        clearcoat: 0.35,
        clearcoatRoughness: 0.28,
      });
      attachSpecterClothShader(m, specterUniforms, 0.35, 0.8);
      return m;
    },
    true,
  );
  if (!shareAllMaterials) {
    attachSpecterClothShader(shroudMat, specterUniforms, 1.0, 1.0);
    attachSpecterClothShader(ectoMat, specterUniforms, 0.35, 0.8);
  }

  const cowlVoidMat = getCharMaterial(
    'specter-cowl-void',
    shareAllMaterials,
    () =>
      new THREE.MeshStandardMaterial({
        color: 0x03050a,
        roughness: 0.96,
        metalness: 0.0,
      }),
  );
  const glowTipMat = getCharMaterial(
    'specter-glowtip',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x7efcf0,
        emissive: new THREE.Color(0x36f5e5),
        emissiveIntensity: 0.92,
        roughness: 0.16,
        clearcoat: 0.95,
        transparent: true,
        opacity: 0.92,
      }),
    true,
  );
  const eyeMat = getCharMaterial(
    'specter-eye',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: eyeTex,
        emissive: new THREE.Color(0x52fff0),
        emissiveMap: eyeTex,
        emissiveIntensity: 1.45,
        roughness: 0.04,
        metalness: 0.0,
        clearcoat: 1.0,
        clearcoatRoughness: 0.02,
        envMapIntensity: 1.35,
      }),
    true,
  );
  const browGlowMat = getCharMaterial(
    'specter-browglow',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x9cfef6,
        emissive: new THREE.Color(0x42f5e6),
        emissiveIntensity: 1.05,
        roughness: 0.22,
      }),
    true,
  );
  const eyeAuraMat = getCharMaterial(
    'specter-eye-aura',
    shareAllMaterials,
    () =>
      new THREE.MeshBasicMaterial({
        color: 0x4df5e8,
        transparent: true,
        opacity: 0.14,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
  );
  const tetherMat = getCharMaterial(
    'specter-tether',
    shareAllMaterials,
    () =>
      new THREE.MeshBasicMaterial({
        color: 0x3adbd0,
        transparent: true,
        opacity: 0.32,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
  );
  const darkShardMat = getCharMaterial(
    'specter-shard-obsidian',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x161b2e,
        roughness: 0.22,
        metalness: 0.82,
        clearcoat: 0.75,
        envMapIntensity: 1.25,
      }),
  );

  // Subtle Lower-Hem Ectoplasm Mist Corona (never wraps the hood in a glowing sphere)
  const auraShaderMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: specterUniforms.uTime,
      uCharge: specterUniforms.uCharge,
      uBurst: specterUniforms.uBurst,
    },
    vertexShader: /* glsl */ `
      uniform float uTime;
      uniform float uBurst;
      varying vec3 vNormView;
      varying vec3 vViewPos;
      varying vec3 vLocal;
      void main() {
        vLocal = position;
        float hemMask = smoothstep(0.2, -1.0, position.y);
        float ripple = sin(position.y * 7.5 - uTime * 4.8 + position.x * 4.0) * 0.032 * hemMask * (1.0 + uBurst * 1.8);
        vec3 p = position + normal * ripple;
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        vViewPos = -mv.xyz;
        vNormView = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uCharge;
      uniform float uBurst;
      varying vec3 vNormView;
      varying vec3 vViewPos;
      varying vec3 vLocal;
      void main() {
        float lowerMask = smoothstep(0.18, -0.92, vLocal.y);
        float ndv = abs(dot(normalize(vNormView), normalize(vViewPos)));
        float rimMask = pow(max(0.0, 1.0 - ndv), 4.2) * smoothstep(0.0, 0.24, ndv);
        float wispA = 0.5 + 0.5 * sin(vLocal.y * 9.0 - uTime * 5.5 + vLocal.x * 6.0);
        float wispB = 0.5 + 0.5 * cos(vLocal.z * 8.0 - uTime * 4.1 - vLocal.y * 7.0);
        float mist = wispA * wispB;
        float energy = 0.16 * lowerMask + uCharge * 0.85 + uBurst * 1.05;
        float intensity = rimMask * mist * energy;
        if (intensity < 0.015) discard;
        vec3 col = mix(vec3(0.12, 0.88, 0.84), vec3(0.54, 0.22, 0.98), clamp(uCharge * 0.7 + (1.0 - wispA) * 0.4, 0.0, 1.0));
        gl_FragColor = vec4(col * 1.35, clamp(intensity, 0.0, 0.68));
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.FrontSide,
  });

  // 1. Manto espectral esculpido con desplazamiento GPU de tela en tiempo real
  const uVec = new THREE.Vector3();
  const dVec = new THREE.Vector3();
  const bodyGeo = getCharGeo('specter-body-geo', () => {
    const g = new THREE.SphereGeometry(1.0, 52, 38);
    const pos = g.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      uVec.set(pos.getX(i), pos.getY(i), pos.getZ(i)).normalize();
      deformSpecterBodyPoint(uVec, dVec);
      pos.setXYZ(i, dVec.x, dVec.y, dVec.z);
    }
    g.computeVertexNormals();
    return g;
  });
  const bodyMesh = new THREE.Mesh(bodyGeo, shroudMat);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  root.add(bodyMesh);

  const auraMesh = new THREE.Mesh(bodyGeo, auraShaderMat);
  auraMesh.scale.setScalar(1.055);
  auraMesh.renderOrder = 3;
  root.add(auraMesh);

  // 2. Capucha articulada (hoodPivot) + ojos abisales + cuello sombrío sin sonrisa de juguete
  const hoodPivot = new THREE.Group();
  root.add(hoodPivot);

  const hoodRimGeo = getCharGeo('specter-hoodrim', () => {
    const c = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.36, -0.34, 0.72),
      new THREE.Vector3(-0.56, 0.14, 0.68),
      new THREE.Vector3(-0.32, 0.6, 0.8),
      new THREE.Vector3(0.0, 0.68, 0.88),
      new THREE.Vector3(0.32, 0.6, 0.8),
      new THREE.Vector3(0.56, 0.14, 0.68),
      new THREE.Vector3(0.36, -0.34, 0.72),
    ]);
    return buildSculptedTubeGeometry(
      c,
      30,
      14,
      1,
      (t, _th, cT, sT) => {
        const topPeak = Math.sin(t * Math.PI);
        const r = lerp(0.065, 0.105, topPeak);
        return { nOff: r * 0.9 * cT, bOff: r * 1.12 * sT };
      },
      true,
      true,
    ).geo;
  });
  const hoodRim = new THREE.Mesh(hoodRimGeo, shroudMat);
  hoodRim.castShadow = true;
  hoodPivot.add(hoodRim);

  // Dark recessed abyssal cowl collar & subtle flickering soul-embers inside hood darkness
  const cowlShadowGeo = getCharGeo('specter-cowl-shadow', () => {
    const c = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.34, -0.26, 0.7),
      new THREE.Vector3(-0.16, -0.17, 0.77),
      new THREE.Vector3(0.0, -0.14, 0.79),
      new THREE.Vector3(0.16, -0.17, 0.77),
      new THREE.Vector3(0.34, -0.26, 0.7),
    ]);
    return buildSculptedTubeGeometry(
      c,
      16,
      10,
      1,
      (t, _th, cT, sT) => {
        const mid = Math.sin(t * Math.PI);
        const r = lerp(0.042, 0.088, mid);
        return { nOff: r * 1.1 * cT, bOff: r * 0.85 * sT };
      },
      true,
      true,
    ).geo;
  });
  const cowlCollar = new THREE.Mesh(cowlShadowGeo, cowlVoidMat);
  hoodPivot.add(cowlCollar);

  const emberMawGroup = new THREE.Group();
  emberMawGroup.position.set(0, -0.08, 0.74);
  const emberGeo = getCharGeo('specter-maw-ember', () => new THREE.OctahedronGeometry(0.022, 0));
  for (let i = 0; i < 5; i++) {
    const off = (i - 2) * 0.068;
    const emb = new THREE.Mesh(emberGeo, browGlowMat);
    emb.position.set(off, -Math.abs(off) * 0.38, 0.02 - Math.abs(off) * 0.12);
    emb.scale.set(0.75, 1.35, 0.65);
    emberMawGroup.add(emb);
  }
  hoodPivot.add(emberMawGroup);

  // Brushed dark-silver mantle shoulder pauldrons & pins
  const pauldronGeo = getCharGeo('specter-pauldron', () => {
    const g = new THREE.SphereGeometry(0.24, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.52);
    g.scale(1.15, 0.72, 1.28);
    return g;
  });
  for (let s = -1; s <= 1; s += 2) {
    const pauldron = new THREE.Mesh(pauldronGeo, silverMat);
    pauldron.position.set(s * 0.74, 0.24, 0.08);
    pauldron.rotation.set(0.18, s * 0.22, -s * 0.62);
    pauldron.castShadow = true;
    root.add(pauldron);
  }

  const claspGroup = new THREE.Group();
  claspGroup.position.set(0, -0.4, 0.83);
  claspGroup.rotation.x = 0.24;
  const claspRing = new THREE.Mesh(
    getCharGeo('specter-clasp-ring', () => new THREE.TorusGeometry(0.11, 0.024, 10, 20)),
    silverMat,
  );
  claspRing.castShadow = true;
  claspGroup.add(claspRing);
  const claspGem = new THREE.Mesh(
    getCharGeo('specter-clasp-gem', () => new THREE.OctahedronGeometry(0.082, 0)),
    soulGemMat,
  );
  claspGem.scale.set(0.85, 1.15, 0.55);
  claspGroup.add(claspGem);
  root.add(claspGroup);

  // 3. Ojos luminosos & cejas espectrales dentro de hoodPivot
  const lidMat = getCharMaterial(
    'specter-lid',
    shareAllMaterials,
    () => new THREE.MeshStandardMaterial({ color: 0x050811, roughness: 0.92 }),
  );
  const makeSpecterEye = (side: -1 | 1): HeroEyeRig => {
    const eyeRoot = new THREE.Group();
    eyeRoot.position.set(side * 0.275, 0.155, 0.775);
    eyeRoot.rotation.y = side * 0.15;
    eyeRoot.rotation.x = -0.02;

    const eyeballPivot = new THREE.Group();
    eyeRoot.add(eyeballPivot);
    const EYE_R = 0.178;
    eyeballPivot.add(new THREE.Mesh(createFrontMappedEyeballGeometry(EYE_R, 24), eyeMat));

    const upperLidPivot = new THREE.Group();
    upperLidPivot.rotation.z = -side * 0.28;
    const upperLid = new THREE.Mesh(
      getCharGeo('specter-ulid', () =>
        new THREE.SphereGeometry(EYE_R * 1.06, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.48),
      ),
      lidMat,
    );
    upperLid.rotation.x = -0.44;
    upperLidPivot.add(upperLid);
    eyeRoot.add(upperLidPivot);

    const lowerLidPivot = new THREE.Group();
    const lowerLid = new THREE.Mesh(
      getCharGeo('specter-llid', () =>
        new THREE.SphereGeometry(
          EYE_R * 1.05,
          18,
          10,
          0,
          Math.PI * 2,
          Math.PI * 0.6,
          Math.PI * 0.4,
        ),
      ),
      lidMat,
    );
    lowerLid.rotation.x = 0.36;
    lowerLidPivot.add(lowerLid);
    eyeRoot.add(lowerLidPivot);

    const glowAura = new THREE.Mesh(
      getCharGeo('specter-eye-aura-geo', () => new THREE.SphereGeometry(EYE_R * 1.24, 14, 10)),
      eyeAuraMat,
    );
    eyeRoot.add(glowAura);

    return { eyeRoot, eyeballPivot, upperLidPivot, lowerLidPivot };
  };
  const leftEye = makeSpecterEye(-1);
  const rightEye = makeSpecterEye(1);
  hoodPivot.add(leftEye.eyeRoot);
  hoodPivot.add(rightEye.eyeRoot);

  const brows = new THREE.Group();
  for (let side = -1; side <= 1; side += 2) {
    const bGeo = getCharGeo(`specter-brow-${side}`, () => {
      const bCurve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(side * 0.08, 0.24, 0.93),
        new THREE.Vector3(side * 0.28, 0.36, 0.9),
        new THREE.Vector3(side * 0.52, 0.44, 0.72),
      );
      return buildSculptedTubeGeometry(
        bCurve,
        12,
        8,
        1,
        (t, _th, cT, sT) => {
          const r = lerp(0.032, 0.004, Math.pow(t, 0.9));
          return { nOff: r * 0.7 * cT, bOff: r * 1.1 * sT };
        },
        true,
        true,
      ).geo;
    });
    brows.add(new THREE.Mesh(bGeo, browGlowMat));
  }
  hoodPivot.add(brows);

  // 4. Cola espectral en espiral + 7 jirones con shader de tela vivo
  const tailGroup = new THREE.Group();
  tailGroup.position.set(0, -0.78, -0.1);
  const mainTailGeo = getCharGeo('specter-maintail', () => {
    const c = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.0, 0.14, 0.0),
      new THREE.Vector3(0.04, -0.2, -0.12),
      new THREE.Vector3(-0.08, -0.52, -0.34),
      new THREE.Vector3(0.14, -0.7, -0.62),
    ]);
    return buildSculptedTubeGeometry(
      c,
      20,
      14,
      1,
      (t, _th, cT, sT) => {
        const r = lerp(0.32, 0.015, Math.pow(t, 0.85));
        return { nOff: r * 1.02 * cT, bOff: r * 0.92 * sT };
      },
      true,
      true,
    ).geo;
  });
  tailGroup.add(new THREE.Mesh(mainTailGeo, shroudMat));

  const tatterRibbons: THREE.Group[] = [];
  for (let i = 0; i < 7; i++) {
    const ang = (i / 7) * Math.PI * 2.0 + 0.3;
    const rPivot = new THREE.Group();
    rPivot.position.set(Math.cos(ang) * 0.42, 0.16, Math.sin(ang) * 0.36);

    const rGeo = getCharGeo(`specter-ribbon-${i}`, () => {
      const rCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(Math.cos(ang) * 0.1, -0.26, Math.sin(ang) * 0.08 - 0.06),
        new THREE.Vector3(Math.cos(ang) * 0.16, -0.54, Math.sin(ang) * 0.1 - 0.22),
      ]);
      return buildSculptedTubeGeometry(
        rCurve,
        14,
        8,
        1,
        (t, _th, cT, sT) => {
          const r = lerp(0.085, 0.004, Math.pow(t, 0.85));
          return { nOff: r * 1.25 * cT, bOff: r * 0.42 * sT };
        },
        false,
        true,
      ).geo;
    });
    rPivot.add(new THREE.Mesh(rGeo, shroudMat));
    rPivot.userData.phase = i * 0.95;
    tailGroup.add(rPivot);
    tatterRibbons.push(rPivot);
  }
  root.add(tailGroup);

  // 5. Brazos multi-articulados (hombro -> codo -> muñeca -> dedos articulados + cadena colgante)
  const makeSpecterArm = (side: -1 | 1) => {
    const armPivot = new THREE.Group();
    armPivot.position.set(side * 0.82, -0.02, 0.18);

    const tetherGeo = getCharGeo(`specter-tether-v2-${side}`, () => {
      const tetherCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(-side * 0.08, 0.04, -0.04),
        new THREE.Vector3(side * 0.08, -0.04, 0.04),
        new THREE.Vector3(side * 0.18, -0.14, 0.08),
      ]);
      return new THREE.TubeGeometry(tetherCurve, 10, 0.022, 8, false);
    });
    armPivot.add(new THREE.Mesh(tetherGeo, tetherMat));

    const elbowPivot = new THREE.Group();
    elbowPivot.position.set(side * 0.18, -0.14, 0.08);
    armPivot.add(elbowPivot);

    const forearmCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(side * 0.06, -0.12, 0.08),
      new THREE.Vector3(0, -0.2, 0.24),
      new THREE.Vector3(-side * 0.06, -0.2, 0.4),
    ]);
    const frames = computeTubeFrames(forearmCurve, 18);
    const fGeo = getCharGeo(`specter-forearm-v2-${side}`, () =>
      buildSculptedTubeGeometry(
        forearmCurve,
        18,
        14,
        side,
        (t, _th, cT, sT) => {
          const cuffFlare = Math.exp(-Math.pow((t - 0.18) / 0.18, 2.0)) * 0.042;
          const r = lerp(0.095, 0.056, t) + cuffFlare;
          return { nOff: r * 0.94 * cT, bOff: r * 1.06 * sT };
        },
        true,
        true,
      ).geo,
    );
    const fMesh = new THREE.Mesh(fGeo, ectoMat);
    fMesh.castShadow = true;
    elbowPivot.add(fMesh);

    // Wrist iron shackle + 3 dangling pendulum chain links
    const cuffFr = frames[Math.round(frames.length * 0.74)];
    const shackle = new THREE.Mesh(
      getCharGeo('specter-shackle', () => new THREE.TorusGeometry(0.072, 0.015, 10, 18)),
      silverMat,
    );
    shackle.position.copy(cuffFr.center);
    shackle.rotation.set(0.35, -side * 0.4, 0.2);
    shackle.castShadow = true;
    elbowPivot.add(shackle);

    const chainPivot = new THREE.Group();
    chainPivot.position.copy(cuffFr.center).add(new THREE.Vector3(0, -0.065, 0));
    const linkGeo = getCharGeo('specter-chain-link', () => new THREE.TorusGeometry(0.034, 0.009, 8, 14));
    for (let l = 0; l < 3; l++) {
      const link = new THREE.Mesh(linkGeo, silverMat);
      link.scale.set(0.72, 1.25, 0.85);
      link.position.y = -l * 0.058;
      link.rotation.y = (l % 2) * (Math.PI * 0.48);
      link.castShadow = true;
      chainPivot.add(link);
    }
    elbowPivot.add(chainPivot);

    const endFr = frames[frames.length - 1];
    const handPivot = new THREE.Group();
    handPivot.position.copy(endFr.center);
    handPivot.rotation.set(0.14, -side * 0.24, side * 0.14);
    elbowPivot.add(handPivot);

    const palm = new THREE.Mesh(
      getCharGeo('specter-palm', () => new THREE.SphereGeometry(0.068, 12, 10)),
      ectoMat,
    );
    palm.scale.set(1.05, 0.56, 1.32);
    palm.position.set(0, 0, 0.045);
    handPivot.add(palm);

    const claws: THREE.Group[] = [];
    const fAngles = [-0.52, -0.18, 0.18, 0.52];
    const fLens = [0.145, 0.18, 0.172, 0.138];
    for (let f = 0; f < 4; f++) {
      const ang = fAngles[f] * side;
      const len = fLens[f];
      const clawPivot = new THREE.Group();
      clawPivot.position.set(Math.sin(ang) * 0.055, -0.005, 0.078);
      clawPivot.rotation.y = ang * 0.65;
      const digGeo = getCharGeo(`specter-digit-v2-${f}`, () => {
        const fCurve = new THREE.CatmullRomCurve3([
          new THREE.Vector3(0, 0, 0),
          new THREE.Vector3(0, 0.018, len * 0.52),
          new THREE.Vector3(0, -0.036, len),
        ]);
        return buildSculptedTubeGeometry(
          fCurve,
          8,
          8,
          1,
          (t, _th, cT, sT) => {
            const r = lerp(0.018, 0.003, Math.pow(t, 0.78));
            return { nOff: r * cT, bOff: r * sT };
          },
          false,
          true,
        ).geo;
      });
      clawPivot.add(new THREE.Mesh(digGeo, glowTipMat));
      handPivot.add(clawPivot);
      claws.push(clawPivot);
    }
    return { armPivot, elbowPivot, handPivot, claws, chainPivot };
  };
  const armL = makeSpecterArm(-1);
  const armR = makeSpecterArm(1);
  root.add(armL.armPivot);
  root.add(armR.armPivot);

  // 6. Tres Filacterias Rúnicas de Alma orbitando (cristales oscuros + núcleo etéreo + aro)
  const wispOrbitGroup = new THREE.Group();
  const wispOrbs: THREE.Group[] = [];
  const shardCageGeo = getCharGeo('specter-phylactery-cage', () => new THREE.OctahedronGeometry(0.088, 0));
  const wispCoreGeo = getCharGeo('specter-wisp-core-v2', () => new THREE.OctahedronGeometry(0.044, 0));
  const wispRingGeo = getCharGeo('specter-phylactery-ring', () => new THREE.TorusGeometry(0.115, 0.009, 8, 22));
  for (let i = 0; i < 3; i++) {
    const wGroup = new THREE.Group();
    const cage = new THREE.Mesh(shardCageGeo, darkShardMat);
    cage.scale.set(0.68, 1.45, 0.68);
    cage.rotation.z = 0.25;
    wGroup.add(cage);
    const core = new THREE.Mesh(wispCoreGeo, soulGemMat);
    core.scale.set(0.85, 1.35, 0.85);
    wGroup.add(core);
    const ring = new THREE.Mesh(wispRingGeo, silverMat);
    ring.rotation.set(0.85, i * 0.7, 0.3);
    wGroup.add(ring);
    wGroup.userData.offset = (i / 3) * Math.PI * 2.0;
    wGroup.userData.radius = 1.24 + (i % 2) * 0.14;
    wGroup.userData.height = -0.12 + i * 0.3;
    wispOrbitGroup.add(wGroup);
    wispOrbs.push(wGroup);
  }
  root.add(wispOrbitGroup);

  let specLight: THREE.PointLight | undefined;
  if (!shareAllMaterials && !isSoftwareGl) {
    specLight = new THREE.PointLight(0x36f5e5, 1.35, 4.2);
    specLight.position.set(0, 0.05, 0.95);
    root.add(specLight);
  }

  const specterSpring: SpecterSpringState = {
    pitch: 0,
    pitchVel: 0,
    roll: 0,
    rollVel: 0,
    armSpread: 0.08,
    armSpreadVel: 0,
    elbowFlex: 0.15,
    elbowFlexVel: 0,
    clawCurl: 0.15,
    clawCurlVel: 0,
    chainL: 0,
    chainVelL: 0,
    chainR: 0,
    chainVelR: 0,
    prevSpeed: 0,
  };

  return {
    kind: 'specter',
    root,
    leftEye,
    rightEye,
    brows,
    leftArm: armL.armPivot,
    rightArm: armR.armPivot,
    tailGroup,
    tatterRibbons,
    wispOrbs,
    wispOrbitGroup,
    claspGroup,
    auraMesh,
    auraShaderMat,
    hoodPivot,
    armElbowL: armL.elbowPivot,
    armElbowR: armR.elbowPivot,
    handPivotL: armL.handPivot,
    handPivotR: armR.handPivot,
    clawsL: armL.claws,
    clawsR: armR.claws,
    chainPivotL: armL.chainPivot,
    chainPivotR: armR.chainPivot,
    emberMawGroup,
    shroudMat,
    specterUniforms,
    specterSpring,
    specLight,
  };
}

// =========================================================================
// PERSONAJE 5: ZEUS AAA — "DIOS DEL TRUENO OLÍMPICO" ('zeus')
// =========================================================================
const COL_ZEUS_SKIN_BASE = new THREE.Color(0xc98b63);
const COL_ZEUS_SKIN_WARM = new THREE.Color(0xdc9d75);
const COL_ZEUS_SKIN_SHADE = new THREE.Color(0x955c3e);
const COL_ZEUS_TOGA = new THREE.Color(0xebe7dc);
const COL_ZEUS_GOLD = new THREE.Color(0xdba93a);

function deformZeusBodyPoint(u: THREE.Vector3, out: THREE.Vector3): THREE.Vector3 {
  const x = u.x;
  const y = u.y;
  const z = u.z;
  let rx = 1.03;
  let ry = 1.06;
  let rz = 0.98;

  const chestBand =
    (1.0 - smoothstep(0.08, 0.52, Math.abs(y + 0.08))) * smoothstep(-0.2, 0.85, z);
  rx += chestBand * 0.11;
  rz += chestBand * 0.1;

  const crown = smoothstep(0.45, 0.98, y);
  rx -= crown * 0.13;
  rz -= crown * 0.08;

  const brow =
    (1.0 - smoothstep(0.04, 0.19, Math.hypot(Math.abs(x) - 0.28, y - 0.36))) *
    smoothstep(0.55, 0.94, z);
  rz += brow * 0.068;

  const eyeSocket =
    (1.0 - smoothstep(0.04, 0.17, Math.hypot(Math.abs(x) - 0.28, y - 0.22))) *
    smoothstep(0.62, 0.95, z);
  rz -= eyeSocket * 0.075;

  const cheek =
    (1.0 - smoothstep(0.05, 0.22, Math.hypot(Math.abs(x) - 0.4, y - 0.08))) *
    smoothstep(0.52, 0.92, z);
  rx += cheek * 0.05;
  rz += cheek * 0.05;

  ry -= smoothstep(-0.75, -1.0, y) * 0.06;
  out.set(x * rx, y * ry, z * rz);
  return out;
}

function getZeusSkinAndTogaTextureSet(maxAniso: number) {
  return getCharTex('zeus-body-tex', () => {
    const W = 512;
    const H = 256;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    const rCan = document.createElement('canvas');
    aCan.width = hCan.width = rCan.width = W;
    aCan.height = hCan.height = rCan.height = H;

    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const rCtx = rCan.getContext('2d')!;
    const aImg = aCtx.createImageData(W, H);
    const hImg = hCtx.createImageData(W, H);
    const rImg = rCtx.createImageData(W, H);

    const dir = new THREE.Vector3();
    const col = new THREE.Color();
    const colCrimson = new THREE.Color(0x6b1722);
    const colRosy = new THREE.Color(0xd8836c);

    for (let py = 0; py < H; py++) {
      const v = 1.0 - py / (H - 1);
      const phi = (1.0 - v) * Math.PI;
      const sinPhi = Math.sin(phi);
      const cosPhi = Math.cos(phi);

      for (let px = 0; px < W; px++) {
        const u = px / (W - 1);
        const theta = u * Math.PI * 2.0;
        dir.set(-Math.cos(theta) * sinPhi, cosPhi, Math.sin(theta) * sinPhi).normalize();

        const poreNoise = fbm2D(u * 62.0, v * 40.0, 2);
        const skinTone = fbm2D(u * 14.0, v * 10.0, 2);
        const cheekRosy =
          (1.0 - smoothstep(0.08, 0.36, Math.hypot(Math.abs(dir.x) - 0.36, dir.y - 0.08))) *
          smoothstep(0.55, 0.92, dir.z);

        col
          .copy(COL_ZEUS_SKIN_BASE)
          .lerp(COL_ZEUS_SKIN_WARM, smoothstep(0.32, 0.78, skinTone) * 0.65)
          .lerp(COL_ZEUS_SKIN_SHADE, (1.0 - smoothstep(-0.35, 0.65, dir.y)) * 0.22);
        col.lerp(colRosy, cheekRosy * 0.34);
        col.multiplyScalar(lerp(0.94, 1.04, poreNoise));

        let hVal = clamp(0.45 + poreNoise * 0.25 + skinTone * 0.15, 0, 1);
        let roughVal = clamp(lerp(0.58, 0.42, poreNoise), 0.38, 0.68);

        const togaLine = -0.26 + dir.x * 0.24 - dir.z * 0.06;
        const isToga = smoothstep(togaLine + 0.035, togaLine - 0.035, dir.y);
        if (isToga > 0.01) {
          const linenWeave =
            (Math.sin(u * 190.0) * 0.5 + 0.5) * 0.5 +
            (Math.sin(v * 110.0) * 0.5 + 0.5) * 0.5;
          const drapeFold = Math.sin((u * 18.0 + dir.y * 3.2) * Math.PI) * 0.5 + 0.5;

          const bandDist = Math.abs(dir.y - (togaLine - 0.095));
          const isTrim = 1.0 - smoothstep(0.042, 0.056, bandDist);
          const gx = (((u * 42.0) % 1.0) + 1.0) % 1.0;
          const gy = clamp((dir.y - (togaLine - 0.145)) / 0.1, 0, 1);
          const meander =
            (gx > 0.18 && gx < 0.82 && (gy < 0.22 || gy > 0.78)) ||
            (gx > 0.18 && gx < 0.34 && gy > 0.22 && gy < 0.65) ||
            (gx > 0.66 && gx < 0.82 && gy > 0.35 && gy < 0.78)
              ? 1.0
              : 0.0;

          const togaCol = COL_ZEUS_TOGA
            .clone()
            .multiplyScalar(lerp(0.84, 1.05, drapeFold * 0.75 + linenWeave * 0.25));
          if (isTrim > 0.02) {
            const trimCol = colCrimson.clone().lerp(COL_ZEUS_GOLD, meander * 0.95);
            togaCol.lerp(trimCol, isTrim);
          }
          col.lerp(togaCol, isToga);
          hVal = lerp(
            hVal,
            clamp(drapeFold * 0.65 + linenWeave * 0.22 + isTrim * meander * 0.16, 0, 1),
            isToga,
          );
          roughVal = lerp(roughVal, isTrim * meander > 0.4 ? 0.28 : 0.84, isToga);
        }

        const idx = (py * W + px) * 4;
        aImg.data[idx] = Math.round(clamp(col.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(col.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(col.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        const hb = Math.round(hVal * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;

        const rb = Math.round(clamp(roughVal, 0.22, 0.92) * 255);
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const roughnessMap = new THREE.CanvasTexture(rCan);
    roughnessMap.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 1.45, maxAniso);
    return { map, normalMap, roughnessMap };
  });
}

function getZeusHairTextureSet(maxAniso: number) {
  return getCharTex('zeus-hair-tex', () => {
    const S = 256;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    const rCan = document.createElement('canvas');
    aCan.width = hCan.width = rCan.width = S;
    aCan.height = hCan.height = rCan.height = S;

    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const rCtx = rCan.getContext('2d')!;
    const aImg = aCtx.createImageData(S, S);
    const hImg = hCtx.createImageData(S, S);
    const rImg = rCtx.createImageData(S, S);

    const cShadow = new THREE.Color(0x9ea8b8);
    const cSilver = new THREE.Color(0xe6ebf2);
    const cBright = new THREE.Color(0xffffff);
    const c = new THREE.Color();

    for (let py = 0; py < S; py++) {
      const v = py / (S - 1);
      for (let px = 0; px < S; px++) {
        const u = px / (S - 1);
        const wave = fbm2D(u * 8.0, v * 4.0, 2) * 0.8;
        const strandA = Math.sin((u * 54.0 + wave * 6.0) * Math.PI) * 0.5 + 0.5;
        const strandB = fbm2D(u * 40.0, v * 8.0, 2);
        const h = clamp(strandA * 0.55 + strandB * 0.45, 0, 1);

        c.copy(cShadow)
          .lerp(cSilver, smoothstep(0.18, 0.72, h))
          .lerp(cBright, smoothstep(0.68, 0.98, h) * 0.75);

        const idx = (py * S + px) * 4;
        aImg.data[idx] = Math.round(clamp(c.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(c.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(c.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        const hb = Math.round(h * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;

        const rb = Math.round(clamp(lerp(0.76, 0.36, h), 0.32, 0.82) * 255);
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const roughnessMap = new THREE.CanvasTexture(rCan);
    roughnessMap.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 1.8, maxAniso);
    return { map, normalMap, roughnessMap };
  });
}

function getHammeredGoldTextureSet(maxAniso: number) {
  return getCharTex('zeus-gold-tex', () => {
    const S = 256;
    const aCan = document.createElement('canvas');
    const hCan = document.createElement('canvas');
    const rCan = document.createElement('canvas');
    aCan.width = hCan.width = rCan.width = S;
    aCan.height = hCan.height = rCan.height = S;

    const aCtx = aCan.getContext('2d')!;
    const hCtx = hCan.getContext('2d')!;
    const rCtx = rCan.getContext('2d')!;
    const aImg = aCtx.createImageData(S, S);
    const hImg = hCtx.createImageData(S, S);
    const rImg = rCtx.createImageData(S, S);

    const cDeep = new THREE.Color(0x9e711d);
    const cGold = new THREE.Color(0xf0c14b);
    const c = new THREE.Color();

    for (let py = 0; py < S; py++) {
      const v = py / (S - 1);
      for (let px = 0; px < S; px++) {
        const u = px / (S - 1);
        const vor = voronoi2D(u * 14.0, v * 14.0, 14, 14);
        const dimple = smoothstep(0.0, 0.55, vor.d1);
        const patina = fbm2D(u * 18.0, v * 18.0, 2);
        const h = clamp(dimple * 0.65 + patina * 0.35, 0, 1);
        c.copy(cDeep).lerp(cGold, smoothstep(0.18, 0.85, h));

        const idx = (py * S + px) * 4;
        aImg.data[idx] = Math.round(clamp(c.r, 0, 1) * 255);
        aImg.data[idx + 1] = Math.round(clamp(c.g, 0, 1) * 255);
        aImg.data[idx + 2] = Math.round(clamp(c.b, 0, 1) * 255);
        aImg.data[idx + 3] = 255;

        const hb = Math.round(h * 255);
        hImg.data[idx] = hImg.data[idx + 1] = hImg.data[idx + 2] = hb;
        hImg.data[idx + 3] = 255;

        const rb = Math.round(clamp(lerp(0.46, 0.18, h), 0.16, 0.52) * 255);
        rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rb;
        rImg.data[idx + 3] = 255;
      }
    }
    aCtx.putImageData(aImg, 0, 0);
    hCtx.putImageData(hImg, 0, 0);
    rCtx.putImageData(rImg, 0, 0);

    const map = new THREE.CanvasTexture(aCan);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = maxAniso;
    const roughnessMap = new THREE.CanvasTexture(rCan);
    roughnessMap.anisotropy = maxAniso;
    const normalMap = heightCanvasToNormalTexture(hCan, 1.35, maxAniso);
    return { map, normalMap, roughnessMap };
  });
}

function createZeusHeroRig(
  maxAniso: number,
  isSoftwareGl: boolean,
  shareAllMaterials: boolean,
): CharacterHeroRig {
  const root = new THREE.Group();
  const bodyTex = getZeusSkinAndTogaTextureSet(maxAniso);
  const hairTex = getZeusHairTextureSet(maxAniso);
  const goldTex = getHammeredGoldTextureSet(maxAniso);
  const eyeTex = createPhotorealEyeTexture(
    'zeus',
    maxAniso,
    0x0e5ca8,
    0x4bc5ff,
    0xebfbff,
    'round',
    0.165,
  );

  const skinMat = getCharMaterial(
    'zeus-skin',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0xd0926a,
        normalMap: bodyTex.normalMap,
        normalScale: new THREE.Vector2(0.55, 0.55),
        roughness: 0.52,
        metalness: 0.0,
        clearcoat: 0.14,
        clearcoatRoughness: 0.45,
      }),
  );
  const hairMat = getCharMaterial(
    'zeus-hair',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: hairTex.map,
        normalMap: hairTex.normalMap,
        normalScale: new THREE.Vector2(1.15, 1.15),
        roughnessMap: hairTex.roughnessMap,
        roughness: 0.58,
        metalness: 0.05,
        clearcoat: 0.22,
        clearcoatRoughness: 0.36,
      }),
  );
  const goldMat = getCharMaterial(
    'zeus-gold',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: goldTex.map,
        normalMap: goldTex.normalMap,
        normalScale: new THREE.Vector2(0.9, 0.9),
        roughnessMap: goldTex.roughnessMap,
        roughness: 0.26,
        metalness: 0.9,
        clearcoat: 0.45,
        envMapIntensity: 1.35,
      }),
  );
  const bodyMat = getCharMaterial(
    'zeus-body',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: bodyTex.map,
        normalMap: bodyTex.normalMap,
        normalScale: new THREE.Vector2(1.15, 1.15),
        roughnessMap: bodyTex.roughnessMap,
        roughness: 0.62,
        metalness: 0.04,
        clearcoat: 0.14,
        clearcoatRoughness: 0.42,
        envMapIntensity: 0.78,
      }),
  );
  const eyeMat = getCharMaterial(
    'zeus-eye',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        map: eyeTex,
        emissive: new THREE.Color(0x52c8ff),
        emissiveMap: eyeTex,
        emissiveIntensity: 0.36,
        roughness: 0.05,
        metalness: 0.0,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
        envMapIntensity: 1.35,
      }),
    true,
  );
  const boltCoreMat = getCharMaterial(
    'zeus-bolt-core',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0xfff8d6,
        emissive: new THREE.Color(0xffd24a),
        emissiveIntensity: 1.45,
        roughness: 0.1,
        metalness: 0.35,
        clearcoat: 1.0,
      }),
    true,
  );
  const arcMat = getCharMaterial(
    'zeus-bolt-arc',
    shareAllMaterials,
    () =>
      new THREE.MeshBasicMaterial({
        color: 0x7ce8ff,
        transparent: true,
        opacity: 0.85,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    true,
  );
  const orbCoreMat = getCharMaterial(
    'zeus-orb-core',
    shareAllMaterials,
    () => new THREE.MeshBasicMaterial({ color: 0xe6f8ff }),
    true,
  );
  const orbHaloMat = getCharMaterial(
    'zeus-orb-halo',
    shareAllMaterials,
    () =>
      new THREE.MeshBasicMaterial({
        color: 0x52c8ff,
        transparent: true,
        opacity: 0.34,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    true,
  );
  const crimsonMat = getCharMaterial(
    'zeus-crimson',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x7b1420,
        roughness: 0.78,
        metalness: 0.02,
        clearcoat: 0.08,
        side: THREE.DoubleSide,
      }),
  );
  const leatherMat = getCharMaterial(
    'zeus-leather',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x452818,
        roughness: 0.52,
        metalness: 0.08,
        clearcoat: 0.22,
      }),
  );
  const cloudMat = getCharMaterial(
    'zeus-cloud',
    shareAllMaterials,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0xc2cde0,
        emissive: new THREE.Color(0x284a78),
        emissiveIntensity: 0.3,
        roughness: 0.88,
        metalness: 0.0,
        clearcoat: 0.05,
      }),
    true,
  );

  // 1. Cuerpo esculpido con toga griega
  const uVec = new THREE.Vector3();
  const dVec = new THREE.Vector3();
  const bodyGeo = getCharGeo('zeus-body-geo', () => {
    const g = new THREE.SphereGeometry(1.0, 50, 36);
    const pos = g.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      uVec.set(pos.getX(i), pos.getY(i), pos.getZ(i)).normalize();
      deformZeusBodyPoint(uVec, dVec);
      pos.setXYZ(i, dVec.x, dVec.y, dVec.z);
    }
    g.computeVertexNormals();
    return g;
  });
  const bodyMesh = new THREE.Mesh(bodyGeo, bodyMat);
  bodyMesh.castShadow = true;
  bodyMesh.receiveShadow = true;
  root.add(bodyMesh);

  // Nariz griega aguileña
  const noseGroup = new THREE.Group();
  noseGroup.position.set(0, 0.115, 0.985);
  const bridge = new THREE.Mesh(
    getCharGeo('zeus-nose-bridge', () => new THREE.CylinderGeometry(0.052, 0.072, 0.22, 12)),
    skinMat,
  );
  bridge.rotation.x = -0.26;
  bridge.scale.set(0.88, 1.0, 1.22);
  bridge.castShadow = true;
  noseGroup.add(bridge);
  const tip = new THREE.Mesh(
    getCharGeo('zeus-nose-tip', () => new THREE.SphereGeometry(0.074, 12, 10)),
    skinMat,
  );
  tip.scale.set(1.05, 0.86, 1.08);
  tip.position.set(0, -0.075, 0.048);
  noseGroup.add(tip);
  for (let side = -1; side <= 1; side += 2) {
    const wing = new THREE.Mesh(
      getCharGeo('zeus-nose-wing', () => new THREE.SphereGeometry(0.046, 10, 8)),
      skinMat,
    );
    wing.position.set(side * 0.056, -0.088, 0.015);
    noseGroup.add(wing);
  }
  root.add(noseGroup);

  // Ojos azul eléctrico
  const makeZeusEye = (side: -1 | 1): HeroEyeRig => {
    const eyeRoot = new THREE.Group();
    eyeRoot.position.set(side * 0.285, 0.245, 0.905);
    eyeRoot.rotation.y = side * 0.14;
    eyeRoot.rotation.x = -0.02;

    const eyeballPivot = new THREE.Group();
    eyeRoot.add(eyeballPivot);
    const EYE_R = 0.162;
    eyeballPivot.add(new THREE.Mesh(createFrontMappedEyeballGeometry(EYE_R, 24), eyeMat));

    const upperLidPivot = new THREE.Group();
    upperLidPivot.rotation.z = -side * 0.18;
    const upperLid = new THREE.Mesh(
      getCharGeo('zeus-ulid', () =>
        new THREE.SphereGeometry(EYE_R * 1.055, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.48),
      ),
      skinMat,
    );
    upperLid.rotation.x = -0.44;
    upperLidPivot.add(upperLid);
    eyeRoot.add(upperLidPivot);

    const lowerLidPivot = new THREE.Group();
    const lowerLid = new THREE.Mesh(
      getCharGeo('zeus-llid', () =>
        new THREE.SphereGeometry(
          EYE_R * 1.045,
          18,
          10,
          0,
          Math.PI * 2,
          Math.PI * 0.6,
          Math.PI * 0.4,
        ),
      ),
      skinMat,
    );
    lowerLid.rotation.x = 0.36;
    lowerLidPivot.add(lowerLid);
    eyeRoot.add(lowerLidPivot);

    return { eyeRoot, eyeballPivot, upperLidPivot, lowerLidPivot };
  };
  const leftEye = makeZeusEye(-1);
  const rightEye = makeZeusEye(1);
  root.add(leftEye.eyeRoot);
  root.add(rightEye.eyeRoot);

  // Barba majestuosa, bigote, melena plateada y cejas
  const addLock = (
    parent: THREE.Object3D,
    key: string,
    pts: THREE.Vector3[],
    baseR: number,
    tipR: number,
  ) => {
    const geo = getCharGeo(key, () => {
      const curve = new THREE.CatmullRomCurve3(pts);
      return buildSculptedTubeGeometry(
        curve,
        12,
        9,
        1,
        (t, th, cT, sT) => {
          const groove = 1.0 + Math.sin(th * 5.0) * 0.1;
          const taper =
            lerp(baseR, tipR, Math.pow(t, 0.85)) * (1.0 + Math.sin(t * Math.PI) * 0.16);
          return { nOff: taper * 1.05 * groove * cT, bOff: taper * 0.72 * groove * sT };
        },
        true,
        true,
      ).geo;
    });
    const m = new THREE.Mesh(geo, hairMat);
    m.castShadow = true;
    m.receiveShadow = true;
    parent.add(m);
  };

  const hairGroup = new THREE.Group();
  const beardGroup = new THREE.Group();
  for (let side = -1; side <= 1; side += 2) {
    addLock(
      beardGroup,
      `zeus-stache-${side}`,
      [
        new THREE.Vector3(side * 0.02, -0.025, 1.04),
        new THREE.Vector3(side * 0.22, -0.04, 1.06),
        new THREE.Vector3(side * 0.42, -0.145, 0.96),
        new THREE.Vector3(side * 0.5, -0.285, 0.82),
      ],
      0.088,
      0.018,
    );
  }
  const beardSpecs = [
    { x: 0.0, z: 1.01, len: 0.88, r: 0.115, curl: 0.06 },
    { x: -0.14, z: 0.99, len: 0.82, r: 0.105, curl: -0.08 },
    { x: 0.14, z: 0.99, len: 0.82, r: 0.105, curl: 0.08 },
    { x: -0.28, z: 0.94, len: 0.74, r: 0.098, curl: -0.11 },
    { x: 0.28, z: 0.94, len: 0.74, r: 0.098, curl: 0.11 },
    { x: -0.42, z: 0.84, len: 0.64, r: 0.09, curl: -0.13 },
    { x: 0.42, z: 0.84, len: 0.64, r: 0.09, curl: 0.13 },
    { x: -0.56, z: 0.7, len: 0.52, r: 0.082, curl: -0.14 },
    { x: 0.56, z: 0.7, len: 0.52, r: 0.082, curl: 0.14 },
    { x: -0.08, z: 0.92, len: 0.92, r: 0.11, curl: -0.05 },
    { x: 0.08, z: 0.92, len: 0.92, r: 0.11, curl: 0.05 },
    { x: -0.24, z: 0.86, len: 0.76, r: 0.096, curl: -0.08 },
    { x: 0.24, z: 0.86, len: 0.76, r: 0.096, curl: 0.08 },
  ];
  for (let i = 0; i < beardSpecs.length; i++) {
    const b = beardSpecs[i];
    addLock(
      beardGroup,
      `zeus-beard-${i}`,
      [
        new THREE.Vector3(b.x, -0.08, b.z),
        new THREE.Vector3(b.x * 1.06, -0.08 - b.len * 0.38, b.z + 0.11),
        new THREE.Vector3(b.x * 1.02 + b.curl * 0.5, -0.08 - b.len * 0.72, b.z + 0.07),
        new THREE.Vector3(b.x * 0.86 + b.curl, -0.08 - b.len, b.z - 0.02),
      ],
      b.r,
      0.015,
    );
  }
  hairGroup.add(beardGroup);

  for (let i = 0; i < 16; i++) {
    const ang = lerp(-Math.PI * 0.88, Math.PI * 0.88, i / 15);
    const sx = Math.sin(ang) * 0.72;
    const sz = Math.cos(ang) * 0.62;
    const isFront = sz > 0.25;
    const startY = isFront ? 0.68 : 0.76;
    addLock(
      hairGroup,
      `zeus-mane-${i}`,
      [
        new THREE.Vector3(sx * 0.62, startY + 0.18, sz * 0.64),
        new THREE.Vector3(sx * 1.08, startY + (isFront ? 0.24 : 0.08), sz * 0.88 - 0.14),
        new THREE.Vector3(sx * 1.32, startY - (isFront ? 0.04 : 0.34), sz * 0.72 - 0.42),
        new THREE.Vector3(sx * 1.24, startY - (isFront ? 0.28 : 0.72), sz * 0.42 - 0.64),
      ],
      isFront ? 0.105 : 0.125,
      0.02,
    );
  }
  for (let i = -2; i <= 2; i++) {
    const x = i * 0.17;
    addLock(
      hairGroup,
      `zeus-crown-hair-${i}`,
      [
        new THREE.Vector3(x, 0.6, 0.8),
        new THREE.Vector3(x * 1.15 + 0.04, 0.88, 0.66),
        new THREE.Vector3(x * 1.25 + 0.08, 1.04, 0.24),
        new THREE.Vector3(x * 1.12, 0.96, -0.26),
      ],
      0.11,
      0.022,
    );
  }

  const brows = new THREE.Group();
  for (let side = -1; side <= 1; side += 2) {
    addLock(
      brows,
      `zeus-brow-${side}`,
      [
        new THREE.Vector3(side * 0.06, 0.33, 1.01),
        new THREE.Vector3(side * 0.25, 0.42, 0.99),
        new THREE.Vector3(side * 0.48, 0.46, 0.84),
      ],
      0.068,
      0.018,
    );
  }
  hairGroup.add(brows);
  root.add(hairGroup);

  // Corona de laurel dorada
  const crownGroup = new THREE.Group();
  crownGroup.position.set(0, 0.64, 0.12);
  crownGroup.rotation.x = -0.22;
  const leafGeo = getCharGeo('zeus-laurel-leaf', () => {
    const g = new THREE.SphereGeometry(1.0, 10, 8);
    g.scale(0.055, 0.014, 0.145);
    return g;
  });
  for (let side = -1; side <= 1; side += 2) {
    const branchPts: THREE.Vector3[] = [];
    for (let k = 0; k <= 8; k++) {
      const t = k / 8;
      const ang = lerp(0.14, Math.PI * 0.92, t) * side;
      branchPts.push(
        new THREE.Vector3(Math.sin(ang) * 0.76, Math.sin(t * Math.PI) * 0.1, Math.cos(ang) * 0.72),
      );
    }
    const branchCurve = new THREE.CatmullRomCurve3(branchPts);
    const branch = new THREE.Mesh(
      getCharGeo(`zeus-laurel-branch-${side}`, () => new THREE.TubeGeometry(branchCurve, 18, 0.022, 8, false)),
      goldMat,
    );
    branch.castShadow = true;
    crownGroup.add(branch);

    for (let i = 0; i < 11; i++) {
      const t = lerp(0.08, 0.94, i / 10);
      const pt = branchCurve.getPoint(t);
      const tan = branchCurve.getTangent(t);
      for (let pair = -1; pair <= 1; pair += 2) {
        const leaf = new THREE.Mesh(leafGeo, goldMat);
        leaf.position.copy(pt).add(new THREE.Vector3(0, pair * 0.032, 0));
        leaf.lookAt(pt.clone().add(tan).add(new THREE.Vector3(side * 0.16, pair * 0.24, 0.1)));
        leaf.castShadow = true;
        crownGroup.add(leaf);
      }
    }
  }
  root.add(crownGroup);

  // Brazos olímpicos articulados (hombro -> codo -> antebrazo -> muñeca) con rayo maestro y orbe de tormenta
  const makeZeusArm = (side: -1 | 1): {
    armPivot: THREE.Group;
    elbowPivot: THREE.Group;
    handPivot: THREE.Group;
  } => {
    const armPivot = new THREE.Group();
    armPivot.position.set(side * 0.96, -0.04, 0.18);

    const elbowPos =
      side === 1 ? new THREE.Vector3(0.34, -0.06, 0.1) : new THREE.Vector3(-0.34, -0.22, 0.06);
    const upperCurve =
      side === 1
        ? new THREE.CatmullRomCurve3([
            new THREE.Vector3(-0.08, 0.04, -0.02),
            new THREE.Vector3(0.16, 0.02, 0.02),
            elbowPos.clone(),
          ])
        : new THREE.CatmullRomCurve3([
            new THREE.Vector3(0.08, 0.04, -0.02),
            new THREE.Vector3(-0.16, -0.04, 0.0),
            elbowPos.clone(),
          ]);

    const upperGeo = getCharGeo(`zeus-upper-arm-${side}`, () =>
      buildSculptedTubeGeometry(
        upperCurve,
        14,
        16,
        side,
        (t, _th, cT, sT) => {
          const deltoid = Math.exp(-Math.pow(t / 0.45, 2.0)) * 0.066;
          const bicep = Math.exp(-Math.pow((t - 0.72) / 0.32, 2.0)) * 0.032;
          const baseR = lerp(0.132, 0.108, t) + deltoid + bicep;
          return { nOff: baseR * 0.96 * cT, bOff: baseR * 1.06 * sT };
        },
        true,
        true,
      ).geo,
    );
    const upperMesh = new THREE.Mesh(upperGeo, skinMat);
    upperMesh.castShadow = true;
    upperMesh.receiveShadow = true;
    armPivot.add(upperMesh);

    const elbowPivot = new THREE.Group();
    elbowPivot.position.copy(elbowPos);
    armPivot.add(elbowPivot);

    const forearmLocalPts =
      side === 1
        ? [
            new THREE.Vector3(0.0, 0.0, 0.0),
            new THREE.Vector3(0.08, 0.14, 0.12),
            new THREE.Vector3(0.06, 0.32, 0.24),
          ]
        : [
            new THREE.Vector3(0.0, 0.0, 0.0),
            new THREE.Vector3(0.02, -0.12, 0.16),
            new THREE.Vector3(0.12, -0.1, 0.32),
          ];
    const forearmCurve = new THREE.CatmullRomCurve3(forearmLocalPts);
    const forearmFrames = computeTubeFrames(forearmCurve, 14);
    const forearmGeo = getCharGeo(`zeus-forearm-${side}`, () =>
      buildSculptedTubeGeometry(
        forearmCurve,
        14,
        14,
        side,
        (t, _th, cT, sT) => {
          const muscle = Math.exp(-Math.pow((t - 0.38) / 0.34, 2.0)) * 0.03;
          const baseR = lerp(0.114, 0.084, t) + muscle;
          return { nOff: baseR * 0.96 * cT, bOff: baseR * 1.05 * sT };
        },
        true,
        true,
      ).geo,
    );
    const forearmMesh = new THREE.Mesh(forearmGeo, skinMat);
    forearmMesh.castShadow = true;
    forearmMesh.receiveShadow = true;
    elbowPivot.add(forearmMesh);

    const bFr = forearmFrames[Math.round(forearmFrames.length * 0.56)];
    const bracer = new THREE.Mesh(
      getCharGeo('zeus-bracer', () => new THREE.CylinderGeometry(0.106, 0.118, 0.22, 16)),
      goldMat,
    );
    bracer.position.copy(bFr.center);
    bracer.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), bFr.tangent);
    bracer.castShadow = true;
    elbowPivot.add(bracer);

    const endFr = forearmFrames[forearmFrames.length - 1];
    const handPivot = new THREE.Group();
    handPivot.position.copy(endFr.center);
    handPivot.rotation.set(side === 1 ? -0.35 : 0.12, -side * 0.22, side * 0.14);
    elbowPivot.add(handPivot);

    const fist = new THREE.Mesh(
      getCharGeo('zeus-fist', () => new THREE.SphereGeometry(0.102, 14, 12)),
      skinMat,
    );
    fist.scale.set(1.06, 0.92, 1.12);
    fist.castShadow = true;
    handPivot.add(fist);

    const knuckleGeo = getCharGeo('zeus-knuckle', () => new THREE.SphereGeometry(0.032, 8, 8));
    for (let f = 0; f < 4; f++) {
      const kn = new THREE.Mesh(knuckleGeo, skinMat);
      kn.position.set((f - 1.5) * 0.044, 0.022, 0.095);
      handPivot.add(kn);
    }
    const thumb = new THREE.Mesh(
      getCharGeo('zeus-thumb', () => new THREE.SphereGeometry(0.038, 8, 8)),
      skinMat,
    );
    thumb.scale.set(1.1, 0.85, 1.35);
    thumb.position.set(-side * 0.075, 0.04, 0.068);
    handPivot.add(thumb);

    if (side === 1) {
      const boltGroup = new THREE.Group();
      const grip = new THREE.Mesh(
        getCharGeo('zeus-bolt-grip', () => new THREE.CylinderGeometry(0.042, 0.042, 0.28, 12)),
        goldMat,
      );
      grip.castShadow = true;
      boltGroup.add(grip);

      const ringGeo = getCharGeo('zeus-bolt-ring', () => new THREE.TorusGeometry(0.056, 0.016, 8, 14));
      for (let s = -1; s <= 1; s += 2) {
        const ring = new THREE.Mesh(ringGeo, goldMat);
        ring.rotation.x = Math.PI * 0.5;
        ring.position.y = s * 0.14;
        boltGroup.add(ring);
      }

      for (const dirY of [1, -1]) {
        const spikeGeo = getCharGeo(`zeus-bolt-spike-${dirY}`, () => {
          const pts = [
            new THREE.Vector3(0.0, dirY * 0.14, 0.0),
            new THREE.Vector3(0.09, dirY * 0.38, 0.03),
            new THREE.Vector3(-0.07, dirY * 0.54, -0.02),
            new THREE.Vector3(0.11, dirY * 0.82, 0.04),
            new THREE.Vector3(-0.02, dirY * 1.18, 0.0),
          ];
          const curve = new THREE.CatmullRomCurve3(pts, false, 'catmullrom', 0.05);
          return buildSculptedTubeGeometry(
            curve,
            16,
            6,
            1,
            (t, _th, cT, sT) => {
              const r = lerp(0.058, 0.004, Math.pow(t, 0.9));
              return { nOff: r * 1.1 * cT, bOff: r * 0.72 * sT };
            },
            true,
            true,
          ).geo;
        });
        boltGroup.add(new THREE.Mesh(spikeGeo, boltCoreMat));
      }

      const arcs: THREE.Mesh[] = [];
      for (let a = 0; a < 3; a++) {
        const arcGeo = getCharGeo(`zeus-bolt-arc-${a}`, () => {
          const pts: THREE.Vector3[] = [];
          for (let k = 0; k <= 10; k++) {
            const f = k / 10;
            const ang = f * Math.PI * 3.0 + a * 2.1;
            const rad = 0.08 + Math.sin(f * Math.PI) * 0.09;
            pts.push(
              new THREE.Vector3(Math.cos(ang) * rad, lerp(-0.92, 0.96, f), Math.sin(ang) * rad),
            );
          }
          return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 20, 0.01, 6, false);
        });
        const arc = new THREE.Mesh(arcGeo, arcMat);
        boltGroup.add(arc);
        arcs.push(arc);
      }
      boltGroup.userData.arcs = arcs;
      boltGroup.position.set(0.02, 0.06, 0.08);
      boltGroup.rotation.set(0.28, 0.12, -0.34);
      boltGroup.scale.setScalar(0.84);
      handPivot.add(boltGroup);
      armPivot.userData.lightningBolt = boltGroup;
    } else {
      const stormOrb = new THREE.Group();
      stormOrb.position.set(0.0, 0.02, 0.18);
      stormOrb.add(
        new THREE.Mesh(
          getCharGeo('zeus-orb-core-geo', () => new THREE.SphereGeometry(0.072, 12, 10)),
          orbCoreMat,
        ),
      );
      stormOrb.add(
        new THREE.Mesh(
          getCharGeo('zeus-orb-halo-geo', () => new THREE.SphereGeometry(0.145, 12, 10)),
          orbHaloMat,
        ),
      );
      handPivot.add(stormOrb);
      armPivot.userData.stormOrb = stormOrb;
    }

    return { armPivot, elbowPivot, handPivot };
  };
  const leftArmRig = makeZeusArm(-1);
  const rightArmRig = makeZeusArm(1);
  const leftArm = leftArmRig.armPivot;
  const rightArm = rightArmRig.armPivot;
  root.add(leftArm);
  root.add(rightArm);

  // Armadura, capa carmesí, sandalias y nube tormentosa
  const armorGroup = new THREE.Group();
  const pauldron = new THREE.Mesh(
    getCharGeo('zeus-pauldron', () =>
      new THREE.SphereGeometry(0.32, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.56),
    ),
    goldMat,
  );
  pauldron.scale.set(1.18, 0.72, 1.05);
  pauldron.position.set(-0.88, 0.24, 0.06);
  pauldron.rotation.set(0.1, 0.16, 0.58);
  pauldron.castShadow = true;
  armorGroup.add(pauldron);

  const medallion = new THREE.Mesh(
    getCharGeo('zeus-medallion', () => new THREE.CylinderGeometry(0.125, 0.135, 0.045, 16)),
    goldMat,
  );
  medallion.rotation.set(Math.PI * 0.5, -0.42, 0);
  medallion.position.set(-0.56, 0.14, 0.84);
  medallion.castShadow = true;
  armorGroup.add(medallion);

  const capeGeo = getCharGeo('zeus-cape', () => {
    const g = new THREE.SphereGeometry(
      1.06,
      22,
      14,
      Math.PI * 0.65,
      Math.PI * 0.7,
      Math.PI * 0.2,
      Math.PI * 0.58,
    );
    const cp = g.attributes.position;
    for (let i = 0; i < cp.count; i++) {
      let x = cp.getX(i);
      const y = cp.getY(i);
      let z = cp.getZ(i);
      const flutter = Math.sin(x * 7.5 + y * 2.5) * 0.055 * smoothstep(0.4, -0.7, y);
      z -= 0.1 + smoothstep(0.3, -0.8, y) * 0.22 + flutter;
      x *= 1.04;
      cp.setXYZ(i, x, y, z);
    }
    g.computeVertexNormals();
    return g;
  });
  const capeMesh = new THREE.Mesh(capeGeo, crimsonMat);
  capeMesh.castShadow = true;
  armorGroup.add(capeMesh);

  const belt = new THREE.Mesh(
    getCharGeo('zeus-belt', () => new THREE.TorusGeometry(0.95, 0.062, 10, 28)),
    leatherMat,
  );
  belt.rotation.x = Math.PI * 0.5;
  belt.position.set(0, -0.34, 0.02);
  belt.scale.set(1.06, 1.02, 1.0);
  belt.castShadow = true;
  armorGroup.add(belt);

  const buckle = new THREE.Mesh(
    getCharGeo('zeus-buckle', () => new THREE.BoxGeometry(0.24, 0.18, 0.08)),
    goldMat,
  );
  buckle.position.set(0, -0.34, 0.99);
  buckle.castShadow = true;
  armorGroup.add(buckle);

  for (let side = -1; side <= 1; side += 2) {
    const foot = new THREE.Group();
    foot.position.set(side * 0.36, -0.96, 0.1);
    foot.rotation.y = side * 0.18;

    const calf = new THREE.Mesh(
      getCharGeo('zeus-calf', () => new THREE.CylinderGeometry(0.11, 0.1, 0.16, 12)),
      skinMat,
    );
    calf.position.y = 0.06;
    foot.add(calf);

    const greave = new THREE.Mesh(
      getCharGeo('zeus-greave', () => new THREE.TorusGeometry(0.112, 0.022, 8, 14)),
      goldMat,
    );
    greave.rotation.x = Math.PI * 0.5;
    greave.position.y = 0.05;
    foot.add(greave);

    const sole = new THREE.Mesh(
      getCharGeo('zeus-sole', () => new THREE.SphereGeometry(0.13, 12, 10)),
      leatherMat,
    );
    sole.scale.set(1.02, 0.45, 1.48);
    sole.position.set(0, -0.02, 0.06);
    sole.castShadow = true;
    foot.add(sole);

    const strap = new THREE.Mesh(
      getCharGeo('zeus-strap', () => new THREE.TorusGeometry(0.105, 0.016, 6, 12)),
      goldMat,
    );
    strap.position.set(0, 0.005, 0.08);
    strap.rotation.x = 0.65;
    foot.add(strap);

    armorGroup.add(foot);
  }

  const cloudGroup = new THREE.Group();
  cloudGroup.position.set(0, -1.1, 0.04);
  const puffSpecs = [
    { x: 0.0, y: 0.02, z: 0.0, r: 0.36 },
    { x: -0.34, y: 0.0, z: 0.06, r: 0.3 },
    { x: 0.34, y: 0.0, z: 0.06, r: 0.3 },
    { x: -0.58, y: -0.05, z: -0.04, r: 0.22 },
    { x: 0.58, y: -0.05, z: -0.04, r: 0.22 },
    { x: -0.18, y: -0.04, z: 0.24, r: 0.25 },
    { x: 0.18, y: -0.04, z: 0.24, r: 0.25 },
    { x: 0.0, y: -0.05, z: -0.22, r: 0.26 },
  ];
  const cloudPuffs: Array<{ mesh: THREE.Mesh; baseX: number; baseY: number; baseZ: number; phase: number }> = [];
  for (let i = 0; i < puffSpecs.length; i++) {
    const pf = puffSpecs[i];
    const puff = new THREE.Mesh(
      getCharGeo(`zeus-cloud-puff-${pf.r}`, () => new THREE.SphereGeometry(pf.r, 12, 10)),
      cloudMat,
    );
    puff.scale.set(1.18, 0.68, 1.08);
    puff.position.set(pf.x, pf.y, pf.z);
    puff.receiveShadow = true;
    cloudGroup.add(puff);
    cloudPuffs.push({ mesh: puff, baseX: pf.x, baseY: pf.y, baseZ: pf.z, phase: i * 1.17 });
  }
  cloudGroup.userData.puffs = cloudPuffs;
  armorGroup.add(cloudGroup);
  root.add(armorGroup);

  // Orbiting electric corona arcs around Zeus's frame during storm casting
  const zeusBodyArcGroup = new THREE.Group();
  zeusBodyArcGroup.visible = false;
  for (let a = 0; a < 3; a++) {
    const bodyArcGeo = getCharGeo(`zeus-body-corona-arc-${a}`, () => {
      const pts: THREE.Vector3[] = [];
      for (let k = 0; k <= 16; k++) {
        const f = k / 16;
        const ang = f * Math.PI * 2 + a * 2.09;
        const r = 1.18 + Math.sin(f * Math.PI * 6 + a) * 0.12;
        const y = Math.sin(f * Math.PI * 3 + a * 1.7) * 0.42;
        pts.push(new THREE.Vector3(Math.cos(ang) * r, y, Math.sin(ang) * r));
      }
      return new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, true), 28, 0.016, 6, true);
    });
    const arcMesh = new THREE.Mesh(bodyArcGeo, arcMat);
    arcMesh.rotation.set(a * 0.72 - 0.5, a * 1.1, a * 0.54);
    zeusBodyArcGroup.add(arcMesh);
  }
  root.add(zeusBodyArcGroup);

  let boltLight: THREE.PointLight | undefined;
  if (!shareAllMaterials && !isSoftwareGl) {
    boltLight = new THREE.PointLight(0x88dcff, 1.5, 5.8);
    boltLight.position.set(1.42, 0.42, 0.85);
    root.add(boltLight);
  }

  let zeusStormAuraMat: THREE.ShaderMaterial | undefined;
  let zeusStormAuraMesh: THREE.Mesh | undefined;
  if (!shareAllMaterials) {
    zeusStormAuraMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uIntensity: { value: 0 },
      },
      vertexShader: /* glsl */ `
        varying vec3 vNorm;
        varying vec3 vView;
        varying vec3 vLocal;
        void main() {
          vLocal = position;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vView = -mv.xyz;
          vNorm = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        uniform float uIntensity;
        varying vec3 vNorm;
        varying vec3 vView;
        varying vec3 vLocal;
        float hash3(vec3 p) {
          return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453);
        }
        float noise3(vec3 p) {
          vec3 i = floor(p);
          vec3 f = fract(p);
          f = f * f * (3.0 - 2.0 * f);
          return mix(
            mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x),
                mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
            mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x),
                mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y),
            f.z
          );
        }
        void main() {
          if (uIntensity <= 0.01) discard;
          float ndv = abs(dot(normalize(vNorm), normalize(vView)));
          // Feather completely to zero well inside the sphere silhouette so there is NEVER a bubble outline
          float interiorFade = pow(ndv, 1.8) * smoothstep(0.16, 0.58, ndv);
          if (interiorFade <= 0.005) discard;
          float n1 = noise3(vLocal * 3.2 + vec3(0.0, -uTime * 11.0, uTime * 3.5));
          float n2 = noise3(vLocal * 6.4 - vec3(uTime * 7.5, uTime * 14.0, -uTime * 2.5));
          float arc = pow(clamp(1.0 - abs(n1 - 0.50) * 14.0, 0.0, 1.0), 5.0);
          float arc2 = pow(clamp(1.0 - abs(n2 - 0.50) * 15.0, 0.0, 1.0), 5.5);
          float filaments = arc * 1.25 + arc2 * 0.95;
          float alpha = clamp(filaments * interiorFade * uIntensity * 1.15, 0.0, 0.88);
          if (alpha < 0.015) discard;
          vec3 col = mix(vec3(0.28, 0.82, 2.5), vec3(3.2, 3.6, 4.0), clamp(arc * 1.15 + arc2 * 0.6, 0.0, 1.0));
          gl_FragColor = vec4(col, alpha);
        }
      `,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    zeusStormAuraMesh = new THREE.Mesh(
      getCharGeo('zeus-storm-aura-geo-v3', () => new THREE.SphereGeometry(0.98, 22, 16)),
      zeusStormAuraMat,
    );
    zeusStormAuraMesh.visible = false;
    zeusStormAuraMesh.renderOrder = 6;
    root.add(zeusStormAuraMesh);
  }

  return {
    kind: 'zeus',
    root,
    leftEye,
    rightEye,
    brows,
    beardGroup,
    leftArm,
    rightArm,
    armElbowL: leftArmRig.elbowPivot,
    armElbowR: rightArmRig.elbowPivot,
    handPivotL: leftArmRig.handPivot,
    handPivotR: rightArmRig.handPivot,
    capeMesh,
    cloudGroup,
    cloudMat,
    boltLight,
    zeusBoltCoreMat: boltCoreMat,
    zeusArcMat: arcMat,
    zeusOrbCoreMat: orbCoreMat,
    zeusOrbHaloMat: orbHaloMat,
    zeusEyeMat: eyeMat,
    zeusStormAuraMat,
    zeusStormAuraMesh,
    zeusCrownGroup: crownGroup,
    zeusBodyArcGroup,
  };
}

// =========================================================================
// CONTROLADOR DE PARPADEO, MIRADA SACÁDICA Y ANIMACIÓN DE COMBATE
// =========================================================================
export function createEyeAnimState(seed: number): EyeAnimState {
  return {
    nextBlink: 1.5 + seed * 0.7,
    blinkProgress: -1.0,
    nextLook: 1.2 + seed * 0.5,
    targetYaw: 0.0,
    targetPitch: 0.0,
    currYaw: 0.0,
    currPitch: 0.0,
  };
}

function updateHeroEyes(
  st: EyeAnimState,
  leftEye: HeroEyeRig,
  rightEye: HeroEyeRig,
  t: number,
  dt: number,
): void {
  if (t >= st.nextBlink && st.blinkProgress < 0) {
    st.blinkProgress = 0.0;
    st.nextBlink = t + 2.6 + Math.random() * 3.4;
  }
  let lidClose = 0.0;
  if (st.blinkProgress >= 0) {
    st.blinkProgress += dt * 7.5;
    if (st.blinkProgress >= 1.0) {
      st.blinkProgress = -1.0;
    } else {
      lidClose = Math.sin(st.blinkProgress * Math.PI);
    }
  }
  leftEye.upperLidPivot.rotation.x = lidClose * 0.78;
  rightEye.upperLidPivot.rotation.x = lidClose * 0.78;
  leftEye.lowerLidPivot.rotation.x = -lidClose * 0.34;
  rightEye.lowerLidPivot.rotation.x = -lidClose * 0.34;

  if (t >= st.nextLook) {
    st.nextLook = t + 1.8 + Math.random() * 2.6;
    st.targetYaw = (Math.random() - 0.5) * 0.24;
    st.targetPitch = (Math.random() - 0.5) * 0.14;
  }
  const damp = 1.0 - Math.exp(-dt * 8.0);
  st.currYaw += (st.targetYaw - st.currYaw) * damp;
  st.currPitch += (st.targetPitch - st.currPitch) * damp;

  leftEye.eyeballPivot.rotation.set(st.currPitch, st.currYaw, 0);
  rightEye.eyeballPivot.rotation.set(st.currPitch, st.currYaw, 0);
}

export function buildCharacterRigForGame(
  birdType: BirdType,
  radius: number,
  isSoftwareGl: boolean,
  shareAllMaterials: boolean,
): {
  group: THREE.Group;
  rigPivot: THREE.Group;
  baseRigScale: number;
  baseRigOffsetY: number;
  heroRig: CharacterHeroRig;
  eyeAnim: EyeAnimState;
} {
  const maxAniso = isSoftwareGl ? 1 : 4;
  const group = new THREE.Group();
  const rigPivot = new THREE.Group();
  // En los modelos HTML el frente apunta a +Z; en el motor de físicas el frente apunta a +X.
  rigPivot.rotation.y = Math.PI * 0.5;
  group.add(rigPivot);

  let heroRig: CharacterHeroRig;
  let scaleFactor = 0.96;
  let offsetY = 0;

  if (birdType === 'red') {
    heroRig = createCrocodileHeroRig(maxAniso, shareAllMaterials);
    scaleFactor = 0.96;
    offsetY = 0.02;
  } else if (birdType === 'yellow') {
    heroRig = createWolfHeroRig(maxAniso, shareAllMaterials);
    scaleFactor = 0.94;
    offsetY = 0.02;
  } else if (birdType === 'black') {
    heroRig = createHippoHeroRig(maxAniso, shareAllMaterials);
    scaleFactor = 1.04;
    offsetY = 0.02;
  } else if (birdType === 'specter') {
    heroRig = createSpecterHeroRig(maxAniso, isSoftwareGl, shareAllMaterials);
    scaleFactor = 0.96;
    offsetY = radius * 0.24;
  } else {
    heroRig = createZeusHeroRig(maxAniso, isSoftwareGl, shareAllMaterials);
    scaleFactor = 0.98;
    offsetY = radius * 0.26;
  }

  const baseRigScale = radius * scaleFactor;
  heroRig.root.scale.setScalar(baseRigScale);
  heroRig.root.position.y = offsetY;
  rigPivot.add(heroRig.root);

  const seedMap: Record<BirdType, number> = {
    red: 0.2,
    yellow: 1.7,
    black: 3.1,
    specter: 4.6,
    zeus: 6.1,
  };

  return {
    group,
    rigPivot,
    baseRigScale,
    baseRigOffsetY: offsetY,
    heroRig,
    eyeAnim: createEyeAnimState(seedMap[birdType]),
  };
}

export interface CharacterAnimContext {
  isMenuHero: boolean;
  isPulling: boolean;
  pullTension: number;
  launched: boolean;
  speed: number;
  abilityUsed: boolean;
  abilityTime?: number;
}

export function updateCharacterAnimation(
  hero: CharacterHeroRig,
  eyeAnim: EyeAnimState,
  baseScale: number,
  baseOffsetY: number,
  dt: number,
  t: number,
  ctx: CharacterAnimContext,
): void {
  const flightIntensity = ctx.launched ? clamp(ctx.speed / 22, 0.15, 1.35) : 0;
  const pullBoost = ctx.isPulling ? ctx.pullTension : 0;
  const abilityBoost = ctx.abilityUsed ? 1.0 : 0.0;

  if (hero.kind === 'red') {
    const breath = Math.sin(t * 2.2);
    const stretch = 1.0 + pullBoost * 0.06;
    hero.root.scale.set(
      baseScale * (1.0 + breath * 0.013) / Math.sqrt(stretch),
      baseScale * (1.0 - breath * 0.011) / Math.sqrt(stretch),
      baseScale * (1.0 + breath * 0.013) * stretch,
    );
    hero.root.position.y = baseOffsetY + (ctx.isMenuHero ? Math.sin(t * 2.2 - 0.5) * 0.015 : 0);
    if (hero.lowerPivot) {
      const idleSnap = Math.max(0, Math.sin(t * 1.45) - 0.55) * 0.34;
      const combatRoar = (pullBoost * 0.26 + flightIntensity * 0.28 + abilityBoost * 0.42);
      hero.lowerPivot.rotation.x = Math.min(0.72, idleSnap + combatRoar);
    }
    if (hero.tailGroup) {
      const wagSpeed = ctx.launched ? 14.0 : 2.3;
      hero.tailGroup.rotation.y = Math.sin(t * wagSpeed) * (0.2 + flightIntensity * 0.24);
    }
    const armSpread = pullBoost * 0.25 + flightIntensity * 0.35;
    hero.leftArm.rotation.z = 0.04 + Math.sin(t * 2.2) * 0.055 + armSpread;
    hero.rightArm.rotation.z = -0.04 - Math.sin(t * 2.2) * 0.055 - armSpread;
  } else if (hero.kind === 'yellow') {
    const breath = Math.sin(t * 2.9 + 1.4);
    const aero = 1.0 + (pullBoost * 0.08 + abilityBoost * 0.14);
    hero.root.scale.set(
      (baseScale * (1.0 + breath * 0.012)) / Math.sqrt(aero),
      (baseScale * (1.0 - breath * 0.011)) / Math.sqrt(aero),
      baseScale * (1.0 + breath * 0.012) * aero,
    );
    hero.root.position.y = baseOffsetY + (ctx.isMenuHero ? Math.sin(t * 2.9 + 0.9) * 0.018 : 0);
    if (hero.lowerPivot) {
      hero.lowerPivot.rotation.x =
        Math.max(0, Math.sin(t * 2.1 + 1.0) - 0.65) * 0.24 +
        pullBoost * 0.2 +
        abilityBoost * 0.32;
    }
    if (hero.leftEar && hero.rightEar) {
      const pinBack = pullBoost * 0.45 + flightIntensity * 0.55;
      hero.leftEar.rotation.x = 0.12 - pinBack;
      hero.rightEar.rotation.x = 0.12 - pinBack;
      hero.leftEar.rotation.z = 0.3 + Math.sin(t * 3.8) * 0.055;
      hero.rightEar.rotation.z = -0.3 - Math.sin(t * 3.8 + 0.7) * 0.055;
    }
    if (hero.tailGroup) {
      hero.tailGroup.rotation.y =
        Math.sin(t * (ctx.launched ? 16 : 3.4)) * (0.28 + flightIntensity * 0.2);
    }
    hero.leftArm.rotation.x = -flightIntensity * 0.45 - pullBoost * 0.3;
    hero.rightArm.rotation.x = -flightIntensity * 0.45 - pullBoost * 0.3;
  } else if (hero.kind === 'black') {
    const breath = Math.sin(t * 1.6 + 2.6);
    hero.root.scale.set(
      baseScale * (1.0 + breath * 0.017 + abilityBoost * 0.06),
      baseScale * (1.0 - breath * 0.014 + abilityBoost * 0.06),
      baseScale * (1.0 + breath * 0.017 + abilityBoost * 0.06),
    );
    hero.root.position.y = baseOffsetY + (ctx.isMenuHero ? Math.sin(t * 1.6 + 2.1) * 0.012 : 0);
    if (hero.leftEar && hero.rightEar) {
      const earFlutter =
        Math.pow(Math.max(0, Math.sin(t * 1.25)), 10.0) * Math.sin(t * 28.0) * 0.28;
      hero.leftEar.rotation.z = 0.38 + earFlutter;
      hero.rightEar.rotation.z = -0.38 - earFlutter;
    }
    if (hero.lowerPivot) {
      hero.lowerPivot.rotation.x =
        Math.max(0, Math.sin(t * 1.0 + 2.4) - 0.66) * 0.22 +
        pullBoost * 0.32 +
        flightIntensity * 0.25;
    }
    hero.leftArm.rotation.z = 0.06 + pullBoost * 0.25 + flightIntensity * 0.3;
    hero.rightArm.rotation.z = -0.06 - pullBoost * 0.25 - flightIntensity * 0.3;
  } else if (hero.kind === 'specter') {
    const abT = ctx.abilityUsed ? (ctx.abilityTime ?? 0) : 0;
    const isAbilityActive = ctx.abilityUsed && abT > 0 && abT < 1.35;
    const isStage1 = isAbilityActive && abT < 0.36;
    const isStage2 = isAbilityActive && abT >= 0.36;
    const stepDt = Math.min(0.04, Math.max(0.001, dt));

    // Rigid silhouette scale — zero bouncy rubber-toy squash-and-stretch!
    hero.root.scale.setScalar(baseScale);

    // Target articulated pose across Idle, Slingshot Pull, Flight, Invocation & Rupture
    let targetPitch = ctx.launched ? -0.34 * flightIntensity : Math.sin(t * 1.15) * 0.045;
    let targetRoll = Math.cos(t * 1.45) * 0.05;
    let targetArmSpread = 0.08 + Math.sin(t * 1.9) * 0.07 + pullBoost * 0.22 - flightIntensity * 0.18;
    let targetElbowFlex = 0.14 + pullBoost * 0.52 + flightIntensity * 0.38;
    let targetClawCurl = 0.14 + Math.sin(t * 1.6) * 0.08 + pullBoost * 0.65;
    let chargeVal = 0;
    let burstVal = 0;
    let targetRootYaw = Math.sin(t * 0.85) * (ctx.isMenuHero ? 0.14 : 0.04);
    let hoverOffsetY = Math.sin(t * 2.05 + 0.6) * (ctx.launched ? 0.02 : 0.065);
    const swayX = Math.sin(t * 1.35) * (ctx.launched || isAbilityActive ? 0.01 : 0.042);

    if (isStage1) {
      const p = abT / 0.36;
      const ease = p * p * (3 - 2 * p);
      chargeVal = ease;
      hoverOffsetY = 0.22 * ease;
      targetPitch = -0.26 * ease;
      targetRoll = Math.sin(abT * 38) * 0.04;
      targetArmSpread = -0.62 * ease; // sweeps wrists inward across chest soul-gem
      targetElbowFlex = 0.78 * ease;
      targetClawCurl = 0.95 * ease; // clenches talons tightly
      targetRootYaw = 0;
    } else if (isStage2) {
      const p = clamp((abT - 0.36) / 0.99, 0, 1);
      const burst = Math.sin(p * Math.PI);
      const snap = Math.exp(-p * 3.8);
      burstVal = clamp(burst * 1.15 + snap * 0.55, 0, 1.3);
      chargeVal = Math.max(0, 1 - p * 3.2);
      hoverOffsetY = 0.18 * (1 - p);
      targetPitch = 0.22 * burst;
      targetRoll = Math.sin(p * Math.PI * 2.0) * 0.36;
      targetArmSpread = 1.34 * burst + 0.25; // flings arms wide open
      targetElbowFlex = -0.28 * burst;
      targetClawCurl = -0.45 * burst; // splays razor claws open!
      targetRootYaw = p * Math.PI * 2.0; // smooth 360 phantom corkscrew
    } else if (pullBoost > 0.02) {
      targetPitch = 0.24 * pullBoost; // predatory forward hunch under slingshot tension
    }

    // Second-order damped spring integration for weighty AAA kinematics
    const sp = hero.specterSpring;
    if (sp) {
      const stepSpring = (pos: number, vel: number, target: number, stiff: number, damp: number) => {
        const accel = (target - pos) * stiff - vel * damp;
        const nv = vel + accel * stepDt;
        const np = pos + nv * stepDt;
        return [np, nv] as const;
      };
      [sp.pitch, sp.pitchVel] = stepSpring(sp.pitch, sp.pitchVel, targetPitch, 95, 13);
      [sp.roll, sp.rollVel] = stepSpring(sp.roll, sp.rollVel, targetRoll, 85, 12);
      [sp.armSpread, sp.armSpreadVel] = stepSpring(sp.armSpread, sp.armSpreadVel, targetArmSpread, 120, 12);
      [sp.elbowFlex, sp.elbowFlexVel] = stepSpring(sp.elbowFlex, sp.elbowFlexVel, targetElbowFlex, 135, 13);
      [sp.clawCurl, sp.clawCurlVel] = stepSpring(sp.clawCurl, sp.clawCurlVel, targetClawCurl, 165, 14);

      // Pendulum chain spring driven by speed delta & angular impulse
      const accelForce = (ctx.speed - sp.prevSpeed) * 0.08 + sp.rollVel * 0.16 + (isStage2 ? 2.6 : 0);
      sp.prevSpeed = ctx.speed;
      const chainRest = ctx.launched ? 0.55 * flightIntensity : 0.08;
      [sp.chainL, sp.chainVelL] = stepSpring(
        sp.chainL,
        sp.chainVelL,
        chainRest + accelForce * 0.4 + Math.sin(t * 2.7) * 0.12,
        65,
        5.5,
      );
      [sp.chainR, sp.chainVelR] = stepSpring(
        sp.chainR,
        sp.chainVelR,
        chainRest - accelForce * 0.35 + Math.cos(t * 2.4) * 0.12,
        65,
        5.5,
      );

      hero.root.position.set(swayX, baseOffsetY + hoverOffsetY, 0);
      hero.root.rotation.set(sp.pitch, targetRootYaw, sp.roll);

      // Hood counter-stabilizes gaze slightly during corkscrew twist
      if (hero.hoodPivot) {
        hero.hoodPivot.rotation.set(
          -sp.pitch * 0.25 + (isStage1 ? -0.12 : 0),
          isStage2 ? -Math.sin((abT - 0.36) * Math.PI) * 0.28 : 0,
          -sp.roll * 0.32,
        );
      }

      // Multi-joint articulated arms + elbows + wrists + individual claws + dangling shackles
      hero.leftArm.position.y = -0.02 + Math.sin(t * 2.3 + 0.5) * 0.055 + (isStage1 ? 0.14 : 0);
      hero.rightArm.position.y = -0.02 + Math.sin(t * 2.3 + 2.2) * 0.055 + (isStage1 ? 0.14 : 0);
      hero.leftArm.rotation.set(
        Math.sin(t * 1.45) * 0.12 - pullBoost * 0.28 - (isStage1 ? 0.55 : 0),
        -flightIntensity * 0.25,
        sp.armSpread,
      );
      hero.rightArm.rotation.set(
        Math.cos(t * 1.45) * 0.12 - pullBoost * 0.28 - (isStage1 ? 0.55 : 0),
        flightIntensity * 0.25,
        -sp.armSpread,
      );

      if (hero.armElbowL && hero.armElbowR) {
        hero.armElbowL.rotation.set(-sp.elbowFlex, 0.18 * sp.elbowFlex, -0.14 * sp.armSpread);
        hero.armElbowR.rotation.set(-sp.elbowFlex, -0.18 * sp.elbowFlex, 0.14 * sp.armSpread);
      }
      if (hero.handPivotL && hero.handPivotR) {
        hero.handPivotL.rotation.set(0.14 - sp.clawCurl * 0.35, 0.24, -0.14 + Math.sin(t * 2.6) * 0.08);
        hero.handPivotR.rotation.set(0.14 - sp.clawCurl * 0.35, -0.24, 0.14 - Math.sin(t * 2.6) * 0.08);
      }
      if (hero.clawsL && hero.clawsR) {
        for (let f = 0; f < hero.clawsL.length; f++) {
          const fingerWave = Math.sin(t * 2.4 + f * 0.65) * 0.12;
          hero.clawsL[f].rotation.x = clamp(sp.clawCurl + fingerWave, -0.45, 1.15);
          hero.clawsR[f].rotation.x = clamp(sp.clawCurl + Math.cos(t * 2.4 + f * 0.65) * 0.12, -0.45, 1.15);
        }
      }
      if (hero.chainPivotL && hero.chainPivotR) {
        hero.chainPivotL.rotation.set(
          clamp(sp.chainL, -0.95, 1.25),
          0,
          clamp(sp.roll * 1.6 + sp.armSpread * 0.35, -0.9, 0.9),
        );
        hero.chainPivotR.rotation.set(
          clamp(sp.chainR, -0.95, 1.25),
          0,
          clamp(sp.roll * 1.6 - sp.armSpread * 0.35, -0.9, 0.9),
        );
      }
    }

    // GPU Shader Uniforms for Living Cloth Waves, Fresnel Edge Rim & Phase Darkening
    if (hero.specterUniforms) {
      hero.specterUniforms.uTime.value = t;
      hero.specterUniforms.uFlight.value = flightIntensity;
      hero.specterUniforms.uCharge.value = chargeVal;
      hero.specterUniforms.uBurst.value = burstVal;
    }

    if (hero.emberMawGroup) {
      const emberScale = 1.0 + chargeVal * 0.8 + burstVal * 0.95 + pullBoost * 0.25;
      hero.emberMawGroup.scale.setScalar(emberScale);
    }
    if (hero.claspGroup) {
      hero.claspGroup.scale.setScalar(1.0 + Math.sin(t * 3.4) * 0.06 + chargeVal * 0.55 + burstVal * 0.65);
    }
    if (hero.auraMesh) {
      hero.auraMesh.scale.setScalar(1.055 + chargeVal * 0.14 + burstVal * 0.28);
    }
    if (hero.tailGroup) {
      const tailRate = isAbilityActive ? 15.0 : 2.9 + flightIntensity * 6.5;
      hero.tailGroup.rotation.z = Math.sin(t * tailRate) * (isAbilityActive ? 0.38 : 0.18);
      hero.tailGroup.rotation.x = Math.cos(t * 2.2) * 0.1 - flightIntensity * 0.42 - (isAbilityActive ? 0.38 : 0);
    }
    if (hero.tatterRibbons) {
      const ribRate = isAbilityActive ? 17.5 : 3.4 + flightIntensity * 7.5;
      for (let i = 0; i < hero.tatterRibbons.length; i++) {
        const rib = hero.tatterRibbons[i];
        const phase = (rib.userData.phase as number) || 0;
        rib.rotation.x = Math.sin(t * ribRate + phase * 1.35) * (isAbilityActive ? 0.45 : 0.22) - (isAbilityActive ? 0.32 : 0);
        rib.rotation.z = Math.cos(t * (ribRate * 0.82) + phase * 1.35) * (isAbilityActive ? 0.38 : 0.16);
      }
    }

    // Orbiting Runic Soul Phylacteries
    if (hero.wispOrbitGroup) {
      if (isStage1) {
        hero.wispOrbitGroup.rotation.set(0.38 * chargeVal, t * 5.6, -0.32 * chargeVal);
      } else if (isStage2) {
        hero.wispOrbitGroup.rotation.set(Math.sin(abT * 5) * 0.42, abT * 7.8, Math.cos(abT * 4) * 0.42);
      } else {
        hero.wispOrbitGroup.rotation.set(Math.sin(t * 0.85) * 0.24, 0, Math.cos(t * 0.72) * 0.22);
      }
    }
    if (hero.wispOrbs) {
      const orbitSpeed = isStage1 ? 6.8 : isStage2 ? 8.6 : 1.45 + pullBoost * 2.6 + flightIntensity * 3.0;
      const radMult = isStage1 ? lerp(1.0, 0.62, chargeVal) : isStage2 ? 1.0 + 1.05 * burstVal : 1.0;
      for (let i = 0; i < hero.wispOrbs.length; i++) {
        const w = hero.wispOrbs[i];
        const off = (w.userData.offset as number) || 0;
        const rad = ((w.userData.radius as number) || 1.24) * radMult;
        const h = (w.userData.height as number) || 0;
        const a = t * orbitSpeed + off;
        w.position.set(
          Math.cos(a) * rad,
          h + Math.sin(t * 3.1 + off * 1.5) * (isAbilityActive ? 0.34 : 0.22),
          Math.sin(a) * rad * (isAbilityActive ? 1.0 : 0.84),
        );
        w.rotation.set(t * 1.9 + off, t * 2.6, Math.sin(t + off) * 0.5);
        w.scale.setScalar(1.0 + chargeVal * 0.42 + burstVal * 0.52);
      }
    }
    if (hero.specLight) {
      hero.specLight.intensity = isAbilityActive ? 3.4 : 1.35 + Math.sin(t * 4.2) * 0.35;
    }
  } else if (hero.kind === 'zeus') {
    const abT = ctx.abilityUsed ? (ctx.abilityTime ?? 0) : 0;
    const pose = computeZeusChoreographyPhase(abT);
    const hoverZ = Math.sin(t * 1.65 + 2.2);

    if (pose.active) {
      // Mythic Olympic God-of-Thunder 3-Phase Strike: Levitation Coil -> Javelin Whip -> Thunder Recoil
      const surgeScale = baseScale * (1.0 + pose.spearExtension * 0.065 + pose.windup * 0.03);
      hero.root.scale.setScalar(surgeScale);
      hero.root.position.y = baseOffsetY + pose.levitation * 0.46 - pose.hurl * 0.14 + hoverZ * 0.03;
      hero.root.rotation.x = -pose.windup * 0.42 + pose.hurl * 0.56 - pose.recoil * 0.12;
      hero.root.rotation.y = -pose.windup * 0.62 + pose.hurl * 0.72 - pose.recoil * 0.1;
      hero.root.rotation.z = pose.windup * 0.18 - pose.hurl * 0.2;
    } else {
      hero.root.position.y = baseOffsetY + hoverZ * (ctx.launched ? 0.02 : 0.045);
      hero.root.rotation.set(0, 0, 0);
      hero.root.scale.set(
        baseScale * (1.0 + hoverZ * 0.012),
        baseScale * (1.0 - hoverZ * 0.01),
        baseScale * (1.0 + hoverZ * 0.012),
      );
    }

    if (hero.beardGroup) {
      const stormFlutter = pose.active ? Math.sin(t * 36.0) * 0.12 * pose.stormIntensity : 0;
      hero.beardGroup.rotation.x =
        Math.sin(t * 2.4) * 0.032 - flightIntensity * 0.16 - pose.windup * 0.28 + pose.hurl * 0.15 + stormFlutter;
      hero.beardGroup.rotation.z =
        Math.cos(t * 1.9) * 0.022 + (pose.active ? Math.cos(t * 29.0) * 0.08 * pose.stormIntensity : 0);
    }
    if (hero.capeMesh) {
      const billow = pose.active ? pose.capeBillow : 0;
      const capeFreq = pose.active ? 22 : 2.8 + flightIntensity * 8;
      hero.capeMesh.rotation.x =
        Math.sin(t * capeFreq) * (0.045 + flightIntensity * 0.12 + billow * 0.36) + billow * 0.24;
      hero.capeMesh.rotation.z = pose.active ? Math.cos(t * 17) * 0.14 * billow : 0;
      hero.capeMesh.scale.set(1 + billow * 0.2, 1 + billow * 0.08, 1 + billow * 0.34);
    }
    if (hero.brows) {
      hero.brows.position.y = pose.active ? -0.065 * Math.min(1.2, pose.stormIntensity) : 0;
    }
    if (hero.zeusCrownGroup) {
      hero.zeusCrownGroup.rotation.z = pose.active ? Math.sin(t * 18) * 0.04 * pose.stormIntensity : 0;
    }
    if (hero.cloudGroup) {
      const cloudSwell = pose.active
        ? 1.0 + pose.windup * 0.56 + pose.stormIntensity * 0.36
        : ctx.launched
          ? 0.88
          : 1.0;
      hero.cloudGroup.position.y = -1.1 - hoverZ * 0.035 - (pose.active ? pose.levitation * 0.16 : 0);
      hero.cloudGroup.scale.setScalar(cloudSwell);
      hero.cloudGroup.rotation.y = pose.active ? t * 6.2 : t * 0.25;
      const puffs = hero.cloudGroup.userData.puffs as
        | Array<{ mesh: THREE.Mesh; baseX: number; baseY: number; baseZ: number; phase: number }>
        | undefined;
      if (puffs) {
        for (let i = 0; i < puffs.length; i++) {
          const pf = puffs[i];
          const churn = pose.active ? 0.12 * pose.stormIntensity : 0.02;
          pf.mesh.position.set(
            pf.baseX + Math.sin(t * (pose.active ? 11 : 1.8) + pf.phase) * churn,
            pf.baseY + Math.cos(t * (pose.active ? 13 : 2.2) + pf.phase * 1.4) * churn * 0.7,
            pf.baseZ + Math.cos(t * (pose.active ? 9.5 : 1.5) + pf.phase) * churn,
          );
        }
      }
    }

    if (pose.active) {
      // Articulated Olympic Javelin Right Arm (Shoulder + Elbow + Wrist Whip)
      hero.rightArm.rotation.x = -pose.windup * 2.48 + pose.hurl * 1.56 + pose.recoil * 0.32;
      hero.rightArm.rotation.y = pose.windup * 0.44 - pose.hurl * 0.36;
      hero.rightArm.rotation.z = -pose.windup * 0.68 + pose.hurl * 0.34;
      if (hero.armElbowR) {
        hero.armElbowR.rotation.x = -pose.elbowBend * 0.92;
        hero.armElbowR.rotation.z = -pose.windup * 0.46 + pose.hurl * 0.24;
      }
      if (hero.handPivotR) {
        hero.handPivotR.rotation.x = -0.35 - pose.windup * 0.52 + pose.hurl * 0.88;
      }

      // Articulated Left Arm (Sky-Splitting Storm Command + Counterweight Sweep)
      hero.leftArm.rotation.x = -pose.windup * 1.86 + pose.hurl * 0.78 + pose.recoil * 0.2;
      hero.leftArm.rotation.y = -pose.windup * 0.28 + pose.hurl * 0.56;
      hero.leftArm.rotation.z = pose.windup * 0.54 + pose.hurl * 0.74;
      if (hero.armElbowL) {
        hero.armElbowL.rotation.x = -pose.windup * 0.58 + pose.hurl * 0.34;
        hero.armElbowL.rotation.z = pose.windup * 0.36;
      }
      if (hero.handPivotL) {
        hero.handPivotL.rotation.x = 0.12 - pose.windup * 0.35;
      }
    } else {
      hero.rightArm.rotation.set(Math.sin(t * 1.9) * 0.045 - pullBoost * 0.55, 0, 0);
      hero.leftArm.rotation.set(Math.sin(t * 1.9 + 1.2) * 0.045 + pullBoost * 0.22, 0, 0);
      if (hero.armElbowR) hero.armElbowR.rotation.set(-pullBoost * 0.35, 0, 0);
      if (hero.armElbowL) hero.armElbowL.rotation.set(0, 0, 0);
      if (hero.handPivotR) hero.handPivotR.rotation.set(-0.35, 0.22, 0.14);
      if (hero.handPivotL) hero.handPivotL.rotation.set(0.12, -0.22, -0.14);
    }

    const thunderFlash = Math.pow(Math.max(0, Math.sin(t * 4.7) * Math.sin(t * 11.3)), 4.0);
    const stormSurge = pose.active ? Math.max(pose.stormIntensity, pose.coronaSurge) : abilityBoost * 0.65;
    if (hero.boltLight) {
      hero.boltLight.intensity = 1.45 + thunderFlash * 2.6 + stormSurge * 8.2;
    }
    if (hero.cloudMat) {
      hero.cloudMat.emissiveIntensity = 0.28 + thunderFlash * 0.72 + stormSurge * 1.85;
    }
    if (hero.zeusBoltCoreMat) {
      hero.zeusBoltCoreMat.emissiveIntensity = 1.45 + thunderFlash * 1.2 + stormSurge * 4.6;
    }
    if (hero.zeusArcMat) {
      hero.zeusArcMat.opacity = Math.min(1.0, 0.78 + stormSurge * 0.35);
    }
    if (hero.zeusEyeMat) {
      hero.zeusEyeMat.emissiveIntensity = 0.36 + stormSurge * 3.4;
    }
    if (hero.zeusOrbHaloMat) {
      hero.zeusOrbHaloMat.opacity = Math.min(0.98, 0.34 + stormSurge * 0.62);
    }
    if (hero.zeusBodyArcGroup) {
      hero.zeusBodyArcGroup.visible = pose.active && pose.coronaSurge > 0.05;
      if (hero.zeusBodyArcGroup.visible) {
        hero.zeusBodyArcGroup.rotation.y = t * 14.0;
        hero.zeusBodyArcGroup.rotation.z = Math.sin(t * 21.0) * 0.35;
        hero.zeusBodyArcGroup.scale.setScalar(1.0 + pose.windup * 0.18 + pose.coronaSurge * 0.16);
      }
    }
    if (hero.zeusStormAuraMesh && hero.zeusStormAuraMat) {
      const auraWindow = abT < 0.62 ? Math.max(0, 1 - Math.max(0, abT - 0.28) / 0.34) : 0;
      const auraInt = pose.active
        ? Math.min(1.35, Math.max(pose.stormIntensity, pose.coronaSurge) * auraWindow * (0.78 + 0.35 * Math.sin(t * 56)))
        : 0;
      hero.zeusStormAuraMesh.visible = auraInt > 0.02;
      hero.zeusStormAuraMat.uniforms.uTime.value = t;
      hero.zeusStormAuraMat.uniforms.uIntensity.value = auraInt;
    }

    const boltGroup = hero.rightArm.userData.lightningBolt as THREE.Group | undefined;
    if (boltGroup) {
      const boltScale =
        0.84 * (1.0 + (pose.active ? pose.windup * 0.36 + pose.hurl * 0.26 + pose.spearExtension * 0.34 : 0));
      boltGroup.scale.setScalar(boltScale);
      boltGroup.position.set(
        0.02,
        0.06 + (pose.active ? pose.spearExtension * 0.24 : 0),
        0.08 + (pose.active ? pose.spearExtension * 0.44 : 0),
      );
      if (Array.isArray(boltGroup.userData.arcs)) {
        const arcs = boltGroup.userData.arcs as THREE.Mesh[];
        for (let i = 0; i < arcs.length; i++) {
          arcs[i].rotation.y = t * (4.5 + i * 1.8 + stormSurge * 14.0);
        }
      }
    }
    const stormOrb = hero.leftArm.userData.stormOrb as THREE.Group | undefined;
    if (stormOrb) {
      const scOrb = 0.92 + Math.sin(t * 9.0) * 0.1 + thunderFlash * 0.25 + stormSurge * 0.85;
      stormOrb.scale.setScalar(scOrb);
    }
  }

  updateHeroEyes(eyeAnim, hero.leftEye, hero.rightEye, t, dt);
}

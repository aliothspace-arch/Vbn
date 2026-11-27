import * as THREE from 'three';

export type TerrainReactionKind = 'kinetic' | 'explosion' | 'lightning' | 'abyssal';

export const MAX_TERRAIN_IMPACTS = 12;
export const MAX_TERRAIN_WAVES = 6;

export const TERRAIN_FIELD_MIN_X = -36;
export const TERRAIN_FIELD_MAX_X = 48;
export const TERRAIN_FIELD_MIN_Z = -24;
export const TERRAIN_FIELD_MAX_Z = 24;
export const TERRAIN_FIELD_WIDTH = TERRAIN_FIELD_MAX_X - TERRAIN_FIELD_MIN_X; // 84m
export const TERRAIN_FIELD_DEPTH = TERRAIN_FIELD_MAX_Z - TERRAIN_FIELD_MIN_Z; // 48m
export const TERRAIN_FIELD_NX = 336; // ~0.25m texel resolution
export const TERRAIN_FIELD_NZ = 192;

export const TERRAIN_KIND_ID: Record<TerrainReactionKind, number> = {
  kinetic: 0,
  explosion: 1,
  lightning: 2,
  abyssal: 3,
};

export interface TerrainImpactTrigger {
  kind: TerrainReactionKind;
  x: number;
  z: number;
  radius: number;
  depth: number;
  rimHeight?: number;
  waveRadius?: number;
  waveAmplitude?: number;
  waveDuration?: number;
  waveWidth?: number;
  seed?: number;
}

export interface TerrainImpactSlot {
  active: boolean;
  x: number;
  z: number;
  radius: number;
  depth: number;
  rimHeight: number;
  age: number;
  kind: TerrainReactionKind;
  kindId: number;
  seed: number;
}

export interface TerrainWaveSlot {
  active: boolean;
  x: number;
  z: number;
  age: number;
  duration: number;
  maxRadius: number;
  curRadius: number;
  amplitude: number;
  baseAmplitude: number;
  width: number;
  kindId: number;
}

export interface TerrainFloorSample {
  height: number;
  craterOffset: number;
  rubbleHeight: number;
  scorch: number;
  nx: number;
  ny: number;
  nz: number;
}

export interface TerrainReactionUniforms {
  uTerrainImpacts: { value: THREE.Vector4[] };
  uTerrainImpactMeta: { value: THREE.Vector4[] };
  uTerrainWaves: { value: THREE.Vector4[] };
  uTerrainWaveMeta: { value: THREE.Vector4[] };
  uTerrainReactionCounts: { value: THREE.Vector2 };
  uTerrainFieldTex: { value: THREE.DataTexture };
  uTerrainFieldBounds: { value: THREE.Vector4 };
  uTerrainFieldSize: { value: THREE.Vector2 };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function hash21(x: number, z: number): number {
  const s = Math.sin(x * 127.1 + z * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function valueNoise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash21(ix, iz);
  const b = hash21(ix + 1, iz);
  const c = hash21(ix, iz + 1);
  const d = hash21(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

/**
 * Computes protection mask around the slingshot wooden pad (-19.5, 0) so craters
 * never leave the slingshot base floating above depressed soil.
 */
export function computeSlingshotPadMask(x: number, z: number): number {
  const d = Math.hypot(x + 19.5, z);
  return smoothstep(1.6, 3.4, d);
}

/**
 * Pure reference evaluator matching the GPU terrain vertex displacement for craters
 * (concave central pit + raised displaced ejecta berm around ~0.94 * radius).
 */
export function evaluateCraterHeightOffset(
  x: number,
  z: number,
  impacts: ReadonlyArray<Pick<TerrainImpactSlot, 'active' | 'x' | 'z' | 'radius' | 'depth' | 'rimHeight'>>,
): number {
  let minBowl = 0;
  let rimSum = 0;
  for (let i = 0; i < impacts.length; i++) {
    const imp = impacts[i];
    if (!imp.active || imp.radius <= 0.05) continue;
    const dist = Math.hypot(x - imp.x, z - imp.z);
    if (dist > imp.radius * 1.45) continue;
    const u = dist / imp.radius;
    // Smooth cosine-Gaussian central crater bowl inside u <= 0.85
    const bowl = u < 0.85 ? -imp.depth * Math.pow(1 - (u / 0.85) * (u / 0.85), 1.65) : 0;
    // Displaced soil/turf berm crest peaking around u = 0.94
    const rim = imp.rimHeight * Math.exp(-Math.pow((u - 0.94) / 0.24, 2));
    if (bowl < minBowl) {
      minBowl = bowl;
    }
    rimSum += rim;
  }
  const padMask = computeSlingshotPadMask(x, z);
  return clamp(minBowl + Math.min(0.45, rimSum), -0.96, 0.48) * padMask;
}

/**
 * Pure reference evaluator matching the GPU traveling Rayleigh seismic ground wave.
 */
export function evaluateSeismicWaveOffset(
  x: number,
  z: number,
  waves: ReadonlyArray<Pick<TerrainWaveSlot, 'active' | 'x' | 'z' | 'curRadius' | 'amplitude' | 'width'>>,
): number {
  let sum = 0;
  for (let i = 0; i < waves.length; i++) {
    const w = waves[i];
    if (!w.active || w.amplitude <= 0.001) continue;
    const dist = Math.hypot(x - w.x, z - w.z);
    const delta = dist - w.curRadius;
    if (Math.abs(delta) > w.width * 2.2) continue;
    const env = Math.exp(-(delta * delta) / (w.width * w.width));
    const phase = Math.cos((delta / w.width) * Math.PI * 0.9);
    sum += w.amplitude * env * phase;
  }
  return clamp(sum, -0.32, 0.32) * computeSlingshotPadMask(x, z);
}

/**
 * Unlimited persistent heightfield + scorch + settled-rubble GPU DataTexture
 * backing the playable arena (`[-36..48] x [-24..24]m`).
 * Channels per texel (RGBA FloatType):
 * - R: Persistent crater pit / displaced berm vertical offset (meters, [-1.35..0.62])
 * - G: Accumulated settled rubble thickness (meters, [0..0.85])
 * - B: Scorch / disturbed soil mask [0..1]
 * - A: Packed scar type + seed (`0` = pristine, `kindId + 0.1 + fract(seed)*0.75`)
 */
export class PersistentTerrainField {
  public readonly nx = TERRAIN_FIELD_NX;
  public readonly nz = TERRAIN_FIELD_NZ;
  public readonly minX = TERRAIN_FIELD_MIN_X;
  public readonly maxX = TERRAIN_FIELD_MAX_X;
  public readonly minZ = TERRAIN_FIELD_MIN_Z;
  public readonly maxZ = TERRAIN_FIELD_MAX_Z;
  public readonly width = TERRAIN_FIELD_WIDTH;
  public readonly depth = TERRAIN_FIELD_DEPTH;
  public readonly cellDx = TERRAIN_FIELD_WIDTH / (TERRAIN_FIELD_NX - 1);
  public readonly cellDz = TERRAIN_FIELD_DEPTH / (TERRAIN_FIELD_NZ - 1);

  public readonly data = new Float32Array(TERRAIN_FIELD_NX * TERRAIN_FIELD_NZ * 4);
  public readonly texture: THREE.DataTexture;
  public totalCraterStamps = 0;
  public hasAnyModification = false;

  private readonly relaxScratch = new Float32Array(TERRAIN_FIELD_NX * TERRAIN_FIELD_NZ);

  constructor() {
    this.texture = new THREE.DataTexture(
      this.data,
      this.nx,
      this.nz,
      THREE.RGBAFormat,
      THREE.FloatType,
    );
    // Use NearestFilter on GPU + manual bilinear texelFetch in GLSL for 100% WebGL2 & SwiftShader compatibility
    this.texture.minFilter = THREE.NearestFilter;
    this.texture.magFilter = THREE.NearestFilter;
    this.texture.wrapS = THREE.ClampToEdgeWrapping;
    this.texture.wrapT = THREE.ClampToEdgeWrapping;
    this.texture.generateMipmaps = false;
    this.texture.needsUpdate = true;
  }

  public stampImpact(
    kind: TerrainReactionKind,
    cx: number,
    cz: number,
    radius: number,
    depth: number,
    rimHeight: number,
    seed: number,
  ): void {
    const maxR = radius * 1.6;
    if (maxR < 0.2) return;

    const ix0 = Math.max(0, Math.floor(((cx - maxR - this.minX) / this.width) * (this.nx - 1)));
    const ix1 = Math.min(this.nx - 1, Math.ceil(((cx + maxR - this.minX) / this.width) * (this.nx - 1)));
    const iz0 = Math.max(0, Math.floor(((cz - maxR - this.minZ) / this.depth) * (this.nz - 1)));
    const iz1 = Math.min(this.nz - 1, Math.ceil(((cz + maxR - this.minZ) / this.depth) * (this.nz - 1)));
    if (ix1 < ix0 || iz1 < iz0) return;

    const kindId = TERRAIN_KIND_ID[kind];
    const seedFrac = ((seed * 0.1731) % 1 + 1) % 1;
    const packedKindSeed = kindId + 0.1 + seedFrac * 0.78;
    const isBlast = kind !== 'kinetic';

    for (let iz = iz0; iz <= iz1; iz++) {
      const wz = this.minZ + (iz / (this.nz - 1)) * this.depth;
      const dz = wz - cz;
      for (let ix = ix0; ix <= ix1; ix++) {
        const wx = this.minX + (ix / (this.nx - 1)) * this.width;
        const dx = wx - cx;
        const dist = Math.hypot(dx, dz);
        if (dist > maxR) continue;

        const padMask = computeSlingshotPadMask(wx, wz);
        if (padMask <= 0.001) continue;

        const u = dist / radius;
        const ang = Math.atan2(dz, dx);
        const angMask = smoothstep(0.14, 0.54, u);
        const nWarp = (valueNoise2D(wx * 0.85 + seed, wz * 0.85 - seed) - 0.5) * 0.12;
        const angJagged =
          (Math.sin(ang * 7.0 + seed * 3.1) * 0.055 +
            Math.sin(ang * 13.0 - seed * 5.7) * 0.032 +
            Math.cos(ang * 19.0 + seed * 1.9) * 0.018) *
            angMask +
          nWarp * angMask;
        const uShape = Math.max(0, u + angJagged);

        // Radial tectonic fault trenches cutting outward from pit wall through berm
        const faultPhase = Math.abs(
          Math.sin(ang * 5.5 + valueNoise2D(ang * 2.2, seed) * 2.2 + seed),
        );
        const radialTrench =
          (1.0 - smoothstep(0.03, 0.14, faultPhase)) *
          smoothstep(0.24, 0.52, u) *
          (1.0 - smoothstep(0.95, 1.42, u));
        const trenchDepth = (isBlast ? 0.12 : 0.04) * depth;

        let newBowl = 0;
        if (uShape < 0.85) {
          const q = Math.max(0, 1 - (uShape / 0.85) * (uShape / 0.85));
          const terrace =
            isBlast && uShape > 0.20
              ? Math.sin(uShape * 15.0) * 0.024 * smoothstep(0.20, 0.70, uShape) * depth
              : 0;
          newBowl = -depth * Math.pow(q, 1.65) - radialTrench * trenchDepth + terrace;
        } else if (radialTrench > 0.01) {
          newBowl = -radialTrench * trenchDepth;
        }

        const rimHarmonic = clamp(
          1.0 +
            Math.sin(ang * 7.0 + seed * 2.3) * 0.055 +
            Math.cos(ang * 11.0 - seed * 4.1) * 0.035,
          0.91,
          1.09,
        );
        const rimCut = 1.0 - radialTrench * 0.45;
        const newRim = rimHeight * Math.exp(-Math.pow((u - 0.94) / 0.24, 2)) * rimHarmonic * rimCut;

        const idx = (iz * this.nx + ix) * 4;
        const prevH = this.data[idx];

        // Cumulative excavation: carve deeper if overlapping existing pit, pile berm outward
        let nextH: number;
        if (newBowl < -0.004) {
          const overlapDeepen = prevH < 0 ? newBowl * 0.26 * Math.min(1, -prevH / Math.max(0.2, depth)) : 0;
          nextH = Math.min(prevH + newRim * 0.35, newBowl + overlapDeepen);
        } else {
          // Berm material adds onto surrounding soil without filling existing deep pit centers
          const pitShield = prevH < -0.08 ? Math.max(0.15, 1 + prevH * 1.4) : 1.0;
          nextH = prevH + newRim * pitShield;
        }
        this.data[idx] = clamp(nextH, -1.35, 0.62) * padMask;

        // Clear/compress previous loose rubble inside central blast core
        if (u < 0.72 && isBlast) {
          this.data[idx + 1] *= smoothstep(0.18, 0.72, u);
        }

        // Persistent scorch / soil disturbance intensity + dominant scar type
        const scarW = clamp((1.0 - smoothstep(0.65, 1.40, uWarpedForScorch(u, wx, wz, ang, seed))) * padMask, 0, 1);
        const weightedScar = (isBlast ? scarW : scarW * 0.68);
        const prevScorch = this.data[idx + 2];
        if (weightedScar > 0.01) {
          this.data[idx + 2] = Math.max(prevScorch, weightedScar);
          if (weightedScar >= prevScorch * 0.72 || this.data[idx + 3] < 0.05) {
            this.data[idx + 3] = packedKindSeed;
          }
        }
      }
    }

    // Angle-of-repose thermal soil relaxation (talus smoothing for over-steep cliffs > ~42 deg)
    const rx0 = Math.max(1, ix0 - 2);
    const rx1 = Math.min(this.nx - 2, ix1 + 2);
    const rz0 = Math.max(1, iz0 - 2);
    const rz1 = Math.min(this.nz - 2, iz1 + 2);
    const maxTalusDiff = 0.245; // ~0.98m/m over 0.25m texel step preserves crisp 0.6-0.8m craters, relaxes stacked cliffs
    for (let pass = 0; pass < 2; pass++) {
      for (let iz = rz0; iz <= rz1; iz++) {
        for (let ix = rx0; ix <= rx1; ix++) {
          this.relaxScratch[iz * this.nx + ix] = this.data[(iz * this.nx + ix) * 4];
        }
      }
      for (let iz = rz0; iz <= rz1; iz++) {
        for (let ix = rx0; ix <= rx1; ix++) {
          const c = this.relaxScratch[iz * this.nx + ix];
          const n0 = this.relaxScratch[iz * this.nx + (ix - 1)];
          const n1 = this.relaxScratch[iz * this.nx + (ix + 1)];
          const n2 = this.relaxScratch[(iz - 1) * this.nx + ix];
          const n3 = this.relaxScratch[(iz + 1) * this.nx + ix];
          let delta = 0;
          const d0 = n0 - c;
          if (Math.abs(d0) > maxTalusDiff) delta += Math.sign(d0) * (Math.abs(d0) - maxTalusDiff) * 0.22;
          const d1 = n1 - c;
          if (Math.abs(d1) > maxTalusDiff) delta += Math.sign(d1) * (Math.abs(d1) - maxTalusDiff) * 0.22;
          const d2 = n2 - c;
          if (Math.abs(d2) > maxTalusDiff) delta += Math.sign(d2) * (Math.abs(d2) - maxTalusDiff) * 0.22;
          const d3 = n3 - c;
          if (Math.abs(d3) > maxTalusDiff) delta += Math.sign(d3) * (Math.abs(d3) - maxTalusDiff) * 0.22;
          if (delta !== 0) {
            const wx = this.minX + (ix / (this.nx - 1)) * this.width;
            const wz = this.minZ + (iz / (this.nz - 1)) * this.depth;
            this.data[(iz * this.nx + ix) * 4] = clamp(c + delta, -1.35, 0.62) * computeSlingshotPadMask(wx, wz);
          }
        }
      }
    }

    this.totalCraterStamps++;
    this.hasAnyModification = true;
    this.texture.needsUpdate = true;
  }

  /**
   * Accumulates settled physical rubble thickness into channel G so terrain,
   * physics bodies, and falling debris pile cleanly atop wreckage.
   */
  public stampRubble(cx: number, cz: number, radius: number, thickness: number): void {
    const maxR = clamp(radius, 0.28, 2.2);
    const ix0 = Math.max(0, Math.floor(((cx - maxR - this.minX) / this.width) * (this.nx - 1)));
    const ix1 = Math.min(this.nx - 1, Math.ceil(((cx + maxR - this.minX) / this.width) * (this.nx - 1)));
    const iz0 = Math.max(0, Math.floor(((cz - maxR - this.minZ) / this.depth) * (this.nz - 1)));
    const iz1 = Math.min(this.nz - 1, Math.ceil(((cz + maxR - this.minZ) / this.depth) * (this.nz - 1)));
    if (ix1 < ix0 || iz1 < iz0) return;

    const addPeak = clamp(thickness, 0.015, 0.26);
    for (let iz = iz0; iz <= iz1; iz++) {
      const wz = this.minZ + (iz / (this.nz - 1)) * this.depth;
      const dz = wz - cz;
      for (let ix = ix0; ix <= ix1; ix++) {
        const wx = this.minX + (ix / (this.nx - 1)) * this.width;
        const dx = wx - cx;
        const u = Math.hypot(dx, dz) / maxR;
        if (u >= 1) continue;
        const padMask = computeSlingshotPadMask(wx, wz);
        if (padMask <= 0.01) continue;
        const bell = Math.pow(1 - u * u, 1.4);
        const idx = (iz * this.nx + ix) * 4;
        const prevG = this.data[idx + 1];
        // Soft saturation up to 0.72m rubble bed
        const room = Math.max(0, 0.72 - prevG) / 0.72;
        this.data[idx + 1] = clamp(prevG + addPeak * bell * room * padMask, 0, 0.72);
      }
    }
    this.hasAnyModification = true;
    this.texture.needsUpdate = true;
  }

  public sampleBilinearChannels(x: number, z: number): { r: number; g: number; b: number } {
    if (!this.hasAnyModification) return { r: 0, g: 0, b: 0 };
    if (x < this.minX || x > this.maxX || z < this.minZ || z > this.maxZ) {
      return { r: 0, g: 0, b: 0 };
    }
    const fx = ((x - this.minX) / this.width) * (this.nx - 1);
    const fz = ((z - this.minZ) / this.depth) * (this.nz - 1);
    const ix0 = clamp(Math.floor(fx), 0, this.nx - 2);
    const iz0 = clamp(Math.floor(fz), 0, this.nz - 2);
    const tx = clamp(fx - ix0, 0, 1);
    const tz = clamp(fz - iz0, 0, 1);

    const i00 = (iz0 * this.nx + ix0) * 4;
    const i10 = (iz0 * this.nx + ix0 + 1) * 4;
    const i01 = ((iz0 + 1) * this.nx + ix0) * 4;
    const i11 = ((iz0 + 1) * this.nx + ix0 + 1) * 4;

    const r0 = this.data[i00] + (this.data[i10] - this.data[i00]) * tx;
    const r1 = this.data[i01] + (this.data[i11] - this.data[i01]) * tx;
    const g0 = this.data[i00 + 1] + (this.data[i10 + 1] - this.data[i00 + 1]) * tx;
    const g1 = this.data[i01 + 1] + (this.data[i11 + 1] - this.data[i01 + 1]) * tx;
    const b0 = this.data[i00 + 2] + (this.data[i10 + 2] - this.data[i00 + 2]) * tx;
    const b1 = this.data[i01 + 2] + (this.data[i11 + 2] - this.data[i01 + 2]) * tx;

    return {
      r: r0 + (r1 - r0) * tz,
      g: g0 + (g1 - g0) * tz,
      b: b0 + (b1 - b0) * tz,
    };
  }

  public sampleFloor(
    x: number,
    z: number,
    baseHeightFn?: (x: number, z: number) => number,
    out?: TerrainFloorSample,
  ): TerrainFloorSample {
    const res = out ?? { height: 0, craterOffset: 0, rubbleHeight: 0, scorch: 0, nx: 0, ny: 1, nz: 0 };
    const baseY = baseHeightFn ? baseHeightFn(x, z) : 0;
    if (!this.hasAnyModification || x < this.minX || x > this.maxX || z < this.minZ || z > this.maxZ) {
      if (baseHeightFn) {
        const eps = 0.25;
        const hL = baseHeightFn(x - eps, z);
        const hR = baseHeightFn(x + eps, z);
        const hD = baseHeightFn(x, z - eps);
        const hU = baseHeightFn(x, z + eps);
        const gx = (hR - hL) / (2 * eps);
        const gz = (hU - hD) / (2 * eps);
        const invLen = 1 / Math.hypot(gx, 1, gz);
        res.nx = -gx * invLen;
        res.ny = invLen;
        res.nz = -gz * invLen;
      } else {
        res.nx = 0;
        res.ny = 1;
        res.nz = 0;
      }
      res.height = baseY;
      res.craterOffset = 0;
      res.rubbleHeight = 0;
      res.scorch = 0;
      return res;
    }

    const c = this.sampleBilinearChannels(x, z);
    const eps = this.cellDx;
    const cL = this.sampleBilinearChannels(x - eps, z);
    const cR = this.sampleBilinearChannels(x + eps, z);
    const cD = this.sampleBilinearChannels(x, z - eps);
    const cU = this.sampleBilinearChannels(x, z + eps);

    const hL = (baseHeightFn ? baseHeightFn(x - eps, z) : 0) + cL.r + cL.g * 0.72;
    const hR = (baseHeightFn ? baseHeightFn(x + eps, z) : 0) + cR.r + cR.g * 0.72;
    const hD = (baseHeightFn ? baseHeightFn(x, z - eps) : 0) + cD.r + cD.g * 0.72;
    const hU = (baseHeightFn ? baseHeightFn(x, z + eps) : 0) + cU.r + cU.g * 0.72;

    const gx = (hR - hL) / (2 * eps);
    const gz = (hU - hD) / (2 * eps);
    const invLen = 1 / Math.hypot(gx, 1, gz);

    res.craterOffset = c.r;
    res.rubbleHeight = c.g * 0.72;
    res.scorch = c.b;
    res.height = baseY + res.craterOffset + res.rubbleHeight;
    res.nx = -gx * invLen;
    res.ny = invLen;
    res.nz = -gz * invLen;
    return res;
  }

  public reset(): void {
    this.data.fill(0);
    this.totalCraterStamps = 0;
    this.hasAnyModification = false;
    this.texture.needsUpdate = true;
  }

  public dispose(): void {
    this.texture.dispose();
  }
}

function uWarpedForScorch(u: number, wx: number, wz: number, ang: number, seed: number): number {
  const fbm = (valueNoise2D(wx * 1.85 + seed, wz * 1.85 + seed) - 0.5) * 0.30;
  const rays = Math.sin(ang * 7.0 + seed * 3.1) * 0.08 + Math.sin(ang * 13.0 - seed * 5.7) * 0.04;
  return u + fbm + rays * smoothstep(0.12, 0.62, u);
}

/**
 * Zero-allocation manager for unlimited persistent terrain craters/rubble
 * plus traveling seismic Rayleigh shockwaves shared with terrain & meadow grass shaders.
 */
export class TerrainReactionController {
  public readonly impacts: TerrainImpactSlot[] = [];
  public readonly waves: TerrainWaveSlot[] = [];
  public readonly field = new PersistentTerrainField();
  public readonly uniforms: TerrainReactionUniforms;

  private seedCounter = 1.37;

  constructor() {
    const impactGeom: THREE.Vector4[] = [];
    const impactMeta: THREE.Vector4[] = [];
    for (let i = 0; i < MAX_TERRAIN_IMPACTS; i++) {
      this.impacts.push({
        active: false,
        x: 0,
        z: 0,
        radius: 0,
        depth: 0,
        rimHeight: 0,
        age: 0,
        kind: 'kinetic',
        kindId: 0,
        seed: 0,
      });
      impactGeom.push(new THREE.Vector4(0, 0, 0, 0));
      impactMeta.push(new THREE.Vector4(0, 0, 0, 0));
    }

    const waveGeom: THREE.Vector4[] = [];
    const waveMeta: THREE.Vector4[] = [];
    for (let i = 0; i < MAX_TERRAIN_WAVES; i++) {
      this.waves.push({
        active: false,
        x: 0,
        z: 0,
        age: 0,
        duration: 0.65,
        maxRadius: 12,
        curRadius: 0,
        amplitude: 0,
        baseAmplitude: 0,
        width: 1.8,
        kindId: 0,
      });
      waveGeom.push(new THREE.Vector4(0, 0, 0, 0));
      waveMeta.push(new THREE.Vector4(1.8, 0, 0, 0));
    }

    this.uniforms = {
      uTerrainImpacts: { value: impactGeom },
      uTerrainImpactMeta: { value: impactMeta },
      uTerrainWaves: { value: waveGeom },
      uTerrainWaveMeta: { value: waveMeta },
      uTerrainReactionCounts: { value: new THREE.Vector2(0, 0) },
      uTerrainFieldTex: { value: this.field.texture },
      uTerrainFieldBounds: {
        value: new THREE.Vector4(
          TERRAIN_FIELD_MIN_X,
          TERRAIN_FIELD_MIN_Z,
          1 / TERRAIN_FIELD_WIDTH,
          1 / TERRAIN_FIELD_DEPTH,
        ),
      },
      uTerrainFieldSize: { value: new THREE.Vector2(TERRAIN_FIELD_NX, TERRAIN_FIELD_NZ) },
    };
  }

  public trigger(ev: TerrainImpactTrigger): void {
    const padMask = computeSlingshotPadMask(ev.x, ev.z);
    const kindId = TERRAIN_KIND_ID[ev.kind];
    const radius = clamp(ev.radius, 0.55, 10.5);
    const depth = clamp(ev.depth * padMask, 0, 0.92);
    const rimHeight = clamp((ev.rimHeight ?? depth * 0.48) * padMask, 0, 0.46);
    const assignedSeed = ev.seed ?? ((this.seedCounter + 13.37) % 1000);
    if (ev.seed === undefined) {
      this.seedCounter = assignedSeed;
    }

    // 0. Permanently stamp into unlimited persistent terrain field DataTexture
    if (radius > 0.5 && (depth > 0.002 || rimHeight > 0.002)) {
      this.field.stampImpact(ev.kind, ev.x, ev.z, radius, depth, rimHeight, assignedSeed);
    }

    // 1. Allocate or merge recent crater/scar slot for live glowing coals / shock metadata
    if (radius > 0.5) {
      let merged = false;
      if (ev.kind === 'kinetic') {
        for (let i = 0; i < this.impacts.length; i++) {
          const s = this.impacts[i];
          if (!s.active || s.kind !== 'kinetic') continue;
          const dist = Math.hypot(s.x - ev.x, s.z - ev.z);
          if (dist < Math.max(0.95, s.radius * 0.52)) {
            s.x = s.x * 0.65 + ev.x * 0.35;
            s.z = s.z * 0.65 + ev.z * 0.35;
            s.radius = Math.min(2.9, Math.max(s.radius, radius) + 0.18);
            s.depth = Math.min(0.26, Math.max(s.depth, depth) + depth * 0.28);
            s.rimHeight = Math.min(0.16, Math.max(s.rimHeight, rimHeight) + 0.018);
            s.age = 0;
            this.syncImpactUniform(i);
            merged = true;
            break;
          }
        }
      }

      if (!merged) {
        let slotIdx = this.impacts.findIndex((s) => !s.active);
        if (slotIdx < 0) {
          let oldestKinetic = -1;
          let oldestKineticAge = -1;
          let oldestAny = 0;
          let oldestAnyAge = -1;
          for (let i = 0; i < this.impacts.length; i++) {
            const s = this.impacts[i];
            if (s.kind === 'kinetic' && s.age > oldestKineticAge) {
              oldestKineticAge = s.age;
              oldestKinetic = i;
            }
            if (s.age > oldestAnyAge) {
              oldestAnyAge = s.age;
              oldestAny = i;
            }
          }
          slotIdx = oldestKinetic >= 0 ? oldestKinetic : oldestAny;
        }

        const slot = this.impacts[slotIdx];
        slot.active = true;
        slot.x = ev.x;
        slot.z = ev.z;
        slot.radius = radius;
        slot.depth = depth;
        slot.rimHeight = rimHeight;
        slot.age = 0;
        slot.kind = ev.kind;
        slot.kindId = kindId;
        slot.seed = assignedSeed;
        this.syncImpactUniform(slotIdx);
      }
    }

    // 2. Spawn traveling seismic Rayleigh wave if wave amplitude > 0
    const waveAmp = clamp((ev.waveAmplitude ?? 0) * padMask, 0, 0.32);
    if (waveAmp > 0.015) {
      let wIdx = this.waves.findIndex((w) => !w.active);
      if (wIdx < 0) {
        wIdx = 0;
        let maxProgress = -1;
        for (let i = 0; i < this.waves.length; i++) {
          const p = this.waves[i].age / Math.max(0.05, this.waves[i].duration);
          if (p > maxProgress) {
            maxProgress = p;
            wIdx = i;
          }
        }
      }
      const w = this.waves[wIdx];
      w.active = true;
      w.x = ev.x;
      w.z = ev.z;
      w.age = 0;
      w.duration = clamp(ev.waveDuration ?? 0.65, 0.25, 1.4);
      w.maxRadius = clamp(ev.waveRadius ?? radius * 3.1, 4.0, 26.0);
      w.curRadius = Math.max(0.35, radius * 0.25);
      w.baseAmplitude = waveAmp;
      w.amplitude = waveAmp;
      w.width = clamp(ev.waveWidth ?? 1.75, 0.8, 3.5);
      w.kindId = kindId;
      this.syncWaveUniform(wIdx);
    }
    this.syncActiveBounds();
  }

  public stampRubble(x: number, z: number, radius: number, thickness: number): void {
    this.field.stampRubble(x, z, radius, thickness);
  }

  public step(dt: number): void {
    if (dt <= 0) return;

    for (let i = 0; i < this.impacts.length; i++) {
      const s = this.impacts[i];
      if (!s.active) continue;
      s.age += dt;
      this.uniforms.uTerrainImpactMeta.value[i].x = s.age;
    }

    let waveDeactivated = false;
    for (let i = 0; i < this.waves.length; i++) {
      const w = this.waves[i];
      if (!w.active) continue;
      w.age += dt;
      if (w.age >= w.duration) {
        w.active = false;
        w.amplitude = 0;
        this.uniforms.uTerrainWaves.value[i].w = 0;
        this.uniforms.uTerrainWaveMeta.value[i].w = 0;
        waveDeactivated = true;
        continue;
      }
      const t = w.age / w.duration;
      w.curRadius = w.maxRadius * Math.pow(t, 0.62);
      const fade = Math.sin(Math.min(1, t / 0.12) * Math.PI * 0.5) * Math.pow(1 - t, 1.35);
      w.amplitude = w.baseAmplitude * fade;
      this.uniforms.uTerrainWaves.value[i].z = w.curRadius;
      this.uniforms.uTerrainWaves.value[i].w = w.amplitude;
      this.uniforms.uTerrainWaveMeta.value[i].z = t;
      this.uniforms.uTerrainWaveMeta.value[i].w = fade;
    }
    if (waveDeactivated) {
      this.syncActiveBounds();
    }
  }

  public evaluateHeightOffset(x: number, z: number): number {
    if (!this.field.hasAnyModification) return 0;
    const ch = this.field.sampleBilinearChannels(x, z);
    return ch.r + ch.g * 0.72;
  }

  public sampleFloor(
    x: number,
    z: number,
    baseHeightFn?: (x: number, z: number) => number,
    out?: TerrainFloorSample,
  ): TerrainFloorSample {
    return this.field.sampleFloor(x, z, baseHeightFn, out);
  }

  public reset(): void {
    this.field.reset();
    for (let i = 0; i < this.impacts.length; i++) {
      const s = this.impacts[i];
      s.active = false;
      s.radius = 0;
      s.depth = 0;
      s.rimHeight = 0;
      s.age = 0;
      this.uniforms.uTerrainImpacts.value[i].set(0, 0, 0, 0);
      this.uniforms.uTerrainImpactMeta.value[i].set(0, 0, 0, 0);
    }
    for (let i = 0; i < this.waves.length; i++) {
      const w = this.waves[i];
      w.active = false;
      w.amplitude = 0;
      w.curRadius = 0;
      w.age = 0;
      this.uniforms.uTerrainWaves.value[i].set(0, 0, 0, 0);
      this.uniforms.uTerrainWaveMeta.value[i].set(1.8, 0, 0, 0);
    }
    this.uniforms.uTerrainReactionCounts.value.set(0, 0);
  }

  private syncActiveBounds(): void {
    let impactBound = 0;
    for (let i = this.impacts.length - 1; i >= 0; i--) {
      if (this.impacts[i].active) {
        impactBound = i + 1;
        break;
      }
    }
    let waveBound = 0;
    for (let i = this.waves.length - 1; i >= 0; i--) {
      if (this.waves[i].active) {
        waveBound = i + 1;
        break;
      }
    }
    this.uniforms.uTerrainReactionCounts.value.set(impactBound, waveBound);
  }

  private syncImpactUniform(i: number): void {
    const s = this.impacts[i];
    this.uniforms.uTerrainImpacts.value[i].set(s.x, s.z, s.radius, s.depth);
    this.uniforms.uTerrainImpactMeta.value[i].set(s.age, s.kindId, s.rimHeight, s.seed);
  }

  private syncWaveUniform(i: number): void {
    const w = this.waves[i];
    this.uniforms.uTerrainWaves.value[i].set(w.x, w.z, w.curRadius, w.amplitude);
    this.uniforms.uTerrainWaveMeta.value[i].set(w.width, w.kindId, 0, 1);
  }
}

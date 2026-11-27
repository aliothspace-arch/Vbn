import * as THREE from 'three';
import type { BirdType, BlockMaterialType, Quat, Vec3 } from './types';
import type { TextureLibrary } from './textures';
import { createFractureSurfaceMaterial, createSoilClodMaterial, groundHeightAt } from './models';
import {
  buildFractureBufferGeometry,
  createIronHardwareVariants,
  createSecondaryDebrisVariants,
  createSoilClodVariants,
  generateFracturePieces,
  type FracturePieceData,
} from './fracture';
import type { TerrainFloorSample } from './terrainReaction';

export interface ActiveBlockObstacle {
  position: Vec3;
  halfExtents: Vec3;
  quaternion?: Quat;
}

export interface HullBodyState {
  px: number;
  py: number;
  pz: number;
  vx: number;
  vy: number;
  vz: number;
  qx: number;
  qy: number;
  qz: number;
  qw: number;
  avx: number;
  avy: number;
  avz: number;
  invMass: number;
  invInertia: number;
  bounce: number;
  friction: number;
  contactPoints: Vec3[];
}

export interface HullFloorSolveResult {
  onGround: boolean;
  maxImpactVy: number;
  slipSpeed: number;
  contactX: number;
  contactY: number;
  contactZ: number;
}

const _hullResult: HullFloorSolveResult = {
  onGround: false,
  maxImpactVy: 0,
  slipSpeed: 0,
  contactX: 0,
  contactY: 0,
  contactZ: 0,
};

/**
 * Zero-allocation Multi-Point Convex Hull XPBD + impulse solver against terrain heightfield & slope normals.
 * Tests each extreme hull vertex so slabs & angular boulders tilt flush onto crater slopes and rubble piles.
 */
export function solveHullPointsAgainstFloor(
  c: HullBodyState,
  sampleFloor: (x: number, z: number, out: TerrainFloorSample) => TerrainFloorSample,
  floorOut: TerrainFloorSample,
  subDt: number,
): HullFloorSolveResult {
  _hullResult.onGround = false;
  _hullResult.maxImpactVy = 0;
  _hullResult.slipSpeed = 0;
  _hullResult.contactX = c.px;
  _hullResult.contactY = c.py;
  _hullResult.contactZ = c.pz;

  const pts = c.contactPoints;
  const ptCount = pts.length;
  if (ptCount === 0) return _hullResult;

  const qx = c.qx;
  const qy = c.qy;
  const qz = c.qz;
  const qw = c.qw;

  // First pass: find contacts and maximum penetration
  let hitCount = 0;
  let maxPen = 0;
  for (let i = 0; i < ptCount; i++) {
    const p = pts[i];
    // q * p * q^-1
    const ix = qw * p.x + qy * p.z - qz * p.y;
    const iy = qw * p.y + qz * p.x - qx * p.z;
    const iz = qw * p.z + qx * p.y - qy * p.x;
    const iw = -qx * p.x - qy * p.y - qz * p.z;

    const rx = ix * qw + iw * -qx + iy * -qz - iz * -qy;
    const ry = iy * qw + iw * -qy + iz * -qx - ix * -qz;
    const rz = iz * qw + iw * -qz + ix * -qy - iy * -qx;

    const wx = c.px + rx;
    const wy = c.py + ry;
    const wz = c.pz + rz;

    const fl = sampleFloor(wx, wz, floorOut);
    const pen = (fl.height - wy) * fl.ny;
    if (pen <= -0.025) continue;

    if (pen > 0) {
      hitCount++;
      if (pen > maxPen) {
        maxPen = pen;
        _hullResult.contactX = wx;
        _hullResult.contactY = fl.height;
        _hullResult.contactZ = wz;
      }
    }
  }

  if (hitCount === 0 && maxPen <= 0) {
    // Check resting tolerance within 2.5cm of floor
    for (let i = 0; i < ptCount; i++) {
      const p = pts[i];
      const ix = qw * p.x + qy * p.z - qz * p.y;
      const iy = qw * p.y + qz * p.x - qx * p.z;
      const iz = qw * p.z + qx * p.y - qy * p.x;
      const iw = -qx * p.x - qy * p.y - qz * p.z;
      const rx = ix * qw + iw * -qx + iy * -qz - iz * -qy;
      const ry = iy * qw + iw * -qy + iz * -qx - ix * -qz;
      const rz = iz * qw + iw * -qz + ix * -qy - iy * -qx;
      const fl = sampleFloor(c.px + rx, c.pz + rz, floorOut);
      if (c.py + ry <= fl.height + 0.024 && c.vy <= 0.45 && c.vy >= -0.95) {
        _hullResult.onGround = true;
        break;
      }
    }
    return _hullResult;
  }

  _hullResult.onGround = true;
  const invContactScale = 1 / Math.max(1, hitCount);

  for (let i = 0; i < ptCount; i++) {
    const p = pts[i];
    const ix = qw * p.x + qy * p.z - qz * p.y;
    const iy = qw * p.y + qz * p.x - qx * p.z;
    const iz = qw * p.z + qx * p.y - qy * p.x;
    const iw = -qx * p.x - qy * p.y - qz * p.z;

    const rx = ix * qw + iw * -qx + iy * -qz - iz * -qy;
    const ry = iy * qw + iw * -qy + iz * -qx - ix * -qz;
    const rz = iz * qw + iw * -qz + ix * -qy - iy * -qx;

    const wx = c.px + rx;
    const wy = c.py + ry;
    const wz = c.pz + rz;

    const fl = sampleFloor(wx, wz, floorOut);
    const pen = (fl.height - wy) * fl.ny;
    if (pen <= 0) continue;

    const nx = fl.nx;
    const ny = fl.ny;
    const nz = fl.nz;

    // XPBD positional + angular tilt compliance so polygonal slabs lie flush across slopes
    const rCrossNx = ry * nz - rz * ny;
    const rCrossNy = rz * nx - rx * nz;
    const rCrossNz = rx * ny - ry * nx;
    const wEff =
      c.invMass +
      c.invInertia * (rCrossNx * rCrossNx + rCrossNy * rCrossNy + rCrossNz * rCrossNz);

    if (wEff > 1e-6) {
      const posLambda = (pen * 0.72 * invContactScale) / wEff;
      c.px += nx * posLambda * c.invMass;
      c.py += ny * posLambda * c.invMass;
      c.pz += nz * posLambda * c.invMass;

      // Apply gentle positional tilt correction scaled by subDt
      const tiltScale = Math.min(0.45, subDt * 18) * posLambda * c.invInertia;
      c.avx += rCrossNx * tiltScale * 24;
      c.avy += rCrossNy * tiltScale * 24;
      c.avz += rCrossNz * tiltScale * 24;
    }

    // Velocity-level normal & Coulomb friction impulse at contact point
    const vpx = c.vx + (c.avy * rz - c.avz * ry);
    const vpy = c.vy + (c.avz * rx - c.avx * rz);
    const vpz = c.vz + (c.avx * ry - c.avy * rx);

    const vn = vpx * nx + vpy * ny + vpz * nz;
    if (vn < 0) {
      const impactVn = -vn;
      if (impactVn > _hullResult.maxImpactVy) {
        _hullResult.maxImpactVy = impactVn;
      }
      const e = impactVn > 1.35 ? c.bounce : 0.0;
      const jn = (-(1 + e) * vn * invContactScale) / Math.max(1e-5, wEff);

      const jnx = nx * jn;
      const jny = ny * jn;
      const jnz = nz * jn;
      c.vx += jnx * c.invMass;
      c.vy += jny * c.invMass;
      c.vz += jnz * c.invMass;
      c.avx += (ry * jnz - rz * jny) * c.invInertia;
      c.avy += (rz * jnx - rx * jnz) * c.invInertia;
      c.avz += (rx * jny - ry * jnx) * c.invInertia;

      // Tangent Coulomb friction
      const txRaw = vpx - nx * vn;
      const tyRaw = vpy - ny * vn;
      const tzRaw = vpz - nz * vn;
      const tLen = Math.hypot(txRaw, tyRaw, tzRaw);
      if (tLen > _hullResult.slipSpeed) {
        _hullResult.slipSpeed = tLen;
      }
      if (tLen > 1e-4) {
        const tx = txRaw / tLen;
        const ty = tyRaw / tLen;
        const tz = tzRaw / tLen;
        const rCtX = ry * tz - rz * ty;
        const rCtY = rz * tx - rx * tz;
        const rCtZ = rx * ty - ry * tx;
        const wTang =
          c.invMass + c.invInertia * (rCtX * rCtX + rCtY * rCtY + rCtZ * rCtZ);
        const jtRaw = (-tLen * invContactScale) / Math.max(1e-5, wTang);
        const maxFric = jn * c.friction;
        const jt = Math.max(-maxFric, Math.min(maxFric, jtRaw));

        const jfx = tx * jt;
        const jfy = ty * jt;
        const jfz = tz * jt;
        c.vx += jfx * c.invMass;
        c.vy += jfy * c.invMass;
        c.vz += jfz * c.invMass;
        c.avx += (ry * jfz - rz * jfy) * c.invInertia;
        c.avy += (rz * jfx - rx * jfz) * c.invInertia;
        c.avz += (rx * jfy - ry * jfx) * c.invInertia;
      }
    }
  }

  return _hullResult;
}

export interface MaterialPhysicsTuning {
  gravity: number;
  bounce: number;
  slideFriction: number;
  airDrag: number;
  angDamp: number;
  spinScale: number;
}

const MATERIAL_DEBRIS_TUNING: Record<BlockMaterialType, MaterialPhysicsTuning> = {
  stone: {
    gravity: -22.0,
    bounce: 0.12,
    slideFriction: 0.66,
    airDrag: 0.992,
    angDamp: 0.72,
    spinScale: 7.5,
  },
  wood: {
    gravity: -19.5,
    bounce: 0.24,
    slideFriction: 0.76,
    airDrag: 0.986,
    angDamp: 0.82,
    spinScale: 14.5,
  },
  glass: {
    gravity: -19.0,
    bounce: 0.27,
    slideFriction: 0.93,
    airDrag: 0.988,
    angDamp: 0.9,
    spinScale: 18.0,
  },
  metal: {
    gravity: -24.5,
    bounce: 0.16,
    slideFriction: 0.68,
    airDrag: 0.994,
    angDamp: 0.76,
    spinScale: 6.2,
  },
};

/**
 * 2D spatial heightfield storing accumulated settled rubble height above groundHeightAt(x, z)
 * so falling fragments pile naturally atop earlier wreckage.
 */
class RubbleHeightfield {
  private readonly minX = -30;
  private readonly maxX = 42;
  private readonly minZ = -20;
  private readonly maxZ = 20;
  private readonly cellSize = 0.35;
  private readonly cols: number;
  private readonly rows: number;
  private heights: Float32Array;

  constructor() {
    this.cols = Math.ceil((this.maxX - this.minX) / this.cellSize);
    this.rows = Math.ceil((this.maxZ - this.minZ) / this.cellSize);
    this.heights = new Float32Array(this.cols * this.rows);
  }

  public reset(): void {
    this.heights.fill(0);
  }

  public sample(x: number, z: number): number {
    const cx = Math.floor((x - this.minX) / this.cellSize);
    const cz = Math.floor((z - this.minZ) / this.cellSize);
    if (cx < 0 || cx >= this.cols || cz < 0 || cz >= this.rows) return 0;
    return this.heights[cz * this.cols + cx];
  }

  public stamp(x: number, z: number, radiusX: number, radiusZ: number, addedHeight: number): void {
    const rx = Math.max(this.cellSize, radiusX);
    const rz = Math.max(this.cellSize, radiusZ);
    const c0 = Math.max(0, Math.floor((x - rx - this.minX) / this.cellSize));
    const c1 = Math.min(this.cols - 1, Math.ceil((x + rx - this.minX) / this.cellSize));
    const r0 = Math.max(0, Math.floor((z - rz - this.minZ) / this.cellSize));
    const r1 = Math.min(this.rows - 1, Math.ceil((z + rz - this.minZ) / this.cellSize));

    for (let r = r0; r <= r1; r++) {
      const cellZ = this.minZ + (r + 0.5) * this.cellSize;
      const nz = (cellZ - z) / rz;
      for (let c = c0; c <= c1; c++) {
        const cellX = this.minX + (c + 0.5) * this.cellSize;
        const nx = (cellX - x) / rx;
        const d2 = nx * nx + nz * nz;
        if (d2 >= 1) continue;
        const weight = 1 - d2;
        const idx = r * this.cols + c;
        this.heights[idx] = Math.min(2.6, this.heights[idx] + addedHeight * weight * 0.52);
      }
    }
  }
}

/**
 * Static merged demolition geometry chunk per material.
 * Sleeps settled Voronoi chunks into single draw-call static buffers with zero CPU cost.
 */
class StaticMergedDemolitionLayer {
  private readonly maxVertices = 36000; // 12,000 triangles per batch
  private scene: THREE.Scene;
  private material: THREE.Material;
  private castShadow: boolean;
  private batches: Array<{
    mesh: THREE.Mesh;
    pos: Float32Array;
    norm: Float32Array;
    uv: Float32Array;
    inner: Float32Array;
    vertCount: number;
  }> = [];

  private _v = new THREE.Vector3();
  private _n = new THREE.Vector3();
  private _normalMat = new THREE.Matrix3();

  constructor(scene: THREE.Scene, material: THREE.Material, castShadow: boolean) {
    this.scene = scene;
    this.material = material;
    this.castShadow = castShadow;
  }

  private createBatch() {
    const pos = new Float32Array(this.maxVertices * 3);
    const norm = new Float32Array(this.maxVertices * 3);
    const uv = new Float32Array(this.maxVertices * 2);
    const inner = new Float32Array(this.maxVertices);

    const geo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(pos, 3);
    const normAttr = new THREE.BufferAttribute(norm, 3);
    const uvAttr = new THREE.BufferAttribute(uv, 2);
    const innerAttr = new THREE.BufferAttribute(inner, 1);

    geo.setAttribute('position', posAttr);
    geo.setAttribute('normal', normAttr);
    geo.setAttribute('uv', uvAttr);
    geo.setAttribute('aInnerFace', innerAttr);
    geo.setDrawRange(0, 0);

    const mesh = new THREE.Mesh(geo, this.material);
    mesh.castShadow = this.castShadow;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    this.scene.add(mesh);

    const batch = { mesh, pos, norm, uv, inner, vertCount: 0 };
    this.batches.push(batch);
    return batch;
  }

  public appendGeometry(srcGeo: THREE.BufferGeometry, worldMatrix: THREE.Matrix4): void {
    const srcPos = srcGeo.attributes.position as THREE.BufferAttribute;
    const srcNorm = srcGeo.attributes.normal as THREE.BufferAttribute;
    const srcUv = srcGeo.attributes.uv as THREE.BufferAttribute;
    const srcInner = srcGeo.attributes.aInnerFace as THREE.BufferAttribute | undefined;
    if (!srcPos || !srcNorm) return;

    const count = srcPos.count;
    if (count === 0 || count > this.maxVertices) return;

    let batch = this.batches[this.batches.length - 1];
    if (!batch || batch.vertCount + count > this.maxVertices) {
      batch = this.createBatch();
    }

    this._normalMat.getNormalMatrix(worldMatrix);
    const base = batch.vertCount;

    for (let i = 0; i < count; i++) {
      this._v.fromBufferAttribute(srcPos, i).applyMatrix4(worldMatrix);
      this._n.fromBufferAttribute(srcNorm, i).applyMatrix3(this._normalMat).normalize();

      const pIdx = (base + i) * 3;
      batch.pos[pIdx] = this._v.x;
      batch.pos[pIdx + 1] = this._v.y;
      batch.pos[pIdx + 2] = this._v.z;

      batch.norm[pIdx] = this._n.x;
      batch.norm[pIdx + 1] = this._n.y;
      batch.norm[pIdx + 2] = this._n.z;

      const uIdx = (base + i) * 2;
      if (srcUv) {
        batch.uv[uIdx] = srcUv.getX(i);
        batch.uv[uIdx + 1] = srcUv.getY(i);
      }
      batch.inner[base + i] = srcInner ? srcInner.getX(i) : 0;
    }

    batch.vertCount += count;
    const geo = batch.mesh.geometry;
    geo.setDrawRange(0, batch.vertCount);
    (geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (geo.attributes.normal as THREE.BufferAttribute).needsUpdate = true;
    (geo.attributes.uv as THREE.BufferAttribute).needsUpdate = true;
    (geo.attributes.aInnerFace as THREE.BufferAttribute).needsUpdate = true;
  }

  public reset(): void {
    for (const b of this.batches) {
      this.scene.remove(b.mesh);
      b.mesh.geometry.dispose();
    }
    this.batches = [];
  }

  public dispose(): void {
    this.reset();
  }
}

interface ActiveVoronoiChunk extends HullBodyState {
  mesh: THREE.Mesh;
  material: BlockMaterialType;
  halfExtents: Vec3;
  supportRadius: number;
  boundRadius: number;
  age: number;
  sleepTimer: number;
  settledGroundHit: boolean;
  strikeCooldown: number;
  grindCooldown: number;
}

interface SecondaryDebrisItem {
  active: boolean;
  sleeping: boolean;
  px: number;
  py: number;
  pz: number;
  vx: number;
  vy: number;
  vz: number;
  rx: number;
  ry: number;
  rz: number;
  avx: number;
  avy: number;
  avz: number;
  sx: number;
  sy: number;
  sz: number;
  supportHeight: number;
  sleepTimer: number;
  age: number;
  transientLife: number; // < 0 means permanent persistent rubble
  transientMaxLife: number;
}

class PersistentInstancedPool {
  public mesh: THREE.InstancedMesh;
  private items: SecondaryDebrisItem[];
  private cursor = 0;
  private tuning: MaterialPhysicsTuning;
  private rubble: RubbleHeightfield;
  private terrainOffsetFn?: (x: number, z: number) => number;
  private terrainFloorFn?: (x: number, z: number, out?: TerrainFloorSample) => TerrainFloorSample;
  private floorScratch: TerrainFloorSample = {
    height: 0,
    craterOffset: 0,
    rubbleHeight: 0,
    scorch: 0,
    nx: 0,
    ny: 1,
    nz: 0,
  };
  private dummy = new THREE.Object3D();
  private color = new THREE.Color();
  private isTransient: boolean;

  constructor(
    scene: THREE.Scene,
    geometry: THREE.BufferGeometry,
    material: THREE.Material,
    capacity: number,
    tuning: MaterialPhysicsTuning,
    rubble: RubbleHeightfield,
    castShadow = false,
    isTransient = false,
    terrainOffsetFn?: (x: number, z: number) => number,
    terrainFloorFn?: (x: number, z: number, out?: TerrainFloorSample) => TerrainFloorSample,
  ) {
    this.tuning = tuning;
    this.rubble = rubble;
    this.isTransient = isTransient;
    this.terrainOffsetFn = terrainOffsetFn;
    this.terrainFloorFn = terrainFloorFn;

    this.mesh = new THREE.InstancedMesh(geometry, material, capacity);
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = castShadow;
    this.mesh.receiveShadow = true;
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(this.mesh);

    this.items = Array.from({ length: capacity }, () => ({
      active: false,
      sleeping: false,
      px: 0,
      py: -999,
      pz: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      rx: 0,
      ry: 0,
      rz: 0,
      avx: 0,
      avy: 0,
      avz: 0,
      sx: 0,
      sy: 0,
      sz: 0,
      supportHeight: 0.06,
      sleepTimer: 0,
      age: 0,
      transientLife: -1,
      transientMaxLife: 1,
    }));

    this.reset();
  }

  public reset(): void {
    this.cursor = 0;
    this.dummy.position.set(0, -999, 0);
    this.dummy.scale.set(0, 0, 0);
    this.dummy.updateMatrix();
    for (let i = 0; i < this.items.length; i++) {
      const p = this.items[i];
      p.active = false;
      p.sleeping = false;
      p.sleepTimer = 0;
      p.age = 0;
      this.mesh.setMatrixAt(i, this.dummy.matrix);
      this.mesh.setColorAt(i, this.color.setHex(0xffffff));
    }
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }

  public spawn(opts: {
    x: number;
    y: number;
    z: number;
    vx: number;
    vy: number;
    vz: number;
    sx: number;
    sy: number;
    sz: number;
    supportHeight?: number;
    spin?: number;
    hexColor: number;
    transientLife?: number;
  }): void {
    const idx = this.cursor;
    this.cursor = (this.cursor + 1) % this.items.length;
    const p = this.items[idx];
    const spin = opts.spin ?? this.tuning.spinScale;

    p.active = true;
    p.sleeping = false;
    p.px = opts.x;
    p.py = opts.y;
    p.pz = opts.z;
    p.vx = opts.vx;
    p.vy = opts.vy;
    p.vz = opts.vz;
    p.rx = Math.random() * Math.PI * 2;
    p.ry = Math.random() * Math.PI * 2;
    p.rz = Math.random() * Math.PI * 2;
    p.avx = (Math.random() - 0.5) * spin;
    p.avy = (Math.random() - 0.5) * spin;
    p.avz = (Math.random() - 0.5) * spin;
    p.sx = opts.sx;
    p.sy = opts.sy;
    p.sz = opts.sz;
    p.supportHeight = opts.supportHeight ?? 0.05;
    p.sleepTimer = 0;
    p.age = 0;
    p.transientLife = this.isTransient ? opts.transientLife ?? 1.8 : -1;
    p.transientMaxLife = p.transientLife;

    this.color.setHex(opts.hexColor);
    this.mesh.setColorAt(idx, this.color);
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;

    this.dummy.position.set(p.px, p.py, p.pz);
    this.dummy.rotation.set(p.rx, p.ry, p.rz);
    this.dummy.scale.set(p.sx, p.sy, p.sz);
    this.dummy.updateMatrix();
    this.mesh.setMatrixAt(idx, this.dummy.matrix);
    this.mesh.instanceMatrix.needsUpdate = true;
  }

  public applyBlastImpulse(ox: number, oy: number, oz: number, radius: number, strength: number): void {
    const rSq = radius * radius;
    for (let i = 0; i < this.items.length; i++) {
      const p = this.items[i];
      if (!p.active) continue;
      const dx = p.px - ox;
      const dy = p.py - oy;
      const dz = p.pz - oz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq >= rSq) continue;
      const dist = Math.max(0.25, Math.sqrt(dSq));
      const normD = dist / radius;
      const falloff = (1 - normD * normD) / (1 + 0.35 * normD * normD);
      const spd = strength * falloff;
      p.sleeping = false;
      p.sleepTimer = 0;
      p.vx += (dx / dist) * spd;
      p.vy += ((dy / dist) + 0.55) * spd;
      p.vz += (dz / dist) * spd;
      p.avx += (Math.random() - 0.5) * 20 * falloff;
      p.avy += (Math.random() - 0.5) * 14 * falloff;
      p.avz += (Math.random() - 0.5) * 20 * falloff;
    }
  }

  public update(dt: number, elapsed: number, flutter = 0): void {
    let dirty = false;
    const frameScale = dt * 60;
    const damp = Math.pow(this.tuning.airDrag, frameScale);
    const angAirDamp = Math.pow(0.985, frameScale);
    const slideF = Math.pow(this.tuning.slideFriction, frameScale);
    const angF = Math.pow(this.tuning.angDamp, frameScale);

    for (let i = 0; i < this.items.length; i++) {
      const p = this.items[i];
      if (!p.active || p.sleeping) continue;
      dirty = true;
      p.age += dt;

      if (this.isTransient && p.transientLife > 0) {
        p.transientLife -= dt;
        if (p.transientLife <= 0) {
          p.active = false;
          this.dummy.position.set(0, -999, 0);
          this.dummy.scale.set(0, 0, 0);
          this.dummy.updateMatrix();
          this.mesh.setMatrixAt(i, this.dummy.matrix);
          continue;
        }
      }

      p.vy += this.tuning.gravity * dt;
      p.vx *= damp;
      p.vy *= damp;
      p.vz *= damp;
      p.avx *= angAirDamp;
      p.avy *= angAirDamp;
      p.avz *= angAirDamp;

      if (flutter > 0) {
        p.vx += Math.sin(elapsed * 8.2 + i * 1.7) * flutter * dt;
        p.vz += Math.cos(elapsed * 7.1 + i * 2.1) * flutter * 0.7 * dt;
      }

      p.px += p.vx * dt;
      p.py += p.vy * dt;
      p.pz += p.vz * dt;

      let floorY: number;
      let slopeNx = 0;
      let slopeNy = 1;
      let slopeNz = 0;
      if (!this.isTransient && this.terrainFloorFn) {
        const fl = this.terrainFloorFn(p.px, p.pz, this.floorScratch);
        floorY = fl.height + p.supportHeight;
        slopeNx = fl.nx;
        slopeNy = fl.ny;
        slopeNz = fl.nz;
      } else {
        const craterOff = this.isTransient ? 0 : (this.terrainOffsetFn?.(p.px, p.pz) ?? 0);
        floorY =
          groundHeightAt(p.px, p.pz) +
          craterOff +
          (this.isTransient ? 0 : this.rubble.sample(p.px, p.pz)) +
          p.supportHeight;
      }

      let onGround = false;
      if (p.py <= floorY || (p.py <= floorY + 0.028 && p.vy <= 0.65 && p.vy >= -0.85)) {
        if (p.py < floorY) {
          p.py = floorY;
        }
        onGround = true;
        if (slopeNy < 0.985) {
          p.vx += slopeNx * 4.2 * dt;
          p.vz += slopeNz * 4.2 * dt;
        }
        if (p.vy < -1.05) {
          p.vy = Math.abs(p.vy) * this.tuning.bounce;
          p.avx *= 0.65;
          p.avz *= 0.65;
        } else if (p.vy < 0) {
          p.vy = 0;
        }
        p.vx *= slideF;
        p.vz *= slideF;
        p.avx *= angF;
        p.avy *= angF;
        p.avz *= angF;
        if (p.avx * p.avx + p.avy * p.avy + p.avz * p.avz < 0.09) {
          p.avx = 0;
          p.avy = 0;
          p.avz = 0;
        }
      }

      p.rx += p.avx * dt;
      p.ry += p.avy * dt;
      p.rz += p.avz * dt;

      if (!this.isTransient) {
        const speedSq = p.vx * p.vx + p.vy * p.vy + p.vz * p.vz;
        const angSq = p.avx * p.avx + p.avy * p.avy + p.avz * p.avz;
        const nearFloor = p.py <= floorY + 0.28;
        if (onGround && speedSq < 0.12 && angSq < 0.18) {
          p.sleepTimer += dt;
        } else {
          p.sleepTimer = 0;
        }
        if (p.sleepTimer >= 0.25 || (p.age > 4.2 && nearFloor)) {
          p.sleeping = true;
          if (p.py < floorY) p.py = floorY;
          p.vx = 0;
          p.vy = 0;
          p.vz = 0;
          p.avx = 0;
          p.avy = 0;
          p.avz = 0;
          // Gently conform resting tilt to underlying crater/slope normal
          p.rx = p.rx * 0.3 + slopeNz * 0.7;
          p.rz = p.rz * 0.3 - slopeNx * 0.7;
        }
      }

      const scaleMul =
        this.isTransient && p.transientLife < 0.35
          ? Math.max(0.01, p.transientLife / 0.35)
          : 1.0;

      this.dummy.position.set(p.px, p.py, p.pz);
      this.dummy.rotation.set(p.rx, p.ry, p.rz);
      this.dummy.scale.set(p.sx * scaleMul, p.sy * scaleMul, p.sz * scaleMul);
      this.dummy.updateMatrix();
      this.mesh.setMatrixAt(i, this.dummy.matrix);
    }

    if (dirty) {
      this.mesh.instanceMatrix.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.mesh.geometry.dispose();
    if (Array.isArray(this.mesh.material)) {
      this.mesh.material.forEach((m) => m.dispose());
    } else {
      this.mesh.material.dispose();
    }
  }
}

function createFeatherGeometry(): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  shape.moveTo(-0.14, 0);
  shape.quadraticCurveTo(-0.02, 0.065, 0.14, 0.012);
  shape.quadraticCurveTo(0.02, -0.055, -0.14, 0);
  return new THREE.ShapeGeometry(shape, 4);
}

/**
 * Coordinates Tier-1 Voronoi fractured polyhedral chunks (with sleep -> static merged demolition batches)
 * and Tier-2 persistent irregular procedural secondary debris (wood splinters, jagged stone rubble, glass shards)
 * plus transient bird plumage. Broken material debris NEVER fades out or vanishes.
 */
export class PersistentDebrisManager {
  private scene: THREE.Scene;
  private isSoftwareGl: boolean;
  private rubble = new RubbleHeightfield();

  private fractureMaterials: Record<BlockMaterialType, THREE.MeshStandardMaterial>;
  private soilClodMaterial: THREE.MeshStandardMaterial;
  private ironMat: THREE.MeshStandardMaterial;
  private staticLayers: Record<BlockMaterialType, StaticMergedDemolitionLayer>;
  private activeChunks: ActiveVoronoiChunk[] = [];
  private readonly maxActiveVoronoi = 135;
  private shadowDirty = false;

  private secondaryPools: Record<BlockMaterialType, PersistentInstancedPool[]>;
  private soilPools: PersistentInstancedPool[];
  private ironHardwarePools: PersistentInstancedPool[];
  private feathers: PersistentInstancedPool;

  private onGroundSlam?: (
    material: BlockMaterialType,
    x: number,
    y: number,
    z: number,
    speed: number,
  ) => void;
  private onChunkStrike?: (
    pos: Vec3,
    vel: Vec3,
    radius: number,
    material: BlockMaterialType,
  ) => void;
  private terrainOffsetFn?: (x: number, z: number) => number;
  private terrainFloorFn?: (x: number, z: number, out?: TerrainFloorSample) => TerrainFloorSample;
  private onRubbleBake?: (x: number, z: number, radius: number, thickness: number) => void;
  private onChunkGrind?: (
    material: BlockMaterialType,
    x: number,
    y: number,
    z: number,
    speed: number,
  ) => void;

  private _quat = new THREE.Quaternion();
  private _invQuat = new THREE.Quaternion();
  private _obsQuat = new THREE.Quaternion();
  private _obsInvQuat = new THREE.Quaternion();
  private _deltaQuat = new THREE.Quaternion();
  private _vec = new THREE.Vector3();
  private _localObs = new THREE.Vector3();
  private _localObsVel = new THREE.Vector3();
  private _localImpact = new THREE.Vector3();
  private _worldMatrix = new THREE.Matrix4();
  private _scaleOne = new THREE.Vector3(1, 1, 1);
  private _strikePos: Vec3 = { x: 0, y: 0, z: 0 };
  private _strikeVel: Vec3 = { x: 0, y: 0, z: 0 };
  private _floorScratch: TerrainFloorSample = {
    height: 0,
    craterOffset: 0,
    rubbleHeight: 0,
    scorch: 0,
    nx: 0,
    ny: 1,
    nz: 0,
  };
  private readonly hashTableSize = 256;
  private hashHeads = new Int16Array(256);
  private hashNext = new Int16Array(256);

  constructor(
    scene: THREE.Scene,
    textures: TextureLibrary,
    isSoftwareGl: boolean,
    onGroundSlam?: (
      material: BlockMaterialType,
      x: number,
      y: number,
      z: number,
      speed: number,
    ) => void,
    onChunkStrike?: (
      pos: Vec3,
      vel: Vec3,
      radius: number,
      material: BlockMaterialType,
    ) => void,
    terrainOffsetFn?: (x: number, z: number) => number,
    terrainFloorFn?: (x: number, z: number, out?: TerrainFloorSample) => TerrainFloorSample,
    onRubbleBake?: (x: number, z: number, radius: number, thickness: number) => void,
    onChunkGrind?: (
      material: BlockMaterialType,
      x: number,
      y: number,
      z: number,
      speed: number,
    ) => void,
  ) {
    this.scene = scene;
    this.isSoftwareGl = isSoftwareGl;
    this.onGroundSlam = onGroundSlam;
    this.onChunkStrike = onChunkStrike;
    this.terrainOffsetFn = terrainOffsetFn;
    this.terrainFloorFn = terrainFloorFn;
    this.onRubbleBake = onRubbleBake;
    this.onChunkGrind = onChunkGrind;

    this.fractureMaterials = {
      wood: createFractureSurfaceMaterial(textures, 'wood', isSoftwareGl),
      stone: createFractureSurfaceMaterial(textures, 'stone', isSoftwareGl),
      glass: createFractureSurfaceMaterial(textures, 'glass', isSoftwareGl),
      metal: createFractureSurfaceMaterial(textures, 'metal', isSoftwareGl),
    };

    this.soilClodMaterial = createSoilClodMaterial(textures);

    this.staticLayers = {
      wood: new StaticMergedDemolitionLayer(scene, this.fractureMaterials.wood, !isSoftwareGl),
      stone: new StaticMergedDemolitionLayer(scene, this.fractureMaterials.stone, !isSoftwareGl),
      glass: new StaticMergedDemolitionLayer(scene, this.fractureMaterials.glass, false),
      metal: new StaticMergedDemolitionLayer(scene, this.fractureMaterials.metal, !isSoftwareGl),
    };

    const makeSecondaryPoolSet = (matType: BlockMaterialType, capPerVariant: number) => {
      const variants = createSecondaryDebrisVariants(matType, 6);
      return variants.map(
        (geo) =>
          new PersistentInstancedPool(
            scene,
            geo,
            this.fractureMaterials[matType],
            capPerVariant,
            MATERIAL_DEBRIS_TUNING[matType],
            this.rubble,
            false,
            false,
            this.terrainOffsetFn,
            this.terrainFloorFn,
          ),
      );
    };

    this.secondaryPools = {
      wood: makeSecondaryPoolSet('wood', 120),
      stone: makeSecondaryPoolSet('stone', 120),
      glass: makeSecondaryPoolSet('glass', 100),
      metal: makeSecondaryPoolSet('metal', 80),
    };

    const soilVariants = createSoilClodVariants(4);
    this.soilPools = soilVariants.map(
      (geo) =>
        new PersistentInstancedPool(
          scene,
          geo,
          this.soilClodMaterial,
          120,
          {
            gravity: -23.5,
            bounce: 0.08,
            slideFriction: 0.62,
            airDrag: 0.989,
            angDamp: 0.72,
            spinScale: 10.5,
          },
          this.rubble,
          false,
          false,
          this.terrainOffsetFn,
          this.terrainFloorFn,
        ),
    );

    // Sculpted forged-iron architectural hardware shrapnel (beveled L-brackets, riveted straps, hinge spikes)
    const ironVariants = createIronHardwareVariants(3);
    this.ironMat = new THREE.MeshStandardMaterial({
      color: 0x9ea7b2,
      map: textures.iron.map,
      roughnessMap: textures.iron.roughnessMap,
      normalMap: textures.iron.normalMap,
      normalScale: new THREE.Vector2(1.15, 1.15),
      roughness: 0.44,
      metalness: 0.88,
      envMapIntensity: 1.05,
    });
    this.ironHardwarePools = ironVariants.map(
      (geo) =>
        new PersistentInstancedPool(
          scene,
          geo,
          this.ironMat,
          48,
          {
            gravity: -23.5,
            bounce: 0.30,
            slideFriction: 0.76,
            airDrag: 0.994,
            angDamp: 0.84,
            spinScale: 18.0,
          },
          this.rubble,
          false,
          false,
          this.terrainOffsetFn,
          this.terrainFloorFn,
        ),
    );

    this.feathers = new PersistentInstancedPool(
      scene,
      createFeatherGeometry(),
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.78,
        side: THREE.DoubleSide,
      }),
      100,
      {
        gravity: -2.9,
        bounce: 0.05,
        slideFriction: 0.7,
        airDrag: 0.92,
        angDamp: 0.85,
        spinScale: 8,
      },
      this.rubble,
      false,
      true,
    );
  }

  public spawnBlockFracture(
    material: BlockMaterialType,
    pos: Vec3,
    halfExtents: Vec3,
    quat: Quat,
    bodyVel: Vec3,
    impactPoint?: Vec3,
    impactDir?: Vec3,
    impactSpeed = 10,
  ): void {
    this._quat.set(quat.x, quat.y, quat.z, quat.w);
    this._invQuat.copy(this._quat).invert();

    if (impactPoint) {
      this._localImpact
        .set(impactPoint.x - pos.x, impactPoint.y - pos.y, impactPoint.z - pos.z)
        .applyQuaternion(this._invQuat);
    } else {
      this._localImpact.set(-halfExtents.x * 0.4, 0, 0);
    }

    const seed =
      Math.abs(pos.x * 13.7 + pos.y * 31.3 + pos.z * 7.9 + this._localImpact.x * 19.1) + 1;
    const pieces = generateFracturePieces(halfExtents, material, this._localImpact, seed);
    const tuning = MATERIAL_DEBRIS_TUNING[material];

    const dirX = impactDir?.x ?? (bodyVel.x !== 0 ? Math.sign(bodyVel.x) : 0.7);
    const dirY = impactDir?.y ?? 0.25;
    const dirZ = impactDir?.z ?? 0;
    const dirLen = Math.hypot(dirX, dirY, dirZ) || 1;
    const ndx = dirX / dirLen;
    const ndy = dirY / dirLen;
    const ndz = dirZ / dirLen;

    const baseImp = Math.min(18, Math.max(4.5, impactSpeed * 0.58));

    // If active Voronoi chunks are near cap, sleep oldest ones immediately into static batches
    while (this.activeChunks.length + pieces.length > this.maxActiveVoronoi && this.activeChunks.length > 0) {
      const oldest = this.activeChunks.shift()!;
      this.bakeChunkToStaticLayer(oldest);
    }

    for (let i = 0; i < pieces.length; i++) {
      const piece = pieces[i];
      // Transform local piece centroid to world space
      this._vec.set(piece.localOffset.x, piece.localOffset.y, piece.localOffset.z).applyQuaternion(this._quat);
      const wx = pos.x + this._vec.x;
      const wy = Math.max(0.08, pos.y + this._vec.y);
      const wz = pos.z + this._vec.z;

      const mesh = new THREE.Mesh(piece.geometry, this.fractureMaterials[material]);
      mesh.position.set(wx, wy, wz);
      mesh.quaternion.copy(this._quat);
      mesh.castShadow = !this.isSoftwareGl && material !== 'glass';
      mesh.receiveShadow = false;
      this.scene.add(mesh);
      if (mesh.castShadow) {
        this.shadowDirty = true;
      }

      // Proximity to exact impact point amplifies kinetic ejection
      const prox = 1 / (1 + piece.distanceFromImpact * 0.85);
      const scatterDirX = piece.localOffset.x - this._localImpact.x;
      const scatterDirY = piece.localOffset.y - this._localImpact.y;
      const scatterDirZ = piece.localOffset.z - this._localImpact.z;
      this._vec.set(scatterDirX, scatterDirY, scatterDirZ).applyQuaternion(this._quat);
      const sLen = Math.hypot(this._vec.x, this._vec.y, this._vec.z) || 1;
      const sx = this._vec.x / sLen;
      const sy = this._vec.y / sLen;
      const sz = this._vec.z / sLen;

      const massFactor = Math.max(0.45, 1.15 - piece.volumeRatio * 1.1);
      const kick = baseImp * (0.45 + prox * 0.95) * massFactor;
      const radialBurst = (2.2 + Math.random() * 4.2) * (0.6 + prox * 0.7);

      const vx = bodyVel.x * 0.65 + ndx * kick * 0.72 + sx * radialBurst;
      const vy =
        bodyVel.y * 0.55 +
        Math.max(1.2, ndy * kick * 0.48 + sy * radialBurst * 0.65) +
        Math.random() * 2.4;
      const vz = bodyVel.z * 0.65 + ndz * kick * 0.72 + sz * radialBurst;

      const spinAmp = tuning.spinScale * (0.4 + prox * 0.8) * massFactor;
      const supportRadius = Math.max(
        0.04,
        Math.min(piece.halfExtents.x, piece.halfExtents.y, piece.halfExtents.z) * 0.82,
      );
      const boundRadius = Math.max(
        0.08,
        Math.hypot(piece.halfExtents.x, piece.halfExtents.y, piece.halfExtents.z) * 0.85,
      );
      const densityScale = material === 'metal' ? 2.4 : material === 'stone' ? 1.8 : material === 'wood' ? 0.9 : 1.0;
      const estMass = Math.max(0.25, piece.halfExtents.x * piece.halfExtents.y * piece.halfExtents.z * 8 * densityScale);
      const invMass = 1 / estMass;
      const invInertia = 1 / Math.max(0.02, 0.4 * estMass * boundRadius * boundRadius);

      this.activeChunks.push({
        mesh,
        material,
        px: wx,
        py: wy,
        pz: wz,
        vx,
        vy,
        vz,
        qx: this._quat.x,
        qy: this._quat.y,
        qz: this._quat.z,
        qw: this._quat.w,
        avx: (Math.random() - 0.5) * spinAmp,
        avy: (Math.random() - 0.5) * spinAmp * 0.75,
        avz: (Math.random() - 0.5) * spinAmp,
        halfExtents: piece.halfExtents,
        supportRadius,
        boundRadius,
        invMass,
        invInertia,
        bounce: tuning.bounce,
        friction: Math.max(0.45, 1.35 - tuning.slideFriction),
        contactPoints: piece.contactPoints,
        age: 0,
        sleepTimer: 0,
        settledGroundHit: false,
        strikeCooldown: 0.08,
        grindCooldown: 0.08,
      });
    }

    // Spawn irregular procedural secondary micro-debris (persistent splinters, gravel, fine glass shards)
    this.spawnSecondaryDebrisBurst(material, pos, halfExtents, bodyVel, impactPoint, impactDir, impactSpeed);

    // Spawn sculpted forged-iron architectural brackets/straps/hinge-spikes clattering out of shattered blocks
    const ironCount = material === 'glass' ? 4 : material === 'wood' ? 4 : 3;
    for (let m = 0; m < ironCount; m++) {
      const ironPool = this.ironHardwarePools[m % this.ironHardwarePools.length];
      const theta = Math.random() * Math.PI * 2;
      const sp = 3.5 + Math.random() * 6.5;
      const sc = 0.75 + Math.random() * 0.75;
      ironPool.spawn({
        x: pos.x + (Math.random() - 0.5) * halfExtents.x * 1.4,
        y: Math.max(0.15, pos.y + (Math.random() - 0.5) * halfExtents.y * 1.4),
        z: pos.z + (Math.random() - 0.5) * halfExtents.z * 1.4,
        vx: bodyVel.x * 0.55 + ndx * 3.8 + Math.cos(theta) * sp,
        vy: bodyVel.y * 0.4 + 2.4 + Math.random() * 5.2,
        vz: bodyVel.z * 0.55 + ndz * 3.8 + Math.sin(theta) * sp,
        sx: sc * (0.95 + Math.random() * 0.55),
        sy: sc * (0.85 + Math.random() * 0.35),
        sz: sc * (0.9 + Math.random() * 0.4),
        supportHeight: 0.035,
        hexColor: m % 3 === 0 ? 0x7b838d : m % 3 === 1 ? 0x5d6268 : 0x6b564a,
      });
    }
  }

  /**
   * Spawns exact Voronoi cleavage shards detached from partial_fracture / beam_split events.
   */
  public spawnPrecomputedFracturePieces(
    material: BlockMaterialType,
    pos: Vec3,
    quat: Quat,
    bodyVel: Vec3,
    pieces: FracturePieceData[],
    impactDir?: Vec3,
    impactSpeed = 10,
  ): void {
    if (pieces.length === 0) return;
    this._quat.set(quat.x, quat.y, quat.z, quat.w);
    const tuning = MATERIAL_DEBRIS_TUNING[material];

    const dirX = impactDir?.x ?? 0.6;
    const dirY = impactDir?.y ?? 0.25;
    const dirZ = impactDir?.z ?? 0;
    const dirLen = Math.hypot(dirX, dirY, dirZ) || 1;
    const ndx = dirX / dirLen;
    const ndy = dirY / dirLen;
    const ndz = dirZ / dirLen;
    const baseImp = Math.min(16, Math.max(4.0, impactSpeed * 0.52));

    while (this.activeChunks.length + pieces.length > this.maxActiveVoronoi && this.activeChunks.length > 0) {
      const oldest = this.activeChunks.shift()!;
      this.bakeChunkToStaticLayer(oldest);
    }

    for (let i = 0; i < pieces.length; i++) {
      const piece = pieces[i];
      this._vec.set(piece.localOffset.x, piece.localOffset.y, piece.localOffset.z).applyQuaternion(this._quat);
      const wx = pos.x + this._vec.x;
      const wy = Math.max(0.08, pos.y + this._vec.y);
      const wz = pos.z + this._vec.z;

      const geo = buildFractureBufferGeometry(piece);
      const mesh = new THREE.Mesh(geo, this.fractureMaterials[material]);
      mesh.position.set(wx, wy, wz);
      mesh.quaternion.copy(this._quat);
      mesh.castShadow = !this.isSoftwareGl && material !== 'glass';
      mesh.receiveShadow = false;
      this.scene.add(mesh);
      if (mesh.castShadow) this.shadowDirty = true;

      const radial = 2.4 + Math.random() * 4.0;
      const kick = baseImp * 0.72;
      const vx = bodyVel.x * 0.55 + ndx * kick * 0.65 + (Math.random() - 0.5) * radial;
      const vy = bodyVel.y * 0.45 + Math.max(1.4, ndy * kick * 0.45) + 1.2 + Math.random() * 2.2;
      const vz = bodyVel.z * 0.55 + ndz * kick * 0.65 + (Math.random() - 0.5) * radial;

      const spinAmp = tuning.spinScale * 0.85;
      const supportRadius = Math.max(
        0.04,
        Math.min(piece.halfExtents.x, piece.halfExtents.y, piece.halfExtents.z) * 0.82,
      );
      const boundRadius = Math.max(
        0.08,
        Math.hypot(piece.halfExtents.x, piece.halfExtents.y, piece.halfExtents.z) * 0.85,
      );
      const densityScale = material === 'metal' ? 2.4 : material === 'stone' ? 1.8 : material === 'wood' ? 0.9 : 1.0;
      const estMass = Math.max(0.25, piece.halfExtents.x * piece.halfExtents.y * piece.halfExtents.z * 8 * densityScale);
      const invMass = 1 / estMass;
      const invInertia = 1 / Math.max(0.02, 0.4 * estMass * boundRadius * boundRadius);

      this.activeChunks.push({
        mesh,
        material,
        px: wx,
        py: wy,
        pz: wz,
        vx,
        vy,
        vz,
        qx: this._quat.x,
        qy: this._quat.y,
        qz: this._quat.z,
        qw: this._quat.w,
        avx: (Math.random() - 0.5) * spinAmp,
        avy: (Math.random() - 0.5) * spinAmp * 0.75,
        avz: (Math.random() - 0.5) * spinAmp,
        halfExtents: piece.halfExtents,
        supportRadius,
        boundRadius,
        invMass,
        invInertia,
        bounce: tuning.bounce,
        friction: Math.max(0.45, 1.35 - tuning.slideFriction),
        contactPoints: piece.contactPoints,
        age: 0,
        sleepTimer: 0,
        settledGroundHit: false,
        strikeCooldown: 0.08,
        grindCooldown: 0.08,
      });
    }

    // Small accompanying secondary splinter/chip burst at cleavage seam
    this.spawnImpactChips(
      material,
      pos.x,
      pos.y,
      pos.z,
      ndx,
      ndy,
      ndz,
      material === 'glass' ? 8 : 6,
    );
  }

  private spawnSecondaryDebrisBurst(
    material: BlockMaterialType,
    pos: Vec3,
    halfExtents: Vec3,
    bodyVel: Vec3,
    impactPoint?: Vec3,
    impactDir?: Vec3,
    impactSpeed = 10,
  ): void {
    const pools = this.secondaryPools[material];
    const vol = halfExtents.x * halfExtents.y * halfExtents.z * 8;
    const density = Math.min(1.85, Math.max(0.8, Math.pow(vol, 0.26)));
    const count = Math.round((material === 'glass' ? 22 : material === 'wood' ? 20 : 22) * density);

    const originX = impactPoint?.x ?? pos.x;
    const originY = impactPoint?.y ?? pos.y;
    const originZ = impactPoint?.z ?? pos.z;
    const dirX = impactDir?.x ?? 0.5;
    const dirY = impactDir?.y ?? 0.35;
    const dirZ = impactDir?.z ?? 0;

    for (let i = 0; i < count; i++) {
      const pool = pools[i % pools.length];
      const theta = Math.random() * Math.PI * 2;
      const spd = (3.2 + Math.random() * 8.2) * Math.min(1.55, Math.max(0.7, impactSpeed * 0.082));

      // Power-law multi-scale fragmentation: big slabs + medium splinters + abundant fine sharp chips/gravel
      const tierRoll = Math.random();
      const tierMult = tierRoll < 0.22 ? 1.18 + Math.random() * 0.42 : tierRoll < 0.66 ? 0.65 + Math.random() * 0.42 : 0.26 + Math.random() * 0.30;
      const sc =
        (material === 'stone'
          ? 0.56 + Math.random() * 0.62
          : material === 'wood'
            ? 0.72 + Math.random() * 0.64
            : 0.65 + Math.random() * 0.68) * tierMult;

      // Subtle neutral mineral/weathering multipliers (avoids toy-like flat tinting over PBR grain)
      const palette =
        material === 'wood'
          ? i % 4 === 0
            ? 0xe8d7c3
            : i % 4 === 1
              ? 0xd0bca5
              : i % 4 === 2
                ? 0xb59e88
                : 0x927c68
          : material === 'glass'
            ? i % 3 === 0
              ? 0xf0fcff
              : i % 3 === 1
                ? 0xd4f4ff
                : 0xffffff
            : i % 4 === 0
              ? 0xece8e1
              : i % 4 === 1
                ? 0xd4cfc7
                : i % 4 === 2
                  ? 0xb8b2a9
                  : 0x948e85;

      pool.spawn({
        x: originX + (Math.random() - 0.5) * Math.min(1.3, halfExtents.x * 1.45),
        y: Math.max(0.14, originY + (Math.random() - 0.5) * Math.min(1.3, halfExtents.y * 1.45)),
        z: originZ + (Math.random() - 0.5) * Math.min(1.3, halfExtents.z * 1.45),
        vx: bodyVel.x * 0.5 + dirX * 3.5 + Math.cos(theta) * spd,
        vy: bodyVel.y * 0.35 + dirY * 2.5 + 2.2 + Math.random() * 5.8,
        vz: bodyVel.z * 0.5 + dirZ * 3.5 + Math.sin(theta) * spd,
        sx: material === 'wood' ? sc * (0.95 + Math.random() * 0.65) : sc * (0.78 + Math.random() * 0.48),
        sy: material === 'wood' ? sc * (0.68 + Math.random() * 0.25) : sc * (0.72 + Math.random() * 0.48),
        sz: material === 'glass' ? (0.85 + Math.random() * 0.45) * Math.max(0.55, tierMult) : sc * (0.78 + Math.random() * 0.48),
        supportHeight: material === 'glass' ? 0.022 : Math.max(0.02, sc * 0.055),
        hexColor: palette,
      });
    }
  }

  public spawnImpactChips(
    material: BlockMaterialType,
    x: number,
    y: number,
    z: number,
    dirX = 0,
    dirY = 0.4,
    dirZ = 0,
    count = 5,
  ): void {
    const pools = this.secondaryPools[material];
    for (let i = 0; i < count; i++) {
      const pool = pools[i % pools.length];
      const theta = Math.random() * Math.PI * 2;
      const spd = 2.6 + Math.random() * 6.0;
      const sc = 0.30 + Math.random() * 0.52;
      pool.spawn({
        x: x + (Math.random() - 0.5) * 0.32,
        y: Math.max(0.1, y + (Math.random() - 0.5) * 0.25),
        z: z + (Math.random() - 0.5) * 0.32,
        vx: -dirX * 2.2 + Math.cos(theta) * spd,
        vy: 1.8 + Math.max(0, dirY * 2) + Math.random() * 3.6,
        vz: -dirZ * 2.2 + Math.sin(theta) * spd,
        sx: sc * (0.85 + Math.random() * 0.4),
        sy: sc * (0.75 + Math.random() * 0.35),
        sz: sc * (0.85 + Math.random() * 0.4),
        supportHeight: material === 'glass' ? 0.018 : Math.max(0.018, sc * 0.048),
        hexColor:
          material === 'wood'
            ? i % 2 === 0
              ? 0xdac7b2
              : 0xb79f88
            : material === 'glass'
              ? 0xe8faff
              : i % 2 === 0
                ? 0xd6d1c9
                : 0xa6a097,
      });
    }
  }

  public spawnBlastRubble(x: number, y: number, z: number, count: number): void {
    const pools = this.secondaryPools.stone;
    for (let i = 0; i < count; i++) {
      const pool = pools[i % pools.length];
      const theta = Math.random() * Math.PI * 2;
      const sp = 5.0 + Math.random() * 13.5;
      const roll = Math.random();
      const sc = roll < 0.25 ? 0.85 + Math.random() * 0.65 : roll < 0.65 ? 0.45 + Math.random() * 0.42 : 0.22 + Math.random() * 0.24;
      pool.spawn({
        x: x + (Math.random() - 0.5) * 0.9,
        y: Math.max(0.18, y),
        z: z + (Math.random() - 0.5) * 0.9,
        vx: Math.cos(theta) * sp,
        vy: 3.4 + Math.random() * 10.2,
        vz: Math.sin(theta) * sp,
        sx: sc * (0.85 + Math.random() * 0.4),
        sy: sc * (0.65 + Math.random() * 0.35),
        sz: sc * (0.85 + Math.random() * 0.4),
        supportHeight: Math.max(0.025, sc * 0.07),
        hexColor:
          i % 4 === 0
            ? 0xd2cbc1
            : i % 4 === 1
              ? 0xb0a99f
              : i % 4 === 2
                ? 0x847e76
                : 0x5d5751,
      });
    }
  }

  public spawnSoilClods(
    x: number,
    y: number,
    z: number,
    count: number,
    speedScale = 1,
    mode: 'dirt' | 'scorch' | 'fulgurite' | 'void' = 'dirt',
  ): void {
    const pools = this.soilPools;
    for (let i = 0; i < count; i++) {
      const pool = pools[i % pools.length];
      const theta = Math.random() * Math.PI * 2;
      const radialSpd = (2.6 + Math.random() * 7.2) * speedScale;
      const upSpd = (3.4 + Math.random() * 7.6) * speedScale;
      const roll = Math.random();
      const sc =
        (roll < 0.28 ? 0.95 + Math.random() * 0.55 : roll < 0.72 ? 0.52 + Math.random() * 0.42 : 0.28 + Math.random() * 0.25) *
        Math.min(1.45, 0.8 + speedScale * 0.32);
      const rOff = Math.random() * 0.95;
      const hexColor =
        mode === 'dirt'
          ? i % 3 === 0
            ? 0x9c8869
            : i % 3 === 1
              ? 0x846c4e
              : 0x6c573f
          : mode === 'scorch'
            ? i % 3 === 0
              ? 0x4b4038
              : i % 3 === 1
                ? 0x67503d
                : 0x836449
            : mode === 'fulgurite'
              ? i % 3 === 0
                ? 0x3b4856
                : i % 3 === 1
                  ? 0x526273
                  : 0x697888
              : i % 3 === 0
                ? 0x342d44
                : i % 3 === 1
                  ? 0x4c4362
                  : 0x605677;

      pool.spawn({
        x: x + Math.cos(theta) * rOff,
        y: Math.max(groundHeightAt(x, z) + (this.terrainOffsetFn?.(x, z) ?? 0) + 0.14, y + 0.1),
        z: z + Math.sin(theta) * rOff,
        vx: Math.cos(theta) * radialSpd,
        vy: upSpd,
        vz: Math.sin(theta) * radialSpd,
        sx: sc * (0.9 + Math.random() * 0.5),
        sy: sc * (0.58 + Math.random() * 0.35),
        sz: sc * (0.9 + Math.random() * 0.5),
        supportHeight: Math.max(0.02, sc * 0.042),
        hexColor,
      });
    }
  }

  /**
   * Scatters excavated 3D upturned torn sod slabs, fractured subsoil wedges & bedrock stones
   * around the blast crater lip AND inside the blasted pit so craters read as deeply excavated.
   */
  public spawnCraterRimDebris(
    x: number,
    z: number,
    radius: number,
    mode: 'dirt' | 'scorch' | 'fulgurite' | 'void' = 'scorch',
  ): void {
    const rimCount = 30;
    for (let i = 0; i < rimCount; i++) {
      const ang = (i / rimCount) * Math.PI * 2 + (Math.random() - 0.5) * 0.24;
      const rPos = radius * (0.72 + Math.random() * 0.44);
      const rx = x + Math.cos(ang) * rPos;
      const rz = z + Math.sin(ang) * rPos;
      const ry = groundHeightAt(rx, rz) + (this.terrainOffsetFn?.(rx, rz) ?? 0) + 0.14;
      const useStone = i % 3 === 0;
      const pool = useStone
        ? this.secondaryPools.stone[i % this.secondaryPools.stone.length]
        : this.soilPools[i % this.soilPools.length];
      const sc = useStone ? 0.52 + Math.random() * 0.85 : 0.72 + Math.random() * 1.05;
      const spd = 1.2 + Math.random() * 3.1;
      const hexColor = useStone
        ? mode === 'scorch'
          ? i % 2 === 0
            ? 0x726a62
            : 0x524c47
          : mode === 'fulgurite'
            ? 0x566575
            : mode === 'void'
              ? 0x514964
              : 0x9e978e
        : mode === 'scorch'
          ? i % 3 === 0
            ? 0x4f4136
            : i % 3 === 1
              ? 0x6f553e
              : 0x876b4d
          : mode === 'fulgurite'
            ? i % 2 === 0
              ? 0x43505e
              : 0x5f6e7c
            : mode === 'void'
              ? i % 2 === 0
                ? 0x3b334f
                : 0x554b6e
              : 0x856d4e;

      pool.spawn({
        x: rx,
        y: ry,
        z: rz,
        vx: Math.cos(ang) * spd,
        vy: 1.4 + Math.random() * 2.8,
        vz: Math.sin(ang) * spd,
        sx: sc * (0.92 + Math.random() * 0.44),
        sy: sc * (0.58 + Math.random() * 0.34),
        sz: sc * (0.92 + Math.random() * 0.44),
        supportHeight: Math.max(0.025, sc * 0.045),
        spin: 6.8,
        hexColor,
      });
    }

    // Inner-pit shattered bedrock & crumbled clods resting directly on the blasted crater floor
    const pitCount = 10;
    for (let i = 0; i < pitCount; i++) {
      const ang = (i / pitCount) * Math.PI * 2 + Math.random() * 0.55;
      const rPos = radius * (0.16 + Math.random() * 0.48);
      const px = x + Math.cos(ang) * rPos;
      const pz = z + Math.sin(ang) * rPos;
      const py = groundHeightAt(px, pz) + (this.terrainOffsetFn?.(px, pz) ?? 0) + 0.16;
      const useStone = i % 2 === 0;
      const pool = useStone
        ? this.secondaryPools.stone[i % this.secondaryPools.stone.length]
        : this.soilPools[i % this.soilPools.length];
      const sc = 0.42 + Math.random() * 0.65;
      pool.spawn({
        x: px,
        y: py,
        z: pz,
        vx: Math.cos(ang) * (0.5 + Math.random() * 1.4),
        vy: 1.2 + Math.random() * 1.8,
        vz: Math.sin(ang) * (0.5 + Math.random() * 1.4),
        sx: sc * (0.9 + Math.random() * 0.4),
        sy: sc * (0.56 + Math.random() * 0.32),
        sz: sc * (0.9 + Math.random() * 0.4),
        supportHeight: Math.max(0.022, sc * 0.045),
        spin: 5.5,
        hexColor: useStone
          ? mode === 'scorch'
            ? 0x5c554f
            : mode === 'fulgurite'
              ? 0x4b5c6e
              : mode === 'void'
                ? 0x463f5b
                : 0x857f76
          : mode === 'scorch'
            ? 0x4a3b30
            : mode === 'fulgurite'
              ? 0x3b4957
              : mode === 'void'
                ? 0x38304b
                : 0x6e5940,
      });
    }
  }

  public spawnFeathers(birdType: BirdType, x: number, y: number, z: number, count = 10): void {
    const color =
      birdType === 'red'
        ? 0x467b42
        : birdType === 'yellow'
          ? 0xd6e2ec
          : birdType === 'black'
            ? 0x625a72
            : birdType === 'zeus'
              ? 0x7ae2ff
              : 0x58f2dc;
    for (let i = 0; i < count; i++) {
      this.feathers.spawn({
        x: x + (Math.random() - 0.5) * 0.45,
        y: y + (Math.random() - 0.5) * 0.45,
        z: z + (Math.random() - 0.5) * 0.45,
        vx: (Math.random() - 0.5) * 8.5,
        vy: 1.8 + Math.random() * 5.2,
        vz: (Math.random() - 0.5) * 8.5,
        sx: 0.9 + Math.random() * 0.6,
        sy: 0.9 + Math.random() * 0.6,
        sz: 1,
        spin: 8,
        hexColor: color,
        transientLife: 1.65 + Math.random() * 0.55,
      });
    }
  }

  public applyBlastImpulse(ox: number, oy: number, oz: number, radius: number, strength: number): void {
    const rSq = radius * radius;
    for (const c of this.activeChunks) {
      const dx = c.px - ox;
      const dy = c.py - oy;
      const dz = c.pz - oz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq >= rSq) continue;
      const dist = Math.max(0.3, Math.sqrt(dSq));
      const normD = dist / radius;
      const falloff = (1 - normD * normD) / (1 + 0.35 * normD * normD);
      const spd = strength * falloff;
      c.sleepTimer = 0;
      c.vx += (dx / dist) * spd;
      c.vy += ((dy / dist) + 0.5) * spd;
      c.vz += (dz / dist) * spd;
      c.avx += (Math.random() - 0.5) * 14 * falloff;
      c.avy += (Math.random() - 0.5) * 10 * falloff;
      c.avz += (Math.random() - 0.5) * 14 * falloff;
    }

    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      for (const pool of this.secondaryPools[mat]) {
        pool.applyBlastImpulse(ox, oy, oz, radius, strength * 1.15);
      }
    }
    for (const pool of this.soilPools) {
      pool.applyBlastImpulse(ox, oy, oz, radius, strength * 1.15);
    }
    for (const pool of this.ironHardwarePools) {
      pool.applyBlastImpulse(ox, oy, oz, radius, strength * 1.1);
    }
  }

  private sampleActiveFloor = (x: number, z: number, out: TerrainFloorSample): TerrainFloorSample => {
    if (this.terrainFloorFn) {
      return this.terrainFloorFn(x, z, out);
    }
    const base = groundHeightAt(x, z) + (this.terrainOffsetFn?.(x, z) ?? 0) + this.rubble.sample(x, z);
    out.height = base;
    out.craterOffset = 0;
    out.rubbleHeight = 0;
    out.scorch = 0;
    out.nx = 0;
    out.ny = 1;
    out.nz = 0;
    return out;
  };

  private bakeChunkToStaticLayer(c: ActiveVoronoiChunk): void {
    this._vec.set(c.px, c.py, c.pz);
    this._quat.set(c.qx, c.qy, c.qz, c.qw);
    this._worldMatrix.compose(this._vec, this._quat, this._scaleOne);

    this.staticLayers[c.material].appendGeometry(c.mesh.geometry, this._worldMatrix);
    const rx = Math.max(0.24, c.halfExtents.x);
    const rz = Math.max(0.24, c.halfExtents.z);
    const thick = Math.min(0.32, c.supportRadius * 0.95);
    this.rubble.stamp(c.px, c.pz, rx, rz, thick);
    this.onRubbleBake?.(c.px, c.pz, Math.max(rx, rz) * 1.15, thick * 0.72);

    this.scene.remove(c.mesh);
    c.mesh.geometry.dispose();
    this.shadowDirty = true;
  }

  public hasActiveShadowCasters(): boolean {
    if (this.shadowDirty) {
      this.shadowDirty = false;
      return true;
    }
    for (let i = 0; i < this.activeChunks.length; i++) {
      const c = this.activeChunks[i];
      if (!c.mesh.castShadow) continue;
      const speedSq = c.vx * c.vx + c.vy * c.vy + c.vz * c.vz;
      const angSq = c.avx * c.avx + c.avy * c.avy + c.avz * c.avz;
      if (speedSq > 0.002 || angSq > 0.004) {
        return true;
      }
    }
    return false;
  }

  public update(
    dt: number,
    elapsed: number,
    obstacles: ActiveBlockObstacle[] = [],
  ): void {
    const substeps = 2;
    const subDt = dt / substeps;
    const frameScale = subDt * 60;
    const angAirDamp = Math.pow(0.982, frameScale);

    // Spatial hash bucket step for chunk-to-chunk collisions (zero GC)
    const chunkCount = this.activeChunks.length;
    if (chunkCount > 1) {
      this.hashHeads.fill(-1);
      const cellInv = 1 / 1.15;
      for (let i = 0; i < chunkCount; i++) {
        const c = this.activeChunks[i];
        const cx = Math.floor(c.px * cellInv);
        const cz = Math.floor(c.pz * cellInv);
        const h = ((cx * 73856093) ^ (cz * 19349663)) & (this.hashTableSize - 1);
        this.hashNext[i] = this.hashHeads[h];
        this.hashHeads[h] = i;
      }
      for (let i = 0; i < chunkCount; i++) {
        const a = this.activeChunks[i];
        const cx = Math.floor(a.px * cellInv);
        const cz = Math.floor(a.pz * cellInv);
        for (let ox = -1; ox <= 1; ox++) {
          for (let oz = -1; oz <= 1; oz++) {
            const h = (((cx + ox) * 73856093) ^ ((cz + oz) * 19349663)) & (this.hashTableSize - 1);
            let j = this.hashHeads[h];
            while (j >= 0) {
              if (j > i) {
                const b = this.activeChunks[j];
                const dx = b.px - a.px;
                const dy = b.py - a.py;
                const dz = b.pz - a.pz;
                const rSum = a.boundRadius + b.boundRadius;
                const distSq = dx * dx + dy * dy + dz * dz;
                if (distSq < rSum * rSum && distSq > 1e-6) {
                  const dist = Math.sqrt(distSq);
                  const nx = dx / dist;
                  const ny = dy / dist;
                  const nz = dz / dist;
                  const pen = rSum - dist;
                  const totInv = a.invMass + b.invMass;
                  if (totInv > 1e-6) {
                    const posCorr = (pen * 0.42) / totInv;
                    a.px -= nx * posCorr * a.invMass;
                    a.py -= ny * posCorr * a.invMass;
                    a.pz -= nz * posCorr * a.invMass;
                    b.px += nx * posCorr * b.invMass;
                    b.py += ny * posCorr * b.invMass;
                    b.pz += nz * posCorr * b.invMass;

                    const rvx = b.vx - a.vx;
                    const rvy = b.vy - a.vy;
                    const rvz = b.vz - a.vz;
                    const vn = rvx * nx + rvy * ny + rvz * nz;
                    if (vn < 0) {
                      const e = -vn > 1.2 ? Math.min(a.bounce, b.bounce) : 0;
                      const jn = (-(1 + e) * vn) / totInv;
                      a.vx -= nx * jn * a.invMass;
                      a.vy -= ny * jn * a.invMass;
                      a.vz -= nz * jn * a.invMass;
                      b.vx += nx * jn * b.invMass;
                      b.vy += ny * jn * b.invMass;
                      b.vz += nz * jn * b.invMass;
                      a.avx += (ny * rvz - nz * rvy) * 0.15;
                      b.avx -= (ny * rvz - nz * rvy) * 0.15;
                    }
                  }
                }
              }
              j = this.hashNext[j];
            }
          }
        }
      }
    }

    // Update active Voronoi chunks with 2 substeps + multi-point convex hull XPBD & rotated OBBs
    for (let i = this.activeChunks.length - 1; i >= 0; i--) {
      const c = this.activeChunks[i];
      const tuning = MATERIAL_DEBRIS_TUNING[c.material];
      c.age += dt;
      if (c.grindCooldown > 0) c.grindCooldown = Math.max(0, c.grindCooldown - dt);

      // Fast flying Tier-1 Voronoi boulders/beams physically strike exposed pigs & glass panes!
      if (this.onChunkStrike && c.age < 2.2) {
        if (c.strikeCooldown > 0) {
          c.strikeCooldown -= dt;
        } else {
          const spSq = c.vx * c.vx + c.vy * c.vy + c.vz * c.vz;
          if (spSq > 28) {
            c.strikeCooldown = 0.09;
            this._strikePos.x = c.px;
            this._strikePos.y = c.py;
            this._strikePos.z = c.pz;
            this._strikeVel.x = c.vx;
            this._strikeVel.y = c.vy;
            this._strikeVel.z = c.vz;
            this.onChunkStrike(this._strikePos, this._strikeVel, c.supportRadius * 1.25, c.material);
          }
        }
      }

      let onGround = false;
      let onObstacleTop = false;
      const damp = Math.pow(tuning.airDrag, frameScale);
      const slideF = Math.pow(tuning.slideFriction, frameScale);
      const angF = Math.pow(tuning.angDamp, frameScale);

      for (let sub = 0; sub < substeps; sub++) {
        c.vy += tuning.gravity * subDt;
        c.vx *= damp;
        c.vy *= damp;
        c.vz *= damp;
        c.avx *= angAirDamp;
        c.avy *= angAirDamp;
        c.avz *= angAirDamp;

        c.px += c.vx * subDt;
        c.py += c.vy * subDt;
        c.pz += c.vz * subDt;

        // Rotated OBB obstacle deflection & resting support against standing fortress blocks
        for (let k = 0; k < obstacles.length; k++) {
          const ob = obstacles[k];
          const rPad = c.supportRadius * 0.7;
          if (ob.quaternion) {
            this._obsQuat.set(ob.quaternion.x, ob.quaternion.y, ob.quaternion.z, ob.quaternion.w);
            this._obsInvQuat.copy(this._obsQuat).invert();
            this._localObs.set(c.px - ob.position.x, c.py - ob.position.y, c.pz - ob.position.z).applyQuaternion(this._obsInvQuat);
            const ex = ob.halfExtents.x + rPad;
            const ey = ob.halfExtents.y + rPad;
            const ez = ob.halfExtents.z + rPad;
            if (Math.abs(this._localObs.x) < ex && Math.abs(this._localObs.y) < ey && Math.abs(this._localObs.z) < ez) {
              const ox = ex - Math.abs(this._localObs.x);
              const oy = ey - Math.abs(this._localObs.y);
              const oz = ez - Math.abs(this._localObs.z);
              this._localObsVel.set(c.vx, c.vy, c.vz).applyQuaternion(this._obsInvQuat);
              if (oy <= ox && oy <= oz) {
                const s = this._localObs.y >= 0 ? 1 : -1;
                this._localObs.y += s * oy;
                if (s > 0) {
                  onObstacleTop = true;
                  if (this._localObsVel.y < -1.1) {
                    this._localObsVel.y = Math.abs(this._localObsVel.y) * tuning.bounce;
                    c.avx *= 0.62;
                    c.avz *= 0.62;
                  } else if (this._localObsVel.y < 0) {
                    this._localObsVel.y = 0;
                  }
                  this._localObsVel.x *= slideF;
                  this._localObsVel.z *= slideF;
                  c.avx *= angF;
                  c.avy *= angF;
                  c.avz *= angF;
                } else {
                  if (this._localObsVel.y > 0) this._localObsVel.y = -this._localObsVel.y * tuning.bounce;
                  this._localObsVel.x *= 0.78;
                  this._localObsVel.z *= 0.78;
                }
              } else if (ox <= oz) {
                const s = this._localObs.x >= 0 ? 1 : -1;
                this._localObs.x += s * ox;
                if (this._localObsVel.x * s < 0) this._localObsVel.x = -this._localObsVel.x * (tuning.bounce + 0.08);
                c.avx *= 0.72;
                c.avy *= 0.72;
                c.avz *= 0.72;
              } else {
                const s = this._localObs.z >= 0 ? 1 : -1;
                this._localObs.z += s * oz;
                if (this._localObsVel.z * s < 0) this._localObsVel.z = -this._localObsVel.z * (tuning.bounce + 0.08);
                c.avx *= 0.72;
                c.avy *= 0.72;
                c.avz *= 0.72;
              }
              this._localObs.applyQuaternion(this._obsQuat);
              c.px = ob.position.x + this._localObs.x;
              c.py = ob.position.y + this._localObs.y;
              c.pz = ob.position.z + this._localObs.z;
              this._localObsVel.applyQuaternion(this._obsQuat);
              c.vx = this._localObsVel.x;
              c.vy = this._localObsVel.y;
              c.vz = this._localObsVel.z;
            }
          } else {
            const dx = c.px - ob.position.x;
            const dy = c.py - ob.position.y;
            const dz = c.pz - ob.position.z;
            const ex = ob.halfExtents.x + rPad;
            const ey = ob.halfExtents.y + rPad;
            const ez = ob.halfExtents.z + rPad;
            if (Math.abs(dx) < ex && Math.abs(dy) < ey && Math.abs(dz) < ez) {
              const ox = ex - Math.abs(dx);
              const oy = ey - Math.abs(dy);
              const oz = ez - Math.abs(dz);
              if (oy <= ox && oy <= oz) {
                const s = dy >= 0 ? 1 : -1;
                c.py += s * oy;
                if (s > 0) {
                  onObstacleTop = true;
                  if (c.vy < -1.1) {
                    c.vy = Math.abs(c.vy) * tuning.bounce;
                    c.avx *= 0.62;
                    c.avz *= 0.62;
                  } else if (c.vy < 0) {
                    c.vy = 0;
                  }
                  c.vx *= slideF;
                  c.vz *= slideF;
                  c.avx *= angF;
                  c.avy *= angF;
                  c.avz *= angF;
                } else {
                  if (c.vy > 0) c.vy = -c.vy * tuning.bounce;
                  c.vx *= 0.78;
                  c.vz *= 0.78;
                }
              } else if (ox <= oz) {
                const s = dx >= 0 ? 1 : -1;
                c.px += s * ox;
                if (c.vx * s < 0) c.vx = -c.vx * (tuning.bounce + 0.08);
              } else {
                const s = dz >= 0 ? 1 : -1;
                c.pz += s * oz;
                if (c.vz * s < 0) c.vz = -c.vz * (tuning.bounce + 0.08);
              }
            }
          }
        }

        // Multi-Point Convex Hull XPBD & Impulse Solver against craters, berms & rubble piles
        const hullRes = solveHullPointsAgainstFloor(
          c,
          this.sampleActiveFloor,
          this._floorScratch,
          subDt,
        );
        if (hullRes.onGround) {
          onGround = true;
          if (hullRes.maxImpactVy > 2.8 && !c.settledGroundHit) {
            c.settledGroundHit = true;
            this.onGroundSlam?.(
              c.material,
              hullRes.contactX,
              hullRes.contactY,
              hullRes.contactZ,
              hullRes.maxImpactVy,
            );
          }
          if (this.onChunkGrind && hullRes.slipSpeed > 2.2 && c.grindCooldown <= 0) {
            c.grindCooldown = 0.14;
            this.onChunkGrind(
              c.material,
              hullRes.contactX,
              hullRes.contactY,
              hullRes.contactZ,
              hullRes.slipSpeed,
            );
          }
        }

        // Integrate quaternion
        const halfDt = 0.5 * subDt;
        const dqx = c.avx * halfDt;
        const dqy = c.avy * halfDt;
        const dqz = c.avz * halfDt;
        const qx = c.qx;
        const qy = c.qy;
        const qz = c.qz;
        const qw = c.qw;
        c.qx += dqx * qw + dqy * qz - dqz * qy;
        c.qy += dqy * qw + dqz * qx - dqx * qz;
        c.qz += dqz * qw + dqx * qy - dqy * qx;
        c.qw += -dqx * qx - dqy * qy - dqz * qz;
        const qLen = Math.hypot(c.qx, c.qy, c.qz, c.qw) || 1;
        c.qx /= qLen;
        c.qy /= qLen;
        c.qz /= qLen;
        c.qw /= qLen;
      }

      if ((onGround || onObstacleTop) && (c.avx * c.avx + c.avy * c.avy + c.avz * c.avz < 0.14 || c.age > 3.8)) {
        if (c.age > 3.8) {
          c.avx *= 0.72;
          c.avy *= 0.72;
          c.avz *= 0.72;
        }
        if (c.avx * c.avx + c.avy * c.avy + c.avz * c.avz < 0.14) {
          c.avx = 0;
          c.avy = 0;
          c.avz = 0;
        }
      }

      c.mesh.position.set(c.px, c.py, c.pz);
      c.mesh.quaternion.set(c.qx, c.qy, c.qz, c.qw);

      const speedSq = c.vx * c.vx + c.vy * c.vy + c.vz * c.vz;
      const angSq = c.avx * c.avx + c.avy * c.avy + c.avz * c.avz;
      if ((onGround || onObstacleTop) && speedSq < 0.14 && angSq < 0.22) {
        c.sleepTimer += dt;
      } else {
        c.sleepTimer = 0;
      }

      // Freeze settled chunks perched on top of surviving blocks (still free to fall if block breaks later)
      if (onObstacleTop && !onGround && c.sleepTimer >= 0.28) {
        c.vx = 0;
        c.vy = 0;
        c.vz = 0;
        c.avx = 0;
        c.avy = 0;
        c.avz = 0;
      }

      if (c.py < -12 || c.age > 18) {
        this.activeChunks.splice(i, 1);
        this.scene.remove(c.mesh);
        c.mesh.geometry.dispose();
        this.shadowDirty = true;
        continue;
      }

      const flCheck = this.sampleActiveFloor(c.px, c.pz, this._floorScratch);
      if (
        (onGround && (c.sleepTimer >= 0.32 || c.age > 4.2)) ||
        (c.age > 6.5 && c.py <= flCheck.height + c.supportRadius + 0.45)
      ) {
        this.activeChunks.splice(i, 1);
        this.bakeChunkToStaticLayer(c);
      }
    }

    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      for (const pool of this.secondaryPools[mat]) {
        pool.update(dt, elapsed);
      }
    }
    for (const pool of this.soilPools) {
      pool.update(dt, elapsed);
    }
    for (const pool of this.ironHardwarePools) {
      pool.update(dt, elapsed);
    }
    this.feathers.update(dt, elapsed, 7.5);
  }

  public preparePrewarm(): () => void {
    const tinyGeo = new THREE.BufferGeometry();
    tinyGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3),
    );
    tinyGeo.setAttribute(
      'normal',
      new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 3),
    );
    tinyGeo.setAttribute(
      'uv',
      new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1]), 2),
    );
    tinyGeo.setAttribute(
      'aInnerFace',
      new THREE.BufferAttribute(new Float32Array([0, 1, 0]), 1),
    );

    const tempMeshes: THREE.Mesh[] = [];
    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      const m = new THREE.Mesh(tinyGeo, this.fractureMaterials[mat]);
      m.position.set(0, 0.5, 0);
      m.scale.setScalar(0.0001);
      m.frustumCulled = false;
      m.castShadow = !this.isSoftwareGl && mat !== 'glass';
      this.scene.add(m);
      tempMeshes.push(m);
    }

    let restored = false;
    return () => {
      if (restored) return;
      restored = true;
      for (const m of tempMeshes) {
        this.scene.remove(m);
      }
      tinyGeo.dispose();
    };
  }

  public reset(): void {
    for (const c of this.activeChunks) {
      this.scene.remove(c.mesh);
      c.mesh.geometry.dispose();
    }
    this.activeChunks = [];
    this.shadowDirty = false;
    this.rubble.reset();

    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      this.staticLayers[mat].reset();
      for (const pool of this.secondaryPools[mat]) {
        pool.reset();
      }
    }
    for (const pool of this.soilPools) {
      pool.reset();
    }
    for (const pool of this.ironHardwarePools) {
      pool.reset();
    }
    this.feathers.reset();
  }

  public dispose(): void {
    this.reset();
    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      this.staticLayers[mat].dispose();
      for (const pool of this.secondaryPools[mat]) {
        pool.dispose();
      }
      this.fractureMaterials[mat].dispose();
    }
    for (const pool of this.soilPools) {
      pool.dispose();
    }
    this.soilClodMaterial.dispose();
    for (const pool of this.ironHardwarePools) {
      pool.dispose();
    }
    this.ironMat.dispose();
    this.feathers.dispose();
  }
}

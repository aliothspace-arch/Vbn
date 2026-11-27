import test from 'node:test';
import assert from 'node:assert/strict';
import { solveHullPointsAgainstFloor, type HullBodyState } from './debris';
import type { TerrainFloorSample } from './terrainReaction';

test('solveHullPointsAgainstFloor tilts flat convex hull slab flush onto sloped crater floor without sinking', () => {
  const slab: HullBodyState = {
    px: 10.0,
    py: 0.42,
    pz: 0.0,
    vx: 0.0,
    vy: -3.2,
    vz: 0.0,
    qx: 0,
    qy: 0,
    qz: 0,
    qw: 1,
    avx: 0,
    avy: 0,
    avz: 0,
    invMass: 1 / 2.2,
    invInertia: 1 / 0.35,
    bounce: 0.16,
    friction: 0.65,
    contactPoints: [
      { x: -0.45, y: -0.14, z: -0.32 },
      { x: 0.45, y: -0.14, z: -0.32 },
      { x: -0.45, y: -0.14, z: 0.32 },
      { x: 0.45, y: -0.14, z: 0.32 },
      { x: -0.45, y: 0.14, z: -0.32 },
      { x: 0.45, y: 0.14, z: -0.32 },
      { x: -0.45, y: 0.14, z: 0.32 },
      { x: 0.45, y: 0.14, z: 0.32 },
    ],
  };

  // Crater wall sloping downward to the right (-0.36 grade)
  const sampleFloor = (x: number, _z: number, out: TerrainFloorSample): TerrainFloorSample => {
    const h = -0.36 * (x - 10.0);
    const invLen = 1 / Math.hypot(0.36, 1, 0);
    out.height = h;
    out.craterOffset = h;
    out.rubbleHeight = 0;
    out.scorch = 1;
    out.nx = 0.36 * invLen;
    out.ny = invLen;
    out.nz = 0;
    return out;
  };

  const scratch: TerrainFloorSample = {
    height: 0,
    craterOffset: 0,
    rubbleHeight: 0,
    scorch: 0,
    nx: 0,
    ny: 1,
    nz: 0,
  };

  const subDt = 1 / 120;
  for (let i = 0; i < 60; i++) {
    slab.vy -= 22 * subDt;
    slab.px += slab.vx * subDt;
    slab.py += slab.vy * subDt;
    slab.pz += slab.vz * subDt;

    // Integrate angular velocity quaternion
    const wx = slab.avx * subDt * 0.5;
    const wy = slab.avy * subDt * 0.5;
    const wz = slab.avz * subDt * 0.5;
    const qx = slab.qx;
    const qy = slab.qy;
    const qz = slab.qz;
    const qw = slab.qw;
    slab.qx = qx + (wx * qw + wy * qz - wz * qy);
    slab.qy = qy + (wy * qw - wx * qz + wz * qx);
    slab.qz = qz + (wz * qw + wx * qy - wy * qx);
    slab.qw = qw + (-wx * qx - wy * qy - wz * qz);
    const qLen = Math.hypot(slab.qx, slab.qy, slab.qz, slab.qw) || 1;
    slab.qx /= qLen;
    slab.qy /= qLen;
    slab.qz /= qLen;
    slab.qw /= qLen;

    solveHullPointsAgainstFloor(slab, sampleFloor, scratch, subDt);
    slab.vx *= 0.98;
    slab.vz *= 0.98;
    slab.avx *= 0.94;
    slab.avy *= 0.94;
    slab.avz *= 0.94;
  }

  const floorAtCenter = sampleFloor(slab.px, slab.pz, scratch).height;
  assert.ok(
    slab.py >= floorAtCenter + 0.04,
    `Slab center must stay above tilted floor (${floorAtCenter.toFixed(3)}), got y=${slab.py.toFixed(3)}`,
  );
  // Slope tilts downward toward +X -> slab rotates clockwise around Z -> negative qz
  assert.ok(slab.qz < -0.04, `Expected slab to tilt onto crater slope (negative qz), got ${slab.qz}`);
});

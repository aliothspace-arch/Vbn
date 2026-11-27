import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clipConvexPolyhedron,
  clipPolygon2D,
  computePartialCleavage,
  createBoxPolyhedron,
  createIronHardwareVariants,
  createSecondaryDebrisVariants,
  createSoilClodVariants,
  generateFractureData,
} from './fracture';

test('clipPolygon2D clips square cleanly against diagonal half-plane', () => {
  const rect = [
    { u: -1, v: -1 },
    { u: 1, v: -1 },
    { u: 1, v: 1 },
    { u: -1, v: 1 },
  ];
  const clipped = clipPolygon2D(rect, Math.SQRT1_2, Math.SQRT1_2, 0);
  assert.equal(clipped.length, 3, 'Diagonal clip through origin should produce a triangle');
  for (const pt of clipped) {
    assert.ok(Number.isFinite(pt.u) && Number.isFinite(pt.v));
    assert.ok(pt.u * Math.SQRT1_2 + pt.v * Math.SQRT1_2 <= 1e-4);
  }
});

test('clipConvexPolyhedron splits box and creates distinct inner cap face', () => {
  const box = createBoxPolyhedron(1, 0.5, 0.5);
  const half = clipConvexPolyhedron(box, { x: 1, y: 0.25, z: 0 }, 0, true);
  assert.ok(half && half.length >= 5, 'Clipped polyhedron should have >= 5 faces');
  const innerFaces = half!.filter((f) => f.isInner);
  assert.equal(innerFaces.length, 1, 'Exactly one newly cleaved inner cap face should be marked');
});

test('generateFractureData creates irregular Voronoi chunks with inner faces for wood, stone, and glass', () => {
  const cases: Array<{
    material: 'wood' | 'stone' | 'glass';
    halfExtents: { x: number; y: number; z: number };
    impact: { x: number; y: number; z: number };
    minPieces: number;
  }> = [
    {
      material: 'wood',
      halfExtents: { x: 1.5, y: 0.24, z: 0.35 },
      impact: { x: -0.9, y: 0.1, z: 0 },
      minPieces: 5,
    },
    {
      material: 'stone',
      halfExtents: { x: 0.55, y: 1.1, z: 0.55 },
      impact: { x: -0.45, y: 0.2, z: 0.1 },
      minPieces: 5,
    },
    {
      material: 'glass',
      halfExtents: { x: 0.22, y: 1.1, z: 1.0 },
      impact: { x: -0.1, y: 0.3, z: -0.2 },
      minPieces: 6,
    },
  ];

  for (const c of cases) {
    const pieces = generateFractureData(c.halfExtents, c.material, c.impact, 42);
    assert.ok(
      pieces.length >= c.minPieces,
      `Expected >= ${c.minPieces} pieces for ${c.material}, got ${pieces.length}`,
    );

    let hasInnerFaceVerts = false;
    let hasOuterFaceVerts = false;
    let hasNonNan = true;
    let minImpDist = Infinity;
    let maxImpDist = 0;

    for (const p of pieces) {
      assert.ok(p.positions.length >= 12);
      assert.equal(p.positions.length, p.normals.length);
      assert.equal(p.uvs.length * 3, p.positions.length * 2);
      assert.equal(p.innerMask.length * 3, p.positions.length);

      for (let i = 0; i < p.positions.length; i++) {
        if (!Number.isFinite(p.positions[i]) || !Number.isFinite(p.normals[i])) {
          hasNonNan = false;
        }
      }
      for (let i = 0; i < p.innerMask.length; i++) {
        if (p.innerMask[i] > 0.5) hasInnerFaceVerts = true;
        else hasOuterFaceVerts = true;
      }

      minImpDist = Math.min(minImpDist, p.distanceFromImpact);
      maxImpDist = Math.max(maxImpDist, p.distanceFromImpact);
    }

    assert.ok(hasNonNan, `${c.material} fracture vertices must all be finite`);
    assert.ok(hasInnerFaceVerts, `${c.material} pieces must tag newly broken internal faces`);
    assert.ok(hasOuterFaceVerts, `${c.material} pieces must retain exterior faces`);
    assert.ok(maxImpDist > minImpDist, `${c.material} pieces should span away from impact site`);
  }
});

test('createSecondaryDebrisVariants produces 4 non-indexed sculpted geometries per material', () => {
  for (const mat of ['wood', 'stone', 'glass', 'metal'] as const) {
    const variants = createSecondaryDebrisVariants(mat, 4);
    assert.equal(variants.length, 4, `Expected 4 variants for ${mat}`);
    for (const geo of variants) {
      assert.equal(geo.index, null, `${mat} variant must be non-indexed for StaticMergedDemolitionLayer`);
      const pos = geo.attributes.position;
      const nrm = geo.attributes.normal;
      const inner = geo.attributes.aInnerFace;
      assert.ok(pos && pos.count >= 12, `${mat} variant must have rich geometry vertices`);
      assert.ok(nrm && nrm.count === pos.count, `${mat} variant must have normals`);
      assert.ok(inner && inner.count === pos.count, `${mat} variant must include aInnerFace`);
      for (let i = 0; i < pos.count * 3; i++) {
        assert.ok(Number.isFinite(pos.array[i]) && Number.isFinite(nrm.array[i]));
      }
      geo.dispose();
    }
  }
});

test('createSoilClodVariants and createIronHardwareVariants produce valid non-indexed sculpted meshes', () => {
  const clods = createSoilClodVariants(4);
  assert.equal(clods.length, 4);
  for (const geo of clods) {
    assert.equal(geo.index, null, 'Soil clod geometry must be non-indexed');
    const pos = geo.attributes.position;
    const inner = geo.attributes.aInnerFace;
    assert.ok(pos && pos.count >= 60, 'Soil clod must have subdivided organic relief');
    assert.ok(inner && inner.count === pos.count, 'Soil clod must classify top turf crust vs torn soil');
    geo.computeBoundingBox();
    const bb = geo.boundingBox!;
    const w = bb.max.x - bb.min.x;
    const h = bb.max.y - bb.min.y;
    const d = bb.max.z - bb.min.z;
    assert.ok(h < Math.max(w, d) * 0.92, `Soil clod should read as torn slab/wedge rather than sphere (h=${h}, w=${w}, d=${d})`);
    geo.dispose();
  }

  const brackets = createIronHardwareVariants(3);
  assert.equal(brackets.length, 3);
  for (const geo of brackets) {
    assert.equal(geo.index, null, 'Iron bracket geometry must be non-indexed');
    const pos = geo.attributes.position;
    const inner = geo.attributes.aInnerFace;
    assert.ok(pos && pos.count >= 24, 'Iron hardware bracket must have beveled sculpted detail');
    assert.ok(inner && inner.count === pos.count);
    geo.dispose();
  }

  // Verify stone fracture pieces carry rich multi-ring cleavage facets (>= 70 verts total across pieces)
  const stonePieces = generateFractureData({ x: 0.7, y: 1.2, z: 0.7 }, 'stone', { x: -0.4, y: 0.1, z: 0 }, 99);
  const totalStoneVerts = stonePieces.reduce((acc, p) => acc + p.positions.length / 3, 0);
  assert.ok(totalStoneVerts >= 220, `Expected high-facet multi-ring stone fracture mesh, got ${totalStoneVerts} verts`);
});

test('fracture pieces include convex hull contactPoints and computePartialCleavage handles chip vs beam split', () => {
  const pieces = generateFractureData({ x: 0.8, y: 0.6, z: 0.6 }, 'stone', { x: -0.5, y: 0.1, z: 0 }, 17);
  for (const p of pieces) {
    assert.ok(Array.isArray(p.contactPoints) && p.contactPoints.length >= 4, 'Every Voronoi piece needs >= 4 hull contactPoints');
    for (const pt of p.contactPoints) {
      assert.ok(Number.isFinite(pt.x) && Number.isFinite(pt.y) && Number.isFinite(pt.z));
    }
  }

  // Stubby stone masonry block -> 'chip' spalling
  const chipRes = computePartialCleavage(
    { x: 0.65, y: 0.65, z: 0.65 },
    'stone',
    { x: -0.62, y: 0.25, z: 0.1 },
    { x: 1, y: -0.1, z: 0 },
    0.72,
    31,
  );
  assert.ok(chipRes, 'Stubby stone block impact should produce cleavage result');
  assert.equal(chipRes!.kind, 'chip');
  assert.ok(
    chipRes!.survivorA.volumeRatio >= 0.42 && chipRes!.survivorA.volumeRatio <= 0.88,
    `Expected sturdy core volumeRatio in [0.42..0.88], got ${chipRes!.survivorA.volumeRatio}`,
  );
  assert.ok(chipRes!.detachedPieces.length >= 1, 'Chip mode should spawn detached spall shard(s)');

  // Elongated wood beam -> 'split' into survivorA + survivorB + seam shards
  const splitRes = computePartialCleavage(
    { x: 2.1, y: 0.3, z: 0.4 },
    'wood',
    { x: 0.15, y: 0.28, z: 0 },
    { x: 0, y: -1, z: 0 },
    0.85,
    47,
  );
  assert.ok(splitRes, 'Elongated beam center hit should produce split result');
  assert.equal(splitRes!.kind, 'split');
  assert.ok(splitRes!.survivorB, 'Split mode must provide survivorB half-beam');
  assert.ok(splitRes!.survivorA.halfExtents.x < 1.8 && splitRes!.survivorB!.halfExtents.x < 1.8);
});


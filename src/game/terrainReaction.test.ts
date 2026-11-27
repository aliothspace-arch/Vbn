import test from 'node:test';
import assert from 'node:assert/strict';
import {
  TerrainReactionController,
  computeSlingshotPadMask,
  evaluateCraterHeightOffset,
  evaluateSeismicWaveOffset,
} from './terrainReaction';

test('evaluateCraterHeightOffset forms concave pit inside blast center and raised dirt berm at rim', () => {
  const controller = new TerrainReactionController();
  controller.trigger({
    kind: 'explosion',
    x: 10,
    z: 0,
    radius: 4.5,
    depth: 0.26,
    rimHeight: 0.13,
    waveAmplitude: 0.24,
    waveRadius: 16,
  });

  const centerOffset = evaluateCraterHeightOffset(10, 0, controller.impacts);
  const rimOffset = evaluateCraterHeightOffset(10 + 4.5 * 0.94, 0, controller.impacts);
  const farOffset = evaluateCraterHeightOffset(10 + 12, 0, controller.impacts);

  assert.ok(centerOffset < -0.2, `Expected depressed crater center, got ${centerOffset}`);
  assert.ok(rimOffset > 0.08, `Expected raised ejecta berm near crater rim, got ${rimOffset}`);
  assert.equal(farOffset, 0);
});

test('computeSlingshotPadMask protects slingshot grounding around (-19.5, 0)', () => {
  assert.equal(computeSlingshotPadMask(-19.5, 0), 0);
  const controller = new TerrainReactionController();
  controller.trigger({
    kind: 'explosion',
    x: -19.5,
    z: 0,
    radius: 4.0,
    depth: 0.3,
    waveAmplitude: 0.25,
  });
  assert.equal(evaluateCraterHeightOffset(-19.5, 0, controller.impacts), 0);
  assert.equal(evaluateSeismicWaveOffset(-19.5, 0, controller.waves), 0);
});

test('TerrainReactionController merges nearby kinetic slams and advances/expires Rayleigh waves', () => {
  const controller = new TerrainReactionController();
  controller.trigger({
    kind: 'kinetic',
    x: 8.0,
    z: 0.4,
    radius: 1.1,
    depth: 0.06,
    waveAmplitude: 0.09,
    waveRadius: 8.0,
    waveDuration: 0.6,
  });
  controller.trigger({
    kind: 'kinetic',
    x: 8.2,
    z: 0.5,
    radius: 1.2,
    depth: 0.06,
    waveAmplitude: 0,
  });

  const activeImpacts = controller.impacts.filter((s) => s.active);
  assert.equal(activeImpacts.length, 1, 'Nearby kinetic slams should merge into a single deepened scar');
  assert.ok(activeImpacts[0].depth > 0.06);

  assert.equal(controller.uniforms.uTerrainReactionCounts.value.x, 1);
  assert.equal(controller.uniforms.uTerrainReactionCounts.value.y, 1);

  controller.step(0.15);
  const wave = controller.waves[0];
  assert.equal(wave.active, true);
  const waveCrest = evaluateSeismicWaveOffset(8.0 + wave.curRadius, 0.4, controller.waves);
  assert.ok(waveCrest > 0.02, `Expected positive Rayleigh wave crest at radius ${wave.curRadius}, got ${waveCrest}`);

  controller.step(0.6);
  assert.equal(wave.active, false);
  assert.equal(controller.uniforms.uTerrainReactionCounts.value.y, 0);

  controller.reset();
  assert.equal(controller.impacts.filter((s) => s.active).length, 0);
  assert.equal(controller.waves.filter((w) => w.active).length, 0);
  assert.equal(controller.uniforms.uTerrainReactionCounts.value.x, 0);
  assert.equal(controller.uniforms.uTerrainReactionCounts.value.y, 0);
});

test('TerrainReactionController.evaluateHeightOffset exposes deep ~0.6m blast pits and raised ~0.3m rims', () => {
  const controller = new TerrainReactionController();
  controller.trigger({
    kind: 'explosion',
    x: 12.0,
    z: 0.5,
    radius: 5.2,
    depth: 0.62,
    rimHeight: 0.30,
    waveAmplitude: 0.28,
    waveRadius: 20,
  });

  const pit = controller.evaluateHeightOffset(12.0, 0.5);
  const rim = controller.evaluateHeightOffset(12.0 + 5.2 * 0.94, 0.5);
  assert.ok(pit <= -0.58 && pit >= -0.66, `Expected deep crater pit around -0.62m, got ${pit}`);
  assert.ok(rim >= 0.24 && rim <= 0.34, `Expected raised blast berm around +0.30m, got ${rim}`);

  const deepCtrl = new TerrainReactionController();
  deepCtrl.trigger({
    kind: 'explosion',
    x: 15.0,
    z: 0.0,
    radius: 6.4,
    depth: 0.78,
    rimHeight: 0.36,
    waveAmplitude: 0.32,
    waveRadius: 23,
  });
  const deepPit = deepCtrl.evaluateHeightOffset(15.0, 0.0);
  const deepRim = deepCtrl.evaluateHeightOffset(15.0 + 6.4 * 0.94, 0.0);
  assert.ok(deepPit <= -0.74 && deepPit >= -0.82, `Expected heavy blast pit around -0.78m, got ${deepPit}`);
  assert.ok(deepRim >= 0.32 && deepRim <= 0.40, `Expected heavy upturned rim around +0.36m, got ${deepRim}`);
});

test('PersistentTerrainField preserves >15 cumulative blast craters without eviction and supports rubble stacking & slope normals', () => {
  const controller = new TerrainReactionController();

  // Trigger 18 spaced explosion craters across the playable arena (exceeds legacy 12-slot cap)
  for (let i = 0; i < 18; i++) {
    const cx = -8 + i * 2.4;
    const cz = (i % 3 - 1) * 4.5;
    controller.trigger({
      kind: 'explosion',
      x: cx,
      z: cz,
      radius: 2.6,
      depth: 0.56,
      rimHeight: 0.24,
      waveAmplitude: 0.12,
      waveRadius: 10,
      seed: 10 + i,
    });
  }

  assert.equal(controller.field.totalCraterStamps, 18);

  // Earliest crater (i=0 at x=-8, z=-4.5) must still be deeply excavated in persistent heightfield
  const firstPit = controller.sampleFloor(-8, -4.5);
  assert.ok(firstPit.craterOffset < -0.35, `Expected first crater to remain intact, got ${firstPit.craterOffset}`);
  assert.ok(firstPit.scorch > 0.5, `Expected scorch mask in first crater, got ${firstPit.scorch}`);

  // Last crater (i=17) must also be deeply excavated
  const lastX = -8 + 17 * 2.4;
  const lastZ = (17 % 3 - 1) * 4.5;
  const lastPit = controller.sampleFloor(lastX, lastZ);
  assert.ok(lastPit.craterOffset < -0.35, `Expected 18th crater to be sculpted, got ${lastPit.craterOffset}`);

  // Sample inner crater wall: must yield tilted normal pointing back toward crater center (+nx for left wall)
  const leftWall = controller.sampleFloor(lastX - 1.35, lastZ);
  assert.ok(leftWall.ny < 0.995 && leftWall.nx > 0.05, `Expected inward-tilted wall normal, got (${leftWall.nx}, ${leftWall.ny})`);

  // Stamp settled rubble into first crater pit and verify sampleFloor height rises cleanly
  const heightBeforeRubble = firstPit.height;
  controller.stampRubble(-8, -4.5, 1.4, 0.22);
  const afterRubble = controller.sampleFloor(-8, -4.5);
  assert.ok(afterRubble.rubbleHeight > 0.14, `Expected accumulated rubble thickness > 0.14, got ${afterRubble.rubbleHeight}`);
  assert.ok(afterRubble.height > heightBeforeRubble + 0.08, 'Floor height should elevate atop baked rubble bed');

  controller.reset();
  assert.equal(controller.field.totalCraterStamps, 0);
  assert.equal(controller.sampleFloor(-8, -4.5).craterOffset, 0);
});


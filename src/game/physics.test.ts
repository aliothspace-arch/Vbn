import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyDebrisChunkImpact,
  buildStructuralJoints,
  createBirdBody,
  createBlockBody,
  createPhysicsWorld,
  createPigBody,
  predictTrajectory,
  stepPhysicsWorld,
  triggerBirdAbility,
} from './physics';
import { computeStars, LEVEL_COUNT, LEVEL_METADATA, loadLevelDefinition, SLINGSHOT_ORIGIN } from './levels';

test('predictTrajectory produces a valid parabolic arc descending with gravity', () => {
  const pts = predictTrajectory(SLINGSHOT_ORIGIN, { x: 20, y: 12, z: 0 }, -19.5, 25, 0.08);
  assert.ok(pts.length > 8);
  assert.ok(pts[0].x > SLINGSHOT_ORIGIN.x);
  const peakY = Math.max(...pts.map((p) => p.y));
  assert.ok(peakY > SLINGSHOT_ORIGIN.y + 2);
});

test('sphere bounces off ground plane with restitution and never sinks below radius', () => {
  const world = createPhysicsWorld(-19.5);
  const bird = createBirdBody('b1', 'red', 0, 5, 0);
  bird.launched = true;
  world.bodies.push(bird);

  for (let i = 0; i < 90; i++) {
    stepPhysicsWorld(world, 1 / 60);
  }

  assert.ok(bird.position.y >= bird.radius - 0.03, `Expected y >= ${bird.radius}, got ${bird.position.y}`);
});

test('glass breaks under moderate bird impact while stone resists the same light impact', () => {
  const worldGlass = createPhysicsWorld(-19.5);
  const glass = createBlockBody('g1', 5, 1.0, 0, 0.5, 2.0, 2.0, 'glass');
  const bird1 = createBirdBody('b1', 'red', 3.5, 1.0, 0);
  bird1.launched = true;
  bird1.velocity = { x: 16, y: 0, z: 0 };
  worldGlass.bodies.push(glass, bird1);

  const worldStone = createPhysicsWorld(-19.5);
  const stone = createBlockBody('s1', 5, 1.0, 0, 0.5, 2.0, 2.0, 'stone');
  const bird2 = createBirdBody('b2', 'red', 3.5, 1.0, 0);
  bird2.launched = true;
  bird2.velocity = { x: 16, y: 0, z: 0 };
  worldStone.bodies.push(stone, bird2);

  for (let i = 0; i < 30; i++) {
    stepPhysicsWorld(worldGlass, 1 / 60);
    stepPhysicsWorld(worldStone, 1 / 60);
  }

  assert.equal(glass.alive, false, 'Glass should shatter on direct impact');
  assert.equal(stone.alive, true, 'Stone should survive moderate red bird hit');
});

test('yellow bird boost accelerates velocity and black bird explosion shatters close stone while damaging mid-range masonry', () => {
  const world = createPhysicsWorld(-19.5);
  const yellow = createBirdBody('y1', 'yellow', 0, 6, 0);
  yellow.launched = true;
  yellow.velocity = { x: 12, y: 2, z: 0 };
  world.bodies.push(yellow);

  triggerBirdAbility(world, yellow);
  assert.ok(yellow.velocity.x > 25, 'Yellow boost should substantially increase forward speed');

  const closeStone = createBlockBody('s1', 10, 1, 0, 1.2, 2.0, 1.2, 'stone');
  const midStone = createBlockBody('s2', 13.8, 1, 0, 1.2, 2.0, 1.2, 'stone');
  const distantPig = createPigBody('p2', 16.9, 0.6, 0, 0.6, 'grunt');
  const pig = createPigBody('p1', 12, 0.6, 0, 0.6, 'grunt');
  const black = createBirdBody('k1', 'black', 11, 1.2, 0);
  black.launched = true;
  world.bodies.push(closeStone, midStone, pig, distantPig, black);

  const events = triggerBirdAbility(world, black);
  assert.ok(events.some((e) => e.type === 'explosion'));
  assert.equal(pig.alive, false, 'Point-blank pig should pop in explosion');
  assert.equal(distantPig.alive, true, 'Pig at outer blast perimeter (5.9m) should survive');
  assert.equal(closeStone.alive, false, 'Point-blank hippo explosion should shatter stone masonry');
  assert.ok(midStone.hp < midStone.maxHp * 0.55, 'Mid-range stone block should suffer heavy structural damage');
});

test('all 18 level fortresses remain standing with all blocks and pigs alive during idle settling', async () => {
  for (let idx = 0; idx < LEVEL_COUNT; idx++) {
    const lvl = await loadLevelDefinition(idx);
    const world = createPhysicsWorld(-19.5);
    lvl.blocks.forEach((b, idx) => {
      const body = createBlockBody(`blk-${idx}`, b.x, b.y, b.z, b.w, b.h, b.d, b.material, b.ry ?? 0);
      body.isSleeping = false;
      world.bodies.push(body);
    });
    buildStructuralJoints(world);
    assert.ok(
      world.joints.length >= 10,
      `Level ${lvl.id} (${lvl.name}) should generate structural joints (got ${world.joints.length})`,
    );
    lvl.pigs.forEach((p, idx) => {
      const pig = createPigBody(`pig-${idx}`, p.x, p.y, p.z, p.radius, p.variant);
      pig.isSleeping = false;
      world.bodies.push(pig);
    });

    for (let i = 0; i < 120; i++) {
      stepPhysicsWorld(world, 1 / 60);
    }

    const aliveBlocks = world.bodies.filter((b) => b.kind === 'block' && b.alive).length;
    assert.equal(
      aliveBlocks,
      lvl.blocks.length,
      `Level ${lvl.id} (${lvl.name}) lost a block while idle!`,
    );

    const alivePigs = world.bodies.filter((b) => b.kind === 'pig' && b.alive).length;
    assert.equal(
      alivePigs,
      lvl.pigs.length,
      `Level ${lvl.id} (${lvl.name}) lost a pig while idle!`,
    );
  }
});

test('computeStars returns 0..3 stars matching level thresholds', () => {
  const th: [number, number, number] = [10000, 20000, 30000];
  assert.equal(computeStars(5000, th), 0);
  assert.equal(computeStars(10000, th), 1);
  assert.equal(computeStars(25000, th), 2);
  assert.equal(computeStars(35000, th), 3);
});

test('high-velocity bird impact wakes fortress and triggers chain-reaction collapse', async () => {
  const lvl = await loadLevelDefinition(0);
  const world = createPhysicsWorld(-19.5);
  lvl.blocks.forEach((b, idx) => {
    world.bodies.push(
      createBlockBody(`blk-${idx}`, b.x, b.y, b.z, b.w, b.h, b.d, b.material, b.ry ?? 0),
    );
  });
  lvl.pigs.forEach((p, idx) => {
    world.bodies.push(createPigBody(`pig-${idx}`, p.x, p.y, p.z, p.radius, p.variant));
  });

  const bird = createBirdBody('hero', 'black', 6.5, 2.5, 0);
  bird.launched = true;
  bird.velocity = { x: 24, y: 1.5, z: 0 };
  world.bodies.push(bird);

  let destroyedCount = 0;
  for (let i = 0; i < 150; i++) {
    const events = stepPhysicsWorld(world, 1 / 60);
    for (const ev of events) {
      if (ev.type === 'destroy' || ev.type === 'pig_pop') destroyedCount++;
    }
  }
  assert.ok(destroyedCount >= 1, 'Direct heavy strike should destroy glass/blocks or pop pigs');
});

test('structural joints bind stacked fortress blocks and snap with joint_snap events under heavy strike', () => {
  const world = createPhysicsWorld(-19.5);
  const pillar = createBlockBody('p1', 10, 1.5, 0, 0.9, 3.0, 0.9, 'stone');
  const lintel = createBlockBody('l1', 10, 3.35, 0, 4.0, 0.7, 1.2, 'stone');
  world.bodies.push(pillar, lintel);
  buildStructuralJoints(world);
  assert.equal(world.joints.length, 1, 'Stacked pillar and lintel should form 1 mortar joint');

  const bird = createBirdBody('b1', 'black', 7.5, 3.35, 0);
  bird.launched = true;
  bird.velocity = { x: 26, y: 0.5, z: 0 };
  world.bodies.push(bird);

  let jointSnapCount = 0;
  for (let i = 0; i < 60; i++) {
    const events = stepPhysicsWorld(world, 1 / 60);
    for (const ev of events) {
      if (ev.type === 'joint_snap') jointSnapCount++;
    }
  }
  assert.ok(jointSnapCount >= 1, 'Heavy shear strike should snap the mortar joint and emit joint_snap');
  assert.equal(world.joints[0].broken, true);
});

test('kinetic penetration allows fast yellow bird to smash cleanly through glass while retaining >70% forward velocity', () => {
  const world = createPhysicsWorld(-19.5);
  const glass = createBlockBody('g1', 6, 1.5, 0, 0.45, 2.4, 2.0, 'glass');
  const bird = createBirdBody('y1', 'yellow', 4.4, 1.5, 0);
  bird.launched = true;
  bird.velocity = { x: 24, y: 0, z: 0 };
  world.bodies.push(glass, bird);

  for (let i = 0; i < 15; i++) {
    stepPhysicsWorld(world, 1 / 60);
  }

  assert.equal(glass.alive, false, 'Glass pane should shatter on high-speed yellow bird strike');
  assert.ok(
    bird.velocity.x > 16.8,
    `Expected yellow bird to retain >70% forward speed (>16.8), got ${bird.velocity.x.toFixed(2)}`,
  );
});

test('fast Voronoi rubble chunk impact pops an exposed grunt pig', () => {
  const world = createPhysicsWorld(-19.5);
  const pig = createPigBody('p1', 12, 0.7, 0, 0.65, 'grunt');
  world.bodies.push(pig);

  const events = applyDebrisChunkImpact(
    world,
    { x: 11.4, y: 0.7, z: 0 },
    { x: 18, y: -2, z: 0 },
    0.42,
    'stone',
  );

  assert.equal(pig.alive, false, 'High-speed stone Voronoi chunk should pop exposed grunt pig');
  assert.ok(events.some((e) => e.type === 'pig_pop'));
});

test('grounded spinning pig and bird damp vertical Y-axis spin and settle cleanly without spinning forever', () => {
  const world = createPhysicsWorld(-19.5);
  const pig = createPigBody('spin-pig', 8, 0.5, 0, 0.5, 'grunt');
  pig.isSleeping = false;
  pig.angularVelocity = { x: 2, y: 14, z: -2 };
  const bird = createBirdBody('spin-bird', 'red', 2, 0.44, 0);
  bird.launched = true;
  bird.angularVelocity = { x: 1.5, y: 12, z: 1.5 };
  world.bodies.push(pig, bird);

  for (let i = 0; i < 75; i++) {
    stepPhysicsWorld(world, 1 / 60);
  }

  assert.equal(pig.isSleeping, true, 'Grounded spinning pig should damp Y spin and sleep within 1.25s');
  assert.equal(bird.isSleeping, true, 'Grounded spinning bird should damp Y spin and sleep within 1.25s');
  assert.equal(Math.abs(pig.angularVelocity.y), 0);
  assert.equal(Math.abs(bird.angularVelocity.y), 0);
});

test('metal resists red bird strikes with ricochet sparks, shatters to black bird blast, and crushes wood when dropped', () => {
  const worldHit = createPhysicsWorld(-19.5);
  const metalWall = createBlockBody('m1', 6, 1.5, 0, 0.85, 2.8, 2.2, 'metal');
  const red = createBirdBody('r1', 'red', 4.3, 1.5, 0);
  red.launched = true;
  red.velocity = { x: 18, y: 0, z: 0 };
  worldHit.bodies.push(metalWall, red);

  let ricochetEvents = 0;
  for (let i = 0; i < 30; i++) {
    const events = stepPhysicsWorld(worldHit, 1 / 60);
    for (const ev of events) {
      if (ev.type === 'impact' && ev.material === 'metal') ricochetEvents++;
    }
  }
  assert.equal(metalWall.alive, true, 'Metal wall should survive direct red bird hit');
  assert.ok(metalWall.hp > metalWall.maxHp * 0.9, 'Metal should take negligible damage from red bird');
  assert.ok(ricochetEvents >= 1, 'Metal should emit metallic ricochet impact events');

  const worldBlast = createPhysicsWorld(-19.5);
  const metalTarget = createBlockBody('m2', 10, 1.4, 0, 0.9, 2.8, 2.2, 'metal');
  const black = createBirdBody('k1', 'black', 8.9, 1.4, 0);
  black.launched = true;
  worldBlast.bodies.push(metalTarget, black);
  triggerBirdAbility(worldBlast, black);
  assert.equal(metalTarget.alive, true, 'Forged metal should survive a single black bird explosion');
  assert.ok(metalTarget.hp < metalTarget.maxHp * 0.88, 'Close black bird explosion should dent and damage forged metal');

  const worldCrush = createPhysicsWorld(-19.5);
  const woodPost = createBlockBody('w1', 12, 1.0, 0, 0.65, 2.0, 0.65, 'wood');
  const metalSlab = createBlockBody('m3', 12, 6.0, 0, 4.0, 0.6, 3.6, 'metal');
  metalSlab.isSleeping = false;
  worldCrush.bodies.push(woodPost, metalSlab);
  for (let i = 0; i < 90; i++) {
    stepPhysicsWorld(worldCrush, 1 / 60);
  }
  assert.ok(
    woodPost.hp < woodPost.maxHp * 0.65 || !woodPost.alive,
    'Falling heavy metal slab should severely crush or shatter wood support underneath',
  );
});

test('all 18 levels follow strict material progression, pigCount sync, and scale from huts to citadels', async () => {
  const blockCounts: number[] = [];
  for (let idx = 0; idx < LEVEL_COUNT; idx++) {
    const lvl = await loadLevelDefinition(idx);
    assert.equal(lvl.pigs.length, LEVEL_METADATA[idx].pigCount, `Level ${lvl.id} pigCount mismatch`);
    blockCounts.push(lvl.blocks.length);

    const mats = new Set(lvl.blocks.map((b) => b.material));
    if (idx < 4) {
      assert.deepEqual([...mats], ['wood'], `Level ${lvl.id} (1-4) should be 100% wood`);
    } else if (idx < 8) {
      assert.ok(mats.has('glass'), `Level ${lvl.id} (5-8) should feature glass`);
      assert.ok(!mats.has('stone') && !mats.has('metal'), `Level ${lvl.id} (5-8) should not have stone/metal`);
    } else if (idx < 14) {
      assert.ok(mats.has('stone'), `Level ${lvl.id} (9-14) should feature stone`);
      assert.ok(!mats.has('metal'), `Level ${lvl.id} (9-14) should not have metal yet`);
    } else {
      assert.ok(mats.has('metal'), `Level ${lvl.id} (15-18) should feature forged metal`);
    }
  }
  assert.ok(blockCounts[0] <= 18, `Level 1 should be a compact hut (got ${blockCounts[0]} blocks)`);
  assert.ok(
    blockCounts[17] >= blockCounts[0] * 3,
    `Level 18 citadel (${blockCounts[17]} blocks) should be >= 3x Level 1 hut (${blockCounts[0]} blocks)`,
  );
});

test('zeus thunder strike conducts devastating damage into metal and stone, pops pigs, snaps joints, and emits strikeTargets', () => {
  const world = createPhysicsWorld(-19.5);
  const metalA = createBlockBody('m1', 10, 1.4, 0, 0.9, 2.8, 1.8, 'metal');
  const metalB = createBlockBody('m2', 10, 3.2, 0, 3.0, 0.7, 1.8, 'metal');
  const stoneC = createBlockBody('s1', 12.2, 1.2, 0, 1.2, 2.4, 1.4, 'stone');
  const pig = createPigBody('p1', 11.4, 0.65, 0, 0.65, 'grunt');
  world.bodies.push(metalA, metalB, stoneC, pig);
  buildStructuralJoints(world);

  const zeus = createBirdBody('z1', 'zeus', 8.5, 4.2, 0);
  zeus.launched = true;
  zeus.velocity = { x: 14, y: -2, z: 0 };
  world.bodies.push(zeus);

  const events = triggerBirdAbility(world, zeus);
  const shock = events.find((e) => e.type === 'shockwave' && e.birdType === 'zeus');
  assert.ok(shock, 'Zeus ability should emit shockwave event');
  assert.ok((shock?.strikeTargets?.length ?? 0) >= 3, 'Zeus shockwave should chain across multiple strikeTargets');
  assert.equal(pig.alive, false, 'Nearby pig should pop from Olympic lightning arc');
  assert.ok(metalA.hp < metalA.maxHp * 0.25, 'Lightning conductivity should devastate primary metal blocks');
  assert.equal(stoneC.alive, false, 'Chain thunderbolts should shatter nearby stone masonry');
  assert.ok(zeus.damageMultiplier >= 3.0, 'Zeus should gain supercharged dive multiplier');
});

test('specter spectral vortex dissolves mortar joints, lifts blocks upward, shatters glass, and emits strikeTargets', () => {
  const world = createPhysicsWorld(-19.5);
  const stoneBase = createBlockBody('s1', 10, 1.2, 0, 1.0, 2.4, 1.0, 'stone');
  const glassTop = createBlockBody('g1', 10, 2.9, 0, 2.8, 0.9, 1.2, 'glass');
  const pig = createPigBody('p1', 11.5, 0.6, 0, 0.6, 'grunt');
  world.bodies.push(stoneBase, glassTop, pig);
  buildStructuralJoints(world);
  assert.ok(world.joints.length >= 1, 'Stacked blocks should form at least one structural joint');

  const specter = createBirdBody('sp1', 'specter', 9.2, 2.4, 0);
  specter.launched = true;
  specter.velocity = { x: 12, y: 0, z: 0 };
  world.bodies.push(specter);

  const events = triggerBirdAbility(world, specter);
  const shock = events.find((e) => e.type === 'shockwave' && e.birdType === 'specter');
  assert.ok(shock, 'Specter ability should emit shockwave event');
  assert.ok((shock?.strikeTargets?.length ?? 0) >= 1, 'Specter should target homing wisps');
  assert.equal(world.joints[0].broken, true, 'Spectral vortex should dissolve nearby structural joints');
  assert.equal(glassTop.alive, false, 'Harmonic spectral resonance should shatter nearby glass');
  assert.ok(stoneBase.velocity.y > 4.0, 'Spectral antigravity vortex should lift stone block upward');
});

test('zeus and specter remain the top two highest-impact abilities across a multi-material fortified bastion', () => {
  const measureAbilityScore = (birdType: 'red' | 'yellow' | 'black' | 'zeus' | 'specter'): number => {
    const world = createPhysicsWorld(-19.5);
    const blocks = [
      createBlockBody('w1', 10.0, 1.0, 0, 0.8, 2.0, 1.4, 'wood'),
      createBlockBody('s1', 11.4, 1.2, 0, 1.0, 2.4, 1.4, 'stone'),
      createBlockBody('g1', 11.4, 2.8, 0, 1.4, 0.8, 1.4, 'glass'),
      createBlockBody('m1', 13.0, 1.2, 0, 1.0, 2.4, 1.6, 'metal'),
      createBlockBody('w2', 14.8, 1.0, 0, 0.9, 2.0, 1.4, 'wood'),
      createBlockBody('s2', 16.5, 1.2, 0, 1.0, 2.4, 1.4, 'stone'),
    ];
    const pig1 = createPigBody('p1', 12.2, 0.65, 0, 0.65, 'grunt');
    const pig2 = createPigBody('p2', 15.6, 0.65, 0, 0.65, 'helmet');
    world.bodies.push(...blocks, pig1, pig2);
    buildStructuralJoints(world);

    const bird = createBirdBody('b1', birdType, 9.2, 2.8, 0);
    bird.launched = true;
    bird.velocity = { x: 14, y: -1, z: 0 };
    world.bodies.push(bird);

    const beforeHp = world.bodies
      .filter((b) => b.kind !== 'bird')
      .reduce((acc, b) => acc + b.hp, 0);
    triggerBirdAbility(world, bird);
    const afterHp = world.bodies
      .filter((b) => b.kind !== 'bird')
      .reduce((acc, b) => acc + Math.max(0, b.hp), 0);
    const brokenJoints = world.joints.filter((j) => j.broken).length;
    return (beforeHp - afterHp) + brokenJoints * 35;
  };

  const zeusScore = measureAbilityScore('zeus');
  const specterScore = measureAbilityScore('specter');
  const blackScore = measureAbilityScore('black');
  const redScore = measureAbilityScore('red');
  const yellowScore = measureAbilityScore('yellow');

  assert.ok(zeusScore > blackScore, `Zeus (${zeusScore}) should exceed Black (${blackScore})`);
  assert.ok(specterScore > redScore && specterScore > yellowScore, `Specter (${specterScore}) should exceed Red & Yellow`);
  assert.ok(
    zeusScore > specterScore * 0.95,
    `Zeus (${zeusScore}) should stay top-tier alongside Specter (${specterScore})`,
  );
});

test('terrainFloorFn crater pit drops resting box and tilts it onto sloped crater wall', () => {
  const world = createPhysicsWorld(-19.5);
  world.terrainFloorFn = (x, _z, out) => {
    const res = out ?? {
      height: 0,
      craterOffset: 0,
      rubbleHeight: 0,
      scorch: 0,
      nx: 0,
      ny: 1,
      nz: 0,
    };
    // Crater centered at x = 12 with sloped left wall at x < 12
    const slope = Math.max(0, (12 - x) * 0.35);
    res.height = -0.65 + slope;
    res.craterOffset = res.height;
    res.rubbleHeight = 0;
    res.scorch = 1;
    const invL = 1 / Math.hypot(-0.35, 1, 0);
    res.nx = 0.35 * invL;
    res.ny = invL;
    res.nz = 0;
    return res;
  };

  const block = createBlockBody('crater-box', 11.2, 1.2, 0, 1.2, 0.5, 1.0, 'stone');
  block.isSleeping = false;
  world.bodies.push(block);

  for (let i = 0; i < 65; i++) {
    stepPhysicsWorld(world, 1 / 60);
  }

  assert.ok(block.position.y < 0.05, `Expected box to settle deep inside crater floor, got y=${block.position.y}`);
  assert.ok(Math.abs(block.quaternion.z) > 0.02, 'Box on sloped crater wall should tilt measurably');
});

test('progressive destruction emits partial_fracture on heavy stone chip, beam_split with joint re-anchoring, and metal_dent on close blast', () => {
  // 1. Stone corner chip -> partial_fracture while retaining survivor
  const worldChip = createPhysicsWorld(-19.5);
  worldChip.simTime = 1.2;
  const stone = createBlockBody('s-chip', 8, 0.7, 0, 1.4, 1.4, 1.4, 'stone');
  stone.isSleeping = false;
  const striker = createBirdBody('y1', 'yellow', 6.4, 1.15, 0);
  striker.launched = true;
  striker.velocity = { x: 25, y: -1, z: 0 };
  worldChip.bodies.push(stone, striker);

  let chipEvents = 0;
  for (let i = 0; i < 20; i++) {
    const evs = stepPhysicsWorld(worldChip, 1 / 60);
    for (const e of evs) {
      if (e.type === 'partial_fracture' && e.bodyId === 's-chip') chipEvents++;
    }
  }
  assert.ok(chipEvents >= 1, 'Heavy non-lethal stone strike should emit partial_fracture');
  assert.equal(stone.alive, true, 'Partially spalled stone core must remain alive');
  assert.ok((stone.cleaveCount ?? 0) >= 1);

  // 2. Elongated wood beam supported by two stone pillars -> beam_split re-anchors end joints
  const worldSplit = createPhysicsWorld(-19.5);
  worldSplit.simTime = 1.2;
  const leftPost = createBlockBody('pL', 8.3, 1.0, 0, 0.7, 2.0, 0.9, 'stone');
  const rightPost = createBlockBody('pR', 11.7, 1.0, 0, 0.7, 2.0, 0.9, 'stone');
  const topBeam = createBlockBody('beam1', 10.0, 2.3, 0, 4.2, 0.6, 0.9, 'wood');
  worldSplit.bodies.push(leftPost, rightPost, topBeam);
  buildStructuralJoints(worldSplit);

  const diver = createBirdBody('r1', 'red', 10.0, 3.35, 0);
  diver.launched = true;
  diver.velocity = { x: 0.5, y: -10.5, z: 0 };
  worldSplit.bodies.push(diver);

  let splitEventCount = 0;
  let spawnedChildId: string | undefined;
  for (let i = 0; i < 24; i++) {
    const evs = stepPhysicsWorld(worldSplit, 1 / 60);
    for (const e of evs) {
      if (e.type === 'beam_split' && e.bodyId === 'beam1') {
        splitEventCount++;
        spawnedChildId = e.splitChildId;
      }
    }
  }
  assert.ok(splitEventCount >= 1, 'Center strike on elongated wood beam should emit beam_split');
  assert.ok(spawnedChildId && worldSplit.bodies.some((b) => b.id === spawnedChildId), 'Split must spawn live second half body');

  // 3. Black bird blast adjacent to metal plate -> metal_dent
  const worldMetal = createPhysicsWorld(-19.5);
  const metal = createBlockBody('m-dent', 10, 1.4, 0, 0.9, 2.8, 2.2, 'metal');
  const bomb = createBirdBody('bk', 'black', 8.7, 1.4, 0);
  bomb.launched = true;
  worldMetal.bodies.push(metal, bomb);
  const blastEvs = triggerBirdAbility(worldMetal, bomb);
  assert.ok(blastEvs.some((e) => e.type === 'metal_dent' && e.bodyId === 'm-dent'), 'Close black blast should dent metal armor');
  assert.equal(metal.alive, true, 'Dented metal armor must survive single blast');
});




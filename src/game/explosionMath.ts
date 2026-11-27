import type { Vec3 } from './types';

/**
 * Sedov-Taylor blast wave radius expansion: rapid initial supersonic push,
 * decelerating organically as atmospheric mass is swept up.
 */
export function computeShockwaveRadius(age: number, maxRadius: number, duration: number): number {
  if (age <= 0 || duration <= 0) return 0;
  const t = Math.min(1, age / duration);
  return maxRadius * Math.pow(t, 0.54);
}

/**
 * Acoustic/pressure wave transit delay (seconds) from epicenter to camera.
 */
export function computeAcousticTransitDelay(distanceMeters: number): number {
  const clamped = Math.max(0, distanceMeters);
  return Math.min(0.32, clamped / 95);
}

/**
 * Stochastic turbulent fireball light intensity envelope.
 * Produces an intense sub-50ms ignition spike followed by multi-frequency
 * blackbody flame flicker as soot crusts fold over incandescent plasma.
 */
export function computeStochasticFireIntensity(
  age: number,
  maxAge: number,
  elapsed: number,
): number {
  if (age < 0 || age >= maxAge || maxAge <= 0) return 0;
  const t = age / maxAge;
  const flashSpike = age < 0.06 ? 1.45 * (1 - age / 0.06) : 0;
  const envelope = Math.pow(1 - t, 1.85);
  const flicker =
    0.82 +
    0.22 * Math.sin(elapsed * 43.0 + age * 19.0) +
    0.14 * Math.cos(elapsed * 71.0 - age * 31.0);
  return Math.max(0, (envelope * flicker + flashSpike));
}

function potentialField(x: number, y: number, z: number, t: number): [number, number, number] {
  const p1 = Math.sin(y * 1.15 + t * 1.7) * Math.cos(z * 1.05 - t * 1.2);
  const p2 = Math.sin(z * 1.25 - t * 1.4) * Math.cos(x * 1.1 + t * 1.5);
  const p3 = Math.sin(x * 1.08 + t * 1.3) * Math.cos(y * 1.22 + t * 1.1);
  return [p1, p2, p3];
}

/**
 * Divergence-free-inspired 3D Curl Noise via finite differences of a smooth vector potential.
 */
export function computeCurlNoise3D(x: number, y: number, z: number, time: number): Vec3 {
  const eps = 0.08;
  const inv2Eps = 1 / (2 * eps);

  const [, py1, pz1] = potentialField(x + eps, y, z, time);
  const [, py0, pz0] = potentialField(x - eps, y, z, time);
  const [pxy1, , pzy1] = potentialField(x, y + eps, z, time);
  const [pxy0, , pzy0] = potentialField(x, y - eps, z, time);
  const [pxz1, pyz1] = potentialField(x, y, z + eps, time);
  const [pxz0, pyz0] = potentialField(x, y, z - eps, time);

  const dFz_dy = (pzy1 - pzy0) * inv2Eps;
  const dFy_dz = (pyz1 - pyz0) * inv2Eps;
  const dFx_dz = (pxz1 - pxz0) * inv2Eps;
  const dFz_dx = (pz1 - pz0) * inv2Eps;
  const dFy_dx = (py1 - py0) * inv2Eps;
  const dFx_dy = (pxy1 - pxy0) * inv2Eps;

  return {
    x: dFz_dy - dFy_dz,
    y: dFx_dz - dFz_dx,
    z: dFy_dx - dFx_dy,
  };
}

/**
 * Analytical Toroidal Vortex Ring + Thermal Buoyancy + Curl Advection velocity field
 * for realistic mushroom-cap roll and central stem entrainment.
 */
export function computeToroidalVortexVelocity(
  px: number,
  py: number,
  pz: number,
  cx: number,
  cy: number,
  cz: number,
  age: number,
  ringRadius: number,
  strength: number,
): Vec3 {
  const rx = px - cx;
  const ry = py - cy;
  const rz = pz - cz;
  const horizDist = Math.hypot(rx, rz);
  const safeHoriz = Math.max(0.05, horizDist);
  const hx = rx / safeHoriz;
  const hz = rz / safeHoriz;

  // Distance to the toroidal ring core circle at radius = ringRadius
  const ringOffset = horizDist - ringRadius;
  const distToRing = Math.hypot(ringOffset, ry);
  const coreRadius = Math.max(0.65, ringRadius * 0.72);
  const falloff = Math.exp(-(distToRing * distToRing) / (coreRadius * coreRadius * 1.45));

  // Toroidal circulation:
  // inside ring (ringOffset < 0): strong upward lift
  // top of ring (ry > 0): outward radial curl
  // outer skirt (ringOffset > 0): downward curl
  // base (ry < 0): inward entrainment
  const circSpeed = strength * falloff * (1 / (1 + age * 0.55));
  const vRadial = (ry / Math.max(0.4, distToRing)) * circSpeed;
  const vAxial = (-ringOffset / Math.max(0.4, distToRing)) * circSpeed;

  // Global thermal buoyancy decays smoothly as smoke cools
  const thermalLift = strength * 0.42 * Math.exp(-age * 0.48);

  const curl = computeCurlNoise3D(px * 0.35, py * 0.35, pz * 0.35, age * 1.4);
  const curlAmp = strength * 0.32;

  return {
    x: hx * vRadial + curl.x * curlAmp,
    y: vAxial + thermalLift + curl.y * curlAmp * 0.65,
    z: hz * vRadial + curl.z * curlAmp,
  };
}

export interface MachConeParams {
  active: boolean;
  intensity: number;
  length: number;
  radius: number;
  pulse: number;
}

/**
 * Physical Prandtl-Glauert supersonic Mach cone profile for Yellow Bird's boost.
 * Cone opening radius tightens with velocity while condensation intensity peaks
 * immediately at sonic boom ignition and sheds vapor organically over its lifetime.
 */
export function computeMachConeParams(
  speed: number,
  age: number,
  duration: number,
): MachConeParams {
  if (duration <= 0 || age < 0 || age >= duration || speed <= 8) {
    return { active: false, intensity: 0, length: 0, radius: 0, pulse: 0 };
  }
  const t = age / duration;
  const speedNorm = Math.min(2.2, Math.max(0.5, (speed - 8) / 24));
  const attack = Math.min(1, t / 0.11);
  const decay = Math.pow(1 - t, 1.45);
  const intensity = Math.max(0, Math.min(1, attack * decay * (0.65 + 0.35 * speedNorm)));
  // Higher Mach number produces a sharper, longer aerodynamic vapor cone
  const machFactor = Math.max(1.0, speed / 22);
  const radius = Math.max(0.85, Math.min(1.95, (1.82 / Math.pow(machFactor, 0.45)) * (0.82 + t * 0.42)));
  const length = (2.8 + speedNorm * 1.65) * (0.88 + Math.sin(Math.min(1, t * 2.2) * Math.PI * 0.5) * 0.32);
  const pulse = 0.85 + 0.15 * Math.sin(age * 46.0);
  return { active: true, intensity, length, radius, pulse };
}

export interface KineticPulseWaveState {
  active: boolean;
  progress: number;
  radius: number;
  opacity: number;
  distortion: number;
}

/**
 * Staggered multi-pulse acoustic/kinetic shockwave profile for Red Bird's Onda de Choque.
 */
export function computeKineticPulseWave(
  age: number,
  delay: number,
  duration: number,
  maxRadius: number,
): KineticPulseWaveState {
  const localAge = age - delay;
  if (duration <= 0 || localAge < 0 || localAge >= duration || maxRadius <= 0) {
    return { active: false, progress: 0, radius: 0, opacity: 0, distortion: 0 };
  }
  const progress = Math.min(1, localAge / duration);
  const expand = Math.pow(progress, 0.58);
  const radius = 0.45 + (maxRadius - 0.45) * expand;
  const fadeIn = Math.min(1, progress / 0.12);
  const fadeOut = Math.pow(1 - progress, 1.48);
  const opacity = Math.max(0, Math.min(1, fadeIn * fadeOut));
  const distortion = (1 - progress) * (0.35 + 0.65 * Math.sin(progress * Math.PI));
  return { active: true, progress, radius, opacity, distortion };
}

export interface MushroomPlumeProfile {
  stemHeight: number;
  capRadius: number;
  capElevation: number;
  heatFactor: number;
  sootOpacity: number;
}

/**
 * Hydrodynamic rising stem + toroidal mushroom cap evolution and blackbody cooling curve
 * for Black Bird's cinema pyroclastic detonation.
 */
export function computeMushroomPlumeProfile(age: number, maxAge: number): MushroomPlumeProfile {
  if (maxAge <= 0 || age <= 0) {
    return { stemHeight: 0, capRadius: 0.6, capElevation: 0, heatFactor: 1, sootOpacity: 0 };
  }
  const t = Math.min(1, age / maxAge);
  const riseEase = 1 - Math.pow(1 - t, 2.2);
  const stemHeight = 5.6 * riseEase;
  const capElevation = 1.4 + 6.4 * riseEase;
  const capRadius = 1.15 + 3.65 * Math.pow(t, 0.62);
  const heatFactor = Math.max(0, Math.pow(1 - t, 2.35));
  const fadeIn = Math.min(1, t / 0.14);
  const fadeOut = t >= 1 ? 0 : t > 0.68 ? Math.max(0, (1 - t) / 0.32) : 1;
  const sootOpacity = Math.max(0, Math.min(1, fadeIn * fadeOut));
  return { stemHeight, capRadius, capElevation, heatFactor, sootOpacity };
}

function deterministicHash(seed: number, salt: number): number {
  const s = Math.sin(seed * 127.1 + salt * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

/**
 * Generates a realistic 3D jagged lightning channel between `start` and `end`
 * using recursive midpoint displacement with deterministic stepped-leader kinks.
 * Endpoints remain exact (`pts[0] === start`, `pts[pts.length - 1] === end`).
 */
export function computeLightningFractalPath(
  start: Vec3,
  end: Vec3,
  segs: number,
  jitterAmp: number,
  seed: number,
): Vec3[] {
  const safeSegs = Math.max(2, Math.floor(segs));
  const pow2 = 1 << Math.ceil(Math.log2(safeSegs));

  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const dz = end.z - start.z;
  const len = Math.max(0.05, Math.hypot(dx, dy, dz));
  const dirX = dx / len;
  const dirY = dy / len;
  const dirZ = dz / len;

  // Orthonormal transverse basis perpendicular to bolt axis
  const refX = Math.abs(dirY) > 0.85 ? 1 : 0;
  const refY = Math.abs(dirY) > 0.85 ? 0 : 1;
  let ax = dirY * 0 - dirZ * refY;
  let ay = dirZ * refX - dirX * 0;
  let az = dirX * refY - dirY * refX;
  const aLen = Math.max(1e-5, Math.hypot(ax, ay, az));
  ax /= aLen;
  ay /= aLen;
  az /= aLen;
  const bx = dirY * az - dirZ * ay;
  const by = dirZ * ax - dirX * az;
  const bz = dirX * ay - dirY * ax;

  const offA = new Float64Array(pow2 + 1);
  const offB = new Float64Array(pow2 + 1);

  let step = pow2;
  let amp = jitterAmp;
  let level = 0;
  while (step >= 2) {
    const half = step >> 1;
    for (let i = 0; i < pow2; i += step) {
      const mid = i + half;
      const avgA = (offA[i] + offA[i + step]) * 0.5;
      const avgB = (offB[i] + offB[i + step]) * 0.5;
      const rA = deterministicHash(seed + level * 19.3, mid * 1.7 + 3.1) * 2 - 1;
      const rB = deterministicHash(seed + level * 37.7, mid * 2.3 + 9.7) * 2 - 1;
      // Stepped-leader dogleg emphasis on upper octaves for sharp angular lightning elbows
      const kinkBias = level <= 1 ? 1.22 : 1.0;
      const env = Math.sin((mid / pow2) * Math.PI);
      offA[mid] = avgA + rA * amp * kinkBias * (0.35 + 0.65 * env);
      offB[mid] = avgB + rB * amp * kinkBias * (0.35 + 0.65 * env);
    }
    step = half;
    amp *= 0.54;
    level++;
  }

  const pts: Vec3[] = [];
  for (let i = 0; i <= safeSegs; i++) {
    const f = i / safeSegs;
    const idxFloat = f * pow2;
    const i0 = Math.min(pow2, Math.floor(idxFloat));
    const i1 = Math.min(pow2, i0 + 1);
    const frac = idxFloat - i0;
    const oA = i === 0 || i === safeSegs ? 0 : offA[i0] * (1 - frac) + offA[i1] * frac;
    const oB = i === 0 || i === safeSegs ? 0 : offB[i0] * (1 - frac) + offB[i1] * frac;
    pts.push({
      x: start.x + dx * f + ax * oA + bx * oB,
      y: start.y + dy * f + ay * oA + by * oB,
      z: start.z + dz * f + az * oA + bz * oB,
    });
  }
  return pts;
}

export interface ZeusStrikeEnvelope {
  active: boolean;
  restrikeFlash: number;
  plasmaIntensity: number;
  cloudDarkness: number;
}

/**
 * Multi-pulse atmospheric return-stroke flicker profile for Zeus's Relámpago Olímpico.
 * Produces crisp stroboscopic restrikes rather than a flat single-fade neon pulse.
 */
export function computeZeusStrikeEnvelope(age: number, duration: number): ZeusStrikeEnvelope {
  if (duration <= 0 || age < 0 || age >= duration) {
    return { active: false, restrikeFlash: 0, plasmaIntensity: 0, cloudDarkness: 0 };
  }
  const t = age / duration;
  const p1 = Math.exp(-Math.pow((t - 0.08) / 0.045, 2));
  const p2 = Math.exp(-Math.pow((t - 0.22) / 0.04, 2)) * 0.88;
  const p3 = Math.exp(-Math.pow((t - 0.38) / 0.045, 2)) * 0.72;
  const p4 = Math.exp(-Math.pow((t - 0.56) / 0.055, 2)) * 0.48;
  const restrikeFlash = Math.min(1.35, p1 + p2 + p3 + p4);
  const decay = Math.pow(1 - t, 1.3);
  const plasmaIntensity = Math.max(0, (0.28 * decay + restrikeFlash * 0.85) * (t < 0.04 ? t / 0.04 : 1));
  const cloudDarkness = Math.sin(Math.min(1, t * 1.15) * Math.PI * 0.5) * Math.pow(1 - t, 0.65);
  return { active: true, restrikeFlash, plasmaIntensity, cloudDarkness };
}

export interface ZeusChoreographyPose {
  active: boolean;
  windup: number;
  hurl: number;
  recoil: number;
  stormIntensity: number;
  levitation: number;
  elbowBend: number;
  spearExtension: number;
  capeBillow: number;
  coronaSurge: number;
}

/**
 * 3-stage Olympic god-of-thunder animation weights for Zeus's mid-air strike:
 * Windup / Levitation Coil (0..0.11s) -> Cataclysmic Javelin Hurl (0.11..0.32s) -> Storm Recoil & Follow-Through (0.32..1.35s).
 */
export function computeZeusChoreographyPhase(abilityTime: number): ZeusChoreographyPose {
  if (abilityTime <= 0 || abilityTime >= 1.35) {
    return {
      active: false,
      windup: 0,
      hurl: 0,
      recoil: 0,
      stormIntensity: 0,
      levitation: 0,
      elbowBend: 0,
      spearExtension: 0,
      capeBillow: 0,
      coronaSurge: 0,
    };
  }
  const env = computeZeusStrikeEnvelope(abilityTime, 1.35);
  if (abilityTime < 0.11) {
    const p = abilityTime / 0.11;
    const windup = Math.sin(p * Math.PI * 0.5);
    return {
      active: true,
      windup,
      hurl: 0,
      recoil: 0,
      stormIntensity: 0.45 + 0.55 * windup,
      levitation: Math.pow(windup, 0.8),
      elbowBend: windup,
      spearExtension: 0,
      capeBillow: 0.35 * windup,
      coronaSurge: 0.5 + 0.5 * windup,
    };
  }
  if (abilityTime < 0.32) {
    const p = (abilityTime - 0.11) / 0.21;
    const snap = 1 - Math.pow(1 - p, 3);
    const spearPulse = Math.sin(p * Math.PI);
    return {
      active: true,
      windup: 1 - snap,
      hurl: snap,
      recoil: 0,
      stormIntensity: 1.0 + 0.52 * spearPulse,
      levitation: 1.0 - snap * 0.35,
      elbowBend: 1.0 - snap * 1.35,
      spearExtension: spearPulse,
      capeBillow: 0.45 + 0.75 * snap,
      coronaSurge: 0.9 + 0.45 * env.restrikeFlash,
    };
  }
  const p = (abilityTime - 0.32) / 1.03;
  const decay = Math.pow(1 - p, 1.45);
  const dampedWave = Math.exp(-p * 3.8) * Math.cos(p * 11.5);
  return {
    active: true,
    windup: 0,
    hurl: Math.max(0, 1 - p * 1.75),
    recoil: decay,
    stormIntensity: Math.pow(1 - p, 1.45),
    levitation: 0.65 * decay,
    elbowBend: -0.35 * decay + dampedWave * 0.15,
    spearExtension: Math.max(0, 0.35 * (1 - p * 3.0)),
    capeBillow: (0.95 + 0.25 * Math.sin(p * 18.0)) * Math.pow(1 - p, 1.1),
    coronaSurge: Math.max(0, env.plasmaIntensity * 1.15),
  };
}




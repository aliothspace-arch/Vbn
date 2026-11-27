import * as THREE from 'three';
import type { BirdType, BlockMaterialType, PigVariant } from './types';
import type { TextureLibrary } from './textures';
import {
  buildCharacterRigForGame,
  type CharacterHeroRig,
  type EyeAnimState,
} from './characterModels';
export { groundHeightAt } from './terrainMath';
export { buildEnvironment, type EnvironmentHandle } from './environment';

export interface SlingshotRig {
  group: THREE.Group;
  leftAnchor: THREE.Vector3;
  rightAnchor: THREE.Vector3;
  pouchGroup: THREE.Group;
  leftBand: THREE.Mesh;
  rightBand: THREE.Mesh;
  updateBands: (pouchWorldPos: THREE.Vector3, lookDir: THREE.Vector3) => void;
}

export interface BirdVisual {
  group: THREE.Group;
  fuseTip?: THREE.Mesh;
  fuseLight?: THREE.PointLight;
  heroRig: CharacterHeroRig;
  eyeAnim: EyeAnimState;
  baseRigScale: number;
  baseRigOffsetY: number;
}

export {
  ArchitecturalGeometryCache,
  FortressBatchManager,
  createArchitecturalMaterials as createBlockMaterials,
  createArchitecturalBlockVisual as createDetailedBlockVisual,
  createBeveledBlockGeometry,
  enhanceBlockMaterialWithDamage,
  inferBlockRole,
  type ArchitecturalMaterialSet as BlockMaterialSet,
  type DamageUniforms,
  type DetailedBlockVisual,
} from './architecture';

const sharedGeoCache = new Map<string, THREE.BufferGeometry>();
const sharedMatCache = new Map<string, THREE.Material>();

function getCachedGeometry(
  key: string,
  factory: () => THREE.BufferGeometry,
): THREE.BufferGeometry {
  let geo = sharedGeoCache.get(key);
  if (!geo) {
    geo = factory();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    geo.userData.sharedCached = true;
    sharedGeoCache.set(key, geo);
  }
  return geo;
}

function getCachedMaterial<T extends THREE.Material>(key: string, factory: () => T): T {
  let mat = sharedMatCache.get(key) as T | undefined;
  if (!mat) {
    mat = factory();
    mat.userData.sharedCached = true;
    sharedMatCache.set(key, mat);
  }
  return mat;
}

const CRACK_GLSL_HELPERS = /* glsl */ `
float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float fracNoise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  float n000 = hash31(i);
  float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
  return mix(
    mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
    mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
    u.z
  );
}
`;

export function createFractureSurfaceMaterial(
  textures: TextureLibrary,
  materialType: BlockMaterialType,
  isSoftwareGl: boolean,
): THREE.MeshStandardMaterial {
  let mat: THREE.MeshStandardMaterial;
  if (materialType === 'glass') {
    mat = new THREE.MeshPhysicalMaterial({
      color: 0xd8eef7,
      map: textures.glass.map,
      roughnessMap: textures.glass.roughnessMap,
      normalMap: textures.glass.normalMap,
      normalScale: new THREE.Vector2(0.42, 0.42),
      roughness: 0.05,
      metalness: 0.05,
      ior: 1.52,
      reflectivity: 0.96,
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
      specularIntensity: 1.0,
      transmission: 0,
      transparent: true,
      opacity: isSoftwareGl ? 0.72 : 0.62,
      envMapIntensity: 1.85,
      side: THREE.DoubleSide,
    });
  } else if (materialType === 'wood') {
    mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.wood.map,
      roughnessMap: textures.wood.roughnessMap,
      normalMap: textures.wood.normalMap,
      normalScale: new THREE.Vector2(1.05, 1.05),
      roughness: 0.86,
      metalness: 0.0,
      envMapIntensity: 0.36,
    });
  } else if (materialType === 'metal') {
    mat = new THREE.MeshStandardMaterial({
      color: 0xb6bec8,
      map: textures.iron.map,
      roughnessMap: textures.iron.roughnessMap,
      normalMap: textures.iron.normalMap,
      normalScale: new THREE.Vector2(1.15, 1.15),
      roughness: 0.38,
      metalness: 0.88,
      envMapIntensity: 1.25,
    });
  } else {
    mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.stone.map,
      roughnessMap: textures.stone.roughnessMap,
      normalMap: textures.stone.normalMap,
      normalScale: new THREE.Vector2(1.25, 1.25),
      roughness: 0.92,
      metalness: 0.02,
      envMapIntensity: 0.34,
    });
  }

  const typeCode =
    materialType === 'wood' ? 0 : materialType === 'stone' ? 1 : materialType === 'metal' ? 3 : 2;
  mat.customProgramCacheKey = () => `fracture-inner-v5-${typeCode}`;
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aInnerFace;
        varying float vInnerFace;
        varying vec3 vFracLocalPos;
        varying vec3 vFracWorldPos;
        varying vec3 vFracVX;
        varying vec3 vFracVY;
        varying vec3 vFracVZ;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vInnerFace = aInnerFace;
        vFracLocalPos = position;
        #ifdef USE_INSTANCING
          vFracWorldPos = (modelMatrix * instanceMatrix * vec4(position, 1.0)).xyz;
          mat3 fracVM = mat3(modelViewMatrix) * mat3(instanceMatrix);
        #else
          vFracWorldPos = (modelMatrix * vec4(position, 1.0)).xyz;
          mat3 fracVM = mat3(modelViewMatrix);
        #endif
        vFracVX = normalize(fracVM[0]);
        vFracVY = normalize(fracVM[1]);
        vFracVZ = normalize(fracVM[2]);`,
      );

    const innerColorPatch =
      typeCode === 0
        ? /* glsl */ `
          float wMicro = fracNoise3(vFracLocalPos * 26.0);
          float wStreak = fracNoise3(vec3(vFracLocalPos.x * 7.5, vFracLocalPos.y * 46.0, vFracLocalPos.z * 46.0));
          float wDust = smoothstep(0.62, 0.94, fracNoise3(vFracWorldPos * 3.4 + 2.1));
          // Weathering knots & blast grime so broken timber reads weathered rather than painted
          diffuseColor.rgb *= (0.74 + wMicro * 0.28);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.32, 0.28, 0.23), wDust * 0.22);
          if (vInnerFace > 0.35) {
            float ridgeAO = mix(0.60, 1.08, clamp((vInnerFace - 0.62) * 2.7, 0.0, 1.0));
            float fiber = 0.70 + 0.42 * wStreak;
            float tipChar = smoothstep(0.62, 0.94, fracNoise3(vFracLocalPos * 12.0 + 4.3));
            vec3 heartWood = mix(vec3(0.56, 0.37, 0.19), vec3(0.38, 0.22, 0.10), wStreak);
            vec3 rawWood = heartWood * fiber * ridgeAO * (1.0 - tipChar * 0.30);
            diffuseColor.rgb = mix(diffuseColor.rgb, rawWood, clamp(vInnerFace * 0.94, 0.0, 1.0));
          }`
        : typeCode === 1
          ? /* glsl */ `
            float sCoarse = fracNoise3(vFracLocalPos * 15.0);
            float sGrit = fracNoise3(vFracLocalPos * 46.0);
            float sDust = smoothstep(0.58, 0.90, fracNoise3(vFracWorldPos * 2.8 + 5.7));
            // Pulverized mortar/stone flour & mineral aggregate across masonry rubble
            diffuseColor.rgb *= (0.80 + sCoarse * 0.28);
            diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.64, 0.61, 0.56), sDust * 0.24);
            if (vInnerFace > 0.35) {
              float ridgeAO = mix(0.58, 1.08, clamp((vInnerFace - 0.62) * 2.7, 0.0, 1.0));
              float biotite = smoothstep(0.72, 0.90, fracNoise3(vFracLocalPos * 34.0 + 8.1));
              float mica = step(0.84, sGrit) * 0.18;
              float creviceDust = smoothstep(0.76, 0.64, vInnerFace) * 0.20;
              vec3 graniteBase = mix(vec3(0.58, 0.56, 0.52), vec3(0.28, 0.27, 0.26), biotite * 0.65);
              vec3 rawGranite = graniteBase * (0.74 + sGrit * 0.38) * ridgeAO + vec3(mica + creviceDust);
              diffuseColor.rgb = mix(diffuseColor.rgb, rawGranite, clamp(vInnerFace * 0.92, 0.0, 1.0));
            }`
          : typeCode === 3
            ? /* glsl */ `
              float mWear = fracNoise3(vFracLocalPos * 26.0);
              float mRust = smoothstep(0.58, 0.88, fracNoise3(vFracWorldPos * 4.2 + 7.2));
              diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.38, 0.20, 0.11), mRust * 0.46);
              if (vInnerFace > 0.35) {
                float shear = 0.82 + mWear * 0.30;
                vec3 shearedSteel = vec3(0.82, 0.86, 0.91) * shear;
                diffuseColor.rgb = mix(diffuseColor.rgb, shearedSteel, clamp(vInnerFace * 0.94, 0.0, 1.0));
              }`
            : /* glsl */ `
              float gDust = fracNoise3(vFracLocalPos * 30.0);
              float gCraze = smoothstep(0.78, 0.92, fracNoise3(vFracLocalPos * 52.0));
              if (vInnerFace > 0.35) {
                diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.92, 0.98, 1.0), 0.78);
                diffuseColor.a = max(diffuseColor.a, 0.94);
              } else {
                diffuseColor.rgb = mix(diffuseColor.rgb * (0.90 + gDust * 0.14), vec3(0.94, 0.99, 1.0), gCraze * 0.32);
              }`;

    const innerRoughnessPatch =
      typeCode === 0
        ? `roughnessFactor = clamp(roughnessFactor + (vInnerFace > 0.35 ? 0.15 : 0.05), 0.12, 1.0);`
        : typeCode === 1
          ? `roughnessFactor = clamp(roughnessFactor + (vInnerFace > 0.35 ? 0.08 : 0.04), 0.16, 1.0);`
          : typeCode === 3
            ? `if (vInnerFace > 0.35) { roughnessFactor = clamp(roughnessFactor - 0.22, 0.14, 0.52); }`
            : `if (vInnerFace > 0.35) { roughnessFactor = clamp(roughnessFactor + 0.18, 0.04, 0.44); }`;

    const innerNormalPatch =
      typeCode === 0
        ? /* glsl */ `
          if (vInnerFace > 0.30) {
            float e = 0.022;
            vec3 sp = vec3(vFracLocalPos.x * 8.5, vFracLocalPos.y * 48.0, vFracLocalPos.z * 48.0);
            float h0 = fracNoise3(sp);
            vec3 gLocal = vec3(
              fracNoise3(sp + vec3(e, 0.0, 0.0)) - h0,
              fracNoise3(sp + vec3(0.0, e, 0.0)) - h0,
              fracNoise3(sp + vec3(0.0, 0.0, e)) - h0
            ) / e;
            vec3 gView = vFracVX * gLocal.x + vFracVY * gLocal.y + vFracVZ * gLocal.z;
            normal = normalize(normal - gView * 0.088);
          }`
        : typeCode === 1
          ? /* glsl */ `
            float e = 0.026;
            vec3 sp = vFracLocalPos * 28.0;
            float h0 = fracNoise3(sp);
            vec3 gLocal = vec3(
              fracNoise3(sp + vec3(e, 0.0, 0.0)) - h0,
              fracNoise3(sp + vec3(0.0, e, 0.0)) - h0,
              fracNoise3(sp + vec3(0.0, 0.0, e)) - h0
            ) / e;
            vec3 gView = vFracVX * gLocal.x + vFracVY * gLocal.y + vFracVZ * gLocal.z;
            float str = vInnerFace > 0.35 ? 0.145 : 0.06;
            normal = normalize(normal - gView * str);`
          : typeCode === 3
            ? /* glsl */ `
              if (vInnerFace > 0.35) {
                float e = 0.022;
                vec3 sp = vFracLocalPos * 38.0;
                float h0 = fracNoise3(sp);
                vec3 gLocal = vec3(
                  fracNoise3(sp + vec3(e, 0.0, 0.0)) - h0,
                  fracNoise3(sp + vec3(0.0, e, 0.0)) - h0,
                  fracNoise3(sp + vec3(0.0, 0.0, e)) - h0
                ) / e;
                vec3 gView = vFracVX * gLocal.x + vFracVY * gLocal.y + vFracVZ * gLocal.z;
                normal = normalize(normal - gView * 0.065);
              }`
            : '';

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying float vInnerFace;
        varying vec3 vFracLocalPos;
        varying vec3 vFracWorldPos;
        varying vec3 vFracVX;
        varying vec3 vFracVY;
        varying vec3 vFracVZ;
        ${CRACK_GLSL_HELPERS}`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        ${innerColorPatch}`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        ${innerRoughnessPatch}`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        ${innerNormalPatch}`,
      );
  };

  return mat;
}

export function createSoilClodMaterial(textures: TextureLibrary): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.dirt.map,
    roughnessMap: textures.dirt.roughnessMap,
    normalMap: textures.dirt.normalMap,
    normalScale: new THREE.Vector2(1.55, 1.55),
    roughness: 0.94,
    metalness: 0.0,
    envMapIntensity: 0.24,
  });

  mat.customProgramCacheKey = () => 'soil-clod-pbr-v3';
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aInnerFace;
        varying float vSoilInner;
        varying vec3 vSoilLocal;
        varying vec3 vSoilWorld;
        varying vec3 vSoilVX;
        varying vec3 vSoilVY;
        varying vec3 vSoilVZ;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vSoilInner = aInnerFace;
        vSoilLocal = position;
        #ifdef USE_INSTANCING
          vSoilWorld = (modelMatrix * instanceMatrix * vec4(position, 1.0)).xyz;
          mat3 soilVM = mat3(modelViewMatrix) * mat3(instanceMatrix);
        #else
          vSoilWorld = (modelMatrix * vec4(position, 1.0)).xyz;
          mat3 soilVM = mat3(modelViewMatrix);
        #endif
        vSoilVX = normalize(soilVM[0]);
        vSoilVY = normalize(soilVM[1]);
        vSoilVZ = normalize(soilVM[2]);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying float vSoilInner;
        varying vec3 vSoilLocal;
        varying vec3 vSoilWorld;
        varying vec3 vSoilVX;
        varying vec3 vSoilVY;
        varying vec3 vSoilVZ;
        ${CRACK_GLSL_HELPERS}`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        float soilCrumb = fracNoise3(vSoilLocal * 28.0);
        float soilCoarse = fracNoise3(vSoilLocal * 11.0 + vSoilWorld * 0.7);
        float soilPebble = step(0.81, fracNoise3(vSoilLocal * 44.0));
        float rootStrand = smoothstep(0.68, 0.88, fracNoise3(vec3(vSoilLocal.x * 38.0, vSoilLocal.y * 14.0, vSoilLocal.z * 38.0)));
        diffuseColor.rgb *= (0.70 + soilCrumb * 0.44);
        // Embedded angular stone grit & pebbles inside excavated subsoil
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.48, 0.45, 0.41), soilPebble * 0.44);
        // Pale torn grass-root fibers along sheared rim faces
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.56, 0.45, 0.27), rootStrand * smoothstep(0.2, 0.75, vSoilInner) * 0.36);
        // Residual Alpine turf / scorched moss crust on intact top surface (low vSoilInner)
        float turfMask = (1.0 - smoothstep(0.08, 0.42, vSoilInner)) * smoothstep(0.32, 0.76, soilCoarse);
        diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.62, 0.84, 0.34), turfMask * 0.52);
        // Stratified dark damp humus/underside vs ochre clay crust
        diffuseColor.rgb *= mix(1.06, 0.68, smoothstep(0.28, 0.92, vSoilInner));`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        {
          float e = 0.025;
          vec3 sp = vSoilLocal * 24.0;
          float h0 = fracNoise3(sp);
          vec3 gLocal = vec3(
            fracNoise3(sp + vec3(e, 0.0, 0.0)) - h0,
            fracNoise3(sp + vec3(0.0, e, 0.0)) - h0,
            fracNoise3(sp + vec3(0.0, 0.0, e)) - h0
          ) / e;
          vec3 gView = vSoilVX * gLocal.x + vSoilVY * gLocal.y + vSoilVZ * gLocal.z;
          normal = normalize(normal - gView * 0.18);
        }`,
      );
  };
  return mat;
}


function createEyeMesh(size: number, irisHex = 0x3b2210): THREE.Group {
  const eyeGroup = new THREE.Group();
  const sKey = size.toFixed(4);

  const scleraMat = getCachedMaterial(
    'eye-sclera',
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0xfbf9f2,
        roughness: 0.12,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
      }),
  );
  const limbalMat = getCachedMaterial(
    'eye-limbal',
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x160e08,
        roughness: 0.12,
        clearcoat: 1.0,
      }),
  );
  const irisMat = getCachedMaterial(
    `eye-iris-${irisHex}`,
    () =>
      new THREE.MeshPhysicalMaterial({
        color: irisHex,
        roughness: 0.08,
        clearcoat: 1.0,
        clearcoatRoughness: 0.04,
      }),
  );
  const pupilMat = getCachedMaterial(
    'eye-pupil',
    () => new THREE.MeshBasicMaterial({ color: 0x050507 }),
  );
  const glintMat = getCachedMaterial(
    'eye-glint',
    () => new THREE.MeshBasicMaterial({ color: 0xffffff }),
  );

  const sclera = new THREE.Mesh(
    getCachedGeometry(`eye-sclera-${sKey}`, () => new THREE.SphereGeometry(size, 18, 14)),
    scleraMat,
  );
  sclera.scale.set(0.85, 1.08, 0.72);
  eyeGroup.add(sclera);

  const limbal = new THREE.Mesh(
    getCachedGeometry(`eye-limbal-${sKey}`, () => new THREE.SphereGeometry(size * 0.62, 14, 12)),
    limbalMat,
  );
  limbal.position.set(size * 0.39, 0, 0);
  limbal.scale.set(0.54, 0.92, 0.92);
  eyeGroup.add(limbal);

  const iris = new THREE.Mesh(
    getCachedGeometry(`eye-iris-${sKey}`, () => new THREE.SphereGeometry(size * 0.54, 14, 12)),
    irisMat,
  );
  iris.position.set(size * 0.44, 0, 0);
  iris.scale.set(0.55, 0.9, 0.9);
  eyeGroup.add(iris);

  const pupil = new THREE.Mesh(
    getCachedGeometry(`eye-pupil-${sKey}`, () => new THREE.SphereGeometry(size * 0.33, 12, 10)),
    pupilMat,
  );
  pupil.position.set(size * 0.55, 0, 0);
  pupil.scale.set(0.5, 0.85, 0.85);
  eyeGroup.add(pupil);

  const glint = new THREE.Mesh(
    getCachedGeometry(`eye-glint-${sKey}`, () => new THREE.SphereGeometry(size * 0.13, 8, 8)),
    glintMat,
  );
  glint.position.set(size * 0.65, size * 0.24, size * 0.22);
  eyeGroup.add(glint);

  return eyeGroup;
}

export function createBirdModel(
  birdType: BirdType,
  radius: number,
  isSoftwareGl: boolean,
  shareAllMaterials = false,
): BirdVisual {
  const built = buildCharacterRigForGame(birdType, radius, isSoftwareGl, shareAllMaterials);
  return {
    group: built.group,
    heroRig: built.heroRig,
    eyeAnim: built.eyeAnim,
    baseRigScale: built.baseRigScale,
    baseRigOffsetY: built.baseRigOffsetY,
  };
}

export function createPigModel(radius: number, variant: PigVariant): THREE.Group {
  const group = new THREE.Group();
  const rKey = radius.toFixed(4);

  const skinBase = getCachedMaterial(
    'pig-skin',
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x67c43e,
        roughness: 0.36,
        metalness: 0.02,
        clearcoat: 0.42,
        clearcoatRoughness: 0.24,
      }),
  );
  const skinMat = skinBase.clone();
  skinMat.userData = {};

  const snoutBase = getCachedMaterial(
    'pig-snout',
    () =>
      new THREE.MeshPhysicalMaterial({
        color: 0x8ae05e,
        roughness: 0.3,
        metalness: 0.02,
        clearcoat: 0.48,
        clearcoatRoughness: 0.22,
      }),
  );
  const snoutMat = snoutBase.clone();
  snoutMat.userData = {};

  const nostrilMat = getCachedMaterial(
    'pig-nostril',
    () =>
      new THREE.MeshStandardMaterial({
        color: 0x1e4a12,
        roughness: 0.85,
      }),
  );

  const body = new THREE.Mesh(
    getCachedGeometry(`pig-body-${rKey}`, () => new THREE.SphereGeometry(radius, 24, 20)),
    skinMat,
  );
  body.scale.set(1.04, 0.94, 1.04);
  body.castShadow = true;
  body.receiveShadow = false;
  group.add(body);

  const snout = new THREE.Mesh(
    getCachedGeometry(
      `pig-snout-${rKey}`,
      () => new THREE.CylinderGeometry(radius * 0.36, radius * 0.42, radius * 0.28, 18),
    ),
    snoutMat,
  );
  snout.rotation.z = Math.PI * 0.5;
  snout.position.set(-radius * 0.92, -radius * 0.06, 0);
  snout.scale.set(1.0, 1.0, 1.24);
  snout.castShadow = true;
  group.add(snout);

  const nosGeo = getCachedGeometry(
    `pig-nos-${rKey}`,
    () => new THREE.SphereGeometry(radius * 0.085, 10, 8),
  );
  const nosL = new THREE.Mesh(nosGeo, nostrilMat);
  nosL.position.set(-radius * 1.05, -radius * 0.03, -radius * 0.16);
  nosL.scale.set(0.4, 1.15, 0.85);
  group.add(nosL);

  const nosR = new THREE.Mesh(nosGeo, nostrilMat);
  nosR.position.set(-radius * 1.05, -radius * 0.03, radius * 0.16);
  nosR.scale.set(0.4, 1.15, 0.85);
  group.add(nosR);

  const eyeL = createEyeMesh(radius * 0.21, 0x2b3612);
  eyeL.position.set(-radius * 0.72, radius * 0.16, -radius * 0.44);
  eyeL.rotation.y = Math.PI - 0.32;
  group.add(eyeL);

  const eyeR = createEyeMesh(radius * 0.21, 0x2b3612);
  eyeR.position.set(-radius * 0.72, radius * 0.16, radius * 0.44);
  eyeR.rotation.y = Math.PI + 0.32;
  group.add(eyeR);

  const earGeo = getCachedGeometry(
    `pig-ear-${rKey}`,
    () => new THREE.CylinderGeometry(radius * 0.18, radius * 0.14, radius * 0.14, 14),
  );
  const earL = new THREE.Mesh(earGeo, skinMat);
  earL.position.set(-radius * 0.15, radius * 0.78, -radius * 0.62);
  earL.rotation.set(-0.45, 0.2, 0.35);
  group.add(earL);

  const earR = new THREE.Mesh(earGeo, skinMat);
  earR.position.set(-radius * 0.15, radius * 0.78, radius * 0.62);
  earR.rotation.set(0.45, -0.2, 0.35);
  group.add(earR);

  const tailMesh = new THREE.Mesh(
    getCachedGeometry(`pig-tail-${rKey}`, () => {
      const tailCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(radius * 0.94, -radius * 0.1, 0),
        new THREE.Vector3(radius * 1.12, radius * 0.05, radius * 0.1),
        new THREE.Vector3(radius * 1.05, radius * 0.18, -radius * 0.06),
      ]);
      return new THREE.TubeGeometry(tailCurve, 10, radius * 0.05, 8, false);
    }),
    snoutMat,
  );
  group.add(tailMesh);

  if (variant === 'helmet') {
    const steelMat = getCachedMaterial(
      'pig-helmet-steel',
      () =>
        new THREE.MeshStandardMaterial({
          color: 0x6f7b87,
          roughness: 0.32,
          metalness: 0.86,
        }),
    );
    const dome = new THREE.Mesh(
      getCachedGeometry(
        `pig-helmet-dome-${rKey}`,
        () => new THREE.SphereGeometry(radius * 1.04, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.52),
      ),
      steelMat,
    );
    dome.position.y = radius * 0.12;
    dome.castShadow = true;
    group.add(dome);

    const rim = new THREE.Mesh(
      getCachedGeometry(
        `pig-helmet-rim-${rKey}`,
        () => new THREE.TorusGeometry(radius * 1.02, radius * 0.06, 10, 24),
      ),
      steelMat,
    );
    rim.rotation.x = Math.PI * 0.5;
    rim.position.y = radius * 0.15;
    group.add(rim);
  } else if (variant === 'king') {
    const goldMat = getCachedMaterial(
      'pig-crown-gold',
      () =>
        new THREE.MeshStandardMaterial({
          color: 0xf5bd2e,
          roughness: 0.2,
          metalness: 0.94,
        }),
    );
    const crownBand = new THREE.Mesh(
      getCachedGeometry(
        `pig-crown-band-${rKey}`,
        () => new THREE.CylinderGeometry(radius * 0.58, radius * 0.5, radius * 0.34, 18),
      ),
      goldMat,
    );
    crownBand.position.y = radius * 0.94;
    crownBand.castShadow = true;
    group.add(crownBand);

    const prongGeo = getCachedGeometry(
      `pig-crown-prong-${rKey}`,
      () => new THREE.ConeGeometry(radius * 0.12, radius * 0.28, 8),
    );
    for (let i = 0; i < 5; i++) {
      const ang = (i / 5) * Math.PI * 2;
      const prong = new THREE.Mesh(prongGeo, goldMat);
      prong.position.set(
        Math.cos(ang) * radius * 0.45,
        radius * 1.2,
        Math.sin(ang) * radius * 0.45,
      );
      group.add(prong);
    }

    const gem = new THREE.Mesh(
      getCachedGeometry(`pig-crown-gem-${rKey}`, () => new THREE.OctahedronGeometry(radius * 0.12, 0)),
      getCachedMaterial(
        'pig-crown-gem-mat',
        () =>
          new THREE.MeshPhysicalMaterial({
            color: 0xe6294b,
            roughness: 0.06,
            clearcoat: 1.0,
          }),
      ),
    );
    gem.position.set(-radius * 0.52, radius * 0.95, 0);
    group.add(gem);
  }

  return group;
}

export function createSlingshotModel(
  origin: { x: number; y: number; z: number },
  textures: TextureLibrary,
): SlingshotRig {
  const group = new THREE.Group();
  group.position.set(origin.x, 0, origin.z);

  const woodMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.slingshotWood.map,
    roughnessMap: textures.slingshotWood.roughnessMap,
    normalMap: textures.slingshotWood.normalMap,
    normalScale: new THREE.Vector2(0.46, 0.46),
    roughness: 0.82,
    metalness: 0.02,
  });

  const stoneMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.stone.map,
    roughnessMap: textures.stone.roughnessMap,
    normalMap: textures.stone.normalMap,
    normalScale: new THREE.Vector2(0.9, 0.9),
    roughness: 0.88,
  });

  const leatherMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.leather.map,
    roughnessMap: textures.leather.roughnessMap,
    normalMap: textures.leather.normalMap,
    normalScale: new THREE.Vector2(0.85, 0.85),
    roughness: 0.66,
  });

  const forgedIronMat = new THREE.MeshStandardMaterial({
    color: 0x272b32,
    roughness: 0.36,
    metalness: 0.88,
    envMapIntensity: 0.95,
  });

  const brassMat = new THREE.MeshStandardMaterial({
    color: 0xd9a84e,
    roughness: 0.24,
    metalness: 0.92,
    envMapIntensity: 1.05,
  });

  // 1. Two-tier carved stone & wrought-iron anchor plinth (grounded at y = 0)
  const plinthBase = new THREE.Mesh(new THREE.CylinderGeometry(1.25, 1.48, 0.24, 18), stoneMat);
  plinthBase.position.y = 0.12;
  plinthBase.receiveShadow = true;
  plinthBase.castShadow = true;
  group.add(plinthBase);

  const plinthCap = new THREE.Mesh(new THREE.CylinderGeometry(0.88, 1.12, 0.22, 16), stoneMat);
  plinthCap.position.y = 0.33;
  plinthCap.receiveShadow = true;
  plinthCap.castShadow = true;
  group.add(plinthCap);

  // Forged iron socket flange + 4 anchor bolts
  const baseCollar = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.54, 0.2, 16), forgedIronMat);
  baseCollar.position.y = 0.5;
  baseCollar.castShadow = true;
  group.add(baseCollar);

  const boltGeo = new THREE.CylinderGeometry(0.055, 0.055, 0.12, 6);
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + Math.PI * 0.25;
    const bolt = new THREE.Mesh(boltGeo, brassMat);
    bolt.position.set(Math.cos(a) * 0.42, 0.54, Math.sin(a) * 0.42);
    group.add(bolt);
  }

  // 2. Main carved walnut trunk
  const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.34, 1.75, 18), woodMat);
  trunk.position.y = 1.32;
  trunk.castShadow = true;
  trunk.receiveShadow = true;
  group.add(trunk);

  // Stitched leather grip wrap + brass binding rings
  const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.285, 0.305, 0.78, 18), leatherMat);
  grip.position.y = 1.15;
  grip.castShadow = true;
  group.add(grip);

  const ringGeo = new THREE.TorusGeometry(0.295, 0.028, 8, 22);
  for (const ry of [0.76, 1.54]) {
    const ring = new THREE.Mesh(ringGeo, brassMat);
    ring.rotation.x = Math.PI * 0.5;
    ring.position.y = ry;
    group.add(ring);
  }

  // Forged iron Y-junction reinforcement yoke & rivets
  const yokeBand = new THREE.Mesh(new THREE.CylinderGeometry(0.29, 0.27, 0.32, 16), forgedIronMat);
  yokeBand.position.y = 1.98;
  yokeBand.castShadow = true;
  group.add(yokeBand);

  const rivetGeo = new THREE.SphereGeometry(0.036, 8, 8);
  for (let i = 0; i < 4; i++) {
    const ang = (i / 4) * Math.PI * 2;
    const rivet = new THREE.Mesh(rivetGeo, brassMat);
    rivet.position.set(Math.cos(ang) * 0.29, 1.98, Math.sin(ang) * 0.29);
    group.add(rivet);
  }

  // 3 & 4. Left & Right curved carved Y-fork branches (TubeGeometry)
  const leftForkCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 1.95, 0),
    new THREE.Vector3(0.05, 2.45, -0.58),
    new THREE.Vector3(0.0, 3.15, -0.92),
  ]);
  const leftFork = new THREE.Mesh(new THREE.TubeGeometry(leftForkCurve, 16, 0.17, 14, false), woodMat);
  leftFork.castShadow = true;
  group.add(leftFork);

  const rightForkCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 1.95, 0),
    new THREE.Vector3(0.05, 2.45, 0.58),
    new THREE.Vector3(0.0, 3.15, 0.92),
  ]);
  const rightFork = new THREE.Mesh(
    new THREE.TubeGeometry(rightForkCurve, 16, 0.17, 14, false),
    woodMat,
  );
  rightFork.castShadow = true;
  group.add(rightFork);

  // 5 & 6. Forged iron & brass fork ferrules + leather anchor collars
  for (const zSide of [-0.92, 0.92]) {
    const cap = new THREE.Mesh(new THREE.SphereGeometry(0.185, 14, 12), woodMat);
    cap.position.set(0, 3.16, zSide);
    group.add(cap);

    const ferrule = new THREE.Mesh(new THREE.CylinderGeometry(0.195, 0.195, 0.24, 16), brassMat);
    ferrule.position.set(0, 3.04, zSide);
    ferrule.castShadow = true;
    group.add(ferrule);

    const collar = new THREE.Mesh(new THREE.TorusGeometry(0.195, 0.032, 8, 18), forgedIronMat);
    collar.rotation.x = Math.PI * 0.5;
    collar.position.set(0, 2.93, zSide);
    group.add(collar);
  }

  // 7. Worn Stitched Leather Pouch (beveled ExtrudeGeometry)
  const pouchGroup = new THREE.Group();
  const pouchShape = new THREE.Shape();
  pouchShape.moveTo(-0.28, -0.22);
  pouchShape.quadraticCurveTo(0, -0.34, 0.28, -0.22);
  pouchShape.lineTo(0.32, 0.22);
  pouchShape.quadraticCurveTo(0, 0.34, -0.32, 0.22);
  pouchShape.closePath();
  const pouchGeo = new THREE.ExtrudeGeometry(pouchShape, {
    depth: 0.12,
    bevelEnabled: true,
    bevelThickness: 0.04,
    bevelSize: 0.04,
    bevelSegments: 2,
  });
  pouchGeo.center();
  const pouchMesh = new THREE.Mesh(pouchGeo, leatherMat);
  pouchMesh.rotation.y = Math.PI * 0.5;
  pouchMesh.castShadow = false;
  pouchGroup.add(pouchMesh);
  group.add(pouchGroup);

  // 8 & 9. Tensioned tanned-leather elastic bands
  const bandMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.leather.map,
    roughnessMap: textures.leather.roughnessMap,
    roughness: 0.48,
    metalness: 0.04,
  });
  const bandGeo = new THREE.CylinderGeometry(0.068, 0.068, 1, 10);
  const leftBand = new THREE.Mesh(bandGeo, bandMat);
  leftBand.castShadow = false;
  const rightBand = new THREE.Mesh(bandGeo, bandMat);
  rightBand.castShadow = false;
  group.add(leftBand, rightBand);

  const leftAnchor = new THREE.Vector3(origin.x, 3.05, origin.z - 0.92);
  const rightAnchor = new THREE.Vector3(origin.x, 3.05, origin.z + 0.92);

  const upAxis = new THREE.Vector3(0, 1, 0);
  const tmpLocalPouch = new THREE.Vector3();
  const tmpLocalAnchor = new THREE.Vector3();
  const tmpDiff = new THREE.Vector3();
  const tmpQuat = new THREE.Quaternion();
  const tmpLookTarget = new THREE.Vector3();

  const updateBands = (pouchWorldPos: THREE.Vector3, lookDir: THREE.Vector3) => {
    tmpLocalPouch.copy(pouchWorldPos).sub(group.position);
    pouchGroup.position.copy(tmpLocalPouch);
    tmpLookTarget.copy(pouchWorldPos).add(lookDir);
    pouchGroup.lookAt(tmpLookTarget);

    const updateOne = (band: THREE.Mesh, anchorWorld: THREE.Vector3) => {
      tmpLocalAnchor.copy(anchorWorld).sub(group.position);
      tmpDiff.copy(tmpLocalPouch).sub(tmpLocalAnchor);
      const len = Math.max(0.05, tmpDiff.length());
      band.position.copy(tmpLocalAnchor).addScaledVector(tmpDiff, 0.5);
      tmpDiff.normalize();
      tmpQuat.setFromUnitVectors(upAxis, tmpDiff);
      band.quaternion.copy(tmpQuat);
      const thickness = Math.max(0.45, 1.15 - len * 0.11);
      band.scale.set(thickness, len, thickness);
    };

    updateOne(leftBand, leftAnchor);
    updateOne(rightBand, rightAnchor);
  };

  updateBands(new THREE.Vector3(origin.x, origin.y, origin.z), new THREE.Vector3(1, 0, 0));

  return {
    group,
    leftAnchor,
    rightAnchor,
    pouchGroup,
    leftBand,
    rightBand,
    updateBands,
  };
}



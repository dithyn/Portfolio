import * as THREE from 'three';
import { MeshSurfaceSampler } from 'three/examples/jsm/math/MeshSurfaceSampler.js';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

export const TOTAL_DOTS = 66_000;
const CANDIDATES = TOTAL_DOTS * 5; // 330,000
const VOXEL_SIZE = 0.022;
const SHADE_RADIUS = 0.03;
const WORLD_SCALE = 2.8;
const WORLD_Y_OFFSET = -0.68;

// Part IDs matching the bust shader:
// 0 = bust (head, cap, hair, neck, shirt, buttons), 2 = botanical embroidery & cap emblem (glint),
// 3 = octagonal sunglasses frame (glint), 4 = octagonal sunglasses lens (sage tint + glint)
const PART_BUST = 0;
const PART_ACCENT = 2;
const PART_GLASSES_FRAME = 3;
const PART_GLASSES_LENS = 4;

export interface BustPointCloud {
  geometry: THREE.BufferGeometry;
  glintMinX: number;
  glintMaxX: number;
  count: number;
}

const nextFrame = () => new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function gauss(d: number, sigma: number): number {
  const u = d / sigma;
  return Math.exp(-u * u);
}

function gauss2(dx: number, dy: number, sx: number, sy: number): number {
  const ux = dx / sx;
  const uy = dy / sy;
  return Math.exp(-(ux * ux + uy * uy));
}

function voxelKey(x: number, y: number, z: number): number {
  const ix = Math.floor(x / VOXEL_SIZE) + 512;
  const iy = Math.floor(y / VOXEL_SIZE) + 512;
  const iz = Math.floor(z / VOXEL_SIZE) + 512;
  return (ix << 20) | (iy << 10) | iz;
}

/**
 * Cap rim height as a function of azimuth theta (0 = front, +/-PI = back).
 * Tilted slightly back in front (~10 deg) so curly bangs peek beneath the brim.
 */
function capRimY(theta: number): number {
  const frontFactor = Math.cos(theta); // +1 front, -1 back
  const sideDip = Math.sin(theta) * Math.sin(theta); // +1 at ears
  return 0.455 + 0.045 * frontFactor - 0.018 * sideDip;
}

/**
 * 1. Sculpted Male Head (cranium, brow, orbital hollows, nose, cheekbones, warm smile, lean jaw).
 */
function buildMaleHeadGeometry(): THREE.BufferGeometry {
  const segU = 136; // azimuth around Y
  const segV = 96; // polar from chin (-1) to crown (+1)
  const positions: number[] = [];
  const indices: number[] = [];

  const yCenter = 0.36;

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV; // 0 = bottom (chin/underjaw), 1 = top (crown)
    const phi = -Math.PI * 0.48 + v * Math.PI * 0.96; // -86 deg to +86 deg
    const cosPhi = Math.cos(phi);
    const sinPhi = Math.sin(phi);

    for (let iu = 0; iu <= segU; iu++) {
      const u = iu / segU;
      const theta = -Math.PI + u * Math.PI * 2; // 0 = +Z front
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      // Base cranial ellipsoid (slightly narrower and longer front-to-back like a real skull)
      let rx = 0.252;
      let ry = 0.342;
      let rz = 0.295;

      // Taper lower face into lean masculine jaw & chin
      const lowerFace = smoothstep(0.42, 0.08, v);
      const frontMask = smoothstep(-0.2, 0.75, cosT);
      const sideMask = Math.abs(sinT);

      // Narrow cheeks and jawline relative to cranium
      rx *= 1 - 0.14 * lowerFace * (0.4 + 0.6 * frontMask);
      // Slight jaw corner definition (gonion) around v ~ 0.24, side-front
      const jawCorner = gauss2(Math.abs(theta) - 1.15, v - 0.24, 0.42, 0.11);
      rx += 0.016 * jawCorner;

      // Elongate back of skull (occiput) slightly at mid-upper back
      const occiput = smoothstep(0.1, -0.85, cosT) * gauss(v - 0.56, 0.28);
      rz += 0.025 * occiput;

      // Tuck under-occiput toward nape
      const napeTuck = smoothstep(-0.1, -0.9, cosT) * smoothstep(0.38, 0.14, v);
      rz -= 0.09 * napeTuck;

      let x = rx * cosPhi * sinT;
      let y = yCenter + ry * sinPhi;
      let z = rz * cosPhi * cosT;

      // Pull chin forward & crisp down at front bottom
      const chinMask = gauss2(theta, v - 0.11, 0.48, 0.085);
      z += 0.036 * chinMask;
      y -= 0.018 * chinMask;

      // Subtle under-chin shelf curving neatly into neck
      if (v < 0.11 && cosT > -0.2) {
        const under = smoothstep(0.11, 0.01, v);
        z *= 1 - 0.28 * under;
        y = Math.max(y, 0.028 + 0.03 * (1 - frontMask));
      }

      // Sculptural facial features on front half
      if (cosT > 0.1) {
        // Forehead plane flattening slightly
        const forehead = gauss2(theta, y - 0.47, 0.55, 0.085);
        z += 0.008 * forehead;

        // Masculine brow ridge (supraorbital arch)
        const browLeft = gauss2(x + 0.085, y - 0.405, 0.068, 0.022);
        const browRight = gauss2(x - 0.085, y - 0.405, 0.068, 0.022);
        const glabella = gauss2(x, y - 0.402, 0.045, 0.022);
        z += 0.016 * (browLeft + browRight) + 0.01 * glabella;

        // Orbital eye socket hollows (sit right behind the octagonal lenses)
        const eyeL = gauss2(x + 0.088, y - 0.338, 0.052, 0.034);
        const eyeR = gauss2(x - 0.088, y - 0.338, 0.052, 0.034);
        z -= 0.024 * (eyeL + eyeR);

        // High cheekbones (zygomatic prominence)
        const cheekL = gauss2(x + 0.135, y - 0.27, 0.055, 0.042);
        const cheekR = gauss2(x - 0.135, y - 0.27, 0.055, 0.042);
        z += 0.018 * (cheekL + cheekR);
        x += 0.011 * (cheekR - cheekL);

        // Lean buccal hollow beneath cheekbones
        const hollowL = gauss2(x + 0.125, y - 0.175, 0.052, 0.048);
        const hollowR = gauss2(x - 0.125, y - 0.175, 0.052, 0.048);
        z -= 0.014 * (hollowL + hollowR);
        x -= 0.007 * (hollowR - hollowL);

        // Sculpted nose: bridge -> dorsum -> defined tip -> alar wings
        const noseBridge = gauss(x, 0.024) * smoothstep(0.39, 0.33, y) * smoothstep(0.225, 0.275, y);
        const noseTip = gauss2(x, y - 0.256, 0.029, 0.024);
        const noseWingL = gauss2(x + 0.037, y - 0.246, 0.022, 0.016);
        const noseWingR = gauss2(x - 0.037, y - 0.246, 0.022, 0.016);
        const underNose = gauss2(x, y - 0.224, 0.034, 0.014);
        z += 0.038 * noseBridge + 0.048 * noseTip + 0.021 * (noseWingL + noseWingR) - 0.012 * underNose;
        y -= 0.006 * noseTip;

        // Warm smile mouth contour & subtle nasolabial smile creases (echoing his cheerful photo)
        const mouthCurveY = 0.168 + 0.014 * Math.pow(x / 0.085, 2);
        const upperLip = gauss2(x, y - (mouthCurveY + 0.013), 0.066, 0.012);
        const lowerLip = gauss2(x, y - (mouthCurveY - 0.016), 0.06, 0.013);
        const smilePart = gauss2(x, y - mouthCurveY, 0.064, 0.009);
        const smileCheekL = gauss2(x + 0.095, y - 0.205, 0.038, 0.036);
        const smileCheekR = gauss2(x - 0.095, y - 0.205, 0.038, 0.036);
        const chinDimple = gauss2(x, y - 0.118, 0.044, 0.016);
        z +=
          0.017 * upperLip +
          0.016 * lowerLip -
          0.013 * smilePart +
          0.012 * (smileCheekL + smileCheekR) -
          0.01 * chinDimple;
      }

      // Slight temple flattening above cheekbones
      const temple = gauss(v - 0.56, 0.14) * Math.pow(sideMask, 3);
      x *= 1 - 0.045 * temple;

      // Gently tuck top of skull slightly inside the baseball cap so cap dots stay completely clean
      const rim = capRimY(theta);
      if (y > rim + 0.015) {
        const insideCap = smoothstep(rim + 0.015, rim + 0.08, y);
        const shrink = 1 - 0.06 * insideCap;
        x *= shrink;
        z *= shrink;
        y = Math.min(y, 0.67);
      }

      positions.push(x, y, z);
    }
  }

  const stride = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const i00 = iv * stride + iu;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;
      indices.push(i00, i10, i11);
      indices.push(i00, i11, i01);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * 2. Sculpted Left & Right Ears (curved auricle shell with outer helix rim).
 */
function buildEarGeometry(side: -1 | 1): THREE.BufferGeometry {
  const segU = 22;
  const segV = 28;
  const positions: number[] = [];
  const indices: number[] = [];

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV; // 0 bottom lobe -> 1 top helix
    const angleV = (v - 0.5) * Math.PI;
    for (let iu = 0; iu <= segU; iu++) {
      const u = iu / segU;
      const angleU = u * Math.PI * 2; // closed tube/shell cross-section

      // Ear profile height & width
      const earH = 0.072;
      const earW = 0.032 * (0.65 + 0.35 * Math.sin(v * Math.PI)) * (1 - 0.25 * (1 - v));
      const earThick = 0.015;

      const localY = Math.sin(angleV) * earH;
      const radial = Math.cos(angleV);
      const localZ = -Math.cos(angleU) * earW * radial - 0.012 * radial;
      let localX = Math.sin(angleU) * earThick * radial;

      // Concave concha bowl on front-facing side + raised helix rim
      const isOuterFront = Math.sin(angleU) > 0;
      if (isOuterFront) {
        const edgeDist = Math.abs(Math.cos(angleU));
        const helix = smoothstep(0.55, 0.95, edgeDist) * 0.008;
        const concha = (1 - smoothstep(0.0, 0.7, edgeDist)) * -0.007;
        localX += helix + concha;
      }

      // Flare ear slightly outward toward the back (-Z)
      const flare = clamp((-localZ + 0.02) * 0.55, 0, 0.038);
      const wx = side * (0.236 + flare + localX * 0.85);
      const wy = 0.292 + localY;
      const wz = -0.026 + localZ;

      positions.push(wx, wy, wz);
    }
  }

  const stride = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const i00 = iv * stride + iu;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;
      if (side === 1) {
        indices.push(i00, i10, i11);
        indices.push(i00, i11, i01);
      } else {
        indices.push(i00, i11, i10);
        indices.push(i00, i01, i11);
      }
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * 3. Anatomical Neck & Upper Chest (visible inside the open shirt collar).
 */
function buildNeckGeometry(): THREE.BufferGeometry {
  const segU = 64;
  const segV = 40;
  const positions: number[] = [];
  const indices: number[] = [];

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV; // 0 = lower chest/collarbone (-0.34), 1 = upper neck under jaw (+0.14)
    const y = -0.34 + v * 0.48;
    const baseFlare = smoothstep(0.45, 0.0, v);

    for (let iu = 0; iu <= segU; iu++) {
      const theta = -Math.PI + (iu / segU) * Math.PI * 2;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      // Neck tapers subtly at mid-neck and flares cleanly into trapezius & clavicles
      const pinch = 1 - 0.08 * Math.sin(v * Math.PI);
      let rx = (0.132 + 0.14 * baseFlare * baseFlare) * pinch;
      let rz = (0.142 + 0.08 * baseFlare) * pinch;

      // Cervical forward lean
      const zShift = -0.025 + 0.04 * v;

      // Subtle sternocleidomastoid (SCM) muscle V-ridges & suprasternal notch
      const scmAngle = 0.26 + 0.95 * v;
      const scmL = gauss(theta + scmAngle, 0.22) * smoothstep(0.08, 0.45, v) * smoothstep(0.95, 0.5, v);
      const scmR = gauss(theta - scmAngle, 0.22) * smoothstep(0.08, 0.45, v) * smoothstep(0.95, 0.5, v);
      const adamsApple = gauss2(theta, v - 0.62, 0.28, 0.09);
      const notch = gauss2(theta, v - 0.25, 0.26, 0.09);

      const radialMod = 0.008 * (scmL + scmR) + 0.008 * adamsApple - 0.012 * notch;
      rx += radialMod;
      rz += radialMod;

      const x = rx * sinT;
      const z = zShift + rz * cosT;
      positions.push(x, y, z);
    }
  }

  const stride = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const i00 = iv * stride + iu;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;
      indices.push(i00, i10, i11);
      indices.push(i00, i11, i01);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * Helper: Evaluates the shirt torso surface point for (theta, y) so buttons & embroidery sit flush.
 */
function evalShirtSurface(theta: number, y: number): THREE.Vector3 {
  const sinT = Math.sin(theta);
  const cosT = Math.cos(theta);
  // v = 0 at y = -0.96 (bottom), v = 1 at y = -0.14 (neck/shoulder base)
  const v = clamp((y + 0.96) / 0.82, 0, 1);

  // Broad athletic-lean male shoulder silhouette tapering gently down the torso/arms
  const shoulderArch = smoothstep(1.0, 0.62, v); // 0 at neck base -> 1 across shoulders
  const shoulderDrop = Math.pow(Math.abs(sinT), 1.5);

  // Half-width flares sharply from neck (~0.17) to full shoulders (~0.74)
  let rx = 0.165 + 0.565 * Math.pow(shoulderArch, 0.55);
  // Slight taper at waist/mid-chest
  rx *= 1 - 0.04 * smoothstep(0.55, 0.0, v);

  // Front-to-back chest depth (flatter than width, contoured sternum & shoulder blades)
  let rz = 0.155 + 0.15 * Math.pow(shoulderArch, 0.52);
  if (cosT > 0) {
    // Subtle pectoral fullness & central placket strip
    const pec = gauss(Math.abs(sinT) - 0.36, 0.28) * smoothstep(0.88, 0.45, v);
    rz += 0.025 * pec;
    const placket = gauss(theta, 0.055) * smoothstep(0.84, 0.72, v);
    rz += 0.009 * placket;
  } else {
    // Upper back fullness
    const back = smoothstep(0.95, 0.45, v);
    rz += 0.022 * back;
  }

  // Natural gentle linen/cotton shirt drape folds radiating down from collar & shoulders
  const foldA = Math.sin(theta * 9.0 + y * 5.0) * 0.008 * smoothstep(0.95, 0.3, v);
  const foldB = Math.sin(theta * 15.0 - y * 8.0) * 0.004 * smoothstep(0.9, 0.2, v);
  const cloth = (foldA + foldB) * (0.4 + 0.6 * Math.abs(cosT));

  // Shoulder slope lowers y smoothly toward the outer deltoids
  const ySlope = y - 0.125 * shoulderDrop * smoothstep(0.65, 1.0, v);
  const x = (rx + cloth) * sinT;
  const z = -0.02 + (rz + cloth) * cosT;

  return new THREE.Vector3(x, ySlope, z);
}

/**
 * 4. Open-Collared Button-Up Shirt Torso (with V-neck opening at the front top).
 */
function buildShirtTorsoGeometry(): THREE.BufferGeometry {
  const segU = 112;
  const segV = 72;
  const positions: number[] = [];
  const indices: number[] = [];

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV; // 0 bottom (-0.96) -> 1 top collar line (-0.14)
    const y = -0.96 + v * 0.82;

    for (let iu = 0; iu <= segU; iu++) {
      const theta = -Math.PI + (iu / segU) * Math.PI * 2;
      const p = evalShirtSurface(theta, y);

      // Push top front edge downward into an open V-neckline revealing neck & collarbone
      if (v > 0.72) {
        const vOpen = smoothstep(0.62, 0.0, Math.abs(theta));
        const topWeight = smoothstep(0.72, 1.0, v);
        p.y -= 0.175 * vOpen * topWeight;
        p.z += 0.015 * vOpen * topWeight;
      }

      positions.push(p.x, p.y, p.z);
    }
  }

  const stride = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const i00 = iv * stride + iu;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;
      indices.push(i00, i10, i11);
      indices.push(i00, i11, i01);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * 5. Sculpted Pointed Shirt Collar (two crisp turned-down collar wings + neck stand).
 */
function buildShirtCollarGeometry(): THREE.BufferGeometry {
  const segU = 90; // around neck from front-left opening around back to front-right opening
  const segV = 22; // inner fold crease -> outer pointed collar edge
  const positions: number[] = [];
  const indices: number[] = [];

  const thetaMin = 0.24; // front opening gap (split V-collar)
  const thetaMax = Math.PI * 2 - 0.24;

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV; // 0 = neck fold crest, 1 = outer pointed edge resting over chest
    for (let iu = 0; iu <= segU; iu++) {
      const u = iu / segU;
      const theta = thetaMin + u * (thetaMax - thetaMin); // wraps from front-right, around back, to front-left
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      // Distance from front collar points (0 near front tips, 1 at back)
      const tipProx = smoothstep(1.25, 0.24, Math.min(theta, Math.PI * 2 - theta));

      // Collar stand rises around back/sides and dips gracefully toward the front V opening
      const baseY = -0.105 - 0.065 * tipProx;
      const baseRx = 0.168 + 0.015 * tipProx;
      const baseRz = 0.175 + 0.015 * tipProx;

      // Wing extends outward and downward, lengthening cleanly into sharp collar points in front!
      const wingLen = 0.088 + 0.082 * tipProx * tipProx;
      const outFlare = (0.042 + 0.048 * tipProx) * v;
      const dropY = wingLen * Math.pow(v, 1.15);

      // Slight crisp roll at the fold (v near 0..0.25)
      const roll = Math.sin(v * Math.PI) * 0.016;

      const rX = baseRx + outFlare + roll;
      const rZ = baseRz + outFlare + roll;

      const x = rX * sinT;
      const y = baseY - dropY + 0.014 * Math.sin(v * Math.PI * 0.7);
      const z = -0.018 + rZ * cosT + 0.025 * tipProx * v;

      positions.push(x, y, z);
    }
  }

  const stride = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const i00 = iv * stride + iu;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;
      // v goes downward, so swap winding for outward normals
      indices.push(i00, i11, i10);
      indices.push(i00, i01, i11);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * 6. Baseball Cap Crown (6-panel dome with seam ridges, subtle sweatband rim, and top button).
 */
function buildCapCrownGeometry(): THREE.BufferGeometry {
  const segU = 120;
  const segV = 56;
  const positions: number[] = [];
  const indices: number[] = [];

  // Crown apex center shifted slightly back so the cap sits naturally tilted back like his photo
  const apexY = 0.905;
  const apexZ = -0.032;

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV; // 0 = bottom rim, 1 = top apex button
    for (let iu = 0; iu <= segU; iu++) {
      const theta = -Math.PI + (iu / segU) * Math.PI * 2;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      const rimY = capRimY(theta);

      // Dome profile: slightly structured front panel, soft rounded crown toward top
      const domeAngle = v * Math.PI * 0.5;
      const cosD = Math.cos(domeAngle);
      const sinD = Math.sin(domeAngle);

      // Base cap radii (snug fit slightly outside the cranium)
      let rx = 0.274;
      let rz = 0.316;

      // Structured front panels stand slightly prouder/higher (classic baseball cap silhouette)
      const frontCrown = smoothstep(-0.1, 0.85, cosT);
      const domePower = 1 - 0.14 * frontCrown * Math.sin(v * Math.PI);
      const radScale = Math.pow(Math.max(0.0001, cosD), domePower);

      // 6 panel seams radiating from the top button (at theta = 0, +/-60 deg, +/-120 deg, 180 deg)
      const panelPhase = Math.abs(Math.sin(theta * 3.0));
      const seamRidge = Math.pow(1 - panelPhase, 14) * 0.0055 * smoothstep(0.0, 0.12, v) * smoothstep(1.0, 0.88, v);

      // Subtle hem bead at the very bottom rim of the cap
      const rimBead = gauss(v, 0.035) * 0.007;

      // Top crown button (squatchee) at v > 0.94
      const topButton = smoothstep(0.935, 0.965, v) * 0.015;

      // Small rear arch cutout near back center (cosT < -0.78, v < 0.16)
      const backCutout = smoothstep(-0.75, -0.96, cosT) * smoothstep(0.16, 0.0, v);
      const yLift = 0.042 * backCutout;

      const x = (rx * radScale + seamRidge + rimBead) * sinT;
      const y = rimY + yLift + (apexY - rimY) * Math.pow(sinD, 0.86) + topButton;
      const z = apexZ * v + (rz * radScale + seamRidge + rimBead) * cosT;

      positions.push(x, y, z);
    }
  }

  const stride = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const i00 = iv * stride + iu;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;
      indices.push(i00, i10, i11);
      indices.push(i00, i11, i01);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * 7. Curved Baseball Cap Brim (Bill) — closed solid shell (top, rounded leading edge, underside).
 */
function buildCapBrimGeometry(): THREE.BufferGeometry {
  const segU = 72; // across brim arc (-68 deg to +68 deg)
  const segR = 24; // radial from brow band to leading edge
  const thetaSpan = THREE.MathUtils.degToRad(67);

  const evalBrimPoint = (uNorm: number, rNorm: number, sideY: number): THREE.Vector3 => {
    // uNorm in [-1, 1]
    const theta = uNorm * thetaSpan;
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);

    // Inner attachment curve right along the cap front rim
    const innerX = 0.272 * sinT;
    const innerZ = 0.312 * cosT;
    const innerY = capRimY(theta) + 0.004;

    // Brim projects farthest at center front (~0.255 model units), tapering smoothly to 0 at temples
    const taper = Math.pow(Math.max(0, Math.cos(uNorm * Math.PI * 0.5)), 0.72);
    const proj = 0.258 * taper * rNorm;

    // Slight horizontal flare so the bill reads broad and classic
    const x = innerX + sinT * proj * 0.52;
    const z = innerZ + cosT * proj;

    // Compound baseball cap curve: gently pitched up (~6 deg) at center, curving gracefully down at sides
    const archCenterUp = 0.036 * rNorm * (1 - 1.35 * uNorm * uNorm);
    const tipDip = -0.026 * rNorm * rNorm;

    // Subtle concentric stitching grooves near the front half
    const stitch = Math.sin(rNorm * Math.PI * 10) * 0.0012 * smoothstep(0.35, 0.85, rNorm);

    // Tapered thickness (0.012 mid-brim, rounded thin at tip)
    const halfThick = 0.0065 * Math.sqrt(Math.max(0.08, 1 - rNorm * rNorm * 0.72));
    const y = innerY + archCenterUp + tipDip + sideY * (halfThick + stitch);

    return new THREE.Vector3(x, y, z);
  };

  const positions: number[] = [];
  const indices: number[] = [];
  const stride = segU + 1;

  // Top surface (sideY = +1)
  for (let ir = 0; ir <= segR; ir++) {
    const r = ir / segR;
    for (let iu = 0; iu <= segU; iu++) {
      const uNorm = (iu / segU) * 2 - 1;
      const p = evalBrimPoint(uNorm, r, 1);
      positions.push(p.x, p.y, p.z);
    }
  }
  for (let ir = 0; ir < segR; ir++) {
    for (let iu = 0; iu < segU; iu++) {
      const i00 = ir * stride + iu;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;
      indices.push(i00, i01, i11);
      indices.push(i00, i11, i10);
    }
  }

  // Bottom surface (sideY = -1)
  const botOffset = positions.length / 3;
  for (let ir = 0; ir <= segR; ir++) {
    const r = ir / segR;
    for (let iu = 0; iu <= segU; iu++) {
      const uNorm = (iu / segU) * 2 - 1;
      const p = evalBrimPoint(uNorm, r, -1);
      positions.push(p.x, p.y, p.z);
    }
  }
  for (let ir = 0; ir < segR; ir++) {
    for (let iu = 0; iu < segU; iu++) {
      const i00 = botOffset + ir * stride + iu;
      const i10 = i00 + 1;
      const i01 = i00 + stride;
      const i11 = i01 + 1;
      indices.push(i00, i10, i11);
      indices.push(i00, i11, i01);
    }
  }

  // Stitch front leading edge between top outer ring and bottom outer ring
  const topEdgeStart = segR * stride;
  const botEdgeStart = botOffset + segR * stride;
  for (let iu = 0; iu < segU; iu++) {
    const t0 = topEdgeStart + iu;
    const t1 = t0 + 1;
    const b0 = botEdgeStart + iu;
    const b1 = b0 + 1;
    indices.push(t0, b0, b1);
    indices.push(t0, b1, t1);
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * Octagonal lens polygon helper matching the geometric wire-frame sunglasses in the photo.
 * Returns normalized 2D coordinates (u, v) in [-1, 1] for an 8-vertex bevelled octagon.
 */
const OCTAGON_VERTS: ReadonlyArray<[number, number]> = [
  [-0.56, 1.0], // top-left flat brow
  [0.56, 1.0], // top-right flat brow
  [1.0, 0.42], // upper-right chamfer
  [0.94, -0.34], // lower-right taper
  [0.44, -1.0], // bottom-right chamfer
  [-0.44, -1.0], // bottom-left chamfer
  [-0.94, -0.34], // lower-left taper
  [-1.0, 0.42], // upper-left chamfer
];

function pointInOctagon(u: number, v: number): boolean {
  let inside = false;
  for (let i = 0, j = OCTAGON_VERTS.length - 1; i < OCTAGON_VERTS.length; j = i++) {
    const [xi, yi] = OCTAGON_VERTS[i];
    const [xj, yj] = OCTAGON_VERTS[j];
    const intersect = yi > v !== yj > v && u < ((xj - xi) * (v - yi)) / (yj - yi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/**
 * Build the complete 66,000-dot point cloud of Adithyan T P's bust (male head, baseball cap,
 * curly hair tufts, octagonal sunglasses, open-collared shirt with buttons & chest flowers).
 */
export async function buildMaleBustPointCloud(
  onProgress: (ratio: number) => void,
): Promise<BustPointCloud> {
  onProgress(0.06);
  await nextFrame();

  // Step 1: Construct and merge the high-resolution sculptural meshes
  const parts: THREE.BufferGeometry[] = [
    buildMaleHeadGeometry(),
    buildEarGeometry(-1),
    buildEarGeometry(1),
    buildNeckGeometry(),
    buildShirtTorsoGeometry(),
    buildShirtCollarGeometry(),
    buildCapCrownGeometry(),
    buildCapBrimGeometry(),
  ];

  // Convert all to non-indexed with clean normals before merging
  const nonIndexedParts = parts.map((g) => {
    const ni = g.index ? g.toNonIndexed() : g;
    if (!ni.attributes.normal) ni.computeVertexNormals();
    g.dispose();
    return ni;
  });

  const mergedGeometry = mergeGeometries(nonIndexedParts, false);
  for (const g of nonIndexedParts) g.dispose();
  if (!mergedGeometry) {
    throw new Error('Failed to merge bust geometry');
  }

  onProgress(0.2);
  await nextFrame();

  // Step 2: Sample 330,000 surface candidates + build face height map for sunglasses fit
  const samplingMesh = new THREE.Mesh(mergedGeometry);
  const sampler = new MeshSurfaceSampler(samplingMesh).build();

  const candPos = new Float32Array(CANDIDATES * 3);
  const candNorm = new Float32Array(CANDIDATES * 3);

  const HM_MIN_X = -0.32;
  const HM_MAX_X = 0.32;
  const HM_MIN_Y = 0.2;
  const HM_MAX_Y = 0.46;
  const HM_STEP = 0.01;
  const HM_NX = Math.floor((HM_MAX_X - HM_MIN_X) / HM_STEP) + 1;
  const HM_NY = Math.floor((HM_MAX_Y - HM_MIN_Y) / HM_STEP) + 1;
  const heightMap = new Float32Array(HM_NX * HM_NY);
  heightMap.fill(-Infinity);

  const tmpPos = new THREE.Vector3();
  const tmpNorm = new THREE.Vector3();

  const SAMPLE_CHUNKS = 5;
  const chunkSize = CANDIDATES / SAMPLE_CHUNKS;

  for (let chunk = 0; chunk < SAMPLE_CHUNKS; chunk++) {
    const start = chunk * chunkSize;
    const end = start + chunkSize;
    for (let i = start; i < end; i++) {
      sampler.sample(tmpPos, tmpNorm);
      tmpNorm.normalize();
      const i3 = i * 3;
      const x = tmpPos.x;
      const y = tmpPos.y;
      const z = tmpPos.z;
      candPos[i3] = x;
      candPos[i3 + 1] = y;
      candPos[i3 + 2] = z;
      candNorm[i3] = tmpNorm.x;
      candNorm[i3 + 1] = tmpNorm.y;
      candNorm[i3 + 2] = tmpNorm.z;

      if (
        tmpNorm.z >= 0.2 &&
        x >= HM_MIN_X &&
        x <= HM_MAX_X &&
        y >= HM_MIN_Y &&
        y <= HM_MAX_Y
      ) {
        const ix = Math.floor((x - HM_MIN_X) / HM_STEP);
        const iy = Math.floor((y - HM_MIN_Y) / HM_STEP);
        if (ix >= 0 && ix < HM_NX && iy >= 0 && iy < HM_NY) {
          const cell = iy * HM_NX + ix;
          if (z > heightMap[cell]) {
            heightMap[cell] = z;
          }
        }
      }
    }
    onProgress(0.2 + ((chunk + 1) / SAMPLE_CHUNKS) * 0.28);
    await nextFrame();
  }

  mergedGeometry.dispose();

  const faceHeight = (x: number, y: number): number => {
    const cx = Math.floor((x - HM_MIN_X) / HM_STEP);
    const cy = Math.floor((y - HM_MIN_Y) / HM_STEP);
    let maxZ = -Infinity;
    for (let dy = -1; dy <= 1; dy++) {
      const iy = cy + dy;
      if (iy < 0 || iy >= HM_NY) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const ix = cx + dx;
        if (ix < 0 || ix >= HM_NX) continue;
        const val = heightMap[iy * HM_NX + ix];
        if (val > maxZ) maxZ = val;
      }
    }
    return maxZ;
  };

  // Allocate final arrays for exactly 66,000 dots
  const finalPos = new Float32Array(TOTAL_DOTS * 3);
  const finalNorm = new Float32Array(TOTAL_DOTS * 3);
  const finalPart = new Float32Array(TOTAL_DOTS);
  const finalRand = new Float32Array(TOTAL_DOTS);
  let writeIdx = 0;

  const pushDot = (
    x: number,
    y: number,
    z: number,
    nx: number,
    ny: number,
    nz: number,
    part: number,
  ) => {
    if (writeIdx >= TOTAL_DOTS) return;
    const len = Math.hypot(nx, ny, nz) || 1;
    const i3 = writeIdx * 3;
    finalPos[i3] = x;
    finalPos[i3 + 1] = y;
    finalPos[i3 + 2] = z;
    finalNorm[i3] = nx / len;
    finalNorm[i3 + 1] = ny / len;
    finalNorm[i3 + 2] = nz / len;
    finalPart[writeIdx] = part;
    writeIdx++;
  };

  // Step 3: Fit & generate geometric octagonal wire-frame sunglasses (parts 3 and 4)
  let bridgeMax = -Infinity;
  for (let x = -0.04; x <= 0.0401; x += 0.01) {
    for (let y = 0.31; y <= 0.365; y += 0.01) {
      const h = faceHeight(x, y);
      if (h > bridgeMax) bridgeMax = h;
    }
  }
  const glassFront = (Number.isFinite(bridgeMax) ? bridgeMax : 0.285) + 0.022;
  const glassWrap = 1.85;
  const glassZ = (x: number) => glassFront - glassWrap * x * x;

  const lensCenterX = 0.098;
  const lensCenterY = 0.328;
  const lensRx = 0.08;
  const lensRy = 0.056;

  // Frame rims for both octagonal lenses (part 3): 620 dots per lens = 1,240 dots
  for (const side of [-1, 1]) {
    const cx = side * lensCenterX;
    for (let i = 0; i < 620; i++) {
      const edgeIdx = Math.floor(Math.random() * OCTAGON_VERTS.length);
      const [u0, v0] = OCTAGON_VERTS[edgeIdx];
      const [u1, v1] = OCTAGON_VERTS[(edgeIdx + 1) % OCTAGON_VERTS.length];
      const t = Math.random();
      const u = u0 + (u1 - u0) * t;
      const v = v0 + (v1 - v0) * t;
      const isTopEdge = edgeIdx === 0;
      const jitter = isTopEdge ? 0.004 : 0.0028;
      const x = cx + u * lensRx + (Math.random() - 0.5) * jitter;
      const y = lensCenterY + v * lensRy + (Math.random() - 0.5) * jitter;
      const z = glassZ(x) + (isTopEdge ? 0.004 : 0.0025) + (Math.random() - 0.5) * 0.002;
      pushDot(x, y, z, 2 * glassWrap * x, 0, 1, PART_GLASSES_FRAME);
    }
  }

  // Nose bridge connecting the two octagonal lenses (part 3): 110 dots
  for (let i = 0; i < 110; i++) {
    const u = Math.random() * 2 - 1; // -1..1
    const x = u * 0.028;
    const arch = Math.cos(u * Math.PI * 0.5) * 0.008;
    const y = lensCenterY + 0.026 + arch + (Math.random() - 0.5) * 0.0025;
    const z = glassZ(x) + 0.004 + (Math.random() - 0.5) * 0.002;
    pushDot(x, y, z, 2 * glassWrap * x, 0.1, 1, PART_GLASSES_FRAME);
  }

  // Octagonal tinted lenses (part 4): 780 dots per lens = 1,560 dots
  for (const side of [-1, 1]) {
    const cx = side * lensCenterX;
    let added = 0;
    let guard = 0;
    while (added < 780 && guard < 12000) {
      guard++;
      const u = Math.random() * 2 - 1;
      const v = Math.random() * 2 - 1;
      if (pointInOctagon(u * 1.03, v * 1.03)) {
        const x = cx + u * lensRx;
        const y = lensCenterY + v * lensRy;
        const z = glassZ(x) + (Math.random() - 0.5) * 0.002;
        pushDot(x, y, z, 2 * glassWrap * x, 0, 1, PART_GLASSES_LENS);
        added++;
      }
    }
  }

  // Slim temple arms running back over the ears (part 3): 95 dots per side = 190 dots
  for (const side of [-1, 1]) {
    const x0 = side * (lensCenterX + lensRx);
    const y0 = lensCenterY + 0.022;
    const z0 = glassZ(x0);
    for (let i = 0; i < 95; i++) {
      const t = Math.random();
      const x = x0 + side * (0.048 * Math.pow(t, 0.6)) + (Math.random() - 0.5) * 0.003;
      const earHook = t > 0.82 ? -0.022 * Math.pow((t - 0.82) / 0.18, 1.5) : 0;
      const y = y0 + 0.006 * t + earHook + (Math.random() - 0.5) * 0.003;
      const z = z0 - t * 0.255 + (Math.random() - 0.5) * 0.003;
      pushDot(x, y, z, side * 0.9, 0.1, 0.35, PART_GLASSES_FRAME);
    }
  }

  // Step 4: Curly dark hair tufts peeking from beneath the cap brim & behind the ears (part 0)
  // Front-left & center wavy bangs tucked just below the cap front brim (signature look from photo)
  const bangStrands = 22;
  for (let s = 0; s < bangStrands; s++) {
    const frac = s / (bangStrands - 1);
    const baseTheta = -0.82 + frac * 1.38; // heavier tuft toward viewer's left (-X), just like photo
    const strandDots = 55;
    const curlFreq = 2.5 + Math.random() * 1.8;
    const curlPhase = Math.random() * Math.PI * 2;
    const strandLen = 0.055 + Math.random() * 0.048;

    for (let k = 0; k < strandDots; k++) {
      const t = k / (strandDots - 1);
      const theta = baseTheta + Math.sin(t * Math.PI * curlFreq + curlPhase) * 0.07;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);
      const rim = capRimY(theta);
      const y = rim - t * strandLen + (Math.random() - 0.5) * 0.006;
      const puff = 0.018 * Math.sin(t * Math.PI) + 0.008;
      const rX = 0.258 + puff + Math.cos(t * Math.PI * curlFreq + curlPhase) * 0.008;
      const rZ = 0.285 + puff;
      const x = rX * sinT + (Math.random() - 0.5) * 0.005;
      const z = rZ * cosT + (Math.random() - 0.5) * 0.005;
      pushDot(x, y, z, sinT, -0.25, cosT, PART_BUST);
    }
  }

  // Side/nape curly tufts peeking around the ears and back of the cap
  for (const side of [-1, 1]) {
    for (let s = 0; s < 14; s++) {
      const frac = s / 13;
      const baseTheta = side * (1.35 + frac * 1.45);
      const curlPhase = Math.random() * Math.PI * 2;
      const strandLen = 0.08 + Math.random() * 0.075;
      for (let k = 0; k < 42; k++) {
        const t = k / 41;
        const theta = baseTheta + Math.sin(t * 7.0 + curlPhase) * 0.07;
        const sinT = Math.sin(theta);
        const cosT = Math.cos(theta);
        const rim = capRimY(theta);
        const y = rim - 0.015 - t * strandLen + (Math.random() - 0.5) * 0.007;
        const outCurl = 0.026 * Math.sin(t * Math.PI) + 0.012 * t;
        const x = (0.252 + outCurl) * sinT + (Math.random() - 0.5) * 0.006;
        const z = (0.285 + outCurl) * cosT + (Math.random() - 0.5) * 0.006;
        pushDot(x, y, z, sinT, -0.15, cosT, PART_BUST);
      }
    }
  }

  // Step 5: Small cap emblem on front-right panel (part 2 — catches sage glint!)
  for (let i = 0; i < 160; i++) {
    const branch = i % 2 === 0 ? 1 : -1;
    const t = Math.random() * 2 - 1; // -1..1
    const theta = 0.24 + t * 0.14;
    const yOff = branch * (0.014 - 0.01 * t * t);
    const y = 0.655 + yOff + (Math.random() - 0.5) * 0.003;
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);
    // Approximate cap crown radius at y ~ 0.655
    const vCap = clamp((y - capRimY(theta)) / (0.905 - capRimY(theta)), 0, 1);
    const radScale = Math.pow(Math.cos(vCap * Math.PI * 0.5), 0.88);
    const x = 0.278 * radScale * sinT;
    const z = -0.032 * vCap + 0.322 * radScale * cosT;
    pushDot(x, y, z, sinT, 0.38, cosT, PART_ACCENT);
  }

  // Step 6: Shirt buttons down center placket (5 crisp round buttons, part 0)
  const buttonYs = [-0.305, -0.43, -0.555, -0.68, -0.805];
  for (const by of buttonYs) {
    const center = evalShirtSurface(0, by);
    for (let i = 0; i < 42; i++) {
      const r = Math.sqrt(Math.random()) * 0.013;
      const a = Math.random() * Math.PI * 2;
      const x = center.x + Math.cos(a) * r;
      const y = center.y + Math.sin(a) * r;
      const z = center.z + 0.008 + (1 - r / 0.013) * 0.004;
      pushDot(x, y, z, Math.cos(a) * 0.25, Math.sin(a) * 0.25, 1, PART_BUST);
    }
  }

  // Step 7: Embroidered botanical chrysanthemum blossoms on left & right chest (part 2 — catches sage glint!)
  for (const side of [-1, 1]) {
    const flowerTheta = side * 0.38;
    const flowerY = -0.43;

    // 24 radiating delicate petals per chrysanthemum blossom
    const petals = 24;
    for (let p = 0; p < petals; p++) {
      const ang = (p / petals) * Math.PI * 2 + (Math.random() - 0.5) * 0.08;
      const len = 0.052 + (p % 2 === 0 ? 0.014 : 0) + Math.random() * 0.008;
      for (let k = 0; k < 22; k++) {
        const t = k / 21;
        const dist = 0.012 + t * len;
        const spread = (Math.random() - 0.5) * 0.005 * (1 - t * 0.6);
        const dx = Math.cos(ang) * dist - Math.sin(ang) * spread;
        const dy = Math.sin(ang) * dist + Math.cos(ang) * spread;
        const th = flowerTheta + dx * 1.45;
        const y = flowerY + dy;
        const surf = evalShirtSurface(th, y);
        const nx = Math.sin(th);
        const nz = Math.cos(th);
        pushDot(surf.x + nx * 0.007, surf.y, surf.z + nz * 0.007, nx, 0.08, nz, PART_ACCENT);
      }
    }

    // Center disc of the blossom
    for (let i = 0; i < 55; i++) {
      const r = Math.sqrt(Math.random()) * 0.016;
      const a = Math.random() * Math.PI * 2;
      const th = flowerTheta + Math.cos(a) * r * 1.45;
      const y = flowerY + Math.sin(a) * r;
      const surf = evalShirtSurface(th, y);
      const nx = Math.sin(th);
      const nz = Math.cos(th);
      pushDot(surf.x + nx * 0.008, surf.y, surf.z + nz * 0.008, nx, 0.08, nz, PART_ACCENT);
    }

    // Curved stem & 4 slender leaves descending from each blossom
    for (let i = 0; i < 110; i++) {
      const t = i / 109;
      const dy = -0.048 - t * 0.145;
      const dx = Math.sin(t * Math.PI * 1.4) * 0.012 * side;
      const th = flowerTheta + dx * 1.45;
      const y = flowerY + dy;
      const surf = evalShirtSurface(th, y);
      const nx = Math.sin(th);
      const nz = Math.cos(th);
      pushDot(surf.x + nx * 0.006, surf.y, surf.z + nz * 0.006, nx, 0, nz, PART_ACCENT);
    }

    for (let l = 0; l < 4; l++) {
      const leafSide = l % 2 === 0 ? 1 : -1;
      const baseDy = -0.075 - l * 0.028;
      for (let k = 0; k < 34; k++) {
        const u = Math.random();
        const width = Math.sin(u * Math.PI) * 0.012;
        const wOff = (Math.random() * 2 - 1) * width;
        const dx = leafSide * (0.006 + u * 0.046);
        const dy = baseDy + u * 0.014 + wOff;
        const th = flowerTheta + dx * 1.45;
        const y = flowerY + dy;
        const surf = evalShirtSurface(th, y);
        const nx = Math.sin(th);
        const nz = Math.cos(th);
        pushDot(surf.x + nx * 0.006, surf.y, surf.z + nz * 0.006, nx, 0.05, nz, PART_ACCENT);
      }
    }
  }

  onProgress(0.6);
  await nextFrame();

  // Step 8: Voxel-thin the 330,000 bust candidates to fill the exact remainder to 66,000 dots
  const bustNeeded = TOTAL_DOTS - writeIdx;
  const voxelCounts = new Map<number, number>();
  const candKeys = new Int32Array(CANDIDATES);
  let maxVoxelCount = 0;

  for (let i = 0; i < CANDIDATES; i++) {
    const i3 = i * 3;
    const key = voxelKey(candPos[i3], candPos[i3 + 1], candPos[i3 + 2]);
    candKeys[i] = key;
    const c = (voxelCounts.get(key) ?? 0) + 1;
    voxelCounts.set(key, c);
    if (c > maxVoxelCount) maxVoxelCount = c;
  }

  const targetPool = Math.ceil(1.8 * bustNeeded);
  const countValues = Array.from(voxelCounts.values());

  let lo = 1;
  let hi = Math.max(1, maxVoxelCount);
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    let sum = 0;
    for (let i = 0; i < countValues.length; i++) {
      const c = countValues[i];
      sum += c < mid ? c : mid;
    }
    if (sum >= targetPool) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  const cap = lo;

  const voxelUsed = new Map<number, number>();
  const keptPool: number[] = [];
  for (let i = 0; i < CANDIDATES; i++) {
    const key = candKeys[i];
    const used = voxelUsed.get(key) ?? 0;
    if (used < cap) {
      voxelUsed.set(key, used + 1);
      keptPool.push(i);
    }
  }

  for (let i = keptPool.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    const tmp = keptPool[i];
    keptPool[i] = keptPool[j];
    keptPool[j] = tmp;
  }

  const takeBust = Math.min(bustNeeded, keptPool.length);
  for (let i = 0; i < takeBust; i++) {
    const c3 = keptPool[i] * 3;
    const w3 = writeIdx * 3;
    finalPos[w3] = candPos[c3];
    finalPos[w3 + 1] = candPos[c3 + 1];
    finalPos[w3 + 2] = candPos[c3 + 2];
    finalNorm[w3] = candNorm[c3];
    finalNorm[w3 + 1] = candNorm[c3 + 1];
    finalNorm[w3 + 2] = candNorm[c3 + 2];
    finalPart[writeIdx] = PART_BUST;
    writeIdx++;
  }

  let fallbackIdx = 0;
  while (writeIdx < TOTAL_DOTS && fallbackIdx < CANDIDATES) {
    const c3 = fallbackIdx++ * 3;
    const w3 = writeIdx * 3;
    finalPos[w3] = candPos[c3];
    finalPos[w3 + 1] = candPos[c3 + 1];
    finalPos[w3 + 2] = candPos[c3 + 2];
    finalNorm[w3] = candNorm[c3];
    finalNorm[w3 + 1] = candNorm[c3 + 1];
    finalNorm[w3 + 2] = candNorm[c3 + 2];
    finalPart[writeIdx] = PART_BUST;
    writeIdx++;
  }

  onProgress(0.75);
  await nextFrame();

  // Step 9: Compute depth values (aShade: ridge & thin) using first half of candidates in R = 0.03 grid
  const halfCand = CANDIDATES >> 1;
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < halfCand; i++) {
    const i3 = i * 3;
    const x = candPos[i3];
    const y = candPos[i3 + 1];
    const z = candPos[i3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  minX -= SHADE_RADIUS;
  minY -= SHADE_RADIUS;
  minZ -= SHADE_RADIUS;
  const gNx = Math.ceil((maxX - minX + SHADE_RADIUS) / SHADE_RADIUS) + 1;
  const gNy = Math.ceil((maxY - minY + SHADE_RADIUS) / SHADE_RADIUS) + 1;
  const gNz = Math.ceil((maxZ - minZ + SHADE_RADIUS) / SHADE_RADIUS) + 1;
  const gStrideY = gNx;
  const gStrideZ = gNx * gNy;

  const head = new Int32Array(gNx * gNy * gNz);
  head.fill(-1);
  const next = new Int32Array(halfCand);
  const invR = 1 / SHADE_RADIUS;

  for (let i = 0; i < halfCand; i++) {
    const i3 = i * 3;
    const gx = Math.floor((candPos[i3] - minX) * invR);
    const gy = Math.floor((candPos[i3 + 1] - minY) * invR);
    const gz = Math.floor((candPos[i3 + 2] - minZ) * invR);
    const cell = gx + gy * gStrideY + gz * gStrideZ;
    next[i] = head[cell];
    head[cell] = i;
  }

  const rawRidge = new Float32Array(TOTAL_DOTS);
  const absRidge = new Float32Array(TOTAL_DOTS);
  const neighborCounts = new Float32Array(TOTAL_DOTS);
  const r2Max = SHADE_RADIUS * SHADE_RADIUS;

  const SHADE_CHUNKS = 4;
  const shadeChunk = TOTAL_DOTS / SHADE_CHUNKS;

  for (let chunk = 0; chunk < SHADE_CHUNKS; chunk++) {
    const start = chunk * shadeChunk;
    const end = start + shadeChunk;

    for (let i = start; i < end; i++) {
      const i3 = i * 3;
      const px = finalPos[i3];
      const py = finalPos[i3 + 1];
      const pz = finalPos[i3 + 2];

      const gx0 = Math.floor((px - minX) * invR);
      const gy0 = Math.floor((py - minY) * invR);
      const gz0 = Math.floor((pz - minZ) * invR);

      let sumDx = 0;
      let sumDy = 0;
      let sumDz = 0;
      let count = 0;

      for (let dz = -1; dz <= 1; dz++) {
        const gz = gz0 + dz;
        if (gz < 0 || gz >= gNz) continue;
        const zOff = gz * gStrideZ;
        for (let dy = -1; dy <= 1; dy++) {
          const gy = gy0 + dy;
          if (gy < 0 || gy >= gNy) continue;
          const yzOff = zOff + gy * gStrideY;
          for (let dx = -1; dx <= 1; dx++) {
            const gx = gx0 + dx;
            if (gx < 0 || gx >= gNx) continue;
            let idx = head[yzOff + gx];
            while (idx !== -1) {
              const c3 = idx * 3;
              const ox = candPos[c3] - px;
              const oy = candPos[c3 + 1] - py;
              const oz = candPos[c3 + 2] - pz;
              if (ox * ox + oy * oy + oz * oz <= r2Max) {
                sumDx += ox;
                sumDy += oy;
                sumDz += oz;
                count++;
              }
              idx = next[idx];
            }
          }
        }
      }

      neighborCounts[i] = count;
      if (count > 0) {
        const invC = 1 / count;
        const dot =
          sumDx * invC * finalNorm[i3] +
          sumDy * invC * finalNorm[i3 + 1] +
          sumDz * invC * finalNorm[i3 + 2];
        const r = -dot * invR;
        rawRidge[i] = r;
        absRidge[i] = Math.abs(r);
      } else {
        rawRidge[i] = 0;
        absRidge[i] = 0;
      }
    }

    onProgress(0.75 + ((chunk + 1) / SHADE_CHUNKS) * 0.23);
    await nextFrame();
  }

  absRidge.sort();
  const p90 = absRidge[Math.floor(0.9 * (TOTAL_DOTS - 1))] || 1;

  const sortedCounts = Float32Array.from(neighborCounts);
  sortedCounts.sort();
  const medianCount = sortedCounts[Math.floor(0.5 * (TOTAL_DOTS - 1))] || 1;
  const thinDenom = 0.55 * medianCount;

  const finalShade = new Float32Array(TOTAL_DOTS * 2);
  let glintMinX = Infinity;
  let glintMaxX = -Infinity;

  for (let i = 0; i < TOTAL_DOTS; i++) {
    const ridge = clamp(rawRidge[i] / p90, -1, 1);
    const thin = clamp(1 - neighborCounts[i] / thinDenom, 0, 1);
    finalShade[i * 2] = ridge;
    finalShade[i * 2 + 1] = thin;
    finalRand[i] = Math.random();

    const i3 = i * 3;
    const wx = finalPos[i3] * WORLD_SCALE;
    const wy = finalPos[i3 + 1] * WORLD_SCALE + WORLD_Y_OFFSET;
    const wz = finalPos[i3 + 2] * WORLD_SCALE;
    finalPos[i3] = wx;
    finalPos[i3 + 1] = wy;
    finalPos[i3 + 2] = wz;

    if (finalPart[i] >= 1.5) {
      if (wx < glintMinX) glintMinX = wx;
      if (wx > glintMaxX) glintMaxX = wx;
    }
  }

  if (!Number.isFinite(glintMinX) || !Number.isFinite(glintMaxX)) {
    glintMinX = -0.8;
    glintMaxX = 0.8;
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(finalPos, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(finalNorm, 3));
  geometry.setAttribute('aRand', new THREE.BufferAttribute(finalRand, 1));
  geometry.setAttribute('aPart', new THREE.BufferAttribute(finalPart, 1));
  geometry.setAttribute('aShade', new THREE.BufferAttribute(finalShade, 2));

  return {
    geometry,
    glintMinX,
    glintMaxX,
    count: TOTAL_DOTS,
  };
}

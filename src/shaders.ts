export const BUST_VERTEX_SHADER = /* glsl */ `
  attribute float aRand;
  attribute float aPart;
  attribute vec2 aShade;

  uniform float uTime;
  uniform float uAssemble;
  uniform float uSize;
  uniform float uGlint;
  uniform float uShine;
  uniform vec2 uHead;
  uniform vec3 uLight;
  uniform vec3 uRingCenter;
  uniform float uRingRadius;

  varying float vBright;
  varying float vAlpha;
  varying float vShine;
  varying float vGlint;
  varying float vPart;

  mat3 rotY(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat3(
      c, 0.0, -s,
      0.0, 1.0, 0.0,
      s, 0.0, c
    );
  }

  mat3 rotX(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat3(
      1.0, 0.0, 0.0,
      0.0, c, s,
      0.0, -s, c
    );
  }

  void main() {
    // 1. Head turn about pivot (0, -1, 0)
    float head = smoothstep(-1.3, -0.6, position.y);
    vec3 pivot = vec3(0.0, -1.0, 0.0);
    mat3 rot = rotY(uHead.x * (0.25 + 0.75 * head)) * rotX(uHead.y * head);
    vec3 turned = rot * (position - pivot) + pivot;
    vec3 n = normalize(rot * normal);

    // 2. Breathing
    vec3 home = turned + n * (sin(uTime * 1.4 + aRand * 60.0) * 0.006);

    // 3. Entrance from loader ring
    float r2 = fract(sin(aRand * 91.7) * 43758.5453);
    float t = clamp((uAssemble - aRand * 0.45) / 0.55, 0.0, 1.0);
    float e = t < 0.5
      ? 4.0 * t * t * t
      : 1.0 - pow(-2.0 * t + 2.0, 3.0) * 0.5;

    float ang = aRand * 6.28318530718;
    float ringR = uRingRadius * (1.0 + (r2 - 0.5) * 0.06);
    vec3 start = uRingCenter + vec3(sin(ang) * ringR, cos(ang) * ringR, 0.0);

    vec3 arc = vec3(
      sin(aRand * 40.0 + uTime * 0.3),
      cos(aRand * 31.0),
      0.9 + r2 * 1.4
    ) * sin(e * 3.14159265359) * 0.45;

    vec3 pos = mix(start, home, e) + arc;

    // 4. Light terms
    vec3 toLight = uLight - pos;
    float distSq = dot(toLight, toLight);
    float lit = max(dot(n, normalize(toLight)), 0.0) / (1.0 + distSq * 0.32);
    float key = max(dot(n, normalize(vec3(-0.5, 0.6, 0.7))), 0.0);
    float facing = normalize(normalMatrix * n).z;
    float rim = pow(1.0 - abs(facing), 3.0);

    // 5. Brightness
    float b = 0.3 + key * 0.22 + lit * 1.5 + rim * 0.14;
    b *= mix(0.55, 1.0, smoothstep(-0.3, 0.25, facing));

    // 6. Depth (ridge & thin)
    float ridge = aShade.x;
    float thin = aShade.y;
    b *= ridge > 0.0 ? (1.0 + ridge * 0.7) : (1.0 + ridge * 0.5);
    b += thin * (0.26 + key * 0.3);

    // 7. Parts
    if (aPart > 1.5 && aPart < 2.5) {
      b *= 0.9;
    }
    if (aPart > 2.5) {
      b *= 0.78;
    }
    if (aPart > 3.5) {
      b *= 0.7;
    }
    b *= 0.7 + r2 * 0.5;

    // 8. Glint (leaf and visor dots, measured on home x)
    float glint = aPart > 1.5 ? smoothstep(0.09, 0.0, abs(position.x - uGlint)) : 0.0;
    b += glint * 1.2;

    // 9. Shine (diagonal sweep on turned home position)
    float band = turned.y - turned.x * 0.5 - uShine;
    float shine = exp(-band * band * 4.0);
    b += shine * 1.3;

    // 10. Alpha & varyings
    vBright = b;
    vAlpha = mix(0.75, 1.0, e);
    vShine = shine;
    vGlint = glint;
    vPart = aPart;

    // 11. Size & projection
    vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    gl_PointSize = uSize * (0.45 + r2 * r2 * 1.3) * (1.0 + shine * 0.6) / -mvPosition.z;
  }
`;

export const BUST_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uInk;
  uniform vec3 uBlue;
  uniform vec3 uCream;

  varying float vBright;
  varying float vAlpha;
  varying float vShine;
  varying float vGlint;
  varying float vPart;

  void main() {
    vec2 d = gl_PointCoord - 0.5;
    float r2 = dot(d, d);
    if (r2 > 0.25) discard;

    float a = exp(-16.0 * r2) * vAlpha;
    vec3 ink = mix(uInk, uCream, vShine * 0.6);
    if (vPart > 3.5) {
      ink = mix(ink, uBlue, 0.6);
    }
    ink = mix(ink, uBlue, vGlint * 0.7);

    gl_FragColor = vec4(ink * vBright * a, 1.0);
  }
`;

export const LIGHT_VERTEX_SHADER = /* glsl */ `
  uniform float uSize;
  uniform float uOn;

  void main() {
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    gl_PointSize = uSize * uOn / -mvPosition.z;
  }
`;

export const LIGHT_FRAGMENT_SHADER = /* glsl */ `
  uniform float uOn;
  uniform vec3 uCream;

  void main() {
    vec2 d = gl_PointCoord - 0.5;
    float r = length(d) * 2.0;
    if (r > 1.0) discard;

    float core = smoothstep(0.14, 0.08, r);
    float glow = exp(-4.0 * r) * 0.45 + exp(-12.0 * r) * 0.7;
    vec3 color = vec3(1.0) * core + mix(vec3(1.0), uCream, 0.35) * glow;
    gl_FragColor = vec4(color * uOn, 1.0);
  }
`;

export const DUST_VERTEX_SHADER = /* glsl */ `
  attribute float aRand;

  uniform float uTime;
  uniform float uSize;
  uniform float uOn;

  varying float vBright;

  void main() {
    float y = mod(position.y + 6.0 + uTime * (0.03 + aRand * 0.05), 12.0) - 6.0;
    float x = position.x + sin(uTime * 0.2 + aRand * 40.0) * 0.15;
    vec4 mvPosition = modelViewMatrix * vec4(x, y, position.z, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    gl_PointSize = uSize * (0.5 + aRand) / -mvPosition.z;
    vBright = (0.1 + aRand * 0.18) * uOn;
  }
`;

export const DUST_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uInk;

  varying float vBright;

  void main() {
    vec2 d = gl_PointCoord - 0.5;
    float r2 = dot(d, d);
    if (r2 > 0.25) discard;

    float a = exp(-16.0 * r2);
    gl_FragColor = vec4(uInk * vBright * a, 1.0);
  }
`;

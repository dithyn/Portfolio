import * as THREE from 'three';
import {
  BustPointCloud,
  buildMaleBustPointCloud,
} from './maleBustBuilder';
import {
  BUST_FRAGMENT_SHADER,
  BUST_VERTEX_SHADER,
  DUST_FRAGMENT_SHADER,
  DUST_VERTEX_SHADER,
  LIGHT_FRAGMENT_SHADER,
  LIGHT_VERTEX_SHADER,
} from './shaders';

const CLEAR_COLOR = 0x0f110d;
const INK_COLOR = '#c9d4b8';
const BLUE_COLOR = '#7fa8a3';
const CREAM_COLOR = '#f0e5c8';
const TAN_15 = Math.tan(THREE.MathUtils.degToRad(15));
const DUST_COUNT = 900;

export interface SceneCallbacks {
  onProgress: (ratio: number) => void;
  onReady: () => void;
  onError: () => void;
}

function detectSoftwareWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
}

function createDustGeometry(): THREE.BufferGeometry {
  const positions = new Float32Array(DUST_COUNT * 3);
  const rands = new Float32Array(DUST_COUNT);
  for (let i = 0; i < DUST_COUNT; i++) {
    const i3 = i * 3;
    positions[i3] = (Math.random() * 2 - 1) * 9; // -9..9
    positions[i3 + 1] = (Math.random() * 2 - 1) * 6; // -6..6
    positions[i3 + 2] = -6 + Math.random() * 8; // -6..2
    rands[i] = Math.random();
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('aRand', new THREE.BufferAttribute(rands, 1));
  return geometry;
}

function createLightGeometry(): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, 0, 0]), 3));
  return geometry;
}

export function mountNoaScene(container: HTMLElement, callbacks: SceneCallbacks): () => void {
  const abortController = new AbortController();
  const isSoftwareGl = detectSoftwareWebGL();
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  let disposed = false;
  let frameId = 0;
  let holdTimerId = 0;

  const renderer = new THREE.WebGLRenderer({
    antialias: false,
    powerPreference: 'high-performance',
  });
  renderer.setClearColor(CLEAR_COLOR, 1);

  const getDpr = () => (isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
  let dpr = getDpr();
  renderer.setPixelRatio(dpr);

  const canvas = renderer.domElement;
  container.appendChild(canvas);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
  const target = new THREE.Vector3(0, -0.15, 0);
  const ringCenter = new THREE.Vector3(0, -0.15, 0);
  let ringRadius = 0.5;

  // Objects created once the GLB finishes loading
  let bustPoints: THREE.Points | null = null;
  let dustPoints: THREE.Points | null = null;
  let lightPoints: THREE.Points | null = null;
  let bustMaterial: THREE.ShaderMaterial | null = null;
  let dustMaterial: THREE.ShaderMaterial | null = null;
  let lightMaterial: THREE.ShaderMaterial | null = null;
  let bustGeometry: THREE.BufferGeometry | null = null;
  let dustGeometry: THREE.BufferGeometry | null = null;
  let lightGeometry: THREE.BufferGeometry | null = null;

  const updateSize = () => {
    if (disposed) return;
    const width = Math.max(1, container.clientWidth || window.innerWidth);
    const height = Math.max(1, container.clientHeight || window.innerHeight);
    dpr = getDpr();
    renderer.setPixelRatio(dpr);
    renderer.setSize(width, height, false);

    const aspect = width / height;
    const distance = Math.max(2.35 / TAN_15, 1.7 / (TAN_15 * aspect));
    camera.aspect = aspect;
    camera.position.set(0, -0.15, distance);
    camera.lookAt(target);
    camera.updateProjectionMatrix();

    const worldPerPx = (2 * distance * TAN_15) / height;
    ringRadius = 92 * worldPerPx;

    if (bustMaterial) {
      bustMaterial.uniforms.uSize.value = 26 * dpr;
      bustMaterial.uniforms.uRingRadius.value = ringRadius;
    }
    if (lightMaterial) {
      lightMaterial.uniforms.uSize.value = 240 * dpr;
    }
    if (dustMaterial) {
      dustMaterial.uniforms.uSize.value = 22 * dpr;
    }
  };

  updateSize();
  renderer.render(scene, camera);

  // Pointer & idle orbit state (reusable vectors for zero GC in render loop)
  const raycaster = new THREE.Raycaster();
  const lightPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -2.6);
  const pointerNdc = new THREE.Vector2(0, 0);
  const lightPos = new THREE.Vector3(-1.4, 1.2, 1.6);
  const targetLight = new THREE.Vector3(-1.4, 1.2, 1.6);
  const headCurr = new THREE.Vector2(0, 0);
  const headTarget = new THREE.Vector2(0, 0);

  let pointerActive = false;
  let isTouchPointer = false;
  let lastTouchMs = 0;

  const updatePointerFromEvent = (e: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    pointerActive = true;
    if (e.pointerType === 'touch') {
      isTouchPointer = true;
      lastTouchMs = performance.now();
    } else {
      isTouchPointer = false;
    }
  };

  const onPointerMove = (e: PointerEvent) => updatePointerFromEvent(e);
  const onPointerDown = (e: PointerEvent) => updatePointerFromEvent(e);
  const onPointerUp = (e: PointerEvent) => {
    if (e.pointerType === 'touch') {
      lastTouchMs = performance.now();
    }
  };
  const onPointerLeave = () => {
    pointerActive = false;
  };

  const onContextLost = (e: Event) => {
    e.preventDefault();
    cancelAnimationFrame(frameId);
    window.clearTimeout(frameId);
  };

  window.addEventListener('resize', updateSize);
  window.addEventListener('pointermove', onPointerMove, { passive: true });
  window.addEventListener('pointerdown', onPointerDown, { passive: true });
  window.addEventListener('pointerup', onPointerUp, { passive: true });
  document.addEventListener('pointerleave', onPointerLeave);
  window.addEventListener('blur', onPointerLeave);
  canvas.addEventListener('webglcontextlost', onContextLost);

  // Software-WebGL GPU completion pacing
  const afterDraw = (cb: () => void) => {
    const gl = renderer.getContext() as WebGL2RenderingContext;
    if (typeof gl.fenceSync === 'function') {
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    } else {
      frameId = window.setTimeout(cb, 80);
    }
  };

  const startLoop = (cloud: BustPointCloud) => {
    if (disposed) return;

    bustGeometry = cloud.geometry;
    dustGeometry = createDustGeometry();
    lightGeometry = createLightGeometry();

    const inkColor = new THREE.Color(INK_COLOR);
    const blueColor = new THREE.Color(BLUE_COLOR);
    const creamColor = new THREE.Color(CREAM_COLOR);

    bustMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uAssemble: { value: reducedMotion ? 1 : 0 },
        uSize: { value: 26 * dpr },
        uGlint: { value: -9 },
        uShine: { value: 99 },
        uHead: { value: new THREE.Vector2(0, 0) },
        uLight: { value: lightPos.clone() },
        uRingCenter: { value: ringCenter.clone() },
        uRingRadius: { value: ringRadius },
        uInk: { value: inkColor },
        uBlue: { value: blueColor },
        uCream: { value: creamColor },
      },
      vertexShader: BUST_VERTEX_SHADER,
      fragmentShader: BUST_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    lightMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uSize: { value: 240 * dpr },
        uOn: { value: reducedMotion ? 1 : 0 },
        uCream: { value: creamColor },
      },
      vertexShader: LIGHT_VERTEX_SHADER,
      fragmentShader: LIGHT_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    dustMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uSize: { value: 22 * dpr },
        uOn: { value: reducedMotion ? 1 : 0 },
        uInk: { value: inkColor },
      },
      vertexShader: DUST_VERTEX_SHADER,
      fragmentShader: DUST_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    dustPoints = new THREE.Points(dustGeometry, dustMaterial);
    dustPoints.frustumCulled = false;

    bustPoints = new THREE.Points(bustGeometry, bustMaterial);
    bustPoints.frustumCulled = false;

    lightPoints = new THREE.Points(lightGeometry, lightMaterial);
    lightPoints.frustumCulled = false;
    lightPoints.position.copy(lightPos);

    scene.add(dustPoints);
    scene.add(bustPoints);
    scene.add(lightPoints);

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    let t = 0;
    let lastNow = performance.now();
    let phaseReadyFired = false;
    let lightOn = reducedMotion ? 1 : 0;
    let dustOn = reducedMotion ? 1 : 0;

    if (reducedMotion) {
      phaseReadyFired = true;
      callbacks.onReady();
    }

    const glintStart = cloud.glintMinX - 0.15;
    const glintEnd = cloud.glintMaxX + 0.15;

    const tick = () => {
      if (disposed || !bustMaterial || !lightMaterial || !dustMaterial || !lightPoints) return;

      const now = performance.now();
      const dt = Math.min(0.05, Math.max(0, (now - lastNow) / 1000));
      lastNow = now;

      // Release touch pointer 1.5s after last touch
      if (pointerActive && isTouchPointer && now - lastTouchMs > 1500) {
        pointerActive = false;
      }

      if (reducedMotion) {
        if (pointerActive) {
          raycaster.setFromCamera(pointerNdc, camera);
          raycaster.ray.intersectPlane(lightPlane, targetLight);
          lightPos.copy(targetLight);
        }
        bustMaterial.uniforms.uTime.value = 0;
        bustMaterial.uniforms.uAssemble.value = 1;
        bustMaterial.uniforms.uShine.value = 99;
        bustMaterial.uniforms.uGlint.value = -9;
        bustMaterial.uniforms.uHead.value.set(0, 0);
        bustMaterial.uniforms.uLight.value.copy(lightPos);
        lightPoints.position.copy(lightPos);
        lightMaterial.uniforms.uOn.value = 1;
        dustMaterial.uniforms.uTime.value = 0;
        dustMaterial.uniforms.uOn.value = 1;
      } else {
        t += dt;

        // Entrance assembly over 2.6 s
        const assemble = Math.min(1, t / 2.6);
        if (!phaseReadyFired && assemble > 0.55) {
          phaseReadyFired = true;
          callbacks.onReady();
        }

        // Light and dust fade-in
        const lightTargetOn = Math.min(1, 1.6 * assemble);
        lightOn += (lightTargetOn - lightOn) * (1 - Math.exp(-dt * 4));
        dustOn += (1 - dustOn) * (1 - Math.exp(-dt * 0.8));

        // Diagonal shine sweep: t = 2.34 s -> 4.54 s (once)
        let shine = 99;
        if (t >= 2.34 && t <= 4.54) {
          const s = (t - 2.34) / 2.2;
          const easeOut = 1 - (1 - s) * (1 - s);
          shine = 2.8 - easeOut * 7.4;
        }

        // Periodic sage glint across visor then leaves: t = 4.6 s, every 4.2 s, duration 0.9 s
        let glint = -9;
        if (t >= 4.6) {
          const cycle = (t - 4.6) % 4.2;
          if (cycle < 0.9) {
            const u = cycle / 0.9;
            glint = glintStart + u * (glintEnd - glintStart);
          }
        }

        // Cursor light & head turn
        if (pointerActive) {
          raycaster.setFromCamera(pointerNdc, camera);
          raycaster.ray.intersectPlane(lightPlane, targetLight);
          lightPos.lerp(targetLight, 1 - Math.exp(-dt * 5));

          headTarget.set(0.5 * pointerNdc.x, 0.18 * pointerNdc.y);
          headCurr.lerp(headTarget, 1 - Math.exp(-dt * 3));
        } else {
          targetLight.set(
            1.9 * Math.sin(0.45 * t),
            0.5 + 0.8 * Math.cos(0.33 * t),
            2.6,
          );
          lightPos.lerp(targetLight, 1 - Math.exp(-dt * 5));

          headTarget.set(
            0.35 * Math.sin(0.45 * t),
            0.12 * Math.cos(0.33 * t),
          );
          headCurr.lerp(headTarget, 1 - Math.exp(-dt * 1.5));
        }

        bustMaterial.uniforms.uTime.value = t;
        bustMaterial.uniforms.uAssemble.value = assemble;
        bustMaterial.uniforms.uShine.value = shine;
        bustMaterial.uniforms.uGlint.value = glint;
        bustMaterial.uniforms.uHead.value.set(headCurr.x, -headCurr.y);
        bustMaterial.uniforms.uLight.value.copy(lightPos);

        lightPoints.position.copy(lightPos);
        lightMaterial.uniforms.uOn.value = lightOn;

        dustMaterial.uniforms.uTime.value = t;
        dustMaterial.uniforms.uOn.value = dustOn;
      }

      renderer.render(scene, camera);

      if (isSoftwareGl) {
        afterDraw(tick);
      } else {
        frameId = requestAnimationFrame(tick);
      }
    };

    tick();
  };

  // Build the 66,000-dot sculpted male bust -> hold 380 ms -> launch animation loop
  (async () => {
    try {
      const cloud = await buildMaleBustPointCloud((ratio) => {
        if (!disposed) callbacks.onProgress(ratio);
      });
      if (disposed) {
        cloud.geometry.dispose();
        return;
      }

      callbacks.onProgress(1);

      if (reducedMotion) {
        startLoop(cloud);
      } else {
        holdTimerId = window.setTimeout(() => {
          startLoop(cloud);
        }, 380);
      }
    } catch (err) {
      if (disposed || (err instanceof DOMException && err.name === 'AbortError')) {
        return;
      }
      callbacks.onError();
    }
  })();

  return () => {
    disposed = true;
    abortController.abort();
    window.clearTimeout(holdTimerId);
    cancelAnimationFrame(frameId);
    window.clearTimeout(frameId);

    window.removeEventListener('resize', updateSize);
    window.removeEventListener('pointermove', onPointerMove);
    window.removeEventListener('pointerdown', onPointerDown);
    window.removeEventListener('pointerup', onPointerUp);
    document.removeEventListener('pointerleave', onPointerLeave);
    window.removeEventListener('blur', onPointerLeave);
    canvas.removeEventListener('webglcontextlost', onContextLost);

    bustGeometry?.dispose();
    dustGeometry?.dispose();
    lightGeometry?.dispose();
    bustMaterial?.dispose();
    dustMaterial?.dispose();
    lightMaterial?.dispose();
    renderer.dispose();

    if (canvas.parentElement === container) {
      container.removeChild(canvas);
    }
  };
}

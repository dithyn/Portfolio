import { useEffect, useMemo, useRef, useState } from 'react';
import { mountNoaScene } from './sceneController';

const RING_DOTS = 96;
const RING_RADIUS = 92;

interface RingCircle {
  index: number;
  cx: string;
  cy: string;
}

export default function App() {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [phase, setPhase] = useState<'loading' | 'ready'>('loading');
  const [progress, setProgress] = useState(0);
  const [loadError, setLoadError] = useState(false);
  const [showNotes, setShowNotes] = useState(false);

  const ringCircles = useMemo<RingCircle[]>(() => {
    const items: RingCircle[] = [];
    for (let i = 0; i < RING_DOTS; i++) {
      const angle = (i / RING_DOTS) * Math.PI * 2 - Math.PI / 2;
      items.push({
        index: i,
        cx: (RING_RADIUS * Math.cos(angle)).toFixed(2),
        cy: (RING_RADIUS * Math.sin(angle)).toFixed(2),
      });
    }
    return items;
  }, []);

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;

    return mountNoaScene(stage, {
      onProgress: (ratio) => setProgress(ratio),
      onReady: () => setPhase('ready'),
      onError: () => setLoadError(true),
    });
  }, []);

  useEffect(() => {
    if (!showNotes) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setShowNotes(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showNotes]);

  const percent = Math.round(progress * 100);
  const counterText = loadError ? 'Could not load' : String(percent).padStart(3, '0');
  const labelText = loadError ? 'Refresh to try again' : '66,000 dots';

  return (
    <main
      className="page"
      data-phase={phase}
      data-modal={showNotes ? 'open' : undefined}
    >
      <div className="stage" aria-hidden="true" ref={stageRef} />

      <div
        className="loader"
        role="progressbar"
        aria-label="Loading the dots"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        data-error={loadError ? 'true' : undefined}
      >
        <svg className="loader-ring" viewBox="-110 -110 220 220" aria-hidden="true">
          {ringCircles.map((dot) => {
            const isOn = dot.index / RING_DOTS < progress;
            return (
              <circle
                key={dot.index}
                cx={dot.cx}
                cy={dot.cy}
                r="1.6"
                data-on={isOn ? '' : undefined}
              />
            );
          })}
        </svg>
        <span className="loader-count">{counterText}</span>
        <span className="loader-label">{labelText}</span>
      </div>

      <a className="logo" href="./">
        dithyn
      </a>

      <h1 className="name">Adithyan T P</h1>

      <p className="tagline">Everything should be in its right place, right order</p>

      <p className="hint">Move the light</p>

      <a
        className="pill"
        href="#how-this-page-was-made"
        onClick={(e) => {
          e.preventDefault();
          setShowNotes(true);
        }}
      >
        How this page was made →
      </a>

      {showNotes && (
        <div
          className="colophon-backdrop"
          role="dialog"
          aria-modal="true"
          aria-labelledby="colophon-heading"
          onClick={(e) => {
            if (e.target === e.currentTarget) setShowNotes(false);
          }}
        >
          <div className="colophon-card">
            <div className="colophon-head">
              <h2 id="colophon-heading" className="colophon-title">
                How this page was made
              </h2>
              <button
                type="button"
                className="colophon-close"
                onClick={() => setShowNotes(false)}
              >
                Close
              </button>
            </div>
            <div className="colophon-body">
              <p>
                A 3D sculpted portrait bust—complete with a curved six-panel baseball cap,
                curly hair tufts, pointed button-up collar, and embroidered chest flowers—is
                sampled across 330,000 candidate points and equalized through a 0.022-unit
                voxel grid into exactly 66,000 luminous dots.
              </p>
              <p>
                Geometric octagonal sunglasses are fitted to the face height map with
                sage-tinted lenses and slim temple arms. Local neighborhood curvature and
                density feed custom GLSL shaders so ridges catch the cursor light and creases
                fall into shadow.
              </p>
            </div>
            <div className="colophon-specs">
              <div>
                Point Cloud
                <strong>66,000 Gaussian dots</strong>
              </div>
              <div>
                Atmosphere
                <strong>900 drifting dust motes</strong>
              </div>
              <div>
                Lenses &amp; Motifs
                <strong>Sage glint every 4.2 s</strong>
              </div>
              <div>
                Renderer
                <strong>Three.js WebGL shaders</strong>
              </div>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}

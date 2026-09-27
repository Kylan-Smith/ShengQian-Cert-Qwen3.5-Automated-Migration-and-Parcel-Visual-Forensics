import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { CSSProperties, ReactNode, RefObject } from 'react';
import { ArrowDown, ArrowRight, ChevronUp, Info, X } from 'lucide-react';

const DARK = '#1D3045';

const NAV_LINKS = ['首页', '昇迁', '技术', '指南', '文档', '关于'];

/** Home backplate: the parcel conveyor, full-bleed behind every screen of the sequence. */
const HERO_IMAGE = '/conveyor-belt-3.png';

/** Workbench app this homepage links out to. */
const WORKBENCH_URL = 'http://localhost:8765/';

const EASE = 'cubic-bezier(0.16,1,0.3,1)';

/** Session keys that keep the current view and reading position across a reload. */
const VIEW_KEY = 'homepage:view';
const SCROLL_KEY = 'homepage:scroll-y';

/**
 * The site is three separate views, not one long page. Only one is mounted at a
 * time, so Technology and About can never be stacked against each other and
 * neither can be reached by scrolling down from the hero.
 */
type SiteView = 'home' | 'technology' | 'about';

/** Every view has a URL of its own, so a link from elsewhere can open one directly. */
const VIEW_HASH: Record<SiteView, string> = {
  home: '#/home',
  technology: '#/technology',
  about: '#/about',
};

/** The view the current hash names, or null when it names none of them. */
function hashView(): SiteView | null {
  const name = window.location.hash.replace(/^#\/?/, '');
  return name === 'home' || name === 'technology' || name === 'about' ? name : null;
}

function readView(): SiteView {
  const fromHash = hashView();
  if (fromHash) return fromHash;
  const stored = readStored(VIEW_KEY);
  return stored === 'technology' || stored === 'about' ? stored : 'home';
}

function readStored(key: string): string | null {
  try {
    return window.sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStored(key: string, value: string) {
  try {
    window.sessionStorage.setItem(key, value);
  } catch {
    // Storage unavailable (private mode): the page simply starts from the top.
  }
}

/** Jump to the top without animating. */
function jumpToTop() {
  const root = document.documentElement;
  const previous = root.style.scrollBehavior;
  root.style.scrollBehavior = 'auto';
  window.scrollTo(0, 0);
  root.style.scrollBehavior = previous;
}

/**
 * Stagger: opacity 0 → 1, translateY(from) → none.
 *
 * The settled value is `none`, not `translateY(0)`: a leftover transform keeps
 * the element on its own composited layer, and composited text is rasterised
 * with grayscale antialiasing — it renders visibly thinner than text painted on
 * the main layer. Dropping back to `none` restores subpixel antialiasing, so the
 * reveal animates but the headline ends up at its true weight.
 */
function rise(show: boolean, delay: number, from = '24px', duration = 0.8): CSSProperties {
  return {
    opacity: show ? 1 : 0,
    transform: show ? 'none' : `translateY(${from})`,
    transition: `opacity ${duration}s ${EASE} ${delay}ms, transform ${duration}s ${EASE} ${delay}ms`,
  };
}

const s1Opacity = (p: number) => (p < 0.2 ? 1 : Math.max(0, 1 - (p - 0.2) / 0.08));

const s2Opacity = (p: number) => {
  if (p < 0.32) return 0;
  if (p < 0.4) return (p - 0.32) / 0.08;
  if (p < 0.55) return 1;
  return Math.max(0, 1 - (p - 0.55) / 0.08);
};

const s3Opacity = (p: number) => (p < 0.67 ? 0 : p < 0.75 ? (p - 0.67) / 0.08 : 1);

/**
 * Background hand-off for the home sequence.
 *
 * The page loads exactly one photograph. It opens on it, then steps onto two
 * surfaces that are drawn rather than fetched — a hairline grid, then an aurora
 * field — so scrolling swaps the backdrop without a single extra byte.
 */
const photoOpacity = (p: number) => (p < 0.22 ? 1 : Math.max(0, 1 - (p - 0.22) / 0.12));

const deepOpacity = (p: number) => (p < 0.62 ? 0 : p < 0.72 ? (p - 0.62) / 0.1 : 1);

/**
 * How far the reader is through the home runway, 0 → 1.
 *
 * The runway is taller than the viewport, so `scrollY / (height - viewport)` is
 * exactly the position in the sequence. rAF-throttled because scroll fires far
 * more often than the sequence needs to be re-evaluated.
 */
function useScrollProgress(ref: RefObject<HTMLElement>, enabled: boolean) {
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    if (!enabled) return;
    let frame = 0;

    const measure = () => {
      frame = 0;
      const node = ref.current;
      if (!node) return;
      const span = node.offsetHeight - window.innerHeight;
      const next = span > 0 ? Math.min(1, Math.max(0, window.scrollY / span)) : 0;
      setProgress((current) => (Math.abs(current - next) < 0.0008 ? current : next));
    };
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(measure);
    };

    measure();
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule);
    return () => {
      if (frame) cancelAnimationFrame(frame);
      window.removeEventListener('scroll', schedule);
      window.removeEventListener('resize', schedule);
    };
  }, [ref, enabled]);

  return progress;
}

/* ------------------------------------------------------------------ */
/* Hero plate                                                          */
/* The opening photograph, drawn as a liquid surface.                   */
/* ------------------------------------------------------------------ */

/** Ripples are recorded as drops and handed to the shader as vec3(x, y, age). */
const RIPPLE_DROPS = 12;
/** Pointer travel, in CSS px, before another drop is recorded. */
const DROP_SPACING = 22;
/** Seconds a drop keeps displacing the surface. Mirrored by LIFE in the shader. */
const DROP_LIFE = 2.6;

const VERTEX_SHADER = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

/*
 * A ripple is a ring travelling outward from where the pointer passed, and the
 * surface is displaced along the ring's normal. Each drop keeps its own age, so
 * rings keep expanding after the hand has moved on and then fade out.
 *
 * `uUvScale` is object-cover done in the shader: the photograph is never
 * stretched, it is cropped, and the crop is applied after the displacement so
 * the ripples stay circular on screen instead of being squeezed with the crop.
 */
const FRAGMENT_SHADER = `
precision highp float;

#define DROPS ${RIPPLE_DROPS}
#define LIFE ${DROP_LIFE.toFixed(1)}

varying vec2 vUv;

uniform sampler2D uTex;
uniform vec2 uUvScale;
uniform float uAspect;
uniform vec3 uDrops[DROPS];

void main() {
  vec2 pos = vUv;

  vec2 shift = vec2(0.0);
  for (int i = 0; i < DROPS; i++) {
    vec3 drop = uDrops[i];
    float age = drop.z;
    float live = step(0.0, age) * (1.0 - step(LIFE, age));

    vec2 d = (pos - drop.xy) * vec2(uAspect, 1.0);
    float r = length(d) + 1e-5;
    float band = (r - age * 0.62) * 22.0;
    float ring = exp(-band * band * 0.35);
    float fade = exp(-age * 1.5) * (1.0 - smoothstep(0.0, LIFE, age));

    shift += (d / r) * sin(band) * ring * fade * live * 0.038;
  }

  vec2 uv = (pos - 0.5) * uUvScale + 0.5 + shift;
  gl_FragColor = texture2D(uTex, uv);
}
`;

/** WebGL and a real pointer, or the plate stays a plain photograph. */
function canRipple() {
  if (typeof window === 'undefined') return false;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return false;
  if (!window.matchMedia('(hover: hover) and (pointer: fine)').matches) return false;
  try {
    const probe = document.createElement('canvas');
    return !!(probe.getContext('webgl') || probe.getContext('experimental-webgl'));
  } catch {
    return false;
  }
}

/**
 * Hero plate.
 *
 * The photograph is drawn by a fragment shader that displaces its own texture
 * lookup, which is what lets a ripple be a ripple: a ring travelling outward
 * from each point the pointer crossed, with the surface pushed along the ring's
 * normal. The plate itself never moves — only the surface bends.
 *
 * Nothing drives the surface on a clock: with the pointer still, the photograph
 * is perfectly still, and it settles back to that between ripples.
 *
 * `active` is false once the plate has faded off the stage, and the render loop
 * parks itself until it comes back.
 */
function HeroPlate({ active }: { active: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  // Resolved before the first paint, so the fallback never flashes in.
  const [ripple] = useState(canRipple);
  const [failed, setFailed] = useState(false);

  const activeRef = useRef(active);
  const kickRef = useRef<() => void>(() => {});

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!ripple || !canvas) return;

    const gl = canvas.getContext('webgl', { alpha: false, antialias: false, depth: false });
    if (!gl) {
      setFailed(true);
      return;
    }

    const compile = (type: number, source: string) => {
      const shader = gl.createShader(type);
      if (!shader) return null;
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      return gl.getShaderParameter(shader, gl.COMPILE_STATUS) ? shader : null;
    };

    const vs = compile(gl.VERTEX_SHADER, VERTEX_SHADER);
    const fs = compile(gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
    const program = vs && fs ? gl.createProgram() : null;
    if (!vs || !fs || !program) {
      setFailed(true);
      return;
    }
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      setFailed(true);
      return;
    }
    gl.useProgram(program);

    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(program, 'aPos');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const uTex = gl.getUniformLocation(program, 'uTex');
    const uUvScale = gl.getUniformLocation(program, 'uUvScale');
    const uAspect = gl.getUniformLocation(program, 'uAspect');
    const uDrops = gl.getUniformLocation(program, 'uDrops');

    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    // The image is bottom-up in GL space, and the quad's UVs are top-down.
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 1);
    gl.uniform1i(uTex, 0);

    const image = new Image();
    let texWidth = 1;
    let texHeight = 1;
    let ready = false;

    const drops: { x: number; y: number; born: number }[] = [];
    const dropData = new Float32Array(RIPPLE_DROPS * 3);
    let lastDropX = -1e5;
    let lastDropY = -1e5;

    let raf = 0;
    let cssWidth = 1;
    let cssHeight = 1;

    const resize = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      cssWidth = canvas.clientWidth || 1;
      cssHeight = canvas.clientHeight || 1;
      canvas.width = Math.max(1, Math.round(cssWidth * dpr));
      canvas.height = Math.max(1, Math.round(cssHeight * dpr));
      gl.viewport(0, 0, canvas.width, canvas.height);
    };
    resize();

    const draw = (now: number) => {
      raf = 0;

      // Only drops still inside their lifetime move anything, and they are also
      // the only reason to keep drawing.
      let live = false;
      for (let i = 0; i < RIPPLE_DROPS; i++) {
        const drop = drops[i];
        const age = drop ? (now - drop.born) / 1000 : -1;
        dropData[i * 3] = drop ? drop.x : 0;
        dropData[i * 3 + 1] = drop ? drop.y : 0;
        dropData[i * 3 + 2] = age;
        if (age >= 0 && age < DROP_LIFE) live = true;
      }

      // object-cover, as a UV window: the wider ratio is the one that gets cropped.
      const scale = Math.max(canvas.width / texWidth, canvas.height / texHeight);
      const uvScaleX = canvas.width / (texWidth * scale);
      const uvScaleY = canvas.height / (texHeight * scale);

      gl.uniform3fv(uDrops, dropData);
      gl.uniform1f(uAspect, cssWidth / cssHeight);
      gl.uniform2f(uUvScale, uvScaleX, uvScaleY);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      // The last of the ripples has died out, so this frame is already the clean
      // one. Park the loop instead of redrawing a picture that never changes —
      // the next drop starts it again.
      if (activeRef.current && live) raf = requestAnimationFrame(draw);
    };

    const kick = () => {
      if (!raf && ready && activeRef.current) raf = requestAnimationFrame(draw);
    };
    kickRef.current = kick;

    const onMove = (event: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const x = (event.clientX - rect.left) / rect.width;
      const y = 1 - (event.clientY - rect.top) / rect.height;
      const dx = (x - lastDropX) * rect.width;
      const dy = (y - lastDropY) * rect.height;
      if (dx * dx + dy * dy < DROP_SPACING * DROP_SPACING) return;
      lastDropX = x;
      lastDropY = y;
      drops.unshift({ x, y, born: performance.now() });
      if (drops.length > RIPPLE_DROPS) drops.pop();
      // The loop parks itself once the surface settles, so a new drop has to
      // start it again.
      kick();
    };

    image.onload = () => {
      texWidth = image.naturalWidth || 1;
      texHeight = image.naturalHeight || 1;
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
      ready = true;
      kick();
    };
    image.onerror = () => setFailed(true);
    image.src = HERO_IMAGE;

    window.addEventListener('pointermove', onMove, { passive: true });
    window.addEventListener('resize', resize);

    return () => {
      if (raf) cancelAnimationFrame(raf);
      kickRef.current = () => {};
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('resize', resize);
      gl.deleteTexture(texture);
      gl.deleteBuffer(buffer);
      gl.deleteProgram(program);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
    };
  }, [ripple]);

  // Back on stage: pick the loop up again.
  useEffect(() => {
    activeRef.current = active;
    if (active) kickRef.current();
  }, [active]);

  if (!ripple || failed) {
    return (
      <img
        src={HERO_IMAGE}
        alt="包裹在弧形传送带上流转"
        className="hero-plate absolute inset-0 h-full w-full object-cover"
      />
    );
  }

  return (
    <canvas
      ref={canvasRef}
      role="img"
      aria-label="包裹在弧形传送带上流转"
      className="hero-plate absolute inset-0 h-full w-full"
    />
  );
}

function Navbar({
  isLight,
  onOpenMenu,
  onNav,
  active,
}: {
  isLight: boolean;
  onOpenMenu: () => void;
  onNav: (label: string) => void;
  active: string;
}) {
  const [entered, setEntered] = useState(false);

  useEffect(() => {
    const timer = setTimeout(() => setEntered(true), 200);
    return () => clearTimeout(timer);
  }, []);

  // While hovering any nav item, only that item shows an underline; otherwise HOME (current) keeps it.
  const [hovered, setHovered] = useState(-1);

  const color = isLight ? '#ffffff' : DARK;

  const clickable = (label: string) =>
    label === '昇迁' || label === '技术' || label === '首页' || label === '关于';

  // The underline marks the view you are actually on once the pointer leaves.
  const activeIndex = NAV_LINKS.indexOf(active);

  return (
    <div
      className="absolute left-0 right-0 top-0 z-50 flex items-center justify-between px-6 pb-6 pt-8 pointer-events-auto sm:px-8 sm:pt-12 md:px-12"
      style={{ color, transition: 'color 500ms' }}
    >
      <button
        type="button"
        aria-label="打开菜单"
        onClick={onOpenMenu}
        className="flex flex-col justify-center gap-[5px] lg:hidden"
      >
        <span className="block h-[2px] w-6" style={{ backgroundColor: color, transition: 'background-color 500ms' }} />
        <span className="block h-[2px] w-6" style={{ backgroundColor: color, transition: 'background-color 500ms' }} />
        <span className="block h-[2px] w-4" style={{ backgroundColor: color, transition: 'background-color 500ms' }} />
      </button>

      <div className="hidden items-center gap-8 lg:flex xl:gap-10">
        {NAV_LINKS.map((label, i) => (
          <span
            key={label}
            className={`relative text-xs font-medium tracking-[0.15em] hover:opacity-70 ${
              clickable(label) ? 'cursor-pointer' : ''
            }`}
            onMouseEnter={() => setHovered(i)}
            onMouseLeave={() => setHovered(-1)}
            onClick={clickable(label) ? () => onNav(label) : undefined}
            style={rise(entered, i * 80 + 100, '-12px', 0.6)}
          >
            {label}
            <span
              className="absolute -bottom-3 left-0 h-[2px] w-full"
              style={{
                backgroundColor: color,
                opacity: hovered === -1 ? (i === activeIndex ? 1 : 0) : hovered === i ? 1 : 0,
                transition: 'background-color 500ms, opacity 250ms',
              }}
            />
          </span>
        ))}
      </div>

      <div
        className="hidden items-center gap-6 sm:flex lg:gap-8"
        style={rise(entered, 500, '-12px', 0.6)}
      >
        <span className="flex items-center gap-2 text-xs font-medium tracking-[0.2em] hover:opacity-70">
          新闻
          <span
            className="flex h-5 w-5 items-center justify-center rounded-full"
            style={{ backgroundColor: color, transition: 'background-color 500ms' }}
          >
            <Info
              size={10}
              style={{ color: isLight ? DARK : '#ffffff', transition: 'color 500ms' }}
            />
          </span>
        </span>
        <span className="hidden text-xs font-medium tracking-[0.2em] hover:opacity-70 lg:inline">
          菜单
        </span>
        <button
          type="button"
          onClick={onOpenMenu}
          className="text-xs font-medium tracking-[0.2em] hover:opacity-70 lg:hidden"
        >
          菜单
        </button>
      </div>
    </div>
  );
}

function MobileMenu({
  open,
  onClose,
  onNav,
  active,
}: {
  open: boolean;
  onClose: () => void;
  onNav: (label: string) => void;
  active: string;
}) {
  useEffect(() => {
    if (!open) return;
    const previous = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = previous;
    };
  }, [open]);

  return (
    <div
      className={`fixed inset-0 z-[100] pointer-events-auto ${open ? 'visible opacity-100' : 'invisible opacity-0'}`}
      style={{
        backgroundColor: DARK,
        transition: 'opacity 500ms cubic-bezier(0.4,0,0.2,1), visibility 500ms cubic-bezier(0.4,0,0.2,1)',
      }}
    >
      <div
        className={`flex h-full w-full flex-col ${open ? 'translate-y-0' : '-translate-y-8'}`}
        style={{ transition: 'transform 500ms cubic-bezier(0.4,0,0.2,1)' }}
      >
        <div className="flex justify-end px-6 pt-8 sm:px-8 sm:pt-12">
          <button
            type="button"
            aria-label="关闭菜单"
            onClick={onClose}
            className="flex h-10 w-10 items-center justify-center rounded-full border border-white/30 text-white transition-colors hover:border-white"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="flex flex-1 flex-col justify-center px-8 sm:px-12">
          {NAV_LINKS.map((label, i) => (
            <button
              key={label}
              type="button"
              className={`py-3 text-left text-2xl font-light tracking-wide transition-colors sm:text-3xl ${
                label === active ? 'text-white' : 'text-white/60 hover:text-white'
              }`}
              style={rise(open, i * 60, '20px')}
              onClick={() => {
                onClose();
                onNav(label);
              }}
            >
              {label}
            </button>
          ))}
        </nav>

        <div className="flex items-center gap-8 px-8 pb-10 text-xs tracking-[0.2em] text-white/60 sm:px-12">
          <span>新闻</span>
          <span>联系</span>
        </div>
      </div>
    </div>
  );
}

function Section1({ opacity }: { opacity: number }) {
  const show = opacity > 0.3;

  return (
    <div
      className="absolute inset-0 flex items-center px-6 sm:px-8 md:px-20 lg:px-32"
      style={{ opacity, transition: 'opacity 0.1s ease-out' }}
    >
      <div>
        <h1
          className="font-display font-light leading-[1.3] tracking-[0.04em]"
          style={{ fontSize: 'clamp(2.2rem,5.4vw,5.6rem)', color: '#ffffff', ...rise(show, 0) }}
        >
          <span className="block md:whitespace-nowrap">昇迁智证：</span>
          <span className="block">物流包裹破损取证系统</span>
        </h1>
        <p
          className="mt-7 text-sm tracking-[0.3em]"
          style={{ color: 'rgba(255,255,255,0.72)', ...rise(show, 150) }}
        >
          高精度对齐，稳定可靠的检测
        </p>
      </div>

      <button
        type="button"
        aria-label="继续"
        onClick={() => { window.location.href = WORKBENCH_URL; }}
        className="absolute bottom-12 right-6 flex h-12 w-12 items-center justify-center rounded-full pointer-events-auto hover:opacity-70 sm:right-8 md:right-12"
        style={{ border: '1px solid rgba(255,255,255,0.45)', color: '#ffffff', ...rise(show, 300) }}
      >
        <ArrowRight size={18} />
      </button>
    </div>
  );
}

function Section2({ opacity }: { opacity: number }) {
  const show = opacity > 0.3;

  return (
    <div
      className="absolute inset-0 flex items-center justify-center px-6 sm:px-8"
      style={{ opacity, transition: 'opacity 0.1s ease-out' }}
    >
      <h2
        className="max-w-[1000px] text-center font-display font-extralight leading-[1.4] tracking-[0.04em]"
        style={{ fontSize: 'clamp(1.7rem,5vw,5rem)', color: '#ffffff', ...rise(show, 0) }}
      >
        <span className="md:whitespace-nowrap">以精度迁移，</span>
        <br />
        <span style={{ color: 'rgba(255,255,255,0.82)' }}>以信心部署，</span>
        <br />
        <span style={{ color: 'rgba(255,255,255,0.58)' }}>覆盖每一件包裹</span>
      </h2>

      <div className="absolute bottom-16 right-6 flex flex-col items-center gap-4 sm:right-8 md:right-12">
        <div
          className="flex h-12 w-12 items-center justify-center rounded-full"
          style={{ border: '1px solid rgba(255,255,255,0.4)', color: '#ffffff', ...rise(show, 200) }}
        >
          <ArrowDown size={18} />
        </div>

        <div className="mt-4 flex items-center gap-2" style={rise(show, 350)}>
          <span className="rounded-full" style={{ width: 8, height: 8, backgroundColor: '#ffffff' }} />
          <span className="rounded-full" style={{ width: 6, height: 6, backgroundColor: 'rgba(255,255,255,0.4)' }} />
          <span className="rounded-full" style={{ width: 6, height: 6, backgroundColor: 'rgba(255,255,255,0.4)' }} />
        </div>

        <div
          className="mt-2 flex h-10 w-10 items-center justify-center rounded-full"
          style={{ border: '1px solid rgba(255,255,255,0.3)', color: 'rgba(255,255,255,0.8)', ...rise(show, 500) }}
        >
          <ChevronUp size={16} />
        </div>
      </div>
    </div>
  );
}

/** Closing screen: the headline results, lifted verbatim from the Technology ledger. */
const CLOSING_METRICS: [string, string, string][] = [
  ['2 / 2', '', '精度门禁复跑通过'],
  ['-35%', '~ -39%', '训练耗时下降'],
  ['4.8s', '/ 100 tokens', 'NPU 推理速度'],
  ['634', 'files', '交付 Skill 源码包'],
];

/**
 * Closing screen.
 *
 * The backdrop carries this one — the drifting aurora field from the stylesheet
 * (see .stage-aurora). The copy stays a single quiet column and the proof
 * numbers a single grid, so nothing competes with the motion.
 */
function Section3({ opacity, onNav }: { opacity: number; onNav: (label: string) => void }) {
  const show = opacity > 0.3;

  return (
    <div
      className="absolute inset-0 flex flex-col justify-center px-6 py-20 sm:px-8 md:px-16 lg:px-24"
      style={{ opacity, transition: 'opacity 0.1s ease-out' }}
    >
      <div className="grid items-center gap-12 lg:grid-cols-12 lg:gap-10">
        <div className="lg:col-span-6">
          <p className="mb-6 text-sm tracking-[0.34em]" style={{ color: 'rgba(255,255,255,0.55)', ...rise(show, 120) }}>
            昇腾 | 智证
          </p>
          {/* 宋体字面比黑体多内收约 0.036em，反向补偿让眉标与标题的墨迹左边缘对齐（按 em 缩放，各视口一致） */}
          <h2
            className="ml-[-0.036em] font-display font-light leading-[1.2] tracking-[0.04em] text-white"
            style={{ fontSize: 'clamp(2.6rem,5.2vw,5.2rem)', ...rise(show, 220) }}
          >
            点燃雄心，
            <br />
            塑造明天。
          </h2>
          <div className="mt-12 flex items-center gap-5 pointer-events-auto" style={rise(show, 340)}>
            <span className="text-lg tracking-[0.2em] text-white/80">联系我们</span>
            <button
              type="button"
              aria-label="认识团队"
              onClick={() => onNav('关于')}
              className="flex h-9 w-9 items-center justify-center rounded-full bg-white transition-transform duration-300 hover:scale-110"
            >
              <ArrowRight size={16} className="text-gray-800" />
            </button>
          </div>
        </div>

        <dl className="grid grid-cols-2 gap-x-10 gap-y-10 lg:col-span-6 lg:gap-x-14">
          {CLOSING_METRICS.map(([value, unit, label], i) => (
            <div key={label} style={rise(show, 260 + i * 90)}>
              <dt className="flex items-baseline gap-2">
                <span className="text-[38px] font-light leading-none text-white lg:text-[46px]" style={{ fontVariantNumeric: 'tabular-nums' }}>
                  {value}
                </span>
                {unit ? <span className="text-[13px]" style={{ color: 'rgba(255,255,255,0.45)' }}>{unit}</span> : null}
              </dt>
              <dd className="mt-3 text-[14px] leading-[1.6]" style={{ color: 'rgba(255,255,255,0.55)' }}>
                {label}
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Technology                                                          */
/* Editorial ledger: hairline rules, mono metadata, ink on white.       */
/* Content source: 技术介绍-昇迁智证 (2026-09-09 昇腾云实测 run).        */
/* ------------------------------------------------------------------ */

const MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace";
const HAIRLINE = '#1D30451F';
const MUTED = '#1D304599';
const FAINT = '#1D304566';

/** Reveals a block once its top crosses into the viewport, then disconnects. */
function useReveal<T extends HTMLElement = HTMLDivElement>() {
  const ref = useRef<T>(null);
  const [shown, setShown] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (typeof IntersectionObserver === 'undefined') {
      setShown(true);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setShown(true);
          observer.disconnect();
        }
      },
      { rootMargin: '0px 0px -12% 0px' },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return { ref, shown };
}

function Eyebrow({ children }: { children: ReactNode }) {
  return (
    <span
      className="text-[11px] uppercase leading-none"
      style={{ fontFamily: MONO, letterSpacing: '0.18em', color: FAINT }}
    >
      {children}
    </span>
  );
}

/** Hairline that draws itself from the left as its block reveals. */
function Rule({
  show,
  delay = 0,
  position = 'bottom',
}: {
  show: boolean;
  delay?: number;
  position?: 'top' | 'bottom';
}) {
  return (
    <span
      aria-hidden
      className="pointer-events-none absolute left-0 right-0 h-px origin-left"
      style={{
        ...(position === 'top' ? { top: 0 } : { bottom: 0 }),
        backgroundColor: HAIRLINE,
        transform: show ? 'scaleX(1)' : 'scaleX(0)',
        transition: `transform 1.1s ${EASE} ${delay}ms`,
      }}
    />
  );
}

function SectionHead({
  index,
  en,
  cn,
  show,
}: {
  index: string;
  en: string;
  cn: string;
  show: boolean;
}) {
  return (
    <div className="relative flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2 pb-5">
      <div className="flex items-baseline gap-5" style={rise(show, 0, '14px', 0.7)}>
        <Eyebrow>{index}</Eyebrow>
        <h3
          className="text-[13px] uppercase"
          style={{ fontFamily: MONO, letterSpacing: '0.16em', color: DARK }}
        >
          {en}
        </h3>
      </div>
      <span className="text-[12px]" style={{ color: FAINT, ...rise(show, 90, '12px', 0.7) }}>
        {cn}
      </span>
      <Rule show={show} delay={140} />
    </div>
  );
}

/** Ledger row: a hairline rule, a quiet wash on hover, and a growing left indicator. */
function LedgerRow({
  index,
  title,
  note,
  style,
}: {
  index: string;
  title: string;
  note: string;
  style: CSSProperties;
}) {
  return (
    <div
      className="group relative -mx-3 grid grid-cols-1 gap-1 border-b px-3 py-5 transition-colors duration-300 hover:bg-[#1D304508] lg:grid-cols-12 lg:items-baseline lg:gap-8 lg:py-6"
      style={{ borderColor: HAIRLINE, ...style }}
    >
      <span
        className="absolute left-0 top-1/2 h-0 w-[2px] -translate-y-1/2 transition-all duration-300 group-hover:h-1/2"
        style={{ backgroundColor: DARK }}
      />
      <span
        className="text-[11px] transition-colors duration-300 group-hover:text-[#1D3045] lg:col-span-1"
        style={{ fontFamily: MONO, color: FAINT }}
      >
        {index}
      </span>
      <span className="text-[15px] lg:col-span-4" style={{ color: DARK }}>
        {title}
      </span>
      <span className="text-[13px] leading-[1.8] lg:col-span-7" style={{ color: MUTED }}>
        {note}
      </span>
    </div>
  );
}

const META: [string, string][] = [
  ['Sample model', 'Qwen3.5-0.8B · 多模态'],
  ['Accelerator', 'Ascend 910 · 64GB HBM'],
  ['Software stack', 'CANN 9.1.0 + torch-npu'],
  ['Accuracy gate', 'loss / grad norm < 2%'],
  ['Evidence', 'sha256 · manifest'],
];

const METRICS: { id: string; value: string; unit: string; label: string; note: string }[] = [
  { id: '01', value: '2 / 2', unit: '', label: '精度门禁复跑通过', note: '第三方复算差异 0.000%' },
  { id: '02', value: '-35%', unit: '~ -39%', label: '训练耗时下降', note: '14601 → 8913 / 9497 ms per iter' },
  { id: '03', value: '4.8s', unit: '/ 100 tokens', label: 'NPU 推理速度', note: '单卡 Ascend 910 · 64GB HBM' },
  { id: '04', value: '634', unit: 'files / 13MB', label: '交付 Skill 源码包', note: '含 sha256 与 manifest' },
];

const STACK: [string, string, string][] = [
  ['算力硬件', 'Ascend 910', '单卡 64GB HBM，官方云平台环境'],
  ['异构软件栈', 'CANN 9.1.0 + torch-npu', '官方指定版本，与赛题平台对齐'],
  ['训练框架', 'MindSpeed-MM · FSDP2', '插件化 ModelHub 与分布式切分'],
  ['推理框架', 'Transformers 5.2.0 + PyTorch', '图文多模态推理'],
  ['样板模型', 'Qwen3.5-0.8B', '含 GDN、causal_conv1d 等模块'],
  ['权重格式', 'HF ↔ DCP', '保留分片与键名，转换可逆'],
  ['观测手段', 'Ascend Profiling · L0', '定位算子级热点'],
  ['交付形态', 'Python 标准库 Skill + ZIP', '零第三方依赖，一键打包复现'],
  ['展示层', '原生 HTML / CSS / JS', '无框架依赖，本地起服务即可用'],
];

const PIPELINE: [string, string][] = [
  ['自动扫描模型', '插件化 ModelHub 识别 Qwen3.5 结构，无需人工改图'],
  ['生成 NPU 运行配置', '校验 GBS / 步数 / Loss 口径等比赛约束'],
  ['迁移与权重转换', 'HF → DCP，分片与键名保留，转换可逆'],
  ['100 步精度验收', '每步 loss / grad norm 相对误差 < 2%，自动出报告'],
  ['性能 Profiling', 'Level0 定位算子热点，先找瓶颈再动手'],
  ['单变量性能实验', '完整重跑 100 步，并重新通过精度门禁'],
  ['报告与证据包', '精度 / 性能报告 + 环境、哈希、配置证据'],
];

const APP_FLOW = [
  '包裹多图输入',
  '判断异常类型',
  '定位证据区域',
  '缺角度时给出补拍建议',
  '合并多图证据',
  '生成结构化 JSON 工单',
];

type KeyPoint = {
  id: string;
  en: string;
  cn: string;
  body: string;
  rows?: [string, string, string][];
  bars?: [string, number][];
};

const KEY_POINTS: KeyPoint[] = [
  {
    id: '01',
    en: 'Reproducible migration loop',
    cn: '一键可复现的迁移闭环',
    body: '将迁移流程固化为固定命令。每次运行自动记录环境配置、权重转换、训练日志、资产哈希和 manifest 文件，所有结论均可追溯到具体证据。',
  },
  {
    id: '02',
    en: 'Strict accuracy gate',
    cn: '严格口径的精度验收',
    body: '在单 NPU、GBS=8、100 步条件下与官方日志比对。两次独立复跑均通过，第三方复算差异为 0.000%。',
    rows: [
      ['Loss', '0.064% – 0.104%', '< 2%'],
      ['Grad norm', '0.68% – 0.87%', '< 2%'],
    ],
  },
  {
    id: '03',
    en: 'Single-variable tuning',
    cn: '科学纪律的性能优化',
    body: '先 profiling 定位瓶颈，再每次只改一个变量、完整重跑 100 步、重新过精度门禁。首个有效候选关闭激活重计算，第 50–100 步耗时从 14601 ms/iter 降至 8913 / 9497 ms/iter。',
    bars: [
      ['aclnnInplaceCopy · 设备侧张量拷贝', 29],
      ['wait_event · 同步等待', 16],
      ['aclnnMul · 逐元素乘', 15],
    ],
  },
  {
    id: '04',
    en: 'Honest reporting',
    cn: '合规且严谨的表述边界',
    body: '明确区分本项目单卡成绩与官方双卡参考日志，不做不可比的速度宣称。本地 CUDA 结果不作为 NPU 成绩。',
  },
];

const EXTEND: [string, string][] = [
  ['架构可泛化', '插件化模型画像 + 通用迁移流程 + 验收策略复用，可从 Qwen3.5 扩展到视觉、多模态与语言模型。'],
  ['能力可分发', '可上架昇腾技能市场，供开发者与企业按需调用。'],
  ['场景可复制', '物流取证是首个行业样例，同构需求还存在于工业质检、安防巡检等视觉异常识别场景。'],
];

function TechnologySection() {
  const header = useReveal();
  const metrics = useReveal();
  const stack = useReveal();
  const stackList = useReveal();
  const pipeline = useReveal();
  const pipelineList = useReveal();
  const flow = useReveal();
  const flowList = useReveal();
  const keys = useReveal();
  const keysGrid = useReveal();
  const extend = useReveal();
  const extendFoot = useReveal();

  return (
    <section id="technology" className="relative bg-white">
      {/* Positioning */}
      <div
        ref={header.ref}
        className="px-6 pb-16 pt-24 sm:px-8 sm:pt-28 md:px-20 lg:px-32 lg:pb-20"
      >
        <div className="relative flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2 pb-5">
          <Eyebrow>03 / Technology</Eyebrow>
          <Eyebrow>Ascend Cloud · Run 2026-09-09</Eyebrow>
          <Rule show={header.shown} delay={80} />
        </div>

        <h2
          className="mt-14 font-light uppercase"
          style={{
            fontSize: 'clamp(2rem,4.2vw,4rem)',
            lineHeight: 1.04,
            letterSpacing: '-0.015em',
            color: DARK,
          }}
        >
          <span className="block" style={rise(header.shown, 0, '26px', 0.9)}>
            MIGRATE TO ASCEND.
          </span>
          <span
            aria-hidden
            className="mt-7 block h-px w-[72px] origin-left"
            style={{
              backgroundColor: DARK,
              opacity: header.shown ? 0.32 : 0,
              transform: header.shown ? 'scaleX(1)' : 'scaleX(0)',
              transition: `transform 1s ${EASE} 200ms, opacity 0.8s ${EASE} 200ms`,
            }}
          />
          <span
            className="mt-6 block font-extralight"
            style={{
              fontSize: '0.56em',
              letterSpacing: '0.18em',
              color: '#1D3045A6',
              ...rise(header.shown, 320, '18px', 0.9),
            }}
          >
            VALIDATE EVERY STEP.
          </span>
        </h2>

        <div className="mt-12 grid gap-10 lg:grid-cols-12 lg:gap-12">
          <div className="lg:col-span-6">
            <p
              className="max-w-[44rem] text-[15px] leading-[1.9]"
              style={{ color: '#1D3045CC', ...rise(header.shown, 440, '20px') }}
            >
              昇迁智证是一套面向昇腾 NPU 的大模型自动化迁移工具。以 Qwen3.5-0.8B
              为样板模型，它通过一条命令完成模型扫描、昇腾迁移、权重转换、精度验收、性能优化与 NPU
              推理的全部流程，并将结果落地到物流包裹异常取证场景。
            </p>
            <p
              className="mt-6 max-w-[44rem] text-[13px] leading-[1.9]"
              style={{ color: MUTED, ...rise(header.shown, 520, '20px') }}
            >
              国产算力目前面临的核心问题并非性能不足，而是迁移链路难以复现：环境差异、权重格式不通、精度漂移、性能不达标，通常需要大量人工试错。该工具将这一过程固化为可审计、可复算的自动化流程。
            </p>
          </div>

          <div
            className="lg:col-span-6 lg:pl-6"
            style={rise(header.shown, 600, '16px', 0.7)}
          >
            <div className="mb-4">
              <Eyebrow>At a glance</Eyebrow>
            </div>
            <div className="relative">
              <Rule show={header.shown} position="top" delay={620} />
              <dl>
              {META.map(([key, value], i) => (
                <div
                  key={key}
                  className="flex items-baseline justify-between gap-3 border-b py-4"
                  style={{ borderColor: HAIRLINE, ...rise(header.shown, 680 + i * 70, '12px', 0.6) }}
                >
                  <dt
                    className="whitespace-nowrap text-[12px] uppercase"
                    style={{ fontFamily: MONO, letterSpacing: '0.06em', color: FAINT }}
                  >
                    {key}
                  </dt>
                  <dd
                    className="whitespace-nowrap text-right text-[14px] font-medium"
                    style={{ color: DARK }}
                  >
                    {value}
                  </dd>
                </div>
              ))}
              </dl>
            </div>
          </div>
        </div>
      </div>

      {/* Key numbers */}
      <div ref={metrics.ref} className="relative">
        <Rule show={metrics.shown} position="top" />
        <Rule show={metrics.shown} position="bottom" delay={280} />
        <div
          className="grid grid-cols-1 gap-px sm:grid-cols-2 lg:grid-cols-4"
          style={{ backgroundColor: HAIRLINE }}
        >
          {METRICS.map((metric, i) => (
            <div key={metric.id} className="bg-white px-6 py-10 sm:px-8 lg:px-9 lg:py-12">
              <div style={rise(metrics.shown, i * 110, '16px', 0.7)}>
                <Eyebrow>{metric.id}</Eyebrow>
                <div className="mt-8 flex items-baseline gap-2">
                  <span
                    className="font-light leading-none tracking-[-0.02em]"
                    style={{ fontSize: 'clamp(2.4rem,3.4vw,3.1rem)', color: DARK }}
                  >
                    {metric.value}
                  </span>
                  {metric.unit && (
                    <span className="text-[13px]" style={{ fontFamily: MONO, color: MUTED }}>
                      {metric.unit}
                    </span>
                  )}
                </div>
                <div className="mt-6 text-[13px]" style={{ color: DARK }}>
                  {metric.label}
                </div>
                <div className="mt-1.5 text-[12px]" style={{ color: FAINT }}>
                  {metric.note}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="px-6 sm:px-8 md:px-20 lg:px-32">
        {/* Stack */}
        <div ref={stack.ref} className="pt-20 lg:pt-24">
          <SectionHead index="01" en="Under the hood" cn="技术栈一览" show={stack.shown} />
          <div ref={stackList.ref} className="relative">
            <Rule show={stackList.shown} position="top" />
            {STACK.map(([layer, choice, note], i) => (
              <div
                key={layer}
                className="group relative -mx-3 grid grid-cols-1 gap-1 border-b px-3 py-5 transition-colors duration-300 hover:bg-[#1D304508] lg:grid-cols-12 lg:items-baseline lg:gap-8"
                style={{ borderColor: HAIRLINE, ...rise(stackList.shown, i * 55, '14px', 0.65) }}
              >
                <span
                  className="absolute left-0 top-1/2 h-0 w-[2px] -translate-y-1/2 transition-all duration-300 group-hover:h-1/2"
                  style={{ backgroundColor: DARK }}
                />
                <span
                  className="text-[12px] uppercase lg:col-span-3"
                  style={{ fontFamily: MONO, letterSpacing: '0.12em', color: FAINT }}
                >
                  {layer}
                </span>
                <span className="text-[14px] lg:col-span-4" style={{ color: DARK }}>
                  {choice}
                </span>
                <span className="text-[13px] leading-[1.8] lg:col-span-5" style={{ color: MUTED }}>
                  {note}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Migration pipeline */}
        <div ref={pipeline.ref} className="pt-20 lg:pt-24">
          <SectionHead index="02" en="Migration pipeline" cn="迁移底座 · 七步链路" show={pipeline.shown} />
          <p
            className="mt-6 max-w-[44rem] text-[13px] leading-[1.9]"
            style={{ color: MUTED, ...rise(pipeline.shown, 220, '14px', 0.7) }}
          >
            输入：模型 + 环境。七步全部由脚本驱动，每一步都留下可复核的证据。
          </p>
          <div ref={pipelineList.ref} className="relative mt-8">
            <Rule show={pipelineList.shown} position="top" />
            {PIPELINE.map(([title, note], i) => (
              <LedgerRow
                key={title}
                index={String(i + 1).padStart(2, '0')}
                title={title}
                note={note}
                style={rise(pipelineList.shown, i * 70, '14px', 0.65)}
              />
            ))}
          </div>
        </div>

        {/* Application layer */}
        <div ref={flow.ref} className="pt-20 lg:pt-24">
          <SectionHead index="03" en="Application layer" cn="物流异常取证" show={flow.shown} />
          <p
            className="mt-6 max-w-[44rem] text-[13px] leading-[1.9]"
            style={{ color: MUTED, ...rise(flow.shown, 220, '14px', 0.7) }}
          >
            调用迁移后的 Qwen3.5，对包裹图片进行异常分析、证据定位与补拍判断，最终生成结构化 JSON 工单。
          </p>
          <div ref={flowList.ref} className="mt-8 flex flex-wrap items-center gap-x-3 gap-y-3">
            {APP_FLOW.map((step, i) => (
              <span
                key={step}
                className="flex items-center gap-3"
                style={rise(flowList.shown, i * 90, '12px', 0.65)}
              >
                {i > 0 && (
                  <span
                    className="h-3 w-px origin-center"
                    style={{
                      backgroundColor: '#1D304533',
                      transform: flowList.shown ? 'scaleY(1)' : 'scaleY(0)',
                      transition: `transform 0.5s ${EASE} ${i * 90}ms`,
                    }}
                  />
                )}
                <span className="text-[13px]" style={{ color: DARK }}>
                  {step}
                </span>
              </span>
            ))}
          </div>
        </div>

        {/* Key points */}
        <div ref={keys.ref} className="pt-20 lg:pt-24">
          <SectionHead index="04" en="What makes it hold" cn="四个关键技术点" show={keys.shown} />
          <div ref={keysGrid.ref} className="relative">
            <Rule show={keysGrid.shown} position="top" />
            <div
              className="grid grid-cols-1 gap-px border-b lg:grid-cols-2"
              style={{ backgroundColor: HAIRLINE, borderColor: HAIRLINE }}
            >
              {KEY_POINTS.map((point, i) => (
                <div
                  key={point.id}
                  className={`bg-white py-9 lg:py-11 ${i % 2 === 0 ? 'lg:pr-12' : 'lg:pl-12'}`}
                  style={rise(keysGrid.shown, i * 90, '18px', 0.7)}
                >
                  <div className="flex items-baseline gap-5" style={rise(keysGrid.shown, i * 90 + 120, '10px', 0.6)}>
                    <Eyebrow>{point.id}</Eyebrow>
                    <span
                      className="text-[12px] uppercase"
                      style={{ fontFamily: MONO, letterSpacing: '0.14em', color: MUTED }}
                    >
                      {point.en}
                    </span>
                  </div>
                  <h4
                    className="mt-5 text-[17px] font-normal"
                    style={{ color: DARK, ...rise(keysGrid.shown, i * 90 + 190, '10px', 0.6) }}
                  >
                    {point.cn}
                  </h4>
                  <p
                    className="mt-4 max-w-[34rem] text-[13px] leading-[1.9]"
                    style={{ color: MUTED, ...rise(keysGrid.shown, i * 90 + 250, '10px', 0.6) }}
                  >
                    {point.body}
                  </p>

                  {point.rows && (
                    <div className="relative mt-7 max-w-[34rem]">
                      <Rule show={keysGrid.shown} position="top" delay={i * 90 + 320} />
                      <div
                        className="grid grid-cols-12 gap-4 border-b py-2.5 text-[11px] uppercase"
                        style={{
                          borderColor: HAIRLINE,
                          fontFamily: MONO,
                          letterSpacing: '0.1em',
                          color: FAINT,
                          ...rise(keysGrid.shown, i * 90 + 340, '8px', 0.55),
                        }}
                      >
                        <span className="col-span-4">Metric</span>
                        <span className="col-span-5">Max rel. error</span>
                        <span className="col-span-3 text-right">Gate</span>
                      </div>
                      {point.rows.map(([metric, value, gate], r) => (
                        <div
                          key={metric}
                          className="grid grid-cols-12 gap-4 border-b py-3 text-[13px]"
                          style={{
                            borderColor: HAIRLINE,
                            ...rise(keysGrid.shown, i * 90 + 400 + r * 70, '8px', 0.55),
                          }}
                        >
                          <span className="col-span-4" style={{ color: DARK }}>
                            {metric}
                          </span>
                          <span className="col-span-5" style={{ fontFamily: MONO, color: MUTED }}>
                            {value}
                          </span>
                          <span className="col-span-3 text-right" style={{ fontFamily: MONO, color: DARK }}>
                            {gate}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {point.bars && (
                    <div className="mt-7 max-w-[34rem] space-y-4">
                      {point.bars.map(([label, pct], b) => (
                        <div key={label} style={rise(keysGrid.shown, i * 90 + 320 + b * 110, '8px', 0.55)}>
                          <div className="flex items-baseline justify-between gap-4 text-[12px]">
                            <span style={{ color: MUTED }}>{label}</span>
                            <span style={{ fontFamily: MONO, color: DARK }}>{pct}%</span>
                          </div>
                          <div className="mt-2 h-[2px] w-full" style={{ backgroundColor: '#1D30451A' }}>
                            <div
                              className="h-[2px] origin-left"
                              style={{
                                backgroundColor: DARK,
                                width: `${(pct / 29) * 100}%`,
                                transform: keysGrid.shown ? 'scaleX(1)' : 'scaleX(0)',
                                transition: `transform 1.1s ${EASE} ${i * 90 + 420 + b * 130}ms`,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Extensibility */}
        <div ref={extend.ref} className="pt-20 lg:pt-24">
          <SectionHead index="05" en="Extensibility" cn="可扩展性" show={extend.shown} />
          <div className="mt-10 grid grid-cols-1 gap-10 lg:grid-cols-3 lg:gap-12">
            {EXTEND.map(([title, body], i) => (
              <div key={title} style={rise(extend.shown, 200 + i * 110, '16px', 0.7)}>
                <div className="flex items-baseline gap-5">
                  <Eyebrow>{String(i + 1).padStart(2, '0')}</Eyebrow>
                  <h4 className="text-[15px] font-normal" style={{ color: DARK }}>
                    {title}
                  </h4>
                </div>
                <p className="mt-4 text-[13px] leading-[1.9]" style={{ color: MUTED }}>
                  {body}
                </p>
              </div>
            ))}
          </div>

          <div
            ref={extendFoot.ref}
            className="relative mt-20 flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2 pb-20 pt-6"
          >
            <Rule show={extendFoot.shown} position="top" />
            <span className="text-[11px] leading-[1.8]" style={{ color: FAINT }}>
              数据来自 2026-09-09 昇腾云实测 run：baseline_exact_r1、perf_candidate_001_no_recompute r1 / r2
            </span>
            <span
              className="text-[11px] uppercase"
              style={{ fontFamily: MONO, letterSpacing: '0.16em', color: FAINT }}
            >
              Shengqian Zhizheng · Ascend
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* About                                                               */
/* Same editorial ledger as Technology, applied to a roster of people.  */
/* ------------------------------------------------------------------ */

type Person = {
  id: string;
  name: string;
  role: string;
  bio: string;
  tel: string;
  mail: string;
};

const TEAM_META: [string, string][] = [
  ['Team', '昇腾万里队'],
  ['School', '大连理工大学'],
  ['Members', '3 人'],
  ['Advisor', '1 人'],
];

const MEMBERS: Person[] = [
  {
    id: '01',
    name: '蔡航',
    role: '队长 / Captain',
    bio: '在本项目中负责项目创意构思与申报书撰写，对接指导老师并推进 PR 设计、上传与跟进；完成包裹数据集的筛选与质量把控，以及千万级参数模型在网站端的调优部署；主导智能体在网站端的架构设计，包括模型提示词设计与结构化 JSON 设计，并承担 UI 界面设计与网站后期整体架构的搭建完善，保障项目从创意到落地呈现的完整闭环。',
    tel: '19892701397',
    mail: '19892701397@163.com',
  },
  {
    id: '02',
    name: '张政君',
    role: '队员 / Member',
    bio: '在本项目中主导模型迁移与精度对齐，保障迁移后模型的推理精度与稳定性；同时初步构建并优化项目所需的 Skill 工具链，实现功能的模块化调用。此外牵头整体架构搭建，协调团队分工与进度跟进，完成包裹数据集的验证工作，并参与创意书决策、网页初期设计与 Demo 视频录制，保障系统软硬件协同稳定运行。',
    tel: '15678611683',
    mail: '3041643520@qq.com',
  },
  {
    id: '03',
    name: '徐震',
    role: '队员 / Member',
    bio: '在本项目中主导 Qwen3.5-0.8B 模型在昇腾 910C 上的迁移与性能优化，将训练迭代耗时从官方基线 14357.5ms 压缩至单卡 755.15ms，优化率达 94.7%；同时排查并修复了 2chip 双卡并行的精度失效根因，最终实现 709.41ms、优化率 95.06% 且全门禁通过，保障模型在国产算力平台上的高效稳定运行。',
    tel: '16673435829',
    mail: 'a366302@qq.com',
  },
];

const ADVISORS: Person[] = [
  {
    id: '01',
    name: '阮翔',
    role: '指导教师 / Faculty Advisor',
    bio: '大连理工大学未来技术学院/人工智能学院教授，博士生导师，国家高层次人才，长期从事计算机视觉与机器学习研究。在本项目中提供相关指导与支持，从选题方向的可行性论证到关键技术环节的方案完善，均给予学术层面的建议与资源保障，助力团队在视觉检测、模型迁移与智能体架构等核心模块上形成完整且具备创新性的技术方案。',
    tel: '18513407528',
    mail: 'ruanxiang@dlut.edu.cn',
  },
];

/**
 * One person, as an editorial ledger row: index and name on the left, the bio
 * in the middle, contacts on the right, closed by a hairline that draws itself.
 */
function PersonRow({ person, show, delay }: { person: Person; show: boolean; delay: number }) {
  return (
    <div className="roster-row" style={rise(show, delay, '14px', 0.7)}>
      <div className="roster-dim relative grid grid-cols-1 gap-x-8 gap-y-5 py-8 lg:grid-cols-12 lg:py-9">
        <span
          aria-hidden
          className="roster-line absolute bottom-0 left-0 right-0 h-px origin-left"
          style={{
            backgroundColor: DARK,
            transform: show ? 'scaleX(1)' : 'scaleX(0)',
            transition: `transform 1.1s ${EASE} ${delay + 160}ms, opacity 380ms ${EASE}`,
          }}
        />

        <div className="lg:col-span-3">
          <div className="flex items-baseline gap-4">
            <Eyebrow>{person.id}</Eyebrow>
            <h4
              className="roster-name text-[22px] font-light"
              style={{ color: DARK, letterSpacing: '-0.01em' }}
            >
              {person.name}
            </h4>
          </div>
          <div
            className="mt-3 text-[11px] uppercase"
            style={{ fontFamily: MONO, letterSpacing: '0.14em', color: FAINT }}
          >
            {person.role}
          </div>
        </div>

        <p className="text-[13px] leading-[1.95] lg:col-span-6" style={{ color: MUTED }}>
          {person.bio}
        </p>

        <dl className="space-y-2.5 lg:col-span-3">
          <div className="flex items-baseline gap-3">
            <dt>
              <Eyebrow>Tel</Eyebrow>
            </dt>
            <dd
              className="whitespace-nowrap text-[13px]"
              style={{ fontFamily: MONO, color: DARK }}
            >
              <a className="roster-contact" href={`tel:${person.tel}`}>
                {person.tel}
              </a>
            </dd>
          </div>
          <div className="flex items-baseline gap-3">
            <dt>
              <Eyebrow>Mail</Eyebrow>
            </dt>
            <dd
              className="whitespace-nowrap text-[13px]"
              style={{ fontFamily: MONO, color: DARK }}
            >
              <a className="roster-contact" href={`mailto:${person.mail}`}>
                {person.mail}
              </a>
            </dd>
          </div>
        </dl>
      </div>
    </div>
  );
}

function AboutSection() {
  const header = useReveal();
  const overview = useReveal();
  const members = useReveal();
  const advisor = useReveal();
  const foot = useReveal();

  return (
    <section id="about" className="relative bg-white">
      <div
        ref={header.ref}
        className="px-6 pb-16 pt-24 sm:px-8 sm:pt-28 md:px-20 lg:px-32 lg:pb-20"
      >
        <div className="relative flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2 pb-5">
          <Eyebrow>04 / Team</Eyebrow>
          <Eyebrow>大连理工大学 · 昇腾万里队</Eyebrow>
          <Rule show={header.shown} delay={80} />
        </div>

        <h2
          className="mt-14 font-light uppercase"
          style={{
            fontSize: 'clamp(2rem,4.2vw,4rem)',
            lineHeight: 1.04,
            letterSpacing: '-0.015em',
            color: DARK,
          }}
        >
          <span className="block" style={rise(header.shown, 0, '26px', 0.9)}>
            THE PEOPLE BEHIND IT.
          </span>
          <span
            aria-hidden
            className="mt-7 block h-px w-[72px] origin-left"
            style={{
              backgroundColor: DARK,
              opacity: header.shown ? 0.32 : 0,
              transform: header.shown ? 'scaleX(1)' : 'scaleX(0)',
              transition: `transform 1s ${EASE} 200ms, opacity 0.8s ${EASE} 200ms`,
            }}
          />
          <span
            className="mt-6 block font-extralight"
            style={{
              fontSize: '0.56em',
              letterSpacing: '0.18em',
              color: '#1D3045A6',
              ...rise(header.shown, 320, '18px', 0.9),
            }}
          >
            THREE ENGINEERS, ONE ADVISOR.
          </span>
        </h2>

        <div className="mt-12 grid grid-cols-1 gap-x-12 gap-y-10 lg:grid-cols-12">
          <p
            ref={overview.ref}
            className="text-[13px] leading-[2] lg:col-span-6"
            style={{ color: MUTED, ...rise(overview.shown, 0, '16px', 0.8) }}
          >
            团队成员具备实际项目开发经验，能够完成模型部署、后端接口与可视化 Demo
            的联调。依托已有竞赛与开发经验，团队可快速掌握昇腾生态与模型迁移技术，并将其落地到物流包裹异常取证场景中。
          </p>

          <div className="lg:col-span-6 lg:pl-6" style={rise(header.shown, 600, '16px', 0.7)}>
            <div className="mb-4">
              <Eyebrow>At a glance</Eyebrow>
            </div>
            <div className="relative">
              <Rule show={header.shown} position="top" delay={620} />
              <dl>
                {TEAM_META.map(([key, value], i) => (
                  <div
                    key={key}
                    className="flex items-baseline justify-between gap-3 border-b py-4"
                    style={{ borderColor: HAIRLINE, ...rise(header.shown, 680 + i * 70, '12px', 0.6) }}
                  >
                    <dt
                      className="text-[12px] uppercase"
                      style={{ fontFamily: MONO, letterSpacing: '0.06em', color: FAINT }}
                    >
                      {key}
                    </dt>
                    <dd className="whitespace-nowrap text-[14px] font-medium" style={{ color: DARK }}>
                      {value}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          </div>
        </div>
      </div>

      {/* Roster: members first, then the advisor, each group with its own label. */}
      <div className="px-6 sm:px-8 md:px-20 lg:px-32">
        <div ref={members.ref}>
          <SectionHead index="01" en="Team members" cn="队员" show={members.shown} />
          <div className="relative">
            <Rule show={members.shown} position="top" delay={200} />
            <div className="roster">
              {MEMBERS.map((person, i) => (
                <PersonRow key={person.name} person={person} show={members.shown} delay={280 + i * 90} />
              ))}
            </div>
          </div>
        </div>

        <div ref={advisor.ref} className="pt-16 lg:pt-20">
          <SectionHead index="02" en="Faculty advisor" cn="指导教师" show={advisor.shown} />
          <div className="relative">
            <Rule show={advisor.shown} position="top" delay={200} />
            <div className="roster">
              {ADVISORS.map((person, i) => (
                <PersonRow key={person.name} person={person} show={advisor.shown} delay={280 + i * 90} />
              ))}
            </div>
          </div>
        </div>

        <div
          ref={foot.ref}
          className="relative mt-20 flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2 pb-20 pt-6"
        >
          <Rule show={foot.shown} position="top" />
          <span className="text-[11px] leading-[1.8]" style={{ color: FAINT }}>
            联系方式仅用于赛题评审期间的沟通
          </span>
          <span
            className="text-[11px] uppercase"
            style={{ fontFamily: MONO, letterSpacing: '0.16em', color: FAINT }}
          >
            昇腾万里队 · Dalian University of Technology
          </span>
        </div>
      </div>
    </section>
  );
}

export default function App() {
  const containerRef = useRef<HTMLDivElement>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  // Only one view is mounted at a time; which one, and where you were reading,
  // both survive a reload so refreshing keeps you on the same page.
  const [view, setView] = useState<SiteView>(readView);

  const scrollProgress = useScrollProgress(containerRef, view === 'home');
  const photoFade = photoOpacity(scrollProgress);

  useEffect(() => {
    writeStored(VIEW_KEY, view);
  }, [view]);

  // Mirror the view into the URL so it can be linked to. The first run replaces
  // rather than pushes, so merely opening the page adds no history entry.
  const firstSync = useRef(true);
  useEffect(() => {
    const next = VIEW_HASH[view];
    const first = firstSync.current;
    firstSync.current = false;
    if (window.location.hash === next) return;
    if (first) window.history.replaceState(null, '', next);
    else window.history.pushState(null, '', next);
  }, [view]);

  // An incoming link or the back button changes the hash instead of the view;
  // follow it, opening the view at its top exactly like an in-app jump.
  useEffect(() => {
    const onHashChange = () => {
      const next = hashView();
      if (!next) return;
      jumpToTop();
      setView(next);
    };
    window.addEventListener('hashchange', onHashChange);
    window.addEventListener('popstate', onHashChange);
    return () => {
      window.removeEventListener('hashchange', onHashChange);
      window.removeEventListener('popstate', onHashChange);
    };
  }, []);

  useEffect(() => {
    const save = () => writeStored(SCROLL_KEY, String(window.scrollY));
    window.addEventListener('pagehide', save);
    window.addEventListener('beforeunload', save);
    return () => {
      window.removeEventListener('pagehide', save);
      window.removeEventListener('beforeunload', save);
    };
  }, []);

  // Runs before paint so the restored position never flashes the hero first.
  useLayoutEffect(() => {
    // A deep link (#/about) opens its own view at the top; only a plain reload
    // puts you back where you were reading.
    const fromHash = hashView();
    if (fromHash && fromHash !== readStored(VIEW_KEY)) return;
    const saved = Number(readStored(SCROLL_KEY));
    if (!Number.isFinite(saved) || saved <= 0) return;
    if ('scrollRestoration' in window.history) window.history.scrollRestoration = 'manual';
    const root = document.documentElement;
    const previous = root.style.scrollBehavior;
    root.style.scrollBehavior = 'auto';
    window.scrollTo(0, saved);
    root.style.scrollBehavior = previous;
    // Only on the first mount: later navigation is driven by handleNav.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /** Swap the whole view, then open the new one at its top. */
  const goTo = (next: SiteView) => {
    // Jump before swapping, not after: the scrub reads window.scrollY, so if the
    // incoming view mounted while the outgoing page was still scrolled down, its
    // first frame would be drawn against that offset (hero copy mid-sequence).
    jumpToTop();
    setView(next);
  };

  const handleNav = (label: string) => {
    if (label === '昇迁') {
      window.location.href = WORKBENCH_URL;
      return;
    }
    if (label === '首页') {
      goTo('home');
      return;
    }
    if (label === '技术') {
      goTo('technology');
      return;
    }
    if (label === '关于') {
      goTo('about');
    }
  };

  return (
    <>
      {view === 'home' ? (
        <>
          <div ref={containerRef} className="relative h-[500vh]">
            <div className="stage-deep sticky top-0 h-screen w-full overflow-hidden">
              {/* Third surface: a drifting aurora field, arrives under the closing copy. */}
              <div
                aria-hidden
                className="stage-aurora absolute inset-0"
                style={{ opacity: deepOpacity(scrollProgress), transition: 'opacity 100ms linear' }}
              />

              {/* First surface: the photograph. Scroll pushes the plate in slowly
                  and it hands over to the two drawn surfaces once the opening
                  copy has left. The plate itself never moves — the pointer only
                  ripples its surface (see HeroPlate). */}
              <div
                className="absolute inset-0"
                style={{
                  opacity: photoFade,
                  transform: `scale(${(1 + scrollProgress * 0.26).toFixed(4)})`,
                  transformOrigin: '50% 45%',
                  transition: 'opacity 100ms linear',
                }}
              >
                <HeroPlate active={photoFade > 0.01} />
              </div>

              {/* Scrim: only ever about keeping the copy legible on the photograph,
                  so it leaves the stage with it. */}
              <div
                aria-hidden
                className="pointer-events-none absolute inset-0"
                style={{
                  opacity: photoOpacity(scrollProgress),
                  transition: 'opacity 100ms linear',
                  background:
                    'linear-gradient(180deg, rgba(9,13,18,0.78) 0%, rgba(9,13,18,0.22) 26%, rgba(9,13,18,0.22) 60%, rgba(9,13,18,0.86) 100%),' +
                    'linear-gradient(90deg, rgba(9,13,18,0.52) 0%, rgba(9,13,18,0) 46%, rgba(9,13,18,0) 54%, rgba(9,13,18,0.52) 100%)',
                }}
              />

              <div className="absolute inset-0 pointer-events-none">
                <Navbar
                  isLight
                  onOpenMenu={() => setMenuOpen(true)}
                  onNav={handleNav}
                  active="首页"
                />
                <Section1 opacity={s1Opacity(scrollProgress)} />
                <Section2 opacity={s2Opacity(scrollProgress)} />
                <Section3 opacity={s3Opacity(scrollProgress)} onNav={handleNav} />
                <MobileMenu
                  open={menuOpen}
                  onClose={() => setMenuOpen(false)}
                  onNav={handleNav}
                  active="首页"
                />
              </div>
            </div>
          </div>
        </>
      ) : (
        <div className="relative min-h-screen bg-white">
          <Navbar
            isLight={false}
            onOpenMenu={() => setMenuOpen(true)}
            onNav={handleNav}
            active={view === 'technology' ? '技术' : '关于'}
          />
          {view === 'technology' ? <TechnologySection /> : <AboutSection />}
          <MobileMenu
            open={menuOpen}
            onClose={() => setMenuOpen(false)}
            onNav={handleNav}
            active={view === 'technology' ? '技术' : '关于'}
          />
        </div>
      )}
    </>
  );
}